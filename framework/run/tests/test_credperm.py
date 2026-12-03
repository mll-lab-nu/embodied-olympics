#!/usr/bin/env python3
"""A credentials file readable by its group or by other users stops a run before it starts, with one line: the
helper (framework/run/credperm.py), `eo run`, `eo comp run`'s option check and the series driver. Only modes are read.

    python3 framework/run/tests/test_credperm.py        (standard library only)
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "continual"))

from framework.run import credperm  # noqa: E402


class Helper(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.f = Path(self.tmp.name) / "fake.env"
        self.f.write_text("FAKE_VAR=not-a-secret\n")             # public-clean: allow (a made-up test value)

    def tearDown(self):
        self.tmp.cleanup()

    def test_modes(self):
        for mode, bad in ((0o600, False), (0o400, False), (0o640, True), (0o644, True), (0o604, True), (0o660, True)):
            os.chmod(self.f, mode)
            why = credperm.too_open(self.f)
            self.assertEqual(bool(why), bad, oct(mode))
            if why:
                self.assertIn("chmod 600", why)
                self.assertNotIn("\n", why)
                self.assertNotIn("not-a-secret", why)

    def test_inside_the_repository_refused(self):
        with tempfile.TemporaryDirectory(dir=REPO) as d:
            f = Path(d) / "x.env"
            f.write_text("FAKE_VAR=x\n")
            os.chmod(f, 0o600)
            self.assertIn("inside the repository", credperm.check_secret_file(f))

    def test_private_file_under_config_passes_and_escape_hatch(self):
        home = Path(self.tmp.name) / "home"
        (home / ".config" / "eo").mkdir(parents=True, mode=0o700)
        f = home / ".config" / "eo" / "astra62.env"
        f.write_text("FAKE_VAR=x\n")
        os.chmod(f, 0o600)
        self.assertIsNone(credperm.check([str(f)]))
        os.chmod(f, 0o644)
        self.assertTrue(credperm.check([str(f)]))
        os.environ["EO_ALLOW_OPEN_SECRETS"] = "1"
        try:
            self.assertIsNone(credperm.check([str(f)]))
        finally:
            del os.environ["EO_ALLOW_OPEN_SECRETS"]

    def test_missing_and_remote_files_are_left_to_the_backend(self):
        self.assertIsNone(credperm.check(["/no/such/file", "remote:/x/y.env"]))

    def test_files_of(self):
        self.assertEqual(credperm.files_of("/e", ["A:V=/f", "A:V=/g:OTHER", {"file": "/h"}]), ["/e", "/f", "/g", "/h"])

    def test_eo_run_refuses(self):
        os.chmod(self.f, 0o644)
        from framework import cli  # noqa: PLC0415
        a = cli.build_parser().parse_args(["run", "--task", "t", "--entry", "e", "--credential", f"A:V={self.f}"])
        with self.assertRaises(SystemExit) as e:
            cli._execute(a, {}, None, None)
        self.assertIn("mode 644", str(e.exception))
        os.chmod(self.f, 0o600)
        a = cli.build_parser().parse_args(["run", "--task", "t", "--entry", "e", "--env-file", str(self.f)])
        self.assertIsNone(credperm.check(credperm.files_of(a.env_file, a.credential)))

    def test_series_refuses(self):
        os.chmod(self.f, 0o640)
        import series as S  # noqa: PLC0415
        err = io.StringIO()
        with redirect_stderr(err):
            code = S.main(["run", str(REPO / "tools" / "continual" / "examples" / "trial_series.json"), "--state",
                           str(Path(self.tmp.name) / "st"), "--credential", f"ref1:V={self.f}"])
        self.assertEqual(code, 2)
        self.assertIn("mode 640", err.getvalue())
        self.assertFalse((Path(self.tmp.name) / "st" / "state.json").exists())

    def test_the_node_reader_skips_an_open_file(self):
        """apptainer_node/jobctl.py node_credentials reads a `remote:` file on the node: an open one (0644) is not
        read (an event says why), a private one (0600) is."""
        import importlib.util  # noqa: PLC0415
        import shutil  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415
        r = Path(self.tmp.name) / "job"
        (r / "ctl").mkdir(parents=True)
        (r / "status").mkdir()
        node = REPO / "framework" / "backends" / "apptainer_node"
        shutil.copy(node / "relay.py", r / "ctl" / "relay.py")
        (r / "job.json").write_text(json.dumps({"slug": "t", "node_tmp": str(Path(self.tmp.name) / "nt"),
                                                "scheduler": "local"}))
        (Path(self.tmp.name) / "nt" / "eo-t").mkdir(parents=True)
        (r / "credentials.json").write_text(json.dumps([{"seat": "A", "var": "FAKE_VAR", "from": "FAKE_VAR",
                                                         "to": "RO_SEAT_ENV_FAKE_VAR_A", "file": str(self.f)}]))
        with mock.patch.object(sys, "argv", ["jobctl.py", str(r)]):
            spec = importlib.util.spec_from_file_location("_eo_jobctl", node / "jobctl.py")
            jc = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(jc)
        env = Path(self.tmp.name) / "nt" / "eo-t" / "world.env"
        os.chmod(self.f, 0o644)
        jc.node_credentials()
        self.assertNotIn("not-a-secret", env.read_text() if env.is_file() else "")
        ev = [json.loads(x) for x in (r / "status" / "events.jsonl").read_text().splitlines()]
        self.assertIn("mode 644", ev[-1].get("refused", ""))
        os.chmod(self.f, 0o600)
        jc.node_credentials()
        self.assertIn("RO_SEAT_ENV_FAKE_VAR_A='not-a-secret'", env.read_text())

    def test_comp_run_refuses(self):
        os.chmod(self.f, 0o644)
        creds = Path(self.tmp.name) / "creds.json"
        creds.write_text(json.dumps({"x": [f"V={self.f}"]}))
        from types import SimpleNamespace  # noqa: PLC0415
        from framework.competition import cli as ccli  # noqa: PLC0415
        a = SimpleNamespace(runner="framework", credentials=str(creds), env_file=None, backend="compose", runs=None)
        with self.assertRaises(SystemExit) as e:
            ccli._runner(a, SimpleNamespace(comp=None))
        self.assertIn("eo comp run", str(e.exception))


if __name__ == "__main__":
    unittest.main()
