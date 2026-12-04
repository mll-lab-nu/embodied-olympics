#!/usr/bin/env python3
"""framework/run and `eo`: the robustness findings of 12-03 (no docker, no model; the Runner on the fake backend).

  - one valid verdict per match: the Runner looks for another Runner's valid Run before EVERY new Run (after a
    refusal's wait too) and adopts it; run-N is claimed exclusively (a taken number is skipped, never shared);
  - a refusal no wait can cure (the seat adapters' Harbor fork, a credential, the Task's package or images, the host
    too small) is not retried, and its sentence is printed whole; live capacity (whole_cores) is retried and its
    refusal names who holds the cores;
  - the backends' default loggers never raise into a cleanup (a pipe or terminal that died with the session);
  - `eo show` finds a Run outside the default runs directory and cross-checks verdict.json with the record;
    `eo` commands given a missing or unwritable path, `--carry-from` without `--persistent`: one sentence;
  - the CI scripts stop when the CI venv cannot be made (no uv), never falling back to another python.

    python3 framework/run/tests/test_robust_r5.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import canon, record, runner, stop  # noqa: E402
from framework.run.tests.test_run import Base  # noqa: E402


def _refusing(row: dict):
    """A FakeBackend whose pre-start check refuses with `row` on the first attempt."""
    be = FakeBackend()
    real = be.check

    def check(*a, **kw):
        pre = real(*a, **kw)
        if be.attempt == 1:
            pre["checks"].append(dict(row, ok=False))
            pre["result"], pre["reservation"] = "refuse", None
        return pre
    be.check = check
    return be


class OneValidVerdict(Base):
    def test_a_valid_run_of_another_runner_is_adopted_after_a_refusal_wait(self):
        """Refused (whole_cores), and while this Runner waits another Runner's Run of the fixture is judged valid:
        no new Run is created, that one is adopted."""
        tv, f = self.fixture()
        fdir = self.tmp / "runs" / f["fixture_id"]

        def other_runner_finishes(_s):
            d = fdir / "run-7"
            d.mkdir(parents=True)
            (d / "run.json").write_text(json.dumps({"run_id": f"{f['fixture_id']}/run-7", "state": "judged",
                                                    "outcome": {"valid": True}}))
        be = _refusing({"name": "whole_cores", "need": 22, "offer": "pool_alloc: no room"})
        logs = []
        r = runner.Runner(be, runs_dir=self.tmp / "runs", refused_wait_s=1, log=logs.append)
        with mock.patch.object(stop, "pause", other_runner_finishes):
            runs = r.run(f)
        self.assertEqual([x.get("state") for x in runs], ["refused", "judged"])
        self.assertEqual(runs[-1]["run_id"], f"{f['fixture_id']}/run-7")
        self.assertEqual(sorted(p.name for p in fdir.glob("run-*")), ["run-1", "run-7"])   # nothing new played
        self.assertTrue(any("adopted, not played again" in x for x in logs), logs)

    def test_an_abandoned_run_uses_no_try(self):
        """A Run its ended driver left under way and the next driver closed (platform/abandoned.json) is no try: with
        max_runs 2 the fixture still gets its two tries (here a void one and its rerun, valid)."""
        from framework.run import fixture as fx  # noqa: PLC0415
        tv, f = self.fixture(rerun=dict(fx.DEFAULT_RERUN, max_runs=2))
        left = self.tmp / "runs" / f["fixture_id"] / "run-1"
        (left / "platform").mkdir(parents=True)
        (left / "run.json").write_text(json.dumps({"run_id": f"{f['fixture_id']}/run-1", "attempt": 1,
                                                   "state": "running"}))
        (left / runner.ABANDONED).write_text("{}")
        runs = runner.Runner(FakeBackend(script={1: "platform_fault", 2: "valid"}), runs_dir=self.tmp / "runs",
                             refused_wait_s=0, log=lambda *a: None).run(f)
        self.assertEqual([(x["run_id"].rsplit("/", 1)[-1], x["outcome"]["valid"]) for x in runs],
                         [("run-2", False), ("run-3", True)])
        self.assertIsNone(runs[0]["rerun_of"])

    def test_show_says_a_run_was_abandoned(self):
        from framework.competition import runner_port  # noqa: PLC0415
        self.assertEqual(runner.ABANDONED, runner_port.ABANDONED)
        rd = self.tmp / "elsewhere" / "FX-1" / "run-1"
        (rd / "platform").mkdir(parents=True)
        (rd / "run.json").write_text(json.dumps({"schema": record.SCHEMA, "run_id": "FX-1/run-1", "attempt": 1,
                                                 "state": "running", "fixture": {"id": "FX-1"}}))
        (rd / runner.ABANDONED).write_text(json.dumps({"state_left": "running", "at": "2026-12-03T20:00:00Z",
                                                       "by": {"pid": 7, "host": "h"}, "checked": "no containers"}))
        rc, out = eo("show", str(rd))
        self.assertEqual(rc, 0, out)
        self.assertIn("result   abandoned: its driver ended with the Run running", out)
        self.assertIn("not an attempt of the fixture", out)

    def test_run_dirs_are_claimed_exclusively(self):
        """RunRecord.create never shares a directory; the Runner takes the next number (a left or claimed run-1)."""
        tv, f = self.fixture()
        d = self.tmp / "x" / "run-1"
        record.RunRecord.create(d, "X/run-1", f, 1, None, None, {"kind": "fake"})
        with self.assertRaises(FileExistsError):
            record.RunRecord.create(d, "X/run-1", f, 1, None, None, {"kind": "fake"})
        (self.tmp / "runs" / f["fixture_id"] / "run-1").mkdir(parents=True)     # claimed by another Runner
        runs = runner.Runner(FakeBackend(), runs_dir=self.tmp / "runs", refused_wait_s=0, log=lambda *a: None).run(f)
        self.assertEqual([x["run_id"] for x in runs], [f"{f['fixture_id']}/run-2"])
        self.assertTrue(runs[0]["outcome"]["valid"])


class RefusalsForGood(Base):
    """Rows no wait can cure stop at the first refusal with their whole sentence; live capacity is retried."""

    def test_each_class(self):
        tv, f = self.fixture()
        long_why = ("harbor: /x/harbor is not the pinned multi-seat fork CHIGUI0/harbor@3fc7467 (no harbor "
                    "distribution). Upstream harbor has no --seat / [[seats]] / setup_networks and would run the agent "
                    "with internet; install it: uv tool install git+https://github.com/CHIGUI0/harbor@3fc746781 "
                    "(or set HARBOR=<that harbor>)")
        for name, offer in (("seat_adapters", long_why), ("harbor_pinned_fork", long_why),
                            ("credentials.A", "seat A: credential not set: X_TOKEN"),
                            ("task_package", "the package differs from its lock"),
                            ("image.official_runtime", "absent on this host"),
                            ("host_capacity", "needs 22 whole cores (44 vCPUs), this host has 16 (32 vCPUs)")):
            with self.subTest(row=name):
                logs, waits = [], []
                r = runner.Runner(_refusing({"name": name, "need": "x", "offer": offer}),
                                  runs_dir=self.tmp / f"runs-{name}", refused_wait_s=300, max_refusals=6,
                                  log=logs.append)
                with mock.patch.object(stop, "pause", waits.append):
                    runs = r.run(f)
                self.assertEqual([x["state"] for x in runs], ["refused"])
                self.assertEqual(waits, [])                                   # never waited for
                self.assertTrue(any(x.endswith(f"{name}: {offer}") for x in logs), logs)   # the whole sentence
        logs, waits = [], []
        held = "pool_alloc: no room for RCB_POOL_CPUS_A (16 CPUs; 4 free); held by FX-run-1 (pid 1 on h, running)"
        r = runner.Runner(_refusing({"name": "whole_cores", "need": 22, "offer": held}),
                          runs_dir=self.tmp / "runs-cap", refused_wait_s=300, log=logs.append)
        with mock.patch.object(stop, "pause", waits.append):
            runs = r.run(f)
        self.assertEqual([x["state"] for x in runs], ["refused", "judged"])    # capacity: waited for, tried again
        self.assertEqual(waits, [300])
        self.assertTrue(any("held by FX-run-1" in x for x in logs), logs)

    def test_the_seat_adapters_sentence_is_whole(self):
        from framework.backends import harbor, model_seats as ms  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            h = Path(d) / "harbor"
            h.write_text("#!/usr/bin/env python3\nprint('upstream')\n")
            h.chmod(0o755)
            with mock.patch.object(harbor, "harbor_bin", lambda: str(h)):
                row = ms.runtime_row()
        self.assertFalse(row["ok"])
        self.assertTrue(row["offer"].startswith(f"harbor: {h} is not the pinned"), row["offer"])
        self.assertTrue(row["offer"].endswith("(or set HARBOR=<that harbor>)"), row["offer"])


class BrokenPipeLoggers(unittest.TestCase):
    """The backends' default log lines go through runner.say: a stdout that died with the session (`| tee` under
    ssh) never raises into release(), which must still take the stack down and free the core reservation."""

    class Dead(io.TextIOBase):
        def write(self, s):
            raise BrokenPipeError(32, "Broken pipe")

        def flush(self):
            raise BrokenPipeError(32, "Broken pipe")

    def test_compose_release_with_a_dead_stdout(self):
        from framework.backends import base, compose  # noqa: PLC0415
        from framework.run.tests import shapes  # noqa: PLC0415
        from framework.run import tasks  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tv = tasks.view(shapes.duel())
            downs, freed = [], []
            proj = types.SimpleNamespace(project="eo-x-r1", down=lambda: downs.append(1) or [])
            plan = types.SimpleNamespace(task=tv, entries={}, run_dir=d, reservation={"key": "k1"})
            h = compose.ComposeHandle.__new__(compose.ComposeHandle)
            h.plan, h.p, h.events = plan, proj, base.EventLog(d / "events.jsonl")
            h.drivers, h.released, h.watch, h.inspected = {}, False, None, {"sim": {}}
            be = compose.ComposeBackend()                       # the default logger
            with mock.patch.object(sys, "stdout", self.Dead()), \
                    mock.patch.object(compose.dk, "project_containers", lambda p: []), \
                    mock.patch.object(compose.alloc, "release", freed.append), \
                    mock.patch.multiple(compose.ComposeBackend, _ckpt_end=lambda self, h, why: self.log("ckpt end"),
                                        _delivered=lambda self, h, cs: {"world": {}, "seats": {}}):
                be.release(h)
            self.assertEqual((downs, freed), ([1], ["k1"]))

    def test_apptainer_default_logger(self):
        from framework.backends import apptainer as ab, apptainer_site as site_mod  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            be = ab.ApptainerBackend(site=site_mod.Site(name="t", scheduler="local", workdir=d))
            with mock.patch.object(sys, "stdout", self.Dead()):
                be.log("a line to a dead terminal")                    # dropped, never raised


def eo(*argv) -> tuple[int, str]:
    from framework import cli  # noqa: PLC0415
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(list(argv))
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else (print(e.code, file=sys.stderr) or 1)
    return rc, out.getvalue() + err.getvalue()


class ShowAndSentences(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def judged_run(self, valid=True, verdict_valid=True) -> Path:
        rd = self.d / "elsewhere" / "FX-1" / "run-1"
        rd.mkdir(parents=True)
        (rd / "run.json").write_text(json.dumps({"schema": record.SCHEMA, "run_id": "FX-1/run-1", "attempt": 1,
                                                 "state": "judged", "fixture": {"id": "FX-1"},
                                                 "outcome": {"valid": valid}}))
        (rd / "verdict.json").write_text(json.dumps({"run_id": "FX-1/run-1", "valid": verdict_valid,
                                                     "termination": "completed", "winner": "A"}))
        return rd

    def test_show_outside_the_runs_directory(self):
        rd = self.judged_run()
        with mock.patch.dict(os.environ, {"EO_RUNS_DIR": str(self.d / "default-runs")}):
            for ref in (rd.parent, rd):                       # the fixture directory (its last Run), the Run itself
                rc, out = eo("show", str(ref))
                self.assertEqual(rc, 0, out)
                self.assertIn("result   valid, completed, winner A", out)
                self.assertIn("verdict agrees with the record", out)

    def test_show_cross_checks_the_verdict(self):
        rd = self.judged_run(valid=True, verdict_valid=False)       # a flipped verdict
        rc, out = eo("show", str(rd))
        self.assertEqual(rc, 1, out)
        self.assertIn("DISAGREES: verdict.json says void, the record says valid", out)
        (rd / "verdict.json").write_text('{"run_id": "FX-1/run-1", "val')     # a truncated one
        rc, out = eo("show", str(rd))
        self.assertEqual(rc, 1, out)
        self.assertIn("missing or unreadable (it exists)", out)

    def test_one_sentence_for_a_bad_path_or_flag(self):
        ro = self.d / "ro"
        ro.mkdir()
        ro.chmod(0o555)
        try:
            for argv, want in ((["fixture", str(self.d / "missing.json")], "eo fixture: "),
                               (["judge", str(self.d / "missing")], "eo judge: "),
                               (["checkpoint", "plan", "--lines", str(self.d / "missing.json"), "--out",
                                 str(self.d / "j.jsonl")], "eo checkpoint: No such file or directory"),
                               (["checkpoint", "check", "nosuchsport"], "no retest.toml for nosuchsport"),
                               (["run", "--task", "x", "--entry", "oracle", "--runs-dir", str(ro / "runs")],
                                "give a writable --runs-dir"),
                               (["run", "--task", "x", "--entry", "oracle", "--carry-from", "FX/run-1"],
                                "--carry-from continues a Persistent line")):
                with self.subTest(argv=argv[0]):
                    rc, out = eo(*argv)
                    self.assertIn(rc, (1, 2), out)
                    self.assertIn(want, out)
                    self.assertNotIn("Traceback", out)
        finally:
            ro.chmod(0o755)

    def test_a_directory_given_as_a_credential(self):
        from framework.run import credperm  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            why = credperm.check_secret_file(d, repo=self.d / "repo")
        self.assertIn("is a directory: give the file that holds the variables", why)
        self.assertNotIn("chmod", why)


class CiVenv(unittest.TestCase):
    def test_unit_sh_stops_without_uv(self):
        """No uv (not on PATH, not in ~/.local/bin) and no cached venv: unit.sh stops, never running the tests with
        whatever python3 is on PATH."""
        with tempfile.TemporaryDirectory() as d:
            env = {"PATH": "/usr/bin:/bin", "HOME": d, "EO_CI_CACHE": str(Path(d) / "cache")}
            if any(Path(p, "uv").exists() for p in env["PATH"].split(":")):
                self.skipTest("uv is installed system-wide here")
            r = subprocess.run(["bash", str(REPO / "tools/ci/runner/unit.sh")], cwd=REPO, env=env,
                               capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("the CI venv needs uv", r.stderr)
        self.assertNotIn("unit tests:", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=1)
