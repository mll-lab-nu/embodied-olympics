#!/usr/bin/env python3
"""`eo series` and `eo checkpoint`: the one command line's names for the Continual series driver
(tools/continual/series.py) and Checkpoint Evaluation (framework/growth).

    python3 framework/series/tests/test_cli.py        (standard library only)
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework import cli  # noqa: E402
from framework.series import cli as series_cli  # noqa: E402


def eo(*args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    return subprocess.run([sys.executable, "-m", "framework.cli", *args], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)


class SeriesCommand(unittest.TestCase):
    def test_every_argument_reaches_the_driver(self):
        argv = ["run", "S.json", "--state", "st", "--backend", "apptainer", "--credential", "A:K=f", "--video"]
        with mock.patch.object(series_cli._driver(), "main", return_value=4) as m:
            a = cli.build_parser().parse_args(["series", *argv])
            self.assertEqual(a.f(a), 4)                 # the driver's exit code is the command's
        m.assert_called_once_with(argv, prog="eo series")

    def test_help_is_the_drivers(self):
        r = eo("series", "--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("usage: eo series"), r.stdout[:200])
        for c in ("check", "plan", "run", "status", "retry"):
            self.assertIn(c, r.stdout.splitlines()[0])
        r = eo("series", "retry", "--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("usage: eo series retry", r.stdout)
        self.assertIn("--match", r.stdout)

    def test_check_and_refusals(self):
        r = eo("series", "check", "tools/continual/examples/trial_series.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ok", r.stdout)
        with tempfile.TemporaryDirectory() as d:
            for args in (("status", "--state", d), ("retry", "--state", d, "--match", "1")):
                r = eo("series", *args)
                self.assertEqual(r.returncode, 2, r.stdout)
                self.assertIn("no series state", r.stderr)
        r = eo("series")
        self.assertEqual(r.returncode, 2)
        self.assertIn("usage: eo series", r.stderr)

    def test_listed_in_eo_help(self):
        r = eo("--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("series", r.stdout)
        self.assertIn("checkpoint (growth)", r.stdout)


class CheckpointCommand(unittest.TestCase):
    def test_displayed_name_is_checkpoint(self):
        r = eo("checkpoint", "--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("usage: eo checkpoint"), r.stdout[:200])

    def test_growth_is_the_same_command(self):
        p = cli.build_parser()
        for name in ("checkpoint", "growth"):
            a = p.parse_args([name, "status", "jobs.jsonl", "--work", "w"])
            self.assertEqual(a.f.__name__, "cmd_status")
            self.assertEqual(a.jobs, ["jobs.jsonl"])
        r = eo("growth", "--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("usage: eo checkpoint"), r.stdout[:200])


if __name__ == "__main__":
    unittest.main()
