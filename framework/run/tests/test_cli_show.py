#!/usr/bin/env python3
"""`eo show`: its first screen is a short summary (result, validity, faults, seats, Task, checks, files); the JSON is
behind --json. A void Run names its fault on the second line.

    python3 framework/run/tests/test_cli_show.py        (standard library only)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework import cli  # noqa: E402

RUN = {"run_id": "ADHOC-X/run-1", "state": "judged", "attempt": 1, "task_release": "sha256:" + "a" * 64}
FX = {"task": {"key": "racing-full-time-trial-engineer", "release": "sha256:" + "a" * 64},
      "seats": {"A": {"entry": "oracle@v1"}}, "seed": {"kind": "dev", "value": 1}}


class Show(unittest.TestCase):
    def test_a_valid_run(self):
        v = {"valid": True, "termination": "completed", "winner": None, "faults": [],
             "sides": {"A": {"score": 0.94}}}
        out = cli.show_summary(RUN, v, Path("/r/ADHOC-X/run-1"), [], [], FX)
        self.assertTrue(out[1].startswith("result   valid, completed"), out)
        self.assertIn("A 0.94", out[1])
        self.assertIn("A=oracle@v1", out[3])
        self.assertIn("racing-full-time-trial-engineer", out[4])
        self.assertIn("record ok, evidence ok", out[5])
        self.assertIn("--json", out[6])
        self.assertLessEqual(len(out), 8)

    def test_a_void_run_names_its_fault_and_no_verdict_is_said(self):
        v = {"valid": False, "termination": "completed", "winner": None,
             "faults": [{"class": "platform", "code": "late_step_p99"}], "sides": {}}
        out = cli.show_summary(RUN, v, Path("/r"), [], ["evidence.json missing"], FX)
        self.assertIn("VOID", out[1])
        self.assertIn("platform:late_step_p99", out[2])
        self.assertIn("evidence.json missing", out[5])
        self.assertIn("no verdict (state refused)", cli.show_summary(dict(RUN, state="refused"), {}, Path("/r"),
                                                                     [], [], FX)[1])

    def test_json_is_behind_a_flag(self):
        a = cli.build_parser().parse_args(["show", "runs/x", "--json"])
        self.assertTrue(a.json)
        self.assertFalse(cli.build_parser().parse_args(["show", "runs/x"]).json)


if __name__ == "__main__":
    unittest.main()
