#!/usr/bin/env python3
"""Tests of tools/wallcap.py (an idle seat's worst case against a Task's time limits). Standard library only; CI runs
them through tools/tests/test_check.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wallcap  # noqa: E402


def spec(units=4, sim=497.2, cap=13592.0, bound=12944.2):
    return {"sport": "nosuchsport", "protocol": "realtime", "review": {"window_s": 300.0},
            "timing": {"prepare_s": 1800.0, "slowdown": 20.0, "start_barrier": {"lead_s": 0.2}, "wall_cap_s": cap},
            "termination": {"max_units": units, "max_sim_s": sim, "wall_bound_s": bound}}


class WallCap(unittest.TestCase):
    def task(self, ts, agent):
        d = Path(tempfile.mkdtemp()) / "tasks" / "t1"
        d.mkdir(parents=True)
        (d / "taskspec.json").write_text(json.dumps(ts))
        (d / "task.toml").write_text(f"[agent]\ntimeout_sec = {agent}\n")
        return wallcap.check_task(d)

    def test_worst_case_is_the_framework_bound(self):
        self.assertEqual(wallcap.worst_case(spec())[0], 12944.2)    # 1800 + 0.2 + 4 x 300 + 497.2 x 20

    def test_athletics_six_races_at_the_old_cap_fail(self):
        r = self.task(spec(units=6, sim=745.8, cap=14400.0, bound=None), 14400)   # 18516.2 s > 14400 s
        self.assertEqual(r["status"], "FAIL")
        self.assertTrue(any("voided at the cap" in p for p in r["problems"]), r)

    def test_ok_and_margin_warning(self):
        self.assertEqual(self.task(spec(), 15000)["status"], "ok")
        r = self.task(spec(), 13600)
        self.assertEqual(r["status"], "WARN")                                    # agent limit only +5 %
        self.assertEqual(self.task(spec(), 12000)["status"], "FAIL")             # agent limit below the worst case

    def test_unbounded_warns_and_a_wrong_bound_fails(self):
        ts = spec()
        ts["termination"] = {"max_units": None, "max_sim_s": None, "wall_bound_s": None}
        self.assertEqual(self.task(ts, 7200)["status"], "WARN")
        self.assertEqual(self.task(spec(bound=12000.0), 15000)["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
