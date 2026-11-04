#!/usr/bin/env python3
"""stuntcar's series_stats hook (the previous-match feed of a persistent series, PERSIST4 11-03): the runs and jumps
of the trick show from the world's final.json. Standard library only: python3 sports/stuntcar/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("sc_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

SF = {"format": "trickopen", "total": 45.518, "success": 1, "n_jumps": 1,
      "results": [{"run": 3, "practice": False, "points": 22.91234, "trick": "roll_left_1", "turns": 1,
                   "execution": 9.999, "fail": None, "end": "stopped", "crash": None, "air_used_kg": 135.86,
                   "air_by_nozzle_group_kg": {"rear": 100.0},
                   "jumps": [{"jump": 1, "cleared": True, "trick": "roll_left_1", "dd": 2.1, "roll_deg": 359.0,
                              "rot_deg": [359.0, 1.0, 2.0], "airtime_s": 3.3, "content": {"turns": 1}}]}]}


class Hook(unittest.TestCase):
    def test_runs_and_jumps(self):
        out = H.series_stats({"you_side": "A", "final": {"sport_fields": SF}})
        self.assertEqual(out["runs"], [{"run": 3, "practice": False, "points": 22.912, "trick": "roll_left_1",
                                        "turns": 1, "execution": 9.999, "fail": None, "end": "stopped",
                                        "crash": None, "air_used_kg": 135.86}])
        self.assertEqual(out["jumps"], [{"run": 3, "jump": 1, "cleared": True, "trick": "roll_left_1", "dd": 2.1,
                                         "roll_deg": 359.0, "airtime_s": 3.3}])
        self.assertEqual((out["total"], out["success"], out["format"]), (45.518, 1, "trickopen"))

    def test_empty(self):
        self.assertEqual(H.series_stats({"you_side": "A", "final": {}}), {"runs": []})


if __name__ == "__main__":
    unittest.main()
