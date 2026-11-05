#!/usr/bin/env python3
"""drone's series_stats hook (the previous-match feed of a persistent series, PERSIST4 11-03): the seat's flights,
standing and gate split times from the world's event summary. Standard library only:
python3 sports/drone/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("dr_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

EVENT = {"kind": "single", "seats": ["A"], "over": True,
         "heats": [{"number": 1, "results": {"A": {"round": 1, "finished": True, "finish_time_s": 77.0519315,
                                                   "gates_passed": 19, "gates_total": 19, "laps_completed": 3,
                                                   "gate_times": [1.66358, 14.6462], "reason": "finished",
                                                   "hit": None, "ticks": 7706}}},
                   {"number": 2, "results": {"A": {"round": 2, "finished": False, "finish_time_s": None,
                                                   "gates_passed": 4, "gates_total": 19, "laps_completed": 0,
                                                   "gate_times": [1.2], "reason": "crashed", "hit": "gate 5"}}}],
         "standings": {"A": {"flights": 2, "finished": 1, "times_s": [77.05], "best_time_s": 77.0519315,
                             "best_gates": 19, "best_key": [[0, 77.05, 0.0]]}}}


class Hook(unittest.TestCase):
    def test_flights_standing_splits(self):
        out = H.series_stats({"you_side": "A", "final": {"sport_fields": {"event": EVENT}}})
        self.assertEqual([f["heat"] for f in out["flights"]["you"]], [1, 2])
        self.assertEqual(out["flights"]["you"][0]["finish_time_s"], 77.052)
        self.assertEqual((out["flights"]["you"][1]["reason"], out["flights"]["you"][1]["hit"]), ("crashed", "gate 5"))
        self.assertNotIn("finish_time_s", out["flights"]["you"][1])
        self.assertEqual(out["standing"], {"flights": 2, "finished": 1, "best_time_s": 77.052, "best_gates": 19})
        self.assertEqual(out["gate_times_s"], {"heat 1": [1.664, 14.646], "heat 2": [1.2]})
        self.assertEqual(out["kind"], "single")

    def test_score_label(self):
        """Chi 11-05: the racing score is shown as course progress, with the finished flights next to it; the
        standing carries the best flight's course_progress (revision 22)."""
        ev = {**EVENT, "standings": {"A": {**EVENT["standings"]["A"], "course_progress": 1.571934}}}
        ctx = {"you_side": "A", "final": {"sport_fields": {"event": ev}}}
        self.assertEqual(H.score_label(ctx), {"label": "course progress", "label_zh": "赛道进度",
                                              "beside": "finished flights 1 of 2", "beside_zh": "完成 1/2 轮"})
        self.assertEqual(H.series_stats(ctx)["standing"]["course_progress"], 1.572)
        self.assertIsNone(H.score_label({"you_side": "A", "final": {"sport_fields": {"event": {**ev, "kind": "duel"}}}}))
        self.assertEqual(H.score_label({"you_side": "A", "final": {}}), {"label": "course progress",
                                                                       "label_zh": "赛道进度"})

    def test_empty(self):
        self.assertEqual(H.series_stats({"you_side": "A", "final": {}}), {"flights": {}})


if __name__ == "__main__":
    unittest.main()
