#!/usr/bin/env python3
"""curling_g1's series hooks (STANDARDS A4-persist, D1-feed): series_stats from the world's final.json (each end from
the seat's side, the faults) and feed_fields (the allow-list: no throw log, no decisions, no ice_kd). Standard library
only: python3 sports/curling_g1/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("cu_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

# trimmed from a GPU Opus match against L3 (11-03, seed 1): end 1 scored by you, end 2 blank, end 3 by the opponent
MATCH = {"ends": [{"end": 0, "team": 0, "points": 1, "score": [1, 0],
                   "stones": [[1, 0.5597, 32.5549], [0, 0.4696, 38.5458], [1, -0.1324, 35.1978]]},
                  {"end": 1, "team": -1, "points": 0, "score": [1, 0], "stones": []},
                  {"end": 2, "team": 1, "points": 2, "score": [1, 2],
                   "stones": [[1, 0.1, 38.4], [1, -0.5, 38.9], [0, 1.9, 38.4]]}],
         "n_ends_played": 3, "throws": 30, "tiebreak": None, "level": 3, "points_for": 1, "points_against": 2,
         "hammer_end_1": "opponent", "stone_share": 0.333333, "delivery_faults": {"you": 0, "opponent": 1},
         "log": [{"end": 0, "k": 0, "team": 1, "plan": "guard", "noise": [0.01, 0.1]}],
         "decisions": [{"type": "throw", "cmd": {"type": "deliver"}}], "ice_kd": 1.06}
DUEL = {"ends": [{"end": 0, "team": 1, "points": 1, "score": [0, 1], "stones": [[1, 0.0, 38.4]]}],
        "n_ends_played": 1, "throws": 10, "tiebreak": None, "n_shots": 10, "first_player": "A",
        "threw_first_in_end_1": 0, "stone_share": {"A": 0.0, "B": 1.0}, "delivery_faults": {"A": 2, "B": 0},
        "log": [], "decisions": [], "ice_kd": 0.9}


class Hook(unittest.TestCase):
    def test_match_ends_from_the_seat(self):
        out = H.series_stats({"you": "A", "you_side": "A", "final": {"sport_fields": MATCH}})
        self.assertEqual(out["ends"], [
            {"end": 1, "scored": "you", "points": 1, "score_you_opp": [1, 0], "in_house_you_opp": [1, 0]},
            {"end": 2, "scored": None, "points": 0, "score_you_opp": [1, 0], "in_house_you_opp": [0, 0]},
            {"end": 3, "scored": "opponent", "points": 2, "score_you_opp": [1, 2], "in_house_you_opp": [1, 2]}])
        self.assertEqual((out["n_ends_played"], out["delivery_faults_you_opp"], out["hammer_end_1"]),
                         (3, [0, 1], "opponent"))

    def test_duel_seat_b(self):
        out = H.series_stats({"you": "B", "you_side": "B", "final": {"sport_fields": DUEL}})
        self.assertEqual(out["ends"], [{"end": 1, "scored": "you", "points": 1, "score_you_opp": [1, 0],
                                        "in_house_you_opp": [1, 0]}])
        self.assertEqual(out["delivery_faults_you_opp"], [0, 2])

    def test_feed_fields_allow_list(self):
        for sf in (MATCH, DUEL):
            out = H.feed_fields({"you": "A", "final": {"sport_fields": sf}})
            self.assertFalse({"log", "decisions", "ice_kd"} & set(out), sorted(out))
            self.assertEqual(out["ends"], sf["ends"])
        self.assertEqual(H.PUBLIC_EVENTS, frozenset())

    def test_empty(self):
        self.assertEqual(H.series_stats({"you": "A", "final": {}}), {"ends": []})
        self.assertEqual(H.feed_fields({"you": "A", "final": {}}), {})


if __name__ == "__main__":
    unittest.main()
