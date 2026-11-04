#!/usr/bin/env python3
"""athletics' series_stats and feed_fields hooks (the previous-meeting feed of a persistent series; STANDARDS A4-persist,
D1-feed): each race's result from the world's final.json, and the allow-list of sport_fields a seat reads. Standard
library only: python3 sports/athletics/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("ath_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

R = {"lane": 4, "status": "finished", "time": 47.8, "reason": None, "progress_m": 110.0, "hurdles_down": 3,
     "reaction_s": 0.16}
SOLO = {"event": "110mh", "action_level": "low", "rounds": ["race 1", "race 2", "race 3"],
        "results": [{"A": R}, {"A": {**R, "status": "dq", "time": None, "reason": "TR17.3.1: left lane 4",
                                     "progress_m": 31.2}}],
        "best_time": {"A": 47.8}, "best_progress_m": {"A": 110.0}, "attempt_times_s": {"A": [47.8, 150.0, 150.0]},
        "mean_time_s": {"A": 115.933333}, "countback_s": {"A": [47.8, 150.0, 150.0]}, "race_wins": None,
        "world_revision": "athletics-7", "owner_switches": {"A": {"legs": 2}}, "forfeit": None}
DUEL = {"event": "100m", "rounds": ["heat", "semi-final", "final"],
        "results": [{"A": {**R, "time": 35.0}, "B": {**R, "lane": 5, "time": 34.6}}],
        "race_wins": {"A": 0, "B": 1}, "best_time": {"A": 35.0, "B": 34.6},
        "owner_switches": {"A": {"legs": 1}, "B": {"legs": 7}}, "secret_internal": 1}


class Hook(unittest.TestCase):
    def test_solo_races(self):
        out = H.series_stats({"you_side": "A", "final": {"sport_fields": SOLO}})
        self.assertEqual(out["races"][0], {"race": 1, "round": "race 1", "you": R})
        self.assertEqual(out["races"][1]["you"]["status"], "dq")
        self.assertEqual((out["mean_time_s"], out["best_time"]), (115.933333, 47.8))
        self.assertEqual(out["attempt_times_s"], [47.8, 150.0, 150.0])

    def test_duel_sides(self):
        out = H.series_stats({"you_side": "B", "final": {"sport_fields": DUEL}})
        self.assertEqual(out["races"][0]["you"]["time"], 34.6)
        self.assertEqual(out["races"][0]["opponent"]["time"], 35.0)
        self.assertEqual((out["race_wins"], out["race_wins_opponent"]), (1, 0))

    def test_empty(self):
        self.assertEqual(H.series_stats({"you_side": "A", "final": {}}), {"races": []})

    def test_feed_fields_allow_list(self):
        out = H.feed_fields({"you_side": "A", "final": {"sport_fields": DUEL}})
        self.assertNotIn("secret_internal", out)                   # a field not listed reaches no seat
        self.assertEqual(out["owner_switches"], {"A": {"legs": 1}})  # the arbiter's record: the seat's own robot only
        self.assertEqual(out["results"], DUEL["results"])            # the referee's results: public
        self.assertEqual(H.feed_fields({"you_side": "A", "final": {}}), {})


if __name__ == "__main__":
    unittest.main()
