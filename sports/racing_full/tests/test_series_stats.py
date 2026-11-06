#!/usr/bin/env python3
"""racing_full's series_stats hook (the previous-match feed of a persistent series): series_stats(ctx), the seat's
statistics of the previous race, and feed_fields(ctx), the allow-listed part of final.json sport_fields the seat sees
(D1-feed). From a synthetic final.json, no simulation. Standard library only:
python3 sports/racing_full/tests/test_series_stats.py (tests/test_race.py also checks both on a real race)."""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("rf_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)


def row(car, place, status="finished", laps=10, contacts=0):
    return {"place": place, "car": car, "number": place, "grid": place, "status": status, "why": None, "laps": laps,
            "race_time_s": 540.0 + place, "penalties_s": 0.0, "total_s": 540.0 + place, "best_lap_s": 52.1234,
            "classified": True, "points": [25, 18, 15, 12, 10, 8][place - 1], "track_limits": 0,
            "at_fault_contacts": contacts, "distance_m": 29000.0, "lap_times_s": [53.0] * laps}


SF = {"config": {"seed": 4242, "fmt": "race", "level": 0, "laps": 10, "grid": list("ABCDEF"),
                 "field": list("ABCDEF"), "practice": None},
      "level": 0, "t_plan_s": 52.5, "circuit_length_m": 2900.0, "continuous": {"A": 1.0}, "passed": None,
      "race_scores": {"A": 25}, "world_digest": "sha256:feed",
      "classification": [row(c, i + 1) for i, c in enumerate("ABCDEF")],
      "results": [{"why": "all cars finished or out", "time_s": 560.0, "t_green_s": 12.0, "t_chequered_s": 552.0,
                   "calls": [{"type": "contact", "car": "C", "other": "D", "gap_m": 1.2},
                             {"type": "track_limits", "car": "E"}, {"type": "finished", "car": "A"}]}]}


class Hook(unittest.TestCase):
    def test_series_stats_race(self):
        out = H.series_stats({"you_side": "C", "final": {"sport_fields": SF}})
        self.assertEqual(out["format"], "race")
        self.assertEqual(out["your_result"]["car"], "C")
        self.assertEqual(len(out["classification"]), 6)
        self.assertEqual(len(out["your_lap_times_s"]), 10)
        self.assertEqual(out["your_calls"], [{"type": "contact", "car": "C", "other": "D", "gap_m": 1.2}])
        self.assertEqual(out["calls_per_car"], {"C": {"contact": 1}, "E": {"track_limits": 1}})

    def test_feed_fields_allow_list(self):
        ff = H.feed_fields({"you_side": "C", "final": {"sport_fields": dict(SF, new_world_key=1)}})
        self.assertLessEqual(set(ff), set(H.TOP_PUBLIC) | {"config"})
        self.assertNotIn("new_world_key", ff)
        self.assertNotIn("world_digest", ff)
        self.assertEqual(ff["config"], {"fmt": "race", "level": 0, "laps": 10, "grid": list("ABCDEF"),
                                        "field": list("ABCDEF")})
        self.assertNotIn("4242", json.dumps(ff))              # never the world seed
        self.assertEqual(len(ff["classification"]), 6)

    def test_empty(self):
        self.assertEqual(H.feed_fields({"you_side": "A", "final": {}}), {})
        self.assertEqual(H.series_stats({"you_side": "A", "final": {}}), {"format": None, "results": []})


if __name__ == "__main__":
    unittest.main()
