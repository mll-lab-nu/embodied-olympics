#!/usr/bin/env python3
"""javelin's series_stats hooks (the previous-match feed of a persistent series, A4 / D1): the seat's own final from
the world's final.json, and the allow-list of sport fields it may see (never the other athletes' gripper timing
errors). Standard library only: python3 sports/javelin/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path


REL = {"t": 1.47, "pos": [-1.5, -0.4, 1.4], "speed": 9.5, "angle": 33.9, "heading": -1.0, "attitude": 30.0}
SF = {"bibs": {"A": 5},
      "standings": [{"rank": 1, "bib": 3, "marks": [14.36, 15.87], "best": 15.87},
                    {"rank": 2, "bib": 5, "marks": [None, 10.09], "best": 10.09}],
      "trials": [{"round": 1, "bib": 3, "mark": 14.36, "foul": None, "release": REL, "landing": [14.4, -0.3],
                  "part": "tip", "flight_s": 1.5, "self_collision": {"robot": {"events": 2}}},
                 {"round": 1, "bib": 5, "mark": None, "foul": "not along its axis", "release": REL},
                 {"round": 2, "bib": 5, "mark": 10.09, "foul": None, "release": REL, "landing": [10.1, 0.2],
                  "part": "tip", "flight_s": 1.2}],
      "winds": [[-1.76, 1.52], [0.13, -0.6]],
      "release_jitter_s": {"3": [-0.001, 0.0004], "5": [0.0008, -0.002]},
      "field_level": 3, "reference_m": 14.3,
      "self_collision": {"A": {"robot": {"events": 0}}}, "power": {"A": {"peak_10ms_kw": 2.6, "over_cap": 0}}}
CTX = {"you": "A", "you_side": "A", "final": {"sport_fields": SF, "state_sha": "abc"}}


class Hooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):   # loaded here, not at import: a check's simulator holds tests/ but never series_stats.py
        spec = importlib.util.spec_from_file_location("jv_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
        cls.H = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.H)

    def test_series_stats_is_the_seats_own_final(self):
        out = self.H.series_stats(CTX)
        self.assertEqual((out["bib"], out["rank"], out["best"], out["athletes"], out["winner_best"]),
                         (5, 2, 10.09, 2, 15.87))
        self.assertEqual([t["round"] for t in out["trials"]], [1, 2])
        self.assertNotIn("self_collision", json.dumps(out["trials"]))
        json.dumps(out)

    def test_feed_fields_allow_list(self):
        out = self.H.feed_fields(CTX)
        self.assertEqual(set(out), {"standings", "winds", "field_level", "reference_m", "trials", "bibs",
                                    "release_jitter_s", "power", "self_collision"})
        self.assertEqual(out["release_jitter_s"], {"5": [0.0008, -0.002]})      # its own robot's only
        self.assertEqual(len(out["trials"]), 3)                                # every trial as measured
        self.assertNotIn("self_collision", json.dumps(out["trials"]))          # not the other robots' internals
        self.assertNotIn("state_sha", json.dumps(out))

    def test_empty(self):
        self.assertEqual(self.H.series_stats({"you": "A", "final": {}}), {"bib": None, "trials": []})
        self.assertEqual(self.H.feed_fields({"you": "A", "final": {}}), {})
        self.assertEqual(self.H.PUBLIC_EVENTS, {"trial"})


if __name__ == "__main__":
    unittest.main()
