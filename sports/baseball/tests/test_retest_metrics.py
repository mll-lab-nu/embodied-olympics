#!/usr/bin/env python3
"""baseball's growth re-test record metrics (retest_metrics.py features; retest.toml [[node]]): the seat's falls by
the half-inning it played, its pitches, swings, hits, runs and the outs its defence made. Standard library only:
python3 sports/baseball/tests/test_retest_metrics.py"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("bb_retest_metrics", Path(__file__).resolve().parents[1] / "retest_metrics.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

PITCHES = [{"k": 10, "batting": "A", "result": "ball", "swung": False},
           {"k": 20, "batting": "A", "result": "foul", "swung": True},
           {"k": 30, "batting": "A", "result": "swinging_strike", "swung": True},
           {"k": 40, "batting": "opponent", "result": "called_strike", "swung": False},
           {"k": 50, "batting": "opponent", "result": "ball", "swung": False},
           {"k": 60, "batting": "opponent", "result": "in_play", "swung": True}]
DECISIONS = [{"t": 100.0, "inning": 1, "top": True, "kind": "half_over", "who": "A", "text": "3 outs"},
             {"t": 200.0, "inning": 1, "top": False, "kind": "half_over", "who": "B", "text": "the 5th run"}]
FINAL = {"sport_fields": {"pitches": PITCHES, "decisions": DECISIONS, "runs": {"A": 1, "opponent": 5},
                          "stats": {"A": {"hits": 2, "outs": {"strikeout": 2, "other": 1}},
                                    "opponent": {"hits": 3, "outs": {"fly": 1}}}}}
DT = M.PHYSICS_DT
EVENTS = [{"ev": "fall", "robot": 0, "n": int(50 / DT)},      # top half (A bats): the batter is A's
          {"ev": "fall", "robot": 1, "n": int(60 / DT)},      # top half: the pitcher is the opponent's
          {"ev": "fall", "robot": 1, "n": int(150 / DT)},     # bottom half (B bats): the pitcher is A's
          {"ev": "fall", "robot": 6, "n": int(160 / DT)},     # bottom half: a runner is the opponent's
          {"ev": "up", "robot": 6, "n": int(170 / DT)}]


class Features(unittest.TestCase):
    def test_seat_a(self):
        f = M.features(FINAL, EVENTS, "A")
        self.assertEqual((f["falls"], f["no_fall"]), (2, False))
        self.assertEqual((f["pitches"], f["strikes"]), (3, 2))          # the pitches the opponent batted against
        self.assertEqual((f["swings"], f["contacts"]), (2, 1))
        self.assertEqual((f["hits"], f["runs"], f["scored"]), (2, 1, True))
        self.assertEqual((f["outs_made"], f["halves_fielded"]), (1, 1))

    def test_no_pitches(self):
        self.assertEqual(M.features({"sport_fields": {}}, [], "A"), {})


if __name__ == "__main__":
    unittest.main()
