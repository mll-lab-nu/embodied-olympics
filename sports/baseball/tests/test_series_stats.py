#!/usr/bin/env python3
"""baseball's series_stats hook (the previous-match feed of a persistent series, A4-persist / D1-feed, Chi 11-04): the
seat's batting and pitching, the half-innings, and the part of sport_fields it may see. Standard library only:
python3 sports/baseball/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("bb_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

PITCHES = [{"k": 10, "inning": 1, "batting": "A", "result": "ball", "speed": 8.1, "cross": [0.05, 0.2], "swung": False, "zone": 0.0},
           {"k": 20, "inning": 1, "batting": "A", "result": "in_play", "speed": 8.4, "cross": [0.0, 0.5], "swung": True, "zone": 1.0},
           {"k": 30, "inning": 1, "batting": "opponent", "result": "called_strike", "speed": 9.0, "cross": [0.1, 0.4], "swung": False, "zone": 1.0},
           {"k": 40, "inning": 1, "batting": "opponent", "result": "swinging_strike", "speed": 9.2, "cross": [0.2, 0.6], "swung": True, "zone": 0.0}]
DECISIONS = [{"t": 1.0, "inning": 1, "top": True, "kind": "count", "who": 0, "text": "ball: 1-0, 0 out"},
             {"t": 9.0, "inning": 1, "top": True, "kind": "run", "who": 0, "text": "run (A 1, B 0)"},
             {"t": 12.0, "inning": 1, "top": True, "kind": "half_over", "who": "A", "text": "3 outs"},
             {"t": 20.0, "inning": 1, "top": False, "kind": "half_over", "who": "B", "text": "the 5th run"}]
SF = {"runs": {"A": 1, "opponent": 5}, "pitches": PITCHES, "decisions": DECISIONS, "level": 3, "umpire_errors": [],
      "game": {"innings": 2, "runs": {"A": 1, "B": 5}},
      "stats": {"A": {"plate_appearances": 4, "hits": 1, "walks": 1, "hbp": 0, "runs": 1, "outs": {"strikeout": 2}},
                "opponent": {"plate_appearances": 6, "hits": 3, "walks": 0, "hbp": 0, "runs": 5, "outs": {}}},
      "opponent": {"level": 3, "refused": {"x": 1}, "throws": {"quick": 2}},
      "self_collision": {"0": {"body": {"events": 1}}},
      "power": {"cap_w": {"peak": 2700.0}, "sides": {"A": {"b1": {"peak_w": 1.0}}, "opponent": {"b1": {"peak_w": 2.0}}}},
      "walker_usage": {"A": {"pitcher": {"steps": 5}}}}


class Hook(unittest.TestCase):
    def test_batting_pitching_halves(self):
        out = H.series_stats({"you_side": "A", "final": {"sport_fields": SF}})
        you, opp = out["batting"]["you"], out["batting"]["opponent"]
        self.assertEqual((you["pitches_faced"], you["swings"], you["in_play"]), (2, 1, 1))
        self.assertEqual((you["plate_appearances"], you["hits"], you["walks"], you["strikeouts"]), (4, 1, 1, 2))
        self.assertEqual((opp["runs"], opp["strikeouts"]), (5, 0))
        self.assertEqual(out["pitching"]["you"], {"pitches": 2, "strikes": 2, "strike_rate": 1.0})       # thrown to B
        self.assertEqual(out["pitching"]["opponent"], {"pitches": 2, "strikes": 1, "strike_rate": 0.5})
        self.assertEqual(out["half_innings"], [{"inning": 1, "top": True, "batting": "you", "runs": 1, "ended": "3 outs"},
                                               {"inning": 1, "top": False, "batting": "opponent", "runs": 0,
                                                "ended": "the 5th run"}])
        self.assertEqual(out["runs"], {"you": 1, "opponent": 5})

    def test_feed_public_and_own_only(self):
        ff = H.feed_fields({"you_side": "A", "final": {"sport_fields": SF}})
        self.assertNotIn("opponent", ff)                         # the platform opponent's own record
        self.assertNotIn("self_collision", ff)
        self.assertEqual(ff["power"]["sides"], {"A": {"b1": {"peak_w": 1.0}}})
        self.assertEqual(ff["walker_usage"], {"A": {"pitcher": {"steps": 5}}})
        mine = [p for p in ff["pitches"] if p["batting"] == "opponent"]     # thrown by A: in full
        theirs = [p for p in ff["pitches"] if p["batting"] == "A"]          # thrown by the opponent: the call only
        self.assertEqual(mine, PITCHES[2:])
        self.assertEqual(theirs, [{k: p[k] for k in ("k", "inning", "batting", "result", "swung")} for p in PITCHES[:2]])
        for k in ("runs", "game", "decisions", "stats", "umpire_errors", "level"):
            self.assertEqual(ff[k], SF[k])

    def test_empty(self):
        out = H.series_stats({"you_side": "A", "final": {}})
        self.assertEqual(out["half_innings"], [])
        self.assertEqual(H.feed_fields({"you_side": "A", "final": {}}), {})


if __name__ == "__main__":
    unittest.main()
