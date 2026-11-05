#!/usr/bin/env python3
"""amfootball's series_stats hook (the previous-match feed of a persistent series, PERSIST4 11-03): per robot and per
team from the world's summary, seen from the seat's side; scoring plays with their match time; stoppages by kind.
Standard library only: python3 sports/amfootball/tests/test_series_stats.py"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("ff_series_stats", Path(__file__).resolve().parents[1] / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

SUMMARY = {"score": {"A": 6, "B": 0},
           "stats": {"A1": {"carries": 2, "run_m": 12.345, "passes": 3, "completions": 1, "catches": 0,
                            "interceptions": 0, "touchdowns": 0, "tackles": 0, "fumbles": 1, "recoveries": 0, "falls": 1, "fouls": 0, "injured": 0},
                     "B2": {"carries": 0, "run_m": 3.0, "passes": 0, "completions": 0, "catches": 0,
                            "interceptions": 0, "touchdowns": 0, "tackles": 2, "fumbles": 0, "recoveries": 1, "falls": 0, "fouls": 1,
                            "injured": 0}},
           "team_stats": {"A": {"plays": 5, "touchdowns": 1, "tries": 1, "tries_good": 0},
                          "B": {"plays": 4, "turnovers": 1}},
           "scoring": [{"k": 1500, "team": "A", "kind": "touchdown", "robot": "A3", "period": 1}],
           "stops": [{"kind": "dead_ball", "k": 10}, {"kind": "dead_ball", "k": 90}, {"kind": "full_time", "k": 9}]}


class Hook(unittest.TestCase):
    def test_seen_from_side_b(self):
        out = H.series_stats({"you_side": "B", "final": {"sport_fields": {"summary": SUMMARY}}, "dt": 0.02,
                              "events": [], "sides": {"A": "B"}, "you": "A"})
        self.assertEqual(list(out["per_robot"]), ["you", "opponent"])
        self.assertEqual(out["per_robot"]["you"]["B2"]["tackles"], 2)
        self.assertEqual(out["per_robot"]["opponent"]["A1"]["fumbles"], 1)
        self.assertEqual(out["per_robot"]["opponent"]["A1"]["run_m"], 12.3)
        self.assertEqual(out["per_team"]["opponent"]["touchdowns"], 1)
        self.assertEqual(out["scoring_plays"], [{"k": 1500, "team": "opponent", "kind": "touchdown", "robot": "A3",
                                                 "period": 1, "t": 30.0}])
        self.assertEqual(out["stoppages"], {"dead_ball": 2, "full_time": 1})

    def test_empty_summary(self):
        self.assertEqual(H.series_stats({"you_side": "A", "final": {}}), {"per_robot": {}, "per_team": {}})


class Feed(unittest.TestCase):
    """LEAKAUDIT / SERIESFEED (11-04): the public events and the allow-list of final.json sport_fields."""

    def test_public_events_cover_the_world_and_hide_commands(self):
        import re
        here = Path(__file__).resolve().parents[1]
        src = "".join(p.read_text() for p in (here / "af_world.py", here / "af_referee.py") if p.exists())
        world = set(re.findall(r'self\.event\("([a-z_]+)"', src))
        private = {"snap_refused", "kick_refused", "try_choice"}            # a refused act; a team's choice (its spot is public)
        self.assertEqual(world - private, set(H.PUBLIC_EVENTS), "classify every new world event")
        self.assertFalse(private & set(H.PUBLIC_EVENTS))

    def test_series_feed_reads_the_public_events(self):
        import sys
        repo = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(repo))
        try:
            from framework.run import series_feed as sf
        except ImportError:                                 # the sport tests' image without the framework: skipped
            return
        if not hasattr(sf, "public_events"):                # before series-feed-v2 (#650)
            return
        pub = sf.public_events("amfootball")
        self.assertIn("touchdown", pub)
        self.assertNotIn("snap_refused", pub)

    def test_feed_fields_allow_list(self):
        st = {"carries": 2, "run_m": 12.0, "passes": 3, "guard_min_m": 0.05, "new_count": 1}
        final = {"sport_fields": {"level": None, "first": "A", "half_s": 600, "score": {"A": 6, "B": 0},
                                  "end_reason": "time", "world_revision": "amfootball-rc-4", "new_internal": 1,
                                  "forfeit": {"seat": "B", "why": "SECRET"},
                                  "seats": {"A": {"refused_robot": 1}, "B": {"refused_robot": 7}},
                                  "summary": {**SUMMARY, "stats": {"A1": dict(st), "B1": dict(st)},
                                              "new_summary_key": 1}}}
        ff = H.feed_fields({"final": final, "you_side": "A", "you": "A"})
        self.assertNotIn("new_internal", ff)
        self.assertNotIn("forfeit", ff)
        self.assertNotIn("new_summary_key", ff["summary"])
        self.assertEqual(ff["seats"], {"A": {"refused_robot": 1}})
        self.assertEqual(ff["summary"]["stats"]["A1"], st)                       # the seat's own: all
        self.assertEqual(set(ff["summary"]["stats"]["B1"]), {"carries", "run_m", "passes"})
        self.assertEqual(ff["summary"]["scoring"], SUMMARY["scoring"])
        self.assertNotIn("SECRET", str(ff))
        pr = H.series_stats({"final": final, "you_side": "A", "dt": 0.02})["per_robot"]
        self.assertEqual(set(pr["opponent"]["B1"]), {"carries", "run_m", "passes"})


if __name__ == "__main__":
    unittest.main()
