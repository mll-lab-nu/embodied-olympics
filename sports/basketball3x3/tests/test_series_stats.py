#!/usr/bin/env python3
"""basketball3x3's series_stats hook (the previous-match feed of a persistent series: framework/run/series_feed.py;
STANDARDS A4-persist, D1-feed): per check ball how it ended, per robot the box score and the falls, per team the points
and team fouls, seen from the seat's side, from the world's final.json (no replay); the public world events and the
allow-list of final.json sport_fields (no release parameters, nothing of the other side's commands or control).
Standard library only: python3 sports/basketball3x3/tests/test_series_stats.py"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bb3_series_stats", HERE / "series_stats.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

BOX = {"points": 4, "fga": 3, "fgm": 2, "two_pa": 3, "two_pm": 2, "passes": 1, "catches": 1, "steals": 0, "blocks": 0,
       "rebounds": 0, "turnovers": 1, "fouls": 0, "falls": 1, "dribbles": 0, "slips": 0, "distance_m": 12.3456}
ROBOTS = ("A1", "A2", "A3", "B1", "B2", "B3")
# the shape of plugin.BasketballMatch.final_fields (world.summary: stops, stats); the stoppages' check_ball is the
# number of the next check ball (the same one when replayed); the 16th's end is the end row's `last`
SF = {"first": "A", "format": "duel", "level": None, "world_revision": "basketball3x3-low-16+core-0.5.26",
      "check_balls": {"played": 16, "of": 16, "replays": 1}, "score": {"A": 4, "B": 3}, "end_reason": "check_balls",
      "level_score": False, "level_end": None, "team_fouls": {"A": 1, "B": 0}, "penalty_points": {"A": 0, "B": 0},
      "summary": {"score": {"A": 4, "B": 3}, "winner": "A", "end_reason": "check_balls", "steps": 8000,
                  "check_balls": {"played": 16, "of": 16, "replays": 1, "first": "A"},
                  "team_fouls": {"A": 1, "B": 0}, "penalty_points": {"A": 0, "B": 0},
                  "stops": [
                      {"kind": "basket", "restart": "B", "score": {"A": 2, "B": 0}, "k": 419, "reviewed": True,
                       "replay": False, "check_ball": 2, "why": "made basket", "robot": "A1", "team": "A",
                       "points": 2, "unit": True},
                      {"kind": "foul", "restart": "B", "score": {"A": 2, "B": 0}, "k": 600, "reviewed": True,
                       "replay": True, "check_ball": 2, "why": "pushing", "robot": "A2", "fouled": "B1",
                       "team_fouls": {"A": 1, "B": 0}, "penalty": 0, "rule": "contact", "approach": 0.577,
                       "unit": True},
                      {"kind": "violation", "restart": "A", "score": {"A": 2, "B": 0}, "k": 1000, "reviewed": True,
                       "replay": False, "check_ball": 3, "why": "shot_clock", "unit": True},
                      {"kind": "end", "how": "check_balls", "winner": "A", "score": {"A": 4, "B": 3}, "k": 8000,
                       "unit": True, "check_balls": 16, "after": "check_balls",
                       "last": {"kind": "basket", "why": "made basket", "robot": "A3", "team": "A", "points": 2}}],
                  "stats": {r: {**BOX, "secret_new_stat": 9} for r in ROBOTS},
                  "owners": {r: [[0, "legs", "walk->plan", "reset to the agent"]] for r in ROBOTS},
                  "self_collisions": {r: {"pairs": 3} for r in ROBOTS}},
      "refused_commands": {r: 2 for r in ROBOTS},
      "walker_usage": {r: {"falcon_share": 0.0} for r in ROBOTS},
      "walker": {"entrants": "none", "from": "task"},
      "walker_refused": {"A1": 1, "B2": 5},
      "safe_action": {"stands": {"A1": 1, "B1": 2}, "parks": {"B2": 1}, "silence_s": 2.0},
      "falcon_legs_steps": {}, "plain_hold_steps": {r: {"placement": 25} for r in ROBOTS},
      "plain_holds": {"exit": {"B3": 1}},
      "getting_up": {r: {"got_up": 0, "down_s": 1.5} for r in ROBOTS},
      "saturation": {r: {"q": {"left_knee_joint": 3}} for r in ROBOTS},
      "forfeit": {"seat": "B", "team": "B", "why": "SECRET reason"},
      "new_internal_field": {"B1": "SECRET"}}


def ctx(side, sf=SF):
    return {"you_side": side, "you": side, "dt": 0.02, "events": [], "sides": {"A": "A", "B": "B"},
            "header": {"seats": ["A", "B"], "format": "duel"}, "final": {"sport_fields": copy.deepcopy(sf)}}


class Stats(unittest.TestCase):
    def test_check_balls_seen_from_side_b(self):
        out = H.series_stats(ctx("B"))
        cb = out["check_balls"]
        self.assertEqual([(r["n"], r["kind"]) for r in cb], [(1, "basket"), (2, "foul"), (2, "violation"),
                                                             (16, "basket")])
        self.assertEqual(cb[0]["scored_by"], "opponent")
        self.assertEqual(cb[0]["score_you_opp"], [0, 2])
        self.assertEqual(cb[0]["t"], 8.38)
        self.assertEqual(cb[0]["next_check_ball_to"], "you")
        self.assertEqual((cb[1]["by"], cb[1]["fouled"], cb[1]["rule"], cb[1]["replay"]), ("opponent", "B1",
                                                                                          "contact", True))
        self.assertEqual(cb[3]["scored_by"], "opponent")
        self.assertNotIn("next_check_ball_to", cb[3])
        self.assertEqual(out["ends"], {"basket:made basket": 2, "foul:pushing": 1, "violation:shot_clock": 1})

    def test_per_robot_and_team(self):
        out = H.series_stats(ctx("A"))
        self.assertEqual(list(out["per_robot"]), ["you", "opponent"])
        self.assertEqual(sorted(out["per_robot"]["you"]), ["A1", "A2", "A3"])
        row = out["per_robot"]["opponent"]["B2"]
        self.assertEqual(row["distance_m"], 12.35)
        self.assertEqual((row["got_up"], row["down_s"]), (0, 1.5))
        self.assertNotIn("secret_new_stat", row)
        self.assertEqual(out["per_team"], {"you": {"points": 4, "team_fouls": 1, "team_foul_points": 0},
                                           "opponent": {"points": 3, "team_fouls": 0, "team_foul_points": 0}})
        self.assertEqual(out["check_balls_played"], {"played": 16, "of": 16, "replays": 1})
        self.assertEqual((out["first_check_ball"], out["end_reason"]), ("you", "check_balls"))
        json.dumps(out)

    def test_empty(self):
        self.assertEqual(H.series_stats({"you_side": "A", "final": {}}),
                         {"check_balls": [], "ends": {}, "per_robot": {}, "per_team": {}})


class Feed(unittest.TestCase):
    """LEAKAUDIT / SERIESFEED (11-04): the public events and the allow-list of final.json sport_fields."""

    def test_public_events_cover_the_world_and_hide_releases(self):
        src = (HERE / "world.py").read_text()
        world = set(re.findall(r'self\.event\("([a-z_]+)"', src))
        self.assertEqual(world - H.PRIVATE_EVENTS, set(H.PUBLIC_EVENTS), "classify every new world event")
        self.assertFalse(H.PRIVATE_EVENTS & set(H.PUBLIC_EVENTS))
        self.assertIn("release", H.PRIVATE_EVENTS)          # speed, angle, heading, height, hand of every throw
        self.assertIn("refused", H.PRIVATE_EVENTS)          # a robot's refused command

    def test_feed_fields_allow_list(self):
        for side, other in (("A", "B"), ("B", "A")):
            ff = H.feed_fields(ctx(side))
            txt = json.dumps(ff)
            for k in ("new_internal_field", "forfeit", "world_revision", "walker"):
                self.assertNotIn(k, ff)
            self.assertNotIn("SECRET", txt)
            self.assertNotIn("secret_new_stat", txt)
            self.assertEqual(ff["score"], {"A": 4, "B": 3})
            self.assertEqual(len(ff["summary"]["stops"]), 4)                  # the referee's calls: public
            self.assertEqual(ff["summary"]["stats"][other + "1"], BOX)        # every robot's box score: public
            self.assertEqual(set(ff["getting_up"]), set(ROBOTS))              # falls: public
            for k in ("refused_commands", "walker_usage", "plain_hold_steps", "saturation"):
                self.assertEqual(sorted(ff[k]), [side + "1", side + "2", side + "3"], k)   # own robots only
            for k in ("owners", "self_collisions"):
                self.assertEqual(sorted(ff["summary"][k]), [side + "1", side + "2", side + "3"], k)
            self.assertFalse(any(r.startswith(other) for d in ff["safe_action"].values() for r in d))
            self.assertFalse(any(r.startswith(other) for r in ff.get("walker_refused", {})))
            self.assertFalse(any(r.startswith(other) for r in (ff.get("plain_holds") or {}).get("exit", {})))

    def test_feed_fields_without_sport_fields(self):
        self.assertEqual(H.feed_fields({"you_side": "A", "final": {}}), {})


if __name__ == "__main__":
    unittest.main()
