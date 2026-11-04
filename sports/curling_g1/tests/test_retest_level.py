#!/usr/bin/env python3
"""curling_g1's retest-only level 21 (GROWTH, as badminton_g1 #665): in format match the red team is the practice
player (plugin.RetestMatch: practice_player/ Player, mode strong, its own true state); never a level a seat is offered;
refused in the duel. python3 sports/curling_g1/tests/test_retest_level.py"""
from __future__ import annotations

import sys
import tomllib
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import plugin as P  # noqa: E402
import retest_metrics as RM  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

DECL = tomllib.loads((HERE / "sport.toml").read_text())


def cfg(seed, fmt="match", level=21):
    seats = ("A",) if fmt == "match" else ("A", "B")
    return MatchConfig(sport="curling_g1", format=fmt, seats=seats, seed=seed, first="A", action_level="low",
                       level=level)


class RetestLevel(unittest.TestCase):
    def test_declared_and_never_offered(self):
        self.assertEqual(P.RETEST_LEVELS, (21,))
        self.assertNotIn(21, DECL["formats"]["match"]["levels"])
        self.assertNotIn(21, DECL["official"]["levels"])
        self.assertIn("practice_player", DECL["package"]["private_official"])

    def test_the_practice_player_throws_for_red(self):
        m = P.CurlingMatch(cfg(9101))            # seed 9101: the player has the hammer, so red throws first
        self.assertIsInstance(m.g, P.RetestMatch)
        self.assertEqual(m.hammer1, 0)
        (r,) = m.g.log
        self.assertEqual((r["team"], r["plan"]), (1, "practice_player"))
        self.assertFalse((r.get("release") or {}).get("fault"))
        self.assertNotIn("noise_cancelled", r)   # the world adds its noise; the practice player cancels its own draw
        self.assertEqual(m.final_fields()["level"], 21)
        self.assertEqual(P.SPORT.spec(m.cfg, "A", m)["match"]["opponent"], "the practice player (a retest-only level)")
        f = RM.features({"sport_fields": m.final_fields()}, [], "A")
        self.assertEqual(f, {})                  # before the seat's first stone: nothing to measure
        self.assertEqual(RM.features({"sport_fields": m.final_fields()}, [], "B"),   # red's side: one legal stone
                         {"throws_own": 1, "legal_throws": 1, "falls": 0, "no_fall": True, "ends_n": 0,
                          "scoring_ends": 0})

    def test_duel_refuses_it(self):
        with self.assertRaises(ValueError):
            P.CurlingMatch(cfg(1, fmt="duel"))

    def test_official_levels_unchanged(self):
        m = P.CurlingMatch(cfg(9101, level=3))
        self.assertNotIsInstance(m.g, P.RetestMatch)


if __name__ == "__main__":
    unittest.main()
