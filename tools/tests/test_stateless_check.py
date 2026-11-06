#!/usr/bin/env python3
"""tools/stateless_check.py without an image: the traces compared step by step, the traced build (realtime: after each
step; turn: after each applied action), and a whole child run on a stand-in sport whose opponent keeps module state
(caught) or keeps none (passes).

    python3 tools/tests/test_stateless_check.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import stateless_check as sc  # noqa: E402

CARRIED = {"n": 0}                       # the stand-in opponent's module state


class Match:
    def __init__(self, cfg, leak):
        self.cfg, self.leak, self.x = cfg, leak, cfg.seed

    def step(self):
        self.x = (self.x * 31 + 7) % 1000003
        if self.leak:
            CARRIED["n"] += 1
            self.x += CARRIED["n"] if CARRIED["n"] > 25 else 0     # state from an earlier match shows up later

    def apply(self, seat, cmd):
        self.x += 1

    def state_digest(self):
        return f"{self.x}"


class Sport:
    name = "standin"
    protocol = "realtime"

    def __init__(self, leak=False):
        self.leak = leak

    def build(self, cfg):
        return Match(cfg, self.leak)


def fake_play(sport, cfg, players, render=True, plugin=None, max_steps=10, max_actions=40):
    m = sport.build(cfg)
    for _ in range(max_steps):
        m.step()
    return {}


DECL = {"formats": {"solo": {"seats": ["A"], "levels": [1]}}}


class Stateless(unittest.TestCase):
    def setUp(self):
        CARRIED["n"] = 0

    def test_compare(self):
        self.assertTrue(sc.compare(["a", "b"], ["x", "y"], ["a", "b"])["same"])
        r = sc.compare(["a", "b", "c"], ["x"], ["a", "q", "c"])
        self.assertEqual((r["same"], r["first_difference"]), (False, 1))
        self.assertEqual(sc.compare(["a", "b"], ["x"], ["a"])["first_difference"], 1)     # shorter after
        self.assertFalse(sc.compare(["a"], ["a"], ["a"])["other_seed_differs"])         # a weak check is flagged

    def test_traced_build_turn_and_realtime(self):
        trace: list = []
        cfg = mock.Mock(seed=5)
        m = sc._Traced(Sport(), trace).build(cfg)
        m.step()
        m.apply("A", {})
        self.assertEqual(len(trace), 1)                     # realtime: steps only
        turn = Sport()
        turn.protocol = "turn"
        trace2: list = []
        m2 = sc._Traced(turn, trace2).build(cfg)
        m2.step()
        m2.apply("A", {})
        self.assertEqual(len(trace2), 1)                    # turn: applied actions only
        self.assertEqual(sc._Traced(turn, trace2).name, "standin")   # everything else is the sport's

    def run_child(self, leak):
        with mock.patch("core.local.play", fake_play), mock.patch("core.local.make_players", lambda *a, **k: {}):
            return sc.child("plugin.py", "solo", "1", "high", 20, sport=Sport(leak), decl=DECL)

    def test_a_stateless_opponent_passes(self):
        r = self.run_child(False)
        self.assertTrue(r["same"], r)
        self.assertEqual(r["steps"], 20)
        self.assertTrue(r["other_seed_differs"])

    def test_an_opponent_with_module_state_fails(self):
        r = self.run_child(True)
        self.assertFalse(r["same"])
        self.assertEqual(r["first_difference"], 0)          # the third match starts with 40 carried steps


if __name__ == "__main__":
    unittest.main(verbosity=1)
