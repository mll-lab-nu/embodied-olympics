#!/usr/bin/env python3
"""Unit tests of tools/ci/runner/tiers.py (the golden tiers and the shard plan of fw-ci): python3.11+ tools/ci/test_tiers.py"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "runner"))
import tiers  # noqa: E402


class Tiers(unittest.TestCase):
    def test_the_data_matches_the_tree(self):
        self.assertEqual(tiers.check(), 0)

    def test_modes(self):
        c = tiers.cfg()
        for s in tiers.golden_sports():
            with self.subTest(s):
                full, pr, rep = (tiers.cases(s, m, c) for m in ("full", "pr", "rep"))
                self.assertTrue(pr and set(pr) <= set(full))                 # a sport keeps at least one case
                self.assertTrue(set(rep) <= set(full))
                self.assertFalse(set(pr) & set(c.get("long", {}).get(s, [])) and len(full) > 1)
        self.assertIn("eightball-L3-s1", tiers.cases("billiards_g1", "full", c))
        self.assertNotIn("eightball-L3-s1", tiers.cases("billiards_g1", "pr", c))

    def test_plan_covers_each_item_once(self):
        scopes = ({"golden": "all", "golden_mode": "full", "sport_tests": "all", "smoke": "all"},
                  {"golden": "all", "golden_mode": "rep", "sport_tests": [], "smoke": "all"},
                  {"golden": ["javelin", "drone"], "golden_mode": "pr", "sport_tests": ["javelin", "drone"],
                   "smoke": ["javelin", "drone"]})
        for sc in scopes:
            with self.subTest(sc=sc):
                sh = tiers.plan(sc)
                self.assertLessEqual(len(sh), tiers.cfg()["max_shards"])
                golden = [s for x in sh for s in x["golden"].split(",") if s]
                tests = [s for x in sh for s in x["tests"].split(",") if s]
                self.assertEqual(len(golden), len(set(golden)))
                self.assertEqual(len(tests), len(set(tests)))
                self.assertEqual(sum(1 for x in sh if x["smoke"]), 1)
                want = tiers._sel(sc["golden"], tiers.golden_sports())
                self.assertEqual(sorted(golden), sorted(s for s in want if tiers.cases(s, sc["golden_mode"])))
                self.assertEqual(sorted(tests), sorted(tiers._sel(sc["sport_tests"], tiers.sport_test_sports())))

    def test_nothing_to_do_is_no_shard(self):
        self.assertEqual(tiers.plan({"golden": [], "golden_mode": "pr", "sport_tests": [], "smoke": []}), [])


if __name__ == "__main__":
    unittest.main()
