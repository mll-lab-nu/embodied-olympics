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

    def test_rep_sports_follow_the_change(self):
        self.assertEqual(tiers.rep_sports(["core/game.py"]), "all")
        self.assertEqual(tiers.rep_sports(["bodies/servo.py"]), "all")             # the library: every robot
        self.assertEqual(tiers.rep_sports(["bodies/ssl_robot/model.py"]), ["soccer_ssl"])
        self.assertIn("javelin", tiers.rep_sports(["bodies/unitree_g1/body.toml"]))
        self.assertNotIn("soccer_ssl", tiers.rep_sports(["bodies/unitree_g1/body.toml"]))
        self.assertEqual(tiers.rep_sports([".github/workflows/fw-ci-jobs.yml"]), tiers.cfg()["canary"]["sports"])
        self.assertEqual(tiers.rep_sports(["core/tests/test_core.py"]), [])
        self.assertEqual(tiers.rep_sports(None), "all")

    def test_core_units_cover_every_function_once(self):
        f = "core/tests/test_core.py"
        units = tiers.core_units([f, "core/tests/test_draws.py"])
        names = [n for ph, _, ff, fn, _x in units if ff == f for n in fn.split(",") if n]
        self.assertEqual(sorted(names), sorted(tiers.test_functions(f)))
        self.assertTrue(any(ph == "serial" for ph, *_ in units))
        self.assertIn(("parallel", 13.0, "core/tests/test_draws.py", "", ""), units)

    def test_core_skip(self):
        """[core.skip]: the skipped function leaves the file's units and becomes a unit of phase skip with its reason;
        the file's other functions run (and its run "again, alone" names them); a name not in the file, or an entry
        without a reason, is refused in one line. The repository's own entry is valid."""
        f = "core/tests/test_package.py"
        names = tiers.test_functions(f)
        t = tiers.seconds()
        t["core"]["skip"] = {f: {names[0]: "a known failure (test)"}}
        units = tiers.core_units([f], t)
        run = [n for ph, _, ff, fn, _x in units if ph != "skip" for n in fn.split(",") if n]
        self.assertEqual(sorted(run), sorted(names[1:]))
        self.assertEqual([u for u in units if u[0] == "skip"], [("skip", 0.0, f, names[0], "a known failure (test)")])
        self.assertTrue(all(x == "whole:" + ",".join(names[1:]) for ph, _, _, _, x in units if ph != "skip"))
        for bad, why in (({f: {"test_no_such_function": "x"}}, "no such function test_no_such_function"),
                         ({f: {names[0]: ""}}, "has no reason"), ({f: {names[0]: 3}}, "has no reason"),
                         ({f: "x"}, "a table of function")):
            t["core"]["skip"] = bad
            with self.assertRaises(SystemExit) as e:
                tiers.core_units([f], t)
            self.assertIn(why, str(e.exception))
        real = tiers.core_skips()
        self.assertIn("test_sports_manifests", real.get(f, {}))
        self.assertIn("next lock revision", real[f]["test_sports_manifests"])
        self.assertIn(("skip", 0.0, f, "test_sports_manifests", real[f]["test_sports_manifests"]),
                      tiers.core_units([f]))

    def test_nothing_to_do_is_no_shard(self):
        self.assertEqual(tiers.plan({"golden": [], "golden_mode": "pr", "sport_tests": [], "smoke": []}), [])


if __name__ == "__main__":
    unittest.main()
