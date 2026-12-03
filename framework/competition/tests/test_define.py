#!/usr/bin/env python3
"""`eo comp define` (framework/competition/define.py) on the dry run's demo Tasks and stand-in entrants: an Open Arena
duel round robin, a solo open board, a persistent board of N rounds of disjoint pairs; each definition validates and
plans. python3 framework/competition/tests/test_define.py"""
from __future__ import annotations

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.competition import define, dryrun, model, records, validate  # noqa: E402
from framework.competition.driver import Driver  # noqa: E402


def catalog():
    recs = [r for t in dryrun.demo_tasks().values() for r in t] + list(dryrun.demo_entries().values())
    return model.RecordCatalog(records.RecordSet(recs))


class Define(unittest.TestCase):
    def setUp(self):
        self.cat = catalog()
        self.tasks = dryrun.demo_tasks()
        self.ents = [self.cat.entry({"entry": e["entry_id"]}) for e in dryrun.demo_entries().values()][:4]

    def task(self, key):
        return self.cat.task({"key": key, "release": self.tasks[key][2]["release"]})

    def check_and_plan(self, rec, task):
        comp = model.Competition(rec)
        rep = validate.check(comp, {task.key: task}, {e.entrant: e for e in self.ents})
        self.assertTrue(rep.ok, rep.errors)
        with tempfile.TemporaryDirectory() as d:
            drv = Driver.create(comp, Path(d) / comp.id, self.cat)
            return drv.plan()

    def test_arena_duel(self):
        t = self.task("duel-demo-engineer")
        rec = define.define(board="arena", task=t, entrants=self.ents, comp_id="arena-duel", seeds="indices:3",
                            season="s")
        self.assertEqual(rec["schedule"]["strategy"], "round_robin@1")
        self.assertEqual(rec["rerun"]["max_runs"], 2)
        out = self.check_and_plan(rec, t)
        self.assertEqual(len(out["planned"]), 12)                    # 6 pairs x 1 seed x 2 seat orders

    def test_side_scores_lower(self):
        """--side-scores lower (billiards: the balls left) is written as aggregate.side_scores and validates;
        the default writes nothing (every other definition unchanged); a bad value is refused."""
        t = self.task("duel-demo-engineer")
        rec = define.define(board="arena", task=t, entrants=self.ents, comp_id="arena-low", seeds="indices:3",
                            season="s", rule="points_table@1", side_scores="lower")
        self.assertEqual(rec["aggregate"]["side_scores"], "lower")
        self.check_and_plan(rec, t)
        plain = define.define(board="arena", task=t, entrants=self.ents, comp_id="arena-hi", seeds="indices:3",
                              season="s", rule="points_table@1")
        self.assertNotIn("side_scores", plain["aggregate"])
        with self.assertRaises(define.DefineError):
            define.define(board="arena", task=t, entrants=self.ents, comp_id="x", seeds="indices:3", season="s",
                          side_scores="sideways")
        bad = {**rec, "aggregate": {**rec["aggregate"], "side_scores": "sideways"}}
        rep = validate.check(model.Competition(bad), {t.key: t}, {e.entrant: e for e in self.ents})
        self.assertTrue(any("side_scores" in e for e in rep.errors), rep.errors)

    def test_arena_solo(self):
        t = self.task("solo-demo-athlete-l1")
        rec = define.define(board="arena", task=t, entrants=self.ents, comp_id="arena-solo", seeds="indices:1",
                            season="s")
        self.assertEqual((rec["schedule"]["strategy"], rec["aggregate"]["rule"]), ("open_board@1", "win_rate@1"))
        self.assertEqual(len(self.check_and_plan(rec, t)["planned"]), 4)

    def test_persistent_rounds(self):
        t = self.task("duel-demo-engineer-persistent")
        rec = define.define(board="persistent", task=t, entrants=self.ents, comp_id="pers", season="s",
                            seeds="indices:0,1,2,3,4,5,6,7,8,9", matches=3)
        order = rec["schedule"]["params"]["cycle_order"]
        self.assertEqual(len(order), 6)                             # 3 rounds x 2 disjoint pairs
        per = Counter(e for p in order for e in p)
        self.assertEqual(set(per.values()), {3})                    # every line plays N = 3 matches
        for r in range(3):
            pair = order[2 * r:2 * r + 2]
            self.assertEqual(len({e for p in pair for e in p}), 4)  # a round's pairs are disjoint
        self.assertEqual(rec["schedule"]["concurrency"], 2)
        out = self.check_and_plan(rec, t)
        self.assertEqual((len(out["planned"]), len(out["made"])), (6, 2))   # the first round is playable at once
        with self.assertRaises(define.DefineError):
            define.define(board="persistent", task=self.task("duel-demo-engineer"), entrants=self.ents,
                          comp_id="x", seeds="indices:1", matches=3)

    def test_persistent_solo_series(self):
        """A persistent Task with one entrant side gets open_board_serial@1, N runs per line on
        the first N seeds, every line playable at once."""
        t = self.task("trial-demo-engineer-persistent")
        rec = define.define(board="persistent", task=t, entrants=self.ents, comp_id="pers-solo", season="s",
                            seeds="indices:3,5,8,13", matches=3)
        sch = rec["schedule"]
        self.assertEqual((sch["strategy"], sch["concurrency"], rec["aggregate"]["rule"]),
                         ("open_board_serial@1", 4, "mean_round@1"))       # the mean of N rounds
        self.assertEqual(sch["params"]["seeds"], ["hidden-pool/trial-demo/3", "hidden-pool/trial-demo/5",
                                                  "hidden-pool/trial-demo/8"])
        self.assertEqual(rec["continuity"]["mode"], "persistent")
        out = self.check_and_plan(rec, t)
        self.assertEqual((len(out["planned"]), len(out["made"])), (12, 4))   # each line's first run at once
        with self.assertRaises(define.DefineError):                          # more runs than seeds
            define.define(board="persistent", task=t, entrants=self.ents, comp_id="x", seeds="indices:1,2",
                          matches=3)
        # a Task that declares its series rule (TaskSpec scoring.series_rule) gets it, e.g. the stunt car's
        # best_round@1 (the best of the rounds, ties by the second best)
        import copy  # noqa: PLC0415
        t2 = copy.copy(t)
        t2.taskspec = copy.deepcopy(t.taskspec)
        t2.taskspec["scoring"]["series_rule"] = "best_round@1"
        rec = define.define(board="persistent", task=t2, entrants=self.ents, comp_id="pers-solo-best", season="s",
                            seeds="indices:3,5,8,13", matches=3)
        self.assertEqual(rec["aggregate"]["rule"], "best_round@1")
        self.check_and_plan(rec, t2)

    def test_seed_specs(self):
        t = self.task("duel-demo-engineer")
        self.assertEqual(define.seeds_spec("cell:duel-demo/l1;indices:2", t, True)["cell"], "duel-demo/l1")
        self.assertEqual(define.seeds_spec("draw:abc:5", t, True)["distinct"], 5)
        with self.assertRaises(define.DefineError):
            define.seeds_spec("dev:1", t, True)


if __name__ == "__main__":
    unittest.main()
