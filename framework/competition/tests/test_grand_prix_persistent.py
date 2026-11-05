#!/usr/bin/env python3
"""grand_prix@1 in persistent mode (racing_full format race, 11-03): six entrants drive a series of three races, one
line per entrant carried from race to race; race 2's and race 3's grids are the previous race's finishing order (the
winner in seat A, which the sport puts on pole); the table is points_total+last_race@1 (the F1 table's sum, ties by
the last race's order). The strategy over a hand-made ledger state, then end to end with the dry run's Runner.

    python3 framework/competition/tests/test_grand_prix_persistent.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import aggregate, dryrun, model, records, schedule, taxonomy, validate  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402

SIX = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
POINTS = [25, 18, 15, 12, 10, 8]
SEEDS = ["hidden-pool/race/1", "hidden-pool/race/2", "hidden-pool/race/3"]


def _setup(mode="persistent", seeds=SEEDS, **params):
    side = dryrun._side
    key = "race-demo-engineer" + ("-persistent" if mode == "persistent" else "")
    ts = dryrun.demo_taskspec(key, fmt="multi", result="ranking", sides=[side(s, f"r{i}") for i, s in enumerate("ABCDEF", 1)],
                              first=["A"], cell="race", units=1, points=POINTS, continuity=mode)
    lock, rel = dryrun.demo_release(ts)
    tasks = {key: (ts, lock, rel)}
    entries = dryrun.demo_entries()
    cat = model.RecordCatalog(records.RecordSet([ts, lock, rel] + list(entries.values())), source="test")
    rec = {"schema": "eo-competition/1", "official": True,
           "aliasing": {"prefix": "Opponent", "draw": "random_without_replacement", "stable_within": "competition",
                        "reveal": "after_competition"},
           "rerun": {"max_runs": 3, "on_faults": ["plugin", "platform", "external", "undetermined"]},
           "entry_policy": {"budget_cap_usd": None}, "backends": {"certified_only": True, "allowed": ["dryrun"]},
           "competition_id": "demo-gp-series", "code": "DGP", "title": "Demo three-race series", "season": None,
           "tasks": [dryrun._tref(tasks, key)], "entrants": dryrun._entrants(entries, SIX),
           "continuity": {"mode": "fresh"},
           "schedule": {"strategy": "grand_prix@1", "concurrency": 1,
                        "params": {"races": 3, "seeds": list(seeds), **params}},
           "aggregate": {"rule": "points_total+last_race@1", "primary": "standings", "secondary": None,
                         "missing": "no_result"}}
    if mode == "persistent":
        rules = dryrun.demo_competitions(dryrun.demo_tasks(), entries)["demo-duel-rrp"]["continuity"]["persistent"]
        rec["continuity"] = {"mode": "persistent", "persistent": dict(rules)}
        rec["schedule"]["params"]["materialize"] = "on_predecessors_resolved"
    return tasks, cat, model.Competition(rec, source="test")


def _ctx(comp, cat, state=None):
    return schedule.Context(comp=comp, tasks={r["key"]: cat.task(r) for r in comp.task_refs},
                            entrants=comp.entrant_names, state=state)


class FakeState:
    def __init__(self):
        self.rows, self.n = {}, 0

    def ordered_rows(self):
        return sorted(self.rows.values(), key=lambda r: r.order)

    def entrants(self):
        return list(SIX)

    def add(self, planned, order=None):
        self.n += 1
        res = None
        if order is not None:
            res = {"valid": {e: True for e in order}, "ranks": {e: i + 1 for i, e in enumerate(order)},
                   "scores": {e: POINTS[i] for i, e in enumerate(order)},
                   "sides": {seat: e for seat, e in planned.seats.items()}}
        self.rows[planned.fixture_id] = SimpleNamespace(
            fixture_id=planned.fixture_id, order=self.n, labels=planned.labels, seats=planned.seats, task=planned.task,
            status="resolved" if res else "planned", result=res, terminal=res is not None)


class Strategy(unittest.TestCase):
    def setUp(self):
        self.tasks, self.cat, self.comp = _setup()
        self.gp = schedule.get("grand_prix@1")

    def test_check_and_validate(self):
        self.assertEqual(self.gp.check(_ctx(self.comp, self.cat))[0], [])
        tasks = {r["key"]: self.cat.task(r) for r in self.comp.task_refs}
        rep = validate.check(self.comp, tasks, {e["entrant"]: self.cat.entry(e["entry"]) for e in self.comp.entrants},
                             schema=False)
        self.assertEqual(rep.errors, [])
        _, cat, bad = _setup(seeds=[SEEDS[0], SEEDS[1], SEEDS[0]])
        self.assertTrue(any("never plays a seed twice" in e for e in self.gp.check(_ctx(bad, cat))[0]))
        _, cat, bad = _setup(grid="lot")
        self.assertTrue(any("params.grid" in e for e in self.gp.check(_ctx(bad, cat))[0]))
        _, cat, fresh = _setup(mode="fresh", grid="previous_result")
        self.assertTrue(any("persistent mode only" in e for e in self.gp.check(_ctx(fresh, cat))[0]))

    def test_fresh_unchanged(self):
        _, cat, fresh = _setup(mode="fresh")
        rows = self.gp.plan(_ctx(fresh, cat))
        self.assertEqual(len(rows), 3)                                  # every race at once, no lines
        self.assertTrue(all(not r.lines and not r.depends_on for r in rows))
        self.assertEqual(self.gp.advance(_ctx(fresh, cat, FakeState())), [])

    def test_races_follow_the_previous_result(self):
        st = FakeState()
        ctx = _ctx(self.comp, self.cat, st)
        r1 = self.gp.plan(ctx)
        self.assertEqual(len(r1), 1)
        self.assertEqual(r1[0].seats, dict(zip("ABCDEF", SIX)))
        self.assertEqual(r1[0].lines, {s: f"L-{e}" for s, e in r1[0].seats.items()})
        self.assertEqual(self.gp.advance(ctx), [])                     # nothing before race 1 has its result
        st.add(r1[0])
        self.assertEqual(self.gp.advance(ctx), [])                     # planned, not resolved
        order1 = ["delta", "alpha", "zeta", "beta", "epsilon", "gamma"]
        st.rows[r1[0].fixture_id].result = {"valid": {e: True for e in SIX}, "ranks": {e: i + 1 for i, e in
                                                                                        enumerate(order1)}}
        st.rows[r1[0].fixture_id].status, st.rows[r1[0].fixture_id].terminal = "resolved", True
        r2 = self.gp.advance(ctx)
        self.assertEqual(len(r2), 1)
        self.assertEqual(list(r2[0].seats.values()), order1)            # the winner in seat A: on pole
        self.assertEqual(r2[0].depends_on, [r1[0].fixture_id])
        self.assertEqual(r2[0].seed, {"kind": "hidden", "ref": SEEDS[1]})
        self.assertEqual(r2[0].labels["grid"], "race 1's finishing order")
        order2 = ["alpha", "delta", "beta", "zeta", "gamma", "epsilon"]
        st.add(r2[0], order2)
        r3 = self.gp.advance(ctx)
        self.assertEqual(list(r3[0].seats.values()), order2)
        self.assertEqual(r3[0].fixture_id, "DGP-F03")
        st.add(r3[0], ["beta", "gamma", "alpha", "delta", "zeta", "epsilon"])
        self.assertEqual(self.gp.advance(ctx), [])                     # three races: the series is over

    def test_fixed_grid(self):
        _, cat, comp = _setup(grid="fixed", seat_rotation="cyclic")
        st = FakeState()
        ctx = _ctx(comp, cat, st)
        r1 = self.gp.plan(ctx)[0]
        st.add(r1, list(reversed(SIX)))
        r2 = self.gp.advance(ctx)[0]
        self.assertEqual(list(r2.seats.values()), SIX[1:] + SIX[:1])


class Table(unittest.TestCase):
    def res(self, order):
        return {"sides": {s: e for s, e in zip("ABCDEF", order)}, "valid": {e: True for e in order},
                "ranks": {e: i + 1 for i, e in enumerate(order)}, "scores": {e: POINTS[i] for i, e in enumerate(order)}}

    def test_tie_by_the_last_race(self):
        # alpha 25 + 8 = 33 (one win), beta 15 + 18 = 33 (no win): count-back would put alpha first; beta was ahead
        # of alpha in the last race, so the series rule ranks beta first
        r1 = self.res(["alpha", "gamma", "beta", "delta", "epsilon", "zeta"])
        r2 = self.res(["gamma", "beta", "delta", "epsilon", "zeta", "alpha"])
        plain = aggregate.rule_points_total(SIX, [r1, r2])
        series = aggregate.rule_points_total_last(SIX, [r1, r2])
        rank = lambda t: {r["entrant"]: r["rank"] for r in t["rows"]}  # noqa: E731
        self.assertEqual(rank(series)["gamma"], 1)                         # 18 + 25 = 43
        self.assertLess(rank(plain)["alpha"], rank(plain)["beta"])
        self.assertLess(rank(series)["beta"], rank(series)["alpha"])
        self.assertEqual({r["entrant"]: r["points"] for r in series["rows"]}["beta"], 33)
        self.assertNotEqual(rank(series)["beta"], rank(series)["alpha"])  # a tie on points is always broken
        self.assertIn("points_total+last_race@1", aggregate.RULES)


class Brief(unittest.TestCase):
    def test_part_b_states_the_series(self):
        from framework.competition import brief  # noqa: PLC0415
        tasks, _, comp = _setup()
        ts = next(iter(tasks.values()))[0]
        text = brief.part_b(comp.rec, ts)
        self.assertIn("The series: 3 official matches for each entrant", text)
        self.assertIn("the previous race's finishing order", text)
        self.assertIn("separated by their places in the last race", text)


class Taxonomy(unittest.TestCase):
    """The race series in the layered taxonomy (framework/competition/taxonomy.py, #680): olympics_championship,
    persistent, race, mass_start (grand_prix@1), points_total+last_race (points_total@1 with ties by the last race);
    written new-style it is the same definition: the same ids, check report and planned fixtures."""

    def tasks_of(self, comp, cat):
        return {r["key"]: cat.task(r) for r in comp.task_refs}

    def test_describe(self):
        cases = (("persistent", None, ("olympics_championship", "persistent", "points_total+last_race")),
                 ("fresh", "points_total@1", ("open_arena", "fresh", "points_total")))
        for mode, rule, want in cases:
            _, cat, comp = _setup(mode=mode)
            rec = dict(comp.rec)
            if rule:
                rec["aggregate"] = {**rec["aggregate"], "rule": rule}
            tasks = self.tasks_of(comp, cat)
            d = taxonomy.describe(rec, tasks)
            self.assertEqual((d["context"], d["continuity"], d["ranking"]), want)
            self.assertEqual((d["format"], d["control"], d["structure"], d["attempts"]),
                             ("race", None, "mass_start", None))
            self.assertEqual(taxonomy.check(taxonomy.new_style(rec, tasks), tasks), [])
        self.assertEqual(taxonomy.RULE["points_total+last_race"], "points_total+last_race@1")
        self.assertEqual(taxonomy.STRATEGY[("persistent", "mass_start")], "grand_prix@1")

    def test_new_style_is_the_same_series(self):
        _, cat, comp = _setup()
        tasks = self.tasks_of(comp, cat)
        new = taxonomy.new_style(comp.rec, tasks)
        self.assertEqual(new["taxonomy"], {"context": "olympics_championship", "continuity": "persistent",
                                           "format": "race", "structure": "mass_start",
                                           "ranking": "points_total+last_race"})
        self.assertNotIn("strategy", new["schedule"])
        self.assertNotIn("rule", new["aggregate"])
        back, problems = taxonomy.normalize(new)
        self.assertEqual(problems, [])
        self.assertEqual((back["schedule"]["strategy"], back["aggregate"]["rule"], back["continuity"]["mode"]),
                         ("grand_prix@1", "points_total+last_race@1", "persistent"))
        comp2 = model.Competition(back, source="test")
        a, b = self.gp_plan(comp, cat), self.gp_plan(comp2, cat)
        self.assertEqual([(r.fixture_id, r.seats, r.seed, r.lines) for r in a],
                         [(r.fixture_id, r.seats, r.seed, r.lines) for r in b])

    def gp_plan(self, comp, cat):
        return schedule.get("grand_prix@1").plan(_ctx(comp, cat))


class EndToEnd(unittest.TestCase):
    def test_dry_run_series(self):
        _, cat, comp = _setup()
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, comp, cat)
            out = d.plan()
            self.assertEqual(len(out["planned"]), 1)
            d.run(dryrun.SimulatedRunner(Path(tmp) / "runs", d.catalog))
            rows = d.state.ordered_rows()
            self.assertEqual([r.labels["race"] for r in rows], [1, 2, 3])
            self.assertTrue(all(r.status == "resolved" for r in rows))
            for a, b in zip(rows, rows[1:]):
                self.assertEqual(b.depends_on, [a.fixture_id])
                self.assertEqual(list(b.seats.values()), schedule.HeatsFinal.placing(a))
            for ln in d.state.lines.values():                           # every line drove three races, carried on
                done = [c for c in ln.commits if c.committed]
                self.assertEqual(len(done), 3)
                self.assertEqual(done[0].carry_in, "empty")
                for x, y in zip(done, done[1:]):
                    self.assertEqual(y.carry_in, x.carry_out)
                self.assertEqual(len({c.seed_ref for c in done}), 3)
            d.close()
            rep = d.aggregate()
            self.assertEqual(rep["rule"], "points_total+last_race@1")
            self.assertEqual(sorted(r["entrant"] for r in rep["primary"]["rows"]), sorted(SIX))


if __name__ == "__main__":
    unittest.main()
