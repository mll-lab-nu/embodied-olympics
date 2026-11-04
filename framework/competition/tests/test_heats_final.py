#!/usr/bin/env python3
"""heats_final@1 (drone racing after FAI F9U / MultiGP, Chi 11-01 plan 1): six entrants fly a time trial, snake
seeding into two heats of three ([1, 4, 5] and [2, 3, 6]), the first two of each heat fly a final of four, the heat
thirds are places 5 and 6. The strategy alone over a hand-made ledger state, then end to end with the dry run's
simulated Runner.

    python3 framework/competition/tests/test_heats_final.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import aggregate, dryrun, model, records, schedule, validate  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402

SIX = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]


def _tasks():
    side = dryrun._side
    specs = [
        dryrun.demo_taskspec("trial-demo-athlete", fmt="single", track="athlete", sides=[side("A", "r1")],
                             first=["A"], cell="trial", result="score", units=3),
        dryrun.demo_taskspec("heat-demo-athlete", fmt="multi", track="athlete", result="ranking",
                             sides=[side(s, f"r{i}") for i, s in enumerate("ABC", 1)], first=list("ABC"),
                             cell="heat", units=3, points=[1, 2, 3]),
        dryrun.demo_taskspec("final-demo-athlete", fmt="multi", track="athlete", result="ranking",
                             sides=[side(s, f"r{i}") for i, s in enumerate("ABCD", 1)], first=list("ABCD"),
                             cell="final", units=4, points=[1, 2, 3, 4]),
    ]
    out = {}
    for ts in specs:
        lock, rel = dryrun.demo_release(ts)
        out[ts["task_key"]] = (ts, lock, rel)
    return out


def _setup():
    tasks, entries = _tasks(), dryrun.demo_entries()
    cat = model.RecordCatalog(records.RecordSet([r for t in tasks.values() for r in t] + list(entries.values())),
                              source="test")
    rec = {"schema": "eo-competition/1", "official": True,
           "aliasing": {"prefix": "Opponent", "draw": "random_without_replacement", "stable_within": "competition",
                        "reveal": "after_competition"},
           "rerun": {"max_runs": 3, "on_faults": ["plugin", "platform", "external", "undetermined"]},
           "entry_policy": {"budget_cap_usd": None}, "backends": {"certified_only": True, "allowed": ["dryrun"]},
           "competition_id": "demo-heats-final", "code": "DHF", "title": "Demo time trial, heats and final",
           "season": None, "tasks": [dryrun._tref(tasks, k) for k in tasks],
           "entrants": dryrun._entrants(entries, SIX), "continuity": {"mode": "fresh"},
           "schedule": {"strategy": "heats_final@1", "concurrency": 4,
                        "params": {"heats": 2, "advance": 2,
                                   "trial": {"task": "trial-demo-athlete",
                                             "seeds": ["hidden-pool/trial/1", "hidden-pool/trial/2"]},
                                   "heat": {"task": "heat-demo-athlete",
                                            "seeds": ["hidden-pool/heat/1", "hidden-pool/heat/2"]},
                                   "final": {"task": "final-demo-athlete", "seeds": ["hidden-pool/final/1"]}}},
           "aggregate": {"rule": "heats_final@1", "primary": "classification", "secondary": None,
                         "missing": "no_result"}}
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

    def add(self, planned, ranks=None, metric=None):
        self.n += 1
        res = None
        if ranks is not None or metric is not None:
            names = list(planned.seats.values())
            res = {"valid": {e: True for e in names}, "ranks": ranks or {names[0]: 1},
                   "scores": {e: 0.0 for e in names},
                   "metrics": {e: {"unit_share": metric[e]} for e in names} if metric else {}}
        self.rows[planned.fixture_id] = SimpleNamespace(
            fixture_id=planned.fixture_id, order=self.n, labels=planned.labels, seats=planned.seats, task=planned.task,
            status="resolved" if res else "planned", result=res, terminal=res is not None)


class Strategy(unittest.TestCase):
    def setUp(self):
        self.tasks, self.cat, self.comp = _setup()
        self.hf = schedule.get("heats_final@1")

    def test_snake(self):
        self.assertEqual(schedule.snake([1, 2, 3, 4, 5, 6], 2), [[1, 4, 5], [2, 3, 6]])

    def test_check_and_validate(self):
        errs, _ = self.hf.check(_ctx(self.comp, self.cat))
        self.assertEqual(errs, [])
        tasks = {r["key"]: self.cat.task(r) for r in self.comp.task_refs}
        rep = validate.check(self.comp, tasks, {e["entrant"]: self.cat.entry(e["entry"]) for e in self.comp.entrants},
                             schema=False)
        self.assertEqual(rep.errors, [])
        bad = H.comp(self.comp.rec, entrants=self.comp.rec["entrants"][:5])
        errs, _ = self.hf.check(_ctx(bad, self.cat))
        self.assertTrue(any("exactly 6" in e for e in errs), errs)

    def test_stages(self):
        st = FakeState()
        ctx = _ctx(self.comp, self.cat, st)
        trial = self.hf.plan(ctx)
        self.assertEqual(len(trial), 12)                          # 6 entrants x 2 seeds
        self.assertEqual(trial[0].fixture_id, "DHF-F01")
        value = {"alpha": 0.2, "beta": 0.9, "gamma": 0.5, "delta": 0.7, "epsilon": 0.1, "zeta": 0.6}
        for r in trial:
            e = r.labels["entrant"]
            st.add(r, metric={e: value[e]})
        heats = self.hf.advance(ctx)                              # trial order: beta delta zeta gamma alpha epsilon
        self.assertEqual([list(h.seats.values()) for h in heats],
                         [["beta", "gamma", "alpha"], ["delta", "zeta", "epsilon"]])
        self.assertEqual([h.fixture_id for h in heats], ["DHF-F13", "DHF-F14"])
        self.assertEqual(heats[0].labels["seeding"], "1,4,5")
        st.add(heats[0], ranks={"alpha": 1, "beta": 2, "gamma": 3})
        self.assertEqual(self.hf.advance(ctx), [])                 # heat 2 still to fly
        st.add(heats[1], ranks={"zeta": 1, "epsilon": 2, "delta": 3})
        final = self.hf.advance(ctx)
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0].seats, {"A": "zeta", "B": "alpha", "C": "beta", "D": "epsilon"})   # tiers by trial rank
        self.assertEqual(self.hf.classification(ctx), [])
        st.add(final[0], ranks={"epsilon": 1, "alpha": 2, "zeta": 3, "beta": 4})
        cls = self.hf.classification(ctx)
        self.assertEqual([c["entrant"] for c in cls], ["epsilon", "alpha", "zeta", "beta", "delta", "gamma"])
        self.assertEqual(self.hf.advance(ctx), [])

    def test_trial_from_rankless_verdicts(self):
        """The drone time trial is a solo score Task: its Judge ranks nobody (rank None, the score is the result).
        Since #607 aggregate.result_from_verdict counts such a valid side by its score; the trial seeding reads it."""
        st = FakeState()
        ctx = _ctx(self.comp, self.cat, st)
        solo = SimpleNamespace(seat_side={"A": "A"}, platform_sides=[])
        value = {"alpha": 1.2, "beta": 1.9, "gamma": 1.5, "delta": 1.7, "epsilon": 0.1, "zeta": 1.6}
        for p in self.hf.plan(ctx):
            e = p.labels["entrant"]
            row = SimpleNamespace(fixture_id=p.fixture_id, seats=p.seats)
            v = {"schema": "eo-verdict/1", "fixture_id": p.fixture_id, "run_id": f"{p.fixture_id}/run-1", "valid": True,
                 "winner": None, "sides": {"A": {"kind": "entrant", "entries": {"A": f"{e}@v1"}, "status": "finished",
                                                 "rank": None, "score": value[e], "valid": True}}}
            st.add(p)
            r = st.rows[p.fixture_id]
            r.result, r.status, r.terminal = aggregate.result_from_verdict(v, row, solo), "resolved", True
        self.assertEqual([e for e, _ in self.hf.trial_ranking(ctx)],
                         ["beta", "delta", "zeta", "gamma", "alpha", "epsilon"])
        heats = self.hf.advance(ctx)
        self.assertEqual([list(h.seats.values()) for h in heats],
                         [["beta", "gamma", "alpha"], ["delta", "zeta", "epsilon"]])


class EndToEnd(unittest.TestCase):
    def test_dry_run(self):
        tasks, cat, comp = _setup()
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, comp, cat)
            d.plan()
            runner = dryrun.SimulatedRunner(Path(tmp) / "runs", d.catalog)
            d.run(runner)
            d.close()
            stages = [r.labels.get("stage") for r in d.state.ordered_rows()]
            self.assertEqual((stages.count("trial"), stages.count("heat"), stages.count("final")), (12, 2, 1))
            self.assertTrue(all(r.status == "resolved" for r in d.state.rows.values()))
            rep = aggregate.aggregate(comp, d.state, {r["key"]: cat.task(r) for r in comp.task_refs})
            rows = rep["primary"]["rows"]
            self.assertEqual(sorted(r["entrant"] for r in rows), sorted(SIX))
            self.assertEqual([r["rank"] for r in rows], [1, 2, 3, 4, 5, 6])
            self.assertEqual(rep["standings"]["rule"], "heats_final@1")


def _persistent_setup(trial_seeds=("hidden-pool/trial/1",), heat_seeds=("hidden-pool/heat/1", "hidden-pool/heat/2")):
    """The three demo Tasks' persistent releases and a persistent heats_final@1 board over them (EVALOPS E2)."""
    side = dryrun._side
    specs = [
        dryrun.demo_taskspec("trial-demo-engineer-persistent", fmt="single", sides=[side("A", "r1")], first=["A"],
                             cell="trial", result="score", units=3, continuity="persistent"),
        dryrun.demo_taskspec("heat-demo-engineer-persistent", fmt="multi", result="ranking",
                             sides=[side(s, f"r{i}") for i, s in enumerate("ABC", 1)], first=list("ABC"),
                             cell="heat", units=3, points=[1, 2, 3], continuity="persistent"),
        dryrun.demo_taskspec("final-demo-engineer-persistent", fmt="multi", result="ranking",
                             sides=[side(s, f"r{i}") for i, s in enumerate("ABCD", 1)], first=list("ABCD"),
                             cell="final", units=4, points=[1, 2, 3, 4], continuity="persistent"),
    ]
    tasks = {}
    for ts in specs:
        lock, rel = dryrun.demo_release(ts)
        tasks[ts["task_key"]] = (ts, lock, rel)
    entries = dryrun.demo_entries()
    cat = model.RecordCatalog(records.RecordSet([r for t in tasks.values() for r in t] + list(entries.values())),
                              source="test")
    _, _, comp = _setup()
    rec = dict(comp.rec)
    rules = dryrun.demo_competitions(dryrun.demo_tasks(), entries)["demo-duel-rrp"]["continuity"]["persistent"]
    rec.update(competition_id="demo-heats-final-p", code="DHP", title="Demo persistent time trial, heats and final",
               tasks=[dryrun._tref(tasks, k) for k in tasks],
               continuity={"mode": "persistent", "persistent": dict(rules)})
    rec["schedule"] = {"strategy": "heats_final@1", "concurrency": 6,
                       "params": {"heats": 2, "advance": 2, "materialize": "on_predecessors_resolved",
                                  "trial": {"task": "trial-demo-engineer-persistent", "seeds": list(trial_seeds)},
                                  "heat": {"task": "heat-demo-engineer-persistent", "seeds": list(heat_seeds)},
                                  "final": {"task": "final-demo-engineer-persistent",
                                            "seeds": ["hidden-pool/final/1"]}}}
    return tasks, cat, model.Competition(rec, source="test")


class Persistent(unittest.TestCase):
    """EVALOPS E2 (plan section 4): the drone's Persistent board: the time trial (6 runs, one per entrant) -> 2 heats
    of 3 -> a final of 4, every line carried on from fixture to fixture (depends_on chain, carry_in = the line's last
    commit), the heat thirds' lines stopping after their heat."""

    def check(self, comp, cat):
        tasks = {r["key"]: cat.task(r) for r in comp.task_refs}
        return validate.check(comp, tasks, {e["entrant"]: cat.entry(e["entry"]) for e in comp.entrants}, schema=False)

    def test_validates_and_needs_distinct_seeds(self):
        _, cat, comp = _persistent_setup()
        self.assertEqual(self.check(comp, cat).errors, [])
        _, cat, bad = _persistent_setup(trial_seeds=("hidden-pool/trial/1", "hidden-pool/trial/1"))
        self.assertTrue(any("never plays a seed twice" in e for e in self.check(bad, cat).errors))
        _, cat, fresh_tasks = _setup()
        rec = dict(comp.rec, tasks=fresh_tasks.rec["tasks"])
        rec["schedule"] = fresh_tasks.rec["schedule"]
        rep = validate.check(model.Competition(rec), {r["key"]: cat.task(r) for r in fresh_tasks.task_refs},
                             {e["entrant"]: cat.entry(e["entry"]) for e in comp.entrants}, schema=False)
        self.assertTrue(any("fresh release" in e for e in rep.errors), rep.errors)   # persistent releases only

    def test_lines_carry_through_the_stages(self):
        _, cat, comp = _persistent_setup()
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, comp, cat)
            out = d.plan()
            self.assertEqual(len(out["planned"]), 6)                     # one trial run per entrant
            self.assertEqual(len(out["made"]), 6)                        # every line starts at once
            runner = dryrun.SimulatedRunner(Path(tmp) / "runs", d.catalog,
                                            faults={"DHP-F07": {1: ("platform", "gateway_down")}})
            busy_ok = []
            orig = runner.run

            def watch(fx):
                busy = [ln for r in d.state.rows.values() if r.status == "running" for ln in r.lines.values()]
                busy_ok.append(len(busy) == len(set(busy)))
                return orig(fx)
            runner.run = watch
            res = d.run(runner)
            self.assertEqual(res["failed"], {})
            self.assertTrue(all(busy_ok))
            st = d.state
            rows = st.ordered_rows()
            self.assertEqual([r.labels["stage"] for r in rows], ["trial"] * 6 + ["heat"] * 2 + ["final"])
            self.assertTrue(all(r.status == "resolved" for r in rows))
            last = {}
            for r in rows:                                               # each waits for its lines' last fixture
                want = sorted({last[e] for e in r.seats.values() if e in last})
                self.assertEqual(sorted(r.depends_on), want, r.fixture_id)
                self.assertEqual(r.lines, {s: f"L-{e}" for s, e in r.seats.items()})
                for e in r.seats.values():
                    last[e] = r.fixture_id
            finalists = set(rows[-1].seats.values())
            self.assertEqual(len(finalists), 4)
            for ln in st.lines.values():                                 # the carry chain is unbroken
                done = [c for c in ln.commits if c.committed]
                self.assertEqual([c.position for c in done], list(range(1, len(done) + 1)))
                self.assertEqual(done[0].carry_in, "empty")
                for a, b in zip(done, done[1:]):
                    self.assertEqual(b.carry_in, a.carry_out)
                self.assertEqual(len(done), 3 if ln.entrant in finalists else 2, ln.line)
                seeds = [c.seed_ref for c in done]
                self.assertEqual(len(seeds), len(set(seeds)))
            for r in rows[6:]:                                           # the sealed fixture's carry_in
                fx = d.fixture(r.fixture_id)
                for seat, c in fx["carry_in"].items():
                    self.assertNotEqual(c["snapshot"], "empty")
                    self.assertEqual(c["from_run"], st.rows[last_trial(rows, r.seats[seat], r)].final_run)
            d.close()
            rep = d.aggregate()
            self.assertEqual([x["rank"] for x in rep["primary"]["rows"]], [1, 2, 3, 4, 5, 6])

    def test_brief(self):
        from framework.competition import brief  # noqa: PLC0415
        tasks, _, comp = _persistent_setup()
        b = brief.brief(comp.rec, tasks["heat-demo-engineer-persistent"][0])
        self.assertTrue(any("a time-trial run for you, then a heat, then the final if you finish in the first 2" in x
                            for x in b["setup"]), b["setup"])


def last_trial(rows, entrant, before) -> str:
    """The fixture of `entrant`'s line just before `before`."""
    mine = [r.fixture_id for r in rows if entrant in r.seats.values() and r.order < before.order]
    return mine[-1]


if __name__ == "__main__":
    unittest.main()
