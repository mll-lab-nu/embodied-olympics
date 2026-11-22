#!/usr/bin/env python3
"""Draws by fixture (core 0.5.2: a level football round-robin match ends as a draw, playoffs and
the open board go to the shoot-out) on the framework side, and the review windows by reason in the TaskSpec:

  - schedule.params.draws = allowed: the round robins (fresh and persistent) plan fixtures that allow a draw, the
    sealed fixture says draws: true (in its digest), a ledger replay keeps it; decided / absent: no fixture does;
  - eo comp check: draws allowed needs a round robin, Tasks with a draw point (TaskSpec scoring.draws) and an
    aggregation that counts a draw; a bad value is an error; a round robin whose Tasks all have a draw point must
    state draws (absent: an error, a warning for a ledger already opened; a value other than the sport's own rule:
    a warning); eo comp define writes the sport's own rule for such a round robin unless told otherwise (Chi 11-22:
    football, 3x3 basketball, tennis allowed; American football decided by its overtime);
  - the Runner's fixture: make(draws=True) for a Task with a draw point, refused for one without; RO_DRAWS=1 in the
    world's environment;
  - the Judge: a legacy final.json decided "draw" ranks both sides first (no winner), reward draw 1; the Competition's
    result of such a Verdict is a tie (half a win each way in the pairwise table);
  - framework/task/spec: review_windows and the wall bound with a longer half-time window.

    python3 framework/competition/tests/test_draws.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import aggregate, dryrun, fixtures, ledger, model, records, schedule, validate  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402

DRAWS = {"after": "goals", "allowed_by": "fixture"}


def catalog(with_draws: bool, sport: str | None = None, after: str = "goals"):
    """The demo catalog plus a duel Task (fresh and persistent) whose TaskSpec declares a draw point or not; `sport`:
    the TaskSpec's sport (its sports/<sport>/sport.toml [tiebreaks] order gives the sport's round-robin rule)."""
    tasks, entries = dryrun.demo_tasks(), dryrun.demo_entries()
    recs = [r for t in tasks.values() for r in t] + list(entries.values())
    refs = {}
    duel = [{"id": "A", "kind": "entrant", "robots": ["r1"], "seats": [{"id": "A", "robots": ["r1"]}]},
            {"id": "B", "kind": "entrant", "robots": ["r2"], "seats": [{"id": "B", "robots": ["r2"]}]}]
    for key, cont in (("football-demo-engineer", "fresh"), ("football-demo-engineer-persistent", "persistent")):
        ts = dryrun.demo_taskspec(key, sides=copy.deepcopy(duel), first=["A", "B"], cell="duel-demo",
                                  continuity=cont)
        ts["scoring"]["draws"] = dict(DRAWS, after=after) if with_draws else None
        if sport:
            ts["sport"] = sport
        lock, rel = dryrun.demo_release(ts)
        recs += [ts, lock, rel]
        refs[key] = {"ref": {"key": key, "release": rel["release"]}, "equivalence_class": rel["equivalence"]["class"]}
    return model.RecordCatalog(records.RecordSet(recs)), refs, dryrun.demo_competitions(tasks, entries)


def check(comp, cat):
    tasks = {r["key"]: cat.task(r) for r in comp.task_refs}
    ents = {e["entrant"]: cat.entry(e["entry"]) for e in comp.entrants}
    return validate.check(comp, tasks, ents, schema=False), tasks


class Plan(unittest.TestCase):
    def setUp(self):
        self.cat, self.refs, self.comps = catalog(True)

    def rr(self, **params):
        return H.comp(self.comps["demo-duel-rr"], tasks=[self.refs["football-demo-engineer"]],
                      schedule__params__draws=params.get("draws"))

    def rrp(self, **params):
        return H.comp(self.comps["demo-duel-rrp"], tasks=[self.refs["football-demo-engineer-persistent"]],
                      schedule__params__draws=params.get("draws"))

    def test_round_robins_plan_draws_when_allowed(self):
        for comp, strat in ((self.rr(draws="allowed"), "round_robin@1"),
                            (self.rrp(draws="allowed"), "round_robin_serial@1")):
            rep, tasks = check(comp, self.cat)
            self.assertTrue(rep.ok, rep.as_dict())
            rows = schedule.get(strat).plan(schedule.Context(comp=comp, tasks=tasks, entrants=comp.entrant_names))
            self.assertTrue(rows and all(r.draws for r in rows))
            self.assertTrue(all(r.as_event()["draws"] is True for r in rows))
        for draws in ("decided",):                              # absent: refused (Check below)
            comp = self.rr(draws=draws)
            rep, tasks = check(comp, self.cat)
            self.assertTrue(rep.ok, rep.as_dict())
            rows = schedule.get("round_robin@1").plan(schedule.Context(comp=comp, tasks=tasks,
                                                                       entrants=comp.entrant_names))
            self.assertFalse(any(r.draws for r in rows))
            self.assertNotIn("draws", rows[0].as_event())       # the ledger of a decided round robin is unchanged

    def test_driver_seals_fixtures_that_allow_a_draw(self):
        comp = self.rr(draws="allowed")
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, comp, self.cat)
            d.plan()
            fx_dir = Path(tmp) / comp.id / "fixtures"
            files = sorted(fx_dir.glob("*.json"))
            self.assertTrue(files)
            import json
            fx = json.loads(files[0].read_text())
            self.assertIs(fx["draws"], True)
            task = self.cat.task(self.refs["football-demo-engineer"]["ref"])
            self.assertEqual(fixtures.problems(fx, task), [])
            self.assertTrue(all(r.draws for r in d.state.rows.values()))
            st = ledger.Ledger(Path(tmp) / comp.id / "ledger.jsonl").state
            self.assertTrue(all(r.draws for r in st.rows.values()))
            no_point = catalog(False)[0].task(catalog(False)[1]["football-demo-engineer"]["ref"])
            if no_point is not None:
                self.assertTrue(any("cannot end in" in p for p in fixtures.problems(fx, no_point)))


class Check(unittest.TestCase):
    def test_a_round_robin_of_drawable_tasks_must_state_its_draws(self):
        """A round robin whose Tasks can all end in a draw, with schedule.params.draws left out, settled every level
        match by the later tiebreaks (football: the shoot-out; ten level round-robin matches of an official release
        were won on penalties that way, where the sport's own round-robin rule says draw): an error for every round
        robin (fresh, persistent, round robin then knockout); draws = decided written down: a warning; allowed: clean;
        Tasks without a draw point: nothing to state."""
        cat, refs, comps = catalog(True)
        pers = refs["football-demo-engineer-persistent"]
        cases = (("demo-duel-rr", refs["football-demo-engineer"]), ("demo-duel-rrp", pers), ("demo-duel-rrko", pers))
        for cid, ref in cases:
            with self.subTest(cid):
                comp = H.comp(comps[cid], tasks=[ref], schedule__params__draws=None)
                rep, _ = check(comp, cat)
                self.assertFalse(rep.ok, rep.as_dict())
                self.assertTrue(any("schedule.params.draws is not set" in e for e in rep.errors), rep.errors)
                rep = validate.check(comp, *[{r["key"]: cat.task(r) for r in comp.task_refs},
                                             {e["entrant"]: cat.entry(e["entry"]) for e in comp.entrants}],
                                     schema=False, opened=True)            # a ledger opened before: cannot change
                self.assertTrue(rep.ok, rep.errors)
                self.assertTrue(any("no fixture allows one" in w for w in rep.warnings), rep.warnings)
                comp = H.comp(comps[cid], tasks=[ref], schedule__params__draws="decided")
                rep, _ = check(comp, cat)
                self.assertTrue(rep.ok, rep.as_dict())
                self.assertTrue(any("no fixture allows one" in w for w in rep.warnings), rep.warnings)
                comp = H.comp(comps[cid], tasks=[ref], schedule__params__draws="allowed")
                rep, _ = check(comp, cat)
                self.assertTrue(rep.ok, rep.as_dict())
                self.assertFalse(any("no fixture allows one" in w for w in rep.warnings), rep.warnings)
        cat0, refs0, comps0 = catalog(False)
        for draws in (None, "decided"):
            comp = H.comp(comps0["demo-duel-rr"], tasks=[refs0["football-demo-engineer"]],
                          schedule__params__draws=draws)
            rep, _ = check(comp, cat0)
            self.assertTrue(rep.ok, rep.as_dict())
            self.assertFalse(any("draws" in w for w in rep.warnings), rep.warnings)

    def test_the_driver_refuses_to_plan_an_unstated_round_robin(self):
        cat, refs, comps = catalog(True)
        comp = H.comp(comps["demo-duel-rr"], tasks=[refs["football-demo-engineer"]], schedule__params__draws=None)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(model.CompetitionError):
                H.driver(tmp, comp, cat).plan()

    def test_define_allows_draws_for_a_drawable_round_robin(self):
        """`eo comp define` without --draws: allowed for a round robin of a Task with a draw point (both boards), the
        knockout still decided; --draws decided is written down (and warned about); a Task without a draw point and
        a solo board state nothing."""
        from framework.competition import define  # noqa: PLC0415
        cat, refs, _ = catalog(True)
        ents = [cat.entry({"entry": e["entry_id"]}) for e in dryrun.demo_entries().values()][:4]
        fresh = cat.task(refs["football-demo-engineer"]["ref"])
        pers = cat.task(refs["football-demo-engineer-persistent"]["ref"])
        seeds = "indices:" + ",".join(str(i) for i in range(10))
        for board, task, kw in (("arena", fresh, {}), ("persistent", pers, {"matches": 3}),
                                ("persistent", pers, {"fmt": "rr+ko"})):
            with self.subTest(board=board, **{k: str(v) for k, v in kw.items()}):
                rec = define.define(board=board, task=task, entrants=ents, comp_id="draws-demo", season="s", seeds=seeds, **kw)
                self.assertEqual(rec["schedule"]["params"]["draws"], "allowed")
                comp = model.Competition(rec)
                rep = validate.check(comp, {task.key: task}, {e.entrant: e for e in ents}, schema=False)
                self.assertTrue(rep.ok, rep.errors)
                rec = define.define(board=board, task=task, entrants=ents, comp_id="draws-demo", season="s", seeds=seeds,
                                    draws="decided", **kw)
                self.assertEqual(rec["schedule"]["params"]["draws"], "decided")
                rep = validate.check(model.Competition(rec), {task.key: task}, {e.entrant: e for e in ents},
                                     schema=False)
                self.assertTrue(rep.ok, rep.errors)
                self.assertTrue(any("no fixture allows one" in w for w in rep.warnings), rep.warnings)
        cat0, refs0, _ = catalog(False)
        plain = cat0.task(refs0["football-demo-engineer"]["ref"])
        rec = define.define(board="arena", task=plain, entrants=ents, comp_id="draws-demo", season="s", seeds="indices:1")
        self.assertNotIn("draws", rec["schedule"]["params"])

    def test_per_sport_default_follows_the_real_sport(self):
        """Chi 11-22: the round-robin draws default follows each sport's real rule, read from its draw point and
        sport.toml [tiebreaks] order (framework/task/season.py round_robin_draws): football (humanoid and wheeled
        soccer, duel and team) allowed (FIFA / IFAB group stage); 3x3 basketball and tennis allowed (their only step
        after a level score is our last-resort coin toss: never a coin toss); American football decided (its own
        NCAA-style overtime, AF-D7). Checked on the generated Tasks of the repository."""
        import json  # noqa: PLC0415
        from framework.task import season  # noqa: PLC0415
        root = Path(__file__).resolve().parents[3] / "tasks"
        want = {"soccer_hsl-duel-engineer-standard": "allowed", "soccer_hsl-team-engineer-standard": "allowed",
                "soccer_hsl-duel-engineer-persistent-standard": "allowed",
                "soccer_hsl-team-engineer-persistent-standard": "allowed",
                "soccer_ssl-duel-engineer-standard": "allowed", "soccer_ssl-duel-engineer-persistent-standard": "allowed",
                "basketball3x3-duel-engineer-standard": "allowed", "tennis_g1-duel-engineer-standard": "allowed",
                "amfootball-duel-engineer-standard": "decided", "amfootball-duel-engineer-persistent-standard": "decided",
                "amfootball-match-engineer-standard": "decided", "soccer_hsl-match-engineer-standard": "decided"}
        for tid, rule in want.items():
            with self.subTest(tid):
                f = root / tid / "taskspec.json"
                if not f.is_file():
                    self.skipTest(f"{tid} not generated")
                got, why = season.round_robin_draws(json.loads(f.read_text()))
                self.assertEqual(got, rule, why)
        self.assertIn("overtime", season.round_robin_draws(json.loads(
            (root / "amfootball-duel-engineer-standard" / "taskspec.json").read_text()))[1])

    def test_define_and_check_for_a_sport_with_its_own_overtime(self):
        """American football (draw point "points", then "overtime"): eo comp define writes draws: decided by default
        (the overtime settles a level match), the check takes it without a warning, an absent value is still an error
        (a definition states its draws), and an explicit allowed is written down with a warning (looser than the
        sport). Football keeps allowed; its decided still warns."""
        from framework.competition import define  # noqa: PLC0415
        cat, refs, comps = catalog(True, sport="amfootball", after="points")
        ents = [cat.entry({"entry": e["entry_id"]}) for e in dryrun.demo_entries().values()][:4]
        fresh = cat.task(refs["football-demo-engineer"]["ref"])
        pers = cat.task(refs["football-demo-engineer-persistent"]["ref"])
        seeds = "indices:" + ",".join(str(i) for i in range(10))
        for board, task, kw in (("arena", fresh, {}), ("persistent", pers, {"matches": 3}),
                                ("persistent", pers, {"fmt": "rr+ko"})):
            with self.subTest(board=board, **{k: str(v) for k, v in kw.items()}):
                rec = define.define(board=board, task=task, entrants=ents, comp_id="af-demo", season="s", seeds=seeds,
                                    **kw)
                self.assertEqual(rec["schedule"]["params"]["draws"], "decided")
                rep = validate.check(model.Competition(rec), {task.key: task}, {e.entrant: e for e in ents},
                                     schema=False)
                self.assertTrue(rep.ok, rep.errors)
                self.assertFalse(any("draws" in w for w in rep.warnings), rep.warnings)
                rec = define.define(board=board, task=task, entrants=ents, comp_id="af-demo", season="s", seeds=seeds,
                                    draws="allowed", **kw)
                self.assertEqual(rec["schedule"]["params"]["draws"], "allowed")
                rep = validate.check(model.Competition(rec), {task.key: task}, {e.entrant: e for e in ents},
                                     schema=False)
                self.assertTrue(rep.ok, rep.errors)
                self.assertTrue(any("looser than the sport" in w for w in rep.warnings), rep.warnings)
        comp = H.comp(comps["demo-duel-rr"], tasks=[refs["football-demo-engineer"]], schedule__params__draws=None)
        rep, _ = check(comp, cat)
        self.assertFalse(rep.ok)
        self.assertTrue(any("write draws: decided" in e for e in rep.errors), rep.errors)
        rep = validate.check(comp, {r["key"]: cat.task(r) for r in comp.task_refs},
                             {e["entrant"]: cat.entry(e["entry"]) for e in comp.entrants}, schema=False, opened=True)
        self.assertTrue(rep.ok, rep.errors)                   # an opened ledger: absent = decided = the sport's rule
        self.assertFalse(any("draws" in w for w in rep.warnings), rep.warnings)
        cat, refs, comps = catalog(True, sport="soccer_hsl")
        comp = H.comp(comps["demo-duel-rr"], tasks=[refs["football-demo-engineer"]], schedule__params__draws=None)
        rep, _ = check(comp, cat)
        self.assertTrue(any("write draws: allowed" in e for e in rep.errors), rep.errors)
        rec = define.define(board="arena", task=cat.task(refs["football-demo-engineer"]["ref"]), entrants=ents,
                            comp_id="fb-demo", season="s", seeds=seeds)
        self.assertEqual(rec["schedule"]["params"]["draws"], "allowed")
        self.assertEqual(rec["aggregate"]["rule"], "league_table@1")

    def test_a_task_without_a_draw_point(self):
        cat, refs, comps = catalog(False)
        comp = H.comp(comps["demo-duel-rr"], tasks=[refs["football-demo-engineer"]], schedule__params__draws="allowed")
        rep, _ = check(comp, cat)
        self.assertFalse(rep.ok)
        self.assertTrue(any("cannot end in a draw" in e for e in rep.errors), rep.errors)

    def test_strategy_value_and_aggregation(self):
        cat, refs, comps = catalog(True)
        bad_value = H.comp(comps["demo-duel-rr"], tasks=[refs["football-demo-engineer"]],
                           schedule__params__draws="sometimes")
        rep, _ = check(bad_value, cat)
        self.assertTrue(any("params.draws" in e for e in rep.errors), rep.errors)
        rule = H.comp(comps["demo-duel-rr"], tasks=[refs["football-demo-engineer"]], schedule__params__draws="allowed",
                      aggregate__rule="points_total@1")
        rep, _ = check(rule, cat)
        self.assertTrue(any("does not count a draw" in e for e in rep.errors), rep.errors)
        self.assertNotIn("points_total@1", aggregate.DRAW_RULES)
        board = H.comp(comps["demo-solo-board"] if "demo-solo-board" in comps else
                       next(c for c in comps.values() if c["schedule"]["strategy"] == "open_board@1"),
                       schedule__params__draws="allowed")
        rep, _ = check(board, cat)
        self.assertTrue(any("plans no fixture that may end in a draw" in e for e in rep.errors), rep.errors)


class RunnerAndJudge(unittest.TestCase):
    def test_runner_fixture_and_world_env(self):
        from framework.run import fixture as fxmod
        from framework.run.tasks import TaskView
        view = TaskView.__new__(TaskView)
        view.__dict__.update(key="football", taskspec={"scoring": {"draws": dict(DRAWS)}}, release="sha256:" + "0" * 64,
                             seats=["A", "B"], sides={"A": "A", "B": "B"}, first_choices=["A", "B"], dev_seeds=[1],
                             platform_sides=[])
        self.assertEqual(view.draw_after, "goals")
        seats = {"A": {"entry": "alpha@v1", "digest": "sha256:" + "1" * 64},
                 "B": {"entry": "beta@v1", "digest": "sha256:" + "2" * 64}}
        try:
            fx = fxmod.make(view, seats, seed=1, draws=True)
        except fxmod.FixtureError as e:          # the stub view may miss a field validate() reads: check the rule
            self.fail(str(e))
        self.assertIs(fx["draws"], True)
        view.taskspec = {"scoring": {"draws": None}}
        self.assertTrue(any("cannot end in one" in p for p in fxmod.validate(fx, None) + fxmod.validate(fx, view)))
        plain = fxmod.make(view, seats, seed=1)
        self.assertNotIn("draws", plain)

    def test_legacy_verdict_of_a_draw_and_the_reward(self):
        from framework.judge import project
        from framework.judge.verdict import Facts, _sides
        f = Facts(legacy=True)
        f.sides, f.kind, f.result_kind = ["A", "B"], {"A": "entrant", "B": "entrant"}, "winner"
        f.world_rank = {"A": 1, "B": 1}
        sides, ranking, winner = _sides(f, True, set())
        self.assertIsNone(winner)
        self.assertEqual({x: v["rank"] for x, v in sides.items()}, {"A": 1, "B": 1})
        verdict = {"valid": True, "winner": None, "sides": sides, "termination": "completed", "faults": [],
                   "checks": {"replay": "pass"}, "diagnostics": {"world_end": {"reason": "match_over"}},
                   "official": {"eligible": False}}
        out = project.reward(verdict, {"sides": {"A": "A", "B": "B"}})
        self.assertEqual(out["draw"], 1)
        self.assertEqual(out["A_won"] + out["B_won"], 0)

    def test_competition_result_of_a_draw_is_a_tie(self):
        res = {"sides": {"A": "alpha", "B": "beta"}, "valid": {"alpha": True, "beta": True},
               "ranks": {"alpha": 1, "beta": 1}, "platform": {}}
        self.assertEqual(aggregate.entrant_score(res, "alpha"), 0.5)
        self.assertEqual(aggregate.pairs_of(res), [("alpha", "beta", 0.5)])


class TaskSpecWindows(unittest.TestCase):
    def test_review_windows_and_the_wall_bound(self):
        from framework.task import spec
        d = {"timing": {"review_windows": {"half_time": {"window_s": 600, "max_units": 1}}}}
        w = spec.review_windows(d)
        self.assertEqual(w, {"half_time": {"window_s": 600.0, "max_units": 1}})
        tm = {"prepare_s": 1800, "review_s": 120}
        b = {"max_units": 53, "max_sim_s": 2741}
        plain = spec.wall_bound(b, tm, 0.2, 10, True, 2, False)
        longer = spec.wall_bound(b, tm, 0.2, 10, True, 2, False, windows=w)
        self.assertEqual(round(longer - plain, 1), 480.0)             # one half time: 600 instead of 120 s
        unbounded = spec.wall_bound(b, tm, 0.2, 10, True, 2, False,
                                    windows={"half_time": {"window_s": 600.0, "max_units": None}})
        self.assertEqual(round(unbounded - plain, 1), 53 * 480.0)     # without a count: every unit at 600 s


if __name__ == "__main__":
    unittest.main()
