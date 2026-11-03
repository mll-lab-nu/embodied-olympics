#!/usr/bin/env python3
"""Fixture generation: round robin (18 fixtures for 3 entrants x 3 seeds x 2 seat orders), first-move options, team
seating policy, persistent seed assignment and line dependencies, grand prix seating and start positions, open board
and ladder numbering, seeds by reference, unofficial competitions making ad-hoc fixtures.

    python3 framework/competition/tests/test_schedule.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import model, schedule, seeds, validate  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402


def ctx_for(comp, cat, entrants=None, state=None):
    tasks = {r["key"]: cat.task(r) for r in comp.task_refs}
    return schedule.Context(comp=comp, tasks=tasks, entrants=entrants or comp.entrant_names, state=state)


class RoundRobin(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()
        self.comp = H.comp(self.comps["demo-duel-rr"])

    def test_three_entrants_give_18_fixtures(self):
        rows = schedule.get("round_robin@1").plan(ctx_for(self.comp, self.cat))
        self.assertEqual(len(rows), 18)                           # 3 pairs x 3 seeds x 2 seat orders
        self.assertEqual([r.fixture_id for r in rows][:3], ["DRR-F01", "DRR-F02", "DRR-F03"])
        self.assertEqual(rows[-1].fixture_id, "DRR-F18")
        pairs = Counter(r.labels["pair"] for r in rows)
        self.assertEqual(pairs, {"alpha vs beta": 6, "alpha vs gamma": 6, "beta vs gamma": 6})
        a_seats = Counter(r.seats["A"] for r in rows)
        b_seats = Counter(r.seats["B"] for r in rows)
        self.assertEqual(a_seats, {"alpha": 6, "beta": 6, "gamma": 6})
        self.assertEqual(b_seats, a_seats)
        self.assertEqual({r.first for r in rows}, {"A"})          # first fixed: each entrant moves first once a seed
        # each seed twice per pair, the seats swapped
        f1, f2 = rows[0], rows[1]
        self.assertEqual(f1.seed, f2.seed)
        self.assertEqual((f1.seats["A"], f1.seats["B"]), (f2.seats["B"], f2.seats["A"]))
        self.assertEqual([seeds.label(r.seed) for r in rows[:6:2]],
                         ["duel-demo/3", "duel-demo/11", "duel-demo/17"])
        self.assertEqual(rows[0].labels, {"pair": "alpha vs beta", "seed_index": 1, "order": 1})

    def test_first_both_and_rotate(self):
        c = H.comp(self.comps["demo-duel-rr"], schedule__params__first="both")
        rows = schedule.get("round_robin@1").plan(ctx_for(c, self.cat))
        self.assertEqual(len(rows), 36)
        self.assertEqual(Counter(r.first for r in rows), {"A": 18, "B": 18})
        self.assertEqual(rows[0].labels["first_index"], 1)
        self.assertEqual(rows[0].fixture_id, "DRR-F01")
        c = H.comp(self.comps["demo-duel-rr"], schedule__params__first="rotate",
                   schedule__params__seat_orders="one")
        rows = schedule.get("round_robin@1").plan(ctx_for(c, self.cat))
        self.assertEqual(len(rows), 9)
        self.assertEqual([r.first for r in rows[:3]], ["A", "B", "A"])   # rotates with the seed index

    def test_explicit_pairs_and_errors(self):
        c = H.comp(self.comps["demo-duel-rr"], schedule__params__pairs=[["alpha", "gamma"]])
        rows = schedule.get("round_robin@1").plan(ctx_for(c, self.cat))
        self.assertEqual(len(rows), 6)
        c = H.comp(self.comps["demo-duel-rr"], schedule__params__pairs=[["alpha", "omega"]])
        errs, _ = schedule.get("round_robin@1").check(ctx_for(c, self.cat))
        self.assertTrue(any("omega" in e for e in errs))
        c = H.comp(self.comps["demo-duel-rr"], schedule__params__first="Z")
        errs, _ = schedule.get("round_robin@1").check(ctx_for(c, self.cat))
        self.assertTrue(any("first" in e for e in errs))
        c = H.comp(self.comps["demo-duel-rr"], schedule__params__seeds=["hidden-pool/duel-demo/3",
                                                                        "hidden-pool/duel-demo/3"])
        errs, _ = schedule.get("round_robin@1").check(ctx_for(c, self.cat))
        self.assertTrue(any("repeats" in e for e in errs))

    def test_round_robin_is_fresh_only(self):
        c = H.comp(self.comps["demo-duel-rrp"], schedule={"strategy": "round_robin@1", "concurrency": 1,
                                                          "params": {"seeds": ["hidden-pool/duel-demo/1"]}})
        errs, _ = schedule.get("round_robin@1").check(ctx_for(c, self.cat))
        self.assertTrue(any("round_robin_serial" in e for e in errs))


class TeamSeating(unittest.TestCase):
    """Two sides of two seats each: one entrant per side means one Entry in two seats (decision 13 (b))."""

    def setUp(self):
        from framework.competition import dryrun, records
        tasks, entries = dryrun.demo_tasks(), dryrun.demo_entries()
        team = dryrun.demo_taskspec("team-demo-engineer", fmt="team", first=["A", "B"], cell="team-demo", sides=[
            {"id": "A", "kind": "entrant", "robots": ["r1", "r2"],
             "seats": [{"id": "A1", "robots": ["r1"]}, {"id": "A2", "robots": ["r2"]}], "team_channel": True},
            {"id": "B", "kind": "entrant", "robots": ["r3", "r4"],
             "seats": [{"id": "B1", "robots": ["r3"]}, {"id": "B2", "robots": ["r4"]}], "team_channel": True}])
        lock, rel = dryrun.demo_release(team)
        recs = [r for t in tasks.values() for r in t] + list(entries.values()) + [team, lock, rel]
        self.cat = model.RecordCatalog(records.RecordSet(recs))
        base = dryrun.demo_competitions(tasks, entries)["demo-duel-rr"]
        self.rec = H.comp(base, tasks=[{"ref": {"key": "team-demo-engineer", "release": rel["release"]},
                                        "equivalence_class": rel["equivalence"]["class"]}],
                          schedule__params__seeds=["hidden-pool/team-demo/1"]).rec

    def check(self, comp):
        tasks = {r["key"]: self.cat.task(r) for r in comp.task_refs}
        ents = {e["entrant"]: self.cat.entry(e["entry"]) for e in comp.entrants}
        return validate.check(comp, tasks, ents, schema=False), tasks

    def test_one_entry_fills_a_side_in_an_official_competition(self):
        """Decided 10-21: a side may be filled by one Entry (one entrant, one pseudonym, any seat resigns for it)."""
        comp = H.comp(self.rec)
        rep, tasks = self.check(comp)
        self.assertTrue(rep.ok, rep.errors)
        rows = schedule.get("round_robin@1").plan(ctx_for(comp, self.cat))
        self.assertEqual(rows[0].seats, {"A1": "alpha", "A2": "alpha", "B1": "beta", "B2": "beta"})
        team = tasks[comp.task_refs[0]["key"]]
        self.assertEqual(schedule.seat_sharing(comp, team, rows[0].seats), [])
        both = {"A1": "alpha", "A2": "alpha", "B1": "alpha", "B2": "alpha"}    # opposing sides the same Entry
        self.assertTrue(any("never the same Entry" in p for p in schedule.seat_sharing(comp, team, both)))
        mixed = {"A1": "alpha", "A2": "beta", "B1": "beta", "B2": "beta"}      # a mixed side
        self.assertTrue(any("mix" in p for p in schedule.seat_sharing(comp, team, mixed)))

    def test_persistent_needs_one_seat_per_side(self):
        """Decided 10-21: persistent v1 only for formats with one seat per side (coach matches included)."""
        from framework.competition import dryrun
        base = dryrun.demo_competitions(dryrun.demo_tasks(), dryrun.demo_entries())["demo-duel-rrp"]
        comp = H.comp(base, tasks=self.rec["tasks"], schedule__params__seeds=["hidden-pool/team-demo/1"])
        rep, _ = self.check(comp)
        self.assertTrue(any("one seat per side" in e for e in rep.errors), rep.errors)

    def test_old_policy_values_are_errors(self):
        comp = H.comp(self.rec, schedule__params__policy={"same_entry_multi_seat": "allow_within_side"})
        rep, _ = self.check(comp)
        self.assertTrue(any("decided 10-21" in e for e in rep.errors), rep.errors)

    def test_unknown_policy_is_an_error(self):
        comp = H.comp(self.rec, schedule__params__policy={"same_entry_multi_seat": "sometimes"})
        rep, _ = self.check(comp)
        self.assertTrue(any("same_entry_multi_seat" in e for e in rep.errors))


class PersistentSchedule(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()

    def test_seeds_unique_per_line_and_dependencies(self):
        c = H.comp(self.comps["demo-duel-rrp"], schedule__params__cycles=3, schedule__params__seeds__distinct=20)
        rows = schedule.get("round_robin_serial@1").plan(ctx_for(c, self.cat))
        self.assertEqual(len(rows), 18)
        self.assertEqual(len({seeds.key(r.seed) for r in rows}), 18)  # three entrants: every fixture a new seed
        by_line: dict = {}
        last: dict = {}
        for r in rows:
            for seat, line in r.lines.items():
                self.assertNotIn(seeds.key(r.seed), by_line.setdefault(line, set()))
                by_line[line].add(seeds.key(r.seed))
            want = [last[line] for line in r.lines.values() if line in last]
            self.assertEqual(sorted(r.depends_on), sorted(dict.fromkeys(want)))
            for line in r.lines.values():
                last[line] = r.fixture_id
        self.assertEqual({len(v) for v in by_line.values()}, {12})   # each line plays 12
        self.assertEqual(rows[0].labels, {"cycle": 1, "round": 1, "pair": rows[0].labels["pair"], "seat_order": 1})

    def test_four_entrants_share_seeds_across_disjoint_lines(self):
        e4 = H.dryrun.demo_entries()
        c = H.comp(self.comps["demo-duel-rrp"], entrants=H.dryrun._entrants(e4, ["alpha", "beta", "gamma", "delta"]),
                   schedule__params__cycles=3, schedule__params__seeds__distinct=20)
        rows = schedule.get("round_robin_serial@1").plan(ctx_for(c, self.cat))
        self.assertEqual(len(rows), 36)
        used = {seeds.key(r.seed) for r in rows}
        self.assertLessEqual(len(used), 20)                       # the cell has 20 seeds; lines of 18 fit
        lines: dict = {}
        for r in rows:
            for line in r.lines.values():
                lines.setdefault(line, []).append(seeds.key(r.seed))
        for line, ss in lines.items():
            self.assertEqual(len(ss), len(set(ss)), line)
        # distinct: every fixture a new seed -> 36 > 20 seeds: refused
        c2 = H.comp(c.rec, schedule__params__policy={"persistent_seeds": "distinct"})
        errs, _ = schedule.get("round_robin_serial@1").check(ctx_for(c2, self.cat))
        self.assertTrue(any("runs out" in e for e in errs), errs)

    def test_balanced_cycle(self):
        for names in (["a", "b", "c"], ["a", "b", "c", "d"], ["a", "b", "c", "d", "e"]):
            cyc = schedule.balanced_cycle(names)
            self.assertEqual(len(cyc), len(names) * (len(names) - 1))
            self.assertEqual(len(set(cyc)), len(cyc))              # each ordered pair once
            a = Counter(x for x, _ in cyc)
            b = Counter(y for _, y in cyc)
            self.assertEqual(a, b)

    def test_persistent_needs_one_seat_per_side_and_known_seeds(self):
        c = H.comp(self.comps["demo-duel-rrp"], schedule__params__seeds={"pool": "hidden", "cell": "duel-demo",
                                                                          "distinct": 12, "draw": "commit-reveal"})
        errs, _ = schedule.get("round_robin_serial@1").check(ctx_for(c, self.cat))
        self.assertTrue(any("draw" in e for e in errs), errs)


class GrandPrix(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()

    def test_rotating_seats_and_start_positions(self):
        c = H.comp(self.comps["demo-field-gp"])
        rows = schedule.get("grand_prix@1").plan(ctx_for(c, self.cat))
        self.assertEqual([r.fixture_id for r in rows], ["DGP-F01", "DGP-F02", "DGP-F03"])
        self.assertEqual([r.first for r in rows], ["A", "C", "E"])          # spread over the six sides
        self.assertEqual(rows[0].seats, dict(zip("ABCDEF", ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])))
        self.assertEqual(rows[1].seats["A"], "beta")                         # cyclic: one seat on per race
        for r in rows:                                                       # the Task's scripted cars stay unfilled
            self.assertEqual(sorted(r.seats), list("ABCDEF"))
        self.assertEqual(rows[2].labels, {"race": 3, "seed_index": 3})

    def test_fixed_seats_explicit_firsts_and_groups(self):
        seats = dict(zip("ABCDEF", ["zeta", "epsilon", "delta", "gamma", "beta", "alpha"]))
        c = H.comp(self.comps["demo-field-gp"], schedule__params__seats=seats, schedule__params__seat_rotation="none",
                   schedule__params__first=["B", "D", "F"])
        rows = schedule.get("grand_prix@1").plan(ctx_for(c, self.cat))
        self.assertEqual(rows[2].seats, seats)
        self.assertEqual([r.first for r in rows], ["B", "D", "F"])
        e8 = H.dryrun.demo_entries()
        e8.update({n: H.dryrun.stand_in_entry(n, 1.0) for n in ("eta", "theta")})
        c = H.comp(self.comps["demo-field-gp"], entrants=H.dryrun._entrants(e8, list(e8)),
                   schedule__params__groups="cyclic")
        rows = schedule.get("grand_prix@1").plan(ctx_for(c, self.cat))
        for r in rows:
            self.assertEqual(len(set(r.seats.values())), 6)
        c = H.comp(self.comps["demo-field-gp"], entrants=H.dryrun._entrants(e8, list(e8)))
        errs, _ = schedule.get("grand_prix@1").check(ctx_for(c, self.cat))
        self.assertTrue(any("groups" in e for e in errs), errs)


class SoloBoards(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()

    def test_open_board_numbering_and_admission(self):
        c = H.comp(self.comps["demo-solo-open"])
        strat = schedule.get("open_board@1")
        rows = strat.plan(ctx_for(c, self.cat))
        self.assertEqual([r.fixture_id for r in rows],
                         ["DSO-F0001", "DSO-F0002", "DSO-F0003", "DSO-F0004",
                          "DSO-F0051", "DSO-F0052", "DSO-F0053", "DSO-F0054"])
        self.assertEqual(rows[4].labels, {"entrant": "beta", "seed_index": 1})
        self.assertEqual(rows[0].seed, rows[4].seed)                       # the same seeds for every entrant
        more = strat.admit(ctx_for(c, self.cat, entrants=["alpha", "beta", "delta"]), "delta", 2)
        self.assertEqual([r.fixture_id for r in more][:2], ["DSO-F0101", "DSO-F0102"])
        self.assertEqual(more[0].seats, {"A": "delta"})

    def test_ladder_plans_the_first_level_then_climbs(self):
        c = H.comp(self.comps["demo-solo-ladder"])
        strat = schedule.get("ladder@1")
        rows = strat.plan(ctx_for(c, self.cat))
        self.assertEqual(len(rows), 12)                                     # 3 entrants x 4 seeds at level L1
        self.assertEqual({r.labels["level"] for r in rows}, {"L1"})
        self.assertEqual(rows[0].fixture_id, "DSL-F0001")
        self.assertEqual(rows[4].fixture_id, "DSL-F0101")
        c2 = H.comp(self.comps["demo-solo-ladder"], schedule__params__mode="all_levels")
        rows2 = strat.plan(ctx_for(c2, self.cat))
        self.assertEqual(len(rows2), 24)
        self.assertEqual([r.fixture_id for r in rows2][4:9], ["DSL-F0005", "DSL-F0006", "DSL-F0007", "DSL-F0008",
                                                               "DSL-F0101"])

    def test_ladder_climb_through_the_driver(self):
        c = H.comp(self.comps["demo-solo-ladder"])
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, c, self.cat)
            d.plan()
            task = d.tasks["solo-demo-athlete-l1"]
            # alpha wins 3 of 4 at L1 -> L2 planned; beta wins 1 of 4 -> stays
            for fid, row in list(d.state.rows.items()):
                fx = d.fixture(fid)
                if fx is None:
                    continue
                e = row.labels["entrant"]
                win = (e == "alpha" and row.labels["seed_index"] != 4) or (e == "beta" and row.labels["seed_index"] == 1)
                d.record(H.report(fid, H.attempt(fx, task, 1, winner="A" if win else "B")))
            out = d.advance()
            l2 = [f for f in out["planned"]]
            self.assertEqual(l2, ["DSL-F0005", "DSL-F0006", "DSL-F0007", "DSL-F0008"])
            self.assertEqual(d.state.rows["DSL-F0005"].task, "solo-demo-athlete-l2")
            self.assertEqual(d.state.rows["DSL-F0005"].status, "ready")
            rep = d.aggregate(write=False)
            lad = {r["entrant"]: r for r in rep["ladder"]["rows"]}
            self.assertEqual(lad["alpha"]["points"], 1)
            self.assertEqual(lad["beta"]["points"], 0)


class Seeds(unittest.TestCase):
    def test_parse_forms(self):
        self.assertEqual(seeds.parse(["hidden-pool/x/3"]), [{"kind": "hidden", "ref": "hidden-pool/x/3"}])
        self.assertEqual(seeds.parse([1, 2]), [{"kind": "dev", "value": 1}, {"kind": "dev", "value": 2}])
        self.assertEqual(seeds.parse({"pool": "hidden", "cell": "x", "indices": [4]}),
                         [{"kind": "hidden", "ref": "hidden-pool/x/4"}])
        a = seeds.parse({"pool": "hidden", "cell": "x", "pool_size": 20, "distinct": 5,
                         "draw": {"method": "sha256-rank", "reveal": "r1"}})
        b = seeds.parse({"pool": "hidden", "cell": "x", "pool_size": 20, "distinct": 5,
                         "draw": {"method": "sha256-rank", "reveal": "r1"}})
        c = seeds.parse({"pool": "hidden", "cell": "x", "pool_size": 20, "distinct": 5,
                         "draw": {"method": "sha256-rank", "reveal": "r2"}})
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len({s["ref"] for s in a}), 5)
        with self.assertRaises(seeds.SeedError):
            seeds.parse({"pool": "hidden", "cell": "x", "refs": ["hidden-pool/y/1"]})
        with self.assertRaises(seeds.SeedError):
            seeds.parse(["not-a-ref"])

    def test_draw_and_bounds_are_zero_based(self):
        """core.seeds.resolve reads index i of a cell of n seeds as 0..n-1: the committed draw covers exactly those,
        and an index == pool_size is refused at planning (it would fail only at run time)."""
        import types  # noqa: PLC0415
        self.assertEqual(sorted(seeds.ranked_indices("x", 20, "r1")), list(range(20)))
        whole = seeds.parse({"pool": "hidden", "cell": "x", "pool_size": 20, "distinct": 20,
                             "draw": {"method": "sha256-rank", "reveal": "r1"}})
        self.assertIn("hidden-pool/x/0", {s["ref"] for s in whole})
        self.assertNotIn("hidden-pool/x/20", {s["ref"] for s in whole})
        task = types.SimpleNamespace(seed_cell="x", pool_size=20, key="t", dev_seeds=[1, 2, 3])
        self.assertEqual(seeds.problems(seeds.parse(["hidden-pool/x/0", "hidden-pool/x/19"]), official=True,
                                        task=task), [])
        bad = seeds.problems(seeds.parse(["hidden-pool/x/20"]), official=True, task=task)
        self.assertTrue(any("indices 0..19" in p for p in bad), bad)

    def test_levelled_sub_cells(self):
        """A sport that registers its hidden seeds per level (drone racing/L1, stunt car trickopen/L1) while the task's
        lock commits to the whole cell: references into a sub-cell of the task's cell are the task's seeds."""
        import types  # noqa: PLC0415
        task = types.SimpleNamespace(seed_cell="racing", pool_size=60, key="drone-racing", dev_seeds=[1, 2, 3])
        ok = seeds.parse({"pool": "hidden", "cell": "racing/l1", "indices": [18, 19]})
        self.assertEqual(seeds.problems(ok, official=True, task=task), [])
        self.assertTrue(seeds.in_cell("racing/L1", "racing"))
        self.assertFalse(seeds.in_cell("racingx/l1", "racing"))
        bad = seeds.problems(seeds.parse(["hidden-pool/duel/3"]), official=True, task=task)
        self.assertTrue(any("not from the task's cell racing" in p for p in bad), bad)

    def test_official_and_unofficial_seed_rules(self):
        s = seeds.parse(["hidden-pool/x/1", 2])
        self.assertTrue(any("public dev seeds" in p for p in seeds.problems(s, official=False)))
        self.assertTrue(any("hidden seeds" in p for p in seeds.problems(s, official=True)))


class Unofficial(unittest.TestCase):
    """official: false -> ad-hoc fixtures: public dev seeds, competition null, ADHOC- ids, built-in players allowed."""

    def test_adhoc_fixtures_with_builtin_players(self):
        from framework.competition import dryrun, records
        tasks, entries = dryrun.demo_tasks(), dryrun.demo_entries()
        ref_player = dict(dryrun.stand_in_entry("refplayer", 1.0), kind="builtin")
        ref_player.pop("entry_digest")
        ref_player["entry_digest"] = H.canon.digest(ref_player)
        nop = dict(dryrun.stand_in_entry("nullplayer", 0.1), kind="builtin")
        nop.pop("entry_digest")
        nop["entry_digest"] = H.canon.digest(nop)
        recs = [r for t in tasks.values() for r in t] + [ref_player, nop]
        cat = model.RecordCatalog(records.RecordSet(recs))
        comps = dryrun.demo_competitions(tasks, entries)
        ents = [{"entrant": e["entrant"], "entry": {"entry": e["entry_id"], "entry_digest": e["entry_digest"]}}
                for e in (ref_player, nop)]
        c = H.comp(comps["demo-duel-rr"], official=False, entrants=ents, schedule__params__seeds=[1, 2])
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, c, cat)
            self.assertTrue(d.check().ok, d.check().errors)
            d.plan()
            fx = d.fixture("ADHOC-DRR-F01")
            self.assertEqual(fx["kind"], "adhoc")
            self.assertIsNone(fx["competition"])
            self.assertEqual(fx["seed"], {"kind": "dev", "value": 1})
            self.assertEqual(fx["labels"]["competition"], "demo-duel-rr")
            self.assertEqual(len(d.state.rows), 4)
        # the same entrants in an official competition are refused
        c2 = H.comp(comps["demo-duel-rr"], entrants=ents)
        tasks_i = {r["key"]: cat.task(r) for r in c2.task_refs}
        rep = validate.check(c2, tasks_i, {e["entrant"]: cat.entry(e["entry"]) for e in ents}, schema=False)
        self.assertTrue(any("builtin" in e for e in rep.errors), rep.errors)
        # an unofficial competition never binds hidden seeds
        c3 = H.comp(comps["demo-duel-rr"], official=False, entrants=ents)
        rep = validate.check(c3, tasks_i, {e["entrant"]: cat.entry(e["entry"]) for e in ents}, schema=False)
        self.assertTrue(any("public dev seeds" in e for e in rep.errors), rep.errors)


if __name__ == "__main__":
    unittest.main(verbosity=1)
