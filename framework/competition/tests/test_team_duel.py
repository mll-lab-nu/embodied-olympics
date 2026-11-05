#!/usr/bin/env python3
"""The team duel's Persistent boards (TEAMDUEL 11-04, Chi: HSL Team = three seats of one model against three seats of
another, Open Arena + Olympics Championship): a persistent team Task (two sides of three seats, one robot each).

  - define: a persistent board of a team Task gets lines per_entrant_seat, one_seat_per_side false; validate refuses
    the old pair (per_entrant, true) for it and the new pair for a one-seat-per-side Task;
  - round_robin_serial@1: every seat of a side filled with its entrant; one line per seat position L-<entrant>-<k>
    whichever side the entrant sits on; all of an entrant's lines wait for its previous fixture;
  - round_robin_knockout_serial@1, the whole board with forged Verdicts (the test_knockout results): 15 round-robin
    fixtures of 6 seats, each seat's carry_in = the last commit of its own line (each seat carried out its own
    snapshot), seeding by the points table, semi-finals 1v4 / 2v3, final + bronze (19), the classification; each
    line commits once per fixture its entrant played, no seed twice in a line;
  - the Runner's fixture seating check: a persistent team fixture needs every seat on its own line.

    python3 framework/competition/tests/test_team_duel.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import copy
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import define, dryrun, model, records, schedule, validate  # noqa: E402
from framework.competition.driver import Driver  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402
from framework.competition.tests.test_draws import DRAWS  # noqa: E402
from framework.competition.tests.test_knockout import KO, SIX, score_of  # noqa: E402

S = "sha256:"
KEY = "team-demo-engineer-persistent"
DUEL_KEY = "duel1-demo-engineer-persistent"
A_SEATS, B_SEATS = ["A1", "A2", "A3"], ["B1", "B2", "B3"]


def team_sides(persistent_lines: bool) -> list:
    out = []
    for side, seats, robots in (("A", A_SEATS, ["r1", "r2", "r3"]), ("B", B_SEATS, ["r4", "r5", "r6"])):
        s = {"id": side, "kind": "entrant", "robots": robots,
             "seats": [{"id": x, "robots": [r]} for x, r in zip(seats, robots)], "team_channel": True}
        if persistent_lines:
            s["persistent_lines"] = "per_entrant_seat"
        out.append(s)
    return out


def catalog():
    tasks, entries = dryrun.demo_tasks(), dryrun.demo_entries()
    recs = [r for t in tasks.values() for r in t] + list(entries.values())
    refs = {}
    duel = [{"id": "A", "kind": "entrant", "robots": ["r1"], "seats": [{"id": "A", "robots": ["r1"]}]},
            {"id": "B", "kind": "entrant", "robots": ["r2"], "seats": [{"id": "B", "robots": ["r2"]}]}]
    for key, sides, cell in ((KEY, team_sides(True), "team-demo"), (DUEL_KEY, duel, "duel-demo")):
        ts = dryrun.demo_taskspec(key, sides=copy.deepcopy(sides), first=["A", "B"], cell=cell,
                                  continuity="persistent", fmt="team" if key == KEY else "duel")
        ts["scoring"]["draws"] = dict(DRAWS)
        lock, rel = dryrun.demo_release(ts)
        recs += [ts, lock, rel]
        refs[key] = {"key": key, "release": rel["release"]}
    return model.RecordCatalog(records.RecordSet(recs)), refs


class Definition(unittest.TestCase):
    def setUp(self):
        self.cat, self.refs = catalog()
        ents = dryrun.demo_entries()
        self.ents = [self.cat.entry({"entry": ents[n]["entry_id"]}) for n in SIX]
        self.task = self.cat.task(self.refs[KEY])
        self.duel = self.cat.task(self.refs[DUEL_KEY])

    def rec(self, task, fmt="rr+ko", n=16, matches=None):
        return define.define(board="persistent", task=task, entrants=self.ents, comp_id="td-demo", code="TD",
                             season="s", seeds="indices:" + ",".join(str(i) for i in range(n)), draws="allowed",
                             fmt=fmt, matches=matches)

    def check(self, rec, task):
        return validate.check(model.Competition(rec), {task.key: task}, {e.entrant: e for e in self.ents})

    def test_define_and_validate(self):
        rec = self.rec(self.task)
        p = rec["continuity"]["persistent"]
        self.assertEqual((p["lines"], p["one_seat_per_side"]), ("per_entrant_seat", False))
        rep = self.check(rec, self.task)
        self.assertTrue(rep.ok, rep.errors)
        old = copy.deepcopy(rec)
        old["continuity"]["persistent"].update(lines="per_entrant", one_seat_per_side=True)
        rep = self.check(old, self.task)
        self.assertTrue(any("several seats" in e for e in rep.errors), rep.errors)
        duel = self.rec(self.duel)
        self.assertEqual(duel["continuity"]["persistent"]["lines"], "per_entrant")      # one seat per side: as before
        self.assertTrue(self.check(duel, self.duel).ok)
        duel["continuity"]["persistent"].update(lines="per_entrant_seat", one_seat_per_side=False)
        rep = self.check(duel, self.duel)
        self.assertTrue(any("one seat per side" in e for e in rep.errors), rep.errors)
        mixed = copy.deepcopy(rec)
        mixed["continuity"]["persistent"]["one_seat_per_side"] = True                  # an inconsistent pair
        self.assertTrue(any("per_entrant_seat with false" in e for e in self.check(mixed, self.task).errors))

    def test_round_robin_serial_lines_per_seat(self):
        rec = self.rec(self.task, fmt="rr", n=12, matches=5)
        comp = model.Competition(rec)
        self.assertEqual(comp.strategy, "round_robin_serial@1")
        ctx = schedule.Context(comp=comp, tasks={KEY: self.task}, entrants=comp.entrant_names)
        errs, _ = schedule.get(comp.strategy).check(ctx)
        self.assertEqual(errs, [])
        rows = schedule.get(comp.strategy).plan(ctx)
        last: dict = {}
        for r in rows:
            self.assertEqual(sorted(r.seats), sorted(A_SEATS + B_SEATS))
            a, b = r.seats["A1"], r.seats["B1"]
            self.assertEqual({r.seats[s] for s in A_SEATS}, {a})
            self.assertEqual({r.seats[s] for s in B_SEATS}, {b})
            for s in A_SEATS + B_SEATS:                          # line k = the k-th seat of the side, either side
                self.assertEqual(r.lines[s], f"L-{r.seats[s]}-{int(s[1])}")
            self.assertEqual(len(set(r.lines.values())), 6)
            self.assertEqual(set(r.depends_on), {last[e] for e in (a, b) if e in last})
            last[a] = last[b] = r.fixture_id
        sides = Counter((r.seats["A1"], "A") for r in rows) + Counter((r.seats["B1"], "B") for r in rows)
        self.assertTrue(all(sides[(e, "A")] and sides[(e, "B")] for e in comp.entrant_names))  # both sides played


class WholeBoard(unittest.TestCase):
    """round_robin_knockout_serial@1 over a team Task, played with forged Verdicts."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cat, self.refs = catalog()
        self.task = self.cat.task(self.refs[KEY])
        ents = dryrun.demo_entries()
        self.ents = [self.cat.entry({"entry": ents[n]["entry_id"]}) for n in SIX]
        self.rec = define.define(board="persistent", task=self.task, entrants=self.ents, comp_id="td-demo",
                                 code="TD", season="s", seeds="indices:" + ",".join(str(i) for i in range(16)),
                                 draws="allowed", fmt="rr+ko")
        self.comp = model.Competition(self.rec)
        self.d = Driver.create(self.comp, Path(self.tmp.name) / "td-demo", self.cat, clock=dryrun.Clock(
            "2026-11-05T06:00:00Z", 60), alias_rng=random.Random("td"))
        self.out = {}                                   # (fixture, seat) -> carry-out digest forged
        self.commits: dict = {}                         # line -> carry-outs in order (what the test expects)

    def tearDown(self):
        self.tmp.cleanup()

    def play(self, row) -> None:
        fx = self.d.fixture(row.fixture_id)
        a, b = fx["seats"]["A1"]["entry"].split("@")[0], fx["seats"]["B1"]["entry"].split("@")[0]
        for s in A_SEATS + B_SEATS:                     # every seat of a side holds its entrant
            self.assertEqual(fx["seats"][s]["entry"].split("@")[0], a if s[0] == "A" else b)
        if row.labels["stage"] == "round_robin":
            sc = score_of((a, b))
        else:
            m = KO[row.labels["match"]]
            sc = None if m is None else ((m[1], m[2]) if m[0] == a else (m[2], m[1]))
        if sc is None:                                  # reruns used up: no_result
            self.d.record(H.report(row.fixture_id, H.attempt(fx, self.task, 1, valid=False, rerun="none")))
            return
        ranks = {"A": 1, "B": 1} if sc[0] == sc[1] else ({"A": 1, "B": 2} if sc[0] > sc[1] else {"A": 2, "B": 1})
        out = {s: S + f"{row.fixture_id}-{s}".encode().hex().ljust(64, "0")[:64] for s in A_SEATS + B_SEATS}
        for s, dg in out.items():
            self.out[(row.fixture_id, s)] = dg
            self.commits.setdefault(fx["carry_in"][s]["line"], []).append(dg)
        att = H.attempt(fx, self.task, 1, ranks=ranks, scores={"A": float(sc[0]), "B": float(sc[1])}, out=out)
        self.d.record(H.report(row.fixture_id, att))

    def run_until(self, stop) -> None:
        while not stop():
            ready = [r for r in self.d.state.ordered_rows() if r.status == "ready"]
            if not ready:
                self.d.advance()
                ready = [r for r in self.d.state.ordered_rows() if r.status == "ready"]
                if not ready:
                    return
            for r in ready:
                fx = self.d.fixture(r.fixture_id)
                for seat, c in fx["carry_in"].items():   # each seat continues its OWN line's last commit
                    e = r.seats[seat]
                    self.assertEqual(c["line"], f"L-{e}-{int(seat[1])}", (r.fixture_id, seat))
                    want = (self.commits.get(c["line"]) or ["empty"])[-1]
                    self.assertEqual(c["snapshot"], want, (r.fixture_id, seat))
                self.play(r)
            self.d.advance()

    def test_whole_board(self):
        out = self.d.plan()
        self.assertEqual(len(out["planned"]), 15)
        rows = self.d.state.ordered_rows()
        self.assertTrue(all(len(r.seats) == 6 and len(set(r.lines.values())) == 6 for r in rows))
        self.assertEqual(self.d.aggregate(write=False)["knockout"]["planned_total"], 19)
        self.run_until(lambda: len(self.d.state.rows) > 15)
        st = self.d.state
        semis = [r for r in st.ordered_rows() if r.labels["stage"] == "semi_final"]
        self.assertEqual({frozenset(r.seats.values()) for r in semis},
                         {frozenset(("alpha", "delta")), frozenset(("beta", "gamma"))})
        for r in semis:                                  # 6 seats, lines per seat, deps on both entrants' last rows
            self.assertEqual(len(r.seats), 6)
            for e in set(r.seats.values()):
                last = [x.fixture_id for x in st.ordered_rows()[:15] if e in x.seats.values()][-1]
                self.assertIn(last, r.depends_on)
        rep = self.d.aggregate(write=False)
        self.assertEqual(rep["knockout"]["seeding"], ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])
        self.run_until(lambda: all(r.terminal for r in self.d.state.rows.values()) and len(self.d.state.rows) == 19)
        self.d.advance()
        st = self.d.state
        self.assertEqual(len(st.rows), 19)
        fin = [r for r in st.ordered_rows() if r.labels["stage"] in ("final", "bronze")]
        self.assertEqual(set(fin[0].seats.values()), {"beta", "delta"})   # SF2 no result: beta, the higher seed
        self.assertEqual(set(fin[1].seats.values()), {"alpha", "gamma"})
        rep = self.d.aggregate(write=False)
        self.assertTrue(rep["primary"]["final"])
        self.assertEqual([(r["entrant"], r["rank"]) for r in rep["primary"]["rows"]],
                         [("beta", 1), ("delta", 2), ("gamma", 3), ("alpha", 4), ("epsilon", 5), ("zeta", 6)])
        sf2 = next(m for m in rep["knockout"]["matches"] if m["match"] == "SF2")
        self.assertEqual((sf2["a"] != sf2["b"], sf2["winner"]), (True, "beta"))
        # 18 lines (6 entrants x 3 seat positions); each commits once per resolved fixture of its entrant
        self.assertEqual(len(st.lines), 18)
        for ln in st.lines.values():
            e = ln.entrant
            played = [r for r in st.ordered_rows() if e in r.seats.values() and r.status == "resolved"]
            committed = [c for c in ln.commits if c.committed]
            self.assertEqual(len(committed), len(played), ln.line)
            self.assertEqual([c.carry_out for c in committed], self.commits[ln.line])
            seeds = [c.seed_ref for c in committed]
            self.assertEqual(len(seeds), len(set(seeds)), ln.line)
        again = Driver(Path(self.tmp.name) / "td-demo", catalog=self.cat)     # the ledger replays
        self.assertEqual(again.aggregate(write=False)["primary"]["rows"], rep["primary"]["rows"])


class Seating(unittest.TestCase):
    """framework/run/fixture.py seating_problems for a persistent team fixture."""

    def test_team_fixture_needs_a_line_per_seat(self):
        from framework.run import fixture as rfx  # noqa: PLC0415

        class T:
            key = KEY
            sides = {s: s[0] for s in A_SEATS + B_SEATS}
            taskspec = {"slots": {"sides": team_sides(True)}}
        seats = {s: {"entry": ("alpha@v1" if s[0] == "A" else "beta@v1")} for s in A_SEATS + B_SEATS}
        ci = {s: {"line": f"L-{seats[s]['entry'][:-3]}-{s[1]}", "position": 1, "of": 5, "snapshot": "empty",
                  "from_run": None} for s in seats}
        fx = {"continuity": "persistent", "kind": "official", "seats": seats, "carry_in": ci}
        self.assertEqual(rfx.seating_problems(fx, T), [])
        same = dict(ci, A2=ci["A1"])                                       # two seats on one line
        self.assertTrue(rfx.seating_problems(dict(fx, carry_in=same), T))

        class Old(T):                                                     # a team Task without per-seat lines
            taskspec = {"slots": {"sides": team_sides(False)}}
        self.assertTrue(any("one seat per side" in p for p in rfx.seating_problems(fx, Old)))


if __name__ == "__main__":
    unittest.main()
