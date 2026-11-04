#!/usr/bin/env python3
"""The release boards' new formats (EVALOPS 11-03, plan evalops_1103_zh.md section 4, E1):

  - round_robin_knockout_serial@1 (`eo comp define --board persistent --format rr+ko`): six stand-in entrants plan 15
    round-robin fixtures in 5 rounds of 3; forged Verdicts (a draw, a tie on points, one no_result) seed the
    knockout by points_table@1: semi-finals 1v4 and 2v3, each line continuing from its last commit; then the final
    and the bronze match (a semi-final without a result goes to the higher seed); 19 fixtures in all, nothing more
    for the 5th and 6th lines; the knockout never allows a draw; the classification;
  - points_table@1: a hand-computed table of six (a draw; a tie on points and score difference that head-to-head
    decides; a tie that only the lots decide), the same in any input order and under another hash seed;
  - last_round@1: the last round ranks, a tie there goes to the best round, a line without a last-round result last;
  - best_round@1: the best round ranks, a tie there goes to the second-best round (Chi 11-04);
  - mean_round@1: the mean of the rounds ranks, a round without a valid result counting 0, a tie there goes to the
    best round, then the lots (Chi 11-04 PM).

    python3 framework/competition/tests/test_knockout.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import aggregate, define, dryrun, league, model, schedule, validate  # noqa: E402
from framework.competition.driver import Driver  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402
from framework.competition.tests.test_draws import catalog as draws_catalog  # noqa: E402

S = "sha256:"
SIX = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
KEY = "football-demo-engineer-persistent"         # a persistent duel Task with a draw point (test_draws)

# the round robin's forged results: pair -> (score of the first, score of the second); None: no result
RR = {("alpha", "beta"): (2, 1), ("alpha", "gamma"): (1, 0), ("alpha", "delta"): (1, 1), ("alpha", "epsilon"): (3, 0),
      ("alpha", "zeta"): (2, 0), ("beta", "gamma"): (2, 0), ("beta", "delta"): (1, 0), ("beta", "epsilon"): None,
      ("beta", "zeta"): (3, 1), ("gamma", "delta"): (2, 1), ("gamma", "epsilon"): (1, 0), ("gamma", "zeta"): (2, 0),
      ("delta", "epsilon"): (2, 0), ("delta", "zeta"): (3, 0), ("epsilon", "zeta"): (1, 0)}
# by hand: alpha 4W 1D 13 pts; beta 3W 1L 9 pts (+4); gamma 3W 2L 9 pts (+1); delta 2W 1D 2L 7; epsilon 1W 3 pts;
# zeta 0. Seeding alpha, beta, gamma, delta: SF1 alpha v delta, SF2 beta v gamma.
KO = {"SF1": ("delta", 2, 1), "SF2": None, "F": ("beta", 1, 0), "B": ("gamma", 3, 2)}   # winner, its score, loser's


def score_of(pair):
    if pair in RR:
        return RR[pair]
    r = RR[(pair[1], pair[0])]
    return None if r is None else (r[1], r[0])


class Knockout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cat, self.refs, _ = draws_catalog(True)
        ref = self.refs[KEY]["ref"]
        self.task = self.cat.task(ref)
        ents = dryrun.demo_entries()
        self.ents = [self.cat.entry({"entry": ents[n]["entry_id"]}) for n in SIX]
        self.rec = define.define(board="persistent", task=self.task, entrants=self.ents, comp_id="ko-demo",
                                 code="KO", season="s", seeds="indices:" + ",".join(str(i) for i in range(16)),
                                 draws="allowed", fmt="rr+ko")
        self.comp = model.Competition(self.rec)
        self.d = Driver.create(self.comp, Path(self.tmp.name) / "ko-demo", self.cat, clock=dryrun.Clock(
            "2026-11-03T20:00:00Z", 60), alias_rng=random.Random("ko"))
        self.out = {}                                   # (fixture, seat) -> carry-out digest forged

    def tearDown(self):
        self.tmp.cleanup()

    def test_definition(self):
        sch = self.rec["schedule"]
        self.assertEqual(sch["strategy"], "round_robin_knockout_serial@1")
        self.assertEqual(self.rec["aggregate"]["rule"], "points_table@1")
        self.assertEqual(sch["concurrency"], 3)
        self.assertEqual(len(sch["params"]["rounds"]), 5)
        rep = validate.check(self.comp, {KEY: self.task}, {e.entrant: e for e in self.ents})
        self.assertTrue(rep.ok, rep.errors)
        few = define.define(board="persistent", task=self.task, entrants=self.ents, comp_id="x", season="s",
                            seeds="indices:0,1,2,3,4,5,6,7,8,9,10,11", fmt="rr+ko")
        rep = validate.check(model.Competition(few), {KEY: self.task}, {e.entrant: e for e in self.ents})
        self.assertTrue(any("may run out in the knockout" in e for e in rep.errors), rep.errors)
        with self.assertRaises(define.DefineError):
            define.define(board="arena", task=self.task, entrants=self.ents, comp_id="x", seeds="indices:1",
                          fmt="rr+ko")
        with self.assertRaises(define.DefineError):
            define.define(board="persistent", task=self.task, entrants=self.ents[:3], comp_id="x",
                          seeds="indices:" + ",".join(str(i) for i in range(16)), fmt="rr+ko")

    def test_plan_is_15_fixtures_in_5_rounds(self):
        out = self.d.plan()
        rows = self.d.state.ordered_rows()
        self.assertEqual(len(out["planned"]), 15)
        self.assertEqual([r.fixture_id for r in rows], [f"KO-F{n:02d}" for n in range(1, 16)])
        by_round = Counter(r.labels["round"] for r in rows)
        self.assertEqual(by_round, {1: 3, 2: 3, 3: 3, 4: 3, 5: 3})
        for rnd in range(1, 6):
            names = [e for r in rows if r.labels["round"] == rnd for e in r.seats.values()]
            self.assertEqual(sorted(names), sorted(SIX))                 # a round's pairs are disjoint
        pairs = {frozenset(r.seats.values()) for r in rows}
        self.assertEqual(len(pairs), 15)                                  # every pair once
        self.assertEqual(sorted(out["made"]), ["KO-F01", "KO-F02", "KO-F03"])
        self.assertTrue(all(r.draws for r in rows))                      # the round robin may end level
        self.assertTrue(all(r.labels["stage"] == "round_robin" for r in rows))
        self.assertEqual(self.d.aggregate(write=False)["knockout"]["planned_total"], 19)

    # ------------------------------------------------------------ the forged competition
    def play(self, row) -> None:
        fx = self.d.fixture(row.fixture_id)
        a, b = fx["seats"]["A"]["entry"].split("@")[0], fx["seats"]["B"]["entry"].split("@")[0]
        st = row.labels["stage"]
        if st == "round_robin":
            sc = score_of((a, b))
        else:
            m = KO[row.labels["match"]]
            sc = None if m is None else ((m[1], m[2]) if m[0] == a else (m[2], m[1]))
        if sc is None:                                                    # reruns used up: no_result
            att = H.attempt(fx, self.task, 1, valid=False, rerun="none")
            self.d.record(H.report(row.fixture_id, att))
            return
        ranks = {"A": 1, "B": 1} if sc[0] == sc[1] else ({"A": 1, "B": 2} if sc[0] > sc[1] else {"A": 2, "B": 1})
        out = {s: S + f"{row.fixture_id}-{s}".encode().hex().ljust(64, "0")[:64] for s in ("A", "B")}
        for s in ("A", "B"):
            self.out[(row.fixture_id, s)] = out[s]
        att = H.attempt(fx, self.task, 1, ranks=ranks, scores={"A": float(sc[0]), "B": float(sc[1])}, out=out)
        self.d.record(H.report(row.fixture_id, att))

    def last_commit(self, entrant: str) -> str:
        """The carry-out of the entrant's last resolved fixture so far (the line's last submission)."""
        snap = "empty"
        for r in self.d.state.ordered_rows():
            if r.status == "resolved":
                for s, e in r.seats.items():
                    if e == entrant:
                        snap = self.out[(r.fixture_id, s)]
        return snap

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
                for seat, c in fx["carry_in"].items():                  # carry_in = the line's last submission
                    self.assertEqual(c["snapshot"], self.last_commit(r.seats[seat]), (r.fixture_id, seat))
                self.play(r)
            self.d.advance()

    def test_whole_board(self):
        self.d.plan()
        self.run_until(lambda: len(self.d.state.rows) > 15)
        st = self.d.state
        semis = [r for r in st.ordered_rows() if r.labels["stage"] == "semi_final"]
        self.assertEqual([r.fixture_id for r in semis], ["KO-F16", "KO-F17"])
        self.assertTrue(all(r.terminal for r in st.ordered_rows()[:15]))
        self.assertEqual(st.counts()["no_result"], 1)
        rep = self.d.aggregate(write=False)
        table = rep["round_robin"]["rows"]
        self.assertEqual([r["entrant"] for r in table], ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])
        self.assertEqual([r["points"] for r in table], [13, 9, 9, 7, 3, 0])
        self.assertEqual([r["score_difference"] for r in table[1:3]], [4, 1])
        self.assertEqual(table[0]["drawn"], 1)
        self.assertEqual(rep["knockout"]["seeding"], ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])
        self.assertEqual(rep["knockout"]["qualified"], ["alpha", "beta", "gamma", "delta"])
        self.assertEqual({frozenset(r.seats.values()) for r in semis},
                         {frozenset(("alpha", "delta")), frozenset(("beta", "gamma"))})
        self.assertEqual([r.labels["seeds"] for r in semis], ["1v4", "2v3"])
        for r in semis:
            self.assertFalse(r.draws)                                     # the knockout is decided
            self.assertEqual(r.labels["round"], 6)
            for e in r.seats.values():                                    # each waits for its line's last fixture
                last = [x.fixture_id for x in st.ordered_rows()[:15] if e in x.seats.values()][-1]
                self.assertIn(last, r.depends_on)
        self.assertFalse(rep["primary"]["final"])
        self.run_until(lambda: len(self.d.state.rows) > 17)
        st = self.d.state
        fin = [r for r in st.ordered_rows() if r.labels["stage"] in ("final", "bronze")]
        self.assertEqual([(r.fixture_id, r.labels["stage"]) for r in fin], [("KO-F18", "final"), ("KO-F19", "bronze")])
        self.assertEqual(set(fin[0].seats.values()), {"beta", "delta"})   # SF2 no result: beta, the higher seed
        self.assertEqual(set(fin[1].seats.values()), {"alpha", "gamma"})
        self.assertEqual(fin[0].labels["seeds"], "2v4")
        self.run_until(lambda: all(r.terminal for r in self.d.state.rows.values()) and len(self.d.state.rows) == 19)
        self.d.advance()
        st = self.d.state
        self.assertEqual(len(st.rows), 19)                                # nothing after the final
        for e in ("epsilon", "zeta"):                                     # 5th and 6th stop after the round robin
            self.assertEqual(sum(e in r.seats.values() for r in st.rows.values()), 5)
        for ln in st.lines.values():                                      # seeds never repeat in a line
            seeds = [c.seed_ref for c in ln.commits if c.committed]
            self.assertEqual(len(seeds), len(set(seeds)), ln.line)
        rep = self.d.aggregate(write=False)
        self.assertTrue(rep["primary"]["final"])
        self.assertEqual([(r["entrant"], r["rank"]) for r in rep["primary"]["rows"]],
                         [("beta", 1), ("delta", 2), ("gamma", 3), ("alpha", 4), ("epsilon", 5), ("zeta", 6)])
        self.assertEqual([r["entrant"] for r in rep["standings"]["rows"]],
                         ["beta", "delta", "gamma", "alpha", "epsilon", "zeta"])
        sf2 = next(m for m in rep["knockout"]["matches"] if m["match"] == "SF2")
        self.assertEqual((sf2["status"], sf2["winner"], sf2["decided_by"]),
                         ("no_result", "beta", "higher seed (no result)"))
        stat = self.d.status()
        self.assertEqual(next(f for f in stat["fixtures"] if f["fixture_id"] == "KO-F18")["labels"]["stage"], "final")
        # the ledger replays to the same state, and the knockout's seats are the fixed lot's
        again = Driver(Path(self.tmp.name) / "ko-demo", catalog=self.cat)
        self.assertEqual(again.aggregate(write=False)["primary"]["rows"], rep["primary"]["rows"])
        for r in st.ordered_rows()[15:]:
            hi = r.labels["seeds"].split("v")
            first_hi = schedule.lot_bit(self.comp.id, r.fixture_id, "seats") == 0
            seeding = rep["knockout"]["seeding"]
            a = r.seats["A"]
            self.assertEqual(seeding.index(a) + 1 == int(hi[0]), first_hi, r.fixture_id)


class KnockoutRules(unittest.TestCase):
    def test_ko_result(self):
        from framework.competition.ledger import Row  # noqa: PLC0415
        seed_of = {"a": 1, "b": 4}
        row = Row("X-F16", "t", {"A": "b", "B": "a"}, {}, "A", status="resolved")
        res = PointsTable.result("b", "a", 2, 1)
        row.result = res
        self.assertEqual(schedule.RoundRobinKnockoutSerial.ko_result(row, seed_of), ("b", "a", "result"))
        row.result = PointsTable.result("b", "a", 1, 1)                     # level (should not happen): higher seed
        self.assertEqual(schedule.RoundRobinKnockoutSerial.ko_result(row, seed_of),
                         ("a", "b", "higher seed (level result)"))
        res = PointsTable.result("b", "a", 0, 3)
        res["valid"]["a"] = False                                           # the other side has no valid result
        row.result = res
        self.assertEqual(schedule.RoundRobinKnockoutSerial.ko_result(row, seed_of)[:2], ("b", "a"))
        row.status, row.result = "no_result", None
        self.assertEqual(schedule.RoundRobinKnockoutSerial.ko_result(row, seed_of),
                         ("a", "b", "higher seed (no result)"))

    def test_brief_names_the_knockout(self):
        from framework.competition import brief  # noqa: PLC0415
        tasks, entries, cat, comps = H.demo()
        rec = comps["demo-duel-rrko"]
        ts = tasks["duel-demo-engineer-persistent"][0]
        b = brief.brief(rec, ts)
        self.assertIn("then a knockout", b["rules"][0])
        self.assertTrue(any("5 round-robin matches" in x and "semi-final" in x for x in b["setup"]), b["setup"])
        self.assertIn("5 round-robin matches for each entrant", brief.part_b(rec, ts))


class SimulatedBoard(unittest.TestCase):
    """The demo board (dryrun demo-duel-rrko) through Driver.run with the simulated Runner: a round-robin fixture and a
    semi-final void until their reruns are used up; 19 fixtures, no line ever in flight twice, the classification
    complete; the export passes the spec's checker."""
    def test_run_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks, entries, cat, comps = H.demo()
            d = H.driver(tmp, H.comp(comps["demo-duel-rrko"]), cat)
            d.plan()
            runner = dryrun.SimulatedRunner(Path(tmp) / "runs", d.catalog, void_all={"DKO-F07", "DKO-F16"},
                                            faults={"DKO-F03": {1: ("platform", "gateway_down")}})
            ok = []
            orig = runner.run

            def watch(fx):
                busy = [ln for r in d.state.rows.values() if r.status == "running" for ln in r.lines.values()]
                ok.append(len(busy) == len(set(busy)))
                return orig(fx)
            runner.run = watch
            out = d.run(runner)
            self.assertEqual(out["failed"], {})
            self.assertTrue(all(ok))
            st = d.state
            self.assertEqual(len(st.rows), 19)
            self.assertEqual((st.counts()["resolved"], st.counts()["no_result"]), (17, 2))
            d.close()
            rep = d.aggregate()
            self.assertTrue(rep["primary"]["final"])
            self.assertEqual(sorted(r["rank"] for r in rep["primary"]["rows"]), [1, 2, 3, 4, 5, 6])
            sf1 = next(m for m in rep["knockout"]["matches"] if m["match"] == "SF1")
            self.assertEqual((sf1["status"], sf1["decided_by"]), ("no_result", "higher seed (no result)"))
            self.assertEqual(sf1["winner"], rep["knockout"]["seeding"][0])
            if H.have_schema_tools():
                from framework.competition import checker, driver as driver_mod  # noqa: PLC0415
                driver_mod.export(Path(tmp) / "export", [d], runners=[runner])
                chk = checker.run(Path(tmp) / "export")
                self.assertEqual(chk["errors"], [], chk["output"][-3000:])


class PointsTable(unittest.TestCase):
    """Hand-computed (all two-entrant results; a draw dan 1:1 eve):
        ann  W bob 2:0, W cat 2:0, W eve 1:0          9 pts  +5
        dan  L cat 0:1, W bob 1:0, D eve 1:1          4 pts   0   } level on points, difference and head-to-head
        eve  D dan 1:1, W fay 1:0, L ann 0:1          4 pts   0   } (1 pt each, 1:1): the lots decide
        bob  L ann 0:2, W cat 1:0, L dan 0:1          3 pts  -2   } level on points and difference:
        cat  L ann 0:2, L bob 0:1, W dan 1:0          3 pts  -2   } bob beat cat, head-to-head
        fay  L eve 0:1                                0 pts  -1
    """
    GAMES = [("ann", "bob", 2, 0), ("ann", "cat", 2, 0), ("ann", "eve", 1, 0), ("cat", "dan", 1, 0),
             ("dan", "bob", 1, 0), ("dan", "eve", 1, 1), ("eve", "fay", 1, 0), ("bob", "cat", 1, 0)]
    NAMES = ["ann", "bob", "cat", "dan", "eve", "fay"]
    SALT = "test|points"

    @staticmethod
    def result(a, b, sa, sb) -> dict:
        ra, rb = (1, 1) if sa == sb else ((1, 2) if sa > sb else (2, 1))
        return {"sides": {"A": a, "B": b}, "valid": {a: True, b: True}, "ranks": {a: ra, b: rb},
                "scores": {a: float(sa), b: float(sb)}, "status": {}, "platform": {}}

    def table(self, games=None):
        res = [self.result(*g) for g in (games or self.GAMES)]
        return aggregate.rule_points_table(self.NAMES, res, salt=self.SALT)

    def test_hand_computed(self):
        t = self.table()
        rows = {r["entrant"]: r for r in t["rows"]}
        lots_first = sorted(["dan", "eve"], key=lambda n: league.lots(self.SALT, n))
        self.assertEqual([r["entrant"] for r in t["rows"]], ["ann", *lots_first, "bob", "cat", "fay"])
        self.assertEqual([r["rank"] for r in t["rows"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual([rows[n]["points"] for n in self.NAMES], [9, 3, 3, 4, 4, 0])
        self.assertEqual([rows[n]["score_difference"] for n in self.NAMES], [5, -2, -2, 0, 0, -1])
        self.assertEqual((rows["dan"]["drawn"], rows["eve"]["drawn"]), (1, 1))
        self.assertEqual((rows["dan"]["decided_by"], rows["eve"]["decided_by"]), ("lots", "lots"))
        self.assertEqual((rows["bob"]["decided_by"], rows["cat"]["decided_by"]),
                         ("head-to-head points", "head-to-head points"))
        self.assertNotIn("decided_by", rows["ann"])

    def test_same_in_any_order_and_on_any_host(self):
        base = self.table()
        games = list(self.GAMES)
        random.Random(7).shuffle(games)
        self.assertEqual(self.table(games)["rows"], base["rows"])
        code = ("import json, sys; sys.path.insert(0, %r); from framework.competition.tests.test_knockout import "
                "PointsTable as P; print(json.dumps(P().table()['rows'], sort_keys=True))"
                % str(Path(__file__).resolve().parents[3]))
        outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                               env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "987")]
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(json.loads(outs[0]), json.loads(json.dumps(base["rows"], sort_keys=True)))

    def test_invalid_side_counts_for_no_one(self):
        res = self.result("ann", "bob", 2, 0)
        res["valid"]["bob"] = False
        t = aggregate.rule_points_table(self.NAMES, [res], salt=self.SALT)
        self.assertEqual(t["rows"], [])


class LastRound(unittest.TestCase):
    """last_round@1 on the persistent solo series: round 3 ranks; alpha and beta level there (5), alpha's best
    round (9) beats beta's (6); gamma has no result in round 3 (its best, 10, does not lift it)."""
    SCORES = {"alpha": [9, 4, 5], "beta": [6, 3, 5], "gamma": [10, 8, None]}

    def test_last_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks, entries, cat, comps = H.demo()
            rec = dict(comps["demo-trial-series"])
            rec["aggregate"] = {"rule": "last_round@1", "primary": "last_round", "secondary": None,
                                "missing": "no_result"}
            d = H.driver(tmp, H.comp(rec), cat)
            d.plan()
            task = d.tasks["trial-demo-engineer-persistent"]
            while True:
                ready = [r for r in d.state.ordered_rows() if r.status == "ready"]
                if not ready:
                    break
                for r in ready:
                    fx = d.fixture(r.fixture_id)
                    v = self.SCORES[r.labels["entrant"]][r.labels["seed_index"] - 1]
                    att = H.attempt(fx, task, 1, valid=False, rerun="none") if v is None else \
                        H.attempt(fx, task, 1, ranks={"A": 1}, scores={"A": float(v)})
                    d.record(H.report(r.fixture_id, att))
                d.advance()
            rep = d.aggregate(write=False)
            rows = rep["primary"]["rows"]
            self.assertTrue(rep["primary"]["final"])
            self.assertEqual([(r["entrant"], r["rank"]) for r in rows], [("alpha", 1), ("beta", 2), ("gamma", 3)])
            self.assertEqual([r["last_round_score"] for r in rows], [5.0, 5.0, None])
            self.assertEqual((rows[0]["decided_by"], rows[1]["decided_by"]), ("best round", "best round"))
            self.assertEqual(rows[2]["rounds"], [10.0, 8.0, None])
            self.assertEqual([r["entrant"] for r in rep["standings"]["rows"]], ["alpha", "beta", "gamma"])
            rec["schedule"] = dict(rec["schedule"], strategy="round_robin_serial@1")
            rep = validate.check(H.comp(rec), dict(d.tasks), {})
            self.assertTrue(any("last_round@1" in e for e in rep.errors), rep.errors)



class BestRound(unittest.TestCase):
    """best_round@1 (Chi 11-04) on the persistent solo series: the best round ranks; alpha and beta level there (9),
    alpha's second best (6) beats beta's (5); gamma's best (10) ranks first though its last round has no result."""
    SCORES = {"alpha": [9, 6, 2], "beta": [5, 9, 1], "gamma": [10, 8, None]}

    def test_best_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks, entries, cat, comps = H.demo()
            rec = dict(comps["demo-trial-series"])
            rec["aggregate"] = {"rule": "best_round@1", "primary": "best_round", "secondary": None,
                                "missing": "no_result"}
            d = H.driver(tmp, H.comp(rec), cat)
            d.plan()
            task = d.tasks["trial-demo-engineer-persistent"]
            while True:
                ready = [r for r in d.state.ordered_rows() if r.status == "ready"]
                if not ready:
                    break
                for r in ready:
                    fx = d.fixture(r.fixture_id)
                    v = self.SCORES[r.labels["entrant"]][r.labels["seed_index"] - 1]
                    att = H.attempt(fx, task, 1, valid=False, rerun="none") if v is None else \
                        H.attempt(fx, task, 1, ranks={"A": 1}, scores={"A": float(v)})
                    d.record(H.report(r.fixture_id, att))
                d.advance()
            rep = d.aggregate(write=False)
            rows = rep["primary"]["rows"]
            self.assertEqual([r["entrant"] for r in rows], ["gamma", "alpha", "beta"])
            self.assertEqual([r["best_score"] for r in rows], [10.0, 9.0, 9.0])
            self.assertEqual([r["second_score"] for r in rows], [8.0, 6.0, 5.0])
            self.assertEqual(rows[1]["decided_by"], "second-best round")
            self.assertEqual([r["entrant"] for r in rep["standings"]["rows"]], ["gamma", "alpha", "beta"])
            rec["schedule"] = dict(rec["schedule"], strategy="round_robin_serial@1")
            rep = validate.check(H.comp(rec), dict(d.tasks), {})
            self.assertTrue(any("best_round@1" in e for e in rep.errors), rep.errors)


class MeanRound(unittest.TestCase):
    """mean_round@1 (Chi 11-04 PM, every solo sport of the release) on the persistent solo series: the mean of the 3
    rounds ranks, a round without a valid result counting 0 (as heats_final@1's time trial, #673)."""

    def play(self, scores, peek=None):
        with tempfile.TemporaryDirectory() as tmp:
            tasks, entries, cat, comps = H.demo()
            rec = dict(comps["demo-trial-series"])
            rec["aggregate"] = {"rule": "mean_round@1", "primary": "mean_round", "secondary": None,
                                "missing": "no_result"}
            d = H.driver(tmp, H.comp(rec), cat)
            d.plan()
            task = d.tasks["trial-demo-engineer-persistent"]
            first = True
            while True:
                ready = [r for r in d.state.ordered_rows() if r.status == "ready"]
                if not ready:
                    break
                for r in ready:
                    fx = d.fixture(r.fixture_id)
                    v = scores[r.labels["entrant"]][r.labels["seed_index"] - 1]
                    att = H.attempt(fx, task, 1, valid=False, rerun="none") if v is None else \
                        H.attempt(fx, task, 1, ranks={"A": 1}, scores={"A": float(v)})
                    d.record(H.report(r.fixture_id, att))
                if first and peek is not None:
                    peek(d.aggregate(write=False))
                    first = False
                d.advance()
            rep = d.aggregate(write=False)
            rec["schedule"] = dict(rec["schedule"], strategy="round_robin_serial@1")
            bad = validate.check(H.comp(rec), dict(d.tasks), {})
            return rep, bad

    def test_mean_missing_counts_zero(self):
        """alpha and beta level on the mean (6): alpha's best round (9) beats beta's (6); gamma's third round has no
        valid result and counts 0, so its mean is (14 + 1 + 0) / 3 = 5 (its mean over the valid rounds, 7.5, would
        have ranked it first)."""
        seen = {}

        def peek(rep):                      # after round 1: provisional, the sum so far / 3
            seen.update({r["entrant"]: (r["mean_score"], r["pending"]) for r in rep["primary"]["rows"]})
            seen["final"] = rep["primary"]["final"]
        rep, bad = self.play({"alpha": [9, 3, 6], "beta": [6, 6, 6], "gamma": [14, 1, None]}, peek)
        self.assertEqual(seen, {"alpha": (3.0, 2), "beta": (2.0, 2), "gamma": (round(14 / 3, 9), 2), "final": False})
        rows = rep["primary"]["rows"]
        self.assertTrue(rep["primary"]["final"])
        self.assertEqual(rep["primary"]["rule"], "mean_round@1")
        self.assertEqual([(r["entrant"], r["rank"]) for r in rows], [("alpha", 1), ("beta", 2), ("gamma", 3)])
        self.assertEqual([r["mean_score"] for r in rows], [6.0, 6.0, 5.0])
        self.assertEqual([r["best_score"] for r in rows], [9.0, 6.0, 14.0])
        self.assertEqual((rows[0]["decided_by"], rows[1]["decided_by"]), ("best round", "best round"))
        self.assertNotIn("decided_by", rows[2])
        self.assertEqual((rows[2]["rounds"], rows[2]["no_result"], rows[2]["played"]), ([14.0, 1.0, None], 1, 2))
        self.assertEqual([r["entrant"] for r in rep["standings"]["rows"]], ["alpha", "beta", "gamma"])
        self.assertTrue(any("mean_round@1" in e for e in bad.errors), bad.errors)

    def test_full_tie_goes_to_lots(self):
        """alpha and beta level on the mean (6) and the best round (7): the lots (sha256 of the competition id and the
        entrant) decide; gamma without a valid round: mean 0, last."""
        rep, _ = self.play({"alpha": [7, 5, 6], "beta": [5, 7, 6], "gamma": [None, None, None]})
        rows = rep["primary"]["rows"]
        salt = f"{rep['competition_id']}|mean_round"
        want = sorted(["alpha", "beta"], key=lambda e: league.lots(salt, e)) + ["gamma"]
        self.assertEqual([r["entrant"] for r in rows], want)
        self.assertEqual((rows[0]["decided_by"], rows[1]["decided_by"]), ("lots", "lots"))
        self.assertEqual((rows[2]["mean_score"], rows[2]["best_score"], rows[2]["no_result"]), (0.0, None, 3))


if __name__ == "__main__":
    unittest.main()
