#!/usr/bin/env python3
"""Aggregation known answers: Bradley-Terry ratings of the spec draft's two round robins (1631.4 / 1500.0 / 1368.6 and
1627.7 / 1457.3 / 1415.0), its standard error in a closed-form case, Wilson intervals, the fixed-opponent board of
config A (ties broken by the mean point share), points with count-back and shared ranks, a perfect record, a
disconnected field; void verdicts, invalid sides and no_result fixtures counting for nobody.

    python3 framework/competition/tests/test_aggregate.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import aggregate as agg  # noqa: E402
from framework.competition.ledger import Row  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402


def duel(a, b, a_wins: bool, metric=None):
    """A minimal result of a two-entrant fixture."""
    return {"sides": {"A": a, "B": b}, "valid": {a: True, b: True}, "ranks": {a: 1 if a_wins else 2,
            b: 2 if a_wins else 1}, "scores": {a: 5.0 if a_wins else 2.0, b: 2.0 if a_wins else 5.0},
            "platform": {}, "metrics": {}}


def matrix_results(wins: dict) -> list:
    """Results from {(a, b): a's wins over b}."""
    out = []
    for (a, b), n in wins.items():
        out += [duel(a, b, True) for _ in range(n)]
    return out


def solo(e, won: bool, share: float):
    return {"sides": {"A": e}, "valid": {e: True}, "ranks": {e: 1 if won else 2}, "scores": {e: 5.0},
            "platform": {"B": {"rank": 2 if won else 1, "score": 3.0, "valid": True, "level": "L1"}},
            "metrics": {e: {"point_share": share}}}


class BradleyTerry(unittest.TestCase):
    def test_spec_round_robin_known_answer(self):
        names = ["opus", "astra", "sol"]
        res = matrix_results({("opus", "astra"): 4, ("astra", "opus"): 2,
                              ("opus", "sol"): 5, ("sol", "opus"): 1,
                              ("astra", "sol"): 4, ("sol", "astra"): 2})
        t = agg.rule_pairwise_bt(names, res)
        got = {r["entrant"]: (r["rank"], r["played"], r["won"], r["rating"]) for r in t["rows"]}
        self.assertEqual(got, {"opus": (1, 12, 9, 1631.4), "astra": (2, 12, 6, 1500.0),
                               "sol": (3, 12, 3, 1368.6)})
        self.assertEqual(t["matrix"]["opus"], {"astra": "4-2", "sol": "5-1"})
        self.assertEqual(t["matrix"]["sol"], {"opus": "1-5", "astra": "2-4"})
        self.assertFalse(t["regularized"])

    def test_spec_persistent_known_answer(self):
        names = ["opus", "astra", "sol"]
        res = matrix_results({("opus", "astra"): 4, ("astra", "opus"): 2,
                              ("opus", "sol"): 5, ("sol", "opus"): 1,
                              ("sol", "astra"): 4, ("astra", "sol"): 2})
        t = agg.rule_pairwise_bt(names, res)
        got = {r["entrant"]: (r["rank"], r["rating"]) for r in t["rows"]}
        self.assertEqual(got, {"opus": (1, 1627.7), "sol": (2, 1457.3), "astra": (3, 1415.0)})

    def test_standard_error_closed_form(self):
        # two entrants, 2-2: Var(theta_1) = 1 / n with the geometric mean fixed -> SE = 400 / ln 10 / 2
        bt = agg.bradley_terry(["x", "y"], {("x", "y"): 2, ("y", "x"): 2})
        self.assertAlmostEqual(bt["rating"]["x"], 1500.0, places=6)
        self.assertAlmostEqual(bt["se"]["x"], 400 / math.log(10) / 2, places=6)

    def test_perfect_record_and_disconnected(self):
        bt = agg.bradley_terry(["x", "y", "z"], {("x", "y"): 3, ("x", "z"): 3, ("y", "z"): 2, ("z", "y"): 1})
        self.assertTrue(bt["regularized"])
        self.assertTrue(all(math.isfinite(v) for v in bt["rating"].values()))
        self.assertGreater(bt["rating"]["x"], bt["rating"]["y"])
        bt = agg.bradley_terry(["a", "b", "c", "d"], {("a", "b"): 1, ("b", "a"): 1, ("c", "d"): 1, ("d", "c"): 1})
        self.assertIsNone(bt["rating"]["a"])
        self.assertIn("not connected", bt["note"])

    def test_draws_count_half(self):
        r = duel("x", "y", True)
        r["ranks"] = {"x": 1, "y": 1}
        t = agg.rule_pairwise_bt(["x", "y"], [r, duel("x", "y", True)])
        rows = {x["entrant"]: x for x in t["rows"]}
        self.assertEqual((rows["x"]["won"], rows["x"]["drawn"], rows["x"]["points"]), (1, 1, 0.75))
        self.assertEqual(t["matrix"]["x"]["y"], "1-0-1")


class Intervals(unittest.TestCase):
    def test_wilson(self):
        self.assertIsNone(agg.wilson(0, 0))
        self.assertEqual(agg.wilson(5, 10), [0.2366, 0.7634])
        self.assertEqual(agg.wilson(0, 6)[0], 0.0)
        self.assertEqual(agg.wilson(6, 6)[1], 1.0)


class Tables(unittest.TestCase):
    def test_fixed_opponent_board_of_config_a(self):
        res = ([solo("opus", w, s) for w, s in [(1, .7), (1, .7), (0, .45), (1, .75), (1, .65)]]
               + [solo("astra", w, s) for w, s in [(1, .55), (0, .3), (1, .6), (0, .4), (1, .55)]]
               + [solo("luna", w, s) for w, s in [(0, .2), (1, .55), (1, .6), (1, .6), (0, .3)]])
        t = agg.rule_win_rate(["opus", "astra", "luna"], res, metric="point_share")
        rows = [(r["entrant"], r["rank"], r["played"], r["won"], r["points"], r["note"]) for r in t["rows"]]
        self.assertEqual(rows, [("opus", 1, 5, 4, 0.8, "mean point_share 0.65"),
                                ("astra", 2, 5, 3, 0.6, "mean point_share 0.48"),
                                ("luna", 3, 5, 3, 0.6, "mean point_share 0.45")])
        st = agg.standings_record("win_rate@1", "2026-11-03T12:00:00Z", t)
        self.assertEqual(st["rows"][0], {"entrant": "opus", "rank": 1, "played": 5, "won": 4, "points": 0.8,
                                         "note": "mean point_share 0.65"})

    def test_points_count_back_and_shared_ranks(self):
        def race(order, pts):
            return {"sides": {s: e for s, e in zip("ABC", order)}, "valid": {e: True for e in order},
                    "ranks": {e: i + 1 for i, e in enumerate(order)}, "scores": dict(zip(order, pts)),
                    "platform": {}, "metrics": {}}
        res = [race(["x", "y", "z"], [10, 6, 2]), race(["z", "y", "x"], [10, 6, 2])]
        t = agg.rule_points_total(["x", "y", "z"], res, secondary="bradley_terry")
        got = {r["entrant"]: (r["rank"], r["points"], r["won"]) for r in t["rows"]}
        self.assertEqual(got, {"x": (1, 12.0, 1), "z": (1, 12.0, 1), "y": (3, 12.0, 0)})
        self.assertIn("y", t["matrix"])

    def test_mean_score(self):
        res = [{"sides": {"A": "x"}, "valid": {"x": True}, "ranks": {"x": 1}, "scores": {"x": v}, "platform": {}}
               for v in (2.0, 4.0)]
        t = agg.rule_mean_score(["x"], res)
        self.assertEqual(t["rows"][0]["points"], 3.0)
        self.assertEqual(len(t["rows"][0]["points_ci95"]), 2)


class FromVerdicts(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()
        self.field = self.cat.task(H.dryrun._ref(self.tasks, "field-demo-engineer"))
        self.duel = self.cat.task(H.dryrun._ref(self.tasks, "duel-demo-engineer"))
        six = list(H.dryrun.STAND_INS)
        self.fx = {"fixture_id": "DGP-F01", "task": self.field.ref, "continuity": "fresh",
                   "seats": {s: {"entry": f"{e}@v1", "entry_digest": "sha256:" + "0" * 64} for s, e in zip("ABCDEF", six)},
                   "carry_in": {s: "none" for s in "ABCDEF"}}
        self.row = Row("DGP-F01", "field-demo-engineer", dict(zip("ABCDEF", six)), {}, "A")

    def test_invalid_side_takes_no_part(self):
        ranks = {s: i + 1 for i, s in enumerate("ABCDEF")} | {"S1": 7, "S2": 8}
        v = H.verdict(self.fx, self.field, ranks=ranks, invalid_sides=("C",))
        res = agg.result_from_verdict(v, self.row, self.field)
        self.assertFalse(res["valid"]["gamma"])
        self.assertIsNone(res["ranks"]["gamma"])
        self.assertNotIn("gamma", res["ranking"])
        self.assertEqual(res["winner"], "alpha")
        self.assertEqual(res["platform"]["S2"]["level"], "L2")
        pairs = agg.pairs_of(res)
        self.assertEqual(len(pairs), 10)                       # 5 valid entrant sides: C(5, 2)
        self.assertTrue(all("gamma" not in (a, b) for a, b, _ in pairs))

    def test_solo_score_without_a_rank_counts(self):
        """A solo score Task (a time trial): the Judge ranks nobody; a valid side's score is its result (before,
        the drone time trial's scores were dropped for want of a rank, and its board stayed empty)."""
        solo = SimpleNamespace(seat_side={"A": "A"}, platform_sides=[])
        row = Row("DDA-F01", "drone-racing", {"A": "alpha"}, {}, "A")
        v = {"schema": "eo-verdict/1", "fixture_id": "DDA-F01", "run_id": "DDA-F01/run-1", "valid": True,
             "sides": {"A": {"kind": "entrant", "entries": {"A": "alpha@v1"}, "status": "finished", "rank": None,
                             "score": 1.65, "valid": True, "metrics": {"continuous": 1.65}}}, "winner": None}
        res = agg.result_from_verdict(v, row, solo)
        self.assertEqual((res["valid"]["alpha"], res["scores"]["alpha"], res["ranking"]), (True, 1.65, []))
        table = agg.rule_mean_score(["alpha"], [res])
        self.assertEqual(table["rows"][0]["points"], 1.65)
        v["sides"]["A"].update(score=None)                      # no rank and no score: no result for the side
        self.assertFalse(agg.result_from_verdict(v, row, solo)["valid"]["alpha"])

    def test_void_and_foreign_verdicts_are_refused(self):
        v = H.verdict(self.fx, self.field, valid=False)
        with self.assertRaises(ValueError):
            agg.result_from_verdict(v, self.row, self.field)
        v = H.verdict(self.fx, self.field)
        v["fixture_id"] = "DGP-F02"
        with self.assertRaises(ValueError):
            agg.result_from_verdict(v, self.row, self.field)
        v = H.verdict(self.fx, self.field)
        v["sides"]["A"]["entries"] = {"A": "omega@v1"}
        with self.assertRaises(ValueError):
            agg.result_from_verdict(v, self.row, self.field)

    def test_no_result_and_void_runs_count_for_nobody(self):
        comp = H.comp(self.comps["demo-duel-rr"])
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, comp, self.cat)
            d.plan()
            f1, f2 = d.fixture("DRR-F01"), d.fixture("DRR-F02")
            d.record(H.report("DRR-F01", H.attempt(f1, self.duel, 1, valid=False, rerun="scheduled"),
                              H.attempt(f1, self.duel, 2, winner="A")))
            d.record(H.report("DRR-F02", H.attempt(f2, self.duel, 1, valid=False, rerun="scheduled"),
                              H.attempt(f2, self.duel, 2, valid=False, rerun="exhausted")))
            self.assertEqual(d.state.rows["DRR-F01"].status, "resolved")
            self.assertEqual(d.state.rows["DRR-F02"].status, "no_result")
            self.assertIn("run-1 void", d.state.rows["DRR-F01"].summary)
            self.assertTrue(d.state.rows["DRR-F02"].summary.startswith("no result (reruns used up)"))
            rep = d.aggregate(write=False)
            t = rep["tables"][0]
            self.assertEqual(t["fixtures"], {"fixtures": 18, "resolved": 1, "no_result": 1, "pending": 16})
            rows = {r["entrant"]: r for r in t["rows"]}
            self.assertEqual((rows["alpha"]["played"], rows["alpha"]["won"]), (1, 1))
            self.assertEqual((rows["beta"]["played"], rows["beta"]["won"]), (1, 0))
            self.assertEqual(rep["standings"]["matrix"]["alpha"], {"beta": "1-0"})

    def test_a_no_show_is_a_forfeit_never_a_0_0(self):
        """Rehearsal 11-05 (HSL duel): B never sent start; the Verdict: winner A, both scores 0, B's exit no_show.
        The fixture's line said 'A 0:0 (opus)' and read as a draw: now 'no-show: B (beta) did not start; A (alpha)
        wins by forfeit', the result says so, and the points table counts the win as one by forfeit."""
        comp = H.comp(self.comps["demo-duel-rr"])
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, comp, self.cat)
            d.plan()
            f1 = d.fixture("DRR-F01")
            row = d.state.rows["DRR-F01"]
            v = H.verdict(f1, self.duel, winner="A", scores={"A": 0.0, "B": 0.0})
            v["termination"] = "no_show"
            v["sides"]["B"].update(exit="no_show", status="retired")
            res = agg.result_from_verdict(v, row, self.duel)
            a, b = res["sides"]["A"], res["sides"]["B"]
            self.assertEqual(res["forfeit"], {"side": "B", "entrant": b, "reason": "no_show"})
            self.assertEqual(res["termination"], "no_show")
            line = agg.summary_line(res, [])
            self.assertEqual(line, f"no-show: B ({b}) did not start; A ({a}) wins by forfeit")
            self.assertNotIn("0:0", line)
            t = agg.rule_points_table([a, b], [res])
            rows = {r["entrant"]: r for r in t["rows"]}
            self.assertEqual((rows[a]["won"], rows[a]["points"]), (1, 3))           # still a win (no-show loses)
            self.assertTrue(rows[a]["note"].endswith(", 1 won by forfeit"))
            self.assertTrue(rows[b]["note"].endswith(", 1 no-show"))
            self.assertTrue(any(n.startswith("1 result(s) by forfeit") for n in t["notes"]))
            played = agg.result_from_verdict(H.verdict(f1, self.duel, winner="A"), row, self.duel)
            self.assertNotIn("forfeit", played)                                    # a played match is unchanged
            self.assertEqual(agg.summary_line(played, []), f"A 1:0 ({a})")
            v = H.verdict(f1, self.duel, winner="A")                       # a forfeit after play keeps its score
            v["sides"]["B"].update(exit="resigned")
            res = agg.result_from_verdict(v, row, self.duel)
            self.assertEqual(agg.summary_line(res, []), f"A 1:0 ({a}), B forfeited (resigned)")

    def test_points_table_lower_is_better_scores(self):
        """Season 1 billiards Open Arena (ANALYSIS-R3 11-09): the side scores are the balls LEFT, so the points
        table's score difference must be against - for. Three entrants level on 3 points each: a beat b 2:3, b beat c
        0:7, c beat a 1:6 (balls left). Higher-is-better reading: a +4, c +2, b -6 (a first); lower-is-better: b +6,
        c -2, a -4 (b first). The default (higher) is unchanged."""
        def bil(x, y, sx, sy):                   # x wins with sx balls left, y has sy left
            return {"sides": {"A": x, "B": y}, "valid": {x: True, y: True}, "ranks": {x: 1, y: 2},
                    "scores": {x: float(sx), y: float(sy)}, "platform": {}, "metrics": {}}
        res = [bil("a", "b", 2, 3), bil("b", "c", 0, 7), bil("c", "a", 1, 6)]
        hi = agg.rule_points_table(["a", "b", "c"], res)
        self.assertEqual([r["entrant"] for r in hi["rows"]], ["a", "c", "b"])
        self.assertEqual([r["score_difference"] for r in hi["rows"]], [4, 2, -6])
        lo = agg.rule_points_table(["a", "b", "c"], res, lower_better=True)
        self.assertEqual([r["entrant"] for r in lo["rows"]], ["b", "c", "a"])
        self.assertEqual([r["score_difference"] for r in lo["rows"]], [6, -2, -4])
        by = {r["entrant"]: r for r in lo["rows"]}
        self.assertEqual((by["b"]["score_for"], by["b"]["score_against"]), (3, 9))   # the own scores stay as they are
        self.assertIn("side scores are lower-is-better: score difference = score against - score for", lo["notes"])
        self.assertFalse(any("lower-is-better" in n for n in hi["notes"]))
        # p and q level on points (6) and on the score difference in both readings (-6 / +6); their head-to-head
        # (p 1:4 win, q 0:2 win) is -1 for p read higher-is-better and +1 read lower-is-better
        two = [bil("p", "q", 1, 4), bil("q", "p", 0, 2), bil("p", "r", 0, 5), bil("q", "r", 0, 7)]
        hi2 = agg.rule_points_table(["p", "q", "r"], two)
        lo2 = agg.rule_points_table(["p", "q", "r"], two, lower_better=True)
        self.assertEqual([r["entrant"] for r in hi2["rows"]], ["q", "p", "r"])
        self.assertEqual([r["entrant"] for r in lo2["rows"]], ["p", "q", "r"])
        self.assertEqual(lo2["rows"][0]["decided_by"], "head-to-head score difference")

    def test_side_scores_reads_the_definition(self):
        """aggregate.side_scores in the definition switches points_table@1 (the board's tables and the knockout's
        seeding) to the lower-is-better difference; absent: higher."""
        self.assertFalse(agg.side_scores_lower(SimpleNamespace(aggregate={"rule": "points_table@1"})))
        self.assertTrue(agg.side_scores_lower(SimpleNamespace(aggregate={"side_scores": "lower"})))
        self.assertFalse(agg.side_scores_lower(SimpleNamespace(aggregate={"side_scores": "higher"})))
        self.assertFalse(agg.side_scores_lower(SimpleNamespace()))

    def test_summary_lines(self):
        res = agg.result_from_verdict(H.verdict(self.fx | {"fixture_id": "DGP-F01"}, self.field,
                                                ranks={s: i + 1 for i, s in enumerate("ABCDEFS1S2"[:6])} |
                                                {"S1": 7, "S2": 8}), self.row, self.field)
        self.assertTrue(agg.summary_line(res, []).startswith("1. alpha"))
        self.assertEqual(agg.summary_line(None, [{"run_id": "X/run-1", "valid": False, "state": "judged",
                                                  "faults": ["platform:world_lag"]}]),
                         "no result (reruns used up); run-1 void (platform:world_lag)")


if __name__ == "__main__":
    unittest.main(verbosity=1)
