#!/usr/bin/env python3
"""Tests of the open ranking package (no simulator, no docker, numpy only):
    python3 tools/openrank/tests/test_openrank.py        (or: python3 -m pytest tools/openrank/tests/)"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openrank import tablecli as cli, rating, records, schedule, series, simulate, sprt, status  # noqa: E402
from openrank.records import Match  # noqa: E402
from openrank.schedule import Config, next_match  # noqa: E402
from openrank.status import StabilityRule  # noqa: E402

NAMES = ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]


def round_robin(elo: dict, seed: int, per_pair: int = 1, board: str = "b", draw: float = 0.0) -> list:
    """A simulated round robin (seats alternate inside a pair)."""
    rng = np.random.default_rng(seed)
    out, k = [], 0
    for a, b in itertools.combinations(sorted(elo), 2):
        for r in range(per_pair):
            p = 1 / (1 + 10 ** (-(elo[a] - elo[b]) / 400))
            s = 0.5 if rng.random() < draw else float(rng.random() < p)
            out.append(Match(board, a, b, s, "A" if r % 2 == 0 else "B", k, f"m{k}"))
            k += 1
    return out


ELO7 = {n: 1000 + 120 * (3 - i) for i, n in enumerate(NAMES)}
NO_STOP = StabilityRule(min_matches=10 ** 6, max_halfwidth_elo=None, rel_width=None, max_rank_span=None, cap=10 ** 6)


class Records(unittest.TestCase):
    def test_seed_keys_dropped_at_every_depth(self):
        text = json.dumps({"matches": [{"a": "x", "b": "y", "score_a": 1, "seed": 987654321,
                                        "meta": {"hidden_seed": 123454321, "Seeds": [1], "ok": 1}}]})
        data = records.loads(text)
        self.assertNotIn("987654321", json.dumps(data))
        self.assertNotIn("123454321", json.dumps(data))
        self.assertEqual(data["matches"][0]["meta"], {"ok": 1})
        self.assertEqual(records.strip_seeds({"x": [{"world_seed": 5, "y": 2}]}), {"x": [{"y": 2}]})

    def test_load_matches_json_and_jsonl(self):
        rows = [{"board": "b", "a": "x", "b": "y", "winner": "x", "seed": 4242424242},
                {"board": "b", "a": "y", "b": "x", "score_a": 0.5, "seat_a": "B", "fixture_seed": 99}]
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = Path(d) / "t.json", Path(d) / "t.jsonl"
            p1.write_text(json.dumps(rows))
            p2.write_text("\n".join(json.dumps(r) for r in rows))
            for p in (p1, p2):
                ms = records.load_matches(p)
                self.assertEqual([m.score_a for m in ms], [1.0, 0.5])
                self.assertEqual(ms[1].seat_of("x"), "A")
                self.assertNotIn("4242424242", repr(ms))

    def test_positional_rows_drop_seed_columns(self):
        ms = records.from_rows([["F1", "x", "y", 1.0, 31337, 0]], ["id", "a", "b", "score_a", "seed", "order"])
        self.assertEqual(ms[0], Match("", "x", "y", 1.0, "A", 0.0, "F1"))
        self.assertNotIn("31337", repr(ms))

    def test_bad_records_refused(self):
        with self.assertRaises(ValueError):
            records.matches_from([{"a": "x", "b": "x", "score_a": 1}])
        with self.assertRaises(ValueError):
            records.matches_from([{"a": "x", "b": "y", "score_a": 0.3}])
        with self.assertRaises(ValueError):
            records.matches_from([{"a": "x", "b": "y", "winner": "z"}])


class Rating(unittest.TestCase):
    def test_no_matches(self):
        f = rating.fit([])
        self.assertEqual(f.entrants, [])
        f = rating.fit([], entrants=["x"])
        self.assertAlmostEqual(f.elo("x"), 1000.0)
        self.assertGreater(f.halfwidth("x"), 500)

    def test_perfect_records_are_finite_and_ordered(self):
        ms = round_robin({"a": 2000, "b": 1000, "c": 0}, seed=1, per_pair=2)
        ms = [Match("b", m.a, m.b, 1.0 if min(m.a, m.b) == m.a else 0.0, m.seat_a, m.order) for m in ms]
        f = rating.fit(ms)
        self.assertEqual(f.order(), ["a", "b", "c"])
        self.assertTrue(all(math.isfinite(f.elo(n)) for n in f.entrants))
        self.assertAlmostEqual(sum(f.elo(n) for n in f.entrants) / 3, 1000.0, places=9)

    def test_all_draws_are_level(self):
        ms = [Match("b", "x", "y", 0.5), Match("b", "y", "x", 0.5), Match("b", "x", "z", 0.5), Match("b", "z", "y", 0.5)]
        f = rating.fit(ms)
        for n in "xyz":
            self.assertAlmostEqual(f.elo(n), 1000.0, places=6)
        self.assertEqual(f.rank("x"), 1)       # level ratings share rank 1

    def test_fit_is_the_penalised_maximum(self):
        ms = round_robin(ELO7, seed=3, per_pair=2)
        f = rating.fit(ms)
        names = f.entrants
        W, N = rating._aggregate(ms, names)
        th, _ = rating._solve(W, N, rating.PRIOR)
        P = 1 / (1 + np.exp(-(th[:, None] - th[None, :])))
        grad = W - (N * P).sum(1) + rating.PRIOR - 2 * rating.PRIOR / (1 + np.exp(-th))
        self.assertLess(float(np.abs(grad).max()), 1e-9)

    def test_matches_independent_mm_solver(self):
        ms = round_robin(ELO7, seed=4, per_pair=2, draw=0.1)
        names = sorted(ELO7)
        W, N = rating._aggregate(ms, names)
        p = np.ones(len(names))
        for _ in range(20000):          # Hunter's MM with the prior as a game against a fixed s = 1
            den = (N / (p[:, None] + p[None, :])).sum(1) + 2 * rating.PRIOR / (p + 1)
            p = (W + rating.PRIOR) / den
        th = np.log(p) - np.log(p).mean()
        f = rating.fit(ms)
        for i, n in enumerate(names):
            self.assertAlmostEqual(f.elo(n), 1000 + rating.K * th[i], places=6)

    def test_deterministic_and_input_order_free(self):
        ms = round_robin(ELO7, seed=5, per_pair=2)
        f1, f2 = rating.fit(ms), rating.fit(list(reversed(ms)))
        for n in f1.entrants:
            self.assertAlmostEqual(f1.elo(n), f2.elo(n), places=9)
        b1 = rating.bootstrap(ms, seed=11, reps=60).boot
        b2 = rating.bootstrap(ms, seed=11, reps=60).boot
        b3 = rating.bootstrap(ms, seed=12, reps=60).boot
        self.assertEqual(b1, b2)
        self.assertNotEqual(b1, b3)

    def test_p_above_and_rank_range(self):
        ms = round_robin({"a": 1800, "b": 1000, "c": 200}, seed=6, per_pair=20)
        f = rating.fit(ms)
        self.assertGreater(f.p_above("a", "c"), 0.999)
        self.assertEqual(f.rank_range("a"), (1, 1))

    def test_solo_board(self):
        solos = records.solos_from([{"entrant": "x", "score": 4.5}, {"entrant": "y", "score": 6.0},
                                    {"entrant": "z", "score": 4.5}, {"entrant": "y", "score": 9.0, "round": 2}])
        t = rating.solo_table(solos)
        self.assertEqual([(r["entrant"], r["rank"]) for r in t], [("y", 1), ("x", 2), ("z", 2)])
        self.assertTrue(all(r["status"] == "established" for r in t))
        with self.assertRaises(ValueError):
            rating.solo_table(records.solos_from([{"entrant": "x", "score": 1}, {"entrant": "x", "score": 2}]))
        self.assertEqual(rating.solo_table([]), [])


class Status(unittest.TestCase):
    def test_clauses(self):
        ms = round_robin(ELO7, seed=7)
        f = rating.fit(ms)
        r = StabilityRule(min_matches=3, rel_width=None, max_rank_span=None, cap=6)
        self.assertEqual(status.status(f, "e1", r)["why"], "cap")
        r = StabilityRule(min_matches=3, rel_width=None, max_rank_span=None, cap=12)
        self.assertEqual(status.status(f, "e1", r)["status"], "provisional")
        self.assertEqual(status.status(f, "e1", r, exhausted=True)["why"], "exhausted")
        self.assertEqual(status.status(f, "e1", r, founders=frozenset({"e1"}))["why"], "founder")
        self.assertEqual(status.status(f, "e1", StabilityRule(rel_width=3.0, max_rank_span=None))["why"], "relative")
        self.assertEqual(status.status(f, "e1", StabilityRule(min_matches=7))["status"], "provisional")
        self.assertEqual(status.status(rating.fit([], entrants=["x"]), "x", r)["why"], "no matches")


def _board_without(entrant, ms):
    return [m for m in ms if not m.involves(entrant)]


class Schedule(unittest.TestCase):
    def setUp(self):
        self.base = _board_without("e4", round_robin(ELO7, seed=8, per_pair=2))
        self.pool = sorted(set(NAMES) - {"e4"})

    def test_first_block_is_the_middle_of_the_board(self):
        d = next_match(self.base, "e4", self.pool, Config())
        f = rating.fit(self.base)
        lad = f.order()
        self.assertEqual(d.opponent, lad[(len(lad) - 1) // 2])
        self.assertEqual((d.step, d.seat), ("median", "A"))

    def test_pair_completed_with_seats_swapped_then_up_or_down(self):
        cfg = Config(block=2)
        d1 = next_match(self.base, "e4", self.pool, cfg)
        m1 = Match("b", "e4", d1.opponent, 1.0, "A", 100)
        d2 = next_match(self.base + [m1], "e4", self.pool, cfg)
        self.assertEqual((d2.opponent, d2.seat, d2.step), (d1.opponent, "B", "pair"))
        m2 = Match("b", d1.opponent, "e4", 0.0, "A", 101)          # e4 wins again from seat B
        d3 = next_match(self.base + [m1, m2], "e4", self.pool, cfg)
        f = rating.fit(self.base + [m1, m2])
        self.assertEqual(d3.step, "updown")
        self.assertGreater(f.elo(d3.opponent), f.elo(d1.opponent))
        lost = [Match("b", "e4", d1.opponent, 0.0, "A", 100), Match("b", d1.opponent, "e4", 1.0, "A", 101)]
        d4 = next_match(self.base + lost, "e4", self.pool, cfg)
        f = rating.fit(self.base + lost)
        self.assertLess(f.elo(d4.opponent), f.elo(d1.opponent))

    def test_retired_never_chosen_and_pair_limit_kept(self):
        cfg = Config(block=1, max_per_pair=1, rule=NO_STOP)
        ms = list(self.base)
        pool = [p for p in self.pool if p != "e3"]           # e3 retired: matches stay, never an opponent
        seen = []
        for k in range(10):
            d = next_match(ms, "e4", pool, cfg)
            if d.stop:
                break
            self.assertNotIn(d.opponent, seen)
            seen.append(d.opponent)
            ms.append(Match("b", "e4", d.opponent, 1.0, d.seat, 200 + k))
        self.assertNotIn("e3", seen)
        self.assertEqual(sorted(seen), sorted(pool))
        self.assertTrue(d.stop and d.reason.startswith("exhausted"))

    def test_cap_and_no_pool(self):
        cfg = Config(block=1, max_per_pair=3, rule=StabilityRule(min_matches=100, rel_width=None,
                                                                 max_rank_span=None, cap=4))
        ms = list(self.base)
        n = 0
        while True:
            d = next_match(ms, "e4", self.pool, cfg)
            if d.stop:
                break
            ms.append(Match("b", "e4", d.opponent, 0.5, d.seat, 300 + n))
            n += 1
        self.assertEqual((n, d.reason[:3]), (4, "cap"))
        self.assertTrue(next_match([], "new", [], Config()).stop)

    def test_entrant_without_matches_on_an_empty_board(self):
        d = next_match([], "new", ["x", "y", "z"], Config())
        self.assertEqual((d.opponent, d.step), ("y", "median"))       # all at the prior: name order, middle

    def test_seat_balance_across_blocks(self):
        own = [Match("b", "e4", "e1", 1.0, "A", 1), Match("b", "e4", "e2", 1.0, "A", 2)]
        cfg = Config(block=1, max_per_pair=1)
        d = next_match(self.base + own, "e4", self.pool, cfg)
        self.assertEqual(d.seat, "B")

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            Config(procedure="elo")
        with self.assertRaises(ValueError):
            Config(block=0)


class Sequential(unittest.TestCase):
    def test_bounds_and_llr_sign(self):
        lo, hi = sprt.bounds(0.1, 0.1)
        self.assertAlmostEqual(hi, math.log(9))
        self.assertAlmostEqual(lo, -math.log(9))
        theta = {"x": 0.0, "new": 0.0}
        win = [Match("b", "new", "x", 1.0)]
        self.assertGreater(sprt.llr(win, "new", "x", theta, 200), 0)
        self.assertLess(sprt.llr([Match("b", "new", "x", 0.0)], "new", "x", theta, 200), 0)

    def test_strong_entrant_is_placed_on_top(self):
        base = _board_without("e1", round_robin(ELO7, seed=9, per_pair=2))
        pool = sorted(set(NAMES) - {"e1"})
        orc = simulate.BTOracle({**ELO7, "e1": 2600}, "e1", "b", seed=1)
        res = simulate.replay_as_new(base, "e1", Config(procedure="sprt", block=1, max_per_pair=2), oracle=orc,
                                     pool=pool)
        self.assertTrue(res["stop"].startswith("placed"))
        self.assertEqual(res["fit"].rank("e1"), 1)
        self.assertEqual(res["status"]["status"], "established")
        self.assertLess(res["used"], 2 * len(pool))


class Simulator(unittest.TestCase):
    def test_replay_is_deterministic(self):
        ms = round_robin(ELO7, seed=10, per_pair=2)
        for proc in schedule.PROCEDURES:
            r1 = simulate.replay_as_new(ms, "e3", Config(procedure=proc))
            r2 = simulate.replay_as_new(list(ms), "e3", Config(procedure=proc))
            self.assertEqual(r1["trace"], r2["trace"])
            self.assertEqual(r1["fit"].ratings(), r2["fit"].ratings())
        o1 = simulate.replay_as_new(ms, "e3", Config(), oracle=simulate.BTOracle(ELO7, "e3", "b", seed=3))
        o2 = simulate.replay_as_new(ms, "e3", Config(), oracle=simulate.BTOracle(ELO7, "e3", "b", seed=3))
        self.assertEqual(o1["trace"], o2["trace"])

    def test_all_matches_revealed_equals_the_full_fit(self):
        """Property: with no stopping rule, the replay reveals every match and its fit is the full fit."""
        for seed, per_pair, block in itertools.product(range(6), (1, 2), (1, 2)):
            ms = round_robin(ELO7, seed=100 + seed, per_pair=per_pair, draw=0.15)
            full = rating.fit(ms)
            for e in NAMES:
                cfg = Config(procedure="nearest", block=block, max_per_pair=per_pair, rule=NO_STOP)
                res = simulate.replay_as_new(ms, e, cfg)
                self.assertEqual(res["used"], 6 * per_pair)
                self.assertTrue(res["stop"].startswith("exhausted"))
                for n in NAMES:
                    self.assertAlmostEqual(res["fit"].elo(n), full.elo(n), places=7)
                self.assertEqual(res["status"]["why"], "exhausted")

    def test_unavailable_opponent_leaves_the_pool(self):
        ms = round_robin(ELO7, seed=11)
        ms = [m for m in ms if {m.a, m.b} != {"e2", "e5"}]      # e5 never met e2
        res = simulate.replay_as_new(ms, "e5", Config(procedure="nearest", block=1, max_per_pair=1, rule=NO_STOP))
        self.assertEqual(res["used"], 5)
        self.assertEqual(res["unavailable"], ["e2"])


class Series(unittest.TestCase):
    def test_share_and_result(self):
        self.assertEqual(series.score_share(0, 0), 0.5)
        self.assertAlmostEqual(series.score_share(1, 2), 1 / 3)
        self.assertEqual(series.result_of(1, 1, "own"), 1.0)
        self.assertEqual(series.result_of(1, 1), 0.5)
        self.assertEqual(series.result_of(0, 3), 0.0)

    def test_stop_rule(self):
        rule = series.StopRule(k_min=6, k_max=10, agree=4)
        L, W = 0.0, 1.0
        self.assertEqual(series.stop_point([L] * 8, rule), 6)                       # a flat series stops at k_min
        self.assertEqual(series.stop_point([L, L, W, W, W, W, W, W], rule), 6)
        self.assertEqual(series.stop_point([L, W, L, W, W, W, W, W], rule), 7)
        self.assertEqual(series.stop_point([W, L] * 6, rule), 10)                    # never agrees: k_max
        self.assertEqual(series.stop_point([W, L, W], rule), 3)                      # shorter record: its length
        self.assertEqual(series.should_stop([W] * 5, rule), (False, ""))

    def test_settled_and_metrics(self):
        self.assertEqual(series.settled_at([0.0, 0.0, 1.0, 1.0]), 3)
        self.assertEqual(series.settled_at([1.0]), 1)
        m = series.metrics([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual((m["first"], m["adapted"], m["gain"], m["settled_at"]), (0.0, 1.0, 1.0, 3))
        self.assertAlmostEqual(m["elo"], -series.metrics([1.0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0])["elo"])
        lo, hi = m["elo_interval"]
        self.assertLess(lo, m["elo"])
        self.assertGreater(hi, m["elo"])
        with self.assertRaises(ValueError):
            series.metrics([0.5], [])

    def test_table_is_deterministic_and_ranked(self):
        data = {"b": ([0.2] * 6, [0.0] * 6), "a": ([0.2] * 6, [0.0] * 6), "c": ([0.0, 0.0, 1, 1, 1, 1], [0.0, 0, 1, 1, 1, 1])}
        t1 = series.table(data)
        t2 = series.table(dict(reversed(list(data.items()))))
        self.assertEqual([r["entrant"] for r in t1], ["c", "a", "b"])
        self.assertEqual(t1, t2)
        self.assertEqual([r["rank"] for r in t1], [1, 2, 2])
        cut = series.table({"x": ([0.0, 1, 1, 1, 1, 1, 0, 0], [0.0, 1, 1, 1, 1, 1, 0, 0])}, rule=series.StopRule())
        self.assertEqual(cut[0]["n"], 6)


class Cli(unittest.TestCase):
    def test_commands(self):
        ms = round_robin(ELO7, seed=12, per_pair=2)
        rows = [{"board": "b", "a": m.a, "b": m.b, "score_a": m.score_a, "seat_a": m.seat_a, "seed": 777777777}
                for m in ms]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.json"
            p.write_text(json.dumps(rows))
            for argv in (["fit", str(p), "--board", "b"], ["fit", str(p), "--board", "b", "--bootstrap", "1",
                                                            "--reps", "20"],
                         ["next", str(p), "--board", "b", "--entrant", "e1"],
                         ["replay", str(p), "--board", "b", "--entrant", "e1", "--procedure", "sprt"]):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(cli.main(argv), 0)
                out = buf.getvalue()
                self.assertNotIn("777777777", out)
                json.loads(out)


if __name__ == "__main__":
    unittest.main()
