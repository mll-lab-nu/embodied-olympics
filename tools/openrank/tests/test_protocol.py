"""Tests of the Open Ranking Protocol v1.5 (protocol, ladder, seeding, history, episodic, continual, audit, cli, sim).
Run: python3 tools/openrank/tests/test_protocol.py (or pytest on this file)."""
import contextlib
import copy
import hashlib
import io
import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openrank import audit, cli, continual, episodic, history, pool, protocol, rating, seeding, sim  # noqa: E402

REFS = {"L1": 400.0, "L2": 900.0, "L3": 1100.0, "PP": 1000.0}
K = protocol.ContinualParams().series_len


def _p(d):
    return 1 / (1 + 10 ** (-d / 400))


def make_pool(seed=1, n_models=6, per_model=2, units=24):
    """A ladder: rungs m<i>@p<j> at 500 + 170 i + 25 j (official seat A for p0, B for p1); every rung plays every
    reference and its adjacent rung on `units` calibration seeds, one game each, seats alternating."""
    rng = np.random.default_rng(seed)
    progs = {f"m{i}@p{j}": 500 + 170 * i + 25 * j for i in range(n_models) for j in range(per_model)}
    seat = {p: "AB"[int(p[-1]) % 2] for p in progs}
    true = dict(REFS)
    true.update(progs)
    games = []
    order = sorted(progs, key=lambda p: progs[p])
    for p in progs:
        for r in REFS:
            for u in range(units):
                games.append(pool.Game(p, r, float(rng.random() < _p(true[p] - true[r])), "AB"[u % 2], f"u{u}"))
    for p, q in zip(order, order[1:]):
        for u in range(units):
            games.append(pool.Game(p, q, float(rng.random() < _p(true[p] - true[q])), "AB"[u % 2], f"u{u}"))
    P = [pool.Program(p, p.split("@")[0], "run", "final:1", "b", seat=seat[p]) for p in progs]
    return pool.build_v1("b", P, games), games, P


POOL, GAMES, PROGS = make_pool()


def episodic_history(newcomer="new", seed=2, founders=6, extra_entrants=()):
    rng = np.random.default_rng(seed)
    elo = {f"m{i}": 800 + 80 * i for i in range(founders)}
    recs = []
    for a, b in itertools.combinations(sorted(elo), 2):
        recs.append({"type": "official", "a": a, "b": b, "score_a": float(rng.random() < _p(elo[a] - elo[b])),
                     "seat_a": "A"})
    ents = [{"id": k, "founder": True} for k in sorted(elo)] + [{"id": newcomer, "joined": 1}]
    ents += [{"id": x, "joined": 2} for x in extra_entrants]
    d = {"board": "episodic", "sport": "b", "pool": POOL.as_dict(), "entrants": ents, "records": recs}
    return history.from_dict(json.loads(json.dumps(d))), elo


def drive_episodic(h, elo, new_elo=1150, new_lvl=1000, seed=5):
    elo = dict(elo)
    elo["new"] = new_elo
    lvl = {k: 500 + 170 * int(k[1:]) + 12 for k in elo if k != "new"}
    lvl["new"] = new_lvl
    return sim.drive(h, sim.EpisodicWorld(elo, lvl, POOL, seed=seed))


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "history_episodic.json"


def sample_history() -> str:
    """The synthetic sample history shipped in tools/openrank/examples/ (docs/ENTERING.md's commands take it): the
    founders' round robin of episodic_history and a newcomer driven to confirmation by drive_episodic. Rewrite it
    with EO_WRITE_SAMPLES=1 python3 tools/openrank/tests/test_protocol.py."""
    h, elo = episodic_history()
    drive_episodic(h, elo)
    d = {"_about": "SYNTHETIC sample history, not a real board: six made-up founders m0-m5 and a newcomer 'new' on a "
                   "made-up sport 'b', written by tools/openrank/tests/test_protocol.py (sample_history). It is here so "
                   "the commands of docs/ENTERING.md can be tried; a real board's history is published by the operator.",
         "protocol": protocol.PROTOCOL, **{k: v for k, v in h.raw.items() if k != "records"},
         "records": h.records}
    return json.dumps(d, indent=1, sort_keys=True) + "\n"


# --------------------------------------------------------------------------------------------- protocol
class Protocol(unittest.TestCase):
    def test_key_is_sha256_of_published_string(self):
        k = protocol.key("b", "x", 3)
        self.assertEqual(k, hashlib.sha256("openrank-protocol/1.5|b|x|3".encode()).hexdigest())
        self.assertNotEqual(k, protocol.key("b", "x", 4))

    def test_seed_order_is_a_committed_permutation(self):
        o = protocol.seed_order("r", "duel", 50)
        self.assertEqual(sorted(o), list(range(50)))
        self.assertEqual(o, protocol.seed_order("r", "duel", 50))
        self.assertNotEqual(o, protocol.seed_order("r2", "duel", 50))
        self.assertEqual(protocol.seed_ref("r", "duel", 50, 0), f"hidden-pool/duel/{o[0]}")
        with self.assertRaises(ValueError):
            protocol.seed_ref("r", "duel", 50, 50)
        self.assertEqual(protocol.commitment("r"), hashlib.sha256(b"r").hexdigest())

    def test_params_have_no_seed_named_keys(self):
        # every published file is parsed with seed keys dropped: a parameter named *seed* would vanish
        self.assertNotIn("seed", json.dumps(protocol.DEFAULT.as_dict()).lower().replace("seeding", ""))


# --------------------------------------------------------------------------------------------- rating
class Rating(unittest.TestCase):
    def test_weighted_fit_equals_match_fit(self):
        from openrank import records
        ms = records.matches_from([{"a": "x", "b": "y", "score_a": 1}, {"a": "y", "b": "z", "score_a": 0.5},
                                   {"a": "x", "b": "z", "score_a": 0}])
        f, g = rating.fit(ms), rating.fit_comparisons([(m.a, m.b, m.score_a, 1.0) for m in ms])
        for n in f.entrants:
            self.assertAlmostEqual(f.elo(n), g.elo(n), places=6)

    def test_weight_scales_information(self):
        a = rating.fit_comparisons([("x", "y", 0.75, 1.0)])
        b = rating.fit_comparisons([("x", "y", 0.75, 8.0)])
        self.assertLess(b.halfwidth("x"), a.halfwidth("x"))
        self.assertGreater(b.elo("x"), a.elo("x"))
        with self.assertRaises(ValueError):
            rating.fit_comparisons([("x", "y", 1.2, 1.0)])

    def test_rate_vs_fixed(self):
        e0, _ = rating.rate_vs_fixed([(1000, 0.5, 4)], 1000)
        self.assertAlmostEqual(e0, 1000, places=6)
        hi, _ = rating.rate_vs_fixed([(1000, 1, 4)], 1000)
        lo, _ = rating.rate_vs_fixed([(1000, 0, 4)], 1000)
        self.assertGreater(hi, 1000)
        self.assertLess(lo, 1000)
        self.assertAlmostEqual(hi - 1000, 1000 - lo, places=6)


# --------------------------------------------------------------------------------------------- pool
class Ladder(unittest.TestCase):
    def test_score_share(self):
        self.assertEqual(pool.score_share(3, 1), 0.75)
        self.assertEqual(pool.score_share(0, 0), 0.5)
        self.assertEqual(pool.score_share(10, 0), 1.0)
        with self.assertRaises(ValueError):
            pool.score_share(-1, 2)

    def test_references_are_ordinary_rungs(self):
        self.assertEqual(len(POOL.rungs), 16)                                  # 12 model rungs + 4 references
        self.assertTrue(all(r in POOL.order() for r in REFS))
        self.assertLess(POOL.ratings["L1"][0], POOL.ratings["L3"][0])
        self.assertLess(POOL.ratings["m0@p0"][0], POOL.ratings["m5@p1"][0])
        self.assertIsNone(POOL.model_of("PP"))
        self.assertNotIn("", POOL.models())
        self.assertAlmostEqual(POOL.model_level("m2"),
                               (POOL.ratings["m2@p0"][0] + POOL.ratings["m2@p1"][0]) / 2)
        self.assertFalse(hasattr(protocol.LadderParams(), "pin"))            # no pinned rung
        self.assertIn("PP", POOL.rungs_for("m0"))                              # references are scheduled like rungs

    def test_tiers(self):
        r = {"a": (1000, 10), "b": (990, 10), "c": (900, 10), "d": (880, 30)}
        self.assertEqual(pool.tiers(r, list(r)), [["a", "b"], ["c", "d"]])

    def test_revision_binding(self):
        d = {"board": "episodic", "sport": "b", "revision": "r2",
             "pool": pool.Ladder.from_dict(POOL.as_dict()).as_dict(), "entrants": [{"id": "x"}], "records": []}
        d["pool"]["revision"] = "r1"
        body = {k: v for k, v in d["pool"].items() if k != "sha256"}
        d["pool"]["sha256"] = protocol.digest(body)
        with self.assertRaises(ValueError):
            history.from_dict(json.loads(json.dumps(d)))
        d["revision"] = "r1"
        history.from_dict(json.loads(json.dumps(d)))

    def test_slope_check_relative_to_the_founding(self):
        pl = {"a": 0.0, "b": 100.0, "c": 200.0, "d": 300.0}
        be = {k: 1000 + 1.6 * v for k, v in pl.items()}
        self.assertEqual(seeding.fit_mapping(pl, be, slope_ref=1.5)["warn"], "")        # 1.6 within 1.5 +/- 40 %
        self.assertIn("slope", seeding.fit_mapping(pl, be, slope_ref=1.0)["warn"])       # 1.6 > 1.0 x 1.4
        self.assertIn("slope", seeding.fit_mapping(pl, be)["warn"])                      # fallback range 0.4-0.95
        lad = pool.build_v1("b", PROGS, GAMES, board_elo={f"m{i}": 800.0 + 80 * i for i in range(6)})
        self.assertIsNotNone(lad.founding_slope)
        self.assertEqual(pool.Ladder.from_dict(lad.as_dict()).founding_slope, round(lad.founding_slope, 12) and
                         lad.founding_slope)

    def test_v12_pool_refused(self):
        old = {"board": "b", "version": "1", "programs": [], "references": [], "ratings": {}, "anchors": []}
        with self.assertRaises(ValueError):
            pool.Ladder.from_dict(old)

    def test_add_rungs_refits_the_whole_ladder(self):
        rng = np.random.default_rng(9)
        new = pool.Program("x@final", "x", "run9", "final:1", "b")
        g = list(GAMES) + [pool.Game("x@final", o, float(rng.random() < 0.6), s, f"u{u}")
                           for o in POOL.order()[-4:] for u in range(3) for s in "AB"]
        v2 = pool.add_rungs(POOL, [new], g)
        self.assertEqual((v2.version, v2.parent), ("1.1", "1"))
        self.assertIn("x@final", v2.ratings)
        self.assertTrue(any(abs(v2.ratings[k][0] - v[0]) > 1e-6 for k, v in POOL.ratings.items()))   # all refitted
        self.assertEqual(v2.model_level("x"), v2.ratings["x@final"][0])
        self.assertEqual(pool.retire_low(v2, ["m3", "m4", "m5", "x"]), [])       # default: no retirement (O4)
        lp = protocol.LadderParams(keep_below=2)
        v3 = pool.add_rungs(v2, [], g, lp, active_models=["m3", "m4", "m5", "x"])
        low = pool.retire_low(v3, ["m3", "m4", "m5", "x"], lp)
        self.assertEqual(sorted(v3.retired), sorted(low))
        order = v3.order()
        first = min(i for i, r in enumerate(order) if v3.model_of(r) in ("m3", "m4", "m5", "x"))
        self.assertEqual(len(low), max(0, first - 2))                          # 2 kept below the lowest
        self.assertTrue(all(r not in v3.rungs_for("y") for r in low))         # retired from scheduling ...
        self.assertTrue(all(r in v3.ratings for r in low))                     # ... kept on record

    def test_version_digest_detects_tampering(self):
        d = POOL.as_dict()
        pool.Ladder.from_dict(json.loads(json.dumps(d)))
        bad = copy.deepcopy(d)
        bad["ratings"]["PP"][0] += 1
        with self.assertRaises(ValueError):
            pool.Ladder.from_dict(bad)

    def test_no_removed_rules(self):
        lp = protocol.LadderParams()
        for k in ("anchors", "floor_games", "floor_points", "near_dup_elo", "entry_sd_max", "major_after",
                  "calib_units", "min_games"):
            self.assertFalse(hasattr(lp, k), k)
        for f in ("select_anchors", "entry_floor", "entry_check", "near_duplicates", "candidates", "version_change"):
            self.assertFalse(hasattr(pool, f), f)


class RungSelection(unittest.TestCase):
    def finals(self, n=6, model="m"):
        return [pool.Program(f"{model}@f{i}", model, f"g{i}", "final:1", "b", seat="AB"[i % 2]) for i in range(n)]

    def test_two_nearest_the_median_broken_dropped(self):
        f = self.finals()
        sc = {"m@f0": 0.10, "m@f1": 0.40, "m@f2": 0.45, "m@f3": 0.55, "m@f4": 0.90, "m@f5": 0.50}
        sel = pool.select_rungs("m", f, sc, {"m@f5": "crashes"})
        self.assertEqual(sel["median"], 0.45)                      # median of the 5 qualified
        self.assertEqual(sel["rungs"], ["m@f2", "m@f1", "m@f4"])   # |0| then |0.05|, then its strongest (0.90)
        self.assertEqual(sel["best"], ["m@f4"])                     # the broken f5 is never its strongest rung
        row = {r["id"]: r for r in sel["rows"]}
        self.assertEqual(row["m@f5"]["why"], "broken: crashes")
        self.assertFalse(sel["needs_games"])

    def test_selection_plays_no_game_when_results_exist(self):
        f = self.finals(4)
        sel = pool.select_rungs("m", f, {p.id: 0.1 * i for i, p in enumerate(f)})
        self.assertEqual(len(sel["rungs"]), 3)
        self.assertEqual(sel["best"], ["m@f3"])
        self.assertEqual(sel["needs_games"], [])

    def test_no_results_needs_reference_games(self):
        f = self.finals(3)
        sel = pool.select_rungs("m", f, {})
        self.assertEqual(sel["rungs"], [])
        self.assertEqual(sel["needs_games"], [p.id for p in f])

    def test_too_few_qualified_fill_from_broken(self):
        f = self.finals(3)
        sc = {"m@f0": 0.0, "m@f1": 0.02, "m@f2": 0.3}
        sel = pool.select_rungs("m", f, sc, {"m@f0": "never acts", "m@f1": "never acts"},
                                protocol.LadderParams(fill_broken=True))
        self.assertEqual(sel["rungs"][0], "m@f2")
        self.assertEqual(len(sel["rungs"]), 2)
        self.assertIn("fills up", {r["id"]: r for r in sel["rows"]}[sel["rungs"][1]]["why"])
        sel = pool.select_rungs("m", f, sc, {"m@f0": "x", "m@f1": "x"}, protocol.LadderParams(fill_broken=False))
        self.assertEqual(sel["rungs"], ["m@f2"])

    def test_tie_broken_by_key(self):
        f = self.finals(3)
        sc = {"m@f0": 0.4, "m@f1": 0.5, "m@f2": 0.6}           # f0 and f2 equally far from 0.5
        sel = pool.select_rungs("m", f, sc, board="b")
        k = sorted(["m@f0", "m@f2"], key=lambda p: protocol.key("b", "rung", "m", p))[0]
        self.assertEqual(sel["rungs"][:2], ["m@f1", k])
        self.assertEqual(sel["best"], ["m@f2" if k == "m@f0" else "m@f0"])     # the strongest one left

    def test_broken_reason(self):
        self.assertEqual(pool.broken_reason({"never_acts": True}), "never acts")
        self.assertEqual(pool.broken_reason({"side_confused": True}), "side-confused in its official seat")
        self.assertEqual(pool.broken_reason({"side_locked": True}), "")


class Founding(unittest.TestCase):
    def rungs(self, n=14, locked=()):
        rs = [pool.Program(f"r{i}", f"m{i // 2}", "g", "final:1", "b", seat="AB"[i % 2], side_locked=f"r{i}" in locked)
              for i in range(n)]
        return rs + [pool.reference_rung(r, "b") for r in REFS]

    def levels(self, rs):
        lv = {p.id: 100.0 + i for i, p in enumerate(rs) if not p.is_reference}
        lv.update({"L1": 0.0, "L2": 1.0, "L3": 2.0, "PP": 3.0})
        return lv

    def test_round_robin_size(self):
        rs = self.rungs()                                                      # 7 models x 2 rungs + 4 references
        plan = pool.founding_plan(rs, self.levels(rs))
        self.assertEqual(len(plan["order"]), 18)
        self.assertEqual((plan["same_model"], plan["reference_pairs"]), (7, 6))
        self.assertEqual(len(plan["pairs"]), 18 * 17 // 2 - 7)                 # 146 pairs (references meet too)
        self.assertEqual(plan["games"], 292)
        self.assertFalse(any(a[0] == "r" and b[0] == "r" and int(a[1:]) // 2 == int(b[1:]) // 2
                             for a, b in plan["pairs"]))                      # never two rungs of one model
        self.assertEqual(sum(1 for a, b in plan["pairs"] if a in REFS and b in REFS), 6)   # the scripts meet too
        l1 = [j for j in plan["jobs"] if "L1" in (j["a"], j["b"])]
        self.assertEqual(len(l1), 2 * (14 + 3))                                # L1 meets every rung
        self.assertTrue(all(j["mirror"] == [] for j in plan["jobs"]))
        self.assertTrue(all(j["regulation_only"] == ("PP" in (j["a"], j["b"])) for j in plan["jobs"]))
        self.assertEqual(pool.founding_plan(rs)["games"], 292)                 # the order does not change the plan

    def test_side_locked_without_mirror(self):
        rs = self.rungs(locked=("r0", "r2"))                                   # both official seat A
        plan = pool.founding_plan(rs, self.levels(rs))
        self.assertNotIn(("r0", "r2"), plan["pairs"])
        self.assertIn(("r0", "r2"), plan["cannot_meet"])
        self.assertTrue(all(j["seat_a"] == "A" for j in plan["jobs"] if j["a"] == "r0"))
        self.assertTrue(all(j["seat_a"] == "B" for j in plan["jobs"] if j["b"] == "r0"))
        self.assertIsNone(pool.pair_seats(rs[0], rs[2], 2, False))
        self.assertEqual(pool.pair_seats(rs[0], rs[2], 2, True), ["A", "B"])

    def test_mirror_flag_lists_programs_to_mirror(self):
        rs = self.rungs(4, locked=("r0",))
        lp = protocol.LadderParams(mirror_colours=True)
        plan = pool.founding_plan(rs, self.levels(rs), lp)
        j = next(j for j in plan["jobs"] if {j["a"], j["b"]} == {"r0", "r3"} and
                 (j["seat_a"] == "B") == (j["a"] == "r0"))                       # r0 in B, r3 in A
        self.assertEqual(sorted(j["mirror"]), ["r0", "r3"])                     # both outside their official seat
        j = next(j for j in plan["jobs"] if {j["a"], j["b"]} == {"r0", "r3"} and j["mirror"] != ["r0", "r3"])
        self.assertEqual(j["mirror"], [])
        j = next(j for j in plan["jobs"] if {j["a"], j["b"]} & set(REFS) and "r0" in (j["a"], j["b"]))
        self.assertTrue(all(x == "r0" for x in j["mirror"]))                      # a reference is never mirrored

    def test_initial_levels_from_existing_results(self):
        g = [pool.Game("a", "L1", 0.9), pool.Game("a", "PP", 0.2), pool.Game("b", "L1", 0.4), pool.Game("b", "PP", 0.0)]
        lv = pool.initial_levels(g)
        self.assertGreater(lv["a"], lv["b"])
        self.assertGreater(lv["PP"], lv["L1"])


# --------------------------------------------------------------------------------------------- seeding
class Seeding(unittest.TestCase):
    def lad(self):
        return POOL.rungs_for("e")

    def test_first_is_middle_or_external_index(self):
        lad = self.lad()
        self.assertEqual(seeding.next_seeding(POOL, "e", [], 2)["opponent"], lad[(len(lad) - 1) // 2])
        self.assertIsNone(seeding.next_seeding(POOL, "e", [(lad[0], 1.0), (lad[1], 1.0)], 2))
        board = {f"m{i}": 800.0 + 80 * i for i in range(6)}
        index = {f"m{i}": 30.0 + 5 * i for i in range(6)}
        r, why = seeding.external_start(POOL, "e", dict(index, e=41.0), board)      # between m2 (40) and m3 (45)
        self.assertEqual(POOL.model_of(r), "m2")                                    # 40 within 2 points: start there
        self.assertEqual(r, max((x for x in POOL.order() if POOL.model_of(x) == "m2"), key=lambda x: POOL.ratings[x][0]))
        r, _ = seeding.external_start(POOL, "e", dict(index, e=43.5), board)
        self.assertEqual(POOL.model_of(r), "m3")                                    # 45 within 2: the higher one
        r, _ = seeding.external_start(POOL, "e", dict(index, e=99.0), board)
        self.assertEqual(POOL.model_of(r), "m5")
        r, why = seeding.external_start(POOL, "e", index, board, predecessor="m1")  # no index value
        self.assertEqual(POOL.model_of(r), "m1")
        self.assertEqual(seeding.external_start(POOL, "e", index, board), (None, ""))
        d = seeding.next_seeding(POOL, "e", [], 2, start=r, start_why=why)
        self.assertEqual(d["opponent"], r)

    def test_bisection(self):
        lad = self.lad()
        m = lad[(len(lad) - 1) // 2]
        up = seeding.next_seeding(POOL, "e", [(m, 1.0)], 3)["opponent"]
        dn = seeding.next_seeding(POOL, "e", [(m, 0.0)], 3)["opponent"]
        dr = seeding.next_seeding(POOL, "e", [(m, 0.5)], 3)["opponent"]
        self.assertGreater(POOL.ratings[up][0], POOL.ratings[m][0])
        self.assertLess(POOL.ratings[dn][0], POOL.ratings[m][0])
        self.assertEqual(dr, lad[lad.index(m) + 1])
        top = seeding.next_seeding(POOL, "e", [(lad[-1], 1.0)], 3)        # nothing above: nearest not yet met
        self.assertEqual(top["opponent"], lad[-2])

    def test_seed_level_monotone(self):
        a = POOL.order()
        lo = seeding.seed_level(POOL, [(x, 0.0, 1.0) for x in a])[0]
        mid = seeding.seed_level(POOL, [(x, 0.5, 1.0) for x in a])[0]
        hi = seeding.seed_level(POOL, [(x, 1.0, 1.0) for x in a])[0]
        self.assertLess(lo, mid)
        self.assertLess(mid, hi)

    def test_mapping_line_shift_median(self):
        pl = {"a": 0.0, "b": 100.0, "c": 200.0, "d": 300.0}
        be = {"a": 500.0, "b": 590.0, "c": 660.0, "d": 750.0}
        m = seeding.fit_mapping(pl, be)                                      # >= 4 shared models: a line
        self.assertEqual(m["mode"], "line")
        self.assertAlmostEqual(m["b"], 0.82, places=6)
        self.assertAlmostEqual(seeding.map_to_board(150.0, m), m["a"] + m["b"] * 150.0)
        res = []                                                             # map_sd = leave-one-model-out RMS
        for k in pl:
            o = seeding.fit_mapping({x: v for x, v in pl.items() if x != k}, {x: v for x, v in be.items() if x != k},
                                    min_models=3)
            res.append(be[k] - seeding.map_to_board(pl[k], o))
        self.assertAlmostEqual(m["map_sd"], (sum(r * r for r in res) / 4) ** 0.5, places=6)
        self.assertEqual(m["warn"], "")
        s = seeding.fit_mapping({"a": 0.0, "b": 100.0}, {"a": 500.0, "b": 640.0})   # fewer: b = 1, shift only
        self.assertEqual((s["mode"], s["b"], s["map_sd"]), ("shift", 1.0, 150.0))
        self.assertAlmostEqual(s["a"], 520.0)
        n = seeding.fit_mapping({}, {"x": 900.0, "y": 1100.0, "z": 1000.0})          # none shared: board median
        self.assertEqual((n["mode"], seeding.map_to_board(5.0, n), n["map_sd"]), ("median", 1000.0, 300.0))
        self.assertIsNone(seeding.map_to_board(1.0, seeding.fit_mapping({}, {})))
        w = seeding.fit_mapping(pl, {k: 2 * v for k, v in pl.items()})           # slope 2: flagged
        self.assertIn("slope", w["warn"])

    def test_acceptance(self):
        board = {"a": 1500.0, "b": 1300.0, "c": 1100.0, "d": 900.0, "e": 700.0}
        lv = {k: (v - 1000.0) / 0.8 for k, v in board.items()}
        acc = seeding.acceptance(board, lv, lv)
        self.assertTrue(acc["passes"])
        self.assertEqual((acc["within_one"], acc["neighbour_first"]), (5, 5))
        self.assertTrue(all(r["first"] in seeding.neighbours(board, r["model"]) for r in acc["rows"]))
        bad = dict(lv, a=-2000.0, b=-2000.0)                                 # two models placed at the bottom
        acc = seeding.acceptance(board, bad, lv)
        self.assertEqual(acc["within_one"], 3)
        self.assertFalse(acc["passes"])                                      # 60 % < 80 %
        cases = [{"model": k, "level": v, "sd": 30.0} for k, v in lv.items() for _ in range(2)]
        acc = seeding.acceptance(board, cases, lv)                           # several cases per model
        self.assertEqual(acc["cases"], 10)
        self.assertTrue(acc["passes"])

    def test_neighbour_rule_can_fail_alone(self):
        board = {"a": 1500.0, "b": 1300.0, "c": 1100.0, "d": 900.0, "e": 700.0}
        lv = {k: (v - 1000.0) / 0.8 for k, v in board.items()}
        cases = [{"model": "c", "level": lv["c"] + 160.0, "sd": 0.0}]       # placed at b's level: within one rank
        acc = seeding.acceptance(board, cases, lv)
        self.assertEqual(acc["within_one"], 1)
        self.assertEqual(acc["rows"][0]["first"], "b")
        self.assertTrue(acc["rows"][0]["neighbour"])
        cases = [{"model": "c", "level": lv["a"] + 400.0, "sd": 0.0}]
        acc = seeding.acceptance(board, cases, lv)
        self.assertFalse(acc["rows"][0]["neighbour"] and acc["rows"][0]["ok"])

    def test_seeding_seat(self):
        for a in POOL.order():
            self.assertEqual(seeding.seat_for(POOL, a, 1), "A")           # no side-locked rung: A, then B
            self.assertEqual(seeding.seat_for(POOL, a, 2), "B")
        p = pool.Program("z@f", "z", "g", "final:1", "b", seat="A", side_locked=True)
        lad = pool.Ladder(POOL.board, "1", None, POOL.rungs + [p], POOL.references,
                          dict(POOL.ratings, **{"z@f": (900.0, 50.0)}), params=POOL.params)
        self.assertEqual(seeding.seat_for(lad, "z@f", 1), "B")            # it keeps its official seat A
        lad.params = dict(lad.params, mirror_colours=True)
        self.assertEqual(seeding.seat_for(lad, "z@f", 1), "A")            # mirrored: either seat


# --------------------------------------------------------------------------------------------- history
class History(unittest.TestCase):
    def test_shootout_win_is_a_win_and_coin_toss_refused(self):
        from openrank import records
        with self.assertRaises(ValueError):
            records.match_from_dict({"a": "x", "b": "y", "score_a": 1, "decided_by": "coin_toss"})
        for s in (1.0, 0.0):                                                  # won / lost on penalties
            m = records.match_from_dict({"a": "x", "b": "y", "score_a": s, "decided_by": "shootout"})
            self.assertEqual(m.score_a, s)
            m = records.match_from_dict({"a": "x", "b": "y", "score_a": s, "decided_by": "overtime"})
            self.assertEqual(m.score_a, s)
        with self.assertRaises(ValueError):                                   # a shoot-out has a winner
            records.match_from_dict({"a": "x", "b": "y", "score_a": 0.5, "decided_by": "shootout"})
        self.assertEqual(records.match_from_dict({"a": "x", "b": "y", "score_a": 0.5,
                                                  "decided_by": "level"}).score_a, 0.5)   # no overtime: a draw
        h, _ = episodic_history()
        d = copy.deepcopy(h.raw)
        d["records"].append({"type": "official", "a": "m0", "b": "m1", "score_a": 0.0, "decided_by": "shootout"})
        self.assertEqual(history.from_dict(d).official_matches()[-1].score_a, 0.0)
        d["records"][-1]["decided_by"] = "coin_toss"
        with self.assertRaises(ValueError):
            history.from_dict(d)

    def test_pool_scale_records_take_score_share(self):
        h, _ = episodic_history()
        d = copy.deepcopy(h.raw)
        d["records"].append({"type": "replay", "entrant": "new", "program": "p", "opponent": "L1", "goals": [1, 3]})
        self.assertEqual(history.from_dict(d).records[-1]["score"], 0.25)
        d["records"][-1] = {"type": "official", "a": "m0", "b": "m1", "score_a": 0.25}
        with self.assertRaises(ValueError):                                   # official results stay 1 / 0.5 / 0
            history.from_dict(d)

    def test_seed_keys_dropped_and_records_checked(self):
        h, _ = episodic_history()
        d = copy.deepcopy(h.raw)
        d["records"][0]["seed_value"] = 123456789
        d["hidden_seed"] = 987654321
        h2 = history.from_dict(d)
        self.assertNotIn("123456789", json.dumps(h2.records))
        self.assertNotIn("hidden_seed", h2.raw)
        for bad in ({"type": "official", "a": "zz", "b": "m1", "score_a": 1},
                    {"type": "official", "a": "m0", "b": "m1", "score_a": 0.7},
                    {"type": "nonsense"},
                    {"type": "official", "a": "m0", "b": "m1", "score_a": 1, "decided_at": 10 ** 6}):
            d3 = copy.deepcopy(h.raw)
            d3["records"].append(bad)
            with self.assertRaises(ValueError):
                history.from_dict(d3)


# --------------------------------------------------------------------------------------------- episodic
class Episodic(unittest.TestCase):
    def test_order_of_steps(self):
        h, elo = episodic_history()
        d = episodic.next_board(h)["next"]
        self.assertEqual(d["kind"], "seeding")
        drive_episodic(h, elo)
        kinds = [r["type"] for r in h.records if r.get("for", r.get("entrant")) == "new"]
        first_official = kinds.index("official")
        self.assertEqual(kinds[:2], ["seeding", "seeding"])
        self.assertTrue(all(k == "replay" for k in kinds[2:first_official]))
        st = kinds.index("status")
        self.assertTrue(all(k == "official" for k in kinds[first_official:st]))
        after = [r for r in h.records[h.records.index(next(r for r in h.records if r["type"] == "status")) + 1:]]
        self.assertTrue(after and all(r["type"] == "replay" and r["stage"] == "rung" for r in after))
        self.assertIsNone(episodic.next_board(h)["next"])

    def test_earlier_official_programs_replace_seeding(self):
        h, _ = episodic_history()
        for o in POOL.order()[:4]:
            h.records.append({"type": "replay", "entrant": "new", "program": "new@old", "stage": "official",
                              "opponent": o, "score": 1.0, "seat": "A"})
        d = episodic.next_for(h, "new")
        self.assertEqual(d["kind"], "official")
        self.assertIsNotNone(d["target"]["seed"])

    def test_deterministic_and_audited(self):
        h1, elo = episodic_history()
        h2, _ = episodic_history()
        drive_episodic(h1, elo)
        drive_episodic(h2, elo)
        self.assertEqual(h1.records, h2.records)
        self.assertEqual(audit.check(h1), [])

    def test_sample_history_is_current_and_audits_clean(self):
        text = sample_history()
        if os.environ.get("EO_WRITE_SAMPLES") == "1":
            SAMPLE.parent.mkdir(parents=True, exist_ok=True)
            SAMPLE.write_text(text)
        self.assertEqual(SAMPLE.read_text(), text, "rewrite: EO_WRITE_SAMPLES=1 python3 tools/openrank/tests/"
                                                   "test_protocol.py")
        self.assertEqual(audit.check(history.load(SAMPLE)), [])

    def test_audit_catches_a_changed_opponent(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        i = next(i for i, r in enumerate(h.records) if r["type"] == "official" and r.get("for") == "new")
        r = h.records[i]
        other = r["b"] if r["a"] == "new" else r["a"]
        swap = next(x for x in ("m0", "m1", "m2", "m3", "m4", "m5") if x != other)
        h.records[i] = dict(r, a="new", b=swap, seat_a="A")
        diffs = audit.check(h)
        self.assertTrue(any(d["record"] == i for d in diffs))

    def test_audit_counts_earlier_protocol_records_apart(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        i = next(i for i, r in enumerate(h.records) if r["type"] == "official" and r.get("for") == "new")
        r = h.records[i]
        other = r["b"] if r["a"] == "new" else r["a"]
        swap = next(x for x in ("m0", "m1", "m2", "m3", "m4", "m5") if x != other)
        h.records[i] = dict(r, a="new", b=swap, seat_a="A", protocol="openrank-protocol/1.3")
        res = audit.summary(h)                           # (later decisions saw the changed record: they may differ)
        self.assertFalse(any(d["record"] == i for d in res["differences"]))
        self.assertEqual(res["earlier_protocol"], {"openrank-protocol/1.3": 1})
        self.assertEqual(res["recomputed"] + 1, res["decisions"])
        self.assertEqual(res["equal"], res["recomputed"] - len(res["differences"]))
        self.assertIn("1 decided under openrank-protocol/1.3, not recomputed", res["summary"])
        self.assertNotIn("\n", res["summary"])
        h.records[i].pop("protocol")                     # the same record under this version: a difference
        res = audit.summary(h, verbose=True)
        self.assertTrue(any(d["record"] == i for d in res["differences"]))
        self.assertEqual(len(res["decisions_recomputed"]), res["decisions"])
        self.assertIn(" differ", res["summary"])

    def test_seeding_never_enters_the_official_fit(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        f1 = episodic.board_fit(h)
        h2 = h.prefix(len(h.records))
        h2.records = [r for r in h.records if r["type"] not in ("seeding", "replay")]
        f2 = episodic.board_fit(h2)
        self.assertEqual(f1.ratings(), f2.ratings())

    def test_opponent_nearest_to_target_and_pair_limit(self):
        h, elo = episodic_history()
        h.pool = None                                       # no seeding: target = official estimate
        d = episodic.next_for(h, "new")
        f = episodic.board_fit(h, ["new"])
        best = min(d["candidates"], key=lambda c: abs(c["elo"] - f.elo("new")))
        self.assertEqual(d["opponent"], best["opponent"])
        h.records.append({"type": "official", "a": "new", "b": d["opponent"], "score_a": 1.0, "seat_a": "A"})
        d2 = episodic.next_for(h, "new")
        self.assertNotEqual(d2["opponent"], d["opponent"])
        self.assertEqual(d2["seat"], "B")                   # seat balance

    def test_no_result_blocks_the_pair_and_counts_for_nobody(self):
        h, _ = episodic_history()
        h.pool = None
        o = episodic.next_for(h, "new")["opponent"]
        h.records.append({"type": "official", "a": "new", "b": o, "score_a": 0.5, "result": "no_result"})
        self.assertNotIn(o, episodic.eligible(h, "new", protocol.EpisodicParams()))
        self.assertNotIn("new", episodic.board_fit(h).entrants)

    def test_retired_never_scheduled_but_kept_in_fit(self):
        h, _ = episodic_history()
        h.pool = None
        h.records.append({"type": "retire", "entrant": "m5"})
        self.assertNotIn("m5", episodic.eligible(h, "new", protocol.EpisodicParams()))
        self.assertIn("m5", episodic.board_fit(h).entrants)

    def test_status_rule(self):
        h, _ = episodic_history()
        h.pool = None
        p = protocol.EpisodicParams()
        self.assertEqual(episodic.status_of(h, "new", p)["status"], "provisional")
        for i, o in enumerate(["m0", "m1", "m2"]):
            h.records.append({"type": "official", "a": "new", "b": o, "score_a": 1.0, "seat_a": "A"})
        self.assertEqual(episodic.status_of(h, "new", p)["status"], "provisional")   # below min_official
        for o in ["m3", "m4", "m5"]:
            h.records.append({"type": "official", "a": "new", "b": o, "score_a": 0.0, "seat_a": "A"})
        st = episodic.status_of(h, "new", p)
        self.assertEqual(st["status"], "confirmed")
        capped = episodic.status_of(h, "new", protocol.EpisodicParams(min_official=99, rel_width=0.0, cap=6))
        self.assertIn(capped["why"], ("cap", "every board model met"))
        self.assertNotIn("exhausted", json.dumps(episodic.status_of(h, "new", p)))

    def test_no_informative_opponent_stops(self):
        h, _ = episodic_history()
        h.pool = None
        for o in ["m5", "m4", "m3", "m2"]:                      # four wins against the strongest four
            h.records.append({"type": "official", "a": "new", "b": o, "score_a": 1.0, "seat_a": "A"})
        p = protocol.EpisodicParams(rel_width=0.0)              # width clause off: only the information clause
        st = episodic.status_of(h, "new", p)
        hi = episodic.status_of(h, "new", protocol.EpisodicParams(rel_width=0.0, info_floor=0.0))
        self.assertEqual(hi["status"], "provisional")
        if st["best_info"] < p.info_floor:
            self.assertEqual(st["why"], "no informative opponent")
        p2 = protocol.EpisodicParams(rel_width=0.0, info_floor=1.0)    # every opponent is "uninformative"
        self.assertEqual(episodic.status_of(h, "new", p2)["why"], "no informative opponent")
        h.records = h.records[:-1]                              # below min_official: never stops on information
        self.assertEqual(episodic.status_of(h, "new", p2)["status"], "provisional")

    def test_tie_broken_by_published_key(self):
        h, _ = episodic_history()
        h.pool = None
        h.records = []                                      # every founder at the same rating
        d = episodic.next_for(h, "new")
        tied = [c["opponent"] for c in d["candidates"] if abs(c["info"] - d["candidates"][0]["info"]) < 1e-12]
        self.assertGreater(len(tied), 1)
        n = len(h.records)
        self.assertEqual(d["opponent"], min(tied, key=lambda o: protocol.key("b", "new", o, n)))

    def test_rank_only_when_confirmed(self):
        h, _ = episodic_history()
        h.pool = None
        h.records.append({"type": "official", "a": "new", "b": "m0", "score_a": 1.0, "seat_a": "A"})
        row = next(r for r in episodic.table(h) if r["entrant"] == "new")
        self.assertIsNone(row["rank"])
        self.assertEqual(len(row["rank_range"]), 2)

    def test_queue_serves_earlier_entrant_first(self):
        h, _ = episodic_history(extra_entrants=("later",))
        nb = episodic.next_board(h)
        self.assertEqual(nb["next"]["entrant"], "new")
        self.assertEqual([d["entrant"] for d in nb["pending"]], ["new", "later"])


# --------------------------------------------------------------------------------------------- continual
def episodic_record(rows):
    """A published Episodic table as the Continual history carries it. rows: {entrant: (elo, sd, status, pool level)}"""
    return {"type": "episodic", "rating_version": "1",
            "table": [{"entrant": e, "elo": v[0], "sd": v[1], "status": v[2], "pool_level": v[3]}
                      for e, v in sorted(rows.items())]}


def continual_history(seed=3, with_new=True, new_row=(1150.0, 120.0, "confirmed", 900.0)):
    start = {f"m{i}": 700 + 70 * i for i in range(6)}
    gain = {k: 100.0 for k in start}
    tau = {k: 2.0 for k in start}
    if with_new:
        start["new"], gain["new"], tau["new"] = 850, 350.0, 2.0
    w = sim.ContinualWorld(start, gain, tau, POOL, seed=seed)
    ents = [{"id": k, "founder": k != "new", "joined": int(k == "new")} for k in sorted(start)]
    h = history.from_dict(json.loads(json.dumps({"board": "continual", "sport": "b", "pool": POOL.as_dict(),
                                                 "entrants": ents, "records": []})))
    order = sorted([k for k in start if k != "new"], key=lambda k: -start[k])
    for i, (a, b) in enumerate(continual.founding_plan(order)):
        for k in range(1, K + 1):
            recs = w.play({"kind": "series", "entrant": a, "series": f"F{i + 1}", "a": a, "b": b, "k": k,
                           "seat_a": "A" if k % 2 else "B", "decided_at": 0}, h)
            for r in recs:
                r.pop("decided_at", None)
            h.records.extend(recs)
    rows = {k: (800.0 + 80 * int(k[1:]), 90.0, "confirmed", 700.0 + 70 * int(k[1:])) for k in start if k != "new"}
    if with_new and new_row is not None:
        rows["new"] = new_row
    h.records.append(episodic_record(rows))
    return h, w


class Continual(unittest.TestCase):
    def test_weights_and_score(self):
        self.assertEqual(continual.weights(4, "linear"), [1, 2, 3, 4])
        self.assertEqual(continual.weights(4, "late"), [0, 0, 1, 1])
        s, ne = continual.series_score({1: 0, 2: 0, 3: 1, 4: 1}, 4, "linear")
        self.assertAlmostEqual(s, 0.7)
        self.assertAlmostEqual(ne, 100 / 30)
        s2, ne2 = continual.series_score({k: 1.0 for k in range(1, 9)}, 8, "flat")
        self.assertEqual((s2, ne2), (1.0, 8.0))

    def test_founding_plan(self):
        order = ["a", "b", "c", "d", "e", "f", "g"]
        fp = continual.founding_plan(order)
        self.assertEqual(len(fp), 2 * 7 - 3)
        for x in order:                                     # 2-connected: removing any entrant keeps it connected
            rest = [p for p in fp if x not in p]
            seen, todo = set(), [next(y for y in order if y != x)]
            while todo:
                y = todo.pop()
                if y in seen:
                    continue
                seen.add(y)
                todo += [q for p in rest for q in p if y in p and q != y]
            self.assertEqual(seen, set(order) - {x})

    def test_full_entry(self):
        h, w = continual_history()
        n0 = len(h.records)
        sim.drive(h, w)
        mine = [r for r in h.records[n0:] if r["type"] in ("series", "status") and
                ("new" in (r.get("a"), r.get("b")) or r.get("entrant") == "new")]
        self.assertEqual(mine[0]["type"], "series")                           # no calibration: a series first
        series = continual.series_of(h)
        mine_s = [s for s in series.values() if "new" in (s["a"], s["b"])]
        self.assertGreaterEqual(len(mine_s), 2)
        self.assertEqual(len({s["b"] for s in mine_s}), len(mine_s))           # different opponents
        for j, s in enumerate(mine_s):                                         # odd K: the extra A seat
            first = "A" if j % 2 == 0 else "B"                                 # alternates across its series
            other = "B" if first == "A" else "A"
            self.assertEqual([s["seats"][k] for k in range(1, K + 1)],
                             [first if k % 2 == 1 else other for k in range(1, K + 1)])   # A in 1, 3, 5, 7 or B
        a_seats = sum(s["seats"][k] == "A" for s in mine_s[:2] for k in range(1, K + 1))
        self.assertEqual(a_seats, K)                                          # two series: 7 A, 7 B
        self.assertEqual(mine[-1]["type"], "status")
        self.assertEqual(audit.check(h), [])

    def test_first_opponent_from_the_episodic_rating(self):
        h, _ = continual_history()
        d = continual.next_for(h, "new")
        self.assertEqual((d["kind"], d["k"], d["a"]), ("series", 1, "new"))
        f = continual.board_fit(h, protocol.ContinualParams(), ["new"])
        rows = h.episodic_rows()
        inc = [x for x in f.entrants if x != "new"]
        mp = seeding.mapping_of(protocol.ContinualParams(), {x: rows[x]["elo"] for x in inc},
                                {x: f.elo(x) for x in inc})
        m = seeding.map_to_board(rows["new"]["elo"], mp)
        self.assertAlmostEqual(d["target"]["episodic"]["board_elo"], round(m, 1))
        sd0 = f.sd_elo("new")
        v = 120.0 ** 2 + mp["map_sd"] ** 2                                      # widened: Episodic sd + mapping
        t = (f.elo("new") / sd0 ** 2 + m / v) / (1 / sd0 ** 2 + 1 / v)
        self.assertAlmostEqual(d["target"]["target"], t, places=6)
        best = min(d["candidates"], key=lambda c: c["distance"])       # its nearest Continual model
        self.assertEqual(d["b"], best["opponent"])
        # a stronger Episodic result points the first series at a stronger opponent
        hi, _ = continual_history(new_row=(1500.0, 120.0, "confirmed", 900.0))
        lo, _ = continual_history(new_row=(1100.0, 120.0, "confirmed", 900.0))
        fe = continual.board_fit(hi, protocol.ContinualParams())
        self.assertGreater(fe.elo(continual.next_for(hi, "new")["b"]), fe.elo(continual.next_for(lo, "new")["b"]))

    def test_eligible_only_after_episodic_confirmation(self):
        p = protocol.ContinualParams()
        h, _ = continual_history(new_row=None)                                  # not on the Episodic table yet
        d = continual.next_for(h, "new")
        self.assertEqual(d["kind"], "none")
        self.assertIn("waiting for Episodic confirmation", d["reason"])
        h, _ = continual_history(new_row=(1150.0, 120.0, "provisional", 900.0))
        self.assertIn("waiting for Episodic confirmation", continual.next_for(h, "new")["reason"])
        row = next(r for r in continual.table(h) if r["entrant"] == "new")
        self.assertEqual(row["status"], "waiting for Episodic confirmation")
        # confirmed later: a newer Episodic table in the history makes it eligible
        h.records.append(episodic_record({"new": (1150.0, 120.0, "confirmed", 900.0)} |
                                         {f"m{i}": (800.0 + 80 * i, 90.0, "confirmed", 700.0 + 70 * i) for i in range(6)}))
        self.assertEqual(continual.next_for(h, "new")["kind"], "series")
        self.assertTrue(continual.passes_gate(h, "new", p)["passes"])

    def test_gate(self):
        g = continual.gate_value(continual_history()[0], protocol.ContinualParams())
        self.assertAlmostEqual(g, POOL.ratings["L1"][0], places=2)                 # the pool's L1 rating
        h, _ = continual_history(new_row=(1150.0, 120.0, "confirmed", g - 1))
        d = continual.next_for(h, "new")
        self.assertEqual(d["kind"], "none")
        self.assertTrue(d["reason"].startswith("below the Continual gate"))
        row = next(r for r in continual.table(h) if r["entrant"] == "new")
        self.assertEqual(row["status"], "below the Continual gate")
        h, _ = continual_history(new_row=(1150.0, 120.0, "confirmed", g))
        self.assertEqual(continual.next_for(h, "new")["kind"], "series")
        # founders: only those at or above the gate, strongest first
        lv = {"a": g + 300, "b": g - 10, "c": g + 50, "d": g}
        self.assertEqual(continual.founding_cohort(lv, g), ["a", "c", "d"])

    def test_episodic_snapshot_feeds_the_continual_board(self):
        he, elo = episodic_history()
        drive_episodic(he, elo)
        snap = episodic.snapshot(he)
        row = next(r for r in snap["table"] if r["entrant"] == "new")
        self.assertEqual(row["status"], "confirmed")
        self.assertIsNotNone(row["pool_level"])
        self.assertEqual(set(row), {"entrant", "elo", "sd", "status", "pool_level"})
        hc, _ = continual_history(new_row=None)
        hc.records.append(snap)
        gt = continual.passes_gate(hc, "new", protocol.ContinualParams())
        self.assertEqual(gt["level"], round(row["pool_level"], 1))

    def test_no_calibration_path(self):
        self.assertNotIn("calibration", history.TYPES)
        cp = protocol.ContinualParams()
        self.assertFalse(any(k.startswith("calibration") for k in cp.__dict__))
        self.assertFalse(hasattr(continual, "calibration_anchor") or hasattr(continual, "levels_of"))
        h, _ = continual_history()
        d = copy.deepcopy(h.raw)
        d["records"] = [{"type": "calibration", "entrant": "new", "rung": POOL.order()[0], "k": 1, "score": 1}]
        with self.assertRaises(ValueError):
            history.from_dict(d)
        self.assertNotIn("calibration", json.dumps(protocol.DEFAULT.continual.__dict__))

    def test_founding_schemes(self):
        o = ["a", "b", "c", "d"]
        self.assertEqual(continual.founding_plan(o, "chain"), [("a", "b"), ("b", "c"), ("c", "d")])
        self.assertEqual(continual.founding_plan(o, "cycle"), [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")])
        self.assertEqual(len(continual.founding_plan(o, "skip2")), 5)
        self.assertEqual(len(continual.founding_plan(o, "all")), 6)
        self.assertEqual({frozenset(x) for x in continual.founding_plan(["a", "b", "c"], "cycle")},
                         {frozenset(x) for x in continual.founding_plan(["a", "b", "c"], "all")})   # a triangle
        self.assertEqual(continual.founding_plan(["a", "b"], "cycle"), [("a", "b")])
        with self.assertRaises(ValueError):
            continual.founding_plan(o, "star")

    def test_min_two_series(self):
        h, w = continual_history()
        sim.drive(h, w)
        st = continual.status_of(h, "new", protocol.ContinualParams())
        self.assertGreaterEqual(st["opponents"], 2)

    def test_cycles_and_crossplay(self):
        h, _ = continual_history(with_new=False)
        h.records = [r for r in h.records if r["type"] != "series"]
        for sid, (a, b) in enumerate([("m0", "m1"), ("m1", "m2"), ("m2", "m0")]):
            for k in range(1, K + 1):
                h.records.append({"type": "series", "series": f"X{sid}", "a": a, "b": b, "k": k, "score_a": 1.0,
                                  "seat_a": "A" if k % 2 else "B"})
        self.assertEqual(continual.cycles(h), [["m0", "m1", "m2"]])
        jobs = continual.crossplay_plan("X0", "m0", "m1")
        self.assertEqual(continual.crossplay_checkpoints(), ["kickoff:1", "final:2", "final:7"])
        self.assertEqual(len(jobs), 3 * 3 * 3 * 2)

    def test_series_length_validity_and_level_series(self):
        p = protocol.ContinualParams()
        self.assertEqual((p.series_len, p.series_len % 2), (7, 1))             # v1.5: seven matches
        s, ne = continual.series_score({1: 1.0, 2: 0.5, 3: 0.0, 4: 1.0, 5: 0.0, 6: 1.0, 7: 0.0}, K, "flat")  # 3 W 1 D 3 L
        self.assertEqual((s, ne), (0.5, 7.0))                                   # level: stays level
        h, _ = continual_history(with_new=False)
        h.records = [r for r in h.records if r["type"] != "series"]
        res = {1: 1.0, 2: 1.0, 3: 0.0, 4: 1.0, 5: 1.0, 6: 0.0}                  # K - 1 = 6 valid + 1 no_result: counts
        for k in range(1, K + 1):
            h.records.append({"type": "series", "series": "V", "a": "m0", "b": "m1", "k": k, "score_a": res.get(k, 0.5),
                              "seat_a": "A" if k % 2 else "B", "result": "valid" if k in res else "no_result"})
        self.assertEqual(continual.comparisons(h, p), [("m0", "m1", 4 / 6, 0.5 * 6)])
        h.records = [r for r in h.records if r.get("series") != "V" or r["k"] < 6] + [
            {"type": "series", "series": "V", "a": "m0", "b": "m1", "k": k, "score_a": 0.5, "seat_a": "A",
             "result": "no_result"} for k in (6, 7)]                            # only 5 valid: void
        self.assertEqual(continual.comparisons(h, p), [])


# --------------------------------------------------------------------------------------------- pool membership
class EntrantGames(unittest.TestCase):
    def test_program_step_nearest_then_adaptive_rounds(self):
        x = POOL.ratings[POOL.order()[8]][0]
        st = pool.program_step(POOL, "new", "new@s1", [], x)
        near = sorted(POOL.order(), key=lambda r: abs(POOL.ratings[r][0] - x))[:4]
        self.assertEqual((st["phase"], st["games"], len(st["opponents"])), ("round-0", 2, 4))
        self.assertEqual(sorted(st["opponents"]), sorted(near))
        self.assertEqual(st["regulation_only"], ["PP"] if "PP" in near else [])
        res = [(o, 0.5) for o in st["opponents"] for _ in range(2)]
        st2 = pool.program_step(POOL, "new", "new@s1", res, x)
        self.assertTrue(st2 is None or st2["phase"] == "round-1")
        res = [(o, 1.0) for o in st["opponents"] for _ in range(2)]                 # far stronger: move up
        st3 = pool.program_step(POOL, "new", "new@s1", res, x)
        self.assertEqual(st3["phase"], "round-1")
        self.assertTrue(all(POOL.ratings[o][0] > min(POOL.ratings[n][0] for n in near) for o in st3["opponents"]))
        n = 0
        while st3 is not None and n < 5:                                         # at most 2 more rounds
            res += [(o, 1.0) for o in st3["opponents"] for _ in range(2)]
            st3 = pool.program_step(POOL, "new", "new@s1", res, x); n += 1
        self.assertLessEqual(n, 2)
        self.assertLessEqual(len(res), 2 * 4 * 3)

    def test_neighbour_rungs_three_each_side(self):
        r = POOL.order()
        x = (POOL.ratings[r[7]][0] + POOL.ratings[r[8]][0]) / 2
        self.assertEqual(pool.neighbour_rungs(POOL, x, "new", 3), r[5:11])
        self.assertEqual(pool.neighbour_rungs(POOL, 1e6, "new", 3), r[-3:])

    def test_seeding_replays(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        rep = [r for r in h.records if r["type"] == "replay" and r["entrant"] == "new" and r["stage"] == "seeding"]
        by = {}
        for r in rep:
            by.setdefault(r["program"], []).append(r)
        self.assertEqual(len(by), 2)
        for v in by.values():
            self.assertTrue(8 <= len(v) <= 24)
            self.assertEqual(sorted(r["seat"] for r in v).count("A"), len(v) // 2)   # one game per seat

    def test_rung_addition_after_confirmation(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        self.assertTrue(h.confirmed("new"))
        rung = [r for r in h.records if r["type"] == "replay" and r["entrant"] == "new" and r["stage"] == "rung"]
        finals = episodic.official_finals(h, "new")
        per = {p.id: [r for r in rung if r["program"] == p.id] for p in finals}
        self.assertTrue(all(len(v) >= 8 for v in per.values()))               # every final: its 4 nearest rungs
        self.assertNotIn("new", {POOL.model_of(r["opponent"]) for r in rung})  # never its own model
        sel = pool.select_rungs("new", finals, {p.id: pool.program_level(POOL, [(r["opponent"], r["score"]) for r in
                                per[p.id]], episodic.final_prediction(h, "new")) for p in finals})
        self.assertEqual(len(sel["rungs"]), 3)                                  # 2 median + its strongest
        self.assertTrue(all(len(per[p]) <= 24 for p in sel["rungs"]))            # selection games only (E0)
        h2, elo2 = episodic_history()
        drive_episodic(h2, elo2, seed=5)
        nb = episodic.rung_step(h2, "new", protocol.Params(pool=protocol.LadderParams(neighbours=8)))
        self.assertEqual(nb["phase"], "neighbours")                            # optional neighbour games
        self.assertTrue(all(len(pr["opponents"]) <= 16 for pr in nb["programs"]))
        self.assertIsNone(episodic.rung_step(h, "new"))
        self.assertIsNone(episodic.next_board(h)["next"])

    def test_rung_addition_uses_existing_results_and_drops_broken(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        finals = episodic.official_finals(h, "new")
        h.records = [r for r in h.records if not (r["type"] == "replay" and r.get("stage") == "rung")]
        for i, p in enumerate(finals):                                      # Checkpoint Evaluation results
            for ref in REFS:
                for u in range(2):
                    h.records.append({"type": "replay", "entrant": "new", "program": p.id, "opponent": ref,
                                      "score": 0.2 + 0.1 * i, "seat": "AB"[u], "unit": f"c{u + 1}",
                                      "stage": "checkpoint"})
        h.records.append({"type": "health", "entrant": "new", "program": finals[1].id, "broken": "crashes"})
        st = episodic.rung_step(h, "new")
        self.assertEqual(st["phase"], "selection")                           # each qualified final: nearest rungs
        self.assertNotIn(finals[1].id, [pr["program"] for pr in st["programs"]])
        self.assertTrue(all(len(pr["opponents"]) <= 4 for pr in st["programs"]))


class V14(unittest.TestCase):
    """The four v1.4 changes: round-robin founding (Founding), weak fit prior, common opponents, regulation-only PP."""

    def test_fit_prior_is_weak_and_spreads_the_ladder(self):
        self.assertEqual(protocol.LadderParams().fit_prior, 0.05)
        weak = pool.fit_joint(GAMES)
        strong = pool.fit_joint(GAMES, prior=0.5)
        f = rating.fit_comparisons([(g.a, g.b, g.score_a, 1.0) for g in GAMES], prior=0.05)
        self.assertAlmostEqual(weak["L1"][0], f.elo("L1"), places=9)
        spread = lambda r: max(v[0] for v in r.values()) - min(v[0] for v in r.values())
        self.assertGreater(spread(weak), spread(strong))
        lad = pool.build_v1("b", PROGS, GAMES)
        self.assertAlmostEqual(lad.ratings["L1"][0], weak["L1"][0], places=9)

    def test_chain_ladder_order_survives_with_the_weak_prior(self):
        """A chain of 12 rungs 150 Elo apart, each pair linked by 2 noise-free games: the weak prior keeps the far
        ends apart; the v1.3 prior squeezes them."""
        true = {f"c{i}": 150.0 * i for i in range(12)}
        ids = sorted(true, key=true.get)
        games = [pool.Game(a, b, _p(true[a] - true[b])) for a, b in zip(ids, ids[1:]) for _ in range(2)]
        weak, strong = pool.fit_joint(games), pool.fit_joint(games, prior=0.5)
        span = 150.0 * 11                                                      # a chain: the hardest case
        self.assertGreater(weak["c11"][0] - weak["c0"][0], 0.6 * span)        # 1124 of 1650
        self.assertLess(strong["c11"][0] - strong["c0"][0], 0.2 * span)       # 292 of 1650

    def test_o1_only_qualified_finals_become_rungs(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        finals = episodic.official_finals(h, "new")
        h.records = [r for r in h.records if not (r["type"] == "replay" and r.get("stage") == "rung")]
        for p in finals[1:]:
            h.records.append({"type": "health", "entrant": "new", "program": p.id, "broken": "crashes"})
        st = episodic.rung_step(h, "new")
        self.assertEqual([pr["program"] for pr in st["programs"]], [finals[0].id])   # one qualified final
        h.records.append({"type": "health", "entrant": "new", "program": finals[0].id, "broken": "never acts"})
        self.assertIsNone(episodic.rung_step(h, "new"))                     # none: the model stays off the ladder
        self.assertFalse(protocol.LadderParams().fill_broken)

    def test_no_common_opponents_and_no_neighbour_step(self):
        lp = protocol.LadderParams()
        self.assertFalse(hasattr(lp, "common_opponents"))
        self.assertEqual((lp.neighbours, lp.keep_below), (0, None))         # rungs join with their choice games
        r = POOL.order()
        self.assertEqual(pool.neighbour_rungs(POOL, (POOL.ratings[r[7]][0] + POOL.ratings[r[8]][0]) / 2, "new", 5),
                         r[3:13])

    def test_practice_player_counts_regulation_only(self):
        h, _ = episodic_history()
        d = copy.deepcopy(h.raw)
        d["records"] = [{"type": "seeding", "entrant": "new", "rung": "PP", "goals": [1, 1], "seat": "A",
                         "decided_by": "shootout"}]
        with self.assertRaises(ValueError):
            history.from_dict(json.loads(json.dumps(d)))
        d["records"][0]["decided_by"] = "regulation"
        hh = history.from_dict(json.loads(json.dumps(d)))
        self.assertEqual(hh.records[0]["score"], 0.5)                        # level at full time: 0.5
        d["records"][0].update(rung=POOL.order()[-1], decided_by="shootout")
        if POOL.order()[-1] != "PP":
            history.from_dict(json.loads(json.dumps(d)))                    # a rung program: the sport's procedure
        self.assertTrue(pool.regulation_only("x", "PP"))
        self.assertFalse(pool.regulation_only("x", "L3"))
        lad = pool.build_v1("b", PROGS, GAMES)
        jobs = pool.pairing_jobs("x", "PP", None, None, 2, protocol.LadderParams())
        self.assertTrue(all(j["regulation_only"] for j in jobs))

    def test_seeding_decision_against_pp_is_regulation_only(self):
        h, _ = episodic_history()
        d = episodic.next_for(h, "new")
        self.assertEqual(d["kind"], "seeding")
        self.assertEqual(d["regulation_only"], d["opponent"] == "PP")


class Decided1123(unittest.TestCase):
    """Qualification floor, the tie rule of the acceptance test, the Continual founding and entry (decided 11-23)."""

    def test_qualification_floor(self):
        lp = protocol.LadderParams()
        self.assertEqual((lp.qual_reference, lp.qual_min_share), ("L1", 0.10))
        self.assertEqual(pool.qualification(None, 0.25), "")
        self.assertIn("below the floor", pool.qualification(None, 0.05))
        self.assertEqual(pool.qualification({"crashes": True}, 0.9), "crashes")
        self.assertEqual(pool.qualification(None, None), "")              # not measured yet
        lw = protocol.LadderParams(qual_reference="L1W")
        self.assertIn("v L1W", pool.qualification(None, 0.0, lw))

    def test_rung_step_qualifies_first_and_drops_floor_finals(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        finals = episodic.official_finals(h, "new")
        h.records = [r for r in h.records if not (r["type"] == "replay" and r.get("stage") == "rung")]
        st = episodic.rung_step(h, "new")
        self.assertEqual(st["phase"], "qualification")
        self.assertEqual(sorted(pr["program"] for pr in st["programs"]), sorted(p.id for p in finals))
        self.assertTrue(all(pr["opponents"] == ["L1"] for pr in st["programs"]))
        for i, p in enumerate(finals):                                       # finals[0] at the floor, the rest above it
            for u in range(2):
                h.records.append({"type": "replay", "entrant": "new", "program": p.id, "opponent": "L1",
                                  "score": 0.0 if i == 0 else 0.6, "seat": "AB"[u], "unit": f"c{u + 1}",
                                  "stage": "rung"})
        st = episodic.rung_step(h, "new")
        self.assertEqual(st["phase"], "selection")
        self.assertNotIn(finals[0].id, [pr["program"] for pr in st["programs"]])
        for r in h.records:                                                  # every final at the floor: off
            if r["type"] == "replay" and r.get("opponent") == "L1" and r.get("stage") == "rung":
                r["score"] = 0.05
        self.assertIsNone(episodic.rung_step(h, "new"))                      # none qualifies: off the ladder

    def test_rung_choice_prediction_is_frozen_at_confirmation(self):
        """Rung-choice (and qualification) games never move the prediction they start from: the seed level of the
        seeding stage, frozen at the entrant's confirmation (the drift seen on a Gemini entrant: every recorded rung
        batch shifted the prediction and the finals restarted round 0)."""
        h, elo = episodic_history()
        drive_episodic(h, elo)
        h.records = [r for r in h.records if not (r["type"] == "replay" and r.get("stage") == "rung")]
        before = episodic.final_prediction(h, "new")
        seed = episodic.seed_of(h, "new")
        finals = episodic.official_finals(h, "new")
        for p in finals:                                                    # strong rung-choice results
            for o in POOL.order()[-4:]:
                for u in range(2):
                    h.records.append({"type": "replay", "entrant": "new", "program": p.id, "opponent": o,
                                      "score": 1.0, "seat": "AB"[u], "unit": f"c{u + 1}", "stage": "rung"})
        self.assertAlmostEqual(episodic.final_prediction(h, "new"), before, places=9)
        self.assertEqual(episodic.seed_of(h, "new"), seed)
        h.records.append({"type": "replay", "entrant": "new", "program": "new@seeding-1@final:1",
                          "opponent": POOL.order()[0], "score": 0.0, "seat": "A", "unit": "c9", "stage": "seeding"})
        self.assertEqual(episodic.seed_of(h, "new"), seed)                  # recorded after confirmation: frozen

    def test_tie_aware_neighbours_and_acceptance(self):
        b = {"a": 1500.0, "b": 1300.0, "c": 900.0, "d": 900.0, "e": 900.0, "f": 500.0}
        self.assertEqual(seeding.neighbours(b, "a"), {"b"})
        self.assertEqual(seeding.neighbours(b, "c"), {"d", "e", "b", "f"})      # its tied group + the next levels
        self.assertEqual(seeding.neighbours(b, "f"), {"c", "d", "e"})
        self.assertEqual(seeding.rank_range(b, "d"), (3, 5))
        lv = {k: v / 2 for k, v in b.items()}
        res = seeding.acceptance(b, [{"model": "c", "level": 445.0, "sd": 0.0}], lv)  # placed below d and e
        self.assertTrue(res["rows"][0]["ok"])
        self.assertEqual(res["rows"][0]["board_rank_range"], [3, 5])

    def test_continual_founders_and_entry(self):
        rows = {f"m{i}": {"elo": 800.0 + 80 * i, "status": "confirmed"} for i in range(6)}
        rows["p"] = {"elo": 2000.0, "status": "provisional"}
        self.assertEqual(continual.founding_top(rows), ["m5", "m4", "m3"])
        self.assertEqual(continual.episodic_rank(rows, "m1"), 5)
        p = protocol.ContinualParams()
        self.assertEqual((p.founders_top, p.entry_top, p.max_series), (3, 4, 2))
        h, _ = continual_history(new_row=(700.0, 120.0, "confirmed", 900.0))   # Episodic rank 7: did not enter
        d = continual.next_for(h, "new")
        self.assertEqual(d["kind"], "none")
        self.assertIn("did not enter", d["reason"])


class OwnPrograms(unittest.TestCase):
    """A model never meets its own rungs."""

    def test_seeding_skips_own_rungs(self):
        own = "m2"
        played = []
        for _ in range(3):
            nx = seeding.next_seeding(POOL, own, played, 3)
            self.assertNotEqual(POOL.model_of(nx["opponent"]), own)
            played.append((nx["opponent"], 1.0))
        self.assertNotIn(own, {POOL.model_of(a) for a in POOL.rungs_for(own)})
        self.assertTrue(all(POOL.model_of(a) != own for a in pool.nearest_rungs(POOL, 2000.0, own, 6)))

    def test_seed_level_ignores_own_results(self):
        own = "m2"
        mine = [a for a in POOL.order() if POOL.model_of(a) == own]
        base = [(a, 0.5, 1.0) for a in POOL.rungs_for(own)]
        x = seeding.seed_level(POOL, base, own)
        y = seeding.seed_level(POOL, base + [(m, 1.0, 50.0) for m in mine], own)
        self.assertEqual(x, y)

    def test_episodic_never_schedules_own(self):
        own = "m2"
        h2, _ = episodic_history()
        h2.entrants = [e for e in h2.entrants if e.id not in (own, "new")] + [history.Entrant(own, False, True, 1)]
        h2.records = [r for r in h2.records if own not in (r.get("a"), r.get("b"))]
        d = episodic.next_for(h2, own)
        self.assertEqual(d["kind"], "seeding")
        self.assertNotEqual(POOL.model_of(d["opponent"]), own)
        h2.records.append({"type": "seeding", "entrant": own, "rung": d["opponent"], "score": 1.0, "seat": "A"})
        h2.records.append({"type": "seeding", "entrant": own, "rung": d["opponent"], "score": 0.0, "seat": "B"})
        r = episodic.next_for(h2, own)
        self.assertEqual(r["kind"], "replay")
        for pr in r["programs"]:
            self.assertFalse(any(POOL.model_of(o) == own for o in pr["opponents"]))


# --------------------------------------------------------------------------------------------- properties
class Properties(unittest.TestCase):
    def test_same_history_same_next(self):
        for seed in range(6):
            h1, elo = episodic_history(seed=seed)
            h2, _ = episodic_history(seed=seed)
            drive_episodic(h1, elo, seed=seed + 11)
            drive_episodic(h2, elo, seed=seed + 11)
            for n in range(len(h1.records) - 12, len(h1.records) + 1):
                self.assertEqual(episodic.next_for(h1.prefix(n), "new"), episodic.next_for(h2.prefix(n), "new"))

    def test_order_of_founding_records_and_entrants_does_not_matter(self):
        rng = np.random.default_rng(4)
        for seed in range(5):
            h, _ = episodic_history(seed=seed)
            d0 = episodic.next_board(h)
            perm = list(rng.permutation(len(h.records)))
            h2 = h.prefix(len(h.records))
            h2.records = [h.records[i] for i in perm]          # founding matches only: an unordered set
            h2.entrants = list(reversed(h.entrants))
            self.assertEqual(episodic.next_board(h2), d0)
            hc, _ = continual_history(seed=seed)
            c0 = continual.next_board(hc)
            hc2 = hc.prefix(len(hc.records))
            hc2.entrants = list(reversed(hc.entrants))
            self.assertEqual(continual.next_board(hc2), c0)

    def test_audit_detects_tampering(self):
        rng = np.random.default_rng(8)
        for seed in range(4):
            h, elo = episodic_history(seed=seed)
            drive_episodic(h, elo, seed=seed + 3)
            self.assertEqual(audit.check(h), [])
            sched = [i for i, r in enumerate(h.records) if "decided_at" in r and r["type"] in ("seeding", "official")]
            i = int(rng.choice(sched))
            r = dict(h.records[i])
            if r["type"] == "seeding":
                r["rung"] = next(a for a in POOL.order() if a != r["rung"])
            else:
                r["seat_a"] = "B" if r.get("seat_a", "A") == "A" else "A"
            h.records[i] = r
            self.assertTrue(any(d["record"] == i for d in audit.check(h)))
        hc, w = continual_history()
        sim.drive(hc, w)
        self.assertEqual(audit.check(hc), [])
        j = next(i for i, r in enumerate(hc.records) if r["type"] == "series" and "decided_at" in r and r["k"] == 3)
        self.assertEqual(audit.check(hc), [])
        hc.records[j] = dict(hc.records[j], seat_a="A")             # match 3: a holds A; flip to check
        hc.records[j] = dict(hc.records[j], k=4)
        self.assertTrue(any(d["record"] == j for d in audit.check(hc)))


# --------------------------------------------------------------------------------------------- cli
class Cli(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(argv)
        return rc, buf.getvalue()

    def test_next_table_audit(self):
        h, elo = episodic_history()
        drive_episodic(h, elo)
        raw = dict(h.raw)
        raw["records"] = h.records[:-3] + [dict(h.records[-3], hidden_seed_value=55555555)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "h.json"
            p.write_text(json.dumps(raw))
            rc, out = self.run_cli(["next", "--board", "episodic", "--sport", "b", "--history", str(p)])
            self.assertEqual(rc, 0)
            self.assertNotIn("55555555", out)
            self.assertIn("next", json.loads(out))
            rc, out = self.run_cli(["table", "--history", str(p)])
            self.assertEqual(rc, 0)
            rc, out = self.run_cli(["audit", "--history", str(p)])
            self.assertEqual((rc, json.loads(out)["differences"]), (0, []))
            rc, out = self.run_cli(["audit", "--summary", "--history", str(p)])
            self.assertEqual((rc, out.count("\n")), (0, 1))
            self.assertIn("all equal", out)
            rc, out = self.run_cli(["audit", "--verbose", "--history", str(p)])
            self.assertIn("decisions_recomputed", json.loads(out))
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.run_cli(["next", "--board", "continual", "--history", str(p)])
        rc, out = self.run_cli(["founding", "--order", "a,b,c,d"])
        self.assertEqual(len(json.loads(out)["series"]), 5)
        rc, out = self.run_cli(["seed-ref", "--reveal", "r", "--cell", "duel", "--size", "10", "--index", "0"])
        self.assertTrue(json.loads(out)["ref"].startswith("hidden-pool/duel/"))
        rc, out = self.run_cli(["params"])
        self.assertEqual(json.loads(out)["protocol"], protocol.PROTOCOL)

    def test_rungs_and_ladder_plan(self):
        finals = [{"model": f"m{i}", "programs": [{"id": f"m{i}@f{j}", "seat": "AB"[j % 2], "score": 0.1 * i + 0.02 * j,
                                                   "broken": "crashes" if j == 0 else ""} for j in range(6)]}
                  for i in range(7)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.json"
            p.write_text(json.dumps(finals))
            rc, out = self.run_cli(["rungs", "--finals", str(p)])
            sel = json.loads(out)
            self.assertEqual(len(sel), 7)
            self.assertTrue(all(len(v["rungs"]) == 3 and "m0@f0" not in v["rungs"] for v in sel.values()))
            self.assertTrue(all(v["best"] == [max((x for x in v["rows"] if not x["broken"]), key=lambda x: x["score"])["id"]]
                                for v in sel.values()))
            rc, out = self.run_cli(["ladder-plan", "--finals", str(p)])
            plan = json.loads(out)
            self.assertEqual(plan["games"], 2 * (25 * 24 // 2 - 7 * 3))           # 21 rungs + 4 references: 558
            self.assertEqual(plan["order"][:4], list(REFS))
            rc, out = self.run_cli(["ladder-plan", "--finals", str(p), "--mirror"])
            self.assertTrue(any(j["mirror"] for j in json.loads(out)["jobs"]))


if __name__ == "__main__":
    unittest.main()
