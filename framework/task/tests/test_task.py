#!/usr/bin/env python3
"""Unit tests of framework/task (no docker): canonical digests, the TaskSpec v1 builder and its checks, the release
digest and the registry, the instruction (the 8 chapters of 10-30, its lint, the competition brief slots), the rules, the
secret-set scan, the package check against the lock, the image pins and the generator's determinism.

    python3.11+ framework/task/tests/test_task.py
"""
from __future__ import annotations

import contextlib
import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import generate as g  # noqa: E402
import sportlib  # noqa: E402
from framework.task import canon, defaults, images, instruction, prompt_lint, release, rules, secretset, spec, verify  # noqa: E402

BED = "badminton_g1"                     # the framework's test bed: a realtime racket sport, duel + match, both tracks
BED_LOW = "badminton_g1-duel-engineer-standard"
BED_HIGH = "badminton_g1-match-athlete-standard"


def bed(tid=BED_LOW):
    return sportlib.decl(BED), dict(dict(g.tasks_of(BED))[tid])


def built(tid=BED_LOW, sport=BED, **over):
    d = sportlib.decl(sport)
    t = dict(dict(g.tasks_of(sport))[tid], **over)
    ctx = g.task_context(d, t, tid)
    ts, gaps = spec.build(ctx)
    return d, t, ctx, ts, gaps


def undeclared(ctx, drop=("safe_action",)):
    """The context with the test bed's optional declarations taken away (no [safe_action], no [formats.<f>]
    first_meaning, no full-load record; `drop` names the sport.toml tables to take away): the TaskSpec as a sport
    that declares none of them gets it."""
    d = {k: v for k, v in ctx["decl"].items() if k not in drop}
    d["formats"] = {f: {k: v for k, v in x.items() if k != "first_meaning"} for f, x in d["formats"].items()}
    return dict(ctx, decl=d, fullload=None)


@contextlib.contextmanager
def bare_sport():
    """The generator as for a sport that declares none of the optional tables (undeclared(): no safe action, no
    first_meaning, no full-load record, no [termination] bounds): its Task has gaps and no wall bound."""
    real = g.task_context
    with mock.patch.object(g, "task_context",
                           lambda d, t, tid: undeclared(real(d, t, tid), drop=("safe_action", "termination"))):
        yield


def built_bare(tid=BED_LOW, sport=BED):
    d, t, ctx, _, _ = built(tid, sport)
    ctx = undeclared(ctx)
    ts, gaps = spec.build(ctx)
    return ctx["decl"], t, ctx, ts, gaps


class Canon(unittest.TestCase):
    def test_canonical(self):
        self.assertEqual(canon.canonical({"b": 1.0, "a": [2, {"y": 0.5, "x": "é"}]}),
                         '{"a":[2,{"x":"é","y":0.5}],"b":1}'.encode())
        self.assertEqual(canon.digest_json({"a": 1}), canon.digest_json({"a": 1.0}))
        with self.assertRaises(ValueError):
            canon.canonical({"a": float("nan")})
        self.assertTrue(canon.is_digest(canon.digest_bytes(b"x")))
        self.assertEqual(canon.digest_text("a\r\nb\rc\n"), canon.digest_bytes(b"a\nb\nc\n"))

    def test_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            (r / "x").mkdir()
            (r / "x" / "a.py").write_text("1")
            (r / "__pycache__").mkdir()
            (r / "__pycache__" / "a.pyc").write_bytes(b"0")
            rows = canon.tree_files(r)
            self.assertEqual(list(rows), ["x/a.py"])
            d1 = canon.digest_tree(r)
            (r / "x" / "a.py").write_text("2")
            self.assertNotEqual(d1, canon.digest_tree(r))


class TaskSpec(unittest.TestCase):
    def test_engineer_duel(self):
        d, t, ctx, ts, gaps = built()
        errs, _ = spec.validate(ts, gaps)
        self.assertEqual(errs, [])
        self.assertEqual((ts["task_key"], ts["track"], ts["action_layer"], ts["format"], ts["protocol"]),
                         ("badminton-g1-duel-engineer", "engineer", "joint", "duel", "realtime"))
        self.assertEqual([s["kind"] for s in ts["slots"]["sides"]], ["entrant", "entrant"])
        self.assertEqual((ts["timing"]["control_dt_s"], ts["timing"]["slowdown"]), (0.01, 1.0))  # Engineer at x1
        self.assertEqual(ts["timing"]["period_s"], 0.01)
        self.assertEqual([(c["id"], c["width"], c["height"], c["history"], c["rate_hz"])
                          for c in ts["sensors"]["cameras"]],
                         [("head_left", 480, 360, 4, 16.666667), ("head_right", 480, 360, 4, 16.666667)])
        self.assertEqual(ts["action"]["in_flight_per_robot"], 1)
        self.assertEqual(ts["practice"]["sidecar"]["opponents"], ["none", "practice_player", "self"])  # no official L1 (D5);
        self.assertEqual(ts["practice"]["sidecar"]["exposes"], "public_and_practice_player")       # the practice player (10-21)
        self.assertEqual(ts["review"]["submitter"], "agent")          # the lead 10-21 (rule 3)
        self.assertNotIn("track", [x["path"] for x in gaps])           # declared (decided 10-21): never a gap

    def test_turn_based_camera_per_turn(self):
        """A turn-based sport's cameras: undeclared, rate_hz null and a gap (the freeze refuses it); declared
        (sport.toml [observation] camera_rate = "per_turn"), rate "per_turn", rate_hz null, latency 0, a declared
        dependency of the lock and no gap; the schema-side rules hold (validate); a realtime sport cannot declare it."""
        tid = "hello-duel-engineer-standard"
        d, t, ctx, ts, gaps = built(tid, "hello")
        cams = ts["sensors"]["cameras"]
        self.assertTrue(cams)
        rate_gaps = [x for x in gaps if x["path"].endswith(".rate_hz")]
        self.assertEqual([x["path"] for x in rate_gaps if "declared" not in x],
                         [f"sensors.cameras[{c['id']}].rate_hz" for c in cams])     # undeclared: a gap per camera
        self.assertTrue(any("rate_hz" in e for e in spec.validate(ts, [])[0]))      # and an error without the gap
        decl = copy.deepcopy(ctx["decl"])
        decl["observation"]["camera_rate"] = "per_turn"
        ts2, gaps2 = spec.build(dict(ctx, decl=decl))
        self.assertEqual([(c["rate"], c["rate_hz"], c["latency_steps"]) for c in ts2["sensors"]["cameras"]],
                         [("per_turn", None, 0)] * len(cams))
        real, declared = spec.gap_list(gaps2)
        self.assertFalse([x for x in real if "sensors.cameras" in x["path"]])
        self.assertEqual(sorted(x["path"] for x in declared if x["path"].endswith(".rate_hz")),
                         sorted(f"sensors.cameras[{c['id']}].rate_hz" for c in cams))
        self.assertEqual(spec.validate(ts2, gaps2)[0], [])
        self.assertEqual(spec.validate(ts2, [])[0], [])                      # needs no gap to be valid
        bad = copy.deepcopy(ts2)
        bad["sensors"]["cameras"][0]["latency_steps"] = 2
        self.assertTrue(any("per_turn" in e for e in spec.validate(bad, [])[0]))
        bad = copy.deepcopy(ts2)
        bad["protocol"] = "realtime"
        self.assertTrue(any("turn-based task only" in e for e in spec.validate(bad, [])[0]))
        with self.assertRaises(ValueError):                                  # an unknown value
            spec.camera_rate_of({"sport": {"protocol": "turn"}, "observation": {"camera_rate": "10hz"}})
        with self.assertRaises(ValueError):                                  # a realtime sport
            spec.camera_rate_of({"sport": {"protocol": "realtime"}, "observation": {"camera_rate": "per_turn"}})
        _, _, _, rts, _ = built()                                            # the realtime test bed: unchanged
        self.assertFalse([c for c in rts["sensors"]["cameras"] if "rate" in c or c["rate_hz"] is None])

    def test_sport_declared_safe_action(self):
        """sport.toml [safe_action] (flat or per track) becomes action.safe_action with no gap; an invalid value is an
        error; no declaration keeps the defaults and the gap."""
        flat = {"sport": {"name": "x"}, "safe_action": {"on_silence": "stop", "on_exit": "park", "text": "t"}}
        self.assertEqual(spec.safe_action_of(flat, "engineer"), {"on_silence": "stop", "on_exit": "park", "text": "t"})
        per = {"sport": {"name": "x"}, "safe_action": {"athlete": {"on_silence": "brake_hold", "on_exit": "hold",
                                                                  "text": "a"}}}
        self.assertEqual(spec.safe_action_of(per, "athlete")["on_silence"], "brake_hold")
        self.assertIsNone(spec.safe_action_of(per, "engineer"))
        self.assertIsNone(spec.safe_action_of({"sport": {"name": "x"}}, "athlete"))
        with self.assertRaises(ValueError):
            spec.safe_action_of({"sport": {"name": "x"}, "safe_action": {"on_silence": "hover", "on_exit": "park",
                                                                         "text": "t"}}, "athlete")
        d, t, ctx, ts, gaps = built_bare()
        self.assertIn("action.safe_action", [x["path"] for x in gaps])      # a sport that declares none
        _, _, _, ts, gaps = built()                                        # the test bed declares one per track
        self.assertNotIn("action.safe_action", [x["path"] for x in gaps])
        self.assertEqual(ts["action"]["safe_action"], spec.safe_action_of(sportlib.decl(BED), "engineer"))

    def test_common_gaps_first_meaning_disk_fullload(self):
        """slots.first.meaning comes from sport.toml [formats.<f>] first_meaning (else the generic
        sentence and a gap; a lone entrant side has nothing to choose); seat_resources.disk is the declared soft rule
        (provenance.declared, never a gap); integrity.tolerance is closed by the sport's passing full-load row for the
        Task (sports/<sport>/fullload.json), else a gap."""
        def paths(gs):
            return [x["path"] for x in spec.gap_list(gs)[0]]
        _, _, _, ts0, gaps0 = built()                                       # the test bed declares first_meaning
        self.assertNotIn("slots.first.meaning", paths(gaps0))
        self.assertIn("Law 6", ts0["slots"]["first"]["meaning"])
        d, t, ctx, ts, gaps = built_bare()                                  # a sport that declares none
        self.assertIn("slots.first.meaning", paths(gaps))
        self.assertNotIn("seat_resources.disk", paths(gaps))
        self.assertIn("seat_resources.disk", [x["path"] for x in spec.gap_list(gaps)[1]])
        self.assertIn("integrity.tolerance", paths(gaps))
        d2 = dict(d, formats={**d["formats"], "duel": {**d["formats"]["duel"], "first_meaning": "the first server"}})
        ctx2 = dict(ctx, decl=d2, fullload={"schema": "eo-fullload/1", "rows": [
            {"task_key": ts["task_key"], "result": "pass", "report": "test"}]})
        ts2, gaps2 = spec.build(ctx2)
        self.assertEqual(ts2["slots"]["first"]["meaning"], "the first server")
        self.assertNotIn("slots.first.meaning", paths(gaps2))
        self.assertNotIn("integrity.tolerance", paths(gaps2))
        self.assertEqual(spec.validate(ts2, gaps2)[0], [])
        failed = dict(ctx, fullload={"schema": "eo-fullload/1", "rows": [
            {"task_key": ts["task_key"], "result": "fail", "report": "test"}]})
        self.assertIn("integrity.tolerance", paths(spec.build(failed)[1]))
        _, _, _, solo, sgaps = built("drone-racing-engineer-standard", "drone")
        self.assertNotIn("slots.first.meaning", paths(sgaps))               # one entrant side, no platform side
        self.assertEqual(solo["slots"]["first"]["choices"], ["A"])
        # 11-03: the per-container memory split is a declaration; a vision format (SSL) has no camera gap
        _, _, _, _, ssl = built("soccer_ssl-duel-engineer-standard", "soccer_ssl")
        self.assertNotIn("sensors.cameras", paths(ssl))
        self.assertNotIn("seat_resources.memory", paths(ssl))
        self.assertIn("seat_resources.memory", [x["path"] for x in spec.gap_list(ssl)[1]])

    def test_format_rule_keys(self):
        """[formats.<f>] rule_keys picks that format's [spec] rule texts for the instruction's Rules bullets."""
        d = {"formats": {"a": {"seats": ["A"]}, "b": {"seats": ["A"], "rule_keys": ["b_rules"]}},
             "spec": {"rules": "Format a scores points.", "b_rules": "Format b scores metres."}}
        ts = {"termination": {"rule": {"text": "You play alone."}}}
        self.assertEqual(rules.rule_bullets(d, {"format": "a"}, ts), ["Format a scores points."])
        self.assertEqual(rules.rule_bullets(d, {"format": "b"}, ts), ["Format b scores metres."])

    def test_solo_open_objective(self):
        """A solo format with objective = "maximize" states the open objective and never its success line."""
        slots = {"sides": [{"kind": "entrant", "seats": [{"id": "A"}]}]}
        d = {"formats": {"f": {"opponent": False, "success": {"score_at_least": 70}}}}
        self.assertIn("at least 70", spec.termination_text(d, "f", slots))
        d["formats"]["f"]["objective"] = "maximize"
        txt = spec.termination_text(d, "f", slots)
        self.assertNotIn("70", txt)
        self.assertIn("maximize your total score; there is no target to stop at", txt)

    def test_official_level_seed_cell(self):
        """A format with several levels declares the level its official board plays (sport.toml
        [formats.<f>] official_level): the Task's seed cell is that level's sub-cell (its hidden references carry the
        level to the Run) and the lock commits to that sub-cell's count; without it the whole cell; a level the
        format does not have is refused."""
        from framework.task import lock  # noqa: PLC0415
        d = copy.deepcopy(sportlib.decl("drone"))
        d["formats"]["racing"].pop("official_level", None)       # the sport's own declaration aside
        tid = "drone-racing-engineer-standard"
        t = dict(dict(g.tasks_of("drone"))[tid])
        self.assertEqual(g.seed_cell(d, t), "racing")
        d2 = copy.deepcopy(d)
        d2["formats"]["racing"]["official_level"] = 2
        self.assertEqual(g.seed_cell(d2, t), "racing/L2")
        ts, _ = spec.build(g.task_context(d2, t, tid))
        self.assertEqual(ts["seeds"]["cell"], "racing/L2")
        sp = lock.seed_pool(d2, ts["seeds"]["cell"])
        self.assertEqual(sp["commitment"]["count"], int(d2["official"]["hidden_seeds"]["counts"]["racing/L2"]))
        for bad in (4, "2", True):
            d2["formats"]["racing"]["official_level"] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                g.seed_cell(d2, t)

    def test_ranking_points_declared(self):
        """A ranking Task's scoring.points is the sport's points table per place (sport.toml
        [formats.<f>] points); without one it is null and a gap; a table of the wrong length, not monotonic or constant
        is refused; validate() refuses points on a non-ranking Task."""
        def paths(gs):
            return [x["path"] for x in spec.gap_list(gs)[0]]
        _, _, ctx, _, _ = built("drone-heat-athlete-standard", "drone")      # three sides: a ranking
        d = ctx["decl"]
        undeclared = {k: v for k, v in d["formats"]["heat"].items() if k != "points"}
        ts0, gaps0 = spec.build(dict(ctx, decl=dict(d, formats={**d["formats"], "heat": undeclared})))
        self.assertEqual(ts0["scoring"]["result"], "ranking")
        self.assertIsNone(ts0["scoring"]["points"])
        self.assertIn("scoring.points", paths(gaps0))
        declared = dict(d, formats={**d["formats"], "heat": {**undeclared, "points": [1, 2, 3]}})
        ts, gaps = spec.build(dict(ctx, decl=declared))
        self.assertEqual(ts["scoring"]["points"], [1, 2, 3])
        self.assertNotIn("scoring.points", paths(gaps))
        self.assertEqual(spec.validate(ts, gaps)[0], [])
        for bad in ([1, 2], [1, 3, 2], [2, 2, 2], "1-2-3", [1, True, 3]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                spec.build(dict(ctx, decl=dict(d, formats={**d["formats"], "heat": {**undeclared, "points": bad}})))
        self.assertEqual(spec.points_of(dict(d, formats={"race": {"points": [25, 18, 15, 12]}}), "race", 4),
                         [25, 18, 15, 12])                              # descending: more points first
        _, _, _, duel, dgaps = built("drone-duel-athlete-standard", "drone")
        self.assertIsNone(duel["scoring"]["points"])                    # a winner Task has no points table
        wrong = copy.deepcopy(duel)
        wrong["scoring"]["points"] = [1, 2]
        self.assertTrue(any("scoring.points" in e for e in spec.validate(wrong, dgaps)[0]))

    def test_solo_result_text(self):
        """A solo format's result_text says what its score is, before the success line; without one the text is the
        generic sentence."""
        slots = {"sides": [{"kind": "entrant", "seats": [{"id": "A"}]}]}
        d = {"formats": {"f": {"opponent": False, "success": {"score_at_least": 1}}}}
        plain = spec.termination_text(d, "f", slots)
        self.assertEqual(plain, "You play alone; success is a valid, complete match with a score of at least 1.")
        d["formats"]["f"]["result_text"] = "your score is your best round's progress."
        self.assertEqual(spec.termination_text(d, "f", slots),
                         "You play alone; your score is your best round's progress; success is a valid, complete "
                         "match with a score of at least 1.")

    def test_slots_platform_and_teams(self):
        _, _, _, ts, _ = built(BED_HIGH)
        sides = ts["slots"]["sides"]
        self.assertEqual([(s["id"], s["kind"]) for s in sides], [("A", "entrant"), ("B", "platform")])
        self.assertEqual(sides[1]["controller"], {"ref": "opponent", "kind": "scripted",       # badminton-g1-13:
                                                  "params": {"levels": ["L1", "L2", "L3"]}})  # three levels
        self.assertEqual((ts["format"], ts["scoring"]["result"]), ("match", "winner"))
        _, _, _, ts, _ = built("curling_g1-match-engineer-standard", "curling_g1")         # a level ladder
        self.assertEqual(ts["slots"]["sides"][1]["controller"]["params"]["levels"], ["L1", "L2", "L3"])
        _, _, _, ts, _ = built("soccer_hsl-team-athlete-standard", "soccer_hsl")
        self.assertEqual(ts["format"], "team")
        self.assertEqual([len(s["robots"]) for s in ts["slots"]["sides"]], [3, 3])
        _, _, _, ts, _ = built("beachvolleyball-duel-engineer-standard", "beachvolleyball")
        self.assertEqual([[len(x["robots"]) for x in s["seats"]] for s in ts["slots"]["sides"]], [[2], [2]])
        _, _, _, ts, gaps = built("racing_full-race-engineer-standard", "racing_full")
        self.assertEqual((ts["format"], ts["scoring"]["result"], len(ts["slots"]["sides"])), ("multi", "ranking", 6))
        self.assertEqual(spec.validate(ts, gaps)[0], [])

    def test_track_declared(self):
        """Decided 10-21 (fwspec decision 5): every Task declares its track; the sport's [tracks] table is the one
        mapping from a track to the plugin's action level; a single-action-layer sport is assigned by definition."""
        _, _, _, ts, gaps = built(BED_HIGH)
        self.assertEqual((ts["track"], ts["action_layer"]), ("athlete", "skill"))
        self.assertNotIn("track", [x["path"] for x in gaps])
        _, _, _, ts, _ = built(BED_HIGH, track="engineer", action_level="low")
        self.assertEqual((ts["track"], ts["action_layer"]), ("engineer", "joint"))
        for bad in ({"track": "coach"}, {"track": None}, {"track": "engineer"}):      # unknown, undeclared, and a
            with self.assertRaises(ValueError):                                       # level its track does not map to
                built(BED_HIGH, **bad)
        decided = {"basketball3x3": "engineer", "racing_full": "engineer", "billiards_g1": "engineer"}
        for sport, want in decided.items():
            d = sportlib.decl(sport)
            self.assertEqual(d["tracks"], {want: d["modes"]["action_levels"][0]}, sport)
            for tid, t in g.tasks_of(sport):
                self.assertEqual((t.get("track"), g.track(d, t)), (want, want), tid)
        for sport in sportlib.names():                # every task of every sport declares its track
            d = sportlib.decl(sport)
            for tid, t in g.tasks_of(sport):
                self.assertIn(t.get("track"), ("athlete", "engineer"), tid)
                self.assertEqual(t.get("action_level", "high"), d["tracks"][t["track"]], tid)

    def test_validate_catches(self):
        _, _, _, ts, gaps = built()
        bad = copy.deepcopy(ts)
        bad["format"] = "team"
        bad["action_layer"] = "skill"
        bad["timing"]["period_s"] = 0.2
        errs, _ = spec.validate(bad, gaps)
        self.assertEqual(len(errs), 3, errs)
        bad = copy.deepcopy(ts)
        bad["slots"]["sides"][0]["seats"][0]["robots"] = ["r2"]
        self.assertTrue(spec.validate(bad, gaps)[0])

    def test_task_key(self):
        self.assertEqual(spec.task_key("racing_full", "time_trial", "athlete"), "racing-full-time-trial-athlete")
        self.assertEqual(spec.task_key("badminton_g1", "duel", "engineer", "persistent"),
                         "badminton-g1-duel-engineer-persistent")

    def test_turn_based(self):
        _, _, _, ts, gaps = built("curling_g1-duel-engineer-standard", "curling_g1")
        self.assertEqual((ts["timing"]["control_dt_s"], ts["timing"]["clock_s"], ts["action"]["batch"]),
                         (None, 3600.0, False))
        self.assertEqual(spec.validate(ts, gaps)[0], [])

    def test_turn_based_integrity_model_access_only(self):
        """A turn-based Task keeps only model access lost (the default max(300 s, 5 %)); its timing items
        are recorded as n/a (never blank) and integrity.tolerance is declared by that rule, with or without a
        full-load row (a failed one included); a realtime Task keeps the numbers and the gap until its row passes."""
        _, _, ctx, ts, gaps = built("curling_g1-duel-engineer-standard", "curling_g1")
        tol = ts["integrity"]["tolerance"]
        self.assertEqual({k: tol[k] for k in spec.TIMING_TOLERANCES}, {k: "n/a" for k in spec.TIMING_TOLERANCES})
        self.assertEqual(tol["model_access_lost"], {"min_s": 300, "match_fraction": 0.05,
                                                    "prep_giveback_max_s": 600})
        gap, declared = spec.gap_list(gaps)
        self.assertNotIn("integrity.tolerance", [x["path"] for x in gap])
        rule = [x for x in declared if x["path"] == "integrity.tolerance"]
        self.assertEqual(len(rule), 1)
        self.assertIn("turn-based", rule[0]["declared"])
        failed = dict(ctx, fullload={"schema": "eo-fullload/1", "rows": [
            {"task_key": ts["task_key"], "result": "fail", "report": "test"}]})
        self.assertNotIn("integrity.tolerance", [x["path"] for x in spec.gap_list(spec.build(failed)[1])[0]])
        self.assertEqual(spec.validate(ts, gaps)[0], [])
        _, _, _, rts, rgaps = built_bare()                                  # realtime: the numbers, still a gap
        self.assertEqual(rts["integrity"]["tolerance"]["world_lag_p99_s"], 0.5)
        self.assertIn("integrity.tolerance", [x["path"] for x in spec.gap_list(rgaps)[0]])


class Instruction(unittest.TestCase):
    def test_eight_chapters_and_numbers(self):
        d, t, ctx, ts, _ = built()
        text = instruction.render(ts, d, t, ctx)
        heads = [x for x in text.splitlines() if x.startswith("## ")]
        self.assertEqual(heads, list(instruction.CHAPTERS))
        for s in ("1/1 of real speed", "Control step: 10 ms", "up to 300 s", "After every point",
                  "two cameras (`head_left`, `head_right`), four frames 60 ms apart each, 480×360",
                  "16 vCPUs (hardware threads) in one L3 cache domain, 32 GB of memory and one GPU",
                  "`/opt/practice`", "You are encouraged to study your opponent", "`game rules`", "`game resign`",
                  "/app/output/", "There is no internet", "`pkill -f`", "why the point went as it did",
                  instruction.ADHOC_RULES, instruction.ADHOC_SETUP):
            self.assertIn(s, text)
        for s in ("low-level", "high-level", "Claude", "Codex", "/tests/", "natural", "gait", "NPC"):
            self.assertNotIn(s, text)
        self.assertEqual(prompt_lint.lint(text, ts, d, t, ctx), [])
        d, t, ctx, ts, _ = built("badminton_g1-duel-athlete-standard")         # the Athlete duel: slowed down, no GPU
        text = instruction.render(ts, d, t, ctx)
        for s in ("1/20 of real speed", "Control step: 10 ms of game time (0.2 s of real time)",
                  "16 GB of memory and no GPU"):
            self.assertIn(s, text)
        self.assertEqual(prompt_lint.lint(text, ts, d, t, ctx), [])

    def test_one_unit_realtime_match_has_no_review_window(self):
        """A realtime match of one unit (racing_full's race: the whole race is the unit) never freezes for a review:
        its instruction says so and names no review window, and the lint expects exactly that."""
        d, t, ctx, ts, _ = built()
        one = dict(ts, termination=dict(ts.get("termination") or {}, max_units=1))
        text = instruction.render(one, d, t, ctx)
        self.assertIn("the world never freezes for a review during it", text)
        game_time = [x for x in text.splitlines() if x.startswith("- `game time`")]
        self.assertTrue(game_time and "review window" not in game_time[0], game_time)
        self.assertIn("(preparation and play)", text)
        self.assertEqual(prompt_lint.lint(text, one, d, t, ctx), [])
        self.assertIn("After every point", instruction.render(ts, d, t, ctx))       # several units: unchanged

    def test_fresh_and_persistent(self):
        d, t, ctx, ts, _ = built()
        fresh = instruction.render(ts, d, t, ctx)
        pers = instruction.render(dict(ts, continuity="persistent", seat_resources=dict(ts["seat_resources"],
                                                                                         disk="20GiB")), d, t, ctx)
        self.assertIn("starts from a clean seat", fresh)
        self.assertIn("This is a persistent series", pers)
        self.assertIn("up to 20 GB", pers)
        # mechanism C: from match 2, what the seat has and what is asked; never how
        self.assertIn("From your second match on, you start with your earlier matches of the series: the previous "
                      "one in `/app/series/prev/` and every one in `/app/series/library/`", pers)
        self.assertIn("a broadcast video of the whole match from the spectators' camera (`video.mp4`), the referee's "
                      "event log (`events.jsonl`)", pers)                      # no recording
        self.assertNotIn("replay", pers)
        self.assertIn("the `DIAGNOSIS.md` you wrote at the end of the previous match and the code, weights and notes "
                      "you carried over", pers)
        self.assertIn("You are asked to review your previous match, check your diagnosis against its video and "
                      "records, decide what to improve, and verify each improvement", pers)
        self.assertNotIn("How you do it is up to you.", pers)
        self.assertIn("before you field it. The practice player is a strong program; losing to it does not by itself "
                      "show that a change is worse. What counts as an improvement, and what you compare against, is up "
                      "to you.", pers)
        self.assertIn("gives two post-match steps", pers)
        for x in ("DIAGNOSIS", "/app/series/prev", "two post-match steps"):
            self.assertNotIn(x, fresh)

    def test_persistent_preparation_names_the_tools_the_task_has(self):
        """Mechanism C's tool list follows the Task: practice, short scenes (/set), the seat's own programs (self)."""
        ctx = {"pkg_open": True, "sidecar_opponents": ["none", "practice_player", "self"],
               "decl": {"devworld": {"set": True}}}
        self.assertEqual(instruction.verify_where(ctx, True),
                         " in practice, or in short scenes you set up, or against your own programs")
        self.assertEqual(instruction.verify_where({"sidecar_opponents": ["none"]}, True), " in practice")
        self.assertEqual(instruction.verify_where({}, True), "")
        for ts_dir in sorted(p for p in (REPO / "tasks").glob("*-persistent-*") if "__" not in p.name) + \
                sorted((REPO / "build" / "tasks").glob("*-athlete-persistent-*")):     # Athlete: written on demand
            md = (ts_dir / "instruction.md").read_text()
            self.assertIn("From your second match on, you start with", md, ts_dir)
            self.assertIn("You are asked to review your previous match", md, ts_dir)
            self.assertIn("What counts as an improvement, and what you compare against, is up to you.", md, ts_dir)
            ts = json.loads((ts_dir / "taskspec.json").read_text())
            seats = sum(len(s["seats"]) for s in ts["slots"]["sides"] if s["kind"] == "entrant")
            self.assertEqual("- Preparation ends when" in md, seats > 1, ts_dir)   # duel: when both have started
            tid = ts_dir.name                     # the improvement line as the generator writes it for this Task
            sport = tid.split("-", 1)[0]          # (its practice player clause only where practice offers one)
            ctx = g.task_context(sportlib.decl(sport), dict(dict(g.tasks_of(sport))[tid]), tid)
            self.assertIn(instruction.improvement_line(ctx), md, ts_dir)

    def test_persistent_improvement_line(self):
        """PERSISTBRIEF (option B): the practice player clause only where practice offers it."""
        tail = "What counts as an improvement, and what you compare against, is up to you."
        pp = "The practice player is a strong program; losing to it does not by itself show that a change is worse. "
        self.assertEqual(instruction.improvement_line({"pkg_open": True, "sandbox_opponents": ["practice_player"]}),
                         pp + tail)
        self.assertEqual(instruction.improvement_line({"sidecar_opponents": ["none", "practice_player"]}), pp + tail)
        self.assertEqual(instruction.improvement_line({"sidecar_opponents": ["none", "self"]}), tail)
        self.assertEqual(instruction.improvement_line({"sandbox_opponents": ["practice_player"]}), tail)  # not open
        self.assertEqual(instruction.improvement_line({}), tail)

    def test_compose(self):
        d, t, ctx, ts, _ = built()
        text = instruction.render(ts, d, t, ctx)
        self.assertEqual(instruction.compose(text, None), text)
        out = instruction.compose(text, {"rules": ["R1."], "setup": ["S1.", "S2."]})
        self.assertNotIn(instruction.ADHOC_RULES, out)
        self.assertIn("- R1.", out)
        self.assertIn("- S1.\n- S2.", out)
        with self.assertRaises(ValueError):
            instruction.compose("no marks", {"rules": ["x"], "setup": ["y"]})

    def test_opponent_categories(self):
        _, _, _, ts, _ = built(BED_HIGH)
        self.assertTrue(instruction.opponent_kind(ts).startswith("a scripted player built into the world"))
        _, _, _, ts, _ = built("drone-racing-athlete-standard", "drone")       # alone on the course
        self.assertIsNone(instruction.opponent_kind(ts))
        _, _, _, ts, _ = built("soccer_hsl-team-athlete-standard", "soccer_hsl")  # a team format: one seat
        self.assertEqual(instruction.opponent_kind(ts), "a team of three AI agents, one per robot")    # per player

    def test_seat_gpu_and_cpu_text(self):
        """Chapter 5 states the vCPU unit and the official seat GPU (half an RTX PRO 6000, its equivalence)."""
        g = spec.gpu_slice()
        self.assertEqual((g["model"], g["mig_profile"], g["memory"]), ("NVIDIA RTX PRO 6000 Blackwell", "2g.48gb+gfx", "48GB"))
        self.assertEqual(instruction.gpu_text(g), "Your GPU is half an NVIDIA RTX PRO 6000 Blackwell: one MIG 2g.48gb+gfx "
                         "instance with 48 GB of GPU memory, about 1.1 × an RTX 4090.")
        self.assertEqual(instruction.cpu_text(4), "4 vCPUs (hardware threads)")
        self.assertEqual(instruction.cpu_text(16, True), "16 vCPUs (hardware threads) in one L3 cache domain")

    def test_live_note_is_rendered_and_linted(self):
        """A sport's [timing] live_note (a realtime task's facts line on the live loop, e.g. the seat's request limit)
        is one bullet of the control chapter, and the lint takes its numbers as the Task's own: the line lints clean,
        a number changed in it does not."""
        d, t, ctx, ts, _ = built()
        dd = copy.deepcopy(d)
        note = "Request limit: your seat may make at most 135 requests a second; more are refused (HTTP 429)."
        dd.setdefault("timing", {})["live_note"] = note
        text = instruction.render(ts, dd, t, ctx)
        self.assertIn("- " + note, text)
        self.assertNotIn(note, instruction.render(ts, d, t, ctx))
        self.assertEqual(prompt_lint.lint(text, ts, dd, t, ctx), [])
        self.assertTrue(prompt_lint.lint(text.replace("at most 135", "at most 136"), ts, dd, t, ctx))

    def test_lint_catches(self):
        """The lint fails a stale number, a wrong command or path, a model name, gait wording, a GPU
        line without a GPU and a missing ad-hoc line."""
        d, t, ctx, ts, _ = built()
        text = instruction.render(ts, d, t, ctx)
        lint = lambda x: prompt_lint.lint(x, ts, d, t, ctx)       # noqa: E731
        for bad in (text.replace("up to 300 s", "up to 600 s"), text.replace("`game ready", "`game practice help` `game ready", 1),
                    text.replace("`/app/output/`", "`/opt/secret/`"), text + "\nAsk Claude.",
                    text + "\nA gait score counts.", text.replace(instruction.ADHOC_SETUP, "x")):
            self.assertTrue(lint(bad), bad[-200:])
        d, t, ctx, ts, _ = built(BED_HIGH)                                 # an Athlete seat has no GPU
        text = instruction.render(ts, d, t, ctx)
        self.assertEqual(prompt_lint.lint(text, ts, d, t, ctx), [])
        self.assertTrue(prompt_lint.lint(text.replace("There is no internet", "Make full use of your resources, "
                                                      "including your GPU. There is no internet"), ts, d, t, ctx))

    def test_short_scene_hint(self):
        """A practice world that takes /set ([devworld] set) gets the short-scene line, naming
        `game practice set`, what /set places ([devworld] set_scene) and whom it works against ([devworld]
        set_opponents); without set, no line. The lint accepts `game practice set` only."""
        hint = "set up a short scene with `game practice set`"
        d, t, ctx, ts, _ = built()                              # the test bed's duel: a serve of a kind, no opponent
        text = instruction.render(ts, d, t, ctx)
        self.assertIn(hint, text)
        self.assertIn("the opponent's serve of a kind (high, flick, drive, short)", text)
        self.assertIn("in a world without an opponent; then play it for a few seconds", text)
        self.assertEqual(prompt_lint.lint(text, ts, d, t, ctx), [])
        self.assertTrue(prompt_lint.lint(text.replace("`game practice set`", "`game practice new`", 1), ts, d, t, ctx))
        d2 = copy.deepcopy(d)
        d2["devworld"]["set_opponents"] = ["practice_player_x"]   # works with none of this task's opponents: no line
        self.assertNotIn(hint, instruction.render(ts, d2, t, dict(ctx, decl=d2)))
        del d2["devworld"]["set"]
        self.assertNotIn("short scene", instruction.render(ts, d2, t, dict(ctx, decl=d2)))
        del d2["devworld"]["set_opponents"]
        d2["devworld"]["set"] = "x"
        text = instruction.render(ts, d2, t, dict(ctx, decl=d2))
        self.assertIn("against any of the practice opponents; then play it for a few seconds", text)

    def test_body_facts(self):
        from framework.task import bodyfacts
        names = ["aahead_yaw_joint", "aahead_pitch_joint"] + [f"{s}_{j}_joint" for s in ("left", "right") for j in
                                                              ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw")] + \
            ["waist_yaw_joint"] + [f"{s}_{j}_joint" for s in ("left", "right") for j in
                                   ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")]
        self.assertEqual(bodyfacts.joint_text(names), "23 actuated joints (head 2, arms 2 × 4, waist 1, legs 2 × 6)")
        self.assertEqual(bodyfacts.joint_text(["joint1", "joint2"]), "2 actuated joints")
        self.assertTrue(bodyfacts.legged("unitree_g1"))
        self.assertFalse(bodyfacts.legged("franka_panda"))


class Followups1030(unittest.TestCase):
    """The follow-ups of 10-30 (design review): each new sentence only where it applies."""

    MODEL = """<mujoco><worldbody><body name="trunk"><freejoint name="root"/>
      <body name="head_yaw_link"><joint name="head_yaw_joint" axis="0 0 1"/>
        <body name="head_pitch_link"><joint name="head_pitch_joint" axis="0 1 0"/><camera name="eye"/></body></body>
      <body name="left_hip_link"><joint name="left_hip_joint"/></body></body>
      <body name="post"><camera name="fixed"/></body></worldbody>
      <actuator><position joint="head_yaw_joint"/><position joint="head_pitch_joint"/><position joint="left_hip_joint"/>
      </actuator></mujoco>"""

    def test_camera_joints(self):
        from framework.task import bodyfacts
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "robot_only.xml"
            f.write_text(self.MODEL)
            self.assertEqual(bodyfacts.camera_joints(f), {"eye": ["head_yaw_joint", "head_pitch_joint"], "fixed": []})
            f.write_text(self.MODEL.replace('<position joint="head_yaw_joint"/>', ""))   # an unactuated joint
            self.assertEqual(bodyfacts.camera_joints(f)["eye"], ["head_pitch_joint"])

    def test_camera_line_only_for_the_engineer_with_a_declared_moving_camera(self):
        d, t, ctx, ts, _ = built()                       # the test bed: no robot camera declared
        self.assertNotIn("change the view", instruction.render(ts, d, t, ctx))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "robot_only.xml"
            f.write_text(self.MODEL)
            dd = dict(d, observation=dict(d.get("observation") or {}, robot_camera="eye"))
            cx = dict(ctx, decl=dd, robot_model_src=str(f))
            text = instruction.render(ts, dd, t, cx)
            self.assertIn("camera is in its head and moves with the head: the head joints (`head_yaw_joint`, "
                          "`head_pitch_joint`) are yours to command", text)
            self.assertEqual([x for x in prompt_lint.lint(text, ts, dd, t, cx) if "camera" in x], [])
            self.assertTrue(prompt_lint.lint(text.replace("`head_yaw_joint`, ", ""), ts, dd, t, cx))
            dd2 = dict(dd, observation=dict(dd["observation"], robot_camera="fixed"))   # a camera nothing moves
            self.assertNotIn("change the view", instruction.render(ts, dd2, t, dict(cx, decl=dd2)))
            ad, at, actx, ats, _ = built(BED_HIGH)        # the Athlete's skills hold the head: no line
            actx = dict(actx, decl=dict(ad, observation={"robot_camera": "eye"}), robot_model_src=str(f))
            self.assertNotIn("change the view", instruction.render(ats, actx["decl"], at, actx))
            sk = (actx.get("skills") or [None])[0]          # a declared camera skill (soccer_hsl `look`): one line
            if sk:
                cdecl = dict(ad, observation={"robot_camera": "eye", "camera_skill": sk})
                cctx = dict(actx, decl=cdecl)
                text = instruction.render(ats, cdecl, at, cctx)
                self.assertIn(f"the `{sk}` skill aims it", text)
                self.assertEqual([x for x in prompt_lint.lint(text, ats, cdecl, at, cctx) if "camera" in x], [])
                self.assertTrue([x for x in prompt_lint.lint(text.replace(f"the `{sk}` skill", "a skill"), ats, cdecl,
                                                             at, cctx) if "camera" in x])
                nctx = dict(cctx, decl=dict(cdecl, observation={"robot_camera": "eye", "camera_skill": "nosuch"}))
                self.assertNotIn("change the view", instruction.render(ats, nctx["decl"], at, nctx))

    def test_engineer_commands_come_from_game_spec(self):
        d, t, ctx, ts, _ = built()
        text = instruction.render(ts, d, t, ctx)
        self.assertIn("commands: `plan`, `toss`, `stance` and `service` (`game spec` gives each command's fields, units "
                      "and the joint order)", text)      # the action layer's schema order (plugin facts since 0e708c9eb)
        lint = prompt_lint.lint(text.replace("`stance` and `service`", "`stance` and `joints`"), ts, d, t, ctx)
        self.assertTrue([x for x in lint if "Engineer commands" in x], lint)
        cx = dict(ctx, actions=[])                       # no probed action types: the pointer only
        self.assertIn("commands (`game spec` lists them with their fields, units and the joint order)",
                      instruction.render(ts, d, t, cx))

    def test_athlete_skills_are_the_available_ones(self):
        d, t, ctx, ts, _ = built(BED_HIGH)
        sk = list(ctx["skills"])
        cx = dict(ctx, skills_available=[{"path": "robot.x", "available": [], "among": [sk[-1]]}])
        text = instruction.render(ts, d, t, cx)
        self.assertIn(f"- Not enabled in this match: `{sk[-1]}`", text)
        self.assertNotIn(f"`{sk[-1]}`", [x for x in text.splitlines() if x.startswith("- You are the Athlete")][0])
        self.assertEqual(prompt_lint.lint(text, ts, d, t, cx), [])
        self.assertTrue(prompt_lint.lint(instruction.render(ts, d, t, ctx), ts, d, t, cx))   # an off skill listed

    def test_high_frequency_line(self):
        d, t, ctx, ts, _ = built()
        text = instruction.render(ts, d, t, ctx)
        line = [x for x in text.splitlines() if x.startswith("- High-frequency control:")][0]
        self.assertIn("`ro_client`", line)
        self.assertIn(defaults.get("seat.client_doc"), line)
        self.assertIn("one command in flight per robot", line)
        self.assertNotIn("batch", line)                 # one robot
        self.assertIn(f"one call takes about {defaults.get('seat.game_call_ms'):g} ms of real time, and a shell loop "
                      f"of `game` calls reaches about {defaults.get('seat.game_loop_calls_per_s'):g} calls per second",
                      line)                         # the measured figures (#471) from config
        old = instruction.GAME_CALL_MS
        try:
            instruction.GAME_CALL_MS = 123.0              # a measured figure from config
            text2 = instruction.render(ts, d, t, ctx)
            self.assertIn("one call takes about 123 ms of real time", text2)
            self.assertEqual(prompt_lint.lint(text2, ts, d, t, ctx), [])
            self.assertTrue(prompt_lint.lint(text2.replace("about 123 ms", "about 12 ms"), ts, d, t, ctx))
        finally:
            instruction.GAME_CALL_MS = old
        d, t, ctx, ts, _ = built("curling_g1-duel-engineer-standard", "curling_g1")
        self.assertNotIn("High-frequency control", instruction.render(ts, d, t, ctx))   # turn-based

    def test_toolkit_categories(self):
        cats = instruction.tool_categories(
            ["joint_interface", "robot_model_t1", "robot_sim", "motor_model", "platform_pd", "robot_limits_t1",
             "gpu_twin", "gpu_training_env", "walking_skill_weights_t1", "falcon_license", "arbiter"],
            {"joint_interface": "interface"})
        self.assertEqual([c for c, _ in cats], ["model", "sim", "actuator", "learned", "gpu", "other"])
        self.assertIn("a simulator of your robot with the match's execution chain", [x for _, x in cats])
        d, t, ctx, ts, _ = built()
        text = instruction.render(ts, d, t, ctx)
        self.assertIn("- Provided toolkit: the joint interface; robot models; a simulator of your robot with the match's "
                      "execution chain; a GPU training kit. The full list is in `/opt/robot/toolkit.toml`.", text)
        self.assertEqual(prompt_lint.lint(text, ts, d, t, ctx), [])
        self.assertTrue(prompt_lint.lint(text.replace("a GPU training kit.", "a GPU training kit; ik_library."),
                                         ts, d, t, ctx))

    def test_goal_sentence_and_opponent_once(self):
        self.assertEqual(instruction.robots_plural("a Booster T1 (23 DoF)", 3), "three Booster T1 robots (23 DoF each)")
        self.assertEqual(instruction.robots_plural("a RoboCup SSL robot (after TIGERs Mannheim v2020)", 11),
                         "11 RoboCup SSL robots (after TIGERs Mannheim v2020)")
        self.assertEqual(instruction.robots_plural("a legged humanoid (Unitree G1, 29 DOF)", 2),
                         "two legged humanoids (Unitree G1, 29 DOF)")
        d, t, ctx, ts, _ = built(BED_HIGH)
        text = instruction.render(ts, d, t, ctx)
        self.assertIn("You control a legged humanoid (Unitree G1, 29 DOF) in a Robot badminton (Unitree G1) match "
                      "from seat `A`.", text)
        self.assertEqual(text.count(instruction.opponent_kind(ts)), 1)

    def test_learned_skills_ban_stays_off(self):
        d, t, ctx, ts, _ = built()
        dd = copy.deepcopy(d)
        dd["modes"]["low"]["learned_skills"] = {"what": "the ball skills", "where": "/opt/practice/skills"}
        text = instruction.render(ts, dd, t, dict(ctx, decl=dd))
        self.assertTrue([x for x in prompt_lint.lint(text, ts, dd, t, dict(ctx, decl=dd)) if "learned-skills" in x])


class Rules(unittest.TestCase):
    def test_format_decl_gives_the_format_its_order(self):
        """rules.format_decl (racing_full race, core 0.5.31): a format's own tiebreaks_order / tiebreaks_text reach
        that format's texts; every other format keeps the sport's [tiebreaks]."""
        decl = {"sport": {"name": "fixture"}, "tiebreaks": {"order": ["pass"], "text": "the attacker wins with a pass"},
                "formats": {"duel": {"seats": ["A", "B"]},
                            "race": {"seats": ["A", "B", "C"], "tiebreaks_order": ["points", "last_race", "count_back"],
                                     "tiebreaks_text": "the classification decides every place"}}}
        r = rules.format_decl(decl, "race")
        self.assertEqual(r["tiebreaks"]["order"], ["points", "last_race", "count_back"])
        self.assertEqual(r["tiebreaks"]["text"], "the classification decides every place")
        self.assertEqual(rules.format_decl(decl, "duel")["tiebreaks"]["order"], ["pass"])
        plain = {"formats": {"x": {}}}
        self.assertIs(rules.format_decl(plain, "x"), plain)                  # a sport without format rules: itself

    def test_test_bed_rules(self):
        d, t, _, ts, _ = built()
        b = rules.rule_bullets(d, t, ts)
        self.assertTrue(4 <= len(b) <= rules.MAX_BULLETS, b)
        md = rules.rules_md(d, t, ts)
        for dv in d["deviations"]:
            self.assertIn(f"| {dv['id']} |", md)
        self.assertIn("BWF Laws of Badminton", md)
        self.assertEqual(rules.unit_noun(d), "point")


class Release(unittest.TestCase):
    def test_digest_and_registry(self):
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            full = g.write_task(BED, BED_LOW, t, Path(tmp) / "full")          # the test bed declares everything:
            self.assertEqual(release.freeze(full, registry=Path(tmp) / "reg0", now="2026-10-20T00:00:00Z")["status"],
                             "frozen")                                       # no gap, it freezes
        with tempfile.TemporaryDirectory() as tmp, bare_sport():
            out = g.write_task(BED, BED_LOW, t, Path(tmp) / "a")
            rec = json.loads((out / "release.json").read_text())
            self.assertEqual(release.task_release(out)["release"], rec["release"])
            again = g.write_task(BED, BED_LOW, t, Path(tmp) / "b")          # the same sources: the same release
            self.assertEqual(json.loads((again / "release.json").read_text()), rec)
            self.assertEqual(g.same_tree(out, again), [])
            reg = Path(tmp) / "registry"
            with self.assertRaises(release.ReleaseError):               # gaps: no freeze
                release.freeze(out, registry=reg)
            fr = release.freeze(out, registry=reg, allow_gaps=True, now="2026-10-20T00:00:00Z")
            self.assertEqual((fr["status"], fr["release"]), ("frozen", rec["release"]))
            self.assertEqual(release.freeze(out, registry=reg, allow_gaps=True, now="2026-10-20T00:00:00Z"), fr)
            with self.assertRaises(release.ReleaseError):               # never overwritten
                release.freeze(out, registry=reg, allow_gaps=True, now="2026-10-21T00:00:00Z")
            self.assertEqual(release.lookup(rec["release"], reg)["frozen_at"], "2026-10-20T00:00:00Z")

    def test_safety_cap_is_the_worst_case_plus_5_percent(self):
        """sport.toml [termination] bounds give the worst-case legal duration
        (preparation + lead + every unit's review window + the simulated time at the slowdown) and the safety cap
        ceil(1.05 x it); without bounds the cap stays the agent time limit, a gap, and the Task cannot freeze."""
        from framework.task import spec
        tm = {"prepare_s": 1800.0, "review_s": 300.0, "clock_s": None, "agent_timeout_s": 7200.0}
        b = {"max_units": 40, "max_unit_sim_s": 25, "max_sim_s": 1000}
        bound = spec.wall_bound(b, tm, 0.2, 10, True, 1, True)
        self.assertEqual((bound, spec.safety_cap(bound)), (23800.2, 24991.0))      # the spec draft's worked example
        self.assertIsNone(spec.wall_bound({"max_units": None, "max_sim_s": None}, tm, 0.2, 10, True, 1, True))
        turn = {"prepare_s": 600.0, "review_s": None, "clock_s": 3600.0}
        self.assertEqual(spec.wall_bound({"max_platform_s": 900}, turn, 0.2, None, False, 2, True), 8700.2)
        self.assertIsNone(spec.wall_bound({}, turn, 0.2, None, False, 1, True))   # the platform's turns unbounded
        self.assertEqual(spec.termination_bounds({"termination": {"max_units": 40, "max_sim_s": 1000,
                                                                  "duel": {"max_units": 60}}}, "duel"),
                         {"max_units": 60, "max_unit_sim_s": None, "max_sim_s": 1000})
        ts = {"termination": {"wall_bound_s": 23800.2}, "timing": {"wall_cap_s": 24991}}
        self.assertIsNone(release.bounds_problem(ts))
        self.assertIn("ceil(1.05", release.bounds_problem({**ts, "timing": {"wall_cap_s": 24000}}))
        self.assertIn("cannot freeze", release.bounds_problem({"termination": {"wall_bound_s": None}}))
        _, _, _, ts, _ = built()                      # the test bed declares its bounds: the cap is derived
        self.assertIsNotNone(ts["termination"]["wall_bound_s"])
        self.assertEqual(ts["timing"]["wall_cap_s"], spec.safety_cap(ts["termination"]["wall_bound_s"]))
        self.assertIsNone(release.bounds_problem(ts))
        d, t = bed()                                  # a sport without bounds: the agent limit, a gap
        with tempfile.TemporaryDirectory() as tmp, bare_sport():
            out = g.write_task(BED, BED_LOW, t, Path(tmp))
            ts = json.loads((out / "taskspec.json").read_text())
            self.assertIsNone(ts["termination"]["wall_bound_s"])
            self.assertEqual(ts["timing"]["heartbeat"], {"max_stall_s": 30})
            with self.assertRaisesRegex(release.ReleaseError, "termination bounds"):
                release.freeze(out, registry=Path(tmp) / "registry")

    def test_instruction_changes_the_release(self):
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_LOW, t, Path(tmp))
            r1 = release.task_release(out)["release"]
            (out / "instruction.md").write_text((out / "instruction.md").read_text() + " ")
            self.assertNotEqual(r1, release.task_release(out)["release"])


class RuntimeTaskSpec(unittest.TestCase):
    def test_the_sim_can_read_the_v1_taskspec(self):
        """generate.RUNTIME_TASKSPEC = eo-taskspec/1 (once the core reads it): the simulator's taskspec.json is the
        Task's TaskSpec v1, byte for byte, and the package still matches its lock."""
        d, t = bed()
        old = g.RUNTIME_TASKSPEC
        g.RUNTIME_TASKSPEC = "eo-taskspec/1"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = g.write_task(BED, BED_LOW, t, Path(tmp))
                self.assertEqual((out / "environment" / "sim" / "taskspec.json").read_bytes(),
                                 (out / "taskspec.json").read_bytes())
                self.assertTrue(verify.verify_package(out)["ok"])
        finally:
            g.RUNTIME_TASKSPEC = old


class Verify(unittest.TestCase):
    def test_package_matches_and_tampering_shows(self):
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_LOW, t, Path(tmp))
            rep = verify.verify_package(out)
            self.assertTrue(rep["ok"], rep["problems"])
            tool = out / "environment" / "sim" / "core" / "diagnose.py"     # a tool: no new release (3.8)
            tool.write_text(tool.read_text() + "\n# a tool changed\n")
            self.assertTrue(verify.verify_package(out)["ok"])
            core = out / "environment" / "sim" / "core" / "acts.py"
            core.write_text(core.read_text() + "\n# changed\n")
            rep = verify.verify_package(out)
            self.assertFalse(rep["ok"])
            self.assertTrue(any(p.startswith("host_runtime") for p in rep["problems"]), rep["problems"])
            ident = verify.task_identity(out / "tests" / "task")
            self.assertEqual(ident["release"], json.loads((out / "release.json").read_text())["release"])

    def test_images_on_a_host(self):
        lock = {"artifacts": {"official_runtime": {"ref": "ghcr.io/x/y", "digest": "sha256:" + "a" * 64}}}
        self.assertEqual(images.verify_local(lock, inspect=lambda ref: {"Id": ref}), [])
        self.assertTrue(images.verify_local(lock, inspect=lambda ref: None))


class Secrets(unittest.TestCase):
    def test_clean_and_leak(self):
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_LOW, t, Path(tmp))
            self.assertEqual(secretset.scan(out), [])
            # the sidecar mounts the practice tree, never the simulator directory
            mounts = [m.relative_to(out.resolve()).as_posix() for m in secretset.sidecar_mounts(out)]
            # (an Engineer seat: the sidecar's own full tree, practice_world/; the seat's sandbox keeps its toolkit's
            # weights only)
            self.assertEqual(mounts, ["environment/practice_world", "environment/practice_player"])
            leak = out / "environment" / "seat" / "seat_files" / "leak.py"
            shutil.copy2(sportlib.SPORTS / BED / "builtin_players.py", leak)
            df = out / "environment" / "seat" / "Dockerfile"
            df.write_text(df.read_text() + "COPY seat_files/leak.py /opt/leak.py\n")
            hits = secretset.scan(out)
            self.assertEqual(len(hits), 1, hits)
            self.assertIn("builtin_players.py", hits[0])

    def test_seat_runs_unprivileged(self):
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_LOW, t, Path(tmp))
            df = (out / "environment" / "seat" / "Dockerfile").read_text()
            self.assertIn(f"USER {defaults.get('seat.user')}\n", df)
            self.assertLess(df.index("USER "), df.index("import ro_practice"))   # the smoke test as the seat's user
            compose = (out / "environment" / "docker-compose.yaml").read_text()
            pin = images.resolve(d["sport"]["image"])["digest"]
            self.assertIn(f"image: {pin}", compose)
            self.assertNotIn("eai-olympiad:0.1.0\n", compose)
            seat = compose[compose.index("  seat_a:"):compose.index("  seat_b:")]
            self.assertIn('security_opt: ["no-new-privileges:true"]', seat)
            self.assertIn('PRACTICE_OPPONENTS: "none,practice_player,self"', compose)
            # the practice player: its own container on a network shared only with its seat's practice service
            pp = compose[compose.index("  practice_player_a:"):compose.index("  practice_b:")]
            self.assertIn("aliases: [practice-player]", pp)
            self.assertIn("      practice_player_net_a:", pp)
            self.assertNotIn("practice_player_net_a", compose[compose.index("  seat_a:"):compose.index("  seat_b:")])
            self.assertIn(f'user = "{defaults.get("seat.user")}"', (out / "task.toml").read_text())


class PracticePublicOnly(unittest.TestCase):
    """Decided 10-21 (SIDECAR rule 1, amended: public content plus declared non-official black-box practice players); the release
    check (framework/task/practice.py) fails a Task whose practice exposes an official opponent, by name or by the
    content of its files, or whose practice player is not a non-official black box."""

    def test_marked_task_and_what_exposes(self):
        from framework.task import practice
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_LOW, t, Path(tmp))
            ts = json.loads((out / "taskspec.json").read_text())
            self.assertEqual(ts["practice"]["sidecar"]["exposes"], "public_and_practice_player")
            self.assertNotIn("L1", ts["practice"]["sidecar"]["opponents"])
            self.assertIn("practice_player", ts["practice"]["sidecar"]["opponents"])
            # the test bed practises against its practice player, not the official L1: the Task passes, unmarked
            self.assertEqual(practice.violations(out), [])
            self.assertFalse(practice.marked(out))
            # a practice player sidecar that does not say so
            ts2 = copy.deepcopy(ts)
            ts2["practice"]["sidecar"]["exposes"] = "public_only"
            (out / "taskspec.json").write_text(json.dumps(ts2))
            self.assertIn("taskspec practice.sidecar.exposes",
                          [v["where"] for v in practice.violations(out) if v["kind"] == "exposed"])
            (out / "taskspec.json").write_text(json.dumps(ts))
            # by name: an official level in the TaskSpec's sidecar opponents or in the compose's practice opponents
            ts2 = copy.deepcopy(ts)
            ts2["practice"]["sidecar"]["opponents"].append("L1")
            (out / "taskspec.json").write_text(json.dumps(ts2))
            hits = [v for v in practice.violations(out) if v["kind"] == "exposed"]
            self.assertEqual([v["where"] for v in hits], ["taskspec practice.sidecar.opponents"])
            with self.assertRaises(release.ReleaseError) as e:          # exposed: refused even with gaps allowed
                release.freeze(out, registry=Path(tmp) / "registry", allow_gaps=True)
            self.assertIn("practice", str(e.exception))
            ts2["practice"]["sidecar"]["exposes"] = "black_box"
            (out / "taskspec.json").write_text(json.dumps(ts2))
            self.assertIn("taskspec practice.sidecar.exposes",
                          [v["where"] for v in practice.violations(out) if v["kind"] == "exposed"])
            (out / "taskspec.json").write_text(json.dumps(ts))
            cf = out / "environment" / "docker-compose.yaml"
            cf.write_text(cf.read_text().replace('PRACTICE_OPPONENTS: "none,practice_player,self"',
                                                 'PRACTICE_OPPONENTS: "none,self,L2"'))
            hits = [v for v in practice.violations(out) if v["kind"] == "exposed"]
            self.assertTrue(hits and all(v["where"].startswith("compose ") for v in hits), hits)
            cf.write_text(cf.read_text().replace('"none,self,L2"', '"none,practice_player,self"'))
            self.assertEqual(practice.violations(out), [])
            # by digest: an official opponent's file (committed in the lock as private.opponent) in the sidecar's mount
            mount = secretset.sidecar_mounts(out)[0]
            shutil.copy2(sportlib.SPORTS / BED / "opp_serves.json", mount / "renamed.json")
            hits = [v for v in practice.violations(out) if v["kind"] == "exposed"]
            self.assertIn(f"practice sidecar {mount.name}/renamed.json", [v["where"] for v in hits])
            self.assertTrue(all("opp_serves.json" in v["what"] for v in hits), hits)

    def test_practice_player_rule(self):
        """The practice player must be declared non-official, hold no official / reference file and import no official
        module, and never be in the seat image or the practice tree."""
        from framework.task import practice
        d = sportlib.decl(BED)
        self.assertEqual(practice.practice_player_problems(BED, d), [])
        bad = copy.deepcopy(d)
        bad["devworld"]["practice_player"]["official"] = True
        self.assertTrue(any("official = false" in x for x in practice.practice_player_problems(BED, bad)))
        bad = copy.deepcopy(d)
        bad["devworld"]["practice_player"]["name"] = "L1"                    # name and directory are the framework's
        self.assertTrue(any("in every sport" in x for x in practice.practice_player_problems(BED, bad)))
        bad = copy.deepcopy(d)
        bad["devworld"]["npc"] = bad["devworld"].pop("practice_player")         # the old key (renamed 10-30)
        self.assertTrue(any("renamed" in x for x in practice.practice_player_problems(BED, bad)))
        probs = practice.practice_player_problems(BED, d, root=".")             # the reference player: a secret
        self.assertTrue(any("builtin_players.py (reference_player)" in x for x in probs), probs)
        probs = practice.practice_player_problems(BED, d, root="screen")        # imports the official opponent's module
        self.assertTrue(any("imports opponent" in x for x in probs), probs)
        dd = sportlib.decl("drone")                                              # a sport with a reference skill
        self.assertEqual(practice.practice_player_problems("drone", dd), [])
        probs = practice.practice_player_problems("drone", dd, root="lowlevel/reference")
        self.assertTrue(any("reference_skill" in x for x in probs), probs)
        # its files never in the seat image or the practice tree
        t = dict(dict(g.tasks_of(BED))[BED_HIGH])
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_HIGH, t, Path(tmp))
            self.assertEqual(practice.violations(out), [])
            shutil.copy2(sportlib.SPORTS / BED / "practice_player" / "partner.py",
                         out / "environment" / "practice_sandbox" / "sport" / "p.py")
            hits = [v for v in practice.violations(out) if v["kind"] == "practice_player"]
            self.assertTrue(hits and "practice player" in hits[0]["what"], hits)

    def test_practice_player_own_image(self):
        """[devworld.practice_player] image: the practice player container runs that pinned image (by
        digest) and the lock pins it as practice_player_runtime; an unpinned tag or a variant's own image is refused;
        without the key it runs the official image."""
        from framework.task import images, practice
        from framework.task import lock as task_lock
        d = sportlib.decl(BED)
        self.assertNotIn("image", d["devworld"]["practice_player"])
        self.assertEqual(g.practice_player_image(d), g.official_image(d))
        tag = next(iter(images.load()["images"]))                       # any pinned tag stands in for it
        own = copy.deepcopy(d)
        own["devworld"]["practice_player"]["image"] = tag
        self.assertEqual(practice.practice_player_problems(BED, own), [])
        self.assertEqual(g.practice_player_image(own), images.load()["images"][tag]["digest"])
        bad = copy.deepcopy(d)
        bad["devworld"]["practice_player"]["image"] = "example.invalid/not-pinned:0"
        self.assertTrue(any("image" in x and "no pin" in x for x in practice.practice_player_problems(BED, bad)))
        bad = copy.deepcopy(own)
        bad["devworld"]["practice_player"]["variants"] = {"v": {"player": "partner:Partner", "image": tag}}
        self.assertTrue(any("variants.v] image" in x for x in practice.practice_player_problems(BED, bad)))
        t = dict(dict(g.tasks_of(BED))[BED_HIGH])
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_HIGH, t, Path(tmp))
            arts = json.loads((out / "manifest.lock.json").read_text())["artifacts"]
            self.assertEqual(arts["practice_player"]["in"], "official_runtime")
            self.assertNotIn("practice_player_runtime", arts)
        ssl = sportlib.decl("soccer_ssl")                              # the sport that declares one (the champion)
        tag = ssl["devworld"]["practice_player"]["image"]
        tid, t = next((k, dict(v)) for k, v in g.tasks_of("soccer_ssl") if "duel" in k)
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task("soccer_ssl", tid, t, Path(tmp))
            lk = json.loads((out / "manifest.lock.json").read_text())
            pin = images.resolve(tag)
            self.assertEqual(lk["artifacts"]["practice_player"]["in"], "practice_player_runtime")
            self.assertEqual(lk["artifacts"]["practice_player_runtime"], {"ref": pin["ref"], "digest": pin["digest"]})
            self.assertIn("practice_player_runtime", images.lock_images(lk))      # the Runner checks it at the start
            comp = (out / "environment" / "docker-compose.yaml").read_text()
            self.assertIn(f"image: {pin['digest']}", comp)
            self.assertNotIn("practice_player_runtime", task_lock.components(out))

    def test_public_task_passes(self):
        from framework.task import practice
        tid = "drone-racing-athlete-standard"                # a practice service with public opponents only
        t = dict(dict(g.tasks_of("drone"))[tid])
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task("drone", tid, t, Path(tmp))
            self.assertGreater(json.loads((out / "taskspec.json").read_text())["practice"]["sidecar"]["max_worlds"], 0)
            self.assertEqual(practice.violations(out), [])
            self.assertFalse(practice.marked(out))

    def test_black_box_mount_is_gone(self):
        self.assertEqual(secretset.sidecar_allowed("black_box"), ())
        self.assertEqual(defaults.get("practice.sidecar_mount"), "public")


class WeightsIsolation(unittest.TestCase):
    """Weights isolation: an Engineer seat holds only the learned weights its toolkit declares by sha256;
    the practice world (the sidecar) keeps them all; framework/task/practice.py refuses a leak (kind "weights")."""

    def test_sandbox_filter(self):
        import gen_package
        d = copy.deepcopy(sportlib.decl(BED))
        self.assertTrue(gen_package.is_weight("rl/skills/a.bin", ["rl/skills"]))      # a declared learned path
        self.assertTrue(gen_package.is_weight("bodies/g1/policy/walk.onnx"))            # a weight type
        self.assertFalse(gen_package.is_weight("sim/instance.npz", [], ["sim/instance.npz"]))   # declared data
        self.assertFalse(gen_package.is_weight("sim/match.py"))
        d["package"]["not_weights"] = ["state.npz"]                   # a data file of the sport (numbers, no weights)
        d["package"]["shared_physics"] = list(d["package"]["shared_physics"]) + ["state.npz"]
        with tempfile.TemporaryDirectory() as tmp:
            sim = Path(tmp) / "sim"
            sportlib.assemble_sim(BED, sim)
            (sim / "sport" / "state.npz").write_bytes(b"d" * 200)
            (sim / "bodies" / "x").mkdir(parents=True, exist_ok=True)
            (sim / "bodies" / "x" / "policy.pt").write_bytes(b"w" * 200)
            m = gen_package.build_sandbox(sim, d, Path(tmp) / "none", keep_weights=set())
            weights = m["withheld_weights"]                           # every learned weight: the planted one and
            self.assertIn("bodies/x/policy.pt", weights)              # the body's walking policies
            self.assertIn("bodies/unitree_g1/policy/falcon_g1_29dof.npz", weights)
            self.assertNotIn("sport/state.npz", weights)
            self.assertIn("sport/state.npz", m["files"])                         # data, not a weight
            self.assertFalse((Path(tmp) / "none" / "bodies" / "x" / "policy.pt").exists())
            keep = {canon_sha(sim / r) for r in weights}
            m = gen_package.build_sandbox(sim, d, Path(tmp) / "kept", keep_weights=keep)
            self.assertEqual(m["withheld_weights"], [])
            self.assertIn("bodies/x/policy.pt", m["files"])
            m = gen_package.build_sandbox(sim, d, Path(tmp) / "some",
                                          keep_weights=keep - {canon_sha(sim / "bodies" / "x" / "policy.pt")})
            self.assertEqual(m["withheld_weights"], ["bodies/x/policy.pt"])
            m = gen_package.build_sandbox(sim, d, Path(tmp) / "all")              # no filter (an Athlete seat)
            self.assertNotIn("withheld_weights", m)
            self.assertIn("bodies/x/policy.pt", m["files"])

    def test_leak_refused_declared_passes(self):
        from framework.task import practice
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_LOW, t, Path(tmp))
            self.assertEqual([v for v in practice.violations(out) if v["kind"] == "weights"], [])
            self.assertTrue((out / "environment" / "practice_world").is_dir())   # the sidecar's full tree
            self.assertNotIn("practice_world", (out / "environment" / "seat" / "Dockerfile").read_text())
            # a learned weight in the seat's sandbox that the toolkit does not declare: refused
            leak = out / "environment" / "seat" / "practice_sandbox" / "sport" / "skills.onnx"
            leak.write_bytes(b"\x01" * 300)
            hits = [v for v in practice.violations(out) if v["kind"] == "weights"]
            self.assertEqual([v["where"] for v in hits], ["seat image practice_sandbox/sport/skills.onnx"], hits)
            with self.assertRaises(release.ReleaseError):
                release.freeze(out, registry=Path(tmp) / "registry", allow_gaps=True)
            # the same file declared in the seat's toolkit (by sha256): it passes
            kit = next((out / "environment" / "seat").rglob("toolkit.toml"))
            kit.write_text(kit.read_text() + '\n[[tools]]\nname = "skills"\nkind = "data"\nfile = "/opt/practice/'
                           'sport/skills.onnx"\nsource = "x"\nsha256 = "' + canon_sha(leak) + '"\n')
            self.assertEqual([v for v in practice.violations(out) if v["kind"] == "weights"], [])

    def test_skill_code_withheld_and_refused(self):
        """[package] skill_code: an Engineer seat holds none of the platform's skill code its toolkit does
        not declare; a planted copy is refused (kind "skills"); the practice world keeps it."""
        import gen_package
        from framework.task import practice
        d = copy.deepcopy(sportlib.decl(BED))
        d["package"]["skill_code"] = ["strokes.py"]            # (a stand-in: any public file of the sport)
        code = gen_package.skill_hashes(sportlib.SPORTS / BED, d)
        self.assertEqual(len(code), 1)
        self.assertEqual(gen_package.load_manifest(sportlib.SPORTS / BED, d)["groups"]["strokes.py"], "shared_physics")
        bad = copy.deepcopy(d)
        bad["package"]["skill_code"] = ["no_such_skill.py"]
        with self.assertRaises(gen_package.ManifestError):
            gen_package.load_manifest(sportlib.SPORTS / BED, bad)
        with tempfile.TemporaryDirectory() as tmp:
            sim = Path(tmp) / "sim"
            sportlib.assemble_sim(BED, sim)
            m = gen_package.build_sandbox(sim, d, Path(tmp) / "seat", keep_weights=set(), skill_sha=code)
            self.assertEqual(m["withheld_skills"], ["sport/strokes.py"])
            self.assertFalse((Path(tmp) / "seat" / "sport" / "strokes.py").exists())
            m = gen_package.build_sandbox(sim, d, Path(tmp) / "kept", keep_weights=set(code), skill_sha=code)
            self.assertEqual(m["withheld_skills"], [])              # declared by the toolkit: it stays
            m = gen_package.build_sandbox(sim, d, Path(tmp) / "world")   # the practice world: everything
            self.assertIn("sport/strokes.py", m["files"])
            # the check: the task (generated without the declaration) holds the file in its seat sandbox
            _, t = bed()
            out = g.write_task(BED, BED_LOW, t, Path(tmp) / "tasks")
            hits = [v for v in practice.violations(out, d) if v["kind"] == "skills"]
            self.assertEqual([v["where"] for v in hits], ["seat image practice_sandbox/sport/strokes.py"], hits)
            self.assertEqual([v for v in practice.violations(out) if v["kind"] == "skills"], [])   # undeclared: fine

    def test_athlete_seat_unfiltered(self):
        from framework.task import practice
        t = dict(dict(g.tasks_of(BED))[BED_HIGH])
        self.assertIsNone(g.seat_weights(sportlib.decl(BED), t))
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_HIGH, t, Path(tmp))
            self.assertFalse((out / "environment" / "practice_world").exists())
            self.assertEqual([v for v in practice.violations(out) if v["kind"] == "weights"], [])


class PolicyIsolation(unittest.TestCase):
    """[seat.low] policies: in an Engineer Task's seat image a listed preset policy's files are allowed and
    an unlisted one's are refused (kind "policies"), whatever the toolkit declares; a Task without tools.policies keeps
    the earlier checks only. The test bed's Engineer seat is given no policy ([seat.low] policies = []); the test plants
    the catalog's G1 walkers and kick (bodies/policies.toml) in its seat image, declared by its toolkit, and lists them."""
    PLANTED = ("falcon", "agile", "unitree_walk", "g1_kick")

    def test_listed_allowed_unlisted_refused(self):
        from bodies import policies as catalog
        from framework.task import practice
        cat = catalog.load()
        d, t = bed()
        kinds = ("weights", "skills", "policies")
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_LOW, t, Path(tmp))
            ts = json.loads((out / "taskspec.json").read_text())
            self.assertEqual(ts["tools"]["policies"], [])
            self.assertEqual([v for v in practice.violations(out) if v["kind"] in kinds], [])
            seat = out / "environment" / "seat"
            kit = seat / "seat_files" / "opt" / "robot" / "toolkit.toml"
            decl = ""
            for pid in self.PLANTED:                         # the policies' files in the seat, the toolkit declares them
                for f in cat.files(pid):
                    dst = seat / "practice_sandbox" / "lib" / f["path"]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(REPO / f["path"], dst)
                    decl += (f'\n[[tools]]\nname = "{pid}-{dst.name}"\nkind = "data"\nfile = "/opt/practice/lib/'
                             f'{f["path"]}"\nsource = "x"\nsha256 = "{canon_sha(dst)}"\n')
            kit.write_text(kit.read_text() + decl)
            ts["tools"]["policies"] = list(self.PLANTED)
            (out / "taskspec.json").write_text(json.dumps(ts))
            self.assertEqual([v for v in practice.violations(out) if v["kind"] in kinds], [])
            # the same seat with g1_kick taken off the list: its kick.py is refused although the toolkit declares it
            ts["tools"]["policies"] = [x for x in self.PLANTED if x != "g1_kick"]
            (out / "taskspec.json").write_text(json.dumps(ts))
            hits = [v for v in practice.violations(out) if v["kind"] == "policies"]
            self.assertTrue(hits and all("g1_kick" in v["what"] for v in hits), hits)
            self.assertTrue(any(v["where"].endswith("bodies/unitree_g1/kick.py") for v in hits), hits)
            with self.assertRaises(release.ReleaseError):
                release.freeze(out, registry=Path(tmp) / "registry", allow_gaps=True)
            # an empty list: every walker's and the kick's files are refused (their licences are not counted)
            ts["tools"]["policies"] = []
            (out / "taskspec.json").write_text(json.dumps(ts))
            hits = [v for v in practice.violations(out) if v["kind"] == "policies"]
            named = {p for v in hits for p in self.PLANTED if p in v["what"]}
            self.assertEqual(named, set(self.PLANTED))
            self.assertFalse([v for v in hits if "LICENSE" in v["where"]], hits)
            # no tools.policies (a Task generated before 10-31): the earlier checks only (the toolkit declares them)
            del ts["tools"]["policies"]
            (out / "taskspec.json").write_text(json.dumps(ts))
            self.assertEqual([v for v in practice.violations(out) if v["kind"] in kinds], [])


class VerdictPolicies(unittest.TestCase):
    def test_recorded_from_the_taskspec(self):
        from framework.judge import verdict

        class Ev:
            task = {"taskspec": {"schema": "eo-taskspec/1", "tools": {"tier": "toolkit", "policies": []}}}
        self.assertEqual(verdict.task_policies(Ev), [])
        Ev.task = {"taskspec": {"schema": "ro-taskspec/1", "policies": ["falcon"]}}
        self.assertEqual(verdict.task_policies(Ev), ["falcon"])
        Ev.task = {"taskspec": {"schema": "eo-taskspec/1", "tools": {"tier": "baseline"}}}
        self.assertIsNone(verdict.task_policies(Ev))


def canon_sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
