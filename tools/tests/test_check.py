#!/usr/bin/env python3
"""Unit tests of tools/check (stage 5's reference check, the [body] registry; no docker, no simulator):
python3.11+ tools/tests/test_check.py"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check  # noqa: E402

DECL = {
    "formats": {
        "match": {"seats": ["A"], "opponent": True, "levels": [3, 1, 2]},
        "duel": {"seats": ["A", "B"], "first": ["A", "B"]},
        "solo": {"seats": ["A"], "success": {"score_at_least": 1}},
        "batting": {"seats": ["A"], "levels": [2, 1], "success": {"score_at_least": 1}},   # graded, no opponent
        "team": {"seats": ["A1", "A2"], "sides": {"A1": "A", "A2": "A"}, "opponent": True},
    },
    "official": {"levels": [1, 2]},
}


def rows(wins, n, ours=11, theirs=5, report=None):
    """n matches, the first `wins` won 11:5, the others lost 5:11 (scores ours first)."""
    return [{"seed": i + 1, "won": i < wins, "scores": [ours, theirs] if i < wins else [theirs, ours],
             "report": report or {}} for i in range(n)]


class Rep:
    def __init__(self):
        self.rows = []

    def add(self, stage, name, ok, detail="", warn=False):
        self.rows.append((name, bool(ok), str(detail)))
        return ok


class Formats(unittest.TestCase):
    def test_scripted(self):
        self.assertTrue(check.scripted(DECL, "match"))
        self.assertTrue(check.scripted(DECL, "team"))         # two seats, one side, against the scripted opponent
        self.assertFalse(check.scripted(DECL, "duel"))
        self.assertFalse(check.scripted(DECL, "solo"))      # solo: the success line, unchanged
        self.assertTrue(check.scripted(DECL, "batting"))      # graded levels without opponent = true (2026-10-11)
        self.assertEqual(check.opponent_levels(DECL, "batting"), [1, 2])

    def test_levels(self):
        self.assertEqual(check.opponent_levels(DECL, "match"), [1, 2])        # L3 not in [official] levels: warm-up
        self.assertEqual(check.opponent_levels({**DECL, "official": {}}, "match"), [1, 2, 3])   # no [official] levels
        self.assertEqual(check.opponent_levels(DECL, "team"), [1, 2])          # [official] levels
        self.assertEqual(check.opponent_levels({"formats": {"m": {"seats": ["A"]}}}, "m"), [None])

    def test_warmup_level_not_calibrated(self):
        """A warm-up level (soccer L1: format levels 1-3, [official] levels 2, 3) is outside the calibration: the
        lowest level the reference must win is L2, a loss at L1 or more wins at L1 than at L2 do not matter, and a
        camera win registered at L1 is not evidence."""
        d = {"formats": {"match": {"seats": ["A"], "opponent": True, "levels": [1, 2, 3]}},
             "official": {"levels": [2, 3]}}
        lv = check.opponent_levels(d, "match")
        self.assertEqual(lv, [2, 3])
        ok, detail = check.calibration_verdict({1: rows(0, 20), 2: rows(12, 20), 3: rows(8, 20)}, lv)
        self.assertTrue(ok, detail)
        self.assertNotIn("L1", detail)
        ok, detail = check.calibration_verdict({1: rows(20, 20), 2: rows(8, 20), 3: rows(5, 20)}, lv)
        self.assertFalse(ok)                                  # L2, the lowest official level, not won by the majority
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "ev.md").write_text("x")
            good, bad = check.registered_wins({**d, "reference": {"camera_wins": [
                {"format": "match", "level": 1, "who": "m", "score": "3:0", "evidence": "ev.md"}]}}, "match", lv,
                repo=Path(tmp))
        self.assertEqual(good, [])
        self.assertTrue(bad and "level 1" in bad[0], bad)

    def test_seeds(self):
        self.assertEqual(check.seed_list(None, [1, 2]), [1, 2])
        self.assertEqual(check.seed_list(3, []), [1, 2, 3])
        self.assertEqual(check.seed_list([101, 111], []), [101, 111])


class Calibration(unittest.TestCase):
    def test_badminton_like_passes(self):          # 18/20, 9/20, 0/20 (badminton's screening record)
        ok, det = check.calibration_verdict({1: rows(18, 20), 2: rows(9, 20), 3: rows(0, 20)}, [1, 2, 3])
        self.assertTrue(ok, det)
        self.assertIn("L1 18/20", det)

    def test_flat_top_levels_pass(self):           # 0/20 at two ceiling levels: not rising
        ok, det = check.calibration_verdict({1: rows(15, 20), 2: rows(0, 20), 3: rows(0, 20)}, [1, 2, 3])
        self.assertTrue(ok, det)

    def test_no_majority_fails(self):
        ok, det = check.calibration_verdict({1: rows(10, 20), 2: rows(2, 20)}, [1, 2])
        self.assertFalse(ok)
        self.assertIn("not won by the majority", det)

    def test_rising_fails(self):
        ok, det = check.calibration_verdict({1: rows(12, 20), 2: rows(14, 20)}, [1, 2])
        self.assertFalse(ok)
        self.assertIn("rise from L1 to L2", det)

    def test_too_few_seeds_fails(self):
        ok, det = check.calibration_verdict({1: rows(10, 10)}, [1])
        self.assertFalse(ok)
        self.assertIn("10 matches < 20", det)

    def test_failed_match_fails(self):
        r = rows(20, 20) + [{"seed": 99, "error": "Traceback\nValueError: boom"}]
        ok, det = check.calibration_verdict({1: r}, [1])
        self.assertFalse(ok)
        self.assertIn("ValueError: boom", det)

    def test_report_counters_summed(self):
        t = check.tally(rows(2, 3, report={"legal returns": [5, 10]}))
        self.assertEqual(t["report"], {"legal returns": [15.0, 30.0]})
        self.assertEqual(check.fmt_report(t["report"]), "legal returns 15/30 (50 %)")
        self.assertEqual(t["share"], round((11 * 2 + 5) / (16 * 3), 2))


class CameraEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        (self.repo / "docs").mkdir()
        (self.repo / "docs" / "r.md").write_text("x")

    def tearDown(self):
        self.tmp.cleanup()

    def decl(self, **e):
        entry = {"format": "match", "level": 1, "who": "Opus 5.5", "score": "14:12", "evidence": "docs/r.md#ref", **e}
        return {**DECL, "reference": {"camera_wins": [entry]}}

    def test_registered_model_win(self):
        good, bad = check.registered_wins(self.decl(), "match", [1, 2, 3], self.repo)
        self.assertEqual(bad, [])
        ok, det = check.camera_verdict(check.tally(rows(1, 10)), good, bad, 1)
        self.assertTrue(ok, det)                       # the camera reference lost (1/10), the model's win counts
        self.assertIn("Opus 5.5 won L1 14:12", det)

    def test_registered_entry_problems(self):
        for e, msg in (({"evidence": "docs/none.md"}, "no such file"), ({"level": 7}, "not one of"),
                       ({"who": ""}, "without who")):
            good, bad = check.registered_wins(self.decl(**e), "match", [1, 2, 3], self.repo)
            self.assertEqual(good, [])
            self.assertIn(msg, bad[0])
        self.assertEqual(check.registered_wins(self.decl(), "team", [1, 2], self.repo), ([], []))   # other format

    def test_registered_internal_label(self):
        label = "internal: screening record (curling, step 5 model trial runs)"
        good, bad = check.registered_wins(self.decl(evidence=label), "match", [1, 2, 3], self.repo)
        self.assertEqual(bad, [])                      # a label for a record outside the repository: no file check
        self.assertIn(label, good[0])
        for e in ("internal:", "internal:   "):        # the prefix alone is no label
            good, bad = check.registered_wins(self.decl(evidence=e), "match", [1, 2, 3], self.repo)
            self.assertEqual(good, [])
        good, bad = check.registered_wins(self.decl(evidence="docs/r.md"), "match", [1, 2, 3], self.repo)
        self.assertEqual(bad, [])                      # without the prefix: the repository file check, as before
        good, bad = check.registered_wins(self.decl(evidence="docs/gone.md"), "match", [1, 2, 3], self.repo)
        self.assertIn("no such file", bad[0])

    def test_camera_majority(self):
        self.assertTrue(check.camera_verdict(check.tally(rows(3, 5)), [], [], 1)[0])
        self.assertFalse(check.camera_verdict(check.tally(rows(2, 5)), [], [], 1)[0])
        self.assertFalse(check.camera_verdict(check.tally([]), [], [], 1)[0])


class StageReference(unittest.TestCase):
    def run_stage(self, decl, results, seen=None):
        """The stage's verdict rows (the calibration-seeds row apart: self.seed_row) and the hook calls."""
        R = Rep()
        calls = []

        def fake(sport, hook, fmt, level, seeds, perception):
            calls.append((perception, level, len(seeds)))
            if seen is not None:
                seen.append(list(seeds))
            return results[(perception, level)]
        with mock.patch.object(check.sportlib, "decl", return_value=decl), \
                mock.patch.object(check, "run_hook", side_effect=fake), \
                mock.patch.object(check, "registered_wins", return_value=(["Opus won L1 14:12"], [])), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            with tempfile.TemporaryDirectory() as t:
                (Path(t) / "x").mkdir()
                (Path(t) / "x" / "builtin_players.py").write_text("")
                with mock.patch.object(check.sportlib, "SPORTS", Path(t)):
                    check.stage_reference("x", R, "match")
        self.stderr = err.getvalue()
        seed_rows = [r for r in R.rows if "calibration seeds" in r[0]]
        self.assertEqual(len(seed_rows), 1, R.rows)
        self.seed_row = seed_rows[0]
        return [r for r in R.rows if r not in seed_rows], calls

    def test_run_hook_passes_calibration_worlds_in_a_file(self):
        """Calibration worlds reach the container in /out/seeds.json (never its command line); a match not played
        comes back under its label, with the world seed blanked out of the error text."""
        import json  # noqa: PLC0415
        import types  # noqa: PLC0415
        got = {}

        def fake(sport, args, script=None, files=(), screen=False):
            got["args"] = args
            got["pairs"] = json.loads(Path([f for f in files if Path(f).name == "seeds.json"][0]).read_text())
            return types.SimpleNamespace(rows=[{"seed": "match/L1#0", "won": True, "scores": [1, 0]}], returncode=1,
                                         stderr=f"boom at world {2 ** 62 + 7}", stdout="")
        with mock.patch.object(check, "in_image", side_effect=fake):
            rows_ = check.run_hook("x", "m:f", "match", 1, [("match/L1#0", 2 ** 62 + 5), ("match/L1#1", 2 ** 62 + 7)],
                                   "truth")
        self.assertEqual(got["args"][-1], "@seeds.json")
        self.assertNotIn(str(2 ** 62 + 5), " ".join(got["args"]))
        self.assertEqual(got["pairs"], [["match/L1#0", 2 ** 62 + 5], ["match/L1#1", 2 ** 62 + 7]])
        self.assertEqual([r["seed"] for r in rows_], ["match/L1#0", "match/L1#1"])
        self.assertIn("<world>", rows_[1]["error"])
        self.assertNotIn(str(2 ** 62 + 7), rows_[1]["error"])

    def test_public_seeds_fallback_warns_loudly(self):
        """No calibration set registered: the public seeds 1..20, with a WARN row and a banner on stderr."""
        decl = {**DECL, "reference": {"match": "builtin_players:reference_match"}}
        res = {("truth", 1): rows(18, 20), ("truth", 2): rows(9, 20), ("camera", 1): rows(4, 5)}
        seen = []
        out, _ = self.run_stage(decl, res, seen)
        self.assertEqual(seen[0], list(range(1, 21)))
        name, ok, det = self.seed_row
        self.assertTrue(ok)
        self.assertIn("WARN public seeds", name)
        self.assertIn("PUBLIC seeds 1..20", det)
        self.assertIn("no calibration seed set registered", det)
        self.assertIn("WARNING [stage 5 calibration seeds]", self.stderr)

    def test_calibration_set_is_used_when_registered(self):
        """A registered calibration set on this host: every level plays its cell's world seeds (labels only in the
        results), the camera matches the lowest cell's first ones; no seed is printed."""
        import os  # noqa: PLC0415
        decl = {**DECL, "reference": {"match": "builtin_players:reference_match", "camera_seeds": 4}}
        res = {("truth", 1): rows(18, 20), ("truth", 2): rows(9, 20), ("camera", 1): rows(3, 4)}
        toml = ('[sport]\nname = "x"\n\n[official]\nseeds = [1, 2, 3]\nlevels = [1, 2]\n\n[formats.match]\n'
                'seats = ["A"]\nopponent = true\nlevels = [3, 1, 2]\n')
        ts = check.seedtool
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d) / "repo"
            (repo / "sports" / "x").mkdir(parents=True)
            (repo / "sports" / "x" / "sport.toml").write_text(toml)
            with mock.patch.object(ts, "REPO", repo), \
                    mock.patch.dict(os.environ, {"RO_SEEDS_DIR": str(Path(d) / "seeds")}), \
                    mock.patch("sys.stdout", new_callable=io.StringIO) as printed:
                self.assertEqual(ts.main(["new", "x", "--pool", "calibration", "--count", "25"]), 0)
                priv = ts.load_private("x", pool="calibration")
                seen = []
                out, calls = self.run_stage(decl, res, seen)
        self.assertEqual(sorted(calls), [("camera", 1, 4), ("truth", 1, 20), ("truth", 2, 20)])
        self.assertEqual([ok for _, ok, _ in out], [True, True, True], out)
        name, ok, det = self.seed_row
        self.assertTrue(ok and "registered calibration set" in name, self.seed_row)
        by_label = {lab: w for batch in seen for lab, w in batch}
        self.assertEqual(sorted(lab for lab, _ in seen[0])[:2], ["match/L1#0", "match/L1#1"])
        self.assertEqual({lab.split("#")[0] for lab in by_label}, {"match/L1", "match/L2"})
        e = priv["cells"]["match/L2"][3]
        self.assertEqual(by_label["match/L2#3"], check.seedtool.seeds.world_seed("x", e["seed"], e["salt"]))
        hidden = {str(e["seed"]) for v in priv["cells"].values() for e in v}
        self.assertFalse([x for x in hidden if x in printed.getvalue() + self.stderr], "a seed was printed")
        self.assertNotIn("WARNING", self.stderr)

    def missing(self, decl, fmt="match"):
        R = check.Report()
        with mock.patch.object(check.sportlib, "decl", return_value=decl), mock.patch("builtins.print"):
            check.stage_reference("x", R, fmt)
        self.assertEqual(len(R.rows), 1)
        return R

    def test_missing_hook_warns_before_freeze(self):        # transition (user, 2026-10-11)
        for fmt in ("match", "batting"):
            R = self.missing(DECL, fmt)
            _, name, ok, det = R.rows[0]
            self.assertTrue(ok)
            self.assertEqual(R.warnings, [name])
            self.assertIn('[reference] match = "module:function"', det)
            self.assertIn("WARN (transition", det)

    def test_missing_hook_fails_once_frozen(self):          # [official.hidden_seeds] registered (core 0.2.14)
        decl = {**DECL, "official": {"levels": [1, 2], "hidden_seeds": "seed_commitments.json"}}
        R = self.missing(decl)
        _, name, ok, det = R.rows[0]
        self.assertFalse(ok)
        self.assertEqual(R.warnings, [])
        self.assertIn("FAIL (frozen", det)
        self.assertIn('[reference] match = "module:function"', det)

    def test_badminton_like(self):
        decl = {**DECL, "official": {"levels": [1, 2, 3]},
                "reference": {"match": "builtin_players:reference_match", "camera_seeds": 10}}
        res = {("truth", 1): rows(18, 20), ("truth", 2): rows(9, 20), ("truth", 3): rows(0, 20),
               ("camera", 1): rows(1, 10, report={"legal returns": [11, 22]})}
        out, calls = self.run_stage(decl, res)
        self.assertEqual(sorted(calls), [("camera", 1, 10), ("truth", 1, 20), ("truth", 2, 20), ("truth", 3, 20)])
        self.assertEqual([ok for _, ok, _ in out], [True, True, True], out)
        self.assertIn("legal returns 110/220 (50 %)", out[2][2])

    def test_warmup_level_not_run(self):                 # DECL: match levels 1-3, [official] levels 1, 2
        decl = {**DECL, "reference": {"match": "builtin_players:reference_match", "camera_seeds": 10}}
        res = {("truth", 1): rows(18, 20), ("truth", 2): rows(9, 20), ("truth", 3): rows(20, 20),   # L3 never asked
               ("camera", 1): rows(6, 10)}
        out, calls = self.run_stage(decl, res)
        self.assertEqual(sorted(calls), [("camera", 1, 10), ("truth", 1, 20), ("truth", 2, 20)])
        self.assertEqual([ok for _, ok, _ in out], [True, True, True], out)
        self.assertNotIn("L3", out[0][2])

    def test_stand_in_is_a_note_before_the_freeze_and_fails_once_frozen(self):   # user decision 2026-10-13
        cam = lambda w, n: [{**r, "played": "camera"} for r in rows(w, n)]           # noqa: E731
        res = {("truth", 1): cam(18, 20), ("truth", 2): cam(9, 20), ("camera", 1): rows(4, 5)}
        decl = {**DECL, "reference": {"match": "builtin_players:reference_match"}}
        out, _ = self.run_stage(decl, res)
        self.assertTrue(out[0][1], out[0])
        self.assertIn("NOTE: 40 of the truth matches played with perception 'camera'", out[0][2])
        frozen = {**decl, "official": {"levels": [1, 2], "hidden_seeds": "seed_commitments.json"}}
        out, _ = self.run_stage(frozen, res)
        self.assertFalse(out[0][1], out[0])
        self.assertIn("FAIL (frozen", out[0][2])
        res[("truth", 1)], res[("truth", 2)] = rows(18, 20), rows(9, 20)            # a real truth variant: passes
        out, _ = self.run_stage(frozen, res)
        self.assertTrue(out[0][1], out[0])
        self.assertNotIn("stand-in", out[0][2])

    def test_camera_crash_fails_end_to_end(self):
        decl = {**DECL, "reference": {"match": "builtin_players:reference_match"}}
        res = {("truth", 1): rows(18, 20), ("truth", 2): rows(9, 20), ("truth", 3): rows(0, 20),
               ("camera", 1): rows(1, 4) + [{"seed": 5, "error": "x\nRuntimeError: no image"}]}
        out, _ = self.run_stage(decl, res)
        self.assertEqual([ok for _, ok, _ in out], [True, True, False])
        self.assertIn("RuntimeError: no image", out[2][2])


class BodyRegistry(unittest.TestCase):
    INIT = ('BODIES = ("arm_a", "humanoid_b")\nARMS = ("limits_only",)\nPLANAR = ("wheeled_c",)\n'
            'ROBOTS = BODIES + ARMS + PLANAR\n')

    def test_planar_robots_may_be_named(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "__init__.py"
            p.write_text(self.INIT)
            self.assertEqual(check.body_registry(p), ("arm_a", "humanoid_b", "wheeled_c"))

    def test_no_planar_registry(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "__init__.py"
            p.write_text('BODIES = ("arm_a",)\nARMS = ("limits_only",)\n')
            self.assertEqual(check.body_registry(p), ("arm_a",))

    def test_library_registry(self):
        """the real bodies/__init__.py: every robot with a model is accepted, limits-only entries are not"""
        reg = check.body_registry(check.sportlib.REPO / "bodies" / "__init__.py")
        self.assertIn("unitree_g1", reg)
        self.assertNotIn("franka_panda", reg)


class TestRemovedKeys(unittest.TestCase):
    """[timing] reaction_delay_steps was removed in core 0.5.0 (e = r + L): tools/check stage 1 refuses it, and the
    screening's simulated program latency (tools/screen/play.py) reads no sport.toml declaration."""

    def checks(self, decl):
        return [(ok, warn) for _, ok, _, warn in check.removed_key_checks(decl)]

    def test_stage1_refuses_the_reaction_delay(self):
        rt = {"sport": {"protocol": "realtime"}}
        self.assertEqual(self.checks(rt), [(True, False)])
        self.assertEqual(self.checks({**rt, "timing": {"slowdown": 10}}), [(True, False)])
        for v in (0, 2):
            rows = check.removed_key_checks({**rt, "timing": {"reaction_delay_steps": v}})
            self.assertEqual([(ok, warn) for _, ok, _, warn in rows], [(False, False)], v)
            self.assertIn("removed in core 0.5.0", rows[0][2])

    def play(self):
        import importlib.util
        sys.path.insert(0, str(check.sportlib.REPO))
        spec = importlib.util.spec_from_file_location("screen_play", check.sportlib.REPO / "tools/screen/play.py")
        play = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(play)
        return play

    def test_program_latency_source(self):
        play = self.play()
        pl = play.program_latency(None, None, None, None)
        self.assertEqual((pl["mode"], pl["source"]), ("off", "default"))
        self.assertEqual(play.program_latency(None, None, 5, None)["steps"], 5)          # the hooks' DELAY
        self.assertEqual(play.program_latency(None, None, 5, None)["source"], "hooks DELAY")
        self.assertEqual(play.program_latency(None, None, 5, 3)["source"], "--sport-delay")
        got = play.program_latency(7, None, 5, 3)                                       # an experiment wins
        self.assertEqual((got["mode"], got["steps"], got["source"]), ("fixed", 7, "--program-latency"))
        self.assertEqual(play.program_latency(0, None, 5, None)["mode"], "off")

    def test_program_latency_dist(self):
        """--program-latency-dist: a list or {"steps"/"values", "weights"}; a seeded, reproducible sampler."""
        import json as js
        play = self.play()
        with tempfile.TemporaryDirectory() as tmp:
            f1, f2, bad = Path(tmp, "lat.json"), Path(tmp, "w.json"), Path(tmp, "bad.json")
            f1.write_text(js.dumps([1, 2, 2, 3, 9]))
            f2.write_text(js.dumps({"steps": [0, 4], "weights": [0, 1]}))
            bad.write_text(js.dumps([1, -2]))
            pl = play.program_latency(None, str(f1), 5, None)
            self.assertEqual((pl["mode"], pl["source"]), ("dist", "--program-latency-dist"))
            self.assertEqual(pl["dist"], {"file": "lat.json", "n": 5, "median": 2.0, "p90": 9, "max": 9,
                                          "weighted": False})
            self.assertEqual(play.nominal_steps(pl), 2)
            self.assertNotIn("_steps", play.public(pl))
            a, b = play.latency_sampler(pl, 7), play.latency_sampler(pl, 7)
            xs = [a() for _ in range(50)]
            self.assertEqual(xs, [b() for _ in range(50)])                  # seeded: reproducible
            self.assertTrue(set(xs) <= {1, 2, 3, 9} and len(set(xs)) > 1)
            w = play.latency_sampler(play.program_latency(None, str(f2), None, None), 1)
            self.assertEqual({w() for _ in range(20)}, {4})                 # weight 0: never drawn
            self.assertEqual(play.load_dist(str(f2)), ([0, 4], [0.0, 1.0]))
            with self.assertRaises(SystemExit):
                play.load_dist(str(bad))
            with self.assertRaises(SystemExit):
                play.program_latency(2, str(f1), None, None)                 # not both
        self.assertEqual(play.latency_sampler(play.program_latency(3, None, None, None), 1)(), 3)

    def test_reference_hook_delay_reaches_play(self):
        """reference_hook.py's delay= reaches play.py as --sport-delay (the hook's default program latency)."""
        import json as js
        import types
        sys.path.insert(0, str(check.sportlib.REPO / "tools" / "screen"))
        import reference_hook as rh
        seen = {}

        def main(argv):
            seen["argv"] = argv
            Path(argv[argv.index("--out") + 1], "result.json").write_text(js.dumps({"finished": True}))
        fake = types.SimpleNamespace(SRV=Path("/srv"), main=main, load_hooks=lambda p: types.SimpleNamespace())
        with mock.patch.object(rh, "_play_module", return_value=fake):
            rh.play_one("/h.py", "reference", "match", 2, 1, delay=5, action_level="high", srv="/srv")
        a = seen["argv"]
        self.assertEqual(a[a.index("--sport-delay") + 1], "5")
        self.assertNotIn("--delay", a)
        self.assertNotIn("--program-latency", a)


class CapabilitiesPreview(unittest.TestCase):
    """tools/capabilities.py: a sport whose every format is a preview (fencing D12) may test no physical-world
    capability as primary: that rule warns instead of failing; any official format, or any other problem, still fails."""
    CAPS = {"a1": 0, "a2": 0, "a3": 1, "a4": 0, "b1": 1, "b2": 2, "b3": 0, "physics": ["contact"]}

    def decl(self, previews=(True, True), **caps):
        fm = {f"f{i}": ({"seats": ["A"], "preview": True} if p else {"seats": ["A"]}) for i, p in enumerate(previews)}
        return {"sport": {"protocol": "turn"}, "formats": fm, "capabilities": {**self.CAPS, **caps}}

    def test_all_preview_warns(self):
        d = self.decl()
        self.assertTrue(check.capabilities.all_preview(d))
        self.assertEqual(check.capabilities.problems(d), [])
        self.assertEqual(len(check.capabilities.warnings(d)), 1)

    def test_one_official_format_fails(self):
        d = self.decl(previews=(True, False))
        self.assertFalse(check.capabilities.all_preview(d))
        self.assertEqual(check.capabilities.problems(d), [check.capabilities.PRIMARY])
        self.assertEqual(check.capabilities.warnings(d), [])

    def test_no_formats_is_not_preview(self):
        d = {**self.decl(), "formats": {}}
        self.assertEqual(check.capabilities.problems(d), [check.capabilities.PRIMARY])

    def test_other_problems_still_fail(self):
        d = self.decl(a4=1, physics=["teleport"])
        bad = check.capabilities.problems(d)
        self.assertEqual(len(bad), 2, bad)
        self.assertNotIn(check.capabilities.PRIMARY, bad)

    def test_primary_declared_no_warning(self):
        d = self.decl(a3=2)
        self.assertEqual(check.capabilities.problems(d), [])
        self.assertEqual(check.capabilities.warnings(d), [])


class Kit(unittest.TestCase):
    """sportlib.uses_kit: a sport that imports sports/_kit/ gets a copy of it in its simulator (assemble_sim)."""

    def test_uses_kit(self):
        import sportlib
        with tempfile.TemporaryDirectory() as tmp:
            for name, src in (("a", "from kit import aero\n"), ("b", "import kit.throwing\n"), ("c", "import kitchen\n"),
                              ("d", "# from kit import aero\n")):
                (Path(tmp) / name / "sub").mkdir(parents=True)
                (Path(tmp) / name / "sub" / "m.py").write_text(src)
            with mock.patch.object(sportlib, "SPORTS", Path(tmp)):
                self.assertEqual([s for s in "abcd" if sportlib.uses_kit(s)], ["a", "b"])


class PracticePlayerInCheckSim(unittest.TestCase):
    """A check's sim (assemble_sim with_tests) carries the sport's black-box practice player directory ([devworld.practice_player]
    dir), so a test that plays against it in-process (soccer_hsl E27) runs in stage 2; a task's sim only when the sport
    declares retest-only platform levels (sportlib.retest_levels: its platform seat plays the practice player), and the practice sandbox built from either sim leaves it out."""

    def test_practice_player_only_with_the_tests(self):
        import gen_package
        import sportlib
        for sport in ("soccer_hsl", "badminton_g1"):
            d = sportlib.decl(sport)
            nd = sportlib.practice_player_dir(d)
            self.assertEqual(nd, "practice_player")
            practice_player_files = sorted(p.relative_to(sportlib.SPORTS / sport / nd).as_posix()
                               for p in (sportlib.SPORTS / sport / nd).rglob("*")
                               if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"))
            self.assertTrue(practice_player_files, sport)
            with tempfile.TemporaryDirectory() as tmp:
                task_sim = sportlib.assemble_sim(sport, Path(tmp) / "task")
                self.assertEqual((task_sim / "sport" / nd).exists(), bool(sportlib.retest_levels(d)), sport)
                man = gen_package.build_sandbox(task_sim, d, Path(tmp) / "task_sandbox")
                self.assertFalse([f for f in man["files"] if f.startswith(f"sport/{nd}/")], sport)
                sim = sportlib.assemble_sim(sport, Path(tmp) / "check", with_tests=True)
                got = sorted(p.relative_to(sim / "sport" / nd).as_posix() for p in (sim / "sport" / nd).rglob("*")
                             if p.is_file())
                self.assertEqual(got, practice_player_files, sport)
                man = gen_package.build_sandbox(sim, d, Path(tmp) / "sandbox")
                self.assertFalse([f for f in man["files"] if f.startswith(f"sport/{nd}/")], sport)
                self.assertFalse((Path(tmp) / "sandbox" / "sport" / nd).exists(), sport)

    def test_no_practice_player_declared(self):
        import sportlib
        self.assertIsNone(sportlib.practice_player_dir({}))
        self.assertIsNone(sportlib.practice_player_dir({"devworld": {"access": "throughout"}}))
        self.assertEqual(sportlib.practice_player_dir({"devworld": {"practice_player": {"player": "m:C"}}}),
                         "practice_player")      # the directory is the framework's, the same in every sport


# the shared [reference] match hook's tests (tools/screen/test_reference_hook.py) run with these (CI runs this file)
class OpenControl(unittest.TestCase):
    """[modes.low] official = "open" (decided 2026-10-18 / 10-19; fw-v1): the low task is open robot
    control and every action goes through /act: no skill container, no on-board controller section, task.toml
    engineer_task = "open" with an optional deliverable whose post-match test is only a diagnostic. A "skill" low task
    is the legacy framework's (tools/legacy/skill_gen.py, task.toml legacy = true) and keeps its skill in the loop;
    the high task is unchanged."""

    LOW = {"implements": ["hit"], "forbidden": ["hit"], "toolkit_path": "/opt/robot/toolkit.toml",
           "tools": ["joint_interface", "ik_library"], "inloop": {"skills": ["hit"]},
           "deliverable": {"path": "/app/output/skill/hit.py", "signature": "hit(t, *, state, spec)",
                           "allowed": "numpy", "time_limits_s": {"load": 30, "hit": 5}},
           "cases": {"practice_path": "/opt/robot/cases.jsonl"}}

    def decl(self, official, inloop=True):
        low = dict(self.LOW, **({"official": official} if official else {}))
        if not inloop:
            low.pop("inloop")
        return {"sport": {"name": "x"}, "modes": {"action_levels": ["high", "low"], "high": {"skills": ["hit"]},
                                                  "low": low}}

    def test_open_low_task(self):
        import generate
        t, hi = {"action_level": "low", "format": "match"}, {"action_level": "high", "format": "match"}
        for inloop in (True, False):                   # [modes.low.inloop] is ignored under open control
            d = self.decl("open", inloop=inloop)
            self.assertTrue(generate.open_control(d, t))
            self.assertFalse(generate.legacy(d, t))
            self.assertIsNone(generate.inloop(d, t))   # no skill container, no step() called by the sim
            lines = generate.skill_lines(d, t)
            for x in ('engineer_task = "open"', "skill_deliverable_required = false", "optional diagnostic"):
                self.assertIn(x, lines)
            self.assertNotIn("skill_in_loop", lines)
            self.assertNotIn("legacy", lines)
            sec = generate.modes_section(d, t)
            for x in ("open robot control", "Optional diagnostic", "not scored"):
                self.assertIn(x, sec)
            for x in ("on-board controller", "The skill in the loop", "bypass the skill are refused"):
                self.assertNotIn(x, sec)
            self.assertNotIn("on-board controller next to", generate.inloop_note(d, t))
        self.assertFalse(generate.open_control(d, hi))
        self.assertIn("skill API", generate.modes_section(d, hi))

    def test_skill_low_task_is_legacy(self):
        import generate
        for official in (None, "skill"):
            d, t = self.decl(official), {"action_level": "low", "format": "match"}
            self.assertFalse(generate.open_control(d, t))
            self.assertTrue(generate.legacy(d, t))
            self.assertIsNotNone(generate.inloop(d, t))
            self.assertIn("skill_in_loop = true", generate.skill_lines(d, t))
            self.assertTrue(generate.skill_lines(d, t).endswith("\nlegacy = true"))
            self.assertNotIn("engineer_task", generate.skill_lines(d, t))
            self.assertIn("The skill in the loop", generate.modes_section(d, t))
            d = self.decl(official, inloop=False)      # the skill contract without the loop: legacy too
            self.assertTrue(generate.legacy(d, t))
            self.assertIsNone(generate.inloop(d, t))
            self.assertIn("Your engineering task (Engineer track)", generate.modes_section(d, t))

    def test_generated_open_task_has_no_skill_container(self):
        """A real open-control sport's low task as generated: the stage-6 legal-control and static isolation rows."""
        import generate
        sport = "badminton_g1"
        tid, t = next((i, x) for i, x in generate.tasks_of(sport) if x.get("action_level") == "low")
        with tempfile.TemporaryDirectory() as tmp:
            task = generate.write_task(sport, tid, t, Path(tmp))
            compose = (task / "environment" / "docker-compose.yaml").read_text()
            self.assertNotIn("skill_", compose)
            self.assertNotIn("RCB_SKILL_INLOOP", compose)
            self.assertFalse((task / "environment" / "skill").exists())
            instr = (task / "instruction.md").read_text()
            self.assertFalse([x for x in check.ONBOARD_TEXT if x in instr])
            self.assertEqual(check.static_leaks(check.sportlib.decl(sport), task), [])
            self.assertNotIn("legacy", (task / "task.toml").read_text())


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "screen"))
from test_reference_hook import Hook, PlayOne, ReadResult, Stage5  # noqa: E402,F401

class FairnessLevels(unittest.TestCase):
    """Stage 4 plays a format at the level its [[tasks]] play when none plays at action_levels[0] (check.fairness_levels;
    core.testkit itself is unchanged, the selection is made on the host)."""
    TWO = {"modes": {"action_levels": ["high", "low"]},
           "formats": {"solo": {"seats": ["A"]}, "duel": {"seats": ["A", "B"]}, "hurdles": {"seats": ["A", "B"]},
                       "practice": {"seats": ["A", "B"]}, "untasked": {"seats": ["A", "B"]}}}

    def decl(self, *tasks):
        return {**self.TWO, "tasks": [dict(t) for t in tasks]}

    def test_levels(self):
        d = self.decl({"format": "duel", "action_level": "high"}, {"format": "duel", "action_level": "low"},
                      {"format": "hurdles", "action_level": "low"}, {"format": "practice"},
                      {"format": "solo", "action_level": "low"})
        self.assertEqual(check.fairness_levels(d), {"duel": "high", "hurdles": "low", "practice": "high",
                                                    "untasked": "high"})
        self.assertEqual(check.fairness_levels({"formats": {"duel": {"seats": ["A", "B"]}}}), {"duel": "high"})
        three = {"modes": {"action_levels": ["high", "mid", "low"]}, "formats": {"d": {"seats": ["A", "B"]}},
                 "tasks": [{"format": "d", "action_level": "low"}, {"format": "d", "action_level": "mid"}]}
        self.assertEqual(check.fairness_levels(three), {"d": "mid"})                  # action_levels order

    def test_unmoved_sport_runs_testkit_as_before(self):
        d = self.decl({"format": "duel", "action_level": "high"}, {"format": "hurdles", "action_level": "high"})
        with mock.patch.object(check.sportlib, "decl", return_value=d), \
                mock.patch.object(check, "stage_testkit") as tk, mock.patch.object(check, "in_image") as img:
            check.stage_fairness("x", check.Report(), quick=True)
        tk.assert_called_once_with("x", mock.ANY, "fairness", "4 fairness", ["--matches", "20"])
        img.assert_not_called()

    def test_moved_format_plays_at_its_task_level(self):
        """The in-image script (FAIRNESS_AT_LEVEL), run in this process on the turn fixture's team format with its
        declaration given two levels and a task at the low level only: local.play sees the low level; the row says so."""
        from core import local, testkit  # noqa: PLC0415
        plugin = str(check.sportlib.REPO / "core" / "tests" / "fixture_turn" / "plugin.py")
        orig_load = testkit.spec_mod.load
        seen = []

        def play(sport, cfg, players, **kw):
            seen.append(cfg.action_level)
            return {"winner": cfg.side_of(cfg.first)}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(testkit.spec_mod, "load",
                                  lambda p: dict(orig_load(p), modes={"action_levels": ["high", "low"]})), \
                mock.patch.object(local, "play", play), mock.patch.object(local, "make_players", lambda *a, **k: {}), \
                mock.patch.object(sys, "argv", ["run.py", str(check.sportlib.REPO), plugin, f"{tmp}/res.json",
                                                '{"team": "low"}', "1"]):
            exec(compile(check.FAIRNESS_AT_LEVEL, "run.py", "exec"), {"__name__": "__main__"})
            out = __import__("json").loads(Path(f"{tmp}/res.json").read_text())
        self.assertTrue(seen)
        self.assertEqual(set(seen), {"low"})
        self.assertEqual([r["name"] for r in out], ["fairness:team"])
        self.assertIn("(level low: the level its tasks play)", out[0]["detail"])
        self.assertIs(testkit.spec_mod.load.__name__, orig_load.__name__)            # restored


class FairnessEvery(unittest.TestCase):
    """sport.toml [fairness] every (opt-in): the built-in players' cadence in stage 4 and in tools/golden.py record,
    chosen on the host (tools/sportlib.py local_every); core/testkit.py and core/local.py are unchanged."""

    def test_local_every(self):
        le = check.sportlib.local_every
        self.assertEqual(le({}), 5)
        self.assertEqual(le({"fairness": {"policy": "reference"}}), 5)
        self.assertIsNone(le({}, default=None))
        self.assertEqual(le({"fairness": {"every": 2}}), 2)
        for bad in (0, -1, 2.5, "2", True):
            with self.assertRaises(ValueError):
                le({"fairness": {"every": bad}})

    def test_declared_every_plays_through_the_script(self):
        d = {"modes": {"action_levels": ["low"]}, "formats": {"duel": {"seats": ["A", "B"]}},
             "fairness": {"every": 2}}
        r = mock.Mock(rows=[{"name": "fairness:duel", "ok": True, "detail": "{}"}], stderr="", stdout="")
        with mock.patch.object(check.sportlib, "decl", return_value=d), \
                mock.patch.object(check, "stage_testkit") as tk, mock.patch.object(check, "in_image", return_value=r) as img:
            R = check.Report()
            check.stage_fairness("x", R, quick=False)
        tk.assert_not_called()
        script = img.call_args.kwargs["script"]
        self.assertTrue(script.startswith(check.PLAY_EVERY.replace("{every}", "2")))
        self.assertTrue(script.endswith(check.FAIRNESS_AT_LEVEL))
        self.assertEqual(img.call_args.args[1][3], '{"duel": "low"}')

    def test_script_hands_local_play_the_cadence(self):
        """PLAY_EVERY + FAIRNESS_AT_LEVEL run in this process on the turn fixture: every local.play gets every = 2."""
        from core import local  # noqa: PLC0415
        plugin = str(check.sportlib.REPO / "core" / "tests" / "fixture_turn" / "plugin.py")
        seen = []

        def play(sport, cfg, players, **kw):
            seen.append(kw.get("every"))
            return {"winner": cfg.side_of(cfg.first)}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(local, "play", play), mock.patch.object(local, "make_players", lambda *a, **k: {}), \
                mock.patch.object(sys, "argv", ["run.py", str(check.sportlib.REPO), plugin, f"{tmp}/res.json",
                                                '{"team": "high"}', "1"]):
            exec(compile(check.PLAY_EVERY.replace("{every}", "2") + check.FAIRNESS_AT_LEVEL, "run.py", "exec"),
                 {"__name__": "__main__"})
        self.assertTrue(seen)
        self.assertEqual(set(seen), {2})
        self.assertNotEqual(getattr(local.play, "__name__", ""), "_play_every")       # restored by the patch


# tools/frozen.py (frozen = registered hidden seeds; tools/tests/test_frozen.py) runs with these too
from test_frozen import Frozen  # noqa: E402,F401
# tools/wallcap.py (the idle seat's worst case against the time limits; tools/tests/test_wallcap.py)
from test_wallcap import WallCap  # noqa: E402,F401


class GridDecl(unittest.TestCase):
    """Stage 1's [fairness.grid] row (core 0.5.31: grid formats are fair by lot, stage 4 judges each seat)."""

    def test_grid_decl_ok(self):
        fm = {"race": {"seats": list("ABCDEF")}, "solo": {"seats": ["A"]}}
        self.assertTrue(check.grid_decl_ok({"formats": ["race"], "param": "grid", "series": 3}, fm))
        self.assertTrue(check.grid_decl_ok({"formats": ["race"]}, fm))                     # defaults: grid, 3
        self.assertFalse(check.grid_decl_ok({"formats": ["solo"]}, fm))                    # one seat: no grid
        self.assertFalse(check.grid_decl_ok({"formats": ["nope"]}, fm))
        self.assertFalse(check.grid_decl_ok({"formats": []}, fm))
        self.assertFalse(check.grid_decl_ok({"formats": ["race"], "series": 0}, fm))
        self.assertFalse(check.grid_decl_ok({"formats": ["race"], "series": "x"}, fm))
        self.assertFalse(check.grid_decl_ok({"formats": ["race"], "param": 3}, fm))
        self.assertFalse(check.grid_decl_ok(["race"], fm))

if __name__ == "__main__":
    unittest.main()
