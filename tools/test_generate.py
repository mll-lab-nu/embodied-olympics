#!/usr/bin/env python3
"""Unit tests of the generator (gen-2; tools/generate.py): the options and their precedence, --variant, the runtime
options file (environment/sim/taskspec.json = tests/taskspec.json with task.toml [metadata.taskspec]), the Task's own
files (TaskSpec v1, instruction, lock, release; framework/task/tests/test_task.py tests the library), the compose
mapping (RO_T0, RO_AGENT_SHELLS, RO_READY_FROM_SHELL, the pinned image, the seat's privileges, the sidecar's mount),
solve.sh's session, the legacy marking and `generate.py check` with tasks/STALE. No docker.

    python3.11+ tools/test_generate.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import generate as g  # noqa: E402
import sportlib  # noqa: E402

TT = "tabletennis"
TT_HIGH = "tabletennis-match-wallclock-program-standard"
TT_LOW = "tabletennis-duel-wallclock-program-lowlevel-standard"


def tt(tid=TT_HIGH):
    return sportlib.decl(TT), dict(dict(g.tasks_of(TT))[tid])


class Options(unittest.TestCase):
    def test_layer_names(self):
        a = g.option_layer({"practice_package": "open", "devworld_access": "preparation", "review_source": "seat"}, "x")
        b = g.option_layer({"practice.package": "open", "practice.access": "preparation", "review.source": "seat"}, "x")
        c = g.option_layer({"practice": {"package": "open", "access": "preparation"}, "review": {"source": "seat"}}, "x")
        self.assertEqual(a, b)
        self.assertEqual(b, c)
        self.assertEqual(g.option_layer({"practice_package": "interface"}, "x"), {"practice.package": "api"})
        self.assertEqual(g.option_layer({"act_limits": {"rate_per_s": 30, "open_requests": 6}}, "x"),
                         {"act.limits": {"rate_per_s": 30, "open_requests": 6}})
        with self.assertRaises(ValueError):
            g.option_layer({"practice.packag": "open"}, "x")
        with self.assertRaises(ValueError):
            g.option_layer({"review.source": "anyone"}, "x")
        with self.assertRaises(ValueError):
            g.option_layer({"timing.slowdown": -1}, "x")

    def test_precedence(self):
        d, t = tt()
        d.setdefault("devworld", {})["access"] = "preparation"          # legacy sport key
        self.assertEqual(g.task_options(d, t)["practice.access"], "preparation")
        d["options"] = {"devworld_access": "preparation_review"}       # [options] over the legacy key
        self.assertEqual(g.task_options(d, t)["practice.access"], "preparation_review")
        t["devworld_access"] = "throughout"                             # the task entry over the sport
        self.assertEqual(g.task_options(d, t)["practice.access"], "throughout")
        t["options"] = {"practice.access": "preparation"}               # its options = {...} over its legacy key
        self.assertEqual(g.task_options(d, t)["practice.access"], "preparation")
        t["_variant"] = {"practice.access": "preparation_review"}       # --variant over everything
        self.assertEqual(g.task_options(d, t)["practice.access"], "preparation_review")

    def test_defaults_and_applicability(self):
        d, t = tt()
        o = g.task_options(d, t)
        self.assertEqual(set(o), set(g.core_taskspec().DEFAULTS))
        # the lead's decision 10-21 (rule 3): review.source = shell, the review written by the model itself (it was
        # seat, any process of the seat, from fw_pattern_1020.md §7 decision 3 until then); 10-24: final_program =
        # post_match, the controller.toml request after the final whistle (core 0.4.9)
        self.assertEqual((o["timing.t0"], o["review.source"], o["final_program"], o["act.limits"]),
                         ("barrier", "shell", "post_match", "derived"))
        self.assertEqual(o["timing.slowdown"], 10.0)                    # [timing] slowdown
        cd = sportlib.decl("curling")                                    # turn-based: no slowdown
        ct = dict(g.tasks_of("curling"))["curling-match-program-standard"]
        self.assertIsNone(g.task_options(cd, ct)["timing.slowdown"])
        with self.assertRaises(ValueError):
            g.task_options(cd, dict(ct, _variant={"timing.slowdown": 5}))
        sd = sportlib.decl("soccer")                                     # a task without a practice world
        st = dict(g.tasks_of("soccer"))["soccer-match-wallclock-program-standard"]
        sd["options"] = {"practice_package": "open"}
        self.assertEqual(g.task_options(sd, st)["practice.package"], "api")
        with self.assertRaises(ValueError):
            g.task_options(sd, dict(st, _variant={"practice.access": "preparation"}))

    def test_variant_id(self):
        v = g.option_layer({"timing.slowdown": 5, "practice.access": "preparation"}, "x")
        self.assertEqual(g.variant_id("T-standard", v), "T-standard__access-preparation__slowdown-5")
        v = g.option_layer({"act.limits": {"rate_per_s": 30, "open_requests": 6}, "timing.slowdown": 2.5}, "x")
        self.assertEqual(g.variant_id("T", v), "T__limits-30-6__slowdown-2.5")


class TaskSpecFiles(unittest.TestCase):
    def test_taskspec(self):
        d, t = tt()
        spec = g.taskspec(d, t, TT_HIGH)
        for k in ("schema", "id", "variant_of", "arm", "sport", "revision", "core", "generator", "track", "format",
                  "seats", "sides", "level", "protocol", "resource", "timing", "options", "practice", "seed_cell"):
            self.assertIn(k, spec)
        self.assertEqual(spec["schema"], "ro-taskspec/1")
        self.assertEqual(spec["generator"], g.GENERATOR)
        self.assertEqual(spec["track"], "athlete")
        self.assertEqual(spec["timing"]["prepare_s"], d["timing"]["prepare_timeout_s"])
        self.assertIsNone(spec["timing"]["clock_s"])
        self.assertEqual(g.taskspec(*tt(TT_LOW), TT_LOW)["track"], "engineer")

    def test_written_task(self):
        d, t = tt()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(TT, TT_HIGH, t, Path(tmp))
            a = (out / "environment" / "sim" / "taskspec.json").read_bytes()
            self.assertEqual(a, (out / "tests" / "taskspec.json").read_bytes())
            meta = tomllib.loads((out / "task.toml").read_text())["metadata"]
            self.assertEqual(meta["taskspec"]["sha256"], hashlib.sha256(a).hexdigest())
            self.assertEqual(meta["taskspec"]["id"], TT_HIGH)
            spec = json.loads(a)
            self.assertEqual(meta["taskspec"]["options"], {k: v for k, v in spec["options"].items() if v is not None})
            self.assertIn("COPY taskspec.json /tests/taskspec.json", (out / "tests" / "Dockerfile").read_text())
            compose = (out / "environment" / "docker-compose.yaml").read_text()
            self.assertIn('RO_T0: "${RO_T0:-barrier}"', compose)
            self.assertIn('RO_AGENT_SHELLS: "${RO_AGENT_SHELLS_A:-}"', compose)
            url = g.core_taskspec().ENV["SIM_URL"].default         # 11-02: the match's address, a program's $SIM_URL
            self.assertIn(f"      SEAT: A\n      SIM_URL: {json.dumps(url)}\n", compose)
            self.assertIn(f"`SIM_URL` (`{url}`)", (out / "instruction.md").read_text())
            self.assertIn('RO_READY_FROM_SHELL: "1"', compose)     # the lead 10-21: review.source = shell
            solve = (out / "solution" / "solve.sh").read_text().splitlines()
            first = next(x for x in solve if x.strip() and not x.startswith("#") and x != "set -e")
            self.assertTrue(first.startswith("python3 -m ro_client --session ||"), first)
            text = (out / "instruction.md").read_text()
            heads = [x for x in text.splitlines() if x.startswith("## ")]
            from framework.task import instruction as task_instruction
            self.assertEqual(heads, list(task_instruction.CHAPTERS))      # the unified instruction of 10-30
            for f in g.TASK_FILES:
                self.assertTrue((out / f).is_file(), f)
            ts = json.loads((out / "taskspec.json").read_text())
            self.assertEqual((ts["schema"], ts["task_key"], ts["track"]),
                             ("eo-taskspec/1", "tabletennis-match-athlete", "athlete"))
            self.assertNotIn("legacy", meta)
            # a task built on a generated one rewrites its TaskSpec (tools/pilots/soccer_joint/make_v5_tasks.py)
            spec2 = dict(spec, id="other-standard")
            sha2 = g.write_taskspec(out, spec2)
            meta2 = tomllib.loads((out / "task.toml").read_text())["metadata"]
            self.assertEqual((meta2["taskspec"]["id"], meta2["taskspec"]["sha256"]), ("other-standard", sha2))
            self.assertEqual((out / "task.toml").read_text().count("[metadata.taskspec]"), 1)

    def test_review_source(self):
        d, t = tt()
        self.assertEqual(g.sim_env(d, t)["RO_READY_FROM_SHELL"], "1")       # the lead 10-21: shell (rule 3)
        t["options"] = {"review_source": "seat"}                            # the research variant, by option
        self.assertEqual(g.sim_env(d, t)["RO_READY_FROM_SHELL"], "0")

    def test_open_package_states_the_access_window(self):
        """FWTEST 10-19: a package-1 (open) task with practice.access != throughout says when the practice service
        closes or pauses; throughout: available before, during and after play."""
        d, t = tt()
        ts_text = lambda d, t: instruction_of(d, t, TT_HIGH)      # noqa: E731
        self.assertIn("It is available before, during and after play.", ts_text(d, t))
        for access, words in (("preparation", "closes when the match starts"),
                              ("preparation_review", "is open while you prepare and in every review")):
            t["options"] = {"practice_access": access, "practice_package": "open"}
            self.assertIn(words, ts_text(d, t))

    def test_variant_written(self):
        d, t = tt()
        with tempfile.TemporaryDirectory() as tmp:
            rc = g.main(["--out", tmp, "--task", TT_HIGH, "--variant", "practice.access=preparation", TT])
            self.assertEqual(rc, 0)
            out = Path(tmp) / f"{TT_HIGH}__access-preparation"
            spec = json.loads((out / "environment" / "sim" / "taskspec.json").read_text())
            self.assertEqual((spec["id"], spec["variant_of"], spec["arm"]),
                             (out.name, TT_HIGH, {"practice.access": "preparation"}))
            self.assertIn(f'name = "robot-coding-bench/{out.name}"', (out / "task.toml").read_text())
            # Harbor's task name rule (harbor.models.task.config: "org/name", letters, digits, -, _, .; no leading
            # dot, no ".."): a tilde variant was refused, so Harbor could run no experiment arm (FWTEST 10-19)
            name = re.search(r'^name = "([^"]+)"', (out / "task.toml").read_text(), re.M).group(1)
            self.assertRegex(name, r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*/[A-Za-z0-9_-][A-Za-z0-9_.-]*$")
            self.assertNotIn("..", name)
            self.assertTrue((out / "README.md").read_text().startswith(f"# {out.name}\n"))
            with self.assertRaises(SystemExit):        # never into tasks/
                g.main(["--task", TT_HIGH, "--variant", "practice.access=preparation", TT])

    def test_legacy_marked(self):
        d = sportlib.decl("javelin")
        tid, t = next((i, x) for i, x in g.tasks_of("javelin") if x.get("action_level") == "low")
        self.assertTrue(g.legacy(d, t))
        self.assertIn("legacy = true", g.task_toml(d, t, tid))
        hd = copy.deepcopy(d)
        tid_h, th = next((i, x) for i, x in g.tasks_of("javelin") if x.get("action_level", "high") == "high")
        self.assertFalse(g.legacy(hd, th))


class TaskEntryDecl(unittest.TestCase):
    """A [[tasks]] entry's own `timing` (task_decl: one track's longer preparation) and [modes.low] oracle_files (the
    files an open oracle's module loads, copied into solution/ only)."""

    def test_entry_timing_over_the_sport(self):
        d, t = tt(TT_LOW)
        self.assertIs(g.task_decl(d, t), d)
        e = dict(t, timing={"prepare_timeout_s": 7200})
        dd = g.task_decl(d, e)
        self.assertEqual(dd["timing"]["prepare_timeout_s"], 7200)
        self.assertEqual({k: v for k, v in dd["timing"].items() if k != "prepare_timeout_s"},
                         {k: v for k, v in d["timing"].items() if k != "prepare_timeout_s"})
        self.assertEqual(d["timing"]["prepare_timeout_s"], 1800)            # the sport's own stays
        self.assertEqual(g.taskspec(dd, e, TT_LOW)["timing"]["prepare_s"], 7200)

    def test_entry_observation_over_the_sport(self):
        """BMX1 10-30: one track's every-step camera at x1 (camera_model, latency_steps, world_cpu) in its entry."""
        d, t = tt(TT_LOW)
        e = dict(t, observation={"camera_model": "stream", "latency_steps": 4, "world_cpu": True})
        dd = g.task_decl(d, e)
        self.assertEqual(dd["observation"]["latency_steps"], 4)
        self.assertEqual(dd["observation"]["camera_model"], "stream")
        self.assertEqual(dd["observation"]["fields"], d["observation"]["fields"])     # the rest is the sport's
        self.assertNotEqual(d["observation"].get("camera_model"), "stream")    # the sport's own stays
        from framework.task import spec as task_spec
        facts = {"seats": {"A": {"cameras": [{"name": "c1", "width": 480, "height": 360}]}},
                 "view": {"view_steps": [0, 6, 12, 18]}}
        req = task_spec.cameras_of(facts, "A", 0.01, True, [], 5)
        self.assertEqual((req[0]["history"], req[0]["rate_hz"]), (4, round(1 / 0.06, 6)))
        st = task_spec.cameras_of(facts, "A", 0.01, True, [], 4, stream=True)
        self.assertEqual((st[0]["history"], st[0]["rate_hz"], st[0]["latency_steps"]), (1, 100.0, 4))

    def test_written_task_and_oracle_files(self):
        from unittest import mock
        d, t = tt(TT_LOW)
        rel = "seat/robot_only.xml"
        d2 = copy.deepcopy(d)
        d2["modes"]["low"]["oracle_files"] = [rel]
        e = dict(t, timing={"prepare_timeout_s": 7200})
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(g.sportlib, "decl", lambda s: d2):
            out = g.write_task(TT, TT_LOW, e, Path(tmp))
            spec = json.loads((out / "tests" / "taskspec.json").read_text())
            self.assertEqual(spec["timing"]["prepare_s"], 7200)
            self.assertEqual((out / "solution" / rel).read_bytes(), (sportlib.SPORTS / TT / rel).read_bytes())


class ReviewWindows(unittest.TestCase):
    """REVIEWWIN 11-04 (core 0.5.29): the review windows the world enforces (core/realtime.py review_window over the
    runtime file environment/sim/taskspec.json, ro-taskspec/1) equal the Task's TaskSpec (review.window_s and
    review.windows_s, which the instruction states) for every generated task. Before, the runtime file carried no
    review.windows_s and a 600 s half time ran at review_s (HSL 120 s, SSL 300 s)."""

    def test_world_windows_equal_the_taskspec_for_every_task(self):
        sys.path.insert(0, str(g.REPO))
        from core.realtime import RealtimeService
        from types import SimpleNamespace
        T = g.core_taskspec()
        n = with_windows = 0
        with tempfile.TemporaryDirectory() as tmp:
            for sport in g.generated_sports([]):
                for tid, t in g.tasks_of(sport):
                    d = g.task_decl(sportlib.decl(sport), t)
                    rv = g.task_v1(d, t, tid)["ts"]["review"]
                    if rv.get("after") != "unit":
                        continue                                   # turn-based: no unit reviews
                    path = Path(tmp) / f"{tid}.json"
                    path.write_text(json.dumps(g.taskspec(d, t, tid)))
                    T.reset()
                    ts = T.load({"RO_TASKSPEC": str(path)})
                    world = SimpleNamespace(ts=ts)
                    want = {r: float(v) for r, v in (rv.get("windows_s") or {}).items()}
                    for reason in (None, "goal", "unit", "regulation", *want):
                        with self.subTest(task=tid, reason=reason):
                            self.assertEqual(RealtimeService.review_window(world, reason),
                                             want.get(reason, float(rv["window_s"])))
                    n += 1
                    with_windows += bool(want)
        T.reset()
        self.assertGreater(n, 50)
        self.assertGreater(with_windows, 0)                        # soccer_hsl, soccer_ssl, flagfootball, sim3d

    def test_runtime_file_reads_its_windows(self):
        T = g.core_taskspec()
        self.assertEqual(T.read_ro({"review": {"windows_s": {"half_time": 600}}})["review"],
                         {"windows_s": {"half_time": 600}})
        self.assertEqual(T.read_ro({})["review"], {})
        with self.assertRaises(ValueError):
            T.read_ro({"review": {"windows_s": {"half_time": -1}}})


class PersistentSeating(unittest.TestCase):
    def test_persistent_only_one_seat_per_side(self):
        """Decided 10-21 (fwspec decision 13): persistent v1 only for formats with one seat per side; a coach match
        (one seat commanding all of its side's robots) is one seat. A persistent team task fails the generation."""
        d = sportlib.decl("soccer")
        tid, t = next((i, x) for i, x in g.tasks_of("soccer") if x["format"] == "team")
        with self.assertRaises(ValueError) as cm:
            g.task_context(d, dict(t, _continuity="persistent"), tid)
        self.assertIn("one seat per side", str(cm.exception))
        d, t = tt(TT_HIGH)                                     # one seat per side: fine
        g.persistent_seating(d, dict(t, _continuity="persistent"))
        tid, t = next((i, x) for i, x in g.tasks_of("soccer") if x["format"] == "duel")   # a coach duel: one seat
        g.persistent_seating(sportlib.decl("soccer"), dict(t, _continuity="persistent"))  # commands both robots


class SolveSession(unittest.TestCase):
    def test_v5_solve_opens_the_session_first(self):
        """FWTEST 10-19: tools/pilots/soccer_joint/make_v5_tasks.py rewrote solve.sh without the session line every generated
        solve.sh starts with (the oracle seat's arrival at the start barrier)."""
        import subprocess
        sd = sportlib.decl("soccer")
        if not any(g.has_sidecar(sd, t) for _, t in g.tasks_of("soccer")):
            # gen-2 (design review D5): a practice sidecar mounts only the public list and soccer's world is still in a
            # private file (soccer.py), so its tasks have no practice service; the v5 pilot builds on one
            # (tools/pilots/soccer_joint/make_pilot_tasks.py compose). Back with the soccer split (no black-box sidecar:
            # decided 10-21, practice shows public content only).
            self.skipTest("soccer has no practice sidecar (public-only sidecars, soccer.py not split)")
        v5 = TOOLS / "pilots" / "soccer_joint"
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, "make_v5_tasks.py", tmp, "--level", "2"], cwd=v5, capture_output=True,
                               text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            for tier in ("cpu", "gpu"):
                lines = (Path(tmp) / f"soccer-joint-v5-match-{tier}" / "solution" / "solve.sh").read_text().splitlines()
                cmds = [x for x in lines if x.strip() and not x.startswith("#") and not x.startswith("set ")]
                self.assertEqual(cmds[0] + "\n", g.SESSION_LINE)


def instruction_of(d, t, tid) -> str:
    """The instruction the generator writes for a task (gen-2: framework/task/instruction.py from the TaskSpec)."""
    ctx = g.task_context(d, t, tid)
    from framework.task import instruction, rules, spec
    ts, _ = spec.build(ctx)
    return instruction.render(ts, d, t, ctx)


class RacePrompt(unittest.TestCase):
    def test_race_prompt_names_the_field(self):
        """FWRACE 10-20: a race (more than two sides) must not be described as a duel; the opponent category comes
        from the slot structure (instruction_design_1020.md §6)."""
        d = sportlib.decl("racing")
        tasks = dict(g.tasks_of("racing"))
        race = instruction_of(d, tasks["racing-race-wallclock-program-standard"], "racing-race-wallclock-program-standard")
        self.assertIn("You compete against three other AI agents, one per side, each with the same robot as yours.",
                      race)
        self.assertIn(f"# {d['sport']['title']} · Field of 4 · Engineer track", race)   # decided 10-21: racing is Engineer
        self.assertIn("Your opponents' pseudonyms for this match are in `game spec`.", race)   # the category once (10-30)
        duel = instruction_of(d, tasks["racing-duel-wallclock-program-standard"], "racing-duel-wallclock-program-standard")
        self.assertIn("Your opponent is another AI agent", duel)


class Stale(unittest.TestCase):
    def test_stale_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "STALE"
            f.write_text("# comment\na-standard\n\nb-standard  # why\n")
            self.assertEqual(g.stale_ids(f), {"a-standard", "b-standard"})
            self.assertEqual(g.stale_ids(Path(tmp) / "none"), set())

    def test_check_does_not_fail_on_stale(self):
        """`generate.py check` of one sport: every DIFF task listed in STALE -> exit 0; one not listed -> 1."""
        root = g.out_root(TT)
        ids = [tid for tid, _ in g.tasks_of(TT)]
        with tempfile.TemporaryDirectory() as tmp:
            diff = [tid for tid in ids if not (root / tid).is_dir() or g.same_tree(
                root / tid, g.write_task(TT, tid, dict(g.tasks_of(TT))[tid], Path(tmp)))]
        if not diff:
            self.skipTest("every tabletennis task is up to date")
        self.assertEqual(g.check([TT], set(ids)), 0)
        self.assertEqual(g.check([TT], set(ids) - {diff[0]}), 1)


class SandboxSmoke(unittest.TestCase):
    def test_smoke_world_is_one_the_task_offers(self):
        """FWREGEN 10-20: the seat image's build-time smoke test built rp.new(0) (opponent "none") in every open task;
        the high-level table-tennis duel offers only "self" ([devworld] opponents_by_format), so the image did not
        build. Every open task's sandbox opponents must be ones its practice world offers, and the smoke test builds
        the first of them."""
        n = 0
        for sport in sportlib.names():
            d = sportlib.decl(sport)
            for tid, t in g.tasks_of(sport):
                if not g.pkg_open(d, t):
                    continue
                dw = g.devworld(d, t)
                opps = g.sandbox_opponents(d, t, dw)
                self.assertTrue(opps, tid)
                self.assertTrue(set(opps) <= set(dw["opponents"]), (tid, opps, dw["opponents"]))
                layers = g.sandbox_layers(d, t)
                call = "rp.new(0)" if opps[0] == "none" else f"rp.new(0, '{opps[0]}')"
                self.assertIn(f"w = {call};", g.sandbox_smoke(d, t), tid)     # gen-2: run as the seat's user
                self.assertIn(f'RO_SANDBOX_OPPONENTS="{",".join(opps)}"', layers, tid)
                n += 1
        self.assertGreater(n, 0)
        d, t = tt("tabletennis-duel-wallclock-program-standard")
        self.assertEqual(g.sandbox_opponents(d, t, g.devworld(d, t)), ["self"])
        d, t = tt(TT_LOW)
        self.assertEqual(g.sandbox_opponents(d, t, g.devworld(d, t)), ["none"])    # unchanged where "none" is offered


class BlasThreads(unittest.TestCase):
    def test_player_image_caps_numeric_threads_at_the_seat_cpus(self):
        """FWREGEN 10-20: without a cap numpy's OpenBLAS starts one thread per host CPU in a 2-CPU (quota) seat and a
        1.5 s solve took hours (the full-size F1 reference player). Every written player image sets the three
        thread variables to the seat's CPUs (TaskSpec resource.cpus), before ENV SEAT."""
        n = 0
        for sport in sportlib.names():
            d = sportlib.decl(sport)
            root = g.out_root(sport)
            for tid, t in g.tasks_of(sport):
                if tid in g.stale_ids() or not (root / tid).is_dir():
                    continue
                seats = d["formats"][t["format"]]["seats"]
                df = (root / tid / "environment" / ("Dockerfile" if len(seats) == 1 else "seat/Dockerfile")).read_text()
                c = g.resource(d, t)["cpus"]
                line = f"ENV OMP_NUM_THREADS={c} OPENBLAS_NUM_THREADS={c} MKL_NUM_THREADS={c}\n"
                self.assertIn(line + f"ENV SEAT={seats[0]}\n", df, tid)
                spec = json.loads((root / tid / "environment" / "sim" / "taskspec.json").read_text())
                self.assertEqual(spec["resource"]["cpus"], c, tid)
                n += 1
        self.assertGreater(n, 50)



class FastGame(unittest.TestCase):
    def test_seat_game_is_a_launcher_of_the_compiled_ro_game(self):
        """CLIFAST 10-30 (core 0.5.3): the seat's `game` is a short launcher (-S) of ro_game, core/game.py with the
        shortcuts and the seat settings' declared defaults filled in; the image compiles ro_game, ro_client and
        ro_taskspec once (the seat user cannot write site-packages)."""
        d, t = tt()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(TT, TT_HIGH, t, Path(tmp))
            env = out / "environment"
            seat = env if (env / "game").is_file() else env / "seat"
            self.assertEqual((seat / "game").read_text(), g.game_launcher())
            self.assertTrue((seat / "game").read_text().startswith(f"#!{g.SEAT_PYTHON} -S\n"))
            src = (seat / "ro_game.py").read_text()
            self.assertNotIn("@@", src)
            self.assertIn(f"SEAT_ENV = '{g.seat_env_literal()}'", src)
            from core import taskspec
            self.assertEqual(json.loads(g.seat_env_literal()), taskspec.seat_defaults())
            df = (seat / "Dockerfile").read_text()
            self.assertIn("COPY game /usr/local/bin/game\n", df)
            self.assertIn(f"COPY ro_game.py {g.SEAT_SITE}/ro_game.py\n" + g.GAME_COMPILE, df)
            self.assertLess(df.index(g.GAME_COMPILE), df.index("USER "))


class Draws(unittest.TestCase):
    def test_world_gets_ro_draws_only_with_a_draw_point(self):
        """core 0.5.2: the Runner's RO_DRAWS reaches the world only of a sport with a draw point ([tiebreaks]
        draw_after), so the other Tasks' compose files are unchanged; the TaskSpec says where a draw stands."""
        d, t = tt(TT_LOW)
        self.assertNotIn("RO_DRAWS", g.sim_env(d, t))
        d2 = copy.deepcopy(d)
        d2.setdefault("tiebreaks", {})["draw_after"] = (d2["tiebreaks"].get("order") or ["points"])[0]
        self.assertEqual(g.sim_env(d2, t)["RO_DRAWS"], "${RO_DRAWS:-}")


class KitBase(unittest.TestCase):
    """A seat with the GPU training kit starts FROM eai-train-base (the python base + the kit's /opt/train as one
    shared layer) instead of copying /opt/train in every seat build."""

    def test_seat_base(self):
        self.assertEqual(g.seat_base({"seat": {"low": {"train_kit": True}}}, {"action_level": "low"}), g.kit_base_image())
        self.assertEqual(g.seat_base({"seat": {"low": {}}}, {"action_level": "low"}), g.PY_IMAGE)
        self.assertEqual(g.seat_base({}, {"action_level": "high"}), g.PY_IMAGE)

    def test_base_image_recipe(self):
        d = g.REPO / "tools" / "images"
        self.assertEqual((d / "train-base" / "VERSION").read_text().strip(),
                         (d / "train-kit" / "VERSION").read_text().strip())
        froms = re.findall(r"^FROM\s+(\S+)", (d / "train-base" / "Dockerfile").read_text(), re.M)
        self.assertEqual(froms, [g.kit_image(), g.PY_IMAGE])

    def test_no_copy_of_opt_train_in_the_seat(self):
        with tempfile.TemporaryDirectory() as t:
            src = g.REPO / "sports" / TT
            d, tk = tt(TT_LOW)
            d = copy.deepcopy(d)
            d.setdefault("seat", {}).setdefault("low", {})["train_kit"] = True
            out = g.seat_layers(src, d, dict(tk, action_level="low"), Path(t))
            self.assertNotIn("/opt/train /opt/train", out)
            self.assertIn("/opt/train/kitcheck.py", out)


class Policies(unittest.TestCase):
    """[seat.low] policies (Chi 10-31): the Engineer seat's preset platform policies, one list checked against the
    robot library's catalog (bodies/policies.toml): listed files allowed, unlisted ones refused, the commands of an
    unlisted policy refused, one chapter-5 line per listed policy and none for an empty list, the list recorded."""
    G1 = "discus"
    HSL = "soccer_hsl"

    def g1(self):
        d = copy.deepcopy(sportlib.decl(self.G1))
        t = next(dict(x) for _, x in g.tasks_of(self.G1) if x.get("track") == "engineer")
        return d, t, g.task_id(d, t)

    def test_sport_bodies(self):
        self.assertEqual(g.sport_bodies(sportlib.decl(self.HSL)), ["booster_t1_23dof", "booster_t2"])
        self.assertEqual(g.sport_bodies(sportlib.decl(self.G1)), ["unitree_g1"])
        self.assertEqual(g.sport_bodies(sportlib.decl("soccer")), ["booster_t1"])

    def test_listed_allowed_unlisted_refused(self):
        d, t, _ = self.g1()
        ids = list(d["seat"]["low"]["policies"])
        self.assertEqual(g.policy_problems(d, t, ["walk", "plan"]), [])
        d["seat"]["low"]["policies"] = [x for x in ids if x != "g1_kick"]          # kick.py stays in the seat
        bad = g.policy_problems(d, t, ["walk"])
        self.assertTrue(any("kick.py" in x and "g1_kick" in x and "does not list" in x for x in bad), bad)
        d["seat"]["low"]["policies"] = []
        bad = g.policy_problems(d, t, ["walk"])
        for pid in ("falcon", "agile", "unitree_walk", "g1_kick"):
            self.assertTrue(any(f"platform policy {pid}" in x for x in bad), (pid, bad))
        self.assertTrue(any("offers `walk`" in x for x in bad), bad)              # the command of an unlisted policy
        with self.assertRaises(ValueError):
            g.policy_context(d, t, ["walk"])

    def test_listed_files_must_be_in_the_seat(self):
        d, t, _ = self.g1()
        files = d["seat"]["low"]["files"]
        d["seat"]["low"]["files"] = {k: v for k, v in files.items() if not v.endswith("agile.py")}
        bad = g.policy_problems(d, t, ["walk"])
        self.assertTrue(any("lists 'agile'" in x and "agile.py" in x for x in bad), bad)

    def test_unknown_or_unfitting_id(self):
        d, t, _ = self.g1()
        d["seat"]["low"]["policies"] = ["hsl_loco"]
        self.assertTrue(any("not this sport's bodies" in x for x in g.policy_problems(d, t)))
        d["seat"]["low"]["policies"] = ["nope"]
        self.assertTrue(any("unknown policy" in x for x in g.policy_problems(d, t)))

    def test_empty_list_no_policy_lines(self):
        d = sportlib.decl(self.HSL)
        tid, t = next((i, dict(x)) for i, x in g.tasks_of(self.HSL) if x.get("track") == "engineer")
        self.assertEqual(g.seat_policies(d, t), [])
        ctx = g.task_context(d, t, tid)
        self.assertEqual((ctx["policies"], ctx["policy_prompts"], ctx["policy_records"]), ([], [], []))
        text = instruction_of(d, t, tid)
        self.assertNotIn("Platform policy", text)
        self.assertNotIn("policy", text.split("## 5.")[1].split("## 6.")[0].replace("policies and their", ""))
        from framework.task import spec
        ts, _ = spec.build(ctx)
        self.assertEqual(ts["tools"]["policies"], [])
        self.assertEqual(g.taskspec(d, t, tid)["policies"], [])

    def test_listed_lines_and_lint(self):
        from framework.task import prompt_lint, spec
        d, t, tid = self.g1()
        ctx = g.task_context(d, t, tid)
        ts, _ = spec.build(ctx)
        text = instruction_of(d, t, tid)
        lines = [x for x in text.splitlines() if x.startswith("- Platform policy: ")]
        self.assertEqual(len(lines), len(d["seat"]["low"]["policies"]))
        self.assertTrue(lines[0].startswith("- Platform policy: FALCON"))
        self.assertEqual(ts["tools"]["policies"], d["seat"]["low"]["policies"])
        self.assertEqual([r["id"] for r in ctx["policy_records"]], d["seat"]["low"]["policies"])
        probs = [x for x in prompt_lint.lint(text, ts, d, t, ctx) if "platform polic" in x]
        self.assertEqual(probs, [])
        cut = text.replace(lines[1] + "\n", "")
        self.assertTrue([x for x in prompt_lint.lint(cut, ts, d, t, ctx) if "platform policy lines" in x])

    def test_athlete_task_has_none(self):
        d = sportlib.decl(self.G1)
        tid, t = next((i, dict(x)) for i, x in g.tasks_of(self.G1) if x.get("track") == "athlete")
        self.assertIsNone(g.seat_policies(d, t))
        self.assertNotIn("policies", g.taskspec(d, t, tid))
        self.assertIsNone(g.task_context(d, t, tid)["policies"])



class RequestLimit(unittest.TestCase):
    def test_request_max_kib(self):
        """core 0.5.20 (REQLIMIT, Chi 11-02): sport.toml [limits] request_max_kib. Undeclared: 64 KiB and no
        instruction line (every task as before); declared with `measured` (64 to 1024): one instruction line with the
        value; above the cap, below 64 or without `measured`: the generator refuses the sport (no task written)."""
        d, t = tt()
        self.assertEqual(g.request_max_kib(d), 64)
        self.assertNotIn("request's JSON body", instruction_of(d, t, TT_HIGH))
        d2 = {**copy.deepcopy(d), "limits": {"request_max_kib": 256, "measured": "R-1: x1 lag p99 3 ms at 250 KiB"}}
        self.assertEqual(g.request_max_kib(d2), 256)
        self.assertIn("- One request's JSON body may be up to 256 KiB (`game spec`: request_limits.body_max_kib); "
                      "a larger one is refused.", instruction_of(d2, t, TT_HIGH))
        d64 = {**copy.deepcopy(d), "limits": {"request_max_kib": 64, "measured": "x"}}
        self.assertNotIn("request's JSON body", instruction_of(d64, t, TT_HIGH))
        for bad, says in (({"request_max_kib": 2048, "measured": "x"}, "1024"),
                          ({"request_max_kib": 32, "measured": "x"}, "from 64"),
                          ({"request_max_kib": 256}, "measured"),
                          ({"request_max_kib": 256, "measured": ""}, "measured")):
            with self.assertRaises(ValueError, msg=bad) as cm:
                g.request_max_kib({**d, "limits": bad})
            self.assertIn(says, str(cm.exception))
            self.assertIn(TT, str(cm.exception))
        import generate as gen_mod                 # write_task refuses before writing anything
        orig = sportlib.decl
        try:
            gen_mod.sportlib.decl = lambda name: {**orig(name), "limits": {"request_max_kib": 4096, "measured": "x"}}
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                g.write_task(TT, TT_HIGH, t, Path(tmp))
        finally:
            gen_mod.sportlib.decl = orig


if __name__ == "__main__":
    unittest.main()
