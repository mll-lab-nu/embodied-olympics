#!/usr/bin/env python3
"""Unit tests of the generator (gen-2; tools/generate.py): the options and their precedence, --variant, the runtime
options file (environment/sim/taskspec.json = tests/taskspec.json with task.toml [metadata.taskspec]), the Task's own
files (TaskSpec v1, instruction, lock, release; framework/task/tests/test_task.py tests the library), the compose
mapping (RO_T0, RO_AGENT_SHELLS, RO_READY_FROM_SHELL, the pinned image, the seat's privileges, the sidecar's mount),
solve.sh's session, the legacy marking and `generate.py check` with tasks/STALE. No docker.

    python3.11+ tools/tests/test_generate.py
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import tomllib
import unittest
from unittest import mock
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import generate as g  # noqa: E402
import sportlib  # noqa: E402

BED = "badminton_g1"                     # the generator's test bed: a realtime racket sport, duel + match, both tracks
BED_HIGH = "badminton_g1-match-athlete-standard"
BED_LOW = "badminton_g1-duel-engineer-standard"


def bed(tid=BED_HIGH):
    return sportlib.decl(BED), dict(dict(g.tasks_of(BED))[tid])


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
        d, t = bed()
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
        d, t = bed()
        o = g.task_options(d, t)
        self.assertEqual(set(o), set(g.core_taskspec().DEFAULTS))
        # the lead's decision 10-21 (rule 3): review.source = shell, the review written by the model itself (it was
        # seat, any process of the seat, from the start-barrier decision until then); 10-24: final_program =
        # post_match, the controller.toml request after the final whistle (core 0.4.9)
        self.assertEqual((o["timing.t0"], o["review.source"], o["final_program"], o["act.limits"]),
                         ("barrier", "shell", "post_match", "derived"))
        self.assertEqual(o["timing.slowdown"], 20.0)                    # [timing] slowdown
        cd = sportlib.decl("curling_g1")                                 # turn-based: no slowdown
        ct = dict(g.tasks_of("curling_g1"))["curling_g1-match-engineer-standard"]
        self.assertIsNone(g.task_options(cd, ct)["timing.slowdown"])
        with self.assertRaises(ValueError):
            g.task_options(cd, dict(ct, _variant={"timing.slowdown": 5}))
        sd = sportlib.decl("soccer_hsl")                                 # a task without a practice world
        st = dict(g.tasks_of("soccer_hsl"))["soccer_hsl-match-athlete-standard"]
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
        d, t = bed()
        spec = g.taskspec(d, t, BED_HIGH)
        for k in ("schema", "id", "variant_of", "arm", "sport", "revision", "core", "generator", "track", "format",
                  "seats", "sides", "level", "protocol", "resource", "timing", "options", "practice", "seed_cell"):
            self.assertIn(k, spec)
        self.assertEqual(spec["schema"], "ro-taskspec/1")
        self.assertEqual(spec["generator"], g.GENERATOR)
        self.assertEqual(spec["track"], "athlete")
        self.assertEqual(spec["timing"]["prepare_s"], d["timing"]["start_timeout_s"])
        self.assertIsNone(spec["timing"]["clock_s"])
        self.assertEqual(g.taskspec(*bed(BED_LOW), BED_LOW)["track"], "engineer")

    def test_written_task(self):
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_HIGH, t, Path(tmp))
            a = (out / "environment" / "sim" / "taskspec.json").read_bytes()
            self.assertEqual(a, (out / "tests" / "taskspec.json").read_bytes())
            meta = tomllib.loads((out / "task.toml").read_text())["metadata"]
            self.assertEqual(meta["taskspec"]["sha256"], hashlib.sha256(a).hexdigest())
            self.assertEqual(meta["taskspec"]["id"], BED_HIGH)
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
                             ("eo-taskspec/1", "badminton-g1-match-athlete", "athlete"))
            self.assertNotIn("legacy", meta)
            # a task built on a generated one rewrites its TaskSpec
            spec2 = dict(spec, id="other-standard")
            sha2 = g.write_taskspec(out, spec2)
            meta2 = tomllib.loads((out / "task.toml").read_text())["metadata"]
            self.assertEqual((meta2["taskspec"]["id"], meta2["taskspec"]["sha256"]), ("other-standard", sha2))
            self.assertEqual((out / "task.toml").read_text().count("[metadata.taskspec]"), 1)

    def test_review_source(self):
        d, t = bed()
        self.assertEqual(g.sim_env(d, t)["RO_READY_FROM_SHELL"], "1")       # the lead 10-21: shell (rule 3)
        t["options"] = {"review_source": "seat"}                            # the research variant, by option
        self.assertEqual(g.sim_env(d, t)["RO_READY_FROM_SHELL"], "0")

    def test_open_package_states_the_access_window(self):
        """A package-1 (open) task with practice.access != throughout says when the practice service
        closes or pauses; throughout: available before, during and after play."""
        d, t = bed()
        ts_text = lambda d, t: instruction_of(d, t, BED_HIGH)      # noqa: E731
        self.assertIn("It is available before, during and after play.", ts_text(d, t))
        for access, words in (("preparation", "closes when the match starts"),
                              ("preparation_review", "is open while you prepare and in every review")):
            t["options"] = {"practice_access": access, "practice_package": "open"}
            self.assertIn(words, ts_text(d, t))

    def test_variant_written(self):
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            rc = g.main(["--out", tmp, "--task", BED_HIGH, "--variant", "practice.access=preparation", BED])
            self.assertEqual(rc, 0)
            out = Path(tmp) / f"{BED_HIGH}__access-preparation"
            spec = json.loads((out / "environment" / "sim" / "taskspec.json").read_text())
            self.assertEqual((spec["id"], spec["variant_of"], spec["arm"]),
                             (out.name, BED_HIGH, {"practice.access": "preparation"}))
            self.assertIn(f'name = "robot-coding-bench/{out.name}"', (out / "task.toml").read_text())
            # Harbor's task name rule (harbor.models.task.config: "org/name", letters, digits, -, _, .; no leading
            # dot, no ".."): a tilde variant was refused, so Harbor could run no experiment arm
            name = re.search(r'^name = "([^"]+)"', (out / "task.toml").read_text(), re.M).group(1)
            self.assertRegex(name, r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*/[A-Za-z0-9_-][A-Za-z0-9_.-]*$")
            self.assertNotIn("..", name)
            self.assertTrue((out / "README.md").read_text().startswith(f"# {out.name}\n"))
            with self.assertRaises(SystemExit):        # never into tasks/
                g.main(["--task", BED_HIGH, "--variant", "practice.access=preparation", BED])

    def test_legacy_marked(self):
        # a skill-contract low task ([modes.low] official = "skill"): no sport declares one since basketball3x3
        # moved to open robot control (low-15); its declaration keeps the throw's skill contract (deliverable, cases,
        # evaluator), so its low task with the official mode set back to "skill" is one
        d = sportlib.decl("basketball3x3")
        d["modes"]["low"]["official"] = "skill"
        tid, t = next((i, x) for i, x in g.tasks_of("basketball3x3") if x.get("action_level") == "low")
        self.assertTrue(g.legacy(d, t))
        self.assertIn("legacy = true", g.task_toml(d, t, tid))
        self.assertFalse(g.legacy(*bed(BED_HIGH)))                      # the high level
        self.assertFalse(g.legacy(*bed(BED_LOW)))                       # open robot control (official = "open")


class TaskEntryDecl(unittest.TestCase):
    """A [[tasks]] entry's own `timing` (task_decl: one track's longer preparation) and [modes.low] oracle_files (the
    files an open oracle's module loads, copied into solution/ only)."""

    def test_entry_timing_over_the_sport(self):
        d, t = bed(BED_HIGH)                                            # an entry without its own timing
        self.assertIs(g.task_decl(d, t), d)
        e = dict(t, timing={"start_timeout_s": 5400})
        dd = g.task_decl(d, e)
        self.assertEqual(dd["timing"]["start_timeout_s"], 5400)
        self.assertEqual({k: v for k, v in dd["timing"].items() if k != "start_timeout_s"},
                         {k: v for k, v in d["timing"].items() if k != "start_timeout_s"})
        self.assertEqual(d["timing"]["start_timeout_s"], 1800)              # the sport's own stays
        self.assertEqual(g.taskspec(dd, e, BED_HIGH)["timing"]["prepare_s"], 5400)
        d, t = bed(BED_LOW)                                             # the Engineer entries' longer preparation
        self.assertEqual(t["timing"], {"start_timeout_s": 7200})
        self.assertEqual(g.taskspec(g.task_decl(d, t), t, BED_LOW)["timing"]["prepare_s"], 7200)

    def test_entry_observation_over_the_sport(self):
        """One track's every-step camera at x1 (camera_model, latency_steps, world_cpu) in its entry."""
        d, t = bed(BED_LOW)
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
        d, t = bed(BED_LOW)
        rel = "seat/g1_badminton_chain.json"
        d2 = copy.deepcopy(d)
        d2["modes"]["low"]["oracle_files"] = [rel]
        e = dict(t, timing={"start_timeout_s": 5400})
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(g.sportlib, "decl", lambda s: d2):
            out = g.write_task(BED, BED_LOW, e, Path(tmp))
            spec = json.loads((out / "tests" / "taskspec.json").read_text())
            self.assertEqual(spec["timing"]["prepare_s"], 5400)
            self.assertEqual((out / "solution" / rel).read_bytes(), (sportlib.SPORTS / BED / rel).read_bytes())


class ReviewWindows(unittest.TestCase):
    """Core 0.5.29: the review windows the world enforces (core/realtime.py review_window over the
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
        self.assertGreater(with_windows, 0)                        # soccer_hsl, soccer_ssl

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
        d = sportlib.decl("soccer_hsl")
        tid, t = next((i, x) for i, x in g.tasks_of("soccer_hsl") if x["format"] == "team")
        with self.assertRaises(ValueError) as cm:
            g.task_context(d, dict(t, _continuity="persistent"), tid)
        self.assertIn("one seat per side", str(cm.exception))
        d, t = bed(BED_HIGH)                                     # one seat per side: fine
        g.persistent_seating(d, dict(t, _continuity="persistent"))
        bv = sportlib.decl("beachvolleyball")                    # a coach duel: one seat commands both robots
        tid, t = next((i, x) for i, x in g.tasks_of("beachvolleyball") if x["format"] == "duel")
        self.assertEqual(len(bv["formats"]["duel"]["seats"]), 2)
        g.persistent_seating(bv, dict(t, _continuity="persistent"))


def instruction_of(d, t, tid) -> str:
    """The instruction the generator writes for a task (gen-2: framework/task/instruction.py from the TaskSpec)."""
    ctx = g.task_context(d, t, tid)
    from framework.task import instruction, rules, spec
    ts, _ = spec.build(ctx)
    return instruction.render(ts, d, t, ctx)


class RacePrompt(unittest.TestCase):
    def test_race_prompt_names_the_field(self):
        """A race (more than two sides) must not be described as a duel; the opponent category comes
        from the slot structure (instruction_design_1020.md §6)."""
        d = sportlib.decl("racing_full")
        tasks = dict(g.tasks_of("racing_full"))
        tid = "racing_full-race-engineer-standard"
        race = instruction_of(d, tasks[tid], tid)
        self.assertIn("You compete against five other AI agents, one per side, each with the same robot as yours.",
                      race)
        self.assertIn(f"# {d['sport']['title']} · Field of 6 · Engineer track", race)   # racing_full is Engineer only
        self.assertIn("Your opponents' pseudonyms for this match are in `game spec`.", race)   # the category once (10-30)
        self.assertNotIn("Your opponent is another AI agent", race)
        dd = sportlib.decl("drone")                                       # the same generator, a two-seat duel
        tid = "drone-duel-athlete-standard"
        duel = instruction_of(dd, dict(g.tasks_of("drone"))[tid], tid)
        self.assertIn("Your opponent is another AI agent", duel)


class ComposeCredentials(unittest.TestCase):
    """The v1 compose contract: every Task's compose file passes the same 17 credential names (8 of them per seat
    only), whatever rows players.toml has; a row outside the contract stops the generator with what to do."""

    def test_the_contract_is_frozen(self):
        self.assertEqual(len(g.COMPOSE_CREDENTIALS), 17)
        self.assertEqual(g.credentials(), sorted(g.COMPOSE_CREDENTIALS))
        self.assertEqual(len(g.seat_only_credentials()), 8)
        self.assertLessEqual(g.seat_only_credentials(), set(g.COMPOSE_CREDENTIALS))
        self.assertEqual(g.credential_problems(), [])                       # every row of players.toml is inside it

    def test_a_row_outside_the_contract_is_refused(self):
        rows = [{"id": "new", "account_env": ["ACME_API_KEY"]},
                {"id": "seatless", "account_env": ["CODEX_ACCESS_TOKEN", "CODEX_ACCOUNT_ID"]},
                {"id": "seat", "account_env": ["CLAUDE_CODE_OAUTH_TOKEN"], "account_scope": "seat"},
                {"id": "fine", "account_env": ["GEMINI_API_KEY"], "account_scope": "seat"}]
        bad = g.credential_problems(rows)
        self.assertEqual(len(bad), 4, bad)
        self.assertIn("new: account_env ACME_API_KEY is not a credential name of the v1 compose contract", bad[0])
        self.assertIn("changes every Task's compose file", bad[0])
        self.assertTrue(all("seatless" in b and 'account_scope = "seat"' in b for b in bad[1:3]), bad)
        self.assertIn("seat: CLAUDE_CODE_OAUTH_TOKEN is passed to every seat's proxy", bad[3])
        with mock.patch.object(g, "credential_problems", lambda plist=None: ["x: y"]):
            with self.assertRaisesRegex(ValueError, "x: y"):
                g.credentials()

    def test_the_compose_file_passes_the_contract(self):
        """The sim service of a duel carries every name per seat, the shared ones also unsuffixed, the seat-only ones
        never unsuffixed (no other seat's proxy gets them)."""
        d, t = bed("badminton_g1-duel-engineer-standard")
        env = g.sim_env(d, t)
        for k in g.COMPOSE_CREDENTIALS:
            for s in ("A", "B"):
                self.assertEqual(env[f"RO_SEAT_ENV_{k}_{s}"], f"${{{k}_{s}:-}}")
            self.assertEqual(k in env, k not in g.SEAT_ONLY_CREDENTIALS, k)


class PublishedTracks(unittest.TestCase):
    """Only the ranked track is committed: tasks/ holds the Engineer Tasks of the published sports; the Athlete
    Tasks (and the example sport) are written on demand into build/tasks/, also by their public task key."""

    def test_tasks_dir_holds_the_engineer_tasks_only(self):
        want, other = set(), set()
        for s in g.generated_sports([]):
            d = sportlib.decl(s)
            for tid, t in g.tasks_of(s):
                root = g.out_root(s, t)
                self.assertEqual(root.name == "tasks" and root.parent == g.REPO,
                                 bool(d["sport"].get("publish")) and g.track(d, t) in g.PUBLISHED_TRACKS, tid)
                (want if root.parent == g.REPO else other).add(tid)
        from framework.task.listing import task_dirs  # noqa: PLC0415  (no dot-entry, no variant)
        have = {p.name for p in task_dirs(g.REPO / "tasks", need="release.json")}
        self.assertEqual(have, want - g.stale_ids())
        self.assertTrue(any("-athlete-" in t for t in other))
        self.assertFalse([t for t in have if "-athlete-" in t])

    def test_ensure_by_task_key_writes_an_athlete_task_into_build(self):
        from framework.run import tasks as run_tasks
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(g.ensure(["soccer-hsl-duel-athlete"]), 0, out.getvalue())
            self.assertEqual(g.ensure(["no-such-sport-duel-athlete"]), 1)
        self.assertIn("soccer_hsl-duel-athlete-standard: sha256:", out.getvalue())
        self.assertIn("no-such-sport-duel-athlete: no such task", out.getvalue())
        d = run_tasks.locate("soccer-hsl-duel-athlete")
        self.assertEqual(d, (g.REPO / "build" / "tasks" / "soccer_hsl-duel-athlete-standard").resolve())
        self.assertEqual(json.loads((d / "taskspec.json").read_text())["task_key"], "soccer-hsl-duel-athlete")


class StagedWrite(unittest.TestCase):
    """write_task builds in a staging directory and swaps the Task in only when complete, under a per-Task lock."""

    def test_a_failed_build_leaves_the_task_as_it_was(self):
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            g.write_task(BED, BED_LOW, t, root)
            before = {f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}
            with mock.patch.object(g.sportlib, "assemble_sim", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    g.write_task(BED, BED_LOW, t, root)
            self.assertEqual({f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}, before)
            self.assertEqual(self.entries(root), [BED_LOW])     # no staging left behind

    def test_two_writers_of_one_task_both_succeed(self):
        import threading  # noqa: PLC0415
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root, errs = Path(d), []

            def go():
                try:
                    g.write_task(BED, BED_LOW, t, root)
                except Exception as e:  # noqa: BLE001
                    errs.append(repr(e))
            ts = [threading.Thread(target=go) for _ in range(2)]
            [x.start() for x in ts]
            [x.join() for x in ts]
            self.assertEqual(errs, [])
            self.assertTrue(all((root / BED_LOW / f).is_file() for f in g.TASK_FILES))
            self.assertEqual(self.entries(root), [BED_LOW])

    @staticmethod
    def entries(root):
        return sorted(p.name for p in root.iterdir())

    def test_ensure_compares_before_it_replaces_a_frozen_file(self):
        """A generator change under a committed Task: `ensure` refuses (exit 1) and the committed frozen files stay as
        they were, so the next `ensure` refuses again (it used to write first, compare after, and pass the second
        time on the replacement)."""
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "tasks"
            g.write_task(BED, BED_LOW, t, root)
            before = {f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}
            shutil.rmtree(root / BED_LOW / "environment")              # the package to be written again
            real = g._write_task_into

            def moved_on(*a, **k):                                     # the sources moved on: another release
                out = real(*a, **k)
                (out / "release.json").write_text((out / "release.json").read_text().replace("sha256:", "sha256:0"))
                return out
            with mock.patch.object(g, "_write_task_into", moved_on), mock.patch.object(g, "out_root", lambda s_, t_: root):
                for _ in range(2):
                    with contextlib.redirect_stdout(io.StringIO()) as out:
                        self.assertEqual(g.ensure([BED_LOW]), 1)
                    self.assertIn("another release than the committed one (release.json)", out.getvalue())
                    self.assertEqual({f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}, before)
            with self.assertRaises(g.ReleaseChanged):
                g.write_task(BED, BED_LOW, t, root, expect={**before, "release.json": b"{}"})
            self.assertEqual({f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}, before)

    def test_a_double_fault_keeps_the_old_task(self):
        """No exchange, the new Task cannot be moved in and the old one cannot be moved back: the old Task is kept
        (the error says where), never deleted with the staging directory."""
        import os  # noqa: PLC0415
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "tasks"
            g.write_task(BED, BED_LOW, t, root)
            before = {f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}
            real = os.rename

            def rename(a, b):
                if Path(b) == root / BED_LOW:
                    raise OSError("the move into place failed")
                return real(a, b)
            with mock.patch.object(g, "_exchange", return_value=False), mock.patch("os.rename", rename):
                with self.assertRaises(OSError) as e:
                    g.write_task(BED, BED_LOW, t, root)
            kept = Path(str(e.exception).split("kept at ")[1].split(";")[0])
            self.assertEqual({f: (kept / f).read_bytes() for f in g.TASK_FILES}, before)
            self.assertFalse((root / BED_LOW).exists())
            self.assertTrue((kept.parent / g.KEPT_MARK).is_file())        # never swept as a killed writer's leftover
            shutil.rmtree(kept.parent, ignore_errors=True)

    def test_the_old_task_goes_only_after_the_new_one_reads_back(self):
        """The new Task swapped in does not read back as built: the old one is swapped back (exchange) or moved
        back (no exchange); the committed files stay."""
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        for exchange in (True, False):
            with self.subTest(exchange=exchange), tempfile.TemporaryDirectory() as d:
                root = Path(d) / "tasks"
                g.write_task(BED, BED_LOW, t, root)
                before = {f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}
                (root / BED_LOW / "marker").write_text("old")
                patches = [mock.patch.object(g, "_in_place", return_value=False)]
                if not exchange:
                    patches.append(mock.patch.object(g, "_exchange", return_value=False))
                with contextlib.ExitStack() as st:
                    for x in patches:
                        st.enter_context(x)
                    with self.assertRaises(OSError):
                        g.write_task(BED, BED_LOW, t, root)
                self.assertEqual((root / BED_LOW / "marker").read_text(), "old")
                self.assertEqual({f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}, before)

    def test_a_failed_swap_back_keeps_the_old_task(self):
        """The new Task swapped in does not read back, and the swap back raises (an errno other than "no exchange
        here"): the old Task is kept where the error says, never deleted with the staging directory."""
        import errno  # noqa: PLC0415
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "tasks"
            g.write_task(BED, BED_LOW, t, root)
            (root / BED_LOW / "marker").write_text("old")
            real, calls = g._exchange, []

            def exchange(a, b):
                calls.append((a, b))
                if len(calls) > 1:
                    raise OSError(errno.EIO, "I/O error", str(b))
                return real(a, b)
            (Path(d) / "x").mkdir()
            (Path(d) / "y").mkdir()
            if not real(Path(d) / "x", Path(d) / "y"):
                self.skipTest("no renameat2 exchange on this platform / file system")
            with mock.patch.object(g, "_exchange", exchange), mock.patch.object(g, "_in_place", return_value=False):
                with self.assertRaises(OSError) as e:
                    g.write_task(BED, BED_LOW, t, root)
            self.assertEqual(len(calls), 2)
            self.assertIn("I/O error", str(e.exception))
            kept = Path(str(e.exception).split("kept at ")[1].split(";")[0])
            self.assertEqual((kept / "marker").read_text(), "old")
            shutil.rmtree(kept.parent, ignore_errors=True)

    def test_a_failed_move_into_place_restores_the_old_task(self):
        """No exchange on this platform, and putting the new Task in place fails: the old Task is moved back (the
        writer used to delete it with the staging directory)."""
        import os  # noqa: PLC0415
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "tasks"
            g.write_task(BED, BED_LOW, t, root)
            before = {f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}
            real = os.rename

            def rename(a, b):
                if Path(b) == root / BED_LOW and Path(a).name == BED_LOW:
                    raise OSError("the move into place failed")
                return real(a, b)
            with mock.patch.object(g, "_exchange", return_value=False), mock.patch("os.rename", rename):
                with self.assertRaises(OSError):
                    g.write_task(BED, BED_LOW, t, root)
            self.assertEqual({f: (root / BED_LOW / f).read_bytes() for f in g.TASK_FILES}, before)
            self.assertEqual(self.entries(root), [BED_LOW])
            self.assertEqual(sorted(Path(d).iterdir()), [root])        # the sibling staging base removed

    def test_staging_and_lock_live_outside_tasks_and_tmpdir(self):
        """While a Task is built, ROOT holds no staging directory (a lister of ROOT, e.g. the unit map, never sees
        one); the lock is beside the staging directory (never in TMPDIR) and gone after the write."""
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as tmpdir:
            root = Path(d) / "tasks"
            g.write_task(BED, BED_LOW, t, root)
            seen, real = [], g._write_task_into

            def build(*a, **k):
                seen.append(sorted(p.name for p in root.iterdir()))
                return real(*a, **k)
            with mock.patch.object(g, "_write_task_into", build), mock.patch.object(g.tempfile, "tempdir", tmpdir):
                g.write_task(BED, BED_LOW, t, root)
            self.assertEqual(seen, [[BED_LOW]])
            self.assertEqual(list(Path(tmpdir).iterdir()), [])
            self.assertEqual(sorted(Path(d).iterdir()), [root])        # no staging base, no lock left
            self.assertEqual(g._staging_base(g.REPO / "tasks"), g.REPO / "build" / ".staging")
            self.assertEqual(g._staging_base(root), Path(d).resolve() / ".tasks.staging")

    def test_leftovers_of_a_killed_writer_neither_block_nor_show(self):
        """A writer killed mid-write leaves its lock file and staging directory in the staging base (never in ROOT).
        The next write takes the stale lock, builds and cleans up after itself; ROOT and every Task lister see only
        Tasks; a stale lock of an earlier layout (a `.lock` file or a dot-directory in ROOT) is no Task either."""
        import os  # noqa: PLC0415
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "tasks"
            g.write_task(BED, BED_LOW, t, root)
            base = g._staging_base(root)
            base.mkdir(parents=True, exist_ok=True)
            stale_lock = base / f"{BED_LOW}.deadbeefcafe.lock"          # a killed writer's lock and half-built Task
            stale_lock.write_text("")
            (base / f"{BED_LOW}-killed" / BED_LOW).mkdir(parents=True)
            (root / f"{BED_LOW}.lock").write_text("")                     # an earlier layout's leftovers in ROOT
            (root / ".staging-old" / BED_LOW).mkdir(parents=True)
            out = g.write_task(BED, BED_LOW, t, root)                     # not blocked
            self.assertTrue((out / "taskspec.json").is_file())
            tasks_listed = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
            self.assertEqual(tasks_listed, [BED_LOW])
            self.assertFalse(any(str(x).startswith(str(root)) for x in base.rglob("*")))
            os.utime(stale_lock)                                          # the stale lock stays harmless if kept

    def test_old_leftovers_of_killed_writers_are_swept(self):
        """A killed writer's staging directory (a full package) is removed by the next write of that Task once it is
        older than STALE_STAGING_S; a recent one (a writer at work) and one marked KEPT_MARK (it holds an old Task the
        writer could not put back) stay."""
        import os  # noqa: PLC0415
        import time  # noqa: PLC0415
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "tasks"
            g.write_task(BED, BED_LOW, t, root)
            base = g._staging_base(root)
            base.mkdir(parents=True, exist_ok=True)
            old, recent, kept = (base / f"{BED_LOW}-{x}" for x in ("killed", "busy", "kept"))
            for x in (old, recent, kept):
                (x / BED_LOW).mkdir(parents=True)
            (kept / g.KEPT_MARK).write_text("the old Task\n")
            long_ago = time.time() - g.STALE_STAGING_S - 60
            for x in (old, kept):
                os.utime(x, (long_ago, long_ago))
            g.write_task(BED, BED_LOW, t, root)
            self.assertFalse(old.exists())
            self.assertTrue(recent.is_dir() and kept.is_dir())

    def test_an_existing_task_is_replaced_by_exchange(self):
        """Where renameat2 exchange works (Linux), the replace never removes the Task directory: os.rename is not
        used for the swap at all."""
        import os  # noqa: PLC0415
        t = dict(dict(g.tasks_of(BED))[BED_LOW])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "tasks"
            g.write_task(BED, BED_LOW, t, root)
            a, b = Path(d) / "x", Path(d) / "y"
            a.mkdir()
            b.mkdir()
            (a / "f").write_text("a")
            if not g._exchange(a, b):
                self.skipTest("no renameat2 exchange on this platform / file system")
            self.assertEqual((b / "f").read_text(), "a")
            real, moves = os.rename, []

            def rename(x, y):
                moves.append((str(x), str(y)))
                return real(x, y)
            with mock.patch("os.rename", rename):
                g.write_task(BED, BED_LOW, t, root)
            self.assertEqual([m for m in moves if Path(m[0]) == root / BED_LOW], [])
            self.assertTrue(all((root / BED_LOW / f).is_file() for f in g.TASK_FILES))


class PublicCases(unittest.TestCase):
    """The release ships the skill diagnostic's public practice cases only (sportlib.hidden_withdrawn): the check
    that stands in for declare.check's "hidden and public files exist" row validates the public file's content."""

    def rows(self, text):
        import sportlib  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            sd = Path(d)
            (sd / "lowlevel" / "cases").mkdir(parents=True)
            (sd / "lowlevel" / "cases" / "public.jsonl").write_text(text)
            decl = {"modes": {"low": {"cases": {"hidden": "lowlevel/cases/hidden.jsonl",
                                                "public": "lowlevel/cases/public.jsonl"}}}}
            rows = [("[modes.low.cases] hidden and public files exist", False, {})]
            return sportlib.skilleval_rows(rows, decl, sd)

    def test_a_valid_public_file_passes(self):
        """A valid file passes, and the same file without a request does not (a check that passes anything proves
        nothing: on fee4ef2f2 both passed)."""
        self.assertTrue(self.rows('{"id": "c1", "request": {"vx": 1}}\n{"id": "c2", "request": {"vx": 2}}\n')[0][1])
        self.assertFalse(self.rows('{"id": "c1"}\n{"id": "c2", "request": {"vx": 2}}\n')[0][1])

    def test_a_request_outside_the_sports_command_schema_fails(self):
        """hello's contract needs aim(x, y): a public case {"id", "request": {"x": 2}} fails, the shipped file passes."""
        import shutil  # noqa: PLC0415
        import tomllib  # noqa: PLC0415
        import sportlib  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            sd = Path(d) / "hello"
            shutil.copytree(g.REPO / "sports" / "hello", sd, ignore=shutil.ignore_patterns("tests", "golden"))
            decl = tomllib.loads((sd / "sport.toml").read_text())
            pub = sd / decl["modes"]["low"]["cases"]["public"]
            rows = [("[modes.low.cases] hidden and public files exist", False, {})]
            self.assertTrue(sportlib.skilleval_rows(rows, decl, sd)[0][1])
            pub.write_text('{"id": "c1", "request": {"x": 2}}\n')
            name, ok, det = sportlib.skilleval_rows(rows, decl, sd)[0]
            self.assertFalse(ok)
            self.assertIn("aim needs y", det)

    def test_a_corrupt_or_empty_public_file_fails(self):
        for text in ("{broken\n", "", '[1, 2]\n', '{"id": "c1"}\n{"id": "c1"}\n', '{"id": "c1", "answer": 3}\n',
                     "{}\n", '{"id": "c1"}\n', '{"id": "", "request": {"vx": 1}}\n', '{"id": "c1", "request": {}}\n',
                     '{"id": 7, "request": {"vx": 1}}\n', '{"id": "c1", "request": [1]}\n',
                     '{"id": "c1", "request": {"vx": 1}, "state": 3}\n'):
            name, ok, det = self.rows(text)[0]
            self.assertFalse(ok, (text, det))


class ReleaseDeclaration(unittest.TestCase):
    """The two-mode declaration as the release reads it (tools/skilleval_release.py): in the checkout and in a check's
    assembled simulator it reports only what the tree holds; the withheld hidden file is never named."""

    def test_the_checkout_and_the_assembled_simulator_name_no_absent_file(self):
        import subprocess  # noqa: PLC0415
        hidden = g.sportlib.hidden_cases(g.sportlib.decl("hello"))
        self.assertFalse((g.REPO / "sports" / "hello" / hidden).exists())          # withheld from this release
        r = subprocess.run([sys.executable, str(g.REPO / "tools" / "skilleval_release.py"),
                            str(g.REPO / "sports" / "hello")], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn(Path(hidden).name, r.stdout)
        self.assertIn("withheld" if "withheld" in r.stdout else "not distributed", r.stdout)
        with tempfile.TemporaryDirectory() as d:
            sim = Path(d) / "sim"
            g.sportlib.assemble_sim("hello", sim, with_tests=True)
            helper = sim / "sport" / "tests" / "skilleval_release.py"
            self.assertTrue(helper.is_file())
            r = subprocess.run([sys.executable, str(helper), str(sim / "sport")], capture_output=True, text=True,
                               timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertNotIn(Path(hidden).name, r.stdout)
            g.sportlib.assemble_sim("hello", Path(d) / "task_sim")                 # a Task's simulator: no helper
            self.assertFalse((Path(d) / "task_sim" / "sport" / "tests").exists())

    def test_neither_file_names_only_the_public_one(self):
        rows = [("[modes.low.cases] hidden and public files exist", False, {"hidden": "lowlevel/cases/hidden.jsonl"})]
        decl = {"modes": {"low": {"cases": {"hidden": "lowlevel/cases/hidden.jsonl",
                                            "public": "lowlevel/cases/public.jsonl"}}}}
        with tempfile.TemporaryDirectory() as d:
            (name, ok, det), = g.sportlib.skilleval_rows(rows, decl, Path(d))
        self.assertFalse(ok)
        self.assertNotIn("hidden.jsonl", str(det))
        self.assertIn("public.jsonl", str(det))


class Stale(unittest.TestCase):
    def test_stale_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "STALE"
            f.write_text("# comment\na-standard\n\nb-standard  # why\n")
            self.assertEqual(g.stale_ids(f), {"a-standard", "b-standard"})
            self.assertEqual(g.stale_ids(Path(tmp) / "none"), set())

    def test_check_does_not_fail_on_stale(self):
        """`generate.py check` of one sport: every DIFF task listed in STALE -> exit 0; one not listed -> 1. The
        difference is made (task_diff reports one for the first committed task), so the test never depends on the
        tree being out of date."""
        from unittest import mock
        root = g.out_root(BED)
        ids = [tid for tid, t in g.tasks_of(BED) if g.out_root(BED, t) == root]     # the committed (Engineer) ones
        self.assertTrue(ids)
        with mock.patch.object(g, "task_diff", lambda old, new: ["made"] if old.name == ids[0] else []), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(g.check([BED], set(ids)), 0)
            self.assertEqual(g.check([BED], set(ids) - {ids[0]}), 1)


class SandboxSmoke(unittest.TestCase):
    def test_smoke_world_is_one_the_task_offers(self):
        """The seat image's build-time smoke test built rp.new(0) (opponent "none") in every open task;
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
        d, t = bed("badminton_g1-duel-athlete-standard")         # a duel whose practice world offers only "self"
        d = copy.deepcopy(d)
        d["devworld"]["opponents_by_format"] = {"duel.high": ["self"]}
        self.assertEqual(g.sandbox_opponents(d, t, g.devworld(d, t)), ["self"])
        d, t = bed(BED_LOW)
        self.assertEqual(g.sandbox_opponents(d, t, g.devworld(d, t)), ["none"])    # unchanged where "none" is offered

    def test_sandbox_python(self):
        """[devworld] sandbox_python: the sandbox's own interpreter (a sport whose simulator stack the seat's Python
        cannot hold): ro_practice goes into that interpreter's site-packages, nothing is pip-installed into the seat's
        Python, the build-time smoke test uses it; undeclared, the seat's Python as before; a bad path is refused."""
        d, t = bed(BED_LOW)
        self.assertIsNone(g.sandbox_python(d))
        base = g.sandbox_layers(d, t)
        self.assertIn("COPY ro_practice.py /usr/local/lib/python3.12/site-packages/ro_practice.py", base)
        self.assertIn("pip install --no-cache-dir -c /opt/client-requirements.txt mujoco==", base)
        self.assertTrue(g.sandbox_smoke(d, t).startswith('RUN python -c "import ro_practice as rp;'))
        d = copy.deepcopy(d)
        d["devworld"]["sandbox_python"] = "/opt/table/bin/python"
        self.assertEqual(g.sandbox_python(d), "/opt/table/bin/python")
        layers = g.sandbox_layers(d, t)
        self.assertNotIn("pip install", layers)
        self.assertNotIn("/usr/local/lib/python3.12/site-packages/ro_practice.py", layers)
        self.assertIn('RUN cp /opt/ro_practice/ro_practice.py "$(/opt/table/bin/python -c \'import sysconfig; '
                      'print(sysconfig.get_path("purelib"))\')/"', layers)
        self.assertEqual([x for x in base.splitlines() if x.startswith("ENV ")],
                         [x for x in layers.splitlines() if x.startswith("ENV ")])          # the same environment
        self.assertTrue(g.sandbox_smoke(d, t).startswith('RUN /opt/table/bin/python -c "import ro_practice as rp;'))
        for bad in ("table/bin/python", "/opt/x y/python", "/opt/../bin/python"):
            d["devworld"]["sandbox_python"] = bad
            with self.assertRaises(ValueError):
                g.sandbox_python(d)


class BlasThreads(unittest.TestCase):
    def test_player_image_caps_numeric_threads_at_the_seat_cpus(self):
        """Without a cap numpy's OpenBLAS starts one thread per host CPU in a 2-CPU (quota) seat and a
        1.5 s solve took hours (the full-size F1 reference player). Every written player image sets the three
        thread variables to the seat's CPUs (TaskSpec resource.cpus), before ENV SEAT."""
        n = 0
        for sport in sportlib.names():
            d = sportlib.decl(sport)
            for tid, t in g.tasks_of(sport):
                root = g.out_root(sport, t)   # tasks/ or build/tasks/ (Athlete, the example sport)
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
        """Core 0.5.3: the seat's `game` is a short launcher (-S) of ro_game, core/game.py with the
        shortcuts and the seat settings' declared defaults filled in; the image compiles ro_game, ro_client and
        ro_taskspec once (the seat user cannot write site-packages)."""
        d, t = bed()
        with tempfile.TemporaryDirectory() as tmp:
            out = g.write_task(BED, BED_HIGH, t, Path(tmp))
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
        d, t = bed(BED_LOW)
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
            src = g.REPO / "sports" / BED
            d, tk = bed(BED_LOW)
            d = copy.deepcopy(d)
            d.setdefault("seat", {}).setdefault("low", {})["train_kit"] = True
            out = g.seat_layers(src, d, dict(tk, action_level="low"), Path(t))
            self.assertNotIn("/opt/train /opt/train", out)
            self.assertIn("/opt/train/kitcheck.py", out)


class Policies(unittest.TestCase):
    """[seat.low] policies: the Engineer seat's preset platform policies, one list checked against the
    robot library's catalog (bodies/policies.toml): listed files allowed, unlisted ones refused, the commands of an
    unlisted policy refused, one chapter-5 line per listed policy and none for an empty list, the list recorded.
    The test bed's Engineer seat is given no policy; g1() gives it the catalog's G1 walkers and kick (listed, their
    files in [seat.low] files), as a sport that hands its Engineer seat preset policies declares them."""
    G1 = BED
    HSL = "soccer_hsl"
    GIVEN = ["falcon", "agile", "unitree_walk", "g1_kick"]

    def g1(self):
        sys.path.insert(0, str(g.REPO))
        from bodies import policies as catalog
        cat = catalog.load()
        d = copy.deepcopy(sportlib.decl(self.G1))
        t = next(dict(x) for _, x in g.tasks_of(self.G1) if x.get("track") == "engineer")
        low = d["seat"]["low"]
        low["policies"] = list(self.GIVEN)
        low["files"] = dict(low["files"], **{f"/opt/robot/{f['path']}": f"../../{f['path']}" for pid in self.GIVEN
                                             for f in cat.files(pid) if f["body"] == "unitree_g1"})
        return d, t, g.task_id(d, t)

    def test_sport_bodies(self):
        self.assertEqual(g.sport_bodies(sportlib.decl(self.HSL)), ["booster_t1_23dof", "booster_t2"])
        self.assertEqual(g.sport_bodies(sportlib.decl(self.G1)), ["unitree_g1"])
        self.assertEqual(g.sport_bodies(sportlib.decl("soccer_ssl")), ["ssl_robot"])
        self.assertEqual(g.sport_bodies(sportlib.decl("drone")), [])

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
        """core 0.5.20 (REQLIMIT): sport.toml [limits] request_max_kib. Undeclared: 64 KiB and no
        instruction line (every task as before); declared with `measured` (64 to 1024): one instruction line with the
        value; above the cap, below 64 or without `measured`: the generator refuses the sport (no task written)."""
        d, t = bed()
        self.assertEqual(g.request_max_kib(d), 64)
        self.assertNotIn("request's JSON body", instruction_of(d, t, BED_HIGH))
        d2 = {**copy.deepcopy(d), "limits": {"request_max_kib": 256, "measured": "R-1: x1 lag p99 3 ms at 250 KiB"}}
        self.assertEqual(g.request_max_kib(d2), 256)
        self.assertIn("- One request's JSON body may be up to 256 KiB (`game spec`: request_limits.body_max_kib); "
                      "a larger one is refused.", instruction_of(d2, t, BED_HIGH))
        d64 = {**copy.deepcopy(d), "limits": {"request_max_kib": 64, "measured": "x"}}
        self.assertNotIn("request's JSON body", instruction_of(d64, t, BED_HIGH))
        for bad, says in (({"request_max_kib": 2048, "measured": "x"}, "1024"),
                          ({"request_max_kib": 32, "measured": "x"}, "from 64"),
                          ({"request_max_kib": 256}, "measured"),
                          ({"request_max_kib": 256, "measured": ""}, "measured")):
            with self.assertRaises(ValueError, msg=bad) as cm:
                g.request_max_kib({**d, "limits": bad})
            self.assertIn(says, str(cm.exception))
            self.assertIn(BED, str(cm.exception))
        import generate as gen_mod                 # write_task refuses before writing anything
        orig = sportlib.decl
        try:
            gen_mod.sportlib.decl = lambda name: {**orig(name), "limits": {"request_max_kib": 4096, "measured": "x"}}
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                g.write_task(BED, BED_HIGH, t, Path(tmp))
        finally:
            gen_mod.sportlib.decl = orig


if __name__ == "__main__":
    unittest.main()
