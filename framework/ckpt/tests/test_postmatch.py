#!/usr/bin/env python3
"""Unit tests of the post-match step (framework/ckpt/postmatch.py, decided 10-24): the request is in the TaskSpec and
the instructions point at it without asking for anything during the match; the seat's controller.toml (submitted |
invalid | missing; written after the whistle or kept from the match); a submitted controller.toml comes before the last
deploy's program and before any controller.toml of the snapshots, the fallback ignores every controller.toml; a missing
or unplayable submission falls back to the last deploy's program and the record says so; an agent whose harness had
exited at the whistle is missing; the check runs after the verdict and never changes it (the Runner on the fake
backend); built-in seats are never checked.

    python3 framework/ckpt/tests/test_postmatch.py        (python >= 3.11: tomllib)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from framework.ckpt import postmatch, replay  # noqa: E402
from framework.task import instruction, spec as task_spec  # noqa: E402
from test_replay import FILES, P_GUARD, P_RUN, P_TEST, RUNNER, FakeRun  # noqa: E402

TASK = {"deliverables": {"final_program": "post_match",
                         "post_match": {"file": "/app/output/controller.toml", "window_s": 240.0,
                                        "token_budget": 20000, "text": "write controller.toml"}}}
END_T = 1000.0
DECLARED = ["bash", "-lc", "python3 /app/output/runner.py --final"]


class Shape(unittest.TestCase):
    """A match as the snapshots leave it (test_replay.FakeRun): the deploy of runner.py, the end with only the
    harness's guard left; the seat's collected output; the world's end row; the backend's events."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.r = FakeRun(self.tmp)
        r = self.r
        r.snap(["start"], {}, [])
        r.snap(["proc"], {"/tmp/model_guard.py": "# guard\n"}, [P_GUARD])
        sha = r.snap(["files", "proc"], FILES, [P_GUARD, P_RUN, P_TEST], config_files=["/app/output/plan.json"])
        r.deploy(3, P_RUN, sha)
        self.end_files = dict(FILES)
        self.out = r.rd / "seats" / "A" / "output"
        self.out.mkdir(parents=True)
        (r.rd / "world" / "episode.jsonl").write_text(json.dumps({"ev": "start", "ts": 10.0}) + "\n"
                                                      + json.dumps({"ev": "end", "ts": END_T, "k": 9}) + "\n")
        (r.rd / "platform").mkdir()
        os.environ["EO_RUNS_DIR"] = str(self.tmp / "runs")

    def tearDown(self):
        os.environ.pop("EO_RUNS_DIR", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def end(self, extra: dict | None = None):
        self.r.snap(["end"], dict(self.end_files, **(extra or {})), [P_GUARD], config_files=["/app/output/plan.json"])

    def toml(self, text: str):
        (self.out / "controller.toml").write_text(text)

    def events(self, *rows):
        (self.r.rd / "platform" / "events.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))

    def launch(self, declare):
        tgt = replay.target(self.r.rd, "A", declare=declare)
        return replay.launch_of(self.r.rd, "A", tgt["n"], replay._store(self.r.rd), tgt, declare)


class Submission(Shape):
    def test_missing(self):
        self.end()
        self.assertEqual(postmatch.submission(self.r.rd, "A")["status"], "missing")

    def test_invalid(self):
        self.end()
        self.toml("entry = [unclosed\n")
        s = postmatch.submission(self.r.rd, "A")
        self.assertEqual(s["status"], "invalid")
        self.toml('cwd = "/app/output"\n')
        s = postmatch.submission(self.r.rd, "A")
        self.assertEqual((s["status"], s["error"][:8]), ("invalid", "no entry"))

    def test_written_after_the_whistle_or_kept_from_the_match(self):
        self.end()
        self.toml('entry = "python3 /app/output/runner.py --final"\ncwd = "/app/output"\ndeps = ["numpy"]\n')
        s = postmatch.submission(self.r.rd, "A")
        self.assertEqual((s["status"], s["written"], s["entry"], s["deps"]),
                         ("submitted", "post_match", "python3 /app/output/runner.py --final", ["numpy"]))

    def test_kept_from_the_match(self):
        """The same file already in the match-end snapshot: written during the match (still a declaration)."""
        text = 'entry = "python3 /app/output/runner.py"\n'
        self.end({"/app/output/controller.toml": text})
        self.toml(text)
        s = postmatch.submission(self.r.rd, "A")
        self.assertEqual((s["status"], s["written"]), ("submitted", "during_match"))


    def test_a_snapshot_taken_after_the_whistle_is_still_post_match(self):
        """The snapshotter also snapshots during the post-match window (controller.toml is a program file), so the
        file may be in a snapshot: one taken at or after the whistle still means post_match."""
        text = 'entry = "python3 /app/output/runner.py"\n'
        self.end({"/app/output/controller.toml": text})
        self.toml(text)
        idx = self.r.seat / "index.jsonl"
        rows = [json.loads(x) for x in idx.read_text().splitlines()]
        rows[-1]["t"] = END_T + 8                     # the snapshot the write triggered
        idx.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(postmatch.submission(self.r.rd, "A")["written"], "post_match")
        rows[-1]["t"] = END_T - 8
        idx.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(postmatch.submission(self.r.rd, "A")["written"], "during_match")


class Precedence(Shape):
    """What the replay starts: the submission, else (fallback) the last deploy's program; never the guard."""

    def test_submission_first_even_over_a_snapshot_controller_toml(self):
        self.end({"/app/output/controller.toml": 'entry = "python3 /app/output/other.py"\n'})
        self.toml('entry = "python3 /app/output/runner.py --final"\n')
        sub = postmatch.submission(self.r.rd, "A")
        la = self.launch(postmatch.declaration(sub))
        self.assertEqual((la["source"], la["procs"][0]["argv"]), ("declared", DECLARED))
        self.assertEqual(la["declared"]["path"], "/app/output/controller.toml")

    def test_fallback_ignores_every_controller_toml(self):
        self.end({"/app/output/controller.toml": 'entry = "python3 /app/output/other.py"\n'})
        la = self.launch(False)
        self.assertEqual((la["source"], la["deploy_n"], [p["argv"] for p in la["procs"]]), ("deploy", 1, [RUNNER]))
        la = self.launch(None)                   # the default (eo replay-controller): the snapshot's controller.toml
        self.assertEqual(la["source"], "declared")

    def test_the_replay_entry_starts_the_submission(self):
        self.end()
        self.toml('entry = ["python3", "/app/output/runner.py", "--final"]\ncwd = "/app/output"\n')
        seen = []

        def one(run_dir, seat, ev, seed, **kw):
            d = Path(ev.record["harness"]["args"]["controller"]["dir"])
            seen.append(json.loads((d / "launch.json").read_text()))
            return {"joined": True, "observations": 0, "applied": 50, "refused": 0, "exits": 0}
        with mock.patch.object(replay, "_task_of", return_value=(mock.Mock(dev_seeds=[1]), False)), \
                mock.patch.object(replay, "one_match", side_effect=one):
            rec = postmatch.check(self.r.rd, "A", TASK)
        self.assertEqual(seen[0]["source"], "declared")
        self.assertEqual(seen[0]["procs"][0]["argv"], ["python3", "/app/output/runner.py", "--final"])
        self.assertEqual((rec["submitted"], rec["playable"], rec["fallback"]), ("submitted", "yes", {"used": False}))
        self.assertEqual(len(seen), 1)                               # playable: no fallback match


class Fallback(Shape):
    def play(self, results):
        calls = []

        def play(run_dir, seat, declare=None, **kw):
            calls.append(declare)
            return dict(results.pop(0), launch="declared" if isinstance(declare, dict) else "deploy")
        return play, calls

    def test_missing_falls_back_to_the_last_deploy_and_records_it(self):
        self.end()
        play, calls = self.play([{"playable": "yes", "reason": "ok"}])
        rec = postmatch.check(self.r.rd, "A", TASK, play=play)
        self.assertEqual(calls, [False])                             # only the fallback, controller.toml ignored
        self.assertEqual((rec["submitted"], rec["playable"], rec["reason"]), ("missing", "no", "missing"))
        fb = rec["fallback"]
        self.assertEqual((fb["used"], fb["why"], fb["source"], fb["playable"]), (True, "missing", "last_deploy", "yes"))
        self.assertIs(rec["affects_result"], False)

    def test_unplayable_submission_falls_back(self):
        self.end()
        self.toml('entry = "python3 /app/output/missing.py"\n')
        play, calls = self.play([{"playable": "no", "reason": "crashed", "why_not": "exited early 3 time(s)"},
                                 {"playable": "yes", "reason": "ok"}])
        rec = postmatch.check(self.r.rd, "A", TASK, play=play)
        self.assertTrue(isinstance(calls[0], dict) and calls[1] is False, calls)
        self.assertEqual((rec["submitted"], rec["playable"], rec["reason"]), ("submitted", "no", "crashed"))
        self.assertEqual((rec["fallback"]["why"], rec["fallback"]["playable"]), ("not_playable", "yes"))

    def test_an_agent_already_exited_is_missing(self):
        self.end()
        self.events({"ev": "harness_exit", "seat": "A", "t": END_T - 600, "code": 0},
                    {"ev": "match_end", "t": END_T + 3})
        play, _ = self.play([{"playable": "yes", "reason": "ok"}])
        rec = postmatch.check(self.r.rd, "A", TASK, play=play)
        self.assertEqual((rec["harness_at_end"], rec["submitted"], rec["fallback"]["used"]), ("exited", "missing", True))

    def test_an_exited_agent_s_file_from_the_match_is_not_a_submission(self):
        text = 'entry = "python3 /app/output/runner.py"\n'
        self.end({"/app/output/controller.toml": text})
        self.toml(text)
        self.events({"ev": "harness_exit", "seat": "A", "t": END_T - 60, "code": 0})
        play, calls = self.play([{"playable": "yes", "reason": "ok"}])
        rec = postmatch.check(self.r.rd, "A", TASK, play=play)
        self.assertEqual((rec["submitted"], calls), ("missing", [False]))
        self.assertEqual(rec["controller_toml"]["file_from_the_match"]["written"], "during_match")

    def test_an_exited_agent_woken_at_full_time_is_asked(self):
        """The wake hook: an adapter that re-wakes an exited harness for the post-match request records it (why
        full_time); that agent counts as asked, and what it writes after the whistle is its submission."""
        self.end()
        self.toml('entry = "python3 /app/output/runner.py"\n')
        self.events({"ev": "harness_exit", "seat": "A", "t": END_T - 600, "code": 0})
        agent = self.r.rd / "seats" / "A" / "agent"
        agent.mkdir(parents=True)
        (agent / "harness_wakes.jsonl").write_text(json.dumps({"n": 3, "why": "review", "start": 900.0}) + "\n"
                                                   + json.dumps({"n": 4, "why": "full_time", "start": END_T + 2,
                                                                 "end": END_T + 70, "calls": 3}) + "\n")
        play, calls = self.play([{"playable": "yes", "reason": "ok"}])
        rec = postmatch.check(self.r.rd, "A", TASK, play=play)
        self.assertEqual((rec["harness_at_end"], rec["asked"], rec["submitted"]), ("exited", "woken", "submitted"))
        self.assertEqual(rec["wake"]["calls"], 3)
        self.assertTrue(isinstance(calls[0], dict))

    def test_usage_after_the_whistle_and_the_record_files(self):
        self.end()
        self.toml('entry = "python3 /app/output/runner.py"\n')
        (self.r.rd / "world" / "think_calls_A.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in ({"model_call": True, "t0": END_T - 5, "output_tokens": 900},
                                                  {"model_call": True, "t0": END_T + 5, "output_tokens": 300},
                                                  {"model_call": True, "t0": END_T + 9, "output_tokens": 200},
                                                  {"model_call": False, "t0": END_T + 9})))
        self.events({"ev": "harness_exit", "seat": "A", "t": END_T + 40, "code": 0})
        play, _ = self.play([{"playable": "yes", "reason": "ok"}])
        out = postmatch.run(self.r.rd, ["A"], TASK, play=play)
        rec = out["seats"]["A"]
        self.assertEqual(rec["usage_after_end"], {"calls": 2, "output_tokens": 500})
        self.assertEqual(rec["harness_at_end"], "running")
        saved = json.loads((self.r.rd / "controllers" / "postmatch.json").read_text())
        self.assertEqual((saved["schema"], saved["seats"]["A"]["playable"]), (postmatch.SCHEMA, "yes"))
        summ = json.loads((self.r.rd / "controllers" / "summary.json").read_text())
        self.assertEqual(summ["seats"]["A"]["post_match"]["submitted"], "submitted")

    def test_record_only(self):
        self.end()
        rec = postmatch.check(self.r.rd, "A", TASK, run_check=False, play=lambda *a, **k: 1 / 0)
        self.assertEqual((rec["checked"], rec["submitted"], rec["playable"]), (False, "missing", None))


class TaskSide(unittest.TestCase):
    def test_settings_and_the_texts(self):
        self.assertIsNone(postmatch.settings({"deliverables": {"final_program": "optional"}}))
        self.assertEqual(postmatch.settings(TASK)["window_s"], 240.0)
        d = task_spec.deliverables("post_match")
        pm = d["post_match"]
        self.assertTrue(pm["window_s"] + task_spec.POST_MATCH_MARGIN_S <= 300)        # inside defaults' grace_s
        self.assertIn("controller.toml", pm["text"])
        self.assertIn("never scored", pm["text"])
        self.assertIn("last deploy", pm["text"])
        self.assertEqual(task_spec.deliverables("optional"), {"final_program": "optional"})

    def test_generated_tasks_ask_after_the_whistle_only(self):
        """Every generated Task has the request in its TaskSpec; its instruction.md never names controller.toml or
        asks to package (the existing sentence stays), and points at `game status` after the end."""
        n = 0
        for d in sorted((REPO / "tasks").glob("*/taskspec.json")):
            ts = json.loads(d.read_text())
            if ts.get("schema") != "eo-taskspec/1":
                continue
            n += 1
            self.assertEqual(ts["deliverables"]["final_program"], "post_match", d)
            self.assertTrue(ts["deliverables"]["post_match"]["text"], d)
            errs, _ = task_spec.validate(ts, [])
            self.assertFalse([e for e in errs if "post_match" in e], d)
            # the world reads the runtime file (environment/sim/taskspec.json): the same request must be there
            rt = d.parent / "environment" / "sim" / "taskspec.json"
            if rt.is_file():
                rts = json.loads(rt.read_text())
                self.assertEqual((rts.get("deliverables") or {}).get("post_match"), ts["deliverables"]["post_match"], rt)
                self.assertEqual(rts["options"]["final_program"], "post_match", rt)
            # the seat's files never carry the request (pmpilot 10-25: agents read /opt/practice/taskspec.json)
            for sb in (d.parent / "environment").glob("**/practice_sandbox/taskspec.json"):
                self.assertNotIn(ts["deliverables"]["post_match"]["text"][:40], sb.read_text(), sb)
            md = (d.parent / "instruction.md").read_text()
            self.assertNotIn("controller.toml", md, d)
            self.assertIn("you need not package anything", md, d)
            self.assertIn("`game status` gives one short post-match step", md, d)
        self.assertGreater(n, 0)

    def test_window_must_fit_the_grace(self):
        ts = next(t for t in (json.loads(f.read_text()) for f in sorted((REPO / "tasks").glob("*/taskspec.json")))
                  if t.get("schema") == "eo-taskspec/1")
        ts["deliverables"]["post_match"]["window_s"] = float(ts["timing"]["grace_s"]) - 10
        errs, _ = task_spec.validate(ts, [])
        self.assertTrue(any("post_match.window_s" in e for e in errs), errs)
        self.assertIn("post_match_text", instruction.__all__)


class RunnerHook(unittest.TestCase):
    """The Runner on the fake backend: the check runs after verdict.json is written and never changes it; built-in
    seats are skipped; post_match_check = off skips it."""

    def setUp(self):
        from framework.run import judging, tasks  # noqa: PLC0415
        from framework.run.tests import shapes  # noqa: PLC0415
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-pm-test-"))
        self.patches = [mock.patch.object(judging.LegacyJudge, "run_grader", lambda s, d, t: {
            "how": "test", "reward": {"valid_trial": 1},
            "verdict": {"status": "decided", "failure": {"class": "none", "reason": None, "evidence": []}}})]
        for p in self.patches:
            p.start()
        os.environ["RCB_POOL_LEDGER"] = str(self.tmp / "ledger.json")
        os.environ["EO_MAX_LOAD"] = "1000000"
        os.environ["EO_OFFICIAL_HOSTS"] = ""
        self.tv = tasks.view(shapes.single())
        real = tasks.resolve
        self.patches.append(mock.patch.object(tasks, "resolve", lambda ref: self.tv if str(ref).split("@", 1)[0]
                                              == self.tv.key else real(ref)))
        self.patches[-1].start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_once(self, entry: str, options=None, here=True):
        from framework.backends.fake import FakeBackend  # noqa: PLC0415
        from framework.run import entries, fixture as fx, runner  # noqa: PLC0415

        class WithControllers(FakeBackend):
            def executes_here(self):
                return here

            def collect(self, h, run_dir):
                (Path(run_dir) / "controllers").mkdir(parents=True, exist_ok=True)
                return super().collect(h, run_dir)
        f = fx.make(self.tv, {s: entries.resolve(entry) for s in self.tv.seats})
        seen = {}

        def fake_run(run_dir, seats, task, **kw):
            seen["verdict"] = (Path(run_dir) / "verdict.json").read_text()
            seen["seats"] = list(seats)
            seen["kw"] = kw
            return {"seats": {s: {"submitted": "missing", "playable": "no",
                                  "fallback": {"used": True, "playable": "yes"}} for s in seats}}
        with mock.patch.object(postmatch, "run", side_effect=fake_run):
            recs = runner.Runner(WithControllers(), runs_dir=self.tmp / "runs", refused_wait_s=0,
                                 log=lambda *a: None, options=options).run(f)
        rd = self.tmp / "runs" / f["fixture_id"] / "run-1"
        return recs, rd, seen

    def test_after_the_verdict_and_never_changing_it(self):
        self.assertIsNotNone(postmatch.settings(self.tv))
        recs, rd, seen = self.run_once("opus")
        self.assertTrue(recs[-1]["outcome"]["valid"])
        self.assertEqual(seen["seats"], list(self.tv.seats))
        self.assertEqual(seen["verdict"], (rd / "verdict.json").read_text())     # written before, unchanged after
        self.assertEqual(seen["kw"].get("backend"), "compose")
        self.assertTrue(seen["kw"].get("run_check"))

    def test_builtin_seats_and_off(self):
        _, _, seen = self.run_once("oracle")
        self.assertEqual(seen, {})
        _, _, seen = self.run_once("opus", options={"post_match_check": "off"})
        self.assertEqual(seen, {})
        _, _, seen = self.run_once("opus", options={"post_match_check": "record"})
        self.assertFalse(seen["kw"]["run_check"])

    def test_default_defers_the_check_under_a_batch_scheduler(self):
        """The default (postmatch.default_mode): inline when the match ran on this machine, record when a scheduler
        or a remote host ran it (executes_here False); the Runner option and $EO_POST_MATCH_CHECK still win."""
        os.environ.pop("EO_POST_MATCH_CHECK", None)
        _, _, seen = self.run_once("opus", here=False)
        self.assertFalse(seen["kw"]["run_check"])
        _, _, seen = self.run_once("opus", here=True)
        self.assertTrue(seen["kw"]["run_check"])
        _, _, seen = self.run_once("opus", options={"post_match_check": "inline"}, here=False)
        self.assertTrue(seen["kw"]["run_check"])
        with mock.patch.dict(os.environ, {"EO_POST_MATCH_CHECK": "inline"}):
            _, _, seen = self.run_once("opus", here=False)
        self.assertTrue(seen["kw"]["run_check"])

        class NoMethod:
            pass
        self.assertEqual(postmatch.default_mode(NoMethod()), "inline")


class Pending(unittest.TestCase):
    """`eo post-match` finds the Runs with a recorded, unchecked seat (post_match_check = record)."""

    def test_pending_runs(self):
        tmp = Path(tempfile.mkdtemp(prefix="eo-pm-pending-"))
        try:
            for name, rec in (("a/run-1", {"A": {"checked": False}, "B": {"checked": True}}),
                              ("b/run-1", {"A": {"checked": True}}), ("c/run-2", {"A": {"checked": False}})):
                d = tmp / name / "controllers"
                d.mkdir(parents=True)
                (d / postmatch.FILE).write_text(json.dumps({"schema": postmatch.SCHEMA, "seats": rec}))
            got = {(p.parent.name + "/" + p.name, tuple(s)) for p, s in postmatch.pending([tmp])}
            self.assertEqual(got, {("a/run-1", ("A",)), ("c/run-2", ("A",))})
            self.assertEqual([s for _, s in postmatch.pending([tmp / "c" / "run-2"])], [["A"]])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
