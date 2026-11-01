#!/usr/bin/env python3
"""Unit tests of the controller replay's playable check (framework/ckpt/replay.py): the verdict and the early end.
An act-only program (one that takes its state from its act replies and never calls observe, as stunt-car programs
do) is playable: observations are recorded, never required. What a replay starts without controller.toml: the last
deploy row's program process (never the harness's processes, which are all a match-end snapshot still holds), with
the final files when only config files changed after that deploy; controller.toml first when present. What a deploy
row's process actually ran (link.loaded): code edited without a restart is no new program version; a config file the
process re-reads each jump is the config version in use. The frozen controller's launcher answers every review
window at once (never only the first).

    python3 framework/ckpt/tests/test_replay.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.ckpt import link, replay  # noqa: E402

# An act-only program: it acts in a loop and reads its state from each reply; it never observes.
ACT_ONLY = textwrap.dedent('''
    import json, subprocess
    state = None
    for i in range(30):
        r = subprocess.run(["game", "act", json.dumps({"thrust": 0.5})], capture_output=True, text=True)
        state = json.loads(r.stdout).get("state")
''')

# A stand-in `game` CLI: counts what it is asked (acts applied, observes) in a file, replies with a state.
FAKE_GAME = textwrap.dedent('''
    #!/usr/bin/env python3
    import json, os, sys
    p = os.environ["FAKE_GAME_STATS"]
    st = json.load(open(p)) if os.path.exists(p) else {"applied": 0, "observations": 0}
    cmd = sys.argv[1]
    if cmd == "act":
        st["applied"] += 1
    elif cmd == "observe":
        st["observations"] += 1
    json.dump(st, open(p, "w"))
    print(json.dumps({"ok": True, "state": {"k": st["applied"]}}))
''').lstrip()


class Verdict(unittest.TestCase):
    def test_act_only_program_is_playable(self):
        m = {"joined": True, "observations": 0, "applied": 1387, "refused": 0, "refused_invalid": 0, "exits": 0}
        self.assertEqual(replay.playable_verdict(m, "processes"), (True, "ok", None))

    def test_observing_program_is_playable(self):
        m = {"joined": True, "observations": 28, "applied": 27, "refused": 0, "exits": 0}
        self.assertEqual(replay.playable_verdict(m, "processes")[:2], (True, "ok"))

    def test_reasons(self):
        V = replay.playable_verdict
        self.assertEqual(V({}, "none")[1], "no_process")
        self.assertEqual(V({"error": "BackendError: x"}, "processes")[1], "error")
        self.assertEqual(V({"joined": True, "applied": 3, "exits": 2}, "processes")[1], "crashed")
        self.assertEqual(V({"joined": True, "applied": 2, "refused_invalid": 40}, "processes")[1], "illegal_acts")
        self.assertEqual(V({"joined": True, "applied": 5, "refused": 1}, "processes")[1], "no_acts")
        self.assertEqual(V({"joined": False, "applied": 0}, "processes")[1], "no_acts")
        self.assertEqual(V({"joined": True, "applied": 0, "observations": 50}, "processes")[1], "no_acts")
        ok, reason, _ = V({"joined": True, "applied": 19}, "processes", acts=20)
        self.assertEqual((ok, reason), (False, "no_acts"))

    def test_early_end_needs_no_observation(self):
        self.assertTrue(replay.stop_reached({"applied": 20, "observations": 0}, {"acts": 20}))
        self.assertFalse(replay.stop_reached({"applied": 19, "observations": 99}, {"acts": 20}))

    def test_exits_from_the_launch_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "launch.jsonl"
            p.write_text('{"ev": "spawn"}\n{"ev": "exited", "code": 1}\nnot json\n{"ev": "exited", "code": 1}\n')
            self.assertEqual(replay._exits(p), 2)
            self.assertEqual(replay._exits(Path(tmp) / "none.jsonl"), 0)


class ActOnlyProgram(unittest.TestCase):
    """The act-only program really run against a stand-in `game`: its counts give the playable verdict."""

    def test_act_only_program_run(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "bin").mkdir()
            (tmp / "bin" / "game").write_text(FAKE_GAME.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
            os.chmod(tmp / "bin" / "game", 0o755)
            (tmp / "bot.py").write_text(ACT_ONLY)
            stats = tmp / "stats.json"
            env = dict(os.environ, PATH=f"{tmp / 'bin'}:{os.environ.get('PATH', '')}", FAKE_GAME_STATS=str(stats))
            subprocess.run([sys.executable, str(tmp / "bot.py")], env=env, check=True, timeout=120)
            st = json.loads(stats.read_text())
            self.assertEqual(st["observations"], 0)
            self.assertTrue(replay.stop_reached(st, {"acts": replay.PLAYABLE_ACTS}))
            m = {"joined": True, "exits": 0, **st}
            self.assertEqual(replay.playable_verdict(m, "processes")[:2], (True, "ok"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_playable_row_records_the_reason(self):
        """playable() writes the reason and the match's observations (0) into controllers/playable.json."""
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "run-1"
            (rd / "controllers").mkdir(parents=True)
            ev = mock.Mock()
            ev.record = {"harness": {"args": {"controller": {"snapshot": 3, "digest": "sha256:x",
                                                             "launch": "processes"}}}}
            tv = mock.Mock(dev_seeds=[1])
            m = {"joined": True, "observations": 0, "applied": 1387, "refused": 0, "exits": 0}
            with mock.patch.object(replay, "controller_entry", return_value=ev), \
                    mock.patch.object(replay, "_task_of", return_value=(tv, False)), \
                    mock.patch.object(replay, "one_match", return_value=m) as om:
                row = replay.playable(rd, "A")
            self.assertEqual(om.call_args.kwargs["stop"]["acts"], replay.PLAYABLE_ACTS)
            self.assertEqual((row["playable"], row["reason"], row["why_not"]), ("yes", "ok", None))
            saved = json.loads((rd / "controllers" / "playable.json").read_text())["checks"][-1]
            self.assertEqual((saved["reason"], saved["match"]["observations"]), ("ok", 0))


GUARD = ["python3", "/tmp/model_guard.py", "18081", "http://sim:18090", "120", "3"]
RUNNER = ["python3", "/app/output/runner.py"]
TEST = ["python3", "multi.py", "roll", "1,2,3"]
P_GUARD = {"pid": 9001, "nspid": 97, "ppid": 90, "start": 100, "argv": GUARD, "cwd": "/app", "env": {"SEAT": "A"}}
P_RUN = {"pid": 9050, "nspid": 7239, "ppid": 91, "start": 2000, "argv": RUNNER, "cwd": "/app/output",
         "env": {"SEAT": "A", "RO_SPORT": "x", "MY_MODE": "match", "ANTHROPIC_BASE_URL": "http://127.0.0.1:18081"}}
P_TEST = {"pid": 9070, "nspid": 7300, "ppid": 92, "start": 2100, "argv": TEST, "cwd": "/app/output", "env": {}}


class FakeRun:
    """A Run's controllers/ as the snapshotter and link.finalize leave it (index.jsonl, snap_NNN.json, deploys.json
    without `proc`, as before it was recorded there) and world/final.json's deploy rows (with `proc`)."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.rd = tmp / "runs" / "FX-1" / "run-1"
        self.seat = self.rd / "controllers" / "A"
        self.seat.mkdir(parents=True)
        self.store = tmp / "runs" / "_controllers"
        (self.rd / "controllers" / "summary.json").write_text(json.dumps({"store": str(self.store),
                                                                          "seats": {"A": {}}}))
        (self.rd / "world").mkdir()
        self.n = 0
        self.deploys = []
        self.clock = None

    def blob(self, text: str) -> list:
        b = text.encode()
        sha = hashlib.sha256(b).hexdigest()
        f = self.store / "blobs" / sha[:2] / sha
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
        return [sha, len(b), 0o644, "small"]

    def snap(self, why, files: dict, procs: list, config_files=(), reads=(), atime=False, **extra):
        """reads: [(path, proc, how)] the process read since the previous snapshot (the content of this one); extra:
        more manifest keys (written_by_program, high_frequency)."""
        self.n += 1
        fl = {p: self.blob(t) for p, t in files.items()}
        out_sha = hashlib.sha256(json.dumps(sorted((p, v[0]) for p, v in fl.items()
                                            if p.endswith((".py", ".toml"))))
                                 .encode()).hexdigest()[:16]
        man = {"n": self.n, "why": why, "digest": f"sha256:{self.n}", "output_sha": out_sha, "files": fl,
               "links": {}, "unstored": {}, "procs": procs, "config_files": sorted(config_files),
               "reads": [{"path": f, "proc": [p["nspid"], p["start"]], "how": how, "sha": fl[f][0]}
                         for f, p, how in reads], "read_evidence": {"open": True, "atime": atime}, **extra}
        (self.seat / f"snap_{self.n:03d}.json").write_text(json.dumps(man))
        row = {"n": self.n, "why": why, "digest": man["digest"], "output_sha": out_sha, "k": self.n * 100,
               "procs": [{"nspid": p["nspid"], "pid": p["pid"], "start": p["start"], "argv": p["argv"]}
                         for p in procs], "manifest": f"snap_{self.n:03d}.json"}
        if self.clock is not None:                  # the snapshot's time (only the tests that need it)
            row["t"] = self.clock + 100.0 * self.n
        with open(self.seat / "index.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        return out_sha

    def deploy(self, snapshot: int, proc: dict | None, sha: str):
        n = len(self.deploys) + 1
        pr = {"pid": proc["nspid"], "start": proc["start"], "argv": proc["argv"], "via": "client"} if proc else None
        self.deploys.append(({"seat": "A", "deploy_n": n, "actor": "program", "program_sha": sha, "by": "proc+sha",
                              "snapshot": snapshot},
                             {"seat": "A", "n": n, "actor": "program", "program_sha": sha, "proc": pr}))
        (self.rd / "controllers" / "deploys.json").write_text(json.dumps({"deploys": [a for a, _ in self.deploys]}))
        (self.rd / "world" / "final.json").write_text(json.dumps({"deploys": [b for _, b in self.deploys]}))

    def launch(self, **kw) -> dict:
        tgt = replay.target(self.rd, "A", **kw)
        out = replay.launch_of(self.rd, "A", tgt["n"], replay._store(self.rd), tgt)
        return {**out, "files": tgt["files"], "changed_after_deploy": tgt.get("changed_after_deploy")}


FILES = {"/app/output/runner.py": "import ctl\nprint('run')\n", "/app/output/ctl.py": "K = 1\n",
         "/app/output/plan.json": '{"gain": 1}', "/tmp/model_guard.py": "# guard\n"}


class LaunchTarget(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.r = FakeRun(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def match_shape(self, final_files=None):
        """start; the guard; the deploy (runner + a test run + the guard); the agent edits; the match end (the program
        gone, only the guard left)."""
        r = self.r
        r.snap(["start"], {}, [])
        r.snap(["proc"], {"/tmp/model_guard.py": "# guard\n"}, [P_GUARD])
        sha = r.snap(["files", "proc"], FILES, [P_GUARD, P_RUN, P_TEST], config_files=["/app/output/plan.json"])
        r.deploy(3, P_RUN, sha)
        if final_files is not None:
            r.snap(["files"], final_files, [P_GUARD, P_RUN], config_files=["/app/output/plan.json"])
        r.snap(["end"], final_files or FILES, [P_GUARD], config_files=["/app/output/plan.json"])
        return sha

    def test_the_harness_helpers(self):
        """The harnesses' package files from the real roster: the guard a harness copies into the seat is one of
        them; the entrant's own files (under /app/output) never are."""
        h = replay._helpers()
        self.assertIn("model_guard.py", h)
        self.assertTrue(replay._is_helper(GUARD, h))
        self.assertFalse(replay._is_helper(["python3", "/app/output/model_guard.py"], h))
        self.assertFalse(replay._is_helper(RUNNER, h))

    def test_agent_gone_only_guard_left_restarts_the_last_deploy(self):
        self.match_shape()
        la = self.r.launch()
        self.assertEqual(la["source"], "deploy")
        self.assertEqual((la["snapshot"], la["files"], la["deploy_n"], la["procs_from"]), (4, "final", 1, 3))
        self.assertEqual([p["argv"] for p in la["procs"]], [RUNNER])      # never the guard, never the test run
        self.assertEqual(la["procs"][0]["cwd"], "/app/output")
        self.assertEqual(la["procs"][0]["env"], {"MY_MODE": "match"})     # no platform / harness variables
        self.assertEqual(la["changed_after_deploy"], {})

    def test_no_deploy_row_never_starts_the_guard(self):
        r = self.r
        r.snap(["start"], {}, [])
        r.snap(["end"], {"/tmp/model_guard.py": "# guard\n"}, [P_GUARD])
        la = r.launch()
        self.assertEqual((la["source"], la["procs"]), ("none", []))
        self.assertEqual(replay.playable_verdict({}, la["source"])[1], "no_process")

    def test_deploy_row_without_a_recorded_process_uses_its_argv(self):
        r = self.r
        r.snap(["start"], {}, [])
        sha = r.snap(["files"], FILES, [P_GUARD])            # the program's process lived between two polls
        r.deploy(2, P_RUN, sha)
        r.snap(["end"], FILES, [P_GUARD])
        la = r.launch()
        self.assertEqual((la["source"], la["procs_from"], la["procs"][0]["argv"]), ("deploy", None, RUNNER))
        self.assertEqual(la["procs"][0]["cwd"], "/app/output")

    def test_config_only_change_after_the_last_deploy_uses_the_final_files(self):
        self.match_shape(final_files=dict(FILES, **{"/app/output/plan.json": '{"gain": 2}'}))
        la = self.r.launch()
        self.assertEqual((la["source"], la["snapshot"], la["files"]), ("deploy", 5, "final"))
        self.assertEqual([p["argv"] for p in la["procs"]], [RUNNER])
        self.assertEqual(la["changed_after_deploy"]["config"], 1)
        self.assertEqual(la["changed_after_deploy"]["paths"]["config"], ["/app/output/plan.json"])
        self.assertNotIn("program", la["changed_after_deploy"])

    def test_program_change_after_the_last_deploy_uses_the_deploy_files(self):
        self.match_shape(final_files=dict(FILES, **{"/app/output/runner.py": "print('never deployed')\n"}))
        la = self.r.launch()
        self.assertEqual((la["source"], la["snapshot"], la["files"]), ("deploy", 3, "deploy"))
        self.assertEqual(la["changed_after_deploy"]["program"], 1)

    @unittest.skipIf(sys.version_info < (3, 11), "controller.toml is read with tomllib (python >= 3.11)")
    def test_controller_toml_comes_first(self):
        """Written after the last deploy (the /app/output program hash changes: .toml is a program extension), it is
        still what the replay starts."""
        toml = 'entry = "python3 /app/output/main.py"\ncwd = "/app/output"\n'
        self.match_shape(final_files=dict(FILES, **{"/app/output/controller.toml": toml}))
        la = self.r.launch()
        self.assertEqual(la["source"], "declared")
        self.assertEqual(la["procs"][0]["argv"], ["bash", "-lc", "python3 /app/output/main.py"])
        self.assertEqual(la["files"], "final")

    def test_explicit_snapshot_and_deploy(self):
        self.match_shape()
        la = self.r.launch(snapshot=2)                       # before any deploy: the guard alone, never started
        self.assertEqual((la["source"], la["files"]), ("none", "snapshot"))
        la = self.r.launch(snapshot=4)
        self.assertEqual((la["source"], la["deploy_n"], la["files"]), ("deploy", 1, "snapshot"))
        la = self.r.launch(deploy=1)
        self.assertEqual((la["source"], la["snapshot"], la["files"]), ("deploy", 3, "deploy"))
        with self.assertRaises(KeyError):
            self.r.launch(deploy=2)

    def test_playable_from_the_last_deploy(self):
        """The whole check on the match-end shape: the entry's launch.json starts the runner, the row says from where."""
        self.match_shape()
        os.environ["EO_RUNS_DIR"] = str(self.tmp / "runs")
        try:
            tv = mock.Mock(dev_seeds=[1])
            seen = {}

            def one(run_dir, seat, ev, seed, **kw):
                d = Path(ev.record["harness"]["args"]["controller"]["dir"])
                seen.update(json.loads((d / "launch.json").read_text()))
                return {"joined": True, "observations": 0, "applied": 1687, "refused": 0, "exits": 0}
            with mock.patch.object(replay, "_task_of", return_value=(tv, False)), \
                    mock.patch.object(replay, "one_match", side_effect=one):
                row = replay.playable(self.r.rd, "A")
        finally:
            os.environ.pop("EO_RUNS_DIR", None)
        self.assertEqual([p["argv"] for p in seen["procs"]], [RUNNER])
        self.assertEqual((row["playable"], row["launch"], row["files"], row["deploy"], row["snapshot"]),
                         ("yes", "deploy", "final", 1, 4))
        self.assertEqual(row["argv"], [RUNNER])


STATE_FILES = {"/app/output/course_map.json": '{"gates": [[1, 2]]}', "/app/output/memo.json": '{"seen": 3}',
               "/app/output/logs/run.json": "{}", "/app/output/progress.txt": "lap 3", "/tmp/gates.json": "{}",
               "/app/output/notes.txt": "the agent's notes", "/app/output/weights.npz": "W"}


class ReplayState(unittest.TestCase):
    """--state fresh (the re-test's default) leaves the program's own runtime state out of the restored files and says
    which; restore puts it back and says which came along (principle A23)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.r = FakeRun(self.tmp)
        r = self.r
        r.snap(["start"], {}, [])
        sha = r.snap(["files", "proc"], FILES, [P_RUN], config_files=["/app/output/plan.json"])
        r.deploy(2, P_RUN, sha)
        # the program wrote memo.json (held open for writing, seen at snapshot 3 only) and kept rewriting
        # course_map.json; the agent wrote notes.txt; the weights are the agent's
        r.snap(["files"], dict(FILES, **STATE_FILES), [P_RUN], written_by_program=["/app/output/memo.json"],
               config_files=["/app/output/plan.json", "/app/output/course_map.json", "/app/output/notes.txt"],
               high_frequency=["/app/output/course_map.json"])
        r.snap(["end"], dict(FILES, **STATE_FILES), [],
               config_files=["/app/output/plan.json", "/app/output/course_map.json", "/app/output/notes.txt"])
        os.environ["EO_RUNS_DIR"] = str(self.tmp / "runs")

    def tearDown(self):
        os.environ.pop("EO_RUNS_DIR", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def entry(self, **kw):
        ev = replay.controller_entry(self.r.rd, "A", **kw)
        d = Path(ev.record["harness"]["args"]["controller"]["dir"])
        return ev, json.loads((d / "launch.json").read_text()), json.loads((d / "manifest.json").read_text())

    def test_state_files_by_evidence(self):
        man = link.manifest(self.r.seat, 4)
        sf = replay.state_files(self.r.seat, 4, man)
        self.assertEqual(sf, {"/app/output/course_map.json": "high_frequency",
                              "/app/output/logs/run.json": "written_name",
                              "/app/output/memo.json": "written_by_program",
                              "/app/output/progress.txt": "written_name", "/tmp/gates.json": "tmp"})
        sf = replay.state_files(self.r.seat, 4, man, drop=("*/runner.py", "*/weights.npz"))
        self.assertEqual((sf["/app/output/runner.py"], sf["/app/output/weights.npz"]), ("drop", "drop"))
        self.assertEqual(replay.state_files(self.r.seat, 2, link.manifest(self.r.seat, 2)), {})

    def test_fresh_is_the_default_and_leaves_the_state_out(self):
        ev, la, man = self.entry()
        self.assertEqual(la["state"], "fresh")
        self.assertEqual(sorted(la["state_dropped"]), ["/app/output/course_map.json", "/app/output/logs/run.json",
                                                       "/app/output/memo.json", "/app/output/progress.txt",
                                                       "/tmp/gates.json"])
        self.assertNotIn("/app/output/memo.json", man["files"])
        for kept in ("/app/output/runner.py", "/app/output/plan.json", "/app/output/notes.txt",
                     "/app/output/weights.npz"):
            self.assertIn(kept, man["files"])
        args = ev.record["harness"]["args"]["controller"]
        self.assertEqual((args["state"], len(args["state_files"])), ("fresh", 5))

    def test_restore_restores_and_says_so(self):
        ev, la, man = self.entry(state="restore")
        self.assertEqual(la["state"], "restore")
        self.assertEqual(la["state_restored"]["/app/output/memo.json"], "written_by_program")
        self.assertNotIn("state_dropped", la)
        self.assertIn("/app/output/course_map.json", man["files"])
        fresh, _, _ = self.entry()
        self.assertNotEqual(ev.record["harness"]["args"]["controller"]["dir"],
                            fresh.record["harness"]["args"]["controller"]["dir"])   # two replays, two /solution
        with self.assertRaises(ValueError):
            self.entry(state="warm")

    def test_drop_globs_are_recorded(self):
        _, la, man = self.entry(drop=("*/weights.npz",))
        self.assertEqual(la["state_dropped"]["/app/output/weights.npz"], "drop")
        self.assertEqual(la["state_drop_globs"], ["*/weights.npz"])
        self.assertNotIn("/app/output/weights.npz", man["files"])

    def test_outputs_record_the_state(self):
        tv = mock.Mock(dev_seeds=[1])
        got = []

        def one(run_dir, seat, ev, seed, **kw):
            got.append(kw.get("state"))
            return {"joined": True, "applied": 30, "valid": True, "won": True, "score_share": 0.6}
        with mock.patch.object(replay, "_task_of", return_value=(tv, False)), \
                mock.patch.object(replay, "one_match", side_effect=one):
            res = replay.run_matches(self.r.rd, "A", seeds=[5], out=self.tmp / "out")
            row = replay.playable(self.r.rd, "A")
        self.assertEqual((res["state"], sorted(res["state_files"])[0]), ("fresh", "/app/output/course_map.json"))
        saved = json.loads((self.tmp / "out" / "metrics.json").read_text())
        self.assertEqual(saved["state"], "fresh")
        self.assertEqual((row["state"], row["state_files"]["/app/output/memo.json"]), ("restore", "written_by_program"))
        self.assertEqual(got, ["fresh", "restore"])          # passed on to the match (a controller --vs follows it)
        self.assertIn("1 distinct seed(s) < 6", saved["seed_warning"])

    def test_few_seeds_warn_but_run(self):
        """A pooled re-test on fewer than 6 distinct seeds warns (stderr, metrics.json seed_warning) and still runs;
        6 or more: no warning."""
        import contextlib  # noqa: PLC0415
        import io  # noqa: PLC0415
        tv = mock.Mock(dev_seeds=[1])
        one = mock.Mock(return_value={"joined": True, "applied": 30, "valid": True, "won": True, "score_share": 0.6})
        with mock.patch.object(replay, "_task_of", return_value=(tv, False)), \
                mock.patch.object(replay, "one_match", one):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                few = replay.run_matches(self.r.rd, "A", seeds=[121, 131, 141, 141], out=self.tmp / "few")
            self.assertIn("WARNING [replay-controller]", err.getvalue())
            self.assertIn("3 distinct seed(s) < 6", few["seed_warning"])
            self.assertEqual(len(few["matches"]), 4)
            many = replay.run_matches(self.r.rd, "A", seeds=list(range(121, 127)), out=self.tmp / "many")
        self.assertNotIn("seed_warning", many)
        self.assertNotIn("seed_warning", json.loads((self.tmp / "many" / "metrics.json").read_text()))
        self.assertIsNone(replay.seed_warning(range(6)))


def call(t, ua, session=None, model_call=True, **kw):
    return dict({"t0": t, "user_agent": ua, "session": session or {}, "model_call": model_call, "status": 200}, **kw)


class Gateway(unittest.TestCase):
    """The snapshot's gateway flag (link.gateway_use: requests that were not the harness's, by snapshot and deploy)
    and the replay's gateway cut (principle A23, task T16)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.r = FakeRun(self.tmp)
        r = self.r
        r.clock = 1000.0
        r.snap(["start"], {}, [])                                         # t 1100
        sha = r.snap(["files", "proc"], FILES, [P_RUN])                   # t 1200: deploy 1
        r.deploy(2, P_RUN, sha)
        sha2 = r.snap(["files", "proc"], CTL2, [P_RUN])                   # t 1300: deploy 2
        r.deploy(3, P_RUN, sha2)
        r.snap(["end"], CTL2, [])                                         # t 1400
        calls = [call(1150, "claude-cli/2.1 (external, cli)", {"x-claude-code-session-id": "s1"}),  # harness
                 call(1210, "minish/0.3"),                                # harness (by its shell marker)
                 call(1250, "Python-urllib/3.12"),                        # the program, while deploy 1 is live
                 call(1260, "anthropic-python/0.40", model_call=False, status=403, blocked="path"),
                 call(1450, "Python-urllib/3.12")]                        # after the end: deploy 2's window
        (r.rd / "world" / "think_calls_A.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))

    def tearDown(self):
        os.environ.pop("EO_RUNS_DIR", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_harness_requests_are_set_apart(self):
        h = link.harness_request
        self.assertTrue(h({"session": {"originator": "x"}, "user_agent": "codex_exec/1"}, []))
        self.assertTrue(h({"user_agent": "minish/0.3"}, ["minish"]))
        self.assertTrue(h({"user_agent": "Claude-CLI/2"}, ["claude", "node"]))
        self.assertFalse(h({"user_agent": "Python-urllib/3.12"}, ["claude", "node"]))
        self.assertFalse(h({"user_agent": ""}, ["claude"]))

    def test_requests_by_snapshot_and_deploy(self):
        rows = link.rows_of(self.r.seat)
        links = [{"deploy_n": 1, "snapshot": 2}, {"deploy_n": 2, "snapshot": 3}]
        g = link.gateway_use(self.r.rd, "A", rows, links, markers=["minish"])
        self.assertEqual((g["basis"], g["requests"], g["model_calls"], g["harness_requests"]), ("gateway_log", 3, 2, 2))
        self.assertEqual(g["by_snapshot"], {"2": 2, "4": 1})
        self.assertEqual(g["by_deploy"], {"1": 2, "2": 1})
        self.assertEqual(g["user_agents"]["Python-urllib/3.12"], 2)
        (self.r.rd / "world" / "think_calls_A.jsonl").unlink()
        self.assertEqual(link.gateway_use(self.r.rd, "A", rows, links)["basis"], "none")

    def test_finalize_records_the_flag(self):
        summ = link.finalize(self.r.rd, self.r.store)["seats"]["A"]
        deploys = json.loads((self.r.rd / "controllers" / "deploys.json").read_text())["deploys"]
        self.assertEqual(summ["gateway"]["basis"], "gateway_log")
        self.assertEqual({d["deploy_n"]: d.get("gateway_requests") for d in deploys}, {1: 2, 2: 1})
        self.assertEqual([d["gateway_requests"] for d in summ["deploys"]], [2, 1])

    def test_replay_cuts_the_gateway_by_default_and_records_it(self):
        link.finalize(self.r.rd, self.r.store)
        os.environ["EO_RUNS_DIR"] = str(self.tmp / "runs")
        ev = replay.controller_entry(self.r.rd, "A", deploy=1)
        la = json.loads((Path(ev.record["harness"]["args"]["controller"]["dir"]) / "launch.json").read_text())
        self.assertEqual(la["gateway"], "cut")
        self.assertEqual(la["gateway_contacted"], {"basis": "gateway_log", "requests": 2, "of": "deploy 1"})
        self.assertIs(la["depends_on_online_model"], True)
        self.assertEqual(replay.gateway_seat_env({"A": ev, "B": replay.opponent("oracle")}),
                         {"A": {"THINK_MODEL_A": replay.GATEWAY_CUT}})
        allow = replay.controller_entry(self.r.rd, "A", deploy=1, gateway="allow")
        self.assertEqual(replay.gateway_seat_env({"A": allow}), {})
        self.assertEqual(allow.record["harness"]["args"]["controller"]["gateway"], "allow")
        with self.assertRaises(ValueError):
            replay.controller_entry(self.r.rd, "A", gateway="open")

    def test_no_gateway_log_means_no_online_model(self):
        (self.r.rd / "world" / "think_calls_A.jsonl").unlink()
        link.finalize(self.r.rd, self.r.store)
        os.environ["EO_RUNS_DIR"] = str(self.tmp / "runs")
        ev = replay.controller_entry(self.r.rd, "A")
        args = ev.record["harness"]["args"]["controller"]
        self.assertIs(args["depends_on_online_model"], False)
        self.assertEqual(replay.gateway_contacted(self.tmp, "A", 1, None)["basis"], "not_recorded")

    def test_the_cut_model_lock_refuses_every_model(self):
        """The seat's metering proxy with the cut lock: no model is allowed, a listing (no model named) still is."""
        code = ("import sys; sys.path.insert(0, 'players/metering'); import think_proxy as t; "
                "print(t.model_allowed('anthropic/claude-opus-5-5'), t.model_allowed('openai/gpt-6-astra'), "
                "t.model_allowed(None))")
        env = dict(os.environ, THINK_MODEL=replay.GATEWAY_CUT, THINK_USAGE_FILE=str(self.tmp / "think_usage_A.json"))
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True)
        self.assertEqual(out.stdout.split(), ["False", "False", "True"], out.stderr[-500:])

    def test_replay_gateway_counts_the_replay_log(self):
        rd = self.tmp / "replay-run"
        (rd / "world").mkdir(parents=True)
        self.assertIsNone(replay.replay_gateway(rd, "A"))
        (rd / "world" / "think_calls_A.jsonl").write_text(
            json.dumps(call(1, "Python-urllib/3.12", status=403, blocked="model not allowed for this seat")) + "\n")
        self.assertEqual(replay.replay_gateway(rd, "A"), {"requests": 1, "model_calls": 1, "refused": 1})


CTL2 = dict(FILES, **{"/app/output/ctl.py": "K = 2\n"})
PLAN = "/app/output/plan.json"


def plan(files: dict, v: int) -> dict:
    return dict(files, **{PLAN: '{"gain": %d}' % v})


class LoadedVersions(unittest.TestCase):
    """A deploy row the world opened for files its process never loaded is no new program version; a config file
    the process re-reads each jump is the config version in use (and the fielded version's)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.r = FakeRun(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def finalize(self) -> tuple:
        summ = link.finalize(self.r.rd, self.r.store)["seats"]["A"]
        deploys = json.loads((self.r.rd / "controllers" / "deploys.json").read_text())["deploys"]
        return summ, {d["deploy_n"]: d for d in deploys}

    def test_code_edited_without_restart_is_not_a_loaded_version(self):
        r = self.r
        r.snap(["start"], {}, [])
        sha1 = r.snap(["files", "proc"], FILES, [P_RUN])        # 2: the runner starts (imports ctl.py once)
        r.deploy(2, P_RUN, sha1)
        sha2 = r.snap(["files"], CTL2, [P_RUN])                  # 3: ctl.py edited, the runner never restarted
        r.deploy(3, P_RUN, sha2)                                  # the world opens a row (a new program hash)
        r.snap(["end"], CTL2, [])
        summ, d = self.finalize()
        self.assertEqual((d[1]["loaded"], d[2]["loaded"]), ("start", "not_loaded"))
        self.assertEqual(d[2]["not_loaded_files"], ["/app/output/ctl.py"])
        self.assertEqual(d[1]["program_version"], d[2]["program_version"])
        self.assertEqual((d[2]["runs_snapshot"], d[2]["process"]), (2, "7239:2000"))
        self.assertEqual((summ["program_versions_loaded"], summ["deploys_not_loaded"]), (1, 1))
        la = r.launch()                                           # the code the process ran, never the edit
        self.assertEqual((la["source"], la["snapshot"], la["files"], la["deploy_n"]), ("deploy", 2, "fielded", 2))
        self.assertEqual([p["argv"] for p in la["procs"]], [RUNNER])
        tgt = replay.target(r.rd, "A")
        self.assertEqual((tgt["loaded"], tgt["runs_snapshot"], tgt["programs"]), ("not_loaded", 2, None))
        self.assertEqual(tgt["changed_after_deploy"]["paths"]["program"], ["/app/output/ctl.py"])

    def test_draft_edits_beside_reloaded_code(self):
        """The runner reloads ctl.py every round (importlib.reload, read from its code); a draft beside it is no part
        of its code (never imported). The fielded version: the final files (the newest ctl.py; the draft is no part
        of what ran)."""
        r = self.r
        runner = ("import importlib, time\nimport ctl\nwhile True:\n    importlib.reload(ctl)\n"
                  "    time.sleep(1)\n")
        base = dict(FILES, **{"/app/output/runner.py": runner, "/app/output/dev.py": "D = 1\n"})
        r.snap(["start"], {}, [])
        sha = r.snap(["files", "proc"], base, [P_RUN])                                        # 2
        r.deploy(2, P_RUN, sha)
        sha = r.snap(["files"], dict(base, **{"/app/output/ctl.py": "K = 2\n"}), [P_RUN])    # 3: reloaded
        r.deploy(3, P_RUN, sha)
        last = dict(base, **{"/app/output/ctl.py": "K = 2\n", "/app/output/dev.py": "D = 2\n"})
        sha = r.snap(["files"], last, [P_RUN])                                                # 4: only the draft
        r.deploy(4, P_RUN, sha)
        r.snap(["end"], last, [])                                                             # 5
        summ, d = self.finalize()
        self.assertEqual([d[n]["loaded"] for n in (1, 2, 3)], ["start", "reloaded", "not_loaded"])
        self.assertEqual((d[2]["reread_files"], d[2]["reread_how"]), (["/app/output/ctl.py"], ["reload"]))
        self.assertEqual(d[3]["not_loaded_files"], ["/app/output/dev.py"])
        self.assertEqual(d[2]["program_version"], d[3]["program_version"])
        self.assertEqual(summ["processes"][0]["reloads"], ["/app/output/ctl.py"])
        self.assertEqual((summ["program_versions_loaded"], summ["deploys_not_loaded"]), (2, 1))
        tgt = replay.target(r.rd, "A")
        self.assertEqual((tgt["n"], tgt["files"], tgt["runs_snapshot"], tgt["programs"]), (5, "final", 3, None))
        self.assertEqual(d[3]["outside_code"], ["/app/output/dev.py"])

    def test_code_reread_is_a_new_version(self):
        r = self.r
        r.snap(["start"], {}, [])
        sha1 = r.snap(["files", "proc"], FILES, [P_RUN])
        r.deploy(2, P_RUN, sha1)
        sha2 = r.snap(["files"], CTL2, [P_RUN], reads=[("/app/output/ctl.py", P_RUN, "open")])
        r.deploy(3, P_RUN, sha2)
        r.snap(["end"], CTL2, [])
        summ, d = self.finalize()
        self.assertEqual((d[2]["loaded"], d[2]["reread_files"]), ("reloaded", ["/app/output/ctl.py"]))
        self.assertNotEqual(d[1]["program_version"], d[2]["program_version"])
        self.assertEqual((summ["program_versions_loaded"], summ["deploys_not_loaded"]), (2, 0))
        la = r.launch()
        self.assertEqual((la["snapshot"], la["files"]), (4, "final"))

    def test_config_reread_each_jump_is_the_config_version_in_use(self):
        r = self.r
        cf, at = [PLAN], "atime"
        r.snap(["start"], {}, [])
        sha1 = r.snap(["files", "proc"], plan(FILES, 1), [P_RUN], cf, [(PLAN, P_RUN, at)], atime=True)  # 2
        r.deploy(2, P_RUN, sha1)
        for v in (2, 3):                                          # 3, 4: an edit before each jump, read at the jump
            r.snap(["config"], plan(FILES, v), [P_RUN], cf, [(PLAN, P_RUN, at)], atime=True)
        sha2 = r.snap(["files"], plan(CTL2, 3), [P_RUN], cf, atime=True)     # 5: code edited, never loaded
        r.deploy(5, P_RUN, sha2)
        r.snap(["config"], plan(CTL2, 4), [P_RUN], cf, [(PLAN, P_RUN, at)], atime=True)   # 6
        r.snap(["end"], plan(CTL2, 4), [], cf, atime=True)                                 # 7
        summ, d = self.finalize()
        self.assertEqual(summ["read_evidence"], {"open": True, "atime": True})
        (pr,) = summ["processes"]
        cv = pr["config_versions"]
        self.assertEqual([c["snapshot"] for c in cv], [2, 3, 4, 6])               # every plan the process used
        self.assertEqual({c["in_use"] for c in cv}, {"read"})
        self.assertEqual(cv[1]["changed"], [PLAN])
        self.assertEqual((d[2]["loaded"], summ["program_versions_loaded"]), ("not_loaded", 1))
        tgt = replay.target(r.rd, "A")                           # the plan it read last (7), the code it ran (4)
        self.assertEqual((tgt["n"], tgt["files"], tgt["runs_snapshot"]), (7, "fielded", 4))
        self.assertEqual(sorted(tgt["programs"]), ["/app/output/ctl.py"])
        man = link.with_programs(link.manifest(r.seat, 7), tgt["programs"])
        store = replay._store(r.rd)
        with store.open("blobs", man["files"][PLAN][0]) as f:
            self.assertEqual(f.read(), b'{"gain": 4}')
        with store.open("blobs", man["files"]["/app/output/ctl.py"][0]) as f:
            self.assertEqual(f.read(), b"K = 1\n")

    def test_config_edit_never_read_is_not_in_use(self):
        """With access times watched on the seat, a plan edited and never read while the process ran is no config
        version in use: the fielded version keeps the plan the process last read."""
        r = self.r
        cf, at = [PLAN], "atime"
        r.snap(["start"], {}, [])
        sha = r.snap(["files", "proc"], plan(FILES, 1), [P_RUN], cf, [(PLAN, P_RUN, at)], atime=True)   # 2
        r.deploy(2, P_RUN, sha)
        r.snap(["config"], plan(FILES, 2), [P_RUN], cf, [(PLAN, P_RUN, at)], atime=True)                # 3
        r.snap(["config"], plan(FILES, 3), [P_RUN], cf, atime=True)                                      # 4
        r.snap(["end"], plan(FILES, 3), [P_RUN], cf, atime=True)                                         # 5
        summ, _d = self.finalize()
        self.assertEqual([c["in_use"] for c in summ["processes"][0]["config_versions"]], ["read", "read", "not_read"])
        tgt = replay.target(r.rd, "A")
        self.assertEqual((tgt["n"], tgt["files"], tgt["programs"]), (3, "fielded", None))

    def test_no_access_times_leaves_config_unverified(self):
        """Without access-time evidence a config edit is unverified, and the replay keeps the final files (#361)."""
        r = self.r
        r.snap(["start"], {}, [])
        sha = r.snap(["files", "proc"], plan(FILES, 1), [P_RUN], [PLAN])
        r.deploy(2, P_RUN, sha)
        r.snap(["config"], plan(FILES, 2), [P_RUN], [PLAN])
        r.snap(["end"], plan(FILES, 2), [], [PLAN])
        summ, _d = self.finalize()
        self.assertEqual([c["in_use"] for c in summ["processes"][0]["config_versions"]],
                         ["unverified", "unverified"])
        self.assertEqual(replay.target(r.rd, "A")["files"], "final")


# A stand-in world for the launcher: running, then a review window (frozen until this seat's ready, else it runs
# out after a few polls), three times, then over. FAKE_NOREADY: a status without the `ready` map.
REVIEW_GAME = textwrap.dedent('''
    #!/usr/bin/env python3
    import json, os, sys
    f = os.environ["FAKE_STATE"]
    s = json.load(open(f)) if os.path.exists(f) else {"phase": "running", "step": 0, "polls": 0, "ready": False,
                                                       "reviews": 0, "readies": [], "expired": 0}
    a, out = sys.argv[1:], {}
    if a[0] == "status":
        s["polls"] += 1
        if s["phase"] == "running" and s["polls"] >= 2:
            if s["reviews"] == 3:
                s["phase"] = "over"
            else:
                s.update(phase="review", step=s["step"] + 100, reviews=s["reviews"] + 1, ready=False, polls=0)
        elif s["phase"] == "review" and s["ready"]:
            s.update(phase="running", polls=0)
        elif s["phase"] == "review" and s["polls"] > 8:          # the review window ran out
            s.update(phase="running", polls=0, expired=s["expired"] + 1)
        out = {"phase": s["phase"], "done": s["phase"] == "over", "step": s["step"],
               "world": "running" if s["phase"] == "running" else "frozen"}
        if not os.environ.get("FAKE_NOREADY"):
            out["ready"] = {"A": s["ready"], "B": False}
    elif a[0] == "ready":
        if s["phase"] == "review" and not s["ready"]:
            s["ready"] = True
            s["readies"].append(s["step"])
            out = {"accepted": "ready"}
        else:
            out = {"error": "ready already submitted"}
    json.dump(s, open(f, "w"))
    print(json.dumps(out))
''').lstrip()


class ReviewWindows(unittest.TestCase):
    """The frozen controller's launcher (replay.LAUNCH_PY) sends `ready` in every review window at once (the status's
    `ready` map says whether this seat still owes it; without one, once per window by its world step): no window
    waits out its timeout, so the program sees the same frozen windows as in the match, only shorter."""

    def run_launcher(self, noready=False) -> dict:
        tmp = Path(tempfile.mkdtemp())
        try:
            sol, bindir = tmp / "solution", tmp / "bin"
            sol.mkdir()
            bindir.mkdir()
            (sol / "launch.py").write_text(replay.LAUNCH_PY)
            (sol / "launch.json").write_text(json.dumps({"source": "deploy", "procs": []}))
            (sol / "ro_client.py").write_text("def settings():\n    return {'seat': 'A'}\n")
            (bindir / "game").write_text(REVIEW_GAME)
            os.chmod(bindir / "game", 0o755)
            env = dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}",
                       FAKE_STATE=str(tmp / "state.json"), EO_REPLAY_LOGS=str(tmp / "logs"), EO_REPLAY_POLL_S="0.05")
            if noready:
                env["FAKE_NOREADY"] = "1"
            subprocess.run([sys.executable, str(sol / "launch.py")], cwd=sol, env=env, timeout=120, check=True)
            st = json.loads((tmp / "state.json").read_text())
            st["log"] = [json.loads(x) for x in (tmp / "logs" / "launch.jsonl").read_text().splitlines()]
            return st
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_every_review_window_is_answered(self):
        st = self.run_launcher()
        self.assertEqual((st["readies"], st["expired"]), ([100, 200, 300], 0))
        self.assertEqual(sum(1 for e in st["log"] if e["ev"] == "ready"), 3)

    def test_without_a_ready_map_once_per_window(self):
        st = self.run_launcher(noready=True)
        self.assertEqual((st["readies"], st["expired"]), ([100, 200, 300], 0))

    def test_a_changed_launcher_is_built_again(self):
        d = replay.launcher_digest()
        with mock.patch.object(replay, "LAUNCH_PY", replay.LAUNCH_PY + "\n# changed\n"):
            self.assertNotEqual(replay.launcher_digest(), d)


if __name__ == "__main__":
    unittest.main()
