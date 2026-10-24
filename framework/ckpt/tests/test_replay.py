#!/usr/bin/env python3
"""Unit tests of the controller replay's playable check (framework/ckpt/replay.py): the verdict and the early end.
An act-only program (one that takes its state from its act replies and never calls observe, as stunt-car programs
do) is playable: observations are recorded, never required. What a replay starts without controller.toml: the last
deploy row's program process (never the harness's processes, which are all a match-end snapshot still holds), with
the final files when only config files changed after that deploy; controller.toml first when present.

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

from framework.ckpt import replay  # noqa: E402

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

    def blob(self, text: str) -> list:
        b = text.encode()
        sha = hashlib.sha256(b).hexdigest()
        f = self.store / "blobs" / sha[:2] / sha
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
        return [sha, len(b), 0o644, "small"]

    def snap(self, why, files: dict, procs: list, config_files=()):
        self.n += 1
        fl = {p: self.blob(t) for p, t in files.items()}
        out_sha = hashlib.sha256(json.dumps(sorted((p, v[0]) for p, v in fl.items()
                                            if p.endswith((".py", ".toml"))))
                                 .encode()).hexdigest()[:16]
        man = {"n": self.n, "why": why, "digest": f"sha256:{self.n}", "output_sha": out_sha, "files": fl,
               "links": {}, "unstored": {}, "procs": procs, "config_files": sorted(config_files)}
        (self.seat / f"snap_{self.n:03d}.json").write_text(json.dumps(man))
        row = {"n": self.n, "why": why, "digest": man["digest"], "output_sha": out_sha, "k": self.n * 100,
               "procs": [{"nspid": p["nspid"], "pid": p["pid"], "start": p["start"], "argv": p["argv"]}
                         for p in procs], "manifest": f"snap_{self.n:03d}.json"}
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


FILES = {"/app/output/runner.py": "print('run')\n", "/app/output/ctl.py": "K = 1\n",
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


if __name__ == "__main__":
    unittest.main()
