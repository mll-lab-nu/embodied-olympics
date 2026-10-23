#!/usr/bin/env python3
"""Unit tests of the controller snapshots (framework/ckpt): the snapshotter on a seat directory of this machine
(deploy triggers, content addressing, the weights quota, what is omitted), the act headers' program hash, the program
processes, the deploy linking. No container.

    python3 framework/ckpt/tests/test_snap.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.ckpt import link, snap  # noqa: E402


def seat(tmp: Path):
    """A seat with /app on tmp/app and $HOME on tmp/home."""
    (tmp / "app" / "output").mkdir(parents=True)
    (tmp / "home" / ".claude").mkdir(parents=True)
    (tmp / "home" / ".claude" / "session.json").write_text("{}")
    (tmp / "home" / ".claude" / ".credentials.json").write_text("secret")
    rules = snap.Rules(["/app", "/home/player"], exclude=["/home/player/.claude/.credentials.json"],
                       markers=["claude", "codex"], home="/home/player", small_max=1 << 20)
    reader = snap.LocalReader([("/app", str(tmp / "app")), ("/home/player", str(tmp / "home"))], rules)
    return rules, reader


class Snapshots(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.tmp = Path(self.td.name)
        self.rules, self.reader = seat(self.tmp)
        self.store = snap.Store(str(self.tmp / "store"))
        self.out = self.tmp / "out"
        self.k = [0]
        self.sn = snap.Snapshotter("A", self.reader, self.store, str(self.out), self.rules, quota=5 << 20,
                                   clock=lambda: self.k[0])
        snap.MIN_GAP_S, snap.WEIGHTS_GAP_S = 0.0, 0.0

    def tearDown(self):
        self.td.cleanup()

    def rows(self):
        return link.rows_of(self.out / "A")

    def man(self, n):
        return link.manifest(self.out / "A", n)

    def test_deploys_and_store(self):
        out = self.tmp / "app" / "output"
        (out / "play.py").write_text("print(1)\n")
        (out / "policy.npz").write_bytes(os.urandom(2 << 20))       # weights (over small_max: stored all the same)
        (out / "match.log").write_bytes(b"x" * (2 << 20))            # a large log: omitted, counted
        (out / "frame.png").write_bytes(b"png")                      # media: omitted
        self.sn.poll()                                               # start
        self.assertEqual([r["why"] for r in self.rows()], [["start"]])
        m = self.man(1)
        self.assertEqual(set(m["files"]), {"/app/output/play.py", "/app/output/policy.npz"})
        self.assertEqual(m["files"]["/app/output/policy.npz"][3], "weights")
        self.assertEqual(m["omitted"]["large_log"]["files"], 1)
        self.assertEqual(m["omitted"]["media"]["files"], 1)
        self.assertNotIn("harness", m["omitted"])                   # $HOME/.claude: the agent's state, never listed
        self.assertFalse([p for p in m["files"] if "/.claude" in p])  # (the Agent Snapshot keeps it), nor are the
        self.assertNotIn("credential", m["omitted"])                # credential paths ever listed or read
        sha = m["files"]["/app/output/policy.npz"][0]
        self.assertTrue(self.store.has("weights", sha))
        self.assertTrue(Path(self.store.path("weights", sha)).is_file())
        self.sn.poll()                                               # nothing changed: no snapshot
        self.assertEqual(len(self.rows()), 1)
        time.sleep(0.01)
        (out / "play.py").write_text("print(2)\n")                   # a deploy: the program changed
        self.k[0] = 120
        self.sn.poll()                                               # seen, not settled yet
        self.assertEqual(len(self.rows()), 1)
        self.sn.poll()                                               # settled: snapshot 2
        r = self.rows()
        self.assertEqual(r[-1]["why"], ["files"])
        self.assertEqual(r[-1]["k"], 120)
        self.assertEqual(r[-1]["new_blobs"], 1)                      # only the changed file is new
        self.assertNotEqual(r[0]["program_sha"], r[1]["program_sha"])
        (out / "policy2.pt").write_bytes(os.urandom(4 << 20))        # over the 5 MiB quota with the first: recorded
        self.sn.poll(), self.sn.poll()
        m = self.man(len(self.rows()))
        self.assertIn("/app/output/policy2.pt", m["unstored"])
        self.assertEqual(m["unstored"]["/app/output/policy2.pt"]["why"], "over_quota")
        self.assertEqual(m["weights"]["over_quota"], ["/app/output/policy2.pt"])
        self.sn.end()
        self.assertEqual(self.rows()[-1]["why"], ["end"])

    def test_client_sha_matches_core(self):
        out = self.tmp / "app" / "output"
        (out / "pkg").mkdir()
        (out / "b.py").write_text("b\n")
        (out / "pkg" / "a.py").write_text("a\n")
        (out / "pkg" / "c.toml").write_text("c=1\n")
        (out / "Makefile").write_text("all:\n")
        (out / "notes.md").write_text("not a program file\n")
        self.sn.poll()
        m = self.man(1)
        sys.path.insert(0, str(REPO))
        from core import client  # noqa: PLC0415
        want, _ = client.program_sha(str(out))
        self.assertEqual(m["output_sha"], want)

    def test_program_processes(self):
        yes = [["python3", "-u", "/app/output/run_match.py", "6"], ["bash", "/app/output/go.sh"],
               ["setsid", "nohup", "python3", "play.py"], ["timeout", "600", "python3", "x.py"], ["/app/output/ctl"]]
        no = [["bash", "-lc", "python3 run.py"], ["sleep", "infinity"], ["bash", "/eo/ctl/seat_entry.sh", "seat_a"],
              ["python3", "/usr/local/bin/game", "act"], ["claude", "-p"], ["node", "/usr/lib/claude/cli.js"],
              ["python3", "-m", "pip", "install", "x"], ["python3", "-c", "print(1)"], ["bash"],
              ["python3", "/eo/ctl/exec_agent.py", "/eo/x/exec.sock"], ["tail", "-f", "log"]]
        for a in yes:
            self.assertTrue(snap.is_program_proc(a, ["claude", "node"]), a)
        for a in no:
            self.assertFalse(snap.is_program_proc(a, ["claude", "node"]), a)

    def test_new_process_is_a_deploy(self):
        (self.tmp / "app" / "output" / "play.py").write_text("print(1)\n")
        procs = [{"pid": 10, "nspid": 10, "ppid": 1, "start": 5, "args": ["sleep", "infinity"]}]
        with mock.patch.object(self.reader, "pids", lambda: [10]), \
                mock.patch.object(snap, "proc_info", lambda pid: dict(procs[0]) if pid == 10 else None):
            self.sn.poll()
        p2 = {"pid": 11, "nspid": 11, "ppid": 1, "start": 9, "args": ["python3", "/app/output/play.py"]}
        table = {10: procs[0], 11: p2}
        with mock.patch.object(self.reader, "pids", lambda: [10, 11]), \
                mock.patch.object(snap, "proc_info", lambda pid: dict(table[pid])), \
                mock.patch.object(snap, "proc_detail", lambda pid: {"cwd": "/app/output", "fds": [],
                                                                    "env": {"PATH": "/usr/bin", "API_KEY": "x"}}):
            self.sn.poll()                                   # first seen: not yet a deploy
            self.assertEqual(len(self.rows()), 1)
            self.sn.seen[(11, 9)] -= 10                      # it lived through a poll
            self.sn.poll()
        r = self.rows()
        self.assertEqual(r[-1]["why"], ["proc"])
        m = self.man(2)
        self.assertEqual(m["procs"][0]["argv"], ["python3", "/app/output/play.py"])
        self.assertEqual(m["procs"][0]["env"]["API_KEY"], "<redacted>")
        self.assertTrue(m["same_files_as_previous"])
        self.assertEqual(m["new_blobs"], 0)


class ConfigFiles(Snapshots):
    """A file the program reads (a jump plan) is part of the controller: editing it is a new version ("config"),
    distinct from a program change; a file the seat keeps writing (state, logs) never triggers a snapshot."""

    def test_config_change_is_a_version_and_writers_do_not_storm(self):
        out = self.tmp / "app" / "output"
        snap.CONFIG_GAP_S, snap.MAX_SETTLE_S = 0.0, 0.0
        (out / "jump.py").write_text("import json; plan = json.load(open('plan.json'))\n")
        (out / "plan.json").write_text('{"pitch": 0.3}')
        (out / "tuning.json").write_text('{"kp": 1}')
        self.sn.poll()                                               # start
        for i in range(4):                                           # the agent edits the plan the program reads
            time.sleep(0.01)
            (out / "plan.json").write_text('{"pitch": %s}' % (0.4 + i / 10))
            self.sn.poll(), self.sn.poll()
            snap.NOISY_WINDOW_S = 0.0 if i < 3 else snap.NOISY_WINDOW_S   # edits minutes apart, not a writer
        rows = self.rows()
        cfg = [r for r in rows if r["why"] == ["config"]]
        self.assertEqual(len(cfg), 4, [r["why"] for r in rows])
        self.assertTrue(all(r["changed"] == {"config": 1} for r in cfg), [r["changed"] for r in cfg])
        self.assertEqual(len({r["program_sha"] for r in rows}), 1)    # the program never changed ...
        self.assertEqual(len({r["controller_sha"] for r in rows}), 5)  # ... the controller did, 4 times
        m = self.man(rows[-1]["n"])
        self.assertIn("/app/output/plan.json", m["config_files"])
        self.assertEqual(m["changed"], {"config": ["/app/output/plan.json"]})
        n0 = len(rows)
        snap.NOISY_WINDOW_S, snap.CONFIG_GAP_S, snap.MAX_SETTLE_S = 300.0, 20.0, 20.0   # the real settings
        for i in range(12):                                          # the program writes its state every poll
            time.sleep(0.01)
            (out / "pose.json").write_text('{"x": %d}' % i)          # a config-like name, written by the seat
            (out / "run.log").write_text("line %d\n" % i)
            (out / "status.json").write_text('{"i": %d}' % i)        # a written name: never config
            self.sn.poll()
        extra = self.rows()[n0:]
        self.assertEqual(extra, [])                                  # never settled, then known as written
        self.assertIn("/app/output/pose.json", self.sn.noisy)

    def tearDown(self):
        snap.NOISY_WINDOW_S, snap.CONFIG_GAP_S, snap.MAX_SETTLE_S = 300.0, 20.0, 20.0
        super().tearDown()


class Linking(unittest.TestCase):
    rows = [{"n": 1, "k": 0, "output_sha": "s1", "program_sha": "p1", "digest": "d1", "procs": []},
            {"n": 2, "k": 50, "output_sha": "s1", "program_sha": "p1", "digest": "d1",
             "procs": [{"nspid": 77, "start": 5}]},
            {"n": 3, "k": 300, "output_sha": "s2", "program_sha": "p2", "digest": "d2",
             "procs": [{"nspid": 78, "start": 6}]}]

    def test_by_sha_and_proc(self):
        d = {"seat": "A", "n": 1, "program_sha": "s1", "proc": {"pid": 77, "start": 5}, "first_k": 40, "actor": "program"}
        self.assertEqual((link.link_deploy(d, self.rows)["snapshot"], link.link_deploy(d, self.rows)["by"]),
                         (2, "proc+sha"))
        d = {"seat": "A", "n": 2, "program_sha": "s2", "proc": {"pid": 99}, "first_k": 290}
        self.assertEqual(link.link_deploy(d, self.rows)["by"], "sha")
        d = {"seat": "A", "n": 3, "program_sha": "zz", "proc": {"pid": 78, "start": 6}, "first_k": 290}
        self.assertEqual(link.link_deploy(d, self.rows)["by"], "proc")
        d = {"seat": "A", "n": 4, "program_sha": "zz", "proc": None, "first_k": 100}
        got = link.link_deploy(d, self.rows)
        self.assertEqual((got["snapshot"], got["by"]), (2, "time"))

    def test_program_raw_gets_observed_versions(self):
        d = {"seat": "A", "n": 1, "program_sha": None, "actor": "program_raw", "first_k": 10, "last_k": 400}
        got = link.link_deploy(d, self.rows)
        self.assertEqual(got["snapshots"], [1, 2, 3])
        self.assertEqual(got["observed_program_sha"], ["s1", "s2"])


if __name__ == "__main__":
    unittest.main()
