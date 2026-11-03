#!/usr/bin/env python3
"""Unit tests of the controller snapshots (framework/ckpt): the snapshotter on a seat directory of this machine
(deploy triggers, content addressing, the weights quota, what is omitted), the act headers' program hash, the program
processes, the deploy linking. No container.

    python3 framework/ckpt/tests/test_snap.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.ckpt import link, resources, snap  # noqa: E402


def seat(tmp: Path):
    """A seat with /app on tmp/app and $HOME on tmp/home."""
    (tmp / "app" / "output").mkdir(parents=True)
    (tmp / "home" / ".claude").mkdir(parents=True)
    (tmp / "home" / ".claude" / "session.json").write_text("{}")
    (tmp / "home" / ".claude" / ".credentials.json").write_text("secret")
    home = "/home/player"                       # the gen-2 seat user's home (a seat path, never a host path)
    rules = snap.Rules(["/app", home], exclude=[home + "/.claude/.credentials.json"],
                       markers=["claude", "codex"], home=home, small_max=1 << 20)
    reader = snap.LocalReader([("/app", str(tmp / "app")), (home, str(tmp / "home"))], rules)
    return rules, reader


class SeatCase(unittest.TestCase):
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
        snap.MIN_GAP_S, snap.WEIGHTS_GAP_S = 5.0, 60.0
        self.td.cleanup()

    def rows(self):
        return link.rows_of(self.out / "A")

    def man(self, n):
        return link.manifest(self.out / "A", n)


class Snapshots(SeatCase):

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


class ConfigFiles(SeatCase):
    """A file the program reads (a jump plan) is part of the controller: editing it is a new version ("config"),
    distinct from a program change. No edit is ever dropped: a file a running program holds open for writing is its
    state (no trigger); everything else is rate-limited and coalesced, high-frequency files marked."""

    def setUp(self):
        super().setUp()
        snap.MIN_GAP_S, snap.WEIGHTS_GAP_S = 5.0, 60.0          # the real settings, on a test clock
        self.now = [1000.0]
        self.p = mock.patch.object(snap.time, "time", lambda: self.now[0])
        self.p.start()
        self.out_dir = self.tmp / "app" / "output"

    def tearDown(self):
        self.p.stop()
        super().tearDown()

    def run_for(self, seconds, edits=None, step=3.0):
        """Poll every `step` s for `seconds`; edits {t: (file, text)} written when the clock passes t."""
        end = self.now[0] + seconds
        t0 = self.now[0]
        todo = sorted((edits or {}).items())
        while self.now[0] < end:
            while todo and t0 + todo[0][0] <= self.now[0]:
                _, (name, text) = todo.pop(0)
                f = self.out_dir / name
                f.write_text(text)
                st = f.stat()
                os.utime(f, ns=(st.st_atime_ns, int(self.now[0] * 1e9)))   # a distinct mtime per edit
            self.sn.poll()
            self.now[0] += step

    def configs(self):
        return [r for r in self.rows() if "config" in r["why"]]

    def test_agent_edits_plan_4_times_in_2_minutes(self):
        (self.out_dir / "jump.py").write_text("import json; plan = json.load(open('plan.json'))\n")
        (self.out_dir / "plan.json").write_text('{"pitch": 0.3}')
        self.run_for(10)                                           # start
        self.run_for(130, {5: ("plan.json", '{"pitch": 0.4}'), 35: ("plan.json", '{"pitch": 0.5}'),
                           65: ("plan.json", '{"pitch": 0.6}'), 95: ("plan.json", '{"pitch": 0.7}')})
        cfg = self.configs()
        self.assertEqual(len(cfg), 4, [r["why"] for r in self.rows()])   # 4 edits, 4 versions
        self.assertTrue(all(r["changed"] == {"config": 1} for r in cfg))
        self.assertEqual(len({r["program_sha"] for r in self.rows()}), 1)
        self.assertEqual(len({r["controller_sha"] for r in self.rows()}), 5)

    def test_quick_edits_are_coalesced_never_dropped(self):
        (self.out_dir / "plan.json").write_text('{"pitch": 0.3}')
        self.run_for(10)
        self.run_for(90, {i * 4: ("plan.json", '{"pitch": %d}' % i) for i in range(1, 9)})   # 8 edits in 32 s
        cfg = self.configs()
        self.assertGreaterEqual(len(cfg), 2)
        last = self.man(cfg[-1]["n"])
        sha = last["files"]["/app/output/plan.json"][0]
        import hashlib  # noqa: PLC0415
        self.assertEqual(sha, hashlib.sha256(b'{"pitch": 8}').hexdigest())   # the last edit is in a version

    def test_a_file_the_program_writes_is_its_state(self):
        (self.out_dir / "pose.json").write_text("{}")
        self.run_for(10)
        with mock.patch.object(self.reader, "writers", lambda procs: {"/app/output/pose.json"}, create=True), \
                mock.patch.object(snap, "program_procs", lambda procs, markers=(): [{"pid": 1, "args": ["python3"]}]):
            self.run_for(300, {i * 3: ("pose.json", '{"x": %d}' % i) for i in range(1, 100)})
        self.assertEqual(self.configs(), [])
        self.assertIn("/app/output/pose.json", self.sn.prog_written)

    def test_a_high_frequency_writer_is_rate_limited(self):
        (self.out_dir / "pose.json").write_text("{}")
        self.run_for(10)
        self.run_for(600, {i * 3: ("pose.json", '{"x": %d}' % i) for i in range(1, 200)})   # every poll, 10 min
        n = len(self.configs())
        self.assertGreaterEqual(n, 1)
        self.assertLessEqual(n, 600 / snap.HF_GAP_S + 5)                  # a few at 20 s, then every 120 s
        self.assertIn("/app/output/pose.json", self.man(self.configs()[-1]["n"])["high_frequency"])

    def test_local_writers_from_proc(self):
        f = self.out_dir / "held.json"
        with open(f, "w") as fh:
            fh.write("{}")
            fh.flush()
            got = self.reader.writers([{"pid": os.getpid()}])
        self.assertIn("/app/output/held.json", got)


RUNNER = """import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import ctl                                   # imported once: an edit of ctl.py is never loaded
while True:
    with open(os.path.join(here, "plan.json")) as f:
        json.load(f)                         # the jump plan, read before every jump
    time.sleep(0.05)
"""


def atime_works(d: Path) -> bool:
    """This filesystem updates access times on a read after a change, and an O_NOATIME read leaves them."""
    f = d / ".atime-probe"
    f.write_text("x")
    st = f.stat()
    os.utime(f, ns=(st.st_mtime_ns - 10 ** 9, st.st_mtime_ns))
    a0 = f.stat().st_atime_ns
    if hasattr(os, "O_NOATIME"):
        os.close(os.open(f, os.O_RDONLY | os.O_NOATIME))
    kept = f.stat().st_atime_ns == a0
    f.read_text()
    moved = f.stat().st_atime_ns != a0
    f.unlink()
    return kept and moved and hasattr(os, "O_NOATIME")


class ReadEvidence(SeatCase):
    """A real program process on this machine: it imports ctl.py once and re-reads plan.json before every jump. The
    snapshots record its reads (access times, kept by the snapshotter's own O_NOATIME reads); link.finalize then
    says the plan versions were in use and the ctl.py edit was never loaded (no new program version)."""

    def setUp(self):
        super().setUp()
        self.gap = snap.CONFIG_GAP_S
        snap.CONFIG_GAP_S = 0.0
        self.out_dir = self.tmp / "app" / "output"
        if not atime_works(self.out_dir):
            self.skipTest("no access-time updates (or no O_NOATIME) on this filesystem")
        self.run_dir = self.tmp / "run"
        self.sn = snap.Snapshotter("A", self.reader, self.store, str(self.run_dir / "controllers"), self.rules,
                                   quota=5 << 20, clock=lambda: self.k[0], poll_s=0.1)
        self.child = None

    def tearDown(self):
        snap.CONFIG_GAP_S = self.gap
        if self.child is not None:
            self.child.kill()
            self.child.wait()
        super().tearDown()

    def until(self, pred, why, limit=10.0):
        end = time.time() + limit
        while time.time() < end:
            self.k[0] += 1
            self.sn.poll()
            if pred():
                return
            time.sleep(0.1)
        self.fail(why)

    def rows(self):
        return link.rows_of(self.run_dir / "controllers" / "A")

    def edit(self, name, text):
        n = len(self.rows())
        (self.out_dir / name).write_text(text)
        time.sleep(0.3)                                       # the program's next jump reads it
        self.until(lambda: len(self.rows()) > n, f"no snapshot after editing {name}")
        return self.rows()[-1]

    def test_plan_reread_each_jump_and_code_never_reloaded(self):
        (self.out_dir / "ctl.py").write_text("K = 1\n")
        (self.out_dir / "runner.py").write_text(RUNNER)
        (self.out_dir / "plan.json").write_text('{"gain": 1}')
        with mock.patch.object(self.reader, "pids", lambda: [self.child.pid] if self.child else []):
            self.sn.poll()                                    # the first look: no program yet
            self.child = subprocess.Popen([sys.executable, str(self.out_dir / "runner.py")])
            self.until(lambda: any(r["procs"] for r in self.rows()), "the program process was never snapshotted")
            first = next(r for r in self.rows() if r["procs"])
            r2 = self.edit("plan.json", '{"gain": 2}')
            r3 = self.edit("ctl.py", "K = 2\n")
            r4 = self.edit("plan.json", '{"gain": 3}')
            self.sn.end()
        self.assertEqual((r2["why"], r3["why"], r4["why"]), (["config"], ["files"], ["config"]))
        pid, start = first["procs"][0]["nspid"], first["procs"][0]["start"]
        reads = [e for r in self.rows() for e in link.manifest(self.run_dir / "controllers" / "A", r["n"])["reads"]]
        self.assertTrue({e["how"] for e in reads} >= {"atime"})
        self.assertTrue(all(e["proc"] == [pid, start] for e in reads))
        self.assertFalse(any(e["path"].endswith("ctl.py") for e in reads))
        # the world's rows: one per program hash the process's acts carried (before and after the ctl.py edit)
        proc = {"pid": pid, "start": start, "argv": [sys.executable, "runner.py"], "via": "client"}
        (self.run_dir / "world").mkdir()
        (self.run_dir / "world" / "final.json").write_text(json.dumps({"deploys": [
            {"seat": "A", "n": 1, "program_sha": first["output_sha"], "actor": "program", "proc": proc,
             "first_k": first["k"]},
            {"seat": "A", "n": 2, "program_sha": r3["output_sha"], "actor": "program", "proc": proc,
             "first_k": r3["k"]}]}))
        summ = link.finalize(self.run_dir, self.store.root)["seats"]["A"]
        deploys = json.loads((self.run_dir / "controllers" / "deploys.json").read_text())["deploys"]
        self.assertEqual([d["loaded"] for d in deploys], ["start", "not_loaded"])
        self.assertEqual(deploys[1]["not_loaded_files"], ["/app/output/ctl.py"])
        self.assertEqual((summ["program_versions_loaded"], summ["deploys_not_loaded"]), (1, 1))
        self.assertTrue(summ["read_evidence"]["atime"])
        cv = summ["processes"][0]["config_versions"]
        self.assertEqual([c["snapshot"] for c in cv if c["changed"]], [r2["n"], r4["n"]])
        self.assertEqual([c["in_use"] for c in cv if c["changed"]], ["read", "read"])
        fv = summ["fielded"]                                  # the plan it read last, the ctl.py it ran
        self.assertEqual((fv["snapshot"], sorted(fv["programs"])), (self.rows()[-1]["n"], ["/app/output/ctl.py"]))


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


class DockerListing(unittest.TestCase):
    """The docker reader's listing command (the `find` that one `docker exec ... sh -c` runs in the seat), run by this
    machine's sh: a harness that keeps two entries matching its marker (codex: /tmp/codex-home and /tmp/codex-secrets)
    must not break it. The marker patterns used to be quoted without their `*`, the shell globbed them into two words,
    find refused its expression (hidden by 2>/dev/null) and every snapshot after the harness started had no files."""

    def test_two_harness_entries_keep_the_listing(self):
        from framework.ckpt.docker_reader import DockerReader  # noqa: PLC0415
        if subprocess.run(["sh", "-c", "find / -maxdepth 0 -printf ''"], capture_output=True).returncode != 0:
            self.skipTest("this machine's find has no -printf (GNU find)")
        marker = "ckpttest%d" % os.getpid()        # a harness name of its own: the pattern is /tmp/<marker>*
        made = []
        with tempfile.TemporaryDirectory() as d:
            app, home = Path(d) / "app", Path(d) / "home"
            (app / "output").mkdir(parents=True)
            (app / "output" / "player.py").write_text("print('run')\n")
            for x in ("-home", "-secrets"):        # two matches in /tmp and two in $HOME: the shell would glob both
                p = Path("/tmp/" + marker + x)
                p.mkdir()
                (p / "state.json").write_text("{}")
                made.append(p)
                (home / ("." + marker + x)).mkdir(parents=True)
                (home / ("." + marker + x) / "auth.json").write_text("secret")
            try:
                rules = snap.Rules([str(app), str(home), "/tmp/" + marker + "-home"], markers=[marker],
                                   home=str(home))
                r = subprocess.run(["sh", "-c", DockerReader("unused", rules).find], capture_output=True, text=True)
            finally:
                for p in made:
                    for f in p.iterdir():
                        f.unlink()
                    p.rmdir()
        listed = [ln.split("\t")[1] for ln in r.stdout.splitlines() if ln.startswith("F\t")]
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(str(app / "output" / "player.py"), listed)
        self.assertFalse([p for p in listed if marker in p], listed)   # the harness's own state stays pruned

    def test_a_failed_listing_is_an_error_not_an_empty_seat(self):
        """scan() (the /proc part and the find in one script, here run by this machine's sh instead of docker exec):
        when the processes answer and find fails with nothing listed, it raises (poll() logs "scan failed" and takes
        no snapshot) instead of returning a seat without files; a working find lists as before."""
        from framework.ckpt.docker_reader import DockerReader  # noqa: PLC0415
        if subprocess.run(["sh", "-c", "find / -maxdepth 0 -printf ''"], capture_output=True).returncode != 0:
            self.skipTest("this machine's find has no -printf (GNU find)")

        def local_exec(script, args=(), stdin=None, timeout=None, user="0"):
            r = subprocess.run(["sh", "-c", script, "sh"] + list(args), capture_output=True, timeout=120)
            return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "player.py").write_text("print('run')\n")
            reader = DockerReader("unused", snap.Rules([d], markers=["codex"], home=None))
            reader._exec = local_exec
            listing, procs = reader.scan()
            self.assertIn(str(Path(d) / "player.py"), listing)
            self.assertTrue(procs)
            reader.find = f"find {d} -path /x /y -prune 2>/dev/null"      # the globbed expression of the old bug
            with self.assertRaisesRegex(RuntimeError, "file listing failed"):
                reader.scan()


class Resources(unittest.TestCase):
    """Each snapshot's cumulative resources (framework/ckpt/resources.py): wall time, model calls, tokens, GPU time;
    a quantity the records cannot give is null with the reason, never estimated."""

    def run_dir(self, tmp, *, calls=None, usage=None, gpus=0, arrived=None, snaps=(1000.0, 1010.0, 1030.0, 1100.0)):
        rd = Path(tmp)
        (rd / "controllers" / "A").mkdir(parents=True)
        (rd / "controllers" / "A" / "index.jsonl").write_text(
            "".join(json.dumps({"n": i + 1, "t": t, "digest": f"d{i}", "why": ["start" if i == 0 else "files"]}) + "\n"
                    for i, t in enumerate(snaps)))
        (rd / "world").mkdir()
        if calls is not None:
            (rd / "world" / "think_calls_A.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
        if usage is not None:
            (rd / "world" / "think_usage_A.json").write_text(json.dumps(usage))
        if gpus is not None:
            (rd / "task").mkdir()
            (rd / "task" / "taskspec.json").write_text(json.dumps({"seat_resources": {"gpus": gpus}}))
        if arrived:
            (rd / "run.json").write_text(json.dumps({"sessions": {"A": {"arrived": arrived}}}))
        return rd

    CALLS = [{"t0": 1001.0, "t1": 1005.0, "model_call": True, "completed": True, "output_tokens": 100},
             {"t0": 1006.0, "t1": 1012.0, "model_call": True, "completed": True, "output_tokens": 50},
             {"t0": 1008.0, "t1": 1008.5, "model_call": False, "status": 403},           # a blocked request: no call
             {"t0": 1025.0, "t1": 1040.0, "model_call": True, "completed": False, "output_tokens": 0}]

    def test_cumulative_rows_and_exact_input_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = self.run_dir(tmp, calls=self.CALLS, usage={"input_tokens": 9000, "cached_input_tokens": 7000},
                              gpus=1)
            rec = resources.for_seat(rd, "A")
        rows = {r["n"]: r for r in rec["snapshots"]}
        self.assertEqual(rec["basis"]["start"], "first_snapshot")
        self.assertEqual([rows[n]["wall_s"] for n in (1, 2, 3, 4)], [0.0, 10.0, 30.0, 100.0])
        self.assertEqual([rows[n]["model_calls"] for n in (1, 2, 3, 4)], [0, 2, 3, 3])
        self.assertEqual([rows[n]["model_calls_completed"] for n in (1, 2, 3, 4)], [0, 1, 2, 2])
        self.assertEqual([rows[n]["calls_in_flight"] for n in (1, 2, 3, 4)], [0, 1, 1, 0])
        self.assertEqual([rows[n]["output_tokens"] for n in (1, 2, 3, 4)], [0, 100, 150, 150])
        # input tokens: 0 before the first finished call, the cumulative count after the last one, unknown between
        self.assertEqual([rows[n]["input_tokens"] for n in (1, 2, 3, 4)], [0, None, None, 9000])
        self.assertEqual(rows[4]["cached_input_tokens"], 7000)
        self.assertIn("output tokens per call only", rec["unknown"]["input_tokens"])
        self.assertEqual([rows[n]["gpu_s"] for n in (1, 2, 3, 4)], [0.0, 10.0, 30.0, 100.0])   # one GPU allocated

    def test_per_call_input_tokens_and_run_arrival(self):
        calls = [dict(c, input_tokens=1000 * (i + 1), cached_input_tokens=10) for i, c in enumerate(self.CALLS)]
        with tempfile.TemporaryDirectory() as tmp:
            rd = self.run_dir(tmp, calls=calls, gpus=0, arrived="1970-01-01T00:16:35Z")       # t = 995
            rec = resources.for_seat(rd, "A")
        rows = {r["n"]: r for r in rec["snapshots"]}
        self.assertEqual(rec["basis"]["start"], "run.sessions.arrived")
        self.assertEqual(rows[1]["wall_s"], 5.0)
        self.assertEqual([rows[n]["input_tokens"] for n in (1, 2, 3, 4)], [0, 1000, 3000, 7000])
        self.assertEqual(rows[4]["cached_input_tokens"], 30)
        self.assertEqual(rows[4]["gpu_s"], 0.0)                                         # a seat without GPUs
        self.assertEqual(set(rec["unknown"]), set(resources.GPU_FIELDS))   # no GPU usage record (test_gpu.py)

    def test_unknowns_are_null_with_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = self.run_dir(tmp, calls=None, gpus=None)
            rec = resources.for_seat(rd, "A")
        last = rec["snapshots"][-1]
        for k in ("model_calls", "input_tokens", "output_tokens", "gpu_s"):
            self.assertIsNone(last[k], k)
            self.assertTrue(rec["unknown"][k], k)
        self.assertEqual(last["wall_s"], 100.0)

    def test_finalize_writes_resources_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = self.run_dir(tmp, calls=self.CALLS, usage={"input_tokens": 9000, "cached_input_tokens": 7000})
            (rd / "world" / "final.json").write_text("{}")
            summ = link.finalize(rd, Path(tmp) / "store")["seats"]["A"]
            on_disk = json.loads((rd / "controllers" / "A" / "resources.json").read_text())
            self.assertEqual(resources.at(rd, "A", 2)["output_tokens"], 100)
        self.assertEqual(on_disk["schema"], resources.SCHEMA)
        self.assertEqual(len(on_disk["snapshots"]), 4)
        self.assertEqual(summ["resources"]["last"]["input_tokens"], 9000)
        self.assertEqual(summ["resources"]["file"], "A/resources.json")


class DockerReaderFind(unittest.TestCase):
    """The seat listing's harness-state patterns reach find unexpanded. Claude Code makes both
    $HOME/.claude and $HOME/.claude.json; an unquoted -path $HOME/.claude* expanded to both and find stopped with
    "paths must precede expression", so every Claude Code seat's snapshot listed 0 files."""

    def test_marker_globs_are_quoted(self):
        from framework.ckpt import docker_reader
        with tempfile.TemporaryDirectory() as d:
            t = Path(d)
            (t / "app" / "output").mkdir(parents=True)
            (t / "app" / "output" / "play.py").write_text("print(1)\n")
            home = t / "home"
            (home / ".claude").mkdir(parents=True)
            (home / ".claude" / "s.json").write_text("{}")
            (home / ".claude.json").write_text("{}")
            (t / "tmp").mkdir()
            rules = snap.Rules([str(t / "app"), str(home), str(t / "tmp")], home=str(home), markers=["claude"])
            r = docker_reader.DockerReader("unused", rules)
            out = subprocess.run(["sh", "-c", r.find.replace(" 2>/dev/null", "")], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(str(t / "app" / "output" / "play.py"), out.stdout)
            self.assertNotIn(".claude", out.stdout)


if __name__ == "__main__":
    unittest.main()
