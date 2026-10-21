#!/usr/bin/env python3
"""Unit tests of the persistent state (the persistent-mode spec of the IMPL-COMPOSE-MODEL handoff, section 8): what the
Entries declare (each harness's state dirs carried, credentials excluded, its program and package caches skipped),
the resume policy in the Entry (an adapter default a players.toml row may override), the snapshot's accounting of
what it leaves out, what the Host is told is carried, and the kwargs both backends give the adapters. No docker.

    python3 framework/backends/tests/test_persistent_state.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
SEAT_HOME = "/home/player"                 # a gen-2 seat user's home

from framework.backends import base, harbor  # noqa: E402
from framework.run import carry, entries, runner, tasks  # noqa: E402
from framework.run.tests import shapes  # noqa: E402


def view(name):
    d = tasks.locate(name)
    if (d / "manifest.lock.json").is_file() and not (d / "task.toml").is_file():
        tasks.ensure_package(d)
    return tasks.view(name)


def tar_of(files: dict, root: str) -> bytes:
    """A `docker cp <root> -` stream: members named after root's basename."""
    name = Path(root).name
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        dirs = set()
        for rel in sorted(files):
            parts = Path(rel).parts
            for i in range(len(parts)):
                d = "/".join(parts[:i])
                if d not in dirs:
                    dirs.add(d)
                    ti = tarfile.TarInfo(f"{name}/{d}".rstrip("/"))
                    ti.type = tarfile.DIRTYPE
                    t.addfile(ti)
            data = files[rel].encode()
            ti = tarfile.TarInfo(f"{name}/{rel}")
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


class Declarations(unittest.TestCase):
    def test_each_harness_carries_its_state_dirs(self):
        want = {"opus": "/logs/agent/sessions", "luna": "/logs/agent/sessions", "luna-minish": "/logs/agent/minish-state"}
        for pid, state in want.items():
            ev = entries.resolve(pid)
            inc = ev.persistence["snapshot_include"]
            self.assertIn(state, inc, pid)
            self.assertIn("/app/output", inc)
            self.assertIn("$HOME", inc)
        self.assertIn("/tmp/codex-home/sessions", entries.resolve("luna").persistence["snapshot_include"])

    def test_credentials_inside_the_state_dirs_are_excluded(self):
        ex = entries.resolve("opus").persistence["snapshot_exclude"]
        for p in ("/logs/agent/sessions/.credentials.json", "/logs/agent/sessions/.claude.json",
                  "$HOME/.claude/.credentials.json"):
            self.assertIn(p, ex)
        self.assertIn("$HOME/.codex/auth.json", entries.resolve("astra").persistence["snapshot_exclude"])

    def test_reinstallable_programs_and_caches_are_skipped(self):
        """The harness installs measured on a seat (10-21): Claude Code 232 MB in ~/.local/share/claude, Codex
        660 MB in ~/.nvm and 172 MB in ~/.npm."""
        sk = entries.resolve("opus").persistence["snapshot_skip"]
        for p in ("$HOME/.local/share/claude", "$HOME/.local/bin/claude", "$HOME/.npm"):
            self.assertIn(p, sk)
        sk = entries.resolve("luna").persistence["snapshot_skip"]
        for p in ("$HOME/.nvm", "$HOME/.npm"):
            self.assertIn(p, sk)
        self.assertEqual(entries.resolve("oracle").persistence["snapshot_skip"], [])

    def test_the_resume_policy_is_the_entrys(self):
        self.assertEqual(entries.resume_policy(entries.resolve("opus")), "last")
        self.assertEqual(entries.resume_policy(entries.resolve("luna")), "last")
        self.assertEqual(entries.resume_policy(entries.resolve("luna-minish")), "none")
        row = dict(next(p for p in entries.roster() if p["id"] == "opus"), persistent_start="new_session_with_memory")
        ev = entries.from_record(entries.record_of(row), row)
        self.assertEqual(entries.resume_policy(ev), "none")
        self.assertNotEqual(ev.digest, entries.resolve("opus").digest)        # frozen with the Entry
        self.assertEqual(ev.launch["persistent_start"], "new_session_with_memory")


class Snapshot(unittest.TestCase):
    def files(self, nvm_extra=""):
        home = {"notes/memory.md": "opponent serves short", ".nvm/versions/node/v22/bin/node": "x" * 5000 + nvm_extra,
                ".npm/_cacache/blob": "y" * 3000, ".bashrc": "export PATH"}
        state = {"projects/-app/s1.jsonl": '{"type":"user"}', ".credentials.json": '{"token": "FAKE"}',
                 "projects/-app/memory/MEMORY.md": "serve deep"}
        return [(SEAT_HOME, tar_of(home, SEAT_HOME)), ("/logs/agent/sessions", tar_of(state, "/logs/agent/sessions"))]

    def test_skip_and_exclude_are_left_out_and_reported_apart(self):
        ex = ["/logs/agent/sessions/.credentials.json"]
        sk = [f"{SEAT_HOME}/.nvm", f"{SEAT_HOME}/.npm"]
        with tempfile.TemporaryDirectory() as d:
            man = carry.build(self.files(), ex, Path(d) / "a.tar", skip=sk)
            paths = [e[0] for e in man["entries"]]
            self.assertIn(f"{SEAT_HOME}/notes/memory.md", paths)
            self.assertIn("/logs/agent/sessions/projects/-app/s1.jsonl", paths)
            self.assertIn("/logs/agent/sessions/projects/-app/memory/MEMORY.md", paths)
            self.assertFalse([p for p in paths if "/.nvm" in p or "/.npm" in p or "credentials" in p], paths)
            self.assertEqual(man["excluded"], ["/logs/agent/sessions/.credentials.json"])
            self.assertEqual(man["reinstallable"]["files"], 2)
            self.assertEqual(man["reinstallable"]["bytes"], 8000)
            self.assertEqual(sorted(man["reinstallable"]["patterns"]), sorted(sk))
            # what is skipped never moves the snapshot's identity (a new node build is the same state)
            man2 = carry.build(self.files(nvm_extra="z"), ex, Path(d) / "b.tar", skip=sk)
            self.assertEqual(man["digest"], man2["digest"])
            self.assertEqual(carry.state_digest(self.files(), ex, sk)[0], man["digest"])

    def test_snapshot_seat_records_what_it_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            plan = types.SimpleNamespace(snapshot_cap=1 << 30, snapshot_store=carry.SnapshotStore(d / "store"),
                                         run_id="ADHOC-x/run-1")
            ev = base.EventLog(d / "events.jsonl")
            with mock.patch.object(base, "container_streams", lambda cid, inc: self.files()):
                rec = base.snapshot_seat(plan, ev, "A", "cid", [SEAT_HOME, "/logs/agent/sessions"],
                                         ["/logs/agent/sessions/.credentials.json"], SEAT_HOME, d,
                                         skip=[f"{SEAT_HOME}/.nvm", f"{SEAT_HOME}/.npm"])
            self.assertEqual(rec["reinstallable"]["bytes"], 8000)
            self.assertEqual(rec["skip"], [f"{SEAT_HOME}/.nvm", f"{SEAT_HOME}/.npm"])
            out = json.loads((d / "carry" / "A.out.json").read_text())
            self.assertEqual(out["reinstallable"]["files"], 2)
            self.assertEqual(ev.of("carry_out")[0]["reinstallable_bytes"], 8000)


class CarryIn(unittest.TestCase):
    """A declared root the seat did not have at the snapshot (Codex's /tmp/codex-home/sessions after a session that
    ended on its own) is neither made nor read back at the carry-in (host-3, 10-21: the second match of a Codex line
    was refused because the empty dir made at the carry-in changed the read-back digest)."""

    def test_roots_present(self):
        with tempfile.TemporaryDirectory() as d:
            man = carry.build(Snapshot().files(), [], Path(d) / "s.tar")
            self.assertTrue(man["digest"])
            self.assertEqual(carry.roots_present(Path(d) / "s.tar", [f"{SEAT_HOME}/", "/logs/agent/sessions",
                                                                     "/tmp/codex-home/sessions", "/app/output"]),
                             [SEAT_HOME, "/logs/agent/sessions"])

    def test_compose_loads_and_reads_back_only_those_roots(self):
        from framework.backends import compose  # noqa: PLC0415
        streams = Snapshot().files()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            man = carry.build(streams, ["/logs/agent/sessions/.credentials.json"], d / "s.tar")
            include = ["/app/output", "$HOME", "/logs/agent/sessions", "/tmp/codex-home/sessions"]
            plan = types.SimpleNamespace(run_dir=d, snapshot_paths={"A": {
                "include": include, "exclude": ["/logs/agent/sessions/.credentials.json"], "skip": []}})
            cmds, asked = [], []
            h = types.SimpleNamespace(plan=plan, seat_svc={"A": "player"}, homes={"A": SEAT_HOME},
                                      owners={"A": "1000:1000"}, events=base.EventLog(d / "ev.jsonl"),
                                      p=types.SimpleNamespace(exec=lambda svc, cmd, **kw: cmds.append(cmd),
                                                              cid=lambda svc: "cid"))
            have = dict(streams)

            def container_streams(cid, roots):
                asked.append(list(roots))
                return [(r, have[r]) for r in roots if r in have]
            with mock.patch.object(base, "container_streams", container_streams), \
                    mock.patch.object(compose.subprocess, "run", lambda *a, **kw: types.SimpleNamespace(returncode=0)):
                compose.ComposeBackend(log=lambda *a: None)._load_carry(h, "A", {"tar": str(d / "s.tar"),
                                                                                "digest": man["digest"]})
            self.assertFalse([c for c in cmds if "codex-home" in c or "/app/output" in c], cmds)
            self.assertEqual(asked, [[SEAT_HOME, "/logs/agent/sessions"]])
            rec = json.loads((d / "carry" / "A.in.json").read_text())
            self.assertEqual(rec["roots"], [SEAT_HOME, "/logs/agent/sessions"])
            self.assertEqual(rec["loaded"], rec["expected"])


class HostView(unittest.TestCase):
    def test_carried_names_the_harness_state(self):
        fx = {"continuity": "persistent", "carry_in": {"A": {"position": 2, "of": 3, "snapshot": "sha256:" + "0" * 64}}}
        paths = {"A": {"include": ["/app/output", "$HOME", "/logs/agent/sessions"]}}
        c = runner.continuity_for_host(fx, paths, 20 << 30)
        self.assertEqual(c["seats"]["A"], {"position": 2, "of": 3, "carried": ["workspace", "home", "harness_state"],
                                           "paths": {"include": ["/app/output", "$HOME", "/logs/agent/sessions"],
                                                     "exclude": [], "skip": []}})   # what game status counts (10-21)
        self.assertEqual(c["disk"], {"cap_bytes": 20 << 30, "warn_at": 0.8})
        c = runner.continuity_for_host(fx, {"A": {"include": ["/app/output", "$HOME"]}}, 20 << 30)
        self.assertEqual(c["seats"]["A"]["carried"], ["workspace", "home"])


class Backends(unittest.TestCase):
    def plan(self, d: Path, persistent: bool):
        tv = view(shapes.duel())
        ents = {"A": entries.resolve("opus"), "B": entries.resolve("luna")}
        paths = {s: {"include": list(ev.persistence["snapshot_include"]),
                     "exclude": list(ev.persistence["snapshot_exclude"]),
                     "skip": list(ev.persistence["snapshot_skip"])} for s, ev in ents.items()}
        return base.Plan(run_id="ADHOC-x/run-1", run_dir=d, task=tv, fixture={}, entries=ents, carry_out=persistent,
                         snapshot_paths=paths if persistent else {})

    def test_harbor_gives_the_adapters_the_policy_and_the_skip_list(self):
        with tempfile.TemporaryDirectory() as d:
            be = harbor.HarborBackend(log=lambda *a: None)
            h = be.provision(self.plan(Path(d), True))
            args = h.cmd
            kw = [args[i + 1] for i, a in enumerate(args) if a == "--seat-kwarg"]
            self.assertIn("A:resume=last", kw)
            self.assertIn("B:resume=last", kw)
            skip_a = next(k for k in kw if k.startswith("A:carry_skip="))
            self.assertIn("$HOME/.local/share/claude", skip_a)
            self.assertTrue(any(k.startswith("B:carry_include=") and "/tmp/codex-home/sessions" in k for k in kw))
            h2 = be.provision(self.plan(Path(d) / "fresh", False))
            self.assertFalse([a for a in h2.cmd if "resume=" in a or "carry_" in a])     # a fresh match: none

    def test_compose_gives_the_adapters_the_policy_in_a_persistent_match_only(self):
        from framework.backends import compose, model_seats as ms  # noqa: PLC0415
        for persistent, want in ((True, "last"), (False, None)):
            with tempfile.TemporaryDirectory() as d:
                plan = self.plan(Path(d), persistent)
                specs = []
                h = compose.ComposeHandle.__new__(compose.ComposeHandle)
                h.plan, h.events = plan, base.EventLog(Path(d) / "ev.jsonl")
                h.adapters = dict(plan.entries)
                h.seat_svc, h.drivers = dict(plan.task.services), {}
                h.p = types.SimpleNamespace(exec=lambda *a, **kw: None, cid=lambda svc: "cid-" + svc,
                                            project="eo-x-r1")
                with mock.patch.object(ms, "adapter_python", lambda: "python3"), \
                        mock.patch.object(ms, "spawn", lambda py, spec, d: specs.append(spec) or object()), \
                        mock.patch.object(ms, "await_setup", lambda *a, **kw: {}):
                    compose.ComposeBackend(log=lambda *a: None)._install(h)
                self.assertEqual({s["seat"]: s["kwargs"].get("resume") for s in specs}, {"A": want, "B": want})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        os.environ.setdefault("RCB_POOL_LEDGER", str(Path(d) / "ledger.json"))
        unittest.main(verbosity=1)
