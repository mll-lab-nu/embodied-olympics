#!/usr/bin/env python3
"""Unit tests of framework/run (no docker, no model): canonical digests, IDs, the Task view, Fixtures, Entries, the
evidence manifest, snapshots, the Run record, and the Runner on an in-process fake backend (reruns of the same fixture
with the same seed, refusals not counted, aborted provisioning, persistent carry-out / carry-in and the advance rule).

    python3 framework/run/tests/test_run.py        (python >= 3.10; standard library only)
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import monitor  # noqa: E402
from framework.run import (canon, carry, entries, evidence, fixture as fx, ids, judging, record, runner,  # noqa: E402
                           tasks)

from framework.run.tests import shapes  # noqa: E402

TT = shapes.duel()          # a two-seat duel of this tree (the framework names no sport)
TEAM = shapes.team()        # a team match: two or more seats a side
SOLO = shapes.solo()    # one seat against a scripted side


def legacy_from_final(run_dir: Path, task) -> dict:
    """A stand-in for the task's grader (tests/grade.py) driven by the fake world's final.json."""
    f = canon.read_json(Path(run_dir) / "world" / "final.json") or {}
    if not f.get("finalized"):
        old = {"status": "void", "failure": {"class": "infrastructure", "reason": "not_finalized", "evidence": []}}
    elif f.get("reason") == "no_show":
        old = {"status": "decided", "failure": {"class": "agent", "reason": "no_show", "evidence": ["seat B"]}}
    else:
        old = {"status": "decided", "failure": {"class": "none", "reason": None, "evidence": []}}
    return {"how": "test", "reward": {"valid_trial": 1 if old["status"] == "decided" else 0}, "verdict": old}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-run-test-"))
        self.patch = mock.patch.object(judging.LegacyJudge, "run_grader", lambda self_, d, t: legacy_from_final(d, t))
        self.patch.start()
        # the Runner resolves the task by its key; here it gets the test's view, which allows both continuities (a
        # generated Task fixes one: these tests are about the Runner, not about the task generation of the day)
        self.views = {}
        real = tasks.resolve

        def resolve(ref):
            key = str(ref).split("@", 1)[0]
            return self.views.get(key) or real(ref)
        self.patch_resolve = mock.patch.object(tasks, "resolve", resolve)
        self.patch_resolve.start()
        os.environ["RCB_POOL_LEDGER"] = str(self.tmp / "ledger.json")
        os.environ["EO_MAX_LOAD"] = "1000000"          # the Runner tests must not depend on this host's load
        os.environ["EO_OFFICIAL_HOSTS"] = ""

    def tearDown(self):
        self.patch.stop()
        self.patch_resolve.stop()

    def view(self, task=TT):
        tv = tasks.view(task)
        tv.continuity = ("fresh", "persistent")
        self.views[tv.key] = tv
        return tv

    def fixture(self, task=TT, seed=None, **kw):
        tv = self.view(task)
        seats = {s: entries.resolve("oracle") for s in tv.seats}
        return tv, fx.make(tv, seats, seed=seed, **kw)


class Canon(unittest.TestCase):
    def test_jcs(self):
        self.assertEqual(canon.jcs({"b": 1, "a": [1.0, 0.5, "é"], "c": None}), '{"a":[1,0.5,"é"],"b":1,"c":null}'.encode())
        self.assertEqual(canon.jcs(1e-7), b"1e-7")
        self.assertEqual(canon.jcs(1e21), b"1e+21")
        self.assertTrue(canon.digest({"a": 1}).startswith("sha256:") and len(canon.digest({})) == 71)

    def test_ids(self):
        fid = ids.adhoc_fixture_id()
        self.assertTrue(fid.startswith("ADHOC-") and ids.FIXTURE_ID.match(fid))
        self.assertEqual(ids.parse_run_id(ids.run_id(fid, 3)), (fid, 3))
        codes = ids.draw_codes(["A", "B", "C"])
        self.assertEqual(len(set(codes.values())), 3)
        self.assertTrue(all(ids.OPPONENT_CODE.match(c) for c in codes.values()))


class TaskAndFixture(Base):
    def test_task_view(self):
        tv = tasks.view(TT)
        self.assertEqual(tv.seats, ["A", "B"])
        self.assertIn(1, tv.dev_seeds)
        self.assertEqual(tv.status, "candidate")             # neither a stub lock nor an unregistered release is frozen
        if (tv.path / "manifest.lock.json").is_file():       # a gen-2 Task: its own lock
            self.assertFalse(tv.lock.get("stub"))
        else:                                                # a gen-1 task: the stub lock of this module
            self.assertTrue(tv.lock.get("stub"))
        self.assertEqual(tasks.view(TT).release, tv.release)  # stable
        team = tasks.view(TEAM)
        self.assertEqual(team.sides, {s: s[0] for s in team.seats})
        self.assertEqual(team.side_ids, ["A", "B"])

    def test_lock_images_for_a_seat_image_built_from_its_locked_context(self):
        tv = self.view()
        tv.lock = {"artifacts": {"official_runtime": {"ref": "ghcr.io/x/world", "digest": "sha256:" + "a" * 64},
                                 "seat_runtime": {"ref": "build:environment/seat", "digest": "sha256:" + "c" * 64}}}
        started = {"official_runtime": "sha256:" + "a" * 64, "seat_runtime": "sha256:" + "b" * 64}
        tv.verified = None                                       # not verified at the start: the built image stays
        self.assertEqual(tasks.lock_images(tv, started), (started, {}))
        tv.verified = {"ok": True, "components": {"seat_runtime": "sha256:" + "c" * 64}}
        images, built = tasks.lock_images(tv, started)
        self.assertEqual(images["seat_runtime"], "sha256:" + "c" * 64)     # what the Judge compares with the lock
        self.assertEqual(images["official_runtime"], "sha256:" + "a" * 64)
        self.assertEqual(built, {"seat_runtime": "sha256:" + "b" * 64})

    def test_adhoc_fixture_dev_seed_only(self):
        tv, f = self.fixture()
        self.assertEqual(f["kind"], "adhoc")
        self.assertEqual(f["seed"], {"kind": "dev", "value": tv.dev_seeds[0]})
        self.assertEqual(fx.validate(f, tv), [])
        with self.assertRaises(fx.FixtureError):            # not a public dev seed
            self.fixture(seed=987654321)
        with self.assertRaises(fx.FixtureError):            # never the hidden pool
            self.fixture(seed={"kind": "hidden", "ref": "hidden-pool/duel/3"})
        bad = dict(f, seed={"kind": "hidden", "ref": "hidden-pool/duel/3"})
        self.assertTrue(any("dev seed" in p for p in fx.validate(bad, tv)))

    def test_fixture_is_immutable(self):
        tv, f = self.fixture()
        f2 = dict(f, first="B")
        self.assertIn("fixture_digest does not match the record (the fixture was changed)", fx.validate(f2, tv))
        self.assertEqual(fx.validate(fx.seal(f2), tv), [])

    def test_seats_must_fill_the_slots(self):
        tv = tasks.view(TT)
        with self.assertRaises(fx.FixtureError):
            fx.make(tv, {"A": entries.resolve("oracle")})

    def test_codes_one_per_entrant(self):
        tv = tasks.view(TEAM)
        f = fx.make(tv, {s: entries.resolve("oracle" if tv.sides[s] == "A" else "nop") for s in tv.seats})
        self.assertEqual(f["codes"]["A1"], f["codes"]["A2"])
        self.assertNotEqual(f["codes"]["A1"], f["codes"]["B1"])

    def test_team_seating_decided_1021(self):
        """Decided 10-21 (fwspec decision 13): one Entry may fill a side (one code); in an official fixture opposing
        sides are never the same Entry and a side never mixes Entries; ad hoc may (self-play, unofficial)."""
        tv = tasks.view(TEAM)
        o, n = entries.resolve("oracle"), entries.resolve("nop")
        hidden = {"kind": "hidden", "ref": f"hidden-pool/{tv.seed_cell or 'team'}/1"}
        f = fx.make(tv, {s: o if tv.sides[s] == "A" else n for s in tv.seats}, kind="official", seed=hidden,
                    competition="C-x", fixture_id="TST-R1-F001")
        self.assertEqual(fx.validate(f, tv), [])
        self.assertEqual(f["codes"]["A1"], f["codes"]["A2"])                     # one entrant, one pseudonym
        for seats, why in (({s: o for s in tv.seats}, "never the same Entry"),
                           ({s: o if s == "A1" else n for s in tv.seats}, "mixes Entries")):
            with self.assertRaises(fx.FixtureError) as cm:
                fx.make(tv, seats, kind="official", seed=hidden, competition="C-x", fixture_id="TST-R1-F002")
            self.assertIn(why, str(cm.exception))
        selfplay = fx.make(tv, {s: o for s in tv.seats})                          # ad hoc: self-play is allowed
        self.assertEqual(fx.validate(selfplay, tv), [])

    def test_persistent_only_one_seat_per_side(self):
        tv = tasks.view(TEAM)
        seats = {s: entries.resolve("oracle") for s in tv.seats}
        ci = {s: {"line": f"l-{s}", "position": 1, "of": 2, "snapshot": "empty", "from_run": None} for s in seats}
        tv.continuity = ("fresh", "persistent")
        with self.assertRaises(fx.FixtureError) as cm:
            fx.make(tv, seats, continuity="persistent", carry_in=ci)
        self.assertIn("one seat per side", str(cm.exception))

    def test_persistent_carry_shape(self):
        tv = self.view(TT)
        seats = {s: entries.resolve("oracle") for s in tv.seats}
        ok = {s: {"line": f"l-{s}", "position": 1, "of": 2, "snapshot": "empty", "from_run": None} for s in seats}
        f = fx.make(tv, seats, continuity="persistent", carry_in=ok)
        self.assertEqual(fx.validate(f, tv), [])
        with self.assertRaises(fx.FixtureError):
            fx.make(tv, seats, continuity="persistent", carry_in={s: "none" for s in seats})


class Entries(unittest.TestCase):
    def test_roster_and_digests(self):
        self.assertIn("oracle", entries.legal_ids())
        ev = entries.resolve("oracle")
        self.assertEqual(ev.entry_id, "oracle@v1")
        self.assertEqual(entries.resolve(ev.ref).digest, ev.digest)
        with self.assertRaises(ValueError):
            entries.resolve({"entry": "oracle@v1", "entry_digest": "sha256:" + "0" * 64})
        with self.assertRaises(ValueError):
            entries.resolve("oracle@v9")
        with self.assertRaises(KeyError):
            entries.resolve("nobody")

    def test_adapter_declarations(self):
        for pid in entries.legal_ids():
            ev = entries.resolve(pid)
            self.assertIn(ev.launch["persistent_start"], ("resume_session", "new_session_with_memory"))
            self.assertIn("/app/output", ev.persistence["snapshot_include"])
            no_creds = entries.pl().adapters().get(ev.record["harness"]["name"], {}).get("credentials") == "none"
            if not ev.builtin and not no_creds:                              # (an adapter with credentials = "none")
                self.assertTrue(ev.persistence["snapshot_exclude"], pid)     # credential paths declared
            inc = [x.rstrip("/") for x in ev.persistence["snapshot_include"]]
            for x in ev.persistence["snapshot_exclude"] + ev.persistence.get("snapshot_skip", []):
                self.assertTrue(any(x == i or x.startswith(i + "/") for i in inc), (pid, x))   # inside a carried dir
            self.assertIn(ev.launch["persistent_start"], entries.RESUME)

    def test_seat_env(self):
        env = entries.seat_env(entries.resolve("oracle"), "B")
        self.assertEqual(env["PLAYER_MODE_B"], "oracle")
        self.assertEqual(env["THINK_MODEL_B"], "")

    def test_entry_file(self):
        ev = entries.resolve("oracle")
        with tempfile.TemporaryDirectory() as tmp:
            rec = dict(ev.record)
            rec["persistence"] = {"snapshot_include": ["/app/output", "$HOME"],
                                  "snapshot_exclude": ["$HOME/.secret"]}
            rec.pop("entry_digest")
            p = Path(tmp) / "e.json"
            p.write_text(json.dumps(rec))
            ev2 = entries.resolve(str(p))
            self.assertEqual(ev2.persistence["snapshot_exclude"], ["$HOME/.secret"])
            self.assertNotEqual(ev2.digest, ev.digest)


class EvidenceAndCarry(unittest.TestCase):
    def test_seal_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "world").mkdir()
            (d / "world" / "final.json").write_text("{}")
            (d / "world" / "think_calls_A.jsonl").write_text("")
            ev = evidence.seal(d, "ADHOC-x/run-1", "ADHOC-x", "sha256:" + "a" * 64, seats=["A", "B"])
            names = {i["name"] for i in ev["items"]}
            self.assertIn("world_report", names)
            self.assertIn("gateway.A", names)
            self.assertIn("gateway.B", {m["name"] for m in ev["missing"]})
            self.assertTrue(all(i["digest"].startswith("sha256:") for i in ev["items"]))
            self.assertEqual(evidence.verify(d), [])
            (d / "world" / "final.json").write_text('{"tampered": 1}')
            self.assertTrue(evidence.verify(d))

    def test_snapshot_excludes_credentials_and_is_stable(self):
        def stream(top, files):
            b = io.BytesIO()
            with tarfile.open(fileobj=b, mode="w") as tf:
                for name, data in files:
                    ti = tarfile.TarInfo(f"{top}/{name}")
                    ti.size, ti.mode, ti.mtime = len(data), 0o600, 1
                    tf.addfile(ti, io.BytesIO(data))
            return b.getvalue()
        streams = [("/app/output", stream("output", [("HANDOFF.md", b"plan")])),
                   ("/root", stream("root", [(".agentcfg/credentials.json", b"SECRET"), ("mem.md", b"m")]))]
        with tempfile.TemporaryDirectory() as tmp:
            m = carry.build(streams, ["/root/.agentcfg/credentials.json"], Path(tmp) / "a.tar")
            self.assertEqual(m["excluded"], ["/root/.agentcfg/credentials.json"])
            with tarfile.open(Path(tmp) / "a.tar") as tf:
                self.assertNotIn("root/.agentcfg/credentials.json", tf.getnames())
            m2 = carry.build(streams, ["/root/.agentcfg/credentials.json"], Path(tmp) / "b.tar")
            self.assertEqual(m["digest"], m2["digest"])
            over = carry.build(streams, [], Path(tmp) / "c.tar", cap=3)
            self.assertTrue(over["over_cap"])                      # decided 10-21: over the soft cap the snapshot
            self.assertEqual(over["digest"], carry.build(streams, [], Path(tmp) / "d.tar")["digest"])   # is taken whole
            self.assertTrue((Path(tmp) / "c.tar").is_file())


class RunnerOnFake(Base):
    def runner(self, backend):
        return runner.Runner(backend, runs_dir=self.tmp / "runs", refused_wait_s=0, log=lambda *a: None)

    def test_valid_run(self):
        tv, f = self.fixture()
        be = FakeBackend()
        runs = self.runner(be).run(f)
        self.assertEqual(len(runs), 1)
        r = runs[0]
        self.assertEqual(r["state"], "judged")
        self.assertTrue(r["outcome"]["valid"])
        self.assertEqual(r["run_id"], f"{f['fixture_id']}/run-1")
        self.assertEqual(record.validate(r), [])
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        self.assertEqual(evidence.verify(d), [])
        v = canon.read_json(d / "verdict.json")
        self.assertEqual(v["schema"], "eo-verdict/1")
        self.assertFalse(v["official"]["eligible"])            # ad-hoc, dev seed, candidate release, uncertified
        self.assertIn("adhoc_fixture", v["official"]["blockers"])
        self.assertEqual(v["winner"], "A")
        self.assertEqual([c[0] for c in be.calls], ["check", "provision", "start", "collect", "release"])
        self.assertEqual(r["sessions"]["A"]["harness_exits"][0]["code"], 0)   # an event, the match went on
        names = {i["name"]: i for i in canon.read_json(d / "evidence.json")["items"]}
        self.assertIn("task.taskspec", names)                    # the Task release files the match ran under
        self.assertIn("task.release", names)
        self.assertIn("fixture", names)                          # a Run directory is self-contained
        self.assertEqual(fx.digest_of(canon.read_json(d / "fixture.json")), f["fixture_digest"])
        rel = canon.read_json(d / "task" / "release.json")
        self.assertEqual(rel["release"], f["task"]["release"])

    def test_platform_fault_reruns_the_same_fixture_with_the_same_seed(self):
        tv, f = self.fixture(seed=tv_seed(TT, 2))
        be = FakeBackend(script={1: "platform_fault"})
        runs = self.runner(be).run(f)
        self.assertEqual([r["run_id"].split("/")[1] for r in runs], ["run-1", "run-2"])
        self.assertFalse(runs[0]["outcome"]["valid"])
        self.assertEqual(runs[0]["outcome"]["rerun"], "scheduled")
        self.assertEqual(runs[1]["rerun_of"], runs[0]["run_id"])
        self.assertTrue(runs[1]["rerun_reason"].startswith("platform"))
        self.assertTrue(runs[1]["outcome"]["valid"])
        self.assertEqual(be.seen_env[0]["DUEL_SEED"], be.seen_env[1]["DUEL_SEED"])
        self.assertEqual(be.seen_env[0]["DUEL_SEED"], str(f["seed"]["value"]))
        self.assertEqual(runs[0]["fixture"], runs[1]["fixture"])

    def test_reruns_are_bounded(self):
        tv, f = self.fixture(rerun={"max_runs": 2, "on_faults": ["platform"]})
        runs = self.runner(FakeBackend(script={1: "platform_fault", 2: "platform_fault"})).run(f)
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[-1]["outcome"]["rerun"], "exhausted")

    def test_agent_fault_is_a_result(self):
        tv, f = self.fixture()
        runs = self.runner(FakeBackend(script={1: "agent_fault"})).run(f)
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0]["outcome"]["valid"])            # decided against the no-show side

    def test_refusal_is_not_an_attempt(self):
        tv, f = self.fixture(rerun={"max_runs": 1, "on_faults": ["platform"]})
        be = FakeBackend(script={1: "refuse"})
        runs = self.runner(be).run(f)
        self.assertEqual([r["state"] for r in runs], ["refused", "judged"])
        self.assertTrue(runs[1]["outcome"]["valid"])
        self.assertNotIn(("provision", runs[0]["run_id"]), be.calls)

    def test_operator_stop_cleans_up_and_seals_a_void_run(self):
        tv, f = self.fixture()
        be = FakeBackend()
        orig = be.wait

        def stopped(h, deadline):
            raise KeyboardInterrupt("signal 15")              # SIGTERM through runner.stop_on_signals
        be.wait = stopped
        with self.assertRaises(runner.RunnerInterrupted):
            self.runner(be).run(f)
        be.wait = orig
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        self.assertEqual([c[0] for c in be.calls][-2:], ["collect", "release"])    # nothing is left behind
        self.assertEqual(canon.read_json(d / "platform" / "abort.json")["reason"], "operator_interrupt")
        self.assertEqual(canon.read_json(d / "run.json")["state"], "judged")
        self.assertFalse(canon.read_json(d / "verdict.json")["valid"])
        self.assertFalse((d.parent / "run-2").exists())                            # no rerun after a stop

    def test_provision_failure_is_aborted_cleaned_and_rerun(self):
        tv, f = self.fixture()
        be = FakeBackend(script={1: "provision_error"})
        runs = self.runner(be).run(f)
        self.assertEqual(len(runs), 2)
        self.assertIn(("release", runs[0]["run_id"]), be.calls)        # cleaned up after the failure
        v = canon.read_json(self.tmp / "runs" / f["fixture_id"] / "run-1" / "verdict.json")
        self.assertEqual(v["faults"][0]["class"], "platform")
        self.assertTrue(runs[1]["outcome"]["valid"])

    def test_tampered_fixture_is_refused(self):
        tv, f = self.fixture()
        f["first"] = "B"
        with self.assertRaises(runner.RunnerError):
            self.runner(FakeBackend()).run(f)

    def test_adhoc_never_resolves_hidden_seeds(self):
        tv, f = self.fixture()
        real = runner.subprocess.run

        def guard(cmd, *a, **k):
            assert "seeds.py" not in " ".join(map(str, cmd)), "the hidden pool was touched"
            return real(cmd, *a, **k)
        with mock.patch.object(runner.subprocess, "run", guard):
            self.runner(FakeBackend()).run(f)

    def test_persistent_carry_round_trip(self):
        tv = self.view(TT)
        creds = {"A": {"root/.agentcfg/credentials.json": "SECRET", "app/output/HANDOFF.md": "next: aim left",
                       "root/notes/memory.md": "opponent serves short"},
                 "B": {"app/output/HANDOFF.md": "b"}}
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        rec = dict(ents["A"].record)
        rec["persistence"] = {"snapshot_include": ["/app/output", "$HOME"],
                              "snapshot_exclude": ["$HOME/.agentcfg/credentials.json"]}
        rec.pop("entry_digest")
        efile = self.tmp / "entry.json"
        efile.write_text(json.dumps(rec))
        ea = entries.resolve(str(efile))
        entries.keep(ea, self.tmp / "runs" / "_entries")           # a frozen entry outside players.toml
        first = fx.make(tv, {"A": ea, "B": ents["B"]}, continuity="persistent",
                        carry_in={s: {"line": f"L-{s}", "position": 1, "of": 2, "snapshot": "empty", "from_run": None}
                                  for s in tv.seats})
        be = FakeBackend(seat_files=creds)
        r1 = self.runner(be).run(first)[-1]
        self.assertTrue(r1["outcome"]["valid"])
        out = r1["carry"]["A"]["out_candidate"]
        self.assertTrue(out.startswith("sha256:"))
        self.assertEqual(r1["carry"]["A"]["excluded"], ["$HOME/.agentcfg/credentials.json"])   # the declared path that was left out
        store = carry.SnapshotStore(self.tmp / "runs" / "_snapshots")
        with tarfile.open(store.tar(out)) as tf:
            names = tf.getnames()
        self.assertIn("app/output/HANDOFF.md", names)
        self.assertIn("root/notes/memory.md", names)
        self.assertNotIn("root/.agentcfg/credentials.json", names)
        self.assertEqual(carry.advanceable(r1), {"A": out, "B": r1["carry"]["B"]["out_candidate"]})
        second = fx.make(tv, {"A": ea, "B": ents["B"]}, continuity="persistent",
                         carry_in={s: {"line": f"L-{s}", "position": 2, "of": 2, "snapshot": r1["carry"][s]["out_candidate"],
                                       "from_run": r1["run_id"]} for s in tv.seats})
        r2 = self.runner(FakeBackend()).run(second)[-1]
        self.assertEqual(r2["carry"]["A"]["in"], out)
        loaded = canon.read_json(self.tmp / "runs" / second["fixture_id"] / "run-1" / "carry" / "A.in.json")
        self.assertEqual(loaded["loaded"], out)                 # the seat started from exactly that state
        v = canon.read_json(self.tmp / "runs" / second["fixture_id"] / "run-1" / "verdict.json")
        self.assertEqual(v["checks"]["carry_matches"], "pass")
        self.assertEqual(r2["carry"]["A"]["out_candidate"], out)  # nothing changed in the seat: the same state
        cont = json.loads(be.seen_env[0]["RO_CONTINUITY"])          # what the Host tells the seats
        self.assertEqual(cont["mode"], "persistent")
        self.assertEqual({k: v for k, v in cont["seats"]["A"].items() if k != "paths"},
                         {"position": 1, "of": 2, "carried": ["workspace", "home"]})
        self.assertIn("$HOME", cont["seats"]["A"]["paths"]["include"])   # what `game status` counts
        self.assertEqual(cont["disk"], {"cap_bytes": 20 << 30, "warn_at": 0.8})   # the soft cap (decided 10-21)
        pre = canon.read_json(self.tmp / "runs" / second["fixture_id"] / "run-1" / "preflight.json")
        self.assertNotIn("snapshot_quota", pre["request"])         # the schema's request; the row says the quota

    def test_carry_out_not_collected_blocks_the_line_until_eo_collect(self):
        """A valid Run whose carry-out of seat A was not collected (the backend kept its remote run directory):
        carry.A.out_failed and remote_kept in the record, nothing of A advanceable, `eo run --carry-from` refuses
        with the retry command; `eo collect` (late_collect) fills the carry-out in and makes it advanceable, the
        sealed evidence untouched."""
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}

        class LostCarry(FakeBackend):
            late: dict = {}

            def collect(self, h, run_dir):
                out = super().collect(h, run_dir)
                rec = out["carry_out"].pop("A")
                f = Path(run_dir) / "carry" / "A.out.json"
                self.late = {"A": {**rec, "store": str(h.plan.snapshot_store.root), "declared": [],
                                   "json": f.read_text()}}
                f.unlink()
                out["carry_failed"] = {"A": "SiteError: rsync: connection unexpectedly closed"}
                return out

            def release(self, h):
                d = super().release(h)
                d["remote_kept"] = {"dir": "/site/runs/x", "at": ids.utc_now(), "failures": [
                    {"what": "carry_out.A", "error": "rsync: connection unexpectedly closed"}],
                    "retry": f"eo collect {h.plan.run_dir}"}
                return d

            def retry_collect(self, run_dir):
                (Path(run_dir) / "carry" / "A.out.json").write_text(self.late["A"].pop("json"))
                return {"collected": ["carry_out.A"], "failed": [], "carry_out": self.late, "removed": True,
                        "remote_kept": {"dir": "/site/runs/x", "at": ids.utc_now(), "failures": [],
                                        "retry": "eo collect x", "collected_at": ids.utc_now(), "removed": True}}

        first = fx.make(tv, ents, continuity="persistent",
                        carry_in={s: {"line": f"L-{s}", "position": 1, "of": 2, "snapshot": "empty", "from_run": None}
                                  for s in tv.seats})
        be = LostCarry(seat_files={"A": {"app/output/HANDOFF.md": "a"}, "B": {"app/output/HANDOFF.md": "b"}})
        r1 = self.runner(be).run(first)[-1]
        d = self.tmp / "runs" / first["fixture_id"] / "run-1"
        self.assertTrue(r1["outcome"]["valid"])
        self.assertIn("connection unexpectedly closed", r1["carry"]["A"]["out_failed"])
        self.assertIsNone(r1["carry"]["A"]["out_candidate"])
        self.assertEqual(r1["remote_kept"]["retry"], f"eo collect {d}")
        self.assertEqual(record.validate(r1), [])
        self.assertEqual(sorted(carry.advanceable(r1)), ["B"])
        from framework import cli
        with mock.patch.dict(os.environ, {"EO_RUNS_DIR": str(self.tmp / "runs")}), \
                self.assertRaises(SystemExit) as cm:
            cli.main(["run", "--task", tv.key, "--entry", "oracle", "--persistent", "--carry-from", str(d)])
        self.assertIn("carry-out was not collected", str(cm.exception))
        self.assertIn(f"eo collect {d}", str(cm.exception))
        got = runner.late_collect(d, be, log=lambda *a: None)
        self.assertEqual(got["collected"], ["carry_out.A"])
        r = canon.read_json(d / "run.json")
        a = r["carry"]["A"]
        self.assertNotIn("out_failed", a)
        self.assertEqual(a["out_candidate"], be.late["A"]["digest"])
        self.assertIn("collected_late", a)
        self.assertTrue(a["carried"])
        self.assertEqual(r["remote_kept"]["failures"], [])
        self.assertEqual(record.validate(r), [])
        self.assertEqual(carry.advanceable(r)["A"], a["out_candidate"])
        store = carry.SnapshotStore(self.tmp / "runs" / "_snapshots")
        self.assertTrue(store.advanceable(a["out_candidate"], r["run_id"]))
        self.assertEqual(evidence.verify(d), [])                 # the sealed evidence is as it was

    def test_snapshot_quota_is_the_tasks(self):
        tv = self.view(TT)
        tv.snapshot_quota = 8                                      # a tiny quota: every snapshot is over it
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        f = fx.make(tv, ents, continuity="persistent",
                    carry_in={s: {"line": f"L-{s}", "position": 1, "of": 2, "snapshot": "empty", "from_run": None}
                              for s in tv.seats})
        self.assertEqual(runner.Runner._snapshot_cap(f, tv), 8)                       # the Task's, for every Run
        self.assertEqual(tasks.snapshot_quota_of({"seat_resources": {"disk": "20GiB"}}), 20 << 30)  # TaskSpec disk
        r = self.runner(FakeBackend(seat_files={"A": {"app/output/big.bin": "x" * 64}})).run(f)[-1]
        self.assertTrue(r["outcome"]["valid"])
        # decided 10-21: over the soft cap the snapshot is taken (kept as evidence) and marked, never carried
        a = r["carry"]["A"]
        self.assertTrue(a["out_candidate"].startswith("sha256:"))
        self.assertEqual((a["carried"], a["disk_bytes"] >= 64), (False, True))
        self.assertNotIn("A", carry.advanceable(r))
        store = carry.SnapshotStore(self.tmp / "runs" / "_snapshots")
        self.assertTrue(store.tar(a["out_candidate"]).is_file())
        self.assertFalse(store.advanceable(a["out_candidate"]))
        out = canon.read_json(self.tmp / "runs" / f["fixture_id"] / "run-1" / "carry" / "A.out.json")
        self.assertTrue(out["over_cap"])
        self.assertEqual(out["cap"], 8)

    def test_void_run_never_advances_its_snapshot(self):
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        first = fx.make(tv, ents, continuity="persistent",
                        carry_in={s: {"line": f"L-{s}", "position": 1, "of": 2, "snapshot": "empty", "from_run": None}
                                  for s in tv.seats}, rerun={"max_runs": 1, "on_faults": ["platform"]})
        r1 = self.runner(FakeBackend(script={1: "platform_fault"})).run(first)[-1]
        self.assertFalse(r1["outcome"]["valid"])
        self.assertEqual(carry.advanceable(r1), {})
        snap = r1["carry"]["A"]["out_candidate"]
        self.assertTrue(snap)                                        # taken, but only a candidate
        second = fx.make(tv, ents, continuity="persistent",
                         carry_in={s: {"line": f"L-{s}", "position": 2, "of": 2, "snapshot": snap, "from_run": r1["run_id"]}
                                   for s in tv.seats})
        with self.assertRaises(runner.RunnerError):
            self.runner(FakeBackend()).run(second)


class IntegrityMonitor(Base):
    """integrity.abort = at_breach, on by default (the lead's decision 10-21): the Runner's monitor ends a match at the
    first breach of a maximum or cumulative reading through the Host's management channel; the Judge gives
    termination integrity_abort, the Runner reruns the same fixture."""

    def setUp(self):
        super().setUp()
        self._poll = monitor.POLL_S
        monitor.POLL_S = 0.01

    def tearDown(self):
        monitor.POLL_S = self._poll
        super().tearDown()

    def runner(self, backend, **opts):
        return runner.Runner(backend, runs_dir=self.tmp / "runs", refused_wait_s=0, log=lambda *a: None,
                             options=opts)

    def test_a_world_lag_spike_ends_the_match_at_once_and_the_fixture_is_rerun(self):
        tv, f = self.fixture()
        self.assertEqual(tv.taskspec["integrity"]["abort"], "at_breach")
        be = FakeBackend(live={1: [{"world_lag_max_s": 0.3}, {"world_lag_max_s": 2.6, "world_lag_p99_s": 0.01}]})
        runs = self.runner(be).run(f)
        self.assertEqual([r["outcome"]["valid"] for r in runs], [False, True])
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        ev = [json.loads(x) for x in (d / "platform" / "events.jsonl").read_text().splitlines()]
        br = [e for e in ev if e["ev"] == "integrity_breach"]
        self.assertEqual([(e["metric"], e["value"], e["limit"], e["where"]) for e in br],
                         [("world_lag_max_s", 2.6, 2.0, "world")])
        v = canon.read_json(d / "verdict.json")
        self.assertEqual((v["termination"], v["valid"]), ("integrity_abort", False))
        self.assertEqual([(x["class"], x["code"]) for x in v["faults"]], [("platform", "world_lag_max")])
        self.assertEqual(runs[1]["rerun_reason"], "platform/world_lag_max")

    def test_model_access_lost_aborts_only_at_a_certain_breach(self):
        """The certain-breach threshold uses the Task's worst-case session duration, preparation + match (declared
        bounds: termination.wall_bound_s; none: its safety cap wall_cap_s), so a match the Runner aborts is void by the
        verdict's threshold too."""
        tv, f = self.fixture()
        bound = (tv.taskspec.get("termination") or {}).get("wall_bound_s")
        worst = float(bound or tv.taskspec["timing"]["wall_cap_s"])
        tol = monitor.model_access_limit(tv.taskspec)            # + the preparation give-back cap
        gb = float(tol.get("prep_giveback_max_s") or 0)
        limit = round(max(float(tol["min_s"]), float(tol["match_fraction"]) * (worst + gb)) + gb, 1)
        self.assertEqual(monitor.worst_session_s(tv.taskspec), worst)
        lost = {"lost_s": limit + 1, "gateway_s": 0.0, "provider_s": limit + 1, "unknown_s": 0.0}
        under = dict(lost, lost_s=limit - 1, provider_s=limit - 1)
        be = FakeBackend(live={1: [{"model_access": {"A": under}}] * 3 + [{"model_access": {"A": lost}}]})
        runs = self.runner(be).run(f)
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        v = canon.read_json(d / "verdict.json")
        self.assertEqual(v["termination"], "integrity_abort")
        self.assertEqual([(x["class"], x["code"], x.get("seat")) for x in v["faults"]],
                         [("external", "model_access_lost", "A")])
        self.assertTrue(runs[-1]["outcome"]["valid"])
        be = FakeBackend(live={1: [{"model_access": {"A": under}}]})     # under the certain threshold: plays on
        tv, f = self.fixture(seed=tv_seed(TT, 2))
        runs = self.runner(be).run(f)
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0]["outcome"]["valid"])

    def test_bounds_give_the_worst_case_session_duration(self):
        """The worst case counts the preparation too (termination.wall_bound_s, from t0)."""
        ts = {"timing": {"prepare_s": 1800, "start_barrier": {"lead_s": 0.2}, "wall_cap_s": 24991},
              "termination": {"wall_bound_s": 23800.2}}
        self.assertEqual(monitor.worst_session_s(ts), 23800.2)
        found = monitor.breach({"model_access": {"E": {"lost_s": 1191, "gateway_s": 1191, "provider_s": 0,
                                                       "unknown_s": 0}}}, ts)
        self.assertEqual((found["where"], found["limit"]), ("gateway.E", 1190.0))
        self.assertIsNone(monitor.breach({"model_access": {"E": {"lost_s": 1190, "gateway_s": 1190,
                                                                 "provider_s": 0, "unknown_s": 0}}}, ts))
        self.assertIsNone(monitor.breach({"world_lag_p99_s": 9.0}, ts))           # a ratio: judged after the match

    def test_turn_based_task_stops_only_for_model_access(self):
        """A turn-based Task's timing tolerances are n/a: no world-lag spike stops its match (an older
        lock's numbers neither), a seat's model access lost still does."""
        tol = {"world_lag_max_s": 2.0, "model_access_lost": {"min_s": 120, "match_fraction": 0.05}}
        rt = {"protocol": "realtime", "timing": {"wall_cap_s": 2000}, "integrity": {"tolerance": tol}}
        self.assertEqual(monitor.breach({"world_lag_max_s": 50.0}, rt)["metric"], "world_lag_max_s")
        for ts in (dict(rt, protocol="turn"),
                   dict(rt, integrity={"tolerance": dict(tol, world_lag_max_s="n/a")})):
            self.assertIsNone(monitor.breach({"world_lag_max_s": 50.0}, ts))
            found = monitor.breach({"world_lag_max_s": 50.0, "model_access": {
                "E": {"lost_s": 121, "gateway_s": 0, "provider_s": 121, "unknown_s": 0}}}, ts)
            self.assertEqual((found["metric"], found["where"]), ("model_access_lost", "provider.E"))

    def test_the_certain_breach_leaves_room_for_the_preparation_give_back(self):
        """The verdict leaves out at most prep_giveback_max_s of the preparation outage and the
        preparation may grow by as much, so the certain breach is over max(300 s, 5 % x (worst + cap)) + cap."""
        ts = {"timing": {"prepare_s": 1800, "wall_cap_s": 3623}, "termination": {"wall_bound_s": 3450.2},
              "integrity": {"tolerance": {"model_access_lost": {"min_s": 300, "match_fraction": 0.05,
                                                                "prep_giveback_max_s": 600}}}}
        acc = {"lost_s": 901, "gateway_s": 0, "provider_s": 901, "unknown_s": 0}
        found = monitor.breach({"model_access": {"A": acc}}, ts)
        self.assertEqual((found["where"], found["limit"]), ("provider.A", 900.0))     # max(300, 202.5) + 600
        self.assertIsNone(monitor.breach({"model_access": {"A": dict(acc, lost_s=900, provider_s=900)}}, ts))
        del ts["integrity"]["tolerance"]["model_access_lost"]["prep_giveback_max_s"]      # no give-back: the floor
        self.assertEqual(monitor.breach({"model_access": {"A": acc}}, ts)["limit"], 300.0)

    def test_default_on_off_only_for_a_non_official_fixture(self):
        tv, f = self.fixture()
        self.assertTrue(monitor.enabled(tv, f, {}))
        self.assertFalse(monitor.enabled(tv, f, {"integrity_abort": "off"}))
        self.assertTrue(monitor.enabled(tv, dict(f, kind="official"), {"integrity_abort": "off"}))
        be = FakeBackend(live={1: [{"world_lag_max_s": 2.6}]})
        runs = self.runner(be, integrity_abort="off").run(f)
        v = canon.read_json(self.tmp / "runs" / f["fixture_id"] / "run-1" / "verdict.json")
        self.assertNotEqual(v["termination"], "integrity_abort")
        self.assertEqual(len(runs), 1)


def calls(*rows, t0=1000.0):
    """Gateway-log records (think_calls_<seat>.jsonl) of model calls: (start offset s, status, error) each."""
    out = []
    for i, (dt, status, err) in enumerate(rows):
        r = {"t0": t0 + dt, "t1": t0 + dt + 0.01, "model_call": True, "status": status, "seq": i + 1}
        if status == 200 and err is None:
            r["completed"] = True
        if err:
            r["error"] = err
        out.append(r)
    return out


MISSING = "missing_upstream_credentials"


class CredentialFailures(Base):
    """A seat whose gateway cannot authenticate (once: the credential variable was not set in the sidecar;
    every call answered 500 "not set in the sidecar", the match ran 34 min until voided by hand): the Runner stops it
    after more than monitor.CREDENTIAL_ABORT max_consecutive such failures at the seat's start, voids it with
    where credentials.<seat>, and does not rerun it. Transient errors never count."""

    def setUp(self):
        super().setUp()
        self._poll = monitor.POLL_S
        monitor.POLL_S = 0.01

    def tearDown(self):
        monitor.POLL_S = self._poll
        super().tearDown()

    def runner(self, backend, **opts):
        return runner.Runner(backend, runs_dir=self.tmp / "runs", refused_wait_s=0, log=lambda *a: None,
                             options=opts)

    def test_the_streak_counts_only_credential_failures_at_the_start(self):
        gateway = monitor
        ladder = calls(*[(dt, 500, MISSING) for dt in (0, 0.6, 1.8, 3.9, 8.9, 18.0)])     # the 10-29 retry ladder
        cf = gateway.credential_failures(ladder)
        self.assertEqual((cf["count"], cf["codes"]), (6, ["platform/credentials"]))
        cf = gateway.credential_failures(calls(*[(dt, 401, None) for dt in (0, 2, 5)]))
        self.assertEqual((cf["count"], cf["codes"]), (3, ["platform/auth"]))
        # transient errors never count: 5xx, a broken stream, 429 (also as the gateway's own retries)
        transient = calls((0, 529, None), (1, 503, None), (2, 502, None), (3, 200, "IncompleteRead"),
                          (4, 429, None), (5, 429, None), (6, 429, None), (7, 500, None), (8, 200, None))
        self.assertIsNone(gateway.credential_failures(transient))
        # one stray 401 between successes, or a run broken by another call, stays under the limit
        mixed = calls((0, 200, None), (1, 401, None), (2, 200, None), (3, 403, None), (4, 401, None),
                      (5, 503, None), (6, 401, None))
        self.assertEqual(gateway.credential_failures(mixed)["count"], 2)
        # only the first window_s of the seat's calls: a later run is the model-access rule's
        late = calls((0, 200, None), *[(400 + i, 401, None) for i in range(5)])
        self.assertIsNone(gateway.credential_failures(late))
        self.assertIsNone(gateway.credential_failures([]))

    def test_the_monitor_reads_it_from_the_live_gateway_log(self):
        from framework.backends.base import GatewayTail
        logs = {"A": "".join(json.dumps(r) + "\n" for r in calls(*[(dt, 500, MISSING) for dt in (0, 0.6, 1.8)])),
                "B": "".join(json.dumps(r) + "\n" for r in calls((0, 429, None), (1, 429, None), (2, 503, None),
                                                                   (3, 503, None), (4, 200, None)))}
        tail = GatewayTail(["A", "B"], lambda s, off: logs[s][off:])
        acc = tail.access()
        self.assertEqual(acc["A"]["credential_failures"]["count"], 3)
        self.assertNotIn("credential_failures", acc["B"])
        found = monitor.credential_breach({"model_access": acc})
        self.assertEqual((found["metric"], found["value"], found["where"], found["seat"]),
                         ("credential_failures", 3, "credentials.A", "A"))
        two = {"A": dict(acc["A"], credential_failures=dict(acc["A"]["credential_failures"], count=2))}
        self.assertIsNone(monitor.credential_breach({"model_access": two}))
        self.assertIsNone(monitor.credential_breach({"model_access": {"B": acc["B"]}}))

    def _access(self, n):
        return {"A": {"lost_s": 2.0, "gateway_s": 2.0, "provider_s": 0.0, "unknown_s": 0.0,
                      "credential_failures": {"count": n, "codes": ["platform/credentials"], "first_t0": 1.0,
                                              "last_t0": 3.0}}}

    def test_a_seat_that_cannot_authenticate_ends_the_match_void_and_not_rerun(self):
        tv, f = self.fixture()
        be = FakeBackend(live={1: [{"model_access": self._access(1)}, {"model_access": self._access(3)}]})
        runs = self.runner(be).run(f)
        self.assertEqual(len(runs), 1)                                      # no rerun: it would fail the same way
        self.assertEqual((runs[0]["outcome"]["valid"], runs[0]["outcome"]["rerun"]), (False, "none"))
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        ev = [json.loads(x) for x in (d / "platform" / "events.jsonl").read_text().splitlines()]
        br = [e for e in ev if e["ev"] == "integrity_breach"]
        self.assertEqual([(e["metric"], e["value"], e["where"]) for e in br],
                         [("credential_failures", 3, "credentials.A")])
        final = canon.read_json(d / "world" / "final.json")
        self.assertIn("credentials.A", json.dumps(final))                    # the world's own record says why
        v = canon.read_json(d / "verdict.json")
        self.assertEqual((v["termination"], v["valid"]), ("integrity_abort", False))
        self.assertIn("credentials.A", json.dumps(v["faults"]))
        self.assertEqual(monitor.credential_stop(d)["where"], "credentials.A")

    def test_the_stop_holds_with_integrity_abort_off(self):
        tv, f = self.fixture()
        be = FakeBackend(live={1: [{"model_access": self._access(5)}]})
        self.runner(be, integrity_abort="off").run(f)
        v = canon.read_json(self.tmp / "runs" / f["fixture_id"] / "run-1" / "verdict.json")
        self.assertEqual((v["termination"], v["valid"]), ("integrity_abort", False))

    def test_transient_errors_do_not_stop_the_match(self):
        tv, f = self.fixture()
        acc = {"A": {"lost_s": 30.0, "gateway_s": 10.0, "provider_s": 20.0, "unknown_s": 0.0}}
        be = FakeBackend(live={1: [{"model_access": acc}]})
        runs = self.runner(be).run(f)
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0]["outcome"]["valid"])

    def test_a_refusal_for_credentials_is_not_retried(self):
        tv, f = self.fixture()
        be = FakeBackend()
        real = be.check

        def check(*a, **kw):
            pre = real(*a, **kw)
            pre["checks"].append({"name": "credentials.A", "category": "harness", "need": "required: X_TOKEN",
                                  "offer": "seat A: credential not set: X_TOKEN (X_TOKEN_TYPO in /f)", "ok": False})
            pre["result"], pre["reservation"] = "refuse", None
            return pre
        be.check = check
        logs = []
        r = runner.Runner(be, runs_dir=self.tmp / "runs", refused_wait_s=0, max_refusals=5, log=logs.append)
        runs = r.run(f)
        self.assertEqual([x["state"] for x in runs], ["refused"])            # once, not max_refusals + 1 times
        self.assertTrue(any("credential not set: X_TOKEN" in x for x in logs), logs)
        self.assertTrue(any("not retried" in x for x in logs), logs)
        be2 = FakeBackend(script={1: "refuse", 2: "refuse"})                 # other refusals: tried again
        runs = runner.Runner(be2, runs_dir=self.tmp / "runs2", refused_wait_s=0, log=lambda *a: None).run(f)
        self.assertEqual([x["state"] for x in runs], ["refused", "refused", "judged"])


class SeatAuthLost(Base):
    """A seat whose account is lost mid-session (REH1106: a subscription's login replaced 2 h in, every later call
    401): the monitor stops the match within monitor.SEAT_AUTH_LOST (5 in a row, or 120 s of them) at any time of the
    session, as platform model_access_lost of that seat, and records seat_auth_lost for the driver. 429s never count."""

    def setUp(self):
        super().setUp()
        self._poll = monitor.POLL_S
        monitor.POLL_S = 0.01

    def tearDown(self):
        monitor.POLL_S = self._poll
        super().tearDown()

    def test_the_streak_is_the_current_one_at_any_time(self):
        ok = [(dt, 200, None) for dt in range(0, 3600, 600)]
        st = monitor.auth_streak(calls(*ok, *[(7200 + 15 * i, 401, None) for i in range(5)]))
        self.assertEqual((st["count"], st["codes"], st["span_s"]), (5, ["platform/auth"], 60.0))
        self.assertEqual(st["last_ok_t0"], 1000.0 + 3000)
        found = monitor.seat_auth_breach({"model_access": {"B": {"auth_streak": st}}})
        self.assertEqual((found["metric"], found["value"], found["where"], found["seat"]),
                         ("seat_auth_lost", 5, "gateway.B", "B"))
        four = monitor.auth_streak(calls(*ok, *[(7200 + 5 * i, 401, None) for i in range(4)]))
        self.assertIsNone(monitor.seat_auth_breach({"model_access": {"B": {"auth_streak": four}}}))
        # few calls but no success for 120 s: the time branch
        slow = monitor.auth_streak(calls(*ok, (7200, 401, None), (7330, 403, None)))
        self.assertEqual(monitor.seat_auth_breach({"model_access": {"B": {"auth_streak": slow}}})["value"], 2)
        # one rejected call alone never stops a match, however long ago
        one = monitor.auth_streak(calls(*ok, (7200, 401, None)))
        self.assertIsNone(monitor.seat_auth_breach({"model_access": {"B": {"auth_streak": one}}}))
        # 429 (and 5xx) neither count nor end a run of 401s: a rate limit is not lost access
        mixed = monitor.auth_streak(calls((0, 200, None), (1, 401, None), (2, 429, None), (3, 401, None),
                                          (4, 503, None), (5, 401, None), (6, 401, None), (7, 401, None)))
        self.assertEqual(mixed["count"], 5)
        self.assertIsNone(monitor.auth_streak(calls((0, 200, None), *[(i, 429, None) for i in range(1, 30)])))
        # a call that reached the model ends the run: a success, the model's own 400
        self.assertIsNone(monitor.auth_streak(calls(*[(i, 401, None) for i in range(4)], (5, 200, None))))
        self.assertEqual(monitor.auth_streak(calls(*[(i, 401, None) for i in range(4)], (5, 400, None),
                                                   (6, 401, None)))["count"], 1)

    def test_the_monitor_reads_it_from_the_live_gateway_log(self):
        from framework.backends.base import GatewayTail
        b = calls(*[(dt, 200, None) for dt in range(0, 7000, 700)], *[(7100 + 14 * i, 401, None) for i in range(6)])
        log = "".join(json.dumps(r) + "\n" for r in b)
        tail = GatewayTail(["B"], lambda s, off: log[off:])
        acc = tail.access()
        self.assertNotIn("credential_failures", acc["B"])                    # the start-of-seat check does not see it
        self.assertEqual(acc["B"]["auth_streak"]["count"], 6)
        self.assertEqual(monitor.seat_auth_breach({"model_access": acc})["where"], "gateway.B")

    def _access(self, n, span):
        return {"B": {"lost_s": span, "gateway_s": span, "provider_s": 0.0, "unknown_s": 0.0,
                      "auth_streak": {"count": n, "codes": ["platform/auth"], "first_t0": 9000.0,
                                      "last_t0": 9000.0 + span, "span_s": span, "last_ok_t0": 8990.0}}}

    def test_a_lost_account_ends_the_match_void_and_the_driver_sees_the_event(self):
        tv, f = self.fixture()
        be = FakeBackend(live={1: [{"model_access": self._access(2, 20.0)}, {"model_access": self._access(5, 60.0)}]})
        logs = []
        runs = runner.Runner(be, runs_dir=self.tmp / "runs", refused_wait_s=0, log=logs.append).run(f)
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        ev = [json.loads(x) for x in (d / "platform" / "events.jsonl").read_text().splitlines()]
        lost = [e for e in ev if e["ev"] == "seat_auth_lost"]
        self.assertEqual([(e["seat"], e["count"], e["codes"]) for e in lost], [("B", 5, ["platform/auth"])])
        br = [e for e in ev if e["ev"] == "integrity_breach"]
        self.assertEqual([(e["metric"], e["value"], e["where"]) for e in br], [("seat_auth_lost", 5, "gateway.B")])
        v = canon.read_json(d / "verdict.json")
        self.assertEqual((v["termination"], v["valid"]), ("integrity_abort", False))
        self.assertTrue(any(x.get("code") == "model_access_lost" and x.get("seat") == "B" and
                            x.get("class") == "platform" for x in v["faults"]), v["faults"])
        self.assertIsNone(monitor.credential_stop(d))                         # not the start-of-seat stop
        self.assertEqual(monitor.seat_auth_lost(d)["seat"], "B")
        # the fixture is rerun (here no probe: the fake backend delivers no credential files)
        self.assertEqual([r["outcome"]["valid"] for r in runs], [False, True])
        self.assertTrue(any("lost its account mid-session" in x for x in logs), logs)

    def test_rate_limits_never_stop_the_match(self):
        tv, f = self.fixture()
        acc = {"B": {"lost_s": 40.0, "gateway_s": 40.0, "provider_s": 0.0, "unknown_s": 0.0}}
        be = FakeBackend(live={1: [{"model_access": acc}]})
        runs = runner.Runner(be, runs_dir=self.tmp / "runs", refused_wait_s=0, log=lambda *a: None).run(f)
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0]["outcome"]["valid"])


class FakeVendor:
    """A fake ChatGPT backend for the credential probe: GET /backend-api/wham/usage answers 200 to the token it
    currently accepts, else 401 (JSON); `mode` html403 / 429 answers that instead. It never echoes a header."""

    def __init__(self, accepted: str):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        vendor = self
        self.accepted, self.mode, self.seen = accepted, None, []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                vendor.seen.append((self.path, self.headers.get("chatgpt-account-id")))
                if vendor.mode == "html403":
                    code, ctype, body = 403, "text/html", b"<html>challenge</html>"
                elif vendor.mode == "429":
                    code, ctype, body = 429, "application/json", b'{"error":"rate limited"}'
                elif self.path == "/backend-api/wham/usage" and \
                        self.headers.get("Authorization") == f"Bearer {vendor.accepted}":
                    code, ctype, body = 200, "application/json", b'{"plan_type":"pro"}'
                else:
                    code, ctype, body = 401, "application/json", b'{"detail":"token invalidated"}'
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class ProbedFakeBackend(FakeBackend):
    """The fake backend with credential files, as compose / apptainer get them (eo run --credential)."""

    def __init__(self, credentials, **kw):
        super().__init__(**kw)
        self.credentials = list(credentials)
        self.env_file = None


class CredentialProbe(Base):
    """Before every start (reruns too) each model seat's delivered credentials are probed once (framework/run/
    credprobe.py, players/metering/cred_probe.py): a rejected one refuses the start (credentials stale, event
    credentials_stale), a re-delivery to the same files is read by the next start."""

    def setUp(self):
        super().setUp()
        from framework.run import credprobe
        self.cp = credprobe
        self._poll, self._mpoll = credprobe.WAIT_POLL_S, monitor.POLL_S
        credprobe.WAIT_POLL_S, monitor.POLL_S = 0.05, 0.01
        self.vendor = FakeVendor("token-1")
        self._env = {k: os.environ.get(k) for k in ("THINK_CHATGPT_UPSTREAM", "EO_CREDENTIAL_PROBE")}
        os.environ["THINK_CHATGPT_UPSTREAM"] = self.vendor.url
        os.environ.pop("EO_CREDENTIAL_PROBE", None)
        self.cred = self.tmp / "cred" / "B.env"
        self.cred.parent.mkdir(parents=True)
        self.deliver("token-1")

    def tearDown(self):
        self.cp.WAIT_POLL_S, monitor.POLL_S = self._poll, self._mpoll
        self.vendor.close()
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        super().tearDown()

    def deliver(self, token):
        """The driver's delivery: the seat's env file written anew (umask 077; cat > FILE)."""
        tmp = self.cred.with_suffix(".tmp")
        tmp.write_text(f"CODEX_ACCESS_TOKEN='{token}'\nCODEX_ACCOUNT_ID='acct-test'\n")
        os.replace(tmp, self.cred)

    def creds(self):
        return [{"seat": "B", "var": v, "file": str(self.cred), "from": v}
                for v in ("CODEX_ACCESS_TOKEN", "CODEX_ACCOUNT_ID")]

    def sub_fixture(self):
        tv = self.view(TT)
        seats = {"A": entries.resolve("oracle"), "B": entries.resolve("astra-sub")}
        return tv, fx.make(tv, seats)

    def test_targets_and_the_probe(self):
        be = ProbedFakeBackend(self.creds())
        ents = {"A": entries.resolve("oracle"), "B": entries.resolve("astra-sub")}
        ts = self.cp.targets(be, ents)
        self.assertEqual([(t["seat"], t["route"]) for t in ts], [("B", "chatgpt")])
        self.assertEqual(ts[0]["secrets"], [(str(self.cred), "CODEX_ACCESS_TOKEN", "CODEX_ACCESS_TOKEN"),
                                            (str(self.cred), "CODEX_ACCOUNT_ID", "CODEX_ACCOUNT_ID")])
        self.assertEqual(self.cp.targets(FakeBackend(), ents), [])          # no credential files: nothing to probe
        remote = ProbedFakeBackend([dict(c, file="remote:/x/B.env") for c in self.creds()])
        self.assertEqual(self.cp.targets(remote, ents), [])                 # read on the site: not probed here
        p = self.cp.probe(ts[0])
        self.assertEqual((p["result"], p["status"]), ("ok", 200))
        self.assertEqual(self.vendor.seen[-1], ("/backend-api/wham/usage", "acct-test"))
        self.vendor.accepted = "token-2"                                    # the plan changed: the login replaced
        p = self.cp.probe(ts[0])
        self.assertEqual((p["result"], p["status"]), ("stale", 401))
        row = self.cp.row(p)
        self.assertFalse(row["ok"])
        self.assertIn("credentials stale", row["offer"])
        self.assertNotIn("token-1", json.dumps([p, row]))                   # names, files and statuses only
        self.vendor.mode = "html403"                                         # a CDN page: no verdict
        self.assertEqual(self.cp.probe(ts[0])["result"], "unknown")
        self.vendor.mode = "429"                                             # a rate limit: no verdict
        self.assertEqual(self.cp.probe(ts[0])["result"], "unknown")
        self.vendor.mode = None
        self.deliver("token-2")                                              # re-delivered: read anew
        self.assertEqual(self.cp.probe(ts[0])["result"], "ok")

    def test_a_stale_credential_refuses_the_start(self):
        tv, f = self.sub_fixture()
        self.vendor.accepted = "token-2"
        be = ProbedFakeBackend(self.creds())
        logs = []
        runs = runner.Runner(be, runs_dir=self.tmp / "runs", refused_wait_s=0, max_refusals=5,
                             log=logs.append).run(f)
        self.assertEqual([r["state"] for r in runs], ["refused"])            # once: waiting does not refresh it
        self.assertNotIn(("start", runs[0]["run_id"]), be.calls)
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        pre = canon.read_json(d / "preflight.json")
        live = [r for r in pre["checks"] if r["name"] == "credentials.B.live"]
        self.assertEqual([(r["ok"], r["category"], bool(r.get("waived"))) for r in live], [(False, "harness", False)])
        ev = [json.loads(x) for x in (d / "platform" / "events.jsonl").read_text().splitlines()]
        self.assertEqual([(e["ev"], e["seat"], e["status"], e["files"]) for e in ev],
                         [("credentials_stale", "B", 401, [str(self.cred)])])
        self.assertTrue(any("credentials stale" in x and "not retried" in x for x in logs), logs)
        # off: no probe, the start goes ahead
        runs = runner.Runner(ProbedFakeBackend(self.creds()), runs_dir=self.tmp / "runs-off", refused_wait_s=0,
                             log=lambda *a: None, options={"credential_probe": "off"}).run(f)
        self.assertEqual([r["outcome"]["valid"] for r in runs], [True])

    def _lost_mid_match(self, f, **opts):
        """Run 1 starts on token-1 (probe ok); 'the plan changes' once it runs (the vendor accepts only token-2) and
        the monitor stops it on seat_auth_lost; the Runner reruns the fixture."""
        acc = {"B": {"lost_s": 60.0, "gateway_s": 60.0, "provider_s": 0.0, "unknown_s": 0.0,
                     "auth_streak": {"count": 5, "codes": ["platform/auth"], "first_t0": 1.0, "last_t0": 61.0,
                                     "span_s": 60.0, "last_ok_t0": 0.5}}}
        be = ProbedFakeBackend(self.creds(), live={1: [{"model_access": acc}]})
        logs = []

        def running(backend, h):
            if backend.attempt == 1:
                self.vendor.accepted = "token-2"
        r = runner.Runner(be, runs_dir=self.tmp / "runs", refused_wait_s=0, log=logs.append, options=opts)
        return r, be, logs, running

    def test_the_rerun_waits_for_re_delivered_credentials(self):
        """credential_wait_s: the Runner waits for the files to change, then probes again and starts."""
        tv, f = self.sub_fixture()
        r, be, logs, running = self._lost_mid_match(f, credential_wait_s=20)
        import threading
        fired = []

        def redeliver_when_refused():
            # once run-2's record says refused (the probe was recorded before that), and a moment later: the Runner
            # takes the files' signature only then; a delivery before it would not count as a change (a test race,
            # seen as "passed only alone" in unit.sh)
            p = self.tmp / "runs" / f["fixture_id"] / "run-2" / "run.json"
            for _ in range(400):
                if (canon.read_json(p) or {}).get("state") == "refused":
                    threading.Event().wait(0.5)
                    self.deliver("token-2")
                    fired.append(1)
                    return
                threading.Event().wait(0.05)
        t = threading.Thread(target=redeliver_when_refused, daemon=True)
        t.start()
        runs = r.run(f, hooks={"running": running})
        t.join(5)
        self.assertEqual(fired, [1])
        self.assertEqual([(x["state"], (x.get("outcome") or {}).get("valid")) for x in runs],
                         [("judged", False), ("refused", False), ("judged", True)])
        self.assertEqual(monitor.seat_auth_lost(self.tmp / "runs" / f["fixture_id"] / "run-1")["seat"], "B")
        self.assertTrue(any("re-delivered: trying again" in x for x in logs), logs)

    def test_a_relaunch_after_re_delivery_reads_the_new_files(self):
        """No wait: the Runner stops at the stale probe (the rerun not counted); the driver re-delivers to the same
        files and starts the fixture again (a new launch): the next Run probes the new credentials and plays."""
        tv, f = self.sub_fixture()
        r, be, logs, running = self._lost_mid_match(f)
        runs = r.run(f, hooks={"running": running})
        self.assertEqual([(x["state"], (x.get("outcome") or {}).get("valid")) for x in runs],
                         [("judged", False), ("refused", False)])
        self.assertEqual(runs[0]["outcome"]["rerun"], "scheduled")
        self.deliver("token-2")
        runs = runner.Runner(ProbedFakeBackend(self.creds()), runs_dir=self.tmp / "runs", refused_wait_s=0,
                             log=lambda *a: None).run(f)
        self.assertEqual([(x["run_id"].rsplit("/", 1)[-1], x["outcome"]["valid"]) for x in runs], [("run-3", True)])
        probe = canon.read_json(self.tmp / "runs" / f["fixture_id"] / "run-3" / "platform" / "credential_probe.json")
        self.assertEqual([(p["seat"], p["result"]) for p in probe["probes"]], [("B", "ok")])


class SimBackend:
    """A backend on a simulated clock for the monitor alone: each live_metrics call is POLL seconds of match time;
    script(t) gives the reading at time t (an exception is raised: TransportFault, the link down)."""
    POLL = 5.0

    def __init__(self, script):
        self.t, self.script, self.events, self.aborted = 0.0, script, [], None

    def live_metrics(self, h):
        self.t += self.POLL
        r = self.script(self.t)
        if isinstance(r, BaseException):
            raise r
        return r

    def record_event(self, h, ev, **kw):
        self.events.append((ev, kw))

    def abort(self, h, reason="platform_fault", where=""):
        self.aborted = (reason, where)

    def force_end(self, h, why=""):
        pass


class LinkLossIsNoStall(unittest.TestCase):
    """The monitor tells a lost link to the match (base.TransportFault: the remote backend's ssh reset, timed out)
    from a frozen world: 120 s without a reading while the world advances is no stall; a world that does not
    advance is one, however its readings arrive."""

    def watch(self, script, limit=30.0):
        from framework.backends import base
        be = SimBackend(script)
        mon = monitor.Monitor(be, None, {"protocol": "realtime", "integrity": {"abort": "at_breach"},
                                         "timing": {"heartbeat": {"max_stall_s": limit}}}, lambda *a: None,
                              poll_s=0.001)
        mon.heartbeat = monitor.Heartbeat(limit, clock=lambda: be.t)
        with mock.patch.object(monitor, "LINK_BACKOFF_MAX_S", 0.002), mock.patch.object(monitor, "FORCE_END_S", 0.01):
            mon._watch()
        self.assertIsInstance(base.TransportFault("x"), base.BackendError)
        return mon, be

    @staticmethod
    def beat(t, steps=None, node=None):
        hb = {"elapsed_s": t, "steps": t * 10 if steps is None else steps, "phase": "running", "t0": 1.0,
              "arrivals": 2}
        if node is not None:
            hb["node"] = node
        return {"heartbeat": hb}

    def test_120_s_of_ssh_failures_while_the_world_advances(self):
        from framework.backends.base import TransportFault

        def script(t):
            if t > 300:
                return {"over": True}
            if 20 < t <= 140:                      # 120 s of resets: no reading at all
                return TransportFault("ssh: kex_exchange_identification: Connection reset by peer")
            return self.beat(t)
        mon, be = self.watch(script)
        self.assertIsNone(mon.fired)
        self.assertIsNone(be.aborted)
        self.assertEqual(mon.link, {"failures": 24, "outages": 1, "longest_s": mon.link["longest_s"]})

    def test_the_same_with_the_node_judging_the_beat(self):
        from framework.backends.base import TransportFault

        def script(t):
            if t > 300:
                return {"over": True}
            if 20 < t <= 140:
                return TransportFault("ssh: timed out after 120 s")
            return self.beat(t, node={"host_s": 1.0, "world_s": 0.5, "worst_s": 2.0, "worst_kind": "host", "t": t})
        mon, be = self.watch(script)
        self.assertIsNone(mon.fired)
        self.assertEqual(be.events, [])

    def test_a_frozen_world_is_a_stall(self):
        mon, be = self.watch(lambda t: self.beat(min(t, 20.0)))      # readings arrive, the world stopped at 20 s
        self.assertEqual((mon.fired["where"], mon.fired["stalled"]), ("world_stall", "host"))
        self.assertEqual(be.aborted, ("integrity_abort", "world_stall"))
        self.assertEqual(mon.fired["value"], 35.0)                    # first reading past 30 s: t = 55

    def test_a_world_frozen_during_the_outage_is_a_stall_once_read(self):
        from framework.backends.base import TransportFault

        def script(t):
            if 20 < t <= 140:
                return TransportFault("ssh: Connection reset by peer")
            return self.beat(min(t, 20.0))
        mon, be = self.watch(script)
        self.assertEqual(mon.fired["where"], "world_stall")
        self.assertEqual(mon.fired["value"], 125.0)                 # at the first reading after it (t = 145)

    def test_the_node_saw_a_stall_while_the_link_was_down(self):
        """The world stopped for 45 s during the outage and went on; the node's controller saw it (worst_s): a stall
        of the world, judged on the node's clock, read once the link is back."""
        from framework.backends.base import TransportFault

        def script(t):
            if 20 < t <= 140:
                return TransportFault("ssh: Connection reset by peer")
            return self.beat(t, node={"host_s": 1.0, "world_s": 1.0, "worst_s": 45.0 if t > 140 else 1.0,
                                      "worst_kind": "world", "t": t})
        mon, be = self.watch(script)
        self.assertEqual((mon.fired["where"], mon.fired["stalled"], mon.fired["judged"], mon.fired["value"]),
                         ("world_stall", "world", "node", 45.0))

    def test_a_controller_that_stops_writing_is_a_stall(self):
        mon, be = self.watch(lambda t: self.beat(t, node={"host_s": 1.0, "world_s": 1.0, "worst_s": 1.0,
                                                          "t": min(t, 20.0)}))
        self.assertEqual((mon.fired["where"], mon.fired["stalled"]), ("world_stall", "controller"))

    def test_a_stall_seen_after_the_end_is_recorded_not_acted_on(self):
        from framework.backends.base import TransportFault

        def script(t):
            if 20 < t <= 140:
                return TransportFault("ssh: Connection reset by peer")
            if t > 140:
                return {"over": True, "heartbeat": {**self.beat(t)["heartbeat"], "phase": "over",
                                                    "node": {"host_s": 0, "world_s": 0, "worst_s": 50.0, "t": t}}}
            return self.beat(t)
        mon, be = self.watch(script)
        self.assertIsNone(mon.fired)
        self.assertIsNone(be.aborted)
        self.assertEqual([e for e, _ in be.events], ["heartbeat_stall_seen"])

    def test_any_other_failure_is_still_no_reading(self):
        """A backend that can always reach its world (compose: docker on this machine) raising anything else: no
        reading, which is the Host's stall as before (its container frozen or gone)."""
        def script(t):
            if t > 20:
                raise RuntimeError("docker exec: container is paused")
            return self.beat(t)
        mon, be = self.watch(script)
        self.assertEqual((mon.fired["where"], mon.fired["stalled"]), ("world_stall", "host"))


class HeartbeatAndSafeguards(Base):
    """The world-progress heartbeat and the three safeguards (decided 10-21)."""

    def setUp(self):
        super().setUp()
        self._poll, self._force = monitor.POLL_S, monitor.FORCE_END_S
        monitor.POLL_S, monitor.FORCE_END_S = 0.01, 0.2

    def tearDown(self):
        monitor.POLL_S, monitor.FORCE_END_S = self._poll, self._force
        super().tearDown()

    def runner(self, backend):
        return runner.Runner(backend, runs_dir=self.tmp / "runs", refused_wait_s=0, log=lambda *a: None)

    def test_heartbeat_unit(self):
        clock = [0.0]
        hb = monitor.Heartbeat(30, clock=lambda: clock[0])
        run = {"elapsed_s": 1.0, "steps": 10, "phase": "running", "t0": 1.0, "arrivals": 1}
        self.assertIsNone(hb.see(run))
        for t in range(1, 30):                    # the Host beats, the world steps: no stall
            clock[0] = float(t)
            self.assertIsNone(hb.see({**run, "elapsed_s": 1.0 + t, "steps": 10 + t}))
        clock[0] = 60.0                           # a review freeze: no steps, the Host still beats
        self.assertIsNone(hb.see({**run, "elapsed_s": 61.0, "steps": 39, "phase": "review"}))
        clock[0] = 85.0
        self.assertIsNone(hb.see({**run, "elapsed_s": 86.0, "steps": 39, "phase": "review"}))
        clock[0] = 95.0                           # running again but the world does not step for 31 s
        self.assertIsNone(hb.see({**run, "elapsed_s": 96.0, "steps": 39}))
        clock[0] = 126.5
        got = hb.see({**run, "elapsed_s": 127.0, "steps": 39})
        self.assertEqual((got["where"], got["stalled"], got["value"]), ("world_stall", "world", 31.5))
        hb = monitor.Heartbeat(30, clock=lambda: clock[0])
        clock[0] = 0.0
        hb.see(run)
        clock[0] = 31.0                           # no reading at all (a frozen container): the Host's stall
        self.assertEqual(hb.see(None)["stalled"], "host")
        self.assertIsNone(monitor.max_stall_s({"protocol": "turn"}))
        self.assertEqual(monitor.max_stall_s({"protocol": "realtime", "timing": {"heartbeat": {"max_stall_s": 45}}}),
                         45.0)

    def test_a_hung_host_is_stopped_and_the_run_is_void(self):
        """The world stops stepping and the Host stops beating (a hang): after max_stall_s the monitor ends the match
        through the management channel; the hung Host does nothing, so the world is stopped (force_end). Void,
        termination integrity_abort, platform world_stall; rerun."""
        tv, f = self.fixture()
        beat = {"elapsed_s": 5.0, "steps": 100, "phase": "running", "t0": 1.0, "arrivals": 2}
        be = FakeBackend(live={1: [{"heartbeat": beat}]})
        be.hung = True
        clock = [0.0]
        real = monitor.Heartbeat.__init__

        def fast(self_, limit, clock_=None):
            real(self_, 0.05)
        with mock.patch.object(monitor.Heartbeat, "__init__", fast):
            runs = self.runner(be).run(f)
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        ev = [json.loads(x)["ev"] for x in (d / "platform" / "events.jsonl").read_text().splitlines()]
        self.assertIn("integrity_breach", ev)
        self.assertIn("world_stopped", ev)
        v = canon.read_json(d / "verdict.json")
        self.assertEqual((v["termination"], v["valid"]), ("integrity_abort", False))
        self.assertEqual([(x["class"], x["code"]) for x in v["faults"]], [("platform", "world_stall")])
        self.assertTrue(runs[-1]["outcome"]["valid"])
        del clock

    def test_a_lost_link_is_no_stall_and_the_match_is_valid(self):
        """The backend cannot reach the match (a remote one whose ssh is reset: TransportFault) for longer than
        max_stall_s while the world runs on: no stall, no abort; the match completes and is valid."""
        from framework.backends.base import TransportFault
        tv, f = self.fixture()
        beat = {"elapsed_s": 5.0, "steps": 100, "phase": "running", "t0": 1.0, "arrivals": 2}
        down = [TransportFault("ssh: kex_exchange_identification: Connection reset by peer")] * 12
        be = FakeBackend(live={1: [{"heartbeat": beat}, *down, {"heartbeat": {**beat, "elapsed_s": 9.0,
                                                                                    "steps": 140}}, {"over": True}]})
        real = monitor.Heartbeat.__init__

        def fast(self_, limit, clock_=None):
            real(self_, 0.05)
        with mock.patch.object(monitor.Heartbeat, "__init__", fast), mock.patch.object(monitor, "LINK_BACKOFF_MAX_S",
                                                                                        0.03):
            self.runner(be).run(f)
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        ev = [json.loads(x)["ev"] for x in (d / "platform" / "events.jsonl").read_text().splitlines()]
        self.assertNotIn("integrity_breach", ev)
        v = canon.read_json(d / "verdict.json")
        self.assertTrue(v["valid"], v.get("faults"))

    def test_no_seat_arrived_ends_the_run(self):
        """Safeguard (b): no seat opened its session by the barrier's wait + the preparation window (the Host's own
        clock): the Run ends at once (void, platform no_session for every seat), it does not wait for the cap."""
        tv, f = self.fixture()
        late = monitor.arrival_deadline_s(tv.taskspec) + 1
        be = FakeBackend(live={1: [{"heartbeat": {"elapsed_s": late, "steps": 0, "phase": "prepare", "t0": None,
                                                  "arrivals": 0}}]})
        runs = self.runner(be).run(f)
        r = runs[0]
        self.assertTrue(r["safeguards"]["no_arrival_end"])
        v = canon.read_json(self.tmp / "runs" / f["fixture_id"] / "run-1" / "verdict.json")
        self.assertEqual(v["termination"], "not_started")
        self.assertEqual(sorted((x["class"], x["code"], x["seat"]) for x in v["faults"]),
                         [("platform", "no_session", s) for s in sorted(tv.seats)])

    def test_safeguards_are_recorded(self):
        tv, f = self.fixture()
        r = self.runner(FakeBackend()).run(f)[0]
        self.assertEqual(record.validate(r), [])
        sg = r["safeguards"]
        self.assertFalse(sg["no_arrival_end"])
        self.assertEqual((sg["containers_removed"]["count"], sg["containers_removed"]["leftover"]),
                         (len(tv.seats) + 1, 0))
        self.assertTrue(FakeBackend().capabilities()["capabilities"]["safeguards"]["end_run_if_no_arrival"])


def tv_seed(task, i):
    return tasks.view(task).dev_seeds[i]


def official_competition(root, task=TT, cid="test-official", official=True) -> str:
    """A competition state directory with its frozen definition (as `eo comp plan` leaves it): what --seed hidden:I
    needs (framework/run/legacy.py competition_of)."""
    d = Path(root) / cid
    d.mkdir(parents=True, exist_ok=True)
    (d / "competition.json").write_text(json.dumps({"schema": "eo-competition/1", "competition_id": cid,
                                                    "official": official,
                                                    "tasks": [{"ref": {"key": tasks.view(task).key}}]}))
    return str(d)


class LegacyRunner(unittest.TestCase):
    """framework/run/legacy.py: the old scripts' command lines as Fixtures."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-legacy-test-"))

    def args(self, *extra):
        from framework.run import legacy  # noqa: PLC0415
        return legacy, legacy.parse(["--script", "duel", "--task", TT, "--seat", "A=oracle", "--seat", "B=nop",
                                     *extra])

    def test_seat_env_carries_the_seat_suffix(self):
        from framework.run import entries as entmod, legacy  # noqa: PLC0415
        got = legacy.seat_env_of(["A:THINK_OPENAI_ROUTE=azure", "B:THINK_OPENAI_ROUTE_B=azure_sol"])
        self.assertEqual(got, {"A": {"THINK_OPENAI_ROUTE_A": "azure"}, "B": {"THINK_OPENAI_ROUTE_B": "azure_sol"}})
        env = entmod.seat_env(entmod.resolve("astra-sub"), "A")  # the entry's own route (chatgpt)
        env.update(got["A"])                                       # the Runner: the script's value wins
        self.assertEqual(env["THINK_OPENAI_ROUTE_A"], "azure")

    def test_dev_seed_is_adhoc(self):
        seed = tasks.view(TT).dev_seeds[-1]
        legacy, a = self.args("--seed", str(seed))
        f, ents = legacy.build_fixture(a, tasks.view(TT))
        self.assertEqual((f["kind"], f["seed"]), ("adhoc", {"kind": "dev", "value": seed}))
        self.assertEqual(f["seats"]["B"]["entry"], "nop@v1")

    def test_hidden_seed_is_official_and_bound_by_reference(self):
        legacy, a = self.args("--seed", "hidden:3", "--competition", official_competition(self.tmp))
        f, _ = legacy.build_fixture(a, tasks.view(TT))
        self.assertEqual(f["kind"], "official")
        self.assertEqual(f["seed"]["kind"], "hidden")
        self.assertTrue(f["seed"]["ref"].startswith("hidden-pool/") and f["seed"]["ref"].endswith("/3"), f["seed"])
        self.assertNotIn("value", f["seed"])
        self.assertEqual(f["competition"], "test-official")

    def test_hidden_seed_needs_an_existing_official_competition(self):
        """No official fixture under a made-up competition: no name, an unknown one, an unofficial one or one that
        does not list the task is refused; $EO_COMPETITIONS_DIR/<name> and $EO_COMPETITION are found."""
        tv = tasks.view(TT)
        with mock.patch.dict(os.environ, {"EO_COMPETITION": "", "EO_COMPETITIONS_DIR": str(self.tmp)}):
            for extra in ((), ("--competition", "legacy-duel"),
                          ("--competition", official_competition(self.tmp, cid="friendly", official=False)),
                          ("--competition", official_competition(self.tmp, task=SOLO, cid="other-task"))):
                legacy, a = self.args("--seed", "hidden:3", *extra)
                with self.assertRaises(SystemExit, msg=str(extra)):
                    legacy.build_fixture(a, tv)
            official_competition(self.tmp, cid="season-x")
            legacy, a = self.args("--seed", "hidden:0", "--competition", "season-x")
            self.assertEqual(legacy.build_fixture(a, tv)[0]["competition"], "season-x")
        with mock.patch.dict(os.environ, {"EO_COMPETITION": "season-x", "EO_COMPETITIONS_DIR": str(self.tmp)}):
            legacy, a = self.args("--seed", "hidden:1")
            self.assertEqual(legacy.build_fixture(a, tv)[0]["competition"], "season-x")

    def test_other_numbers_and_unknown_entrants_are_refused(self):
        legacy, a = self.args("--seed", "48213")
        with self.assertRaises(SystemExit):
            legacy.build_fixture(a, tasks.view(TT))
        from framework.run import legacy as lg  # noqa: PLC0415
        b = lg.parse(["--script", "duel", "--task", TT, "--seat", "A=oracle", "--seat", "B=gpt-unknown"])
        with self.assertRaises(SystemExit):
            lg.build_fixture(b, tasks.view(TT))

    def test_level_and_slowdown_are_overrides(self):
        from framework.run import legacy as lg  # noqa: PLC0415
        seed = tasks.view(SOLO).dev_seeds[0]
        a = lg.parse(["--script", "solo", "--task", SOLO,
                      "--seat", "A=oracle", "--seed", str(seed), "--level", "2", "--slowdown", "20"])
        f, _ = lg.build_fixture(a, tasks.view(SOLO))
        self.assertEqual(f["overrides"], {"RCB_LEVEL": "2", "RCB_SLOWDOWN": "20"})


class OfficialSeedGuard(Base):
    """An official run plays a registered hidden seed only: never a dev seed via overrides, never an out-of-range or
    unkeyed resolved seed."""

    def official(self):
        from framework.run import legacy  # noqa: PLC0415
        a = legacy.parse(["--script", "duel", "--task", TT, "--seat", "A=oracle", "--seat", "B=nop", "--seed",
                          "hidden:3", "--competition", official_competition(self.tmp)])
        return legacy.build_fixture(a, tasks.view(TT))[0]

    def test_official_fixture_refuses_seed_overrides(self):
        f = self.official()
        for name in fx.SEED_ENV:
            g = dict(f, overrides={"RCB_LEVEL": "2", name: "1"})
            g.pop("fixture_digest", None)
            self.assertTrue(any("hidden reference only" in p for p in fx.validate(g)), name)
        g = dict(f, overrides={"RCB_LEVEL": "2"})
        g.pop("fixture_digest", None)
        self.assertFalse([p for p in fx.validate(g) if "hidden reference" in p])

    def test_adhoc_fixture_may_override_the_seed(self):          # replay-controller's diagnostic re-runs
        f = self.official()
        g = fx.make(tasks.view(TT), f["seats"], overrides={"DUEL_SEED": "9101"})
        self.assertEqual(fx.validate(g), [])

    def test_resolved_seed_must_be_hidden_and_keyed(self):
        ok = "7" * 32
        self.assertIsNone(runner.official_seed_problem("424242", ok))
        for value, salt in (("1", ok), ("3", ok), ("9101", ok), ("1000002", ok), ("x", ok), ("424242", ""),
                            ("424242", "salt7")):
            self.assertIsNotNone(runner.official_seed_problem(value, salt), (value, salt))
        f = self.official()

        def resolve(stdout):
            def run(cmd, *x, **k):
                return mock.Mock(returncode=0, stdout=stdout, stderr="")
            return run
        r = runner.Runner.__new__(runner.Runner)
        with mock.patch.object(runner.subprocess, "run", resolve("1 " + ok + "\n")):
            with self.assertRaises(runner.RunnerError):
                r._seed_env(f, tasks.view(TT))
        with mock.patch.object(runner.subprocess, "run", resolve("424242 " + ok + "\n")):
            self.assertEqual(r._seed_env(f, tasks.view(TT))["DUEL_SEED"], "424242")

    def test_range_matches_core(self):
        import importlib.util  # noqa: PLC0415
        spec = importlib.util.spec_from_file_location("core_seeds", REPO / "core" / "seeds.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(runner.HIDDEN_SEED_RANGE, mod.SEED_RANGE)


class SealedFixture(Base):
    """`eo run --fixture FILE`: a sealed (official) fixture runs as it is."""

    def test_sealed_official_fixture_runs_as_is(self):
        from framework import cli  # noqa: PLC0415
        from framework.run import legacy  # noqa: PLC0415
        a = legacy.parse(["--script", "duel", "--task", TT, "--seat", "A=oracle", "--seat", "B=nop", "--seed",
                          "hidden:3", "--competition", official_competition(self.tmp)])
        f, ents = legacy.build_fixture(a, tasks.view(TT))
        for ev in ents.values():
            entries.keep(ev, self.tmp / "runs" / "_entries")
        path = self.tmp / "official.json"
        path.write_text(json.dumps(f))
        real = runner.subprocess.run

        def seeds(cmd, *x, **k):                                # the private pool resolves the reference here
            if "seeds.py" in " ".join(map(str, cmd)):
                return mock.Mock(returncode=0, stdout="424242 " + "7" * 32 + "\n", stderr="")
            return real(cmd, *x, **k)
        be = FakeBackend()
        with mock.patch("framework.backends.make", lambda *x, **k: be), \
                mock.patch.object(runner.subprocess, "run", seeds), \
                mock.patch.dict(os.environ, {"EO_OFFICIAL_HOSTS": runner.admission.hostname()}):
            rc = cli.main(["run", "--fixture", str(path), "--runs-dir", str(self.tmp / "runs")])
        self.assertEqual(rc, 0)
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        self.assertEqual(canon.read_json(d / "preflight.json")["mode"], "official")
        self.assertEqual(be.seen_env[0]["DUEL_SEED"], "424242")                # resolved inside the Runner only
        self.assertEqual(canon.read_json(d.parent / "fixture.json")["fixture_digest"], f["fixture_digest"])
        for bad in (["--seed", "1"], ["--grace", "5"], ["--task", TT]):        # sealed: nothing can be changed
            with self.assertRaises(SystemExit):
                cli.main(["run", "--fixture", str(path), "--runs-dir", str(self.tmp / "runs"), *bad])


    def _sealed(self):
        from framework.run import legacy  # noqa: PLC0415
        comp = official_competition(self.tmp)
        a = legacy.parse(["--script", "duel", "--task", TT, "--seat", "A=oracle", "--seat", "B=nop", "--seed",
                          "hidden:3", "--competition", comp])
        f, ents = legacy.build_fixture(a, tasks.view(TT))
        for ev in ents.values():
            entries.keep(ev, self.tmp / "runs" / "_entries")
        path = self.tmp / "official.json"
        path.write_text(json.dumps(f))
        return f, path, comp

    def _run_sealed(self, path, *extra):
        from framework import cli  # noqa: PLC0415
        real = runner.subprocess.run
        seen = []

        def seeds(cmd, *x, **k):
            if "seeds.py" in " ".join(map(str, cmd)):
                return mock.Mock(returncode=0, stdout="424242 " + "7" * 32 + "\n", stderr="")
            return real(cmd, *x, **k)
        init = runner.Runner.__init__

        def spy(self_, backend, *x, options=None, **k):
            seen.append(dict(options or {}))
            init(self_, backend, *x, options=options, **k)
        be = FakeBackend()
        with mock.patch("framework.backends.make", lambda *x, **k: be), \
                mock.patch.object(runner.subprocess, "run", seeds), \
                mock.patch.object(runner.Runner, "__init__", spy), \
                mock.patch.dict(os.environ, {"EO_OFFICIAL_HOSTS": ""}):
            rc = cli.main(["run", "--fixture", str(path), "--runs-dir", str(self.tmp / "runs"), *extra])
        return rc, seen

    def test_sealed_fixture_of_a_competition_away_from_its_state(self):
        """--competition-record: the Runner gets the competition's definition (its brief); --preflight dev: an
        explicit dev-mode check (this host is not on the official roster, so the official check would refuse)."""
        f, path, comp = self._sealed()
        rc, seen = self._run_sealed(path, "--competition-record", comp, "--preflight", "dev")
        self.assertEqual(rc, 0)
        self.assertEqual(seen[0]["competition"]["competition_id"], "test-official")
        self.assertEqual(seen[0]["preflight_mode"], "dev")
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        self.assertEqual(canon.read_json(d / "preflight.json")["mode"], "dev")
        self.assertFalse(canon.read_json(d / "verdict.json")["official"]["eligible"])

    def test_competition_record_must_be_the_fixtures(self):
        from framework import cli  # noqa: PLC0415
        f, path, _ = self._sealed()
        other = official_competition(self.tmp, cid="another-one")
        with self.assertRaises(SystemExit):
            cli.main(["run", "--fixture", str(path), "--runs-dir", str(self.tmp / "runs"),
                      "--competition-record", other])
        unofficial = official_competition(self.tmp, cid="unofficial-one", official=False)
        self.assertEqual(cli._competition_record(unofficial, {"kind": "adhoc"})["competition_id"], "unofficial-one")
        with self.assertRaises(SystemExit):              # an ad-hoc fixture never gets an official competition's brief
            cli._competition_record(other, {"kind": "adhoc"})

    def test_entry_records_outside_players_toml(self):
        """--entry-record: an entrant players.toml does not list resolves from the Runner's Entry store."""
        from framework import cli  # noqa: PLC0415
        p = next(r for r in entries.roster() if r["id"] == "nop")
        rec = entries.from_record(entries.record_of(dict(p, id="nop-renamed"))).record
        (self.tmp / "recs").mkdir()
        (self.tmp / "recs" / "nop-renamed.json").write_text(json.dumps(rec))
        with mock.patch.dict(os.environ, {"EO_RUNS_DIR": str(self.tmp / "runs")}):
            kept = cli._keep_entry_records([str(self.tmp / "recs")])
            ev = entries.resolve({"entry": "nop-renamed@v1", "entry_digest": rec["entry_digest"]},
                                 self.tmp / "runs" / "_entries")
        self.assertEqual(len(kept), 1)
        self.assertEqual(ev.entry_id, "nop-renamed@v1")
        with self.assertRaises(KeyError):                # without the record it is unknown
            entries.resolve("nop-renamed@v1")
        bad = dict(rec, display_name="changed")          # a record whose content no longer matches its digest
        (self.tmp / "recs" / "nop-renamed.json").write_text(json.dumps(bad))
        with self.assertRaises(SystemExit):
            cli._keep_entry_records([str(self.tmp / "recs")])


class Cli(unittest.TestCase):
    def test_entry_assignment(self):
        from framework import cli  # noqa: PLC0415
        team = tasks.view(TEAM)
        one = cli._assign(team, ["oracle"], entries)
        self.assertEqual({s: e.entry_id for s, e in one.items()}, {s: "oracle@v1" for s in team.seats})
        by_side = cli._assign(team, ["oracle", "nop"], entries)
        self.assertEqual([by_side[s].entry_id for s in team.seats],
                         ["oracle@v1" if team.sides[s] == "A" else "nop@v1" for s in team.seats])
        b = [s for s in team.seats if team.sides[s] == "B"]
        named = cli._assign(team, ["A=nop", "B1=oracle"] + [f"{s}=nop" for s in b[1:]], entries)
        self.assertEqual([named[s].entry_id for s in team.seats],
                         ["oracle@v1" if s == "B1" else "nop@v1" for s in team.seats])
        with self.assertRaises(SystemExit):
            cli._assign(team, ["oracle", "nop", "oracle"], entries)


class SpecSchemas(Base):
    """The records validate against the fwspec schemas (when $EO_FWSPEC_DIR names the spec and jsonschema is here)."""

    def test_records_validate(self):
        spec = os.environ.get("EO_FWSPEC_DIR")
        try:
            import jsonschema  # noqa: F401,PLC0415
            import yaml  # noqa: F401,PLC0415
        except ImportError:
            self.skipTest("jsonschema / PyYAML not installed")
        if not spec:
            self.skipTest("EO_FWSPEC_DIR not set")
        from framework.run import spec_check  # noqa: PLC0415
        tv, f = self.fixture()
        runner.Runner(FakeBackend(), runs_dir=self.tmp / "runs", log=lambda *a: None).run(f)
        res = spec_check.check_run_dir(self.tmp / "runs" / f["fixture_id"] / "run-1", Path(spec))
        bad = {k: [e for e in v if not e.startswith("delivered/timing")] for k, v in res.items()}
        self.assertEqual({k: v for k, v in bad.items() if v}, {})


class Admission(unittest.TestCase):
    def test_load_gpu_roster(self):
        from framework.run import admission  # noqa: PLC0415
        with mock.patch.dict(os.environ, {"EO_MAX_LOAD": "40"}):
            self.assertEqual(admission.admit(load=12.0, procs={}, host="h", roster=set())["decision"], "admit")
            self.assertEqual(admission.admit(load=55.0, procs={}, host="h", roster=set())["decision"], "defer")
            busy = admission.admit(gpus=["0"], load=1.0, procs={"0": [4242]}, host="h", roster=set())
            self.assertEqual((busy["decision"], busy["gpu_busy"]), ("defer", True))
            self.assertEqual(admission.admit(official=True, load=1.0, procs={}, host="h", roster={"g"})["decision"],
                             "refuse")
            self.assertEqual(admission.admit(official=True, load=1.0, procs={}, host="g", roster={"g"})["decision"],
                             "admit")

    def test_a_match_elsewhere_is_not_held_by_this_hosts_load(self):
        """A scheduler's node (or a remote site) runs the match: this host's load and GPUs are recorded, not checked;
        the roster still binds official runs."""
        from framework.run import admission  # noqa: PLC0415
        with mock.patch.dict(os.environ, {"EO_MAX_LOAD": "40"}):
            a = admission.admit(gpus=["0"], load=70.0, procs={"0": [4242]}, host="h", roster=set(),
                                executes_here=False)
            self.assertEqual((a["decision"], a["load_1m"], a["load_checked"], a["gpu_busy"]), ("admit", 70.0, False,
                                                                                               False))
            here = admission.admit(load=70.0, procs={}, host="h", roster=set())
            self.assertEqual((here["decision"], here["load_checked"]), ("defer", True))
            self.assertEqual(admission.admit(official=True, load=70.0, procs={}, host="h", roster={"g"},
                                             executes_here=False)["decision"], "refuse")


class AdmissionInTheRunner(Base):
    """The Runner asks the backend where the match runs: a loaded submit host refuses a match it would run itself,
    and lets a scheduler's match go."""

    def run_at_load(self, backend):
        tv, f = self.fixture()
        os.environ["EO_MAX_LOAD"] = "40"
        try:
            with mock.patch.object(runner.admission.os, "getloadavg", return_value=(70.0, 70.0, 70.0)):
                runs = runner.Runner(backend, runs_dir=self.tmp / "runs", refused_wait_s=0, max_refusals=0,
                                     log=lambda *a: None).run(f)
        finally:
            os.environ["EO_MAX_LOAD"] = "1000000"
        return runs, canon.read_json(self.tmp / "runs" / f["fixture_id"] / "run-1" / "admission.json")

    def test_local_backend_is_refused_at_load(self):
        be = FakeBackend()
        runs, adm = self.run_at_load(be)
        self.assertEqual(runs[0]["state"], "refused")
        self.assertEqual((adm["decision"], adm["load_checked"]), ("defer", True))
        self.assertNotIn("provision", [c[0] for c in be.calls])

    def test_scheduler_backend_runs_at_load(self):
        class Elsewhere(FakeBackend):
            def executes_here(self):
                return False
        runs, adm = self.run_at_load(Elsewhere())
        self.assertEqual(runs[0]["state"], "judged")
        self.assertEqual((adm["decision"], adm["load_1m"], adm["executes_here"]), ("admit", 70.0, False))


class LegacyMapping(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(judging.CLASS["infrastructure"], "platform")
        self.assertEqual(judging.CLASS["external_provider"], "external")
        self.assertIsNone(judging.CLASS["none"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
