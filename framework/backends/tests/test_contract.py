#!/usr/bin/env python3
"""The backend contract tests (a new backend passes the same multi-seat isolation, resource pool, network,
barrier, legal full load, event, collection and failure cleanup tests): the same checks on every backend, on real containers, with a short two-seat turn-based duel
($EO_CONTRACT_TASK, else the first one among the generated example tasks: about a minute) played by the reference
player in both seats. Needs docker; HarborBackend also needs the pinned fork ($HARBOR). They start real containers,
so they run only when EO_CONTRACT_BACKENDS names the backends (CI's unit job skips them).

    EO_CONTRACT_BACKENDS=compose,harbor HARBOR=<the pinned fork> python3 framework/backends/tests/test_contract.py
        [--spec FWSPEC_DIR]          also validate every record against the spec's schemas
    EO_CONTRACT_BACKENDS=apptainer EO_APPTAINER_SITE=<site file> [EO_CONTRACT_SCHEDULER=local|slurm] python3 ...
                                     ApptainerBackend on a site (a local site: this machine's apptainer)

Per backend:
  match       a normal match: the Run is judged valid; the multi-seat isolation probe passes from inside every seat
              (no other seat resolves, the world answers, no internet); seat networks are internal and the install
              egress is gone; the barrier opened t0 for both seats (source barrier, both arrived); each seat's
              containers share one cpuset, disjoint from the other seat's and the world's (or the backend says it
              cannot pin and the dev-mode check records the waiver); the evidence is complete (world report,
              episode, replay check, both gateway logs, platform events, delivered resources, fingerprint) and
              verifies; harness exits are events and the Run's sessions; nothing of the project is left; the pool
              reservation is released
  fault       the world killed one second into run 1: run 1 void (platform), run 2 of the same fixture with the same
              seed valid; both cleaned up
  refusal     an official-mode fixture on an uncertified backend is refused before anything starts
  cleanup     a provisioning failure (compose: a carry-in snapshot whose content does not match its digest, found
              after the stack is up; harbor, apptainer: an entry whose agent class does not exist) leaves no container, no
              network and no reservation, and the Run is aborted, judged void (platform) and rerun
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import docker as dk, make  # noqa: E402
from framework.run import alloc, canon, carry, entries, evidence, fixture as fx, record, runner, tasks  # noqa: E402

SPEC = None


def ensure_task():
    """The contract task: $EO_CONTRACT_TASK, else the first turn-based duel (the generated example tasks first;
    `tools/generate.py` writes them when none is there)."""
    from framework.run.tests import shapes  # noqa: PLC0415
    name = os.environ.get("EO_CONTRACT_TASK")
    if not name:
        try:
            name = shapes.turn_duel()
        except LookupError:
            subprocess.run([sys.executable, str(REPO / "tools" / "generate.py")], check=True, cwd=REPO,
                           capture_output=True)
            shapes._views.cache_clear()
            shapes.turn_duel.cache_clear()
            name = shapes.turn_duel()
    return tasks.resolve(name)


def new_runner(kind: str, runs: Path, **opts):
    if kind == "apptainer":            # the site file and scheduler: $EO_APPTAINER_SITE, $EO_CONTRACT_SCHEDULER
        be = make("apptainer", log=lambda *a: None, scheduler=os.environ.get("EO_CONTRACT_SCHEDULER") or None)
    else:
        be = make("compose", log=lambda *a: None) if kind == "compose" else make("harbor", log=lambda *a: None)
    wait = float(os.environ.get("EO_CONTRACT_WAIT_S", 60))      # a busy host: wait for room (refusals are free)
    return be, runner.Runner(be, runs_dir=runs, refused_wait_s=wait, max_refusals=30 if wait else 0,
                             log=lambda *a: None, options={"grace_s": 3, "probe_isolation": True, **opts})


def ran(out: list) -> list:
    """The executed Runs (a busy host refuses first; refused Runs are retried and not counted)."""
    return [x for x in out if x["state"] != "refused"]


def leftovers(run_dir: Path) -> list:
    d = canon.read_json(run_dir / "platform" / "delivered.json", {}) or {}
    return d.get("leftovers") or []


def ledger_has(key: str) -> bool:
    with alloc.PA.Ledger() as L:
        return key in L.data


def check_spec(run_dir: Path):
    if not SPEC:
        return
    try:
        import jsonschema  # noqa: F401,PLC0415
        import yaml  # noqa: F401,PLC0415
    except ImportError:
        print("     (spec check skipped: PyYAML / jsonschema not installed for this python)", flush=True)
        return
    from framework.run import spec_check  # noqa: PLC0415
    res = spec_check.check_run_dir(run_dir, Path(SPEC))
    known = ("delivered/timing",)                        # the spec's timing fields are numbers; a turn-based world
    bad = {k: [e for e in v if not e.startswith(known)] for k, v in res.items()}   # has none (reported upstream)
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, bad


def test_match(kind: str, runs: Path):
    tv = ensure_task()
    be, r = new_runner(kind, runs)
    f = fx.make(tv, {s: entries.resolve("oracle") for s in tv.seats})
    out = ran(r.run(f))
    assert len(out) == 1 and out[0]["outcome"]["valid"], [x["outcome"] for x in out]
    rd = runs / f["fixture_id"] / f"run-{out[0]['attempt']}"
    rec = out[0]
    assert record.validate(rec) == [], record.validate(rec)
    iso = canon.read_json(rd / "platform" / "isolation.json")
    assert iso and all(v.get("ok") for v in iso.values()), iso                     # multi-seat isolation, network
    for s, d in rec["delivered"]["seats"].items():
        assert d["network"].startswith("isolated"), (s, d)
        assert "egress" not in d["network"], (s, d)
    assert rec["delivered"]["timing"]["t0_source"] == "barrier", rec["delivered"]["timing"]   # barrier
    assert all(rec["sessions"][s]["arrived"] for s in tv.seats), rec["sessions"]
    sets = {s: set(alloc.parse(d["cpuset"])) for s, d in rec["delivered"]["seats"].items()}    # resource pool
    world = set(alloc.parse(rec["delivered"]["world"]["cpuset"]))
    pre = canon.read_json(rd / "preflight.json")
    if all(sets.values()):
        a, b = list(sets.values())[:2]
        assert not (a & b) and not (a & world) and not (b & world), (sets, world)
        full = canon.read_json(rd / "platform" / "delivered.json")
        for s, d in full["seats"].items():                          # every container of a seat on the seat's set
            for c in (d.get("containers") or {}).values():
                assert set(alloc.parse(c.get("cpuset") or "")) == sets[s], (s, d)
    else:
        assert any(c["name"] == "seat_cpuset" and c.get("waived") for c in pre["checks"]), pre["checks"]
    ev = canon.read_json(rd / "evidence.json")
    names = {i["name"] for i in ev["items"]}
    for need in ("world_report", "episode", "replay_check", "gateway.A", "gateway.B", "platform_events",
                 "delivered", "fingerprint"):
        assert need in names, (need, sorted(names)[:40])                            # collect
    assert evidence.verify(rd) == []
    assert all(len(rec["sessions"][s]["harness_exits"]) >= 1 for s in tv.seats), rec["sessions"]
    assert leftovers(rd) == [], leftovers(rd)                                        # cleanup
    assert not ledger_has(runner.ids.slug(rec["run_id"]))
    check_spec(rd)
    return f"valid, winner {canon.read_json(rd / 'verdict.json')['winner']}"


def test_fault(kind: str, runs: Path):
    tv = ensure_task()
    be, r = new_runner(kind, runs)
    f = fx.make(tv, {s: entries.resolve("oracle") for s in tv.seats}, rerun={"max_runs": 2, "on_faults": ["platform",
                                                                                                         "undetermined"]})
    seen = []
    orig = be.provision

    def spy(plan):
        seen.append(dict(plan.world_env))
        return orig(plan)
    be.provision = spy
    out = ran(r.run(f, inject=[{"fault": "kill_world", "after_s": 1.0, "attempts": [1]}]))
    assert [x["outcome"]["valid"] for x in out] == [False, True], [x["outcome"] for x in out]
    v1 = canon.read_json(runs / f["fixture_id"] / f"run-{out[0]['attempt']}" / "verdict.json")
    assert v1["faults"] and v1["faults"][0]["class"] in ("platform", "undetermined"), v1["faults"]
    assert out[1]["rerun_of"] == out[0]["run_id"], out[1]
    assert seen[0]["DUEL_SEED"] == seen[1]["DUEL_SEED"] == str(f["seed"]["value"]), seen    # the same seed
    for x in out:
        assert leftovers(runs / f["fixture_id"] / f"run-{x['attempt']}") == []
    return f"run-1 void ({v1['faults'][0]['class']}:{v1['faults'][0]['code']}), run-2 valid, seed {f['seed']['value']}"


def test_refusal(kind: str, runs: Path):
    tv = ensure_task()
    be, r = new_runner(kind, runs, preflight_mode="official")
    f = fx.make(tv, {s: entries.resolve("oracle") for s in tv.seats}, rerun={"max_runs": 1, "on_faults": ["platform"]})
    r.max_refusals = 0                                  # the refusal is the point here: no waiting
    out = r.run(f)
    assert out and out[0]["state"] == "refused", [x["state"] for x in out]
    pre = canon.read_json(runs / f["fixture_id"] / "run-1" / "preflight.json")
    bad = [c["name"] for c in pre["checks"] if not c["ok"]]
    assert "backend_certified" in bad, bad
    assert not ledger_has(runner.ids.slug(out[0]["run_id"]))
    return f"refused: {bad}"


def test_cleanup(kind: str, runs: Path):
    tv = ensure_task()
    be, r = new_runner(kind, runs)
    if kind == "compose":
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        store = carry.SnapshotStore(runs / "_snapshots")
        fake = "sha256:" + "0" * 64                     # a snapshot whose content is not its digest
        store.root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(store.tar(fake), "w") as t:
            ti = tarfile.TarInfo("app/output/x.txt")
            data = b"not the recorded state"
            ti.size = len(data)
            import io  # noqa: PLC0415
            t.addfile(ti, io.BytesIO(data))
        canon.write_json(store.meta_path(fake), {"format": carry.FORMAT, "digest": fake,
                                                 "produced_by": [], "advanceable_from": ["X/run-1"]})
        tv.continuity = ("fresh", "persistent")     # a persistent line of this task (the Task may fix fresh)
        f = fx.make(tv, ents, continuity="persistent", rerun={"max_runs": 1, "on_faults": ["platform"]},
                    carry_in={s: {"line": f"L-{s}", "position": 2, "of": 2, "snapshot": fake, "from_run": "X/run-1"}
                              for s in tv.seats})
        real = tasks.resolve
        tasks.resolve = lambda ref: tv if str(ref).split("@", 1)[0] == tv.key else real(ref)
    else:                              # harbor, apptainer: an entry whose adapter class does not exist (its harness
        rec = dict(entries.resolve("oracle").record)          # install fails while the Run is provisioned)
        rec["harness"] = dict(rec["harness"], adapter={"ref": "players.harnesses.nowhere:Nothing",
                                                       "digest": canon.digest("nothing")}, name="broken")
        rec["kind"] = "agent"
        rec["model"] = {"id": "none", "provider": "none", "route": {"gateway_route": "none", "deployment": None,
                                                                   "failover": "none"}, "params": {},
                        "provider_memory": "off"}
        rec.pop("entry_digest", None)
        p = runs / "broken_entry.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec))
        ev = entries.resolve(str(p))
        entries.keep(ev, runs / "_entries")
        f = fx.make(tv, {tv.seats[0]: ev, tv.seats[1]: entries.resolve("oracle")},
                    rerun={"max_runs": 1, "on_faults": ["platform", "undetermined"]})
    try:
        out = ran(r.run(f))
    finally:
        if kind == "compose":
            tasks.resolve = real
    assert out and not out[-1]["outcome"]["valid"], [x["outcome"] for x in out]
    rd = runs / f["fixture_id"] / f"run-{out[-1]['attempt']}"
    st = out[0]["state"]
    assert st in ("judged",), st
    v = canon.read_json(rd / "verdict.json")
    assert v["faults"] and v["faults"][0]["class"] in ("platform", "undetermined"), v["faults"]
    left = leftovers(rd) if (rd / "platform" / "delivered.json").is_file() else []
    assert left == [], left
    assert not ledger_has(runner.ids.slug(out[0]["run_id"]))
    if kind == "compose":                               # nothing of the project is left, by its label
        from framework.backends.compose import project_name  # noqa: PLC0415
        proj = project_name(out[0]["run_id"])
        assert not dk.project_containers(proj) and not dk.project_networks(proj), proj
    return f"{out[0]['state']}, cleaned ({v['faults'][0]['class']}:{v['faults'][0]['code']})"


TESTS = {"match": test_match, "fault": test_fault, "refusal": test_refusal, "cleanup": test_cleanup}


def main(argv=None) -> int:
    global SPEC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default=os.environ.get("EO_FWSPEC_DIR"))
    ap.add_argument("--only", default="", help="comma-separated tests (match,fault,refusal,cleanup)")
    a = ap.parse_args(argv)
    SPEC = a.spec
    if not os.environ.get("EO_CONTRACT_BACKENDS"):
        print("SKIP: the backend contract tests start real containers; set EO_CONTRACT_BACKENDS=compose,harbor")
        return 0
    if not shutil.which("docker"):
        print("SKIP: no docker")
        return 0
    kinds = [k for k in os.environ["EO_CONTRACT_BACKENDS"].split(",") if k]
    runner.stop_on_signals()                   # SIGTERM / SIGINT: the Run in flight is cleaned up and sealed
    bad = n = 0
    for kind in kinds:
        runs = Path(tempfile.mkdtemp(prefix=f"eo-contract-{kind}-"))
        for name, fn in TESTS.items():
            if a.only and name not in a.only.split(","):
                continue
            n += 1
            try:
                print(f"ok   {kind:8} {name:8} {fn(kind, runs)}", flush=True)
            except Exception:  # noqa: BLE001
                bad += 1
                print(f"FAIL {kind:8} {name:8}\n{traceback.format_exc()}", flush=True)
        print(f"     {kind}: runs under {runs}")
    print(f"{n - bad}/{n} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
