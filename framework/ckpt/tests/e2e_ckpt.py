#!/usr/bin/env python3
"""Controller snapshots end to end on a real backend, without a model: the reference player on every seat, and while
the match runs a stand-in for an agent's deploys in seat A (no agent: the test writes into the seat from outside):

    t+20 s   a program file and a weights file (policy.npz, 3 MiB)   -> a `files` snapshot, the weights stored
    t+45 s   the program changed; compose: started as a new process   -> `files` (and `proc`) snapshots
    t+32 s   plan.json (a file a program reads)                       -> a `config` snapshot
    t+70 s   a second weights file larger than what is left of the quota (the test sets 8 MiB) -> recorded over_quota
    t+100 s  plan.json edited, no program change                       -> a `config` snapshot (a new controller version)

Checks after the Run: snapshots at the start, at every deploy and at the end in each seat; the weights blob in the
store; the over-quota file recorded (path, size), not stored; every world deploy row linked to a snapshot; nothing of
controllers/ in the sealed evidence; the Run valid.

    python3 framework/ckpt/tests/e2e_ckpt.py --task drone-duel-engineer --backend compose --runs DIR
    python3 framework/ckpt/tests/e2e_ckpt.py --task ... --backend apptainer --scheduler slurm --site SITE.toml --runs DIR
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import make  # noqa: E402
from framework.ckpt import link  # noqa: E402
from framework.run import canon, entries, fixture as fx, runner, tasks  # noqa: E402

PROG_V1 = "# a stand-in controller (e2e_ckpt)\nimport time\nwhile True:\n    time.sleep(5)\n"
PROG_V2 = PROG_V1.replace("time.sleep(5)", "time.sleep(7)  # v2")


def seat_writer(backend, h, seat: str):
    """write(rel, bytes) into the seat's /app/output from outside, and start(cmd) a process in it (None: cannot)."""
    if backend.kind in ("compose", "harbor"):
        cid = h.p.cid(h.seat_svc[seat])

        def write(rel, data):
            subprocess.run(["docker", "exec", "-i", "-u", "0", cid, "sh", "-c",
                            f"mkdir -p /app/output && cat > /app/output/{rel} && chmod 666 /app/output/{rel}"],
                           input=data, check=True, timeout=120)

        def start(cmd):
            subprocess.run(["docker", "exec", "-d", cid, "sh", "-c", cmd], check=True, timeout=60)
        return write, start

    def write(rel, data):
        backend.tr.write(f"{h.rdir}/seats/{seat}/fs/app/output/{rel}", data, mode="644")
    return write, None


def deploys(backend, h, log):
    write, start = seat_writer(backend, h, "A")
    t0 = time.time()

    def at(s):
        time.sleep(max(0.0, t0 + s - time.time()))
    try:
        at(20)
        write("standin_ctl.py", PROG_V1.encode())
        write("policy.npz", os.urandom(3 << 20))
        log("deploy 1: standin_ctl.py v1 + policy.npz")
        at(32)
        write("plan.json", b'{"pitch": 0.3}')
        log("config 1: plan.json")
        at(45)
        write("standin_ctl.py", PROG_V2.encode())
        if start:
            start("cd /app/output && setsid nohup python3 /app/output/standin_ctl.py > /dev/null 2>&1 &")
        log("deploy 2: standin_ctl.py v2" + (" started" if start else ""))
        at(70)
        write("big_policy.pt", os.urandom(6 << 20))
        log("deploy 3: big_policy.pt (over the quota)")
        at(100)
        write("plan.json", b'{"pitch": 0.45}')
        log("config 2: plan.json edited (no program change)")
    except Exception as e:  # noqa: BLE001
        log(f"deploys failed: {e}")


def check(rd: Path, store: Path, backend_kind: str) -> list:
    bad = []
    ctl = rd / "controllers"
    summ = canon.read_json(ctl / "summary.json") or {}
    ev = canon.read_json(rd / "evidence.json") or {}
    if any("controllers/" in str(i.get("path") or i.get("name") or "") for i in ev.get("items") or []):
        bad.append("controllers/ in the sealed evidence")
    for s, v in (summ.get("seats") or {}).items():
        rows = link.rows_of(ctl / s)
        whys = [w for r in rows for w in r["why"]]
        if "start" not in whys or "end" not in whys:
            bad.append(f"{s}: no start / end snapshot ({whys})")
        if s == "A":
            if whys.count("files") + whys.count("weights") < 2:
                bad.append(f"A: fewer than 2 deploy snapshots ({whys})")
            if whys.count("config") < 2:
                bad.append(f"A: the plan.json edits were not `config` snapshots ({whys})")
            ran = any("standin_ctl.py" in " ".join(p.get("argv") or []) for r in rows for p in r.get("procs") or [])
            if backend_kind != "apptainer" and not ran:      # its own `proc` row, or the `files` row of the same poll
                bad.append(f"A: the stand-in's new process is in no snapshot ({whys})")
            last = link.manifest(ctl / s, rows[-1]["n"]) or {}
            pol = (last.get("files") or {}).get("/app/output/policy.npz")
            if not pol or not (store / "weights" / pol[0][:2] / pol[0]).is_file():
                bad.append("A: policy.npz not in the weights store")
            if "/app/output/big_policy.pt" not in (last.get("unstored") or {}):
                bad.append("A: big_policy.pt not recorded as over the quota")
        dl = [d for d in (canon.read_json(ctl / "deploys.json") or {}).get("deploys") or [] if d["seat"] == s]
        if any(d.get("snapshot") is None for d in dl):
            bad.append(f"{s}: a deploy row without a snapshot")
        print(f"seat {s}: {len(rows)} snapshots, why {whys}, versions {v.get('versions')}, deploys "
              f"{[(d['deploy_n'], d.get('snapshot'), d.get('by')) for d in dl]}, weights {v.get('weights')}, "
              f"over_quota {v.get('over_quota')}")
    if not summ.get("seats"):
        bad.append("no controller snapshots")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--backend", default="compose", choices=("compose", "apptainer", "harbor"))
    ap.add_argument("--scheduler", default=None)
    ap.add_argument("--site", default=None)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--entry", default="oracle")
    ap.add_argument("--level", default=None)
    ap.add_argument("--grace", type=float, default=20)
    ap.add_argument("--wall-cap", type=float, default=None)
    a = ap.parse_args(argv)
    os.environ["EO_RUNS_DIR"] = str(Path(a.runs).resolve())
    runner.stop_on_signals()                   # SIGTERM / SIGINT: the Run in flight is cleaned up and sealed
    os.environ.setdefault("EO_CKPT_WEIGHTS_QUOTA", "8MiB")
    tv = tasks.resolve(a.task)
    ents = {s: entries.resolve(a.entry) for s in tv.seats}
    for ev in ents.values():
        entries.keep(ev, runner.runs_root() / "_entries")
    over = {"RCB_LEVEL": a.level} if a.level else None
    fixture = fx.make(tv, ents, seed=a.seed, created_by="cli", overrides=over)
    if a.backend == "apptainer":
        b = make("apptainer", site=a.site, scheduler=a.scheduler)
    else:
        b = make(a.backend)
    opts = {"grace_s": a.grace}
    if a.wall_cap:
        opts["wall_cap_s"] = a.wall_cap
    r = runner.Runner(b, options=opts)
    log = lambda *x: print("[e2e]", *x, flush=True)  # noqa: E731

    def running(backend, h):
        threading.Thread(target=deploys, args=(backend, h, log), daemon=True).start()
    recs = r.run(fixture, hooks={"running": running})
    rec = recs[-1]
    rd = runner.runs_root() / rec["fixture"]["id"] / f"run-{rec['attempt']}"
    print(f"run {rec['run_id']}: {rec['state']} valid={rec['outcome']['valid']}  {rd}")
    bad = check(rd, runner.runs_root() / "_controllers", a.backend)
    if not rec["outcome"]["valid"]:
        bad.append("the Run is not valid")
    print(json.dumps({"ok": not bad, "problems": bad, "run_dir": str(rd)}, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
