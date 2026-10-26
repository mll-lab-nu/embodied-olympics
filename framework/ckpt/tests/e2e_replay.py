#!/usr/bin/env python3
"""Controller replay end to end without a model (framework/ckpt/replay.py):

  1. a match whose seat A is a stand-in for an agent (the built-in nop opens its session; from outside the test then
     deploys the task's reference player into /app/output/bot, runs it from there, and writes a weights file), seat
     B the reference player; the controller snapshots are taken as for any seat (compose: the stand-in needs
     `docker exec` to start its program)
  2. the playable check of A's default target on BACKEND (its last deploy row's process, the final files): a clean
     seat, the files restored, that process started -> playable yes
  3. the playable check of A's first snapshot (before anything was deployed: nothing to start) -> playable no
  4. eo replay-controller: A's last snapshot vs the reference player on SEEDS in parallel -> metrics.json

    python3 framework/ckpt/tests/e2e_replay.py --task drone-duel-engineer --runs DIR [--backend compose|apptainer
        --site SITE --scheduler slurm] [--from-run RUN_DIR]   (--from-run: skip step 1, replay that Run's A)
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
from framework.ckpt import replay  # noqa: E402
from framework.run import entries, fixture as fx, runner, tasks  # noqa: E402


def standin(backend, h, task, log):
    """The agent's deploy, from outside: the reference player copied into /app/output/bot and started there."""
    cid = h.p.cid(h.seat_svc["A"])
    sol = Path(task.path) / "solution"
    time.sleep(10)
    subprocess.run(["docker", "exec", "-u", "0", cid, "sh", "-c", "mkdir -p /app/output/bot"], check=True)
    subprocess.run(["docker", "cp", f"{sol}/.", f"{cid}:/app/output/bot"], check=True)
    subprocess.run(["docker", "exec", "-u", "0", cid, "sh", "-c",
                    "rm -f /app/output/bot/solve.sh; cp -r /app/output/bot/skill/. /app/output/skill/ 2>/dev/null || "
                    "(mkdir -p /app/output/skill && cp -r /app/output/bot/skill/. /app/output/skill/); "
                    "head -c 300000 /dev/urandom > /app/output/bot/policy.npz; chmod -R a+rwX /app/output"],
                   check=True)
    subprocess.run(["docker", "exec", "-d", "-w", "/app/output/bot", cid, "sh", "-c",
                    "setsid nohup python3 oracle_play.py > /app/output/bot/play.log 2>&1 < /dev/null &"], check=True)
    log("stand-in: the reference player deployed into /app/output/bot and started")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--backend", default="compose", choices=("compose", "apptainer"))
    ap.add_argument("--site", default=None)
    ap.add_argument("--scheduler", default=None)
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--from-run", default=None)
    a = ap.parse_args(argv)
    os.environ["EO_RUNS_DIR"] = str(Path(a.runs).resolve())
    runner.stop_on_signals()                   # SIGTERM / SIGINT: the Run in flight is cleaned up and sealed
    log = lambda *x: print("[e2e-replay]", *x, flush=True)  # noqa: E731
    tv = tasks.resolve(a.task)
    bad = []
    if a.from_run:
        rd = Path(a.from_run)
    else:
        ents = {"A": entries.resolve("nop"), "B": entries.resolve("oracle")}
        for ev in ents.values():
            entries.keep(ev, runner.runs_root() / "_entries")
        fixture = fx.make(tv, ents, created_by="cli", rerun={"max_runs": 1, "on_faults": ["platform"]})
        r = runner.Runner(make("compose"), options={"grace_s": 20})
        recs = r.run(fixture, hooks={"running": lambda b, h: threading.Thread(
            target=standin, args=(b, h, tv, log), daemon=True).start()})
        rec = recs[-1]
        rd = runner.runs_root() / rec["fixture"]["id"] / f"run-{rec['attempt']}"
        log(f"source match {rec['run_id']}: {rec['state']} valid={rec['outcome']['valid']} {rd}")
    kw = {"backend": a.backend, "site": a.site, "scheduler": a.scheduler}
    last = replay.playable(rd, "A", log=log, **kw)
    log(f"playable (default: deploy {last.get('deploy')}, snapshot {last['snapshot']}, {last.get('files')} files): "
        f"{last['playable']} {last['match'].get('applied')} applied, "
        f"{last['match'].get('observations')} observations; launch {last['launch']}")
    if last["playable"] != "yes":
        bad.append(f"the last snapshot is not playable: {last.get('why_not')}")
    first = replay.playable(rd, "A", snapshot=1, log=log, **kw)
    log(f"playable (snapshot 1): {first['playable']} {first.get('reason')} ({first.get('why_not')})")
    if first["playable"] != "no" or first.get("reason") != "no_process":
        bad.append(f"snapshot 1 (nothing deployed): playable {first['playable']}, reason {first.get('reason')}")
    seeds = [int(x) for x in a.seeds.split(",")]
    res = replay.run_matches(rd, "A", seeds=seeds, parallel=len(seeds), log=log, vs="oracle", **kw)
    log(f"replay vs oracle on {seeds}: {json.dumps(res['pooled'])}")
    if res["pooled"]["matches"] != len(seeds):
        bad.append(f"replay matches: {res['matches']}")
    print(json.dumps({"ok": not bad, "problems": bad, "run_dir": str(rd)}, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
