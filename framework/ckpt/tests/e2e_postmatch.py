#!/usr/bin/env python3
"""The post-match step end to end without a model (framework/ckpt/postmatch.py, core 0.4.9), on any backend:

  1. a match whose seat A is a stand-in for an agent, seat B the reference player. The stand-in is a built-in
     controller entry (framework/ckpt/replay.py) made from a synthetic snapshot: inside the seat it deploys the
     task's reference player into /app/output/bot and starts it there (its own session), and a watcher reads
     `game status` during the match (no `post_match`) and after the final whistle (the request), saves what it saw in
     /app/output/standin/seen.json and writes controller.toml as the request asks. Nothing runs from outside the seat,
     so the same test runs on compose and on apptainer (Slurm)
  2. the post-match check of A: the submission (written post_match), its playable check in a clean seat -> playable
     yes, no fallback
  3. the same with a broken controller.toml (an entry that does not exist) -> not playable; the fallback (the last
     deploy's program) playable yes, recorded
  The match's verdict.json is the same before and after the checks.

    python3 framework/ckpt/tests/e2e_postmatch.py --task drone-duel-engineer --runs DIR
        [--backend compose|apptainer --site SITE_FILE --scheduler slurm|local] [--from-run RUN_DIR]
    (--from-run: skip step 1, check that Run's seat A again)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import make  # noqa: E402
from framework.ckpt import postmatch, replay  # noqa: E402
from framework.run import canon, entries, fixture as fx, runner, tasks  # noqa: E402

TOML = ('entry = "python3 oracle_play.py"\ncwd = "/app/output/late_bot"\n'
        'deps = ["/app/output/late_bot/oracle_play.py"]\n')
LATE_S = 45     # pmpilot 10-25: an agent copied its program into a new directory in the window and named the copy; the
                # stand-in does the same 45 s after the whistle (after the world's grading, ~30 s): the check needs the
                # files written in the window in the last snapshot

STANDIN = textwrap.dedent('''
    import subprocess, time
    def detached(cmd, cwd, log):
        subprocess.Popen(["setsid", "nohup", "sh", "-c", cmd], cwd=cwd, stdout=open(log, "w"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    detached("python3 /app/output/standin/watch.py", "/app/output/standin", "/app/output/standin/watch.log")
    time.sleep(5)
    detached("python3 oracle_play.py", "/app/output/bot", "/app/output/bot/play.log")
    while True:
        time.sleep(60)
''')

WATCH = textwrap.dedent('''
    import json, subprocess, time
    TOML = %r
    def status():
        try:
            r = subprocess.run(["game", "status"], capture_output=True, text=True, timeout=120)
            return json.loads(r.stdout[r.stdout.find("{"):])
        except Exception:
            return {}
    seen = {"during": None}
    while True:
        st = status()
        if st.get("phase") == "over" or st.get("done"):
            break
        if st.get("phase") in ("running", "review") and seen["during"] is None:
            seen["during"] = "post_match" in st
        time.sleep(3)
    seen["after"] = st.get("post_match")
    json.dump(seen, open("/app/output/standin/seen.json", "w"))
    time.sleep(%d)
    import shutil
    shutil.copytree("/app/output/bot", "/app/output/late_bot")
    open("/app/output/controller.toml", "w").write(TOML)
''') % (TOML, LATE_S)


def standin_entry(tv, root: Path):
    """The stand-in as a controller entry: a synthetic Run whose seat A has one snapshot holding the reference
    player's files under /app/output/bot (its skill also under /app/output/skill), the stand-in and its watcher, and
    the stand-in's process (the replay starts the recorded process)."""
    rd = root / "_standin" / "run-1"
    shutil.rmtree(rd.parent, ignore_errors=True)
    seat = rd / "controllers" / "A"
    seat.mkdir(parents=True)
    store = root / "_controllers"
    canon.write_json(rd / "controllers" / "summary.json", {"store": str(store), "seats": {"A": {}}})
    files = {}

    def put(path: str, data: bytes, mode=0o644):
        sha = hashlib.sha256(data).hexdigest()
        f = store / "blobs" / sha[:2] / sha
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        files[path] = [sha, len(data), mode, "small"]
    sol = Path(tv.path) / "solution"
    for f in sorted(p for p in sol.rglob("*") if p.is_file() and p.name != "solve.sh" and "__pycache__" not in p.parts):
        rel = f.relative_to(sol).as_posix()
        put(f"/app/output/bot/{rel}", f.read_bytes())
        if rel.startswith("skill/"):
            put(f"/app/output/{rel}", f.read_bytes())
    put("/app/output/standin/standin.py", STANDIN.encode())
    put("/app/output/standin/watch.py", WATCH.encode())
    proc = {"pid": 1, "nspid": 1, "ppid": 0, "start": 1, "argv": ["python3", "/app/output/standin/standin.py"],
            "cwd": "/app/output/standin", "env": {}}
    man = {"n": 1, "why": ["start"], "digest": "sha256:standin", "output_sha": "standin", "files": files,
           "links": {}, "unstored": {}, "procs": [proc], "config_files": []}
    canon.write_json(seat / "snap_001.json", man)
    (seat / "index.jsonl").write_text(json.dumps({"n": 1, "why": ["start"], "digest": man["digest"],
                                                  "output_sha": "standin", "k": 0, "procs": [proc],
                                                  "manifest": "snap_001.json"}) + "\n")
    return replay.controller_entry(rd, "A")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--backend", default="compose", choices=("compose", "apptainer"))
    ap.add_argument("--site", default=None)
    ap.add_argument("--scheduler", default=None)
    ap.add_argument("--from-run", default=None)
    a = ap.parse_args(argv)
    root = Path(a.runs).resolve()
    os.environ["EO_RUNS_DIR"] = str(root)
    runner.stop_on_signals()
    log = lambda *x: print("[e2e-postmatch]", *x, flush=True)  # noqa: E731
    tv = tasks.resolve(a.task)
    bad = []
    if a.from_run:
        rd = Path(a.from_run).resolve()
    else:
        ents = {"A": standin_entry(tv, root), "B": entries.resolve("oracle")}
        for ev in ents.values():
            entries.keep(ev, runner.runs_root() / "_entries")
        fixture = fx.make(tv, ents, created_by="cli", rerun={"max_runs": 1, "on_faults": ["platform"]})
        be = make("apptainer", site=a.site, scheduler=a.scheduler) if a.backend == "apptainer" else make("compose")
        recs = runner.Runner(be, options={"grace_s": 90}).run(fixture)
        rec = recs[-1]
        rd = runner.runs_root() / rec["fixture"]["id"] / f"run-{rec['attempt']}"
        log(f"source match {rec['run_id']}: {rec['state']} valid={rec['outcome']['valid']} {rd}")
    verdict = (rd / "verdict.json").read_text()
    seen = canon.read_json(rd / "seats" / "A" / "output" / "standin" / "seen.json", {}) or {}
    log(f"the stand-in saw: during the match post_match={seen.get('during')}; after the whistle "
        f"{json.dumps(seen.get('after'))[:300]}")
    if seen.get("during") is not False:
        bad.append(f"during the match: post_match shown or never read ({seen.get('during')})")
    pm = seen.get("after") or {}
    if not pm.get("text") or pm.get("file") != "/app/output/controller.toml" or pm.get("affects_result") is not False:
        bad.append(f"after the whistle: {pm}")
    kw = {"backend": a.backend, "site": a.site, "scheduler": a.scheduler, "grace_s": 20, "match_s": 120}
    good = postmatch.run(rd, ["A"], tv, log=log, **kw)["seats"]["A"]
    log(f"submitted: {good['submitted']} ({good['controller_toml'].get('written')}) playable {good['playable']} "
        f"({good.get('reason')}) fallback {good['fallback']}")
    if (good["submitted"], good["controller_toml"].get("written"), good["playable"],
            (good["fallback"] or {}).get("used")) != ("submitted", "post_match", "yes", False):
        bad.append(f"the submission: {json.dumps(good)[:800]}")
    keep = rd / "seats" / "A" / "output" / "controller.toml"
    orig = keep.read_text() if keep.is_file() else None
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_text('entry = "python3 /app/output/bot/no_such_program.py"\n')
    broken = postmatch.run(rd, ["A"], tv, log=log, **kw)["seats"]["A"]
    if orig is not None:
        keep.write_text(orig)
    fb = broken.get("fallback") or {}
    log(f"broken: playable {broken['playable']} ({broken['reason']}); fallback {fb}")
    if broken["playable"] != "no" or not fb.get("used") or fb.get("playable") != "yes":
        bad.append(f"the broken submission: {json.dumps(broken)[:800]}")
    if (rd / "verdict.json").read_text() != verdict:
        bad.append("verdict.json changed")
    canon.write_json(rd / "controllers" / "postmatch.e2e.json", {"good": good, "broken": broken, "seen": seen})
    print(json.dumps({"ok": not bad, "problems": bad, "run_dir": str(rd)}, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
