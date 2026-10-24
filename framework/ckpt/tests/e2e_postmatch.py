#!/usr/bin/env python3
"""The post-match step end to end without a model (framework/ckpt/postmatch.py, core 0.4.7):

  1. a match whose seat A is a stand-in for an agent (as in e2e_replay.py: the built-in nop opens its session, the test
     deploys the task's reference player into /app/output/bot from outside and starts it there), seat B the reference
     player; the stand-in reads `game status` in its seat during the match (no `post_match`) and after the final
     whistle (the request, with its file and window), then writes controller.toml as the request asks
  2. the post-match check of A on BACKEND: the submission (written post_match), its playable check in a clean seat
     -> playable yes, no fallback
  3. the same with a broken controller.toml (an entry that does not exist) -> not playable, the fallback (the last
     deploy's program) playable yes, recorded
  The match's verdict.json is the same before and after the checks.

    python3 framework/ckpt/tests/e2e_postmatch.py --task drone-duel-engineer --runs DIR [--backend compose|apptainer
        --site SITE --scheduler slurm]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from e2e_replay import standin  # noqa: E402
from framework.backends import make  # noqa: E402
from framework.ckpt import postmatch  # noqa: E402
from framework.run import entries, fixture as fx, runner, tasks  # noqa: E402

TOML = 'entry = "python3 oracle_play.py"\ncwd = "/app/output/bot"\ndeps = ["/app/output/bot/oracle_play.py"]\n'


def status(cid: str) -> dict:
    r = subprocess.run(["docker", "exec", cid, "sh", "-c", "game status 2>/dev/null"], capture_output=True, text=True,
                       timeout=120)
    try:
        return json.loads(r.stdout[r.stdout.find("{"):])
    except ValueError:
        return {}


def agent(backend, h, task, log, seen):
    """The stand-in's deploy, then its `game status` during and after the match, then controller.toml."""
    standin(backend, h, task, log)
    cid = h.p.cid(h.seat_svc["A"])
    while True:
        st = status(cid)
        if st.get("phase") == "over" or st.get("done"):
            break
        if st.get("phase") in ("running", "review"):
            seen.setdefault("during", "post_match" in st)
        time.sleep(3)
    seen["after"] = st.get("post_match")
    subprocess.run(["docker", "exec", cid, "sh", "-c", f"cat > /app/output/controller.toml <<'EOF'\n{TOML}EOF"],
                   check=True, timeout=60)
    log(f"stand-in: game status after the whistle: post_match {json.dumps(seen['after'])[:200]}; controller.toml "
        "written")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--backend", default="compose", choices=("compose", "apptainer"))
    ap.add_argument("--site", default=None)
    ap.add_argument("--scheduler", default=None)
    a = ap.parse_args(argv)
    os.environ["EO_RUNS_DIR"] = str(Path(a.runs).resolve())
    runner.stop_on_signals()
    log = lambda *x: print("[e2e-postmatch]", *x, flush=True)  # noqa: E731
    tv = tasks.resolve(a.task)
    bad = []
    ents = {"A": entries.resolve("nop"), "B": entries.resolve("oracle")}
    for ev in ents.values():
        entries.keep(ev, runner.runs_root() / "_entries")
    fixture = fx.make(tv, ents, created_by="cli", rerun={"max_runs": 1, "on_faults": ["platform"]})
    seen: dict = {}
    r = runner.Runner(make("compose"), options={"grace_s": 60})
    recs = r.run(fixture, hooks={"running": lambda b, h: threading.Thread(
        target=agent, args=(b, h, tv, log, seen), daemon=True).start()})
    rec = recs[-1]
    rd = runner.runs_root() / rec["fixture"]["id"] / f"run-{rec['attempt']}"
    log(f"source match {rec['run_id']}: {rec['state']} valid={rec['outcome']['valid']} {rd}")
    verdict = (rd / "verdict.json").read_text()
    if seen.get("during") is not False:
        bad.append(f"during the match: post_match shown or never read ({seen.get('during')})")
    pm = seen.get("after") or {}
    if not pm.get("text") or pm.get("file") != "/app/output/controller.toml" or pm.get("affects_result") is not False:
        bad.append(f"after the whistle: {pm}")
    kw = {"backend": a.backend, "site": a.site, "scheduler": a.scheduler, "grace_s": 20, "match_s": 120}
    good = postmatch.run(rd, ["A"], tv, log=log, **kw)["seats"]["A"]
    log(f"submitted: {good['submitted']} ({good['controller_toml'].get('written')}) playable {good['playable']} "
        f"fallback {good['fallback']}")
    if (good["submitted"], good["controller_toml"].get("written"), good["playable"], (good["fallback"] or {}).get(
            "used")) != ("submitted", "post_match", "yes", False):
        bad.append(f"the submission: {json.dumps(good)[:600]}")
    keep = rd / "seats" / "A" / "output" / "controller.toml"
    shutil.copy2(keep, keep.with_suffix(".toml.orig"))
    keep.write_text('entry = "python3 /app/output/bot/no_such_program.py"\n')
    broken = postmatch.run(rd, ["A"], tv, log=log, **kw)["seats"]["A"]
    keep.with_suffix(".toml.orig").replace(keep)
    fb = broken.get("fallback") or {}
    log(f"broken: playable {broken['playable']} ({broken['reason']}); fallback {fb}")
    if broken["playable"] != "no" or not fb.get("used") or fb.get("playable") != "yes":
        bad.append(f"the broken submission: {json.dumps(broken)[:600]}")
    if (rd / "verdict.json").read_text() != verdict:
        bad.append("verdict.json changed")
    print(json.dumps({"ok": not bad, "problems": bad, "run_dir": str(rd)}, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
