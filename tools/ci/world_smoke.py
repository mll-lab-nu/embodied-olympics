#!/usr/bin/env python3
"""World-builds smoke of one sport (fw-ci.yml, job golden; tools/ci/runner/world_smoke.sh runs it per sport): cheap
checks that the sport's world and its seat's toolkit build from what the generator copies, for the sports a change
can affect (tools/ci/scope.py), soccer and soccer_hsl included although their golden replays run nightly.

    python3 tools/ci/world_smoke.py SPORT

  probe  framework.task.facts probe SPORT: every task's match built in the sport's simulator image (assemble_sim:
         core, the sport, the bodies files the generator copies), as the match service builds it; the facts go to a
         temporary directory (the committed plugin_facts/ stay as they are)
  seat   for each task whose player image gets the sport's toolkit ([seat] / [seat.low] files and `python` run lines:
         a robot_sim / kinematics one-step smoke): the task's package written to a temporary directory
         (tools/generate.py write_task), its seat_files mounted read-only where the player image copies them, and those
         run lines executed in the sport's simulator image (no network, bounded)
10-30: #417 added bodies/gainbound.py, which neither the simulator nor the seat got: every soccer_hsl world failed
with an ImportError while generate check passed and soccer_hsl's goldens run only nightly. Containers are named
eo-facts-[$RO_CI_TAG-]... and eo-smoke-[$RO_CI_TAG-]... (tools/ci/runner/golden_cleanup.sh removes a job's own).
Exit 1 when a probe or a seat smoke fails.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import docker_limits  # noqa: E402
import generate  # noqa: E402
import sportlib  # noqa: E402
from framework.task import facts  # noqa: E402

SEAT_TIMEOUT_S = 600
SEAT_SECTION = re.compile(r"^# sport\.toml \[seat\]")


def seat_smoke_plan(dockerfile: str) -> tuple[list[str], list[str]]:
    """(the seat_files paths the player image copies, the `RUN python ...` lines of that section) of a generated
    player Dockerfile (the section that starts at '# sport.toml [seat] / [seat.low]' and ends at the next comment)."""
    copies, runs, on = [], [], False
    for line in dockerfile.splitlines():
        if SEAT_SECTION.match(line):
            on = True
            continue
        if on and line.startswith("# "):
            break
        if not on:
            continue
        m = re.match(r"COPY (seat_files/\S+) (\S+)$", line)
        if m and m.group(1) == "seat_files" + m.group(2):
            copies.append(m.group(2))
        elif line.startswith("RUN python"):
            runs.append(line[len("RUN "):])
    return copies, runs


def tree_digest(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in d.rglob("*") if x.is_file()):
        h.update(str(p.relative_to(d)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def container_name(*parts) -> str:
    tag = os.environ.get("RO_CI_TAG")
    return "-".join(["eo-smoke", *([tag] if tag else []), *map(str, parts), str(os.getpid())])


def run_seat(sport: str, tid: str, seat_files: Path, runs: list[str]) -> dict:
    tops = sorted({"/".join(p.relative_to(seat_files).parts[:2]) for p in seat_files.rglob("*") if p.is_file()})
    mounts = []
    for top in tops:                                  # opt/robot -> /opt/robot (the image copies seat_files/X to /X)
        mounts += ["-v", f"{seat_files / top}:/{top}:ro"]
    name = container_name(sport)
    argv = ["docker", "run", "--rm", "--name", name, "--network", "none", *docker_limits.args(sport, memory="6g"),
            "--cpus", "2", *mounts, "-w", "/tmp", "-e", "HOME=/tmp", "-e", "MUJOCO_GL=osmesa",
            "-e", "PYOPENGL_PLATFORM=osmesa", "--user", f"{os.getuid()}:{os.getgid()}", sportlib.image(sport),
            "sh", "-c", " && ".join(runs)]
    t0 = time.monotonic()
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=SEAT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=120)
        return {"task": tid, "ok": False, "error": f"seat smoke timeout ({SEAT_TIMEOUT_S} s)"}
    out = {"task": tid, "ok": r.returncode == 0, "s": round(time.monotonic() - t0), "mounts": ["/" + t for t in tops],
           "runs": len(runs)}
    if r.returncode != 0:
        out["error"] = (r.stderr or r.stdout)[-1500:]
    return out


def smoke(sport: str) -> dict:
    res = {"sport": sport, "probe": {}, "seat": []}
    with tempfile.TemporaryDirectory(prefix=f"eo-smoke-{sport}-") as tmp:
        tmp = Path(tmp)
        facts.FACTS = tmp / "facts"                   # the committed facts stay untouched
        t0 = time.monotonic()
        try:
            f = facts.probe(sport)
            bad = {t: row["error"][-1500:] for t, row in f["tasks"].items() if row.get("error")}
            res["probe"] = {"ok": not bad and bool(f["tasks"]), "tasks": len(f["tasks"]), "errors": bad}
        except Exception as e:                        # e.g. the sim does not assemble
            res["probe"] = {"ok": False, "tasks": 0, "errors": {"*": f"{type(e).__name__}: {e}"[-1500:]}}
        res["probe"]["s"] = round(time.monotonic() - t0)
        seen = set()
        for tid, t in generate.tasks_of(sport):
            try:
                task = generate.write_task(sport, tid, t, tmp / "tasks")
            except Exception as e:
                res["seat"].append({"task": tid, "ok": False, "error": f"write_task: {type(e).__name__}: {e}"[-1500:]})
                continue
            df = task / "environment" / "Dockerfile"
            sf = task / "environment" / "seat_files"
            if not df.is_file() or not sf.is_dir():
                continue
            copies, runs = seat_smoke_plan(df.read_text())
            if not runs:
                continue
            key = (tuple(runs), tree_digest(sf))
            if key in seen:                           # the same toolkit as another task of the sport
                continue
            seen.add(key)
            res["seat"].append(run_seat(sport, tid, sf, runs))
    res["ok"] = res["probe"]["ok"] and all(s["ok"] for s in res["seat"])
    return res


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0].startswith("-"):
        print(__doc__)
        return 2
    sport = argv[0]
    if sport not in generate.generated_sports([]):
        print(json.dumps({"sport": sport, "ok": True, "skipped": "not a generated sport"}))
        return 0
    res = smoke(sport)
    print(json.dumps(res, indent=1))
    p = res["probe"]
    seats = res["seat"]
    print(f"world smoke {sport}: probe {'ok' if p['ok'] else 'FAILED'} ({p['tasks']} task(s), {p['s']} s); "
          f"seat {sum(s['ok'] for s in seats)}/{len(seats)} ok")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
