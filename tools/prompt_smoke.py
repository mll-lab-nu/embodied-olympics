#!/usr/bin/env python3
"""Smoke match for the seat instruction (the unified instruction of 10-30): play a generated task for a few minutes
with the sport's reference player on every seat (no model) and check that what the instruction states is what the seat
gets (tools/prompt_smoke_probe.py): `game rules` has Part A (and the competition's Part B when one is given), `game spec`
and `game status` answer at once, `game program start | status | stop` work, `observe` returns its image after the
stated camera latency, an act takes effect the stated number of control steps after it is admitted, and a review window
not answered lasts the stated time (seat 0's player is a program that never reviews). No sport name in this file.

    python3 tools/prompt_smoke.py TASK_DIR OUT_DIR [--competition championship|arena|board] [--smoke-s S]
                                  [--host HOST --remote-dir DIR]

--host runs the container on another docker host over ssh (key login): the task package and the smoke files are
copied to DIR there (rsync, links followed) and the results copied back.

One container of the sport's image (--network none, --pids-limit and --memory from tools/docker_limits.py). The task's
package must exist (`python3 tools/generate.py ensure TID`). Prints the checks; exit 1 when one fails.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docker_limits  # noqa: E402
import generate  # noqa: E402
import live  # noqa: E402
import prompt_matrix as pm  # noqa: E402
import sportlib  # noqa: E402
from framework.backends import docker as dk  # noqa: E402
from framework.backends import model_seats as ms  # noqa: E402
from framework.task import instruction  # noqa: E402

COMPS = {"championship": pm.CHAMPIONSHIP, "arena": pm.ARENA, "board": pm.BOARD}
INNER = r"""
set -u
cd /srv
python3 /srv/core/launch.py > /data/server.log 2>&1 &
LP=$!
for i in $(seq 1 180); do [ -f /data/server.pid ] && break; sleep 1; done
for i in $(seq 1 60); do python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/A/spec',timeout=5)" 2>/dev/null && break; sleep 2; done
python3 /smoke/prompt_smoke_probe.py > /data/probe.log 2>&1
echo '{"reason": "tool_stop", "where": "tools/prompt_smoke.py"}' > /data/abort.json
kill -USR2 $(cat /data/server.pid) 2>/dev/null; sleep 5; kill $LP 2>/dev/null; true
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("out")
    ap.add_argument("--competition", choices=sorted(COMPS))
    ap.add_argument("--smoke-s", type=float, default=900)
    ap.add_argument("--cpus", default=os.environ.get("RO_LIVE_CPUS", "4"))
    ap.add_argument("--host")
    ap.add_argument("--remote-dir")
    a = ap.parse_args(argv)
    task, out = Path(a.task).resolve(), Path(a.out).resolve()
    sport, t = live.task_entry(task)
    d = sportlib.decl(sport)
    ts = json.loads((task / "taskspec.json").read_text())
    comp = COMPS.get(a.competition) if a.competition else None
    if comp is not None and comp["continuity"]["mode"] != ts["continuity"]:
        comp = dict(comp, continuity={"mode": ts["continuity"], **({"persistent": pm.CHAMPIONSHIP["continuity"]
                                                                     ["persistent"]} if ts["continuity"] ==
                                                                   "persistent" else {})})
    seats = d["formats"][t["format"]]["seats"]
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    for f in data.iterdir():
        if f.is_file():
            f.unlink()
    (out / "app").mkdir(exist_ok=True)
    rules = ms.seat_rules(task, comp) or ms.rules_file(task).read_text()
    (out / "RULES.md").write_text(rules)
    (out / "inner.sh").write_text(INNER)
    text = ms.instruction(task, {}, comp)
    (out / "instruction.md").write_text(text)
    tm = ts["timing"]
    cams = ts["sensors"].get("cameras") or []
    part_b = None
    if comp is not None:
        part_b = "## Season: the round-robin standings" if (comp["aggregate"]["rule"] == "league_table@1" and
                                                             "## Season" in rules) else "## Continuity"
    expect = {"latency_steps": max([int(c.get("latency_steps") or 0) for c in cams] or [0]), "cameras": bool(cams),
              "control_dt_s": tm.get("control_dt_s"), "slowdown": tm.get("slowdown"),
              "review_window_s": ts["review"]["window_s"], "layer_delay_steps": ts["action"]["layer_delay_steps"],
              "part_b": part_b}
    over = {"RO_T0": "service_start", **{f"PLAYER_MODE_{s}": "oracle" for s in seats}}
    env = {k: live.resolve(v, over) for k, v in generate.sim_env(d, t).items()}
    env.update({k: v for k, v in over.items() if not k.startswith("PLAYER_MODE_")})
    env.update({"RCB_RENDER_VIDEO": "0", "RCB_BROADCAST": "0", "HOME": "/tmp", "SEAT_HOSTS": "",
                "SEATS": " ".join(seats), "SMOKE_S": str(int(a.smoke_s)), "EXPECT": json.dumps(expect)})
    (out / "prompt_smoke_probe.py").write_text((Path(__file__).resolve().parent / "prompt_smoke_probe.py").read_text())
    ltask, lout = task, out
    if a.host:                                       # the same layout on the other host
        if not a.remote_dir:
            raise SystemExit("--host needs --remote-dir")
        rdir = Path(a.remote_dir) / f"{task.name}-{a.competition or 'adhoc'}"
        subprocess.run(["ssh", "-o", "BatchMode=yes", a.host, f"mkdir -p {rdir}/task {rdir}/out"], check=True)
        subprocess.run(["rsync", "-aL", "--delete", f"{task}/", f"{a.host}:{rdir}/task/"], check=True)
        subprocess.run(["rsync", "-a", "--delete", f"{out}/", f"{a.host}:{rdir}/out/"], check=True)
        task, out = rdir / "task", rdir / "out"
        ids = subprocess.run(["ssh", "-o", "BatchMode=yes", a.host, "echo $(id -u):$(id -g)"], check=True,
                             capture_output=True, text=True).stdout.strip()
    data = out / "data"
    seatpkg = task / "environment" / ("seat" if (ltask / "environment" / "seat" / "game").is_file() else "")
    name = f"ro-psmoke-{task.name[:40]}-{os.getpid()}"
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--cpus", a.cpus,
           *docker_limits.args(sport), "--user", ids if a.host else f"{os.getuid()}:{os.getgid()}",
           "-v", f"{task / 'environment' / 'sim'}:/srv:ro", "-v", f"{task / 'solution'}:/solution:ro",
           "-v", f"{data}:/data", "-v", f"{out / 'inner.sh'}:/inner.sh:ro", "-v", f"{seatpkg}:/seatpkg:ro",
           "-v", f"{out / 'RULES.md'}:/rules/RULES.md:ro", "-v", f"{out / 'app'}:/app/output",
           "-v", f"{out / 'prompt_smoke_probe.py'}:/smoke/prompt_smoke_probe.py:ro"]
    sf = next((x for x in (ltask / "environment" / "seat_files", ltask / "environment" / "seat" / "seat_files")
               if x.is_dir()), None)
    for top in sorted(sf.iterdir()) if sf else []:          # the seat's files at their seat paths (the toolkit)
        for sub in sorted(top.iterdir()):
            src = (task / sub.relative_to(ltask)) if a.host else sub.resolve()
            cmd += ["-v", f"{src}:/{top.name}/{sub.name}:ro"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [live.sim_image(sport, d), "bash", "/inner.sh"]
    try:
        if a.host:
            import shlex
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", a.host, " ".join(shlex.quote(x) for x in cmd)],
                               timeout=a.smoke_s + 1500, capture_output=True, text=True)
            subprocess.run(["rsync", "-a", f"{a.host}:{out}/data/", f"{lout}/data/"], check=False)
            if r.returncode:
                print(r.stderr[-1500:])
        else:
            dk.sh(cmd, timeout=a.smoke_s + 1500)
    except subprocess.TimeoutExpired:
        if a.host:
            subprocess.run(["ssh", "-o", "BatchMode=yes", a.host, f"docker rm -f {name}"], check=False)
        else:
            dk.rm_force(name)
        print("timeout")
        return 1
    out = lout
    data = out / "data"
    f = data / "smoke.json"
    if not f.is_file():
        print("no smoke.json; see", data / "probe.log")
        return 1
    res = json.loads(f.read_text())
    res["task"], res["competition"] = task.name, a.competition or "adhoc"
    res["instruction_states"] = {k: (k in text) for k in (instruction.ADHOC_RULES,)}
    (out / "smoke.json").write_text(json.dumps(res, indent=1))
    bad = [k for k, v in res["checks"].items() if v["ok"] is False]
    for k, v in res["checks"].items():
        print(f"{'ok ' if v['ok'] else ('-- ' if v['ok'] is None else 'BAD')} {k}: {v['detail']}")
    for n in res.get("notes") or []:
        print("note:", n)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
