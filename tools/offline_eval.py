#!/usr/bin/env python3
"""Offline evaluation of a program snapshot (C2, capability measurement framework §3, §7; from the C2 pilot's
scripts/c2_offline/): rerun ONE frozen version of a player's program, never a model, on chosen seeds against the
task's scripted level (format match) or a fixed opponent (format duel: the built-in reference or another snapshot),
and write the per-match and pooled results. Use held-out seeds (never the hidden official ones).

    python3 tools/offline_eval.py --task TASK_DIR --snapshot SNAP --seeds 121,131 [--level L] --out DIR
        [--cmd "python3 play.py 0.42"] [--cwd /app/output] [--slowdown S] [--repeat N]
        [--opponent builtin|SNAP2 [--opponent-cmd ...]] [--relaunch review|never] [--player-image IMG]
        [--timeout-s T] [--diagnose] [--drill NAME [--drill-n N] [--drill-cases C1,C2,...]]

SNAP: a snapshot of tools/snapshot_watch.py (snap_NNN.tar.gz, or its seat directory + --n NNN; the files relative to /:
app/..., tmp/...) or a plain directory that becomes /app/output. Without --cmd the program's command line and working
directory are taken from the seat's procs.jsonl (the last process set recorded at or before the snapshot, or, when no
program runs then, the newest earlier set that has one): the newest process whose working directory is under /app or
/tmp and that runs a python / shell script (not a model harness, not the harness's model_guard).

Per match: a private internal network, the task's sim (environment/sim read-only, the compose environment with every
seat in `oracle` mode: no model meter, the program acts by itself; video off) and one player container per seat (the
task's player image, environment/Dockerfile, built once as ro-offline-<task>:<hash>), each running a small driver
(stdlib): launch the program -> `start` -> at every review: stop it, relaunch it, `ready` with a fixed WHY/PLAN (what
the models did; --relaunch never: keep it running) -> relaunch once if it exited before the world resumed -> stop at
the end. Then the session end (SIGUSR1, as Harbor's verifier.collect: final.json with the replay check).

DIR/s<seed>[_r<i>]/data/       episode.jsonl, final.json, ... (python -m core.diagnose runs on it)
DIR/s<seed>[_r<i>]/run.json    command, seed, containers, driver log tail, timings, CPU seconds per container
DIR/metrics.json               per match: valid, reason, scores, won, score share, the core's act linkage and C1
                               description (core/diagnose.py), with --diagnose the sport's metrics; pooled: matches,
                               valid, wins, win rate, mean score share (own / (own + opponent))
--drill NAME runs the final program in a training-ground drill of the sport instead of the match (the user's decision
of 2026-10-18: a capability diagnostic, reported apart from the match result): the sim gets RCB_DRILL=NAME (and
RCB_DRILL_N), the sport's plugin swaps the opponent for the drill's scenario (e.g. sports/tabletennis/sim/drill.py: a
ball machine), the program and the driver are unchanged; final.json `drill` (per ball / attempt rows and a summary)
goes into metrics.json (per match `drill`, pooled `drill` = the first valid match's summary per seed). A drill of
several scenario matches (its scenario file drill_<name>.json in the task's simulator lists `matches`, e.g. drone
`trial`: one event per fixed circuit; or --drill-cases) runs one match per (seed, case) with RCB_DRILL_CASE=<case>
(DIR/s<seed>_c<case>/); pooled `drill` then holds per seed every case's summary and the rows of all its cases pooled
(pool_rows: the rate of each boolean field, the mean of each numeric one), and `all` over every seed.
Two controller snapshots (core 0.2.38, the evaluation unit): tools/snapshot_watch.py freezes every seat's files at the
match start (all required seats ready) and at the match end (OUT/<seat>/frozen.json, with the deploys[] history).
    --at match_start | match_end      SNAP = that seat directory: run the frozen version of that moment (its tar, and
                                      its program command from procs.jsonl at that moment)
    --at both                         both, on the SAME seeds and settings, into DIR/match_start/ and DIR/match_end/,
                                      and DIR/compare.json: each pooled result, the change (end - start), the frozen
                                      rows and the deploys between the two
Use held-out seeds: never the hidden official ones, never a practice world's (the practice service plays 1000000 + S
for S < 1000000: those seeds are refused with --at). The results stay on this host: they are never shown to the agent
(its trial is over) and never change its match result.
Fewer than MIN_CONCLUSION_SEEDS (6) distinct seeds: a warning on stderr, recorded as `seed_warning` in metrics.json
(and compare.json); the evaluation still runs (--repeat and drill cases do not add seeds).
Needs docker and python >= 3.11 (tomllib).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docker_limits  # noqa: E402
import generate  # noqa: E402
import sportlib  # noqa: E402

MIN_CONCLUSION_SEEDS = 6        # fewer distinct seeds under a pooled result: a warning, not a block (also
                                # tools/screen/gates.py and framework/ckpt/replay.py)


def seed_warning(seeds) -> str | None:
    """The warning for a pooled result over these seeds, None when there are enough distinct ones."""
    n = len({int(x) for x in seeds})
    if n >= MIN_CONCLUSION_SEEDS:
        return None
    return (f"the pooled result rests on {n} distinct seed(s) < {MIN_CONCLUSION_SEEDS}: a weak basis for a conclusion "
            "(add held-out seeds)")


def sim_image(sport: str, d: dict) -> str:
    """The sport's simulator image by its pinned digest (sportlib.image: tools/images/digests.json, IMPL-TASK); the tag of
    sport.toml when this tree has no pins."""
    return sportlib.image(sport) if hasattr(sportlib, "image") else d["sport"]["image"]


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))
from framework.backends import docker as dk  # noqa: E402  (the container layer shared with ComposeBackend; IMPL-RUN)
sys.path.insert(0, str(REPO / "players"))
import players as player_list  # noqa: E402  (players/adapters.toml: the harnesses' process names; fw-v1)

# not a program of the player's: a harness process (players/adapters.toml shell_markers, the union) or the platform's
HARNESS = re.compile("(" + "|".join([*map(re.escape, player_list.shell_markers()), "npm", "/usr/local/bin/game",
                                     "think_proxy", "model_guard", r"core\.serve", "core/launch", "sleep ", "tail ",
                                     r"inner\.sh"]) + ")")
PROGRAM = re.compile(r"^(\S*/)?(python3?(\.\d+)?|bash|sh)\s+(-u\s+)?\S+\.(py|sh)\b")

DRIVER = r'''
import json, os, resource, shlex, signal, subprocess, sys, time, urllib.error, urllib.request
BASE = os.environ["SIM_URL"].rstrip("/") + "/" + os.environ["SEAT"] + "/"
CMD, CWD, RELAUNCH, TIMEOUT = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
LOG = open(os.environ.get("DRIVER_LOG", "/tmp/offline_driver.jsonl"), "a", buffering=1)
def log(ev, **kw): LOG.write(json.dumps({"t": round(time.time(), 3), "ev": ev, **kw}) + "\n")
def call(ep, body=None, timeout=30):
    req = urllib.request.Request(BASE + ep, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try: return e.code, json.load(e)
        except Exception: return e.code, {}
    except Exception as e:
        return 0, {"error": repr(e)}
class Program:
    def __init__(self): self.p, self.n = None, 0
    def start(self):
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
        out = open(f"/tmp/offline_program_{self.n:02d}.out", "w")
        self.p = subprocess.Popen(shlex.split(CMD), cwd=CWD, env=env, stdout=out, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, start_new_session=True)
        self.n += 1
        return self.p.pid
    def alive(self): return self.p is not None and self.p.poll() is None
    def stop(self):
        if self.p is None: return None
        for sig, wait in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 2.0)):
            if self.p.poll() is not None: break
            try: os.killpg(self.p.pid, sig)
            except ProcessLookupError: break
            t0 = time.time()
            while self.p.poll() is None and time.time() - t0 < wait: time.sleep(0.05)
        return self.p.returncode
def state(st): return st.get("state", st) if isinstance(st, dict) else {}
t0 = time.time()
while call("status")[0] != 200:
    if time.time() - t0 > 300: log("no_service"); sys.exit(2)
    time.sleep(1)
prog = Program()
log("launch", pid=prog.start(), why="initial")
time.sleep(1.0)
code, _ = call("start", {}, timeout=600)
log("start", code=code)
checked = False
while time.time() - t0 < TIMEOUT:
    code, st = call("status")
    st = state(st)
    if code != 200:
        time.sleep(1); continue
    phase = st.get("phase")
    # the turn protocol (core/turn.py) has no "review"/"running" phases: phase "play" with awaiting_review / your_turn
    review_due = phase == "review" or st.get("awaiting_review") is True
    running = phase == "running" or (phase == "play" and st.get("your_turn") is True and not review_due)
    if st.get("done") or phase == "over":
        rc = prog.stop(); ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        log("over", rc=rc, reason=st.get("reason"), program_cpu_s=round(ru.ru_utime + ru.ru_stime, 1)); sys.exit(0)
    if review_due and not (st.get("ready") or {}).get(os.environ["SEAT"]):
        if RELAUNCH == "review":
            rc = prog.stop(); log("review", step=st.get("step"), prev_rc=rc)
            log("launch", pid=prog.start(), why="review"); time.sleep(1.0)
        code, r = call("ready", {"why": "offline replay of a frozen program version",
                                 "plan": "same program, relaunched by the offline driver"}, timeout=600)
        log("ready", code=code, err=(r or {}).get("error")); checked = False; continue
    if running and not checked:
        time.sleep(1.0); checked = True
        if not prog.alive():
            log("launch", pid=prog.start(), why="exited_before_unit", prev_rc=prog.p.returncode if prog.p else None)
        continue
    time.sleep(0.5)
log("timeout", rc=prog.stop()); sys.exit(3)
'''


def sh(args, check=False, timeout=None):
    return subprocess.run(args, capture_output=True, text=True, check=check, timeout=timeout)    # (the tool's own calls)


def task_info(task: Path):
    meta = tomllib.loads((task / "task.toml").read_text())["metadata"]
    sport = meta["family"].rsplit("_", 1)[0]
    base = task.name.split(generate.VARIANT_SEP, 1)[0]     # an experiment arm TID__<key>-<value>: its base task
    for tid, t in generate.tasks_of(sport):               # (FWDUELX 10-20; the arm's options are in the task dir)
        if tid == base:
            return sport, sportlib.decl(sport), t
    raise SystemExit(f"{task.name} is not a task of sports/{sport}/sport.toml")


def player_image(task: Path, given: str | None) -> str:
    if given:
        return given
    ctx = task / "environment"
    if (ctx / "seat" / "Dockerfile").is_file():     # a multi-seat task: the players run in the seat image (`main` only
        ctx = ctx / "seat"                          # idles: bare Python, no client, no robot files; FWDUELX 10-20)
    h = hashlib.sha256()
    for p in sorted(x for x in ctx.iterdir() if x.is_file()):
        h.update(p.name.encode() + p.read_bytes())
    tag = f"ro-offline-{task.name.lower()}:{h.hexdigest()[:12]}"     # docker repository names are lowercase
    try:
        dk.build_image(ctx, tag, log=lambda *a: None)
    except RuntimeError as e:
        raise SystemExit(f"building the player image failed:\n{str(e)[-2000:]}") from e
    return tag


def snapshot_files(snap: str, n: int | None, dest: Path, ts: float | None = None) -> dict:
    """Unpack a snapshot into dest/ (dest/app, dest/tmp); {"tar", "ts", "procs"} of its record when known. ts: the
    moment whose processes give the program command (a frozen point: its own time, not the tar's)."""
    p = Path(snap)
    info: dict = {"tar": None, "ts": ts, "procs": None, "procs_hist": []}
    if p.is_dir() and (p / "snapshots.jsonl").exists():
        rows = [json.loads(x) for x in (p / "snapshots.jsonl").read_text().splitlines() if x.strip()]
        saved = [r for r in rows if r.get("tar")]
        row = next((r for r in saved if r["n"] == n), None) if n else (saved[-1] if saved else None)
        if row is None:
            raise SystemExit(f"{p}: no saved snapshot{' ' + str(n) if n else ''}")
        p = p / row["tar"]
        info["ts"] = row["ts"]
    if p.is_file():
        info["tar"] = str(p)
        if info["ts"] is None:
            rows = [json.loads(x) for x in (p.parent / "snapshots.jsonl").read_text().splitlines()
                    if x.strip()] if (p.parent / "snapshots.jsonl").exists() else []
            info["ts"] = next((r["ts"] for r in rows if r.get("tar") == p.name), None)
        with tarfile.open(p) as tf:
            tf.extractall(dest, filter="data")
        procs_file = p.parent / "procs.jsonl"
        if procs_file.exists():
            recs = [json.loads(x) for x in procs_file.read_text().splitlines() if x.strip()]
            before = [r for r in recs if info["ts"] is None or r["ts"] <= info["ts"] + 1]
            info["procs"] = (before or recs or [None])[-1]
            info["procs_hist"] = before or recs          # older records: the program may have stopped by the end
    else:                                        # a plain directory: /app/output
        shutil.copytree(p, dest / "app" / "output", ignore=shutil.ignore_patterns("__pycache__", "*.pid"))
    for x in dest.rglob("*.pid"):
        x.unlink()
    return info


def pick_program(procs_rec) -> tuple[str, str] | None:
    """(command line, cwd) of the player's program in a procs.jsonl record (the newest matching process)."""
    if not procs_rec:
        return None
    cand = [p for p in procs_rec.get("procs", []) if p.get("cwd", "").startswith(("/app", "/tmp"))
            and PROGRAM.match(p.get("args", "")) and not HARNESS.search(p.get("args", ""))]
    if not cand:
        return None
    p = max(cand, key=lambda x: x["pid"])
    return p["args"].strip(), p["cwd"]


def run_match(task, sport, d, t, a, seed, out: Path, image, seats_prog: dict) -> dict:
    """One offline match; seats_prog: seat -> {"root": unpacked snapshot dir or None, "cmd", "cwd", "solution"}."""
    (out / "data").mkdir(parents=True, exist_ok=True)
    for f in (out / "data").iterdir():
        if f.is_file():
            f.unlink()
    over = {"RCB_SEED": str(seed), "DUEL_SEED": str(seed), "RCB_RENDER_VIDEO": "0", "RCB_BROADCAST": "0",
            "RO_T0": "service_start",              # no Harbor, no seat session: no start barrier (core/taskspec.py)
            **({"RCB_LEVEL": str(a.level)} if a.level is not None else {}),
            **({"RCB_SLOWDOWN": str(a.slowdown)} if a.slowdown else {}),
            **({"FIRST_PLAYER": a.first} if a.first else {})}
    env = {k: _resolve(v, over) for k, v in generate.sim_env(d, t).items()}
    if getattr(a, "drill", None):                       # a training-ground drill (the sport's plugin reads it)
        env["RCB_DRILL"] = a.drill
        if getattr(a, "drill_n", None):
            env["RCB_DRILL_N"] = str(a.drill_n)
        if getattr(a, "drill_case", None) is not None:          # a drill of several scenario matches (drill_cases)
            env["RCB_DRILL_CASE"] = str(a.drill_case)
    seats = d["formats"][t["format"]]["seats"]
    env.update({f"PLAYER_MODE_{s}": "oracle" for s in seats})
    env["HOME"] = "/tmp"
    hosts = dict(x.split("=", 1) for x in env["SEAT_HOSTS"].split(","))
    tag = f"ro-offline-{os.getpid()}-{int(time.time() * 1000) % 10 ** 8}"
    net, sim = f"{tag}-net", f"{tag}-sim"
    uid = f"{os.getuid()}:{os.getgid()}"
    run = {"seed": seed, "level": a.level, "slowdown": env.get("RO_SLOWDOWN"), "task": task.name,
           "seats": {s: {k: v for k, v in p.items() if k != "root"} for s, p in seats_prog.items()},
           "containers": [sim], "t_start": time.time()}
    players = {}
    try:
        dk.network_create(net, internal=True)
        cmd = ["docker", "run", "-d", "--name", sim, "--network", net, "--network-alias", "sim", "--cpus", "6", *(["--cpuset-cpus", os.environ["RO_OFFLINE_SIM_CPUS"]] if os.environ.get("RO_OFFLINE_SIM_CPUS") else []),
               "--memory", "8g", "--pids-limit", "256", "--cap-drop", "NET_RAW", "--user", uid,
               "-v", f"{task / 'environment' / 'sim'}:/srv:ro", "-v", f"{out / 'data'}:/data", "-w", "/srv"]
        for k, v in env.items():
            cmd += ["-e", f"{k}={v}"]
        sh(cmd + [sim_image(sport, d), "python3", "/srv/core/launch.py"], check=True)
        for _ in range(180):
            if (out / "data" / "server.pid").exists():
                break
            time.sleep(1)
        run["t_sim_up"] = time.time()
        (out / "driver.py").write_text(DRIVER)
        for s, p in seats_prog.items():
            name = f"{tag}-{s.lower()}"
            players[s] = name
            vols = ["-v", f"{out / 'driver.py'}:/offline/driver.py:ro", "-v", f"{out}:/offline/out"]
            if p.get("solution"):
                vols += ["-v", f"{task / 'solution'}:/solution:ro"]
            else:
                root = Path(p["root"])
                for sub in ("app", "tmp"):
                    (root / sub).mkdir(parents=True, exist_ok=True)
                    os.chmod(root / sub, 0o777)
                vols += ["-v", f"{root / 'app'}:/app", "-v", f"{root / 'tmp'}:/tmp"]
            sh(["docker", "run", "-d", "--name", name, "--hostname", hosts.get(s, "player"), "--network", net,
                "--network-alias", hosts.get(s, "player"), "--cpus", "2", "--memory", "4g", "--pids-limit", "128",
                *(["--cpuset-cpus", os.environ["RO_OFFLINE_PLAYER_CPUS"]] if os.environ.get("RO_OFFLINE_PLAYER_CPUS") else []),
                "--cap-drop", "NET_RAW", "--user", uid, "-e", f"SEAT={s}", "-e", "HOME=/tmp",
                "-e", "SIM_URL=http://sim:8000", "-e", f"DRIVER_LOG=/offline/out/driver_{s}.jsonl", *vols,
                "-w", "/app", image, "python3", "/offline/driver.py", p["cmd"], p["cwd"], a.relaunch,
                str(a.timeout_s)], check=True)
            run["containers"].append(name)
        t_end = time.time() + a.timeout_s + 120
        while time.time() < t_end and any(_running(n) for n in players.values()):
            time.sleep(3)
        run["t_match_end"] = time.time()
        for s, n in players.items():
            r = sh(["docker", "logs", "--tail", "30", n])
            run.setdefault("driver_out", {})[s] = (r.stdout + r.stderr)[-1500:]
            run.setdefault("driver_rc", {})[s] = sh(["docker", "inspect", "-f", "{{.State.ExitCode}}", n]).stdout.strip()
        dk.sh(["docker", "exec", sim, "sh", "-c", "kill -USR1 $(cat /data/server.pid)"], timeout=120)
        for _ in range(30):                      # core 0.4.0: USR1 is only an event: a match still running is
            try:                                 # stopped (SIGUSR2, a platform stop) after 30 s
                if json.loads((out / "data" / "final.json").read_text()).get("reason"):
                    break
            except (OSError, json.JSONDecodeError):
                pass
            time.sleep(1)
        else:
            dk.sh(["docker", "exec", sim, "sh", "-c", "echo '{\"reason\": \"offline_eval_end\"}' > /data/abort.json "
                "&& kill -USR2 $(cat /data/server.pid)"], timeout=120)
        for _ in range(int(env.get("RO_REPLAY_TIMEOUT_S", "600")) + 60):
            try:
                if json.loads((out / "data" / "final.json").read_text()).get("graded_ready"):
                    break
            except (OSError, json.JSONDecodeError):
                pass
            time.sleep(1)
        run["t_graded"] = time.time()
    finally:
        run["cpu_s"] = {}
        for c in run["containers"]:
            cid = sh(["docker", "inspect", "-f", "{{.Id}}", c]).stdout.strip()
            run["cpu_s"][c] = dk.cgroup_cpu_seconds(cid) if cid else None
            dk.rm_force(c)
        dk.network_rm(net)
    run["wall_s"] = round(time.time() - run["t_start"], 1)
    (out / "run.json").write_text(json.dumps(run, indent=1))
    return run


def _running(name):
    return dk.running(name)


def _resolve(v: str, over: dict) -> str:
    while True:
        m = re.search(r"\$\{([A-Z0-9_]+):-([^${}]*)\}", v)
        if not m:
            return v
        v = v[:m.start()] + over.get(m.group(1), m.group(2)) + v[m.end():]


def match_metrics(task, sport, d, out: Path, seat: str, image_sim: str, diag: bool) -> dict:
    fin = {}
    try:
        fin = json.loads((out / "data" / "final.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {"dir": str(out), "valid": False, "error": "no final.json"}
    side = (fin.get("sides") or {}).get(seat, seat)
    scores = fin.get("scores") or {}
    own = scores.get(side)
    opp = sum(v for k, v in scores.items() if k != side and isinstance(v, (int, float)))
    m = {"dir": str(out), "valid": bool(fin.get("valid_trial")), "reason": fin.get("reason"), "scores": scores,
         "won": fin.get("winner") == side if fin.get("winner") is not None else None,
         "share": own / (own + opp) if isinstance(own, (int, float)) and (own + opp) > 0 else None,
         "steps": fin.get("steps"), "reaction": (fin.get("reaction") or {}).get("by_seat", {}).get(seat)}
    if fin.get("drill") is not None:
        m["drill"] = fin["drill"]
    args = ["python3", "-m", "core.diagnose", "/srv/sport/plugin.py", "/d"]
    vols = ["-v", f"{task / 'environment' / 'sim'}:/srv:ro", "-v", f"{out / 'data'}:/d"]
    if diag and (REPO / "sports" / sport / "diagnose.py").exists():
        vols += ["-v", f"{REPO / 'sports' / sport / 'diagnose.py'}:/diag/diagnose.py:ro"]
        args += ["--diagnose", "/diag/diagnose.py"]
    else:
        args += ["--no-sport"]
    r = sh(["docker", "run", "--rm", "--network", "none", *docker_limits.args(sport),
            "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
            "-e", "MUJOCO_GL=osmesa", "-e", "PYOPENGL_PLATFORM=osmesa", *vols, "-w", "/srv", image_sim, *args],
           timeout=3600)
    try:
        s = json.loads((out / "data" / "diag" / "summary.json").read_text())
        m["linkage"] = s["linkage"].get(seat)
        m["c1"] = s["c1"].get(seat)
        m["diag_metrics"] = s["metrics"].get(seat) if s.get("metrics") else None
        m["diag_errors"] = s.get("errors")
    except (OSError, json.JSONDecodeError, KeyError):
        m["diag_error"] = (r.stdout + r.stderr)[-800:]
    return m


def drill_cases(task: Path, name: str, given: str | None) -> list:
    """The scenario matches of a drill: --drill-cases, else the `matches` list of the sport's scenario file
    drill_<name>.json in the task's simulator (e.g. drone trial: one match per fixed circuit), else [None] (one match
    per seed holds the whole drill, e.g. tabletennis machine)."""
    if given:
        return [x for x in given.split(",") if x]
    for p in sorted((task / "environment" / "sim" / "sport").rglob(f"drill_{name}.json")):
        try:
            m = json.loads(p.read_text()).get("matches")
        except (OSError, json.JSONDecodeError, AttributeError):
            m = None
        if m:
            return [str(x) for x in m]
    return [None]


ROW_IDS = {"ball", "case", "circuit", "circuit_seed", "end", "round", "seed", "spot", "throw_in_end", "unit"}   # labels


def pool_rows(rows: list) -> dict:
    """Pooled drill rows (a drill summary's `rows`, any sport): n, the rate of every boolean field and the mean of
    every numeric field (over the rows where it is a number)."""
    out: dict = {"n": len(rows)}
    keys = sorted({k for r in rows for k in r} - ROW_IDS)
    for k in keys:
        vals = [r.get(k) for r in rows]
        if all(isinstance(v, bool) for v in vals if v is not None) and any(isinstance(v, bool) for v in vals):
            b = [v for v in vals if v is not None]
            out[f"{k}_rate"] = round(sum(b) / len(b), 4)
        else:
            num = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if num and len(num) >= len([v for v in vals if v is not None]):
                out[f"{k}_mean"] = round(sum(num) / len(num), 4)
                out[f"{k}_n"] = len(num)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--n", type=int, default=None, help="with a snapshot directory: snapshot number (default: last)")
    ap.add_argument("--cmd")
    ap.add_argument("--cwd")
    ap.add_argument("--seat", default="A")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--slowdown", type=float, default=None)
    ap.add_argument("--first", default=None)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--opponent", default="builtin", help="format duel: builtin (the task's reference) or a snapshot")
    ap.add_argument("--opponent-cmd")
    ap.add_argument("--opponent-cwd")
    ap.add_argument("--relaunch", choices=("review", "never"), default="review")
    ap.add_argument("--player-image")
    ap.add_argument("--timeout-s", type=float, default=7200)
    ap.add_argument("--diagnose", action="store_true", help="also the sport's diagnose.py metrics per match")
    ap.add_argument("--drill", default=None, help="a training-ground drill of the sport (e.g. tabletennis: machine)")
    ap.add_argument("--drill-n", type=int, default=None, help="with --drill: the number of balls / attempts")
    ap.add_argument("--drill-cases", default=None, help="with --drill: the scenario matches to run (default: the "
                    "drill's drill_<name>.json `matches`, else one match per seed)")
    ap.add_argument("--at", choices=("match_start", "match_end", "both"), default=None,
                    help="SNAP is a seat directory of tools/snapshot_watch.py: run its frozen controller of that "
                         "moment (frozen.json); both: the two on the same seeds, and compare.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    task, out = Path(a.task).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    warn = seed_warning(x for x in a.seeds.split(",") if x)
    if warn and a.at != "both":                       # --at both: each half warns itself
        print(f"WARNING [offline_eval] {warn}", file=sys.stderr, flush=True)
    frozen_at = None
    if a.at:
        bad = [x for x in a.seeds.split(",") if x and 1_000_000 <= int(x) < 2_000_000]
        if bad:
            raise SystemExit(f"--at: seeds {bad} are practice-world seeds (1000000 + S): use held-out seeds")
        fz = frozen_points(Path(a.snapshot))
        if a.at == "both":
            return compare_both(argv, a, out, fz)
        frozen_at = fz.get(a.at)
        if not frozen_at or not frozen_at.get("tar"):
            raise SystemExit(f"{a.snapshot}: no {a.at} snapshot in frozen.json")
        a.snapshot, a.n = str(Path(a.snapshot) / frozen_at["tar"]), None
    sport, d, t = task_info(task)
    seats = d["formats"][t["format"]]["seats"]
    if a.seat not in seats:
        raise SystemExit(f"seat {a.seat} is not a seat of format {t['format']} ({seats})")
    image = player_image(task, a.player_image)

    def prog(snap, n, cmd, cwd, label, ts=None):
        root = out / f"snap_{label}"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        info = snapshot_files(snap, n, root, ts)
        picked = pick_program(info["procs"])
        for rec in reversed(info.get("procs_hist") or []):    # not running at the snapshot: the newest one before it
            if picked is not None:
                break
            picked = pick_program(rec)
        if cmd is None and picked is None:
            raise SystemExit(f"{label}: no program command in the snapshot's procs.jsonl: give --cmd / --cwd")
        return {"root": str(root), "snapshot": info["tar"] or str(snap), "cmd": cmd or picked[0],
                "cwd": cwd or (picked[1] if picked and cmd is None else "/app/output"),
                "cmd_source": "given" if cmd else "procs.jsonl"}

    seats_prog = {a.seat: prog(a.snapshot, a.n, a.cmd, a.cwd, a.seat, (frozen_at or {}).get("ts"))}
    if frozen_at:
        seats_prog[a.seat]["frozen"] = {"at": a.at, **frozen_at}
    for s in seats:
        if s == a.seat:
            continue
        if a.opponent == "builtin":
            seats_prog[s] = {"solution": True, "cmd": "python3 oracle_play.py", "cwd": "/solution",
                             "cmd_source": "the task's reference player"}
        else:
            seats_prog[s] = prog(a.opponent, None, a.opponent_cmd, a.opponent_cwd, s)
    (out / "plan.json").write_text(json.dumps({"task": task.name, "sport": sport, "seats": {
        s: {k: v for k, v in p.items() if k != "root"} for s, p in seats_prog.items()}, "seeds": a.seeds,
        "level": a.level, "repeat": a.repeat, "image": image, "drill": a.drill}, indent=1))
    rows = []
    cases = drill_cases(task, a.drill, a.drill_cases) if a.drill else [None]
    for seed, case in [(int(x), c) for x in a.seeds.split(",") if x for c in cases]:
        a.drill_case = case
        for i in range(a.repeat):
            mdir = out / (f"s{seed}" + (f"_c{case}" if case is not None else "") + (f"_r{i}" if a.repeat > 1 else ""))
            for s, p in seats_prog.items():           # a fresh copy of the snapshot per match
                if p.get("root"):
                    fresh = mdir / f"root_{s}"
                    if fresh.exists():
                        shutil.rmtree(fresh)
                    shutil.copytree(p["root"], fresh, symlinks=True)
            run_match(task, sport, d, t, a, seed, mdir, image,
                      {s: ({**p, "root": str(mdir / f"root_{s}")} if p.get("root") else p)
                       for s, p in seats_prog.items()})
            row = match_metrics(task, sport, d, mdir, a.seat, sim_image(sport, d), a.diagnose)
            row.update(seed=seed, repeat=i, **({"case": case} if case is not None else {}))
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("seed", "case", "repeat", "valid", "scores", "won", "share")
                              if k in row}), flush=True)
    valid = [r for r in rows if r.get("valid")]
    shares = [r["share"] for r in valid if r.get("share") is not None]
    pooled = {"matches": len(rows), "valid": len(valid), "wins": sum(1 for r in valid if r.get("won")),
              "win_rate": (sum(1 for r in valid if r.get("won")) / len(valid)) if valid else None,
              "mean_share": sum(shares) / len(shares) if shares else None}
    if a.drill:
        if cases == [None]:
            pooled["drill"] = {str(r["seed"]): (r.get("drill") or {}).get("summary") for r in valid}
        else:                                          # scenario matches: every match's rows pooled per seed, and all
            pooled["drill"] = {}
            for sd in sorted({r["seed"] for r in rows}):
                mine = [r for r in rows if r["seed"] == sd]
                pooled["drill"][str(sd)] = {
                    "matches": len(mine), "valid": sum(1 for r in mine if r.get("valid")),
                    "rows": pool_rows([x for r in mine if r.get("valid") for x in (r.get("drill") or {}).get("rows", [])]),
                    "cases": {str(r["case"]): (r.get("drill") or {}).get("summary") for r in mine}}
            pooled["drill"]["all"] = pool_rows([x for r in valid for x in (r.get("drill") or {}).get("rows", [])])
    (out / "metrics.json").write_text(json.dumps({"task": task.name, "sport": sport, "seat": a.seat,
                                                   "program": {k: v for k, v in seats_prog[a.seat].items()
                                                               if k != "root"},
                                                   "level": a.level, "drill": a.drill, "pooled": pooled,
                                                   **({"seed_warning": warn} if warn else {}),
                                                   "matches": rows}, indent=1))
    print(json.dumps(pooled))
    return 0


def frozen_points(seat_dir: Path) -> dict:
    """frozen.json of a seat directory (tools/snapshot_watch.py)."""
    f = seat_dir / "frozen.json"
    if not f.exists():
        raise SystemExit(f"{seat_dir}: no frozen.json (a seat directory of tools/snapshot_watch.py, core 0.2.38)")
    return json.loads(f.read_text())


def strip_arg(argv, name) -> list:
    out, skip = [], False
    for i, x in enumerate(argv):
        if skip:
            skip = False
            continue
        if x == name:
            skip = True
            continue
        if x.startswith(name + "="):
            continue
        out.append(x)
    return out


def compare_both(argv, a, out: Path, fz: dict) -> int:
    """--at both: the match-start and the match-end controllers on the same seeds and settings; compare.json."""
    base = strip_arg(strip_arg(argv if argv is not None else sys.argv[1:], "--at"), "--out")
    res = {}
    for point in ("match_start", "match_end"):
        if not (fz.get(point) or {}).get("tar"):
            raise SystemExit(f"{a.snapshot}: no {point} snapshot in frozen.json")
        rc = main(base + ["--at", point, "--out", str(out / point)])
        if rc:
            return rc
        res[point] = json.loads((out / point / "metrics.json").read_text())
    comp = compare_pooled(res["match_start"]["pooled"], res["match_end"]["pooled"])
    k0, k1 = (fz["match_start"] or {}).get("k"), (fz["match_end"] or {}).get("k")
    deploys = [d for d in fz.get("deploys") or [] if k0 is None or (d.get("first_k") or 0) >= k0]
    (out / "compare.json").write_text(json.dumps({
        "task": res["match_end"]["task"], "seat": a.seat, "seeds": a.seeds, "level": a.level, "drill": a.drill,
        **({"seed_warning": res["match_end"]["seed_warning"]} if res["match_end"].get("seed_warning") else {}),
        "frozen": {p: fz.get(p) for p in ("match_start", "match_end")},
        "same_files": (fz["match_start"] or {}).get("program_sha") == (fz["match_end"] or {}).get("program_sha"),
        "pooled": {p: res[p]["pooled"] for p in res}, "change": comp,
        "deploys_in_match": deploys, "k_range": [k0, k1],
        "note": "a change between the two snapshots is the system's change during the match (in-match feedback, "
                "the development world, or both); it does not by itself attribute the change to the match feedback"},
        indent=1))
    print(json.dumps({"change": comp}))
    return 0


def compare_pooled(p0: dict, p1: dict) -> dict:
    """end - start of every number both pooled results have (win_rate, mean_share, drill rates and means)."""
    out = {}
    for k in sorted(set(p0) & set(p1)):
        x, y = p0[k], p1[k]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            out[k] = round(y - x, 4)
        elif isinstance(x, dict) and isinstance(y, dict):
            sub = compare_pooled(x, y)
            if sub:
                out[k] = sub
    return out


if __name__ == "__main__":
    raise SystemExit(main())
