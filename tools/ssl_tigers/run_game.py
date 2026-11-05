"""One soccer_ssl Division A game in our world, served exactly as the task serves it (the task package's sim directory
and its compose environment, real time x1), with TIGERs Sumatra in one or both seats, inside the eai-olympiad-ssl-sumatra image
(tools/images/olympiad-ssl-sumatra; docker or apptainer). Engineer track (the low action level), SSL-Vision perception.

    world:  cd <package>/environment/sim && python3 -m core.serve   (the task's own sim tree and environment)
    seat <S> = sumatra:    Sumatra (headless, its own config copy) + sumatra_seat.py (an eo-seat/1 HTTP player)
    seat <S> = reference:  the task's oracle (solution/oracle_play.py: builtin_players.ReferencePlayer, Engineer level)
    match format: seat A against the scripted level --level (L1-L3; a platform seat, core 0.5.6);
    duel format:  seats A (blue) and B (yellow)

    docker run --rm --pids-limit 2048 --memory 16g --cpus 12 -v <worktree>:/repo:ro -v <out>:/out ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra:0.1.0 \
        python3 /repo/tools/ssl_tigers/run_game.py --format duel --A sumatra --B sumatra --seed 1 --out /out/g1

The task package is <repo>/tasks/<TID> when it holds environment/sim (tools/generate.py writes it), else it is
generated into OUT/pkg first (tools/generate.py --out). Every port is a free port on 127.0.0.1 (several games may
share a host). Writes OUT/summary.json (the result from the world's final.json, integrity, the adapters' counters),
OUT/data/ (final.json, episode.jsonl.gz) and every process's log. The match ends as the world ends it; --wall caps it.
After the match the world stays up until it has replayed the episode and written the graded final.json (`finalized`;
--finalize-wait caps that wait), so summary.json's valid_trial and replay check are the service's.

--env K=V (repeatable): extra environment of the world process (experiment switches a branch may read; the official
task sets none). Sumatra's own settings are --sync (its SimulationControlModule.delay: the command-to-vision delay it
compensates; TIGERs' default 0.05 s) and the robot parameters below (a team calibrates its software to the robots it
plays with: bodies/ssl_robot/body.toml [limits.base]).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SUMATRA = os.environ.get("SUMATRA_HOME", "/opt/ssl/sumatra")
TASK = {"match": "soccer_ssl-match-wallclock-program-lowlevel-standard",
        "duel": "soccer_ssl-duel-wallclock-program-lowlevel-standard"}

SPORT = os.path.join(REPO, "sports", "soccer_ssl")
sys.path.insert(0, SPORT)
from opponents import sumatra as SB  # noqa: E402  (Sumatra's configuration and launcher: the sport's one source)

def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    t = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        t.bind(("127.0.0.1", p))
    except OSError:
        t.close()
        return free_port()
    t.close()
    return p


class Procs:
    """the game's processes, each in a process group of its own (stopped by group at the end)."""

    def __init__(self, out):
        self.out, self.p = out, {}

    def start(self, name, cmd, cwd=None, env=None):
        f = open(os.path.join(self.out, f"{name}.log"), "w")
        self.p[name] = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        print(f"started {name} pid {self.p[name].pid}", flush=True)
        return self.p[name]

    def alive(self):
        return {n: p.poll() is None for n, p in self.p.items()}

    def stop_all(self):
        for p in reversed(list(self.p.values())):
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        t = time.time()
        while time.time() - t < 5 and any(p.poll() is None for p in self.p.values()):
            time.sleep(0.2)
        for p in self.p.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def compose_env(pkg: str) -> dict:
    """the sim service's environment from the package's docker-compose.yaml (defaults resolved; credentials and the
    model routes left out: scripted seats only)."""
    env, on, sim = {}, False, False
    for line in open(os.path.join(pkg, "environment", "docker-compose.yaml")):
        if re.match(r"^  [a-z_0-9]+:\s*$", line):
            sim, on = line.strip() in ("sim:", "main:"), False
        if sim and re.match(r"^    environment:\s*$", line):
            on = True
            continue
        if on:
            m = re.match(r"^      ([A-Z0-9_]+):\s*\"?(.*?)\"?\s*$", line)
            if not m:
                on = False
                continue
            k, v = m.groups()
            if "TOKEN" in k or "KEY" in k or k.startswith(("AZURE", "THINK_", "RO_SEAT_ENV_")):
                continue
            while True:
                m2 = re.search(r"\$\{[A-Z0-9_]+:-((?:[^{}]|\{[^{}]*\})*)\}", v)
                if not m2:
                    break
                v = v[:m2.start()] + m2.group(1) + v[m2.end():]
            if v != "null":
                env[k] = v
    return env


def package(tid: str, out: str) -> str:
    pkg = os.path.join(REPO, "tasks", tid)
    if os.path.isdir(os.path.join(pkg, "environment", "sim")):
        return pkg
    dst = os.path.join(out, "pkg")
    subprocess.run([sys.executable, os.path.join(REPO, "tools", "generate.py"), "--out", dst, "--task", tid,
                    "soccer_ssl"], check=True, cwd=REPO, stdout=subprocess.DEVNULL)
    return os.path.join(dst, tid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=("match", "duel"), default="match")
    ap.add_argument("--A", default="sumatra", help="sumatra | reference | team:NAME (builtin_players.make)")
    ap.add_argument("--B", default=None, help="duel: sumatra | reference | team:NAME")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--track", choices=("engineer", "athlete"), default="engineer",
                    help="the task's track: engineer (the low level, RobotControl) or athlete (the skills)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--wall", type=float, default=3 * 3600.0)
    ap.add_argument("--finalize-wait", type=float, default=1800.0,
                    help="seconds to wait after the match for the fresh-process replay and the graded final.json")
    ap.add_argument("--java-mem", default="3g")
    ap.add_argument("--sync", type=float, default=SB.SYNC_DEFAULT_S, help="Sumatra's command-to-vision delay (s)")
    ap.add_argument("--bot-params", default=SB.BOT_PARAMS_DEFAULT, choices=SB.BOT_PARAMS_CHOICES,
                    help="the robot model Sumatra plans with (opponents/sumatra.py config_dir)")
    ap.add_argument("--env", action="append", default=[], help="K=V for the world process (experiments)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    claim = out.rstrip("/") + ".claim"            # several batch nodes share one jobs list: a game runs once
    if os.path.exists(claim) or os.path.exists(os.path.join(out, "summary.json")):
        print(json.dumps({"skip": out, "why": "claimed or done"}))
        return
    os.makedirs(os.path.dirname(claim) or ".", exist_ok=True)
    with open(claim, "w") as f:
        f.write(socket.gethostname())
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    tid = TASK[a.format] if a.track == "engineer" else TASK[a.format].replace("-lowlevel", "")
    pkg = package(tid, out)
    srv = os.path.join(pkg, "environment", "sim")
    seats = {"A": a.A} if a.format == "match" else {"A": a.A, "B": a.B or "reference"}
    colour = {"A": "blue", "B": "yellow"}
    base_env = {k: v for k, v in os.environ.items() if not k.startswith(("RO_", "RCB_", "PLAYER_MODE", "SSLX_"))}
    java = "/opt/java/openjdk"                       # the image's JDK (apptainer --cleanenv drops the image ENV)
    if os.path.isdir(java):
        base_env["JAVA_HOME"] = java
        base_env["PATH"] = f"{java}/bin:" + base_env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    port = free_port()
    extra = dict(kv.split("=", 1) for kv in a.env)
    world_env = dict(base_env, **compose_env(pkg))
    world_env.update(RCB_PORT=str(port), RCB_DATA=os.path.join(out, "data"), RO_PLUGIN=os.path.join(srv, "sport",
                     "plugin.py"), RO_SEED=str(a.seed), RO_FIRST=a.first, SEAT_HOSTS="", RCB_RENDER_VIDEO="0",
                     RCB_BROADCAST="0", RO_T0="service_start", RO_REPLAY_TIMEOUT_S=str(int(a.finalize_wait)), PYTHONUNBUFFERED="1",
                     **{f"PLAYER_MODE_{s}": "oracle" for s in seats})
    world_env.pop("RO_PLATFORM_CPUS", None)          # the compose layout's CPU numbers are the official machine's
    world_env.pop("RO_DEVWORLD_GATE", None)
    if a.format == "match":
        world_env["RO_LEVEL"] = str(a.level)
    world_env.update(extra)
    P = Procs(out)
    t0 = time.time()
    summary = {"format": a.format, "seats": seats, "level": a.level if a.format == "match" else None, "seed": a.seed,
               "first": a.first, "sync": a.sync, "bot_params": a.bot_params, "env": extra, "host": socket.gethostname(), "task": tid,
               "cpus": len(os.sched_getaffinity(0))}
    try:
        for attempt in range(5):
            # free_port() only finds a port that was free a moment ago: another game starting on the same host may
            # take it first (the world then exits at once, "Address already in use"); start again on a new port
            P.start("world", [sys.executable, "-m", "core.serve"], cwd=srv, env=world_env)
            url = f"http://127.0.0.1:{port}"
            up = False
            for _ in range(600):
                try:
                    urllib.request.urlopen(f"{url}/A/spec", timeout=5).read()
                    up = True
                    break
                except OSError:
                    if P.p["world"].poll() is not None:
                        break
                    time.sleep(1)
            if up:
                break
            summary.setdefault("world_restarts", []).append(port)
            port = free_port()
            world_env["RCB_PORT"] = str(port)
        seat_py = f"{os.path.join(pkg, 'solution')}:{HERE}:/opt/sslproto"
        for s, who in seats.items():
            senv = dict(base_env, PYTHONPATH=seat_py, SIM_URL=url, SEAT=s, OMP_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            if who == "sumatra":
                ports = {"vision": free_port(), "referee": free_port(), "team": free_port(), "control": free_port()}
                summary[f"ports_{s}"] = ports
                P.p[f"sumatra_{s}"] = SB.start(out, colour[s], ports, a.sync, java_mem=a.java_mem,
                                               log_path=os.path.join(out, f"sumatra_{s}.log"), env=base_env,
                                               bot_params=a.bot_params)
                P.start(f"seat_{s}", [sys.executable, "-c", "import ro_client; ro_client.main(['sumatra_seat:factory'])"],
                        cwd=HERE, env=dict(senv, SUMATRA_VISION_PORT=str(ports["vision"]),
                                           SUMATRA_REFEREE_PORT=str(ports["referee"]),
                                           SUMATRA_TEAM_PORT=str(ports["team"]),
                                           SUMATRA_LOG=os.path.join(out, f"adapter_{s}.jsonl")))
            elif who == "reference":
                P.start(f"seat_{s}", [sys.executable, "oracle_play.py"], cwd=os.path.join(pkg, "solution"),
                        env=dict(senv, RO_PLAYER_SEED=str(a.seed)))
            elif who.startswith("team:"):            # a built-in team by name (team_seat.py), e.g. team:shootonly
                P.start(f"seat_{s}", [sys.executable, "-c", "import ro_client; ro_client.main(['team_seat:factory'])"],
                        cwd=HERE, env=dict(senv, TEAM_NAME=who[5:], RO_PLAYER_SEED=str(a.seed)))
            else:
                raise SystemExit(f"unknown player {who!r}")
        final = {}
        last = 0.0
        fpath = os.path.join(out, "data", "final.json")
        while time.time() - t0 < a.wall:
            time.sleep(5)
            try:
                with open(fpath) as f:
                    final = json.load(f)
            except (OSError, ValueError):
                pass
            if final.get("finalized") or final.get("phase") in ("over", "done", "finished"):
                break
            if not P.alive().get("world", True):
                break
            if time.time() - last > 120:
                last = time.time()
                print(json.dumps({"wall": round(time.time() - t0), "phase": final.get("phase"),
                                  "score": final.get("score"), "steps": final.get("steps"),
                                  "alive": P.alive()}), flush=True)
        wall_s, wall_capped = round(time.time() - t0, 1), time.time() - t0 >= a.wall
        t1 = time.time()
        while not final.get("finalized") and time.time() - t1 < a.finalize_wait and P.alive().get("world", True):
            time.sleep(5)
            try:
                with open(fpath) as f:
                    final = json.load(f)
            except (OSError, ValueError):
                pass
        try:
            with open(fpath) as f:
                final = json.load(f)
        except (OSError, ValueError):
            pass
        summary.update({"wall_s": wall_s, "wall_capped": wall_capped, "finalize_s": round(time.time() - t1, 1),
                        "alive_at_end": P.alive(), "final_keys": sorted(final)})
        for k in ("phase", "reason", "score", "scores", "winner", "winner_team", "end_how", "shootout", "fouls",
                  "cards", "goals", "placements", "steps", "finalized", "replay_ok", "valid_trial", "technical_failure",
                  "timing_invalid",
                  "faults", "integrity", "seats", "reaction"):
            if k in final:
                summary[k] = final[k]
        for s in seats:
            p = os.path.join(out, f"adapter_{s}.jsonl")
            if os.path.exists(p):
                rows = open(p).read().splitlines()
                summary[f"adapter_{s}"] = json.loads(rows[-1]) if rows else None
    finally:
        P.stop_all()
        ep = os.path.join(out, "data", "episode.jsonl")
        if os.path.exists(ep):                        # ~0.25 MB per game second; kept compressed
            subprocess.run(["gzip", "-f", ep], check=False)
        if os.path.isdir(os.path.join(out, "pkg")):
            shutil.rmtree(os.path.join(out, "pkg"), ignore_errors=True)
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
        print(json.dumps({k: summary.get(k) for k in ("seed", "seats", "score", "winner", "wall_s")}, default=str),
              flush=True)


if __name__ == "__main__":
    main()
