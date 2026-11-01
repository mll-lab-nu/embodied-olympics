"""One soccer_ssl Division A game in our world, served exactly as the task serves it (the task package's sim directory
and its compose environment, real time x1), with TIGERs Sumatra in one or both seats, inside the eao-ssl-tigers image
(tools/ssl_tigers/docker; docker or apptainer). Engineer track (the low action level), SSL-Vision perception.

    world:  cd <package>/environment/sim && python3 -m core.serve   (the task's own sim tree and environment)
    seat <S> = sumatra:    Sumatra (headless, its own config copy) + sumatra_seat.py (an eo-seat/1 HTTP player)
    seat <S> = reference:  the task's oracle (solution/oracle_play.py: builtin_players.ReferencePlayer, Engineer level)
    match format: seat A against the scripted level --level (L1-L3; a platform seat, core 0.5.6);
    duel format:  seats A (blue) and B (yellow)

    docker run --rm --pids-limit 2048 --memory 16g --cpus 12 -v <worktree>:/repo:ro -v <out>:/out eao-ssl-tigers:dev \
        python3 /repo/tools/ssl_tigers/run_game.py --format duel --A sumatra --B sumatra --seed 1 --out /out/g1

The task package is <repo>/tasks/<TID> when it holds environment/sim (tools/generate.py writes it), else it is
generated into OUT/pkg first (tools/generate.py --out). Every port is a free port on 127.0.0.1 (several games may
share a host). Writes OUT/summary.json (the result from the world's final.json, integrity, the adapters' counters),
OUT/data/ (final.json, episode.jsonl.gz) and every process's log. The match ends as the world ends it; --wall caps it.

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

# Sumatra's robot and ball models set to our robot and ball: bodies/ssl_robot/body.toml [limits.base] (ssl-4: 3 m/s,
# 4.7 m/s^2 acceleration, 5.9 m/s^2 braking, 20 rad/s, 50 rad/s^2), radius 0.089 m, height 0.148 m, the dribbler 71.5 mm
# ahead of the centre, kicker 8.5 m/s flat / 5.5 m/s chip at 45 deg; sim/ball.py (TIGERs' fitted ball: rolling
# -0.45 m/s^2, sliding -3.4 m/s^2, chip damping)
BOT_PARAMS = {"movementLimits": {"velMax": 3.0, "accMax": 4.7, "brkMax": 5.9, "velMaxW": 20.0, "accMaxW": 50.0},
              "dimensions": {"center2DribblerDist": 71.5, "diameter": 178.0, "height": 148.0},
              "kickerSpecs": {"chipAngle": 45.0, "maxAbsoluteChipVelocity": 5.5, "maxAbsoluteStraightVelocity": 8.5}}
SYNC_DEFAULT_S = 0.05   # Sumatra SimulationControlModule.delay default (its simulator setting)

MODULI = """<?xml version="1.0" encoding="UTF-8" ?>
<!-- eao in-world: simulation_match.xml with the vision filter driven by the packets (useThreads false: frames are
     processed as the packets arrive), no team client (no game controller to connect to), no auto-referee -->
<centralSoftware>
    <globalConfiguration><environment>SIMULATOR</environment></globalConfiguration>
    <module id="edu.tigers.sumatra.cam.ACam">
        <implementation>edu.tigers.sumatra.cam.SSLVisionCam</implementation>
        <properties><port>10006</port></properties>
    </module>
    <module id="edu.tigers.sumatra.geometry.GeometryUpdater"><dependency>edu.tigers.sumatra.cam.ACam</dependency></module>
    <module id="edu.tigers.sumatra.vision.AVisionFilter">
        <implementation>edu.tigers.sumatra.vision.VisionFilterImpl</implementation>
        <properties><useThreads>false</useThreads></properties>
        <dependency>edu.tigers.sumatra.referee.AReferee</dependency>
        <dependency>edu.tigers.sumatra.cam.ACam</dependency>
    </module>
    <module id="edu.tigers.sumatra.wp.AWorldPredictor">
        <implementation>edu.tigers.sumatra.wp.WorldInfoCollector</implementation>
        <dependency>edu.tigers.sumatra.referee.AReferee</dependency>
        <dependency>edu.tigers.sumatra.vision.AVisionFilter</dependency>
        <dependency>edu.tigers.sumatra.persistence.RecordManager</dependency>
        <dependency>edu.tigers.sumatra.botparams.BotParamsManager</dependency>
        <dependency>edu.tigers.sumatra.timer.ATimer</dependency>
        <dependency>edu.tigers.sumatra.cam.ACam</dependency>
    </module>
    <module id="edu.tigers.sumatra.referee.AReferee">
        <implementation>edu.tigers.sumatra.referee.Referee</implementation>
        <properties><source>NETWORK</source><port>10003</port><gameController>false</gameController></properties>
    </module>
    <module id="edu.tigers.sumatra.botmanager.BotManager">
        <implementation>edu.tigers.sumatra.botmanager.sim.SumatraSimBotManager</implementation>
        <dependency>edu.tigers.sumatra.botparams.BotParamsManager</dependency>
        <dependency>edu.tigers.sumatra.vision.AVisionFilter</dependency>
    </module>
    <module id="edu.tigers.sumatra.botparams.BotParamsManager"/>
    <module id="edu.tigers.sumatra.skillsystem.ASkillSystem">
        <implementation>edu.tigers.sumatra.skillsystem.GenericSkillSystem</implementation>
        <dependency>edu.tigers.sumatra.botmanager.BotManager</dependency>
        <dependency>edu.tigers.sumatra.wp.AWorldPredictor</dependency>
    </module>
    <module id="edu.tigers.sumatra.ai.AAgent">
        <implementation>edu.tigers.sumatra.ai.Agent</implementation>
        <dependency>edu.tigers.sumatra.skillsystem.ASkillSystem</dependency>
        <dependency>edu.tigers.sumatra.wp.AWorldPredictor</dependency>
        <dependency>edu.tigers.sumatra.timer.ATimer</dependency>
    </module>
    <module id="edu.tigers.sumatra.timer.ATimer"><implementation>edu.tigers.sumatra.timer.SumatraTimer</implementation></module>
    <module id="edu.tigers.sumatra.persistence.RecordManager">
        <implementation>edu.tigers.sumatra.ai.AiRecordManager</implementation>
        <dependency>edu.tigers.sumatra.gamelog.GameLogRecorder</dependency>
    </module>
    <module id="edu.tigers.sumatra.gamelog.GameLogRecorder"/>
    <module id="edu.tigers.sumatra.simulation.SimulationControlModule">
        <dependency>edu.tigers.sumatra.wp.AWorldPredictor</dependency>
    </module>
</centralSoftware>
"""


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


def sumatra_dir(out, seat, colour, ports, sync_s):
    """a private copy of Sumatra's config: the in-world moduli, the ports, which team it drives, our robot and ball."""
    d = os.path.join(out, f"sumatra_{seat}")
    shutil.copytree(os.path.join(SUMATRA, "config"), os.path.join(d, "config"))
    with open(os.path.join(d, "config", "moduli", "eao_inworld.xml"), "w") as f:
        f.write(MODULI)
    blue = colour == "blue"
    with open(os.path.join(d, "config", "user.xml"), "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<edu.tigers.sumatra.simulation base="edu.tigers.sumatra.simulation">\n'
                '    <SimulationControlModule>\n'
                f'        <controlBlueTeam>{str(blue).lower()}</controlBlueTeam>\n'
                f'        <controlYellowTeam>{str(not blue).lower()}</controlYellowTeam>\n'
                f'        <blueTeamPort>{ports["team"]}</blueTeamPort>\n'
                f'        <yellowTeamPort>{ports["team"]}</yellowTeamPort>\n'
                f'        <controlPort>{ports["control"]}</controlPort>\n'
                f'        <delay>{sync_s}</delay>\n'
                '    </SimulationControlModule>\n'
                '</edu.tigers.sumatra.simulation>\n')
    bp_path = os.path.join(d, "config", "botParamsDatabase.json")
    with open(bp_path) as f:
        bp = json.load(f)
    sim = bp["entries"].get("Simulation") or {}
    for k, v in BOT_PARAMS.items():
        sim.setdefault(k, {}).update(v)
    bp["entries"]["Simulation"] = sim
    with open(bp_path, "w") as f:
        json.dump(bp, f, indent=2)
    gp = os.path.join(d, "config", "geom.xml")
    txt = open(gp).read()
    adds = "".join(f"        <{k}:SIMULATOR>{v}</{k}:SIMULATOR>\n" for k, v in (
        ("accRoll", -450), ("accSlide", -3400), ("chipDampingXYFirstHop", 0.55), ("chipDampingXYOtherHops", 0.88),
        ("chipDampingZ", 0.54)))
    txt = txt.replace("    </BallParameters>", adds + "    </BallParameters>")
    with open(gp, "w") as f:
        f.write(txt)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=("match", "duel"), default="match")
    ap.add_argument("--A", default="sumatra", help="sumatra | reference")
    ap.add_argument("--B", default=None, help="duel: sumatra | reference")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--wall", type=float, default=3 * 3600.0)
    ap.add_argument("--java-mem", default="3g")
    ap.add_argument("--sync", type=float, default=SYNC_DEFAULT_S, help="Sumatra's command-to-vision delay (s)")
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
    tid = TASK[a.format]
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
                     RCB_BROADCAST="0", RO_T0="service_start", RO_REPLAY_TIMEOUT_S="60", PYTHONUNBUFFERED="1",
                     **{f"PLAYER_MODE_{s}": "oracle" for s in seats})
    world_env.pop("RO_PLATFORM_CPUS", None)          # the compose layout's CPU numbers are the official machine's
    world_env.pop("RO_DEVWORLD_GATE", None)
    if a.format == "match":
        world_env["RO_LEVEL"] = str(a.level)
    world_env.update(extra)
    P = Procs(out)
    t0 = time.time()
    summary = {"format": a.format, "seats": seats, "level": a.level if a.format == "match" else None, "seed": a.seed,
               "first": a.first, "sync": a.sync, "env": extra, "host": socket.gethostname(), "task": tid,
               "cpus": len(os.sched_getaffinity(0))}
    try:
        P.start("world", [sys.executable, "-m", "core.serve"], cwd=srv, env=world_env)
        url = f"http://127.0.0.1:{port}"
        for _ in range(600):
            try:
                urllib.request.urlopen(f"{url}/A/spec", timeout=5).read()
                break
            except OSError:
                time.sleep(1)
        seat_py = f"{os.path.join(pkg, 'solution')}:{HERE}:/opt/sslproto"
        for s, who in seats.items():
            senv = dict(base_env, PYTHONPATH=seat_py, SIM_URL=url, SEAT=s, OMP_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            if who == "sumatra":
                ports = {"vision": free_port(), "referee": free_port(), "team": free_port(), "control": free_port()}
                summary[f"ports_{s}"] = ports
                d = sumatra_dir(out, s, colour[s], ports, a.sync)
                P.start(f"sumatra_{s}", [os.path.join(SUMATRA, "bin", "sumatra"), "-hl", "-m", "eao_inworld",
                                         "-ab" if colour[s] == "blue" else "-ay",
                                         "--visionAddress", f"127.0.0.1:{ports['vision']}",
                                         "--refereeAddress", f"127.0.0.1:{ports['referee']}"],
                        cwd=d, env=dict(base_env, SUMATRA_OPTS=f"-Djava.net.preferIPv4Stack=true -Xmx{a.java_mem} "
                                                                "-Djava.awt.headless=true"))
                P.start(f"seat_{s}", [sys.executable, "-c", "import ro_client; ro_client.main(['sumatra_seat:factory'])"],
                        cwd=HERE, env=dict(senv, SUMATRA_VISION_PORT=str(ports["vision"]),
                                           SUMATRA_REFEREE_PORT=str(ports["referee"]),
                                           SUMATRA_TEAM_PORT=str(ports["team"]),
                                           SUMATRA_LOG=os.path.join(out, f"adapter_{s}.jsonl")))
            elif who == "reference":
                P.start(f"seat_{s}", [sys.executable, "oracle_play.py"], cwd=os.path.join(pkg, "solution"),
                        env=dict(senv, RO_PLAYER_SEED=str(a.seed)))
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
            if final.get("phase") in ("over", "done", "finished") or final.get("finalized") or \
                    final.get("end_how") or final.get("winner_team"):
                break
            if not P.alive().get("world", True):
                break
            if time.time() - last > 120:
                last = time.time()
                print(json.dumps({"wall": round(time.time() - t0), "phase": final.get("phase"),
                                  "score": final.get("score"), "steps": final.get("steps"),
                                  "alive": P.alive()}), flush=True)
        time.sleep(5)
        try:
            with open(fpath) as f:
                final = json.load(f)
        except (OSError, ValueError):
            pass
        summary.update({"wall_s": round(time.time() - t0, 1), "wall_capped": time.time() - t0 >= a.wall,
                        "alive_at_end": P.alive(), "final_keys": sorted(final)})
        for k in ("phase", "reason", "score", "scores", "winner", "winner_team", "end_how", "shootout", "fouls",
                  "cards", "goals", "placements", "steps", "valid_trial", "technical_failure", "timing_invalid",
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
