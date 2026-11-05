"""The practice player (TIGERs Sumatra) end to end (PRACTICESSL 11-02; sport.toml [devworld.practice_player], since Chi 11-03
the default and only practice player; before, the variant "champion" of the scripted coach):
a scripted seat program practises against TIGERs Sumatra through the practice service's HTTP API, with the practice
player in a process of its own as its container runs it (core/practice_player_server.py serving practice_player/:
Sumatra, or with --opponent coach the scripted coach as a baseline), pinned to its own CPUs; the practice service (core/practice.py Worlds +
make_server) and the seat program on the seat's other CPUs.

    seat program (coach.Coach at the skill level, seat A)  --HTTP /new /observe /step-->  practice service (seat CPUs)
    practice service  --HTTP /begin /act /end-->  practice player server (its CPUs)  --UDP-->  Sumatra (JVM)

Per game it writes the score, the wall time, the game time, the practice player's acts / faults / refusals, the CPU
seconds of the practice player's process tree (the JVM included; /proc of our own children) and of this process
(the practice service, its world processes and the seat program), and the load of the machine.

  --pp-cpus 0-7     the practice player's CPUs (taskset); --seat-cpus 8-15: the rest (this process and the world)
  --opponent        sumatra (default) | coach (the scripted coach in the practice player's place: a baseline);
                    the practice service's opponent is practice_player either way
  --max-sim-s S     stop a game after S s of game time (default: the whole match, two halves of 300 s)
  --pace P          PRACTICE_CHAMPION_PACE (wall s per game s; default 1)

    python3 sports/soccer_ssl/screen/champion_practice.py --seeds 1 2 --pp-cpus 0-7 --seat-cpus 8-15 --out R.json

Runs in the eai-olympiad-ssl-sumatra image (Sumatra, the SSL protobuf modules) with the repository at the working directory.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(SPORT))
for p in (REPO, os.path.join(REPO, "framework"), SPORT, os.path.join(SPORT, "practice_player")):
    if p not in sys.path:
        sys.path.insert(0, p)
PLUGIN = os.path.join(SPORT, "plugin.py")
CLK = os.sysconf("SC_CLK_TCK")


def cpu_list(s: str) -> list[int]:
    """CPU indices into this process's affinity at start (a cluster job's allocation is not 0..n-1): "0-7" = its first 8."""
    have = sorted(os.sched_getaffinity(0))
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += [have[i] for i in range(int(a), int(b or a) + 1)]
    return out


def tree_cpu_s(root_pid: int) -> float:
    """utime + stime (+ children's that ended) of root_pid and its descendants (our own processes only)."""
    kids, times = {}, {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            raw = open(f"/proc/{d}/stat").read()
        except OSError:
            continue
        f = raw[raw.rindex(")") + 2:].split()
        ppid = int(f[1])
        kids.setdefault(ppid, []).append(int(d))
        times[int(d)] = (int(f[11]) + int(f[12]) + int(f[13]) + int(f[14])) / CLK
    tot, todo = 0.0, [root_pid]
    while todo:
        p = todo.pop()
        tot += times.get(p, 0.0)
        todo += kids.get(p, [])
    return tot


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def start_pp_server(pp_cpus: str | None, pace: float, port: int, cls: str = "champion:Champion"):
    """the practice player container's tree (generator practice_player_tree) and its server, pinned."""
    tree = tempfile.mkdtemp(prefix="pptree-")
    shutil.copytree(os.path.join(SPORT, "practice_player"), tree, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(os.path.join(REPO, "core", "practice_player_server.py"), tree)
    env = {**os.environ, "PRACTICE_PLAYER_CLASS": cls, "PRACTICE_PLAYER_PORT": str(port),
           "PRACTICE_CHAMPION_PACE": str(pace), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONPATH": tree}
    cmd = ["python3", os.path.join(tree, "practice_player_server.py"), "serve"]
    if pp_cpus:
        cmd = ["taskset", "-c", ",".join(map(str, cpu_list(pp_cpus)))] + cmd
    p = subprocess.Popen(cmd, cwd=tree, env=env, stdout=open(os.path.join(tree, "server.log"), "w"),
                         stderr=subprocess.STDOUT)
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2).read()
            return p, tree
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("the practice player server did not start")


def seat_spec(cfg_p):
    from core.episode import load_plugin
    from core.local import seat_spec as ss
    sport = load_plugin(PLUGIN)
    sp = ss(sport, cfg_p, "A", None, PLUGIN)
    sp["action"] = {"layer_delay_steps": 0}
    return json.loads(json.dumps(sp, default=float))


def play(base, seed, opponent, max_sim_s, every, pp_pid, first):
    from coach import Coach
    from core.sport import MatchConfig
    t0, c0, p0 = time.monotonic(), tree_cpu_s(os.getpid()), tree_cpu_s(pp_pid)
    code, w = post(base + "/new", {"seed": seed, "opponent": opponent, "first": first})
    t_new = time.monotonic() - t0
    if code != 200:
        return {"seed": seed, "error": w, "code": code}
    wid = w["id"]
    cfg = MatchConfig(sport="soccer_ssl", format="duel", seats=("A", "B"), seed=1_000_000 + seed, action_level="high")
    coach = Coach(seat_spec(cfg), "A", seed)
    out = {"seed": seed, "opponent": opponent, "new_s": round(t_new, 2)}
    t_sim, last, n_steps, n_acts, step_wall = 0.0, None, 0, 0, []
    while True:
        code, o = post(base + "/observe", {"id": wid})
        if code != 200:
            out["error"] = o
            break
        now = o.get("now") or {}
        view = {"state": {"seat": "A", **now}, "observation": o.get("observation") or {}}
        act = coach.act(view)
        s0 = time.monotonic()
        code, r = post(base + "/step", {"id": wid, "acts": [act] if act else [], "n": every})
        step_wall.append(time.monotonic() - s0)
        if code != 200:
            out["error"] = r
            break
        n_steps += every
        n_acts += bool(act)
        last = r
        t_sim = float((r.get("now") or {}).get("t_sim") or t_sim)
        if r.get("done") or (max_sim_s and t_sim >= max_sim_s):
            break
    wall = time.monotonic() - t0
    if last is not None:
        sc = ((last.get("now") or {}).get("score")) or (last.get("result") or {}).get("scores")
        out.update(score=sc, result=last.get("result"), practice_player=last.get("practice_player"),
                   done=bool(last.get("done")), t_sim=round(t_sim, 2))
    step_wall.sort()
    out.update(wall_s=round(wall, 1), steps=n_steps, seat_acts=n_acts,
               step_wall_ms_p50=round(1000 * step_wall[len(step_wall) // 2], 1) if step_wall else None,
               step_wall_ms_p99=round(1000 * step_wall[int(len(step_wall) * 0.99)], 1) if step_wall else None,
               cpu_s_seat_side=round(tree_cpu_s(os.getpid()) - c0, 1), cpu_s_practice_player=round(tree_cpu_s(pp_pid) - p0, 1),
               loadavg=os.getloadavg())
    out["wall_per_game_s"] = out["wall_s"]
    code, _ = post(base + "/close", {"id": wid})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--opponent", default="sumatra", choices=["sumatra", "coach"])
    ap.add_argument("--pp-cpus", default=None)
    ap.add_argument("--seat-cpus", default=None)
    ap.add_argument("--max-sim-s", type=float, default=0)
    ap.add_argument("--every", type=int, default=5, help="the seat program's control steps per /step")
    ap.add_argument("--pace", type=float, default=1.0)
    ap.add_argument("--first", default="you")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    pp_port = 18200 + os.getpid() % 1000
    pp, tree = start_pp_server(a.pp_cpus, a.pace, pp_port,
                               "coach:Coach" if a.opponent == "coach" else "champion:Champion")
    if a.seat_cpus:
        os.sched_setaffinity(0, cpu_list(a.seat_cpus))
    os.environ.update({"PRACTICE_PLAYER_URL": f"http://127.0.0.1:{pp_port}", "PRACTICE_WORLDS": "2",
                       "PRACTICE_PLAYER_TIMEOUT_S": "10", "RCB_ACTION_LEVEL": "high"})
    if os.path.isdir(os.path.join(REPO, "framework", "skilleval")):
        os.environ["PYTHONPATH"] = os.pathsep.join([REPO, os.path.join(REPO, "framework"), SPORT,
                                                    os.environ.get("PYTHONPATH", "")])
    from core import practice, spec as spec_mod, taskspec
    from core.sport import MatchConfig
    taskspec.reset()
    decl = spec_mod.load(PLUGIN)
    cfg = MatchConfig(sport="soccer_ssl", format="match", seats=("A",), seed=1, level=2, action_level="high")
    worlds = practice.Worlds(PLUGIN, cfg, "A", decl)
    srv = practice.make_server(worlds, practice.help_text(decl, worlds), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    rows = []
    try:
        for s in a.seeds:
            r = play(base, s, "practice_player", a.max_sim_s, a.every, pp.pid, a.first)
            r.update(player=a.opponent, pp_cpus=a.pp_cpus, seat_cpus=a.seat_cpus, pace=a.pace)
            rows.append(r)
            print(json.dumps(r), flush=True)
            if a.out:
                json.dump(rows, open(a.out, "w"), indent=1)
    finally:
        srv.shutdown()
        pp.terminate()
        try:
            pp.wait(20)
        except subprocess.TimeoutExpired:
            pp.kill()
        log = os.path.join(tree, "server.log")
        if a.out and os.path.exists(log):
            shutil.copy2(log, a.out + ".pplog")
    return rows


if __name__ == "__main__":
    main()
