"""G1PPTWIN (11-03), platform diagnostics: practice-world games in process (core/practice.py: the match's simulator,
referee, cameras), robot A = a joint-layer program in this process, robot B = the practice player (a class, called
every --pp-every control steps through the practice world's own practice-player path, with the shuttle's true state
in its state as sport.toml truth_state declares). Natural serving order; a game to 11 (the match's rule) or
--points points. Per point: who served, every shot (side, k, its pelvis), how it ended; B's falls and its farthest
pelvis towards the net. diag/pptwin_agg.py turns the files into receive / third-stroke / point-share tables.

    python3 diag/pptwin_games.py --seed 1 --pp twinstroke:TwinStrokePartner --pp-every 1 --out O.json
        [--a-class engref:EngReference | truthpartner:TruthPartner (A then reads the true state too) |
         twinstroke:TwinStrokePartner] [--points N] [--first A|B]

A = engref:EngReference sees through its cameras (frames every 2 steps, as diag/rallydiag); a practice-player class
on A gets the true state injected into A's own state (a head-to-head of two practice players).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (os.path.join(SPORT, "practice_player"), SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("RO_PP_TRUTH", "1")

import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--points", type=int, default=0, help="0: a game to 11 (the match's rule)")
ap.add_argument("--first", default=None, help="A / B (default: by seed parity, B on odd seeds)")
ap.add_argument("--a-class", default="engref:EngReference")
ap.add_argument("--pp", default="truthpartner:TruthPartner")
ap.add_argument("--pp-every", type=int, default=2)
ap.add_argument("--max-steps", type=int, default=400000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.environ["PRACTICE_PLAYER_LOCAL"] = a.pp

from core.practice import PracticeWorld  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from core.episode import load_plugin  # noqa: E402

import match as MT  # noqa: E402
import rally as RL  # noqa: E402

PLUGIN = os.path.join(SPORT, "plugin.py")
first = a.first or ("B" if a.seed % 2 else "A")
cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=a.seed, first=first, slowdown=1.0,
                  action_level="low")
w = PracticeWorld(PLUGIN, cfg, "A", "practice_player", a.seed)
w.pp_every = int(a.pp_every)
m = w.m
g = m.g
if a.points:
    MT.WIN_POINTS = MT.CAP_POINTS = 10 ** 6
    MT.MAX_POINTS = a.points
sport = load_plugin(PLUGIN)
mod, cls = a.a_class.split(":")
ACls = getattr(importlib.import_module(mod), cls)
A = ACls(sport.spec(m.cfg, "A", m), "A", a.seed + 100000)
a_is_pp = hasattr(A, "act") and not hasattr(A, "see")
A_TRUTH = a_is_pp
A_every = int(round(getattr(A, "every_s", 0.02) / 0.01)) if a_is_pp else 1
t0 = time.time()
results, n_done = [], 0
down_prev = [False, False]
falls = [0, 0]
max_y = [-9.0, -9.0]
prev_shots = 0
shot_pel = {}
pp_ctl = []
try:
    for _ in range(a.max_steps):
        st = w.state("A")
        acts = []
        if a_is_pp:
            if g.k % A_every == 0:
                o = w.observe_seat("A", {}) if not A_TRUTH else {"now": st, "observation": {}}
                s2 = dict(o["now"])
                s2.setdefault("step", int(g.k))
                rb = dict(s2.get("robot") or {})
                rb["practice_truth"] = {"shuttle_pos": [round(float(x), 4) for x in RL.to_side(0, g.sh.p)],
                                        "shuttle_vel": [round(float(x), 4) for x in RL.to_side(0, g.sh.v)],
                                        "live": bool(g.sh.live), "step": int(g.k)}
                s2["robot"] = rb
                body = A.act({"state": {"seat": "A", **s2}, "observation": o.get("observation") or {}})
                if body is not None:
                    acts.append(body)
        else:
            sk = A.shot_key({**st, "step": g.k})
            if A.toss_key({**st, "step": g.k}) is not None and g.k % 2 == 0:
                o = w.observe_seat("A", {})
                A.see_toss(o["observation"], {**o["now"], "step": g.k})
            if sk is not None and g.k % 2 == 0:
                o = w.observe_seat("A", {})
                A.see(o["observation"], {**o["now"], "step": g.k})
            body = A.decide({**st, "step": g.k})
            if body is not None:
                acts.append(body)
        n0 = len(g.points)
        r = w.step({"acts": acts, "n": 1})
        for s in (0, 1):
            dn = bool(g.down[s])
            if dn and not down_prev[s]:
                falls[s] += 1
            down_prev[s] = dn
            y = float(g.worlds[s].robot_state(0)["y"])
            if g.leg.get("state") in ("served", "rally", "tossed"):
                max_y[s] = max(max_y[s], y)
        for sh in g.shots[prev_shots:]:
            rs = g.worlds[sh["side"]].robot_state(0)
            sh["pel"] = [round(rs["x"], 3), round(rs["y"], 3)]
        prev_shots = len(g.shots)
        if len(g.points) > n0 or r.get("done"):
            for p in g.points[n0:]:
                ss = [{k: s.get(k) for k in ("side", "k", "serve", "pos", "speed", "pel")} for s in g.shots
                      if s["point"] == p["point"]]
                results.append({"point": p["point"], "how": p["how"], "winner": p["winner"], "server": p.get("server"),
                                "fault": p.get("fault"), "let": p.get("let"), "step": p["step"], "shots": ss})
            n_done += len(g.points) - n0
            if n_done % 5 == 0:
                print("points", n_done, "score", list(g.score), "wall", round(time.time() - t0), flush=True)
        if r.get("done") or g.done or (a.points and n_done >= a.points):
            break
finally:
    ts = None
    try:
        pp_players = list(getattr(w.pp, "players", {}).values())
        if pp_players and hasattr(pp_players[0], "tstats"):
            t = pp_players[0].tstats
            cs = np.asarray(t["ctl_s"] or [0.0])
            ts = {"calls": t["calls"], "active_calls": t["active_calls"], "takeovers": t["takeovers"],
                  "ctl_ms_p50": round(1e3 * float(np.percentile(cs, 50)), 3),
                  "ctl_ms_p99": round(1e3 * float(np.percentile(cs, 99)), 3), "ctl_ms_max": round(1e3 * float(cs.max()), 3)}
    except Exception as e:  # noqa: BLE001
        ts = {"err": str(e)}
    w.close() if hasattr(w, "close") else None

out = {"args": vars(a), "first": first, "results": results, "score": list(g.score), "winner": g.winner,
       "falls": falls, "max_pelvis_y": max_y, "pp_info": dict(w.pp_info or {}), "pp_timing": ts,
       "wall_s": round(time.time() - t0, 1), "steps": int(g.k)}
json.dump(out, open(a.out, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(json.dumps({k: out[k] for k in ("score", "winner", "falls", "max_pelvis_y", "pp_info", "pp_timing", "wall_s")}),
      flush=True)
os._exit(0)
