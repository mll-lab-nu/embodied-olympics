"""G1PPTWIN (11-03), platform diagnostics: the practice player's receive of given serves in the official world. A
practice world with the shuttle machine (opponent none; /set scenes: each serve's launch state, the robot at the
practice player's receive stance of that court), robot A = a practice-player class (e.g. twinstroke:TwinStrokePartner
or truthpartner:TruthPartner) in this process, called every --every control steps, the shuttle's true state injected
into its state as the practice world gives it to the practice player. Per serve: hit, good (the machine's point is a
good return), falls.

    python3 diag/pptwin_recv.py --flights flights.json --reps 2 --cls twinstroke:TwinStrokePartner --every 1 --out O.json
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

ap = argparse.ArgumentParser()
ap.add_argument("--flights", required=True)
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--cls", default="twinstroke:TwinStrokePartner")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--only", default="", help="comma list of flight classes")
ap.add_argument("--max-steps", type=int, default=2000000)
ap.add_argument("--out", required=True)
a = ap.parse_args()

from core.practice import PracticeWorld  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from core.episode import load_plugin  # noqa: E402
import rally as RL  # noqa: E402

PLUGIN = os.path.join(SPORT, "plugin.py")
STANCE = {True: (0.268 + 0.15, -1.6 + 0.3), False: (-0.768 - 0.05, -1.6)}
fl = json.load(open(a.flights))
if a.only:
    keep = set(a.only.split(","))
    fl = [f for f in fl if f["cls"] in keep]
scenes = []
for r in range(a.reps):
    for f in fl:
        st = STANCE[bool(f["right"])]
        scenes.append({"launch": {"pos": f["p0"], "vel": f["v0"]}, "stance": [st[0], st[1]], "_cls": f["cls"],
                       "_right": bool(f["right"])})
cfg = MatchConfig(sport="badminton_g1", format="match", seats=("A",), seed=a.seed, first="A", slowdown=1.0,
                  action_level="low")
w = PracticeWorld(PLUGIN, cfg, "A", "none", a.seed)
m = w.m
g = m.g
sport = load_plugin(PLUGIN)
mod, cls = a.cls.split(":")
P = getattr(importlib.import_module(mod), cls)(sport.spec(m.cfg, "A", m), "A", a.seed)
queue = list(scenes)


def refill():
    global queue
    take, queue = queue[:150], queue[150:]
    if take:
        w.set({"scenes": [{k: v for k, v in s.items() if not k.startswith("_")} for s in take]})


refill()
res, t0 = [], time.time()
idx = 0
n_q = 150
prev_shots = 0
down_prev = False
falls = 0
cur_fall = False
try:
    for _ in range(a.max_steps):
        acts = []
        if g.k % a.every == 0:
            st = w.state("A")
            s2 = dict(st)
            s2.setdefault("step", int(g.k))
            rb = dict(s2.get("robot") or {})
            rb["practice_truth"] = {"shuttle_pos": [round(float(x), 4) for x in RL.to_side(0, g.sh.p)],
                                    "shuttle_vel": [round(float(x), 4) for x in RL.to_side(0, g.sh.v)],
                                    "live": bool(g.sh.live), "step": int(g.k)}
            s2["robot"] = rb
            body = P.act({"state": {"seat": "A", **s2}, "observation": {}})
            if body is not None and body.get("type") != "stance":
                acts.append(body)
        n0 = len(g.points)
        w.step({"acts": acts, "n": 1})
        dn = bool(g.down[0])
        if dn and not down_prev:
            cur_fall = True
        down_prev = dn
        if len(g.points) > n0:
            for p in g.points[n0:]:
                if idx < len(scenes):
                    sc = scenes[idx]
                    hit = any(s["side"] == 0 for s in g.shots if s["point"] == p["point"])
                    res.append({"cls": sc["_cls"], "right": sc["_right"], "hit": hit, "good": p["winner"] == 0,
                                "how": p["how"], "fell": cur_fall})
                idx += 1
                cur_fall = False
            if idx >= n_q - 10 and queue:
                refill()
                n_q += 150
            if idx % 20 == 0:
                print("serves", idx, "good", sum(r["good"] for r in res), "wall", round(time.time() - t0), flush=True)
        if idx >= len(scenes):
            break
finally:
    w.close() if hasattr(w, "close") else None
by = {}
for r in res:
    b = by.setdefault(r["cls"], [0, 0, 0])
    b[0] += 1
    b[1] += int(r["good"])
    b[2] += int(r["hit"])
out = {"args": vars(a), "n": len(res), "good": sum(r["good"] for r in res), "hit": sum(r["hit"] for r in res),
       "falls": sum(r["fell"] for r in res), "by_cls": by, "res": res, "wall_s": round(time.time() - t0, 1),
       "tstats": {k: v for k, v in (getattr(P, "tstats", {}) or {}).items() if k != "ctl_s"}}
json.dump(out, open(a.out, "w"))
print(json.dumps({k: out[k] for k in ("n", "good", "hit", "falls", "wall_s")}), flush=True)
os._exit(0)
