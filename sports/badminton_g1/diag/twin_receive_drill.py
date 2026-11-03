"""G1TWIN (11-03): a receive policy trained on the GPU twin with the shuttle (diag/twin_receive_train.py), played in the
official world: the practice world in process (core/practice.py: the match's own simulator, referee and shuttle),
robot A runs the policy (numpy, twin_receive_train.NumpyActor) on the same observation function as in the twin
(twin_receive_train.obs_actor) with the shuttle's true state (no cameras: the twin example's perception), robot B is the
practice player (default the sport's, truthpartner:TruthPartner) and serves every point. Per serve: did A hit it,
where its return lands (court.py's flight; good = over the net and inside the far court), how the point ended, and the
twin's own prediction for the same serve (the serve's launch state as the match recorded it, for the parity of the two
worlds on the same shots).

    python3 diag/twin_receive_drill.py --policy policy.npz --seed 1 --points 40 --out O.json   [--policy none: rest]

The match's Python (MuJoCo 3.3.7, numpy); no torch needed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (HERE, os.path.join(SPORT, "seat"), os.path.join(SPORT, "practice_player"), SPORT, ROOT,
          os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ["PYTHONPATH"] = os.pathsep.join([ROOT, os.path.join(ROOT, "framework"), SPORT] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x])

import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--policy", default="none")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--points", type=int, default=40)
ap.add_argument("--pp", default=os.environ.get("PP_CLASS", ""), help="practice player module:Class (default: the "
                "sport's)")
ap.add_argument("--stance", default=None, help="x,y: A's receiving stance in its right court (mirrored for the left)")
ap.add_argument("--max-steps", type=int, default=200000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.pp:
    os.environ["PRACTICE_PLAYER_LOCAL"] = a.pp
else:
    import tomllib
    os.environ["PRACTICE_PLAYER_LOCAL"] = tomllib.load(open(os.path.join(SPORT, "sport.toml"), "rb"))[
        "devworld"]["practice_player"]["player"]

from core.practice import PracticeWorld  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

import court as C  # noqa: E402
import match as MT  # noqa: E402
import twin_receive_train as RE  # noqa: E402

PLUGIN = os.path.join(SPORT, "plugin.py")
cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=a.seed, first="B", slowdown=1.0,
                  action_level="low")
w = PracticeWorld(PLUGIN, cfg, "A", "practice_player", a.seed)
g = w.m.g
MT.MAX_POINTS = 10 ** 6
MT.MAX_HITS = 10 ** 6
MT.WIN_POINTS = MT.CAP_POINTS = 10 ** 6                    # no game end: the drill counts serves
g.next_server = lambda: 1                                 # the practice player serves every point
if a.stance:
    x, y = (float(v) for v in a.stance.split(","))
    print(json.dumps({"stance": g.set_stance(0, {"right": [x, y], "left": [-x, y]})}), flush=True)

actor = None if a.policy == "none" else RE.NumpyActor(a.policy)
W0 = g.worlds[0]
arb, rig = W0.arb, W0.rig
from bodies.gpu.chain import Chain  # noqa: E402
rest = np.asarray(Chain.from_json(os.path.join(SPORT, "seat", "g1_badminton_chain.json")).rest_q, float)
kp = np.asarray(arb.open_kp, float).copy()
kd = np.asarray(arb.open_kd, float).copy()
kp[:12], kd[:12] = RE.LEG_KP, RE.LEG_KD
last = np.zeros((1, len(RE.ACT_IDX)))
rk_prev = None
pred = None                                               # (through, t_through at the step it was made, step made)
cur = None
serves, t0 = [], time.time()
prev_shots = 0
n_points = 0


def predict_through(p, v, z):
    """court.py's flight (1 ms, float64) to where it first comes down through z: (point, t) or (zeros, -1)."""
    p, v = tuple(float(x) for x in p), tuple(float(x) for x in v)
    t = 0.0
    for _ in range(8000):
        p1, v1 = C.sh_step(p, v)
        t += C.SHUTTLE_DT
        if v1[2] < 0 and p[2] > z >= p1[2]:
            f = (p[2] - z) / (p[2] - p1[2])
            return np.array([p[0] + f * (p1[0] - p[0]), p[1] + f * (p1[1] - p[1]), z]), t - C.SHUTTLE_DT + f * \
                C.SHUTTLE_DT
        if p1[2] <= 0:
            break
        p, v = p1, v1
    return np.zeros(3), -1.0


def return_of(pos, v_out):
    P, V, how = C.predict(pos, v_out)
    if how != "floor":
        return {"kind": how, "good": False}
    a_, b_ = (P[-2] if len(P) > 1 else np.asarray(pos)), P[-1]
    f = a_[2] / (a_[2] - b_[2]) if a_[2] != b_[2] else 1.0
    L = a_ + f * (b_ - a_)
    return {"kind": "land", "land": [round(float(L[0]), 3), round(float(L[1]), 3)],
            "good": bool(C.COURT.in_court(L[0], L[1], +1))}


try:
    for _ in range(a.max_steps):
        d = W0.data
        j, v_ = rig.fqadr, rig.fvadr
        c = d.site_xpos[W0.site].copy()
        rk_vel = np.zeros(3) if rk_prev is None else (c - rk_prev) / 0.01
        sh = g.sh
        mine = bool(sh.live and sh.hitter == 0)
        if mine and pred is None:
            th, tt = predict_through(sh.p, sh.v, RE.CONTACT_Z)
            pred = (th, tt, g.k)
        if not mine:
            pred = None
        th, tt = (pred[0], (pred[1] - (g.k - pred[2]) * 0.01) if pred[1] > 0 else 0.0) if pred else (np.zeros(3), 0.0)
        st = {"root_quat": d.qpos[j + 3:j + 7][None].copy(), "root_ang_vel": d.qvel[v_ + 3:v_ + 6][None].copy(),
              "root_pos": d.qpos[j:j + 3][None].copy(), "joint_pos": d.qpos[arb.qadr][None].copy(),
              "joint_vel": d.qvel[arb.vadr][None].copy(), "rest": rest, "racket_pos": c[None],
              "racket_vel": rk_vel[None], "shuttle_pos": np.asarray(sh.p, float)[None],
              "shuttle_vel": np.asarray(sh.v, float)[None], "mine": np.array([mine]), "through": th[None],
              "t_through": np.array([tt])}
        if actor is not None:
            obs = RE.obs_actor(st, last)
            act = np.clip(actor(obs), -2.0, 2.0)
        else:
            act = np.zeros((1, len(RE.ACT_IDX)))
        last = act
        rows = RE.rows_of(act, rest)
        body = {"type": "plan", "groups": ["legs", "waist", "arms"], "q": rows.tolist(), "kp": kp.tolist(),
                "kd": kd.tolist()}
        # the serve coming to A: its launch state (the server's hit, A's frame) for the twin's replay
        if mine and cur is None:
            hs = [s for s in g.shots if s["side"] == 1]
            cur = {"point": g.leg.get("point"), "k": int(g.k), "p": [float(x) for x in sh.p],
                   "v": [float(x) for x in sh.v], "right": bool(g.leg.get("right")), "hit": False,
                   "dmin": 9.0, "pelvis": [float(x) for x in d.qpos[j:j + 3]],
                   "quat": [float(x) for x in d.qpos[j + 3:j + 7]]}
        if cur is not None and mine:
            cur["dmin"] = min(cur["dmin"], float(np.linalg.norm(c - np.asarray(sh.p))))
        rk_prev = c
        n0 = len(g.points)
        r = w.step({"acts": [body], "n": 1})
        for s in g.shots[prev_shots:]:
            if s["side"] == 0 and cur is not None and not cur["hit"]:
                cur["hit"] = True
                cur["hit_pos"] = s["pos"]
        prev_shots = len(g.shots)
        if cur is not None and cur["hit"] and "v_out" not in cur:
            cur["v_out"] = [float(x) for x in g.sh.v] if g.sh.live else None
            cur["pos_after"] = [float(x) for x in g.sh.p]
            if cur["v_out"] is not None:
                cur["ret"] = return_of(cur["pos_after"], cur["v_out"])
        if len(g.points) > n0 or r.get("done"):
            for p in g.points[n0:]:
                if cur is not None:
                    cur["how"] = p["how"]
                    cur["winner"] = p["winner"]
                    serves.append(cur)
                    cur = None
                pred = None
            n_points += len(g.points) - n0
            if n_points % 10 == 0:
                print("points", n_points, "wall", round(time.time() - t0), flush=True)
        if n_points >= a.points or r.get("done"):
            break
finally:
    w.close() if hasattr(w, "close") else None

n = len(serves)
hit = sum(1 for s in serves if s["hit"])
good = sum(1 for s in serves if s.get("ret", {}).get("good"))
won = sum(1 for s in serves if s.get("winner") == 0)
out = {"args": vars(a), "n": n, "hit": hit, "good": good, "won": won, "serves": serves, "score": list(g.score),
       "wall_s": round(time.time() - t0, 1), "pp": os.environ["PRACTICE_PLAYER_LOCAL"]}
json.dump(out, open(a.out, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(json.dumps({k: out[k] for k in ("n", "hit", "good", "won", "wall_s")}), flush=True)
os._exit(0)
