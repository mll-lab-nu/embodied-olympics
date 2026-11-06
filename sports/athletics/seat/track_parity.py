"""Parity of the track twin (seat/lib/track_gpu.py TrackTwin) with the match world (track.World on MuJoCo 3.3.7),
the same initial conditions, many seeded episodes. Three trials:

  referee  seeded episodes of the match world that raise every rule (a start movement before and after the gun, a
           robot leaving its lane, falling and staying down, a hurdle knocked over, a leg beside a hurdle, a hurdle
           touched by hand, another lane's hurdle touched, the finish): each episode's start state goes to a twin world
           by cross-world state transfer (track_twin_model.match_snapshot -> TrackTwin.load), then the twin's referee
           reads the match's own states, physics step by physics step (the twin's MuJoCo Warp kinematics and contacts
           of those states): the events (kind, control step, rule, hurdle, finish time) must be the same;
  physics  the same episodes run free on both sides from the same start state and the same plan rows: the match
           world against the twin's own physics (float32 MuJoCo Warp): the pelvis and joints while the robot stands
           or leans (resting contact), and the outcomes (the same events, the hurdle down or not);
  hurdle   the knock-over force: a horizontal push at the bar's top centre of a standing hurdle, from below to above
           the toppling force (track.toppling_force()), held for 0.6 s: down or not and the hinge's angle on both
           sides.
The episodes take the scenarios in turn (SCENARIOS, FORMAT): the 100 m and the 110 m hurdles alone, and the
110 m hurdles duel (robot A in lane 5 touching a hurdle of lane 4, robot B standing in lane 4: both robots in each
world, recorded and compared). Robot A takes the scenario's rows; a duel's robot B none (it stands, as in the match).
The events are compared robot by robot; the tolerances are TOL. Measured (11-06): 72 episodes on the CPU (the kit's
image, no GPU) and 288 on an RTX PRO 6000: the referee the same events in every episode; run free, the same
disqualifications and finishes in every episode, every event the same in 72 / 72 (CPU) and 281 / 288 (GPU), the
standing pelvis within 0.017 / 0.044 mm, the joints within 3.0e-5 / 5.5e-5 rad; the hurdle 5 / 5 the same, the hinge
within 8.1e-7 rad.

    /opt/train/bin/python seat/track_parity.py --n 48 --out report.json --device cpu   (RO_MATCH_PYTHON: the match's
                                                                                       python3 with MuJoCo 3.3.7)
The match side runs in a subprocess with the match's Python (--cpu-side), in parallel processes (--procs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
LIB = os.path.join(HERE, "lib")
for _p in (LIB, SPORT, ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCENARIOS = ("start", "limp", "lane", "knock", "arm", "beside", "other_lane", "finish", "down")
FORMAT = {"start": "100m", "limp": "100m", "lane": "100m", "knock": "110mh", "arm": "110mh", "beside": "110mh",
          "other_lane": "110mh-duel", "finish": "110mh", "down": "100m"}
TOL = {"referee_same_events": 1.0, "referee_finish_time_s": 0.0005,
       "physics_stand_pelvis_mm": 0.5, "physics_stand_joint_rad": 0.001, "physics_same_events": 0.85,
       "physics_same_rules": 0.9, "physics_hurdle_down_agree": 0.9,
       "hurdle_down_agree": 1.0, "hurdle_angle_rad": 0.02}
RULE_EVENTS = ("disqualified", "dnf", "finish", "hurdle_down", "hurdle_passed", "reaction", "down", "up")
COVER = ("disqualified:TR16.8", "disqualified:TR17.3.1", "disqualified:TR22.6.1", "disqualified:TR22.6.2",
         "disqualified:TR22.6.3", "dnf:down", "finish", "hurdle_down", "hurdle_passed", "reaction", "down")
# the events the match side must raise when every scenario runs at least once (else a scenario tests nothing)


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


# ------------------------------------------------------------------------------------------------ episodes
def specs(n: int, seed: int = 0) -> list[dict]:
    """n episode specs, the scenarios in turn, each with its seeded numbers."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        sc = SCENARIOS[i % len(SCENARIOS)]
        s = {"i": i, "scenario": sc, "fmt": FORMAT[sc], "lane": 5 if sc == "other_lane" else 4,
             "hold_s": float(rng.uniform(1.2, 2.2)), "u": rng.uniform(size=8).tolist()}
        out.append(s)
    return out


def _rows(T, s, k0, ctrl):
    """The scenario's plan rows (K, 29; NaN: no new rows, the group keeps its plan or its stand) and gains."""
    sc, u = s["scenario"], s["u"]
    K = s["steps"]
    rows = np.full((K, 29), np.nan)
    kp = np.full((K, 29), np.nan)
    kd = np.full((K, 29), np.nan)
    if sc == "start":                    # a lean of the ankles and hips from a time around 'set' and the gun
        k1 = s["k_lean"]
        for k in range(k1, K):
            a = min(1.0, (k - k1) / 40.0)
            r = ctrl["stand"].copy()
            r[[4, 10]] += a * (0.05 + 0.15 * u[1])           # the ankles' pitch: the body leans forwards
            r[[0, 6]] -= a * 0.1 * u[2]
            rows[k] = r
    elif sc in ("limp", "down"):         # the legs give way (zero gains): the robot falls
        k1 = s["k_lean"]
        rows[k1:, :12] = ctrl["stand"][:12]
        kp[k1:, :12], kd[k1:, :12] = 0.0, 0.5
    return rows, kp, kd


def _pose_at(T, w, r, geom, target, pitch_deg=0.0):
    """(tests/test_athletics.py pose_at) the robot so that collision geom `geom` is centred at target, at rest."""
    import mujoco
    d = w.d
    a = math.radians(pitch_deg) / 2
    d.qpos[r.rq + 3:r.rq + 7] = [math.cos(a), 0.0, math.sin(a), 0.0]
    d.qvel[r.rv:r.rv + 6] = 0.0
    mujoco.mj_kinematics(w.m, d)
    g = w.m.geom(r.prefix + geom).id
    d.qpos[r.rq:r.rq + 3] += np.asarray(target) - d.geom_xpos[g]
    mujoco.mj_forward(w.m, d)
    r.st["front"] = w.torso_front(r)


def _practice_place(T, w, r, x, gun_now=True):
    """plugin.Athletics.practice_set on a bare world: the robot standing at pelvis x, the gun at the next step."""
    import mujoco
    w._place(r, float(x))
    mujoco.mj_forward(w.m, w.d)
    dist = float(w.ev["distance"])
    r.st.update(status="running" if w.k >= w.gun_k else "marks", time=None, reason=None, down_since=None,
                start_move=w.k if w.k >= w.set_k else None, finish_k=None,
                cleared=sum(1 for h in w.hurdles[r.lane] if float(x) > h["x"] + T.BAR["depth"]),
                front=w.torso_front(r))
    r.st["progress"] = max(0.0, min(r.st["front"], dist))
    if gun_now and w.k < w.gun_k:
        w.gun_k = w.k + 1
        w.set_k = min(w.set_k, w.k)
        for q in w.runners.values():
            q.st["start_move"] = w.k if q.st["start_move"] is None else q.st["start_move"]


def _setup(T, s):
    """The match world of an episode after its setup (placements and kicks), its runner, its plan rows."""
    import track_twin_model as TM
    f = TM.fmt_of(s["fmt"])
    lanes = {"A": s["lane"]} if len(f["lanes"]) == 1 else {"A": s["lane"], "B": [n for n in f["lanes"]
                                                                                    if n != s["lane"]][0]}
    sides = list(TM.robot_names(s["fmt"]))
    w = T.World(f["event"], lanes, 1000 + s["i"], 1, [round(s["hold_s"] / T.CONTROL_DT) * T.CONTROL_DT], "low")
    r = w.runner("A")
    u, sc = s["u"], s["scenario"]
    hx = T.EVENTS[w.event_name]["hurdles"]
    s["steps"] = 150
    if sc == "start":
        s["k_lean"] = int(w.set_k - w.k + (u[0] - 0.3) * (w.gun_k - w.set_k + 40))
        s["steps"] = int(w.gun_k - w.k + 60)
    elif sc == "limp":
        s["k_lean"] = int(w.set_k - w.k + 5 + u[0] * (w.gun_k - w.set_k + 20))
        s["steps"] = int(w.gun_k - w.k + 80)
    elif sc == "down":
        _practice_place(T, w, r, 5.0 + 60 * u[0])
        s["k_lean"] = 2
        s["steps"] = 1300                          # the fall, then 10 s down: did not finish
    elif sc == "lane":
        _practice_place(T, w, r, 5.0 + 60 * u[0])
        w.d.qvel[r.rv + 1] = (1 if u[1] < 0.5 else -1) * (0.8 + 1.5 * u[2])
        s["steps"] = 150
    elif sc == "knock":
        i = int(u[0] * len(hx))
        _practice_place(T, w, r, hx[i] - 2.0)
        w.d.qpos[r.rq] += hx[i] - (0.02 + 0.08 * u[1]) - w.toes(r)
        w.d.qvel[r.rv] = 0.8 + 1.4 * u[2]
        import mujoco
        mujoco.mj_forward(w.m, w.d)
        r.st["front"] = w.torso_front(r)
        s["steps"] = 100
    elif sc == "arm":
        i = int(u[0] * len(hx))
        _practice_place(T, w, r, hx[i] - 1.0)
        _pose_at(T, w, r, "left_wrist_yaw_link_sc0", [hx[i] - 0.02 - 0.03 * u[1], r.y0 + 0.4 * (u[2] - 0.5),
                                                      T.HURDLE_H - 0.02 - 0.02 * u[3]], pitch_deg=60)
        w.d.qvel[r.rv] = 0.3 + 0.5 * u[4]
        s["steps"] = 40
    elif sc == "beside":
        i = int(u[0] * len(hx))
        _practice_place(T, w, r, hx[i] - 1.0)
        side = 1 if u[1] < 0.5 else -1
        g = "left_knee_link_sc0" if side > 0 else "right_knee_link_sc0"
        _pose_at(T, w, r, g, [hx[i] + 0.01 - 0.06 * u[2], r.y0 + side * (0.62 + 0.05 * u[3]), 0.05 + 0.05 * u[4]])
        s["steps"] = 30
    elif sc == "other_lane":
        i = int(u[0] * len(hx))
        _practice_place(T, w, r, hx[i] - 1.0)
        yo = T.lane_y(4) - T.BAR["width"] / 2 + 0.03 + 0.05 * u[1]           # just inside lane 4's bar end
        # the foot's strike box (the hurdles touch the robot's contact bits 4 and 8, not the foot spheres) in the bar
        _pose_at(T, w, r, "left_foot_strike", [hx[i] + 0.005 + 0.01 * u[2], yo, 0.05 + 0.02 * u[3]])
        w.gun_k = w.k                              # the gun has gone: running from the first physics step (the
        r.st["status"] = "running"                 # contact rules judge running robots only)
        s["steps"] = 30
    elif sc == "finish":
        dist = T.EVENTS[w.event_name]["distance"]
        _practice_place(T, w, r, dist - 0.4 - 0.8 * u[0])
        w.d.qvel[r.rv] = 1.0 + 2.0 * u[1]
        import mujoco
        mujoco.mj_forward(w.m, w.d)
        s["steps"] = 120
    ctrl = {"stand": np.asarray(r.arb.target(), float)}
    a = _rows(T, s, w.k, ctrl)                     # robot A's; a duel's robot B gets none (NaN: it stands)
    rows, kp, kd = (np.full((s["steps"], len(sides), 29), np.nan) for _ in range(3))
    rows[:, 0], kp[:, 0], kd[:, 0] = a
    return w, sides, rows, kp, kd


class _Recorder:
    """track.mujoco with mj_step recording the robot's and its hurdles' state before each physics step (mj_step's
    positions are those before its integration: what the referee reads after it)."""

    def __init__(self, mj, w, runners, lanes):
        self.mj, self.w, self.runners = mj, w, runners
        self.hq = {n: [h["q"] for h in w.hurdles[n]] for n in lanes if n in w.hurdles}
        self.hv = {n: [h["v"] for h in w.hurdles[n]] for n in lanes if n in w.hurdles}
        self.pre = []

    def __getattr__(self, a):
        return getattr(self.mj, a)

    def state(self):
        d = self.w.d
        q = np.concatenate([np.r_[d.qpos[r.rq:r.rq + 7], d.qpos[r.jq]] for r in self.runners])
        v = np.concatenate([np.r_[d.qvel[r.rv:r.rv + 6], d.qvel[r.jv]] for r in self.runners])
        hq = np.concatenate([d.qpos[self.hq[n]] for n in sorted(self.hq)]) if self.hq else np.zeros(0)
        hv = np.concatenate([d.qvel[self.hv[n]] for n in sorted(self.hv)]) if self.hv else np.zeros(0)
        return np.r_[q, hq], np.r_[v, hv]

    def mj_step(self, m, d):
        self.pre.append(self.state())
        return self.mj.mj_step(m, d)


def _cpu_one(args):
    s, record = args
    import track as T
    import track_twin_model as TM
    w, sides, rows, kp, kd = _setup(T, s)
    snap = TM.match_snapshot(w, sides)
    runners = [w.runner(x) for x in sides]
    r = runners[0]
    lanes = TM.fmt_of(s["fmt"])["lanes"]
    rec = _Recorder(T.mujoco, w, runners, lanes)
    k0, n0 = w.k, len(w.events)
    pre, post, pelvis, joints = [], [], [], []
    real = T.mujoco
    T.mujoco = rec
    try:
        for k in range(s["steps"]):
            if w.stopped or w.done:
                break
            for ri, rr in enumerate(runners):
                R_ = rows[:, ri]
                fin = np.isfinite(R_[k])
                if fin.any() and (k == 0 or not np.isfinite(R_[k - 1]).any() or (k - _first(R_, k)) % 2 == 0):
                    groups = [g for g, ix in T.GROUPS.items() if fin[ix].all()]
                    ix = np.concatenate([T.GROUPS[g] for g in groups])
                    nxt = R_[k:k + 2][:, ix]
                    nxt = nxt[np.isfinite(nxt).all(-1)]
                    kw = {}
                    if np.isfinite(kp[k, ri][ix]).all():
                        kw = {"kp": kp[k, ri][ix], "kd": kd[k, ri][ix]}
                    why = rr.arb.plan(w.d, groups, nxt, **kw)
                    assert why is None, (s["scenario"], k, why)
            rec.pre = []
            w.advance()
            if record:
                pre.append(np.stack([np.r_[a, b] for a, b in rec.pre]))
                q, v = rec.state()
                post.append(np.r_[q, v])
            pelvis.append(np.array(w.d.qpos[r.rq:r.rq + 3], float))
            joints.append(np.array(w.d.qpos[r.jq], float))
    finally:
        T.mujoco = real
    ev = []
    for e in w.events[n0:]:
        if e["ev"] in ("race_over", "on_your_marks"):
            continue
        x = {"ev": e["ev"], "k": int(e["k"] - w.race_k0)}
        if "side" in e and e["ev"] not in ("set", "gun"):
            x["robot"] = e["side"]
        if "rule" in e:
            x["rule"] = e["rule"]
        if "hurdle" in e:
            x["hurdle"] = int(e["hurdle"])
        if "time" in e:
            x["time"] = float(e["time"])
        if e["ev"] == "dnf":
            x["rule"] = {"down": "down", "time limit": "time limit", "withdrew": "withdrew"}[e["why"]]
        ev.append(x)
    out = {"i": s["i"], "scenario": s["scenario"], "fmt": s["fmt"], "snap": snap, "rows": rows.tolist(),
           "kp": kp.tolist(), "kd": kd.tolist(), "events": ev, "n": len(pelvis),
           "pelvis": np.asarray(pelvis).tolist(), "joints": np.asarray(joints).tolist(),
           "race_k0": int(w.race_k0 - k0)}
    if record:
        out["pre"] = np.asarray(pre)
        out["post"] = np.asarray(post)
    return out


def _first(rows, k):
    j = k
    while j > 0 and np.isfinite(rows[j - 1]).any():
        j -= 1
    return j


def hurdle_cpu(fracs, seconds):
    """The knock-over force on the match world: hurdle 1 of lane 4, a push at the bar's top centre (fixed in the
    world, along +x), its torque about the hurdle's centre of mass updated every control step."""
    import mujoco
    import track as T
    out = []
    for fr in fracs:
        w = T.World("110mh", {"A": 4}, 0, 1, [2.0], "low")
        h = w.hurdles[4][0]
        b = h["body"]
        F = fr * T.toppling_force()
        p = np.array([h["x"], T.lane_y(4), T.HURDLE_H])
        ang = []
        for _ in range(int(round(seconds / T.CONTROL_DT))):
            w.d.xfrc_applied[b, :3] = [F, 0.0, 0.0]
            w.d.xfrc_applied[b, 3:] = np.cross(p - w.d.xipos[b], [F, 0.0, 0.0])
            w.advance()
            ang.append(float(w.d.qpos[h["q"]]))
        out.append({"frac": fr, "angle": ang})
    return {"res": out}


# ------------------------------------------------------------------------------------------------ the twin side
def _twins(eps, device):
    import track_gpu as TG
    by = {}
    for e in eps:
        by.setdefault(e["fmt"], []).append(e)
    return {f: (TG.TrackTwin(f, num_envs=len(es), device=device, log=True), es) for f, es in by.items()}


def replay(eps, device="cpu") -> dict:
    """The twin's referee on the match's own states (module docstring: trial referee)."""
    import mujoco_warp as mjw
    import torch
    import warp as wp
    out = {}
    for fmt, (tw, es) in _twins([e for e in eps if "pre" in e], device).items():
        n = len(es)
        ids = torch.arange(n, device=tw.dev)
        tw.load(ids, [e["snap"] for e in es])
        tw.log.clear()
        rq = torch.cat([torch.cat([tw.r_q7[i], tw.r_jq[i]]) for i in range(tw.n_robots)] +
                       ([tw.hq.flatten()] if tw.H else []))
        rv = torch.cat([torch.cat([tw.r_v6[i], tw.r_jv[i]]) for i in range(tw.n_robots)] +
                       ([tw.hv.flatten()] if tw.H else []))
        nq = len(rq)
        steps = max(e["n"] for e in es)
        pre = [np.asarray(e["pre"]) for e in es]
        post = [np.asarray(e["post"]) for e in es]
        if any(len(x) == 0 for x in pre):
            raise RuntimeError("an episode without steps")
        for c in range(steps):
            for j in range(tw.sub):
                X = np.stack([pre[i][min(c, es[i]["n"] - 1), j] for i in range(n)])
                with tw._in():
                    tw.qpos[:, rq] = torch.as_tensor(X[:, :nq], dtype=tw.qpos.dtype, device=tw.dev)
                    tw.qvel[:, rv] = torch.as_tensor(X[:, nq:], dtype=tw.qvel.dtype, device=tw.dev)
                    with wp.ScopedDevice(tw.wp_device):
                        mjw.kinematics(tw.wm, tw.wd)
                        mjw.collision(tw.wm, tw.wd)
                    tw._judge_physics(j + 1)
                tw._out()
            X = np.stack([post[i][min(c, es[i]["n"] - 1)] for i in range(n)])
            with tw._in():
                tw.qpos[:, rq] = torch.as_tensor(X[:, :nq], dtype=tw.qpos.dtype, device=tw.dev)
                tw.qvel[:, rv] = torch.as_tensor(X[:, nq:], dtype=tw.qvel.dtype, device=tw.dev)
                tw.k = tw.k + 1
                tw.ev.zero_()
                tw._referee()
            tw._out()
        for i, e in enumerate(es):
            out[e["i"]] = _events_of(tw.log, i, e["n"] - e["race_k0"])
    return out


def _events_of(log, w, kmax):
    """World w's events up to the match episode's last control step (race steps)."""
    ev = []
    for x in log:
        if x["world"] != w or x["k"] > kmax:
            continue
        y = {"ev": x["ev"], "k": x["k"]}
        for key in ("robot", "rule", "hurdle", "time"):
            if key in x:
                y[key] = x[key]
        ev.append(y)
    return ev


def free(eps, device="cpu") -> dict:
    """The same episodes run free in the twin (module docstring: trial physics)."""
    import torch
    out = {}
    for fmt, (tw, es) in _twins(eps, device).items():
        n = len(es)
        ids = torch.arange(n, device=tw.dev)
        tw.load(ids, [e["snap"] for e in es])
        tw.log.clear()
        steps = max(e["n"] for e in es)
        R = [np.asarray(e["rows"], float).reshape(len(e["rows"]), -1) for e in es]
        KP = [np.asarray(e["kp"], float).reshape(len(e["kp"]), -1) for e in es]
        KD = [np.asarray(e["kd"], float).reshape(len(e["kd"]), -1) for e in es]
        pel, jnt = [], []
        for c in range(steps):
            rows = np.stack([R[i][min(c, len(R[i]) - 1)] for i in range(n)])
            kp = np.stack([KP[i][min(c, len(KP[i]) - 1)] for i in range(n)])
            kd = np.stack([KD[i][min(c, len(KD[i]) - 1)] for i in range(n)])
            kp = np.where(np.isfinite(kp), kp, tw._plan_kp.cpu().numpy())
            kd = np.where(np.isfinite(kd), kd, tw._plan_kd.cpu().numpy())
            st = tw.step(torch.as_tensor(rows, dtype=torch.float32), kp=torch.as_tensor(kp, dtype=torch.float32),
                         kd=torch.as_tensor(kd, dtype=torch.float32))
            pel.append(st["root_pos"][:, 0].double().cpu().numpy())        # robot A
            jnt.append(st["joint_pos"][:, 0].double().cpu().numpy())
        pel, jnt = np.stack(pel, 1), np.stack(jnt, 1)
        for i, e in enumerate(es):
            out[e["i"]] = {"events": _events_of(tw.log, i, e["n"] - e["race_k0"]), "pelvis": pel[i, :e["n"]].tolist(),
                           "joints": jnt[i, :e["n"]].tolist()}
    return out


def hurdle_gpu(fracs, seconds, device="cpu") -> dict:
    import torch
    import track_gpu as TG
    n = len(fracs)
    tw = TG.TrackTwin("110mh", num_envs=n, device=device)
    tw.place(gun=2.0)
    b = tw.m.body("H4_0").id
    F = torch.as_tensor(fracs, dtype=torch.float32, device=tw.dev) * tw.R["hurdle"]["toppling_force"]
    p = torch.tensor([tw.R["events"]["110mh"]["hurdles"][0], tw.lane_y[4], tw.h_top], device=tw.dev)
    import warp as wp
    xipos = wp.to_torch(tw.wd.xipos)
    nan = torch.full((n, tw.n_robots, 29), float("nan"), device=tw.dev)
    ang = []
    for _ in range(int(round(seconds / tw.C))):
        with tw._in():
            f = torch.stack([F, torch.zeros_like(F), torch.zeros_like(F)], -1)
            tw.xfrc_applied[:, b, :3] = f
            tw.xfrc_applied[:, b, 3:] = torch.cross(p[None, :] - xipos[:, b].float(), f, dim=-1)
        tw._out()
        tw.step(nan)
        ang.append(tw.own_hurdle_q()[:, 0, 0].double().cpu().numpy())
    A = np.stack(ang, 1)
    return {"res": [{"frac": float(fr), "angle": A[i].tolist()} for i, fr in enumerate(fracs)]}


# ------------------------------------------------------------------------------------------------ the comparison
def _same(a, b, tol_t):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x["ev"] != y["ev"] or x["k"] != y["k"] or x.get("rule") != y.get("rule") or \
                x.get("hurdle") != y.get("hurdle"):
            return False
        if "time" in x and abs(x["time"] - y["time"]) > tol_t:
            return False
    return True


def _key(evs):
    """The rule events, robot by robot (each robot's in their order)."""
    return sorted((e for e in evs if e["ev"] in RULE_EVENTS), key=lambda e: e.get("robot", ""))


def compare(eps, rep_twin, free_twin, H) -> dict:
    out = {}
    if rep_twin:
        same = [_same(_key(e["events"]), _key(rep_twin[e["i"]]), TOL["referee_finish_time_s"]) for e in eps
                if e["i"] in rep_twin]
        kinds = sorted({x["ev"] + (":" + x["rule"] if "rule" in x else "") for e in eps for x in _key(e["events"])})
        bad = [{"i": e["i"], "scenario": e["scenario"], "match": _key(e["events"]), "twin": _key(rep_twin[e["i"]])}
               for e in eps if e["i"] in rep_twin and not _same(_key(e["events"]), _key(rep_twin[e["i"]]),
                                                                TOL["referee_finish_time_s"])]
        out["referee"] = {"n": len(same), "same_events": float(np.mean(same)), "kinds": kinds, "differ": bad[:10],
                          "uncovered": [c for c in COVER if c not in kinds] if len(eps) >= len(SCENARIOS) else []}
    if free_twin:
        st = [e for e in eps if e["scenario"] == "start"]
        dp, dj = [], []
        for e in st:
            g = free_twin[e["i"]]
            n = min(len(e["pelvis"]), len(g["pelvis"]))
            dp.append(float(np.abs(np.asarray(e["pelvis"][:n]) - np.asarray(g["pelvis"][:n])).max()) * 1000)
            dj.append(float(np.abs(np.asarray(e["joints"][:n]) - np.asarray(g["joints"][:n])).max()))
        rules = lambda evs: sorted({x["ev"] + ":" + x.get("rule", "") for x in evs  # noqa: E731
                                    if x["ev"] in ("disqualified", "dnf", "finish")})
        same = [_same(_key(e["events"]), _key(free_twin[e["i"]]["events"]), 0.02) for e in eps]
        same_r = [rules(e["events"]) == rules(free_twin[e["i"]]["events"]) for e in eps]
        down = [(any(x["ev"] == "hurdle_down" for x in e["events"]) ==
                 any(x["ev"] == "hurdle_down" for x in free_twin[e["i"]]["events"])) for e in eps
                if e["scenario"] == "knock"]
        out["physics"] = {"n": len(eps), "same_events": float(np.mean(same)), "same_rules": float(np.mean(same_r)),
                          "hurdle_down_agree": float(np.mean(down)) if down else None,
                          "stand_pelvis_mm": {"max": max(dp), "median": float(np.median(dp))} if dp else None,
                          "stand_joint_rad": {"max": max(dj), "median": float(np.median(dj))} if dj else None,
                          "by_scenario": {sc: float(np.mean([s_ for s_, e in zip(same_r, eps) if e["scenario"] == sc]))
                                          for sc in SCENARIOS if any(e["scenario"] == sc for e in eps)}}
    if H:
        hc, hg = H
        down_c = [max(r["angle"]) > math.radians(45) for r in hc["res"]]
        down_g = [max(r["angle"]) > math.radians(45) for r in hg["res"]]
        da = [float(np.abs(np.asarray(a["angle"]) - np.asarray(b["angle"])).max())
              for a, b in zip(hc["res"], hg["res"])]
        out["hurdle"] = {"fracs": [r["frac"] for r in hc["res"]], "down_match": down_c, "down_twin": down_g,
                         "down_agree": float(np.mean([a == b for a, b in zip(down_c, down_g)])),
                         "angle_rad_max": max(da), "angle_rad": da}
    return out


def check(rep: dict, tol: dict = TOL) -> list[str]:
    bad = []
    r, p, h = rep.get("referee"), rep.get("physics"), rep.get("hurdle")
    if r and r["same_events"] < tol["referee_same_events"]:
        bad.append(f"referee: same events {r['same_events']:.3f} < {tol['referee_same_events']}")
    if r and r.get("uncovered"):
        bad.append(f"referee: the match raised none of {r['uncovered']}")
    if p:
        x, t = p["stand_pelvis_mm"], tol["physics_stand_pelvis_mm"]
        if x and x["max"] > t:
            bad.append(f"physics: stand pelvis {x['max']:.2f} mm > {t}")
        x, t = p["stand_joint_rad"], tol["physics_stand_joint_rad"]
        if x and x["max"] > t:
            bad.append(f"physics: stand joints {x['max']:.4f} rad > {t}")
        if p["same_events"] < tol["physics_same_events"]:
            bad.append(f"physics: same events {p['same_events']:.3f} < {tol['physics_same_events']}")
        if p["same_rules"] < tol["physics_same_rules"]:
            bad.append(f"physics: same outcome {p['same_rules']:.3f} < {tol['physics_same_rules']}")
        x, t = p["hurdle_down_agree"], tol["physics_hurdle_down_agree"]
        if x is not None and x < t:
            bad.append(f"physics: hurdle down agreement {x:.3f} < {t}")
    if h:
        if h["down_agree"] < tol["hurdle_down_agree"]:
            bad.append(f"hurdle: down agreement {h['down_agree']:.3f}")
        if h["angle_rad_max"] > tol["hurdle_angle_rad"]:
            bad.append(f"hurdle: angle {h['angle_rad_max']:.4f} rad > {tol['hurdle_angle_rad']}")
    return bad


def _cpu_subprocess(kind: str, payload: dict, procs: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "in.json"), os.path.join(td, "out.json")
        z = os.path.join(td, "out.npz")
        with open(a, "w") as fh:
            json.dump(payload, fh)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([LIB, SPORT, ROOT, os.path.join(ROOT, "framework"), HERE] + [
            p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])}
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", kind, "--inp", a, "--out", b,
                        "--procs", str(procs)], check=True, env=env, cwd=SPORT)
        with open(b) as fh:
            r = json.load(fh)
        if os.path.isfile(z):                          # the recorded states (large): numpy, not json
            with np.load(z) as Z:
                for e in r["res"]:
                    for key in ("pre", "post"):
                        if f"{key}_{e['i']}" in Z.files:
                            e[key] = Z[f"{key}_{e['i']}"]
        return r


HURDLE_FRACS = (0.9, 0.97, 1.03, 1.1, 1.5)


def run(n: int = 36, seed: int = 0, device: str = "cpu", procs: int = 8, trials=("referee", "physics", "hurdle"),
        seconds: float = 0.6) -> dict:
    t0 = time.time()
    S = specs(n, seed)
    eps = _cpu_subprocess("episodes", {"specs": S, "record": "referee" in trials}, procs)["res"]
    rep_t = replay(eps, device) if "referee" in trials else None
    free_t = free(eps, device) if "physics" in trials else None
    H = None
    if "hurdle" in trials:
        H = (_cpu_subprocess("hurdle", {"fracs": list(HURDLE_FRACS), "seconds": seconds}, 1),
             hurdle_gpu(list(HURDLE_FRACS), seconds, device))
    import torch
    rep = compare(eps, rep_t, free_t, H)
    rep.update(n=n, seed=seed, device=torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu",
               wall_s=round(time.time() - t0, 1), tolerances=TOL)
    rep["failures"] = check(rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--trials", default="referee,physics,hurdle")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu-side", default=None)
    ap.add_argument("--inp", default=None)
    a = ap.parse_args(argv)
    if a.cpu_side:
        with open(a.inp) as fh:
            P = json.load(fh)
        if a.cpu_side == "hurdle":
            r = hurdle_cpu(P["fracs"], P["seconds"])
        else:
            args = [(s, P["record"]) for s in P["specs"]]
            if a.procs > 1:
                import multiprocessing as mp
                with mp.get_context("fork").Pool(a.procs) as pool:
                    res = pool.map(_cpu_one, args, chunksize=1)
            else:
                res = [_cpu_one(x) for x in args]
            arrs = {f"{key}_{e['i']}": e.pop(key) for e in res for key in ("pre", "post") if key in e}
            if arrs:
                np.savez(os.path.join(os.path.dirname(a.out), "out.npz"), **arrs)
            r = {"res": res}
        with open(a.out, "w") as fh:
            json.dump(r, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        return
    rep = run(a.n, a.seed, a.device, a.procs, tuple(a.trials.split(",")))
    s = json.dumps(rep, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(s)
    print(s)


if __name__ == "__main__":
    main()
