"""Parity of the soccer twin (seat/lib/soccer_twin_gpu.py, MuJoCo Warp float32) with the match world (soccer.World
in the joint mode, MuJoCo 3.3.7 float64: its own model, its _physics_tick with the rolling resistance, the PD chain and
the referee's hold), the same initial conditions and the same rows, over a fixed horizon. Four trials:

  roll     the ball on the turf at 0.3-8 m/s in any direction (3 s): its path (skid, roll, the rolling resistance,
           posts and nets where it gets there), goal / out events
  bounce   the ball dropped or thrown from 0.3-3 m (3 s): its path, bounce heights
  kick     a robot (trunk held by the referee's hand all along) swings its right leg (random back swing and strike)
           through a ball placed on its foot's path (aimed on a dry run of the twin): touch or not, the foot-ball
           impulse, the ball's velocity 0.3 s after the touch, its position at the end (1.4 s)
  robots   two robots face to face, 0.25 m of distances from the nearest without contact (trunks held) swing their arms into each other (1.4 s): the
           normal impulse between them, the first contact step, the joint paths
  robots_free  the same, the trunks held only the referee's 1 s after the placement (2.5 s): the robots push, stagger
           and fall; single paths part, so the statistics (falls, impulses) are compared

    /opt/train/bin/python seat/soccer_twin_parity.py --body booster_t1_23dof --n 512 --out R.json
        (RO_MATCH_PYTHON: a python3 with MuJoCo 3.3.7 and numpy; the CPU side runs there in --procs processes)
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
K = {"roll": 150, "bounce": 150, "kick": 70, "robots": 70, "robots_free": 125}   # control steps per trial
ROBOTS = {"roll": ["A1"], "bounce": ["A1"], "kick": ["A1"], "robots": ["A1", "B1"], "robots_free": ["A1", "B1"]}
KINDS = ("roll", "bounce", "kick", "robots", "robots_free")
FAR = (-6.0, 4.0)                                                  # where the roll / bounce robot stands (held)
CLEAR = {"booster_t1_23dof": 0.36, "booster_t2": 0.47}             # the nearest two robots face to face stand at rest
                                                                   # without touching (T1 0.30 m and T2 0.40 m touch)


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


def jidx(joints, key):
    return next(i for i, j in enumerate(joints) if j.startswith(key))


# ------------------------------------------------------------------------------------------------ samples
def make_samples(kind: str, body: str, n: int, seed: int, device="cuda:0") -> dict:
    """The trial's initial conditions and rows (numpy); the kick's ball is aimed on a dry run of the twin."""
    sys.path.insert(0, LIB)
    import soccer_twin_model as STM
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    chain, one = STM.chain_of(body, ROBOTS[kind])
    rest = np.asarray(one.rest_q, float)
    lo, hi = np.asarray(one.lo, float), np.asarray(one.hi, float)
    R, nj, k = len(ROBOTS[kind]), one.n, K[kind]
    rows = np.broadcast_to(rest, (n, k, R, nj)).copy()
    S = dict(kind=np.array(kind), body=np.array(body), K=np.array(k))
    if kind in ("roll", "bounce"):
        S["robot_xyyaw"] = np.broadcast_to(np.array([FAR[0], FAR[1], 0.0]), (n, R, 3)).copy()
        ang = rng.uniform(-math.pi, math.pi, n)
        if kind == "roll":
            sp = rng.uniform(0.3, 8.0, n)
            p = np.stack([rng.uniform(-3, 3, n), rng.uniform(-2, 2, n), np.full(n, STM.BALL_R)], -1)
            v = np.stack([sp * np.cos(ang), sp * np.sin(ang), np.zeros(n)], -1)
        else:
            sp = rng.uniform(0.0, 4.0, n)
            p = np.stack([rng.uniform(-3, 3, n), rng.uniform(-2, 2, n), rng.uniform(0.3, 3.0, n)], -1)
            v = np.stack([sp * np.cos(ang), sp * np.sin(ang), rng.uniform(-3, 3, n)], -1)
        S.update(ball_p=p, ball_v=v)
    elif kind == "kick":
        hp, kn, ap = jidx(one.joints, "right_hip_pitch"), jidx(one.joints, "right_knee"), jidx(one.joints, "right_ankle_pitch")
        S["robot_xyyaw"] = np.zeros((n, R, 3))
        t = np.arange(k) * 0.02
        b0, b1 = rng.uniform(0.05, 0.2, n), rng.uniform(0.15, 0.3, n)        # back swing start, duration
        s1 = rng.uniform(0.08, 0.22, n)                                       # strike duration
        back = np.stack([rng.uniform(0.2, 0.7, n), rng.uniform(0.6, 1.4, n), rng.uniform(-0.3, 0.3, n)], -1)
        strike = np.stack([rng.uniform(-1.4, -0.4, n), rng.uniform(0.0, 0.4, n), rng.uniform(-0.4, 0.3, n)], -1)
        for i in range(n):
            ts = b0[i] + b1[i] + 0.05
            for c, j in enumerate((hp, kn, ap)):
                w1 = np.clip((t - b0[i]) / b1[i], 0, 1)
                w2 = np.clip((t - ts) / s1[i], 0, 1)
                w1 = 0.5 - 0.5 * np.cos(math.pi * w1)
                w2 = 0.5 - 0.5 * np.cos(math.pi * w2)
                a = rest[j] + w1 * (back[i, c] - rest[j])
                rows[i, :, 0, j] = np.clip(a + w2 * (strike[i, c] - a), lo[j], hi[j])
        # dry run (the ball far away): the right foot's path; the ball where the foot moves fastest near the turf
        import torch
        import soccer_twin_gpu as STG
        tw = STG.SoccerTwin(body, 1, 0, num_envs=n, device=device)
        tw.reset()
        tw.place_robots(None, ["A1"], 0.0, 0.0, 0.0, hold_s=10.0)
        tw.place_ball(None, torch.tensor([FAR[0], -FAR[1], STM.BALL_R]))
        R_ = torch.as_tensor(rows, dtype=torch.float32, device=tw.dev)
        foot = []
        for kk in range(k):
            st = tw.step(R_[:, kk])
            foot.append(st["foot_pos"][:, 0, 1].cpu().numpy())
        foot = np.stack(foot, 1)                                              # (n, k, 3)
        vel = np.diff(foot, axis=1) / 0.02
        low = foot[:, 1:, 2] < 0.12
        spd = np.where(low, np.linalg.norm(vel[..., :2], axis=-1), 0.0)
        kc = spd.argmax(1)
        pc = foot[np.arange(n), kc + 1]
        d = vel[np.arange(n), kc, :2]
        d = d / np.linalg.norm(d, axis=1, keepdims=True).clip(1e-6)
        ahead = rng.uniform(0.06, 0.2, n) + STM.BALL_R
        side = rng.uniform(-0.06, 0.06, n)
        bxy = pc[:, :2] + ahead[:, None] * d + side[:, None] * np.stack([-d[:, 1], d[:, 0]], -1)
        S.update(ball_p=np.concatenate([bxy, np.full((n, 1), STM.BALL_R)], -1), ball_v=np.zeros((n, 3)))
        del tw
    else:
        d0 = CLEAR[body]
        dist, lat = rng.uniform(d0, d0 + 0.25, n), rng.uniform(-0.15, 0.15, n)
        S["robot_xyyaw"] = np.stack([np.zeros((n, 3)), np.stack([dist, lat, np.full(n, math.pi)], -1)], 1)
        t = np.arange(k) * 0.02
        for r in range(2):
            for side in ("left", "right"):
                sp_, rl = jidx(one.joints, f"{side}_shoulder_pitch"), jidx(one.joints, f"{side}_shoulder_roll")
                t0, dur = rng.uniform(0.1, 0.5, n), rng.uniform(0.1, 0.4, n)
                pt, rt = rng.uniform(-1.8, -0.6, n), rng.uniform(-0.3, 0.3, n) + (-0.4 if side == "left" else 0.4)
                for i in range(n):
                    w = np.clip((t - t0[i]) / dur[i], 0, 1)
                    w = 0.5 - 0.5 * np.cos(math.pi * w)
                    rows[i, :, r, sp_] = np.clip(rest[sp_] + w * (pt[i] - rest[sp_]), lo[sp_], hi[sp_])
                    rows[i, :, r, rl] = np.clip(rest[rl] + w * (rt[i] - rest[rl]), lo[rl], hi[rl])
        S.update(ball_p=np.broadcast_to(np.array([FAR[0], -FAR[1], STM.BALL_R]), (n, 3)).copy(), ball_v=np.zeros((n, 3)))
    S["rows"] = rows
    S["hold_steps"] = np.array(50 if kind == "robots_free" else 10 ** 6)   # robots_free: the referee's 1 s only
    return S


# ------------------------------------------------------------------------------------------------ the twin
def run_gpu(S: dict, device="cuda:0") -> dict:
    import torch
    sys.path.insert(0, LIB)
    import soccer_twin_gpu as STG
    kind, body = str(S["kind"]), str(S["body"])
    rows = S["rows"]
    n, k, R, nj = rows.shape
    robots = ROBOTS[kind]
    tw = STG.SoccerTwin(body, sum(r[0] == "A" for r in robots), sum(r[0] == "B" for r in robots), num_envs=n,
                        device=device)
    tw.reset()
    xyy = torch.as_tensor(S["robot_xyyaw"], dtype=torch.float32, device=tw.dev)
    tw.place_robots(None, robots, xyy[..., 0], xyy[..., 1], xyy[..., 2], hold_s=float(S["hold_steps"]) * 0.02)
    tw.place_ball(None, torch.as_tensor(S["ball_p"], dtype=torch.float32, device=tw.dev),
                  vel=torch.as_tensor(S["ball_v"], dtype=torch.float32, device=tw.dev))
    Rw = torch.as_tensor(rows, dtype=torch.float32, device=tw.dev)
    out = {x: [] for x in ("ball_p", "ball_v", "joint_pos", "trunk_pos", "ball_contact", "ball_impulse", "robot_impulse",
                           "goal", "ball_out", "touch", "fallen")}
    over = 0
    for kk in range(k):
        st = tw.step(Rw[:, kk])
        e = st["events"]
        out["ball_p"].append(st["ball_pos"])
        out["ball_v"].append(st["ball_vel"])
        out["joint_pos"].append(st["joint_pos"])
        out["trunk_pos"].append(st["trunk_pos"])
        out["ball_contact"].append(e["ball_contact"])
        out["ball_impulse"].append(e["ball_impulse"])
        out["robot_impulse"].append(e["robot_impulse"][:, 0, 1] if R > 1 else torch.zeros(n, device=tw.dev))
        out["goal"].append(e["goal"])
        out["ball_out"].append(e["ball_out"])
        out["touch"].append(e["touch"])
        out["fallen"].append(st["fallen"])
        if kk % 10 == 0:
            o = tw.overflow()
            over = max(over, o["nefc_max"] / o["njmax"], o["contacts"] / o["naconmax"])
    res = {x: torch.stack(v, 1).cpu().numpy() for x, v in out.items()}
    res["buffer_use"] = np.array(over)
    return res


# ------------------------------------------------------------------------------------------------ the match world
def _cpu_chunk(args):
    path, lo_i, hi_i = args
    S = dict(np.load(path, allow_pickle=False))
    kind, body = str(S["kind"]), str(S["body"])
    os.environ["SOCCER_BODY"] = body
    os.environ["SOCCER_TEAM_SIZE"] = "3"
    os.environ.pop("SOCCER_ROLL_DECEL", None)
    for p in (SPORT, ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    import mujoco
    import soccer as SW
    robots = ROBOTS[kind]

    class _Mj:                                      # mujoco with mj_step counting the contacts' normal impulses
        def __getattr__(self, a):
            return getattr(mujoco, a)

        def mj_step(self, m, d):
            mujoco.mj_step(m, d)
            f6 = np.zeros(6)
            for c in range(d.ncon):
                con = d.contact[c]
                r1, r2 = geom_robot.get(int(con.geom1)), geom_robot.get(int(con.geom2))
                if r1 is None and r2 is None:
                    continue
                mujoco.mj_contactForce(m, d, c, f6)
                imp = float(f6[0]) * m.opt.timestep
                if r1 is not None and r2 is not None and r1 != r2:
                    acc["robot"] += imp
                elif bg in (int(con.geom1), int(con.geom2)):
                    acc["ball"][robots.index(r1 if r1 is not None else r2)] += imp
    SW.mujoco = _Mj()
    absent = tuple(r for r in SW.ROBOTS if r not in robots)
    w = SW.World(joint=("A", "B"), absent=absent)
    m, d = w.m, w.d
    bg = w._bg
    geom_robot = {g: r for g, r in w._geom_robot.items() if r in robots}
    acc = {"robot": 0.0, "ball": np.zeros(len(robots))}
    rows = S["rows"]
    n, k, R, nj = rows.shape
    H = int(S["hold_steps"])
    out = {x: np.zeros((hi_i - lo_i, k) + s) for x, s in (("ball_p", (3,)), ("ball_v", (3,)), ("joint_pos", (R, nj)),
                                                          ("trunk_pos", (R, 3)), ("ball_contact", (R,)),
                                                          ("ball_impulse", (R,)), ("robot_impulse", ()), ("goal", ()),
                                                          ("ball_out", ()), ("touch", (R,)), ("fallen", (R,)))}
    for o, i in enumerate(range(lo_i, hi_i)):
        for j, r in enumerate(robots):
            x, y, yaw = S["robot_xyyaw"][i, j]
            w.place(r, float(x), float(y), float(yaw))
            w.held[r] = w.k + H
        w.place_ball(float(S["ball_p"][i, 0]), float(S["ball_p"][i, 1]))
        d.qpos[w._bq + 2] = float(S["ball_p"][i, 2])
        d.qvel[w._bv:w._bv + 3] = S["ball_v"][i]
        d.qvel[w._bv + 3:w._bv + 6] = 0.0
        d.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(m, d)
        last_c = {r: -10 ** 6 for r in robots}
        prev_goal, prev_out = 0, False
        for kk in range(k):
            for j, r in enumerate(robots):
                w.jplan[r] = (w.k, rows[i, kk, j][None, :])
            acc["robot"], acc["ball"][:] = 0.0, 0.0
            pairs = w._physics_tick()
            kw = w.k
            w.k += 1
            by = set()
            for g1, g2 in pairs:
                if bg in (g1, g2):
                    og = g2 if g1 == bg else g1
                    if og in geom_robot:
                        by.add(geom_robot[og])
            bp = w.ball_pos()
            start = [r for r in robots if r in by and kw - last_c[r] > 10]
            for r in by:
                last_c[r] = kw
            goal = 0
            for s_, sc in ((1, 1), (-1, -1)):
                if s_ * bp[0] > SW.HALF_L + SW.BALL_R and abs(bp[1]) < SW.GOAL_W / 2 and bp[2] < SW.GOAL_H:
                    goal = sc
            outf = (abs(bp[1]) > SW.HALF_W + SW.BALL_R or abs(bp[0]) > SW.HALF_L + SW.BALL_R) and goal == 0
            out["ball_p"][o, kk] = d.qpos[w._bq:w._bq + 3]
            out["ball_v"][o, kk] = d.qvel[w._bv:w._bv + 3]
            for j, r in enumerate(robots):
                rb = w.rob[r]
                out["joint_pos"][o, kk, j] = d.qpos[rb.jq]
                out["trunk_pos"][o, kk, j] = d.qpos[rb.rq:rb.rq + 3]
                out["ball_contact"][o, kk, j] = r in by
                out["touch"][o, kk, j] = r in start
                out["fallen"][o, kk, j] = w._down(r)
            out["ball_impulse"][o, kk] = acc["ball"]
            out["robot_impulse"][o, kk] = acc["robot"]
            out["goal"][o, kk] = goal if prev_goal == 0 else 0
            out["ball_out"][o, kk] = outf and not prev_out
            prev_goal, prev_out = goal, outf
    return out


def cpu_side(inp: str, outp: str, procs: int):
    S = np.load(inp, allow_pickle=False)
    n = S["rows"].shape[0]
    cuts = np.linspace(0, n, max(1, procs) + 1).astype(int)
    jobs = [(inp, int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    if len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            parts = pool.map(_cpu_chunk, jobs)
    else:
        parts = [_cpu_chunk(jobs[0])]
    np.savez(outp, **{x: np.concatenate([p[x] for p in parts]) for x in parts[0]})


def run_cpu(S: dict, procs: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        inp, outp = os.path.join(td, "in.npz"), os.path.join(td, "out.npz")
        np.savez(inp, **S)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", inp, outp, "--procs", str(procs)],
                       check=True, env=env)
        return dict(np.load(outp))


# ------------------------------------------------------------------------------------------------ comparison
def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def compare(kind: str, S: dict, G: dict, C: dict) -> dict:
    n = S["rows"].shape[0]
    rep = {"samples": int(n), "buffer_use_max": float(G["buffer_use"])}
    if kind in ("roll", "bounce"):
        e = np.linalg.norm(G["ball_p"] - C["ball_p"], axis=-1)            # (n, k)
        for t in (1.0, 2.0, 3.0):
            kk = int(round(t / 0.02)) - 1
            rep[f"ball_pos_err_m_{t:g}s"] = {"median": _pct(e[:, kk], 50), "p95": _pct(e[:, kk], 95),
                                             "max": float(e[:, kk].max())}
        ev = np.linalg.norm(G["ball_v"][:, -1] - C["ball_v"][:, -1], axis=-1)
        rep["ball_vel_err_ms_end"] = {"median": _pct(ev, 50), "p95": _pct(ev, 95)}
        travel = np.linalg.norm(C["ball_p"][:, -1, :2] - S["ball_p"][:, :2], axis=-1)
        rep["travel_m"] = {"median": _pct(travel, 50), "max": float(travel.max())}
        if kind == "bounce":
            z_g, z_c = G["ball_p"][..., 2], C["ball_p"][..., 2]
            ap = [np.abs(z_g[i].max() - z_c[i].max()) for i in range(n)]
            rep["apex_err_m"] = {"median": _pct(ap, 50), "p95": _pct(ap, 95)}
        for x in ("goal", "ball_out"):
            a, b = (G[x] != 0).any(1), (C[x] != 0).any(1)
            rep[f"{x}_agree"] = float((a == b).mean())
            rep[f"{x}_count"] = [int(a.sum()), int(b.sum())]
    elif kind == "kick":
        tg, tc = G["ball_contact"][:, :, 0] > 0, C["ball_contact"][:, :, 0] > 0
        hg, hc = tg.any(1), tc.any(1)
        rep["touch_agree"] = float((hg == hc).mean())
        rep["touched"] = [int(hg.sum()), int(hc.sum())]
        both = hg & hc
        kg, kc = tg.argmax(1), tc.argmax(1)
        rep["first_touch_step_diff"] = {"median": _pct(np.abs(kg - kc)[both], 50), "p95": _pct(np.abs(kg - kc)[both], 95)}
        ig, ic = G["ball_impulse"][:, :, 0].sum(1), C["ball_impulse"][:, :, 0].sum(1)
        rel = np.abs(ig - ic)[both] / np.maximum(ic[both], 1e-3)
        rep["foot_ball_impulse_Ns"] = {"median_cpu": _pct(ic[both], 50), "rel_err_median": _pct(rel, 50),
                                       "rel_err_p95": _pct(rel, 95)}
        k15 = np.minimum(kc + 15, S["rows"].shape[1] - 1)
        idx = np.arange(n)
        vg, vc = G["ball_v"][idx, k15], C["ball_v"][idx, k15]
        sp_c = np.linalg.norm(vc[:, :2], axis=-1)
        dv = np.linalg.norm(vg - vc, axis=-1)[both]
        rep["ball_speed_out_ms"] = {"median_cpu": _pct(sp_c[both], 50), "p95_cpu": _pct(sp_c[both], 95)}
        rep["ball_vel_err_ms_0.3s"] = {"median": _pct(dv, 50), "p95": _pct(dv, 95),
                                       "rel_median": _pct(dv / np.maximum(sp_c[both], 0.05), 50)}
        ang = np.degrees(np.abs(np.arctan2(vg[:, 1], vg[:, 0]) - np.arctan2(vc[:, 1], vc[:, 0])))
        ang = np.minimum(ang, 360 - ang)[both & (sp_c > 0.3)]
        rep["ball_dir_err_deg_0.3s"] = {"median": _pct(ang, 50), "p95": _pct(ang, 95)}
        e = np.linalg.norm(G["ball_p"][:, -1] - C["ball_p"][:, -1], axis=-1)[both]
        rep["ball_pos_err_m_end"] = {"median": _pct(e, 50), "p95": _pct(e, 95)}
        ej = np.abs(G["joint_pos"] - C["joint_pos"]).max(axis=(2, 3))
        pre = np.where(hc, kc, S["rows"].shape[1])
        pre_err = [ej[i, :max(1, pre[i])].max() for i in range(n)]
        rep["joint_err_rad_before_touch"] = {"median": _pct(pre_err, 50), "max": float(np.max(pre_err))}
    elif kind == "robots_free":
        ig, ic = G["robot_impulse"].sum(1), C["robot_impulse"].sum(1)
        hg, hc = (G["robot_impulse"] > 0).any(1), (C["robot_impulse"] > 0).any(1)
        fg, fc = G["fallen"][:, -1].astype(bool), C["fallen"][:, -1].astype(bool)
        rep["contact_agree"] = float((hg == hc).mean())
        rep["fallen_end_frac"] = [float(fg.mean()), float(fc.mean())]
        rep["fallen_agree"] = float((fg == fc).all(1).mean())
        q = (10, 50, 90)
        rep["robot_impulse_Ns_quantiles"] = {"gpu": [_pct(ig, x) for x in q], "cpu": [_pct(ic, x) for x in q]}
        rep["robot_impulse_corr"] = float(np.corrcoef(ig, ic)[0, 1])
        d = np.linalg.norm(G["trunk_pos"][:, -1] - C["trunk_pos"][:, -1], axis=-1).max(1)
        rep["trunk_pos_err_m_end"] = {"median": _pct(d, 50), "p95": _pct(d, 95)}
    else:
        ig, ic = G["robot_impulse"].sum(1), C["robot_impulse"].sum(1)
        cg, cc = G["robot_impulse"] > 0, C["robot_impulse"] > 0
        hg, hc = cg.any(1), cc.any(1)
        rep["contact_agree"] = float((hg == hc).mean())
        rep["contacted"] = [int(hg.sum()), int(hc.sum())]
        both = hg & hc
        rep["first_contact_step_diff"] = {"median": _pct(np.abs(cg.argmax(1) - cc.argmax(1))[both], 50),
                                          "p95": _pct(np.abs(cg.argmax(1) - cc.argmax(1))[both], 95)}
        rel = np.abs(ig - ic)[both] / np.maximum(ic[both], 1e-3)
        rep["robot_impulse_Ns"] = {"median_cpu": _pct(ic[both], 50), "p95_cpu": _pct(ic[both], 95),
                                   "rel_err_median": _pct(rel, 50), "rel_err_p95": _pct(rel, 95)}
        rep["robot_impulse_corr"] = float(np.corrcoef(ig[both], ic[both])[0, 1]) if both.sum() > 2 else float("nan")
        ej = np.abs(G["joint_pos"] - C["joint_pos"]).max(axis=(2, 3))
        k0 = np.where(hc, cc.argmax(1), S["rows"].shape[1])
        pre = [ej[i, :max(1, k0[i])].max() for i in range(n)]
        rep["joint_err_rad_before_contact"] = {"median": _pct(pre, 50), "max": float(np.max(pre))}
        rep["joint_err_rad_end"] = {"median": _pct(ej[:, -1], 50), "p95": _pct(ej[:, -1], 95)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", default="booster_t1_23dof")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--save", default="", help="a directory for the raw arrays")
    ap.add_argument("--cpu-side", nargs=2, metavar=("IN", "OUT"))
    a = ap.parse_args()
    if a.cpu_side:
        return cpu_side(a.cpu_side[0], a.cpu_side[1], a.procs)
    report = {"body": a.body, "n": a.n, "seed": a.seed, "trials": {}}
    for kind in a.kinds.split(","):
        t0 = time.time()
        S = make_samples(kind, a.body, a.n, a.seed)
        G = run_gpu(S)
        t1 = time.time()
        C = run_cpu(S, a.procs)
        rep = compare(kind, S, G, C)
        rep["seconds"] = {"gpu": round(t1 - t0, 1), "cpu": round(time.time() - t1, 1)}
        report["trials"][kind] = rep
        print(json.dumps({kind: rep}), flush=True)
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            np.savez_compressed(os.path.join(a.save, f"{a.body}_{kind}.npz"), **{"in_" + x: v for x, v in S.items()},
                                **{"gpu_" + x: v for x, v in G.items()}, **{"cpu_" + x: v for x, v in C.items()})
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
