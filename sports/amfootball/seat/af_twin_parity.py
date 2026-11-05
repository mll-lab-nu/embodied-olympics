"""Parity of the American football twin (seat/lib/af_twin_gpu.py, MuJoCo Warp float32) with the match world
(af_world.World in the joint mode, MuJoCo 3.3.7 float64: its own model, its _physics_tick with the ball's air drag,
the PD chain and the referee's hold), the same initial conditions and the same rows, over a fixed horizon. Trials:

  flight   the ball thrown from 0.3-2.5 m at 2-8 m/s in any direction (2.5 s), robots out of the way: its path (drag,
           landing, bounces of the ellipsoid), the first touch of the turf
  catch    a robot (trunk held) in the receiving pose, both hands closed; the ball thrown at its arms from 1.5-3 m
           (1.2 s): the match's catch (af_world.World._catch) and the twin's, step by step; after a catch both hold
           the ball (af_world.World._hold_soft and the settling): the ball's position while held
  hold     a robot (trunk held) given the ball in its right hand swings its arms to random targets (some at once,
           some over 0.3 s; a third near the tuck TUCK_ARM, a third near the two-handed hold TWOHAND_ARMS with the
           left hand closed) and opens the hand at a random step (1.6 s): the hold's kind (af_world.World._hold_kind),
           the slip (_slip_test; the grip limits lowered to HOLD_LIMIT_N on both sides so that the swings exercise
           them), the release (_set_hand / _hand_events, no jitter) and the ball's path
  contact  two robots face to face (trunks held), one swings its arms toward the other's head and chest, the other its
           arms at random (1.4 s): the match's contact digest (af_contact.Digest over the control step's physics
           steps: opp_imp, head_imp, touch) and the twin's robot_impulse, head_impulse, touch, step by step
  loose    as catch with a live loose ball (a fumble in the air) instead of a pass: the match's pickup
           (af_world._catch on ball_state loose) and the twin's (place_ball(loose=True)), step by step

The two sides run in two Pythons (the match's MuJoCo 3.3.7 and the kit's MuJoCo Warp):

    python3 seat/af_twin_parity.py make  --n 256 --out P.npz            (the simulator image: initial conditions, rows)
    python3 seat/af_twin_parity.py match --inp P.npz --out M.npz --procs 8
    /opt/train/bin/python seat/af_twin_parity.py twin --inp P.npz --out T.npz
    python3 seat/af_twin_parity.py compare --inp P.npz --match M.npz --twin T.npz --out R.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
LIB = os.path.join(HERE, "lib")
K = {"flight": 125, "catch": 60, "contact": 70, "hold": 80, "loose": 60}
ROBOTS = {"flight": ["A1"], "catch": ["A1"], "contact": ["A1", "B1"], "hold": ["A1"], "loose": ["A1"]}
KINDS = ("flight", "catch", "contact", "hold", "loose")
KEYS = ("ball", "ground", "catch", "imp", "head", "touch", "held_contact", "hands", "held", "slip", "grip", "kind")
FAR = (-14.0, -5.0)
KINDS_I = {"one_arm": 0, "two_hands": 1, "tuck": 2}     # af_twin_gpu.KINDS
HOLD_LIMIT_N = {"tuck": 40.0, "two_hands": 30.0, "one_arm": 20.0}   # the hold trial lowers the grip limits (both
                        # sides) so that the swings exercise the slip; each kind its own
HOLD_ALL = 10 ** 6


def _match_imports():
    for p in (SPORT, ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import kit  # noqa: F401
    except ImportError:
        import importlib
        sys.path.insert(0, os.path.join(ROOT, "sports"))
        sys.modules["kit"] = importlib.import_module("_kit")
    import af_world as F
    return F


# ------------------------------------------------------------------ make: the samples
def make(n: int, seed: int = 0) -> dict:
    F = _match_imports()
    rng = np.random.default_rng(seed)
    rest = F._rest_joints()
    J = F.JOINT_NAMES
    nj = len(J)
    catch_q = rest.copy()
    for j, v in F.CATCH_POSE.items():
        catch_q[J.index(j)] = v
    arm = [J.index(j) for j in J if ("shoulder" in j or "elbow" in j)]
    out = {"nj": nj}
    # flight
    sp = rng.uniform(2, 8, n)
    az = rng.uniform(0, 2 * math.pi, n)
    el = np.radians(rng.uniform(-20, 50, n))
    out["flight_pos"] = np.stack([rng.uniform(-8, 8, n), rng.uniform(-4, 4, n), rng.uniform(0.3, 2.5, n)], -1)
    out["flight_vel"] = np.stack([sp * np.cos(el) * np.cos(az), sp * np.cos(el) * np.sin(az), sp * np.sin(el)], -1)
    out["flight_robot"] = np.tile([[FAR[0], FAR[1], 0.0]], (n, 1, 1))
    out["flight_q"] = np.tile(rest, (n, 1, 1))
    out["flight_rows"] = np.tile(rest, (n, 1, 1, 1))                 # (n, 1 step: constant, R, nj)
    # catch: the robot at the origin facing +x in the receiving pose; the ball aimed at its cradle
    base_z = float(F.BODY.decl["rest"]["base_z_m"])
    tgt = np.array([F.CRADLE[0], 0.0, base_z + F.CRADLE[2]])
    tgt = tgt + np.stack([rng.uniform(-0.1, 0.15, n), rng.uniform(-0.3, 0.3, n), rng.uniform(-0.25, 0.25, n)], -1)
    dist = rng.uniform(1.5, 3.0, n)
    a = np.radians(rng.uniform(-40, 40, n))
    p0 = np.stack([tgt[:, 0] + dist * np.cos(a), tgt[:, 1] + dist * np.sin(a), rng.uniform(0.6, 1.4, n)], -1)
    tf = rng.uniform(0.4, 0.8, n)
    g = 9.81
    v0 = (tgt - p0) / tf[:, None]
    v0[:, 2] += 0.5 * g * tf
    out["catch_pos"], out["catch_vel"] = p0, v0
    out["catch_robot"] = np.zeros((n, 1, 3))
    out["catch_q"] = np.tile(catch_q, (n, 1, 1))
    out["catch_rows"] = np.tile(catch_q, (n, 1, 1, 1))
    # loose: the catch trial's throws, the ball loose (a fumble in the air) instead of a pass
    for f in ("pos", "vel", "robot", "q", "rows"):
        out[f"loose_{f}"] = out[f"catch_{f}"].copy()
    # contact: A1 at the origin facing +x, B1 facing it at d; B1 swings its arms forward and up (toward A1's chest and
    # head), A1 its arms at random
    d = rng.uniform(0.28, 0.70, n)
    out["contact_robot"] = np.stack([np.zeros((n, 3)), np.stack([d, rng.uniform(-0.15, 0.15, n),
                                                                np.full(n, math.pi)], -1)], 1)
    out["contact_q"] = np.tile(rest, (n, 2, 1))
    T = K["contact"]
    rows = np.tile(rest, (n, T, 2, 1))
    s = np.clip(np.arange(T) / 25.0, 0, 1)                              # 0.5 s ramp, then hold
    for i in range(n):
        tb = catch_q + 0.0
        tb[arm] += rng.normal(0, 0.45, len(arm))
        for j_ in ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint"):
            tb[J.index(j_)] = rng.uniform(-3.0, -1.2)
        ta = rest + 0.0
        ta[arm] += rng.normal(0, 0.5, len(arm))
        rows[i, :, 1] = rest + s[:, None] * (tb - rest)
        rows[i, :, 0] = rest + s[:, None] * (ta - rest)
    out["contact_rows"] = rows
    out["contact_pos"] = np.tile([[10.0, 5.0, F.BALL_R]], (n, 1))          # the ball out of the way
    out["contact_vel"] = np.zeros((n, 3))
    # hold: A1 at the origin holds the ball in its right hand; its arms to random targets (half at once, half over
    # 0.3 s), the hand opened at a random step
    out["hold_robot"] = np.zeros((n, 1, 3))
    out["hold_q"] = np.tile(rest, (n, 1, 1))
    T = K["hold"]
    rows = np.tile(rest, (n, T, 1, 1))
    w = F.World(seed=1, joint=("A",))
    jlo, jhi = w._jlo["A1"], w._jhi["A1"]
    import afconst as FC
    tuck_q, two_q = rest.copy(), rest.copy()
    for j, v in F.arm_pose("right", FC.TUCK_ARM).items():
        tuck_q[J.index(j)] = v
    for j, v in FC.TWOHAND_ARMS.items():
        two_q[J.index(j)] = v
    out["hold_variant"] = np.arange(n) % 3                               # 0 random, 1 tuck, 2 two hands
    for i in range(n):
        tq = rest + 0.0
        tq[arm] = rng.uniform(jlo[arm], jhi[arm]) * rng.uniform(0.3, 1.0)
        if out["hold_variant"][i] == 1:
            tq = tuck_q + 0.0
            tq[arm] += rng.normal(0, 0.12, len(arm))
        elif out["hold_variant"][i] == 2:
            tq = two_q + 0.0
            tq[arm] += rng.normal(0, 0.12, len(arm))
        ramp = 1 if i % 2 == 0 else 15
        s = np.clip((np.arange(T) - 10) / ramp, 0, 1)                   # 0.2 s at rest, then to the target
        rows[i, :, 0] = rest + s[:, None] * (tq - rest)
    out["hold_rows"] = rows
    out["hold_release_k"] = rng.integers(20, 60, n)
    out["hold_pos"] = np.tile([[10.0, 5.0, F.BALL_R]], (n, 1))             # replaced by the hold
    out["hold_vel"] = np.zeros((n, 3))
    return out


# ------------------------------------------------------------------ the match side
def _match_one(args):
    kind, lo, hi, inp = args
    F = _match_imports()
    import mujoco
    P = dict(np.load(inp))
    robots = ROBOTS[kind]
    w = F.World(seed=1, first="A", joint=tuple(robots), absent=tuple(r for r in F.ROBOTS if r not in robots),
                jitter=False)
    import afconst as FC
    F.GRIP_LIMIT_N = dict(HOLD_LIMIT_N) if kind == "hold" else dict(FC.GRIP_LIMIT_N)
    m, d = w.m, w.d
    res = {k_: [] for k_ in KEYS}
    for i in range(lo, hi):
        w.reset()
        for j, r in enumerate(robots):
            x, y, yaw = P[f"{kind}_robot"][i, j]
            w.place(r, float(x), float(y), float(yaw))
            q = P[f"{kind}_q"][i, j]
            rb = w.rob[r]
            d.qpos[rb.jq] = q
            w.pd[r].reset(q)
            w.jrow[r] = q.copy()
            w.held[r] = HOLD_ALL
            w.held_pose[r] = d.qpos[rb.rq:rb.rq + 7].copy()
        w._unhold()
        d.qpos[w._bq:w._bq + 7] = [*P[f"{kind}_pos"][i], 1, 0, 0, 0]
        d.qvel[w._bv:w._bv + 6] = [*P[f"{kind}_vel"][i], 0, 0, 0]
        w.ball_state = "air"
        w.air = None
        w._set_ball_affinity()
        if kind in ("catch", "hold", "loose"):           # in play (a release is a pass, the catch at a physics step)
            w.state, w.offense, w.los = "play", "A", 20.0
            w.play = dict(k0=w.k, qb="A1", snapper="A1", handed=True, passed=False, crossed=False, forward=False,
                          no_run=False, rushers=set(), turnover=False, carried_beyond=False)
        if kind == "catch":
            w.grip["A1"] = [True, True]
            w.air = dict(k0=w.k, thrower="B5", team="A", forward=False, x0=0.0, excl=False)
        if kind == "loose":                              # a fumble in the air (af_referee._make_loose)
            w.grip["A1"] = [True, True]
            w.ball_state = "loose"
            w.air = dict(k0=w.k, thrower="B5", team="B", x_team=0.0, fumble=True, forward=False, x0=0.0, excl=False)
            w._set_ball_affinity()
        if kind == "hold":
            mujoco.mj_forward(m, d)
            w._hold("A1", "right")
            w.ball_state = "held"
            if int(P["hold_variant"][i]) == 2:
                w.grip["A1"][0] = True
        mujoco.mj_forward(m, d)
        rows = P[f"{kind}_rows"][i]
        bl, gd, ca, im, hi, tc, hc, hd, he, sl, gf, kd = [], [], [], [], [], [], [], [], [], [], [], []
        was = w.holder == "A1"
        for k in range(K[kind]):
            if kind == "hold" and k == int(P["hold_release_k"][i]) and w.holder == "A1":
                w._set_hand("A1", 1, False)
            rk = rows[min(k, len(rows) - 1)]
            for j, r in enumerate(robots):
                w.jrow[r] = np.clip(rk[j], w._jlo[r], w._jhi[r])
            pairs = w._physics_tick()
            w.k += 1
            if kind not in ("catch", "loose") and w.ball_state == "air" and \
                    any(w._floor in pr and w._bg in pr for pr in pairs):
                w.ball_state = "loose"                   # landed: no more air drag (the match: the ball is dead)
            bl.append(d.qpos[w._bq:w._bq + 3].copy())
            he.append(w.holder == "A1")
            sl.append(any(e["ev"] == "fumble" for e in w.events))     # slipped out (not the landing below)
            gf.append(w.grip_force() if w.holder == "A1" else -1.0)
            kd.append(KINDS_I.get(w._hold_kind(), -1) if kind == "hold" else -1)
            hd.append(np.stack([d.site_xpos[w.rob["A1"].hand_site[s_]].copy() for s_ in ("left", "right")]))
            gd.append(any(w._floor in pr and w._bg in pr for pr in pairs))
            if kind in ("catch", "loose"):              # the match catches at a physics step (_physics_tick)
                now = w.holder == "A1"
                ca.append(now and not was)
                was = now
                if kind == "catch" and w.ball_state == "air" and any(w._floor in pr and w._bg in pr for pr in pairs):
                    w.ball_state = "dead"                # a pass on the turf (the referee is not run); a loose ball
                                                         # stays live on the turf, as in the twin
                n_c = 0
                if w.ball_state == "held":
                    for c_ in range(d.ncon):
                        con = d.contact[c_]
                        if w._bg in (int(con.geom1), int(con.geom2)) and con.efc_address >= 0:
                            n_c += 1
                hc.append(n_c)
            if kind == "contact":                       # af_contact's digest of this control step
                c = w.contacts
                im.append(c.opp_imp.get(("A1", "B1"), 0.0))
                hi.append([c.head_imp.get(("A1", "B1"), 0.0), c.head_imp.get(("B1", "A1"), 0.0)])
                tc.append("B1" in c.touch.get("A1", ()))
        res["ball"].append(bl)
        res["ground"].append(gd)
        res["catch"].append(ca)
        res["imp"].append(im)
        res["head"].append(hi)
        res["touch"].append(tc)
        res["held_contact"].append(hc)
        res["hands"].append(hd)
        res["held"].append(he)
        res["slip"].append(sl)
        res["grip"].append(gf)
        res["kind"].append(kd)
    return kind, lo, {k: np.asarray(v) for k, v in res.items()}


def run_match(inp: str, out: str, procs: int = 8):
    import multiprocessing as mp
    P = np.load(inp)
    jobs = []
    for kind in KINDS:
        n = len(P[f"{kind}_pos"])
        step = max(1, math.ceil(n / procs))
        jobs += [(kind, lo, min(n, lo + step), inp) for lo in range(0, n, step)]
    with mp.get_context("spawn").Pool(procs) as pool:
        parts = pool.map(_match_one, jobs)
    res = {}
    for kind in KINDS:
        ps = sorted([p for p in parts if p[0] == kind], key=lambda p: p[1])
        for key in KEYS:
            arrs = [p[2][key] for p in ps if p[2][key].size]
            if arrs:
                res[f"{kind}_{key}"] = np.concatenate(arrs)
    np.savez_compressed(out, **res)


# ------------------------------------------------------------------ the twin side
def run_twin(inp: str, out: str, device: str = "cuda:0"):
    sys.path.insert(0, LIB)
    import af_twin_gpu as FTG
    import torch
    P = dict(np.load(inp))
    res = {}
    for kind in KINDS:
        robots = ROBOTS[kind]
        n = len(P[f"{kind}_pos"])
        ta = sum(r[0] == "A" for r in robots)
        tb = len(robots) - ta
        tw = FTG.AmFootballTwin(team_a=ta, team_b=tb, num_envs=n, device=device, jitter=False)
        if kind == "hold":
            tw.slip_limit = torch.tensor([HOLD_LIMIT_N[k_] for k_ in FTG.KINDS], device=tw.dev)
        tw.reset()
        dev = tw.dev
        rp = torch.as_tensor(P[f"{kind}_robot"], dtype=torch.float32, device=dev)
        tw.place_robots(None, robots, rp[..., 0], rp[..., 1], rp[..., 2],
                        q=torch.as_tensor(P[f"{kind}_q"], dtype=torch.float32, device=dev), hold_s=HOLD_ALL * 0.02)
        tw.place_ball(None, torch.as_tensor(P[f"{kind}_pos"], dtype=torch.float32, device=dev),
                      vel=torch.as_tensor(P[f"{kind}_vel"], dtype=torch.float32, device=dev), loose=kind == "loose")
        rows = torch.as_tensor(P[f"{kind}_rows"], dtype=torch.float32, device=dev)
        a = tw.robots.index("A1")
        if kind in ("catch", "loose"):
            tw.grip_hands(None, "A1", left="close", right="close")
        if kind == "hold":
            tw.give_ball(None, "A1", "right")
            v2 = torch.nonzero(torch.as_tensor(P["hold_variant"], device=dev) == 2).flatten()
            if v2.numel():
                tw.grip_hands(v2, "A1", left="close")
            rk_ = torch.as_tensor(P["hold_release_k"], device=dev)
        bl, gd, ca, im, hi, tc, hd, he, sl, gf, kd = [], [], [], [], [], [], [], [], [], [], []
        for k in range(K[kind]):
            if kind == "hold":
                ids = torch.nonzero(rk_ == k).flatten()
                if ids.numel():
                    tw.release(ids, "A1")
            st = tw.step(rows[:, min(k, rows.shape[1] - 1)])
            ev = st["events"]
            bl.append(st["ball_pos"].cpu().numpy())
            he.append((st["holder"] == a).cpu().numpy())
            sl.append(st["loose"].cpu().numpy())
            gf.append(torch.where(st["holder"] == a, tw.grip_force(), torch.full_like(tw.grip_force(), -1.0)).cpu().numpy())
            kd.append(torch.where(st["holder"] == a, tw.hold_kind(), torch.full_like(tw.kind, -1)).cpu().numpy())
            hd.append(st["hand_pos"][:, a].cpu().numpy())
            gd.append(ev["ball_ground"].cpu().numpy())
            ca.append((ev["caught"] == a).cpu().numpy() if kind in ("catch", "loose")
                      else ev["catch_zone"][:, a].cpu().numpy())
            if kind == "contact":
                b = tw.robots.index("B1")
                im.append(ev["robot_impulse"][:, a, b].cpu().numpy())
                hi.append(torch.stack([ev["head_impulse"][:, a, b], ev["head_impulse"][:, b, a]], -1).cpu().numpy())
                tc.append(ev["touch"][:, a, b].cpu().numpy())
        res[f"{kind}_ball"] = np.stack(bl, 1)
        res[f"{kind}_hands"] = np.stack(hd, 1)
        res[f"{kind}_ground"] = np.stack(gd, 1)
        res[f"{kind}_catch"] = np.stack(ca, 1)
        res[f"{kind}_held"] = np.stack(he, 1)
        res[f"{kind}_slip"] = np.stack(sl, 1)
        res[f"{kind}_grip"] = np.stack(gf, 1)
        res[f"{kind}_kind"] = np.stack(kd, 1)
        if kind == "contact":
            res[f"{kind}_imp"] = np.stack(im, 1)
            res[f"{kind}_head"] = np.stack(hi, 1)
            res[f"{kind}_touch"] = np.stack(tc, 1)
        res[f"{kind}_overflow"] = np.asarray(json.dumps(tw.overflow()))
        del tw
        torch.cuda.empty_cache()
    np.savez_compressed(out, **res)


# ------------------------------------------------------------------ compare
def _first(a):
    """The first True step per sample (-1: never)."""
    a = np.asarray(a, bool)
    return np.where(a.any(1), a.argmax(1), -1)


def compare(inp: str, mfile: str, tfile: str) -> dict:
    M, Tw = np.load(mfile), np.load(tfile)
    q = lambda x, p: float(np.percentile(x, p))  # noqa: E731
    out = {}
    e = np.linalg.norm(M["flight_ball"] - Tw["flight_ball"], axis=-1)
    fm, ft = _first(M["flight_ground"]), _first(Tw["flight_ground"])
    pre = np.array([e[i, max(0, fm[i] - 1)] if fm[i] > 0 else e[i, -1] for i in range(len(e))])
    out["flight"] = dict(n=len(e), first_ground_same_step=float(np.mean(fm == ft)),
                         first_ground_within_1=float(np.mean(np.abs(fm - ft) <= 1)),
                         pos_err_before_landing_mm=dict(median=q(pre, 50) * 1e3, p95=q(pre, 95) * 1e3),
                         pos_err_end_cm=dict(median=q(e[:, -1], 50) * 1e2, p95=q(e[:, -1], 95) * 1e2))
    cm, ct = M["catch_catch"].astype(bool), Tw["catch_catch"].astype(bool)
    f1, f2 = _first(cm), _first(ct)
    both = (f1 >= 0) & (f2 >= 0) & (f1 == f2)
    eb = np.linalg.norm(M["catch_ball"] - Tw["catch_ball"], axis=-1)
    idx = [i for i in np.flatnonzero(both) if f1[i] + 1 < eb.shape[1]]
    after = [eb[i, f1[i] + 1:] for i in idx]
    end = np.array([a[-1] for a in after]) if after else np.zeros(0)
    hcm = M["catch_held_contact"] if "catch_held_contact" in M else None
    held_steps = np.array([(hcm[i, f1[i] + 1:] > 0).mean() for i in idx]) if hcm is not None and idx else np.zeros(0)
    out["catch"] = dict(n=len(cm), match_any=float(cm.any(1).mean()), twin_any=float(ct.any(1).mean()),
                        same_outcome=float(np.mean(cm.any(1) == ct.any(1))),
                        same_first_step=float(np.mean(f1 == f2)), first_within_1=float(np.mean(np.abs(f1 - f2) <= 1)),
                        held_ball_err_end_mm=dict(median=q(end, 50) * 1e3 if end.size else None,
                                                  p95=q(end, 95) * 1e3 if end.size else None),
                        held_ball_err_max_mm=dict(p95=q(np.array([a.max() for a in after]), 95) * 1e3
                                                  if after else None),
                        match_held_ball_contact_steps=float(held_steps.mean()) if held_steps.size else None)
    eh = np.linalg.norm(M["catch_hands"] - Tw["catch_hands"], axis=-1).max(-1)          # (n, K)
    hend = np.array([eh[i, -1] for i in idx]) if idx else np.zeros(0)
    nocatch = eh[~cm.any(1)][:, -1]
    out["catch"]["held_hand_err_end_mm"] = dict(median=q(hend, 50) * 1e3 if hend.size else None,
                                                p95=q(hend, 95) * 1e3 if hend.size else None)
    out["catch"]["no_catch_hand_err_end_mm"] = dict(median=q(nocatch, 50) * 1e3 if nocatch.size else None)
    if "hold_held" in M and "hold_held" in Tw:
        hm, ht = M["hold_held"].astype(bool), Tw["hold_held"].astype(bool)
        sm, stw = M["hold_slip"].astype(bool), Tw["hold_slip"].astype(bool)
        lm, lt = _first(~hm), _first(~ht)                                   # the step the hand let go (or slipped)
        eb = np.linalg.norm(M["hold_ball"] - Tw["hold_ball"], axis=-1)
        ok = (lm >= 0) & (lm == lt)
        held_err = np.array([eb[i, :lm[i]].max() if lm[i] > 0 else eb[i].max() for i in range(len(eb))])
        after = np.array([eb[i, min(eb.shape[1] - 1, lm[i] + 25)] for i in np.flatnonzero(ok)])
        gm, gt = M["hold_grip"], Tw["hold_grip"]
        both = (gm >= 0) & (gt >= 0)
        ge = np.abs(gm - gt)[both]
        km, kt = M["hold_kind"], Tw["hold_kind"]
        bk = (km >= 0) & (kt >= 0)
        var = np.load(inp)["hold_variant"]
        out["hold"] = dict(n=len(hm), slip_match=float(sm.any(1).mean()), slip_twin=float(stw.any(1).mean()),
                           kind_same_step=float(np.mean(km[bk] == kt[bk])) if bk.any() else None,
                           kind_share_match={k_: float(np.mean(km[bk] == i_)) for k_, i_ in KINDS_I.items()},
                           kind_share_twin={k_: float(np.mean(kt[bk] == i_)) for k_, i_ in KINDS_I.items()},
                           slip_by_variant={str(v_): [float(sm[var == v_].any(1).mean()), float(stw[var == v_].any(1).mean())]
                                            for v_ in (0, 1, 2)},
                           grip_n=dict(match_median=q(gm[both], 50), twin_median=q(gt[both], 50),
                                       abs_err_median=q(ge, 50), abs_err_p95=q(ge, 95)),
                           same_slip=float(np.mean(sm.any(1) == stw.any(1))),
                           same_letgo_step=float(np.mean(lm == lt)), letgo_within_1=float(np.mean(np.abs(lm - lt) <= 1)),
                           held_ball_err_mm=dict(median=q(held_err, 50) * 1e3, p95=q(held_err, 95) * 1e3),
                           ball_err_0p5s_after_mm=dict(median=q(after, 50) * 1e3 if after.size else None,
                                                       p95=q(after, 95) * 1e3 if after.size else None))
    im, it = M["contact_imp"], Tw["contact_imp"]
    tm, tt = im.sum(1), it.sum(1)
    c1, c2 = _first(im > 0), _first(it > 0)
    both = (tm > 0) & (tt > 0)
    rel = np.abs(tt[both] - tm[both]) / np.maximum(tm[both], 1e-9)
    hm, ht = M["contact_head"].sum(1), Tw["contact_head"].sum(1)                    # (n, 2) per victim
    hb = (hm > 0) & (ht > 0)
    hrel = np.abs(ht[hb] - hm[hb]) / np.maximum(hm[hb], 1e-9)
    tm_, tt_ = M["contact_touch"].astype(bool), Tw["contact_touch"].astype(bool)
    out["contact"] = dict(n=len(im), contact_match=float((tm > 0).mean()), contact_twin=float((tt > 0).mean()),
                          same_contact=float(np.mean((tm > 0) == (tt > 0))),
                          first_contact_within_1=float(np.mean(np.abs(c1 - c2) <= 1)),
                          impulse_rel_err=dict(median=q(rel, 50) if rel.size else None,
                                               p90=q(rel, 90) if rel.size else None),
                          impulse_total_ns=dict(match=float(tm.mean()), twin=float(tt.mean())),
                          head_match=float((hm > 0).any(1).mean()), head_twin=float((ht > 0).any(1).mean()),
                          same_head=float(np.mean((hm > 0) == (ht > 0))),
                          head_rel_err=dict(median=q(hrel, 50) if hrel.size else None,
                                            p90=q(hrel, 90) if hrel.size else None),
                          touch_step_agreement=float(np.mean(tm_ == tt_)))
    lm_, lt_ = M["loose_catch"].astype(bool), Tw["loose_catch"].astype(bool)
    out["loose"] = dict(n=len(lm_), match_any=float(lm_.any(1).mean()), twin_any=float(lt_.any(1).mean()),
                        same_outcome=float(np.mean(lm_.any(1) == lt_.any(1))),
                        first_within_1=float(np.mean(np.abs(_first(lm_) - _first(lt_)) <= 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("make", "match", "twin", "compare"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inp")
    ap.add_argument("--match")
    ap.add_argument("--twin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "make":
        np.savez_compressed(a.out, **make(a.n, a.seed))
    elif a.cmd == "match":
        run_match(a.inp, a.out, a.procs)
    elif a.cmd == "twin":
        run_twin(a.inp, a.out)
    else:
        r = compare(a.inp, a.match, a.twin)
        with open(a.out, "w") as fh:
            json.dump(r, fh, indent=1)
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
