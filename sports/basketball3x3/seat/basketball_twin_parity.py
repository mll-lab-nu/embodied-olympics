"""Parity of the basketball twin (seat/lib/basketball_twin_gpu.py, MuJoCo Warp float32) with the match world
(world.World, MuJoCo 3.3.7 float64: its own model, its advance() with the ball's forces, the hands, the grips, the
contacts and the referee's records), the same initial conditions and the same commands. The match side runs first and
records what its arbiters applied every 10 ms control step (targets, velocity targets, gains, feed-forward) and when
each hand opened or closed; the twin replays exactly that. Joint sensing is off on both sides (the two would draw
different noise), the hand's opening jitter too. Four trials:

  ball     the ball alone (one robot standing far away) thrown at the hoop from 1-7 m, 1-3.5 m high, aimed within
           0.3 m of the ring, spin up to 20 rad/s (2 s): its path, the bounces off the ring, the board and the floor,
           the ball's centre down through the ring, the ring touched
  throw    the 16 B9 throws (tests/b9_throws.json: study C's whole-body throws through the joint interface, placed as
           test_b9 places them, the ball in the right hand, the hand opened release_ms into the swing): the release (its
           step and velocity), the ball's path, the basket, the robot standing
  robots   the six robots at a check-ball formation (the ball in A1's right hand) on rows = the placed pose + 0.05 rad
           sines at the default gains (no balance: they sink and fall within about 1.3 s, 1.6 s): the joints and pelvises
           until the first fall, falls, the held ball
  contact  A1 and B1 face to face 0.45-0.65 m apart, stiff legs (kp 500, kd 10), arms swung into each other and A1
           leaning in by its ankles after the 0.5 s in which D6 does not count a placed robot's motion (1.6 s; the
           other four robots far away): the first contact step, the robots'
           approaches before the impact (D6's data), the foul calls (the match's referee with its stoppages recorded
           instead of stopping), the joints before the contact

    /opt/train/bin/python seat/basketball_twin_parity.py --n 64 --device cuda --out R.json
        (RO_MATCH_PYTHON: a python3 with MuJoCo 3.3.7 and numpy, the match side, in --procs processes)
    Two containers: --stage match (writes the samples and the match side), then --stage twin, then --stage compare,
        with the same --work directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
LIB = os.path.join(HERE, "lib")
KINDS = ("ball", "throw", "robots", "contact")
K = {"ball": 100, "robots": 80, "contact": 80}                     # world steps (throw: as long as the throw takes)
STIFF_KP, STIFF_KD = 500.0, 10.0                                    # legs that stand (BJ's measurement: 5 s)
FAR = {"A2": (8.6, 6.6), "A3": (8.6, -6.6), "B2": (6.0, 6.8), "B3": (6.0, -6.8)}


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


def _rules():
    sys.path.insert(0, LIB)
    import basketball_twin_model as BTM
    return BTM


# ------------------------------------------------------------------------------------------------ samples
def make_samples(kind: str, n: int, seed: int) -> dict:
    """The trial's initial conditions and open-loop commands (numpy; the throw's come from the match side)."""
    BTM = _rules()
    rng = np.random.default_rng([seed, KINDS.index(kind)])
    from bodies.gpu.chain import Chain
    one = Chain.from_json(BTM.seat_file("g1_basketball_chain.json"))
    rest, kp0, kd0 = np.asarray(one.rest_q), np.asarray(one.kp), np.asarray(one.kd)
    S = dict(kind=np.array(kind))
    if kind == "throw":
        S["n"] = np.array(16)
        return S
    if kind == "ball":
        robots = ["A1"]
        xyz = np.full((n, 1, 3), [8.5, 6.5, 0.0])
        xyz[..., 2] = math.pi
        p = np.stack([rng.uniform(1.0, 7.0, n), rng.uniform(-4.0, 4.0, n), rng.uniform(1.0, 3.5, n)], -1)
        tgt = np.stack([rng.normal(0, 0.3, n), rng.normal(0, 0.3, n), np.full(n, BTM.HP["rim_z"])], -1)
        tf = rng.uniform(0.6, 1.4, n)
        v = (tgt - p) / tf[:, None]
        v[:, 2] += 0.5 * 9.81 * tf
        w = rng.uniform(-20, 20, (n, 3))
        S.update(ball=np.concatenate([p, v, w], -1), in_hand=np.array(False))
        k = K[kind]
        q0 = np.broadcast_to(rest, (n, 1, 29)).copy()
    else:
        robots = list(BTM.ROBOTS)
        k = K[kind]
        xyz = np.zeros((n, 6, 3))
        q0 = np.broadcast_to(rest, (n, 6, 29)).copy()
        if kind == "robots":
            cb = BTM.RULES["check_ball"]
            for i in range(n):
                r0, a0 = rng.uniform(*cb["holder_r"]), rng.uniform(-cb["holder_angle"], cb["holder_angle"])
                yo = rng.uniform(-cb["holder_yaw"], cb["holder_yaw"])
                jx = rng.uniform(-cb["jitter"], cb["jitter"], (5, 2))
                for r, x, y, yaw in BTM.check_ball_spots("A", r0, a0, yo, jx):
                    xyz[i, robots.index(r)] = (x, y, yaw)
            q0[:, 0, 22:29] = BTM.RULES["robots"]["carry_right_arm"]
            S.update(in_hand=np.array(True))
        else:
            for r, (x, y) in FAR.items():
                xyz[:, robots.index(r)] = (x, y, math.atan2(-y, -x))
            d0 = rng.uniform(0.45, 0.65, n)
            xa, ya = rng.uniform(3.0, 5.0, n), rng.uniform(-2.0, 2.0, n)
            th = rng.uniform(-math.pi, math.pi, n)
            xyz[:, 0] = np.stack([xa, ya, th], -1)
            xyz[:, 3] = np.stack([xa + d0 * np.cos(th), ya + d0 * np.sin(th), th + math.pi], -1)
            S.update(ball=np.tile([9.0, 0.0, BTM.BALL_R, 0, 0, 0, 0, 0, 0], (n, 1)), in_hand=np.array(False))
    R = len(robots)
    t = (np.arange(k * 2) + 1) * 0.01
    rows = np.broadcast_to(q0[:, None], (n, 2 * k, R, 29)).copy()
    kp = np.broadcast_to(kp0, (n, 2 * k, R, 29)).copy()
    kd = np.broadcast_to(kd0, (n, 2 * k, R, 29)).copy()
    lo, hi = np.asarray(one.lo), np.asarray(one.hi)
    if kind == "robots":
        ph = rng.uniform(0, 2 * math.pi, (n, R, 29))
        rows = rows + 0.05 * np.sin(2 * math.pi * 0.7 * t[None, :, None, None] + ph[:, None])
    else:
        kp[..., :12], kd[..., :12] = STIFF_KP, STIFF_KD
    if kind == "contact":
        for r in (0, 3):
            for side, sp, rl in (("l", 15, 16), ("r", 22, 23)):
                t0, dur = rng.uniform(0.55, 0.85, n), rng.uniform(0.15, 0.4, n)   # after D6's 0.5 s settle
                pt = rng.uniform(-1.6, -0.6, n)
                rt = rng.uniform(-0.3, 0.3, n) + (0.3 if side == "l" else -0.3)
                for i in range(n):
                    w_ = np.clip((t - t0[i]) / dur[i], 0, 1)
                    w_ = 0.5 - 0.5 * np.cos(math.pi * w_)
                    rows[i, :, r, sp] = q0[i, r, sp] + w_ * (pt[i] - q0[i, r, sp])
                    rows[i, :, r, rl] = q0[i, r, rl] + w_ * (rt[i] - q0[i, r, rl])
        lean, t0, dur = rng.uniform(0.0, 0.25, n), rng.uniform(0.5, 0.8, n), rng.uniform(0.2, 0.5, n)
        for i in range(n):
            w_ = np.clip((t - t0[i]) / dur[i], 0, 1)
            for j in (4, 10):                                      # the ankles' pitch: the body leans forward
                rows[i, :, 0, j] = q0[i, 0, j] + (0.5 - 0.5 * np.cos(math.pi * w_)) * lean[i]
    rows = np.clip(rows, lo, hi)
    S.update(robots=np.array(robots), xyz=xyz, q0=q0, z=np.full((n, R), BTM.STAND_Z), rows=rows, kp=kp, kd=kd,
             qd=np.zeros_like(rows), tau=np.zeros_like(rows), K=np.array(k), grip=np.full((n, k, R, 2), -1),
             grip_at=np.zeros((n, k, R, 2)))
    return S


# ------------------------------------------------------------------------------------------------ the match world
def _world(kind):
    for p in (SPORT, ROOT, os.path.join(SPORT, "tests"), os.path.join(ROOT, "framework")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import world as W
    W.SENSING = "off"
    W.GETUP_S = 1e9                                   # falls rule D (low-15): nobody stands a seat robot up
    w = W.World(seed=1, mode="solo" if kind in ("ball", "throw") else "3v3")
    w.hand_rng = None
    for a in w.arbs:
        a.limp = lambda d: None                       # rule D: a fallen seat robot stays its program's (no limp)
    w.game = kind == "contact"
    return W, w


def _record(W, w, rec):
    """Wrap the world: every control step each arbiter's applied targets / gains / feed-forward; every hand event."""
    for i, a in enumerate(w.arbs):
        orig = a.begin_step

        def begin(d, a=a, i=i, orig=orig):
            orig(d)
            assert not a.bias_mask.any() and np.array_equal(a.q_a, a.q_b), "a held group (not the player's)"
            rec["ctl"].setdefault(i, []).append((a.q_b.copy(), a.qd_des.copy(), (a.ff + a.wrist_ff).copy(),
                                                 a.kp.copy(), a.kd.copy()))
        a.begin_step = begin
    sh = w._set_hand

    def set_hand(i, h, closed):
        rec["hand"].append((int(w.n), int(i), int(h), bool(closed)))
        sh(i, h, closed)
    w._set_hand = set_hand
    stops = []
    w._stop = lambda kind, restart, **info: stops.append((int(w.k), kind, {k: info.get(k) for k in ("why", "rule",
                                                                                                    "robot", "fouled",
                                                                                                    "approach")}))
    rec["stops"] = stops


def _place(W, w, S, i):
    import mujoco
    d, m = w.d, w.m
    for j, r in enumerate(S["robots"]):
        x, y, yaw = S["xyz"][i, j]
        w.place(str(r), float(x), float(y), float(yaw))
        a, rig = w.arbs[w.idx[str(r)]], w.rigs[w.idx[str(r)]]
        d.qpos[a.qadr], d.qvel[a.vadr] = S["q0"][i, j], 0.0
        d.qpos[rig.fqadr + 2] = S["z"][i, j]
        rig.sync(d)
        a.reset(d, legs="agent")
    w.release_all()
    mujoco.mj_kinematics(m, d)
    if bool(S["in_hand"]):
        b = w.hand_body["A1"][1]
        d.qpos[w.bq:w.bq + 3] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ w.hold_anchor[1]
        d.qpos[w.bq + 3:w.bq + 7] = (1, 0, 0, 0)
        d.qvel[w.bv:w.bv + 6] = 0.0
        w.hands[0, 1] = True
        w._attach("A1", 1, instant=True)
    else:
        bs = S["ball"][i]
        d.qpos[w.bq:w.bq + 3], d.qpos[w.bq + 3:w.bq + 7] = bs[:3], (1, 0, 0, 0)
        d.qvel[w.bv:w.bv + 3], d.qvel[w.bv + 3:w.bv + 6] = bs[3:6], bs[6:9]
    d.qacc_warmstart[:] = 0.0
    mujoco.mj_forward(m, d)
    w.contacts, w.placed_k = [], {r: w.k for r in w.robots}
    w.track = {r: [] for r in w.robots}


def _observe(W, w, out, k):
    d = w.d
    out["ball_p"].append(w.ball_pos())
    out["ball_v"].append(w.ball_vel())
    out["joint"].append(np.stack([d.qpos[a.qadr] for a in w.arbs]))
    out["pelvis"].append(np.stack([d.qpos[rg.fqadr:rg.fqadr + 3] for rg in w.rigs]))
    out["fallen"].append(np.array([w.fallen[r] is not None for r in w.robots]))
    out["holder"].append(-1 if w.holder is None else w.idx[w.holder])
    ev = [e for e in w.events if e["k"] == k]
    out["through"].append(any(e["ev"] in ("basket", "basket_not_counted") for e in ev) or
                          bool(out.pop("_thr", False)))
    out["rim"].append(any(e["ev"] == "rim" for e in ev) or bool(out.pop("_rim", False)))
    rel = [e for e in ev if e["ev"] == "release"]
    out["release"].append(rel[0]["speed"] if rel else 0.0)


def _cpu_one(S, i):
    """One sample in the match world: (the recorded commands, the observed path)."""
    kind = str(S["kind"])
    W, w = _world(kind)
    rec = {"ctl": {}, "hand": []}
    out = {x: [] for x in ("ball_p", "ball_v", "joint", "pelvis", "fallen", "holder", "through", "rim", "release")}
    test = w._basket_test

    def bt(p0, z0):                                    # the ball's centre down through the ring (any mode)
        p1 = w.ball_pos()
        if w.holder is None and z0 >= W.C.RIM_Z > p1[2]:
            f = (z0 - W.C.RIM_Z) / (z0 - p1[2])
            if math.hypot(p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])) < W.C.RIM_R:
                out["_thr"] = True
        test(p0, z0)
    w._basket_test = bt
    rim_ids = w.rim_geoms
    orig_after = w._after_step

    def after(touched, holder0=None):
        if any((g1 == w.bg and g2 in rim_ids) or (g2 == w.bg and g1 in rim_ids) for g1, g2 in touched):
            out["_rim"] = True
        rc = set()
        for g1, g2 in touched:
            ra, rb = w.geom_robot.get(g1), w.geom_robot.get(g2)
            if ra and rb and ra != rb:
                rc.add((w.idx[min(ra, rb)], w.idx[max(ra, rb)]))
        out.setdefault("rr", []).append(sorted(rc))
        r_ = orig_after(touched, holder0)
        out.setdefault("contacts", []).extend((c[0], w.idx[c[1]], w.idx[c[2]], c[3], c[4]) for c in w.contacts
                                              if c[0] == w.k)
        return r_
    w._after_step = after
    _record(W, w, rec)
    out["stops_"] = rec["stops"]
    if kind == "throw":
        return _cpu_throw(W, w, S, i, rec, out)
    _place(W, w, S, i)
    k = int(S["K"])
    for kk in range(k):
        for j, r in enumerate(S["robots"]):
            c = slice(2 * kk, 2 * kk + 2)
            assert w.command(str(r), {"type": "joints", "q": S["rows"][i, c, j].tolist(), "qd": S["qd"][i, c, j].tolist(),
                                      "tau": S["tau"][i, c, j].tolist(), "kp": S["kp"][i, 2 * kk, j].tolist(),
                                      "kd": S["kd"][i, 2 * kk, j].tolist()}) == {}
        k0 = w.k
        w.advance()
        _observe(W, w, out, k0)
    return rec, out


def _cpu_throw(W, w, S, i, rec, out):
    """B9 throw i, placed as tests/test_basketball3x3.py test_b9 places it (its dry throw first, in a world of its own)."""
    import test_basketball3x3 as TB
    data = json.loads(open(TB.B9_THROWS).read())["heights"][f"{W.C.RIM_Z:g}"]
    spots = [(0.6, 0.0), (0.9, 0.9), (0.9, -0.9)] + [(5.333, a) for a in (0.0, 0.45, -0.45, 0.9, -0.9)]
    spots += [(6.8, a) for a in (0.0, 0.45, -0.45, 0.9, -0.9)] + [(6.65, math.pi / 2), (6.65, -math.pi / 2),
                                                                     (7.733, 0.0)]
    D, phi = spots[i]
    th = data[f"{D:g}"]
    sw = TB._Swing(th["x"])
    _, wd = _world("throw")
    seen, _, _ = TB._throw(wd, sw, th["release_ms"], 3.0, 5.0, 0.0)
    X = TB._crossing(seen["p"], seen["v"], W.C.RIM_Z)
    hd = np.array(seen["v"][:2]) / np.hypot(*seen["v"][:2])
    c, head = X + th["delta"] * hd, math.atan2(hd[1], hd[0])
    a = phi + math.pi - head
    rel = np.array([3.0, 5.0]) - c
    x, y = math.cos(a) * rel[0] - math.sin(a) * rel[1], math.sin(a) * rel[0] + math.cos(a) * rel[1]
    st0 = {}
    place = TB._place_holding

    def ph(w_, name, q0, x_, y_, yaw_):
        place(w_, name, q0, x_, y_, yaw_)
        d = w_.d
        st0.update(q0=d.qpos[w_.arbs[0].qadr].copy(), pelvis=d.qpos[w_.rigs[0].fqadr:w_.rigs[0].fqadr + 7].copy())
        w_.contacts, w_.track = [], {r: [] for r in w_.robots}
        rec["ctl"].clear()
        rec["hand"].clear()
        rec["n0"] = int(w_.n)
    TB._place_holding = ph
    adv = w.advance

    def advance():
        k0 = w.k
        adv()
        _observe(W, w, out, k0)
    w.advance = advance
    try:
        TB._throw(w, sw, th["release_ms"], x, y, a)
    finally:
        TB._place_holding = place
    out["start"] = dict(xyz=np.array([st0["pelvis"][0], st0["pelvis"][1], a]), z=st0["pelvis"][2], q0=st0["q0"],
                        quat=st0["pelvis"][3:], spot=np.array([D, phi]))
    return rec, out


def cpu_side(inp: str, outp: str, procs: int):
    S = dict(np.load(inp, allow_pickle=False))
    n = int(S["n"]) if str(S["kind"]) == "throw" else S["rows"].shape[0]
    jobs = [(inp, i) for i in range(n)]
    if procs > 1 and n > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(procs, n)) as pool:
            parts = pool.map(_cpu_job, jobs)
    else:
        parts = [_cpu_job(j) for j in jobs]
    import pickle
    with open(outp, "wb") as fh:
        pickle.dump(parts, fh)


def _cpu_job(args):
    inp, i = args
    S = dict(np.load(inp, allow_pickle=False))
    return _cpu_one(S, i)


def run_cpu(S: dict, work: str, procs: int):
    inp, outp = os.path.join(work, f"{S['kind']}_in.npz"), os.path.join(work, f"{S['kind']}_match.pkl")
    np.savez(inp, **S)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", inp, outp, "--procs", str(procs)],
                   check=True, env=env)
    return load_cpu(outp)


def load_cpu(path):
    import pickle
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ------------------------------------------------------------------------------------------------ the twin
def replay_inputs(S: dict, parts: list) -> dict:
    """The twin's inputs from the match side's records: per world step (n, K, 2, R, 29) targets, velocity targets,
    feed-forward, gains; the hands' events as grip / grip_at; the start states (the throw's from its placement)."""
    kind = str(S["kind"])
    n = len(parts)
    R = len(parts[0][0]["ctl"])
    Kc = max(len(p[0]["ctl"][0]) for p in parts)
    Kc += Kc % 2
    k = Kc // 2
    arr = {x: np.zeros((n, Kc, R, 29)) for x in ("rows", "qd", "tau", "kp", "kd")}
    grip, grip_at = np.full((n, k, R, 2), -1), np.zeros((n, k, R, 2))
    n0s = []
    for i, (rec, out) in enumerate(parts):
        for r in range(R):
            c = rec["ctl"][r]
            for kc in range(Kc):
                q, qd, ff, kp, kd = c[min(kc, len(c) - 1)]
                for x, v in zip(("rows", "qd", "tau", "kp", "kd"), (q, qd, ff, kp, kd)):
                    arr[x][i, kc, r] = v
        n0 = rec.get("n0", 0)
        n0s.append(n0)
        for nev, r, h, closed in rec["hand"]:
            due = nev - n0 - (0 if closed else 50)
            ws = max(0, due // 20)
            if ws < k:
                grip[i, ws, r, h] = int(closed)
                grip_at[i, ws, r, h] = (due - 20 * ws) * 1e-3
    T_ = {x: v.reshape(n, k, 2, R, 29) for x, v in arr.items()}
    T_.update(grip=grip, grip_at=grip_at, K=np.array(k))
    if kind == "throw":
        st = [p[1]["start"] for p in parts]
        T_.update(robots=np.array(["A1"]), xyz=np.stack([s["xyz"] for s in st])[:, None],
                  z=np.array([[s["z"]] for s in st]), q0=np.stack([s["q0"] for s in st])[:, None],
                  quat=np.stack([s["quat"] for s in st]), in_hand=np.array(True), spot=np.stack([s["spot"] for s in st]))
    else:
        T_.update({x: S[x] for x in ("robots", "xyz", "z", "q0", "in_hand") if x in S})
        if "ball" in S:
            T_["ball"] = S["ball"]
    return T_


def run_twin(T_: dict, device="cuda:0") -> dict:
    import torch
    sys.path.insert(0, LIB)
    import basketball_twin_gpu as BTG
    robots = [str(r) for r in T_["robots"]]
    n = T_["rows"].shape[0]
    tw = BTG.BasketballTwin(robots, num_envs=n, device=device, sensing=False, open_jitter=False,
                            graph=device.startswith("cuda"))
    dev = tw.dev
    f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
    tw.reset_referee(None)
    xyz = f(T_["xyz"])
    tw.place_robots(None, robots, xyz[..., 0], xyz[..., 1], xyz[..., 2], q=f(T_["q0"]), z=f(T_["z"]))
    if "quat" in T_:                                   # the throw's pelvis as placed (upright, its own yaw)
        with tw._in():
            tw.qpos[:, tw.r_q7[0, 3:]] = f(T_["quat"]).to(tw.qpos.dtype)
            tw._forward()
        tw._out()
    if bool(T_["in_hand"]):
        tw.place_ball_in_hand(None, "A1", "right")
    else:
        b = f(T_["ball"])
        tw.place_ball(None, b[:, :3], vel=b[:, 3:6], ang_vel=None)
        with tw._in():
            tw.qvel[:, tw.b_v6[3:]] = b[:, 6:9].to(tw.qvel.dtype)    # the free joint's own angular velocity
            tw._forward()
        tw._out()
    tw.reset_referee(None)
    out = {x: [] for x in ("ball_p", "ball_v", "joint", "pelvis", "fallen", "holder", "through", "rim", "release",
                           "rr", "approach", "foul", "foul_robot")}
    over = 0.0
    for kk in range(int(T_["K"])):
        a = {x: f(T_[x][:, kk]) for x in ("rows", "qd", "tau", "kp", "kd")}
        st = tw.step(a["rows"], grip=torch.as_tensor(T_["grip"][:, kk], device=dev),
                     grip_at=f(T_["grip_at"][:, kk]), qd=a["qd"], tau=a["tau"], kp=a["kp"], kd=a["kd"])
        e = st["events"]
        for x, v in (("ball_p", st["ball_pos"]), ("ball_v", st["ball_vel"]), ("joint", st["joint_pos"]),
                     ("pelvis", st["pelvis_pos"]), ("fallen", st["fallen"]), ("holder", st["holder"]),
                     ("through", e["through_ring"]), ("rim", e["rim"]), ("release", e["release_speed"]),
                     ("rr", e["robot_contact"]), ("approach", e["approach"]), ("foul", e["foul"]),
                     ("foul_robot", e["foul_robot"])):
            out[x].append(v.cpu().numpy())
        if kk % 10 == 0:
            o = tw.overflow()
            over = max(over, o["nefc_max"] / o["njmax"], o["contacts"] / o["naconmax"])
    res = {x: np.stack(v, 1) for x, v in out.items()}
    res["buffer_use"] = np.array(over)
    return res


# ------------------------------------------------------------------------------------------------ comparison
def _q(x, qs=(50, 95, 100)):
    x = np.asarray(x, float)
    return {f"p{q}": (float(np.percentile(x, q)) if len(x) else float("nan")) for q in qs}


def _cpu_arrays(parts, k):
    out = {}
    for x in ("ball_p", "ball_v", "joint", "pelvis", "fallen", "holder", "through", "rim", "release"):
        rows = []
        for _, o in parts:
            v = np.asarray(o[x])
            if len(v) < k:
                v = np.concatenate([v, np.repeat(v[-1:], k - len(v), 0)])
            rows.append(v[:k])
        out[x] = np.stack(rows)
    return out


def compare(kind: str, T_: dict, G: dict, parts: list) -> dict:
    k = int(T_["K"])
    C = _cpu_arrays(parts, k)
    n = len(parts)
    rep = {"samples": n, "buffer_use_max": float(G["buffer_use"])}
    ep = np.linalg.norm(G["ball_p"] - C["ball_p"], axis=-1)                  # (n, k)
    if kind == "ball":
        for t in (0.5, 1.0, 2.0):
            rep[f"ball_pos_err_m_{t:g}s"] = _q(ep[:, int(round(t / 0.02)) - 1])
        thr_g, thr_c = G["through"].any(1), C["through"].any(1)
        rim_g, rim_c = G["rim"].any(1), C["rim"].any(1)
        rep["through_ring_agree"] = float((thr_g == thr_c).mean())
        rep["through_ring_count"] = [int(thr_g.sum()), int(thr_c.sum())]
        rep["rim_agree"] = float((rim_g == rim_c).mean())
        rep["rim_count"] = [int(rim_g.sum()), int(rim_c.sum())]
        clean = ~rim_c & ~rim_g                                                # no ring contact: smooth flights
        rep["ball_pos_err_m_2s_without_ring"] = _q(ep[clean, -1])
        rep["ball_pos_err_m_2s_with_ring"] = _q(ep[rim_c | rim_g, -1])
        apex_g = [G["ball_p"][i, int(np.argmax(G["ball_v"][i, :, 2] < 0)):, 2].max() for i in range(n)]
        apex_c = [C["ball_p"][i, int(np.argmax(C["ball_v"][i, :, 2] < 0)):, 2].max() for i in range(n)]
        rep["height_after_first_fall_err_m"] = _q(np.abs(np.array(apex_g) - np.array(apex_c)))
    elif kind == "throw":
        rel_g = (G["release"] > 0).argmax(1)
        rel_c = (C["release"] > 0).argmax(1)
        rep["release_step_diff"] = _q(np.abs(rel_g - rel_c))
        idx = np.arange(n)
        rep["release_speed_err_ms"] = _q(np.abs(G["release"][idx, rel_g] - C["release"][idx, rel_c]))
        rep["release_speed_ms"] = _q(C["release"][idx, rel_c])
        k3 = np.minimum(rel_c + 15, k - 1)
        rep["ball_pos_err_m_0.3s_after_release"] = _q(ep[idx, k3])
        bg, bc = G["through"].any(1), C["through"].any(1)
        rep["basket_agree"] = float((bg == bc).mean())
        rep["baskets"] = [int(bg.sum()), int(bc.sum())]
        ej = np.abs(G["joint"] - C["joint"]).max(axis=(2, 3))
        rep["joint_err_rad_to_release"] = _q([ej[i, :max(1, rel_c[i])].max() for i in range(n)])
        fg, fc = G["fallen"].any(1)[:, 0], C["fallen"].any(1)[:, 0]
        rep["fell_agree"] = float((fg == fc).mean())
    elif kind == "robots":
        fc = C["fallen"]
        first = np.where(fc.any(2).any(1), fc.any(2).argmax(1), k)
        ej = np.abs(G["joint"] - C["joint"]).max(axis=(2, 3))
        epv = np.linalg.norm(G["pelvis"] - C["pelvis"], axis=-1).max(-1)
        rep["first_fall_s"] = _q(first * 0.02)
        rep["joint_err_rad_to_first_fall"] = _q([ej[i, :max(1, first[i])].max() for i in range(n)])
        rep["pelvis_err_m_to_first_fall"] = _q([epv[i, :max(1, first[i])].max() for i in range(n)])
        for t in (0.2, 0.5):
            rep[f"joint_err_rad_{t:g}s"] = _q(ej[:, int(round(t / 0.02)) - 1])
        rep["fallen_end_frac"] = [float(G["fallen"][:, -1].mean()), float(fc[:, -1].mean())]
        rep["fallen_end_agree"] = float((G["fallen"][:, -1] == fc[:, -1]).mean())
        rep["holder_end_agree"] = float((G["holder"][:, -1] == C["holder"][:, -1]).mean())
    else:
        rr_c = np.zeros((n, k), bool)
        for i, (_, o) in enumerate(parts):
            for kk, prs in enumerate(o["rr"][:k]):
                rr_c[i, kk] = (0, 3) in prs
        rr_g = G["rr"][:, :, 0, 3]
        hg, hc = rr_g.any(1), rr_c.any(1)
        rep["contact_agree"] = float((hg == hc).mean())
        rep["contacted"] = [int(hg.sum()), int(hc.sum())]
        both = hg & hc
        kg, kc = rr_g.argmax(1), rr_c.argmax(1)
        rep["first_contact_step_diff"] = _q(np.abs(kg - kc)[both])
        ag, ac = [], []
        for i, (_, o) in enumerate(parts):
            if not both[i]:
                continue
            c = [c for c in o["contacts"] if (c[1], c[2]) == (0, 3)]
            if not c:
                continue
            ac.append((c[0][3], c[0][4]))
            ag.append((G["approach"][i, kg[i], 0, 3], G["approach"][i, kg[i], 3, 0]))
        ag, ac = np.array(ag), np.array(ac)
        if len(ac):
            rep["approach_ms_match"] = _q(np.abs(ac).ravel())
            rep["approach_err_ms_first_impact"] = _q(np.abs(ag - ac).ravel())
        ej = np.abs(G["joint"] - C["joint"]).max(axis=(2, 3))
        rep["joint_err_rad_before_contact"] = _q([ej[i, :max(1, kc[i])].max() for i in range(n)])
        fouls_c = [next((s for s in o.get("stops_", []) if s[1] == "foul"), None) for _, o in parts]
        rep["foul_calls"] = [int((G["foul"] > 0).any(1).sum()), int(sum(f is not None for f in fouls_c))]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stage", default="all", choices=("all", "match", "twin", "compare"))
    ap.add_argument("--work", default="", help="a directory for the samples and both sides' records")
    ap.add_argument("--out", default="")
    ap.add_argument("--cpu-side", nargs=2, metavar=("IN", "OUT"))
    a = ap.parse_args()
    if a.cpu_side:
        return cpu_side(a.cpu_side[0], a.cpu_side[1], a.procs)
    import tempfile
    work = a.work or tempfile.mkdtemp(prefix="bb_parity_")
    os.makedirs(work, exist_ok=True)
    dev = "cuda:0" if a.device == "cuda" else a.device
    report = {"n": a.n, "seed": a.seed, "device": a.device, "trials": {}}
    for kind in a.kinds.split(","):
        t0 = time.time()
        sp = os.path.join(work, f"{kind}_match.pkl")
        if a.stage in ("all", "match"):
            S = make_samples(kind, a.n, a.seed)
            parts = run_cpu(S, work, a.procs)
            for _, o in parts:                                    # the match's referee calls (contact trial)
                o["stops_"] = o.get("stops_", [])
            if a.stage == "match":
                continue
        S = dict(np.load(os.path.join(work, f"{kind}_in.npz"), allow_pickle=False))
        parts = load_cpu(sp)
        T_ = replay_inputs(S, parts)
        t1 = time.time()
        gp = os.path.join(work, f"{kind}_twin.npz")
        if a.stage in ("all", "twin"):
            G = run_twin(T_, dev)
            np.savez(gp, **G)
            if a.stage == "twin":
                continue
        G = dict(np.load(gp))
        rep = compare(kind, T_, G, parts)
        rep["seconds"] = {"match": round(t1 - t0, 1), "twin": round(time.time() - t1, 1)}
        report["trials"][kind] = rep
        print(json.dumps({kind: rep}), flush=True)
    if a.out and report["trials"]:
        with open(a.out, "w") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
