"""Parity of the twin's ball (seat/ball_gpu.py, MuJoCo Warp, float32) with the match's (world.py World.ball_substep,
court.py, impact.py on MuJoCo 3.3.7, float64), same initial conditions, many samples:

  static   the four G1s of the match's scene frozen in random poses with random joint and base velocities (some wrists
           on their stops), a ball aimed at a random palm or body part of a random robot, one ball step on both sides:
           which robots it touches and with which part, the ball's velocity and position after, every robot's joint
           velocities after (the reaction), and the effective mass's work (the ball's speed change);
  flight   the robots far off the court, balls launched from the far half in a random wind (some into the net, under
           it, at the antennae), flown on both sides to the sand: the path every 10 ms, the crossings (point, inside
           the crossing space), net plane passes under, antenna touches, the landing point and time; and the same
           balls by the samplers' Warp kernel (ball_shots.flight);
  shots    the samplers' balls (ball_shots.ShotSampler: services and rally balls, some with margins, a short part of
           the court or no wind) flown by the match:
           each lands in the receiving court where the sampler said, over the net once inside the crossing space;
  moving   the four robots on CourtTwin (court_gpu) and on the match's World as court_parity runs them, the same
           joint commands (the waist and arms on random sines), 3 s: the server carrying the ball on its left palm
           and raising its arm (the carry, lift-off, toss or roll-off), or a ball launched at a palm or body part of
           a moving robot: the ball's path up to its first touch, toss or landing, the first touch (robot, part,
           1 ms step), the ball's velocity after it, the touched robot's joints after it (the reaction), the event
           sequence up to the landing and the landing. The robots themselves drift apart on the two sides (MuJoCo
           Warp float32 against MuJoCo float64: about 1e-3 rad of a joint after their first contact, court_parity),
           and a ball meeting them meets slightly different robots: its tolerances are on medians and agreement
           rates, the static trial's are on the ball's own physics.

    python3 seat/ball_parity.py --trial static --n 2048 --out report.json    (the kit's Python with torch, Warp and
                                                                              MuJoCo Warp; RO_MATCH_PYTHON: the
                                                                              match's python3 with MuJoCo 3.3.7)
The match's side runs in a subprocess (--cpu-side) in parallel processes (--procs).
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
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for _p in (SPORT, ROOT, HERE, os.path.join(ROOT, "framework")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

R = 4                                               # robots in the match's world
SB_PER_CONTROL = 10                                 # ball steps per control step
MOVING_STEPS = 300                                  # the moving trial: 3 s
Q_EVERY = 10                                        # its robots' joints compared every 10 control steps
TOL = {"static_touch_agree": 0.97, "static_v_median_ms": 0.01, "static_v_p95_ms": 0.1, "static_qvel_p95": 0.05,
       "flight_land_mm_max": 2.0, "flight_time_ms_max": 1.0, "flight_cross_mm_max": 2.0, "flight_event_agree": 0.995,
       "shots_legal": 0.995, "moving_first_within_1ms": 0.9, "moving_v_median_ms": 0.01,
       "moving_before_median_mm": 0.01, "moving_sequence_agree": 0.85, "moving_land_median_mm": 2.0}
# measured (g4: RTX PRO 6000, the official kit; revision 30, the palms in the collision tree; 11-03): static 236/236
# touches, the ball's velocity after them within 7e-5 m/s; flight landings within 0.1 mm; shots 1020/1020 legal;
# moving (512 worlds) first touches 95.7 % the same 1 ms step, 99.6 % within 1 ms, sequences 95.1 %, the ball's
# velocity after the first touch median 0.0011 m/s


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


# ------------------------------------------------------------------------------------------------ the match's side
def _world():
    import plugin
    import world as W
    w = W.World(plugin.S, np.zeros(3), [], looks=False, n=R)
    return w


def cpu_scene() -> dict:
    """The match's scene and World's indices (what CourtTwin gives the ball)."""
    import robot as RB
    import world as W
    import plugin
    w = _world()
    m = w.model
    return {"xml": W.scene_xml(plugin.S, [], looks=False, n=R), "geom_contype": m.geom_contype.tolist(),
            "geom_conaffinity": m.geom_conaffinity.tolist(), "body_contype": m.body_contype.tolist(),
            "body_conaffinity": m.body_conaffinity.tolist(), "palms": [list(map(int, p)) for p in w.palms],
            "parts": [list(map(int, p)) for p in w.parts], "pelvis": list(map(int, w.pelvis)),
            "dofs": [list(map(int, d)) for d in w.dofs], "stops": w.stops, "stand_z": RB.STAND_Z,
            "nq": m.nq, "nv": m.nv}


def _cpu_static(args):
    lo, hi, S = args
    import mujoco
    w = _world()
    m, d, b = w.model, w.data, w.ball
    out = []
    for i in range(lo, hi):
        d.qpos[:] = S["qpos"][i]
        d.qvel[:] = S["qvel"][i]
        mujoco.mj_forward(m, d)
        w.wind = np.asarray(S["wind"][i], float)
        b.held, b.p, b.v = None, np.array(S["p"][i], float), np.array(S["v"][i], float)
        b.top = b.top_before = float(b.p[2])
        ev = w.ball_substep(1.0)
        touch = [None] * R
        for e in ev:
            if e["kind"] == "touch" and touch[e["robot"]] is None:
                touch[e["robot"]] = {"part": 0 if e["part"] == "palm" else 1, "x": e["palm_x"], "z": e["palm_z"],
                                     "vx": e["vx"], "top": e["top"]}
        out.append({"p": b.p.tolist(), "v": b.v.tolist(), "qvel": d.qvel.tolist(), "touch": touch,
                    "kinds": sorted({e["kind"] for e in ev})})
    return out


def _cpu_flight(args):
    lo, hi, S = args
    import world as W
    w = _world()
    for i in range(R):
        w.place(i, 30.0 * (1 if i % 2 else -1), 30.0 * (1 if i < 2 else -1), 0.0)
    import mujoco
    mujoco.mj_forward(w.model, w.data)
    b = w.ball
    n_max = int(S["max_steps"])
    out = []
    for i in range(lo, hi):
        w.wind = np.asarray(S["wind"][i], float)
        b.held, b.p, b.v = None, np.array(S["p"][i], float), np.array(S["v"][i], float)
        b.top = b.top_before = float(b.p[2])
        path, ev_out, land = [], [], None
        for k in range(1, n_max + 1):
            t = round(k * W.BALL_DT, 4)
            for e in w.ball_substep(t):
                if e["kind"] == "land":
                    land = {"t": t, "point": e["point"], "top": e["top"]}
                    break
                ev_out.append({"kind": e["kind"], "k": k, **({"point": e["point"], "inside": bool(e["inside"])}
                                                             if e["kind"] == "cross" else {})})
            if k % SB_PER_CONTROL == 0:
                path.append(b.p.tolist())
            if land is not None:
                break
        out.append({"path": path, "events": ev_out, "land": land})
    return out


def _cpu_moving(args):
    """The moving trial on the match's world, as court_parity runs its robots (open, walkerless, the joint sensors
    off; every robot's 29 joint targets with kp, kd through World.command each control step); the ball held on the
    server's left palm from the start (World.hold) or launched at step k0 as plugin.Volley.launch sets it."""
    lo, hi, S = args
    import mujoco
    import plugin as P
    import world as W
    W.OPEN_ARB = {**W.OPEN_ARB, "sensing": None}
    K, kp, kd, arms = int(S["K"]), S["kp"].tolist(), S["kd"].tolist(), S["arms"].tolist()
    out = []
    for s in range(lo, hi):
        w = W.World(P.S, np.asarray(S["wind"][s], float), [], looks=False, n=R, open_robots=range(R),
                    walkerless=range(R))
        hold = bool(S["hold"][s])
        for i, (x, y, yaw) in enumerate(S["places"][s]):
            w.place(i, float(x), float(y), float(yaw), arms if hold and i == 0 else None)
        mujoco.mj_forward(w.model, w.data)
        b = w.ball
        if hold:
            w.hold(0)                                            # (else the new world's ball is out of play)
        k0 = 0 if hold else int(S["k0"][s])
        p, v, ev, qs = [], [], [], []
        for k in range(K):
            if k == k0 and not hold:
                b.held, b.p, b.v = None, np.array(S["p"][s], float), np.array(S["v"][s], float)
                b.top = b.top_before = float(b.p[2])
            for i in range(R):
                why = w.command(i, {"type": "joints", "q": S["rows"][s, k, i].tolist(), "kp": kp, "kd": kd})
                assert why is None, why
            for e in w.step():
                if e["kind"] == "net" or k < k0:
                    continue
                x = {"kind": e["kind"], "b": int(round(e["t"] / W.BALL_DT)) - 1}
                if e["kind"] == "touch":
                    x.update(robot=e["robot"], part=0 if e["part"] == "palm" else 1)
                elif e["kind"] == "toss":
                    x.update(robot=e["robot"], t=e["t"])
                elif e["kind"] == "land":
                    x.update(point=e["point"])
                ev.append(x)
            p.append(b.p.tolist())
            v.append(b.v.tolist())
            if k % Q_EVERY == Q_EVERY - 1:
                qs.append([w.data.qpos[w.arbs[i].qadr].tolist() for i in range(R)])
        out.append({"p": p, "v": v, "events": ev, "q": qs})
    return out

def run_cpu(kind: str, S: dict, procs: int) -> list:
    n = len(S["p"])
    chunks = [(lo, min(n, lo + max(1, n // (procs * 4))), S) for lo in range(0, n, max(1, n // (procs * 4)))]
    fn = {"static": _cpu_static, "flight": _cpu_flight, "moving": _cpu_moving}[kind]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            parts = pool.map(fn, chunks)
    else:
        parts = [fn(c) for c in chunks]
    return [r for p in parts for r in p]


def _cpu_subprocess(kind: str, payload: dict, procs: int):
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "in.npz"), os.path.join(td, "out.json")
        np.savez(a, **{k: np.asarray(v) for k, v in payload.items()})
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([SPORT, ROOT, HERE, os.path.join(ROOT, "framework")] + [
            p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])}
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", kind, "--inp", a, "--out", b,
                        "--procs", str(procs)], check=True, env=env, cwd=SPORT)
        return json.load(open(b))


# ------------------------------------------------------------------------------------------------ the twin's side
class Scene:
    """The match's scene on MuJoCo Warp with World's indices: the ball's view of a court twin (CourtTwin gives the
    same), for trials that do not step the robots."""

    def __init__(self, sc: dict, n: int, device: str):
        import mujoco
        import mujoco_warp as mjw
        import torch
        import warp as wp
        m = mujoco.MjModel.from_xml_string(sc["xml"])
        for f in ("geom_contype", "geom_conaffinity", "body_contype", "body_conaffinity"):
            getattr(m, f)[:] = sc[f]
        self.m, self.n_envs, self.dev = m, n, torch.device(device)
        d0 = mujoco.MjData(m)
        for i, dofs in enumerate(sc["dofs"]):                       # the robots apart, standing (few contacts)
            a = int(m.jnt_qposadr[m.dof_jntid[dofs[0]]])
            d0.qpos[a:a + 3] = (10.0 * i, 0.0, sc["stand_z"] + 0.2)
        mujoco.mj_forward(m, d0)
        with wp.ScopedDevice(device):
            self.wm = mjw.put_model(m)
            self.wd = mjw.put_data(m, d0, nworld=n, nconmax=256, njmax=1024)   # (no stepping)
        self.qpos, self.qvel = wp.to_torch(self.wd.qpos), wp.to_torch(self.wd.qvel)
        self.palm_geoms, self.parts, self.pelvis_bodies = sc["palms"], sc["parts"], sc["pelvis"]
        self.robot_dofs, self.stops = sc["dofs"], sc["stops"]

    def forward(self):
        import mujoco_warp as mjw
        import warp as wp
        with wp.ScopedDevice(str(self.dev)):
            mjw.forward(self.wm, self.wd)
        wp.synchronize()


def events(n: int, dev, S: int = 5, SB: int = SB_PER_CONTROL):
    """The twin's StepEvents fields the ball writes (CourtTwin.ev), zeroed."""
    import torch
    z = lambda *s, **k: torch.zeros(*s, device=dev, **k)  # noqa: E731
    B = torch.bool
    return SimpleNamespace(
        t_phys=z(S, n, dtype=torch.float64), t_ball=z(SB, n, dtype=torch.float64),
        toss=z(S, n, dtype=B), toss_t=z(S, n, dtype=torch.float64), toss_robot=z(S, n, dtype=torch.long),
        touch=z(SB, n, R, dtype=B), touch_part=z(SB, n, R, dtype=torch.int32), touch_at=z(SB, n, R, 3),
        touch_vx=z(SB, n, R), touch_top=z(SB, n, R), cross=z(SB, n, dtype=B), cross_point=z(SB, n, 3),
        cross_inside=z(SB, n, dtype=B), under=z(SB, n, dtype=B), antenna=z(SB, n, dtype=B), land=z(SB, n, dtype=B),
        land_point=z(SB, n, 2), land_top=z(SB, n))


def static_samples(sc: dict, n: int, seed: int, device: str) -> dict:
    """n contacts as play makes them: random poses and velocities of the four robots, a ball aimed at a random palm
    or part of a random robot, clear of every robot before its step and overlapping by no more than its travel in the
    step after it (the twin's own kinematics and shapes pick them; about a third of the balls miss)."""
    import torch
    import ball_gpu as BG
    rng = np.random.default_rng(seed)
    S = Scene(sc, n, device)
    ball = BG.BallPhysics(S)
    keep = {k: [] for k in ("qpos", "qvel", "p", "v", "wind", "geom")}
    got = 0
    for _ in range(40):
        D = _draw(sc, S, n, rng)
        ok = _clear_then_close(ball, S, D)
        for k in keep:
            keep[k].append(D[k][ok])
        got += int(ok.sum())
        if got >= n:
            break
    return {k: np.concatenate(v)[:n] for k, v in keep.items()}


def _draw(sc, S, n, rng) -> dict:
    import torch
    import warp as wp
    m = S.m
    qpos = np.repeat(m.qpos0[None], n, 0)
    qvel = np.zeros((n, m.nv))
    for i in range(R):
        dofs = np.asarray(sc["dofs"][i])
        root_q = int(m.jnt_qposadr[m.dof_jntid[dofs[0]]])
        side = -1 if i < 2 else 1
        x = side * rng.uniform(0.6, 3.8, n)
        y = rng.uniform(-1.9, 1.9, n)
        yaw = (0.0 if side < 0 else math.pi) + rng.uniform(-0.8, 0.8, n)
        qpos[:, root_q:root_q + 3] = np.stack([x, y, np.full(n, sc["stand_z"]) + rng.uniform(-0.05, 0.05, n)], -1)
        qpos[:, root_q + 3:root_q + 7] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
        for dof in dofs[6:]:
            j = int(m.dof_jntid[dof])
            lo, hi = m.jnt_range[j]
            a = int(m.jnt_qposadr[j])
            qpos[:, a] = np.clip((lo + hi) / 2 + rng.uniform(-0.45, 0.45, n) * (hi - lo), lo, hi)
            if "wrist_yaw" in m.joint(j).name:                          # some wrists on their stops
                on = rng.random(n) < 0.3
                qpos[on, a] = np.where(rng.random(on.sum()) < 0.5, lo, hi)
        qvel[:, dofs[:3]] = rng.normal(0, 0.3, (n, 3))
        qvel[:, dofs[3:6]] = rng.normal(0, 0.5, (n, 3))
        qvel[:, dofs[6:]] = rng.normal(0, 1.5, (n, len(dofs) - 6))
    S.qpos.copy_(torch.as_tensor(qpos, dtype=S.qpos.dtype))
    S.qvel.copy_(torch.as_tensor(qvel, dtype=S.qvel.dtype))
    S.forward()
    gx = wp.to_torch(S.wd.geom_xpos).cpu().numpy()
    who = rng.integers(0, R, n)
    palm = rng.random(n) < 0.5
    g = np.array([sc["palms"][j][rng.integers(0, 2)] if pm else sc["parts"][j][rng.integers(0, len(sc["parts"][j]))]
                  for j, pm in zip(who, palm)])
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = 0.1065
    s = rng.uniform(0.3, 1.1, n) * m.geom_rbound[g] + r
    target = gx[np.arange(n), g] + u * s[:, None]
    speed = rng.uniform(1.0, 15.0, n)
    dirn = -u + rng.normal(0, 0.4, (n, 3))
    dirn /= np.linalg.norm(dirn, axis=1, keepdims=True)
    v = dirn * speed[:, None]
    wind = np.concatenate([rng.uniform(-3, 3, (n, 2)), np.zeros((n, 1))], 1)
    return {"qpos": qpos, "qvel": qvel, "p": target - v * 0.001, "v": v, "wind": wind, "geom": g}


def _clear_then_close(ball, S, D) -> np.ndarray:
    """The balls clear of every robot at their start whose overlap after one ball step is within their travel."""
    import torch
    import ball_gpu as BG
    n = len(D["p"])
    w = torch.arange(n, device=S.dev)
    near = torch.ones(n, R, dtype=torch.bool, device=S.dev)
    start = torch.zeros(n, dtype=torch.long, device=S.dev)
    ball.p = torch.as_tensor(D["p"], dtype=torch.float32, device=S.dev)
    h0, _, _, _ = ball._hits(w, near, start)
    v = torch.as_tensor(D["v"], dtype=torch.float32, device=S.dev)
    ball.p, _ = BG.fly(ball.p, v, torch.as_tensor(D["wind"], dtype=torch.float32, device=S.dev))
    h1, dep, _, _ = ball._hits(w, near, start)
    deepest = torch.where(h1, dep, torch.zeros_like(dep)).max(-1).values
    travel = torch.linalg.vector_norm(v, dim=-1) * BG.C.dt
    ok = ~h0.any(-1) & (deepest <= travel + 1e-3)
    return ok.cpu().numpy()


def gpu_static(sc: dict, S: dict, device: str) -> dict:
    import torch
    import ball_gpu as BG
    n = len(S["p"])
    sc_ = Scene(sc, n, device)
    sc_.qpos.copy_(torch.as_tensor(S["qpos"], dtype=sc_.qpos.dtype))
    sc_.qvel.copy_(torch.as_tensor(S["qvel"], dtype=sc_.qvel.dtype))
    sc_.forward()
    ball = BG.BallPhysics(sc_)
    ids = torch.arange(n, device=sc_.dev)
    ball.launch(ids, torch.as_tensor(S["p"]), torch.as_tensor(S["v"]))
    ball.set_wind(ids, torch.as_tensor(S["wind"]))
    ev = events(n, sc_.dev)
    t0 = time.time()
    ball._substep(ev, 0, ball.live.clone())
    torch.cuda.synchronize() if sc_.dev.type == "cuda" else None
    return {"p": ball.p.double().cpu().numpy(), "v": ball.v.double().cpu().numpy(),
            "qvel": sc_.qvel.double().cpu().numpy(), "touch": ev.touch[0].cpu().numpy(),
            "part": ev.touch_part[0].cpu().numpy(), "at": ev.touch_at[0].double().cpu().numpy(),
            "vx": ev.touch_vx[0].double().cpu().numpy(), "top": ev.touch_top[0].double().cpu().numpy(),
            "wall_s": time.time() - t0}


def flight_samples(n: int, seed: int) -> dict:
    """Balls from the far half (x > 0) towards the near one, any wind up to the match's: over the net, into it, under
    it, at the antennae."""
    rng = np.random.default_rng(seed)
    p = np.stack([rng.uniform(0.2, 5.0, n), rng.uniform(-2.6, 2.6, n), rng.uniform(0.3, 2.6, n)], -1)
    az = math.pi + rng.uniform(-0.6, 0.6, n)
    el = np.radians(rng.uniform(-20, 65, n))
    sp = rng.uniform(3.0, 18.0, n)
    v = np.stack([sp * np.cos(el) * np.cos(az), sp * np.cos(el) * np.sin(az), sp * np.sin(el)], -1)
    ws, wh = rng.uniform(0, 5.0, n), rng.uniform(-math.pi, math.pi, n)
    wind = np.stack([ws * np.cos(wh), ws * np.sin(wh), np.zeros(n)], -1)
    return {"p": p, "v": v, "wind": wind, "max_steps": np.array(8000)}


def gpu_flight(sc: dict, S: dict, device: str) -> dict:
    import torch
    import ball_gpu as BG
    n = len(S["p"])
    sc_ = Scene(sc, n, device)
    q = sc_.qpos.clone()
    for i in range(R):                                                # the robots far away, as on the CPU side
        root_q = int(sc_.m.jnt_qposadr[sc_.m.dof_jntid[sc["dofs"][i][0]]])
        q[:, root_q] = 30.0 * (1 if i % 2 else -1)
        q[:, root_q + 1] = 30.0 * (1 if i < 2 else -1)
    sc_.qpos.copy_(q)
    sc_.forward()
    ball = BG.BallPhysics(sc_)
    ids = torch.arange(n, device=sc_.dev)
    ball.launch(ids, torch.as_tensor(S["p"]), torch.as_tensor(S["v"]))
    ball.set_wind(ids, torch.as_tensor(S["wind"]))
    n_max = int(S["max_steps"])
    path = []
    land_t = torch.full((n,), -1.0, dtype=torch.float64, device=sc_.dev)
    land_pt = torch.zeros(n, 2, device=sc_.dev)
    crosses, unders, antennas = [], [], []
    t0 = time.time()
    k = 0
    while k < n_max and bool(ball.live.any()):
        ev = events(n, sc_.dev)
        for s in range(5):
            ball.after_physics(ev, s)
        for b in range(SB_PER_CONTROL):
            kk = k + b + 1
            new = ev.land[b] & (land_t < 0)
            land_t = torch.where(new, kk * 0.001, land_t)
            land_pt = torch.where(new[:, None], ev.land_point[b], land_pt)
            if bool(ev.cross[b].any()):
                for i in ev.cross[b].nonzero().flatten().tolist():
                    crosses.append((i, kk, ev.cross_point[b, i].tolist(), bool(ev.cross_inside[b, i])))
            for lst, f in ((unders, ev.under), (antennas, ev.antenna)):
                if bool(f[b].any()):
                    lst.extend((i, kk) for i in f[b].nonzero().flatten().tolist())
        k += SB_PER_CONTROL
        path.append(ball.p.double().cpu().numpy())
    torch.cuda.synchronize() if sc_.dev.type == "cuda" else None
    return {"path": np.stack(path, 1), "land_t": land_t.cpu().numpy(), "land_pt": land_pt.double().cpu().numpy(),
            "crosses": crosses, "unders": unders, "antennas": antennas, "wall_s": time.time() - t0}



# ------------------------------------------------------------------------------------------------ moving robots
def _court(n: int, device: str):
    """A court twin as court_parity builds it (the joint sensors off) and the chain's kp, kd."""
    import court_gpu as CG
    import court_parity as CP
    from bodies.gpu.chain import Chain
    c = Chain.from_json(CP.CHAIN)
    c.sensing = None
    return CG.CourtTwin(CP.MODEL, c, num_envs=n, device=device, ball=True), np.asarray(c.kp, float), \
        np.asarray(c.kd, float)


def _set_up(tw, S: dict, launch: bool = True):
    """The worlds of S on the twin: the places, the server's serve pose and ball in the hold worlds, the wind, the
    launches (at their steps)."""
    import torch
    dev = tw.dev
    pl = torch.as_tensor(S["places"], dtype=torch.float32, device=dev)
    tw.reset(pos=pl[..., :2], yaw=pl[..., 2])
    h = np.flatnonzero(S["hold"])
    if len(h):                                       # (the same places, robot 0 serving)
        tw.next_rally(torch.as_tensor(h, device=dev))
    tw.ball.set_wind(None, torch.as_tensor(S["wind"], dtype=torch.float32, device=dev))
    a = np.flatnonzero(~S["hold"])
    if launch and len(a):
        ids = torch.as_tensor(a, device=dev)
        tw.launch(ids, S["p"][a], S["v"][a], to_side=torch.as_tensor(S["to_side"][a], device=dev),
                  at_step=torch.as_tensor(S["k0"][a], device=dev))


def moving_samples(n: int, seed: int, device: str) -> dict:
    """The moving trial's worlds: the four robots at a service's places (court_parity), the waist and arms of each on
    random sines (court_parity's wave); a quarter hold the ball on the server's left palm from the start (its serve
    pose, then its left shoulder raised at a random time and speed: carried, lifted off, tossed or rolled off); the
    rest launch a ball at step k0 aimed (without drag) at a random palm or body part of a random robot at step k_hit,
    where a first run of the twin without the ball puts that geom (some miss, some meet another robot first); a random
    wind up to the match's."""
    import torch
    import ball_gpu as BG
    import court_parity as CP
    C = BG.C
    rng = np.random.default_rng(seed)
    K = MOVING_STEPS
    facts = CP._facts()
    tw, kp, kd = _court(n, device)
    t = (np.arange(K) + 1) * tw.c.control_dt
    rest = tw.rest.view(R, -1)[0].cpu().numpy().astype(float)
    rows = np.tile(rest, (n, K, R, 1))
    f, ph = rng.uniform(0.3, 1.2, (n, R, 17)), rng.uniform(0, 2 * math.pi, (n, R, 17))
    a = rng.uniform(0.05, 0.35, (n, R, 17))
    a[..., :3] *= 0.4                                                  # the waist gently
    rows[..., 12:] += a[:, None] * np.sin(2 * math.pi * f[:, None] * t[None, :, None, None] + ph[:, None])
    hold = rng.random(n) < 0.25
    arms = np.asarray(facts["placement"]["server_arms"], float)
    for w in np.flatnonzero(hold):                                     # the server's toss
        rows[w, :, 0, 15:29] = arms
        u = np.clip((t - rng.uniform(0.2, 1.0)) / rng.uniform(0.08, 0.4), 0, 1)
        u = u * u * (3 - 2 * u)
        rows[w, :, 0, 15] = arms[0] - rng.uniform(0.4, 1.8) * u           # the left shoulder's pitch
        rows[w, :, 0, 18] = arms[3] + rng.uniform(-0.6, 0.6) * u          # the left elbow
    ws, wh = rng.uniform(0, C.wind_max, n), rng.uniform(-math.pi, math.pi, n)
    S = {"places": np.tile(np.asarray(CP._places(), float), (n, 1, 1)), "rows": rows.astype(np.float32),
         "kp": kp, "kd": kd, "arms": arms, "hold": hold, "K": np.array(K),
         "wind": np.stack([ws * np.cos(wh), ws * np.sin(wh), np.zeros(n)], -1)}
    # the targets, where the twin's robots put them without a ball
    tgt_r = rng.integers(0, R, n)
    pg = tw.palm_geoms.cpu().numpy()
    tgt_g = np.array([pg[r, rng.integers(2)] if rng.random() < 0.5 else rng.choice(tw.parts[r]) for r in tgt_r])
    k_hit = rng.integers(40, K - 140, n)
    m = rng.integers(5, 40, n)
    S["k0"] = k_hit - m
    _set_up(tw, S, launch=False)
    gx = torch.as_tensor(tgt_g, device=tw.dev)
    rows_t = torch.as_tensor(S["rows"], device=tw.dev)
    kp_t, kd_t = (torch.as_tensor(x, dtype=torch.float32, device=tw.dev) for x in (kp, kd))
    X = np.zeros((n, 3))
    ar = torch.arange(n, device=tw.dev)
    for k in range(int(k_hit.max())):
        tw.step(rows_t[:, k], kp=kp_t, kd=kd_t)
        at = np.flatnonzero(k_hit - 1 == k)
        if len(at):
            X[at] = tw.ball.geom_xpos[ar, gx][at].double().cpu().numpy()
    X += rng.uniform(-0.08, 0.08, (n, 3))
    yaw = S["places"][np.arange(n), tgt_r, 2]
    az, el = yaw + rng.uniform(-1.2, 1.2, n), rng.uniform(-0.3, 0.8, n)
    T = m * tw.c.control_dt
    d = rng.uniform(3.0, 12.0, n) * T
    p0 = X + d[:, None] * np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    p0[:, 2] = np.maximum(p0[:, 2], C.r + 0.05)
    g = np.array([0.0, 0.0, C.g])
    S["p"], S["v"] = p0, (X - p0 - 0.5 * g * T[:, None] ** 2) / T[:, None]
    S["to_side"] = tw.sides()[ar, torch.as_tensor(tgt_r, device=tw.dev)].cpu().numpy()
    S["target"] = np.stack([tgt_r, k_hit], -1)
    del tw
    torch.cuda.empty_cache()
    return S


def gpu_moving(S: dict, device: str) -> dict:
    """The moving trial on the court twin: the ball each control step, its events (as the match's: the ball step's
    index from the start, robot, part, toss time, landing point), the robots' joints every Q_EVERY steps."""
    import torch
    n, K = len(S["hold"]), int(S["K"])
    tw, _, _ = _court(n, device)
    _set_up(tw, S)
    rows = torch.as_tensor(S["rows"], device=tw.dev)
    kp, kd = (torch.as_tensor(S[k], dtype=torch.float32, device=tw.dev) for k in ("kp", "kd"))
    rec = {k: [] for k in ("p", "v", "touch", "part", "cross", "under", "antenna", "land", "land_point", "toss",
                           "toss_t", "q")}
    torch.cuda.synchronize()
    t0 = time.time()
    for k in range(K):
        tw.step(rows[:, k], kp=kp, kd=kd)
        ev = tw.ev
        for key, x in (("p", tw.ball.p), ("v", tw.ball.v), ("touch", ev.touch), ("part", ev.touch_part),
                       ("cross", ev.cross), ("under", ev.under), ("antenna", ev.antenna), ("land", ev.land),
                       ("land_point", ev.land_point), ("toss", ev.toss), ("toss_t", ev.toss_t)):
            rec[key].append(x.clone())
        if k % Q_EVERY == Q_EVERY - 1:
            rec["q"].append(tw.state()["joint_pos"].clone())
    torch.cuda.synchronize()
    wall = time.time() - t0
    G = {k: torch.stack(x).cpu().numpy() for k, x in rec.items()}
    G["wall_s"] = wall
    G["events"] = _gpu_events(G, S)
    return G


def _gpu_events(G: dict, S: dict) -> list:
    """The twin's events per world as the match's lists (ball step index b = k * 10 + slot; in the match's order
    within a ball step: the robots' touches, the crossing or under, the antenna, the landing)."""
    n = len(S["hold"])
    out = [[] for _ in range(n)]
    sb = SB_PER_CONTROL
    for k, s, w in zip(*np.nonzero(G["toss"])):
        out[w].append((int(round(G["toss_t"][k, s, w] / 1e-3)) - 1, 0, {"kind": "toss", "robot": 0,
                                                                        "t": float(G["toss_t"][k, s, w])}))
    for k, b, w, r in zip(*np.nonzero(G["touch"])):
        out[w].append((k * sb + b, 1 + r, {"kind": "touch", "robot": int(r), "part": int(G["part"][k, b, w, r] != 0)}))
    for key, o in (("cross", 10), ("under", 10), ("antenna", 11), ("land", 12)):
        for k, b, w in zip(*np.nonzero(G[key])):
            e = {"kind": key}
            if key == "land":
                e["point"] = G["land_point"][k, b, w].tolist()
            out[w].append((k * sb + b, o, e))
    return [[{**e, "b": int(i)} for i, _, e in sorted(x, key=lambda y: (y[0], y[1]))] for x in out]


def _first(evs, kinds=("touch", "toss")):
    return next((e for e in evs if e["kind"] in kinds), None)


def _key(e) -> tuple:
    return (e["kind"], e.get("robot"), e.get("part"))


def _until_land(evs: list) -> list:
    """Up to the first landing (the twin's ball is out of play then; the match's flies on into the sand), one touch
    per robot and ball step (the twin's StepEvents)."""
    out, seen = [], set()
    for e in evs:
        if e["kind"] == "touch":
            if (e["b"], e["robot"]) in seen:
                continue
            seen.add((e["b"], e["robot"]))
        out.append(e)
        if e["kind"] == "land":
            break
    return out


def compare_moving(S: dict, G: dict, Cp: list) -> dict:
    n = len(Cp)
    first_agree, first_near, seq_agree, n_first = 0, 0, 0, 0
    before_mm, v_ms, p_mm, q_rad, q_before, land_mm, land_ms, toss_ms = [], [], [], [], [], [], [], []
    kinds = {}
    for w in range(n):
        c = Cp[w]
        ec, eg = _until_land(c["events"]), _until_land(G["events"][w])
        pc, pg = np.asarray(c["p"]), G["p"][:, w]
        start = 0 if S["hold"][w] else int(S["k0"][w])
        fc, fg = _first(ec), _first(eg)
        for e in ec:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        bs = [e["b"] for e in (fc, fg, _first(ec, ("land",)), _first(eg, ("land",))) if e is not None]
        k1 = min(bs) // SB_PER_CONTROL if bs else len(pc)          # (the first touch, toss or landing)
        if k1 > start:
            before_mm.append(1e3 * np.abs(pc[start:k1] - pg[start:k1]).max())
        qc = np.asarray(c["q"])
        j1 = min(len(qc), k1 // Q_EVERY)                     # the joint samples (k = j Q_EVERY + 9) before it
        if j1:
            q_before.append(np.abs(qc[:j1] - G["q"][:j1, w]).max())
        if fc is not None or fg is not None:
            n_first += 1
            if fc is not None and fg is not None and _key(fc) == _key(fg):
                first_near += abs(fc["b"] - fg["b"]) <= 1
                if fc["b"] == fg["b"]:
                    first_agree += 1
                    k = fc["b"] // SB_PER_CONTROL
                    v_ms.append(np.abs(np.asarray(c["v"][k]) - G["v"][k, w]).max())
                    p_mm.append(1e3 * np.abs(pc[k] - pg[k]).max())
                    if fc["kind"] == "toss":
                        toss_ms.append(1e3 * abs(fc["t"] - fg["t"]))
                    else:
                        j = (k + 1) // Q_EVERY                      # the first joint sample a step on
                        if j < len(qc):
                            r = fc["robot"]
                            q_rad.append(np.abs(qc[j, r] - G["q"][j, w, r]).max())
        if [_key(e) for e in ec] == [_key(e) for e in eg]:
            seq_agree += 1
            if ec and ec[-1]["kind"] == "land":
                land_mm.append(1e3 * np.linalg.norm(np.subtract(ec[-1]["point"], eg[-1]["point"])))
                land_ms.append(abs(ec[-1]["b"] - eg[-1]["b"]))
    return {"worlds": n, "hold": int(S["hold"].sum()), "match_events": kinds, "first_events": n_first,
            "first_agree": first_agree / max(1, n_first), "first_within_1ms": first_near / max(1, n_first),
            "sequence_agree": seq_agree / n, "before_first_mm": q(before_mm), "joints_before_first_rad": q(q_before),
            "v_after_first_ms": q(v_ms), "p_after_first_mm": q(p_mm), "reaction_joints_rad": q(q_rad),
            "toss_time_ms": q(toss_ms), "land_mm": q(land_mm), "land_time_ms": q(land_ms)}


def q(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())} if len(x) \
        else None


def compare_static(S: dict, G: dict, Cp: list) -> dict:
    n = len(Cp)
    ct = np.array([[r["touch"][i] is not None for i in range(R)] for r in Cp])
    gt = G["touch"].astype(bool)
    agree = (ct == gt).all(1)
    both = agree & ct.any(1)
    dv = np.linalg.norm(G["v"] - np.array([r["v"] for r in Cp]), axis=1)
    dp = np.linalg.norm(G["p"] - np.array([r["p"] for r in Cp]), axis=1) * 1000
    dq = np.abs(G["qvel"] - np.array([r["qvel"] for r in Cp])).max(1)
    dv0 = np.linalg.norm(np.array([r["v"] for r in Cp]) - S["v"], axis=1)
    part_agree = [all(Cp[k]["touch"][i]["part"] == G["part"][k, i] for i in range(R) if ct[k, i]) for k in
                  np.flatnonzero(both)]
    return {"n": n, "touched_match": int(ct.any(1).sum()), "touched_twin": int(gt.any(1).sum()),
            "touch_agree": float(agree.mean()), "part_agree": float(np.mean(part_agree)) if part_agree else None,
            "v_ms_all": q(dv[agree]), "v_ms_touched": q(dv[both]), "dv_ball_touched": q(dv0[both]),
            "p_mm_all": q(dp[agree]), "qvel_max_touched": q(dq[both]), "qvel_max_untouched": q(dq[agree & ~ct.any(1)]),
            "disagree": [int(i) for i in np.flatnonzero(~agree)[:20]]}


def compare_flight(S: dict, G: dict, Cp: list) -> dict:
    n = len(Cp)
    cl = np.array([r["land"] is not None for r in Cp])
    gl = G["land_t"] >= 0
    both = cl & gl
    ct = np.array([r["land"]["t"] if r["land"] else -1 for r in Cp])
    cpt = np.array([r["land"]["point"] if r["land"] else [0, 0] for r in Cp])
    dt = np.abs(ct[both] - G["land_t"][both]) * 1000
    dl = np.linalg.norm(cpt[both] - G["land_pt"][both], axis=1) * 1000
    dpath = []
    for i in range(n):
        a = np.asarray(Cp[i]["path"])
        b = G["path"][i, :len(a)]
        if len(a):
            dpath.append(np.linalg.norm(a - b, axis=1).max() * 1000)
    gc = {}
    for i, k, pt, ins in G["crosses"]:
        gc.setdefault(i, []).append((k, pt, ins))
    gu = {}
    for i, k in G["unders"]:
        gu.setdefault(i, []).append(k)
    ga = {}
    for i, k in G["antennas"]:
        ga.setdefault(i, []).append(k)
    ev_agree, dcross, ins_agree = [], [], []
    for i in range(n):
        cc = [(e["k"], e["point"], e["inside"]) for e in Cp[i]["events"] if e["kind"] == "cross"]
        cu = [e["k"] for e in Cp[i]["events"] if e["kind"] == "under"]
        ca = [e["k"] for e in Cp[i]["events"] if e["kind"] == "antenna"]
        g_c = gc.get(i, [])
        ok = len(cc) == len(g_c) and cu == gu.get(i, []) and bool(ca) == bool(ga.get(i, []))
        ev_agree.append(ok)
        for (k1, p1, i1), (k2, p2, i2) in zip(cc, g_c):
            dcross.append(np.linalg.norm(np.asarray(p1) - np.asarray(p2)) * 1000)
            ins_agree.append(i1 == i2)
    return {"n": n, "land_agree": float((cl == gl).mean()), "land_mm": q(dl), "land_time_ms": q(dt),
            "path_mm_max": q(dpath), "event_agree": float(np.mean(ev_agree)), "cross_mm": q(dcross),
            "inside_agree": float(np.mean(ins_agree)) if ins_agree else None,
            "crosses_match": sum(len([e for e in r["events"] if e["kind"] == "cross"]) for r in Cp),
            "unders_match": sum(len([e for e in r["events"] if e["kind"] == "under"]) for r in Cp),
            "antennas_match": sum(1 for r in Cp if any(e["kind"] == "antenna" for e in r["events"])),
            "disagree": [int(i) for i in np.flatnonzero(~np.asarray(ev_agree))[:20]]}


def compare_kernel(F: dict, Cp: list) -> dict:
    """ball_shots.flight (the samplers' Warp kernel) against the match's flight of the same balls."""
    n = len(Cp)
    cl = np.array([r["land"] is not None for r in Cp])
    gl = F["kind"] == 1
    both = cl & gl
    cpt = np.array([r["land"]["point"] if r["land"] else [0, 0] for r in Cp])
    ct = np.array([r["land"]["t"] if r["land"] else -1 for r in Cp])
    ev = []
    for i in range(n):
        cc = [e for e in Cp[i]["events"] if e["kind"] == "cross"]
        ok = len(cc) == F["crosses"][i] and bool([e for e in Cp[i]["events"] if e["kind"] == "under"]) == \
            bool(F["under"][i]) and bool([e for e in Cp[i]["events"] if e["kind"] == "antenna"]) == bool(F["antenna"][i])
        if cc and ok:
            ok = bool(cc[0]["inside"]) == bool(F["inside"][i])
        ev.append(ok)
    return {"land_agree": float((cl == gl).mean()),
            "land_mm": q(np.linalg.norm(cpt[both] - F["land"][both], axis=1) * 1000),
            "land_time_ms": q(np.abs(ct[both] - F["t"][both]) * 1000), "event_agree": float(np.mean(ev))}


def shot_samples(n: int, seed: int, device: str) -> dict:
    """Balls of every sampler (ball_shots.ShotSampler): services and rally balls, with and without margins."""
    import ball_shots as BS
    sm = BS.ShotSampler(device=device, seed=seed)
    k = max(1, n // 5)
    parts = [("serve", sm.serves(k)), ("serve_margins", sm.serves(k, net_margin=0.3, line_margin=0.3)),
             ("rally", sm.rally(k)), ("rally_short", sm.rally(k, land_x=(-2.0, 0.0))),
             ("rally_calm", sm.rally(k, wind=(0.0, 0.0)))]
    out = {f: np.concatenate([x[f].double().cpu().numpy() for _, x in parts]) for f in ("p", "v", "wind", "land")}
    out["kind"] = np.concatenate([[nm] * len(x["p"]) for nm, x in parts])
    out["max_steps"] = np.array(8000)
    return out


def compare_shots(S: dict, Cp: list) -> dict:
    """Each sampled ball as the match flies it: lands in the receiving court (x < 0, lines in) where the sampler said,
    after crossing the net once inside the crossing space, never under it or at an antenna."""
    legal, dl = [], []
    by = {}
    for i, r in enumerate(Cp):
        cc = [e for e in r["events"] if e["kind"] == "cross"]
        bad = [e for e in r["events"] if e["kind"] in ("under", "antenna")]
        L = r["land"]
        ok = L is not None and len(cc) == 1 and bool(cc[0]["inside"]) and not bad and \
            -4.2 <= L["point"][0] <= 0 and abs(L["point"][1]) <= 2.1
        legal.append(ok)
        by.setdefault(str(S["kind"][i]), []).append(ok)
        if L is not None:
            dl.append(np.linalg.norm(np.asarray(L["point"]) - S["land"][i]) * 1000)
    return {"n": len(Cp), "legal": float(np.mean(legal)), "by_kind": {k: float(np.mean(v)) for k, v in by.items()},
            "land_mm": q(dl)}


def check(rep: dict) -> list:
    """The failures of a report against TOL."""
    f = []
    s = rep.get("static")
    if s:
        if s["touch_agree"] < TOL["static_touch_agree"]:
            f.append(f"static: touches agree in {s['touch_agree']:.3f}")
        if s["v_ms_touched"] and (s["v_ms_touched"]["median"] > TOL["static_v_median_ms"]
                                  or s["v_ms_touched"]["p95"] > TOL["static_v_p95_ms"]):
            f.append(f"static: ball velocity after a contact differs {s['v_ms_touched']}")
        if s["qvel_max_touched"] and s["qvel_max_touched"]["p95"] > TOL["static_qvel_p95"]:
            f.append(f"static: reaction differs {s['qvel_max_touched']}")
    fl = rep.get("flight")
    if fl:
        if fl["land_mm"] and fl["land_mm"]["max"] > TOL["flight_land_mm_max"]:
            f.append(f"flight: landing points differ {fl['land_mm']}")
        if fl["land_time_ms"] and fl["land_time_ms"]["max"] > TOL["flight_time_ms_max"]:
            f.append(f"flight: landing times differ {fl['land_time_ms']}")
        if fl["event_agree"] < TOL["flight_event_agree"]:
            f.append(f"flight: events agree in {fl['event_agree']:.4f}")
        if fl["cross_mm"] and fl["cross_mm"]["max"] > TOL["flight_cross_mm_max"]:
            f.append(f"flight: crossing points differ {fl['cross_mm']}")
        kf = fl.get("kernel")
        if kf and (kf["land_agree"] < 1.0 or kf["event_agree"] < TOL["flight_event_agree"]
                   or (kf["land_mm"] and kf["land_mm"]["max"] > TOL["flight_land_mm_max"])):
            f.append(f"flight: the samplers' kernel differs {kf}")
    mv = rep.get("moving")
    if mv:
        if mv["first_within_1ms"] < TOL["moving_first_within_1ms"]:
            f.append(f"moving: first touches agree within 1 ms in {mv['first_within_1ms']:.3f}")
        if mv["sequence_agree"] < TOL["moving_sequence_agree"]:
            f.append(f"moving: event sequences agree in {mv['sequence_agree']:.3f}")
        for key, tol in (("v_after_first_ms", "moving_v_median_ms"), ("before_first_mm", "moving_before_median_mm"),
                         ("land_mm", "moving_land_median_mm")):
            if mv[key] and mv[key]["median"] > TOL[tol]:
                f.append(f"moving: {key} {mv[key]}")
    sh = rep.get("shots")
    if sh and sh["legal"] < TOL["shots_legal"]:
        f.append(f"shots: legal in the match {sh['legal']:.4f} {sh['by_kind']}")
    return f


def run(trials: str = "static,flight,shots,moving", n: int = 1024, n_moving: int = 256, seed: int = 0,
        device: str = "cuda:0", procs: int = 8) -> dict:
    """The trials on the kit's Python (the match's side in a subprocess of RO_MATCH_PYTHON): the report, its
    failures against TOL in rep["failures"]."""
    import torch
    sc = _cpu_subprocess("scene", {}, 1)
    rep = {"tolerances": TOL, "n": n, "n_moving": n_moving, "seed": seed}
    if "static" in trials:
        S = static_samples(sc, n, seed, device)
        G = gpu_static(sc, S, device)
        Cp = _cpu_subprocess("static", {k: S[k] for k in ("qpos", "qvel", "p", "v", "wind")}, procs)
        rep["static"] = compare_static(S, G, Cp)
        rep["static"]["gpu_wall_s"] = round(G["wall_s"], 3)
    if "flight" in trials:
        S = flight_samples(n, seed)
        G = gpu_flight(sc, S, device)
        Cp = _cpu_subprocess("flight", S, procs)
        rep["flight"] = compare_flight(S, G, Cp)
        rep["flight"]["gpu_wall_s"] = round(G["wall_s"], 3)
        import ball_shots as BS
        F = BS.flight(*(torch.as_tensor(S[k], dtype=torch.float64, device=device) for k in ("p", "v", "wind")))
        rep["flight"]["kernel"] = compare_kernel({k: x.cpu().numpy() for k, x in F.items()}, Cp)
    if "moving" in trials:
        S = moving_samples(n_moving, seed, device)
        G = gpu_moving(S, device)
        Cp = _cpu_subprocess("moving", {k: S[k] for k in ("places", "rows", "kp", "kd", "arms", "hold", "K", "wind",
                                                          "k0", "p", "v")}, procs)
        rep["moving"] = compare_moving(S, G, Cp)
        rep["moving"]["gpu_wall_s"] = round(G["wall_s"], 3)
    if "shots" in trials:
        S = shot_samples(n, seed, device)
        Cp = _cpu_subprocess("flight", {k: S[k] for k in ("p", "v", "wind", "max_steps")}, procs)
        rep["shots"] = compare_shots(S, Cp)
    rep["failures"] = check(rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", default="static,flight,shots,moving")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--n-moving", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu-side", default=None)
    ap.add_argument("--inp", default=None)
    a = ap.parse_args()
    if a.cpu_side:                                                    # the match's Python
        if a.cpu_side == "scene":
            res = cpu_scene()
        else:
            z = np.load(a.inp, allow_pickle=True)
            res = run_cpu(a.cpu_side, {k: z[k] for k in z.files}, a.procs)
        json.dump(res, open(a.out, "w"))
        return
    import torch  # noqa: F401  (the kit's import order: torch first)
    rep = run(a.trial, a.n, a.n_moving, a.seed, a.device, a.procs)
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    sys.exit(1 if rep["failures"] else 0)


if __name__ == "__main__":
    main()
