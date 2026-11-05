"""Parity of the twin's ball (seat/ball_gpu.py BallTwin) with the match world's (world.World, hands.Hands, ball.py),
same initial conditions and the same commands, many samples. Joint sensing off on both sides (the strict trials).
Four trials:

  flight   balls launched over the field (pitches from PitchSampler, batted balls from the plate: speeds, angles and
           spins over the game's), no robot in the way (the twin's robots parked, the match's batter parked): the
           ball's path up to its first contact, where and when it first meets the ground, the fence or the net, and
           its path 0.3 s after that (the bounce's statistics);
  bat      the batter at its spot (the role's rest pose, legs and arms on the platform's hold gains), a random swing
           of the waist and the arms (the same rows on both sides), a pitch launched to meet the bat near a point of
           its taper or barrel (aimed on a dry run of the twin; offsets up to beyond the bat's surface): whether the
           bat meets it, the point s, the restitution, the ball's exit velocity, its place 0.3 s later;
  catch    a fielder (the pitcher's slot) at a station, a slow random motion of its arms, a ball thrown at its glove's
           pocket (offsets up to 1.5 CAPTURE_R, from in front of the opening and some from behind): whether it is
           caught, when, the ball's place in the glove 0.5 s later, spills;
  release  the pitcher at the mound with the ball in its throwing hand (Hands.give), a random throwing motion of the
           waist and the right arm, a release scheduled within it with a timing draw (the same draw on both sides):
           the ball's state at the release, its crossing of the plate's plane or its place 0.5 s later, slips, and
           whether the releasing robot's glove or hands meet the ball within CLEAR_S.

    /opt/train/bin/python seat/ball_parity.py --n 256 --out report.json      (RO_MATCH_PYTHON: the match's python3
                                                                              with MuJoCo 3.3.7)
The CPU side runs in a subprocess with the match's Python (--cpu-side), in parallel processes (--procs).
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
for _p in (HERE, SPORT, ROOT, os.path.join(ROOT, "framework")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

with open(os.path.join(HERE, "ball_numbers.json")) as _fh:
    NUM = json.load(_fh)
FD, HD, SL = NUM["field"], NUM["hands"], NUM["slots"]
H, SUB = NUM["world"]["H"], NUM["world"]["SUB"]
CTRL = H * SUB                                                    # s: the control step
BATTER, PITCHER = SL["BATTER"], SL["PITCHER"]
K = {k: int(round(s / CTRL)) for k, s in {"flight": 3.0, "bat": 0.7, "catch": 1.1, "release": 1.1}.items()}
#                                                                 control steps per sample (3.0, 0.7, 1.1, 1.1 s)
HOLD_KP = [1000.0] * 12 + [500.0] * 3 + [400.0] * 14             # robots.HOLD_KP / HOLD_KD (the platform's hold)
HOLD_KD = [20.0] * 12 + [15.0] * 3 + [10.0] * 14
STATION = (8.0, 2.0)                                              # the catch trial's fielder (the pitcher's slot)
TOL = {"flight_pre_mm_p95": 1.0, "flight_kind_agree": 0.99, "flight_first_ms_p95": 10.0, "flight_first_mm_p95": 5.0,
       "bat_agree": 0.95, "bat_exit_ms_p95": 0.5, "catch_agree": 0.95, "catch_ms_p95": 10.0, "release_agree": 0.95,
       "release_speed_ms_p95": 0.05}                     # p95: of the cases where both sides have the event


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


def smooth(k, k0, n):
    s = (k - k0) / max(n, 1)
    return 0.0 if s <= 0 else (1.0 if s >= 1 else 0.5 - 0.5 * math.cos(math.pi * s))


def rows_of(rest, lo, hi, tgt, k0, n, K_):
    out = np.repeat(np.asarray(rest, float)[None], K_, 0)
    for k in range(K_):
        out[k] = rest + smooth(k, k0, n) * (tgt - rest)
    return np.clip(out, lo, hi)


# ================================================================================================ twin side
def twin(n: int, device: str):
    import ball_gpu as BG
    return BG.BallTwin(num_envs=n, device=device, sensing=False), BG


def place_one(tw, robot: int, x, y, yaw, drop_bat: bool, park_all: bool = False):
    """Every world: robot `robot` at (x, y, yaw) (k,) in its rest pose, the others parked (the match's smaller world:
    the others absent; park_all: that one too); the bat dropped (drop_bat) or in the batter's hands."""
    import torch
    import field_gpu as FG
    n, dev = tw.n_envs, tw.dev
    pos = torch.zeros(n, FG.NR, 3, device=dev)
    yawt = torch.zeros(n, FG.NR, device=dev)
    pos[:, robot, 0], pos[:, robot, 1] = torch.as_tensor(x, device=dev).float(), torch.as_tensor(y, device=dev).float()
    yawt[:, robot] = torch.as_tensor(yaw, device=dev).float()
    park = torch.ones(n, FG.NR, dtype=torch.bool, device=dev)
    park[:, robot] = park_all
    tw.place(None, pos=pos, yaw=yawt, parked=park)
    if drop_bat:
        tw.drop_bat(torch.arange(n, device=dev))


def run_twin(trial: str, S: dict, device: str) -> dict:
    import torch
    n = len(S["p0"])
    tw, BG = twin(n, device)
    FG = BG.FG
    dev = tw.dev
    ar = torch.arange(n, device=dev)
    robot = BATTER if trial in ("bat", "flight") else PITCHER
    place_one(tw, robot, S["x"], S["y"], S["yaw"], drop_bat=trial != "bat", park_all=trial == "flight")
    R = torch.as_tensor(S["rows"], dtype=torch.float32, device=dev) if "rows" in S else None
    KP = torch.as_tensor(HOLD_KP, device=dev).repeat(FG.NR)
    KD = torch.as_tensor(HOLD_KD, device=dev).repeat(FG.NR)
    rows9 = tw.row.view(n, FG.NR, FG.NJ).clone()
    if trial == "release":
        tw.give(ar, PITCHER, BG.HAND)
        tw.schedule_release(ar, PITCHER, torch.as_tensor(S["n_rel"], device=dev), torch.as_tensor(S["err"], device=dev))
    kl = torch.as_tensor(S.get("k_launch", np.zeros(n, int)), device=dev)
    p0, v0, w0 = (torch.as_tensor(S[k], dtype=torch.float32, device=dev) for k in ("p0", "v0", "w0"))
    pos, evs, qs = [], [], []
    first = {f: torch.zeros_like(tw.hit[f]) for f in ("s", "cor", "exit", "n")}
    got = torch.zeros(n, dtype=torch.bool, device=dev)
    t0 = time.time()
    for k in range(K[trial]):
        if trial != "release":
            ids = (kl == k).nonzero().flatten()
            if len(ids):
                tw.put_ball(ids, p0[ids], v0[ids], w0[ids])          # World.put_ball: no robot let it go
        if R is not None:
            rows9[:, robot] = R[:, k]
        tw.step(rows9, kp=KP, kd=KD)
        pos.append(tw.qpos[:, tw.ball_q[:3]].double().cpu().numpy())
        qs.append(tw.qpos[:, tw.jq9[robot]].double().cpu().numpy())
        evs.append(tw.ev.cpu().numpy().copy())
        new = torch.as_tensor(evs[-1][:, FG.EV["bat"]], device=dev) & ~got
        if bool(new.any()):                                  # the hit of the first control step with one (its last)
            for f in ("s", "cor", "exit", "n"):
                first[f][new] = tw.hit[f][new].to(first[f].dtype)
            got |= new
    torch.cuda.synchronize() if dev.type == "cuda" else None
    out = {"pos": np.stack(pos, 1), "ev": np.stack(evs, 1), "q": np.stack(qs, 1), "wall_s": time.time() - t0,
           **{f"hit_{f}": x.cpu().numpy() for f, x in first.items()},
           "rel_v": tw.released["v"].cpu().numpy(), "rel_n": tw.released["n"].cpu().numpy(),
           "holder": tw.holder.cpu().numpy(), "EVENTS": list(FG.EVENTS)}
    return out


def bat_dry(S: dict, device: str) -> np.ndarray:
    """The twin's bat (knob, axis) over the bat trial's rows without a ball: (n, K + 1, 6)."""
    import torch
    n = len(S["x"])
    tw, BG = twin(n, device)
    FG = BG.FG
    dev = tw.dev
    place_one(tw, BATTER, S["x"], S["y"], S["yaw"], drop_bat=False)
    R = torch.as_tensor(S["rows"], dtype=torch.float32, device=dev)
    KP = torch.as_tensor(HOLD_KP, device=dev).repeat(FG.NR)
    KD = torch.as_tensor(HOLD_KD, device=dev).repeat(FG.NR)
    rows9 = tw.row.view(n, FG.NR, FG.NJ).clone()
    out = []
    kn, a = tw.bat_axis()
    out.append(torch.cat([kn, a], -1).cpu().numpy())
    for k in range(K["bat"]):
        rows9[:, BATTER] = R[:, k]
        tw.step(rows9, kp=KP, kd=KD)
        kn, a = tw.bat_axis()
        out.append(torch.cat([kn, a], -1).cpu().numpy())
    return np.stack(out, 1)


def pocket_dry(S: dict, device: str) -> np.ndarray:
    """The twin's glove pocket (position, opening normal) over the catch trial's rows without a ball: (n, K + 1, 6)."""
    import torch
    n = len(S["x"])
    tw, BG = twin(n, device)
    FG = BG.FG
    dev = tw.dev
    place_one(tw, PITCHER, S["x"], S["y"], S["yaw"], drop_bat=True)
    R = torch.as_tensor(S["rows"], dtype=torch.float32, device=dev)
    KP = torch.as_tensor(HOLD_KP, device=dev).repeat(FG.NR)
    KD = torch.as_tensor(HOLD_KD, device=dev).repeat(FG.NR)
    rows9 = tw.row.view(n, FG.NR, FG.NJ).clone()
    f = int(tw.fielder_of[PITCHER])
    site = int(tw.pocket[f])

    def rec():
        p = tw.site_xpos[:, site].double()
        z = tw.site_xmat_t[:, site].double().reshape(n, 3, 3)[:, :, 2]
        return torch.cat([p, z], -1).cpu().numpy()
    out = [rec()]
    for k in range(K["catch"]):
        rows9[:, PITCHER] = R[:, k]
        tw.step(rows9, kp=KP, kd=KD)
        out.append(rec())
    return np.stack(out, 1)


def launch_for(pt, vin, steps):
    """Launch states (p0, v0) of balls without spin that are at pt (n, 3) moving about vin after `steps` (n,) control
    steps of free flight (ball_gpu.ball_step): v0 the drag-free estimate, p0 shifted by its flight's miss (a flight
    does not depend on where it starts)."""
    import torch
    import ball_gpu as BG
    g = np.array([0.0, 0.0, NUM["world"]["GRAVITY"]])
    v0 = vin - g * (steps * SUB * H)[:, None]
    f64 = torch.float64
    p, v = torch.zeros(len(pt), 3, dtype=f64), torch.as_tensor(v0, dtype=f64)
    w = torch.zeros_like(p)
    at = np.zeros_like(pt)
    for j in range(1, int(steps.max()) * SUB + 1):
        p, v, w = BG.ball_step(p, v, w)
        hit = steps * SUB == j
        at[hit] = p.numpy()[hit]
    return pt - at, v0


def chain_arrays(role: str):
    from bodies.gpu.chain import Chain
    c = Chain.from_json(os.path.join(HERE, f"g1_{role}_chain.json"))
    return np.asarray(c.rest_q, float), np.asarray(c.lo, float), np.asarray(c.hi, float)


def make(trial: str, n: int, seed: int, device: str) -> dict:
    """The samples of a trial (twin side: the aims need its dry runs)."""
    rng = np.random.default_rng(seed)
    if trial == "flight":
        import ball_gpu as BG
        half = n // 2
        ps = BG.PitchSampler(device=device, seed=seed).sample(half, strike_share=0.5, strike={"spin": (0, 200)},
                                                               ball={"spin": (0, 200)})
        m = n - half
        el, az = np.radians(rng.uniform(-15, 50, m)), np.radians(rng.uniform(-60, 60, m))
        sp = rng.uniform(5.0, 28.0, m)
        p0b = np.stack([rng.uniform(0.2, 0.7, m), rng.uniform(-0.3, 0.3, m), rng.uniform(0.4, 1.1, m)], -1)
        v0b = sp[:, None] * np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
        ax = rng.normal(size=(m, 3))
        w0b = ax / np.linalg.norm(ax, axis=1, keepdims=True) * rng.uniform(0, 250, m)[:, None]
        p0 = np.concatenate([ps["p"].double().cpu().numpy(), p0b])
        v0 = np.concatenate([ps["v"].double().cpu().numpy(), v0b])
        w0 = np.concatenate([ps["w"].double().cpu().numpy(), w0b])
        x, y, yaw = (np.full(n, v) for v in FD.get("BATTER_SPOT", (0.15, 0.47, -math.pi / 2)))
        return {"p0": p0, "v0": v0, "w0": w0, "k_launch": np.zeros(n, int), "x": x, "y": y, "yaw": yaw}
    if trial == "bat":
        rest, lo, hi = chain_arrays("batter")
        K_ = K["bat"]
        k_s, n_sw = rng.integers(10, 20, n), rng.integers(15, 32, n)
        rows = np.zeros((n, K_, 29))
        for i in range(n):
            tgt = rest.copy()
            tgt[12] = rest[12] + rng.uniform(0.6, 1.4)                     # the waist's turn through the zone
            tgt[13:15] = rest[13:15] + rng.uniform(-0.15, 0.15, 2)
            tgt[15:29] = rest[15:29] + rng.uniform(-0.4, 0.4, 14) * (hi[15:29] - lo[15:29]) * 0.3
            rows[i] = rows_of(rest, lo, hi, np.clip(tgt, lo, hi), k_s[i], n_sw[i], K_)
        x, y, yaw = (np.full(n, v) for v in (0.15, 0.47, -math.pi / 2))     # field.BATTER_SPOT
        S = {"rows": rows.astype(np.float32), "x": x, "y": y, "yaw": yaw, "upper": np.tile(rest[12:], (n, 1))}
        D = bat_dry(S, device)                                         # (n, K + 1, 6)
        sp = np.linalg.norm(np.diff(D[:, :, :3] + 0.55 * D[:, :, 3:], axis=1), axis=-1) / CTRL
        k_c = np.zeros(n, int)
        for i in range(n):
            cand = [k for k in range(k_s[i] + 2, min(K_ - 5, k_s[i] + n_sw[i] + 2)) if sp[i, k - 1] > 2.0]
            k_c[i] = rng.choice(cand) if cand else int(k_s[i] + n_sw[i] // 2)
        kn, a = D[np.arange(n), k_c + 1, :3], D[np.arange(n), k_c + 1, 3:]
        s = rng.uniform(0.3, 0.68, n)
        pt = kn + s[:, None] * a
        u = np.cross(a, np.array([0.0, 0.0, 1.0]))
        u /= np.linalg.norm(u, axis=1, keepdims=True).clip(1e-9)
        wv = np.cross(a, u)
        off = rng.uniform(-0.09, 0.09, (n, 2))
        pt = pt + off[:, :1] * u + off[:, 1:] * wv
        vin = np.stack([-rng.uniform(7.0, 12.0, n), rng.uniform(-0.5, 0.5, n), rng.uniform(-2.0, 0.5, n)], -1)
        k_l = np.maximum(1, k_c - rng.integers(10, 26, n))
        p0, v0 = launch_for(pt, vin, k_c + 1 - k_l)
        S.update(p0=p0, v0=v0, w0=np.zeros((n, 3)), k_launch=k_l, k_aim=k_c)
        return S
    if trial == "catch":
        rest, lo, hi = chain_arrays("fielder")
        K_ = K["catch"]
        rows = np.zeros((n, K_, 29))
        for i in range(n):
            tgt = rest.copy()
            tgt[15:22] = rest[15:22] + rng.uniform(-0.25, 0.25, 7) * (hi[15:22] - lo[15:22]) * 0.3
            rows[i] = rows_of(rest, lo, hi, np.clip(tgt, lo, hi), rng.integers(30, 50), rng.integers(30, 60), K_)
        x, y = np.full(n, STATION[0]), np.full(n, STATION[1])
        yaw = np.full(n, math.atan2(-STATION[1], -STATION[0])) + rng.uniform(-0.3, 0.3, n)
        S = {"rows": rows.astype(np.float32), "x": x, "y": y, "yaw": yaw, "upper": np.tile(rest[12:], (n, 1))}
        D = pocket_dry(S, device)
        k_c = rng.integers(15, 30, n)
        pc, nz = D[np.arange(n), k_c + 1, :3], D[np.arange(n), k_c + 1, 3:]
        u = np.cross(nz, np.array([0.0, 0.0, 1.0]))
        u /= np.linalg.norm(u, axis=1, keepdims=True).clip(1e-9)
        wv = np.cross(nz, u)
        r = rng.uniform(0, 1.5 * HD["CAPTURE_R"], n)
        th = rng.uniform(0, 2 * math.pi, n)
        pt = pc + (r * np.cos(th))[:, None] * u + (r * np.sin(th))[:, None] * wv
        front = rng.random(n) < 0.85                                       # into the opening (against its normal)
        d = np.where(front[:, None], -nz, nz) + rng.normal(0, 0.35, (n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        vin = d * rng.uniform(4.0, 20.0, n)[:, None]
        k_l = np.maximum(1, k_c - rng.integers(10, 26, n))
        p0, v0 = launch_for(pt, vin, k_c + 1 - k_l)
        S.update(p0=p0, v0=v0, w0=np.zeros((n, 3)), k_launch=k_l, k_aim=k_c)
        return S
    if trial == "release":
        rest, lo, hi = chain_arrays("fielder")
        K_ = K["release"]
        rows = np.zeros((n, K_, 29))
        k_s, n_sw = rng.integers(10, 25, n), rng.integers(15, 35, n)
        for i in range(n):
            tgt = rest.copy()
            tgt[12] = rest[12] + rng.uniform(-0.8, 0.8)
            tgt[22:29] = rest[22:29] + rng.uniform(-0.5, 0.5, 7) * (hi[22:29] - lo[22:29]) * 0.4
            rows[i] = rows_of(rest, lo, hi, np.clip(tgt, lo, hi), k_s[i], n_sw[i], K_)
        x, y, yaw = (np.full(n, v) for v in FD["MOUND"])
        n_rel = (k_s + rng.uniform(0.3, 1.0, n) * n_sw) * SUB
        return {"rows": rows.astype(np.float32), "x": x, "y": y, "yaw": yaw, "upper": np.tile(rest[12:], (n, 1)),
                "n_rel": np.round(n_rel).astype(int),
                "err": rng.normal(size=n), "p0": np.zeros((n, 3)), "v0": np.zeros((n, 3)), "w0": np.zeros((n, 3))}
    raise ValueError(trial)


# ================================================================================================ CPU side (match)
def _cpu_one(args):
    trial, i, S = args
    import world as W
    n_rob = 1 if trial in ("flight", "bat") else 2
    w = W.World(n_rob, looks=False)
    for j in range(n_rob):
        w.set_control(j, True)
    up = lambda j: list(S["upper"][j]) if "upper" in S else None  # noqa: E731  (the twin's: the role's rest pose)
    w.place(0, 0.15, 0.47, -math.pi / 2, upper=up(i) if trial == "bat" else None, stand=False)   # field.BATTER_SPOT
    robot = BATTER
    if trial != "bat":
        w.park(0)                                                          # the batter away (the bat dropped)
    if trial in ("catch", "release"):
        robot = PITCHER
        w.place(PITCHER, float(S["x"][i]), float(S["y"][i]), float(S["yaw"][i]), upper=up(i), stand=False)
    for j in range(n_rob):
        w.team.arbs[j].sense = None
    w.settle()
    if trial == "release":
        w.hands.give(PITCHER, "hand")
        w.hands.schedule_release(PITCHER, w.step_n + int(S["n_rel"][i]), float(S["err"][i]))
    n0 = w.step_n
    rows = np.asarray(S["rows"][i], float) if "rows" in S else None
    pos, evs, qs = [], [], []
    k_l = int(S["k_launch"][i]) if "k_launch" in S else -1
    for k in range(K[trial]):
        if k == k_l:
            w.put_ball(np.asarray(S["p0"][i], float), np.asarray(S["v0"][i], float), np.asarray(S["w0"][i], float))
        if rows is not None:
            why = w.command(robot, {"type": "joints", "q": rows[k].tolist(), "kp": HOLD_KP, "kd": HOLD_KD}, w.team.k)
            assert why is None, why
        ev = w.step()
        pos.append(w.ball_pos())
        qs.append(w.data.qpos[w.team.arbs[robot].qadr].copy())
        evs.append([{**e, "n": int(e["n"]) - n0} for e in ev])
    return {"pos": np.stack(pos).tolist(), "q": np.stack(qs).tolist(), "ev": evs, "holder": None if w.hands.holder is None else
            list(w.hands.holder)}


def cpu_side(trial: str, path_in: str, path_out: str, procs: int):
    S = dict(np.load(path_in))
    n = len(S["p0"])
    jobs = [(trial, i, S) for i in range(n)]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(_cpu_one, jobs, chunksize=2)
    else:
        res = [_cpu_one(j) for j in jobs]
    with open(path_out, "w") as fh:
        json.dump(res, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def run_cpu(trial: str, S: dict, td: str, procs: int) -> list:
    pin, pout = os.path.join(td, f"{trial}_in.npz"), os.path.join(td, f"{trial}_out.json")
    np.savez(pin, **{k: np.asarray(v) for k, v in S.items()})
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([SPORT, ROOT, os.path.join(ROOT, "framework")]))
    subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", trial, pin, pout, "--procs", str(procs)],
                   check=True, env=env, cwd=SPORT)
    with open(pout) as fh:
        return json.load(fh)


# ================================================================================================ compare
def _first(evs: list, name: str):
    for k, step in enumerate(evs):
        for e in step:
            if _cpu_name(e) == name:
                return k, e
    return None, None


def _cpu_name(e: dict):
    ev = e["ev"]
    if ev == "touch":
        return {100: "ball_ground", 101: "ball_fence", 102: "ball_net"}.get(e["what"], "ball_robot")
    return {"spill": "slip"}.get(ev, ev)


def compare(trial: str, S: dict, G: dict, C: list) -> dict:
    n = len(C)
    E = {k: j for j, k in enumerate(G["EVENTS"])}
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else None  # noqa: E731
    out = {"n": n, "twin_wall_s": round(G["wall_s"], 2)}
    if trial != "flight":                                        # the robot's joints (flight: parked)
        dq = np.array([np.abs(G["q"][i] - np.asarray(C[i]["q"])).max(1) for i in range(n)])     # (n, K)
        out["robot_q_mrad"] = {"k10_median": q(dq[:, 10] * 1000, 50), "median": q(dq.max(1) * 1000, 50),
                               "p95": q(dq.max(1) * 1000, 95)}
    if trial == "flight":
        pre, first_dt, first_dx, post = [], [], [], []
        kinds = 0
        for i in range(n):
            cp = np.asarray(C[i]["pos"])
            gk = [k for k in range(K[trial]) if G["ev"][i, k, [E["ball_ground"], E["ball_fence"], E["ball_net"]]].any()]
            ck = [k for k in range(K[trial]) if any(_cpu_name(e) in ("ball_ground", "ball_fence", "ball_net")
                                                    for e in C[i]["ev"][k])]
            k1 = min(gk + ck) if gk + ck else K[trial]
            if k1 > 0:
                pre.append(np.abs(G["pos"][i, :k1] - cp[:k1]).max())
            if gk and ck:
                kg, kc = gk[0], ck[0]
                ng = int(G["ev"][i, kg][[E["ball_ground"], E["ball_fence"], E["ball_net"]]].argmax())
                nc = ["ball_ground", "ball_fence", "ball_net"].index(next(_cpu_name(e) for e in C[i]["ev"][kc]
                                                                          if _cpu_name(e).startswith("ball_")
                                                                          and _cpu_name(e) != "ball_robot"))
                kinds += int(ng == nc)
                first_dt.append(abs(kg - kc) * 10.0)
                first_dx.append(np.linalg.norm(G["pos"][i, kg] - cp[kc]))
                k2 = min(K[trial] - 1, max(kg, kc) + 30)
                post.append(np.linalg.norm(G["pos"][i, k2] - cp[k2]))
        pre = np.asarray(pre) * 1000
        out.update(pre_contact_mm={"median": q(pre, 50), "p95": q(pre, 95), "max": q(pre, 100)},
                   first_contact_kind_agree=kinds / max(len(first_dt), 1),
                   first_contact_ms={"median": q(first_dt, 50), "p95": q(first_dt, 95)},
                   first_contact_mm={"median": q(np.asarray(first_dx) * 1000, 50), "p95": q(np.asarray(first_dx) * 1000, 95)},
                   after_0p3s_m={"median": q(post, 50), "p95": q(post, 95)})
        out["ok"] = bool(out["pre_contact_mm"]["p95"] <= TOL["flight_pre_mm_p95"] and
                         out["first_contact_kind_agree"] >= TOL["flight_kind_agree"] and
                         out["first_contact_ms"]["p95"] <= TOL["flight_first_ms_p95"] and
                         out["first_contact_mm"]["p95"] <= TOL["flight_first_mm_p95"])
    elif trial == "bat":
        hg = G["ev"][:, :, E["bat"]].any(1)
        hc = np.array([_first(C[i]["ev"], "bat")[0] is not None for i in range(n)])
        both = hg & hc
        de, ds, dc, dl = [], [], [], []
        for i in np.flatnonzero(both):
            k1 = _first(C[i]["ev"], "bat")[0]
            e = [x for x in C[i]["ev"][k1] if x["ev"] == "bat"][-1]      # the last of that control step's (the twin's)
            de.append(np.linalg.norm(G["hit_exit"][i] - np.asarray(e["exit"])))
            ds.append(abs(G["hit_s"][i] - e["s"]))
            dc.append(abs(G["hit_cor"][i] - e["cor"]))
            dl.append(np.linalg.norm(G["pos"][i, -1] - np.asarray(C[i]["pos"][-1])))
        out.update(hits_twin=int(hg.sum()), hits_match=int(hc.sum()), agree=float((hg == hc).mean()),
                   exit_ms={"median": q(de, 50), "p95": q(de, 95)}, s_mm={"median": q(np.asarray(ds) * 1000, 50),
                                                                       "p95": q(np.asarray(ds) * 1000, 95)},
                   cor={"median": q(dc, 50), "p95": q(dc, 95)}, end_m={"median": q(dl, 50), "p95": q(dl, 95)})
        out["ok"] = bool(out["agree"] >= TOL["bat_agree"] and (not de or out["exit_ms"]["p95"] <= TOL["bat_exit_ms_p95"]))
    elif trial == "catch":
        cg = G["ev"][:, :, E["catch"]].any(1)
        cc = np.array([_first(C[i]["ev"], "catch")[0] is not None for i in range(n)])
        dk, dend = [], []
        for i in np.flatnonzero(cg & cc):
            kg = int(np.flatnonzero(G["ev"][i, :, E["catch"]])[0])
            dk.append(abs(kg - _first(C[i]["ev"], "catch")[0]) * 10.0)
            dend.append(np.linalg.norm(G["pos"][i, -1] - np.asarray(C[i]["pos"][-1])))
        sg = G["ev"][:, :, E["slip"]].any(1)
        sc = np.array([_first(C[i]["ev"], "slip")[0] is not None for i in range(n)])
        out.update(caught_twin=int(cg.sum()), caught_match=int(cc.sum()), agree=float((cg == cc).mean()),
                   catch_ms={"median": q(dk, 50), "p95": q(dk, 95)},
                   held_ball_mm={"median": q(np.asarray(dend) * 1000, 50), "p95": q(np.asarray(dend) * 1000, 95)},
                   spills_twin=int(sg.sum()), spills_match=int(sc.sum()))
        out["ok"] = bool(out["agree"] >= TOL["catch_agree"] and (not dk or out["catch_ms"]["p95"] <= TOL["catch_ms_p95"]))
    elif trial == "release":
        rg = G["ev"][:, :, E["release"]].any(1)
        rc = np.array([_first(C[i]["ev"], "release")[0] is not None for i in range(n)])
        dv, dend, clr_g, clr_c = [], [], 0, 0
        for i in np.flatnonzero(rg & rc):
            _, e = _first(C[i]["ev"], "release")
            kg = int(np.flatnonzero(G["ev"][i, :, E["release"]])[0])
            dv.append(abs(float(np.linalg.norm(G["rel_v"][i])) - e["speed"]))
            k2 = min(K[trial] - 1, kg + int(round(0.3 / CTRL)))
            dend.append(np.linalg.norm(G["pos"][i, k2] - np.asarray(C[i]["pos"][k2])))
            kclr = kg + int(math.ceil(HD["CLEAR_S"] / CTRL))
            clr_g += int(any(G["ev"][i, k, E["ball_robot"]] for k in range(kg + 1, min(kclr, K[trial]))))
            kc = _first(C[i]["ev"], "release")[0]
            clr_c += int(any(_cpu_name(x) == "ball_robot" for k in range(kc + 1, min(kc + int(round(0.1 / CTRL)), K[trial]))
                             for x in C[i]["ev"][k]))
        sg = G["ev"][:, :, E["slip"]].any(1)
        sc = np.array([_first(C[i]["ev"], "slip")[0] is not None for i in range(n)])
        out.update(released_twin=int(rg.sum()), released_match=int(rc.sum()), agree=float((rg == rc).mean()),
                   speed_ms={"median": q(dv, 50), "p95": q(dv, 95)}, after_0p3s_m={"median": q(dend, 50),
                                                                                   "p95": q(dend, 95)},
                   slips_twin=int(sg.sum()), slips_match=int(sc.sum()), touch_within_clear_twin=clr_g,
                   touch_within_clear_match=clr_c)
        out["ok"] = bool(out["agree"] >= TOL["release_agree"] and
                         (not dv or out["speed_ms"]["p95"] <= TOL["release_speed_ms_p95"]))
    return out


def run(n: int = 256, seed: int = 0, trials=("flight", "bat", "catch", "release"), procs: int | None = None,
        device: str = "cuda:0", dump: str | None = None) -> dict:
    """The trials (module docstring): {"n", "seed", "tol", "trials": {name: comparison}, "failures"}. dump: a
    directory for each trial's samples and both sides' raw results."""
    import torch  # noqa: F401  (the kit's import order: torch first)
    procs = procs or max(1, (os.cpu_count() or 2) - 2)
    rep = {"n": n, "seed": seed, "tol": TOL, "trials": {}}
    with tempfile.TemporaryDirectory() as td:
        for trial in trials:
            t0 = time.time()
            S = make(trial, n, seed, device)
            G = run_twin(trial, S, device)
            C = run_cpu(trial, S, td, procs)
            r = compare(trial, S, G, C)
            if dump:
                os.makedirs(dump, exist_ok=True)
                np.savez(os.path.join(dump, f"{trial}.npz"), **{f"S_{k}": np.asarray(v) for k, v in S.items()},
                         **{f"G_{k}": np.asarray(v) for k, v in G.items()})
                with open(os.path.join(dump, f"{trial}_cpu.json"), "w") as fh:
                    json.dump(C, fh)
            r["wall_s"] = round(time.time() - t0, 1)
            rep["trials"][trial] = r
            print(trial, json.dumps(r), flush=True)
    rep["failures"] = [t for t, r in rep["trials"].items() if not r.get("ok")]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", default="flight,bat,catch,release")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None, help="a directory: each trial's samples and both sides' raw results")
    ap.add_argument("--cpu-side", nargs=3, metavar=("TRIAL", "IN", "OUT"))
    a = ap.parse_args()
    if a.cpu_side:
        return cpu_side(*a.cpu_side, a.procs or 1)
    rep = run(a.n, a.seed, a.trials.split(","), a.procs, a.device, a.dump)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rep, fh, indent=1)
    return rep


if __name__ == "__main__":
    main()
