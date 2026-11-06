"""The receiver's catch of a throw at a base (catch_throw): a G1 fielder on or by its base (the first baseman at first,
the cover at second, the catcher at home) catches a throw coming at it, in the air or after one hop, and holds it, a
foot kept on the bag, under the joint interface at its gain caps (OpenArbiter gains="capped", feedforward=True).

The ball's flight from its state (truth, or a side's estimate: (position, velocity, spin)) with drag, lift and one hop
(predict: the turf's soft hop, HOP, fitted on world bounces), or a flight given as rows (t, x, y, z). Each REPLAN
control steps the receiver picks its catch point on that flight (Receiver.choose): a point its glove reaches in its
stance in time, its pocket's opening against the ball, the one costing least (near the ready pocket and the body's
middle, an in-between hop avoided); then keeps it, moved to the nearest point of each new flight (a hop seen, the
pelvis moved). The glove's pose comes from the IK table (receiver.npz: the pocket at each voxel of a TABLE_M grid in
the pelvis's frame, its opening at each of FACES, per stance; the waist and the glove arm solved offline, flooded for
one branch of the arm), blended over the point's voxels and corrected by one linear step of the pocket's Jacobian
(Models.correct, 0.03 ms), checked by forward kinematics: no IK at play. The move: a quintic from the targets' state,
there LEAD_S before the ball, sent with its speeds and inverse dynamics (the toolkit's model, the base as measured) at
the caps. Legs: FALCON's held where they stand while it receives (plant: its walker steps away as the arm reaches),
the platform's crouch (fielding.CROUCH_LEGS, CROUCH_S) for a low ball; the runner v2's too once it stands still
(RUNNER_PLANT; on its walker the body swayed into the ball), unless it had to turn to face the throw: then it keeps its
walker, lowered (LOW_H) for a low ball. On the catch the arm comes to rest (HOLD_S), the glove comes in (BACK_S), held legs stand back up and
go back to the walker.

receiver.npz: `python3 receiving.py table [WORKERS] [PART PARTS] [OUT]` (the envelope: forward kinematics of SAMPLES
random waist and glove-arm poses, seeds; each cell solved by the robot library's IK, bodies/control/kinematics.py,
every self-collision pair 2 cm apart), `merge OUT PARTS...`, `smooth RAW F S OUT` per opening and stance, `join RAW
OUT PARTS...`; the hop: `python3 receiving.py hop` (prints HOP).
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time

import mujoco
import numpy as np

import ball as BL
import fielding
import robots as R
import simplify

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "receiver.npz")
DT = simplify.CTRL_S                    # s: the control step (RCB_BB_CTRL_MS)
UPPER = slice(12, 29)
IK_JOINTS = np.array([12, 13, 14, *range(15, 22)])   # the IK's joints: the waist (yaw, roll, pitch), the glove arm
YAW_MAX, ROLL_MAX = 1.2, 0.12                       # rad: the waist's yaw and roll within these (the table: a quick
                                                    # roll of the heavy torso tipped a robot on held legs over; with it
                                                    # free the table's median roll was 0.36)
PITCH_BACK = 0.15                                   # rad: the waist leans back at most this (a high reach leaning it
                                                    # back 0.5 tipped a robot on held legs over backwards)
TILT = {"stand": 0.0, "low": 0.15, "crouch": 0.40}  # rad: each stance's pelvis tilt forward (measured)
COM_FWD, COM_SIDE = (0.015, 0.105), 0.07            # m: a pose balanced: its centre of mass this far ahead of the
                                                    # feet's sites and at most this far aside (the ready stance 0.057,
                                                    # the crouch 0.043-0.062)
TABLE_M = 0.03                                      # m: the table's voxel
TABLE_BOX = ((-0.06, -0.42, -0.39), (0.66, 0.87, 0.84))   # m: its box in the pelvis's frame (ahead, left: the glove's
                                                    # side, up): the pocket's reach (the envelope: -0.32 to 0.88 up)
FACES = (-50.0, -25.0, 0.0, 25.0, 50.0)             # deg: the openings, forwards and this much up in the pelvis's frame
                                                    # (a throw comes at the receiver from ahead: down on its way in the
                                                    # air, up off a hop)
SAMPLES, SAMPLE_CHUNK = 1200000, 20000              # the envelope's random poses (seeded by chunk)
SEED_R, SEED_FACE, SEEDS = 0.05, 40.0, 5            # m, deg: a cell's seeds: envelope poses this near its point and
                                                    # opening, the SEEDS nearest the ready pose (one branch of the arm)
IK_GOOD = (0.01, 25.0, 0.015)                       # m, deg, m: a cell solved: the pocket's miss, its opening's, every
                                                    # moved self-collision pair apart
LOW_H = 0.55                                        # m: the runner v2's pelvis height for the low stance
STANCES = {"stand": list(R.STANCE),                 # the legs each stance's IK keeps the glove arm clear of: the
           "low": [-1.08, 0.08, -0.17, 1.82, -0.89, 0.08, -1.04, 0.11, 0.09, 1.78, -0.89, -0.03],   # walker's, the
           "crouch": list(fielding.CROUCH_LEGS)}    # v2 runner's at LOW_H (measured: its pelvis tilted 0.15 rad), the
#                                                    platform's crouch (fielding.py: its pelvis tilted 0.4 rad)


def _kinematics(xml: str):
    from bodies.control.kinematics import Kinematics
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
        f.write(xml)
    try:
        return Kinematics(f.name)
    finally:
        os.unlink(f.name)


def _angle(a, b) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def face_dir(el_deg: float) -> np.ndarray:
    e = math.radians(el_deg)
    return np.array([math.cos(e), 0.0, math.sin(e)])


FACE_DIRS = np.array([face_dir(e) for e in FACES])


def grid() -> np.ndarray:
    """The table's voxels' centres (nx, ny, nz, 3) in the pelvis's frame."""
    lo, hi = (np.asarray(b, float) for b in TABLE_BOX)
    n = np.round((hi - lo) / TABLE_M).astype(int) + 1
    return np.stack(np.meshgrid(*[lo[k] + TABLE_M * np.arange(n[k]) for k in range(3)], indexing="ij"), axis=-1)


def q_ref() -> np.ndarray:
    """The 29 joints the table is solved about: the walker's legs, the fielder's ready waist and arms."""
    return np.r_[R.STANCE, R.READY[R.PITCHER]].astype(float)


# ---------------------------------------------------------------------------------------------- the table (offline)
_B: dict = {}


def _builder():
    """The IK model (the fielder: glove and throwing hand, self-collision pairs), its moving pairs, the limits."""
    if not _B:
        from poses import aligned
        K = _kinematics(R.ik_xml(R.PITCHER))
        lo, hi = K.lo.copy(), K.hi.copy()
        lo[12], hi[12] = -YAW_MAX, YAW_MAX
        lo[13], hi[13] = -ROLL_MAX, ROLL_MAX
        lo[14] = max(lo[14], -PITCH_BACK)
        _B.update(K=K, lo=lo, hi=hi, pairs=K._moving_pairs(IK_JOINTS), aligned=aligned, sid=K._sid("pocket"),
                  ID=_kinematics(R.robot_only_xml(R.PITCHER)))
    return _B


def _fk(q29) -> tuple[np.ndarray, np.ndarray]:
    """The pocket's position and opening (the site's z) in the pelvis's frame at joints q29 (the base at the origin)."""
    b = _builder()
    K = b["K"]
    K.d.qpos[K.fq:K.fq + 3], K.d.qpos[K.fq + 3:K.fq + 7], K.d.qpos[K.qadr] = 0.0, (1.0, 0.0, 0.0, 0.0), q29
    mujoco.mj_kinematics(K.m, K.d)
    return K.d.site_xpos[b["sid"]].copy(), K.d.site_xmat[b["sid"]].reshape(3, 3)[:, 2].copy()


def _gap(q29) -> float:
    b = _builder()
    K = b["K"]
    K.d.qpos[K.fq:K.fq + 3], K.d.qpos[K.fq + 3:K.fq + 7], K.d.qpos[K.qadr] = 0.0, (1.0, 0.0, 0.0, 0.0), q29
    mujoco.mj_kinematics(K.m, K.d)
    return K._min_dist(b["pairs"], 0.05)


def com_offset(K, q29, tilt: float) -> tuple[float, float]:
    """The centre of mass ahead of and left of the feet's sites' middle (m) at joints q29 on the toolkit's model K, the
    pelvis tilted forward by `tilt`."""
    K.set_state(np.zeros(3), np.array([math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0]), q29)
    d = K.com() - 0.5 * (K.site_pose("left_foot")[0] + K.site_pose("right_foot")[0])
    return float(d[0]), float(d[1])


def balanced(q29, stance: str) -> bool:
    fwd, side = com_offset(_builder()["ID"], q29, TILT[stance])
    return COM_FWD[0] <= fwd <= COM_FWD[1] and abs(side) <= COM_SIDE


def envelope_chunk(c: int) -> np.ndarray:
    """SAMPLE_CHUNK random waist and glove-arm poses (seeded by c) about the ready pose, those every pair keeps
    IK_GOOD's gap with the walker's legs: rows (pocket xyz, opening xyz, the 10 joints)."""
    b = _builder()
    g = np.random.default_rng([7, c])
    q0 = q_ref()
    out = []
    for _ in range(SAMPLE_CHUNK):
        q = q0.copy()
        q[IK_JOINTS] = g.uniform(b["lo"][IK_JOINTS], b["hi"][IK_JOINTS])
        p, n = _fk(q)
        if not (np.all(p >= np.asarray(TABLE_BOX[0]) - SEED_R) and np.all(p <= np.asarray(TABLE_BOX[1]) + SEED_R)):
            continue
        if _gap(q) < IK_GOOD[2]:
            continue
        out.append(np.r_[p, n, q[IK_JOINTS]])
    return np.array(out).reshape(-1, 16)


def solve(target, face, q29, outer: int = 2, iters: int = 30, avoid: bool = True) -> tuple[np.ndarray, float, float,
                                                                                         float]:
    """The IK (pelvis at the origin): q29 with the pocket at `target`, its opening along `face`, from q29 (avoid: every
    pair kept apart as it goes; else only checked after): (q29, the pocket's miss m, the opening's deg, the moved
    pairs' least gap m)."""
    b = _builder()
    K, q = b["K"], np.asarray(q29, float).copy()
    base, quat = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    K.set_state(base, quat, q)
    _, Rc = K.site_pose("pocket")
    for _ in range(outer):
        q, _ = K.solve([{"site": "pocket", "pos": target, "R": b["aligned"](Rc, face), "rot_w": 0.4}], base, quat, q,
                       joints=IK_JOINTS, iters=iters, max_step=0.15, lo=b["lo"], hi=b["hi"],
                       avoid_self_collision=avoid)
        K.set_state(base, quat, q)
        _, Rc = K.site_pose("pocket")
    p, n = _fk(q)
    return q, float(np.linalg.norm(p - target)), _angle(n, face), _gap(q)


_ENV: dict = {}


def _cell(c: int):
    """One cell (voxel * len(FACES) + opening), per stance (STANCES, the IK kept clear of its legs): its 10 joints, the
    pocket's miss and the opening's (the stand's solution the first seed of the other stances); or None (no envelope
    pose near: out of reach)."""
    v, f = divmod(int(c), len(FACES))
    E, G = _ENV["E"], _ENV["G"]
    target, face = G[v], FACE_DIRS[f]
    near = np.flatnonzero((np.abs(E[:, :3] - target) <= SEED_R).all(axis=1))
    near = near[(np.linalg.norm(E[near, :3] - target, axis=1) <= SEED_R) & (E[near, 3:6] @ face >=
                                                                          math.cos(math.radians(SEED_FACE)))]
    if not len(near):
        return None
    q0 = q_ref()
    w = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.3, 0.3, 0.3])      # the waist and the shoulder weigh more
    seeds = [E[j, 6:] for j in near[np.argsort((np.abs(E[near, 6:] - q0[IK_JOINTS]) * w).sum(axis=1),
                                               kind="stable")[:SEEDS]]]
    out = []
    for name, legs in STANCES.items():
        best = None
        for s in ([out[0][0]] if out and out[0][3] else []) + seeds:
            q = q0.copy()
            q[:12], q[IK_JOINTS] = legs, s
            q, e, fe, gap = solve(target, face, q)
            good = e <= IK_GOOD[0] and fe <= IK_GOOD[1] and gap >= IK_GOOD[2] and balanced(q, name)
            key = (not good, float((np.abs(q[IK_JOINTS] - q0[IK_JOINTS]) * w).sum()) if good else e + fe / 1000)
            if best is None or key < best[0]:
                best = (key, q[IK_JOINTS], e, fe, good)
            if good:
                break
        out.append(best[1:])
    return out


def table(workers: int = 4, part: int = 0, parts: int = 1) -> dict:
    """The envelope (SAMPLES poses) and the cells c % parts == part of every voxel near it: {"cells", "q", "err",
    "face_err", "gaps"}."""
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        E = np.vstack(pool.map(envelope_chunk, range(SAMPLES // SAMPLE_CHUNK)))
    print(f"envelope: {len(E)} poses kept of {SAMPLES}, {time.time() - t0:.0f} s", flush=True)
    G = grid().reshape(-1, 3)
    _ENV.update(E=E, G=G)
    lo = np.asarray(TABLE_BOX[0])
    idx = np.unique(np.rint((E[:, :3] - lo) / TABLE_M).astype(int), axis=0)
    shape = np.array(grid().shape[:3])
    near = set()
    for d in np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]):
        u = idx + d
        u = u[np.all((u >= 0) & (u < shape), axis=1)]
        near.update(np.ravel_multi_index(u.T, shape).tolist())
    cells = [v * len(FACES) + f for v in sorted(near) for f in range(len(FACES))]
    cells = [c for c in cells if c % parts == part]
    print(f"cells: {len(cells)} (part {part} of {parts})", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_cell, cells, chunksize=8)
    keep = [(c, r) for c, r in zip(cells, res) if r is not None]
    ns = len(STANCES)
    out = {"cells": np.array([c for c, _ in keep], np.int64),
           "q": np.array([[x[0] for x in r] for _, r in keep], np.float32).reshape(-1, ns, 10),
           "err": np.array([[x[1] for x in r] for _, r in keep], np.float32).reshape(-1, ns),
           "face_err": np.array([[x[2] for x in r] for _, r in keep], np.float32).reshape(-1, ns),
           "good": np.array([[x[3] for x in r] for _, r in keep], bool).reshape(-1, ns)}
    print(f"solved per stance {out['good'].sum(axis=0).tolist()} of {len(cells)} cells ({len(keep)} seeded), "
          f"{time.time() - t0:.0f} s", flush=True)
    return out


def merge(parts: list[dict]) -> dict:
    """receiver.npz's arrays from the parts: table_q (nx, ny, nz, faces, stances, 10; float16), table_ok (solved:
    the pocket within IK_GOOD, every pair apart with that stance's legs), table_err (the pocket's miss, mm)."""
    ns = len(STANCES)
    shape = grid().shape[:3] + (len(FACES), ns)
    n = int(np.prod(shape[:4]))
    Q, ok = np.zeros((n, ns, 10), np.float16), np.zeros((n, ns), bool)
    err = np.full((n, ns), 255, np.uint8)
    for p in parts:
        c, g = p["cells"], p["good"]
        Q[c] = np.where(g[..., None], p["q"], 0.0)
        ok[c] = g
        err[c] = np.where(g, np.minimum(np.round(p["err"] * 1000), 254), 255).astype(np.uint8)
    return {"table_q": Q.reshape(shape + (10,)), "table_ok": ok.reshape(shape), "table_err": err.reshape(shape),
            "box": np.asarray(TABLE_BOX, float), "voxel": np.float64(TABLE_M), "faces": np.asarray(FACES, float),
            "stances": np.array(list(STANCES))}


def smooth(raw: dict, f: int, si: int, start=(0.30, 0.20, 0.10)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One opening f and stance si of the table made continuous (the blend needs a voxel's neighbours on one branch of
    the arm): a flood from the solved voxel nearest `start` (the pelvis's frame), each voxel next to a solved one solved
    again from that one's joints (solve, one round), tried from up to 3 neighbours; voxels the flood does not reach
    from there start floods of their own (their raw solution). raw: merge's arrays. Returns (q (nx, ny, nz, 10), ok,
    the pocket's miss mm)."""
    from collections import deque
    G = grid()
    shape = G.shape[:3]
    okr, Qr = raw["table_ok"][..., f, si], raw["table_q"][..., f, si, :].astype(float)
    name = list(STANCES)[si]
    legs = STANCES[name]
    q0 = q_ref()
    q0[:12] = legs
    Q, ok = np.zeros(shape + (10,)), np.zeros(shape, bool)
    err = np.full(shape, 255, np.uint8)
    seen = np.zeros(shape, np.int8)                   # tries from neighbours
    cand = okr.copy()
    for d in np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]):   # and next to them
        cand |= np.roll(okr, d, axis=(0, 1, 2))
    face = FACE_DIRS[f]
    steps = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    t0 = time.time()
    while True:
        left = np.argwhere(okr & ~ok & (seen == 0))
        if not len(left):
            break
        r = left[np.argmin(np.linalg.norm(G[tuple(left.T)] - np.asarray(start), axis=1))]
        Q[tuple(r)], ok[tuple(r)], err[tuple(r)] = Qr[tuple(r)], True, 0
        seen[tuple(r)] = 3
        todo = deque([tuple(r)])
        while todo:
            v = todo.popleft()
            for d in steps:
                u = tuple(np.asarray(v) + d)
                if not all(0 <= u[a] < shape[a] for a in range(3)) or ok[u] or seen[u] >= 3 or not cand[u]:
                    continue
                seen[u] += 1
                q = q0.copy()
                q[IK_JOINTS] = Q[v]
                q, e, fe, gap = solve(G[u], face, q, outer=1, iters=15, avoid=False)
                if gap < IK_GOOD[2]:                  # a pair too near: again, kept apart
                    q = q0.copy()
                    q[IK_JOINTS] = Q[v]
                    q, e, fe, gap = solve(G[u], face, q, outer=1, iters=15)
                if e <= IK_GOOD[0] and fe <= IK_GOOD[1] and gap >= IK_GOOD[2] and balanced(q, name):
                    Q[u], ok[u], err[u] = q[IK_JOINTS], True, min(254, round(e * 1000))
                    todo.append(u)
    print(f"smooth face {FACES[f]:g} stance {list(STANCES)[si]}: {int(ok.sum())} voxels (raw {int(okr.sum())}), "
          f"{time.time() - t0:.0f} s", flush=True)
    return Q, ok, err


def join(raw: dict, parts: list[dict]) -> dict:
    """receiver.npz from merge's raw arrays and the smoothed parts ({"f", "s", "q", "ok", "err"})."""
    out = dict(raw)
    out["table_q"] = np.zeros_like(raw["table_q"])
    out["table_ok"] = np.zeros_like(raw["table_ok"])
    out["table_err"] = np.full_like(raw["table_err"], 255)
    for p in parts:
        f, si = int(p["f"]), int(p["s"])
        out["table_q"][..., f, si, :] = np.where(p["ok"][..., None], p["q"], 0.0).astype(np.float16)
        out["table_ok"][..., f, si] = p["ok"]
        out["table_err"][..., f, si] = p["err"]
    return out


# ---------------------------------------------------------------------------------------------- at play
# the plan
REPLAN = max(1, int(round(0.02 / DT)))   # control steps between plans (20 ms) (a new command only when the point moves)
LEAD_S = 0.06                    # s: the glove at its point this long before the ball
MOVE_S = (0.12, 0.6)             # s: a glove's move at least, at most (0.2 s and 0.6 s per m of the pocket's way)
SPEED_SHARE = 0.6                # a move's peak joint speed at most this share of the limit (a minimum-jerk move's
                                 # peak is 1.875 x its mean)
T_MAX = 2.5                      # s: the flight predicted this far
Z_MIN = 0.06                     # m: the ball's centre at least this high where the glove meets it
SEE_S, SHORT_S = 0.12, 0.05      # s: a point this long after a hop not yet seen: the glove can still be moved there
                                 # once it is (a long hop); within SHORT_S of it, the hop's error is still small (a
                                 # short hop); between: an in-between hop, avoided
MISS_OK = 0.008                  # m: the table's pocket at most this far from the ball's way (forward kinematics; the
                                 # correction leaves < 5 mm but at the reach's edge, where 1.5 cm missed)
FACE_OK = 40.0                   # deg: and its opening at most this far from against the ball
RETARGET = 0.008                 # m: a plan's point this near the last one's: no new command
ROLL_SPEED = 0.6                 # rad/s: a move's waist roll's peak speed at most (a quick roll of the heavy torso
                                 # tipped a robot on held legs over: 0.33 rad in 0.3 s 5 of 5, in 1 s none)
JUMP_RAD, JUMP_S = 0.4, 0.5      # rad, s: a new pose differing from the kept one's by more than this in a joint is
                                 # taken only this long before the ball or earlier (else the arm is still between them
                                 # when the ball comes)
KEEP_COST = 0.08                 # a new point replaces the kept one only if it costs this much less
FAR_X = 0.55                     # m: a point farther ahead of the pelvis costs FAR_COST per m more (balance)
FAR_COST, SIDE_COST = 2.0, 0.5   # per m: and one off the body's middle (the glove side 0.25 m) costs this much
KNOTS = False                    # glove moves along the pocket's straight way (Receiver._knots): off (batch 5: the
                                 # glove's fingers hit the torso on the way, FALCON's quick throws 97 -> 92 %)
TRIES = 8                        # points checked by forward kinematics per plan at most
BLEND_RAD = 0.35                 # rad: a point's voxels blended when their joints agree within this
POCKET_READY = (0.30, 0.20, 0.10)   # m: the receiver's preferred pocket in the pelvis's frame (ahead, left, up)
# the stances
LOW_S = 0.6                      # s: the runner v2 down to LOW_H (its height command)
PATH_CHECKS = (0.25, 0.5, 0.75)  # the shares of a glove's way checked clear of the legs (_clear)
CROUCH_S = 0.6                   # s: the legs down to the crouch (held at the caps, their static torques fed forward:
                                 # from FALCON's stance 0 falls in 18 at 0.5-1.0 s; the half crouches fell)
STAND_S, STAND_HOLD_S = fielding.STAND_S, fielding.STAND_HOLD_S
PELVIS = {"stand": None, "low": (LOW_H, 0.15), "crouch": (0.354, 0.40)}   # m, rad: a stance's pelvis height and
                                 # forward tilt as planned before it is taken (measured; the stand's: as it is)
STANCE_COST = {"stand": 0.0, "low": 0.15, "crouch": 0.25}   # what taking a stance costs (its time, its balance)
STANCE_SETTLE_S = 0.1            # s: a stance taken this long before the ball at least (the glove moves meanwhile)
GROUND_GAP = -0.003              # m: the glove's lowest corner at least this high (it may touch the turf)
LEG_GAP = 0.03                   # m: the glove arm at least this far from the legs as they stand (Models.leg_gap)
COM_HELD = ((-0.03, 0.045), 0.06)   # m: on held legs, a pose's centre of mass ahead of and aside from where it was as
                                 # the legs were taken (com0: balanced) within these (a pose leaning the waist back
                                 # tipped the robot over backwards)
COM_CROUCH = ((0.0, 0.10), 0.06)   # m: and in the crouch (its centre 0.02-0.10 ahead of the stand's with the glove out:
                                 # 1 fall in 30 held reaches) of CROUCH_C0
CROUCH_C0 = (0.012, 0.0)         # m: FALCON's standing centre of mass as its legs are taken (the crouch's legs are the
                                 # same from any stance; the runner's stand leans 0.25 rad forward: its centre 0.074)
TILT_ABORT = math.radians(10.0)  # rad: planted legs pitching more than this from their stance's (as it came in force)
                                 # in spite of the balance go back to the walker (it steps)
SETTLE_STEPS = int(round(0.05 / DT))     # control steps (50 ms) after a held stance comes in force its tilt is taken
BALANCE, BALANCE_EVERY = (1.0, 0.5, 0.1, 0.2), max(1, round(0.02 / DT))   # the crouch's balance: ankle and hip pitch per rad of the pelvis's
                                 # pitch from the crouch's, per rad/s of its rate, at most (rad); every this many steps
                                 # (held legs tipped forwards slowly with the glove out low: 10 degrees in 0.5 s)
TURN_ON, TURN_OFF, TURN_GAIN, TURN_RATE = 0.2, 0.08, 2.5, 1.0   # rad, rad, 1/s, rad/s: the walker turns the robot to
                                 # face the throw when it comes more than TURN_ON off its heading, until within TURN_OFF
                                 # (the glove's table: openings ahead; the runner drifts 0.05 rad/s standing)
GLOVE_SIDE = 0.15                # m: the throw's way brought this far left of the pelvis (the glove's side: across the
                                 # body to the right the left glove reaches 0.3-0.4 m at most)
SHIFT_ON, SHIFT_OFF, SHIFT_GAIN, SHIFT_RATE = 0.12, 0.05, 3.0, 0.5   # m, m, 1/s, m/s: and stepped aside for it
SHIFT_MAX = 0.3                  # m: at most this far from where it stood (a foot stays on the bag: its half side and
                                 # the referee's margin 0.25 m, the feet 0.12 m off the pelvis)
ALIGN_LATE_S = 0.9               # s: no turn or step this near the ball's arrival (the runner's stop lags 0.45 s: the
                                 # glove tracked a moving body)
STANCE_LATE_S = 1.0              # s: a lower stance taken only this long or more before the ball (lowered late, the
                                 # runner's pelvis still moved as the ball came)
RUNNER_PLANT = True              # the runner v2's legs held too once it stands still, as FALCON's (on its walker the
                                 # body swayed as the arm reached: the ball hit the body, not the glove)
RUNNER_TURN_WALKER = True        # a runner that must turn to face the throw receives on its walker
FOOT_DOWN_Z, PLANT_WAIT_S = 0.04, 0.6   # m, s: the legs are taken only with both feet's sites this low (standing:
                                 # 0.035) and the pelvis about still; not so within this long, it receives on the walker
# after the catch
HOLD_S, SETTLE_HOLD_S, BACK_S = 0.2, 0.3, 0.6   # s: the arm to rest, held still (the ball settling in the pocket),
                                 # the glove back to the ready pose


class Table:
    """receiver.npz: the IK table (table_q: per voxel, opening, stance the 10 joints; table_ok; table_err)."""

    def __init__(self, path: str = PATH):
        with np.load(path) as z:
            self.q = z["table_q"].astype(np.float32)
            self.ok = z["table_ok"]
            self.err = z["table_err"]
            self.lo, self.m = np.asarray(z["box"][0], float), float(z["voxel"])
            self.faces = np.asarray(z["faces"], float)
            self.stances = [str(s) for s in z["stances"]]
        self.shape = np.array(self.ok.shape[:3])
        self.any = self.ok.any(axis=3)                   # (nx, ny, nz, stances): some opening solved

    def index(self, L) -> np.ndarray:
        return (np.asarray(L, float) - self.lo) / self.m

    def reach(self, L, s: int, f=None) -> np.ndarray:
        """Per point (the pelvis's frame): its nearest voxel solved in stance s (for opening f per point, or any)."""
        u = np.rint(self.index(np.atleast_2d(L))).astype(int)
        inside = np.all((u >= 0) & (u < self.shape), axis=1)
        out = np.zeros(len(u), bool)
        v = u[inside]
        out[inside] = self.any[v[:, 0], v[:, 1], v[:, 2], s] if f is None else \
            self.ok[v[:, 0], v[:, 1], v[:, 2], np.asarray(f)[inside], s]
        return out

    def lookup(self, L, f: int, s: int) -> np.ndarray | None:
        """The 10 joints for the pocket at L (the pelvis's frame), opening f, stance s: blended (trilinear) over the
        point's 8 voxels that agree within BLEND_RAD with the nearest solved one; None if none is solved."""
        u = self.index(L)
        i0 = np.clip(np.floor(u).astype(int), 0, self.shape - 2)
        c = i0 + np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
        ok, Q = self.ok[c[:, 0], c[:, 1], c[:, 2], f, s], self.q[c[:, 0], c[:, 1], c[:, 2], f, s]
        if not ok.any():
            return None
        near = int(np.argmin(np.where(ok, np.linalg.norm(c - u, axis=1), np.inf)))
        ok &= np.abs(Q - Q[near]).max(axis=1) <= BLEND_RAD
        t = np.clip(u - i0, 0.0, 1.0)
        w = np.prod(np.where(c - i0 == 1, t, 1.0 - t), axis=1) * ok
        return (w / w.sum()) @ Q if w.sum() > 1e-9 else Q[near]


_TAB = None


def table_data() -> Table:
    global _TAB
    if _TAB is None:
        _TAB = Table()
    return _TAB


HOP = np.array([[-0.000803, 0.014869, 0.745831, 0.048961, 15.087961], [-0.001215, -0.00521, 0.054057, -0.334318,
                -1.875864], [-3e-06, 0.000137, 0.008403, 0.000558, 0.319058], [0.021388, -0.006027, -0.00968, -0.04647,
                -3.774257], [-1.1e-05, -0.000215, 0.007084, 0.00041, -0.020334], [-0.000144, -0.000834, 0.007463,
                0.001017, -0.305447], [0.0, 0.0, 0.0, -1e-06, 0.000113], [-0.000115, -0.000484, 0.035569, 0.002021,
                -0.122091], [0.0, -4e-06, 3.7e-05, 2e-06, 0.001499], [0.0, -3e-06, -6e-06, -1e-05, -0.013123]])
#   the turf's hop (hop_fit on 358 world bounces, vh 2-12 m/s, vz -1 to -8, spin -70 to 70 rad/s about the left axis;
#   scene.BOUNCE, natural turf): hop_features -> the contact's time (0.015-0.023 s: the turf is soft, the ball sinks 1-3
#   cm), its way along it (0.03-0.17 m), vh', vz', the spin after; residuals' rms 0.3 ms, 2.5 mm, 0.046 / 0.064 m/s, 1.2
#   rad/s (throwing.HOP_FIT's hop is instant)
if simplify.PHYS_MS == 2:                       # the 2 ms world's turf (scene.BOUNCE at 2 ms): hop_fit on 357 bounces
    HOP = np.array([                            # (residuals' rms 0.2 ms, 1.8 mm, 0.067 / 0.128 m/s, 1.6 rad/s)
        [-0.000419, 0.01563, 0.716997, 0.042916, 16.545497],
        [-0.000641, -0.003646, -0.024331, -0.314543, -1.41717],
        [-5e-06, 0.000129, 0.009029, 0.000563, 0.310737],
        [0.021428, -0.0045, -0.091212, 0.002143, -2.99478],
        [-4e-06, -9.9e-05, 0.001294, 0.00178, -0.002116],
        [-7.7e-05, -0.000498, -0.000817, 0.005502, -0.15728],
        [-0.0, -0.0, -2e-06, 5e-06, -1.8e-05],
        [-6e-05, -5.8e-05, 0.027285, 0.004588, 0.012376],
        [-0.0, -4e-06, 6.2e-05, -1.4e-05, 0.001876],
        [-1e-06, -5e-06, 7.4e-05, -1.5e-05, -0.015199]])   # (the contact's time column: hop_samples timed a 2 ms
                                                         # physics step as 1 ms before 2026-11-01, half of it)


def predict(p, v, w, t_max: float = T_MAX, h: float = 0.005) -> np.ndarray:
    """The ball's flight from position p, velocity v, spin w: gravity, drag, lift (ball.py's), the spin decaying, a
    landing hopping as the turf does (HOP: the contact's time and way, the speeds and spin after it): rows (t, x, y,
    z, hops) every h (and at the landing and the hop's start) up to t_max or the second landing."""
    (x, y, z), (vx, vy, vz), (wx, wy, wz) = (map(float, u) for u in (p, v, w))
    decay, hh, t, hops = math.exp(-h / BL.SPIN_TAU), 0.5 * h * h, 0.0, 0
    out = [(0.0, x, y, z, 0)]
    while t < t_max:
        ax, ay, az = BL._accel(vx, vy, vz, wx, wy, wz)
        x1, y1, z1 = x + h * vx + hh * ax, y + h * vy + hh * ay, z + h * vz + hh * az
        vx1, vy1, vz1 = vx + h * ax, vy + h * ay, vz + h * az
        t1 = t + h
        if z1 < BL.RADIUS and vz1 < 0.0:
            if hops >= 1:
                break
            f = min(max((z - BL.RADIUS) / max(z - z1, 1e-12), 0.0), 1.0)
            fh = f * h
            qx, qy = x + fh * vx + 0.5 * fh * fh * ax, y + fh * vy + 0.5 * fh * fh * ay
            ux, uy, uz = vx + fh * ax, vy + fh * ay, vz + fh * az
            vh = max(math.hypot(ux, uy), 1e-9)
            ex, ey = ux / vh, uy / vh                    # along; the left axis (-ey, ex)
            tau, ds, out_h, out_z, spin = hop_features(vh, uz, -wx * ey + wy * ex) @ HOP
            if fh > 1e-6:
                out.append((t + fh, qx, qy, BL.RADIUS, 0))
            t1 = t + fh + max(float(tau), 1e-3)
            x1, y1, z1 = qx + ds * ex, qy + ds * ey, BL.RADIUS
            vx1, vy1, vz1 = ex * max(float(out_h), 0.0), ey * max(float(out_h), 0.0), max(float(out_z), 0.0)
            wx, wy = -spin * ey, spin * ex
            hops = 1
        x, y, z, vx, vy, vz, t = x1, y1, z1, vx1, vy1, vz1, t1
        wx, wy, wz = wx * decay, wy * decay, wz * decay
        out.append((t, x, y, z, hops))
    return np.asarray(out)


def _quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _pitch_mat(yaw: float, tilt: float) -> np.ndarray:
    """The pelvis's frame facing yaw, pitched forward by tilt."""
    c, s, ct, st = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[ct, 0.0, st], [0.0, 1.0, 0.0],
                                                                                [-st, 0.0, ct]])


def quintic_rows(q0, v0, q1, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows 1..n (one per control step) of the quintic from (q0, v0, no acceleration) to (q1, at rest) over n steps,
    and their velocities."""
    T = n * DT
    s = (np.arange(1, n + 1) * DT / T)[:, None]
    h00, h10 = 1 - 10 * s ** 3 + 15 * s ** 4 - 6 * s ** 5, s - 6 * s ** 3 + 8 * s ** 4 - 3 * s ** 5
    h01 = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    d00, d10 = (-30 * s ** 2 + 60 * s ** 3 - 30 * s ** 4) / T, (1 - 18 * s ** 2 + 32 * s ** 3 - 15 * s ** 4) / T
    d01 = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T
    q0, v0, q1 = (np.asarray(a, float) for a in (q0, v0, q1))
    return h00 * q0 + h10 * T * v0 + h01 * q1, d00 * q0 + d10 * T * v0 + d01 * q1


def path_rows(knots, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows 1..n (one per control step) through joint knots (k x 17, from rest to rest) along a Catmull-Rom spline
    at equal parameter steps, timed by a minimum-jerk profile, and their velocities."""
    K = np.asarray(knots, float)
    m = len(K) - 1
    tang = np.zeros_like(K)
    tang[1:-1] = (K[2:] - K[:-2]) / 2.0
    sig = fielding.minjerk(np.arange(0, n + 1) / n) * m
    i = np.minimum(np.floor(sig).astype(int), m - 1)
    u = (sig - i)[:, None]
    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
    Q = h00 * K[i] + h10 * tang[i] + h01 * K[i + 1] + h11 * tang[i + 1]
    V = np.gradient(Q, DT, axis=0)
    V[0], V[-1] = 0.0, 0.0
    return Q[1:], V[1:]


class Models:
    """The receiver's models (once per process): the IK model's forward kinematics (the table's check) and the
    toolkit's model's inverse dynamics (the feed-forward)."""

    def __init__(self):
        self.K = _kinematics(R.ik_xml(R.PITCHER))
        self.ID = _kinematics(R.robot_only_xml(R.PITCHER))
        self.sid = self.K._sid("pocket")
        self.Mf = np.zeros((self.ID.m.nv, self.ID.m.nv))
        self.glove = [self.K.m.geom(g).id for g in R.GLOVE_GEOMS]
        m = self.K.m
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "" for g in range(m.ngeom)]
        leg = lambda g: any(t in names[g] for t in ("hip", "knee", "ankle"))                      # noqa: E731
        arm = lambda g: g in self.glove or "left_" in names[g] and any(t in names[g] for t in     # noqa: E731
                                                                         ("elbow", "wrist", "shoulder"))
        self.leg_pairs = [(int(m.pair_geom1[p]), int(m.pair_geom2[p])) for p in range(m.npair)
                          if leg(m.pair_geom1[p]) and arm(m.pair_geom2[p]) or leg(m.pair_geom2[p]) and
                          arm(m.pair_geom1[p])]
        self._fr = np.zeros(6)
        self.corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        self.static: dict = {}

    def pocket(self, bp, bq, q29) -> tuple[np.ndarray, np.ndarray]:
        K = self.K
        K.d.qpos[K.fq:K.fq + 3], K.d.qpos[K.fq + 3:K.fq + 7], K.d.qpos[K.qadr] = bp, bq, q29
        mujoco.mj_kinematics(K.m, K.d)
        return K.d.site_xpos[self.sid].copy(), K.d.site_xmat[self.sid].reshape(3, 3)[:, 2].copy()

    def correct(self, bp, bq, q29, target) -> np.ndarray:
        """q29 with the waist and the glove arm moved by one linear step of the pocket's Jacobian towards `target`
        (damped least squares; the table's blend's last centimetre: one step, a fixed 0.03 ms, no iterative IK)."""
        K = self.K
        K.d.qpos[K.fq:K.fq + 3], K.d.qpos[K.fq + 3:K.fq + 7], K.d.qpos[K.qadr] = bp, bq, q29
        mujoco.mj_kinematics(K.m, K.d)
        mujoco.mj_comPos(K.m, K.d)
        jp, jr = np.zeros((3, K.m.nv)), np.zeros((3, K.m.nv))
        mujoco.mj_jacSite(K.m, K.d, jp, jr, self.sid)
        J = jp[:, K.vadr[IK_JOINTS]]
        e = np.asarray(target, float) - K.d.site_xpos[self.sid]
        q = np.asarray(q29, float).copy()
        lo, hi = K.lo[IK_JOINTS].copy(), K.hi[IK_JOINTS].copy()
        lo[1], hi[1] = -ROLL_MAX, ROLL_MAX
        lo[2] = max(lo[2], -PITCH_BACK)
        q[IK_JOINTS] = np.clip(q[IK_JOINTS] + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e), lo, hi)
        return q

    def balance(self, bp, bq, q29) -> tuple[float, float]:
        """The centre of mass ahead of and left of the feet's sites' middle (m, the pelvis's heading) at joints q29."""
        K = self.ID
        K.set_state(bp, bq, q29)
        c = K.com()
        f = 0.5 * (K.site_pose("left_foot")[0] + K.site_pose("right_foot")[0])
        Rm = _quat_mat(bq)
        h = math.atan2(Rm[1, 0], Rm[0, 0])
        d = c[:2] - f[:2]
        return float(d[0] * math.cos(h) + d[1] * math.sin(h)), float(-d[0] * math.sin(h) + d[1] * math.cos(h))

    def leg_gap(self) -> float:
        """The least distance between the glove arm and the legs (m) at the last pocket()'s pose (the table kept
        them 1.5 cm apart with its stance's legs; the legs as they stand differ: a glove by the hip hit it)."""
        K = self.K
        return min((mujoco.mj_geomDistance(K.m, K.d, a, b, 0.1, self._fr) for a, b in self.leg_pairs), default=1.0)

    def glove_low(self) -> float:
        """The glove's lowest corner (m, world) at the last pocket()'s pose."""
        K = self.K
        return min(float((K.d.geom_xpos[g] + (self.corners * K.m.geom_size[g]) @ K.d.geom_xmat[g].reshape(3, 3).T)
                         [:, 2].min()) for g in self.glove)

    def stance_torques(self, name: str) -> np.ndarray:
        """The 12 static leg torques holding stance `name` (STANCES) with the ready arms (robot_model's)."""
        if name not in self.static:
            from robot_model import static_leg_torques
            self.static[name] = np.asarray(static_leg_torques(R.PITCHER, np.r_[STANCES[name], R.READY[R.PITCHER]]))
        return self.static[name]

    def torques(self, bp, bq, legs, Q, V, A) -> np.ndarray:
        """The waist's and the arms' inverse dynamics (M qdd + bias) along rows Q, V, A (17 columns), the base at bp,
        bq, the legs at `legs`."""
        K, va = self.ID, self.ID.vadr[UPPER]
        tau = np.zeros((len(Q), 17))
        for r in range(len(Q)):
            K.set_state(bp, bq, np.r_[legs, Q[r]], dq=np.r_[np.zeros(12), V[r]])
            mujoco.mj_fullM(K.m, self.Mf, K.d.qM)
            tau[r] = self.Mf[np.ix_(va, va)] @ A[r] + K.d.qfrc_bias[va]
        return tau


_MODELS = None


def models() -> Models:
    global _MODELS
    if _MODELS is None:
        _MODELS = Models()
    return _MODELS


def warm():
    """Load the table and build the models before play (the world's step stays short)."""
    table_data()
    models().stance_torques("crouch")


class Receiver:
    """A receiver's catch of a throw on its way (catch_throw). step(k, ball=..., holding=...) each control step gives
    the joints command to send at control step k (or None): the glove's moves to its catch point (plan), its stance
    taken on the way (low: set_height(LOW_H) on the runner v2; crouch: the legs held in the platform's crouch,
    fielding.CROUCH_LEGS, from the walker's stance (FALCON) or the runner's low one); on the catch the arm to rest
    and the glove in to the ready pose, held legs back to the walker's stance and handed to it. `goal`: the catch
    point planned (pt: x, y, z world, the ball there at control step k_ball, its kind: air, short hop, long hop,
    in-between; the stance); `done` once all is back (or the ball went by)."""

    def __init__(self, team, i: int, entity: str, k: int, legs: str | None = None, set_height=None,
                 stances=None, plant: bool | None = None, face_from=None):
        self.team, self.i, self.entity, self.k0 = team, i, entity, k
        self.face_from = None if face_from is None else np.asarray(face_from, float)[:2]
        self.aligning = False                             # its walker turning it to face the throw, stepping aside
        self.k_aligned = k                                # when it last stopped
        self.start_xy = self._base()[0][:2].copy()
        arb = team.arbs[i]
        self.legs = legs or ("runner" if team.control[i][1] is not None else "falcon")
        self.set_height = set_height
        self.plant = (self.legs == "falcon" or RUNNER_PLANT) if plant is None else plant
        if stances is None:
            stances = ("stand", "crouch") if self.plant or self.legs == "falcon" else \
                ("stand", "low") if set_height is not None else ("stand",)
        T = table_data()
        self.stance_ix = {s: T.stances.index(s) for s in stances}
        self.stance, self.k_stance = "stand", k           # the stance in force (or being taken: in force from k_stance)
        self.held = None                                  # the legs held: {legs: the walker's when taken, tau0: their
                                                          # torques then, tau: the torques in force}
        self.pending = None                               # (control step, stance): a stance's legs due then
        self.com0 = None                                  # the centre of mass over the feet as the legs were taken
        self.tilt_ref = None                              # the pelvis's tilt once a held stance is in force
        self.k_abort = None                               # when held legs last went back to the walker
        self.kp, self.kd = R.HOLD_KP.tolist(), R.HOLD_KD.tolist()
        self.rows = None                                  # the last command's (upper rows Q, their speeds, step of row 0)
        self.goal = None
        self.phase, self.k_phase = "track", k             # track -> hold -> back -> up -> done
        self.k_last = -10 ** 9
        self.caught = False
        self.done = False
        self.right = np.asarray(R.READY[R.PITCHER][10:], float)

    # ------------------------------------------------------------------ the robot as it is
    def _base(self):
        r = self.team.rigs[self.i]
        q = self.team.data.qpos
        return q[r.fqadr:r.fqadr + 3].copy(), q[r.fqadr + 3:r.fqadr + 7].copy()

    def _legs(self) -> np.ndarray:
        arb = self.team.arbs[self.i]
        return self.team.data.qpos[arb.qadr[:12]].copy()

    def _now(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The upper targets in force (the last row sent, due at step k - 1) and their velocity."""
        q = self.team.arbs[self.i].target()[UPPER].astype(float)
        if self.rows is None:
            return q, np.zeros(17)
        Q, V, k0 = self.rows
        j = k - 1 - k0
        return q, (V[j] if 0 <= j < len(V) else np.zeros(17))

    def _delay(self, s: str) -> float:
        """s from now until stance s is in force (taken from the stance in force)."""
        if s == self.stance:
            return 0.0
        if s == "low":
            return LOW_S
        return CROUCH_S + (LOW_S if self.legs == "runner" and self.held is None and self.stance == "stand" else 0.0)

    # ------------------------------------------------------------------ each control step
    def step(self, k: int, ball=None, track=None, holding: bool = False) -> dict | None:
        """The command to send at control step k, or None. ball: the ball's (position, velocity, spin) now as the
        side knows it (predict; None before it flies), or track: its flight as rows (t s from now, x, y, z[,
        hops]); holding: this robot's glove holds the ball."""
        if self.done:
            return None
        tr = None
        if self.phase == "track" and (ball is not None or track is not None):
            tr = np.asarray(track, float) if track is not None else predict(*ball)
            if tr.shape[1] < 5:
                tr = np.c_[tr, np.zeros(len(tr))]
        if self.legs == "runner":                         # the runner's legs held only once it faces the throw
            walk = self._align(k, tr)
            return self._with_walk(self._step(k, tr, holding), walk)
        return self._with_walk(self._step(k, tr, holding), self._align(k, tr))

    def _step(self, k: int, tr, holding: bool) -> dict | None:
        """step's command but the walker's (_align). The balance's step (BALANCE_EVERY) at 10 ms is its own (the glove's
        plans, the catch, the stances in the steps between); at 20 ms every step's (one plan a step): the step's own
        upper command then carries the balance's legs (_with_balance)."""
        if self.plant and self.held is None and self.phase == "track" and not self.aligning:
            if self._feet_down():
                return self._plant_legs(k)
            if (k - self.k_aligned) * DT >= PLANT_WAIT_S:   # still stepping: it receives on the walker
                self.plant = False
        if self.held is not None and k >= self.k_stance + SETTLE_STEPS and self.phase != "up":
            if self.tilt_ref is None:
                self.tilt_ref = self._pitch()
            elif abs(self._pitch() - self.tilt_ref) > TILT_ABORT and self.stance == "stand":
                return self._abort(k)                     # planted and tipping still: back to FALCON (it steps;
                                                          # from the crouch it fell: the crouch only balances)
            elif k % BALANCE_EVERY == 0 and self.pending is None:
                if BALANCE_EVERY > 1:
                    return self._balance(k)
                return self._with_balance(k, self._step_on(k, tr, holding))
        return self._step_on(k, tr, holding)

    def _with_balance(self, k: int, cmd: dict | None) -> dict:
        """cmd (the step's command, 20 ms) with the balance's legs: the balance alone if none, cmd as it is if it moves
        the legs itself (a stance, the walker)."""
        if cmd is None:
            return self._balance(k)
        if cmd.get("type") != "joints" or "walk" in cmd or len(cmd["q"][0]) != 17:
            return cmd
        return self._with_legs(k, cmd, self._balance_legs())

    def _step_on(self, k: int, tr, holding: bool) -> dict | None:
        """_step after the plant and the balance: the legs taken, the catch, the phases, the glove's plan."""
        if self.pending is not None and k >= self.pending[0]:
            s, self.pending = self.pending[1], None
            return self._hold_legs(k, s)
        if holding and self.phase == "track":
            self.caught, self.pending = True, None
            self._phase("hold", k)
            return self._rest(k)
        since = (k - self.k_phase) * DT
        if self.phase == "hold" and since >= HOLD_S + SETTLE_HOLD_S:
            if self.stance == "crouch":                   # crouched: the glove comes in as it stands up (brought in
                self._phase("up", k)                      # first, it tipped the crouch over backwards)
                return self._stand_up(k)
            self._phase("back", k)
            return self._back(k)
        if self.phase == "back" and since >= BACK_S:
            if self.stance == "crouch":
                self._phase("up", k)
                return self._stand_up(k)
            return self._finish(k)
        if self.phase == "up" and since >= STAND_S + STAND_HOLD_S:
            return self._finish(k)
        if self.phase != "track":
            return None
        if self.goal is not None and k > self.goal["k_ball"] + round(0.3 / DT):
            return self.gone(k)                           # it went by
        if tr is None or k - self.k_last < REPLAN or self.plant and self.held is None and self.legs == "falcon":
            return None                                   # FALCON's arm waits for its legs held (it would step; the
                                                          # runner's moves as it turns, its legs held once still)
        self.k_last = k
        return self.plan(k, tr)

    def gone(self, k: int) -> dict | None:
        """The ball gone by uncaught (its catch's time past, or the caller's judgement: no catch point was chosen):
        the glove back (up first from a crouch), then done. The command, or None (not tracking)."""
        if self.phase != "track" or self.done:
            return None
        self.pending = None
        if self.stance == "crouch":
            self._phase("up", k)
            return self._stand_up(k)
        self._phase("back", k)
        return self._back(k)

    @staticmethod
    def _with_walk(cmd, walk):
        """cmd with the walker's command (a command of the legs' rows, or one with its own walk, keeps its own)."""
        if walk is None:
            return cmd
        if cmd is None:
            return walk
        if "walk" in cmd or "q" in cmd and len(cmd["q"][0]) > 17:
            return cmd
        return {**cmd, "walk": walk["walk"]}

    def _align(self, k: int, tr) -> dict | None:
        """On the walker (standing, its legs not held), the robot set to the throw: turned to face its way in (or
        face_from before it flies) and, on the runner, stepped aside to bring it to the glove's side (GLOVE_SIDE left
        of the pelvis; at most SHIFT_MAX from where it stood: a foot on the bag; FALCON only turns, then its legs are
        held), not within ALIGN_LATE_S of the ball. The walk command when it changes, or None."""
        if self.phase != "track" or self.held is not None or self.stance != "stand":
            if self.aligning:                             # caught, gone by, legs held: the walker stands
                self.aligning, self.k_aligned = False, k
                return {"type": "joints", "entity": self.entity, "walk": [0.0, 0.0, 0.0]}
            return None
        bp, _ = self._base()
        if self.k_abort is not None and (k - self.k_abort) * DT < 1.0 or bp[2] < 0.65:
            return None                                   # getting up from an abort
        aim, off, t_near = None, None, None
        if tr is not None:
            j = int(np.argmin(np.linalg.norm(tr[:, 1:3] - bp[:2], axis=1)))
            t_near = float(tr[j, 0])
            v = _velocities(tr[:, 0], tr[:, 1:4])[j]
            if math.hypot(v[0], v[1]) > 1.0:
                aim = math.atan2(-v[1], -v[0])
                d = tr[j, 1:3] - bp[:2]
                off = -math.sin(aim) * d[0] + math.cos(aim) * d[1]     # the way's offset left of the robot
        elif self.face_from is not None:
            aim = math.atan2(self.face_from[1] - bp[1], self.face_from[0] - bp[0])
        if aim is None:
            return None
        h = self.team.heading(self.i)
        err = (aim - h + math.pi) % (2 * math.pi) - math.pi
        side = 0.0 if off is None or self.plant else off - GLOVE_SIDE   # FALCON turns only (then its legs are held)
        moved = bp[:2] - self.start_xy
        room = SHIFT_MAX - float(np.linalg.norm(moved))
        right = np.array([math.sin(h), -math.cos(h)])            # stepping right brings the way to the left
        if side < 0.0 and room <= 0.0 and float(moved @ right) > 0.0 or side > 0.0 and room <= 0.0 and \
                float(moved @ right) < 0.0:
            side = 0.0                                    # as far aside as the bag allows
        late = t_near is not None and t_near < ALIGN_LATE_S
        if self.aligning and (abs(err) < TURN_OFF and abs(side) < SHIFT_OFF or late):
            self.aligning, self.k_aligned = False, k
            return {"type": "joints", "entity": self.entity, "walk": [0.0, 0.0, 0.0]}
        if not self.aligning and (abs(err) > TURN_ON or abs(side) > SHIFT_ON) and not late:
            self.aligning = True
            if self.legs == "runner" and self.plant and RUNNER_TURN_WALKER:
                self._walker()
        if self.aligning and k % REPLAN == 0:              # the walker's command every 20 ms
            vy = float(np.clip(SHIFT_GAIN * side, -SHIFT_RATE, SHIFT_RATE)) if abs(side) >= SHIFT_OFF else 0.0
            wz = float(np.clip(TURN_GAIN * err, -TURN_RATE, TURN_RATE)) if abs(err) >= TURN_OFF else 0.0
            return {"type": "joints", "entity": self.entity, "walk": [0.0, vy, wz]}
        return None

    def _walker(self):
        """The runner turned: it receives on its walker (held once it has turned, its arm then lagged the ball)."""
        self.plant = False
        if self.set_height is not None and self.stance == "stand":
            self.stance_ix = {s: table_data().stances.index(s) for s in ("stand", "low")}

    def _feet_down(self) -> bool:
        """Are both feet on the ground and the pelvis about still (the walker between steps)?"""
        arb, d, r = self.team.arbs[self.i], self.team.data, self.team.rigs[self.i]
        z = max(float(d.site_xpos[s][2]) for s in arb.foot_site.values())
        return z <= FOOT_DOWN_Z and float(np.linalg.norm(d.qvel[r.fvadr:r.fvadr + 3])) <= 0.1

    def _tilt(self) -> float:
        """The pelvis's tilt from upright (rad)."""
        Rm = _quat_mat(self._base()[1])
        return math.acos(max(-1.0, min(1.0, float(Rm[2, 2]))))

    def _pitch(self) -> float:
        """The pelvis pitched forwards (rad: its x axis below the horizon)."""
        Rm = _quat_mat(self._base()[1])
        return -math.asin(max(-1.0, min(1.0, float(Rm[2, 0]))))

    def _balance(self, k: int) -> dict:
        """Held legs (planted, crouched: no walker) kept from tipping: the ankles' and the hips' pitch targets moved
        against the pelvis's pitch from the stance's (as it came in force) and its rate (BALANCE), the arm's rows
        from now sent with them."""
        Q, V, k0 = self.rows if self.rows is not None else (self._now(k)[0][None], np.zeros((1, 17)), k)
        j = min(max(k - k0, 0), len(Q) - 1)
        cmd = self._send(k, Q[j:], V[j:], hold_rows=0)
        self.rows = (Q[j:], V[j:], k)
        return self._with_legs(k, cmd, self._balance_legs())

    def _balance_legs(self):
        """The balance's legs row (L[None], its torques[None]): the ankles' and hips' pitch targets moved against the
        pelvis's pitch from the stance's (tilt_ref) and its rate (BALANCE)."""
        r = self.team.rigs[self.i]
        e = self._pitch() - self.tilt_ref
        rate = float(self.team.data.qvel[r.fvadr + 4])          # the pelvis's pitch rate (its body frame's y)
        L = np.asarray(STANCES["crouch"] if self.stance == "crouch" else self.held["legs"], float).copy()
        ka, kh, kd, cap = BALANCE
        da = float(np.clip(ka * e + kd * rate, -cap, cap))
        dh = float(np.clip(kh * e + 0.5 * kd * rate, -cap, cap))
        L[[4, 10]] += da
        L[[0, 6]] += dh
        return L[None], self.held["tau"][None]

    def _abort(self, k: int) -> dict:
        """Held legs tipping: back to the walker now (it steps to catch the robot), the glove brought in; the catch
        goes on standing (plant off)."""
        self.held, self.plant, self.pending, self.tilt_ref = None, False, None, None
        self.stance, self.k_stance, self.k_abort = "stand", k, k
        if self.phase == "track":
            self.goal = None
        cmd = self._back(k) if self.phase == "track" else self._rest(k)
        return {**cmd, "walk": [0.0, 0.0, 0.0]}

    def _phase(self, name: str, k: int):
        self.phase, self.k_phase = name, k

    def _finish(self, k: int) -> dict | None:
        """All back: held legs handed to the walker (a walk command), the runner's height back to its nominal."""
        self.done = True
        if self.set_height is not None and self.stance in ("low", "crouch"):
            self.set_height(None)
        if self.held is not None:
            self.held = None
            return {"type": "joints", "entity": self.entity, "walk": [0.0, 0.0, 0.0]}
        return None

    def plan(self, k: int, tr: np.ndarray) -> dict | None:
        """The catch point on flight tr (rows from now) and the glove's move there (a command), or None (no change)."""
        got = self.choose(k, tr)
        if got is None:
            return None
        g = self.goal
        if g is not None and abs(got["k_ball"] - g["k_ball"]) <= 2:
            p_old, _ = models().pocket(*self._base(), np.r_[self._legs(), g["q17"]])   # the pose sent, the pelvis
            if math.dist(got["pt"], p_old) <= RETARGET:                                 # as it is now
                return None
        self.goal = got
        cmd = self._move(k, got)
        if got["s"] != self.stance:
            legs = self._take_stance(got["s"], k)
            if legs is not None:
                cmd = self._with_legs(k, cmd, legs)
        return cmd

    def _pelvis(self, s: str):
        """The pelvis's (position, rotation, quaternion) in stance s as planned: as measured in the stance in force,
        else the stance's height and tilt (PELVIS) under the measured pelvis, facing as it faces."""
        bp, bq = self._base()
        Rm = _quat_mat(bq)
        if s == self.stance and self.k_stance <= self.k_last or PELVIS.get(s) is None:
            return bp, Rm, bq
        h, tilt = PELVIS[s]
        Rs = _pitch_mat(math.atan2(Rm[1, 0], Rm[0, 0]), tilt)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rs.reshape(-1))
        return np.array([bp[0], bp[1], h]), Rs, q

    def _pose(self, s: str, si: int, L, f: int, bp, bq, P, j: int, nj):
        """The table's pose for the pocket at L (pelvis frame) with opening f in stance s, checked by forward
        kinematics at the base bp, bq: (q17, the pocket, its miss from the ball's way about point j, the opening's
        angle from against the ball), or None (unsolved, off the way, the opening off, the glove in the turf)."""
        T, M = table_data(), models()
        q10 = T.lookup(L, f, si)
        if q10 is None:
            return None
        legs = self._legs_for(s)
        world = bp + _quat_mat(bq) @ np.asarray(L, float)
        q17 = M.correct(bp, bq, np.r_[legs, q10, self.right], world)[UPPER]
        p_fk, n_fk = M.pocket(bp, bq, np.r_[legs, q17])
        miss, face = _path_miss(p_fk, P, j), _angle(n_fk, nj)
        if miss > MISS_OK or face > FACE_OK or M.glove_low() < GROUND_GAP or M.leg_gap() < LEG_GAP or \
                not self._balanced(bp, bq, legs, q17) or not self._clear(bp, bq, legs, q17):
            return None
        return q17, p_fk, miss, face

    def _clear(self, bp, bq, legs, q17) -> bool:
        """Does the glove arm's way in joint space from its targets now to q17 keep LEG_GAP from the legs, or (an arm
        that starts closer) come no closer than it starts less 5 mm (checked at PATH_CHECKS of the way; a crouch's low
        point between the knees: the wrist caught on the hip on its way and stayed there, 0.35 m short of a 0.19 m hop;
        LEG_GAP alone refused the arm hanging by the thigh: receiving batch 8 held 5-11 points fewer than batch 9)?"""
        M = models()
        q0 = self.team.arbs[self.i].target()[UPPER].astype(float)
        M.pocket(bp, bq, np.r_[legs, q0])
        gap = min(LEG_GAP, M.leg_gap() - 0.005)
        for f in PATH_CHECKS:
            M.pocket(bp, bq, np.r_[legs, q0 + f * (q17 - q0)])
            if M.leg_gap() < gap:
                return False
        return True

    def _balanced(self, bp, bq, legs, q17) -> bool:
        """On held legs (planted or crouched): is the centre of mass over the feet with the arm there, within COM_HELD
        (COM_CROUCH) of where it was as the legs were taken? On the walker: yes (it steps)."""
        if self.held is None and self.stance != "crouch" and (self.goal is None or self.goal["s"] != "crouch"):
            return True
        fwd, side = models().balance(bp, bq, np.r_[legs, q17])
        crouch = np.allclose(legs, STANCES["crouch"], atol=0.2)
        c0 = CROUCH_C0 if crouch else self.com0 if self.com0 is not None else (0.5 * sum(COM_FWD), 0.0)
        (lo, hi), aside = COM_CROUCH if crouch else COM_HELD
        return lo <= fwd - c0[0] <= hi and abs(side - c0[1]) <= aside

    def choose(self, k: int, tr: np.ndarray) -> dict | None:
        """The catch point: of the flight's points (in the air, or after its hop: long, short; in-between costing
        more), in a stance's reach (the table, nearest voxel), its opening within reach, in time for the glove's move
        and the stance's, the one costing least (cost) whose pose checks (_pose); the kept one (moved to the nearest
        point of the new flight) unless a new one costs KEEP_COST less."""
        T = table_data()
        t, P, hops = tr[:, 0], tr[:, 1:4], tr[:, 4]
        V = _velocities(t, P)
        n = -V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
        hop_t = t[np.argmax(hops > 0)] if (hops > 0).any() else 0.0
        since = np.where(hops > 0, t - hop_t, -1.0)
        kind = np.where(hops == 0, 0, np.where(since <= SHORT_S, 1, np.where(since >= SEE_S, 2, 3)))
        ok = (P[:, 2] >= Z_MIN) & (hops <= 1) & (t >= MOVE_S[0] + LEAD_S)
        q_now, _ = self._now(k)
        best = []
        for s, si in self.stance_ix.items():
            if s != self.stance and (self.stance != "stand" or self.goal is not None and self.goal["s"] != "stand"):
                continue                                  # a lower stance taken once, never back up while tracking
            if s != self.stance and self.goal is not None and (self.goal["k_ball"] - k) * DT < STANCE_LATE_S:
                continue
            delay = self._delay(s)
            bp, Rs, bq = self._pelvis(s)
            L = (P - bp) @ Rs
            nL = n @ Rs
            el = np.degrees(np.arcsin(np.clip(nL[:, 2], -1.0, 1.0)))
            az = np.degrees(np.arctan2(nL[:, 1], nL[:, 0]))
            f = np.argmin(np.abs(T.faces[None] - el[:, None]), axis=1)
            fe = np.abs(T.faces[f] - el) + np.abs(az)
            c = ok & (fe <= FACE_OK) & (t >= delay + STANCE_SETTLE_S * (delay > 0) + LEAD_S)
            c[c] = T.reach(L[c], si, f[c])
            if not c.any():
                continue
            pr = np.asarray(POCKET_READY)
            cost = np.linalg.norm(L - pr, axis=1) + FAR_COST * np.maximum(0.0, L[:, 0] - FAR_X) + \
                SIDE_COST * np.abs(L[:, 1] - pr[1]) + STANCE_COST[s] + 0.002 * fe + \
                np.where(kind == 3, 0.3, 0.0) + np.where(kind == 1, 0.05, 0.0)
            for j in np.flatnonzero(c):
                best.append((float(cost[j]), j, s, si, int(f[j]), bp, bq, L[j], delay))
        kept = self._keep(k, tr)
        best.sort(key=lambda b: b[0])
        tried = []
        for cost, j, s, si, f, bp, bq, Lj, delay in best:
            if len(tried) >= TRIES or kept is not None and kept["cost"] <= cost + KEEP_COST:
                break
            if any(np.linalg.norm(P[j] - x) < 0.03 for x in tried):
                continue
            tried.append(P[j])
            got = self._pose(s, si, Lj, f, bp, bq, P, j, n[j])
            if got is None:
                continue
            q17, p_fk, miss, face = got
            _, n_move = self._steps(q_now, q17, p_fk)
            k_ball = k + int(round(t[j] / DT))
            if k + max(round((delay + STANCE_SETTLE_S * (delay > 0)) / DT), n_move) > k_ball - round(LEAD_S / DT):
                continue                                  # the arm moves as the legs go down
            if self._jump(k, q17):
                continue
            return {"pt": p_fk, "k_ball": k_ball, "q17": q17, "s": s, "cost": cost, "miss": miss, "face": face,
                    "kind": ("air", "short hop", "long hop", "in-between")[int(kind[j])]}
        return kept

    def _keep(self, k: int, tr: np.ndarray) -> dict | None:
        """The kept point moved to the nearest point of the new flight (a hop seen, the pelvis moved): the kept pose
        corrected towards it (Models.correct, twice: one branch of the arm, no jump), if its pocket then lies on the
        new way (MISS_OK) with its opening against the ball; else None."""
        g = self.goal
        if g is None:
            return None
        t, P = tr[:, 0], tr[:, 1:4]
        j = int(np.argmin(np.linalg.norm(P - g["pt"], axis=1)))
        k_ball = k + int(round(t[j] / DT))
        if np.linalg.norm(P[j] - g["pt"]) > 0.2 or tr[j, 4] > 1 or k + 2 > k_ball:
            return None
        M = models()
        bp, Rs, bq = self._pelvis(g["s"])
        q = np.r_[self._legs_for(g["s"]), g["q17"]]
        for _ in range(2):
            q = M.correct(bp, bq, q, P[j])
        p_fk, n_fk = M.pocket(bp, bq, q)
        V = _velocities(t, P)[j]
        miss, face = _path_miss(p_fk, P, j), _angle(n_fk, -V / max(np.linalg.norm(V), 1e-9))
        if miss > MISS_OK or face > FACE_OK or M.glove_low() < GROUND_GAP or M.leg_gap() < LEG_GAP or \
                not self._balanced(bp, bq, q[:12], q[UPPER]):
            return None
        return {**g, "pt": p_fk, "k_ball": k_ball, "q17": q[UPPER], "miss": miss, "face": face}

    def _jump(self, k: int, q17) -> bool:
        """Is q17 too far from the kept pose this late (JUMP_RAD, JUMP_S)?"""
        g = self.goal
        return g is not None and float(np.max(np.abs(q17 - g["q17"]))) > JUMP_RAD and \
            (g["k_ball"] - k) * DT < JUMP_S

    def _legs_for(self, s: str) -> np.ndarray:
        """The legs stance s plans with: as they are in the stance in force, else the stance's (STANCES)."""
        return self._legs() if s == self.stance and self.k_stance <= self.k_last else np.asarray(STANCES[s], float)

    def _steps(self, q_now, q17, p_fk) -> tuple[int, int]:
        """Control steps of the glove's move from q_now to q17: the fastest (the joints at SPEED_SHARE of their speed
        limits, the waist's roll at ROLL_SPEED; at least 3) and the preferred (its pocket's way's time, MOVE_S)."""
        arb = self.team.arbs[self.i]
        p0, _ = models().pocket(*self._base(), np.r_[self._legs(), q_now])
        cap = SPEED_SHARE * arb.speed[UPPER]
        cap[1] = min(cap[1], ROLL_SPEED)
        fast = max(math.ceil(0.03 / DT - 1e-9), math.ceil(1.875 * float(np.max(np.abs(q17 - q_now) / cap)) / DT))
        pref = math.ceil(min(MOVE_S[1], max(MOVE_S[0], 0.1 + 0.6 * float(np.linalg.norm(p_fk - p0)))) / DT)
        return fast, max(fast, pref)

    def _move(self, k: int, g: dict) -> dict:
        """The glove's move to g's pose: the quintic from the targets' state, there LEAD_S before the ball (sooner for
        a far-off ball: then still; never faster than its fastest), as a joints command."""
        q_now, v_now = self._now(k)
        fast, pref = self._steps(q_now, g["q17"], g["pt"])
        n = min(g["k_ball"] - round(LEAD_S / DT) - k, max(pref, round(MOVE_S[1] / DT)))
        if g["s"] != self.stance:                         # a stance to take: the arm there as the legs are
            n = max(n, round(self._delay(g["s"]) / DT))
        Q, Vq = self._path(k, g["q17"], max(n, fast))
        return self._send(k, Q, Vq)

    def _send(self, k: int, Q, Vq, hold_rows: int = 1) -> dict:
        """The upper rows Q (their speeds Vq; the last held) as a joints command: within the joints' ranges and speeds,
        their inverse dynamics fed forward (the base as measured), at the caps."""
        arb = self.team.arbs[self.i]
        Q = np.clip(np.vstack([Q, np.repeat(Q[-1:], hold_rows, axis=0)]), arb.lo[UPPER], arb.hi[UPPER])
        Vq = np.clip(np.vstack([Vq, np.zeros((hold_rows, 17))]), -arb.speed[UPPER], arb.speed[UPPER])
        A = np.gradient(Vq, DT, axis=0) if len(Vq) > 1 else np.zeros_like(Vq)
        if hold_rows:
            A[-hold_rows:] = 0.0
        bp, bq = self._base()
        tau = np.clip(models().torques(bp, bq, self._legs(), Q, Vq, A), -arb.tau_max[UPPER], arb.tau_max[UPPER])
        self.rows = (Q, Vq, k)
        return {"type": "joints", "entity": self.entity, "q": np.round(Q, 5).tolist(), "qd": np.round(Vq, 4).tolist(),
                "tau": np.round(tau, 4).tolist(), "kp": self.kp[12:], "kd": self.kd[12:]}

    def _take_stance(self, s: str, k: int):
        """Stance s from now (in force after _delay): low, the runner's height command; crouch, the legs (now, or
        once the runner is low): the legs' rows (_legs_rows) to send with the arm's now, or None."""
        prev, self.stance, self.k_stance = self.stance, s, k + round(self._delay(s) / DT)
        self.tilt_ref = None
        if s == "low" or (s == "crouch" and self.legs == "runner" and prev == "stand" and self.held is None):
            if self.set_height is not None:
                self.set_height(LOW_H)
            if s == "crouch":
                self.pending = (k + round(LOW_S / DT), "crouch")
            return None
        return self._legs_rows(STANCES[s], CROUCH_S, s)

    def _legs_rows(self, target, seconds: float, name: str | None) -> tuple[np.ndarray, np.ndarray]:
        """The legs from where they are to `target` over `seconds` (minimum jerk), the static torques of stance
        `name` ramped in (None: back to the legs held first, their torques then), the walker's legs and torques kept
        to come back to (held)."""
        now = self._legs()
        if self.held is None:
            self.held = {"legs": now.copy(), "tau0": np.zeros(12), "tau": np.zeros(12)}
        n = max(2, round(seconds / DT))
        s = fielding.minjerk(np.arange(1, n + 1) / n)[:, None]
        L = now + (np.asarray(target, float) - now) * s
        tau = self.held["tau0"] if name is None else models().stance_torques(name)
        out = self.held["tau"] + (tau - self.held["tau"]) * s
        self.held["tau"] = tau
        return L, out

    def _plant_legs(self, k: int) -> dict:
        """FALCON's legs taken where they stand, held at the caps with the stance's static torques (the walker steps
        away as the arm reaches out: 1-1.4 m; held, 2-4 cm), the arm's move in force kept."""
        now = self._legs()
        tau = models().stance_torques("stand")
        self.held = {"legs": now.copy(), "tau0": tau, "tau": tau}
        q_now, _ = self._now(k)
        self.com0 = models().balance(*self._base(), np.r_[now, q_now])
        Q, V, k0 = self.rows if self.rows is not None else (q_now[None], np.zeros((1, 17)), k)
        j = min(max(k - k0, 0), len(Q) - 1)                # the arm's move in force goes on
        return self._with_legs(k, self._send(k, Q[j:], V[j:], hold_rows=0), (now[None], tau[None]))

    def _with_legs(self, k: int, cmd: dict, legs) -> dict:
        """cmd (the upper rows) with the legs' rows as one joints command of all 29 (the shorter part's last row
        held)."""
        L, Lt = legs
        Q, D, U = (np.asarray(cmd[f], float) for f in ("q", "qd", "tau"))
        n = max(len(Q), len(L))
        pad = lambda A: np.vstack([A, np.repeat(A[-1:], n - len(A), axis=0)])   # noqa: E731
        Ld = np.gradient(np.vstack([self._legs()[None], L]), DT, axis=0)[1:]
        Ld[-1] = 0.0
        return {**cmd, "q": np.round(np.c_[pad(L), pad(Q)], 5).tolist(),
                "qd": np.round(np.c_[pad(Ld) * (np.arange(n) < len(L))[:, None], pad(D)], 4).tolist(),
                "tau": np.round(np.c_[pad(Lt), pad(U)], 4).tolist(), "kp": self.kp, "kd": self.kd}

    def _hold_legs(self, k: int, s: str) -> dict:
        """A stance's legs due now (the runner low: its crouch), with the arm's rows from now."""
        legs = self._legs_rows(STANCES[s], CROUCH_S, s)
        Q, V, k0 = self.rows if self.rows is not None else (self._now(k)[0][None], np.zeros((1, 17)), k)
        j = min(max(k - k0, 0), len(Q) - 1)
        return self._with_legs(k, self._send(k, Q[j:], V[j:], hold_rows=1), legs)

    def _knots(self, k: int, q_goal, ways: int = 2) -> list | None:
        """Joint knots from the targets in force (at rest) to q_goal with the pocket on the straight way between them
        (the table's poses at `ways` points of it in the stance in force, corrected; a move in joint space swept the
        glove through the body and knocked the ball out), or None if a point is not in the table."""
        T, M = table_data(), models()
        st = self.stance if self.stance in T.stances else "stand"
        si = T.stances.index(st)
        bp, bq = self._base()
        Rm, legs = _quat_mat(bq), self._legs()
        q_now, _ = self._now(k)
        p0, n0 = M.pocket(bp, bq, np.r_[legs, q_now])
        p1, n1 = M.pocket(bp, bq, np.r_[legs, q_goal])
        knots = [q_now]
        for j in range(1, ways + 1):
            a = j / (ways + 1)
            p, nn = p0 + a * (p1 - p0), n0 + a * (n1 - n0)
            nL = (nn / max(np.linalg.norm(nn), 1e-9)) @ Rm
            f = int(np.argmin(np.abs(T.faces - math.degrees(math.asin(max(-1.0, min(1.0, nL[2])))))))
            q10 = T.lookup((p - bp) @ Rm, f, si)
            if q10 is None:
                return None
            q = M.correct(bp, bq, np.r_[legs, q10, self.right], p)[UPPER]
            M.pocket(bp, bq, np.r_[legs, q])
            if float(np.max(np.abs(q - knots[-1]))) > 1.2 or M.leg_gap() < LEG_GAP:
                return None
            knots.append(q)
        knots.append(np.asarray(q_goal, float))
        return knots

    def _path(self, k: int, q_goal, n: int):
        """Rows to q_goal over n steps from the targets in force: along the pocket's straight way when the arm is
        about at rest (_knots), else (moving, or no table way) the quintic in joint space."""
        q_now, v_now = self._now(k)
        knots = self._knots(k, q_goal) if KNOTS and float(np.max(np.abs(v_now))) < 0.3 else None
        return path_rows(knots, n) if knots is not None else quintic_rows(q_now, v_now, q_goal, n)

    def _rest(self, k: int) -> dict:
        """The catch: the arm brought to rest from where it is going over HOLD_S (a sudden stop would shake the ball
        out), then held still."""
        q_now, v_now = self._now(k)
        Q, Vq = quintic_rows(q_now, v_now, q_now + v_now * HOLD_S / 2, round(HOLD_S / DT))
        return self._send(k, Q, Vq)

    def _back(self, k: int) -> dict:
        """The glove back in to the ready pose over BACK_S."""
        Q, Vq = self._path(k, np.asarray(R.READY[R.PITCHER], float), round(BACK_S / DT))
        return self._send(k, Q, Vq)

    def _stand_up(self, k: int) -> dict:
        """Held legs back to the walker's stance they were taken from over STAND_S (then held STAND_HOLD_S), the glove
        in to the ready pose meanwhile."""
        L, Lt = self._legs_rows(self.held["legs"], STAND_S, None)
        n = round(STAND_HOLD_S / DT)
        L, Lt = np.vstack([L, np.repeat(L[-1:], n, axis=0)]), np.vstack([Lt, np.repeat(Lt[-1:], n, axis=0)])
        Q, Vq = self._path(k, np.asarray(R.READY[R.PITCHER], float), round(STAND_S / DT))
        return self._with_legs(k, self._send(k, Q, Vq), (L, Lt))


def _velocities(t, P) -> np.ndarray:
    """A flight's velocities at its rows (forward differences, the last row's backward)."""
    d = np.diff(P, axis=0) / np.maximum(np.diff(t), 1e-6)[:, None]
    return np.vstack([d, d[-1:]]) if len(d) else np.zeros_like(P)


def _path_miss(p, P, j: int) -> float:
    """The distance from point p to the flight's way (rows P) about its point j (the segments j - 3 .. j + 3)."""
    a, b = P[max(j - 3, 0):j + 3], P[max(j - 3, 0) + 1:j + 4]
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    d = b - a
    s = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + s[:, None] * d - p, axis=1)))


def catch_throw(team, i: int, entity: str, k: int, legs: str | None = None, set_height=None, stances=None,
                plant: bool | None = None, face_from=None) -> Receiver:
    """Robot i of `team` (g1team.Players; under open control at its gain caps, standing on or by its base) receives a
    throw from control step k: a Receiver, whose step(k, ball=(p, v, w) | track=rows, holding=bool) called every
    control step until it is done gives the joints command to send (or None). legs: "runner" or "falcon" (default
    from its control); set_height(h): the runner v2's pelvis height command (h None: its nominal), given to allow the
    low stance; stances: the stances allowed (default: stand and crouch; the runner on its walker stand and low); plant:
    the legs held where they stand while it receives (default: on, RUNNER_PLANT; a runner that turns keeps its walker);
    face_from: the thrower's (x, y), faced (its walker turning it) until the ball flies, then the ball's way."""
    return Receiver(team, i, entity, k, legs, set_height, stances, plant, face_from)


# ---------------------------------------------------------------------------------------------- the hop (offline)
HOP_N = 400                       # world bounces fitted (hop_fit)


def hop_samples(n: int = HOP_N, seed: int = 5) -> np.ndarray:
    """World bounces (World(2), its robots far off): the ball put 0.25 m up moving down at (vh, vz) with spin about
    its left axis wl and about up wu, each physics step recorded through its contact with the turf: rows (vh, vz, wl,
    wu, the contact's time tau (from its centre at RADIUS going down to it at RADIUS going up), its way along ds and
    across dy meanwhile, then vh', vy' (across), vz', wl', wu')."""
    from world import World
    w = World(2, looks=False)
    w.place(R.BATTER, -20.0, 15.0, 0.0)
    w.place(R.PITCHER, -20.0, -15.0, 0.0)
    w.settle()
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        vh, vz = g.uniform(2.0, 12.0), -g.uniform(1.0, 8.0)
        wl, wu = g.uniform(-70.0, 70.0), g.uniform(-20.0, 20.0)
        z0 = BL.RADIUS + 0.25
        dt = (vz + math.sqrt(vz * vz + 2 * 9.81 * 0.25)) / 9.81           # to the turf (no drag: about)
        p0 = np.array([-vh * dt, 0.0, z0])
        w.put_ball(p0, (vh, 0.0, -math.sqrt(vz * vz - 2 * 9.81 * 0.25) if vz * vz > 2 * 9.81 * 0.25 else -0.1),
                   (0.0, wl, wu))
        S = []
        for _ in range(int(dt / DT) + 12):
            w.step(lambda k: S.append((w.step_n * simplify.PHYS_S, *w.ball_pos(), *w.ball_vel(), *w.ball_spin())))
        S = np.array(S)
        z = S[:, 3]
        a = int(np.argmax(z < BL.RADIUS))
        if a == 0:
            continue
        b = a + int(np.argmax((z[a:] >= BL.RADIUS) & (S[a:, 6] > 0)))
        if b == a:
            continue
        f0 = (z[a - 1] - BL.RADIUS) / (z[a - 1] - z[a])
        f1 = (BL.RADIUS - z[b - 1]) / (z[b] - z[b - 1])
        i0, i1 = S[a - 1] + f0 * (S[a] - S[a - 1]), S[b - 1] + f1 * (S[b] - S[b - 1])
        u = i0[4:7]
        h = max(math.hypot(u[0], u[1]), 1e-9)
        ex, ey = np.array([u[0] / h, u[1] / h, 0.0]), np.array([-u[1] / h, u[0] / h, 0.0])
        d = i1[1:4] - i0[1:4]
        out.append((h, u[2], i0[7:10] @ ey, i0[9], i1[0] - i0[0], d @ ex, d @ ey, i1[4:7] @ ex, i1[4:7] @ ey,
                    i1[6], i1[7:10] @ ey, i1[9]))
    return np.array(out)


def hop_features(vh, vz, wl) -> np.ndarray:
    """The hop model's features of a landing (horizontal and vertical speed, spin about the left axis)."""
    vh, vz, wl = (np.asarray(a, float) for a in (vh, vz, wl))
    return np.stack([vh, vz, wl, np.ones_like(vh), vh * vh, vz * vz, wl * wl, vh * vz, vh * wl, vz * wl], axis=-1)


def hop_fit(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The hop's model (HOP): hop_features -> (tau, ds, vh', vz', wl'), least squares, and its residuals' rms."""
    X = hop_features(S[:, 0], S[:, 1], S[:, 2])
    Y = S[:, [4, 5, 7, 9, 10]]
    C, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return C, np.sqrt(((X @ C - Y) ** 2).mean(axis=0))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "table":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        part, parts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
        out = table(workers, part, parts)
        dest = sys.argv[5] if len(sys.argv) > 5 else (PATH if parts == 1 else f"receiver_part{part}.npz")
        np.savez_compressed(dest, **(merge([out]) if parts == 1 else out))
        print("written", dest)
    elif cmd == "hop":
        S = hop_samples()
        C, rms = hop_fit(S)
        print("HOP = np.array(", np.round(C, 6).tolist(), ")")
        print("rms (tau s, ds m, vh', vz' m/s, wl' rad/s):", np.round(rms, 4).tolist(), "n", len(S))
    elif cmd == "smooth":                          # smooth RAW.npz F S OUT.npz (one opening and stance)
        raw = dict(np.load(sys.argv[2]))
        f, si = int(sys.argv[3]), int(sys.argv[4])
        Q, ok, err = smooth(raw, f, si)
        np.savez_compressed(sys.argv[5], f=f, s=si, q=Q.astype(np.float32), ok=ok, err=err)
    elif cmd == "join":                            # join RAW.npz OUT.npz PARTS...
        raw = dict(np.load(sys.argv[2]))
        np.savez_compressed(sys.argv[3], **join(raw, [dict(np.load(p)) for p in sys.argv[4:]]))
        print("written", sys.argv[3])
    elif cmd == "merge":
        got = [dict(np.load(p)) for p in sys.argv[3:]]
        np.savez_compressed(sys.argv[2], **merge(got))
        print("written", sys.argv[2])
