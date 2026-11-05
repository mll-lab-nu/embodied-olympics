"""The scripted catcher's catch (the platform's, private like scripted.py): the catcher feasibility study's planner
(_local/bbfeas/catcher: catch.py, reach.py, freezone.py, envelope.py, sweep.py) in its best world-side setting (the
crouch_low stance at field.CATCHER, the waist's yaw and roll and the left arm: 94-96 % of the strikes held at 8-10.5
m/s).

At the pitch (the ball's true state once its release scatter has turned it) the catcher predicts its flight
(ball.track) and picks its catch point (Planner.plan): a point of the flight in the air (the ball's centre at least
Z_FLOOR up) whose voxel of the IK table is solved, at least FREE_M from the bat's axis in the platform's swing nearest
the pitch's crossing (its sweep up to SWEEP_T after its contact: no catcher's interference), reached in time; of these
the nearest its ready pocket, those far forward of the pelvis costing more (the crouch tips over). Its waist (yaw,
roll) and left arm come from the IK table (catcher.npz, computed offline: the IK of bodies/control/kinematics.py on
robots.ik_xml, every self-collision pair 2 cm apart, the pocket at each voxel's centre of a TABLE_M grid in the
pelvis's frame with its opening at each of FACE_EL, seeded by the envelope's library as the study's planner was):
blended over the point's voxels, checked on the IK model (the pocket within IK_TAKE, every pair 5 mm apart); the
glove's move and its wait there keep the body PATH_M from that swing's bat timed to the pitch's crossing. No IK at
play: a catch's planning takes about 10 ms of the world's step (the IK took 0.6-1.6 s, a stall of the real-time
world). The move: a minimum-jerk move from the ready pose as one plan of every group (Planner.command: the legs at
the stance's targets at the arbiter's caps, no torque; the waist and arms with their inverse dynamics fed forward on
the toolkit's model, robots.robot_only_xml, the base as measured). After the catch the arm stays still HOLD_S, then
goes back to the ready pose (bring_in); before the catcher stands up (the platform's stand) its legs go to the
platform's crouch (to_crouch). Deterministic: no clock, no randomness at play.

catcher.npz (the platform's swings' bat sweep, the glove envelope, the IK table) is written by `python3 calibrate.py
catcher [WORKERS] [sweep|envelope|table]` (calibrate(); the table on an HPC cluster: calibrate.py catcher-table, an array's
parts, and catcher-merge) and loaded once; rerun the sweep after swings.json changes, the envelope and the table after
the catcher's stance changes (robots.STANDS["catcher"], robots.CATCHER_READY).
"""
from __future__ import annotations

import math
import os
import tempfile
import time

import mujoco
import numpy as np

import ball as BL
import field as F
import fielding
import robots as R
import simplify
from bodies.control.kinematics import Kinematics
from g1team import rounded, yaw_of
from poses import aligned
from world import BAT_R, DT, SUB

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = simplify.table(os.path.join(HERE, "catcher.npz"))  # RCB_BB_PHYS_MS: simplify.py
UPPER = slice(12, 29)

Z_FLOOR = 0.07                  # m: the ball's centre at least this high where the glove meets it (in the air)
LEAD_S = 0.06                   # s: the glove there this long before the ball
MOVE_S = (0.2, 0.45)            # s: the glove's move at least, at most (0.25 s and 1 s per m of the way)
FAR_X, FAR_COST = 0.45, 2.0     # m: a catch point farther forward of the pelvis costs FAR_COST per m more (the crouch
                                # tips over); one 0.1 m farther still is not tried
REACH_NEAR = 0.05               # m: a point this near a pocket of the envelope is tried
MIN_LEFT = 0.0                  # m: a catch point at least this far left of the pelvis: the glove (left) hand across
                                # the body to the right tipped the crouch over (wide pitches crossing 0.45-0.6 m to the
                                # first-base side: 6 falls in 48; such a pitch goes by, a passed ball)
FREE_M, SWEEP_T = 0.12, 0.02    # m, s: the catch point this far from the bat's axis in the pitch's swing up to SWEEP_T
                                # after its contact (the glove reaches 0.12 m around its pocket)
TOUCH_M, PATH_M = 0.01, 0.03    # m: the body's sampled hull points this near the bat's surface touch it (the hulls'
                                # vertices subsampled); along the move they keep PATH_M from it (a 0.02 m margin)
IK_JOINTS = np.array([12, 13, *range(15, 22)])   # the IK's joints: the waist's yaw and roll, the left arm (the
                                                 # waist's pitch: the stance's)
YAW_MAX, ROLL_MAX = 1.2, 0.52   # rad: the waist's yaw and roll within these (the IK; the envelope sampled there)
IK_GOOD = (0.015, 45.0)         # m, deg: an IK solution good (the pocket's miss, its opening's)
IK_DONE = (0.001, 1.0, 0.0005, 0.5)   # m, deg: an IK round's solution this near converged; one improving less on both
                                # (m, deg) stuck: no more rounds
IK_TAKE = (0.02, 50.0)          # m, deg: the one taken at most this far off
SEEDS, SEED_NEAR = 4, 0.06      # the IK's seeds: the ready pose and SEEDS library entries within SEED_NEAR of the point
TRIES, TRIED_NEAR = 12, 0.03    # catch points tried at most; one this near a failed one is not
TABLE_M = 0.02                  # m: the IK table's voxel (table(): the IK at each voxel's centre, offline)
TABLE_BOX = ((-0.02, -0.02, -0.24), (0.58, 0.80, 0.48))   # m: its box in the pelvis's frame (its heading: ahead,
                                # left, up), where catch points are tried (ahead up to FAR_X + 0.1, the glove's side,
                                # from Z_FLOOR up)
FACE_EL = (25.0, 35.0, 45.0)    # deg: its openings, towards the pitcher and up this much (the pitches' way in at the
                                # catch: 22-47 deg up, 0-6 deg aside)
BLEND_RAD = 0.3                 # rad: a point's 8 voxels blended (trilinear) when each has its solution and none of
                                # their joints differs more; else the nearest voxel's
HOLD_S, BACK_S = 0.15, 0.6      # s: after the catch the arm still (the ball settling), then back to the ready pose
TO_CROUCH_S = 0.6               # s: the legs from the stance's to the platform's crouch's before the stand
YAW_RATE = 3.0                  # rad/s: the waist's yaw turns at most this fast in the crouch (a minimum-jerk move's
                                # peak: 1.875 x its turn / its time; the catch, bring_in, to_crouch): a low pitch's
                                # catch turning it 0.35 -> -1.0 in 0.45 s (5-6 rad/s) unloaded the glove-side foot, spun
                                # the crouch on the other (the pelvis 1.5-1.8 rad/s) and tipped it over backwards (4
                                # falls in 5 matches); a catch that cannot turn in time is not tried
# calibration (calibrate)
SWEEP_AFTER = 0.1               # s: the swings' bat stored up to this after the contact
SWEEP_GRID = 5                  # the swings blended on a SWEEP_GRID x SWEEP_GRID grid of the swings' targets
FACE_DEG = 60.0                 # deg: an envelope's pocket opens within this of forwards, 25 deg up
FACE_REF = np.array([math.cos(math.radians(25.0)), 0.0, math.sin(math.radians(25.0))])
SELF_M, COM_MARGIN = 0.01, 0.03     # m: an envelope's self-collision pairs apart; its centre of mass inside the soles
ENV_CHUNKS, ENV_CHUNK, ENV_ROWS = 40, 20000, 30000  # samples (seeded by chunk), of the kept at most ENV_ROWS stored


def _kinematics(xml: str) -> Kinematics:
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
        f.write(xml)
    try:
        return Kinematics(f.name)
    finally:
        os.unlink(f.name)


def _angle(a, b) -> float:
    """deg between unit vectors a and b."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def turn_s(dyaw: float) -> float:
    """The shortest minimum-jerk move (s) turning the waist's yaw by dyaw (rad) within YAW_RATE."""
    return 1.875 * abs(float(dyaw)) / YAW_RATE


def minjerk_rows(q0, q1, seconds: float) -> np.ndarray:
    """Rows (one per control step, the first after q0) of a minimum-jerk move from q0 to q1 over `seconds`."""
    n = max(2, int(round(seconds / DT)))
    return np.asarray(q0, float) + (np.asarray(q1, float) - q0) * fielding.minjerk(np.arange(1, n + 1) / n)[:, None]


# ---------------------------------------------------------------------------------------------- the data
class Data:
    """catcher.npz: the swings' bat (per swing: t from its contact, the knob and the tip each physics step; targets:
    the swings' (height, y)), the envelope (pockets in the pelvis's frame, their 17 upper joints) and the IK table
    (table(): per voxel and opening the 17 upper joints, and whether they put the pocket there)."""

    def __init__(self, path: str = PATH):
        with np.load(path) as z:
            self.targets = z["targets"].astype(float)
            sid = z["swing"]
            self.swings = [tuple(z[k][sid == s].astype(float) for k in ("t", "knob", "tip"))
                           for s in range(len(self.targets))]
            self.pockets, self.q17 = z["pockets"].astype(float), z["q17"].astype(float)
            self.table_q = z["table_q"].astype(float) if "table_q" in z else None   # (nx, ny, nz, faces, 17)
            self.table_ok = z["table_ok"] if "table_ok" in z else None              # (nx, ny, nz, faces)


_DATA = None


def data() -> Data:
    """catcher.npz, loaded once."""
    global _DATA
    if _DATA is None:
        _DATA = Data()
    return _DATA


def swing_for(y: float, z: float) -> int:
    """The swing the platform's batter swings at a pitch crossing the zone's plane at (y, z): the nearest target."""
    T = data().targets
    h, yy = np.clip(z, T[:, 0].min(), T[:, 0].max()), np.clip(y, T[:, 1].min(), T[:, 1].max())
    return int(np.argmin((T[:, 0] - h) ** 2 + (T[:, 1] - yy) ** 2))


def _to_segments(P, a, b) -> tuple[np.ndarray, np.ndarray]:
    """Distances (segments, points) from points P to the segments a -> b, and how far along each (m)."""
    ab = b - a
    L = np.linalg.norm(ab, axis=1)
    s = np.clip(np.einsum("smk,sk->sm", P[None] - a[:, None], ab) / (L * L)[:, None], 0.0, 1.0)
    return np.linalg.norm(P[None] - (a[:, None] + s[..., None] * ab[:, None]), axis=2), s * L[:, None]


def _gap(P, a, b) -> float:
    """The smallest gap (m) between points P and the bat's surface (by section: world.BAT_R) on the axes a -> b."""
    d, s = _to_segments(np.asarray(P, float), a, b)
    r = np.select([s <= end + 1e-9 for end, _ in BAT_R], [r for _, r in BAT_R], BAT_R[-1][1])
    return float((d - r).min())


def _clear(P, a, b, margin: float) -> bool:
    """Is every point of P more than `margin` from the bat's surface on the axes a -> b? (Only the points within the
    axes' box grown by the margin and the bat's largest radius are measured: the others are farther.)"""
    grow = margin + max(r for _, r in BAT_R)
    lo, hi = np.minimum(a, b).min(axis=0) - grow, np.maximum(a, b).max(axis=0) + grow
    P = P[np.all((P >= lo) & (P <= hi), axis=1)]
    return not len(P) or _gap(P, a, b) > margin


def _instants(t, t_rel: float, span: float = DT) -> np.ndarray:
    """The stored instants of a swing (times t from its contact) within span / 2 of t_rel (before the first: of the
    first), at least the nearest."""
    tc = max(t_rel, t[0])
    j = np.flatnonzero(np.abs(t - tc) <= span / 2 + 1e-9)
    return j if len(j) else np.array([int(np.argmin(np.abs(t - tc)))])


def crossing(tr, x: float):
    """Where a track (ball.track's rows) crosses the plane at x: (s from its start, y, z), linearly interpolated, or
    None (it lands or ends first)."""
    k = np.flatnonzero(tr[:, 1] <= x)
    if not len(k) or k[0] == 0:
        return None
    a, b = tr[k[0] - 1], tr[k[0]]
    f = (a[1] - x) / (a[1] - b[1])
    return tuple(float(u) for u in (a[[0, 2, 3]] + f * (b[[0, 2, 3]] - a[[0, 2, 3]])))


def bat_gap(sid: int, t_rel: float, P, span: float = DT) -> float:
    """The smallest gap (m) between points P and swing sid's bat over `span` s around t_rel s from its contact (every
    stored instant within span / 2, at least the nearest; before its first instant: that one: the bat moves 0.3 m in
    a control step near the contact), its surface by section (world.BAT_R): <= 0 touching."""
    t, a, b = data().swings[sid]
    j = _instants(t, t_rel, span)
    return _gap(P, a[j], b[j])


def clear_of_sweep(sid: int, P) -> np.ndarray:
    """Per point of P: at least FREE_M from swing sid's bat axis at every instant up to SWEEP_T after its contact."""
    t, a, b = data().swings[sid]
    k = t <= SWEEP_T
    return _to_segments(np.atleast_2d(np.asarray(P, float)), a[k], b[k])[0].min(axis=0) >= FREE_M


class Hull:
    """Geoms as points: a mesh's vertices (every `every`-th), a box's corners, in each geom's frame; points(d): in the
    world (the study's body points: position.body_points, catch.body_points)."""

    def __init__(self, m, geoms, every: int):
        gid, local = [], []
        for g in geoms:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]][::every]
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                V = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * m.geom_size[g]
            else:
                continue
            gid += [g] * len(V)
            local.append(np.asarray(V, float))
        self.gid, self.local = np.array(gid, int), np.vstack(local)

    def points(self, d) -> np.ndarray:
        return d.geom_xpos[self.gid] + np.einsum("nij,nj->ni", d.geom_xmat[self.gid].reshape(-1, 3, 3), self.local)


def world_hull(W, i: int = R.CATCHER, every: int = 10) -> Hull:
    """Robot i's collision hulls and its glove's boxes in world W."""
    m = W.model
    return Hull(m, list(W.body_geoms[i]) + [m.geom(R.prefix(i) + g).id for g in R.GLOVE_GEOMS], every)


# ---------------------------------------------------------------------------------------------- the planner
class Planner:
    """The catch's planning on the fielder's IK model (robots.ik_xml) and its inverse dynamics on the toolkit's model
    (robots.robot_only_xml), their free base set to the catcher's as measured."""

    def __init__(self):
        self.K = K = _kinematics(R.ik_xml(R.PITCHER))
        self.ID = _kinematics(R.robot_only_xml(R.PITCHER))
        self.lo, self.hi = K.lo.copy(), K.hi.copy()
        self.lo[12], self.hi[12] = -YAW_MAX, YAW_MAX
        self.lo[13], self.hi[13] = max(self.lo[13], -ROLL_MAX), min(self.hi[13], ROLL_MAX)
        self.pairs = K._moving_pairs(IK_JOINTS)
        m = K.m
        self.hull = Hull(m, [g for g in range(m.ngeom) if m.geom_contype[g] or
                             (m.geom(g).name or "").startswith("glove_")], 20)
        self.why = ""

    def pocket(self, bp, bq, q29) -> tuple[np.ndarray, np.ndarray]:
        self.K.set_state(bp, bq, q29)
        return self.K.site_pose("pocket")

    def solve(self, target, face, bp, bq, q29, outer: int = 6) -> tuple[np.ndarray, float, float, float]:
        """q29 with the pocket at `target` (world), its opening (the site's z) along `face`, from q29, in up to `outer`
        rounds of the IK (each its opening re-aligned), ended early once converged or stuck (IK_DONE): (q29, its miss
        m, its opening's miss deg, its moved pairs' least distance m)."""
        K, q = self.K, np.asarray(q29, float).copy()
        p, Rc = self.pocket(bp, bq, q)
        miss = (float(np.linalg.norm(p - target)), _angle(Rc[:, 2], face))
        for _ in range(outer):
            q, _ = K.solve([{"site": "pocket", "pos": target, "R": aligned(Rc, face), "rot_w": 0.4}], bp, bq, q,
                           joints=IK_JOINTS, iters=25, max_step=0.15, lo=self.lo, hi=self.hi)
            p, Rc = self.pocket(bp, bq, q)
            last, miss = miss, (float(np.linalg.norm(p - target)), _angle(Rc[:, 2], face))
            if miss[0] <= IK_DONE[0] and miss[1] <= IK_DONE[1] or \
                    miss[0] > last[0] - IK_DONE[2] and miss[1] > last[1] - IK_DONE[3]:
                break
        return q, *miss, K._min_dist(self.pairs, 0.05)

    def seeded(self, target, face, bp, bq, q0, yaw: float):
        """The IK from the ready pose q0 and the SEEDS library configurations whose pockets lie within SEED_NEAR of the
        target (else the nearest) with the joints nearest q0's: of the solutions within IK_GOOD the one nearest q0 in
        joint space, else the best; None if every one has a pair closer than 5 mm."""
        D = data()
        local = rot_z(-yaw) @ (np.asarray(target, float) - bp)               # in the pelvis's frame
        dist = np.linalg.norm(D.pockets - local, axis=1)
        near = np.flatnonzero(dist <= SEED_NEAR)
        if len(near) < SEEDS:
            near = np.argsort(dist)[:SEEDS]
        near = near[np.argsort(np.abs(D.q17[near][:, :10] - q0[12:22]).sum(axis=1), kind="stable")[:SEEDS]]
        best, good = None, []
        for s in [q0] + [np.r_[q0[:12], D.q17[j]] for j in near]:
            q, e, fe, dm = self.solve(target, face, bp, bq, s)
            if dm < 0.005:
                continue
            if best is None or e + fe / 1000 < best[1] + best[2] / 1000:
                best = (q, e, fe, dm)
            if e <= IK_GOOD[0] and fe <= IK_GOOD[1]:
                good.append((q, e, fe, dm))
        if good:
            return min(good, key=lambda g: float(np.abs(g[0][12:22] - q0[12:22]).sum()))
        return best

    def plan(self, tr, bp, bq, q29, swing=None) -> dict | None:
        """The catch of a ball on its predicted flight tr (ball.track's rows from now) by the catcher whose pelvis is
        at bp, bq with targets q29 (the legs at the stance's, the upper body at the ready pose); swing: (swing id, the
        pitch's crossing s from now) or None. Its point, time (s from now), opening, 17 upper joints and move's
        duration T, or None (self.why: why not; it waits). The IK table's (lookup), checked on the IK model (pose):
        no IK here."""
        yaw = yaw_of(bq)
        low = np.flatnonzero(tr[1:, 3] < Z_FLOOR)
        k = np.arange(1, 1 + (low[0] if len(low) else len(tr) - 1))     # in the air: up to its first point below
        self.why = "no point in the air within reach, clear of the bat, in time"
        if not len(k):
            return None
        P, t = tr[k, 1:], tr[k, 0]
        vel = (tr[k, 1:] - tr[k - 1, 1:]) / (tr[k, 0] - tr[k - 1, 0])[:, None]
        face = -vel / np.linalg.norm(vel, axis=1, keepdims=True)
        el = np.degrees(np.arcsin(np.clip(face[:, 2], -1.0, 1.0)))
        L = (P - bp) @ rot_z(yaw)                                   # in the pelvis's frame: ahead, left (the glove's
        pk0, _ = self.pocket(bp, bq, q29)                           # side), up
        cost = np.linalg.norm(P - pk0, axis=1) + FAR_COST * np.maximum(0.0, L[:, 0] - FAR_X)
        ok = self.reachable(L) & (L[:, 0] <= FAR_X + 0.1) & (L[:, 1] >= MIN_LEFT) & (t - LEAD_S >= MOVE_S[0])
        if swing is not None and ok.any():
            ok[ok] = clear_of_sweep(swing[0], P[ok])
        if not ok.any():
            return None
        self.why = "the IK missed every candidate"
        tried = []
        for j in np.flatnonzero(ok)[np.argsort(cost[ok], kind="stable")]:
            if len(tried) >= TRIES:
                break
            if any(np.linalg.norm(P[j] - x) < TRIED_NEAR for x in tried):
                continue
            tried.append(P[j])
            T0 = min(max(MOVE_S[0], min(MOVE_S[1], 0.25 + cost[j])), t[j] - LEAD_S)
            for f in np.argsort(np.abs(np.asarray(FACE_EL) - el[j]), kind="stable"):   # the nearest opening first
                got = self.pose(L[j], int(f), P[j], face[j], bp, bq, q29)
                if got is None:
                    continue
                q, e, fe = got
                T = max(T0, turn_s(q[12] - q29[12]))                  # the waist's turn within YAW_RATE
                if T > t[j] - LEAD_S:
                    self.why = "every reachable catch turns the waist too fast"
                    continue
                if swing is not None and not self.path_clear(q[UPPER], T, bp, bq, q29, *swing):
                    self.why = "every reachable catch crosses the swing"
                    continue
                return {"t": float(t[j]), "pt": P[j], "face": face[j], "q17": q[UPPER], "T": float(T), "err": e,
                        "face_err": fe}
        return None

    @staticmethod
    def _index(L) -> np.ndarray:
        """Points in the pelvis's frame as fractional indices of the IK table's grid."""
        return (np.asarray(L, float) - np.asarray(TABLE_BOX[0], float)) / TABLE_M

    def reachable(self, L) -> np.ndarray:
        """Per point (the pelvis's frame): inside the table's box, its nearest voxel solved for some opening."""
        D = data()
        n = np.array(D.table_ok.shape[:3])
        u = np.rint(self._index(np.atleast_2d(L))).astype(int)
        inside = np.all((u >= 0) & (u < n), axis=1)
        out = np.zeros(len(u), bool)
        out[inside] = D.table_ok[u[inside, 0], u[inside, 1], u[inside, 2]].any(axis=1)
        return out

    def lookup(self, L, f: int) -> np.ndarray | None:
        """The table's 17 upper joints for a catch point L (the pelvis's frame) with opening f (of FACE_EL): blended
        over the point's 8 voxels (trilinear) when each is solved and they agree within BLEND_RAD, else the nearest
        solved voxel's; None if none of them is solved."""
        D = data()
        u = self._index(L)
        i0 = np.clip(np.floor(u).astype(int), 0, np.array(D.table_ok.shape[:3]) - 2)
        c = i0 + np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
        ok, Q = D.table_ok[c[:, 0], c[:, 1], c[:, 2], f], D.table_q[c[:, 0], c[:, 1], c[:, 2], f]
        if not ok.any():
            return None
        if ok.all() and np.ptp(Q, axis=0).max() <= BLEND_RAD:
            s = np.clip(u - i0, 0.0, 1.0)
            return np.prod(np.where(c - i0 == 1, s, 1.0 - s), axis=1) @ Q
        dist = np.where(ok, np.linalg.norm(c - u, axis=1), np.inf)
        return Q[int(np.argmin(dist))]

    def pose(self, L, f: int, target, face, bp, bq, q29):
        """The table's pose (its opening f) for a catch at `target` (world; L: in the pelvis's frame) with the ball
        coming along -face, checked on the IK model at the base as measured: (q29 with it, the pocket's miss m, its
        opening's miss deg) if within IK_TAKE with every moved self-collision pair 5 mm apart, else None."""
        q17 = self.lookup(L, f)
        if q17 is None:
            return None
        q = np.asarray(q29, float).copy()
        q[UPPER] = np.clip(q17, self.lo[UPPER], self.hi[UPPER])
        p, Rc = self.pocket(bp, bq, q)
        e, fe = float(np.linalg.norm(p - target)), _angle(Rc[:, 2], face)
        if e > IK_TAKE[0] or fe > IK_TAKE[1] or self.K._min_dist(self.pairs, 0.05) < 0.005:
            return None
        return q, e, fe

    def path_clear(self, q17, T, bp, bq, q29, sid: int, t_cross: float) -> bool:
        """The glove's move (rows) and its wait there on the IK model, the base as measured: the body at least PATH_M
        from swing sid's bat each control step (the bat over that step) until the pitch crosses the plate (t_cross s
        from now). The steps of one body pose (the wait) or of one bat pose (before the swing) are measured at once."""
        n = int(t_cross / DT)
        if n < 1:
            return True
        Q = minjerk_rows(q29[UPPER], q17, T)
        t, a, b = data().swings[sid]
        q, K = np.asarray(q29, float).copy(), self.K
        rows = [min(k - 1, len(Q) - 1) for k in range(1, n + 1)]          # the move's row at each step
        inst = [tuple(_instants(t, k * DT - t_cross)) for k in range(1, n + 1)]   # the bat's instants at each step
        bodies = {}
        for r in sorted(set(rows)):
            q[UPPER] = Q[r]
            K.d.qpos[K.fq:K.fq + 3], K.d.qpos[K.fq + 3:K.fq + 7], K.d.qpos[K.qadr] = bp, bq, q
            mujoco.mj_kinematics(K.m, K.d)
            bodies[r] = self.hull.points(K.d)
        last = len(Q) - 1                                                  # the wait: one body, every bat pose
        j = sorted({x for r, i in zip(rows, inst) if r == last for x in i})
        if j and not _clear(bodies[last], a[j], b[j], PATH_M):
            return False
        moves: dict = {}                                                   # the move: per bat pose, its bodies
        for r, i in zip(rows, inst):
            if r != last:
                moves.setdefault(i, []).append(r)
        return all(_clear(np.vstack([bodies[r] for r in rs]), a[list(i)], b[list(i)], PATH_M) for i, rs in moves.items())

    def command(self, arb, bp, bq, Q, legs=None) -> dict:
        """One plan of every group (the plain arbiter's; at most its max_rows): the legs at the stance's targets (or
        along rows `legs`) at the caps, no torque; the waist and arms along rows Q (17 columns, one per control step
        from the next, kept within the joints' ranges and speeds) with their speeds and their inverse dynamics (M qdd +
        bias on the toolkit's model, the base at bp, bq) fed forward (rig.WorldHold._send)."""
        now = arb.target()[UPPER]
        Q = rounded(np.asarray(Q, float)[:arb.max_rows], now, arb)
        L = np.repeat(np.asarray(R.STANDS["catcher"]["legs"], float)[None], len(Q), axis=0) if legs is None else \
            np.asarray(legs, float)[:len(Q)]
        L = np.clip(L, arb.lo[:12], arb.hi[:12])
        P = np.vstack([now, Q, Q[-1:]])
        V = (P[2:] - P[:-2]) / (2 * DT)
        A = (P[2:] - 2 * P[1:-1] + P[:-2]) / (DT * DT)
        K = self.ID
        Mf, va = np.zeros((K.m.nv, K.m.nv)), K.vadr[UPPER]
        tau = np.zeros((len(Q), 17))
        for r in range(len(Q)):
            K.set_state(bp, bq, np.r_[L[r], Q[r]], dq=np.r_[np.zeros(12), V[r]])
            mujoco.mj_fullM(K.m, Mf, K.d.qM)
            tau[r] = Mf[np.ix_(va, va)] @ A[r] + K.d.qfrc_bias[va]
        sp, tm = np.floor(arb.speed[UPPER] * 1e3) / 1e3, np.floor(arb.tau_max[UPPER] * 1e3) / 1e3
        Z = np.zeros((len(Q), 12))
        return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": np.c_[L, Q].tolist(),
                "qd": np.c_[Z, np.clip(V, -sp, sp)].tolist(), "tau": np.c_[Z, np.clip(tau, -tm, tm)].tolist(),
                "kp": fielding.KP, "kd": fielding.KD}


_PLANNER = None


def planner() -> Planner:
    global _PLANNER
    if _PLANNER is None:
        _PLANNER = Planner()
    return _PLANNER


def base(W, i: int = R.CATCHER) -> tuple[np.ndarray, np.ndarray]:
    """Robot i's pelvis as measured: (position, quaternion)."""
    a = W.team.rigs[i].fqadr
    return W.data.qpos[a:a + 3].copy(), W.data.qpos[a + 3:a + 7].copy()


def catch(W, i: int = R.CATCHER, ball=None) -> tuple[dict | None, dict]:
    """The catch of the ball in flight in world W by robot i (in its stance, at its ready pose): its low-level plan
    (Planner.command) or None, and what was planned (t: s from now to the catch, pt, T; or why not). ball: the
    flight's (position, velocity, spin) now as the catcher's side knows it (the peer levels: their sight), default
    the ball's true state."""
    P = planner()
    arb = W.team.arbs[i]
    bp, bq = base(W, i)
    q29 = arb.target()
    p, v, w = ball if ball is not None else (W.ball_pos(), W.ball_vel(), W.ball_spin())
    tr = BL.track(p, v, w, x_end=bp[0] - 0.2, h=0.002)
    cross = crossing(tr, F.ZONE_X)
    swing = None if cross is None else (swing_for(cross[1], cross[2]), cross[0])
    got = P.plan(tr, bp, bq, q29, swing)
    if got is None:
        return None, {"why": P.why}
    cmd = P.command(arb, bp, bq, minjerk_rows(q29[UPPER], got["q17"], got["T"]))
    return cmd, {k: got[k] for k in ("t", "pt", "T")}


def bring_in(W, i: int = R.CATCHER) -> dict:
    """After the catch: robot i's arm still HOLD_S where its targets are, then back to the ready pose over BACK_S (the
    glove in by the body, the stance's balance its own again; longer if its waist's yaw turns back faster than
    YAW_RATE): one plan of every group."""
    arb = W.team.arbs[i]
    cur = arb.target()[UPPER]
    Q = np.vstack([np.repeat(cur[None], int(round(HOLD_S / DT)), axis=0),
                   minjerk_rows(cur, R.CATCHER_READY, max(BACK_S, turn_s(cur[0] - R.CATCHER_READY[0])))])
    return planner().command(arb, *base(W, i), Q)


def to_crouch(W, i: int = R.CATCHER) -> dict:
    """Before the catcher stands up: robot i's legs from the stance's targets to the platform's crouch's
    (fielding.CROUCH_LEGS, the crouch the platform's stand rises from; from the catcher's deeper knees it fell
    forwards) over TO_CROUCH_S (longer if the waist's yaw turns back faster than YAW_RATE), the upper body back to
    the ready arms meanwhile (an arm still out where a pitch went by tipped it forwards onto its throwing hand): one
    plan of every group."""
    arb = W.team.arbs[i]
    q0 = arb.target()
    s = max(TO_CROUCH_S, turn_s(q0[12] - R.CATCHER_READY[0]))
    L = fielding.ease(q0[:12], fielding.CROUCH_LEGS, s)[1:]
    U = fielding.ease(q0[UPPER], np.asarray(R.CATCHER_READY, float), s)[1:]
    return planner().command(arb, *base(W, i), U, legs=L)


# ---------------------------------------------------------------------------------------------- calibration
PARTS = {"sweep": ("targets", "swing", "t", "knob", "tip"), "envelope": ("pockets", "q17"),
         "table": ("table_q", "table_ok")}   # catcher.npz's parts and their arrays


def calibrate(workers: int = 4, parts=tuple(PARTS)):
    """catcher.npz (python3 calibrate.py catcher [WORKERS] [sweep] [envelope] [table]): those parts measured anew (all
    by default; the table after the envelope: its seeds), the others kept. After swings.json changes: the sweep; after
    the catcher's stance or ready pose: the envelope and the table."""
    out = {}
    if os.path.exists(PATH):
        with np.load(PATH) as z:
            out = {k: z[k] for k in z.files}
    for part in [p for p in PARTS if p in parts]:
        out.update(sweep() if part == "sweep" else envelope(workers) if part == "envelope" else table(workers))
        save(out)


def save(out: dict):
    global _DATA
    np.savez_compressed(PATH, **out)
    _DATA = None
    print("catcher.npz", {k: v.shape for k, v in out.items()}, f"{os.path.getsize(PATH) / 1e6:.2f} MB", flush=True)


def grid() -> np.ndarray:
    """The IK table's voxels' centres (nx, ny, nz, 3) in the pelvis's frame."""
    lo, hi = (np.asarray(b, float) for b in TABLE_BOX)
    n = np.round((hi - lo) / TABLE_M).astype(int) + 1
    return np.stack(np.meshgrid(*[lo[k] + TABLE_M * np.arange(n[k]) for k in range(3)], indexing="ij"), axis=-1)


_TABLE: dict = {}


def table(workers: int = 4, part: int = 0, parts: int = 1) -> dict:
    """The IK table (the planner's lookup): the catcher placed as at a pitch (b9.catcher_match: its pelvis and its
    ready targets as measured), every voxel of the grid within REACH_NEAR of the envelope's pockets solved for each
    opening of FACE_EL as the study's planner solved a catch point (Planner.seeded: the ready pose and SEEDS library
    seeds); solved if within IK_TAKE. part of parts (an array's job): the cells c % parts == part only, as
    {"cells", "q", "ok"} (table_merge); else the table's arrays."""
    import multiprocessing as mp
    import b9
    W = b9.catcher_match().W
    bp, bq = base(W)
    _TABLE.update(P=planner(), bp=bp, bq=bq, q29=W.team.arbs[R.CATCHER].target(), yaw=yaw_of(bq))
    C = grid().reshape(-1, 3)
    D = data()
    near = np.concatenate([np.sqrt(((C[i:i + 500, None] - D.pockets[None]) ** 2).sum(-1)).min(axis=1)
                           for i in range(0, len(C), 500)]) <= REACH_NEAR
    cells = [c for c in np.flatnonzero(np.repeat(near, len(FACE_EL))) if c % parts == part]
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_table_cell, cells, chunksize=16)
    q = np.array([r[0] for r in res], np.float16).reshape(-1, 17)
    ok = np.array([r[1] for r in res], bool)
    print(f"table: {int(ok.sum())} of {len(cells)} cells solved, {time.time() - t0:.0f} s", flush=True)
    got = {"cells": np.array(cells, np.int64), "q": q, "ok": ok}
    return got if parts > 1 else table_arrays([got])


def _table_cell(c: int):
    """One cell (voxel * len(FACE_EL) + opening) of the table: (its 17 upper joints, solved)."""
    s = _TABLE
    v, f = divmod(int(c), len(FACE_EL))
    Rz, e = rot_z(s["yaw"]), math.radians(FACE_EL[f])
    target = s["bp"] + Rz @ grid().reshape(-1, 3)[v]
    got = s["P"].seeded(target, Rz @ np.array([math.cos(e), 0.0, math.sin(e)]), s["bp"], s["bq"], s["q29"], s["yaw"])
    if got is None:
        return np.zeros(17), False
    return got[0][UPPER], bool(got[1] <= IK_TAKE[0] and got[2] <= IK_TAKE[1])


def table_arrays(parts: list) -> dict:
    """The table's arrays from its parts ({"cells", "q", "ok"}): table_q (nx, ny, nz, faces, 17; float16, zero where
    unsolved), table_ok (nx, ny, nz, faces)."""
    shape = grid().shape[:3] + (len(FACE_EL),)
    Q, ok = np.zeros((int(np.prod(shape)), 17), np.float16), np.zeros(int(np.prod(shape)), bool)
    for p in parts:
        Q[p["cells"]] = np.where(p["ok"][:, None], p["q"], 0.0)
        ok[p["cells"]] = p["ok"]
    return {"table_q": Q.reshape(shape + (17,)), "table_ok": ok.reshape(shape)}


def sweep() -> dict:
    """The platform's swings' bat (the study's sweep.py): the batter alone in its box (World(1)), each blend of
    swings.json on a SWEEP_GRID x SWEEP_GRID grid of its targets (batting.blend) planned and lowered as the high
    level's swing (batting.plan, commands), run in the world: the bat's knob and tip each physics step from the
    swing's first row to SWEEP_AFTER after its contact, with the time from the contact."""
    import batting
    from world import World
    w0 = World(1)
    w0.place(R.BATTER, *F.BATTER_SPOT)
    w0.settle()
    w0.stand_ready()
    T = np.array([(s["height"], s["y"]) for row in batting.GRID for s in row], float)
    targets = [(h, y) for h in np.linspace(T[:, 0].min(), T[:, 0].max(), SWEEP_GRID)
               for y in np.linspace(T[:, 1].min(), T[:, 1].max(), SWEEP_GRID)]
    m = w0.model
    knob, tip = (m.site(R.prefix(R.BATTER) + n).id for n in ("bat_knob", "bat_tip"))
    rec = []
    for sid, (h, y) in enumerate(targets):
        w = w0.copy()
        team, d = w.team, w.data
        arb = team.arbs[R.BATTER]
        rows, tc = batting.blend(h, y)
        p = batting.plan((team.k + 3) * DT + tc, h, y, arb, arb.target()[UPPER])
        for c in batting.commands(team, R.BATTER, p):
            why = team.command(R.BATTER, c)
            assert why is None, why
        k_contact = p["k0"] + int(round(tc / DT)) + (len(p["rows"]) - len(rows))
        n0, k_start = w.step_n, team.k

        def probe(n):
            t = (n - n0) * DT / SUB + (k_start - k_contact) * DT
            if (p["k0"] - k_contact) * DT - 1e-9 <= t <= SWEEP_AFTER + 1e-9:
                rec.append((sid, t, *d.site_xpos[knob], *d.site_xpos[tip]))
        while team.k <= k_contact + round(SWEEP_AFTER / DT):
            w.step(probe)
    A = np.array(rec, float)
    return {"targets": np.array(targets, np.float32), "swing": A[:, 0].astype(np.int16),
            "t": A[:, 1].astype(np.float32), "knob": A[:, 2:5].astype(np.float32), "tip": A[:, 5:8].astype(np.float32)}


def envelope(workers: int = 4) -> dict:
    """The glove's reach in the catcher's stance by sampling (the study's envelope.py for crouch_lowW): the waist's yaw
    and roll and the left arm's joints uniform in their ranges (the yaw within YAW_MAX, the roll ROLL_MAX), the legs,
    the waist's pitch, the right arm and the pelvis as placed (robots.STANDS["catcher"], CATCHER_READY), on the IK
    model; a sample kept if its pocket opens within FACE_DEG of FACE_REF, no part of the left arm or the glove is below
    the ground, every self-collision pair its joints move is SELF_M apart and its centre of mass is COM_MARGIN inside
    the soles' support; at most ENV_ROWS of those (seeded): the pockets in the pelvis's frame, the 17 upper joints."""
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as pool:
        A = np.vstack(pool.map(_envelope_chunk, range(ENV_CHUNKS)))
    keep = np.sort(np.random.default_rng(0).choice(len(A), min(ENV_ROWS, len(A)), replace=False))
    print("envelope: kept", len(A), "of", ENV_CHUNKS * ENV_CHUNK, "stored", len(keep))
    return {"pockets": A[keep, :3].astype(np.float32), "q17": A[keep, 3:].astype(np.float32)}


def _hull2d(P) -> np.ndarray:
    """The convex hull (counter-clockwise) of 2-D points (the monotone chain)."""
    P = sorted(map(tuple, np.round(P, 6)))

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) -
                                   (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    return np.array(half(P)[:-1] + half(P[::-1])[:-1])


def _inside(poly, p) -> float:
    """How far p is inside the convex polygon (counter-clockwise; negative: outside)."""
    e = np.roll(poly, -1, axis=0) - poly
    n = np.c_[-e[:, 1], e[:, 0]] / np.linalg.norm(e, axis=1)[:, None]
    return float(((p - poly) * n).sum(axis=1).min())


_SAMPLER: dict = {}


def _envelope_chunk(c: int) -> np.ndarray:
    """ENV_CHUNK envelope samples seeded by c: rows (pocket in the pelvis's frame, 17 upper joints)."""
    if not _SAMPLER:
        K = _kinematics(R.ik_xml(R.PITCHER))
        m = K.m
        st = R.STANDS["catcher"]
        lo, hi = K.lo.copy(), K.hi.copy()
        lo[12], hi[12] = -YAW_MAX, YAW_MAX
        lo[13], hi[13] = max(lo[13], -ROLL_MAX), min(hi[13], ROLL_MAX)
        q0 = np.r_[st["legs"], R.CATCHER_READY]
        bp = np.array([0.0, 0.0, st["z"]])
        K.set_state(bp, st["tilt"], q0)
        soles = [g for s in ("left", "right") for g in range(m.ngeom) if m.geom_bodyid[g] ==
                 m.body(f"{s}_ankle_roll_link").id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        S = np.array([K.d.geom_xpos[g] - [0.0, 0.0, m.geom_size[g][0]] for g in soles])
        arm = {b for b in range(m.nbody) if any(s in (m.body(b).name or "") for s in
                                                ("left_shoulder", "left_elbow", "left_wrist", "glove"))}
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm and
                 (m.geom_contype[g] or (m.geom(g).name or "").startswith("glove_"))]
        local = []
        for g in geoms:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                local.append(V[::max(1, len(V) // 40)].copy())
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                local.append(np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * m.geom_size[g])
            else:
                local.append(np.array([[0.0, 0.0, -m.geom_size[g][0]]]))
        _SAMPLER.update(K=K, lo=lo, hi=hi, q0=q0, bp=bp, tilt=np.asarray(st["tilt"], float),
                        poly=_hull2d(S[S[:, 2] < S[:, 2].min() + 0.005][:, :2]), pairs=K._moving_pairs(IK_JOINTS),
                        geoms=geoms, local=local, pocket=m.site("pocket").id, pelvis=m.body("pelvis").id)
    s = _SAMPLER
    K, m = s["K"], s["K"].m
    d = K.d
    d.qpos[K.fq:K.fq + 3], d.qpos[K.fq + 3:K.fq + 7] = s["bp"], s["tilt"]
    rng = np.random.default_rng(c)
    out = []
    for _ in range(ENV_CHUNK):
        q = s["q0"].copy()
        q[IK_JOINTS] = rng.uniform(s["lo"][IK_JOINTS], s["hi"][IK_JOINTS])
        d.qpos[K.qadr] = q
        mujoco.mj_kinematics(m, d)
        z = d.site_xmat[s["pocket"]].reshape(3, 3)[:, 2]
        if math.degrees(math.acos(np.clip(z @ FACE_REF, -1.0, 1.0))) > FACE_DEG:
            continue
        if min(float((d.geom_xpos[g][2] + V @ d.geom_xmat[g].reshape(3, 3)[2]).min())
               for g, V in zip(s["geoms"], s["local"])) < 0.0:
            continue
        if K._min_dist(s["pairs"], SELF_M) < SELF_M:
            continue
        mujoco.mj_comPos(m, d)
        if _inside(s["poly"], d.subtree_com[s["pelvis"]][:2]) < COM_MARGIN:
            continue
        out.append(np.r_[d.site_xpos[s["pocket"]] - s["bp"], q[UPPER]])
    return np.array(out, float).reshape(-1, 20)
