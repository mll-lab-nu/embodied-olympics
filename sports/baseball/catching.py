"""The scripted catcher's catch (the platform's, private like scripted.py): the catcher feasibility study's planner
(_local/bbfeas/catcher: catch.py, reach.py, freezone.py, envelope.py, sweep.py) in its best world-side setting (the
crouch_low stance at field.CATCHER, the waist's yaw and roll and the left arm: 94-96 % of the strikes held at 8-10.5
m/s).

At the pitch (the ball's true state once its release scatter has turned it) the catcher predicts its flight
(ball.track) and picks its catch point (Planner.plan): a point of the flight in the air (the ball's centre at least
Z_FLOOR up) within REACH_NEAR of a reachable pocket of the stance's glove envelope (catcher.npz: sampled pockets and
their 17 upper joints in the pelvis's frame, moved to the pelvis as measured), at least FREE_M from the bat's axis in
the platform's swing nearest the pitch's crossing (its sweep up to SWEEP_T after its contact: no catcher's
interference), reached in time; of these the nearest its ready pocket, those far forward of the pelvis costing more
(the crouch tips over). The IK (bodies/control/kinematics.py on robots.ik_xml, every self-collision pair 2 cm apart)
puts the pocket there, its opening against the ball, over the waist's yaw and roll and the left arm, seeded by the
library; the glove's move and its wait there keep the body PATH_M from that swing's bat timed to the pitch's
crossing. The move: a minimum-jerk move from the ready pose as one plan of every group (Planner.command: the legs at
the stance's targets at the arbiter's caps, no torque; the waist and arms with their inverse dynamics fed forward on
the toolkit's model, robots.robot_only_xml, the base as measured). After the catch the arm stays still HOLD_S, then
goes back to the ready pose (bring_in); before the catcher stands up (the platform's stand) its legs go to the
platform's crouch (to_crouch). Deterministic: no clock, no randomness at play.

catcher.npz (the platform's swings' bat sweep, the glove envelope) is written by `python3 calibrate.py catcher
[WORKERS]` (calibrate()) and loaded once; rerun it after swings.json changes (or the catcher's stance:
robots.STANDS["catcher"], robots.CATCHER_READY).
"""
from __future__ import annotations

import math
import os
import tempfile

import mujoco
import numpy as np

import ball as BL
import field as F
import fielding
import robots as R
from bodies.control.kinematics import Kinematics
from g1team import rounded, yaw_of
from poses import aligned
from world import BAT_R, DT, SUB

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "catcher.npz")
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
HOLD_S, BACK_S = 0.15, 0.6      # s: after the catch the arm still (the ball settling), then back to the ready pose
TO_CROUCH_S = 0.6               # s: the legs from the stance's to the platform's crouch's before the stand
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


def minjerk_rows(q0, q1, seconds: float) -> np.ndarray:
    """Rows (one per control step, the first after q0) of a minimum-jerk move from q0 to q1 over `seconds`."""
    n = max(2, int(round(seconds / DT)))
    return np.asarray(q0, float) + (np.asarray(q1, float) - q0) * fielding.minjerk(np.arange(1, n + 1) / n)[:, None]


# ---------------------------------------------------------------------------------------------- the data
class Data:
    """catcher.npz: the swings' bat (per swing: t from its contact, the knob and the tip each physics step; targets:
    the swings' (height, y)) and the envelope (pockets in the pelvis's frame, their 17 upper joints)."""

    def __init__(self, path: str = PATH):
        with np.load(path) as z:
            self.targets = z["targets"].astype(float)
            sid = z["swing"]
            self.swings = [tuple(z[k][sid == s].astype(float) for k in ("t", "knob", "tip"))
                           for s in range(len(self.targets))]
            self.pockets, self.q17 = z["pockets"].astype(float), z["q17"].astype(float)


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


def bat_gap(sid: int, t_rel: float, P, span: float = DT) -> float:
    """The smallest gap (m) between points P and swing sid's bat over `span` s around t_rel s from its contact (every
    stored instant within span / 2, at least the nearest; before its first instant: that one: the bat moves 0.3 m in
    a control step near the contact), its surface by section (world.BAT_R): <= 0 touching."""
    t, a, b = data().swings[sid]
    tc = max(t_rel, t[0])
    j = np.flatnonzero(np.abs(t - tc) <= span / 2 + 1e-9)
    j = j if len(j) else [int(np.argmin(np.abs(t - tc)))]
    d, s = _to_segments(np.asarray(P, float), a[j], b[j])
    r = np.select([s <= end + 1e-9 for end, _ in BAT_R], [r for _, r in BAT_R], BAT_R[-1][1])
    return float((d - r).min())


def clear_of_sweep(sid: int, P) -> np.ndarray:
    """Per point of P: at least FREE_M from swing sid's bat axis at every instant up to SWEEP_T after its contact."""
    t, a, b = data().swings[sid]
    k = t <= SWEEP_T
    return _to_segments(np.atleast_2d(np.asarray(P, float)), a[k], b[k])[0].min(axis=0) >= FREE_M


class Hull:
    """Geoms as points: a mesh's vertices (every `every`-th), a box's corners, in each geom's frame; points(d): in the
    world (the study's body points: position.body_points, catch.body_points)."""

    def __init__(self, m, geoms, every: int):
        self.geoms, self.local = [], []
        for g in geoms:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                self.local.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]][::every].copy())
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                self.local.append(np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) *
                                  m.geom_size[g])
            else:
                continue
            self.geoms.append(g)

    def points(self, d) -> np.ndarray:
        return np.vstack([d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T for g, V in zip(self.geoms, self.local)])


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

    def plan(self, p, v, w, bp, bq, q29, swing=None) -> dict | None:
        """The catch of a ball at p with velocity v and spin w (now) by the catcher whose pelvis is at bp, bq with
        targets q29 (the legs at the stance's, the upper body at the ready pose); swing: (swing id, the pitch's crossing
        s from now) or None. Its point, time (s from now), opening, 17 upper joints and move's duration T, or None
        (self.why: why not; it waits)."""
        D, yaw = data(), yaw_of(bq)
        tr = BL.track(p, v, w, x_end=bp[0] - 0.2, h=0.002)
        reach = D.pockets @ rot_z(yaw).T + bp                                 # the envelope moved to the pelvis
        pk0, _ = self.pocket(bp, bq, q29)
        ahead = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        pts = []
        for k in range(1, len(tr)):
            if tr[k, 3] < Z_FLOOR:
                break
            pts.append(k)
        k = np.array(pts, int)
        P = tr[k, 1:] if len(k) else np.zeros((0, 3))
        if len(P):
            lo, hi = P.min(axis=0) - REACH_NEAR, P.max(axis=0) + REACH_NEAR
            box = reach[np.all((reach >= lo) & (reach <= hi), axis=1)]
            near = np.array([len(box) > 0 and float(np.min(np.linalg.norm(box - q, axis=1))) <= REACH_NEAR
                             for q in P], bool)
            free = clear_of_sweep(swing[0], P) if swing is not None else np.ones(len(P), bool)
        cand = []
        for j in np.flatnonzero(near & free) if len(P) else []:
            t, pt = float(tr[k[j], 0]), P[j]
            rel_x = float((pt - bp) @ ahead)                                  # ahead of the pelvis
            rel_y = float((pt - bp) @ left)                                   # to its left (the glove's side)
            if rel_x > FAR_X + 0.1 or rel_y < MIN_LEFT or t - LEAD_S < MOVE_S[0]:
                continue
            vel = (tr[k[j], 1:] - tr[k[j] - 1, 1:]) / (tr[k[j], 0] - tr[k[j] - 1, 0])
            cost = float(np.linalg.norm(pt - pk0)) + FAR_COST * max(0.0, rel_x - FAR_X)
            cand.append((cost, t, pt, vel, max(MOVE_S[0], min(MOVE_S[1], 0.25 + cost))))
        self.why = "no point in the air within reach, clear of the bat, in time"
        if not cand:
            return None
        self.why = "the IK missed every candidate"
        tried = []
        for cost, t, pt, vel, need in sorted(cand, key=lambda c: c[0]):
            if len(tried) >= TRIES:
                break
            if any(np.linalg.norm(pt - x) < TRIED_NEAR for x in tried):
                continue
            tried.append(pt)
            face = -vel / np.linalg.norm(vel)
            got = self.seeded(pt, face, bp, bq, q29, yaw)
            if got is None or got[1] > IK_TAKE[0] or got[2] > IK_TAKE[1]:
                continue
            q, e, fe, _ = got
            T = min(need, t - LEAD_S)
            if swing is not None and not self.path_clear(q[UPPER], T, bp, bq, q29, *swing):
                self.why = "every reachable catch crosses the swing"
                continue
            return {"t": t, "pt": pt, "face": face, "q17": q[UPPER], "T": T, "err": e, "face_err": fe}
        return None

    def path_clear(self, q17, T, bp, bq, q29, sid: int, t_cross: float) -> bool:
        """The glove's move (rows) and its wait there on the IK model, the base as measured: the body at least PATH_M
        from swing sid's bat each control step (the bat over that step) until the pitch crosses the plate (t_cross s
        from now)."""
        Q = minjerk_rows(q29[UPPER], q17, T)
        q = np.asarray(q29, float).copy()
        K = self.K
        for k in range(1, int(t_cross / DT) + 1):
            q[UPPER] = Q[min(k - 1, len(Q) - 1)]
            K.d.qpos[K.fq:K.fq + 3], K.d.qpos[K.fq + 3:K.fq + 7], K.d.qpos[K.qadr] = bp, bq, q
            mujoco.mj_kinematics(K.m, K.d)
            if bat_gap(sid, k * DT - t_cross, self.hull.points(K.d)) <= PATH_M:
                return False
        return True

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


def catch(W, i: int = R.CATCHER) -> tuple[dict | None, dict]:
    """The catch of the ball in flight (its true state) in world W by robot i (in its stance, at its ready pose): its
    low-level plan (Planner.command) or None, and what was planned (t: s from now to the catch, pt, T; or why not)."""
    P = planner()
    p, v, w = W.ball_pos(), W.ball_vel(), W.ball_spin()
    cross = BL.fly_to_x(p, v, w, x_stop=F.ZONE_X)
    swing = None if cross is None else (swing_for(cross[1][1], cross[1][2]), cross[0])
    arb = W.team.arbs[i]
    bp, bq = base(W, i)
    q29 = arb.target()
    got = P.plan(p, v, w, bp, bq, q29, swing)
    if got is None:
        return None, {"why": P.why}
    cmd = P.command(arb, bp, bq, minjerk_rows(q29[UPPER], got["q17"], got["T"]))
    return cmd, {k: got[k] for k in ("t", "pt", "T")}


def bring_in(W, i: int = R.CATCHER) -> dict:
    """After the catch: robot i's arm still HOLD_S where its targets are, then back to the ready pose over BACK_S (the
    glove in by the body, the stance's balance its own again): one plan of every group."""
    arb = W.team.arbs[i]
    cur = arb.target()[UPPER]
    Q = np.vstack([np.repeat(cur[None], int(round(HOLD_S / DT)), axis=0),
                   minjerk_rows(cur, R.CATCHER_READY, BACK_S)])
    return planner().command(arb, *base(W, i), Q)


def to_crouch(W, i: int = R.CATCHER) -> dict:
    """Before the catcher stands up: robot i's legs from the stance's targets to the platform's crouch's
    (fielding.CROUCH_LEGS, the crouch the platform's stand rises from; from the catcher's deeper knees it fell
    forwards) over TO_CROUCH_S, the upper body back to the ready arms meanwhile (an arm still out where a pitch went
    by tipped it forwards onto its throwing hand): one plan of every group."""
    arb = W.team.arbs[i]
    q0 = arb.target()
    L = fielding.ease(q0[:12], fielding.CROUCH_LEGS, TO_CROUCH_S)[1:]
    U = fielding.ease(q0[UPPER], np.asarray(R.CATCHER_READY, float), TO_CROUCH_S)[1:]
    return planner().command(arb, *base(W, i), U, legs=L)


# ---------------------------------------------------------------------------------------------- calibration
def calibrate(workers: int = 4):
    """catcher.npz (python3 calibrate.py catcher [WORKERS]): the swings' bat sweep and the glove envelope."""
    out = {**sweep(), **envelope(workers)}
    np.savez_compressed(PATH, **out)
    print("catcher.npz", {k: v.shape for k, v in out.items()}, f"{os.path.getsize(PATH) / 1e6:.2f} MB")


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
