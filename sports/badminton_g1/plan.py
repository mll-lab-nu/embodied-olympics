"""The swing planner of G1 badminton: beach volleyball's (plan.py) with the racket as the tool (the right arm's chain
ends at the racket head's centre, its face normal = the tool frame's x; robot.py) and the head's full velocity at the
contact (contact.py: the head moves along the face too, with the shuttle, so that it does not slip). As there: IK on
the arm chain, the swing's rows, the preview on a copy of the robot (self-collision <= 20 N, joints within their
speed), planned again on the trunk the preview found; then (the G1 pilot's hit-accuracy study) the target corrected by
the error the exact preview found, up to CORRECT rounds.

The high level of beach volleyball (layers 2-4 of the control chain, done for the player): intents become the
low-level commands they lower to (walk_plan, world.py). A robot has two channels, each changed by its own intent:
  walk  move(x, y, yaw) -> walk_plan goal: the world walks the robot there (navigate.py: the walking policy's speed,
        acceleration and lag), turning to face yaw meanwhile, then standing
  arms  hit(t, arm, p, n, speed) -> walk_plan of the arms: the palm(s) at point p with normal n moving at `speed`
        along n at time t (IK on the arm chain of /spec robot), from where the arms are now; then they slow down to
        rest. Only the normal speed acts on the ball (frictionless palms). Bumping and setting use both palms (arm
        "both": p between them). The swing starts LEAD control steps after the hit (its walk_plan's k0: the platform
        plans it meanwhile). The trunk sways and turns while the arms swing (FALCON's reaction), so the swing is
        previewed on a copy of the world and planned again on the trunk it will have (swing): one open-loop plan.
Pure kinematics of the arm chain in /spec (numpy), so the reference player can carry a copy.
"""
from __future__ import annotations

import itertools
import math
import os
import time

import numpy as np

import navigate as NV

import world

LAG, RATE = NV.LAG, NV.RATE


class _Tol:
    def __init__(self, metric, limit, rel=0.0, rel_to=None):
        self.metric, self.limit, self.rel, self.rel_to = metric, limit, rel, rel_to


class HIT:                                       # the hit contract's tolerances: the racket's (phase 2: a shot's
    tolerances = (_Tol("pos_err_m", 0.03), _Tol("normal_err_deg", 3.0),    # landing moves ~0.3 m per 1 deg and per
                  _Tol("speed_err_mps", 0.15, 0.04, "speed"))               # 4 % of speed; the palm's were 5 cm, 8 deg,
                                                                           # 0.3 m/s + 10 %)

HORIZON = 300                                    # rows (3 s)
WAIST_YAW = 12                           # the waist's yaw joint (/spec robot joints order)
WALK, ARMS = 3, 14
CRUISE = 0.05                                    # s of straight stroke on each side of the contact
BRAKE_ACC = 2.5                                  # a fast stroke's follow-through brakes at most at 2.5 x the joint's
                                                 # speed limit per second (rad/s^2)
BRAKE = 0.06                                     # s the arms take to stop after the stroke (a short follow-through:
                                                 # the arms stay out of the body)
KEEP_CLEAR = (-0.02, 0.015, 0.015, 0.015, 0.03)   # m an arm's upper-arm middle, elbow, forearm middle, wrist and palm
                                                 # centre keep outside the keep-out boxes (about the links' girth;
                                                 # the upper arm starts at the trunk)
CANDIDATES = 4                                   # IK postures an arm tries (the swing's arms out of the body)
AHEAD = np.array([0.85, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3] * 2)   # the share of its way each arm joint has gone half-way
                                                 # through the swing: the shoulder's pitch first (the hands come
                                                 # forward before they come in: past the thighs, not through them)
OUT = np.array([0.0, 1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0])   # the shoulders' roll outwards (left +, right -)
PATHS = ((None, 0.0), (0.15, 0.0), (0.25, 0.0), (0.25, 0.35), (AHEAD, 0.0), (0.15, 0.35), (0.35, 0.35), (AHEAD, 0.35))
                                                 # (half-way shares, the shoulders' roll out then, rad): plain,
                                                 # the shoulder's pitch first, and so with the elbow out (clear
                                                 # of the trunk and the hip); a float: a backswing (see swing_rows)
SIDE = {"left": slice(0, 7), "right": slice(7, 14)}
SWING = 0.7                                      # s: the arms swing into the stroke over at most this; before, they
                                                 # brake to a hold (an early swing would upset the walk under way)
BOTH = 0.08                                      # m: each palm off the middle in a two-handed hit (the hands clear)
HOLD_STEPS = 30                                  # control steps a preview watches the arms held after the rows
TRIES = 6                                        # swings (postures, paths) previewed for one the body lets through
PREVIEW = int(os.environ.get("BMG1_PREVIEW", "2"))   # rounds of a swing's preview on a copy of the world
SELF_FORCE = world.RB.B.decl["self_collision"]["warn_force_n"]   # N: no self-collision stronger in a swing's preview,
                                                 # to the end of its follow-through (the robot library's warning line:
                                                 # bodies/selfcollision.py, a 10 ms mean normal force)
OVER_SPEED = 1.0                                 # the fastest a joint may move in a swing's preview, as a share of
                                                 # its speed limit (world.over_speed: FALCON's legs included)
LEAD = 5                                         # control steps from a hit to its swing's first row (k0); in this sport
                                                 # an act is planned before its effect step (the Host's L budget),
                                                 # so the swing starts almost at once
WRIST_COST = np.array([1.0, 1.0, 1.0, 1.0, 6.0, 6.0, 6.0])   # how much less the wrists move in a stroke
MARGIN = 0.05                                    # rad: the IK keeps this far inside each joint's range
COMFORT = 0.2                                    # the IK's drift towards READY in the null space (per step)
LOOSE = (0.03, 0.03)
CORRECT = int(os.environ.get("BMG1_CORRECT", "5"))   # rounds of the swing's correction (see swing)
PHASES = {"calls": 0, "tries_n": 0, "tries_s": 0.0, "chain_s": 0.0}   # diagnostics: swing's time by phase (wall s)
CONVERGED = (0.005, 0.015, 0.02)                 # m, |normal error| (~0.9 deg), share of the speed: close enough


def box_out(box, x) -> float:
    """How far point x is outside box [[x0, x1], [y0, y1], [z0, z1]] (negative: how deep inside)."""
    out = np.maximum(box[:, 0] - x, x - box[:, 1])
    return float(np.linalg.norm(np.maximum(out, 0.0))) if (out > 0).any() else float(out.max())


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_mat(a, t):
    """Rotation by angle t about the unit axis a."""
    x, y, z = a
    c, s = math.cos(t), math.sin(t)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def rpy_mat(roll, pitch, yaw):
    return rot_z(yaw) @ axis_mat((0, 1, 0), pitch) @ axis_mat((1, 0, 0), roll)


class Body:
    """The robot's arm chains, walking limits and geometry (from /spec robot)."""

    def __init__(self, robot_spec):
        self.chain = robot_spec["arm_chain"]
        self.lo = np.array([lk["range"][0] for s in ("left", "right") for lk in self.chain[s]["links"]])
        self.hi = np.array([lk["range"][1] for s in ("left", "right") for lk in self.chain[s]["links"]])
        by = {j["name"]: j for j in robot_spec["joints"]}
        self.vmax = np.array([by[lk["joint"]]["speed_rad_s"] for s in ("left", "right")
                              for lk in self.chain[s]["links"]])
        w = robot_spec["walking"]
        self.v_fwd, self.v_side, self.w_max = w["vx_max_m_s"], w["vy_max_m_s"], w["wz_max_rad_s"]
        self.acc, self.vy_gain, self.v_min = w["accel_m_s2"], w["vy_gain"], w["min_speed_m_s"]
        self.w_min = w["min_turn_rad_s"]
        self.mats = {s: [(np.array(lk["pos"]), quat_mat(lk["quat"]), np.array(lk["axis"]))
                         for lk in self.chain[s]["links"]] for s in ("left", "right")}
        self.palm = {s: np.array(self.chain[s]["tool_pos"]) for s in ("left", "right")}
        self.tool_R = {s: np.array(self.chain[s]["tool_rot"]) for s in ("left", "right")}
        self.keep_out = [np.array(b, float) for b in robot_spec["keep_out"].values()]

    def fk(self, torso_p, torso_R, side: str, q):
        """(palm centre, palm normal, joint origins, joint axes) of one arm, all in the world."""
        p, R = np.asarray(torso_p, float), np.asarray(torso_R, float)
        origins, axes = np.empty((7, 3)), np.empty((7, 3))
        for k, ((pos, rot, ax), t) in enumerate(zip(self.mats[side], q)):
            p = p + R @ pos
            R = R @ rot
            origins[k], axes[k] = p, R @ ax
            R = R @ axis_mat(ax, t)
        return p + R @ self.palm[side], (R @ self.tool_R[side])[:, 0], origins, axes

    def reach_ok(self, torso_p, torso_R, side: str, p) -> bool:
        """A quick screen: p within the tool's reach from the arm's first joint (sampled once per Body)."""
        if not hasattr(self, "_reach"):
            g = np.random.default_rng(0)
            self._reach = {}
            for sd in ("left", "right"):
                j = 0 if sd == "left" else 7
                ds = [np.linalg.norm(c - o[0]) for c, _, o, _ in
                      (self.fk(np.zeros(3), np.eye(3), sd, q) for q in g.uniform(self.lo[j:j + 7], self.hi[j:j + 7],
                                                                               (3000, 7)))]
                self._reach[sd] = (min(ds) - 0.05, max(ds) + 0.03)
        o = np.asarray(torso_p, float) + np.asarray(torso_R, float) @ self.mats[side][0][0]
        d = float(np.linalg.norm(np.asarray(p, float) - o))
        lo, hi = self._reach[side]
        return lo <= d <= hi

    def iks(self, torso_p, torso_R, side: str, p, n, seed, iters=40, loose=False, starts=None):
        """The 7 angles that put the palm's centre at p with a face along n (either face; 1 mm, 0.6 deg; loose: the
        nearest within LOOSE), one posture after another: Levenberg-Marquardt within the ranges from the seed (its
        solutions nearest the seed first), then from the postures of POSTURES."""
        j = 0 if side == "left" else 7
        lo, hi = self.lo[j:j + 7] + MARGIN, self.hi[j:j + 7] - MARGIN
        seed = np.clip(np.asarray(seed, float), lo, hi)
        p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
        mirror = self.mirror(side)
        for start in [seed] + [np.clip(np.array(q) * mirror, lo, hi) for q in POSTURES[:starts]]:
            got = [self._solve(torso_p, torso_R, side, p, face * n, start, lo, hi, iters, loose)
                   for face in (1.0, -1.0)]
            yield from sorted((q for q in got if q is not None), key=lambda q: float(np.linalg.norm(q - seed)))

    def ik(self, torso_p, torso_R, side: str, p, n, seed, iters=40, loose=False):
        """The first of iks (the posture nearest the seed), or None when no posture reaches it."""
        return next(self.iks(torso_p, torso_R, side, p, n, seed, iters, loose), None)

    def clear(self, side: str, q) -> bool:
        """The arm at angles q out of the trunk, pelvis and thighs (/spec robot keep_out, KEEP_CLEAR; the robot
        standing): a quick screen of the IK's postures (the preview checks the self-collision itself)."""
        c, _, o, _ = self.fk(np.zeros(3), np.eye(3), side, q)
        points = ((o[0] + o[3]) / 2, o[3], (o[3] + o[4]) / 2, o[4], c)
        if not hasattr(self, "_boxes"):
            self._boxes = np.array(self.keep_out, float)                  # (B, 3, 2)
            self._clear_r = np.array(KEEP_CLEAR[:5], float)
        X = np.array(points)                                               # all boxes x points at once (a screen:
        out = np.maximum(self._boxes[:, None, :, 0] - X, X - self._boxes[:, None, :, 1])   # far from the margin it
        pos = np.maximum(out, 0.0)                                         # decides; near it, box_out decides)
        d = np.where((out > 0).any(-1), np.sqrt((pos * pos).sum(-1)), out.max(-1))
        gap = d - self._clear_r
        if (gap < -1e-9).any():
            return False
        if (gap > 1e-9).all():
            return True
        return all(box_out(b, x) >= r for b in self.keep_out for x, r in zip(points, KEEP_CLEAR))

    @staticmethod
    def mirror(side: str):
        """The signs that turn a left arm's angles into the right arm's (roll and yaw axes flip)."""
        r = 1 if side == "left" else -1
        return np.array([1, r, r, 1, r, 1, r])

    def _solve(self, torso_p, torso_R, side, p, m, q, lo, hi, iters, loose=False):
        """Levenberg-Marquardt from q; the redundant motion (the null space of the task) drifts towards READY, so
        that among the solutions it ends in a natural posture, away from the joints' limits. loose: where it ends if
        within LOOSE."""
        mid = np.clip(np.array(READY) * self.mirror(side), lo, hi)

        def err(q):
            c, nn, org, axs = self.fk(torso_p, torso_R, side, q)
            return np.concatenate([p - c, 0.3 * (m - nn)]), c, nn, org, axs
        e, c, nn, org, axs = err(q)
        lam = 1e-3
        for _ in range(iters):
            if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 0.003:
                return q
            J = np.vstack([np.cross(axs, c - org).T, 0.3 * np.cross(axs, nn).T])
            Jp = J.T @ np.linalg.inv(J @ J.T + lam * np.eye(6))
            q1 = np.clip(q + Jp @ e + (np.eye(7) - Jp @ J) @ (COMFORT * (mid - q)), lo, hi)
            got = err(q1)
            if got[0] @ got[0] < e @ e:
                q, (e, c, nn, org, axs), lam = q1, got, max(lam / 3, 1e-6)
            else:
                lam *= 4
                if lam > 10:
                    break
        return q if loose and np.linalg.norm(e[:3]) < LOOSE[0] and np.linalg.norm(e[3:]) < LOOSE[1] else None


READY = (-0.7, 0.3, 0.0, 1.2, 0.0, 0.0, 0.0)          # the left arm's preferred posture: forward, out, nearly straight
POSTURES = ([-0.5, 0.3, 0.0, -0.4, 0.0, 0.0, 0.0],      # racket up in front (the G1 pilot's ready posture)
            [-2.4, 0.3, 0.0, -0.3, 0.0, 0.0, 0.0],      # racket overhead
            [-0.4, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],       # arm out to the side
            [-0.8, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0],       # racket low in front
            [-1.5, 0.2, 0.0, 1.5, 0.0, 0.0, 0.0],      # left arm forward (the right one mirrored)
            [-2.9, 0.2, 0.0, 1.5, 0.0, 0.0, 0.0],      # up
            [-0.7, 0.2, 0.0, 1.5, 0.0, 0.0, 0.0],      # forward and down (a bump)
            [-2.2, 0.3, 0.0, 0.3, 0.0, -1.2, 0.0])     # up, elbow bent, hand back (a set)


# ------------------------------------------------------------------------------------------------ channels
def trunk_at(state, t_rel: float, walk, vy_gain: float):
    """Where the robot stands and faces (x, y, yaw) and its trunk's height (z) at t_rel s from now: its velocity (in
    its own frame) follows the walking rows from
    now, a sideways command at vy_gain of its speed, each axis lagging behind its command (LAG: forward, backward,
    sideways); without rows it slows down to a stop."""
    x, y, yaw = state["x"], state["y"], state["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    bx, by = c * state["vx"] + s * state["vy"], -s * state["vx"] + c * state["vy"]
    n = int(round(t_rel * RATE))
    for k in range(n):
        r = walk[k] if walk and k < len(walk) else [0.0, 0.0, 0.0]
        bx += (r[0] - bx) / ((LAG[0] if r[0] > bx else LAG[1]) * RATE)
        by += (r[1] * vy_gain - by) / (LAG[2] * RATE)
        c, s = math.cos(yaw), math.sin(yaw)
        x, y, yaw = x + (c * bx - s * by) / RATE, y + (s * bx + c * by) / RATE, yaw + r[2] / RATE
    return [x, y, state["z"], yaw]


def torso_frame(state, root):
    """(position, rotation) of the trunk at `root` (x, y, z, yaw: where the robot stands and faces, the trunk's
    height), its roll, pitch and waist turn (the waist's yaw joint) as now."""
    return np.array(root[:3], float), rpy_mat(state["roll"], state["pitch"], root[3] + state["joints"][WAIST_YAW])


def hit(body: Body, state, arms_now, t_rel: float, arm: str, p, n, vel, walk=None, loose=False,
        trunk=None, seed=None, clear=True, skip=0):
    """Arm rows (14 targets each): from arms_now (moving at state's arm_target_rates; they brake to a hold until
    SWING s before the stroke) a smooth swing into the stroke, which passes the palm's centre through p at t_rel
    with its normal along n, moving at `speed` along n (world; the trunk's walking included): one IK solve at the
    contact, then for CRUISE s on each side the joints move at the constant rates that give the head the velocity vel
    (least-norm, the wrists the least: the arm swings through, so a contact a few ms early or late meets nearly the
    same palm at nearly the same speed); then the arms slow down to rest. The trunk at the
    contact: predicted from the walk (trunk_at), or `trunk` (position, rotation, horizontal velocity of torso_link).
    The IK starts from the arms now, or from `seed` (the arms at the contact of the swing being planned again: the
    same posture); of its postures (CANDIDATES an arm, nearest first) the first whose swing keeps the arms out of the
    body (Body.clear; clear False: else the first swing, for a check of its own; skip: the one after that many such
    others). None (with the reason) if the IK fails (loose: beyond its loose tolerance), a joint's range or speed
    breaks or (clear) every swing goes into the body."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    p = np.asarray(p, float)
    sides = {"left": ["left"], "right": ["right"], "both": ["left", "right"]}[arm]
    if t_rel - CRUISE < (0.01 if loose else 0.05):                 # (a correction under way: up to the stroke)
        return None, "too soon"
    if trunk is None:
        root0 = trunk_at(state, t_rel, walk, body.vy_gain)
        trunk_v = (np.array(trunk_at(state, t_rel + 0.01, walk, body.vy_gain)[:2])
                   - trunk_at(state, t_rel - 0.01, walk, body.vy_gain)[:2]) / 0.02
        tp, tR = torso_frame(state, root0)
    else:
        tp, tR, trunk_v = (np.asarray(x, float) for x in trunk)
    heading = math.atan2(tR[1, 0], tR[0, 0])
    lateral = np.cross([0.0, 0.0, 1.0], n) if abs(n[2]) < 0.95 else rot_z(heading) @ [0.0, 1.0, 0.0]
    lateral /= np.linalg.norm(lateral)
    if lateral @ (rot_z(heading) @ [0.0, 1.0, 0.0]) < 0:           # + = the robot's left
        lateral = -lateral
    q0 = np.asarray(arms_now, float)
    start = q0 if seed is None else np.asarray(seed, float)
    off = {s: (BOTH if s == "left" else -BOTH) * lateral if len(sides) == 2 else 0.0 for s in sides}
    postures = {s: body.iks(tp, tR, s, p + off[s], n, start[SIDE[s]], loose=loose) for s in sides}
    found = {s: [] for s in sides}

    def posture(s, k):                                   # side s's k-th IK posture, or None
        while len(found[s]) <= k and (q := next(postures[s], None)) is not None:
            found[s].append(q)
        return found[s][k] if k < len(found[s]) else None

    why, first = "the palm cannot be there with that normal (reach, or the joints' ranges)", None
    for ks in sorted(itertools.product(range(CANDIDATES), repeat=len(sides)), key=sum):
        qs = [posture(s, k) for s, k in zip(sides, ks)]
        if any(q is None for q in qs):
            continue
        q_c, qd = q0.copy(), np.zeros(ARMS)
        for s, q in zip(sides, qs):
            c, _, org, axs = body.fk(tp, tR, s, q)
            J = np.cross(axs, c - org).T                     # the palm centre's velocity per joint rate
            Wi = np.diag(1 / WRIST_COST)
            v = np.asarray(vel, float) - np.array([*trunk_v, 0.0])
            q_c[SIDE[s]], qd[SIDE[s]] = q, Wi @ J.T @ np.linalg.solve(J @ Wi @ J.T, v)
        for ahead, out in PATHS:                         # the plain swing, else the shoulder's pitch first, ...
            rows, why = swing_rows(body, state, q0, t_rel, q_c, qd, ahead, out)
            if rows is not None and all(body.clear(s, r[SIDE[s]]) for r in rows[::3] + rows[-1:] for s in sides):
                if not skip:
                    return rows, None
                skip -= 1
            first = first or rows
            why = why or "the arm would go into the body"
    return (first, None) if first and not clear else (None, why)


def swing_rows(body: Body, state, q0, t_rel: float, q_c, qd, ahead=None, out=0.0):
    """hit's rows from q0 (moving at state's arm_target_rates) through the stroke (q_c at t_rel, rates qd), or None
    with the reason (a joint's range or speed broken); ahead: the share of its way each joint has gone half-way
    through the swing (AHEAD), the shoulders' roll then `out` rad further out (OUT), else one cubic. ahead a number
    T_acc (G1 badminton: fast strokes): a backswing, the arms brought to rest at q_b = the stroke's start - qd T_acc / 2
    (+ out OUT) by a cubic, then accelerated uniformly from there into the stroke over T_acc (one cubic from rest to
    qd that is exactly uniform when out is 0), so that a fast stroke does not wind up through the body as one cubic
    from the hold would (its backward overshoot grows with qd x SWING); the follow-through brakes within the joint
    speeds' share BRAKE_ACC of a second."""
    if (np.abs(qd) > 0.8 * body.vmax).any():
        return None, "the stroke would exceed a joint's speed"
    k_a, k_b = int(math.ceil((t_rel - CRUISE) * RATE)), int(math.floor((t_rel + CRUISE) * RATE))
    stroke = {k: q_c + qd * (k / RATE - t_rel) for k in range(k_a, k_b + 1)}
    if any((q < body.lo).any() or (q > body.hi).any() for q in stroke.values()):
        return None, "the stroke would leave a joint's range"
    T = k_a / RATE
    stop = max(BRAKE, float(np.max(np.abs(qd) / (BRAKE_ACC * body.vmax))))
    v0 = np.asarray(state.get("arm_target_rates") or np.zeros(ARMS), float)
    t0 = max(0.0, T - SWING)                                             # the swing starts here
    Ts, qh, vh = T - t0, q0 + v0 * t0 / 2, (v0 if t0 == 0 else np.zeros(ARMS))
    knots = [(t0, qh, vh), (T, stroke[k_a], qd)]                         # (time, targets, rates) of the swing
    if isinstance(ahead, float):                                         # the backswing: rest at q_b, then uniform
        t_acc = min(float(ahead), Ts - 0.1)
        if t_acc < 0.08:
            return None, "no time for the backswing"
        q_b = stroke[k_a] - qd * t_acc / 2 + out * OUT
        if (q_b < body.lo).any() or (q_b > body.hi).any():
            return None, "the backswing would leave a joint's range"
        knots.insert(1, (T - t_acc, q_b, np.zeros(ARMS)))
    elif ahead is not None:                                              # half-way: ahead's share of the way
        knots.insert(1, (t0 + Ts / 2, qh + ahead * (stroke[k_a] - qh) + out * OUT, (stroke[k_a] - qh) / Ts))
    rows = []
    for k in range(1, min(HORIZON, k_b + int(stop * RATE) + 2)):
        t = k / RATE
        if t < t0:                                         # braking from v0 to a hold at qh
            q = q0 + v0 * (t - t * t / (2 * t0))
        elif k < k_a:                                      # cubic Hermite from knot to knot
            (ta, a, va), (tb, b, vb) = next((x, y) for x, y in zip(knots, knots[1:]) if t < y[0])
            h = tb - ta
            s_ = (t - ta) / h
            h00, h10, h01, h11 = 2 * s_**3 - 3 * s_**2 + 1, s_**3 - 2 * s_**2 + s_, -2 * s_**3 + 3 * s_**2, s_**3 - s_**2
            q = h00 * a + h10 * h * va + h01 * b + h11 * h * vb
        elif k <= k_b:
            q = stroke[k]
        else:
            tau = min(t - k_b / RATE, stop)
            q = stroke[k_b] + qd * (tau - tau * tau / (2 * stop))
        rows.append(np.clip(q, body.lo, body.hi))
    if any((np.abs(b - a) * RATE > body.vmax).any() for a, b in zip([q0] + rows, rows)):
        return None, "the swing would exceed a joint's speed"
    return rows, None


# ------------------------------------------------------------------------------------------------ intents -> rows
def channels(store: dict, world, i) -> dict:
    """Robot i's channels in `store` (robot -> (placement, channels)): empty again once the world has placed the robot
    since they were set (a new rally, a stand-up: its plan is dropped)."""
    placed, ch = store.get(i, (None, {}))
    if placed != world.placed[i]:
        ch = {}
        store[i] = (world.placed[i], ch)
    return ch


def lower_intent(ch: dict, match, i, cmd, prepared=None):
    """Robot i's intent as the low-level command it lowers to: move -> walk_plan goal (the world walks it there,
    navigate.py), hit -> walk_plan of the arms from LEAD steps after the hit (k0; swing: planned from the robot then
    and previewed; `prepared`: swing's result for the step it was made at, else made now); its channel updated.
    (command, None), or (None, why) when the robot cannot do it."""
    body, k = match.body, match.k
    if cmd["type"] == "move":
        ch["walk"] = (k, walk_rows(match, i, cmd))
        return {"type": "walk_plan", "goal": [cmd["x"], cmd["y"], body.v_fwd], "face": cmd["yaw"],
                "hold_face": True}, None
    got = prepared or dict(swing(body, match.W, i, cmd, walk_of(ch, k)), k=k)
    if got["cmd"] is None:
        return None, got["why"]
    k0 = got["k"] + LEAD
    if k - k0 >= len(got["cmd"]["q"]):
        return None, "too late"
    ch["arms"] = (k0, got["cmd"]["q"])
    return dict(got["cmd"], k0=k0), None


def check(ch: dict, match, i, cmd) -> str | None:
    """Why robot i cannot do the intent, or None (the plan without its preview, the swing LEAD steps shorter); a
    move's walk goes into ch."""
    if cmd["type"] == "move":
        ch["walk"] = (match.k, walk_rows(match, i, cmd))
        return None
    st = match.W.robot_state(i)
    return hit(match.body, st, st["arm_targets"], cmd["in_s"] - LEAD / RATE, cmd["arm"], cmd["p"], cmd["n"],
               cmd["vel"], walk_of(ch, match.k), clear=False)[1]


def walk_rows(match, i, cmd) -> list:
    """The walking commands a move's goal will give robot i (navigate.rows: the navigator's prediction)."""
    nav = NV.Navigator(match.W.spec["walking"], cmd["x"], cmd["y"], None, cmd["yaw"], hold_face=True)
    return NV.rows(nav, match.W.robot_state(i), HORIZON)


def walk_of(ch: dict, k: int):
    w = ch.get("walk")
    return None if w is None else [list(r) for r in w[1][max(0, k - w[0]):]]


def swing(body: Body, world, i, cmd, walk=None) -> dict:
    """A hit's swing for robot i of `world`, LEAD steps from now on: planned (hit) from the robot as it will be then
    (world.ahead: the commands under way going on), previewed on a copy of the world (what the trunk does while the
    arms swing: FALCON's sway and turn, the walk under way) and planned again on the trunk it will have at the contact
    (the same posture: the IK from the first swing's), PREVIEW times, each new swing previewed too; then the best so
    far once more, for a target moved by the palm's error its preview found at the contact (a fast stroke's arms
    lag); of those whose arms meet the body no harder than SELF_FORCE and whose joints stay within their speeds
    (OVER_SPEED), the one whose palm at the contact is nearest the hit asked (contact). {cmd: its walk_plan of the arms
    (rows from LEAD steps on), why}."""
    st = world.ahead(i, LEAD)
    t_rel, arm, p, n, vel = cmd["in_s"] - LEAD / RATE, cmd["arm"], cmd["p"], cmd["n"], np.asarray(cmd["vel"], float)
    walk = None if walk is None else walk[LEAD:]
    k_c = int(round(cmd["in_s"] * RATE)) - LEAD
    n = np.asarray(n, float) / np.linalg.norm(n)

    def again(target, trunk):                            # the swing for target on that trunk, from the same posture
        for s in (seed, None):                           # (else from the arms now): (rows, why)
            got, why = hit(body, st, st["arm_targets"], t_rel, arm, *target, walk, loose=True, trunk=trunk, seed=s,
                           clear=False)
            if not why:
                break
        return got, why

    def look(rows, early=False):                         # its preview through the follow-through and HOLD_STEPS
        seen = world.preview(i, arms(body, st, rows), k_c, LEAD, len(rows) - k_c + HOLD_STEPS,   # after: (miss,
                             fail=(SELF_FORCE, OVER_SPEED), early=early)  # rows, the palm's error, the trunk), the miss
        if seen["tool"] is None:                         # inf if it hits the body or a joint goes too fast (a failed
            return (math.inf, rows, None, None)          # preview stops there: fail; early: before the contact too)
        miss, err = contact(seen, arm, p, n, vel)
        return (miss if fits(seen) else math.inf, rows, err, seen["trunk"])

    _t0 = time.perf_counter()
    tries = None                                         # try 0 here (it mostly fits); if it does not, tries 1..
    for k in range(TRIES):                               # in the pool's processes at once, taken in order as serial
        if k == 1 and POOL is not None:
            snap = world.snapshot()
            tries = [None] + [POOL.submit(_try, snap, i, st, t_rel, arm, p, n, vel, walk, kk, k_c, kk < TRIES - 1)
                              for kk in range(1, TRIES)]
        if tries is not None and k > 0:                  # the first swing (of its postures and paths) the body lets
            why, rows, got = tries[k].result()
        else:
            rows, why = hit(body, st, st["arm_targets"], t_rel, arm, p, n, vel, walk, clear=k > 0, skip=k)   # through
        if why:
            break
        best = last = got if tries is not None and k > 0 else look(rows, early=k < TRIES - 1)   # (a failed swing
        #                                                  is dropped: stop it as it fails; the last one's trunk is
        seed = rows[k_c - 1]                             # planned on below) its arms at the contact: the posture
        if best[0] < math.inf:                           # planned again below
            break
    if tries is not None:
        for f in tries[k + 1:]:
            f.cancel()
    if why:
        return {"cmd": None, "why": why if k == 0 else "the arm would hit the body or a joint past its speed"}
    PHASES["tries_s"] += time.perf_counter() - _t0
    PHASES["tries_n"] += k + 1
    PHASES["calls"] += 1
    _t1 = time.perf_counter()
    for _ in range(PREVIEW):                             # again on the trunk the last preview had at the contact
        rows, why = again((p, n, vel), last[3])
        if why:
            break
        last = look(rows)
        best = min(best, last, key=lambda x: x[0])
    # (G1 badminton, phase 2) the correction iterated: the preview is exact (the same world, bit for bit), so the
    # target is moved by the error the last preview found at the contact, accumulated, until the racket state is
    # within CONVERGED of the hit asked or CORRECT rounds are spent; each from the trunk of the last preview. (The earlier
    # plan.py made one such correction from the best swing; with a 0.54 m racket the head's errors after it were up to
    # 9 cm and 15 % of the speed.)
    tgt_p, tgt_n, tgt_v = np.asarray(p, float), n.copy(), vel.copy()
    cur = best
    for _ in range(CORRECT if best[0] < math.inf else 0):
        e_p, e_n, e_v = cur[2]
        if np.linalg.norm(e_p) < CONVERGED[0] and np.linalg.norm(e_n) < CONVERGED[1] and \
                np.linalg.norm(e_v) < CONVERGED[2] * max(float(np.linalg.norm(vel)), 1.0):
            break
        tgt_p, tgt_v = tgt_p - e_p, tgt_v - e_v
        q = tgt_n - e_n
        tgt_n = q / np.linalg.norm(q)
        rows, why = again((tgt_p, tgt_n, tgt_v), cur[3])
        if why:
            break
        cur = look(rows)
        if cur[0] == math.inf:
            break
        best = min(best, cur, key=lambda x: x[0])
    PHASES["chain_s"] += time.perf_counter() - _t1
    if best[0] == math.inf:
        return {"cmd": None, "why": "the arm would hit the body or a joint past its speed"}
    return {"cmd": arms(body, st, best[1]), "why": None, "miss": best[0], "err": best[2]}


# ---------------------------------------------------------------------------------------------- the tries' pool
POOL = None                                      # start_pool(n): the first swing's tries (independent of one another)
_PW = {}                                         # previewed in parallel; the same results as serial (the same order)


def start_pool(n: int):
    """A pool of n planning processes (started now, each with its World: never at a decision), or none for n < 1."""
    global POOL
    if POOL is None and n > 0:
        import concurrent.futures as cf
        import multiprocessing as mp
        POOL = cf.ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"))
        for f in [POOL.submit(_warm_try) for _ in range(n)]:
            f.result()
    return POOL


def _warm_try():
    _try_world()
    time.sleep(0.2)                              # (hold the process: the next warm-up starts another)
    return True


def _try_world():
    if "w" not in _PW:
        import match as M
        spec = M.robot_spec()
        _PW["w"], _PW["body"] = world.World(spec), Body(spec)
    return _PW["w"], _PW["body"]


def _try(snap, i, st, t_rel, arm, p, n, vel, walk, k, k_c, early):
    """Try k of swing's first loop in a pool process: (why, rows, its look) exactly as swing computes them."""
    w, body = _try_world()
    w.restore(snap)
    rows, why = hit(body, st, st["arm_targets"], t_rel, arm, p, n, vel, walk, clear=k > 0, skip=k)
    if why:
        return why, None, None
    seen = w.preview(i, arms(body, st, rows), k_c, LEAD, len(rows) - k_c + HOLD_STEPS,
                     fail=(SELF_FORCE, OVER_SPEED), early=early)
    if seen["tool"] is None:
        return None, rows, (math.inf, rows, None, None)
    miss, err = contact(seen, arm, p, n, vel)
    return None, rows, (miss if fits(seen) else math.inf, rows, err, seen["trunk"])


def contact(seen: dict, arm: str, p, n, vel) -> tuple:
    """A swing's preview at the contact against the hit asked: (its miss, the largest error as a share of the hit
    contract's tolerance; the head's error: centre, normal, velocity)."""
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    got = [seen["tool"]]
    c = np.mean([g[0] for g in got], axis=0)
    nn = np.mean([g[1] if g[1] @ n >= 0 else -g[1] for g in got], axis=0)
    nn /= np.linalg.norm(nn)
    vel = np.asarray(vel, float)
    v = np.mean([g[2] for g in got], axis=0)
    m = {"pos_err_m": float(np.linalg.norm(c - p)), "normal_err_deg": math.degrees(math.acos(min(1.0, nn @ n))),
         "speed_err_mps": float(np.linalg.norm(v - vel)), "speed": float(np.linalg.norm(vel))}
    miss = max(abs(m[t.metric]) / (t.limit + (t.rel * m[t.rel_to] if t.rel_to else 0.0)) for t in HIT.tolerances)
    return miss, (c - p, nn - n, v - vel)


def fits(seen: dict) -> bool:
    """A swing's preview met the body no harder than SELF_FORCE and kept the joints within their speeds."""
    return seen["self_force"] <= SELF_FORCE and seen["over_speed"] <= OVER_SPEED and not seen.get("fallen")


def arms(body: Body, state, rows) -> dict:
    """The swing's rows as the walk_plan of the arms (world.arm_plan: each row held for its step, its speed fed
    forward)."""
    c = world.arm_plan(state["arm_targets"], rows, body.vmax)
    return {**c, "type": "walk_plan", "q": c["q"].round(4).tolist(), "qd": c["qd"].round(4).tolist()}
