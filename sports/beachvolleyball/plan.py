"""The high level of beach volleyball (layers 2-4 of the control chain, done for the player): intents become the
low-level commands they lower to (walk_plan, world.py). A robot has two channels, each changed by its own intent:
  walk  move(x, y, yaw) -> walk_plan goal: the world walks the robot there (navigate.py: the walking policy's speed,
        acceleration and lag), turning to face yaw meanwhile, then standing
  arms  toss(height) -> walk_plan of the arms: the right palm, the ball resting on it, up and braking (the
        ball leaves it physically: world.py carry)
        hit(t, arm, p, n, speed) -> walk_plan of the arms: the palm(s) at point p with normal n moving at `speed`
        along n at time t (IK on the arm chain of /spec robot), from where the arms are now; then they slow down to
        rest. Only the normal speed acts on the ball (frictionless palms). Bumping and setting use both palms (arm
        "both": p between them). The swing starts LEAD control steps after the hit (its walk_plan's k0: the platform
        plans it meanwhile). The trunk sways and turns while the arms swing (FALCON's reaction), so the swing is
        previewed on a copy of the world and planned again on the trunk it will have (swing): one open-loop plan.
Pure kinematics of the arm chain in /spec (numpy), so the reference player can carry a copy.
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np

import navigate as NV
import world
from navigate import LAG, RATE
from skill_api import HIT
from strokes import COLS, FACE

TOL = {t.metric: t for t in HIT.tolerances}           # the hit contract's tolerances by metric
TOLS = (TOL["pos_err_m"].limit, TOL["normal_err_deg"].limit, TOL["speed_err_mps"].limit, TOL["speed_err_mps"].rel)

HORIZON = 300                                    # rows (3 s)
WAIST_YAW = 12                           # the waist's yaw joint (/spec robot joints order)
WALK, ARMS = 3, 14
CRUISE = 0.025                                   # s of straight stroke on each side of the contact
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
PATHS = ((None, 0.0), (AHEAD, 0.0), (AHEAD, 0.35))  # (half-way shares, the shoulders' roll out then, rad): plain,
                                                 # the shoulder's pitch first, and so with the elbow out (clear
                                                 # of the trunk and the hip)
SIDE = {"left": slice(0, 7), "right": slice(7, 14)}
SWING = 0.7                                      # s: the arms swing into the stroke over at most this; before, they
                                                 # brake to a hold (an early swing would upset the walk under way)
BOTH = 0.08                                      # m: each palm off the middle in a two-handed hit (the hands clear)
HOLD_STEPS = 30                                  # control steps a preview watches the arms held after the rows
TRIES = 6                                        # swings (postures, paths) previewed for one the body lets through
PREVIEW = 2                                      # rounds of a swing's preview on a copy of the world
SELF_FORCE = world.RB.B.decl["self_collision"]["warn_force_n"]   # N: no self-collision stronger in a swing's preview,
                                                 # to the end of its follow-through (the robot library's warning line:
                                                 # bodies/selfcollision.py, a 10 ms mean normal force)
OVER_SPEED = 1.0                                 # the fastest a joint may move in a swing's preview, as a share of
                                                 # its speed limit (world.over_speed: FALCON's legs included)
LEAD = 20                                        # control steps from a hit to its swing (k0): the platform plans it
                                                 # meanwhile (up to 2 s of wall time, 0.2 s of the world's at the
                                                 # realtime slowdown of 10); the same swing however long that took
WRIST_COST = np.array([1.0, 1.0, 1.0, 1.0, 6.0, 6.0, 6.0])   # how much less the wrists move in a stroke
MARGIN = 0.05                                    # rad: the IK keeps this far inside each joint's range
COMFORT = 0.2                                    # the IK's drift towards READY in the null space (per step)
LOOSE = (0.03, 0.03)                             # the IK's loose tolerance (m, 0.3 x normal): about 3 cm, 6 deg
TOSS_ACCEL, TOSS_BRAKE = 5.0 * 9.81, 8.0 * 9.81  # m/s2: a toss's palm speeds up straight up at TOSS_ACCEL, then brakes
                                                 # at TOSS_BRAKE (faster than gravity: the ball leaves it)
TOSS_SIDE = "left"                               # the server holds and tosses the ball with its left palm (world.py
                                                 # SERVE_PALM) while its right arm winds up to strike, as players do
TOSS_BACK = 0.2                                  # s: then the arm goes down and out to TOSS_CLEAR (out of the ball's
TOSS_CLEAR = [0.2, 0.5, 0.0, 1.28, 0.0, 0.0, 0.0]   # way and of the right arm's stroke): the left arm's angles
TOSS_GAIN = np.array([1.0, 1.0, 1.0])            # about how much further the released ball is at the contact per m/s
                                                 # more of a service's toss command per s (serve_rows; toss_step)
TOSS_TRIES = 4                                   # previews of a toss (the ball on the palm): the palm's velocity at the
                                                 # release corrected by the ball's (the servos lag, the palm turns)
TOSS_STEP = 0.5                                  # each correction: this share of the miss (2 ms physics, revision 22:
                                                 # the ball's speed changes up to ~3x the command's, as the hops on the
                                                 # palm come and go: the full step overshot, 0.3-0.8 m tosses of 9
                                                 # starts off by 8 % on average and up to 37 %; half the step 1.6 % and
                                                 # 4.8 %, 1 ms with the full step 2.6 % and 8.9 %)
SWING_MAX = 5.0                                  # m/s: a faster hit is a stroke of the library (strokes.py)
STROKE_SHARE = 0.4                               # a stroke's windup within this share of the joints' speed limits (a
                                                 # faster one shakes the robot off its stance)
HOLD_MIN = 10                                    # control steps a stroke holds its windup at least (the arm settles)
STROKE_TRIES = 3                                 # strokes (nearest first) previewed for a hit; each timed again once
BLOCK_SPEED = 0.3                                # m/s: a slower hit of one palm by a robot without the ball is a block
ELBOW_STRAIGHT = 1.394                           # rad: the elbow of the longest arm (shoulder to wrist 0.292 m)
BLOCK_EARLY = 0.4                                # s: the arm is in its block posture this long before the contact
BLOCK_SHARE = 0.2                                # its move within this share of the joints' speeds (a fast swing of a
                                                 # straight arm turns the robot on its feet, its palm off the ball)
BLOCK_YAW = (20.0, 0.5, 2.5)                     # the blocking wrist's yaw: kp, kd and the torque (N m) that presses it
                                                 # onto its stop (FALCON's wrist residual, at most 0.05 rad x kp, cannot
                                                 # lift it off)
AZ_REL = math.radians(30.0)                      # rad: a block's arm this far outwards of the robot's heading
BLOCK_HEEL = 0.04                                # m: a block meets the ball this far from its palm's centre towards
                                                 # the wrist (the heel: an effective mass of 3.6-11 kg over +-2.5 cm
                                                 # about it, the centre's 3-8, the corners' 1.6-2.5)
BLOCK_REACH = 5.0                                # the weight of the palm's distance (m) from where it is wanted in a
                                                 # block's posture, against its arm's direction (1 cm ~ 3 deg)
BLOCK_SEEDS = ([-0.3, 0.2, 0.0, 1.4, 0.0, 0.0, 0.0], [-1.5, 0.3, 0.0, 1.4, 0.0, 0.0, 0.0],   # the left arm forward
               [-2.6, 0.3, 0.0, 1.4, 0.0, 0.0, 0.0], [-0.8, 1.0, 0.0, 1.4, 0.0, 0.0, 0.0])   # and low, forward, up,
                                                 # out (the right arm mirrored): the block posture's starts
PUSH = (0.1, 0.03, 0.02)                         # m: an active block's palm along its normal (block_push): its run-up
                                                 # to the contact (from rest, speeding up evenly), its follow-through
                                                 # (slowing evenly to rest) and then still this far short of the
                                                 # straight arm (it cannot push on past it)
PUSH_SHORT = PUSH[1] + PUSH[2]                   # m: so its palm meets the ball this far short of the straight arm
                                                 # (block_plan, block_meet, block_miss: swing)
PUSH_SHARE = 0.9                                 # its joints within this share of their speeds (else the still block)
PUSH_ROLL = 0.15                                 # rad: its shoulder's roll at least this far outwards (push_arm: the
                                                 # roll link touches the trunk near 0 with the arm raised, pitch -1.7:
                                                 # 2 of 36 audited matches; 0.15 leaves it 8 mm clear)
PUSH_GAIN = 0.65                                 # the palm's speed at the contact in a preview per m/s of its rows'
PUSH_REACH = 10.0                                # the weight of its palm's distance (m) from the line against its
                                                 # face's direction (push_arm: 1 cm ~ 6 deg)
PUSH_BEND = 0.6                                  # rad: its IK starts from the straight arm's elbow bent this far (the
                                                 # straight arm is the longest: the shorter one on the bending side)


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
        self.palm = {s: np.array(self.chain[s]["palm_pos"]) for s in ("left", "right")}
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
        return p + R @ self.palm[side], R[:, 1], origins, axes

    def iks(self, torso_p, torso_R, side: str, p, n, seed, iters=40, loose=False):
        """The 7 angles that put the palm's centre at p with a face along n (either face; 1 mm, 0.6 deg; loose: the
        nearest within LOOSE), one posture after another: Levenberg-Marquardt within the ranges from the seed (its
        solutions nearest the seed first), then from the postures of POSTURES."""
        j = 0 if side == "left" else 7
        lo, hi = self.lo[j:j + 7] + MARGIN, self.hi[j:j + 7] - MARGIN
        seed = np.clip(np.asarray(seed, float), lo, hi)
        p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
        mirror = self.mirror(side)
        for start in [seed] + [np.clip(np.array(q) * mirror, lo, hi) for q in POSTURES]:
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
POSTURES = ([-1.5, 0.2, 0.0, 1.5, 0.0, 0.0, 0.0],      # left arm forward (the right one mirrored)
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


def hit(body: Body, state, arms_now, t_rel: float, arm: str, p, n, speed: float, walk=None, loose=False,
        trunk=None, seed=None, clear=True, skip=0):
    """Arm rows (14 targets each): from arms_now (moving at state's arm_target_rates; they brake to a hold until
    SWING s before the stroke) a smooth swing into the stroke, which passes the palm's centre through p at t_rel
    with its normal along n, moving at `speed` along n (world; the trunk's walking included): one IK solve at the
    contact, then for CRUISE s on each side the joints move at the constant rates that give the palm that velocity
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
            v = speed * n - np.array([*trunk_v, 0.0])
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


def toss_release(height: float) -> tuple[float, float]:
    """A toss of `height`: (how far above where it rested, how long after the toss's rows start) the ball leaves the
    palm, at sqrt(2 g height) straight up (as planned: the servos lag a little)."""
    v0 = math.sqrt(2 * 9.81 * height)
    return v0 * v0 / (2 * TOSS_ACCEL), v0 / TOSS_ACCEL


def follow(body: Body, torso_p, torso_R, side: str, q, p, n):
    """The arm's angles nearest q that put its palm's centre at p facing up along n (1 mm, 0.6 deg): damped least
    squares from q without Body.ik's drift towards READY, so that a path of nearby targets is a smooth one; None when
    it does not get there within the joints' ranges."""
    j = 0 if side == "left" else 7
    lo, hi = body.lo[j:j + 7] + MARGIN, body.hi[j:j + 7] - MARGIN
    q, p, n = np.asarray(q, float), np.asarray(p, float), np.asarray(n, float)
    for _ in range(10):
        c, nn, org, axs = body.fk(torso_p, torso_R, side, q)
        m = n if nn @ n >= 0 else -n                     # (the palm's face nearer n)
        e = np.concatenate([p - c, 0.3 * (m - nn)])
        if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 0.003:
            return q
        J = np.vstack([np.cross(axs, c - org).T, 0.3 * np.cross(axs, nn).T])
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), lo, hi)
    return None


def toss(body: Body, state, arms_now, height: float, v_cmd=None):
    """A toss's arm rows (14 targets each): the left palm (TOSS_SIDE), facing up with the ball resting on it, from where
    it is along v_cmd (default: straight up at sqrt(2 g height), the speed that would lift the ball `height` m without
    drag), speeding up at TOSS_ACCEL to |v_cmd|, then braking at TOSS_BRAKE to a stop (the ball leaves it there:
    toss_release), then the arm down and out to TOSS_CLEAR in TOSS_BACK s (a half cosine); the right arm held where it
    is sent now. (rows, None), or (None, why)."""
    tp, tR = torso_frame(state, [state["x"], state["y"], state["z"], state["yaw"]])
    s_ = SIDE[TOSS_SIDE]
    q0 = np.asarray(arms_now, float)
    q = q0.copy()
    c = body.fk(tp, tR, TOSS_SIDE, q[s_])[0]
    v_cmd = np.array([0.0, 0.0, math.sqrt(2 * 9.81 * height)]) if v_cmd is None else np.asarray(v_cmd, float)
    v0 = float(np.linalg.norm(v_cmd))
    u = v_cmd / v0
    t_a, t_b = v0 / TOSS_ACCEL, v0 / TOSS_BRAKE
    rows = []
    for k in range(1, int(math.ceil((t_a + t_b) * RATE)) + 1):
        t = k / RATE
        s = min(max(0.0, t - t_a), t_b)
        z = 0.5 * TOSS_ACCEL * min(t, t_a) ** 2 + v0 * s - 0.5 * TOSS_BRAKE * s * s
        r = follow(body, tp, tR, TOSS_SIDE, q[s_], c + u * z, [0.0, 0.0, 1.0])
        if r is None:
            return None, "the palm cannot rise that far facing up"
        q[s_] = r
        rows.append(q.copy())
    top, end, n = q.copy(), q0.copy(), int(math.ceil(TOSS_BACK * RATE))
    end[s_] = TOSS_CLEAR
    rows += [end + (top - end) * 0.5 * (1.0 + math.cos(math.pi * k / n)) for k in range(1, n + 1)]
    if any((np.abs(b - a) * RATE > body.vmax).any() for a, b in zip([np.asarray(arms_now, float)] + rows, rows)):
        return None, "the toss would exceed a joint's speed"
    return rows, None



def serve_rows(lib, body: Body, state, arms_now, params, n_w: int, n_h: int, k_toss: int, v_toss, vmax, shift=0.0):
    """A two-hand service's arm rows from the next control step (lib.rows' Q, QD, lib the stroke library strokes.py:
    14 targets and rates each): the right arm's stroke (params, a windup of n_w steps, held n_h, its ramps `shift` s
    later) and meanwhile, from step k_toss, the left arm's toss along v_toss (toss: the world's frame, then down and out
    to TOSS_CLEAR), its rates its rows' slopes; the left arm held until then. (Q, QD, None) or (None, None, why)."""
    Q, QD = lib.rows(params, arms_now, "right", n_w, n_h, shift, vmax)
    got, why = toss(body, state, arms_now, 0.0, v_toss)
    if why:
        return None, None, why
    L = SIDE[TOSS_SIDE]
    left = np.array([np.asarray(arms_now, float)[L]] * k_toss + [r[L] for r in got])
    n = max(len(Q), len(left))
    Q, QD = np.vstack([Q, np.tile(Q[-1], (n - len(Q), 1))]), np.vstack([QD, np.zeros((n - len(QD), ARMS))])
    Q[:, L] = np.vstack([left, np.tile(left[-1], (n - len(left), 1))])[:n]
    QD[:, L] = np.diff(np.vstack([np.asarray(arms_now, float)[L], Q[:, L]]), axis=0) * RATE
    return Q, QD, None


def toss_step(tries, t: float):
    """A service's next toss velocity (serve_rows' v_toss) from its tries [(v_toss, its miss: where the ball should be
    at the contact less where the released ball's flight has it then)], t s from the release to the contact: per axis
    the last miss over the secant of the last two tries (how much further the ball is per m/s more: 0.3-3 t), at
    first over TOSS_GAIN t."""
    v, miss = (np.asarray(x, float) for x in tries[-1])
    g = TOSS_GAIN * t
    if len(tries) > 1:
        dv, dm = v - np.asarray(tries[-2][0], float), np.asarray(tries[-2][1], float) - miss
        g = np.where(np.abs(dv) > 1e-4, np.clip(dm / np.where(np.abs(dv) > 1e-4, dv, 1.0), 0.3 * t, 3.0 * t), g)
    return v + miss / g


def serve_gains(arb):
    """(kp, kd) of a service's arm rows (serve_rows) on the arbiter: the left arm's toss at the arm plan's gains (as
    toss_of previews it), the right arm's stroke at the body's servo gains (as the library measured it)."""
    kp, kd = arb.servo_kp[world.ARM].copy(), arb.servo_kd[world.ARM].copy()
    kp[SIDE[TOSS_SIDE]], kd[SIDE[TOSS_SIDE]] = world.ARM_KP, world.ARM_KD
    return kp, kd

def style(world, i, cmd) -> str:
    """How the platform makes a hit: a block (a still palm of one arm, |speed| <= BLOCK_SPEED, by a robot not holding
    the ball: block), a stroke of the library (speed above SWING_MAX: stroke), else the IK swing (hit)."""
    if cmd["arm"] != "both" and abs(cmd["speed"]) <= BLOCK_SPEED and world.ball.held != i:
        return "block"
    return "stroke" if cmd["speed"] > SWING_MAX else "swing"


def contact_frame(body: Body, state, t_rel: float, walk, trunk):
    """(position, rotation, horizontal velocity) of the trunk at the contact, t_rel s on: predicted from the walk
    (trunk_at) or `trunk`."""
    if trunk is not None:
        return tuple(np.asarray(x, float) for x in trunk)
    root = trunk_at(state, t_rel, walk, body.vy_gain)
    v = (np.array(trunk_at(state, t_rel + 0.01, walk, body.vy_gain)[:2])
         - trunk_at(state, t_rel - 0.01, walk, body.vy_gain)[:2]) / 0.02
    return (*torso_frame(state, root), v)


def block_arm(body: Body, side: str, n, seed, p=None, iters: int = 60):
    """The arm angles of a block along unit n (the trunk's frame): the forearm along n, the palm's normal along n, the
    elbow straight, the wrist's yaw on its stop (the right arm's lower one, the left arm's upper one: the ball's
    impulse presses it in; impact.py then locks it: the palm's heel of 5-12 kg); with p (the palm's centre wanted, the
    trunk's frame) also its centre near p (BLOCK_REACH: the forearm a few degrees off n); Levenberg-Marquardt on the
    shoulder and the wrist's roll and pitch from seed, pulled a little towards it, at most `iters` rounds (more than
    60: the upper bound's, which also goes on through 10^4 times more damping); None if it does not get there (0.02 on
    each unit vector, 0.1 off n)."""
    j = 0 if side == "left" else 7
    lo, hi = body.lo[j:j + 7], body.hi[j:j + 7]
    q = np.clip(np.asarray(seed, float), lo + MARGIN, hi - MARGIN)
    q[3], q[6] = ELBOW_STRAIGHT, hi[6] if side == "left" else lo[6]
    free, q0, n = [0, 1, 2, 4, 5], q.copy(), np.asarray(n, float) / np.linalg.norm(n)

    def res(x):
        c, nn, o, _ = body.fk(np.zeros(3), np.eye(3), side, x)
        f = (o[4] - o[3]) / np.linalg.norm(o[4] - o[3])
        reach = [] if p is None else BLOCK_REACH * (c - p)
        return np.concatenate([f - n, (nn if nn @ n >= 0 else -nn) - n, reach, 0.02 * (x - q0)[free]])

    def jac(x):                                          # (res's derivatives: each joint turns what lies past it
        c, nn, o, a = body.fk(np.zeros(3), np.eye(3), side, x)   # about its axis; the forearm only by the shoulder's)
        f = (o[4] - o[3]) / np.linalg.norm(o[4] - o[3])
        ax = a[free]
        rows = [np.cross(ax, f).T * (np.array(free) < 3), np.cross(ax, nn if nn @ n >= 0 else -nn).T]
        if p is not None:
            rows.append(BLOCK_REACH * np.cross(ax, c - o[free]).T)
        return np.vstack(rows + [0.02 * np.eye(len(free))])
    q, r = arm_lm(res, q, free, lo + MARGIN, hi - MARGIN, iters, jac)
    ok = np.linalg.norm(r[3:6]) < 0.02 and np.linalg.norm(r[:3]) < (0.02 if p is None else 0.1)
    return q if ok else None


def arm_lm(res, q, free, lo, hi, iters: int, jac=None):
    """Levenberg-Marquardt on an arm's joints `free` (within lo, hi) from angles q for the residual res(angles): at
    most `iters` rounds (more than 60: on through 10^4 times more damping). jac(angles): res's derivatives along
    `free` (else by finite differences: one forward kinematics in place of six a round). (the angles, their residual)"""
    r, lam = res(q), 1e-2
    for _ in range(iters):
        if jac is not None:
            J = jac(q)
        else:
            J = np.empty((len(r), len(free)))
            for c, k in enumerate(free):
                dq = q.copy()
                dq[k] += 1e-6
                J[:, c] = (res(dq) - r) / 1e-6
        step = np.linalg.solve(J.T @ J + lam * np.eye(len(free)), -J.T @ r)
        q1 = q.copy()
        q1[free] = np.clip(q[free] + step, lo[free], hi[free])
        r1 = res(q1)
        if r1 @ r1 < r @ r:
            q, r, lam = q1, r1, lam * 0.5
        else:
            lam *= 4
        if np.linalg.norm(step) < 1e-7 or lam > (1e4 if iters <= 60 else 1e8):
            break
    return q, r


def push_arm(body: Body, side: str, p, n, seed, iters: int = 40):
    """The arm angles of an active block's push (block_push) near seed (the trunk's frame): its palm's centre at p, its
    face along unit n, the wrist's yaw kept where the seed has it (a block's: on its stop); arm_lm on the other six
    (the shoulder's roll PUSH_ROLL outwards at least), pulled a little towards the seed; None if not within 3 mm and
    0.02."""
    j = 0 if side == "left" else 7
    lo, hi, free = body.lo[j:j + 7] + MARGIN, body.hi[j:j + 7] - MARGIN, [0, 1, 2, 3, 4, 5]
    if side == "left":                                   # (the shoulder's roll outwards: PUSH_ROLL)
        lo[1] = max(lo[1], PUSH_ROLL)
    else:
        hi[1] = min(hi[1], -PUSH_ROLL)
    q = np.asarray(seed, float).copy()
    q[free] = np.clip(q[free], lo[free], hi[free])
    q0 = q.copy()

    def res(x):
        c, nn, _, _ = body.fk(np.zeros(3), np.eye(3), side, x)
        return np.concatenate([PUSH_REACH * (c - p), (nn if nn @ n >= 0 else -nn) - n, 0.02 * (x - q0)[free]])

    def jac(x):                                          # (res's derivatives, as block_arm's)
        c, nn, o, a = body.fk(np.zeros(3), np.eye(3), side, x)
        ax = a[free]
        return np.vstack([PUSH_REACH * np.cross(ax, c - o[free]).T, np.cross(ax, nn if nn @ n >= 0 else -nn).T,
                          0.02 * np.eye(len(free))])
    q, r = arm_lm(res, q, free, lo, hi, iters, jac)
    return q if np.linalg.norm(r[:3]) < 0.003 * PUSH_REACH and np.linalg.norm(r[3:6]) < 0.02 else None


def block_posture(body: Body, side: str, n_trunk, arms_now, p=None, iters: int = 60):
    """block_arm from the arm now, else from BLOCK_SEEDS (the first that gets there); with p, else the posture without
    it (the palm where the straight arm puts it); or None."""
    mirror = body.mirror(side)
    for seed in [np.asarray(arms_now, float)[SIDE[side]]] + [np.array(s) * mirror for s in BLOCK_SEEDS]:
        q = block_arm(body, side, n_trunk, seed, p, iters)
        if q is not None and body.clear(side, q):
            return q
    return None if p is None else block_posture(body, side, n_trunk, arms_now, iters=iters)


def block_stance(body: Body, arm: str, n, stand_trunk: float, az_rel: float = AZ_REL, iters: int = 60):
    """For a block along unit n by `arm`, its arm az_rel outwards of the robot's heading: (the heading, the palm's
    centre from where the robot stands: its pelvis on the ground, the trunk upright stand_trunk above it, the unit
    vector along the palm's face towards its heel), or None."""
    yaw = math.atan2(n[1], n[0]) + (az_rel if arm == "right" else -az_rel)
    R = rot_z(yaw)
    q = block_posture(body, arm, R.T @ np.asarray(n, float), np.r_[READY, np.array(READY) * body.mirror("right")],
                      iters=iters)
    if q is None:
        return None
    c, nn, o, _ = body.fk(np.array([0.0, 0.0, stand_trunk]), R, arm, q)
    heel = (o[6] - c) - ((o[6] - c) @ nn) * nn
    return yaw, c, heel / np.linalg.norm(heel)


def block_plan(body: Body, flight, path, h: int, arm: str, target, court, stand_trunk: float, back: bool, rise: float,
               az_rel: float = AZ_REL, iters: int = 60, swing: float = 0.0, z0=(1.0,)):
    """A block by `arm` of a ball on path (tactics.Flight: its normal for a pass to target in our half h, back: over
    the net first; Flight.block_aim), the contact height where the block's straight arm (az_rel outwards of the
    heading) meets the ball (block_stance) found in a few rounds from each height of z0 in turn (the first that
    finds one: a ball low near the net may go over only met higher): (the time, the palm's centre (its heel,
    BLOCK_HEEL from it towards the wrist, r + 1 cm from the ball's centre), the normal, where to stand, the heading),
    or None. swing: an active block's palm speed along the normal at the contact (m/s; block_push), its palm
    PUSH_SHORT short of the straight arm then."""
    for z in z0:
        for _ in range(6):
            got = flight.down_through(path, z)
            if got is None:
                break
            t, p, v = got
            aim = flight.block_aim(p, v, h, target, court, rise, over=back, swing=swing)
            pose = None if aim is None else block_stance(body, arm, aim[0], stand_trunk, az_rel, iters)
            if pose is None:
                break
            n, (yaw, c, heel) = aim[0], pose
            if swing:                                          # (the palm at the contact short of the straight arm)
                c = c - PUSH_SHORT * n
            z_new = c[2] + BLOCK_HEEL * heel[2] + n[2] * (flight.r + 0.01)
            if abs(z_new - z) < 0.005:
                at = p - n * (flight.r + 0.01)                 # where the ball meets the face: the palm's heel
                return t, at - BLOCK_HEEL * heel, n, at[:2] - c[:2] - BLOCK_HEEL * heel[:2], \
                    (yaw + math.pi) % (2 * math.pi) - math.pi
            z = min(2.0, max(0.5, z_new))
    return None


def block(body: Body, state, arms_now, t_rel: float, arm: str, p, n, walk=None, trunk=None, iters: int = 60):
    """A block's arm rows (14 targets each) and the trunk's position it needs: the arm `arm` straight along n with its
    wrist's yaw on its stop (block_posture, on the trunk at the contact) moves there from where the arms are sent now
    (a minimum-jerk move within BLOCK_SHARE of the joints' speeds), BLOCK_EARLY s before the contact, and holds it 0.3 s
    past; the other arm held. (rows, None, where the trunk would put the palm at p) or (None, why, that): the palm's
    centre there more than the hit contract's 5 cm off p, or the arm cannot point along n."""
    tp, tR, _ = contact_frame(body, state, t_rel, walk, trunk)
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    q = block_posture(body, arm, tR.T @ n, arms_now, tR.T @ (p - tp), iters)
    if q is None:
        return None, "the arm cannot point straight along that normal (a block)", None
    c = body.fk(tp, tR, arm, q)[0]
    if np.linalg.norm(c - p) > TOL["pos_err_m"].limit:
        return None, "the palm cannot be there with that normal (a block)", tp + (p - c)
    rows = block_rows(body, arms_now, t_rel, arm, q)
    return (rows, None, tp) if rows is not None else (None, "too soon", None)


def block_rows(body: Body, arms_now, t_rel: float, arm: str, q):
    """A block's arm rows from the arms sent now to `arm`'s angles q: a minimum-jerk move within BLOCK_SHARE of the
    joints' speeds, done BLOCK_EARLY s before the contact (t_rel s on), held 0.3 s past it; None if too soon."""
    q0 = np.asarray(arms_now, float)
    goal = q0.copy()
    goal[SIDE[arm]] = q
    span = np.abs(goal - q0)
    t_move = max(0.2, float(np.max(1.875 * span / (BLOCK_SHARE * body.vmax))))
    k_a = int(round((t_rel - BLOCK_EARLY - t_move) * RATE))
    if k_a < 0:
        return None
    k_b = k_a + int(math.ceil(t_move * RATE))
    return [q0 + minjerk(min(1.0, max(0.0, (k - k_a) / (k_b - k_a)))) * (goal - q0)
            for k in range(1, int(round((t_rel + 0.3) * RATE)) + 1)]


BLOCK_TURN = np.radians(np.arange(-12.0, 12.1, 3.0))   # rad: a late block's normal turned this far (elevation,
                                                       # azimuth) off the planned one to meet the ball (block_meet)


def block_meet(body: Body, flight, arms_now, arm: str, n, trunk, path, h: int, target, court, rise: float,
               iters: int = 200, v_s=None, normals: int | None = None, over: bool = False, swing: float = 0.0):
    """A block on `trunk` (the trunk at the contact) by `arm`: of the normals BLOCK_TURN off n (nearest n first; the
    first `normals` of them, all if None: the search's cost bounded), the
    first whose straight arm (block_posture), or that arm reaching across to it (the palm's centre moved by the miss:
    the forearm a few degrees off the normal), puts its palm's heel on the ball's path (tactics.Flight.path rows: the
    time from now, its centre, its velocity; within 1.5 cm) and whose ball is still a pass there (Flight.block_aim with
    that normal: rise, target, court; v_s: the palm's velocity then; over: back over the net, or else a pass, as
    well; swing: an active block's, its heel PUSH_SHORT short of the straight arm's, block_push): (the time, the arm's
    angles, the normal) or None."""
    tp, tR = (np.asarray(x, float) for x in trunk[:2])
    short = PUSH_SHORT if swing else 0.0
    n = np.asarray(n, float) / np.linalg.norm(n)
    el0, az0 = math.asin(max(-1.0, min(1.0, n[2]))), math.atan2(n[1], n[0])
    P_ = np.array([x[1] for x in path])
    d = P_[1:] - P_[:-1]

    def meet(q, m):                                       # the ball's centre on the heel: the nearest path point
        c, nn, o, _ = body.fk(tp, tR, arm, q)
        heel = (o[6] - c) - ((o[6] - c) @ nn) * nn
        ball = c + BLOCK_HEEL * heel / np.linalg.norm(heel) + m * (flight.r + 0.01 - short)
        s = np.clip(np.einsum("ij,ij->i", ball - P_[:-1], d) / np.einsum("ij,ij->i", d, d), 0.0, 1.0)
        near = P_[:-1] + s[:, None] * d
        k = int(np.argmin(np.linalg.norm(near - ball, axis=1)))
        return k, s[k], near[k], near[k] - ball, c
    for de, da in sorted(((de, da) for de in BLOCK_TURN for da in BLOCK_TURN),
                         key=lambda x: x[0] ** 2 + x[1] ** 2)[:normals]:
        el, az = el0 + de, az0 + da
        m = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        q = block_posture(body, arm, tR.T @ m, arms_now, iters=iters)
        if q is None:
            continue
        k, s, B, miss, c = meet(q, m)
        for _ in range(2):                                # reaching across: the palm's centre moved by the miss
            if np.linalg.norm(miss) <= 0.015 or np.linalg.norm(miss) > 0.08:
                break
            q2 = block_arm(body, arm, tR.T @ m, q, tR.T @ (c + miss - tp), iters)
            if q2 is None or not body.clear(arm, q2):
                break
            q = q2
            k, s, B, miss, c = meet(q, m)
        if np.linalg.norm(miss) > 0.015:
            continue
        aim = flight.block_aim(B, path[k][2], h, target, court, rise, over, normals=[m], v_s=v_s, swing=swing)
        if aim is not None and (over or aim[2] == "pass"):
            return path[k][0] + s * (path[k + 1][0] - path[k][0]), q, m
    return None


def block_miss(body: Body, r: float, arms_now, arm: str, n, trunk, path, iters: int = 200, swing: float = 0.0):
    """A block along unit n on `trunk` (position, rotation at the contact) by `arm`'s straight arm (block_posture):
    from where it puts the ball's centre (on the palm's heel, r + 1 cm off the face; swing: an active block's,
    PUSH_SHORT nearer) to the nearest point of the ball's path (Flight.path rows), in m (world), or None (the arm cannot
    point along n)."""
    tp, tR = (np.asarray(x, float) for x in trunk[:2])
    n = np.asarray(n, float) / np.linalg.norm(n)
    q = block_posture(body, arm, tR.T @ n, arms_now, iters=iters)
    if q is None:
        return None
    c, nn, o, _ = body.fk(tp, tR, arm, q)
    heel = (o[6] - c) - ((o[6] - c) @ nn) * nn
    ball = c + BLOCK_HEEL * heel / np.linalg.norm(heel) + n * (r + 0.01 - (PUSH_SHORT if swing else 0.0))
    P_ = np.array([x[1] for x in path])
    d = P_[1:] - P_[:-1]
    s = np.clip(np.einsum("ij,ij->i", ball - P_[:-1], d) / np.einsum("ij,ij->i", d, d), 0.0, 1.0)
    near = P_[:-1] + s[:, None] * d
    return near[int(np.argmin(np.linalg.norm(near - ball, axis=1)))] - ball


def block_fix(body: Body, arms_now, t_rel: float, arm: str, q, ready: float = 0.05):
    """A block's arm moved late to angles q (block_meet): a minimum-jerk move from the arms sent now, done `ready` s
    before the contact, held 0.3 s past it: the rows (14 targets each)."""
    q0 = np.asarray(arms_now, float)
    goal = q0.copy()
    goal[SIDE[arm]] = q
    k_b = max(1, int(round((t_rel - ready) * RATE)))
    return [q0 + minjerk(min(1.0, k / k_b)) * (goal - q0) for k in range(1, int(round((t_rel + 0.3) * RATE)) + 1)]


def block_push(body: Body, arms_now, t_rel: float, arm: str, q, speed: float, fix: bool = False):
    """An active block's arm rows (14 targets each): its palm, PUSH_SHORT short of where the straight arm q (block_meet,
    block_posture) puts it along its normal n at the contact (t_rel s on), runs up PUSH[0] along n from rest to `speed`
    (m/s; the rows' speed / PUSH_GAIN) at the contact and on PUSH[1] slowing to rest, its angles by the IK (each row's
    from the last's: push_arm, the trunk's frame); the run-up's start reached as block_rows (fix, or too soon for that: as
    block_fix) and held, the push's end held after. If the push does not fit (the IK, the arm out of the body, the
    joints within PUSH_SHARE of their speeds, time for its run-up), the still block with the palm at the contact
    (still), else at q."""
    side, v = SIDE[arm], speed / PUSH_GAIN
    c, nn, o, _ = body.fk(np.zeros(3), np.eye(3), arm, q)
    n = nn if nn @ (o[4] - o[3]) >= 0 else -nn             # (the face along the forearm: the block's normal)
    q_c = push_arm(body, arm, c - PUSH_SHORT * n, n, np.asarray(q, float) - PUSH_BEND * (np.arange(7) == 3))
    t_a, t_b = 2 * PUSH[0] / v, 2 * PUSH[1] / v              # s of the run-up and the follow-through
    k_a, k_b = int(math.ceil((t_rel - t_a) * RATE)), int(math.ceil((t_rel + t_b) * RATE))

    def still(q_s, ready=0.05):                              # rows to q_s held (block_rows, else block_fix)
        rows = None if fix else block_rows(body, arms_now, t_rel, arm, q_s)
        return rows if rows is not None else block_fix(body, arms_now, t_rel, arm, q_s, ready)
    if q_c is None or k_a < 2:
        return still(q if q_c is None else q_c)
    pushed, last = [], q_c
    for t in [-t_a] + [min(k / RATE - t_rel, t_b) for k in range(k_a, k_b + 1)]:
        x = v * t + v * t * t / (2 * t_a) if t < 0 else v * t - v * t * t / (2 * t_b)   # along n off the contact
        last = push_arm(body, arm, c - (PUSH_SHORT - x) * n, n, last)
        if last is None or not body.clear(arm, last):
            return still(q_c)
        pushed.append(last)
    if np.any(np.abs(np.diff(pushed, axis=0)) * RATE > PUSH_SHARE * body.vmax[side]):
        return still(q_c)
    rows = still(pushed[0], t_rel - (k_a - 1) / RATE)
    for k in range(k_a, len(rows) + 1):                      # (row k: k / RATE s on)
        rows[k - 1][side] = pushed[min(k - k_a + 1, len(pushed) - 1)]
    return rows


def minjerk(s: float) -> float:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def block_cmd(body: Body, state, rows, arm: str) -> dict:
    """A block's rows as the walk_plan of the arms (arms), the blocking wrist's yaw at BLOCK_YAW's gains, pressed onto
    its stop."""
    c = arms(body, state, rows)
    j = 13 if arm == "right" else 6
    kp, kd = np.full(ARMS, world.ARM_KP), np.full(ARMS, world.ARM_KD)
    kp[j], kd[j] = BLOCK_YAW[:2]
    tau = np.zeros((len(rows), ARMS))
    tau[:, j] = -BLOCK_YAW[2] if arm == "right" else BLOCK_YAW[2]
    return {**c, "kp": kp.tolist(), "kd": kd.tolist(), "tau": tau.tolist()}


# ------------------------------------------------------------------------------------------------ strokes
@functools.cache
def library():
    """The stroke library (strokes.py, strokes.npz; loaded once)."""
    import strokes
    return strokes.Library()


def stroke(body: Body, state, arms_now, t_rel: float, arm: str, p, n, speed: float, walk=None, trunk=None, skip=0):
    """A stroke of the library for a hit (its palm's centre at p, normal along n, moving at `speed` along n, t_rel s
    from the rows' start, on the trunk then): of the contacts (the robot's frame then; measured on the high level's
    arbiter) whose windup (within STROKE_SHARE of the joints' speeds) and hold (HOLD_MIN steps at least) fit in t_rel,
    the one nearest the hit by the hit contract's tolerances (skip: the one after that many nearer); its rows from the
    arms sent now, timed so that its contact comes at t_rel. (rows, rates, (variant, n_windup, n_hold), None) or
    (None, None, None, why)."""
    import strokes as S
    if arm == "both":
        return None, None, None, "a stroke is one palm's"
    lib = library()
    tp, tR, _ = contact_frame(body, state, t_rel, walk, trunk)
    yaw = math.atan2(tR[1, 0], tR[0, 0]) - state["joints"][WAIST_YAW]       # the pelvis's heading then
    R = rot_z(-yaw)
    p_rel = R @ (np.asarray(p, float) - [tp[0], tp[1], 0.0])
    n_rel = R @ (np.asarray(n, float) / np.linalg.norm(n))
    tab = lib.table("arbiter", arm)
    miss = S.miss(tab, p_rel, n_rel, speed, TOLS)
    var = tab[:, COLS["variant"]].astype(int)
    n_w = {v: S.windup_steps(lib.params[v], arms_now, arm, body.vmax, STROKE_SHARE) for v in set(var.tolist())}
    k_c = int(round(t_rel * RATE))
    hold = k_c - tab[:, COLS["k"]].astype(int) - np.array([n_w[v] for v in var])
    order = [j for j in np.argsort(miss) if hold[j] >= HOLD_MIN]
    if not order:
        return None, None, None, "too soon"
    if skip >= len(order) or miss[order[skip]] > 1.0:
        return None, None, None, "no stroke of the library meets the palm there (stand_at, face)"
    j = order[skip]
    v = var[j]
    Q, QD = S.rows(lib.params[v], arms_now, arm, n_w[v], int(hold[j]), 0.0, body.vmax)
    if len(Q) > HORIZON:
        return None, None, None, "too far ahead (a stroke's rows: 3 s at most)"
    return Q, QD, (v, n_w[v], int(hold[j])), None


def least_in_s(body: Body, arms_now, arm: str, kind: str) -> float:
    """The least in_s of a hit made as `kind` (style) from the arms now: LEAD, then a swing's CRUISE and a little; a
    block's shortest move and BLOCK_EARLY; a stroke's windup, HOLD_MIN and the library's earliest contact."""
    import strokes as S
    if kind == "block":
        return LEAD / RATE + 0.2 + BLOCK_EARLY
    if kind == "stroke":
        lib = library()
        tab = lib.table("arbiter", "left" if arm == "left" else "right")
        first = {}
        for v, k in tab[:, :2].astype(int):
            first[v] = min(first.get(v, k), k)
        return (LEAD + HOLD_MIN + min(S.windup_steps(lib.params[v], arms_now, arm, body.vmax, STROKE_SHARE) + k
                                      for v, k in first.items())) / RATE
    return LEAD / RATE + CRUISE + 0.06


def stroke_stance(body: Body, arm: str, p, n, speed: float):
    """Where the robot would stand and face (x, y, yaw) for a stroke of the library to meet a hit (p, n, speed): the
    contact nearest the hit's normal elevation, speed and height (the robot turned so that the normal's azimuth is the
    hit's, standing so that the palm's centre is at p), or None."""
    tab = library().table("arbiter", arm)
    nn = tab[:, COLS["n"]]
    centre = tab[:, COLS["pt"]] - FACE * nn
    vn = np.einsum("ij,ij->i", tab[:, COLS["vs"]], nn)
    n = np.asarray(n, float) / np.linalg.norm(n)
    miss = np.max([np.abs(centre[:, 2] - p[2]) / TOL["pos_err_m"].limit,
                   np.degrees(np.abs(np.arcsin(np.clip(nn[:, 2], -1, 1)) - math.asin(max(-1.0, min(1.0, n[2])))))
                   / TOL["normal_err_deg"].limit,
                   np.abs(vn - speed) / (TOL["speed_err_mps"].limit + TOL["speed_err_mps"].rel * abs(speed))], axis=0)
    j = int(np.argmin(miss))
    if miss[j] > 1.0:
        return None
    yaw = math.atan2(n[1], n[0]) - math.atan2(nn[j, 1], nn[j, 0])
    xy = np.asarray(p, float)[:2] - (rot_z(yaw) @ centre[j])[:2]
    return float(xy[0]), float(xy[1]), (yaw + math.pi) % (2 * math.pi) - math.pi


SPEC = {"strokes": ("arbiter", (0.0, 0.0, -3.0), ((-0.6, 0.6), (-0.7, 0.4), (0.75, 1.6)), (-20.0, 70.0))}   # /spec
                                                 # strokes: the right arm's contacts shown (strokes.spec: a ball falling
                                                 # at 3 m/s met in that box, sent out at these elevations)


@functools.cache
def spec_strokes() -> dict:
    """/spec strokes: a few contacts of the library's tables SPEC (strokes.spec: faster than SWING_MAX)."""
    import strokes
    return strokes.spec(library(), SPEC, SWING_MAX, 0.27, 0.6)


def stroke_cmd(Q, QD) -> dict:
    """A stroke's rows as the walk_plan of the arms: its rates fed forward, at the body's servo gains (as measured)."""
    return {"type": "walk_plan", "groups": ["arms"], "q": np.round(Q, 4).tolist(), "qd": np.round(QD, 4).tolist()}


def swing_rows(body: Body, state, q0, t_rel: float, q_c, qd, ahead=None, out=0.0):
    """hit's rows from q0 (moving at state's arm_target_rates) through the stroke (q_c at t_rel, rates qd), or None
    with the reason (a joint's range or speed broken); ahead: the share of its way each joint has gone half-way
    through the swing (AHEAD), the shoulders' roll then `out` rad further out (OUT), else one cubic."""
    if (np.abs(qd) > 0.8 * body.vmax).any():
        return None, "the stroke would exceed a joint's speed"
    k_a, k_b = int(math.ceil((t_rel - CRUISE) * RATE)), int(math.floor((t_rel + CRUISE) * RATE))
    stroke = {k: q_c + qd * (k / RATE - t_rel) for k in range(k_a, k_b + 1)}
    if any((q < body.lo).any() or (q > body.hi).any() for q in stroke.values()):
        return None, "the stroke would leave a joint's range"
    T, stop = k_a / RATE, BRAKE
    v0 = np.asarray(state.get("arm_target_rates") or np.zeros(ARMS), float)
    t0 = max(0.0, T - SWING)                                             # the swing starts here
    Ts, qh, vh = T - t0, q0 + v0 * t0 / 2, (v0 if t0 == 0 else np.zeros(ARMS))
    knots = [(t0, qh, vh), (T, stroke[k_a], qd)]                         # (time, targets, rates) of the swing
    if ahead is not None:                                                # half-way: ahead's share of the way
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
    navigate.py), toss -> walk_plan of the arms from now (toss_of), hit -> walk_plan of the arms from LEAD steps after
    the hit (k0; swing: planned from the robot then and previewed; `prepared`: swing's result for the step it was made
    at, else made now), stroke (the scripted pair's own: its rows q, qd planned from the robot LEAD steps on) -> its
    walk_plan from then (or from k0; at its own gains kp, kd if it has them); its channel updated. (command, None), or
    (None, why) when the robot cannot do it."""
    body, k = match.body, match.k
    if cmd["type"] == "move":
        ch["walk"] = (k, walk_rows(match, i, cmd))
        return {"type": "walk_plan", "goal": [cmd["x"], cmd["y"], match.W.walking[i]["vx_max_m_s"]],
                "face": cmd["yaw"], "hold_face": True}, None     # (its walker's top speed: FALCON's, or the runner's)
    if cmd["type"] == "toss":
        rows, why = (cmd["rows"], None) if "rows" in cmd else toss_of(match, i, cmd)[:2]
        if why:
            return None, why
        ch["arms"] = (k, rows)
        return arms(body, match.W.robot_state(i), rows), None
    if cmd["type"] == "stroke":
        ch["arms"] = (cmd.get("k0", k + LEAD), cmd["q"])
        return dict(stroke_cmd(cmd["q"], cmd["qd"]), k0=cmd.get("k0", k + LEAD),
                    **{g: cmd[g] for g in ("kp", "kd") if g in cmd}), None
    got = prepared or dict(swing(body, match.W, i, cmd, walk_of(ch, k)), k=k)
    if got["cmd"] is None:
        return None, got["why"]
    k0 = got["k"] + LEAD
    if k - k0 >= len(got["cmd"]["q"]):
        return None, "too late"
    ch["arms"] = (k0, got["cmd"]["q"])
    return dict(got["cmd"], k0=k0), None


def check(ch: dict, match, i, cmd) -> str | None:
    """Why robot i cannot do the intent, or None (the plan without its preview, a hit LEAD steps shorter); a move's
    walk goes into ch."""
    if cmd["type"] == "move":
        ch["walk"] = (match.k, walk_rows(match, i, cmd))
        return None
    if cmd["type"] == "toss":
        return None if "rows" in cmd else toss_of(match, i, cmd, preview=False)[1]
    if cmd["type"] == "stroke":
        return None
    st, walk = match.W.robot_state(i), walk_of(ch, match.k)
    args = (match.body, st, st["arm_targets"], cmd["in_s"] - LEAD / RATE, cmd["arm"], cmd["p"], cmd["n"])
    kind = style(match.W, i, cmd)
    if kind == "block":
        return block(*args, walk)[1]
    if kind == "stroke":
        return stroke(*args, cmd["speed"], walk)[3]
    return hit(*args, cmd["speed"], walk, clear=False)[1]


def toss_of(match, i, cmd, preview=True):
    """Robot i's toss rows (toss), (None, why) or, previewed, (rows, None, the toss event of its preview: control
    steps from now, the ball's position and velocity then): only the robot with the ball on its palm tosses. Previewed
    (the ball resting on the palm), the palm's velocity at the release is corrected TOSS_TRIES times (TOSS_STEP of
    each miss) by the ball's, so that the ball rises to `height` above where toss_release plans it to leave and comes
    back down to the height it rested at dx forward and dy left (the robot's frame) of where it rested, drag and wind
    aside (the servos lag and the palm turns at the release). The scripted pair's toss intent may carry the rows (planned so beforehand)."""
    if match.W.ball.held != i:
        return None, "not holding the ball", None
    st = match.W.robot_state(i)
    rows, why = toss(match.body, st, st["arm_targets"], cmd["height"])
    if why or not preview:
        return rows, why, None
    rest = match.W.ball.p.copy()
    top = rest[2] + toss_release(cmd["height"])[0] + cmd["height"]                   # its highest point, drag-free
    down = rest[:2] + rot_z(st["yaw"])[:2, :2] @ [cmd.get("dx", 0.0), cmd.get("dy", 0.0)]   # where it comes down
    v_cmd, best = np.array([0.0, 0.0, math.sqrt(2 * 9.81 * cmd["height"])]), (math.inf, rows, None)
    for _ in range(TOSS_TRIES):
        got, why = toss(match.body, st, st["arm_targets"], cmd["height"], v_cmd)
        if why:
            break
        seen = match.W.preview(i, arms(match.body, st, got), len(got), ball="held")["ball"]
        rel = next((b for b in seen if b[1]["kind"] == "toss"), None)
        if rel is None:
            break
        k, _, p, v = rel
        t = (v[2] + math.sqrt(max(0.0, v[2] ** 2 + 2 * 9.81 * (p[2] - rest[2])))) / 9.81   # back down at rest's height
        err = np.r_[(down - p[:2] - v[:2] * t) / t, math.sqrt(2 * 9.81 * max(0.0, top - p[2])) - v[2]]
        best = min(best, (float(np.linalg.norm(err)), got, (k, p, v)), key=lambda x: x[0])
        v_cmd = v_cmd + TOSS_STEP * err
    return best[1], None, best[2]


def walk_rows(match, i, cmd) -> list:
    """The walking commands a move's goal will give robot i (navigate.rows: the navigator's prediction, by its
    walker's table and lags)."""
    nav = NV.Navigator(match.W.walking[i], cmd["x"], cmd["y"], None, cmd["yaw"], hold_face=True,
                       lag=match.W.lags[i] or NV.LAG)
    return NV.rows(nav, match.W.robot_state(i), HORIZON)


def walk_of(ch: dict, k: int):
    w = ch.get("walk")
    return None if w is None else [list(r) for r in w[1][max(0, k - w[0]):]]


def swing(body: Body, world, i, cmd, walk=None) -> dict:
    """A hit for robot i of `world`, LEAD steps from now on, as its style makes it: a block (block_swing), a stroke
    of the library (stroke_swing) or the IK swing (ik_swing). {cmd: its walk_plan of the arms (rows from LEAD steps
    on), why}."""
    kind = style(world, i, cmd)
    return {"block": block_swing, "stroke": stroke_swing, "swing": ik_swing}[kind](body, world, i, cmd, walk)


def block_swing(body: Body, world, i, cmd, walk=None) -> dict:
    """A block for robot i (block, planned from the robot LEAD steps on), previewed: planned again once on the trunk
    the preview had at the contact (if it cannot be, the first plan); refused if its arm meets the body harder than
    SELF_FORCE or a joint passes its speed."""
    st = world.ahead(i, LEAD)
    t_rel, k_c = cmd["in_s"] - LEAD / RATE, int(round(cmd["in_s"] * RATE)) - LEAD
    walk, trunk, c = None if walk is None else walk[LEAD:], None, None
    for _ in range(2):
        rows, why, _ = block(body, st, st["arm_targets"], t_rel, cmd["arm"], cmd["p"], cmd["n"], walk, trunk)
        if why:                                              # (planned again on the preview's trunk: the first one)
            return {"cmd": c, "why": None if c else why}
        c = block_cmd(body, st, rows, cmd["arm"])
        seen = world.preview(i, c, k_c, LEAD, len(rows) - k_c + HOLD_STEPS)
        if not fits(seen):
            return {"cmd": None, "why": "the arm would hit the body or a joint past its speed"}
        if contact(seen, cmd["arm"], cmd["p"], cmd["n"], 0.0)[0] <= 0.5:
            break
        trunk = seen["trunk"]
    return {"cmd": c, "why": None}


def stroke_swing(body: Body, world, i, cmd, walk=None) -> dict:
    """A stroke of the library for robot i's hit (stroke, planned from the robot LEAD steps on), previewed: its
    contact's timing corrected once by where the preview's palm passed the hit's point (the ramps shifted between
    control steps by the palm's error along its velocity); of STROKE_TRIES strokes (nearest first), the first within
    the hit contract's tolerances, else the nearest; refused if none fits the body (SELF_FORCE, the joints' speeds)."""
    import strokes as S
    st = world.ahead(i, LEAD)
    arm, p, n, speed = cmd["arm"], cmd["p"], cmd["n"], cmd["speed"]
    t_rel, k_c = cmd["in_s"] - LEAD / RATE, int(round(cmd["in_s"] * RATE)) - LEAD
    walk, best = None if walk is None else walk[LEAD:], (math.inf, None)
    for skip in range(STROKE_TRIES):
        Q, QD, got, why = stroke(body, st, st["arm_targets"], t_rel, arm, p, n, speed, walk, skip=skip)
        if why:
            break
        delay = 0.0                                          # s: the ramps later than planned
        for _ in range(2):
            c = stroke_cmd(Q, QD)
            seen = world.preview(i, c, k_c, LEAD, len(Q) - k_c + HOLD_STEPS)
            miss, err = contact(seen, arm, p, n, speed)
            if fits(seen):
                best = min(best, (miss, c), key=lambda x: x[0])
            if miss <= 1.0:
                break
            v = seen["palms"][{"left": 0, "right": 1}[arm]][2]
            delay += float(err[0] @ v) / max(float(v @ v), 1.0)   # the palm past the point: it was early
            steps = math.floor(delay / S.DT)
            if got[2] + steps < 1:
                break
            Q, QD = S.rows(library().params[got[0]], st["arm_targets"], arm, got[1], got[2] + steps,
                           delay - steps * S.DT, body.vmax)
        if best[0] <= 1.0:
            break
    if best[1] is None:
        return {"cmd": None, "why": why if why and skip == 0 else "the arm would hit the body or a joint past its speed"}
    return {"cmd": best[1], "why": None}


def ik_swing(body: Body, world, i, cmd, walk=None) -> dict:
    """A hit's swing for robot i of `world`, LEAD steps from now on: planned (hit) from the robot as it will be then
    (world.ahead: the commands under way going on), previewed on a copy of the world (what the trunk does while the
    arms swing: FALCON's sway and turn, the walk under way) and planned again on the trunk it will have at the contact
    (the same posture: the IK from the first swing's), PREVIEW times, each new swing previewed too; then the best so
    far once more, for a target moved by the palm's error its preview found at the contact (a fast stroke's arms
    lag); of those whose arms meet the body no harder than SELF_FORCE and whose joints stay within their speeds
    (OVER_SPEED), the one whose palm at the contact is nearest the hit asked (contact). {cmd: its walk_plan of the arms
    (rows from LEAD steps on), why}."""
    st = world.ahead(i, LEAD)
    t_rel, arm, p, n, speed = cmd["in_s"] - LEAD / RATE, cmd["arm"], cmd["p"], cmd["n"], cmd["speed"]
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

    def look(rows):                                      # its preview through the follow-through and HOLD_STEPS
        seen = world.preview(i, arms(body, st, rows), k_c, LEAD, len(rows) - k_c + HOLD_STEPS)   # after: (miss, rows,
        miss, err = contact(seen, arm, p, n, speed)      # the palm's error, the trunk), the miss inf if it hits the
                                                         # body or a joint goes too fast
        return (miss if fits(seen) else math.inf, rows, err, seen["trunk"])

    for k in range(TRIES):                               # the first swing (of its postures and paths) the body lets
        rows, why = hit(body, st, st["arm_targets"], t_rel, arm, p, n, speed, walk, clear=k > 0, skip=k)   # through
        if why:
            break
        best = last = look(rows)
        seed = rows[k_c - 1]                             # its arms at the contact: the posture planned again below
        if best[0] < math.inf:
            break
    if why:
        return {"cmd": None, "why": why if k == 0 else "the arm would hit the body or a joint past its speed"}
    for _ in range(PREVIEW):                             # again on the trunk the last preview had at the contact
        rows, why = again((p, n, speed), last[3])
        if why:
            break
        last = look(rows)
        best = min(best, last, key=lambda x: x[0])
    if best[0] < math.inf:                               # the best for a target moved by its palm's error there (a
        q = n - best[2][1]                               # fast stroke's arms lag)
        rows, why = again((np.asarray(p, float) - best[2][0], q / np.linalg.norm(q), speed - best[2][2]), best[3])
        if not why:
            best = min(best, look(rows), key=lambda x: x[0])
    if best[0] == math.inf:
        return {"cmd": None, "why": "the arm would hit the body or a joint past its speed"}
    return {"cmd": arms(body, st, best[1]), "why": None}


def contact(seen: dict, arm: str, p, n, speed: float) -> tuple:
    """A swing's preview at the contact against the hit asked: (its miss, the largest error as a share of the hit
    contract's tolerance; the palm's error: centre, normal, speed along n). Both palms: their middle."""
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    got = [seen["palms"][k] for k in {"left": [0], "right": [1], "both": [0, 1]}[arm]]
    c = np.mean([g[0] for g in got], axis=0)
    nn = np.mean([g[1] if g[1] @ n >= 0 else -g[1] for g in got], axis=0)
    nn /= np.linalg.norm(nn)
    v = float(np.mean([g[2] for g in got], axis=0) @ n)
    m = {"pos_err_m": float(np.linalg.norm(c - p)), "normal_err_deg": math.degrees(math.acos(min(1.0, nn @ n))),
         "speed_err_mps": v - speed, "speed": abs(speed)}
    miss = max(abs(m[t.metric]) / (t.limit + (t.rel * m[t.rel_to] if t.rel_to else 0.0)) for t in HIT.tolerances)
    return miss, (c - p, nn - n, v - speed)


def fits(seen: dict) -> bool:
    """A swing's preview met the body no harder than SELF_FORCE and kept the joints within their speeds."""
    return seen["self_force"] <= SELF_FORCE and seen["over_speed"] <= OVER_SPEED


def arms(body: Body, state, rows) -> dict:
    """The swing's rows as the walk_plan of the arms (world.arm_plan: each row held for its step, its speed fed
    forward)."""
    c = world.arm_plan(state["arm_targets"], rows, body.vmax)
    return {**c, "type": "walk_plan", "q": c["q"].round(4).tolist(), "qd": c["qd"].round(4).tolist()}
