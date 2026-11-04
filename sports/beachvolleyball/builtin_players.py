"""beachvolleyball's built-in players (same action interface as a model's program; core/client.py plays them).

  Reference  camera images and /spec only. It finds the yellow ball (lit or in its own shade) in its tiles (its
             robots' head cameras, the sideline camera and the end camera behind its half), casts rays with the
             cameras' poses (a head camera's pose follows its robot: /spec head_camera + observation robots; the end
             camera is the one of its half: /spec end_cameras + observation half); a fit of the last rays gives the
             ball's position and velocity; it predicts the flight with the documented drag in the wind (read off the
             windsocks, then measured by the ball's own flights). The robot nearer the ball plays it straight back
             over the net, short and in the middle (every touch of a walking G1 errs, and the opponents wait deep),
             with both palms (overhead, or a bump if the ball comes low; one palm when both cannot reach), or walks
             closer while it cannot make it yet; then both go back to defend. It serves underhand and high, to the
             receivers' depth (a short serve beats a walking G1 every time). High level: move / hit / toss. Low
             level: the same intents as the arbiter's commands: walk_plan rows of walking commands (its own copy of
             the navigation, planned again from where the robot is every WALK_EVERY: the low level has no goal)
             and arm plans (its copy of the planner's swing rows, their speeds fed forward); or, given a hit of its
             own (skill: OpenReference's, or the evaluated one of the diagnostic's competition test), its hits by
             that implementation (hit(), then step() every call until 0.3 s after the contact).
             In the team format each seat plays its own robot: the robots split the court (robot 1 the half y < 0).
  Random     plausible random intents (generic tests).
No simulator import: this file runs in the player's container (numpy + pillow only). The
kinematics, the planner, the navigation and the flight model below are copies of plan.py, navigate.py and tactics.py
(a test checks they match)."""
from __future__ import annotations

import base64
import functools
import io
import itertools
import math
import os
import time

import numpy as np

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
LEAD = 20                                        # control steps from a hit to its swing (k0): the platform plans it
                                                 # meanwhile (up to 2 s of wall time, 0.2 s of the world's at the
                                                 # realtime slowdown of 10); the same swing however long that took
HORIZON = 300                                    # rows (3 s)
WRIST_COST = np.array([1.0, 1.0, 1.0, 1.0, 6.0, 6.0, 6.0])   # how much less the wrists move in a stroke
MARGIN = 0.05                                    # rad: the IK keeps this far inside each joint's range
COMFORT = 0.2                                    # the IK's drift towards READY in the null space (per step)
LOOSE = (0.03, 0.03)                             # the IK's loose tolerance (m, 0.3 x normal): about 3 cm, 6 deg
TOSS_ACCEL, TOSS_BRAKE = 5.0 * 9.81, 8.0 * 9.81  # m/s2: a toss's palm speeds up straight up at TOSS_ACCEL, then brakes
                                                 # at TOSS_BRAKE (faster than gravity: the ball leaves it)
TOSS_GAIN = np.array([1.0, 1.0, 1.0])            # about how much further the released ball is at the contact per m/s
                                                 # more of a service's toss command per s (serve_rows; toss_step)
TOSS_SIDE = "left"                               # the server holds and tosses the ball with its left palm (world.py
                                                 # SERVE_PALM) while its right arm winds up to strike, as players do
TOSS_BACK = 0.2                                  # s: then the arm goes down and out to TOSS_CLEAR (out of the ball's
TOSS_CLEAR = [0.2, 0.5, 0.0, 1.28, 0.0, 0.0, 0.0]   # way and of the right arm's stroke): the left arm's angles
SWING_MAX = 5.0                                  # m/s: a faster hit is a stroke of the library (strokes.py)
BLOCK_SPEED = 0.3                                # m/s: a slower hit of one palm by a robot without the ball is a block
ELBOW_STRAIGHT = 1.394                           # rad: the elbow of the longest arm (shoulder to wrist 0.292 m)
AZ_REL = math.radians(30.0)                      # rad: a block's arm this far outwards of the robot's heading
FACE_TRIES = 8                                   # normals tried (the best first) for a block keeping the heading
LEAN = (0.0, 0.35)                               # rad: the trunk's lean a block of the open reference plans on
                                                 # (our runner stands leaning forward about 0.25 rad)
FACE_AZ = np.radians(np.arange(-30.0, 90.1, 5.0))  # rad: a block's arm outwards of a heading the robot keeps
                                                 # (ref_block_plan face: the open reference's, no turn on the way)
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
G = np.array([0.0, 0.0, -9.81])
M_EFF = 0.43                  # kg: a palm's effective mass in a stroke (/spec impact; measured 0.34-0.66, median 0.43)
BLOCK_MEFF = 6.0              # kg: a palm's in a block (the wrist's yaw on its stop; /spec impact: 5.1-11.9)
PUSH_MEFF = 1.1               # kg: a palm's in an active block (the arm bent, pushing; the BOSS's receives: 0.8-1.9,
                              # median 1.1)
PUSH_SPEED = 1.15             # an active block's palm speed along the normal at the contact per m/s of its swing (the
                              # BOSS's receives: 0.8-1.4, median 1.18)
RETURN_CLEAR = 0.4            # m: an active block's return clears the net by this much at best (its score)
BLOCK_ELEV = np.radians(np.arange(0.0, 90.1, 5.0))    # a block's normals tried: every 5 deg of elevation, azimuth
BLOCK_AZ = np.radians(np.arange(0.0, 360.0, 5.0))


# ------------------------------------------------------------------------------------------------ copied from navigate.py
RATE = 100                                       # control steps per second
ARRIVED = 0.05                                   # m: there this close (and facing `face` within face_tol)
LEAVE = 0.15                                     # m: once there, it walks again only this far away
FACE_TOL = 0.04                                  # rad: it turns to its facing this closely (FALCON sways ~1 deg)
HOLD_NEAR = 1.0                                  # m: without hold_face the last metre keeps the heading
LAG = (0.65, 0.45, 0.2)                          # s: FALCON's lag behind a speed command: speeding up forwards,
                                                 # slowing down (or backwards), sideways (measured; the default)
PASS_CLEAR, PASS_SIDE, PASS_NEAR, PASS_EVERY = 0.6, 0.7, 0.3, 50   # m, m, m, control steps: around the others


def wrap(a: float) -> float:
    """An angle in [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def detour(p, goal, others) -> np.ndarray | None:
    """The detour point for a robot at p going to goal past the robots at `others` (x, y each), or None."""
    d = goal - p
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        return None
    u = d / length
    n = np.array([-u[1], u[0]])
    ahead = []
    for q in others:
        q = np.asarray(q, float)
        t, s = float((q - p) @ u), float((q - p) @ n)
        if 0.0 < t < length and abs(s) < PASS_CLEAR and np.linalg.norm(goal - q) > PASS_CLEAR:
            ahead.append((t, s, tuple(q)))
    if not ahead:
        return None
    _, s, q = min(ahead)
    return np.asarray(q) + (-PASS_SIDE if s > 0 else PASS_SIDE) * n


class Navigator:
    """Walking to (x, y) at most `speed` (m/s; None: vx_max_m_s), then facing `face` (rad, world frame; None: as it
    comes); hold_face: facing `face` all the way. lag, face_tol: the walking policy's (LAG, FACE_TOL: FALCON's)."""

    def __init__(self, walking: dict, x: float, y: float, speed: float | None = None, face: float | None = None,
                 hold_face: bool = False, lag=LAG, face_tol: float = FACE_TOL):
        self.w, self.goal, self.lag, self.face_tol = walking, np.array([x, y], float), tuple(lag), float(face_tol)
        self.top = walking["vx_max_m_s"] if speed is None else min(float(speed), walking["vx_max_m_s"])
        self.face, self.hold_face = face, bool(hold_face and face is not None)
        self.v = None                                # the commanded velocity (world frame, as the robot reaches it)
        self.hold = None                             # the heading kept over the last HOLD_NEAR
        self.there = False                           # within ARRIVED (until it drifts LEAVE away)
        self.reached = False                         # it has been there (it then faces `face` coming back)
        self.turned = False                          # facing `face` (or the way it goes) within face_tol
        self.via, self.check = None, 0               # the detour point (around another robot), steps to its check

    @property
    def done(self) -> bool:
        return self.there and self.v is not None and not self.v.any() and self.turned

    def step(self, state: dict, others=None) -> np.ndarray:
        """The walking policy's command for this control step of the robot at `state` (x, y, yaw, vx, vy), around the
        robots at `others` (None: the detour as it is)."""
        w, h = self.w, state["yaw"]
        p, vel = np.array([state["x"], state["y"]], float), np.array([state["vx"], state["vy"]], float)
        if self.v is None:                           # from the command in force (not the measured sway)
            c = np.zeros(3) if state.get("walk") is None else np.asarray(state["walk"], float)
            self.v = rz(h) @ np.array([c[0], c[1] * w["vy_gain"]])
        d = self.goal - p
        dist = float(np.linalg.norm(d))
        if others is not None:
            self.check -= 1
            if self.check <= 0:
                self.via, self.check = detour(p, self.goal, others), PASS_EVERY
        if self.via is not None and np.linalg.norm(self.via - p) < PASS_NEAR:
            self.via = None
        self.there = dist < ARRIVED or self.there and dist < LEAVE
        self.reached = self.reached or self.there
        if self.hold_face or self.there or self.reached and self.face is not None:
            face = h if self.face is None else self.face
        elif dist > HOLD_NEAR:
            face = math.atan2(d[1], d[0])
        else:
            face = self.hold = h if self.hold is None else self.hold
        err = wrap(face - h)
        self.turned = abs(err) <= self.face_tol
        turn = 0.0 if self.turned else math.copysign(
            min(w["wz_max_rad_s"], max(w["min_turn_rad_s"], w["heading_gain_1_s"] * abs(err))), err)
        if self.there:
            self.v = np.zeros(2)
            return np.array([0.0, 0.0, turn])
        a = 0.8 * w["accel_m_s2"]
        way = d if self.via is None else self.via - p                # towards the goal, or the detour point
        u = way / float(np.linalg.norm(way))
        left = dist if self.via is None else float(np.linalg.norm(way) + np.linalg.norm(self.goal - self.via))
        coast = max(0.0, float(vel @ u)) * self.lag[1]               # it goes on this far as it slows down
        want = u * min(self.top, math.sqrt(2 * a * max(0.0, left - coast - 0.02)))
        dv = want - self.v
        n = float(np.linalg.norm(dv))
        self.v = self.v + (dv if n <= a / RATE else dv * (a / RATE) / n)
        sp = float(np.linalg.norm(self.v))
        if 0.0 < sp < w["min_speed_m_s"] and want.any():             # slower commands count as 0: go at the least
                                                                     # (until it will coast there)
            self.v = self.v * w["min_speed_m_s"] / sp
        b = rz(-h) @ self.v                                          # the robot's frame, within the walking limits
        k = max(abs(b[0]) / (w["vx_max_m_s"] if b[0] >= 0 else w.get("vx_back_max_m_s", w["vx_max_m_s"])),
                abs(b[1]) / (w["vy_gain"] * w["vy_max_m_s"]))
        if k > 1.0:
            b, self.v = b / k, self.v / k
        return np.array([b[0], b[1] / w["vy_gain"], turn + self.yaw_ff(b[0])])

    def yaw_ff(self, vx: float) -> float:
        """The turn added at a forward command vx (the walker's yaw_ff: its own turn as it runs, cancelled)."""
        return float(np.interp(vx, *zip(*self.w["yaw_ff"]))) if "yaw_ff" in self.w else 0.0

    def twin(self) -> "Navigator":
        """A copy to predict with: the same goal and state (a step replaces its arrays, never changes them)."""
        out = Navigator(self.w, *self.goal, self.top, self.face, self.hold_face, self.lag, self.face_tol)
        out.v, out.hold, out.there, out.reached, out.turned = self.v, self.hold, self.there, self.reached, self.turned
        out.via, out.check = self.via, self.check
        return out

    def memory(self) -> list:
        """Its state for a state hash."""
        return [*self.goal, self.top, self.face, self.hold_face, self.hold, self.there, self.reached, self.turned,
                None if self.v is None else [float(x) for x in self.v],
                None if self.via is None else [float(x) for x in self.via], self.check]


def rows(nav: Navigator, state: dict, steps: int) -> list:
    """The walking policy's commands for the next `steps` control steps of a walk with `nav` from `state` (x, y, yaw,
    vx, vy, walk), the robot moving as the lag model says (nav.lag; sideways it reaches vy_gain of the command): a
    prediction for planning, `nav` itself untouched."""
    return predict(nav, state, steps)[0]


def predict(nav: Navigator, state: dict, steps: int):
    """(rows, the robot's (x, y) at their end)."""
    nav, w, lag = nav.twin(), nav.w, nav.lag
    p, h = np.array([state["x"], state["y"]], float), float(state["yaw"])
    act = rz(-h) @ np.array([state["vx"], state["vy"]], float)        # the robot's velocity, its frame
    walk, out = [0.0, 0.0, 0.0] if state.get("walk") is None else [float(x) for x in state["walk"]], []
    for _ in range(steps):
        v = rz(h) @ act
        cmd = nav.step({"x": p[0], "y": p[1], "yaw": h, "vx": v[0], "vy": v[1], "walk": walk})
        walk = [float(x) for x in cmd]
        out.append(walk)
        b = (cmd[0], cmd[1] * w["vy_gain"])
        act = act + np.array([(b[0] - act[0]) / ((lag[0] if b[0] > act[0] else lag[1]) * RATE),
                              (b[1] - act[1]) / (lag[2] * RATE)])
        p = p + rz(h) @ act / RATE
        h += (cmd[2] - nav.yaw_ff(cmd[0])) / RATE                   # (the walker's own turn: cancelled)
    return out, p


# ------------------------------------------------------------------------------------------------ copied from plan.py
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


def block_posture(body: Body, side: str, n_trunk, arms_now, p=None, iters: int = 60):
    """block_arm from the arm now, else from BLOCK_SEEDS (the first that gets there); with p, else the posture without
    it (the palm where the straight arm puts it); or None."""
    mirror = body.mirror(side)
    for seed in [np.asarray(arms_now, float)[SIDE[side]]] + [np.array(s) * mirror for s in BLOCK_SEEDS]:
        q = block_arm(body, side, n_trunk, seed, p, iters)
        if q is not None and body.clear(side, q):
            return q
    return None if p is None else block_posture(body, side, n_trunk, arms_now, iters=iters)


def ref_block_stance(body: Body, arm: str, n, stand_trunk: float, az_rel: float = AZ_REL, iters: int = 60,
                 lean: float = 0.0):
    """For a block along unit n by `arm`, its arm az_rel outwards of the robot's heading: (the heading, the palm's
    centre from where the robot stands: its pelvis on the ground, the trunk upright (lean: pitched forward this
    much, rad) stand_trunk above it, the unit vector along the palm's face towards its heel), or None."""
    yaw = math.atan2(n[1], n[0]) + (az_rel if arm == "right" else -az_rel)
    c_, s_ = math.cos(lean), math.sin(lean)
    R = rot_z(yaw) @ np.array([[c_, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c_]])
    q = block_posture(body, arm, R.T @ np.asarray(n, float), np.r_[READY, np.array(READY) * body.mirror("right")],
                      iters=iters)
    if q is None:
        return None
    c, nn, o, _ = body.fk(np.array([0.0, 0.0, stand_trunk]), R, arm, q)
    heel = (o[6] - c) - ((o[6] - c) @ nn) * nn
    return yaw, c, heel / np.linalg.norm(heel)


def ref_block_plan(body: Body, flight, path, h: int, arm: str, target, court, stand_trunk: float, back: bool,
                   rise: float, az_rel: float = AZ_REL, iters: int = 60, swing: float = 0.0, z0=(1.0,), face=None,
                   lean: float = 0.0):
    """A block by `arm` of a ball on path (tactics.Flight: its normal for a pass to target in our half h, back: over
    the net first; Flight.block_aim), the contact height where the block's straight arm (az_rel outwards of the
    heading) meets the ball (ref_block_stance) found in a few rounds from each height of z0 in turn (the first that
    finds one: a ball low near the net may go over only met higher): (the time, the palm's centre (its heel,
    BLOCK_HEEL from it towards the wrist, r + 1 cm from the ball's centre), the normal, where to stand, the heading),
    or None. swing: an active block's palm speed along the normal at the contact (m/s; block_push), its palm
    PUSH_SHORT short of the straight arm then. face: the robot keeps this heading (rad; the arm then FACE_AZ outwards
    of it, the normals of the grid with such an azimuth); lean: the trunk's (ref_block_stance)."""
    normals = None
    if face is not None:
        el, a = np.meshgrid(BLOCK_ELEV, FACE_AZ)
        az = face - a if arm == "right" else face + a
        normals = np.c_[(np.cos(el) * np.cos(az)).ravel(), (np.cos(el) * np.sin(az)).ravel(), np.sin(el).ravel()]
    for z in z0:
        for _ in range(6):
            got = flight.down_through(path, z)
            if got is None:
                break
            t, p, v = got
            left, pose = normals, None
            for _ in range(FACE_TRIES if face is not None else 1):  # (keeping the heading: the next normal when
                aim = flight.block_aim(p, v, h, target, court, rise, over=back, swing=swing, normals=left)
                if aim is None:                                   # the arm cannot take one, a few times)
                    break
                if face is not None:                              # (the arm's azimuth that keeps the heading)
                    az_n = math.atan2(aim[0][1], aim[0][0])
                    az_rel = ((face - az_n if arm == "right" else az_n - face) + math.pi) % (2 * math.pi) - math.pi
                pose = ref_block_stance(body, arm, aim[0], stand_trunk, az_rel, iters, lean)
                if pose is not None or face is None:
                    break
                left = left[np.linalg.norm(left - aim[0], axis=1) > 1e-6]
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


# ------------------------------------------------------------------------------------------------ copied from tactics.py
COLS = {"variant": 0, "k": 1, "pt": slice(2, 5), "n": slice(5, 8), "vs": slice(8, 11), "m_eff": 11}   # a contact:
                              # its stroke, the control step after the stroke's start, the palm face's point, normal
                              # and velocity in the robot's frame at the stroke's start (x forward, y left from the
                              # pelvis, z up from the ground), the effective mass there
FACE = 0.026                  # m: the palm box's half thickness (its face off its centre)


class Flight:
    def __init__(self, ball_spec, wind=(0.0, 0.0)):
        self.r, self.m = ball_spec["diameter_m"] / 2, ball_spec["mass_kg"]
        self.k = 0.5 * ball_spec["air_density_kg_m3"] * ball_spec["cd"] * math.pi * self.r ** 2 / self.m
        self.e = ball_spec["restitution_hand"]
        self.wind = np.array([wind[0], wind[1], 0.0])

    def path(self, p, v, t_max=4.0, dt=0.01, floor=None):
        """[(t, p, v)] every dt until t_max or the ball's centre goes below `floor` (default: its radius)."""
        p, v = np.array(p, float), np.array(v, float)
        floor = self.r if floor is None else floor
        out, t = [(0.0, p.copy(), v.copy())], 0.0
        while t < t_max:                                   # constant acceleration over each step
            u = v - self.wind
            a = G - self.k * np.linalg.norm(u) * u
            p = p + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
            t += dt
            out.append((t, p.copy(), v.copy()))
            if p[2] < floor:
                break
        return out

    def fly(self, p, V, t_max=4.0, dt=0.01):
        """Many flights at once (path's steps) from p (a point, or one per flight) at velocities V (N, 3): (landing
        (N, 3): where the centre comes down to the radius and when, nan if not by t_max; apex (N); the first crossing
        of the net's plane x = 0 (N, 2): the centre's height and y there, nan if none)."""
        V = np.array(V, float)
        P = np.broadcast_to(np.asarray(p, float), V.shape).copy()
        land, cross = np.full((len(V), 3), np.nan), np.full((len(V), 2), np.nan)
        top, t = P[:, 2].copy(), 0.0
        ix, crossed = np.arange(len(V)), np.zeros(len(V), bool)     # (the flights still up, packed: each row's
        while t < t_max and len(ix):                                 # arithmetic as the whole set's, bit for bit)
            u = V - self.wind
            a = G - self.k * np.linalg.norm(u, axis=1, keepdims=True) * u
            P1 = P + V * dt + 0.5 * a * dt * dt
            c = (np.sign(P[:, 0]) != np.sign(P1[:, 0])) & ~crossed
            if c.any():
                s = P[c, 0] / (P[c, 0] - P1[c, 0])
                cross[ix[c]] = (P[c] + s[:, None] * (P1[c] - P[c]))[:, 1:][:, ::-1]
                crossed |= c
            top[ix] = np.maximum(top[ix], P1[:, 2])
            down = P1[:, 2] < self.r
            V = V + a * dt
            if down.any():
                s = (P[down, 2] - self.r) / (P[down, 2] - P1[down, 2])
                land[ix[down]] = np.c_[(P[down] + s[:, None] * (P1[down] - P[down]))[:, :2], t + s * dt]
                up = ~down
                ix, crossed, P1, V = ix[up], crossed[up], P1[up], V[up]
            P = P1
            t += dt
        return land, top, cross

    def at_height(self, path, z):
        """(time, position, velocity) of path (path's list) where the ball's centre comes down through each height z
        (interpolated; nan where it does not)."""
        a = np.array([(t, *p, *v) for t, p, v in path if v[2] < 0][::-1]).reshape(-1, 7)    # (rising heights)
        f = [np.interp(z, a[:, 3], a[:, c], left=np.nan, right=np.nan) if len(a) > 1 else np.full(np.shape(z), np.nan)
             for c in range(7)]
        return f[0], np.stack(f[1:4], -1), np.stack(f[4:7], -1)

    def down_through(self, path, z):
        """(t, p, v) where the ball comes down through height z (interpolated), or None."""
        for (t0, p0, v0), (t1, p1, v1) in zip(path, path[1:]):
            if v1[2] < 0 and p0[2] >= z > p1[2]:
                s = (p0[2] - z) / (p0[2] - p1[2])
                return t0 + s * (t1 - t0), p0 + s * (p1 - p0), v0 + s * (v1 - v0)
        return None

    def launch(self, p0, target, apex):
        """The velocity that carries the ball from p0 to target (x, y, z) peaking `apex` m up (with drag): the
        drag-free answer, then a few corrections of the horizontal aim by where the ball actually comes down and of
        the climb by how high it actually goes."""
        p0, target = np.asarray(p0, float), np.asarray(target, float)
        apex = max(apex, p0[2] + 0.2, target[2] + 0.2)
        aim, rise = target.copy(), apex                  # the drag-free point and apex aimed at
        v = None
        for _ in range(6):
            vz = math.sqrt(2 * 9.81 * (rise - p0[2]))
            t = vz / 9.81 + math.sqrt(2 * max(0.0, rise - aim[2]) / 9.81)
            v = np.array([(aim[0] - p0[0]) / t, (aim[1] - p0[1]) / t, vz])
            path = self.path(p0, v, t_max=6.0, floor=target[2] - 1.0)
            got = self.down_through(path, target[2])
            if got is None:
                break
            miss, top = target[:2] - got[1][:2], max(q[1][2] for q in path)
            if np.linalg.norm(miss) < 0.05 and abs(apex - top) < 0.02:
                break
            aim[:2] += miss
            rise += apex - top
        return v

    def plate(self, v_in, v_out, m_eff=M_EFF):
        """(normal, speed along it) of a palm of effective mass m_eff that turns v_in into v_out: frictionless impulse,
        restitution e (the ball's normal speed changes by (1 + e) m_eff / (m_eff + m) of the palm's relative to it)."""
        v_in, v_out = np.asarray(v_in, float), np.asarray(v_out, float)
        d = v_out - v_in
        n = d / np.linalg.norm(d)
        return n, float(v_in @ n + np.linalg.norm(d) * (m_eff + self.m) / ((1 + self.e) * m_eff))


    def block_aim(self, B, v_in, h: int, target, court, rise=0.8, over=False, m_eff=None, normals=None,
                  v_s=None, swing=0.0):
        """A block's normal (a still palm of effective mass m_eff) for a ball whose centre meets it at B coming in at
        v_in, defending half h of the court (half length, half width, the net's top, the antennae's y): of the normals
        (BLOCK_ELEV x BLOCK_AZ) whose ball rises at least `rise` and comes down in our half (0.3 m inside its lines,
        0.5 m off the net, not crossing it), the most rise less 0.1 x the distance to target (x, y); else the most
        rise of those it sends over the net (inside the antennae, down in the other half 0.3 m inside its lines; an
        active block's at any rise, the clearest of the net up to RETURN_CLEAR, then nearest the half's middle); over:
        those over the net first; normals: these (unit, rows) in place of the grid; v_s: the palm's velocity (moving);
        swing: the palm's speed along each normal on top (m/s: an active block, plan.block_push; the palm then of
        effective mass PUSH_MEFF, at PUSH_SPEED x swing, as measured). (n, v_out, "pass" | "return") or None."""
        half_l, half_w, net_top, ant_y = court
        el, az = np.meshgrid(BLOCK_ELEV, BLOCK_AZ)
        N = np.c_[(np.cos(el) * np.cos(az)).ravel(), (np.cos(el) * np.sin(az)).ravel(), np.sin(el).ravel()] \
            if normals is None else np.atleast_2d(np.asarray(normals, float))
        v_in = np.asarray(v_in, float)
        m_eff = (PUSH_MEFF if swing else BLOCK_MEFF) if m_eff is None else m_eff
        un = N @ (v_in if v_s is None else v_in - np.asarray(v_s, float)) - PUSH_SPEED * swing
        N, un = N[un < 0], un[un < 0]
        V = v_in - ((1 + self.e) * m_eff / (m_eff + self.m) * un)[:, None] * N
        land, top, cross = self.fly(B, V, t_max=5.0)
        up = top - B[2] >= rise
        x, y = land[:, 0] * h, land[:, 1]
        inside = np.abs(y) <= half_w - 0.3
        own = up & np.isnan(cross[:, 0]) & (x >= 0.5) & (x <= half_l - 0.3) & inside
        ret = (up | bool(swing)) & (cross[:, 0] - self.r > net_top) & (np.abs(cross[:, 1]) + self.r < ant_y) & \
            (x <= -0.5) & (x >= 0.3 - half_l) & inside
        near = top - (0.1 if not swing else 1.0) * np.hypot(land[:, 0] - target[0], land[:, 1] - target[1])
                                                     # (an active block's passes all rise `rise`: the one nearest target)
        back = top if not swing else np.minimum(cross[:, 0] - self.r - net_top, RETURN_CLEAR) - \
            0.1 * np.hypot(land[:, 0] + h * half_l / 2, land[:, 1])     # (an active block's return: clear of the
                                                     # net by RETURN_CLEAR, then nearest the other half's middle)
        for kind, ok, score in (("return", ret, back), ("pass", own, near))[::1 if over else -1]:
            if ok.any():
                j = int(np.argmax(np.where(ok, score, -np.inf)))
                return N[j], V[j], kind
        return None


def rotations(a):
    """Rotations about z by each angle of a: (n, 3, 3)."""
    c, s = np.cos(a), np.sin(a)
    out = np.zeros((len(a), 3, 3))
    out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1], out[:, 2, 2] = c, -s, s, c, 1.0
    return out


def ball_out(contacts, v_in, m: float, e: float):
    """The ball's velocity after each contact (rows of a table, the frame of their points) for a ball coming in at
    v_in (one, or one per row; the same frame): the impulse law with each contact's effective mass (restitution e, the
    ball's mass m)."""
    n, vs, me = contacts[:, COLS["n"]], contacts[:, COLS["vs"]], contacts[:, COLS["m_eff"]]
    v_in = np.broadcast_to(np.asarray(v_in, float), vs.shape)
    un = np.einsum("ij,ij->i", v_in - vs, n)
    dv = np.where(un < 0, -(1 + e) * me / (me + m) * un, 0.0)
    return v_in + dv[:, None] * n


def over(land, top, cross, h: int, court, r: float, margin):
    """Flights (Flight.fly) from half h of court (half length, half width, the net's top, the antennae's y, the
    service line's distance from the net) that cross the net inside the crossing space (margin[1] above it and inside
    the antennae) and come down in the other half (margin[0] inside its lines)."""
    half_l, half_w, net_top, ant_y, _ = court
    x = -h * land[:, 0]
    return (cross[:, 0] - r - margin[1] > net_top) & (np.abs(cross[:, 1]) + r + margin[1] < ant_y) & \
        (x > margin[0]) & (x < half_l - margin[0]) & (np.abs(land[:, 1]) < half_w - margin[0])


def legal_service(land, top, cross, h: int, court, r: float, margin, apex: float):
    """over, and a legal service: rising to apex at least, coming down margin[0] past court[4] from the net."""
    return over(land, top, cross, h, court, r, margin) & (top >= apex) & (-h * land[:, 0] > court[4] + margin[0])


def serve_aim(flight, tab, at, target, toss, box, face: float, turn: float, judge, yaw=None, ready=None):
    """A server's strokes: of the contacts (tab, the robot's frame) whose ball (its centre a radius along the normal
    from the face point) is inside box (forward, left, up ranges), the ball tossed onto it (toss: where it rests in
    the robot's frame, how far above that it leaves the palm, the toss's height: no drag), the robot standing at `at`
    (x, y) turned to aim each at target (within turn of `face`; or facing yaw), those whose ball judge (Flight.fly's
    arrays -> the good ones) passes and (ready: s after the toss leaves the palm each contact can be made at the
    earliest) comes down there in time, nearest target first: [(its row, the heading, the ball's centre at the contact
    in the robot's frame)]."""
    b = tab[:, COLS["pt"]] + tab[:, COLS["n"]] * flight.r
    keep = np.flatnonzero(((b >= np.array(box)[:, 0]) & (b <= np.array(box)[:, 1])).all(axis=1))
    rest, rise, height = toss
    b, v0 = b[keep], math.sqrt(2 * 9.81 * height)
    t = (v0 + np.sqrt(np.maximum(v0 * v0 - 2 * 9.81 * (b[:, 2] - rest[2] - rise), 0.0))) / 9.81   # the fall onto it
    early = np.zeros(len(b), bool) if ready is None else t < np.asarray(ready, float)[keep]
    V = np.c_[(b[:, :2] - np.asarray(rest, float)[:2]) / t[:, None], v0 - 9.81 * t]
    vo = ball_out(tab[keep], V, flight.m, flight.e)
    at = np.asarray(at, float)
    psi = np.full(len(b), math.atan2(target[1] - at[1], target[0] - at[0]) if yaw is None else yaw)
    for _ in range(3 if yaw is None else 0):             # aimed from where the ball is met
        C = at + np.einsum("nij,nj->ni", rotations(psi)[:, :2, :2], b[:, :2])
        psi = np.arctan2(target[1] - C[:, 1], target[0] - C[:, 0]) - np.arctan2(vo[:, 1], vo[:, 0])
    C = at + np.einsum("nij,nj->ni", rotations(psi)[:, :2, :2], b[:, :2])
    land, top, cross = flight.fly(np.c_[C, b[:, 2]], np.einsum("nij,nj->ni", rotations(psi), vo))
    good = np.flatnonzero(judge(land, top, cross) & ~early &
                          (np.abs((psi - face + math.pi) % (2 * math.pi) - math.pi) < turn))
    return [(int(keep[j]), float((psi[j] + math.pi) % (2 * math.pi) - math.pi), b[j])
            for j in good[np.argsort(np.hypot(*(land[good, :2] - target).T))]]


def recipe_aim(flight, recs, at, target, judge, face: float, turn: float, yaw=None, tol: float = 0.1):
    """Two-hand services (recipes: the ball's state just after the contact in the robot's frame, point and v_out) of a
    robot standing at `at` (x, y) turned to aim each at target (within turn of `face`; or facing yaw, within tol of the
    recipe's own aim): those whose ball judge (Flight.fly's arrays -> the good ones) passes, nearest target first:
    [(the recipe's index, the heading)]."""
    P, V = np.array([r["point"] for r in recs], float), np.array([r["v_out"] for r in recs], float)
    at = np.asarray(at, float)
    psi = np.full(len(recs), math.atan2(target[1] - at[1], target[0] - at[0]))
    for _ in range(3):                                   # aimed from where the ball is met
        C = at + np.einsum("nij,nj->ni", rotations(psi)[:, :2, :2], P[:, :2])
        psi = np.arctan2(target[1] - C[:, 1], target[0] - C[:, 0]) - np.arctan2(V[:, 1], V[:, 0])
    near = np.ones(len(recs), bool) if yaw is None else np.abs((psi - yaw + math.pi) % (2 * math.pi) - math.pi) < tol
    heading = psi if yaw is None else np.full(len(recs), yaw)
    C = at + np.einsum("nij,nj->ni", rotations(heading)[:, :2, :2], P[:, :2])
    land, top, cross = flight.fly(np.c_[C, P[:, 2]], np.einsum("nij,nj->ni", rotations(heading), V))
    good = np.flatnonzero(near & judge(land, top, cross) &
                          (np.abs((heading - face + math.pi) % (2 * math.pi) - math.pi) < turn))
    return [(int(j), float((heading[j] + math.pi) % (2 * math.pi) - math.pi))
            for j in good[np.argsort(np.hypot(*(land[good, :2] - target).T))]]


def toss_aim(flight, p, at, z: float, yaw: float, height: float, rise: float) -> tuple:
    """A toss's dx, dy (the robot's frame, heading yaw: where the ball comes back down to the height it rests at, drag
    and wind aside) of the ball resting at p that bring it down through height z at `at` (x, y) in flight's wind: a
    toss of `height` leaving the palm `rise` above p."""
    v0 = math.sqrt(2 * 9.81 * height)
    v, p0 = np.array([0.0, 0.0, v0]), np.asarray(p, float) + [0.0, 0.0, rise]
    for _ in range(3):
        got = flight.down_through(flight.path(p0, v), z)
        if got is None:
            break
        v[:2] += (np.asarray(at, float) - got[1][:2]) / got[0]
    t = (v0 + math.sqrt(v0 * v0 + 2 * 9.81 * rise)) / 9.81                     # back at its rest height (no drag)
    c, s = math.cos(yaw), math.sin(yaw)
    return round(float((c * v[0] + s * v[1]) * t), 4), round(float((-s * v[0] + c * v[1]) * t), 4)


def attack_aim(flight, tab, path, target, judge, can):
    """An attacker's stroke at a ball on path: each contact (tab) with the robot turned to aim it at target and
    standing where it meets the ball; of those it can make (can(rows, times, stances) -> bool array: the walk and the
    stroke in time, the stance allowed) whose ball judge passes, the one landing nearest target: (its row, where to
    stand (x, y), the heading) or None."""
    b = tab[:, COLS["pt"]] + tab[:, COLS["n"]] * flight.r
    t, B, V = flight.at_height(path, b[:, 2])
    want = np.arctan2(target[1] - B[:, 1], target[0] - B[:, 0])
    psi = want.copy()
    for _ in range(2):                                   # aimed: the outgoing ball's azimuth
        vo = ball_out(tab, np.einsum("nij,nj->ni", rotations(-psi), V), flight.m, flight.e)
        psi = want - np.arctan2(vo[:, 1], vo[:, 0])
    R = rotations(psi)
    vo = np.einsum("nij,nj->ni", R, ball_out(tab, np.einsum("nij,nj->ni", rotations(-psi), V), flight.m, flight.e))
    stand = B[:, :2] - np.einsum("nij,nj->ni", R, b)[:, :2]
    ok = np.isfinite(t)
    ok[ok] = can(np.flatnonzero(ok), t[ok], stand[ok])
    if not ok.any():
        return None
    land, top, cross = flight.fly(B[ok], vo[ok])
    good = judge(land, top, cross)
    if not good.any():
        return None
    j = np.flatnonzero(ok)[good][np.argmin(np.hypot(*(land[good, :2] - target).T))]
    return int(j), stand[j], float((psi[j] + math.pi) % (2 * math.pi) - math.pi)


def meeting(flight, tab, pose, path, gap: float):
    """The contacts (tab) of a robot standing at pose (x, y, heading) whose ball the ball's path meets: it comes down
    through the contact's ball-centre height within gap (across) of it. (their rows, the times, where the ball is
    then, its velocity after the contact (the world's frame))."""
    R = np.array([[math.cos(pose[2]), -math.sin(pose[2]), 0.0], [math.sin(pose[2]), math.cos(pose[2]), 0.0],
                  [0.0, 0.0, 1.0]])
    b = tab[:, COLS["pt"]] + tab[:, COLS["n"]] * flight.r
    t, B, V = flight.at_height(path, b[:, 2])
    near = np.hypot(*(B[:, :2] - pose[:2] - b[:, :2] @ R[:2, :2].T).T) < gap
    j = np.flatnonzero(near)
    return j, t[j], B[j], ball_out(tab[j], V[j] @ R, flight.m, flight.e) @ R.T


# ------------------------------------------------------------------------------------------------ seeing the ball
NEAR = 0.9                                       # m: a ball closer to a camera is not used
RECEIVE_X = (1.5, 2.95)                          # m off the net: where our two receivers wait for a service, staggered
                                                 # (the one on y < 0 near, the other deep, as scripted.py's
                                                 # READY_STAGGER: a short service drops in about 1.5 s, too soon for a
                                                 # walk from deep; beach volleyball has no positional fault, FIVB 7.4);
                                                 # one robot (the team format): the deep spot
RECEIVE_Y = 0.7                                  # m: either side of the middle (the services come down mostly in the
                                                 # middle: L1 within 0.4 m of it, L2 1.3 m, L3 1.6 m)
DEFEND_X = 2.8                                   # m off the net: where our robots wait for the opponent's attack
HIDE = 0.9                                       # m: a ball this close to one of our trunks is not used (our arms)


def focal(cam) -> float:
    """A camera definition's focal length in pixels (pinhole, /spec)."""
    return 0.5 * cam["height"] / math.tan(math.radians(cam["fovy_deg"]) / 2)


def basis(cam):
    """(position, forward, right, up) of a camera definition (unit axes)."""
    pos, look = np.asarray(cam["pos"], float), np.asarray(cam["lookat"], float)
    fwd = (look - pos) / np.linalg.norm(look - pos)
    right = np.cross(fwd, np.asarray(cam.get("up", [0.0, 0.0, 1.0]), float))
    right /= np.linalg.norm(right)
    return pos, fwd, right, np.cross(right, fwd)


def rays(cam, uv):
    """The world rays (origin, unit directions) through pixels uv (n, 2) of a camera definition (pinhole, /spec)."""
    pos, fwd, right, up = basis(cam)
    f = focal(cam)
    d = fwd + np.outer((uv[:, 0] - cam["width"] / 2) / f, right) - np.outer((uv[:, 1] - cam["height"] / 2) / f, up)
    return pos, d / np.linalg.norm(d, axis=1, keepdims=True)


def ray(cam, u, v):
    o, d = rays(cam, np.array([[u, v]], float))
    return o, d[0]


def head_camera(spec, robot):
    """A head camera's pose for this robot state (/spec head_camera: in the trunk's frame; the trunk at the robot's
    (x, y, z) with its roll, pitch and heading: yaw plus the waist's yaw joint)."""
    hc = spec["head_camera"]
    R = rpy_mat(robot["roll"], robot["pitch"], robot["yaw"] + robot["joints"][WAIST_YAW])
    pos = np.array([robot["x"], robot["y"], robot["z"]]) + R @ hc["pos_in_trunk_m"]
    return {"pos": pos.tolist(), "lookat": (pos + R @ hc["forward_in_trunk"]).tolist(),
            "up": (R @ hc["up_in_trunk"]).tolist(), "fovy_deg": hc["fovy_deg"], "width": hc["width"],
            "height": hc["height"]}


def yellow(img):
    """The ball's yellow, lit or in its own shade (its lower half): green close to red (not the orange socks),
    little blue (not the sand, the bark or the leaves), not dark."""
    r, g, b = (img[..., i].astype(int) for i in range(3))
    return (r > 60) & (g > 0.75 * r) & (b < 0.35 * g)


SOCK_LENGTH, SOCK_STRIPES, SOCK_R, SOCK_TAPER, POLE_R = 1.8, 5, 0.18, 0.45, 0.05   # /spec windsocks
NET_HALF, NET_LOW, NET_HIGH = 3.35, 0.54, 1.58                                      # /spec net (and a margin)


def through_net(o, P):
    """Whether the sight line from o to each point P (..., 3) passes through the net (the plane x = 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s = o[0] / (o[0] - P[..., 0])
    y, z = o[1] + s * (P[..., 1] - o[1]), o[2] + s * (P[..., 2] - o[2])
    return (s > 0) & (s < 1) & (np.abs(y) <= NET_HALF) & (z >= NET_LOW) & (z <= NET_HIGH)


def orange(img):
    """The windsocks' orange, highlights included (not the red robots: those have less green)."""
    r, g, b = (img[..., i].astype(int) for i in range(3))
    return (r > 120) & (g > 0.33 * r) & (g < 0.65 * r) & (b < 0.22 * r)


def sock_samples():
    """The orange surface of a windsock in its own frame (x along it from the mouth): sample points, their normals
    and the areas they stand for (the sides of the orange stripes and their exposed ends)."""
    seg = SOCK_LENGTH / SOCK_STRIPES
    rad = [SOCK_R * (1 - SOCK_TAPER * (i + 0.5) / SOCK_STRIPES) for i in range(SOCK_STRIPES)]
    c, s = np.cos(np.arange(8) * math.pi / 4), np.sin(np.arange(8) * math.pi / 4)
    pts, nrm, area = [], [], []
    for i in range(0, SOCK_STRIPES, 2):
        r = rad[i]
        for a in (i + (np.arange(3) + 0.5) / 3) * seg:
            pts += [(a, r * ci, r * si) for ci, si in zip(c, s)]
            nrm += [(0.0, ci, si) for ci, si in zip(c, s)]
            area += [r * seg / 3 * math.pi / 4] * 8
        before = rad[i - 1] if i > 0 else 0.0
        after = rad[i + 1] if i + 1 < SOCK_STRIPES else 0.0
        for x, n, inner in ((i * seg, -1.0, before), ((i + 1) * seg, 1.0, after)):
            if inner < r:
                pts.append((x, 0.0, 0.0))
                nrm.append((n, 0.0, 0.0))
                area.append(math.pi * (r * r - inner * inner))
    return np.array(pts), np.array(nrm), np.array(area)


class WindReader:
    """The wind from the windsocks: the centre of the orange pixels near each sock's mouth against where a grid of
    winds (those /spec wind_max_m_s allows) would put it (the orange surface facing the camera, less what the pole hides); a nearer sock claims the
    pixels around its mouth first; what is seen through the net is left out on both sides, and so is a sock across
    the net from the camera and a sock cut by the image's edge."""

    def __init__(self, spec):
        self.socks = np.asarray(spec["windsocks"], float)
        full = spec["windsock_full_speed_m_s"]
        g = np.arange(-6.0, 6.01, 0.25)
        self.WX, self.WY = (a.ravel() for a in np.meshgrid(g, g))
        within = np.hypot(self.WX, self.WY) <= spec.get("wind_max_m_s", 6.0) + 1e-9   # (no wind beyond /spec's)
        self.WX, self.WY = self.WX[within], self.WY[within]
        head = np.arctan2(self.WY, self.WX)
        droop = np.radians(90.0 * (1.0 - np.minimum(np.hypot(self.WX, self.WY) / full, 1.0)))
        d = np.stack([np.cos(droop) * np.cos(head), np.cos(droop) * np.sin(head), -np.sin(droop)], -1)
        e1 = np.stack([np.sin(head), -np.cos(head), np.zeros_like(head)], -1)
        e2 = np.cross(d, e1)
        pts, nrm, self.area = sock_samples()
        basis = np.stack([d, e1, e2], -2)                                    # per wind: the sock's axes
        self.off = np.einsum("sk,wkj->wsj", pts, basis)                      # (winds, samples, 3)
        self.nrm = np.einsum("sk,wkj->wsj", nrm, basis)
        self.cost, self.used, self.heads = np.zeros(len(self.WX)), 0, 0   # heads: views from a head camera

    def predict(self, cam, top, mouth, radius, claimed=()):
        """Per wind of the grid: the centre (u, v) of the sock's orange seen by this camera, NaN if none; image
        circles `claimed` (centre, radius) by a nearer sock are left out, and so is what falls outside the image (our
        runner stands leaning about 0.25 rad forward: the sock's mouth is often above the view; counted, a sock
        blown away from the camera read as one blown towards it)."""
        P = top + self.off
        uv, depth = project(cam, P)
        inside = (uv[..., 0] >= 0) & (uv[..., 0] < cam["width"]) & (uv[..., 1] >= 0) & (uv[..., 1] < cam["height"])
        q = P - np.asarray(cam["pos"], float)
        dist = np.linalg.norm(q, axis=-1)
        w = self.area * np.maximum(0.0, -(self.nrm * q).sum(-1) / dist) / dist ** 2
        a = top[:2] - np.asarray(cam["pos"][:2], float)                      # the pole, seen from above
        s = (q[..., :2] @ a) / np.maximum((q[..., :2] ** 2).sum(-1), 1e-9)
        gap = np.linalg.norm(a - s[..., None] * q[..., :2], axis=-1)
        behind = (gap < POLE_R) & (s > 0) & (s < 1) & (cam["pos"][2] + s * q[..., 2] < top[2])
        behind |= through_net(np.asarray(cam["pos"], float), P)
        for c, r in claimed:
            behind |= np.hypot(*(uv - c).T).T < r
        w = np.where((depth > 0) & inside & (np.hypot(*(uv - mouth).T).T < radius) & ~behind, w, 0.0)
        tot = w.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (uv * w[..., None]).sum(1) / tot[:, None]

    def add(self, img, tiles, cams):
        for name, t in tiles.items():
            cam = cams.get(name)
            if cam is None:
                continue
            ys, xs = np.nonzero(orange(img[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]]))
            if not len(xs):
                continue
            pix = np.stack([xs + 0.5, ys + 0.5], -1)
            f = focal(cam)
            seen = [project(cam, top) for top in self.socks]
            claimed = []                                      # the nearer socks' circles: their pixels, not ours
            for k in sorted(range(len(self.socks)), key=lambda k: seen[k][1]):
                top, (mouth, depth) = self.socks[k], seen[k]
                if depth <= 0 or cam["pos"][0] * top[0] < 0:      # a sock across the net: half seen through it
                    continue
                scale = f / depth
                mine = np.hypot(*(pix - mouth).T) < 2.0 * scale
                for c, r in claimed:
                    mine &= np.hypot(*(pix - c).T) >= r
                near, others = pix[mine], list(claimed)
                claimed.append((mouth, 2.0 * scale))
                if len(near) < 4 or near.min() < 1 or (near > [t["width"] - 1, t["height"] - 1]).any():
                    continue
                o, d = rays(cam, near)
                near = near[~through_net(o, o + d * depth)]
                if len(near) < 4:
                    continue
                miss = np.hypot(*(self.predict(cam, top, mouth, 2.0 * scale, others) - near.mean(0)).T) / scale
                self.cost += np.minimum(np.nan_to_num(miss, nan=1.0) ** 2, 1.0)     # one odd view cannot rule
                self.used += 1
                self.heads += name.startswith("head")

    def wind(self):
        if not self.used:
            return 0.0, 0.0
        k = int(np.argmin(self.cost))
        return float(self.WX[k]), float(self.WY[k])


def project(cam, P):
    """Pixel (u, v) and depth of world point(s) P (..., 3) in a camera definition (pinhole)."""
    pos, fwd, right, up = basis(cam)
    q = np.asarray(P, float) - pos
    depth = q @ fwd
    f = focal(cam)
    return np.stack([cam["width"] / 2 + f * (q @ right) / depth, cam["height"] / 2 - f * (q @ up) / depth], -1), depth


class Tracker:
    """The ball since it was last hit: every camera ray that saw it (one or more a frame) and, after our own hit, the
    point and velocity our plan gave it (weighted as about 5 cm and 0.15 m/s), the last RECENT s of them fit by its
    position and velocity at their start under the flight model (gravity, drag in the wind: the bend of the last fit's path, so each fit is linear)
    in the player's wind (`base`). A fit too weak in position or velocity (one far camera alone) is not used. Reset
    when the ball leaves the fit (a hit). Every fifth frame of a flight seen for SPAN s or more, the same fit with the
    wind free as well (the player's wind a prior worth 1 / W_WIND rays' metres per m/s; how the bend moves with the
    wind): the wind this flight measured (`wind_fit`), if the rays fit it within FIT_RMS (no hit inside the flight)."""

    WINDOW, W_POINT, W_SPEED, S_MIN, W_WIND, SPAN, FIT_RMS, RECENT = 1.5, 0.3, 0.1, 0.04, 0.03, 0.6, 0.025, 0.7

    def __init__(self, flight):
        self.obs: list = []                     # (t, a point of the ray, I - d d^T)
        self.prior = None                       # (t, p, v) of our own hit
        self.base, self.flight = flight, object.__new__(Flight)   # the player's flight model; ours, its wind ours
        self.flight.__dict__.update(flight.__dict__)              # to set
        self.est = None                         # (the path [(t, p, v)] from t0 on, t0)
        self.seg = 0                            # which flight (one more at each reset)
        self.wind_fit = None                    # (flight, s of it seen, the wind it measured)

    def add(self, t, rays, hit=None):
        guess = self.at(t)
        if guess is not None and min(np.linalg.norm(np.cross(guess[0] - o, d)) for o, d in rays) > 0.4:
            self.obs, self.prior, self.seg = [], hit, self.seg + 1
        self.obs = [x for x in self.obs if t - x[0] < self.WINDOW]
        self.obs += [(t, o, np.eye(3) - np.outer(d, d)) for o, d in rays]
        if self.prior is not None and t - self.prior[0] >= self.WINDOW:
            self.prior = None
        self.est = self.solve()
        ts = self.frames()
        self.wind_fit = None
        if self.est is not None and ts[-1] - ts[0] >= self.SPAN and len(ts) % 5 == 0:
            w = self.solve(free=True)
            self.wind_fit = None if w is None else (self.seg, ts[-1] - ts[0], w)

    def frames(self) -> list:
        return sorted({x[0] for x in self.obs})

    def solve(self, free=False):
        """(path, t0) of the fit in the player's wind, or with free=True the wind of the fit with the wind free."""
        ts = self.frames()
        if len(ts) < 3 or ts[-1] - ts[0] < 0.06:
            return None
        if not free:                            # the recent flight only: the wind's error bends a long fit
            ts = [t for t in ts if t >= ts[-1] - self.RECENT] if ts[-1] - ts[0] > self.RECENT + 0.2 else ts
        t0, path, eye = min(ts[0], self.prior[0]) if self.prior else ts[0], None, np.eye(3)
        rows = [(t - t0, o, P) for t, o, P in self.obs if t >= ts[0]]
        if self.prior and self.prior[0] < ts[0] - self.RECENT:
            self.prior = None
        if self.prior:
            rows.append((self.prior[0] - t0, np.asarray(self.prior[1], float), self.W_POINT * eye))
        wind = self.flight.wind = np.array(self.base.wind, float)
        for _ in range(8):                      # gravity alone, then the bend of the last path with drag: until
                                                # the speed (and the wind) settle (the bend depends on them)
            if path is None or not free:
                S1 = S2 = np.zeros((1, 3, 3))
            else:                               # d(acceleration)/d(wind) along the path, integrated once, twice
                u = np.array([q[2] for q in path]) - wind
                sp = np.linalg.norm(u, axis=1)[:, None, None]
                M = self.flight.k * (sp * eye + u[:, :, None] * u[:, None, :] / np.maximum(sp, 1e-9))
                S1 = np.concatenate([np.zeros((1, 3, 3)), np.cumsum(M[:-1], axis=0) * 0.01])
                S2 = np.concatenate([np.zeros((1, 3, 3)), np.cumsum(S1[:-1], axis=0) * 0.01])

            def at(dt):                         # the path's departure from a straight line at dt, its rate, and
                if path is None:                # how both move with the wind (x, y)
                    return 0.5 * G * dt * dt, G * dt, S2[0][:, :2], S1[0][:, :2]
                k = min(int(round(dt / 0.01)), len(path) - 1)
                q, j = path[k], min(k, len(S2) - 1)
                return q[1] - path[0][1] - path[0][2] * dt, q[2] - path[0][2], S2[j][:, :2], S1[j][:, :2]
            n = 8 if free else 6
            A = [np.hstack([P, dt * P, P @ at(dt)[2]])[:, :n] for dt, o, P in rows]
            B = [P @ (o - at(dt)[0]) for dt, o, P in rows]
            if self.prior:
                b = at(self.prior[0] - t0)
                A.append(np.hstack([0 * eye, self.W_SPEED * eye, self.W_SPEED * b[3]])[:, :n])
                B.append(self.W_SPEED * (np.asarray(self.prior[2], float) - b[1]))
            if free:
                A.append(np.hstack([np.zeros((2, 6)), self.W_WIND * np.eye(2)]))
                B.append(self.W_WIND * (self.base.wind[:2] - wind[:2]))
            A, B = np.vstack(A), np.concatenate(B)
            if not (np.isfinite(A).all() and np.isfinite(B).all()):     # (a path that ran away: no fit)
                return None
            if np.linalg.svd(A[:, :6], compute_uv=False)[-1] < self.S_MIN:
                return None
            sol = np.linalg.lstsq(A, B, rcond=None)[0]
            dw = np.clip(sol[6:], -2.0, 2.0) if free and path is not None else np.zeros(2)
            settled = path is not None and np.linalg.norm(sol[3:6] - path[0][2]) < 0.01 and np.linalg.norm(dw) < 0.02
            wind = self.flight.wind = wind + np.array([*dw, 0.0])
            path = self.flight.path(sol[:3], sol[3:6], t_max=ts[-1] - t0 - 0.005, floor=-1e9)
            if settled:
                break
        if not free:
            return path, t0
        miss = [np.linalg.norm(P @ (o - path[min(int(round(dt / 0.01)), len(path) - 1)][1])) for dt, o, P in rows]
        return wind if math.sqrt(float(np.mean(np.square(miss)))) < self.FIT_RMS else None   # a clean flight only

    def fit(self):
        """(time of the last sighting, position, velocity) then, or None."""
        if self.est is None:
            return None
        path, t0 = self.est
        return t0 + path[-1][0], path[-1][1], path[-1][2]

    def at(self, t):
        f = self.fit()
        if f is None:
            return None
        t1, p, v = f
        dt = t - t1
        return p + v * dt + 0.5 * G * dt * dt, v + G * dt


def frame_time(view, t):
    """The time of an observation's newest image: its frames' step (eo-seat/1 frames: the images are the declared camera
    latency older than the state), else t (local play: the image and the state of one step)."""
    fr = (view.get("observation") or {}).get("frames") or []
    return max(f["step"] for f in fr) / RATE if fr else t


def back(robot, dt):
    """A robot's state dt s earlier, its pose moved back along its velocity (x, y, yaw): where its head camera was when
    the image was taken."""
    if dt <= 0:
        return robot
    return robot | {"x": robot["x"] - robot["vx"] * dt, "y": robot["y"] - robot["vy"] * dt,
                    "yaw": robot["yaw"] - robot["wz"] * dt}


def image_of(view):
    from PIL import Image
    obs = view["observation"]
    if not obs.get("image_png_b64"):
        return None, {}
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))
    return img, {t["camera"]: t for t in obs["tiles"]}


# ------------------------------------------------------------------------------------------------ the players
SERVE_APEX = 0.0                                 # m: no apex minimum (the official service rule)
SERVE_IN = (0.4, 0.3)                            # m: a two-hand service's ball lands this far inside the lines and
                                                 # passes this far above the net in our model (safe: the open loop's
                                                 # toss in a strong wind meets the palm a little off)
REFRESH = (0.35, 0.45)                           # s before a contact: the hit is planned again from the body now
                                                 # (high level: its swing starts LEAD steps later)
CORRECT = (0.4, 0.035)                           # s before a contact: low level: the swing planned again from the body
CORRECT_EVERY = 0.04                             # now, every this many s (the arbiter takes a plan per 20 ms)
WIND_READS = 4                                   # head-camera views of the windsocks before the server tosses
HALF_L, HALF_W = 4.2, 2.1                        # /spec court (8.4 x 4.2 m)
COURT = (HALF_L, HALF_W, 1.56, HALF_W, 0.0)         # /spec court and net: half length and width, the net's top, the
                                                 # antennae's y, the service line's distance from the net
SPOT_Y = 1.05                                    # m: our two robots' spots either side of the middle (/spec
                                                 # receivers)
LET_GO = 0.3                                     # m: the opponents' ball coming down out by more: let it
NET_CLEAR = 0.45                                 # m: no hit from a trunk closer to the net (its arms touch it)
ARM_KP, ARM_KD = 400.0, 10.0                     # low level: an arm plan's gains (within the arbiter's bound)
OPEN_KP = [300.0, 300.0, 300.0, 300.0, 100.0, 60.0, 60.0] * 2   # open control: our arm plans' gains, both arms (the
OPEN_KD = [6.0, 6.0, 6.0, 6.0, 2.0, 1.0, 1.0] * 2               # G1 body's servo gains, at which our strokes and
                                                 # services were fitted; a command without gains gets Unitree's softer
                                                 # deployment gains, /spec open_control)
SEND_S = 0.02                                    # wall s an act takes to reach the service
TAKEN_STEPS = 1.0                                # control steps from an observation's state to the step its act is
                                                 # taken at, beyond the thinking (measured on the live service)
WALK_EVERY = 0.1                                 # s: low level: a walking robot's rows planned again from where it is
PASS = (2.0, 0.0)                                # where a block we cannot send back goes (x off the net, y): our
                                                 # partner attacks from there
RISE = 0.8                                       # m: a block's ball rises at least this above the contact
PUSH_RISE = 1.2                                  # m: an active block's (scripted.py SWING_RISE)
IN = (0.3, 0.2)                                  # m: in our model a ball lands this far inside the lines and passes
                                                 # this far above the net (and the service's 4 m)
GAP = 0.04                                       # m: a stroke meets the ball whose centre passes this close (across)
SERVE_COLUMN = ((-0.6, 0.5), (-0.7, 0.1), (0.7, 1.45))   # where our service's stroke (the right arm's) may meet
                                                 # the ball (the robot's frame)
TOSS = 1.15                                      # m: our toss
SERVE_TURN = 0.7                                 # rad: the server turns at most this far off facing the net
SERVE_WIND = 1.5                                 # m/s: how far off its reading of the wind a two-hand service is chosen
                                                 # to be legal still (a windsock's reading in a strong wind)
SERVE_AT_S = 1.5                                 # s: low level, a two-hand service's rows this long after the
                                                 # whistle (as its recipes were rehearsed: servefit.SETTLES)
SERVE_WAIT_S = 3.0                               # s: low level, a two-hand service with no view of a windsock yet
                                                 # waits for one, its rows at most this long after the whistle (its
                                                 # contact ~0.75 s later, inside 12.4.4's 5 s): live, the first
                                                 # service of a match had none (wind 0 in a 5 m/s wind; cluster A, single
                                                 # L3 seed 2). Only then: waiting for 8 views (6030f52d5) served late
                                                 # and froze other readings (duel 67 of 73 legal, 90 of 90 without)


class Reference:
    KEEP_FACE = False                   # blocks with the robot facing the net (ref_block_plan face): OpenReference's
    PUSH = 0.0                          # m/s: an active block's swing first (ref_block_plan swing; 0: still palms only)

    def __init__(self, spec, seat, seed=0, skill=None):
        self.spec, self.seed, self.skill = spec, int(seed), skill
        self.high = spec.get("action_level") == "high"
        self.body = Body(spec["robot"])
        self.stand = spec["robot"]["walking"]["stand_trunk_m"]
        self.nav_lag = LAG                                             # the walker's lags (navigation's model)
        self.vmax = np.array([j["speed_rad_s"] for j in spec["robot"]["joints"]][15:])
        self.flight = Flight(spec["ball"] | {"air_density_kg_m3": spec["air_density_kg_m3"]})
        strokes = spec.get("strokes") or {}                            # the platform's strokes (high level: /spec;
        right = np.array(strokes.get("strokes", np.zeros((0, 12))), float).reshape(-1, 12)     # low level: our
        left = right.copy()                                                                     # skill's)
        for c in (COLS["pt"], COLS["n"], COLS["vs"]):
            left[:, c] *= [1.0, -1.0, 1.0]                                 # (the left arm's: mirrored)
        self.tables = {"right": right, "left": left}
        self.lead_s = strokes.get("windup_s", 0.4) + strokes.get("hold_s", 0.1)    # a stroke's windup and hold
        self.serves = spec.get("serves") or []                         # low level: our two-hand services (skill)
        self.side_cam = next((c for c in spec["cameras"] if c["name"] == "sideline"), None)   # (none: heads only)
        self.end_cams = {int(h): c for h, c in (spec.get("end_cameras") or {}).items() if h != "looks"}   # by half
        self.wind = WindReader(spec)
        self.sock_wind, self.flights = np.zeros(3), {}                 # the windsocks' reading; the ball's flights:
        self.rallies = 0                                               # (rally, flight) -> (s seen, the wind they
        self.serve_err, self.return_err = {}, {}                       # measured); our serves' (returns') landing
        self.new_rally()                                               # past their aim, per half (h): the next less
        self.points = (-1, 1)                                          # (points played, 1): a new point, a new service
        self.rate, self.seen, self.age, self.t_in = None, None, 0.0, 0.0  # the world's clock (clock)

    def new_rally(self):
        self.rallies += 1
        self.track, self.queue, self.ch = Tracker(self.flight), [], {}
        self.key, self.tossed, self.last_hitter, self.mode, self.zone = None, None, None, None, None
        self.serve_from = None                                         # where the tossed ball started
        self.shifted = None                                            # when the palm is upwind for the toss
        self.returned = None                                           # (h, aim, contact time) of our return until seen
        self.aimed = None                                              # (h, aim, contact time) of our serve until
                                                                       # it is seen (then False: once a rally)
        self.chasing, self.expect = None, None                  # expect: (t, ball, its velocity out) of our hit
        self.refreshed = None                                          # the hit planned again from the body now
        self.walked = {}                                               # when each robot's walk was last re-sent
        self.planned = {}                                              # who has (or had) each hit of this possession
        self.looking = {}                                              # the yaw each robot was last sent to face
        self.mine = set()                                              # the hits of this possession I took
        self.sent = {}                                                 # low level: robot -> (walk sent, arms sent)
        self.swings = {}                                               # skill: robot -> its hit's contact time
        self.strokes = {}                                              # low level: robot -> (contact time, the hit,
                                                                       # the arms at the contact, last corrected)
        self.serving, self.attack = None, None                         # our service's plan; our attack's

    # ------------------------------------------------------------------ the loop
    def act(self, view):
        st = view["state"]
        self.clock(view, st)
        if st.get("situation") == "between_rallies" or "robots" not in st:
            self.new_rally()
            return None
        service = (st["score"]["you"] + st["score"]["opponent"], 1)     # (the 1 keeps revision 13's random streams of
        if service != self.points:                                     # a first service: the same serves as then)
            self.points = service
            self.new_rally()
        t = st["time_s"]
        self.see(view, st, frame_time(view, t))
        if not self.queue:
            self.decide(st, t)
        for e, t_c in list(self.swings.items()):          # skill: the evaluated hit's corrections under way
            if t > t_c + 0.3 or e not in st["robots"]:
                del self.swings[e]
                continue
            body = self.skill.call("step", state=st["robots"][e] | {"t": t})
            if body:
                return dict(body, entity=e)
        for e in list(self.strokes):                       # low level: the swings corrected from the body now
            cmd = self.correct(st, e, t)
            if cmd is not None:
                return cmd
        while self.queue:                                  # the actions go out one per call: time them now
            item = self.queue.pop(0)
            if item["type"] == "rows":
                cmd = self.low(st, item["entity"])
                if cmd is None:
                    continue
                return cmd
            if item["type"] == "toss_rows":                # its rows from the next step (none skipped)
                e = item["entity"]
                self.sent.setdefault(e, [None, None])[1] = self.ch[e]["arms"]
                return {k: v for k, v in self.arm_plan(e, st["robots"][e], self.ch[e]["arms"]).items() if k != "k0"}
            if "at" in item:
                in_s = round(item.pop("at") - t - self.lag(), 4)
                if in_s < 0.06:
                    continue
                item["in_s"] = in_s
            if item["type"] == "hit" and not self.high:  # skill: the hit by the evaluated implementation
                e = item["entity"]
                self.swings[e] = t + item["in_s"]
                body = self.skill.call("hit", *(item[k] for k in ("in_s", "arm", "p", "n", "speed")),
                                       state=st["robots"][e] | {"t": t})
                if not body:
                    continue
                return dict(body, entity=e)
            return item
        return None if self.high else self.rewalk(st, t)

    def clock(self, view, st):
        """On a realtime service (its observations carry obs_id) the world goes on while the player thinks: the
        observation's age and the world's steps per wall second (measured between observations), for lag."""
        self.t_in, obs = time.monotonic(), view.get("observation") or {}
        if "obs_id" not in obs or "step" not in st:
            self.rate = None
            return
        if self.seen is not None and st["step"] > self.seen[0]:
            r = (st["step"] - self.seen[0]) / max(self.t_in - self.seen[1], 1e-3)
            self.rate = r if self.rate is None else 0.8 * self.rate + 0.2 * r
        self.seen, self.age = (st["step"], self.t_in), float(obs.get("obs_age_wall_s") or 0.0)

    def lag(self) -> float:
        """Game seconds from the observation's state to an act's arrival (its age, the thinking, SEND_S, and the
        step the service takes it at: TAKEN_STEPS, measured): a timed intent counts from its arrival. 0 off a
        realtime service (the world waits for the player)."""
        if not self.rate:
            return 0.0
        return ((self.age + time.monotonic() - self.t_in + SEND_S) * self.rate + TAKEN_STEPS) / RATE

    def low(self, st, e):
        """Low level: robot e's next command from its channels, one walk_plan: the walking rows of a new move (its
        navigation copy's commands, from their step) and the arm plan of a new swing (its copy of the planner's rows,
        from their step)."""
        ch, rob = self.ch.get(e, {}), st["robots"][e]
        sent = self.sent.setdefault(e, [None, None])
        walk, arms = ch.get("walk"), ch.get("arms")
        cmd = {"type": "walk_plan", "entity": e}
        if arms is not None and sent[1] is not arms and self.skill is None:
            sent[1] = arms
            cmd.update(self.arm_plan(e, rob, arms), type="walk_plan")
        if walk is not None and sent[0] is not walk:
            sent[0] = walk
            k0 = cmd.get("k0", walk[0])                    # (a swing lowered with the move: the same step)
            cmd.update(v=np.round(walk[1][max(0, k0 - walk[0]):], 3).tolist(), k0=k0)
        return cmd if len(cmd) > 2 else None

    def rewalk(self, st, t):
        """Low level: the walk of the robot whose rows are the oldest (at least WALK_EVERY), planned again from where
        it is now, around its partner (the walker follows with a lag the rows only model): the walk_plan, or None
        while every walking robot is at its spot, facing the way."""
        k = int(round(t * RATE))
        for _, e in sorted((ch["walk"][0], e) for e, ch in self.ch.items() if ch.get("nav") is not None
                           and e in st["robots"] and self.sent.get(e, [None])[0] is ch["walk"]):
            ch, rob = self.ch[e], self.robot(st, e)
            if k - ch["walk"][0] < WALK_EVERY * RATE:
                break
            nav, p = ch["nav"], np.array([rob["x"], rob["y"]])
            dist = float(np.linalg.norm(nav.goal - p))
            nav.there = dist < ARRIVED or nav.there and dist < LEAVE           # (as navigate's step)
            if nav.there and abs(wrap(nav.face - rob["yaw"])) <= nav.face_tol:
                continue
            nav.via = detour(p, nav.goal, [(r["x"], r["y"]) for f, r in st["robots"].items() if f != e])
            ch["walk"] = self.sent[e][0] = (k, rows(nav, rob, HORIZON))
            return {"type": "walk_plan", "entity": e, "v": np.round(ch["walk"][1], 3).tolist(), "k0": k}
        return None

    def arm_plan(self, e, rob, arms):
        """Low level: the plan command of robot e's swing rows (k0, rows): from step k0 (the world skips the rows of
        steps past by the time it arrives)."""
        k0, rows = arms
        q = np.array(rows)
        qd = np.clip(np.diff(np.vstack([rob["arm_targets"], q]), axis=0) * RATE, -self.vmax, self.vmax)
        gains = {"kp": OPEN_KP, "kd": OPEN_KD} if self.spec.get("open_control") else {"kp": ARM_KP, "kd": ARM_KD}
        return {"type": "plan", "entity": e, "groups": ["arms"], "q": q.round(4).tolist(),
                "qd": qd.round(3).tolist(), **gains, "k0": int(k0)}

    def correct(self, st, e, t):
        """Low level: robot e's swing planned again from its body now (its trunk sways and turns while the arms
        swing; the walk under way), every CORRECT_EVERY between CORRECT's times before the contact, the IK from the
        swing's posture at the contact: the plan command, or None."""
        t_c, cmd, seed, last = self.strokes[e]
        left = t_c - t
        if left < CORRECT[1] or e not in st["robots"]:
            del self.strokes[e]
            return None
        if left > CORRECT[0] or t - last < CORRECT_EVERY:
            return None
        self.strokes[e] = (t_c, cmd, seed, t)
        rob, ch, k = st["robots"][e], self.ch.setdefault(e, {}), int(round(t * RATE))
        w = ch.get("walk")
        walk = None if w is None else [list(r) for r in w[1][max(0, k - w[0]):]]
        swing, why = hit(self.body, rob, rob["arm_targets"], round(left, 4), cmd["arm"], cmd["p"], cmd["n"],
                         cmd["speed"], walk, loose=True, seed=seed)
        if why:
            return None
        ch["arms"] = self.sent.setdefault(e, [None, None])[1] = (k, swing)
        return self.arm_plan(e, rob, ch["arms"])

    def see(self, view, st, t):
        img, tiles = image_of(view)
        if img is None:
            return
        fixed = {"sideline": self.side_cam, "end": self.end_cams.get(st.get("half"))}     # the fixed cameras
        ago = st["time_s"] - t                                          # the image is this much older than the state
        cams = {name: fixed[name] if name in fixed else head_camera(self.spec, back(st["robots"][name[4:]], ago))
                for name in tiles if fixed.get(name) is not None or name[4:] in st["robots"]}
        if st["situation"] == "service" and (self.wind.used < 60 or self.wind.heads < 10):   # it holds all match
            self.wind.add(img, tiles, cams)
            self.sock_wind = np.array([*self.wind.wind(), 0.0])
            self.flight.wind = self.wind_now()
        if any(r["holding_ball"] for r in st["robots"].values()):     # on our palm: no flight to fit yet
            return
        guess = self.track.at(t)                        # about to meet one of our robots for our planned hit:
        if guess is not None and self.expect is not None and t < self.expect[0] - 0.02 and any(
                math.dist(guess[0], (r["x"], r["y"], r["z"] + 0.1)) < HIDE for r in st["robots"].values()):
            return                                      # its arms hide part of it from every camera; the flight so
                                                        # far tells where it is
        rays = []
        for name, cam in cams.items():                  # a ball cut by the edge or close (our own arms hide it) is
            tile = tiles[name]                          # left out: its centre would be off
            ys, xs = np.nonzero(yellow(img[tile["y"]:tile["y"] + tile["height"], tile["x"]:tile["x"] + tile["width"]]))
            if len(xs) < 2 or min(xs.min(), ys.min()) == 0 or xs.max() == tile["width"] - 1 \
                    or ys.max() == tile["height"] - 1:
                continue
            f = focal(cam)
            if f * self.flight.r / math.sqrt(len(xs) / math.pi) < NEAR:
                continue
            rays.append(ray(cam, xs.mean() + 0.5, ys.mean() + 0.5))
        if rays:
            self.track.add(t, rays, self.expect if self.expect and abs(t - self.expect[0]) < 0.3 else None)
            fit = self.track.wind_fit                                  # a long flight in play measured the wind
            if fit is not None and st["situation"] == "rally" and np.linalg.norm(fit[2] - self.sock_wind) < 3.0:
                self.flights[(self.rallies, fit[0])] = fit[1:]
                self.flight.wind = self.wind_now()

    def wind_now(self):
        """The wind: the windsocks' reading, and once three flights in play have measured it, their median (a flight
        that met the net or a hand on the way measures it wrong)."""
        if len(self.flights) < 3:
            span = sum(s for s, _ in self.flights.values())
            return (0.5 * self.sock_wind + sum(s * w for s, w in self.flights.values())) / (0.5 + span)
        return np.median(np.array([w for _, w in self.flights.values()]), axis=0)

    def robot(self, st, e) -> dict:
        """Robot e's state as the navigation reads it (OpenReference: with its own walking command in force)."""
        return st["robots"][e]

    # ------------------------------------------------------------------ intents
    def send(self, st, e, cmd):
        """Lower an intent into the robot's channels with the planner's copy (the reason if it cannot be done), and
        queue it: the intent itself (high level; a timed one carries its absolute time `at`) or the robot's next
        commands, made when they go out (low level: low)."""
        cmd = dict(cmd, entity=e)
        if cmd["type"] == "move":
            cmd["x"], cmd["y"] = round(float(np.clip(cmd["x"], -9.4, 9.4)), 4), round(float(np.clip(cmd["y"], -5.9, 5.9)), 4)
        if cmd["type"] != "toss" or not self.high:              # (the high level's toss: the platform's arms)
            why = self.lower(st, e, cmd, self.ch.setdefault(e, {}))
            if why:
                return why
        if cmd["type"] == "hit" and not self.high and self.skill is None:    # its corrections (correct)
            k0, swing = self.ch[e]["arms"]
            self.strokes[e] = (st["time_s"] + cmd["in_s"], cmd, swing[int(round(cmd["in_s"] * RATE)) - 1], -9.0)
        if self.high or (self.skill is not None and cmd["type"] == "hit"):
            if "in_s" in cmd:
                cmd["at"] = st["time_s"] + cmd.pop("in_s")
            self.queue.append(cmd)
        elif cmd["type"] == "toss":                                 # low level: its own arm tosses the ball
            self.queue.append({"type": "toss_rows", "entity": e})
        elif not any(q["type"] == "rows" and q["entity"] == e for q in self.queue):
            self.queue.append({"type": "rows", "entity": e})
        return None

    def lower(self, st, e, cmd, ch):
        """The planner's copy on channel dict ch (as the high level does it): None, or why it cannot be done."""
        rob, k = self.robot(st, e), int(round(st["time_s"] * RATE))
        if cmd["type"] == "move":
            nav = Navigator(self.spec["robot"]["walking"], cmd["x"], cmd["y"], None, cmd["yaw"], hold_face=True,
                            lag=self.nav_lag)
            ch["walk"], ch["nav"] = (k, rows(nav, rob, HORIZON)), nav
        elif cmd["type"] == "toss":
            got, why = toss(self.body, rob, rob["arm_targets"], cmd["height"])
            if why:
                return why
            ch["arms"] = (k, got)
        elif BLOCK_SPEED < cmd["speed"] <= SWING_MAX or cmd["arm"] == "both" or not (self.high or self.skill):
            w = ch.get("walk")                                 # an IK swing (a block or a stroke: the platform's or
            walk = None if w is None else [list(r) for r in w[1][max(0, k - w[0]):]]   # our skill's)
            lead = LEAD if self.high else 0                    # (the high level's swing starts LEAD steps on)
            swing, why = hit(self.body, rob, rob["arm_targets"], cmd["in_s"] - lead / RATE, cmd["arm"], cmd["p"],
                             cmd["n"], cmd["speed"], walk, clear=not self.high)     # (high: the platform checks)
            if why:
                return why
            ch["arms"] = (k + lead, swing)
        return None

    def together(self, st, e, cmds) -> bool:
        """Send a robot's intents all or none (a hit that fails would leave the robot moved to the wrong spot)."""
        ch = dict(self.ch.get(e, {}))
        if any(self.lower(st, e, dict(c, entity=e), ch) for c in cmds):
            return False
        for c in cmds:
            self.send(st, e, c)
        return True

    def decide(self, st, t):
        h, robots = st["half"], st["robots"]
        yaw = 0.0 if h < 0 else math.pi
        if self.zone is None:                                          # the team format's split: by the start spot
            self.zone = {e: (1.0 if r["y"] >= 0 else -1.0) for e, r in robots.items()}
        if st["situation"] == "service":
            if st["serving"] and st["server"] in robots:
                self.serve(st, st["server"], h, t)
            self.look(st, robots, h)
            return
        est = self.track.fit()
        if est is None:
            return
        t1, p, v = est
        path = self.flight.path(p, v)
        lag = t - t1
        seen = self.track.frames()                                     # our serve coming down over there, seen
        if self.aimed and path[-1][1][0] * h <= -0.5 and seen and seen[0] > self.aimed[2] and seen[-1] - seen[0] > .3:
            side, aim, _ = self.aimed                                  # since its contact: how far past the aim
            self.serve_err[side] = self.serve_err.get(side, 0.0) + 0.5 * (np.asarray(path[-1][1][:2]) - aim)
            self.aimed = False
        if self.returned and path[-1][1][0] * h <= -0.5 and seen and seen[0] > self.returned[2] and \
                seen[-1] - seen[0] > .3:                               # our return, the same (a hit errs alike)
            side, aim, _ = self.returned
            self.return_err[side] = self.return_err.get(side, 0.0) + 0.5 * (np.asarray(path[-1][1][:2]) - aim)
            self.returned = None
        if path[-1][1][0] * h <= -0.5:                                 # it comes down on the other half
            if self.mode != "defend" and self.last_hitter is not None:
                self.mode = "defend"
                for e, y in zip(sorted(robots), (SPOT_Y, -SPOT_Y)):
                    self.send(st, e, {"type": "move", "x": h * DEFEND_X, "y": y if len(robots) == 2 else SPOT_Y * self.zone[e],
                                      "yaw": yaw})
            return
        frames = self.track.frames()
        steady = len(frames) >= 5 and frames[-1] - frames[0] >= 0.15
        land = path[-1][1]
        if steady and st["your_hits"] == 0 and land[2] < 2 * self.flight.r and (
                abs(land[0]) > HALF_L + LET_GO or abs(land[1]) > HALF_W + LET_GO):
            if self.mode != "let":                                     # the opponents' ball comes down out (8.3):
                self.mode, self.key = "let", None                      # let it, out of its way (a touch, even of
                for e, y in zip(sorted(robots), (SPOT_Y, -SPOT_Y)):    # the body, makes it ours)
                    self.send(st, e, {"type": "move", "x": h * DEFEND_X,
                                      "y": y if len(robots) == 2 else SPOT_Y * self.zone[e], "yaw": yaw})
            return
        self.mode = None
        nxt = st["your_hits"] + 1
        if nxt == 1 and self.mine and self.key and self.key[1] != 1:
            self.mine = set()
        if nxt > 3 or not steady:
            return                                                           # (wait for a steady estimate)
        if nxt > 1 and self.attack is None and (self.key is None or self.key[1] != nxt):
            self.plan_attack(st, path, h, nxt, lag)
        if self.attack is not None:
            self.strike(st, path, lag)
            return
        old = self.key if isinstance(self.key, tuple) and self.key[1] == nxt else None   # our block of this touch
        done, chase = None, None
        for arm in ([old[3]] if old else []) + [a for a in ("right", "left") if not old or a != old[3]]:
            face, lean = (yaw, self.lean(robots)) if self.KEEP_FACE else (None, 0.0)
            plan, swing = None, 0.0
            for swing, rise in ((self.PUSH, PUSH_RISE),) * bool(self.PUSH) + ((0.0, RISE),):
                plan = ref_block_plan(self.body, self.flight, path, h, arm, (h * PASS[0], PASS[1]), COURT[:4],
                                      self.stand, True, rise, swing=swing, face=face, lean=lean)
                if plan is not None:
                    break
            if plan is None or plan[0] - lag < 0.3:
                continue
            t_c, centre, n, stand, face = plan
            if abs(stand[0]) > HALF_L + 2.0 or abs(stand[1]) > HALF_W + 3.0:   # far out: let it go
                return
            if abs(stand[0]) < NET_CLEAR:                                    # its arms would touch the net
                continue
            for who in self.candidates(robots, nxt, stand):
                if old and t_c - lag < 0.35 and (who, arm) != (old[0], old[3]):
                    continue                                                 # too late to change robot or arm
                chase = chase or (who, stand, face)
                if old and (who, arm) == (old[0], old[3]) and math.dist(centre, old[2]) < 0.05:
                    return                                                   # the same plan (no jitter)
                key = (who, nxt, tuple(float(x) for x in centre), arm)
                steps = [{"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": face},
                         {"type": "hit", "in_s": round(t_c - lag, 4), "arm": arm,
                          "p": [round(float(x), 4) for x in centre], "n": [round(float(x), 4) for x in n],
                          "speed": swing}]
                if self.together(st, who, steps):
                    done = (key, who)
                    self.expect = (t + t_c - lag, centre + n * (self.flight.r + 0.01), None)
                    break
            if done:
                break
        if done is None:
            if chase and old is None:                                        # no block in time from here: get closer
                who, stand, face = chase
                spot = (who, round(float(stand[0]) * 4) / 4, round(float(stand[1]) * 4) / 4)
                if spot != self.chasing:
                    self.chasing = spot
                    self.send(st, who, {"type": "move", "x": spot[1], "y": spot[2], "yaw": face})
            return
        key, who = done
        self.key, self.last_hitter = key, who
        self.planned = {1: who} if nxt == 1 else {**self.planned, nxt: who}
        self.mine = ({1} if nxt == 1 else self.mine | {nxt})
        for e in robots:
            if e != who:                                                     # the partner to where our pass goes
                self.send(st, e, {"type": "move", "x": h * (PASS[0] + 0.4),
                                  "y": PASS[1] - math.copysign(0.8, stand[1]), "yaw": yaw})

    def plan_attack(self, st, path, h, nxt, lag):
        """Our attack of touch nxt: where our robot (not the one of the last touch) stands for a stroke of the
        platform's (tactics.attack_aim on /spec strokes rest) that meets the ball and sends it at our aim in the other
        half in time (its walk, the stroke's lead, LEAD and our lag), the walk there; the stroke once it stands
        (strike)."""
        robots = st["robots"]
        if len(robots) > 1:
            who = next(e for e in sorted(robots) if e != self.planned.get(nxt - 1))
        else:
            who = sorted(robots)[0] if self.pick(robots, nxt, (0.0, 0.0)) else None
        if who is None or not len(self.tables["right"]):
            return
        rob, tab = robots[who], self.tables["right"]
        g = np.random.default_rng([self.seed, *self.points, nxt])
        target = np.array([-h * float(g.uniform(0.5 * HALF_L, HALF_L - 0.6)),
                           float(g.uniform(-HALF_W + 0.6, HALF_W - 0.6))])
        lead = tab[:, COLS["k"]] / RATE + self.lead_s + LEAD / RATE + lag

        def can(rows, t, stand):
            walk = np.hypot(stand[:, 0] - rob["x"], stand[:, 1] - rob["y"]) / 0.5 + 0.6
            return (t > walk + lead[rows]) & (h * stand[:, 0] > NET_CLEAR)
        got = attack_aim(self.flight, tab, path, target,
                         lambda land, top, cross: over(land, top, cross, h, COURT, self.flight.r, IN), can)
        if got is None:
            return
        _, stand, face = got
        self.attack = {"who": who, "h": h, "target": target, "stand": stand}
        self.key, self.last_hitter = (who, nxt, None, "right"), who
        self.planned = {**self.planned, nxt: who}
        self.mine = self.mine | {nxt}
        self.send(st, who, {"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": face})

    def strike(self, st, path, lag):
        """Our attack's stroke once its robot stands at its stance (stroke)."""
        a = self.attack
        rob = st["robots"].get(a["who"])
        if rob is None or math.hypot(rob["x"] - a["stand"][0], rob["y"] - a["stand"][1]) > 0.08 or \
                math.hypot(rob["vx"], rob["vy"]) > 0.1:
            return
        if self.stroke(st, a["who"], path, lag, "right", a["target"],
                       lambda land, top, cross: over(land, top, cross, a["h"], COURT, self.flight.r, IN)):
            self.attack = None

    def stroke(self, st, e, path, lag, arm, target, judge) -> bool:
        """Robot e's stroke of the platform's (its `arm`'s contacts of /spec strokes) at a ball on path from where it
        stands: of the contacts the ball meets (tactics.meeting, GAP) in time (the stroke's lead, LEAD, our lag), those
        whose ball judge passes, the one landing nearest target: the hit of its palm (its centre, normal and speed
        along it in the world) at the contact's moment. Whether it was sent."""
        rob, tab = st["robots"][e], self.tables[arm]
        rows, t, B, vo = meeting(self.flight, tab, np.array([rob["x"], rob["y"], rob["yaw"]]), path, GAP)
        ok = t - lag > tab[rows, COLS["k"]] / RATE + self.lead_s + LEAD / RATE
        land, top, cross = self.flight.fly(B, vo)
        good = np.flatnonzero(ok & judge(land, top, cross))
        if not len(good):
            return False
        j = good[np.argmin(np.hypot(*(land[good, :2] - target).T))]
        self.expect = (st["time_s"] + t[j] - lag, B[j], vo[j])
        return not self.send(st, e, self.palm_hit(rob, tab[rows[j]], arm, t[j] - lag))

    @staticmethod
    def palm_hit(rob, row, arm, in_s) -> dict:
        """The hit of a contact (a row of /spec strokes) of robot rob as it stands, in_s s from now."""
        R = rot_z(rob["yaw"])
        c, n, v = row[COLS["pt"]], row[COLS["n"]], row[COLS["vs"]]
        return {"type": "hit", "in_s": round(float(in_s), 4), "arm": arm,
                "p": [round(float(x), 4) for x in np.array([rob["x"], rob["y"], 0.0]) + R @ (c - FACE * n)],
                "n": [round(float(x), 4) for x in R @ n], "speed": round(float(v @ n), 4)}

    def look(self, st, robots, h):
        """Before our service: while few head-camera views of the windsocks are in, the server's partner turns to our
        half's sock (the sideline camera reads the wind too, less well across its view); the receivers of the
        opponent's service wait RECEIVE_X off the net, facing it."""
        own = self.wind.socks[np.argmin(self.wind.socks[:, 0] * h < 0)][:2]                 # the sock on our half
        for e, r in robots.items():
            if st["serving"] and e == st["server"]:
                continue
            if not st["serving"]:                       # receiving: wait RECEIVE_X off the net (a walking G1 has
                near = len(robots) == 2 and self.zone[e] < 0     # no time to cross the half for a service)
                x = h * RECEIVE_X[0 if near else 1]
                y = RECEIVE_Y * self.zone[e] if len(robots) == 2 else r["y"]
                if math.hypot(r["x"] - x, r["y"] - y) > 0.1 and self.looking.get(e) != ("receive", x, y):
                    self.looking[e] = ("receive", x, y)
                    self.send(st, e, {"type": "move", "x": x, "y": y, "yaw": 0.0 if h < 0 else math.pi})
                continue
            read = st["serving"] and self.wind.heads < 10
            yaw = math.atan2(own[1] - r["y"], own[0] - r["x"]) if read else (0.0 if h < 0 else math.pi)
            turn = abs((yaw - r["yaw"] + math.pi) % (2 * math.pi) - math.pi)
            if turn > 0.05 and self.looking.get(e) != round(yaw, 2):
                self.looking[e] = round(yaw, 2)
                self.send(st, e, {"type": "move", "x": r["x"], "y": r["y"], "yaw": yaw})

    @staticmethod
    def lean(robots) -> float:
        """How far our robots' trunks lean forward now (rad; their mean pitch, within LEAN)."""
        return float(np.clip(np.mean([r.get("pitch", 0.0) for r in robots.values()]), *LEAN))

    def candidates(self, robots, nxt, stand):
        """Who may take hit nxt, in order: the first hit by whoever already has it, then the nearer robot."""
        if len(robots) == 1 or nxt > 1:
            who = self.pick(robots, nxt, stand)
            return [] if who is None else [who]
        near = sorted(robots, key=lambda e: math.hypot(robots[e]["x"] - stand[0], robots[e]["y"] - stand[1]))
        mine = self.key[0] if self.key and self.key[1] == 1 else None
        return ([mine] if mine in robots else []) + [e for e in near if e != mine]

    def pick(self, robots, nxt, stand):
        """Who takes hit nxt: the nearer robot the first, then the other one (a third hit, if one is needed: the
        first again). In the team format (one robot): the first in my zone (both near the middle: neither knows what
        the other sees); the second if I did not take the first; a third if I did."""
        ents = sorted(robots)
        if len(ents) == 1:
            e = ents[0]
            mine = {1: stand[1] * self.zone[e] >= -0.25, 2: 1 not in self.mine, 3: 1 in self.mine}[nxt]
            return e if mine else None
        if nxt == 1:
            return min(ents, key=lambda e: math.hypot(robots[e]["x"] - stand[0], robots[e]["y"] - stand[1]))
        return next((e for e in ents if e != self.planned.get(nxt - 1)), ents[0])

    def serve_two(self, st, e, h, t):
        """Low level, our service with two hands (a recipe of our own: servefit.py, rehearsed under open control): the
        wind read first; of the recipes whose ball our model sends in from where the server stands, facing as it does
        (recipe_aim: a turn on its feet would change how the stroke meets the ball), in its reading of the wind and in
        that reading SERVE_WIND off each way if any are, the most robust (the share of legal services in its
        rehearsals), the nearest our aim of those; at SERVE_AT_S after the whistle (as rehearsed:
        FALCON's stance settled) its rows as one arm plan, open loop (serve_rows: the left palm's toss, its velocity
        made up for the wind's drift until the contact, while the right arm winds up and strikes); with no view of
        a windsock yet it waits for one, its rows as late as SERVE_WAIT_S after the whistle."""
        rob = st["robots"][e]
        if self.key == "serve" or not (rob["holding_ball"] and rob["tossed_s"] is None):
            return
        clock = st["service_clock_s"]                                  # (counts down from 5 s at the whistle)
        if self.wind.heads == 0 and clock > 5.0 - SERVE_WAIT_S or clock > 4.5:
            return
        judge = lambda land, top, cross: legal_service(land, top, cross, h, COURT, self.flight.r, SERVE_IN,  # noqa
                                                       SERVE_APEX + SERVE_IN[1])
        if self.key is None:                                           # the recipe
            g = np.random.default_rng([self.seed, *self.points, 0])
            aim = np.array([-h * float(g.uniform(2.1, 3.5)), float(g.uniform(-1.05, 1.05))])

            def legal(d):                                              # (as it faces now, the wind read d off)
                fl = Flight(self.spec["ball"] | {"air_density_kg_m3": self.spec["air_density_kg_m3"]},
                            self.flight.wind[:2] + d)
                return recipe_aim(fl, self.serves, (rob["x"], rob["y"]), aim - self.serve_err.get(h, 0.0), judge,
                                  0.0 if h < 0 else math.pi, SERVE_TURN, rob["yaw"], math.pi)
            got = legal(np.zeros(2))
            for d in ((-SERVE_WIND, 0.0), (SERVE_WIND, 0.0), (0.0, -SERVE_WIND), (0.0, SERVE_WIND)):
                safe = {j for j, _ in legal(np.array(d))}
                got = [x for x in got if x[0] in safe] or got          # (legal in every wind of the spread if any)
            if not got:
                return
            j = max(got, key=lambda x: round(self.serves[x[0]].get("robust", 0.0), 2))[0]
            self.key, self.serving = "turn", {"aim": aim, "yaw": rob["yaw"], "rec": j}
        s = self.serving
        if abs((rob["yaw"] - s["yaw"] + math.pi) % (2 * math.pi) - math.pi) > 0.03:
            self.key = None                                            # (it has turned since: chosen again)
            return
        if clock > 5.0 - SERVE_AT_S + 0.005:
            return                                                     # (its rows at SERVE_AT_S)
        rec, R = self.serves[s["rec"]], rot_z(rob["yaw"])
        v, T = R @ np.array(rec["v_toss"]), (rec["k_c"] - rec["k_toss"]) / RATE - 0.1
        p0 = self.held(rob)[1] + [0.0, 0.0, 0.1]                       # (about where and when the ball leaves)
        still = Flight(self.spec["ball"] | {"air_density_kg_m3": self.spec["air_density_kg_m3"]})
        drift = self.flight.path(p0, v, t_max=T)[-1][1] - still.path(p0, v, t_max=T)[-1][1]
        Q, QD, why = serve_rows(own_module("strokes"), self.body, rob, rob["arm_targets"], np.array(rec["params"]),
                                rec["n_windup"], rec["n_hold"], rec["k_toss"], v - drift / (T * TOSS_GAIN), self.vmax)
        if why:
            return
        self.key, self.aimed = "serve", (h, s["aim"], t + rec["k_c"] / RATE)
        self.queue.append({"type": "plan", "entity": e, "groups": ["arms"], "q": np.round(Q, 4).tolist(),
                           "qd": np.round(QD, 3).tolist(),
                           **({"kp": OPEN_KP, "kd": OPEN_KD} if self.spec.get("open_control") else {})})

    def serve(self, st, e, h, t):
        """Our service: the wind read first (a light ball drifts) and the robots settled; the server turns to aim a
        stroke of its right arm (tactics.serve_aim on /spec strokes: met where the ball tossed from its right palm
        comes down, in time), its palm tosses the ball there (tactics.toss_aim), and once the ball has left the palm
        the hit of that contact goes out, timed by the toss as planned."""
        if not self.high and self.serves:
            return self.serve_two(st, e, h, t)
        rob, tab = st["robots"][e], self.tables["right"]
        if self.key == "toss" and rob["tossed_s"] is not None:          # the ball has left the palm: the stroke
            self.key = "serve"
            self.send(st, e, self.palm_hit(rob, tab[self.serving["row"]], "right", self.aimed[2] - t))
            return
        if not (rob["holding_ball"] and rob["tossed_s"] is None) or self.key in ("toss", "serve") or not len(tab):
            return
        if self.wind.heads < WIND_READS and st["service_clock_s"] > 2.0 or st["service_clock_s"] > 4.5:
            return
        rest = self.held(rob)[1]
        rise, t_rel = toss_release(TOSS)
        judge = lambda land, top, cross: legal_service(land, top, cross, h, COURT, self.flight.r, IN,  # noqa: E731
                                                       SERVE_APEX)
        if self.key is None:                                           # where to aim, the heading
            g = np.random.default_rng([self.seed, *self.points, 0])
            aim = np.array([-h * float(g.uniform(2.65, 3.5)), float(g.uniform(-1.05, 1.05))])
            ready = tab[:, COLS["k"]] / RATE + self.lead_s + (LEAD + 5) / RATE + self.lag()
            got = serve_aim(self.flight, tab, (rob["x"], rob["y"]), aim - self.serve_err.get(h, 0.0),
                            (rot_z(-rob["yaw"]) @ (rest - [rob["x"], rob["y"], 0.0]), rise, TOSS), SERVE_COLUMN,
                            0.0 if h < 0 else math.pi, SERVE_TURN, judge, ready=ready)
            if not got:
                return
            self.key, self.serving = "turn", {"aim": aim, "yaw": got[0][1], "row": got[0][0], "ball": got[0][2]}
            self.send(st, e, {"type": "move", "x": rob["x"], "y": rob["y"], "yaw": got[0][1]})
            return
        s = self.serving
        if abs((rob["yaw"] - s["yaw"] + math.pi) % (2 * math.pi) - math.pi) > 0.03 or abs(rob["wz"]) > 0.1:
            return                                                     # turning
        R = rot_z(rob["yaw"])
        at = np.array([rob["x"], rob["y"]]) + R[:2, :2] @ s["ball"][:2]
        dx, dy = toss_aim(self.flight, rest, at, s["ball"][2], rob["yaw"], TOSS, rise)
        v0 = math.sqrt(2 * 9.81 * TOSS)
        t_up = (v0 + math.sqrt(v0 * v0 + 2 * 9.81 * rise)) / 9.81
        path = self.flight.path(rest + [0.0, 0.0, rise], np.r_[R[:2, :2] @ [dx, dy] / t_up, v0])
        t_c = float(self.flight.at_height(path, np.array([s["ball"][2]]))[0][0]) + t_rel
        self.key, self.serve_from, self.aimed = "toss", rest, (h, s["aim"], t + t_c)
        self.send(st, e, {"type": "toss", "height": TOSS, "dx": dx, "dy": dy})

    def held(self, rob):
        """(the left palm's centre, the held ball's centre) of robot rob now (its arm angles)."""
        c, nrm, _, _ = self.body.fk(*torso_frame(rob, [rob["x"], rob["y"], rob["z"], rob["yaw"]]), TOSS_SIDE,
                                    rob["joints"][15:22])
        nrm = nrm if nrm[2] >= 0 else -nrm                             # the palm's upward face
        return c, c + nrm * (self.flight.r + self.body.chain[TOSS_SIDE]["palm_half"][1])

    def review(self, reply):
        return "reference: rally over", "track the ball, receive, set, attack"


def load_own(name: str, tag: str):
    """A fresh module of our reference's own file <name>.py (lowlevel/reference; in a task solution/skill): its copy of
    the stroke library (strokes.py) and its hit, never the platform's (camera only: no import of the simulator's); or
    its walking, runner/runner.py with its weights (the platform-trained running policy, which our reference brings as
    any player program may bring its own controller: in a task solution/runner, sport.toml [modes.low] oracle_files)."""
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, "skill"), os.path.join(here, "lowlevel", "reference"), os.path.join(here, "runner")):
        f = os.path.join(d, f"{name}.py")
        if os.path.isfile(f):
            break
    else:
        raise FileNotFoundError(f"{name}.py: not in solution/skill, lowlevel/reference or runner")
    mod = type(sys)(f"bv_open_{name}_{tag}")
    mod.__file__ = f
    with open(f) as fh:
        exec(compile(fh.read(), f, "exec"), mod.__dict__)
    return mod


@functools.cache
def own_module(name: str):
    """load_own, once (a library without memory: the stroke library)."""
    return load_own(name, "shared")


class LocalSkill:
    """Our reference skill (the toolkit-only hit: lowlevel/reference/hit.py; in a task solution/skill/hit.py) called in
    the player's own process: a library of the open reference's program, not a skill of the platform's."""

    def __init__(self, spec, tag="ref"):
        self.mod = load_own("hit", tag)             # a fresh module per player (its memory is its own)
        self.spec = spec

    def call(self, fn, *args, state):
        f = getattr(self.mod, fn, None)
        return None if f is None else f(*args, state=state, spec=self.spec)


# ------------------------------------------------------------------------------------------------ our own body control
WAIST_J = slice(12, 15)               # /spec robot joints order: the waist (ARMS above is the arm count)
BRACE = True                        # a server stands braced (its legs held at the stance, stiff) until after its stroke;
                                    # False: on the runner, standing
BRACE_KP, BRACE_KD = 8.0, 3.0       # the braced legs' gains: the runner's x these (at the runner's own gains a still
                                    # stance falls within 1.3 s; x 8 stands)
BRACE_AFTER = 0.4                   # s: a server stays braced this long after its stroke's contact
ROWS = 16                           # rows per joints command (one per control step; the last holds if the next is late:
                                    # on the live service at x1 a command came every 8 steps, p90 13, with 4 rows the
                                    # arms stopped between them and the toss and the stroke went astray)
DECIDE_EVERY = 5                    # control steps between two of the reference's decisions (local play: its act; the
                                    # live service: its camera thread's thinks, at most one per DECIDE_EVERY steps: a think
                                    # at every frame took the interpreter from the control thread, 11-20 ms of every 10)
LOCAL_DELAY = 1                     # local play: steps from the state a command was made on to the step it takes
                                    # effect, as on the live service at x1 (there it is measured)
RX_POLICY = True                    # their service received by our copy of the receiving policy (lowlevel/reference/
                                    # receiver.py, task 42's: the coordinator's decision of 11-02, Chi item 82), both
                                    # robots from their service's situation to our first touch, on our camera estimate
SECOND_POLICY = True                # our receive's pass played by our copy of the second touch's policy (lowlevel/
                                    # reference/second.npz, task 42's: the coordinator's decision of 11-03, with Chi
                                    # item 82): once the receiver is chosen the partner walks to SECOND_SPOT; from our
                                    # first touch it is the policy's, on our camera estimate, until SECOND_AFTER s after
                                    # the next touch (at most SECOND_MAX s); the decisions wait meanwhile
SECOND_SPOT = (1.0, 0.0)            # m (off the net, y): where the partner waits for the pass (the policy's start)
SECOND_CLEAR = 0.8                  # m: the spot moved along y this far from where the service comes down, if nearer
SECOND_AFTER, SECOND_MAX = 0.3, 3.0     # s
TORSO_ON_PELVIS = (-0.0039635, 0.0, 0.044)   # m: torso_link's origin in waist_yaw_link (the pelvis turned by the waist's
                                    # yaw): the observation's z is the trunk's, the policy reads the pelvis's


class Legs:
    """One robot's legs under our own program (no walking policy is given): our runner (runner/runner.py, the
    platform-trained running policy, the same weights as the scripted pair's) every 20 ms from the robot's own sensors
    carried forward to the step its targets take effect, its command rate-limited as the platform installs it
    (runner.CAP, runner.ACCEL); or braced: the stance at BRACE_KP x the runner's gains."""

    def __init__(self, mod):
        self.pol = mod.Runner(cap=mod.CAP)
        self.step_max = np.asarray(mod.ACCEL, float) / RATE
        self.reset()

    def reset(self):
        """A placed robot: the runner afresh (its history fills from the next tick), standing."""
        self.pol.reset()
        self.cmd = np.zeros(3)                     # the walking command in force (rate-limited)
        self.k = None                              # the step of the last command update
        self.tick_k = None                         # the effect step of the runner's last targets
        self.prev = self.cur = (-1, self.pol.default.copy())   # (from step, the 12 leg targets): the last two
        self.braced = False

    def at(self, j):
        """The leg targets in force at step j."""
        return self.cur[1] if j >= self.cur[0] else self.prev[1]

    def update(self, rob, want, k, eff, brace):
        """At the state of step k (rob): the walking command towards `want` over the steps since the last update; the
        runner's targets taking effect at step eff, every 2 control steps (rob carried forward to then); or the
        braced stance from eff."""
        n = 1 if self.k is None else max(0, k - self.k)
        self.k = k
        self.cmd = self.cmd + np.clip(np.asarray(want, float) - self.cmd, -n * self.step_max, n * self.step_max)
        if brace:
            if not self.braced:
                self.braced, self.prev, self.cur = True, self.cur, (eff, self.pol.default.copy())
            return
        if self.braced:                            # off the brace: the runner afresh from the body now
            self.braced, self.tick_k = False, None
            self.pol.reset()
        if self.tick_k is not None and eff < self.tick_k + 2:
            return
        dt = (eff - k) / RATE
        q = np.asarray(rob["joints"], float) + np.asarray(rob["joint_speeds"], float) * dt
        g = np.asarray(rob["pelvis_gyro"], float)
        quat = quat_turn(np.asarray(rob["pelvis_quat"], float), g * dt)
        self.prev, self.cur = self.cur, (eff, self.pol.step(quat, g, q, rob["joint_speeds"], self.cmd).copy())
        self.tick_k = eff


def quat_turn(q, w):
    """Quaternion q (w, x, y, z) turned by the body-frame rotation vector w (rad)."""
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return q
    u = w / a
    r = np.r_[math.cos(a / 2), u * math.sin(a / 2)]
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                     w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1])


class Arms:
    """One robot's arm targets by control step: its plans (from step k0: rows of q, qd, tau and gains), a later one
    taking over from its k0 (waiting.py's rule); before the first, and after the last row, holding."""

    def __init__(self, hold, kp, kd):
        self.plans = []                            # [(k0, q, qd, tau, kp, kd)], by k0
        self.hold = (np.asarray(hold, float), np.asarray(kp, float), np.asarray(kd, float))

    def add(self, k0, body, kp, kd):
        q = np.asarray(body["q"], float)
        rows = lambda x: None if x is None else np.broadcast_to(np.asarray(x, float), q.shape)  # noqa: E731
        gain = lambda x, d: np.broadcast_to(np.asarray(d if x is None else x, float), (14,))     # noqa: E731
        plan = (int(k0), q, rows(body.get("qd")), rows(body.get("tau")), gain(body.get("kp"), kp),
                gain(body.get("kd"), kd))
        self.plans = [p for p in self.plans if p[0] < plan[0]][-1:] + [plan]   # (one before it: until its k0)

    def at(self, j):
        """(q, qd, tau, kp, kd) of the arms at step j (qd, tau None when the plan has none)."""
        live = [p for p in self.plans if p[0] <= j]
        if not live:
            return self.hold[0], None, None, self.hold[1], self.hold[2]
        k0, q, qd, tau, kp, kd = live[-1]
        i = min(j - k0, len(q) - 1)
        last = j - k0 >= len(q)
        return q[i], (None if qd is None or last else qd[i]), (None if tau is None else tau[i]), kp, kd


class OpenReference(Reference):
    """The low level's oracle under open robot control (sport.toml [modes.low] oracle_class): the Reference's
    decisions driving every joint from its own program, as a player's program must (no walking policy, no skill is
    given: [seat.low] policies = []). Its legs: our runner (Legs; runner/runner.py, brought as a player program brings
    its own controller), walking by its own navigation copy's commands, a server braced; its arms: the hits made in its
    own process by our reference skill (LocalSkill: arm plans with their torques fed forward), the toss and the
    two-hand services (Arms). One joints command per robot (all 29 targets, ROWS steps ahead) at every control step.
    On the live service (play: UPDATE v0.1 3.5) a control thread sends them at every step from the state of the act's
    own reply, carried forward to the step they take effect; a camera thread perceives each new frame and decides.
    In local play (act) one robot's command per call, the robots in turn (every 2 steps each: the runner's 20 ms),
    the decisions every DECIDE_EVERY steps."""

    KEEP_FACE = True                    # (our runner turns and walks badly at once: a block met turning missed it)
    PUSH = 3.0                          # (a still palm sends a service dropping at 6-8 m/s up 0.2 m: e about 0.3)

    def __init__(self, spec, seat, seed=0):
        skill = LocalSkill(spec, f"{seat}_{id(self)}")             # (its strokes: our skill's, as /spec strokes)
        self.run = own_module("runner")
        robot = dict(spec["robot"], walking={**spec["robot"]["walking"], **self.run.WALKING})   # (our runner's)
        super().__init__(dict(spec, robot=robot, strokes=skill.mod.strokes_spec(), serves=skill.mod.serves_spec()),
                         seat, seed, skill=skill)
        self.nav_lag = self.run.LAG
        pd = (spec.get("open_control") or {}).get("pd") or {}
        n = len(spec["robot"]["joints"])
        self.kp0 = np.asarray(pd.get("kp", [0.0] * n), float)        # the platform's gains (a command without any)
        self.kd0 = np.asarray(pd.get("kd", [0.0] * n), float)
        self.ff = bool(pd.get("feedforward"))
        self.legs, self.arms = {}, {}                                # robot -> Legs, Arms (the control layer)
        self.brace_until = {}                                        # robot -> the last braced step
        self.placed = None                                           # (score, situation) seen: a new placement
        self.decided, self.turn = None, 0                            # local play: the last decision's step; whose
        self.delay = LOCAL_DELAY                                     # steps from a state to its command's effect
        self.live, self.sends = False, {}                            # live service (play): robot -> its service
                                                                     # plan (live_plan)
        self.rx, self.rx_pols = None, {}                             # their service: the policy's state while it
                                                                     # plays (receiving; False once it handed over);
                                                                     # robot -> its Receiver
        self.sp, self.sp_pol = None, None                            # the second touch's policy: its state while it
                                                                     # plays (second; False once done); its network

    # ------------------------------------------------------------------ the decisions
    def robot(self, st, e) -> dict:
        lg = self.legs.get(e)
        return st["robots"][e] if lg is None else st["robots"][e] | {"walk": [float(x) for x in lg.cmd]}

    def new_rally(self):
        super().new_rally()
        if hasattr(self, "arms"):
            self.arms, self.brace_until, self.sends = {}, {}, {}
            self.rx, self.sp = None, None

    def think(self, view):
        """The Reference's perception and decisions (its act) into the robots' channels: walks (ch walk), arm plans
        (Arms), the server's brace; nothing is sent here."""
        st = view["state"]
        self.clock(view, st)
        if st.get("situation") == "between_rallies" or "robots" not in st:
            self.new_rally()
            return
        service = (st["score"]["you"] + st["score"]["opponent"], 1)
        if service != self.points:
            self.points = service
            self.new_rally()
        t = st["time_s"]
        k = int(round(t * RATE))
        sp = self.second(st)
        if sp is not None and "seg" not in sp:             # our touch: the tracker leaves the service's flight (on
            tr = self.track                                # its own it waits for rays 0.4 m off that path and, with
            tr.obs, tr.prior, tr.est, tr.seg = [], None, None, tr.seg + 1   # no fit of it, never left: a fit of
            sp["seg"] = tr.seg - 1                         # both, or none; here, on the thread that feeds it)
        self.see(view, st, frame_time(view, t))
        if not self.queue and sp is None:                  # (the second touch's policy plays: the decisions wait;
            self.decide(st, t)                             # a plan made just before its hand-over, dropped then)
        for e, t_c in list(self.swings.items()):          # our skill's corrections of a hit under way
            if t > t_c + 0.3 or e not in st["robots"]:
                del self.swings[e]
                continue
            body = self.skill.call("step", state=st["robots"][e] | {"t": t, "step": k})
            if body:
                self.plan(st, e, body, k + 1)
        while self.queue:
            item = self.queue.pop(0)
            e = item.get("entity")
            if e not in st["robots"] or item["type"] == "rows":   # (rows: the walk is read from ch walk)
                continue
            if item["type"] == "toss_rows":                # its rows from the next step (none skipped)
                body = self.arm_plan(e, st["robots"][e], self.ch[e]["arms"])
                body.pop("k0")
                self.plan(st, e, body, k + 1)
            elif item["type"] == "hit":                    # our skill's hit, timed from this state
                in_s = round(item.pop("at") - t, 4)
                if in_s < 0.06:
                    continue
                self.swings[e] = t + in_s
                body = self.skill.call("hit", in_s, *(item[x] for x in ("arm", "p", "n", "speed")),
                                       state=self.standing(st, e, item) | {"t": t, "step": k})
                if body:
                    self.plan(st, e, body, k + 1)
            elif item["type"] == "plan":                   # a two-hand service's rows (serve_two)
                if self.live:                              # (live: to the platform as one plan: live_plan; into
                    self.sends[e] = dict(item, k1=k + 1)   # Arms once it is taken, begin)
                else:
                    self.plan(st, e, item, k + 1)
                if self.aimed:
                    self.brace_until[e] = int(round((self.aimed[2] + BRACE_AFTER) * RATE))
        self.rewalk_all(st, k)

    def standing(self, st, e, item) -> dict:
        """Robot e's state for our skill's hit `item`: a block's, active or not (its arm on the trunk as it stands
        then; an active one's corrections from the trunk as it is, our skill's step) on the trunk
        where its walk ends, leaning as it does now (our runner stands leaning forward about 0.25 rad), turned to face
        the way (decide sends a block with the walk to its spot: from the trunk as it is now, a block of a ball still
        out of reach has no arm); a stroke's as it is (its corrections follow)."""
        rob, nav = st["robots"][e], self.ch.get(e, {}).get("nav")
        if nav is None or item["arm"] == "both" or abs(item["speed"]) > SWING_MAX:
            return rob
        turn = 0.0 if nav.face is None else nav.face - rob["yaw"]
        w, x, y, z = rob["pelvis_quat"]                    # (wxyz) turned about the world's z by `turn`
        c, s = math.cos(turn / 2), math.sin(turn / 2)
        return rob | {"x": float(nav.goal[0]), "y": float(nav.goal[1]),
                      "pelvis_quat": [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]}

    def plan(self, st, e, body, k0):
        """An arm plan of robot e (its rows from step k0, or the body's own k0) into its Arms."""
        if self.arms.get(e) is None:
            self.arms[e] = Arms(st["robots"][e]["arm_targets"], OPEN_KP, OPEN_KD)
        self.arms[e].add(body.get("k0", k0), body, OPEN_KP, OPEN_KD)

    def rewalk_all(self, st, k):
        """Every walking robot's rows planned again from where it is now, at least WALK_EVERY apart (around its
        partner), until it is at its spot facing the way."""
        for e, ch in self.ch.items():
            if ch.get("nav") is None or ch.get("walk") is None or e not in st["robots"] \
                    or k - ch["walk"][0] < WALK_EVERY * RATE:
                continue
            nav, rob = ch["nav"], self.robot(st, e)
            p = np.array([rob["x"], rob["y"]])
            dist = float(np.linalg.norm(nav.goal - p))
            nav.there = dist < ARRIVED or nav.there and dist < LEAVE
            if nav.there and abs(wrap(nav.face - rob["yaw"])) <= nav.face_tol:
                continue
            nav.via = detour(p, nav.goal, [(r["x"], r["y"]) for f, r in st["robots"].items() if f != e])
            ch["walk"] = (k, rows(nav, rob, HORIZON))

    # ------------------------------------------------------------------ the control layer
    def placement(self, st) -> bool:
        """Whether the robots were placed since the last state (a new rally): their legs and arms afresh."""
        mark = (st.get("score", {}).get("you"), st.get("score", {}).get("opponent"),
                st.get("situation") == "between_rallies")
        new = mark != self.placed
        self.placed = mark
        return new

    def command(self, st, e, k, first):
        """Robot e's joints command from the state st (step k), its rows from step `first` (where it takes effect):
        the legs (Legs, their targets new from k + delay), the waist held, the arms (Arms)."""
        rob = st["robots"][e]
        if rob.get("fallen"):
            self.legs.pop(e, None)                     # (stood up again: afresh)
            return None
        lg = self.legs.get(e)
        if lg is None:
            lg = self.legs[e] = Legs(self.run)
            lg.waist = np.asarray(rob.get("targets", rob["joints"])[WAIST_J], float)
        rp = self.receiving(st)
        if rp is not None and not self.to_spot(st, e, rp):
            return self.rx_command(st, e, k, first, rp, lg)
        sp = self.second(st)
        if sp is not None and e == sp["who"]:
            return self.second_command(st, e, k, first, sp, lg)
        ar = self.arms.get(e)
        if ar is None:
            ar = self.arms[e] = Arms(rob["arm_targets"], OPEN_KP, OPEN_KD)
        ch = self.ch.get(e, {})
        w, want = ch.get("walk"), np.zeros(3)
        if w is not None and 0 <= k - w[0] < len(w[1]):
            want = np.asarray(w[1][k - w[0]], float)
        brace = BRACE and (st.get("situation") == "service" and st.get("serving") and st.get("server") == e
                           or k <= self.brace_until.get(e, -1))
        lg.update(rob, want, k, k + self.delay, brace)
        kp_l, kd_l = lg.pol.kp * (BRACE_KP if lg.braced else 1.0), lg.pol.kd * (BRACE_KD if lg.braced else 1.0)
        Q, QD, TAU = [], [], []
        for j in range(first, first + ROWS):
            qa, qda, taua, kp_a, kd_a = ar.at(j)
            Q.append(np.r_[lg.at(j), lg.waist, qa])
            QD.append(np.r_[np.zeros(15), np.zeros(14) if qda is None else qda])
            TAU.append(np.r_[np.zeros(15), np.zeros(14) if taua is None else taua])
            if j == first:
                kp, kd = np.r_[kp_l, self.kp0[WAIST_J], kp_a], np.r_[kd_l, self.kd0[WAIST_J], kd_a]
        cmd = {"type": "joints", "entity": e, "q": np.round(Q, 4).tolist(), "qd": np.round(QD, 3).tolist(),
               "kp": np.round(kp, 3).tolist(), "kd": np.round(kd, 3).tolist()}
        if self.ff:
            cmd["tau"] = np.round(TAU, 3).tolist()
        return cmd

    # ------------------------------------------------------------------ their service: the receiving policy
    def receiving(self, st):
        """Their service (RX_POLICY): from the service's hit (the rally's first state) until our first touch, both
        robots are our receiving policy's: its state then; None otherwise (handed over: the arms and the waist held
        where the policy left them, the decisions' plans from then on). Not from the toss: the policy, trained from
        0.4 s before the hit, turns the robots away over the 2 s the ball can rest on the server's palm, and our
        head cameras then lose the ball (11-02: 3 % of the services touched with the cameras)."""
        if not RX_POLICY or self.rx is False:
            return None
        sit = st.get("situation")
        if self.rx is None:
            if sit != "rally" or st.get("serving") or st.get("your_hits", 0) > 0:
                return None
            self.rx = {"who": None, "out": {}, "t": {}}
        if sit not in ("service", "rally") or st.get("your_hits", 0) > 0:
            rp = self.rx
            for e, out in rp["out"].items():                          # (handed over from its last rows)
                self.hand_over(e, out)
            self.rx = False
            if rp.get("set") is not None and sit == "rally" and st.get("your_hits") == 1:
                self.sp = {"who": rp["set"], "rcv": rp["who"], "t0": st["time_s"], "touch": None, "out": None,
                           "t": None}
                for e in (rp["set"], rp["who"]):                      # (the receiver stands; the decisions' last
                    self.ch.get(e, {}).pop("walk", None)              # plans dropped)
                self.attack, self.swings = None, {}
            return None
        return self.rx

    def hand_over(self, e, out):
        """Robot e from a policy's last rows (out: (k0, walk, rows)) to the decisions: the waist and arms held there."""
        rows = out[2]
        if e in self.legs:
            self.legs[e].waist = rows[1][:3].copy()
        self.arms[e] = Arms(rows[1][3:], OPEN_KP, OPEN_KD)

    def to_spot(self, st, e, rp) -> bool:
        """(SECOND_POLICY) Whether robot e, the receiver's partner once the receiver is chosen, has left the receiving
        policy for SECOND_SPOT (moved along y off where the service comes down, if near; the decisions' moves of it
        held: send): its walk there from then (the decisions' channels)."""
        if not SECOND_POLICY or rp["who"] is None or e == rp["who"] or len(st["robots"]) < 2:
            return False
        if rp.get("set") != e:
            rp["set"] = e
            if e in rp["out"]:
                self.hand_over(e, rp["out"].pop(e))
            h = st["half"]
            spot = np.array([h * SECOND_SPOT[0], SECOND_SPOT[1]])
            land = rp.get("land")
            if land is not None and np.linalg.norm(spot - land) < SECOND_CLEAR:
                spot[1] = land[1] + (SECOND_CLEAR if spot[1] >= land[1] else -SECOND_CLEAR)
            self.send(st, e, {"type": "move", "x": float(spot[0]), "y": float(spot[1]),
                              "yaw": 0.0 if h < 0 else math.pi}, own=True)
        return True

    def kept(self) -> set:
        """Robots the decisions may not move now: the partner on its way to SECOND_SPOT, both while the second touch's
        policy plays."""
        out = set()
        if isinstance(self.rx, dict) and self.rx.get("set") is not None:
            out.add(self.rx["set"])
        if isinstance(self.sp, dict):
            out |= {self.sp["who"], self.sp["rcv"]}
        return out

    def send(self, st, e, cmd, own=False):
        if not own and e in self.kept():
            return "held for the second touch"
        return super().send(st, e, cmd)

    def second(self, st):
        """The second touch's policy (SECOND_POLICY): its state from our receive until SECOND_AFTER s after the next
        touch (your_hits no longer 1: ours, or the ball theirs) or SECOND_MAX s; None otherwise (handed over to the
        decisions from its last rows)."""
        sp = self.sp
        if not isinstance(sp, dict):
            return None
        if st.get("situation") != "rally":              # (the rally over: the placement starts the robots afresh;
            self.sp = False                             # a policy row after it knocked the next server's ball)
            return None
        t = st["time_s"]
        if sp["touch"] is None and st.get("your_hits") != 1:
            sp["touch"] = t
        if t - sp["t0"] < SECOND_MAX and (sp["touch"] is None or t - sp["touch"] < SECOND_AFTER):
            return sp
        if sp["out"] is not None:
            self.hand_over(sp["who"], sp["out"])
        self.sp = False
        return None

    def second_ball(self, st):
        """Our own pass as the second touch's policy sees it: our camera estimate now, once steadily seen since our
        touch (5 frames over 0.15 s, as rx_ball) since the tracker began our pass's flight (think, at the hand-over;
        11-03, without it the partner saw the pass in 62 of 151 plays and touched it 17 times); None before."""
        frames = self.track.frames()
        if (self.track.fit() is None or len(frames) < 5 or frames[-1] - frames[0] < 0.15
                or self.track.seg <= self.sp.get("seg", math.inf)):
            return None
        return self.track.at(st["time_s"])

    def second_command(self, st, e, k, first, sp, lg):
        """The partner's joints command while the second touch's policy plays (as rx_command: a policy step every 2
        control steps, its rows from `first`, the last held)."""
        if self.sp_pol is None:
            mod = own_module("receiver")
            self.sp_pol = mod.Receiver(os.path.join(os.path.dirname(mod.__file__), "second.npz"))
        pol, rob = self.sp_pol, st["robots"][e]
        if sp["out"] is None:
            pol.reset(np.r_[lg.waist, rob["arm_targets"]])
        else:
            pol.raw, pol.cmd, pol.ub = (x.copy() for x in sp["st"])
        if sp["out"] is None or k - sp["t"] >= 2:
            sp["t"] = k
            walk, rows = pol.act(pol.observe(self.rx_state(rob), self.second_ball(st), st["half"]))
            sp["out"], sp["st"] = (first, walk, rows), (pol.raw.copy(), pol.cmd.copy(), pol.ub.copy())
        walk = sp["out"][1]
        k0, _, rows = sp["out"]
        lg.update(rob, walk, k, k + self.delay, False)
        Q = [np.r_[lg.at(j), rows[min(max(j - k0, 0), 1)]] for j in range(first, first + ROWS)]
        kp, kd = np.r_[lg.pol.kp, pol.ub_kp], np.r_[lg.pol.kd, pol.ub_kd]
        cmd = {"type": "joints", "entity": e, "q": np.round(Q, 4).tolist(), "qd": np.zeros((ROWS, len(kp))).tolist(),
               "kp": np.round(kp, 3).tolist(), "kd": np.round(kd, 3).tolist()}
        if self.ff:
            cmd["tau"] = np.zeros((ROWS, len(kp))).tolist()
        return cmd

    def rx_ball(self, st, e, rp):
        """The ball as robot e's policy sees it: our camera estimate now ((p, v): Tracker.at), once the service is in
        flight and steadily seen (5 frames over 0.15 s, as decide), coming down on our half, given to the robot nearer
        where it comes down; None for the other and before."""
        if st.get("situation") != "rally":
            return None
        frames = self.track.frames()
        est = self.track.fit()
        if est is None or len(frames) < 5 or frames[-1] - frames[0] < 0.15:
            return None
        if rp["who"] is None:
            land = self.flight.path(est[1], est[2])[-1][1]
            if land[0] * st["half"] <= -0.5:
                return None
            rp["who"] = min(st["robots"], key=lambda f: math.hypot(st["robots"][f]["x"] - land[0],
                                                                     st["robots"][f]["y"] - land[1]))
            rp["land"] = np.asarray(land[:2], float)
        return self.track.at(st["time_s"]) if e == rp["who"] else None

    def rx_state(self, rob) -> dict:
        """Robot rob's state as the receiving policy reads it (Receiver.robot_state's): the pelvis's height from the
        trunk's (TORSO_ON_PELVIS), its vertical speed taken as 0 (the policy reads the horizontal ones)."""
        w, x, y, z = rob["pelvis_quat"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        q = np.asarray(rob["joints"], float)
        c, s = math.cos(q[WAIST_J][0]), math.sin(q[WAIST_J][0])
        dx, dy, dz = TORSO_ON_PELVIS
        off = R @ np.array([c * dx - s * dy, s * dx + c * dy, dz])
        return {"pos": np.array([rob["x"], rob["y"], rob["z"] - off[2]]), "R": R,
                "gyro": np.asarray(rob["pelvis_gyro"], float), "vel": np.array([rob["vx"], rob["vy"], 0.0]),
                "wz": float(rob["wz"]), "q": q, "dq": np.asarray(rob["joint_speeds"], float)}

    def rx_command(self, st, e, k, first, rp, lg):
        """Robot e's joints command while the receiving policy plays: a policy step every 2 control steps (its walking
        command to our runner, the waist and arms' two rows at its gains), the rows from `first`, the last held."""
        pol = self.rx_pols.get(e)
        if pol is None:
            pol = self.rx_pols[e] = own_module("receiver").Receiver()   # (its weights beside it: receiver.npz)
        rob = st["robots"][e]
        if e not in rp["out"]:
            pol.reset(np.r_[lg.waist, rob["arm_targets"]])
        if e not in rp["out"] or k - rp["t"][e] >= 2:
            rp["t"][e] = k
            walk, rows = pol.act(pol.observe(self.rx_state(rob), self.rx_ball(st, e, rp), st["half"]))
            rp["out"][e] = (first, walk, rows)
        else:
            walk = rp["out"][e][1]
        k0, _, rows = rp["out"][e]
        lg.update(rob, walk, k, k + self.delay, False)
        Q = [np.r_[lg.at(j), rows[min(max(j - k0, 0), 1)]] for j in range(first, first + ROWS)]
        kp, kd = np.r_[lg.pol.kp, pol.ub_kp], np.r_[lg.pol.kd, pol.ub_kd]
        cmd = {"type": "joints", "entity": e, "q": np.round(Q, 4).tolist(), "qd": np.zeros((ROWS, len(kp))).tolist(),
               "kp": np.round(kp, 3).tolist(), "kd": np.round(kd, 3).tolist()}
        if self.ff:
            cmd["tau"] = np.zeros((ROWS, len(kp))).tolist()
        return cmd

    def live_plan(self, st, e, k):
        """Live service, robot e at the state st (step k): the two-hand service's rows (sends, from serve_two) as one
        arm plan act without k0 the first time: the platform runs them all from the step it takes it, whatever the
        act's delay (as joints rows each command started 1-3 steps late or early at random, a palm at 11 m/s 11-33 cm
        off: half the x1 services missed; a plan with k0 that came late lost its first rows). False while the plan
        runs (a joints command would replace it); None otherwise: its joints command as usual (also once the
        platform's arm targets left the plan's rows: then the same rows go on from Arms as joints)."""
        p = self.sends.get(e)
        if p is None:
            return None
        if "sent" not in p:
            p["sent"] = k
            return {x: p[x] for x in ("type", "entity", "groups", "q", "qd", "kp", "kd") if x in p}
        if "k0" not in p:
            return False
        j = k - p["k0"]
        if j >= len(p["q"]):
            self.sends.pop(e, None)
            return None
        if j >= 2 and np.abs(np.asarray(p["q"][j - 2:j + 2]) - st["robots"][e]["arm_targets"]).max(axis=1).min() > 0.02:
            self.unplanned(st, e, k, f"not followed at row {j}")
            return None
        return False

    def begin(self, st, e, k0):
        """Robot e's service rows from step k0 (row 0 then) in our copy (Arms), the contact's time and the brace
        moved to match."""
        p = self.sends.get(e)
        if p is None:
            return
        shift, p["k0"] = k0 - p.get("k0", p["k1"]), k0
        self.plan(st, e, p, k0)
        if self.aimed:
            self.aimed = (*self.aimed[:2], self.aimed[2] + shift / RATE)
            self.brace_until[e] = int(round((self.aimed[2] + BRACE_AFTER) * RATE))

    def unplanned(self, st, e, k, why):
        """Robot e's service plan refused or left by the platform: its rows as joints from step k + 1, from the row
        nearest where its arms' targets are."""
        import sys as _sys
        p = self.sends.get(e)
        if p is None:
            return
        i = int(np.argmin(np.abs(np.asarray(p["q"]) - st["robots"][e]["arm_targets"]).max(axis=1)))
        print(f"service plan of {e} {why}: joints from row {i}", file=_sys.stderr, flush=True)
        self.begin(st, e, k + 1 - i)
        self.sends.pop(e, None)

    def act(self, view):
        """Local play (a call every control step): the decisions every DECIDE_EVERY steps, then one robot's command,
        the robots in turn; the delay to the live service's emulated (its rows from now, new targets from
        LOCAL_DELAY steps on)."""
        st = view["state"]
        if st.get("situation") == "between_rallies" or "robots" not in st:
            self.think(view)
            self.placement(st)
            return None
        if self.placement(st):
            self.legs, self.arms = {}, {}
        k = int(round(st["time_s"] * RATE))
        if self.decided is None or k - self.decided >= DECIDE_EVERY or k < self.decided:
            self.decided = k
            self.think(view)
        ents = sorted(st["robots"])
        for _ in ents:
            e = ents[self.turn % len(ents)]
            self.turn += 1
            cmd = self.command(st, e, k, k)
            if cmd is not None:
                return cmd
        return None

    def play(self, c):
        """The x1 HTTP loop (core/client.py main calls it after start; UPDATE v0.1 3.5): the control thread sends one
        batch of every robot's joints command per control step, from the state of the act's own reply (status when
        there is none), each command's rows from the step it takes effect (the act's delay, measured from the replies)
        and the runner's state carried forward to then; the camera thread perceives each new frame and decides (think)."""
        import json as _json
        import sys as _sys
        import threading
        import time as _time
        _sys.setswitchinterval(0.0005)                 # (the control thread is not kept waiting behind the planning)
        try:
            period = float(((c.call("spec") or {}).get("timing") or {}).get("period_s") or 0.01)
        except Exception:  # noqa: BLE001
            period = 0.01
        stop, eye = threading.Event(), type(c)(c.base, c.seat)
        self.think_s, delays = [], []                  # diagnostics: the wall time of each think; the act's delays
        self.live, plans = True, []                    # plans: each service plan's first row's step - its send step

        def see():
            seen = None
            while not stop.is_set():
                try:
                    v = eye.call("observe", {})
                except Exception:  # noqa: BLE001  (a dropped connection: try again)
                    _time.sleep(0.2)
                    continue
                now = v.get("now") or {}
                if now.get("done"):
                    break
                ob = v.get("observation") or {}
                fr = ob.get("frames") or []
                key = (fr[-1].get("step") if fr else None, now.get("step"))
                if now.get("world") == "running" and key != seen:
                    seen = key
                    t0 = _time.monotonic()
                    try:
                        self.think({"state": now, "observation": ob})
                    except Exception as exc:  # noqa: BLE001  (a decision's fault: the control goes on)
                        print(f"think: {type(exc).__name__}: {exc}", file=_sys.stderr, flush=True)
                    dt = _time.monotonic() - t0
                    self.think_s.append(dt)
                    _time.sleep(max(0.0, DECIDE_EVERY * period - dt))
                else:
                    _time.sleep(0.2 * period)
        th = threading.Thread(target=see, daemon=True)
        th.start()
        last_k, nxt, sent = None, None, []             # sent: the steps of the states our acts were made on
        falls, down = {}, {}                           # diagnostics: each robot's falls (fallen in the states seen)
        try:
            while True:
                now = nxt if nxt is not None else c.call("status")
                nxt = None
                if now.get("done"):
                    return now
                if now.get("http_status") or now.get("world") is None:
                    _time.sleep(0.05)
                    continue
                if now.get("world") == "frozen":
                    if now.get("phase") == "review" and not (now.get("ready") or {}).get(c.seat):
                        why, plan = self.review(now)
                        c.call("ready", {"why": why, "plan": plan})
                    _time.sleep(0.1)
                    continue
                k = now.get("step")
                if k == last_k:
                    _time.sleep(0.2 * period)
                    continue
                last_k = k
                if now.get("situation") == "between_rallies" or "robots" not in now:
                    self.placement(now)
                    continue
                if self.placement(now):
                    self.legs, self.arms, self.sends = {}, {}, {}
                k = int(round(now["time_s"] * RATE))
                first, acts = k + self.delay, []
                for e in sorted(now["robots"]):
                    f = bool(now["robots"][e].get("fallen"))
                    falls[e] = falls.get(e, 0) + (f and not down.get(e, False))
                    down[e] = f
                    a = self.live_plan(now, e, k)
                    if a is None:
                        a = self.command(now, e, k, first)
                    if a:
                        acts.append(a)
                if not acts:
                    continue
                rep = c.act(acts)
                sent.append(k)
                res = {r.get("entity"): r for r in rep.get("results") or []}
                for e in [a["entity"] for a in acts if a["type"] == "plan" and a["entity"] in self.sends]:
                    r = res.get(e) or {}
                    why = (r.get("took_effect") or {}).get("refused") or r.get("error")
                    if why:                            # (refused: its rows as joints)
                        self.unplanned(now, e, k, f"refused ({str(why)[:120]})")
                    elif r.get("effect_step") is not None:     # (taken: its row 0 at the step it took effect)
                        self.begin(now, e, int(r["effect_step"]))
                        plans.append(self.sends[e]["k0"] - k)
                    else:                              # (the batch not taken: sent again)
                        self.sends[e].pop("sent", None)
                got = rep.get("now") if not rep.get("http_status") else None
                if isinstance(got, dict) and got.get("time_s") is not None:
                    delays.append(int(round(got["time_s"] * RATE)) - k)
                    if len(delays) >= 20:              # the act's delay: the median of the last ones
                        self.delay = max(1, int(np.median(delays[-50:])))
                    nxt = got
        finally:
            stop.set()
            gap = np.diff(sent) if len(sent) > 1 else np.zeros(1)
            th_ms = 1e3 * np.asarray(self.think_s or [0.0])
            print(_json.dumps({"reference_timing": {             # (the player's log: the control loop's health)
                "acts": len(sent), "act_gap_steps_p50_p90_max": [float(np.percentile(gap, 50)),
                                                                 float(np.percentile(gap, 90)), int(gap.max())],
                "think_ms_p50_p99_max": [round(float(np.percentile(th_ms, 50)), 1),
                                         round(float(np.percentile(th_ms, 99)), 1), round(float(th_ms.max()), 1)],
                "delay_steps_p50_p90": [float(np.percentile(delays or [0], 50)),
                                        float(np.percentile(delays or [0], 90))],
                "service_plans_start_steps": plans, "falls": falls}}), file=_sys.stderr, flush=True)


class Random:
    """Plausible random intents: wander about its half, toss and swing when serving."""

    def __init__(self, spec, seat, seed=0):
        self.spec, self.high = spec, spec.get("action_level") == "high"
        self.g = np.random.default_rng(int(seed) * 7919 + 17)        # by seed, not by seat: mirror runs match

    def act(self, view):
        st = view["state"]
        robots = st.get("robots") or {}
        if not robots or st.get("situation") == "between_rallies" or self.g.random() < 0.7:
            return None
        e = sorted(robots)[int(self.g.integers(0, len(robots)))]
        rob, h = robots[e], st["half"]
        if rob["holding_ball"] and self.high:                        # (low level: no toss of the platform's)
            return {"type": "toss", "entity": e, "height": round(float(self.g.uniform(0.2, 0.6)), 3)}
        x, y = h * float(self.g.uniform(1.0, 7.5)), float(self.g.uniform(-4.0, 4.0))
        if self.high:
            return {"type": "move", "entity": e, "x": round(x, 3), "y": round(y, 3), "yaw": 0.0 if h < 0 else math.pi}
        if self.g.random() < 0.5:                                    # low level: a random walking command, or the
            v = [float(self.g.uniform(-0.5, 0.8)), float(self.g.uniform(-0.4, 0.4)), float(self.g.uniform(-1, 1))]
            return {"type": "walk", "entity": e, "v": [round(x, 3) for x in v]}
        J = self.spec["robot"]["joints"][15:]                        # arms a little off where they are sent now
        lo, hi = np.array([j["range"][0] for j in J]), np.array([j["range"][1] for j in J])
        q0 = np.array(rob["arm_targets"])
        q1 = np.clip(q0 + self.g.normal(0, 0.3, len(q0)), lo, hi)
        q = [q0 + (q1 - q0) * (k + 1) / 30 for k in range(30)]
        return {"type": "plan", "entity": e, "groups": ["arms"], "q": [[round(float(x), 4) for x in r] for r in q]}
