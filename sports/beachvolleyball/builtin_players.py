"""beachvolleyball's built-in players (same action interface as a model's program; core/client.py plays them).

  Reference  camera images and /spec only. It finds the yellow ball (lit or in its own shade) in its tiles (its
             robots' head cameras and the sideline camera), casts rays with the cameras' poses (a head camera's pose
             follows its robot: /spec head_camera + observation robots); a fit of the last rays gives the ball's
             position and velocity; it predicts the flight with the documented drag in the wind (read off the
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
import io
import itertools
import math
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
TOSS_ACCEL, TOSS_BRAKE = 3.0 * 9.81, 4.0 * 9.81  # m/s2: a toss's palm speeds up straight up at TOSS_ACCEL, then brakes
                                                 # at TOSS_BRAKE (faster than gravity: the ball leaves it)
TOSS_BACK = 0.25                                 # s: then the palm goes back down to where it started (out of the
                                                 # ball's way down, ready for the service's swing)
G = np.array([0.0, 0.0, -9.81])
M_EFF = 0.43                  # kg: a palm's effective mass in a stroke (/spec impact; measured 0.34-0.66, median 0.43)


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
        k = max(abs(b[0]) / w["vx_max_m_s"], abs(b[1]) / (w["vy_gain"] * w["vy_max_m_s"]))
        if k > 1.0:
            b, self.v = b / k, self.v / k
        return np.array([b[0], b[1] / w["vy_gain"], turn])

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
        h += cmd[2] / RATE
    return out


# ------------------------------------------------------------------------------------------------ copied from plan.py
# (and navigate.py)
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


def toss(body: Body, state, arms_now, height: float):
    """A toss's arm rows (14 targets each): the right palm, facing up with the ball resting on it, straight up from
    where it is, speeding up at TOSS_ACCEL to the speed that would lift the ball `height` m without drag, then braking
    at TOSS_BRAKE to a stop (the ball leaves it there: toss_release), then back down to where it started in TOSS_BACK
    s. (rows, None), or (None, why)."""
    tp, tR = torso_frame(state, [state["x"], state["y"], state["z"], state["yaw"]])
    q = np.asarray(arms_now, float).copy()
    c = body.fk(tp, tR, "right", q[SIDE["right"]])[0]
    v0 = math.sqrt(2 * 9.81 * height)
    t_a, t_b = v0 / TOSS_ACCEL, v0 / TOSS_BRAKE
    rows = []
    top = 0.5 * TOSS_ACCEL * t_a ** 2 + 0.5 * v0 * t_b
    for k in range(1, int(math.ceil((t_a + t_b + TOSS_BACK) * RATE)) + 1):
        t = k / RATE
        s = min(max(0.0, t - t_a), t_b)
        z = 0.5 * TOSS_ACCEL * min(t, t_a) ** 2 + v0 * s - 0.5 * TOSS_BRAKE * s * s
        if t > t_a + t_b:                                # back down (a half cosine)
            z = top * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (t - t_a - t_b) / TOSS_BACK)))
        r = follow(body, tp, tR, "right", q[SIDE["right"]], c + [0.0, 0.0, z], [0.0, 0.0, 1.0])
        if r is None:
            return None, "the palm cannot rise that far facing up"
        q[SIDE["right"]] = r
        rows.append(q.copy())
    if any((np.abs(b - a) * RATE > body.vmax).any() for a, b in zip([np.asarray(arms_now, float)] + rows, rows)):
        return None, "the toss would exceed a joint's speed"
    return rows, None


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


ARM = 0.36                    # m from the shoulder to the palm's centre at a hit (the arm a little bent)
SHOULDER = (0.14, 0.24)       # the shoulders' side offset and height above the trunk (torso_link; /spec arm_chain)


SERVE_REACH = (0.32, -0.12)   # an underhand serve: the right palm's centre this far in front of and left of the robot
SERVE_TOSS, SERVE_DROP = 0.3, 0.05   # the toss (m up from the right palm), hit this far below where it started
                                     # (lower, the arm nearly straight: the stroke would need the elbow too fast
                                     # and sweep the hip)


def serve_stand(centre, h: int):
    """Where the robot stands (its x, y) for an underhand serve that meets the ball with the palm's centre at
    `centre`, facing the net from half h (behind the end line, 12.4.3, is the caller's). G1's wrists (5 N m) cannot
    hold the palm in an overhead whip, so the serve is underhand: a short toss from the right palm, then the palm
    swings up."""
    f = np.array([-h, 0.0])
    left = np.array([-f[1], f[0]])
    return np.asarray(centre[:2], float) - SERVE_REACH[0] * f - SERVE_REACH[1] * left


def stance(centre, n, facing, arm: str, overhead: bool, stand_trunk: float):
    """Where the robot stands (its x, y) and how far the palm's centre is then above where it can be, for a stroke along
    n: the arm is perpendicular to n (the palm moves along n by turning the shoulder, not by stretching the arm),
    pointing up for an overhead hit and forward for a bump; `facing` = the unit (x, y) the robot faces; the shoulder
    of the hitting arm (both: their middle) is ARM behind the palm's centre along the arm."""
    n = np.asarray(n, float)
    up = overhead and abs(n[2]) < 0.75                # a palm facing up (a set) is reached with the arms forward
    ref = np.array([0.0, 0.0, 1.0]) if up else np.array([facing[0], facing[1], 0.0])
    u = ref - (ref @ n) * n
    u /= np.linalg.norm(u)
    shoulder = np.asarray(centre, float) - ARM * u
    side = {"left": 1.0, "right": -1.0, "both": 0.0}[arm]
    left = np.array([-facing[1], facing[0]])
    xy = shoulder[:2] - side * SHOULDER[0] * left
    return xy, float(shoulder[2] - SHOULDER[1] - stand_trunk)


# ------------------------------------------------------------------------------------------------ seeing the ball
NEAR = 0.9                                       # m: a ball closer to a camera is not used
RECEIVE_X = 4.2                                  # m off the net: where our receivers wait for a service (the middle of
                                                 # where one may come down: past the service line, 3 m, to the end line)
DEFEND_X = 4.0                                   # m off the net: where our robots wait for the opponent's attack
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
NET_HALF, NET_LOW, NET_HIGH = 4.25, 1.22, 2.26                                      # /spec net (and a margin)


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
    winds would put it (the orange surface facing the camera, less what the pole hides); a nearer sock claims the
    pixels around its mouth first; what is seen through the net is left out on both sides, and so is a sock across
    the net from the camera and a sock cut by the image's edge."""

    def __init__(self, spec):
        self.socks = np.asarray(spec["windsocks"], float)
        full = spec["windsock_full_speed_m_s"]
        g = np.arange(-6.0, 6.01, 0.25)
        self.WX, self.WY = (a.ravel() for a in np.meshgrid(g, g))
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
        circles `claimed` (centre, radius) by a nearer sock are left out."""
        P = top + self.off
        uv, depth = project(cam, P)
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
        w = np.where((depth > 0) & (np.hypot(*(uv - mouth).T).T < radius) & ~behind, w, 0.0)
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
                self.heads += name != "sideline"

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


def image_of(view):
    from PIL import Image
    obs = view["observation"]
    if not obs.get("image_png_b64"):
        return None, {}
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))
    return img, {t["camera"]: t for t in obs["tiles"]}


# ------------------------------------------------------------------------------------------------ the players
CONTACT = {1: 0.85, 2: 1.30, 3: 1.30}            # the palm's height at the 1st (a bump), 2nd and 3rd hit
SERVE_APEX = 4.4                                 # a high underhand serve (D12: at least 4 m), safe
REFRESH = (0.35, 0.45)                           # s before a contact: the hit is planned again from the body now
                                                 # (high level: its swing starts LEAD steps later)
CORRECT = (0.4, 0.035)                           # s before a contact: low level: the swing planned again from the body
CORRECT_EVERY = 0.04                             # now, every this many s (the arbiter takes a plan per 20 ms)
WIND_READS = 4                                   # head-camera views of the windsocks before the server tosses
HALF_L, HALF_W = 6.0, 3.0                        # /spec court
SPOT_Y = 1.5                                     # m: our two robots' spots either side of the middle
LET_GO = 0.3                                     # m: the opponents' ball coming down out by more: let it
NET_CLEAR = 0.45                                 # m: no hit from a trunk closer to the net (its arms touch it)
ARM_KP, ARM_KD = 400.0, 10.0                     # low level: an arm plan's gains (the arbiter's caps)
SEND_S = 0.02                                    # wall s an act takes to reach the service
TAKEN_STEPS = 1.0                                # control steps from an observation's state to the step its act is
                                                 # taken at, beyond the thinking (measured on the live service)
TOSS = 0.6                                       # m: our toss, higher than SERVE_TOSS: the swing is planned once the
                                                 # cameras have the ball's flight (the palm's toss drifts a little)
SHIFT_MIN, SHIFT_S = 0.15, 0.6                   # a toss the wind takes farther (m): the palm first moves upwind by
                                                 # as much, in this long (s; a hit with the palm up, at rest)
WALK_EVERY = 0.1                                 # s: low level: a walking robot's rows planned again from where it is


class Reference:
    def __init__(self, spec, seat, seed=0, skill=None):
        self.spec, self.seed, self.skill = spec, int(seed), skill
        self.high = spec.get("action_level") == "high"
        self.body = Body(spec["robot"])
        self.stand = spec["robot"]["walking"]["stand_trunk_m"]
        self.vmax = np.array([j["speed_rad_s"] for j in spec["robot"]["joints"]][15:])
        self.flight = Flight(spec["ball"] | {"air_density_kg_m3": spec["air_density_kg_m3"]})
        self.side_cam = next(c for c in spec["cameras"] if c["name"] == "sideline")
        self.wind = WindReader(spec)
        self.sock_wind, self.flights = np.zeros(3), {}                 # the windsocks' reading; the ball's flights:
        self.rallies = 0                                               # (rally, flight) -> (s seen, the wind they
        self.serve_err, self.return_err = {}, {}                       # measured); our serves' (returns') landing
        self.new_rally()                                               # past their aim, per half (h): the next less
        self.points = (-1, 0)                                          # (points played, serve attempt)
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

    # ------------------------------------------------------------------ the loop
    def act(self, view):
        st = view["state"]
        self.clock(view, st)
        if st.get("situation") == "between_rallies" or "robots" not in st:
            self.new_rally()
            return None
        service = (st["score"]["you"] + st["score"]["opponent"], st.get("serve_attempt", 1))   # a new service: a
        if service != self.points:                                                            # point, or D10's
            self.points = service                                                             # second serve
            self.new_rally()
        t = st["time_s"]
        self.see(view, st, t)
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
            ch, rob = self.ch[e], st["robots"][e]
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
        gains = {} if self.spec.get("open_control") else {"kp": ARM_KP, "kd": ARM_KD}   # (open control: the
        return {"type": "plan", "entity": e, "groups": ["arms"], "q": q.round(4).tolist(),             # platform's)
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
        cams = {name: (self.side_cam if name == "sideline" else head_camera(self.spec, st["robots"][name[4:]]))
                for name in tiles if name == "sideline" or name[4:] in st["robots"]}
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
        rob, k = st["robots"][e], int(round(st["time_s"] * RATE))
        if cmd["type"] == "move":
            nav = Navigator(self.spec["robot"]["walking"], cmd["x"], cmd["y"], None, cmd["yaw"], hold_face=True)
            ch["walk"], ch["nav"] = (k, rows(nav, rob, HORIZON)), nav
        elif cmd["type"] == "toss":
            got, why = toss(self.body, rob, rob["arm_targets"], cmd["height"])
            if why:
                return why
            ch["arms"] = (k, got)
        else:
            w = ch.get("walk")
            walk = None if w is None else [list(r) for r in w[1][max(0, k - w[0]):]]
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
        if nxt > 3:
            return
        if not steady:
            return                                                           # wait for a steady estimate
        old = self.key if isinstance(self.key, tuple) and self.key[1] == nxt else None   # our plan for this hit
        done, chase = None, None
        ways = [("both", True), ("both", False), ("right", False), ("left", False)]   # overhead first (also
                                                                             # the first touch), a low ball: a
                                                                             # bump; out of reach: one palm
        if old:                                                              # keep the arm we have while it works
            ways = [w for w in ways if w[0] == old[3]] + [w for w in ways if w[0] != old[3]]
        for arm, overhead in ways:
            plan = self.aim(path, h, nxt, arm, overhead, lag)
            if plan is None:
                continue
            t_c, centre, n, speed, stand, out = plan
            if abs(stand[0]) > HALF_L + 2.0 or abs(stand[1]) > HALF_W + 3.0:   # far out: let it go
                return
            if abs(stand[0]) < NET_CLEAR:                                    # its arms would touch the net
                continue
            for who in self.candidates(robots, nxt, stand):
                if old and t_c < 0.35 and (who, arm) != (old[0], old[3]):
                    continue                                                 # too late to change robot or arm
                chase = chase or (who, stand)
                key = (who, nxt, tuple(float(x) for x in centre), arm, tuple(round(float(x), 4) for x in n),
                       round(float(speed), 4))
                if old and (who, arm) == (old[0], old[3]) and math.dist(centre, old[2]) < 0.05:
                    rob = robots[who]                                    # on the way: the walk again from here
                    if t_c > 0.3 and math.dist((rob["x"], rob["y"]), stand) > 0.08 and t - self.walked.get(who, -9) > 0.2:
                        self.walked[who] = t
                        self.send(st, who, {"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": yaw})
                    if REFRESH[0] < t_c < REFRESH[1] and self.refreshed != old and who not in self.strokes:
                        self.refreshed = old                     # once, shortly before the contact: from the body
                        self.send(st, who, {"type": "hit", "in_s": round(t_c, 4), "arm": arm,  # now (low level:
                                            "p": [round(float(x), 4) for x in old[2]], "n": list(old[4]),
                                            "speed": old[5]})            # correct does it)
                    return                                                   # the same plan (no jitter)
                steps = [{"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": yaw},
                         {"type": "hit", "in_s": round(t_c, 4), "arm": arm, "p": [round(float(x), 4) for x in centre],
                          "n": [round(float(x), 4) for x in n], "speed": round(float(speed), 4)}]
                if self.together(st, who, steps):
                    done = (key, who)
                    self.expect = (t + t_c, centre + n * (self.flight.r + 0.01), out)
                    self.returned = (*self.return_aim, t + t_c)
                    break
            if done:
                break
        if done is None:
            if chase and old is None:                                        # no hit in time from here: get closer
                who, stand = chase
                spot = (who, round(float(stand[0]) * 4) / 4, round(float(stand[1]) * 4) / 4)
                if spot != self.chasing:
                    self.chasing = spot
                    self.send(st, who, {"type": "move", "x": spot[1], "y": spot[2], "yaw": yaw})
            return
        key, who = done
        self.key, self.last_hitter = key, who
        self.planned = {1: who} if nxt == 1 else {**self.planned, nxt: who}
        self.mine = ({1} if nxt == 1 else self.mine | {nxt})
        for e in robots:
            if e != who:
                spot = (h * DEFEND_X, -math.copysign(2.0, centre[1]))             # after the ball goes over
                self.send(st, e, {"type": "move", "x": spot[0], "y": spot[1], "yaw": yaw})

    def look(self, st, robots, h):
        """Before our service: while few head-camera views of the windsocks are in, the server's partner turns to our
        half's sock (the sideline camera reads the wind too, less well across its view); the receivers of the
        opponent's service wait RECEIVE_X off the net, facing it."""
        own = self.wind.socks[np.argmin(self.wind.socks[:, 0] * h < 0)][:2]                 # the sock on our half
        for e, r in robots.items():
            if st["serving"] and e == st["server"]:
                continue
            if not st["serving"]:                       # receiving: wait RECEIVE_X off the net (a walking G1 has
                x = h * RECEIVE_X                       # no time to cross the half for a service)
                if abs(r["x"] - x) > 0.1 and self.looking.get(e) != ("receive", x):
                    self.looking[e] = ("receive", x)
                    self.send(st, e, {"type": "move", "x": x, "y": r["y"], "yaw": 0.0 if h < 0 else math.pi})
                continue
            read = st["serving"] and self.wind.heads < 10
            yaw = math.atan2(own[1] - r["y"], own[0] - r["x"]) if read else (0.0 if h < 0 else math.pi)
            turn = abs((yaw - r["yaw"] + math.pi) % (2 * math.pi) - math.pi)
            if turn > 0.05 and self.looking.get(e) != round(yaw, 2):
                self.looking[e] = round(yaw, 2)
                self.send(st, e, {"type": "move", "x": r["x"], "y": r["y"], "yaw": yaw})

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

    def aim(self, path, h, nxt, arm, overhead, lag):
        z = CONTACT[2] if overhead else CONTACT[1]
        for _ in range(4):
            got = self.flight.down_through(path, z)
            if got is None or got[0] - lag < 0.12:
                return None
            t_c, p, v = got
            out = self.outgoing(nxt, p, h)
            n, speed = self.flight.plate(v, out)
            centre = p - n * (self.flight.r + 0.01)
            stand, dz = stance(centre, n, (-h, 0.0), arm, overhead, self.stand)
            if abs(dz) < 0.02:
                return t_c - lag, centre, n, speed, stand, out
            z = min(1.55, max(0.55, z - dz))
        return None

    def outgoing(self, nxt, p, h):
        """Straight back over the net, short in the middle: every touch of a walking G1 errs (a pass would leave its
        partner a walk to the set point), and the opponents wait deep."""
        g = np.random.default_rng([self.seed, *self.points, 3])
        aim = np.array([-h * float(g.uniform(2.4, 4.0)), float(g.uniform(-0.8, 0.8))])
        self.return_aim = (h, aim)                                     # less how far our returns went past theirs
        tx, ty = aim - self.return_err.get(h, 0.0)
        return self.flight.launch(p, [tx, ty, 0.1], 3.0)

    def serve(self, st, e, h, t):
        rob = st["robots"][e]
        if rob["holding_ball"] and rob["tossed_s"] is None and self.key not in ("toss", "serve-planned", "serve"):
            if self.wind.heads < WIND_READS and st["service_clock_s"] > 2.0 or st["service_clock_s"] > 4.5:
                return                                  # the wind first: a light ball drifts in the toss; the robots
                                                        # settle on their feet after their placement (a toss then is weak)
            if self.key is None:                                       # the palm, the ball on it, upwind of the
                c, drift = self.toss_drift(rob, TOSS)                  # toss's drift (it drifts from wherever the
                self.key = "shifted"                                   # palm lets it go)
                if np.linalg.norm(drift) > SHIFT_MIN and st["service_clock_s"] > 1.8:
                    self.key, self.shifted = "shift", t + SHIFT_S + LEAD / RATE
                    self.send(st, e, {"type": "hit", "in_s": SHIFT_S, "arm": "right",
                                      "p": [round(float(x), 4) for x in (c[0] - drift[0], c[1] - drift[1], c[2])],
                                      "n": [0.0, 0.0, 1.0], "speed": 0.0})
                return
            if self.key == "shift" and t < self.shifted:
                return
            self.key, self.serve_from = "toss", self.held(rob)[1]      # (where the ball rests)
            self.send(st, e, {"type": "toss", "height": TOSS})
        if rob["tossed_s"] is not None:                                # when the ball left the palm, seen
            self.tossed = rob["tossed_s"]
        if self.tossed is None or self.key == "serve" or self.serve_from is None:
            return
        frames = self.track.frames()                                   # its flight from the cameras once steady,
        fit = self.track.fit() if len(frames) >= 5 and frames[-1] - frames[0] >= 0.15 else None   # else from the
        if fit is not None:                                                                       # toss as planned
            path, lag = self.flight.path(fit[1], fit[2]), t - fit[0]
        else:
            path = self.flight.path(self.serve_from + [0.0, 0.0, toss_release(TOSS)[0]],
                                    [0.0, 0.0, math.sqrt(2 * 9.81 * TOSS)])
            lag = t - self.tossed
        g = np.random.default_rng([self.seed, *self.points, 0])
        aim = np.array([-h * float(g.uniform(4.0, 4.8)), float(g.uniform(-1.0, 1.0))])  # high, between the
        tx, ty = aim - self.serve_err.get(h, 0.0)                                # service line (D12) and the end
        got = self.flight.down_through(path, self.serve_from[2] - SERVE_DROP)        # line; less how far ours went
        if got is None or got[0] - lag < 0.1:                                    # (below its start: the palm
            return                                                               # swings up)
        t_c, p, v = got
        self.aimed = (h, aim, t - lag + t_c) if self.aimed is None else self.aimed
        n, speed = self.flight.plate(v, self.flight.launch(p, [tx, ty, 0.1], SERVE_APEX))
        centre = p - n * (self.flight.r + 0.01)
        hit = {"type": "hit", "in_s": round(t_c - lag, 4), "arm": "right", "p": [round(float(x), 4) for x in centre],
               "n": [round(float(x), 4) for x in n], "speed": round(float(speed), 4)}
        if self.key == "serve-planned":                                 # once, shortly before the contact
            if REFRESH[0] < t_c - lag < REFRESH[1] and e not in self.strokes and self.together(st, e, [hit]):
                self.key = "serve"
            return
        stand = serve_stand(centre, h)                                             # the wind took it: a step
        stand[0] = h * max(HALF_L + 0.1, abs(stand[0]))
        move = {"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": 0.0 if h < 0 else math.pi}
        if self.together(st, e, [hit]) or self.together(st, e, [move, hit]):
            self.key = "serve-planned"

    def held(self, rob):
        """(the right palm's centre, the held ball's centre) of robot rob now (its arm angles)."""
        c, nrm, _, _ = self.body.fk(*torso_frame(rob, [rob["x"], rob["y"], rob["z"], rob["yaw"]]), "right",
                                    rob["joints"][22:29])
        nrm = nrm if nrm[2] >= 0 else -nrm                             # the palm's upward face
        return c, c + nrm * (self.flight.r + self.body.chain["right"]["palm_half"][1])

    def toss_drift(self, rob, height):
        """(the right palm's centre, how far (x, y) the wind takes our toss of `height` from it by the time the ball
        comes down to where the palm meets it)."""
        c, b = self.held(rob)
        path = self.flight.path(b + [0.0, 0.0, toss_release(height)[0]], [0.0, 0.0, math.sqrt(2 * 9.81 * height)])
        got = self.flight.down_through(path, b[2] - SERVE_DROP)
        return c, (np.zeros(2) if got is None else np.asarray(got[1][:2], float) - b[:2])

    def review(self, reply):
        return "reference: rally over", "track the ball, receive, set, attack"


class LocalSkill:
    """Our reference skill (the toolkit-only hit: lowlevel/reference/hit.py; in a task solution/skill/hit.py) called in
    the player's own process: a library of the open reference's program, not a skill of the platform's."""

    def __init__(self, spec, tag="ref"):
        import os
        import sys
        here = os.path.dirname(os.path.abspath(__file__))
        for d in (os.path.join(here, "skill"), os.path.join(here, "lowlevel", "reference")):
            f = os.path.join(d, "hit.py")
            if os.path.isfile(f):
                break
        else:
            raise FileNotFoundError("hit.py: neither solution/skill nor lowlevel/reference")
        self.mod = type(sys)(f"bv_open_hit_{tag}")          # a fresh module per player (its memory is its own)
        self.mod.__file__ = f
        with open(f) as fh:
            exec(compile(fh.read(), f, "exec"), self.mod.__dict__)
        self.spec = spec

    def call(self, fn, *args, state):
        f = getattr(self.mod, fn, None)
        return None if f is None else f(*args, state=state, spec=self.spec)


class OpenReference(Reference):
    """The low level's oracle under open robot control (sport.toml [modes.low] oracle_class): the Reference's
    decisions as raw commands from its own program: walking by walk_plan rows of its own navigation copy's commands
    (the walker, an optional service; no goal at the low level), the hits made in its own process by our reference
    skill (LocalSkill: arm plans at the platform's gains, the swing's torques as target offsets) and sent as plan
    commands, the toss."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed, skill=LocalSkill(spec, f"{seat}_{id(self)}"))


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
        x, y = h * float(self.g.uniform(1.0, 8.0)), float(self.g.uniform(-4.0, 4.0))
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
