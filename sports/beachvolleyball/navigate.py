"""Walking to a point (numpy only): the platform's navigation of a walk_plan's goal, the same in every G1 sport.
Each control step Navigator.step gives the walking policy's command [vx, vy, wz] (m/s, m/s, rad/s in the robot's
frame) for a robot at its state (x, y, yaw of the pelvis, its world velocity vx, vy, and `walk`, the command in force:
the arbiter's cmd, where the commanded velocity starts from); rows() predicts the commands of the next steps. The policy
follows a walking command with a lag (`lag`: speeding up forwards, slowing down or backwards, sideways; each policy's
own, measured: FALCON's by default, LAG), so the commanded velocity brakes in time for the robot, coasting on its lag,
to stop at the point, changing by at most the acceleration per step and within the walking limits. hold_face: it faces
`face` all the way (stepping sideways or back); else it faces the way it goes, keeps its heading over the last HOLD_NEAR
and turns to `face` on the spot once there. It is there within ARRIVED (facing `face` within `face_tol`, FACE_TOL by
default) and stands; it walks again only if it drifts LEAVE away (the policy standing drifts a few cm/s, turning on the
spot more), then facing `face` (as with hold_face).
walking (sport.toml [spec] walking): vx_max_m_s, vy_max_m_s, wz_max_rad_s, accel_m_s2, vy_gain (the share of a
sideways command the policy reaches), min_speed_m_s, min_turn_rad_s (slower commands it takes as 0),
heading_gain_1_s (the turn per rad of heading error); vx_back_max_m_s, if given, the backward cap (else vx_max_m_s:
one cap both ways); yaw_ff, if given: [(forward command m/s, turn rad/s)], a turn added by the forward command (a
policy that turns by itself as it runs: its drift cancelled; the walker's cap bounds the sum).
Around the other robots (others, x and y each): a robot within PASS_CLEAR of the straight way to the goal (ahead, not
at the goal) is passed PASS_SIDE beside it, on the side away from the way (the detour point); the way is checked every
PASS_EVERY control steps and the detour dropped within PASS_NEAR of its point.
"""
from __future__ import annotations

import math

import numpy as np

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


def reach(nav: Navigator, state: dict, steps: int) -> np.ndarray:
    """Where the lag model (rows) puts the robot (x, y) after `steps` control steps of the walk."""
    return predict(nav, state, steps)[1]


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
