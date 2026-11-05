"""Walking to a point (numpy only): the platform's navigation of a walk_plan's goal, the same in every G1 sport.
Each control step Navigator.step gives a walking command [vx, vy, wz] (m/s, m/s, rad/s in the robot's frame) for a robot
at its state (x, y, yaw of the pelvis, its world velocity vx, vy, and `walk`, the command in force: the arbiter's cmd,
where the commanded velocity starts from); rows() predicts the commands of the next steps. The walking policy follows
a walking command with a lag (LAG: about 0.65 s speeding up forwards, 0.45 s slowing down or backwards, 0.2 s sideways;
measured on FALCON; AGILE's 0.7, 0.6 and 0.3 s navigate no better),
so the commanded velocity brakes in time for the robot, coasting on its lag, to stop at the point, changing by at most
the acceleration per step and within the walking limits. hold_face: it faces `face` all the way (stepping sideways or
back); else it faces the way it goes, keeps its heading over the last HOLD_NEAR and turns to `face` on the spot once
there. It is there within ARRIVED (facing `face` within FACE_TOL) and stands; it walks again only if it drifts LEAVE
away (a standing G1 drifts a few cm/s), then facing `face` (as with hold_face).
walking (sport.toml [spec] walking): vx_max_m_s, vy_max_m_s, wz_max_rad_s, accel_m_s2, vy_gain (the share of a
sideways command the walking policy reaches: FALCON's), min_speed_m_s, min_turn_rad_s (slower turns on the spot the
walking policy barely makes),
heading_gain_1_s (the turn per rad of heading error), lag (optional: the walker's own LAG).
"""
from __future__ import annotations

import math

import numpy as np

import simplify

RATE = int(round(1.0 / simplify.CTRL_S))         # control steps per second (RCB_BB_CTRL_MS)
ARRIVED = 0.05                                   # m: there this close (and facing `face` within FACE_TOL)
LEAVE = 0.15                                     # m: once there, it walks again only this far away
FACE_TOL = 0.04                                  # rad: it turns to its facing this closely (a G1 sways ~1 deg)
HOLD_NEAR = 1.0                                  # m: without hold_face the last metre keeps the heading
LAG = (0.65, 0.45, 0.2)                          # s: the walking policy's lag behind a speed command: speeding up
                                                 # forwards, slowing down (or backwards), sideways (measured: FALCON)


def wrap(a: float) -> float:
    """An angle in [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Navigator:
    """Walking to (x, y) at most `speed` (m/s; None: vx_max_m_s), then facing `face` (rad, world frame; None: as it
    comes); hold_face: facing `face` all the way."""

    def __init__(self, walking: dict, x: float, y: float, speed: float | None = None, face: float | None = None,
                 hold_face: bool = False):
        self.w, self.goal = walking, np.array([x, y], float)
        self.top = walking["vx_max_m_s"] if speed is None else min(float(speed), walking["vx_max_m_s"])
        self.face, self.hold_face = face, bool(hold_face and face is not None)
        self.v = None                                # the commanded velocity (world frame, as the robot reaches it)
        self.hold = None                             # the heading kept over the last HOLD_NEAR
        self.there = False                           # within ARRIVED (until it drifts LEAVE away)
        self.reached = False                         # it has been there (it then faces `face` coming back)
        self.turned = False                          # facing `face` (or the way it goes) within FACE_TOL

    @property
    def done(self) -> bool:
        return self.there and self.v is not None and not self.v.any() and self.turned

    def step(self, state: dict) -> np.ndarray:
        """The walking command for this control step of the robot at `state` (x, y, yaw, vx, vy)."""
        w, h = self.w, state["yaw"]
        p, vel = np.array([state["x"], state["y"]], float), np.array([state["vx"], state["vy"]], float)
        if self.v is None:                           # from the command in force (not the measured sway)
            c = np.zeros(3) if state.get("walk") is None else np.asarray(state["walk"], float)
            self.v = rz(h) @ np.array([c[0], c[1] * w["vy_gain"]])
        d = self.goal - p
        dist = float(np.linalg.norm(d))
        self.there = dist < ARRIVED or self.there and dist < LEAVE
        self.reached = self.reached or self.there
        if self.hold_face or self.there or self.reached and self.face is not None:
            face = h if self.face is None else self.face
        elif dist > HOLD_NEAR:
            face = math.atan2(d[1], d[0])
        else:
            face = self.hold = h if self.hold is None else self.hold
        err = wrap(face - h)
        self.turned = abs(err) <= FACE_TOL
        turn = 0.0 if self.turned else math.copysign(
            min(w["wz_max_rad_s"], max(w["min_turn_rad_s"], w["heading_gain_1_s"] * abs(err))), err)
        if self.there:
            self.v = np.zeros(2)
            return np.array([0.0, 0.0, turn])
        a = 0.8 * w["accel_m_s2"]
        u = d / dist
        coast = max(0.0, float(vel @ u)) * w.get("lag", LAG)[1]      # it goes on this far as it slows down
        want = u * min(self.top, math.sqrt(2 * a * max(0.0, dist - coast - 0.02)))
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
        out = Navigator(self.w, *self.goal, self.top, self.face, self.hold_face)
        out.v, out.hold, out.there, out.reached, out.turned = self.v, self.hold, self.there, self.reached, self.turned
        return out

    def memory(self) -> list:
        """Its state for a state hash."""
        return [*self.goal, self.top, self.face, self.hold_face, self.hold, self.there, self.reached, self.turned,
                None if self.v is None else [float(x) for x in self.v]]


def rows(nav: Navigator, state: dict, steps: int) -> list:
    """The walking commands for the next `steps` control steps of a walk with `nav` from `state` (x, y, yaw, vx, vy,
    walk), the robot moving as the lag model says (LAG; sideways it reaches vy_gain of the command): a prediction for
    planning, `nav` itself untouched."""
    nav, w = nav.twin(), nav.w
    lag = w.get("lag", LAG)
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
