"""The beach volleyball court and the ball's flight (physics facts only; referee.py judges them).

The court of a 2 v 2 mini game for robots the size of a 9-year-old (a Unitree G1, 1.32 m) that walk about 0.8 m/s
(sport.toml D7): 6 x 3.05 m, x from -3 to 3 (the net at x = 0), y from -1.525 to 1.525; the lines belong to the
court; the service lines 1.5 m from the net (D12). Net 3.55 m long, its top 1.60 m up (just above the G1's stretch
height), 1 m deep; antennae at y = +-1.525 (the sidelines), 0.8 m above the net. The ball is a point of mass and size
(0.21 kg, 0.21 m) under gravity and drag in the match's wind (aero.Ball); it meets palms (the robots' hands), robot
bodies and the net by the impulse law of impact.py, without spin; it is not in MuJoCo (a mocap body shows it). Every
contact is reported as an event for the referee, with the highest point the ball reached since its last contact.
"""
from __future__ import annotations

import math

import numpy as np

import aero
import impact

HALF_L, HALF_W = 3.0, 1.525                       # D7
SERVICE_LINE, SERVICE_APEX = 1.5, 4.0             # D12: a service comes down beyond the line (m from the net), its
                                                  # ball's centre rising at least SERVICE_APEX m
NET_TOP, NET_DEPTH, NET_HALF = 1.60, 1.0, 1.775
ANTENNA_Y, ANTENNA_TOP, ANTENNA_R = 1.525, 1.60 + 0.8, 0.005
G = np.array([0.0, 0.0, -9.81])


class Ball:
    """The ball's state and its flight between contacts."""

    def __init__(self, spec):
        b = spec["ball"]
        self.r, self.m = b["diameter_m"] / 2, b["mass_kg"]
        self.drag = aero.Ball(b["diameter_m"], b["cd"])
        self.e_hand, self.e_body, self.e_net = b["restitution_hand"], b["restitution_body"], b["restitution_net"]
        self.p, self.v = np.array([0.0, 0.0, -5.0]), np.zeros(3)
        self.held = None                                   # (robot index) while a server holds it
        self.top = self.top_before = 0.0                   # the highest its centre has been since its last contact
                                                           # (and before the last contact)

    def fly(self, dt: float, wind) -> None:
        f, _ = self.drag.load(self.v - wind, None, None)
        self.v = self.v + (G + f / self.m) * dt
        self.p = self.p + self.v * dt
        self.top = max(self.top, float(self.p[2]))

    def hit(self, n, v_surface, e: float, m_eff: float = math.inf) -> float:
        """An impulse against a surface (normal n towards the ball) of effective mass m_eff (inf: fixed): the impulse
        on the ball along n (N s), 0 if they were separating."""
        self.v, P = impact.bounce(self.v, n, v_surface, e, self.m, m_eff)
        return P

    def state(self) -> list[float]:
        return [round(float(x), 6) for x in (*self.p, *self.v, self.top)]


def net_contact(ball: Ball):
    """The ball against the net (a 1 m deep sheet between the posts, its top band included): (depth, n, point)."""
    return impact.sphere_box(ball.p, ball.r, np.array([0.0, 0.0, NET_TOP - NET_DEPTH / 2]), np.eye(3),
                             (0.002, NET_HALF, NET_DEPTH / 2))


def antenna_touch(ball: Ball) -> bool:
    """8.4.3: the ball touches an antenna (a 10 mm rod at a sideline from the net's bottom to 0.8 m above it)."""
    for s in (-1, 1):
        dy, dx = ball.p[1] - s * ANTENNA_Y, ball.p[0]
        z = min(max(ball.p[2], NET_TOP - NET_DEPTH), ANTENNA_TOP)
        if math.hypot(dx, dy) < ball.r + ANTENNA_R and abs(ball.p[2] - z) < ball.r:
            return True
    return False


def landed(ball: Ball) -> bool:
    return ball.p[2] <= ball.r


def in_court(p) -> bool:
    """8.3: some part of the ball touches the court, the boundary lines included (the ball's centre over the court)."""
    return abs(p[0]) <= HALF_L and abs(p[1]) <= HALF_W


def crossing(p0, p1):
    """Where the ball's path p0 -> p1 crosses the net's vertical plane (x = 0): the point, or None."""
    if (p0[0] < 0) == (p1[0] < 0):
        return None
    s = p0[0] / (p0[0] - p1[0])
    return np.asarray(p0) + s * (np.asarray(p1) - np.asarray(p0))


def in_crossing_space(c, r: float) -> bool:
    """10.1.1: over the net (the whole ball above its top) and between the antennae (and their extension)."""
    return c[2] - r > NET_TOP and abs(c[1]) + r < ANTENNA_Y
