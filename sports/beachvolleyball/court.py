"""The beach volleyball court and the ball's flight (physics facts only; referee.py judges them).

The court (sport.toml D7): 8.4 x 4.2 m (the official 16 x 8 m, scaled to what two G1s receive: 12 x 6 m times SCALE),
x from -HALF_L to HALF_L (the net at x = 0), y from -HALF_W to HALF_W; the lines belong to the court; no service line
(the official rule). Net 2 x NET_HALF long (1.25 m beyond each sideline), its top 1.56 m up (D7: the official 2.24 m /
2.43 m scaled by standing reach), 1 m deep; antennae at the sidelines, 0.8 m above the net. The
ball is the official one, a point of mass and size (0.27 kg, 0.213 m) under gravity and drag in the match's wind
(aero.Ball); it meets palms (the robots' hands), robot bodies and the net by the impulse law of impact.py, without
spin; it is not in MuJoCo (a mocap body shows it). Every contact is reported as an event for the referee, with the
highest point the ball reached since its last contact.
"""
from __future__ import annotations

import math

import numpy as np

import aero
import impact

SCALE = 0.7                                       # D7 (revision 18): the court of revisions 8-17 (12 x 6 m) times
                                                  # this (task 27's bench: the upper-bound receiver 56 of 100 legal
                                                  # services on 0.7, 44 on 0.8; the user's range 0.7-0.8, 10-31)
HALF_L, HALF_W = 4.2, 2.1                         # D7: 8.4 x 4.2 m (12 x 6 m times SCALE)
SERVICE_LINE, SERVICE_APEX = 0.0, 0.0             # the official service rule (the user's decision of 10-22; D12 a note):
                                                  # no service line, no apex minimum (0: the tools that judge a legal
                                                  # service, servefit.py, b9.py, keep working)
NET_TOP, NET_DEPTH, NET_HALF = 1.56, 1.0, HALF_W + 1.25   # D7 (revision 15; 2.24 in revisions 8-14)
ANTENNA_Y, ANTENNA_TOP, ANTENNA_R = HALF_W, NET_TOP + 0.8, 0.005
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
