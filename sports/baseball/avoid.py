"""Walking around the other robots (numpy only): the platform's navigation of a goal (g1team.Players) steers towards a
detour point while another robot stands in the way. A robot within CLEAR of the straight way to the goal (ahead, not at
the goal itself) is passed SIDE beside it, on the side away from the way; the way is checked every REPLAN control
steps, and the detour dropped within NEAR of its point.
"""
from __future__ import annotations

import numpy as np

import simplify

CLEAR = 0.6                                      # m: two G1 half widths and a margin (field.PATH_CLEAR)
SIDE = 0.7                                       # m: the detour point beside the robot in the way
NEAR = 0.3                                       # m: within this of the detour point, on to the goal
REPLAN = int(round(0.5 / simplify.CTRL_S))       # control steps between checks of the way (0.5 s)


def detour(p, goal, others) -> np.ndarray | None:
    """The detour point for a robot at p going to goal past the robots at `others` (x, y each), or None."""
    p, goal = np.asarray(p, float), np.asarray(goal, float)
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
        if 0.0 < t < length and abs(s) < CLEAR and np.linalg.norm(goal - q) > CLEAR:
            ahead.append((t, s, tuple(q)))
    if not ahead:
        return None
    _, s, q = min(ahead)
    return np.asarray(q) + (-SIDE if s > 0 else SIDE) * n
