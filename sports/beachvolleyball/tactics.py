"""Volleyball geometry for players (numpy only; the reference player carries a copy): the ball's flight with drag and
wind as /spec states it, when it comes down through a height, the launch that carries it to a point over a chosen
apex, and the palm (normal, velocity) that turns an incoming ball into an outgoing one by the impulse law (a palm of
a stroke's typical effective mass)."""
from __future__ import annotations

import math

import numpy as np

G = np.array([0.0, 0.0, -9.81])
M_EFF = 0.43                  # kg: a palm's effective mass in a stroke (/spec impact; measured 0.34-0.66, median 0.43)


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
SERVE_SHIFT_MIN, SHIFT_S = 0.05, 0.6   # a toss the wind takes farther (m): the palm first moves upwind by as much,
                                       # in this long (s; a hit with the palm up, at rest), as the reference player's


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
