"""The practice partner's ball model: the published physics of /spec (ball: radius, mass, drag C_D; the court's
restitution, friction, tangent retention; the net), integrated at 1 ms like a player's own copy would be. Spin is
not seen by the cameras: the partner predicts with the spin it assumes (none) and refits as the ball comes.

    F = Flight(spec)
    F.roll(p, v, w=(0,0,0), t_max=3.0, stop_bounces=2) -> (T, P, V, bounces, net)   own frame, T in s from now
    F.landing(p, v) -> ((x, y) of the first bounce or None, net clearance or None)
    F.aim(p, target, el_range) -> velocity that lands near target clearing the net, or None
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81
RHO = 1.21
ALPHA = 0.55
H = 0.001


class Flight:
    def __init__(self, spec: dict):
        b, c = spec["ball"], spec["court"]
        self.r, self.m = float(b["radius_m"]), float(b["mass_kg"])
        A = math.pi * self.r ** 2
        self.kd = 0.5 * RHO * float(b["drag_cd"]) * A / self.m
        self.kl = 0.5 * RHO * A / self.m
        self.e = float(b["court_restitution"])
        self.mu = float(b["court_friction"])
        ret = b.get("tangent_retention")
        self.ret = None if ret is None else float(ret)
        self.net_h = float(c["net_height_centre"])
        self.net_post_h = float(c["net_height_posts"])
        self.net_x = float(c["posts_x"])
        self.cx = float(c["singles_half_width"])
        self.cy = float(c["half_length"])
        self.sy = float(c["service_line"])

    def net_top(self, x):
        ax = min(abs(x), self.net_x)
        return self.net_h + (self.net_post_h - self.net_h) * ax / self.net_x

    def _acc(self, v, w):
        sp = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        ax, ay, az = -self.kd * sp * v[0], -self.kd * sp * v[1], -G - self.kd * sp * v[2]
        if w is not None and sp > 0.1:
            c0, c1, c2 = w[1] * v[2] - w[2] * v[1], w[2] * v[0] - w[0] * v[2], w[0] * v[1] - w[1] * v[0]
            cn = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            if cn > 1e-9:
                S = self.r * math.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2) / sp
                f = self.kl * (S / (2 * S + 1)) * sp * sp / cn
                ax, ay, az = ax + f * c0, ay + f * c1, az + f * c2
        return ax, ay, az

    def bounce(self, v, w):
        if self.ret is not None:
            return [v[0] * self.ret, v[1] * self.ret, -self.e * v[2]], w
        w = w or (0.0, 0.0, 0.0)
        r = self.r
        ux, uy = v[0] - w[1] * r, v[1] + w[0] * r
        tn = math.hypot(ux, uy)
        jn = (1 + self.e) * (-v[2])
        jx = jy = 0.0
        if tn > 1e-12:
            jt = min(self.mu * jn, tn * ALPHA / (1 + ALPHA))
            jx, jy = -jt * ux / tn, -jt * uy / tn
        k = 1.0 / (ALPHA * r * r)
        return [v[0] + jx, v[1] + jy, v[2] + jn], (w[0] + k * r * jy, w[1] - k * r * jx, w[2])

    def roll(self, p, v, w=None, t_max=3.0, stop_bounces=2, every=1):
        """The flight from (p, v): times (s), positions, velocities (sampled every `every` ms), the bounces
        [(t, x, y)] and whether it struck the net."""
        p = [float(x) for x in p]
        v = [float(x) for x in v]
        T, P, V, B = [0.0], [tuple(p)], [tuple(v)], []
        net = False
        n = int(t_max / H)
        for i in range(1, n + 1):
            a = self._acc(v, w)
            v = [v[0] + a[0] * H, v[1] + a[1] * H, v[2] + a[2] * H]
            q = [p[0] + v[0] * H, p[1] + v[1] * H, p[2] + v[2] * H]
            if (p[1] > 0) != (q[1] > 0) and p[1] != q[1]:
                f = p[1] / (p[1] - q[1])
                xn, zn = p[0] + f * (q[0] - p[0]), p[2] + f * (q[2] - p[2])
                if abs(xn) <= self.net_x and zn < self.net_top(xn) + self.r:
                    net = True
            if q[2] < self.r and v[2] < 0:
                f = (p[2] - self.r) / (p[2] - q[2]) if p[2] != q[2] else 1.0
                f = min(max(f, 0.0), 1.0)
                cx, cy = p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])
                v, w = self.bounce(v, w)
                rem = (1.0 - f) * H
                q = [cx + v[0] * rem, cy + v[1] * rem, self.r + v[2] * rem]
                B.append((i * H, cx, cy))
            p = q
            if i % every == 0:
                T.append(i * H)
                P.append(tuple(p))
                V.append(tuple(v))
            if net or len(B) >= stop_bounces:
                break
        return np.array(T), np.array(P), np.array(V), B, net

    def landing(self, p, v, w=None):
        """(first bounce (x, y) or None if it hits the net, net clearance at y = 0 or None)."""
        p = [float(x) for x in p]
        v = [float(x) for x in v]
        clear = None
        for i in range(4000):
            a = self._acc(v, w)
            v = [v[0] + a[0] * H * 2, v[1] + a[1] * H * 2, v[2] + a[2] * H * 2]
            q = [p[0] + v[0] * H * 2, p[1] + v[1] * H * 2, p[2] + v[2] * H * 2]
            if (p[1] > 0) != (q[1] > 0) and p[1] != q[1] and clear is None:
                f = p[1] / (p[1] - q[1])
                xn, zn = p[0] + f * (q[0] - p[0]), p[2] + f * (q[2] - p[2])
                clear = zn - self.r - self.net_top(xn)
                if clear < 0:
                    return None, clear
            if q[2] < self.r and v[2] < 0:
                return (q[0], q[1]), clear
            p = q
        return None, clear

    def aim(self, p, target, els=(10.0, 60.0), clear_min=0.25, v_max=14.0):
        """The slowest velocity from p (own frame) whose first bounce is at target (x, y) and that clears the net by
        clear_min: a search over the elevation, a bisection on the speed. None if out of reach."""
        p = np.asarray(p, float)
        d = np.asarray(target, float)[:2] - p[:2]
        az = math.atan2(d[1], d[0])
        dist = float(np.linalg.norm(d))
        best = None
        for el in np.radians(np.arange(els[0], els[1] + 0.1, 2.5)):
            u = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])

            def rng(s):
                land, _ = self.landing(p, s * u)
                return -1.0 if land is None else float(np.hypot(land[0] - p[0], land[1] - p[1]))
            lo, hi = 1.0, v_max
            if rng(hi) < dist:
                continue
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if rng(mid) < dist else (lo, mid)
            land, clear = self.landing(p, hi * u)
            if land is None or clear is None or clear < clear_min:
                continue
            if best is None or hi < best[0]:
                best = (hi, hi * u)
        return None if best is None else best[1]
