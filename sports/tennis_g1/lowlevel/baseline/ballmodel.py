"""The scripted baseline's own ball model (a player's copy of the published physics: /spec court and ball; no
simulator import). Drag, Magnus lift, court bounce (Cross's impulse model), a straight net cord; 1 ms steps."""
from __future__ import annotations

import math

import numpy as np

G = 9.81
DT = 0.001
RHO = 1.21
ALPHA = 0.55


class BallModel:
    def __init__(self, radius, mass, c_d, e_court, mu_court, net_h, net_post_h, net_post_x, retention=None):
        self.r, self.m = float(radius), float(mass)
        A = math.pi * self.r ** 2
        self.kd = 0.5 * RHO * float(c_d) * A / self.m
        self.kl = 0.5 * RHO * A / self.m
        self.e, self.mu = float(e_court), float(mu_court)
        self.net_h, self.net_post_h, self.net_x = float(net_h), float(net_post_h), float(net_post_x)
        self.retention = None if retention is None else float(retention)

    @classmethod
    def from_spec(cls, spec: dict) -> "BallModel":
        b, c = spec["ball"], spec["court"]
        return cls(b["radius_m"], b["mass_kg"], b["drag_cd"], b["court_restitution"], b["court_friction"],
                   c["net_height_centre"], c["net_height_posts"], c["posts_x"], b.get("tangent_retention"))

    def net_top(self, x):
        ax = min(abs(x), self.net_x)
        return self.net_h + (self.net_post_h - self.net_h) * ax / self.net_x

    def _acc(self, v, w):
        sp = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        a = [-self.kd * sp * v[0], -self.kd * sp * v[1], -G - self.kd * sp * v[2]]
        c = (w[1] * v[2] - w[2] * v[1], w[2] * v[0] - w[0] * v[2], w[0] * v[1] - w[1] * v[0])
        cn = math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)
        if cn > 1e-9 and sp > 0.1:
            S = self.r * math.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2) / sp
            f = self.kl * (S / (2 * S + 1)) * sp * sp / cn
            a = [a[0] + f * c[0], a[1] + f * c[1], a[2] + f * c[2]]
        return a

    def bounce(self, v, w):
        """Court bounce (normal +z), Cross's model with the court's restitution and friction (or the venue's tangent
        retention)."""
        if self.retention is not None:
            return (v[0] * self.retention, v[1] * self.retention, -self.e * v[2]), tuple(w)
        vx, vy, vz = v
        wx, wy, wz = w
        r = self.r
        ux, uy = vx + wy * (-r), vy - wx * (-r)            # contact point velocity (r = (0, 0, -R))
        tn = math.hypot(ux, uy)
        jn = (1 + self.e) * (-vz)
        if tn > 1e-12:
            jt = min(self.mu * jn, tn * ALPHA / (1 + ALPHA))
            jx, jy = -jt * ux / tn, -jt * uy / tn
        else:
            jx = jy = 0.0
        k = 1.0 / (ALPHA * r * r)
        return ((vx + jx, vy + jy, vz + jn), (wx + k * (r * jy), wy + k * (-r * jx), wz))

    def rollout(self, p, v, w, n_max=4000, stop_bounces=2, spins=None):
        """Arrays P, V (N, 3) after 1..N ms and the bounces [(i, x, y)] and whether it went into the net (spins: a
        list that gets the spin after each step)."""
        p = [float(x) for x in p]; v = [float(x) for x in v]; w = [float(x) for x in w]
        P, V, bounces = [], [], []
        net = False
        for i in range(n_max):
            a = self._acc(v, w)
            v = [v[j] + a[j] * DT for j in range(3)]
            q = [p[j] + v[j] * DT for j in range(3)]
            if (p[1] > 0) != (q[1] > 0) and p[1] != q[1]:
                f = p[1] / (p[1] - q[1])
                xn, zn = p[0] + f * (q[0] - p[0]), p[2] + f * (q[2] - p[2])
                if abs(xn) <= self.net_x and zn < self.net_top(xn) + self.r:
                    net = True
                    P.append(q); V.append(v)
                    break
            if q[2] < self.r and v[2] < 0:                  # the bounce inside the step (the simulator's own)
                f = (p[2] - self.r) / (p[2] - q[2]) if p[2] != q[2] else 1.0
                f = min(max(f, 0.0), 1.0)
                cx, cy = p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])
                v, w = self.bounce(v, w)
                v, w = list(v), list(w)
                rem = (1.0 - f) * DT
                q = [cx + v[0] * rem, cy + v[1] * rem, self.r + v[2] * rem]
                bounces.append((i, cx, cy))
                if len(bounces) >= stop_bounces:
                    P.append(q); V.append(v)
                    break
            p = q
            P.append(p); V.append(v)
            if spins is not None:
                spins.append(tuple(w))
        return np.array(P), np.array(V), bounces, net

    def landing(self, p, v, w=(0.0, 0.0, 0.0)):
        """(first bounce (x, y) or None, net clearance at y = 0 or None, flight time)."""
        p = [float(x) for x in p]; v = [float(x) for x in v]; w = [float(x) for x in w]
        clear = None
        for i in range(4000):
            a = self._acc(v, w)
            v = [v[j] + a[j] * DT for j in range(3)]
            q = [p[j] + v[j] * DT for j in range(3)]
            if (p[1] > 0) != (q[1] > 0) and p[1] != q[1] and clear is None:
                f = p[1] / (p[1] - q[1])
                xn, zn = p[0] + f * (q[0] - p[0]), p[2] + f * (q[2] - p[2])
                clear = zn - self.r - self.net_top(xn)
                if clear < 0:
                    return None, clear, (i + 1) * DT
            if q[2] < self.r and v[2] < 0:
                return (q[0], q[1]), clear, (i + 1) * DT
            p = q
        return None, clear, 4.0

    def toss_vz(self, height):
        """The upward speed that makes a ball tossed straight up rise `height` m (the simulator's bisection)."""
        if height <= 0:
            return 0.0
        lo, hi = 0.0, 2.0 * math.sqrt(2 * G * height) + 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            z, vz = 10.0, mid
            top = z
            while vz > 0:
                sp = abs(vz)
                vz += (-G - self.kd * sp * vz) * DT
                z += vz * DT
                top = max(top, z)
            lo, hi = (mid, hi) if top - 10.0 < height else (lo, mid)
        return round(0.5 * (lo + hi), 9)

    def impact(self, v, w, n, e, mu):
        """The ball's impulse law on a fixed surface (unit normal n towards the ball): (v', w') relative to it."""
        r = self.r
        vx, vy, vz = v; wx, wy, wz = w; nx, ny, nz = n
        vn = vx * nx + vy * ny + vz * nz
        if vn >= 0:
            return tuple(v), tuple(w)
        rx, ry, rz = -r * nx, -r * ny, -r * nz
        ux = vx + (wy * rz - wz * ry); uy = vy + (wz * rx - wx * rz); uz = vz + (wx * ry - wy * rx)
        un = ux * nx + uy * ny + uz * nz
        tx, ty, tz = ux - un * nx, uy - un * ny, uz - un * nz
        tn = math.sqrt(tx * tx + ty * ty + tz * tz)
        jn = (1.0 + e) * (-vn)
        if tn > 1e-12:
            jt = min(mu * jn, tn * ALPHA / (1.0 + ALPHA))
            jx, jy, jz = -jt * tx / tn, -jt * ty / tn, -jt * tz / tn
        else:
            jx = jy = jz = 0.0
        k = 1.0 / (ALPHA * r * r)
        return ((vx + jn * nx + jx, vy + jn * ny + jy, vz + jn * nz + jz),
                (wx + k * (ry * jz - rz * jy), wy + k * (rz * jx - rx * jz), wz + k * (rx * jy - ry * jx)))
