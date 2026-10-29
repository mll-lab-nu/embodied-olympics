"""Seeing the shuttle (numpy only: the platform's camera players carry it; the players' toolkit ships it): the orange
cork found in a head camera's image (detect), its rays fit by the shuttle's flight (Tracker), the flight model itself
(court.py: gravity and quadratic drag, its 1 ms steps SHUTTLE_DT). From the G1 badminton pilot's perceive.py (head cameras: the G1's
head stereo pair, 5 cm apart, 58 degree vertical field of view, remounted tilted up 23 degrees, sport.toml D12; drawn by scene.py).
"""
from __future__ import annotations

import math

import numpy as np

import court as C

TILE = (480, 360)
G = np.array([0.0, 0.0, -C.GRAV])
DT = C.SHUTTLE_DT                                  # the flight model's step (the shuttle's own, 1 ms)


def positions_at(P0, V0, ts):
    """Positions (len(ts), m, 3) at times ts (>= 0, sorted) of m shuttles from P0, V0 (m, 3) at time 0."""
    p, v = np.array(P0, float).reshape(-1, 3), np.array(V0, float).reshape(-1, 3)
    out, t = [], 0.0
    for tt in ts:
        n = int(round((tt - t) / DT))
        for _ in range(max(0, n)):
            s = np.sqrt(np.sum(v * v, axis=1))[:, None]
            v = v - (C.K_DRAG * s * v - G) * DT
            p = p + v * DT
        t += n * DT
        out.append(p.copy())
    return np.array(out)


def rollout(p, v, t):
    """(p, v) after t seconds of flight (no floor)."""
    p, v = np.array(p, float), np.array(v, float)
    for _ in range(int(round(t / DT))):
        s = math.sqrt(float(v @ v))
        v = v - (C.K_DRAG * s * v - G) * DT
        p = p + v * DT
    return p, v


def ray(pose, uv, fovy_deg=58.0):
    """The ray (origin, unit direction) of pixel uv of a camera with pose (pos, R: columns right, up, back)."""
    pos, R = (np.asarray(x, float) for x in pose)
    f = 0.5 * TILE[1] / math.tan(math.radians(fovy_deg) / 2)
    d = R @ np.array([(uv[0] - TILE[0] / 2) / f, -(uv[1] - TILE[1] / 2) / f, -1.0])
    return pos, d / np.linalg.norm(d)


def detect(img):
    """(u, v) of the orange cork's centroid, or None. The cork is drawn lit evenly (an emissive material: its
    shaded side would otherwise drop out of a brightness test and pull the centroid towards the light, ~1 deg);
    a hue test (red over green over blue) that also finds it through the net (orange washed towards white)."""
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    c = r - b
    m = (r > 90) & (c > 45) & (g - b > 0.15 * c) & (g - b < 0.75 * c)
    ys, xs = np.nonzero(m)
    if len(xs) == 0 or len(xs) > 4000:
        return None
    mx, my = np.median(xs), np.median(ys)
    sel = (np.abs(xs - mx) <= 40) & (np.abs(ys - my) <= 40)
    h, w = img.shape[:2]
    if sel.any() and (xs[sel].min() <= 0 or ys[sel].min() <= 0 or xs[sel].max() >= w - 1 or ys[sel].max() >= h - 1):
        return None                                  # cut by the image's edge: its centroid is off
    return (float(xs[sel].mean()) + 0.5, float(ys[sel].mean()) + 0.5) if sel.any() else None


class Tracker:
    """Rays of the shuttle since it was played (reset per shot), fit by (p0, v0) at the first sighting."""

    WINDOW = 1.2                                     # s of sightings kept (the recent flight)
    MIN_FRAMES, MIN_SPAN = 4, 0.08                   # a fit needs this many frames (instants) over this many s (the
                                                     # span compared with a 1 us tolerance: 5 frames 20 ms apart are
                                                     # 0.08 s, which float arithmetic made 0.0799999: a frame later)
    OUTLIER = 0.012                                  # m: a ray missing the fit by more is dropped (unbiased rays:
                                                     # ~1-2 mm)

    def __init__(self):
        self.obs = []                                # (t, origin, I - d d^T)
        self.est = None
        self.launch = None                           # (t, point, weight): set_launch

    def set_launch(self, t, point, weight=0.05):
        """A soft point the flight passes at time t: where it was played, e.g. the hit's time as heard and the hitter's
        position as seen, about 1.1 m up. `weight` = a ray's miss over this point's own uncertainty (0.05: rays miss
        by ~2 mm, the launch is known to ~0.4 m). With it the first fit (5 frames) is as good as one a frame later
        without it, and a frame later its error halves (diag/fiterr.py). None clears it."""
        self.launch = None if t is None else (float(t), np.asarray(point, float), float(weight) * np.eye(3))
        self.est = self.solve() if self.obs else None

    def reset(self):
        self.obs, self.est, self.launch = [], None, None

    def add(self, t, rays):
        self.obs += [(t, o, np.eye(3) - np.outer(d, d)) for o, d in rays]
        self.obs = [x for x in self.obs if t - x[0] <= self.WINDOW]
        self.est = self.solve()

    def frames(self):
        return sorted({x[0] for x in self.obs})

    def solve(self):
        """solve_rays on the sightings, then again without the rays it misses by more than OUTLIER (and 4 x the
        median miss): a ray of something else, or of the cork half hidden behind the racket or a post."""
        obs = ([self.launch] if self.launch is not None else []) + self.obs
        got = self.solve_rays(obs)
        if got is None:
            return None
        miss = got[6]
        lim = max(self.OUTLIER, 4.0 * float(np.median(miss)))
        if (miss > lim).any():
            keep = [o for o, m in zip(obs, miss) if m <= lim]
            again = self.solve_rays(keep)
            if again is not None:
                got = again
        return got[:6]

    def solve_rays(self, obs):
        """Gauss-Newton on the rays' perpendicular misses over (p0, v0) at the first sighting, the flight model's own
        path (positions_at: gravity and drag), from the gravity-only linear solution and from it
        scaled in depth (x 0.7 .. 1.4 about the first camera: a bearing-only start is uncertain mostly in depth);
        the best fit kept."""
        ts = sorted({x[0] for x in obs})
        if len(ts) < self.MIN_FRAMES or ts[-1] - ts[0] < self.MIN_SPAN - 1e-6:
            return None
        t0 = ts[0]
        dts = np.array([t - t0 for t, _, _ in obs])
        O = np.array([o for _, o, _ in obs])
        Pm = np.array([P for _, _, P in obs])
        A = np.vstack([np.hstack([P, dt * P]) for dt, P in zip(dts, Pm)])
        B = np.concatenate([P @ (o - 0.5 * G * dt * dt) for dt, o, P in zip(dts, O, Pm)])
        if np.linalg.svd(A, compute_uv=False)[-1] < 1e-3:
            return None
        lin = np.linalg.lstsq(A, B, rcond=None)[0]
        uniq = np.unique(dts)
        idx = np.searchsorted(uniq, dts)

        def resid(X):                                   # X (m, 6) -> (m, n_rays * 3)
            Pt = positions_at(X[:, :3], X[:, 3:], uniq)                  # (T, m, 3)
            D = Pt[idx] - O[:, None, :]                                    # (n, m, 3)
            return np.einsum("nij,nmj->mni", Pm, D).reshape(len(X), -1)

        o0 = O[0]
        best = None
        for lam in (1.0, 0.7, 0.85, 1.2, 1.4, 0.5, 2.0):
            x = np.r_[o0 + lam * (lin[:3] - o0), lam * lin[3:]]
            for _ in range(10):
                eps = 1e-4
                X = np.vstack([x] + [x + np.eye(6)[i] * eps for i in range(6)])
                R = resid(X)
                J = ((R[1:] - R[0]) / eps).T
                dx = np.linalg.lstsq(J.T @ J + 1e-6 * np.eye(6), -J.T @ R[0], rcond=None)[0]
                x = x + dx
                if np.abs(dx).max() < 1e-5:
                    break
            r = resid(x[None])[0]
            rms = float(np.sqrt(np.mean(r.reshape(-1, 3) ** 2) * 3))
            if np.isfinite(rms) and (best is None or rms < best[0]):
                best = (rms, x.copy())
        rms, x = best
        miss = np.linalg.norm(resid(x[None])[0].reshape(-1, 3), axis=1)
        return t0, x[:3], x[3:], rms, ts[-1] - t0, len(ts), miss

    def state_at(self, t):
        """(p, v) at time t from the fit, or None."""
        if self.est is None:
            return None
        t0, p, v, rms, span, n = self.est
        return rollout(p, v, max(0.0, t - t0))
