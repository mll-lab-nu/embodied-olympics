"""The practice partner's eyes: the yellow ball in the two cameras' frames of its observation (one PNG: 2 rows = the
cameras of /spec cameras, 4 columns = frames, view_steps), triangulated per frame, and a flight fitted to the frames
since the ball's last event (a hit or a bounce, from the observation's `heard`). Numpy + Pillow only.

    E = Eyes(spec)
    E.see(observation) -> [(step, xyz own frame)]          the frames where both cameras see the ball
    T = Track(flight); T.add(samples, segment_start_step); T.state(step) -> (p, v) at that step or None
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

DT = 0.01
G = 9.81


class Cam:
    def __init__(self, c: dict):
        self.pos = np.array(c["position"], float)
        self.fw = np.array(c["forward"], float)
        self.fw /= np.linalg.norm(self.fw)
        self.up = np.array(c["up"], float)
        self.up /= np.linalg.norm(self.up)
        self.rt = np.cross(self.fw, self.up)
        self.f = float(c.get("focal_px", 579.4))
        pp = c.get("principal_point_px", [320, 240])
        self.cx, self.cy = float(pp[0]), float(pp[1])
        self.w, self.h = (int(x) for x in c.get("tile_px", [640, 480]))

    def ray(self, u, v):
        d = self.fw + ((u - self.cx) / self.f) * self.rt - ((v - self.cy) / self.f) * self.up
        return self.pos, d / np.linalg.norm(d)

    def project(self, X):
        r = np.asarray(X, float) - self.pos
        z = r @ self.fw
        if z <= 0.05:
            return None
        return self.cx + self.f * (r @ self.rt) / z, self.cy - self.f * (r @ self.up) / z


def yellow(t: np.ndarray) -> np.ndarray:
    """The yellow ball's pixels: bright red and green, little blue (the court is blue, its surround green, the lines
    white, the robots grey and black, the net dark)."""
    r = t[..., 0].astype(np.int16)
    g = t[..., 1].astype(np.int16)
    b = t[..., 2].astype(np.int16)
    return (g > 110) & (r > 90) & (g - b > 70) & (r - b > 50) & (np.abs(r - g) < 70)


def blob(t: np.ndarray):
    """The ball's centre (u, v) in one tile, or None."""
    m = yellow(t)
    m[:16, :120] = False                         # the time stamp
    ys, xs = np.nonzero(m)
    if len(xs) == 0 or len(xs) > 2500:
        return None
    mx, my = np.median(xs), np.median(ys)
    sel = (np.abs(xs - mx) <= 14) & (np.abs(ys - my) <= 14)
    if sel.sum() == 0:
        return None
    return float(np.mean(xs[sel])) + 0.5, float(np.mean(ys[sel])) + 0.5


def triangulate(rays):
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    X = np.linalg.solve(A, b)
    res = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - o)) for o, d in rays]
    return X, float(np.sqrt(np.mean(np.square(res))))


class Eyes:
    def __init__(self, spec: dict):
        self.cams = [Cam(c) for c in spec.get("cameras", [])]

    def see(self, observation: dict, max_res: float = 0.04) -> list:
        png = observation.get("image_png_b64")
        steps = observation.get("view_steps") or []
        if not png or not self.cams or not steps:
            return []
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(png))).convert("RGB"))
        out = []
        for j, k in enumerate(steps):
            rays = []
            for i, c in enumerate(self.cams):
                tile = img[i * c.h:(i + 1) * c.h, j * c.w:(j + 1) * c.w]
                uv = blob(tile)
                if uv is not None:
                    rays.append(c.ray(*uv))
            if len(rays) == 2:
                X, res = triangulate(rays)
                if res < max_res and -0.2 < X[2] < 5.0:
                    out.append((int(k), X))
        return out


class Track:
    """The current flight segment's samples (since the ball's last hit or bounce) and its fitted state."""

    def __init__(self, flight):
        self.F = flight
        self.k0 = None
        self.samples: dict = {}

    def reset(self, k0):
        self.k0, self.samples = k0, {}

    def add(self, found, k0):
        if k0 != self.k0:
            self.reset(k0)
        for k, X in found:
            if k >= k0 + 1:
                self.samples[int(k)] = np.asarray(X, float)

    def fit(self, n_max=12):
        """(step of the last sample, p, v) there from the last samples (gravity and drag, by Gauss-Newton on the
        initial state), or None."""
        ks = sorted(self.samples)[-n_max:]
        if len(ks) < 3:
            return None
        t = np.array([(k - ks[-1]) * DT for k in ks])
        X = np.array([self.samples[k] for k in ks])
        A = np.c_[np.ones_like(t), t]
        p = np.zeros(3)
        v = np.zeros(3)
        for ax in range(3):
            y = X[:, ax] - (-0.5 * G * t ** 2 if ax == 2 else 0.0)
            sol, *_ = np.linalg.lstsq(A, y, rcond=None)
            p[ax], v[ax] = sol
        # drag over the window: correct the velocity at the last sample by half the window's drag
        sp = float(np.linalg.norm(v))
        win = float(-t[0])
        v = v - 0.5 * win * self.F.kd * sp * v
        return ks[-1], p, v
