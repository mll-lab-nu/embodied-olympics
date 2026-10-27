"""The ball from a seat's two cameras (tennis_g1): our own estimator for the trained players (numpy only).

    Cam(spec_camera)               a camera of /spec cameras (pinhole: position, forward, up, focal, principal point)
    detect(tile) -> (u, v) | None  the yellow ball's centre in one 640 x 480 tile (the yellow-green felt: green and red
                                   high, blue low; the rackets are khaki, the court blue, the surround green)
    BallSim(spec_ball)             the published flight (gravity, quadratic drag) and a court bounce (restitution, a
                                   Coulomb friction impulse; spin unknown, so none), for the extrapolation
    Tracker                        per frame step: both cameras' detections triangulated; the samples of the current
                                   flight (since the ball was last played, cut at a bounce) fitted (gravity over at most
                                   6 frames = 100 ms), then flown forward to the step asked (the camera latency and the
                                   reaction delay: the policies are trained on the ball's present state)
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.01                                 # control step (s)
G = 9.81
RHO = 1.21


class Cam:
    def __init__(self, c: dict):
        self.name = c.get("name")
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


def detect(t: np.ndarray, near=None, win: int = 40):
    """The ball's centre (u, v) in a tile (H x W x 3 uint8) or None. `near` (u, v): search a window around it first."""
    boxes = []
    if near is not None:
        u0, v0 = int(near[0]), int(near[1])
        boxes.append((max(0, v0 - win), min(t.shape[0], v0 + win), max(0, u0 - win), min(t.shape[1], u0 + win)))
    boxes.append((0, t.shape[0], 0, t.shape[1]))
    for y0, y1, x0, x1 in boxes:
        s = t[y0:y1, x0:x1].astype(np.int16)
        r, g, b = s[..., 0], s[..., 1], s[..., 2]
        m = (g > 60) & (r > 50) & (g - b > 55) & (2 * b < g)   # the khaki racket's highlights have b > g / 2
        if y0 < 16 and x0 < 120:                          # the time stamp (white text) never matches, but be sure
            m[:max(0, 16 - y0), :max(0, 120 - x0)] = False
        ys, xs = np.nonzero(m)
        if len(xs) == 0 or len(xs) > 400:
            continue
        mx, my = np.median(xs), np.median(ys)
        sel = (np.abs(xs - mx) <= 8) & (np.abs(ys - my) <= 8)
        if sel.sum() == 0:
            continue
        wgt = (g[ys[sel], xs[sel]] - b[ys[sel], xs[sel]]).astype(float)
        return (float(np.sum(xs[sel] * wgt) / wgt.sum()) + 0.5 + x0, float(np.sum(ys[sel] * wgt) / wgt.sum()) + 0.5 + y0)
    return None


class BallSim:
    """Gravity, quadratic drag, a court bounce (z = radius); no spin (a camera does not see it)."""

    def __init__(self, ball: dict):
        self.r = float(ball["radius_m"])
        self.k = 0.5 * RHO * float(ball["drag_cd"]) * math.pi * self.r ** 2 / float(ball["mass_kg"])
        self.e = float(ball["court_restitution"])
        self.mu = float(ball.get("court_friction") or 0.6)
        self.ret = ball.get("tangent_retention")
        self.gain_t = 1.0                 # the tangential bounce of this match's balls relative to the model (spin):
        self.gain_z = 1.0                 # learnt from the bounces the tracker saw (Tracker._learn)

    def fly(self, p, v, t: float, h: float = 0.002):
        p, v = np.array(p, float), np.array(v, float)
        n = max(0, int(round(t / h)))
        for _ in range(n):
            a = np.array([0.0, 0.0, -G]) - self.k * np.linalg.norm(v) * v
            v = v + a * h
            p = p + v * h
            if p[2] < self.r and v[2] < 0:
                p[2] = self.r
                vz = -v[2]
                if self.ret is not None:
                    v[:2] *= float(self.ret)
                else:
                    vt = np.linalg.norm(v[:2])
                    if vt > 1e-9:
                        dv = min(self.mu * (1.0 + self.e) * vz, (2.0 / 7.0) * vt)
                        v[:2] *= (vt - dv) / vt
                v[:2] *= self.gain_t
                v[2] = self.e * vz * self.gain_z
        return p, v


def first_bounce(sim: "BallSim", p, v, t_max: float, h: float = 0.002):
    """(t, position) of the first court contact within t_max, or None (the flight of BallSim.fly)."""
    p, v = np.array(p, float), np.array(v, float)
    for i in range(max(0, int(round(t_max / h)))):
        a = np.array([0.0, 0.0, -G]) - sim.k * np.linalg.norm(v) * v
        v = v + a * h
        p = p + v * h
        if p[2] < sim.r and v[2] < 0:
            p[2] = sim.r
            return (i + 1) * h, p
    return None


class Tracker:
    """The current flight's triangulated samples {control step: position} and its state at a step.

    A flight starts when the ball is played (the referee's state says when: t_since_played, latency 0); its first
    camera frames arrive camera_latency_steps later. Until the flight has 3 consistent samples the estimate uses the
    hit: the previous flight's estimate at the hit step is a pseudo-sample (the ball left the racket there), fitted
    with the first samples; with no sample yet, the previous flight flown on (what the cameras last showed)."""

    MAX_RES = 0.05                       # m: a triangulation worse than this is no detection
    FIT_N = 6                            # samples in the fit (100 ms at 50 Hz)
    FIT_TOL = 0.03                       # m: a sample further than this from the parabola cuts the window (a bounce)

    def __init__(self, cams: list, sim: BallSim, half_length: float = 5.5):
        self.cams, self.sim = cams, sim
        self.half_length = float(half_length)
        self.bounce = None               # (bounce step, the model's post-bounce velocity) awaiting its samples
        self.learnt = {"n": 0, "t": [], "z": []}
        self.key = None
        self.samples: dict = {}
        self.last_uv = [None] * len(cams)
        self.prev = None                 # (step, p, v) of the last estimate
        self.anchor = None               # (hit step, position) of the current flight's start

    def new_flight(self, key, k_hit=None, toward=None):
        """A new flight `key` (point, played step). k_hit: the step it was played; toward: "you" | "opponent" (the
        state's ball_state): until its first samples arrive the estimate is a prior from the hit point, a flight to
        the middle of that half (a typical rally shot: 7 m/s across, over the net), not the old flight reversed."""
        if key == self.key:
            return
        self._finish_bounce()
        new_point = not (isinstance(key, tuple) and isinstance(self.key, tuple) and key[:1] == self.key[:1])
        self.key, self.samples, self.anchor, self.anchor_kind = key, {}, None, None
        if new_point:                             # a new point (key[0]): nothing carries over
            self.prev = None
        if self.prev is not None and k_hit is not None and int(k_hit) >= self.prev[0]:
            k0, p0, v0 = self.prev
            self.anchor = (int(k_hit), self.sim.fly(p0, v0, (int(k_hit) - k0) * DT)[0])
            self.anchor_kind = "hit"
            if toward in ("you", "opponent"):
                ph = np.array(self.anchor[1], float)
                ty = -0.5 * self.half_length if toward == "you" else 0.5 * self.half_length
                T = max(0.4, abs(ty - ph[1]) / 7.0)
                v = np.array([(0.0 - ph[0]) / T, (ty - ph[1]) / T, (self.sim.r - ph[2] + 0.5 * G * T * T) / T])
                self.prev = (int(k_hit), ph, v)

    def seen(self, k: int) -> bool:
        return k in self.samples or k in getattr(self, "_misses", set())

    def detect_frame(self, tiles: list) -> list:
        """The ball's (u, v) in each camera's tile of one frame step (None: not found); frames in step order (each
        camera's search starts near its previous detection)."""
        uvs = []
        for i, t in enumerate(tiles):
            uv = detect(t, self.last_uv[i])
            self.last_uv[i] = uv
            uvs.append(uv)
        return uvs

    def add_frame(self, k: int, tiles: list):
        """One frame step's tiles (one per camera, the seat's order). A step seen before is skipped."""
        if self.seen(k):
            return
        self.add_detections(k, self.detect_frame(tiles))

    def add_detections(self, k: int, uvs: list):
        """One frame step's detections (detect_frame), triangulated into a sample. A step seen before is skipped."""
        if self.seen(k):
            return
        rays = [c.ray(*uv) for c, uv in zip(self.cams, uvs) if uv is not None]
        if len(rays) == 2:
            X, res = triangulate(rays)
            if res < self.MAX_RES and -0.2 < X[2] < 5.0:
                self.samples[int(k)] = X
                return
        self.__dict__.setdefault("_misses", set()).add(int(k))
        if len(self._misses) > 64:
            self._misses = set(sorted(self._misses)[-32:])

    def _fit(self, ks, pts=None):
        pts = pts or {}
        t = np.array([(k - ks[-1]) * DT for k in ks])
        X = np.array([pts[k] if k in pts else self.samples[k] for k in ks])
        A = np.c_[np.ones_like(t), t]
        p, v, worst = np.zeros(3), np.zeros(3), 0.0
        for ax in range(3):
            y = X[:, ax] - (-0.5 * G * t ** 2 if ax == 2 else 0.0)
            sol, *_ = np.linalg.lstsq(A, y, rcond=None)
            p[ax], v[ax] = sol
            worst = max(worst, float(np.max(np.abs(A @ sol - y))))
        return p, v, worst

    def estimate(self, k_to: int):
        """(p, v) at step k_to, or None (module and class text). A bounce the last estimate predicted before the newest
        sample becomes the flight's anchor (the bounce point, the first samples fitted through it)."""
        if self.prev is not None and self.samples:
            k0, p0, v0 = self.prev
            kn = max(self.samples)
            if kn > k0:
                b = first_bounce(self.sim, p0, v0, (kn - k0) * DT)
                if b is not None:
                    kb = k0 + int(math.floor(b[0] / DT + 1e-9))
                    if self.anchor is None or kb > self.anchor[0]:
                        self._finish_bounce()
                        self.anchor = (kb, b[1])
                        self.anchor_kind = "bounce"
                        pb, vb = self.sim.fly(p0, v0, (kb - k0) * DT + 0.004)   # the model's ball just after it
                        self.bounce = (kb, vb)
        ks = sorted(k for k in self.samples if self.anchor is None or k > self.anchor[0])
        est = None
        win = ks[-self.FIT_N:]
        while len(win) >= 3:
            p, v, worst = self._fit(win)
            if worst <= self.FIT_TOL:
                est = (win[-1], p, v)
                break
            win = win[1:]
        if est is None and ks and self.anchor is not None and len(ks) <= 2 and self.anchor_kind == "bounce":
            kh, ph = self.anchor                  # the bounce point (well predicted) and the first samples after it
            p, v, _w = self._fit([kh] + ks, {kh: ph})
            est = (ks[-1], p, v)
        if est is None and len(ks) >= 2:
            p, v, _w = self._fit(ks[-2:])
            est = (ks[-1], p, v)
        if est is None and self.prev is not None:
            k0, p0, v0 = self.prev
            if ks and ks[-1] >= k0:
                p, v = self.sim.fly(p0, v0, (ks[-1] - k0) * DT)
                est = (ks[-1], np.array(self.samples[ks[-1]], float), v)
            elif not ks:
                est = self.prev                   # nothing new: the last estimate, flown on below
        if est is None:
            return None
        self.prev = est
        k0, p, v = est
        if self.bounce is not None and len(ks) >= 3 and est is not None and ks[0] > self.bounce[0]:
            self._finish_bounce(v_fit=(k0, v))
        return self.sim.fly(p, v, (int(k_to) - k0) * DT)

    def _finish_bounce(self, v_fit=None):
        """Learn the court bounce of this match's balls (their spin): the post-bounce velocity fitted from 3 samples,
        flown back to the bounce, against the model's (gains on the tangential and the vertical speed, medians)."""
        if self.bounce is None:
            return
        kb, vm = self.bounce
        self.bounce = None
        if v_fit is None:
            return
        k0, v = v_fit
        g0t, g0z = self.sim.gain_t, self.sim.gain_z
        vb = np.array(v, float) + np.array([0.0, 0.0, G]) * (k0 - kb) * DT      # drag over < 0.1 s: neglected
        vt_m, vt_f = np.linalg.norm(vm[:2]) / max(g0t, 1e-6), np.linalg.norm(vb[:2])
        if vt_m > 1.0 and vm[2] > 0.5 and vb[2] > 0.3:
            self.learnt["t"].append(vt_f / vt_m)
            self.learnt["z"].append(vb[2] / (vm[2] / max(g0z, 1e-6)))
            self.learnt["n"] += 1
            self.sim.gain_t = float(np.clip(np.median(self.learnt["t"][-15:]), 0.6, 1.4))
            self.sim.gain_z = float(np.clip(np.median(self.learnt["z"][-15:]), 0.7, 1.3))
