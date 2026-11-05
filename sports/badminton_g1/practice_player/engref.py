"""badminton_g1's x1 Engineer reference program (G1ENG 10-31): the joint layer with nothing given, at real time. It walks
to the shuttle on the platform's trained walking policy (walker_g1.py, rl/g1_walk.npz: trained on the official GPU
twin, the platform's weights, never in a player seat) and hits it with the joint reference's canned forehand
(builtin_players.CANNED, scheduled to the step by canned_rows). sport.toml [modes.low] oracle_class.

  perception  (Eye, its own process over HTTP) each camera frame: the orange cork in both head-camera tiles -> rays;
              a flight (drag model) fitted to the rays of the shot under way (the last FIT_N frames, Gauss-Newton,
              warm-started); the prediction to the floor -> the contact: the first point on its half where it falls
              through the head's height of a stroke option (rl/g1_strokes.json: the canned stroke at time scales
              0.8-1.25 x contact rows, measured on the walking G1) whose return (the impact law, the flight) lands
              in the far court, at least MIN_LEAD_S ahead; the pelvis target = contact - the option's head offset
              (turned by the pelvis's yaw); shots predicted to land out are let go. The other's serve (G1FIX
              11-02): its toss is tracked before it (TossTrack: a straight fall, the toss point from the rays), the
              serve's start is the toss at the heard serve (else the service law's prior: the server's spot, below
              1.15 m), its frames count from 2 steps after the hit and the first fit takes 2 frames; until that
              first plan the receiver stays at its spot
  legs        (control loop, every 2 control steps = 20 ms) the walking policy on the seat's own state: the command
              from a position controller towards the target (facing the net), home after its own shot
  stroke      the canned forehand's arm rows sent with the legs' rows once the contact is CANNED_CONTACT_ROW + SEND
              steps ahead (hold rows before it); re-timed while the arm still holds
  serve       before the serve is delivered both robots' feet must stay put (Law 9.1.4, 3 cm): a stiff stand on the
              legs (builtin_players.stand_plan, no walking), the toss high above the contact, the canned stroke timed
              to the toss's effect step (as builtin_players.Reference at the joint layer); the walker afterwards
  falls       nothing (no get-up): it waits for the next placement

play(c) is the x1 HTTP loop (core/client.py main calls it): one observe per 2 control steps (the state now and the
frame of k - L), the frame to the perception process, the decision, one act (not waited for): about 100 requests per
second, within the seat's budget (/spec request_limits, 135 at 10 ms). In process (diag/engdrill.py) see() and
decide() are called directly.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

import g1kit as BP                               # its own helpers (G1FIX: as builtin_players had them)
import contact as CT                             # the impact law (the toolkit's /opt/ro/lib/contact.py)
import walker_g1 as WK

DT = 0.01
GRAV = BP.GRAV
K_DRAG = BP.K_DRAG
ROW = BP.CANNED_CONTACT_ROW                      # 77: the canned stroke's contact row
HIT_REL = np.asarray(BP.HIT_TABLE[ROW], float)   # the head at contact relative to the pelvis (x, y) and its height
ZC = float(HIT_REL[2])
DEBUG = os.environ.get("ENGREF_DEBUG") == "1"


def _pct(xs):
    xs = [float(x) for x in xs]
    if not xs:
        return None
    a = np.asarray(xs)
    return {"n": len(xs), "p50": round(float(np.percentile(a, 50)), 4), "p99": round(float(np.percentile(a, 99)), 4),
            "max": round(float(a.max()), 4)}


# ---------------------------------------------------------------------------------------------- the flight fit
def _integrate(X, t_out, dt=0.002):
    """Batched flights: X (B, 6) = (p, v) at time 0 -> positions (B, len(t_out), 3) at the (sorted) times t_out."""
    p, v = X[:, :3].copy(), X[:, 3:].copy()
    out = np.empty((X.shape[0], len(t_out), 3))
    t, i, n = 0.0, 0, len(t_out)
    g = np.array([0.0, 0.0, -GRAV])
    while i < n and t_out[i] <= 1e-9:
        out[:, i] = p
        i += 1
    while i < n:
        s = np.sqrt((v * v).sum(1, keepdims=True))
        v = v + (g - K_DRAG * s * v) * dt
        p = p + v * dt
        t += dt
        while i < n and t_out[i] <= t + 1e-9:
            out[:, i] = p
            i += 1
    return out


def detect_size(img):
    """builtin_players.detect plus the cork's pixel count: (u, v, n) or None."""
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    c = r - b
    m = (r > 90) & (c > 45) & (g - b > 0.15 * c) & (g - b < 0.75 * c)
    ys, xs = np.nonzero(m)
    if len(xs) < 3 or len(xs) > 4000:
        return None
    mx, my = np.median(xs), np.median(ys)
    sel = (np.abs(xs - mx) <= 40) & (np.abs(ys - my) <= 40)
    h, w = img.shape[:2]
    if not sel.any() or xs[sel].min() <= 0 or ys[sel].min() <= 0 or xs[sel].max() >= w - 1 or ys[sel].max() >= h - 1:
        return None
    return float(xs[sel].mean()) + 0.5, float(ys[sel].mean()) + 0.5, int(sel.sum())


class FlightFit:
    """Rays of the cork (frame time, origin, direction) -> (t0, p0, v0) under the documented flight (drag)."""

    FIT_N = 60                                   # frames in a fit (1.2 s at one frame per 20 ms)
    MIN_FRAMES, MIN_SPAN = 4, 0.06
    SIGMA_RAY = 0.005                            # m: a ray's miss at the cork's distance (the priors' unit)
    OUTLIER_RAD = 2.0 / 325.0                    # a sighting more than 2 px off the fitted flight is dropped
    RANGE_REL = 0.07                             # the cork's size gives its range to 7 % (one tile, 1 sigma)
    USE_RANGE = False                            # the cork's size as its range: biased the fits (drills): off
    RANGE_K = 36.9                               # range (m) = RANGE_K / sqrt(cork pixels) (measured: the 12 cm cork)
    PRIOR = {"z": (1.4, 0.35), "y": (1.6, 0.8)}  # where a shot starts (the hitter's half, the hitter's racket
                                                 # height: robots 0.9-1.9 m, the machine 1.6 m), at the heard time

    def __init__(self, t_hit=None, prior=None, min_frames=None, min_span=None):
        self.frames = []                         # (t, [(o, d), ...])
        self.est = None                          # (t0, p0, v0, rms)
        self.t_hit = t_hit                       # when the shot was played (state.t_since_played): the prior's time
        if prior is not None:                    # a serve's launch (serve_prior): x, y, z with their spreads
            self.PRIOR = prior
        if min_frames is not None:
            self.MIN_FRAMES = int(min_frames)
        if min_span is not None:
            self.MIN_SPAN = float(min_span)

    def add(self, t, rays):
        if not rays or any(abs(t - f[0]) < 1e-6 for f in self.frames):
            return self.est
        self.frames.append((t, rays))
        self.frames.sort(key=lambda f: f[0])
        return self.solve()

    def solve(self):
        fr = self.frames[-self.FIT_N:]
        if len(fr) < self.MIN_FRAMES or fr[-1][0] - fr[0][0] < self.MIN_SPAN:
            return None
        t0 = fr[0][0]
        ts = np.array([t - t0 for t, rs in fr for _ in rs])
        O = np.array([r[0] for _, rs in fr for r in rs])
        D = np.array([r[1] for _, rs in fr for r in rs])
        RG = np.array([r[2] if len(r) > 2 and r[2] else np.nan for _, rs in fr for r in rs])
        has_rg = np.isfinite(RG)
        wr = np.where(has_rg, self.SIGMA_RAY / (self.RANGE_REL * np.where(has_rg, RG, 1.0)), 0.0)
        P = np.eye(3)[None] - D[:, :, None] * D[:, None, :]
        tu, inv = np.unique(np.round(ts, 6), return_inverse=True)
        if self.est is not None:                 # warm start: the last estimate carried to t0
            e0, p, v, _ = self.est
            x = np.r_[p, v]
            if t0 > e0:
                q = _integrate(x[None], np.array([t0 - e0]))[0, 0]
                q2 = _integrate(x[None], np.array([t0 - e0 + 0.01]))[0, 0]
                x = np.r_[q, (q2 - q) / 0.01]
        dh = None if self.t_hit is None or self.t_hit > t0 else t0 - self.t_hit
        wz = self.SIGMA_RAY / self.PRIOR["z"][1]
        wy = self.SIGMA_RAY / self.PRIOR["y"][1]
        px = self.PRIOR.get("x")
        wx = self.SIGMA_RAY / px[1] if px is not None else 0.0
        if self.est is None:                     # no drag, linear: P (p + v t + g t^2 / 2 - o) = 0 (+ the prior)
            A = np.concatenate([np.concatenate([P, ts[:, None, None] * P], 2)], 0).reshape(-1, 6)
            g = np.array([0.0, 0.0, -GRAV])
            B = np.einsum("nij,nj->ni", P, O - 0.5 * g * ts[:, None] ** 2).reshape(-1)
            if dh is not None:
                A = np.vstack([A, wz * np.array([0, 0, 1, 0, 0, -dh]), wy * np.array([0, 1, 0, 0, -dh, 0])])
                B = np.r_[B, wz * (self.PRIOR["z"][0] + 0.5 * GRAV * dh * dh), wy * self.PRIOR["y"][0]]
                if px is not None:
                    A = np.vstack([A, wx * np.array([1, 0, 0, -dh, 0, 0])])
                    B = np.r_[B, wx * px[0]]
            x = np.linalg.lstsq(A, B, rcond=None)[0]
        eps = np.r_[np.full(3, 1e-3), np.full(3, 1e-3)]
        lam = 1e-3
        for _ in range(8):
            X = np.vstack([x, x + np.diag(eps)])
            Q = _integrate(X, tu)[:, inv]                                  # (7, nrays, 3)
            R = np.einsum("nij,bnj->bni", P, Q - O[None]).reshape(7, -1)   # residuals
            if has_rg.any():                                               # the cork's size: its range
                rgq = np.linalg.norm(Q - O[None], axis=2)
                R = np.hstack([R, (wr[None] * np.where(has_rg[None], rgq - np.nan_to_num(RG)[None], 0.0))])
            if dh is not None:                                             # the prior on the shot's start
                if self.PRIOR.get("drag"):                                 # back to the heard time with the drag
                    acc = -K_DRAG * np.sqrt((X[:, 3:] ** 2).sum(1, keepdims=True)) * X[:, 3:]   # (a serve's
                    acc[:, 2] -= GRAV                                      # 8 m/s: 14 m/s^2, more than g)
                else:
                    acc = np.zeros((len(X), 3))
                    acc[:, 2] = -GRAV
                zh = X[:, 2] - X[:, 5] * dh + 0.5 * acc[:, 2] * dh * dh
                yh = X[:, 1] - X[:, 4] * dh + 0.5 * acc[:, 1] * dh * dh
                R = np.hstack([R, (wz * (zh - self.PRIOR["z"][0]))[:, None], (wy * (yh - self.PRIOR["y"][0]))[:, None]])
                if px is not None:
                    R = np.hstack([R, (wx * (X[:, 0] - X[:, 3] * dh + 0.5 * acc[:, 0] * dh * dh - px[0]))[:, None]])
            r0 = R[0]
            J = ((R[1:] - R[:1]) / eps[:, None]).T
            H = J.T @ J
            dx = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -J.T @ r0)
            x = x + dx
            if np.abs(dx[:3]).max() < 1e-4 and np.abs(dx[3:]).max() < 1e-3:
                break
        Q = _integrate(x[None], tu)[0][inv]
        miss = np.linalg.norm(np.einsum("nij,nj->ni", P, Q - O), axis=1) / np.maximum(np.linalg.norm(Q - O, axis=1), 0.1)
        bad = miss > self.OUTLIER_RAD
        if bad.any() and not getattr(self, "_refit", False) and (~bad).sum() >= 6:
            keep = set(np.nonzero(~bad)[0].tolist())            # drop the outlying sightings (a cork partly hidden
            i = 0                                                # or merged with something orange) and fit again
            frames = []
            for t, rs in self.frames:
                rs2 = []
                for r in rs:
                    if t < fr[0][0] - 1e-9 or i in keep or t > fr[-1][0] + 1e-9:
                        rs2.append(r)
                    if fr[0][0] - 1e-9 <= t <= fr[-1][0] + 1e-9:
                        i += 1
                if rs2:
                    frames.append((t, rs2))
            self.frames, self._refit = frames, True
            self.est = None
            try:
                return self.solve()
            finally:
                self._refit = False
        rms = float(np.sqrt(np.mean(np.einsum("nij,nj->ni", P, Q - O) ** 2) * 3))
        if not np.isfinite(rms) or not np.all(np.isfinite(x)):
            self.est = None
            return None
        if dh is not None and self.PRIOR.get("drag"):          # G1FIX: a serve's fit keeps its start within 3
            v = x[3:]                                          # spreads of the launch prior (else it is no fit)
            acc = -K_DRAG * float(np.linalg.norm(v)) * v + np.array([0.0, 0.0, -GRAV])
            start = x[:3] - v * dh + 0.5 * acc * dh * dh
            if any(abs(start[i] - self.PRIOR[a][0]) > 3 * self.PRIOR[a][1] for i, a in enumerate("xyz") if a in self.PRIOR):
                self.est = None
                return None
        self.est = (t0, x[:3], x[3:], rms)
        return self.est


class TossTrack:
    """G1FIX 11-02: the other's toss before its serve, from our cameras. A toss leaves the server's hand with no
    horizontal speed (court.toss: straight up at most 0.5 m, or released from rest), so the cork falls straight down
    under gravity and drag; its rays over the fall fix the toss point (the fall's angular speed against g gives the
    distance), and so where the serve starts: the toss's position at the heard serve. Unknowns: the toss point (3) and
    the vertical speed (1) at the toss step (serve.tossed_at_step)."""

    MIN_FRAMES, MIN_SPAN, MAX_RMS = 4, 0.05, 0.02

    def __init__(self, key, t_toss):
        self.key, self.t_toss = key, float(t_toss)
        self.frames, self.est = [], None         # est: (px, py, pz, vz at t_toss, rms)

    @staticmethod
    def _z(z0, vz, ts, dt=0.002):
        """Heights at the times ts (s after the toss, sorted) of a vertical flight from z0 at vz (gravity, drag)."""
        out, z, v, t, i = np.empty(len(ts)), float(z0), float(vz), 0.0, 0
        while i < len(ts):
            while i < len(ts) and ts[i] <= t + 1e-9:
                out[i] = z
                i += 1
            v -= (GRAV + K_DRAG * abs(v) * v) * dt
            z += v * dt
            t += dt
        return out

    def add(self, t, rays):
        if not rays or any(abs(t - f[0]) < 1e-6 for f in self.frames):
            return self.est
        self.frames.append((float(t), rays))
        return self.solve()

    def solve(self):
        fr = sorted(self.frames, key=lambda f: f[0])
        if len(fr) < self.MIN_FRAMES or fr[-1][0] - fr[0][0] < self.MIN_SPAN:
            return None
        ts = np.array([t - self.t_toss for t, rs in fr for _ in rs])
        O = np.array([r[0] for _, rs in fr for r in rs])
        D = np.array([r[1] for _, rs in fr for r in rs])
        P = np.eye(3)[None] - D[:, :, None] * D[:, None, :]
        order = np.argsort(ts)
        A = np.concatenate([P, (P[:, :, 2] * ts[:, None])[:, :, None]], 2).reshape(-1, 4)   # no drag: linear
        B = np.einsum("nij,nj->ni", P, O + 0.5 * GRAV * (ts ** 2)[:, None] * np.array([0.0, 0.0, 1.0])).reshape(-1)
        x = np.linalg.lstsq(A, B, rcond=None)[0]

        def res(x):
            z = np.empty(len(ts))
            z[order] = self._z(x[2], x[3], ts[order])
            Q = np.stack([np.full(len(ts), x[0]), np.full(len(ts), x[1]), z], 1)
            return np.einsum("nij,nj->ni", P, Q - O).reshape(-1)
        for _ in range(4):
            r0 = res(x)
            J = np.stack([(res(x + e) - r0) / 1e-4 for e in np.eye(4) * 1e-4], 1)
            x = x + np.linalg.lstsq(J, -r0, rcond=None)[0]
        rms = float(np.sqrt(np.mean(res(x) ** 2) * 3))
        if not np.isfinite(rms) or not np.all(np.isfinite(x)) or rms > self.MAX_RMS:
            self.est = None
            return None
        self.est = (*[float(v) for v in x], rms)
        return self.est

    def at(self, t):
        """The cork's position at time t (s, the world's clock) on the fitted toss, or None."""
        if self.est is None or t < self.t_toss:
            return None
        px, py, pz, vz, _ = self.est
        return np.array([px, py, float(self._z(pz, vz, np.array([t - self.t_toss]))[0])])


def predict(p, v, t_max=3.0, dt=0.002, every=5):
    """[(t, p, v)] every `every` x dt of the flight until the floor."""
    out = []
    p, v = np.array(p, float), np.array(v, float)
    g = np.array([0.0, 0.0, -GRAV])
    t, n = 0.0, 0
    while t < t_max:
        if n % every == 0:
            out.append((t, p.copy(), v.copy()))
        if p[2] <= 0.0:
            break
        s = math.sqrt(float(v @ v))
        v = v + (g - K_DRAG * s * v) * dt
        p = p + v * dt
        t += dt
        n += 1
    return out


# ---------------------------------------------------------------------------------------------- perception
class Eye:
    """Frames -> the shot's contact plan {key, k_c, contact, target, land, in, rms, k_fit}."""

    MIN_LEAD_S = 0.15                            # a contact at least this far ahead of the newest frame's time + L
    MIN_SCALE = float(os.environ.get("ENGREF_MIN_SCALE", "0"))   # the fastest stroke allowed (time scale)
    SPEED = (0.7, 0.9)                           # m/s sideways, in depth: the walker's (set by EngReference)
    SKIP = 8                                     # the first frames after a hit are not used (the cork leaves the
                                                 # hitter partly hidden: sightings 4 px off, drills 10-31)
    SLOW_BONUS = float(os.environ.get("ENGREF_SLOW", "0"))
    X_MARGIN = float(os.environ.get("ENGREF_XMARGIN", "0.4"))   # m: a return counts as good this far inside the
    NET_MARGIN = float(os.environ.get("ENGREF_NETMARGIN", "0.5"))   # sidelines, and this far over the net top
    BH_NET = float(os.environ.get("ENGREF_BH_NET", "0"))   # m: more net clearance asked of the backhands
    FH_BONUS = float(os.environ.get("ENGREF_FH_BONUS", "0.3"))   # the choice's preference for the forehand
    W_X = float(os.environ.get("ENGREF_WX", "1.0"))
    side = None
    BH_X = float(os.environ.get("ENGREF_BH_X", "0.0"))      # m: contacts right of this (from the pelvis) -> forehand
    BH_LO = float(os.environ.get("ENGREF_BH_LO", "-0.3"))   # m: first fits further left than this are the ones
                                                 # off by up to 1 m (serves into the body): the forehand, as without
                                                 # a backhand (round 4, recorded duels)
    BAND_T = float(os.environ.get("ENGREF_BAND_T", "1.0"))   # s: BH_LO applies when the contact is this close
    LATE_TOL = float(os.environ.get("ENGREF_LATE_TOL", "0.1"))   # s: the forehand's lateness the backhand needs
    LATE_MARGIN = float(os.environ.get("ENGREF_LATE_MARGIN", "0.2"))   # s: the backhand this much less late
    DB = float(os.environ.get("ENGREF_DB", "0.1"))   # m: the dead band about BH_X (unused since round 4b)
    SIDE_WAIT_E = float(os.environ.get("ENGREF_SIDE_WAIT", "0"))   # s: the eye decides the side this long after
    first_k = None                               # the shot's first plan (before: both sides, by the score)
    prev_dx = None
    SIDE_N = int(os.environ.get("ENGREF_SIDE_N", "1"))   # the side is decided at the shot's n-th plan
    BASE_RULE = os.environ.get("ENGREF_BASE_RULE", "geom")   # geom | score | fhfirst (sticky side, forehand first: tried
                                                 # round 3, more serve aces; kept for the record)
    base_choice = None
    SHOT_AIM = os.environ.get("ENGREF_AIM", "middle")      # middle | corners (returns at the far corners)
    T_BIAS = 0.01                                # s: the fits' flights come down this much early (drills, 10-31)
    LAND_CORR_V2 = {"x": -0.39, "y": {0.8: -0.5, 0.9: -0.5, 1.0: -0.43, 1.1: -0.27, 1.25: -0.37, 1.4: -0.51, 1.6: -0.62,
                                      1.8: -0.57}}   # the faster walker's forehands (678 hits of 24 drills, 10-31)
    V2 = False                                   # set by EngReference when the walker is the faster one
    HEAD_CORR = float(os.environ.get("ENGREF_HEADCORR", "0"))   # the share of HEAD_CORR_V2 applied (tuning;
                                                 # 1: high 67 % vs 76 %, worse, 10-31)
    HEAD_CORR_V2 = {1.0: (0.005, 0.072, 0.034), 1.1: (-0.001, 0.064, 0.055), 1.25: (-0.005, 0.073, 0.044),
                    1.4: (-0.011, 0.047, 0.055), 1.6: (-0.021, 0.033, 0.074), 1.8: (-0.01, 0.003, 0.044)}
                                                 # m, robot frame: the forehand head at contact minus the table's
                                                 # (the table is measured standing; f4 walker, 640 contacts, 10-31)

    def walk_corr(self):
        """The faster walker's head offsets applied to the forehand options (once)."""
        if getattr(self, "_walk_corr", False) or not self.HEAD_CORR:
            return
        self._walk_corr = True
        for o in self.table.options:
            d = self.HEAD_CORR_V2.get(o["scale"]) if o.get("base", "fh") == "fh" else None
            if d is not None:
                o["rel"] = [round(a + self.HEAD_CORR * b, 4) for a, b in zip(o["rel"], d)]

    def land_corr(self, o):
        b = o.get("base", "fh")
        if b != "fh":
            if self.V2 and b in self.LAND_CORR_BY_V2:
                cx, cy = self.LAND_CORR_BY_V2[b]
                return (cx.get(o["scale"], cx["all"]), cy.get(o["scale"], cy["all"]))
            return self.LAND_CORR_BY.get(b, self.LAND_CORR)
        if self.V2:
            return (self.LAND_CORR_V2["x"], self.LAND_CORR_V2["y"].get(o["scale"], -0.42))
        return self.LAND_CORR

    LAND_CORR_BY = {"bh1": (0.07, -0.29), "bh5": (-0.41, -0.33)}   # per base stroke (round 2: the backhands,
                                                 # 36 / 3 hits of truth-flight drills with the f2 walker)
    LAND_CORR_BY_V2 = {"bh1": ({"all": 0.68, 0.9: 0.84, 1.0: 0.77, 1.1: 0.61, 1.25: 0.36},
                               {"all": -0.24, 1.0: -0.12, 1.1: -0.21, 1.25: -0.19}),
                       "bh5": ({"all": 0.33, 0.8: 0.28}, {"all": -0.69}),
                       "bh6": ({"all": 0.51, 0.8: 0.35, 0.9: 0.8, 1.0: 0.68, 1.1: 0.68, 1.25: 0.36, 1.4: 0.21},
                               {"all": -0.57, 0.8: -0.41, 0.9: -0.98, 1.0: -0.35, 1.1: -0.48, 1.25: -0.61, 1.4: -0.32}),
                       "bh7": ({"all": 0.35, 0.9: 0.54, 1.0: 0.33, 1.1: 0.59, 1.4: -0.09},
                               {"all": -0.17, 0.9: -0.43, 1.0: -0.15, 1.1: -0.32, 1.4: -0.01})}
                                                 # the faster walker's backhands: bh1 / bh5 196 returns of 16 camera
                                                 # drills (round 3); bh6 / bh7, the optimised ones, 348 returns of
                                                 # camera drills and duels (round 4)
    LAND_CORR = (-0.8, -0.48)                    # m: the returns land this much left and short of the impact model
                                                 # with the table's head state (200 hits of 8 drills, 10-31)
    MAX_RMS = 0.03
    # G1FIX 11-02 (receive planned earlier): a serve's flight starts at the server's racket, and where that is follows
    # from the service law (the server's feet stay at its spot, the shuttle is hit below 1.15 m) and the G1's reach;
    # with that prior at the heard time the first fit needs fewer frames and its depth (along the cameras' view, the
    # worst-seen direction of a serve coming at the receiver) is held from the first frame on
    SERVE = os.environ.get("ENGREF_SERVE_PRIOR", "1") == "1"
    SERVE_SKIP = int(os.environ.get("ENGREF_SERVE_SKIP", "2"))      # steps after the serve before its frames count
    SERVE_MIN_FRAMES = int(os.environ.get("ENGREF_SERVE_MINF", "3"))
    SERVE_HEAD = (-0.4, -0.35, 0.9)              # m, our frame: the server's racket head from its pelvis at the hit
    SERVE_SIGMA = (0.4, 0.35, 0.2)               # (ahead of it and to its right; below 1.15 m) and the spread

    TOSS = os.environ.get("ENGREF_TOSS", "1") == "1"   # the other's toss tracked before its serve (TossTrack)
    TOSS_SIGMA = (0.05, 0.08, 0.05)              # m: the launch prior's spread from a held toss fit
    TOSS_MIN_FRAMES = int(os.environ.get("ENGREF_TOSS_MINF", "2"))   # a serve's first fit with a toss prior
    toss = None

    def toss_frame(self, k_frame, png_b64, cams, point, k_toss):
        """One frame of the other's toss before its serve (point, the toss's step): its rays to the toss fit."""
        if not self.TOSS or k_toss is None or not png_b64:
            return None
        key = (point, int(k_toss))
        if self.toss is None or self.toss.key != key:
            self.toss = TossTrack(key, int(k_toss) * DT)
        if k_frame < int(k_toss) + 2:
            return None
        T = [png_b64] if isinstance(png_b64, list) else BP.tiles({"image_png_b64": png_b64})   # (one frame's tiles,
        if T is None:                                                                      # or a PNG: its newest
            return None                                                                    # frame, the last column)
        rays = []
        for i, img in enumerate(T[-1][:len(cams)]):
            det = detect_size(img)
            if det is not None:
                o, d = BP.ray(cams[i], det[:2], self.f)
                rays.append((o, d))
        return self.toss.add(k_frame * DT, rays) if rays else None

    def launch_prior(self, point, t_hit, right):
        """The other's serve's launch prior: from its toss (TossTrack) when that fit holds, else serve_prior.
        (prior, its source)."""
        tt = self.toss
        if self.TOSS and tt is not None and tt.key[0] == point and tt.est is not None:
            q = tt.at(t_hit)
            if q is not None and 0.3 <= q[2] <= 1.3:
                ex, ey, ez = self.TOSS_SIGMA
                return {"x": (float(q[0]), ex), "y": (float(q[1]), ey), "z": (float(q[2]), ez), "drag": True}, "toss"
        return self.serve_prior(right), "spot"

    ANTICIPATE = os.environ.get("ENGREF_ANTICIPATE", "1") == "1"   # D-g1fix-e B (Chi 11-02)
    cur_serve = None
    serve_memory = None

    def remember(self):
        """At the end of a serve's tracking: its fitted flight (at the heard time, relative to its launch point) kept
        per service court, so the next serve to that court is anticipated (anticipate)."""
        cs, fit = self.cur_serve, self.fit
        if cs is None or fit is None or fit.est is None:
            return
        right, t_hit, mu = cs
        e0, p, v, rms = fit.est
        if rms > self.MAX_RMS:
            return
        pts = _integrate(np.r_[p, v][None], np.array([0.0, 0.01]))[0]
        if self.serve_memory is None:
            self.serve_memory = {}
        self.serve_memory.setdefault(right, []).append({"dt": e0 - t_hit, "p": p - mu, "v": (pts[1] - pts[0]) / 0.01,
                                                        "mu": mu})
        self.serve_memory[right] = self.serve_memory[right][-6:]

    def anticipate(self, k_now, me, fixed):
        """The new serve's first plan before any frame of it: the remembered serve to this court whose launch point
        is nearest the toss's (the server's toss and stance say which serve is coming), moved to this launch point;
        the camera's fits replace it from the second frame on."""
        if not self.ANTICIPATE or self.cur_serve is None or not self.serve_memory:
            return None
        right, t_hit, mu = self.cur_serve
        mem = self.serve_memory.get(right) or []
        if not mem:
            return None
        x = min(mem, key=lambda m: float(np.linalg.norm(m["mu"] - mu)))
        if float(np.linalg.norm(x["mu"] - mu)) > 0.15:
            return None
        pl = self.plan((t_hit + x["dt"], mu + x["p"], x["v"], 0.0), k_now, me, fixed)
        if pl is not None:
            pl["anticipated"] = True
            self.stats["anticipated"] = self.stats.get("anticipated", 0) + 1
        return pl

    def serve_prior(self, right):
        """The launch prior of the other's serve to our `right` (bool) service court: its spot mirrored into our
        frame plus SERVE_HEAD, at the heard time, with the drag in the extrapolation back to it."""
        sx, sy = self.court.SPOT[bool(right)]
        hx, hy, hz = self.SERVE_HEAD
        ex, ey, ez = self.SERVE_SIGMA
        return {"x": (-float(sx) + hx, ex), "y": (-float(sy) + hy, ey), "z": (hz, ez), "drag": True}

    def __init__(self, f_px, court, table=None):
        self.f = float(f_px)
        self.court = court
        self.key, self.fit, self.k_from = None, None, 0
        self.npx = []
        self.choice = None
        self.table = StrokeTable(table or os.environ.get("ENGREF_TABLE") or
                                 os.path.join(os.path.dirname(WK.DEFAULT), "g1_strokes.json"))
        self.side_log = []                       # [key, step, contact x from the pelvis, forehand lateness, side]
        if self.V2:                              # the eye process's copy (forked after EngReference set V2)
            self.walk_corr()
        self.stats = {"perceive_s": [], "fit_s": []}

    def frame(self, k_frame, png_b64, cams, key, k_from, k_now, me=None, fixed=None, serve=None):
        """One frame (its step, the PNG, its two camera poses) of the shot `key` (its frames from step k_from on);
        k_now: the world's step now; serve: "right" / "left" when the shot is the other's serve to that service
        court of ours (EngReference.serve_court). A plan or None."""
        t0 = time.perf_counter()
        early = None
        if key != self.key:
            self.remember()                          # D-g1fix-e B: the last serve's flight, for the next one
            if serve is not None and self.SERVE:
                self.key, self.k_from = key, int(k_from) + self.SERVE_SKIP
                pr, src = self.launch_prior(key[0] if isinstance(key, (list, tuple)) else None, (int(k_from) - 2) * DT,
                                            serve == "right")
                self.prior_src = src
                self.stats.setdefault("serve_prior", []).append([list(key) if isinstance(key, tuple) else key, src,
                                                                 [round(pr[a][0], 3) for a in "xyz"],
                                                                 None if self.toss is None else len(self.toss.frames)])
                self.fit = FlightFit(t_hit=(int(k_from) - 2) * DT, prior=pr, min_span=0.01 if src == "toss" else 0.03,
                                     min_frames=self.TOSS_MIN_FRAMES if src == "toss" else self.SERVE_MIN_FRAMES)
                self.cur_serve = (serve == "right", (int(k_from) - 2) * DT, np.array([pr[a][0] for a in "xyz"]))
                early = self.anticipate(k_now, me, fixed)
            else:
                self.cur_serve = None
                self.key, self.fit, self.k_from = key, FlightFit(t_hit=(int(k_from) - 2) * DT), int(k_from) + self.SKIP
            self.npx = []
        if key is None or k_frame < self.k_from or not png_b64:
            return early
        T = [png_b64] if isinstance(png_b64, list) else BP.tiles({"image_png_b64": png_b64})   # (one frame's tiles,
        if T is None:                                                                      # or a PNG: its newest
            return None                                                                    # frame, the last column)
        rays = []
        for i, img in enumerate(T[-1][:len(cams)]):
            det = detect_size(img)
            if det is not None and self.npx and det[2] < 0.6 * float(np.median(self.npx[-10:])):
                det = None                       # a cork partly hidden (the launch, a racket): its centre is off
            if det is not None:
                self.npx.append(det[2])
                o, d = BP.ray(cams[i], det[:2], self.f)
                rays.append((o, d, FlightFit.RANGE_K / math.sqrt(det[2]) if FlightFit.USE_RANGE and det[2] >= 12
                             else None))
                if DEBUG:
                    self.stats.setdefault("sizes", []).append([int(k_frame), i, det[2], o.round(4).tolist(),
                                                               d.round(5).tolist()])
        self.stats["perceive_s"].append(time.perf_counter() - t0)
        if DEBUG:
            self.stats.setdefault("trace", []).append([int(k_frame), len(rays)])
        if not rays:
            return None
        t1 = time.perf_counter()
        est = self.fit.add(k_frame * DT, rays)
        self.stats["fit_s"].append(time.perf_counter() - t1)
        if DEBUG:
            self.stats["trace"][-1].append(None if est is None else round(est[3], 4))
            if est is not None:
                pr = predict(est[1], est[2], t_max=4.0)
                self.stats["trace"][-1] += [np.round(pr[-1][1][:2], 3).tolist(), round(est[0] + pr[-1][0], 3)]
        if est is None or est[3] > self.MAX_RMS:
            return None
        return self.plan(est, k_now, me, fixed)

    def plan(self, est, k_now, me=None, fixed=None):
        """The contact for the stroke option that returns the shuttle into the other court (the stroke table: time
        scale x contact row -> the head's height, offset, face and velocity), the one closest to the robot's
        reach; the option is kept for the shot once chosen (only re-chosen while its return would land out)."""
        t0, p, v, rms = est
        c = self.court
        pts = predict(p, v, t_max=4.0)
        t_now = k_now * DT
        land = pts[-1][1]
        inside = abs(land[0]) <= c.X + 0.05 and -c.Y - 0.05 <= land[1] <= 0.0
        base = {"key": self.key, "land": land.round(3).tolist(), "in": bool(inside), "rms": round(rms, 4),
                "k_fit": int(k_now), "est": [float(t0), np.round(p, 5).tolist(), np.round(v, 5).tolist()]}
        T, Z, V = (np.array([x[0] for x in pts]) + t0 + self.T_BIAS, np.array([x[1] for x in pts]),
                   np.array([x[2] for x in pts]))
        ok = (T >= t_now + self.MIN_LEAD_S) & (Z[:, 1] <= -0.3) & (V[:, 2] < 0)
        opts = [o for o in self.table.options if o["scale"] >= self.MIN_SCALE]
        idx = []
        for o in opts:                          # the first point of the descent through the option's head height
            j = np.nonzero(ok & (Z[:, 2] <= o["rel"][2]))[0]
            idx.append(int(j[0]) if len(j) else -1)
        cand = [(i, o, j) for i, (o, j) in enumerate(zip(opts, idx)) if j >= 0]
        if not cand:
            return {**base, "k_c": None}
        bh = np.array([o.get("base", "fh") != "fh" for _, o, _ in cand])
        side, settling, side_dec = None, False, None
        if me is not None and self.BASE_RULE == "geom" and bh.any():
            # round 4: the side by geometry, decided once SIDE_WAIT after the shot's first plan (its first fits are
            # off by up to 0.4 m sideways; before that both sides compete by the score), then kept; `fixed` is the
            # running stroke's base (no switch once its first row is sent; the pelvis follows it). Forehand when the
            # contact is right of BH_X (robot frame, from the pelvis) or the forehand is in time; backhand left of
            # it with the forehand late and the backhand clearly less late
            done = self.side[1] if (self.side is not None and self.side[0] == self.key) else None
            if self.first_k is None or self.first_k[0] != self.key:
                self.first_k = (self.key, int(k_now))
            side = None
            if fixed is not None and fixed[0] == self.key:
                side = "fh" if fixed[1] == "fh" else "bh"
            elif done is not None:
                side = done
            else:
                fhm = [m for m, (_, o, _) in enumerate(cand) if not bh[m]]
                ref = next((m for m in fhm if cand[m][1]["scale"] == 1.0 and cand[m][1]["row"] == cand[m][1]["crow"]),
                           fhm[0] if fhm else 0)
                dx = float(Z[cand[ref][2]][0] - me[0])
                n_pl = (self.prev_dx[1] + 1) if (self.prev_dx is not None and self.prev_dx[0] == self.key) else 1
                self.prev_dx = (self.key, n_pl)
                if n_pl < self.SIDE_N:              # the first fits are off by up to 1 m sideways on serves:
                    settling, side = True, "fh"     # the forehand meanwhile (the robot moves; no stroke starts)
            if side is None:
                lat = [max(0.0, 0.45 + max(abs(Z[j][0] - o["rel"][0] - me[0]) / self.SPEED[0],
                                           abs(Z[j][1] - o["rel"][1] - me[1]) / self.SPEED[1]) - (T[j] - t_now))
                       for _, o, j in cand]
                late = min([x for x, b in zip(lat, bh) if not b] or [9.0])
                late_b = min([x for x, b in zip(lat, bh) if b] or [9.0])
                t_c = float(T[cand[ref][2]] - t_now)          # the time to the contact (the first fits of the
                lo = self.BH_LO if t_c < self.BAND_T else -9.0  # short flights, serves, are the unreliable ones)
                side = "bh" if (lo < dx < self.BH_X and late > self.LATE_TOL and
                                late_b + self.LATE_MARGIN < late) else "fh"
                self.side = (self.key, side)
                self.side_log.append([self.key, int(k_now), round(dx, 3), round(late, 3), side, round(late_b, 3),
                                      round(t_c, 3)])
                side_dec = self.side_log[-1][1:]
        if side is not None:                     # only the side's options from here on (round 5: the return
            want = (lambda o: o.get("base", "fh") == fixed[1]) if (fixed is not None and fixed[0] == self.key) \
                else (lambda o: (o.get("base", "fh") != "fh") == (side == "bh"))   # model for the backhands too
            kept = [x for x in cand if want(x[1])]  # cost 60 % more time per plan, and at x1 the eye fell behind)
            if kept:
                cand = kept
        q = np.array([Z[j] for _, _, j in cand])
        vin = np.array([V[j] for _, _, j in cand])
        n = np.array([o["normal"] for _, o, _ in cand])
        vh = np.array([o["vel"] for _, o, _ in cand])
        vout = np.array([CT.impact(vh[m], vin[m], n[m], CT.M_NOMINAL, r=0.03)[0] for m in range(len(cand))])
        lands, z_net = fly(q, vout)
        lands[:, :2] += np.array([self.land_corr(o) for _, o, _ in cand])
                                                  # the hits' measured returns: the model's landings, corrected
        bh = np.array([o.get("base", "fh") != "fh" for _, o, _ in cand])
        good = (np.abs(lands[:, 0]) <= c.X - self.X_MARGIN) & (lands[:, 1] >= 0.6) & (lands[:, 1] <= c.Y - 0.35) & \
               (z_net >= c.NET_TOP + self.NET_MARGIN + self.BH_NET * bh)
        prev = self.choice if self.choice is not None and self.choice[0] == self.key else None
        pick = None
        if prev is not None:
            pick = next((m for m, (i, _, _) in enumerate(cand) if i == prev[1] and good[m]), None)
        allow = np.ones(len(cand), bool)
        if me is not None and self.BASE_RULE == "fhfirst" and bh.any():
            # the stroke side: kept once chosen while it still has a good option; else the forehand whenever one of
            # its good options is reachable in time; the backhand only beyond that (round 3: switching sides in
            # the first fits let plain serves through)
            mv_all = np.array([max(0.0, 0.45 + max(abs(Z[j][0] - o["rel"][0] - me[0]) / self.SPEED[0],
                                                   abs(Z[j][1] - o["rel"][1] - me[1]) / self.SPEED[1]) - (T[j] - t_now))
                               for _, o, j in cand])
            pb = self.base_choice[1] if (self.base_choice is not None and self.base_choice[0] == self.key) else None
            same = np.array([o.get("base", "fh") == pb for _, o, _ in cand]) if pb else None
            if pb is not None and (good & same).any():
                allow = same
            elif (good & ~bh & (mv_all <= 0.0)).any():
                allow = ~bh
        if pick is None:
            gi = np.nonzero(good & allow)[0]
            if len(gi):                          # deep and towards the middle of the far half's width
                hs = np.hypot(vh[gi, 0], vh[gi, 1])          # slower heads forgive timing errors
                slow = np.array([cand[m][1]["scale"] >= 1.4 for m in gi], float)   # the slow strokes' returns
                sc = -np.abs(lands[gi, 1] - 0.6 * c.Y) - self.W_X * np.abs(lands[gi, 0]) - 0.3 * hs + \
                    self.SLOW_BONUS * slow
                if self.SHOT_AIM == "corners":                       # the far corners (the degeneracy probe)
                    sc = -np.min(np.stack([np.hypot(lands[gi, 0] - sx * (c.X - 0.25), lands[gi, 1] - (c.Y - 0.35))
                                           for sx in (-1.0, 1.0)]), 0)
                                                                                   # the model best (drills)
                if me is not None:                   # several strokes (round 2): the one reachable in time,
                    mv = np.array([max(0.0, 0.45 + max(abs(Z[cand[m][2]][0] - cand[m][1]["rel"][0] - me[0]) / self.SPEED[0],
                                                       abs(Z[cand[m][2]][1] - cand[m][1]["rel"][1] - me[1]) / self.SPEED[1])
                                       - (T[cand[m][2]] - t_now)) for m in gi])
                    dist = np.array([np.hypot(Z[cand[m][2]][0] - cand[m][1]["rel"][0] - me[0],
                                              Z[cand[m][2]][1] - cand[m][1]["rel"][1] - me[1]) for m in gi])
                    fh = np.array([cand[m][1].get("base", "fh") == "fh" for m in gi], float)
                    sc = sc - 3.0 * mv - 0.3 * dist + self.FH_BONUS * fh   # late, far, the backhand
                pick = int(gi[int(np.argmax(sc))])
            elif prev is not None:
                pick = next((m for m, (i, _, _) in enumerate(cand) if i == prev[1]), None)
            if pick is not None and not allow[pick]:
                pick = None
            if pick is None:                     # nothing lands in: the nominal stroke (of the side allowed)
                pick = next((m for m, (_, o, _) in enumerate(cand) if allow[m] and o["scale"] == 1.0 and
                             o["row"] == o["crow"]), next((m for m in range(len(cand)) if allow[m]), 0))
        i, o, j = cand[pick]
        self.choice = (self.key, i)
        if good[pick]:
            self.base_choice = (self.key, o.get("base", "fh"))
        k_c = int(round(T[j] / DT))
        return {**base, "k_c": k_c, "contact": Z[j].round(4).tolist(), "rel": o["rel"], "scale": o["scale"],
                "base": o.get("base", "fh"), "normal": o["normal"], "vel": o["vel"], "vin": vin[pick].round(4).tolist(),
                "lcorr": list(self.land_corr(o)),
                "row": o["row"], "n_rows": o["n_rows"], "ret_land": lands[pick].round(3).tolist(),
                "ret_good": bool(good[pick]), "settling": bool(settling), "side_dec": side_dec,
                "me": None if me is None else [round(float(me[0]), 3), round(float(me[1]), 3)]}


def toss_speed(drop):
    """The shuttle's speed after falling `drop` m from rest (drag)."""
    z, v, dt = 0.0, 0.0, 0.002
    while z < drop:
        v += (GRAV - K_DRAG * v * v) * dt
        z += v * dt
    return v


def fly(q, v, dt=0.004, t_max=3.0):
    """Batched flights from q (B, 3) at v (B, 3) to the floor: the landing points and each one's height at the net
    (y = 0)."""
    p, v = q.astype(float).copy(), v.astype(float).copy()
    g = np.array([0.0, 0.0, -GRAV])
    land = np.full_like(p, np.nan)
    z_net = np.full(len(p), -1.0)
    live = np.ones(len(p), bool)
    t = 0.0
    while live.any() and t < t_max:
        s = np.sqrt((v * v).sum(1, keepdims=True))
        v = v + (g - K_DRAG * s * v) * dt
        p1 = p + v * dt
        cross = live & (p[:, 1] < 0) & (p1[:, 1] >= 0)
        z_net[cross] = p1[cross, 2]
        down = live & (p1[:, 2] <= 0)
        land[down] = p1[down]
        live &= ~down
        p = p1
        t += dt
    land[live] = p[live]
    return land, z_net


MIN_STROKE_SCALE = float(os.environ.get("ENGREF_MIN_STROKE_SCALE", "0"))


class StrokeTable:
    """rl/g1_strokes.json (diag/strokecal.py): per time scale and contact row the head's offset from the pelvis, its
    height, the face normal and the head velocity (the robot facing +y, standing on the walking policy)."""

    def __init__(self, path):
        import json
        d = json.load(open(path))
        self.options = []
        self.track = {}                          # (base, scale) -> (rows, rel (n, 3), Jacobian or None): the head
        groups = d.get("bases") or {"fh": d["scales"]}   # along the stroke's last rows (the reach check)
        for base, scales in groups.items():
            if base not in BASES:
                continue
            for sc, S in scales.items():
                if float(sc) < MIN_STROKE_SCALE:      # diagnostics: drop the short strokes (D-g1fix-e C)
                    continue
                rr = sorted(int(r) for r in S["rows"])
                self.track[(base, float(sc))] = (np.array(rr, float), np.array([S["rows"][str(r)]["rel"] for r in rr]),
                                                 np.asarray(S["jac"], float) if S.get("jac") else None,
                                                 np.asarray(S["jac_n"], float) if S.get("jac_n") else None,
                                                 np.asarray(S["jac_v"], float) if S.get("jac_v") else None)
                for r, R in S["rows"].items():
                    if abs(int(r) - S["contact_row"]) > 4:
                        continue
                    self.options.append({"base": base, "scale": float(sc), "row": int(r), "crow": int(S["contact_row"]),
                                         "n_rows": int(S["n_rows"]), "rel": R["rel"], "normal": R["normal"],
                                         "vel": R["vel"]})


    def head_rel(self, base, scale, u):
        """The table's head (robot frame, from the pelvis) at canned index u of the stroke at `scale`, or None
        outside the rows measured."""
        t = self.track.get((base, scale))
        if t is None:
            return None
        N = len(BASES[base][0])
        r = u * (int(round(N * scale)) - 1) / (N - 1)
        rows, rel = t[0], t[1]
        if r < rows[0] or r > rows[-1]:
            return None
        return np.array([np.interp(r, rows, rel[:, i]) for i in range(3)])


CAN = np.asarray(BP.CANNED["q"], float)          # the canned forehand: 137 rows of the 14 arm joints
CAN_N = len(CAN)


BH_SET = tuple(os.environ.get("ENGREF_BH_SET", "bh6,bh7").split(","))   # round 4: the CPU-optimised backhands
                                                 # (bh1, bh5: the act-planned ones of rounds 2-3)


def _bases():
    """The canned strokes by name: fh (the forehand, builtin_players.CANNED) and the backhand-side ones of
    rl/g1_strokes_base.json (round 2): {name: (rows, contact row)}."""
    import json
    out = {"fh": (CAN, BP.CANNED_CONTACT_ROW)}
    p = os.path.join(os.path.dirname(WK.DEFAULT), "g1_strokes_base.json")
    if os.path.exists(p) and os.environ.get("ENGREF_BACKHAND", "1") != "0":   # on by default since round 4
        for k, v in json.load(open(p))["strokes"].items():
            if k in BH_SET:                         # the backhands in use
                out[k] = (np.asarray(v["q"], float), int(v["contact_row"]))
    return out


BASES = _bases()
KEEP_ROWS = 25                                   # a re-timed stroke's last rows before the contact keep their speed


def base_index(scale, row, base="fh"):
    """The canned stroke's (fractional) row that row `row` of its version resampled to `scale` is."""
    N = len(BASES[base][0])
    n = int(round(N * scale))
    return row * (N - 1) / (n - 1)


def rows_at(idx, base="fh"):
    """Arm rows at fractional indices of a canned stroke."""
    Q = BASES[base][0]
    idx = np.clip(np.asarray(idx, float), 0, len(Q) - 1)
    return np.stack([np.interp(idx, np.arange(len(Q)), Q[:, j]) for j in range(14)], -1).round(4).tolist()


# ---------------------------------------------------------------------------------------------- short receive swings
UB = [12, 13, 14, 22, 23, 24, 25, 26, 27, 28]    # the waist (yaw, roll, pitch) and the right arm, of the 29 joints
RECV_PATH = os.environ.get("ENGREF_RECV_LIB") or os.path.join(os.path.dirname(WK.DEFAULT), "g1_recv.npz")


class RecvLib:
    """rl/g1_recv.npz (G1RECV 11-02, Chi's D-g1reach-a): short receive swings of the waist and right arm from the still
    stance, 0.14-0.44 s from the ready posture to the contact. Built offline from G1REACH's demonstrated returns of
    legal serves (screening/g1reach_1102: the swing searched on the robot's own model, joint-space iterative learning
    and a task-space correction of the contact pose, then checked with the shuttle live); per swing: the rows (targets
    and velocities, from a few hold rows before the swing to 0.5 s after the contact), the row in force at the
    contact, the shuttle's point and velocity at the contact (from the pelvis, robot frame: facing +y; z absolute),
    the racket's face normal and head velocity there, and d(head)/dq, d(normal)/dq at the contact pose. The gains are
    the stance's (legs stiff, the waist and arm high). Online (choose): the flight fitted from the cameras against
    every swing's contact point from where the pelvis stands; the nearest within DMAX whose return lands in, timed so
    its contact row meets the shuttle; the head moved onto the flight by the arm (damped least squares on the
    Jacobians, ramped in over the swing)."""

    DMAX = float(os.environ.get("ENGREF_RECV_DMAX", "0.10"))   # m: the largest head correction
    SHIFT = int(os.environ.get("ENGREF_RECV_SHIFT", "0"))      # steps: the contact row against the flight's time
    W_N = 0.3                                    # the face normal's rows in the correction (m per unit)
    WY_MAX = float(os.environ.get("ENGREF_RECV_WYMAX", "11"))   # rad/s: the fastest waist yaw of a swing used
    W_NET = float(os.environ.get("ENGREF_RECV_WNET", "6"))
    T_BIAS = float(os.environ.get("ENGREF_RECV_TBIAS", "0"))   # s: added to the fitted flight's times (camera drills:
                                                 # 0.01 s, as Eye.T_BIAS, returned 19 of 64 against 41 with 0)
    DQ_MAX = 0.35                                # rad per joint

    def __init__(self, path=RECV_PATH):
        z = np.load(path)
        self.kp, self.kd = z["kp"].astype(float), z["kd"].astype(float)
        self.off, self.Q, self.QD = z["off"], z["Q"].astype(float), z["QD"].astype(float)
        self.c_idx, self.s_idx = z["c_idx"].astype(int), z["s_idx"].astype(int)
        self.p_rel, self.vin = z["p_rel"].astype(float), z["vin"].astype(float)
        self.normal, self.hvel = z["normal"].astype(float), z["hvel"].astype(float)
        self.J, self.Jn, self.m_eff = z["J"].astype(float), z["Jn"].astype(float), z["m_eff"].astype(float)
        self.D = z["D"].astype(float)
        self.n = len(self.c_idx)
        # the waist's yaw speed up to the contact: swings faster than WY_MAX spin the robot about its feet after the
        # contact (x1 duels, 1105 receives: 0-11 rad/s 2 % fell, 11-30 rad/s 27 %), so they are not used
        self.wy = np.array([np.abs(self.QD[self.off[i]:self.off[i] + self.c_idx[i] + 1, 0]).max() for i in range(self.n)])
        self.use = self.wy <= self.WY_MAX
        # each swing's demonstrated return (its own serve, the shuttle live) against the impact model's for the same
        # contact: that offset corrects the model's landing for this swing (off-centre contact, the follow-through)
        self.lcorr = np.zeros((self.n, 2))
        if "ret_land" in z.files and os.environ.get("ENGREF_RECV_LCORR", "0") == "1":
            vo = np.array([CT.impact(self.hvel[i], self.vin[i], self.normal[i], max(float(self.m_eff[i]), 0.03),
                                     r=0.03)[0] for i in range(self.n)])
            lands, _ = fly(z["p_abs"].astype(float), vo)          # (the contact where it was demonstrated)
            self.lcorr = np.clip(z["ret_land"].astype(float) - lands[:, :2], -0.6, 0.6)

    def rows(self, i):
        return self.Q[self.off[i]:self.off[i + 1]], self.QD[self.off[i]:self.off[i + 1]]

    X_MARGIN = float(os.environ.get("ENGREF_RECV_XMARGIN", "0.2"))      # m: the return this far inside the
    NET_MARGIN = float(os.environ.get("ENGREF_RECV_NETMARGIN", "0.12"))  # sidelines and over the net top
    diag = None

    def choose(self, est, k_now, me, yaw, court, x_margin=None, net_margin=None):
        """The swing for the flight est (t0, p, v): {i, k_row0 (the step its first row takes effect), d, dq, land} or
        None. Only swings whose moving rows can still start (their hold rows may be cut) and whose return, by the
        impact law with the swing's face and head velocity and the flight's velocity there, clears the net and lands
        in the other court."""
        x_margin = self.X_MARGIN if x_margin is None else x_margin
        net_margin = self.NET_MARGIN if net_margin is None else net_margin
        self.diag = {}
        t0, p, v = float(est[0]), np.asarray(est[1], float), np.asarray(est[2], float)
        pts = predict(p, v, t_max=3.0)
        T = np.array([x[0] for x in pts]) + t0 + self.T_BIAS
        Z = np.array([x[1] for x in pts])
        V = np.array([x[2] for x in pts])
        ok = (Z[:, 1] <= -0.25) & (T >= (k_now + 2) * DT) & (Z[:, 2] > 0.2)
        if not ok.any():
            return None
        T, Z, V = T[ok], Z[ok], V[ok]
        a = float(yaw) - math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        P = np.empty((self.n, 3))
        P[:, 0] = me[0] + ca * self.p_rel[:, 0] - sa * self.p_rel[:, 1]
        P[:, 1] = me[1] + sa * self.p_rel[:, 0] + ca * self.p_rel[:, 1]
        P[:, 2] = self.p_rel[:, 2]
        Dm = np.linalg.norm(Z[None, :, :] - P[:, None, :], axis=2)
        j = Dm.argmin(1)
        d = Dm[np.arange(self.n), j]
        k_row0 = np.round(T[j] / DT).astype(int) - (self.c_idx + 1) + self.SHIFT
        pad = k_row0 - (k_now + 1)
        live = pad >= -self.s_idx
        self.diag = {"d_min": round(float(d[live].min()), 4) if live.any() else None, "n_live": int(live.sum())}
        cand = np.nonzero((d <= self.DMAX) & live & self.use)[0]
        self.diag["n_near"] = int(len(cand))
        if not len(cand):
            return None
        cand = cand[np.argsort(d[cand])][:24]
        R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        q = Z[j[cand]]
        vin = V[j[cand]]
        vout = []
        for m, i in enumerate(cand):
            vout.append(CT.impact(R @ self.hvel[i], vin[m], R @ self.normal[i], max(float(self.m_eff[i]), 0.03),
                                  r=0.03)[0])
        lands, z_net = fly(q, np.array(vout))
        lands[:, :2] += self.lcorr[cand]
        c = court
        good = (np.abs(lands[:, 0]) <= c.X - x_margin) & (lands[:, 1] >= 0.4) & (lands[:, 1] <= c.Y - 0.15) & \
            (z_net >= c.NET_TOP + net_margin)
        self.diag["n_good"] = int(good.sum())
        if not good.any():
            return None
        sc = -d[cand] / 0.03 - 0.3 * np.linalg.norm(vin - self.vin[cand], axis=1) - 0.5 * np.abs(lands[:, 0]) / c.X + \
            self.W_NET * np.minimum(z_net - c.NET_TOP - net_margin, 0.3)   # returns clearing the net well (the
                                                 # model's net height runs up to 0.2 m high: drills, G1RECV)
        sc[~good] = -1e9
        m = int(np.argmax(sc))
        i = int(cand[m])
        dp = R.T @ (q[m] - P[i])                 # the head's move onto the flight, robot frame
        A = np.vstack([self.J[i], self.W_N * self.Jn[i]])
        b = np.r_[dp, np.zeros(3)]
        dq = A.T @ np.linalg.solve(A @ A.T + 0.03 ** 2 * np.eye(6), b)
        dq = np.clip(dq, -self.DQ_MAX, self.DQ_MAX)
        return {"i": i, "k_row0": int(k_row0[i]), "pad": int(pad[i]), "d": round(float(d[i]), 4),
                "dp": dp.round(4).tolist(), "dq": dq.round(4).tolist(), "land": lands[m, :2].round(3).tolist(),
                "t_c": round(float(T[j[i]]), 3), "D": float(self.D[i])}

    def plan_rows(self, ch, k_now, hold29):
        """The receive plan sent at k_now: the swing's rows (row 0 takes effect at k_now + 1), hold rows of its first
        row before it or its first hold rows cut, the correction dq ramped in (zero speed at both ends) by the contact
        row and kept after; the legs and the left arm held at hold29; the stance's gains."""
        i = ch["i"]
        Q, QD = self.rows(i)
        pad = int(ch["k_row0"]) - (int(k_now) + 1)
        if pad >= 0:
            Q = np.vstack([np.repeat(Q[:1], pad, 0), Q])
            QD = np.vstack([np.zeros((pad, QD.shape[1])), QD])
        else:
            Q, QD = Q[-pad:], QD[-pad:]
        c, s0 = int(self.c_idx[i]) + pad, max(0, int(self.s_idx[i]) + pad)
        n = min(len(Q), 300)
        Q, QD = Q[:n].copy(), QD[:n].copy()
        dq = np.asarray(ch["dq"], float)
        if np.any(dq) and c > s0:
            u = np.clip((np.arange(n) - s0) / float(c - s0), 0.0, 1.0)
            w = u ** 3 * (10 - 15 * u + 6 * u * u)
            wd = 30 * u * u * (1 - u) ** 2 / ((c - s0) * DT)
            Q += w[:, None] * dq[None, :]
            QD += wd[:, None] * dq[None, :]
        rows = np.tile(np.asarray(hold29, float), (n, 1))
        rows[:, UB] = Q
        qd = np.zeros_like(rows)
        qd[:, UB] = QD
        return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": rows.round(5).tolist(),
                "qd": qd.round(4).tolist(), "kp": self.kp.round(3).tolist(), "kd": self.kd.round(4).tolist()}

    def stand(self, joints):
        q = [round(float(x), 5) for x in joints]
        return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": [q], "kp": self.kp.round(3).tolist(),
                "kd": self.kd.round(4).tolist()}


def stroke_plan(scale, k_now, k_contact, row, u0=0.0, max_warp=1.4, base="fh"):
    """The forehand's rows for a plan sent at k_now (row 0 takes effect at k_now + 1) whose canned index reaches the
    option's contact index (base_index(scale, row)) at k_contact: from index u0 (0: the ready pose, holding it first
    when early; otherwise the index the arm is at, re-timed by warping the rest of the approach, at most max_warp
    faster or slower than the option's speed), then the follow-through at the option's speed. (indices, None) or
    (None, why)."""
    bc = base_index(scale, row, base)
    CAN_N = len(BASES[base][0])
    rate = (CAN_N - 1) / (int(round(CAN_N * scale)) - 1)          # canned rows per 10 ms at this scale
    N = k_contact - (k_now + 1)                                    # rows until the contact row (exclusive)
    if N < 1 or bc - u0 <= 0:
        return None, "too late"
    nominal = (bc - u0) / rate
    if u0 <= 0.0 and N >= nominal:                                 # from the ready pose: hold, then the stroke
        hold = int(round(N - nominal))
        app = list(np.linspace(0.0, bc, int(round(nominal)) + 1)[:-1])
        idx = [0.0] * hold + app
    else:                                                          # keep the last KEEP rows at the option's speed
        keep = min(KEEP_ROWS, N - 1)                               # (the head's speed at contact is the table's);
        u1 = bc - rate * keep                                      # warp only the approach before them
        if keep >= 1 and u1 > u0 and N - keep >= 1:
            warp = (u1 - u0) / rate / (N - keep)
            if not (1 / max_warp <= warp <= max_warp):
                return None, f"warp {warp:.2f}"
            idx = list(np.linspace(u0, u1, N - keep + 1)[:-1]) + list(bc - rate * np.arange(keep, 0, -1))
        else:
            warp = nominal / N
            if not (1 / max_warp <= warp <= max_warp):
                return None, f"warp {warp:.2f}"
            idx = list(np.linspace(u0, bc, N + 1)[:-1])
    tail = list(np.arange(bc, CAN_N - 1, rate)) + [CAN_N - 1.0]
    idx = idx + tail
    if len(idx) > 300:
        return None, "longer than a plan"
    return idx, None


# ---------------------------------------------------------------------------------------------- the player
class EngReference:
    every_s = 0.02
    SERVE_AIM = os.environ.get("ENGREF_SERVE", "random")   # random (G1FIX / D-exg1-a, Chi 11-02: each point a legal
                                                 # serve drawn from its set - the canned serve and the measured legal
                                                 # ones of the court, normal and hardest - seeded by the match seed,
                                                 # so a seat cannot memorise one serve) | canned (the joint reference's
                                                 # two serves) | middle |
                                                 # corner (the hardest legal serve: the degeneracy probe)
    HOME = (-0.55, float(os.environ.get("ENGREF_HOME_Y", "-1.70")))   # the pelvis between shots, the racket head
                                                 # level with it: x over the court's middle. y: 1.70 m from the net
                                                 # (G1GATE 11-03; before -1.45, the court's middle): the shots that need
                                                 # a step back lost 30-40 % of the gate drill's returnable feeds (its
                                                 # high / lob feeds land deep), those forward 2-4 %; 1.70 m: high +2,
                                                 # lob +4 points (gate drills on 32 seeds, AMD EPYC 7V13), duels level
    V_FWD, V_BACK, V_SIDE, W_MAX = 1.0, 0.8, 0.7, 0.8
    V2_LIMITS = (1.8, 1.1, 1.0, 3.0)             # the faster walker's forward, back, sideways (m/s), deceleration
    V_MAX = float(os.environ.get("ENGREF_VMAX", "9"))   # m/s: the command's norm (the faster walker: 1.4)
    K_POS, A_MAX = float(os.environ.get("ENGREF_KPOS", "3")), 2.0   # the position controller: gain (1/s),
                                                 # deceleration (m/s^2)
    DEAD = 0.03                                  # m: closer than this, stand still
    YAW_K = float(os.environ.get("ENGREF_YAW_K", "4.0"))   # 1/s: the turn command's gain towards facing the net
                                                 # (G1GATE 11-03; before 2.0: the body was 0.15-0.3 rad off at a
                                                 # tenth of the hits and those returns went wide; 4.0: outs 43 -> 17
                                                 # of 1280 high feeds, high +3.6, lob +2.8 points, gate drills)
    TARGET_SWING = os.environ.get("ENGREF_TARGET_SWING", "0") == "1"   # the pelvis target follows a running stroke
                                                 # of the other side (tried round 3 with fhfirst)
    SIDE_WAIT = float(os.environ.get("ENGREF_SIDE_WAIT", "0"))   # s after a shot's first plan before its stroke
                                                 # (and side) is fixed, when there are backhands
    STABLE = int(os.environ.get("ENGREF_STABLE", "0"))   # a stroke starts only after this many plans in a row on
                                                 # its side (0: at once)
    V_LAG_FWD = float(os.environ["ENGREF_VLAG_FWD"]) if os.environ.get("ENGREF_VLAG_FWD") else None   # s: depth
    V_LAG_D = float(os.environ.get("ENGREF_VLAG_D", "0"))   # m: the lag fades out from 0.5 to 1.5 times this
                                                 # distance from the target (0: everywhere)
    V_LAG = float(os.environ.get("ENGREF_VLAG", "0.15"))   # s: the error taken from where the pelvis's velocity carries
                                                 # it this long ahead (the walker's lag: brakes earlier, damps drift)
    ARRIVE_S = float(os.environ.get("ENGREF_ARRIVE", "0.15"))   # s: aim to be at the target this long before contact
    Y_OFF = float(os.environ.get("ENGREF_YOFF", "0"))   # m: the pelvis target's depth offset (tuning)
    REACH = float(os.environ.get("ENGREF_REACH", "0.5"))     # the late reach correction's gain (0: off)
    REACH_N = int(os.environ.get("ENGREF_REACH_N", "16"))  # steps before the stroke's contact it is sent
    REACH_TV = float(os.environ.get("ENGREF_REACH_TV", "0.1"))   # s of the pelvis's velocity carried to contact
    REACH_MAX = 0.35                             # rad per joint
    REACH_DEV = float(os.environ.get("ENGREF_REACH_DEV", "0"))   # the share of the head's deviation corrected
    REACH_FACE = float(os.environ.get("ENGREF_REACH_FACE", "0.3"))   # weight of the face normal's rows (m per unit)
    REACH_VEL = float(os.environ.get("ENGREF_REACH_VEL", "0.1"))     # weight of the head velocity's rows (m per m/s)
    REACH_CHECK = os.environ.get("ENGREF_REACH_CHECK", "1") == "1"  # scale dq down until the return lands well
    REACH_W = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])   # the wrist's joints cost a little more
    REACH_DEV0 = np.zeros(3)                     # the deviation the drills average at REACH_N (the shift's share)
    LEAN = float(os.environ.get("ENGREF_LEAN", "0.3"))   # rad: the torso's lean back while tracking (waist pitch)
    LEAN_OFF_S = float(os.environ.get("ENGREF_LEAN_OFF", "0.9"))   # s: upright this long before the contact
    LEAN_RATE = 1.5                              # rad/s
    LEAN_PLAN = os.environ.get("ENGREF_LEAN_PLAN", "wait")   # lean before a shot's plan: 0 always, wait: once
                                                 # the shot has flown LEAN_WAIT without a plan, 1: never
    LEAN_WAIT = float(os.environ.get("ENGREF_LEAN_WAIT", "0.15"))   # s
    SEND = 3                                     # the stroke's rows go out once the contact is ROW + SEND steps ahead
    RETIME_DK = int(os.environ.get("ENGREF_RETIME_DK", "1"))   # re-time a running stroke for a change of >= this
    MIN_RETIME_STEPS = int(os.environ.get("ENGREF_MIN_RETIME", "30"))                       # a running stroke is re-timed until this close to its contact
    STROKE_SHIFT = float(os.environ.get("ENGREF_SHIFT", "-3"))     # steps: the face meets the shuttle this much before the
                                                 # table's contact row (drills, the shuttle's true flight, 10-31), at
                                                 # the time scale 1.7 (in proportion to the scale)
    STROKE_SHIFT0 = float(os.environ.get("ENGREF_SHIFT0", "0"))      # and this many more at every scale (-2.5: worse)
    HOLD_SERVE = os.environ.get("ENGREF_HOLD_SERVE", "1") == "1"   # G1FIX: no walk home before a serve's first plan
    # G1RECV (Chi 11-02, D-g1reach-a/b): the other's serve is received with a short swing from a still, stiff stance
    # (RecvLib) chosen per service court (the stance command, Law 9.1.3); the walker and the canned strokes when no
    # swing of the library fits the flight
    RECV = os.environ.get("ENGREF_RECV", "1") == "1"
    RECV_STANCE = os.environ.get("ENGREF_RECV_STANCE", "0.15,0.3;-0.05,0.0")   # m: the pelvis from the spot, right
                                                 # court; left court: the stances near G1REACH's per-court ones
                                                 # (right +0.15 / +0.2, left -0.15 / 0: its left foot on the side
                                                 # line) from which the library meets the most of the 13 match, 7
                                                 # flat and 30 reference serves (G1RECV stancepick: 22/22, 28/28)
    RECV_COMMIT = int(os.environ.get("ENGREF_RECV_COMMIT", "4"))   # steps: the swing is sent once its first moving
                                                 # row is this close (until then later fits may choose again)
    RECV_GIVEUP_K = int(os.environ.get("ENGREF_RECV_GIVEUP", "40"))   # steps after the serve: no swing fits by then
                                                 # -> the walker and the canned strokes
    RECV_HANDOVER = int(os.environ.get("ENGREF_RECV_HANDOVER", "8"))   # steps after the contact: the walking
                                                 # policy takes the legs and waist (-1: after the swing's rows,
                                                 # standing stiff: most of G1REACH's swings whip the waist and the
                                                 # robot then spins about its feet and falls 0.6-0.9 s after the
                                                 # contact; the policy keeps it up: camera drills 17 -> 0 falls)
    RECV_RECOVER_K = int(os.environ.get("ENGREF_RECV_RECOVER", "30"))   # then it stands (no walking target) this long
    recover_until = -1
    RECV_SLACK = float(os.environ.get("ENGREF_RECV_SLACK", "0"))   # s: walk instead when the walking receive is
                                                 # in time by this much (-1: never; camera drills: the slow high
                                                 # serves to the right court G2B_R 4 -> 14 / 24, G2B_stdL 6 -> 16)
    RECV_SOFT = os.environ.get("ENGREF_RECV_SOFT", "1") == "1"   # the receiver's legs at the stand's gains until the
                                                 # serve is delivered, the swing's stiff ones from then on (0: stiff
                                                 # from the placement: the walking strokes after a machine feed fell
                                                 # from 88.4 / 93.1 % to 84.4 / 87.2 %, the gate drill)
    RECV_SETTLE_K = int(os.environ.get("ENGREF_RECV_SETTLE", "20"))   # steps standing at the hand-over gains after
                                                 # the swing's rows (back at the ready posture), then the walker
    HOLD_RALLY = os.environ.get("ENGREF_HOLD_RALLY", "0") == "1"   # PPTRAIN-G1 (test): nor before any shot's first plan

    def __init__(self, spec, seat, seed=0, walker_path=None):
        self.spec = spec
        self.seat = seat
        cams = spec.get("cameras") or [{}]
        self.f = float(cams[0].get("focal_px", 0.5 * BP.TILE[1] / math.tan(math.radians(29.0))))
        self.court = BP.Court(spec.get("court") or {})
        self.walker = WK.Walker(walker_path or WK.DEFAULT)
        self.eye = Eye(self.f, self.court)
        sp = os.path.join(os.path.dirname(WK.DEFAULT), "g1_serves.json")
        self.serves = StrokeTable(sp) if os.path.exists(sp) and self.SERVE_AIM != "canned" else None
        mp = os.path.join(os.path.dirname(WK.DEFAULT), "g1_serves_measured.json")
        self.serves_measured = None
        if self.serves is not None and os.path.exists(mp):
            import json
            self.serves_measured = json.load(open(mp))["serves"]
        self.rng = np.random.default_rng([int(seed), 7])
        # SERVE_AIM random: the draw is seeded by the match seed when the launcher passes it (RO_SEED; the in-process
        # drills pass it as the player seed), with the seat, so each match draws its own sequence and a replay of the
        # same match the same one
        ms = os.environ.get("RO_SEED")
        self.serve_rng = np.random.default_rng([int(ms) if ms and ms.lstrip("-").isdigit() else int(seed), 4242,
                                                ord(str(seat)[:1] or "A")])
        self.placed, self.mode, self.k_walk = None, "stand", -10
        self.lean = 0.0
        if self.walker.v2:                          # the faster walker (round 2): its command limits
            self.V_FWD, self.V_BACK, self.V_SIDE, self.A_MAX = self.V2_LIMITS
            self.V_MAX = min(self.V_MAX, 1.4)
            Eye.SPEED = (0.8 * self.V_SIDE, 0.6 * self.V_FWD)
            Eye.V2 = True
            self.eye.walk_corr()
        self.plan, self.swing, self.serving, self.target = None, None, None, None
        self.key = None
        self.choices = []
        self.plan_trace = []                     # [key, k_fit, k taken (last decision), k_c, contact, base, me, side]
        self.k_last = None
        self.base_run = (None, 0)
        self.side_fixed = None
        self.first_plan = {}
        self.stats = {"decide_s": [], "walk_steps": 0, "strokes": 0, "retimes": 0, "falls_seen": 0, "plans": 0,
                      "refused": 0, "late": 0, "serves": 0, "let_go": 0}
        self.recv_lib = RecvLib() if self.RECV and os.path.exists(RECV_PATH) else None
        self.recv, self.stand_q, self.stance_sent = None, None, False
        if self.recv_lib is not None:
            self.stats.update(recv_serves=0, recv_swings=0, recv_fallback=0, recv_log=[])

    def review(self, reply):
        return "engineer reference: walker + canned forehand", "same policy"

    # -------------------------------------------------------------- the shot under way
    @staticmethod
    def toss_key(st):
        """(point, the toss's step) while the other's toss is in the air before its serve, else None."""
        sv = st.get("serve") or {}
        if st.get("ball_state") != "tossed" or st.get("you_serve") or sv.get("tossed_at_step") is None:
            return None
        return st.get("point"), int(sv["tossed_at_step"])

    def see_toss(self, ob, st):
        """In process: a frame of the other's toss (as see() for the shot's frames)."""
        tk = self.toss_key(st)
        ks, cams = ob.get("view_steps") or [], ob.get("view_cameras") or []
        if tk is None or not ks or not cams or not ob.get("image_png_b64"):
            return None
        return self.eye.toss_frame(int(ks[-1]), ob["image_png_b64"], cams[-1], tk[0], tk[1])

    @staticmethod
    def serve_court(st):
        """"right" / "left": the shot coming to us is the other's serve (heard at once, as the shot's own time) to
        that service court of ours; else None."""
        if st.get("ball_state") != "coming to you" or st.get("t_since_played") is None:
            return None
        tsp = float(st["t_since_played"])
        for h in st.get("heard") or []:
            if h.get("what") == "serve" and h.get("who") == "opponent" and abs(float(h.get("t_ago_s", -9)) - tsp) < 0.015:
                return (st.get("serve") or {}).get("court")
        return None

    @staticmethod
    def shot_key(st):
        """(point, step the shot under way was played) for a shuttle coming to us, else None."""
        if st.get("ball_state") != "coming to you" or st.get("t_since_played") is None:
            return None
        k = int(st.get("step", 0))
        return (st.get("point"), k - int(round(float(st["t_since_played"]) / DT))), k - int(round(
            float(st["t_since_played"]) / DT)) + 2

    def see(self, ob, st):
        """In process: a frame (observation with image_png_b64, view_steps, view_cameras) and the state now."""
        sk = self.shot_key(st)
        if sk is None or not ob.get("image_png_b64"):
            return None
        key, k_from = sk
        ks, cams = ob.get("view_steps") or [], ob.get("view_cameras") or []
        if not ks or not cams:
            return None
        rb = st.get("robot") or {}
        pl = self.eye.frame(int(ks[-1]), ob["image_png_b64"], cams[-1], key, k_from, int(st.get("step", 0)),
                            (float(rb.get("x", 0.0)), float(rb.get("y", -1.6))), self.side_fixed,
                            self.serve_court(st))
        if pl is not None:
            self.take_plan(pl)
        return pl

    def take_plan(self, pl):
        if pl.get("key") is None:
            return
        key = list(pl["key"]) if isinstance(pl["key"], (list, tuple)) else pl["key"]
        n_key = sum(1 for t in self.plan_trace[-6:] if t[0] == key)
        if n_key < 4 or pl.get("side_dec"):           # the first plans of each shot (diagnostics, round 5)
            self.plan_trace.append([key, pl.get("k_fit"), self.k_last, pl.get("k_c"), pl.get("contact"), pl.get("base"),
                                    pl.get("me"), pl.get("side_dec")])
        prev = self.plan if (self.plan or {}).get("key") == pl.get("key") else None
        if prev is None or (prev.get("base"), prev.get("scale"), prev.get("row")) != \
                (pl.get("base"), pl.get("scale"), pl.get("row")):      # the stroke choices of each shot (diagnostics)
            self.choices.append([list(pl["key"]) if isinstance(pl["key"], (list, tuple)) else pl["key"],
                                 pl.get("k_fit"), pl.get("base"), pl.get("scale"), pl.get("row"), pl.get("k_c"),
                                 pl.get("ret_good")])
        b = (pl.get("key"), pl.get("base")) if pl.get("k_c") is not None and pl.get("ret_good") else None
        self.base_run = (b, self.base_run[1] + 1) if (b is not None and self.base_run[0] == b) else (b, 1 if b else 0)
        if pl.get("k_c") is not None:
            self.first_plan.setdefault(pl["key"] if not isinstance(pl["key"], list) else tuple(pl["key"]),
                                       int(pl.get("k_fit") or 0))
        self.plan = pl
        self.stats["plans"] += 1

    # -------------------------------------------------------------- decisions
    def decide(self, st):
        t0 = time.perf_counter()
        try:
            return self._decide(st)
        finally:
            self.stats["decide_s"].append(time.perf_counter() - t0)

    def _decide(self, st):
        k = int(st.get("step", 0))
        self.k_last = k
        robot = st.get("robot") or {}
        jl = robot.get("joint_layer") or {}
        if jl.get("down"):
            if self.mode != "down":
                self.stats["falls_seen"] += 1
                rs = (self.recv or {}).get("sent") or {}     # diagnostics: where the falls come
                self.stats.setdefault("fall_log", []).append([k, self.mode, rs.get("k_c"), self.k_walk,
                                                              (self.swing or {}).get("k_c"), bool(self.serving)])
            self.mode = "down"
            return None
        if jl.get("placed") is not None and jl.get("placed") != self.placed:      # a new rally: stand stiff
            self.placed = jl.get("placed")
            self.mode, self.plan, self.swing, self.serving, self.key = "stand", None, None, None, None
            self.recv = None
            if self.recv_lib is not None and not st.get("you_serve") and len(robot.get("joints") or []) == 29:
                self.stand_q = [float(x) for x in robot["joints"]]   # the receiver (RECV_SOFT: the stand's leg
                if not self.RECV_SOFT:                               # gains until the serve is delivered)
                    return self.recv_lib.stand(self.stand_q)
                L = self.recv_lib
                return BP.stand_plan(self.stand_q, L.kp[12:].round(3).tolist(), L.kd[12:].round(4).tolist())
            self.stand_q = None
            return BP.stand_plan(robot.get("joints") or [])
        if self.recv_lib is not None and not self.stance_sent and self.placed is not None:
            self.stance_sent = True              # G1RECV: where it stands to receive (once, the decision after its
            return self.stance_act()             # first stand: sent before it, the stand came 2 steps late and the
                                                 # first serve of 12 of 24 duels faulted, a foot lifted 3.3 cm)
        serve = st.get("serve") or {}
        bs = st.get("ball_state")
        if self.mode == "stand":
            if st.get("you_serve") and bs in ("not yet served", "tossed"):
                return self.serve(st, k, serve)
            if bs in ("coming to you", "going to the opponent"):                 # delivered: walk from now on
                sk0 = self.shot_key(st)
                if self.recv_lib is not None and self.stand_q is not None and sk0 is not None and \
                        self.serve_court(st) is not None:                         # G1RECV: the other's serve: stand
                    self.mode = "recv"                                            # still, receive with a short swing
                    self.recv = {"key": sk0[0], "k_serve": k, "sent": None, "n": 0}
                    self.stats["recv_serves"] += 1
                    return self.recv_lib.stand(self.stand_q)                      # the swing's stance gains now
                else:
                    self.mode = "walk"
                    self.walker.reset()
                    self.k_walk = -10
            else:
                return None
        if self.mode == "recv":
            out = self.receive(st, k, robot)
            if self.mode == "recv" or out is not None:
                return out
        if self.mode != "walk":
            return None
        sk = self.shot_key(st)
        key = sk[0] if sk else None
        if key != self.key:                       # a new shot (or none): the stroke for the last is done
            self.key = key
            if key is not None and (self.plan or {}).get("key") != key:
                self.plan = None
            if key is not None:
                self.swing = None
        if k - self.k_walk < 2:
            return None
        self.k_walk = k
        me = np.array([float(robot.get("x", 0.0)), float(robot.get("y", -1.6))])
        pl = self.plan if (key is not None and self.plan and self.plan.get("key") == key) else None
        tgt = np.asarray(self.HOME, float)
        t_rem = 1.0
        if k < self.recover_until:              # G1RECV: just after a receive swing: stand (the policy balances)
            tgt = me.copy()
        elif pl is None and key is not None and ((self.HOLD_SERVE and self.serve_court(st) is not None) or self.HOLD_RALLY):
            tgt = me.copy()                     # G1FIX: receiving a serve, no plan yet: stay at the spot (home is up
                                                # to 0.8 m off it; the first plan comes about 0.1 s after the serve)
        if pl is not None and pl.get("k_c") is not None and pl.get("in", True):
            q = ((robot.get("joint_layer") or {}).get("imu") or {}).get("quat") or [1, 0, 0, 0]
            dy = WK.yaw_of(q) - math.pi / 2       # the head's offset turns with the pelvis
            c_, s_ = math.cos(dy), math.sin(dy)
            hr = pl.get("rel") or HIT_REL
            sw = self.swing
            if self.TARGET_SWING and sw is not None and sw.get("base", "fh") != pl.get("base", "fh"):   # the arm is on the other side's
                so = next((o for o in self.eye.table.options if o.get("base", "fh") == sw.get("base", "fh") and
                           o["scale"] == sw["scale"] and o["row"] == sw["row"]), None)      # stroke: its offset
                if so is not None:
                    hr = so["rel"]
            rel = np.array([c_ * hr[0] - s_ * hr[1], s_ * hr[0] + c_ * hr[1]])
            tgt = np.asarray(pl["contact"][:2], float) - rel + np.array([0.0, self.Y_OFF])
            t_rem = max(0.05, (pl["k_c"] - k) * DT)
        elif pl is not None and not pl.get("in", True):
            self.stats["let_go"] += 1 if self.swing is None and not pl.get("_counted") else 0
            pl["_counted"] = True
        self.target = tgt
        cmd = self.command(robot, me, tgt, t_rem)
        lean = 0.0                                  # round 2: lean back while tracking a shot (the head cameras
        if self.walker.v2 and key is not None and self.LEAN > 0:   # look up), upright LEAN_OFF_S before its contact
            k_c = (pl or {}).get("k_c")
            tsp = st.get("t_since_played")
            pre = self.LEAN_PLAN == "0" or (self.LEAN_PLAN == "wait" and tsp is not None and float(tsp) >= self.LEAN_WAIT)
            if (k_c is None and pre) or (k_c is not None and (k_c - k) * DT > self.LEAN_OFF_S):
                lean = self.LEAN                    # (before the shot's plan: only once it has flown LEAN_WAIT
                                                    # without one; leaning at once cost the receiver short serves,
                                                    # round 3)
        self.lean = float(np.clip(lean, self.lean - self.LEAN_RATE * 2 * DT, self.lean + self.LEAN_RATE * 2 * DT))
        row15 = self.walker.step(robot, cmd, self.lean)
        self.stats["walk_steps"] += 1
        dev = self.reach_check(k, st, robot)
        arms = self.stroke_rows(k, pl)
        if arms is None and dev is not None:
            arms = self.reach(k, robot, me, dev)
        if arms is None:
            return WK.Walker.plan(row15)
        r15 = [round(float(x), 5) for x in row15]
        return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": [r15 + list(a) for a in arms]}

    # -------------------------------------------------------------- the serve's receive (G1RECV)
    def stance_act(self):
        """The stance command: the pelvis per service court (RECV_STANCE from the spots of /spec)."""
        (rx, ry), (lx, ly) = [tuple(float(v) for v in part.split(",")) for part in self.RECV_STANCE.replace("|", ";").split(";")]
        r, l_ = self.court.SPOT[True], self.court.SPOT[False]
        return {"type": "stance", "right": [round(r[0] + rx, 4), round(r[1] + ry, 4)],
                "left": [round(l_[0] + lx, 4), round(l_[1] + ly, 4)]}

    def receive(self, st, k, robot):
        """The other's serve, standing still: the library swing that meets the fitted flight (RecvLib.choose), sent
        once its first row is RECV_COMMIT steps ahead (later fits may choose again before that); the walker and the
        canned strokes when none fits RECV_GIVEUP_K steps after the serve; walking again RECV_SETTLE_K steps after
        the swing's rows end (back at the ready posture)."""
        rc, L = self.recv, self.recv_lib
        if rc["sent"] is not None and self.RECV_HANDOVER >= 0:
            if k >= rc["sent"]["k_c"] + self.RECV_HANDOVER:    # the walking policy keeps the robot up from just
                self.mode = "walk"                              # after the contact (the arm finishes its rows)
                self.walker.reset()
                self.k_walk = -10
                self.recover_until = k + self.RECV_RECOVER_K
            return None
        if rc["sent"] is not None:
            # the swing's rows end at the ready posture (the follow-through brought to rest, legs stiff); then the
            # stand at the walking hand-over gains (as after a serve) for RECV_SETTLE_K steps; then the walker
            if k >= rc["sent"]["k_end"] + self.RECV_SETTLE_K:
                return self._recv_done(rc)
            if k >= rc["sent"]["k_end"] and not rc.get("settle"):
                rc["settle"] = True
                return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": [self.last_recv_row],
                        "kp": [BP.STAND_KP] * 12 + L.kp[12:].round(3).tolist(),
                        "kd": [BP.STAND_KD] * 12 + L.kd[12:].round(4).tolist()}
            return None
        sk = self.shot_key(st)
        key = sk[0] if sk else None
        if key is None or key != rc["key"]:
            return self._recv_fallback(rc, k, "gone")
        pl = self.plan if (self.plan and self.plan.get("key") == key) else None
        if pl is None or pl.get("est") is None:
            if k - rc["k_serve"] >= 3 * self.RECV_GIVEUP_K:
                return self._recv_fallback(rc, k, "no fit")
            return None
        if not pl.get("in", True):                   # a serve landing out: let it go, standing still
            rc["let_go"] = True
            return None
        rc["n"] += 1
        me = (float(robot.get("x", 0.0)), float(robot.get("y", -1.6)))
        if self.RECV_SLACK >= 0 and rc["n"] >= 3 and pl.get("k_c") is not None and pl.get("ret_good") and \
                pl.get("rel") is not None and pl.get("contact") is not None:
            # the walking receive has time to spare (the eye's lateness: the walk to the stroke's stance at the
            # walker's speeds + 0.45 s against the time to the contact): the walker and the canned strokes, which
            # return the slow high serves to the right court more often than the stance's swings (drills, G1RECV)
            dx = abs(pl["contact"][0] - pl["rel"][0] - me[0])
            dy = abs(pl["contact"][1] - pl["rel"][1] - me[1])
            late = 0.45 + max(dx / Eye.SPEED[0], dy / Eye.SPEED[1]) - (int(pl["k_c"]) - k) * DT
            if late <= -self.RECV_SLACK:
                return self._recv_fallback(rc, k, "walk in time")
        ch = L.choose(pl["est"], k, me, float(robot.get("yaw", math.pi / 2)), self.court)
        if len(rc.setdefault("trace", [])) < 40:
            rc["trace"].append([int(k), None if ch is None else ch["i"], None if ch is None else ch["d"],
                                (L.diag or {}).get("d_min"), (L.diag or {}).get("n_near"), (L.diag or {}).get("n_good")])
        if ch is None:
            if k - rc["k_serve"] >= self.RECV_GIVEUP_K:
                return self._recv_fallback(rc, k, "no swing")
            return None
        rc["best"] = ch
        if ch["pad"] + int(L.s_idx[ch["i"]]) > self.RECV_COMMIT:   # the latest decision before its moving rows
            return None
        body = L.plan_rows(ch, k, self.stand_q)
        k_c = int(ch["k_row0"]) + int(L.c_idx[ch["i"]])
        rc["sent"] = {**ch, "k": int(k), "k_c": k_c, "k_end": int(k) + 1 + len(body["q"])}
        self.stats["recv_swings"] += 1
        self.stats["recv_log"].append([list(rc["key"]) if isinstance(rc["key"], tuple) else rc["key"], int(k),
                                       ch["i"], ch["d"], ch["pad"], k_c, ch["land"], ch["D"], rc["n"]])
        self.last_recv_row = body["q"][-1]
        self.stats["recv_traces"] = (self.stats.get("recv_traces") or [])[-30:] + [rc.get("trace")]
        return body

    def _recv_fallback(self, rc, k, why):
        self.stats["recv_fallback"] += 1
        self.stats["recv_traces"] = (self.stats.get("recv_traces") or [])[-30:] + [rc.get("trace")]
        self.stats["recv_log"].append([list(rc["key"]) if isinstance(rc["key"], tuple) else rc["key"], int(k),
                                       "fallback", why, rc["n"]])
        self.mode = "walk"
        self.walker.reset()
        self.k_walk = -10
        return None

    def _recv_done(self, rc):
        """Walking again: the arms held at the ready posture at the platform's default gains (the walking policy's)."""
        self.mode = "walk"
        self.walker.reset()
        self.k_walk = -10
        return {"type": "plan", "groups": ["arms"], "q": [[round(float(x), 5) for x in self.stand_q[15:]]]}

    def command(self, robot, me, tgt, t_rem):
        vw = np.array([float(robot.get("vx", 0.0)), float(robot.get("vy", 0.0))])
        lag = self.V_LAG
        if self.V_LAG_D > 0:                       # only near the target (far off it slows the long runs: serves)
            lag *= float(np.clip(1.5 - float(np.hypot(*(tgt - me))) / self.V_LAG_D, 0.0, 1.0))
        if self.V_LAG_FWD is None:
            e = tgt - me - lag * vw
        else:                                      # per axis of the robot's heading (+y: forward)
            e = tgt - me - (self.V_LAG * np.array([vw[0], 0.0]) + self.V_LAG_FWD * np.array([0.0, vw[1]]))
        d = float(np.hypot(*e))
        jl = robot.get("joint_layer") or {}
        q = (jl.get("imu") or {}).get("quat") or [1, 0, 0, 0]
        yaw = WK.yaw_of(q)
        wz = float(np.clip(self.YAW_K * math.atan2(math.sin(math.pi / 2 - yaw), math.cos(math.pi / 2 - yaw)),
                           -self.W_MAX, self.W_MAX))
        if d < self.DEAD:
            return (0.0, 0.0, wz if abs(wz) > 0.1 else 0.0)
        sp = min(max(self.K_POS, 1.0 / max(t_rem - self.ARRIVE_S, 0.2)) * d, math.sqrt(2 * self.A_MAX * d))
        v = e / d * sp
        c, s = math.cos(yaw), math.sin(yaw)
        f, l = c * v[0] + s * v[1], -s * v[0] + c * v[1]
        f = float(np.clip(f, -self.V_BACK, self.V_FWD))
        l = float(np.clip(l, -self.V_SIDE, self.V_SIDE))
        nrm = math.hypot(f, l)
        if nrm > self.V_MAX:                         # diagonals: at most V_MAX in all (both axes at their limits
            f, l = f * self.V_MAX / nrm, l * self.V_MAX / nrm   # fell at a 2-step delay, walkcheck 10-31)
        if math.hypot(f, l) < 0.12:              # below the policy's walking threshold: a small step's worth
            n = math.hypot(f, l) or 1.0
            f, l = 0.12 * f / n, 0.12 * l / n
        return (f, l, wz)

    def reach_check(self, k, st, robot):
        """The racket head (observed) against the table's head at the stroke row in force, robot frame: logged on
        the swing as [k, steps to its contact, deviation (3), pelvis (2), velocity (2), pitch, roll]."""
        sw = self.swing
        rp = st.get("racket_pos")
        if sw is None or rp is None:
            return None
        j = k - 1 - sw["k0"]
        if j < 0 or j >= len(sw["idx"]):
            return None
        ref = self.eye.table.head_rel(sw.get("base", "fh"), sw["scale"], float(sw["idx"][j]))
        if ref is None:
            return None
        a = float(robot.get("yaw", math.pi / 2)) - math.pi / 2
        dx, dy = float(rp[0]) - float(robot.get("x", 0.0)), float(rp[1]) - float(robot.get("y", 0.0))
        ca, sa = math.cos(-a), math.sin(-a)
        dev = np.array([ca * dx - sa * dy, sa * dx + ca * dy, float(rp[2])]) - ref
        sw.setdefault("dev", []).append([k, int(sw["k_c"] - k)] + dev.round(4).tolist() +
                                        [round(float(robot.get(x, 0.0)), 4) for x in ("x", "y", "vx", "vy", "pitch", "roll")])
        return dev

    def reach(self, k, robot, me, dev):
        """Once per stroke, REACH_N steps before its contact: the pelvis's predicted miss of its target (its velocity
        carried REACH_TV) and the head's deviation from the table now, taken up by the right arm (the table's
        Jacobian at the contact row, damped least squares, the wrist weighted down), ramped in over the stroke's
        next rows and out after the contact. The arm rows to send, or None."""
        sw = self.swing
        if not self.REACH or sw is None or sw.get("reach") is not None or self.target is None:
            return None
        n = int(sw["k_c"] - k)
        if n > self.REACH_N or n < self.REACH_N - 3:
            return None
        base = sw.get("base", "fh")
        t = self.eye.table.track.get((base, sw["scale"]))
        if t is None or t[2] is None:
            return None
        J, Jn, Jv = t[2], t[3], t[4]
        v = np.array([float(robot.get("vx", 0.0)), float(robot.get("vy", 0.0))])
        miss = np.asarray(self.target, float) - (me + v * min(n * DT, self.REACH_TV))
        a = float(robot.get("yaw", math.pi / 2)) - math.pi / 2
        ca, sa = math.cos(-a), math.sin(-a)
        dp = np.array([ca * miss[0] - sa * miss[1], sa * miss[0] + ca * miss[1], 0.0]) - \
            self.REACH_DEV * (dev - self.REACH_DEV0)
        dp *= self.REACH
        Wi = np.diag(1.0 / self.REACH_W)
        A, b = [J], [dp]                          # metres; the face's normal and the head's velocity weighted in
        if Jn is not None and self.REACH_FACE > 0:            # (the return: its direction and its speed)
            A.append(self.REACH_FACE * Jn); b.append(np.zeros(3))
        if Jv is not None and self.REACH_VEL > 0:
            A.append(self.REACH_VEL * Jv); b.append(np.zeros(3))
        A, b = np.vstack(A), np.concatenate(b)
        dq = Wi @ A.T @ np.linalg.solve(A @ Wi @ A.T + 0.03 ** 2 * np.eye(len(b)), b)
        dq = np.clip(dq, -self.REACH_MAX, self.REACH_MAX)
        pl = self.plan or {}
        used = 1.0
        if self.REACH_CHECK and Jn is not None and Jv is not None and pl.get("vin") is not None:
            used = 0.0                            # the largest share of dq whose predicted return lands well
            for f in (1.0, 0.6, 0.3):
                if self.return_good(pl, Jn @ (f * dq), Jv @ (f * dq)):
                    used = f
                    break
        dq = dq * used
        sw["reach"] = {"k": k, "n": n, "dp": dp.round(4).tolist(), "dq": dq.round(4).tolist(), "used": used,
                       "yaw": round(a, 4)}           # the body's yaw off facing the net (diagnostics: wide returns)
        if used == 0.0:
            return None
        self.stats["reaches"] = self.stats.get("reaches", 0) + 1
        j = k + 1 - sw["k0"]
        idx = list(sw["idx"][max(j, 0):])
        if len(idx) < 2:
            return None
        rows = np.asarray(rows_at(idx, base), float)
        m = np.arange(len(rows))
        w = np.clip((m + 1) / 8.0, 0.0, 1.0) * np.clip(1.0 - (m - (n + 10)) / 20.0, 0.0, 1.0)
        rows[:, 7:14] += w[:, None] * dq[None, :]
        sw.update(k0=k + 1, idx=idx)
        return rows.round(4).tolist()

    def return_good(self, pl, dn, dv):
        """The plan's return with the face normal and head velocity changed by dn, dv (the table's frame), by
        the planner's model and landing correction: in court, deep enough, over the net."""
        c = self.court
        n = np.asarray(pl["normal"], float) + dn
        n = n / np.linalg.norm(n)
        vo = CT.impact(np.asarray(pl["vel"], float) + dv, np.asarray(pl["vin"], float), n, CT.M_NOMINAL, r=0.03)[0]
        land, z_net = fly(np.asarray([pl["contact"]], float), np.asarray([vo], float))
        lx, ly = land[0, 0] + pl["lcorr"][0], land[0, 1] + pl["lcorr"][1]
        return bool(abs(lx) <= c.X - Eye.X_MARGIN and 0.5 <= ly <= c.Y - 0.3 and
                    z_net[0] >= c.NET_TOP + Eye.NET_MARGIN - 0.1)

    def shift(self, scale):
        """Steps the stroke's contact row is moved against the shuttle's predicted contact step (calibrated on drills:
        the face meets the shuttle that much early, more for the slower strokes)."""
        return int(round(self.STROKE_SHIFT * scale / 1.7 + self.STROKE_SHIFT0))

    def stroke_rows(self, k, pl):
        """The forehand's arm rows to send now (the plan's option, its contact index on the contact step), or None:
        the stroke starts once the contact is its approach + SEND steps ahead; while it runs, every new contact step
        (or option) warps the rest of its approach from where the arm is (stroke_plan)."""
        if pl is None or pl.get("k_c") is None or not pl.get("in", True):
            return None
        if self.swing is None and pl.get("settling"):
            return None
        sc, bs = float(pl.get("scale", 1.0)), pl.get("base", "fh")
        k_c, row = int(pl["k_c"]) + self.shift(sc), int(pl.get("row", ROW))
        sw = self.swing
        if sw is None:
            if k_c - k > row + 1 + self.SEND:
                return None
            if self.STABLE and (self.base_run[0] != (pl.get("key"), bs) or self.base_run[1] < self.STABLE):
                return None                         # the side not settled yet
            if self.SIDE_WAIT > 0 and len(BASES) > 1:   # round 4: the first fits of a shot are off by up to 0.4 m
                k1 = self.first_plan.get(self.key, k)  # sideways; wait SIDE_WAIT after the first plan before the
                if k - k1 < self.SIDE_WAIT / DT and stroke_plan(sc, k + 4, k_c, row, base=bs)[0] is not None:
                    return None                     # stroke (and its side) is fixed, while it can still start later
            idx, why = stroke_plan(sc, k, k_c, row, base=bs)
            if idx is None:
                return None
            self.side_fixed = (self.key, bs)       # the stroke's base, for the eye
            self.swing = {"k0": k + 1, "idx": idx, "k_c": k_c, "row": row, "scale": sc, "base": bs,
                          "ret_land": pl.get("ret_land")}
            self.stats["strokes"] += 1
            return rows_at(idx, bs)
        if abs(k_c - sw["k_c"]) < self.RETIME_DK and sc == sw["scale"] and row == sw["row"] and bs == sw["base"]:
            return None
        if k_c - k < self.MIN_RETIME_STEPS:
            return None
        j = k + 1 - sw["k0"]                        # the row of the sent plan that would be in force at k + 1
        u0 = sw["idx"][min(max(j, 0), len(sw["idx"]) - 1)]
        if bs != sw["base"]:                        # another stroke: only while the arm still holds the ready pose
            if u0 > 2.0:
                return None
            u0 = 0.0
        idx, why = stroke_plan(sc, k, k_c, row, u0=u0, base=bs)
        if idx is None:
            return None
        sw.update(k0=k + 1, idx=idx, k_c=k_c, row=row, scale=sc, base=bs, ret_land=pl.get("ret_land"),
                  n_rt=sw.get("n_rt", 0) + 1, k_rt=k)
        self.stats["retimes"] += 1
        return rows_at(idx, bs)

    # -------------------------------------------------------------- the serve (stiff stand)
    def serve(self, st, k, serve):
        robot = st.get("robot") or {}
        me = np.array([float(robot.get("x", 0.0)), float(robot.get("y", -1.6))])
        point = st.get("point")
        t_now = k * DT
        sv = self.serving
        if sv is None or sv.get("point") != point:
            if serve.get("phase") != "open" and float(serve.get("opens_in_s") or 0) > 0.3:
                return None
            right = serve.get("court") == "right"
            opt = self.serve_option(me, right) if self.SERVE_AIM != "canned" else None
            if opt is not None:
                row, sc, rel = opt["row"], opt["scale"], opt["rel"]
            else:
                row, sc = BP.SERVE_ROW["right" if right else "left"], None
                rel = BP.HIT_TABLE[row]
            yaw = float((opt or {}).get("yaw", 0.0))  # D-g1fix-d: the waist turned (the serve's direction)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rel = (cy * rel[0] - sy * rel[1], sy * rel[0] + cy * rel[1], rel[2])
            jit = (self.serve_rng.normal(0.0, self.SERVE_JITTER[0], 2) if self.SERVE_JITTER[0] > 0 else np.zeros(2))
            dk = int(self.serve_rng.integers(-self.SERVE_JITTER[1], self.SERVE_JITTER[1] + 1)) if self.SERVE_JITTER[1] else 0
            pc = np.array([me[0] + rel[0] + jit[0], me[1] + rel[1] + jit[1], rel[2]])
            z0, h = min(1.8, pc[2] + 0.7), 0.5
            self.serving = sv = {"point": point, "toss": [round(float(pc[0]), 4), round(float(pc[1]), 4), round(z0, 4)],
                                 "height": h, "toss_steps": BP.toss_steps(z0, h, pc[2]) + dk, "row": row, "scale": sc,
                                 "tossed": False, "swung": False, "aim": None if opt is None else opt.get("land"),
                                 "yaw": yaw, "waist": abs(yaw) < 1e-6, "jitter": [round(float(jit[0]), 4),
                                                                                   round(float(jit[1]), 4), dk],
                                 "toss_at": t_now + max(0.0, float(serve.get("opens_in_s") or 0)) + 0.05 +
                                 (float(self.serve_rng.uniform(0.0, self.SERVE_WAIT_S)) if self.SERVE_WAIT_S > 0 else 0.0)}
            self.stats.setdefault("serve_log", []).append([point, bool(right), sc, row, round(yaw, 3), sv["jitter"]])
        if not sv["waist"]:                          # the waist turned first (0.3 s), then the toss
            sv["waist"] = True
            q0 = float((robot.get("joints") or [0.0] * 15)[12])
            return {"type": "plan", "groups": ["waist"],
                    "q": [[round(q0 + (yaw - q0) * (i + 1) / 30.0, 5), 0.0, 0.0] for i in range(30)]}
        if not sv["tossed"]:
            if t_now >= sv["toss_at"]:
                sv["tossed"] = True
                self.stats["serves"] += 1
                return {"type": "toss", "pos": sv["toss"], "height": sv["height"]}
            return None
        if not sv["swung"] and serve.get("tossed_at_step") is not None:
            sv["swung"] = True
            k_c = int(serve["tossed_at_step"]) + sv["toss_steps"]
            if sv.get("scale") is None:
                rows = BP.canned_rows(k, k_c, sv["row"])
            else:
                idx, _ = stroke_plan(sv["scale"], k, k_c, sv["row"])
                rows = None if idx is None else rows_at(idx)
            if rows is not None:
                return {"type": "plan", "groups": ["arms"], "q": rows}
        return None

    RECV_V = (0.7, 0.9, 0.2)                     # the receiver's sideways / depth speed, start time (the walker's)

    def serve_measured(self, me, right):
        """From the measured legal serves of this court (their shuttle state right after the hit, relative to the
        server's spot): "corner" the one the receiver (at its spot, RECV_V) needs the most time to reach; "middle" the
        one it reaches with the most time to spare."""
        c = self.court
        best = None
        for x in self.serves_measured:
            if x["right"] != right or not x["legal"] or not x.get("hit") or x.get("scale") is None:
                continue
            p = np.array(x["hit"]["pos"]) * np.array([-1, -1, 1])   # the receiver's frame
            v = np.array(x["hit"]["v"]) * np.array([-1, -1, 1])
            fl = predict(p, v, t_max=3.0)
            sp = np.array([(0.5 * c.X if right else -0.5 * c.X) - 0.25, -4.0 * c.scale])   # its forehand spot
            slack = 9.0
            for t, q, qv in fl:
                if q[1] > -0.3 or qv[2] >= 0 or not 0.85 <= q[2] <= 1.15:
                    continue
                dd = np.abs(q[:2] - HIT_REL[:2] - sp)
                slack = min(slack, 0.25 + self.RECV_V[2] + max(dd[0] / self.RECV_V[0], dd[1] / self.RECV_V[1]) - t)
            score = slack if self.SERVE_AIM == "corner" else -slack
            if best is None or score > best[0]:
                best = (score, {"scale": x["scale"], "row": x["row"], "base": "fh", "land": x["land"],
                                "slack_s": round(float(slack), 3), "yaw": float(x.get("yaw", 0.0))})
        if best is None:
            return None
        o = best[1]
        r = next(r for r in self.serves.options if r["scale"] == o["scale"] and r["row"] == o["row"])
        return {**o, "rel": r["rel"]}

    SERVE_JITTER = (float(os.environ.get("ENGREF_SERVE_JIT_M", "0.01")), int(os.environ.get("ENGREF_SERVE_JIT_K", "0")))
    SERVE_WAIT_S = float(os.environ.get("ENGREF_SERVE_WAIT_S", "0.2"))   # D-g1fix-d: the toss starts after a random
                                                 # wait up to this long (the timing varies; the flight does not: the
                                                 # contact follows the toss). The contact-step scatter (K) is off by
                                                 # default: in the practice world (called every 2 steps) +-1 step made
                                                 # 8-10 % of serves fault (G1FIX round 3, practice serve runs rp4s / rp5k)
                                                 # D-g1fix-d: each serve's toss point scattered by this (m, 1 sigma)
                                                 # and its contact step by up to this many steps (the same serve flies
                                                 # a little differently every time)
    SERVE_MARGIN = 0.10                          # m: random serves land at least this far inside the lines (two
                                                 # measured serves 6 cm and 1 cm inside faulted 36 % of the time
                                                 # in the x1 duels, G1FIX 11-02)

    def serve_random(self, right):
        """D-exg1-a: a legal serve drawn at random (serve_rng) from the court's set: the canned one (None) and the
        measured legal serves (rl/g1_serves_measured.json) landing SERVE_MARGIN inside the lines."""
        c = self.court
        short = 1.98 * c.scale

        def margin(x):                           # the landing's distance inside the service court's lines (the
            lx, ly = abs(float(x["land"][0])), float(x["land"][1])   # measured landing, the server's frame)
            return min(lx, c.X - lx, ly - short, c.Y - ly)
        cands = [None] + [x for x in (self.serves_measured or []) if x["right"] == right and x["legal"] and
                          x.get("hit") and x.get("scale") is not None and margin(x) >= self.SERVE_MARGIN]
        x = cands[int(self.serve_rng.integers(len(cands)))]
        self.stats.setdefault("serve_draws", []).append([bool(right), None if x is None else [x["scale"], x["row"]]])
        if x is None:
            return None
        r = next(r for r in self.serves.options if r["scale"] == x["scale"] and r["row"] == x["row"])
        return {"scale": x["scale"], "row": x["row"], "base": "fh", "land": x["land"], "rel": r["rel"],
                "yaw": float(x.get("yaw", 0.0))}

    def serve_option(self, me, right):
        """The serve (rl/g1_serves.json: the stroke from the serve's stiff stance) for the aim: "corner" the legal
        serve the receiver needs the most time to reach (from its spot, at the walker's measured speeds) - the
        degeneracy probe (Chi 10-31, P4); "middle" the one landing nearest the service court's middle. None: none."""
        if self.SERVE_AIM == "random" and self.serves is not None:
            return self.serve_random(right)
        if self.serves_measured is not None:            # round 2: pick from measured serves (diag/servecal.py)
            return self.serve_measured(me, right)
        tab = self.serves
        if tab is None:
            return None
        c = self.court
        lo_y, hi_y = 1.98 * c.scale + 0.1, c.Y - 0.1           # the short service line .. the back line
        best = None
        for o in tab.options:
            if o["rel"][2] > 1.10:                             # Law 9.1.6 with a margin (1.15 m)
                continue
            q = np.array([me[0] + o["rel"][0], me[1] + o["rel"][1], o["rel"][2]])
            vin = np.array([0.0, 0.0, -toss_speed(0.7 + 0.5)])
            vout = CT.impact(o["vel"], vin, o["normal"], CT.M_NOMINAL, r=0.03)[0]
            if vout[2] <= 0:
                continue
            land, znet = fly(q[None], vout[None])
            land = land[0] + np.r_[Eye.LAND_CORR, 0.0]
            x, y = land[0], land[1]
            if not (lo_y <= y <= hi_y and znet[0] >= c.NET_TOP + 0.1):
                continue
            xr = -x                                             # the receiver's frame
            if not ((0.1 <= xr <= c.X - 0.1) if right else (-c.X + 0.1 <= xr <= -0.1)):
                continue
            if self.SERVE_AIM == "corner":
                spot = np.array([-(0.5 * c.X - 0.25) if right else (0.5 * c.X + 0.25), 4.0 * c.scale])  # mirrored
                pts = predict(q, vout, t_max=3.0)
                rc = next(((t, p_) for t, p_, v_ in pts if p_[1] > 0.3 and v_[2] < 0 and p_[2] <= ZC), None)
                if rc is None:
                    continue
                tgt = np.array([rc[1][0] + HIT_REL[0], rc[1][1] + HIT_REL[1]])   # the receiver's pelvis (mirrored)
                d = np.abs(tgt - spot)
                need = 0.25 + 0.2 + max(d[0] / 0.7, d[1] / 0.9)
                score = need - rc[0]
            else:
                mid = np.array([-(0.5 * c.X) if right else 0.5 * c.X, 0.5 * (lo_y + hi_y)])
                score = -float(np.hypot(*(land[:2] - mid)))
            if best is None or score > best[0]:
                best = (score, {**o, "land": land[:2].round(3).tolist(), "score": round(float(score), 3)})
        return None if best is None else best[1]

    def summary(self):
        return {"trace": self.eye.stats.get("trace"), "sizes": self.eye.stats.get("sizes"),
                "serve_prior": self.eye.stats.get("serve_prior"), "decide_s": _pct(self.stats["decide_s"]), "perceive_s": _pct(self.eye.stats["perceive_s"]),
                "fit_s": _pct(self.eye.stats["fit_s"]),
                **{k: v for k, v in self.stats.items() if k not in ("decide_s",)},
                "plan_trace": self.plan_trace, "choices": self.choices}

    # -------------------------------------------------------------- x1 over HTTP
    def play(self, c):
        import multiprocessing as mp
        try:
            period = float(((c.call("spec") or {}).get("timing") or {}).get("period_s") or DT)
        except Exception:  # noqa: BLE001
            period = DT
        ctx = mp.get_context("fork")
        q_in, q_out = ctx.Queue(), ctx.Queue()
        eye = ctx.Process(target=_eye_proc, args=(self.f, self.spec.get("court") or {}, q_in, q_out), daemon=True,
                          name="engref-eye")
        eye.start()
        futs = []
        last_k = None
        try:
            while True:
                t_obs = time.monotonic()
                v = c.call("observe", {})
                now = v.get("now") or v.get("state") or {}
                if now.get("done"):
                    self._dump()
                    return now
                if v.get("http_status") or now.get("world") is None:
                    time.sleep(0.05)
                    continue
                if now.get("world") == "frozen":
                    if now.get("phase") == "review" and not (now.get("ready") or {}).get(c.seat):
                        why, plan = self.review(now)
                        c.call("ready", {"why": why, "plan": plan})
                    time.sleep(0.05)
                    continue
                k = int(now.get("step", 0))
                if k == last_k:
                    time.sleep(0.3 * period)
                    continue
                last_k = k
                ob = v.get("observation") or {}
                sk = self.shot_key(now)
                tk = self.toss_key(now)
                if tk is not None and ob.get("image_png_b64"):         # G1FIX: the other's toss
                    ks, cams = ob.get("view_steps") or [], ob.get("view_cameras") or []
                    if ks and cams:
                        q_in.put(("toss", int(ks[-1]), ob["image_png_b64"], cams[-1], tk[0], tk[1]))
                if sk is not None and ob.get("image_png_b64"):
                    ks, cams = ob.get("view_steps") or [], ob.get("view_cameras") or []
                    if ks and cams:
                        rb = now.get("robot") or {}
                        q_in.put((int(ks[-1]), ob["image_png_b64"], cams[-1], sk[0], sk[1], k,
                                  (float(rb.get("x", 0.0)), float(rb.get("y", -1.6))), self.side_fixed,
                                  self.serve_court(now)))
                while True:
                    try:
                        pl = q_out.get_nowait()
                    except Exception:  # noqa: BLE001  (empty)
                        break
                    if pl == "stats":
                        continue
                    self.take_plan(pl)
                body = self.decide(now)
                if body is not None:
                    futs.append(c.act(body, wait=False))
                keep = []
                for f in futs:
                    if f.done():
                        try:
                            r = f.result()
                        except Exception:  # noqa: BLE001
                            self.stats["refused"] += 1
                            continue
                        te = r.get("took_effect") if isinstance(r, dict) else None
                        if (r.get("http_status") and int(r["http_status"]) >= 400) or \
                                (isinstance(te, dict) and te.get("rejected")):
                            self.stats["refused"] += 1
                    else:
                        keep.append(f)
                futs = keep
                time.sleep(max(0.0, 1.85 * period - (time.monotonic() - t_obs)))
        finally:
            try:
                q_in.put(None)
                eye.join(timeout=2)
                if eye.is_alive():
                    eye.terminate()
            except Exception:  # noqa: BLE001
                pass

    def _dump(self):
        out = os.environ.get("ENGREF_STATS")
        if out:
            out = out.replace("{seat}", os.environ.get("SEAT", "x"))
            import json
            with open(out, "w") as fh:
                json.dump(self.summary(), fh, indent=1, default=str)


def _eye_proc(f_px, court, q_in, q_out):
    """The perception process: frames in, plans out (the newest frame first: older queued frames are skipped)."""
    eye = Eye(f_px, BP.Court(court))
    while True:
        item = q_in.get()
        if item is None:
            return
        items = [item]
        try:
            while True:                            # skip to the newest frame (the toss's frames are all used)
                nxt = q_in.get_nowait()
                if nxt is None:
                    return
                items.append(nxt)
        except Exception:  # noqa: BLE001  (empty)
            pass
        item = None
        for it in items:
            if it[0] == "toss":
                try:
                    eye.toss_frame(*it[1:])
                except Exception as exc:  # noqa: BLE001
                    print(f"[engref eye] toss {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            else:
                item = it
        if item is None:
            continue
        try:
            pl = eye.frame(*item)
        except Exception as exc:  # noqa: BLE001
            print(f"[engref eye] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            pl = None
        if pl is not None:
            q_out.put(pl)
