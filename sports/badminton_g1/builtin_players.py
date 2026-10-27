"""badminton_g1's built-in players (the same action interface as a model's program; core/client.py plays them over
HTTP). This file runs in the player's container as the task's oracle: numpy and pillow, nothing of the simulator (the
flight, the launch solver and the impact's inverse below are the documented ones of `game spec`).

  Reference  camera-only: finds the orange cork in both head cameras' images, fits the rays of every sighting since
             the shot was played under the flight model (Tracker), and when the fit holds (or late) chooses the first
             contact on the predicted flight its robot can meet (height 0.8-1.6 m, near its side of the court, at least
             the act's lead plus the stroke's wind-up ahead), the aim (deep, away from the middle; short when the
             other robot stands back), the racket state from the impact law (contact.solve: no slip) and sends one act
             (the platform picks the stance); it serves high and deep from a forehand contact beside it (the act, then
             the toss timed for it), and walks back to the middle after each shot. At the joint layer it walks to the
             contact (walk_to) and plays canned joint swings (it is the low tasks' smoke oracle, not a strong player).
  Idle       never acts (the generic tests: idle loses).
"""
from __future__ import annotations

import base64
import io
import math
import os
import sys

import numpy as np

TILE = (480, 360)
DEBUG = os.environ.get("REF_DEBUG") == "1"
GRAV, V_TERM = 9.81, 6.8
K_DRAG = GRAV / V_TERM ** 2
G = np.array([0.0, 0.0, -GRAV])
E_CENTRE, M_SHUTTLE, M_NOMINAL = 0.52, 0.0051, 0.25      # spec racket_contact (defaults; spec() overrides)


class Court:
    def __init__(self, c):
        self.scale = float(c.get("scale_of_bwf", 0.4))
        self.X, self.Y = float(c.get("singles_half_width_m", 1.036)), float(c.get("half_length_m", 2.68))
        self.NET_TOP = float(c.get("net_top_m", 1.524))


def fall_time(z0, z1, dt=0.001):
    z, v, t = float(z0), 0.0, 0.0
    while z > z1:
        v -= (GRAV - K_DRAG * v * v) * dt
        z += v * dt
        t += dt
    return t


def solve_launch(p0, target, thetas, vmax, net_top=1.524, net_margin=0.15, dt=0.002):
    """Launches from p0 landing at target (xy) over the net: [(theta, speed, v)] (the documented flight)."""
    p0, target = np.asarray(p0, float), np.asarray(target, float)
    d = target - p0[:2]
    H = float(np.linalg.norm(d))
    if H < 1e-6:
        return []
    hd = d / H
    s_net = -p0[1] / hd[1] if abs(hd[1]) > 1e-9 else np.inf
    out = []
    for th in thetas:
        r = math.radians(th)
        best, lo = None, 1.0
        for sp in np.linspace(1.0, vmax, 60):
            vh, vz, h, z, zn = sp * math.cos(r), sp * math.sin(r), 0.0, float(p0[2]), None
            while z > 0.0:
                s = math.hypot(vh, vz)
                vh -= K_DRAG * s * vh * dt
                vz -= (GRAV + K_DRAG * s * vz) * dt
                h1 = h + vh * dt
                if zn is None and h < s_net <= h1:
                    zn = z
                h, z = h1, z + vz * dt
            if h >= H:
                best = (sp, zn)
                break
            lo = sp
        if best is not None:                           # refine the speed between the last two (bisection)
            hi = best[0]
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                vh, vz, h, z, zn = mid * math.cos(r), mid * math.sin(r), 0.0, float(p0[2]), None
                while z > 0.0:
                    s = math.hypot(vh, vz)
                    vh -= K_DRAG * s * vh * dt
                    vz -= (GRAV + K_DRAG * s * vz) * dt
                    h1 = h + vh * dt
                    if zn is None and h < s_net <= h1:
                        zn = z
                    h, z = h1, z + vz * dt
                if h >= H:
                    hi, best = mid, (mid, zn)
                else:
                    lo = mid
        if best is None or (best[1] is not None and best[1] < net_top + net_margin):
            continue
        sp = best[0]
        out.append((th, sp, np.array([hd[0] * sp * math.cos(r), hd[1] * sp * math.cos(r), sp * math.sin(r)])))
    return out


def contact_solve(v_in, v_out, e=E_CENTRE, m=M_NOMINAL):
    """The head state sending a shuttle from v_in to v_out without slip (spec racket_contact)."""
    d = np.asarray(v_out, float) - np.asarray(v_in, float)
    n = d / np.linalg.norm(d)
    k = (1.0 + e) / (1.0 + M_SHUTTLE / m)
    vn = float(np.asarray(v_in) @ n)
    return n, np.asarray(v_in, float) - vn * n + (vn + float(np.linalg.norm(d)) / k) * n


def detect(img):
    """(u, v) of the orange cork's centroid in one tile, or None (a hue test, red over green over blue)."""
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
    return float(xs[sel].mean()) + 0.5, float(ys[sel].mean()) + 0.5


def ray(cam, uv, f):
    pos, fwd, up = (np.asarray(cam[k], float) for k in ("pos", "forward", "up"))
    right = np.cross(fwd, up)
    d = fwd + (uv[0] - TILE[0] / 2) / f * right - (uv[1] - TILE[1] / 2) / f * up
    return pos, d / np.linalg.norm(d)


def rollout(p, v, t, dt=0.002):
    p, v = np.array(p, float), np.array(v, float)
    for _ in range(int(round(t / dt))):
        v = v - (K_DRAG * math.sqrt(float(v @ v)) * v - G) * dt
        p = p + v * dt
    return p, v


def path(p, v, t_max=3.0, dt=0.01):
    """[(t, p, v)] of the flight every 10 ms until the floor."""
    out, t = [], 0.0
    p, v = np.array(p, float), np.array(v, float)
    while t < t_max and p[2] > 0:
        out.append((t, p.copy(), v.copy()))
        for _ in range(5):
            v = v - (K_DRAG * math.sqrt(float(v @ v)) * v - G) * 0.002
            p = p + v * 0.002
        t += dt
    return out


class Tracker:
    """The sightings' rays since the shot was played, fit by (p0, v0) at the first sighting (Gauss-Newton on the
    rays' perpendicular misses under the flight model, from depth-scaled starts)."""

    def __init__(self):
        self.obs, self.est = [], None

    def add(self, t, rays):
        if any(abs(t - o[0]) < 1e-6 for o in self.obs):
            return
        self.obs += [(t, o, np.eye(3) - np.outer(d, d)) for o, d in rays]
        self.est = self.solve()

    def n_frames(self):
        return len({round(o[0], 4) for o in self.obs})

    def solve(self):
        ts = sorted({o[0] for o in self.obs})
        if len(ts) < 4 or ts[-1] - ts[0] < 0.08:
            return None
        t0 = ts[0]
        dts = np.array([t - t0 for t, _, _ in self.obs])
        O = np.array([o for _, o, _ in self.obs])
        Pm = np.array([P for _, _, P in self.obs])
        A = np.vstack([np.hstack([P, dt * P]) for dt, P in zip(dts, Pm)])
        B = np.concatenate([P @ (o - 0.5 * G * dt * dt) for dt, o, P in zip(dts, O, Pm)])
        lin = np.linalg.lstsq(A, B, rcond=None)[0]

        def resid(x):
            out = []
            for dt, o, P in zip(dts, O, Pm):
                q, _ = rollout(x[:3], x[3:], dt)
                out.append(P @ (q - o))
            return np.concatenate(out)
        best = None
        for lam in (1.0, 0.8, 1.25):
            x = np.r_[O[0] + lam * (lin[:3] - O[0]), lam * lin[3:]]
            for _ in range(6):
                r0 = resid(x)
                J = np.column_stack([(resid(x + e) - r0) / 1e-4 for e in np.eye(6) * 1e-4])
                dx = np.linalg.lstsq(J.T @ J + 1e-6 * np.eye(6), -J.T @ r0, rcond=None)[0]
                x = x + dx
                if np.abs(dx).max() < 1e-5:
                    break
            rms = float(np.sqrt(np.mean(resid(x) ** 2) * 3))
            if np.isfinite(rms) and (best is None or rms < best[0]):
                best = (rms, x)
        rms, x = best
        return t0, x[:3], x[3:], rms

    def state_at(self, t):
        if self.est is None:
            return None
        t0, p, v, rms = self.est
        return rollout(p, v, max(0.0, t - t0))


def tiles(obs):
    from PIL import Image
    if not obs.get("image_png_b64"):
        return None
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))
    h, w = TILE[1], TILE[0]
    return [[img[r * h:(r + 1) * h, c * w:(c + 1) * w] for c in range(4)] for r in range(2)]


# serves a G1 delivered legally from its spot with its feet still (the feasibility gate's serve sets, diag/gate.py):
# the act relative to the pelvis, the toss above the contact, the toss's time after the act takes effect
SERVES = {"right": [{"t": 0.9, "pos": [0.7, 0.1, 1.1], "normal": [-0.2286, 0.52525, 0.81967],
                     "vel": [-1.5687, 3.6042, 3.1015], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63},
                    {"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [-0.11453, 0.3793, 0.91816],
                     "vel": [-0.8365, 2.7703, 4.1831], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}],
          "left": [{"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [-0.01175, 0.40006, 0.91642],
                    "vel": [-0.0891, 3.0359, 4.4312], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63},
                   {"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [-0.06333, 0.39635, 0.91591],
                    "vel": [-0.486, 3.0418, 4.5062], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}


# the joint layer's canned forehand (diag/canned.py: planned once by the platform's act on a robot standing at its
# spot; the arms' 14 joints per 10 ms row from start_rel_steps after it is sent, the head at the pelvis + rel at
# contact_step): the low tasks' smoke oracle swings it for its serve and its returns
CANNED = {"rel":[0.7,0.1,1.1],"start_rel_steps":5,"contact_step":80,"q":[[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.201,-0.2,-0.0,-0.899,-0.0,-0.001,0.0],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.205,-0.199,-0.001,-0.895,-0.001,-0.003,0.002],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.211,-0.197,-0.002,-0.89,-0.002,-0.008,0.004],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.22,-0.195,-0.003,-0.882,-0.004,-0.013,0.006],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.23,-0.192,-0.004,-0.872,-0.005,-0.02,0.01],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.243,-0.189,-0.006,-0.86,-0.008,-0.029,0.014],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.258,-0.185,-0.008,-0.846,-0.01,-0.039,0.018],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.275,-0.181,-0.011,-0.83,-0.013,-0.051,0.023],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.294,-0.176,-0.014,-0.812,-0.016,-0.064,0.029],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.315,-0.17,-0.018,-0.793,-0.02,-0.078,0.036],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.338,-0.165,-0.022,-0.772,-0.024,-0.093,0.042],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.362,-0.159,-0.027,-0.75,-0.028,-0.11,0.05],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.388,-0.152,-0.032,-0.726,-0.032,-0.128,0.058],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.415,-0.145,-0.037,-0.7,-0.037,-0.147,0.066],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.444,-0.138,-0.043,-0.674,-0.042,-0.167,0.075],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.474,-0.131,-0.05,-0.646,-0.046,-0.188,0.084],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.505,-0.123,-0.057,-0.617,-0.052,-0.21,0.093],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.538,-0.115,-0.064,-0.586,-0.057,-0.232,0.103],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.572,-0.107,-0.072,-0.555,-0.062,-0.256,0.113],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.606,-0.098,-0.081,-0.523,-0.068,-0.281,0.123],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.642,-0.09,-0.09,-0.49,-0.073,-0.306,0.134],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.679,-0.081,-0.1,-0.456,-0.079,-0.332,0.145],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.716,-0.072,-0.111,-0.422,-0.084,-0.359,0.156],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.754,-0.063,-0.122,-0.386,-0.09,-0.386,0.167],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.793,-0.054,-0.134,-0.351,-0.096,-0.414,0.178],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.832,-0.045,-0.146,-0.314,-0.101,-0.442,0.19],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.872,-0.036,-0.159,-0.278,-0.107,-0.472,0.201],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.912,-0.026,-0.173,-0.241,-0.113,-0.501,0.212],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.953,-0.017,-0.188,-0.204,-0.118,-0.531,0.224],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.994,-0.008,-0.203,-0.166,-0.124,-0.561,0.235],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.035,0.001,-0.218,-0.128,-0.129,-0.591,0.247],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.076,0.01,-0.235,-0.091,-0.134,-0.622,0.258],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.116,0.019,-0.252,-0.054,-0.139,-0.653,0.27],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.157,0.027,-0.271,-0.016,-0.144,-0.684,0.281],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.198,0.036,-0.29,0.021,-0.149,-0.716,0.292],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.238,0.044,-0.309,0.058,-0.154,-0.747,0.302],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.279,0.052,-0.33,0.095,-0.158,-0.778,0.313],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.318,0.06,-0.351,0.131,-0.162,-0.809,0.324],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.358,0.068,-0.373,0.166,-0.166,-0.841,0.334],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.396,0.075,-0.396,0.201,-0.17,-0.872,0.344],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.434,0.082,-0.42,0.236,-0.173,-0.903,0.353],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.471,0.089,-0.444,0.269,-0.176,-0.934,0.362],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.508,0.095,-0.47,0.302,-0.179,-0.964,0.371],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.543,0.101,-0.496,0.334,-0.181,-0.994,0.379],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.578,0.107,-0.524,0.365,-0.183,-1.024,0.387],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.611,0.112,-0.552,0.395,-0.184,-1.053,0.395],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.644,0.117,-0.581,0.424,-0.186,-1.082,0.402],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.675,0.121,-0.611,0.452,-0.186,-1.111,0.408],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.705,0.125,-0.642,0.478,-0.187,-1.139,0.414],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.733,0.128,-0.675,0.503,-0.186,-1.166,0.419],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.76,0.13,-0.708,0.527,-0.186,-1.193,0.424],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.786,0.132,-0.742,0.549,-0.185,-1.219,0.428],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.81,0.134,-0.777,0.569,-0.183,-1.244,0.432],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.832,0.134,-0.813,0.588,-0.181,-1.269,0.435],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.852,0.134,-0.85,0.605,-0.178,-1.292,0.437],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.87,0.134,-0.888,0.621,-0.175,-1.315,0.438],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.887,0.133,-0.928,0.634,-0.171,-1.337,0.438],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.902,0.131,-0.968,0.646,-0.166,-1.358,0.438],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.914,0.128,-1.009,0.655,-0.161,-1.378,0.437],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.924,0.124,-1.052,0.663,-0.155,-1.397,0.435],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.932,0.12,-1.096,0.668,-0.149,-1.414,0.432],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.938,0.115,-1.14,0.671,-0.142,-1.431,0.429],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.941,0.109,-1.186,0.672,-0.134,-1.447,0.424],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.942,0.102,-1.234,0.67,-0.125,-1.461,0.418],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.94,0.094,-1.282,0.666,-0.116,-1.474,0.412],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.935,0.085,-1.331,0.659,-0.106,-1.485,0.404],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.928,0.076,-1.382,0.649,-0.095,-1.495,0.395],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.918,0.065,-1.434,0.637,-0.083,-1.504,0.386],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.905,0.053,-1.487,0.622,-0.07,-1.511,0.375],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.889,0.04,-1.541,0.604,-0.057,-1.517,0.363],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.871,0.027,-1.596,0.585,-0.043,-1.522,0.35],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.854,0.014,-1.651,0.566,-0.03,-1.527,0.338],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.836,0.001,-1.706,0.546,-0.016,-1.532,0.325],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.818,-0.012,-1.761,0.527,-0.002,-1.536,0.312],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.801,-0.026,-1.816,0.508,0.012,-1.541,0.3],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.783,-0.039,-1.871,0.488,0.026,-1.546,0.287],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.766,-0.052,-1.926,0.469,0.04,-1.551,0.274],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.748,-0.065,-1.981,0.45,0.053,-1.556,0.262],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.731,-0.078,-2.036,0.43,0.067,-1.561,0.249],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.713,-0.092,-2.091,0.411,0.081,-1.566,0.237],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.697,-0.104,-2.142,0.393,0.094,-1.57,0.225],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.684,-0.114,-2.183,0.379,0.104,-1.574,0.216],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.674,-0.121,-2.215,0.368,0.112,-1.577,0.208],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.666,-0.127,-2.238,0.36,0.118,-1.579,0.203],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.662,-0.13,-2.252,0.355,0.121,-1.58,0.2],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.66,-0.131,-2.256,0.353,0.122,-1.581,0.199],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.66,-0.131,-2.256,0.353,0.122,-1.581,0.199],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.659,-0.131,-2.254,0.352,0.122,-1.579,0.198],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.655,-0.132,-2.247,0.348,0.122,-1.574,0.198],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.647,-0.132,-2.236,0.342,0.121,-1.567,0.197],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.637,-0.132,-2.221,0.334,0.12,-1.556,0.196],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.625,-0.133,-2.201,0.323,0.119,-1.542,0.194],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.609,-0.134,-2.177,0.309,0.118,-1.525,0.192],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.591,-0.135,-2.149,0.294,0.116,-1.505,0.189],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.57,-0.136,-2.117,0.276,0.115,-1.483,0.186],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.547,-0.137,-2.081,0.256,0.113,-1.458,0.183],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.521,-0.138,-2.041,0.234,0.111,-1.43,0.18],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.493,-0.139,-1.997,0.209,0.108,-1.399,0.176],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.462,-0.141,-1.95,0.183,0.106,-1.366,0.172],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.43,-0.142,-1.9,0.156,0.103,-1.331,0.167],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.396,-0.144,-1.847,0.126,0.1,-1.294,0.163],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.359,-0.146,-1.791,0.095,0.097,-1.255,0.158],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.321,-0.147,-1.733,0.062,0.094,-1.214,0.153],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.282,-0.149,-1.672,0.028,0.091,-1.171,0.147],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.241,-0.151,-1.608,-0.007,0.087,-1.127,0.142],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.199,-0.153,-1.543,-0.043,0.084,-1.081,0.136],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.156,-0.155,-1.477,-0.08,0.08,-1.035,0.13],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.112,-0.157,-1.409,-0.118,0.076,-0.987,0.124],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.067,-0.159,-1.339,-0.156,0.073,-0.938,0.118],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.022,-0.161,-1.269,-0.195,0.069,-0.889,0.112],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.976,-0.164,-1.199,-0.234,0.065,-0.84,0.106],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.93,-0.166,-1.128,-0.273,0.061,-0.79,0.099],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.884,-0.168,-1.057,-0.313,0.057,-0.741,0.093],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.839,-0.17,-0.987,-0.352,0.053,-0.691,0.087],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.793,-0.172,-0.917,-0.391,0.05,-0.642,0.081],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.749,-0.174,-0.848,-0.429,0.046,-0.594,0.075],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.705,-0.176,-0.78,-0.467,0.042,-0.546,0.069],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.661,-0.178,-0.713,-0.504,0.039,-0.499,0.063],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.619,-0.18,-0.648,-0.54,0.035,-0.454,0.057],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.578,-0.182,-0.585,-0.575,0.032,-0.41,0.051],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.539,-0.184,-0.524,-0.609,0.028,-0.367,0.046],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.501,-0.186,-0.465,-0.642,0.025,-0.326,0.041],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.465,-0.188,-0.409,-0.673,0.022,-0.287,0.036],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.43,-0.189,-0.356,-0.702,0.019,-0.249,0.031],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.398,-0.191,-0.306,-0.73,0.017,-0.214,0.027],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.368,-0.192,-0.259,-0.756,0.014,-0.181,0.023],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.339,-0.193,-0.215,-0.78,0.012,-0.151,0.019],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.314,-0.195,-0.176,-0.802,0.01,-0.123,0.015],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.29,-0.196,-0.14,-0.822,0.008,-0.098,0.012],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.27,-0.197,-0.107,-0.84,0.006,-0.075,0.009],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.251,-0.198,-0.079,-0.856,0.004,-0.056,0.007],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.236,-0.198,-0.055,-0.869,0.003,-0.039,0.005],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.223,-0.199,-0.035,-0.88,0.002,-0.025,0.003],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.213,-0.199,-0.02,-0.889,0.001,-0.014,0.002],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.206,-0.2,-0.009,-0.895,0.0,-0.006,0.001],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.201,-0.2,-0.002,-0.899,0.0,-0.002,0.0],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.2,-0.2,0.0,-0.9,0.0,0.0,0.0]]}


# ---------------------------------------------------------------------------------------------- the players
class Reference:
    WAIT = (0.0, -1.2)
    every_s = 0.04

    def __init__(self, spec, seat, seed=0):
        self.spec = spec
        self.low = spec.get("action_level") == "low"
        act = spec.get("act") if isinstance(spec.get("act"), dict) else {}
        self.lead_s = float(act.get("lead_game_s", 0.42))
        cams = spec.get("cameras") or [{}]
        self.f = float(cams[0].get("focal_px", 0.5 * TILE[1] / math.tan(math.radians(29.0))))
        self.court = Court(spec.get("court") or {})
        self.rng = np.random.default_rng([int(seed), 5])
        self.trk, self.key, self.sent, self.serving, self.moved = None, None, None, None, None
        self.seen_frames = set()
        self.swing_at = None

    def review(self, reply):
        return "reference player: camera-only, scripted", "reference player: same policy"

    # -------------------------------------------------------------- perception
    def look(self, view, k_from=0):
        """The cork's rays in the newest frames (those from step k_from on: the shot under way) added to the track."""
        st, obs = view["state"], view.get("observation") or {}
        cams, steps = obs.get("view_cameras"), obs.get("view_steps")
        if not cams or not steps:
            return
        T = tiles(obs)
        if T is None:
            return
        for col in range(4):
            k = int(steps[col])
            if k in self.seen_frames or k < k_from:
                continue
            self.seen_frames.add(k)
            rays = []
            for row in range(2):
                uv = detect(T[row][col])
                if uv is not None:
                    rays.append(ray(cams[col][row], uv, self.f))
            if rays:
                self.trk.add(k * 0.01, rays)

    # -------------------------------------------------------------- decisions
    def act(self, view):
        st = view["state"]
        k = int(st.get("step", 0))
        t_now = k * 0.01
        robot = st.get("robot") or {}
        me = np.array([robot.get("x", 0.0), robot.get("y", -1.6)])
        serve = st.get("serve") or {}
        point = st.get("point")
        if st.get("you_serve") and serve.get("phase") in ("waiting", "open"):
            return self.serve(st, me, serve, point, t_now)
        if self.low and self.swing_at is not None and t_now >= self.swing_at:
            self.swing_at = None
            return {"type": "plan", "groups": ["arms"], "q": CANNED["q"]}
        if self.serving is not None and self.serving.get("point") == point and not self.serving.get("tossed"):
            if t_now >= self.serving["toss_at"]:
                self.serving["tossed"] = True
                return {"type": "toss", "pos": self.serving["toss"], "height": 0.0}
            return None
        coming = st.get("ball_state") == "coming to you"
        key = (point, st.get("t_since_played") is not None and round(t_now - float(st.get("t_since_played") or 0), 2))
        if coming:
            if self.key != key:
                self.key, self.trk, self.sent = key, Tracker(), None
                self.seen_frames = set()
            if self.sent is not None:
                return None
            k_hit = k - int(round(float(st.get("t_since_played") or 0.0) / 0.01))
            self.look(view, k_hit + 2)
            est = self.trk.state_at(t_now) if self.trk.est and self.trk.est[3] < 0.02 else None
            if DEBUG:
                print(f"[ref] k {k} frames {self.trk.n_frames()} est {None if self.trk.est is None else round(self.trk.est[3], 4)}",
                      file=sys.stderr, flush=True)
            if est is None:
                return None
            out = self.ret(est, me, t_now)
            if DEBUG:
                print(f"[ref] k {k} act {out}", file=sys.stderr, flush=True)
            return out
        if self.sent is not None and self.moved != self.sent and st.get("ball_state") == "going to the opponent":
            self.moved = self.sent
            if not self.low:
                return {"type": "move", "base": list(self.WAIT)}
            return {"type": "walk_to", "goal": list(self.WAIT)}
        return None

    def serve(self, st, me, serve, point, t_now):
        if self.serving is not None and self.serving.get("point") == point:
            if not self.serving.get("tossed") and t_now >= self.serving["toss_at"]:
                self.serving["tossed"] = True
                return {"type": "toss", "pos": self.serving["toss"], "height": 0.0}
            return None
        if serve.get("phase") != "open" and float(serve.get("opens_in_s") or 0) > self.lead_s + 0.2:
            return None
        sv = SERVES["right" if serve.get("court") == "right" else "left"]
        r = sv[int(self.rng.integers(0, len(sv)))]
        pc = np.array([me[0] + r["pos"][0], me[1] + r["pos"][1], r["pos"][2]])
        toss = (pc + np.array(r["toss_rel"])).round(4).tolist()
        self.serving = {"point": point, "toss": toss, "tossed": False,
                        "toss_at": t_now + max(0.0, float(serve.get("opens_in_s") or 0) - self.lead_s) + r["toss_after_s"]}
        if self.low:                                  # the canned forehand now, the toss timed for its contact
            c = CANNED
            pc = np.array([me[0] + c["rel"][0], me[1] + c["rel"][1], c["rel"][2]])
            t_fall = fall_time(pc[2] + 0.35, pc[2])
            self.serving.update(toss=(pc + np.array([0.0, 0.0, 0.35])).round(4).tolist(),
                                toss_at=t_now + max(0.0, float(serve.get("opens_in_s") or 0)) + c["contact_step"] * 0.01
                                - t_fall)
            self.swing_at = t_now + max(0.0, float(serve.get("opens_in_s") or 0))
            return None
        return {"type": "act", "t": r["t"], "pos": pc.round(4).tolist(), "normal": r["normal"], "vel": r["vel"],
                "base": [round(float(me[0]), 4), round(float(me[1]), 4)]}

    def ret(self, est, me, t_now):
        p, v = est
        c = self.court
        best = None
        zr = (1.0, 1.2) if self.low else (0.45, 1.6)     # the canned forehand meets it at 1.1 m
        lead = CANNED["contact_step"] * 0.01 if self.low else self.lead_s + 0.3
        for t, q, qv in path(p, v):
            if t < lead or q[1] > -0.3 or not zr[0] <= q[2] <= zr[1]:
                continue
            walk = float(np.hypot(q[0] - 0.45 - me[0], q[1] - 0.25 - me[1]))
            if walk / 0.5 + 0.3 > t:
                continue
            best = (t, q, qv)
            break
        if best is None:
            return None
        t, q, qv = best
        side = 1.0 if self.rng.uniform() < 0.5 else -1.0
        aims = [(side * 0.6 * c.X, 0.8 * c.Y), (-side * 0.6 * c.X, 0.8 * c.Y), (0.0, 0.7 * c.Y)]
        for aim in aims:
            sols = solve_launch(q, np.array(aim), (45, 35, 55, 25, 60), vmax=14.0, net_top=c.NET_TOP)
            if not sols:
                continue
            n, vel = contact_solve(qv, sols[0][2])
            if np.linalg.norm(vel) > 8.0:
                continue
            self.sent = (round(t_now, 2), round(float(t), 2))
            if self.low:                                  # walk so that the canned forehand meets it, swing in time
                self.swing_at = t_now + max(0.0, float(t) - CANNED["contact_step"] * 0.01)
                return {"type": "walk_to", "goal": [float(q[0] - CANNED["rel"][0]), float(q[1] - CANNED["rel"][1])]}
            return {"type": "act", "t": round(float(t - self.lead_s), 3), "pos": q.round(4).tolist(),
                    "normal": n.round(5).tolist(), "vel": vel.round(4).tolist()}
        return None


class Idle:
    def __init__(self, spec, seat, seed=0):
        pass

    def act(self, view):
        return None

    def review(self, reply):
        return "idle", "idle"
