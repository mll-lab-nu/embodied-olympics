"""badminton_g1's built-in players (the same action interface as a model's program; core/client.py plays them over
HTTP). This file runs in the player's container as the task's oracle: numpy and pillow, nothing of the simulator (the
flight, the launch solver and the impact's inverse below are the documented ones of `game spec`).

  Reference  camera-only: finds the orange cork in both head cameras' images, fits the rays of every sighting since
             the shot was played under the flight model (Tracker), and when the fit holds (or late) chooses the first
             contact on the predicted flight its robot can meet (height 0.8-1.6 m, near its side of the court, at least
             the act's lead plus the stroke's wind-up ahead), the aim (deep, away from the middle; short when the
             other robot stands back), the racket state from the impact law (contact.solve: no slip) and sends one act
             (the platform picks the stance); it serves high and deep from a forehand contact beside it (the act, then
             the toss timed for it), and walks back to the middle after each shot. At the joint layer (nothing given: no
             walking policy) it stands where it is placed on a stiff whole-body hold of its own (STAND_KP / STAND_KD on
             the legs) and plays canned joint swings when the shuttle passes its canned contact point (it is the low
             tasks' smoke oracle, not a strong player: it never walks and never gets up).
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
        self.SPOT = {True: tuple(c.get("serve_spot_right_court_xy") or (0.268, -1.6)),     # /spec court: the pelvis
                     False: tuple(c.get("serve_spot_left_court_xy") or (-0.768, -1.6))}    # before a serve (own frame)


SHUTTLE_DT = 0.001                             # s: the shuttle's integration step (court.py SHUTTLE_DT)


CANNED_CONTACT_ROW = None                      # (set below CANNED) the canned rows' contact row: contact_step - start_rel_steps


def toss_steps(z0, h, z1, dt=SHUTTLE_DT) -> int:
    """Control steps (10 ms) from a toss's effect (the shuttle at height z0, rising h) until it is back down at z1
    (the world's toss: launched at the effect step with the upward speed of court.toss_vz(h); 1 ms drag steps)."""
    v_term = math.sqrt(GRAV / K_DRAG)
    vz = v_term * math.sqrt(math.expm1(2.0 * GRAV * float(h) / v_term ** 2))
    z, n = float(z0), 0
    while (vz > 0 or z > z1) and n < 5000:
        vz -= (GRAV + K_DRAG * abs(vz) * vz) * dt
        z += vz * dt
        n += 1
    return int(round(n * dt / 0.01))


def canned_rows(k_now, k_contact, row=None):
    """The canned forehand's arm rows for a plan sent at step k_now (row 0 takes effect at k_now + 1) so that its
    contact row (`row`, default CANNED_CONTACT_ROW) lands at step k_contact: hold rows of its first row before it, or
    its first rows cut when late (None: too late by more than half the stroke, or longer than a plan)."""
    q = CANNED["q"]
    row = CANNED_CONTACT_ROW if row is None else int(row)
    lead = k_contact - row - (k_now + 1)
    if lead >= 0:
        rows = [q[0]] * lead + q
        return rows if len(rows) <= 300 else None
    return q[-lead:] if -lead < row // 2 else None


def fall_time(z0, z1, dt=SHUTTLE_DT):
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
    """[frame][camera] tiles of an observation's image: the request views (2 rows = the cameras x N columns = the
    frames, oldest left) or the every-step camera's one frame (1 row: the cameras side by side)."""
    from PIL import Image
    if not obs.get("image_png_b64"):
        return None
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))
    h, w = TILE[1], TILE[0]
    rows, cols = img.shape[0] // h, img.shape[1] // w
    if rows == 1:                                       # one frame, its cameras left to right
        return [[img[0:h, c * w:(c + 1) * w] for c in range(cols)]]
    return [[img[r * h:(r + 1) * h, c * w:(c + 1) * w] for r in range(rows)] for c in range(cols)]


# serves a G1 delivered legally from its spot with its feet still (the feasibility gate's serve sets, diag/gate.py):
# the act relative to the pelvis, the toss above the contact, the toss's time after the act takes effect
SERVES = {"0.35": {"right": [{"t": 0.9, "pos": [0.65, 0.25, 1.1], "normal": [-0.1806, 0.3706, 0.9111], "vel": [-1.5523, 3.1847, 5.3071], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.65, 0.25, 1.1], "normal": [-0.1303, 0.3788, 0.9163], "vel": [-0.9914, 2.8827, 4.4507], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}], "left": [{"t": 0.9, "pos": [0.7, 0.1, 1.02], "normal": [0.0511, 0.404, 0.9133], "vel": [0.4162, 3.2912, 4.9166], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [0.1195, 0.5577, 0.8214], "vel": [0.8061, 3.7621, 3.0183], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}, "0.4": {"right": [{"t": 0.9, "pos": [0.65, 0.25, 1.1], "normal": [-0.1892, 0.3742, 0.9079], "vel": [-1.7633, 3.4878, 5.9399], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [-0.2865, 0.6923, 0.6623], "vel": [-2.1123, 5.1044, 2.3601], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}], "left": [{"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [0.0313, 0.4201, 0.9069], "vel": [0.2993, 4.0131, 6.1409], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [0.0956, 0.4128, 0.9058], "vel": [0.9426, 4.0704, 6.4074], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}, "0.45": {"right": [{"t": 0.9, "pos": [0.75, 0.0, 0.95], "normal": [-0.2512, 0.7196, 0.6474], "vel": [-2.0521, 5.8771, 2.7648], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 0.95], "normal": [-0.1717, 0.5787, 0.7972], "vel": [-1.5027, 5.0639, 4.4529], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}], "left": [{"t": 0.9, "pos": [0.75, 0.0, 0.95], "normal": [0.0153, 0.4321, 0.9017], "vel": [0.1695, 4.7928, 7.4772], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.65, 0.25, 0.95], "normal": [0.0267, 0.4201, 0.9071], "vel": [0.2538, 3.9957, 6.1053], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}, "0.5": {"right": [{"t": 0.9, "pos": [0.75, 0.0, 1.1], "normal": [-0.198, 0.5837, 0.7875], "vel": [-1.9597, 5.776, 5.2701], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 0.95], "normal": [-0.2245, 0.7313, 0.6441], "vel": [-1.8785, 6.118, 2.8657], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}], "left": [{"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [0.0788, 0.4874, 0.8696], "vel": [0.8106, 5.0155, 6.4265], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}, {"t": 0.9, "pos": [0.75, 0.0, 1.02], "normal": [0.1053, 0.4834, 0.869], "vel": [1.0979, 5.0399, 6.5372], "toss_rel": [0.0, 0.0, 0.35], "toss_after_s": 0.63}]}}     # per court scale (diag/gate.py serves, forehand spots): the deepest legal ones


# the joint layer's canned forehand (diag/canned.py: planned once by the platform's act on a robot standing at its
# spot; the arms' 14 joints per 10 ms row from start_rel_steps after it is sent, the head at the pelvis + rel at
# contact_step): the low tasks' smoke oracle swings it for its serve and its returns
CANNED = {"rel":[0.7,0.1,1.1],"start_rel_steps":5,"contact_step":80,"q":[[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.201,-0.2,-0.0,-0.899,-0.0,-0.001,0.0],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.205,-0.199,-0.001,-0.895,-0.001,-0.003,0.002],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.211,-0.197,-0.002,-0.89,-0.002,-0.008,0.004],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.22,-0.195,-0.003,-0.882,-0.004,-0.013,0.006],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.23,-0.192,-0.004,-0.872,-0.005,-0.02,0.01],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.243,-0.189,-0.006,-0.86,-0.008,-0.029,0.014],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.258,-0.185,-0.008,-0.846,-0.01,-0.039,0.018],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.275,-0.181,-0.011,-0.83,-0.013,-0.051,0.023],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.294,-0.176,-0.014,-0.812,-0.016,-0.064,0.029],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.315,-0.17,-0.018,-0.793,-0.02,-0.078,0.036],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.338,-0.165,-0.022,-0.772,-0.024,-0.093,0.042],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.362,-0.159,-0.027,-0.75,-0.028,-0.11,0.05],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.388,-0.152,-0.032,-0.726,-0.032,-0.128,0.058],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.415,-0.145,-0.037,-0.7,-0.037,-0.147,0.066],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.444,-0.138,-0.043,-0.674,-0.042,-0.167,0.075],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.474,-0.131,-0.05,-0.646,-0.046,-0.188,0.084],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.505,-0.123,-0.057,-0.617,-0.052,-0.21,0.093],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.538,-0.115,-0.064,-0.586,-0.057,-0.232,0.103],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.572,-0.107,-0.072,-0.555,-0.062,-0.256,0.113],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.606,-0.098,-0.081,-0.523,-0.068,-0.281,0.123],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.642,-0.09,-0.09,-0.49,-0.073,-0.306,0.134],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.679,-0.081,-0.1,-0.456,-0.079,-0.332,0.145],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.716,-0.072,-0.111,-0.422,-0.084,-0.359,0.156],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.754,-0.063,-0.122,-0.386,-0.09,-0.386,0.167],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.793,-0.054,-0.134,-0.351,-0.096,-0.414,0.178],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.832,-0.045,-0.146,-0.314,-0.101,-0.442,0.19],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.872,-0.036,-0.159,-0.278,-0.107,-0.472,0.201],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.912,-0.026,-0.173,-0.241,-0.113,-0.501,0.212],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.953,-0.017,-0.188,-0.204,-0.118,-0.531,0.224],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.994,-0.008,-0.203,-0.166,-0.124,-0.561,0.235],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.035,0.001,-0.218,-0.128,-0.129,-0.591,0.247],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.076,0.01,-0.235,-0.091,-0.134,-0.622,0.258],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.116,0.019,-0.252,-0.054,-0.139,-0.653,0.27],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.157,0.027,-0.271,-0.016,-0.144,-0.684,0.281],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.198,0.036,-0.29,0.021,-0.149,-0.716,0.292],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.238,0.044,-0.309,0.058,-0.154,-0.747,0.302],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.279,0.052,-0.33,0.095,-0.158,-0.778,0.313],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.318,0.06,-0.351,0.131,-0.162,-0.809,0.324],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.358,0.068,-0.373,0.166,-0.166,-0.841,0.334],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.396,0.075,-0.396,0.201,-0.17,-0.872,0.344],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.434,0.082,-0.42,0.236,-0.173,-0.903,0.353],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.471,0.089,-0.444,0.269,-0.176,-0.934,0.362],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.508,0.095,-0.47,0.302,-0.179,-0.964,0.371],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.543,0.101,-0.496,0.334,-0.181,-0.994,0.379],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.578,0.107,-0.524,0.365,-0.183,-1.024,0.387],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.611,0.112,-0.552,0.395,-0.184,-1.053,0.395],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.644,0.117,-0.581,0.424,-0.186,-1.082,0.402],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.675,0.121,-0.611,0.452,-0.186,-1.111,0.408],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.705,0.125,-0.642,0.478,-0.187,-1.139,0.414],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.733,0.128,-0.675,0.503,-0.186,-1.166,0.419],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.76,0.13,-0.708,0.527,-0.186,-1.193,0.424],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.786,0.132,-0.742,0.549,-0.185,-1.219,0.428],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.81,0.134,-0.777,0.569,-0.183,-1.244,0.432],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.832,0.134,-0.813,0.588,-0.181,-1.269,0.435],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.852,0.134,-0.85,0.605,-0.178,-1.292,0.437],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.87,0.134,-0.888,0.621,-0.175,-1.315,0.438],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.887,0.133,-0.928,0.634,-0.171,-1.337,0.438],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.902,0.131,-0.968,0.646,-0.166,-1.358,0.438],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.914,0.128,-1.009,0.655,-0.161,-1.378,0.437],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.924,0.124,-1.052,0.663,-0.155,-1.397,0.435],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.932,0.12,-1.096,0.668,-0.149,-1.414,0.432],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.938,0.115,-1.14,0.671,-0.142,-1.431,0.429],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.941,0.109,-1.186,0.672,-0.134,-1.447,0.424],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.942,0.102,-1.234,0.67,-0.125,-1.461,0.418],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.94,0.094,-1.282,0.666,-0.116,-1.474,0.412],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.935,0.085,-1.331,0.659,-0.106,-1.485,0.404],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.928,0.076,-1.382,0.649,-0.095,-1.495,0.395],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.918,0.065,-1.434,0.637,-0.083,-1.504,0.386],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.905,0.053,-1.487,0.622,-0.07,-1.511,0.375],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.889,0.04,-1.541,0.604,-0.057,-1.517,0.363],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.871,0.027,-1.596,0.585,-0.043,-1.522,0.35],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.854,0.014,-1.651,0.566,-0.03,-1.527,0.338],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.836,0.001,-1.706,0.546,-0.016,-1.532,0.325],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.818,-0.012,-1.761,0.527,-0.002,-1.536,0.312],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.801,-0.026,-1.816,0.508,0.012,-1.541,0.3],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.783,-0.039,-1.871,0.488,0.026,-1.546,0.287],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.766,-0.052,-1.926,0.469,0.04,-1.551,0.274],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.748,-0.065,-1.981,0.45,0.053,-1.556,0.262],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.731,-0.078,-2.036,0.43,0.067,-1.561,0.249],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.713,-0.092,-2.091,0.411,0.081,-1.566,0.237],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.697,-0.104,-2.142,0.393,0.094,-1.57,0.225],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.684,-0.114,-2.183,0.379,0.104,-1.574,0.216],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.674,-0.121,-2.215,0.368,0.112,-1.577,0.208],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.666,-0.127,-2.238,0.36,0.118,-1.579,0.203],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.662,-0.13,-2.252,0.355,0.121,-1.58,0.2],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.66,-0.131,-2.256,0.353,0.122,-1.581,0.199],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.66,-0.131,-2.256,0.353,0.122,-1.581,0.199],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.659,-0.131,-2.254,0.352,0.122,-1.579,0.198],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.655,-0.132,-2.247,0.348,0.122,-1.574,0.198],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.647,-0.132,-2.236,0.342,0.121,-1.567,0.197],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.637,-0.132,-2.221,0.334,0.12,-1.556,0.196],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.625,-0.133,-2.201,0.323,0.119,-1.542,0.194],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.609,-0.134,-2.177,0.309,0.118,-1.525,0.192],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.591,-0.135,-2.149,0.294,0.116,-1.505,0.189],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.57,-0.136,-2.117,0.276,0.115,-1.483,0.186],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.547,-0.137,-2.081,0.256,0.113,-1.458,0.183],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.521,-0.138,-2.041,0.234,0.111,-1.43,0.18],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.493,-0.139,-1.997,0.209,0.108,-1.399,0.176],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.462,-0.141,-1.95,0.183,0.106,-1.366,0.172],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.43,-0.142,-1.9,0.156,0.103,-1.331,0.167],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.396,-0.144,-1.847,0.126,0.1,-1.294,0.163],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.359,-0.146,-1.791,0.095,0.097,-1.255,0.158],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.321,-0.147,-1.733,0.062,0.094,-1.214,0.153],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.282,-0.149,-1.672,0.028,0.091,-1.171,0.147],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.241,-0.151,-1.608,-0.007,0.087,-1.127,0.142],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.199,-0.153,-1.543,-0.043,0.084,-1.081,0.136],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.156,-0.155,-1.477,-0.08,0.08,-1.035,0.13],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.112,-0.157,-1.409,-0.118,0.076,-0.987,0.124],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.067,-0.159,-1.339,-0.156,0.073,-0.938,0.118],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,1.022,-0.161,-1.269,-0.195,0.069,-0.889,0.112],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.976,-0.164,-1.199,-0.234,0.065,-0.84,0.106],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.93,-0.166,-1.128,-0.273,0.061,-0.79,0.099],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.884,-0.168,-1.057,-0.313,0.057,-0.741,0.093],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.839,-0.17,-0.987,-0.352,0.053,-0.691,0.087],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.793,-0.172,-0.917,-0.391,0.05,-0.642,0.081],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.749,-0.174,-0.848,-0.429,0.046,-0.594,0.075],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.705,-0.176,-0.78,-0.467,0.042,-0.546,0.069],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.661,-0.178,-0.713,-0.504,0.039,-0.499,0.063],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.619,-0.18,-0.648,-0.54,0.035,-0.454,0.057],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.578,-0.182,-0.585,-0.575,0.032,-0.41,0.051],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.539,-0.184,-0.524,-0.609,0.028,-0.367,0.046],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.501,-0.186,-0.465,-0.642,0.025,-0.326,0.041],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.465,-0.188,-0.409,-0.673,0.022,-0.287,0.036],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.43,-0.189,-0.356,-0.702,0.019,-0.249,0.031],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.398,-0.191,-0.306,-0.73,0.017,-0.214,0.027],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.368,-0.192,-0.259,-0.756,0.014,-0.181,0.023],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.339,-0.193,-0.215,-0.78,0.012,-0.151,0.019],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.314,-0.195,-0.176,-0.802,0.01,-0.123,0.015],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.29,-0.196,-0.14,-0.822,0.008,-0.098,0.012],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.27,-0.197,-0.107,-0.84,0.006,-0.075,0.009],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.251,-0.198,-0.079,-0.856,0.004,-0.056,0.007],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.236,-0.198,-0.055,-0.869,0.003,-0.039,0.005],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.223,-0.199,-0.035,-0.88,0.002,-0.025,0.003],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.213,-0.199,-0.02,-0.889,0.001,-0.014,0.002],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.206,-0.2,-0.009,-0.895,0.0,-0.006,0.001],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.201,-0.2,-0.002,-0.899,0.0,-0.002,0.0],[0.2,0.2,0.0,1.28,0.0,0.0,0.0,0.2,-0.2,0.0,-0.9,0.0,0.0,0.0]]}
# where the canned rows really put the head (BMX1 10-31, review-notes/screening/bmx1_1030_data/kit/g1canned_cal.py:
# a standing G1, the rows from the step after the plan is sent): at row 77 the head is at the pelvis + HIT_REL, moving
# up and forward at about 3.5 m/s (the platform planned contact_step - start_rel_steps = 75; the servo lags 2 steps)
CANNED_CONTACT_ROW = 77
HIT_REL = (0.726, -0.027, 1.096)
# the head relative to the state's pelvis (x, y) at rows 74-78 (the face turns from right to left of straight ahead
# through them: a serve from the right court meets the shuttle at row 78, sending it cross-court; from the left court
# at row 75; both below the service height, 1.15 m)
HIT_TABLE = {74: (0.733, -0.147, 0.990), 75: (0.736, -0.108, 1.025), 76: (0.733, -0.068, 1.061),
             77: (0.726, -0.027, 1.097), 78: (0.713, 0.012, 1.133)}
SERVE_ROW = {"right": 78, "left": 75}


# the right arm's reach from a standing G1's pelvis (diag/reachtab.py: the platform's IK screen, the body cleared): per
# offset (right, forward, height; index r * len(fwd) * len(z) + f * len(z) + z) a bit per face normal (elevation e above
# the horizontal x azimuth a from straight ahead, bit e * len(az) + a) the racket head can take there
REACH_TAB = {"right": [-0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6, 0.75], "fwd": [-0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6], "z": [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9], "elev": [0, 15, 30, 45, 60, 75], "az": [-45, -22.5, 0, 22.5, 45],
             "bits": [35942, 36801639, 573607011, 1047632995, 1073192167, 971980263, 17707238, 0, 1150191, 2196546, 137399526, 1117351, 1038563559, 835664367, 17725639, 0, 1153519, 102997196, 203561152, 131072, 827208134, 26112463, 815303, 0, 3391486, 240631180, 134330368, 176164868, 831287684, 17592718, 549774, 4, 41418748, 520090520, 1073701640, 1070473992, 831283980, 17326860, 17164, 0, 41336728, 1073740696, 1073640216, 1066165016, 831283976, 541464, 536, 0, 7844112, 1073738512, 1073636120, 1070359320, 822624792, 16912, 16, 0, 1126, 33889, 32, 0, 1072925729, 837795043, 26165223, 25155, 35946, 33856, 0, 0, 0, 30375143, 948719, 25091, 0, 0, 0, 0, 0, 815559, 816111, 17311, 3186668, 1083464, 0, 0, 0, 549791, 25487, 798, 7864284, 239054608, 4194304, 0, 16920, 541468, 17180, 536, 117425048, 1073738520, 1073668880, 1065894416, 822624792, 16920, 536, 0, 83885840, 1073738512, 1070359056, 1065894416, 17318416, 528, 16, 0, 33, 0, 0, 0, 0, 32505059, 1015803, 25443, 10, 0, 0, 0, 0, 945635, 950247, 29307, 1455, 0, 0, 0, 0, 29667, 31727, 17407, 129008, 0, 0, 0, 0, 927, 17407, 799, 7602104, 113152, 0, 0, 0, 540, 799, 28, 33554328, 805163520, 234356736, 905969664, 16, 536, 536, 0, 234880816, 1073734160, 1073234448, 1065894416, 16, 16, 16, 0, 1, 0, 0, 0, 0, 33554338, 1048575, 31737, 135, 0, 0, 0, 0, 423588, 491519, 15339, 0, 0, 0, 0, 0, 1018, 32767, 1023, 8514, 0, 0, 0, 0, 31, 1023, 639, 6766440, 1024, 0, 0, 0, 31, 575, 31, 33554192, 905823232, 32538624, 0, 0, 17, 17, 0, 167771680, 1073725952, 1059340288, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 16777116, 524287, 16248, 523, 0, 0, 0, 0, 262032, 262143, 8191, 16776, 0, 0, 0, 0, 2044, 16383, 2047, 938816, 0, 0, 0, 0, 255, 2047, 127, 30375521, 919584, 0, 0, 0, 39, 127, 7, 33553952, 670925824, 1039369216, 101711872, 0, 35, 35, 0, 436206657, 1073734656, 1060143104, 772800512, 1, 1, 1, 0, 17164, 0, 0, 33554432, 1073480208, 251658236, 3670012, 7576, 8348, 520, 0, 0, 0, 7864282, 245759, 3582, 815830, 256, 0, 0, 0, 105980, 106495, 1279, 25721571, 128, 0, 0, 0, 36094, 3327, 111, 30375141, 940447841, 4261888, 0, 33793, 33895, 1127, 35, 300941280, 1073710112, 1073185824, 1047561248, 101744643, 1059, 35, 0, 300940385, 1073726528, 1060209664, 34603009, 33588257, 33, 1, 0, 533020, 512, 67125264, 1065894416, 1065318172, 251133916, 3391452, 0, 17040030, 17152, 0, 411058176, 238231888, 108511230, 1293822, 1160, 25981907, 17326464, 270336, 134217728, 101726318, 3382783, 105983, 1132, 26115047, 435122371, 134680578, 203492354, 103877831, 1154287, 36079, 38, 30375907, 1038060641, 1073187937, 1047628833, 238062695, 1084519, 1127, 0, 569343203, 1073716321, 1072925729, 1047626787, 101747811, 33891, 35, 0, 32447585, 1073716321, 1072925795, 1047627875, 101745699, 1057, 0, 0, 549660, 831284124, 1068266140, 1073701788, 1073740572, 251117468, 104856, 0, 17580956, 831152918, 663249300, 1056420300, 1073200606, 108248542, 1154508, 0, 25981902, 969832644, 1070544964, 1073199368, 519290350, 104046062, 101614, 0, 26114503, 1039087943, 1073716323, 1056148679, 242457839, 36805871, 36070, 0, 30308551, 1072643303, 1073192167, 1047764199, 510762215, 1150055, 1123, 0, 30349411, 1073716451, 1073192035, 1056148579, 238128227, 33891, 0, 0, 0, 1038322785, 1072925795, 1043434595, 34636835, 33, 0, 0]}


def reach_cells(n):
    """The table's offsets [(right, forward, height)] where the face n (either side, towards the net) is reachable,
    within half a grid step of the table's normals."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    if n[1] < 0:
        n = -n
    el = math.degrees(math.asin(max(-1.0, min(1.0, n[2]))))
    az = math.degrees(math.atan2(n[0], n[1]))
    T = REACH_TAB
    ie = min(range(len(T["elev"])), key=lambda i: abs(T["elev"][i] - el))
    ia = min(range(len(T["az"])), key=lambda i: abs(T["az"][i] - az))
    if abs(T["elev"][ie] - el) > 9.0 or abs(T["az"][ia] - az) > 13.0:
        return []
    bit = 1 << (ie * len(T["az"]) + ia)
    out, nf, nz = [], len(T["fwd"]), len(T["z"])
    for i, r in enumerate(T["right"]):
        for j, f in enumerate(T["fwd"]):
            for k, z in enumerate(T["z"]):
                if T["bits"][i * nf * nz + j * nz + k] & bit:
                    out.append((r, f, z))
    return out


# the joint layer's stand (nothing given): every joint held at where the robot was placed, the legs stiff enough that
# the G1 stands on its feet as a rigid body (with Unitree's deployment PD alone, kp 100-150 / 40 at the ankles, it
# sinks and falls in about 1.5 s); no balance feedback: enough for a smoke oracle that never walks
STAND_KP, STAND_KD = 300.0, 6.0
LEGS, WAIST, ARMS = 12, 3, 14


def stand_plan(joints, upper_kp=None, upper_kd=None):
    """One row holding every joint where it is (robot.joints: the 29 in Unitree's order), the legs at STAND_KP / KD and
    the waist and arms at the given gains (default: the platform's)."""
    q = [round(float(x), 5) for x in joints]
    kp = [STAND_KP] * LEGS + list(upper_kp or [])
    kd = [STAND_KD] * LEGS + list(upper_kd or [])
    out = {"type": "plan", "groups": ["legs", "waist", "arms"], "q": [q]}
    if len(kp) == LEGS + WAIST + ARMS:
        out.update(kp=kp, kd=kd)
    else:
        out.update(groups=["legs"], q=[q[:LEGS]], kp=STAND_KP, kd=STAND_KD)
    return out


# ---------------------------------------------------------------------------------------------- the players
class Reference:
    WAIT = (0.0, -1.2)
    every_s = 0.04
    HEAD_MAX = 8.0                  # m/s: the fastest head it asks for (the G1's clean strokes: 3-7 m/s)
    WALK_V = (0.38, 0.7)            # m/s: the walk sideways, forward / back (spec robot)
    WALK_T = 0.5                    # s: to get going and to stop
    LOOKS, RELOOK_S = 3, 0.12       # acts per shot (each replaces the stroke under way), seconds between them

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
        self.acts = []
        self.seen_frames = set()
        self.swing_at = None
        self.placed = None                          # the joint layer: the placements its stand answered
        if self.low:                                # its canned strokes are scheduled to the step (canned_rows): a
            self.every_s = 0.02                     # tighter loop leaves more of the toss's slack
        self.swung = None                           # (point, contact step) of the stroke already sent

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
        for col in range(min(len(T), len(steps), len(cams))):
            k = int(steps[col])
            if k in self.seen_frames or k < k_from:
                continue
            self.seen_frames.add(k)
            rays = []
            for row in range(min(len(T[col]), len(cams[col]))):
                uv = detect(T[col][row])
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
        if self.low:                                # nothing given: its own stand after every placement
            jl = robot.get("joint_layer") or st.get("joint_layer") or {}
            if jl.get("placed") is not None and jl.get("placed") != self.placed and not jl.get("down"):
                self.placed = jl.get("placed")
                return stand_plan(robot.get("joints") or [])
        if st.get("you_serve") and serve.get("phase") in ("waiting", "open"):
            return self.serve(st, me, serve, point, t_now)
        if self.low and self.serving is not None and self.serving.get("point") == point and \
                self.serving.get("tossed") and serve.get("tossed_at_step") is not None and not self.serving.get("swung"):
            self.serving["swung"] = True               # the serve's stroke, scheduled to the toss's effect step
            rows = canned_rows(k, int(serve["tossed_at_step"]) + self.serving["toss_steps"], self.serving.get("row"))
            if rows is not None:
                return {"type": "plan", "groups": ["arms"], "q": rows}
        if self.serving is not None and self.serving.get("point") == point and not self.serving.get("tossed"):
            if t_now >= self.serving["toss_at"]:
                self.serving["tossed"] = True
                return {"type": "toss", "pos": self.serving["toss"], "height": self.serving.get("height", 0.0)}
            return None
        coming = st.get("ball_state") == "coming to you"
        key = (point, st.get("t_since_played") is not None and round(t_now - float(st.get("t_since_played") or 0), 2))
        if coming:
            if self.key != key:
                self.key, self.trk, self.sent, self.acts, self.swung = key, Tracker(), None, [], None
                self.seen_frames = set()
            if self.sent is not None and (len(self.acts) >= self.LOOKS or t_now < self.acts[-1] + self.RELOOK_S or
                                          t_now > self.sent[1] - self.lead_s - 0.12):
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
        return None

    def serve(self, st, me, serve, point, t_now):
        if self.serving is not None and self.serving.get("point") == point:
            if not self.serving.get("tossed") and t_now >= self.serving["toss_at"]:
                self.serving["tossed"] = True
                return {"type": "toss", "pos": self.serving["toss"], "height": self.serving.get("height", 0.0)}
            return None
        if not self.low and (serve.get("phase") != "open" or float(serve.get("deadline_in_s") or 3.0) > 2.6):
            return None                                 # the robot settled: 0.4 s after the serve opens
        if self.low and serve.get("phase") != "open" and float(serve.get("opens_in_s") or 0) > self.lead_s + 0.2:
            return None
        table = SERVES[min(SERVES, key=lambda x: abs(float(x) - self.court.scale))]
        sv = table["right" if serve.get("court") == "right" else "left"]
        r = sv[int(self.rng.integers(0, len(sv)))]
        pc = np.array([me[0] + r["pos"][0], me[1] + r["pos"][1], r["pos"][2]])
        toss = (pc + np.array(r["toss_rel"])).round(4).tolist()
        self.serving = {"point": point, "toss": toss, "tossed": False,
                        "toss_at": t_now + max(0.0, float(serve.get("opens_in_s") or 0) - self.lead_s) + r["toss_after_s"]}
        if self.low:                                  # the toss first (high: its fall leaves time for the stroke's
            c = CANNED                                # wind-up), then the canned forehand scheduled to its effect step
            row = SERVE_ROW["right" if serve.get("court") == "right" else "left"]
            rel = HIT_TABLE[row]
            pc = np.array([me[0] + rel[0], me[1] + rel[1], rel[2]])
            z0, h = min(1.8, pc[2] + 0.7), 0.5
            self.serving.update(toss=[round(float(pc[0]), 4), round(float(pc[1]), 4), round(z0, 4)], height=h,
                                toss_steps=toss_steps(z0, h, pc[2]), swung=False, row=row,
                                toss_at=t_now + max(0.0, float(serve.get("opens_in_s") or 0)) + 0.05)
            return None
        return {"type": "act", "t": r["t"], "pos": pc.round(4).tolist(), "normal": r["normal"], "vel": r["vel"],
                "base": [round(float(me[0]), 4), round(float(me[1]), 4)]}

    def ret(self, est, me, t_now):
        """A return from the fitted flight: contacts every 10 ms (0.5-1.9 m high, after the act's lead and the swing's
        wind-up) x aims (deep corners away from the middle, then the middle) x launch angles -> the racket state
        (contact.solve) -> a stance from the reach table where that face is reachable at that height (the pelvis
        `base` the act names), the one the robot walks to soonest; the first contact it walks to in time."""
        p, v = est
        c = self.court
        if self.low:
            return self.ret_low(p, v, me, t_now)
        side = 1.0 if self.rng.uniform() < 0.5 else -1.0
        aims = [(side * 0.6 * c.X, 0.8 * c.Y), (-side * 0.6 * c.X, 0.8 * c.Y), (0.0, 0.7 * c.Y), (0.0, 0.5 * c.Y),
                (side * 0.6 * c.X, 0.45 * c.Y), (-side * 0.6 * c.X, 0.45 * c.Y)]
        for t, q, qv in path(p, v):
            if t < self.lead_s + 0.17 or q[1] > -0.3 or not 0.45 <= q[2] <= 1.95:
                continue
            best = None
            for aim in aims:
                for th, sp, vout in solve_launch(q, np.array(aim), (45, 35, 55, 25, 60, 15, 5, 65), vmax=15.0,
                                                 net_top=c.NET_TOP):
                    n, vel = contact_solve(qv, vout)
                    if np.linalg.norm(vel) > self.HEAD_MAX:
                        continue
                    for r, f, z in reach_cells(n):
                        if abs(z - q[2]) > 0.1:
                            continue
                        base = np.array([q[0] - r, q[1] - f])
                        if not (abs(base[0]) <= 1.5 and -3.4 <= base[1] <= -0.4):
                            continue
                        d = base - me
                        walk = math.hypot(d[0] / self.WALK_V[0], d[1] / self.WALK_V[1])
                        walk += self.WALK_T * min(1.0, float(np.hypot(*d)) / 0.2)
                        if walk <= t - self.lead_s - 0.1 and (best is None or walk < best[0]):
                            best = (walk, base, n, vel)
                if best is not None:
                    break
            if best is None:
                continue
            walk, base, n, vel = best
            self.sent = (round(t_now, 2), round(t_now + float(t), 2))
            self.acts.append(t_now)
            return {"type": "act", "t": round(float(t - self.lead_s), 3), "pos": q.round(4).tolist(),
                    "normal": n.round(5).tolist(), "vel": vel.round(4).tolist(), "base": base.round(3).tolist()}
        if DEBUG:
            print(f"[ref] no contact: me {me.round(2).tolist()}", file=sys.stderr, flush=True)
        return None

    def ret_low(self, p, v, me, t_now):
        """The joint layer's smoke play (it never walks): swing the canned forehand in time if the predicted flight
        passes within 0.35 m of its contact point beside the robot."""
        rel = np.array(HIT_REL, float)
        for t, q, qv in path(p, v):
            if t < (CANNED_CONTACT_ROW + 1) * 0.01 or q[1] > -0.3:
                continue
            if np.linalg.norm(q - np.array([me[0] + rel[0], me[1] + rel[1], rel[2]])) > 0.35:
                continue
            k_now = int(round(t_now / 0.01))
            k_c = k_now + int(round(float(t) / 0.01))
            if self.swung is not None and self.swung[1] - CANNED_CONTACT_ROW <= k_now + 1:
                return None                           # the stroke under way has started: keep it
            rows = canned_rows(k_now, k_c)
            if rows is None:
                continue
            self.sent = (round(t_now, 2), round(t_now + float(t), 2))
            self.acts.append(t_now)
            self.swung = (self.key, k_c)
            return {"type": "plan", "groups": ["arms"], "q": rows}
        return None


class Idle:
    def __init__(self, spec, seat, seed=0):
        pass

    def act(self, view):
        return None

    def review(self, reply):
        return "idle", "idle"
