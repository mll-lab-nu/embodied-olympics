"""drone's built-in players (same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  the camera-only reference pilot of revision 5 (retuned for real time in revision 13): from the FPV
             images (HSV thresholds, the gate frames' and openings' quadrilaterals, a least-squares pose fit with the
             public camera model of /spec, the gate numbers from the tag cells) it builds a map of the circuit while it
             flies the first lap (a search along the circuit when the next gate is not seen yet; no guess of a gate
             behind a mapped panel), triangulates the blue panels from their edges' bearings (candidates beyond the
             spec's count, outlier views of a well-fitted panel set aside), tracks the magenta shutters' sinusoidal
             motion (a robust fit over all its views, else the recent ones) to time a clear crossing, and flies a
             racing line through the next gates (pre, centre and post points along each gate's normal, round the
             panels) with a speed profile from the curvature (lateral 12 m/s^2, along the line 7 m/s^2) and pure
             pursuit, at most 4.5 m/s until the map is complete and at most 5 m/s near a gate seen only from afar,
             then as fast as the line allows (the fly limit, 25 m/s); the line is rebuilt when a near view moves the
             next gate; a last check keeps the commanded velocity off a mapped panel's face. Its commands are `fly`
             (velocity + yaw rate) every 0.1 game seconds, planned from its own pose (public telemetry) rolled forward
             over its measured compute time at the match's pace (/spec timing period_s; none in-process). A new
             unit's pilot starts from the last unit's map (numbered gates and panels; the shutters are fitted anew).
             The same class with `truth` (a function heat -> the true course, set by the screening hooks) is the
             truth-perception variant. In the duel one copy corners a little harder than the other (d from seed and
             heat), so two copies fly different heats; in the shared formats its copies leave in single file.
  Random     random valid commands (generic tests: no draw, whitelist, determinism).
  OpenReference  the low level's open-control oracle (sport.toml [modes.low] oracle_class; 2026-10-18): the camera
             reference's decisions lowered to acro commands in the player's own process by our reference velocity skill
             (lowlevel/reference/fly.py, in a task solution/skill/fly.py, called as a library: Lowering), the drone's
             state rolled forward over the command's measured lead (state to effect) with the toolkit's quad_model
             first. Live (play): a control thread acts at every control step, a camera thread decides; in-process and
             as the match's peer pilot (act): one loop. With `truth` the truth-perception variant.
  Revision 14 (no position or velocity in the telemetry): the reference localizes itself (Nav, an error-state Kalman
             filter: IMU propagation, the vehicle's drag model, gate fixes from the fitted quadrilaterals and from
             model-based edge tracking of the next mapped gates, velocity from tracked ceiling lights and the heading
             from the light tubes' direction (they run along the hall's x axis), gate 1 exact from /spec start and the
             lap's drift spread over the gates when the loop closes on it) and flies slower where its estimate is
             uncertain. Revision 18: in flight the observation carries the referee's count of the gates passed in order
             and the next gate's number, and it uses them (as it used its own count, PassCounter, reset by the timing
             system's passes of gate 1, while the observation had none: revisions 14-17, still its fallback).
No simulator import: this file runs in the player's container as the task's oracle (numpy + Pillow only)."""
from __future__ import annotations

import base64
import io
import math
import os
import random
import sys
import time

import numpy as np
W, H = 320, 240


# ------------------------------------------------------------------------------------------------ image helpers
def rgb_to_hsv(rgb):
    """OpenCV's 8-bit RGB -> HSV (H in 0..180, S and V in 0..255)."""
    x = rgb.astype(np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = x.max(axis=2)
    d = v - x.min(axis=2)
    s = np.where(v > 0, d * 255.0 / np.maximum(v, 1e-6), 0.0)
    dd = np.maximum(d, 1e-6)
    h = np.where(v == r, 60.0 * (g - b) / dd, np.where(v == g, 120.0 + 60.0 * (b - r) / dd, 240.0 + 60.0 * (r - g) / dd))
    h = np.where(d == 0, 0.0, h)
    h = np.where(h < 0, h + 360.0, h)
    return np.stack([np.round(h / 2), np.round(s), v], axis=2)


def in_range(hsv, lo, hi):
    return np.all((hsv >= np.asarray(lo)) & (hsv <= np.asarray(hi)), axis=2)


def _shift_all(mask, size, erode):
    """Erosion (all) or dilation (any) by a size x size square, anchor at size // 2 (OpenCV); the border neither
    erodes nor dilates."""
    a = size // 2
    pad = np.pad(mask, ((a, size - 1 - a), (a, size - 1 - a)), constant_values=erode)
    out = np.ones_like(mask) if erode else np.zeros_like(mask)
    h, w = mask.shape
    for dy in range(size):
        for dx in range(size):
            win = pad[dy:dy + h, dx:dx + w]
            out = (out & win) if erode else (out | win)
    return out


def opening(mask, size):
    return mask if size == 1 else _shift_all(_shift_all(mask, size, True), size, False)


def closing(mask, size):
    return _shift_all(_shift_all(mask, size, False), size, True)


def components(mask):
    """The 8-connected components of a boolean mask, each as an array of its row runs (y, x_first, x_last)."""
    runs = []
    rows = np.nonzero(mask.any(axis=1))[0]
    for y in rows.tolist():
        d = np.diff(np.concatenate(([0], mask[y].astype(np.int8), [0])))
        for a, b in zip(np.nonzero(d == 1)[0].tolist(), (np.nonzero(d == -1)[0] - 1).tolist()):
            runs.append((y, a, b))
    parent = list(range(len(runs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    prev, cur, cur_y = [], [], None
    for i, (y, a, b) in enumerate(runs):
        if y != cur_y:
            prev = cur if cur_y is not None and y == cur_y + 1 else []
            cur, cur_y = [], y
        for j in prev:
            _, pa, pb = runs[j]
            if pa <= b + 1 and pb >= a - 1:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
        cur.append(i)
    groups = {}
    for i in range(len(runs)):
        groups.setdefault(find(i), []).append(runs[i])
    return [np.array(g) for g in groups.values()]


def count(runs):
    return int(np.sum(runs[:, 2] - runs[:, 1] + 1))


def hull(runs):
    """Convex hull (no collinear points) of a component's pixel centres; only each row's end pixels can be vertices."""
    p = sorted({(int(a), int(y)) for y, a, b in runs} | {(int(b), int(y)) for y, a, b in runs})
    if len(p) < 3:
        return np.array(p, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1], float)


def least_squares(fun, x0, bounds, max_nfev=40, loss="linear", diff_step=None):
    """A small bounded Levenberg-Marquardt (forward-difference Jacobian, steps clipped to the box, soft_l1 by
    iteratively reweighting) for the pilot's fits of 1-4 parameters (replaces scipy.optimize.least_squares)."""
    lo, hi = (np.broadcast_to(np.asarray(b, float), np.shape(x0)) for b in bounds)
    x = np.clip(np.asarray(x0, float), lo, hi)
    r = np.asarray(fun(x), float)
    nfev = 1

    def cost(res):
        return float(np.sum(2 * (np.sqrt(1 + res ** 2) - 1))) if loss == "soft_l1" else float(res @ res)
    c, lam = cost(r), 1e-3
    while nfev + len(x) + 1 <= max_nfev:
        step = (diff_step or 1.5e-8) * np.maximum(1.0, np.abs(x))
        J = np.empty((len(r), len(x)))
        for i in range(len(x)):
            xi = x.copy()
            xi[i] = xi[i] + step[i] if xi[i] + step[i] <= hi[i] else xi[i] - step[i]
            J[:, i] = (np.asarray(fun(xi), float) - r) / (xi[i] - x[i])
        nfev += len(x)
        w = 1 / np.sqrt(np.sqrt(1 + r ** 2)) if loss == "soft_l1" else np.ones_like(r)
        Jw, rw = J * w[:, None], r * w
        A, g = Jw.T @ Jw, Jw.T @ rw
        improved = False
        while nfev < max_nfev:
            try:
                dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                break
            xn = np.clip(x + dx, lo, hi)
            rn = np.asarray(fun(xn), float)
            nfev += 1
            cn = cost(rn)
            if cn < c:
                x, r, c, lam, improved = xn, rn, cn, max(lam / 3, 1e-9), True
                break
            lam *= 4
            if lam > 1e8:
                break
        if not improved or c < 1e-12:
            break
    return x


def poly_area(p):
    p = np.asarray(p, float)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def perimeter(p):
    return float(np.sum(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)))


def _rdp(chain, eps):
    if len(chain) < 3:
        return list(chain)
    a, b = chain[0], chain[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    rel = chain[1:-1] - a
    d = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / n if n > 1e-9 else np.linalg.norm(rel, axis=1)
    i = int(np.argmax(d))
    if d[i] <= eps:
        return [a, b]
    left = _rdp(chain[: i + 2], eps)
    return left[:-1] + _rdp(chain[i + 1:], eps)


def approx_closed(poly, eps):
    """Douglas-Peucker of a closed polygon, split at two mutually far vertices (as cv2.approxPolyDP closed=True)."""
    n = len(poly)
    if n <= 4:
        return np.asarray(poly, float)
    a = int(np.argmax(np.linalg.norm(poly - poly[0], axis=1)))
    b = int(np.argmax(np.linalg.norm(poly - poly[a], axis=1)))
    i, j = sorted((a, b))
    c1 = poly[i:j + 1]
    c2 = np.concatenate([poly[j:], poly[: i + 1]])
    return np.array(_rdp(c1, eps)[:-1] + _rdp(c2, eps)[:-1], float)


def quad_of(runs, eps_frac, min_area=70):
    """The ordered (top-left, top-right, bottom-right, bottom-left) quadrilateral approximating a component's convex
    hull, or None."""
    hp = hull(runs)
    if len(hp) < 4 or poly_area(hp) < min_area:
        return None
    pts = approx_closed(hp, eps_frac * perimeter(hp))
    if len(pts) != 4 or np.min(pts) < 2 or np.max(pts[:, 0]) > W - 3 or np.max(pts[:, 1]) > H - 3:
        return None
    sums, diffs = pts.sum(axis=1), pts[:, 1] - pts[:, 0]
    q = pts[[np.argmin(sums), np.argmin(diffs), np.argmax(sums), np.argmax(diffs)]].astype(float)
    return q if len(np.unique(q, axis=0)) == 4 else None


def subpix(rgb, u, v):
    """Bilinear sample at (u, v), pixel centres at integer coordinates (cv2.getRectSubPix with a 1 x 1 patch)."""
    x0, y0 = int(math.floor(u)), int(math.floor(v))
    fx, fy = u - x0, v - y0
    x0, x1 = np.clip([x0, x0 + 1], 0, W - 1)
    y0, y1 = np.clip([y0, y0 + 1], 0, H - 1)
    p = rgb.astype(float)
    return ((1 - fx) * (1 - fy) * p[y0, x0] + fx * (1 - fy) * p[y0, x1] + (1 - fx) * fy * p[y1, x0]
            + fx * fy * p[y1, x1])


def clip_to_screen(poly):
    """Sutherland-Hodgman clip of a polygon by the image rectangle; None if nothing is visible."""
    out = [tuple(p) for p in np.asarray(poly, float)]
    for axis, bound, keep_low in ((0, 0.0, False), (0, W - 1.0, True), (1, 0.0, False), (1, H - 1.0, True)):
        inside = (lambda p: p[axis] <= bound) if keep_low else (lambda p: p[axis] >= bound)
        res = []
        for i, cur in enumerate(out):
            prev = out[i - 1]
            if inside(cur):
                if not inside(prev):
                    res.append(_cut(prev, cur, axis, bound))
                res.append(cur)
            elif inside(prev):
                res.append(_cut(prev, cur, axis, bound))
        out = res
        if not out:
            return None
    return np.array(out) if len(out) >= 3 else None


def _cut(a, b, axis, bound):
    t = (bound - a[axis]) / (b[axis] - a[axis])
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


# ------------------------------------------------------------------------------------------------ geometry
def quat_matrix(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rodrigues(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = np.asarray(w, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def order_quad(pts):
    """(top-left, top-right, bottom-right, bottom-left) by the same rule as quad_of."""
    sums, diffs = pts.sum(axis=1), pts[:, 1] - pts[:, 0]
    return pts[[np.argmin(sums), np.argmin(diffs), np.argmax(sums), np.argmax(diffs)]]


class Cam:
    """The FPV camera of /spec at the moment the image shows (camera latency_s before the state): the pose is the
    state's, extrapolated back with the body rates and the velocity."""

    def __init__(self, spec):
        c = spec["camera"]
        self.w, self.h = int(c["width"]), int(c["height"])
        self.f = self.h / 2 / math.tan(math.radians(c["fovy_degrees"]) / 2)
        self.c2b = np.asarray(c["camera_to_body_rotation"], float) @ np.diag([1.0, -1.0, -1.0])   # cv axes in body
        self.mount = np.asarray(c["body_position"], float)
        self.lat = self.lat0 = float(c.get("latency_s", 0.0))   # lat: this image's (lat0 + its delivery delay)

    def pose(self, robot):
        R = quat_matrix(robot["quaternion_wxyz"])
        Rold = R @ rodrigues(-np.asarray(robot["angular_velocity_body"], float) * self.lat)
        pos = np.asarray(robot["position"], float) - np.asarray(robot["velocity"], float) * self.lat
        return pos + Rold @ self.mount, Rold @ self.c2b

    def project(self, pts, cam, C):
        p = (np.asarray(pts, float) - cam) @ C
        if np.min(p[:, 2]) <= 0.1:
            return None
        return p[:, :2] / p[:, 2:3] * self.f + np.array([self.w / 2, self.h / 2])

    def ray(self, u, v, C):
        d = C @ np.array([(u - self.w / 2) / self.f, (v - self.h / 2) / self.f, 1.0])
        return d / np.linalg.norm(d)


def gate_world(center, yaw, local):
    """Points (lx along the normal, ly along the gate's lateral axis, lz up) of a gate -> world."""
    n = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    L = np.asarray(local, float)
    return center + L[:, :1] * n + L[:, 1:2] * lat + L[:, 2:3] * np.array([0.0, 0.0, 1.0])


# ------------------------------------------------------------------------------------------------ the state estimate
def _rz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def _mat_quat(R):
    """A rotation matrix -> quaternion w x y z."""
    t = float(np.trace(R))
    if t > 0:
        s_ = math.sqrt(t + 1.0) * 2
        q = [0.25 * s_, (R[2, 1] - R[1, 2]) / s_, (R[0, 2] - R[2, 0]) / s_, (R[1, 0] - R[0, 1]) / s_]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s_ = math.sqrt(max(1e-12, 1.0 + R[i, i] - R[j, j] - R[k, k])) * 2
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (R[k, j] - R[j, k]) / s_
        q[1 + i] = 0.25 * s_
        q[1 + j] = (R[j, i] + R[i, j]) / s_
        q[1 + k] = (R[k, i] + R[i, k]) / s_
    q = np.asarray(q, float)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class Nav:
    """The reference's own state estimate (revision 14: the telemetry has no position or velocity, as a real
    flight controller's; the A2RL champion's recipe, MonoRace: IMU propagation + gate PnP in an EKF). An error-state
    Kalman filter (an inertial navigation system) over position, velocity, attitude and the gyro's and the
    accelerometer's biases (15 error states; the attitude error in the world frame): every IMU sample of the
    telemetry (`robot.imu`, one per control step) propagates it (the gyro integrated into the attitude, the specific
    force rotated to the world plus gravity into the velocity); a camera fix is a mapped gate whose fitted pose (from
    the image, at the estimated camera pose of the image's step) is moved onto its map pose: the camera position (3)
    and the heading (1) that do it, a delayed measurement whose correction is carried forward over the steps since.
    The flight controller's own attitude estimate (AHRS) only starts it: in flight its accelerometer correction
    pulls the tilt towards the thrust's direction (drag, turns). It starts at the /spec start position (the start
    pad), at rest."""

    SIG_P = 0.004                # m per sqrt(step): a position walk (0.04 m per sqrt(s))
    SIG_A = 0.8                  # m/s^2: accelerometer noise and vibration per 10 ms sample (and model error)
    SIG_G = 0.03                 # rad/s: gyro noise and vibration per sample
    SIG_BA = 0.004               # m/s^2 per sqrt(step): the accelerometer bias's walk
    SIG_BG = 2e-5                # rad/s per sqrt(step): the gyro bias's walk (the IMU: 0.005 deg/s per sqrt(s))
    SIG_DRAG = 0.8               # m/s^2: one sample's horizontal specific force against the drag model
    NX = 19                      # error states: p, v, attitude, accelerometer bias, gyro bias, wind (x, y), gust (x, y)
    GUST_TAU = 1.2               # s: /spec wind: the gusts are first-order filtered noise with this time constant
    HIST = 120                   # control steps of past states kept (delayed fixes, the image's pose)
    GATE = 25.0                  # chi^2 gate of a 4-dof fix; after REJECTS rejected fixes in a row one is taken
    REJECTS = 4

    def __init__(self, spec, start, tick=0):
        import threading
        self.dt = float((spec.get("race_timing") or {}).get("control_dt_s") or 0.01)
        self.mount = np.asarray(spec["camera"]["body_position"], float)
        self.p = np.asarray(start, float).copy()
        self.v = np.zeros(3)
        self.Rb = np.eye(3)                       # body to world
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.wind = np.zeros(2)                  # the smooth seeded wind (slow)
        self.gust = np.zeros(2)                  # the gusts: first-order (Ornstein-Uhlenbeck) with /spec's sigma
        wd = spec.get("wind") or {}
        mean, gust = float(wd.get("mean_amplitude_m_s", 1.5)), float(wd.get("gust_sigma_m_s", 0.5))
        self.sig_w = max(0.002, 0.03 * mean)     # per sqrt(step): the smooth wind drifts up to ~0.4 x its amplitude per s
        self.sig_g = max(1e-3, gust)
        self.gust_a = math.exp(-self.dt / self.GUST_TAU)
        w0 = 0.8 * mean + 0.05                   # /spec wind: the prior of the wind at the start
        self.P = np.diag([1e-4] * 3 + [1e-4] * 3 + [1e-4] * 3 + [0.05 ** 2] * 3 + [0.002 ** 2] * 3 + [w0 ** 2] * 2
                         + [self.sig_g ** 2] * 2)
        veh = spec["vehicle"]
        m = float(veh["mass_kg"])
        k_f = float(veh["thrust_max_N"]) / float(veh["rotor_speed_max_rad_s"]) ** 2
        self.w_hover = math.sqrt(m * 9.81 / 4 / k_f)
        self.rotor_drag = float(veh["rotor_drag_per_kg_s"][0])
        self.body_drag = 0.5 * 1.225 * np.asarray(veh["body_drag_area_m2"], float) / m
        self.k = self.k0 = int(tick)             # the last step integrated
        self.started = False
        self.gyro = np.zeros(3)
        self.hist = {}
        self._keep()
        self.rejects = 0
        self.rejected = 0                         # fixes rejected by the chi^2 gate (diagnostics)
        self.jumps = []                           # (step, size of a camera correction)
        self.fixes = 0
        self.last_fix_k = None
        self.lock = threading.RLock()            # the low level's control and camera threads share it

    def _keep(self):
        self.hist[self.k] = (self.p.copy(), self.v.copy(), self.Rb.copy())
        self.hist.pop(self.k - self.HIST, None)

    def R(self):
        return self.Rb

    def ingest(self, robot):
        """Integrate the telemetry's IMU samples newer than the last one."""
        imu = robot.get("imu") or {}
        steps = imu.get("steps") or []
        if not self.started and robot.get("attitude_wxyz") is not None:
            self.Rb = quat_matrix(robot["attitude_wxyz"])   # armed on the start line: the AHRS is exact there
            self.started = True
            self._keep()
        for i, k in enumerate(steps):
            k = int(k)
            if k <= self.k:
                continue
            gap = k - self.k
            acc = np.asarray(imu["accel_m_s2"][i], float)
            self._propagate(np.asarray(imu["gyro_rad_s"][i], float), acc, gap * self.dt)
            rot = (imu.get("rotor_speed_rad_s") or [None] * len(steps))[i] or robot.get("rotor_speed_rad_s")
            if rot is not None:
                self._drag(acc, float(np.sum(rot)))
            if i == len(steps) - 1 and robot.get("flow_m_s") is not None:
                self._flow(np.asarray(robot["flow_m_s"], float), robot.get("range_m"))
            self.gyro = np.asarray(imu["gyro_rad_s"][i], float)
            self.k = k
            self._keep()

    def _propagate(self, gyro, acc, dt):
        Rb = self.Rb
        f = Rb @ (acc - self.ba)
        a = f - np.array([0.0, 0.0, 9.81])
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        self.Rb = Rb @ rodrigues((gyro - self.bg) * dt)
        A = np.zeros((self.NX, self.NX))
        A[0:3, 3:6] = np.eye(3)
        A[3:6, 6:9] = -_skew(f)
        A[3:6, 9:12] = -Rb
        A[6:9, 12:15] = -Rb
        F = np.eye(self.NX) + A * dt
        n = dt / self.dt
        a_g = self.gust_a ** n
        F[17:19, 17:19] = np.eye(2) * a_g
        self.gust = self.gust * a_g
        Q = np.zeros(self.NX)
        Q[15:17] = self.sig_w ** 2 * n
        Q[17:19] = self.sig_g ** 2 * (1 - a_g * a_g)
        Q[0:3] = self.SIG_P ** 2 * n             # unmodelled (map, timing) error: keeps the filter from over-confidence
        Q[3:6] = (self.SIG_A * dt) ** 2 * n
        Q[6:9] = (self.SIG_G * dt) ** 2 * n
        Q[9:12] = self.SIG_BA ** 2 * n
        Q[12:15] = self.SIG_BG ** 2 * n
        self.P = F @ self.P @ F.T + np.diag(Q)

    def _drag(self, acc, rotor_sum):
        """The drag-aided update (the vehicle's own model, /spec vehicle: rotor drag linear in the body-frame airspeed
        and scaled by the rotor speeds, quadratic body drag): the sample's horizontal specific force in the body frame
        says the airspeed along the body's x and y; the wind (x, y) is a state, so the gate fixes keep it apart."""
        Rb = self.Rb
        air = self.v - np.r_[self.wind + self.gust, 0.0]
        vb = Rb.T @ air
        c = self.rotor_drag * rotor_sum / (4 * self.w_hover)
        pred = -c * vb - self.body_drag * np.abs(vb) * vb + self.ba
        J = -c * np.eye(3) - np.diag(2 * self.body_drag * np.abs(vb))   # d pred / d vb
        H = np.zeros((2, self.NX))
        H[:, 3:6] = (J @ Rb.T)[:2]
        H[:, 6:9] = (J @ Rb.T @ _skew(air))[:2]
        H[:, 9:12] = np.eye(3)[:2]
        H[:, 15:17] = -(J @ Rb.T)[:2, :2]
        H[:, 17:19] = -(J @ Rb.T)[:2, :2]
        nu = (acc - pred)[:2]
        S = H @ self.P @ H.T + np.eye(2) * self.SIG_DRAG ** 2
        if float(nu @ np.linalg.solve(S, nu)) > 40.0:
            return                                # a bump or a model miss: skip the sample
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ nu
        self.P = (np.eye(self.NX) - K @ H) @ self.P
        self._apply(dx, self.k + 1, carry=False)

    def _flow(self, flow, rng_m):
        """The fallback flow + range module (screening only, race.FLOW): the body-frame horizontal velocity over the
        floor and the distance to the floor along the body's -z."""
        Rb = self.Rb
        vb = Rb.T @ self.v
        H = np.zeros((2, self.NX))
        H[:, 3:6] = Rb.T[:2]
        H[:, 6:9] = (Rb.T @ _skew(self.v))[:2]
        nu = flow - vb[:2]
        sv = 0.05 + 0.05 * float(np.linalg.norm(vb[:2]))
        S = H @ self.P @ H.T + np.eye(2) * sv * sv
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ nu
        self.P = (np.eye(self.NX) - K @ H) @ self.P
        self._apply(dx, self.k + 1, carry=False)
        if rng_m is not None:
            cz = float(self.Rb[2, 2])
            Hz = np.zeros((1, self.NX))
            Hz[0, 2] = 1.0
            nz = np.array([float(rng_m) * cz - self.p[2]])
            sz = 0.01 + 0.01 * float(rng_m) + 0.02
            S = Hz @ self.P @ Hz.T + sz * sz
            K = np.linalg.solve(S, Hz @ self.P).T
            self.P = (np.eye(self.NX) - K @ Hz) @ self.P
            self._apply(K @ nz, self.k + 1, carry=False)

    def state_at(self, k):
        """(position, velocity, body-to-world rotation) at control step k (the nearest kept)."""
        if k in self.hist:
            return self.hist[k]
        return self.hist[min(self.hist, key=lambda j: abs(j - k))]

    def camera_at(self, k, c2b):
        """The camera's world position and its axes (cv convention, as Cam) at step k."""
        with self.lock:
            p, _v, Rb = self.state_at(k)
            return p + Rb @ self.mount, Rb @ c2b

    def fix(self, k, cam_pos, obs):
        """Camera fixes at step k (the image's): obs = [(fitted centre, fitted yaw, map centre, map yaw, distance,
        fit rms px)], the fitted pose from the camera pose cam_pos at the estimate of step k. Returns the
        correction (dp of the camera at step k, dpsi) applied, or None (every fix rejected)."""
        _p, _v, Rk = self.state_at(k)
        out_dp, out_dpsi, took = np.zeros(3), 0.0, False
        lever = Rk @ self.mount
        for c_fit, y_fit, c_map, y_map, dist, err, s_map in obs:
            r = np.asarray(c_fit, float) - cam_pos
            z = np.asarray(c_map, float) - r                         # the camera position this view says
            nu = list(z - cam_pos - out_dp)
            H = np.zeros((4, self.NX))
            H[0:3, 0:3] = np.eye(3)
            H[0:3, 6:9] = -_skew(lever) - _skew(r)                   # an attitude error turns the view about the camera
            u = r / max(np.linalg.norm(r), 1e-6)
            s_perp = 0.03 + 0.006 * dist          # a gate's quadrilateral fitted to about half a pixel (f ~ 112 px):
            s_los = 0.04 + 0.006 * dist * dist    # the range error grows with the square of the distance
            f = max(1.0, err / 0.8)
            Rm = (np.eye(3) * s_perp ** 2 + (s_los ** 2 - s_perp ** 2) * np.outer(u, u)) * f * f + np.eye(3) * s_map ** 2
            if y_map is not None and dist < 9.0:
                d = wrap(y_map - y_fit)
                if d > math.pi / 2:
                    d -= math.pi
                elif d < -math.pi / 2:
                    d += math.pi
                nu.append(d - out_dpsi)
                H[3, 8] = 1.0
                Rfull = np.zeros((4, 4))
                Rfull[:3, :3] = Rm
                Rfull[3, 3] = ((0.05 + 0.012 * dist) * f) ** 2 + (0.0 if s_map == 0 else 0.35 ** 2)
            else:
                H = H[:3]
                Rfull = Rm
            nu = np.asarray(nu, float)
            S = H @ self.P @ H.T + Rfull
            m2 = float(nu @ np.linalg.solve(S, nu))
            if m2 > self.GATE * len(nu) / 4:
                self.rejects += 1
                self.rejected += 1
                if self.rejects >= self.REJECTS:
                    # a run of rejects: the estimate has drifted further than it believes: widen its position and
                    # velocity uncertainty (the next consistent views then correct it; a stray view is not forced in)
                    self.P[0:3, 0:3] += np.eye(3) * 0.5 ** 2
                    self.P[3:6, 3:6] += np.eye(3) * 0.3 ** 2
                    self.rejects = 0
                continue
            self.rejects = 0
            K = np.linalg.solve(S, H @ self.P).T
            dx = K @ nu
            self.P = (np.eye(self.NX) - K @ H) @ self.P
            self.P = 0.5 * (self.P + self.P.T)
            self._apply(dx, k)
            out_dp += dx[:3] - np.cross(dx[6:9], lever) * 0.0
            out_dpsi += dx[8]
            took = True
        if not took:
            return None
        self.fixes += 1
        self.last_fix_k = k
        return out_dp, out_dpsi

    def fix_bearings(self, k, cam_pos, items, sigma=0.02):
        """Revision 14: the bearings (world, from the camera at step k) of mapped landmark points (a panel's vertical
        edges): the camera's horizontal position and the heading."""
        took = False
        for e, b in items:
            d = np.asarray(e, float) - np.asarray(cam_pos, float)[:2]
            r2 = float(d @ d)
            if r2 < 1.0 or r2 > 400.0:
                continue
            nu = np.array([wrap(float(b) - math.atan2(d[1], d[0]))])
            H = np.zeros((1, self.NX))
            H[0, 0], H[0, 1], H[0, 8] = d[1] / r2, -d[0] / r2, -1.0
            sg = sigma + 0.1 / math.sqrt(r2)
            S = H @ self.P @ H.T + sg * sg
            if float(nu @ np.linalg.solve(S, nu)) > 16.0:
                continue
            K = np.linalg.solve(S, H @ self.P).T
            self.P = (np.eye(self.NX) - K @ H) @ self.P
            self._apply(K @ nu, k)
            took = True
        if took:
            self.last_fix_k = max(self.last_fix_k or 0, k)
        return took

    def _apply(self, dx, k, carry=True):
        """The correction dx at step k carried forward to now (and to the kept states since k)."""
        if not np.all(np.isfinite(dx)) or not np.all(np.isfinite(self.P)):
            self.P = np.nan_to_num(self.P, nan=1.0, posinf=1e3, neginf=-1e3)   # a degenerate update: dropped
            return
        if carry:
            self.jumps.append((self.k, float(np.linalg.norm(dx[:3]))))
            del self.jumps[:-200]
        dR = rodrigues(dx[6:9])
        if carry:
            for j, (pj, vj, Rj) in list(self.hist.items()):
                if j >= k:
                    self.hist[j] = (pj + dx[:3] + dx[3:6] * (j - k) * self.dt, vj + dx[3:6], dR @ Rj)
        self.p = self.p + dx[:3] + dx[3:6] * max(0, self.k - k) * self.dt
        self.wind = self.wind + dx[15:17]
        self.gust = self.gust + dx[17:19]
        self.v = self.v + dx[3:6]
        self.Rb = dR @ self.Rb
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]

    def recent_jump(self, window_s=0.6) -> float:
        """The camera corrections' total size (m) over the last window_s: large while the estimate re-anchors."""
        k0 = self.k - int(window_s / self.dt)
        return float(sum(j for k, j in self.jumps if k >= k0))

    def blind_s(self) -> float:
        """Game seconds since the last camera fix (since the start: from the start)."""
        last = self.last_fix_k if self.last_fix_k is not None else self.k0
        return max(0.0, (self.k - last) * self.dt)

    def sigma_pos(self) -> float:
        """The estimate's position uncertainty (m, the largest axis)."""
        return float(math.sqrt(max(1e-12, float(np.max(np.linalg.eigvalsh(self.P[:3, :3]))))))

    def robot(self, robot):
        """The telemetry with the estimate in the fields the reference's planner and the toolkit's model read:
        position, velocity, quaternion_wxyz (its attitude), angular_velocity_body (the gyro less its bias)."""
        with self.lock:
            g = np.asarray(robot.get("gyro_rad_s") or self.gyro, float) - self.bg
            return {**robot, "position": self.p.tolist(), "velocity": self.v.tolist(),
                    "quaternion_wxyz": _mat_quat(self.Rb).tolist(), "angular_velocity_body": g.tolist()}

    @property
    def x(self):
        return np.r_[self.p, self.v]


class PassCounter:
    """The gates passed, by the estimate (revision 14: in flight the timing system gives only the passes of gate 1,
    lap_times): a pass = the estimated position crossing the next mapped gate's plane forwards within PASS_M of its
    centre; each pass of gate 1 the timing system reports sets the count to it."""

    PASS_M = 1.0
    SEEN_S = 2.5                                  # the gate must have been seen this recently (Track.seen_t)

    MIN_S, MIN_M = 0.4, 3.0                       # a pass at least this long and far after the last one

    def __init__(self, n):
        self.n, self.passed, self.prev, self.laps = int(n), 0, None, 0
        self.own_t = None                         # when the own count passed gate 1 ahead of the timing system
        self.last = None                          # (t, position) of the last pass

    def update(self, pos, cmap, lap_times, t):
        pos = np.asarray(pos, float)
        laps = len(lap_times or [])
        if laps > self.laps:
            self.laps = laps
            self.passed = (laps - 1) * self.n + 1   # the timing system's pass of gate 1 sets the count
            self.own_t = None
            self.last = (t, pos.copy())
        tr = cmap.by_number(self.passed % self.n + 1)
        if tr is not None and self.prev is not None:
            a, b = self.prev - tr.center, pos - tr.center
            da, db = float(a @ tr.normal), float(b @ tr.normal)
            if da < 0.0 <= db:
                p = a + (b - a) * (-da / max(db - da, 1e-9))
                apart = self.last is None or (t - self.last[0] >= self.MIN_S
                                              and float(np.linalg.norm(pos - self.last[1])) >= self.MIN_M)
                seen = t - getattr(tr, "seen_t", t) <= self.SEEN_S
                if float(np.linalg.norm(p - (p @ tr.normal) * tr.normal)) < self.PASS_M and apart and seen:
                    self.passed += 1
                    self.last = (t, pos.copy())
                    if self.passed % self.n == 1:
                        self.own_t = t
                    tr = None
        if tr is not None and self.prev is not None:
            # a pass the crossing test missed (the estimate off the opening at the crossing): well past the gate's
            # plane, near its axis, and seen lately
            b = pos - tr.center
            along = float(b @ tr.normal)
            side = float(np.linalg.norm(b - along * tr.normal))
            apart = self.last is None or (t - self.last[0] >= self.MIN_S
                                          and float(np.linalg.norm(pos - self.last[1])) >= self.MIN_M)
            if 1.5 < along < 4.0 and side < 3.0 and apart and t - getattr(tr, "seen_t", t) <= self.SEEN_S:
                self.passed += 1
                self.last = (t, pos.copy())
                if self.passed % self.n == 1:
                    self.own_t = t                # gate 1 by the estimate: the timing system should confirm it
        if self.own_t is not None and t - self.own_t > 0.6 and (self.passed - 1) // self.n + 1 > laps:
            self.passed = (self.passed - 1) // self.n * self.n   # no lap reported: gate 1 was missed, fly it again
            self.own_t = None
        self.prev = pos
        return self.passed


# ------------------------------------------------------------------------------------------------ the course map
class Track:
    NEAR = 7.0                                    # m: detections nearer than this replace the far estimate

    def __init__(self, center, normal, weight, number=None, dist=99.0):
        self.center, self.normal, self.weight, self.number = center, normal, weight, number
        self.hits, self.min_dist, self.confirmed = 1, dist, number is not None
        self.near_w = weight if dist < self.NEAR else 0.0
        self.exact = False                        # known exactly (gate 1 from spec start): views do not move it
        self.pend, self.pend_n = None, 0          # a tag read against a confirmed number, and how often in a row
        self.miss = 0                             # near views in a row far off a solid near estimate
        self.seen_t = -1e9                        # revision 14: when the camera last saw it (the pass counter)


class CourseMap:
    """Gates (tracks with a number once known), panels and shutter models, built from the images (camera) or given
    (truth). A track's number comes from its tag cells or its passage (confirmed) or from the order of the circuit
    (a guess, dropped when the tags say otherwise)."""

    def __init__(self, spec):
        g = spec["gates"]
        self.n, self.total = int(g["count"]), int(g["crossings_total"])
        self.tracks: list[Track] = []
        self.panels: list[dict] = []              # {"center", "dir", "obs": [...], "known": bool}
        self.shutter_obs: dict = {}               # gate number -> [(t, lateral)]
        self.shutter_model: dict = {}             # gate number -> (omega, coef, rms)
        self.exact = False
        self.pairs: dict = {}                     # revision 14: (i, j) -> [sum w (c_j - c_i), sum w] from one image
        self.pairs_new = 0

    def add_pairs(self, seen):
        """Revision 14: the gates seen in one image [(number, fitted centre, range)]: their relative positions (which do
        not depend on where the camera was) for relax()."""
        seen = [x for x in seen if x[0] is not None]
        for a in range(len(seen)):
            for b in range(a + 1, len(seen)):
                (i, ci, di), (j, cj, dj) = sorted([seen[a], seen[b]], key=lambda x: x[0])
                if i == j:
                    continue
                w = 1.0 / (di * di + dj * dj + 1.0) ** 2
                acc = self.pairs.setdefault((i, j), [np.zeros(3), 0.0])
                acc[0] = acc[0] + w * (np.asarray(cj, float) - np.asarray(ci, float))
                acc[1] += w
                self.pairs_new += 1

    PRIOR_W = 0.02                                # a track's own position, against the image pairs

    def relax(self, fixed=1):
        """Revision 14 (a small pose graph over the gates): the numbered gates' positions that best fit the relative
        positions measured within images (relative to each other), each also held weakly at its own estimate and gate
        `fixed` strongly; moves the tracks there. Returns the largest move (m)."""
        tr = {t.number: t for t in self.tracks if t.number is not None}
        nums = sorted(tr)
        if len(nums) < 2 or not self.pairs:
            return 0.0
        ix = {n: a for a, n in enumerate(nums)}
        rows, rhs = [], []
        for (i, j), (sv, sw) in self.pairs.items():
            if i not in ix or j not in ix or sw <= 0:
                continue
            r = np.zeros(len(nums))
            r[ix[j]], r[ix[i]] = 1.0, -1.0
            sq = math.sqrt(sw * 400.0)            # (a pair seen from 5 m: about one view's weight 1)
            rows.append(r * sq)
            rhs.append(sv / sw * sq)
        if not rows:
            return 0.0
        for n in nums:
            r = np.zeros(len(nums))
            wgt = 100.0 if n == fixed else self.PRIOR_W
            r[ix[n]] = math.sqrt(wgt)
            rows.append(r)
            rhs.append(tr[n].center * math.sqrt(wgt))
        A, B = np.array(rows), np.array(rhs)
        sol, *_ = np.linalg.lstsq(A, B, rcond=None)
        moved = 0.0
        for n in nums:
            d = float(np.linalg.norm(sol[ix[n]] - tr[n].center))
            moved = max(moved, d)
            if not tr[n].exact:
                tr[n].center = sol[ix[n]]
        self.pairs_new = 0
        self.relaxed = getattr(self, "relaxed", 0) + 1
        self.last_relax_move = moved
        return moved

    def by_number(self, number):
        return next((t for t in self.tracks if t.number == number), None)

    def solid_panels(self, count=None):
        """The panels the planner flies round: known ones (truth), else the best-seen candidates (at least
        MIN_PANEL_OBS views, a solved face), at most `count` of them (the spec's count)."""
        if self.exact or any(p.get("known") for p in self.panels):
            return [p for p in self.panels if p["dir"] is not None]
        ok = [p for p in self.panels if p["dir"] is not None and len(p["obs"]) >= self.MIN_PANEL_OBS]
        ok.sort(key=lambda p: -len(p["obs"]))
        return ok[:count] if count is not None else ok

    MIN_PANEL_OBS = 4
    NEAR_SOLID = 0.1                              # near weight (sum of 1 / dist^2) of an estimate from several near views
    REREAD = 3                                    # consistent tag reads that overrule a confirmed number

    def complete(self):
        return all(self.by_number(k) is not None for k in range(1, self.n + 1))

    def set_number(self, tr, number, confirmed):
        other = self.by_number(number)
        if other is not None and other is not tr:
            if other.confirmed and not confirmed:
                return
            other.number, other.confirmed = None, False
        tr.number, tr.confirmed = number, confirmed or tr.confirmed

    def add_gate(self, center, normal, number, weight, dist):
        best = None
        for t in self.tracks:
            d = float(np.linalg.norm(t.center - center))
            rad = max(1.5, 0.12 * dist)
            if getattr(t, "carried", False) and t.near_w == 0.0:
                rad = max(rad, 5.0)               # revision 14: a gate carried from the last unit's drifted frame
            if d < rad and (best is None or d < best[0]):
                best = (d, t)
        if best is None:
            if dist > 22.0:
                return
            t = Track(center.copy(), normal.copy(), weight, None, dist)
            self.tracks.append(t)
            if number is not None:
                other = self.by_number(number)
                if other is not None and other.confirmed:
                    t.pend, t.pend_n = number, 1  # a read against a confirmed gate: wait for it to repeat
                else:
                    self.set_number(t, number, True)
            return
        t = best[1]
        if number is not None and number != t.number:
            other = self.by_number(number)
            if (t.confirmed and t.number is not None) or (other is not None and other.confirmed):
                # a read that undoes a confirmed number (its own, or another track's) counts only when it repeats:
                # a tag read at a slant or cut by the image's edge can give a wrong code
                t.pend_n = t.pend_n + 1 if t.pend == number else 1
                t.pend = number
                if t.pend_n < self.REREAD:
                    number = None
        if number is not None and (t.number != number or not t.confirmed):
            self.set_number(t, number, True)
            t.normal = normal.copy()              # the tag shows the front: its yaw is the gate's
        if t.exact or (dist >= Track.NEAR and t.near_w > 0):
            t.hits += 1                           # a far view adds nothing to a near estimate
            return
        if dist < Track.NEAR:
            if t.near_w >= self.NEAR_SOLID:       # an estimate from several near views: a near view far off it is
                off = float(np.linalg.norm(center - t.center))   # a fragment of the frame (a shutter in front of
                ang = math.degrees(math.acos(min(1.0, abs(float(normal @ t.normal)))))   # a post) fitted with a
                if off > 0.5 or ang > 15.0:       # wrong yaw; it counts only when such views keep coming
                    t.miss += 1
                    if t.miss < 6:
                        t.hits += 1
                        return
                t.miss = 0
            if t.near_w == 0:
                t.weight = 0.0                    # the first near view replaces the far estimate
            t.near_w += weight
        a = weight / (t.weight + weight) if t.weight + weight > 0 else 1.0
        t.center = (1 - a) * t.center + a * center
        nn = (1 - a) * t.normal + a * (normal if np.dot(normal, t.normal) >= 0 else -normal)
        t.normal = nn / max(np.linalg.norm(nn), 1e-9)
        t.weight = min(t.weight + weight, 50.0)
        t.hits += 1
        t.min_dist = min(t.min_dist, dist)

    def label_nearest(self, pos, vel, number):
        t = self.by_number(number)
        if t is None or np.linalg.norm(t.center - pos) > 3.0:
            cands = [t for t in self.tracks if np.linalg.norm(t.center - pos) < 3.0]
            if not cands:
                return
            t = min(cands, key=lambda t: float(np.linalg.norm(t.center - pos)))
        self.set_number(t, number, True)
        if np.dot(t.normal, vel) < 0:
            t.normal = -t.normal

    def merge(self):
        """Join tracks closer than 1.5 m (two estimates of one gate)."""
        keep = []
        for t in sorted(self.tracks, key=lambda t: (not t.exact, -t.weight)):     # an exact track stays
            m = next((k for k in keep if np.linalg.norm(k.center - t.center) < 1.5), None)
            if m is None:
                keep.append(t)
            elif m.number is None and t.number is not None:
                m.number, m.confirmed = t.number, t.confirmed
                if np.dot(m.normal, t.normal) < 0:
                    m.normal = -m.normal          # a numbered track's front is known (guess, tag or passage)
        self.tracks = keep


# ------------------------------------------------------------------------------------------------ perception
GATE_HSV = ((0, 105, 65), (18, 255, 255))
PANEL_HSV = ((98, 100, 50), (125, 255, 255))
SHUTTER_HSV = ((135, 100, 55), (175, 255, 255))


class Perception:
    FIT_WINDOW = 1.25                             # shutter fit: the observations of the last 1.25 longest periods

    def __init__(self, spec, cam: Cam):
        self.spec, self.cam = spec, cam
        g = spec["gates"]
        self.open = float(g["opening_width_m"])
        self.border = float(g["border_m"])
        o, i = self.open / 2 + self.border, self.open / 2
        self.outer = np.array([[0, o, o], [0, -o, o], [0, -o, -o], [0, o, -o]], float)
        self.inner = np.array([[0, i, i], [0, -i, i], [0, -i, -i], [0, i, -i]], float)
        tag = g["tag"]
        tz = o + tag["centre_above_outer_frame_m"]
        self.tag = np.array([[tag["front_offset_m"] - 0.039, -(j - 3.5) * tag["cell_pitch_m"], tz] for j in range(8)])
        hall = spec["hall_m"]
        self.lo = np.array([hall["x"][0], hall["y"][0], 0.3])
        self.hi = np.array([hall["x"][1], hall["y"][1], hall["z"][1] - 0.3])
        self.centre = np.array([20.0, 0.0])

    def prior_normal(self, center):
        """The circuit's typical way at `center`: the tangent of an ellipse (17.5 x 9 m) round the hall's centre,
        counter-clockwise."""
        r = center[:2] - self.centre
        th = math.atan2(r[1] / 9.0, r[0] / 17.5)
        t = np.array([-17.5 * math.sin(th), 9.0 * math.cos(th), 0.0])
        return t / max(np.linalg.norm(t), 1e-9)

    def quads(self, mask):
        out = []
        for size in (1, 2):
            cs = components(opening(mask, size))
            for c in cs:
                q = quad_of(c, 0.028, min_area=40)
                if q is not None:
                    out.append((poly_area(q), q, self.outer))
            if size == 1 and self.MERGE:
                out += self._merged(cs)
        for c in components(~mask):
            if c[:, 0].min() > 0 and c[:, 0].max() < H - 1 and c[:, 1].min() > 0 and c[:, 2].max() < W - 1:
                q = quad_of(c, 0.028, min_area=40)
                if q is not None:
                    out.append((poly_area(q), q, self.inner))
        out.sort(key=lambda t: -t[0])
        return out[:16]

    MERGE = True                                  # revision 14: frames cut in two by a shutter (2 of 12 more views fit)

    def _merged(self, cs):
        """The outer quadrilaterals of frames cut in two (a shutter in front of them, revision 14: the estimate needs
        those views): two pieces side by side with a common height span, their union's hull."""
        cs = [c for c in cs if count(c) >= 15]
        if not 2 <= len(cs) <= 10:
            return []
        box = [(int(c[:, 0].min()), int(c[:, 0].max()), int(c[:, 1].min()), int(c[:, 2].max())) for c in cs]
        out = []
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                (a0, a1, ax0, ax1), (b0, b1, bx0, bx1) = box[i], box[j]
                hi, hj = a1 - a0 + 1, b1 - b0 + 1
                if min(a1, b1) - max(a0, b0) < 0.8 * max(hi, hj) or min(hi, hj) < 8:
                    continue                      # not the same frame's two halves (the same height span)
                gap = max(ax0, bx0) - min(ax1, bx1)
                if gap <= 1 or gap > 1.2 * max(hi, hj):
                    continue
                q = quad_of(np.vstack([cs[i], cs[j]]), 0.028, min_area=40)
                if q is not None:
                    out.append((poly_area(q), q, self.outer))
        return out

    PIXEL_EDGE = True                             # revision 14: the quadrilateral's corners from pixel centres sit
                                                  # half a pixel inside the edge (a ~4 % range bias at 5 m: 0.1-0.2 m,
                                                  # measured against gate 1's exact pose); move them out to the edge

    def fit(self, q, model, cam_pos, C):
        """(center, yaw, rms) of the gate whose `model` corners project onto the quadrilateral q."""
        if self.PIXEL_EDGE:
            cq = q.mean(axis=0)
            dq = q - cq
            q = cq + dq * (1.0 + 0.5 * math.sqrt(2.0) / np.maximum(np.linalg.norm(dq, axis=1, keepdims=True), 1.0))
        side = 0.5 * (np.linalg.norm(q[0] - q[3]) + np.linalg.norm(q[1] - q[2]))
        depth = self.cam.f * (2 * model[0, 2]) / max(side, 1.0)
        u, v = q.mean(axis=0)
        c0 = cam_pos + self.cam.ray(u, v, C) * depth * 1.0
        bearing = math.atan2(c0[1] - cam_pos[1], c0[0] - cam_pos[0])

        def residual(x):
            p = self.cam.project(gate_world(x[:3], x[3], model), cam_pos, C)
            if p is None:
                return np.full(8, 50.0)
            return (order_quad(p) - q).ravel()
        sols = []
        for dyaw in (0.0, 0.6, -0.6):
            x0 = np.r_[np.clip(c0, self.lo + 1e-3, self.hi - 1e-3), bearing + dyaw]
            lo = np.r_[self.lo, bearing + dyaw - 1.2]
            hi = np.r_[self.hi, bearing + dyaw + 1.2]
            x = least_squares(residual, x0, bounds=(lo, hi), max_nfev=40, loss="soft_l1")
            sols.append((float(np.sqrt(np.mean(residual(x) ** 2))), x))
        best = min(e for e, _ in sols)
        # a square seen from afar fits two mirrored yaws almost equally well: take the one nearer the circuit's way
        good = [(e, x) for e, x in sols if e < best + 0.4]
        err, x = max(good, key=lambda s: abs(float(self.prior_normal(s[1][:3]) @ np.array(
            [math.cos(s[1][3]), math.sin(s[1][3]), 0.0]))) - 0.2 * s[0])
        return x[:3], float(x[3]), err

    def number_of(self, rgb, center, yaw, cam_pos, C):
        """The gate's number from its tag cells and the yaw of its front, or (None, None). Only the face towards
        the camera can be read (the cells are on the front; read from the back the order would reverse)."""
        for y in (yaw, yaw + math.pi):
            if float(np.dot(cam_pos[:2] - center[:2], [math.cos(y), math.sin(y)])) > -0.3:
                continue                          # the camera is not in front of this face
            p = self.cam.project(gate_world(center, y, self.tag), cam_pos, C)
            if p is None or np.any(p < 1) or np.any(p[:, 0] > W - 2) or np.any(p[:, 1] > H - 2):
                continue
            if np.min(np.linalg.norm(np.diff(p, axis=0), axis=1)) < 4.0:
                continue                          # cells too small to read reliably
            bits = []
            for u, v in p:
                px = subpix(rgb, float(u), float(v))
                white = px.min() > 55 and (px.max() - px.min()) < 0.35 * max(1, px.max())
                black = px.max() < 45
                bits.append(1 if white else 0 if black else -1)
            if -1 not in bits and all(bits[i] + bits[i + 4] == 1 for i in range(4)):
                num = sum(bits[i] << (3 - i) for i in range(4))
                if 1 <= num:
                    return num, y
        return None, None

    def gates(self, rgb, hsv, cam_pos, C, cmap: CourseMap):
        dets = self.detect(rgb, hsv, cam_pos, C, cmap)
        for d in dets:
            cmap.add_gate(d["center"], d["normal"], d["number"], 1.0 / max(d["dist"], 2.0) ** 2, d["dist"])
        return len(dets)

    def detect(self, rgb, hsv, cam_pos, C, cmap: CourseMap):
        """The gates in the image, fitted at the camera pose (cam_pos, C): [{center, yaw (the fit's), normal (the
        tag's front or the circuit's way), number (from the tag or None), dist, err (rms px)}]."""
        mask = in_range(hsv, *GATE_HSV)
        if mask.sum() < 30:
            return []
        out, fronts = [], []
        for _, q, model in self.quads(mask):
            center, yaw, err = self.fit(q, model, cam_pos, C)
            dist = float(np.linalg.norm(center - cam_pos))
            if err > 1.6 or dist > 30 or any(np.linalg.norm(center - f) < 0.5 for f in fronts):
                continue
            fronts.append(center)
            if dist < Track.NEAR and err > max(1.0, 0.015 * float(np.ptp(q[:, 0]))):
                continue                          # a near view must fit well (it replaces the far estimate)
            number, ytag = self.number_of(rgb, center, yaw, cam_pos, C) if dist < 6.0 else (None, None)
            if number is not None and number > cmap.n:
                number = None
            n = np.array([math.cos(ytag if ytag is not None else yaw), math.sin(ytag if ytag is not None else yaw), 0])
            if ytag is None and np.dot(n, self.prior_normal(center)) < 0:
                n = -n
            out.append({"center": center, "yaw": float(yaw), "normal": n, "number": number, "dist": dist,
                        "err": float(err)})
        return out

    def panels(self, hsv, cam_pos, C, cmap: CourseMap, spec):
        ob = spec["obstacles"]
        self.panel_views = []
        if not ob["count"]:
            return
        mask = closing(in_range(hsv, *PANEL_HSV), 5)
        for runs in sorted(components(mask), key=lambda c: -count(c))[:3]:
            if count(runs) < 150:
                continue
            ys = runs[:, 0]
            vmid = float(np.median(ys))
            rr = runs[np.abs(runs[:, 0] - vmid) <= 2]   # the panel's edges at one row (they are slanted lines)
            x0, x1 = int(rr[:, 1].min()), int(rr[:, 2].max())
            if x1 - x0 < 6 or x0 <= 1 or x1 >= W - 2:
                continue
            rl, rr = self.cam.ray(x0, vmid, C), self.cam.ray(x1 + 1, vmid, C)
            bl, br = math.atan2(rl[1], rl[0]), math.atan2(rr[1], rr[0])
            alpha = abs(wrap(bl - br))
            if alpha < 0.01:
                continue
            d = (ob["width_m"] / 2) / math.tan(alpha / 2)
            mid = wrap(br + wrap(bl - br) / 2)
            guess = cam_pos[:2] + d * np.array([math.cos(mid), math.sin(mid)])
            if not (self.lo[0] < guess[0] < self.hi[0] and self.lo[1] < guess[1] < self.hi[1]):
                continue                          # not inside the hall: a bad range estimate
            obs = (cam_pos[:2].copy(), bl, br)
            cl, best = None, 8.0
            for p in cmap.panels:                 # the two panels stand on opposite legs of the circuit
                dd = float(np.linalg.norm(p["center"][:2] - guess))
                if dd < best:
                    cl, best = p, dd
            if cl is None:
                if len(cmap.panels) >= ob["count"] + self.PANEL_SPARE:
                    weak = min(cmap.panels, key=lambda p: len(p["obs"]))
                    if len(weak["obs"]) > 3:
                        continue                  # every candidate is well seen: a stray blob
                    cmap.panels = [p for p in cmap.panels if p is not weak]   # one seen once or twice makes room
                # across the course: square to the circuit's typical loop there (an ellipse round the hall's centre)
                rel = guess - self.centre
                th = math.atan2(rel[1] / 9.0, rel[0] / 17.5)
                prior = math.atan2(9.0 * math.cos(th), -17.5 * math.sin(th)) + math.pi / 2
                cl = {"center": np.r_[guess, ob["height_m"] / 2], "dir": None, "obs": [], "known": False,
                      "prior": prior}
                cmap.panels.append(cl)
            elif len(cl["obs"]) >= 12 and cl.get("rms", 1.0) < 0.03 and cl["dir"] is not None:
                r = self._panel_res(cl["center"][:2], cl["dir"], ob["width_m"], [obs])
                if float(np.max(np.abs(r))) > 0.08:
                    cl["miss"] = cl.get("miss", 0) + 1
                    if cl["miss"] < 8:
                        continue                  # an edge off a well-fitted panel: a partial view, not the panel
                cl["miss"] = 0
            if (cl["dir"] is not None and len(cl["obs"]) >= self.PANEL_FIX_OBS and cl.get("rms", 1.0) < 0.03
                    and not cl.get("known")):
                self.panel_views.append((cl["center"][:2].copy(), np.asarray(cl["dir"][:2], float).copy(), bl, br))
            elif cl.get("known") and cl["dir"] is not None:
                self.panel_views.append((cl["center"][:2].copy(), np.asarray(cl["dir"][:2], float).copy(), bl, br))
            cl["obs"].append(obs)
            if len(cl["obs"]) > 60:
                del cl["obs"][10]                 # keep the first views (the widest baseline) and the latest
            self._solve_panel(cl, ob["width_m"])
        self._merge_panels(cmap)

    PANEL_SPARE = 2                               # candidate panels beyond the spec's count (a stray blob's estimate)
    PANEL_FIX_OBS = 12                            # revision 14: a panel seen this often (and well fitted) is a landmark
    panel_views: list = []                        # this image's views of landmark panels: (centre, dir, bl, br)

    @staticmethod
    def _panel_res(c, d, width, obs):
        e1, e2 = c + width / 2 * d[:2], c - width / 2 * d[:2]
        res = []
        for o, bl, br in obs:
            a1 = math.atan2(e1[1] - o[1], e1[0] - o[0])
            a2 = math.atan2(e2[1] - o[1], e2[0] - o[0])
            if wrap(a1 - a2) > 0:                # a1 is the left edge
                res += [wrap(a1 - bl), wrap(a2 - br)]
            else:
                res += [wrap(a2 - bl), wrap(a1 - br)]
        return np.array(res)

    @staticmethod
    def _merge_panels(cmap):
        """Two estimates of one panel (closer than 4 m) become one (the panels stand on opposite legs)."""
        keep = []
        for p in sorted(cmap.panels, key=lambda p: -len(p["obs"])):
            q = next((k for k in keep if np.linalg.norm(k["center"][:2] - p["center"][:2]) < 4.0), None)
            if q is None:
                keep.append(p)
            else:
                q["obs"] = (q["obs"] + p["obs"])[-60:]
        cmap.panels = keep

    @staticmethod
    def _solve_panel(cl, width):
        obs = cl["obs"]
        c = cl["center"][:2]
        prior = cl.get("prior")
        if cl["dir"] is None:
            o, bl, br = obs[-1]
            yaw0 = prior if prior is not None else math.atan2(c[1] - o[1], c[0] - o[0]) + math.pi / 2
        else:
            yaw0 = math.atan2(cl["dir"][1], cl["dir"][0])
        if prior is not None:                     # a panel's face is a line: its yaw is known up to pi
            d = wrap(yaw0 - prior)
            d = d - math.pi if d > math.pi / 2 else d + math.pi if d < -math.pi / 2 else d
            yaw0 = prior + d

        def residual(x):
            return Perception._panel_res(x[:2], np.array([math.cos(x[2]), math.sin(x[2])]), width, obs)
        x0 = np.r_[c, yaw0]
        lo_y, hi_y = (prior - 0.6, prior + 0.6) if prior is not None else (yaw0 - 1.6, yaw0 + 1.6)
        x0[2] = min(max(x0[2], lo_y + 1e-3), hi_y - 1e-3)
        x = least_squares(residual, x0, bounds=(np.r_[c - 6, lo_y], np.r_[c + 6, hi_y]), max_nfev=40,
                          loss="soft_l1" if len(obs) >= 8 else "linear")
        cl["center"] = np.r_[x[:2], cl["center"][2]]
        cl["dir"] = np.array([math.cos(x[2]), math.sin(x[2]), 0.0])
        cl["rms"] = float(np.sqrt(np.mean(residual(x) ** 2)))

    def shutters(self, hsv, cam_pos, C, cmap: CourseMap, spec, t_img, near):
        """Lateral positions of the moving shutters of the gates in `near` (numbers, mapped) at t_img."""
        mo = spec["moving_obstacles"]
        if not mo["count"]:
            return
        mask = in_range(hsv, *SHUTTER_HSV)
        if mask.sum() < 20:
            return
        comps = [c for c in components(mask) if count(c) >= 20]
        gmask = in_range(hsv, *GATE_HSV)
        for number in near:
            tr = cmap.by_number(number)
            if tr is None:
                continue
            if np.linalg.norm(tr.center - cam_pos) > 10.0:
                continue                          # too far for a clean measurement
            n = tr.normal
            lat = np.array([-n[1], n[0], 0.0])
            plane_p = tr.center + mo["gate_normal_offset_m"] * n
            pc = self.cam.project(plane_p[None, :], cam_pos, C)
            if pc is None:
                continue
            row = int(round(pc[0, 1]))
            if not 2 <= row <= H - 3:
                continue
            best = None
            for c in comps:
                rr = c[np.abs(c[:, 0] - row) <= 2]
                if not len(rr):
                    continue
                u0, u1 = float(rr[:, 1].min()), float(rr[:, 2].max()) + 1.0
                if u0 <= 0 or u1 >= W:
                    continue                      # cut by the image border
                lats = []
                for u in (u0, u1):
                    d = self.cam.ray(u, float(row), C)
                    den = float(np.dot(d, n))
                    if abs(den) < 0.15:
                        break
                    sdist = float(np.dot(plane_p - cam_pos, n)) / den
                    if sdist <= 0:
                        break
                    lats.append(float(np.dot(cam_pos + sdist * d - tr.center, lat)))
                if len(lats) != 2:
                    continue
                width = abs(lats[1] - lats[0])
                if abs(width - mo["width_m"]) > 0.3:
                    continue                      # not this gate's shutter (another one, nearer or further)
                lateral = 0.5 * (lats[0] + lats[1])
                if abs(lateral) > mo["amplitude_m"] + 0.3:
                    continue
                err = abs(width - mo["width_m"])
                if best is None or err < best[0]:
                    best = (err, lateral)
            if best is not None:
                lateral = best[1] - self._post_offset(gmask, row, tr, cam_pos, C)
                hist = cmap.shutter_obs.setdefault(number, [])
                if not hist or t_img - hist[-1][0] > 0.03:
                    hist.append((t_img, lateral))
                    del hist[:-120]
                    self._fit_shutter(cmap, number, mo)

    def _post_offset(self, gmask, row, tr, cam_pos, C):
        """How far (along the gate's lateral axis) the gate's posts seen in this image row lie from where the map puts
        them: the shutter's lateral position then counts from the posts themselves, not from the map's estimate."""
        xs = np.nonzero(gmask[row])[0]
        if not len(xs):
            return 0.0
        cut = np.nonzero(np.diff(xs) > 1)[0]
        runs = [(float(a), float(b)) for a, b in zip(np.r_[xs[0], xs[cut + 1]], np.r_[xs[cut], xs[-1]])]
        n = tr.normal
        lat = np.array([-n[1], n[0], 0.0])
        offs = []
        for side in (1.0, -1.0):
            e = side * (self.open / 2 + self.border / 2)
            p = self.cam.project((tr.center + e * lat)[None, :], cam_pos, C)
            if p is None:
                continue
            u_exp = p[0, 0]
            run = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - u_exp))
            u = 0.5 * (run[0] + run[1])
            if abs(u - u_exp) > 12 or run[1] - run[0] > 25:
                continue
            d = self.cam.ray(u + 0.5, float(row), C)
            den = float(np.dot(d, n))
            if abs(den) < 0.15:
                continue
            s = float(np.dot(tr.center - cam_pos, n)) / den
            if s <= 0:
                continue
            offs.append(float(np.dot(cam_pos + s * d - tr.center, lat)) - e)
        return float(np.mean(offs)) if offs else 0.0

    @staticmethod
    def _fit_shutter(cmap, number, mo):
        """The shutter's sinusoid (period within the spec's range, amplitude near the spec's) from its observations,
        robustly: a first fit, the observations far off it dropped (a frame read from a poor angle, or against an
        earlier, rougher map of the gate), a final fit; when all the observations do not fit, those of the last
        FIT_WINDOW longest periods alone."""
        data = np.array(cmap.shutter_obs[number])
        pmax = mo["period_range_s"][1]
        A = mo["amplitude_m"]

        def fit(ts, ys):
            best = None
            for period in np.linspace(*mo["period_range_s"], 81):
                om = 2 * math.pi / period
                B = np.column_stack([np.sin(om * ts), np.cos(om * ts), np.ones(len(ts))])
                coef = np.linalg.lstsq(B, ys, rcond=None)[0]
                amp = math.hypot(coef[0], coef[1])
                rms = float(np.sqrt(np.mean((B @ coef - ys) ** 2)))
                score = rms + 0.3 * abs(amp - A)
                if best is None or score < best[0]:
                    best = (score, om, coef, rms, amp)
            return best

        def robust(d):
            if len(d) < 10 or d[-1, 0] - d[0, 0] < 0.7 * pmax:
                return None                       # less than most of a period: the period is not determined
            ts, ys = d[:, 0], d[:, 1]
            out = fit(ts, ys)
            _, om, coef, _, _ = out
            res = np.abs(coef[0] * np.sin(om * ts) + coef[1] * np.cos(om * ts) + coef[2] - ys)
            keep = res < max(0.15, 3.0 * float(np.median(res)))
            if not keep.all() and keep.sum() >= max(10, 0.6 * len(ts)) and ts[keep][-1] - ts[keep][0] >= 0.7 * pmax:
                out = fit(ts[keep], ys[keep])
            return out if out[3] < 0.12 and abs(out[4] - A) < 0.25 else None
        got = robust(data)
        if got is None:
            got = robust(data[data[:, 0] >= data[-1, 0] - Perception.FIT_WINDOW * pmax])
        if got is not None:
            cmap.shutter_model[number] = (got[1], got[2], got[3])


def shutter_lateral(model, t):
    om, coef, _ = model
    return coef[0] * math.sin(om * t) + coef[1] * math.cos(om * t) + coef[2]


# ------------------------------------------------------------------------------------------------ planning
def spline_open(P, ds=0.12):
    """A centripetal Catmull-Rom spline through the points P (no loops or overshoots between unevenly spaced
    points); the end tangents come from reflected end points."""
    P = np.asarray(P, float)
    keep = [P[0]]
    for p in P[1:]:
        if np.linalg.norm(p - keep[-1]) > 1e-6:
            keep.append(p)
    P = np.array(keep)
    if len(P) < 2:
        return P
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        t1 = math.sqrt(float(np.linalg.norm(p1 - p0)))
        t2 = t1 + math.sqrt(float(np.linalg.norm(p2 - p1)))
        t3 = t2 + math.sqrt(float(np.linalg.norm(p3 - p2)))
        k = max(2, int(np.linalg.norm(p2 - p1) / ds))
        for t in t1 + (t2 - t1) * np.arange(k) / k:
            a1 = ((t1 - t) * p0 + t * p1) / t1
            a2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
            a3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
            b1 = ((t2 - t) * a1 + t * a2) / t2
            b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1)
            out.append(((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1))
    out.append(P[-1])
    return np.array(out)


def resample(path, step):
    """The polyline `path` at equal arc-length steps (its first and last points kept)."""
    path = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-6:
        return np.vstack([path[0], path[0] + [step, 0, 0], path[0] + [2 * step, 0, 0]])
    q = np.r_[np.arange(0.0, s[-1], step), s[-1]]
    return np.column_stack([np.interp(q, s, path[:, i]) for i in range(3)])


class Planner:
    """Racing line through the next gates (pre, centre, post along each gate's normal; round the panels), a speed
    profile from the curvature, pure pursuit, and shutter timing."""

    A_LAT, A_ACC, A_DEC = 12.0, 7.0, 7.0           # the speed study (screening report): the fastest setting whose
    PRE = 1.6                                     # truth variant still wins every event at every level
    STEP = 0.1
    V_GATE = 14.0
    V_FAR, FAR_M = 5.0, 8.0                       # m/s within m of a gate seen only from afar (Track.NEAR)
    MOVED_M, MOVED_DEG = 0.25, 4.0                # the next gate's estimate moved this much: rebuild the line now
    LEAD_S = 0.3
    K_CROSS = 2.5
    HOLD = 5.0                                    # m before a shutter gate: the whole frame stays in view (uptilt)
    YIELD_S = 0.6                                 # s of clear shutter before a crossing, per place back in the file
    CROSS_Y = 0.2                                 # m: a shutter gate may be crossed this far off its centre

    def __init__(self, spec, vmax):
        self.spec, self.vmax = spec, float(vmax)
        mo = spec["moving_obstacles"]
        self.shutter_gates = set(mo["gate_numbers"]) if mo["count"] else set()
        self.shutter_margin = mo["width_m"] / 2 + 0.19 + 0.15 if mo["count"] else 0.0
        self.cross_off = {}                       # gate number -> lateral offset of the crossing (shutter gates)
        b = spec["arena_bounds_m"]                # waypoints stay 1.5 m inside the safety line
        self.lo = np.array([b["x"][0] + 1.5, b["y"][0] + 1.5, b["z"][0] + 0.6])
        self.hi = np.array([b["x"][1] - 1.5, b["y"][1] - 1.5, b["z"][1] - 0.8])
        self.hold = None
        self.exit_for = None                      # the crossing count whose exit point is still to be flown
        self.centres = []
        self.line = self.vprof = self.ds = None
        self.line_passed, self.line_t, self.j, self.special = -1, -1.0, 0, False
        self.line_gate, self.far = None, []
        self.hold_extra = 0.0                     # m beyond HOLD (shared heats: one hold point per start rank)
        self.ahead = []                           # shared heats: the drones in view [(position, velocity)] at the
                                                  # command's effect time (Reference.act from its Traffic)
        self.queue = 0                            # how many of them wait before the next shutter gate (yield_rank)
        self.corr = np.zeros(3)                   # the last command's pull back onto the line (Traffic.adjust)
        self.busy_until = -1.0                    # shared heats: the next shutter gate's approach is someone else's
        self.rank = 0                             # its place in a shared heat's single file
        self.shared = False                       # a shared heat (other drones in the airspace)
        self.los_hold = False                     # revision 14 (own estimate): hold on the line of sight, look at the gate
        self.pos = None                           # the drone's position at this command (for los_hold)

    def points(self, pos, cmap: CourseMap, passed, upcoming=3):
        """Waypoints from pos through the next `upcoming` crossings; None if the next gate is unknown."""
        pts = [pos.copy()]
        self.centres, self.far = [], []
        prev = cmap.by_number((passed - 1) % cmap.n + 1) if passed else None
        last = None
        if prev is not None and self.exit_for == passed:   # leave the gate just passed along its axis first
            sx = float(np.dot(pos - prev.center, prev.normal))
            if sx < 1.0:
                pts.append(prev.center + 1.6 * prev.normal)
            else:
                self.exit_for = None
        for j in range(upcoming):
            k = passed + j
            if k >= cmap.total:
                break
            num = k % cmap.n + 1
            tr = cmap.by_number(num)
            if tr is None:
                if j == 0:
                    return None
                break
            c, n = tr.center, tr.normal
            back = prev.center if prev is not None else pts[0]
            if j == 0 and prev is not None and float(np.dot(n[:2], (c - back)[:2])) < 0:
                tr.normal = -tr.normal            # a gate's front faces the previous gate (the circuit's rule)
                n = tr.normal
            if tr.near_w == 0 and not cmap.exact:     # a far estimate's yaw is poor: approach along the leg
                leg = c - (prev.center if prev is not None else pos)
                if np.linalg.norm(leg[:2]) > 1.0:
                    n = np.array([leg[0], leg[1], 0.0]) / float(np.linalg.norm(leg[:2]))
            if self.cross_off.get(num):
                c = c + self.cross_off[num] * np.array([-n[1], n[0], 0.0])
            ref0 = prev.center + 1.6 * prev.normal if prev is not None else pos
            for p in cmap.solid_panels(self.spec["obstacles"]["count"]):
                pc = p["center"]
                # a panel on the segment from the previous gate to this one, or from where the line now starts
                # (the drone off the leg after a search) to this one
                for ref in ((ref0, pts[-1]) if j == 0 else (ref0,)):
                    seg = c - ref
                    tpar = float(np.dot(pc[:2] - ref[:2], seg[:2]) / max(np.dot(seg[:2], seg[:2]), 1e-9))
                    foot = ref[:2] + tpar * seg[:2]
                    if 0.1 < tpar < 0.9 and np.linalg.norm(pc[:2] - foot) <= self.spec["obstacles"]["width_m"] / 2 + 1.5:
                        break
                else:
                    continue                      # the panel is not across this leg
                d = p["dir"]
                half = self.spec["obstacles"]["width_m"] / 2 + 1.4
                ends = [pc + half * d, pc - half * d]
                goal = c - 2.0 * n
                e = min(ends, key=lambda q: np.linalg.norm(q[:2] - ref[:2]) + np.linalg.norm(goal[:2] - q[:2]))
                z = 0.5 * (ref[2] + c[2])
                u = np.array([-d[1], d[0], 0.0])  # the panel's normal, along the way through
                if float(u[:2] @ seg[:2]) < 0:
                    u = -u
                for off in (-1.5, 0.0, 1.5):
                    q = e + off * u
                    q = np.array([q[0], q[1], z])
                    if j > 0 or np.dot(q - pos, u) > 0.3:
                        pts.append(q)
            s = float(np.dot(pos - c, n)) if j == 0 else -10.0
            back = pts[-1]
            din = c - back
            cin = float(np.dot(din[:2], n[:2]) / max(np.linalg.norm(din[:2]), 1e-6))
            pre = min(1.4 + 2.5 * (1.0 - max(cin, -1.0)), 3.5)
            nxt = cmap.by_number((k + 1) % cmap.n + 1) if k + 1 < cmap.total else None
            post = 1.4
            if nxt is not None:
                dout = nxt.center - c
                cout = float(np.dot(dout[:2], n[:2]) / max(np.linalg.norm(dout[:2]), 1e-6))
                post = min(1.2 + 2.5 * (1.0 - max(cout, -1.0)), 3.5)
            off_v = (pos - c) - s * n if j == 0 else np.zeros(3)
            off = float(np.linalg.norm(off_v))
            self.centres.append(c)
            self.far.append(tr.near_w == 0 and not tr.exact and not cmap.exact)
            lat = np.array([-n[1], n[0], 0.0])
            side = 1.0 if float(off_v @ lat) >= 0 else -1.0
            w = self.spec["gates"]["opening_width_m"] / 2 + 1.6
            if j == 0 and s > 0.3 and off < 2.5 and s < 5.0:   # just past the plane, not counted: round the frame
                pts += [c + max(s, 2.0) * n + side * w * lat, c - 2.5 * n + side * w * lat, c - 2.5 * n]
                s = -2.5
                self.special = True
            elif j == 0 and s > -0.4 and off >= 2.5:   # on the gate's back side, well off its axis: come round
                pts += [c - 0.5 * n + side * max(w, min(off, 4.0)) * lat, c - 3.0 * n]
                s = -3.0
                self.special = True
            elif j == 0 and s > -0.4 and off > 0.45:
                pts.append(c - 1.6 * n)               # at the plane but off its axis: back out and line up
                self.special = True
            elif j == 0 and 0.9 < off < 3.0 and -s < 0.6 + 0.8 * off:
                pts.append(c - (1.5 + 1.2 * off) * n)   # too close for how far off the axis it is: line up first
                self.special = True
            elif s < -pre - 0.2 or (s < -0.4 and off > 0.35 + 0.25 * abs(s)):
                if s < -pre - 4.0 and float(np.linalg.norm((pts[-1] - c)[:2])) > pre + 4.0:
                    pts.append(c - (pre + 2.5) * n)   # line up (height too) well before the gate
                pts.append(c - min(pre, max(abs(s) - 0.2, 0.6)) * n if s > -pre - 0.2 else c - pre * n)
            if s < -0.05:
                pts.append(c.copy())
            pts.append(c + post * n)
            prev, last = tr, (c, n)
        if len(pts) == 1 and last is not None:
            pts.append(last[0] + 3 * last[1])
        lo, hi = self.lo, self.hi
        centres = [tuple(c) for c in self.centres]
        keep = [pts[0]]
        for p in pts[1:]:                         # a waypoint right at the drone would kink the line's start
            if tuple(p) not in centres and len(keep) == 1 and np.linalg.norm(p - pts[0]) < 1.2:
                continue
            keep.append(np.clip(p, lo, hi))
        pts = keep if len(keep) > 1 else pts
        if passed >= cmap.total:
            return None
        return pts

    def profile(self, path, v0):
        """Speed along a path resampled every STEP m: the curvature (heading change over +-K samples) limits the
        lateral acceleration; forward / backward passes limit the acceleration and the braking."""
        n = len(path)
        ds = np.full(n, self.STEP)
        K = 3
        idx = np.arange(n)
        a, b = np.clip(idx - K, 0, n - 1), np.clip(idx + K, 0, n - 1)
        t1 = path[np.clip(idx, 1, n - 1)] - path[a]
        t2 = path[b] - path[np.clip(idx, 0, n - 2)]
        n1 = np.linalg.norm(t1, axis=1)
        n2 = np.linalg.norm(t2, axis=1)
        cosang = np.sum(t1 * t2, axis=1) / np.maximum(n1 * n2, 1e-9)
        ang = np.arccos(np.clip(cosang, -1.0, 1.0))
        kap = ang / np.maximum(0.5 * (n1 + n2), 1e-3)
        v = np.minimum(self.vmax, np.sqrt(self.A_LAT / np.maximum(kap, 1e-6)))
        v[0] = min(v[0], max(v0, 0.5))
        for i in range(1, len(v)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * self.A_ACC * ds[i - 1]))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * self.A_DEC * ds[i]))
        return v, ds

    def command(self, pos, vel, yaw, cmap: CourseMap, passed, t_now, cap=None):
        self.pos = np.asarray(pos, float)
        return self._command(pos, vel, yaw, cmap, passed, t_now, cap)

    def _command(self, pos, vel, yaw, cmap: CourseMap, passed, t_now, cap=None):
        """((velocity, look yaw), mode) or None when the next gate is unknown. The line through the next gates is
        rebuilt when a gate is passed and every 0.5 s (the map improves); between rebuilds the drone tracks it: the
        closest point, the line's velocity LEAD_S ahead and a pull back onto the line."""
        speed = float(np.linalg.norm(vel))
        nxt = cmap.by_number(passed % cmap.n + 1) if passed < cmap.total else None
        if nxt is not None and self.line_gate is not None and self.line is not None and (
                float(np.linalg.norm(nxt.center - self.line_gate[0])) > self.MOVED_M
                or float(nxt.normal @ self.line_gate[1]) < math.cos(math.radians(self.MOVED_DEG))):
            self.special = True                   # the near view moved the next gate: the old line misses it
        if self.line is None or passed != self.line_passed or t_now - self.line_t > 0.5 or self.special:
            self.special = False
            pts = self.points(pos, cmap, passed)
            if pts is None:
                self.line = None
                return None
            path = resample(spline_open(pts), self.STEP)
            if len(path) < 4:
                path = resample(np.vstack([pos, pts[-1]]), self.STEP)
            v, ds = self.profile(path, max(speed, 1.0))
            self.line, self.vprof, self.ds = path, v, ds
            self.line_passed, self.line_t = passed, t_now
            self.line_gate = None if nxt is None else (nxt.center.copy(), nxt.normal.copy())
            half = max(4, len(path) // 2)
            self.j = int(np.argmin(np.linalg.norm(path[:half] - pos, axis=1)))
        path, ds = self.line, self.ds
        lo, hi = self.j, min(len(path), self.j + 80)
        j = lo + int(np.argmin(np.linalg.norm(path[lo:hi] - pos, axis=1)))
        self.j = j
        v = self.vprof.copy()
        vmax = self.vmax if cap is None else min(self.vmax, cap)
        mode = "race"
        num = passed % cmap.n + 1                 # shutter timing on the next gate
        tr = cmap.by_number(num)
        if num in self.shutter_gates and tr is not None:
            s_gate = float(-np.dot(pos - tr.center, tr.normal))
            if s_gate > -0.2:
                model = cmap.shutter_model.get(num)
                wait = model is None
                w0 = self.wait_t0.get(num) if self.wait_num == num else None
                self.impatient = (self.shared and w0 is not None and t_now - w0 > self.WAIT_GIVEUP_S)
                if self.shared and not self.impatient and self.queue_ahead(tr, pos):
                    self.busy_until = t_now + self.ZONE_CLEAR_S   # another drone in the approach: it goes first
                if self.shared and not self.impatient and t_now < self.busy_until and s_gate > 1.5:
                    wait = True
                if not wait:
                    cap2, wait, y = self._shutter_cap(path[j:], v[j:], ds[j:], tr, model, t_now, s_gate, num)
                    if y != self.cross_off.get(num, 0.0) and s_gate > 1.5:
                        self.cross_off[num] = y           # cross on the other side: rebuild the line
                        self.special = True
                    if not wait and cap2 is not None:
                        vmax = min(vmax, cap2)
                        mode = "timed"
                if not wait:
                    self.wait_num = None                  # going: the wait clock restarts at the next wait
                if wait:
                    if self.wait_num != num:              # revision 20: how long it has waited for this gate
                        self.wait_num, self.wait_t0 = num, {num: t_now}
                    hold = self._hold_point(tr, cmap, pos)
                    ih = j + int(np.argmin(np.linalg.norm(path[j:] - hold, axis=1)))
                    if np.linalg.norm(hold - pos) < 2.0 or ih <= j + 5 or s_gate < float(tr.center @ tr.normal
                                                                                         - hold @ tr.normal):
                        return self._hold(pos, vel, hold, tr), "wait_model" if model is None else "wait_window"
                    v[ih:] = 0.0                  # on the line until the hold point: stop there
                    mode = "to_hold"
        v = np.minimum(v, vmax)
        for c, far in zip(self.centres, self.far):   # through a gate at most V_GATE; towards a gate seen only from
            near = np.linalg.norm(path - c, axis=1) < 2.0     # afar (no near view yet: its estimate may be a metre
            v[near] = np.minimum(v[near], self.V_GATE)        # off) at most V_FAR within FAR_M, so that the line can
            if far:                                           # still turn when the near view corrects it
                close = np.linalg.norm(path - c, axis=1) < self.FAR_M
                v[close] = np.minimum(v[close], self.V_FAR)
        for i in range(len(v) - 2, j - 1, -1):    # brake for it in time
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * self.A_DEC * ds[i]))
        n = len(path)
        k = min(n - 1, j + int(self.LEAD_S * max(speed, 1.0) / self.STEP))
        t = path[min(n - 1, k + 1)] - path[max(0, k - 1)]
        t = t / max(float(np.linalg.norm(t)), 1e-9)
        corr = self.K_CROSS * (path[j] - pos)
        cn = float(np.linalg.norm(corr))
        if cn > 2.5:
            corr *= 2.5 / cn
        if j >= n - 2:                            # the end of the line: hold there
            cmd = 1.5 * (path[-1] - pos)
            self.corr = np.zeros(3)
        else:
            cmd = (float(v[k]) if mode == "to_hold" else max(float(v[k]), 0.8)) * t + corr
            self.corr = corr                      # the pull back onto the line (Traffic.adjust keeps it)
        look = math.atan2(t[1], t[0])
        return (cmd, look), mode

    QUEUE_GAP_M = 3.0                             # shared heats: wait this far behind a drone seen in the approach

    ZONE_LAT_M, ZONE_CLEAR_S = 3.0, 1.0           # a shutter gate's approach: one drone at a time
    WAIT_GIVEUP_S = 20.0                          # revision 20: waiting this long for one shutter gate (in a shared
    wait_num, wait_t0, impatient = None, {}, False   # heat), it stops yielding (queue, start rank) and takes the next
                                                  # window as the first in line (the heats of 11-02 stalled 40 s+)
    HOLD_SIDE_M = 1.0                             # shared heats: a hold point this far beside the axis (rank > 0)
    HOLD_EXTRA_MAX = 2.5                          # revision 20: at most this much further back by the start rank
                                                  # (further, the shutter is too small in the image to time it)
    HOLD_MAX_M, HOLD_CLEAR_M = 10.0, 3.0          # a hold point at most this far before its gate, this far from any
                                                  # other gate's centre

    def queue_ahead(self, tr, pos):
        """Shared heats (revision 14): the drones in view in the approach of shutter gate tr (within ZONE_LAT_M of its
        axis, from 1.5 m past its plane to 12 m before it, nearer the gate than this drone): their distances before
        the gate. The approach is one lane: this drone waits behind them until it has been clear ZONE_CLEAR_S."""
        c, n = tr.center, tr.normal
        me = float((c - pos) @ n)
        out = []
        for q, vq in self.ahead:
            d = float((c - q) @ n)
            lat = float(np.linalg.norm((q - c) + d * n))
            if -1.5 < d < 12.0 and lat < self.ZONE_LAT_M and d < me - 0.3:
                out.append(d)
        return sorted(out)

    def _hold_point(self, tr, cmap, pos=None):
        """Where to wait for a shutter: HOLD m before the gate on its axis (shared heats: further back by the start
        rank, and QUEUE_GAP_M behind the last drone seen waiting there), nearer when a panel stands there."""
        c, n = tr.center, tr.normal
        impatient = getattr(self, "impatient", False)
        dist = self.HOLD + (0.0 if impatient else min(self.hold_extra, self.HOLD_EXTRA_MAX))
        if self.los_hold and tr.near_w == 0.0 and self.pos is not None:
            # revision 14: a gate seen only from afar has an uncertain axis (a far fit's yaw can be off by tens of
            # degrees): wait on the line of sight to it, where it stays in view and the near views fix its axis
            los = c - self.pos
            los[2] = 0.0
            n = los / max(float(np.linalg.norm(los)), 1e-9)
        side = np.zeros(3)
        if self.shared and self.rank:             # its own spot: further back by its start rank and to one side
            lat = np.array([-n[1], n[0], 0.0])    # (odd ranks left, even ranks right): two copies' spots stay apart
            side = self.HOLD_SIDE_M * (1.0 if self.rank % 2 else -1.0) * lat   # even when their gate maps differ
        if self.shared and pos is not None and not impatient:
            q = self.queue_ahead(tr, pos)
            self.queue = len(q)
            if q:                                 # behind the last one in the approach, never back from where it is
                me = float((c - pos) @ n)         # now and never sideways (a drone behind or beside it is out of view)
                dist = max(dist, min(max(q[-1], 0.0) + self.QUEUE_GAP_M, me))
                off = (pos - c) - float((pos - c) @ n) * n
                side = np.array([off[0], off[1], 0.0])
        ob = self.spec["obstacles"]
        for p in cmap.solid_panels(ob["count"]):
            sp = float((c - p["center"]) @ n)     # how far before the gate the panel stands along its axis
            if 0.0 < sp < self.HOLD + 1.5:
                q = c - sp * n
                along = abs(float((p["center"][:2] - q[:2]) @ p["dir"][:2]))
                if along < ob["width_m"] / 2 + 1.5:
                    dist = min(dist, max(2.5, sp - 1.3))
        dist = min(dist, self.HOLD_MAX_M)
        for t in cmap.tracks:                     # never wait in or right next to another gate's opening
            if t is tr or t.number == tr.number:
                continue
            while dist > self.HOLD and float(np.linalg.norm(c - dist * n + side - t.center)) < self.HOLD_CLEAR_M:
                dist -= 0.5
        hp = c - dist * n + side
        if self.los_hold:                         # revision 14: the longer hold distance must stay in the hall
            for _ in range(12):
                if np.all(hp >= self.lo) and np.all(hp <= self.hi):
                    break
                dist = max(2.5, dist - 0.5)
                hp = c - dist * n + side
            hp = np.clip(hp, self.lo, self.hi)
        return hp

    def _hold(self, pos, vel, point, tr):
        """To the hold point and stay there. In a shared heat, past it towards the gate (an overshoot), it brakes and
        lines up sideways instead of backing up along the axis (another drone may be close behind, out of its view),
        unless it is within BACK_M of the gate's plane."""
        v = 1.6 * (point - pos) - 0.4 * vel
        n = tr.normal
        over = float((pos - point) @ n)               # how far past the hold point, towards the gate
        if self.shared and over > 0 and float((tr.center - pos) @ n) > self.BACK_M:
            v = v - min(float(v @ n), 0.0) * n        # no backing up along the axis
        nv = float(np.linalg.norm(v))
        if nv > 3.0:
            v *= 3.0 / nv
        if self.shared and math.hypot(float(v[0]), float(v[1])) > self.LOOK_V:
            return v, math.atan2(float(v[1]), float(v[0]))   # moving to the hold point: look where it flies (a drone
                                                             # there is in view); near it, at the gate (the shutter)
        if self.los_hold:                         # revision 14: keep the gate in view (camera fixes) while waiting
            d = tr.center - pos
            return v, math.atan2(d[1], d[0])
        return v, math.atan2(n[1], n[0])

    LOOK_V = 1.0                                  # m/s: faster than this towards a hold point, it looks where it flies

    BACK_M = 2.5

    def _shutter_cap(self, path, v, ds, tr, model, t_now, s_gate, num):
        """(speed cap or None, wait?, lateral crossing offset) so that the drone crosses the shutter gate where and when
        the shutter is clear of it: through the centre or CROSS_Y to the side away from the shutter."""
        n = tr.normal
        rel = path - tr.center
        along = rel @ n
        i = int(np.argmax(along >= 0)) if np.any(along >= 0) else len(path) - 1
        tt = float(np.sum(ds[:i] / np.maximum(v[:i], 0.3)))
        dist = float(np.sum(ds[:i]))
        cur = self.cross_off.get(num, 0.0)
        order = [cur] + [y for y in (0.0, -self.CROSS_Y, self.CROSS_Y) if y != cur]

        def side(t, before):
            for y in order:
                if all(abs(shutter_lateral(model, t_now + t + dt) - y) >= self.shutter_margin
                       for dt in np.r_[np.arange(-0.45 - before, -0.1, 0.15), 0.0, 0.15, 0.3, 0.45, 0.55]):
                    return y
            return None
        # in a shared heat a copy further back in the file (rank > 0) crosses only where the shutter has been clear
        # YIELD_S x rank longer before it (the one ahead takes the window's start), if the shutter has such windows
        rank = max(self.rank, len(self.queue_ahead(tr, path[0]))) if self.shared else self.rank
        if getattr(self, "impatient", False):     # revision 20: waited WAIT_GIVEUP_S: the next window, first in line
            rank = 0
        for before in ((self.YIELD_S * rank, 0.0) if rank else (0.0,)):
            y = side(tt, before)
            if y is not None:
                return None, False, y
            for extra in np.arange(0.05, 8.0, 0.05):
                y = side(tt + extra, before)
                if y is not None:
                    need = dist / (tt + extra)
                    if need < 1.2 and s_gate < self.HOLD + self.hold_extra + 2.5:
                        return None, True, y
                    return max(need, 1.0), False, y
        return None, True, cur


# ------------------------------------------------------------------------------------------------ the pilot
class CeilingVO:
    """Revision 14: visual odometry on the hall's ceiling lights (bright, unsaturated blobs whose rays go steeply up).
    A blob is tracked from image to image (matched where its ceiling point, on the plane at the hall's height /spec
    hall_m, projects with the estimated motion); between two sightings dt apart the camera moved d = s1 r1 - s2 r2 (r =
    the world ray, s = its distance to the ceiling plane), which does not depend on where the estimate put the
    camera: the median d over the tracked lights / dt is a velocity measurement. Nothing of the lights' layout is
    assumed; a track is re-anchored every REANCHOR_S."""

    MATCH_PX, MIN_PX, MAX_TR = 10.0, 3, 24
    MIN_DT, REANCHOR_S = 0.12, 0.5
    SIGMA_D = 0.12                               # m: one track's displacement error (1.5 px at ~6 m, two ends)

    def __init__(self, spec, cam):
        self.cam = cam
        self.z = float(spec["hall_m"]["z"][1]) - 0.03
        self.tr = []                             # [X (3, the anchor's ceiling point), k1, ray1 (3), s1, z1, last k, (u, v)]

    def blobs(self, rgb):
        """Centroids (u, v) of the bright unsaturated blobs wholly inside the image; self.lines: the long thin ones'
        end points (light tubes)."""
        mx = rgb.max(axis=2).astype(np.int16)
        mn = rgb.min(axis=2).astype(np.int16)
        mask = (mn > 190) & (mx - mn < 40)
        self.lines = []
        if mask.sum() < self.MIN_PX:
            return []
        out = []
        for c in components(mask):
            n = count(c)
            if n < self.MIN_PX or n > 2500:
                continue
            ys, x0, x1 = c[:, 0], c[:, 1], c[:, 2]
            if x0.min() <= 0 or x1.max() >= W - 1 or ys.min() <= 0 or ys.max() >= H - 1:
                continue
            w = (x1 - x0 + 1).astype(float)
            cu, cv = float(np.sum(w * (x0 + x1) / 2.0) / w.sum()), float(np.sum(w * ys) / w.sum())
            out.append((cu, cv))
            if n >= 8:                            # the blob's principal axis: a light tube's direction
                xm = (x0 + x1) / 2.0
                vu = float(np.sum(w * ((xm - cu) ** 2 + (w * w - 1) / 12.0)) / w.sum())
                vv = float(np.sum(w * (ys - cv) ** 2) / w.sum())
                cov = float(np.sum(w * (xm - cu) * (ys - cv)) / w.sum())
                ev, evec = np.linalg.eigh(np.array([[vu, cov], [cov, vv]]))
                if ev[1] > 16.0 * max(ev[0], 0.05) and ev[1] > 25.0:
                    a = evec[:, 1] * math.sqrt(3.0 * ev[1])          # half length of a uniform bar
                    self.lines.append(((cu - a[0], cv - a[1]), (cu + a[0], cv + a[1])))
        return out

    SIGMA_YAW = math.radians(3.0)

    def heading(self, nav, k, Cw, cam):
        """Revision 14: the hall's light tubes run along its x axis (a Manhattan hall): a tube's direction on the
        ceiling, from the estimated attitude, measures the heading's error (modulo 180 degrees)."""
        phis = []
        for a, b in self.lines:
            ra, rb = self._ray(a, Cw), self._ray(b, Cw)
            if ra[2] < 0.3 or rb[2] < 0.3:
                continue
            pa = cam + ra * ((self.z - cam[2]) / ra[2])
            pb = cam + rb * ((self.z - cam[2]) / rb[2])
            d = pb - pa
            if math.hypot(d[0], d[1]) < 0.8:
                continue
            phi = math.atan2(d[1], d[0])
            phi = (phi + math.pi / 2) % math.pi - math.pi / 2       # the tube's direction modulo 180 degrees
            if abs(phi) < math.radians(20):
                phis.append(phi)
        if not phis:
            return False
        nu = np.array([-float(np.median(phis))])
        Hm = np.zeros((1, nav.NX))
        Hm[0, 8] = 1.0
        sg = self.SIGMA_YAW / math.sqrt(len(phis))
        S = Hm @ nav.P @ Hm.T + sg * sg
        if float(nu @ np.linalg.solve(S, nu)) > 16.0:
            return False
        K = np.linalg.solve(S, Hm @ nav.P).T
        nav.P = (np.eye(nav.NX) - K @ Hm) @ nav.P
        nav._apply(K @ nu, k)
        return True

    def _ray(self, uv, Cw):
        d = Cw @ np.array([(uv[0] - W / 2) / self.cam.f, (uv[1] - H / 2) / self.cam.f, 1.0])
        return d / np.linalg.norm(d)

    def update(self, rgb, nav, k):
        """True when the estimate moved."""
        bl = self.blobs(rgb)
        p, _v, Rb = nav.state_at(k)
        cam = p + Rb @ nav.mount
        Cw = Rb @ self.cam.c2b
        hmoved = self.heading(nav, k, Cw, cam) if self.lines else False
        if hmoved:
            p, _v, Rb = nav.state_at(k)
            cam = p + Rb @ nav.mount
            Cw = Rb @ self.cam.c2b
        self.tr = [t for t in self.tr if (k - t[5]) * nav.dt <= 0.3]
        used, ds = set(), []
        for t in self.tr:
            q = Cw.T @ (t[0] - cam)
            if q[2] < 0.5:
                continue
            uv = np.array([q[0] / q[2] * self.cam.f + W / 2, q[1] / q[2] * self.cam.f + H / 2])
            j, best = None, self.MATCH_PX
            for i, b in enumerate(bl):
                if i not in used:
                    e = math.hypot(b[0] - uv[0], b[1] - uv[1])
                    if e < best:
                        j, best = i, e
            if j is None:
                continue
            used.add(j)
            r2 = self._ray(bl[j], Cw)
            if r2[2] < 0.3:
                continue
            p1, _v1, _R1 = nav.state_at(t[1])
            z2 = t[4] + (cam[2] - (p1 + _R1 @ nav.mount)[2])   # the camera's height change: the estimate's, short term
            s2 = (self.z - z2) / r2[2]
            d_meas = t[3] * t[2] - s2 * r2              # camera displacement k1 -> k (world)
            dt = (k - t[1]) * nav.dt
            t[5], t[6] = k, bl[j]
            if dt >= self.MIN_DT:
                d_est = cam - (p1 + _R1 @ nav.mount)
                ds.append((d_meas - d_est, dt))
            if dt >= self.REANCHOR_S:                   # a new anchor for this light: keeps the baseline short
                s1 = (self.z - cam[2]) / r2[2]
                t[0], t[1], t[2], t[3], t[4] = cam + s1 * r2, k, r2, s1, cam[2]
        for i, b in enumerate(bl):
            if i in used or len(self.tr) >= self.MAX_TR:
                continue
            r = self._ray(b, Cw)
            if r[2] < 0.5:
                continue                          # not a ray steeply up to the ceiling (gate tags are white too)
            s1 = (self.z - cam[2]) / r[2]
            self.tr.append([cam + s1 * r, k, r, s1, cam[2], k, b])
        if len(ds) < 2:
            return hmoved
        nu = np.median(np.array([e[:2] / dt for e, dt in ds]), axis=0)    # horizontal velocity innovation
        dtm = float(np.median([dt for _, dt in ds]))
        sv = self.SIGMA_D / dtm / math.sqrt(len(ds)) + 0.05
        Hm = np.zeros((2, nav.NX))
        Hm[0, 3], Hm[1, 4] = 1.0, 1.0
        S = Hm @ nav.P @ Hm.T + np.eye(2) * sv * sv
        if float(nu @ np.linalg.solve(S, nu)) > 16.0:
            return hmoved
        K = np.linalg.solve(S, Hm @ nav.P).T
        nav.P = (np.eye(nav.NX) - K @ Hm) @ nav.P
        nav._apply(K @ nu, k)
        return True


class Pilot:
    """The reference pilot: perception (camera) or a given map (truth), the planner, a search when the next gate is
    not in the map yet, and the commands."""

    def __init__(self, spec, vmax=8.0, truth=None):
        self.spec = spec
        self.cam = Cam(spec)
        self.per = Perception(spec, self.cam)
        self.map = CourseMap(spec)
        self.vmax = float(vmax)
        self.plan = Planner(spec, vmax)
        self.passed = 0
        self.mode = "start"
        self.truth = truth
        if truth is not None:
            self._load_truth(truth)
        self.seeded = False
        self.last_z = None                        # the height of the last gate passed (the search keeps it)
        self.search_t0 = None                     # when the current search began
        self.nav = None                           # the state estimate (Reference sets it; revision 14)
        self.estimated = False                    # the telemetry has no position (revision 14): the map's frame drifts
        self.vo = CeilingVO(spec, self.cam) if self.USE_VO else None   # revision 14: visual odometry on the ceiling

    slot = 0                                      # the start slot of this heat (shared formats; set by Reference)
    USE_VO = True

    def _seed_gate1(self, robot):
        """/spec start: gate 1's centre relative to the start (5 m ahead alone, a shared start line further back and to
        the side), facing it (+x): gate 1 is known at the start."""
        if self.seeded or self.map.exact:
            return
        self.seeded = True
        start = np.asarray(robot["position"], float)
        offs = (self.spec.get("start") or {}).get("gate1_offset_m_by_slot") or [[5.0, 0.0, 0.0]]
        off = np.asarray(offs[min(int(self.slot or 0), len(offs) - 1)], float)
        t = Track(start + off, np.array([1.0, 0.0, 0.0]), 0.5, 1, float(np.linalg.norm(off)))
        t.confirmed = True
        t.exact = True                            # spec start: gate 1's centre and axis exactly
        self.map.tracks.append(t)

    def carry(self, old: "CourseMap"):
        """Start from the map of the unit before (the event's circuit is the same every unit; the wind, the gusts and
        the shutters' phases change): its numbered, confirmed gates other than gate 1 (exact from /spec start, seeded
        at the start) and its solid panels; the shutter models are not carried."""
        for t in old.tracks:
            if t.number is not None and t.confirmed and t.number != 1 and not t.exact:
                c = Track(t.center.copy(), t.normal.copy(), t.weight, t.number, t.min_dist)
                c.hits, c.near_w, c.confirmed = t.hits, t.near_w, True
                if self.estimated:                # revision 14: the last unit's map is in its drifted estimate's
                    c.hits, c.near_w = 1, 0.0     # frame: a guide only, the first near views of this unit re-map it
                    c.weight, c.min_dist = 1e-3, 30.0
                    c.carried = True
                self.map.tracks.append(c)
        for p in old.solid_panels(self.spec["obstacles"]["count"]):
            self.map.panels.append({**p, "center": p["center"].copy(), "dir": p["dir"].copy(), "obs": list(p["obs"])})

    def _load_truth(self, t):
        self.map.exact = True
        for k, (c, n) in enumerate(t["gates"]):
            self.map.tracks.append(Track(np.asarray(c, float), np.asarray(n, float), 1e6, k + 1))
        for p in t.get("panels", []):
            self.map.panels.append({"center": np.asarray(p["center"], float), "dir": np.asarray(p["dir"], float),
                                    "obs": [], "known": True})
        for s in t.get("shutters", []):
            om = 2 * math.pi / s["period"]
            A, ph = s["amplitude"], s["phase"]
            self.map.shutter_model[s["gate"]] = (om, (A * math.cos(ph), A * math.sin(ph), 0.0), 0.0)

    def command(self, obs, rgb, lead=0.0, img_tick=None):
        """(world velocity, yaw rate) for the state `obs` and its FPV image rgb. lead: the game seconds from the
        state to the step the command takes effect (the program's own compute and transport time, measured): the
        plan starts from the state rolled forward over it (the position along the velocity, the heading along the
        yaw rate); the perception keeps the state itself (the image's pose counts back from it). With a state
        estimate (self.nav, revision 14) obs["robot"] is the estimate, the image's pose is the estimate at img_tick
        (the control step the image shows) and the mapped gates in the image correct the estimate first."""
        robot = obs["robot"]
        self.plan.corr = np.zeros(3)              # set again by a racing-line command
        if int(obs["gates_passed"]) == 0 and float(obs["time_s"]) < 0.5:
            self._seed_gate1(robot)
        pos = np.asarray(robot["position"], float)
        vel = np.asarray(robot["velocity"], float)
        R = quat_matrix(robot["quaternion_wxyz"])
        yaw = math.atan2(R[1, 0], R[0, 0])
        t = float(obs["time_s"])
        passed = int(obs["gates_passed"])
        if passed != self.passed:
            if self.estimated and self.passed == 0 and not self.map.exact and not self.LOOP_DISTRIBUTE:
                g1 = self.map.by_number(1)
                if g1 is not None and g1.exact:
                    # revision 14: past gate 1 the map is in the estimate's own (drifting) frame; gate 1 becomes one
                    # of its gates, re-mapped by its next views (as a carried gate), so that the frame stays
                    # consistent round the loop
                    g1.exact, g1.weight, g1.near_w, g1.hits, g1.min_dist = False, 1e-3, 0.0, 3, 30.0
            for k in range(self.passed, passed):
                self.map.label_nearest(pos, vel, k % self.map.n + 1)
            if self.estimated and not self.map.exact and self.map.pairs_new:
                self.map.relax(fixed=(passed - 1) % self.map.n + 1)   # the gate just passed holds its place
            self.passed = passed
            self.plan.exit_for = passed
            self.plan.cross_off = {}
            self.last_z = float(pos[2])
        if rgb is not None and (self.nav is not None or not self.map.exact):
            if self.nav is not None and img_tick is not None:
                cam_pos, C = self.nav.camera_at(int(img_tick), self.cam.c2b)
            else:
                cam_pos, C = self.cam.pose(robot)
            hsv = rgb_to_hsv(rgb)
            dets = self.per.detect(rgb, hsv, cam_pos, C, self.map)
            moved = False
            self.n_imgs = getattr(self, "n_imgs", 0) + 1
            self.n_multi = getattr(self, "n_multi", 0) + (len(dets) >= 2)
            if self.nav is not None and img_tick is not None and len(dets) >= 2 and not self.map.exact:
                seen = []
                for d in dets:
                    trk = self._assoc(d)
                    if trk is not None and trk.number is not None and d["dist"] < 14.0:
                        seen.append((trk.number, d["center"].copy(), d["dist"]))
                self.map.add_pairs(seen)
            if self.nav is not None and img_tick is not None:
                self.t_img = t
                cam_pos, C, dets, moved = self._localize(dets, cam_pos, C, int(img_tick))
                if self.USE_EDGES:
                    gmask = in_range(hsv, *GATE_HSV)
                    with self.nav.lock:
                        for j in range(2):
                            moved = self._edge_fix(gmask, int(img_tick), (passed + j) % self.map.n + 1) or moved
                if self.vo is not None:
                    with self.nav.lock:
                        moved = self.vo.update(rgb, self.nav, int(img_tick)) or moved
                if moved:
                    robot = self.nav.robot(robot)
                    pos = np.asarray(robot["position"], float)
                    vel = np.asarray(robot["velocity"], float)
                    R = quat_matrix(robot["quaternion_wxyz"])
                    yaw = math.atan2(R[1, 0], R[0, 0])
            if not self.map.exact:
                q = 1.0
                if self.nav is not None:
                    # revision 14: a view counts in the map as much as the pose it was taken from is good: right after
                    # a camera fix (this image or a moment ago) fully, after seconds of dead reckoning little, and a
                    # view from an uncertain pose never replaces an estimate (Track.NEAR's rule)
                    b = 0.0 if moved else self.nav.blind_s()
                    q = 1.0 / (1.0 + (b / 0.3) ** 2)
                anch = getattr(self, "anchored", False)
                if anch:
                    q = self.ANCHOR_W
                for d in dets:
                    dist = d["dist"] if q >= 0.5 else max(d["dist"], Track.NEAR)
                    if anch and d["dist"] < 15.0:
                        dist = min(dist, Track.NEAR - 0.01)   # an anchored view counts as a near one
                    self.map.add_gate(d["center"], d["normal"], d["number"], q / max(d["dist"], 2.0) ** 2, dist)
                self.per.panels(hsv, cam_pos, C, self.map, self.spec)
                if self.nav is not None and img_tick is not None and self.per.panel_views:
                    w = float(self.spec["obstacles"]["width_m"])
                    items = []
                    for c, d, bl, br in self.per.panel_views:
                        d = d / max(float(np.linalg.norm(d)), 1e-9)
                        e1, e2 = c + w / 2 * d, c - w / 2 * d
                        a1 = math.atan2(e1[1] - cam_pos[1], e1[0] - cam_pos[0])
                        a2 = math.atan2(e2[1] - cam_pos[1], e2[0] - cam_pos[0])
                        left, right = (e1, e2) if wrap(a1 - a2) > 0 else (e2, e1)
                        items += [(left, bl), (right, br)]
                    with self.nav.lock:
                        self.nav.fix_bearings(int(img_tick), cam_pos, items)
                nxt = [k for k in ((passed + j) % self.map.n + 1 for j in range(2)) if k in self.plan.shutter_gates]
                if nxt:
                    self.per.shutters(hsv, cam_pos, C, self.map, self.spec, t - self.cam.lat, nxt)
                    self._validate_shutters(nxt, t - self.cam.lat, pos)
                self.map.merge()
        self._guess_next(pos, passed)
        if lead > 0:                              # plan from where the drone will be when the command takes effect
            pos = pos + vel * lead
            yaw = wrap(yaw + float(np.asarray(robot["angular_velocity_body"], float)[2]) * R[2, 2] * lead)
            t = t + lead
        cap = None if self.map.complete() else min(self.vmax, 4.5)
        blind = self.nav.blind_s() if self.nav is not None else 0.0
        if self.nav is not None and blind > self.BLIND_FREE_S:
            # revision 14: no camera fix for a while: slower, the longer the blinder (the estimate drifts)
            bc = max(self.BLIND_MIN_V, self.vmax - self.BLIND_DECEL * (blind - self.BLIND_FREE_S))
            cap = bc if cap is None else min(cap, bc)
        if self.nav is not None and passed > 0 and passed % self.map.n == 0:
            g1 = self.map.by_number(1)
            if g1 is not None and float(np.linalg.norm(g1.center - pos)) < self.G1_SLOW_M:
                # closing the loop on gate 1 (known exactly): the lap's drift is corrected on this approach
                cap = self.G1_V if cap is None else min(cap, self.G1_V)
        if self.nav is not None and self.nav.sigma_pos() > 0.25:
            nxt = self.map.by_number(passed % self.map.n + 1)
            if nxt is not None and float(np.linalg.norm(nxt.center - pos)) < 8.0:
                cap = 6.0 if cap is None else min(cap, 6.0)   # an uncertain estimate near a gate: not fast
        if self.nav is not None:
            jump = self.nav.recent_jump()
            if jump > self.JUMP_M:                # the estimate is re-anchoring (a loop closure, a new gate): slow
                jc = max(self.BLIND_MIN_V + 1.0, self.vmax * self.JUMP_M / jump)
                cap = jc if cap is None else min(cap, jc)
        out = self.plan.command(pos, vel, yaw, self.map, passed, t, cap)
        if out is None:
            v, look = self._search(pos, vel, yaw, t)
            self.mode = "search"
        else:
            self.search_t0 = None
            (v, look), self.mode = out
        if self.nav is not None and blind > self.REACQ_S:
            re = self._reacquire(pos, yaw, blind)
            if re is not None:
                v, look = re
                self.mode = "reacquire"
        v = self._panel_guard(pos, np.asarray(v, float))
        yr = float(np.clip(3.0 * wrap(look - yaw), -6.0, 6.0))
        return v, yr

    GUARD_S, GUARD_M, GUARD_DEC = 0.8, 0.7, 6.0   # look-ahead (s), clearance of the panel's face (m), braking (m/s^2)
    BLIND_FREE_S, BLIND_DECEL, BLIND_MIN_V = 0.4, 4.0, 2.0   # revision 14: speed while no camera fix comes
    G1_SLOW_M, G1_V = 15.0, 5.0                   # m, m/s: the loop-closing approach to gate 1
    JUMP_M = 0.4                                  # m of corrections in 0.6 s above which it slows down
    REACQ_S = 1.6                                 # s without a fix: stop and turn to a mapped gate to see it again

    def _reacquire(self, pos, yaw, blind=0.0):
        """(zero velocity, the look yaw of a mapped gate placed to be seen again) or None: the numbered gates 2.5-14 m
        away whose front or back faces the drone, the smallest turn first, the next one every REACQ_EACH_S without a
        fix; after them a slow turn round."""
        z = self.last_z if self.last_z is not None else 2.4
        hold = np.array([0.0, 0.0, 1.2 * (z - pos[2])])
        lo, hi = self.plan.lo + 1.0, self.plan.hi - 1.0
        inward = np.clip(pos, lo, hi) - pos       # near the safety line: drift back in while looking round
        hold[:2] += 0.8 * inward[:2]
        cands = []
        for tr in self.map.tracks:
            if tr.number is None or tr.hits < 3:
                continue
            d = tr.center - pos
            dist = float(np.linalg.norm(d[:2]))
            if not 2.5 < dist < 14.0:
                continue
            face = abs(float(tr.normal[:2] @ d[:2])) / max(dist, 1e-9)
            if face < 0.4:
                continue                          # seen edge-on: a poor fit
            ang = math.atan2(d[1], d[0])
            cands.append((abs(wrap(ang - yaw)) + 0.08 * dist, ang))
        cands.sort()
        i = int(max(0.0, blind - self.REACQ_S) // self.REACQ_EACH_S)
        if i < len(cands):
            return hold, cands[i][1]
        return hold, yaw + 1.2                    # none left: turn round slowly (1.2 rad ahead at 3 / s, clipped)

    REACQ_EACH_S = 1.2

    EDGE_N, EDGE_SEARCH, EDGE_SIGMA, EDGE_MIN = 8, 9, 2.0, 12
    EDGE_MAX_M, EDGE_MAX_SIGMA = 9.0, 1.2
    USE_EDGES = True

    def _edge_fix(self, gmask, k, num):
        """Revision 14: model-based edge tracking of the mapped gate `num` (a solid map gate 1-14 m away): its frame's
        outer and inner edges projected from the estimated pose at step k, each sample's nearest orange / not-orange
        transition along the edge's image normal (a shutter or the image's border hides some; the visible ones still
        count), the camera pose corrected by their offsets (a batch update). True when the estimate moved."""
        tr = self.map.by_number(num)
        if tr is None:
            return False
        s_map = self._landmark(tr)
        if s_map is None or s_map > self.SOLID_M:
            return False
        nav = self.nav
        p, _v, Rb = nav.state_at(k)
        mount, c2b, f = nav.mount, self.cam.c2b, self.cam.f
        cam = p + Rb @ mount
        dist = float(np.linalg.norm(tr.center - cam))
        if not 1.0 < dist < self.EDGE_MAX_M or nav.sigma_pos() > self.EDGE_MAX_SIGMA:
            return False                          # far, or the estimate too uncertain to know which edge is which
        yaw = math.atan2(tr.normal[1], tr.normal[0])
        srch = int(min(25, max(self.EDGE_SEARCH, 2.5 * f * nav.sigma_pos() / max(dist, 1.0))))   # wider when unsure
        segs = []
        for model, sign in ((self.per.outer, 1.0), (self.per.inner, -1.0)):
            P4 = gate_world(tr.center, yaw, model)
            for i in range(4):
                a, b = P4[i], P4[(i + 1) % 4]
                for j in range(self.EDGE_N):
                    u = (j + 0.5) / self.EDGE_N
                    segs.append((a + (b - a) * u, b - a, sign, P4.mean(axis=0)))
        X = np.array([q[0] for q in segs])

        def project(pp, RR):
            cc = pp + RR @ mount
            q = (c2b.T @ RR.T) @ (X - cc).T
            z = q[2]
            return np.stack([q[0] / np.maximum(z, 1e-6) * f + W / 2, q[1] / np.maximum(z, 1e-6) * f + H / 2], 1), z
        uv, z = project(p, Rb)
        # each sample's image normal, pointing away from the gate's centre for the outer edges, towards it inner ones
        res, rows, nrm = [], [], []
        for i, (Xi, dX, sign, Cg) in enumerate(segs):
            if z[i] < 0.5:
                continue
            u0, v0 = uv[i]
            if not (3 <= u0 < W - 3 and 3 <= v0 < H - 3):
                continue
            q1 = (c2b.T @ Rb.T) @ (Xi + 0.05 * dX - cam)
            if q1[2] < 0.5:
                continue
            t2 = np.array([q1[0] / q1[2] * f + W / 2 - u0, q1[1] / q1[2] * f + H / 2 - v0])
            nt = float(np.linalg.norm(t2))
            if nt < 1e-6:
                continue
            n2 = np.array([-t2[1], t2[0]]) / nt
            qc = (c2b.T @ Rb.T) @ (Cg - cam)
            if qc[2] > 0.5:
                cu = np.array([qc[0] / qc[2] * f + W / 2, qc[1] / qc[2] * f + H / 2])
                if float(n2 @ (np.array([u0, v0]) - cu)) * sign < 0:
                    n2 = -n2                      # outer: away from the centre; inner: towards it
            # the transition from the bar (orange, behind the edge) to outside (ahead of the edge) along n2
            best = None
            for d in range(-srch, srch + 1):
                ua, va = int(round(u0 + (d - 1) * n2[0])), int(round(v0 + (d - 1) * n2[1]))
                ub, vb = int(round(u0 + d * n2[0])), int(round(v0 + d * n2[1]))
                if not (0 <= ua < W and 0 <= va < H and 0 <= ub < W and 0 <= vb < H):
                    continue
                if gmask[va, ua] and not gmask[vb, ub]:
                    if best is None or abs(d - 0.5) < abs(best):
                        best = d - 0.5
            if best is None:
                continue
            res.append(best)
            rows.append(i)
            nrm.append(n2)
        if len(res) < self.EDGE_MIN:
            return False
        r = np.array(res, float)
        med = float(np.median(r))
        keep = np.abs(r - med) <= 3.0             # one consistent offset: the samples that agree with the median
        if keep.sum() < self.EDGE_MIN or abs(med) > max(6.0, 0.8 * srch):
            return False
        rows = np.array(rows)[keep]
        nrm = np.array(nrm)[keep]
        r = r[keep]
        Hj = np.zeros((len(r), nav.NX))
        eps = 1e-4
        base = uv[rows]
        for a in range(6):
            dp = np.zeros(3)
            dR = np.eye(3)
            if a < 3:
                dp[a] = eps
            else:
                w_ = np.zeros(3)
                w_[a - 3] = eps
                dR = rodrigues(w_)
            uv2, _ = project(p + dp, dR @ Rb)
            Hj[:, (0, 1, 2, 6, 7, 8)[a]] = np.sum((uv2[rows] - base) * nrm, axis=1) / eps
        # the measured edge is r px along n from the predicted one: the innovation r, the model d(proj . n)/dx
        sg = math.hypot(self.EDGE_SIGMA, f * s_map / max(dist, 1.0)) * math.sqrt(max(1.0, len(r) / 16.0))
        S = Hj @ nav.P @ Hj.T + np.eye(len(r)) * sg * sg
        try:
            m2 = float(r @ np.linalg.solve(S, r))
        except np.linalg.LinAlgError:
            return False
        if m2 > 3.0 * len(r):
            return False
        K = np.linalg.solve(S, Hj @ nav.P).T
        nav.P = (np.eye(nav.NX) - K @ Hj) @ nav.P
        nav.P = 0.5 * (nav.P + nav.P.T)
        nav._apply(K @ r, k)
        nav.last_fix_k = max(nav.last_fix_k or 0, k)
        tr.seen_t = self.t_img
        return True

    def _landmark(self, tr):
        """The map uncertainty (m) of a gate to localize from, or None: 0 for a gate known exactly (gate 1 from /spec
        start, the true course); a numbered gate seen at least 3 times by its nearest view's range and its views
        (the camera's range error grows with the square of the distance)."""
        if self.map.exact or tr.exact:
            return 0.0
        if tr.number is None or tr.hits < 3:
            return None
        if tr.near_w >= CourseMap.NEAR_SOLID:
            return self.SOLID_M                   # seen from near: the gate the drone flies through is where the map
                                                  # has it (the estimate follows the map; the map no longer moves)
        return min(2.0, 0.1 + 0.006 * tr.min_dist ** 2)

    SOLID_M = 0.15
    LOOP_DISTRIBUTE = True                        # gate 1 stays exact; the loop's drift is spread over the gates
    ANCHOR_W = 4.0                                # weight of a view anchored on a solid gate in the same image
    anchored = False
    SEEN_M = 12.0                                 # a gate seen nearer than this counts as seen (the pass counter)
    t_img = 0.0

    def _assoc(self, d):
        """The map's track for a detection: its number's, when the tag was read and the track is near; else the
        nearest within max(1.5 m, 12 % of the range)."""
        if d["number"] is not None:
            tr = self.map.by_number(d["number"])
            lost = self.nav is not None and (self.nav.sigma_pos() > 1.0 or self.nav.rejects >= 2)
            if tr is not None and (lost or np.linalg.norm(tr.center - d["center"]) < max(2.5, 0.2 * d["dist"])):
                return tr                         # (lost: the tag's number re-localizes, wherever the estimate is)
        best = None
        gate = max(1.5, 0.12 * d["dist"], 2.5 * self.nav.sigma_pos() if self.nav is not None else 0.0)
        for tr in self.map.tracks:
            e = float(np.linalg.norm(tr.center - d["center"]))
            if e < gate and (best is None or e < best[0]):
                best = (e, tr)
        return None if best is None else best[1]

    def _localize(self, dets, cam_pos, C, k):
        """The camera fixes of this image (the detections of solid mapped gates) into the estimate; the other
        detections (to be mapped) moved with the corrected camera pose. Returns (cam_pos, C, those detections,
        whether the estimate moved)."""
        fixes, rest = [], []
        self.anchored = False
        offs = []
        for d in dets:
            tr = self._assoc(d)
            if tr is not None and d["dist"] < self.SEEN_M:
                tr.seen_t = self.t_img
            s_map = None if tr is None else self._landmark(tr)
            if s_map is not None and s_map <= self.SOLID_M:
                offs.append(tr.center - d["center"])   # where the map has this gate, from where the view put it
                if not tr.exact and d["dist"] < Track.NEAR and d["err"] < 1.0:
                    # revision 14: a solid gate's position is frozen, its axis keeps learning from near views (a far
                    # fit's yaw can be tens of degrees off, and the shutter's lateral axis comes from it)
                    nf = np.array([math.cos(d["yaw"]), math.sin(d["yaw"]), 0.0])
                    if float(nf @ tr.normal) < 0:
                        nf = -nf
                    nn = 0.8 * tr.normal + 0.2 * nf
                    tr.normal = nn / max(float(np.linalg.norm(nn)), 1e-9)
            if s_map is not None:
                fixes.append((d["center"], d["yaw"], tr.center.copy(), math.atan2(tr.normal[1], tr.normal[0]),
                              d["dist"], d["err"], s_map))
            if s_map is None or s_map > self.SOLID_M:
                rest.append(d)                    # it also refines the map (from the corrected pose)
        if not fixes:
            return cam_pos, C, rest, False
        with self.nav.lock:
            corr = self.nav.fix(k, cam_pos, fixes)
        if corr is None:
            return cam_pos, C, rest, False
        dp, dpsi = corr
        Rz = _rz(dpsi)
        new = cam_pos + dp

        def move(c):
            return new + Rz @ (np.asarray(c, float) - cam_pos)
        if offs:
            # revision 14 (lap-1 map consistency): a gate seen together with a solid map gate goes into the map at
            # the same offset from it as in this image (the relative positions in one image do not depend on the
            # camera's position), anchored: it outweighs views from dead-reckoned poses
            off = np.median(np.array(offs), axis=0)
            self.anchored = True
            for d in rest:
                d["center"] = d["center"] + off
        else:
            for d in rest:
                d["center"] = move(d["center"])
                d["normal"] = Rz @ d["normal"]
                d["yaw"] += dpsi
        if self.vo is not None:                   # the ceiling tracks' anchors move with the corrected estimate
            for tr_ in self.vo.tr:
                tr_[0] = move(tr_[0])
                tr_[0][2] = self.vo.z
        if not self.map.exact and any(f[6] == 0.0 for f in fixes) and self.LOOP_DISTRIBUTE and self.passed > 0:
            # revision 14: the loop closes on gate 1 (known exactly): the drift the correction removes built up over
            # the lap, so each gate of the lap takes the share of it that had built up when it was mapped (gate k of
            # n: (k - 1) / n), a linear pose-graph correction along the lap
            n = self.map.n
            for tr in self.map.tracks:
                if not tr.exact and tr.number is not None:
                    f = (tr.number - 1) / n
                    tr.center = tr.center + f * (move(tr.center) - tr.center)
            for pnl in self.map.panels:
                if not pnl.get("known"):
                    pnl["center"] = pnl["center"] + 0.5 * (move(pnl["center"]) - pnl["center"])
        elif not self.map.exact and any(f[6] == 0.0 for f in fixes) and not self.LOOP_DISTRIBUTE:
            # the loop closes on a gate known exactly (gate 1): the map built from the drifting estimate moves with
            # the correction (rigidly, about the camera), so that it stays consistent with the estimate
            for tr in self.map.tracks:
                if not tr.exact:
                    tr.center = move(tr.center)
                    tr.normal = Rz @ tr.normal
            for pnl in self.map.panels:
                if not pnl.get("known"):
                    pnl["center"] = move(pnl["center"])
                    if pnl.get("dir") is not None:
                        pnl["dir"] = Rz @ np.asarray(pnl["dir"], float)
                    pnl["obs"] = [(move(np.r_[o[0], cam_pos[2]])[:2], o[1] + dpsi, o[2] + dpsi) for o in pnl["obs"]]
        return new, Rz @ C, rest, True

    def _panel_guard(self, pos, v):
        """A last check of the commanded velocity against the mapped panels: on course to meet a panel's face within
        GUARD_S, the drone closes on it no faster than it can brake to GUARD_M from it and slides along the face
        towards the nearer end (a planned line round the panel never meets its face; a line rebuilt late, a search
        or a wind gust can)."""
        ob = self.spec["obstacles"]
        if not ob["count"]:
            return v
        half = ob["width_m"] / 2 + 0.5
        for p in self.map.solid_panels(ob["count"]):
            d = p["dir"][:2] / max(float(np.linalg.norm(p["dir"][:2])), 1e-9)
            u = np.array([-d[1], d[0]])
            rel = pos[:2] - p["center"][:2]
            s0, l0 = float(rel @ u), float(rel @ d)
            vn, vl = float(v[:2] @ u), float(v[:2] @ d)
            if s0 * vn >= 0 or abs(s0) > 8.0:
                continue                          # moving away from its face (or far)
            hit = None
            for t in np.arange(0.0, self.GUARD_S + 1e-9, 0.05):
                if abs(s0 + vn * t) < self.GUARD_M and abs(l0 + vl * t) < half:
                    hit = t
                    break
            if hit is None:
                continue
            gap = max(abs(s0) - self.GUARD_M, 0.0)
            allowed = math.sqrt(2 * self.GUARD_DEC * gap)
            if abs(vn) > allowed:
                v = v.copy()
                v[:2] += (abs(vn) - allowed) * math.copysign(1.0, s0) * u
                side = math.copysign(1.0, l0 + vl * hit) if abs(l0 + vl * hit) > 1e-6 else 1.0
                v[:2] += side * max(0.0, 2.0 - side * vl) * d     # towards the nearer end, at least 2 m/s
        return v

    def _validate_shutters(self, numbers, t_img, pos=None):
        """A shutter model must still match the latest observations (the last second: their median deviation at most
        0.2 m), else it is dropped and the pilot waits for a new one, fitted from the observations of the last
        FIT_WINDOW periods. Within COMMIT_M of a gate it is crossing on a timed approach the pilot keeps its model
        unless the deviation exceeds 0.5 m (close views of a shutter are the least exact; braking there to wait
        would leave the drone in the shutter's way)."""
        mo = self.spec["moving_obstacles"]
        for k in numbers:
            model = self.map.shutter_model.get(k)
            obs = [(t, y) for t, y in self.map.shutter_obs.get(k, []) if t_img - t < 1.0]
            if model is None or len(obs) < 5:
                continue
            dev = float(np.median(np.abs([y - shutter_lateral(model, t) for t, y in obs])))
            limit = 0.2
            tr = self.map.by_number(k)
            if pos is not None and tr is not None and self.mode == "timed" and k == self.passed % self.map.n + 1:
                if 0.0 < float(np.dot(tr.center - pos, tr.normal)) < self.COMMIT_M:
                    limit = 0.5
            if dev > limit:
                del self.map.shutter_model[k]
                keep = Perception.FIT_WINDOW * mo["period_range_s"][1]
                self.map.shutter_obs[k] = [(t, y) for t, y in self.map.shutter_obs.get(k, []) if t_img - t < keep]

    COMMIT_M = 4.0

    def _guess_next(self, pos, passed):
        """Camera, first lap: when the next gate has no number in the map, the unnumbered track (seen from within
        15 m, at least 3 times) that comes next along the circuit (counter-clockwise round the hall's centre) from the
        previous gate gets the number as a guess; its normal points away from the previous gate."""
        num = passed % self.map.n + 1
        cur = self.map.by_number(num)
        if cur is not None and cur.confirmed:
            return
        ref = self.map.by_number((num - 2) % self.map.n + 1) if passed else None
        base = ref.center if ref is not None else pos
        axis = ref.normal if ref is not None else np.array([1.0, 0.0, 0.0])
        if cur is not None and self._behind_panel(base, cur.center, pos):
            cur.number = None                     # a guess made before the panel across the way was mapped
            cur = None
        leg_panel = self._leg_panel(base, axis) if ref is not None else None
        if cur is not None and self._beyond_leg_panel(leg_panel, base, cur.center):
            cur.number = None
            cur = None
        best = None
        for tr in self.map.tracks:
            if (tr.number is not None and tr is not cur) or tr.hits < 3 or tr.min_dist > 15.0:
                continue
            d = (tr.center - base)[:2]
            dist = float(np.linalg.norm(d))
            leg = 95.0 / self.map.n                # a typical leg: one lap (>= 84 m) over N gates
            if not 4.0 < dist < min(26.0, 1.6 * leg + 2.0):
                continue
            ang = math.acos(max(-1.0, min(1.0, float(d @ axis[:2]) / max(dist, 1e-9))))
            if ang > 1.35:
                continue                          # the next gate lies ahead of the previous one's axis
            a_base = math.atan2(base[1] - self.per.centre[1], base[0] - self.per.centre[0])
            a_tr = math.atan2(tr.center[1] - self.per.centre[1], tr.center[0] - self.per.centre[0])
            adv = (a_tr - a_base) % (2 * math.pi)
            if not 0.1 < adv < 3.0 * math.pi / self.map.n + 0.2:
                continue                          # and next along the circuit, not across it
            if any(t is not tr and t.number is not None and np.linalg.norm(t.center - tr.center) < 3.0
                   for t in self.map.tracks):
                continue                          # a second estimate of a gate already known
            if self._behind_panel(base, tr.center, pos):
                continue                          # a panel stands across the way to it and the drone is not round it
                                                  # yet: the next gate may be hidden behind the panel (the search
                                                  # goes round the panel's end and looks)
            if self._beyond_leg_panel(leg_panel, base, tr.center):
                continue                          # a panel stands across this leg (/spec: across the course between
                                                  # two consecutive gates): a gate further on than the panel is the
                                                  # next one only if it is the one behind it
            score = ang + 0.1 * abs(dist - leg) + 0.6 * adv   # the nearest one along the circuit first
            if best is None or score < best[0]:
                best = (score, tr)
        if best is not None and best[1] is not cur:
            tr = best[1]
            if cur is not None:
                cur.number = None
            self.map.set_number(tr, num, False)
            if np.dot(tr.normal[:2], (tr.center - base)[:2]) < 0:
                tr.normal = -tr.normal

    def _leg_panel(self, base, axis):
        """The mapped panel that stands across the leg from the gate at `base` (axis: its way out): ahead of it
        (within 1.35 rad of its axis), within 16 m, and next along the circuit (counter-clockwise round the hall's
        centre, at most a leg's angle on); None if there is none."""
        ob = self.spec["obstacles"]
        best = None
        for p in self.map.solid_panels(ob["count"]):
            d = (p["center"] - base)[:2]
            dist = float(np.linalg.norm(d))
            if not 1.0 < dist < 16.0:
                continue
            if math.acos(max(-1.0, min(1.0, float(d @ axis[:2]) / dist))) > 1.35:
                continue
            a0 = math.atan2(base[1] - self.per.centre[1], base[0] - self.per.centre[0])
            a1 = math.atan2(p["center"][1] - self.per.centre[1], p["center"][0] - self.per.centre[0])
            if not 0.0 < (a1 - a0) % (2 * math.pi) < 3.0 * math.pi / self.map.n + 0.2:
                continue
            if best is None or dist < best[0]:
                best = (dist, p)
        return None if best is None else best[1]

    def _adv(self, a, b):
        """The counter-clockwise angle round the hall's centre from a to b (0 .. 2 pi)."""
        c = self.per.centre
        return (math.atan2(b[1] - c[1], b[0] - c[0]) - math.atan2(a[1] - c[1], a[0] - c[0])) % (2 * math.pi)

    def _beyond_leg_panel(self, p, base, x):
        """x lies further along the circuit from base than the leg's panel p and the way base -> x misses it."""
        return p is not None and self._adv(base, x) > self._adv(base, p["center"]) and not self._crosses(
            p, base, x, 1.0)

    def _crosses(self, p, a, b, margin):
        """The segment a -> b crosses the panel p's plane within its width / 2 + margin of its centre."""
        d = p["dir"][:2] / max(float(np.linalg.norm(p["dir"][:2])), 1e-9)
        u = np.array([-d[1], d[0]])
        c = p["center"][:2]
        sa, sb = float((a[:2] - c) @ u), float((b[:2] - c) @ u)
        if sa * sb >= 0:
            return False
        x = a[:2] + (b[:2] - a[:2]) * (sa / (sa - sb))
        return abs(float((x - c) @ d)) < self.spec["obstacles"]["width_m"] / 2 + margin

    def _behind_panel(self, a, b, pos):
        """A mapped panel crosses the segment a -> b (within its width + 0.5 m) and pos is on a's side of it."""
        ob = self.spec["obstacles"]
        for p in self.map.solid_panels(ob["count"]):
            d = p["dir"][:2] / max(float(np.linalg.norm(p["dir"][:2])), 1e-9)
            u = np.array([-d[1], d[0]])
            c = p["center"][:2]
            sa, sb, sp = float((a[:2] - c) @ u), float((b[:2] - c) @ u), float((pos[:2] - c) @ u)
            if sa * sb >= 0 or sp * sa <= 0:
                continue                          # the segment does not cross its plane, or the drone is past it
            x = a[:2] + (b[:2] - a[:2]) * (sa / (sa - sb))
            if abs(float((x - c) @ d)) < ob["width_m"] / 2 + 0.5:
                return True
        return False

    def _search(self, pos, vel, yaw, t):
        """No next gate in the map: follow the circuit's typical loop (an ellipse round the hall's centre, 17.5 x 9 m,
        counter-clockwise) at 2.5 m/s towards a point 0.45 rad ahead, sweeping the view round it."""
        a, b = 17.5, 9.0
        c = self.per.centre
        if self.search_t0 is None:
            self.search_t0 = t
        prev = self.map.by_number((self.passed - 1) % self.map.n + 1) if self.passed else None
        if prev is not None and t - self.search_t0 < 5.0:
            # first along the way out of the last gate, slowly, the view sweeping round it
            ax = prev.normal[:2]
            goal = np.clip(prev.center[:2] + 6.0 * ax, self.per.lo[:2] + 3.0, self.per.hi[:2] - 3.0)
            d = goal - pos[:2]
            dn = max(float(np.linalg.norm(d)), 1e-6)
            sp = 1.5 if dn > 1.0 else 0.0
            v = np.r_[sp * d / dn, 1.2 * ((self.last_z or 2.4) - pos[2])]
            return v, math.atan2(ax[1], ax[0]) + 0.9 * math.sin(1.2 * (t - self.search_t0))
        th = math.atan2((pos[1] - c[1]) / b, (pos[0] - c[0]) / a) + 0.45
        goal = np.array([c[0] + a * math.cos(th), c[1] + b * math.sin(th)])
        goal = np.clip(goal, self.per.lo[:2] + 3.0, self.per.hi[:2] - 3.0)
        # a panel ahead may hide the next gate: go round its end
        for p in self.map.solid_panels(self.spec["obstacles"]["count"]):
            rel = p["center"][:2] - pos[:2]
            dist = float(np.linalg.norm(rel))
            ahead = goal - pos[:2]
            if 1.0 < dist < 15.0 and float(rel @ ahead) > 0:
                half = self.spec["obstacles"]["width_m"] / 2 + 1.5
                d2 = p["dir"][:2] / max(float(np.linalg.norm(p["dir"][:2])), 1e-9)
                side = 1.0 if float((pos[:2] - p["center"][:2]) @ d2) >= 0 else -1.0
                goal = p["center"][:2] + side * half * d2   # round the end on the drone's own side (the far end's
                break                                       # way would cross the face)
        d = goal - pos[:2]
        dn = max(float(np.linalg.norm(d)), 1e-6)
        z = self.last_z if self.last_z is not None else 2.4
        v = np.r_[2.5 * d / dn, 1.2 * (z - pos[2])]
        look = math.atan2(d[1], d[0]) + 0.5 * math.sin(0.8 * t)
        return v, look


CADENCE = 0.1                    # game seconds between commands
START_DELAY_S = 0.8              # shared airspace: the start delay of an outer slot in a 4-drone start
LANE_M = 0.375                   # shared airspace: gate 1 crossed in the slot's half of the opening
CAMERA_LANE_M = 0.2              # the same from the camera map (an estimated gate pose)


def start_lane(slot, slots, exact=True):
    """The reference's start in a shared heat: (lateral offset of its gate-1 crossing, start delay). With the exact
    course (the truth variant, the scripted pilot): two drones fit side by side through the 1.5 m gate 1, each flies
    its slot's half (left slot left); of four, the inner two go at once in their halves, the outer two wait
    START_DELAY_S and follow their inner neighbour's half. From the camera (its gate-1 pose is an estimate): the same
    with the lane only CAMERA_LANE_M off the centre (more room to the frame, still clear of a drone in the other
    lane)."""
    left = slot < slots / 2
    lane = (LANE_M if exact else CAMERA_LANE_M) * (1 if left else -1)
    outer = slots > 2 and slot in (0, slots - 1)
    return lane, (START_DELAY_S if outer else 0.0)
FLY_DURATION = 0.3


FLY_LIMITS = (24.99, 4.99, 6.89)   # |vx|, |vy|; |vz|; |yaw_rate| (game spec skill_contract: 25, 5, 6.9)


def fly_cmd(v, yaw_rate, duration=FLY_DURATION):
    h = math.hypot(float(v[0]), float(v[1]))
    s = min(1.0, 26.0 / h) if h > 0 else 1.0      # the vehicle's top speed is about 26 m/s
    lxy, lz, lyr = FLY_LIMITS
    return {"type": "fly", "vx": round(float(np.clip(s * v[0], -lxy, lxy)), 6),
            "vy": round(float(np.clip(s * v[1], -lxy, lxy)), 6), "vz": round(float(np.clip(v[2], -lz, lz)), 6),
            "yaw_rate": round(float(np.clip(yaw_rate, -lyr, lyr)), 6), "duration": duration}


def image_age(view) -> float:
    """The game seconds between the observation's request and its delivery, when the Host holds the image for the
    task's declared camera latency (observation.frames[].step: the request step, delivered_step: the state's step);
    0 without stamps (in-process screening: delivered at once). The image itself shows the world /spec camera
    latency_s before the request."""
    obs = view.get("observation") or {}
    fr = (obs.get("frames") or [{}])[0].get("step")
    k = obs.get("delivered_step")
    if fr is None or k is None:
        return 0.0
    return max(0, int(k) - int(fr)) * 0.01


def image_of(view):
    from PIL import Image
    obs = view.get("observation") or {}
    if not obs.get("image_png_b64"):
        return None
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))
    tile = next((t for t in obs.get("tiles") or [] if t.get("camera") == "fpv"), None)
    if tile:
        img = img[tile["y"]:tile["y"] + tile["height"], tile["x"]:tile["x"] + tile["width"]]
    return img




def keep_clear(v, pos, others, cpa=None, clear=None, stop=1.5, slow=2.0, reach=8.0):
    """The factor (0..1) that scales a planned velocity v so that it closes on no drone it is on course to meet: a
    drone whose closest approach within the next CPA_S, at v and its own velocity, comes nearer than CLEAR_M (one in
    the other gate-1 lane, flying parallel, is not). On such a drone it closes no faster than 1 m/s within 2 m (2 m/s
    more per metre beyond, up to 8 m) and not at all inside 1.5 m: the line is kept, only the speed drops (swerving
    off the line into a gate is worse)."""
    cpa = CPA_S if cpa is None else cpa
    clear = CLEAR_M if clear is None else clear
    s = 1.0
    for p, vo in others:
        d = np.asarray(p, float) - pos
        dist = float(np.linalg.norm(d))
        if dist > reach or dist < 1e-6:
            continue
        vr = np.asarray(vo, float) - v                # the other's velocity relative to ours
        vv = float(vr @ vr)
        t = 0.0 if vv < 1e-9 else min(max(-float(d @ vr) / vv, 0.0), cpa)
        if float(np.linalg.norm(d + vr * t)) > clear:
            continue                              # not on course to meet it
        u = d / dist
        along = float(v @ u)
        if along <= 1e-6:
            continue                              # it is closing on us: its own business (the follower keeps clear)
        limit = 1.0 if dist < slow else 1.0 + 2.0 * (dist - slow)
        s = min(s, max(0.0, (limit + float(np.asarray(vo, float) @ u)) / along))
        if dist < stop:
            s = 0.0
    return float(min(1.0, max(0.0, s)))


CPA_S, CLEAR_M = 2.0, 0.8                     # look-ahead (s) and the closest approach that counts as meeting
EXIT_STOP_M, GATE_STOP_M = 4.0, 1.5           # revision 20: a drone up to EXIT_STOP_M past my next gate's plane (or in
                                              # its opening): stop GATE_STOP_M before the plane, out of the opening


LED_HSV = ((24, 60, 30), (97, 255, 255))      # revision 14: the LED mask for range (dim, anti-aliased LED pixels of a
                                              # drone 6-12 m away count; hue from 24 keeps the orange gate edges out,
                                              # up to 97 the teal seat in, below the blue panels' 98)
LED_SIZE_M = 0.15                             # revision 14: the width taken for a cluster of LED pixels (the tail bar is
                                              # 0.11 m, the arms 0.25 m: the range errs short, the safe side)
LED_GAP_PX = 4                                # LED pieces of one drone: pixel boxes this close are one drone


def led_clusters(mask):
    """Boxes [y0, y1, x0, x1] of the LED pixels, pieces within LED_GAP_PX of each other merged (one drone's arms,
    tail bar and top plate are separate pieces at range)."""
    boxes = []
    for c in components(mask):
        boxes.append([int(c[:, 0].min()), int(c[:, 0].max()), int(c[:, 1].min()), int(c[:, 2].max())])
    merged = True
    while merged and len(boxes) > 1:
        merged = False
        for i in range(len(boxes)):
            for k in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[k]
                if (a[0] - LED_GAP_PX <= b[1] and b[0] - LED_GAP_PX <= a[1]
                        and a[2] - LED_GAP_PX <= b[3] and b[2] - LED_GAP_PX <= a[3]):
                    boxes[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                    del boxes[k]
                    merged = True
                    break
            if merged:
                break
    return boxes


def follow_factor(v, pos, others, stop=2.5, dec=5.0, clear=1.5, reach=20.0, gate=None):
    """Revision 14 (DRONEMULTI): the factor (0..1) on the forward part of a planned velocity v that keeps a drone
    seen on its way (within `clear` m, widening 0.1 m per metre, of the line along v) far enough to stop behind it:
    the speed towards it at most what brakes at `dec` m/s^2 to `stop` m from it, plus half its own estimated speed
    away (a camera range is coarse, so its speed counts only half). A follower thus keeps a time gap that grows with
    its speed; a drone that waits (a shutter, a gate) is met at a stop `stop` m behind it."""
    v = np.asarray(v, float)
    sp = float(np.linalg.norm(v))
    if sp < 1e-6:
        return 1.0
    vh = v / sp
    f = 1.0
    gc, gn = (None, None) if gate is None else (np.asarray(gate[0], float), np.asarray(gate[1], float))
    my_g = None if gc is None else float((gc - pos) @ gn)
    for p, vo in others:
        d = np.asarray(p, float) - pos
        dist = float(np.linalg.norm(d))
        if dist > reach or dist < 1e-6:
            continue
        ahead = float(d @ vh)
        if ahead <= 0.0:
            continue
        at_gate = beyond = False                  # it is at or before my next gate, nearer the gate than I am: the
        if gc is not None and my_g is not None and my_g > 0.0:   # gate is one lane, it goes first (a merge)
            pg = float((gc - np.asarray(p, float)) @ gn)
            lat = float(np.linalg.norm((np.asarray(p, float) - gc) + pg * gn))
            at_gate = -1.0 < pg < min(my_g - 0.5, 6.0) and lat < 2.5
            beyond = -EXIT_STOP_M < pg <= 0.0 and lat < 2.5   # revision 20: just past the gate (its exit)
        if not at_gate and not beyond and float(np.linalg.norm(d - ahead * vh)) > clear + 0.1 * ahead:
            continue                              # not on its way
        u = d / dist
        along = float(v @ u)
        if along <= 1e-6:
            continue
        away = max(0.0, float(np.asarray(vo, float) @ u)) * 0.5
        room = dist - stop
        if beyond or (at_gate and pg < 1.0):      # revision 20: a drone in the gate or its exit: stop GATE_STOP_M
            room = min(room, my_g - GATE_STOP_M)  # before the gate's plane (never in its opening, rule obstruction)
        allowed = away + math.sqrt(2.0 * dec * max(0.0, room))
        f = min(f, max(0.0, allowed / along))
    return float(min(1.0, max(0.0, f)))


class Traffic:
    """Shared airspace (spec other_drones): the other drones from the FPV image and the traffic rule the reference
    keeps. Revision 14 (DRONEMULTI): the LED pixels of a dim, distant drone count too (LED_HSV, no minimum size; a
    drone is seen to about 10-12 m instead of 4-6 m), the pieces of one drone are merged (led_clusters), the range is
    taken from LED_SIZE_M (short rather than long), a track's velocity is smoothed, a drone that drops out of view is
    remembered MEMORY_S, and the rule is follow_factor: on the forward part of the command only (the pull back onto
    the racing line stays), so that a follower can always stop STOP_M behind a drone on its way. Drones outside the
    110-degree view are unknown (the follower keeps clear)."""

    MEMORY_S = 0.6                                # a drone out of view (the camera tilts up when it brakes) is
                                                  # remembered this long, moving on at its last velocity
    STOP_M, DEC = 3.0, 4.0                        # follow_factor: stop this far behind, braking at this rate
    STUCK_S = 2.0                                 # searching and held back this long: only keep_clear's close rule
                                                  # for STUCK_S more (two searching drones each waiting for the other)

    def __init__(self, cam):
        self.cam = cam
        self.tracks = []                          # [position, velocity, time]

    def see(self, rgb, hsv, robot, t):
        cam_pos, C = self.cam.pose(robot)
        mask = in_range(hsv, *LED_HSV)
        seen = []
        if mask.any():
            for y0, y1, x0, x1 in led_clusters(mask):
                w = float(max(x1 - x0 + 1, y1 - y0 + 1))
                r = float(np.clip(self.cam.f * LED_SIZE_M / w, 0.5, 20.0))
                seen.append(cam_pos + self.cam.ray((x0 + x1) / 2, (y0 + y1) / 2, C) * r)
        tracks = []
        for p in seen:
            near = min(self.tracks, key=lambda q: np.linalg.norm(q[0] - p), default=None)
            vel = np.zeros(3)
            if near is not None and t > near[2] and np.linalg.norm(near[0] - p) < max(2.0, 0.3 * float(
                    np.linalg.norm(p - cam_pos))):
                vel = 0.7 * near[1] + 0.3 * (p - near[0]) / (t - near[2])
                n = float(np.linalg.norm(vel))
                if n > 25.0:
                    vel *= 25.0 / n
            tracks.append([p, vel, t])
        if self.MEMORY_S > 0:                     # remembered drones not seen now (none near a seen one)
            for q, vq, tq in self.tracks:
                if t - tq <= self.MEMORY_S and not any(
                        float(np.linalg.norm(x[0] - (q + vq * (t - tq)))) < 2.0 for x in tracks):
                    tracks.append([q, vq, tq])
        self.tracks = tracks

    def now(self, t):
        """The tracks moved on to game time t (the image is older than the state; a remembered drone too)."""
        return [(np.asarray(p, float) + np.asarray(vo, float) * max(0.0, t - ts), np.asarray(vo, float))
                for p, vo, ts in self.tracks]

    def factor(self, v, pos, skip=None):
        """follow_factor with the drones in view moved on to now; while it searches for its next gate (`loose`: no
        line to follow, it turns about), only keep_clear's close rule (two searching drones that both stop for the
        other on their way would wait for each other for ever). Revision 20: `skip`, the drone it is passing
        (Reference._overtake): only keep_clear's close rule on it (its closest approach at the passing velocity)."""
        t_now = getattr(self, "t_now", None)
        others = self.now(t_now) if t_now is not None else [(p, vo) for p, vo, _ in self.tracks]
        v = np.asarray(v, float)
        f_skip = 1.0
        if skip is not None and others:
            k = min(range(len(others)), key=lambda i: float(np.linalg.norm(others[i][0] - skip)))
            if float(np.linalg.norm(others[k][0] - skip)) < 0.5:
                f_skip = keep_clear(v, pos, [others[k]], clear=PASS_CLEAR_M, stop=1.0)
                others = others[:k] + others[k + 1:]
        if getattr(self, "loose", False) and getattr(self, "stuck_s", 0.0) > self.STUCK_S:
            return min(f_skip, keep_clear(v, pos, others))
        return min(f_skip, follow_factor(v, pos, others, stop=self.STOP_M, dec=self.DEC,
                                         clear=getattr(self, "lane_clear", None) or 1.5,
                                         gate=getattr(self, "gate", None)))

    def adjust(self, v, pos, gate=None, corr=None, skip=None):
        """The traffic rule on a planned command (it does not swerve to pass: sideways moves near gates cost more
        than they gain; a slower drone ahead that gives way is passed on the line): only the forward part of the
        command slows (v - corr); the pull back onto the racing line (corr, the planner's) stays, so a drone that
        slows behind another still holds its line through a gate in the wind."""
        v = np.asarray(v, float)
        self.gate = gate
        f = self.factor(v, pos, skip)
        c = np.zeros(3) if corr is None else np.asarray(corr, float)
        return f * (v - c) + c if f < 1.0 else v


PASS_CLEAR_M = 0.9                            # revision 20: passing, the closest approach that counts as meeting


class Clock:
    """A decision's compute time on this process's clock, in game seconds at the match's pace: /spec timing period_s
    (the wall seconds of one control step: control_dt x slowdown) turns the recent decisions' mean wall time into
    control steps. Without a wall pace in /spec (in-process play: no wall clock, a decision takes no game time) every
    lead is 0, so in-process matches stay a function of their inputs."""

    def __init__(self, spec, first_s=0.03):
        tm = spec.get("timing") or {}
        self.period = float(tm.get("period_s") or 0.0)
        self.dt = float((spec.get("race_timing") or {}).get("control_dt_s") or tm.get("control_dt") or 0.01)
        self.mean = first_s                       # wall seconds (before the first decision: a camera decision's ~30 ms)

    def done(self, wall_s):
        self.mean = 0.7 * self.mean + 0.3 * float(wall_s)

    def steps(self) -> float:
        return self.mean / self.period if self.period > 0 else 0.0

    def lead_s(self, extra_steps) -> float:
        if self.period <= 0:
            return 0.0
        return min(self.steps() + float(extra_steps), 15.0) * self.dt


class Reference:
    """The camera-only reference pilot (truth=None) or its truth variant (truth: a function heat -> the course,
    set by the screening hooks). It commands `fly` every CADENCE game seconds. In the duel one copy cruises d faster
    than the other (d from seed and heat; which seat alternates with seed + heat), so two copies fly different heats.
    Shared airspace (spec other_drones; duel, race, match): with the true course it flies gate 1 in its start slot's
    half of the opening (two drones fit side by side; of four the outer two start 0.8 s later; from the camera map the
    lane is closer to the centre, start_lane), and it keeps the traffic rules
    with the drones it sees (Traffic: from the image, also in the truth variant)."""

    VMAX = 25.0                                   # the fly limit: the line's curvature decides
    EST_VMAX, EST_V_GATE = 9.0, 7.0               # m/s with its own state estimate (revision 14)
    EST_V_GATE_WIND = 5.0                         # m/s through gates in wind (gusts on top of the estimate's error)
    EST_HOLD = 7.0                                # m before a shutter gate: from 4-5 m its lower bar leaves the image
    EST_CADENCE = 0.05                            # s between camera decisions with its own estimate: twice the fixes
    EST_SHUTTER_M = 0.12                          # m more clearance from a moving shutter (its lateral error)
    PERSIST = True                                # the traffic rule only on a drone seen at two decisions in a row
    CARRY = True                                  # a new unit's pilot starts from the last unit's map (same circuit)

    def __init__(self, spec, seat, seed=0, truth=None):
        self.spec, self.seat, self.seed = spec, seat, int(seed)
        self.duel = (spec.get("event_format") or {}).get("kind") == "duel"
        self.shared = "other_drones" in spec
        self.truth = truth
        self.heat, self.pilot, self.next_t = None, None, 0.0
        self.traffic, self.go_t = None, 0.0
        self.clock = Clock(spec)
        self.nav, self.nav_heat, self.counter, self.count_tick = None, None, None, -1

    def estimated(self, st):
        """The state with the reference's own estimate (revision 14: the telemetry has no position or velocity): Nav's
        position, velocity and attitude in robot; gates_passed and next_gate are the observation's (revision 18: the
        referee's count in flight too), or, when the observation has none (revisions 14-17 in flight), its own count
        (PassCounter, set by the timing system's passes of gate 1)."""
        if "robot" not in st or "imu" not in (st.get("robot") or {}):
            return st                             # a revision-13 observation (exact telemetry): nothing to estimate
        heat = st.get("heat")
        if heat != self.nav_heat:
            slot = int(st.get("start_slot") or 0)
            starts = (self.spec.get("start") or {}).get("position_m_by_slot") or [[0.0, 0.0, 1.5]]
            self.nav = Nav(self.spec, starts[min(slot, len(starts) - 1)], 0)
            self.nav_heat = heat
            self.counter = PassCounter(int(self.spec["gates"]["count"]))
            self.count_tick = -1
            if self.pilot is not None:
                self.pilot.nav = None             # the last heat's pilot: a new one comes with act
        nav = self.nav
        with nav.lock:
            nav.ingest(st["robot"])
            robot = nav.robot(st["robot"])
            passed = st.get("gates_passed")
            if passed is None:
                tick = int(st.get("tick", 0))
                if self.pilot is not None and self.pilot.nav is nav and tick > self.count_tick:
                    self.count_tick = tick
                    self.counter.update(robot["position"], self.pilot.map, st.get("lap_times"), float(st["time_s"]))
                passed = self.counter.passed
        n = int(self.spec["gates"]["count"])
        return {**st, "robot": robot, "gates_passed": int(passed), "next_gate": int(passed) % n + 1}

    def image_tick(self, view, st):
        """The control step the image shows: the state's step less the delivery delay (observation stamps) and the
        camera's own lag (/spec camera latency_s)."""
        age = int(round(image_age(view) / 0.01))
        return int(st.get("tick", 0)) - age - int(round(self.pilot.cam.lat0 / 0.01))

    def act(self, view):
        st = view["state"]
        if st.get("world", "running") != "running" or st.get("flight_over") or "robot" not in st:
            return None
        st = self.estimated(st)
        if st["heat"] != self.heat:
            self.heat = st["heat"]
            f = 1.0
            if self.duel:
                d = random.Random(f"{self.seed}/{self.heat}").uniform(0.02, 0.08)
                faster = "A" if (self.seed + self.heat) % 2 == 0 else "B"
                f = 1 + d if self.seat == faster else 1 - d
            truth = self.truth(self.heat) if self.truth is not None else None
            old = self.pilot
            self.pilot, self.next_t = Pilot(self.spec, self.VMAX * f, truth), 0.0
            if self.nav is not None and self.nav_heat == self.heat:
                self.pilot.nav = self.nav
                self.pilot.estimated = True
                # its own estimate (revision 14) is good to a few decimetres near a gate, not to the truth's
                # millimetres: it flies slower through the gates and on the line
                self.pilot.vmax = min(self.pilot.vmax, self.EST_VMAX * f)
                self.pilot.plan.vmax = self.pilot.vmax
                windy = float((self.spec.get("wind") or {}).get("mean_amplitude_m_s", 0.0)) > 0.0
                self.pilot.plan.V_GATE = min(self.pilot.plan.V_GATE,
                                             (self.EST_V_GATE_WIND if windy else self.EST_V_GATE) * f)
                self.pilot.plan.los_hold = True
                self.pilot.plan.HOLD = self.EST_HOLD      # the frame whole in view from a level hover (camera up 30 deg)
                if self.pilot.plan.shutter_margin:
                    self.pilot.plan.shutter_margin += self.EST_SHUTTER_M   # its lateral error at the gate
            if old is not None and truth is None and self.CARRY:
                self.pilot.carry(old.map)
            self.pilot.plan.A_LAT = Planner.A_LAT * f    # the line's curvature, not VMAX, limits the speed
            self.pilot.slot = int(st.get("start_slot") or 0) if self.shared else 0
            if int(st.get("gates_passed") or 0) == 0 and float(st.get("time_s", 0.0)) < 0.5:
                self.pilot._seed_gate1(st["robot"])     # gate 1 from /spec start now, from the start position: a
                                                       # delayed start (shared heats) never misses it
            if self.shared:
                self.traffic = Traffic(self.pilot.cam)
                if self.PERSIST:                  # revision 14: both tracks act on a drone seen at two decisions
                    self.traffic = Persistent(self.traffic)
                slot = int(st.get("start_slot") or 0)
                slots = int((self.spec.get("other_drones") or {}).get("count", 1)) + 1
                lane, self.go_t = start_lane(slot, slots, exact=self.EXACT_LANE or self.truth is not None)   # rev 20:
                self.go_t = max(self.go_t, self.start_gap(slot, slots, f))   # gate 1 is exact from /spec start
                self.pilot.plan.rank = self.start_rank(slot, slots, f)
                self.pilot.plan.shared = True
                self.pilot.plan.hold_extra = self.HOLD_SPACING_M * self.pilot.plan.rank
                self.pilot.plan.cross_off[1] = lane
        if st["time_s"] < self.next_t - 1e-6:
            return None
        w0 = time.perf_counter()
        est = self.pilot.nav is not None
        rgb = image_of(view) if (self.truth is None or self.shared or est) else None
        if rgb is None and (self.truth is None or self.shared or est):
            return None
        self.pilot.cam.lat = self.pilot.cam.lat0 + image_age(view)
        self.next_t = st["time_s"] + (self.EST_CADENCE if est else CADENCE)
        if self.shared and st["time_s"] < self.go_t:
            return fly_cmd(np.zeros(3), 0.0)
        lead = self.lead_s()
        if self.traffic is not None:              # the drones in view first: the planner's hold points keep off them
            self.traffic.see(rgb, rgb_to_hsv(rgb), st["robot"], float(st["time_s"]) - self.pilot.cam.lat)
            self.traffic.t_now = float(st["time_s"])
            tracks = getattr(self.traffic, "t", self.traffic)
            self.pilot.plan.ahead = tracks.now(float(st["time_s"]) + lead) if hasattr(tracks, "now") else []
        v, yr = self.pilot.command(st, rgb if (self.truth is None or est) else None, lead,
                                   self.image_tick(view, st) if est else None)
        if self.traffic is not None:
            tt = getattr(self.traffic, "t", self.traffic)
            tt.loose = self.pilot.mode == "search" or getattr(tt, "stall_s", 0.0) > self.STALL_S
            tr = self.pilot.map.by_number(int(st["next_gate"]))
            v0 = np.asarray(v, float)
            pos = np.asarray(st["robot"]["position"], float)
            tt.t_now = float(st["time_s"])
            tt.lane_clear = self.LANE_CLEAR_M if self._in_lane_hold(pos, int(st.get("gates_passed") or 0)) else None
            v, skip, corr = self._overtake(v0, pos, tt, self.pilot.plan.corr)
            v = self.traffic.adjust(v, pos, None if tr is None else (tr.center, tr.normal), corr=corr, skip=skip)
            v = self._through_gate(v, v0, np.asarray(st["robot"]["position"], float), tt)
            v = self._hold_lane(v, pos, int(st.get("gates_passed") or 0))
            held = tt.loose and float(np.linalg.norm(v)) < 0.3 * float(np.linalg.norm(v0))
            tt.stuck_s = (getattr(tt, "stuck_s", 0.0) + CADENCE) if held else 0.0
            if tt.stuck_s > 2 * tt.STUCK_S:
                tt.stuck_s = 0.0
            # revision 20: held back by the traffic rule for STALL_S on any leg (the heats of 11-02: a file of drones
            # waiting for each other until the 180 s limit): its close rule only for a while (keep_clear), as searching
            now_t = float(st["time_s"])
            dt_ = max(0.0, now_t - getattr(tt, "stall_t", now_t))
            tt.stall_t = now_t
            stalled = float(np.linalg.norm(v0)) > 0.5 and float(np.linalg.norm(v)) < 0.3 * float(np.linalg.norm(v0))
            tt.stall_s = (getattr(tt, "stall_s", 0.0) + dt_) if stalled else 0.0
        self.clock.done(time.perf_counter() - w0)
        return fly_cmd(v, yr)

    GATE_ZONE_M, GATE_MIN_V = 1.2, 1.4            # in a gate's opening it never slows below this (obstruction rule)
    STALL_S = 5.0                                 # revision 20: held back this long: keep_clear's close rule only

    LANE_HOLD_M = 6.0                             # revision 20: past gate 1, hold its start lane this far
    EXACT_LANE = True                             # revision 20: its slot's half of gate 1 as the truth variant's

    LANE_CLEAR_M = 0.5                            # revision 20: holding its lane, only a drone this close to its line
                                                  # (not one abreast in the other lane) slows it down

    def _in_lane_hold(self, pos, passed):
        lane = float(self.pilot.plan.cross_off.get(1, 0.0) or 0.0)
        tr = self.pilot.map.by_number(1)
        if not self.shared or passed != 1 or abs(lane) < 1e-6 or tr is None:
            return False
        return 0.0 < float((pos - np.asarray(tr.center, float)) @ np.asarray(tr.normal, float)) < self.LANE_HOLD_M

    def _hold_lane(self, v, pos, passed):
        """Revision 20 (the exploit hunt's duels: two drones through gate 1 side by side, then merging into each other
        out of each other's view): from gate 1's plane to LANE_HOLD_M past it the drone does not move towards the
        other half of the opening (a drone abreast in the other lane is out of its 110-degree view; its own position
        estimate is decimetres off, so the rule is on its velocity, not its position); it may move away from the axis."""
        lane = float(self.pilot.plan.cross_off.get(1, 0.0) or 0.0)
        tr = self.pilot.map.by_number(1)
        if not self.shared or passed != 1 or abs(lane) < 1e-6 or tr is None:
            return v
        c, n = np.asarray(tr.center, float), np.asarray(tr.normal, float)
        if not 0.0 < float((pos - c) @ n) < self.LANE_HOLD_M:
            return v
        lat = np.array([-n[1], n[0], 0.0])
        lat /= max(float(np.linalg.norm(lat)), 1e-9)
        sgn = 1.0 if lane > 0 else -1.0
        v = np.asarray(v, float)
        if sgn * float(v @ lat) < 0.0:            # no move towards the other lane (whatever its own estimate says:
            v = v - float(v @ lat) * lat          # decimetres off, it drifted into a drone abreast in the 11-02 runs)
        return v

    # revision 20 (DRONEMULTI2): passing. A slower drone ahead on its way (within PASS_REACH_M ahead, less than
    # PASS_LAT_M to the side, closing faster than PASS_CLOSE) is passed on the side away from it, PASS_LAT_M off its
    # line at up to PASS_V sideways, when the passing lane is clear: no gate within PASS_GATE_M of its way to
    # PASS_AFTER_M beyond that drone, no panel within PASS_PANEL_M of the lane, the lane inside the hall. Otherwise
    # it follows (follow_factor). The pull back onto the racing line towards that drone waits until it is passed.
    PASS = True
    PASS_REACH_M, PASS_LAT_M, PASS_V, PASS_CLOSE = 10.0, 1.6, 3.0, 1.0
    PASS_GATE_M, PASS_AFTER_M, PASS_PANEL_M = 3.5, 3.0, 2.0
    PASS_SHUTTER_M = 15.0                         # no passing this close to its next gate when that gate has a shutter

    def _overtake(self, v, pos, traffic, corr):
        """(velocity, the drone being passed or None, the pull back onto the line to keep)."""
        v = np.asarray(v, float)
        c = None if corr is None else np.asarray(corr, float)
        sp = float(np.linalg.norm(v))
        if not self.PASS or self.pilot.mode == "search" or sp < 3.0 or math.hypot(float(v[0]), float(v[1])) < 2.5:
            self.passing = None
            return v, None, c
        plan = self.pilot.plan
        num = int(getattr(self.pilot, "passed", 0) or 0) % self.pilot.map.n + 1
        nxt = self.pilot.map.by_number(num)
        if (num in getattr(plan, "shutter_gates", ()) and nxt is not None
                and float(np.linalg.norm(np.asarray(nxt.center, float) - pos)) < self.PASS_SHUTTER_M):
            self.passing = None                   # a shutter gate's approach is one lane: the queue there is kept
            return v, None, c
        vh = v / sp
        lat = np.array([-vh[1], vh[0], 0.0])
        lat /= max(float(np.linalg.norm(lat)), 1e-9)
        t_now = getattr(traffic, "t_now", None)
        others = traffic.now(t_now) if t_now is not None and hasattr(traffic, "now") else []
        best = None
        for p, vo in others:
            d = np.asarray(p, float) - pos
            ahead = float(d @ vh)
            if not 0.5 < ahead < self.PASS_REACH_M or abs(float(d[2])) > 1.2:
                continue
            side = float(d @ lat)
            if abs(side) >= self.PASS_LAT_M:
                continue                          # clear of its way already
            if sp - float(np.asarray(vo, float) @ vh) < self.PASS_CLOSE:
                continue                          # not slower: follow it
            if best is None or ahead < best[0]:
                best = (ahead, np.asarray(p, float), side)
        if best is None:
            self.passing = None
            return v, None, c
        ahead, p, side = best
        prev = getattr(self, "passing", None)
        if prev is not None and float(np.linalg.norm(prev[0] - p)) < 2.0:
            sgn = prev[1]                         # keep the side chosen for this drone
        elif abs(side) > 0.2:
            sgn = -1.0 if side > 0 else 1.0       # away from it
        else:
            room = [float(np.min(np.minimum(pos + s_ * self.PASS_LAT_M * lat - self.pilot.plan.lo,
                                            self.pilot.plan.hi - (pos + s_ * self.PASS_LAT_M * lat))[:2]))
                    for s_ in (1.0, -1.0)]
            sgn = 1.0 if room[0] >= room[1] else -1.0
        u = sgn * lat
        end = ahead + self.PASS_AFTER_M
        lane = [pos + vh * x + u * self.PASS_LAT_M for x in np.linspace(0.0, end, 6)]
        lo, hi = self.pilot.plan.lo, self.pilot.plan.hi
        ok = all(np.all(q[:2] > lo[:2] + 0.5) and np.all(q[:2] < hi[:2] - 0.5) for q in lane)
        if ok:
            for t in self.pilot.map.tracks:       # no gate near its way or the lane (the gate is one lane)
                g = np.asarray(t.center, float)
                x = float(np.clip((g - pos) @ vh, 0.0, end))
                if float(np.linalg.norm(pos + vh * x - g)) < self.PASS_GATE_M or float(
                        np.linalg.norm(pos + vh * x + u * self.PASS_LAT_M - g)) < self.PASS_GATE_M:
                    ok = False
                    break
        if ok:
            ob = self.spec.get("obstacles") or {}
            for pn in self.pilot.map.solid_panels(ob.get("count")):
                pc = np.asarray(pn["center"], float)
                if any(float(np.linalg.norm((q - pc)[:2])) < self.PASS_PANEL_M for q in lane):
                    ok = False
                    break
        if not ok:
            self.passing = None
            return v, None, c
        self.passing = (p, sgn)
        need = self.PASS_LAT_M - float(side * sgn)    # how much further to the side it must go
        vs = self.PASS_V * min(1.0, max(0.0, need) / 0.5)
        if c is not None:                         # no pull back onto the line towards the drone being passed
            k = float(c @ u)
            c_keep = c - min(k, 0.0) * u
            v = v - c + c_keep
            c = c_keep
        return v + vs * u, p, c

    def _through_gate(self, v, v0, pos, traffic):
        """Shared heats: a drone held back by the traffic rule inside a gate's opening (within GATE_ZONE_M of its
        plane, inside its frame) keeps at least GATE_MIN_V along its planned direction, unless a drone is seen within
        1.5 m: slowing to a stop there blocks the gate (sport.toml D5, obstruction after 3 s)."""
        sp0 = float(np.linalg.norm(v0))
        if sp0 < 1e-6 or float(np.linalg.norm(v)) >= self.GATE_MIN_V:
            return v
        for t in self.pilot.map.tracks:
            d = pos - t.center
            along = float(d @ t.normal)
            if abs(along) < self.GATE_ZONE_M and float(np.linalg.norm(d - along * t.normal)) < 1.0:
                near = [p for p, _ in traffic.now(getattr(traffic, "t_now", 0.0) or 0.0)
                        if float(np.linalg.norm(np.asarray(p) - pos)) < 1.5]
                if not near:
                    return np.asarray(v0, float) * (self.GATE_MIN_V / sp0)
        return v

    START_GAP_S = 1.0
    MULTI_GAP_S = 3.0                             # DRONEMULTI3 (11-02, D2): heat and final (three, four drones):
                                                  # 3 s between starts (1 s before). The copies then reach the first
                                                  # shutter gate apart instead of queueing there together, where the
                                                  # 11-02 runs had most of their mid-air contacts (an HPC cluster, 20 events,
                                                  # L2: heats 10.0 -> 2.2 %, finals 11.9 -> about 5 % of flights)

    def start_gap(self, slot, slots, f) -> float:
        """The reference's own start delay in a shared heat, so that its copies leave in single file and each follows
        the one ahead in view (side by side, neither sees the other: they met at the first gates): in the duel the
        slower copy (f < 1) waits START_GAP_S; in the heat (three) the middle slot goes first, the left slot waits
        MULTI_GAP_S and the right 2 x; in the race the inner right slot waits MULTI_GAP_S and the outer slots 2 and
        3 x MULTI_GAP_S (left, right). Revision 14: START_GAP_S 1 s (0.5 s left the copies 2 m apart on lap 1);
        DRONEMULTI3: MULTI_GAP_S 3 s for three or four drones (the duel keeps START_GAP_S)."""
        if slots == 2:
            return self.START_GAP_S if f < 1.0 else 0.0
        if slots == 3:
            return {1: 0.0, 0: 1.0, 2: 2.0}.get(slot, 0.0) * self.MULTI_GAP_S
        if slots == 4:
            return {1: 0.0, 2: 1.0, 0: 2.0, 3: 3.0}.get(slot, 0.0) * self.MULTI_GAP_S
        return 0.0

    HOLD_SPACING_M = 2.5

    def start_rank(self, slot, slots, f) -> int:
        """The reference's place in the single file of a shared heat (start_gap's order; format match: its slot),
        which also spaces the copies' hold points before a shutter gate (each waits HOLD_SPACING_M further back
        than the one ahead: never at the same point)."""
        if slots == 2:
            return (1 if f < 1.0 else 0) if self.duel else slot
        if slots == 3:
            return {1: 0, 0: 1, 2: 2}.get(slot, 0)
        if slots == 4:
            return {1: 0, 2: 1, 0: 2, 3: 3}.get(slot, 0)
        return 0

    def lead_s(self) -> float:
        """The game seconds from a decision's state to the step its command takes effect: the decision's own compute
        time (this process's clock, the recent decisions' mean) in control steps at the match's pace (/spec timing
        period_s: the wall seconds of one control step), plus EFFECT_STEPS (the act takes effect at the next step
        boundary, the velocity controller ticks every 2 steps). 0 where /spec gives no wall pace (in-process play)."""
        return self.clock.lead_s(self.EFFECT_STEPS)

    EFFECT_STEPS = 1.5

    def review(self, reply):
        return ("reference pilot: unit over; the next unit maps the course again",
                "reference pilot: same policy")


class Random:
    """Random valid fly commands (high level) or acro commands (low level), by the seed (not the seat)."""

    def __init__(self, spec, seat, seed=0):
        self.g = np.random.default_rng(int(seed) * 7919 + 17)
        self.low = spec.get("action_level") == "low"

    def act(self, view):
        if view["state"].get("flight_over"):
            return None
        if self.low:
            th = float(self.g.uniform(0.3, 0.7))
            r = self.g.uniform(-2.0, 2.0, 3)
            return {"type": "acro", "throttle": round(th, 4), "rates": [round(float(x), 4) for x in r],
                    "duration": round(float(self.g.uniform(0.05, 0.5)), 3)}
        v = self.g.uniform([-3.0, -3.0, -1.5], [3.0, 3.0, 1.5])
        return fly_cmd(v, self.g.uniform(-1.0, 1.0), float(self.g.uniform(0.1, 1.0)))


class SkillReference(Reference):
    """The skill in the loop's oracle (sport.toml [modes.low.inloop] reference_class): the camera reference's
    decisions sent as fly calls (the same as Reference: its acts are fly, which the low level lowers through the
    seat's own fly.py)."""


# ------------------------------------------------------------------------------------------------ open robot control
# The low level's official task (sport.toml [modes.low] official = "open", the user's decision of 2026-10-18): the
# player's own program sends the acro commands. Our open reference = the camera reference's decisions (a world-frame
# velocity and a yaw rate every CADENCE) lowered to acro commands in the player's own process by our reference velocity
# skill (lowlevel/reference/fly.py, toolkit only; in a task's solution/: skill/fly.py), called as a plain library.
HERE = os.path.dirname(os.path.abspath(__file__))
_LOADED = [0]


def skill_path() -> str:
    """Our reference velocity skill: solution/skill/fly.py in a task, lowlevel/reference/fly.py in the sport."""
    for p in (os.path.join(HERE, "skill", "fly.py"), os.path.join(HERE, "lowlevel", "reference", "fly.py")):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("no reference fly.py next to builtin_players.py")


def load_skill(path=None):
    """A fresh copy of a fly module (its own module memory: one per seat and heat). It imports the toolkit's
    quad_model from /opt/drone/lib (the player's image); outside a seat, from the sport's seat/lib."""
    lib = os.path.join(HERE, "seat", "lib")
    if not os.path.isfile("/opt/drone/lib/quad_model.py") and os.path.isdir(lib) and lib not in sys.path:
        sys.path.append(lib)
    _LOADED[0] += 1
    path = path or skill_path()
    ns = {"__name__": f"_open_fly_{_LOADED[0]}", "__file__": path}
    with open(path) as f:
        exec(compile(f.read(), path, "exec"), ns)     # a module of its own (its globals are ns)
    mod = type("SkillModule", (), {})()
    mod.__dict__.update(ns)
    return mod


class Lowering:
    """Open robot control: fly decisions (vx, vy, vz, yaw_rate, duration) lowered to the flight controller's acro
    commands by a velocity skill called in the player's own process (a new skill memory every heat). command() is
    called at every decision point: with the latest fly decision when there is one (fly), else the skill's step()
    (its velocity loop between decisions; zero velocity with the heading held before the first and after a fly's
    duration). The skill sees the state the command will meet: the telemetry rolled out over the command's lead
    (the steps from the state to the command's effect: the layer's delay, 0 at the low level, plus the program's own
    compute and transport time, measured by the caller) with the acro command in force (the toolkit's vehicle
    model). The acro command holds one control step longer than the loop's last step between commands (at least
    DURATION, at most DURATION_MAX):
    when the program is late (a camera decision under way), the rates end and the attitude holds (sticks centred,
    the throttle kept) instead of turning on."""

    DURATION, DURATION_MAX = 0.03, 0.1           # s: at least 3 steps, else one step more than the loop's last step
    PREDICT = True

    def __init__(self, spec, path=None):
        self.spec, self.path = spec, path
        self.mod, self.heat, self.qm = None, None, None
        self.last_k = None
        # the act's lead (core 0.5.0: an act takes effect at r + L): game spec action.layer_delay_steps (+ the
        # layer's effect delay), 0 at the low level; it used to be the declared reaction delay D = 3, now removed
        act, tm = spec.get("action") or {}, spec.get("timing") or {}
        self.delay = int(act.get("layer_delay_steps") or 0) + int(tm.get("effect_delay_steps") or 0)

    def predicted(self, st, lead=None):
        """The state the command will meet: the observed telemetry rolled out over `lead` steps (default the layer's
        delay) with the acro command in force (the toolkit's vehicle model, no wind), the step advanced by the lead
        (none at lead 0)."""
        k = int(st.get("step", st.get("tick", 0)))
        n = self.delay if lead is None else max(0, int(lead))
        if not self.PREDICT or not n:
            return {**st, "step": k}
        if self.qm is None:
            self.qm = sys.modules["quad_model"]   # the toolkit's vehicle model, as the skill imported it
        q = self.qm.Quad.from_state(st["robot"], self.spec)
        c = st.get("command") or {}
        th = float(c.get("throttle", q.hover_throttle()))
        tick, until = int(st.get("tick", 0)), int(st.get("command_until_tick", 0))
        for i in range(n):
            q.step(th, c.get("rates", [0.0, 0.0, 0.0]) if tick + i < until else [0.0, 0.0, 0.0])
        robot = {**st["robot"], "position": q.pos.tolist(), "velocity": q.vel.tolist(),
                 "quaternion_wxyz": q.quat.tolist(), "angular_velocity_body": q.omega_body.tolist(),
                 "rotor_speed_rad_s": q.rotor.tolist(), "battery_v": float(q.v_term)}
        return {**st, "robot": robot, "step": k + n, "tick": tick + n}

    def command(self, st, fly=None, lead=None):
        if self.mod is None or st.get("heat") != self.heat:
            self.mod, self.heat = load_skill(self.path), st.get("heat")
        state = self.predicted(st, lead)
        if fly is not None and fly.get("type") == "fly":
            cmd = self.mod.fly(fly["vx"], fly["vy"], fly["vz"], fly["yaw_rate"], fly["duration"], state=state,
                               spec=self.spec)
        else:
            cmd = self.mod.step(state=state, spec=self.spec)
        if not isinstance(cmd, dict) or cmd.get("type") != "acro":
            return None
        k = int(st.get("step", st.get("tick", 0)))
        gap = k - self.last_k if self.last_k is not None and 0 < k - self.last_k <= 10 else 1
        self.last_k = k
        dt = float((self.spec.get("race_timing") or {}).get("control_dt_s") or 0.01)
        return {**cmd, "duration": round(min(max(self.DURATION, (gap + 1) * dt), self.DURATION_MAX), 4)}


def flying(st) -> bool:
    return st.get("world", "running") == "running" and not st.get("flight_over") and "robot" in st


class OpenReference(Reference):
    """The low level's open-control oracle (sport.toml [modes.low] oracle_class): the camera reference's decisions
    (decide = Reference.act: a fly every CADENCE game seconds from the FPV image) lowered locally to acro commands by
    our reference velocity skill (control = Lowering, the state rolled forward over the command's measured lead).
    Two loops (play, the live match: core/client.py main runs it): a control thread that sends an acro command at
    every control step (each act's reply is the state at its effect step: the next command answers it at once, its
    lead the last act's measured steps from state to effect) and a camera thread that observes once per decision and
    hands the control thread its fly. One loop (act: in-process play, the match's peer pilot): the decision, then the
    lowering, one acro command per decision point (every_s), its lead this decision's own compute time.
    With `truth` the truth-perception variant (screening calibration)."""

    every_s = 0.01                                # the one loop's wait after each decision (game seconds): one control
                                                  # step (each observation's image already waits for the camera latency)
    PERSIST = True                                # keep-clear only on a drone seen at two decisions in a row
    EFFECT_STEPS = 1.0                            # a fly decision is lowered at the control thread's next step

    def __init__(self, spec, seat, seed=0, truth=None, skill=None):
        super().__init__(spec, seat, seed, truth)
        self.low = Lowering(spec, skill)

    def decide(self, view):
        """The camera decision: a fly body or None (not yet due, no image)."""
        if self.traffic is not None and self.PERSIST and not isinstance(self.traffic, Persistent):
            self.traffic = Persistent(self.traffic)
        return Reference.act(self, view)

    def control(self, st, fly=None, lead=0):
        """The acro command for the state st (with a new fly decision or None), lead steps before it takes effect."""
        return self.low.command(self.estimated(st), fly, self.low.delay + int(lead))

    def act(self, view):
        st = view["state"]
        if not flying(st):
            return None
        w0 = time.perf_counter()
        fly = self.decide(view)
        lead = 0                                  # in-process: the act takes effect at once
        if self.clock.period > 0:                 # live: this decision's compute so far + the next step boundary
            lead = int(round((time.perf_counter() - w0) / self.clock.period + 1.0))
        return self.control(st, fly, lead)

    def play(self, c):
        """The live loop (core/client.py main: the session is open and started). Returns the final state."""
        import threading
        sys.setswitchinterval(0.0005)             # the control thread gets the interpreter within ~1 ms of its reply
        period = self.clock.period or 0.01
        box = {"fly": None, "done": False, "error": None}
        lock = threading.Lock()
        cam = type(c)(c.base, c.seat)             # a Seat of its own (core/client.py: one Seat per thread)

        def camera():
            last = None
            try:
                while not box["done"]:
                    t_obs = time.monotonic()
                    view = cam.call("observe", {})
                    now = view.get("now") or {}
                    if now.get("done"):
                        break
                    obs = view.get("observation") or {}
                    fr = (obs.get("frames") or [{}])[0].get("step")
                    due = 0.05
                    if now.get("world") == "running" and flying(now) and fr != last:
                        last = fr
                        body = self.decide({"state": now, "observation": obs})
                        if body is not None:
                            with lock:
                                box["fly"] = body
                        due = self.next_t - float(now.get("time_s", 0.0))
                    wait = max(0.8 * period, due / self.clock.dt * period - (time.monotonic() - t_obs))
                    time.sleep(min(wait, 0.5))
            except Exception as exc:  # noqa: BLE001 - the control thread ends the loop and re-raises
                box["error"] = exc
            finally:
                box["done"] = True

        th = threading.Thread(target=camera, name="drone-camera", daemon=True)
        th.start()
        st, lead = c.call("status", {}), 1
        try:
            while not st.get("done"):
                if box["error"] is not None:
                    raise box["error"]
                if st.get("world") == "frozen" and st.get("phase") == "review" and not (st.get("ready") or {}).get(
                        c.seat):
                    why, plan = self.review(st)
                    c.call("ready", {"why": why, "plan": plan})
                if st.get("world") == "running" and flying(st):
                    with lock:
                        fly, box["fly"] = box["fly"], None
                    cmd = self.control(st, fly, lead)
                    if cmd is not None:
                        rep = c.act(cmd)
                        if rep.get("now") and rep.get("effect_step") is not None and not rep.get("http_status"):
                            lead = min(max(1, int(rep["effect_step"]) - int(st.get("step", 0))), 10)
                            st = rep["now"]
                            continue
                        st = rep.get("now") or c.call("status", {})
                        continue
                st = (c.call("wait", {"dt": 0.01 if flying(st) else 0.05}).get("now") or c.call("status", {}))
        finally:
            box["done"] = True
            th.join(timeout=5.0)
        return st


class Persistent:
    """Traffic whose keep-clear factor takes effect only when the previous decision also called for one (a drone seen
    at two decisions in a row): a single-frame false detection close ahead (e.g. a lit part of a gate in the LED hue
    band) no longer brakes the drone hard for one decision, which a program flying acro with its own latency does
    not ride out as smoothly as the platform's velocity controller does. A real drone in the way is kept clear of one
    decision (0.1 s) later."""

    def __init__(self, t):
        self.t, self.prev = t, 1.0

    def see(self, *a, **k):
        return self.t.see(*a, **k)

    def adjust(self, v, pos, gate=None, corr=None, skip=None):
        v = np.asarray(v, float)
        self.t.t_now = getattr(self, "t_now", None)
        self.t.gate = gate
        f = self.t.factor(v, pos, skip)
        used, self.prev = max(f, self.prev), f
        c = np.zeros(3) if corr is None else np.asarray(corr, float)
        return used * (v - c) + c if used < 1.0 else v
