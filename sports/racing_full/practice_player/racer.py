"""racing_full practice player (formats race, time_trial and passing; core/practice_player.py): the practice racer.
The platform's strongest race program, a black box in its own container: the reference driver's line, speed plan, tracking and racecraft
(this file holds its own copy of them, so that it uses no official file), but it sees the other cars' true place on
the track (declared: sport.toml [devworld.practice_player] truth_state; the plugin adds `truth_world` to the
observation of a practice player's car only, never to a practising seat's) instead of finding them in its camera.
Its own car it drives from the same GNSS/INS fix, wheel speeds and race control as a seat. A new unit (a run or an
attempt of formats time_trial and passing: the cars back on the grid) starts its tracking and racecraft afresh; it
sends nothing while the world is frozen.

    Racer(spec, seat, seed).act(view) -> {"type": "drive", ...} | None
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np

G, RHO_DEFAULT = 9.81, 1.20
GRIP_CALIB, F_PLAN = 0.90, 0.95


# ------------------------------------------------------------------------------------------------ geometry helpers
def min_curvature_offsets(c, nrm, lim, reweight=4, iters=60, smooth=1e-3):
    N = len(c)
    I = np.eye(N)
    Dm = np.roll(I, -1, axis=1) - 2 * I + np.roll(I, 1, axis=1)
    A0 = [Dm * nrm[:, d][None, :] for d in range(2)]
    b0 = [-(Dm @ c[:, d]) for d in range(2)]
    R = I - np.roll(I, 1, axis=1)
    n = np.zeros(N)
    base = np.mean(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1))
    for _ in range(reweight):
        p = c + n[:, None] * nrm
        seg = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
        w = (base / (0.5 * (seg + np.roll(seg, 1)))) ** 2
        H = smooth * R.T @ R
        g = np.zeros(N)
        for d in range(2):
            Aw = A0[d] * w[:, None]
            H += Aw.T @ Aw; g += Aw.T @ (w * b0[d])
        fixed = np.zeros(N, bool); val = np.zeros(N); x = np.zeros(N)
        for _ in range(iters):
            free = ~fixed
            x = val.copy()
            x[free] = np.linalg.solve(H[np.ix_(free, free)], g[free] - H[np.ix_(free, fixed)] @ val[fixed])
            viol = free & (np.abs(x) > lim + 1e-9)
            release = fixed & (np.sign(val) * (H @ x - g) > 0)
            if not viol.any() and not release.any():
                break
            fixed[viol] = True; val[viol] = np.sign(x[viol]) * lim
            fixed[release] = False
            val = np.where(fixed, val, x)
        n = np.clip(x, -lim, lim)
    return n


class Path:
    def __init__(self, p, ds=2.0):
        seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
        sc = np.concatenate([[0], np.cumsum(seg)])
        L = sc[-1]; n = int(round(L / ds))
        s = np.linspace(0, L, n, endpoint=False); pp = np.vstack([p, p[:1]])
        x = np.interp(s, sc, pp[:, 0]); y = np.interp(s, sc, pp[:, 1])
        self.xy = np.c_[x, y]; self.s = s; self.length = L; self.ds = L / n; self.n = n
        dx = (np.roll(x, -1) - np.roll(x, 1)) / (2 * self.ds); dy = (np.roll(y, -1) - np.roll(y, 1)) / (2 * self.ds)
        ddx = (np.roll(x, -1) - 2 * x + np.roll(x, 1)) / self.ds ** 2; ddy = (np.roll(y, -1) - 2 * y + np.roll(y, 1)) / self.ds ** 2
        k = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)
        self.kappa = np.convolve(np.concatenate([k[-2:], k, k[:2]]), np.ones(5) / 5, mode='valid')
        self.psi = np.unwrap(np.arctan2(dy, dx))
        self.tangent = np.c_[np.cos(self.psi), np.sin(self.psi)]
        self.normal = np.c_[-self.tangent[:, 1], self.tangent[:, 0]]

    def nearest(self, p, hint=None, window=60):
        if hint is None:
            return int(np.argmin(np.sum((self.xy - p) ** 2, axis=1)))
        idx = (hint + np.arange(-window // 4, window)) % self.n
        return int(idx[np.argmin(np.sum((self.xy[idx] - p) ** 2, axis=1))])


# ------------------------------------------------------------------------------------------------ vehicle model
class Vehicle:
    def __init__(self, veh, geo):
        self.m = veh['mass_kg']; self.L = geo['wheelbase_m']; self.r = geo['wheel_radius_m']
        self.lf, self.lr = veh['cg_to_front_axle_m'], veh['cg_to_rear_axle_m']
        self.wf = veh['front_weight_share']; self.ClA, self.CdA = veh['ClA_m2'], veh['CdA_m2']
        self.af = veh['aero_front_share']; self.rho = veh.get('air_density', RHO_DEFAULT)
        ty = veh['tyres']
        self.mu_f, self.mu_r, self.Fz0, self.ls = ty['peak_mu_front'], ty['peak_mu_rear'], ty['nominal_load_n'], ty['load_sensitivity']
        self.P, self.T = veh['power_max_w'], veh['torque_max_nm']; self.gears = veh['gear_ratios_overall']
        self.eta = veh['driveline_efficiency']; self.Tb = veh['brake_torque_max_nm']
        self.rpm_idle, self.rpm_max = veh['rpm_idle'], veh['rpm_max']
        self.steer_max = veh['steer_max_rad']

    def mu(self, Fz, mu0):
        return mu0 * np.clip(1 - self.ls * (Fz / self.Fz0 - 1), 0.5, 1.2)

    def lat_grip(self, v):
        down = 0.5 * self.rho * self.ClA * np.asarray(v, float) ** 2
        Ff = self.wf * self.m * G + self.af * down; Fr = (1 - self.wf) * self.m * G + (1 - self.af) * down
        return GRIP_CALIB * np.minimum(self.mu(Ff / 2, self.mu_f) * Ff * self.L / self.lr, self.mu(Fr / 2, self.mu_r) * Fr * self.L / self.lf)

    def profile(self, path, f=F_PLAN, caps=None, v_cap=95.0):
        """Speed plan on `path` (caps: per-point speed limits, e.g. the yellow sector)."""
        m, k, n, ds = self.m, np.abs(path.kappa), path.n, path.ds
        vl = np.full(n, v_cap)
        for _ in range(30):
            vn = np.minimum(np.sqrt(f * self.lat_grip(vl) / m / np.maximum(k, 1e-6)), v_cap)
            if np.max(np.abs(vn - vl)) < 1e-3: break
            vl = 0.5 * (vl + vn)
        if caps is not None:
            vl = np.minimum(vl, caps)
        v = np.tile(vl, 3); kk = np.tile(k, 3)

        def ell(vv, kap):
            tot = self.lat_grip(vv) * f / m
            return math.sqrt(max(tot * tot - (vv * vv * kap) ** 2, 0.0))
        for i in range(1, 3 * n):
            vv = v[i - 1]
            drag = 0.5 * self.rho * self.CdA * vv * vv / m
            Feng = min(self.P * self.eta / max(vv, 1.0), self.T * self.gears[0] * self.eta / self.r)
            down = 0.5 * self.rho * self.ClA * vv * vv
            Fr = (1 - self.wf) * m * G + (1 - self.af) * down
            ax = min(min(Feng, f * self.mu(Fr / 2, self.mu_r) * Fr) / m, ell(vv, kk[i - 1])) - drag
            v[i] = min(v[i], math.sqrt(max(vv * vv + 2 * ax * ds, 0.0)))
        for i in range(3 * n - 2, -1, -1):
            vv = v[i + 1]
            ax = ell(vv, kk[i + 1]) + 0.5 * self.rho * self.CdA * vv * vv / m
            v[i] = min(v[i], math.sqrt(vv * vv + 2 * ax * ds))
        v = v[n:2 * n]
        return v, (np.roll(v, -1) ** 2 - v ** 2) / (2 * ds)


# ------------------------------------------------------------------------------------------------ the driver
class Driver:
    """Pure pursuit + speed feed-forward/feedback + own TC/ABS + gears; latency-compensated pose."""

    def __init__(self, veh, delay_s=0.03, kv=2.5, look_k=0.32, look_min=9.0, preview_s=0.2):
        self.veh, self.delay, self.kv, self.look_k, self.look_min, self.preview = veh, delay_s, kv, look_k, look_min, preview_s
        self.tc = self.abs = 1.0
        self.idx = None

    def act(self, path, vprof, aprof, ins, wheel_v, rpm, gear, offset=0.0, v_limit=None):
        V = self.veh
        x, y, yaw = ins['x_m'], ins['y_m'], ins['yaw_rad']
        v = math.hypot(ins['vx_m_s'], ins['vy_m_s']); r = ins['yaw_rate_rad_s']; D = self.delay
        x, y, yaw = x + v * math.cos(yaw + 0.5 * r * D) * D, y + v * math.sin(yaw + 0.5 * r * D) * D, yaw + r * D
        self.idx = path.nearest(np.array([x, y]), self.idx)
        i = self.idx
        Ld = max(self.look_min, self.look_k * v)
        j = (i + int(Ld / path.ds)) % path.n
        tx, ty = path.xy[j] + offset * path.normal[j]
        alpha = math.atan2(ty - y, tx - x) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        steer = float(np.clip(math.atan2(2 * V.L * math.sin(alpha), math.hypot(tx - x, ty - y)), -V.steer_max, V.steer_max))
        jp = (i + int(max(v, 5.0) * self.preview / path.ds)) % path.n
        v_t, a_ff = float(vprof[jp]), float(aprof[jp])
        if v_limit is not None and v_limit < v_t:
            v_t, a_ff = v_limit, min(a_ff, 0.0)
        a_des = a_ff + self.kv * (v_t - v)
        m = V.m
        drag = 0.5 * V.rho * V.CdA * v * v
        down = 0.5 * V.rho * V.ClA * v * v
        ay = v * v * abs(path.kappa[i])
        Fr = (1 - V.wf) * m * G + (1 - V.af) * down
        F = m * a_des + drag
        F = min(F, math.sqrt(max((0.92 * V.mu(Fr / 2, V.mu_r) * Fr) ** 2 - (m * ay * V.lf / V.L) ** 2, 0.0)))
        Ft = 0.95 * V.mu((m * G + down) / 4, 0.5 * (V.mu_f + V.mu_r)) * (m * G + down)
        F = max(F, -math.sqrt(max(Ft ** 2 - (m * ay) ** 2, 0.0)))
        w_e = max(rpm, V.rpm_idle) * 2 * math.pi / 60
        if F >= 0:
            Fmax = min(V.T, V.P / w_e) * V.gears[gear - 1] * V.eta / V.r
            thr, brk = min(F / max(Fmax, 1.0), 1.0), 0.0
        else:
            thr, brk = 0.0, min(-F / (V.Tb / V.r), 1.0)
        vref = max(v, 3.0)
        slip_r = (0.5 * (wheel_v[2] + wheel_v[3]) - v) / vref
        slip_b = max(v - min(wheel_v[2], wheel_v[3]), v - min(wheel_v[0], wheel_v[1])) / vref
        ct = float(np.clip(1 - (slip_r - 0.06) * 15, 0, 1)); cb = float(np.clip(1 - (slip_b - 0.08) * 10, 0, 1))
        self.tc = ct if ct < self.tc else 0.8 * self.tc + 0.2 * ct
        self.abs = cb if cb < self.abs else 0.8 * self.abs + 0.2 * cb
        thr *= self.tc; brk *= self.abs
        ww = max(v, 0.1) / V.r
        rpm_of = lambda g: ww * V.gears[g - 1] * 60 / (2 * math.pi)
        g = gear
        if g < len(V.gears) and rpm_of(g) > 10300: g += 1
        elif g > 1 and rpm_of(g - 1) < 9600: g -= 1
        return {"type": "drive", "throttle": round(thr, 6), "brake": round(brk, 6), "steer": round(steer, 6), "gear": int(g)}


def decode(view):
    obs = view.get("observation") or {}
    b64 = obs.get("image_png_b64")
    if not b64:
        return None
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    for t in obs.get("tiles") or []:
        if t.get("camera") == "front":
            im = im.crop((t["x"], t["y"], t["x"] + t["width"], t["y"] + t["height"]))
    return np.asarray(im, dtype=np.int16)


def paint_hue(rgba):
    """The hue (degrees) of a paint given as an "r g b a" string (/spec config.field paint_rgba)."""
    r, g, b = (float(x) for x in str(rgba).split()[:3])
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 1e-9:
        return 0.0
    if mx == r:
        h = ((g - b) / (mx - mn)) % 6
    elif mx == g:
        h = (b - r) / (mx - mn) + 2
    else:
        h = (r - g) / (mx - mn) + 4
    return 60.0 * h


def hue_image(img):
    """(hue in degrees, saturation, value) arrays of an RGB image (int)."""
    f = img.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx, mn = f.max(axis=2), f.min(axis=2)
    c = mx - mn
    cs = np.maximum(c, 1e-6)
    h = np.where(mx == r, ((g - b) / cs) % 6, np.where(mx == g, (b - r) / cs + 2, (r - g) / cs + 4)) * 60.0
    return h, c / np.maximum(mx, 1e-6), mx


def detect_cars(img, ins, ref, hues, tol=11.0):
    """The cars in the front image by paint hue: {seat: (centre-line s of its lower painted edge, lateral, distance)}.
    For each hue, the saturated pixels of that hue (outside the own car's body at the bottom of the frame) are grouped
    by column; a group is projected to the road through its lowest pixel (the paint's lower edge about 0.25 m up)
    and kept when it lies on the road and its width fits a car at that distance (kerbs and barriers do not)."""
    h, sat, val = hue_image(img)
    H = img.shape[0]
    base = (sat > 0.55) & (val > 0.25)
    base[int(0.62 * H):, :] = False                    # the own car's bodywork and halo
    out = {}
    x0, y0, yaw = ins['x_m'], ins['y_m'], ins['yaw_rad']
    pos, right, up = (np.asarray(ref.cam_mount[k], float) for k in ('pos_m', 'image_right', 'image_up'))
    fwd = -np.cross(right, up)
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cyaw, -syaw, 0], [syaw, cyaw, 0], [0, 0, 1.0]])
    cam_w = np.array([x0, y0, ref.h_cg]) + Rz @ pos
    for sid, hue in hues.items():
        dh = np.abs((h - hue + 180.0) % 360.0 - 180.0)
        mask = base & (dh < tol)
        if mask.sum() < 4:
            continue
        cols = np.nonzero(mask.any(axis=0))[0]
        groups = np.split(cols, np.nonzero(np.diff(cols) > 3)[0] + 1)
        best = None
        for gcols in groups:
            if len(gcols) < 2:
                continue
            sub = mask[:, gcols[0]:gcols[-1] + 1]
            rows = np.nonzero(sub.any(axis=1))[0]
            if sub.sum() < 6:
                continue
            v_px = rows.max() + 0.5; u_px = 0.5 * (gcols[0] + gcols[-1]) + 0.5
            w_px, h_px = gcols[-1] - gcols[0] + 1, rows.max() - rows.min() + 1
            d_cam = fwd + ((u_px - ref.cam_w / 2) / ref.cam_f) * right - ((v_px - ref.cam_h / 2) / ref.cam_f) * up
            d = Rz @ d_cam
            if d[2] >= -1e-4:
                continue
            tt = (0.25 - cam_w[2]) / d[2]
            p = cam_w[:2] + tt * d[:2]
            i = ref.centre.nearest(p)
            lat = float((p - ref.centre.xy[i]) @ ref.centre.normal[i])
            if abs(lat) > ref.W / 2 + 3 or tt > 150:
                continue
            w_exp = ref.cam_f * 1.9 / max(tt, 1.0)
            if not (0.25 * w_exp < w_px < 3.0 * w_exp) or h_px < 0.2 * ref.cam_f * 0.8 / max(tt, 1.0):
                continue
            if best is None or tt < best[2]:
                best = (i * ref.centre.ds, lat, tt)
        if best is not None:
            out[sid] = best
    return out


class RaceCraft:
    """Racecraft of a six-car race on the reference line (the reference driver's and the test drivers'): the other
    cars come as {id: (centre-line s, lateral, speed, age_s)}. Lanes are lateral offsets from the centre line.
    Follow a car ahead in its lane (its speed + 0.5 x (gap - 14 m), harder when closing fast); pass it on a straight
    with room to finish before the braking point, in the free lane 4.2 m beside it (the inside of the next corner
    first), then move back to the line once 10 m clear; never move sideways towards a car within 7 m along the
    track on that side; give up a pass that cannot be finished and the line regained (3 m/s sideways) before the
    braking point; formation: race control's speed limit and no passing; blue flag: 3.5 m off the line and 8 %
    slower on straights."""

    def __init__(self, centre, line, line_cs, vplan, width):
        self.c, self.line, self.line_cs, self.vplan, self.W = centre, line, line_cs, vplan, width
        L = centre.length
        self.L = L
        self.line_lat = np.array([float((line.xy[j] - centre.xy[centre.nearest(line.xy[j])]) @
                                        centre.normal[centre.nearest(line.xy[j])]) for j in range(line.n)])
        straight = np.abs(line.kappa) < 0.003
        left = np.zeros(line.n)                             # metres of straight left ahead of each line point
        run = 0.0
        for k in range(2 * line.n - 1, -1, -1):
            j = k % line.n
            run = run + line.ds if straight[j] else 0.0
            if k < line.n:
                left[j] = run
        self.left = left
        self.reset()

    def reset(self):
        self.mode, self.lane, self.target, self.off = 'line', 0.0, None, 0.0
        self.held = 0.0
        self.j = None
        self.grid_lat = None                                # the lane it starts in (the staggered grid)

    def gap(self, s_other, s_me):
        return (s_other - s_me + self.L / 2) % self.L - self.L / 2

    def decide(self, p, v, others, rc, dt):
        c, line = self.c, self.line
        self.j = j = line.nearest(p, self.j)
        i = c.nearest(p)
        s_me = i * c.ds
        lat_me = float((p - c.xy[i]) @ c.normal[i])
        lat_line = float(self.line_lat[j])
        form = rc.get('flag') == 'formation'
        if self.grid_lat is None:                           # start in the grid lane (no swerve onto the line)
            self.grid_lat = lat_me
            self.off = lat_me - lat_line
        cars = [(k, self.gap(o[0], s_me), o[1], o[2]) for k, o in others.items()]
        path_lat = lat_line + self.off
        v_lim = None
        ahead = [x for x in cars if 0.0 < x[1] < 80.0 and abs(x[2] - path_lat) < 2.8]
        near = min(ahead, key=lambda x: x[1]) if ahead else None
        if near is not None:
            _, g, _, vb = near
            v_lim = max(5.0, vb + 0.5 * (g - (18.0 if form else 14.0)))
            clo = v - vb
            if clo > 0 and g - 7.0 < 2.0 * clo:
                v_lim = min(v_lim, max(3.0, vb - 3.0))
            if clo > 0 and g - 7.0 < 1.0 * clo:
                v_lim = 0.0
            self.held = self.held + dt if g < 30.0 else 0.0
        else:
            self.held = 0.0
        if form:
            mx = rc.get('max_velocity_kmh')
            if mx:
                v_lim = min(v_lim if v_lim is not None else 1e9, mx / 3.6 - 1.5)
            self.mode = 'line'                               # formation: keep the grid lane (single file)
            self.off = self._move(self.off, self.grid_lat - lat_line, cars, lat_line, dt)
            return self.off, v_lim
        plan_here = float(self.vplan[j])
        if self.mode == 'line' and near is not None and near[1] < 45.0 and self.left[j] > 220.0 and v > 25.0 \
                and (plan_here > near[3] + 1.5 or self.held > 2.0):
            lane = self._free_lane(near, cars, j)
            if lane is not None:
                self.mode, self.lane, self.target = 'pass', lane, near[0]
        if self.mode == 'pass':
            tgt = next((x for x in cars if x[0] == self.target), None)
            brake_d = (v * v - float(self.vplan[(j + int(self.left[j] / line.ds)) % line.n]) ** 2) / (2 * 30.0)
            if tgt is None or tgt[1] < -10.0:
                self.mode = 'rejoin'
            elif self.left[j] < brake_d + v * (0.8 + abs(self.off) / 3.0) and tgt[1] > -4.0:
                self.mode = 'rejoin'                     # no room to finish (and to move back): drop back behind it
                v_lim = min(v_lim if v_lim is not None else 1e9, max(5.0, tgt[3] - 4.0))
            else:
                want = self.lane - lat_line
                self.off = self._move(self.off, want, cars, lat_line, dt)
                lane_cars = [x for x in cars if 0.0 < x[1] < 60.0 and abs(x[2] - (lat_line + self.off)) < 2.6]
                v_lim = None
                if lane_cars:
                    _, g, _, vb = min(lane_cars, key=lambda x: x[1])
                    v_lim = max(5.0, vb + 0.5 * (g - 14.0))
                return self.off, v_lim
        if rc.get('blue') and self.left[j] > 100.0:
            room = self.W / 2 - 1.6
            want = float(np.clip(lat_line + 3.5 if lat_line < 0 else lat_line - 3.5, -room, room)) - lat_line
            self.off = self._move(self.off, want, cars, lat_line, dt)
            v_lim = min(v_lim if v_lim is not None else 1e9, 0.92 * plan_here)
            return self.off, v_lim
        if self.mode == 'rejoin' and abs(self.off) < 0.2:
            self.mode = 'line'
        self.off = self._move(self.off, 0.0, cars, lat_line, dt, rate=1.0 if self.mode == 'line' else 3.0)
        return self.off, v_lim

    def _move(self, off, want, cars, lat_line, dt, rate=3.0):
        """Move the lane offset towards `want` at most `rate` m/s sideways (3; back onto the line 1), never towards a
        car within 7 m along the track on that side."""
        step = float(np.clip(want - off, -rate * dt, rate * dt))
        if abs(step) < 1e-9:
            return off
        me = lat_line + off
        for _, g, lat, _ in cars:
            if abs(g) < 7.0 and (lat - me) * step > 0 and abs(lat - me) < 3.2:
                return off
        return off + step

    def _free_lane(self, near, cars, j):
        room = self.W / 2 - 1.4
        n = self.line.n
        k_next = float(np.mean(self.line.kappa[(j + int(self.left[j] / self.line.ds) + np.arange(5, 30)) % n]))
        cands = [x for x in (near[2] + 4.2, near[2] - 4.2) if abs(x) <= room]
        cands.sort(key=lambda x: -x * np.sign(k_next))       # the inside of the next corner first
        for lane in cands:
            if all(not (-12.0 < g < 30.0 and abs(lat - lane) < 2.6) for k, g, lat, _ in cars if k != near[0]):
                return lane
        return None


class Racer:
    """The practice racer: the reference line and speed plan, pure pursuit with latency compensation, its own
    traction control / ABS / gears (Driver) and the six-car racecraft (RaceCraft), the other cars from truth_world."""

    def __init__(self, spec, seat, seed=0):
        self.seat = seat
        geo, veh = spec['geometry'], spec['vehicle']
        self.veh = Vehicle(veh, geo)
        self.centre = Path(np.asarray(geo['centreline'], float), ds=2.0)
        self.W = geo['width_m']
        act, tm = spec.get('action') or {}, spec.get('timing') or {}
        lead = int(act.get('layer_delay_steps') or 0) + int(tm.get('effect_delay_steps') or 0)
        self.dt = spec['race_timing']['control_dt']
        self.delay = lead * self.dt
        c4, n4 = self.centre.xy[::2], self.centre.normal[::2]
        off = min_curvature_offsets(c4, n4, self.W / 2 - 1.8)
        self.line = Path(c4 + off[:, None] * n4, ds=2.0)
        self.line_cs = np.array([self.centre.nearest(p) * self.centre.ds for p in self.line.xy])
        self.v0, self.a0 = self.veh.profile(self.line)
        self.craft = RaceCraft(self.centre, self.line, self.line_cs, self.v0, self.W)
        self.drv = Driver(self.veh, self.delay)
        self.t, self.obs_dt = 0.0, self.dt
        self.unit = None

    def others(self, st):
        tw = st.get('truth_world') or {}
        return {c['seat']: (float(c['s_m']), float(c['lat_m']), float(c['v_m_s']), 0.0)
                for c in tw.get('cars') or [] if c.get('seat') != self.seat}

    def act(self, view):
        st = view.get('state') or {}
        own = st.get('own') or {}
        if st.get('match_over') or own.get('status', 'running') != 'running':
            return None
        ins = own.get('ins')
        if not ins or st.get('awaiting_review'):
            return None
        if st.get('unit') != self.unit:                    # a new run or attempt: the cars are back on the grid
            if self.unit is not None:
                self.craft.reset()
                self.drv = Driver(self.veh, self.delay)
                self.t = 0.0
            self.unit = st.get('unit')
        t = float(st.get('unit_time_s') or 0.0)
        dt = max(0.0, t - self.t)
        self.t = t
        if 0 < dt < 0.5:
            self.obs_dt = 0.9 * self.obs_dt + 0.1 * dt
        self.drv.delay = self.delay + 0.5 * self.obs_dt
        v = math.hypot(ins['vx_m_s'], ins['vy_m_s'])
        offset, v_limit = self.craft.decide(np.array([ins['x_m'], ins['y_m']]), v, self.others(st),
                                            st.get('race_control') or {}, max(dt, self.dt))
        wheel = own.get('wheel_speeds_m_s') or [0, 0, 0, 0]
        return self.drv.act(self.line, self.v0, self.a0, ins, wheel, own.get('rpm', 3500), int(own.get('gear', 1)),
                            offset, v_limit)
