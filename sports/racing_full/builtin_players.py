"""racing_full built-in players (no simulator imports: /spec, the observation state and the camera images only).

Reference  the reference driver. It computes its own minimum-curvature line from the published centre line (time
           trial) or takes the published defender line (passing), plans a speed profile from the published vehicle
           data (aero, power, gears, brakes, tyre peak friction), tracks it by pure pursuit on its GNSS/INS fix with
           latency compensation, and does its own traction control, ABS and gear changes. It slows for the yellow
           sector race control announces. Passing: it finds the blue defender in the front camera image (lowest blue
           pixels projected to the road), predicts it between sightings from its published target speeds, follows in
           its slipstream, and overtakes on a straight long enough to get clear before the next braking zone.
Random     random pedals, steering and gears (a check policy).
"""
from __future__ import annotations

import base64
import io
import math
import random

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


class Reference:
    def __init__(self, spec, seat, seed=0):
        self.spec, self.seat = spec, seat
        geo, veh = spec['geometry'], spec['vehicle']
        self.veh = Vehicle(veh, geo)
        cl = np.asarray(geo['centreline'], float)
        self.centre = Path(cl, ds=2.0)
        self.W = geo['width_m']
        # the act's lead (core 0.5.0, e = r + L): game spec action.layer_delay_steps (+ the layer's effect delay), 0
        # for the driving layer; it was the declared reaction delay D = 3, now removed
        act, tm = spec.get('action') or {}, spec.get('timing') or {}
        lead = int(act.get('layer_delay_steps') or 0) + int(tm.get('effect_delay_steps') or 0)
        self.dt = spec['race_timing']['control_dt']
        self.delay = lead * self.dt
        self.passing = spec['config']['format'] == 'passing'
        c4 = self.centre.xy[::2]; n4 = self.centre.normal[::2]           # its own minimum-curvature line
        off = min_curvature_offsets(c4, n4, self.W / 2 - 1.8)
        self.line = Path(c4 + off[:, None] * n4, ds=2.0)
        if self.passing:
            dfd = spec['defender']
            self.pass_lead = dfd['pass_lead_m']
            self.start_gap = float(dfd.get('start_gap_m', 25.0))
        # centre-line s of every line point (for the yellow sector and the defender estimate)
        self.line_cs = np.array([self.centre.nearest(p) * self.centre.ds for p in self.line.xy])
        self.v0, self.a0 = self.veh.profile(self.line)
        self.v_def_base = self.v0.copy()                          # the defender model's speed base (own nominal plan)
        straight = np.abs(self.line.kappa) < 0.003               # the longest straight (where the reference attacks)
        best, cur, start = (0, 0), 0, 0
        for k in range(2 * self.line.n):
            if straight[k % self.line.n]:
                if cur == 0: start = k
                cur += 1
                if cur > best[1] - best[0]: best = (start, start + cur)
            else:
                cur = 0
        self.straight = (best[0] % self.line.n, best[1] % self.line.n)
        self.straight_len = (best[1] - best[0]) * self.line.ds
        cam = spec['camera']
        self.cam_mount = cam['mounts']['front']; self.cam_w, self.cam_h = cam['width'], cam['height']
        self.cam_f = (self.cam_h / 2) / math.tan(math.radians(cam['fovy_deg']) / 2)
        self.h_cg = veh['cg_height_m']
        # racecraft knobs: follow distance, dirty-air margin, tow distance, pull-out gap, rejoin lead [m]
        self.k_follow, self.k_dirty, self.k_tow, self.k_pull, self.k_rejoin = 10.0, 0.95, 7.0, 18.0, -15.0
        self.k_dive = False                                       # out-brake on the inside instead of aborting
        self.k_margin = 0.06                                      # pace margin behind it (the camera's pace estimate is noisy)
        self.k_copy = False                                       # follow its speed profile at your position (narrow play)
        self.k_window, self.k_start, self.k_decel, self.k_bmargin = 45.0, 0.4, 34.0, 0.8   # when to attack, when to give up
        self.v_scale = 1.0
        self.reset()

    def reset(self):
        self.drv = Driver(self.veh, self.delay)
        self.vprof, self.aprof = self.v0, self.a0
        self.yellow = None; self.unit = None
        self.mode = 'follow'; self.b_s = None; self.b_t = None; self.b_lat = 0.0; self.lane = 0.0; self.t = 0.0
        self.b_pace = getattr(self, 'b_pace', 0.85); self.b_since = 1.0; self.b_hist = []; self.laps_a = 0; self.sa_prev = None
        self.off_hold = 0.0; self.pulled = False; self.obs_dt = self.dt; self.off_cur = 0.0

    # ---------------------------------------------------------------- the defender
    def def_speed_at(self, cs):
        """The defender's expected speed at centre-line s: its estimated pace times the own plan there (it drives a
        racing line at a fixed share of a reference pace; the share is estimated from the camera track)."""
        i = int(np.argmin(np.abs(((self.line_cs - cs + self.centre.length / 2) % self.centre.length) - self.centre.length / 2)))
        return float(self.b_pace * self.v_def_base[i])

    def detect(self, img, ins):
        """The defender (blue paint) in the front image -> (centre-line s of its rear, lateral) or None."""
        if img is None:
            return None
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        mask = (b > 110) & (b > r + 70) & (b > g + 40)
        if mask.sum() < 4:
            return None
        cols = np.nonzero(mask.any(axis=0))[0]
        groups = np.split(cols, np.nonzero(np.diff(cols) > 3)[0] + 1)
        best = None
        x0, y0, yaw = ins['x_m'], ins['y_m'], ins['yaw_rad']
        pos, right, up = (np.asarray(self.cam_mount[k], float) for k in ('pos_m', 'image_right', 'image_up'))
        fwd = -np.cross(right, up)
        cyaw, syaw = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[cyaw, -syaw, 0], [syaw, cyaw, 0], [0, 0, 1.0]])
        cam_w = np.array([x0, y0, self.h_cg]) + Rz @ pos
        for gcols in groups:
            if len(gcols) < 2:
                continue
            sub = mask[:, gcols[0]:gcols[-1] + 1]
            rows = np.nonzero(sub.any(axis=1))[0]
            if sub.sum() < 6:
                continue
            v_px = rows.max() + 0.5; u_px = 0.5 * (gcols[0] + gcols[-1]) + 0.5
            w_px, h_px = gcols[-1] - gcols[0] + 1, rows.max() - rows.min() + 1
            d_cam = fwd + ((u_px - self.cam_w / 2) / self.cam_f) * right - ((v_px - self.cam_h / 2) / self.cam_f) * up
            d = Rz @ d_cam
            if d[2] >= -1e-4:
                continue
            tt = (0.25 - cam_w[2]) / d[2]                     # the blue paint's lower edge is about 0.25 m up
            p = cam_w[:2] + tt * d[:2]
            i = self.centre.nearest(p)
            lat = float((p - self.centre.xy[i]) @ self.centre.normal[i])
            if abs(lat) > self.W / 2 + 3 or tt > 150:
                continue
            w_exp = self.cam_f * 1.9 / max(tt, 1.0)          # a car seen from behind: 1.9 m wide, about 0.8 m of paint high
            if not (0.35 * w_exp < w_px < 2.5 * w_exp) or h_px < 0.25 * self.cam_f * 0.8 / max(tt, 1.0):
                continue
            if best is None or tt < best[2]:
                best = (i * self.centre.ds, lat, tt)
        return best

    # ---------------------------------------------------------------- act
    def act(self, view):
        st = view.get("state") or {}
        own = st.get("own") or {}
        if st.get("match_over") or st.get("awaiting_review") or own.get("dnf"):
            return None
        if st.get("unit") != self.unit:
            self.reset(); self.unit = st.get("unit")
        ins = own.get("ins")
        if not ins:
            return None
        t = float(st.get("unit_time_s") or 0.0)
        dt = max(0.0, t - self.t); self.t = t
        if 0 < dt < 0.5:                                       # compensate the command delay + half the decision period
            self.obs_dt = 0.9 * self.obs_dt + 0.1 * dt
        self.drv.delay = self.delay + 0.5 * self.obs_dt
        y = (st.get("race_control") or {}).get("yellow")
        if y and self.yellow is None:
            self.yellow = y
            rel = (self.line_cs - y['start_s_m']) % self.centre.length
            caps = np.where(rel < y['length_m'] + 15, y['limit_kmh'] / 3.6 - 1.5, 1e9)
            v, a = self.veh.profile(self.line, caps=caps)
            self.vprof, self.aprof = v * self.v_scale, a * self.v_scale ** 2
        wheel = own.get('wheel_speeds_m_s') or [0, 0, 0, 0]
        offset, v_limit = 0.0, None
        if self.passing:
            offset, v_limit = self.racecraft(view, st, ins, dt)
            step = 3.0 * max(dt, self.dt)                      # change lanes at most 3 m/s sideways
            self.off_cur += float(np.clip(offset - self.off_cur, -step, step))
            offset = self.off_cur
        return self.drv.act(self.line, self.vprof, self.aprof, ins, wheel, own.get('rpm', 3500), int(own.get('gear', 1)),
                            offset, v_limit)

    def racecraft(self, view, st, ins, dt):
        L = self.centre.length
        p = np.array([ins['x_m'], ins['y_m']])
        ia = self.centre.nearest(p)
        sa = ia * self.centre.ds
        v = math.hypot(ins['vx_m_s'], ins['vy_m_s'])
        if (st.get('passing') or {}).get('pass_complete'):
            return 0.0, None
        if self.sa_prev is not None and sa < self.sa_prev - L / 2:
            self.laps_a += 1
        self.sa_prev = sa
        if self.b_s is None:                                   # start: 25 m ahead on its line
            self.b_s, self.b_v = (sa + self.start_gap) % L, 0.0
        else:                                                  # predict: up to its target speed, its acceleration ~ 9 m/s^2
            vt = self.def_speed_at(self.b_s)
            self.b_v = min(vt, self.b_v + 9.0 * dt) if self.b_v < vt else vt
            self.b_s = (self.b_s + self.b_v * dt) % L
        det = self.detect(decode(view), ins)
        self.b_since += dt
        if det is not None:
            s_rear = det[0]
            meas = (s_rear + 2.6) % L                          # its centre, half a car ahead of its rear
            err = (meas - self.b_s + L / 2) % L - L / 2
            self.b_s = (self.b_s + 0.5 * err) % L
            if det[2] < 70.0:                                  # its speed: a line fit to the last second of sightings
                self.b_hist.append((self.t, sa + (meas - sa + L / 2) % L - L / 2 + self.laps_a * L))
                self.b_hist = [h for h in self.b_hist if self.t - h[0] <= 1.0]
                if len(self.b_hist) >= 4 and self.b_hist[-1][0] - self.b_hist[0][0] >= 0.6:
                    tt_, ss_ = np.array(self.b_hist).T
                    c2, c1, _c0 = np.polyfit(tt_ - tt_[-1], ss_, 2)   # quadratic: the speed now, not the mean
                    self.b_v = float(max(0.0, c1))
                    vp = self.def_speed_at(self.b_s) / max(self.b_pace, 1e-3)
                    if vp > 20.0 and self.b_v > 15.0 and abs(2 * c2) < 4.0:   # its pace, from steady stretches
                        self.b_pace = float(np.clip(0.9 * self.b_pace + 0.1 * self.b_v / vp, 0.6, 1.05))
            self.b_since = 0.0
            self.b_lat = det[1]
        gap = (self.b_s - sa + L / 2) % L - L / 2              # > 0: the defender is ahead
        lat_a = float((p - self.centre.xy[ia]) @ self.centre.normal[ia])
        j = self.line.nearest(p)
        vb = self.def_speed_at(self.b_s)
        st0, st1 = self.straight
        into = (j - st0) % self.line.n                           # points into the longest straight
        left = ((st1 - j) % self.line.n) * self.line.ds if into < (st1 - st0) % self.line.n else 0.0
        if self.mode == 'follow':
            v_lim = None
            if 0 < gap < 50:
                if self.k_copy:                                    # its speed where you are now: copy its profile
                    vb_here = self.def_speed_at(sa) * (1.0 - self.k_margin / max(self.b_pace, 0.5))
                else:                                              # its speed now
                    vb_here = vb
                v_lim = max(5.0, vb_here + 0.5 * (gap - self.k_follow))
                vb_now = min(self.b_v, vb) if self.b_since < 0.5 else vb
                closing = v - vb_now
                if closing > 0 and gap - 6.0 < 2.0 * closing:     # time to contact under 2 s: brake to below its speed
                    v_lim = min(v_lim, max(5.0, vb_now - 3.0))
                if closing > 0 and gap - 6.0 < 1.0 * closing:     # under 1 s: full braking
                    v_lim = 0.0
                if abs(self.line.kappa[j]) > 0.003:              # dirty air: less downforce behind a car
                    v_lim = min(v_lim, self.k_dirty * float(self.vprof[j]))
            if 0 < gap < self.k_window and left > self.k_start * self.straight_len and v > 25.0:
                self.mode = 'overtake'; self.pulled = False
            if self.mode == 'follow':
                self.off_hold *= math.exp(-dt / 1.0)
                return self.off_hold, v_lim
        rl = self.line.xy[j]
        ic = self.centre.nearest(rl)
        lane_off = self.lane - float((rl - self.centre.xy[ic]) @ self.centre.normal[ic])
        if self.mode == 'overtake':
            if not self.pulled and gap < self.k_pull:                 # out of the tow: pull out beside it
                room = self.W / 2 - 1.6
                cands = [x for x in (self.b_lat + 5.5, self.b_lat - 5.5) if abs(x) <= room]
                self.lane = min(cands, key=lambda x: abs(x - lat_a)) if cands else self.lane
                if self.k_dive:                                  # the inside of the next corner, clear of it
                    k_next = float(np.mean(self.line.kappa[(st1 + np.arange(5, 30)) % self.line.n]))
                    inside = math.copysign(room, k_next)
                    if abs(inside - self.b_lat) >= 3.5:
                        self.lane = inside
                self.pulled = True
            if gap < self.k_rejoin:
                self.mode = 'rejoin'
            elif left < (v * v - float(self.vprof[st1]) ** 2) / (2 * self.k_decel) + self.k_bmargin * v and gap > -8.0:
                self.mode = 'dive' if (self.k_dive and self.pulled and gap < 12.0) else 'abort'
            elif not self.pulled:                              # in its slipstream, right behind it
                self.lane = self.b_lat
                tow = self.lane - float((rl - self.centre.xy[ic]) @ self.centre.normal[ic])
                self.off_hold = tow
                return tow, max(5.0, vb + 0.6 * (gap - self.k_tow))
            else:
                self.off_hold = lane_off
                return lane_off, None
        if self.mode == 'dive':                                # out-brake it on the inside, then take the line
            if gap < self.k_rejoin:
                self.mode = 'rejoin'
            elif gap > 15.0:
                self.mode = 'follow'
            self.off_hold = lane_off
            return lane_off, None
        if self.mode == 'abort':                               # brake and drop back in its own lane, then tuck in
            if gap > 18.0:
                self.mode = 'follow'
            if gap < 10.0:
                self.off_hold = lane_off
            else:                                              # back to the line smoothly (1 s time constant)
                self.off_hold *= math.exp(-dt / 1.0)
            return self.off_hold, max(5.0, min(vb - 6.0, 0.85 * float(self.vprof[j])))
        return 0.0, None                                         # rejoin: back on the line, ahead of the defender

    def review(self, reply):
        return ("The unit ended.", "Same plan: the reference line, the speed plan, and for passing the slipstream pass.")


class Random:
    def __init__(self, spec, seat, seed=0):
        self.rng = random.Random(f"racing_full-random:{seat}:{seed}")

    def act(self, view):
        st = view.get("state") or {}
        if st.get("match_over") or st.get("awaiting_review"):
            return None
        return {"type": "drive", "throttle": round(self.rng.random(), 3), "brake": round(self.rng.random() * 0.3, 3),
                "steer": round(self.rng.uniform(-0.3, 0.3), 3), "gear": self.rng.randint(1, 6)}
