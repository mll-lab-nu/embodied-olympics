"""racing_full: the scripted driver (the passing defender, the test drivers; reads the true pose) = speed planner + path tracker.

Planner: quasi-steady-state speed profile on a path, with the car's own aero and load-sensitive grip:
  cornering  m * v^2 * kappa <= f_lat * mu(Fz) * (m g + 0.5 rho ClA v^2)
  driving    a_x <= min(engine power / traction of the rear axle, friction-ellipse remainder) - drag
  braking    a_x >= -(f_brake * friction-ellipse remainder + drag)
forward / backward passes over the closed path (two laps for periodicity).

Tracker: pure pursuit on the path (look-ahead grows with speed), speed by feed-forward acceleration + P feedback,
throttle / brake by inverting the planner's force model, gear by rpm thresholds. Outputs drive-by-wire commands.
"""
from __future__ import annotations

import math

import numpy as np

import car as carmod

G, RHO = carmod.G, carmod.RHO
GRIP_CALIB = 0.90


def mu_at(p, Fz, axle=None):
    mu = {'f': p['mu_f'], 'r': p['mu_r']}.get(axle, p['w_front'] * p['mu_f'] + (1 - p['w_front']) * p['mu_r'])
    return mu * np.clip(1 - p['load_sens'] * (Fz / p['Fz0'] - 1), 0.5, 1.2)


def axle_limited_grip(p, v):
    p = carmod.derived(p)
    m = p['mass']
    down = 0.5 * RHO * p['ClA'] * np.asarray(v, dtype=float) ** 2
    Fz_f = p['w_front'] * m * G + p['aero_front'] * down
    Fz_r = (1 - p['w_front']) * m * G + (1 - p['aero_front']) * down
    F_f = mu_at(p, Fz_f / 2, 'f') * Fz_f
    F_r = mu_at(p, Fz_r / 2, 'r') * Fz_r
    L = p['wheelbase']
    # GRIP_CALIB: the steer-ramp test (experiments.py pads) holds 0.88-0.92 of this axle model (lateral load
    # transfer with load-sensitive tyres, the steered front force's projection, body-frame measurement)
    return GRIP_CALIB * np.minimum(F_f * L / p['lr'], F_r * L / p['lf'])


def speed_profile(path, p, f_lat=0.90, f_brake=0.90, f_drive=0.95, v_cap=95.0):
    p = carmod.derived(p)
    m = p['mass']
    k = np.abs(path.kappa)
    n = len(k)

    def grip(v):
        # lateral force the car can hold at speed v [N]: the weaker axle limits (each axle carries its share
        # lr/L or lf/L of m*ay); axle loads from weight and aero balance; load-sensitive mu per wheel
        return axle_limited_grip(p, v)

    # cornering limit by fixed-point iteration
    v_lim = np.full(n, v_cap)
    for _ in range(30):
        ay = f_lat * grip(v_lim) / m
        v_new = np.minimum(np.sqrt(ay / np.maximum(k, 1e-6)), v_cap)
        if np.max(np.abs(v_new - v_lim)) < 1e-3: break
        v_lim = 0.5 * (v_lim + v_new)
    ds = path.ds
    v = np.tile(v_lim, 3)
    kk = np.tile(k, 3)

    def ellipse(vv, kap, frac):
        tot = grip(vv) * frac / m
        ay = vv * vv * kap
        return np.sqrt(np.maximum(tot * tot - ay * ay, 0.0))

    # forward pass (acceleration)
    for i in range(1, 3 * n):
        vv = v[i - 1]
        drag = 0.5 * RHO * p['CdA'] * vv * vv / m
        F_eng = min(p['P_max'] * p['eta'] / max(vv, 1.0), p['T_max'] * p['gears'][0] * p['eta'] / p['r_wheel'])
        down = 0.5 * RHO * p['ClA'] * vv * vv
        Fz_r = (1 - p['w_front']) * m * G + (1 - p['aero_front']) * down
        trac = f_drive * mu_at(p, Fz_r / 2, 'r') * Fz_r
        ax = min(F_eng, trac) / m
        ax = min(ax, ellipse(vv, kk[i - 1], f_drive)) - drag
        v[i] = min(v[i], math.sqrt(max(vv * vv + 2 * ax * ds, 0.0)))
    # backward pass (braking)
    for i in range(3 * n - 2, -1, -1):
        vv = v[i + 1]
        drag = 0.5 * RHO * p['CdA'] * vv * vv / m
        ax = ellipse(vv, kk[i + 1], f_brake) + drag
        v[i] = min(v[i], math.sqrt(vv * vv + 2 * ax * ds))
    v = v[n:2 * n]
    a = (np.roll(v, -1) ** 2 - v ** 2) / (2 * ds)
    return v, a, v_lim


class RefDriver:
    """Drive-by-wire controller tracking (path, v_profile)."""

    def __init__(self, path, v_prof, a_prof, p=None, look_k=0.32, look_min=9.0, preview_s=0.20, kv=2.5):
        self.path, self.v_prof, self.a_prof = path, v_prof, a_prof
        self.p = carmod.derived(p or carmod.PARAMS)
        self.look_k, self.look_min, self.preview_s, self.kv = look_k, look_min, preview_s, kv
        self.idx = 0; self.gear = 1; self.tc = 1.0; self.abs = 1.0; self.delay_comp = 0.0

    def act(self, x, y, yaw, v, rpm, gear, wheel_v=None, yaw_rate=None):
        """wheel_v: the four wheel speeds [m/s] (FL, FR, RL, RR), as the car's wheel-speed report gives them;
        used for traction control and ABS, which this driver does itself (the car has none).
        delay_comp > 0: predict the pose that far ahead (constant speed and yaw rate) before steering, the usual
        latency compensation of real stacks; 0 (default) = react to the pose as measured."""
        P, p = self.path, self.p
        if self.delay_comp > 0 and yaw_rate is not None:
            D = self.delay_comp
            x, y = x + v * math.cos(yaw + 0.5 * yaw_rate * D) * D, y + v * math.sin(yaw + 0.5 * yaw_rate * D) * D
            yaw = yaw + yaw_rate * D
        n = len(P.s)
        self.idx = P.nearest(np.array([x, y]), self.idx)
        i = self.idx
        # steering: pure pursuit
        Ld = max(self.look_min, self.look_k * v)
        j = (i + int(Ld / P.ds)) % n
        dx, dy = P.xy[j, 0] - x, P.xy[j, 1] - y
        alpha = math.atan2(dy, dx) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        Lw = p['wheelbase']
        steer = math.atan2(2 * Lw * math.sin(alpha), math.hypot(dx, dy))
        # speed
        jp = (i + int(max(v, 5.0) * self.preview_s / P.ds)) % n
        v_t, a_ff = self.v_prof[jp], self.a_prof[jp]
        a_des = a_ff + self.kv * (v_t - v)
        m = p['mass']
        drag = 0.5 * RHO * p['CdA'] * v * v
        ratio = p['gears'][gear - 1]
        w_e = max(rpm, p['rpm_idle']) * 2 * math.pi / 60
        F_drive_max = min(p['T_max'], p['P_max'] / w_e) * ratio * p['eta'] / p['r_wheel']
        F_need = m * a_des + drag
        # friction-ellipse limits with the planned lateral acceleration here (v^2 kappa)
        down = 0.5 * RHO * p['ClA'] * v * v
        ay = v * v * abs(P.kappa[i])
        Fz_r = (1 - p['w_front']) * m * G + (1 - p['aero_front']) * down
        Fr_max = 0.92 * mu_at(p, Fz_r / 2, 'r') * Fz_r
        Fr_lat = m * ay * p['lf'] / Lw
        F_need = min(F_need, math.sqrt(max(Fr_max ** 2 - Fr_lat ** 2, 0.0)))
        Ftot = 0.95 * mu_at(p, (m * G + down) / 4) * (m * G + down)
        F_need = max(F_need, -math.sqrt(max(Ftot ** 2 - (m * ay) ** 2, 0.0)) + 0 * drag)
        if F_need >= 0:
            throttle, brake = min(F_need / max(F_drive_max, 1.0), 1.0), 0.0
        else:
            F_brake_max = p['T_brake_max'] / p['r_wheel']
            throttle, brake = 0.0, min(-F_need / F_brake_max, 1.0)
        # traction control and ABS from the wheel speeds (slip-ratio feedback)
        if wheel_v is not None:
            vref = max(v, 3.0)
            slip_r = (0.5 * (wheel_v[2] + wheel_v[3]) - v) / vref
            slip_f = (v - min(wheel_v[0], wheel_v[1])) / vref
            slip_b = max(v - min(wheel_v[2], wheel_v[3]), v - min(wheel_v[0], wheel_v[1])) / vref
            cap_t = float(np.clip(1 - (slip_r - 0.06) * 15, 0, 1)); cap_b = float(np.clip(1 - (slip_b - 0.08) * 10, 0, 1))
            self.tc = cap_t if cap_t < self.tc else 0.8 * self.tc + 0.2 * cap_t      # cut at once, recover slowly
            self.abs = cap_b if cap_b < self.abs else 0.8 * self.abs + 0.2 * cap_b
            throttle *= self.tc; brake *= self.abs
        # gears by road speed with hysteresis: up above 10300 rpm, down when the lower gear would turn < 9600 rpm
        w_wheel = max(v, 0.1) / p['r_wheel']
        rpm_of = lambda gg: w_wheel * p['gears'][gg - 1] * 60 / (2 * math.pi)
        g = gear
        if g < len(p['gears']) and rpm_of(g) > 10300: g += 1
        elif g > 1 and rpm_of(g - 1) < 9600: g -= 1
        return dict(throttle=throttle, brake=brake, steer=steer, gear=g)


class Baseline:
    """Simple baselines: 'flat' = full throttle with pure pursuit on the centre line; 'slow' = constant speed."""

    def __init__(self, kind, path, p=None, v_const=30.0):
        self.kind = kind
        n = len(path.s)
        v = np.full(n, 200.0 if kind == 'flat' else v_const)
        self.drv = RefDriver(path, v, np.zeros(n), p=p, kv=3.0)

    def act(self, *a):
        return self.drv.act(*a)
