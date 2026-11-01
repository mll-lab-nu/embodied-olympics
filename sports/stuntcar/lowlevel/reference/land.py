"""stuntcar's low-level reference skill (robot and mode rule 4): the eight car skills built from the toolkit only
(/opt/ro/lib/stunt_lib.py: the car and tank model, the allocator, the course geometry), the way a low-level player
would. The control laws are the platform's (skills.Platform) re-derived for the low level's timing: the controller
runs every 3 control steps (30 ms) and its command acts 3 steps after the state it answers, so the landing law looks
LEAD = 0.14 s ahead (valves 25 ms, the estimate 10 ms, its own period and its own act latency).

    drive(speed) / boost(duration, throttle, air_kg) / attitude(roll_deg, pitch_deg, throttle, air_kg) /
    roll(turns, duration, throttle, air_kg) / land(sink, decel, throttle, air_kg) / line(y, on, throttle, air_kg) /
    main(duration, throttle, air_kg) / cut()      each sets its target and returns the thrust command for now
    step()                                         the thrust command for now (every 3 control steps)
Every function takes the keywords state (the seat's observation: `ins` is used) and spec (the game spec).
Module-level memory for one run; a new run (state["run"] changes) starts a new controller."""

from __future__ import annotations

import math
import sys

import numpy as np

sys.path.insert(0, "/opt/ro/lib")
import stunt_lib as L  # noqa: E402

G = L.G
AIR_SKILLS = ("boost", "attitude", "roll", "land", "line", "main")
DURATION = 0.06            # each command holds two decision periods (a late answer still has one in force)


class Controller:
    WN, ZETA = 5.0, 0.9
    TX_MAX = 22e3
    KP_Y, KD_Y, WN_YAW = 1.2, 2.2, 3.0
    BANK_MAX = math.radians(12.0)
    LEAD = 0.14
    AD_FRAC = 0.4

    def __init__(self, spec):
        self.car = L.Car(spec)
        c = self.car
        self.course = c.course
        self.speed = None
        self.boost = None
        self.att = (0.0, math.radians(-1.0))
        self.roll_prof = None
        self.roll_base = 0.0
        self.land_sink = None
        self.ad_frac = self.AD_FRAC
        self.line_y = 0.0
        self.main = None
        self.roll_acc = 0.0
        self.t_prev = None
        self.cap = {k: 1.0 for k in AIR_SKILLS}
        self.budget = {k: None for k in AIR_SKILLS}
        self.used = {k: 0.0 for k in AIR_SKILLS}
        self.att_on = True
        self.prev_air = None
        self.prev_share = None

    # ------------------------------------------------------------------ targets
    def request(self, k, a, t):
        if k in AIR_SKILLS:
            self.cap[k] = float(a.get("throttle", 1.0))
            b = float(a.get("air_kg", 0.0) or 0.0)
            self.budget[k] = b if b > 0 else None
            self.used[k] = 0.0
            if k == "attitude":
                self.att_on = True
        if k == "drive":
            self.speed = float(a["speed"])
        elif k == "boost":
            self.boost = t + float(a["duration"])
        elif k == "attitude":
            self.att = (math.radians(float(a["roll_deg"])), math.radians(float(a["pitch_deg"])))
            self.roll_base = self.att[0] + 2 * math.pi * round((self.roll_acc - self.att[0]) / (2 * math.pi))
            self.roll_prof = None
        elif k == "roll":
            self.roll_prof = (t, float(a["duration"]), 2 * math.pi * float(a["turns"]))
            self.roll_base = 2 * math.pi * round(self.roll_acc / (2 * math.pi))
        elif k == "land":
            s = float(a["sink"])
            self.land_sink = None if s < 0 else s
            self.ad_frac = float(a.get("decel", self.AD_FRAC))
        elif k == "line":
            self.line_y = float(a["y"]) if a.get("on", True) else None
        elif k == "main":
            self.main = t + float(a["duration"])
        elif k == "cut":
            self.boost = self.main = self.roll_prof = self.land_sink = None

    # ------------------------------------------------------------------ the command
    def command(self, ins, t):
        c = self.car
        dt = 0.01 if self.t_prev is None else max(t - self.t_prev, 0.0)
        self.t_prev = t
        R = L.quat_mat(np.array(ins["quat"]))
        x, y, z = ins["pos"]
        vx, vy, vz = ins["vel"]
        om = np.array(ins["omega"])
        air = not any(ins["tyre_contact"])
        m = c.m_dry + ins["air_kg"]
        p = ins["tank_bar"] * 1e5
        self.roll_acc += float(om[0]) * dt
        self._account(ins["air_kg"])
        u = np.zeros(c.n)
        w = np.array(ins["wheel_omega"])
        if air:
            wheels = np.clip(60.0 * (vx / c.r - w), -400, 400)
        elif self.speed is None:
            wheels = np.zeros(4)
        elif self.speed <= 0.05:
            Tb = 0.6 * m * G * c.r / 4
            wheels = np.clip(900.0 * (max(vx - 2.0, 0.0) / c.r - w), -Tb, Tb)
        else:
            dv = float(np.clip(self.speed - vx, -1.0, 2.0))
            wheels = np.clip(900.0 * ((vx + dv) / c.r - w), -c.Tw, c.Tw)
        boosting = self.boost is not None and t < self.boost
        if self.main is not None and t < self.main:
            u[c.MAIN] = self.cap["main"]
        steer = 0.0
        if not air and self.line_y is not None and vx > 3.0:
            psi_g = math.atan2(R[1, 0], R[0, 0])
            psi_d = float(np.clip(0.08 * (self.line_y - y) - 0.5 * vy / vx, -0.08, 0.08))
            steer = float(np.clip(1.2 * (psi_d - psi_g) - 0.1 * float(om[2]), -0.1, 0.1))
        if not air and not boosting:
            return u, np.clip(wheels * c.drv, -c.Tw, c.Tw), steer
        pitch_up = math.asin(max(-1.0, min(1.0, R[2, 0])))
        bank = 0.0
        if self.line_y is not None and self.roll_prof is None and R[2, 2] > 0.5:
            ay = -self.KP_Y * (y - self.line_y) - self.KD_Y * vy     # bank the lift towards the line
            bank = -float(np.clip(math.atan2(ay, G), -self.BANK_MAX, self.BANK_MAX))
        roll_ref, rr, ra = self.roll_base + self.att[0] + bank, 0.0, 0.0
        flipping = False
        if self.roll_prof is not None:
            t0, dur, ang = self.roll_prof
            s, ds, dds = L.min_jerk((t - t0) / dur)
            roll_ref, rr, ra = self.roll_base + ang * s, ang * ds / dur, ang * dds / dur ** 2
            flipping = t <= t0 + dur + 0.05
        wn, ze = self.WN, self.ZETA
        tx = float(np.clip(c.Ix * (ra + wn * wn * (roll_ref - self.roll_acc) + 2 * ze * wn * (rr - om[0])),
                           -self.TX_MAX, self.TX_MAX)) if self.att_on else 0.0
        pitch_ref = self.att[1]
        if any(j["hill"] for j in self.course["jumps"]) and vz < 0:
            imp = c.impact(x, z, vx, vz)
            if imp is not None and imp[0] < 0.9:
                pitch_ref = -imp[2]
        ty = c.Iy * (-wn * wn * (pitch_ref - pitch_up) - 2 * ze * wn * om[1]) if self.att_on else 0.0
        fz = 0.0
        if boosting:
            fz = c.F_lift
        elif self.land_sink is not None and vz < 0:
            F_av = c.F_lift * c.supply_scale(p)
            a_d = max(self.ad_frac * (F_av / m - G), 0.5)
            tilt = max(R[2, 2], 0.3)
            xa = x + vx * self.LEAD
            b = c.slope(xa)
            v_rel = vz + vx * math.tan(b)
            h = z + v_rel * self.LEAD - c.h_rest - 0.15 - (c.surface(xa) if b > 0 else c.surface(x + vx * (0.3 + self.LEAD)))
            v_ref = -(self.land_sink + math.sqrt(2 * a_d * max(h, 0.0)))
            if v_rel < v_ref + 0.2:
                fz = max(m * (G + a_d + 8.0 * (v_ref - v_rel)) / tilt, 0.0)
        pure = flipping and fz == 0.0
        owner = "boost" if boosting else "land" if fz > 0 else "roll" if flipping else "attitude"
        sc = c.supply_scale(p)
        if sc > 0:
            W = np.diag([1 / 2e3 if pure else 1 / 2e4, 1 / 2e3, 1 / 2e3])
            A = c.A * sc
            nv = A.shape[1]
            u[c.VERT] = L.nnls_box(np.vstack([W @ A, 0.005 * np.eye(nv)]),
                                   np.concatenate([W @ np.array([fz, tx, ty]), np.zeros(nv)]), ub=self.cap[owner])
            if self.line_y is not None and R[2, 2] > 0.5:               # heading: the front yaw nozzles
                psi = math.atan2(R[1, 0], R[0, 0])
                tz = c.Iz * (-self.WN_YAW ** 2 * psi - 2 * 0.9 * self.WN_YAW * float(om[2]))
                for k in c.YAW:
                    arm = c.yaw_arm[k] * sc
                    if arm * tz > 0:
                        u[k] = float(np.clip(tz / arm, 0.0, self.cap["line"]))
        self._remember(u, owner)
        return u, np.clip(wheels * c.drv, -c.Tw, c.Tw), steer

    def _remember(self, u, owner):
        c = self.car
        a = np.asarray(u) * c.At
        tot = float(a.sum())
        self.prev_share = None if tot <= 0 else {owner: float(a[c.VERT].sum()) / tot, "line": float(a[c.YAW].sum()) / tot,
                                                  "main": float(a[c.MAIN].sum()) / tot}

    def _account(self, air_kg):
        if self.prev_air is not None and self.prev_share is not None:
            dm = max(self.prev_air - air_kg, 0.0)
            for k, f in self.prev_share.items():
                if k in self.used:
                    self.used[k] += dm * f
        self.prev_air = air_kg
        for k, b in self.budget.items():
            if b is not None and self.used[k] >= b:
                self.budget[k] = None
                if k == "boost":
                    self.boost = None
                elif k == "roll":
                    self.roll_prof = None
                    self.roll_base = self.roll_acc - self.att[0]
                elif k == "land":
                    self.land_sink = None
                elif k == "line":
                    self.line_y = None
                elif k == "main":
                    self.main = None
                elif k == "attitude":
                    self.att_on = False


_ctl, _run = None, None


def _controller(state, spec):
    global _ctl, _run
    run = (state or {}).get("run")
    if _ctl is None or run != _run:
        _ctl, _run = Controller(spec), run
    return _ctl


def _thrust(state, spec):
    ins = state["ins"]
    u, w, st = _controller(state, spec).command(ins, ins["t"])
    return {"type": "thrust", "nozzles": [round(float(v), 4) for v in u], "wheels": [round(float(v), 2) for v in w],
            "duration": DURATION, "steer": round(float(st), 4)}


def _skill(k, a, state, spec):
    if not state or "ins" not in state:
        return {"type": "noop"}
    _controller(state, spec).request(k, a, state["ins"]["t"])
    return _thrust(state, spec)


def drive(speed, *, state=None, spec=None):
    return _skill("drive", {"speed": speed}, state, spec)


def boost(duration, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _skill("boost", {"duration": duration, "throttle": throttle, "air_kg": air_kg}, state, spec)


def attitude(roll_deg, pitch_deg, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _skill("attitude", {"roll_deg": roll_deg, "pitch_deg": pitch_deg, "throttle": throttle, "air_kg": air_kg}, state, spec)


def roll(turns, duration, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _skill("roll", {"turns": turns, "duration": duration, "throttle": throttle, "air_kg": air_kg}, state, spec)


def land(sink, decel=0.4, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _skill("land", {"sink": sink, "decel": decel, "throttle": throttle, "air_kg": air_kg}, state, spec)


def line(y, on=True, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _skill("line", {"y": y, "on": on, "throttle": throttle, "air_kg": air_kg}, state, spec)


def main(duration, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _skill("main", {"duration": duration, "throttle": throttle, "air_kg": air_kg}, state, spec)


def cut(*, state=None, spec=None):
    return _skill("cut", {}, state, spec)


def step(*, state=None, spec=None):
    if not state or "ins" not in state:
        return {"type": "noop"}
    return _thrust(state, spec)
