"""The platform's `fly` skill (the high level's implementation, sport.toml [modes.high] implementation): a world-frame
velocity + yaw-rate command flown through the acro flight controller, as a DJI-style velocity mode would.

    fly(vx, vy, vz, yaw_rate, duration, *, state, spec) -> acro command    the new target, for `duration` seconds;
                                                                           then zero velocity, heading held (brake)
    step(*, state, spec) -> acro command                                   every 2 control steps (20 ms)

state = the seat's observation without images (state["robot"]: position, quaternion_wxyz, velocity,
angular_velocity_body, battery_v, ...; state["step"] or state["tick"]: the control step); spec = the seat's game spec
(spec["vehicle"], spec["race_timing"] or spec["timing"]). The controller (FlyController):
  velocity loop   a = Kv (v_target - v) + an integral (wind, model error) + the vehicle's own drag at its ground
                  velocity, clipped to the acceleration limits; thrust vector f = m (a + g z)
  attitude        the body rates that turn the thrust axis onto f with the heading held at the yaw target (geometric
                  attitude error, gain K_ATT), clipped to the flight controller's max rates
  throttle        sqrt(f . z_body / (4 * full-duty thrust at the measured battery voltage)): thrust ~ duty^2
Only numpy and the standard library; no simulator import (the same file runs as our implementation in the API test).
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81
RHO = 1.225
KV = (4.0, 4.0, 4.0)               # 1/s, velocity loop
KI = (1.0, 1.0, 2.0)               # 1/s^2, integral
I_MAX = (3.0, 3.0, 4.0)            # m/s^2, integral clamp
A_MAX_XY = 30.0                    # m/s^2, horizontal acceleration: about 3 g, a racing quad's hard turn (tracked with
                                   # < 0.3 m altitude loss up to 20 m/s; the internal screening notes)
A_MAX_UP, A_MAX_DOWN = 12.0, 8.0   # m/s^2
K_ATT = 12.0                       # 1/s, attitude error -> body rate
THRUST_USE = 0.92                  # at most this share of the present full-duty thrust
CMD_DURATION = 0.05                # s, each acro command (the next one comes 20 ms later)


def quat_matrix(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class FlyController:
    def __init__(self, spec):
        v = spec["vehicle"]
        timing = spec.get("race_timing") or spec.get("timing") or {}
        self.dt = float(timing.get("control_dt_s", 0.01))
        self.m = float(v["mass_kg"])
        self.k_f = float(v["thrust_max_N"]) / float(v["rotor_speed_max_rad_s"]) ** 2
        self.pitch = float(v.get("prop_pitch_m", 1e9))
        self.w_max, self.v_ref = float(v["rotor_speed_max_rad_s"]), float(v["v_ref_V"])
        self.drag = [float(x) for x in v["rotor_drag_per_kg_s"]]
        self.cda = [float(x) for x in v["body_drag_area_m2"]]
        self.rate_max = np.array(v["flight_controller"]["rate_max_rad_s"], float)
        self.w_hover = math.sqrt(self.m * G / 4 / self.k_f)
        self.target = np.zeros(3)
        self.yaw_rate = 0.0
        self.until = -1
        self.yaw_target = None
        self.last_step = None
        self.integral = np.zeros(3)

    def full_thrust(self, battery_v, v_in=0.0):
        """Full-duty thrust of the four motors at this battery voltage and axial inflow v_in (m/s through the discs,
        + = from above: the prop's thrust falls as 1 - v_in / (pitch * w / 2 pi))."""
        w = self.w_max * float(battery_v) / self.v_ref
        return 4 * self.k_f * w * w * min(max(1.0 - 2 * math.pi * v_in / self.pitch / w, 0.0), 1.25)

    def duty_for(self, collective, battery_v, v_in=0.0):
        """The duty whose steady thrust is `collective` N at this voltage and inflow: per motor T = k_f w (w - c),
        c = 2 pi v_in / pitch, so w = (c + sqrt(c^2 + 4 T / k_f)) / 2 and duty = w / (w_max V / V_ref)."""
        c = 2 * math.pi * v_in / self.pitch
        w = 0.5 * (c + math.sqrt(c * c + 4 * max(collective, 0.0) / 4 / self.k_f))
        if w > 0 and 1.0 - c / w > 1.25:                  # fast descent: the inflow gain is capped at 1.25
            w = math.sqrt(max(collective, 0.0) / self.k_f / 4 / 1.25)
        return w / (self.w_max * float(battery_v) / self.v_ref)

    @staticmethod
    def step_of(state):
        return int(state.get("step", state.get("tick", 0)))

    def fly(self, vx, vy, vz, yaw_rate, duration, state):
        k = self.step_of(state)
        self._advance(state)
        self.target = np.array([vx, vy, vz], float)
        self.yaw_rate = float(yaw_rate)
        self.until = k + max(1, int(math.ceil(float(duration) / self.dt - 1e-9)))
        return self.command(state)

    def _advance(self, state):
        """Integrate the yaw target from the last call to this step."""
        k = self.step_of(state)
        r = state["robot"]
        if self.yaw_target is None:
            R = quat_matrix(r["quaternion_wxyz"])
            self.yaw_target = math.atan2(R[1, 0], R[0, 0])
        if self.last_step is not None and k > self.last_step:
            for j in range(self.last_step, k):
                if j < self.until:
                    self.yaw_target = wrap(self.yaw_target + self.yaw_rate * self.dt)
        self.last_step = k

    def step(self, state):
        self._advance(state)
        return self.command(state)

    def command(self, state):
        k = self.step_of(state)
        r = state["robot"]
        active = k < self.until
        v_des = self.target if active else np.zeros(3)
        yaw_rate = self.yaw_rate if active else 0.0
        v = np.asarray(r["velocity"], float)
        R = quat_matrix(r["quaternion_wxyz"])
        err = v_des - v
        self.integral = np.clip(self.integral + np.array(KI) * err * 2 * self.dt, -np.array(I_MAX), I_MAX)
        a = np.array(KV) * err + self.integral
        h = math.hypot(a[0], a[1])                        # the acceleration asked for, within its limits ...
        if h > A_MAX_XY:
            a[:2] *= A_MAX_XY / h
        a[2] = min(max(a[2], -A_MAX_DOWN), A_MAX_UP)
        # ... plus the vehicle's own drag at its ground velocity (rotor drag in the body xy plane, body drag): only
        # the motors' thrust limits the sum (so the controller reaches the vehicle's own top speed)
        vb = R.T @ v
        spin = sum(r.get("rotor_speed_rad_s", [])) / (4 * self.w_hover) if r.get("rotor_speed_rad_s") else 1.0
        drag_b = np.array([self.drag[0] * spin * vb[0], self.drag[1] * spin * vb[1], self.drag[2] * vb[2]])
        drag_b += 0.5 * RHO * np.array(self.cda) * np.abs(vb) * vb / self.m
        a += R @ drag_b
        f = self.m * (a + np.array([0.0, 0.0, G]))
        f[2] = max(f[2], 0.25 * self.m * G)
        v_in = float((R.T @ v)[2])                        # the axial inflow at the ground velocity (no wind known)
        fmax = THRUST_USE * self.full_thrust(r["battery_v"], v_in)
        if np.linalg.norm(f) > fmax:                      # keep the vertical part, shorten the horizontal part
            fz = min(f[2], fmax)
            hz = math.sqrt(max(fmax * fmax - fz * fz, 0.0))
            hn = math.hypot(f[0], f[1])
            if hn > hz:
                f[:2] *= hz / hn
            f[2] = fz
        rates = self.attitude_rates(f, R, yaw_rate)
        collective = float(f @ R[:, 2])
        throttle = self.duty_for(collective, r["battery_v"], v_in)
        return {"type": "acro", "throttle": round(min(max(throttle, 0.0), 1.0), 6),
                "rates": [round(float(x), 6) for x in rates], "duration": CMD_DURATION}

    def attitude_rates(self, f, R, yaw_rate_ff):
        z = f / np.linalg.norm(f)
        heading = np.array([math.cos(self.yaw_target), math.sin(self.yaw_target), 0.0])
        y = np.cross(z, heading)
        y /= np.linalg.norm(y)
        D = np.column_stack([np.cross(y, z), y, z])
        E = 0.5 * (D.T @ R - R.T @ D)
        rates = -K_ATT * np.array([E[2, 1], E[0, 2], E[1, 0]])
        rates[2] += yaw_rate_ff * R[2, 2]
        return np.clip(rates, -self.rate_max * 0.999, self.rate_max * 0.999)


# ------------------------------------------------------------------ the skill API form (module memory per run)
_C = None


def _ctl(spec):
    global _C
    if _C is None:
        _C = FlyController(spec)
    return _C


def reset():
    global _C
    _C = None


def fly(vx, vy, vz, yaw_rate, duration, *, state, spec):
    return _ctl(spec).fly(vx, vy, vz, yaw_rate, duration, state)


def step(*, state, spec):
    return _ctl(spec).step(state)
