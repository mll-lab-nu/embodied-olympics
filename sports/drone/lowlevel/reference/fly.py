"""The drone's low-level reference skill (robot and mode rule 4): fly(vx, vy, vz, yaw_rate, duration) and step()
built from the toolkit only (the acro interface and /opt/drone/lib/quad_model.py), the way a low-level player would.

A velocity loop with an integral and the vehicle's own drag as feed-forward gives the acceleration; the thrust
vector m (a + g) gives the attitude the body rates turn to (geometric attitude error) and the throttle (thrust ~
duty^2 at the measured battery voltage, less the prop's loss to axial inflow); after the duration the target is zero velocity
with the heading held. Module memory holds the target between calls of one run. Deterministic, numpy only."""

import math
import sys

import numpy as np

sys.path.insert(0, "/opt/drone/lib")
import quad_model as QM  # noqa: E402

KV, KI, I_MAX = np.array([4.0, 4.0, 4.0]), np.array([1.0, 1.0, 2.0]), np.array([3.0, 3.0, 4.0])
A_XY, A_UP, A_DOWN, K_ATT = 30.0, 12.0, 8.0, 12.0
_S = {}


def _model(spec):
    if "q" not in _S:
        _S["q"] = QM.Quad(spec)
        _S["dt"] = float((spec.get("race_timing") or {}).get("control_dt_s", 0.01))
    return _S["q"]


def _step_of(state):
    return int(state.get("step", state.get("tick", 0)))


def _yaw(R):
    return math.atan2(R[1, 0], R[0, 0])


def _advance(state):
    k = _step_of(state)
    R = QM.quat_matrix(state["robot"]["quaternion_wxyz"])
    if _S.get("yaw") is None:
        _S["yaw"] = _yaw(R)
    last = _S.get("last")
    if last is not None and k > last:
        until, rate = _S.get("until", -1), _S.get("rate", 0.0)
        n = max(0, min(k, until) - last)
        _S["yaw"] = (_S["yaw"] + rate * _S["dt"] * n + math.pi) % (2 * math.pi) - math.pi
    _S["last"] = k


def _full(q, battery_v, v_in):
    """Full-duty thrust at this voltage and axial inflow (quad_model's thrust law: k_f w (w - 2 pi v_in / pitch))."""
    w = q.v["rotor_speed_max_rad_s"] * float(battery_v) / q.v["v_ref_V"]
    return 4 * q.k_f * w * w * min(max(1.0 - 2 * math.pi * v_in / q.v["prop_pitch_m"] / w, 0.0), 1.25)


def _duty(q, collective, battery_v, v_in):
    """The duty whose steady thrust is `collective` N at this voltage and inflow (solve k_f w (w - c) = T / 4)."""
    c = 2 * math.pi * v_in / q.v["prop_pitch_m"]
    w = 0.5 * (c + math.sqrt(c * c + max(collective, 0.0) / q.k_f))
    if w > 0 and 1.0 - c / w > 1.25:                # fast descent: the inflow gain is capped at 1.25
        w = math.sqrt(max(collective, 0.0) / q.k_f / 4 / 1.25)
    return float(np.clip(w / (q.v["rotor_speed_max_rad_s"] * float(battery_v) / q.v["v_ref_V"]), 0.0, 1.0))


def _command(state, spec):
    q = _model(spec)
    k = _step_of(state)
    r = state["robot"]
    active = k < _S.get("until", -1)
    v_des = np.array(_S.get("target", [0.0, 0.0, 0.0])) if active else np.zeros(3)
    rate = _S.get("rate", 0.0) if active else 0.0
    v = np.array(r["velocity"], float)
    R = QM.quat_matrix(r["quaternion_wxyz"])
    err = v_des - v
    _S["i"] = np.clip(_S.get("i", np.zeros(3)) + KI * err * 2 * _S["dt"], -I_MAX, I_MAX)
    a = KV * err + _S["i"]
    h = math.hypot(a[0], a[1])                    # the acceleration asked for, within its limits ...
    if h > A_XY:
        a[:2] *= A_XY / h
    a[2] = min(max(a[2], -A_DOWN), A_UP)
    vb = R.T @ v                                  # ... plus the vehicle's own drag at its ground velocity
    d = q.v["rotor_drag_per_kg_s"]
    spin = sum(r["rotor_speed_rad_s"]) / (4 * q.w_hover) if r.get("rotor_speed_rad_s") else 1.0   # drag ~ rotor speed
    drag = np.array([d[0] * spin * vb[0], d[1] * spin * vb[1], d[2] * vb[2]])
    drag += 0.5 * QM.RHO * np.array(q.v["body_drag_area_m2"]) * np.abs(vb) * vb / q.m
    a += R @ drag
    f = q.m * (a + np.array([0.0, 0.0, QM.G]))
    f[2] = max(f[2], 0.25 * q.m * QM.G)
    v_in = float((R.T @ v)[2])                    # axial inflow through the discs at the ground velocity
    fmax = 0.92 * _full(q, r["battery_v"], v_in)
    if np.linalg.norm(f) > fmax:
        fz = min(f[2], fmax)
        hz = math.sqrt(max(fmax * fmax - fz * fz, 0.0))
        hn = math.hypot(f[0], f[1])
        if hn > hz:
            f[:2] *= hz / hn
        f[2] = fz
    z = f / np.linalg.norm(f)
    head = np.array([math.cos(_S["yaw"]), math.sin(_S["yaw"]), 0.0])
    y = np.cross(z, head)
    y /= np.linalg.norm(y)
    D = np.column_stack([np.cross(y, z), y, z])
    E = 0.5 * (D.T @ R - R.T @ D)
    rates = -K_ATT * np.array([E[2, 1], E[0, 2], E[1, 0]])
    rates[2] += rate * R[2, 2]
    rmax = 0.999 * np.array(q.fc["rate_max_rad_s"])
    rates = np.clip(rates, -rmax, rmax)
    throttle = _duty(q, float(f @ R[:, 2]), r["battery_v"], v_in)
    return {"type": "acro", "throttle": round(throttle, 6), "rates": [round(float(x), 6) for x in rates],
            "duration": 0.05}


def fly(vx, vy, vz, yaw_rate, duration, *, state, spec):
    _model(spec)
    _advance(state)
    k = _step_of(state)
    _S["target"] = [float(vx), float(vy), float(vz)]
    _S["rate"] = float(yaw_rate)
    _S["until"] = k + max(1, int(math.ceil(float(duration) / _S["dt"] - 1e-9)))
    return _command(state, spec)


def step(*, state, spec):
    _model(spec)
    _advance(state)
    return _command(state, spec)
