"""The drone's low-level reference skill (robot and mode rule 4): fly(vx, vy, vz, yaw_rate, duration) and step()
built from the toolkit only (the acro interface and /opt/drone/lib/quad_model.py), the way a low-level player would.

A velocity loop with an integral and the vehicle's own drag as feed-forward gives the acceleration; the thrust
vector m (a + g) gives the attitude the body rates turn to (geometric attitude error) and the throttle (thrust ~
duty^2 at the measured battery voltage, quad_model.Quad.throttle_for); after the duration the target is zero velocity
with the heading held. Module memory holds the target between calls of one run. Deterministic, numpy only."""

import math
import sys

import numpy as np

sys.path.insert(0, "/opt/drone/lib")
import quad_model as QM  # noqa: E402

KV, KI, I_MAX = np.array([4.0, 4.0, 4.0]), np.array([1.0, 1.0, 2.0]), np.array([3.0, 3.0, 4.0])
A_XY, A_UP, A_DOWN, K_ATT = 12.0, 12.0, 8.0, 12.0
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
    vb = R.T @ v                                  # the vehicle's own drag at its ground velocity (feed-forward)
    d = q.v["rotor_drag_per_kg_s"]
    drag = np.array([d[0] * vb[0], d[1] * vb[1], d[2] * vb[2]])
    drag += 0.5 * QM.RHO * np.array(q.v["body_drag_area_m2"]) * np.abs(vb) * vb / q.m
    a += R @ drag
    h = math.hypot(a[0], a[1])
    if h > A_XY:
        a[:2] *= A_XY / h
    a[2] = min(max(a[2], -A_DOWN), A_UP)
    f = q.m * (a + np.array([0.0, 0.0, QM.G]))
    f[2] = max(f[2], 0.25 * q.m * QM.G)
    fmax = 0.92 * q.full_thrust(r["battery_v"])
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
    throttle = q.throttle_for(float(f @ R[:, 2]), r["battery_v"])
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
