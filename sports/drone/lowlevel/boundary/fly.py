"""The drone's boundary baseline (robot and mode rule 5): the toolkit used without developing the skill. fly() and
step() send the hover throttle of the vehicle model at the measured battery voltage with the sticks centred (body
rates 0: the flight controller holds the attitude it has); the requested velocity and yaw rate are not flown. Its
API-test success rate must stay at or below the threshold (sport.toml [modes.low] thresholds boundary_max)."""

import sys

sys.path.insert(0, "/opt/drone/lib")
import quad_model as QM  # noqa: E402

_Q = {}


def _hover(state, spec):
    if "q" not in _Q:
        _Q["q"] = QM.Quad(spec)
    q = _Q["q"]
    th = q.throttle_for(q.m * QM.G, state["robot"]["battery_v"])
    return {"type": "acro", "throttle": round(th, 6), "rates": [0.0, 0.0, 0.0], "duration": 0.05}


def fly(vx, vy, vz, yaw_rate, duration, *, state, spec):
    return _hover(state, spec)


def step(*, state, spec):
    return _hover(state, spec)
