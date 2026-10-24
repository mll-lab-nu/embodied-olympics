"""stuntcar's boundary baseline (robot and mode rule 5): the toolkit used without developing the skill. The thrust
command is used open loop: drive = the wheels' full torque below the requested speed (brake at 0), boost = the lift
nozzles at the requested throttle for the duration, main = the rear nozzle; attitude, roll, land and line set nothing
(no attitude hold, no roll tracking, no landing law, no lateral loop). Its API-test success must stay near 0."""

from __future__ import annotations

import sys

sys.path.insert(0, "/opt/ro/lib")
import stunt_lib as L  # noqa: E402

_s = {"run": None}


def _reset(state, spec):
    if _s["run"] != (state or {}).get("run"):
        _s.update(run=(state or {}).get("run"), car=L.Car(spec), speed=None, boost=None, thr=1.0, main=None)


def _cmd(state, spec):
    if not state or "ins" not in state:
        return {"type": "noop"}
    _reset(state, spec)
    c, ins = _s["car"], state["ins"]
    t, vx = ins["t"], ins["vel"][0]
    u = [0.0] * c.n
    if _s["boost"] is not None and t < _s["boost"]:
        for k in c.LIFT:
            u[k] = _s["thr"]
    if _s["main"] is not None and t < _s["main"]:
        for k in c.MAIN:
            u[k] = 1.0
    sp = _s["speed"]
    tq = 0.0 if sp is None else (-0.5 * c.Tw if sp <= 0.05 and vx > 0.5 else c.Tw if vx < sp else 0.0)
    return {"type": "thrust", "nozzles": u, "wheels": [tq] * 4, "duration": 0.06, "steer": 0.0}


def _set(state, spec, **kv):
    if state and "ins" in state:
        _reset(state, spec)
        _s.update(kv)
    return _cmd(state, spec)


def drive(speed, *, state=None, spec=None):
    return _set(state, spec, speed=float(speed))


def boost(duration, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    t = (state or {}).get("ins", {}).get("t", 0.0)
    return _set(state, spec, boost=t + float(duration), thr=float(throttle))


def main(duration, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    t = (state or {}).get("ins", {}).get("t", 0.0)
    return _set(state, spec, main=t + float(duration))


def attitude(roll_deg, pitch_deg, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _cmd(state, spec)


def roll(turns, duration, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _cmd(state, spec)


def land(sink, decel=0.4, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _cmd(state, spec)


def line(y, on=True, throttle=1.0, air_kg=0.0, *, state=None, spec=None):
    return _cmd(state, spec)


def cut(*, state=None, spec=None):
    return _set(state, spec, boost=None, main=None)


def step(*, state=None, spec=None):
    return _cmd(state, spec)
