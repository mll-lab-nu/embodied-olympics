"""The core-skill boundary baseline of the low level (robot and mode rule 5): the toolkit used without developing a
throw. throw() turns the torso to the requested azimuth (a plan of the waist) and sends one plan that slews the
right arm, straight, at its joints' speed limits from the carry pose to point along the requested elevation, and
opens the hand when the arm gets there: what the joint interface gives without a swing (no wind-up, no release timing,
no speed control). Its API-test success rate must stay at or below the manifest's [boundary] threshold.
"""

from __future__ import annotations

import math

import numpy as np

_S = {}


def throw(speed, elevation_deg, azimuth_deg, release_point=None, *, state, spec):
    if not state.get("has_ball") or state.get("ball_hand") != "right":
        _S.clear()
        return None
    _S.update(
        az=max(-1.0, min(1.0, math.radians(float(azimuth_deg)))),
        el=float(elevation_deg),
        t0=float(state.get("t", 0.0)),
        sent=False,
    )
    S = spec["robot"]
    W = S["groups"]["waist"]
    step = min(2.0, min(np.array(S["speed_limit_rad_s"])[W])) * S["plan"]["row_dt_s"] * 0.999
    cur = np.array(state["joints"]["target"], float)[W]
    goal = np.array([_S["az"], 0.0, 0.0])
    rows = []
    while np.max(np.abs(cur - goal)) > 1e-12:
        cur = cur + np.clip(goal - cur, -step, step)
        rows.append(cur.copy())
    if not rows:
        return None
    return {"type": "plan", "groups": ["waist"], "q": np.round(np.array(rows), 6).tolist(), "kp": 300.0, "kd": 5.0}


def step(*, state, spec):
    if not _S or _S["sent"] or float(state.get("t", 0.0)) - _S["t0"] < 0.6:
        return None
    S = spec["robot"]
    G = S["groups"]["arms"]
    lim = np.array(S["speed_limit_rad_s"])[G] * S["plan"]["row_dt_s"] * 0.999
    lo, hi = np.array(S["range_rad"])[G].T
    q0 = np.array(state["joints"]["target"])[G]
    goal = q0.copy()
    goal[7:11] = (-(math.pi / 2 + math.radians(_S["el"])), -0.15, 0.0, 0.0)  # a straight arm along the elevation
    goal = np.clip(goal, lo, hi)
    rows, cur = [], q0.copy()
    while np.max(np.abs(cur - goal)) > 1e-12:
        cur = cur + np.clip(goal - cur, -lim, lim)
        rows.append(cur.copy())
    rows += [goal.copy()] * 20
    _S["sent"] = True
    t_open = round(len(rows[:-20]) * S["plan"]["row_dt_s"], 3)
    return {
        "type": "plan",
        "groups": ["arms"],
        "q": np.round(np.array(rows), 6).tolist(),
        "kp": 300.0,
        "kd": 6.0,
        "grip": [[t_open, "right", "open"]],
    }
