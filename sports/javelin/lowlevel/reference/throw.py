"""A throwing event's low-level reference skill (robot and mode rule 4: from the toolkit only; sport.toml [modes.low]
reference): standing throws from the robot's own repertoire. data.json beside this file holds the techniques (key poses
of the 29 joints at key times from the stand, the release time, the stance) found by our search in a model the toolkit
rebuilds (thrower.xml driven through the robot library's arbiter: the match's robot, bit for bit; the event's test
test_exploit_toolkit_rehearses_the_match_exactly), and each technique's release measured there in still air as its
release time shifts (speed, angle, heading against the facing). throw() picks the entry nearest the request and stands
the robot at its technique's stance turned for the heading (at most TURN_MAX); step() then sends the joint targets and
speeds in plans of PART rows (a request under 64 KiB), joined at their k0. numpy only.

  python3 sports/<event>/lowlevel/evaluator.py make-reference     rewrites data.json from the event's search results
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RATE, PART, LEAD = 100, 140, 1               # rows per second, rows per plan, steps from the call to the first row (the next step, as the platform)
SCALE = {"speed": 0.1, "angle": 5.0, "heading": 5.0}   # the nearest entry: 10 % of the speed, 5 deg, 5 deg
TURN_MAX = 20.0                              # deg: the stance turns at most this far for the heading
with open(os.path.join(HERE, "data.json")) as f:
    DATA = json.load(f)
_todo = {}


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def placed(e, t, heading):
    """The technique's stance turned for the heading (at most TURN_MAX: in a circle about its centre, on a runway in
    place) and the heading still missed (deg)."""
    turn = wrap(heading - t["facing"] - e["heading"])
    c = max(-TURN_MAX, min(TURN_MAX, turn))
    co, si = math.cos(math.radians(c)), math.sin(math.radians(c))
    x, y = (round(co * t["x"] - si * t["y"], 4), round(si * t["x"] + co * t["y"], 4)) if DATA["venue"] == "circle" \
        else (t["x"], t["y"])
    return {"x": x, "y": y, "facing": round(wrap(t["facing"] + c), 3)}, abs(turn - c)


def nearest(speed, angle, heading):
    best = None
    for e in DATA["entries"]:
        stance, miss = placed(e, DATA["techniques"][e["technique"]], heading)
        d = math.sqrt(((e["speed"] - speed) / (SCALE["speed"] * max(speed, 1.0))) ** 2
                      + ((e["angle"] - angle) / SCALE["angle"]) ** 2 + (miss / SCALE["heading"]) ** 2)
        if best is None or d < best[2]:
            best = (e, stance, d)
    return best


def curve(home, keys, times):
    """Rows every 1 / RATE s along the cubic Hermite curve through home (t = 0) and the keys (Catmull-Rom tangents,
    still at both ends), up to the last key."""
    p, t = np.vstack([home, keys]), np.concatenate([[0.0], times])
    v = np.zeros_like(p)
    v[1:-1] = (p[2:] - p[:-2]) / (t[2:] - t[:-2])[:, None]
    s = np.minimum(np.arange(1, int(math.ceil(t[-1] * RATE - 1e-9)) + 1) / RATE, t[-1])
    i = np.clip(np.searchsorted(t, s, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    u = (s - t[i])[:, None] / h
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * p[i] + (u ** 3 - 2 * u ** 2 + u) * h * v[i]
            + (-2 * u ** 3 + 3 * u ** 2) * p[i + 1] + (u ** 3 - u ** 2) * h * v[i + 1])


def motion(t, robot):
    """The technique's rows (each joint within its range and its speed limit, 4 decimals) and their speeds."""
    lo = np.ceil(np.array([j["range"][0] for j in robot["joints"]]) * 1e4) / 1e4
    hi = np.floor(np.array([j["range"][1] for j in robot["joints"]]) * 1e4) / 1e4
    stand = np.asarray(robot["stand"], float)
    q = np.clip(curve(stand, np.asarray(t["keys"], float), np.asarray(t["times"], float)), lo, hi)
    step, prev = np.array([j["max_speed"] for j in robot["joints"]]) / RATE - 2e-4, stand
    for i in range(len(q)):
        prev = q[i] = prev + np.clip(q[i] - prev, -step, step)
    q = np.clip(np.round(q, 4), lo, hi)
    return q.tolist(), np.round(np.diff(np.vstack([stand, q]), axis=0) * RATE, 3).tolist()


def throw(speed, angle, heading, *, state, spec):
    e, stance, _ = nearest(speed, angle, heading)
    t = DATA["techniques"][e["technique"]]
    rows, qd = motion(t, spec["robot"])
    _todo.clear()
    _todo.update(rows=rows, qd=qd, release=round(t["release_s"] + e["shift_ms"] / 1000, 4), i=0, k0=None)
    return {"type": "stance", **stance}


def step(*, state, spec):
    if not _todo or _todo["i"] >= len(_todo["rows"]):
        return None
    if _todo["k0"] is None:
        _todo["k0"] = state["step"] + LEAD
    i, rel = _todo["i"], _todo["release"]
    _todo["i"] = i + PART
    return {"type": "plan", "rows": _todo["rows"][i:i + PART], "qd": _todo["qd"][i:i + PART], "k0": _todo["k0"] + i,
            "release_s": round(rel - i / RATE, 4) if i <= rel * RATE < i + PART else -1.0}
