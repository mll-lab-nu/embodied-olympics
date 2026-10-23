"""A throwing technique as data: key poses of the robot's joints at key times, the release time and where the robot
stands; expanded into the low-level commands of a trial (the stance, then one plan: a 100 Hz target sequence along a
smooth curve through home and the key poses). The scripted athletes throw techniques (sports/<event>/techniques.json); a slower tempo makes the
same technique gentler (slower release, easier balance).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np

from kit import bodies



@dataclass(frozen=True)
class Technique:
    keys: tuple                   # K rows of joint positions (the robot's joint order)
    times: tuple                  # K increasing times (s) from the start, home at 0
    release_s: float
    x: float                      # where the robot stands ready (m) and faces (deg, + = left of +x)
    y: float
    facing: float

    def at_tempo(self, tempo: float) -> Technique:
        """The same technique `tempo` times as slow."""
        return Technique(self.keys, tuple(t * tempo for t in self.times), self.release_s * tempo, self.x, self.y,
                         self.facing)

    def commands(self, robot) -> tuple[dict, dict]:
        """The low-level commands (kit.throwing.sport PlanLayer) of this technique on `robot`: the stance, then one
        plan from the trial's first control step."""
        home = np.asarray(robot.home, float)
        q = curve(home, np.asarray(self.keys, float), np.asarray(self.times, float))
        lo = np.ceil(np.array([j.lo for j in robot.joints]) * 1e4) / 1e4         # the range on the 4-digit grid of a
        hi = np.floor(np.array([j.hi for j in robot.joints]) * 1e4) / 1e4        # command (rounding stays inside it)
        q = within_speed(np.clip(q, lo, hi), home, np.array([j.speed for j in robot.joints]))
        return ({"type": "stance", "x": self.x, "y": self.y, "facing": self.facing},
                {"type": "plan", "rows": (rows := np.clip(np.round(q, 4), lo, hi)).tolist(),
                 "qd": np.round(np.diff(np.vstack([home, rows]), axis=0) * bodies.RATE_HZ, 3).tolist(),
                 "release_s": round(self.release_s, 4)})


def curve(home: np.ndarray, keys: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Rows at 1 / RATE_HZ s steps along the cubic Hermite curve through home (t = 0) and the keys, with Catmull-Rom
    tangents and zero speed at both ends, up to the last key (the robot then holds it: the arbiter holds a plan's last
    row)."""
    p = np.vstack([home, keys])
    t = np.concatenate([[0.0], times])
    v = np.zeros_like(p)
    v[1:-1] = (p[2:] - p[:-2]) / (t[2:] - t[:-2])[:, None]
    n = int(math.ceil(t[-1] * bodies.RATE_HZ - 1e-9))
    s = np.minimum(np.arange(1, n + 1) / bodies.RATE_HZ, t[-1])
    i = np.clip(np.searchsorted(t, s, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    u = (s - t[i])[:, None] / h
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * p[i] + (u ** 3 - 2 * u ** 2 + u) * h * v[i]
            + (-2 * u ** 3 + 3 * u ** 2) * p[i + 1] + (u ** 3 - u ** 2) * h * v[i + 1])


def within_speed(q: np.ndarray, start: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """The rows, each moving at most a joint's speed limit from the one before (from `start`), less the 4-digit
    rounding of a command: a row ahead of what the joint may do waits for it."""
    step = speed / bodies.RATE_HZ - 2e-4
    out, prev = np.empty_like(q), np.asarray(start, float)
    for i, row in enumerate(q):
        prev = out[i] = prev + np.clip(row - prev, -step, step)
    return out


def load(path: str) -> dict[str, Technique]:
    """The techniques of an event, by name, from its JSON file ({} without it: a tree without the sport's private files,
    e.g. a practice tree; field.Field then refuses its levels)."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {name: Technique(tuple(map(tuple, t["keys"])), tuple(t["times"]), t["release_s"], t["x"], t["y"],
                                t["facing"]) for name, t in json.load(f).items()}


def dump(path: str, techniques: dict[str, Technique]) -> None:
    """Write techniques as JSON, one key pose per line."""
    def one(t):
        head = json.dumps({"times": [round(x, 4) for x in t.times], "release_s": round(t.release_s, 4), "x": t.x,
                           "y": t.y, "facing": round(t.facing, 3)})[1:-1]
        rows = ",\n".join("   " + json.dumps([round(x, 4) for x in row]) for row in t.keys)
        return f"{{{head},\n  \"keys\": [\n{rows}]}}"
    with open(path, "w") as f:
        f.write("{\n" + ",\n".join(f" {json.dumps(n)}: {one(t)}" for n, t in techniques.items()) + "\n}\n")
