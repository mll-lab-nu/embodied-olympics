"""The platform's throws (the high level's `pitch` and `throw(speed, elevation, azimuth)`): the ball's velocity at the
release, from where the robot holds it. Two motions from a fielder's ready pose, each optimised under the real limits
(calibrate.py throw-base): the throwing hand's side-arm throw (throws.json: the pitch, the fastest release that does
not slip) and the stick's sling (slings.json: a fielder's throw from the stick's head, no transfer; the soonest
release at a fielder's throwing speed the pocket holds). Each made slower (its swing stretched in time: `scale` < 1),
its plane tilted (the waist pitched: `tilt`) and turned (the waist's yaw: `yaw`, the aim), calibrated in the world on
a grid: for each cell the ball's velocity every other physics step of the swing (counted from the motion's first row;
speed, elevation, azimuth from the robot's facing), its place and the hold's load (the fingers' or the pocket's:
hands.py). A request takes the safe release nearest in speed, elevation and azimuth (the robot does not turn: a target
outside the waist's reach needs a turn first); the robot stands still, then throws, letting go at that step (1 ms
resolution; the release's scatter, D9: hands.py).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import ball as BL
import field as F
from g1team import lead_in
from hands import POCKET_N, SLIP_N

HERE = os.path.dirname(os.path.abspath(__file__))
PATHS = {"hand": os.path.join(HERE, "throws.json"), "glove": os.path.join(HERE, "slings.json")}
SPEED_W, ELEV_W, AZ_W = 0.1, 1.0, 1.0            # m/s, deg, deg: the matching's units
TOLERANCE = (0.3, 3.0, 3.0)                      # m/s, deg, deg: the nearest calibrated release at most this far
SAFE_LOAD = {"hand": 0.8 * SLIP_N, "glove": 0.8 * POCKET_N}   # N: releases whose hold's load leaves a margin to the
                                                 # slip or the spill (hands.py): a match's throw differs a little
HOLD_MARGIN = 10                                 # physics steps: and at least this long before the calibration's
                                                 # hold ended (the ball slipped or spilled)
COLUMNS = {"hand": 11, "glove": 8}               # a sample's: n, speed, elevation, azimuth, x, y, z, load (the
                                                 # hand's also its spin in the robot's frame)
SUB = 10                                         # physics steps per row
STILL = 30                                       # control steps the thrower stands still before (its legs settle)


def load(side: str) -> dict | None:
    if not os.path.exists(PATHS[side]):
        return None
    with open(PATHS[side]) as f:
        return json.load(f)


TABLES = {side: load(side) for side in PATHS}    # "hand": the pitch's, "glove": the sling's


def safe(c: dict, side: str) -> np.ndarray:
    """Which of cell c's releases a match's throw makes safely (its rows: COLUMNS): the hold's load within
    SAFE_LOAD, HOLD_MARGIN before the hold ended."""
    S = np.asarray(c["samples"], float).reshape(-1, COLUMNS[side])
    return (S[:, 7] <= SAFE_LOAD[side]) & (S[:, 0] <= (c.get("lost") or 10 ** 9) - HOLD_MARGIN)


def motion(base: list, swing_row: int, scale: float, tilt: float, yaw: float) -> np.ndarray:
    """The base motion's rows (17 waist and arm targets per 10 ms) with its swing (from swing_row on) stretched by
    1 / scale, the waist pitched by `tilt` and turned by `yaw` (rad) from the wind-up on (ramped over the rows before
    the swing)."""
    B = np.asarray(base, float)
    wind, sw = B[:swing_row], B[swing_row:]
    n = int(round(len(sw) / scale))
    t = np.linspace(0.0, len(sw) - 1, n)
    sw = np.array([np.interp(t, np.arange(len(sw)), sw[:, j]) for j in range(B.shape[1])]).T
    Q = np.vstack([wind, sw])
    ramp = np.r_[np.linspace(0.0, 1.0, len(wind)), np.ones(len(sw))]
    Q[:, 2] += tilt * ramp
    Q[:, 0] += yaw * ramp
    return Q


def choose(speed: float, elevation: float, azimuth: float, T: dict) -> dict:
    """Table T's cell and physics step whose release is nearest to (speed, elevation, azimuth: deg from the robot's
    facing), of the safe ones (safe): {scale, tilt, yaw, n (physics steps from the motion's first row), speed,
    elevation, azimuth, at (the release point: forward, left of the pelvis, height)}."""
    best = None
    for c in T["cells"]:
        S = np.asarray(c["samples"], float).reshape(-1, COLUMNS[T["side"]])[safe(c, T["side"])]
        if not len(S):
            continue
        err = ((S[:, 1] - speed) / SPEED_W) ** 2 + ((S[:, 2] - elevation) / ELEV_W) ** 2 + \
            ((S[:, 3] - azimuth) / AZ_W) ** 2
        j = int(np.argmin(err))
        if best is None or err[j] < best[0]:
            best = (float(err[j]), c, S[j])
    _, c, s = best
    return {"scale": c["scale"], "tilt": c["tilt"], "yaw": c["yaw"], "n": int(s[0]), "speed": float(s[1]),
            "elevation": float(s[2]), "azimuth": float(s[3]), "at": [float(x) for x in s[4:7]]}


def plan(speed: float, elevation: float, azimuth: float, facing: float, k: int, arb, now, T: dict):
    """Table T's throw by a robot facing `facing` (rad) with its targets `now`, asked at control step k: (a plan for
    Players.lower: standing (no walking command) STILL steps, then the rows led in from `now` over the table's
    lead_s, as calibrated; the release in physics steps after the rows' start; the chosen cell), or (None, why) if no
    calibrated release is near enough (TOLERANCE: turn first, or another speed)."""
    rel = (azimuth - math.degrees(facing) + 180.0) % 360.0 - 180.0
    c = choose(speed, elevation, rel, T)
    miss = (abs(c["speed"] - speed), abs(c["elevation"] - elevation), abs(c["azimuth"] - rel))
    if any(m > tol for m, tol in zip(miss, TOLERANCE)):
        return None, (f"no calibrated release within {TOLERANCE}: the nearest is {c['speed']:.2f} m/s, "
                      f"{c['elevation']:.1f} deg, {c['azimuth']:.1f} deg from the facing ({rel:.1f} asked): "
                      "turn towards the target first, or ask another speed")
    Q, lead = lead_in(arb, now, motion(T["base"], T["swing_row"], c["scale"], c["tilt"], c["yaw"]), T["lead_s"])
    out = {"goal": None, "face": None, "wait": False, "rows": Q, "k0": k + STILL, "legs": T.get("legs")}
    return (out, lead * SUB + c["n"], c), None


def commands(team, i, plan: dict) -> list[dict]:
    """A throw's plan (plan) as robot i's low-level commands: its walk_plan; or (its table's legs "hold": the sling)
    a plan of every group, the legs held where they stand, and their release after."""
    low = team.lower(i, plan)
    return [low] if low["type"] == "walk_plan" else [low, team.release_legs(low)]


def release_point(c: dict, xy, facing: float) -> tuple[float, float, float]:
    """The world release point of cell c's release for a robot at xy facing `facing`."""
    fx, fy, fz = c["at"]
    return (xy[0] + fx * math.cos(facing) - fy * math.sin(facing), xy[1] + fx * math.sin(facing) + fy *
            math.cos(facing), fz)


def _crossings(xy, facing: float, table: dict) -> dict:
    """Every safe calibrated release of the table thrown by a robot at xy facing `facing`: its crossing of the
    zone's plane (y, z; a ball landing first: z -1), with drag and the release's spin's lift (ball.aero, vectorised
    steps of 2 ms)."""
    rows, ref = [], []
    for ci, c in enumerate(table["cells"]):
        S = np.asarray(c["samples"], float)
        for si in np.flatnonzero(safe(c, table["side"])):
            rows.append(S[si])
            ref.append((ci, int(si)))
    S = np.asarray(rows)
    cf, sf = math.cos(facing), math.sin(facing)
    p = np.c_[xy[0] + S[:, 4] * cf - S[:, 5] * sf, xy[1] + S[:, 4] * sf + S[:, 5] * cf, S[:, 6]]
    e, a = np.radians(S[:, 2]), np.radians(S[:, 3]) + facing
    v = S[:, 1:2] * np.c_[np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]
    w = np.c_[S[:, 8] * cf - S[:, 9] * sf, S[:, 8] * sf + S[:, 9] * cf, S[:, 10]]
    out = np.full((len(S), 2), np.nan)
    live = np.ones(len(S), bool)
    h, k = 0.002, BL.K_DRAG / BL.MASS
    for _ in range(1500):
        sp = np.linalg.norm(v, axis=1, keepdims=True)
        wm = np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
        s = BL.RADIUS * wm / np.maximum(sp, 1e-9)
        lift = BL.K_LIFT / BL.MASS * BL.c_lift(s) * sp / wm * np.cross(w, v)
        p1 = p + h * v
        cross = live & (p1[:, 0] <= F.ZONE_X) & (p[:, 0] > F.ZONE_X)
        f = ((p[:, 0] - F.ZONE_X) / np.maximum(p[:, 0] - p1[:, 0], 1e-12))[:, None]
        out[cross] = (p + f * (p1 - p))[cross][:, 1:3]
        landed = live & ~cross & (p1[:, 2] < BL.RADIUS)
        out[landed] = [0.0, -1.0]
        live &= ~(cross | landed)
        if not live.any():
            break
        p, v, w = p1, v + h * (np.array([0.0, 0.0, -9.81]) - k * sp * v + lift), w * (1.0 - h / BL.SPIN_TAU)
    return {"ref": ref, "speed": S[:, 1], "cross": out}


_CROSS: dict = {}


def aim_pitch(speed: float, target, pitcher_xy, facing: float, band: float = 0.5):
    """The calibrated hand throw nearest `target` (y, z at the zone's plane) among those within `band` of `speed`,
    thrown by a pitcher at pitcher_xy facing `facing` (each release's flight: _crossings, cached by pose): (elevation,
    azimuth (rad), cell, miss (m)): a request plan() makes exactly."""
    T = TABLES["hand"]
    key = (round(pitcher_xy[0], 2), round(pitcher_xy[1], 2), round(facing, 3), id(T))
    if key not in _CROSS:
        _CROSS[key] = _crossings(pitcher_xy, facing, T)
    X = _CROSS[key]
    d = np.hypot(X["cross"][:, 0] - target[0], X["cross"][:, 1] - target[1])
    d[np.abs(X["speed"] - speed) > band] = np.inf
    j = int(np.argmin(d))
    ci, si = X["ref"][j]
    c, s = T["cells"][ci], T["cells"][ci]["samples"][si]
    cell = {"scale": c["scale"], "tilt": c["tilt"], "yaw": c["yaw"], "n": int(s[0]), "speed": float(s[1]),
            "elevation": float(s[2]), "azimuth": float(s[3]), "at": [float(x) for x in s[4:7]]}
    return cell["elevation"], math.radians(cell["azimuth"]) + facing, cell, float(d[j])


def _flight(speed, el, az, p):
    """The flight to the zone's plane from p: (t, position, velocity); a ball that lands first: its landing."""
    e = math.radians(el)
    v = speed * np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
    hit = BL.fly_to_x(p, v, x_stop=F.ZONE_X)
    return hit if hit is not None else (0.0, np.array([F.ZONE_X, 0.0, -1.0]), v)
