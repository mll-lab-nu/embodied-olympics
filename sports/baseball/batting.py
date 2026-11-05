"""The platform's swing (the high level's `swing(t, height, y)`): calibrated swings (swings.json, calibrate.py) from
the batter's load (robots.READY) through the hitting zone, on a grid of contacts (heights x places across the plate:
inside, middle, outside), each with its contact: the instant its sweet spot is fastest while a ball met there goes fair
(the bat square within calibrate.SQUARE), its time from the swing's start, its place (x, y, z) and speed.

swing(t, height, y): the four stored swings around the contact (height, y) blended row by row (their joints' targets),
weighted so that their contacts blend to it (bilinear, inverted on the contacts as calibrated), started so that the
contact is at match time t; lowered to one walk_plan whose arm part starts at that step (k0). The swings were
optimised in the world through this very lowering (Players.lower): the fastest contact there within the limits (every
self-collision pair under 20 N, 10 ms mean; standing; the joints within their speed limits; at most 0.45 s from the
start to the contact). A swing may also move the legs (its "legs": per row the 12 leg angles' offsets from the stance
as held when the swing starts: the hips' turn, a shift and drop of the pelvis, a stride of the front foot, from the
feet's places; calibrate.Swing), blended as its rows are; one without them holds the legs.

A blend of safe swings need not be safe (their joints' rows mixed: a fall, the body spun past calibrate.SWING_TURN,
the power over the cap), so blends are checked offline (calibrate.py swings-valid: swings.json's "valid", a map over
the strike zone of whether the blend at each node keeps every limit); where the map's cell around the contact has a
node that does not, the stored swing nearest to the contact is used instead (its own contact and time: the swing
started so that its contact is at t).

bail(): the batter out of a pitch's way (D18: a pitch touching a batter that tried to avoid it is a hit by pitch): the
pelvis back from the plate and down with the feet where they stand, the waist leaning forward for the balance, the
arms where they are; its legs' offsets from the stance calibrated by leg IK (calibrate.py bail: bail.json), held,
then the legs to the walker.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from g1team import lead_in
import simplify

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = simplify.table(os.path.join(HERE, "swings.json"))   # RCB_BB_PHYS_MS: simplify.py


def _data() -> dict:
    if not os.path.exists(PATH):
        return {}
    with open(PATH) as f:
        return json.load(f)


def load() -> list[list[dict]]:
    """The calibrated swings as a grid: rows by the calibration's target height, each by its target y; a swing is
    {height, y (the targets), contact: {t, x, y, z, speed, ...}, limits, u, rows}. A target with no swing that keeps
    every limit leaves a hole: the grid is the larger of every height by the complete columns and the complete rows
    by every y."""
    at = {(s["height"], s["y"]): s for s in _data().get("swings", [])}
    heights, ys = sorted({h for h, _ in at}), sorted({y for _, y in at})
    cols = [y for y in ys if all((h, y) in at for h in heights)]
    rows = [h for h in heights if all((h, y) in at for y in ys)]
    if len(rows) * len(ys) > len(heights) * len(cols):
        heights, cols = rows, ys
    return [[at[h, y] for y in cols] for h in heights]


def load_valid() -> dict | None:
    """The blends' validity map (calibrate.py swings-valid): nodes z (the contact's height) by y (across the plate),
    per node ok (the blend there keeps every limit), speed, peak_w, fell; None if there is none."""
    return _data().get("valid")


GRID = load()
VALID = load_valid()
BAIL_PATH = os.path.join(HERE, "bail_20ms.json" if simplify.CTRL_MS == 20 else "bail.json")   # RCB_BB_CTRL_MS


def load_bail() -> dict | None:
    """The calibrated bail (calibrate.py bail): its legs' offsets from the stance and the waist's lean per row, the
    seconds it holds them after; None if there is none."""
    if not os.path.exists(BAIL_PATH):
        return None
    with open(BAIL_PATH) as f:
        return json.load(f)


BAIL = load_bail()


def usable(valid: dict, height: float, y: float) -> bool:
    """Does the blend at (height, y) keep every limit by the map: each node of the map's cell around it (the point
    clipped to the map) does."""
    z, Y = np.asarray(valid["z"]), np.asarray(valid["y"])
    i = int(np.clip(np.searchsorted(z, height, "right") - 1, 0, len(z) - 2))
    j = int(np.clip(np.searchsorted(Y, y, "right") - 1, 0, len(Y) - 2))
    return bool(np.all(np.asarray(valid["ok"], bool)[i:i + 2, j:j + 2]))


def nearest(height: float, y: float) -> dict:
    """The stored swing whose contact is nearest to (height, y), of every stored swing (also one off GRID: a row or
    column the grid left out for a hole)."""
    return min(_data().get("swings", []), key=lambda s: math.hypot(s["contact"]["z"] - height, s["contact"]["y"] - y))


def _bilinear(C: np.ndarray, u) -> tuple[np.ndarray, tuple]:
    """C (a grid of points) blended bilinearly at grid coordinates u: the point, its cell (i, j) and fractions."""
    n, m = C.shape[:2]
    i, j = (min(int(u[k]), size - 2) if size > 1 else 0 for k, size in enumerate((n, m)))
    a, b = u[0] - i, u[1] - j
    i1, j1 = min(i + 1, n - 1), min(j + 1, m - 1)
    p = (1 - a) * (1 - b) * C[i, j] + a * (1 - b) * C[i1, j] + (1 - a) * b * C[i, j1] + a * b * C[i1, j1]
    return p, (i, j, a, b)


def _solve(f, target: float, hi: float) -> float:
    """The a in [0, hi] where the increasing f(a) is target (bisection; an end if it is beyond)."""
    lo = 0.0
    if hi <= 0.0 or target <= f(lo):
        return lo
    if target >= f(hi):
        return hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def _weights(height: float, y: float, grid: list[list[dict]], valid: dict | None = None) -> list[tuple[dict, float]]:
    """The stored swings and weights whose contacts blend (bilinearly) to (height, y), clipped to the grid: grid
    coordinates (along the heights, along y) solved in turn, each for its own coordinate of the contacts; where the
    validity map (valid) says the blend there is not safe (usable), the nearest stored swing alone (nearest)."""
    if valid is not None and not usable(valid, height, y):
        return [(nearest(height, y), 1.0)]
    C = np.array([[(s["contact"]["z"], s["contact"]["y"]) for s in row] for row in grid])
    n, m = C.shape[:2]
    u = [0.0, 0.0]
    for _ in range(6):
        u[0] = _solve(lambda a: _bilinear(C, (a, u[1]))[0][0], height, n - 1)
        u[1] = _solve(lambda b: _bilinear(C, (u[0], b))[0][1], y, m - 1)
    _, (i, j, a, b) = _bilinear(C, u)
    cells = [(0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)]
    return [(grid[min(i + di, n - 1)][min(j + dj, m - 1)], w) for di, dj, w in cells if w > 1e-9]


def blended(height: float, y: float = 0.0, grid: list[list[dict]] | None = None, valid: dict | None = None) -> tuple:
    """The rows of a swing whose contact is at (height, y) (the stored swings around it blended row by row; the
    nearest alone where the blend is not safe), its legs' offsets blended alike (None if none of them moves the legs)
    and its time to the contact (s from row 0). grid, valid: the stored swings and their map by default; a grid given
    is blended as is unless its map is given too."""
    ws = _weights(height, y, *((GRID, VALID) if grid is None else (grid, valid)))
    R = [np.asarray(s["rows"], float) for s, _ in ws]
    L = [np.asarray(s["legs"], float) if s.get("legs") else np.zeros((len(r), 12)) for (s, _), r in zip(ws, R)]
    n = max(len(r) for r in R)

    def pad(X):
        return np.vstack([X, np.repeat(X[-1:], n - len(X), axis=0)])
    legs = sum(w * pad(x) for (_, w), x in zip(ws, L)) if any(s.get("legs") for s, _ in ws) else None
    return sum(w * pad(r) for (_, w), r in zip(ws, R)), legs, sum(w * s["contact"]["t"] for s, w in ws)


def blend(height: float, y: float = 0.0, grid: list[list[dict]] | None = None) -> tuple[np.ndarray, float]:
    """The rows of a swing whose contact is at (height, y) and its time to the contact (blended)."""
    rows, _, t = blended(height, y, grid)
    return rows, t


def plan(t: float, height: float, y: float, arb, now) -> dict:
    """The swing as a plan for Players.lower: its rows led in from the targets `now` (g1team.lead_in) from the control
    step that puts its contact at time t (s of the match's clock: control step t / dt); its legs' offsets (if it moves
    them) from the same step, none during the lead-in."""
    rows, legs, t_contact = blended(height, y)
    Q, lead = lead_in(arb, now, rows)
    out = {"goal": None, "face": None, "wait": False, "rows": Q, "k0": int(round((t - t_contact) / arb.dt)) - lead}
    if legs is not None:
        out["legs"] = np.vstack([np.zeros((lead, 12)), legs])
    return out


def bail_plan(arb, now, k0: int, data: dict | None = None) -> dict:
    """The bail as a plan for Players.lower from control step k0: the upper body's targets `now` held, the waist's
    pitch along the bail's lean; the legs' offsets along its rows; both held `hold` s after."""
    b = BAIL if data is None else data
    lean = np.asarray(b["lean"], float)
    Q = np.repeat(np.asarray(now, float)[None], len(lean) + int(round(b["hold"] / arb.dt)), axis=0)
    Q[:, 2] += np.r_[lean, np.full(len(Q) - len(lean), lean[-1])]
    return {"goal": None, "face": None, "wait": False, "rows": Q, "k0": int(k0), "legs": np.asarray(b["legs"], float)}


def commands(team, i, plan: dict) -> list[dict]:
    """A swing's plan as robot i's low-level commands: a plan of every group, the legs held where they stand (as
    placed: World.stand_ready) or, if the plan has legs' offsets (plan["legs"]: rows from the plan's first), there
    plus the offsets (within the joints' ranges, their speeds fed forward within the limits), and their release after
    the rows."""
    low = team.lower(i, {**plan, "legs": "hold"})
    offsets = plan.get("legs")
    if offsets is not None and np.any(offsets):
        arb = team.arbs[i]
        q = np.asarray(low["q"], float)
        L = np.asarray(offsets, float)[:len(q)]
        L = np.vstack([L, np.repeat(L[-1:], len(q) - len(L), axis=0)])
        q[:, :12] = np.clip(np.round(q[:, :12] + L, 4), np.ceil(arb.lo[:12] * 1e4) / 1e4,
                            np.floor(arb.hi[:12] * 1e4) / 1e4)
        sp = np.floor(arb.speed[:12] * 1e3) / 1e3
        qd = np.clip(np.round(np.diff(q[:, :12], axis=0, prepend=q[:1, :12]) / arb.dt, 3), -sp, sp)
        low["q"], low["qd"] = q.tolist(), np.c_[qd, np.asarray(low["qd"], float)[:, 12:]].tolist()
    return [low, team.release_legs(low)]


def contact(height: float, y: float = 0.0, grid: list[list[dict]] | None = None) -> dict:
    """The stored swings' contact (x, y, z, t: where the sweet spot meets a ball, s after the swing's first row; the
    bat's tilt and turn then, bat_deg and square_deg: calibrate.Swing.run) blended at (height, y) (the nearest's where
    the blend is not safe: blended)."""
    ws = _weights(height, y, *((GRID, VALID) if grid is None else (grid, None)))
    return {k: sum(w * s["contact"][k] for s, w in ws) for k in ("x", "y", "z", "t", "bat_deg", "square_deg")}


def targets() -> list[tuple[float, float]]:
    """The swing targets (height, y) that are calibrated swings as they are: every stored swing's contact (the swing
    alone) and every node of the validity map whose cell keeps every limit (usable)."""
    out = [(s["contact"]["z"], s["contact"]["y"]) for s in _data().get("swings", [])]
    if VALID is not None:
        out += [(z, y) for z in VALID["z"] for y in VALID["y"] if usable(VALID, z, y)]
    return out


def bat_at(height: float, y: float = 0.0, s=(0.0,)) -> np.ndarray:
    """Points of the bat at the contact of the swing at (height, y) (contact): s m along its axis from the sweet spot
    (+: towards the tip), the axis tilted bat_deg (the tip up) and turned square_deg from square (0: the tip towards
    -y, away from the batter)."""
    c = contact(height, y)
    b, sq = math.radians(c["bat_deg"]), math.radians(c["square_deg"] - 90.0)
    a = np.array([math.cos(b) * math.cos(sq), math.cos(b) * math.sin(sq), math.sin(b)])
    return np.array([c["x"], c["y"], c["z"]]) + np.asarray(s, float)[:, None] * a
