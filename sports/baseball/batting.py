"""The platform's swing (the high level's `swing(t, height, y)`): calibrated swings (swings.json, calibrate.py) from
the batter's load (robots.READY) through the hitting zone, on a grid of contacts (heights x places across the plate:
inside, middle, outside), each with its contact: the instant its sweet spot is fastest while a ball met there goes fair
(the bat square within calibrate.SQUARE), its time from the swing's start, its place (x, y, z) and speed.

swing(t, height, y): the four stored swings around the contact (height, y) blended row by row (their joints' targets),
weighted so that their contacts blend to it (bilinear, inverted on the contacts as calibrated), started so that the
contact is at match time t; lowered to one walk_plan whose arm part starts at that step (k0). The swings were
optimised in the world through this very lowering (Players.lower): the fastest contact there within the limits (every
self-collision pair under 20 N, 10 ms mean; standing; the joints within their speed limits; at most 0.45 s from the
start to the contact).
"""
from __future__ import annotations

import json
import os

import numpy as np

from g1team import lead_in

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "swings.json")


def load() -> list[list[dict]]:
    """The calibrated swings as a grid: rows by the calibration's target height, each by its target y; a swing is
    {height, y (the targets), contact: {t, x, y, z, speed, ...}, limits, u, rows}."""
    if not os.path.exists(PATH):
        return []
    with open(PATH) as f:
        swings = json.load(f)["swings"]
    at = {(s["height"], s["y"]): s for s in swings}
    heights = sorted({h for h, _ in at})
    ys = sorted(y for y in {y for _, y in at} if all((h, y) in at for h in heights))   # complete columns only
    return [[at[h, y] for y in ys] for h in heights]


GRID = load()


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


def _weights(height: float, y: float, grid: list[list[dict]]) -> list[tuple[dict, float]]:
    """The stored swings and weights whose contacts blend (bilinearly) to (height, y), clipped to the grid: grid
    coordinates (along the heights, along y) solved in turn, each for its own coordinate of the contacts."""
    C = np.array([[(s["contact"]["z"], s["contact"]["y"]) for s in row] for row in grid])
    n, m = C.shape[:2]
    u = [0.0, 0.0]
    for _ in range(6):
        u[0] = _solve(lambda a: _bilinear(C, (a, u[1]))[0][0], height, n - 1)
        u[1] = _solve(lambda b: _bilinear(C, (u[0], b))[0][1], y, m - 1)
    _, (i, j, a, b) = _bilinear(C, u)
    cells = [(0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)]
    return [(grid[min(i + di, n - 1)][min(j + dj, m - 1)], w) for di, dj, w in cells if w > 1e-9]


def blend(height: float, y: float = 0.0, grid: list[list[dict]] | None = None) -> tuple[np.ndarray, float]:
    """The rows of a swing whose contact is at (height, y) (the stored swings around it blended row by row) and its
    time to the contact (s from row 0)."""
    ws = _weights(height, y, GRID if grid is None else grid)
    R = [np.asarray(s["rows"], float) for s, _ in ws]
    n = max(len(r) for r in R)
    R = [np.vstack([r, np.repeat(r[-1:], n - len(r), axis=0)]) for r in R]
    return sum(w * r for (_, w), r in zip(ws, R)), sum(w * s["contact"]["t"] for s, w in ws)


def plan(t: float, height: float, y: float, arb, now) -> dict:
    """The swing as a plan for Players.lower: its rows led in from the targets `now` (g1team.lead_in) from the control
    step that puts its contact at time t (s of the match's clock: control step t / dt)."""
    rows, t_contact = blend(height, y)
    Q, lead = lead_in(arb, now, rows)
    return {"goal": None, "face": None, "wait": False, "rows": Q, "k0": int(round((t - t_contact) / arb.dt)) - lead}


def commands(team, i, plan: dict) -> list[dict]:
    """A swing's plan as robot i's low-level commands: a plan of every group, the legs held where they stand (as
    placed: World.stand_ready), and their release after."""
    low = team.lower(i, {**plan, "legs": "hold"})
    return [low, team.release_legs(low)]


def contact(height: float, y: float = 0.0, grid: list[list[dict]] | None = None) -> dict:
    """The stored swings' contact (x, y, z, t: where the sweet spot meets a ball, s after the swing's first row)
    blended at (height, y)."""
    ws = _weights(height, y, GRID if grid is None else grid)
    return {k: sum(w * s["contact"][k] for s, w in ws) for k in ("x", "y", "z", "t")}
