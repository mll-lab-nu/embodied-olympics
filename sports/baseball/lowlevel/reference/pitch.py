"""baseball's low-level reference skills (robot and mode rule 4): pitch(speed, elevation, azimuth) and swing(t, height,
y) from the toolkit only, the way a low-level player would.

The tables (tables.json.gz, beside this file): the pitcher's hand throws and the batter's swings calibrated offline on
the world the practice simulator runs (our calibration, sports/baseball/calibrate.py: a base throwing motion stretched,
pitched and turned over a grid, every physics step's release recorded; nine swings, three heights by three places
across the plate, each optimised for its contact), trimmed to the releases that keep the ball in the hand. A player
computes its own tables the same way on the practice simulator. At run time the joint interface only: a pitch is the
cell and release nearest the request; a swing blends the stored swings around its contact; the rows are joined to
where the arms are and lowered with the legs held where they stand and the gravity fed forward by the practice
simulator's own team code (g1team: lead_in, Players.lower, release_legs) on a robot placed as this one is (a pitch
places both: World.stand_ready). One batch: the plan (a pitch's with `open`, the hand's opening) and the legs'
release after its rows (a pitch's LEGS_BACK after the opening: the walking policy takes the recoil). numpy + the
toolkit."""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in ("/opt/ro/lib", str(HERE.parents[1] / "seat" / "lib")):                # the seat, or the repository
    if (Path(d) / "practice.py").is_file():
        sys.path.insert(0, d)
        break

import numpy as np  # noqa: E402

from practice import Practice  # noqa: E402  (it puts the world's modules on the path)

import g1team  # noqa: E402  (the practice simulator's team code)

T = json.load(gzip.open(HERE / "tables.json.gz", "rt"))
DT, SUB = 0.01, T["sub"]
LEGS_BACK = 20                                  # control steps after a pitch's release its legs go back to the walker
_SIM: dict = {}


def _robot(role: str):
    """The practice simulator's team and robot of `role`, placed as for a pitch (its targets and legs: this one's)."""
    if role not in _SIM:
        _SIM[role] = Practice(role)
    s = _SIM[role]
    return s.w.team, s.you


for _role in ("pitcher", "batter"):             # built at load: each takes ~2 s (a call then 6-60 ms), which a match's
    _robot(_role)                               # first swing, its compute counted in the loop, cannot spare


def _batch(team, i, plan: dict, open_s: float | None = None, back: int | None = None) -> dict:
    low = team.lower(i, {"goal": None, "face": None, "wait": False, **plan, "legs": "hold"})
    first = low if open_s is None else {**low, "open": round(open_s, 3)}
    return {"type": "batch", "cmds": [first, team.release_legs(low, back)]}


# ------------------------------------------------------------------ pitch
def _choose(speed, elevation, azimuth):
    """The cell and release nearest (speed, elevation, azimuth from the facing)."""
    w, best = T["weights"], None
    for c in T["pitch"]["cells"]:
        S = np.asarray(c["releases"], float)
        err = ((S[:, 1] - speed) / w["speed"]) ** 2 + ((S[:, 2] - elevation) / w["elevation"]) ** 2 + \
            ((S[:, 3] - azimuth) / w["azimuth"]) ** 2
        j = int(np.argmin(err))
        if best is None or err[j] < best[0]:
            best = (float(err[j]), c, int(S[j, 0]))
    return best[1], best[2]


def _motion(c) -> np.ndarray:
    """The base motion's rows with its swing stretched by 1 / scale, the waist pitched by tilt and turned by yaw from
    the wind-up on."""
    P = T["pitch"]
    B = np.asarray(P["base"], float)
    wind, sw = B[:P["swing_row"]], B[P["swing_row"]:]
    t = np.linspace(0.0, len(sw) - 1, int(round(len(sw) / c["scale"])))
    sw = np.array([np.interp(t, np.arange(len(sw)), sw[:, j]) for j in range(B.shape[1])]).T
    Q = np.vstack([wind, sw])
    ramp = np.r_[np.linspace(0.0, 1.0, len(wind)), np.ones(len(sw))]
    Q[:, 2] += c["tilt"] * ramp
    Q[:, 0] += c["yaw"] * ramp
    return Q


def pitch(speed, elevation, azimuth, *, state, spec):
    team, i = _robot("pitcher")
    rel = (azimuth - math.degrees(state["yaw"]) + 180.0) % 360.0 - 180.0
    c, n = _choose(speed, elevation, rel)
    arb = team.arbs[i]
    Q, lead = g1team.lead_in(arb, arb.target()[12:29], _motion(c), T["pitch"]["lead_s"])
    m, k0 = lead * SUB + n, state["k"] + T["still"]              # the release: m physics steps after the rows' start
    return _batch(team, i, {"rows": Q, "k0": k0}, m * DT / SUB, k0 - (-m // SUB) + LEGS_BACK)


# ------------------------------------------------------------------ swing
def _bilinear(C, u):
    n, m = C.shape[:2]
    i, j = (min(int(u[k]), size - 2) if size > 1 else 0 for k, size in enumerate((n, m)))
    a, b = u[0] - i, u[1] - j
    i1, j1 = min(i + 1, n - 1), min(j + 1, m - 1)
    return (1 - a) * (1 - b) * C[i, j] + a * (1 - b) * C[i1, j] + (1 - a) * b * C[i, j1] + a * b * C[i1, j1], \
        (i, j, a, b)


def _solve(f, target, hi):
    lo = 0.0
    if hi <= 0.0 or target <= f(lo):
        return lo
    if target >= f(hi):
        return hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def _blend(height, y):
    """The stored swings around the contact (height, y) blended row by row, and its time from row 0."""
    G = T["swing"]
    C = np.array([[(s["contact"]["z"], s["contact"]["y"]) for s in row] for row in G])
    n, m = C.shape[:2]
    u = [0.0, 0.0]
    for _ in range(6):
        u[0] = _solve(lambda a: _bilinear(C, (a, u[1]))[0][0], height, n - 1)
        u[1] = _solve(lambda b: _bilinear(C, (u[0], b))[0][1], y, m - 1)
    _, (i, j, a, b) = _bilinear(C, u)
    ws = [(G[min(i + di, n - 1)][min(j + dj, m - 1)], w) for di, dj, w in
          ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)) if w > 1e-9]
    R = [np.asarray(s["rows"], float) for s, _ in ws]
    k = max(len(r) for r in R)
    R = [np.vstack([r, np.repeat(r[-1:], k - len(r), axis=0)]) for r in R]
    return sum(w * r for (_, w), r in zip(ws, R)), sum(w * s["contact"]["t"] for s, w in ws)


def swing(t, height, y, *, state, spec):
    team, i = _robot("batter")
    rows, t_contact = _blend(height, y)
    arb = team.arbs[i]
    Q, lead = g1team.lead_in(arb, arb.target()[12:29], rows)
    return _batch(team, i, {"rows": Q, "k0": int(round((t - t_contact) / DT)) - lead})
