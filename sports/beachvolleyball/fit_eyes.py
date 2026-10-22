"""The peer levels' noise model fitted to the camera reference's perception (peer.py C, Q, SEEN, SOCK).

Data: screen/settle.py log=1 (every=2: a look every 20 ms, the frames at once): legal services into A's half, at
each look the true ball and the camera reference's estimate (its Tracker's fit at its last sighting) and the ball's
distance to the end camera; and its landing prediction's error (through palm height). The reference's curves: per
span of time since the service hit, the median error of its estimate per axis (looks that saw the ball) and the
median and p90 of its landing prediction's error. A model (C, Q) is played on the same flights (peer.Eyes, its own
fit, the reference's wind reading, no latency) and scored by the squared log-ratios of its curves to the reference's
(the landing's median weighted 3, its p90 and each axis's estimate 1);
SEEN: the reference's share of looks that saw the ball per span; SOCK: its windsocks' error (median absolute error
per axis x 1.4826).

    python3 fit_eyes.py OUT.jsonl ...      the curves, the grid's best (C, Q) and its curves next to the reference's
(in the sport's directory, the repository on the path)"""
from __future__ import annotations

import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import peer
from tactics import Flight

BINS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 1.7)]
PALM = 1.0
BALL = {"diameter_m": 0.213, "mass_kg": 0.27, "cd": 0.47, "restitution_hand": 0.6, "air_density_kg_m3": 1.2}


def load(files) -> list:
    return [json.loads(line) for f in files for line in open(f)]


def truth_landing(r):
    """Where the true ball comes down through PALM (its looks interpolated)."""
    est = r["est"]
    for a, b in zip(est, est[1:]):
        if a[1][2] >= PALM > b[1][2] and b[2][2] < 0:
            s = (a[1][2] - PALM) / (a[1][2] - b[1][2])
            return np.array(a[1][:2]) + s * (np.array(b[1][:2]) - np.array(a[1][:2]))
    return None


def curves(errs, lands) -> dict:
    """Per bin: the median absolute error per axis, the landing error's median and p90."""
    out = {}
    for lo, hi in BINS:
        e = np.array([x for t, x in errs if lo <= t < hi]).reshape(-1, 3)
        land = np.array([x for t, x in lands if lo <= t < hi])
        out[(lo, hi)] = (np.median(np.abs(e), 0) if len(e) else np.full(3, np.nan),
                         float(np.median(land)) if len(land) else np.nan,
                         float(np.percentile(land, 90)) if len(land) else np.nan)
    return out


def reference(rows) -> dict:
    errs = [(e[0], np.array(e[3]) - e[1]) for r in rows for e in r["est"] if e[3] is not None and abs(e[8]) < 0.005]
    lands = [(t, x) for r in rows for t, x in r["looks"] if x is not None]
    return curves(errs, lands)


def simulate(rows, c, q, scale=1.0, seed=0) -> dict:
    """The model's curves on the same flights (peer.Eyes, no latency, the reference's wind reading)."""
    peer.C, peer.Q = np.asarray(c, float), np.asarray(q, float)
    errs, lands = [], []
    for j, r in enumerate(rows):
        fl = Flight(BALL, r["wind_read"])
        eyes = peer.Eyes(fl, scale, np.random.default_rng([seed, j]), r["wind_read"] + [0.0], 0)
        eyes.winds, eyes.scale = [np.array(r["wind_read"], float)], scale
        fl.wind = np.r_[r["wind_read"], 0.0]
        down = truth_landing(r)
        for e in r["est"]:
            t, p = e[0], np.array(e[1])
            eyes.look(t, p, -1, t)
            got = eyes.state(t)
            if got is None:
                continue
            if eyes.obs and eyes.obs[-1][0] == t:
                errs.append((t, got[0] - p))
            hit = fl.down_through(fl.path(got[0], got[1], t_max=6.0, floor=PALM - 1.0), PALM)
            if hit is not None and down is not None:
                lands.append((t, float(np.linalg.norm(hit[1][:2] - down))))
    return curves(errs, lands)


def score(model, ref) -> float:
    s = 0.0
    for b in BINS:
        (em, lm, lp), (er, lr, lpr) = model[b], ref[b]
        s += float(np.nansum(np.log(em / er) ** 2)) + 3.0 * np.log(lm / lr) ** 2 + np.log(lp / lpr) ** 2
    return s


def show(name, cv):
    for b, (e, lm, lp) in cv.items():
        print(f"{name} t {b[0]:.1f}-{b[1]:.1f}: est err x {e[0]:.4f} y {e[1]:.4f} z {e[2]:.4f} | land median {lm:.3f} "
              f"p90 {lp:.3f}")


def main(files):
    rows = load(files)
    ref = reference(rows)
    show("reference", ref)
    seen = []
    for lo, hi in [(0.0, 0.8), (0.8, 1.0), (1.0, 1.7), (1.7, 9.0)]:
        a = [e for r in rows for e in r["est"] if lo <= e[0] < hi]
        seen.append(round(sum(1 for e in a if e[3] is not None and abs(e[8]) < 0.005) / len(a), 2))
    w = np.array([np.array(r["wind_read"]) - r["wind"] for r in rows])
    print("SEEN", seen, "SOCK", (1.4826 * np.median(np.abs(w), 0)).round(3).tolist())
    grid = list(itertools.product(GRID[0], GRID[1], GRID[2]))
    with Pool(int(os.environ.get("JOBS", os.cpu_count() or 1))) as pool:
        got = pool.map(_score, [(files, c) for c in grid], chunksize=1)
    for c, s in sorted(zip(grid, got), key=lambda x: x[1])[:8]:
        print(json.dumps({"C": c, "Q": Q, "score": round(s, 3)}), flush=True)
    best = min(zip(got, grid))[1]
    show("model", simulate(rows, best, Q))


GRID = ((0.003, 0.006, 0.01, 0.015, 0.025), (0.002, 0.004, 0.008, 0.015), (0.005, 0.01, 0.02, 0.03, 0.045))
Q = (2.0, 1.0, 1.0)


def _score(args):
    files, c = args
    rows = load(files)
    return score(simulate(rows, c, Q), reference(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
