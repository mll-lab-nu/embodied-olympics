"""The scripted pair's planner made faster for real time (task 30, v0.1 1.4: the platform seat at x1): each speed-up
against the code it replaced (kept here as the reference), on random inputs. Bit for bit where the speed-up claims it."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tactics  # noqa: E402

BALL = {"diameter_m": 0.21, "mass_kg": 0.27, "air_density_kg_m3": 1.2, "cd": 0.47, "restitution_hand": 0.6}


def fly_before(f, p, V, t_max=4.0, dt=0.01):
    """tactics.Flight.fly before the speed-up (every step on the flights still up by index)."""
    V = np.array(V, float)
    P = np.broadcast_to(np.asarray(p, float), V.shape).copy()
    land, cross = np.full((len(V), 3), np.nan), np.full((len(V), 2), np.nan)
    top, alive, t = P[:, 2].copy(), np.ones(len(V), bool), 0.0
    while t < t_max and alive.any():
        ix = np.flatnonzero(alive)
        u = V[ix] - f.wind
        a = tactics.G - f.k * np.linalg.norm(u, axis=1, keepdims=True) * u
        P1 = P[ix] + V[ix] * dt + 0.5 * a * dt * dt
        c = (np.sign(P[ix, 0]) != np.sign(P1[:, 0])) & np.isnan(cross[ix, 0])
        s = P[ix[c], 0] / (P[ix[c], 0] - P1[c, 0])
        cross[ix[c]] = (P[ix[c]] + s[:, None] * (P1[c] - P[ix[c]]))[:, 1:][:, ::-1]
        top[ix] = np.maximum(top[ix], P1[:, 2])
        down = P1[:, 2] < f.r
        s = (P[ix[down], 2] - f.r) / (P[ix[down], 2] - P1[down, 2])
        land[ix[down]] = np.c_[(P[ix[down]] + s[:, None] * (P1[down] - P[ix[down]]))[:, :2], t + s * dt]
        alive[ix[down]] = False
        P[ix], V[ix] = P1, V[ix] + a * dt
        t += dt
    return land, top, cross


def test_fly_is_bit_identical():
    """Flight.fly packs the flights still up (no index per step): the same landings, apexes and net crossings."""
    g = np.random.default_rng(0)
    for _ in range(200):
        f = tactics.Flight(BALL, g.normal(0, 3, 2))
        p = np.array([g.uniform(-4, 4), g.uniform(-2, 2), g.uniform(0.5, 2.5)])
        V = g.normal(0, 6, (int(g.integers(1, 150)), 3))
        t_max = float(g.choice([1.0, 5.0]))
        for a, b in zip(fly_before(f, p, V, t_max), f.fly(p, V, t_max)):
            assert np.array_equal(a, b, equal_nan=True)
