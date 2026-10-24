"""The platform's swing (batting.py) with and without its legs' offsets: a swing that does not move the legs lowers to
the held legs exactly as before; one that does lowers to the held stance plus its offsets (within the joints' ranges,
their speeds fed forward), and the arbiter takes it. Run alone: pytest with framework on the path."""
import copy
from pathlib import Path

import numpy as np

from core.episode import load_plugin

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
import batting  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
import calibrate  # noqa: E402
import robots as R  # noqa: E402


def _batter():
    w = calibrate.platform_world(1)
    w.place(R.BATTER, *calibrate.STAND)
    w.settle()
    w.stand_ready()
    return w


def test_blend_carries_legs_only_when_a_swing_has_them():
    grid = copy.deepcopy(batting.GRID)
    for row in grid:                                     # the stored swings move the legs: held ones first
        for s in row:
            s.pop("legs", None)
    rows, legs, t = batting.blended(0.53, 0.0, grid)
    assert legs is None and np.allclose(rows, batting.blend(0.53, 0.0, grid)[0]) and t > 0
    s = grid[1][1]
    s["legs"] = (0.01 * np.ones((len(s["rows"]), 12))).tolist()
    rows2, legs2, _ = batting.blended(s["contact"]["z"], s["contact"]["y"], grid)
    assert legs2 is not None and legs2.shape == (len(rows2), 12) and 0.0 < legs2.max() <= 0.01 + 1e-9


def test_swing_legs_lowered_from_the_held_stance():
    w = _batter()
    team, arb = w.team, w.team.arbs[R.BATTER]
    plan = batting.plan((team.k + 60) * arb.dt, 0.53, 0.0, arb, arb.target()[12:29])
    plan.pop("legs", None)                               # the stored swings move the legs: held ones first
    held = batting.commands(team, R.BATTER, plan)
    zero = batting.commands(team, R.BATTER, {**plan, "legs": np.zeros((len(plan["rows"]), 12))})
    assert zero == held                                  # no offsets: the legs held, as before
    n = len(plan["rows"])
    L = np.zeros((n, 12))
    L[:, 2] = np.linspace(0.0, 0.2, n)                   # the left hip's yaw turned 0.2 rad along the rows
    moved = batting.commands(team, R.BATTER, {**plan, "legs": L})
    q0, q1 = np.asarray(held[0]["q"])[:, :12], np.asarray(moved[0]["q"])[:, :12]
    assert np.allclose(q1 - q0, L, atol=2e-4)
    qd = np.asarray(moved[0]["qd"])[:, :12]
    assert np.allclose(qd[1:, 2], np.diff(q1[:, 2]) / arb.dt, atol=1e-3) and np.allclose(qd[:, [0, 1, 3]], 0.0)
    assert np.allclose(np.asarray(moved[0]["q"])[:, 12:], np.asarray(held[0]["q"])[:, 12:])
    assert moved[1] == held[1]                           # released after the same rows
    assert all(team.command(R.BATTER, c) is None for c in moved)


def test_blend_falls_back_to_the_nearest_stored_swing_where_the_map_says_unsafe():
    V = batting.VALID                                    # swings.json carries its blends' map (calibrate.py
    assert V is not None                                 # swings-valid; put_swings drops it when the swings change)
    ok = np.asarray(V["ok"], bool)
    assert ok.shape == (len(V["z"]), len(V["y"])) and ok.any()
    i, j = len(V["z"]) // 2, len(V["y"]) // 2
    h, y = 0.5 * (V["z"][i] + V["z"][i + 1]), 0.5 * (V["y"][j] + V["y"][j + 1])
    good = {**V, "ok": np.ones_like(ok).tolist()}
    bad = {**V, "ok": [[not (a == i and b == j) for b in range(ok.shape[1])] for a in range(ok.shape[0])]}
    rows, legs, t = batting.blended(h, y, batting.GRID, good)
    assert np.array_equal(rows, batting.blended(h, y, batting.GRID)[0])   # every node safe: the blend as is
    rows, legs, t = batting.blended(h, y, batting.GRID, bad)              # a corner of its cell not: the nearest
    s = batting.nearest(h, y, batting.GRID)
    assert np.array_equal(rows, np.asarray(s["rows"])) and t == s["contact"]["t"]
    assert np.array_equal(legs, np.asarray(s["legs"])) if s.get("legs") else legs is None
    for z, yy in [(a, b) for a in V["z"] for b in V["y"]] + [(0.2, -0.5), (0.9, 0.5)]:   # the stored map's verdict
        safe = batting.usable(V, z, yy)
        rows, _, t = batting.blended(z, yy)
        if not safe:
            s = batting.nearest(z, yy, batting.GRID)
            assert np.array_equal(rows, np.asarray(s["rows"])) and batting.contact(z, yy)["t"] == t == s["contact"]["t"]
