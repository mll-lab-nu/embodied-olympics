"""The platform's swing (batting.py) with and without its legs' offsets: a swing that does not move the legs lowers to
the held legs exactly as before; one that does lowers to the held stance plus its offsets (within the joints' ranges,
their speeds fed forward), and the arbiter takes it. The bail, and the platform's batters' choice to bail. Run alone:
pytest with framework on the path."""
import copy
import sys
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
    s = batting.nearest(h, y)
    assert np.array_equal(rows, np.asarray(s["rows"])) and t == s["contact"]["t"]
    assert np.array_equal(legs, np.asarray(s["legs"])) if s.get("legs") else legs is None
    for z, yy in [(a, b) for a in V["z"] for b in V["y"]] + [(0.2, -0.5), (0.9, 0.5)]:   # the stored map's verdict
        safe = batting.usable(V, z, yy)
        rows, _, t = batting.blended(z, yy)
        if not safe:
            s = batting.nearest(z, yy)
            assert np.array_equal(rows, np.asarray(s["rows"])) and batting.contact(z, yy)["t"] == t == s["contact"]["t"]


def test_bail_lowered_from_the_held_stance():
    """bail(): the arms' targets held, the waist's pitch along the calibrated lean, the legs' offsets along their rows
    then held; the arbiter takes it and releases the legs after the rows."""
    w = _batter()
    team, arb = w.team, w.team.arbs[R.BATTER]
    now = arb.target()[12:29]
    plan = batting.bail_plan(arb, now, team.k + 2)
    b, n = batting.BAIL, len(plan["rows"])
    assert n == len(b["lean"]) + round(b["hold"] / arb.dt) and len(b["legs"]) == len(b["lean"])
    cmds = batting.commands(team, R.BATTER, plan)
    q = np.asarray(cmds[0]["q"])
    held = np.asarray(batting.commands(team, R.BATTER, {**plan, "legs": np.zeros((n, 12))})[0]["q"])
    assert np.allclose(q[:, 12:], held[:, 12:]) and np.allclose(q[:, 15:], now[3:], atol=1e-4)
    assert np.allclose(q[-1, 12 + 2] - now[2], b["lean"][-1], atol=1e-3)
    assert np.allclose(q[:len(b["legs"]), :12] - held[:len(b["legs"]), :12], b["legs"], atol=2e-4)
    assert np.allclose(q[-1, :12] - held[-1, :12], b["legs"][-1], atol=2e-4)
    assert all(team.command(R.BATTER, c) is None for c in cmds)
    assert b["measured"]["platform"]["moved"] >= calibrate.BAIL_M and not b["measured"]["platform"]["fell"]


def _pitch_at(x, y, z, tf=0.7):
    """A pitch from the rubber reaching (x, y, z) in tf s under gravity: its release (position, velocity)."""
    import field as F
    p = np.array([F.PITCH - 0.5, y, 1.2])
    return p, np.array([(x - p[0]) / tf, (y - p[1]) / tf, (z - p[2] + 4.905 * tf * tf) / tf])


def test_batters_bail_from_a_pitch_into_them():
    """The platform's batters (the peers' and the BOSS's scripted.Team.bat, the reference's Reference.bat) bail from
    a pitch out of the strike zone that would meet the batter's body, and not from one in the zone or wide of it."""
    import builtin_players as BP
    import field as F
    import scripted
    from core.sport import MatchConfig
    x0, y0 = F.BATTER_SPOT[:2]
    cases = ((y0 - 0.05, 0.6, True), (y0, 1.0, True), (0.0, 0.5, False), (-0.6, 0.5, False))   # y, z: bail
    base = SPORT.build(MatchConfig(sport="baseball", format="single", seats=("A",), seed=1, level=2, first="opponent",
                                   action_level="low"))
    for y, z, want in cases:
        m = copy.deepcopy(base, {id(mod): mod for mod in list(sys.modules.values()) if mod is not None})
        t = m.scripted
        assert m.batting() == t.side and m.game.batter is not None
        p, v = _pitch_at(x0, y, z)
        m.stage, t.done, t.sent = "pitch", set(), {}
        t.pitch_seen = lambda: (p, v, np.zeros(3))
        t.bat()
        assert ("bail" in t.sent) is want, (y, z, t.sent)
        ref = BP.Reference(SPORT.spec(MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1,
                                                  first="A", action_level="high"), "A", None), "A")
        ref.swung, ref.t_rel, ref.pitch_fl = False, 0.0, BP.Flight()
        for k in range(4):
            s = 0.05 * k
            ref.pitch_fl.add(s, p + v * s + np.array([0.0, 0.0, -4.905 * s * s]))
        a = ref.bat({"strikes": 0}, 0.15, "pitch")
        assert ((a or {}).get("type") == "bail") is want, (y, z, a)
    assert isinstance(base.scripted, scripted.PeerTeam)


def test_platform_batters_call_at_the_plate_and_aim_the_barrel():
    """The peers' and the BOSS's batter (scripted.Team.bat) call a pitch where the umpire does, at the plate's middle
    plane (a high strike still above the zone at its swing's contact plane, 0.2 m in front of the plate, was taken:
    task 40's practice player struck the BOSS out there), and aim the swing whose barrel meets the pitch: a pitch
    beyond the sweet spots' reach (the zone's outer edge, its bottom) by the barrel towards the tip
    (scripted.swing_meet), one within it by the sweet spot as before."""
    import ball as BL
    import devworld
    import field as F
    import scripted
    from core.sport import MatchConfig
    base = SPORT.build(MatchConfig(sport="baseball", format="single", seats=("A",), seed=1, level=4, first="opponent",
                                   action_level="low"))
    for y, z, near in ((-0.16, 0.70, False), (-0.24, 0.50, True), (-0.04, 0.33, True), (-0.06, 0.53, True)):
        p = np.array([F.PITCH - 0.5, 0.2, 1.4])     # high outside (the swings' reach ends there), outer edge, bottom,
                                                    # the middle: strikes all, at 9 m/s
        v = devworld.aim(p, 9.0, y, z)                                      # (with drag: the pitching machine's aim)
        assert F.in_zone(*BL.fly_to_x(p, v, x_stop=F.ZONE_X)[1][1:], BL.RADIUS)
        m = copy.deepcopy(base, {id(mod): mod for mod in list(sys.modules.values()) if mod is not None})
        t = m.scripted
        m.stage, t.done, t.sent = "pitch", set(), {}
        t.pitch_seen = lambda: (p, v, np.zeros(3))
        t.bat()
        assert "swing" in t.sent, (y, z, t.sent)
        sw = t.sent["swing"]
        bat = batting.bat_at(sw["height"], sw["y"], scripted.BARREL_S)        # the swing's barrel at its contact
        tr = BL.track(p, v, np.zeros(3), x_end=0.0)[::-1]
        miss = np.hypot(np.interp(bat[:, 0], tr[:, 1], tr[:, 2]) - bat[:, 1],
                        np.interp(bat[:, 0], tr[:, 1], tr[:, 3]) - bat[:, 2])
        assert miss.min() < 0.04 or not near, (y, z, sw, miss.min())        # its axis within 4 cm of the pitch
