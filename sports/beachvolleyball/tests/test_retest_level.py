#!/usr/bin/env python3
"""beachvolleyball's retest-only level 21 (GROWTH, as flagfootball #664 and badminton_g1 #665): in the single format the
platform seat plays the other side with the practice player (plugin.PPProgram: practice_player/strong.py Strong, its
side's true ball and wind, joint-layer commands checked as a seat's); never a level a seat is offered; refused in the
duel and without a platform seat. Also the falls record and the re-test metrics (retest_metrics.py), and that a drill
world has no platform seat. Runs in the sport's simulator image: PYTHONPATH=<repo> python3
sports/beachvolleyball/tests/test_retest_level.py (or pytest)."""
from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(HERE / "plugin.py")
S = load_plugin(PLUGIN)
P = type(S).build.__globals__                    # the plugin module's names
import retest_metrics as RM  # noqa: E402

DECL = tomllib.loads((HERE / "sport.toml").read_text())
STEPS = 1500                                     # 15 s of play


def cfg(level=21, fmt="single", **kw):
    seats = ("A",) if fmt == "single" else ("A", "B")
    return MatchConfig(sport="beachvolleyball", format=fmt, seats=seats, seed=9101, first="A", action_level="low",
                       level=level, **kw)


class Idle:
    def __init__(self, *a):
        pass

    def act(self, view):
        return None


def test_declared_and_never_offered():
    assert P["RETEST_LEVELS"] == (21,)
    assert 21 not in DECL["formats"]["single"]["levels"] and DECL["formats"]["single"]["boss"] != 21
    assert 21 not in DECL["official"]["levels"]
    assert "practice_player" in DECL["package"]["private_official"]


def test_refused_in_the_duel_and_without_a_platform_seat():
    for c in (cfg(fmt="duel"), cfg()):            # (no platform_seat: a tool's match)
        try:
            S.build(c)
        except ValueError:
            continue
        raise AssertionError(f"built level 21 in {c.format} without refusing")


def test_the_practice_player_plays_the_other_side():
    """local.play with the platform seat in this process: the other side's robots get the practice player's commands
    (none refused), the world builds no scripted pair, and its robots are a player's (no platform walker)."""
    os.environ["RO_PLATFORM_SEAT"] = "inline"
    built, build = [], S.build

    def kept(c):
        m = build(c)
        built.append(m)
        res, apply = [], m.apply

        def applied(seat, cmd):
            r = apply(seat, cmd)
            if seat == "scripted":
                res.append(r)
            return r
        m.apply, m.res = applied, res
        return m
    S.build = kept
    try:
        r = local.play(S, cfg(), {"A": Idle()}, plugin=PLUGIN, render=False, every=1, max_steps=STEPS)
    finally:
        S.build = build
        os.environ.pop("RO_PLATFORM_SEAT", None)
    m = next(x for x in built if getattr(x, "pp", False))
    ps = r["platform_seat"]["scripted"]
    assert m.scripted is None and m.feed is None and ps["replies"] == ps["observations"] > 0
    assert len(m.res) == ps["commands"] > STEPS // 2 and not [x for x in m.res if x.get("refused")], m.res[:3]
    others = [i for i in range(4) if m.team[i] == "scripted"]
    assert set(others) <= m.W.players and set(others) <= m.W.walkerless
    f = m.final_fields()
    assert f["level"] == 21 and set(f["falls"]) == {"A", "scripted"}
    assert f["falls"]["A"] == sum(1 for x in f["fall_log"] if x[1] == "A") > 0   # (an idle side falls down)


def test_official_levels_unchanged():
    m = S.build(cfg(level=2))
    assert not m.pp and m.scripted is not None and m.feed == []


def test_drill_world_has_no_platform_seat():
    os.environ["RCB_DRILL"] = "serve"
    try:
        m = S.build(cfg(level=2, platform_seat={"cpus": 16, "mode": "inline"}))
    finally:
        os.environ.pop("RCB_DRILL", None)
    assert m.platform_seats() == [] and m.scripted is None


def test_metrics():
    """retest_metrics.features: possessions after the service (the side's touches until the other side's), over the
    net inside the crossing space; side-out from the points; falls from the record; drill_features."""
    order = ["scripted", "A"]                     # robots 0, 1 the practice player's, 2, 3 the program's
    ev = [{"kind": "toss", "robot": 0, "t": 1.0}, {"kind": "touch", "robot": 0, "t": 1.4},      # their service
          {"kind": "cross", "t": 1.6, "inside": True},
          {"kind": "touch", "robot": 2, "t": 2.0}, {"kind": "touch", "robot": 3, "t": 2.5},     # ours: both, over
          {"kind": "cross", "t": 2.8, "inside": True},
          {"kind": "touch", "robot": 1, "t": 3.2}, {"kind": "land", "t": 3.6},                  # theirs, down
          {"kind": "toss", "robot": 2, "t": 5.0}, {"kind": "touch", "robot": 2, "t": 5.3},      # our service
          {"kind": "cross", "t": 5.5, "inside": True}, {"kind": "touch", "robot": 0, "t": 6.0},
          {"kind": "cross", "t": 6.3, "inside": True}, {"kind": "touch", "robot": 3, "t": 6.8},  # ours, not over
          {"kind": "land", "t": 7.2}]
    points = [{"winner": "A", "server": 0, "t": 3.7}, {"winner": "scripted", "server": 2, "t": 7.3}]
    final = {"sport_fields": {"order": order, "points": points, "falls": {"A": 0, "scripted": 1}}}
    assert RM.features(final, ev, "A") == {"points": 2, "won": 1, "falls": 0, "stays_up": True, "possessions": 2,
                                           "over_ok": 1, "both_touched": 1, "opp_serves": 1, "sideout_won": 1}
    assert RM.features({"sport_fields": {"order": order, "points": points}}, ev, "A")["stays_up"] is None
    assert RM.features({}, [], "A") == {}
    rows = [{"served": True, "over_net": True, "legal": True}, {"served": True, "over_net": False, "legal": False}]
    assert RM.drill_features("serve", rows) == {"units": 2, "over_net": 1, "served": 2, "legal": 1}
    rows = [{"received": True, "over_net": True}, {"received": True, "over_net": False}, {"received": False}]
    assert RM.drill_features("receive", rows) == {"units": 3, "over_net": 1, "received": 2, "received_over": 1}


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]:
        fn()
        print("ok", name)
