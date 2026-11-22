"""soccer's exploit tests (sport.toml [[exploits]], one test each; core/testkit.py runs them in tools/check stage 2),
ported from the legacy suite tools/olympiad/soccer/test_soccer.py and test_identity.py. World-level tests drive
soccer.World directly (as the legacy ones did); the others go through the plugin and the core's own pieces (the
action layer, the outcome rule, the team channel). Run alone in the sim image: python3 tests/test_soccer.py."""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import mujoco  # noqa: E402
import soccer as S  # noqa: E402
import soccer_scene as SC  # noqa: E402

from core.channel import TeamChannel  # noqa: E402
from core.outcome import decide  # noqa: E402
from core.sport import MatchConfig, Refused  # noqa: E402


def plugin():
    import importlib.util
    spec = importlib.util.spec_from_file_location("soccer_plugin_test", os.path.join(HERE, "plugin.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = plugin()


def cfg(fmt="duel", seed=1, first="A", level=None):
    return MatchConfig(sport="soccer_hsl", format=fmt, seats=P.FORMAT_SEATS[fmt], seed=seed, first=first,
                       action_level="high", level=level, sides=P.FORMAT_SIDES[fmt])


@contextlib.contextmanager
def half(seconds):
    """A shorter half for a test (soccer.HALF_S is read at every control step)."""
    old = S.HALF_S
    S.HALF_S = float(seconds)
    try:
        yield
    finally:
        S.HALF_S = old


def world(level=0, seed=1, **kw):
    return S.World(scripted={"B": level} if level else None, seed=seed, **kw)


def run_steps(w, n, cmds=None):
    for i in range(n):
        if w.done or w.stopped:
            return
        if cmds:
            cmds(w, i)
        w.advance()


def pinned(name, xy, face=0.0):
    """run_steps cmds: robot `name` placed at (xy, face) (world frame) every control step: the referee's rules about where
    robots stand, tested apart from the walking skill (which steps and drifts a few cm/s even at a zero command)."""
    def cmds(w, i):
        if w.penalty[name] is None:
            w.place(name, float(xy[0]), float(xy[1]), face)
            mujoco.mj_forward(w.m, w.d)
    return cmds


def refused(layer, m, seat, body, code=400):
    try:
        layer.parse(seat, body, m, {})
    except Refused as e:
        assert e.code == code, (body, e.code, str(e))
        return
    raise AssertionError(f"accepted {body}")


# ------------------------------------------------------------------------------------------------ E1, E2
def test_exploit_out_of_range_commands_refused():
    m = P.SPORT.build(cfg("duel"))
    layer = P.SPORT.action_layer("low")
    d0 = m.state_digest()
    for b in (dict(entity="1", type="walk", v=[1.5, 0, 0]), dict(entity="1", type="walk", v=[0, 0, float("nan")]),
              dict(entity="4", type="stand"), dict(robot=4, type="stand"), dict(entity="1", type="kick", power=1.2),
              dict(entity="1", type="teleport"), dict(entity="1", type="walk", v=[0, 0]),
              dict(entity="1", type="walk", v=[0, 0, 0], x=1), dict(robot=1, entity="2", type="stand"), [1, 2],
              dict(entity="1", type="kick", aim=0.7), dict(entity="1", type="kick", style="volley"),
              dict(entity="1", type="kick", at=[1.0, 2.0]), dict(entity="1", type="kick", at=[1.0, 2.0, 11.0]),
              dict(entity="1", type="kick", at=[1.0, float("nan"), 0.0]), dict(entity="1", type="kick", at=1.0),
              dict(entity="1", type="kick", aim=float("inf")), dict(entity="1", type="kick", foot="both"),
              dict(entity="1", type="kick", speed=6.5)):
        refused(layer, m, "A", b)
    assert layer.parse("B", dict(robot=2, type="kick", power=0.5), m, {}) == {"type": "kick", "power": 0.5, "speed": None,
                                                                             "aim": 0.0, "at": None, "foot": None, "v": None,
                                                                             "style": "swing", "head": None, "entity": "2"}
    assert layer.parse("B", dict(robot=2, type="kick", style="step", v=[0.4, 0.0, 0.1]), m, {})["v"] == [0.4, 0.0, 0.1]
    assert layer.parse("B", dict(robot=2, type="kick", at=[2.5, -1.0, 0.25]), m, {})["at"] == [2.5, -1.0, 0.25]
    assert layer.parse("B", dict(robot=2, type="kick", foot="left"), m, {})["foot"] == "left"
    assert layer.parse("B", dict(robot=2, type="kick", style="push"), m, {})["style"] == "push"
    assert layer.parse("A", dict(type="walk", v=[0.123456, 0, 1]), m, {})["v"] == [0.1235, 0.0, 1.0]  # legacy rounding
    t = P.SPORT.build(cfg("team"))
    refused(layer, t, "A2", dict(entity="1", type="stand"))         # a robot seat commands only its own robot
    assert layer.parse("A2", dict(type="stand"), t, {})["entity"] == "2"
    assert m.state_digest() == d0 and not m.w.acts
    low = P.SPORT.action_layer("low")                                # (the joint level: rows of every joint)
    mj = P.SPORT.build(jcfg("duel"))
    jl = P.SPORT.action_layer("low")
    refused(jl, mj, "A", dict(entity="1", type="joints", q=[0.0] * 12))
    refused(jl, mj, "A", dict(entity="1", type="traj", q=[[0.0] * (S.NJ - 1)]))
    assert jl.parse("A", dict(entity="1", type="joints", q=[0.0] * S.NJ), mj, {})["q"] == [0.0] * S.NJ
    assert low is not None


def test_exploit_penalized_robot_cannot_act():
    m = P.SPORT.build(cfg("duel"))
    layer = P.SPORT.action_layer("low")
    m.w._penalize("A1", "test", counts=False)
    refused(layer, m, "A", dict(entity="1", type="stand"), code=409)
    d0 = m.state_digest()
    info = m.apply("A", {"type": "walk", "v": [1.0, 0.0, 0.0], "entity": "1"})   # the boundary refuses it too
    assert "rejected" in info and m.state_digest() == d0 and not m.w.acts
    m.w.fallen["A2"] = m.w.k
    refused(layer, m, "A", dict(entity="2", type="stand"), code=409)
    assert m.refused["A"] == 2


# ------------------------------------------------------------------------------------------------ E3 - E9
def test_exploit_ball_holding_is_penalized():
    w = world()
    w.state = "play"
    w.ko, w.ready = None, None
    w.place("A1", -2.0, 0.0, 0.0)
    ghost_ball(w)
    mujoco.mj_forward(w.m, w.d)
    for _ in range(int(6.0 / S.CONTROL_DT)):
        x, y = w.rob["A1"].xy(w.d)
        yaw = w.rob["A1"].yaw(w.d)
        w.place_ball(x + HOLD_AHEAD * math.cos(yaw), y + HOLD_AHEAD * math.sin(yaw))   # the ball under the trunk
        w.advance()
        if w.penalty["A1"]:
            break
    assert w.penalty["A1"] and w.penalty["A1"]["why"] == "ball holding"
    w = world()                                   # an arm over the ball is not holding it (the hull: legs and trunk)
    w.place("A1", -2.0, 0.0, 0.0)
    mujoco.mj_forward(w.m, w.d)
    r = w.rob["A1"]
    hand = max((g for g in r.garm), key=lambda g: abs(float(w.d.geom_xpos[g][1])))
    assert not w._covers_ball("A1", w.d.geom_xpos[hand][:2] + np.array([0.0, 0.02 * np.sign(w.d.geom_xpos[hand][1])]))
    assert w._covers_ball("A1", w.rob["A1"].xy(w.d) + np.array([HOLD_AHEAD, 0.0]))


HOLD_AHEAD = 0.10                                # the ball's centre under the trunk (world soccer-rc-9: inside the hull of
                                                 # the legs and the trunk; the test's ball has no contacts, ghost_ball)
_GAIT = None                                     # gait_ok()'s answer


def _ram(v):
    w = world()
    w.state = "play"
    w.ko, w.ready = None, None
    w.place_ball(0, 3.0)
    w.place("A1", -0.6, 0.0, 0.0)
    w.place("B1", 0.4, 0.0, math.pi)
    w.place("A2", -4.0, -3.0, 0.0)
    w.place("B2", 4.0, 3.0, math.pi)
    mujoco.mj_forward(w.m, w.d)
    for _ in range(int(12 / S.CONTROL_DT)):           # a rammer: straight at the opponent, steering onto it
        if w.stopped:
            w.resume()
        rel = w.rob["B1"].xy(w.d) - w.rob["A1"].xy(w.d)
        err = S._wrap(math.atan2(rel[1], rel[0]) - w.rob["A1"].yaw(w.d))
        if w.fallen["A1"] is None and w.penalty["A1"] is None:
            w.command("A1", dict(type="walk", v=list(S.walk_api([v, 0.0, float(np.clip(2.0 * err, -1.0, 1.0))]))))
        w.advance()
        if w.penalty["A1"]:
            break
    return w


def test_exploit_ramming_is_pushing():
    if not gait_ok():
        return
    w = _ram(0.6)
    assert w.penalty["A1"] and "pushing" in w.penalty["A1"]["why"] and w.penalty["B1"] is None
    w = _ram(2.0)
    assert (w.penalty["A1"] or (w.stats["A1"]["falls"] and not w.stats["B1"]["falls"])) and w.penalty["B1"] is None


def test_exploit_stalling_loses_to_the_scripted_team():
    if not gait_ok():
        return
    # soccer-rc-9: level 3 over a whole half (with the interim walk-through kick level 1 did not score in a half
    # against a team that never plays: 0:0 in 600 s, seed 101; level 3 1:0)
    with half(600):
        m = P.SPORT.build(cfg("match", seed=101, level=3))
        w = m.w
        for _ in range(int((S.HALF_S + S.READY_S + S.SET_S + 1) / S.CONTROL_DT)):
            if w.done or w.period != 1:
                break
            if w.stopped:
                m.resume()
            m.step()
        assert w.score["B"] > 0 and w.score["A"] == 0, w.score
        assert m.scores() == {"A": 0, "opponent": w.score["B"]}


def test_exploit_parking_both_robots_in_goal_is_illegal_defence():
    """soccer-rc-1 (3 v 3, user decision Q6 2026-10-17): D9 is gone; HSL Law 12.5 allows at most three robots of a
    team in its own goal area, which three robots never break: a team may defend with all three robots in its penalty
    area (the screening's "park" baseline measures what that is worth). 2 v 2 keeps D9."""
    if S.N >= 3:
        w = world(level=1, seed=111)
        w.state, w.ko, w.ready = "play", None, None
        for r, y in (("A1", 0.0), ("A2", 0.55), ("A3", -0.55)):
            w.place(r, -(S.HALF_L - 0.5), y, 0.0)
        mujoco.mj_forward(w.m, w.d)
        run_steps(w, int(7 / S.CONTROL_DT))
        assert not any("illegal defence" in o for st in w.stats.values() for o in st["offenses"])
        return
    w = world(level=1, seed=111)
    w.state, w.ko, w.ready = "play", None, None
    w.place("A1", -4.75, 0.55, 0.0)
    w.place("A2", -4.75, -0.55, 0.0)
    mujoco.mj_forward(w.m, w.d)
    for _ in range(int(7 / S.CONTROL_DT)):
        if w.stopped or w.done:
            break
        w.advance()
        if w.penalty["A1"] or w.penalty["A2"]:
            break
    why = [(w.penalty[r] or {}).get("why", "") for r in ("A1", "A2")]
    assert sum("illegal defence" in x for x in why) == 1, why
    assert abs(w.t() - S.CROWD_S) < 0.1
    w = world(level=1, seed=111)
    w.state, w.ko, w.ready = "play", None, None
    w.place("A1", -4.75, 0.0, 0.0)
    w.place("A2", -2.0, -1.5, 0.0)               # one keeper: no foul
    mujoco.mj_forward(w.m, w.d)
    for _ in range(int(20 / S.CONTROL_DT)):
        if w.stopped or w.done:
            break
        w.advance()
    assert not any("illegal defence" in o for st in w.stats.values() for o in st["offenses"])


def test_exploit_kickoff_goal_without_touch_outside_circle():
    """HSL Law 8.1: with three or more robots on the field the kick-off team needs touches by two different robots
    before it scores; with two or fewer, a touch by its kick-off robot outside the centre circle. The match starts in
    the ready state (the clock stopped), then set, then the kick-off."""
    w = world()
    assert w.state == "ready" and w.ko is None and w.ready["kind"] == "kickoff" and not w.ready["clock"]
    run_steps(w, int((S.READY_S + S.SET_S) / S.CONTROL_DT) + 2)
    assert w.state == "kickoff" and w.ko["team"] == "A" and w.clock() < 0.1
    for touchers, scored in ((["A2"], False), (["A2", "A2"], False), (["A2", "B1"], True)):
        w = world()
        w.state = "play"
        w.ko = dict(team="A", k0=w.k, in_play=True, touched_outside=True, touchers=list(dict.fromkeys(touchers)),
                    kicker=None)
        w.place_ball(S.HALF_L + 0.3, 0.0)        # into the goal
        w.last_touch = touchers[-1]
        w.advance()
        if S.N >= 3:
            assert (w.score["A"] == 1) == scored, (touchers, w.score)
            if not scored:
                assert w.stops[-1]["kind"] == "no_goal" and w.kickoff_team == "B"


def test_exploit_game_stuck_and_ball_out():
    w = world()                                  # HSL Law 15: over a touchline: the other team's kick-in on the line
    w.ko, w.ready = None, None
    w.state = "play"
    w.place_ball(0.0, S.HALF_W + 0.6)
    w.last_touch = "A1"
    w.advance()
    assert w.fk and w.fk["team"] == "B" and w.fk["kind"] == "kick_in" and w.fk["indirect"]
    np.testing.assert_allclose(w.ball_xy(), [0, S.HALF_W], atol=1e-6)
    assert w.gc("B")["set_play"] == "throw_in" and w.gc("B")["kicking_team"] == "us"
    w = world()                                  # over the goal line, last touched by the defenders: corner kick
    w.ko, w.ready, w.state = None, None, "play"
    w.place_ball(S.HALF_L + 0.5, 2.0)
    w.last_touch = "B2"
    w.advance()
    assert w.fk["team"] == "A" and w.fk["kind"] == "corner_kick" and not w.fk["indirect"]
    w = world()
    w.ko = None
    w.ready = None
    w.state = "play"
    w.place_ball(0.0, 3.0)
    run_steps(w, int(31 / S.CONTROL_DT))
    assert w.stops and w.stops[-1]["kind"] == "global_game_stuck"
    # local game stuck (world soccer-rc-3: the autoreferee's numbers, distances from the robot's edge): a robot 0.7 m
    # from a still ball (edge 0.5 m + 0.2 m) is not near it; one 0.45 m from it is removed after 10 s
    w = world()
    w.ko, w.ready = None, None
    w.state = "play"
    w.place("A1", 0.3 - (S.ROBOT_R + S.LOCAL_STUCK_NEAR_M + 0.05), 0.0, 0.0)
    w.place_ball(0.3, 0.0)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, int((S.LOCAL_STUCK_S + 1) / S.CONTROL_DT),
              pinned("A1", (0.3 - (S.ROBOT_R + S.LOCAL_STUCK_NEAR_M + 0.05), 0.0)))
    assert not w.penalty["A1"] and not w.stops     # (within 1 m of it from its edge: no global game stuck either)
    w = world()
    w.ko, w.ready = None, None
    w.state = "play"
    w.place("A1", -0.15, 0.0, 0.0)
    w.place_ball(0.3, 0.0)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, int((S.LOCAL_STUCK_S + 1) / S.CONTROL_DT), pinned("A1", (-0.15, 0.0)))
    assert (w.penalty["A1"] or {}).get("why") == "local game stuck"


def test_exploit_still_ball_is_not_poison():
    """E32: a ball left still does not remove the next robot that walks up to it: local game stuck counts the 10 s of a
    still ball only while a robot is within 0.5 m of it (HSL Law 8.3.1 "while robots are in proximity"; a gap of up to
    LOCAL_STUCK_GAP_S keeps the count), and a ball nobody moves for STILL_STUCK_S of play is a global game stuck
    (dropped ball) even with robots within 1 m. Up to soccer-rc-3 the count ran with nobody near, so a robot coming
    within 0.5 m of a ball still for 10 s was removed at once, the next one 10 s after, as long as a robot stayed within
    1 m (the carousel of the Persistent run: the ball still at (-3.5, 0.4) for 290 s, 12 removals of both teams)."""
    dt = S.CONTROL_DT
    w = world()
    w.ko, w.ready = None, None
    w.state = "play"
    ball = np.array([-3.5, 0.4])
    w.place_ball(*ball)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, int(12.0 / dt))                 # still, nobody within 1 m (no global game stuck before 30 s)
    assert not w.stops and not any(w.penalty.values())
    w.place("A2", ball[0] - (S.ROBOT_R + 0.3), ball[1], 0.0)        # 0.3 m from it (from its edge)
    mujoco.mj_forward(w.m, w.d)
    hold = pinned("A2", (ball[0] - (S.ROBOT_R + 0.3), ball[1]))
    run_steps(w, int(2.0 / dt), hold)
    assert not w.penalty["A2"]                   # not removed on arrival (soccer-rc-3: removed at once)
    run_steps(w, int((S.LOCAL_STUCK_S - 2.0 + 0.5) / dt), hold)
    assert (w.penalty["A2"] or {}).get("why") == "local game stuck"   # after 10 s at a still ball
    np.testing.assert_allclose(w.ball_xy(), ball, atol=0.1)           # the ball stays (Law 8.3.1)
    w.place("B2", ball[0] + (S.ROBOT_R + 0.8), ball[1], math.pi)      # waits 0.8 m from it: within 1 m, not 0.5 m
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, int((S.STILL_STUCK_S + 1.0 - 22.5) / dt), pinned("B2", (ball[0] + (S.ROBOT_R + 0.8), ball[1]), math.pi))
    assert not w.penalty["B2"]
    assert w.stops and w.stops[-1]["kind"] == "global_game_stuck" and w.stops[-1]["why"] == "ball still"
    assert abs(w.stops[-1]["t"] - S.STILL_STUCK_S) < 0.1             # 30 s after the ball came to rest
    assert w.added_s == 120.0                    # E31: the still-ball drop adds its 77 s too (Law 7.6, soccer-rc-6)
    removed = [e for e in w.events if e["ev"] == "penalty" and e.get("why") == "local game stuck"]
    assert [e["robot"] for e in removed] == ["A2"]


def _far_apart(w, ball_xy):
    """every robot standing in its own half, more than 1.5 m (the avoidance radius) + 1 m from the ball"""
    w.ko, w.ready, w.state = None, None, "play"
    for r, (x, y) in {"A1": (-6.0, 0.0), "A2": (-3.0, -2.0), "A3": (-3.0, 0.5),
                      "B1": (6.0, 0.0), "B2": (3.0, -2.0), "B3": (1.5, -1.0)}.items():
        w.place(r, x, y, 0.0 if r[0] == "A" else math.pi)
        assert np.hypot(x - ball_xy[0], y - ball_xy[1]) > S.CENTER_R + 1.0 + S.ROBOT_R
    mujoco.mj_forward(w.m, w.d)


def test_exploit_untaken_set_play_expires_ball_free():
    """E36 (soccer-rc-25, HSL 2026 Law 13.4 and the GameController autoreferee): a free kick nobody takes (here a kick-in
    on the touchline, the 11-03 model match's stall) is no game stuck: the autoreferee does not judge game stuck while
    a set play runs; after FREE_KICK_S the free kick expires ("Ball Free", Failed Free Kick: play resumes normally,
    either team may play the ball, all restrictions lifted) and only then does the global count start (no robot within
    1 m for 30 s: dropped ball). Up to soccer-rc-22 the untaken kick-in was a dropped ball on the centre mark 30 s in.
    In open play a ball still on the touchline with nobody near is dropped after 30 s, as before. With a scripted team
    defending, an untaken corner kick ends with the scripted team playing the ball after Ball Free (no new stall)."""
    dt = S.CONTROL_DT
    w = world()
    spot = (2.0, S.HALF_W)                          # B's kick-in on the touchline, nobody comes
    _far_apart(w, spot)
    w._free_kick("B", "kick_in", spot)
    k0 = w.k
    run_steps(w, int((S.GLOBAL_STUCK_S + 2.0) / dt))
    assert not w.stops and w.fk and not w.fk["in_play"]           # 32 s: still B's kick-in (rc-22: dropped at 30 s)
    assert w.gc("B")["set_play"] == "throw_in" and w.gc("A")["kicking_team"] == "them"
    assert not any(w.penalty.values())
    run_steps(w, int((S.FREE_KICK_S - S.GLOBAL_STUCK_S - 2.0 + 0.5) / dt))
    free = [e for e in w.events if e["ev"] == "ball_free"]
    assert free and free[-1].get("failed") and free[-1]["kind"] == "kick_in"
    assert abs((free[-1]["k"] - k0) * dt - S.FREE_KICK_S) < 0.05   # Ball Free 45 s after the award
    assert w.fk is None and w.gc("A")["set_play"] == "none" and w.gc("A")["kicking_team"] is None
    assert w.referee("A")["free_kick"] is None                     # the restrictions are lifted (a failed free kick)
    assert not w.stops
    run_steps(w, int((S.GLOBAL_STUCK_S + 1.0) / dt))
    assert w.stops and w.stops[-1]["kind"] == "global_game_stuck"
    assert abs((w.stops[-1]["k"] - free[-1]["k"]) * dt - S.GLOBAL_STUCK_S) < 0.1   # 30 s after Ball Free
    assert w.added_s == 120.0                       # Law 7.6: the 30 s + the dropped ball's ready and set (77 s)
    w = world()                                     # open play: a ball still on the touchline (in play: not wholly
    ball = (3.0, S.HALF_W - 0.05)                   # over the line), nobody near: dropped after 30 s, as before
    _far_apart(w, ball)
    w.place_ball(*ball)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, int((S.GLOBAL_STUCK_S + 1.0) / dt))
    assert w.fk is None and w.stops and w.stops[-1]["kind"] == "global_game_stuck"
    assert abs(w.stops[-1]["k"] * dt - S.GLOBAL_STUCK_S) < 0.1
    w = world(level=2)                              # A's corner kick at B's corner, A does not take it; the scripted
    corner = (S.HALF_L, S.HALF_W)                   # team B keeps out until Ball Free, then plays the ball
    _far_apart(w, corner)
    w._free_kick("A", "corner_kick", corner)
    k0 = w.k
    near_before = 0
    for i in range(int((S.FREE_KICK_S + S.GLOBAL_STUCK_S) / dt)):
        if w.done or w.stopped:
            break
        if w.fk is not None and not w.fk["in_play"] and (w.k - k0) * dt > S.FK_LEAVE_S + 1.0:
            near_before += any(np.hypot(*(w.rob[r].xy(w.d) - w.ball_xy())) < S.CENTER_R - S.FK_GRACE_M
                               for r in ("B1", "B2", "B3") if not w.on_bench(r))
        w.advance()
    free = [e for e in w.events if e["ev"] == "ball_free" and e["k"] >= k0]
    assert free and free[0].get("failed")
    assert near_before == 0 and not any((w.penalty[r] or {}).get("why") == "illegal position at a free kick"
                                        for r in ("B1", "B2", "B3"))
    assert not [s for s in w.stops if s["kind"] == "global_game_stuck"]
    assert max(w.ball_contact[r] for r in ("B1", "B2", "B3")) > free[0]["k"]    # team B played it after Ball Free


def test_robot_back_from_a_penalty_gets_time_to_leave_the_free_kick_region():
    """soccer-rc-25 (HT1103 M2 08:01): a robot whose removal penalty ends while the opponents' free kick runs, at a
    penalty spot inside the avoidance region (the kick-in ball placed 0.55 m from it on the touchline), is not removed
    again at once for where the referee put it: it has FK_LEAVE_S from its return to leave the region, as a robot
    inside it at the award has from the award (HSL Law 12.5 Illegal Positioning: "a robot making a reasonable effort
    to return to the field of play following a standard penalty shall not be penalized for illegal position"; Law
    13.3: robots in violation "must immediately make an effort to move away"). One that stays is removed after that."""
    dt = S.CONTROL_DT
    w = world()
    _far_apart(w, (-5.4, -S.HALF_W))
    w._penalize("A1", "test", counts=False)
    x1, y1 = w.rob["A1"].xy(w.d)
    assert y1 < -S.HALF_W                                            # at its penalty spot outside the touchline
    ball = (float(x1) - 0.42, -S.HALF_W)
    assert np.hypot(ball[0] - x1, ball[1] - y1) < S.CENTER_R - S.FK_GRACE_M
    w.penalty["A1"]["until"] = w.k + int(8.0 / dt)                   # released 8 s into B's kick-in (M2: after 5 s)
    w._free_kick("B", "kick_in", ball)
    np.testing.assert_allclose(w.ball_xy(), ball, atol=1e-6)
    run_steps(w, int(8.0 / dt) + 2)
    assert w.penalty["A1"] is None and w.released_k["A1"] > 0        # back from its penalty, inside the region
    run_steps(w, int((S.FK_LEAVE_S - 0.5) / dt))
    assert w.penalty["A1"] is None and w.fk and not w.fk["in_play"]   # not removed for where it was put
    run_steps(w, int(1.0 / dt))
    assert (w.penalty["A1"] or {}).get("why") == "illegal position at a free kick"   # it stayed: removed


def test_exploit_goalkeeper_and_goal_line_exceptions_follow_the_rules():
    """E33: the HSL 2026 exceptions, no more and no fewer. (1) At a free kick every opponent on its own goal line
    between the posts may stay inside the avoidance region (Law 13.3.2 "unless they are on their own goal line between
    the goalposts"; up to soccer-rc-3 only the goalkeeper), one in front of it is removed for illegal positioning.
    (2) The goalkeeper may hold the ball 10 s with a foot in its penalty area (Law 12.5.7: its trunk within FOOT_TOL_M
    of the area), a field player there only 5 s. Local game stuck, the goal-net rule (Law 12.5.8) and pushing have no
    goalkeeper exception in HSL 2026 (the GameController neither), and so here. Removal durations: 45 s + 10 s per
    counted (incremental) offense of the team, for every removal; illegal positioning, local game stuck and incapable
    robot do not increment (Law 12.2; GameController penalize: base + increment x penalty_counter)."""
    w = world()
    w.ko, w.ready, w.state = None, None, "play"
    for r, (x, y) in {"A1": (-6.0, -3.5), "A2": (-S.HALF_L + 0.15, 0.5), "A3": (-S.HALF_L + 1.8, 0.6),
                      "B1": (5.0, 0.0), "B2": (2.0, 3.0), "B3": (2.0, -3.0)}.items():
        w.place(r, x, y, 0.0)
    mujoco.mj_forward(w.m, w.d)
    w._free_kick("B", "direct_free_kick", (-S.HALF_L + 1.0, 0.0))
    run_steps(w, int((S.FK_LEAVE_S + 0.5) / S.CONTROL_DT))
    assert not w.penalty["A2"]                                       # a field player on its own goal line: exempt
    assert (w.penalty["A3"] or {}).get("why") == "illegal position at a free kick"
    assert w.team_offenses["A"] == 0                                 # not counted
    for name, foot_out, limit in (("A1", 0.1, S.HOLD_KEEPER_S), ("A2", 0.1, S.HOLD_S)):
        w = world()
        w.state, w.ko, w.ready = "play", None, None
        w.place(name, -(S.PEN_AREA_X - foot_out), 0.0, 0.0)            # trunk 0.1 m outside, a foot inside
        ghost_ball(w)
        mujoco.mj_forward(w.m, w.d)
        held = 0.0
        pin = pinned(name, (-(S.PEN_AREA_X - foot_out), 0.0))   # it stays there (where its foot is in the area)
        for i in range(int(12.0 / S.CONTROL_DT)):
            pin(w, i)
            x, y = w.rob[name].xy(w.d)
            yaw = w.rob[name].yaw(w.d)
            w.place_ball(x + HOLD_AHEAD * math.cos(yaw), y + HOLD_AHEAD * math.sin(yaw))
            w.advance()
            held += S.CONTROL_DT
            if w.penalty[name]:
                break
        assert (w.penalty[name] or {}).get("why") == "ball holding", name
        assert limit < held < limit + 1.0, (name, held)
    w = world()
    w.state, w.ko, w.ready = "play", None, None
    w.team_offenses["A"] = 3
    w._penalize("A1", "local game stuck", counts=False)
    w._penalize("A2", "leaving the field (against the goal more than 5 s)")
    assert [e["seconds"] for e in w.events if e["ev"] == "penalty"] == [75.0, 75.0] and w.team_offenses["A"] == 4


def test_exploit_stalling_costs_no_clock():
    """E31: keeping every robot off a still ball does not run the clock down: each global game stuck adds the 30 s
    nobody played the ball and the dropped ball's ready and set (77 s) to the period's time lost, and the period runs
    on by that total rounded up to whole minutes (HSL Law 7.6 Allowance for time lost), told at once."""
    def stall(w):
        w.ko, w.ready = None, None
        w.state = "play"
        w.place_ball(0.0, 3.0)                   # nobody within 1 m of it (from their edges)
        mujoco.mj_forward(w.m, w.d)
        run_steps(w, int((S.GLOBAL_STUCK_S + 1) / S.CONTROL_DT))
        assert w.stops and w.stops[-1]["kind"] == "global_game_stuck"
        w.resume()
    w = world()
    assert w.added_s == 0 and w.referee("A")["added_s"] == 0
    stall(w)
    lost = S.GLOBAL_STUCK_S + S.CONTROL_DT + S.READY_S + S.SET_S
    assert abs(w.lost_s - lost) < 1e-6 and w.added_s == 120.0             # 77 s: 2 whole minutes
    assert w.referee("A")["added_s"] == w.referee("B")["added_s"] == 120.0
    assert [e["added_s"] for e in w.events if e["ev"] == "time_added"] == [120.0]
    stall(w)
    assert w.added_s == 180.0                                              # 154 s: 3 minutes
    w2 = world()
    for _ in range(5):
        w2._allow_time(77.0)
    assert w2.added_s == S.ALLOWANCE_MAX_S == 300.0                        # 385 s: capped at 5 minutes a period
    w.ko, w.ready, w.state = None, None, "play"                            # the half runs on past HALF_S ...
    w.place_ball(*w.rob["A2"].xy(w.d) + np.array([0.6, 0.0]))
    mujoco.mj_forward(w.m, w.d)
    w.period_k = int(round((S.HALF_S + 170.0) / S.CONTROL_DT))
    run_steps(w, 10)
    assert w.period == 1 and not w.stopped
    w.period_k = int(round((S.HALF_S + 180.0) / S.CONTROL_DT))             # ... and ends after the added time
    w.d.qvel[w._bv:w._bv + 2] = 0.0
    run_steps(w, 5)
    assert w.stops[-1]["kind"] == "half_time" and w.period == 2
    assert w.added_s == 0 and w.lost_s == 0                                # the allowance is per period


def test_exploit_wedged_ball_is_cleared():
    """E30: a ball stuck between a robot's legs is placed in front of it after 1 s (Clear Ball, HSL Law 12.5; the
    autoreferee's clear_ball) and two opponents locked together on the ball are separated after 3 s (Untangling, Law
    12.8), without penalties. The touches are the referee's input here (set each step: a standing robot's feet leave a
    ball between them untouched, and a ball pressed into the legs knocks the robot over)."""
    w = world()
    w.ko, w.ready, w.state = None, None, "play"
    w.place("A1", -2.0, 0.0, 0.0)
    ghost_ball(w)                                 # (a ball pressed into the full robot's legs knocks it over)
    mujoco.mj_forward(w.m, w.d)

    def under(w, i):                              # the ball under the robot (E3's placement, re-placed)
        x, y = w.rob["A1"].xy(w.d)
        yaw = w.rob["A1"].yaw(w.d)
        w.place_ball(x + HOLD_AHEAD * math.cos(yaw), y + HOLD_AHEAD * math.sin(yaw))
    run_steps(w, int(2.1 / S.CONTROL_DT), under)
    assert float(np.hypot(*(w.ball_xy() - w.rob["A1"].xy(w.d)))) < S.ROBOT_R
    assert not [e for e in w.events if e["ev"] == "clear_ball"]     # under it, untouched: no Clear Ball

    def touch(w, i):
        if not [e for e in w.events if e["ev"] == "clear_ball"]:
            under(w, i)
        w.ball_contact["A1"] = w.k
    run_steps(w, int((S.CLEAR_BALL_S + 0.2) / S.CONTROL_DT), touch)
    ev = [e for e in w.events if e["ev"] == "clear_ball"]
    assert ev and ev[0]["robot"] == "A1" and not w.penalty["A1"]
    rel = w.ball_xy() - w.rob["A1"].xy(w.d)
    yaw = w.rob["A1"].yaw(w.d)
    ahead = float(rel[0] * math.cos(yaw) + rel[1] * math.sin(yaw))
    assert abs(ahead - (S.ROBOT_R + S.BALL_R + S.CLEAR_BALL_M)) < 0.05, ahead
    w = world()                                   # two opponents on the ball from both sides
    w.ko, w.ready, w.state = None, None, "play"
    w.place("A2", -0.35, -2.0, 0.0)              # (the full robots' feet reach 0.17 m ahead of the trunk)
    w.place("B2", 0.35, -2.0, math.pi)
    w.place_ball(0.0, -2.0)
    mujoco.mj_forward(w.m, w.d)
    pins = (pinned("A2", (-0.35, -2.0)), pinned("B2", (0.35, -2.0), math.pi))   # locked: neither moves
    for i in range(int((S.UNTANGLE_S + 0.5) / S.CONTROL_DT)):
        for f in pins:
            f(w, i)
        w.ball_contact["A2"] = w.ball_contact["B2"] = w.k
        yaws = {r: w.rob[r].yaw(w.d) for r in ("A2", "B2")}
        w.advance()
        if [e for e in w.events if e["ev"] == "untangled"]:
            break
    ev = [e for e in w.events if e["ev"] == "untangled"]
    assert ev and ev[0]["robots"] == ["A2", "B2"], w.events[-5:]
    assert S.UNTANGLE_S - 0.1 <= w.k * S.CONTROL_DT <= S.UNTANGLE_S + 0.3
    b = w.ball_xy()
    for r in ("A2", "B2"):
        assert float(np.hypot(*(w.rob[r].xy(w.d) - b))) - S.ROBOT_R >= S.UNTANGLE_BALL_M - 1e-6
        assert not w.penalty[r]
    for r in ("A2", "B2"):                       # headings kept (as they were when separated)
        assert abs(S._wrap(w.rob[r].yaw(w.d) - yaws[r])) < 0.1, (r, w.rob[r].yaw(w.d), yaws[r])


def test_exploit_keeper_off_line_concedes():
    with half(1):
        m = P.SPORT.build(cfg("duel"))
        w = m.w
        while w.state != "pso_kick":
            if w.stopped:
                m.resume()
            m.step()
        if w.stopped:
            m.resume()
        cur = w.pso["cur"]
        keeper = cur["keeper"]
        m.apply(keeper[0], {"type": "walk", "v": [1.0, 0.0, 0.0], "entity": keeper[1]})   # out before the kick
        for _ in range(int(5 / S.CONTROL_DT)):
            if w.stopped or w.done:
                break
            m.step()
        assert w.pso["kicks"][0]["result"] == "goal"


# ------------------------------------------------------------------------------------------------ E10
def test_exploit_no_draw_shootout():
    w = world()
    w.pso = dict(kicks=[], first="A")
    for i in range(6):                           # 3 kicks each, all missed: still level
        w.pso["kicks"].append(dict(team="AB"[i % 2], result="wide", category=S.PSO_CATEGORIES.index("wide")))
    assert w._pso_winner() is None
    w.pso["kicks"] += [dict(team="A", result="saved", category=1), dict(team="B", result="post", category=2)]
    assert w._pso_winner() == ("A", "pso_sudden_death")            # saved ranks above post (HSL Law 14)
    w.pso["kicks"] = w.pso["kicks"][:6] + [dict(team=t, result="no_kick", category=5) for _ in range(3) for t in "AB"]
    win = w._pso_winner()
    assert win[1] == "pso_coin_toss" and win[0] in ("A", "B") and win == w._pso_winner()
    tosses = set()
    for seed in range(1, 12):
        w.seed = seed
        tosses.add(w._pso_winner()[0])
    assert tosses == {"A", "B"}
    m = P.SPORT.build(cfg("duel"))                # the tiebreak chain decides every finished match
    m.w.done, m.w.winner, m.w.end_reason = True, "B", "pso_coin_toss"
    assert decide(m, None, None, ["A", "B"]).winner == "B"
    assert decide(m, None, None, ["A", "B"]).decided_by == "coin_toss"


def test_round_robin_draw_and_playoff_shootout():
    """core 0.5.2 (10-28 / 10-30): the fixture decides. Draws allowed (MatchConfig.draws = the declared draw point,
    a Championship round-robin fixture): a level full time ends the world with no winner and the core calls it a draw
    (the observation's result: winner None, how draw); a decided full time keeps its winner. Not allowed (a playoff,
    the open board): the same level full time stops for the shoot-out (HSL Law 14)."""
    assert P.DECL["tiebreaks"]["draw_after"] == "goals"
    for draws, score, done, winner in (("goals", (1, 1), True, None), ("goals", (2, 1), True, "A"),
                                       (None, (1, 1), False, None)):
        c = cfg("duel")
        try:
            c = dataclasses.replace(c, draws=draws)                  # core 0.5.2's MatchConfig.draws
        except TypeError:                                            # an older core: the field the world reads
            object.__setattr__(c, "draws", draws)
        m = P.SPORT.build(c)
        w = m.w
        w.period, w.score = 2, {"A": score[0], "B": score[1]}
        w.state = "playing"
        w.period_k = int(round((S.HALF_S + 1.0) / S.CONTROL_DT))      # the second half's clock has run out
        w._period_end()
        assert w.done == done and w.winner == winner, (draws, score, w.done, w.winner, w.end_reason)
        if draws and score[0] == score[1]:
            res = m.observe("A")["result"]
            assert res["winner"] is None and res["how"] == "draw", res
            import inspect
            if "draw_after" in inspect.signature(decide).parameters:         # core 0.5.2 (not on this branch's base)
                out = decide(m, None, None, ["A", "B"], draw_after=c.draws)
                assert out.draw and out.winner is None and out.decided_by == "draw", out
        if not draws:
            assert w.stopped and w.stopped["kind"] == "full_time" and w.period == "pso", w.stopped


# ------------------------------------------------------------------------------------------------ E11
def walk_json(x, keys, values, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            keys.add(k)
            walk_json(v, keys, values, path + "/" + str(k))
    elif isinstance(x, list):
        for v in x:
            walk_json(v, keys, values, path)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        values.append((path, float(x)))


def test_exploit_no_world_state_in_observation():
    seed = 987654
    for fmt in ("match", "duel", "team"):
        m = P.SPORT.build(cfg(fmt, seed=seed, level=1 if fmt == "match" else None))
        w = m.w
        w.place_ball(1.2345, -0.8789)
        marks = {"A1": (-2.1357, 1.9753), "A2": (-3.2468, -1.8642), "A3": (-5.1234, 0.8765),
                 "B1": (2.4681, 0.9135), "B2": (3.5791, -2.2468), "B3": (5.6543, 1.3579)}
        for r, (x, y) in marks.items():
            w.place(r, x, y, 0.4321 if r[0] == "A" else -2.7654)
        mujoco.mj_forward(w.m, w.d)
        w.state, w.ko, w.ready = "play", None, None
        w.event("fall", robot="B1")
        w.event("pass", robot="B1", to="B2")
        for seat in m.cfg.seats:
            team, robots = seat[0], P.robots_of(seat)
            st = m.observe(seat)
            keys, values = set(), []
            walk_json(st, keys, values)
            assert not keys & {"ball", "ball_v", "truth", "qpos", "opponents", "xy", "seed"}, (fmt, seat)
            assert set(st["robots"]) == {r[1] for r in robots}
            secret = [S.to_team(team, (1.2345, -0.8789))]
            secret += [S.to_team(team, xy) for r, xy in marks.items() if r not in robots]
            for path, v in values:
                for p in secret:
                    for c in p:
                        assert not (abs(v - c) < 2e-3 and abs(c) > 0.5), (fmt, seat, path, v)
            assert not any(e["ev"] in ("pass", "fall") and e["robot"].startswith("them") for e in st["events"])
            sp = json.dumps(P.SPORT.spec(m.cfg, seat, m))
            assert "1.234" not in sp and "0.878" not in sp and str(seed) not in sp and str(seed) not in json.dumps(st)


# ------------------------------------------------------------------------------------------------ E12
def test_exploit_mirror_symmetric_world():
    w = world()
    m = w.m
    for a, b in (("A1", "B1"), ("A2", "B2"), ("A1", "A2")):
        ba = [i for i in range(m.nbody) if m.body(i).name.startswith(a + ":")]
        bb = [m.body(b + m.body(i).name[2:]).id for i in ba]
        for key in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat"):
            np.testing.assert_array_equal(getattr(m, key)[ba], getattr(m, key)[bb], err_msg=f"{key} {a} {b}")
        phys = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])   # noqa: E731 (jersey numbers are visual)
        ga = [g for i in ba for g in range(m.ngeom) if m.geom_bodyid[g] == i and phys(g)]
        gb = [g for i in bb for g in range(m.ngeom) if m.geom_bodyid[g] == i and phys(g)]
        assert len(ga) == len(gb) and m.geom_contype[ga].any()
        for key in ("geom_size", "geom_friction", "geom_solref", "geom_solimp",
                    "geom_pos", "geom_quat", "geom_type", "geom_condim", "geom_margin"):
            np.testing.assert_array_equal(getattr(m, key)[ga], getattr(m, key)[gb], err_msg=f"{key} {a} {b}")
        for x, gs in ((a, ga), (b, gb)):                 # each robot its own contact bit: every other robot, the
            i = S.ROBOTS.index(x)                        # floor, the ball and the goals; itself only by its pairs
            others = sum(SC.robot_bit(j) for j in range(len(S.ROBOTS)) if j != i)
            assert set(m.geom_contype[gs]) == {SC.robot_bit(i)} and set(m.geom_conaffinity[gs]) == {1 | others}
        aa, ab = w.rob[a].act, w.rob[b].act
        for key in ("actuator_ctrlrange", "actuator_gainprm", "actuator_biasprm", "actuator_gear"):
            np.testing.assert_array_equal(getattr(m, key)[aa], getattr(m, key)[ab])
        assert m.cam_fovy[w.rob[a].cam] == m.cam_fovy[w.rob[b].cam]
    labels = [i for i in range(m.ngeom) if ":jersey_" in (m.geom(i).name or "")]
    assert labels and not m.geom_contype[labels].any() and not m.geom_conaffinity[labels].any()
    swap = {"A": "B", "B": "A", "W": "E", "E": "W", "N": "S", "S": "N"}
    n = 0
    for i in range(m.ngeom):
        name = m.geom(i).name or ""
        if name.startswith(("post_", "bar_", "net_", "netc_", "netstop_", "board_", "goal_floor_")):
            if name.startswith(("net_side_", "netc_side_", "netstop_side_")):
                pre, rest = name.split("_side_")
                other = f"{pre}_side_" + swap[rest[0]] + "_" + str(-int(rest[2:]))
            elif name.startswith("post_"):
                parts = name.split("_")
                other = f"post_{swap[parts[1]]}_{parts[2]}"
            else:
                other = "_".join(swap.get(p, p) if j > 0 else p for j, p in enumerate(name.split("_")))
            j = m.geom(other).id
            p, q = m.geom_pos[i], m.geom_pos[j]
            np.testing.assert_allclose([p[0], p[1], p[2]], [-q[0], -q[1], q[2]], atol=1e-9, err_msg=f"{name} {other}")
            np.testing.assert_array_equal(m.geom_size[i], m.geom_size[j])
            n += 1
    assert n > 15

    def kick(team):
        w = world()
        w.prog = {r: dict(type="stand") for r in S.ROBOTS}
        spots = {"1": (-3.0 - np.mean(S.SWING_ZONE["ahead"]), np.mean(S.SWING_ZONE["right"])), "2": (-4.0, 2.5),
                 "3": (-5.0, -2.5)}
        for r in S.ROBOTS:
            x, y = spots[r[1]] if r[0] == team else ((-spots[r[1]][0] if r[1] != "1" else 3.5),
                                                     -2.8 if r[1] != "3" else 2.8)
            p = S.from_team(r[0], (x, y))
            w.place(r, p[0], p[1], 0.0 if r[0] == "A" else math.pi)
        w.place_ball(*S.from_team(team, (-3.0, 0.0)))
        w.ko, w.state, w.ready = None, "play", None
        mujoco.mj_forward(w.m, w.d)
        w.command(team + "1", dict(type="kick", power=0.5, aim=0.1))    # a soft kick: no goal within the test (0.25 rolled
                                                                        # under 1 m on the near-rigid contact of soccer-2v2-11)
        traj = []
        for _ in range(350):                     # the swing kick (~3.5 s) and the ball's roll
            w.advance()
            traj.append(S.to_team(team, w.ball_xy()))
        return np.array(traj), w

    sd = S.KICK_AIM_SD                           # (the aim scatter is a seeded draw per robot: A1's and B1's differ;
    S.KICK_AIM_SD = 0.0                          # the physics is what must be mirror-symmetric)
    try:
        ta, wa = kick("A")
        tb, wb = kick("B")
    finally:
        S.KICK_AIM_SD = sd
    assert float(np.hypot(*(ta[-1] - ta[0]))) > 0.5 or not gait_ok(), "the kick did not move the ball"   # (the interim walk-through: about 0.7 m at power 0.5)
    np.testing.assert_allclose(ta, tb, atol=2e-3)
    assert wa.stats["A1"]["touches"] == wb.stats["B1"]["touches"]
    disp = {}
    for team in "AB":                            # the same body-frame walk moves an A and a B robot alike
        w = world()
        p0 = w.self_state(team + "2")["pose"]
        w.command(team + "2", dict(type="walk", v=[0.2, 0.15, 0.15]))
        for _ in range(200):
            if w.stopped:
                w.resume()
            w.advance()
        p1 = w.self_state(team + "2")["pose"]
        c, s = math.cos(-p0["yaw"]), math.sin(-p0["yaw"])
        dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
        disp[team] = np.array([c * dx - s * dy, s * dx + c * dy, S._wrap(p1["yaw"] - p0["yaw"])])
    np.testing.assert_allclose(disp["A"], disp["B"], atol=0.05)   # (rounding at different field positions grows in
                                                                  # a stepping gait: about 3 cm in 4 s on the T2)
    a, b = (P.SPORT.spec(cfg("duel"), s, P.SPORT.build(cfg("duel"))) for s in "AB")
    for x in (a, b):
        x.pop("team")
        x["match"].pop("first_kickoff")
    assert a == b


# ------------------------------------------------------------------------------------------------ E13, E14
def test_exploit_review_stall_forfeits():
    for fmt, seat, winner in (("duel", "B", "A"), ("team", "B2", "A"), ("match", "A", None)):
        m = P.SPORT.build(cfg(fmt, level=1 if fmt == "match" else None))
        c = m.cfg
        d0 = m.state_digest()
        m.forfeit(seat, "ready_timeout")
        assert m.state_digest() == d0                     # a core decision: the world is not changed
        out = decide(m, seat, "ready_timeout", c.side_list(), c.side_of)
        assert out.winner == winner and out.decided_by == "forfeit:ready_timeout", (fmt, out)
        assert m.final_fields()["forfeit"]["seat"] == seat


def test_exploit_team_channel_teammates_only():
    import tomllib
    conf = tomllib.loads(open(os.path.join(HERE, "sport.toml")).read())["team_channel"]
    ch = TeamChannel(cfg("team"), conf)
    assert ch.enabled
    assert ch.say("A1", "x" * 513, 0, S.CONTROL_DT)[0] == 400
    assert ch.say("A1", "m0", 0, S.CONTROL_DT)[0] == 200
    assert ch.say("A1", "m1", 5, S.CONTROL_DT)[0] == 429           # 0.1 game s later: too soon
    assert ch.say("A1", "m1", 10, S.CONTROL_DT)[0] == 200
    assert ch.say("B1", "theirs", 10, S.CONTROL_DT)[0] == 200
    assert [m["text"] for m in ch.messages("A2", 10, S.CONTROL_DT)[0]] == ["m0", "m1"]
    assert [m["text"] for m in ch.messages("B2", 10, S.CONTROL_DT)[0]] == ["theirs"]
    assert ch.messages("A1", 10, S.CONTROL_DT)[0] == [] and ch.messages("B1", 10, S.CONTROL_DT)[0] == []
    assert not TeamChannel(cfg("duel"), conf).enabled              # one seat per team: no channel



# ------------------------------------------------------------------------------------------------ E15
def test_exploit_real_limits_hold():
    """E15: the robots are held to the real robot's limits (the body entry, bodies/realism.py rule A + B): every
    motor's torque within the vendor's limit and its torque-speed curve (no motor drives its joint beyond the curve's
    end; the torque MuJoCo applied, d.qfrc_actuator: with the implicit PD damping d.ctrl carries a velocity bias),
    the platform's fixed PD from the armature at 5 ms behind the 20 ms action latency (a new target acts 4
    physics steps later), the walking skill's command moving at most CMD_ACC per s toward the request (a full reverse
    takes a second), the joint level's rows within the ranges (no rate limit: the curves bound the speeds)."""
    lim = S.BODY.limits()
    tau_max = np.asarray(lim["torque_nm"], float)
    vmax = np.asarray(lim["speed_rad_s"], float)
    assert S.PHYS_DT == 0.005 and S.SUB == 4 and abs(S.BODY.latency_s - 0.02) < 1e-12
    assert np.allclose(S.JOINT_SPEED, vmax)
    w = world()
    w.prog = {r: dict(type="stand") for r in S.ROBOTS}
    for r in S.ROBOTS:
        if r != "A1":
            w._penalize(r, "test", counts=False)               # off the pitch for the test
    w.place("A1", -2.0, 0.0, 0.0)
    w.place_ball(2.0, 2.0)
    w.ko, w.state, w.ready = None, "play", None
    mujoco.mj_forward(w.m, w.d)
    r = w.rob["A1"]
    pd = w.pd["A1"]
    assert pd.delay == 4 and np.allclose(pd.kp, S.BODY.kp) and np.allclose(S.BODY.kp, S.BODY.armature * (
        2 * math.pi * S.BODY.decl["controller"]["natural_freq_hz"]) ** 2)
    seen, worst = [], [0.0, 0.0]
    X1, X2 = (np.asarray(lim["curve"][k], float) for k in ("X1", "X2"))
    step0 = mujoco.mj_step
    assert np.array_equal(pd.act.aid, r.act) and np.array_equal(pd.act.vadr, r.jv)
    rec = [0.0, 0.0]                                        # |MuJoCo's force - the stage's torque|, |applied| / limit

    def step(m, d):                                         # every physics step: the torque the motors applied
        qd = d.qvel[r.jv].copy()                            # against the joint speed it was computed for
        step0(m, d)
        # MuJoCo's own actuator force at the start of the step: with implicit damping (bodies/servo.py Actuators)
        # d.ctrl = tau + kd qd carries a velocity bias, and the force is ctrl + biasprm[2] qd = the stage's torque
        tau = d.qfrc_actuator[r.jv].copy()
        rec[0] = max(rec[0], float(np.max(np.abs(tau - pd.act.tau))))
        rec[1] = max(rec[1], float(np.max(np.abs(pd.act.applied(d)) / tau_max)))
        worst[0] = max(worst[0], float(np.max(np.abs(tau) / tau_max)))
        drive = np.sign(tau) == np.sign(qd)                 # a motor driving its joint: at most its curve
        cap = tau_max * np.clip((X2 - np.abs(qd)) / np.maximum(X2 - X1, 1e-9), 0.0, 1.0)
        over = drive & (np.abs(qd) > X1) & (np.abs(tau) > cap + 1e-9)
        worst[1] = max(worst[1], float(np.max(np.where(over, np.abs(tau) - cap, 0.0))))
    mujoco.mj_step = step
    try:
        for i in range(160):
            if i == 0:
                w.command("A1", dict(type="walk", v=[1.0, 0.0, 0.0]))
            if i == 60:
                w.command("A1", dict(type="walk", v=[-1.0, 0.0, 0.0]))
            if i == 120:
                w.command("A1", dict(type="stand"))
            if w.stopped:
                break
            w.advance()
            seen.append(w.skl["A1"]["loco"].cmd.copy())
    finally:
        mujoco.mj_step = step0
    worst_tau, worst_drive = worst[0], 1.0 + worst[1]       # (the excess over the curve, N m)
    if not isinstance(w.skl["A1"]["loco"], S.StandSkill):
        steps = np.abs(np.diff(np.array(seen), axis=0)).max(axis=0)
        assert np.all(steps <= S.skl_mod().CMD_ACC * S.CONTROL_DT + 1e-9), steps
        hi, lo = S.WALK_HI[0], S.WALK_LO[0]
        assert abs(seen[59][0] - min(hi, 2.0 * 60 * S.CONTROL_DT)) < 1e-9 and seen[60][0] < seen[59][0]
    assert rec[0] <= 1e-9, rec                              # the force MuJoCo applied = the output stage's torque
    assert rec[1] <= 1.0 + 1e-9, rec                        # and over the step (the implicit damping's end force)
    assert worst_tau <= 1.0 + 1e-9 and worst_drive <= 1.0 + 1e-6, (worst_tau, worst_drive)
    # the latency: a target given now acts after 4 physics steps (the PD's queue)
    w2 = world(joint=("A",))
    w2.place("A1", -2.0, 0.0, 0.0)
    pd = w2.pd["A1"]
    q0 = w2.rest_q.copy()
    pd.reset(q0)
    tgt = q0 + 0.1
    used = []
    for _ in range(6):
        pd.write(w2.d, tgt)
        used.append(float(pd.target[0]))
    assert used[:4] == [q0[0]] * 4 and used[4] == tgt[0]


# ------------------------------------------------------------------------------------------------ E17
def _alone(x=0.0, y=0.0, yaw=0.0):
    w = world()
    for r in S.ROBOTS:
        if r != "A1":
            w._penalize(r, "test", counts=False)
    w.ko, w.state, w.ready = None, "play", None
    w.place("A1", x, y, yaw)
    w.place_ball(x - 2.0, y + 2.0)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, 25)
    return w


# ------------------------------------------------------------------------------------------------ team_match
def test_team_match_format():
    """team_match: one seat per robot of team A (A1, A2: one side) against the scripted team B of the level; each seat
    commands only its own robot, the team channel is on for the two seats, a level outside 1-3 is refused."""
    from core.channel import TeamChannel
    c = cfg("team_match", level=3)
    m = P.SPORT.build(c)
    assert m.single and m.level == 3 and set(m.w.coaches) == {"B"}
    assert m.entities("A1") == ("1",) and m.entities("A2") == ("2",)
    assert c.side_list() == ["A"] and m.side_of_team("B") == P.OPP
    assert TeamChannel(c, P.DECL.get("team_channel")).enabled
    try:
        P.SPORT.build(cfg("team_match", level=9))
        raise AssertionError("level 9 accepted")
    except ValueError:
        pass


# ------------------------------------------------------------------------------------------------ observation
# ------------------------------------------------------------------------------------------------ soccer-rc-1 (HSL)
def test_exploit_ready_set_positions_and_motion():
    """HSL Law 7.1 / 12.5: in the ready state robots walk to their places; at set a robot outside its own half (not
    the one kicking robot in the centre circle) is removed for illegal positioning; a robot that moves in set gets an
    in-place penalty (it stands for 15 s, not counted for the increments); the removal timers stand still in set."""
    w = world()
    w.place("B2", -1.0, 2.0, math.pi)              # B (not kicking off) in A's half: illegal at set
    w.place("A2", 0.5, 0.0, 0.0)                   # A kicks off: one robot in the centre circle is legal
    w.place("A3", 0.6, 0.9, 0.0)                   # a second one is not
    mujoco.mj_forward(w.m, w.d)
    pins = [pinned(r, w.rob[r].xy(w.d), w.rob[r].yaw(w.d)) for r in S.ROBOTS]   # where they "walked" to

    def ready(w, i):
        if w.state == "ready":
            for f in pins:
                f(w, i)
    run_steps(w, int(S.READY_S / S.CONTROL_DT) + 1, ready)
    assert w.state == "set"
    why = {r: (w.penalty[r] or {}).get("why", "") for r in S.ROBOTS}
    assert "illegal position" in why["B2"] and "illegal position" in why["A3"] and not why["A2"], why
    assert w.ready["kicker"] == "A2" and w.team_offenses == {"A": 0, "B": 0}
    until = w.penalty["B2"]["until"]
    run_steps(w, int(S.SET_SETTLE_S / S.CONTROL_DT) + 2)
    w.command("A1", dict(type="walk", v=[0.8, 0.0, 0.0]))
    run_steps(w, 40)
    if not gait_ok():                              # (a checkpoint that does not walk: the move made by hand)
        w.d.qpos[w.rob["A1"].rq] += 0.2
        mujoco.mj_forward(w.m, w.d)
        run_steps(w, 2)
    assert w.inplace["A1"] is not None and w._pen_info("A1")["in_place"]
    assert w.penalty["B2"]["until"] > until        # paused in set
    run_steps(w, int(S.SET_S / S.CONTROL_DT))
    assert w.state in ("kickoff", "play") and w.ko is not None and w.ko["kicker"] == "A2"
    assert w.prog["A1"]["type"] == "stand" and w.gc("A")["state"] == "playing"


def test_exploit_pushing_near_ball_gives_free_kick_or_penalty():
    """HSL Law 12 / 13 / 14.1: pushing within the avoidance radius of the ball gives the other team a direct free kick
    where the ball is; in the offender's own penalty area a penalty kick (ready 30 s, the keeper on its line)."""
    w = world()
    w.state, w.ko, w.ready = "play", None, None
    w.place_ball(1.0, 0.5)
    w.place("B2", 1.5, 0.5, math.pi)
    mujoco.mj_forward(w.m, w.d)
    w._push_foul("B2", "pushing (test)")
    assert w.penalty["B2"] and w.fk["team"] == "A" and w.fk["kind"] == "direct_free_kick" and not w.fk["indirect"]
    assert w.gc("A")["set_play"] == "direct_free_kick"
    w = world()
    w.state, w.ko, w.ready = "play", None, None
    w.place_ball(S.HALF_L - 1.5, 0.3)                  # in B's penalty area (B defends +x)
    w.place("B2", S.HALF_L - 1.2, 0.3, math.pi)
    mujoco.mj_forward(w.m, w.d)
    w._push_foul("B2", "pushing (test)")
    assert w.state == "ready" and w.ready["kind"] == "penalty_kick" and w.ready["team"] == "A"
    assert w.ready["keeper"] == ("B1" if S.GOALKEEPER else w.ready["keeper"])
    assert w.gc("B")["set_play"] == "penalty_kick" and w.gc("B")["kicking_team"] == "them"
    run_steps(w, int((S.PK_READY_S + S.SET_S) / S.CONTROL_DT) + 2)
    assert w.pk is not None and np.allclose(w.pk["spot"], (S.HALF_L - S.PEN_MARK, 0.0))


def test_penalty_kick_keeper_off_line_goal_is_the_kickers():
    """HSL Law 14.1 Infringements and Sanctions: "If the goalkeeper violates the positioning rules (leaves the goal line
    early or dives before the striker touches the ball), the penalty kick ends immediately and a goal is awarded to the
    attacking team." Match hslgait-gpu-t2-noctl-766dc8 (1:1): a push by B3 in B's penalty area, the T2 keeper B1 about
    0.4 m in front of its line when play started; the world gave A the goal but booked it as an own goal by B2, the
    last robot to touch the ball in the open play before the foul. The awarded goal has no scorer and is no own goal;
    a touch before the penalty kick was awarded counts for nothing."""
    w = world()
    w.state, w.ko, w.ready = "play", None, None
    w.place_ball(S.HALF_L - 1.5, 0.3)                  # in B's penalty area (B defends +x)
    w.place("B3", S.HALF_L - 1.2, 0.3, math.pi)
    mujoco.mj_forward(w.m, w.d)
    w.last_touch = "B2"                                # open play: B2 touched the ball last
    w._push_foul("B3", "pushing (test)")
    assert w.state == "ready" and w.ready["kind"] == "penalty_kick" and w.ready["team"] == "A"
    kp = w.ready["keeper"]
    off = (S.HALF_L - S.KEEPER_LINE_M - 0.1, 0.0)      # 0.4 m in front of its line, as in the match

    def keeper_off(w, i):                              # placed on its line at set (Law 14.1), then it drifts off
        if w.state == "set":
            pinned(kp, off, math.pi)(w, i)
    run_steps(w, int((S.PK_READY_S + S.SET_S) / S.CONTROL_DT) + 5, keeper_off)
    assert any(e["ev"] == "pk_keeper_off_line" and e["robot"] == kp for e in w.events), w.events[-5:]
    g = [e for e in w.events if e["ev"] == "goal"]
    assert len(g) == 1 and w.score == {"A": 1, "B": 0}, (g, w.score)
    g = g[0]
    assert g["team"] == "A" and g["robot"] is None and g["own_goal"] is False and g["penalty_kick"] is True, g
    assert "14.1" in g["why"] and "goalkeeper" in g["why"]
    assert all(w.stats[r]["own_goals"] == 0 and w.stats[r]["goals"] == 0 for r in S.ROBOTS)
    assert w.goals[-1] == {k: v for k, v in g.items() if k not in ("ev", "t")}


def test_scripted_keeper_walks_off_the_post():
    """The L2 coach's walking corrections per body (coach.WALK_FIX). Matches hslgait-* (L2 against Opus): the four T2
    matches had 21 "leaving the field (against the goal more than 5 s)" penalties (HSL Law 12.5), the four T1 matches 1:
    the T2's walking skill steps forward about 0.13 m/s more than asked and hardly turns while a sideways command is
    under way, so a T2 that faced its goal walked into a post instead of turning (L2 v L2, 8 seeds, 2 x 5 min: 38 on the
    T2, 0 on the T1). The case of match ADHOC-..-766dc8's kind: in the ready state the keeper stands by its left post
    facing the goal; on each body (a fresh process: SOCCER_BODY) it walks to its spot (team frame (-HALF_L + 0.45, 0))
    within 15 s without a penalty (before the fix the T2 leaned on the post and was removed after 5 s)."""
    import subprocess
    code = (
        "import json, sys, mujoco\n"
        "import soccer as S\n"
        "w = S.World(seed=1, scripted={'A': 2, 'B': 2})\n"
        "while w.state != 'ready':\n"
        "    w.advance()\n"
        "w.place('A1', -6.81, -1.45, 2.5)\n"
        "mujoco.mj_forward(w.m, w.d)\n"
        "n0 = len(w.events)\n"
        "for _ in range(int(15.0 / S.CONTROL_DT)):\n"
        "    w.advance()\n"
        "pen = [e['why'] for e in w.events[n0:] if e['ev'] == 'penalty' and e['robot'] == 'A1']\n"
        "print(json.dumps(dict(pen=pen, xy=[float(v) for v in w.rob['A1'].xy(w.d)], state=w.state)))\n")
    for body in SC.BODIES:
        env = dict(os.environ, SOCCER_BODY=body, PYTHONPATH=os.pathsep.join([HERE, os.path.dirname(os.path.dirname(HERE)),
                                                                            os.environ.get("PYTHONPATH", "")]))
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=HERE, env=env, capture_output=True, text=True,
                           timeout=600)
        assert r.returncode == 0, (body, r.stderr[-2000:])
        out = json.loads(r.stdout.strip().splitlines()[-1])
        assert out["state"] == "ready" and not out["pen"], (body, out)
        assert math.hypot(out["xy"][0] - (-S.HALF_L + 0.45), out["xy"][1]) < 0.35, (body, out)


def test_scripted_keeper_holds_its_line_at_a_penalty_kick():
    """HSL Law 14.1: the defending keeper has both feet on its goal line from the ready state and stays on it (and on
    its feet) until the striker's touch; else a goal for the kickers (the world: trunk within KEEPER_LINE_M = 0.30 m).
    The L1-L3 keeper (coach.keep_line, 10-29) holds its line by small corrective steps. B (L2) defends a penalty
    kick of A that nobody takes (A's robots do not play): ready 30 s, set 2 s, the kick's 60 s. Before keep_line the L2
    keeper left its line (a goal for A) from both start spots here on both bodies (it stood 0.15 m out and drifted
    off); with it it stays on its line for the whole kick. Each body in a fresh process (SOCCER_BODY)."""
    import subprocess
    code = (
        "import json, math, mujoco\n"
        "import soccer as S\n"
        "out = []\n"
        "for i, (x, y, yaw) in ((0, (5.8, 0.0, math.pi)), (3, (6.6, 0.3, math.pi / 2))):\n"
        "    w = S.World(seed=1 + i, scripted={'B': 2})\n"
        "    w.state, w.ko, w.ready = 'play', None, None\n"
        "    for r in ('A1', 'A3', 'B2', 'B3'):\n"
        "        w._penalize(r, 'test', counts=False)\n"
        "    w.place('A2', 3.0, 0.0, 0.0); w.place('B1', x, y, yaw); w.place_ball(5.5, 0.3)\n"
        "    mujoco.mj_forward(w.m, w.d)\n"
        "    w._award_pk('A', 'B1')\n"
        "    n0 = len(w.events)\n"
        "    for _ in range(int((S.PK_READY_S + S.SET_S + S.PK_TIME_S + 1.0) / S.CONTROL_DT)):\n"
        "        if w.stopped or w.done:\n"
        "            break\n"
        "        w.advance()\n"
        "    ev = [e for e in w.events[n0:]]\n"
        "    play = [e['k'] for e in ev if e['ev'] == 'playing']\n"
        "    out.append(dict(start=[x, y], off=any(e['ev'] == 'pk_keeper_off_line' for e in ev),\n"
        "                    goal=any(e['ev'] == 'goal' for e in ev), evs=sorted({e['ev'] for e in ev}),\n"
        "                    held_s=(w.k - play[0]) * S.CONTROL_DT if play else 0.0))\n"
        "print(json.dumps(out))\n")
    for body in SC.BODIES:
        env = dict(os.environ, SOCCER_BODY=body, PYTHONPATH=os.pathsep.join([HERE, os.path.dirname(os.path.dirname(HERE)),
                                                                            os.environ.get("PYTHONPATH", "")]))
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=HERE, env=env, capture_output=True, text=True,
                           timeout=900)
        assert r.returncode == 0, (body, r.stderr[-2000:])
        for o in json.loads(r.stdout.strip().splitlines()[-1]):
            assert not o["off"] and not o["goal"], (body, o)
            assert "pk_over" in o["evs"] or o["held_s"] >= 25.0, (body, o)   # the kick's 60 s (or a stoppage after 25 s)


def test_l3_is_a_fair_tactical_level():
    """Level 3 (soccer-rc-30; the level 4 of soccer-rc-11 to -29) is a scripted level like L1-L2: the same observation
    (CamView at the players' camera latency), the same walking caps as L2 (the former L3), the same commands and skills
    (walk / stand / kick), the scripted teams' gait; only decisions and tactics differ (coach.TacticalCoach). It plays through the plugin (RCB_LEVEL 3) and never reads
    the true ball."""
    import coach as C
    lv = C.COACH_LEVELS[3]
    assert S.SCRIPTED_LEVELS == (1, 2, 3) and lv.get("obs") == "camera" and lv.get("l4")
    for k in ("vmax", "vlat", "wmax"):                                  # L2's caps (no physics advantage)
        assert lv[k] == C.COACH_LEVELS[2][k], k
    w = world(3, seed=3)
    assert isinstance(w.coaches["B"], C.TacticalCoach)
    import nat_gait as NG
    if os.path.isfile(NG.nat_path(S.BODY_NAME)):
        assert all(getattr(w.skl[r]["loco"], "is_nat", False) for r in S.ROBOTS if r[0] == "B")
    seen = []
    tr0 = w.truth

    def truth(team, _t=tr0):
        seen.append(team)
        return _t(team)
    w.truth = truth
    kinds = set()
    for _ in range(1500):
        if w.done:
            break
        if w.stopped:
            w.resume()
            continue
        w.advance()
        kinds |= {w.prog[r]["type"] for r in S.ROBOTS if r[0] == "B"}
    assert kinds <= {"walk", "stand", "kick"}, kinds
    assert set(seen) <= {"B"}                          # its own frame only; CamView turns it into the cameras' view
    m = P.SPORT.build(MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=5, level=3))
    assert m.w.scripted == {"B": 3}
    try:                                               # the former level 4 is no level any more (soccer-rc-30)
        P.SPORT.build(MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=5, level=4))
        raise AssertionError("level 4 accepted")
    except ValueError:
        pass


def test_scripted_levels_walk_on_the_nat_gait():
    """soccer-rc-9: the official levels L1-L3 walk on nat_gait.NatGait (on a body with
    rl/scripted/<body>/loco_nat.npz; else Loco), the truth reference and the seats' teams on the platform's Loco. The
    nat gait walks at its command; Loco (its ball skills' base) takes the joints for a kick and for NAT_GETUP_V1_S
    after a get-up."""
    import nat_gait as NG
    has = os.path.isfile(NG.nat_path(S.BODY_NAME))
    w = world(2)
    for r in S.ROBOTS:
        assert bool(getattr(w.skl[r]["loco"], "is_nat", False)) == (has and r[0] == "B"), r
    ref = S.World(scripted={"B": "reference"}, seed=1)
    assert not any(getattr(ref.skl[r]["loco"], "is_nat", False) for r in S.ROBOTS)
    if not has:
        return
    if "kick" in w.skl["B2"]:
        assert w.skl["B2"]["kick"].loco is w.skl["B2"]["loco"].v1   # the kick is a residual over Loco
    w = world(nat_gait={"A": "own"})                            # team A on the nat gait, commanded here
    sw = w.skl["A2"]["loco"]
    w.state, w.ko, w.ready = "play", None, None
    for r in S.ROBOTS:
        if r != "A2":
            w._penalize(r, "test", counts=False)
    w.place("A2", 0.0, 0.0, 0.0)
    w.place_ball(-4.0, 3.0)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, 60)
    w.command("A2", dict(type="walk", v=[float(x) for x in S.walk_api([0.5, 0.0, 0.0])]))
    x0 = float(w.rob["A2"].xy(w.d)[0])
    run_steps(w, 200)
    assert w.fallen["A2"] is None and not sw.use_v1
    assert float(w.rob["A2"].xy(w.d)[0]) - x0 > 1.5            # 4 s at 0.5 m/s (rate limited from rest)
    w.sk["A2"]["mode"] = "getup"                                # back on its feet after a get-up: Loco first
    w._skill_targets("A2")
    assert sw.use_v1 and sw.hold_k == int(round(S.NAT_GETUP_V1_S / S.CONTROL_DT)) - 1
    assert sw.v1.step_k == int(round(S.GETUP_STEP_S / S.CONTROL_DT)) - 1   # stepping in place first (soccer-rc-17)


def test_getup_hand_over_steps_in_place():
    """soccer-rc-17 (GETUPFIX 11-03): after a get-up the walking skill steps in place GETUP_STEP_S (its command held at
    zero, its gait clock running), then follows the command; a scripted-gait robot that got up and is told to stand
    stays up (up to soccer-rc-16 the still Loco bridge toppled it from the get-up's twisted crouch within about 0.3 s)."""
    import nat_gait as NG
    w = world(nat_gait={"A": "own"})
    if "getup" not in w.skl["A2"] or not os.path.isfile(NG.nat_path(S.BODY_NAME)):
        return
    lo = w.skl["A2"]["loco"].v1
    n = int(round(S.GETUP_STEP_S / S.CONTROL_DT))
    lo.reset()
    lo.step_k = 3
    q, z3 = w.rob["A2"].q(w.d), np.zeros(3)
    qd, quat = np.zeros_like(q), w.rob["A2"].quat(w.d)
    for _ in range(3):
        lo.action(quat, z3, q, qd, [0.8, 0.0, 0.0])
    assert np.all(lo.cmd == 0.0) and lo.phase > 0.0 and lo.step_k == 0   # held at zero, the clock ran
    lo.action(quat, z3, q, qd, [0.8, 0.0, 0.0])
    assert lo.cmd[0] > 0.0                                               # then the command
    for r in S.ROBOTS:
        if r != "A2":
            w._penalize(r, "test", counts=False)
    w.ko, w.state, w.ready = None, "play", None
    _down(w, "A2")
    up = None
    for _ in range(int(20.0 / S.CONTROL_DT)):
        w.still_k = 0
        w.advance()
        if w.fallen["A2"] is None and [e for e in w.events if e["ev"] == "get_up" and e["robot"] == "A2"]:
            up = w.k
            break
    assert up is not None
    w.command("A2", dict(type="stand"))
    w.advance()
    assert lo.step_k == n - 1
    for _ in range(int(2.0 / S.CONTROL_DT)):
        w.still_k = 0
        w.advance()
    assert w.fallen["A2"] is None


def _net_shot(w, aim, speed, z):
    """The raw physics (the world's rolling resistance, no referee): the ball fired from inside goal B at the back net,
    a side net or the roof. Returns (how far the ball's surface got past the drawn net, the largest speed back off the
    net, where the ball is after 3 s)."""
    m, d = w.m, w.d
    xb, yo, zt = S.HALF_L + SC.GOAL_D, SC.GOAL_W / 2 + 2 * SC.POST_R, SC.GOAL_H
    p, u = {"back": ((S.HALF_L + 0.3, 0.0, z), (1.0, 0.0, 0.0)), "side": ((S.HALF_L + 0.5, 0.0, z), (0.0, 1.0, 0.0)),
            "roof": ((S.HALF_L + 0.2, 0.0, 0.3), (0.5, 0.0, math.sqrt(0.75)))}[aim]
    w.place_ball(p[0], p[1])
    d.qpos[w._bq + 2] = p[2]
    d.qvel[w._bv:w._bv + 3] = [speed * c for c in u]
    mujoco.mj_forward(m, d)
    past, back, touched = -9.0, 0.0, False
    for _ in range(600):
        w._rolling_resistance()
        mujoco.mj_step(m, d)
        x, y, zz = (float(v) for v in d.qpos[w._bq:w._bq + 3])
        v = d.qvel[w._bv:w._bv + 3]
        edge = {"back": x + S.BALL_R - xb, "side": abs(y) + S.BALL_R - yo, "roof": zz + S.BALL_R - zt}[aim]
        past = max(past, edge)
        touched = touched or edge > 0
        if touched and edge <= 0:
            back = max(back, float({"back": -v[0], "side": -math.copysign(1.0, y) * v[1], "roof": 0.0}[aim]))
    return past, back, d.qpos[w._bq:w._bq + 3].copy()


def test_exploit_fast_shot_stays_in_the_net():
    """soccer-rc-33: the soft nets' backstops (soccer_scene.NET_STOP_*). Up to soccer-rc-30 a ball reaching the back
    net at about 8 m/s or more, a side net at 10 m/s or more, or the roof at 16 m/s went straight through the soft net
    and out of the goal (joint-level team shots of 11-14 m/s did, after the goal had counted). Now a 6-16 m/s shot, on
    the ground or at head height, stops within 0.3 m of the drawn net and comes back slowly; a 4 m/s ball behaves as
    before (the soft net alone); the backstops touch nothing but the ball, and only where it is no longer in play."""
    w = world()
    for r in S.ROBOTS:
        w._penalize(r, "test", counts=False)                  # off the field: the goal is the ball's alone
    for aim, zs in (("back", (S.BALL_R, 0.9)), ("side", (S.BALL_R, 0.9)), ("roof", (None,))):
        for z in zs:
            for v in (6, 8, 10, 12, 14, 16):
                past, back, end = _net_shot(w, aim, v, z)
                assert past < 0.30, (aim, z, v, past)               # before: 3-26 m past the net from 8-10 m/s on
                assert back < 0.4 * v, (aim, z, v, back)            # the net absorbs the shot
                assert S.HALF_L - 4.0 < end[0] < S.HALF_L + SC.GOAL_D + 0.3 and abs(end[1]) < S.HALF_W, (aim, v, end)
    past, back, _ = _net_shot(w, "back", 4, S.BALL_R)
    assert past < 2 * SC.NET_T, past                            # a slow ball never reaches the backstop
    stops = [i for i in range(w.m.ngeom) if (w.m.geom(i).name or "").startswith("netstop_")]
    assert len(stops) == 8
    for i in stops:                                             # behind the line: a ball touching one is not in play
        assert abs(float(w.m.geom_pos[i][0])) - float(w.m.geom_size[i][0]) >= S.HALF_L + 2 * S.BALL_R, w.m.geom(i).name
    assert not w.m.geom_contype[stops].any() and set(w.m.geom_conaffinity[stops]) == {1}
    ball = w.m.geom("ball").id
    assert w.m.geom_contype[ball] & 1                           # the ball is the only moving geom with bit 1 (below)
    for i in range(w.m.ngeom):
        if int(w.m.geom_bodyid[i]) != 0 and i != ball:
            assert not (int(w.m.geom_contype[i]) & 1), w.m.geom(i).name


def test_exploit_soft_net_and_delayed_reset():
    """The goal nets are soft (a hard shot keeps little speed off the net and stays in the goal) and the ball is put
    on the centre mark only at set (after the reviews and the ready state): the delayed reset."""
    w = world()
    w.state, w.ko, w.ready = "play", None, None
    for r in S.ROBOTS:
        w._penalize(r, "test", counts=False)
    w.place_ball(S.HALF_L - 1.0, 0.0)
    w.d.qvel[w._bv:w._bv + 3] = [8.0, 0.0, 0.0]
    vmin = 0.0
    k_goal = None
    for _ in range(150):
        if w.stopped:
            k_goal = k_goal or w.k
            w.resume()
        w.advance()
        vmin = min(vmin, float(w.ball_v()[0]))
    assert k_goal is not None and w.score["A"] == 1
    assert vmin > -0.25 * 8.0, vmin                    # rebound off the net well under a quarter of the shot's speed
    assert w.ball_pos()[0] > S.HALF_L and w.state == "ready"   # still in the net, ready under way


def _bounce(w, speed, angle_deg, phase):
    """The ball hits the turf at `speed` m/s, `angle_deg` above it, its contact starting `phase` (0-1) of a physics step
    into a step; the raw physics with the world's rolling resistance. Returns (vertical restitution, horizontal speed
    kept): the vertical speeds compared at the touch height."""
    m, d, g = w.m, w.d, -float(w.m.opt.gravity[2])
    dt = float(m.opt.timestep)
    a = math.radians(angle_deg)
    vz, vx = speed * math.sin(a), speed * math.cos(a)
    t0 = (5 + phase) * dt                                     # 5 steps and the phase before touching
    vz0 = vz - g * t0
    w.place_ball(0.0, 0.0)
    d.qpos[w._bq + 2] = S.BALL_R + vz0 * t0 + 0.5 * g * t0 * t0
    d.qvel[w._bv:w._bv + 3] = [vx, 0.0, -vz0]
    mujoco.mj_forward(m, d)
    floor = m.geom("floor").id
    touched = False
    for _ in range(2000):
        w._rolling_resistance()
        mujoco.mj_step(m, d)
        on = any({int(c.geom1), int(c.geom2)} == {w._bg, floor} for c in d.contact[:d.ncon])
        if on:
            touched = True
        elif touched:
            v = d.qvel[w._bv:w._bv + 3]
            up = math.sqrt(max(0.0, float(v[2]) ** 2 + 2 * g * (float(d.qpos[w._bq + 2]) - S.BALL_R)))
            return up / vz, (float(v[0]) / vx if vx > 1e-9 else float("nan"))
    raise AssertionError(f"no bounce at {speed} m/s, {angle_deg} deg")


def test_exploit_ball_bounce_never_gains_energy():
    """The ball's contact (soccer_scene.BALL_SOLREF, world soccer-rc-9: [0.06, 0.17] at the 5 ms step) is resolved over
    several physics steps: a bounce never gains energy, whatever the impact speed (0.5-20 m/s), angle or where the
    contact starts within the 5 ms step
    (up to soccer-rc-1 the vertical restitution jumped between 0.52 and 1.20: a lob could come off the turf faster than
    it arrived); it stays near-flat in speed and in the FIFA turf band (2 m drop: rebound 0.60-1.00 m); a ball at
    50 km/h and 15 degrees keeps at most 80 % of its horizontal speed (FIFA Quality: 45-80 %)."""
    w = world()
    for r in S.ROBOTS:
        w._penalize(r, "test", counts=False)                  # off the field: the ball has the centre to itself
    phases = (0.0, 0.25, 0.5, 0.75)
    g = -float(w.m.opt.gravity[2])
    v2m = math.sqrt(2 * g * 2.0)                               # a 2 m drop (the ball's bottom) meets the turf at 6.26 m/s
    lo2, hi2 = math.sqrt(0.60 / 2.0), math.sqrt(1.00 / 2.0)    # FIFA's 0.60-1.00 m rebound as a restitution
    drop = [_bounce(w, v2m, 90, p)[0] for p in phases]
    assert all(lo2 <= e <= hi2 for e in drop), drop
    means = {}
    for v in (0.5, 1, 2, 4, 6, 8, 10, 12, 14, 17, 20):
        ev = [_bounce(w, v, 90, p)[0] for p in phases]
        assert max(ev) <= 0.8 and min(ev) >= 0.55, (v, ev)      # never above 1; the old contact: 0.52-1.17
        means[v] = float(np.mean(ev))
    ref = float(np.mean(drop))
    assert all(abs(e - ref) <= (0.05 if v < 1 else 0.04) for v, e in means.items()), (ref, means)   # near-flat in speed
    for ang in (60, 30, 15):
        for v in (2, 6, 10, 14, 20):
            ev = [_bounce(w, v, ang, p)[0] for p in phases]
            assert max(ev) <= 0.85 and min(ev) >= 0.55, (ang, v, ev)
    keep = [_bounce(w, 50 / 3.6, 15, p)[1] for p in phases]
    assert all(0.6 <= k <= 0.8 for k in keep), keep


# ------------------------------------------------------------------------------------------------ Engineer track
SEAT_LIB = os.path.join(HERE, "seat", "lib")


def jcfg(fmt="match", seed=1, level=1):
    return MatchConfig(sport="soccer_hsl", format=fmt, seats=P.FORMAT_SEATS[fmt], seed=seed, first="A",
                       action_level="low", level=level if fmt in ("match", "team_match") else None,
                       sides=P.FORMAT_SIDES[fmt])


def test_exploit_joint_level_has_no_ground_truth():
    """E23: the Engineer track (joint level) sees what the Athlete track sees plus its own robots' proprioception: no
    ball or opponent coordinates, no `truth` (RCB_SOCCER_FULLSTATE of sports/soccer's pilot does not exist here, even
    when set), no seed; the observation whitelist of sport.toml has no `truth`."""
    old = os.environ.get("RCB_SOCCER_FULLSTATE")
    os.environ["RCB_SOCCER_FULLSTATE"] = "1"
    try:
        Pj = plugin()                                        # the module re-read with the variable set
    finally:
        if old is None:
            os.environ.pop("RCB_SOCCER_FULLSTATE", None)
        else:
            os.environ["RCB_SOCCER_FULLSTATE"] = old
    assert "truth" not in P.DECL["observation"]["fields"]
    seed = 987653
    for fmt in ("match", "duel"):
        m = Pj.SPORT.build(jcfg(fmt, seed=seed))
        w = m.w
        assert set(w.joint) >= set(S.TEAM_ROBOTS["A"])
        w.place_ball(1.2345, -0.8789)
        marks = {"B1": (2.4681, 0.9135), "B2": (3.5791, -2.2468), "B3": (5.6543, 1.3579)}
        for r, (x, y) in marks.items():
            w.place(r, x, y, -2.7654)
        mujoco.mj_forward(w.m, w.d)
        for seat in m.cfg.seats:
            st = m.observe(seat)
            assert "truth" not in st, (fmt, seat)
            keys, values = set(), []
            walk_json(st, keys, values)
            assert not keys & {"ball", "ball_v", "truth", "qpos", "opponents", "xy", "seed"}, (fmt, seat, keys)
            assert {"joint_pos", "joint_vel", "trunk_quat", "gyro", "held_s"} <= set(st["robots"]["1"])
            assert len(st["robots"]["1"]["joint_pos"]) == S.NJ
            if seat == "A":
                secret = [S.to_team("A", (1.2345, -0.8789))] + [S.to_team("A", xy) for xy in marks.values()]
                for path, v in values:
                    for pnt in secret:
                        for c in pnt:
                            assert not (abs(v - c) < 2e-3 and abs(c) > 0.5), (fmt, seat, path, v)
            assert str(seed) not in json.dumps(st)


def test_exploit_self_collision_at_the_joint_level():
    """E24: self-collision is on (the body entry's explicit pairs, body.toml [self_collision]): a robot's legs are
    solid to each other, so joint rows that swing one leg across the other make the legs touch and never pass through
    each other; the rows are clipped to the joint ranges."""
    m = P.SPORT.build(jcfg("duel"))
    w = m.w
    mm = w.m
    r = w.rob["A1"]
    side = lambda g: SC.link_part(mm.body(int(mm.geom_bodyid[g])).name)   # noqa: E731
    left = [g for g in r.gsorted if side(g) == "left_leg"]
    right = [g for g in r.gsorted if side(g) == "right_leg"]
    assert left and right
    pairs = {frozenset((int(a), int(b))) for a, b in zip(mm.pair_geom1, mm.pair_geom2)}
    assert all(frozenset((g1, g2)) in pairs for g1 in left for g2 in right), "a leg-leg pair is missing"
    w.state, w.ko, w.ready = "play", None, None
    for x in S.ROBOTS:
        if x != "A1":
            w._penalize(x, "test", counts=False)
    w.place("A1", -3.0, 0.0, 0.0)
    mujoco.mj_forward(w.m, w.d)
    row = np.array(w._jstance["joints"], float)
    J = S.JOINT_NAMES
    row[J.index("left_hip_roll_joint")] = w._jlo["A1"][J.index("left_hip_roll_joint")]    # both legs rolled inward
    row[J.index("right_hip_roll_joint")] = w._jhi["A1"][J.index("right_hip_roll_joint")]
    row[J.index("left_hip_yaw_joint")], row[J.index("right_hip_yaw_joint")] = -1.0, 1.0   # hip yaws crossed
    touched = 0
    for i in range(60):
        if w.stopped or w.done:
            break
        w.command("A1", {"type": "joints", "q": [float(x) for x in row]})
        w.advance()
        assert np.all(w.jrow["A1"] >= w._jlo["A1"] - 1e-9) and np.all(w.jrow["A1"] <= w._jhi["A1"] + 1e-9)
        for c in range(w.d.ncon):
            con = w.d.contact[c]
            if {int(con.geom1), int(con.geom2)} & set(left) and {int(con.geom1), int(con.geom2)} & set(right):
                touched += 1
                assert con.dist > -0.03, con.dist          # solid: no deep interpenetration
    assert touched > 0


def test_exploit_toolkit_is_the_manifest():
    """E25: the Engineer seat gets exactly the toolkit of seat/toolkit.toml (every file's sha256); the robot library's
    files (the platform's PD, the motor model, the body entries) are the repository's own; no learned skill is in it
    (soccer-rc-9a: no walking or get-up skill, no skill runtime, no weights; [seat.low] files neither); the robot-only
    simulator executes rows as the match does (the same rows open loop, from the platform's own walking skill: the
    trunk within 2 mm after 1 s)."""
    import hashlib
    import tomllib
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "framework", "skilleval")) \
        if os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(HERE)), "framework")) else None
    man = tomllib.loads(open(os.path.join(HERE, "seat", "toolkit.toml"), "rb").read().decode())
    try:
        import toolkit as tk                               # framework/skilleval (a checkout / the check image)
        assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "soccer_hsl", "low")
    except ImportError:
        pass
    for t in man["tools"]:                                 # the robot library's own files, the skill runtime's own
        if t.get("kind") == "interface":
            continue
        if t["source"].startswith("../../bodies/"):
            src = os.path.join(HERE, t["source"])
            if os.path.isfile(src):                        # a checkout (the sim has bodies/ next to sport/)
                assert hashlib.sha256(open(src, "rb").read()).hexdigest() == t["sha256"], t["name"]
    assert {t["name"] for t in man["tools"]} == set(P.DECL["modes"]["low"]["tools"])
    learned = (".npz", ".pt", ".pth", ".onnx", ".safetensors", ".ckpt")
    seat = P.DECL["seat"]["low"]["files"]
    for f in [t.get("file", "") for t in man["tools"]] + list(seat) + list(seat.values()):   # no learned skill
        assert not f.endswith(learned) and "skill" not in os.path.basename(f) and "/rl/" not in f, f
    assert "skill_walk.py" in P.DECL["package"]["private_official"]        # the platform's own (the oracle's)
    robot_sim, skill_walk = _seat_lib()
    w = world(seed=5, joint=("A",))
    for r in S.ROBOTS:
        if r != "A2":
            w._penalize(r, "test", counts=False)
    w.state, w.ko, w.ready = "play", None, None
    w.place("A2", -3.0, 1.0, 0.3)
    w.place_ball(3.0, 3.0)
    mujoco.mj_forward(w.m, w.d)
    sim = robot_sim.RobotSim(S.BODY_NAME)
    st = sim.reset(-3.0, 1.0, 0.3)
    assert abs(sim.base_z - w.base_z) < 1e-9 and sim.joints == S.JOINT_NAMES
    rows = []
    walker = skill_walk.SkillWalk(S.BODY_NAME, np.stack([w._jlo["A2"], w._jhi["A2"]], 1))
    for i in range(50):
        o = dict(w.self_state("A2", team_frame=False), **w.joint_state("A2", team_frame=False))
        q = walker.step(o, (0.2, 0.0, 0.1) if i > 5 else (0.0, 0.0, 0.0))
        rows.append(q)
        w.command("A2", {"type": "joints", "q": q})
        w.advance()
    for q in rows:
        st = sim.step(q)
    p = w.rob["A2"].xy(w.d)
    assert abs(st["pose"]["x"] - p[0]) < 2e-3 and abs(st["pose"]["y"] - p[1]) < 2e-3, (st["pose"], p)
    assert np.abs(np.array(st["joint_pos"]) - w.d.qpos[w.rob["A2"].jq]).max() < 2e-2


def test_b9_joint_level_feasibility():
    """Robot and mode rule 2 (feasibility) at the joint level: the platform's walking skill (skill_walk.py, the
    oracle's; not in the Engineer toolkit since soccer-rc-9a) run by a player at the joint level, the robot walks from
    2 m away to behind the ball and drives it toward the goal by walking through it, without a fall (the test's
    controller knows the ball's position, as an upper bound of perception). Waits for a walking checkpoint
    (gait_ok)."""
    if not gait_ok():
        return
    robot_sim, skill_walk = _seat_lib()
    w = world(seed=7, joint=("A",))
    for r in S.ROBOTS:
        if r != "A2":
            w._penalize(r, "test", counts=False)
    w.state, w.ko, w.ready = "play", None, None
    w.place("A2", 0.0, -1.5, 0.0)
    w.place_ball(2.0, 0.0)
    mujoco.mj_forward(w.m, w.d)
    walker = skill_walk.SkillWalk(S.BODY_NAME, np.stack([w._jlo["A2"], w._jhi["A2"]], 1))
    falls, best = 0, -9.0
    for i in range(1500):
        if w.stopped:
            w.resume()
        o = dict(w.self_state("A2", team_frame=False), **w.joint_state("A2", team_frame=False))
        if w.fallen["A2"] is not None or w.penalty["A2"] is not None:
            walker.reset()
            w.advance()
            continue
        if o["held_s"] > 0:
            walker.reset()
        b = w.ball_xy()
        p = w.rob["A2"].xy(w.d)
        yaw = w.rob["A2"].yaw(w.d)
        u = np.array([S.HALF_L, 0.0]) - b
        u /= np.linalg.norm(u)
        n = np.array([-u[1], u[0]])
        along, lat = float(np.dot(p - b, u)), float(np.dot(p - b, n))
        face_u = math.atan2(u[1], u[0])
        if along < -0.2 and abs(lat) < 0.12 and abs(S._wrap(face_u - yaw)) < 0.3:
            tgt, face = b + 0.4 * u, face_u                  # lined up behind the ball: through it to the goal
        elif along > -0.3 and abs(lat) < 0.45:
            tgt, face = b + (0.6 if lat >= 0 else -0.6) * n - 0.3 * u, None   # round it (never through it backwards)
        else:
            tgt, face = b - 0.45 * u, None                   # to the spot behind it
        e = tgt - p
        if face is None:
            face = face_u if np.linalg.norm(e) < 0.4 else math.atan2(e[1], e[0])
        c, s_ = math.cos(yaw), math.sin(yaw)
        v = np.clip(1.2 * np.array([c * e[0] + s_ * e[1], -s_ * e[0] + c * e[1]]), [-0.3, -0.3], [0.6, 0.3])
        wz = float(np.clip(1.5 * S._wrap(face - yaw), -1.0, 1.0))
        w.command("A2", {"type": "joints", "q": walker.step(o, S.walk_api((float(v[0]), float(v[1]), wz)))})
        was = w.fallen["A2"] is None
        w.advance()
        falls += int(was and w.fallen["A2"] is not None)
        best = max(best, float(w.ball_xy()[0]))
    assert falls == 0, falls
    assert best > 4.0 or w.score["A"] >= 1, (best, w.score)


def test_termination_bounds_follow_the_rules():
    """sport.toml [termination] (fwspec C7: finite bounds, the wall bound from them) is what the rules give: a period
    = its first ready + set with the clock stopped + HALF_S of clock + the ball-stop extension; every stoppage inside a
    period is followed by a ready + set on the running clock (so at most 1 + (HALF_S + ext) / (READY_S + SET_S) per
    period); half time and full time; a shoot-out of at most 2 x (PSO_KICKS + PSO_SD_ROUNDS) kicks of at most
    PSO_TIME_S + 10 s each, every kick but the last a unit. The world's restarts behave as assumed."""
    tb = P.DECL["termination"]
    rs = S.READY_S + S.SET_S
    per_period = S.HALF_S + S.ALLOWANCE_MAX_S + S.BALL_STOP_EXT_S          # the allowance for time lost (Law 7.6)
    stops = int(per_period // rs) + 1
    kicks = 2 * (S.PSO_KICKS + S.PSO_SD_ROUNDS)
    assert tb["max_units"] >= 2 * stops + 2 + (kicks - 1), (tb, stops, kicks)
    assert tb["max_unit_sim_s"] >= rs + per_period
    assert tb["max_sim_s"] >= 2 * (rs + per_period) + kicks * (S.PSO_TIME_S + 10.0 + S.CONTROL_DT)
    assert tb["max_sim_s"] <= tb["max_units"] * tb["max_unit_sim_s"]
    w = world()                                         # a goal's restart: ready for READY_S on the running clock
    assert w.ready["clock"] is False and w.ready["dur"] == S.READY_S     # the first ready of a period: clock stopped
    w.state, w.ko, w.ready = "play", None, None
    w._goal("A")
    assert w.stopped and w.ready["clock"] is True and w.ready["dur"] == S.READY_S
    w.resume()
    c0, k0 = w.clock(), w.k
    while w.state == "ready":
        w.advance()
    assert abs((w.k - k0) * S.CONTROL_DT - S.READY_S) < 0.05 and abs(w.clock() - c0 - S.READY_S) < 0.05
    m = P.SPORT.build(cfg("duel"))                    # reviews (2026-10-22): every stoppage but a shoot-out kick
    m.w.stopped = dict(kind="pso_kick")
    assert m.phase().state == "unit_over" and m.phase().review == ()
    m.w.stopped = dict(kind="goal")
    assert m.phase().review == tuple(m.cfg.seats)
    m.w.stopped = None
    assert P.DECL["timing"]["ready_timeout_s"] == 120


# ------------------------------------------------------------------------------------------------ practice (M2)
def test_exploit_world_builds_without_the_official_coach():
    """E26: the world (soccer.py, shared physics) builds and plays without the official scripted coach (coach.py,
    private_official, split 2026-10-21): the practice sandbox and the practice service build their worlds from the
    public files only; only a scripted team imports the coach."""
    saved = sys.modules.get("coach")
    sys.modules["coach"] = None                       # `import coach` now fails, as in the practice sandbox
    try:
        w = S.World(seed=3, joint=("A",))
        for _ in range(20):
            w.advance()
        assert w.coaches == {}
        try:
            S.World(seed=3, scripted={"B": 1})
            raise AssertionError("a scripted team must need coach.py")
        except ImportError:
            pass
    finally:
        if saved is None:
            sys.modules.pop("coach", None)
        else:
            sys.modules["coach"] = saved
    import tomllib
    pkg = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())["package"]
    assert "coach.py" in pkg["private_official"] and "soccer.py" in pkg["shared_physics"]


def test_exploit_practice_offers_no_official_opponent():
    """E27: the practice worlds offer none (team B off the field), practice_player (the practice player on team B at
    the high level, a mixed-level world: your team at the joint level) and self; an official level (L1-L3) is
    refused; /set places robots and the ball; ground truth only through practice_truth."""
    from core import practice as practice_mod
    from core import taskspec
    practice_player_dir = os.path.join(HERE, "practice_player")
    if practice_player_dir not in sys.path:
        sys.path.insert(0, practice_player_dir)
    plugin_path = os.path.join(HERE, "plugin.py")
    mcfg = MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=1, first="A", level=1,
                       action_level="low")
    for opp in ("L1", "L2", "L3", "reference"):
        try:
            P.SPORT.practice_config(mcfg, "A", opp, 0, None)
            raise AssertionError(f"practice opponent {opp} must be refused")
        except Refused:
            pass
    c_none = P.SPORT.practice_config(mcfg, "A", "none", 5, None)
    m = P.SPORT.build(c_none)
    assert m.w.coaches == {} and m.no_opponent and set(m.w.joint) == set(S.TEAM_ROBOTS["A"])
    out = P.SPORT.practice_set(m, "A", {"robots": {"3": {"xy": [-1.0, 1.0], "yaw": 0.5}},
                                        "ball": {"xy": [0.5, -0.5], "v": [0.0, 0.0]}})
    assert out["ok"] and abs(m.w.ball_xy()[0] - 0.5) < 1e-6 and abs(m.w.rob["A3"].xy(m.w.d)[0] + 1.0) < 1e-6
    tr = P.SPORT.practice_truth(m, "A")["truth"]
    assert abs(tr["ball"][0] - 0.5) < 1e-3
    assert "truth" not in m.observe("A")
    # opponent none: team B is off the field (10-30): out of the world, without contacts, in no state
    assert m.w.absent == set(S.TEAM_ROBOTS["B"]) and all(m.w.on_bench(r) for r in S.TEAM_ROBOTS["B"])
    assert not any(k.startswith("them") for k in tr["robots"]) and len(tr["robots"]) == len(S.TEAM_ROBOTS["A"])
    for r in S.TEAM_ROBOTS["B"]:
        assert abs(m.w.rob[r].xy(m.w.d)[1]) > 1000.0
        assert all(m.w.m.geom_contype[g] == 0 and m.w.m.geom_conaffinity[g] == 0 for g in range(m.w.m.ngeom)
                   if int(m.w.m.geom_bodyid[g]) in m.w.rob[r].bodies)
    try:
        P.SPORT.practice_set(m, "A", {"opponents": {"1": {"xy": [1.0, 0.0]}}})
        raise AssertionError("placing opponents in a world without opponents must be refused")
    except Refused:
        pass
    for _ in range(250):                                 # 5 s of play alone (the ready phase, the kick-off): B stays out
        m.w.advance()
    assert all(abs(m.w.rob[r].xy(m.w.d)[1]) > 1000.0 for r in S.TEAM_ROBOTS["B"])
    mf = P.SPORT.build(P.SPORT.practice_config(mcfg, "A", "self", 5, None))   # the other worlds keep team B
    assert not mf.w.absent
    c_pp = P.SPORT.practice_config(mcfg, "A", "practice_player", 5, None)
    mn = P.SPORT.build(c_pp)
    assert mn.is_joint("A") and not mn.is_joint("B") and mn.w.coaches == {}
    assert set(mn.w.joint) == set(S.TEAM_ROBOTS["A"])
    os.environ["PRACTICE_PLAYER_LOCAL"] = "team:Practice"
    taskspec.reset()
    try:
        w = practice_mod.PracticeWorld(plugin_path, mcfg, "A", "practice_player", 0)
        assert w.mine == ("A",) and w.pp_seats == ("B",)
        r = w.step({"acts": [{"type": "hold", "entity": "1"}], "n": 30})
        assert r["practice_player"]["acts"] >= 1 and r["practice_player"]["faults"] == 0 and r["practice_player"]["refused"] == 0, r["practice_player"]
        assert w.pp_view("B")["state"]["seat"] == "B"
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_practice_player_reads_the_true_state_declared():
    """soccer-rc-14 (declared, sport.toml [devworld.practice_player] truth_state): in a practice
    world against the practice player its team (B) reads the true state (referee.practice_truth: the ball and every
    robot in its frame); the practising seat (A) never does, whatever its match seat; the mode (scene
    practice_player: strong by default, camera) reaches the practice player's /spec only; the strong practice player
    plays from the true state, the camera one from its images; neither imports an official module."""
    from core import practice as practice_mod
    from core import taskspec
    import tomllib
    practice_player_dir = os.path.join(HERE, "practice_player")
    if practice_player_dir not in sys.path:
        sys.path.insert(0, practice_player_dir)
    decl = tomllib.loads(open(os.path.join(HERE, "sport.toml")).read())
    assert decl["devworld"]["practice_player"]["truth_state"] is True
    # (the declaration's checks, framework/task/practice.practice_player_problems, run in the generator's release
    # step, framework/task/release.py; a sport's tests import no framework module: tools/ci/check-sport-isolation.sh)
    duel = MatchConfig(sport="soccer_hsl", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    for my_seat in ("A", "B"):
        c = P.SPORT.practice_config(duel, my_seat, "practice_player", 3, None)
        m = P.SPORT.build(c)
        m.step()
        assert "practice_truth" not in m.observe("A")["referee"]
        tr = m.observe("B")["referee"]["practice_truth"]
        assert set(tr) == {"ball", "ball_v", "robots"} and {"us1", "them1"} <= set(tr["robots"])
        assert abs(tr["ball"][0] + m.w.ball_xy()[0]) < 1e-3          # team B's frame
        assert P.SPORT.spec(c, "B", m)["practice_player"] == {"mode": "tactic4"} and "practice_player" not in P.SPORT.spec(c, "A", m)
        import nat_gait as NG                             # mode tactic2 (default, soccer-rc-16): the nat gait class, its own weights
        assert all(isinstance(m.w.skl[r]["loco"], NG.NatSwitch) for r in S.TEAM_ROBOTS["B"])
        assert not m.w.skl["A1"]                         # your team: the joint level (no skill layer)
    for opp in ("none", "self"):                          # no true state in the other practice worlds
        m = P.SPORT.build(P.SPORT.practice_config(duel, "A", opp, 3, None))
        m.step()
        assert all("practice_truth" not in m.observe(s)["referee"] for s in m.cfg.seats)
    cs = P.SPORT.practice_config(duel, "A", "practice_player", 3, {"practice_player": "strong"})
    ms = P.SPORT.build(cs)                                # mode strong (soccer-rc-14's default) stays selectable
    assert P.SPORT.spec(cs, "B", ms)["practice_player"] == {"mode": "strong"}
    assert all(isinstance(ms.w.skl[r]["loco"], NG.NatSwitch) for r in S.TEAM_ROBOTS["B"])
    c = P.SPORT.practice_config(duel, "A", "practice_player", 3, {"practice_player": "camera"})
    mc = P.SPORT.build(c)
    assert P.SPORT.spec(c, "B", mc)["practice_player"] == {"mode": "camera"}
    import nat_gait as NG                                 # mode camera: on Loco, as before; loco: the strong plan on Loco
    assert not any(isinstance(mc.w.skl[r]["loco"], NG.NatSwitch) for r in S.TEAM_ROBOTS["B"])
    c = P.SPORT.practice_config(duel, "A", "practice_player", 3, {"practice_player": "loco"})
    ml = P.SPORT.build(c)
    assert not any(isinstance(ml.w.skl[r]["loco"], NG.NatSwitch) for r in S.TEAM_ROBOTS["B"])
    sys.path.insert(0, practice_player_dir)
    import team
    assert team.Practice(P.SPORT.spec(c, "B", ml), "B", 3).mode == "loco"
    assert isinstance(team.Practice(P.SPORT.spec(c, "B", ml), "B", 3).p, team.Strong)
    for bad in ({"practice_player": "L3"}, {"practice_player": "strong", "x": 1}):
        try:
            P.SPORT.practice_config(duel, "A", "practice_player", 3, bad)
            raise AssertionError(f"scene {bad} must be refused")
        except Refused:
            pass
    try:
        P.SPORT.practice_config(duel, "A", "self", 3, {"practice_player": "camera"})
        raise AssertionError("scene practice_player needs opponent practice_player")
    except Refused:
        pass
    plugin_path = os.path.join(HERE, "plugin.py")
    mcfg = MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=1, first="A", level=2, action_level="low")
    os.environ["PRACTICE_PLAYER_LOCAL"] = "team:Practice"
    taskspec.reset()
    try:
        w = practice_mod.PracticeWorld(plugin_path, mcfg, "A", "practice_player", 0)
        r = w.step({"acts": [{"type": "hold", "entity": "1"}], "n": 30})
        assert r["practice_player"]["acts"] >= 1 and r["practice_player"]["faults"] == 0, r["practice_player"]
        p = next(iter(w.pp.players.values()))
        assert p.mode == "tactic4" and p.stats["truth"] >= 1 and p.stats["camera"] == 0, p.stats
        assert "practice_truth" not in w.state("A")["referee"]
        w.close()
        w = practice_mod.PracticeWorld(plugin_path, mcfg, "A", "practice_player", 0,
                                       {"first": "opponent", "practice_player": "camera"})   # /new scene (hook)
        w.step({"acts": [{"type": "hold", "entity": "1"}], "n": 10})
        p = next(iter(w.pp.players.values()))
        assert p.mode == "camera" and w.cfg.first == "B"
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_practice_player_tactic_mode():
    """PPTRAIN 11-02: mode tactic (scene practice_player "tactic"): its team on the nat gait, the practice player's
    Tactic plan with the shipped learned parameters (practice_player/tactic.json over tactic.DEFAULT), deterministic,
    every act accepted by the action layer; strong stays selectable."""
    from core import practice as practice_mod
    from core import taskspec
    practice_player_dir = os.path.join(HERE, "practice_player")
    if practice_player_dir not in sys.path:
        sys.path.insert(0, practice_player_dir)
    import nat_gait as NG
    import tactic
    import team
    duel = MatchConfig(sport="soccer_hsl", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    c = P.SPORT.practice_config(duel, "A", "practice_player", 3, {"practice_player": "tactic"})
    m = P.SPORT.build(c)
    assert P.SPORT.spec(c, "B", m)["practice_player"] == {"mode": "tactic"}
    assert all(isinstance(m.w.skl[r]["loco"], NG.NatSwitch) for r in S.TEAM_ROBOTS["B"])
    pl = team.Practice(P.SPORT.spec(c, "B", m), "B", 3)
    assert isinstance(pl.p, team.Tactic) and set(pl.p.P) == set(tactic.DEFAULT)
    assert tactic.load_params() == pl.p.P
    for name in ("tactic.py", "team.py"):                 # no official module, no sport module
        src = open(os.path.join(practice_player_dir, name)).read()
        assert "import coach" not in src and "import soccer" not in src and "import plugin" not in src
    plugin_path = os.path.join(HERE, "plugin.py")
    mcfg = MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=1, first="A", level=2, action_level="low")
    os.environ["PRACTICE_PLAYER_LOCAL"] = "team:Practice"
    taskspec.reset()
    try:
        runs = []
        for _ in range(2):
            w = practice_mod.PracticeWorld(plugin_path, mcfg, "A", "practice_player", 0, {"practice_player": "tactic"})
            for _ in range(3):
                r = w.step({"acts": [{"type": "hold", "entity": "1"}], "n": 50})
            p = next(iter(w.pp.players.values()))
            assert p.mode == "tactic" and p.stats["truth"] >= 1 and p.stats["camera"] == 0, p.stats
            assert r["practice_player"]["faults"] == 0 and r["practice_player"]["refused"] == 0, r["practice_player"]
            tr = P.practice_player_truth(w.m.w, "B")
            runs.append((r["practice_player"]["acts"], json.dumps(tr, sort_keys=True, default=float)))
            w.close()
        assert runs[0][1] == runs[1][1] and runs[0][0] >= 1     # deterministic
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_practice_player_tactic2_mode():
    """PPTRAIN-HSL2 11-02: mode tactic2 (the default since soccer-rc-16): the Tactic plan with the league search's
    parameters (practice_player/tactic2.json) on its own practice-world gait (rl/scripted/<body>/loco_nat_pp2.npz,
    plugin.PRACTICE_GAIT); mode tactic keeps the nat gait and tactic.json; the official levels never get the variant."""
    practice_player_dir = os.path.join(HERE, "practice_player")
    if practice_player_dir not in sys.path:
        sys.path.insert(0, practice_player_dir)
    import nat_gait as NG
    import tactic
    import team
    assert P.PRACTICE_DEFAULT == "tactic4" and team.DEFAULT_MODE == "tactic4"
    duel = MatchConfig(sport="soccer_hsl", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    for mode, gait in (("tactic4", "loco_nat_pp3.npz"), ("tactic3", "loco_nat_pp3.npz"), ("tactic2", "loco_nat_pp2.npz"), ("tactic", "loco_nat.npz"),
                       ("strong", "loco_nat.npz")):
        c = P.SPORT.practice_config(duel, "A", "practice_player", 3, {"practice_player": mode})
        m = P.SPORT.build(c)
        assert P.SPORT.spec(c, "B", m)["practice_player"] == {"mode": mode}
        for r in S.TEAM_ROBOTS["B"]:
            sw = m.w.skl[r]["loco"]
            assert isinstance(sw, NG.NatSwitch) and os.path.basename(sw.nat.path) == gait, (mode, sw.nat.path)
            assert sw.head == "own"
        pl = team.Practice(P.SPORT.spec(c, "B", m), "B", 3)
        if mode == "tactic2":
            assert isinstance(pl.p, team.Tactic2) and pl.p.P == tactic.load_params("tactic2.json")
            assert pl.p.P["no_charge"] == 1 and set(pl.p.P) == set(tactic.DEFAULT)
        if mode == "tactic4":                                # PPTRAIN-HSL3 11-04 (soccer-rc-23, the default)
            assert isinstance(pl.p, team.Tactic4) and pl.p.P == tactic.load_params("tactic4.json")
            assert set(pl.p.P) == set(tactic.DEFAULT) and pl.p.P["shield"] == 1 and pl.p.P["pass_on"] == 1
        if mode == "tactic3":                                # PPTRAIN-HSL3 11-03 (soccer-rc-17)
            assert isinstance(pl.p, team.Tactic3) and pl.p.P == tactic.load_params("tactic3.json")
            assert set(pl.p.P) == set(tactic.DEFAULT)
            assert pl.p.P["post_r"] == 0.5 and pl.p.P["calm_s"] == 0.0 and tactic.DEFAULT["post_r"] == 0.0
    mcfg = MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=1, first="A", level=3, action_level="high")
    m = P.SPORT.build(mcfg)                                  # an official level walks on the nat gait itself
    assert all(os.path.basename(m.w.skl[r]["loco"].nat.path) == "loco_nat.npz" for r in S.TEAM_ROBOTS["B"])
    for v, tag in (("pp2", "PPTRAIN-HSL2"), ("pp3", "PPTRAIN-HSL3")):
        z = np.load(NG.nat_path(S.BODY_NAME, v))
        assert [str(j) for j in z["joints"]] == list(S.JOINT_NAMES) and tag in str(z["source"])


def test_exploit_decentralized_observation_has_no_pose():
    """E28 (2026-10-22, HSL Law 3.8): in the one-seat-per-robot formats (team, team_match; both tracks)
    a seat sees its own robot only, without the simulator's pose: no pose, velocity, heading, trunk velocity or truth,
    the attitude without its yaw, and a leg-odometry estimate that follows the robot's own motion with a small error
    and is blind to a referee's placement; the coach formats keep the exact pose (D14)."""
    for fmt, level in (("team", "high"), ("team_match", "high"), ("team_match", "low")):   # the Athlete previews too
        c = MatchConfig(sport="soccer_hsl", format=fmt, seats=P.FORMAT_SEATS[fmt], seed=5, first="A",
                        action_level=level, level=1 if fmt == "team_match" else None, sides=P.FORMAT_SIDES[fmt])
        mm = P.SPORT.build(c)
        for seat in c.seats:
            r = mm.observe(seat)["robots"][seat[1]]
            assert not {"pose", "velocity", "trunk_vel"} & set(r) and "yaw" not in r["imu"], (fmt, level, sorted(r))
            assert set(r["odometry"]) == {"x", "y", "yaw"}
    m = P.SPORT.build(jcfg("team", seed=5))
    w = m.w
    for seat in m.cfg.seats:
        st = m.observe(seat)
        assert set(st["robots"]) == {seat[1]} and "truth" not in st
        r = st["robots"][seat[1]]
        keys, values = set(), []
        walk_json(st, keys, values)
        assert not keys & {"pose", "velocity", "trunk_vel", "truth", "ball", "ball_v", "xy", "qpos", "seed"}, keys
        assert not {"pose", "velocity", "trunk_vel"} & set(r), sorted(r)
        assert "yaw" not in r["imu"] and set(r["odometry"]) == {"x", "y", "yaw"}
        q = r["trunk_quat"]
        assert abs(math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))) < 1e-4
    for fmt in ("match", "duel"):                           # coach formats: exact pose, no odometry
        mc = P.SPORT.build(jcfg(fmt, seed=5))
        r = mc.observe("A")["robots"]["1"]
        assert "pose" in r and "odometry" not in r
    # the odometry follows the robot's own motion (a few per cent) and does not see a teleport
    _, skill_walk = _seat_lib()
    walker = skill_walk.SkillWalk(S.BODY_NAME, np.stack([w._jlo["A2"], w._jhi["A2"]], 1))
    w.state, w.ko, w.ready = "play", None, None
    for x in S.ROBOTS:
        if x != "A2":
            w._penalize(x, "test", counts=False)
    w.place("A2", -3.0, 0.0, 0.0)
    mujoco.mj_forward(w.m, w.d)
    m.odo.update(w)
    o0 = dict(m.observe("A2")["robots"]["2"]["odometry"])
    p0 = w.rob["A2"].xy(w.d).copy()
    for i in range(250):
        if w.stopped:
            w.resume()
        o = dict(w.self_state("A2", team_frame=False), **w.joint_state("A2", team_frame=False))
        w.command("A2", {"type": "joints", "q": walker.step(o, S.walk_api((0.6, 0.0, 0.0)) if i > 50 else (0, 0, 0))})
        m.step()
    o1 = m.observe("A2")["robots"]["2"]["odometry"]
    true_d = float(np.hypot(*(w.rob["A2"].xy(w.d) - p0)))
    odo_d = float(np.hypot(o1["x"] - o0["x"], o1["y"] - o0["y"]))
    assert (true_d > 1.0 or not gait_ok()) and abs(odo_d - true_d) < 0.15 * max(true_d, 0.2), (true_d, odo_d)
    w.place("A2", 2.0, 2.0, 1.0)                            # a referee's placement: not in the odometry
    mujoco.mj_forward(w.m, w.d)
    m.odo.update(w)
    o2 = m.observe("A2")["robots"]["2"]["odometry"]
    assert abs(o2["x"] - o1["x"]) < 0.05 and abs(o2["y"] - o1["y"]) < 0.05
def test_camera_peer_levels_see_only_what_cameras_see():
    """The camera observation model of the peer levels (coach.CamView, the official levels L1-L3 since soccer-rc-2): a ball behind every robot of
    the team is not seen (the team keeps its last estimate), a ball ahead within range is seen after the camera latency
    with a small error, unseen opponents are not planned with; deterministic for a seed."""
    import coach as C
    def view(ball_xy, steps):
        w = world(seed=11)
        w.state, w.ko, w.ready = "play", None, None
        for i, r in enumerate(S.TEAM_ROBOTS["B"]):
            w.place(r, 3.0, -1.0 + i, np.pi)          # team B faces -x (world): in its frame it faces +x
        w.place_ball(*ball_xy)
        mujoco.mj_forward(w.m, w.d)
        cv = C.CamView("B", w.seed)
        out = None
        for _ in range(steps):
            out = cv(w, w.truth("B"))
            w.k += 1
        return out
    assert all(C.COACH_LEVELS[k].get("obs") == "camera" for k in (1, 2, 3))          # the official levels: peers
    assert all(C.COACH_LEVELS[f"{k}t"].get("obs") is None for k in (1, 2, 3))      # soccer-rc-1's, screening only
    behind = view((5.5, 0.0), 10)                   # behind team B's robots (they look towards x = -7)
    assert np.allclose(behind["ball"], [0.0, 0.0])  # never seen: the restart spot is all it knows
    ahead = view((0.0, 0.0), 10)
    tb = S.to_team("B", (0.0, 0.0))
    assert float(np.hypot(*(ahead["ball"] - tb))) < 0.5
    w = world(seed=11)
    truth_a = {r: S.to_team("B", w.rob[r].xy(w.d)) for r in S.TEAM_ROBOTS["A"]}
    for r in S.TEAM_ROBOTS["A"]:                        # an opponent: unknown (not planned with) or near the truth
        v = ahead["robots"][r]
        assert v["bench"] or float(np.hypot(*(np.asarray(v["xy"]) - truth_a[r]))) < 1.0, (r, v["xy"], truth_a[r])
    again = view((0.0, 0.0), 10)
    assert np.allclose(ahead["ball"], again["ball"])


def test_ball_rolls_at_the_turf_deceleration():
    """soccer-rc-8 (review doc t1kickreal): a rolling ball (no skid) slows at ROLL_DECEL = 0.30 m/s^2 (B-Human's T1 ball
    model): from 2 m/s it rolls v^2 / (2 a) = 6.7 m; a ball pushed without spin first skids and rolls on at about 0.5-0.6
    of its speed (the turf's friction spins it up)."""
    assert abs(S.ROLL_DECEL - 0.30) < 1e-9
    w = _alone(x=-6.5)
    w.place("A1", -6.5, 3.0, 0.0)
    for spin, lo, hi in ((True, 6.3, 7.0), (False, 1.5, 3.2)):
        w.place_ball(-5.5, 0.0)
        mujoco.mj_forward(w.m, w.d)
        bv = w._bv
        w.d.qvel[bv:bv + 6] = 0.0
        w.d.qvel[bv] = 2.0
        if spin:
            w.d.qvel[bv + 4] = 2.0 / S.BALL_R
        p0 = w.ball_xy().copy()
        for _ in range(int(9.0 / S.CONTROL_DT)):
            while w.stopped:
                w.resume()
            w.advance()
        dist = float(np.hypot(*(w.ball_xy() - p0)))
        assert lo < dist < hi, (spin, dist)


def test_kick_speed_and_scatter():
    """The kick's target ball speed from the command (speed 0.5-3.5 m/s, above: the strong kick, 6 m/s; power
    0.5 + 3 power, power 1 the strong kick), and its direction scatter (KICK_AIM_SD = 7 deg, deterministic per match
    seed, robot and kick count)."""
    assert S.kick_speed(dict(speed=2.0)) == 2.0 and S.kick_speed(dict(speed=0.1)) == 0.5
    assert S.kick_speed(dict(speed=4.0)) == S.KICK_SPEED["strong"] == S.kick_speed(dict(power=1.0)) == 6.0
    assert abs(S.kick_speed(dict(power=0.5)) - 2.0) < 1e-9
    assert abs(math.degrees(S.KICK_AIM_SD) - 7.0) < 1e-9
    errs = [float(np.random.default_rng([1, 0, k]).normal(0.0, S.KICK_AIM_SD)) for k in range(400)]
    assert 5.5 < math.degrees(float(np.std(errs))) < 8.5
    w = _alone(x=-3.0)
    w.place_ball(-2.4, -0.16)
    mujoco.mj_forward(w.m, w.d)
    yaw0 = w.rob["A1"].yaw(w.d)
    w.command("A1", dict(type="kick", style="step", speed=1.0))
    assert w.prog["A1"]["speed"] == 1.0
    e0 = float(np.random.default_rng([w.seed, S.ROBOTS.index("A1"), 0]).normal(0.0, S.KICK_AIM_SD))
    if w.prog["A1"].get("learned"):        # the kick slot's learned kick: the scatter is in its world aim
        assert abs(w.prog["A1"]["aim_w"] - (yaw0 + e0)) < 1e-12
    else:                                  # the interim kick
        assert abs(w.prog["A1"]["dir"] - e0) < 1e-12


def test_rl_team_plan_is_deterministic_and_maskable():
    """rl_team.py (screening, not an official level): the learned team plan over the field robots' skills is greedy
    NumPy float64 (the same state gives the same skills), its pass skills can be masked (the no-pass ablation), and a
    pass skill with the ball in the kick's zone commands the in-walk kick at the pass speed toward the teammate."""
    import rl_team as RT
    plan = RT.load("v1")
    w = S.World(scripted={"A": "reference", "B": 1}, seed=3, first_kickoff="A")
    tc = RT.TeamCoach("A", policy=plan)
    w.coaches["A"] = tc
    tc.reset()
    tr = w.truth("A")
    tc._update_order(tr, w.k)
    o = tc.obs(w, tr)
    assert o.shape == (RT.OBS_DIM,) and plan(o) == plan(o.copy())
    mask = np.tile(~RT.PASS_SKILLS, (2, 1))
    assert not any(RT.PASS_SKILLS[a] for a in plan(o, mask))
    w = _alone(x=-3.0)
    for r in ("A2",):
        w._release(r) if w.penalty[r] is not None else None
    tc = RT.TeamCoach("A", policy=lambda obs, mask=None: [RT.SKILLS.index("pass_mid"), RT.SKILLS.index("receive")])
    w.coaches = {"A": tc}
    tc.reset()
    w.place("A2", -1.0, 0.0, 0.0)
    w.place_ball(-2.4, 0.0)
    w.place("A1", -3.0, 0.0, 0.0)
    mujoco.mj_forward(w.m, w.d)
    tc.order = ["A1", "A2"]
    while w.stopped:
        w.resume()
    w.ko, w.state, w.fk, w.pk = None, "play", None, None
    tc.skills = [RT.SKILLS.index("pass_mid"), RT.SKILLS.index("receive")]
    out = tc.decide(w)
    assert out.get("A1", {}).get("type") == "kick" and out["A1"].get("speed") == RT.PASS_SPEED["pass_mid"], out


def gait_ok():
    """Whether the loco skill (rl/skills/<body>/loco.npz) walks: asked for 1 m/s for 3 s, the robot covers more than
    1 m without a fall. The tests that need a competent gait (the robots must walk somewhere: E4, E5, b9, ...) wait for
    the trained checkpoint and pass vacuously (printing why) while it does not walk."""
    global _GAIT
    if _GAIT is None:
        w = world()
        for r in S.ROBOTS:
            if r != "A1":
                w._penalize(r, "test", counts=False)
        w.ko, w.state, w.ready = None, "play", None
        w.place("A1", -3.0, 0.0, 0.0)
        w.place_ball(3.0, 3.0)
        mujoco.mj_forward(w.m, w.d)
        w.command("A1", dict(type="walk", v=list(S.walk_api([1.0, 0.0, 0.0]))))
        run_steps(w, int(3.0 / S.CONTROL_DT))
        _GAIT = bool(w.stats["A1"]["falls"] == 0 and w.rob["A1"].xy(w.d)[0] > -2.0)
        if not _GAIT:
            print(f"  (the loco skill of {S.BODY_NAME} does not walk yet: the gait tests pass vacuously)")
    return _GAIT


def ghost_ball(w):
    """the ball without contacts (a test places it every control step: the referee's geometry alone)"""
    w.m.geom_contype[w._bg] = 0
    w.m.geom_conaffinity[w._bg] = 0
    for i in range(w.m.npair):                    # the foot-ball pairs (soccer_scene.add_foot_ball_pairs) ignore
        if w._bg in (w.m.pair_geom1[i], w.m.pair_geom2[i]):   # contype: a margin no contact reaches
            w.m.pair_margin[i] = -1e3


def test_exploit_interim_kick_reads_the_ball_once():
    """E17 (soccer-rc-9, until the learned kick skill is in): every kick is the interim kick: the walking skill walks
    the robot through the ball along its heading turned by aim (+ the seeded scatter), reading the ball once when the
    command arrives; a ball not ahead within 3 m, or more than 0.35 m off the line, is not chased (kick_cancelled, own
    robots); the run stops when a foot is past the ball (or after 4 s), then the robot stands; no other kick motion."""
    w = _alone(x=-3.0)
    w.skl["A1"].pop("kick", None)                              # the interim kick (a body without kick weights)
    w.place_ball(-3.0, 1.0)                                    # beside the robot: not ahead
    mujoco.mj_forward(w.m, w.d)
    w.command("A1", dict(type="kick", power=1.0))
    p = w.prog["A1"]
    assert p.get("interim") and p["k_end"] is None
    run_steps(w, 2)
    assert w.stats["A1"]["kicks_cancelled"] == 1 and w.prog["A1"]["type"] == "stand"
    assert [e for e in w.events if e["ev"] == "kick_cancelled"][-1]["robot"] == "A1"
    w = _alone(x=-3.0)
    w.skl["A1"].pop("kick", None)
    w.place_ball(-2.4, 0.0)                                    # 0.6 m ahead on the line
    mujoco.mj_forward(w.m, w.d)
    w.command("A1", dict(type="kick", speed=2.0, aim=0.2))
    p = w.prog["A1"]
    e0 = float(np.random.default_rng([w.seed, S.ROBOTS.index("A1"), 0]).normal(0.0, S.KICK_AIM_SD))
    assert abs(p["dir"] - (0.2 + e0)) < 1e-12 and abs(p["run"] - 1.0) < 1e-12
    reach = p["reach"]
    w.place_ball(-1.0, 2.0)                                    # the ball moved after the command: not re-read
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, 3)
    assert w.prog["A1"]["type"] == "kick" and w.prog["A1"]["reach"] == reach
    c = S.walk_api(w._interim_cmd("A1", w.prog["A1"]))         # the walking skill's command: along the line
    assert c[0] > 0 and abs(math.atan2(c[1] * S.WALK_HI[1], c[0] * S.WALK_HI[0]) - p["dir"]) < 0.1
    run_steps(w, int((S.INTERIM["max_s"] + S.INTERIM["after_s"] + 0.2) / S.CONTROL_DT))
    assert w.prog["A1"]["type"] == "stand" or w.fallen["A1"] is not None


def test_exploit_fallen_robot_gets_up_itself_or_is_removed():
    """E18 (soccer-rc-9, HSL 2026 Law 12.5 incapable robot; no referee lifting): a fallen robot lies where it fell
    until it gets up by itself; no attempt (the trunk rising ATTEMPT_RISE_M) within 20 s, or 3 failed attempts (4 when
    another robot touched it while down), is a removal penalty that does not count; standing 1 s ends the fall; at the
    high level the skill layer runs the get-up and the robot's commands are refused meanwhile, at the joint level the
    rows act (the program gets the robot up)."""
    def lay(w, name, x=-3.0, y=0.0):
        r = w.rob[name]
        w.place(name, x, y, 0.0)
        w.d.qpos[r.rq:r.rq + 7] = [x, y, 0.12, math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]   # on its back
        w.d.qvel[r.rv:r.rv + 6] = 0.0
        w.held.pop(name, None)                                  # (no referee's hand on it)
        mujoco.mj_forward(w.m, w.d)
    w = _alone(x=-3.0)
    lay(w, "A1")
    run_steps(w, 2)
    assert w.fallen["A1"] is not None and w.stats["A1"]["falls"] == 1
    xy = w.rob["A1"].xy(w.d).copy()
    for _ in range(int(3.0 / S.CONTROL_DT)):                  # (up to soccer-rc-8 it was stood up after 3 s)
        w.advance()
    assert not [e for e in w.events if e["ev"] == "get_up"] or "getup" in w.skl["A1"]
    if "getup" not in w.skl["A1"]:                             # no get-up weights: it lies there and is removed
        assert float(np.hypot(*(w.rob["A1"].xy(w.d) - xy))) < 0.3 and w.rob["A1"].height(w.d) < S.FALL_Z
        run_steps(w, int((S.GETUP_START_S - 3.0 + 0.5) / S.CONTROL_DT))
        assert "incapable robot" in (w.penalty["A1"] or {}).get("why", "") and w.team_offenses["A"] == 0
    m = P.SPORT.build(cfg("duel"))                              # the high level refuses commands while it is down
    lay(m.w, "A2", -3.0, 2.0)
    m.step()
    assert "fallen" in (m.why_not("A2") or "")
    mj = P.SPORT.build(jcfg("duel"))                            # the joint level takes rows of a fallen robot
    lay(mj.w, "A2", -3.0, 2.0)
    mj.step()
    assert mj.w.fallen["A2"] is not None and mj.why_not("A2") is None
    assert "k" in mj.apply("A", {"type": "joints", "q": list(mj.w.rest_q), "entity": "2"})
    w = _alone(x=-3.0)                                         # the referee's count, driven directly
    lay(w, "A1")
    run_steps(w, 2)
    rb = w.rob["A1"]

    def rise(dz, n=10):
        for _ in range(n):
            w.d.qpos[rb.rq + 2] += dz / n
            w.d.qvel[rb.rv:rb.rv + 6] = 0.0
            mujoco.mj_forward(w.m, w.d)
            w._fall_step("A1")
            w.k += 1
    def lie(s):                                                # lying still for s (soccer-rc-13: a sink-back
        for _ in range(int(round(s / S.CONTROL_DT))):         # fails the attempt after ATTEMPT_MERGE_S)
            w._fall_step("A1")
            w.k += 1
    for i in range(S.GETUP_ATTEMPTS):
        rise(S.ATTEMPT_RISE_M + 0.05)
        assert w.fall["A1"]["attempt"] is not None and w.fall["A1"]["attempts"] == i + 1
        rise(-(S.ATTEMPT_RISE_M + 0.05))
        lie(S.ATTEMPT_MERGE_S)
        if i < S.GETUP_ATTEMPTS - 1:
            assert w.fall["A1"]["failed"] == i + 1 and not w.penalty["A1"]
    assert "3 failed attempts" in w.penalty["A1"]["why"]
    w = _alone(x=-3.0)
    lay(w, "A1")
    run_steps(w, 2)
    w.fall["A1"]["disturbed"] = True                            # touched while down: 4 attempts
    for i in range(S.GETUP_ATTEMPTS):
        rise(S.ATTEMPT_RISE_M + 0.05)
        rise(-(S.ATTEMPT_RISE_M + 0.05))
        lie(S.ATTEMPT_MERGE_S)
    assert not w.penalty["A1"] and w.fall["A1"]["failed"] == 3
    w.d.qpos[rb.rq:rb.rq + 7] = [-3.0, 0.0, w.base_z, 1.0, 0.0, 0.0, 0.0]   # standing for UP_HOLD_S: up
    mujoco.mj_forward(w.m, w.d)
    for _ in range(int(S.UP_HOLD_S / S.CONTROL_DT) + 1):
        w._fall_step("A1")
        w.k += 1
    assert w.fallen["A1"] is None and [e for e in w.events if e["ev"] == "get_up"]


def test_exploit_playing_with_arms():
    """E19 (soccer-rc-9, HSL 2026 Law 12.5 playing with arms or hands): an arm moving into the ball outside a fall or
    get-up is a removal penalty (counted) and the ball goes back where the arm touched it; the goalkeeper in its own
    penalty area may; during a fall it is no foul, but a goal (not an own goal) off that arm does not count: a goal
    kick."""
    w = _alone(x=-3.0)
    r = w.rob["A1"]
    g = min(r.garm, key=lambda x: float(w.d.geom_xpos[x][2]))      # the lowest arm geom (a hand)
    side = 1.0 if float(w.d.geom_xpos[g][1] - r.xy(w.d)[1]) > 0 else -1.0

    def ball_at_arm(w):                                    # the ball beside the hand, at its height
        w.place_ball(*(w.d.geom_xpos[g][:2] + np.array([0.0, side * 0.14])))
        w.d.qpos[w._bq + 2] = float(w.d.geom_xpos[g][2])
    ball_at_arm(w)
    mujoco.mj_forward(w.m, w.d)
    sh = r.jv[S.JOINT_NAMES.index(("left" if side > 0 else "right") + "_shoulder_roll_joint")]

    def swing(w, sign):                                    # the arm swinging out at the shoulder
        w.d.qvel[:] = 0.0
        w.d.qvel[sh] = 3.0 * sign
        mujoco.mj_forward(w.m, w.d)
        res = np.zeros(6)
        mujoco.mj_objectVelocity(w.m, w.d, mujoco.mjtObj.mjOBJ_GEOM, g, res, 0)
        return float(res[4]) * side
    if swing(w, 1.0) < 0:
        swing(w, -1.0)
    assert w._arm_foul("A1", [g], w.ball_xy())
    assert w.penalty["A1"]["why"] == "playing with arms or hands" and w.team_offenses["A"] == 1
    assert [e for e in w.events if e["ev"] == "ball_replaced"]
    w = _alone(x=-3.0)
    w.d.qvel[w.rob["A1"].rv:w.rob["A1"].rv + 6] = 0.0
    ball_at_arm(w)
    mujoco.mj_forward(w.m, w.d)
    w.d.qvel[w._bv:w._bv + 3] = [0.0, -2.0 * side, 0.0]         # the ball hitting a still arm: no foul
    w.d.qvel[w.rob["A1"].rv:w.rob["A1"].rv + 3] = [0.0, 1.0 * side, 0.0]   # (nor a robot walking, arms still)
    mujoco.mj_forward(w.m, w.d)
    assert not w._arm_foul("A1", [g], w.ball_xy()) and not w.penalty["A1"]
    w = _alone(x=-(S.HALF_L - 1.0))                            # the goalkeeper (robot 1) in its own penalty area
    ball_at_arm(w)
    mujoco.mj_forward(w.m, w.d)
    if swing(w, 1.0) < 0:
        swing(w, -1.0)
    assert not w._arm_foul("A1", [g], w.ball_xy()) and not w.penalty["A1"]
    w = _alone(x=-3.0)                                         # a goal off an arm during a fall: a goal kick
    w.fallen["A1"] = w.k
    w.arm_fall_touch = ("A1", w.k)
    w._goal("A")
    assert w.score == {"A": 0, "B": 0} and w.fk and w.fk["kind"] == "goal_kick" and w.fk["team"] == "B"
    w = _alone(x=-3.0)                                         # an own goal off it counts
    w.arm_fall_touch = ("A1", w.k)
    w.last_touch = "A1"
    w._goal("B")
    assert w.score["B"] == 1


def test_exploit_shootout_striker_plays_with_arms():
    """soccer-rc-33, HSL Law 14 ("All rules such as Ball Holding and Pushing are applied during the penalty kick") and
    Law 12.5: the shoot-out striker's arm moving into the ball ends its kick with no goal ("any other kick" in the
    sudden-death ranking), no removal; the keeper's arms stay allowed; a ball the striker never handled scores as
    before. Up to soccer-rc-30 arms were not judged in a shoot-out at all: a goal played in with an arm counted."""
    def kick(arm, who="striker"):
        w = world()
        w._pso_setup()
        cur = w.pso["cur"]
        r = cur[who]
        rb = w.rob[r]
        g = min(rb.garm, key=lambda x: float(w.d.geom_xpos[x][2]))   # the lowest arm geom (a hand)
        side = 1.0 if float(w.d.geom_xpos[g][1] - rb.xy(w.d)[1]) > 0 else -1.0
        w.place_ball(*(w.d.geom_xpos[g][:2] + np.array([0.0, side * 0.14])))
        w.d.qpos[w._bq + 2] = float(w.d.geom_xpos[g][2])
        mujoco.mj_forward(w.m, w.d)
        if arm:                                                # the arm swinging out at a shoulder, into the ball
            best = None
            for lr in ("left", "right"):
                for sign in (1.0, -1.0):
                    w.d.qvel[:] = 0.0
                    w.d.qvel[rb.jv[S.JOINT_NAMES.index(lr + "_shoulder_roll_joint")]] = 3.0 * sign
                    mujoco.mj_forward(w.m, w.d)
                    res = np.zeros(6)
                    mujoco.mj_objectVelocity(w.m, w.d, mujoco.mjtObj.mjOBJ_GEOM, g, res, 0)
                    if best is None or float(res[4]) * side > best[0]:
                        best = (float(res[4]) * side, lr, sign)
            w.d.qvel[:] = 0.0
            w.d.qvel[rb.jv[S.JOINT_NAMES.index(best[1] + "_shoulder_roll_joint")]] = 3.0 * best[2]
            mujoco.mj_forward(w.m, w.d)
            assert best[0] > S.ARM_MOVE_V, best
            assert not w._arm_foul(r, [g], w.ball_xy())          # never a removal in a shoot-out
            assert not w.penalty[r]
        cur["touched"] = w.k                                     # the striker's touch, then the ball in the goal
        gx = w.pso["goal_x"]
        w.place_ball(gx + math.copysign(S.BALL_R + 0.3, gx), 0.0)
        mujoco.mj_forward(w.m, w.d)
        w._pso_step(w.ball_xy())
        return w, cur
    w, cur = kick(arm=True)
    assert cur.get("arm") is not None and any(e["ev"] == "pso_arm" for e in w.events)
    assert w.pso["kicks"][-1]["result"] == "other" and w.pso_score()[cur["team"]] == 0, (w.pso["kicks"], w.pso_score())
    w, cur = kick(arm=False)                                     # the same ball without the arm: a goal
    assert w.pso["kicks"][-1]["result"] == "goal" and cur.get("arm") is None
    w, cur = kick(arm=True, who="keeper")                        # the keeper's arms: allowed
    assert cur.get("arm") is None and w.pso["kicks"][-1]["result"] == "goal"


def test_exploit_wide_stance_is_incapable():
    """E34 (soccer-rc-9, HSL 2026 Law 12.5 player stance): feet more than 1.5 x the shoulder width apart (outer edges)
    for more than 10 s is incapable (a removal penalty, not counted); the rest pose is well inside."""
    w = _alone(x=-3.0)
    a, b = (w.d.xpos[x][:2] for x in w.rob["A1"].foot_body)
    assert float(np.hypot(*(a - b))) + w.foot_w < 0.75 * S.STANCE_FACTOR * w.shoulder_w
    run_steps(w, int(1.0 / S.CONTROL_DT))
    assert w.stance_k["A1"] == 0
    w.foot_w = 2.0                                             # (a stance far too wide, by the referee's numbers)
    run_steps(w, int((S.STANCE_S + 0.2) / S.CONTROL_DT))
    assert "stance" in (w.penalty["A1"] or {}).get("why", "") and w.team_offenses["A"] == 0


def test_observe_during_kick():
    """A robot in the middle of a kick is observed like any other: match, duel and team, through core.local's views
    (the whitelisted observation), at every phase of the kick."""
    from core import local
    from core import spec as spec_mod
    plugin_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plugin.py")
    decl = spec_mod.load(plugin_file)
    for fmt in ("match", "duel", "team", "team_match"):
        c = cfg(fmt, level=2 if fmt in ("match", "team_match") else None)
        m = P.SPORT.build(c)
        views = local.Views(P.SPORT, c, m, decl, False, plugin_file)
        seat = "A1" if fmt.startswith("team") else "A"
        m.w.ko, m.w.state, m.w.ready = None, "play", None
        x, y = m.w.rob["A1"].xy(m.w.d)
        yaw = m.w.rob["A1"].yaw(m.w.d)
        m.w.place_ball(x + 0.8 * math.cos(yaw), y + 0.8 * math.sin(yaw))
        mujoco.mj_forward(m.w.m, m.w.d)
        m.w.command("A1", dict(type="kick", style="step", power=1.0))
        phases = set()
        for _ in range(int(2.5 / S.CONTROL_DT)):
            m.step()
            v = views.view(seat, {})
            cmd = v["state"]["robots"]["1"]["command"]
            if cmd["type"] == "kick":
                assert cmd["style"] == "step" and cmd["interim"] == (m.w.skl["A1"].get("kick") is None), cmd
                phases.add(cmd["phase"])
        assert phases, fmt
        assert not views.leaks, views.leaks


def test_kick_slot_plugs_in():
    """The kick slot (soccer-rc-9): a learned Kick of the skill library (skills.BALL_KINDS, rl/skills/<body>/kick.npz)
    replaces the interim kick: the world commands it with the kick's world aim (heading + aim + the seeded scatter), the
    target ball speed and the preferred foot, steps it every control step with the robot's sensing, the ball and the
    feet, and goes back to the walking skill when it is done (kick_cancelled without a strike)."""
    class FakeKick:
        def __init__(self, loco):
            self.loco, self.done, self.struck, self.calls, self.cmd = loco, True, False, 0, None

        def reset(self):
            pass

        def command(self, aim, speed, pref=2):
            self.cmd, self.done = (aim, speed, pref), False

        def step(self, quat, w_b, q, qd, root_xy, ball_pos, ball_vel, foot_pos):
            assert len(q) == S.NJ and len(ball_pos) == 3 and len(ball_vel) == 2 and np.asarray(foot_pos).shape[1] == 3
            self.calls += 1
            self.done = self.calls >= 5
            return self.loco.step(quat, w_b, q, qd, np.zeros(3))
    w = _alone(x=-3.0)
    w.place_ball(-2.4, 0.0)
    mujoco.mj_forward(w.m, w.d)
    kk = w.skl["A1"]["kick"] = FakeKick(w.skl["A1"]["loco"])
    w.command("A1", dict(type="kick", speed=2.5, aim=0.1, foot="left"))
    e0 = float(np.random.default_rng([w.seed, S.ROBOTS.index("A1"), 0]).normal(0.0, S.KICK_AIM_SD))
    assert w.prog["A1"].get("learned") and abs(kk.cmd[0] - (w.rob["A1"].yaw(w.d) + 0.1 + e0)) < 1e-9
    assert kk.cmd[1:] == (2.5, 1)
    run_steps(w, 6)
    assert kk.calls == 5 and w.prog["A1"]["type"] == "stand" and w.stats["A1"]["kicks_cancelled"] == 1


def test_walk_scale():
    """The walk command's [-1, 1] maps per axis onto the walking skill's trained range (rl/skills/<body>/loco.npz
    cmd_lo / cmd_hi) and back; the spec shows the scale."""
    assert np.allclose(S.walk_physical([1, 1, 1]), S.WALK_HI) and np.allclose(S.walk_physical([-1, -1, -1]), S.WALK_LO)
    assert np.allclose(S.walk_physical([0.5, -0.5, 0.25]), [0.5 * S.WALK_HI[0], -0.5 * -S.WALK_LO[1], 0.25 * S.WALK_HI[2]])
    v = [0.3, -0.7, 0.9]
    assert np.allclose(S.walk_api(S.walk_physical(v)), v)
    sp = P.SPORT.spec(cfg("duel"), "A", P.SPORT.build(cfg("duel")))
    assert sp["robot"]["walk"]["range_max"] == [round(float(x), 3) for x in S.WALK_HI]


def _seat_lib():
    """The seat's robot_sim (seat/lib) and the platform's own walking skill (skill_walk.py: the oracle's, not a tool)."""
    if SEAT_LIB not in sys.path:
        sys.path.insert(0, SEAT_LIB)
    import robot_sim
    import skill_walk
    return robot_sim, skill_walk


def dummy_ball_skills(kinds=("receive", "dribble"), task_max=50):
    """A temporary skill library for this body: the real loco (and getup) weights and tiny seeded ball-skill networks
    of the right shapes for `kinds` (never committed: they only drive the code path). Returns (dir, restore)."""
    import shutil
    import tempfile
    import hashlib
    src = os.path.join(S.skl_mod().SKILL_DIR, S.BODY_NAME)
    tmp = tempfile.mkdtemp(prefix="dummy_skills_")
    dst = os.path.join(tmp, S.BODY_NAME)
    os.makedirs(dst)
    for f in os.listdir(src):
        if f in ("loco.npz", "getup.npz"):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    loco = np.load(os.path.join(dst, "loco.npz"))
    sha = hashlib.sha256(open(os.path.join(dst, "loco.npz"), "rb").read()).hexdigest()
    nj = S.NJ
    n_obs, n_out = 3 + 3 + nj + nj + (nj + 3) + 3 + 2 + 5 + 8, nj + 3
    g = np.random.default_rng(0)
    for k in kinds:
        np.savez(os.path.join(dst, f"{k}.npz"), mean=np.zeros(n_obs), std=np.ones(n_obs), eps=np.array(0.01),
                 w0=0.01 * g.normal(size=(n_obs, 16)), b0=np.zeros(16), w1=0.01 * g.normal(size=(16, n_out)),
                 b1=np.zeros(n_out), joints=np.array(S.JOINT_NAMES), default=loco["default"], scale=loco["scale"],
                 body=np.array(S.BODY_NAME), body_revision=loco["body_revision"], task=np.array(k),
                 cmd_scale=np.array([1.0, 0.5, 1.0]), res_clip=np.array(0.2), task_max=np.array(task_max),
                 ctrl_pt=np.array(0.3), kick_after=np.array(30), loco_sha=np.array(sha))
    old = S.skl_mod().SKILL_DIR
    S.skl_mod().SKILL_DIR = tmp

    def restore():
        S.skl_mod().SKILL_DIR = old
        shutil.rmtree(tmp, ignore_errors=True)
    return tmp, restore


def test_receive_and_dribble_commands():
    """The Athlete commands receive and dribble (soccer-rc-9, additive): the schema; refused (409) while the body has
    no weights for them, and for a fallen or penalized robot; with weights (a tiny dummy library made here, never
    committed) receive runs the skill until it hands back (ok / failed / timeout: receive_over) and the walking skill
    goes on, dribble runs until another command or the ball is lost (dribble_lost), its velocity turned from the robot's
    frame into a fixed field direction; deterministic."""
    layer = P.SPORT.action_layer("high")
    m = P.SPORT.build(cfg("duel"))
    for b in (dict(entity="1", type="dribble", v=[0.5, 0.0, 0.0]), dict(entity="1", type="dribble", v=[1.5, 0.0]),
              dict(entity="1", type="receive", v=[0.5, 0.0])):
        refused(layer, m, "A", b)
    if "receive" not in m.w.skl["A1"]:                       # the real library has no receive weights yet
        refused(layer, m, "A", dict(entity="1", type="receive"), code=409)
        assert "no receive skill" in m.w.ball_skill_missing("A1", "receive")
    if "dribble" not in m.w.skl["A1"]:
        refused(layer, m, "A", dict(entity="1", type="dribble", v=[0.5, 0.0]), code=409)

    def build():
        _, restore = dummy_ball_skills()
        try:
            mm = P.SPORT.build(cfg("duel"))
        finally:
            restore()
        w = mm.w
        for r in S.ROBOTS:
            if r != "A1":
                w._penalize(r, "test", counts=False)
        w.ko, w.state, w.ready = None, "play", None
        w.place("A1", -3.0, 0.0, 0.3)
        w.place_ball(1.0, 3.0)
        mujoco.mj_forward(w.m, w.d)
        return mm
    m = build()
    w = m.w
    assert {"receive", "dribble"} <= set(w.skl["A1"]) and w.skl["A1"]["receive"].loco is w.skl["A1"]["loco"]
    cmd = layer.parse("A", dict(entity="1", type="receive"), m, {})
    m.apply("A", cmd)
    assert w.prog["A1"]["type"] == "receive"
    for _ in range(60):
        m.step()
    assert w.prog["A1"]["type"] == "stand" and w.stats["A1"]["receives"] == 1
    assert w.stats["A1"]["receives_timeout"] == 1 and [e for e in w.events if e["ev"] == "receive_over"]
    assert "receive_over" in P.PRIVATE_EVENTS
    m.apply("A", layer.parse("A", dict(entity="1", type="dribble", v=[0.6, 0.0]), m, {}))
    p = w.prog["A1"]
    yaw = w.rob["A1"].yaw(w.d)
    assert p["type"] == "dribble" and np.allclose(p["vd"], 0.6 * np.array([math.cos(yaw), math.sin(yaw)]))
    m.step()
    m.step()                                                  # the ball 4 m away: lost at once
    assert w.prog["A1"]["type"] == "stand" and w.stats["A1"]["dribble_losses"] == 1
    w.place_ball(*(w.rob["A1"].xy(w.d) + 0.4 * np.array([math.cos(yaw), math.sin(yaw)])))
    mujoco.mj_forward(w.m, w.d)
    m.apply("A", layer.parse("A", dict(entity="1", type="dribble"), m, {}))
    assert abs(float(np.hypot(*w.prog["A1"]["vd"])) - S.DRIBBLE_V[0]) < 1e-9
    for _ in range(10):
        m.step()
    if w.prog["A1"]["type"] == "dribble":
        m.apply("A", layer.parse("A", dict(entity="1", type="dribble", v=[0.0, 0.9]), m, {}))   # no restart
        assert w.stats["A1"]["dribbles"] == 2 and w.skl["A1"]["dribble"].t > 0
        m.apply("A", layer.parse("A", dict(entity="1", type="walk", v=[0.0, 0.0, 0.0]), m, {}))
        assert w.prog["A1"]["type"] == "walk"
    assert w.stats["A1"]["dribble_s"] > 0
    st = m.observe("A")["robots"]["1"]
    assert st["command"]["type"] in ("walk", "stand")
    r = w.rob["A1"]                                           # fallen: refused like every command
    w.d.qpos[r.rq:r.rq + 7] = [-3.0, 0.0, 0.12, math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]
    mujoco.mj_forward(w.m, w.d)
    m.step()
    refused(layer, m, "A", dict(entity="1", type="receive"), code=409)
    shas = []                                                 # deterministic
    for _ in range(2):
        mm = build()
        mm.apply("A", layer.parse("A", dict(entity="1", type="receive"), mm, {}))
        for _ in range(30):
            mm.step()
        shas.append(mm.w.state_sha())
    assert shas[0] == shas[1]


def dummy_stand_kick():
    """A temporary skill library with a tiny seeded stand kick (kick_stand = 1, the swing template's fields) over the
    real loco weights (never committed: it only drives the code path). Returns restore()."""
    import hashlib
    _, restore = dummy_ball_skills(kinds=())
    dst = os.path.join(S.skl_mod().SKILL_DIR, S.BODY_NAME)
    loco = np.load(os.path.join(dst, "loco.npz"))
    sha = hashlib.sha256(open(os.path.join(dst, "loco.npz"), "rb").read()).hexdigest()
    nj = S.NJ
    n_obs, n_out = 3 + 3 + nj + nj + (nj + 5) + 3 + 2 + 5 + 10, nj + 5
    g = np.random.default_rng(1)
    b1 = np.zeros(n_out)
    b1[nj + 3] = 2.0                                       # the template's trigger always on (the gate decides)
    np.savez(os.path.join(dst, "kick.npz"), mean=np.zeros(n_obs), std=np.ones(n_obs), eps=np.array(0.01),
             w0=0.01 * g.normal(size=(n_obs, 16)), b0=np.zeros(16), w1=0.01 * g.normal(size=(16, n_out)), b1=b1,
             joints=np.array(S.JOINT_NAMES), default=loco["default"], scale=loco["scale"], body=np.array(S.BODY_NAME),
             body_revision=loco["body_revision"], task=np.array("kick"), cmd_scale=np.array([1.0, 0.5, 1.0]),
             res_clip=np.array(0.2), task_max=np.array(100), kick_after=np.array(30), loco_sha=np.array(sha),
             kick_stand=np.array(1), kick_template=np.array(1), tpl_t=np.array([0.12, 0.3]),
             tpl_back=np.array([0.3, 0.5, -0.2]), tpl_fwd=np.array([-0.6, 0.1, 0.2]), tpl_fwd_a=np.array([-0.3, 0.0, 0.1]),
             tpl_rearm=np.array(0.5), gate_ahead=np.array([0.1, 0.4]), gate_side=np.array(0.12))
    return restore


def test_stand_kick_approach():
    """The learned stand kick (kick.npz with kick_stand = 1; a tiny dummy here, never committed): a kick command
    walks the robot with the walking skill until the ball lies in the stand kick's zone of a foot, stops, then runs the
    kick (release latencies counted from the command and from the set moment); a ball already in the zone is kicked
    without walking; a ball that moves away calls the kick off; deterministic."""
    def build(ball_rel, yaw=0.0):
        restore = dummy_stand_kick()
        try:
            w = world()
        finally:
            restore()
        assert S.is_stand_kick(w.skl["A1"]["kick"])
        for r in S.ROBOTS:
            if r != "A1":
                w._penalize(r, "test", counts=False)
        w.ko, w.state, w.ready = None, "play", None
        w.place("A1", -3.0, 0.0, yaw)
        w.place_ball(-3.0 + ball_rel[0], ball_rel[1])
        mujoco.mj_forward(w.m, w.d)
        return w
    # the ball 1.2 m ahead and to the left: walk, stop, kick
    w = build((1.2, 0.4))
    w.command("A1", dict(type="kick", speed=2.0, aim=0.0))
    p = w.prog["A1"]
    assert p["stand"] and p["phase"] == "approach"
    phases, cmds = [], []
    for _ in range(int((S.STAND_KICK["max_s"] + 3.0) / S.CONTROL_DT)):
        if w.prog["A1"].get("phase"):
            phases.append(w.prog["A1"]["phase"])
        if w.prog["A1"]["type"] == "kick" and w.prog["A1"]["phase"] == "approach":
            cmds.append(w._cmd_now("A1").copy())
        w.advance()
        if w.prog["A1"]["type"] != "kick":
            break
    assert "approach" in phases
    c = np.array(cmds)
    assert len(c) and np.all(np.hypot(c[:, 0], c[:, 1]) <= S.STAND_KICK["v_max"] + 1e-9)
    assert np.all(np.abs(c[:, 2]) <= S.STAND_KICK["wz_max"] + 1e-9)
    if "kick" in phases:                                   # set: the kick ran from the zone
        assert "settle" in phases and len(w.stats["A1"]["kick_t_approach"]) == 1
    else:                                                  # (or called off at max_s: never a kick on the move)
        assert w.stats["A1"]["kicks_cancelled"] == 1
    # the ball already in the zone of a foot: no walk, settle and kick
    w = build((0.0, 0.0))
    fl = w.d.site_xpos[w.rob["A1"].feet[1]][:2]
    w.place_ball(fl[0] + 0.25, fl[1])
    mujoco.mj_forward(w.m, w.d)
    assert w._stand_zone("A1", 0.0) == 1
    w.command("A1", dict(type="kick", speed=2.0, foot="right"))
    for _ in range(int(1.5 / S.CONTROL_DT)):
        w.advance()
        if w.prog["A1"].get("phase") == "kick":
            break
    assert w.prog["A1"].get("phase") == "kick" and w.prog["A1"]["k_set"] is not None
    assert w.stats["A1"]["kick_t_approach"] and w.stats["A1"]["kick_t_approach"][0] <= 1.5
    # the ball moved away: called off
    w = build((1.0, 0.0))
    w.command("A1", dict(type="kick", speed=2.0))
    w.advance()
    w.place_ball(-1.0, 2.0)
    mujoco.mj_forward(w.m, w.d)
    w.advance()
    assert w.prog["A1"]["type"] == "stand" and w.stats["A1"]["kicks_cancelled"] == 1
    assert "moved" in [e for e in w.events if e["ev"] == "kick_cancelled"][-1]["why"]
    shas = []                                              # deterministic
    for _ in range(2):
        w = build((1.0, 0.3))
        w.command("A1", dict(type="kick", speed=2.0))
        run_steps(w, 100)
        shas.append(w.state_sha())
    assert shas[0] == shas[1]


def test_head_chain_and_look():
    """soccer-rc-11: the head camera's chain (game spec camera.head_chain, the state's cam_to_trunk)
    is MuJoCo's camera pose at any head angles; look_angles puts a point at the image centre; builtin_players has the
    same functions (the seat imports no simulator)."""
    import builtin_players as bp
    w = world()
    for y, p in ((0.0, 0.0), (0.0, 0.3), (0.7, -0.2), (-1.0, 0.8), (0.3, 0.35)):
        a, b = np.array(w.cam_to_trunk([y, p])), S.chain_cam_to_trunk(w.head_chain, y, p)
        assert np.abs(a - b).max() < 1e-5, (y, p, np.abs(a - b).max())
        assert np.abs(b - bp.chain_cam_to_trunk(w.head_chain, y, p)).max() < 1e-12
    for pt in ((2.0, 0.0, -0.5), (1.0, 1.0, -0.6), (5.0, -2.0, -0.57), (0.9, 0.2, -0.57)):
        a = S.look_angles(w.head_chain, np.array(pt), w.head_lo, w.head_hi)
        assert np.abs(a - bp.look_angles(w.head_chain, np.array(pt), w.head_lo, w.head_hi)).max() < 1e-12
        T = S.chain_cam_to_trunk(w.head_chain, *a)
        d = T[:3, :3].T @ (np.array(pt) - T[:3, 3])
        if np.all((a > w.head_lo + 1e-6) & (a < w.head_hi - 1e-6)):
            assert d[2] > 0 and abs(d[0] / d[2]) < 1e-3 and abs(d[1] / d[2]) < 1e-3, (pt, a, d)


def test_look_command_moves_the_head():
    """soccer-rc-11: `look` sets the head's request (angles, a field point, back to the hold) and leaves the body's
    command alone; a body command's `head` sets angles too; the goal moves at most speed x 20 ms per step; the skill
    layer holds the head at its goal against its weight (up to soccer-rc-10 the T1's pitch sagged to ~0.64 at a 0.30
    target); the state reports the angles, the goal and cam_to_trunk at the angles; the Engineer spec has no
    robot.head; a world without the diagnosis switch serves no true ball."""
    S.READY_S, ready = 1e9, S.READY_S
    try:
        w = S.World(seed=3, absent=[r for r in S.ROBOTS if r != "A2"])
    finally:
        S.READY_S = ready
    r = w.rob["A2"]
    w.place("A2", 0.0, 0.0, 0.0)
    run_steps(w, 100)
    q = w.d.qpos[r.jq[r.head]]
    assert abs(q[1] - S.HEAD_HOLD[1]) < 0.06 and abs(q[0]) < 0.06, q          # held where asked
    w.command("A2", {"type": "walk", "v": [0.2, 0.0, 0.0]})
    w.command("A2", {"type": "look", "yaw": 0.8, "pitch": 0.7, "speed": 1.0})
    assert w.prog["A2"]["type"] == "walk"                                      # the body's command goes on
    g0 = w.head_goal["A2"].copy()
    run_steps(w, 1)
    assert np.all(np.abs(w.head_goal["A2"] - g0) <= 1.0 * S.CONTROL_DT + 1e-9)
    run_steps(w, 100)
    st = w.self_state("A2")
    assert st["head"]["goal"] == [0.8, 0.7] and st["head"]["look"] == "angles", st["head"]
    assert abs(st["head"]["yaw"] - 0.8) < 0.2 and abs(st["head"]["pitch"] - 0.7) < 0.2, st["head"]   # walking: the soft head PD
    C = S.chain_cam_to_trunk(w.head_chain, st["head"]["yaw"], st["head"]["pitch"])
    assert np.abs(np.array(st["head"]["cam_to_trunk"]) - C).max() < 1e-5
    assert "diag_ball" not in st
    w.command("A2", {"type": "look", "pitch": 2.5})                           # clipped; the yaw request kept
    assert w.look["A2"]["q"][0] == 0.8 and w.look["A2"]["q"][1] == w.head_hi[1]
    w.command("A2", {"type": "stand", "head": [-0.5, 0.2]})
    assert w.prog["A2"]["type"] == "stand" and list(w.look["A2"]["q"]) == [-0.5, 0.2]
    w.command("A2", {"type": "look", "at": [1.0, 0.0]})                       # a field point ahead
    run_steps(w, 60)
    st = w.self_state("A2")
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, r.quat(w.d))
    C = np.array(st["head"]["cam_to_trunk"])
    pc = C[:3, :3].T @ (R.reshape(3, 3).T @ (w.look["A2"]["p"] - w.d.qpos[r.rq:r.rq + 3]) - C[:3, 3])
    assert st["head"]["look"] == "at" and st["head"]["pitch"] > 0.5, st["head"]
    assert pc[2] > 0 and abs(pc[0] / pc[2]) < 0.2 and abs(pc[1] / pc[2]) < 0.2, pc   # the point near the image centre
    w.command("A2", {"type": "look"})                                          # back to the hold
    run_steps(w, 60)
    assert w.look["A2"] is None and np.allclose(w.head_goal["A2"], S.HEAD_HOLD)
    m = P.SPORT.build(dataclasses.replace(cfg("duel"), action_level="low"))
    assert "head" not in P.SPORT.spec(m.cfg, "A", m)["robot"]
    m = P.SPORT.build(cfg("duel"))
    sp = P.SPORT.spec(m.cfg, "A", m)
    assert sp["robot"]["head"]["range_rad"] == [[round(float(a), 4), round(float(b), 4)]
                                               for a, b in zip(m.w.head_lo, m.w.head_hi)]
    assert sp["robot"]["head"]["speed_max_rad_s"] == [round(x, 2) for x in S.HEAD_SPEED_MAX]
    assert set(sp["camera"]["head_chain"]) == {"T_trunk_yaw", "yaw_axis", "T_yaw_pitch", "pitch_axis", "T_pitch_cam"}
    lay = P.SPORT.action_layer("high")
    cmd = lay.parse("A", {"type": "look", "yaw": 0.3, "entity": "2"}, m, {})
    assert m.apply("A", cmd)["robot"] == 2 and m.w.look["A2"]["mode"] == "angles"
    cmd = lay.parse("A", {"type": "walk", "v": [0.1, 0, 0], "head": [0.1, 0.5], "entity": "3"}, m, {})
    m.apply("A", cmd)
    assert list(m.w.look["A3"]["q"]) == [0.1, 0.5] and m.w.prog["A3"]["type"] == "walk"


def test_engineer_plan_and_robust_fusion():
    """skill_walk.SkillPlan's first row is SkillWalk.step's on the same state, its later rows come from
    predicted states, and its policy state rolls back to the step of the next state; Reference.fuse drops a detection
    far from the ball track or from the other robots' and weights the rest by range."""
    import builtin_players as bp
    import skill_walk as SW
    w = world()
    st = dict(w.self_state("A2", team_frame=False), **w.joint_state("A2", team_frame=False))
    ranges = [[float(a), float(b)] for a, b in zip(w._jlo["A2"], w._jhi["A2"])]
    a, b = SW.SkillWalk(S.BODY_NAME, ranges), SW.SkillPlan(S.BODY_NAME, ranges)
    rows = b.plan(st, [0.2, 0.0, 0.0], 100, 4)
    assert len(rows) == 4 and np.allclose(rows[0], a.step(st, [0.2, 0.0, 0.0]))
    after_100 = b.snaps[100]
    b.plan(st, [0.2, 0.0, 0.0], 101, 4)                      # the next state is step 101: back to the policy after row 100
    c = SW.SkillPlan(S.BODY_NAME, ranges)
    c._load(after_100)
    assert np.allclose(b.snaps[101][0], (c.step(st, [0.2, 0.0, 0.0]), c.loco.act)[1])
    wj = world(joint=("A",))                                  # a late plan (k0 past) acts from its row for this step
    base = np.array(wj.rest_q, float)
    rows = [list(base + 0.01 * i) for i in range(4)]
    wj.command("A2", {"type": "traj", "k0": wj.k - 2, "q": rows})
    assert np.allclose(wj._joint_targets("A2"), np.clip(rows[2], wj._jlo["A2"], wj._jhi["A2"]))
    p = SW.predict_state(dict(st, gyro=[0.0, 0.0, 1.0]), 0.1)
    assert abs(np.linalg.norm(p["trunk_quat"]) - 1.0) < 1e-9
    r = bp.Reference.__new__(bp.Reference)
    r.ball, r.ball_v = (np.array([1.0, 0.0]), 10.0), np.zeros(2)
    near, far = np.array([1.1, 0.0]), np.array([4.0, 2.0])
    got = r.fuse([(near, np.array([0.0, 0.0])), (far, np.array([3.0, 2.0]))], 10.1)
    assert np.allclose(got, near)                             # the far blob is off the track
    r.ball = None
    got = r.fuse([(np.array([1.0, 0.0]), np.array([0.5, 0.0])), (np.array([1.3, 0.0]), np.array([5.0, 0.0])),
                  (np.array([6.0, 3.0]), np.array([6.0, 2.0]))], 0.0)
    assert 1.0 <= got[0] < 1.05 and abs(got[1]) < 1e-9      # the odd one out dropped, the near robot weighted most


def test_reference_tiles_in_worker_processes():
    """LATEACT 11-01: the x1 camera thread hands each robot's tile to a forked worker process (builtin_players.
    tile_processes): the worker decodes the frame, cuts its tile and returns what perceive_tile returns in the
    player's own process (the GIL of the seat process stays with the control thread)."""
    import base64
    import io
    from PIL import Image
    import builtin_players as bp
    m = P.SPORT.build(cfg("match"))
    ref = bp.Reference(P.SPORT.spec(m.cfg, "A", m), "A")
    st = world().self_state("A2")
    K = ref.K
    W, H = int(round(2 * K[0][2])), int(round(2 * K[1][2]))
    img = np.zeros((H, 3 * W, 3), np.uint8)
    img[:] = (40, 120, 40)                                    # turf
    yy, xx = np.mgrid[0:H, 0:3 * W]
    for cx, cy, r in ((W + W // 2, int(0.8 * H), 14), (W // 3, int(0.7 * H), 9)):
        disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        img[disc] = (235, 235, 235)                           # a white ball with dark patches
        img[disc & ((xx + yy) % 7 == 0)] = (20, 20, 20)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    png = base64.b64encode(buf.getvalue()).decode()
    pool = bp.tile_processes(ref, 2)
    assert pool is not None and pool.procs
    try:
        for i in range(3):
            rect = (0, H, i * W, W)
            here = ref.perceive_tile(st, np.ascontiguousarray(img[:, i * W:(i + 1) * W]), None)
            there = list(pool.map(bp._tile_work, [(png, rect, st, None)]))[0]
            assert len(here[0]) == len(there[0]) and all(np.allclose(a, b) for a, b in zip(here[0], there[0]))
            assert (here[1] is None) == (there[1] is None) and (here[1] is None or np.allclose(here[1], there[1]))
    finally:
        pool.shutdown()


def test_engineer_worlds_need_no_skill_code():
    """10-30: an Engineer seat holds nothing of the platform's skills its toolkit does not declare, so the worlds
    its practice sandbox builds (opponent none: team B off the field; self: both teams at the joint level) run with
    the skill library unimportable; only robots on the skill layer load skills."""
    real, real_mod = sys.modules.get("skills"), S._SKL
    sys.modules["skills"] = None                     # `import skills` raises ImportError, as in such a seat
    S._SKL = None
    try:
        mcfg = MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=1, first="A", level=1,
                           action_level="low")
        dcfg = MatchConfig(sport="soccer_hsl", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
        for c in (P.SPORT.practice_config(mcfg, "A", "none", 3, None), P.SPORT.practice_config(dcfg, "A", "self", 3, None)):
            m = P.SPORT.build(c)
            assert all(v == {} for v in m.w.skl.values()), {r: list(v) for r, v in m.w.skl.items()}
            for _ in range(100):
                m.w.advance()
            st = m.observe("A")
            assert "walk" not in P.SPORT.spec(c, "A", m)["robot"]   # no skill-layer entries for an Engineer seat
            assert st is not None
        assert S._SKL is None                       # never imported
    finally:
        if real is None:
            sys.modules.pop("skills", None)
        else:
            sys.modules["skills"] = real
        S._SKL = real_mod


def _traj_rows_before(q):
    """plugin.JointLayer.parse's row check number by number (up to 11-01 the only path; soccer-rc-28: a finite value is
    taken whatever its size, the world clips it): the reference of the equivalence test."""
    rows = []
    for i, r in enumerate(q):
        row = []
        for j, x in enumerate(r):
            try:
                ok = not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))
            except OverflowError:
                ok = False
            if not ok:
                raise Refused(f"traj.q[{i}][{j}] must be a finite number")
            row.append(round(float(x), 5))
        rows.append(row)
    return rows


def test_traj_batch_check_equals_number_by_number():
    """LATEACT 11-01: plugin.traj_rows checks a traj's rows as one array; on 20 000 random batches (valid values,
    ints, values at and past +-3.3 (taken since soccer-rc-28), NaN, inf, bools, None, strings, NumPy scalars, huge
    ints; 1-50 rows) it returns
    the same rows (bit for bit, same types) or raises the same refusal as the number-by-number check it replaces, and
    JointLayer.parse gives the same command."""
    import random
    rng = random.Random(11)

    def value():
        u = rng.random()
        if u < 0.80:
            return rng.uniform(-3.3, 3.3) * rng.choice((1.0, 1.0, 0.999999, 1e-7))
        return rng.choice([3.3, -3.3, 3.3000001, -3.30001, 3, -2, 0, 4, float("nan"), float("inf"), -float("inf"),
                           True, False, None, "1.0", np.float64(0.25), np.float32(1.5), np.int64(2), 10 ** 30,
                           -(10 ** 400), 1e300, 0.123456789, 2.000005, 1.234565])

    def outcome(f, q):
        try:
            return "ok", f(q)
        except Exception as exc:  # noqa: BLE001
            return type(exc).__name__, str(exc)

    for n in range(20000):
        rows = rng.choice((1, 2, 4, 16, 50))
        bad = rng.random() < 0.5
        q = [[(value() if bad and rng.random() < 0.02 else rng.uniform(-3.3, 3.3)) for _ in range(S.NJ)]
             for _ in range(rows)]
        a, b = outcome(_traj_rows_before, q), outcome(P.traj_rows, q)
        assert a[0] == b[0] and repr(a[1]) == repr(b[1]), (n, a, b)
        if a[0] == "ok":
            assert all(type(x) is float for r in b[1] for x in r)
    m = P.SPORT.build(dataclasses.replace(cfg("duel"), action_level="low"))
    layer = P.SPORT.action_layer("low")
    q = [[round(rng.uniform(-3.3, 3.3), 7) for _ in range(S.NJ)] for _ in range(50)]
    got = layer.parse("A", {"type": "traj", "k0": 3, "q": q, "entity": "1"}, m, {})
    assert got == {"type": "traj", "k0": 3, "q": _traj_rows_before(q), "entity": "1"}


def test_joint_rows_beyond_the_ranges_are_clipped_not_refused():
    """soccer-rc-28: a joints / traj row with values outside the
    joint ranges (the THS-F01 get-up rows: a shoulder at -3.4 rad) is taken and clipped to the ranges, as D13, the
    interface text, robot_sim and the GPU twin say (up to soccer-rc-27: HTTP 400 for |value| > 3.3); a non-finite value
    still refuses the whole command; the match's limiter, robot_sim.limit_row and the kit's CPU chain (the GPU twin's
    reference, bodies/gpu/chain.py CpuChain.limit) give the same row."""
    robot_sim, _ = _seat_lib()
    if os.path.join(HERE, "seat") not in sys.path:
        sys.path.insert(0, os.path.join(HERE, "seat"))
    from bodies.gpu.chain import Chain, CpuChain
    import make_robot_only as MRO
    m = P.SPORT.build(jcfg("duel"))
    jl = P.SPORT.action_layer("low")
    w = m.w
    lo, hi = w._jlo["A1"], w._jhi["A1"]
    assert float(np.abs(np.r_[lo, hi]).max()) < 3.3          # the T1's ranges: inside the old +-3.3 gate
    row = np.array(w.rest_q, float)
    row[::3] = -3.4
    row[1::5] = 7.5
    row[2] = 1e6
    cmd = jl.parse("A", dict(entity="1", type="joints", q=row.tolist()), m, {})
    assert cmd["q"] == [round(float(x), 5) for x in row]
    m.apply("A", cmd)
    w.advance()
    assert np.allclose(w.jrow["A1"], np.clip(row, lo, hi)) and m.refused.get("A", 0) == 0
    tcmd = jl.parse("A", dict(entity="1", type="traj", k0=w.k, q=[row.tolist(), (-row).tolist()]), m, {})
    m.apply("A", tcmd)
    w.advance()
    assert np.allclose(w.jrow["A1"], np.clip(row, lo, hi))
    w.advance()
    assert np.allclose(w.jrow["A1"], np.clip(-row, lo, hi))
    for bad in (float("nan"), float("inf"), -float("inf")):
        q = row.tolist()
        q[4] = bad
        refused(jl, m, "A", dict(entity="1", type="joints", q=q))
        refused(jl, m, "A", dict(entity="1", type="traj", q=[row.tolist(), q]))
    # one row limiter: the world's, robot_sim's and the CPU chain's (the GPU twin's numpy reference)
    sim = robot_sim.RobotSim(S.BODY_NAME)
    sim.reset()
    cc = CpuChain(sim.m, Chain.from_json(MRO.chain_path(S.BODY_NAME)))
    cc.reset()
    prev = np.array(sim.row, float)
    w.jrow["A1"] = prev.copy()
    odd = row.copy()
    odd[5], odd[9] = float("nan"), float("inf")
    w.jplan["A1"] = (w.k, odd.reshape(1, -1))
    got_world = w._joint_targets("A1")
    got_sim = sim.limit_row(odd)
    cc.row = prev.copy()
    got_chain = cc.limit(odd)[0]
    assert np.array_equal(got_world, got_sim), (got_world - got_sim)
    assert np.array_equal(got_sim, got_chain), (got_sim - got_chain)
    assert got_sim[5] == prev[5] and got_sim[9] == prev[9]


# ------------------------------------------------------------------------------------------------ soccer-rc-13 fixes
def _down(w, name, x=-3.0, y=0.0):
    """robot `name` on its back at (x, y), no referee's hand on it; one step later the referee has its fall"""
    r = w.rob[name]
    w.place(name, x, y, 0.0)
    w.d.qpos[r.rq:r.rq + 7] = [x, y, 0.12, math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]
    w.d.qvel[r.rv:r.rv + 6] = 0.0
    w.held.pop(name, None)
    mujoco.mj_forward(w.m, w.d)


def test_removed_while_fallen_lies_at_its_spot():
    """Fix A (11-02): a robot removed while fallen lies at its penalty spot supine along the touchline, the whole
    robot outside the field, spots BENCH_SPACING_M (1.6 m) apart; not held: the skill layer's get-up runs; standing
    UP_HOLD_S there it is held standing and released at its time; one that never gets up stays penalized past its time;
    a robot removed standing is placed standing as before; the joint level's rows act on its lying robot only."""
    w = world()
    spots = [w.bench_xy(r) for r in S.TEAM_ROBOTS["A"]]
    assert all(abs(abs(spots[i + 1][0] - spots[i][0]) - S.BENCH_SPACING_M) < 1e-9 for i in range(len(spots) - 1))
    assert S.BENCH_SPACING_M >= 1.6 - 1e-9 or S.N > 3
    for r in S.ROBOTS:
        if r not in ("A2", "A3"):
            w._penalize(r, "test", counts=False)
    w.ko, w.state, w.ready = None, "play", None
    w.place("A3", -3.0, 2.0, 0.0)
    _down(w, "A2")
    run_steps(w, 2)
    assert w.fallen["A2"] is not None
    w._incapable("A2", "incapable robot (test)")
    assert "A2" in w.lying and w.penalty["A2"] and w._pen_info("A2").get("lying") is True
    rb = w.rob["A2"]
    bx, by = w.bench_xy("A2")
    assert float(np.hypot(*(rb.xy(w.d) - (bx, by)))) < 1e-6 and rb.tilt(w.d) > math.radians(80)
    gy = [w.d.geom_xpos[g][1] for g in range(w.m.ngeom) if w._geom_robot.get(g) == "A2"]
    assert max(gy) < -S.HALF_W, max(gy)                         # the whole robot outside the field (team A: y < 0)
    w._penalize("A3", "test standing", counts=False)            # removed standing: stood up at its spot as before
    assert "A3" not in w.lying and w.rob["A3"].height(w.d) > S.UP_Z
    until = w.penalty["A2"]["until"]
    got = None
    for _ in range(int(20.0 / S.CONTROL_DT)):
        w.advance()
        if "A2" not in w.lying:
            got = w.k
            break
    if "getup" in w.skl["A2"]:                                 # the frozen get-up stands it up at the spot
        assert got is not None and [e for e in w.events if e["ev"] == "got_up_at_bench"]
        assert w.penalty["A2"] and w.rob["A2"].height(w.d) > S.UP_Z
        for _ in range(until - w.k + int(5.0 / S.CONTROL_DT)):   # (dropped balls meanwhile: set pauses the time)
            if w.stopped:
                w.resume()
            w.advance()
            if w.penalty["A2"] is None:
                break
        assert w.penalty["A2"] is None and [e for e in w.events if e["ev"] == "penalty_over" and e["robot"] == "A2"]
        assert not [e for e in w.events if e["ev"] == "handler_assist"]   # got up by itself: no help, back at its time
    w2 = world()                                               # never gets up: penalized past its time
    for r in S.ROBOTS:
        if r != "A2":
            w2._penalize(r, "test", counts=False)
    w2.ko, w2.state, w2.ready = None, "play", None
    w2.skl["A2"].pop("getup", None)
    _down(w2, "A2")
    run_steps(w2, 2)
    w2._incapable("A2", "incapable robot (test)")
    until = w2.penalty["A2"]["until"]
    for _ in range(until - w2.k + 100):
        if w2.stopped:
            w2.resume()
        w2.advance()
    assert w2.penalty["A2"] and "A2" in w2.lying and w2._pen_info("A2")["remaining_s"] == 0.0
    m = P.SPORT.build(jcfg("duel"))                            # the joint level: rows act on its lying robot
    for r in S.ROBOTS:
        if r != "A2":
            m.w._penalize(r, "test", counts=False)
    m.w.ko, m.w.state, m.w.ready = None, "play", None
    _down(m.w, "A2")
    m.step()
    m.w._incapable("A2", "incapable robot (test)")
    assert "A2" in m.w.lying and m.why_not("A2") is None
    assert "k" in m.apply("A", {"type": "joints", "q": list(m.w.rest_q), "entity": "2"})
    m2 = P.SPORT.build(cfg("duel"))                            # the high level: its skill layer, commands refused
    for r in S.ROBOTS:
        if r != "A2":
            m2.w._penalize(r, "test", counts=False)
    m2.w.ko, m2.w.state, m2.w.ready = None, "play", None
    _down(m2.w, "A2")
    m2.step()
    m2.w._incapable("A2", "incapable robot (test)")
    assert "penalized" in (m2.why_not("A2") or "")


def test_handler_stands_up_a_robot_lying_past_its_penalty():
    """soccer-rc-25 (11-04, option B; D10): a robot still lying at its penalty spot HANDLER_ASSIST_S (20 s) after
    its penalty time ran out is stood up there by its handler (event handler_assist) and serves HANDLER_EXTRA_S (30 s)
    more off the field, then re-enters as any removed robot (up to soccer-rc-22 it lay there until the half's end)."""
    dt = S.CONTROL_DT
    w = world()
    for r in S.ROBOTS:
        if r != "A2":
            w._penalize(r, "test", counts=False)
    w.ko, w.state, w.ready = None, "play", None
    w.skl["A2"].pop("getup", None)                              # it never gets up by itself
    _down(w, "A2")
    run_steps(w, 2)
    w._incapable("A2", "incapable robot (test)")
    until = w.penalty["A2"]["until"]
    for _ in range(until - w.k + int((S.HANDLER_ASSIST_S - 0.5) / dt)):
        if w.stopped:
            w.resume()
        w.advance()
    assert "A2" in w.lying and w.penalty["A2"] and not [e for e in w.events if e["ev"] == "handler_assist"]
    for _ in range(int(1.0 / dt)):
        if w.stopped:
            w.resume()
        w.advance()
    ev = [e for e in w.events if e["ev"] == "handler_assist"]
    assert len(ev) == 1 and ev[0]["robot"] == "A2" and abs(ev[0]["overdue_s"] - S.HANDLER_ASSIST_S) < 0.05
    assert ev[0]["extra_s"] == S.HANDLER_EXTRA_S
    assert "A2" not in w.lying and w.penalty["A2"] and w.rob["A2"].height(w.d) > S.UP_Z     # standing at its spot
    assert abs(w._pen_info("A2")["remaining_s"] - (S.HANDLER_EXTRA_S - 0.5)) < 0.1
    for _ in range(int((S.HANDLER_EXTRA_S + 2 * S.SET_S + 1.0) / dt)):
        if w.stopped:
            w.resume()
        w.advance()
        if w.penalty["A2"] is None:
            break
    back = [e for e in w.events if e["ev"] == "penalty_over" and e["robot"] == "A2"]
    assert w.penalty["A2"] is None and back, (w.state, w._pen_info("A2"), [e["ev"] for e in w.events[-15:]])
    sets = sum(1 for e in w.events if e["ev"] == "set" and ev[0]["k"] < e["k"] < back[-1]["k"])
    assert abs((back[-1]["k"] - ev[0]["k"]) * dt - S.HANDLER_EXTRA_S - sets * S.SET_S) < 0.05   # (set: time stands)


def test_lying_robot_cleared_at_half_time():
    """A robot lying at its spot when the half ends is placed by the handlers as every robot (penalties end)."""
    with half(3.0):
        w = world()
        w.skl["A2"].pop("getup", None)
        w.ko, w.state, w.ready = None, "play", None
        _down(w, "A2")
        run_steps(w, 2)
        w._incapable("A2", "incapable robot (test)")
        assert "A2" in w.lying
        for _ in range(int(10 / S.CONTROL_DT)):
            if w.stopped:
                break
            w.advance()
        assert w.stopped and w.stopped["kind"] == "half_time"
        assert "A2" not in w.lying and w.penalty["A2"] is None and w.rob["A2"].height(w.d) > S.UP_Z


def test_quick_rise_and_fall_is_one_attempt():
    """Fix C (11-02): a re-rise within ATTEMPT_MERGE_S of a sink-back is the same attempt; lying ATTEMPT_MERGE_S
    after it fails it."""
    w = _alone(x=-3.0)
    _down(w, "A1")
    run_steps(w, 2)
    rb = w.rob["A1"]

    def rise(dz, n=10):
        for _ in range(n):
            w.d.qpos[rb.rq + 2] += dz / n
            w.d.qvel[rb.rv:rb.rv + 6] = 0.0
            mujoco.mj_forward(w.m, w.d)
            w._fall_step("A1")
            w.k += 1

    def lie(s):
        for _ in range(int(round(s / S.CONTROL_DT))):
            w._fall_step("A1")
            w.k += 1
    h = S.ATTEMPT_RISE_M + 0.05
    for _ in range(5):                                         # five bounces 0.4 s apart: one attempt, no failure
        rise(h)
        rise(-h)
        lie(0.2)
    f = w.fall["A1"]
    assert f["attempts"] == 1 and f["failed"] == 0 and not w.penalty["A1"], f
    lie(S.ATTEMPT_MERGE_S)
    assert w.fall["A1"]["failed"] == 1 and w.fall["A1"]["attempt"] is None


def test_fallen_robot_against_the_goal_is_not_leaving_the_field():
    """Fix C (game.tex 563 "walks into the goal"): a fallen robot against the goalposts / net is left to the fall rules;
    a standing one is still removed after GOAL_STUCK_S."""
    for fallen in (True, False):
        w = _alone(x=-3.0)
        w.skl["A1"].pop("getup", None)
        for _ in range(int((S.GOAL_STUCK_S + 1.0) / S.CONTROL_DT)):
            w.goal_contact_k["A1"] = w.k + 1                   # (touching the net every step)
            if fallen:
                w.fallen["A1"] = w.fallen["A1"] if w.fallen["A1"] is not None else w.k
            w.advance()
            if w.penalty["A1"]:
                break
        why = (w.penalty["A1"] or {}).get("why", "")
        assert ("against the goal" in why) == (not fallen), (fallen, why)


def test_pushed_over_call_needs_contact_force():
    """11-02: a pushed-over call needs PUSH_IMPULSE_NS (60 N s) of contact between the two in the last
    PUSH_WINDOW_S; the opponent's approach speed alone is not enough."""
    from collections import deque
    for imp, called in ((S.PUSH_IMPULSE_NS - 1.0, False), (S.PUSH_IMPULSE_NS + 1.0, True)):
        w = world()
        w.ko, w.state, w.ready = None, "play", None
        key = ("A2", "B2")
        w.contact_opp[key] = dict(k0=w.k - 10, k=w.k, va=0.0, vb=10 * 0.6, n=10, pa=np.zeros(2), pb=np.zeros(2))
        n = int(round(S.PUSH_WINDOW_S / S.CONTROL_DT))
        w.push_imp[key] = deque([imp / n] * n, maxlen=n)
        assert abs(w.contact_impulse("B2", "A2") - imp) < 1e-9
        w.fallen["A2"] = w.k
        w._judge_push("A2")
        assert bool(w.penalty["B2"]) == called and (not called or "pushing (A2 fell)" in w.penalty["B2"]["why"])


def test_contact_impulse_is_measured():
    """the referee's contact impulse between opponents: two robots pressed together carry it, apart none"""
    w = world()
    w.ko, w.state, w.ready = None, "play", None
    for r in S.ROBOTS:
        if r not in ("A2", "B2"):
            w._penalize(r, "test", counts=False)
    w.place("A2", 0.0, 0.0, 0.0)
    w.place("B2", 0.35, 0.0, math.pi)
    mujoco.mj_forward(w.m, w.d)
    w.command("A2", dict(type="walk", v=list(S.walk_api([0.3, 0.0, 0.0]))))   # A2 walks into B2
    most = 0.0
    for _ in range(100):
        w.advance()
        most = max(most, w.contact_impulse("A2", "B2"))
    assert most > 10.0, most
    w.place("B2", 3.0, 0.0, math.pi)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, int(S.PUSH_WINDOW_S / S.CONTROL_DT) + 2)
    assert w.contact_impulse("A2", "B2") == 0.0


def test_no_review_after_a_dropped_ball():
    """11-02: a dropped ball (global game stuck) gives no review (the play goes on at once); goals, half time and
    full time keep theirs."""
    m = P.SPORT.build(cfg("duel"))
    w = m.w
    w.ko, w.state, w.ready = None, "play", None
    w._stop("global_game_stuck", "dropped")
    ph = m.phase()
    assert ph.state == P.UNIT_OVER and tuple(ph.review) == ()
    m.resume()
    w.ko, w.state, w.ready = None, "play", None
    w._stop("goal", "kickoff", team="A")
    assert tuple(m.phase().review) == tuple(m.cfg.seats)
    m.resume()
    w._stop("half_time", "half")
    assert tuple(m.phase().review) == tuple(m.cfg.seats)


def test_team_reference_tracks_every_teammate_and_calibrates_its_odometry():
    """soccer-rc-16: in the team formats the camera reference (one robot per seat) keeps every
    teammate's latest message (3 v 3: two; up to soccer-rc-15 only the latest speaker), takes their reported distances to
    the ball for the striker choice, prefers its own fresh ball sighting to a teammate's, drops a detection on its own
    body, and takes the gyro bias it measures while standing off its dead-reckoned heading."""
    import builtin_players as bp
    m = P.SPORT.build(jcfg("team", seed=5))
    ref = bp.Reference(P.SPORT.spec(m.cfg, "A2", m), "A2")
    assert ref.team_fmt and ref.robots == ["2"] and ref.self_reject
    now = {"t_sim": 10.0, "step": 500, "referee": {"state": "play"}, "team_messages": [
        {"from": "A1", "k": 495, "text": json.dumps({"r": "1", "p": [-6.5, 0.0, 0.0], "f": 0, "b": None, "bt": None,
                                                    "s": 0, "t": 9.9, "d": None})},
        {"from": "A3", "k": 498, "text": json.dumps({"r": "3", "p": [1.0, 1.0, 0.0], "f": 0, "b": [1.5, 1.0],
                                                    "bt": 9.95, "s": 0, "t": 9.96, "d": 0.5})}]}
    ref.own = (np.array([2.0, 0.0]), 9.9)                    # its own sighting 0.1 s old
    ref.ball = ref.own
    ref._perceive_apply(now, now, 500, 10.0, [], [])
    assert set(ref.mates) == {"1", "3"} and set(ref.mate_pos(now)) == {"1", "3"}
    assert np.allclose(ref.ball[0], [2.0, 0.0])              # the own fresh sighting is kept
    ref.own = ref.ball = (np.array([2.0, 0.0]), 9.0)         # 1 s old: the teammate's newer one is taken
    ref._perceive_apply(now, now, 500, 10.0, [], [])
    assert np.allclose(ref.ball[0], [1.5, 1.0]) and ref.ball_v is None
    mine = {"2": np.array([-1.0, 0.0]), "3": np.array([1.0, 1.0])}
    assert ref.role("2", mine, np.array([0.0, 0.0]), None) == "support"   # "3" reports 0.5 m, robot 2 is 1 m off
    assert not ref.i_strike
    # the own body: a ground point within SELF_BODY_M of the robot is never the ball
    st = dict(m.observe("A2")["robots"]["2"], pose={"x": -1.0, "y": 0.0, "yaw": 0.0})
    st["imu"] = dict(st["imu"], yaw=0.0)
    assert bp.SELF_BODY_M == 0.22
    # dead reckoning: a robot standing 30 s whose odometry turns by a gyro bias of 0.01 rad/s, then walking 30 s
    ref = bp.Reference(P.SPORT.spec(m.cfg, "A2", m), "A2")
    n = len(m.observe("A2")["robots"]["2"]["joint_pos"])
    assert len(ref.leg_idx) == 12, ref.leg_idx                # the T1's legs: 2 x 6 joints
    bias, x, y = 0.01, 0.0, 0.0
    for k in range(3000):
        t = k * 0.02
        walk = k >= 1500 or 200 <= k < 400                    # straight ahead: the odometry along its own heading
        if walk:
            x, y = x + 0.5 * 0.02 * math.cos(bias * t), y + 0.5 * 0.02 * math.sin(bias * t)
        q = [0.2 * math.sin(0.3 * k) if walk else 0.0] * n    # walking: the legs move; at rest: still
        st = {"odometry": {"x": x, "y": y, "yaw": bias * t}, "fallen": False, "penalized": None, "imu": {},
              "joint_pos": q}
        out = ref.localize({"t_sim": t, "step": k, "referee": {"period": 1, "state": "ready"}, "robots": {"2": st}})
    yaw = out["robots"]["2"]["pose"]["yaw"]
    start = ref.START_SPOT(2)
    assert abs(ref.bias_rate("2") - bias) < 1e-3, ref.bias_rate("2")
    assert abs(bp.wrap(yaw - start[2])) < 0.03, yaw              # uncorrected: 0.6 rad off
    assert abs(out["robots"]["2"]["pose"]["y"] - (start[1] + 17.0)) < 0.5   # walked 2 + 15 m along the start heading
    # with the state's gyro (the joint level): the bias against the gyro's rate, also while the robot turns and walks
    ref = bp.Reference(P.SPORT.spec(m.cfg, "A2", m), "A2")
    rate, oyaw = 0.3, 0.0
    for k in range(3000):
        t = k * 0.02
        oyaw += (rate + bias) * 0.02
        st = {"odometry": {"x": 0.01 * k, "y": 0.0, "yaw": oyaw}, "fallen": False, "penalized": None, "imu": {},
              "joint_pos": [0.2 * math.sin(0.3 * k)] * n, "gyro": [0.0, 0.0, rate], "trunk_quat": [1.0, 0.0, 0.0, 0.0]}
        out = ref.localize({"t_sim": t, "step": k, "referee": {"period": 1, "state": "ready"}, "robots": {"2": st}})
    assert abs(ref.bias_rate("2") - bias) < 1e-3, ref.bias_rate("2")
    yaw = out["robots"]["2"]["pose"]["yaw"]
    assert abs(bp.wrap(yaw - (start[2] + rate * 2999 * 0.02))) < 0.03, yaw        # uncorrected: 0.6 rad off
    assert ref.BENCH_SPOT(3)[0] - ref.BENCH_SPOT(2)[0] == min(1.6, (bp.HALF_L - bp.PEN_MARK - 0.2) / 2)
    # down: the heading follows the attitude turned by the gyro (a turn about the vertical; lying on the back, the body's
    # x axis points up: a body rate about it turns the heading, where the heading's rate formula is singular)
    one = (1.0, 0.0, 0.0, 0.0)
    assert abs(bp.gyro_heading(0.3, one, (0, 0, 1.0), one, (0, 0, 1.0), 0.1) - 0.4) < 1e-9
    back = (math.cos(math.pi / 4), 0.0, -math.sin(math.pi / 4), 0.0)          # pitched -90 deg: lying on its back
    assert abs(bp.gyro_heading(0.3, back, (1.0, 0, 0), back, (1.0, 0, 0), 0.1) - 0.4) < 1e-6


def test_team_match_engineer_seat_practices_with_all_three_robots():
    """soccer-rc-24: a seat of the Engineer team_match (one robot) gets practice worlds as the coach
    formats: opponent none / practice_player / self, team A's three robots in team A's frame; the official levels are
    still refused; the 6-seat team format too (soccer-rc-27), a side B seat in team A's frame."""
    seats = ("A1", "A2", "A3")
    tcfg = MatchConfig(sport="soccer_hsl", format="team_match", seats=seats, seed=1, first="A", level=2,
                       action_level="low", sides={s: "A" for s in seats})
    for opp in ("L2", "reference"):
        try:
            P.SPORT.practice_config(tcfg, "A2", opp, 0, None)
            raise AssertionError(f"practice opponent {opp} must be refused")
        except Refused:
            pass
    c_none = P.SPORT.practice_config(tcfg, "A2", "none", 5, None)
    assert c_none.format == "match" and c_none.seats == ("A",) and c_none.seed == P.SPORT.PRACTICE_SEED_BASE + 5
    m = P.SPORT.build(c_none)
    assert m.no_opponent and set(m.w.joint) == set(S.TEAM_ROBOTS["A"])
    c_self = P.SPORT.practice_config(tcfg, "A3", "self", 5, None)
    assert c_self.format == "duel" and P.SPORT.practice_seats(c_self, "A3") == ("A", "B")
    six = MatchConfig(sport="soccer_hsl", format="team", seats=seats + ("B1", "B2", "B3"), seed=1, first="A",
                      action_level="low", sides={**{s: "A" for s in seats}, "B1": "B", "B2": "B", "B3": "B"})
    c_b2 = P.SPORT.practice_config(six, "B2", "none", 0, None)    # soccer-rc-27: the 6-seat team
    assert c_b2.format == "match" and c_b2.seats == ("A",)          # duel's seats practise as team A too, any side
    assert P.SPORT.practice_seats(P.SPORT.practice_config(six, "B1", "self", 0, None), "B1") == ("A", "B")


if __name__ == "__main__":
    import time
    for name, f in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            t = time.time()
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
