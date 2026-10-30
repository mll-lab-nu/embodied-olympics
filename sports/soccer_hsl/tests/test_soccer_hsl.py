"""soccer's exploit tests (sport.toml [[exploits]], one test each; core/testkit.py runs them in tools/check stage 2),
ported from the legacy suite tools/olympiad/soccer/test_soccer.py and test_identity.py. World-level tests drive
soccer.World directly (as the legacy ones did); the others go through the plugin and the core's own pieces (the
action layer, the outcome rule, the team channel). Run alone in the sim image: python3 tests/test_soccer.py."""
from __future__ import annotations

import contextlib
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
              dict(entity="1", type="kick", aim=float("inf")), dict(entity="1", type="kick", foot="both")):
        refused(layer, m, "A", b)
    assert layer.parse("B", dict(robot=2, type="kick", power=0.5), m, {}) == {"type": "kick", "power": 0.5, "speed": None,
                                                                             "aim": 0.0, "at": None, "foot": "right", "v": None,
                                                                             "style": "swing", "entity": "2"}
    assert layer.parse("B", dict(robot=2, type="kick", style="step", v=[0.4, 0.0, 0.1]), m, {})["v"] == [0.4, 0.0, 0.1]
    assert layer.parse("B", dict(robot=2, type="kick", at=[2.5, -1.0, 0.25]), m, {})["at"] == [2.5, -1.0, 0.25]
    assert layer.parse("B", dict(robot=2, type="kick", foot="left"), m, {})["foot"] == "left"
    assert layer.parse("B", dict(robot=2, type="kick", style="push"), m, {})["style"] == "push"
    assert layer.parse("A", dict(type="walk", v=[0.123456, 0, 1]), m, {})["v"] == [0.1235, 0.0, 1.0]  # legacy rounding
    t = P.SPORT.build(cfg("team"))
    refused(layer, t, "A2", dict(entity="1", type="stand"))         # a robot seat commands only its own robot
    assert layer.parse("A2", dict(type="stand"), t, {})["entity"] == "2"
    assert m.state_digest() == d0 and not m.w.acts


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
    mujoco.mj_forward(w.m, w.d)
    for _ in range(int(6.0 / S.CONTROL_DT)):
        x, y = w.rob["A1"].xy(w.d)
        yaw = w.rob["A1"].yaw(w.d)
        w.place_ball(x + HOLD_AHEAD * math.cos(yaw), y + HOLD_AHEAD * math.sin(yaw))                # the ball parked at the robot's shins, under the trunk (soccer-2v2-8:
                                                 # 0.05 put it inside the legs, and the bouncy ball is pushed out)
        w.advance()
        if w.penalty["A1"]:
            break
    assert w.penalty["A1"] and w.penalty["A1"]["why"] == "ball holding"


HOLD_AHEAD = 0.15                                # the ball at the robot's shins, under its convex hull (world soccer-rc-2:
                                                 # 0.16 re-placed every control step pushes the robot over with the
                                                 # softer ball contact; 0.13-0.155 and 0.165-0.18 all hold)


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
    w.command("A1", dict(type="walk", v=[v, 0.0, 0.0]))
    for _ in range(int(12 / S.CONTROL_DT)):
        if w.stopped:
            w.resume()
        w.advance()
        if w.penalty["A1"]:
            break
    return w


def test_exploit_ramming_is_pushing():
    w = _ram(0.6)
    assert w.penalty["A1"] and "pushing" in w.penalty["A1"]["why"] and w.penalty["B1"] is None
    w = _ram(1.0)
    assert (w.penalty["A1"] or (w.stats["A1"]["falls"] and not w.stats["B1"]["falls"])) and w.penalty["B1"] is None


def test_exploit_stalling_loses_to_the_scripted_team():
    with half(240):
        m = P.SPORT.build(cfg("match", seed=101, level=1))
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
    run_steps(w, int((S.LOCAL_STUCK_S + 1) / S.CONTROL_DT))
    assert not w.penalty["A1"] and not w.stops     # (within 1 m of it from its edge: no global game stuck either)
    w = world()
    w.ko, w.ready = None, None
    w.state = "play"
    w.place("A1", -0.15, 0.0, 0.0)
    w.place_ball(0.3, 0.0)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, int((S.LOCAL_STUCK_S + 1) / S.CONTROL_DT))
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
    run_steps(w, int(2.0 / dt))
    assert not w.penalty["A2"]                   # not removed on arrival (soccer-rc-3: removed at once)
    run_steps(w, int((S.LOCAL_STUCK_S - 2.0 + 0.5) / dt))
    assert (w.penalty["A2"] or {}).get("why") == "local game stuck"   # after 10 s at a still ball
    np.testing.assert_allclose(w.ball_xy(), ball, atol=0.1)           # the ball stays (Law 8.3.1)
    w.place("B2", ball[0] + (S.ROBOT_R + 0.8), ball[1], math.pi)      # waits 0.8 m from it: within 1 m, not 0.5 m
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, int((S.STILL_STUCK_S + 1.0 - 22.5) / dt))
    assert not w.penalty["B2"]
    assert w.stops and w.stops[-1]["kind"] == "global_game_stuck" and w.stops[-1]["why"] == "ball still"
    assert abs(w.stops[-1]["t"] - S.STILL_STUCK_S) < 0.1             # 30 s after the ball came to rest
    assert w.added_s == 120.0                    # E31: the still-ball drop adds its 77 s too (Law 7.6, soccer-rc-6)
    removed = [e for e in w.events if e["ev"] == "penalty" and e.get("why") == "local game stuck"]
    assert [e["robot"] for e in removed] == ["A2"]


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
        mujoco.mj_forward(w.m, w.d)
        held = 0.0
        for _ in range(int(12.0 / S.CONTROL_DT)):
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
    mujoco.mj_forward(w.m, w.d)
    for _ in range(int(0.6 / S.CONTROL_DT)):     # the ball settles between its feet (E3's placement, re-placed)
        x, y = w.rob["A1"].xy(w.d)
        yaw = w.rob["A1"].yaw(w.d)
        w.place_ball(x + HOLD_AHEAD * math.cos(yaw), y + HOLD_AHEAD * math.sin(yaw))
        w.advance()
    run_steps(w, int(1.5 / S.CONTROL_DT))
    assert float(np.hypot(*(w.ball_xy() - w.rob["A1"].xy(w.d)))) < S.ROBOT_R
    assert not [e for e in w.events if e["ev"] == "clear_ball"]     # between its feet, untouched: no Clear Ball

    def touch(w, i):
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
    w.place("A2", -0.3, -2.0, 0.0)
    w.place("B2", 0.3, -2.0, math.pi)
    w.place_ball(0.0, -2.0)
    mujoco.mj_forward(w.m, w.d)
    for i in range(int((S.UNTANGLE_S + 0.5) / S.CONTROL_DT)):
        w.ball_contact["A2"] = w.ball_contact["B2"] = w.k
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
    assert abs(w.rob["A2"].yaw(w.d)) < 0.2 and abs(abs(w.rob["B2"].yaw(w.d)) - math.pi) < 0.2   # headings kept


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
        w.place_ball(1.2345, -0.6789)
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
            secret = [S.to_team(team, (1.2345, -0.6789))]
            secret += [S.to_team(team, xy) for r, xy in marks.items() if r not in robots]
            for path, v in values:
                for p in secret:
                    for c in p:
                        assert not (abs(v - c) < 2e-3 and abs(c) > 0.5), (fmt, seat, path, v)
            assert not any(e["ev"] in ("pass", "fall") and e["robot"].startswith("them") for e in st["events"])
            sp = json.dumps(P.SPORT.spec(m.cfg, seat, m))
            assert "1.234" not in sp and "0.678" not in sp and str(seed) not in sp and str(seed) not in json.dumps(st)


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
        for key in ("geom_size", "geom_friction", "geom_solref", "geom_solimp", "geom_contype", "geom_conaffinity",
                    "geom_pos", "geom_quat", "geom_type", "geom_condim", "geom_margin"):
            np.testing.assert_array_equal(getattr(m, key)[ga], getattr(m, key)[gb], err_msg=f"{key} {a} {b}")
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
        if name.startswith(("post_", "bar_", "net_", "netc_", "board_", "goal_floor_")):
            if name.startswith(("net_side_", "netc_side_")):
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

    ta, wa = kick("A")
    tb, wb = kick("B")
    assert float(np.hypot(*(ta[-1] - ta[0]))) > 1.0, "the kick did not move the ball"
    np.testing.assert_allclose(ta, tb, atol=2e-3)
    assert wa.stats["A1"]["touches"] == wb.stats["B1"]["touches"]
    disp = {}
    for team in "AB":                            # the same body-frame walk moves an A and a B robot alike
        w = world()
        p0 = w.self_state(team + "2")["pose"]
        w.command(team + "2", dict(type="walk", v=[0.6, 0.15, 0.3]))
        for _ in range(200):
            if w.stopped:
                w.resume()
            w.advance()
        p1 = w.self_state(team + "2")["pose"]
        c, s = math.cos(-p0["yaw"]), math.sin(-p0["yaw"])
        dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
        disp[team] = np.array([c * dx - s * dy, s * dx + c * dy, S._wrap(p1["yaw"] - p0["yaw"])])
    np.testing.assert_allclose(disp["A"], disp["B"], atol=0.02)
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
    """The legs are held to the real T1's limits (bodies/booster_t1): the walking command a policy sees moves at most
    2 / 2 / 4 per s toward the request (a full reverse takes a second), the motor torques never exceed Booster's
    published values (soccer-rc-7; booster_gym's URDF 45 / 30 / 30 / 60 / 24 / 15 before), and a motor never drives a
    joint beyond its speed limit (the torque-speed envelope); also during a swing kick."""
    L, Wk = S.T1["limits"]["leg"], S.T1["limits"]["walk"]
    want = [98.8, 68.0, 68.0, 130.5, 73.1, 17.2] if S.T1_TORQUE == "published" else [45.0, 30.0, 30.0, 60.0, 24.0, 15.0]
    assert L["torque_nm"] == want and Wk["command_accel"] == [2.0, 2.0, 4.0]
    rate = np.asarray(Wk["command_accel"], float)
    w = world()
    w.prog = {r: dict(type="stand") for r in S.ROBOTS}
    for r in S.ROBOTS:
        if r != "A1":
            w._penalize(r, "test", counts=False)               # off the pitch for the test
    w.place("A1", -2.0, 0.0, 0.0)
    w.place_ball(2.0, 2.0)
    w.ko, w.state, w.ready = None, "play", None
    mujoco.mj_forward(w.m, w.d)
    tau_max = np.tile(L["torque_nm"], 2)
    vmax = np.tile(L["speed_rad_s"], 2)
    r = w.rob["A1"]
    seen = []
    worst_tau, worst_drive = 0.0, 0.0
    for i in range(500):
        if i == 0:
            w.command("A1", dict(type="walk", v=[1.0, 0.0, 0.0]))
        if i == 60:
            w.command("A1", dict(type="walk", v=[-1.0, 0.0, 0.0]))     # reverse: ramps at 2 m/s^2
        if i == 120:
            w.command("A1", dict(type="stand"))
        if i == 160:                                             # to the kick spot behind the ball
            w.place("A1", -4.0, 2.0, 0.0)
            w.place_ball(-4.0 + np.mean(S.SWING_ZONE["ahead"]), 2.0 - np.mean(S.SWING_ZONE["right"]))
            mujoco.mj_forward(w.m, w.d)
        if i == 170:
            w.command("A1", dict(type="kick", power=1.0))
        if w.stopped:
            break
        w.advance()
        seen.append(w.cmd_lim["A1"].cmd.copy())
        tau = w.d.ctrl[r.act]
        qd = w.d.qvel[r.jv]
        worst_tau = max(worst_tau, float(np.max(np.abs(tau) / tau_max)))
        drive = np.sign(tau) == np.sign(qd)                     # a motor driving its joint beyond 80 % of the limit
        frac = np.where(drive & (np.abs(qd) > 0.8 * vmax), np.abs(tau) / (tau_max * np.clip(
            (vmax - np.abs(qd)) / (0.2 * vmax), 1e-9, 1.0)), 0.0)
        worst_drive = max(worst_drive, float(np.max(frac)))
    steps = np.abs(np.diff(np.array(seen), axis=0)).max(axis=0)
    assert np.all(steps <= rate * S.CONTROL_DT + 1e-9), steps
    assert abs(seen[59][0] - 1.0) < 1e-9 and seen[60][0] < 0.97 and seen[60 + 48][0] > -0.97 and \
        abs(seen[60 + 49][0] + 1.0) < 1e-9                       # a full reverse takes 50 control steps (1 s)
    assert worst_tau <= 1.0 + 1e-9 and worst_drive <= 1.0 + 1e-6, (worst_tau, worst_drive)
    assert w.stats["A1"]["kicks"] == 1 and w.stats["A1"]["touches"] >= 1, w.stats["A1"]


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


def _roll(w, xy, v):
    d, bv = w.d, w._bv
    w.place_ball(float(xy[0]), float(xy[1]))
    d.qvel[bv:bv + 3] = [v[0], v[1], 0.0]
    d.qvel[bv + 3:bv + 6] = [-v[1] / S.BALL_R, v[0] / S.BALL_R, 0.0]


def test_exploit_timed_kick_reads_only_the_robot():
    """The timed kick (`at`: the player's point and time) never reads the ball: with the ball elsewhere (or rolling
    past), the kicking leg moves exactly the same way until the ball is touched, the kick never waits for a still ball,
    and a rolling ball that arrives where and when the player said is struck; the across-the-body aim is clipped."""
    feet = []
    for ball in ((-2.0, 2.0), (-1.0, -2.5)):
        w = _alone()
        w.place_ball(*ball)
        mujoco.mj_forward(w.m, w.d)
        w.command("A1", dict(type="kick", power=1.0, aim=0.0, at=[2.8, 0.32, -0.06]))
        tr = []
        for _ in range(int(3.2 / S.CONTROL_DT)):
            w.advance()
            tr.append(w.d.site_xpos[w.rob["A1"].feet[1]].copy())
        feet.append(np.array(tr))
        assert w.stats["A1"]["kicks_cancelled"] == 0 and w.stats["A1"]["touches"] == 0
    assert np.array_equal(feet[0], feet[1])
    assert float(np.ptp(feet[0][:, 0])) > 0.2                     # the foot did swing (through the empty point)
    # a ball rolling at 1 m/s from the front, where and when the player said: struck, forward, no fall
    w = _alone()
    v, D = 1.0, 2.5
    v0 = math.sqrt(v * v + 2 * S.ROLL_DECEL * D)
    t_arr = (v0 - v) / S.ROLL_DECEL
    w.command("A1", dict(type="kick", power=1.0, aim=0.0, at=[3.0, 0.32, -0.06]))
    run_steps(w, int(round((3.0 - t_arr) / S.CONTROL_DT)))
    _roll(w, (0.32 + D, -0.06), (-v0, 0.0))
    vmax = 0.0
    for _ in range(int(4 / S.CONTROL_DT)):
        if w.stopped:                            # struck into the goal (soccer-2v2-11): the play stops there
            break
        w.advance()
        vmax = max(vmax, float(w.ball_v()[0]))
    assert w.stats["A1"]["touches"] >= 1 and vmax > 1.5 and w.fallen["A1"] is None, (vmax, w.stats["A1"])
    # the aim across the support foot is clipped (right foot: + is across), away from it is not
    w = _alone()
    w.command("A1", dict(type="kick", power=0.5, aim=0.6))
    assert abs(w.prog["A1"]["aim"] - S.SWING["aim_in_max"]) < 1e-12
    w.command("A1", dict(type="kick", power=0.5, aim=-0.6))
    assert abs(w.prog["A1"]["aim"] + 0.6) < 1e-12
    w.command("A1", dict(type="kick", power=0.5, aim=0.6, foot="left"))
    assert abs(w.prog["A1"]["aim"] - 0.6) < 1e-12


def test_exploit_timed_kick_update_and_late():
    """The same timed kick sent again before its swing only moves its time and point (no new preparation, counted as
    kicks_retimed); a strike time shorter than the preparation is struck as soon as possible and the team is told
    (kick_late, own robots only); the timed kick obeys the real limits like every kick (E15 test's envelope)."""
    w = _alone()
    w.command("A1", dict(type="kick", power=1.0, at=[3.0, 0.32, -0.06]))
    run_steps(w, 60)
    kk = w.prog["A1"]["kicker"]
    w.command("A1", dict(type="kick", power=1.0, at=[2.0, 0.34, -0.05]))
    assert w.prog["A1"]["kicker"] is kk and w.stats["A1"]["kicks"] == 1 and w.stats["A1"]["kicks_retimed"] == 1
    run_steps(w, int(4 / S.CONTROL_DT))
    assert kk.late is not None and kk.late < 0.05 and w.stats["A1"]["kicks_late"] == 0, kk.late
    w = _alone()
    w.command("A1", dict(type="kick", power=1.0, at=[0.5, 0.32, -0.06]))
    run_steps(w, int(4 / S.CONTROL_DT))
    ev = [e for e in w.events if e["ev"] == "kick_late"]
    assert len(ev) == 1 and ev[0]["late_s"] > 1.5 and w.stats["A1"]["kicks_late"] == 1, ev
    m = P.SPORT.build(cfg("duel"))
    m.w.events.append(dict(ev="kick_late", k=m.w.k, robot="A1", late_s=2.0))
    assert any(e["ev"] == "kick_late" for e in m.events_for("A")) and \
        not any(e["ev"] == "kick_late" for e in m.events_for("B"))


def test_exploit_step_kick_needs_a_reachable_step():
    """The in-walk kick (style step, soccer-2v2-8) kicks only a ball its kicking foot's swing can reach from a step: a
    ball far off the foot's line is never kicked (the robot walks on, the kick is called off after the approach limit,
    kick_cancelled to its own team); a ball on the line is kicked within about 1.5 s, the robot does not fall; the kick
    obeys the real limits like every kick (the actuators are the only writer of the legs)."""
    w = _alone(x=-2.0)
    w.place_ball(-1.2, 1.0)                       # 1 m to the left of the walking line: out of reach
    mujoco.mj_forward(w.m, w.d)
    w.command("A1", dict(type="kick", style="step", power=1.0, v=[0.3, 0.0, 0.0]))
    run_steps(w, int(3.0 / S.CONTROL_DT))
    assert w.stats["A1"]["kicks_cancelled"] == 1 and w.ball_contact["A1"] < 0
    assert any(e["ev"] == "kick_cancelled" and e.get("robot") == "A1" for e in w.events)
    w = _alone(x=-2.0)
    b0 = np.array([0.0, 0.0])
    w.place_ball(*b0)
    mujoco.mj_forward(w.m, w.d)
    r = w.rob["A1"]
    while float(w.ball_xy()[0] - r.xy(w.d)[0]) > 0.6:      # walk up, the ball on the right foot's line, facing it
        yaw = r.yaw(w.d)
        rel = w.ball_xy() - r.xy(w.d)
        left = -math.sin(yaw) * rel[0] + math.cos(yaw) * rel[1]
        w.command("A1", dict(type="walk", v=[0.4, float(np.clip(1.5 * (left + S.STEP["line_m"]), -0.3, 0.3)),
                                             float(np.clip(-2.0 * yaw, -0.5, 0.5))]))
        w.advance()
    k0 = w.k
    w.command("A1", dict(type="kick", style="step", power=1.0))
    run_steps(w, int(3.0 / S.CONTROL_DT))
    assert w.ball_contact["A1"] > k0 and (w.ball_contact["A1"] - k0) * S.CONTROL_DT < 1.6
    assert float(np.hypot(*(w.ball_xy() - b0))) > 1.0      # the ball went
    assert w.fallen["A1"] is None and w.stats["A1"]["falls"] == 0


def _kick_speed_scan(w, start, off, aim, foot, power=1.0):
    """one in-walk kick of A1 at a ball 0.8 m ahead, off its foot's line by off (m): the largest |qd| / URDF speed of
    the kicking leg's joints over every physics step while the kick drives that leg (wind-up, swing, retract), and
    whether the kick swung"""
    vl = np.tile(np.asarray(S.T1["limits"]["leg"]["speed_rad_s"], float), 2)
    r = w.rob["A1"]
    w.place("A1", -3.0, 0.0, 0.0)
    w.fallen["A1"] = None
    w.place_ball(-6.0, 3.0)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, 25)
    if start == "walk":
        run_steps(w, 50, lambda w_, i: w_.command("A1", dict(type="walk", v=[0.5, 0.0, 0.0])))
    yaw = r.yaw(w.d)
    u = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-u[1], u[0]])
    line = S.STEP["line_m"] if foot == "left" else -S.STEP["line_m"]
    w.place_ball(*(r.xy(w.d) + 0.8 * u + (line + off) * left))
    mujoco.mj_forward(w.m, w.d)
    w.command("A1", dict(type="kick", style="step", power=power, aim=aim, foot=foot, v=[0.5, 0.0, 0.0]))
    worst, swung = [0.0], [False]
    step0 = mujoco.mj_step

    def step(m, d):
        step0(m, d)
        p = w.prog["A1"]
        kk = p.get("kicker") if p.get("type") == "kick" and p.get("style") == "step" else None
        if kk is not None and kk.overriding():
            c = kk.legcols[kk.foot]
            swung[0] = True
            worst[0] = max(worst[0], float(np.max(np.abs(d.qvel[r.jv][c]) / vl[c])))
    mujoco.mj_step = step
    try:
        run_steps(w, int(2.6 / S.CONTROL_DT))
    finally:
        mujoco.mj_step = step0
    return worst[0], swung[0]


def test_exploit_step_kick_joint_speeds_within_limits():
    """The in-walk kick never drives a joint past the real T1's speed limit (bodies/booster_t1 [limits.leg]
    speed_rad_s): over every physics step of the wind-up, swing and retract the kicking leg's six joints stay within
    the URDF speeds, from standing and walking, the ball on or off the foot's line, either foot, straight and aimed;
    with the approach as it is (the command's v) and with the self-aligning prototype (KICK_PROTO track + auto). Before
    10-25 the wind-up alone flexed the knee at up to 1.25 x the limit and aimed kicks reached 1.7 x. Since soccer-rc-7
    the scripted kick is the fallback (SOCCER_KICK_RL=off): tested with the learned kick switched off."""
    rl = S.KICK_RL
    S.KICK_RL = ""
    try:
        _step_kick_speed_scans()
    finally:
        S.KICK_RL = rl


def _step_kick_speed_scans():
    w = _alone(x=-3.0)
    swings = 0
    for start, off, aim, foot, power in (("stand", 0.05, 0.0, "right", 1.0), ("walk", 0.0, 0.0, "right", 1.0),
                                         ("stand", 0.0, 0.3, "left", 1.0), ("walk", 0.0, 0.0, "right", 0.0)):
        worst, swung = _kick_speed_scan(w, start, off, aim, foot, power)
        assert worst <= 1.0, ("as is", start, off, aim, foot, power, worst)
        swings += swung
    assert swings >= 1, swings
    old = dict(S.KICK_PROTO)
    S.KICK_PROTO.update(track=True, auto_foot=True)             # the self-aligning prototype
    try:
        swings = 0
        for start, off, aim, foot, power in (("stand", 0.0, 0.0, "right", 1.0), ("walk", -0.15, 0.0, "right", 1.0),
                                             ("stand", -0.3, -0.6, "right", 1.0), ("walk", 0.15, 0.3, "left", 1.0),
                                             ("stand", 0.3, 0.6, "left", 1.0), ("walk", 0.0, 0.0, "right", 0.0)):
            worst, swung = _kick_speed_scan(w, start, off, aim, foot, power)
            assert worst <= 1.0, ("prototype", start, off, aim, foot, power, worst)
            swings += swung
        assert swings >= 5, swings
    finally:
        S.KICK_PROTO.clear()
        S.KICK_PROTO.update(old)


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
def test_observe_during_step_kick():
    """A robot in the middle of an in-walk kick (style step) is observed like any other (soccer-2v2-9 raised KeyError
    'n0' in World.self_state, which read the push kick's fields): match, duel and team, through core.local's views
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
        m.w.command("A1", dict(type="kick", style="step", power=1.0, v=[0.3, 0.0, 0.0]))
        phases = set()
        for _ in range(int(2.5 / S.CONTROL_DT)):
            m.step()
            v = views.view(seat, {})
            cmd = v["state"]["robots"]["1"]["command"]
            if cmd["type"] == "kick":
                assert cmd["style"] == "step" and len(cmd["v"]) == 3, cmd
                phases.add(cmd["phase"])
        assert phases, fmt
        assert not views.leaks, views.leaks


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
    run_steps(w, int(S.READY_S / S.CONTROL_DT) + 1)
    assert w.state == "set"
    why = {r: (w.penalty[r] or {}).get("why", "") for r in S.ROBOTS}
    assert "illegal position" in why["B2"] and "illegal position" in why["A3"] and not why["A2"], why
    assert w.ready["kicker"] == "A2" and w.team_offenses == {"A": 0, "B": 0}
    until = w.penalty["B2"]["until"]
    run_steps(w, int(S.SET_SETTLE_S / S.CONTROL_DT) + 2)
    w.command("A1", dict(type="walk", v=[0.8, 0.0, 0.0]))
    run_steps(w, 40)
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
    """The ball's contact (soccer_scene.BALL_SOLREF, world soccer-rc-2) is resolved over several physics steps: a bounce
    never gains energy, whatever the impact speed (0.5-20 m/s), angle or where the contact starts within the 2 ms step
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
    assert all(abs(e - ref) <= 0.04 for e in means.values()), (ref, means)   # near-flat in speed
    for ang in (60, 30, 15):
        for v in (2, 6, 10, 14, 20):
            ev = [_bounce(w, v, ang, p)[0] for p in phases]
            assert max(ev) <= 0.85 and min(ev) >= 0.55, (ang, v, ev)
    keep = [_bounce(w, 50 / 3.6, 15, p)[1] for p in phases]
    assert all(0.6 <= k <= 0.8 for k in keep), keep


# ------------------------------------------------------------------------------------------------ Engineer track
SEAT_LIB = os.path.join(HERE, "seat", "lib")


def _seat_lib():
    if SEAT_LIB not in sys.path:
        sys.path.insert(0, SEAT_LIB)
    import t1_sim
    import t1_walk
    return t1_sim, t1_walk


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
        w.place_ball(1.2345, -0.6789)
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
            assert {"joint_pos", "joint_vel", "trunk_quat", "gyro", "motor_heat", "held_s"} <= set(st["robots"]["1"])
            if seat == "A":
                secret = [S.to_team("A", (1.2345, -0.6789))] + [S.to_team("A", xy) for xy in marks.values()]
                for path, v in values:
                    for pnt in secret:
                        for c in pnt:
                            assert not (abs(v - c) < 2e-3 and abs(c) > 0.5), (fmt, seat, path, v)
            assert str(seed) not in json.dumps(st)


def test_exploit_self_collision_at_the_joint_level():
    """E24: self-collision is on: a T1's legs are solid to each other (the 7 collision geoms of each robot collide
    pairwise except parent and child), so joint rows that swing one leg across the other make the legs touch and
    never pass through each other; the rows are clipped to the joint ranges."""
    m = P.SPORT.build(jcfg("duel"))
    w = m.w
    mm = w.m
    r = w.rob["A1"]
    legs = [g for g in r.gsorted if any(k in mm.body(int(mm.geom_bodyid[g])).name for k in ("Shank", "foot", "Hip_Yaw"))]
    left = [g for g in legs if "Left" in mm.body(int(mm.geom_bodyid[g])).name or "left" in mm.body(int(mm.geom_bodyid[g])).name]
    right = [g for g in legs if g not in left]
    assert left and right
    for g1 in left:
        for g2 in right:
            b1, b2 = int(mm.geom_bodyid[g1]), int(mm.geom_bodyid[g2])
            assert (mm.geom_contype[g1] & mm.geom_conaffinity[g2]) or (mm.geom_contype[g2] & mm.geom_conaffinity[g1])
            assert mm.body_parentid[b1] != b2 and mm.body_parentid[b2] != b1
    w.state, w.ko, w.ready = "play", None, None
    for x in S.ROBOTS:
        if x != "A1":
            w._penalize(x, "test", counts=False)
    w.place("A1", -3.0, 0.0, 0.0)
    mujoco.mj_forward(w.m, w.d)
    row = np.array(w._jstance["joints"], float)
    row[1] = -0.3                                  # left hip roll inward (its range's end)
    row[7] = 0.3                                   # right hip roll inward
    row[2], row[8] = -1.0, 1.0                     # hip yaws crossed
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
                assert con.dist > -0.02, con.dist          # solid: no deep interpenetration
    assert touched > 0


def test_exploit_toolkit_is_the_manifest():
    """E25: the Engineer seat gets exactly the toolkit of seat/toolkit.toml (every file's sha256), its motor model is
    the simulator's own (seat/lib/bodies = the repository's bodies files), the walking policy is the released one
    (the NumPy port equals the TorchScript model where torch is available) and the robot-only simulator executes rows
    as the match does (the same rows open loop: the trunk within 2 mm after 1 s)."""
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
    for t in man["tools"]:                                 # the motor model: the robot library's own files
        if t["name"].startswith("motor_model") or t["name"] == "robot_limits":
            assert t["source"].startswith("../../bodies/"), t
            src = os.path.join(HERE, t["source"])
            if os.path.isfile(src):                            # a checkout (the sim has bodies/ next to sport/)
                assert hashlib.sha256(open(src, "rb").read()).hexdigest() == t["sha256"], t["name"]
    assert {t["name"] for t in man["tools"]} == set(P.DECL["modes"]["low"]["tools"])
    t1_sim, t1_walk = _seat_lib()
    x = np.random.default_rng(1).normal(size=(16, 47))
    try:
        import torch
        tm = torch.jit.load(os.path.join(HERE, "models", "robot", "lower_t1_control.pt"))
        ref = tm(torch.from_numpy(x.astype(np.float32))).detach().numpy()
        assert np.abs(t1_walk.Mlp()(x) - ref).max() < 1e-4
    except ImportError:
        pass
    w = world(seed=5, joint=("A",))
    for r in S.ROBOTS:
        if r != "A2":
            w._penalize(r, "test", counts=False)
    w.state, w.ko, w.ready = "play", None, None
    w.place("A2", -3.0, 1.0, 0.3)
    w.place_ball(3.0, 3.0)
    mujoco.mj_forward(w.m, w.d)
    sim = t1_sim.T1Sim()
    st = sim.reset(-3.0, 1.0, 0.3)
    assert abs(sim.stance_z - w._jstance["z"]) < 1e-6
    rows = []
    walker = t1_walk.T1Walk()
    for i in range(50):
        o = dict(w.self_state("A2", team_frame=False), **w.joint_state("A2", team_frame=False))
        q = walker.step(o, (0.5, 0.0, 0.2) if i > 5 else (0.0, 0.0, 0.0))
        rows.append(q)
        w.command("A2", {"type": "joints", "q": q})
        w.advance()
    for q in rows:
        st = sim.step(q)
    p = w.rob["A2"].xy(w.d)
    assert abs(st["pose"]["x"] - p[0]) < 2e-3 and abs(st["pose"]["y"] - p[1]) < 2e-3, (st["pose"], p)
    assert np.abs(np.array(st["joint_pos"]) - w.d.qpos[w.rob["A2"].jq]).max() < 2e-2


def test_b9_joint_level_feasibility():
    """Robot and mode rule 2 (feasibility) at the joint level: with only the toolkit (the released walking policy
    run by the player at the joint level), a T1 walks from 2 m away to behind the ball and drives it toward the goal by
    walking through it, without a fall (the test's controller knows the ball's position, as an upper bound of
    perception; the match-level evidence with camera perception is screen/joint_match.py, docs/screening/soccer_hsl.md)."""
    t1_sim, t1_walk = _seat_lib()
    w = world(seed=7, joint=("A",))
    for r in S.ROBOTS:
        if r != "A2":
            w._penalize(r, "test", counts=False)
    w.state, w.ko, w.ready = "play", None, None
    w.place("A2", 0.0, -1.5, 0.0)
    w.place_ball(2.0, 0.0)
    mujoco.mj_forward(w.m, w.d)
    walker = t1_walk.T1Walk()
    falls = 0
    for i in range(1000):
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
        tgt = b - 0.35 * u if np.dot(p - b, u) > -0.25 else b + 0.3 * u      # behind the ball, then through it
        e = tgt - p
        face = math.atan2(u[1], u[0]) if np.linalg.norm(b - p) < 0.9 else math.atan2(e[1], e[0])
        c, s_ = math.cos(yaw), math.sin(yaw)
        v = 1.2 * np.array([c * e[0] + s_ * e[1], -s_ * e[0] + c * e[1]])
        v = np.clip(v, [-0.3, -0.3], [0.7, 0.3])
        wz = float(np.clip(1.5 * S._wrap(face - yaw), -0.8, 0.8))
        w.command("A2", {"type": "joints", "q": walker.step(o, (float(v[0]), float(v[1]), wz))})
        was = w.fallen["A2"] is None
        w.advance()
        falls += int(was and w.fallen["A2"] is not None)
    assert falls == 0, falls
    assert w.ball_xy()[0] > 4.0 or w.score["A"] >= 1, (w.ball_xy(), w.score)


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
    m = P.SPORT.build(cfg("duel"))                    # reviews (Chi 2026-10-22): every stoppage but a shoot-out kick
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
    """E27: the practice worlds offer none (team B standing, no coach), pp (the black-box practice player on team B at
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


def test_exploit_decentralized_observation_has_no_pose():
    """E28 (Chi 2026-10-22, HSL Law 3.8): in the one-seat-per-robot formats (team, team_match; both tracks)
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
    _, t1_walk = _seat_lib()
    walker = t1_walk.T1Walk()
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
        w.command("A2", {"type": "joints", "q": walker.step(o, (0.6, 0.0, 0.0) if i > 50 else (0, 0, 0))})
        m.step()
    o1 = m.observe("A2")["robots"]["2"]["odometry"]
    true_d = float(np.hypot(*(w.rob["A2"].xy(w.d) - p0)))
    odo_d = float(np.hypot(o1["x"] - o0["x"], o1["y"] - o0["y"]))
    assert true_d > 1.0 and abs(odo_d - true_d) < 0.15 * true_d, (true_d, odo_d)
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


def test_rl_kick_switch():
    """switch SOCCER_KICK_RL (soccer-rc-7: default v2; off = the scripted step kick): the learned in-walk kick (rl_kick.py) keeps the step kick's rules:
    a ball outside the capture zone is never kicked (called off, kick_cancelled); a ball on the walking line is kicked
    within 1.6 s without a fall; the same seed replays to the same state; the policy is small (numpy weights < 2 MB)."""
    import rl_kick as RLK
    for v in os.listdir(RLK.DIR):
        assert os.path.getsize(os.path.join(RLK.DIR, v, "kick.npz")) < 2 * 2 ** 20
    old = S.KICK_RL
    S.KICK_RL = "v1"
    try:
        w = _alone(x=-2.0)
        w.place_ball(-1.2, 1.0)                       # 1 m to the left of the walking line: out of the zone
        mujoco.mj_forward(w.m, w.d)
        w.command("A1", dict(type="kick", style="step", power=1.0, v=[0.3, 0.0, 0.0]))
        assert getattr(w.prog["A1"]["kicker"], "learned", False)
        run_steps(w, int(3.0 / S.CONTROL_DT))
        assert w.stats["A1"]["kicks_cancelled"] == 1 and w.ball_contact["A1"] < 0
        shas = []
        for _ in range(2):
            w = _alone(x=-2.0)
            w.place_ball(-1.3, -0.16)                 # 0.7 m ahead on the right foot's line
            mujoco.mj_forward(w.m, w.d)
            k0 = w.k
            w.command("A1", dict(type="kick", style="step", power=1.0, v=[0.3, 0.0, 0.0]))
            run_steps(w, int(2.5 / S.CONTROL_DT))
            assert w.ball_contact["A1"] > k0 and (w.ball_contact["A1"] - k0) * S.CONTROL_DT < 1.6
            assert float(np.hypot(*(w.ball_xy() - np.array([-1.3, -0.16])))) > 1.0
            assert w.fallen["A1"] is None and w.stats["A1"]["falls"] == 0
            shas.append(w.state_sha())
        assert shas[0] == shas[1]
    finally:
        S.KICK_RL = old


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
    """soccer-rc-8: the in-walk kick's target ball speed from the command (speed 0.5-3.5 m/s, above: the strong kick;
    power 0.5 + 3 power, power 1 the strong kick), and its direction scatter (KICK_AIM_SD = 7 deg, deterministic per
    match seed, robot and kick count)."""
    assert S.kick_speed(dict(speed=2.0)) == 2.0 and S.kick_speed(dict(speed=0.1)) == 0.5
    assert S.kick_speed(dict(speed=4.0)) == S.KICK_SPEED["strong"] == S.kick_speed(dict(power=1.0))
    assert abs(S.kick_speed(dict(power=0.5)) - 2.0) < 1e-9
    assert abs(math.degrees(S.KICK_AIM_SD) - 7.0) < 1e-9
    errs = [float(np.random.default_rng([1, 0, k]).normal(0.0, S.KICK_AIM_SD)) for k in range(400)]
    assert 5.5 < math.degrees(float(np.std(errs))) < 8.5
    w = _alone(x=-3.0)
    w.place_ball(-2.4, -0.16)
    mujoco.mj_forward(w.m, w.d)
    w.command("A1", dict(type="kick", style="step", speed=1.0, v=[0.3, 0.0, 0.0]))
    kk = w.prog["A1"]["kicker"]
    assert w.prog["A1"]["speed"] == 1.0
    e0 = float(np.random.default_rng([w.seed, S.ROBOTS.index("A1"), 0]).normal(0.0, S.KICK_AIM_SD))
    assert abs(kk.aim_rel - e0) < 1e-12


def _rl_kick_speed_scan(w, start, off, vy, aim, foot):
    """one learned in-walk kick of A1 (style step, KICK_RL) at a ball 0.8 m ahead, off the right foot's line by off (m),
    rolling sideways at vy (m/s): the largest |qd| / URDF speed over the 12 leg joints at every physics step while the
    kick drives the legs (inside the capture zone; before it the walking policy walks on with the command's v) and of
    the 1 s after it ends (the walking policy steps to a stop), whether the ball was struck, and whether A1 fell"""
    vl = np.tile(np.asarray(S.T1["limits"]["leg"]["speed_rad_s"], float), 2)
    r = w.rob["A1"]
    w.place("A1", -3.0, 0.0, 0.0)
    w.fallen["A1"] = None
    w.place_ball(-6.0, 3.0)
    mujoco.mj_forward(w.m, w.d)
    run_steps(w, 25)
    if start == "walk":
        run_steps(w, 50, lambda w_, i: w_.command("A1", dict(type="walk", v=[0.5, 0.0, 0.0])))
    yaw = r.yaw(w.d)
    u = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-u[1], u[0]])
    w.place_ball(*(r.xy(w.d) + 0.8 * u + (-S.STEP["line_m"] + off) * left))
    w.d.qvel[w._bv:w._bv + 3] = [vy * left[0], vy * left[1], 0.0]
    mujoco.mj_forward(w.m, w.d)
    c0 = w.ball_contact["A1"]
    w.command("A1", dict(type="kick", style="step", power=1.0, aim=aim, foot=foot, v=[0.5, 0.0, 0.0]))
    assert getattr(w.prog["A1"]["kicker"], "learned", False)
    kk = w.prog["A1"]["kicker"]
    worst, end = [0.0], [None]
    step0 = mujoco.mj_step

    def step(m, d):
        step0(m, d)
        if kk.overriding() or (end[0] is not None and w.k - end[0] <= int(1.0 / S.CONTROL_DT)):
            if w.fallen["A1"] is None:
                worst[0] = max(worst[0], float(np.max(np.abs(d.qvel[r.jv]) / vl)))
    mujoco.mj_step = step
    try:
        for _ in range(int(3.6 / S.CONTROL_DT)):
            while w.stopped:                           # (a goal or the ball out: the restart)
                w.resume()
            w.advance()
            if end[0] is None and kk.done and kk.phase_name == "over":     # (the kick ran: its hand-back)
                end[0] = w.k
    finally:
        mujoco.mj_step = step0
    return worst[0], w.ball_contact["A1"] != c0, w.fallen["A1"] is not None


def test_exploit_rl_kick_joint_speeds_within_limits():
    """E35: the learned in-walk kick (soccer-rc-7, the default) never drives a leg joint past the real T1's speed
    limit: over every physics step of the kick and of the 1 s after it hands the legs back, all 12 leg joints stay
    within the URDF speeds (bodies/booster_t1 [limits.leg] speed_rad_s), from standing and walking, the ball on and off
    the foot's line and rolling across, straight and aimed, either foot; and it strikes without falling. (v1, 10-25:
    the left ankle roll reached 1.3 x in the walking policy's steps to a stop after the hand-back.)"""
    if not S.KICK_RL:
        return
    w = _alone(x=-3.0)
    struck = 0
    for start, off, vy, aim, foot in (("stand", 0.0, 0.0, 0.0, None), ("walk", 0.0, 0.0, 0.0, None),
                                      ("stand", 0.3, 0.0, 0.0, None), ("walk", -0.3, 0.3, 0.0, None),
                                      ("stand", 0.15, -0.3, -0.6, "right"), ("walk", 0.3, 0.0, 0.3, "left"),
                                      ("stand", 0.32, 0.0, 0.6, "left"), ("walk", -0.15, -0.3, -0.3, None)):
        worst, hit, fell = _rl_kick_speed_scan(w, start, off, vy, aim, foot)
        assert worst <= 1.0, (start, off, vy, aim, foot, worst)
        assert not fell, (start, off, vy, aim, foot)
        struck += hit
    assert struck >= 7, struck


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


if __name__ == "__main__":
    import time
    for name, f in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            t = time.time()
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)

