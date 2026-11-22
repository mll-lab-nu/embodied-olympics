"""One test per rule of the automatic referee (sim/referee.py), each in the physical world with the robots of
field.default_body(). Rulebook: RoboCup SSL rules 2026-09-19 (ssl-rules commit 2ff4be0c); sections in the names'
docstrings. Run: python3 sports/soccer_ssl/tests/test_rules.py [name-filter ...]."""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import (
    Carrot,
    F,
    ball,
    events,
    place,
    run,
    run_all,
    running,
    sideline,
    target,  # noqa: E402
    world,
)

B1, B2, B0 = ("blue", 1), ("blue", 2), ("blue", 0)
Y1, Y2, Y0 = ("yellow", 1), ("yellow", 2), ("yellow", 0)
FRONT = 0.09 + F.BALL_R
KICK_DX = None  # the robot's centre -> the ball's resting point (set from the first world)


def _kick_dx():
    global KICK_DX
    if KICK_DX is None:
        w = world()
        place(w, B2, 0.0, 0.0, 0.0)
        KICK_DX = w.kick_point(B2)[0]
    return KICK_DX


def kick_from(w, rid, x, y, yaw, speed, mode="flat", run_s=1.5, armed=0.3):
    """robot rid at (x, y) facing yaw with the ball touching its front; kick and run."""
    place(w, rid, x, y, yaw)
    ball(w, *w.kick_point(rid))
    running(w)
    w.apply(rid[0], rid[1], "kick", dict(speed=speed, mode=mode, armed_for=armed))
    run(w, run_s)


def only(w, *keep):
    sideline(w, keep)


# ------------------------------------------------------------------------------------------------ goals (§7)
def test_goal_scored_and_kickoff_for_the_other_team():
    """§7 a goal: the ball fully enters the goal between the posts; §5.3.2 the other team kicks off."""
    w = world()
    only(w, B2)
    kick_from(w, B2, 3.0, 0.0, 0.0, 3.0, run_s=1.5)
    g = events(w, "GOAL")
    assert len(g) == 1 and g[0]["team"] == "blue", g
    assert w.referee.score == {"blue": 1, "yellow": 0}
    assert w.referee.next_cmd == ("KICKOFF", "yellow")
    run(w, 3.5)
    assert w.referee.state == "PREPARE_KICKOFF" and w.referee.for_team == "yellow"
    assert math.hypot(*w.ball.pos[:2]) < 1e-6  # the referee placed the ball on the centre mark


def test_goal_invalid_when_ball_was_higher_than_015():
    """§7: no goal if the ball was higher than 0.15 m after the scoring team's last touch (a chip)."""
    w = world()
    only(w, B2)
    kick_from(w, B2, 3.72, 0.0, 0.0, 2.8, mode="chip", run_s=1.5)
    inv = events(w, "INVALID_GOAL")
    assert inv and inv[0]["reason"] == "BALL_TOO_HIGH", events(w, "INVALID_GOAL", "GOAL", "BALL_LEFT_FIELD_GOAL_LINE")
    assert w.referee.score["blue"] == 0
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")  # continued as a goal-line crossing: goal kick


def test_early_termination_at_10_goals():
    """§4.4.3: the match ends when a team has 10 goals and leads by more than one."""
    w = world()
    w.referee.score["blue"] = 9
    only(w, B2)
    kick_from(w, B2, 3.0, 0.0, 0.0, 3.0)
    end = events(w, "MATCH_END")
    assert end and end[0]["how"] == "EARLY_TERMINATION" and end[0]["winner"] == "blue", end
    assert w.referee.stage == "POST_GAME"


# ------------------------------------------------------------------------------------------------ ball out (§6)
def test_throw_in():
    """§6.1.1: over the touch line -> free kick for the other team 0.2 m inside the touch line where it crossed."""
    w = world()
    only(w, B2)
    kick_from(w, B2, 1.0, 2.5, math.pi / 2, 2.0, run_s=0.8)
    e = events(w, "BALL_LEFT_FIELD_TOUCH_LINE")
    assert e and e[0]["team"] == "blue", e
    R = w.referee
    assert R.next_cmd == ("FREE_KICK", "yellow")
    assert abs(R.placement[1] - 2.8) < 1e-9 and abs(R.placement[0] - 1.0) < 0.1, R.placement
    place(w, B2, 1.0, 1.5, 0.0)  # the defender keeps 0.5 m away: the free kick is taken
    run(w, 4.0)
    assert events(w, "FREE_KICK") and events(w, "FREE_KICK")[-1]["team"] == "yellow"
    assert math.hypot(w.ball.pos[0] - R.placement[0], w.ball.pos[1] - R.placement[1]) < 0.01


def test_goal_kick():
    """§6.2.1: over the goal line of the team that did not touch last -> free kick 1 m from the goal line, 0.2 m from
    the touch line."""
    w = world()
    only(w, B2)
    kick_from(w, B2, 3.0, 1.5, 0.0, 3.0, run_s=1.0)
    assert events(w, "BALL_LEFT_FIELD_GOAL_LINE")
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")
    assert w.referee.placement == (3.5, 2.8), w.referee.placement


def test_corner_kick():
    """§6.2.2: over its own goal line by the team that touched last -> free kick 0.2 m from both lines."""
    w = world()
    only(w, Y1)
    kick_from(w, Y1, 3.0, 1.5, 0.0, 3.0, run_s=1.0)  # yellow defends the goal at +x in the first half
    assert events(w, "BALL_LEFT_FIELD_GOAL_LINE")
    assert w.referee.next_cmd == ("FREE_KICK", "blue")
    assert w.referee.placement == (4.3, 2.8), w.referee.placement


def test_aimless_kick():
    """§6.2.3 (Division B): touched in the own half, over the halfway line and out over the opponent goal line without
    another touch -> free kick for the other team where the ball was kicked."""
    w = world()
    only(w, B2)
    kick_from(w, B2, -1.0, 1.5, 0.0, 6.0, run_s=2.0)
    e = events(w, "AIMLESS_KICK")
    assert e and e[0]["team"] == "blue", events(w, "AIMLESS_KICK", "BALL_LEFT_FIELD_GOAL_LINE")
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")
    px, py = w.referee.placement
    assert abs(px - (-1.0 + _kick_dx())) < 0.05 and abs(py - 1.5) < 0.05, w.referee.placement


def test_boundary_crossing():
    """§8.4.1.6: a ball kicked over the field boundary (the walls) is a foul; free kick from the kick location."""
    w = world()
    only(w, B2)
    kick_from(w, B2, 1.0, 2.6, math.pi / 2, 4.0, mode="chip", run_s=1.5)
    assert events(w, "BALL_LEFT_FIELD_TOUCH_LINE")
    f = events(w, "BOUNDARY_CROSSING")
    assert f and f[0]["team"] == "blue" and w.referee.fouls["blue"] == 1, f
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")
    px, py = w.referee.placement  # the kick location (inside the valid area)
    assert abs(px - 1.0) < 0.05 and abs(py - (2.6 + _kick_dx())) < 0.03, w.referee.placement


# ------------------------------------------------------------------------------------------------ fouls (§8)
def test_ball_speed_over_65_is_a_foul_and_cancels_the_goal():
    """§8.4.2.2: a robot must not accelerate the ball above 6.5 m/s (non-stopping foul); §7: no goal within 2 s of a
    non-stopping foul of the scoring team."""
    w = world()
    only(w, B2)
    kick_from(w, B2, 1.0, 0.0, 0.0, 7.5, run_s=1.5)
    f = events(w, "BOT_KICKED_BALL_TOO_FAST")
    assert f and f[0]["team"] == "blue" and f[0]["speed"] > 6.5, f
    inv = events(w, "INVALID_GOAL")
    assert inv and inv[0]["reason"] == "NON_STOPPING_FOUL", events(w, "GOAL", "INVALID_GOAL")
    w2 = world()
    only(w2, B2)
    kick_from(w2, B2, 1.0, 0.0, 0.0, 5.5, run_s=1.5)
    assert not events(w2, "BOT_KICKED_BALL_TOO_FAST") and events(w2, "GOAL")


def test_excessive_dribbling():
    """§8.4.1.8: dribbling more than 1 m from where the contact began -> stopping foul, free kick for the other team
    from the start of the dribbling."""
    w = world()
    only(w, B2)
    place(w, B2, 0.0, 0.5, 0.0)
    x0, y0 = w.kick_point(B2)
    ball(w, x0, y0)
    running(w)
    w.apply("blue", 2, "dribble", dict(rpm=5000))
    run(w, 2.5, Carrot(w, B2, 1, 0, 0.8))
    f = events(w, "BOT_DRIBBLED_BALL_TOO_FAR")
    assert f and f[0]["team"] == "blue", f
    assert abs(f[0]["start"][0] - x0) < 0.03, (f, x0)
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")


def test_dribbling_under_1m_is_legal():
    """§8.4.1.8: 0.7 m of dribbling is legal."""
    w = world()
    only(w, B2)
    place(w, B2, 0.0, 0.5, 0.0)
    ball(w, *w.kick_point(B2))
    running(w)
    w.apply("blue", 2, "dribble", dict(rpm=5000))
    c = Carrot(w, B2, 1, 0, 0.7)
    run(w, 1.0, c)
    run(w, 1.0)
    assert not events(w, "BOT_DRIBBLED_BALL_TOO_FAR")
    assert w.ball.pos[0] > 0.6


def test_double_touch():
    """§8.2: the kicker of a free kick touches the ball again (here: stays in contact over more than 0.05 m) before
    anyone else -> stop, free kick for the other team."""
    w = world()
    only(w, B2)
    place(w, B2, 0.0, 0.5, 0.0)
    kx, ky = w.kick_point(B2)
    ball(w, kx + 0.002, ky)
    w.referee.force("FREE_KICK", "blue", ball=w.ball.pos)
    run(w, 1.2, Carrot(w, B2, 1, 0, 0.5))
    assert events(w, "BALL_IN_PLAY")[0]["robot"] == "blue2"
    e = events(w, "ATTACKER_DOUBLE_TOUCHED_BALL")
    assert e and e[0]["team"] == "blue", e
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")
    px, py = w.referee.placement  # TIGERs DoubleTouchDetector: where the kick was taken (soccer_ssl-10)
    assert math.hypot(px - (kx + 0.002), py - ky) < 0.01, (w.referee.placement, kx, ky)


def test_no_progress_waits_for_the_free_kick_time():
    """GC process_noprogress.go: no progress is not detected while the restart's action time runs (a free kick: 10 s
    in Division B from the command); a ball played at once and left lying is stopped 10 s after that time ran out."""
    w = world()
    only(w, B2)
    place(w, B2, 0.0, 0.5, 0.0)
    ball(w, *w.kick_point(B2))
    w.referee.force("FREE_KICK", "blue", ball=w.ball.pos)
    w.apply("blue", 2, "kick", dict(speed=0.5, armed_for=0.3))
    run(w, 19.0)
    assert events(w, "BALL_IN_PLAY") and not events(w, "NO_PROGRESS_IN_GAME"), events(w, "NO_PROGRESS_IN_GAME")
    run(w, 2.5)
    e = events(w, "NO_PROGRESS_IN_GAME")
    assert e and e[0]["t"] >= 19.99, e  # 10 s free kick time + 10 s without progress


def test_crash_faster_robot_fouls():
    """§8.4.2.3: projected speed difference > 1.5 m/s at the collision: the faster robot fouls (non-stopping)."""
    w = world()
    w.referee.rules.update(crash="platform", pushing="platform")   # S1's own definitions (the default since soccer_ssl-10a: gc)
    only(w, B2, Y2)
    place(w, B2, -1.5, 0.5, 0.0)
    place(w, Y2, 0.5, 0.5, math.pi)
    ball(w, 0.0, -2.0)
    running(w)
    c = Carrot(w, B2, 1, 0, 2.5)

    def until_contact(w):  # drive at 2.5 m/s until the first contact, then stop pushing
        if events(w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN") or w.robot_pose(B2)[0][0] > 0.2:
            p, _ = w.robot_pose(B2)
            target(w, B2, p[0] - 0.05, p[1], 0.0)
        else:
            c(w)

    run(w, 2.0, until_contact)
    f = events(w, "BOT_CRASH_UNIQUE")
    assert len(f) == 1 and f[0]["team"] == "blue" and f[0]["crash_speed"] > 1.5, events(
        w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN"
    )
    assert w.referee.state == "RUNNING" and w.referee.fouls == {"blue": 1, "yellow": 0}


def test_crash_slow_contact_is_legal():
    """§8.4.2.3: a contact at 0.8 m/s is not a crash."""
    w = world()
    w.referee.rules.update(crash="platform", pushing="platform")   # S1's own definitions (the default since soccer_ssl-10a: gc)
    only(w, B2, Y2)
    place(w, B2, -1.0, 0.5, 0.0)
    place(w, Y2, 0.5, 0.5, math.pi)
    ball(w, 0.0, -2.0)
    running(w)
    run(w, 2.0, Carrot(w, B2, 1, 0, 0.8))
    assert not events(w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN")


def test_crash_both_foul_when_speeds_similar():
    """§8.4.2.3: projected difference > 1.5 m/s and speeds within 0.3 m/s of each other: both robots foul."""
    w = world()
    w.referee.rules.update(crash="platform", pushing="platform")   # S1's own definitions (the default since soccer_ssl-10a: gc)
    only(w, B2, Y2)
    place(w, B2, -1.2, 0.5, 0.0)
    place(w, Y2, 1.2, 0.5, math.pi)
    ball(w, 0.0, -2.0)
    running(w)
    run(w, 1.5, Carrot(w, B2, 1, 0, 1.3), Carrot(w, Y2, -1, 0, 1.3))
    f = events(w, "BOT_CRASH_DRAWN")
    assert {e["team"] for e in f} == {"blue", "yellow"}, events(w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN")


def test_pushing():
    """§8.4.1.2 (S1 measurable): robot pushes an opponent that gives way more than 0.3 m -> stopping foul."""
    w = world()
    w.referee.rules.update(crash="platform", pushing="platform")   # S1's own definitions (the default since soccer_ssl-10a: gc)
    only(w, B2, Y2)
    place(w, B2, 0.0, 0.5, 0.0)
    place(w, Y2, 0.181, 0.5, math.pi)
    ball(w, 0.0, -2.0)
    running(w)

    def gives_way(w):
        p, _ = w.robot_pose(Y2)
        target(w, Y2, p[0], p[1], p[2])

    run(w, 3.5, Carrot(w, B2, 1, 0, 0.5), gives_way)
    f = events(w, "BOT_PUSHED_BOT")
    assert f and f[0]["team"] == "blue" and f[0]["victim"] == "yellow2", f
    assert not events(w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN")
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")


def test_ball_holding():
    """§8.4.1.3 (S1 measurable): two robots of a team close around the ball for 1 s -> stopping foul."""
    w = world()
    only(w, B1, B2)
    place(w, B1, 0.0, 0.13, -math.pi / 2)
    place(w, B2, 0.0, -0.13, math.pi / 2)
    running(w, 0.0, 0.0)
    run(w, 1.5)
    f = events(w, "BOT_HELD_BALL_DELIBERATELY")
    assert f and f[0]["team"] == "blue", f


def _ring(d):
    """blue 1 and blue 2 on either side of the resting ball, their centres d from it, for 1.5 s."""
    w = world()
    only(w, B1, B2, Y1)
    place(w, B1, 0.0, d, -math.pi / 2)
    place(w, B2, 0.0, -d, math.pi / 2)
    place(w, Y1, 1.5, 2.0, math.pi)
    running(w, 0.0, 0.0)
    run(w, 1.5)
    return w


def _pressed(presser=True):
    """blue 1 and blue 2 side by side facing +x (centres 0.19 m apart), the ball against both at the mouth of the gap
    between them (centres 0.1115 m from it); presser: yellow 1 presses the ball into the gap from +x for 1.5 s."""
    w = world()
    only(w, B1, B2, Y1)
    place(w, B1, 0.0, 0.095, 0.0)
    place(w, B2, 0.0, -0.095, 0.0)
    bx = math.sqrt((0.09 + F.BALL_R) ** 2 - 0.095 ** 2)
    if presser:
        place(w, Y1, bx + 0.098, 0.0, math.pi)
    else:
        place(w, Y1, 1.5, 2.0, math.pi)
    running(w, bx, 0.0)

    def press(w):
        target(w, Y1, bx + 0.06, 0.0, math.pi)

    run(w, 1.5, *((press,) if presser else ()))
    return w, bx


def test_ball_holding_ring_is_015_m():
    """§8.4.1.3 Ball Holding (S1 measurable: two robots of a team within 0.15 m of the ball for 1 s, no opponent
    touching it): two robots 0.20 m from the ball on its flanks are not called (the first -19 build widened the ring to
    0.25 m and called them; soccer_ssl-19 keeps 0.15 m: TIGERs Sumatra drew 4.5 holding calls a game against the
    11-18 programs with 0.25 m); control: at 0.13 m they are called."""
    w = _ring(0.20)
    assert not events(w, "BOT_HELD_BALL_DELIBERATELY"), events(w, "BOT_HELD_BALL_DELIBERATELY")
    w = _ring(0.13)
    f = events(w, "BOT_HELD_BALL_DELIBERATELY")
    assert f and f[0]["team"] == "blue", f


def _ring_opp(d_opp, keeper=False, at=(0.0, 0.0)):
    """two robots of blue 0.13 m from the resting ball at `at` on its flanks (blue 0 and blue 1 with keeper=True, else
    blue 1 and blue 2; the keeper on the -y flank) and yellow 1 d_opp from the ball (not touching it) for 1.5 s."""
    w = world()
    a, b = (B1, B0) if keeper else (B1, B2)
    only(w, a, b, Y1)
    x, y = at
    place(w, a, x, y + 0.13, -math.pi / 2)
    place(w, b, x, y - 0.13, math.pi / 2)
    place(w, Y1, x + d_opp, y, math.pi)
    running(w, x, y)
    run(w, 1.5)
    return w


def test_no_ball_holding_while_an_opponent_is_within_030_m():
    """soccer_ssl-19 (Chi 11-22): no ball holding while an opponent's centre is within 0.30 m of the ball: it is
    contesting the ball (three-robot scrambles drew most of TIGERs Sumatra's holding calls); up to the first -19 builds
    only an opponent touching the ball exempted it. Control: the opponent 0.40 m away, the two robots are called."""
    w = _ring_opp(0.25)
    assert not events(w, "BOT_HELD_BALL_DELIBERATELY"), events(w, "BOT_HELD_BALL_DELIBERATELY")
    p, _ = w.robot_pose(Y1)
    assert math.hypot(p[0] - w.ball.pos[0], p[1] - w.ball.pos[1]) > 0.2, p   # near the ball, not touching it
    w = _ring_opp(0.40)
    f = events(w, "BOT_HELD_BALL_DELIBERATELY")
    assert f and f[0]["team"] == "blue", f


def test_keeper_in_its_own_defense_area_is_never_holding():
    """soccer_ssl-19 (Chi 11-22): the keeper with any part of it inside its own defense area is never one of the two
    holders (it may play the ball there; keeper held ball judges the time): the keeper and a field robot 0.13 m from a
    ball at the corner of the keeper's own area for 1.5 s, no opponent near, are not called; up to the first -19
    builds they were. Control: the same two robots around a ball in midfield are called."""
    da = F.defense_area(-1)                                              # blue's own area (first half)
    w = _ring_opp(2.0, keeper=True, at=(da[1] + 0.03, da[3] + 0.03))     # the keeper 3 cm outside the front line
    k, _ = w.robot_pose(B0)
    assert F.robot_touches_rect(k[0], k[1], da) and not F.point_in_rect(k[0], k[1], da), k
    assert not events(w, "BOT_HELD_BALL_DELIBERATELY"), events(w, "BOT_HELD_BALL_DELIBERATELY")
    w = _ring_opp(2.0, keeper=True, at=(0.0, 0.0))
    f = events(w, "BOT_HELD_BALL_DELIBERATELY")
    assert f and f[0]["team"] == "blue", f


def test_ball_pressed_between_two_defenders_is_not_holding():
    """soccer_ssl-19, §8.4.1.3: while an opponent touches the ball it has access to it, so the ball is not held: an
    attacker pressing the ball into the gap between two defenders side by side (both within 0.15 m of the ball) for
    1.5 s gives no call (up to soccer_ssl-18 the defenders were called, a free kick for the attacker). Control: the
    same two robots without the attacker are called."""
    w, bx = _pressed()
    assert abs(w.ball.pos[0] - bx) < 0.03 and abs(w.ball.pos[1]) < 0.03, (w.ball.pos, bx)   # pressed in the gap
    p, _ = w.robot_pose(Y1)
    assert math.hypot(p[0] - w.ball.pos[0], p[1] - w.ball.pos[1]) < 0.1215, p              # on the ball
    assert not events(w, "BOT_HELD_BALL_DELIBERATELY"), events(w, "BOT_HELD_BALL_DELIBERATELY")
    w, _ = _pressed(presser=False)
    f = events(w, "BOT_HELD_BALL_DELIBERATELY")
    assert f and f[0]["team"] == "blue", f


def test_multiple_defenders_gives_a_penalty_kick():
    """§8.4.1.5: a robot other than the keeper touches the ball while entirely inside its own defense area -> penalty
    kick for the other team (the foul counter does not increase)."""
    w = world()
    only(w, B1)
    place(w, B1, -4.0, 0.0, 0.0)
    ball(w, -3.6, 0.0, vel=(-1.0, 0.0, 0.0))
    running(w)
    run(w, 1.0)
    e = events(w, "DEFENDER_IN_DEFENSE_AREA")
    assert e and e[0]["team"] == "blue" and e[0]["foul"] is False, e
    assert w.referee.fouls["blue"] == 0
    assert w.referee.next_cmd == ("PENALTY", "yellow")
    assert w.referee.placement == (1.5, 0.0)  # the mark 6 m from the goal at -4.5


def test_defender_pushed_into_its_area_gives_no_penalty_kick():
    """soccer_ssl-19: the touch rule's exemptions of the TIGERs BotInDefenseAreaDetector (defenderIsPushed: an opponent
    within 2 x 0.09 + 0.01 m of the defender; and two teams touching the ball), which every real call has (the game
    controller needs both auto-referees for DEFENDER_IN_DEFENSE_AREA): the same touch as above with an attacker
    against the defender is no penalty kick. Up to soccer_ssl-18 an attacker could win one by pushing a defender in."""
    w = world()
    only(w, B1, Y1)
    place(w, B1, -4.0, 0.0, 0.0)
    place(w, Y1, -4.0, 0.185, 0.0)
    ball(w, -3.6, 0.0, vel=(-1.0, 0.0, 0.0))
    running(w)
    run(w, 1.0)
    assert not events(w, "DEFENDER_IN_DEFENSE_AREA"), events(w, "DEFENDER_IN_DEFENSE_AREA")


def test_keeper_may_touch_in_own_defense_area():
    """§8.4.1.5: the keeper may."""
    w = world()
    only(w, B0)
    place(w, B0, -4.0, 0.0, 0.0)
    ball(w, -3.6, 0.0, vel=(-1.0, 0.0, 0.0))
    running(w)
    run(w, 1.0)
    assert not events(w, "DEFENDER_IN_DEFENSE_AREA") and w.referee.state == "RUNNING"


B3 = ("blue", 3)
MD_EVENTS = ("MULTIPLE_DEFENDERS_WARNING", "UNSPORTING_BEHAVIOR_MINOR")


def _hold(w, *spots):
    """robots hold their spots (position targets each control step)."""
    def p(_w):
        for rid, x, y in spots:
            target(w, rid, x, y, 0.0)
    return p


def test_goal_line_wall_is_called_for_multiple_defenders():
    """soccer_ssl-19, §8.4.1 Multiple Defenders ("Robots other than the keeper must maintain best-effort to fully stay
    outside the own defense area"; infraction = unsporting behaviour, §8.3): field robots that stay on their own goal
    line (centres on the line, one inside its own goal) are called once they have stayed 3 s of running play, each
    robot once for its stay: the team's first call a warning, then unsporting behaviour, minor (a yellow card, no foul, the game goes on).
    Regression: up to soccer_ssl-18 a six-robot goal-line wall was never called (the touch rule needs a robot entirely
    inside)."""
    w = world()
    only(w, B1, B2, B3)
    gx = -F.HALF_L
    spots = ((B1, gx + 0.03, 0.8), (B2, gx + 0.03, -0.8), (B3, gx - 0.08, 0.0))   # B3: its centre inside its goal
    for rid, x, y in spots:
        place(w, rid, x, y, 0.0)
    ball(w, 2.0, 0.0)
    running(w)
    t0 = w.referee.t
    run(w, 2.9, _hold(w, *spots))
    assert not events(w, *MD_EVENTS)                                       # the 3 s grace
    run(w, 4.6, _hold(w, *spots))
    e = events(w, *MD_EVENTS)
    assert [x["type"] for x in e] == ["MULTIPLE_DEFENDERS_WARNING", "UNSPORTING_BEHAVIOR_MINOR",
                                      "UNSPORTING_BEHAVIOR_MINOR"], e
    assert sorted(x["robot"] for x in e) == ["blue1", "blue2", "blue3"], e
    assert all(x["team"] == "blue" and x["foul"] is False for x in e)
    assert all(3.0 <= x["t"] - t0 < 3.1 for x in e), e                     # all three when their 3 s are over
    cards = events(w, "YELLOW_CARD")
    assert len(cards) == 2 and all(c["reason"] == "UNSPORTING_BEHAVIOR_MINOR" for c in cards), cards
    assert w.referee.fouls["blue"] == 0 and w.referee.state == "RUNNING"
    assert not events(w, "DEFENDER_IN_DEFENSE_AREA")
    # the auto-referees' touch rule alone (defenders=touch, as up to soccer_ssl-18): nobody is called
    w = world()
    w.referee.rules["defenders"] = "touch"
    only(w, B1, B2, B3)
    for rid, x, y in spots:
        place(w, rid, x, y, 0.0)
    ball(w, 2.0, 0.0)
    running(w)
    run(w, 7.5, _hold(w, *spots))
    assert not events(w, *MD_EVENTS) and not events(w, "YELLOW_CARD")


def test_keeper_and_robots_passing_through_are_not_called_for_multiple_defenders():
    """soccer_ssl-19: the keeper may stay in its defense area; a field robot inside for less than 3 s at a time (it
    passes through), or one that only grazes the area (less than 20 mm inside, the TIGERs AutoReferee's partial margin),
    is not called."""
    w = world()
    only(w, B0, B1, B2)
    da = F.defense_area(-1)                                               # blue's own area (first half)
    edge_x = da[1] + F.ROBOT_R - 0.015                                    # B2: 15 mm inside the area's front line
    keep = ((B0, -F.HALF_L + 0.3, 0.0), (B2, edge_x, -0.5))
    for rid, x, y in keep:
        place(w, rid, x, y, 0.0)
    place(w, B1, -F.HALF_L + 0.5, 0.6, 0.0)
    ball(w, 2.0, 0.0)
    running(w)
    for _ in range(3):                                                    # B1: 2.5 s in, 1 s out, again
        running(w)                                                        # (no no-progress stop with the ball still)
        run(w, 2.5, _hold(w, *keep, (B1, -F.HALF_L + 0.5, 0.6)))
        place(w, B1, da[1] + 0.5, 0.6, 0.0)
        run(w, 1.0, _hold(w, *keep, (B1, da[1] + 0.5, 0.6)))
        place(w, B1, -F.HALF_L + 0.5, 0.6, 0.0)
    assert not events(w, *MD_EVENTS) and not events(w, "YELLOW_CARD"), events(w, *MD_EVENTS)
    running(w)
    run(w, 3.2, _hold(w, *keep, (B1, -F.HALF_L + 0.5, 0.6)))             # B1 now stays: it alone is called
    e = events(w, *MD_EVENTS)
    assert [(x["type"], x["robot"]) for x in e] == [("MULTIPLE_DEFENDERS_WARNING", "blue1")], e


def test_multiple_defenders_calls_a_robot_once_per_stay():
    """soccer_ssl-19 (11-21 rule change): a field robot that stays in its own defense area is called once for the stay;
    it is called again only after it has left the area and come back and stayed 3 s again (the team's first call a
    warning, later ones a yellow card). The first -19 build called the same robot again every 2 s while it stayed (3
    calls in 6.5 s). Control: back in the area for 2.8 s only, no call."""
    w = world()
    only(w, B1)
    inside, outside = (-F.HALF_L + 0.5, 0.6), (F.defense_area(-1)[1] + 0.5, 0.6)
    place(w, B1, *inside)
    ball(w, 2.0, 0.0)
    running(w)
    run(w, 6.5, _hold(w, (B1, *inside)))
    e = events(w, *MD_EVENTS)
    assert [(x["type"], x["robot"]) for x in e] == [("MULTIPLE_DEFENDERS_WARNING", "blue1")], e
    place(w, B1, *outside)                                                # leaves
    run(w, 0.5, _hold(w, (B1, *outside)))
    running(w)                                                            # (no no-progress stop with the ball still)
    place(w, B1, *inside)                                                 # comes back for 2.8 s: no call
    run(w, 2.8, _hold(w, (B1, *inside)))
    place(w, B1, *outside)
    run(w, 0.5, _hold(w, (B1, *outside)))
    assert len(events(w, *MD_EVENTS)) == 1, events(w, *MD_EVENTS)
    running(w)
    place(w, B1, *inside)                                                 # comes back and stays 3.2 s: called again
    run(w, 3.2, _hold(w, (B1, *inside)))
    e = events(w, *MD_EVENTS)
    assert [(x["type"], x["robot"]) for x in e] == [("MULTIPLE_DEFENDERS_WARNING", "blue1"),
                                                    ("UNSPORTING_BEHAVIOR_MINOR", "blue1")], e
    cards = events(w, "YELLOW_CARD")
    assert len(cards) == 1 and cards[0]["reason"] == "UNSPORTING_BEHAVIOR_MINOR", cards


def test_multiple_defenders_judges_running_play_only():
    """soccer_ssl-19 (calibrated on TIGERs Sumatra): staying in the own defense area is judged in running play only; a
    field robot inside its area through 4.5 s of the other team's free kick (before the ball is in play) is not called,
    and that time does not count once the game runs (TIGERs Sumatra crosses its own area in stops and set pieces for
    up to 4.6 s; the first -19 builds judged stops, kick-offs and free kicks too and called it 2.8 times a match).
    Control: the robot staying on into running play is called after 3 s of it, not before."""
    w = world()
    only(w, B1)
    inside = (-F.HALF_L + 0.5, 0.6)
    place(w, B1, *inside)
    ball(w, 2.0, 0.0)
    R = w.referee
    R.force("FREE_KICK", "yellow", ball=w.ball.pos)
    run(w, 4.5, _hold(w, (B1, *inside)))
    assert R.state == "FREE_KICK", R.state
    assert not events(w, *MD_EVENTS), events(w, *MD_EVENTS)
    while R.state != "RUNNING":                                           # the free kick's 5 s run out
        run(w, 0.01, _hold(w, (B1, *inside)))
    run(w, 2.9, _hold(w, (B1, *inside)))
    assert not events(w, *MD_EVENTS), events(w, *MD_EVENTS)               # the free kick's time did not count
    run(w, 0.2, _hold(w, (B1, *inside)))
    e = events(w, *MD_EVENTS)
    assert [(x["type"], x["robot"]) for x in e] == [("MULTIPLE_DEFENDERS_WARNING", "blue1")], e


def test_multiple_defenders_touch_counts_a_robot_inside_its_own_goal():
    """soccer_ssl-19: a field robot whose centre is inside its own goal counts as entirely inside its defense area for
    the touch rule (§8.4.1: penalty kick for the other team, no foul)."""
    w = world()
    only(w, B1)
    place(w, B1, -F.HALF_L - 0.08, 0.0, 0.0)
    ball(w, -F.HALF_L + 0.5, 0.0, vel=(-1.0, 0.0, 0.0))
    running(w)
    run(w, 1.0)
    e = events(w, "DEFENDER_IN_DEFENSE_AREA")
    assert e and e[0]["team"] == "blue" and e[0]["robot"] == "blue1", (e, events(w, "GOAL"))
    assert w.referee.next_cmd == ("PENALTY", "yellow")


def test_attacker_touched_ball_in_opponent_defense_area():
    """§8.4.2.1: a robot partially inside the opponent defense area touches the ball -> non-stopping foul."""
    w = world()
    only(w, B2)
    place(w, B2, 3.5, 0.5, math.pi)
    ball(w, 3.0, 0.5, vel=(1.5, 0.0, 0.0))
    running(w)
    run(w, 1.0)
    f = events(w, "ATTACKER_TOUCHED_BALL_IN_DEFENSE_AREA")
    assert f and f[0]["team"] == "blue", f
    assert w.referee.state == "RUNNING"


def test_keeper_held_ball():
    """§8.4.1.7: the ball in a defense area for more than 10 s (Division B) -> foul of that team, free kick."""
    w = world()
    only(w, B0)
    place(w, B0, -4.3, 0.8, 0.0)
    running(w, -4.0, 0.3)
    run(w, 10.5)
    f = events(w, "KEEPER_HELD_BALL")
    assert f and f[0]["team"] == "blue", events(w, "KEEPER_HELD_BALL", "NO_PROGRESS_IN_GAME")
    assert w.referee.next_cmd[0] == "FREE_KICK" and w.referee.next_cmd[1] == "yellow"
    px, py = w.referee.placement
    assert not F.point_in_rect(px, py, F.defense_area(-1)) and abs(px) <= 2.5 or abs(py) >= 2.0


def test_no_progress_force_start():
    """§8.1: no progress for 10 s while both teams may play -> stop, then a force start."""
    w = world()
    only(w)
    running(w, 0.0, 1.0)
    run(w, 10.5)
    assert events(w, "NO_PROGRESS_IN_GAME") and w.referee.next_cmd == ("FORCE_START", None)
    run(w, 4.0)
    assert events(w, "FORCE_START") and w.referee.state == "RUNNING"


def test_stop_speed():
    """§8.4.3.2: faster than 1.5 m/s in stop for more than 0.3 s after a 2 s grace -> foul (once per robot and stop
    phase; TIGERs AutoReferee BotStopSpeedDetector)."""
    w = world()
    only(w, B2, Y2)
    place(w, B2, -3.0, 2.0, 0.0)
    place(w, Y2, 3.0, -1.0, math.pi)
    ball(w, 0.0, -2.0)
    w.referee.stop(("FREE_KICK", "yellow"), (0.0, -2.0))
    run(w, 2.8, Carrot(w, B2, 1, 0, 2.0), Carrot(w, Y2, -1, 0, 1.2))
    f = events(w, "BOT_TOO_FAST_IN_STOP")
    assert len(f) == 1 and f[0]["robot"] == "blue2" and f[0]["t"] > 2.0, f


def test_too_close_to_opponent_defense_area_in_stop():
    """§8.4.1.1: in stop, closer than 0.2 m to the opponent defense area after 2 s -> foul, free kick other team."""
    w = world()
    only(w, B2)
    place(w, B2, 3.3, 0.0, 0.0)
    ball(w, 0.0, -1.0)
    w.referee.stop(("FREE_KICK", "blue"), (0.0, -1.0))
    run(w, 2.5)
    f = events(w, "ATTACKER_TOO_CLOSE_TO_DEFENSE_AREA")
    assert f and f[0]["team"] == "blue", f
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")


def test_defender_too_close_to_free_kick():
    """§8.4.3.1: closer than 0.5 m to the ball during an opponent free kick (the AutoReferee's 20 mm tolerance) ->
    foul; §5.4 the free kick is in play 10 s later if nobody kicks."""
    w = world()
    only(w, B2)
    place(w, B2, 0.4, 0.0, math.pi)
    ball(w, 0.0, 0.0)
    w.referee.force("FREE_KICK", "yellow", ball=w.ball.pos)
    run(w, 0.5)
    f = events(w, "DEFENDER_TOO_CLOSE_TO_KICK_POINT")
    assert len(f) == 1 and f[0]["team"] == "blue", f
    place(w, B2, 1.5, 0.0, math.pi)
    run(w, 10.0)
    e = events(w, "BALL_IN_PLAY")
    assert e and e[0]["by"] == "timeout"


def test_stop_speed_needs_03_s_and_calls_once_per_2_s():
    """§8.4.3.2 as the TIGERs AutoReferee judges it (BotStopSpeedDetector, soccer_ssl-10): faster than 1.5 m/s for
    0.3 s or less is no foul; two robots too fast at the same time are called 2 s apart (one call per 2 s)."""
    from sim import referee as REF

    R = REF.Referee(5)
    R.ball = np.array([0.0, -2.0, F.BALL_R, 0, 0, 0], float)
    R.stop(("FREE_KICK", "yellow"), (0.0, -2.0))
    R.placed, R.placed_t = True, 0.0

    def step(t, vb2, vy2):
        R.t = t
        R.robots = {B2: (-3.0, 2.0, 0.0, vb2, 0.0, 0.0), Y2: (3.0, -1.0, 0.0, vy2, 0.0, 0.0)}
        R.on_field = {B2: True, Y2: True}
        R._stop_speed()

    t = 0.0
    while t < 2.5:  # B2 fast for 0.25 s only, after the grace
        step(t, 2.0 if 2.1 <= t < 2.35 else 0.0, 0.0)
        t = round(t + 0.01, 2)
    assert not [e for e in R.events if e["type"] == "BOT_TOO_FAST_IN_STOP"]
    while t < 6.0:  # both fast from 2.5 s on
        step(t, 2.0, 1.8)
        t = round(t + 0.01, 2)
    f = [e for e in R.events if e["type"] == "BOT_TOO_FAST_IN_STOP"]
    assert [e["robot"] for e in f] == ["blue2", "yellow2"], f
    assert 2.8 < f[0]["t"] < 2.85 and abs(f[1]["t"] - f[0]["t"] - 2.0) < 0.02, f


def test_defender_staying_close_is_called_once():
    """§8.4.3.1 as the TIGERs AutoReferee judges it (DefenderToKickPointDistanceDetector, soccer_ssl-10): a defender
    that stays too close to the kick point is called once (each call resets the kicking team's timer)."""
    w = world()
    only(w, B2)
    place(w, B2, 0.4, 0.0, math.pi)
    ball(w, 0.0, 0.0)
    w.referee.force("FREE_KICK", "yellow", ball=w.ball.pos)
    run(w, 5.0)
    f = events(w, "DEFENDER_TOO_CLOSE_TO_KICK_POINT")
    assert len(f) == 1 and f[0]["team"] == "blue", f


def test_defender_just_inside_the_margin_is_legal():
    """the AutoReferee's 20 mm tolerance: a defender's centre 0.5 + 0.09 - 0.015 m from the kick point is no foul."""
    w = world()
    only(w, B2)
    place(w, B2, 0.575, 0.0, math.pi)
    ball(w, 0.0, 0.0)
    w.referee.force("FREE_KICK", "yellow", ball=w.ball.pos)
    run(w, 1.0)
    assert not events(w, "DEFENDER_TOO_CLOSE_TO_KICK_POINT")


def test_stop_waits_while_a_team_has_too_many_robots():
    """GC readyToContinueFromStop: no continuing from a stop while a team has more robots than it may; the robot is
    taken off 10 s after the card (S11), then the game continues."""
    w = world()
    R = w.referee
    sideline(w, (B1, B2, B0, ("blue", 3), ("blue", 4)))
    ball(w, 0.0, 2.5)
    R.stop(("FORCE_START", None), (0.0, 2.5))
    for _ in range(3):
        R.foul("TEST_FOUL", "blue", ("blue", 3))
    run(w, 8.0)
    assert R.state == "STOP" and not events(w, "FORCE_START"), events(w, "FORCE_START", "ROBOT_REMOVED")
    run(w, 6.0)
    rem = events(w, "ROBOT_REMOVED")
    assert rem and events(w, "FORCE_START") and events(w, "FORCE_START")[0]["t"] > rem[0]["t"]


def test_too_many_robots_while_running_is_announced():
    """GC process_botremoved.go: a team still over its allowance 10 s after a card in play -> TOO_MANY_ROBOTS (no
    foul), stop, the robot taken off, force start next."""
    from sim import referee as REF

    w = world()
    R = w.referee
    running(w, 0.0, 1.0)
    for _ in range(3):
        R.foul("TEST_FOUL", "blue", ("blue", 3))
    np_s, REF.NO_PROGRESS_S = REF.NO_PROGRESS_S, 30.0  # (no no-progress stop before the removal)
    try:
        run(w, 10.2)
    finally:
        REF.NO_PROGRESS_S = np_s
    e = events(w, "TOO_MANY_ROBOTS")
    assert e and e[0]["team"] == "blue" and e[0]["foul"] is False, e
    assert R.fouls["blue"] == 3 and R.next_cmd == ("FORCE_START", None)


def test_touch_test_of_the_autoreferee():
    """TIGERs BotLastTouchedBallCalculator: within R + ball radius + 10 mm (plus the 50 ms segment); a chipped ball
    above a robot touches none."""
    from sim.referee import touching

    d0 = F.ROBOT_R + F.BALL_R
    assert touching(0.0, 0.0, d0 + 0.009, 0.0, F.BALL_R, 0.0, 0.0)
    assert not touching(0.0, 0.0, d0 + 0.011, 0.0, F.BALL_R, 0.0, 0.0)
    assert touching(0.0, 0.0, d0 + 0.015, 0.0, F.BALL_R, 1.0, 0.0)  # moving away: 10 mm behind it still count
    assert not touching(0.0, 0.0, d0 + 0.025, 0.0, F.BALL_R, 1.0, 0.0)
    assert touching(0.0, 0.0, d0 + 0.05, 0.0, F.BALL_R, -1.0, 0.0)  # coming at the robot: 50 mm ahead
    assert not touching(0.0, 0.0, d0, 0.0, 0.2, 0.0, 0.0)


def test_referee_options():
    """the referee options (parse_rules): defaults, a spec string, a bad value refused."""
    from sim.referee import RULE_DEFAULTS, parse_rules

    d = {"crash": "gc", "pushing": "gc", "ball_holding": "on", "defenders": "presence"}
    assert parse_rules(None) == RULE_DEFAULTS == d   # -18; -19: defenders=presence
    assert parse_rules("crash=gc,pushing=gc")["crash"] == "gc"
    assert parse_rules("crash=autoref, pushing=off") == dict(d, crash="autoref", pushing="off")
    assert parse_rules("pushing=autoref") == dict(d, pushing="autoref")  # switched on
    assert parse_rules("defenders=touch") == dict(d, defenders="touch")  # the touch rule alone (up to -18)
    try:
        parse_rules("crash=never")
    except ValueError:
        pass
    else:
        raise AssertionError("crash=never accepted")


def test_crash_autoref_option():
    """crash=autoref (TIGERs BotCollisionDetector): 2.5 m/s into a robot at rest is a crash of the faster robot; 0.8
    m/s is none."""
    w = world()
    w.referee.rules["crash"] = "autoref"
    only(w, B2, Y2)
    place(w, B2, -1.5, 0.5, 0.0)
    place(w, Y2, 0.5, 0.5, math.pi)
    ball(w, 0.0, -2.0)
    running(w)
    c = Carrot(w, B2, 1, 0, 2.5)

    def until_contact(w):  # (the brake look-ahead turns the robot at rest into one moving 0.3 m/s at the other)
        if events(w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN") or w.robot_pose(B2)[0][0] > 0.3:
            p, _ = w.robot_pose(B2)
            target(w, B2, p[0] - 0.05, p[1], 0.0)
        else:
            c(w)

    run(w, 2.0, until_contact)
    f = events(w, "BOT_CRASH_UNIQUE")
    assert len(f) == 1 and f[0]["team"] == "blue" and f[0]["judge"] == "autoref", events(
        w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN")
    w2 = world()
    w2.referee.rules["crash"] = "autoref"
    only(w2, B2, Y2)
    place(w2, B2, -1.0, 0.5, 0.0)
    place(w2, Y2, 0.5, 0.5, math.pi)
    ball(w2, 0.0, -2.0)
    running(w2)
    run(w2, 2.0, Carrot(w2, B2, 1, 0, 0.8))
    assert not events(w2, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN")


def _crash_world(mode, vb, vy, xb=-1.5, xy=0.5):
    w = world()
    w.referee.rules["crash"] = mode
    only(w, B2, Y2)
    place(w, B2, xb, 0.5, 0.0)
    place(w, Y2, xy, 0.5, math.pi)
    ball(w, 0.0, -2.0)
    running(w)
    pol = [Carrot(w, B2, 1, 0, vb)] + ([Carrot(w, Y2, -1, 0, vy)] if vy else [])
    run(w, 3.0, *pol)
    return w


def test_crash_gc_option():
    """crash=gc (the game controller's majority of the TIGERs and the ER-Force auto-referee; the default since
    soccer_ssl-10a): a fast robot into one at rest is called by both: accepted 1 s after the first proposal; a robot
    at 1.2 m/s into one at rest is a legal contact for both (no proposal, no call)."""
    w = _crash_world("gc", 2.5, 0.0)
    f = events(w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN")
    assert f and f[0]["type"] == "BOT_CRASH_UNIQUE" and f[0]["team"] == "blue" and f[0]["judge"] == "gc", f
    w = _crash_world("gc", 1.2, 0.0)
    assert not events(w, "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN", "PROPOSAL_REJECTED"), events(w, "PROPOSAL_REJECTED")


def _push_world(mode):
    w = world()
    if mode is not None:
        w.referee.rules["pushing"] = mode
    only(w, B2, Y2)
    place(w, B2, 0.0, 0.5, 0.0)
    place(w, Y2, 0.181, 0.5, math.pi)
    ball(w, 0.0, -2.0)
    running(w)

    def gives_way(w):
        p, _ = w.robot_pose(Y2)
        target(w, Y2, p[0], p[1], p[2])

    run(w, 3.5, Carrot(w, B2, 1, 0, 0.5), gives_way)
    return w


def test_pushing_autoref_and_off_options():
    """pushing=autoref (TIGERs PushingDetector: the opponent pushed more than 0.2 m) calls the push; pushing=off (the
    AutoReferee's default: the human referee's call) does not."""
    w = _push_world("autoref")
    f = events(w, "BOT_PUSHED_BOT")
    assert f and f[0]["team"] == "blue" and f[0]["victim"] == "yellow2" and f[0]["judge"] == "autoref", f
    w = _push_world("off")
    assert not events(w, "BOT_PUSHED_BOT")
    w = _push_world("gc")  # ER-Force's autoref has no pushing rule: never a majority
    assert not events(w, "BOT_PUSHED_BOT")


# ------------------------------------------------------------------------------------- pushing (soccer_ssl-17, -18)
def _pushed_carrier(mode, push_s=3.0):
    """blue 2 holds the ball on its dribbler and gives way; yellow 2 drives into its back at 0.5 m/s for push_s."""
    w = world()
    if mode is not None:
        w.referee.rules["pushing"] = mode
    only(w, B2, Y2)
    place(w, B2, 0.0, 0.5, 0.0)
    place(w, Y2, -0.181, 0.5, 0.0)
    x0, y0 = w.kick_point(B2)
    ball(w, x0, y0)
    running(w)
    w.apply("blue", 2, "dribble", dict(rpm=5000))
    run(w, 0.3)

    def gives_way(w):                       # the carrier yields to the push (a target 2 cm ahead of where it is)
        p, _ = w.robot_pose(B2)
        target(w, B2, p[0] + 0.02, p[1], p[2])

    run(w, push_s, Carrot(w, Y2, 1, 0, 0.5), gives_way)
    return w, x0


def test_pushing_is_not_called_by_default():
    """soccer_ssl-18: pushing (§8.4.1.2) is not called by default (gc, as the league judges by default: the TIGERs
    AutoReferee ships its PushingDetector switched off and ER-Force's autoref has no pushing rule); contact is
    governed by the crash rule. soccer_ssl-17 called it by default (autoref). A match configuration that switches it
    on (pushing=autoref, the plugin's RCB_SSL_REFEREE_RULES) still calls the same push."""
    from sim.referee import RULE_DEFAULTS, parse_rules
    assert RULE_DEFAULTS["pushing"] == "gc" and world().referee.rules["pushing"] == "gc"
    w = _push_world(None)
    pb, _ = w.robot_pose(Y2)
    assert pb[0] > 0.181 + 0.3, pb                                          # the opponent was pushed well over 0.2 m
    assert not events(w, "BOT_PUSHED_BOT"), events(w, "BOT_PUSHED_BOT")
    w = _push_world(parse_rules("pushing=autoref")["pushing"])
    f = events(w, "BOT_PUSHED_BOT")
    assert f and f[0]["team"] == "blue" and f[0]["victim"] == "yellow2" and f[0]["judge"] == "autoref", f


def test_pushed_ball_carrier_is_not_called_for_dribbling():
    """§8.4.1.8 with §8.4.1.2 (soccer_ssl-17, kept in -18): an opponent pushing the ball carrier from behind moves it
    with the ball; that travel is not the carrier's dribbling, under every pushing option. By default (soccer_ssl-18:
    pushing not called) and with pushing=off, a carrier pushed well over 1 m is called for nothing and nobody is
    called (the push is detected for the exemption only); with pushing=autoref the pusher is called (BOT_PUSHED_BOT),
    never the carrier. Up to soccer_ssl-14 the carrier was called once pushed 1 m, the pusher never."""
    for mode in (None, "off", "gc"):
        w, x0 = _pushed_carrier(mode, push_s=7.0)
        assert w.referee.rules["pushing"] == (mode or "gc")
        assert w.ball.pos[0] - x0 > 1.2, (mode, w.ball.pos, x0)            # pushed with the ball well over 1 m
        assert not events(w, "BOT_DRIBBLED_BALL_TOO_FAR"), (mode, events(w, "BOT_DRIBBLED_BALL_TOO_FAR"))
        assert not events(w, "BOT_PUSHED_BOT"), (mode, events(w, "BOT_PUSHED_BOT"))
        assert B2 in w.referee.dribble                                     # one unbroken spell
        assert np.hypot(*w.referee.dribble_ex[B2]) > 1.0, mode
    w, x0 = _pushed_carrier("autoref")
    f = events(w, "BOT_PUSHED_BOT")
    assert f and f[0]["team"] == "yellow" and f[0]["victim"] == "blue2", f
    assert not events(w, "BOT_DRIBBLED_BALL_TOO_FAR")


def test_unpushed_carrier_with_an_opponent_close_behind_is_called():
    """the exclusion needs contact: a carrier dribbling 1.2 m on its own with an opponent following 0.3 m behind (no
    contact) is called for excessive dribbling (§8.4.1.8)."""
    w = world()
    only(w, B2, Y2)
    place(w, B2, 0.0, 0.5, 0.0)
    place(w, Y2, -0.3, 0.5, 0.0)
    x0, y0 = w.kick_point(B2)
    ball(w, x0, y0)
    running(w)
    w.apply("blue", 2, "dribble", dict(rpm=5000))
    run(w, 2.5, Carrot(w, B2, 1, 0, 0.8), Carrot(w, Y2, 1, 0, 0.8))
    f = events(w, "BOT_DRIBBLED_BALL_TOO_FAR")
    assert f and f[0]["team"] == "blue" and f[0]["pushed_m"] == 0.0, f
    assert not events(w, "BOT_PUSHED_BOT")


def test_fair_challenge_for_the_ball_is_no_push():
    """a duel for a loose ball (§8.4.1.2 NOTE: robots pushing with similar force are not at fault): two robots meet at
    the ball from opposite sides at 0.6 m/s and press on it for 2 s; no pushing call, no crash, by default and with
    pushing switched on (pushing=autoref)."""
    for mode in (None, "autoref"):
        w = world()
        if mode is not None:
            w.referee.rules["pushing"] = mode
        only(w, B2, Y2)
        place(w, B2, -0.6, 0.5, 0.0)
        place(w, Y2, 0.6, 0.5, math.pi)
        ball(w, 0.0, 0.5)
        running(w)
        run(w, 3.0, Carrot(w, B2, 1, 0, 0.6), Carrot(w, Y2, -1, 0, 0.6))
        f = events(w, "BOT_PUSHED_BOT", "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN")
        assert not f, (mode, f)
        pb, _ = w.robot_pose(B2)
        py, _ = w.robot_pose(Y2)
        assert py[0] - pb[0] < 0.3, (pb, py)                               # they did meet at the ball


def test_contact_with_a_defender_in_its_area_is_no_push_unless_pushed_in():
    """the PushingDetector's defense-area clause needs travel here (§8.4.1.2: both robots travel; soccer_ssl-17): an
    attacker pressing on a defender that holds its spot inside its own defense area is not called (the detector
    called it at once, 0 m: 13 of the 29 calls of the golden matches); pushing a defender from outside into its
    defense area is called even under 0.2 m. (pushing=autoref: the option that calls pushing; soccer_ssl-18 does not
    call it by default.)"""
    w = world()
    w.referee.rules["pushing"] = "autoref"
    only(w, B2, Y2)
    da = w.referee.own_da("blue")
    bx = da[1] - 0.3
    place(w, B2, bx, 0.0, 0.0)
    place(w, Y2, bx + 0.181, 0.0, math.pi)
    ball(w, 2.0, 2.0)
    running(w)
    run(w, 2.0, lambda w: target(w, Y2, bx + 0.17, 0.0, math.pi), lambda w: target(w, B2, bx, 0.0, 0.0))  # pressing
    assert w.referee.push_first, "no contact"                               # (they are in contact)
    assert not events(w, "BOT_PUSHED_BOT"), events(w, "BOT_PUSHED_BOT")
    w = world()
    w.referee.rules["pushing"] = "autoref"
    only(w, B2, Y2)
    bx = da[1] + 0.09 + 0.05
    place(w, B2, bx, 0.0, 0.0)
    place(w, Y2, bx + 0.181, 0.0, math.pi)
    ball(w, 2.0, 2.0)
    running(w)

    def gives_way(w):
        p, _ = w.robot_pose(B2)
        target(w, B2, p[0] - 0.02, p[1], p[2])

    run(w, 2.0, Carrot(w, Y2, -1, 0, 0.3), gives_way)
    f = events(w, "BOT_PUSHED_BOT")
    assert f and f[0]["team"] == "yellow" and f[0]["distance"] < 0.2, f


def test_ball_holding_off_option():
    """ball_holding=off: two robots around the ball are not judged (the human referee's call)."""
    w = world()
    w.referee.rules["ball_holding"] = "off"
    only(w, B1, B2)
    place(w, B1, 0.0, 0.13, -math.pi / 2)
    place(w, B2, 0.0, -0.13, math.pi / 2)
    running(w, 0.0, 0.0)
    run(w, 1.5)
    assert not events(w, "BOT_HELD_BALL_DELIBERATELY")


# ------------------------------------------------------------------------------------------------ restarts and stages
def test_kickoff_and_ball_in_play():
    """§5.3.2: robots in their own halves -> 2 s later the kick-off; §5.4 the ball is in play after moving 0.05 m; the
    clock (§4.4.1) runs only from the kick-off on."""
    w = world()
    R = w.referee
    assert R.state == "PREPARE_KICKOFF" and R.for_team == "blue"
    run(w, 2.1)
    assert R.state == "KICKOFF" and R.play_time < 0.15
    w.apply("blue", 1, "kick", dict(speed=2.0, armed_for=1.0))
    run(w, 0.8, Carrot(w, B1, 1, 0, 0.5))
    e = events(w, "BALL_IN_PLAY")
    assert e and e[0]["by"] == "moved" and e[0]["robot"] == "blue1", e
    assert R.state == "RUNNING"


def test_kickoff_robots_out_of_position_are_moved():
    """§5.3.2 + S1: a robot in the opponent half 10 s into the kick-off preparation is moved, one foul."""
    w = world()
    place(w, Y2, -1.0, 1.0, math.pi)  # yellow's own half is x > 0 in the first half
    run(w, 10.2)
    f = events(w, "ROBOTS_OUT_OF_POSITION")
    assert f and f[0]["team"] == "yellow" and f[0]["robots"] == ["yellow2"], f
    assert w.robot_pose(Y2)[0][0] > 0.0
    assert events(w, "KICKOFF")


def test_half_time_switches_ends():
    """§4.4.1 two halves; the teams change ends at half time; the second half starts with the other team's kick-off."""
    w = world(half_s=4.0)
    run(w, 7.0)
    assert events(w, "HALF_TIME")
    R = w.referee
    assert R.half == 2 and R.sign("blue") == -1 and R.for_team == "yellow"
    assert all(w.robot_pose(("blue", k))[0][0] > 0 for k in range(5))
    run(w, 2.5)
    assert events(w, "KICKOFF")[-1]["team"] == "yellow"


def test_level_after_full_time_goes_to_shootout_and_penalty_goal():
    """S5 (§10): level after two halves -> shoot-out, penalty kicks (§5.3.5); a shot into the goal counts."""
    w = world(half_s=3.0)
    run(w, 14.0)
    R = w.referee
    assert events(w, "FULL_TIME") and R.stage == "SHOOTOUT", events(w, "FULL_TIME", "SHOOTOUT_START")
    assert R.state in ("PREPARE_PENALTY", "PENALTY") and R.penalty["team"] == "blue"
    assert sum(w.on_field.values()) == 2
    run(w, 2.2)
    assert R.state == "PENALTY"
    # blue1 shoots past the keeper at the -x? no: blue attacks -x in the second half
    p, _ = w.robot_pose(B1)
    bx, by = w.ball.pos[:2]
    gx = -4.5
    yaw = math.atan2(0.3 - by, gx - bx)
    target(w, B1, p[0], p[1], yaw)
    run(w, 0.6)
    w.apply("blue", 1, "kick", dict(speed=5.0, armed_for=3.0))
    run(w, 3.0, Carrot(w, B1, math.cos(yaw), math.sin(yaw), 0.4, yaw=yaw))
    k = events(w, "SHOOTOUT_KICK")
    assert k and k[0]["team"] == "blue" and k[0]["goal"] is True, k
    assert R.shootout["goals"]["blue"] == 1


def test_level_full_time_is_a_draw_where_the_fixture_allows_one():
    """core 0.5.2 (10-28 / 10-30): in a fixture that allows a draw (the Championship round robin) a level full time
    ends the match as a draw (no shoot-out, no winner); a decided score keeps its winner; without the fixture's
    permission the same level score goes to the shoot-out (S5)."""
    for draws, score, stage, winner, how in ((True, (1, 1), "POST_GAME", None, "DRAW"),
                                             (True, (2, 1), "POST_GAME", "blue", "REGULAR_TIME"),
                                             (False, (1, 1), "SHOOTOUT", None, None)):
        w = world()
        R = w.referee
        R.draws = draws
        R.stage, R.half = "SECOND_HALF", 2
        R.score = {"blue": score[0], "yellow": score[1]}
        R._end_half()
        assert R.stage == stage and R.winner == winner, (draws, score, R.stage, R.winner)
        end = events(w, "MATCH_END")
        assert (end[-1]["how"] if end else None) == how, end
        assert R.shootout is None or not draws


def test_shootout_decision_and_sudden_death_without_a_round_limit():
    """§10 (5 attempts each, stops when a team cannot catch up; then "each team takes another attempt in the same order
    as before until the score of the two teams is different"; IFAB Law 10, kicks from the penalty mark), soccer_ssl-19:
    sudden death has no round limit: 15 rounds level go on, and the first round with one goal decides (up to soccer_ssl-18
    a coin toss after 10 rounds). Control: 100 level rounds (only a software fault gets there) end with the event
    SHOOTOUT_SAFETY_CAP and the seeded coin toss."""
    w = world()
    R = w.referee
    R.stage, R.half = "SECOND_HALF", 2
    R._start_shootout()
    for g_blue, g_yellow in [(1, 0), (1, 0), (1, 0), (0, 0)]:
        R._shootout_record("blue", g_blue)
        R._shootout_record("yellow", g_yellow)
    assert R.stage == "POST_GAME" and R.winner == "blue"  # 3:0 after 4 rounds: yellow cannot catch up
    w2 = world(seed=7)
    R = w2.referee
    R.stage, R.half = "SECOND_HALF", 2
    R._start_shootout()
    first = R.shootout["order"][0]
    second = R.shootout["order"][1]
    for _ in range(15):
        R._shootout_record(first, False)
        assert R.stage == "SHOOTOUT"
        R._shootout_record(second, False)
    assert R.stage == "SHOOTOUT" and not events(w2, "COIN_TOSS", "SHOOTOUT_SAFETY_CAP"), events(w2, "COIN_TOSS")
    R._shootout_record(first, False)
    R._shootout_record(second, True)                                     # round 16: decided by the goal
    assert R.stage == "POST_GAME" and R.winner == second and not events(w2, "COIN_TOSS")
    w3 = world(seed=7)
    R = w3.referee
    R.stage, R.half = "SECOND_HALF", 2
    R._start_shootout()
    first, second = R.shootout["order"]
    for k in range(100):
        R._shootout_record(first, True)
        R._shootout_record(second, True)
    cap = events(w3, "SHOOTOUT_SAFETY_CAP")
    assert cap and cap[0]["rounds"] == 100 and events(w3, "COIN_TOSS"), cap
    assert R.stage == "POST_GAME" and R.winner in ("blue", "yellow")


def test_penalty_kick_procedure():
    """§5.3.5: after a multiple-defenders foul the penalty is prepared (keeper on the goal line, others 1 m behind the
    ball), started 2 s after the positions are legal, and a goal is given; then the other team kicks off."""
    from sim.world import penalty_formation

    w = world()
    R = w.referee
    w.referee.stop(("PENALTY", "yellow"), F.penalty_mark(-1))
    run(w, 3.1)
    assert R.state == "PREPARE_PENALTY"
    for rid, pose in penalty_formation(5, 1, "yellow", (1.5, 0.0)).items():
        place(w, rid, *pose)
    run(w, 2.2)
    assert R.state == "PENALTY", (R.state, R._penalty_check(1.5, 0.0) if R.penalty else None)
    yaw = math.atan2(0.3 - 0.0, -4.5 - 1.5)
    p, _ = w.robot_pose(Y1)
    target(w, Y1, p[0], p[1], yaw)
    run(w, 0.5)
    w.apply("yellow", 1, "kick", dict(speed=5.0, armed_for=3.0))
    run(w, 3.0, Carrot(w, Y1, math.cos(yaw), math.sin(yaw), 0.4, yaw=yaw))
    g = events(w, "GOAL")
    assert g and g[0]["team"] == "yellow" and g[0].get("penalty"), events(w, "GOAL", "PENALTY_KICK_FAILED")
    assert R.next_cmd == ("KICKOFF", "blue")


def _penalty_world():
    """a penalty for yellow at the blue goal (x = -HALF_L), every robot in its legal spot, the normal start given."""
    from sim.world import penalty_formation

    w = world()
    R = w.referee
    R.stop(("PENALTY", "yellow"), F.penalty_mark(-1))
    run(w, 3.1)
    assert R.state == "PREPARE_PENALTY"
    for rid, pose in penalty_formation(5, 1, "yellow", (1.5, 0.0)).items():
        place(w, rid, *pose)
    run(w, 2.2)
    assert R.state == "PENALTY", R.state
    return w


def _penalty_events(w):
    return events(w, "GOAL", "PENALTY_KICK_FAILED", "BOT_DRIBBLED_BALL_TOO_FAR", "BOT_KICKED_BALL_TOO_FAST",
                  "PENALTY_POSITIONS", "PENALTY_RETAKE", "YELLOW_CARD")


def test_penalty_positions_are_judged_before_the_normal_start_only():
    """soccer_ssl-19 (as the game controller: positions are checked before the normal start; no auto-referee judges
    them during the kick): the keeper stepping 0.5 m off its line and a defender 0.5 m behind the ball after the normal
    start are not called; the kick goes on and times out after 10 s (penalty kick failed, a free kick for the
    defending team), no retake, no card. The first -19 builds judged positions until the ball was in play and retook
    the kick (an endless retake loop in shoot-outs against TIGERs Sumatra, whose keeper leaves its line at once).
    Control: before the normal start a keeper off its line keeps the penalty in its preparation."""
    from sim.world import penalty_formation

    w = world()
    R = w.referee
    R.stop(("PENALTY", "yellow"), F.penalty_mark(-1))
    run(w, 3.1)
    assert R.state == "PREPARE_PENALTY"
    for rid, pose in penalty_formation(5, 1, "yellow", (1.5, 0.0)).items():
        place(w, rid, *pose)
    out = (-F.HALF_L + 0.5, 0.0)
    place(w, B0, *out)
    run(w, 3.0, _hold(w, (B0, *out)))
    assert R.state == "PREPARE_PENALTY", R.state                      # control: not started with the keeper off
    w = _penalty_world()
    R = w.referee
    spot = (-1.0, 1.0)                                                # blue 1 0.5 m behind the ball (at -1.5, 0)
    place(w, B0, *out)
    place(w, B1, *spot)
    run(w, 10.3, _hold(w, (B0, *out), (B1, *spot)))
    f = events(w, "PENALTY_KICK_FAILED")
    assert f and f[0]["why"] == "TIMEOUT", _penalty_events(w)
    assert not events(w, "PENALTY_POSITIONS", "PENALTY_RETAKE", "YELLOW_CARD"), _penalty_events(w)
    assert R.next_cmd == ("FREE_KICK", "blue"), R.next_cmd


def _penalty_carry(w, speed=0.6, carry_s=3.5, kick=5.0):
    """yellow 1 takes the ball on its dribbler and carries it towards the blue goal (aimed 0.35 m off its centre) at
    `speed` for carry_s, then kicks."""
    gx, gy = -F.HALF_L, 0.35
    bx, by = w.ball.pos[0], w.ball.pos[1]
    yaw = math.atan2(gy - by, gx - bx)
    p, _ = w.robot_pose(Y1)
    target(w, Y1, p[0], p[1], yaw)
    run(w, 0.5)
    w.apply("yellow", 1, "dribble", dict(rpm=5000))
    run(w, carry_s, Carrot(w, Y1, math.cos(yaw), math.sin(yaw), speed, yaw=yaw))
    carried = math.hypot(w.ball.pos[0] - bx, w.ball.pos[1] - by)
    w.apply("yellow", 1, "kick", dict(speed=kick, armed_for=2.0))
    run(w, 1.5, Carrot(w, Y1, math.cos(yaw), math.sin(yaw), speed, yaw=yaw))
    return carried


def test_penalty_kicker_may_dribble_more_than_1m():
    """soccer_ssl-19: no excessive-dribbling call during a penalty kick (the AutoReferee's DribblingDetector runs in
    RUNNING only, DribblingDetector.java:36; its game state stays PENALTY for the whole kick, GameStateCalculator.java
    :206; in the 2023-26 Division A logs the kickers that scored dribbled 2.4-5.3 m first): the kicker carries the ball
    about 1.7 m and scores. Up to the first -19 builds that was a foul and a failed kick. Control
    (test_excessive_dribbling): the same carry in a running game is called."""
    w = _penalty_world()
    carried = _penalty_carry(w)
    assert carried > 1.3, carried                                     # on the dribbler, well over 1 m
    g = events(w, "GOAL")
    assert g and g[0]["team"] == "yellow" and g[0].get("penalty"), _penalty_events(w)
    assert not events(w, "BOT_DRIBBLED_BALL_TOO_FAR")
    assert w.referee.next_cmd == ("KICKOFF", "blue")


def test_penalty_ball_speed_is_not_called():
    """soccer_ssl-19: the ball speed is not called during a penalty kick (BallSpeedingDetector.java:35: RUNNING only;
    the AutoReferee's game state stays PENALTY for the whole kick, GameStateCalculator.java:206): a 7.5 m/s penalty
    scores. Up to the first -19 builds it was a non-stopping foul and a failed kick. Control
    (test_ball_speed_over_65_is_a_foul_and_cancels_the_goal): 7.5 m/s in a running game is a foul."""
    w = _penalty_world()
    _penalty_shot_at(w, 7.5)
    g = events(w, "GOAL")
    assert g and g[0]["team"] == "yellow" and g[0].get("penalty"), _penalty_events(w)
    assert not events(w, "BOT_KICKED_BALL_TOO_FAST"), _penalty_events(w)


def test_penalty_ball_moving_back_is_not_called_and_times_out():
    """soccer_ssl-19: the ball moving backwards during a penalty kick is not called (no auto-referee detector; it was
    the platform's S1 reading of §5.3.5 "the ball has to only move towards the opponent goal"): a ball rolling 0.3 m
    back from the mark is no failed kick; the kick times out after 10 s as before (control: TIMEOUT is kept). Up to
    the first -19 builds it was BALL_MOVED_BACKWARDS."""
    w = _penalty_world()
    bx, by = w.ball.pos[0], w.ball.pos[1]
    ball(w, bx, by, vel=(0.6, 0.0, 0.0))                              # away from the blue goal (at -x)
    run(w, 1.5)
    assert w.ball.pos[0] > bx + 0.2, w.ball.pos
    assert w.referee.state == "PENALTY" and not events(w, "PENALTY_KICK_FAILED"), _penalty_events(w)
    run(w, 9.0)
    f = events(w, "PENALTY_KICK_FAILED")
    assert f and f[0]["why"] == "TIMEOUT", _penalty_events(w)


def _penalty_shot_at(w, speed, aim_y=0.35, run_s=3.0):
    """yellow 1 turns at the ball towards (-HALF_L, aim_y) and kicks it at `speed` (the mark is 6 m out)."""
    bx, by = w.ball.pos[0], w.ball.pos[1]
    yaw = math.atan2(aim_y - by, -F.HALF_L - bx)
    p, _ = w.robot_pose(Y1)
    target(w, Y1, p[0], p[1], yaw)
    run(w, 0.5)
    w.apply("yellow", 1, "kick", dict(speed=speed, armed_for=3.0))
    run(w, run_s, Carrot(w, Y1, math.cos(yaw), math.sin(yaw), 0.4, yaw=yaw))


def test_penalty_keeper_save_still_ends_the_kick():
    """control for soccer_ssl-19's penalty changes (kept as the TIGERs PenaltyKickFailedDetector judges it): a shot
    straight at the keeper that it turns back by more than 90 degrees is a failed kick (KEEPER_SAVED)."""
    w = _penalty_world()
    k, _ = w.robot_pose(B0)
    _penalty_shot_at(w, 5.0, aim_y=k[1], run_s=4.5)
    f = events(w, "PENALTY_KICK_FAILED")
    assert f and f[0]["why"] == "KEEPER_SAVED", _penalty_events(w)
    assert not events(w, "GOAL")


def test_cards():
    """§8.4: every third foul a yellow card; §5.5.1 one robot fewer for 120 s of playing time, removed within 10 s
    (else by the referee, then a force start); a third card while two are active is red (§5.5.2)."""
    w = world()
    R = w.referee
    running(w, 0.0, 1.0)
    for _ in range(3):
        R.foul("TEST_FOUL", "blue", ("blue", 3))
    assert events(w, "YELLOW_CARD") and R.allowed("blue") == 4
    run(w, 10.2)
    rem = events(w, "ROBOT_REMOVED")
    assert rem and rem[0]["robot"] == "blue3" and not w.on_field[("blue", 3)], rem
    assert w.robot_pose(("blue", 3))[0][1] < -F.WALL_Y  # off the field, outside the walls
    assert R.next_cmd == ("FORCE_START", None)
    assert w.apply("blue", 3, "move", dict(x=0, y=0, theta=0))["status"] == "refused"
    for _ in range(3):
        R.foul("TEST_FOUL", "blue", ("blue", 2))
    assert len(R.yellow["blue"]) == 2 and R.allowed("blue") == 3
    for _ in range(3):
        R.foul("TEST_FOUL", "blue", ("blue", 4))
    assert R.red["blue"] == 1 and events(w, "RED_CARD") and R.allowed("blue") == 2
    R.play_time += 121.0
    R._expire_cards()
    assert R.allowed("blue") == 4 and len(events(w, "YELLOW_CARD_EXPIRED")) == 2


def test_goal_invalid_with_too_many_robots():
    """§7: no goal while the scoring team has more robots on the field than allowed (yellow card not served yet)."""
    w = world()
    only(w, B0, B1, B2, ("blue", 3), ("blue", 4))  # all five blue robots stay on; yellow's are off
    R = w.referee
    for _ in range(3):
        R.foul("TEST_FOUL", "blue", ("blue", 3))
    kick_from(w, B2, 3.0, 0.0, 0.0, 3.0)
    inv = events(w, "INVALID_GOAL")
    assert inv and inv[0]["reason"] == "TOO_MANY_ROBOTS", events(w, "GOAL", "INVALID_GOAL")


def test_substitution_out_only_from_substitution_area():
    """§9.1.2, §9.2: a robot can be taken out only from its substitution area, with the ball 0.5 m away."""
    w = world()
    running(w, 0.0, 1.0)
    assert w.substitute_out("blue", 2) == "not_in_substitution_area"
    place(w, B2, -0.5, -3.1, 0.0)
    w.step()
    assert w.substitute_out("blue", 2) == "ok" and not w.on_field[B2]
    R = w.referee
    assert w.execute("blue", 2, "substitute", {"to": "on"})["status"] == "automatic" and not w.on_field[B2]
    w.return_robot(B2, (-0.5, -3.1, 0.0))  # back on (the platform's return, soccer_ssl-17: tests/test_division_a.py)
    w.step()
    for _ in range(3):
        R.foul("TEST_FOUL", "blue", None)
    place(w, B2, -0.5, -3.1, 0.0)
    w.step()
    assert w.substitute_out("blue", 2) == "ok"


def test_determinism():
    """the same seed and commands give the same match, bit for bit."""

    def play(seed):
        w = world(seed=seed)
        out = []
        for k in range(400):
            if k == 210:
                w.apply("blue", 1, "kick", dict(speed=4.0, armed_for=0.5))
            if k == 260:
                w.apply("yellow", 2, "move", dict(x=-0.5, y=0.3, theta=0.0))
            w.step()
        out.append(w.snapshot())
        out.append([e for e in w.referee.events])
        return out

    assert play(3) == play(3)


if __name__ == "__main__":
    sys.exit(1 if run_all(globals()) else 0)
