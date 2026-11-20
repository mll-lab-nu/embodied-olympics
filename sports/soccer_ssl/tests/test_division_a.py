"""Division A (the main configuration since soccer_ssl-2): the rulebook's differences from Division B (appendix
"Differences Between Divisions") in the physical world: the field, 11 robots, the 5 s timings, no aimless kick, the
robots' ball placement (§5.2) with its success, failure, interference and referee fallbacks, the goal substitution
area (§9.1.1). Run: python3 sports/soccer_ssl/tests/test_division_a.py [name-filter ...]."""

from __future__ import annotations

import math
import os
import sys

os.environ["SSL_TEST_DIVISION"] = "A"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import DIV, F, ball, events, place, run, run_all, running, sideline, world  # noqa: E402

from sim import referee as R  # noqa: E402

B1, B2, B0 = ("blue", 1), ("blue", 2), ("blue", 0)
Y1, Y2, Y0 = ("yellow", 1), ("yellow", 2), ("yellow", 0)


def setup():
    DIV.use("A")


def stop_for(w, nxt, pos, ball_left=True):
    """a stop with the next command nxt = (command, team) and the placement position pos (world)."""
    r = w.referee
    r.ball[:2] = w.ball.pos[:2]
    r.stop(nxt, pos)
    r.ball_left = ball_left


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / 0.01))):
        w.step()
        if cond(w):
            return True
    return False


# ------------------------------------------------------------------------------------------------ the field
def test_field_dimensions_division_a():
    """§2.1: 12 x 9 m, margins 0.6 m behind the goal lines and 0.3 m along the touch lines, defense areas 3.6 x 1.8 m,
    penalty marks 8 m from the goals, goals 1.8 m wide; Division B comes back with use("B")."""
    setup()
    assert (F.FIELD_LENGTH, F.FIELD_WIDTH) == (12.0, 9.0)
    assert (F.WALL_X, F.WALL_Y) == (6.6, 4.8)
    assert (F.CARPET_X, F.CARPET_Y) == (6.7, 5.2)
    assert F.defense_area(1)[:2] == (6.0 - 1.8 - 0.005, 6.0 + 0.005)
    assert abs(F.defense_area(1)[3] - (1.8 + 0.005)) < 1e-9
    assert F.penalty_mark(1) == (-2.0, 0.0) and F.penalty_mark(-1) == (2.0, 0.0)
    assert F.GOAL_W == 1.8 and F.in_goal(6.05, 0.85, 0.02) == 1 and F.in_goal(6.05, 0.95, 0.02) == 0
    w = world()
    names = {w.model.geom(i).name for i in range(w.model.ngeom)}
    assert {"wall_pos_x", "goal_pos_back", "goal_neg_foam_back"} <= names
    gid = w.model.geom("wall_pos_x").id
    assert abs(w.model.geom_pos[gid][0] - (6.6 + F.WALL_T / 2)) < 1e-9
    DIV.use("B")
    assert (F.FIELD_LENGTH, F.WALL_X, F.GOAL_W, F.penalty_mark(1)[0]) == (9.0, 4.8, 1.0, -1.5)
    DIV.use("A")


def test_eleven_robots_and_legal_formations():
    """§3.1: 11 robots per team; the kick-off formation of each half and each kicking team is legal (§5.3.2); the
    penalty formation is legal (§5.3.5)."""
    setup()
    w = world()
    assert w.n == 11 and len(w.ids) == 22
    from sim.world import kickoff_formation, penalty_formation

    r = w.referee
    for half in (1, 2):
        for kicking in ("blue", "yellow"):
            r.half = half
            r.robots = {rid: (*p, 0, 0, 0) for rid, p in kickoff_formation(11, 3, half, kicking).items()}
            r.on_field = {rid: True for rid in r.robots}
            r.for_team = kicking
            assert r._kickoff_check() == [], (half, kicking, r._kickoff_check())
            mark = F.penalty_mark(r.sign(kicking))
            r.penalty = dict(team=kicking, shootout=False)
            r.robots = {rid: (*p, 0, 0, 0) for rid, p in penalty_formation(11, half, kicking, mark).items()}
            assert r._penalty_check(*mark) == [], (half, kicking, r._penalty_check(*mark))
            pts = [p[:2] for p in r.robots.values()]
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    assert math.dist(pts[i], pts[j]) > 0.2, (pts[i], pts[j])
    r.penalty = None


# ------------------------------------------------------------------------------------------------ timings
def test_free_kick_in_play_after_5_s():
    """§5.4 (Division A): a free kick is in play 5 s after the command (B: 10 s)."""
    setup()
    w = world()
    sideline(w, keep=(B1,))
    place(w, B1, -2.0, 0.0)
    ball(w, 0.0, 0.0)
    w.referee.force("FREE_KICK", "blue", ball=w.ball.pos)
    run(w, 4.8)
    assert not events(w, "BALL_IN_PLAY")
    run(w, 0.4)
    e = events(w, "BALL_IN_PLAY")
    assert e and e[0]["by"] == "timeout"


def test_no_progress_and_keeper_held_after_5_s():
    """§8.1 / §8.4.1.7 (Division A): 5 s."""
    setup()
    w = world()
    sideline(w)
    running(w, 1.0, 1.0)
    run(w, 4.8)
    assert not events(w, "NO_PROGRESS_IN_GAME")
    run(w, 0.4)
    assert events(w, "NO_PROGRESS_IN_GAME")
    w = world()
    sideline(w)
    running(w, -5.5, 0.5)  # in the blue defense area (blue defends -x in the first half)
    run(w, 5.3)
    assert [e for e in events(w, "KEEPER_HELD_BALL") if e["team"] == "blue"]


def test_no_aimless_kick_in_division_a():
    """§6.2.3 applies in Division B only: a ball touched in the own half that leaves over the opponent goal line is a
    goal kick for the other team (BALL_LEFT_FIELD_GOAL_LINE), not an aimless kick."""
    setup()
    w = world()
    sideline(w, keep=(B2,))
    place(w, B2, -1.0, 2.5, 0.0)
    ball(w, *w.kick_point(B2))
    running(w)
    w.apply("blue", 2, "kick", dict(speed=6.0, mode="flat", armed_for=0.3))
    run(w, 4.0)
    assert not events(w, "AIMLESS_KICK")
    e = events(w, "BALL_LEFT_FIELD_GOAL_LINE")
    assert e and e[0]["team"] == "blue"
    assert w.referee.next_cmd == ("FREE_KICK", "yellow")


# ------------------------------------------------------------------------------------------------ ball placement (§5.2)
def test_placement_not_needed_when_the_ball_is_close():
    """§5.2: no placement when the ball rests within 1 m of the position, inside the field, 0.7 m from the defense
    areas; the game goes on from where the ball lies."""
    setup()
    w = world()
    sideline(w)
    ball(w, 0.5, 0.3)
    stop_for(w, ("FREE_KICK", "blue"), (0.0, 0.0))
    run(w, 1.2)
    assert events(w, "BALL_PLACEMENT_NOT_NEEDED") and not events(w, "BALL_PLACEMENT")
    assert run_until(w, lambda w: w.referee.state == "FREE_KICK", 4.0)
    assert math.hypot(w.ball.pos[0] - 0.5, w.ball.pos[1] - 0.3) < 0.01  # not moved by the referee


def _placing(w, team, target):
    stop_for(w, ("FREE_KICK", team), target)
    assert run_until(w, lambda w: w.referee.state == "BALL_PLACEMENT", 1.5)
    assert w.referee.for_team == team and w.referee.placement_team == team


def test_placement_success_and_free_kick_at_once():
    """§5.2: the team in favour places; success after > 2 s with the ball within 0.15 m, still, no robot within
    0.05 m (own free kick); GC: the free kick follows at once."""
    setup()
    w = world()
    sideline(w, keep=(B2,))
    place(w, B2, -3.0, -3.0)
    ball(w, 2.0, -3.0)
    _placing(w, "blue", (3.0, 1.0))
    st = w.referee.status()
    assert st["command"] == "BALL_PLACEMENT" and st["placement_time_left"] > 29.0
    ball(w, 3.05, 1.02)  # "the robots" bring it (a teleport stands for them)
    assert not run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 1.0)  # not before 2 s
    assert run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 2.0)
    assert run_until(w, lambda w: w.referee.state == "FREE_KICK", 0.3)
    assert w.referee.for_team == "blue"
    assert math.hypot(w.ball.pos[0] - 3.05, w.ball.pos[1] - 1.02) < 0.01


def test_ball_moved_after_a_robot_placement_is_placed_again():
    """soccer_ssl-13 (GC ballPlacementRequired before continuing from STOP): in a match a
    placing robot carried the ball away while leaving, it rolled over the goal line and the free kick still started
    (out at once, no toucher: the kicking team lost its free kick). Now the ball the robots left is checked before
    the restart like a referee's: off its spot by more than 0.15 m or out of the field, the robots place it again
    (once per stop, the same team), then the referee puts it on the point by hand; the free kick starts from there."""
    setup()
    w = world()
    sideline(w, keep=(B2,))
    place(w, B2, -3.0, -3.0)
    ball(w, 2.0, -3.0)
    _placing(w, "blue", (3.0, 1.0))
    ball(w, 3.05, 1.02)
    assert run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 3.0)
    ball(w, 6.3, -2.5)                                    # carried off and over the goal line during the stop
    assert not run_until(w, lambda w: w.referee.state == "FREE_KICK", 1.0)
    moved = events(w, "BALL_MOVED_AFTER_PLACEMENT")
    assert len(moved) == 1 and moved[0]["placed_at"] == [3.05, 1.02], moved
    assert w.referee.state == "BALL_PLACEMENT" and w.referee.placement_team == "blue"
    assert not events(w, "BALL_LEFT_FIELD_GOAL_LINE")
    ball(w, 2.98, 0.97)                                   # placed again
    assert run_until(w, lambda w: len(events(w, "PLACEMENT_SUCCEEDED")) == 2, 3.0)
    ball(w, 3.5, 1.0)                                     # moved again (0.52 m, in the field): the referee places it
    assert run_until(w, lambda w: w.referee.state == "FREE_KICK", 1.0)
    assert len(events(w, "BALL_MOVED_AFTER_PLACEMENT")) == 2 and len(events(w, "BALL_PLACEMENT")) == 2
    assert w.referee.for_team == "blue"
    assert math.hypot(w.ball.pos[0] - 3.0, w.ball.pos[1] - 1.0) < 0.01


def test_ball_still_on_its_spot_after_a_robot_placement_is_not_touched():
    """soccer_ssl-13: a ball that stays within 0.15 m of where the robots left it goes on as before (no new
    placement, not moved by the referee)."""
    setup()
    w = world()
    sideline(w, keep=(B2,))
    place(w, B2, -3.0, -3.0)
    ball(w, 2.0, -3.0)
    _placing(w, "blue", (3.0, 1.0))
    ball(w, 3.05, 1.02)
    assert run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 3.0)
    ball(w, 3.12, 1.02)
    assert run_until(w, lambda w: w.referee.state == "FREE_KICK", 1.0)
    assert not events(w, "BALL_MOVED_AFTER_PLACEMENT")
    assert math.hypot(w.ball.pos[0] - 3.12, w.ball.pos[1] - 1.02) < 0.01


def test_placement_needs_robots_away():
    """§5.2: a robot within 0.05 m (own free kick) of the ball keeps the placement from succeeding."""
    setup()
    w = world()
    sideline(w, keep=(B2,))
    place(w, B2, -3.0, -3.0)
    ball(w, 2.0, -3.0)
    _placing(w, "blue", (3.0, 1.0))
    ball(w, 3.0, 1.0)
    place(w, B2, 3.0 - 0.12, 1.0, 0.0)  # centre 0.12 m < 0.09 + 0.05
    assert not run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 3.0)
    place(w, B2, 3.0 - 0.3, 1.0, 0.0)
    assert run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 1.0)


# soccer_ssl-18: the placement counts on the ball the cameras see (the AutoReferee's camera-tracked ball)
def _hide_ball(w, hidden=True):
    """no camera detects the ball from the next frame on (SSL-Vision's missed detections at 100 %): a ball the cameras
    cannot see, as under a placer's body; hidden=False: seen again (0 % missed)."""
    w.ssl_vision.R["missing_ball_detections"] = 1.0 if hidden else 0.0


def _seen_world():
    setup()
    w = world(ssl_vision=True)
    assert w.referee.camera_ball
    sideline(w, keep=(B2,))
    place(w, B2, -3.0, -3.0)
    ball(w, 2.0, -3.0)
    return w


def test_placement_with_a_hidden_ball_waits_until_the_cameras_see_it():
    """soccer_ssl-18 (§5.2, TIGERs BallPlacementSucceededDetector on the camera-tracked ball): a ball at the position,
    still, robots away, but hidden from every camera does not count; once the cameras show it, the placement succeeds
    after 0.2 s of frames delivered to the players (the 40 ms vision delay on top), not before."""
    w = _seen_world()
    _placing(w, "blue", (3.0, 1.0))
    _hide_ball(w)
    ball(w, 3.05, 1.02)
    assert not run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 4.0)
    assert w.referee.state == "BALL_PLACEMENT"
    _hide_ball(w, False)
    t0 = w.referee.t
    assert run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 1.0)
    dt = w.referee.t - t0
    assert R.PLACEMENT_SEEN_S + 0.04 - 1e-6 <= dt <= R.PLACEMENT_SEEN_S + 0.1, dt
    assert run_until(w, lambda w: w.referee.state == "FREE_KICK", 0.3) and w.referee.for_team == "blue"


def test_placement_with_a_visible_ball_succeeds_as_before():
    """soccer_ssl-18: a ball the cameras see all along succeeds at the same control step as without SSL-Vision (the
    0.2 s of sightings are long done when the 2 s minimum ends): at most PLACEMENT_SEEN_S later in any case."""
    t_ok = {}
    for vision in (False, True):
        setup()
        w = world(ssl_vision=vision)
        sideline(w, keep=(B2,))
        place(w, B2, -3.0, -3.0)
        ball(w, 2.0, -3.0)
        _placing(w, "blue", (3.0, 1.0))
        t0 = w.referee.placement_t0
        ball(w, 3.05, 1.02)
        assert run_until(w, lambda w: bool(events(w, "PLACEMENT_SUCCEEDED")), 3.0), vision
        t_ok[vision] = w.referee.t - t0
    assert t_ok[False] <= t_ok[True] <= t_ok[False] + R.PLACEMENT_SEEN_S, t_ok
    assert t_ok[True] == t_ok[False], t_ok


def test_placement_with_a_ball_hidden_throughout_fails_as_before():
    """soccer_ssl-18: a ball that stays hidden from the cameras never counts: after 30 s the placement fails as any
    failed placement does (counter + 1, the free kick to the other team, which places next)."""
    w = _seen_world()
    _placing(w, "blue", (3.0, 1.0))
    _hide_ball(w)
    ball(w, 3.0, 1.0)
    assert run_until(w, lambda w: bool(events(w, "PLACEMENT_FAILED")), 30.5)
    r = w.referee
    assert not events(w, "PLACEMENT_SUCCEEDED")
    assert r.placement_failures["blue"] == 1 and r.next_cmd == ("FREE_KICK", "yellow")
    assert run_until(w, lambda w: w.referee.state == "BALL_PLACEMENT", 1.5)
    assert r.placement_team == "yellow"


def test_placement_failure_other_team_then_referee():
    """§5.2 / appendix A: after 30 s the placement fails (counter + 1); the ball left the field, so the free kick goes
    to the other team, which places next; when it fails too, the referee places and play goes on."""
    setup()
    w = world()
    sideline(w)
    ball(w, 2.0, -3.0)
    _placing(w, "blue", (3.0, 1.0))
    assert run_until(w, lambda w: bool(events(w, "PLACEMENT_FAILED")), 30.5)
    r = w.referee
    assert r.placement_failures["blue"] == 1 and r.next_cmd == ("FREE_KICK", "yellow")
    assert run_until(w, lambda w: w.referee.state == "BALL_PLACEMENT", 1.5)
    assert r.placement_team == "yellow"
    assert run_until(w, lambda w: len(events(w, "PLACEMENT_FAILED")) == 2, 30.5)
    assert run_until(w, lambda w: bool(events(w, "BALL_PLACED_BY_REFEREE")), 1.5)
    assert math.hypot(w.ball.pos[0] - 3.0, w.ball.pos[1] - 1.0) < 0.01
    assert r.next_cmd == ("FREE_KICK", "blue")  # "the original command"
    assert run_until(w, lambda w: w.referee.state == "FREE_KICK", 3.0) and r.for_team == "blue"


def test_placement_interference_adds_10_s_and_one_foul():
    """§8.4.3.4: a robot of the other team within 0.5 m of the ball-to-position line for more than 2 s: a foul (one
    per placement counts) and 10 s more for the placement."""
    setup()
    w = world()
    sideline(w, keep=(Y1, Y2))
    place(w, Y1, 2.5, -1.0)  # on the line from (2, -3) to (3, 1)
    place(w, Y2, 2.8, 0.2)
    ball(w, 2.0, -3.0)
    _placing(w, "blue", (3.0, 1.0))
    dl = w.referee.placement_deadline
    run(w, 1.8)
    assert not events(w, "BOT_INTERFERED_PLACEMENT")
    run(w, 0.5)
    e = events(w, "BOT_INTERFERED_PLACEMENT")
    assert len(e) == 2 and sum(1 for x in e if x["foul"]) == 1
    assert abs(w.referee.placement_deadline - (dl + 20.0)) < 1e-6
    assert w.referee.fouls["yellow"] == 1


def test_placement_interference_is_timed_over_the_team():
    """soccer_ssl-11 (11-02): the 2 s of interference run over the whole non-placing team: two robots taking turns
    inside the stadium (each under 2 s) are called once the team's time has run out."""
    setup()
    w = world()
    sideline(w, keep=(Y1, Y2))
    place(w, Y1, 2.5, -1.0)  # on the line from (2, -3) to (3, 1)
    place(w, Y2, 6.0, 4.0)
    ball(w, 2.0, -3.0)
    _placing(w, "blue", (3.0, 1.0))
    run(w, 1.5)
    place(w, Y1, 6.0, -4.0)   # Y1 leaves after 1.5 s, Y2 steps in at once
    place(w, Y2, 2.8, 0.2)
    run(w, 0.4)
    assert not events(w, "BOT_INTERFERED_PLACEMENT")
    run(w, 0.4)               # nobody stayed 2 s, the team did
    e = events(w, "BOT_INTERFERED_PLACEMENT")
    assert len(e) == 1 and e[0]["foul"], e


def test_interfered_placement_that_fails_is_placed_by_the_referee():
    """soccer_ssl-11 (11-02; §8.4.3.4 NOTE: the human referee may place the ball himself): a placement that runs
    out after the other team was called for interfering is no failure of the placing team; the referee places the
    ball and the original command (blue's free kick) follows."""
    setup()
    w = world()
    sideline(w, keep=(Y1,))
    place(w, Y1, 2.5, -1.0)
    ball(w, 2.0, -3.0)
    _placing(w, "blue", (3.0, 1.0))
    assert run_until(w, lambda w: bool(events(w, "BOT_INTERFERED_PLACEMENT")), 2.5)
    r = w.referee
    assert run_until(w, lambda w: bool(events(w, "PLACEMENT_INTERFERED")), 0.5)   # stopped at once
    assert not events(w, "PLACEMENT_FAILED") and r.placement_failures["blue"] == 0
    assert events(w, "BALL_PLACED_BY_REFEREE")[-1]["reason"] == "PLACEMENT_INTERFERED"
    assert math.hypot(w.ball.pos[0] - 3.0, w.ball.pos[1] - 1.0) < 0.01
    assert r.next_cmd == ("FREE_KICK", "blue")
    assert run_until(w, lambda w: w.referee.state == "FREE_KICK", 3.0) and r.for_team == "blue"


def test_placement_unreachable_ball_is_placed_by_the_referee():
    """§5.2: a ball in a goal (or behind it, or in a field corner) is not placed by the robots."""
    setup()
    w = world()
    sideline(w)
    ball(w, 6.1, 0.2)
    stop_for(w, ("FREE_KICK", "yellow"), F.goal_kick_pos(6.1, 0.2))
    run(w, 1.2)
    e = events(w, "BALL_PLACED_BY_REFEREE")
    assert e and e[0]["reason"] == "BALL_UNREACHABLE" and not events(w, "BALL_PLACEMENT")


def test_force_start_placing_team_drawn_by_chance():
    """§5.2: before a force start a team drawn by chance places (the placement stream of the seed: reproducible)."""
    setup()
    teams = []
    for seed in range(1, 9):
        w = world(seed=seed)
        sideline(w)
        ball(w, 1.0, 1.0)
        stop_for(w, ("FORCE_START", None), (3.0, -2.0), ball_left=False)
        assert run_until(w, lambda w: w.referee.state == "BALL_PLACEMENT", 1.5)
        teams.append(w.referee.placement_team)
    assert set(teams) == {"blue", "yellow"}, teams
    w = world(seed=1)
    sideline(w)
    ball(w, 1.0, 1.0)
    stop_for(w, ("FORCE_START", None), (3.0, -2.0), ball_left=False)
    run_until(w, lambda w: w.referee.state == "BALL_PLACEMENT", 1.5)
    assert w.referee.placement_team == teams[0]


def test_five_failures_stop_a_team_placing():
    """§5.2: a team with 5 placement failures may not place for the rest of the half; the other team places."""
    setup()
    w = world()
    sideline(w)
    w.referee.placement_failures["blue"] = R.PLACEMENT_FAILURES_MAX
    ball(w, 2.0, -3.0)
    stop_for(w, ("FREE_KICK", "blue"), (3.0, 1.0))
    assert run_until(w, lambda w: w.referee.state == "BALL_PLACEMENT", 1.5)
    assert w.referee.placement_team == "yellow"


# ------------------------------------------------------------------------------------------------ goal substitution area
def test_goal_substitution_area_does_not_count():
    """§9.1.1 / §3.1 (Division A): a robot in its goal substitution area does not count towards the allowed robots, so
    after a card the team may park one there instead of taking it off; a robot there may be substituted out."""
    setup()
    w = world()
    r = w.referee
    sideline(w)  # everybody off; bring blue back
    for k in range(11):
        w.return_robot(("blue", k), (-1.0 - 0.3 * k, 3.5 if k % 2 else -3.5, 0.0))
    running(w, 2.0, 0.0)
    r.card("blue", "yellow", reason="TEST")
    assert r.allowed("blue") == 10
    place(w, ("blue", 7), -6.45, -2.5)  # behind its own goal line (blue defends -x), centre 0.15 m from the wall
    run(w, 11.0)
    assert not events(w, "ROBOT_REMOVED")
    assert r.count_on_field("blue") == 10
    assert w.execute("blue", 7, "substitute", {"to": "off"})["status"] == "ok"


# ------------------------------------------------------------------------------------------------ robots coming back
def returns(w, team=None):
    """the platform's returns (soccer_ssl-17): ROBOT_SUBSTITUTED_IN by the platform, of one team or both."""
    return [e for e in events(w, "ROBOT_SUBSTITUTED_IN") if e.get("by") == "platform" and team in (None, e["team"])]


def in_sub_area(w, rid):
    """§9.1.2: the robot in its team's substitution area: the field margin within 1 m of the halfway line, own half."""
    (x, y, _), _ = w.robot_pose(rid)
    return abs(x) <= 1.0 + 1e-6 and abs(y) > F.HALF_W and x * w.referee.sign(rid[0]) < 0


def test_card_robot_returns_for_both_teams_when_the_card_expires():
    """§5.5.1: a yellow card costs a robot for 120 s of playing time, then the team plays with all its robots again.
    The platform's robot handler brings the robot back for both teams alike (soccer_ssl-17, S11), as the league's
    simulation controller does (handler_robot_count.go). Up to soccer_ssl-14 only the robot handler's substitute(on)
    brought it back, so the scripted levels and the practice player, which have none, lost a robot for the rest of the
    match with every card the referee served."""
    setup()
    w = world()
    r = w.referee
    running(w, 3.0, 1.0)
    for team in ("yellow", "blue"):
        r.card(team, "yellow", reason="TEST", offender=(team, 5))
    run(w, 11.0)                                           # neither team takes a robot off: the referee does (S11)
    assert sorted(e["robot"] for e in events(w, "ROBOT_REMOVED")) == ["blue5", "yellow5"]
    assert r.count_on_field("yellow") == r.count_on_field("blue") == 10
    run(w, 4.0)
    assert not returns(w), "a robot came back while its card was running"
    for team in ("yellow", "blue"):                        # the cards' 120 s of playing time, shortened: both expire
        r.yellow[team] = [r.play_time + 0.5]
    running(w, 3.0, 1.0)
    run(w, 5.0)
    assert events(w, "YELLOW_CARD_EXPIRED") and r.allowed("yellow") == r.allowed("blue") == 11
    for team in ("yellow", "blue"):
        assert r.count_on_field(team) == 11 and w.on_field[(team, 5)], (team, returns(w))
        assert [e["robot"] for e in returns(w, team)] == [f"{team}5"]
        assert in_sub_area(w, (team, 5)), w.robot_pose((team, 5))
    t = sorted(e["t"] for e in returns(w))
    assert t[1] - t[0] >= R.RETURN_GAP_S - 1e-6, t      # one robot at a time


def test_return_waits_as_the_league_simulation_controller():
    """the moment (handler_robot_count.go): once the team has been short for 3 s; in STOP at once, in any other state
    only with the ball at least 2 m from the halfway line."""
    setup()
    w = world()
    r = w.referee
    np_s, R.NO_PROGRESS_S = R.NO_PROGRESS_S, 60.0           # (no no-progress stop while the ball rests)
    try:
        running(w, 0.5, 1.0)
        w.remove_robot(("yellow", 4))                       # the team is one short (as after an expired card)
        t0 = w.referee.t
        for _ in range(500):                                # 5 s with the ball near the halfway line, the game running
            w.step()
            assert r.state == "RUNNING", r.state
        assert not w.on_field[("yellow", 4)], "returned with the ball within 2 m of the halfway line"
        running(w, -2.5, 1.0)
        w.step()
        assert w.on_field[("yellow", 4)], "not returned with the ball 2.5 m from the halfway line"
        assert returns(w)[-1]["t"] - t0 >= 3.0 - 1e-6
        running(w, 0.5, 1.0)                                # the ball near the halfway line, but a stop: 3 s, then
        w.remove_robot(("blue", 4))                         # at once
        stop_for(w, ("FORCE_START", None), (0.5, 1.0), ball_left=False)
        t1 = r.t
        assert not run_until(w, lambda w: w.on_field[("blue", 4)], 2.9)
        assert run_until(w, lambda w: w.on_field[("blue", 4)], 0.3)   # the ball 0.5 m from the halfway line
        assert returns(w, "blue")[-1]["t"] - t1 >= 3.0 - 1e-6
    finally:
        R.NO_PROGRESS_S = np_s


def test_return_enters_a_free_spot_of_the_substitution_area():
    """the returning robot never enters on the ball or inside another robot (the league's controller: a spot free of
    robots within 0.2 m; here also the ball 0.5 m away, the stop distance), always inside its substitution area
    (§9.1.2: within 1 m of the halfway line); with no free spot it waits. Up to soccer_ssl-14 the entry spot only
    avoided robots, went up to 3.05 m from the halfway line and took the last spot when all were taken."""
    from sim.world import ENTRY_X, SUB_Y, entry_pose
    setup()
    assert entry_pose("blue", 1, [], (0.0, 0.0)) == (-0.3, SUB_Y, math.pi / 2)   # blue defends -x in the first half
    assert entry_pose("blue", 1, [(-0.35, SUB_Y)], (0.0, 0.0))[0] == -0.6                # robots: 0.2 m clear
    assert entry_pose("blue", 1, [], (-0.35, SUB_Y))[0] == -0.9                 # the ball: 0.5 m clear
    assert entry_pose("blue", 1, [(-d, SUB_Y) for d in ENTRY_X], (0.0, 0.0)) is None
    assert entry_pose("yellow", 1, [], (0.0, 0.0))[0] == 0.3 and entry_pose("blue", 2, [], (0.0, 0.0))[0] == 0.3
    assert all(0.0 < d <= 1.0 for d in ENTRY_X)
    w = world()
    running(w, 3.0, 1.0)
    w.remove_robot(("blue", 9))
    blockers = [("blue", 10), ("yellow", 10), ("blue", 5), ("yellow", 9)]
    for rid, d in zip(blockers, (0.15, 0.45, 0.75, 1.05)):   # every spot of blue's substitution area taken
        place(w, rid, -d, SUB_Y, math.pi / 2)
    hold = {rid: w.robot_pose(rid)[0] for rid in blockers}

    def stay(w):
        for rid, p in hold.items():
            w.rigs[rid].set_base_target(*p)

    run(w, 5.0, stay)
    assert not w.on_field[("blue", 9)], "entered although every spot was taken"
    place(w, ("blue", 5), -3.0, -2.0)                        # the spots 0.7 and 0.8 m are free again
    hold.pop(("blue", 5))
    run(w, 0.5, stay)
    assert w.on_field[("blue", 9)]
    (x, y, _), _ = w.robot_pose(("blue", 9))
    assert abs(x + 0.7) < 0.02 and abs(y - SUB_Y) < 0.02, (x, y)


def test_red_card_robot_never_returns():
    """§5.5.2: a red card's robot stays off for the rest of the match: the team's allowance is lower for good."""
    setup()
    w = world()
    r = w.referee
    running(w, 3.0, 1.0)
    r.card("blue", "red", reason="TEST", offender=("blue", 5))
    run(w, 11.0)
    assert not w.on_field[("blue", 5)] and r.allowed("blue") == 10
    running(w, 3.0, 1.0)
    run(w, 6.0)
    assert not w.on_field[("blue", 5)] and not returns(w) and r.count_on_field("blue") == 10


def test_substitute_on_brings_nobody_back_early():
    """both teams have the same rights (soccer_ssl-17): the robot handler's substitute(to = on) is answered "automatic"
    and changes nothing; the robot comes back when the platform returns it, as for a team without a program. Up to
    soccer_ssl-14 `on` put the robot back at once, at any moment, a right the scripted levels and the practice player
    did not have."""
    setup()
    w = world()
    r = w.referee
    running(w, 3.0, 1.0)
    r.card("blue", "yellow", reason="TEST", offender=("blue", 5))
    assert w.execute("blue", 5, "substitute", {"to": "off"})["status"] == "ok"
    r.yellow["blue"] = []
    r.card_t["blue"] = []
    w.step()
    res = w.execute("blue", 5, "substitute", {"to": "on"})
    assert res["status"] == "automatic" and not w.on_field[("blue", 5)], res
    assert w.execute("blue", 4, "substitute", {"to": "on"})["status"] == "already_on_field"
    assert not run_until(w, lambda w: w.on_field[("blue", 5)], 2.8)
    assert run_until(w, lambda w: w.on_field[("blue", 5)], 0.5)


def test_robot_parked_in_the_goal_substitution_area_is_not_doubled():
    """a team may park a carded robot in its goal substitution area (§9.1.1: it does not count) and drive it back out
    itself; the platform counts it as present (the league's controller counts every robot it sees), so it brings back
    only a robot that is off the field, never one too many."""
    setup()
    w = world()
    r = w.referee
    running(w, 3.0, 1.0)
    r.card("yellow", "yellow", reason="TEST", offender=("yellow", 5))
    r.card("yellow", "yellow", reason="TEST", offender=("yellow", 6))
    gx = -r.sign("yellow") * (F.WALL_X - 0.1)
    place(w, ("yellow", 3), gx, 0.0)                        # the team's own parking of one carded robot
    run(w, 11.0)                                             # the other one the referee takes off (its last offender)
    assert not w.on_field[("yellow", 6)] and w.on_field[("yellow", 3)] and r.in_goal_sub_area(("yellow", 3))
    assert r.count_on_field("yellow") == 9 == r.allowed("yellow")
    r.yellow["yellow"] = r.yellow["yellow"][1:]              # one card expired: 10 allowed, 10 present (3 parked)
    running(w, 3.0, 1.0)
    run(w, 5.0)
    assert not w.on_field[("yellow", 6)], "brought back while the team's own parked robot can come back itself"
    r.yellow["yellow"] = []                                  # the other card expired: 11 allowed, 10 present
    running(w, 3.0, 1.0)
    run(w, 5.0)
    assert w.on_field[("yellow", 6)] and not returns(w, "blue")


def test_substitution_behind_own_goal_is_no_transport():
    """a robot taken off in the goal substitution area behind its own goal (§9.2) comes back at the halfway line only
    after the platform's 3 s wait, about as late as it could drive there (at most 0.2 s sooner on the longest such
    path, from rest to rest at the robot's limits) and a robot short meanwhile: no transport across the field. Up to
    soccer_ssl-14 substitute(on) put it at the halfway line in the next control step."""
    setup()
    w = world()
    r = w.referee
    np_s, R.NO_PROGRESS_S = R.NO_PROGRESS_S, 60.0
    try:
        running(w, 3.0, 1.0)
        gx = -r.sign("blue") * (F.WALL_X - 0.1)
        place(w, ("blue", 3), gx, 0.0)
        w.step()
        t0 = r.t
        assert w.execute("blue", 3, "substitute", {"to": "off"})["status"] == "ok"
        assert w.execute("blue", 3, "substitute", {"to": "on"})["status"] == "automatic"
        assert run_until(w, lambda w: w.on_field[("blue", 3)], 4.0)
        (x, y, _), _ = w.robot_pose(("blue", 3))
        dt = r.t - t0
    finally:
        R.NO_PROGRESS_S = np_s
    # the shortest drive from the goal substitution area to the entry spot at the robot's limits (3 m/s, 4.7 m/s^2
    # accelerating, 5.9 m/s^2 braking), from rest to rest
    d, v, a, b = math.hypot(x - gx, y), 3.0, 4.7, 5.9
    drive = v / a + v / b + (d - v * v / (2 * a) - v * v / (2 * b)) / v
    assert dt >= 3.0 - 1e-6 and dt > drive - 0.2, (dt, drive, d)


# ------------------------------------------------------------------------------------------------ the finite bound
def test_half_game_time_limit():
    """S18: a half ends at the latest at game time 900 s (1800 s for the second), whatever its playing time."""
    setup()
    w = world()
    sideline(w)
    ball(w, 1.0, 1.0)
    stop_for(w, ("FORCE_START", None), (3.0, -2.0), ball_left=False)
    w.data.time = R.HALF_GAME_LIMIT_S - 0.05
    run(w, 0.2)
    e = events(w, "HALF_GAME_TIME_LIMIT")
    assert e and e[0]["half"] == 1 and w.referee.stage == "SECOND_HALF", e
    assert events(w, "HALF_TIME")


# ------------------------------------------------------------------------------------------------ the plugin
def test_plugin_formats_and_schemas():
    """The main formats play Division A (11 robots, the larger field); the *_b formats Division B (5 robots)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for d in (root, os.path.join(root, "framework")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import plugin as P  # noqa: PLC0415
    from core.sport import MatchConfig  # noqa: PLC0415

    m = P.SPORT.build(MatchConfig(sport="soccer_ssl", format="match", seats=("A",), seed=1, first="A", level=1))
    assert m.division == "A" and m.w.n == 11 and P.N == 11
    assert P.SCHEMA["move"]["x"]["max"] == 6.8 and P.SCHEMA["batch"]["commands"]["max_items"] == 11
    assert P.robots_of("A") == tuple(range(11))
    e = m.team_event({"type": "BOT_CRASH_UNIQUE", "team": "yellow", "robot": "yellow10", "victim": "blue7"}, "blue")
    assert e["robot"] == "them10" and e["victim"] == "us7" and e["team"] == "them", e
    DIV.use("A")


if __name__ == "__main__":
    sys.exit(1 if run_all(globals()) else 0)
