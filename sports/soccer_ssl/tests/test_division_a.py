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
    """soccer_ssl-13 (FIX705B 11-05; GC ballPlacementRequired before continuing from STOP): TSS-F02 1210-1229 s, a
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
    """soccer_ssl-11 (Chi 11-02): the 2 s of interference run over the whole non-placing team: two robots taking turns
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
    """soccer_ssl-11 (Chi 11-02; §8.4.3.4 NOTE: the human referee may place the ball himself): a placement that runs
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
