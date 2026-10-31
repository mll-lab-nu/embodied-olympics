"""The built-in teams (builtin_players.py) and the scripted levels (opponents/) in both divisions: the field
configuration, the 11-robot machinery (assignment, vectorised ball / reach models, one command per robot per act),
Division A's robot ball placement (§5.2) by the reference team and by a scripted level, and the cost of a decision.
Run: python3 sports/soccer_ssl/tests/test_players.py [name-filter]."""

from __future__ import annotations

import itertools
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import SPORT_DIR, run_all  # noqa: E402

sys.path.insert(0, os.path.join(SPORT_DIR, "screen"))
import mujoco  # noqa: E402

import builtin_players as BP  # noqa: E402


def side(*a, **kw):
    """screen/worldrun.side, imported when used: core.testkit imports every test module to find the exploit tests in
    the sport's image, where the screening directory is not shipped."""
    from worldrun import side as f  # noqa: PLC0415

    return f(*a, **kw)


def use_division(div):
    from worldrun import use_division as f  # noqa: PLC0415

    return f(div)


def test_configure_field_both_divisions():
    """B: the numbers the players were tuned with (9 x 6 m); A: sim/field.py's geometry; scale factors."""
    use_division("B")
    assert (BP.HALF_L, BP.HALF_W, BP.GOAL_HALF_W, BP.DA_DEPTH, BP.DA_HALF_W) == (4.5, 3.0, 0.5, 1.0, 1.0)
    assert (BP.SX, BP.SY, BP.SG, BP.N_TEAM, BP.ROBOT_PLACEMENT) == (1.0, 1.0, 1.0, 5, False)
    assert BP.OPP_GOAL == (4.5, 0.0) and BP.Outbox().per_act == 5
    use_division("A")
    from sim import field as F

    g = F.geometry()
    assert (BP.HALF_L, BP.HALF_W, BP.WALL_X, BP.WALL_Y) == (g["half_length"], g["half_width"], g["wall_x"], g["wall_y"])
    assert (BP.GOAL_HALF_W, BP.DA_DEPTH, BP.DA_HALF_W, BP.PEN_X) == (0.9, 1.8, 1.8, -2.0)
    assert BP.N_TEAM == 11 and BP.ROBOT_PLACEMENT and BP.Outbox().per_act == 11
    # the spec form (TeamPlayer) and a division name give the same field
    BP.configure_field("B")
    BP.TeamPlayer("reference", spec={"field_geometry": g, "match": {"robots_per_team": 11}})
    assert BP.HALF_L == 6.0 and BP.N_TEAM == 11


def test_assign_matches_brute_force():
    """the 11-robot assignment (Hungarian) finds the optimum on small random cases and a bijection on 10."""
    rng = random.Random(3)

    class V:
        own = {}

    for trial in range(40):
        n = rng.choice((6, 7))
        m = n + rng.choice((0, 1))
        V.own = {i: BP.Bot((rng.uniform(-6, 6), rng.uniform(-4.5, 4.5)), 0.0) for i in range(n)}
        spots = [(rng.uniform(-6, 6), rng.uniform(-4.5, 4.5)) for _ in range(m)]
        got = BP.assign(list(range(n)), spots, V)
        assert len(set(got.values())) == n
        c = sum(BP.dist(V.own[i].p, q) ** 2 for i, q in got.items())
        best = min(sum(BP.dist(V.own[i].p, spots[j]) ** 2 for i, j in zip(range(n), perm))
                   for perm in itertools.permutations(range(m), n))
        assert c <= best + 1e-9, (trial, c, best)
    V.own = {i: BP.Bot((rng.uniform(-6, 6), rng.uniform(-4.5, 4.5)), 0.0) for i in range(1, 11)}
    got = BP.assign(list(range(1, 11)), BP.zone_spots((0.0, 0.0)), V)
    assert len(got) == 10 and len(set(got.values())) == 10


def test_vectorised_models_agree():
    """intercepts / lane_margins (numpy, all robots at once) agree with intercept / lane_margin."""
    use_division("A")
    rng = random.Random(5)
    for _ in range(60):
        b = (rng.uniform(-5, 5), rng.uniform(-4, 4))
        a = rng.uniform(-math.pi, math.pi)
        sp = rng.uniform(0.0, 6.0)
        path = BP.BallPath(b, (sp * math.cos(a), sp * math.sin(a)), sliding=rng.random() < 0.5,
                           v_switch=BP.ROLL_RATIO * sp)
        P = [(rng.uniform(-6, 6), rng.uniform(-4.5, 4.5)) for _ in range(11)]
        V = [(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(11)]
        for (p, v), it in zip(zip(P, V), BP.intercepts(P, V, path, react=0.1)):
            ref = BP.intercept(p, v, path, react=0.1)
            assert (it is None) == (ref is None), (it, ref)
            if it is not None:
                assert abs(it[0] - ref[0]) < 0.041 and BP.dist(it[1], ref[1]) < 0.25, (it, ref)
        L = rng.uniform(1.5, 6.0)
        m1 = BP.lane_margin(path, L, list(zip(P, V)), react=0.05)
        m2 = BP.lane_margins([path], [L], list(zip(P, V)), react=0.05)[0]
        assert abs(m1 - m2) < 1e-6 or (m1 == -1.0 and m2 == -1.0), (m1, m2)


def _drive(w, sides, seconds, check=None):
    for _ in range(int(seconds / 0.01)):
        for s in sides.values():
            s.tick(w)
        if check is not None:
            check(w)
        w.step()


def test_eleven_robot_teams_act():
    """11 v 11: the reference in an agent's seat sends at most one command per robot and skill per act (a batch of at
    most 11, skill_api BATCH_MAX); the scripted L3 commands all its robots; both play from the kick-off."""
    use_division("A")
    from sim.world import World

    w = World(seed=4, half_s=60.0)
    assert w.n == 11
    sides = {"blue": side("reference", "blue", 1), "yellow": side("L3", "yellow", 2)}
    sent = []
    blue = sides["blue"]
    orig = blue.sent

    def spy(w_, cmds):
        sent.append(list(cmds))
        orig(w_, cmds)

    blue.sent = spy
    ys = set()
    yact = sides["yellow"].t.act

    def yspy(truth):
        out = yact(truth)
        ys.update(int(c["entity"]) for c in out)
        return out

    sides["yellow"].t.act = yspy
    _drive(w, sides, 15.0)
    acts = [c for c in sent if c]
    assert acts and max(len(c) for c in acts) <= 11
    for c in acts:
        keys = [(n, sk) for n, sk, _ in c]
        assert len(keys) == len(set(keys))
    robots = {n for c in acts for n, _, _ in c}
    assert len(robots) >= 9, robots
    assert ys == set(range(11)), ys
    assert w.referee.state in ("RUNNING", "STOP", "BALL_PLACEMENT", "FREE_KICK", "KICKOFF", "PREPARE_KICKOFF")


def _placement_case(placer, other, ball, target, own_fk, seed=7):
    use_division("A")
    from sim.world import World

    w = World(seed=seed, half_s=1e6)
    sides = {"blue": side(placer, "blue", 1), "yellow": side(other, "yellow", 2)}
    _drive(w, sides, 0.5)
    w.ball.place(*ball)
    mujoco.mj_forward(w.model, w.data)
    R = w.referee
    R.stop(("FREE_KICK", "blue") if own_fk else ("FORCE_START", None), target)
    R.random_placing_team = "blue"
    R.ball_left = True
    e0 = len(R.events)
    for _ in range(40):
        _drive(w, sides, 1.0)
        ev = [e["type"] for e in R.events[e0:]]
        if "PLACEMENT_SUCCEEDED" in ev or "PLACEMENT_FAILED" in ev:
            break
    ev = R.events[e0:]
    starts = [e for e in ev if e["type"] == "BALL_PLACEMENT"]
    ok = [e for e in ev if e["type"] == "PLACEMENT_SUCCEEDED"]
    assert starts and starts[0]["team"] == "blue", [e["type"] for e in ev]
    assert ok and ok[0]["team"] == "blue", [(e["type"], e.get("team")) for e in ev]
    assert ok[0]["time_s"] < 20.0 and ok[0]["remaining"] <= 0.15
    assert not [e for e in ev if e["type"] == "BOT_INTERFERED_PLACEMENT"]
    return ok[0]


def test_reference_places_ball_from_margin():
    """the reference fetches a ball resting against the touch-line wall and puts it on the throw-in position (own
    free kick: robots then keep 0.05 m), the scripted L2 keeps out of the way."""
    from sim import field as F

    use_division("A")
    tgt = F.throw_in_pos(2.0, F.HALF_W + 0.1)
    _placement_case("reference", "L2", (2.0, F.WALL_Y - 0.04), tgt, own_fk=True)


def test_scripted_places_ball_after_foul():
    """a scripted level (L3) places for a force start (robots then keep 0.5 m): the ball 2.5 m from the position."""
    from sim import field as F

    use_division("A")
    _placement_case("L3", "reference", (-1.0, 1.0), F.valid_free_kick_pos(-3.0, 2.5), own_fk=False)


def test_decision_cost_eleven_robots():
    """a scripted level's decision at 11 v 11 stays cheap (the plugin runs it inside the world thread): mean well
    under 3 ms per decision (generous for a loaded host)."""
    use_division("A")
    from sim.world import World

    w = World(seed=9, half_s=60.0)
    sides = {"blue": side("reference", "blue", 1), "yellow": side("L3", "yellow", 2)}
    cost = []
    t_end = 12.0
    while w.data.time < t_end:
        sides["blue"].tick(w)
        c0 = time.perf_counter()
        sides["yellow"].tick(w)
        cost.append(time.perf_counter() - c0)
        w.step()
    mean = 1e3 * sum(cost) / len(cost)
    assert mean < 3.0, mean


def test_division_b_unchanged_shape():
    """Division B still plays 5 v 5 with the B field: the scripted levels and the reference run from the kick-off."""
    use_division("B")
    from sim.world import World

    w = World(seed=2, half_s=60.0)
    assert w.n == 5 and BP.HALF_L == 4.5
    sides = {"blue": side("reference", "blue", 1), "yellow": side("L2", "yellow", 2)}
    _drive(w, sides, 8.0)
    assert w.referee.state != "BALL_PLACEMENT"
    use_division("A")


if __name__ == "__main__":
    sys.exit(1 if run_all(globals()) else 0)
