"""beachvolleyball's own tests: one per [[exploits]] entry of sport.toml and the B9 feasibility test (tools/check runs
them through core/testkit.py, after the generic suite). Run alone: python3 -m core.testkit tests
sports/beachvolleyball/plugin.py."""
import inspect
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

from core.episode import load_plugin
from core.sport import UNIT_OVER, MatchConfig, Refused

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
STALL = type(SPORT).spec.__globals__["STALL_STEPS"]   # the plugin's: a frozen world's steps before it fails
S = type(SPORT).spec.__globals__["S"]                   # the plugin's: sport.toml [spec] and the walker's walking
PIN = type(SPORT).spec.__globals__["PIN"]               # the plugin's: params keeping the seat first to serve
DUEL = MatchConfig(sport="beachvolleyball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
DUEL_HIGH = MatchConfig(sport="beachvolleyball", format="duel", seats=("A", "B"), seed=1, first="A",
                        action_level="high")
sys.path.insert(0, str(Path(PLUGIN).parent))
import aero  # noqa: E402
import navigate  # noqa: E402
import b9  # noqa: E402
import builtin_players as bp  # noqa: E402
import court  # noqa: E402
import impact  # noqa: E402
import plan as P  # noqa: E402
import referee as R  # noqa: E402
import scripted  # noqa: E402
import robot as RB  # noqa: E402
import tactics  # noqa: E402
import wind  # noqa: E402
import world  # noqa: E402


def refused(layer, m, seat, body):
    try:
        layer.parse(seat, body, m, {})
    except Refused as e:
        return e.code == 400
    return False


def act(m, seat, body):
    """Parse and apply a command of the match's level; the reply."""
    return m.apply(seat, SPORT.action_layer(m.cfg.action_level).parse(seat, body, m, {}))


def toss(m, seat="A", height=0.5):
    """The high level's toss of the seat's server, lowered by the platform (plan.toss) and applied; the reply."""
    cmd = {"type": "toss", "entity": str(m.robots_of(seat).index(m.server) + 1), "height": height}
    return m.apply(seat, SPORT.action_layer("high").lower(seat, cmd, None, m)[0])


def stand(m, seat="A"):
    """No walking policy ([seat.low] policies = []): the seat's robots held where they stand, 29 targets with the legs
    at 8x the platform's kp and 3x its kd (on the platform's gains alone a robot falls within about 1.3 s)."""
    for e in ("1", "2"):
        i = m.robot(seat, e)
        arb = m.W.arbs[i]
        kp, kd = np.array(arb.open_kp, float), np.array(arb.open_kd, float)
        kp[:12] *= 8.0
        kd[:12] *= 3.0
        act(m, seat, {"type": "joints", "entity": e, "q": m.W.robot_state(i)["targets"], "kp": kp.tolist(),
                      "kd": kd.tolist()})


def arms_held(m, seat="A", n=10):
    """A low-level plan: robot 1's arms held where they are sent now."""
    st = m.W.robot_state(m.robot(seat, "1"))
    return {"type": "plan", "entity": "1", "groups": ["arms"], "q": [st["arm_targets"]] * n}


def test_physics_step_declared():
    """The robots step at sport.toml [timing] physics_dt_s (revision 22: 2 ms, elliptic cones), the seat's robot.py
    (shipped without sport.toml) at the same step, the ball at its own 1 ms."""
    import tomllib
    dt = tomllib.loads((Path(PLUGIN).parent / "sport.toml").read_text())["timing"]["physics_dt_s"]
    assert RB.PHYSICS_DT == RB.SEAT_PHYSICS_DT == dt and RB.B.substeps * dt == world.DT
    assert world.H == dt and world.BALL_DT * world.BALL_SUB == dt
    m = SPORT.build(DUEL)
    assert m.W.model.opt.timestep == dt and m.W.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC


def test_exploit_bad_actions_are_refused():
    m = SPORT.build(DUEL)
    low, high = SPORT.action_layer("low"), SPORT.action_layer("high")
    d0 = m.state_digest()
    ok = arms_held(m)
    assert low.parse("A", ok, m, {})["groups"] == ["arms"]
    for body in ({**ok, "groups": ["hands"]}, {**ok, "groups": "arms"}, {**ok, "q": []}, {**ok, "q": [[math.nan] * 14]},
                 {**ok, "kp": "stiff"}, {**ok, "entity": "3"}, {**ok, "extra": 1},
                 {"type": "walk", "entity": "1", "v": [0.5, 0.0]}, {"type": "walk", "entity": "1", "v": "fast"},
                 {"type": "release", "entity": "1", "group": "hands"}, {"type": "toss", "entity": "1", "height": 0.5},
                 {"type": "move", "entity": "1", "x": 0, "y": 0, "yaw": 0},
                 {"type": "walk_plan", "entity": "1", "goal": [-2.0, 0.0, 0.5]},       # no navigation at the low level
                 {"type": "walk_plan", "entity": "1", "v": [0.3, 0.0, 0.0], "face": 0.5},
                 # no walking policy is given ([seat.low] policies = [], v0.1 1.6): every walking command is refused
                 {"type": "walk", "entity": "1", "v": [0.3, 0.0, 0.0]},
                 {"type": "walk_plan", "entity": "1", "v": [0.3, 0.0, 0.0]},
                 {"type": "joints", "entity": "1", "walk": [0.3, 0.0, 0.0]},
                 {"type": "release", "entity": "1", "group": "legs"}):
        assert refused(low, m, "A", body), str(body)[:90]
    assert not type(SPORT).spec.__globals__["PLAYER_WALKER"] and m.W.arbs[0].owner["legs"] == "plan"   # the legs: the player's
    assert "walker" not in m.W.open_state(0)
    reach = [list(r) for r in ok["q"]]
    reach[0][1] = 4.0                                                    # an arm target beyond its joint's range
    jump = [list(r) for r in ok["q"]]
    jump[3][3] += 1.0                                                    # a joint faster than its speed limit
    for body in ({**ok, "q": reach}, {**ok, "q": jump}, {**ok, "kp": -1.0}, {**ok, "q": [r[:13] for r in ok["q"]]},
                 {**ok, "groups": ["waist", "arms"]}):                   # (checked by the arbiter: refused, no effect)
        assert act(m, "A", body)["refused"], str(body)[:90]
    assert m.state_digest() == d0 and m.k == 0
    mh = SPORT.build(DUEL_HIGH)
    for body in ({"type": "move", "entity": "1", "x": 30.0, "y": 0.0, "yaw": 0.0},
                 {"type": "jump", "entity": "1", "at_s": 0.5, "height": 0.2}, arms_held(mh),
                 {"type": "hit", "entity": "1", "in_s": 1.0, "arm": "both", "p": [0, 0], "n": [1, 0, 0], "speed": 1}):
        assert refused(high, mh, "A", body), body


def test_exploit_no_ball_in_observation():
    m = SPORT.build(DUEL)
    m.W.toss(m.server, 0.0)                                              # the ball off the server's palm, flying
    m.W.ball.v = np.array([1.1, 0.7, 6.3])
    for _ in range(60):
        m.step()
    text = repr(m.observe("A")) + repr(m.observe("B"))
    for x in (*m.W.ball.p, *m.W.ball.v, *m.W.wind[:2]):           # (a value near 0 would match a robot's own)
        assert abs(x) < 0.05 or f"{x:.3f}" not in text, x
    obs = m.observe("A")
    assert set(obs["robots"]) == {"1", "2"} and all(m.robot("A", e) in (0, 1) for e in obs["robots"])


def test_exploit_moves_only_through_the_arbiter():
    """A robot moves only through the robot library's arbiter: at the high level full walking commands for 3 s move
    it no faster than FALCON walks (a margin for the gait's sway) and it keeps its feet; at the low level a walking
    command is refused (no walking policy is given), and the legs stand only on the player's targets and gains (the
    posture held at the platform's gains without feedback, the robot falls: nothing of the sport holds it up; at 8x
    the legs' kp it stands); a goal (the high level's move) is walked to by the world's navigation."""
    m = SPORT.build(DUEL_HIGH)
    w = S["walking"]
    for e, cmd in (("1", [w["vx_max_m_s"], 0.0, 0.0]), ("2", [0.0, w["vy_max_m_s"], w["wz_max_rad_s"]])):
        i = m.robot("B", e)
        m.W.command(i, {"type": "walk_plan", "v": [cmd] * 300})
    fastest = 0.0
    for _ in range(300):
        m.W.step()
        for e in ("1", "2"):
            st = m.W.robot_state(m.robot("B", e))
            fastest = max(fastest, float(np.hypot(st["vx"], st["vy"])))
            assert not st["fallen"]
    assert fastest < 1.3 * w["vx_max_m_s"], fastest
    m = SPORT.build(DUEL)
    stiff, limp = m.robot("A", "1"), m.robot("A", "2")
    for walk in ({"type": "walk", "entity": "1", "v": [0.5, 0.0, 0.0]}, {"type": "walk_plan", "entity": "1",
                 "v": [[0.5, 0.0, 0.0]]}, {"type": "release", "entity": "1", "group": "legs"}):
        assert refused(SPORT.action_layer("low"), m, "A", walk), walk
    stand(m, "A")
    assert act(m, "A", {"type": "joints", "entity": "2", "q": m.W.robot_state(limp)["joints"]}) == {"effect_step": 0}
    for _ in range(300):
        m.step()
    assert not m.W.robot_state(stiff)["fallen"] and m.W.robot_state(limp)["fallen"]
    m = SPORT.build(DUEL_HIGH)                                           # a walk_plan's goal: the world walks it there
    goals, there = {}, {}
    for e, hold in (("1", True), ("2", False)):
        st = m.W.robot_state(m.robot("A", e))
        goals[e] = (st["x"] + 1.0, st["y"] + 0.6)
        m.W.command(m.robot("A", e), {"type": "walk_plan", "goal": [*goals[e], 0.8], "face": 0.5, "hold_face": hold})
    for _ in range(600):
        m.W.step()
        for e in ("1", "2"):
            if e not in there and m.W.goals[m.robot("A", e)].done:
                there[e] = m.W.robot_state(m.robot("A", e))
    for e in ("1", "2"):                                                 # within 5 cm, facing it, in a few seconds
        st = there[e]
        assert math.hypot(st["x"] - goals[e][0], st["y"] - goals[e][1]) < 0.06 and abs(st["yaw"] - 0.5) < 0.05, st


def test_exploit_fallen_robot_is_stood_up():
    """D11: a robot not standing again within 3 s of its fall is stood up where it lies (its own half, clear of the
    net and the other robots, facing the net); before that it lies."""
    m = SPORT.build(DUEL)
    i = m.robot("A", "1")
    act(m, "A", {"type": "joints", "entity": "1", "q": m.W.robot_state(i)["joints"]})   # held without feedback
    for _ in range(300):
        m.W.step()
    t = float(m.W.data.time)
    m.falls(t)
    where = m.W.ground_xy(i)
    assert m.W.robot_state(i)["fallen"] and m.fall.down[i] is not None
    m.falls(m.fall.down[i] + 2.9)
    assert m.W.robot_state(i)["fallen"]
    m.falls(m.fall.down[i] + 3.0)
    st, h = m.W.robot_state(i), m.side_of_robot(i)
    assert m.fall.down[i] is None and m.W.upright(i) and not st["fallen"] and h * st["x"] >= 0.45
    assert abs(st["yaw"] - (0.0 if h < 0 else math.pi)) < 0.1 and np.linalg.norm(np.array([st["x"], st["y"]]) - where) < 0.8
    assert m.W.arbs[i].owner == {"legs": "plan", "waist": "hold", "arms": "hold"}       # the legs the program's again
    assert all(np.linalg.norm(m.W.ground_xy(i) - m.W.ground_xy(j)) > 0.65 for j in range(4) if j != i)


def test_high_level_arm_plans_reach_the_arbiter():
    """A walk_plan's plan (the high level's arm rows) goes to the arbiter, at most one plan per 20 ms: one sent too
    soon is handed over at the first step the arbiter takes it, from the row of that step; one it refuses (out of
    reach of where the arms are) changes nothing, its walk included."""
    m = SPORT.build(DUEL_HIGH)
    i = m.robot("A", "1")
    W, arb = m.W, m.W.arbs[i]
    a0 = np.array(W.robot_state(i)["arm_targets"])

    def arms(rows):
        return {**world.arm_plan(arb.target()[15:], rows, arb.speed[15:]), "type": "walk_plan"}
    rows = [a0 + np.eye(14)[3] * -0.005 * (j + 1) for j in range(60)]                  # the left elbow
    other = [a0 + np.eye(14)[10] * -0.005 * (j + 1) for j in range(60)]                # the right elbow
    assert W.command(i, arms(rows)) is None and W.pending[i] is None
    assert W.command(i, arms(other)) is None and W.pending[i] is not None              # too soon: pending
    W.step(), W.step()
    assert W.pending[i] is not None                                                       # 20 ms after the first
    W.step()
    assert W.pending[i] is None and np.allclose(arb.plans["arms"]["Q"][0], other[2])
    W.step(), W.step()
    d0 = m.state_digest()
    assert "continuity" in W.command(i, {**arms([a0 + np.eye(14)[0] * 1.0]), "goal": [0.0, 0.0, 0.5]})
    assert m.state_digest() == d0 and W.goals[i] is None                                 # refused: nothing changed


def test_exploit_stalling_loses():
    """A server that never serves loses the point (12.4.4, one service a point: D10); a rally in play too long goes
    against the side holding the ball (D6); a frozen world stepped on without a resume (a diverged replay) fails."""
    m = SPORT.build(DUEL)
    stand(m, "A"), stand(m, "B")                                          # (no walking policy: held standing)
    while not m.waiting:
        m.step()
    assert m.points[-1]["rule"] == "12.4.4" and m.points[-1]["winner"] != m.order[0] and m.points[-1]["service_fault"]
    assert abs(m.k * world.DT - R.SERVE_S) <= 2 * world.DT and m.unit() == 1
    assert m.observe("A")["situation"] == "between_rallies"
    for _ in range(STALL):
        assert m.step() == []
    with pytest_raises(RuntimeError):
        m.step()
    r = R.Rally(0, -1, 0.0)
    assert R.serve_clock(r, R.SERVE_S + 0.01)[1] == "12.4.4"
    m = SPORT.build(DUEL)                                                # a rally in play too long: a point
    m.rally.whistle_t = -S["rally_cap_s"] - 1
    m.rally.served, m.rally.owner = True, -m.half[m.serving]
    m.step()
    assert m.points[-1]["rule"] == "D6"


def touch(robot, side, t, x=-2.0, z=1.2, vx=0.0, part="palm", top=4.5):
    return {"kind": "touch", "robot": robot, "side": side, "t": t, "part": part, "palm_x": x, "palm_z": z,
            "robot_x": x, "robot_y": 0.0, "vx": vx, "top": top}


def served(side=1):
    r = R.Rally(2, side, 0.0)
    R.decide(r, {"kind": "toss", "robot": 2, "t": 0.1})
    assert R.decide(r, dict(touch(2, side, 1.0, x=6.5), part="palm")) is None and r.served   # the service hit
    return r


def test_exploit_faults():
    r = served()                                                         # four hits by side -1
    for k, rob in enumerate((0, 1, 0)):
        assert R.decide(r, touch(rob, -1, 2.0 + k)) is None
    assert R.decide(r, touch(1, -1, 6.0))[1] == "9.3.1"
    r = served()                                                         # the same robot twice in a row
    R.decide(r, touch(0, -1, 2.0))
    assert R.decide(r, touch(0, -1, 2.5))[1] == "9.3.4"
    r = served()
    assert R.decide(r, touch(0, -1, 2.0)) is None and R.decide(r, touch(0, -1, 2.05)) is None   # one action
    assert R.decide(served(), {"kind": "net", "robot": 1, "side": -1, "t": 2.0})[:2] == (1, "11.3.1")
    r = served()
    R.decide(r, touch(0, -1, 2.0, vx=5.0))
    assert R.decide(r, {"kind": "land", "t": 3.0, "point": [6.5, 0.0], "top": 3.0})[:2] == (1, "8.4.1")   # out:
    assert R.decide(served(), {"kind": "land", "t": 3.0, "point": [-4.1, 2.0], "top": 4.5})[:2] == (1, "8.3")  # last
    assert court.in_court([4.2, 2.1]) and not court.in_court([4.21, 0.0]) and not court.in_court([0.0, 2.11])  # in
    for ev in ({"kind": "land", "t": 3.0, "point": [-0.5, 0.0], "top": 2.6},    # the official rule: a short, low
               {"kind": "land", "t": 3.0, "point": [-4.0, 0.0], "top": 3.0}):   # service in the court is in
        assert R.decide(served(), ev)[:2] == (1, "8.3"), ev
    assert R.decide(served(), touch(0, -1, 2.0, top=2.6)) is None               # (and a low one is played)
    r = served()                                                         # a low ball after the receivers' touch: play
    assert R.decide(r, touch(0, -1, 2.0)) is None and R.decide(r, touch(1, -1, 2.5, top=2.0)) is None
    assert R.decide(served(), touch(3, 1, 1.5))[:2] == (-1, "12.7.2")   # the serving team touches its own service
    r = R.Rally(2, 1, 0.0)                                               # the ball over the net before the service
    for ev in ({"kind": "under", "t": 0.5}, {"kind": "cross", "t": 0.5, "point": [0.0, 3.0, 1.0], "inside": False}):
        assert R.decide(r, ev)[0] == -1
    for received in (True, False):                                       # a fault of the serving side scores a
        m = SPORT.build(DUEL)                                            # point at once, a service fault too (D10)
        m.rally.served, m.rally.received = True, received
        m.end_rally(-m.half[m.serving], "8.4.1", "out")
        assert len(m.points) == 1 and m.points[0]["service_fault"] is not received and m.unit() == 1
    store = {}                                                           # a placed robot's intents are dropped
    P.channels(store, m.W, 0)["walk"] = (0, [[1.0, 0.0, 0.0]])
    assert P.channels(store, m.W, 0)
    m.W.place(0, -3.0, 0.0, 0.0)
    assert not P.channels(store, m.W, 0)


def _high(seed=1):
    """A single match at the high level (FALCON stands and walks every robot; the referee, the ball and the net are the
    low level's), the robots settled; the scripted pair plays nothing (no platform commands are installed)."""
    m = SPORT.build(MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=seed, first="A",
                                action_level="high", level=1, params=PIN))
    for _ in range(40):
        m.step()
    return m


def _let_go(m, lift):
    """The server's toss of `lift` m: the world's toss event (told to the referee as the plugin tells it), the ball at
    rest `lift` above where it lay on the palm."""
    W, i = m.W, m.server
    p, n = W.held_pose(i)
    for ev in W.toss(i, round(float(W.data.time), 4)):
        R.decide(m.rally, dict(ev))
    W.ball.p, W.ball.v = p + n * lift, np.zeros(3)
    W.ball.top = W.ball.top_before = float(W.ball.p[2])


def _serve_at(m, p0, v0):
    """A service just hit from p0 at v0 (as b9.py puts one in flight): the referee's rally served by the server."""
    m.W.ball.held, m.W.ball.p, m.W.ball.v = None, np.array(p0, float), np.array(v0, float)
    m.W.ball.top = m.W.ball.top_before = float(p0[2])
    m.rally.tossed = True
    R.start_play(m.rally, {"robot": m.server, "t": float(m.W.data.time), "part": "palm",
                           "side": m.rally.serving_side})


def _point(m, steps):
    """m stepped until a rally ends (at most `steps`): its point, or None."""
    n = len(m.points)
    for _ in range(steps):
        m.step()
        if len(m.points) > n:
            return m.points[-1]
    return None


NEW_RULES = ("9.2.2", "11.2", "11.4.1", "14.5")


def test_exploit_holding_the_ball_is_a_catch():
    """9.2.2 (the ball is hit, not caught or thrown; D3): one robot's contacts closer than ONE_ACTION_S are one hit, but
    a hit whose contacts last more than HOLD_S from its first is a catch, a fault. Before, the window followed the
    last contact without end: a ball left on the server's palm (649 contacts over 1.06 s) or dropped 0.3 m onto a
    still palm (the palm's effective mass about 0.4 kg: the ball almost stops, its rebounds 0.05 s apart) was one
    service hit (task 30, the degenerate plays, 11-01). The longest hit of normal play is well under HOLD_S (0.112 s
    in 320 reference matches); test_scripted_pair_is_a_platform_seat checks a match's services are hits."""
    r = served()
    for k in range(6):                                                   # 0.10 s of contacts 0.02 s apart: one hit
        assert R.decide(r, touch(0, -1, 2.0 + 0.02 * k)) is None
    for k in range(6, 10):                                               # 0.18 s: still one hit
        assert R.decide(r, touch(0, -1, 2.0 + 0.02 * k)) is None
    assert R.decide(r, touch(0, -1, 2.22))[:2] == (1, "9.2.2")           # 0.22 s: held
    for lift in (0.0, 0.3):                                              # the world: the ball left on the palm, or
        m = _high()                                                      # dropped onto it
        t0, srv = float(m.W.data.time), m.half[m.team[m.server]]
        _let_go(m, lift)
        p = _point(m, 100)
        assert p is not None and p["rule"] == "9.2.2" and p["service_fault"], (lift, p)
        assert m.half[p["winner"]] == -srv and p["t"] - t0 <= math.sqrt(2 * lift / 9.81) + R.HOLD_S + 0.05, (lift, p)


def test_exploit_interference_in_the_opponents_court():
    """11.2 (a player may enter the opponent's space, court and free zone without interfering with the opponent's
    play) and 11.4.1 (2025-2028: touching the ball or an opponent in the opponent's space): the net ends 1.25 m beyond
    the sidelines, so a robot can walk round it into the other half (task 30, 11-01: 6 s at FALCON's 0.8 m/s; it then
    pushed a receiver 1.15 m, unjudged). From the whistle, a robot touching an opponent robot in the opponent's space,
    or standing past the net's plane within INTERFERE_M of the ball when an opponent hits it, is at fault; only past
    the plane, away from the ball and touching no one, is no fault; teammates touching is no fault."""
    r = served()                                                         # the referee alone
    near = dict(touch(3, 1, 2.0, x=2.5), near=[0])
    assert R.decide(r, near)[:2] == (1, "11.2")                         # (robot 0 of side -1 hinders side 1's hit)
    bump = {"kind": "bump", "robots": [0, 3], "sides": [-1, 1], "t": 2.0, "point": [2.4, 1.0, 0.9]}
    assert R.decide(served(), bump)[:2] == (1, "11.4.1")                # robot 0 in side 1's half: side -1's fault
    assert R.decide(served(), dict(bump, point=[-2.4, 1.0, 0.9]))[:2] == (-1, "11.4.1")   # robot 3 in -1's half
    assert R.decide(served(), dict(bump, robots=[2, 3], sides=[1, 1])) is None   # teammates
    old = R.SERVE_S
    R.SERVE_S = 1e9                                                      # (the walks below outlast the service clock)
    try:
        for case in ("far", "hinder", "push", "mates"):
            m = _high()
            W, srv = m.W, m.team[m.server]
            h = m.half[srv]                                              # the serving side's half (-h: the receivers')
            mate = next(i for i in range(4) if m.team[i] == srv and i != m.server)
            rx, rx2 = sorted((i for i in range(4) if m.team[i] != srv), key=lambda i: -W.ground_xy(i)[1])
            q = W.ground_xy(rx)                                          # (the receiver on the +y side)
            if case == "mates":                                          # one receiver walks into the other
                W.place(rx2, float(q[0]), float(q[1]) - 0.6, math.pi / 2)
                W.command(rx2, {"type": "walk", "v": [0.6, 0.0, 0.0]})
                touched = False
                for _ in range(300):
                    m.step()
                    o, g = m._owner, W.data.contact.geom[:W.data.ncon]
                    touched |= bool((np.sort(o[g], axis=1) == sorted((rx, rx2))).all(axis=1).any())
                    assert not m.points, m.points
                assert touched
                continue
            off = 1.6 if case == "far" else 0.75                         # past the plane, beside the receiver,
            W.place(mate, float(q[0]), float(q[1]) + off, -math.pi / 2)  # facing it
            for _ in range(30):
                m.step()
            if case == "push":
                W.command(mate, {"type": "walk", "v": [0.6, 0.0, 0.0]})
                p = _point(m, 400)
                assert p is not None and (p["rule"], m.half[p["winner"]]) == ("11.4.1", -h), p
                continue
            b = W.data.xpos[W.pelvis[rx]].copy()                         # a service at the receiver's trunk, from
            _serve_at(m, (b[0] + h * 1.2, b[1], b[2] + 0.8), (-h * 6.0, 0.0, -1.5))   # the net's side
            p = _point(m, 150)
            if case == "far":                                            # 1.6 m off: past the plane is no fault
                assert m.rally.received and (p is None or p["rule"] not in NEW_RULES), p
            else:
                assert p is not None and (p["rule"], m.half[p["winner"]]) == ("11.2", -h), p
    finally:
        R.SERVE_S = old


def _jump(W, i, up, T):
    """Robot i put in the air as at a jump `up` m high whose top comes T s from now (its free joint's height and
    vertical speed)."""
    j = next(j for j in range(W.model.njnt) if W.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
             and W.model.jnt(j).name.startswith(RB.prefix(i)))
    a, v = W.model.jnt_qposadr[j], W.model.jnt_dofadr[j]
    W.data.qpos[a + 2] += up - 0.5 * 9.81 * T * T
    W.data.qvel[v + 2] = 9.81 * T
    mujoco.mj_forward(W.model, W.data)


def test_exploit_blocking_the_service_with_the_body():
    """14.5 (blocking the service is a fault) with 14.1.1 (blocking: reaching higher than the top of the net, any part
    of the body): before, only a palm above the net counted, so a forearm or a wrist above it met the service as a
    receive. A standing G1's palm reaches about 1.37 m, under the 1.56 m net: only a jumping robot (the low level)
    reaches above it; the world test puts a receiver with its arm raised at the top of a jump. Within NEAR_NET of the
    net it is a block of the service (a fault); 1.5 m off the net the same contact is a receive."""
    r = served()                                                         # the referee: the receiving side's elbow
    ev = dict(touch(0, -1, 1.5, x=-0.4, z=1.7), part="body")             # above the net, 0.4 m from it
    assert R.decide(r, ev)[:2] == (1, "14.5")
    assert R.decide(served(), dict(ev, robot_x=-1.5, palm_x=-1.5)) is None       # 1.5 m off: a receive
    assert R.decide(served(), dict(ev, palm_z=1.4)) is None                       # under the net's top: a receive
    up_arm = [-2.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0] + list(RB.ARM_REST[7:])  # the left arm raised (palm about 1.37 m)
    a0 = np.asarray(RB.ARM_REST, float)
    for off in (0.45, 1.5):
        m = _high()
        W, srv = m.W, m.team[m.server]
        h = m.half[srv]
        rx = next(i for i in range(4) if m.team[i] != srv)
        W.place(rx, -h * off, 0.0, math.pi if h < 0 else 0.0)            # facing the net
        rows = [list(a0 + (np.asarray(up_arm) - a0) * min(1.0, (k + 1) / 40)) for k in range(150)]
        assert W.command(rx, {"type": "plan", "groups": ["arms"], "q": rows}) is None
        for _ in range(100):
            m.step()
        g = W.model.geom(f"{RB.prefix(rx)}left_elbow_link_sc0").id
        e = W.data.geom_xpos[g].copy()
        T, up = 0.06 if off < 1.0 else 0.25, 0.5
        _jump(W, rx, up, T)
        e[2] += up                                                       # the elbow at the jump's top
        p0 = e - np.array([-h * 6.0 * T, 0.0, 0.0])                      # the ball 6 m/s level at it, T s off
        p0[2] += 0.5 * 9.81 * T * T
        _serve_at(m, p0, (-h * 6.0, 0.0, 0.0))
        seen = []
        n = len(m.points)
        for _ in range(60):
            seen += [e for e in m.step() if e["kind"] == "touch"]
            if len(m.points) > n:
                break
        assert seen and seen[0]["robot"] == rx and seen[0]["part"] == "body", seen[:1]
        p = m.points[-1] if len(m.points) > n else None
        if off < 1.0:
            assert p is not None and (p["rule"], m.half[p["winner"]]) == ("14.5", h), p
        else:
            assert m.rally.received and (p is None or p["rule"] != "14.5"), p


def test_exploit_spec_matches_the_simulator():
    m = SPORT.build(DUEL)
    b = m.W.ball
    assert (b.r * 2, b.m, b.drag.cd) == (S["ball"]["diameter_m"], S["ball"]["mass_kg"], S["ball"]["cd"])
    assert (b.e_hand, b.e_body, b.e_net) == (S["ball"]["restitution_hand"], S["ball"]["restitution_body"],
                                             S["ball"]["restitution_net"])
    assert (court.NET_TOP, court.HALF_L * 2, court.HALF_W * 2, court.NET_HALF * 2) == (1.56, 8.4, 4.2, 6.7)
    assert court.ANTENNA_TOP == court.NET_TOP + 0.8 and "its top 1.56 m up" in S["net"]
    assert (court.SERVICE_LINE, court.SERVICE_APEX, court.ANTENNA_Y) == (0.0, 0.0, court.HALF_W)   # (official)
    assert R.SERVE_S == 5.0 and S["set_points"] == 15 and S["cap_points"] == 16 and S["switch_every"] == 5
    assert S["air_density_kg_m3"] == aero.RHO
    arb, F = m.W.arbs[0], RB.B.decl["walk"]["falcon"]
    w = S["walking"]                                                     # the walking limits: FALCON's, the G1's
    assert (w["min_speed_m_s"], w["min_turn_rad_s"]) == (F["speed_min_m_s"], F["turn_min_rad_s"])   # joystick range
    assert (w["vx_max_m_s"], w["vy_max_m_s"]) == tuple(arb.cmd_max[:2])
    assert w["wz_max_rad_s"] == min(arb.cmd_max[2], F["command_max"][2])
    spec = SPORT.spec(DUEL, "A", m)["robot"]
    assert [j["name"] for j in spec["joints"]] == arb.JOINTS == RB.JOINTS
    model = m.W.model
    for k, j in enumerate(spec["joints"]):                               # ranges, speed and torque limits: the model's,
        assert np.allclose(model.jnt_range[model.joint(f"r0_{j['name']}").id], j["range"])     # the arbiter's
        assert np.isclose(model.actuator_ctrlrange[arb.aid[k], 1], j["torque_nm"])
        assert np.isclose(arb.speed[k], j["speed_rad_s"])
    assert spec["stand"] == RB.stand(S["walker"]) and len(spec["stand"]) == 29
    g = model.geom("r0_left_palm")
    assert np.allclose(g.size, RB.PALM_HALF) and np.allclose(g.pos, RB.PALM["left"])
    for i in range(4):                                                   # the reference's head camera from /spec and
        m.W.place(i, -3.0 + i, 0.5 * i, 0.3 * i)                        # the robot's state is the simulator's
    for _ in range(80):
        m.W.step()
    cams = m.cameras("A")
    for n, i in enumerate(m.robots_of("A")):
        mine, theirs = bp.head_camera(SPORT.spec(DUEL, "A", m), m.W.robot_state(i)), cams[n]
        assert np.linalg.norm(np.subtract(mine["pos"], theirs["pos"])) < 0.01
        f = lambda c: np.subtract(c["lookat"], c["pos"]) / np.linalg.norm(np.subtract(c["lookat"], c["pos"]))
        assert math.degrees(math.acos(min(1.0, float(f(mine) @ f(theirs))))) < 1.0
        assert mine["fovy_deg"] == theirs["fovy_deg"] == float(model.cam_fovy[model.camera(f"r{i}_head_left").id])
    assert wind.FULL_SPEED == S["windsock_full_speed_m_s"]
    assert (wind.SOCK_LENGTH, wind.STRIPES) == (bp.SOCK_LENGTH, bp.SOCK_STRIPES)
    sock = model.body("sock0").id
    radii = [model.geom_size[g][0] for g in range(model.ngeom) if model.geom_bodyid[g] == sock]
    assert np.allclose(radii, [bp.SOCK_R * (1 - bp.SOCK_TAPER * (i + 0.5) / bp.SOCK_STRIPES) for i in range(5)])
    assert np.allclose(model.opt.gravity, [0, 0, -S["gravity_m_s2"]])
    assert (bp.NET_HALF, bp.HALF_L, bp.HALF_W) == (court.NET_HALF, court.HALF_L, court.HALF_W)
    assert {"kp": bp.OPEN_KP, "kd": bp.OPEN_KD} == world.OPEN_ARM_GAINS   # (the reference's open-control arm gains)
    assert bp.COURT[2] == court.NET_TOP and bp.NET_LOW < court.NET_TOP - court.NET_DEPTH < court.NET_TOP < bp.NET_HIGH


def test_head_camera_is_the_real_g1s():
    """A seat sees only its robots' head cameras: the real G1's D435i (Unitree's URDF place on the trunk, its colour
    camera's 42.5 deg, its 424 x 240 colour mode), tilted 30 deg up (the user's decision of 2026-11-02); a receiver standing 4 m off the
    net, facing it, has the server's contact point (2.5 m up, 0.6 m behind the far end line) in its image."""
    from renderers.base import CameraDef
    m = SPORT.build(DUEL)
    spec = SPORT.spec(DUEL, "A", m)
    hc = spec["head_camera"]
    up = math.radians(30)
    assert math.isclose(RB.HEAD_PITCH, -up)
    assert np.allclose(hc["pos_in_trunk_m"], RB.D435I_POS, atol=1e-4)
    assert np.allclose(hc["forward_in_trunk"], [math.cos(up), 0, math.sin(up)], atol=1e-4), hc["forward_in_trunk"]
    assert (hc["fovy_deg"], hc["width"], hc["height"]) == (RB.D435I_FOVY, 424, 240)
    h, i = m.half["A"], m.robots_of("A")[0]
    m.W.place(i, 4.0 * h, 0.0, math.pi if h > 0 else 0.0)
    for _ in range(80):
        m.W.step()
    cams = m.cameras("A")
    assert [c["name"] for c in cams] == ["head1", "head2"] and [c["name"] for c in spec["cameras"]] == ["head1", "head2"]
    u, v = CameraDef.from_dict(cams[0]).project((-h * (court.HALF_L + 0.6), 0.0, 2.5))
    assert 0 <= u <= 424 and 0 <= v <= 240, (u, v)


def test_exploit_reference_carries_the_planner():
    """The reference player's copies of the planner (plan.py, navigate.py) and the ball geometry (tactics.py) are the
    high level's own: every function, class and constant it shares with them is the same code or value."""
    for mod in (P, tactics, navigate):
        shared = [n for n, v in vars(mod).items() if n in vars(bp) and (
            (inspect.isfunction(v) or inspect.isclass(v)) and v.__module__ == mod.__name__ or n.isupper())]
        assert len(shared) > 5, mod.__name__                           # (not an empty comparison)
        for name in shared:
            mine, theirs = getattr(bp, name), getattr(mod, name)
            if callable(theirs):
                assert inspect.getsource(mine) == inspect.getsource(theirs), (mod.__name__, name)
            else:
                assert repr(mine) == repr(theirs), (mod.__name__, name)
    plug = type(SPORT).spec.__globals__                                 # the server's arms: the planner's IK
    q = P.Body(plug["ROBOT"]).ik(np.zeros(3), np.eye(3), "left", np.array(plug["SERVE_PALM"]),
                                 np.array([0.0, 0.0, 1.0]), np.array(RB.ARM_REST[:7]))
    assert plug["SERVER_ARMS"] == [round(float(x), 4) for x in q] + RB.ARM_REST[7:]


def test_exploit_toolkit_is_the_manifest():
    """The low level's toolkit is what its manifest says (sha256 of every file, the seat ships exactly them; the
    declarations check); its robot model is the sport's own robot (robot.py, no meshes); no task skill (no kick, no
    navigation to a goal, no planner or players' helpers), no walking policy ([seat.low] policies = []), and no match
    world with the ball in the seat (world.py, court.py, impact.py, aero.py: the practice service has it);
    the simulator side's one-robot world of the skill diagnostic (lowlevel/practice_world.py) moves the robot exactly
    as the match does, under open control with no walking policy too: the same commands from the same placement give
    the same state, bit for bit (the venue's looks, left out there, change nothing)."""
    import tomllib
    from skilleval import declare, toolkit
    here = Path(PLUGIN).parent
    image = not (here.parents[1] / "bodies").is_dir()
    if image:                                               # the image: /srv/sport beside /srv/bodies, and the
        import shutil, tempfile                             # manifest's sources are the repo's (../../bodies/...):
        root = Path(tempfile.mkdtemp())                     # a copy laid out as the repo
        (root / "bodies").symlink_to(here.parent / "bodies")
        here = Path(shutil.copytree(here, root / "sports" / "beachvolleyball"))
    probs = toolkit.problems(here / "seat" / "toolkit.toml", "beachvolleyball", "low")
    if image:                                               # the GPU kit's sources ship in the seat's image, not the
        probs = [p for p in probs if not (p.endswith(" missing") and   # simulator's (the CI checks them in the repo)
                                          ("../../bodies/gpu/" in p or "../../tools/images/" in p))]
    assert probs == [], probs
    d = tomllib.loads((here / "sport.toml").read_text())
    rows = declare.check("beachvolleyball", d, here)
    _sl = next((_p for _p in (here.parents[1] / "tools" / "skilleval_release.py",   # the release ships the
                              here / "tests" / "skilleval_release.py") if _p.is_file()), None)   # public
    if _sl is not None:     # cases only: its rows as the release reads them (checkout, or a check's assembled sim)
        import importlib.util as _iu
        _sp = _iu.spec_from_file_location("_eo_skilleval_release", _sl)
        _m = _iu.module_from_spec(_sp)
        _sp.loader.exec_module(_m)
        rows = _m.skilleval_rows(rows, d, here)
    if image:                                               # (the manifest's row: checked above without the GPU kit)
        rows = [r for r in rows if not r[0].startswith("toolkit manifest:")]
    assert all(ok for _, ok, _ in rows), [r for r in rows if not r[1]]
    assert (here / "seat" / "g1_robot_only.xml").read_text() == RB.robot_only_xml(meshes=False)
    shipped = {Path(v).name for v in d["seat"]["low"]["files"].values()}
    assert not shipped & {"kick.py", "world.py", "court.py", "impact.py", "aero.py", "plan.py", "scripted.py",
                          "navigate.py", "tactics.py", "b9.py", "agile.py", "agile_g1_velocity_height.npz", "motion.npz",
                          "g1_deploy_mujoco.yaml", "falcon.py", "falcon_lowerbody.onnx", "runner.py", "runner_g1.npz"}
    assert not d["seat"]["low"]["policies"]
    assert not {"g1_kick", "sim_navigate", "agile_policy", "unitree_policy"} & set(d["modes"]["low"]["tools"])
    sys.path.insert(0, str(here / "lowlevel"))
    from practice_world import PARKED, Practice
    m = SPORT.build(DUEL)
    assert m.W.open == {0, 1, 2, 3}
    m.W.ball.held, m.W.ball.p = None, np.array([0.0, 0.0, -5.0])         # (the ball away: it would push the robot)
    sim = Practice({**S, "open_control": {"pd": {"gains": "fixed"}}}, 3.0, 0.0, math.pi, walkerless=True,
                   sensing_seed=DUEL.seed)
    m.W.place(0, 3.0, 0.0, math.pi)                                    # placed as the practice world places
    for i, (x, y) in zip(range(1, 4), PARKED):                          # them, then a forward pass (as the match's
        m.W.place(i, x, y, 0.0)                                         # rallies start: the solver's warm start)
    mujoco.mj_forward(m.W.model, m.W.data)
    a0 = np.array(m.W.robot_state(0)["arm_targets"])
    swing = [a0 + np.eye(14)[7] * -0.02 * (k + 1) for k in range(40)]          # the right shoulder forward
    q29 = np.array(m.W.robot_state(0)["targets"])
    kp = np.array(m.W.arbs[0].open_kp, float) * np.r_[[8.0] * 12, [1.0] * 17]       # (legs stiff enough to stand)
    assert m.W.command(0, {"type": "walk", "v": [0.4, 0.0, 0.3]}) == sim.act({"type": "walk", "v": [0.4, 0.0, 0.3]})
    assert sim.act({"type": "walk", "v": [0.4, 0.0, 0.3]}) is not None                 # (no walking policy: refused)
    for k in range(200):
        plan = {k: v for k, v in world.arm_plan(a0, swing, [10.0] * 14).items() if k not in ("kp", "kd")}
        cmd = {0: {"type": "joints", "q": list(q29), "kp": kp.tolist()}, 30: plan,
               130: {"type": "joints", "q": list(q29)},
               160: {"type": "joints", "q": list(q29[12:])}}.get(k)
        if cmd:
            assert m.W.command(0, cmd) == sim.act(cmd) is None, k
        m.W.step(), sim.step()
    assert np.array_equal(m.W.data.qpos, sim.w.data.qpos) and np.array_equal(m.W.data.qvel, sim.w.data.qvel)


def test_open_robot_control():
    """Open robot control ([modes.low] official = "open"): every robot of a low-level match on OpenArbiter (option B:
    the agent's gains, any >= 0, clipped at the simulator's stability bound (#417), feed-forward torques; no walking
    policy for the players' robots ([seat.low] policies = []: the rig's Stand stand-in, never driving), the scripted
    pair's its level's walker), the high level unchanged; joints passes the command to the arbiter unchanged (29
    targets take the legs, 17 leave them where they are; walk refused), a negative kp and a kick are refused, a kp
    above the bound taken and clipped (counted: gain_clipping), tau taken; the legs' owners are recorded over the
    whole match (final_fields walker_usage: the walker never)."""
    from bodies.control.arbiter import Arbiter
    from bodies.control.opencontrol import OpenArbiter
    single = MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=1, first="A", action_level="low",
                         level=2, params=PIN)
    m = SPORT.build(single)
    assert [type(a) for a in m.W.arbs] == [OpenArbiter] * 4 and m.W.arbs[0].gains_mode == "capped"
    assert m.W.walkers == [world.STAND] * 2 + [scripted.LEVELS[2]["legs"]] * 2     # (the level's legs)
    assert all(type(a) is Arbiter for a in SPORT.build(DUEL_HIGH).W.arbs)
    layer = SPORT.action_layer("low")
    assert refused(layer, m, "A", {"type": "kick", "entity": "1"})
    assert m.W.arbs[0].kick(m.W.data).startswith("no skills")
    st = m.observe("A")["robots"]["1"]
    assert {"targets", "owners", "saturated"} <= set(st) and "walker" not in st
    cap = m.W.arbs[0].kp_max
    assert "refused" in act(m, "A", {"type": "joints", "entity": "1", "q": st["targets"], "kp": -1.0})
    assert "refused" not in act(m, "A", {"type": "joints", "entity": "1", "q": st["targets"], "kp": 100.0,
                                         "tau": [0.0] * 29})
    assert "refused" not in act(m, "A", {"type": "plan", "entity": "1", "groups": ["arms"], "q": [st["arm_targets"]],
                                     "tau": [[0.0] * 14]})
    assert refused(layer, m, "A", {"type": "joints", "entity": "1"})
    assert act(m, "A", {"type": "joints", "entity": "1", "q": st["targets"]}) == {"effect_step": m.k}
    for _ in range(20):
        m.step()
    assert m.W.arbs[0].owner["legs"] == "plan" and m.observe("A")["robots"]["1"]["owners"]["legs"] == "plan"
    assert refused(layer, m, "A", {"type": "joints", "entity": "1", "q": st["targets"][12:], "walk": [0.2, 0.0, 0.0]})
    assert act(m, "A", {"type": "joints", "entity": "1", "q": st["targets"][12:]}) == {"effect_step": m.k}
    for _ in range(20):
        m.step()
    assert m.W.arbs[0].owner["legs"] == "plan"                          # (17 targets: the legs stay the program's)
    u = m.final_fields()["walker_usage"]["A"]
    assert u["1"]["walker_steps"] == 0 and u["2"]["walker_share"] == 0.0, u
    m.W.place(0, -2.0, 0.0, 0.0)                                       # a placement (a new rally) keeps the record
    m.step()
    assert m.final_fields()["walker_usage"]["A"]["1"]["steps"] == 41
    assert "walker_usage" not in SPORT.build(DUEL_HIGH).final_fields()
    st = m.observe("A")["robots"]["1"]                                 # a kp above the bound: taken, clipped, counted
    assert "refused" not in act(m, "A", {"type": "joints", "entity": "1", "q": st["targets"], "kp": float(cap.max()) + 1})
    m.step()
    assert m.W.arbs[0].gain_clipping()["kp"], m.W.arbs[0].gain_clipping()


def test_practice_world_observes_as_the_match():
    """D1 (core/practice.py hooks): a practice world is the match's world at the task's level with seed 1 000 000 + S,
    never an official level (decided 10-21): opponent none, the match format with the launcher; practice_player, the
    duel's world with the practice partner on the other side (open robot control on both sides, as a low-level duel);
    self (format duel), the duel's world with both sides yours. Its observation has the match's fields and robots'
    fields and its images the match's tiles; /set (the launcher) answers without world quantities."""
    from core import local, spec as spec_mod
    decl = spec_mod.load(PLUGIN)
    cfgs = {}
    for fmt, seat in (("match", "A"), ("duel", "B")):
        seats = ("A",) if fmt == "match" else ("A", "B")
        cfg = cfgs[fmt] = MatchConfig(sport="beachvolleyball", format=fmt, seats=seats, seed=2, first="A",
                                      action_level="low", level=2 if fmt == "match" else None)

        def shape(c, m, s):
            v = local.Views(SPORT, c, m, decl, True, PLUGIN).view(s, {})
            return (sorted(v["state"]), {e: sorted(r) for e, r in v["state"]["robots"].items()},
                    [(t["x"], t["y"], t["width"], t["height"]) for t in v["observation"]["tiles"]])
        want = shape(cfg, SPORT.build(cfg), seat)
        for opp in ("none", "practice_player") + (("self",) if fmt == "duel" else ()):
            pc = SPORT.practice_config(cfg, seat, opp, 5, None)
            assert pc.seed == 1_000_005 and pc.level is None
            pm = SPORT.build(pc)
            mine = SPORT.practice_seats(pc, seat)
            assert mine == {"none": ("A",), "practice_player": (seat,), "self": ("A", "B")}[opp]
            assert shape(pc, pm, mine[0]) == want
            if opp == "practice_player":                     # the partner: the duel's other seat, open too
                other = "B" if seat == "A" else "A"
                assert pm.cfg.first == seat and pm.W.open == frozenset(range(4)), (pm.cfg, pm.W.open)
                assert "joints" in pm.schema(other) and "joints" in pm.schema(seat)
                assert SPORT.build(SPORT.practice_config(cfg, seat, opp, 5, None, first="opponent")).cfg.first == other
    cfg = cfgs["duel"]
    pm = SPORT.build(SPORT.practice_config(cfg, "A", "none", 7, None))
    ball = {"launch": {"p": [1.0, 0.0, 3.2], "v": [-4.0, 0.0, 1.0]}}           # over the net into our half
    assert SPORT.practice_set(pm, "A", ball) == {"ok": True, "launched": 1}
    for _ in range(400):
        pm.step()
    assert pm.points and pm.points[-1]["launched"] and pm.points[-1]["winner"] == "scripted"
    for bad in ({"launch": {"p": [-2.5, 0, 2], "v": [3, 0, 2]}}, {"wind": [1, 0]}, {"serve": {}}):
        with pytest_raises(Refused):
            SPORT.practice_set(pm, "A", bad)
    with pytest_raises(Refused):
        SPORT.practice_set(SPORT.build(SPORT.practice_config(cfg, "A", "practice_player", 1, None)), "A", ball)
    for opp, c in (("L1", cfg), ("L2", cfg), ("self", cfgs["match"])):    # never an official level; self: duel only
        with pytest_raises(Refused):
            SPORT.practice_config(c, "A", opp, 1, None)


def _practice_player_world(opponent, steps, check):
    """A practice world (core/practice.py) against `opponent` (the practice player or a variant, core/practice_player.py
    Local: the calls its container serves) on side B, serving first; check(world, reply) after `steps` x 50 steps."""
    import os
    from core import practice, taskspec
    sys.path.insert(0, str(Path(PLUGIN).parent / "practice_player"))
    os.environ["PRACTICE_PLAYER_LOCAL"] = json.dumps({"practice_player": "strong:Strong", "camera_partner": "partner:Partner"})
    taskspec.reset()
    try:
        cfg = MatchConfig(sport="beachvolleyball", format="duel", seats=("A", "B"), seed=2, first="A", action_level="low")
        w = practice.PracticeWorld(PLUGIN, cfg, "A", opponent, 3, first="opponent")
        assert w.mine == ("A",) and w.pp_seats == ("B",) and w.pp_level == "low"
        for _ in range(steps):
            r = w.step({"acts": [], "n": 50})
        check(w, r)
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_practice_partner_plays_the_practice_world():
    """The camera practice partner (sport.toml [devworld.practice_player.variants.camera_partner], practice_player/
    partner.py) in a practice world (opponent camera_partner): it plays side B as a duel's other seat at the low level
    from its side's observation, every 10 steps; none of its commands is refused and none of its calls fails; serving
    first, its arm tosses the ball off the palm."""
    def check(w, r):                            # (its toss 2.3 s after the whistle: the palm first moves to its start)
        pp = r["practice_player"]
        assert pp["acts"] > 0 and pp["refused"] == 0 and pp["faults"] == 0, pp
        assert w.m.rally.tossed or w.m.points, "the partner did not toss"
    _practice_player_world("camera_partner", 6, check)


def test_practice_player_reads_its_truth_and_serves():
    """The practice player (C3.2, C3.3: practice_player/strong.py, declared truth_state) in a practice world: its side's
    robots carry practice_truth (the ball, the wind), its side draws no images, the practising seat's observation carries
    no truth; it acts every step, none refused or failed; serving first, it serves the ball over the net."""
    def check(w, r):
        pp = r["practice_player"]
        assert pp["acts"] > 100 and pp["refused"] == 0 and pp["faults"] == 0, pp
        b = w.m.observation("B")["robots"]
        assert all(set(x["practice_truth"]) == {"ball", "wind"} for x in b.values())
        assert all("practice_truth" not in x for x in w.m.observation("A")["robots"].values())
        assert w.m.cameras("B") == [] and w.m.cameras("A")
        assert w.m.rally.tossed or w.m.points, "the practice player did not serve"
    _practice_player_world("practice_player", 8, check)


def test_practice_partner_is_a_program_of_its_own():
    """The practice player holds no official file and imports no official module (framework/task/practice.py
    practice_player_problems: the scripted pair, the reference, the platform's planner and stroke library: the release
    check, `python3 -m framework.task.practice check`, outside the sport); its player imports nothing but numpy, Pillow,
    MuJoCo (its own kinematics and self-collision checks on the public robot models, never the world), the standard
    library and its own modules (no repository code: it runs in its own container)."""
    import ast
    allowed = {"__future__", "base64", "importlib", "io", "itertools", "json", "math", "pathlib", "sys", "time", "numpy",
               "PIL", "mujoco", "partner_body", "partner_eyes", "pp_kinematics", "pp_strokes",
               "threading"}   # strong.py's decisions on a thread of their own in a realtime world (its 1x speed-up)
    for f in sorted((Path(PLUGIN).parent / "practice_player").glob("*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) else [])
            assert {n.split(".")[0] for n in names} <= allowed, (f.name, names)


def test_practice_none_takes_the_other_side_off_the_field():
    """10-30 (core/practice.py): opponent "none" builds the world without the other side's robots (not in the model,
    the state, the observation or the players' scene; no standing dummies); the practice player keeps all four; the
    launcher still plays a rally to its point."""
    from core import local, spec as spec_mod
    decl = spec_mod.load(PLUGIN)
    for fmt, seats in (("match", ("A",)), ("duel", ("A", "B"))):
        cfg = MatchConfig(sport="beachvolleyball", format=fmt, seats=seats, seed=2, first="A", action_level="low",
                          level=2 if fmt == "match" else None)
        pc = SPORT.practice_config(cfg, "A", "none", 3, None)
        pm = SPORT.build(pc)
        names = {pm.W.model.body(b).name for b in range(pm.W.model.nbody)}
        assert pm.W.n == 2 and pm.robots_of("A") == [0, 1] and pm.scripted is None
        assert f"{RB.prefix(0)}pelvis" in names and f"{RB.prefix(1)}pelvis" in names
        assert not [n for n in names if n.startswith((RB.prefix(2), RB.prefix(3)))]
        sc = SPORT.scene(pc)
        scene = sc.xml
        assert RB.prefix(1) + "pelvis" in scene and RB.prefix(2) not in scene and RB.prefix(3) not in scene
        assert len(pm.render_state()["qpos"]) == mujoco.MjModel.from_xml_string(scene, sc.assets).nq == pm.W.model.nq
        v = local.Views(SPORT, pc, pm, decl, True, PLUGIN).view("A", {})
        assert sorted(v["state"]["robots"]) == ["1", "2"]
        ball = {"launch": {"p": [1.0, 0.0, 3.2], "v": [-4.0, 0.0, 1.0]}}       # over the net into our half
        assert SPORT.practice_set(pm, "A", ball) == {"ok": True, "launched": 1}
        for _ in range(400):
            pm.step()
        assert pm.points and pm.points[-1]["launched"]
        assert set(pm.final_fields()["self_collision"]) == {"r0", "r1"}
        fc = SPORT.practice_config(cfg, "A", "practice_player", 3, None)
        assert SPORT.build(fc).W.n == 4 and RB.prefix(3) + "pelvis" in SPORT.scene(fc).xml


class pytest_raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        assert kind is not None and issubclass(kind, self.exc), f"{self.exc.__name__} not raised"
        return True


def test_exploit_hidden_cases_stay_in_the_simulator():
    import tomllib
    from skilleval import cases as C
    here = Path(PLUGIN).parent
    d = tomllib.loads((here / "sport.toml").read_text())
    cs = d["modes"]["low"]["cases"]
    hp = here / cs["hidden"]             # (the hidden requests of the optional skill diagnostic are not distributed with this release: when absent, the public set alone)
    hidden, public = (C.load(hp) if hp.is_file() else []), C.load(here / cs["public"])
    assert [p for p in C.problems(hidden, public) if hidden or p != "no hidden case"] == []
    seat = d["seat"]["low"]["files"]
    assert seat[cs["practice_path"]] == cs["public"]
    assert all(not cs["hidden"].startswith(v.rstrip("/")) for v in seat.values())
    assert all(set(c) <= set(C.PRACTICE_KEYS) for c in public)


def test_robots_touch_each_other_their_bodies_and_the_ball():
    """Physical consistency: two robots' arms meet (MuJoCo's contacts between robots: robot.body_bits, else the
    compiled per-body bits skip them), a palm pressed into its own trunk meets it (the self-collision pairs) and a
    ball coming at a palm is played by it (the impulse law)."""
    m = SPORT.build(DUEL_HIGH)
    W = m.W
    M, D = W.model, W.data
    W.place(0, -1.0, 0.0, 0.0)
    W.place(1, -1.0, 0.45, 0.0)                          # side by side: the arms overlap
    mujoco.mj_forward(M, D)
    owners = [(W.owner.get(c.geom1), W.owner.get(c.geom2)) for c in D.contact[:D.ncon]]
    assert (0, 1) in owners or (1, 0) in owners
    arm = [f"r0_left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll",
                                         "wrist_pitch", "wrist_yaw")]
    D.qpos[[M.jnt_qposadr[M.joint(j).id] for j in arm]] = [0.579, -0.552, -2.403, -0.995, 1.236, 1.333, 0.344]
    mujoco.mj_forward(M, D)                              # the left palm folded into the trunk
    palm = W.palms[0][0]
    assert any(palm in (c.geom1, c.geom2) and "torso" in M.geom(c.geom1 + c.geom2 - palm).name
               for c in D.contact[:D.ncon])
    W.place(0, -1.0, 0.0, 0.0)
    mujoco.mj_forward(M, D)
    g = W.palms[0][1]
    n = D.geom_xmat[g].reshape(3, 3)[:, 1]
    n = n if n @ (D.geom_xpos[g] - D.xpos[W.pelvis[0]]) > 0 else -n      # the palm's face away from the body
    W.ball.held, W.ball.p, W.ball.v = None, D.geom_xpos[g] + n * (W.ball.r + 0.03), -3.0 * n
    seen, contact = [], W.contact

    def spy(g, hit, e):                                  # the law: the ball's normal speed and the palm's
        m_eff, per = impact.effective_mass(M, D, M.geom_bodyid[g], hit[2], hit[1], W.dofs[0], W.stops[0])
        v0, q0 = W.ball.v.copy(), D.qvel.copy()
        vs = impact.point_velocity(M, D, g, hit[2])
        jac = np.zeros((3, M.nv))
        mujoco.mj_jac(M, D, jac, None, hit[2], M.geom_bodyid[g])
        out = contact(g, hit, e)
        P = W.ball.m * float((W.ball.v - v0) @ hit[1])
        seen.append((m_eff, P, (1 + e) * W.ball.m * m_eff / (m_eff + W.ball.m) * float((vs - v0) @ hit[1]),
                     float(hit[1] @ jac @ (D.qvel - q0)), -P / m_eff))
        return out
    W.contact = spy
    assert any(e["kind"] == "touch" and e["part"] == "palm" and e["robot"] == 0
               for _ in range(5) for e in W.ball_step())
    m_eff, P, want, dv, want_dv = seen[0]                # the robot's point gets the opposite impulse: -P / m_eff
    assert 0.1 < m_eff < 20.0 and abs(P - want) < 1e-9 and abs(dv - want_dv) < 1e-9, seen[0]



def test_palms_touch_the_sand_the_net_and_other_robots():
    """Physical consistency: a palm moved 5 mm at a time into the sand, the net or another robot's trunk meets it (a
    contact in the constraint set) before its centre is through. MuJoCo leaves a geom whose contact bits are both 0 when
    it compiles out of its body's collision tree, so bits set only after compiling never touched anything but the
    self-collision pairs (robot.add_palms writes them into the XML)."""
    m = SPORT.build(DUEL_HIGH)
    W = m.W
    M, D = W.model, W.data
    adr = M.jnt_qposadr[M.body_jntadr[W.pelvis[0]]]            # robot 0's free joint

    def touches(palm, start, step, hit, n=60):
        """Robot 0 moved so the palm's centre is at start, then by step each time: the first step (0..n-1) at which the
        palm and a geom hit(geom) overlap in a contact of the constraint set; None if the palm never meets one."""
        W.place(0, -1.0, 0.0, 0.0)
        W.place(1, -1.0, 1.2, 0.0)
        mujoco.mj_forward(M, D)
        D.qpos[adr:adr + 3] += np.asarray(start) - D.geom_xpos[palm]
        for k in range(n):
            mujoco.mj_forward(M, D)
            if any(palm in (c.geom1, c.geom2) and hit(c.geom1 + c.geom2 - palm) and c.dist < 0 and c.efc_address >= 0
                   for c in D.contact[:D.ncon]):
                return k
            D.qpos[adr:adr + 3] += step
        return None

    floor, half = M.geom("floor").id, float(max(RB.PALM_HALF))
    for palm in W.palms[0]:
        k = touches(palm, (-1.0, -0.3, half + 0.02), (0, 0, -0.005), lambda g: g == floor)
        assert k is not None and k * 0.005 < half + 0.02, ("sand", k)
        k = touches(palm, (-half - 0.03, -0.3, court.NET_TOP - 0.3), (0.005, 0, 0), lambda g: g == W.netg)
        assert k is not None and k * 0.005 < half + 0.03, ("net", k)
        mujoco.mj_forward(M, D)
        trunk = D.xpos[M.body("r1_torso_link").id].copy()
        k = touches(palm, trunk - (0, 0.3, 0), (0, 0.005, 0), lambda g: W.owner.get(g) == 1)
        assert k is not None and k * 0.005 < 0.3, ("robot 1", k)

def test_ball_rests_on_the_palm_until_it_leaves():
    """Before the service the ball rests on the server's left palm: it stays there while the robot stands (the
    robots settling at their placement only make it hop), it rolls off a palm turned over, and the high level's toss
    (the platform's arm plan, previewed and corrected) lifts it off physically as high as asked: the toss event,
    observation tossed_s."""
    m = SPORT.build(DUEL)
    stand(m, "A"), stand(m, "B")                                          # (no walking policy: held standing)
    for _ in range(200):
        assert not any(e["kind"] == "toss" for e in m.W.step())
    e = str(m.robots_of("A").index(m.server) + 1)
    assert m.observe("A")["robots"][e]["holding_ball"] and m.W.ball.held == m.server
    st = m.W.robot_state(m.server)
    q = np.array(st["arm_targets"])
    rows = [q - (k + 1) / 50 * 2.0 * np.eye(14)[4] for k in range(50)]           # the left wrist rolled over
    assert act(m, "A", {"type": "plan", "entity": e, "groups": ["arms"], "q": [list(r) for r in rows]}) == {
        "effect_step": m.k}
    events = [ev for _ in range(100) for ev in m.step()]
    assert any(ev["kind"] == "toss" for ev in events) and m.W.ball.held is None and m.rally.tossed
    m = SPORT.build(DUEL_HIGH)
    for _ in range(50):
        m.step()
    rest = float(m.W.ball.p[2])
    assert "not_done" not in toss(m, height=0.5)
    top = 0.0
    for _ in range(60):
        m.step()
        top = max(top, float(m.W.ball.p[2]) - rest)
    srv = m.observe("A")["robots"][str(m.robots_of("A").index(m.server) + 1)]
    assert m.rally.tossed and srv["tossed_s"] is not None and not srv["holding_ball"]
    rise = P.toss_release(0.5)[0]
    assert 0.95 * (0.5 + rise) < top < 1.02 * (0.5 + rise), top


def test_walk_goes_around_other_robots():
    """A move's walk passes a robot standing in its way (navigate.detour) instead of walking into it."""
    p, goal = np.array([0.0, 0.0]), np.array([2.0, 0.0])
    assert abs(navigate.detour(p, goal, [(1.0, 0.1)])[1] - 0.1) >= navigate.PASS_SIDE - 1e-9
    assert navigate.detour(p, goal, [(1.0, 1.5)]) is None and navigate.detour(p, goal, [(2.0, 0.1)]) is None
    m = SPORT.build(DUEL_HIGH)
    W = m.W
    W.place(0, -2.6, 0.0, 0.0)
    W.place(1, -1.6, 0.05, 0.0)                          # standing in the way
    W.command(0, {"type": "walk_plan", "goal": [-0.6, 0.0, 0.8], "face": 0.0, "hold_face": True})
    touched = 0
    for _ in range(500):
        W.step()
        touched += any({W.owner.get(c.geom1), W.owner.get(c.geom2)} == {0, 1} for c in W.data.contact[:W.data.ncon])
    st = W.robot_state(0)
    assert touched == 0 and math.hypot(st["x"] + 0.6, st["y"]) < 0.3, (touched, st["x"], st["y"])



def test_fall_rule():
    """D11, the G1 fall rule: fallen when the pelvis is below 0.45 m, the trunk tilts more than 60 deg, or the parts
    other than the feet carry more than 82 N on average over 0.1 s (50 physics steps of 2 ms); the feet's load never
    counts; a robot held without feedback falls, lies on non-foot parts (load over 82 N), and every fall is one of the
    three."""
    w = world.World(S, [0.0, 0.0, 0.0], [], looks=False, n=1, open_robots=(0,))
    w.place(0, -3.0, 0.0, 0.0)
    d, fq = w.data, w.rigs[0].fqadr

    def pose(z, tilt_deg):
        a = math.radians(tilt_deg) / 2
        d.qpos[fq:fq + 7] = [-3.0, 0.0, z, math.cos(a), math.sin(a), 0.0, 0.0]
        mujoco.mj_kinematics(w.model, d)
        return w.fallen(0)
    assert not pose(1.0, 55.0) and pose(1.0, 65.0)                     # the trunk's tilt (pelvis high)
    assert not pose(0.47, 0.0) and pose(0.44, 0.0)                     # the pelvis's height (upright)
    w.place(0, -3.0, 0.0, 0.0)
    for _ in range(20):                                                 # standing on its feet: no load counted
        w.step()
        assert w.load_peak[0] == 0.0 and not w.fallen(0)
    k = w.load.shape[1]                                                 # the 0.1 s window's physics steps
    assert k == round(0.1 / world.H)
    n0 = int(82.0 * k / 1000.0)                                         # (2 ms: 4 or 5 steps of 1000 N)
    for n, want in ((n0, False), (n0 + 1, True)):
        w.load[0], w.load_k, w.load_peak[0] = 0.0, k - 1, 0.0               # (this step's slot: the last)
        w.load[0, :n] = 1000.0
        w.ground_load()                                                 # (this physics step: the feet only, 0 N)
        assert w.fallen(0) == want and abs(w.load_peak[0] - 1000.0 * n / k) < 1e-9
    w.place(0, -3.0, 0.0, 0.0)
    w.command(0, {"type": "joints", "q": w.robot_state(0)["joints"]})   # held without feedback: it falls
    peak = 0.0
    for _ in range(300):
        w.step()
        z, cos_t = float(d.xpos[w.pelvis[0]][2]), float(d.xmat[w.torso[0]][8])
        assert w.fallen(0) == (z < 0.45 or cos_t < 0.5 or w.load_peak[0] > 82.0)
        peak = max(peak, float(w.load_peak[0]))
    assert w.fallen(0) and peak > 82.0, peak


def test_runner_walks_only_the_platforms_robots():
    """The running policy (runner/, private) is a walker the world gives only to the platform's own robots (never a
    player's under open control); the navigator walks a robot given it 2 m in 2 s (FALCON: about 3.8 s)."""
    m = SPORT.build(DUEL)
    with pytest_raises(ValueError):
        m.W.give(0, world.RUNNER)
    w = world.World(S, [0.0, 0.0, 0.0], [], looks=False, n=1)
    w.give(0, world.RUNNER)
    w.place(0, -4.0, 0.0, 0.0)                                          # (on one half: the net, 0.56-1.56 m up,
    w.command(0, {"type": "walk_plan", "goal": [-2.0, 0.0, None], "face": 0.0, "hold_face": True})   # stops a body)
    for _ in range(200):
        w.step()
    assert not w.fallen(0) and np.linalg.norm(w.ground_xy(0) - [-2.0, 0.0]) < 0.2 and w.walkers[0] == "runner"


def test_scene_variants_play_the_same_and_both_render():
    """The scene variants (sport.toml [scene] variant: the arena, the default, and the outdoor beach) are looks only:
    a match plays bit for bit the same in both, and both render."""
    import scenery
    from renderers import load
    from renderers.base import CameraDef
    cam = CameraDef("broadcast", pos=(0.0, -8.5, 4.2), lookat=(0.0, 0.4, 1.1), fovy_deg=46, width=160, height=90)
    import os
    digests, old = {}, os.environ.get("RO_SCENE_VARIANT")
    try:
        for v in scenery.VARIANTS:
            os.environ["RO_SCENE_VARIANT"] = v
            m = SPORT.build(DUEL_HIGH)
            toss(m)
            for _ in range(150):
                m.step()
            digests[v] = m.state_digest()
            img = load("mujoco")(SPORT.scene(DUEL_HIGH)).render(m.render_state(), [cam])[0]
            assert img.shape == (90, 160, 3) and img.std() > 5, v
    finally:
        os.environ.pop("RO_SCENE_VARIANT", None) if old is None else os.environ.__setitem__("RO_SCENE_VARIANT", old)
    assert len(set(digests.values())) == 1, digests

def test_digest_same_for_numpy_and_json_commands():
    """A command's values as numpy scalars (a player in this process) or as JSON (over the service, or a replay) leave
    the same state digest (waiting.py's memory; found by the stress test)."""
    def digest(cmd):
        m = SPORT.build(DUEL)
        m.apply("A", cmd)
        m.step()
        return m.state_digest()
    walk = {"type": "walk_plan", "entity": "1", "v": [0.3, -0.1, 0.2], "k0": 500}
    mixed = dict(walk, type=np.str_("walk_plan"), v=[np.float64(x) for x in walk["v"]])
    assert digest(mixed) == digest(walk)


def test_scripted_pair_plans_off_the_world_thread():
    """Core 0.4.1 (Match.platform_commands): the scripted pair sends nothing from inside Match.step; a play that plans
    (here its service) is made in its own thread from a snapshot and takes effect `lead` steps later as a command row
    (Volley.apply("scripted", row)); without a wall clock the match is a function of its inputs: two runs give one
    digest, and so do their rows applied to a fresh match that never plans (the replay)."""
    cfg = MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=3, first="A", action_level="low",
                      level=3, params=PIN)

    def run(rows=None):
        m, log, inside, sent = SPORT.build(cfg), [], [False], []
        m.serving, m.server = "scripted", 2                          # (the pair serves first)
        m.setup()
        command = m.W.command
        m.W.command = lambda i, c: (sent.append(i) if inside[0] else None, command(i, c))[1]
        while m.k < 500:
            if m.phase().state == UNIT_OVER:
                m.resume()
            for side, row in (m.platform_commands(m.k) if rows is None else rows.get(m.k, [])):
                log.append((m.k, side, row))
                assert "rejected" not in m.apply(side, row)
            inside[0] = True
            m.step()
            inside[0] = False
        assert not sent                                              # (nothing sent from inside the world's step)
        return m, log
    m, log = run()
    jobs = [(k, r) for k, _, r in log if r.get("job")]
    assert jobs and any(c[1]["type"] == "walk_plan" and "q" in c[1] for _, r in jobs for c in r["cmds"])   # its service
    assert m.scripted.timing["jobs"] == len(jobs) and not m.scripted.timing["late"]
    rows: dict = {}
    for k, side, r in log:
        rows.setdefault(k, []).append((side, json.loads(json.dumps(r))))
    assert run()[0].state_digest() == m.state_digest() == run(rows)[0].state_digest()


def test_b9_receives_legal_services():
    """Robot and mode rule 2 (B9), recorded: the upper-bound receivers (b9.py: the scripted pair at its best, the true
    state) on the real robots receive some of 100 legal services (any depth, side, arc and wind). The 90 % of the rule
    is not asserted: the court the user chose (0.7 x, D7; the user's decision of 10-23: the official rules even where
    the robots stay below 90 %) gives 56 / 100 on task 27's bench (the back half 82 %, the front half 23 %); the
    release card reports the rate. All 100 take over an hour: run this test in the sport's image (python3 -m
    skilleval.runtest /srv/sport/plugin.py test_b9_receives_legal_services; [modes] b9_test: tools/check stage 6 runs
    it only for a legacy skill task); the CI skips it (tools/ci/runner/sport_tests.sh SKIP) and runs
    test_b9_first_services_received."""
    rate = b9.run(100)
    print(f"B9 upper-bound receive rate {rate:.2f} of 100 legal services")
    assert rate > 0, rate


def test_b9_first_services_received():
    """The CI's share of test_b9_receives_legal_services (its 100 services take over an hour, past the CI's 1200 s a
    file): the first 6 of the same seeded 100, a fixed rule (about 4 min); some are received."""
    rate = b9.run(100, only=set(range(6)))
    print(f"B9 upper-bound receives {round(rate * 100)} of the first 6 legal services")
    assert rate > 0, rate


def test_stroke_library_rows_and_blocks():
    """The planner's stroke library (strokes.py): every stroke's rows from the arms at rest stay within the joints'
    ranges and speed limits (the arbiter takes them) and its contacts are fast; the low level's oracle carries the same
    code and the open control's contacts; a block's posture (plan.block_arm) holds the forearm and the palm's normal
    along n with the wrist's yaw on its stop."""
    import filecmp
    import strokes as S_
    lib, body, sport = P.library(), P.Body(RB.spec(S["walking"], S["walker"])), Path(PLUGIN).parent
    assert filecmp.cmp(sport / "strokes.py", sport / "lowlevel" / "reference" / "strokes.py", shallow=False)
    own = S_.Library(sport / "lowlevel" / "reference" / "strokes.npz")
    assert np.array_equal(own.table("open", "right"), lib.table("open", "right"))
    rest = np.array(RB.ARM_REST)
    for v in range(0, len(lib.params), 17):
        for side in ("right", "left"):
            Q, _ = S_.rows(lib.params[v], rest, side, lib.n_windup, lib.n_hold, 0.004, body.vmax)
            assert ((Q >= body.lo - 1e-9) & (Q <= body.hi + 1e-9)).all()
            assert (np.abs(np.diff(np.vstack([rest, Q]), axis=0)) <= body.vmax * 0.01 + 1e-9).all()
    tab = lib.table("arbiter", "right")
    assert (np.einsum("ij,ij->i", tab[:, S_.COLS["vs"]], tab[:, S_.COLS["n"]]) >= 2.0).all()
    n = np.array([0.5, -0.3, 0.8]) / np.linalg.norm([0.5, -0.3, 0.8])
    q = P.block_posture(body, "right", n, rest)
    _, nn, o, _ = body.fk(np.zeros(3), np.eye(3), "right", q)
    assert abs(q[6] - body.lo[13]) < 1e-9 and abs(q[3] - P.ELBOW_STRAIGHT) < 1e-9
    assert (o[4] - o[3]) / np.linalg.norm(o[4] - o[3]) @ n > 0.999 and abs(nn @ n) > 0.999


def test_termination_bounds_follow_the_rules():
    """sport.toml [termination] (the TaskSpec's finite bounds) from the rules: the set ends at the latest at 17:16 (D1:
    the next point at 16-all), a point is one rally (D10: a service fault loses it), a rally ends by its cap from the
    whistle (D6; the 5 s service clock inside it). The declared delays: D = 0, the levels' looks as late as a player's
    frames (the camera latency); a safe action per track."""
    import tomllib
    d = tomllib.loads((Path(PLUGIN).parent / "sport.toml").read_text())
    t, cap = d["termination"], S["rally_cap_s"]
    rallies = 2 * S["cap_points"] + 1
    assert t["max_units"] == rallies == 33 and cap == 15.0
    assert R.SERVE_S < cap < t["max_unit_sim_s"] <= cap + 2 * world.DT + 1e-9
    assert t["max_sim_s"] == round(rallies * t["max_unit_sim_s"], 2)
    assert R.rally_clock(R.Rally(0, -1, 0.0), cap + world.DT, cap) is not None
    m = SPORT.build(DUEL)
    a, b = m.order[:2]
    for score, over in (({a: 15, b: 15}, False), ({a: 16, b: 16}, True)):
        m.over, m.rally.received, m.score = False, True, dict(score)
        m.end_rally(m.half[a], "8.3", "in")
        assert m.over is over and m.score[a] == score[a] + 1
    m.over, m.rally.received, m.score = False, False, {a: 16, b: 15}  # a service fault: a point (16-all), no end
    m.end_rally(-m.half[m.serving], "12.4.4", "late")
    assert not m.over and sorted(m.score.values()) == [16, 16]
    assert "reaction_delay_steps" not in d["timing"] and scripted.LATENCY == d["observation"]["latency_steps"] == 2
    assert (d["timing"]["slowdown"], d["timing"]["ready_timeout_s"]) == (1, 25)
    for track in ("athlete", "engineer"):
        sa = d["safe_action"][track]
        assert sa["on_silence"] == "hold_last" and sa["on_exit"] == "stop" and "15 s" in sa["text"] and "25 s" in sa["text"]


def test_power_audit_recorded():
    """The power audit (world.PowerMeter; final.json power, recorded only): per robot the mean over each control step
    of sum_j max(0, tau_j qd_j) after every physics step (tau the applied torque, after the motors' curves), the mean
    of the last second's control steps, their peaks with the game time, the steps / windows above the limits."""
    m = SPORT.build(DUEL)
    W = m.W
    W.power.limit = np.array([[300.0], [30.0]])                         # low limits: the counts are exercised
    acc, own, sc = np.zeros(4), [], W.self_contacts

    def probe():
        sc()
        for i, a in enumerate(W.arbs):
            acc[i] += sum(max(0.0, float(W.data.actuator_force[a.aid[j]] * W.data.qvel[a.vadr[j]])) for j in range(29))
    W.self_contacts = probe
    for _ in range(130):
        acc[:] = 0.0
        m.step()
        own.append(acc / world.SUB)
    own = np.array(own)
    sus = np.array([own[max(0, k - 99):k + 1].sum(axis=0) / 100 for k in range(len(own))])
    rec = m.final_fields()["power"]
    assert rec["cap_w"] == {"peak": 2700.0, "sustained": 1000.0, "window_s": 1.0}
    for i in range(4):
        r = rec["sides"][m.team[i]][str(i % 2 + 1)]
        assert abs(r["peak_w"] - own[:, i].max()) < 0.06 and abs(r["sustained_w"] - sus[:, i].max()) < 0.06
        assert r["peak_t"] == round((int(np.argmax(own[:, i])) + 1) * world.DT, 2)
        assert r["over_peak"] == int((own[:, i] > 300.0).sum()) and r["over_sustained"] == int((sus[:, i] > 30.0).sum())
    assert len(rec["over"]) == sum(1 for i in range(4) if (own[:, i] > 300).any() or (sus[:, i] > 30).any())
    assert W.solo(0).power is None


def test_solo_carries_the_joint_sensors():
    """World.solo (the previews' world of one robot, cached and reused) starts from the robot's own joint sensors:
    their last reading (what FALCON and the measured state read) and their noise stream, not the ones a previous
    preview left in the cached world (found by the platform seat: half the services' previews started off 0.35-0.79
    rad on the legs)."""
    m = SPORT.build(MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=1, first="A",
                                action_level="low", level=2, params=PIN))
    W = m.W
    for _ in range(15):
        m.step()
    for i in (2, 3):                                     # the scripted pair's robots: FALCON-free runner, sensors on
        s = W.solo(i)
        assert W.arbs[i].sense is not None and s.arbs[0].sense is not W.arbs[i].sense
        for a, b in zip(s.arbs[0].measured(s.data), W.arbs[i].measured(W.data)):
            assert np.array_equal(a, b), i
        for _ in range(5):                               # a preview: the cached world's sensors move on
            s.step()


def test_scripted_pair_is_a_platform_seat():
    """v0.1 1.4 (core 0.5.6, core/platform_seat.py): in a match (MatchConfig.platform_seat, set by the Host for format
    single) the scripted pair plays as a player seat: no pair inside the world; its program (scripted.Seat) plays its
    own copy of the match, fed what the world applied L steps late (platform_observe), and the copy is the world bit
    for bit at every boundary it plays; its commands come back as command rows of side "scripted" (L3's here:
    a service and receives), the program's process is not the world's, and a replay of the rows is the match. Its
    services are normal play for the rules of task 30 (NEW_RULES): no point ends on one of them."""
    import os
    import tempfile
    from core import local
    from core.episode import read_rows, replay
    first_toss = type(SPORT).build.__globals__["first_toss"]
    Volley = type(SPORT).build.__globals__["Volley"]
    cfgs = [MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=s, first="A", action_level="low",
                        level=scripted.TOP) for s in range(1, 30)]
    cfg = next(c for c in cfgs if first_toss(c) == 1)              # (the pair serves first)
    m = SPORT.build(cfg)
    assert m.scripted is not None and m.platform_seats() == []    # (no platform seat set up: the tools' pair)

    class Nop:
        def act(self, view):
            return None

        def review(self, reply):
            return "w", "p"
    world_sha, bad, seen, world = {}, [], [0], []
    step, boundary = Volley.step, scripted.Seat.boundary

    def stepped(self):
        ev = step(self)
        if self.feed is not None:                                    # (the world; its copy's feed is off)
            world_sha[self.k] = self.state_digest()
            world[:] = [self]
        return ev

    def played(self, b):
        if b in world_sha:
            seen[0] += 1
            if self.m.state_digest() != world_sha[b]:
                bad.append(b)
        assert self.m.scripted is None and self.m.platform_seats() == ["scripted"]
        return boundary(self, b)
    Volley.step, scripted.Seat.boundary = stepped, played
    os.environ["RO_PLATFORM_SEAT"] = "inline"
    try:
        inl = local.play(SPORT, cfg, {"A": Nop()}, data=None, render=False, plugin=PLUGIN, max_steps=900)
    finally:
        os.environ.pop("RO_PLATFORM_SEAT")
        Volley.step, scripted.Seat.boundary = step, boundary
    assert seen[0] > 800 and not bad, (seen[0], bad[:5])
    pts = world[0].points
    assert pts and all(p["rule"] not in NEW_RULES for p in pts), pts
    data = Path(tempfile.mkdtemp(prefix="bv-pseat-"))
    r = local.play(SPORT, cfg, {"A": Nop()}, data=data, render=False, plugin=PLUGIN, max_steps=900)
    rep = r["platform_seat"]["scripted"]
    assert rep["mode"] == "process" and rep["replies"] == rep["observations"] > 800 and rep["dropped_replies"] == 0
    assert r["digest"] == inl["digest"]                              # (no wall clock: a function of its inputs)
    rows = read_rows(data / "episode.jsonl")
    plat = [x["cmd"] for x in rows if x["ev"] == "cmd" and x["seat"] == "scripted"]
    assert any(c.get("serve") for c in plat) and sum("job" in c for c in plat) >= 3, plat[:3]
    assert replay(SPORT, rows)["state_sha"] == r["digest"]


def test_coin_toss_decides_the_first_service_in_every_format():
    """FIVB 7.1 (revision 20): the seed's coin toss decides who serves first in the duel and the team as in the single
    format (first_toss); the same seed with the first order swapped swaps who serves first, so over both orders each
    side serves first once, and over seeds the toss goes both ways."""
    first_toss = type(SPORT).build.__globals__["first_toss"]
    team = dict(format="team", seats=("A1", "A2", "B1", "B2"), sides={"A1": "A", "A2": "A", "B1": "B", "B2": "B"})
    tosses = set()
    for kw, seeds in ((dict(format="duel", seats=("A", "B")), range(1, 7)), (team, range(1, 3))):
        for seed in seeds:
            served = {}
            for first in ("A", "B"):
                cfg = MatchConfig(sport="beachvolleyball", seed=seed, first=first, action_level="low", **kw)
                m = SPORT.build(cfg)
                served[first] = m.serving
                assert m.serving == (first if first_toss(cfg) == 0 else {"A": "B", "B": "A"}[first])
                assert m.half[m.serving] == -1 and m.team[0] == m.serving and m.server == 0
                tosses.add(first_toss(cfg))
            assert served["A"] != served["B"], (kw["format"], seed, served)
    assert tosses == {0, 1}


def test_observation_built_once_per_state_in_real_time():
    """Time and latency §4 (soccer_ssl 14e663637): in a real-time world (cfg.slowdown) the observation is built once per
    seat and match state (an observe and the act replies of one step): the same as a fresh build, rebuilt after a
    command or a step; without a clock (the tools, the golden recordings) it is built at every call."""
    import dataclasses
    m = SPORT.build(dataclasses.replace(DUEL, slowdown=1.0))
    assert m._obs is not None and SPORT.build(DUEL)._obs is None
    stand(m, "A")
    stand(m, "B")
    for _ in range(20):
        m.step()
    o1, o2 = m.observe("A"), m.observe("A")
    assert o1 == o2 == m.observation("A") and o1 is not o2
    key = m._obs["A"][0]
    q = list(m.W.robot_state(m.robot("A", "1"))["targets"])
    q[13] += 0.2                                         # the waist's yaw: a new target from the next step
    act(m, "A", {"type": "joints", "entity": "1", "q": q})
    o3 = m.observe("A")
    assert o3 == m.observation("A") and m._obs["A"][0] != key   # rebuilt after the command
    m.step()
    o4 = m.observe("A")
    assert o4 == m.observation("A") and o4["time_s"] > o3["time_s"]
    assert o4["robots"]["1"]["targets"] != o1["robots"]["1"]["targets"]
