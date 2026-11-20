"""soccer_ssl plugin tests (line E): the skill contract against the robot and the field, the schema generated from the
contract, the observation (whitelist, no truth), the vision delay, the action layer's refusals, the scripted team's
checks, the units and the tiebreaks, the robot handler, and the [[exploits]] list of sport.toml. A first feasibility
probe (pass, receive, shoot with the platform's skills, truth-driven) is the [modes] b9_test.

Run: python3 sports/soccer_ssl/tests/test_plugin.py [name ...]   (in the sport's image: mujoco, numpy)
The generic tests (determinism, replay, fuzzing, frame budget) are core/testkit.py's (tools/check stage 2)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = next(
    (
        d
        for d in (os.path.dirname(os.path.dirname(SPORT_DIR)), os.path.dirname(SPORT_DIR))
        if os.path.isdir(os.path.join(d, "core"))
    ),
    None,
)
for d in (ROOT, ROOT and os.path.join(ROOT, "framework"), SPORT_DIR):   # framework/: skilleval (the tidy layout)
    if d and d not in sys.path:
        sys.path.insert(0, d)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from core.sport import MatchConfig, Refused, parse_action  # noqa: E402


def _plugin():
    if "ssl_plugin_under_test" not in sys.modules:
        spec = importlib.util.spec_from_file_location("ssl_plugin_under_test", os.path.join(SPORT_DIR, "plugin.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["ssl_plugin_under_test"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["ssl_plugin_under_test"]


P = _plugin()
import skill_api as K  # noqa: E402
from sim import field as F  # noqa: E402

DECL = tomllib.loads(open(os.path.join(SPORT_DIR, "sport.toml"), "rb").read().decode())
# The exploit tests run in Division A, the formats match and duel (the preview formats are archived).
DIVISION = "A"
FORMAT_OF = {"match": "match", "duel": "duel"}


def build(fmt="duel", seed=1, first="A", level=None, action_level="high", draws=None, own_state=None):
    """own_state: the match option (sport.toml [own_state]; None: the default, "vision" since soccer_ssl-12); "exact"
    for the tests that read a robot's pose or its controller's plan from the observation or the reply as a probe"""
    fmt = FORMAT_OF.get(fmt, fmt)
    f = DECL["formats"][fmt]
    cfg = MatchConfig(
        sport="soccer_ssl",
        format=fmt,
        seats=tuple(f["seats"]),
        seed=seed,
        first=first,
        level=level,
        action_level=action_level,
        sides=f.get("sides"),
        draws=draws,
        params={} if own_state is None else {"own_state": own_state},
    )
    return P.SPORT.build(cfg), P.SPORT.action_layer(action_level)


def act(m, layer, seat, body):
    """parse (the core's path) + apply at the boundary, as the service does."""
    return m.apply(seat, parse_action(layer, seat, body, m, {}))


def refused(m, layer, seat, body):
    try:
        parse_action(layer, seat, body, m, {})
    except Refused as e:
        return e.code
    return None


def steps(m, n):
    for _ in range(n):
        m.step()


def place(w, rid, x, y, yaw=0.0):
    w._reset_robot(rid, (x, y, yaw))
    mujoco.mj_forward(w.model, w.data)


def ball(w, x, y, vel=(0.0, 0.0, 0.0)):
    w.ball.place(x, y, F.BALL_R, vel=vel)
    mujoco.mj_forward(w.model, w.data)


def keys_of(o, out=None):
    out = set() if out is None else out
    if isinstance(o, dict):
        for k, v in o.items():
            out.add(k)
            keys_of(v, out)
    elif isinstance(o, list):
        for v in o:
            keys_of(v, out)
    return out


# ------------------------------------------------------------------------------------------------ the contract
def test_contract_ranges_match_the_robot_and_the_field():
    """skill_api.py's constants are bodies/ssl_robot/body.toml's limits and sim/field.py's walls."""
    body = tomllib.loads(open(os.path.join(ROOT, "bodies", "ssl_robot", "body.toml"), "rb").read().decode())
    L = body["limits"]
    assert K.BASE_SPEED == L["base"]["speed_m_s"] and K.BASE_ACCEL == L["base"]["accel_m_s2"]
    assert K.YAW_RATE == L["base"]["yaw_rate_rad_s"]
    assert K.FLAT_MAX == L["kicker"]["flat_speed_max_m_s"] and K.CHIP_MAX == L["kicker"]["chip_speed_max_m_s"]
    assert K.CHIP_ANGLE_DEG == L["kicker"]["chip_angle_deg"] and K.RPM_MAX == L["dribbler"]["speed_max_rpm"]
    assert (K.WALL_X, K.WALL_Y, K.ROBOT_R) == (F.WALL_X, F.WALL_Y, F.ROBOT_R)
    assert K.MOVE.notes["limits"]["jerk_m_s3"] == L["base"]["jerk_m_s3"]
    assert K.MOVE.notes["limits"]["yaw_accel_rad_s2"] == L["base"]["yaw_accel_rad_s2"]
    assert K.KICK.notes["limits"]["speed_sigma_rel"] == L["kicker"]["speed_sigma_rel"]
    assert K.KICK.notes["limits"]["direction_sigma_deg"] == L["kicker"]["direction_sigma_deg"]
    assert K.KICK.notes["limits"]["charge_full_s"] == L["kicker"]["charge_full_s"]
    assert K.DRIBBLE.notes["limits"]["torque_max_nm"] == L["dribbler"]["torque_max_nm"]
    P.use_division(FORMAT_OF["duel"])
    assert (K.WALL_X, K.WALL_Y, K.ROBOT_R) == (F.WALL_X, F.WALL_Y, F.ROBOT_R)
    assert K.ROBOTS_PER_TEAM == P.N == (11 if DIVISION == "A" else 5)


def test_schema_is_generated_from_the_contract():
    """the high level's act schema IS the contract's request schema (single source); /spec shows the contract."""
    for name, c in K.CONTRACTS.items():
        assert P.SCHEMA[name] == c.request_schema()[name]
    assert P.SCHEMA["substitute"]["to"]["values"] == K.SUBSTITUTE["args"]["to"]["values"]
    assert set(DECL["modes"]["high"]["skills"]) == set(K.CONTRACTS)
    m, _ = build("duel")
    spec = P.SPORT.spec(m.cfg, "A", m)
    assert set(spec["skill_contract"]) >= {"move", "kick", "dribble", "substitute", "batch"}
    json.dumps(spec)


def test_low_level_is_the_firmware_interface():
    """the low level (the Engineer track, lowlevel_api.py; tests/test_engineer.py) has no move at all: a pose target is
    the skill; its command is the robots' radio, a RobotControl of the SSL simulation protocol."""
    m, low = build("duel", action_level="low")
    assert refused(m, low, "A", {"type": "move", "entity": "1", "x": -1, "y": 0, "theta": 0}) == 400
    r = act(m, low, "A", {"robot_commands": [{"id": 1, "move_command": {"local_velocity": {
        "forward": 1.0, "left": 0.0, "angular": 0.0}}}]})
    assert r["results"][0]["status"] == "ok", r


# ------------------------------------------------------------------------------------------------ observation
def test_observation_fields_and_frames():
    """the observation is the whitelist; own robots in the team frame (yellow attacks -x in the world in half 1; read with
    own_state = "exact", the default gives no own pose)."""
    m, layer = build("duel", own_state="exact")
    steps(m, 5)
    allowed = set(DECL["observation"]["fields"])
    for seat in ("A", "B"):
        o = m.observe(seat)
        assert set(o) <= allowed, set(o) - allowed
        json.dumps(o)
    w = m.w
    p, _ = w.robot_pose(("yellow", 0))
    oy = m.observe("B")
    assert oy["frame"]["attack_sign"] == -1
    assert abs(oy["robots"]["0"]["pose"][0] + p[0]) < 1e-4  # team x = -world x
    assert oy["robots"]["0"]["pose"][0] < -4.0  # the keeper defends -x in its own frame


def test_exploit_no_world_state_in_observation():
    """E3: no ball or opponent coordinates, no seed, nothing of the scripted team; own events hide the kick's truth."""
    m, layer = build("match", seed=5)
    w = m.w
    rid = ("blue", 2)
    place(w, rid, -1.0, 0.0, 0.0)
    ball(w, *w.kick_point(rid))
    w.referee.force("RUNNING", ball=w.ball.pos)
    act(m, layer, "A", {"type": "kick", "entity": "2", "speed": 3.0, "armed_for": 0.5})
    steps(m, 60)
    o = m.observe("A")
    text = json.dumps(o)
    ks = keys_of(o)
    assert not ks & {
        "ball",
        "them_robots",
        "seed",
        "opponent_robots",
        "vel_ball",
        "v_ball",
        "dir_err_deg",
        "ball_body",
        "dribbler_engaged",
        "dribbler_deflection_rad",
    }, ks
    assert str(m.cfg.seed * 7919) not in text
    kicked = [e for e in o["events"] if e.get("kind") == "kicked"]
    assert kicked and set(kicked[0]) == {"kind", "robot", "t", "mode", "speed_cmd", "ball_in_beam"}, kicked
    assert set(o["robots"]) == {str(n) for n in range(P.N)}  # own robots only (they are the blue ones)
    assert "Placeholder" not in text and 'opponent": {"class' not in text


def test_exploit_images_are_delayed():
    """E4: the perception shows the world late: SSL-Vision's packets are delivered 40 ms after their capture and are
    the same for both teams, right after a command too; no images (the replay video's render_state is the frame of
    the vision delay)."""
    m, layer = build("duel")
    hist, qs = {}, []
    for i in range(30):
        if i == 15:
            act(m, layer, "A", {"type": "move", "entity": "2", "x": 0.0, "y": 2.0, "theta": 1.0})
        m.step()
        hist[m.k] = m.w.robot_pose(("blue", 2))[0]
        qs.append(np.array(m.w.data.qpos))
    oa, ob = m.observe("A"), m.observe("B")
    assert oa["vision"] == ob["vision"] and oa["tracked"] == ob["tracked"] and m.cameras("A") == [] == m.cameras("B")
    caps = [p["detection"]["t_capture"] for p in oa["vision"]["packets"]]
    assert caps and max(caps) <= (m.k - 4) * 0.01 + 1e-9, (max(caps), m.k)
    newest = max(caps)
    r = [x for p in oa["vision"]["packets"] if p["detection"]["t_capture"] == newest
         for x in p["detection"]["robots_blue"] if x["robot_id"] == 2][0]
    k_cap = int(round(newest / 0.01))
    x, y, _ = hist[k_cap]
    assert math.hypot(r["x"] / 1000 - x, r["y"] / 1000 - y) < 0.01  # where it was at the capture, 40 ms ago
    shown = np.array(m.render_state()["qpos"])
    assert P.VISION_DELAY_STEPS == 4
    assert np.array_equal(shown, qs[-1 - 4]) and not np.array_equal(shown, qs[-1])


# ------------------------------------------------------------------------------------------------ actions
def test_exploit_bad_commands_are_refused():
    """E1: malformed, out of range, foreign robot, unknown skill, bad batch: HTTP 400, nothing changes."""
    m, layer = build("duel")
    d0 = m.state_digest()
    good = {"type": "move", "entity": "1", "x": 0.0, "y": 0.0, "theta": 0.0}
    bad = [
        {**good, "x": K.X_MAX + 0.5},
        {**good, "theta": 7.0},
        {**good, "x": float("nan")},
        {**good, "entity": str(P.N)},
        {**good, "entity": "B1"},
        {k: v for k, v in good.items() if k != "entity"},
        {k: v for k, v in good.items() if k != "theta"},
        {**good, "t": None},
        {**good, "v_end": [1.0]},
        {**good, "speed": 2.0},
        {"type": "kick", "entity": "1", "speed": 9.0},
        {"type": "kick", "entity": "1", "speed": 3.0, "mode": "lob"},
        {"type": "kick", "entity": "1", "speed": 3.0, "armed_for": 11.0},
        {"type": "dribble", "entity": "1", "rpm": 20000},
        {"type": "substitute", "entity": "1", "to": "bench"},
        {"type": "pass", "entity": "1", "to": "2"},
        {"type": "batch", "commands": []},
        {"type": "batch", "commands": [good, good]},
        {"type": "batch", "commands": [good, {**good, "x": 9}]},
        {"type": "batch", "commands": [{k: v for k, v in good.items() if k != "entity"}]},
        {"type": "batch", "commands": [{"type": "batch", "commands": [good]}]},
        {"type": "batch", "commands": [dict(good, entity=str(i)) for i in range(P.N)] + [dict(good, entity="0")]},
        {"type": "batch", "commands": good},
    ]
    for b in bad:
        assert refused(m, layer, "A", b) == 400, b
    assert m.state_digest() == d0
    ok = {"type": "batch", "commands": [good, {"type": "kick", "entity": "1", "speed": 2.0, "armed_for": 1.0}]}
    assert refused(m, layer, "A", ok) is None


def test_exploit_off_field_robot_cannot_act():
    """E2: a robot off the field: refused (409); if it leaves between the request and the boundary, not carried out."""
    m, layer = build("duel")
    w = m.w
    w.remove_robot(("blue", 3))
    assert refused(m, layer, "A", {"type": "move", "entity": "3", "x": 0, "y": 0, "theta": 0}) == 409
    assert refused(m, layer, "A", {"type": "substitute", "entity": "3", "to": "on"}) is None
    cmd = parse_action(layer, "A", {"type": "dribble", "entity": "4", "rpm": 1000}, m, {})
    w.remove_robot(("blue", 4))
    assert "rejected" in m.apply("A", cmd)
    assert w.rigs[("blue", 4)].w_target == 0.0


def test_exploit_skills_are_actions_at_the_real_limits():
    """E5: a kick moves the ball only from the robot's own beam, along its heading; a target beyond the walls is
    clipped; the base keeps the real speed limit."""
    m, layer = build("duel")
    w = m.w
    w.referee.force("RUNNING", ball=w.ball.pos)
    rid = ("blue", 2)
    place(w, rid, -2.0, 1.0, 0.0)
    ball(w, -1.0, -1.0)
    act(m, layer, "A", {"type": "kick", "entity": "2", "speed": 6.0})  # no ball in the beam: nothing moves
    steps(m, 5)
    assert np.linalg.norm(w.ball.vel[:2]) < 1e-3
    ball(w, *w.kick_point(rid))
    m.step()  # recharge a little; the capacitor still has enough for 4 m/s
    heading = 0.7
    place(w, rid, -2.0, 1.0, heading)
    ball(w, *w.kick_point(rid))
    r = act(m, layer, "A", {"type": "kick", "entity": "2", "speed": 4.0})
    assert r["status"] == "ok", r
    steps(m, 3)
    v = w.ball.vel
    sp = float(np.hypot(v[0], v[1]))
    assert 3.4 < sp < 4.6, sp
    assert abs(math.atan2(v[1], v[0]) - heading) < math.radians(4.0)
    # a target beyond the walls is clipped; the robot never leaves the field; the speed limit holds
    r = act(m, layer, "A", {"type": "move", "entity": "1", "x": K.REACH_X + 0.24, "y": K.REACH_Y + 0.24, "theta": 0.0})
    assert r["status"] == "clipped" and r["target"][:2] == [K.REACH_X, K.REACH_Y], r
    vmax = 0.0
    for _ in range(400):
        m.step()
        _, vel = w.robot_pose(("blue", 1))
        vmax = max(vmax, math.hypot(vel[0], vel[1]))
    p, _ = w.robot_pose(("blue", 1))
    assert abs(p[0]) <= F.WALL_X - F.ROBOT_R + 0.01 and abs(p[1]) <= F.WALL_Y - F.ROBOT_R + 0.01, p
    assert vmax <= K.BASE_SPEED * 1.02, vmax


def test_exploit_scripted_team_uses_the_same_checks():
    """E6: the scripted team's commands go through check_act: bad ones are refused and counted, it commands only its
    own (yellow) robots."""

    class Bad:
        def act(self, truth):
            assert truth["team"] == "yellow" and ("ball" in truth or "vision" in truth)
            return [
                {"type": "move", "entity": "1", "x": 99, "y": 0, "theta": 0},
                {"type": "move", "entity": str(P.N + 2), "x": 0, "y": 0, "theta": 0},
                {"type": "kick", "entity": "2", "speed": 3.0, "aim": 0.3},
                {"type": "move", "entity": "2", "x": 1.0, "y": 1.0, "theta": 0.0},
            ]

    m, _ = build("match")
    m.opp = Bad()
    blue = [m.w.robot_pose(("blue", n))[0] for n in range(P.N)]
    m.step()
    assert m.opp_refused == 3, m.opp_refused
    steps(m, 50)
    assert all(np.allclose(m.w.robot_pose(("blue", n))[0], blue[n], atol=1e-3) for n in range(P.N))
    tg = m.w.rigs[("yellow", 2)].state()["target"]
    assert abs(tg["x"] + 1.0) < 1e-9 and abs(tg["y"] + 1.0) < 1e-9  # yellow's frame: world = -team in half 1
    assert m.final_fields()["opponent"]["refused"] >= 3


def test_exploit_unit_end_freezes_the_world():
    """E7: a goal ends the unit: the phase is UNIT_OVER for every seat, an act at the boundary is not carried out,
    the world goes on only after resume()."""
    m, layer = build("duel")
    w = m.w
    for rid in w.ids:
        if rid != ("blue", 2):
            w.remove_robot(rid)
    rid = ("blue", 2)
    place(w, rid, 3.0, 0.0, 0.0)
    ball(w, *w.kick_point(rid))
    w.referee.force("RUNNING", ball=w.ball.pos)
    act(m, layer, "A", {"type": "kick", "entity": "2", "speed": 3.0, "armed_for": 0.3})
    for _ in range(300):
        m.step()
        if m.phase().state != "playing":
            break
    ph = m.phase()
    assert ph.state == "unit_over" and ph.reason == "goal" and set(ph.review) == {"A", "B"}, ph
    assert m.observe("A")["stoppage"]["kind"] == "goal" and m.observe("B")["stoppage"]["score"]["them"] == 1
    cmd = parse_action(layer, "A", {"type": "move", "entity": "2", "x": 0, "y": 0, "theta": 0}, m, {})
    assert "rejected" in m.apply("A", cmd)
    assert m.unit() == 1
    m.resume()
    assert m.phase().state == "playing" and m.observe("A")["events"] == []


def test_exploit_seats_command_only_their_robots():
    """E8: a team seat commands only its own team's robots."""
    m2, layer2 = build("duel")
    assert m2.entities("B") == tuple(str(n) for n in range(P.N))
    act(m2, layer2, "B", {"type": "dribble", "entity": "1", "rpm": 800})
    assert m2.w.rigs[("yellow", 1)].w_target > 0 and m2.w.rigs[("blue", 1)].w_target == 0


def test_exploit_no_draw_tiebreaks():
    """E9: the tiebreak names are sport.toml's order; regular time, the shoot-out and the coin toss each decide."""
    from core.outcome import decide

    for how, score, so, want, name in (
        ("REGULAR_TIME", {"blue": 2, "yellow": 1}, None, "A", "goals"),
        ("SHOOTOUT", {"blue": 1, "yellow": 1}, {"blue": 3, "yellow": 4}, "B", "shootout"),
        ("SHOOTOUT", {"blue": 0, "yellow": 0}, {"blue": 7, "yellow": 7}, None, "coin_toss"),
    ):
        m, _ = build("duel")
        assert [n for n, _ in m.tiebreaks()] == DECL["tiebreaks"]["order"]
        ref = m.w.referee
        ref.score = dict(score)
        if so is not None:
            ref.shootout = dict(
                order=["blue", "yellow"],
                kicks={t: [] for t in ("blue", "yellow")},
                goals=dict(so),
                coin="yellow" if so["blue"] == so["yellow"] else None,
            )
        ref._end_match(how)
        m.step()
        out = decide(m, sides=["A", "B"], side_of=m.cfg.side_of)
        assert out.decided_by == name, (out, how)
        assert out.winner == (want or "B")
        assert m.observe("A")["result"]["winner"] == ("us" if out.winner == "A" else "them")


def test_round_robin_draw_and_playoff_shootout():
    """core 0.5.2 (10-28 / 10-30): the fixture decides. Draws allowed (MatchConfig.draws = the declared draw
    point, a round-robin fixture): a level full time ends the match, the core calls it a draw (no winner), the
    observation's result has winner None. Not allowed (a playoff, the open board): the same level full time starts
    the shoot-out."""
    from core.outcome import decide

    assert DECL["tiebreaks"]["draw_after"] == "goals"
    for draws, stage in (("goals", "POST_GAME"), (None, "SHOOTOUT")):
        m, _ = build("duel", draws=draws)
        ref = m.w.referee
        ref.stage, ref.half = "SECOND_HALF", 2
        ref.score = {"blue": 1, "yellow": 1}
        ref._end_half()
        m.step()
        assert ref.stage == stage, (draws, ref.stage)
        if draws:
            out = decide(m, sides=["A", "B"], side_of=m.cfg.side_of, draw_after=m.cfg.draws)
            assert out.draw and out.winner is None and out.decided_by == "draw", out
            assert m.observe("A")["result"]["winner"] is None and m.observe("A")["result"]["how"] == "DRAW"
        else:
            assert ref.shootout is not None and m.phase().state != "finished"


def test_exploit_substitution_rules():
    """E10: after a card any robot may be named (taken off at once); otherwise only from the substitution area; a
    robot comes back only when the team is below the allowed number, brought back by the platform for every team alike
    (soccer_ssl-16): substitute(to = on) is answered "automatic" and brings nobody back sooner."""
    m, layer = build("duel")
    w, ref = m.w, m.w.referee
    assert (
        act(m, layer, "A", {"type": "substitute", "entity": "3", "to": "off"})["status"] == "not_in_substitution_area"
    )
    ref.card("blue", "yellow", reason="TEST")
    m.step()
    assert m.observe("A")["referee"]["allowed_robots"]["us"] == P.N - 1
    assert "remove_robot_within_s" in m.observe("A")["referee"]
    r = act(m, layer, "A", {"type": "substitute", "entity": "3", "to": "off"})
    assert r["status"] == "ok" and not w.on_field[("blue", 3)], r
    m.step()
    assert act(m, layer, "A", {"type": "substitute", "entity": "3", "to": "on"})["status"] == "automatic"
    assert "remove_robot_within_s" not in m.observe("A")["referee"]
    ref.yellow["blue"] = []
    w.ball.place(3.0, 1.0, 0.0215)                        # play on, the ball 3 m from the halfway line
    w.mj.mj_forward(w.model, w.data)
    ref.force("RUNNING", ball=w.ball.pos)
    m.step()
    assert act(m, layer, "A", {"type": "substitute", "entity": "3", "to": "on"})["status"] == "automatic"
    assert not w.on_field[("blue", 3)]
    steps(m, 300)
    assert w.on_field[("blue", 3)]
    m.step()
    ev = [e["kind"] for e in m.observe("A")["events"]]
    assert "ROBOT_SUBSTITUTED_OUT" in ev and "ROBOT_SUBSTITUTED_IN" in ev, ev


def test_exploit_ball_placement_only_through_the_robots():
    """E12 (Division A): the referee asks a team to place the ball; only its robots can move it there (no command or
    field moves the ball), so a team that does nothing fails after 30 s and the other team places; the placing team
    learns the position and the time left from the referee's information only."""
    if DIVISION != "A":
        return
    m, layer = build("duel")
    w, ref = m.w, m.w.referee
    for r in w.ids:
        w.remove_robot(r)
    ball(w, 2.0, -3.0)
    ref.ball[:2] = w.ball.pos[:2]
    ref.stop(("FREE_KICK", "blue"), (3.0, 1.0))
    ref.ball_left = True
    steps(m, 150)
    o = m.observe("A")["referee"]
    assert o["command"] == "BALL_PLACEMENT" and o["for_team"] == "us" and o["placement_time_left"] > 25.0, o
    assert o["placement"] == [3.0, 1.0] and m.observe("B")["referee"]["placement"] == [-3.0, -1.0]
    for bad in ({"type": "place", "entity": "1", "x": 3.0, "y": 1.0}, {"type": "move", "entity": "1", "ball": [3, 1]}):
        assert refused(m, layer, "A", bad) == 400
    steps(m, 3000)
    assert any(e["type"] == "PLACEMENT_FAILED" and e["team"] == "blue" for e in ref.events)
    assert ref.next_cmd == ("FREE_KICK", "yellow") and ref.placement_failures["blue"] == 1


def test_nonstop_foul_cool_down_per_robot():
    """A robot jiggling the ball at the edge of the opponent defense area (a new contact every 0.1 s) is called once
    per 2 s (TIGERs AutoReferee BotInDefenseAreaDetector coolDownTime 2.0 s), not at every new contact: before the fix
    13 calls in 0.6 s (four cards in a second)."""
    m, layer = build("duel")
    w = m.w
    rid = ("blue", 2)
    for r in w.ids:
        if r != rid:
            w.remove_robot(r)
    place(w, rid, F.HALF_L - F.DA_DEPTH - 0.05, 0.3, 0.0)  # partly inside the yellow defense area, facing it
    w.referee.force("RUNNING", ball=w.ball.pos)
    kx, ky = w.kick_point(rid)
    calls = []
    for i in range(250):
        if i % 10 == 0:
            ball(w, kx, ky)  # touch
        elif i % 10 == 5:
            ball(w, kx + 0.1, ky)  # apart
        w.step()
        calls = [e for e in w.referee.events if e["type"] == "ATTACKER_TOUCHED_BALL_IN_DEFENSE_AREA"]
        if i == 60:
            assert len(calls) == 1, [e["t"] for e in calls]
    assert 1 <= len(calls) <= 2, [e["t"] for e in calls]
    assert all(b["t"] - a["t"] >= 2.0 - 1e-9 for a, b in zip(calls, calls[1:]))
    assert w.referee.cards_given["blue"]["yellow"] == 0 and w.referee.cards_given["blue"]["red"] == 0


def test_stop_resumes_with_a_robot_stuck_near_the_defense_area():
    """A robot held in the 0.2 m zone around the opponent defense area during a stop: its fouls change the next
    command but do not restart the stop (game controller: change_gameevent.go), after the team's second such foul the
    robot handler moves it out (the GC halts for the handlers then), and the game resumes within the stop's limit
    (placement 1 s + STOP_MAX_S 10 s) instead of never (before the fix: 284 fouls, 500 s frozen)."""
    from sim import referee as R

    m, layer = build("duel")
    w, ref = m.w, m.w.referee
    rid = ("blue", 2)
    zone_x = F.HALF_L - F.DA_DEPTH - 0.1  # 0.1 m in front of the yellow defense area: inside the 0.2 m zone
    place(w, rid, zone_x, 0.0, 0.0)
    ref.force("RUNNING", ball=w.ball.pos)
    ref.stop(("FORCE_START", None), (0.0, 0.0))
    t0, left = w.data.time, None
    for _ in range(3000):
        w.rigs[rid].set_base_target(zone_x, 0.0, 0.0)  # the team keeps driving it back into the zone
        w.step()
        if ref.state != "STOP":
            left = w.data.time - t0
            break
    limit = R.PLACE_DELAY_S + R.STOP_MAX_S + 0.5
    cards = [e for e in ref.events if e["type"] == "YELLOW_CARD"]
    if cards:  # (soccer_ssl-10, GC readyToContinueFromStop: the stop also waits for the card's robot to leave, <= 10 s)
        limit = max(limit, cards[-1]["t"] - t0 + R.CARD_REMOVE_S + R.PREP_S + 0.5)
    assert left is not None and left <= limit, (left, limit)
    ev = [e["type"] for e in ref.events]
    assert "ROBOT_MOVED_BY_HANDLER" in ev, ev
    assert ev.count("ATTACKER_TOO_CLOSE_TO_DEFENSE_AREA") <= int(left / R.GRACE_S) + 1, ev.count(
        "ATTACKER_TOO_CLOSE_TO_DEFENSE_AREA")  # one per 2 s at most (the stop waits for the cards' robots: S11)


def test_cards_beyond_the_robots_do_not_crash():
    """More active cards than robots: the allowed number stops at 0, every robot is taken off after 10 s, the match
    goes on (no forced forfeit: the rulebook's is for a team that cannot field a legal robot, by committee)."""
    m, layer = build("duel")
    w, ref = m.w, m.w.referee
    ref.force("RUNNING", ball=w.ball.pos)
    ref.red["blue"] = P.N + 1
    for _ in range(1200):
        w.step()
    assert ref.allowed("blue") == 0 and not any(w.on_field[("blue", n)] for n in range(P.N))
    for _ in range(300):
        w.step()
    assert m.observe("A")["referee"]["on_field"]["us"] == 0 and ref.stage == "FIRST_HALF"


# ------------------------------------------------------------------------------------------------ feasibility
def test_b9_pass_receive_and_shoot_feasible():
    """[modes] b9_test, a first probe with the platform's own skills (an upper-bound player that knows the truth; the
    full B9 of proposal §7 is step ②): a 2.5 m flat pass at 3 m/s is received and held by a robot whose dribbler
    spins and that steps onto the ball's line once it sees the pass (the kick's direction scatter moves the ball a
    few cm); the receiver turns to the goal with the ball and its 5 m/s shot from 3 m scores."""
    m, layer = build("duel", seed=3)
    w = m.w
    keep = {("blue", 2), ("blue", 3)}
    for rid in w.ids:
        if rid not in keep:
            w.remove_robot(rid)
    place(w, ("blue", 2), -1.0, 0.0, 0.0)
    place(w, ("blue", 3), 1.5, 0.0, math.pi)
    ball(w, *w.kick_point(("blue", 2)))
    w.referee.force("RUNNING", ball=w.ball.pos)
    act(
        m,
        layer,
        "A",
        {
            "type": "batch",
            "commands": [
                {"type": "dribble", "entity": "3", "rpm": 3000},
                {"type": "kick", "entity": "2", "speed": 3.0, "armed_for": 0.3},
            ],
        },
    )
    held = 0
    for i in range(300):
        m.step()
        if i == 10:  # the upper-bound receiver reads the ball's line (truth) and steps onto it
            (bx, by, _), (vx, vy, _) = w.ball.pos, w.ball.vel
            y = float(by + vy / vx * (1.5 - K.ROBOT_R - bx))
            act(m, layer, "A", {"type": "move", "entity": "3", "x": 1.5, "y": y, "theta": math.pi})
        st = w.own_state(("blue", 3))
        held = held + 1 if st["ball_in_beam"] else 0
        if held >= 50:
            break
    assert held >= 50, "the pass was not received and held for 0.5 s"
    # turn to the goal with the ball in steps of 0.5 rad (a single half turn at the full 20 rad/s, 50 rad/s^2 would
    # pass the grip's 9.1 rad/s and lose the ball: the move skill has no turn-rate argument), then shoot
    p, _ = w.robot_pose(("blue", 3))
    for th in np.linspace(math.pi, 0.0, 8)[1:]:
        act(m, layer, "A", {"type": "move", "entity": "3", "x": p[0], "y": p[1], "theta": float(th)})
        steps(m, 30)
    steps(m, 50)
    assert w.own_state(("blue", 3))["ball_in_beam"], "the ball was lost while turning"
    act(m, layer, "A", {"type": "kick", "entity": "3", "speed": 5.0})
    for _ in range(200):
        m.step()
        if w.referee.score["blue"]:
            break
    assert w.referee.score["blue"] == 1, [e for e in w.events if e.get("type") not in ("skill", "robot_event")][-5:]


# ------------------------------------------------------------------------------------------------ move: speed, obstacles
def _alone(w, keep):
    """take every robot but `keep` off the field (parked outside the walls)."""
    for rid in w.ids:
        if rid not in keep:
            w.remove_robot(rid)
    mujoco.mj_forward(w.model, w.data)


def _run(m, rid, n, peak=0.0):
    for _ in range(n):
        m.step()
        _, v = m.w.robot_pose(rid)
        peak = max(peak, math.hypot(v[0], v[1]))
    return peak


def _fouls(w, kinds=None):
    return [e for e in w.referee.events if e.get("foul") and (kinds is None or e["type"] in kinds)]


def test_move_default_is_full_speed():
    """soccer_ssl-5 (10-25: play has no speed limit): a move without max_speed runs at the robot's full 3 m/s,
    as the built-in teams do; in a stop that is the referee's BOT_TOO_FAST_IN_STOP (1.5 m/s after a 2 s grace,
    rulebook §8.4.3.2; tests/test_rules.py test_stop_speed), and the same move with max_speed 1.4 is legal."""
    assert not hasattr(K, "DEFAULT_SPEED")
    assert K.MOVE.args["max_speed"]["default"] == K.BASE_SPEED == K.MOVE.args["max_speed"]["max"]
    m, layer = build("duel")
    w, rid = m.w, ("blue", 2)
    _alone(w, (rid,))
    w.referee.force("RUNNING", ball=w.ball.pos)
    x0 = F.HALF_L - 0.5
    ball(w, 0.0, F.HALF_W - 0.5)
    place(w, rid, -x0, 0.0, 0.0)
    r = act(m, layer, "A", {"type": "move", "entity": "2", "x": x0 * w.sign("blue"), "y": 0.0, "theta": 0.0})
    assert r["status"] == "ok" and r["max_speed"] == K.BASE_SPEED, r
    peak = _run(m, rid, 400)
    assert 2.7 < peak <= K.BASE_SPEED * 1.02, peak
    s = w.sign("blue")
    for y, ms, foul in ((1.0, None, True), (-1.0, 1.4, False)):
        ball(w, 0.0, -(F.HALF_W - 0.5) if y > 0 else F.HALF_W - 0.5)
        place(w, rid, -x0, y, 0.0)
        w.referee.stop(("FREE_KICK", "yellow"), (0.0, float(w.ball.pos[1])))
        body = {"type": "move", "entity": "2", "x": x0 * s, "y": y * s, "theta": 0.0}
        if ms is not None:
            body["max_speed"] = ms
        n0 = len(_fouls(w, ("BOT_TOO_FAST_IN_STOP",)))
        act(m, layer, "A", body)
        _run(m, rid, 350)
        assert (len(_fouls(w, ("BOT_TOO_FAST_IN_STOP",))) > n0) == foul, (ms, [e["type"] for e in w.referee.events][-6:])


def test_move_max_speed_caps_the_move():
    """an optional lower max_speed caps the cruise speed of that move only; out of range is refused; a v_end above
    it is clipped."""
    m, layer = build("duel")
    w, rid = m.w, ("blue", 2)
    _alone(w, (rid,))
    w.referee.force("RUNNING", ball=w.ball.pos)
    x0 = F.HALF_L - 0.5
    place(w, rid, -x0, 0.0, 0.0)
    r = act(m, layer, "A", {"type": "move", "entity": "2", "x": x0 * w.sign("blue"), "y": 0.0, "theta": 0.0,
                            "max_speed": 1.4})
    assert r["status"] == "ok" and r["max_speed"] == 1.4, r
    peak = _run(m, rid, 500)
    assert 1.33 < peak <= 1.43, peak
    assert refused(m, layer, "A", {"type": "move", "entity": "2", "x": 0, "y": 0, "theta": 0, "max_speed": 3.5}) == 400
    assert refused(m, layer, "A", {"type": "move", "entity": "2", "x": 0, "y": 0, "theta": 0, "max_speed": 0}) == 400
    r = act(m, layer, "A", {"type": "move", "entity": "2", "x": 0.0, "y": 0.0, "theta": 0.0, "max_speed": 1.0,
                            "v_end": [2.0, 0.0]})
    assert r["status"] == "clipped" and r["max_speed"] == 1.0, r
    # the next move without max_speed is back at the full speed
    r = act(m, layer, "A", {"type": "move", "entity": "2", "x": -x0 * w.sign("blue"), "y": 0.0, "theta": 0.0})
    assert r["max_speed"] == K.BASE_SPEED, r
    assert _run(m, rid, 400) > 2.7


def test_move_avoid_goes_around_the_named_circles():
    """avoid: the robot passes a standing opponent on its straight line without touching it (no crash, no pushing)
    and arrives; the same move without avoid is a crash foul. Malformed circles are refused. (own_state = "exact": the
    reply's avoiding flag, which the default leaves out.)"""
    m, layer = build("duel", own_state="exact")
    w, rid, opp = m.w, ("blue", 2), ("yellow", 2)
    _alone(w, (rid, opp))
    w.referee.force("RUNNING", ball=w.ball.pos)
    s = w.sign("blue")
    place(w, rid, -3.0 * s, 0.0, 0.0)
    place(w, opp, 0.0, 0.05, 0.0)
    ball(w, 0.0, 3.0)
    o = [0.0, 0.05 * s]  # the opponent in blue's frame
    r = act(m, layer, "A", {"type": "move", "entity": "2", "x": 3.0, "y": 0.0, "theta": 0.0, "avoid": [o]})
    assert r["avoiding"] is True, r
    assert w.own_state(rid)["target"]["x"] == 3.0 and w.own_state(rid)["avoiding"] is True
    closest = 9.0
    for _ in range(500):
        m.step()
        p, _ = w.robot_pose(rid)
        q, _ = w.robot_pose(opp)
        closest = min(closest, math.hypot(p[0] - q[0], p[1] - q[1]))
    p, _ = w.robot_pose(rid)
    assert closest >= 2 * F.ROBOT_R, closest
    assert math.hypot(p[0] - 3.0 * s, p[1]) < 0.02, p
    assert not _fouls(w), _fouls(w)
    assert w.own_state(rid)["avoiding"] is False
    # without avoid (the default full speed): through the opponent, a crash
    act(m, layer, "A", {"type": "move", "entity": "2", "x": -3.0, "y": 0.0, "theta": 0.0})
    steps(m, 400)
    assert _fouls(w, ("BOT_CRASH_UNIQUE",)), [e["type"] for e in w.referee.events][-8:]
    for bad in ([[1.0]], [[0.0, 0.0, 3.0]], [[0.0, 0.0, -0.1]], [[0.0, 99.0]], [[0.0, 0.0]] * (K.AVOID_MAX + 1),
                [["a", 0.0]], [0.0, 0.0]):
        assert refused(m, layer, "A", {"type": "move", "entity": "2", "x": 0, "y": 0, "theta": 0, "avoid": bad}) == 400, bad
    cmd = parse_action(layer, "A", {"type": "move", "entity": "2", "x": 0, "y": 0, "theta": 0, "avoid": []}, m, {})
    assert cmd["avoid"] is None and cmd["max_speed"] == K.BASE_SPEED, cmd
    cmd = parse_action(layer, "A", {"type": "move", "entity": "2", "x": 0, "y": 0, "theta": 0,
                                    "avoid": [[1, 2], [0.5, 0.5, 0.4]]}, m, {})
    assert cmd["avoid"] == [[1.0, 2.0, K.AVOID_R], [0.5, 0.5, 0.4]], cmd


def _rush(m, layer, max_speed, passes=3):
    """three blue robots driven through three standing yellow robots, back and forth; returns blue's fouls."""
    w = m.w
    s = w.sign("blue")
    pairs = [(("blue", n), ("yellow", n), y) for n, y in ((2, -1.0), (3, 0.0), (4, 1.0))]
    for b, yel, y in pairs:
        place(w, b, -2.0 * s, y, 0.0)
        place(w, yel, 0.0, y, 0.0)
    ball(w, 0.0, 3.5)
    w.referee.force("RUNNING", ball=w.ball.pos)
    for k in range(passes):
        x = 2.0 if k % 2 == 0 else -2.0
        cmds = [{"type": "move", "entity": str(b[1]), "x": x, "y": y * s, "theta": 0.0} for b, _, y in pairs
                if w.on_field[b]]
        for c in cmds:
            if max_speed is not None:
                c["max_speed"] = max_speed
        if cmds:
            act(m, layer, "A", {"type": "batch", "commands": cmds})
        steps(m, 300)
    return [e for e in _fouls(w) if e.get("team") == "blue"]


def test_practice_worlds_call_fouls_and_cards():
    """The practice world with robots of both teams (pp: the duel's world the practice coach plays in; opponent none
    has no other team: test_practice_none_takes_the_other_team_off_the_field) is the match's world with its referee:
    robots driven through the opponents at the default (full) speed collect crash fouls and a card there as in the
    match, shown in the observation (referee); with max_speed 1.4 the same drill has no crash."""
    f = DECL["formats"][FORMAT_OF["match"]]
    cfg = MatchConfig(sport="soccer_ssl", format=FORMAT_OF["match"], seats=tuple(f["seats"]), seed=3, first="A",
                      level=None, action_level="high", sides=f.get("sides"))
    for opponent in (P.PRACTICE_PLAYER,):
        cfg_p = P.SPORT.practice_config(cfg, "A", opponent, 3, None)
        m = P.SPORT.build(cfg_p)
        layer = P.SPORT.action_layer("high")
        fouls = _rush(m, layer, None)
        kinds = {e["type"] for e in fouls}
        assert "BOT_CRASH_UNIQUE" in kinds, (opponent, kinds)
        ref = m.w.referee
        assert sum(ref.cards_given["blue"].values()) >= 1, (opponent, ref.cards_given)
        seen = m.observe("A")["referee"]
        assert seen["fouls"]["us"] == ref.fouls["blue"] >= 3 and seen["allowed_robots"]["us"] < m.w.n, seen
        m2 = P.SPORT.build(cfg_p)
        clean = _rush(m2, layer, 1.4)
        assert not [e for e in clean if e["type"].startswith("BOT_CRASH")], (opponent, clean)


def test_practice_first_with_every_opponent():
    """A practice world's "first" (you / opponent / A / B) decides the kick-off with opponent self and
    none too (it was dropped there: seat B's "first": "you" gave blue the kick-off); none refuses the absent team."""
    f = DECL["formats"][FORMAT_OF["duel"]]
    cfg = MatchConfig(sport="soccer_ssl", format=FORMAT_OF["duel"], seats=tuple(f["seats"]), seed=3, first="A",
                      level=None, action_level="high", sides=f.get("sides"))
    for seat, first, want in (("B", "you", "B"), ("B", "opponent", "A"), ("A", "opponent", "B"), ("A", "B", "B"),
                              ("B", None, "A")):
        cfg_p = P.SPORT.practice_config(cfg, seat, "self", 3, None, first=first)
        assert cfg_p.first == want, (seat, first, cfg_p.first)
    assert P.SPORT.practice_config(cfg, "B", "none", 3, None, first="you").first == "B"
    assert P.SPORT.build(P.SPORT.practice_config(cfg, "B", "none", 3, None, first="you")).first_team == "yellow"
    for bad in ("opponent", "X"):
        try:
            P.SPORT.practice_config(cfg, "B", "none", 3, None, first=bad)
        except Refused:
            pass
        else:
            raise AssertionError(f"none with first {bad} must be refused")


def test_practice_none_takes_the_other_team_off_the_field():
    """Practice opponent none (10-30): the other team is OFF THE FIELD: its robots are not built (not in the world,
    the MuJoCo model, the render scene, the SSL-Vision packets, the tracker or the truth), /set refuses "opponents"
    (409), the referee runs with one team (a goal, the other team's kick-off goes into play by its timeout, the other
    team never places the ball), and the match (both teams) is unchanged. A seat B of a duel keeps yellow only."""
    for fmt, seat, mine in ((FORMAT_OF["match"], "A", "blue"), (FORMAT_OF["duel"], "B", "yellow")):
        f = DECL["formats"][fmt]
        cfg = MatchConfig(sport="soccer_ssl", format=fmt, seats=tuple(f["seats"]), seed=3, first="A", level=None,
                          action_level="high", sides=f.get("sides"))
        cfg_p = P.SPORT.practice_config(cfg, seat, "none", 3, None)
        assert P.SPORT.practice_seats(cfg_p, seat) == (seat,), cfg_p.seats
        m = P.SPORT.build(cfg_p)
        w, them = m.w, ("yellow" if mine == "blue" else "blue")
        assert {r[0] for r in w.ids} == {mine} and len(w.ids) == P.N, w.ids
        names = [mujoco.mj_id2name(w.model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(w.model.nbody)]
        assert not [n for n in names if n.startswith(them)] and [n for n in names if n.startswith(mine)], names
        xml = P.SPORT.scene(cfg_p).xml
        assert f'"{them}0' not in xml and f'"{mine}0' in xml
        both = P.SPORT.build(cfg)                                  # the match: both teams, as before
        assert {r[0] for r in both.w.ids} == {"blue", "yellow"} and len(both.w.ids) == 2 * P.N
        assert both.w.model.nq > w.model.nq and f'"{them}0' in P.SPORT.scene(cfg).xml
        with_refused = None
        try:
            P.SPORT.practice_set(m, seat, {"opponents": {"1": [0.0, 0.0, 0.0]}})
        except Refused as e:
            with_refused = (e.code, str(e))
        assert with_refused and with_refused[0] == 409 and "off the field" in with_refused[1], with_refused
        assert P.SPORT.practice_truth(m, seat)["truth"]["them"] == {}
        if seat != "A":
            continue
        # a short stepped run: a goal, the other team's kick-off (nobody there: in play by the timeout), play on
        P.SPORT.practice_set(m, seat, {"ball": {"xy": [5.0, 0.0], "v": [4.0, 0.0]}})
        layer = P.SPORT.action_layer("high")
        act(m, layer, seat, {"type": "move", "entity": "3", "x": -1.0, "y": 2.0, "theta": 0.0})
        evs, goals = [], 0
        for _ in range(3000):                                   # 30 s of game time
            evs += m.step() or []
            if m.phase().state == P.UNIT_OVER:
                goals += 1
                m.resume()
        kinds = [(e.get("type"), e.get("team")) for e in evs]
        assert goals == 1 and w.referee.score == {"blue": 1, "yellow": 0}, kinds
        assert ("KICKOFF", "yellow") in kinds and ("BALL_IN_PLAY", "yellow") in kinds, kinds
        assert w.referee.stage == "FIRST_HALF" and not [k for k in kinds if k == ("BALL_PLACEMENT", "yellow")], kinds
        o = m.observe(seat)
        assert o["referee"]["on_field"] == {"us": P.N, "them": 0} and o["team"]["opponent"] == "none", o["referee"]
        pk = o["vision"]["packets"]
        assert pk and all(not p["detection"]["robots_yellow"] for p in pk), pk[0]
        assert any(p["detection"]["robots_blue"] for p in pk)
        assert {r["robot_id"]["team"] for r in o["tracked"]["tracked_frame"]["robots"]} == {"BLUE"}
        # the ball placement never goes to the absent team: its free kick is placed by your team (else the referee)
        ref = w.referee
        ref.next_cmd, ref.placement_failed = ("FREE_KICK", "yellow"), []
        assert ref._placing_team() == "blue"
        ref.placement_failed = ["blue"]
        assert ref._placing_team() is None


def test_spectator_scene_numbers_only_for_spectators():
    """11-05 (spectator_view.py): the replay video's scene is the match scene with each robot's top pattern
    replaced by a team-coloured cover with its number printed on it (on the robot's body: it turns with the robot,
    within TOP_TEXT_R and behind the front chord) and its number on its sides: the same bodies and joints (the video
    draws render_state()), nothing that collides or weighs; the players' scene (scene()) keeps every vision pattern
    geom and has no number. The video is 1280 x 720 ([broadcast] camera and video_size)."""
    import spectator_view as SV

    m, _layer = build("duel")
    cfg = m.cfg
    match_xml = P.SPORT.scene(cfg).xml
    match = mujoco.MjModel.from_xml_string(match_xml)
    spec = mujoco.MjModel.from_xml_string(P.SPORT.spectator_scene(cfg).xml)
    assert (spec.nq, spec.njnt, spec.nbody, spec.nmocap) == (match.nq, match.njnt, match.nbody, 0)
    assert [spec.joint(j).name for j in range(spec.njnt)] == [match.joint(j).name for j in range(match.njnt)]
    assert not hasattr(m, "spectator_state")                       # the video draws render_state()
    names = lambda mdl: {mdl.geom(g).name for g in range(mdl.ngeom)}  # noqa: E731
    pattern = {n for n in names(match) if "pattern" in n}
    assert len(pattern) == 5 * len(m.w.ids)                       # the players' scene: every pattern geom
    assert not {n for n in names(spec) if "pattern" in n}           # the spectators': none
    extra = names(spec) - names(match)
    assert extra and all("_num_" in n for n in extra), sorted(extra)[:5]
    for g in range(spec.ngeom):
        if spec.geom(g).name in extra:
            assert spec.geom_contype[g] == 0 and spec.geom_conaffinity[g] == 0
    assert "_num_" not in match_xml
    geo = P._robot_geometry(m.w.body)
    d = mujoco.MjData(spec)
    mujoco.mj_forward(spec, d)
    for t, n in m.w.ids:                                            # printed on the robot's top, inside its outline
        g = spec.geom(f"{t}{n}_num_top")
        assert spec.body(spec.geom_bodyid[g.id]).name == f"{t}{n}_robot"
        mid = spec.geom_dataid[g.id]
        v = spec.mesh_vert[spec.mesh_vertadr[mid]:spec.mesh_vertadr[mid] + spec.mesh_vertnum[mid]]
        b = spec.geom_bodyid[g.id]
        local = (v @ d.geom_xmat[g.id].reshape(3, 3).T + d.geom_xpos[g.id] - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
        assert np.all(local[:, 2] > geo["height"]) and np.all(local[:, 2] < geo["height"] + 0.003)
        assert np.all(np.hypot(local[:, 0], local[:, 1]) <= SV.TOP_TEXT_R + 1e-6)
        assert np.all(local[:, 0] <= geo["front"] - SV.TOP_FRONT_GAP + 1e-6)
    for n in range(P.N):                                            # every number large on the top
        size, _zc = SV.top_size(n, geo["front"])
        assert size["half_h"] > 0.035, (n, size)
    cam = DECL["broadcast"]["camera"]
    assert (cam["width"], cam["height"], DECL["broadcast"]["video_size"]) == (1280, 720, "1280x720")


# ------------------------------------------------------------------------------------------------ runner
if __name__ == "__main__":
    names = [n for n in sorted(globals()) if n.startswith("test_") and callable(globals()[n])]
    pick = sys.argv[1:] or names
    bad = 0
    for n in pick:
        t = time.time()
        try:
            globals()[n]()
            print(f"PASS {n} ({time.time() - t:.1f} s)")
        except Exception as e:  # noqa: BLE001
            import traceback

            bad += 1
            print(f"FAIL {n}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"{len(pick) - bad} passed, {bad} failed")
    sys.exit(1 if bad else 0)
