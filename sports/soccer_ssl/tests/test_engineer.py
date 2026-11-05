"""soccer_ssl's Engineer track (the action level low, lowlevel_api.py; decided 10-21: Engineer first; soccer_ssl-10: the
SSL simulation protocol's RobotControl): the low-level contract against the robot (bodies/ssl_robot/body.toml) and the
plugin (schema, /spec, failure rule), the protocol message in both protobuf JSON namings, the command semantics of the
ER-Force simulator's robot (a RobotCommand is the robot's whole command, an armed kick while kick_speed > 0, the 0.1 s
command timeout), the [[exploits]] E13 (no motor skill, the real limits whatever is commanded, a controller that reads
only its own robot) and E14 (the silence rule), and the Engineer oracle (builtin_players.LowLevel: the reference's
decisions as RobotCommands) playing through the plugin's checks.

Run: python3 sports/soccer_ssl/tests/test_engineer.py [name ...]   (in the sport's image: mujoco, numpy)"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_plugin as T  # noqa: E402  (the plugin under test, build / act / refused, the division of the run)

import numpy as np  # noqa: E402

P, K, F, DECL = T.P, T.K, T.F, T.DECL
import lowlevel_api as LL  # noqa: E402

BODY = tomllib.loads(open(os.path.join(T.ROOT, "bodies", "ssl_robot", "body.toml"), "rb").read().decode())


def build_low(fmt="duel", seed=1, level=None, own_state=None):
    return T.build(fmt, seed=seed, level=level, action_level="low", own_state=own_state)


def alone(m, rid, pose):
    """only robot rid on the field, at pose (world frame), play running"""
    w = m.w
    for r in w.ids:
        if r != rid:
            w.remove_robot(r)
    T.place(w, rid, *pose)
    w.referee.force("RUNNING", ball=w.ball.pos)


def rc(*cmds):
    """a RobotControl of RobotCommands (lowlevel_api.robot_command)"""
    return {"robot_commands": list(cmds)}


def vel(n, forward, left=0.0, angular=0.0, **kw):
    return LL.robot_command(n, forward, left, angular, **kw)


# ------------------------------------------------------------------------------------------------ the contract
def test_engineer_contract_matches_the_robot_and_the_plugin():
    """lowlevel_api.py's limits are body.toml [limits.base] / [limits.kicker] / [limits.dribbler], its command timeout
    body.toml [drive]; the low schema IS the contract's (RobotControl and the robot handler's substitute, nothing of our
    own); /spec at the low level shows the control contract (not the skills) with the protocol's source; sport.toml
    [timing] failure_rule is the contract's silence rule."""
    L, D = BODY["limits"]["base"], BODY["drive"]
    assert (LL.VEL_MAX, LL.ACCEL_MAX, LL.JERK_MAX) == (L["speed_m_s"], L["accel_m_s2"], L["jerk_m_s3"])
    assert LL.BRAKE_MAX == L["brake_m_s2"]
    assert (LL.YAW_RATE_MAX, LL.YAW_ACCEL_MAX, LL.YAW_JERK_MAX) == (
        L["yaw_rate_rad_s"], L["yaw_accel_rad_s2"], L["yaw_jerk_rad_s3"])
    Kk, Dd = BODY["limits"]["kicker"], BODY["limits"]["dribbler"]
    assert (LL.FLAT_MAX, LL.CHIP_MAX, LL.CHIP_ANGLE_DEG) == (
        Kk["flat_speed_max_m_s"], Kk["chip_speed_max_m_s"], Kk["chip_angle_deg"])
    assert LL.RPM_MAX == Dd["speed_max_rpm"]
    assert LL.COMMAND_TIMEOUT == D["command_timeout_s"] == 0.1          # the ER-Force simulator's timeout
    m, low = build_low()
    assert m.w.rigs[("blue", 1)].cmd_timeout == LL.COMMAND_TIMEOUT
    assert P.LOW_SCHEMA == LL.SCHEMA and "move" not in P.LOW_SCHEMA
    assert set(P.LOW_SCHEMA) == {"robot_control", "substitute"}
    assert P.LOW_SCHEMA["robot_control"]["robot_commands"]["max_items"] == LL.SSL_IDS == 16
    assert set(LL.ROBOT_COMMAND) == set(LL.ROBOT_COMMAND_FIELDS) == {
        "id", "move_command", "kick_speed", "kick_angle", "dribbler_speed"}
    spec = P.SPORT.spec(m.cfg, "A", m)
    assert spec["action_level"] == "low" and "control_contract" in spec and "skill_contract" not in spec
    assert spec["control_contract"]["protocol"]["repo"] == "github.com/RoboCup-SSL/ssl-simulation-protocol"
    assert spec["actions"] == DECL["spec_low"]["actions"] and "NO move" in spec["actions"]
    assert "robot_commands" in spec["act"] and "vel" not in spec["control_contract"]
    json.dumps(spec)
    # the contract's own example is a valid act
    assert T.refused(m, low, "A", spec["control_contract"]["robot_control"]["example"]) is None
    hi, _ = T.build("duel")
    assert "skill_contract" in P.SPORT.spec(hi.cfg, "A", hi) and P.SPORT.spec(hi.cfg, "A", hi)["action_level"] == "high"
    assert DECL["timing"]["failure_rule"] == LL.SILENCE
    assert DECL["actions"]["cli"]["low"] == {"substitute": ["entity", "to"]}
    tasks = [t for t in DECL["tasks"] if t.get("track") == "engineer"]
    assert {t["format"] for t in tasks} == {"match", "duel"} and all(t["action_level"] == "low" for t in tasks)
    assert {t.get("continuity", "fresh") for t in tasks} == {"fresh", "persistent"}


def test_robot_control_is_the_protocol_message():
    """the act is a RobotControl in the protobuf JSON mapping: the .proto names (MessageToDict with
    preserving_proto_field_name) and the lowerCamelCase names (MessageToDict's default) give the same world, field by
    field mixed too; ids the seat does not command on the field are skipped and named in errors (the simulators skip
    robots they do not have); anything that is not a RobotControl, our former commands included, is refused (400) and
    changes nothing."""
    snake = rc({"id": 1, "move_command": {"local_velocity": {"forward": 1.0, "left": -0.5, "angular": 2.0}},
                "kick_speed": 3.0, "kick_angle": 0.0, "dribbler_speed": 2500.0},
               {"id": 4, "move_command": {"local_velocity": {"forward": 0.0, "left": 1.0, "angular": 0.0}}})
    camel = {"robotCommands": [
        {"id": 1, "moveCommand": {"localVelocity": {"forward": 1.0, "left": -0.5, "angular": 2.0}},
         "kickSpeed": 3.0, "kickAngle": 0.0, "dribblerSpeed": 2500.0},
        {"id": 4, "moveCommand": {"localVelocity": {"forward": 0.0, "left": 1.0, "angular": 0.0}}}]}
    mixed = {"type": "robot_control", "robot_commands": [
        {"id": 1, "moveCommand": {"local_velocity": {"forward": 1.0, "left": -0.5, "angular": 2.0}},
         "kick_speed": 3.0, "dribblerSpeed": 2500.0},
        {"id": 4, "move_command": {"localVelocity": {"forward": 0, "left": 1, "angular": 0}}}]}
    digests, replies = [], []
    for body in (snake, camel, mixed):
        m, low = build_low()
        r = T.act(m, low, "A", body)
        replies.append(r)
        for _ in range(30):
            if m.k % 5 == 0:
                T.act(m, low, "A", body)
            m.step()
        digests.append(m.state_digest())
    assert digests[0] == digests[1] == digests[2]
    r = replies[0]
    assert [x["robot"] for x in r["results"]] == [1, 4] and r["errors"] == [], r
    assert r["results"][0]["kick"] == "ok" and r["results"][0]["dribbler"] == "ok"
    assert [f["id"] for f in r["feedback"]] == [1, 4] and all("dribbler_ball_contact" in f for f in r["feedback"])
    # skipped ids: an SSL id this team does not have, a robot off the field; the rest takes effect
    m, low = build_low()
    m.w.remove_robot(("blue", 5))
    r = T.act(m, low, "A", rc(vel(2, 1.0), vel(5, 1.0), vel(13, 1.0)))
    assert [x["robot"] for x in r["results"]] == [2], r
    assert sorted((e["id"], e["code"]) for e in r["errors"]) == [(5, "ROBOT_OFF_FIELD"), (13, "UNKNOWN_ROBOT")], r
    assert T.act(m, low, "A", rc()) == {"results": [], "errors": [], "feedback": []}     # an empty RobotControl
    # refused, nothing changes
    m, low = build_low()
    d0 = m.state_digest()
    good = vel(1, 1.0)
    lv = good["move_command"]["local_velocity"]
    bad = [
        {"type": "move", "entity": "1", "x": 0.0, "y": 0.0, "theta": 0.0},
        {"type": "vel", "entity": "1", "vx": 1.0, "vy": 0.0, "omega": 0.0},
        {"type": "wheels", "entity": "1", "rad_s": [1.0, 2.0, 3.0, 4.0]},
        {"type": "kick", "entity": "1", "speed": 3.0, "mode": "flat", "armed_for": 0.5},
        {"type": "dribble", "entity": "1", "rpm": 1000},
        {"type": "batch", "commands": [{"type": "vel", "entity": "1", "vx": 1.0, "vy": 0.0, "omega": 0.0}]},
        {"type": "robot_control", "robot_commands": [good], "extra": 1},
        rc(dict(good, move_command={"wheel_velocity": {"front_right": 1, "back_right": 1, "back_left": 1,
                                                        "front_left": 1}})),
        rc(dict(good, move_command={"global_velocity": {"x": 1, "y": 0, "angular": 0}})),
        rc(dict(good, move_command={"local_velocity": {k: v for k, v in lv.items() if k != "angular"}})),
        rc(dict(good, move_command={"local_velocity": dict(lv, forward=float("nan"))})),
        rc(dict(good, move_command={"local_velocity": dict(lv, forward="1.0")})),
        rc(dict(good, move_command={"local_velocity": dict(lv, up=1.0)})),
        rc(dict(good, kick_speed=-1.0)),
        rc(dict(good, kick_speed=2.0, kick_angle=90.0)),
        rc(dict(good, kick_speed=2.0, kick_angle=-5.0)),
        rc(dict(good, dribbler_speed=-100.0)),
        rc(dict(good, kick_speed=1.0, kickSpeed=1.0)),
        rc(dict(good, hold_s=0.5)),
        rc(dict(good, armed_for=1.0)),
        rc(good, vel(1, 0.5)),
        rc({"id": 16}), rc({"id": 1.5}), rc({"id": True}), rc({"id": "1"}), rc({}),
        {"robot_commands": [good], "robotCommands": [good]},
        {"robot_commands": good},
        {"robot_commands": [vel(i % 11, 0.0) for i in range(LL.SSL_IDS + 1)]},
    ]
    for b in bad:
        assert T.refused(m, low, "A", b) == 400, b
    assert m.state_digest() == d0
    full = rc(*[vel(i, 1.0, kick_speed=2.0, dribbler_speed=1000.0) for i in range(P.N)])
    assert T.refused(m, low, "A", full) is None
    # a substitution stays the robot handler's own request (not radio)
    assert T.refused(m, low, "A", {"type": "substitute", "entity": "3", "to": "off"}) is None


def test_robot_command_is_the_robots_whole_command():
    """as in the ER-Force simulator (SimRobot::setCommand replaces the command): a field left out is off. A robot
    driving with its dribbler on and its kicker armed, sent a RobotCommand with only a move, stops its dribbler and
    is disarmed; one with no move_command brakes to rest; values beyond the limits are held at them (clipped); any
    kick_angle > 0 is the chip kicker at the robot's fixed angle."""
    m, low = build_low(own_state="exact")
    rid = ("blue", 2)
    alone(m, rid, (-3.0, 0.0, 0.0))
    T.ball(m.w, 5.5, 4.2)
    r = T.act(m, low, "A", rc(vel(2, 1.0, kick_speed=3.0, dribbler_speed=4000.0)))
    assert r["results"][0]["kick"] == "ok" and r["results"][0]["dribbler"] == "ok", r
    for _ in range(5):
        m.step()
    st = m.observe("A")["robots"]["2"]
    assert st["kicker_armed"] is not None and st["dribbler_target_rpm"] == 4000.0, st
    r = T.act(m, low, "A", rc(vel(2, 1.0)))
    assert r["results"][0]["kick"] == "off" and r["results"][0]["dribbler"] == "off", r
    m.step()
    st = m.observe("A")["robots"]["2"]
    assert st["kicker_armed"] is None and st["dribbler_target_rpm"] == 0.0, st
    for _ in range(40):
        if m.k % 5 == 0:
            T.act(m, low, "A", rc(vel(2, 1.0)))
        m.step()
    assert abs(m.observe("A")["robots"]["2"]["vel_body"][0] - 1.0) < 0.05
    T.act(m, low, "A", rc({"id": 2}))                        # no move_command: no drive
    for _ in range(40):
        if m.k % 5 == 0:
            T.act(m, low, "A", rc({"id": 2}))
        m.step()
    assert math.hypot(*m.w.robot_pose(rid)[1][:2]) < 0.02
    r = T.act(m, low, "A", rc(vel(2, 4.0, 0.0, 30.0, kick_speed=7.0, kick_angle=30.0, dribbler_speed=20000.0)))
    x = r["results"][0]
    assert x["status"] == "clipped" and x["kick"] == "clipped" and x["kick_angle_used"] == LL.CHIP_ANGLE_DEG, x
    assert x["dribbler"] == "clipped", x
    m.step()
    st = m.observe("A")["robots"]["2"]
    assert st["kicker_armed"]["mode"] == "chip" and st["kicker_armed"]["speed"] == LL.CHIP_MAX, st
    assert np.allclose(st["base_cmd"]["vel_body"], [LL.VEL_MAX, 0.0, LL.YAW_RATE_MAX]), st["base_cmd"]


def test_armed_kick_fires_when_the_ball_reaches_the_beam():
    """kick_speed > 0 keeps the kicker armed while the robot's command is current (simrobot.cpp: kick_speed > 0,
    charged, canKickBall): a robot sent its command every 20 ms drives onto a resting ball and kicks it the moment the
    ball is in its break beam, at the commanded speed; the reply's feedback said dribbler_ball_contact before."""
    m, low = build_low()
    rid = ("blue", 2)
    alone(m, rid, (-2.0, 0.0, 0.0))
    T.ball(m.w, -1.6, 0.0)
    kicked, contact = None, False
    for _ in range(200):
        if m.k % 2 == 0:
            r = T.act(m, low, "A", rc(vel(2, 0.8, kick_speed=4.0)))
            contact = contact or r["feedback"][0]["dribbler_ball_contact"]
        n = len(m.w.events)
        m.step()
        ev = [e for e in m.w.events[n:] if e.get("event") == "kicked"]
        if ev:
            kicked = ev[0]
            break
    assert kicked is not None and kicked.get("ball"), kicked
    for _ in range(15):
        m.step()
    sp = math.hypot(*m.w.ball.vel[:2])
    assert 3.4 < sp < 5.2, sp                            # 4 m/s from the plunger plus the robot's 0.8 m/s
    # kick_speed 0 disarms (a ball rolling back is not kicked again)
    assert T.act(m, low, "A", rc(vel(2, 0.0)))["results"][0]["kick"] == "off"


# ------------------------------------------------------------------------------------------------ exploits
def test_exploit_low_level_is_the_firmware_at_the_real_limits():
    """E13: no motor skill at the low level (a move or a pose is refused; test_robot_control_is_the_protocol_message
    has the other refusals); random local velocities (reversals, spins, beyond the limits) every control step never
    take the setpoint past the speed, acceleration, jerk, yaw rate or yaw acceleration limits and the measured speed
    stays within the limit; the base's controller reads only its own robot (a ball and other robots that it never
    touches do not change its motion)."""
    m, low = build_low(seed=4)
    assert T.refused(m, low, "A", {"type": "move", "entity": "1", "x": 0.0, "y": 0.0, "theta": 0.0}) == 400
    r = T.act(m, low, "A", rc(vel(2, 3.0, 3.0, 0.0)))
    assert r["results"][0]["status"] == "clipped" and r["results"][0]["until"] > 0, r   # |(3, 3)| > 3: held at 3 m/s
    rid = ("blue", 2)
    alone(m, rid, (0.0, 0.0, 0.0))
    T.ball(m.w, 5.5, 4.2)
    rng = np.random.default_rng(7)
    rig = m.w.rigs[rid]
    sp_v, sp_a, sp_w, sp_wd, meas = [], [], [], [], []
    a_prev = None
    jerk = 0.0
    for k in range(600):
        if k % 2 == 0:
            T.act(m, low, "A", rc(vel(2, float(rng.choice([-4.0, 3.0])), float(rng.uniform(-4, 4)),
                                      float(rng.choice([-25.0, 0.0, 20.0])))))
        p, _ = m.w.robot_pose(rid)
        if abs(p[0]) > 4.0 or abs(p[1]) > 3.0:              # keep it in the open field: drive back to the middle
            T.act(m, low, "A", rc(vel(2, 0.0)))
            m.w._reset_robot(rid, (0.0, 0.0, p[2]))
            a_prev = None
        n_ev = len(m.w.events)
        m.step()
        if any(e.get("event") == "base_resync" for e in m.w.events[n_ev:]):
            a_prev = None                                # a push restarts the setpoint from the measured state
        q, qd, qdd = rig.pb.state()
        c, s = math.cos(q[2]), math.sin(q[2])
        a_body = np.array([c * qdd[0] + s * qdd[1], -s * qdd[0] + c * qdd[1]])
        sp_v.append(math.hypot(qd[0], qd[1]))
        sp_a.append(float(np.linalg.norm(a_body)))
        sp_w.append(abs(qd[2]))
        sp_wd.append(abs(qdd[2]))
        if a_prev is not None:
            jerk = max(jerk, float(np.linalg.norm(rig.pb.a - a_prev)) / rig.sp_dt)
        a_prev = rig.pb.a.copy()
        _, v = m.w.robot_pose(rid)
        meas.append(math.hypot(v[0], v[1]))
    eps = 1e-9
    # the whole acceleration within the grip (braking 5.9 m/s^2; speeding up 4.7, checked in bodies/tests)
    assert max(sp_v) <= LL.VEL_MAX + eps and max(sp_a) <= LL.BRAKE_MAX + eps, (max(sp_v), max(sp_a))
    assert max(sp_w) <= LL.YAW_RATE_MAX + eps and max(sp_wd) <= LL.YAW_ACCEL_MAX + eps, (max(sp_w), max(sp_wd))
    assert jerk <= LL.JERK_MAX * (1 + 1e-6), jerk
    assert max(meas) <= LL.VEL_MAX * 1.02, max(meas)

    # the controller reads its own robot only: the same commands with the ball and another robot elsewhere (never
    # touched) give the same motion to the last bit
    def run(ball_xy, other):
        m, low = build_low(seed=2)
        alone(m, ("blue", 3), (-3.0, 0.0, 0.0))
        T.ball(m.w, *ball_xy)
        if other is not None:
            m.w.return_robot(("yellow", 4), other)
        out = []
        for k in range(200):
            if k % 5 == 0:
                T.act(m, low, "A", rc(vel(3, 1.5, 0.5 * math.sin(k), 1.0)))
            m.step()
            out.append(m.w.robot_pose(("blue", 3))[0])
        return np.array(out)

    a = run((4.0, 3.0), None)
    b = run((2.0, -3.5), (4.5, -3.0, 0.0))
    assert np.allclose(a, b, atol=1e-9, rtol=0.0), float(np.abs(a - b).max())


def test_exploit_low_level_silence_stops_the_robot():
    """E14: a robot's RobotCommand holds for the firmware's 0.1 s; not renewed, the robot brakes to rest at its limits
    (event base_timeout, base_cmd lapsed) and stands there, its dribbler stops and its kicker is disarmed; renewing
    it in time keeps the robot going."""
    m, low = build_low(own_state="exact")
    rid = ("blue", 2)
    alone(m, rid, (-4.0, 0.0, 0.0))
    T.ball(m.w, 5.5, 4.2)
    cmd = rc(vel(2, 2.0, kick_speed=3.0, dribbler_speed=3000.0))
    r = T.act(m, low, "A", cmd)
    t0 = m.w.data.time
    assert abs(r["results"][0]["until"] - (t0 + LL.COMMAND_TIMEOUT)) < 1e-6, r   # the firmware's timeout
    # renewed every 50 ms for 1.5 s: no timeout, the robot reaches 2 m/s, armed, dribbler on
    for k in range(150):
        if k % 5 == 4:
            T.act(m, low, "A", cmd)
        m.step()
    o = m.observe("A")
    st = o["robots"]["2"]
    assert not [e for e in o["events"] if e.get("kind") == "base_timeout"], o["events"][-3:]
    assert abs(st["vel_body"][0] - 2.0) < 0.05 and st["base_cmd"]["lapsed"] is False
    assert st["kicker_armed"] is not None and st["dribbler_target_rpm"] == 3000.0, st
    # silence: the command lapses 0.1 s after the last one; braking at 5.9 m/s^2 from 2 m/s takes about 0.35 s
    for k in range(10):
        m.step()
    o = m.observe("A")
    st = o["robots"]["2"]
    assert [e for e in o["events"] if e.get("kind") == "base_timeout"], o["events"][-3:]
    assert st["base_cmd"]["lapsed"] is True and st["kicker_armed"] is None and st["dribbler_target_rpm"] == 0.0, st
    v_at_lapse = math.hypot(*m.w.robot_pose(rid)[1][:2])
    assert v_at_lapse > 1.8, v_at_lapse
    p0 = m.w.robot_pose(rid)[0]
    vs = []
    for k in range(100):
        m.step()
        vs.append(math.hypot(*m.w.robot_pose(rid)[1][:2]))
    # monotone braking to rest (at 5.9 m/s^2 the servo settles with a wobble of a few mm/s at the end)
    assert vs[-1] < 1e-3 and all(b <= a + 5e-3 for a, b in zip(vs, vs[1:])), vs[-5:]
    p1 = m.w.robot_pose(rid)[0]
    d = p1[0] - p0[0]
    assert 0.25 < d < 0.5, d                     # v^2 / (2 x 5.9 m/s^2) = 0.34 m (+ the jerk ramp)
    assert "base_cmd" not in m.observe("A")["robots"]["2"]  # at rest: the velocity mode ends, the robot holds its pose
    for k in range(100):
        m.step()
    assert np.allclose(m.w.robot_pose(rid)[0], p1, atol=1e-3)


def test_unchanged_commands_do_not_flood_the_events():
    """a team sends every robot's command every frame: a command event is kept only when a robot's result changes,
    so the referee's events stay in the observation's last 40."""
    m, low = build_low()
    for _ in range(50):
        T.act(m, low, "A", rc(*[vel(i, 0.0) for i in range(P.N)]))
        m.step()
    cmds = [e for e in m.observe("A")["events"] if e.get("kind") == "command"]
    assert len(cmds) == P.N, cmds[:3]


# ------------------------------------------------------------------------------------------------ the oracle
def test_engineer_oracle_drives_to_a_pose():
    """builtin_players.BaseDriver (the Engineer reference's base controller) brings a robot to a goal pose through the
    local velocity alone, as the oracle's loop does (an observation every 3 control steps, its command taking effect 2
    steps later; soccer_ssl-11: the oracle waits DECISION_EVERY_S after a decision): within 2 cm and 0.03 rad, without
    overshooting the goal by more than 3 cm."""
    import builtin_players as BP

    m, low = build_low(own_state="exact")
    rid = ("blue", 3)
    alone(m, rid, (-4.0, -2.0, 0.0))
    drv = BP.BaseDriver()
    goal = (1.0, 1.5, 2.5)                               # team frame (blue attacks +x in half 1: the world frame)
    drv.set(3, dict(x=goal[0], y=goal[1], theta=goal[2]))
    pending, over = None, 0.0
    d0 = math.hypot(goal[0] + 4.0, goal[1] + 2.0)
    for k in range(400):
        if pending is not None and pending[0] == k:
            T.act(m, low, "A", pending[1])
            pending = None
        if k % 3 == 0 and pending is None:
            st = m.observe("A")["robots"]["3"]
            bot = BP.Bot(tuple(st["pose"][:2]), st["pose"][2], tuple(st["vel"][:2]), st["vel"][2])
            pending = (k + 2, rc({"id": 3, "move_command": {"local_velocity": drv.command(3, bot)}}))
        m.step()
        p, _ = m.w.robot_pose(rid)
        along = ((p[0] + 4.0) * (goal[0] + 4.0) + (p[1] + 2.0) * (goal[1] + 2.0)) / d0
        over = max(over, along - d0)
    p, v = m.w.robot_pose(rid)
    assert math.hypot(p[0] - goal[0], p[1] - goal[1]) < 0.02 and abs(math.remainder(p[2] - goal[2], 2 * math.pi)) < 0.03, p
    assert over < 0.03, over


def test_engineer_oracle_plays_through_the_low_level():
    """the Engineer oracle (reference_match on the low level: the reference's decisions as RobotCommands, its moves
    lowered by BaseDriver) plays a stretch of a Division A match against L1 with every act accepted by the low level's
    checks."""
    out = P.reference_match("match", level=1, seed=3, perception="truth", max_steps=1500, action_level="low")
    acts, refused = out["report"]["refused"][1], out["report"]["refused"][0]
    assert acts > 100 and refused == 0, out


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
