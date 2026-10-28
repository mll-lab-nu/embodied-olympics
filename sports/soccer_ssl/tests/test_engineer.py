"""soccer_ssl's Engineer track (the action level low, lowlevel_api.py; decided 10-21: Engineer first): the low-level
contract against the robot (bodies/ssl_robot/body.toml) and the plugin (schema, /spec, failure rule), the [[exploits]]
E13 (no motor skill, the real limits whatever is commanded, a controller that reads only its own robot) and E14 (the
silence rule), the wheel map, and the Engineer oracle (builtin_players.LowLevel: the reference's moves lowered to
velocity commands) playing through the plugin's checks.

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

from core.sport import Refused, parse_action  # noqa: E402

P, K, F, DECL = T.P, T.K, T.F, T.DECL
import lowlevel_api as LL  # noqa: E402

BODY = tomllib.loads(open(os.path.join(T.ROOT, "bodies", "ssl_robot", "body.toml"), "rb").read().decode())


def build_low(fmt="duel", seed=1, level=None):
    return T.build(fmt, seed=seed, level=level, action_level="low")


def alone(m, rid, pose):
    """only robot rid on the field, at pose (world frame), play running"""
    w = m.w
    for r in w.ids:
        if r != rid:
            w.remove_robot(r)
    T.place(w, rid, *pose)
    w.referee.force("RUNNING", ball=w.ball.pos)


# ------------------------------------------------------------------------------------------------ the contract
def test_engineer_contract_matches_the_robot_and_the_plugin():
    """lowlevel_api.py's limits are body.toml [limits.base], its wheel geometry and timeout body.toml [drive]; its wheel
    map is the robot's; the low schema IS the contract's; /spec at the low level shows the control contract (not the
    skills); sport.toml [timing] failure_rule is the contract's silence rule."""
    L, D = BODY["limits"]["base"], BODY["drive"]
    assert (LL.VEL_MAX, LL.ACCEL_MAX, LL.JERK_MAX) == (L["speed_m_s"], L["accel_m_s2"], L["jerk_m_s3"])
    assert LL.BRAKE_MAX == L["brake_m_s2"]
    assert (LL.YAW_RATE_MAX, LL.YAW_ACCEL_MAX, LL.YAW_JERK_MAX) == (
        L["yaw_rate_rad_s"], L["yaw_accel_rad_s2"], L["yaw_jerk_rad_s3"])
    assert LL.HOLD_DEFAULT == D["command_timeout_s"] and LL.HOLD_MIN <= LL.HOLD_DEFAULT <= LL.HOLD_MAX
    assert list(LL.WHEEL_ORDER) == D["wheel_order"] and list(LL.WHEEL_ANGLES_DEG) == D["wheel_angles_deg"]
    assert (LL.WHEEL_DISTANCE, LL.WHEEL_RADIUS) == (D["wheel_distance_m"], D["wheel_radius_m"])
    # every body velocity within the limits has wheel speeds within the request range
    assert max(abs(x) for x in LL.wheel_speeds(LL.VEL_MAX, 0.0, LL.YAW_RATE_MAX)) <= LL.WHEEL_MAX
    assert max(abs(x) for x in LL.wheel_speeds(0.0, LL.VEL_MAX, LL.YAW_RATE_MAX)) <= LL.WHEEL_MAX
    m, low = build_low()
    rig = m.w.rigs[("blue", 1)]
    for vb in ((1.0, 0.0, 0.0), (0.3, -0.7, 2.0), (-2.0, 1.0, -5.0)):
        assert np.allclose(rig.wheel_speeds(vb), LL.wheel_speeds(*vb), atol=1e-9)
        assert np.allclose(LL.body_velocity(LL.wheel_speeds(*vb)), vb, atol=1e-9)
    assert P.LOW_SCHEMA == LL.SCHEMA and "move" not in P.LOW_SCHEMA
    assert set(P.LOW_SCHEMA) == {"vel", "wheels", "kick", "dribble", "substitute", "batch"}
    assert P.LOW_SCHEMA["kick"] == K.KICK.request_schema()["kick"]
    assert P.LOW_SCHEMA["batch"]["commands"]["max_items"] == 4 * P.N
    spec = P.SPORT.spec(m.cfg, "A", m)
    assert spec["action_level"] == "low" and "control_contract" in spec and "skill_contract" not in spec
    assert spec["actions"] == DECL["spec_low"]["actions"] and "NO move" in spec["actions"]
    json.dumps(spec)
    hi, _ = T.build("duel")
    assert "skill_contract" in P.SPORT.spec(hi.cfg, "A", hi) and P.SPORT.spec(hi.cfg, "A", hi)["action_level"] == "high"
    assert DECL["timing"]["failure_rule"] == LL.SILENCE
    tasks = [t for t in DECL["tasks"] if t.get("track") == "engineer"]
    assert {t["format"] for t in tasks} == {"match", "duel"} and all(t["action_level"] == "low" for t in tasks)
    assert {t.get("continuity", "fresh") for t in tasks} == {"fresh", "persistent"}


# ------------------------------------------------------------------------------------------------ exploits
def test_exploit_low_level_is_the_firmware_at_the_real_limits():
    """E13: no motor skill at the low level (a move or a pose is refused), malformed or out-of-range base commands are
    refused, two base commands for one robot in a batch too; random commands (reversals, spins, wheel speeds) every
    control step never take the setpoint past the speed, acceleration, jerk, yaw rate or yaw acceleration limits and
    the measured speed stays within the limit; the base's controller reads only its own robot (a ball and other
    robots that it never touches do not change its motion)."""
    m, low = build_low()
    d0 = m.state_digest()
    good = {"type": "vel", "entity": "1", "vx": 1.0, "vy": 0.0, "omega": 0.0}
    bad = [
        {"type": "move", "entity": "1", "x": 0.0, "y": 0.0, "theta": 0.0},
        {**good, "x": 1.0},
        {**good, "t": 2.0},
        {**good, "vx": LL.VEL_MAX + 0.1},
        {**good, "vy": -LL.VEL_MAX - 0.1},
        {**good, "omega": LL.YAW_RATE_MAX + 0.5},
        {**good, "vx": float("nan")},
        {**good, "hold_s": 0.0},
        {**good, "hold_s": LL.HOLD_MAX + 0.5},
        {**good, "entity": str(P.N)},
        {k: v for k, v in good.items() if k != "omega"},
        {"type": "wheels", "entity": "1", "rad_s": [1.0, 2.0, 3.0]},
        {"type": "wheels", "entity": "1", "rad_s": [LL.WHEEL_MAX + 1, 0.0, 0.0, 0.0]},
        {"type": "batch", "commands": [good, {"type": "wheels", "entity": "1", "rad_s": [0, 0, 0, 0]}]},
        {"type": "batch", "commands": [good, dict(good, vx=0.5)]},
        {"type": "batch", "commands": [dict(good, entity=str(i % P.N)) for i in range(4 * P.N + 1)]},
    ]
    for b in bad:
        assert T.refused(m, low, "A", b) == 400, b
    assert m.state_digest() == d0
    full = {"type": "batch", "commands": [c for i in range(P.N) for c in (
        dict(good, entity=str(i)), {"type": "kick", "entity": str(i), "speed": 2.0, "armed_for": 0.5},
        {"type": "dribble", "entity": str(i), "rpm": 1000})]}
    assert T.refused(m, low, "A", full) is None
    r = T.act(m, low, "A", {"type": "vel", "entity": "2", "vx": 3.0, "vy": 3.0, "omega": 0.0})
    assert r["status"] == "clipped" and r["until"] > 0, r      # |(3, 3)| > 3: held at 3 m/s

    # the limits under random commands every control step
    m, low = build_low(seed=4)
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
            if rng.random() < 0.3:
                body = {"type": "wheels", "entity": "2", "rad_s": [float(x) for x in rng.uniform(-LL.WHEEL_MAX,
                                                                                                LL.WHEEL_MAX, 4)]}
            else:
                body = {"type": "vel", "entity": "2", "vx": float(rng.choice([-3.0, 3.0])),
                        "vy": float(rng.uniform(-3, 3)), "omega": float(rng.choice([-20.0, 0.0, 20.0]))}
            T.act(m, low, "A", body)
        p, _ = m.w.robot_pose(rid)
        if abs(p[0]) > 4.0 or abs(p[1]) > 3.0:              # keep it in the open field: drive back to the middle
            T.act(m, low, "A", {"type": "vel", "entity": "2", "vx": 0.0, "vy": 0.0, "omega": 0.0})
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
            if k % 10 == 0:
                T.act(m, low, "A", {"type": "vel", "entity": "3", "vx": 1.5, "vy": 0.5 * math.sin(k), "omega": 1.0})
            m.step()
            out.append(m.w.robot_pose(("blue", 3))[0])
        return np.array(out)

    a = run((4.0, 3.0), None)
    b = run((2.0, -3.5), (4.5, -3.0, 0.0))
    assert np.allclose(a, b, atol=1e-9, rtol=0.0), float(np.abs(a - b).max())


def test_exploit_low_level_silence_stops_the_robot():
    """E14: a base command holds for its hold_s (default 0.1 s); not renewed, the robot brakes to rest at its limits
    (event base_timeout, base_cmd lapsed) and stands there; renewing it in time keeps the robot going."""
    m, low = build_low()
    rid = ("blue", 2)
    alone(m, rid, (-4.0, 0.0, 0.0))
    r = T.act(m, low, "A", {"type": "vel", "entity": "2", "vx": 2.0, "vy": 0.0, "omega": 0.0})
    t0 = m.w.data.time
    assert abs(r["until"] - (t0 + LL.HOLD_DEFAULT)) < 1e-6, r   # the default hold: the firmware's timeout
    # renewed every 50 ms for 1.5 s: no timeout, the robot reaches 2 m/s
    for k in range(150):
        if k % 5 == 4:
            T.act(m, low, "A", {"type": "vel", "entity": "2", "vx": 2.0, "vy": 0.0, "omega": 0.0})
        m.step()
    o = m.observe("A")
    assert not [e for e in o["events"] if e.get("kind") == "base_timeout"], o["events"][-3:]
    assert abs(o["robots"]["2"]["vel_body"][0] - 2.0) < 0.05 and o["robots"]["2"]["base_cmd"]["lapsed"] is False
    # silence: the command lapses 0.1 s after the last one; braking at 5.9 m/s^2 from 2 m/s takes about 0.35 s
    for k in range(10):
        m.step()
    o = m.observe("A")
    assert [e for e in o["events"] if e.get("kind") == "base_timeout"], o["events"][-3:]
    assert o["robots"]["2"]["base_cmd"]["lapsed"] is True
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


def test_wheels_command_maps_through_the_geometry():
    """wheels: four speeds that fit a body velocity drive it (no slip); a set that does not fit is followed as the best
    fitting body velocity, the misfit reported per wheel (slip_rad_s)."""
    m, low = build_low()
    rid = ("blue", 2)
    alone(m, rid, (-3.0, 0.0, 0.5))
    vb = (1.0, 0.5, 2.0)
    r = T.act(m, low, "A", {"type": "wheels", "entity": "2", "rad_s": [round(x, 6) for x in LL.wheel_speeds(*vb)],
                            "hold_s": 1.0})
    assert r["status"] == "ok" and np.allclose(r["vel_body"], vb, atol=1e-3) and max(map(abs, r["slip_rad_s"])) < 1e-2, r
    for _ in range(80):
        m.step()
    st = m.observe("A")["robots"]["2"]
    assert np.allclose(st["vel_body"], vb, atol=0.05), st["vel_body"]
    r = T.act(m, low, "A", {"type": "wheels", "entity": "2", "rad_s": [40.0, 0.0, 0.0, 0.0]})
    assert max(map(abs, r["slip_rad_s"])) > 1.0 and np.allclose(r["vel_body"], LL.body_velocity([40.0, 0, 0, 0]),
                                                                 atol=1e-3), r


# ------------------------------------------------------------------------------------------------ the oracle
def test_engineer_oracle_drives_to_a_pose():
    """builtin_players.BaseDriver (the Engineer reference's base controller) brings a robot to a goal pose through the
    velocity interface alone, as the oracle's loop does (an observation every 8 control steps, its command taking
    effect 2 steps later): within 2 cm and 0.03 rad, without overshooting the goal by more than 5 cm."""
    import builtin_players as BP

    m, low = build_low()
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
        if k % 8 == 0:
            st = m.observe("A")["robots"]["3"]
            bot = BP.Bot(tuple(st["pose"][:2]), st["pose"][2], tuple(st["vel"][:2]), st["vel"][2])
            pending = (k + 2, {"type": "vel", "entity": "3", **drv.command(3, bot)})
        m.step()
        p, _ = m.w.robot_pose(rid)
        along = ((p[0] + 4.0) * (goal[0] + 4.0) + (p[1] + 2.0) * (goal[1] + 2.0)) / d0
        over = max(over, along - d0)
    p, v = m.w.robot_pose(rid)
    assert math.hypot(p[0] - goal[0], p[1] - goal[1]) < 0.02 and abs(math.remainder(p[2] - goal[2], 2 * math.pi)) < 0.03, p
    assert over < 0.05, over


def test_engineer_oracle_plays_through_the_low_level():
    """the Engineer oracle (reference_match on the low level: the reference's decisions, its moves lowered by
    BaseDriver) plays a stretch of a Division A match against L1 with every act accepted by the low level's checks."""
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
