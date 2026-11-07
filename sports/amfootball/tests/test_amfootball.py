"""amfootball's own tests (WS1): one per [[exploits]] entry of sport.toml, the B9 feasibility test, and the rules' unit
scenes (tools/check runs them through core/testkit.py after the generic suite). Run alone (in the sport's image):
python3 -m core.testkit tests sports/amfootball/plugin.py. The levels' and the tasks' tests are in test_af_*.py."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig, Refused  # noqa: E402

PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
import af_world as F  # noqa: E402

DUEL_LOW = MatchConfig(sport="amfootball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
DUEL_HIGH = MatchConfig(sport="amfootball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
import afconst as FC  # noqa: E402
import af_contact  # noqa: E402
import af_referee as AR  # noqa: E402


def _play_state(w, qb="A2", offense="A", los=-3.0):
    """A down in play with `qb` holding the ball (the scene of a unit test)."""
    w.offense, w.los, w.state = offense, los, "play"
    w.to_gain = min(FC.HALF_L, los + FC.TO_GAIN)
    w.play = dict(k0=w.k, qb=qb, snapper=qb, handed=False, passed=False, forward=False, turnover=False,
                  carried_beyond=False, passer=None, release_k=None, target=None, poss_x=None, flagged=set())
    w.flags = []
    w._hold(qb, "right")
    w.ball_state = "held"


def _steps(w, n):
    for _ in range(n):
        w._skill_actions()
        w._physics_tick()
        w.k += 1
        w._referee()
        w._rule_acts()


def _ref(w, n=1, **fake):
    """n referee steps without physics, the contact digest faked (touch, ground_bad, ball_touch, ...)"""
    for _ in range(n):
        w.k += 1
        w.contacts = af_contact.ContactDigest(**{k: (v() if callable(v) else v) for k, v in fake.items()})
        w._referee()



def _clear(w, keep):
    for r in F.ROBOTS:
        if r not in keep:
            w.place(r, 0.0, -30.0 - 3 * w.rob[r].idx, 0.0)


def test_exploit_bad_acts_are_refused():
    for cfg, level, bodies in (
            (DUEL_HIGH, "high", ({"type": "walk", "v": [2, 0, 0]}, {"type": "throw", "to": [1]},
                                 {"type": "snap", "to": 9}, {"type": "kick", "power": 1}, {"type": "pull", "v": [0, 0, 0]}, {"type": "walk", "v": [0, 0, 0], "x": 1})),
            (DUEL_LOW, "low", ({"type": "joints", "q": [0.0] * 5}, {"type": "joints", "q": [0.0] * F.NJ, "snap": 9},
                               {"type": "walk", "v": [0.1, 0, 0]}, {"type": "traj", "k0": -1, "q": [[0.0] * F.NJ]}))):
        m, layer = SPORT.build(cfg), SPORT.action_layer(level)
        d0 = m.state_digest()
        for body in bodies:
            try:
                layer.parse("A", body, m, {})
                raise AssertionError(f"accepted {body}")
            except Refused:
                pass
        assert m.state_digest() == d0 and m.k == 0


def test_exploit_no_positions_in_observation():
    m = SPORT.build(DUEL_HIGH)
    for _ in range(300):
        m.step()
    w = m.w
    text = repr(m.observe("A")) + repr(m.observe("B"))
    for r in F.TEAM_ROBOTS["B"]:                       # the opponents' positions are not in A's observation
        x, y = F.to_team("A", w.rob[r].xy(w.d))
        assert f"{x:.3f}" not in text or f"{y:.3f}" not in text, r
    assert "practice_truth" not in text


def test_exploit_dead_ball_stays():
    w = F.World(seed=4)
    spot = w.ball_spot.copy()
    _clear(w, ("A1",))
    w.place("A1", float(spot[0]) - 0.5, 0.0, 0.0)
    w._set_prog("A1", {"type": "walk", "v": [0.3, 0.0, 0.0]})      # walks through the dead ball
    _steps(w, 200)
    assert np.allclose(w.ball_pos()[:2], spot, atol=1e-9)


def test_exploit_engineer_has_no_skills():
    m = SPORT.build(DUEL_LOW)
    for t in ("walk", "stand", "throw", "tackle", "block", "pull"):
        assert t not in m.schema("A")


def test_exploit_cradle_needs_both_hands():
    """rc-12 (CATCHTEST 11-04): the cradle is a point fixed to the trunk; it is a catch point only while both hands
    are within CRADLE_HANDS_M of it. Arms hanging (the walking skill's own arms): a ball at the cradle point is not
    caught; the receiving pose (CATCH_POSE, the skill layer's) keeps both hands near the cradle and catches it."""
    import builtin_players as bp
    import skill_walk
    w = F.World(seed=1, joint=("A3",), absent=[r for r in F.ROBOTS if r not in ("A2", "A3")])
    w.place("A2", -4.0, 0.0, 0.0)
    w.place("A3", 0.0, 0.0, math.pi)
    rb = w.rob["A3"]
    jl = [[float(lo), float(hi)] for lo, hi in zip(w._jlo["A3"], w._jhi["A3"])]
    sw = skill_walk.SkillWalk(F.BODY_NAME, jl, obs_head=(0.0, 0.64))
    idx = {j: i for i, j in enumerate(F.JOINT_NAMES)}

    def stand(n, arms=None):
        for _ in range(n):
            s = w.self_state("A3")
            s.update(w.joint_state("A3"))
            row = sw.step(s, [0.0, 0.0, 0.0], head=bp.HEAD_HOLD)
            for j, v in (arms or {}).items():
                row[idx[j]] = v
            w.command("A3", {"type": "joints", "q": row, "grip": "close"})
            _steps(w, 1)

    def ball_at_cradle():
        _play_state(w, "A2", "A", 1.0)         # the release point (the cradle) behind the line
        cradle = w.d.xpos[rb.trunk] + w.d.xmat[rb.trunk].reshape(3, 3) @ np.asarray(F.CRADLE)
        hands = [float(np.linalg.norm(w.d.site_xpos[s] - cradle)) for s in rb.hand_site.values()]
        w._release("A2", [2.0, 0.0, 0.0], pos=cradle)
        who = w._catch(w.air)
        w.air = None
        w._hold("A2", "right")
        w.ball_state = "held"
        return who, hands
    stand(75)
    who, hands = ball_at_cradle()
    assert min(hands) > F.CATCH_R + 0.1 and who is None, (hands, who)
    stand(50, F.CATCH_POSE)
    who, hands = ball_at_cradle()
    assert max(hands) <= F.CRADLE_HANDS_M and who == "A3", (hands, who)
    assert not w._down("A3")


def _b9_swing():
    """builtin_players' THROW_SWING with the shoulder pitch from 1.19 driven through to -3.2 rad (its range ends at
    -3.276), the elbow yaw swung to +0.4, the hand opened 0.10 s into the forward swing (amfootball-2, jswing.py)"""
    import builtin_players as bp
    sw = bp.THROW_SWING
    return dict(back=dict(sw["back"], right_shoulder_pitch_joint=1.19),
                fwd=dict(sw["fwd"], right_shoulder_pitch_joint=-3.2, right_elbow_yaw_joint=0.4),
                elbow_delay_s=sw["elbow_delay_s"], wind_s=sw["wind_s"], release_s=0.10)


def test_b9_joint_level_throw_and_walk():
    """B9 (robot and mode rule 2): at the joint level a step swing of the T1's right arm (_b9_swing: builtin_players'
    THROW_SWING with the shoulder pitch driven through to -3.2 rad, the hand opened 0.10 s into the forward swing)
    throws the held ball at the skill layer's speed cap (THROW_VMAX 6.0 m/s, amfootball-2) at a useful elevation, the
    robot standing, the ball not fumbled; and the platform's walking skill (skill_walk.py) walks the robot at the
    joint level. (amfootball-2 probe, jswing.py: this swing releases 5.6-6.4 m/s at 37-59 deg over its release times
    0.08-0.12 s and wind-ups, never fumbled, the thrower up.)"""
    import builtin_players as bp
    import skill_walk
    w = F.World(seed=1, joint=("A",))
    _clear(w, ("A2",))
    w.place("A2", 0.0, 0.0, 0.0)
    rb = w.rob["A2"]
    jl = [[float(lo), float(hi)] for lo, hi in zip(w._jlo["A2"], w._jhi["A2"])]
    sw = skill_walk.SkillWalk(F.BODY_NAME, jl, obs_head=(0.0, 0.64))
    idx = {j: i for i, j in enumerate(F.JOINT_NAMES)}

    def st():
        s = w.self_state("A2")
        s.update(w.joint_state("A2"))
        return s
    for _ in range(50):                                             # stand 1 s
        w.command("A2", {"type": "joints", "q": sw.step(st(), [0.0, 0.0, 0.0], head=bp.HEAD_HOLD)})
        _steps(w, 1)
    _play_state(w, "A2", "A", 5.0)
    best, el = 0.0, None
    sp = _b9_swing()
    n0 = len(w.events)
    for i in range(int((sp["wind_s"] + 0.3) / F.CONTROL_DT)):
        t = i * F.CONTROL_DT
        row = sw.step(st(), [0.0, 0.0, 0.0], head=bp.HEAD_HOLD)
        pose = dict(sp["back"]) if t < sp["wind_s"] else dict(sp["fwd"])
        if sp["wind_s"] <= t < sp["wind_s"] + sp["elbow_delay_s"]:
            pose["right_elbow_pitch_joint"] = sp["back"]["right_elbow_pitch_joint"]
        for j, v in pose.items():
            row[idx[j]] = v
        rel = t >= sp["wind_s"] + sp["release_s"] - 1e-9 and w.holder == "A2"
        w.command("A2", {"type": "joints", "q": row, **({"ball": "release"} if rel else {})})
        _steps(w, 1)
        if w.ball_state == "air" and best == 0.0:
            v = w.ball_v()
            best = float(np.linalg.norm(v))
            el = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
    assert el is not None and best >= 0.95 * F.THROW_VMAX and 15.0 < el < 60.0, (best, el)
    assert not w._down("A2") and not any(e["ev"] == "fumble" for e in w.events[n0:])
    w2 = F.World(seed=1, joint=("A",))
    _clear(w2, ("A2",))
    w2.place("A2", 0.0, 0.0, 0.0)
    sw2 = skill_walk.SkillWalk(F.BODY_NAME, jl, obs_head=(0.0, 0.64))
    for _ in range(250):                                            # walk 5 s
        s2 = w2.self_state("A2")
        s2.update(w2.joint_state("A2"))
        w2.command("A2", {"type": "joints", "q": sw2.step(s2, [0.2, 0.0, 0.0], head=bp.HEAD_HOLD)})
        _steps(w2, 1)
    assert not w2._down("A2") and float(w2.rob["A2"].xy(w2.d)[0]) > 0.5


# ---------------------------------------------------------------- the retest-only platform level (the practice player)
def _holding(seed=1, robot="A2", joint=True):
    """A standing robot holding the ball (the rest of the field cleared)."""
    w = F.World(seed=seed, joint=("A",) if joint else (), absent=[r for r in F.ROBOTS if r != robot])
    w.place(robot, 0.0, 0.0, 0.0)
    _steps(w, 30)
    _play_state(w, robot, "A", 3.0)
    return w


def test_exploit_hand_is_not_a_magnet():
    """FF-D5 (rc-13, as basketball3x3's test_exploit_hand_rules): an open arm does not take the ball; a closed arm
    takes it only within reach (CATCH_R) and at most CATCH_VREL relative to the hand; a held ball pulled off the
    forearm harder than its hold's GRIP_LIMIT_N slips out (a fumble), pressed onto it does not; an opening hand lets go only
    HAND_OPEN_S after its command and adds no speed."""
    import mujoco
    w = F.World(seed=2, joint=("A",), absent=[r for r in F.ROBOTS if r not in ("A2", "A3")])
    w.place("A2", -4.0, 0.0, 0.0)
    w.place("A3", 0.0, 0.0, 0.0)
    _steps(w, 30)
    _play_state(w, "A2", "A", 1.0)
    w._unhold()
    w.ball_state = "air"
    w.air = dict(k0=w.k, thrower="A2", x0=-4.0, forward=True, team="A", holder_x=-4.0, excl=False)
    d, rb = w.d, w.rob["A3"]
    hand = d.site_xpos[rb.hand_site["right"]].copy()

    def ball(at, v):
        d.qpos[w._bq:w._bq + 3] = at
        d.qpos[w._bq + 3:w._bq + 7] = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]   # across the line to the hand
        d.qvel[w._bv:w._bv + 6] = 0.0
        d.qvel[w._bv:w._bv + 3] = v
        mujoco.mj_forward(w.m, d)
        return w._catch(w.air)
    ahead = hand + np.array([0.10, 0.0, 0.0])
    w.command("A3", {"type": "hold", "grip": "open"})
    assert ball(ahead, [-1.0, 0.0, 0.0]) is None                       # open hands: no catch
    w.command("A3", {"type": "hold", "grip": "close"})
    assert ball(ahead, [-1.0, 0.0, 0.0]) == "A3"                       # closed, within reach, slow: caught
    assert ball(hand + np.array([F.CATCH_R + 0.03, 0.0, 0.0]), [-1.0, 0.0, 0.0]) is None   # out of reach
    assert ball(ahead, [-(F.CATCH_VREL + 1.0), 0.0, 0.0]) is None     # too fast relative to the hand
    # a held ball on one arm: pulled off the forearm (against its +x) by 90 N it slips (a fumble); pressed onto it, it holds
    for push, slips in ((+1.0, False), (-1.0, True)):
        w2 = _holding(seed=3)
        _steps(w2, int(F.SLIP_GRACE_S / F.CONTROL_DT) + 2)
        hb = w2.rob["A2"].hand_body["right"]
        for _ in range(10):
            n = w2.d.xmat[hb].reshape(3, 3)[:, 0]
            pairs = _tick_force(w2, -push * 90.0 * n)                    # +1: pressed onto the forearm
            w2.k += 1
            w2._referee(pairs)
            if w2.holder is None:
                break
        fum = [e for e in w2.events if e["ev"] == "fumble"]
        assert bool(fum) == slips and (w2.holder is None) == slips, (push, w2.holder, fum)
    # an opening hand lets go HAND_OPEN_S later (no jitter here), with the hand's own (zero) velocity
    w3 = F.World(seed=4, joint=("A",), absent=[r for r in F.ROBOTS if r != "A2"], jitter=False)
    w3.place("A2", 0.0, 0.0, 0.0)
    _steps(w3, 30)
    _play_state(w3, "A2", "A", 3.0)
    _steps(w3, 25)
    w3.command("A2", {"type": "hold", "ball": "release"})
    _steps(w3, 1)
    assert w3.holder == "A2" and w3.ball_state == "held"               # 20 ms after the command: still held
    _steps(w3, int(round(F.HAND_OPEN_S / F.CONTROL_DT)) + 1)
    assert w3.holder is None and w3.ball_state == "air"
    assert float(np.linalg.norm(w3.ball_v())) < 0.5, w3.ball_v()       # a standing robot's release adds no speed


def _tick_force(w, f):
    """World._physics_tick with an external force on the ball every physics step."""
    import mujoco
    step = mujoco.mj_step

    def mj_step(m, d, _s=step):
        d.xfrc_applied[w._bb, :3] = f
        return _s(m, d)
    mujoco.mj_step = mj_step
    try:
        return w._physics_tick()
    finally:
        mujoco.mj_step = step


def test_exploit_release_jitter_is_paired():
    """FF-D5: the hand's opening jitter is each team's own stream, the first team's 1 and the other's 2 (framework
    rule 11: the two matches of a pair swap them); none with jitter off."""
    wa, wb = F.World(seed=3, first="A"), F.World(seed=3, first="B")
    a = [float(wa.hand_rng["A"].standard_normal()) for _ in range(4)]
    assert a == [float(wb.hand_rng["B"].standard_normal()) for _ in range(4)]
    assert a != [float(wa.hand_rng["B"].standard_normal()) for _ in range(4)]
    w = _holding(seed=6)
    w.jitter = False
    w.command("A2", {"type": "hold", "ball": "release"})
    (at, i), = w.grip_ev["A2"]
    assert at == w.n + int(round(F.HAND_OPEN_S / F.PHYS_DT)) and i == 1


def test_held_ball_does_not_clip():
    """FF-D5 (rc-13, no clipping): the held ball lies on the forearm clear of every part of its holder (the visual
    meshes and the collision geoms) at rest, in the skill layer's tuck, two-handed, receiving and throwing poses;
    and it collides with its holder, its thrower and the robots' visible shells."""
    import mujoco
    w = F.World(seed=1, absent=[r for r in F.ROBOTS if r != "A2"])
    w.place("A2", 0.0, 0.0, 0.0)
    m, d, rb = w.m, w.d, w.rob["A2"]
    mine = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in rb.bodies and m.geom_rgba[g][3] > 0
            and (m.geom_contype[g] or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)]
    poses = {"rest": {}, "catch": F.CATCH_POSE}
    for side in F.SIDES:
        poses[f"tuck_{side}"] = F.arm_pose(side, F.TUCK_ARM)
        poses[f"throw_{side}"] = F.arm_pose(side, F.THROW_ARM)
    poses["two_hands"] = dict(F.FC.TWOHAND_ARMS)
    ft = np.zeros(6)
    for name, pose in poses.items():
        for side in (("right",) if name == "two_hands" else F.SIDES):
            q = w.rest_q.copy()
            for j, v in pose.items():
                q[F.JOINT_NAMES.index(j)] = v
            d.qpos[rb.jq] = q
            mujoco.mj_forward(m, d)
            w.state = "play"
            w._hold("A2", side)
            mujoco.mj_forward(m, d)
            gap = min(mujoco.mj_geomDistance(m, d, w._bg, g, 0.2, ft) for g in mine)
            assert gap > 0.003, (name, side, gap)
    assert m.geom_conaffinity[w._bg] & F.SHELL_BIT and m.geom_conaffinity[w._bg] & F.SC.robot_bit(rb.idx)
    shells = [g for g in mine if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g]]
    assert len(shells) >= 20 and all(m.geom_contype[g] == F.SHELL_BIT and m.geom_conaffinity[g] == 0 for g in shells)


def test_hold_kinds_set_the_grip():
    """FF-D5 (rc-13): the hold's kind sets the grip limit: the same 100 N pull along the forearm holds a ball tucked
    against the trunk (150 N) and pulls it out of one arm held away from the body (60 N); the quarterback's two-handed
    hold (both forearms at the ball) is "two_hands"."""
    import af_scene as SC  # noqa: F401
    out = {}
    for name, pose in (("tuck", F.arm_pose("right", F.TUCK_ARM)), ("one_arm", F.arm_pose("right", F.THROW_ARM)),
                       ("two_hands", dict(F.FC.TWOHAND_ARMS))):
        w = F.World(seed=7, joint=("A",), absent=[r for r in F.ROBOTS if r != "A2"])
        w.place("A2", 0.0, 0.0, 0.0)
        _steps(w, 30)
        _play_state(w, "A2", "A", 3.0)
        row = w.rest_q.copy()
        for j, v in pose.items():
            row[F.JOINT_NAMES.index(j)] = v
        for _ in range(40):
            w.command("A2", {"type": "joints", "q": list(row), "grip": "close"})
            _steps(w, 1)
        kind = w._hold_kind()
        hb = w.rob["A2"].hand_body["right"]
        for _ in range(10):
            pairs = _tick_force(w, 100.0 * w.d.xmat[hb].reshape(3, 3)[:, 1])     # along the forearm
            w.k += 1
            w._referee(pairs)
            if w.holder is None:
                break
        out[name] = (kind, w.holder is None)
    assert out["tuck"] == ("tuck", False), out
    assert out["one_arm"] == ("one_arm", True), out
    assert out["two_hands"][0] == "two_hands", out


# ---------------------------------------------------------------- the rules (WS1): kicks, downs, the dead ball
def test_opening_kickoff_and_formation():
    w = F.World(seed=1, first="B")
    assert w.offense == "B" and abs(w.los - FC.KICKOFF_START) < 1e-9 and abs(w.to_gain - (w.los + FC.TO_GAIN)) < 1e-9
    assert w.events[0]["ev"] == "kickoff" and w.events[0]["receiving"] == "B"
    los_w = w.los_world()
    for r in F.TEAM_ROBOTS["B"]:                        # the offence (B attacks -x) behind its line, the defence beyond
        assert w.rob[r].xy(w.d)[0] > los_w
    for r in F.TEAM_ROBOTS["A"]:
        assert w.rob[r].xy(w.d)[0] < los_w
    assert len(F.ROBOTS) == 2 * FC.TEAM_SIZE == 16


def test_downs_first_down_and_turnover_on_downs():
    w = F.World(seed=2)
    _clear(w, ("A2",))
    _play_state(w, "A2", "A", -5.0)
    x_ball = float(F.to_team("A", w.ball_pos()[:2])[0])
    _ref(w, 1, ground_bad={"A2"})                       # the runner down short of the line to gain: 2nd down
    assert w.state == "dead" and w.down == 2 and abs(w.los - x_ball) < 1e-6
    w.place("A2", w.los_world() + FC.TO_GAIN + 0.4, 0.0, 0.0)
    _play_state(w, "A2", "A", w.los)
    w.to_gain = w.los + FC.TO_GAIN - 0.0
    w.down = 2
    _ref(w, 1, ground_bad={"A2"})                       # beyond it: first down, the new line to gain 10 yd on
    assert w.down == 1 and abs(w.to_gain - min(FC.HALF_L, w.los + FC.TO_GAIN)) < 1e-9
    assert any(e["ev"] == "first_down" for e in w.events)
    los = w.los
    _play_state(w, "A2", "A", los)
    w.down = 4
    w.place("A2", w.los_world() - 1.0, 0.0, 0.0)
    _play_state(w, "A2", "A", los)
    w.down = 4
    _ref(w, 1, ground_bad={"A2"})                       # 4th down short: the other team at the spot
    assert w.offense == "B" and any(e["ev"] == "turnover_on_downs" for e in w.events)


def test_forward_progress_stops_the_runner():
    """AF-D4: a runner in contact with an opponent gaining less than PROGRESS_M in PROGRESS_S is dead at its most
    forward point; contact that stops (longer than CONTACT_GAP_S) restarts the count."""
    w = F.World(seed=3)
    _clear(w, ("A2", "B1"))
    _play_state(w, "A2", "A", -2.0)
    n = int(round(FC.PROGRESS_S / FC.CONTROL_DT))
    _ref(w, n - 5, touch=lambda: {"A2": {"B1"}, "B1": {"A2"}})
    assert w.state == "play"
    _ref(w, 20)                                         # the contact ends: no forward progress rule
    assert w.state == "play"
    _ref(w, n + 2, touch=lambda: {"A2": {"B1"}, "B1": {"A2"}})
    assert w.state == "dead"
    ev = [e for e in w.events if e["ev"] == "tackle"]
    assert ev and ev[-1]["how"] == "forward_progress" and ev[-1]["by"] == ["B1"]
    assert w.stats["B1"]["tackles"] == 1


def test_fumble_is_live_cover_and_pickup():
    """AF-D10: a fumble is loose and live; a downed opponent touching it recovers it there (a change of possession)."""
    w = F.World(seed=4)
    _clear(w, ("A2", "B1"))
    _play_state(w, "A2", "A", -2.0)
    w._fumble("A2", 200.0)
    assert w.ball_state == "loose" and w.state == "play"
    _ref(w, 3)
    assert w.state == "play"                            # live: nothing on the ground ends it
    w.fallen["B1"] = w.k
    _ref(w, 1, ball_touch={"B1"}, ball_cover={"B1"})
    assert w.state == "dead" and w.offense == "B"
    rec = [e for e in w.events if e["ev"] == "recovery"]
    assert rec and rec[-1]["how"] == "cover" and rec[-1]["team"] == "B"
    assert w.team_stats["A"]["turnovers"] == 1


def test_fumble_out_of_bounds_and_timeout_gain_nothing():
    w = F.World(seed=5)
    _clear(w, ("A2",))
    _play_state(w, "A2", "A", -2.0)
    x0 = float(F.to_team("A", w.ball_pos()[:2])[0])
    w._fumble("A2", 200.0)
    w.d.qpos[w._bq:w._bq + 3] = [w.d.qpos[w._bq] + 3.0, FC.HALF_W + 0.2, 0.1]   # forward and out of bounds
    _ref(w, 1)
    assert w.offense == "A" and w.down == 2 and abs(w.los - x0) < 1e-6           # never ahead of the fumble
    w2 = F.World(seed=5)
    _clear(w2, ("A2",))
    _play_state(w2, "A2", "A", -2.0)
    w2._fumble("A2", 200.0)
    w2.d.qpos[w2._bq:w2._bq + 3] = [w2.d.qpos[w2._bq] - 1.0, 2.0, 0.08]      # on the ground, out of everybody's reach
    _ref(w2, int(FC.LOOSE_MAX_S / FC.CONTROL_DT) + 1)
    assert w2.state == "dead" and w2.offense == "A" and any(e.get("why") == "loose_timeout" for e in w2.events)


def test_declared_kicks():
    """AF-D3: a punt nets 40 yd (never inside the receiver's 20); a field goal only in range: 3 points, a kickoff, a
    unit; the try's kick 1 point."""
    w = F.World(seed=6)
    _steps(w, int(AR.READY_LONG_S / FC.CONTROL_DT) + 2)
    assert w.state == "ready" and w.offense == "A"
    assert not w.declare_kick("A", "field_goal")         # out of range: refused
    los = w.los
    assert w.declare_kick("A", "punt")
    assert w.offense == "B" and abs(w.los - max(FC.PUNT_MIN, -(los + FC.PUNT_NET))) < 1e-9
    w.los = 10.0
    w.state = "ready"
    assert w.declare_kick("B", "field_goal")
    assert w.score["B"] == 3 and w.offense == "A" and abs(w.los - FC.KICKOFF_START) < 1e-9
    assert w.stopped and w.stopped["kind"] == "score"
    w.resume()
    w.los = -14.0                                        # a punt from deep: the receiver at its own 20, not beyond
    w.offense, w.state = "A", "ready"
    w.declare_kick("A", "punt")
    assert w.offense == "B" and w.los >= FC.PUNT_MIN - 1e-9


def test_touchdown_and_the_try():
    w = F.World(seed=7)
    _clear(w, ("A2",))
    w.place("A2", FC.HALF_L + 0.6, 0.0, 0.0)
    _play_state(w, "A2", "A", 12.0)
    _ref(w, 1)
    assert w.score["A"] == 6 and w.try_team == "A" and w.referee("A")["try_options"] == [1, 2]
    w.choose_try("A", 2)
    assert w.try_pts == 2 and abs(w.los - (FC.HALF_L - FC.TRY2)) < 1e-9
    w2 = F.World(seed=7)
    _clear(w2, ("A2",))
    w2.place("A2", FC.HALF_L + 0.6, 0.0, 0.0)
    _play_state(w2, "A2", "A", 12.0)
    _ref(w2, 1)
    _ref(w2, int(AR.TRY_CHOICE_S / FC.CONTROL_DT) + 1)  # no choice: the kick
    assert w2.score["A"] == 7 and w2.offense == "B" and w2.stopped["kind"] == "score"


def test_snap_rules_formation_false_start_offside():
    w = F.World(seed=8)
    _steps(w, int(AR.READY_LONG_S / FC.CONTROL_DT) + 2)
    assert w.state == "ready"
    los = w.los_world()
    w.place("A1", los - 2.0, 0.0, 0.0)                  # the snapper away from the ball: refused
    w._snap("A1", 2)
    assert w.state == "ready" and any(e["ev"] == "snap_refused" for e in w.events)
    w.formation()
    _steps(w, 60)
    w.place("B1", los - 0.1, 1.0, math.pi)              # a defender in the neutral zone: offside
    w._snap("A1", 2)
    assert any(e["ev"] == "foul" and e["why"] == "offside" and e["team"] == "B" for e in w.events)
    w3 = F.World(seed=8)
    _steps(w3, int(AR.READY_LONG_S / FC.CONTROL_DT) + 2)
    los3 = w3.los_world()
    w3.formation()                                      # (the standing skill drifts ~3 cm/s: placed afresh)
    for r in F.TEAM_ROBOTS["A"][2:]:                   # the line taken off: illegal formation
        w3.place(r, los3 - 3.0, 4.0 + w3.rob[r].idx * 0.6 - 8.0, 0.0)
    _steps(w3, 60)
    w3._snap("A1", 2)
    assert any(e["ev"] == "foul" and e["why"] == "illegal_formation" for e in w3.events)
    w4 = F.World(seed=8)
    _steps(w4, int(AR.READY_LONG_S / FC.CONTROL_DT) + 2)
    w4.formation()
    for r in ("A3", "A4"):                              # two robots walking forward: false start
        w4._set_prog(r, {"type": "walk", "v": [0.5, 0.0, 0.0]})
    _steps(w4, 30)
    w4._snap("A1", 2)
    assert any(e["ev"] == "foul" and e["why"] == "false_start" for e in w4.events)


def test_fallen_beyond_the_line_is_not_offside():
    """AF-D17 / E22 (amfootball-4, rehearsal 2): a robot down (or getting up) at the snap is never offside, whichever
    side it is on; one down in the neutral zone or beyond its side is taken to its team area for the down the snap
    starts (back on at the next snap); one down on its own side stays; an upright robot there is still offside"""
    def ready(seed):
        w = F.World(seed=seed)
        _steps(w, int(AR.READY_LONG_S / FC.CONTROL_DT) + 2)
        assert w.state == "ready" and w.offense == "A"
        w.formation()
        _steps(w, 60)
        return w, w.los_world()
    w, los = ready(8)
    w.place("B1", los - 0.1, 1.0, math.pi)              # a defender in the neutral zone ...
    w.place("B5", los - 1.5, -2.0, math.pi)             # ... and one in the offence's backfield
    w.fallen["B1"] = w.fallen["B5"] = w.k               # both down (as _fall_step marks a fall)
    w.fallen["B2"] = w.k                                # a defender down on its own side
    w._snap("A1", 2)
    assert not any(e["ev"] == "foul" for e in w.events)
    assert w.state == "play" and any(e["ev"] == "snap" for e in w.events)
    off = [e for e in w.events if e["ev"] == "injured"]
    assert sorted(e["robot"] for e in off) == ["B1", "B5"] and all(e["why"] == "down_beyond_line" for e in off)
    for r in ("B1", "B5"):                               # in the team area, sitting out this down
        assert w.injured[r] is not None and w.injured[r]["served"] and w.fallen[r] is None
        assert abs(abs(float(w.rob[r].xy(w.d)[1])) - F.BENCH_Y) < 1e-6
    assert w.injured["B2"] is None and w.fallen["B2"] is not None    # its own side: stays (and gets up itself)
    w._enter_dead("test")                               # the next snap brings them back on
    w.state, w.ready_k0 = "ready", w.k
    w.formation()
    w.fallen["B2"] = None
    _steps(w, 60)
    w.state = "ready"
    w._snap("A1", 2)
    assert w.state == "play" and w.injured["B1"] is None and w.injured["B5"] is None
    w2, los2 = ready(8)                                 # the offence's own robot down beyond the line: no foul either
    w2.place("A6", los2 + 0.6, 2.5, 0.0)
    w2.fallen["A6"] = w2.k
    w2._snap("A1", 2)
    assert w2.state == "play" and not any(e["ev"] == "foul" for e in w2.events)
    assert w2.injured["A6"] is not None
    w3, los3 = ready(8)                                 # upright in the neutral zone: offside as before
    w3.place("B1", los3 - 0.1, 1.0, math.pi)
    w3._snap("A1", 2)
    assert w3.state != "play" and any(e["ev"] == "foul" and e["why"] == "offside" and e["team"] == "B"
                                      for e in w3.events)


def test_live_foul_gives_the_better_result():
    """AF-D5: a defensive foul during the play is flagged; the play goes on and the offence gets the better of the
    play's result and the penalty (a touchdown stands; a loss becomes the penalty)."""
    w = F.World(seed=9)
    _clear(w, ("A2", "B1"))
    w.place("A2", FC.HALF_L + 0.6, 0.0, 0.0)
    _play_state(w, "A2", "A", 10.0)
    w._flag("B", "pass_interference", "B1", "A2")
    _ref(w, 1)
    assert w.score["A"] == 6                             # declined: the touchdown stands
    w2 = F.World(seed=9)
    _clear(w2, ("A2", "B1"))
    _play_state(w2, "A2", "A", -2.0)
    w2.place("A2", w2.los_world() - 1.5, 0.0, 0.0)
    _play_state(w2, "A2", "A", -2.0)
    w2._flag("B", "pass_interference", "B1", "A2")
    _ref(w2, 1, ground_bad={"A2"})                     # a loss of 1.5 m: the 10 yd penalty and a first down instead
    assert w2.down == 1 and abs(w2.los - (-2.0 + FC.PEN10)) < 1e-6
    assert any(e["ev"] == "foul_settled" and e["accepted"] for e in w2.events)


def test_late_hit_is_a_dead_ball_foul():
    """the late hit stays a game-order rule (amfootball-2): a NEW contact after the whistle, begun by an upright robot
    ramming an opponent it was not touching at the dead moment, that knocks it down is flagged, 15 yd from the next
    spot (the ball still rolling out of play)"""
    w = F.World(seed=10)
    _clear(w, ("A2", "B1"))
    _play_state(w, "A2", "A", -2.0)
    _ref(w, 1, ground_bad={"A2"})
    los = w.los
    assert w.state == "dead"
    w.place("B1", w.rob["A2"].xy(w.d)[0] + 0.5, 0.0, math.pi)
    w.d.qvel[w.rob["B1"].rv] = -1.5                     # B1 runs into A2 after the whistle
    _ref(w, int(FC.LATE_S / FC.CONTROL_DT) + 2)
    imp = FC.LATE_NS / 10 + 1.0                         # 12 steps of this exceed LATE_NS
    _ref(w, 12, opp_imp=lambda: {("A2", "B1"): imp}, touch=lambda: {"A2": {"B1"}, "B1": {"A2"}})
    assert not any(e["ev"] == "foul" for e in w.events)  # nobody down yet
    w.fallen["A2"] = w.k                                # A2 knocked down
    _ref(w, 1)
    fl = [e for e in w.events if e["ev"] == "foul" and e["why"] == "late_hit"]
    assert fl and fl[-1]["robot"] == "B1" and fl[-1]["enforced"]
    assert abs(w.los - (los + FC.PEN15)) < 1e-6 and w.down == 1


def test_late_hit_ignores_piles_and_brushes():
    """amfootball-2: contact that continues from the play (a pile, robots pressing while lining up) is never a late
    hit, whatever its impulse; nor a new contact below LATE_NS (a brush), nor one that knocks nobody down, nor one with
    a robot already down"""
    big = FC.LATE_NS                                    # per step: 25 x the floor
    w = F.World(seed=10)
    _clear(w, ("A2", "B1"))
    _play_state(w, "A2", "A", -2.0)
    w.place("B1", w.rob["A2"].xy(w.d)[0] + 0.5, 0.0, math.pi)
    w.d.qvel[w.rob["B1"].rv] = -1.5
    con = dict(opp_imp=lambda: {("A2", "B1"): big}, touch=lambda: {"A2": {"B1"}, "B1": {"A2"}})
    _ref(w, 1, ground_bad={"A2"}, **con)                # B1 on the runner as the ball becomes dead
    assert w.state == "dead"
    _ref(w, int(AR.LATE_WIN_S / FC.CONTROL_DT), **con)
    assert not any(e["ev"] == "foul" for e in w.events)
    w = F.World(seed=10)
    _clear(w, ("A2", "B1"))
    _play_state(w, "A2", "A", -2.0)
    _ref(w, 1, ground_bad={"A2"})
    w.place("B1", w.rob["A2"].xy(w.d)[0] + 0.5, 0.0, math.pi)
    w.d.qvel[w.rob["B1"].rv] = -1.5
    _ref(w, int(FC.LATE_S / FC.CONTROL_DT) + 2)
    small = 0.9 * FC.LATE_NS / int(round(FC.CONTACT_WINDOW_S / FC.CONTROL_DT))
    _ref(w, int(round(1.0 / FC.CONTROL_DT)), opp_imp=lambda: {("A2", "B1"): small},
         touch=lambda: {"A2": {"B1"}, "B1": {"A2"}})    # below the floor over its first 0.5 s, then the window closes
    w.fallen["A2"] = w.k
    _ref(w, 1)
    assert not any(e["ev"] == "foul" for e in w.events)
    for down in (False, True):                          # a hard new contact: nobody knocked down / on a robot down
        w = F.World(seed=10)
        _clear(w, ("A2", "B1"))
        _play_state(w, "A2", "A", -2.0)
        _ref(w, 1, ground_bad={"A2"})
        w.place("B1", w.rob["A2"].xy(w.d)[0] + 0.5, 0.0, math.pi)
        w.d.qvel[w.rob["B1"].rv] = -1.5
        w._standing = lambda r: False
        if down:
            w.fallen["A2"] = w.k
        _ref(w, int(FC.LATE_S / FC.CONTROL_DT) + 2)
        _ref(w, int(round(FC.LATE_FALL_S / FC.CONTROL_DT)) + 2, opp_imp=lambda: {("A2", "B1"): big},
             touch=lambda: {"A2": {"B1"}, "B1": {"A2"}})
        if not down:
            w.fallen["A2"] = w.k                        # down only after LATE_FALL_S: not this contact's doing
        _ref(w, 1)
        assert not any(e["ev"] == "foul" for e in w.events), down


def test_late_tackle_after_the_whistle_is_flagged():
    """the late hit by the platform's tackle skill (real physics): after the whistle B1 tackles the runner A2 from
    0.8 m (the new contact begins 0.76 s after the dead ball, 74 N s over its first 0.5 s, A2 down 1.36 s later):
    flagged against B1, 15 yd"""
    w = F.World(seed=31)
    _clear(w, ("A2", "B1"))
    _play_state(w, "A2", "A", -2.0)
    los = w.los_world()
    w.place("A2", los + 1.0, 0.0, 0.0)
    _play_state(w, "A2", "A", -2.0)
    w.place("B1", los + 1.8, 0.0, math.pi)
    _steps(w, 10)
    w._end(w._spot_result("A2", float(F.to_team("A", w.ball_pos()[:2])[0]), "down"))
    los0 = w.los
    for _ in range(int(round(3.0 / FC.CONTROL_DT))):
        if w.fallen["B1"] is None:
            w._set_prog("B1", {"type": "tackle", "to": [float(x) for x in F.to_team("B", w.rob["A2"].xy(w.d))],
                               "tv": [0.0, 0.0]})
        _steps(w, 1)
    fl = [e for e in w.events if e["ev"] == "foul" and e["why"] == "late_hit"]
    assert fl and fl[0]["robot"] == "B1" and fl[0]["enforced"], w.late_new
    assert abs(w.los - (los0 + FC.PEN15)) < 1e-6


def test_ball_spin_is_held():
    """AF-D15: the football tumbling end over end at 166 rad/s (it diverged under implicitfast at 5 ms and reset an
    L3 v L3 world) is held to BALL_W_MAX in flight, loose and rolling dead; nothing diverges (no robot moves)"""
    import mujoco
    for state in ("air", "loose", "dead"):
        w = F.World(seed=19)
        _clear(w, ("A2",))
        _play_state(w, "A2", "A", -2.0)
        w.place("A2", w.los_world() - 1.0, 0.0, 0.0)
        _play_state(w, "A2", "A", -2.0)
        w._release("A2", np.array([4.5, 1.8, 5.0]))
        if state == "loose":
            w._make_loose("A2", "A", w.los)
        elif state == "dead":
            w._end(dict(why="incomplete", team="A", x=w.los, incomplete=True))
        w.d.qvel[w._bv + 3:w._bv + 6] = [-166.0, 0.01, 0.01]
        xy0 = {r: w.rob[r].xy(w.d).copy() for r in F.ROBOTS if r != "A2"}
        top = 0.0
        for _ in range(int(round(1.6 / FC.CONTROL_DT))):
            _steps(w, 1)
            top = max(top, float(np.linalg.norm(w.d.qvel[w._bv + 3:w._bv + 6])))
        assert top < 1.5 * FC.BALL_W_MAX, (state, top)
        assert w.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0, state
        assert all(np.allclose(w.rob[r].xy(w.d), p, atol=0.3) for r, p in xy0.items()), state   # (a reset: ~30 m)


def test_no_safety_fouls_in_play():
    """amfootball-2: robots run no injury risk: a hit on the head, on a downed robot or on the passer during the play is
    no foul (head contact, unnecessary roughness and roughing the passer are not called)"""
    assert not {"head_contact", "roughing_passer", "unnecessary_roughness"} & set(AR.FOULS)
    assert not hasattr(FC, "HEAD_NS")
    w = F.World(seed=14)
    _clear(w, ("A2", "A3", "B1", "B2"))
    _play_state(w, "A2", "A", -2.0)
    los = w.los_world()
    w.place("A2", los - 1.0, 0.0, 0.0)
    _play_state(w, "A2", "A", -2.0)
    w.place("B1", los - 0.6, 0.0, math.pi)
    w.place("A3", los + 1.0, 2.0, 0.0)
    w.place("B2", los + 1.4, 2.0, math.pi)
    w.fallen["A3"] = w.k                               # A3 down in play, B2 running into it
    w._standing = lambda r: False
    w.d.qvel[w.rob["B1"].rv] = -1.5                     # B1 runs into the quarterback's head
    w.d.qvel[w.rob["B2"].rv] = -1.5
    big = 100.0                                         # 25 steps: 2500 N s on the head, far beyond any old threshold
    _ref(w, 25, opp_imp=lambda: {("A2", "B1"): big, ("A3", "B2"): big}, head_imp=lambda: {("A2", "B1"): big},
         touch=lambda: {"A2": {"B1"}, "B1": {"A2"}, "A3": {"B2"}, "B2": {"A3"}})
    assert w.state == "play" and not w.flags and not any(e["ev"] == "foul" for e in w.events)


def _pass_scene(seed, tg_xy, tg_v, d_xy, d_v):
    """a forward pass in the air coming down at the target A3's spot (2.5 m beyond the line), defender B1 near it
    (offence frame = world for team A); robots' velocities set (no physics in _ref)"""
    w = F.World(seed=seed)
    _clear(w, ("A2", "A3", "B1"))
    _play_state(w, "A2", "A", -2.0)
    los = w.los_world()
    w.place("A2", los - 1.5, 0.0, 0.0)
    _play_state(w, "A2", "A", -2.0)
    w.place("A3", los + tg_xy[0], tg_xy[1], 0.0)
    w.place("B1", los + d_xy[0], d_xy[1], math.pi)
    P = np.array([los + 2.5, 0.0])
    w._release("A2", np.array([3.0, 0.0, 1.0]))
    assert w.ball_state == "air" and w.air["forward"]
    w.d.qpos[w._bq:w._bq + 3] = [P[0], P[1], FC.CATCH_Z - 0.01]   # (the scene's pass: coming straight down at P)
    w.d.qvel[w._bv:w._bv + 3] = [0.0, 0.0, -0.1]
    w.play["target"] = "A3"
    for r, v in (("A3", tg_v), ("B1", d_v)):
        w.d.qvel[w.rob[r].rv:w.rob[r].rv + 2] = v
    return w


def test_pass_interference_real_rule():
    """amfootball-2 (NFL 8-5): pass interference from the release until a robot touches the ball, only by the robot
    that moved into the other while not playing the ball (it is farther from where the pass comes down than the
    opponent, or does not go for it), the defence's only on a pass not completed: a defender playing the ball side by
    side with the receiver is no foul; a defender running into a receiver who has position, on an incomplete pass, is
    (10 yd beyond the line at the spot, a first down); the same contact on a completed pass is no foul"""
    n = int(round(0.5 / FC.CONTROL_DT))
    imp = FC.PI_NS / n * 1.2
    con = dict(opp_imp=lambda: {("A3", "B1"): imp}, touch=lambda: {"A3": {"B1"}, "B1": {"A3"}})
    # both going for the ball side by side, B1 drifting into A3: no foul
    w = _pass_scene(15, (1.5, -0.2), (0.5, 0.05), (1.5, 0.25), (0.5, -0.15))
    assert w._mover("A3", "B1") == "B1"
    _ref(w, n + 2, **con)
    assert w.ball_state == "air" and not w.play.get("dpi")
    _ref(w, 1, ball_floor=True)
    assert w.state == "dead" and not any(e["ev"] == "foul" for e in w.events)
    # A3 waiting at the ball, B1 running into it from the side (not playing the ball): incomplete = the foul
    w = _pass_scene(16, (2.35, 0.0), (0.0, 0.0), (2.35, 0.45), (0.0, -0.8))
    los0 = w.los
    _ref(w, n + 2, **con)
    assert [f[2] for f in w.play.get("dpi", [])] == ["B1"]
    _ref(w, 1, ball_floor=True)
    fl = [e for e in w.events if e["ev"] == "foul" and e["why"] == "pass_interference"]
    assert fl and fl[0]["team"] == "B" and fl[0]["robot"] == "B1"
    assert w.down == 1 and abs(w.los - (los0 + 2.35)) < 0.05
    # the same contact, the pass completed: no foul
    w = _pass_scene(17, (2.35, 0.0), (0.0, 0.0), (2.35, 0.45), (0.0, -0.8))
    _ref(w, n + 2, **con)
    w._catch = lambda a: "A3"
    _ref(w, 1)
    assert w.ball_state == "held" and w.holder == "A3"
    _ref(w, 1, ground_bad={"A3"})
    assert w.state == "dead" and not any(e["ev"] == "foul" for e in w.events)
    # the ball touched first (here by the defender): from then on no pass interference
    w = _pass_scene(18, (2.35, 0.0), (0.0, 0.0), (2.35, 0.45), (0.0, -0.8))
    _ref(w, 1, ball_touch={"B1"})
    _ref(w, n + 2, **con)
    _ref(w, 1, ball_floor=True)
    assert not any(e["ev"] == "foul" for e in w.events)


def test_dead_ball_rolls_out_of_play_then_spotted():
    """amfootball-2 (AF-D4): a ball dead out of a play keeps its physics DEAD_ROLL_S, out of play (it touches no robot:
    it passes through a robot in its way), then it is spotted at the scrimmage line; the next snap's timing counts
    from the dead moment (SPOT_S); the lateral spot is where the ball died, clamped to the hash marks"""
    w = F.World(seed=19)
    _clear(w, ("A2", "B1"))
    _play_state(w, "A2", "A", -2.0)
    los = w.los_world()
    w.place("A2", los + 1.0, 2.5, 0.0)                  # outside the hash marks
    _play_state(w, "A2", "A", -2.0)
    w.place("B1", los + 1.8, 2.5, math.pi)
    _steps(w, 5)
    w._end(w._spot_result("A2", float(F.to_team("A", w.ball_pos()[:2])[0]), "down"))
    k0 = w.k
    assert w.state == "dead" and w.roll_k == k0 + int(round(FC.DEAD_ROLL_S / FC.CONTROL_DT))
    assert w.ready_k == k0 + int(round(AR.SPOT_S / FC.CONTROL_DT))
    assert w.m.geom_conaffinity[w._bg] == 1             # the turf only
    b0 = w.ball_pos()
    w.d.qvel[w._bv:w._bv + 3] = [2.5, 0.0, 0.0]         # the dead ball sent at B1 (0.8 m ahead)
    _steps(w, 25)
    b1 = w.ball_pos()
    assert b1[0] > float(w.rob["B1"].xy(w.d)[0]) + 0.2, (b0, b1)   # through B1, untouched
    assert not np.allclose(b1[:2], w.ball_spot)
    spot = (w.los_world(), FC.HASH_Y)
    assert np.allclose(w.ball_spot, spot)
    _steps(w, w.roll_k - w.k)
    assert w.roll_k is None and np.allclose(w.ball_pos()[:2], spot, atol=1e-9)
    _steps(w, w.ready_k - w.k)
    assert w.state == "ready" and w.k == k0 + int(round(AR.SPOT_S / FC.CONTROL_DT))


def test_dead_ball_lateral_spot():
    """AF-D4: between the hash marks the ball is spotted where it died; outside them (or out of bounds) on the nearer
    hash mark; an incomplete pass returns to the previous spot"""
    for y in (0.5, -3.0, FC.HALF_W + 0.3):              # between the marks, outside them, out of bounds
        w = F.World(seed=20)
        _clear(w, ("A2",))
        _play_state(w, "A2", "A", -2.0)
        w.place("A2", w.los_world() + 1.0, y, 0.0)
        _play_state(w, "A2", "A", -2.0)
        by = float(w.ball_pos()[1])                     # the ball in the right hand, ~0.23 m right of the trunk
        want = by if abs(by) <= FC.HASH_Y else math.copysign(FC.HASH_Y, by)
        _ref(w, 1, ground_bad={"A2"})
        assert w.state == "dead" and abs(w.spot_y - want) < 1e-9, (y, w.spot_y, by)
        _ref(w, int(round(FC.DEAD_ROLL_S / FC.CONTROL_DT)))
        assert np.allclose(w.ball_pos()[:2], (w.los_world(), w.spot_y))
    w = F.World(seed=21)
    _clear(w, ("A2", "A3"))
    w.spot_y = 0.7                                      # the previous spot
    _play_state(w, "A2", "A", -2.0)
    w.place("A2", w.los_world() - 1.0, 2.0, 0.0)
    _play_state(w, "A2", "A", -2.0)
    w._release("A2", np.array([3.0, 1.0, 1.0]))
    _ref(w, 1, ball_floor=True)
    assert w.state == "dead" and any(e["ev"] == "incomplete" for e in w.events) and abs(w.spot_y - 0.7) < 1e-9
    _ref(w, int(round(FC.DEAD_ROLL_S / FC.CONTROL_DT)))
    assert np.allclose(w.ball_pos()[:2], (w.los_world(), 0.7))
    w.formation()                                       # the formation stands at the lateral spot
    assert abs(float(w.rob["A1"].xy(w.d)[1]) - 0.7) < 1e-6


def test_refusal_to_play_forfeits():
    """AF-D16 / E21: an offence that never snaps commits a delay of game every play clock; REFUSAL_DELAYS of them in a
    row are a refusal to play: the match ends and that team loses by FORFEIT_MARGIN ([score] forfeit); a snap resets
    the count (a delay before it no longer counts)"""
    import tomllib
    decl = tomllib.loads((HERE / "sport.toml").read_text())
    assert -float(FC.FORFEIT_MARGIN) == float(decl["score"]["forfeit"])
    w = F.World(seed=22)
    w.score["A"] = 3
    for i in range(FC.REFUSAL_DELAYS):
        assert not w.done
        while w.state != "ready":
            _ref(w, 1)
        _ref(w, int(round(FC.PLAY_CLOCK_S / FC.CONTROL_DT)) + 1)     # the play clock runs out: delay of game
        if i == 0:
            off0 = w.offense
    assert w.done and w.end_reason == "refusal_to_play" and w.winner == F.OTHER[off0]
    assert w.score[F.OTHER[off0]] - w.score[off0] == FC.FORFEIT_MARGIN
    assert sum(1 for e in w.events if e["ev"] == "foul" and e["why"] == "delay_of_game") == FC.REFUSAL_DELAYS
    m = SPORT.build(MatchConfig(sport="amfootball", format="duel", seats=("A", "B"), seed=22, first="A",
                                action_level="high"))
    m.w = w
    assert m.phase().state == "finished"
    w2 = F.World(seed=22)                               # a snap in between resets the count
    w2.refusing[w2.offense] = FC.REFUSAL_DELAYS - 1
    while w2.state != "ready":
        _ref(w2, 1)
    w2.formation()
    _steps(w2, 60)
    w2._snap("A1" if w2.offense == "A" else "B1", 2)
    assert w2.state == "play" and w2.refusing[w2.offense] == 0


def test_unpile_lifts_robots_in_a_pile():
    w = F.World(seed=11)
    _clear(w, ("A2", "B1", "B2"))
    _play_state(w, "A2", "A", -2.0)
    _ref(w, 1, ground_bad={"A2"})
    for r in ("B1", "B2"):
        w.fallen[r] = w.k
    w._standing = lambda r: False                       # no physics in this scene: they stay down
    _ref(w, int(FC.UNPILE_S / FC.CONTROL_DT) + 1, touch_any=lambda: {"B1": {"B2"}, "B2": {"B1"}})
    ev = [e for e in w.events if e["ev"] == "unpile"]
    assert ev and set(ev[-1]["robots"]) == {"B1", "B2"}
    assert w.fallen["B1"] is None and w.fallen["B2"] is None and w.stats["B1"]["injured"] == 0
    d = float(np.hypot(*(w.rob["B1"].xy(w.d) - w.rob["B2"].xy(w.d))))
    assert d >= 2 * F.ROBOT_R + FC.UNPILE_GAP - 1e-6


def test_safety_and_play_time_bound():
    w = F.World(seed=12)
    _clear(w, ("A2",))
    w.place("A2", -FC.HALF_L - 0.8, 0.0, 0.0)
    _play_state(w, "A2", "A", -FC.HALF_L + 0.5)
    _ref(w, 1, ground_bad={"A2"})                       # down in its own end zone: a safety, B receives
    assert w.score["B"] == 2 and w.offense == "B" and abs(w.los - FC.KICKOFF_START) < 1e-9
    w2 = F.World(seed=12)
    _clear(w2, ("A2",))
    _play_state(w2, "A2", "A", -2.0)
    _ref(w2, int(AR.PLAY_MAX_S / FC.CONTROL_DT) + 1)    # nobody tackles: the play ends by its bound
    assert w2.state == "dead" and any(e["ev"] == "play_time" for e in w2.events)


def test_exploit_stub_match_plays_and_replays():
    """A scripted 8 v 8 match plays real downs (a snap, the play ends) and replays bit-exactly from its logged acts."""
    w = F.World(seed=3, scripted={"A": 2, "B": 2})
    for _ in range(3000):
        if w.stopped:
            w.resume()
        w.advance()
    evs = [e["ev"] for e in w.events]
    assert evs.count("snap") >= 1, evs
    ends = {"tackle", "dead", "touchdown", "incomplete", "recovery", "interception", "play_time", "safety", "foul"}
    assert ends & set(evs[evs.index("snap"):]), evs
    w2 = F.World(seed=3, scripted={"A": 2, "B": 2})
    for _ in range(3000):
        if w2.stopped:
            w2.resume()
        w2.advance()
    assert w.state_sha() == w2.state_sha()



def test_encroachment_needs_the_neutral_zone():
    """AF-D5: contact before the snap is a foul only by a robot in the neutral zone (or beyond), in the last second
    before the snap (judged at the snap: walking back after a play is not); lining-up bumps on the own side are not"""
    for x_off, foul in ((1.2, False), (0.1, True)):
        w = F.World(seed=13)
        _clear(w, ("A3", "B1"))
        _steps(w, int(AR.READY_LONG_S / FC.CONTROL_DT) + 2)
        assert w.state == "ready"
        los = w.los_world()
        w.place("B1", los + x_off, 0.0, math.pi)
        w.place("A3", los - 0.4, 0.0, 0.0)
        w.d.qvel[w.rob["B1"].rv] = -1.0                 # B1 moves toward the offence
        n0 = len(w.events)
        _ref(w, 30, opp_imp=lambda: {("A3", "B1"): 1.0}, touch=lambda: {"A3": {"B1"}, "B1": {"A3"}})
        assert not any(e["ev"] == "foul" for e in w.events[n0:])        # judged at the snap
        w.formation()
        w._snap("A1", 2)
        got = any(e["ev"] == "foul" and e["why"] == "encroachment" for e in w.events[n0:])
        assert got == foul, (x_off, w.events[n0:])
