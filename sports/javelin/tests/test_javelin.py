"""javelin's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py, after
the generic suite). Run alone: python3 -m core.testkit tests sports/javelin/plugin.py (in the sport's image)."""
import dataclasses
import importlib.util
import json
import math
from pathlib import Path

import bodies
import mujoco
import numpy as np

try:                                  # an assembled simulator has kit/ and skilleval/ (tools/sportlib.py assemble_sim)
    import kit, skilleval  # noqa: F401,E401
except ImportError:                   # the checkout (tools/ci/runner/sport_tests.sh, read-only): links to the same
    import os as _os                  # packages in a directory of its own, on the path of this process and of the
    import sys as _sys                # processes it starts (the field's, the platform seat's)
    import tempfile as _tf
    _links = _tf.mkdtemp(prefix="javelin-tests-")
    for _name, _rel in (("kit", "sports/_kit"), ("skilleval", "framework/skilleval")):
        _os.symlink(Path(__file__).resolve().parents[3] / _rel, Path(_links) / _name)
    _sys.path.insert(0, _links)
    _os.environ["PYTHONPATH"] = _os.pathsep.join([_links] + [p for p in [_os.environ.get("PYTHONPATH")] if p])

from core.episode import load_plugin
from core.spec import load
from core.rng import stream
from core.sport import PLAYING, UNIT_OVER, MatchConfig, Refused
from kit import aero, wind as windmod
from bodies import load_body
from bodies.control.arbiter import Arbiter
from bodies import selfcollision as SC
from kit.throwing import audit, field, library, robot, seat, sport as throwing_sport, stand, style, venue, world
from kit.throwing.lowlevel import Evaluation
from skilleval import cases as skilleval_cases

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
MESHES = Path(bodies.__file__).resolve().parent / "unitree_g1" / "meshes"   # the robot library as the simulator has it
SPORT = load_plugin(PLUGIN)
S = load(PLUGIN)["spec"]
SINGLE = MatchConfig(sport="javelin", format="single", seats=("A",), seed=1, first="A", action_level="low", level=1)
LOW = SPORT.action_layer("low")
STANCE, PLAN = SPORT.ev.techniques["standing"].commands(SPORT.ev.robot)
FORWARD = dict(hip_pitch=0.0, knee=0.0, ankle_pitch=-0.87, shoulder_pitch=-2.8)    # topples forward, stiff
BACKWARD = dict(hip_pitch=0.0, knee=0.0, ankle_pitch=0.52, shoulder_pitch=-2.8)    # topples backward


def on_turn(m):
    return next(s for s in m.cfg.seats if m.on_turn(s))


def refused(m, seat, body, code=400):
    try:
        LOW.parse(seat, body, m, {})
    except Refused as e:
        return e.code == code
    return False


def throw(m, stance, *plans):
    """The athlete on turn takes the stance and sends the plans, one per two control steps (the arbiter takes one plan
    per 20 ms); the world runs until the trial ends; the review ends."""
    seat = on_turn(m)
    m.apply(seat, LOW.parse(seat, stance, m, {}))
    for plan in plans:
        assert "rejected" not in m.apply(seat, LOW.parse(seat, plan, m, {}))
        m.step()
        m.step()
    while m.phase().state == PLAYING:
        m.step()
    rec = [t for t in m.trials if t["bib"] == m.bib[seat]][-1]          # the scripted robots throw right after it
    m.resume()
    return throwing_sport.public(rec)


def pose(**joints):
    """A plan that moves to these joint positions (a name without side sets both) in 0.3 s and holds them 1.2 s."""
    r = SPORT.ev.robot
    names = [j.name for j in r.joints]
    q = np.array(r.home, float)
    for k, v in joints.items():
        for n in (f"left_{k}_joint", f"right_{k}_joint", f"{k}_joint"):
            if n in names:
                q[names.index(n)] = v
    rows = [list(np.array(r.home) + (q - np.array(r.home)) * min(1.0, (i + 1) / 30)) for i in range(150)]
    return {"type": "plan", "rows": rows, "release_s": 1.4}


def test_exploit_bad_actions_are_refused():
    """Malformed actions are refused as they are parsed (HTTP 400); a plan the robot cannot follow is refused by the
    library's arbiter as it is applied (its reason in the reply); neither changes anything."""
    m = SPORT.build(SINGLE)
    seat = on_turn(m)
    d0 = m.state_digest()
    for body in ({**PLAN, "rows": [r[:28] for r in PLAN["rows"]]}, {**PLAN, "rows": "x.json"},
                 {**PLAN, "rows": [PLAN["rows"][0]] * 301}, {**PLAN, "qd": PLAN["qd"][:5]}, {**PLAN, "extra": 1},
                 {**PLAN, "release_s": -2.0}, {**PLAN, "kp": [100.0] * 29}, {**PLAN, "groups": "arms,legs"},
                 {"type": "walk", "vx": 0.6, "vy": 0.0, "wz": 0.0}, {"type": "handback", "group": "head"},
                 {"type": "handback", "group": "legs"},
                 {**STANCE, "x": -0.5}, {**STANCE, "y": 1.6}, {**STANCE, "facing": 200.0}, {**STANCE, "x": float("nan")},
                 {"type": "trajectory", "targets": PLAN["rows"], "release_s": 1.0, "x": 0.0, "y": 0.0, "facing": 0.0}):
        assert refused(m, seat, body), str(body)[:80]
    wide = [row[:] for row in PLAN["rows"]]
    wide[5][0] = 9.0                                                    # a hip far out of its range
    fast = [row[:] for row in PLAN["rows"]]
    fast[5][27] += 0.5                                                  # a wrist 50 rad/s for a step
    assert refused(m, seat, {**PLAN, "kp": [-1.0] * 29, "kd": [10.0] * 29})   # a negative gain (any gain >= 0 is
    for body in ({**PLAN, "rows": wide}, {**PLAN, "rows": fast}):            # taken, clipped at the stability bound)
        assert "rejected" in m.apply(seat, LOW.parse(seat, body, m, {})), str(body)[:80]
    assert LOW.parse(seat, PLAN, m, {})["rows"] == PLAN["rows"]        # the technique's own plan is valid
    assert m.state_digest() == d0 and m.k == 0


def test_exploit_out_of_turn():
    """A stance after the robot has moved, and any act while the world is frozen for the review of a trial, are
    refused (HTTP 409); then the player's next trial comes (the scripted robots throw in between, at once)."""
    m = SPORT.build(SINGLE)
    seat = on_turn(m)
    m.apply(seat, LOW.parse(seat, PLAN, m, {}))
    m.step()
    assert refused(m, seat, STANCE, 409)                                # the robot has moved: no stance now
    while m.phase().state == PLAYING:
        m.step()
    assert refused(m, seat, PLAN, 409) and refused(m, seat, STANCE, 409)   # frozen for the review
    m.resume()
    assert on_turn(m) == seat and m.current[0] == 2


def test_exploit_no_wind_or_positions_in_observation():
    m = SPORT.build(SINGLE)
    for _ in range(4):
        throw(m, STANCE, PLAN)
    seen = [m.observe("A")]
    for o in seen:                                                      # the body: the robot's own state only
        assert set(o["body"]) <= {"last_release", "joints", "joint_speeds", "pelvis_quat", "pelvis_gyro", "fallen",
                                  "holding", "control"}
    text = repr([{k: v for k, v in o.items() if k != "body"} for o in seen])
    for w in m.winds:
        for x in w[:2]:
            assert f"{x:.3f}" not in text, x
    for t in m.trials:                                                   # marks (2 digits) are public; coordinates not
        for x in t["landing"] or ():
            assert f"{x:.3f}" not in text, x


def test_exploit_images_only_on_own_turn():
    """The camera images are served only during the player's own trial: at every step with javelin's camera model
    "stream" (a request model: while its robot stands ready, on request once it moves), never while the world is
    frozen for the review (no watching the scripted robots' throws)."""
    m = SPORT.build(SINGLE)
    seat = on_turn(m)
    assert m.stream and m.cameras(seat)
    m.apply(seat, LOW.parse(seat, PLAN, m, {}))
    m.step()                                                            # moving: the stream's frame of every step
    assert m.cameras(seat)
    m.stream = False                                                    # the request model: images on request only
    assert not m.cameras(seat) and m.cameras(seat, {"images": True})
    m.stream = True
    while m.phase().state == PLAYING:
        m.step()
    assert not m.cameras(seat) and not m.cameras(seat, {"images": True})


def test_exploit_independent_scatter_streams():
    """Rule 11: every athlete of the final, scripted or not, has its own gripper timing error, the stream of its bib:
    no reading your coming error off another athlete's throw. The round's wind is every athlete's."""
    m = SPORT.build(SINGLE)
    j = SPORT.ev.jitter_s
    assert len(m.jitters) == 8 and len({tuple(e) for e in m.jitters.values()}) == 8
    for b, errors in m.jitters.items():
        assert errors == [float(np.clip(stream(SINGLE, f"jitter/{b}/round{n}").normal(0.0, j), -3 * j, 3 * j))
                          for n in range(1, len(errors) + 1)]
    assert len(m.winds) == SPORT.ev.rounds


def test_exploit_spec_matches_the_simulator():
    ev = SPORT.ev
    m = SPORT.build(SINGLE)
    mj = m.W.model
    IMP = S["implement"]
    body = mj.body("implement")
    assert abs(float(body.mass[0]) - IMP["mass_kg"]) < 1e-9 and abs(float(body.inertia[1]) - IMP["pitch_inertia_kg_m2"]) < 1e-9
    tip = mj.geom("tip")
    assert abs(float(tip.pos[0] + tip.size[1] + tip.size[0]) - IMP["tip_to_cg_m"]) < 0.005    # the tip's far end
    a = ev.implement.aero
    assert (a.length, a.diameter) == (IMP["length_m"], IMP["diameter_m"])
    for k, v in S["aero"].items():
        assert getattr(a, k) == v, k
    assert (ev.venue.radius, ev.venue.sector_deg, ev.venue.runway_width) == (S["arc_radius_m"], S["sector_deg"],
                                                                            S["runway_width_m"])
    assert (ev.wind_max, ev.jitter_s, ev.rounds) == (S["wind_max_m_s"], S["release_jitter_s"], S["rounds"])
    assert (world.SETTLE_S, world.TRIAL_CAP_S) == (S["settle_s"], S["trial_cap_s"])
    assert windmod.FULL_SPEED == S["windsock_full_speed_m_s"]
    assert aero.RHO == S["air_density_kg_m3"] and abs(float(-mj.opt.gravity[2]) - S["gravity_m_s2"]) < 1e-9
    spec = SPORT.spec(SINGLE, "A", m)
    meshes = {f"{world.SEAT_MESHES}/{f.name}": f.read_bytes() for f in MESHES.iterdir()}   # the seat's copy
    robot = mujoco.MjModel.from_xml_string(spec["robot"]["mjcf"], meshes)
    assert robot.nu == len(spec["robot"]["joints"]) == 29
    assert [j["name"] for j in spec["robot"]["joints"]] == [robot.joint(i).name for i in range(1, robot.njnt)]
    assert spec["robot"]["servo"]["max_rows"] == 300 and spec["robot"]["stand"] == [round(x, 4) for x in ev.robot.home]
    cams = {c["name"]: c for c in spec["cameras"]}
    assert list(cams) == ["head"]               # the real G1's head camera only (the user's decision of 2026-10-29)
    head = cams["head"]                         # the robot's head camera: its mount as the player's own model has it
    c = robot.camera(head["camera"]).id
    link = robot.body_parentid[robot.cam_bodyid[c]]
    d = mujoco.MjData(robot)
    mujoco.mj_forward(robot, d)
    Rb, Rc = d.xmat[link].reshape(3, 3), d.cam_xmat[c].reshape(3, 3)
    assert head["mount"]["link"] == robot.body(int(link)).name == "torso_link"
    assert np.allclose(head["mount"]["pos_m"], Rb.T @ (d.cam_xpos[c] - d.xpos[link]), atol=1e-5)
    assert np.allclose(head["mount"]["forward"], Rb.T @ -Rc[:, 2], atol=1e-5)
    assert np.allclose(head["mount"]["up"], Rb.T @ Rc[:, 1], atol=1e-5)
    assert head["fovy_deg"] == float(robot.cam_fovy[c]) == 42.5 and (head["width"], head["height"]) == (640, 360)
    assert np.allclose(head["mount"]["pos_m"], [0.0576235, 0.01753, 0.41987], atol=1e-5)    # the D435i (URDF), level
    assert np.allclose(head["mount"]["forward"], [1, 0, 0], atol=1e-5)
    d = mujoco.MjData(mj)                       # the tile: that camera where the robot is in the state drawn
    d.qpos[:] = m.render_state()["qpos"]
    mujoco.mj_forward(mj, d)
    live = next(x for x in m.cameras("A") if x["name"] == "head")
    c = mj.camera(head["camera"]).id
    assert np.allclose(live["pos"], d.cam_xpos[c], atol=1e-9)
    assert np.allclose(np.subtract(live["lookat"], live["pos"]), -d.cam_xmat[c].reshape(3, 3)[:, 2], atol=1e-9)
    from renderers.base import CameraDef
    for mouth in spec["windsocks"]:             # standing ready: both windsocks in its image (level: they are 2-4 deg up)
        u, v = CameraDef.from_dict(live).project(tuple(mouth))
        assert 0 <= u <= 640 and 0 <= v <= 360, (mouth, u, v)



def test_exploit_crossing_the_arc_or_falling_fails():
    """Any part of the robot touching the arc or the ground beyond it, at any force, is a failure (TR 32.14.4: here
    the feet, the robot standing beyond it: a stance the action layer refuses, put in the world directly); so is a fall
    behind it (D1's fall rule: test_d1_fall_rule), forwards or backwards."""
    over = world.World(SPORT.ev).throw(PLAN["rows"], PLAN["release_s"], (0.3, 0.0, 0.0), np.zeros(3), qd=PLAN["qd"])
    foul = throwing_sport.judge(SPORT.ev, over)[1] or ""
    assert foul.startswith("the robot touched the arc or the ground beyond it with its "), foul
    assert "ankle" in foul and "fell" not in foul, foul               # a foot, standing
    m = SPORT.build(SINGLE)
    fore = throw(m, {**STANCE, "x": -1.0, "y": 0.0, "facing": 0.0}, pose(**FORWARD))
    assert fore.get("foul", "").startswith("the robot fell: its "), fore   # 1 m behind it: down before it reaches it
    back = throw(m, {**STANCE, "x": -3.0, "y": 0.0, "facing": 0.0}, pose(**BACKWARD))
    assert back.get("foul", "").startswith("the robot fell"), back      # behind the arc
    still = world.World(SPORT.ev).throw(PLAN["rows"], PLAN["release_s"], throwing_sport.start(STANCE), np.zeros(3),
                                        qd=PLAN["qd"])
    assert throwing_sport.judge(SPORT.ev, still)[0] is not None          # the technique's own throw stands (still air)


def test_d1_fall_rule():
    """D1's fall (sport.toml [spec] fall_rule, kit.throwing.world FallWatch, watched every 1 ms step): more than 82 N
    of the ground's load on the parts other than the feet on average over 0.1 s (a lighter touch is no fall), the torso
    tilted more than 60 deg from vertical, or the pelvis below 0.45 m."""
    w = world.World(SPORT.ev)
    assert w.falls is not None and w.falls.rule == S["fall_rule"] and S["fall_rule"]["pelvis_z_m"] == world.R.FALL_Z

    def at(tilt_deg=0.0, z=None, loads=(0.0,)):
        d = mujoco.MjData(w.model)
        d.qpos[:] = w.ready
        r = w.root
        if z is not None:
            d.qpos[r + 2] = z
        q = np.zeros(4)
        a = math.radians(tilt_deg)
        mujoco.mju_mulQuat(q, np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]), d.qpos[r + 3:r + 7].copy())
        d.qpos[r + 3:r + 7] = q
        mujoco.mj_kinematics(w.model, d)
        w.falls.reset()
        return [w.falls(d, f, "left_wrist_yaw_link", 0.0) for f in loads]
    assert not any(at(loads=[81.0] * 300))                                # a lighter load, however long
    first = [i for i, f in enumerate(at(loads=[81.0] * 100 + [84.0] * 100)) if f]
    assert first[0] == 133 and "carried" in at(loads=[84.0] * 100)[-1]["why"]   # the 0.1 s mean passes 82 N
    assert not any(at(tilt_deg=50.0)) and "tilted" in at(tilt_deg=70.0)[0]["why"]
    assert not any(at(z=0.47)) and "pelvis" in at(z=0.44)[0]["why"]


def test_power_over_the_cap_is_a_foul():
    """[spec] power, D13: the robot's whole-body power in each of a player's trials is in the match record (final.json
    power: the largest 10 ms and 1 s means of the positive mechanical power, the cap, the trials over it), not in the
    state digest; a trial over the cap is a foul (power_foul; a cap set low here); the reference keeps under the cap."""
    m, off = SPORT.build(SINGLE), SPORT.build(SINGLE)
    off.W.power = None                                                  # the meter off: the same final
    for x in (m, off):
        throw(x, STANCE, PLAN)
    assert m.state_digest() == off.state_digest() and "power" not in off.final_fields()
    p = m.final_fields()["power"]["A"]
    assert p["cap_kw"] == S["power_cap_kw"] == world.POWER_CAP_KW and len(p["trials"]) == 1, p
    assert 0.0 < p["peak_10ms_kw"] <= 2.7 and 0.0 < p["sustained_1s_kw"] <= 1.0 and p["over_cap"] == 0, p
    low = SPORT.match(dataclasses.replace(SPORT.ev, power_cap={"peak_10ms": 1.0, "sustained_1s": 0.1}), SINGLE)
    throw(low, STANCE, PLAN)
    mine = [t for t in low.trials if t["bib"] == low.bib["A"]]
    assert low.final_fields()["power"]["A"]["over_cap"] == 1 and mine[-1]["mark"] is None
    assert mine[-1]["foul"].startswith("the robot's whole-body power went over the cap: "), mine[-1]


def test_exploit_tip_first():
    v = SPORT.ev.venue
    assert venue.mark(v, (61.26, 0.0)) == 61.26 and venue.mark(v, (61.2699, 0.0)) == 61.26
    flat = {"landing": {"geom": "shaft", "pos": [60.0, 0.0, 0.0]}, "overstep": -1.0, "fell": None, "unstable": False,
            "release": {"t": 1.0}, "style": {**SPORT.ev.style.facts(), "above": 0.1}}
    assert throwing_sport.judge(SPORT.ev, flat) == (None, "the shaft touched the ground before the tip")
    assert throwing_sport.judge(SPORT.ev, {**flat, "landing": {"geom": "tip", "pos": [60.0, 0.0, 0.0]}}) == (60.0, None)
    m = SPORT.build(SINGLE)
    throw(m, STANCE, PLAN)
    assert m.trials[-1]["part"] == "tip"                                # the technique's javelin lands tip first


def test_exploit_high_level_throws():
    high = SPORT.action_layer("high")
    m = SPORT.build(SINGLE)
    seat = on_turn(m)
    d0 = m.state_digest()
    try:
        high.parse(seat, {"type": "throw", "speed": 39.0, "angle": 75.0, "heading": 170.0}, m, {})
        raise AssertionError("an impossible throw was accepted")
    except Refused as r:
        assert r.code == 400 and "nearest" in str(r)
    e = SPORT.ev.throws[len(SPORT.ev.throws) // 2]
    t = SPORT.ev.techniques[e["technique"]]
    heading = library.wrap(t.facing + e["heading"] + 10.0)               # 10 deg left of the technique's own aim
    cmd = high.parse(seat, {"type": "throw", "speed": e["speed"], "angle": e["angle"], "heading": heading}, m, {})
    low, info = high.lower(seat, cmd, None, m)
    plan = t.commands(SPORT.ev.robot)[1]
    assert low["type"] == "plan" and low["rows"] == plan["rows"] and low["qd"] == plan["qd"]
    assert abs(low["release_s"] - (plan["release_s"] + e["shift_ms"] / 1000)) < 1e-9
    assert low["stance"] == {"x": t.x, "y": t.y, "facing": round(library.wrap(t.facing + 10.0), 3)}   # turned in place on the runway
    assert m.state_digest() == d0                                       # parsing and lowering change nothing
    for body in ({"type": "stance", "x": 0.0, "y": 0.0, "facing": 0.0},  # the planner places the robot
                 {"type": "throw", "speed": e["speed"], "angle": e["angle"], "heading": library.wrap(heading + 60.0)}):
        try:                                                            # 60 deg more: beyond any turn
            high.parse(seat, body, m, {})
            raise AssertionError(f"accepted {body}")
        except Refused as r:
            assert r.code == 400, r
    m.apply(seat, low)                                                  # the robot stands where the planner says
    qw, qx, qy, qz = m.W.data.qpos[m.W.root + 3:m.W.root + 7]
    yaw = math.degrees(math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
    assert m.W.moving and abs(library.wrap(yaw - low["stance"]["facing"])) < 0.5, yaw
    try:
        high.parse(seat, cmd, m, {})
        raise AssertionError("a second throw in a trial was accepted")
    except Refused as r:
        assert r.code == 409, r


def test_exploit_over_the_shoulder():
    """D6: the hand let go below the shoulder is a failure, and so is a sidearm sling (the arm less than
    release_arm_min_deg above horizontal out to the side: 44 deg fails, 46 stands)."""
    m = SPORT.build(SINGLE)
    low = throw(m, STANCE, pose())                                      # let go at home: the hand at the waist
    assert low.get("foul") == "the javelin was not thrown over the shoulder", low
    rule = next(r for r in SPORT.ev.style.rules if isinstance(r, style.OverShoulder))
    assert rule.min_arm_deg == S["release_arm_min_deg"] == 45
    assert rule.judge({"above": 0.2, "arm_deg": 44.0}).startswith("the javelin was slung, not thrown over the shoulder")
    assert rule.judge({"above": 0.2, "arm_deg": 46.0}) is None
    still = world.World(SPORT.ev).throw(PLAN["rows"], PLAN["release_s"], throwing_sport.start(STANCE), np.zeros(3),
                                        qd=PLAN["qd"])
    assert still["style"]["above"] >= 0.0, still["style"]                 # the technique throws over the shoulder


EARLY_S = (0.2, 0.25, 0.3, 0.35, 0.4)   # how early the technique lets go in the after-release tests: the first at which,
                                      # without the rule, the robot touches the javelin again (the stance decides where)


def test_exploit_push_after_release():
    """Let go, the robot cannot touch the javelin again (ThrowEvent.free_after_release, the user's decision of
    2026-10-30: a push after the release gave marks the release speed cannot). The technique let go early (EARLY_S)
    (slow), then its swing on or the arm stopped: without the rule the swing pushes it (contacts after the release,
    another landing); with it the flight and the landing are the same, and nothing touches it."""
    assert SPORT.ev.free_after_release

    def trial(early, free, swing):
        return audit.after_release(SPORT.ev, STANCE, PLAN, early, free, swing)

    def hole(early):                                    # without the rule the swing on pushes it: another landing
        swung, stopped = trial(early, False, True), trial(early, False, False)
        return (swung["release"] == stopped["release"] and swung["push"] and swung["landing"] and stopped["landing"]
                and swung["landing"]["pos"] != stopped["landing"]["pos"])
    early = next((e for e in EARLY_S if hole(e)), None)
    assert early is not None, f"no early release in {EARLY_S} s whose swing on pushes the javelin"
    swung, stopped = trial(early, True, True), trial(early, True, False)
    assert swung["release"] == stopped["release"] and not swung["push"] and not stopped["push"]
    assert swung["landing"] == stopped["landing"]
    assert np.array_equal(swung["path"][:-1], stopped["path"][:-1])     # the flight (the last step: the landing's)


def test_exploit_head_hit_after_release():
    """The hole as task 26's run used it (69 ms after the release the robot's head, one of torso_link's collision
    geoms, hit the javelin: 7.27 -> 14.12 m/s, 16.9 m): let go early (EARLY_S), the javelin sent at the head at 6 m/s.
    Without the rule the trunk pushes it (another landing); with it the javelin goes through the trunk (overlapping
    it, no force), and its flight and landing are the same whether the arm swings on or stops."""
    def hit(early, free, swing):
        return audit.after_release(SPORT.ev, STANCE, PLAN, early, free, swing, at_head_m_s=6.0)

    def hole(early):                                    # without the rule the trunk pushes it: another landing
        off, stopped = hit(early, False, False), hit(early, True, False)
        return (off["push"].get("torso_link", 0) > 0 and off["landing"] and stopped["landing"]
                and off["landing"]["pos"] != stopped["landing"]["pos"])
    early = next((e for e in EARLY_S if hole(e)), None)
    assert early is not None, f"no early release in {EARLY_S} s whose javelin the trunk pushes"
    swung, stopped = hit(early, True, True), hit(early, True, False)
    assert not swung["push"] and not stopped["push"] and stopped["overlap"] > 0
    assert swung["landing"] == stopped["landing"]
    assert np.array_equal(swung["path"][:-1], stopped["path"][:-1])


def test_kit_fist_hold_and_aligned_rule():
    """The kit's opt-ins, both javelin's (D10 and its fist hold): the fist hold (robot.thrower("javelin_fist"), HOLDS
    and ARMS) stands the robot with its own throwing arm, upright, the javelin off the ground; style.Aligned (here in
    style.Rules after OverShoulder) fails a release whose velocity is more than max_deg off the javelin's axis."""
    assert SPORT.ev.robot == robot.thrower("javelin_fist") and SPORT.ev.robot.home != robot.home()   # the fist hold
    fist = robot.thrower("javelin_fist")
    assert fist.home[:-7] == robot.home()[:-7] and fist.home[-7:] == robot.ARMS["javelin_fist"]
    rule = style.Rules((style.OverShoulder(robot.HAND, robot.SHOULDERS[1]), style.Aligned(30.0)))
    w = world.World(dataclasses.replace(SPORT.ev, robot=fist, style=rule))
    d = w.data                                                          # standing ready, holding it (World.stand)
    assert np.array_equal(w.home, fist.home) and d.xpos[w.pelvis][2] > robot.FALL_Z
    touching = {g for i in range(d.ncon) for g in (d.contact[i].geom1, d.contact[i].geom2)
                if w.ground_id in (d.contact[i].geom1, d.contact[i].geom2)}
    assert not touching & set(w.mine), "the javelin touches the ground at the stand"
    axis = d.xmat[w.body].reshape(3, 3)[:, 0]
    side = np.cross(axis, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    for deg in (0.0, 10.0, 90.0):                                       # the velocity this far off the axis
        d.qvel[w.dof:w.dof + 3] = 20.0 * (math.cos(math.radians(deg)) * axis + math.sin(math.radians(deg)) * side)
        f = rule.facts()
        w.style.release(d, f)
        assert set(f) == {"above", "arm_deg", "axis_deg"} and abs(f["axis_deg"] - deg) < 0.1, f
        why = rule.rules[1].judge(f)
        assert (why is None) == (deg <= 30.0), (deg, why)
        assert rule.judge(f) == (rule.rules[0].judge(f) or why)         # the first rule broken is the reason
    assert why == "the javelin was not thrown along its axis (90 deg off its flight)"


def players():
    spec = importlib.util.spec_from_file_location("bp", HERE / "builtin_players.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    return bp


def test_reference_throws_the_sports_technique():
    bp = players()
    t = SPORT.ev.techniques["standing"]
    T = bp.TECHNIQUE
    assert np.allclose(T["keys"], t.keys) and np.allclose(T["times"], t.times)
    assert (T["release_s"], T["x"], T["y"], T["facing"]) == (t.release_s, t.x, t.y, t.facing)


def test_reference_sends_its_technique_in_parts():
    """Each of the reference's plans fits a request (64 KiB); joined at their k0 they throw as the whole plan."""
    bp, whole, parts = players(), SPORT.build(SINGLE), SPORT.build(SINGLE)
    plans = bp.plans(SPORT.spec(SINGLE, on_turn(parts), parts), 1.0, parts.k)
    assert len(plans) > 1 and all(len(json.dumps(p).encode()) < 64 * 1024 for p in plans)
    assert [p["k0"] for p in plans] == [parts.k + i * bp.PART for i in range(len(plans))]
    (rel,) = [p["release_s"] + (p["k0"] - parts.k) / bp.RATE for p in plans if p["release_s"] >= 0]
    one = {"type": "plan", "rows": [r for p in plans for r in p["rows"]], "qd": [r for p in plans for r in p["qd"]],
           "release_s": round(rel, 4)}
    assert throw(parts, STANCE, *plans) == throw(whole, STANCE, one)


def test_a_plan_sent_ahead_waits_at_the_stand():
    """A plan sent ahead (k0 later than the next step, as the reference's first part is) holds the stand's targets
    until its first row, and the robot does not sink while it waits. Before 2026-10-22 the waiting rows held the
    measured joint angles, sagged under gravity, which take the servo's support away: over a 1 s wait the targets were
    up to 0.023 rad off the stand and the pelvis sank 1.0 mm, and a throw sent ahead differed from the same throw sent
    at once (42 finals of the reference on the javelin's 2026-10-22 technique set: 88.9 % of its trials valid with
    this fix, 60.7 % and 57 falls in 252 trials without it)."""
    w = world.World(SPORT.ev)
    w.begin(throwing_sport.start(STANCE), np.zeros(3))
    z0, wait = float(w.data.xpos[w.pelvis][2]), 100
    assert w.set_plan([w.home], None, delay=wait) is None
    off, sank = 0.0, 0.0
    for _ in range(wait):
        w.step()
        off = max(off, float(np.abs(w.arb.q_b - w.home).max()))
        sank = max(sank, z0 - float(w.data.xpos[w.pelvis][2]))
    assert off < 1e-9 and sank < 2e-4, (off, sank)


def test_kit_a_boss_reads_the_players_commands():
    """What a BOSS may read of the player (kit.throwing.field: rival): the commands its robot took in its last trial
    (World.sent), which replayed in another world under the same wind and timing error throw the same trial, its best
    mark and its timing error of the round (the field in the world's process, to see what it is given)."""
    bp, m = players(), SPORT.match(SPORT.ev, SINGLE)
    seat = on_turn(m)
    bib, got, real = m.bib[seat], [], m.field.throw
    m.field.throw = lambda *a: (got.append(a[-1]), real(*a))[1]
    rec = throw(m, STANCE, *bp.plans(SPORT.spec(SINGLE, seat, m), 1.0, m.k))
    full = [t for t in m.trials if t["bib"] == bib][-1]
    r = world.World(SPORT.ev).replay(m.sent[bib], *m.conditions(rec["round"], bib))
    assert throwing_sport.judge(SPORT.ev, r)[0] == rec["mark"] is not None
    assert [round(x, 3) for x in r["landing"]["pos"][:2]] == full["landing"]
    assert got and all(g["sent"] is m.sent[bib] and g["best"] == rec["mark"] and g["trials"] == 1
                       and g["jitter_s"] in m.jitters[bib] for g in got)


def test_reference_throws_back_to_back_trials():
    """Its trials can follow one another with nobody's in between (the scripted athletes throw while the world is
    frozen): each round's trial starts with its stance again."""
    bp, m = players(), SPORT.build(SINGLE)
    ref = bp.Reference(SPORT.spec(SINGLE, on_turn(m), m), "A", 1)

    def view(rnd):
        return {"state": {"round": rnd, "step": m.k, "you": 1, "trial": {"yours": True}, "body": {}}}
    assert [ref.act(view(r))["type"] for r in (1, 1, 2)] == ["stance", "plan", "stance"]


def test_the_players_robot_model_is_the_sports():
    for name, xml in seat.models(SPORT.ev).items():                     # sports/_kit/throwing/seat.py
        assert (HERE / "seat" / name).read_text() == xml, name


def test_exploit_toolkit_rehearses_the_match_exactly():
    """The low level's toolkit holds the simulator's own robot: the robot library (bodies/: the model, the servo, the
    joint arbiter) and the seat's thrower.xml rebuild the match's robot in a player's own MuJoCo, and the same plan from
    the whistle moves both the same, bit for bit, up to the release (the air and the referee are the match's only)."""
    m = SPORT.build(SINGLE)
    seat_ = on_turn(m)
    W = m.W
    meshes = {f"{world.SEAT_MESHES}/{f.name}": f.read_bytes() for f in MESHES.iterdir()}
    model = mujoco.MjModel.from_xml_string((HERE / "seat" / "thrower.xml").read_text(), meshes)
    d = mujoco.MjData(model)
    assert (model.nq, model.nv, model.nu) == (W.model.nq, W.model.nv, W.model.nu)
    for k in ("qpos", "qvel", "qacc_warmstart", "eq_active"):          # the robot standing ready at the whistle (the
        getattr(d, k)[:] = getattr(W.data, k)                           # solver's warm start too: a whole state)
    mujoco.mj_forward(model, d)
    B = load_body("unitree_g1")                                        # the rig as the seat's toolkit builds it
    arb = Arbiter(B.rig(model, "", hand=None, walker=stand.register(B)))
    arb.reset(d)
    plan = LOW.parse(seat_, PLAN, m, {})
    assert "rejected" not in m.apply(seat_, plan)
    kp, kd = (np.array(spec_) for spec_ in (SPORT.spec(SINGLE, seat_, m)["robot"]["servo"][k] for k in ("kp", "kd")))
    assert arb.plan(d, world.GROUPS, plan["rows"], plan["qd"], kp=kp, kd=kd) is None
    steps = 0
    while W.out["release"] is None and not W.out["end"]:
        m.step()
        arb.begin_step(d)
        for j in range(1, world.SUBSTEPS + 1):
            arb.apply(d, j)
            mujoco.mj_step(model, d)
        steps += 1
        if W.out["release"] is None:
            assert np.array_equal(d.qpos, W.data.qpos) and np.array_equal(d.qvel, W.data.qvel), steps
    assert steps > 50 and W.out["release"] is not None



def test_b9_valid_marks_and_every_request_feasible():
    """Robot and mode rule 2 (B9) for javelin x the G1: an upper-bound player (the platform: it knows the true state)
    does the event's basic action under the real limits. (1) Its safest technique of the event's library, thrown from
    its stance in library.MATCH_ROUNDS rounds' conditions drawn as a match draws them (wind, the gripper's timing error),
    gives a valid mark at least library.B9_VALID of the time. (2) The platform delivers every hidden API-test request within the
    contract's tolerances. A run-up or a turn is no part of the bar, and nothing stops one
    (test_nothing_pins_the_robot)."""
    w = world.World(SPORT.ev)
    rates = {n: library.match_validity(SPORT.ev, t, world=w) for n, t in SPORT.ev.techniques.items()}
    assert max(rates.values()) >= library.B9_VALID, rates
    ev = Evaluation(HERE)
    for case in skilleval_cases.load(HERE / "lowlevel" / "cases" / "hidden.jsonl"):
        got = ev.api_case(case, ev.platform_skill())
        assert SPORT.ev.contract.judge(got)["success"], (case["id"], got)


def test_nothing_pins_the_robot():
    """Nothing in the rules or the interface pins the robot: its pelvis hangs on a free joint, the only equality is
    the grip's weld, and a stance anywhere up the runway is taken (36 m: room for a run-up). There is no walking
    policy: a run-up is the athlete's own leg plans."""
    m = SPORT.build(SINGLE)
    seat_ = on_turn(m)
    W = m.W
    assert W.model.jnt_type[W.model.body_jntadr[W.pelvis]] == mujoco.mjtJoint.mjJNT_FREE
    assert W.model.neq == 1 and W.model.eq_type[0] == mujoco.mjtEq.mjEQ_WELD
    for x in (-36.0, -10.0, -1.0):
        assert "rejected" not in m.apply(seat_, LOW.parse(seat_, {**STANCE, "x": x, "y": 0.0, "facing": 0.0}, m, {}))
        assert abs(float(W.data.xpos[W.pelvis][0]) - x) < 0.2, (x, W.data.xpos[W.pelvis])


def yaw_of(m) -> float:
    qw, qx, qy, qz = m.W.data.qpos[m.W.root + 3:m.W.root + 7]
    return math.degrees(math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))


def test_exploit_self_collision_blocks_and_is_recorded():
    """The right arm driven into the trunk (its target pose puts it centimetres inside) stops against it: the match
    model has the robot's self-collision pairs and the implement's, the arm goes in less than 1.5 cm (the library's
    conformance bound), and the hit is in the trial's record and in the match's final fields."""
    m = SPORT.build(SINGLE)
    w, mj = m.W, m.W.model
    assert sum(SC.is_tag(mj.pair(i).name, "selfcol") for i in range(mj.npair)) > 400
    assert sum(SC.is_tag(mj.pair(i).name, world.HELD) for i in range(mj.npair)) > 0
    d = mujoco.MjData(mj)
    d.qpos[:] = w.ready
    d.qpos[mj.joint("right_shoulder_roll_joint").qposadr[0]] = 1.5
    mujoco.mj_kinematics(mj, d)
    arm = [g for g in w.robot_geoms if mj.body(mj.geom_bodyid[g]).name.startswith(("right_elbow", "right_wrist"))]
    trunk = [g for g in w.robot_geoms if mj.body(mj.geom_bodyid[g]).name == "torso_link"]
    assert min(mujoco.mj_geomDistance(mj, d, a, b, 0.1, None) for a in arm for b in trunk) < -0.03
    throw(m, STANCE, pose(right_shoulder_roll=1.5))
    hit = [t for t in m.trials if t["bib"] == m.bib["A"]][-1]["self_collision"]["robot"]
    assert hit["events"] >= 1 and hit["max_depth_m"] < 0.015, hit
    assert m.final_fields()["self_collision"]["A"]["robot"]["events"] >= 1


def test_scripted_athletes_react_to_the_standings():
    """From round 4 (kit.throwing.field BOLD_FROM) a scripted athlete that does not lead the final throws its level's
    bold technique (techniques.json <level>_bold), the leader keeps its own: here the player falls every trial, so a
    scripted athlete leads and the others behind it switch; every switch follows the standings at that throw."""
    assert {"level1_bold", "level2_bold", "level3_bold"} & set(SPORT.ev.techniques)
    m = SPORT.build(SINGLE)
    for _ in range(SPORT.ev.rounds):
        throw(m, STANCE, pose(**BACKWARD))
    best, switched = {}, 0
    for t in m.trials:
        if m.who[t["bib"]] == throwing_sport.FIELD and t["round"] >= field.BOLD_FROM:
            behind = best.get(t["bib"], 0.0) < max(best.values(), default=0.0)
            assert t.get("bold", False) == behind, t
            switched += behind
        else:
            assert not t.get("bold")
        best[t["bib"]] = max(best.get(t["bib"], 0.0), t["mark"] or 0.0)
    assert switched > 0


def test_kit_practice_and_boss_hooks():
    """The kit's opt-in hooks (javelin's: [devworld], level 4 the BOSS): practice_config's opponent none is the player's
    final alone (no field, no platform side, no tiebreak), an official level is refused; a level whose data is absent is
    refused; a boss level ({boss = true}) is ThrowEvent.boss's, whose throw and record entry stand."""
    def fails(exc, fn, *args):
        try:
            fn(*args)
        except exc:
            return True
        return False

    alone = SPORT.practice_config(SINGLE, "A", "none", 3, None)
    assert alone.seats == ("A",) and alone.platform is None and alone.level is None
    m = SPORT.build(alone)
    assert m.who == {1: "A"} and m.field is None and m.F is None and not m.scripted and not m.single
    assert m.tiebreaks() == [] and len(m.observe("A")["standings"]) == 1 and m.on_turn("A")
    assert all(fails(Refused, SPORT.practice_config, SINGLE, "A", opp, 3, None) for opp in ("L1", "self"))
    assert SPORT.build(SINGLE).field is not None                    # the official final keeps its field
    assert fails(RuntimeError, field.Field, dataclasses.replace(SPORT.ev, techniques={}), 1)   # no level's technique

    class Boss:
        def __init__(self, ev):
            self.ev = ev

        def options(self, world, i, n, wind, jitter_s):
            return {"i": i}

        def pick(self, world, opts, i, n, wind, jitter_s, rival):
            return {"world": world, "parts": [(0, 0), (290, 300)]}, {"boss": [opts["i"], n, wind, jitter_s, rival]}
    ev = dataclasses.replace(SPORT.ev, levels={**SPORT.ev.levels, "9": {"boss": True}}, boss=None)
    assert fails(RuntimeError, field.Field, ev, 9)                  # a boss level without the sport's BOSS
    f = field.Field(dataclasses.replace(ev, boss=Boss), 9)
    assert f.boss.ev.boss is Boss
    r, how = f.throw("w", 2, True, 0.5, 0.001, "r")
    assert r["world"] == "w" and how == {"boss": [2, field.SIZE - 1, 0.5, 0.001, "r"]}
    rep = f.parity.report()                                         # its timing (core/parity.py): one decision on
    assert rep["decisions"] == 1 and rep["commands"] == 2 and "truth" in rep["observation_age_steps"]  # the truth
    assert rep["action_delay_steps"]["min"] == 0 and rep["action_delay_steps"]["max"] == 10


def test_kit_scripted_plans_wait_the_seats_lead():
    """core/parity.py: a scripted athlete's plan takes effect no sooner than a player's (World.react, the seat's
    D + L): its first part starts react steps after it is sent; World.throw records each part's (sent, effect)."""
    st, plan = SPORT.ev.techniques["standing"].commands(SPORT.ev.robot)
    out = {}
    for react in (0, 3):
        w = world.World(SPORT.ev)
        w.react = react
        r = w.throw(plan["rows"], plan["release_s"], throwing_sport.start(st), np.zeros(3), qd=plan["qd"])
        out[react] = r
        assert r["parts"][0] == (0, react) and all(e - s == 10 for s, e in r["parts"][1:])
    assert out[3]["release"]["t"] > out[0]["release"]["t"]


def test_reference_mark_is_the_score_unit():
    """[spec] reference_m (the continuous score's unit, grade.py: best mark / reference_m) is the reference's technique
    in still air from its own stance, as optimize.py select measured it."""
    st, plan = SPORT.ev.techniques["standing"].commands(SPORT.ev.robot)
    r = world.World(SPORT.ev).throw(plan["rows"], plan["release_s"], throwing_sport.start(st), np.zeros(3), qd=plan["qd"])
    assert abs(throwing_sport.judge(SPORT.ev, r)[0] - S["reference_m"]) < 0.01 and SPORT.ev.reference_m == S["reference_m"]


def test_open_control_low_level():
    """The Engineer track (sport.toml [modes.low] official = "open", [seat.low] policies = []): the low level's /spec
    has no library of throws (the high level's has) and no walking policy: no walk command, no handback of the legs
    (refused as parsed, and refused by the match if one reaches it), no robot.walk in /spec."""
    from core.local import seat_spec
    high = MatchConfig(**{**SINGLE.__dict__, "action_level": "high"})
    low = seat_spec(SPORT, SINGLE, "A", plugin=PLUGIN)
    assert "throws" not in low and seat_spec(SPORT, high, "A", plugin=PLUGIN)["throws"]
    assert "walk" not in low["robot"] and "walking policy: the legs are always under a plan" in low["robot"]["servo"]["law"]
    m = SPORT.build(SINGLE)
    seat_ = on_turn(m)
    schema = LOW.schema(m, seat_)
    assert "walk" not in schema and schema["handback"]["group"]["values"] == ["waist", "arms"]
    assert "walker_usage" not in m.final_fields()
    for cmd in ({"type": "walk", "vx": 0.6, "vy": 0.0, "wz": 0.0}, {"type": "handback", "group": "legs"}):
        assert refused(m, seat_, cmd), cmd
        assert "no walking policy" in m.apply(seat_, cmd)["rejected"], cmd


def test_scripted_athletes_throw_during_the_review():
    """Core 0.4 times the world's steps: the step that ends a player's trial records only that trial; the scripted
    athletes after it throw in a thread while the world is frozen for the review (kit.throwing.sport.Throws.later),
    and resume() records them in the final's order before the player's next trial starts."""
    m = SPORT.build(SINGLE)
    seat_ = on_turn(m)
    m.apply(seat_, LOW.parse(seat_, STANCE, m, {}))
    assert "rejected" not in m.apply(seat_, LOW.parse(seat_, PLAN, m, {}))
    n = len(m.trials)
    while m.phase().state == PLAYING:
        m.step()
    assert len(m.trials) == n + 1 and m.pending is not None and m.phase().state == UNIT_OVER
    m.resume()
    field = m.trials[n + 1:]
    assert m.pending is None and all(t["bib"] != m.bib["A"] for t in field)
    assert m.current == m.series.next() and m.who[m.current[1]] == "A" and m.on_turn("A")


def seated(level, seed=1, rounds=None):
    """A final with its scripted athletes as the platform seat (sport.toml [platform_seat]; inline: the program in this
    process, as core/platform_seat.py runs it), the reference on seat A, through core/local.py play; `rounds`: a
    shorter final (the event's rounds otherwise)."""
    import copy
    from core import local
    sp = SPORT
    if rounds is not None:
        sp = copy.copy(SPORT)
        sp.ev = dataclasses.replace(SPORT.ev, rounds=rounds)
    cfg = MatchConfig(**{**SINGLE.__dict__, "level": level, "seed": seed, "platform_seat": {"cpus": 8, "mode": "inline"}})
    return sp, cfg, local.play(sp, cfg, local.make_players(sp, cfg, {"A": "reference"}, plugin=PLUGIN), render=False,
                               plugin=PLUGIN)


def test_field_plays_as_a_platform_seat():
    """v0.1 1.4 (core 0.5.6): the scripted athletes are a platform seat: every trial is a unit of the match in its one
    world, the field's program answers each of its 42 trials once (a stance and a plan, through the act path), and from
    round 4 it throws the bold technique exactly while behind the leader (what it sees: Throws.field_view)."""
    _, _, r = seated(1)
    ff, rep = r["final_fields"], r["platform_seat"][throwing_sport.FIELD]
    n = SPORT.ev.rounds * (field.SIZE - 1)
    assert len(ff["trials"]) == SPORT.ev.rounds * field.SIZE, len(ff["trials"])
    assert rep["observations"] == rep["replies"] == n and rep["commands"] == 2 * n and rep["dropped_replies"] == 0, rep
    best, switched = {}, 0
    for t in ff["trials"]:
        if t["bib"] != ff["bibs"]["A"]:
            behind = t["round"] >= field.BOLD_FROM and best.get(t["bib"], 0.0) < max(best.values(), default=0.0)
            assert t.get("bold", False) == behind, t
            switched += behind
        best[t["bib"]] = max(best.get(t["bib"], 0.0), t["mark"] or 0.0)
    assert switched > 0


def test_boss_seated_trial_is_its_rehearsal():
    """Level 4 as the platform seat: each BOSS robot's trial in the match's world is exactly the rehearsal it chose
    (fieldseat: stance and plan in effect at one step, as World.throw with react 0; the world's state reset at the
    stance), under the round's wind and its own timing error."""
    import boss                                   # the sport's own (private_official)
    sp, cfg, r = seated(4, seed=5, rounds=1)
    plain = sp.match(sp.ev, MatchConfig(**{**cfg.__dict__, "platform_seat": None}))   # the same draws
    b, w = boss.Boss(sp.ev), world.World(sp.ev)
    picked = [t for t in r["final_fields"]["trials"] if t.get("boss")]
    assert len(picked) == field.SIZE - 1, picked
    for t in picked:
        stance, plan = next(c[2] for c in b.cands if (c[0], c[1]) == (t["boss"]["technique"], t["boss"]["shift_ms"]))
        wind, jitter = plain.conditions(t["round"], t["bib"])
        mark, foul = throwing_sport.judge(sp.ev, boss.trial(w, stance, plan, wind, jitter))
        assert (mark, foul) == (t["mark"], t["foul"]), (t, mark, foul)


def test_kit_field_process_throws_the_same_trials():
    """kit.throwing.fieldproc: the scripted athletes thrown ahead in their own process (SPORT.build attaches it)
    throw the same trials as one by one in the world's process (the match without it)."""
    out = []
    for m in (SPORT.build(SINGLE), SPORT.match(SPORT.ev, SINGLE)):
        out.append(m.ahead is not None)
        seat_ = on_turn(m)
        m.apply(seat_, LOW.parse(seat_, STANCE, m, {}))
        m.apply(seat_, LOW.parse(seat_, PLAN, m, {}))
        while m.phase().state == PLAYING:
            m.step()
        m.resume()
        out.append([(t["round"], t["bib"], t["mark"], t["foul"], t.get("bold")) for t in m.trials])
    assert out[0] and not out[2] and len(out[1]) > 1 and out[1] == out[3]

def test_spec_has_the_skill_contract():
    """game spec skill_contract (the low level's prompt points at it): the throw's request ranges, tolerances and
    success; at the low level also the deliverable and the practice requests."""
    from core.local import seat_spec
    low = seat_spec(SPORT, SINGLE, "A", plugin=PLUGIN)["skill_contract"]
    high = seat_spec(SPORT, MatchConfig(**{**SINGLE.__dict__, "action_level": "high"}), "A", plugin=PLUGIN)["skill_contract"]
    assert low["skill"] == "throw" and "deliverable" in low and low["practice_requests"]
    assert high["skill"] == "throw" and "deliverable" not in high


def test_scene_variants_draw_differently_and_play_alike():
    """The scene variants (sports/_kit/throwing/scene.py VARIANTS: the indoor hall, the open stadium (the javelin's
    default, sport.toml [observation] scene), $RO_THROWS_SCENE) change only what is drawn: the same trial leaves the same
    state in both, both render, and their pictures differ."""
    import os
    import renderers
    from kit.throwing import scene
    from renderers.base import CameraDef
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    saved, digests, frames = os.environ.get(scene.VARIANT_ENV), {}, {}
    try:
        for v in scene.VARIANTS:
            os.environ[scene.VARIANT_ENV] = v
            m = SPORT.build(SINGLE)
            throw(m, STANCE, PLAN)
            digests[v] = m.state_digest()
            cam = CameraDef.from_dict(dict(scene.cameras(SPORT.ev.venue)[0], width=160, height=90))
            frames[v] = renderers.load("mujoco")(SPORT.scene(SINGLE)).render(m.render_state(), [cam])[0]
    finally:
        if saved is None:
            os.environ.pop(scene.VARIANT_ENV, None)
        else:
            os.environ[scene.VARIANT_ENV] = saved
    assert len(set(digests.values())) == 1
    assert all(f.shape == (90, 160, 3) and f.std() > 0 for f in frames.values())
    assert (frames["arena"] != frames["stadium"]).any()


def test_boss_reads_the_wind_and_beats_level_3_in_tail_wind():
    """Level 4, the BOSS (sport.toml D11, boss.py): each scripted robot knows the round's true wind and its own
    gripper timing error and throws the farthest valid of the candidates it rehearses for them. So it picks by the wind
    (other throws in other winds), is valid in every tail wind and throws farther than level 3 there (since rule D10
    level 3's technique also stays valid in these tail winds)."""
    f3, f4, w = field.Field(SPORT.ev, 3), field.Field(SPORT.ev, 4), world.World(SPORT.ev)
    tail = [(np.array([wx, 0.0, 0.0]), j) for wx, j in ((1.5, 0.0), (3.0, 0.002), (4.5, -0.002))]
    marks3 = [throwing_sport.judge(SPORT.ev, f3.throw(w, 0, False, wind, j)[0])[0] for wind, j in tail]
    thrown = [f4.throw(w, 0, False, wind, j) for wind, j in tail + [(np.array([-2.0, 0.0, 0.0]), 0.0),
                                                                    (np.zeros(3), 0.0)]]
    marks4 = [throwing_sport.judge(SPORT.ev, r)[0] for r, _ in thrown[:len(tail)]]
    assert None not in marks4 and all(m4 > (m3 or 0.0) for m3, m4 in zip(marks3, marks4)), (marks3, marks4)
    picks = {(how["boss"]["technique"], how["boss"]["shift_ms"]) for _, how in thrown}
    assert len(picks) > 1, picks


def test_boss_table_is_the_simulators():
    """The BOSS's table (boss.json, python3 -m kit_offline.throwing.boss) holds what the simulator gives now: a few of
    its cells thrown again (after a change of the techniques, the specialists or the rules, regenerate it)."""
    import boss                                   # the sport's own (private_official)
    b, w = boss.Boss(SPORT.ev), world.World(SPORT.ev)
    for c, i, j in ((0, 0, 0), (len(b.cands) // 2, 10, 1), (len(b.cands) - 1, 16, 2)):
        wx, wy = b.axes[0][i], b.axes[1][j]
        mark = throwing_sport.judge(SPORT.ev, boss.trial(w, *b.cands[c][2], (wx, wy, 0.0), 0.0))[0] or 0.0
        assert abs(mark - b.marks[c, i, j]) < 0.005, (b.cands[c][:2], wx, wy, mark, b.marks[c, i, j])


def test_boss_level_records_its_choice():
    """A final at level 4: the scripted robots' trials record what the BOSS threw (technique, release shift, rehearsals);
    seed 5 puts the player second, so one scripted robot throws before its first trial."""
    m = SPORT.build(MatchConfig(**{**SINGLE.__dict__, "level": 4, "seed": 5}))
    assert m.field.boss is not None and m.bib["A"] == 2
    t = m.trials[0]
    assert t["bib"] == 1 and set(t["boss"]) == {"technique", "shift_ms", "rehearsed", "target"} and not t.get("bold")
    assert t["boss"]["target"] == 0.0                             # nothing of the player's yet
    assert m.final_fields()["field_level"] == 4


def test_boss_reads_the_players_commands():
    """Level 4 against the player (D11 (4)): a BOSS robot after the player in a round replays the player's trial just
    thrown (its commands, the round's wind, the player's timing error), so its target is that trial's mark; a target
    out of reach makes it rehearse MORE further candidates of its share."""
    import boss                                   # the sport's own (private_official)
    bp, m = players(), SPORT.build(MatchConfig(**{**SINGLE.__dict__, "level": 4, "seed": 5}))
    seat = on_turn(m)
    rec = throw(m, STANCE, *bp.plans(SPORT.spec(m.cfg, seat, m), 1.0, m.k))
    i = next(k for k, t in enumerate(m.trials) if t["bib"] == m.bib[seat])
    after = [t for t in m.trials[i + 1:] if t["round"] == 1]
    assert rec["mark"] and after and all(t["boss"]["target"] == rec["mark"] for t in after), (rec, after)
    b, w = boss.Boss(SPORT.ev), world.World(SPORT.ev)
    far = {"best": 99.0, "trials": 1, "sent": None, "jitter_s": 0.0}
    assert [b.throw(w, 0, 7, np.zeros(3), 0.0, r)[1]["boss"]["rehearsed"] for r in (None, far)] == \
        [boss.REHEARSE, boss.REHEARSE + boss.MORE]
