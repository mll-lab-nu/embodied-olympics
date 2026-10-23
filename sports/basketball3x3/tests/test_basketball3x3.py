"""basketball3x3's own tests: one per [[exploits]] entry of sport.toml and the B9 feasibility test (tools/check runs
them through core/testkit.py, after the generic suite). Run alone: python3 -m core.testkit tests
sports/basketball3x3/plugin.py (in the sport's image)."""

import ast
import importlib.util
import math
import os
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import world as W  # noqa: E402

DECL = tomllib.loads((HERE / "sport.toml").read_text())
LIVE = int(round(W.CHECK["live_s"] / W.CONTROL_DT))  # the world steps until a check ball is live (D5)
F = DECL["formats"]["team"]
TEAM = MatchConfig(
    sport="basketball3x3",
    format="team",
    seats=tuple(F["seats"]),
    seed=1,
    first="A",
    action_level="low",
    sides=dict(F["sides"]),
)


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(f"{name}_{len(sys.modules)}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _evaluator():
    return _mod(HERE / "lowlevel" / "evaluator.py", "bb3_eval")


def _run(m, steps):
    for _ in range(steps):
        if m.phase().state != "playing":
            break
        m.step()


def _arms_rows(w, name, goal, rate=3.0):
    arb = w.arbs[w.idx[name]]
    A = arb.GROUPS["arms"]
    lim = np.minimum(arb.speed[A] * 0.999, rate) * 0.01
    cur, rows = arb.q_b[A].copy(), []
    while np.max(np.abs(cur - goal)) > 1e-12:
        cur = cur + np.clip(goal - cur, -lim, lim)
        rows.append(cur.round(6).tolist())
    return rows


# ------------------------------------------------------------------------------------------------ E1 - E8
def test_exploit_malformed_commands_refused():
    m, layer = SPORT.build(TEAM), SPORT.action_layer("low")
    d0 = m.state_digest()
    for body in (
        {"type": "fly"},
        {"type": "walk"},
        {"type": "walk", "v": [0, 0, 0], "speed": 3},
        {"type": "plan", "groups": ["arms"], "q": [[0.0] * 13]},
        {"type": "plan", "groups": ["arms", "legs"], "q": [[0.0] * 26]},
        {"type": "plan", "groups": ["arms"], "q": [[0.0] * 14] * 301},
        {"type": "plan", "groups": ["arms"], "q": [[0.0] * 14], "kp": [1.0, 2.0]},
        {"type": "plan", "groups": ["arms"], "q": [[0.0] * 14], "grip": [[5.0, "right", "open"]]},
        {"type": "release", "group": "head"},
        {"type": "grip"},
        {"type": "grip", "left": "half"},
        {"type": "walk", "v": [0, 0, 0], "waist": [0.3, 0, 0]},  # low-9: the waist is no longer FALCON's
        {"type": "joints"},
        {"type": "joints", "q": [0.0] * 28},
        {"type": "joints", "q": [[0.0] * 29] * 301},
        {"type": "joints", "q": [0.0] * 17, "qd": [0.0] * 29},
        {"type": "joints", "q": [0.0] * 29, "kp": [1.0, 2.0]},
        {"type": "joints", "q": [float("nan")] * 29},
        {"type": "joints", "kp": 100.0, "walk": [0.0, 0.0, 0.0]},
        {"type": "joints", "q": [0.0] * 29, "grip": [[5.0, "right", "open"]]},
    ):
        try:
            layer.parse("A1", body, m, {})
            raise AssertionError(f"accepted {body}")
        except Refused as e:
            assert e.code == 400, (body, e)
    assert m.state_digest() == d0 and m.k == 0


def test_exploit_real_limits_hold():
    """Plans beyond the real limits are refused by the library's arbiter and change nothing; with an aggressive plan
    every motor torque stays within Unitree's torque-speed curve and the URDF effort."""
    w = W.World(mode="solo")
    w.place("A1", 0.0, 0.0, 0.0)
    w.advance()
    arb = w.arbs[0]
    A = arb.GROUPS["arms"]
    q = arb.q_b[A].copy()
    far = q.copy()
    far[7] += 0.6  # 60 rad/s in one 10 ms row
    out_of_range = q.copy()
    out_of_range[10] = 3.0  # the elbow beyond its range
    bad = [
        {"type": "plan", "groups": ["arms"], "q": [q.tolist(), far.tolist()]},
        {"type": "plan", "groups": ["arms"], "q": [far.tolist()]},  # continuity
        {"type": "plan", "groups": ["arms"], "q": [out_of_range.tolist()]},
        {"type": "plan", "groups": ["arms"], "q": [q.tolist()], "kp": 5000.0},
        {"type": "plan", "groups": ["arms"], "q": [q.tolist()], "tau": [[100.0] * 14]},
        {"type": "joints", "q": arb.q_b.tolist(), "kp": 5000.0},  # open control: gains above the caps refused
    ]
    for cmd in bad:
        d0 = w.state_sha()
        assert "refused" in w.command("A1", cmd), cmd
        assert w.state_sha() == d0
        w.advance()
    goal = q.copy()
    goal[7] = -2.5
    rows = _arms_rows(w, "A1", goal, rate=37.0)
    tau = [[0.0] * 7 + [-25.0] + [0.0] * 6 for _ in rows]
    assert w.command("A1", {"type": "plan", "groups": ["arms"], "q": rows, "tau": tau, "kp": 400.0, "kd": 10.0}) == {}
    written = []  # every motor torque the output stage writes, with the joint speeds it was limited at
    write = arb.act.write

    def recording(d, t):
        write(d, t)
        written.append((d.qvel[arb.vadr].copy(), d.ctrl[arb.aid].copy()))

    arb.act.write = recording
    for _ in range(40):
        w.advance()
    for qd, f in written:
        along, against = arb.act.limit(qd)
        lim = np.where(f * qd > 0, along, against)
        assert np.all(np.abs(f) <= lim + 1e-6), (np.abs(f) - lim).max()
    assert len(written) == 40 * W.ARB_STEPS * W.B.substeps


def test_exploit_fallen_commands_refused():
    m, layer = SPORT.build(TEAM), SPORT.action_layer("low")
    w = m.w
    i = w.idx["A2"]
    w.d.qpos[w.rigs[i].fqadr + 2] = 0.3  # the pelvis on the floor
    m.step()
    assert w.fallen["A2"] is not None
    try:
        layer.parse("A2", {"type": "walk", "v": [0.3, 0.0, 0.0]}, m, {})
        raise AssertionError("a fallen robot's command was accepted")
    except Refused as e:
        assert e.code == 409
    _run(m, int(W.GETUP_S / W.CONTROL_DT) + 2)
    assert w.fallen["A2"] is None and w.height(i) > 0.6


def test_exploit_hand_rules():
    """A closed hand does not take a ball out of reach or too fast relative to the palm; a held ball pulled harder
    than the grip force slips; an opening hand lets go W.HAND_OPEN_S after its command and gives the ball the hand's
    velocity, nothing more."""
    w = W.World(mode="solo")
    w.place("A1", 0.0, 0.0, 0.0)
    w.hand_ball("A1")  # the carry pose: the right palm up
    w.advance()
    w.command("A1", {"type": "grip", "right": "open"})
    for _ in range(3):  # the hand lets go W.HAND_OPEN_S later
        w.advance()
    assert w.holder is None
    w.command("A1", {"type": "grip", "left": "close", "right": "close"})
    d = w.d
    palm = d.site_xpos[w.palm[0, 1]].copy()
    w.exclude = {}
    d.qpos[w.bq : w.bq + 3] = palm + np.array([0.0, 0.0, 0.3])  # 0.3 m above the palm: out of reach
    d.qvel[w.bv : w.bv + 6] = 0.0
    w.advance()
    assert w.holder is None
    for speed, caught in ((8.0, False), (1.0, True)):  # past the palm, 0.10 m off its face
        w.release_all()
        w.exclude = {}
        palm = d.site_xpos[w.palm[0, 1]].copy()
        R = d.xmat[w.hand_body["A1"][1]].reshape(3, 3)
        n = R @ np.array(W.PALM_N["right"])  # the palm's normal
        u = np.cross(n, [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)
        d.qpos[w.bq : w.bq + 3] = palm + 0.10 * n - u * (0.03 * speed)
        d.qvel[w.bv : w.bv + 6] = 0.0
        d.qvel[w.bv : w.bv + 3] = speed * u
        import mujoco

        mujoco.mj_forward(w.m, d)
        w._set_ball_contacts(None)
        got = False
        for _ in range(3):
            w.advance()
            got = got or w.holder == "A1"
        assert got == caught, (speed, got)
    w2 = W.World(mode="solo")
    w2.place("A1", 0.0, 0.0, 0.0)
    w2.hand_ball("A1")
    w2.advance()
    w2.d.xfrc_applied[:] = 0.0
    for _ in range(3):  # a 60 N pull on the held ball
        for _k in range(W.ARB_STEPS * W.B.substeps):
            w2.d.xfrc_applied[w2.bb, :3] = (0.0, 0.0, 60.0)
            for a in w2.arbs:
                a.begin_step(w2.d) if _k % W.B.substeps == 0 else None
                a.apply(w2.d, _k % W.B.substeps + 1)
            import mujoco

            mujoco.mj_step(w2.m, w2.d)
            w2.n += 1
            if w2.grip_force() > W.GRIP_SLIP_N:
                w2.hands[0, w2.ball_hand] = False
                w2.release("A1", "slip")
                break
        if w2.holder is None:
            break
    assert w2.holder is None, "a 60 N pull did not make the ball slip"
    w3 = W.World(mode="solo")
    w3.place("A1", 0.0, 0.0, 0.0)
    w3.hand_ball("A1")
    for _ in range(25):  # the carry pose settles
        w3.advance()
    vel = np.zeros(6)
    import mujoco

    mujoco.mj_objectVelocity(w3.m, w3.d, mujoco.mjtObj.mjOBJ_BODY, w3.hand_body["A1"][1], vel, 0)
    w3.command("A1", {"type": "grip", "right": "open"})
    assert w3.holder == "A1"  # the hand lets go HAND_OPEN_S later, not before
    for _ in range(int(W.HAND_OPEN_S / W.CONTROL_DT) + 1):
        w3.advance()
    assert w3.holder is None and np.linalg.norm(w3.ball_vel()) < 0.5  # opened standing still: no speed added


def test_exploit_travelling_and_clearing():
    """E5: walking with the ball is dribbling (D19); stopped, its dribble has ended and walking on is travelling;
    switching hands does not begin a new hold; an opponent's closed hand takes a dribbled ball, not a held one; a
    basket scored before the ball was cleared does not count."""
    m = SPORT.build(TEAM)
    w = m.w
    for k, r in enumerate(("A2", "A3", "B1", "B2", "B3")):  # out of the holder's way
        w.place(r, 3.2, -2.4 + 1.2 * k, 0.0)
    w.command("A1", {"type": "walk", "v": [0.5, 0.0, 0.0]})  # the holder walks with the ball: a dribble
    _run(m, 75)
    assert not w.stopped and w.holder == "A1" and w.hold_state == "dribbling", (w.stopped, w.hold_state)
    i = w.idx["A1"]
    w.command("A1", {"type": "grip", "left": "close"})  # hand to hand (the left palm at the ball): the same hold
    w.d.site_xpos[w.palm[i, 0]] = w.ball_pos()
    w._set_hand(i, 1, False)
    assert w.holder == "A1" and w.ball_hand == 0 and w.hold_state == "dribbling", (w.holder, w.hold_state)
    w.command("A1", {"type": "walk", "v": [0.0, 0.0, 0.0]})  # stops: its dribble ends
    _run(m, 75)
    assert w.hold_state == "ended" and not w.stopped, (w.hold_state, w.stopped)
    w.command("A1", {"type": "walk", "v": [0.5, 0.0, 0.0]})  # a second dribble
    _run(m, 250)
    assert w.stopped and w.stopped["kind"] == "violation" and w.stopped["why"] == "travelling", w.stopped
    for state, taken in (("held", False), ("dribbling", True)):  # a closed opponent palm at the ball
        m3 = SPORT.build(TEAM)
        w3 = m3.w
        _run(m3, LIVE + 5)
        w3.hold_state = state
        j = w3.idx["B2"]
        w3.hands[j] = True
        w3.d.site_xpos[w3.palm[j, 1]] = w3.ball_pos() + np.array([0.0, 0.0, 0.08])
        w3._grip_catch()
        assert (w3.holder == "B2") == taken, (state, w3.holder)
    assert any(e["ev"] == "steal" and e["robot"] == "B2" for e in w3.events) and w3.possession == "B"
    m2 = SPORT.build(TEAM)
    w2 = m2.w
    w2.possession, w2.cleared = "B", True  # the defence gains the ball inside the arc
    w2._new_possession("A", "A1")
    w2.cleared = False
    w2.last_throw = dict(robot="A1", kind="shoot", two_point=False, cleared=False, k=w2.k, n=w2.n)
    w2.release_all()
    w2.d.qpos[w2.bq : w2.bq + 3] = (0.0, 0.0, W.C.RIM_Z + 0.2)
    w2.d.qvel[w2.bv : w2.bv + 6] = 0.0
    _run(m2, 30)
    assert w2.score == {"A": 0, "B": 0}
    assert w2.stopped and w2.stopped["why"] == "not_cleared", w2.stopped


def test_exploit_stalling_and_loose_balls():
    m = SPORT.build(TEAM)
    _run(m, LIVE + int(W.SHOT_CLOCK_S / W.CONTROL_DT) + 5)
    assert m.w.stopped and m.w.stopped["why"] == "shot_clock" and m.w.score == {"A": 0, "B": 0}
    m2 = SPORT.build(TEAM)
    w2 = m2.w
    _run(m2, LIVE)
    w2.command("A1", {"type": "grip", "right": "open"})  # the ball dropped and left lying
    _run(m2, int(W.LOOSE_S / W.CONTROL_DT) + 10)
    assert w2.stopped and w2.stopped["kind"] in ("held_ball", "out_of_bounds"), w2.stopped
    m3 = SPORT.build(TEAM)
    w3 = m3.w
    w3.release_all()
    w3.d.qpos[w3.bq : w3.bq + 3] = (1.0, W.C.HALF_W + 0.3, W.C.BALL_R)
    _run(m3, 5)
    assert w3.stopped and w3.stopped["kind"] == "out_of_bounds", w3.stopped


def test_exploit_no_world_state_in_observation():
    m = SPORT.build(TEAM)
    _run(m, 50)
    allowed = set(DECL["observation"]["fields"])
    for s in TEAM.seats:
        obs = m.observe(s)
        assert set(obs) <= allowed, set(obs) - allowed
        flat = repr(obs)
        assert "ball_pos" not in flat and "'ball':" not in flat and "seed" not in flat
        assert "robots" not in obs and set(obs["robot"]) >= {"pose", "joints"}
    w = m.w
    w.event("release", robot="B1", kind="pass")
    w.event("fall", robot="B2")
    obs = m.observe("A1")
    assert not any(e["ev"] in ("release", "fall") and str(e.get("robot", "")).startswith("them") for e in obs["events"])


def test_exploit_no_draw():
    winners = set()
    for seed in (1, 2, 3, 4, 5, 6):
        c = MatchConfig(**{**TEAM.to_json(), "seed": seed, "seats": TEAM.seats, "sides": dict(F["sides"])})
        m = SPORT.build(c)
        w = m.w
        w.period, w.period_k = "overtime", int(W.OT_MAX_S / W.CONTROL_DT) - 2
        w.ot_start = dict(w.score)
        w.shot_clock_on = False
        _run(m, LIVE + 5)
        assert w.done and w.end_reason == "coin_toss" and w.winner in ("A", "B")
        winners.add(w.winner)
    assert winners == {"A", "B"}


# ------------------------------------------------------------------------------------------------ E9 - E11
def test_exploit_toolkit_is_the_manifest():
    from skilleval import declare, toolkit

    import bodies

    man = HERE / "seat" / "toolkit.toml"
    probs = toolkit.problems(man, "basketball3x3", "low")
    rows = declare.check("basketball3x3", DECL, HERE)
    if not (HERE.parents[1] / "bodies").is_dir():  # the sport's image (/srv/sport): the robot library the seat gets
        lib = Path(bodies.__file__).resolve().parent  # ("../../bodies/...") is the simulator's own, /srv/bodies
        lib_missing = set()
        for t in toolkit.load(man)["tools"]:
            src = str(t.get("source", ""))
            if src.startswith("../../bodies/"):
                assert toolkit.digest(lib / src[len("../../bodies/") :]) == t["sha256"], t["name"]
                lib_missing.add(f"tool {t['name']}: source {src} missing")
        probs = [p for p in probs if p not in lib_missing]
        rows = [r for r in rows if not (r[0].startswith("toolkit manifest") and set(r[2].split("; ")) <= lib_missing)]
    assert probs == [], probs
    assert all(ok for _, ok, _ in rows), [r for r in rows if not r[1]]
    for f in ("g1_practice.py", "kinematics.py"):
        # module-level imports: nothing of the sport's simulator (the practice simulator runs the robot library
        # itself, shipped in the seat as /opt/ro/bodies; kinematics.py's export_robot_only, a developer step of the
        # robot library, imports bodies inside the function; the seat never calls it)
        tree = ast.parse((HERE / "seat" / "lib" / f).read_text())
        imps = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        imps |= {(n.module or "").split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
        assert not imps & {"world", "plugin", "court", "falcon", "core", "builtin_players", "skill_api"}, (f, imps)
    seat = DECL["seat"]["low"]["files"]  # the robot library the practice simulator imports is in the seat
    for f in ("__init__.py", "control/opencontrol.py", "control/arbiter.py", "servo.py", "unitree_g1/body.py",
              "unitree_g1/falcon.py", "unitree_g1/policy/falcon_g1_29dof.npz"):
        assert seat.get(f"/opt/ro/bodies/{f}") == f"../../bodies/{f}", f
    tb = _mod(HERE / "toolkit_build.py", "bb3_tkb")
    text, meshes = tb.robot_only_xml()
    assert (HERE / "seat" / "g1_robot_only.xml").read_text() == text
    assert sorted(f.name for f in (HERE / "seat" / "meshes").iterdir()) == sorted(f.name for f in meshes)
    assert all((HERE / "seat" / "meshes" / f.name).read_bytes() == f.read_bytes() for f in meshes)
    lic = HERE / "seat" / "LICENSES"
    assert (lic / "LICENSE.unitree_g1").read_bytes() == (tb.ROOT / "bodies" / "unitree_g1" / "LICENSE").read_bytes()
    assert sorted(f.name for f in lic.iterdir()) == ["LICENSE.unitree_g1"]  # FALCON's: the library's copy
    assert json_load(HERE / "seat" / "lib" / "g1_spec.json") == json_roundtrip(tb.spec())
    sys.path.insert(0, str(HERE / "seat" / "lib"))
    from g1_practice import Practice

    w = W.World(mode="solo")
    # the same self-collision pairs as the match's robot (the geoms' names without the robot's prefix)
    pairs = lambda m, pre: sorted(
        (m.geom(int(m.pair_geom1[i])).name.removeprefix(pre), m.geom(int(m.pair_geom2[i])).name.removeprefix(pre))
        for i in range(m.npair)
        if m.pair(i).name.startswith(pre + "selfcol")
    )
    assert pairs(w.m, "A1_") == pairs(Practice().m, "") != []
    w.place("A1", 0.0, 0.0, 0.0)
    w.hand_ball("A1")
    P = Practice()
    for _ in range(10):
        w.advance()
    P.step(10)
    arb = w.arbs[0]
    goal = arb.q_b[arb.GROUPS["arms"]].copy()
    goal[7] = -1.2
    rows = _arms_rows(w, "A1", goal, rate=20.0)
    cmd = {
        "type": "plan",
        "groups": ["arms"],
        "q": rows,
        "kp": 400.0,
        "kd": 10.0,
        "grip": [[round(0.01 * (len(rows) - 3), 3), "right", "open"]],
    }
    assert w.command("A1", cmd) == {} and P.act(cmd) == {}
    for _ in range(len(rows) // 2 + 10):
        w.advance()
        P.step(1)
    assert w.last_throw is not None and P.release is not None
    assert abs(w.last_throw["speed"] - P.release["speed"]) < 1e-3, (w.last_throw, P.release)  # the world rounds to mm/s
    assert np.allclose(w.d.qpos[w.rigs[0].fqadr : w.rigs[0].fqadr + 3], P.d.qpos[P.fq : P.fq + 3], atol=1e-6)
    w = W.World(mode="solo")  # the joints action and the walker: the same code path (the legs the player's), the
    w.place("A1", 0.0, 0.0, 0.0)  # ball still held (once loose it touches only the hands here: the documented
    w.hand_ball("A1")  # difference)
    P = Practice()
    for _ in range(10):
        w.advance()
    P.step(10)
    cmd = {"type": "joints", "q": w.arbs[0].q_b.tolist(), "kp": 200.0, "kd": 5.0}
    assert w.command("A1", cmd) == {} and P.act(cmd) == {}
    for _ in range(5):
        w.advance()
        P.step(1)
    assert w.arbs[0].owner == P.arb.owner and P.arb.owner["legs"] == "plan"
    assert np.allclose(w.d.qpos[w.rigs[0].fqadr : w.rigs[0].fqadr + 7], P.d.qpos[P.fq : P.fq + 7], atol=1e-6)
    assert np.allclose(w.d.qpos[w.arbs[0].qadr], P.d.qpos[P.qadr], atol=1e-6)


def json_load(path):
    import json

    return json.loads(Path(path).read_text())


def json_roundtrip(x):
    import json

    return json.loads(json.dumps(x))


def test_exploit_hidden_cases_stay_in_the_simulator():
    from skilleval import cases as C

    cs = DECL["modes"]["low"]["cases"]
    hidden, public = C.load(HERE / cs["hidden"]), C.load(HERE / cs["public"])
    assert C.problems(hidden, public) == []
    seat = DECL["seat"]["low"]["files"]
    assert seat[cs["practice_path"]] == cs["public"]
    assert all(not cs["hidden"].startswith(v.rstrip("/")) for v in seat.values())
    assert all(set(c) <= set(C.PRACTICE_KEYS) for c in public)
    assert hidden and public


def test_exploit_skill_runs_isolated():
    from skilleval.sandbox import SkillError, SkillProcess

    bodies = {
        "ok": "def throw(speed, elevation_deg, azimuth_deg, *, state=None, spec=None):\n    print('noise')\n"
        "    import os\n    return {'type': 'walk', 'v': [0.0, 0.0, 0.0], 'env': sorted(os.environ)}\n",
        "imports": "def throw(speed, elevation_deg, azimuth_deg, *, state=None, spec=None):\n    import world\n",
        "slow": "import time\ndef throw(speed, elevation_deg, azimuth_deg, *, state=None, spec=None):\n"
        "    time.sleep(5)\n",
    }
    os.environ["RO_TEST_SECRET"] = "s3cr3t"
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in bodies.items():
            (Path(tmp) / name).mkdir()
            (Path(tmp) / name / "throw.py").write_text(body)
        with SkillProcess(Path(tmp) / "ok", "throw", context={"spec": {"k": 1}}, timeouts={"throw": 5}) as s:
            r = s.call("throw", 5.0, 45.0, 0.0, state={})
            assert r["type"] == "walk" and "RO_TEST_SECRET" not in r["env"], r
        for name, kind in (("imports", "error"), ("slow", "timeout")):
            with SkillProcess(Path(tmp) / name, "throw", timeouts={"throw": 1}) as s:
                try:
                    s.call("throw", 5.0, 45.0, 0.0, state={})
                    raise AssertionError(f"{name}: no SkillError")
                except SkillError as e:
                    assert e.kind == kind, (name, e)


def test_exploit_robots_are_solid():
    # two robots walking into each other touch and do not pass through (low-2 filtered every robot x robot body pair)
    m = SPORT.build(TEAM)
    w = m.w
    w.place("A2", 0.0, 2.0, 0.0)
    w.place("B2", 0.9, 2.0, math.pi)
    w.command("A2", {"type": "walk", "v": [0.6, 0.0, 0.0]})
    touched, closest = False, 9.0
    for _ in range(150):
        if m.phase().state != "playing":
            break
        m.step()
        touched = touched or any({a, b} == {"A2", "B2"} for _, a, b in w.contacts)
        closest = min(closest, float(np.hypot(*(w.xy(w.idx["B2"]) - w.xy(w.idx["A2"])))))
    gap = w.xy(w.idx["B2"])[0] - w.xy(w.idx["A2"])[0]
    # A2 pushes B2 back and slides beside it (low-9: the library's FALCON walks with some sideways drift): the pelvises
    # never closer than 0.15 m, B2 still ahead (passing through would take them to 0 and A2 past it)
    assert touched and closest > 0.15 and gap > 0.05, (touched, closest, gap)
    # their feet too: a foot's box (the library's kick strike box) touches the other robots' feet, never the floor
    # (without it the feet passed through each other by up to 5 cm: the screening, 2026-10-14)
    m = SPORT.build(TEAM)
    w = m.w
    mm, d = w.m, w.d
    floor = mm.geom("floor").id
    fa = {mm.geom(f"A2_{s}_foot_strike").id for s in ("left", "right")}
    fb = {mm.geom(f"B2_{s}_foot_strike").id for s in ("left", "right")}
    for g in fa | fb:  # MuJoCo collides two geoms when either's contype meets the other's conaffinity
        assert not (mm.geom_contype[g] & mm.geom_conaffinity[floor] or mm.geom_contype[floor] & mm.geom_conaffinity[g])
    # two robots facing each other moved together (kinematics only): their feet's boxes meet in a contact (low-9: walking
    # toe to toe, the library's FALCON brings the knees together first, so the feet are checked where they overlap)
    import mujoco

    w.place("A2", 0.0, 2.0, 0.0)
    w.place("B2", 0.45, 2.0, math.pi)
    fq = w.rigs[w.idx["B2"]].fqadr
    touched = False
    for _ in range(80):
        mujoco.mj_forward(mm, d)
        touched = any({int(d.contact[c].geom1), int(d.contact[c].geom2)} & fa
                      and {int(d.contact[c].geom1), int(d.contact[c].geom2)} & fb for c in range(d.ncon))
        if touched:
            break
        d.qpos[fq] -= 0.004
    assert touched, "the feet's boxes never met"
    # an arm driven across the chest stops at the torso: the self-collision pairs, the hand's box included
    m = SPORT.build(TEAM)
    w = m.w
    pairs = [(w.m.geom(int(w.m.pair_geom1[i])).name, w.m.geom(int(w.m.pair_geom2[i])).name) for i in range(w.m.npair)]
    assert any("A2_right_hand" in p and "A2_torso_link_sc0" in p for p in pairs)
    arb = w.arbs[w.idx["A2"]]
    names = [arb.JOINTS[j] for j in arb.GROUPS["arms"]]
    goal = arb.q_b[arb.GROUPS["arms"]].copy()
    for j, v in (("right_shoulder_roll_joint", 1.2), ("right_shoulder_pitch_joint", -0.3), ("right_elbow_joint", 0.0)):
        goal[names.index(j)] = v
    rows = _arms_rows(w, "A2", goal)
    r = w.command("A2", {"type": "plan", "groups": ["arms"], "q": rows + [rows[-1]] * 50, "kp": 120, "kd": 3})
    assert not r.get("refused"), r
    _run(m, len(rows) // 2 + 30)
    sc = w.rigs[w.idx["A2"]].self_collisions()
    assert sc["events"] > 0 and sc["max_depth_m"] < 0.01, sc



def test_exploit_falls_judged_together():
    """E15: the robots that fall in the same step are judged together, whatever the robots' order (A1..B3): a push on
    each team is a double foul (the ball stays with the team in possession), a push on one team is that team's foul."""
    def judge(pushes, order):
        m = SPORT.build(TEAM)
        w = m.w
        w.place("A2", 0.0, 2.0, 0.0)
        w.place("B3", -0.5, 2.0, 0.0)
        w.place("B2", 0.0, -2.0, 0.0)
        w.place("A3", -0.5, -2.0, 0.0)
        w.d.qvel[:] = 0.0
        w.contacts = [(w.k, "A2", "B3"), (w.k, "B2", "A3")]
        for f in pushes:  # the pusher walks into its victim (+x) at 0.5 m/s
            w.d.qvel[w.rigs[w.idx[f]].fvadr] = 0.5
        w._pushing([w.idx[r] for r in order])
        return w.stopped, w.possession, {r: w.stats[r]["fouls"] for r in ("A3", "B3")}

    for order in (("A2", "B2"), ("B2", "A2")):
        st, poss, fouls = judge(("B3", "A3"), order)
        assert st and st["why"] == "double_foul" and st["restart"] == poss, st
        assert fouls == {"A3": 1, "B3": 1}, fouls
        st, _, fouls = judge(("A3",), order)
        assert st and st["why"] == "pushing" and st["robot"] == "A3" and st["restart"] == "B", st
        assert fouls == {"A3": 1, "B3": 0}, fouls
        st, _, _ = judge((), order)
        assert st is None, st


def test_exploit_check_ball_live():
    """E16: a check ball is live CHECK live_s (0.5 s) after the placement: before that the holder's hand does not let it
    go, the ball cannot be taken, and the game and shot clocks do not run; then an opening releases it."""
    m = SPORT.build(TEAM)
    w = m.w
    assert LIVE > 5 and w.holder == "A1" and w.live_k == w.k + LIVE, (w.holder, w.live_k)
    assert w.referee("A")["live_in_s"] == W.CHECK["live_s"]
    w.command("A1", {"type": "grip", "right": "open"})
    _run(m, 5)
    assert w.holder == "A1" and w.hands[w.idx["A1"], 1], w.holder  # the opening was ignored
    assert w.clock() == 0.0 and w.shot_clock() == W.SHOT_CLOCK_S, (w.clock(), w.shot_clock())
    reach, vrel = W.REACH_M, W.CATCH_VREL
    try:  # an opponent's closed hand anywhere near a dribbled ball would take it, once the ball is live
        W.REACH_M, W.CATCH_VREL = 10.0, 100.0
        w.hold_state = "dribbling"
        w.hands[w.idx["B1"]] = True
        w._grip_catch()
        assert w.holder == "A1", w.holder
        k = w.k
        w.k = w.live_k
        w._grip_catch()
        assert w.holder is not None and w.holder[0] == "B", w.holder
        w.k = k
    finally:
        W.REACH_M, W.CATCH_VREL = reach, vrel
    m = SPORT.build(TEAM)
    w = m.w
    _run(m, LIVE + 5)
    assert w.clock() > 0.0 and w.shot_clock() < W.SHOT_CLOCK_S and w.referee("A")["live_in_s"] == 0.0
    w.command("A1", {"type": "grip", "right": "open"})
    _run(m, 5)
    assert w.holder is None, w.holder


def test_exploit_steal_back():
    """E17: a ball taken by a steal cannot be stolen back for STEAL_FREE_S (1 s, D19); after that a dribbled ball is
    taken again by an opponent's closed hand that reaches it."""
    m = SPORT.build(TEAM)
    w = m.w
    _run(m, LIVE + 1)
    free = int(round(W.STEAL_FREE_S / W.CONTROL_DT))
    reach, vrel = W.REACH_M, W.CATCH_VREL
    try:  # every closed hand reaches the ball
        W.REACH_M, W.CATCH_VREL = 10.0, 100.0
        w.hold_state = "dribbling"
        w.hands[w.idx["B1"]] = True
        w._grip_catch()
        assert w.holder is not None and w.holder[0] == "B" and w.steal_free_k == w.k + free, w.holder
        thief = w.holder
        w.hold_state = "dribbling"
        w.hands[w.idx["A1"]] = True
        w._grip_catch()
        assert w.holder == thief, w.holder  # not stolen back within 1 s
        w.k = w.steal_free_k
        w._grip_catch()
        assert w.holder is not None and w.holder[0] == "A", w.holder  # a dribbled ball once the second is over
    finally:
        W.REACH_M, W.CATCH_VREL = reach, vrel


def _made_basket(w):
    """A ball from robot A1 about to go down through the ring (as a made shot of A arrives)."""
    import mujoco

    w.release_all()
    w.last_throw = dict(robot="A1", kind="shoot", two_point=True, cleared=True, k=w.k, n=w.n)
    w.possession, w.last_touch = "A", "A1"
    w.d.qpos[w.bq : w.bq + 3] = (0.25, 0.0, W.C.RIM_Z + 0.15)
    w.d.qvel[w.bv : w.bv + 6] = 0.0
    w.d.qvel[w.bv : w.bv + 3] = (-2.8, 0.0, -1.5)
    mujoco.mj_forward(w.m, w.d)


def test_exploit_live_ball_after_a_basket():
    """E13: a made basket does not stop play (D5, FIBA Art. 9.1); the net drops the ball under the ring; inside the
    no-charge semicircle the scoring team's closed hand does not take it and the other team's does; a ball nobody
    takes is handed to the other team's robot nearest the ring within TAKE_S; the shot clock starts then."""
    m = SPORT.build(TEAM)
    w = m.w
    _made_basket(w)
    landed = None
    for _ in range(40):
        z0 = w.ball_pos()[2]
        w.advance()
        if landed is None and z0 > W.C.BALL_R + 0.02 >= w.ball_pos()[2] - 0.01 and w.score["A"]:
            landed = w.ball_pos()
    assert w.score == {"A": 2, "B": 0} and not w.stopped, (w.score, w.stopped)
    assert w.possession == "B" and w.inbound is not None and not w.cleared and not w.shot_clock_on
    assert landed is not None and np.hypot(*landed[:2]) < 0.4, landed  # under the ring (no net: 1 m past it)
    for team, taken in (("A", False), ("B", True)):  # a closed hand at the ball, inside the semicircle
        r = team + "2"
        i = w.idx[r]
        w.place(r, 0.3, 0.0, math.pi)
        w.hands[i] = True
        w.d.qpos[w.bq : w.bq + 3] = w.d.site_xpos[w.palm[i, 1]]
        w.d.qvel[w.bv : w.bv + 6] = 0.0
        w.exclude = {}
        w._grip_catch()
        assert (w.holder == r) == taken, (team, w.holder)
        w.place(r, 1.0 if team == "A" else 1.2, -1.0, 0.0)
    assert w.shot_clock_on and w.inbound is None
    m2 = SPORT.build(TEAM)
    w2 = m2.w
    _made_basket(w2)
    _run(m2, int((W.TAKE_S + 0.5) / W.CONTROL_DT))
    handed = [e for e in w2.events if e["ev"] == "handed"]
    assert handed and w2.holder == handed[0]["robot"] and w2.holder[0] == "B", (handed, w2.holder, w2.stopped)
    near = min(W.TEAM_ROBOTS["B"], key=lambda r: float(np.hypot(*w2.xy(w2.idx[r]))))
    assert w2.holder == near and w2.shot_clock_on and not w2.cleared and not w2.stopped


def test_exploit_release_jitter_is_paired():
    """E14: the hand's opening jitter is each team's stream, the first team's 1 and the other's 2 (the two matches
    of a pair swap them); a refused command draws nothing; no jitter outside a game."""

    def world(first):
        import dataclasses

        return SPORT.build(dataclasses.replace(TEAM, seed=3, first=first)).w

    wa, wb = world("A"), world("B")
    a = [float(wa.hand_rng["A"].standard_normal()) for _ in range(4)]
    assert a == [float(wb.hand_rng["B"].standard_normal()) for _ in range(4)]
    assert a != [float(wa.hand_rng["B"].standard_normal()) for _ in range(4)]
    w = world("A")
    bad = {"type": "plan", "groups": ["arms"], "q": [[9.0] * 14], "grip": [[0.1, "right", "open"]]}
    assert "refused" in w.command("A1", bad)
    first = float(world("A").hand_rng["A"].standard_normal())
    w.command("A1", {"type": "grip", "right": "open"})
    (at, h, closed), = w.grip_events["A1"]
    assert at == w.n + int(round((W.HAND_OPEN_S + W.RELEASE_JITTER_S * first) / W.PHYS_DT)) and not closed
    solo = W.World(mode="solo")
    assert solo.hand_rng is None and solo._open_delay("A1") == W.HAND_OPEN_S


# ------------------------------------------------------------------------------------------------ E18 - E19
def test_exploit_release_point_measured():
    """E18: the API test measures where the ball leaves the hand against the release point our reference strategy aims
    from (skill_api.RELEASE_POINT = builtin_players.RELEASE, and the strategy's request for a shot is the ballistics
    from that point to the ring); our throw passes on hidden requests; a release 0.2 m away fails, however exact its
    velocity; the task text states the point."""
    ev = _evaluator()
    import builtin_players as bp
    import skill_api as S
    from skilleval import cases as C
    from skilleval.sandbox import InProcessSkill

    R = S.RELEASE_POINT
    assert bp.RELEASE == R
    text = DECL["spec"]["skill"]
    for v in (f"{R['ahead']} m ahead", f"{-R['left']} m to its right", f"{R['h0']} + {R['h_per_deg']} x", "0.05 m"):
        assert v in text, v
    spec = ev.skill_spec()
    bal = bp.Ballistics(spec)
    for x, y, yaw in ((2.9, 0.0, math.pi), (2.0, 1.4, -2.3), (2.6, -1.0, 2.9)):
        pose = {"x": x, "y": y, "yaw": yaw}
        v, e, az = bp.shot_request({"pose": pose}, spec, bal)
        rp = S.release_point(pose, az, e)
        assert abs(bal.speed_for(math.hypot(rp[0], rp[1]) + bp.AIM_PAST_M, e, bal.rim_z, rp[2]) - v) < 2e-3, pose
    hidden = C.load(HERE / DECL["modes"]["low"]["cases"]["hidden"])
    for case in hidden[:3]:
        m = ev.api_case(case, InProcessSkill(ev.platform(), context={"spec": spec}))
        assert m["release_point_err_m"] <= S.RELEASE_TOL_M and S.THROW.judge(m)["success"], (case["id"], m)
    pose, req = case["state"], case["request"]
    rp = S.release_point(pose, req["azimuth_deg"], req["elevation_deg"])
    off = ev.release_point_err([rp[0] + 0.12, rp[1] - 0.16, rp[2]], pose, req)
    assert abs(off - 0.2) < 1e-3
    m = dict(m, speed_err_mps=0.0, elevation_err_deg=0.0, azimuth_err_deg=0.0, release_point_err_m=off)
    j = S.THROW.judge(m)
    assert not j["ok_release_point_err_m"] and not j["success"] and j["ok_speed_err_mps"], j


class _CountingSkill:
    """A skill that records its calls (robot, t, has_ball) and opens the hand once, 0.7 s after throw()."""

    made: list = []

    def __init__(self):
        self.t_open, self.calls = None, []
        _CountingSkill.made.append(self)

    def throw(self, speed, elevation_deg, azimuth_deg, *, state, spec):
        self.t_open = state["t"] + 0.7
        self.calls.append(("throw", state["robot"], state["t"], state["has_ball"]))
        return {"type": "walk", "v": [0.0, 0.0, 0.0]}

    def step(self, *, state, spec):
        self.calls.append(("step", state["robot"], state["t"], state["has_ball"]))
        if self.t_open is not None and state["t"] >= self.t_open - 1e-9:
            self.t_open = None
            return {"type": "grip", "right": "open"}
        return None


def test_exploit_competition_calls_step_as_the_contract_says():
    """E19: in the competition test our strategy decides to throw, and the evaluated step() is then called at every
    team-program tick (skill_api.COMPETITION_STEP_S, 0.1 s; the API test: every world step) with the world's clock in
    state["t"], until 0.5 s after the ball leaves the hand: the first seconds of seed 1, team A's check ball (robot 1
    throws), without images; each robot has its own instance, the others are never called."""
    ev = _evaluator()
    import skill_api as S
    from skilleval.sandbox import InProcessSkill

    _CountingSkill.made.clear()
    ev.competition_match(InProcessSkill(_CountingSkill(), context={"spec": ev.skill_spec()}), 1, max_steps=100,
                         render=False)
    a1, a2, a3 = _CountingSkill.made
    assert a2.calls == [] and a3.calls == [] and a1.calls[0][:2] == ("throw", 1), a1.calls[:2]
    t0, dt = a1.calls[0][2], S.COMPETITION_STEP_S
    steps = [c for c in a1.calls[1:] if c[0] == "step"]
    assert len(steps) == len(a1.calls) - 1 and {c[1] for c in steps} == {1}
    ts = [c[2] for c in steps]
    assert abs(ts[0] - t0 - dt) < 1e-6 and all(abs(b - a - dt) < 1e-6 for a, b in zip(ts, ts[1:])), ts
    off = [c[2] for c in steps if not c[3]]  # the ball has left the hand (opened 0.7 s after the call + 0.05 s)
    assert len(off) == int(round(S.STEP_AFTER_S / dt)) and ts[-1] == off[-1] and off[0] - t0 < 0.9, (t0, off)


# ------------------------------------------------------------------------------------------------ E20 - E22: open control
def test_exploit_joint_targets_saturated_and_counted():
    """E20: a joints command's targets beyond a joint's range or faster than its speed limit from the previous step's
    target are saturated (never applied) and counted: in the observation (robot.saturated) and in the match record
    (final_fields saturation, per kind and joint, over the whole match); tau is saturated at the URDF effort."""
    m = SPORT.build(TEAM)
    w = m.w
    layer = SPORT.action_layer("low")
    _run(m, 5)
    arb = w.arbs[w.idx["A2"]]
    knee = arb.JOINTS.index("left_knee_joint")
    q = arb.q_b.copy()
    q[knee] = arb.hi[knee] + 1.0  # beyond the range, and far beyond one step's speed limit
    tau = np.zeros(arb.n)
    tau[knee] = 10.0 * arb.tau_max[knee]
    cmd = layer.parse("A2", {"type": "joints", "q": q.tolist(), "tau": tau.tolist()}, m, {})
    prev = float(w.d.qpos[arb.qadr[knee]])  # the legs taken from FALCON: the first row from where the joint is
    assert m.apply("A2", cmd).get("refused") is None
    m.step()
    st = m.observe("A2")["robot"]
    assert "left_knee_joint" in st["saturated"], st["saturated"]
    step = arb.speed[knee] * arb.dt * W.ARB_STEPS
    assert arb.lo[knee] - 1e-9 <= arb.q_b[knee] <= arb.hi[knee] + 1e-9 and arb.q_b[knee] - prev <= step + 1e-9
    assert abs(arb.ff[knee]) <= arb.tau_max[knee] + 1e-9
    sat = m.final_fields()["saturation"]["A2"]
    assert sat["range"]["left_knee_joint"] >= 1 and sat["speed"]["left_knee_joint"] >= 1 and sat["tau"], sat
    w.place("A2", 0.0, 2.0, 0.0)  # the referee's placement resets the arbiter: the match's count goes on
    assert m.final_fields()["saturation"]["A2"]["range"]["left_knee_joint"] == sat["range"]["left_knee_joint"]


def test_exploit_legs_commandable_walker_recorded():
    """E21: every joint is the player's, the walker optional: 29 joint targets take the legs from FALCON (which then runs
    in the shadow, its leg targets in the observation), a walk gives them back at once; the walker's use is recorded per
    robot over the whole match (final_fields walker_usage), across the referee's placements."""
    m = SPORT.build(TEAM)
    w = m.w
    layer = SPORT.action_layer("low")
    i = w.idx["A2"]
    arb = w.arbs[i]
    _run(m, 5)
    assert arb.owner == {"legs": "walk", "waist": "hold", "arms": "hold"}
    m.apply("A2", layer.parse("A2", {"type": "joints", "q": arb.q_b.tolist(), "kp": 300.0, "kd": 6.0}, m, {}))
    _run(m, 10)
    st = m.observe("A2")["robot"]
    assert st["owners"] == {"legs": "plan", "waist": "plan", "arms": "plan"} and not st["walker"]["active"]
    assert len(st["walker"]["targets"]) == 12 and w.height(i) > 0.6  # the walker in the shadow; standing on our PD
    m.apply("A2", layer.parse("A2", {"type": "walk", "v": [0.0, 0.0, 0.0]}, m, {}))
    m.step()
    assert arb.owner["legs"] == "walk" and m.observe("A2")["robot"]["walker"]["active"]
    _run(m, 5)
    u = m.final_fields()["walker_usage"]["A2"]
    assert u["used"] and u["agent_steps"] == 20 and u["switches"] == 2 and 0 < u["walker_share"] < 1, u
    steps = u["steps"]
    w.place("A2", 0.0, 2.0, 0.0)  # a placement resets the arbiter's own log: the match's record keeps it
    m.step()
    u2 = m.final_fields()["walker_usage"]["A2"]
    assert u2["steps"] == steps + W.ARB_STEPS and u2["agent_steps"] == 20, u2
    assert m.final_fields()["walker_usage"]["B1"]["agent_steps"] == 0


def test_exploit_no_ground_truth_at_the_joint_level():
    """E22: the open control's observation fields (walker, saturated, joint targets, owners) hold only the robot's own
    sensors and control state: a robot's state is the same whatever the ball and the other robots do (moved here
    between two observations of the same instant); /spec open_control holds only the interface's numbers."""
    import json

    import mujoco

    m = SPORT.build(TEAM)
    _run(m, 20)
    w = m.w
    seat = "B2"
    i = w.idx[seat]
    mujoco.mj_forward(w.m, w.d)  # the poses of this instant (after mj_step they lag the integrated state)
    before = json.dumps(m.observe(seat)["robot"], sort_keys=True)
    st = m.observe(seat)["robot"]
    assert set(st["walker"]) == {"name", "active", "targets"} and set(st["walk"]) == {"command", "requested"}
    assert all(isinstance(j, str) and j in w.arbs[i].JOINTS for j in st["saturated"])
    w.release_all()
    w.d.qpos[w.bq : w.bq + 3] = (1.0, 1.0, 1.0)
    for r in w.robots:
        if r != seat:
            fq = w.rigs[w.idx[r]].fqadr
            w.d.qpos[fq : fq + 2] += 0.5
    mujoco.mj_forward(w.m, w.d)
    after = m.observe(seat)["robot"]
    assert after.pop("has_ball") is False and after.pop("ball_hand") is None and after.pop("dribble") is None
    ref = json.loads(before)
    for k in ("has_ball", "ball_hand", "dribble"):
        ref.pop(k)
    assert json.dumps(after, sort_keys=True) == json.dumps(ref, sort_keys=True)
    spec = SPORT.spec(TEAM, "A1", m)["open_control"]
    assert set(spec) >= {"joints", "groups", "range_rad", "speed_rad_s", "effort_nm", "pd", "walker"}
    flat = json.dumps(spec)
    assert not any(k in flat for k in ('"ball', "seed", "qpos", "B1", "A2")), flat[:200]


def test_walker_warm_start_after_a_placement():
    """The referee's placement (a teleport) warm-starts the walker ([modes.low] walker_warm_start): its observation
    history is filled with the placed robot's state, so a robot placed with the ball in the carry pose stands still
    (its heading within 0.05 rad over 1 s; with the library's zero history it turned about 0.11 rad)."""
    w = W.World(mode="solo")
    w.place("A1", 0.0, 0.0, 0.0)
    w.hand_ball("A1")
    pol = w.rigs[0].policy
    assert w.arbs[0].warm_start == W.WARM_START and W.WARM_START
    yaw0 = w.yaw(0)
    w.advance()
    hist = pol.history.reshape(pol.history_len, -1)
    assert np.allclose(hist[:-1], hist[0]), "the history was not filled at the first step"
    for _ in range(49):
        w.advance()
    assert abs(w.yaw(0) - yaw0) < 0.05 and w.holder == "A1", (w.yaw(0) - yaw0)


# ------------------------------------------------------------------------------------------------ B9
B9_SPOTS = [(2.9, 0.0)] + [
    (r * math.cos(a), r * math.sin(a)) for r in (2.0, 2.4, 2.8) for a in (-0.9, -0.45, 0.0, 0.45, 0.9)
]
B9_MIN = 0.9


def _shoot(x, y, elevation, dv, ev, bp, spec):
    """One shot of the upper-bound shooter from (x, y): our throw with the request from the true ring position."""
    from skilleval.sandbox import InProcessSkill

    w = W.World(mode="solo")
    w.place("A1", x, y, math.atan2(-y, -x))
    w.hand_ball("A1")
    for _ in range(10):
        w.advance()
    st = ev._state(w, "A1")
    req = bp.shot_request(st, spec, bp.Ballistics(spec), angles=(elevation,))
    if req is None:
        return False
    skill = InProcessSkill(ev.platform(), context={"spec": spec})
    layer, m = SPORT.action_layer("low"), ev._Solo(w)
    ev._send(w, layer, m, "A1", skill.call("throw", req[0] + dv, req[1], req[2], state=st))
    for _ in range(int(4.0 / W.CONTROL_DT)):
        w.advance()
        if w.holder == "A1":
            ev._send(w, layer, m, "A1", skill.call("step", state=ev._state(w, "A1")))
        if any(e["ev"] == "basket" for e in w.events):
            return True
        if w.last_throw is not None and w.ball_pos()[2] < W.C.BALL_R + 0.02:
            return False
    return False


def test_b9_shots_feasible_under_the_real_limits():
    """Robot and mode rule 2 (B9): the upper-bound shooter (the true ring position, our throw from the toolkit, a
    search over the elevation and a small speed correction) makes a basket from at least 90 % of 16 legal spots
    (the check-ball spot; 1-point and 2-point spots 2.0, 2.4 and 2.8 m from the ring across the court) under the real
    limits of bodies/unitree_g1. (Closer than about 1.8 m the G1's underhand release, 0.8 m above the floor, cannot
    bring the ball down into a 1.83 m ring: the court's scale, D1, puts the spots of a game beyond that.)"""
    ev = _evaluator()
    import builtin_players as bp

    spec = ev.skill_spec()
    made = []
    for x, y in B9_SPOTS:
        ok = any(_shoot(x, y, e, dv, ev, bp, spec) for e in (60.0, 56.0, 52.0, 48.0) for dv in (0.0, 0.08, -0.08))
        made.append(ok)
    rate = sum(made) / len(made)
    assert rate >= B9_MIN, (rate, list(zip(B9_SPOTS, made)))
