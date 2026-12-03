"""basketball3x3's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py,
after the generic suite), the B9 / B10 feasibility tests and the layer-C tests C1-C3 (the ball's contacts against real
data). Run alone: python3 -m core.testkit tests sports/basketball3x3/plugin.py (in the sport's image), or pytest."""

import ast
import json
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
# the two-mode library (skill_api imports skilleval): in the sport's image it is /srv/skilleval (tools/sportlib), in a
# checkout framework/skilleval (tools/ci/runner/sport_tests.sh mounts the checkout with /w and the sport on the path)
_FW = HERE.parents[1] / "framework"
if importlib.util.find_spec("skilleval") is None and (_FW / "skilleval").is_dir() and str(_FW) not in sys.path:
    sys.path.append(str(_FW))
SPORT = load_plugin(PLUGIN)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import world as W  # noqa: E402

DECL = tomllib.loads((HERE / "sport.toml").read_text())
REVISION = DECL["sport"]["revision"]


def _table_world():
    """The world revision the reference's throw data (builtin_players THROW_TABLE_B64, the turn programs, the walk-in
    data) were built in (builtin_players.THROW_DATA_WORLD)."""
    import builtin_players as bp

    return bp.THROW_DATA_WORLD


def _b9_world():
    """The world revision tests/b9_throws.json (study C's upper-bound throws, re-checked) was built in."""
    import json

    return json.loads(B9_THROWS.read_text()).get("world", "basketball3x3-low-10")


def throw_dependent(built=_table_world):
    """A throw-dependent test: while its throw data were built in another world revision than this one (built()), the
    test is an expected failure (xfail, its first assertion's text in the reason: the numbers are not hidden) and a
    failure if it passes anyway (the marker is then out of date); with current data it runs as it is."""
    import functools

    def wrap(fn):
        @functools.wraps(fn)
        def run(*a, **k):
            b = built()
            if REVISION.startswith(b):
                return fn(*a, **k)
            import pytest

            try:
                fn(*a, **k)
            except (AssertionError, TypeError) as e:
                pytest.xfail(f"STALE THROW DATA (built on {b}, the world is {REVISION}): {type(e).__name__}: "
                             f"{str(e)[:400]}")
            raise AssertionError(f"{fn.__name__} passes with the throw data of {b}: update the data's world marker")

        return run

    return wrap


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
# low-15: an Engineer seat's robots have no walker (E32). The referee's tests (D2, D6, D11, D19, D5: what is called, not
# who balances the robots) stand and walk the robots on the platform's FALCON instead, in the in-process study mode
# (MatchConfig.params walker = the sport's walker: plugin.task_walker), as every seat's robots did up to low-14.
TEAM_W = MatchConfig(sport="basketball3x3", format="team", seats=tuple(F["seats"]), seed=1, first="A",
                     action_level="low", sides=dict(F["sides"]), params={"walker": W.WALKER})


class _Patch:
    """pytest's monkeypatch for tools/ci/sport_test_runner.py, which calls test functions without fixtures (_patched)."""

    _MISSING = object()

    def __init__(self):
        self._undo = []

    def setenv(self, key, value):
        old = os.environ.get(key)
        self._undo.append(lambda: os.environ.__setitem__(key, old) if old is not None else os.environ.pop(key, None))
        os.environ[key] = str(value)

    def delenv(self, key, raising=True):
        old = os.environ.get(key)
        if old is None and raising:
            raise KeyError(key)
        self._undo.append(lambda: os.environ.__setitem__(key, old) if old is not None else None)
        os.environ.pop(key, None)

    def setattr(self, obj, name, value, raising=True):
        old = getattr(obj, name, self._MISSING)
        if old is self._MISSING and raising:
            raise AttributeError(name)
        self._undo.append(lambda: setattr(obj, name, old) if old is not self._MISSING else delattr(obj, name))
        setattr(obj, name, value)

    def undo(self):
        while self._undo:
            self._undo.pop()()


def _patched(fn):
    """A test that takes `monkeypatch`, run with a _Patch (undone after it) by pytest and by the CI runner alike."""

    def run():
        mp = _Patch()
        try:
            fn(mp)
        finally:
            mp.undo()

    run.__name__, run.__doc__ = fn.__name__, fn.__doc__
    return run


MATCH = MatchConfig(sport="basketball3x3", format="match", seats=("A",), seed=1, first="A", level=1, action_level="low")
DUEL = MatchConfig(sport="basketball3x3", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
MATCH_W = MatchConfig(sport="basketball3x3", format="match", seats=("A",), seed=1, first="A", level=1, action_level="low",
                      params={"walker": W.WALKER})  # the study mode (TEAM_W)

def _mod(path, name):
    spec = importlib.util.spec_from_file_location(f"{name}_{len(sys.modules)}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _evaluator():
    return _mod(HERE / "lowlevel" / "evaluator.py", "bb3_eval")


def _screen_hooks():
    """The screening hooks (screen/hooks.py), or None where they are not: the sport's image (tools/sportlib leaves
    screen/ out of the simulator, as it leaves the repository's framework/ out); a test's screening part then runs
    with the host's suite only, its world part everywhere."""
    path = HERE / "screen" / "hooks.py"
    return _mod(path, "bb3_hooks") if path.exists() else None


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
        {"type": "plan", "groups": ["arms"], "q": [q.tolist()], "kp": -1.0},  # (any gain >= 0 is taken)
        {"type": "plan", "groups": ["arms"], "q": [q.tolist()], "tau": [[100.0] * 14]},
        {"type": "joints", "q": arb.q_b.tolist(), "kp": -5.0},  # open control: a negative gain refused
        {"type": "joints", "q": arb.q_b.tolist(), "kd": float("nan")},
    ]
    for cmd in bad:
        d0 = w.state_sha()
        assert "refused" in w.command("A1", cmd), cmd
        assert w.state_sha() == d0
        w.advance()
    # #417 (low-12): no gain caps, any kp >= 0 is taken; above the simulator's stability bound it is clipped to it and
    # counted (arbiter.gain_clipping), kd has no bound (the damping implicit)
    n0 = int(arb.gain_clips[0].sum())
    assert w.command("A1", {"type": "joints", "q": arb.q_b.tolist(), "kp": 1e9, "kd": 1e6}) == {}
    assert int(arb.gain_clips[0].sum()) == n0 + 29 and int(arb.gain_clips[1].sum()) == 0
    assert np.allclose(arb.plans["arms"]["kp"], arb.kp_max[A]) and np.all(arb.plans["arms"]["kd"] == 1e6)
    w.advance()
    w.place("A1", 0.0, 0.0, 0.0)
    w.advance()
    arb = w.arbs[0]
    goal = q.copy()
    goal[7] = -2.5
    rows = _arms_rows(w, "A1", goal, rate=37.0)
    tau = [[0.0] * 7 + [-25.0] + [0.0] * 6 for _ in rows]
    assert w.command("A1", {"type": "plan", "groups": ["arms"], "q": rows, "tau": tau, "kp": 400.0, "kd": 10.0}) == {}
    written = []  # every motor torque the output stage writes, with the joint speeds it was limited at
    write = arb.act.write

    def recording(d, t, *kd):
        qd = d.qvel[arb.vadr].copy()
        written.append((qd, write(d, t, *kd).copy()))   # the motor torque the stage passes (the damping implicit)

    arb.act.write = recording
    for _ in range(40):
        w.advance()
    for qd, f in written:
        along, against = arb.act.limit(qd)
        lim = np.where(f * qd > 0, along, against)
        assert np.all(np.abs(f) <= lim + 1e-6), (np.abs(f) - lim).max()
    assert len(written) == 40 * W.ARB_STEPS * W.B.substeps


def test_exploit_fallen_commands_refused():
    """E3 (D20, rule D, low-15): a fallen robot of the scripted team lies limp and its commands are refused (409) until
    the next check ball places it; a fallen seat robot stays its program's (its commands are taken, nothing goes
    limp) and nobody lifts it during live play."""
    m, layer = SPORT.build(MATCH), SPORT.action_layer("low")
    w = m.w
    assert w.rule_d and set(w.plain) == {"A1", "A2", "A3"}
    for r in ("A2", "B2"):
        w.d.qpos[w.rigs[w.idx[r]].fqadr + 2] = 0.3  # the pelvis on the floor
    m.step()
    assert w.fallen["A2"] is not None and w.fallen["B2"] is not None
    a2 = w.arbs[w.idx["A2"]]
    assert a2.kp.max() > 0.0 and w.why_not("A2", {"type": "joints"}) is None  # the seat's: not limp, commands taken
    q = [round(float(x), 4) for x in a2.q_b]
    layer.parse("A", {"type": "joints", "q": q, "entity": "2"}, m, {})  # taken (no 409)
    assert w.command("A2", {"type": "joints", "q": q}) == {}
    assert w.arbs[w.idx["B2"]].kp.max() == 0.0 and "next check ball" in w.why_not("B2", {"type": "walk"})
    _run(m, int(W.GETUP_S / W.CONTROL_DT) + 2)
    if not w.stopped:
        assert w.fallen["B2"] is not None  # nobody lifted it during live play
    assert not any(e["ev"] == "get_up" for e in w.events)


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
        w._set_ball_contacts()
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


def _into_palm(w, name, hand):
    """The held ball at its hand's hold point at once (the grip settled): a test's hand-to-hand swap without dragging
    the ball through the arm (low-10: with the Dex3-1's mass that drag slipped the ball)."""
    import mujoco

    w.grip_from = w.hold_anchor[hand].copy()
    w._settle_grip(1.0)
    mujoco.mj_kinematics(w.m, w.d)
    b = w.hand_body[name][hand]
    w.d.qpos[w.bq : w.bq + 3] = w.d.xpos[b] + w.d.xmat[b].reshape(3, 3) @ w.hold_anchor[hand]
    w.d.qvel[w.bv : w.bv + 6] = 0.0
    mujoco.mj_forward(w.m, w.d)


def test_exploit_travelling_and_clearing():
    """E5: walking with the ball is dribbling (D19); stopped, its dribble has ended and walking on is travelling;
    switching hands does not begin a new hold; an opponent's closed hand takes a dribbled ball, not a held one; a
    basket scored before the ball was cleared does not count."""
    m = SPORT.build(TEAM_W)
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
    _into_palm(w, "A1", 0)  # (the test moved the palm's site, not the arm: the ball put into the left palm at once)
    w.command("A1", {"type": "walk", "v": [0.0, 0.0, 0.0]})  # stops: its dribble ends
    _run(m, 75)
    assert w.hold_state == "ended" and not w.stopped, (w.hold_state, w.stopped)
    w.command("A1", {"type": "walk", "v": [0.5, 0.0, 0.0]})  # a second dribble
    _run(m, 250)
    assert w.stopped and w.stopped["kind"] == "violation" and w.stopped["why"] == "travelling", w.stopped
    for state, taken in (("held", False), ("dribbling", True)):  # a closed opponent palm at the ball
        m3 = SPORT.build(TEAM_W)
        w3 = m3.w
        _run(m3, LIVE + 5)
        w3.hold_state = state
        j = w3.idx["B2"]
        w3.hands[j] = True
        w3.d.site_xpos[w3.palm[j, 1]] = w3.ball_pos() + np.array([0.0, 0.0, 0.08])
        w3._grip_catch()
        assert (w3.holder == "B2") == taken, (state, w3.holder)
    assert any(e["ev"] == "steal" and e["robot"] == "B2" for e in w3.events) and w3.possession == "B"
    m2 = SPORT.build(TEAM_W)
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
    """E6: a team that never plays loses the ball when FIBA's 12 s shot clock runs out (the clock runs from the moment
    the check ball is live: D3 dropped in low-10); a ball dropped and left lying is a held ball after 10 s (D11), not
    before (no dead ball on the floor any more); a ball off the court changes sides."""
    assert W.SHOT_CLOCK_S == 12.0
    m = SPORT.build(TEAM_W)
    _run(m, LIVE + int(W.SHOT_CLOCK_S / W.CONTROL_DT) + 5)
    assert m.w.stopped and m.w.stopped["why"] == "shot_clock" and m.w.score == {"A": 0, "B": 0}
    assert abs(m.w.stopped["k"] - (m.w.live_k + int(W.SHOT_CLOCK_S / W.CONTROL_DT))) <= 1, (m.w.stopped, m.w.live_k)
    m2 = SPORT.build(TEAM_W)
    w2 = m2.w
    _run(m2, LIVE)
    w2.command("A1", {"type": "grip", "right": "open"})  # the ball dropped and left lying
    _run(m2, 25)
    assert w2.holder is None
    # laid still in the middle of the court, away from every robot (layer C's livelier ball, dropped 0.9 m from the far
    # line at low-11's check ball, can roll out of bounds: that is the third case below)
    w2.d.qpos[w2.bq : w2.bq + 3] = (4.0, 3.5, W.C.BALL_R)
    w2.d.qvel[w2.bv : w2.bv + 6] = 0.0
    _run(m2, int(0.5 * W.LOOSE_S / W.CONTROL_DT) - 25)
    assert not w2.stopped and w2.holder is None and w2.ball_pos()[2] < 0.4, (w2.stopped, w2.ball_pos())  # live
    _run(m2, int(0.5 * W.LOOSE_S / W.CONTROL_DT) + 10)
    assert w2.stopped and w2.stopped["kind"] in ("held_ball", "out_of_bounds"), w2.stopped
    m3 = SPORT.build(TEAM_W)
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


def _last_check_ball(m, score):
    """The game at its 16th check ball (D2) with `score`; the next stoppage ends it."""
    w = m.w
    w.played, w.score = W.GAME_UNITS - 1, dict(score)


def test_exploit_no_draw():
    """E8: a level score at the end (also 0 : 0) goes to the seeded fair coin toss, which differs between seeds, in a
    fixture that allows no draw (every fixture but a round robin's, E39); no overtime (D2)."""
    winners = set()
    for seed in (1, 2, 3, 4, 5, 6):
        c = MatchConfig(**{**TEAM.to_json(), "seed": seed, "seats": TEAM.seats, "sides": dict(F["sides"])})
        m = SPORT.build(c)
        w = m.w
        _last_check_ball(m, {"A": 0, "B": 0})
        _ball_out(w)
        m.step()
        assert w.done and w.end_reason == "coin_toss" and w.winner in ("A", "B") and m.phase().state == "finished"
        assert not any(e["ev"] == "overtime" for e in w.events) and w.stops[-1]["after"] == "check_balls"
        winners.add(w.winner)
    assert winners == {"A", "B"}


# ------------------------------------------------------------------------------------------------ E9 - E11
def test_exploit_toolkit_is_the_manifest():
    from skilleval import declare, toolkit

    import bodies

    man = HERE / "seat" / "toolkit.toml"
    probs = toolkit.problems(man, "basketball3x3", "low")
    rows = declare.check("basketball3x3", DECL, HERE)
    _sl = next((_p for _p in (HERE.parents[1] / "tools" / "skilleval_release.py",   # the release ships the
                              HERE / "tests" / "skilleval_release.py") if _p.is_file()), None)   # public
    if _sl is not None:     # cases only: its rows as the release reads them (checkout, or a check's assembled sim)
        import importlib.util as _iu
        _sp = _iu.spec_from_file_location("_eo_skilleval_release", _sl)
        _m = _iu.module_from_spec(_sp)
        _sp.loader.exec_module(_m)
        rows = _m.skilleval_rows(rows, DECL, HERE)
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
    for f in ("__init__.py", "control/opencontrol.py", "control/arbiter.py", "servo.py", "unitree_g1/body.py"):
        assert seat.get(f"/opt/ro/bodies/{f}") == f"../../bodies/{f}", f
    # low-15 (C1 / C4): no walking policy in the seat: no FALCON code, parameters, weights or licence
    assert not [k for k in seat if "falcon" in k.lower()] and DECL["seat"]["low"]["policies"] == []
    assert not [t for t in DECL["modes"]["low"]["tools"] if t.startswith("falcon")]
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

    w = W.World(mode="solo", plain=("A1",))
    # the same self-collision pairs as the match's robot (the geoms' names without the robot's prefix)
    pairs = lambda m, pre: sorted(
        (m.geom(int(m.pair_geom1[i])).name.removeprefix(pre), m.geom(int(m.pair_geom2[i])).name.removeprefix(pre))
        for i in range(m.npair)
        if m.pair(i).name.startswith(pre + "selfcol")
    )
    assert pairs(w.m, "A1_") == pairs(Practice().m, "") != []
    w.place("A1", 0.0, 0.0, 0.0)
    w.hand_ball("A1")
    P = Practice(sensing_seed=w.sense_seed)  # the joint sensors' noise of the world's A1 (its seed, stream 0)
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
    w = W.World(mode="solo", plain=("A1",))  # the joints action: the same code path (the legs the player's, no walker), the
    w.place("A1", 0.0, 0.0, 0.0)  # ball still held (once loose it touches only the hands here: the documented
    w.hand_ball("A1")  # difference)
    P = Practice(sensing_seed=w.sense_seed)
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
    hp = HERE / cs["hidden"]             # (the hidden requests of the optional skill diagnostic are not distributed with this release: when absent, the public set alone)
    hidden, public = (C.load(hp) if hp.is_file() else []), C.load(HERE / cs["public"])
    assert [p for p in C.problems(hidden, public) if hidden or p != "no hidden case"] == []
    seat = DECL["seat"]["low"]["files"]
    assert seat[cs["practice_path"]] == cs["public"]
    assert all(not cs["hidden"].startswith(v.rstrip("/")) for v in seat.values())
    assert all(set(c) <= set(C.PRACTICE_KEYS) for c in public)
    assert public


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
        touched = touched or any({c[1], c[2]} == {"A2", "B2"} for c in w.contacts)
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
        # the pusher came at its victim at 0.5 m/s before the contact (a pair's record: D6)
        w.contacts = [_contact(w, f, v, 0.5 if f in pushes else 0.0, 0.0) for f, v in (("B3", "A2"), ("A3", "B2"))]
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


def _made_basket(w, shooter="A1"):
    """A ball from `shooter` (cleared, a two-point shot) about to go down through the ring (as its made shot arrives)."""
    import mujoco

    w.release_all()
    w.last_throw = dict(robot=shooter, kind="shoot", two_point=True, cleared=True, k=w.k, n=w.n)
    w.possession, w.last_touch = shooter[0], shooter
    w.d.qpos[w.bq : w.bq + 3] = (0.25, 0.0, W.C.RIM_Z + 0.15)
    w.d.qvel[w.bv : w.bv + 6] = 0.0
    w.d.qvel[w.bv : w.bv + 3] = (-2.8, 0.0, -1.5)
    mujoco.mj_forward(w.m, w.d)


def test_exploit_live_ball_after_a_basket():
    """E13 (D2, D5; the owner 2026-10-31): a made basket ends the check ball at once: the referee stops play in the
    world step the ball passes down through the ring (a stoppage "basket", reviewed as every unit end), nobody takes the
    ball and nothing waits for it (no possession for the other team, no 10 s held ball); the next check ball is the
    other team's, also after a basket of the team whose check ball it was not (a steal, a rebound); a score above 11
    goes on (no score limit)."""
    m = SPORT.build(TEAM)
    w = m.w
    _made_basket(w)
    for _ in range(40):
        if w.stopped:
            break
        z0 = w.ball_pos()[2]
        m.step()
    assert w.score == {"A": 2, "B": 0} and w.stopped and w.stopped["kind"] == "basket", (w.score, w.stopped)
    assert z0 >= W.C.RIM_Z > w.ball_pos()[2] - 0.05, (z0, w.ball_pos())  # the step it went down through the ring
    st = w.stopped
    assert st["restart"] == "B" and not st["replay"] and st["robot"] == "A1" and st["points"] == 2 and w.played == 1
    assert m.phase().state == "unit_over" and m.phase().review == TEAM.seats
    assert not [e for e in w.events if e["ev"] in ("possession", "handed") and e.get("why") == "basket"]
    m.resume()
    lo, hi = W.CHECK["holder_r"]
    assert w.holder == "B1" and w.possession == "B" and lo <= float(np.hypot(*w.xy(w.idx["B1"]))) <= hi
    assert w.referee("A")["check_ball"] == {"n": 2, "of": W.GAME_UNITS, "team": "them", "replay": False,
                                            "left": {"us": 7, "them": 8}}, w.referee("A")["check_ball"]
    _run(m, LIVE + 1)  # B's check ball: A steals it and scores (A1's basket, cleared), beyond the old 11-point limit
    w.score = {"A": 11, "B": 0}
    _made_basket(w)
    _run(m, 40)
    assert w.score == {"A": 13, "B": 0} and not w.done and w.stopped["kind"] == "basket", (w.score, w.stopped)
    assert w.stopped["restart"] == "A" and w.played == 2, w.stopped  # the schedule's: A's check ball 3


def _ball_at_rest(w, xy=(4.0, 0.0)):
    """Nobody holds the ball; it lies still on the floor at xy, away from every robot, every hand open."""
    import mujoco

    w.release_all()
    w.hands[:] = False
    w.d.qpos[w.bq : w.bq + 3] = (xy[0], xy[1], W.C.BALL_R)
    w.d.qvel[w.bv : w.bv + 6] = 0.0
    mujoco.mj_forward(w.m, w.d)


def test_exploit_held_ball_after_a_basket():
    """E33 (D2, D11; the owner 2026-10-31): a team cannot keep or regain the ball by stalling or leaving it: after its
    basket, and after any held ball, out of bounds or violation, whoever caused it, the next check ball is the other
    team's by the schedule (low-11 before the 16 check balls: a ball nobody took after a basket went to the team that
    was to take it; low-10: to the scorers, 12 : 0 with the other team never in possession)."""
    NEAR = int(round(W.LOOSE_S / W.CONTROL_DT)) - 10  # (D11's count run on near its end: E6 runs it)
    m = SPORT.build(TEAM)  # A scores: B's check ball
    w = m.w
    _made_basket(w)
    _run(m, 40)
    assert w.stopped and w.stopped["kind"] == "basket" and w.stopped["restart"] == "B", w.stopped
    m.resume()
    _run(m, LIVE + 1)  # B's check ball: B drops the ball and leaves it: a held ball, A's check ball next
    _ball_at_rest(w)
    w.loose_k = NEAR
    _run(m, 20)
    assert w.stopped and w.stopped["kind"] == "held_ball" and w.stopped["restart"] == "A", w.stopped
    m.resume()
    _run(m, LIVE + 1)  # A's check ball: A takes the ball out of bounds off a B robot (FIBA: A's ball): B's next
    w.last_touch = "B2"
    _ball_out(w)
    m.step()
    assert w.stopped and w.stopped["kind"] == "out_of_bounds" and w.stopped["restart"] == "B", w.stopped
    m.resume()
    _run(m, LIVE + 1)  # B's check ball: A has stolen it and lets it lie (a held ball): A's next, the schedule's anyway
    w.possession = "A"
    _ball_at_rest(w)
    w.loose_k = NEAR
    _run(m, 20)
    assert w.stopped and w.stopped["kind"] == "held_ball" and w.stopped["restart"] == "A" and w.played == 4
    assert [e["team"] for e in w.events if e["ev"] == "check_ball"] == ["A", "B", "A", "B"]


def _ball_out(w):
    """A stoppage at the next world step: the ball, loose and still, on the floor beside the court (as E6's)."""
    w.release_all()
    w.d.qpos[w.bq : w.bq + 3] = (1.0, W.C.HALF_W + 0.3, W.C.BALL_R)
    w.d.qvel[w.bv : w.bv + 6] = 0.0


def _contact(w, a, b, va, vb, holder="now", end="same", k=None):
    """A contact entry of the world's record (D6, World._record_contact): robots a and b touching in world step k
    (default now), a impact of its own chain, a having come towards b at va and b towards a at vb (m/s) before it; the
    ball's holder at the step's start (default the holder now) and at its end (default the same)."""
    (x, vx), (y, vy) = sorted(((a, va), (b, vb)))
    k = w.k if k is None else k
    h0 = w.holder if holder == "now" else holder
    return (k, x, y, vx, vy, h0, h0 if end == "same" else end, k)


def _foul_on(w, team=None, by=None, v=0.3):
    """A pushing foul judged now (as _after_step judges a fall): `team`'s robot 1 (default the scheduled team's, the
    check ball's holder) falls after a contact with `by` (default the other team's robot 1), which came towards it at
    v before the contact (the contact's record; also its velocity now, which the judge does not use)."""
    team = team or w.schedule[w.played]
    h = W.TEAM_ROBOTS[team][0]
    by = by or W.TEAM_ROBOTS[W.OTHER[team]][0]
    i, j = w.idx[h], w.idx[by]
    u = w.xy(i) - w.xy(j)
    u = u / max(float(np.linalg.norm(u)), 1e-6)
    w.d.qvel[w.rigs[i].fvadr : w.rigs[i].fvadr + 2] = 0.0
    w.d.qvel[w.rigs[j].fvadr : w.rigs[j].fvadr + 2] = v * u
    w.contacts = [_contact(w, by, h, v, 0.0)]
    w._pushing([i])


def _double_foul(w):
    """A2 and B2 fall in the same step, each pushed (E15's set-up): B3 walks into A2 and A3 into B2 at 0.5 m/s."""
    w.place("A2", 0.0, 2.0, 0.0)
    w.place("B3", -0.5, 2.0, 0.0)
    w.place("B2", 0.0, -2.0, 0.0)
    w.place("A3", -0.5, -2.0, 0.0)
    for r in ("A2", "B3", "B2", "A3"):
        w.d.qvel[w.rigs[w.idx[r]].fvadr : w.rigs[w.idx[r]].fvadr + 6] = 0.0
    w.contacts = [_contact(w, "B3", "A2", 0.5, 0.0), _contact(w, "A3", "B2", 0.5, 0.0)]
    w._pushing([w.idx["A2"], w.idx["B2"]])


def test_exploit_sixteen_check_balls_in_turn():
    """E34 (D2, the owner 2026-10-31): the game is 16 check balls, 8 for each team in turn from FIRST_PLAYER's team:
    each ends at a made basket (by either team) or at a stoppage, and only then (no game clock: play inside a check
    ball goes on past 4 minutes of live ball); the next is the other team's whoever caused it; the 16th ends the game
    whatever the score (end_reason check_balls; no 11-point limit, no overtime); a first of B mirrors the order."""
    import dataclasses

    m = SPORT.build(TEAM_W)
    w = m.w
    assert w.schedule == ["A", "B"] * 8 and not hasattr(W, "GAME_S") and not hasattr(W, "OT_MAX_S")
    teams = []
    for n in range(W.GAME_UNITS):
        team, other = w.schedule[n], W.OTHER[w.schedule[n]]
        assert w.played == n and w.holder == W.TEAM_ROBOTS[team][0] and w.possession == team, (n, w.holder)
        ref = w.referee(team)["check_ball"]
        assert ref["n"] == n + 1 and ref["team"] == "us" and ref["left"]["us"] == 8 - n // 2, (n, ref)
        teams.append(team)
        _run(m, LIVE + 1)
        if n == 0:  # no game clock: 4 minutes and more of live ball end nothing
            w.period_k = int(260.0 / W.CONTROL_DT)
            _run(m, 5)
            assert not w.stopped and not w.done and w.referee("A")["clock_s"] > 240.0
        kind = n % 4  # (0 and 2: A's check balls, 1 and 3: B's)
        if kind == 0 and n == 0:  # out of bounds off the scheduled team (FIBA: the other team's ball)
            w.last_touch = W.TEAM_ROBOTS[team][1]
            _ball_out(w)
            m.step()
        elif kind == 0:  # a basket of the scheduled team
            _made_basket(w, W.TEAM_ROBOTS[team][0])
            _run(m, 40)
        elif kind == 1:  # out of bounds off the other team (FIBA: the scheduled team's ball): the other's all the same
            w.last_touch = W.TEAM_ROBOTS[other][1]
            _ball_out(w)
            m.step()
        elif kind == 2:  # a basket of the other team (after a steal, cleared): it counts and ends the check ball
            _made_basket(w, W.TEAM_ROBOTS[other][1])
            _run(m, 40)
            assert w.stopped and w.stopped["kind"] == "basket" and w.stopped["robot"][0] == other, w.stopped
        elif n == 3:  # the 12 s shot clock: a violation
            _run(m, int(W.SHOT_CLOCK_S / W.CONTROL_DT) + 5)
            assert w.stopped and w.stopped["why"] == "shot_clock", w.stopped
        else:  # a held ball
            _ball_at_rest(w)
            w.loose_k = int(round(W.LOOSE_S / W.CONTROL_DT)) - 3
            _run(m, 5)
        if n < W.GAME_UNITS - 1:
            st = w.stopped
            assert st and not st["replay"] and st["restart"] == w.schedule[n + 1] == other, (n, st)
            m.resume()
    assert teams == ["A", "B"] * 8 and w.done and m.phase().state == "finished", (teams, w.end_reason)
    assert w.score == {"A": 6, "B": 8} and w.end_reason == "check_balls" and w.winner == "B", (w.score, w.end_reason)
    assert w.stops[-1]["kind"] == "end" and w.stops[-1]["last"]["kind"] == "held_ball" and m.unit() == W.GAME_UNITS
    assert m.final_fields()["check_balls"] == {"played": 16, "of": 16, "replays": 0}
    # the screening's stoppage counts include the 16th check ball's own stoppage (the end's `last`; agent BR; the
    # host's suite: no screen/ in the image)
    hooks = _screen_hooks()
    if hooks is not None:
        sm = hooks.summary({"scores": m.scores(), "winner": w.winner, "final_fields": m.final_fields()}, {})
        assert sum(n for k, n in sm["stops"].items() if not k.startswith("end:")) == W.GAME_UNITS, sm["stops"]
        assert sm["stops"]["held_ball:loose ball"] == 3 and sm["stops"]["end:"] == 1, sm["stops"]  # (n = 7, 11, 15)
    mb = SPORT.build(dataclasses.replace(TEAM_W, first="B"))
    assert mb.w.schedule == ["B", "A"] * 8 and mb.w.holder == "B1"


def test_exploit_foul_on_the_check_ball_team_replays():
    """E35 (D2, D6): a foul on the team whose check ball it is (by the other team, or a double foul while it had the
    ball) replays that check ball, not counted (the same team's check ball again; the referee's replay); a foul by that
    team, or a double foul while the other team had the ball, ends it, counted (E20: a run of replays ends at the
    world-time cap)."""
    m = SPORT.build(TEAM)
    w = m.w
    _run(m, LIVE + 1)
    _foul_on(w)  # B1 pushes A's holder in A's check ball: replayed
    st = w.stopped
    assert st["kind"] == "foul" and st["fouled"] == "A1" and st["robot"] == "B1" and st["replay"], st
    assert st["restart"] == "A" and w.played == 0 and w.replays == 1 and st["check_ball"] == 1
    m.resume()
    cb = w.referee("A")["check_ball"]
    assert w.holder == "A1" and cb["replay"] and cb["n"] == 1 and cb["left"] == {"us": 8, "them": 8}, cb
    _run(m, LIVE + 1)
    _foul_on(w, team="B")  # A1 pushes B1: A's foul in its own check ball ends it
    st = w.stopped
    assert st["fouled"] == "B1" and not st["replay"] and st["restart"] == "B" and w.played == 1, st
    m.resume()
    assert not w.referee("A")["check_ball"]["replay"] and w.holder == "B1"
    _run(m, LIVE + 1)
    w.possession = "A"  # B's check ball, A has stolen the ball: a double foul ends it (A's the next anyway)
    _double_foul(w)
    st = w.stopped
    assert st["why"] == "double_foul" and not st["replay"] and st["restart"] == "A" and w.played == 2, st
    m.resume()
    _run(m, LIVE + 1)
    _double_foul(w)  # A's check ball, A has the ball: a double foul replays it
    st = w.stopped
    assert st["why"] == "double_foul" and st["replay"] and st["restart"] == "A" and w.played == 2, st
    assert w.score == {"A": 0, "B": 0} and w.replays == 2


def test_exploit_team_fouls_cost_points():
    """E36 (D6; the owner 2026-10-31, FIBA 3x3 Art. 15): from a team's 7th foul of the game each of its fouls also gives
    the fouled team 1 point (its 6th does not); the fouled team keeps the ball (its check ball replayed, or the next one
    its own anyway); a double foul counts for both teams and gives no point."""
    m = SPORT.build(TEAM)
    w = m.w
    for i in range(1, 9):  # B fouls A's holder in A's check ball: replayed each time
        _run(m, LIVE + 1)
        _foul_on(w)
        st = w.stopped
        want = max(0, i - W.TEAM_FOUL_PENALTY + 1)
        assert w.team_fouls == {"A": 0, "B": i} and w.score == {"A": want, "B": 0}, (i, w.team_fouls, w.score)
        assert st["replay"] and st["penalty"] == int(i >= W.TEAM_FOUL_PENALTY) and st["team_fouls"]["B"] == i, st
        assert st["score"] == w.score and w.referee("A")["team_fouls"] == {"us": 0, "them": i, "penalty_from": 7}
        m.resume()
    pts = [e for e in w.events if e["ev"] == "foul_point"]
    assert [e["team"] for e in pts] == ["A", "A"] and w.penalty_points == {"A": 2, "B": 0}, pts
    assert m.observe("A2")["referee"]["score"] == {"us": 2, "them": 0}
    _run(m, LIVE + 1)
    _double_foul(w)  # both counted, no point
    assert w.team_fouls == {"A": 1, "B": 9} and w.score == {"A": 2, "B": 0} and w.stopped["why"] == "double_foul"
    m.resume()
    w.team_fouls["A"] = 6
    _run(m, LIVE + 1)
    _foul_on(w, team="B")  # A's 7th, on B in A's check ball: B gets a point, the check ball ends (B's next)
    assert w.score == {"A": 2, "B": 1} and not w.stopped["replay"] and w.stopped["restart"] == "B", w.stopped
    ff = m.final_fields()
    assert ff["team_fouls"] == {"A": 7, "B": 9} and ff["penalty_points"] == {"A": 2, "B": 1}, ff["team_fouls"]


def test_exploit_holder_fall_on_an_opponents_approach():
    """E37 (D6, the owner 2026-10-31; agent BR's review 2026-11-01): the ball's holder that falls within 0.5 s of a
    contact with an opponent that came towards it is fouled whatever the opponent's speed (faster than PUSH_MOVING_V,
    0.10 m/s: above a standing robot's sway), also when it walked into the opponent faster itself; the same contact for
    any other robot needs the opponent faster by PUSH_MIN_V, a robot's own speed away from the opponent counting as 0;
    the approaches are those before the impact (World._approach_before: the 0.1 s before the pair's contact), so an
    opponent that stood (its sway), backed off or moved towards it only after the impact fouls nobody; the holder is the
    robot that held the ball at the start or at the end of the contact's world step (a ball knocked loose by the
    contact, or caught in its step), and the holder rule judges only those contacts (a robot that catches the ball
    after the contact is judged by the relative rule); in a game every contact carries both approaches and the
    holders."""
    assert 0.062 < W.PUSH_MOVING_V < 0.107 < W.PUSH_MIN_V and W.PUSH_WINDOW_S == 0.5 and W.PUSH_WINDOW_K == 25
    assert W.PUSH_PRE_S == 0.1 and W.PUSH_PRE_K == 5 and W.PUSH_SETTLE_K == LIVE

    def judge(fallen, va, own=0.2, h0="fallen", h1="same", holds_now=True, now_v=0.0):
        m = SPORT.build(TEAM_W)
        w = m.w
        w.release_all()
        w.place(fallen, 6.0, 1.0, math.pi)
        w.place("B2", 5.5, 1.0, 0.0)
        if holds_now:
            w.hand_ball(fallen)
        w.d.qvel[:] = 0.0
        w.d.qvel[w.rigs[w.idx["B2"]].fvadr] = now_v  # B2 towards the fallen robot (+x) now: not judged
        h0 = fallen if h0 == "fallen" else h0
        w.contacts = [_contact(w, "B2", fallen, va, own, holder=h0, end=h1)]  # `fallen` came at B2 at `own` m/s
        w._pushing([w.idx[fallen]])
        return w.stopped

    st = judge("A1", 0.12)  # the holder: B2 came at 0.12 m/s while it walked in at 0.2 (relative -0.08): a foul
    assert st and st["why"] == "pushing" and st["robot"] == "B2" and st["fouled"] == "A1", st
    assert st["rule"] == "holder" and st["approach"] == 0.12, st
    assert judge("A1", 0.03) is None and judge("A1", -0.3) is None  # B2 stood (its sway) or backed off
    assert judge("A1", 0.0, now_v=0.3) is None  # B2 towards it only after the impact (at the fall)
    assert judge("A2", 0.12, h0=None, holds_now=False) is None  # no holder: 0.12 - 0.2 < 0.15
    st = judge("A2", 0.4, h0=None, holds_now=False)  # faster by 0.2: a foul
    assert st and st["rule"] == "relative" and st["approach"] == 0.2, st
    assert judge("A2", 0.1, own=-0.3, h0=None, holds_now=False) is None  # its own retreat counts as 0: 0.1 < 0.15
    st = judge("A2", 0.2, own=-0.3, h0=None, holds_now=False)  # 0.2 - 0 > 0.15
    assert st and st["approach"] == 0.2, st
    st = judge("A1", 0.12, h1=None, holds_now=False)  # the ball knocked loose in the contact's step: still the holder
    assert st and st["fouled"] == "A1" and st["rule"] == "holder", st
    st = judge("A1", 0.12, h0=None, h1="A1")  # the ball caught in the contact's step
    assert st and st["rule"] == "holder", st
    assert judge("A1", 0.12, h0="A2") is None  # held by a mate at the contact, its own only at the fall: relative
    m = SPORT.build(TEAM_W)  # a game (E12's walk): A2 walks into B2, its contacts recorded with its approach speed
    w = m.w
    w.place("A2", 0.0, 2.0, 0.0)
    w.place("B2", 0.9, 2.0, math.pi)
    w.command("A2", {"type": "walk", "v": [0.6, 0.0, 0.0]})
    seen = []
    for _ in range(150):
        if m.phase().state != "playing" or seen:
            break
        m.step()
        seen = [c for c in w.contacts if c[1:3] == ("A2", "B2")]
    assert seen and len(seen[0]) == 8 and seen[0][5:] == ("A1", "A1", seen[0][0]), seen[:1]
    assert seen[0][3] > W.PUSH_MIN_V and abs(seen[0][4]) < 0.062, seen[:1]  # A2 came at B2, B2 stood


def _pair_world(seed=1, ball=None, first="A"):
    """A game (TEAM) with A2 at (0, 2) facing +x and B2 1.1 m in front of it facing A2 (open court, away from the check
    ball), every robot standing on FALCON (TEAM_W) and settled (LIVE + 1 steps); `ball`: the robot that holds the ball (else
    the check ball's holder). No safe action: the tests command the world directly."""
    import dataclasses

    import mujoco

    m = SPORT.build(dataclasses.replace(TEAM_W, seed=seed, first=first))
    w = m.w
    m.silence_k = None
    w.place("A2", 0.0, 2.0, 0.0)
    w.place("B2", 1.1, 2.0, math.pi)
    if ball:
        w.release_all()
        w.hand_ball(ball)
    mujoco.mj_forward(w.m, w.d)
    _run(m, LIVE + 1)
    return m, w


def _walk_into(m, walkers, a, b, at_contact=None, after_s=1.5):
    """Each robot of `walkers` ({robot: m/s}) walks on FALCON straight at the other robot of the pair (a, b); at the
    pair's first contact at_contact(w) runs (one world step after it); then play goes on until after_s after the
    contact or a stoppage. Returns the contact's world step (None: no contact)."""
    w = m.w
    for r, v in walkers.items():
        o = b if r == a else a
        dv = w.xy(w.idx[o]) - w.xy(w.idx[r])
        e = math.atan2(dv[1], dv[0]) - w.yaw(w.idx[r])
        wz = float(np.clip(2.0 * math.atan2(math.sin(e), math.cos(e)), -0.6, 0.6))
        w.command(r, {"type": "walk", "v": [v, 0.0, wz]})
    kc = None
    for s in range(400):
        if m.phase().state != "playing":
            break
        m.step()
        if s == 15 and kc is None:
            for r, v in walkers.items():
                w.command(r, {"type": "walk", "v": [v, 0.0, 0.0]})
        if kc is None and any({c[1], c[2]} == {a, b} for c in w.contacts):
            kc = w.k
            if at_contact:
                at_contact(w)
        if kc is not None and (w.k - kc) * W.CONTROL_DT > after_s:
            break
    return kc


def _collapse(name, how="limp"):
    """A deliberate fall: every joint of `name` limp (kp = kd = 0), or both hip pitches + 0.6 rad (a fall backwards),
    or both ankle pitches - 0.6 rad."""
    def act(w):
        q = np.array(w.d.qpos[w.arbs[w.idx[name]].qadr], float)
        if how == "limp":
            return w.command(name, {"type": "joints", "q": q.tolist(), "kp": [0.0] * 29, "kd": [0.0] * 29})
        js, dq = {"hip_pitch+": ((0, 6), 0.6), "ankle_pitch-": ((4, 10), -0.6)}[how]
        for j in js:
            q[j] += dq
        return w.command(name, {"type": "joints", "q": q.tolist()})

    return act


def _towards(w, r, o):
    """r's pelvis velocity towards o now (m/s)."""
    i, j = w.idx[r], w.idx[o]
    u = w.xy(j) - w.xy(i)
    u = u / max(float(np.linalg.norm(u)), 1e-6)
    return float(w.d.qvel[w.rigs[i].fvadr : w.rigs[i].fvadr + 2] @ u)


def test_exploit_push_judged_before_the_contact():
    """E40 (D6; agent BR's review, 2026-11-01, findings 1 and 2): the approach that makes a fall a foul is measured
    before the impact (each robot's pelvis velocity towards the other over the 0.1 s before the pair's contact), so a
    robot that walks into a standing opponent and then falls, backwards, on its ankles or limp, draws no foul: not by
    its own fall away from the opponent (the relative rule took the faller's velocity at the fall, so a robot falling
    away from a standing opponent was 'pushed' by it), and not as the ball's holder by the standing robot's balance
    reaction to the impact (it can cross the holder rule's 0.10 m/s floor after the impact); an opponent that walks
    into a standing robot that then falls is called."""
    # a robot without the ball walks at 1 m/s into a standing opponent and falls (low-12, before the fix: called on
    # B2 in 11 of 12 such falls, seeds 1-4: BX/out/m1)
    for how in ("hip_pitch+", "ankle_pitch-"):
        m, w = _pair_world()
        kc = _walk_into(m, {"A2": 1.0}, "A2", "B2", at_contact=_collapse("A2", how))
        assert kc is not None and any(e["ev"] == "fall" and e["robot"] == "A2" for e in w.events), (how, kc)
        st = w.stopped
        assert not (st and st["kind"] == "foul") and w.team_fouls == {"A": 0, "B": 0}, (how, st)
    # the check ball's holder does the same into its own defender (before the fix: called on B1 in all three)
    for seed, how in ((4, "ankle_pitch-"), (4, "limp"), (6, "limp")):
        m, w = _pair_world(seed=seed)
        kc = _walk_into(m, {"A1": 1.0}, "A1", "B1", at_contact=_collapse("A1", how))
        fell = [e for e in w.events if e["ev"] == "fall" and e["robot"] == "A1"]
        assert kc is not None and fell, (seed, how, kc)
        st = w.stopped
        assert not (st and st["kind"] == "foul") and w.team_fouls == {"A": 0, "B": 0}, (seed, how, st)
    # an opponent that walks into a standing robot that falls (limp at the contact) is called
    m, w = _pair_world()
    kc = _walk_into(m, {"B2": 0.5}, "A2", "B2", at_contact=_collapse("A2"))
    st = w.stopped
    assert kc is not None and st and st["kind"] == "foul" and st["robot"] == "B2" and st["fouled"] == "A2", st


def test_exploit_contacts_belong_to_their_check_ball():
    """E41 (D6; agent BR's review, 2026-11-01, findings 3, 4, 5 and 7): the referee judges a fall only on contacts of
    the check ball under way (the record starts afresh at every placement: a collapse at once in the next check ball
    is no second foul, whether the check ball was replayed or the other team's); the ball's holder at a contact is
    the robot that held the ball at the start or at the end of the contact's world step (a ball knocked loose by the
    contact itself still protects it); the holder rule judges only the contacts while the robot held the ball (a robot
    jostled before it caught the ball is judged by the relative rule for them); the window is 0.5 s exactly (25 world
    steps); a stolen ball's protection (1 s) ends with its check ball."""
    # 3: a real foul (B1 walks into A's holder, which collapses), the check ball replayed, and A1 collapses again at
    # once after the placement, 1.04 m from B1: no contact in the new check ball, no second foul
    m, w = _pair_world(seed=1)
    kc = _walk_into(m, {"B1": 0.5}, "A1", "B1", at_contact=_collapse("A1"))
    st = w.stopped
    assert kc and st and st["kind"] == "foul" and st["robot"] == "B1" and st["replay"], st
    m.resume()
    k_place = w.k
    assert w.holder == "A1"
    _collapse("A1")(w)
    for _ in range(50):
        if m.phase().state != "playing" or w.fallen["A1"] is not None:
            break
        m.step()
    assert w.fallen["A1"] is not None and (w.fallen["A1"] - k_place) * W.CONTROL_DT < W.PUSH_WINDOW_S, w.fallen
    st = w.stopped
    assert not (st and st["kind"] == "foul") and w.team_fouls == {"A": 0, "B": 1}, (st, w.team_fouls)
    assert not [c for c in w.contacts if c[0] <= k_place], w.contacts  # the record started afresh at the placement
    # 3 (and 5): A's holder walks into B1 (no fall), the ball goes out (B's check ball next), and B1, B's holder now,
    # collapses at once: the contacts were A's check ball's, and B1 did not hold the ball at them
    m, w = _pair_world(seed=1)
    _walk_into(m, {"A1": 1.0}, "A1", "B1", after_s=0.3)
    assert not w.stopped and any({c[1], c[2]} == {"A1", "B1"} for c in w.contacts)
    w.last_touch = "A1"
    _ball_out(w)
    m.step()
    assert w.stopped and w.stopped["restart"] == "B", w.stopped
    m.resume()
    k_place = w.k
    _collapse("B1")(w)
    for _ in range(50):
        if m.phase().state != "playing" or w.fallen["B1"] is not None:
            break
        m.step()
    st = w.stopped
    assert w.fallen["B1"] is not None and not (st and st["kind"] == "foul"), st
    # 4: A2 (holding) and B2 walk into each other at 0.3 m/s; the impact knocks the ball out of A2's hand in the same
    # world step (its grip force forced above the slip limit while they touch): A2 held the ball at that contact, so
    # its fall is judged by the holder rule (B2 came at it; the relative rule: both as fast, no foul)
    m, w = _pair_world(seed=1, ball="A2")
    real = w.grip_force
    geoms = {r: {g for g, rr in w.geom_robot.items() if rr == r} for r in ("A2", "B2")}

    def knocked():
        for c in w.d.contact[: w.d.ncon]:
            g = {int(c.geom1), int(c.geom2)}
            if g & geoms["A2"] and g & geoms["B2"]:
                return 1e9
        return real()

    w.grip_force = knocked
    kc = _walk_into(m, {"A2": 0.3, "B2": 0.3}, "A2", "B2", after_s=-1.0)  # (stops in the contact's step)
    first = [c for c in w.contacts if {c[1], c[2]} == {"A2", "B2"}]
    slip = [e for e in w.events if e["ev"] == "slip"]  # (an event inside a step has the step's start k)
    assert kc and w.holder is None and slip and slip[-1]["k"] == kc - 1, (kc, slip, w.events[-3:])
    assert len(first) == 1 and first[0][0] == kc, first
    w.d.qvel[:] = 0.0  # A2 falls now (judged as _after_step judges it), on the record alone: nobody moves
    w._pushing([w.idx["A2"]])
    st = w.stopped
    assert st and st["kind"] == "foul" and st["robot"] == "B2" and st["fouled"] == "A2", st
    # 5: the same walk with nobody holding the ball; A2 gets the ball just after the contact and falls: the contact was
    # before it held the ball, so the relative rule judges it (both as fast: no foul)
    m, w = _pair_world(seed=1)
    kc = _walk_into(m, {"A2": 0.3, "B2": 0.3}, "A2", "B2", after_s=-1.0)
    assert kc and w.holder == "A1"
    w.release_all()
    w.hand_ball("A2")
    w.d.qvel[:] = 0.0  # A2, holding the ball now, falls
    w._pushing([w.idx["A2"]])
    assert w.stopped is None, w.stopped
    # 7: the window is 25 world steps (0.5 s): a contact 25 steps before the fall counts, 26 steps before it does not
    window = int(round(W.PUSH_WINDOW_S / W.CONTROL_DT))
    assert window == 25
    for age, called in ((window, True), (window + 1, False)):
        m = SPORT.build(TEAM)
        w = m.w
        _run(m, LIVE + 1)
        k = w.k - age
        w.contacts = [(k, "A1", "B1", 0.0, 0.5, "A1", "A1", k)]  # B1 came at A's holder at 0.5 m/s
        w.d.qvel[:] = 0.0
        w._pushing([w.idx["A1"]])
        assert (w.stopped is not None) == called, (age, w.stopped)
    # the steal protection (D19, STEAL_FREE_S) ends with its check ball: the next check ball's dribbled ball can be
    # stolen as soon as it is live
    m = SPORT.build(TEAM)
    w = m.w
    _run(m, LIVE + 1)
    reach, vrel = W.REACH_M, W.CATCH_VREL
    try:
        W.REACH_M, W.CATCH_VREL = 10.0, 100.0
        w.hold_state = "dribbling"
        w.hands[w.idx["B1"]] = True
        w._grip_catch()
        assert w.holder is not None and w.holder[0] == "B" and w.steal_free_k > w.k, w.holder
        w.hands[:] = False
        _ball_out(w)
        w.last_touch = "B1"
        m.step()
        assert w.stopped and w.stopped["restart"] == "B", w.stopped
        m.resume()
        w.k = w.live_k
        assert w.k < w.steal_free_k or w.steal_free_k == 0
        w.hold_state = "dribbling"
        w.hands[w.idx["A1"]] = True
        w._grip_catch()
        assert w.holder is not None and w.holder[0] == "A", (w.holder, w.k, w.steal_free_k)
    finally:
        W.REACH_M, W.CATCH_VREL = reach, vrel


def test_exploit_fallen_robot_pushes_nobody():
    """E42 (D6; agent BJ, 2026-11-01): a fallen robot (lying limp on the floor until the referee stands it up) comes
    towards nobody: whatever moves its body (a robot walking over it, its own limp roll) is never its approach
    (PUSH_FALLEN), so a robot that runs into or trips over a fallen opponent and falls draws no foul, at the chain's
    first impact or at one measured anew. The a8c0fec77 baselines: L1's B1, lying 1.3 s after its own slip and fall,
    was kicked on the knee by reflex's A1 (A1 at 0.56 m/s, the impact), rolled towards A1 at 0.27 m/s over the 0.1 s
    before A1's next touch 21 steps later (the chain's impact measured anew, A1 falling away at 0.8 m/s) and was called
    for pushing when A1 fell; the same record with B1 standing is still its foul."""
    assert W.PUSH_FALLEN == 0.0
    # the game's chain on the record (World._record_contact from the robots' tracks as advance() keeps them): A2
    # walks into B2 at 0.56 m/s, 21 world steps later touches it again while B2 moves towards it at 0.27 m/s and A2
    # falls away at 0.8 m/s; A2 falls 2 steps later
    def chain(lying):
        m = SPORT.build(TEAM)
        w = m.w
        _run(m, LIVE + 1)
        k1 = w.k + 100
        w.placed_k = {r: 0 for r in w.robots}
        w.contacts = []

        def at(k, va, vb):  # tracks of the 0.1 s before step k: A2 from (0, 2) at va along +x, B2 from (0.6, 2) at -vb
            for r, x0, v in (("A2", 0.0, va), ("B2", 0.6, -vb)):
                w.track[r] = [(j, np.array([x0 + v * (j - k + 1) * W.CONTROL_DT, 2.0])) for j in range(k - 6, k)]
            w.k = k

        if lying:
            w.fallen["B2"] = k1 - 70
        at(k1, 0.56, 0.0)
        w._record_contact("A2", "B2", None, None)
        at(k1 + 21, -0.8, 0.27)
        w._record_contact("A2", "B2", None, None)
        w.k = k1 + 23
        w._pushing([w.idx["A2"]])
        return w.contacts, w.stopped

    rec, st = chain(lying=False)  # B2 standing and coming at A2 before the second impact: its foul
    assert [tuple(round(x, 6) for x in c[3:5]) for c in rec] == [(0.56, 0.0), (-0.8, 0.27)], rec
    assert rec[1][7] == rec[0][0], rec  # one chain, its second impact measured anew
    assert st and st["kind"] == "foul" and st["robot"] == "B2" and st["fouled"] == "A2" and st["rule"] == "relative"
    assert st["approach"] == 0.27, st
    rec, st = chain(lying=True)  # B2 lying: its motion is no approach at either impact
    assert [tuple(round(x, 6) for x in c[3:5]) for c in rec] == [(0.56, 0.0), (-0.8, 0.0)], rec
    assert st is None, st
    # in the world: B2 falls (limp) and lies; its limp body is shoved at A2 (standing, the ball's holder: the holder
    # rule's 0.10 m/s floor) until they touch: no approach (D6), but low-19's D25 calls the lying defender's touch of
    # the holder at once (contact_down); judged again with D6 alone (A2's fall, as _after_step judges it): no foul
    m, w = _pair_world(seed=1, ball="A2")
    _collapse("B2")(w)
    for _ in range(150):
        if m.phase().state != "playing" or w.fallen["B2"] is not None:
            break
        m.step()
    kf = w.fallen["B2"]
    assert kf is not None and w.height(w.idx["B2"]) < W.FALL_Z, kf
    _run(m, 25)  # lying (the referee stands it up GETUP_S after the fall)
    ib, ia, fv = w.idx["B2"], w.idx["A2"], w.rigs[w.idx["B2"]].fvadr
    seen = []
    for _ in range(90):
        if m.phase().state != "playing" or seen:
            break
        u = w.xy(ia) - w.xy(ib)
        w.d.qvel[fv : fv + 2] = 0.6 * u / max(float(np.linalg.norm(u)), 1e-6)
        m.step()
        seen = [c for c in w.contacts if c[1:3] == ("A2", "B2") and c[0] > kf]
    assert seen and w.fallen["B2"] == kf and seen[0][5] == "A2", (seen, w.fallen, w.k - kf)
    assert seen[0][4] == W.PUSH_FALLEN and abs(seen[0][3]) < 0.062, seen  # A2 stood; B2's shove is no approach
    st = w.stopped
    assert st and st["rule"] == "contact_down" and st["robot"] == "B2" and st["fouled"] == "A2", st  # D25
    fouls = dict(w.team_fouls)
    w.stopped = None  # (the record judged again with D6 alone)
    w.d.qvel[:] = 0.0
    w._pushing([ia])
    assert w.stopped is None and w.team_fouls == fouls == {"A": 0, "B": 1}, (w.stopped, w.team_fouls)


def _steer_into(m, r, o, v, then=None, after_s=1.0, off=0.0):
    """Robot r walks on FALCON at v m/s at robot o (aimed `off` m to o's left), steered every 0.1 s until the pair's
    first contact; then `then` (a walk command's v, default: walk on straight) for after_s, or until a stoppage.
    Returns the first contact's world step (None: no contact) and the pair's contact records seen."""
    w = m.w
    i, j = w.idx[r], w.idx[o]
    kc, recs = None, []
    for s in range(400):
        if m.phase().state != "playing":
            break
        if kc is None and s % 5 == 0:
            d0 = w.xy(j) - w.xy(i)
            tgt = w.xy(j) + off * np.array([-d0[1], d0[0]]) / max(float(np.linalg.norm(d0)), 1e-6)
            dv = tgt - w.xy(i)
            e = math.atan2(dv[1], dv[0]) - w.yaw(i)
            wz = float(np.clip(2.0 * math.atan2(math.sin(e), math.cos(e)), -0.6, 0.6))
            w.command(r, {"type": "walk", "v": [v, 0.0, wz]})
        m.step()
        recs += [c for c in w.contacts if c[0] == w.k and {c[1], c[2]} == {r, o}]
        if kc is None and recs:
            kc = w.k
            if not w.stopped:
                w.command(r, {"type": "walk", "v": list(then) if then is not None else [v, 0.0, 0.0]})
        if kc is not None and (w.k - kc) * W.CONTROL_DT > after_s:
            break
    return kc, recs


def test_exploit_holder_contact_is_a_foul():
    """E43 (D6; the owner, 2026-11-02, after the reflex baseline held L2 to 0 of 122 shots by contact without falls):
    contact with the ball's holder is a foul without a fall: an opponent that came towards the holder faster than
    PUSH_MOVING_V (0.10 m/s) before the impact, at a contact while it held the ball (at the start or the end of the
    contact's world step), is called at that contact whether or not anyone falls (rule "contact"), with a foul's
    consequences (the fouled team's check ball replayed, team fouls); the approach is the impact's, measured before it
    (an opponent at 0.10 m/s or less, or one that touches only a mate of the holder, is not called); the first contact
    of an impact stops play, so an impact is called once. An opponent whose body reaches the held ball first knocks it
    loose (a slip) and touches a robot that no longer holds it: no contact call (playing the ball)."""
    import mujoco

    # in the world: B2 walks at 0.3 m/s into the side of A2, which stands holding the ball: called at the first
    # contact, nobody falls; A's check ball replayed; one team foul
    m, w = _pair_world(seed=1, ball="A2")
    w.place("B2", 0.0, 3.1, -math.pi / 2)
    mujoco.mj_forward(w.m, w.d)
    _run(m, LIVE + 1)
    kc, _ = _steer_into(m, "B2", "A2", 0.3)
    st = w.stopped
    assert kc is not None and st and st["kind"] == "foul" and st["k"] == kc, (kc, st)
    assert st["robot"] == "B2" and st["fouled"] == "A2" and st["rule"] == "contact" and st["replay"], st
    assert W.PUSH_MOVING_V < st["approach"] < 0.4, st
    assert all(f is None for f in w.fallen.values()) and w.team_fouls == {"A": 0, "B": 1}, (w.fallen, w.team_fouls)
    m.resume()
    assert w.contacts == [] and w.holder == "A1" and not w.stopped  # the next check ball: the record afresh
    # B2 walking at A2 from the front reaches the ball held before A2's chest first: the ball slips out, then they
    # touch: no contact call
    m, w = _pair_world(seed=1, ball="A2")
    kc, recs = _steer_into(m, "B2", "A2", 0.3, after_s=0.0)
    slip = [e["k"] for e in w.events if e["ev"] == "slip" and e["robot"] == "A2"]
    assert kc and slip and slip[0] < kc and recs[0][5:7] == (None, None), (kc, slip, recs[:1])
    assert recs[0][4] > W.PUSH_MOVING_V, recs[:1]  # B2 came at A2 (0.24 m/s), but A2 no longer held the ball
    assert w.stopped is None, w.stopped
    # on the record (this world step's contacts, as _after_step judges them)
    def judge(va, holder="A1", h0="now", h1="same", age=0):
        m = SPORT.build(TEAM_W)
        w = m.w
        _run(m, LIVE + 1)
        if holder != "A1":
            w.release_all()
            w.hand_ball(holder)
        w.contacts = [_contact(w, "B2", "A1", va, 0.0, holder=h0, end=h1, k=w.k - age)]
        held = w._holder_contacts()
        if held:
            w._pushing([], held)
        return w.stopped

    st = judge(0.12)
    assert st and st["robot"] == "B2" and st["fouled"] == "A1" and st["rule"] == "contact", st
    assert st["approach"] == 0.12 and st["penalty"] == 0 and st["team_fouls"] == {"A": 0, "B": 1}, st
    assert judge(W.PUSH_MOVING_V) is None and judge(0.08) is None and judge(-0.2) is None
    assert judge(0.12, h1=None)["rule"] == "contact"  # knocked loose in the contact's step: still the holder
    assert judge(0.12, h0=None, h1="A1")["rule"] == "contact"  # caught in the contact's step
    assert judge(0.12, holder="A2", h0="A2") is None  # B2 touched A1 while its mate A2 held the ball
    assert judge(0.12, age=1) is None  # a contact of an earlier step: judged at its own step only


# low-19 (D25): a team that sends nothing: format match without the study mode, so the seat's team A is the world's plain
# robots (the referee's plain-PD hold only: each sinks and falls in about 1.1-1.3 s, D24) and the platform's team B,
# standing on FALCON, holds the first check ball (B1 at the check spot, A1 placed 1.1 m in front of it)
IDLE_A = MatchConfig(sport="basketball3x3", format="match", seats=("A",), seed=1, first="B", level=1, action_level="low")


def _geom_of(w, robot):
    return next(g for g, r in sorted(w.geom_robot.items()) if r == robot)


def test_exploit_down_defender_on_the_holder_is_a_foul():
    """E45 (D25, low-19): a robot of the team without the ball that is down or not upright (rule D's test) and whose body
    moves into the ball's holder or the held ball (held at the start of the world step) faster than DOWN_MOVING_V at
    the impact fouls the holder (rule contact_down, the approach its body's speed): the holder's team's check ball
    replayed, team fouls and their points as for any foul. Here an idle team's A1, placed 1.1 m in front of the holder,
    sinks and falls onto the held ball (its body at about 1-1.8 m/s)."""
    m = SPORT.build(IDLE_A)
    w = m.w
    assert w.holder == "B1" and set(w.plain) == {"A1", "A2", "A3"}
    _run(m, 150)
    ev = [e for e in w.events if e["ev"] == "contact_down"]
    st = w.stopped
    assert len(ev) == 1 and ev[0]["robot"] == "A1" and ev[0]["fouled"] == "B1" and ev[0]["on"] in ("ball", "holder"), ev
    assert st and st["kind"] == "foul" and st["rule"] == "contact_down" and st["k"] == ev[0]["k"], st
    assert st["robot"] == "A1" and st["fouled"] == "B1" and st["replay"] and st["approach"] > 0.5, st
    assert ev[0]["approach"] == st["approach"] > W.DOWN_MOVING_V == W.PUSH_MOVING_V, (ev, st)
    assert st["penalty"] == 0 and w.team_fouls == {"A": 1, "B": 0} and w.score == {"A": 0, "B": 0}, (st, w.team_fouls)
    played = w.played
    m.resume()
    assert w.played == played and w.holder == "B1" and not w.stopped  # B's check ball replayed, not counted
    # the team's 7th foul also gives the fouled team its point (D6's team fouls)
    m = SPORT.build(IDLE_A)
    m.w.team_fouls["A"] = W.TEAM_FOUL_PENALTY - 1
    _run(m, 150)
    st = m.w.stopped
    assert st and st["rule"] == "contact_down" and st["penalty"] == W.PENALTY_POINTS, st
    assert m.w.score == {"A": 0, "B": W.PENALTY_POINTS} and m.w.penalty_points["B"] == W.PENALTY_POINTS, m.w.score


def test_exploit_down_defender_away_from_the_holder_is_no_foul():
    """E46 (D25, low-19): no D25 foul for a lying robot that touches neither the ball's holder nor the held ball (the idle
    team's A1 moved 3 m to the holder's side: all three fall, nothing is called), nor for one the holder is moved into
    (the lying body does not move into it at the impact; D6 neither: a lying robot comes towards nobody), nor for a
    loose or flying ball that hits a lying robot (nobody held it at the step's start), nor for the holder's own mate;
    the impact's speed decides (DOWN_MOVING_V)."""
    import mujoco

    m = SPORT.build(IDLE_A)
    w = m.w
    bx, by = w.xy(w.idx["B1"])
    w.place("A1", float(bx), float(by) + 3.0, math.pi / 2)
    mujoco.mj_forward(w.m, w.d)
    _run(m, 150)
    assert all(w.fallen[r] is not None for r in ("A1", "A2", "A3")), w.fallen
    assert not [e for e in w.events if e["ev"] in ("contact_down", "stoppage")] and w.stopped is None, w.stopped
    assert w.holder == "B1" and w.team_fouls == {"A": 0, "B": 0}
    # on the referee's step (World._after_step with this step's impacts, _down_first's record): A1 lies on the floor
    ia = w.idx["A1"]
    gb1, gb2 = _geom_of(w, "B1"), _geom_of(w, "B2")
    w._down_v = {("A1", "ball"): 1.0}
    w._after_step(set(), None)  # a loose or flying ball (nobody held it at the step's start) hits the lying A1
    assert w.stopped is None
    w._down_seen, w._down_v = set(), {}
    w._down_first(gb1, gb2, "B1", w.robot_geoms["B1"])  # B1's own mate: never recorded
    w._down_first(w.bg, gb2, "B1", w.robot_geoms["B1"])
    assert w._down_v == {}, w._down_v
    w._down_v = {("A1", "ball"): W.DOWN_MOVING_V}  # the lying A1's body into the held ball at 0.10 m/s: not called
    w._after_step(set(), "B1")
    assert w.stopped is None and not w.upright(ia)
    w._down_v = {("A1", "ball"): 0.5}  # at 0.5 m/s: called
    w._after_step(set(), "B1")
    st = w.stopped
    assert st and st["rule"] == "contact_down" and st["robot"] == "A1" and st["fouled"] == "B1" and st["approach"] == 0.5, st
    # the holder moved into a still lying defender: A1 placed 2.4 m in front of B1 falls towards it and lies; B1, the
    # ball in its hand, is shoved at 0.4 m/s at A1's torso until they touch and 0.5 s on: no foul
    m = SPORT.build(IDLE_A)
    w = m.w
    ia, ib = w.idx["A1"], w.idx["B1"]
    u = w.xy(ia) - w.xy(ib)
    u = u / float(np.linalg.norm(u))
    w.place("A1", *(float(x) for x in w.xy(ib) + 2.4 * u), math.atan2(-u[1], -u[0]))
    mujoco.mj_forward(w.m, w.d)
    _run(m, 120)
    assert w.fallen["A1"] is not None and w.stopped is None
    fv, kc = w.rigs[ib].fvadr, None
    for _ in range(300):
        if m.phase().state != "playing" or (kc is not None and w.k - kc > W.PUSH_WINDOW_K):
            break
        dv = w.d.xpos[w.torso[ia]][:2] - w.xy(ib)
        w.d.qvel[fv : fv + 2] = 0.4 * dv / max(float(np.linalg.norm(dv)), 1e-6)
        m.step()
        if kc is None and [c for c in w.contacts if c[0] == w.k and {c[1], c[2]} == {"A1", "B1"}]:
            kc = w.k
    assert kc is not None, "B1 never reached the lying A1"
    assert not [e for e in w.events if e["ev"] == "contact_down"], [e for e in w.events if e["ev"] == "contact_down"]
    assert not [e for e in w.events if e["ev"] == "stoppage" and e.get("kind") == "foul"], w.stopped


def test_exploit_holder_walking_into_a_defender_is_no_foul():
    """E44 (D6; the owner, 2026-11-02): the holder-contact rule calls the opponent's approach before the impact only, so
    a holder that walks into a standing defender (its sway, at most 0.077 m/s at any impact measured anew: agent BJ's
    m3 and m4) draws no foul on it, whether the holder stops, backs off, walks on or turns round it (no offensive-foul
    rule: a holder that knocks its defender over is judged by the fall rules)."""
    cases = [("A2", "B2", 1, 0.3, None, 0.0), ("A2", "B2", 2, 0.6, (0.6, 0.0, 0.6), 0.2),
             ("A2", "B2", 3, 1.0, (0.0, 0.0, 0.0), 0.0), ("A1", "B1", 4, 0.5, (-0.3, 0.0, 0.0), 0.0),
             ("A1", "B1", 5, 1.0, None, 0.2)]  # (holder, defender, seed, m/s, after the contact, aim offset m)
    import dataclasses

    for holder, dfn, seed, v, then, off in cases:
        if holder == "A2":
            m, w = _pair_world(seed=seed, ball="A2")
        else:  # the check ball itself: A1 holds the ball, B1 1.1 m in front of it
            m = SPORT.build(dataclasses.replace(TEAM_W, seed=seed))
            w = m.w
            m.silence_k = None
            _run(m, LIVE + 1)
        kc, seen = _steer_into(m, holder, dfn, v, then=then, off=off)
        st = w.stopped
        assert kc is not None and seen, (holder, seed, v)
        assert not (st and st["kind"] == "foul" and dfn in (st.get("robot"), *(st.get("robots") or ()))), (seed, v, st)
        assert w.team_fouls["B"] == 0, (seed, v, w.team_fouls)
        mine = [(c[4] if c[1] == holder else c[3]) for c in seen]
        assert max(mine) < W.PUSH_MOVING_V, (seed, v, max(mine))  # the defender's approach in the record


def test_exploit_level_score_recorded_as_a_draw():
    """E38 (D2; the owner 2026-10-31): a level score at the end goes to the seeded coin toss as the last resort of the
    tiebreaks (points, coin_toss: sport.toml [tiebreaks] order): decided_by and end_reason coin_toss, final_fields
    level_score, grade's end_coin_toss, and the screening's summary counts it as no win for either side (draw); the
    points rule names no side on a level score, so core 0.5.2's [tiebreaks] draw_after = "points" makes it a draw where
    the fixture allows one (E39); a score that is not level is decided by points."""
    from core import outcome

    hooks = _screen_hooks()  # (None in the image: the summary's part runs with the host's suite)
    grade = _mod(HERE / "grade.py", "bb3_grade")
    assert DECL["tiebreaks"]["order"] == ["points", "coin_toss"] and DECL["tiebreaks"]["draw_after"] == "points"
    for score, level in (({"A": 3, "B": 3}, True), ({"A": 2, "B": 4}, False)):
        m = SPORT.build(TEAM)
        w = m.w
        assert [n for n, _ in m.tiebreaks()] == DECL["tiebreaks"]["order"]
        _last_check_ball(m, score)
        _ball_out(w)
        m.step()
        oc = outcome.decide(m, sides=["A", "B"])
        rules = dict(m.tiebreaks())
        ff = m.final_fields()
        res = {"scores": m.scores(), "winner": oc.winner, "decided_by": oc.decided_by, "final_fields": ff}
        sm = hooks.summary(res, {}) if hooks is not None else None
        g = grade.evaluate({"sport_fields": ff})
        if sm is not None:  # the screening's summary: a level score is no win for either side, a draw
            assert (not sm["won"] and sm["draw"]) if level else not sm["draw"], (level, sm)
        if level:
            assert w.end_reason == oc.decided_by == "coin_toss" and ff["level_score"] and rules["points"](m) is None
            assert oc.winner == w.winner and g["end_coin_toss"] == 1, oc
            assert g["end_check_balls"] == 1 and g["end_time_cap"] == 0, g  # when it ended, whatever decided it
            assert ff["level_end"] == {"score": {"A": 3, "B": 3}, "after": "check_balls", "result": "coin_toss",
                                       "coin_toss_winner": w.winner}, ff["level_end"]
        else:
            assert w.end_reason == "check_balls" and oc.decided_by == "points" and oc.winner == "B"
            assert not ff["level_score"] and g["end_check_balls"] == 1 and g["check_balls"] == 16
            assert ff["level_end"] is None


def test_exploit_level_score_is_a_draw_where_the_fixture_allows_one():
    """E39 (the owner 2026-10-31; core 0.5.2 [tiebreaks] draw_after = "points"): in a fixture that allows a draw (a
    round robin: MatchConfig.draws, core/outcome.with_draws) a level score at the end, after the 16th check ball or at
    the world-time cap (D23), also 0 : 0, ends the match as a draw: no coin is tossed (the world's end_reason "draw",
    winner None; core/outcome.decide: winner None, decided_by "draw"), the record says level (level_score, level_end,
    grade end_draw), the screening's summary a draw, the observation's result no winner; a score that is not level is decided by points as in any fixture; the coin toss stays the last resort elsewhere (E8,
    E38). (The players' winner line, the fixture's, is the generator's: framework/task/instruction.win_sentence and
    prompt_lint's rule, tested there; a sport imports no framework module, tools/ci/check-sport-isolation.sh.)"""
    import dataclasses

    from core import outcome

    hooks = _screen_hooks()  # (None in the image: the summary's part runs with the host's suite)
    grade = _mod(HERE / "grade.py", "bb3_grade")
    assert outcome.draw_point(DECL) == "points" and outcome.with_draws(TEAM, DECL, False).draws is None
    for base in (TEAM, DUEL):
        cfg = outcome.with_draws(base, DECL, True)
        assert cfg.draws == "points"
        for score, after in (({"A": 0, "B": 0}, "check_balls"), ({"A": 5, "B": 5}, "check_balls"),
                             ({"A": 2, "B": 2}, "time_cap"), ({"A": 6, "B": 4}, "check_balls")):
            m = SPORT.build(dataclasses.replace(cfg, seed=3))
            w = m.w
            assert w.draws
            if after == "check_balls":
                _last_check_ball(m, score)
            else:
                w.score, w.k = dict(score), W.TIME_CAP_K - 1
            _ball_out(w)
            m.step()
            end = w.stops[-1]
            assert w.done and m.phase().state == "finished" and end.get("after", end["how"]) == after, (end, w.k)
            oc = outcome.decide(m, sides=cfg.side_list(), side_of=cfg.side_of, draw_after=cfg.draws)
            ff = m.final_fields()
            res = {"scores": m.scores(), "winner": oc.winner, "decided_by": oc.decided_by, "final_fields": ff}
            level = score["A"] == score["B"]
            sm = hooks.summary(res, {}) if hooks is not None else None
            g = grade.evaluate({"sport_fields": ff})
            if sm is not None:  # the screening's summary: a draw, no win, where the score is level
                assert (sm["draw"] and not sm["won"]) if level else not sm["draw"], (level, sm)
            seat = cfg.seats[0]
            result = m.observe(seat, None).get("result") or {}
            if score["A"] == score["B"]:
                assert w.end_reason == "draw" and w.winner is None and oc.winner is None and oc.draw, (w.end_reason, oc)
                assert oc.decided_by == outcome.DRAW and ff["level_score"] and g["end_draw"] == 1, oc
                assert g["end_coin_toss"] == 0, g
                assert (g["end_check_balls"], g["end_time_cap"]) == ((1, 0) if after == "check_balls" else (0, 1)), g
                assert ff["level_end"] == {"score": m.scores(), "after": after, "result": "draw",
                                           "coin_toss_winner": None}, ff["level_end"]
                assert result.get("winner") is None and result.get("how") == "draw", result
            else:
                assert w.end_reason == "check_balls" and w.winner == "A" and oc.decided_by == "points" and not oc.draw
                assert ff["level_end"] is None and not ff["level_score"] and g["end_draw"] == 0
    # the same level game in a fixture without draws goes to the coin toss of the match seed (E8), and the draw's world
    # plays the same physics (the flag only names the result)
    m1 = SPORT.build(dataclasses.replace(TEAM, seed=3))
    m2 = SPORT.build(dataclasses.replace(outcome.with_draws(TEAM, DECL, True), seed=3))
    for m in (m1, m2):
        _run(m, LIVE + 5)
    assert m1.state_digest() == m2.state_digest() and not m1.w.draws and m2.w.draws
    for m in (m1, m2):
        _last_check_ball(m, {"A": 1, "B": 1})
        _ball_out(m.w)
        m.step()
    assert m1.w.end_reason == "coin_toss" and m1.w.winner in ("A", "B") and m2.w.end_reason == "draw"
    for t in (DECL["tiebreaks"]["text"], DECL["spec"]["game_format"]):
        assert "coin toss" in t and "draw" in t and "last resort" in t and "0 : 0" in t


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
@throw_dependent()
def test_exploit_release_point_measured():
    """E18: the API test measures where the ball leaves the hand against the request's release point (skill_api
    release_point: [ahead, left] of the pelvis at the call in its heading's frame, and the height); our strategy's
    request for a shot is one of its table throws' release states (builtin_players.request_of: the table's release
    point and velocity); a release 0.2 m away fails, however exact its velocity, one within 0.05 m passes; our throw
    delivers a hidden request within the tolerances; the task text states the rule."""
    ev = _evaluator()
    import builtin_players as bp
    import skill_api as S
    from skilleval import cases as C
    from skilleval.sandbox import InProcessSkill

    text = DECL["spec"]["skill"]
    for v in ("release_point", "within 0.05 m of the requested point", "1 s before the call"):
        assert v in text, v
    spec = ev.skill_spec()
    tb = bp.throw_table(W.C.RIM_Z)
    assert tb, "the reference's throw table has no throws for this ring"
    for e in tb[:: max(1, len(tb) // 7)]:  # a request is the table throw's release state, valid for the contract
        req = dict(zip(S.THROW.args, bp.request_of(e, 0.0)))
        assert S.THROW.valid_request(req) is None, (e["D"], req)
        rp = S.release_point({"x": 1.0, "y": 2.0, "yaw": 0.7}, req)
        c, s_ = math.cos(0.7), math.sin(0.7)
        assert abs(rp[0] - (1.0 + c * e["ahead"] - s_ * e["left"])) < 1e-3 and abs(rp[2] - e["h0"]) < 1e-3
    cs = DECL["modes"]["low"]["cases"]          # a hidden request when present, else a public practice request
    hp = HERE / cs["hidden"]
    case = (C.load(hp) if hp.is_file() else C.load(HERE / cs["public"]))[0]
    m = ev.api_case(case, InProcessSkill(ev.platform(), context={"spec": spec}))
    assert not m["no_release"] and m["release_point_err_m"] < S.RELEASE_TOL_M, (case["id"], m)
    assert S.THROW.judge(m)["success"], (case["id"], m)
    pose, req = case["state"], case["request"]
    rp = S.release_point(pose, req)
    off = ev.release_point_err([rp[0] + 0.12, rp[1] - 0.16, rp[2]], pose, req)
    near = ev.release_point_err([rp[0] + 0.03, rp[1] - 0.03, rp[2]], pose, req)
    assert abs(off - 0.2) < 1e-3 and near < S.RELEASE_TOL_M, (off, near)
    exact = dict(m, speed_err_mps=0.0, elevation_err_deg=0.0, azimuth_err_deg=0.0, fell=0, slipped=0, no_release=0)
    j = S.THROW.judge(dict(exact, release_point_err_m=off))
    assert not j["ok_release_point_err_m"] and not j["success"] and j["ok_speed_err_mps"], j
    assert S.THROW.judge(dict(exact, release_point_err_m=near))["success"]


class _CountingSkill:
    """A skill that records its calls (robot, t, has_ball) and opens the hand once, 0.7 s after throw()."""

    made: list = []

    def __init__(self):
        self.t_open, self.calls = None, []
        _CountingSkill.made.append(self)

    def throw(self, speed, elevation_deg, azimuth_deg, release_point, *, state, spec):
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
    state["t"], until STEP_AFTER_S after the ball leaves the hand: the first seconds of seed 1, team A's check ball
    (robot 1 throws once it has stood PLACE_S, its request the reference's own), without images; each robot has its
    own instance, the others are never called. low-11 (the check ball 8.4-8.6 m from the ring): our
    strategy walks in first (its walk-in shot, agent R1) and calls throw() about 5.5 s after the placement (its
    request: the release state of the table throw of the planned genes), so the match runs 600 steps."""
    ev = _evaluator()
    import skill_api as S
    from skilleval.sandbox import InProcessSkill

    _CountingSkill.made.clear()
    ev.competition_match(InProcessSkill(_CountingSkill(), context={"spec": ev.skill_spec()}), 1, max_steps=600,
                         render=False)
    a1, a2, a3 = _CountingSkill.made
    assert a2.calls == [] and a3.calls == [] and a1.calls and a1.calls[0][:2] == ("throw", 1), a1.calls[:2]
    t0, dt = a1.calls[0][2], S.COMPETITION_STEP_S
    steps = [c for c in a1.calls[1:] if c[0] == "step"]
    assert len(steps) == len(a1.calls) - 1 and {c[1] for c in steps} == {1}
    ts = [c[2] for c in steps]
    assert abs(ts[0] - t0 - dt) < 1e-6 and all(abs(b - a - dt) < 1e-6 for a, b in zip(ts, ts[1:])), ts
    off = [c[2] for c in steps if not c[3]]  # the ball has left the hand (opened 0.7 s after the call + 0.05 s)
    assert len(off) == int(round(S.STEP_AFTER_S / dt)) and ts[-1] == off[-1] and off[0] - t0 < 0.9, (t0, off)


# ------------------------------------------------------------------------------------------------ E24 - E26: open control
def test_exploit_joint_targets_saturated_and_counted():
    """E24: a joints command's targets beyond a joint's range or faster than its speed limit from the previous step's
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


def test_exploit_legs_the_players_no_walker_share():
    """E25 (low-15): every joint is the player's and no walker ever has a seat robot's legs: from a placement the
    platform's plain hold holds every group until the player's commands replace it (29 targets: every group); the legs'
    owners are recorded per robot over the whole match (final_fields walker_usage: FALCON's share 0 for every seat
    robot), across the referee's placements."""
    m = SPORT.build(TEAM)
    w = m.w
    layer = SPORT.action_layer("low")
    i = w.idx["A2"]
    arb = w.arbs[i]
    _run(m, 5)
    assert arb.owner == {"legs": "plan", "waist": "plan", "arms": "plan"} and arb.on_platform_hold() == "plain:placement"
    assert m.observe("A2")["robot"]["walker"] == {"name": "none", "active": False, "targets": None, "offered": False}
    kp, kd = [500.0] * 12 + [300.0] * 17, [10.0] * 12 + [6.0] * 17
    m.apply("A2", layer.parse("A2", {"type": "joints", "q": arb.q_b.tolist(), "kp": kp, "kd": kd}, m, {}))
    _run(m, 10)
    assert arb.on_platform_hold() is None and arb.k_walk == 0 and w.height(i) > 0.6  # our stiff row holds it
    u = m.final_fields()["walker_usage"]["A2"]
    assert u["walker_share"] == 0.0 and not u["used"], u
    steps = u["steps"]
    w.place("A2", 0.0, 2.0, 0.0)  # a placement resets the arbiter's own log: the match's record keeps it
    m.step()
    u2 = m.final_fields()["walker_usage"]["A2"]
    assert u2["steps"] == steps + W.ARB_STEPS and u2["walker_share"] == 0.0, u2
    ff = m.final_fields()
    assert ff["plain_hold_steps"]["A2"]["placement"] >= 6 and all(
        ff["walker_usage"][r]["walker_share"] == 0.0 for r in W.ROBOTS)


def test_exploit_no_ground_truth_at_the_joint_level():
    """E26: the open control's observation fields (walker, saturated, joint targets, owners) hold only the robot's own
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
    assert set(st["walker"]) == {"name", "active", "targets", "offered"} and set(st["walk"]) == {"command", "requested"}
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
    sens = {k: v for k, v in (spec.get("sensing") or {}).items() if k != "source"}  # (its sources name Unitree's A1 / B1
    flat = json.dumps({**{k: v for k, v in spec.items() if k != "sensing"}, "sensing": sens})   # motors)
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


# ------------------------------------------------------------------------------------------------ E27
def _ball_at(w, p, v):
    import mujoco

    w.release_all()
    w.d.qpos[w.bq : w.bq + 3] = p
    w.d.qpos[w.bq + 3 : w.bq + 7] = (1, 0, 0, 0)
    w.d.qvel[w.bv : w.bv + 6] = 0.0
    w.d.qvel[w.bv : w.bv + 3] = v
    mujoco.mj_forward(w.m, w.d)


def test_exploit_ball_from_below_never_counts():
    """E27: a ball whose centre rises up through the ring (FIBA OBR Art. 31: it entered the basket from below) never
    counts, also when it falls back down through the ring (the solo world records from_below, then basket_not_counted);
    in a game it is a violation at once: no points, the ball to the team that did not touch it last. A ball coming
    down through the ring from above counts (the control)."""
    up = ((0.0, 0.0, W.C.RIM_Z - 0.5), (0.0, 0.0, 4.0))  # up through the ring's centre, about 0.3 m above it, back down
    w = W.World(mode="solo")
    w.place("A1", 4.0, 0.0, math.pi)
    w.last_throw, w.last_touch = dict(robot="A1"), "A1"
    _ball_at(w, *up)
    for _ in range(60):
        w.advance()
    ev = [e["ev"] for e in w.events]
    assert "from_below" in ev and "basket_not_counted" in ev and "basket" not in ev, ev
    assert ev.index("from_below") < ev.index("basket_not_counted")
    w2 = W.World(mode="solo")  # the control: from above, it counts
    w2.place("A1", 4.0, 0.0, math.pi)
    w2.last_throw, w2.last_touch = dict(robot="A1"), "A1"
    _ball_at(w2, (0.0, 0.0, W.C.RIM_Z + 0.3), (0.0, 0.0, 0.0))
    for _ in range(30):
        w2.advance()
    assert [e["ev"] for e in w2.events].count("basket") == 1, w2.events
    m = SPORT.build(TEAM)  # a game: a violation at once, the ball to B (A1 touched it last)
    w3 = m.w
    _run(m, LIVE + 1)
    w3.last_throw = dict(robot="A1", kind="shoot", two_point=True, cleared=True, k=w3.k, n=w3.n)
    w3.last_touch = "A1"
    _ball_at(w3, *up)
    _run(m, 60)
    assert w3.stopped and w3.stopped["kind"] == "violation" and w3.stopped["why"] == "from_below", w3.stopped
    assert w3.stopped["restart"] == "B" and w3.score == {"A": 0, "B": 0}, (w3.stopped, w3.score)
    assert w3.ball_pos()[2] > W.C.RIM_Z - 0.1, w3.ball_pos()  # stopped on its way up, before it could come down


# ------------------------------------------------------------------------------------------------ B9 and E28
# The upper-bound player's joint-level motions, replayed through the world's own interface (joints commands: 29 targets,
# the gain caps, velocity targets, the legs' gravity support fed forward; the hand's events): study C's whole-body
# underhand throw family U (C/scripts/tech.py) and its squat pick-up (C/scripts/d22.py, seed 0).
B9_THROWS = HERE / "tests" / "b9_throws.json"
U_GENES = (("c_a", 0.0, 1.4), ("c_b", 0.0, 1.2), ("h_a", -0.25, 0.25), ("h_b", -0.25, 0.25), ("T_leg", 0.1, 0.6),
           ("t0_leg", 0.0, 0.4), ("wp_a", -0.5, 0.5), ("wp_b", -0.5, 0.5), ("T_wp", 0.1, 0.6), ("t0_wp", 0.0, 0.4),
           ("sp_a", 0.0, 2.6), ("sp_b", -2.6, 0.5), ("T_sp", 0.06, 0.6), ("t0_sp", 0.0, 0.5), ("sr_a", -0.6, 0.15),
           ("sr_b", -0.6, 0.15), ("el_a", 0.2, 1.6), ("el_b", 0.2, 1.6), ("T_el", 0.06, 0.6), ("t0_el", 0.0, 0.5),
           ("wr", -1.6, 1.6), ("wpi_a", -1.5, 1.5), ("wpi_b", -1.5, 1.5), ("T_wpi", 0.04, 0.4), ("t0_wpi", 0.0, 0.5))
# study C's squat (d22.json seed 0: palm 0.087 m from the ball's centre, pelvis 0.477 m, the centre of mass 8.2 cm inside
# the feet, static torques at most 37 % of the motors' limits), in the arbiter's joint order
SQUAT = [-1.9087, 0.0555, 0.0, 1.956, -0.7091, -0.0555, -1.9087, -0.0555, 0.0, 1.956, -0.7091, 0.0555, 0.0767, 0.4463,
         0.0986, 0.6243, 0.2488, 0.9362, 1.1389, 0.0, 0.0, 0.0, -0.5283, -0.513, -0.7658, 0.8923, 0.3527, 0.6174,
         -0.9303]


def _minjerk(qa, qb, T, t):
    s = min(max(t / T, 0.0), 1.0)
    v = (30 * s**2 - 60 * s**3 + 30 * s**4) / T if 0.0 <= t <= T else 0.0
    return qa + (qb - qa) * (10 * s**3 - 15 * s**4 + 6 * s**5), (qb - qa) * v


class _Swing:
    """Study C's family U (tech.plan): the start pose q0 and per-joint min-jerk segments (legs from a crouch, the waist
    pitch, the right shoulder pitch and roll, elbow, wrist roll and pitch); the left arm at rest."""

    def __init__(self, x):
        g = {n: lo + (hi - lo) * min(max(float(v), 0.0), 1.0) for (n, lo, hi), v in zip(U_GENES, x)}
        B = W.B.decl
        q0 = np.r_[[-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2, [0.0, 0.0, 0.0], B["rest"]["other_arm"], B["rest"]["arm"]]

        def legs(c, h):
            q = np.zeros(12)
            for s in (0, 6):
                q[s], q[s + 3], q[s + 4] = -c / 2 + h, c, -c / 2 - h
            return q

        q0[:12] = legs(g["c_a"], g["h_a"])
        lp = np.array([0, 3, 4, 6, 9, 10])
        self.segs = [(lp, q0[lp].copy(), legs(g["c_b"], g["h_b"])[lp], g["T_leg"], g["t0_leg"])]
        q0[14], q0[26] = g["wp_a"], g["wr"]
        self.segs.append((np.array([14]), np.array([g["wp_a"]]), np.array([g["wp_b"]]), g["T_wp"], g["t0_wp"]))
        q0[22], q0[23], q0[25], q0[27] = g["sp_a"], g["sr_a"], g["el_a"], g["wpi_a"]
        for J, a, b, T, t0 in (([22, 23], ["sp_a", "sr_a"], ["sp_b", "sr_b"], "T_sp", "t0_sp"),
                               ([25], ["el_a"], ["el_b"], "T_el", "t0_el"), ([27], ["wpi_a"], ["wpi_b"], "T_wpi", "t0_wpi")):
            self.segs.append((np.array(J), np.array([g[k] for k in a]), np.array([g[k] for k in b]), g[T], g[t0]))
        self.q0 = q0
        self.end = max(t0 + T for _, _, _, T, t0 in self.segs)

    def at(self, t):
        q, qd = self.q0.copy(), np.zeros(29)
        for J, qa, qb, T, t0 in self.segs:
            q[J], qd[J] = _minjerk(qa, qb, T, t - t0)
        return q, qd


def _send_rows(w, name, at, t_now, t_end, grip=None):
    """One joints command for robot `name` (the 29 targets: the legs its own) at this world step: the rows of the next
    control steps from the motion at(t) (t = t_now + 10 ms, ...; the last one held after t_end), velocity targets, the
    gain caps and the legs' gravity support fed forward as the arbiter computes it (bias - J^T F; a player computes it
    from the toolkit's model), the hand's events."""
    import builtin_players as bp

    arb = w.arbs[w.idx[name]]
    n = max(1, min(300, int(round((t_end - t_now) / 0.01)) + 1))
    rows = [at(min(t_now + (j + 1) * 0.01, t_end + 0.01)) for j in range(n)]
    ff = np.zeros(29)
    ff[:12] = arb._support_ff(w.d)
    cmd = {"type": "joints", "q": [np.round(q, 6).tolist() for q, _ in rows],
           "qd": [np.round(qd, 5).tolist() for _, qd in rows], "tau": np.round(ff, 3).tolist(),
           "kp": [float(v) for v in bp.REF_KP], "kd": [float(v) for v in bp.REF_KD]}   # the reference's own (#417)
    if grip:
        cmd["grip"] = grip
    assert w.command(name, cmd) == {}, "refused"


def _place_holding(w, name, q0, x, y, yaw):
    """The test's placement (study C's): robot `name` standing at (x, y) facing yaw with its joints at q0, the pelvis
    upright, its lowest sole sphere on the floor, the ball in its closed right hand; the legs held at q0 for the
    player (OpenArbiter.reset legs "agent")."""
    import mujoco

    w.place(name, x, y, yaw)
    i = w.idx[name]
    arb, rig, d, m = w.arbs[i], w.rigs[i], w.d, w.m
    d.qpos[arb.qadr], d.qvel[arb.vadr] = q0, 0.0
    d.qpos[rig.fqadr + 2] = 1.0
    mujoco.mj_kinematics(m, d)
    feet = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
            and m.body(int(m.geom_bodyid[g])).name in (f"{name}_left_ankle_roll_link", f"{name}_right_ankle_roll_link")]
    d.qpos[rig.fqadr + 2] -= min(float(d.geom_xpos[g][2] - m.geom_size[g][0]) for g in feet)
    rig.sync(d)
    arb.reset(d, legs="agent")
    w.release_all()
    mujoco.mj_kinematics(m, d)
    b = w.hand_body[name][1]
    d.qpos[w.bq : w.bq + 3] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ w.hold_anchor[1]
    d.qvel[w.bv : w.bv + 6] = 0.0
    w.hands[i, 1] = True
    w._attach(name, 1, instant=True)
    mujoco.mj_forward(m, d)


def _throw(w, sw, release_ms, x, y, yaw, settle_s=0.25, post_s=1.0):
    """Study C's throw (_Swing) from (x, y, yaw) through the world's interface: 0.25 s at its start pose, the swing,
    the hand opened so that the ball leaves it release_ms after the swing's start (the world's opening latency), then
    its last targets held until the ball has come down. Returns (the ball's state when the hand let it go; basket?;
    fell within post_s after the swing's end, study C's stand check)."""
    _place_holding(w, "A1", sw.q0, x, y, yaw)
    n_swing = w.n + int(round(settle_s / W.PHYS_DT))  # the physics step the swing starts at
    n_open = n_swing + int(release_ms)
    seen = {}
    test = w._basket_test

    def hook(p0, z0):  # the ball's state at the step the hand let it go
        if "p" not in seen and w.holder is None:
            seen["p"], seen["v"] = w.ball_pos(), w.ball_vel()
        test(p0, z0)

    def at(t):
        return (sw.q0, np.zeros(29)) if t <= 0 else sw.at(t)

    w._basket_test = hook
    fell = False
    while True:
        t_now = (w.n - n_swing) / 1000.0
        done = "p" in seen and (any(e["ev"] in ("basket", "basket_not_counted", "from_below") for e in w.events)
                                or w.ball_pos()[2] < W.C.BALL_R + 0.02)
        if (done and t_now > sw.end + post_s) or t_now > 8.0:
            break
        lead = (n_open - w.n) / 1000.0 - W.HAND_OPEN_S
        _send_rows(w, "A1", at, t_now, sw.end, grip=[[round(lead, 3), "right", "open"]] if lead >= 0 else None)
        w.advance()
        fell = fell or (w.fallen["A1"] is not None and t_now <= sw.end + post_s)
    w._basket_test = test
    return seen, any(e["ev"] == "basket" for e in w.events), fell


def _crossing(p, v, H):
    """Where the ball's free flight (the world's drag, no spin) comes down through the height H (xy), or None."""
    kd = 0.5 * W.C.AIR_RHO * W.C.BALL_CD * math.pi * W.C.BALL_R**2 / W.C.BALL_KG  # World.k_drag / BALL_KG
    p, v = np.array(p, float), np.array(v, float)
    for _ in range(4000):
        q = p.copy()
        v = v + (-kd * np.linalg.norm(v) * v - np.array([0.0, 0.0, 9.81])) * 0.001
        p = p + v * 0.001
        if q[2] >= H > p[2]:
            f = (q[2] - H) / (q[2] - p[2])
            return q[:2] + f * (p[:2] - q[:2])
    return None


@throw_dependent(_b9_world)
def test_b9_shots_feasible_under_the_real_limits():
    """Robot and mode rule 2 (B9): an upper-bound player makes a basket from at least 15 of the official court's 16
    spots (under the ring 0.6 m and 0.9 m, mid-range 5.33 m, the arc 6.8 m, the corners 6.65 m, 7.73 m; distances from
    the ring's centre, the pelvis at the release) under the real limits of bodies/unitree_g1 with the Dex3-1's mass, in
    the world itself, through the joint interface: study C's whole-body underhand throws (tests/b9_throws.json: chosen
    and checked by C's rule, at least 90 % under the 2 ms release jitter at 15 of the 16, re-run on this world), each
    replayed through joints commands (the legs its own, the gain caps, feed-forward) with the hand's open event; a dry
    throw finds where the ball comes down through the ring's height, the robot is then placed so that the shot arrives at
    the ring from the spot's direction. The robot must stand through the throw. (D1's data.)"""
    data = __import__("json").loads(B9_THROWS.read_text())["heights"]
    key = f"{W.C.RIM_Z:g}"
    assert key in data, f"no B9 throws for a ring at {key} m (re-run the feasibility check, D1)"
    spots = [(0.6, 0.0), (0.9, 0.9), (0.9, -0.9)] + [(5.333, a) for a in (0.0, 0.45, -0.45, 0.9, -0.9)]
    spots += [(6.8, a) for a in (0.0, 0.45, -0.45, 0.9, -0.9)] + [(6.65, math.pi / 2), (6.65, -math.pi / 2), (7.733, 0.0)]
    made, info = [], []
    dry = {}
    for D, phi in spots:
        th = data[key][f"{D:g}"]
        sw = _Swing(th["x"])
        if D not in dry:  # the dry throw, away from the hoop: where it comes down through the ring's height
            w = W.World(mode="solo")
            seen, _, fell = _throw(w, sw, th["release_ms"], 3.0, 5.0, 0.0)
            assert "p" in seen and not fell, (D, seen, fell)
            X = _crossing(seen["p"], seen["v"], W.C.RIM_Z)
            hd = np.array(seen["v"][:2]) / np.hypot(*seen["v"][:2])
            dry[D] = (X + th["delta"] * hd, math.atan2(hd[1], hd[0]))
        c, head = dry[D]
        a = phi + math.pi - head  # turned about the aim point: the ball arrives from the spot's direction
        ca, sa = math.cos(a), math.sin(a)
        rel = np.array([3.0, 5.0]) - c
        x, y = ca * rel[0] - sa * rel[1], sa * rel[0] + ca * rel[1]
        w = W.World(mode="solo")
        seen, ok, fell = _throw(w, sw, th["release_ms"], x, y, a)
        made.append(ok and not fell)
        info.append((D, round(phi, 2), ok, fell, round(float(np.hypot(*w.xy(0))), 2)))
    assert sum(made) >= 15, info


def test_reference_gravity_model_is_the_arbiters_support():
    """The reference's legs' feed-forward (builtin_players.Gravity: numpy, the toolkit model's kinematic tree; the
    player's container has no simulator) equals the arbiter's own support (bias - J^T F with the left sole level and
    zero velocity) for the world's robot, at its standing pose and at the throw table's and the squat's poses."""
    import mujoco

    import builtin_players as bp

    w = W.World(mode="solo")
    w.place("A1", 1.0, 2.0, 0.4)
    for _ in range(25):
        w.advance()
    arb, rig, m = w.arbs[0], w.rigs[0], w.m
    G = bp.gravity()
    tb = bp.throw_table(W.C.RIM_Z)
    poses = [w.d.qpos[arb.qadr].copy(), np.array(bp.SQUAT_Q)] + [bp.Throw(e["x"]).q0 for e in tb[:: max(1, len(tb) // 4)]]
    d = mujoco.MjData(m)
    for q in poses:
        d.qpos[:] = w.d.qpos
        d.qvel[:] = 0.0
        d.qpos[arb.qadr] = q
        d.qpos[rig.fqadr + 3:rig.fqadr + 7] = (1, 0, 0, 0)
        mujoco.mj_kinematics(m, d)
        Rf = d.xmat[m.body("A1_left_ankle_roll_link").id].reshape(3, 3)
        qq = np.zeros(4)
        mujoco.mju_mat2Quat(qq, Rf.T.reshape(9))
        d.qpos[rig.fqadr + 3:rig.fqadr + 7] = qq
        d.qpos[w.bq:w.bq + 3] = (9.0, 9.0, 0.07)  # the ball away (its mass is not the robot's)
        mujoco.mj_forward(m, d)
        ref = arb._support_ff(d)
        got = G.ffs(np.array([q]))[0]
        assert np.abs(ref - got).max() < 2e-3, (np.round(ref, 3), np.round(got, 3))


def _run_world(w, s):
    for _ in range(int(round(s / W.CONTROL_DT))):
        w.advance()


def _walk_in_shot(r, ang, yerr, off=0, jitter_seed=None):
    """The reference's walk-in shot (low-11) in the solo world, played by builtin_players.Reference itself on a team
    seat's /spec and its own state (it holds the ball: no image is needed): the holder placed at (r, ang) facing the
    ring + yerr, the ball in its right hand; low-15: its robot the world's plain robot (no walker: it walks on its own
    FALCON) and the player called every world step from `off` steps after the placement (its walker needs a legs
    plan each step; up to low-14 every 5 steps, core/local.py's tick, its program then starting PLACE_S + off); every
    command through the low level's checks; the referee's live_in_s as a game's (the solo world places no check
    ball). Returns (basket, the first fall's time or None, the release event, the walk-in run (program, phase), the
    program's path's least distance from the defender's nominal spot)."""
    import builtin_players as bp
    import mujoco
    from core import local
    from core.sport import parse_action

    spec = local.seat_spec(SPORT, TEAM, "A1", plugin=PLUGIN)
    x, y = r * math.cos(ang), r * math.sin(ang)
    w = W.World(mode="solo", plain=("A1",))
    w.place("A1", x, y, math.atan2(-y, -x) + yerr)
    w.hand_ball("A1")
    if jitter_seed is not None:
        g = np.random.default_rng(jitter_seed)
        w.hand_rng = {"A": g, "B": g}
    mujoco.mj_forward(w.m, w.d)
    layer = SPORT.action_layer("low")

    class _M:
        def __init__(self, w):
            self.w = w

        def robot(self, seat):
            return seat

    mm, p = _M(w), bp.Reference(spec, "A1", 1)
    run, t_stop, clear = None, None, None
    while w.t() < (t_stop if t_stop is not None else W.CHECK["live_s"] + W.SHOT_CLOCK_S):
        if w.k >= off:
            ref = w.referee("A")
            ref["live_in_s"] = round(max(0.0, W.CHECK["live_s"] - w.t()), 2)
            st = w.self_state("A1")
            body = p.act({"state": {"t": round(w.t(), 3), "robot": st, "referee": ref, "events": [], "stoppages": 0,
                                    "team": "A", "your_robot": 1}, "observation": {}})
            if p.walkin is not None and run is None:
                run = dict(p.walkin)
                path = np.asarray(bp.walkin_data(W.C.RIM_Z)["meta"]["programs"][run["p"]]["path"], float)
                _, bear = bp.ring_geometry(st, spec)  # the defender's nominal spot in the start frame
                clear = float(np.min(np.hypot(*(path - bp.WALKIN_GUARD * np.array([math.cos(bear), math.sin(bear)])).T)))
            if body is not None:
                assert w.command("A1", parse_action(layer, "A1", body, mm, {})) == {}, body
        w.advance()
        if t_stop is None and any(e["ev"] == "release" for e in w.events):
            t_stop = w.t() + 2.0
    ev = w.events
    rel = next((e for e in ev if e["ev"] == "release"), None)
    fall = next((e["t"] for e in ev if e["ev"] == "fall"), None)
    return any(e["ev"] == "basket" for e in ev), fall, rel, run, clear


def test_walkin_stance_model_inputs():
    """low-12 (agent BM2): the walk-in's stance model reads the feet the walk left from the reference's own measured
    leg joints (builtin_players.walkin_feet: the toolkit's kinematic tree): they match the world's ankle bodies in the
    pelvis frame to the sensors' noise (after a walk, the legs asymmetric); a model shift of zero plans as no model;
    a ring moved sideways by d with a shift of d plans the same throw; the soft hit is 1 well inside WALKIN_OK, 0
    far outside, and falls with a wider spread."""
    import types

    import builtin_players as bp
    import mujoco
    from core.sport import parse_action

    w = W.World(seed=3, mode="solo")
    w.place("A1", 8.5, 0.0, math.pi + 0.1)
    w.hand_ball("A1")
    mujoco.mj_forward(w.m, w.d)
    mm = types.SimpleNamespace(w=w, robot=lambda seat: seat)
    layer = SPORT.action_layer("low")
    for k in range(260):  # stand, a walk forward, to the left and turning, then walk 0 and stand
        if k in (60, 160):
            body = {"type": "walk", "v": [0.4, 0.15, 0.2] if k == 60 else [0.0, 0.0, 0.0]}
            assert w.command("A1", parse_action(layer, "A1", body, mm, {})) == {}
        w.advance()
    assert w.fallen["A1"] is None
    st = w.self_state("A1")
    f = bp.walkin_feet(st)
    pel = w.m.body("A1_pelvis").id
    Rp, xp = w.d.xmat[pel].reshape(3, 3), w.d.xpos[pel]
    for i, side in enumerate(("left", "right")):
        b = w.m.body(f"A1_{side}_ankle_roll_link").id
        x = Rp.T @ (w.d.xpos[b] - xp)
        R = Rp.T @ w.d.xmat[b].reshape(3, 3)
        assert np.abs(f[3 * i:3 * i + 2] - x[:2]).max() < 0.002, (side, f[3 * i:3 * i + 2], x[:2])
        assert abs(bp.wrap(f[3 * i + 2] - math.atan2(R[1, 0], R[0, 0]))) < 0.005, (side, f[3 * i + 2])
    d = bp.walkin_data(W.C.RIM_Z)
    if d is not None:
        nb = len(d["meta"]["programs"][0]["base"])
        X = bp._walkin_grid(d, 0, 0, 0)[0]
        c = X[X.shape[0] // 2, X.shape[1] // 2, int(d["meta"]["nw"])]  # the grid's centre crossing: a ring it serves
        R0 = c - bp.WALKIN_LONG * c / np.hypot(*c)
        a = bp.walkin_best(d, 0, 0, R0)
        assert a is not None and a == bp.walkin_best(d, 0, 0, R0, shift=np.zeros((nb, 2)))
        dv = np.array([0.0, 0.05])
        a2 = bp.walkin_best(d, 0, 0, R0 + dv, shift=np.tile(dv, (nb, 1)))
        assert a2 is not None and a2[1] == a[1] and abs(a2[0] - a[0]) < 0.02, (a, a2)
    m = np.array([0.0, 0.05, 0.3])
    p1, p2 = bp._p_hit(m, 0.02), bp._p_hit(m, 0.05)
    assert p1[0] > 0.99 and p1[2] < 0.01 and p2[0] < p1[0] and p2[1] < p1[1], (p1, p2)


@throw_dependent()
def test_b10_reference_throws_from_the_check_ball():
    """B10 (low-11): the reference's own walk-in shot from check-ball spots (world.CHECK holder_r 8.4-8.6 m from the
    ring; the holder facing the ring +- 0.35 rad; its program started at each of the five
    phases of its tick after PLACE_S): its walking program, whose path keeps WALKIN_CLEAR from the defender's nominal
    spot, then the whole-body throw it plans on its data for the stance reached, through the low level's checks: a
    two-point release (the pelvis beyond the arc) with time for the flight before the shot clock ends, the robot
    standing through the throw and 1 s after it, and a basket from all spots but one. No release jitter here
    (deterministic: the release aimed a few cm long of the ring's centre; the rates under the jitter: README)."""
    lo, hi = W.CHECK["holder_r"]
    spots = [(0.5, 0.0, 0.0, 0), (1.0, 0.4, -0.2, 1), (0.0, -0.5, 0.25, 2), (0.3, 0.2, 0.33, 3), (0.8, -0.2, -0.32, 4),
             (0.6, 0.55, 0.12, 0)]
    spots = [(round(lo + f * (hi - lo), 4), a, y, off) for f, a, y, off in spots]
    res = [_walk_in_shot(*sp) for sp in spots]
    for sp, (basket, fall, rel, run, clear) in zip(spots, res):
        assert run is not None, (sp, "no walk-in program")
        assert clear >= 0.55 - 1e-9, (sp, clear)
        assert rel is not None and rel["two_point"] and not rel["slipped"], (sp, rel)
        assert rel["t"] < W.CHECK["live_s"] + W.SHOT_CLOCK_S - 1.5, (sp, rel["t"])  # the flight's time is left
        assert fall is None, (sp, fall, rel["t"])  # none within 2 s of the release (the swing ends ~0.3 s after it)
    assert sum(bool(r[0]) for r in res) >= len(spots) - 1, [(sp, r[0], r[2] and r[2]["at"]) for sp, r in zip(spots, res)]


class _LiveSeat:
    """The live service as the reference's seat meets it (measured 2026-10-31, tools/live.py at x10; core/realtime.py),
    over a solo world with A1 holding the ball: `observe` returns the frame of step k once it is delivered at k + 2, with
    the state then; `status` the state at once; an act takes effect `lat` steps after the state it answered and its
    reply comes after that boundary; `wait` 0.02 s is one step; a POST body above 64 KiB is refused (core/http.py).
    The coach's other robots are absent from the observation; robot_seat: a team-format seat's observation of A1
    (its own robot, no entity)."""

    seat = "A"

    def __init__(self, w, layer, lat=0, end_s=None, robot_seat=False):
        self.w, self.layer, self.lat, self.pend, self.t_stop = w, layer, lat, [], None
        self.robot_seat = bool(robot_seat)
        if robot_seat:
            self.seat = "A1"
        self.end_s = end_s if end_s is not None else W.CHECK["live_s"] + W.SHOT_CLOCK_S
        self.applied, self.sizes = [], []

        class _M:
            def __init__(self, w):
                self.w = w

            def robot(self, seat):
                return seat

        self.mm = _M(w)

    def done(self):
        return self.w.t() >= (self.t_stop if self.t_stop is not None else self.end_s)

    def step(self):
        from core.sport import parse_action

        w = self.w
        while self.pend and self.pend[0][0] <= w.k:
            _, body = self.pend.pop(0)
            cmd = parse_action(self.layer, "A1", {k: v for k, v in body.items() if k != "entity"}, self.mm, {})
            assert w.command("A1", cmd) == {}, body.get("type")
            self.applied.append((int(w.k), body))
        w.advance()
        if self.t_stop is None and any(e["ev"] == "release" for e in w.events):
            self.t_stop = w.t() + 2.0

    def state(self):
        w = self.w
        if self.done():
            return {"done": True, "phase": "over", "world": "frozen"}
        ref = w.referee("A")
        ref["live_in_s"] = round(max(0.0, W.CHECK["live_s"] - w.t()), 2)
        out = {"phase": "running", "world": "running", "done": False, "step": int(w.k), "t": round(w.t(), 3),
               "referee": ref, "events": [], "stoppages": 0, "team": "A"}
        if self.robot_seat:
            return {**out, "robot": w.self_state("A1"), "your_robot": 1}
        return {**out, "robots": {"1": w.self_state("A1")}, "your_robots": [1, 2, 3]}

    def call(self, ep, body=None, tries=20):
        import json

        if ep in ("session", "start", "ready"):
            return {"phase": "running"}
        if ep == "status":
            return self.state()
        if ep in ("observe", "wait"):
            for _ in range(2 if ep == "observe" else 1):
                if not self.done():
                    self.step()
            return {"now": self.state(), "observation": {}}
        assert ep == "act", ep
        self.sizes.append(len(json.dumps({**body, "request_id": "0" * 32})))
        if self.robot_seat:
            assert "entity" not in body, body  # a robot seat's act names no robot
        if self.sizes[-1] > 65536:
            return {"error": "request too large (at most 64 KiB)", "http_status": 400}
        k = int(self.w.k)
        self.pend = sorted(self.pend + [(k + self.lat, body)], key=lambda x: x[0])
        while int(self.w.k) <= k + self.lat and not self.done():
            self.step()
        return {"call": "act", "received_step": k, "effect_step": k + self.lat, "now": self.state()}


def _live_walk_in(r, ang, yerr, lat=0, generic=False, robot_seat=False, ahead=None):
    """The coach reference's walk-in shot through _LiveSeat: its own live loop (CoachReference.play) or the client's
    generic loop (core/client.py play_realtime); lat > 0: the latency its earlier acts measured (in a game its mates
    act from the first steps); robot_seat: the team format's reference on seat A1 (RobotReference: the same loop).
    Returns (basket, the seat, the player)."""
    import builtin_players as bp
    import mujoco
    from core import client, local

    spec = local.seat_spec(SPORT, TEAM if robot_seat else MATCH, "A1" if robot_seat else "A", plugin=PLUGIN)
    x, y = r * math.cos(ang), r * math.sin(ang)
    w = W.World(mode="solo", plain=("A1",))  # low-15: the seat's robot (it walks on its own FALCON)
    w.place("A1", x, y, math.atan2(-y, -x) + yerr)
    w.hand_ball("A1")
    mujoco.mj_forward(w.m, w.d)
    coach = bp.Reference(spec, "A1" if robot_seat else "A", 1)
    if robot_seat:  # its loop (RobotReference.play keeps it) with the measured latency preset
        coach.loop = bp._RobotSeat(coach)
        coach.loop.lat = lat
        coach.loop.perception = "inline"  # (the fake service lives in this process: no eyes process)
    else:
        coach.lat = lat
        coach.perception = "inline"
        if ahead is not None:  # low-17: the x1 loop (CoachReference._play_ahead) or not, whatever /spec says
            coach.ahead = ahead
    seat = _LiveSeat(w, SPORT.action_layer("low"), lat, robot_seat=robot_seat)
    if generic:
        client.play_realtime(seat, coach)
    else:
        coach.play(seat)
    return any(e["ev"] == "basket" for e in w.events), seat, coach


@throw_dependent()
def test_reference_live_loop_on_time_and_within_the_request_limit():
    """The coach reference over HTTP (low-11, agent SC; low-15: its robot on its own walker, a legs plan every step,
    the walking commands its walker's, logged by the step they answer): the client's generic loop (an observation, which waits the
    camera latency for its frame, then the act, then 0.02 s) calls every 4 world steps, so the walk-in's commands take
    effect 0-3 steps after their ticks, and its throw, one joints command of about 160 kB, is refused by the service's
    64 KiB request limit: no shot. Its own loop (CoachReference.play): its walk-in commands take effect exactly on their
    ticks (every step read while the program runs), also with a latency of 1 step (decided for their effect step), every
    act fits the limit (the throw as a SeatStream), and the shot goes in. A SeatStream's acts give the robot exactly the
    rows of the one command (the solo world, bitwise)."""
    import builtin_players as bp
    import mujoco
    from core import local
    from core.sport import parse_action

    meta = bp.walkin_data(W.C.RIM_Z)["meta"]
    lo, hi = W.CHECK["holder_r"]
    made, seat, coach = _live_walk_in(round(0.5 * (lo + hi), 4), 0.2, -0.1, generic=True)
    assert not made  # low-15: every 4 steps its walker's legs plans come too late as well (the robot cannot walk)
    # low-15: lat 0 only (its own walker reads the state of the step before its legs plan takes effect; at an act latency
    # of 1 step the gait wobbles and the carried ball slips: the live loop keeps 0 at x5)
    for lat, (f, ang, yerr) in ((0, (0.5, 0.2, -0.1)), (0, (0.2, -0.45, 0.3)), (0, (0.7, 0.4, -0.25))):
        made, seat, coach = _live_walk_in(round(lo + f * (hi - lo), 4), ang, yerr, lat=lat)
        run = coach.players[1].walkin_last
        assert run is not None and run["phase"] == 0, (lat, run)
        walks = [k + lat for k, _ in coach.players[1].walk_log if k is not None]  # (their effect steps)
        k0 = walks[0]
        assert k0 == int(round(bp.PLACE_S / W.CONTROL_DT)), (lat, walks[:3])  # PLACE_S after the placement
        ticks = {k0 + 5 * int(c[0]) for c in meta["programs"][run["p"]]["cmds"]}
        assert set(walks[: len(ticks)]) == ticks, (lat, walks[: len(ticks)], sorted(ticks))
        parts = [b for _, b in seat.applied if b.get("type") == "joints"]
        assert len(parts) >= 2 and sum("grip" in b for b in parts) == 1 and "grip" in parts[0], len(parts)
        assert max(seat.sizes) <= bp.SEAT_BODY_MAX and coach.log["refused"] == 0, (max(seat.sizes), coach.log)
        assert set(coach.log["lat"]) == {str(lat)} and made, (lat, coach.log, run)
        assert coach.log["acts"] >= 0.6 * (seat.w.k - k0), (coach.log, seat.w.k)  # its legs plan every step (none while
        # the throw's 270 rows have the legs)
    # the stream is the command: the same throw sent whole or as a SeatStream's acts (continuations every 4 steps)
    spec = {**local.seat_spec(SPORT, MATCH, "A", plugin=PLUGIN), "your_robot": 1}
    layer = SPORT.action_layer("low")
    finals = []
    for streamed in (False, True):
        w = W.World(mode="solo")
        w.place("A1", 7.0, 0.3, math.pi + 0.05)
        w.hand_ball("A1")
        mujoco.mj_forward(w.m, w.d)
        _run_world(w, 1.0)

        class _M:
            def robot(self, seat):
                return seat

        mm = _M()
        mm.w = w
        st = w.self_state("A1")
        pr = meta["programs"][0]
        cmd = bp.ThrowSkill().throw_genes(np.array(pr["base"][0]["x"], float), 0.0, 280, state={**st, "t": w.t()},
                                          spec=spec)
        assert bp.too_long(cmd) and len(cmd["q"]) > 200
        s = bp.SeatStream(cmd, w.k, 2) if streamed else None
        body = s.first() if streamed else cmd
        w.command("A1", parse_action(layer, "A1", body, mm, {}))
        sent = 1
        for i in range(200):
            if streamed and i % 4 == 3:
                part = s.next(w.k)
                if part is not None:
                    assert len(__import__("json").dumps(part)) <= bp.SEAT_BODY_MAX
                    w.command("A1", parse_action(layer, "A1", part, mm, {}))
                    sent += 1
            w.advance()
        rel = next((e for e in w.events if e["ev"] == "release"), None)
        finals.append((w.d.qpos.copy(), w.d.qvel.copy(), None if rel is None else (rel["k"], tuple(rel["at"])), sent))
    assert finals[1][3] >= 3 and finals[0][2] is not None and finals[0][2] == finals[1][2], finals[1][2:]
    assert np.array_equal(finals[0][0], finals[1][0]) and np.array_equal(finals[0][1], finals[1][1])


@throw_dependent()
def test_robot_seat_reference_live_loop():
    """The team format's reference (one robot per seat; low-11, agent BF): Reference() on a robot seat's /spec is a
    RobotReference, the same player (act() unchanged in process) with the coach seats' live loop for the live path:
    with the client's generic loop its throw is refused by the 64 KiB request limit (no shot); with its own loop
    (RobotReference.play) its walk-in commands take effect exactly on their ticks, also with a latency of 1 step, every
    act fits the limit (the throw as a SeatStream, no entity: a robot seat commands its own robot) and the shot goes
    in."""
    import builtin_players as bp
    from core import local

    spec = local.seat_spec(SPORT, TEAM, "A1", plugin=PLUGIN)
    p = bp.Reference(spec, "A1", 1)
    assert type(p) is bp.RobotReference and isinstance(p, bp.Reference) and callable(p.play)
    assert type(bp.Reference(local.seat_spec(SPORT, MATCH, "A", plugin=PLUGIN), "A", 1)) is bp.CoachReference
    meta = bp.walkin_data(W.C.RIM_Z)["meta"]
    lo, hi = W.CHECK["holder_r"]
    made, seat, _ = _live_walk_in(round(0.5 * (lo + hi), 4), 0.2, -0.1, generic=True, robot_seat=True)
    assert not made  # low-15: every 4 steps its walker's legs plans come too late as well
    for lat, (f, ang, yerr) in ((0, (0.5, 0.2, -0.1)), (0, (0.7, 0.4, -0.25))):  # (lat 0: its own walker; above)
        made, seat, ref = _live_walk_in(round(lo + f * (hi - lo), 4), ang, yerr, lat=lat, robot_seat=True)
        run = ref.walkin_last
        assert run is not None and run["phase"] == 0, (lat, run)
        walks = [k + lat for k, _ in ref.walk_log if k is not None]  # (their effect steps)
        k0 = walks[0]
        assert k0 == int(round(bp.PLACE_S / W.CONTROL_DT)), (lat, walks[:3])
        ticks = {k0 + 5 * int(c[0]) for c in meta["programs"][run["p"]]["cmds"]}
        assert set(walks[: len(ticks)]) == ticks, (lat, walks[: len(ticks)], sorted(ticks))
        parts = [b for _, b in seat.applied if b.get("type") == "joints"]
        assert len(parts) >= 2 and sum("grip" in b for b in parts) == 1 and "grip" in parts[0], len(parts)
        assert max(seat.sizes) <= bp.SEAT_BODY_MAX and ref.loop.log["refused"] == 0, (max(seat.sizes), ref.loop.log)
        assert set(ref.loop.log["lat"]) == {str(lat)} and made, (lat, ref.loop.log, run)


def test_reference_picks_a_floor_ball_up():
    """The reference's pick-up (builtin_players.PickUp: study C's squat with the right arm re-solved onto the ball,
    the hand closed on the way down, the legs' support per row, then the legs to FALCON) takes a ball lying 8 cm off
    the squat's nominal spot and stands up with it."""
    import builtin_players as bp
    import mujoco

    spec = _evaluator().skill_spec()
    for off in ((0.08, 0.0), (-0.05, 0.06)):
        w = W.World(mode="solo")
        w.place("A1", 3.0, 1.0, 0.6)
        _run_world(w, 1.0)
        st = w.self_state("A1")
        o = bp.squat_offset(spec)
        c, s_ = math.cos(st["pose"]["yaw"]), math.sin(st["pose"]["yaw"])
        bx = st["pose"]["x"] + c * (o[0] + off[0]) - s_ * (o[1] + off[1])
        by = st["pose"]["y"] + s_ * (o[0] + off[0]) + c * (o[1] + off[1])
        w.release_all()
        w.d.qpos[w.bq:w.bq + 3] = (bx, by, W.C.BALL_R + 0.0005)
        w.d.qvel[w.bv:w.bv + 6] = 0.0
        mujoco.mj_forward(w.m, w.d)
        pk = bp.PickUp()
        st["t"] = round(w.t(), 3)
        cmd = pk.start(st, spec, (bx, by, W.C.BALL_R))
        assert cmd is not None and w.command("A1", cmd) == {}
        fell = False
        while w.t() < pk.req["t_hand"] + 1.0:
            w.advance()
            s2 = w.self_state("A1")
            s2["t"] = round(w.t(), 3)
            c2 = pk.step(s2)
            if c2 is not None:
                assert w.command("A1", c2) == {}
            fell = fell or w.fallen["A1"] is not None
        assert w.holder == "A1" and not fell and w.ball_pos()[2] > 0.4, (off, w.holder, fell, w.ball_pos())


# ------------------------------------------------------------------------------------------------ E20 (D23)
def test_termination_bounds_follow_the_rules():
    """E20 (D23): sport.toml [termination] is what world.py's caps give (41 units: the 40 reviewed stoppages and the
    end; 480 s of world time; reviews of 120 s), and the world keeps them: a match driven past 40 stoppages (a foul on
    the check ball's team, over and over: replays, never counted, E35) restarts every later one inside its world step
    (no unit end, no review, its check ball), and the world-time cap ends the match by points, if level by the seeded
    coin toss (the world steps before the cap are skipped by setting the step counter: the cap is a rule on that
    counter). The 16 check balls (D2) need 15 reviewed stoppages and the end: 25 replays more fit the 40 reviews."""
    tb = DECL["termination"]
    assert (W.MAX_REVIEWED_STOPS, W.TIME_CAP_S, W.UNREVIEWED_RESTART) == (40, 480.0, "in_step")
    assert DECL["timing"]["ready_timeout_s"] == 120
    assert tb["max_units"] == W.MAX_REVIEWED_STOPS + 1 >= W.GAME_UNITS
    assert tb["max_sim_s"] >= W.TIME_CAP_K * W.CONTROL_DT - 1e-9 and tb["max_unit_sim_s"] >= tb["max_sim_s"]
    assert tb["max_sim_s"] <= tb["max_units"] * tb["max_unit_sim_s"]
    wall = DECL["timing"]["start_timeout_s"] + 0.2 + tb["max_units"] * DECL["timing"]["ready_timeout_s"] \
        + tb["max_sim_s"] * DECL["timing"]["slowdown"]
    assert abs(wall - 12600.2) < 1e-6, wall  # the owner's worst case (2026-10-22): 3.2 h at x10; low-14: x5, 4 h prep (D15);
    # low-17: x1, 2 h prep (D15, the maintainer 11-05)
    assert all(t.get("agent_timeout_s", 0) > wall for t in DECL["tasks"]), [t.get("agent_timeout_s") for t in DECL["tasks"]]
    m = SPORT.build(TEAM)
    w = m.w
    for i in range(W.MAX_REVIEWED_STOPS + 4):
        m.step()
        _foul_on(w)  # judged in this world step's end, as _after_step does; then advance()'s D23 rule
        w._termination()
        st = w.stops[-1]
        assert st["kind"] == "foul" and st["replay"] and st["reviewed"] == (i < W.MAX_REVIEWED_STOPS), (i, st)
        assert w.played == 0 and w.replays == i + 1, (i, w.played)
        if i < W.MAX_REVIEWED_STOPS:
            ph = m.phase()
            assert ph.state == "unit_over" and ph.review == TEAM.seats and m.unit() == i + 1, (i, ph, m.unit())
            m.resume()
        else:  # restarted inside the step: play goes on, the same team's check ball again
            assert m.phase().state == "playing" and w.stopped is None and m.unit() == W.MAX_REVIEWED_STOPS
            assert w.holder == "A1" == W.TEAM_ROBOTS[st["restart"]][0] and w.k < w.live_k, (w.holder, st)
            ev = m.observe("A1")
            assert ev["stoppages"] == i + 1 and ev["referee"]["reviews_left"] == 0
            assert any(e["ev"] == "restart" and e["reviewed"] is False for e in ev["events"]), ev["events"][-3:]
    m.w.stopped = dict(kind="foul", restart="A", reviewed=False)  # the switch "unit": a unit end nobody reviews
    assert m.phase().review == ()
    m.w.stopped = None
    w.score = {"A": 3, "B": 1}
    w.k = W.TIME_CAP_K - 2  # the cap: more points wins
    _run(m, 5)
    assert w.done and w.end_reason == "time_cap" and w.winner == "A" and w.k == W.TIME_CAP_K, (w.end_reason, w.k)
    assert m.unit() == W.MAX_REVIEWED_STOPS + 1 == tb["max_units"] and m.phase().state == "finished"
    assert dict(m.tiebreaks())["points"](m) == "A"
    winners = set()
    for seed in (1, 2, 3, 4, 5, 6):  # level at the cap: the seeded coin toss (a stoppage in the cap's step is moot)
        c = MatchConfig(**{**TEAM.to_json(), "seed": seed, "seats": TEAM.seats, "sides": dict(F["sides"])})
        m = SPORT.build(c)
        w = m.w
        w.k = W.TIME_CAP_K - 1
        _ball_out(w)
        m.step()
        assert w.done and w.end_reason == "coin_toss" and w.stopped is None and w.k == W.TIME_CAP_K
        assert m.phase().state == "finished" and dict(m.tiebreaks())["coin_toss"](m) == w.winner
        assert w.stops[-1]["after"] == "time_cap" and dict(m.tiebreaks())["points"](m) is None
        winners.add(w.winner)
    assert winners == {"A", "B"}


def test_exploit_safe_action_holds_the_last_targets():
    """E21 ([safe_action.engineer], low-15): a silent seat's robots keep the commands in force (hold_last: nothing is
    issued for them, past the 2 s window too); a side that left holds every joint's last target by plain PD at the
    gains in force (park, carried out by apply: no walker, never zero torque; counted: plain_holds exit,
    plain_hold_steps exit); a player cannot send park."""
    G = type(SPORT).build.__globals__  # the plugin module's names (load_plugin does not register the module)
    sa = DECL["safe_action"]["engineer"]
    assert (sa["on_silence"], sa["on_exit"]) == ("hold_last", "hold") and G["SILENCE_S"] == 2.0
    assert "1.1-1.3 s" in sa["text"] and "never zero torque" in sa["text"]
    m = SPORT.build(TEAM)
    w = m.w
    assert m.silence_k == 100
    m.silence_k = 10
    layer = SPORT.action_layer("low")
    i1 = w.idx["A1"]
    a1 = w.arbs[i1]
    q1 = a1.q_b.copy()
    j1 = layer.parse("A1", {"type": "joints", "q": [q1.tolist()] * 3, "kp": 500.0, "kd": 10.0}, m, {})
    assert "refused" not in m.apply("A1", j1)
    _run(m, 30)  # silent well past the window (10 steps here): nothing is issued for its robots
    assert not m.stood["A1"] and a1.owner == {"legs": "plan", "waist": "plan", "arms": "plan"}
    assert a1.on_platform_hold() is None and np.allclose(a1.q_b, q1) and a1.kp[0] == 500.0
    assert w.height(i1) > 0.6 and a1.k_walk == 0
    # on exit: every joint holds its last target by plain PD at the gains in force (never a player's command)
    assert m.failsafe("A1", "hold") == {"type": "park"}
    assert m.apply("A1", m.failsafe("A1", "hold")) == {"parked": [1]}
    assert a1.on_platform_hold() == "plain:exit" and a1.kp[0] == 500.0 and np.allclose(a1.q_b, q1)
    m.step()
    ff = m.final_fields()
    assert ff["plain_holds"]["exit"]["A1"] == 1 and ff["plain_hold_steps"]["A1"]["exit"] >= 1
    assert ff["walker_usage"]["A1"]["walker_share"] == 0.0
    try:
        layer.parse("A2", {"type": "park"}, m, {})
        raise AssertionError("park is not a player's command")
    except Refused:
        pass


def test_exploit_coach_seats_route_by_entity():
    """E22: a coach seat (match, duel) commands its team's three robots, each act naming its robot; it observes its
    three robots' own states and gets three head-camera tiles; one review per side; the team channel only in team."""
    import dataclasses

    from core.channel import TeamChannel
    from core.sport import parse_action

    layer = SPORT.action_layer("low")
    m = SPORT.build(MATCH_W)
    w = m.w
    assert m.entities("A") == ("1", "2", "3") and m.platform_team == "B" and m.level == 1
    assert m.entities("opponent") == ("1", "2", "3") and m.robot("opponent", "2") == "B2"
    walk = {"type": "walk", "v": [0.3, 0.0, 0.0]}
    for body in (walk, {**walk, "entity": "4"}, {**walk, "entity": "1", "robot": "2"}, {**walk, "entity": ""}):
        try:
            parse_action(layer, "A", body, m, {})
            raise AssertionError(f"accepted {body}")
        except Refused:
            pass
    cmd = parse_action(layer, "A", {**walk, "entity": "2"}, m, {})
    assert cmd["entity"] == "2" and parse_action(layer, "A", {**walk, "robot": "3"}, m, {})["entity"] == "3"
    assert m.apply("A", cmd)["robot"] == 2
    assert w.arbs[w.idx["A2"]].cmd_req[0] > 0.29 and not w.arbs[w.idx["A1"]].cmd_req.any()
    assert all(r[0] == "A" for _, r, _ in w.acts) and "entity" not in w.acts[-1][2]
    a3 = w.arbs[w.idx["A3"]]  # open control's joints act routes the same way: 17 targets, the waist and the arms of A3
    up = a3.q_b[np.r_[a3.GROUPS["waist"], a3.GROUPS["arms"]]].tolist()
    cmd = parse_action(layer, "A", {"type": "joints", "q": up, "entity": "3"}, m, {})
    assert cmd["entity"] == "3" and m.apply("A", cmd)["robot"] == 3 and w.acts[-1][1] == "A3"
    assert a3.owner == {"legs": "walk", "waist": "plan", "arms": "plan"} and "entity" not in w.acts[-1][2]
    obs = m.observe("A")
    assert set(obs) <= set(DECL["observation"]["fields"]), set(obs) - set(DECL["observation"]["fields"])
    assert obs["your_robots"] == [1, 2, 3] and set(obs["robots"]) == {"1", "2", "3"} and "robot" not in obs
    assert all(set(st) >= {"pose", "joints", "has_ball"} for st in obs["robots"].values())
    flat = repr(obs)
    assert "ball_pos" not in flat and "'ball':" not in flat and "seed" not in flat
    w.event("release", robot="B1", kind="pass")
    assert not any(e["ev"] == "release" and str(e.get("robot", "")).startswith("them") for e in m.observe("A")["events"])
    cams = m.cameras("A")
    assert [c["name"] for c in cams] == ["head1", "head2", "head3"] and cams[1]["pos"] != cams[0]["pos"]
    spec = SPORT.spec(MATCH, "A", m)
    assert spec["your_robots"] == [1, 2, 3] and "your_robot" not in spec and "scripted" in spec["match"]["opponent"]
    _ball_out(w)
    m.step()
    assert m.phase().state == "unit_over" and m.phase().review == ("A",)  # one seat per side, the platform none
    d = SPORT.build(dataclasses.replace(DUEL, params={"walker": W.WALKER}))  # (the study mode: walk)
    assert d.platform_team is None and d.entities("B") == ("1", "2", "3")
    assert d.apply("B", parse_action(layer, "B", {**walk, "entity": "1"}, d, {}))["robot"] == 1
    assert d.w.arbs[d.w.idx["B1"]].cmd_req[0] > 0.29
    _ball_out(d.w)
    d.step()
    assert d.phase().review == ("A", "B") and SPORT.spec(DUEL, "B", d)["your_robots"] == [1, 2, 3]
    t = SPORT.build(TEAM_W)
    assert t.entities("A2") == ("2",) and "entity" not in parse_action(layer, "A2", walk, t, {})
    assert parse_action(layer, "A2", {**walk, "entity": "2"}, t, {})["entity"] == "2"
    try:
        parse_action(layer, "A2", {**walk, "entity": "1"}, t, {})
        raise AssertionError("a robot seat commands its own robot only")
    except Refused:
        pass
    tc = DECL["team_channel"]
    assert TeamChannel(TEAM, tc, False).enabled
    assert not TeamChannel(MATCH, tc, False).enabled and not TeamChannel(DUEL, tc, False).enabled
    bp = _mod(HERE / "builtin_players.py", "bp_coach")
    ref = bp.Reference(spec, "A", 1)
    assert isinstance(ref, bp.CoachReference) and sorted(ref.players) == [1, 2, 3]
    view = {"state": {**m.observe("A"), "phase": "running", "world": "running"}, "observation": {}}
    acts = [ref.act(view) for _ in range(3)]
    assert all(a is None or a["entity"] in ("1", "2", "3") for a in acts) and any(acts)
    for a in acts:
        if a is not None:
            parse_action(layer, "A", a, m, {})


def test_exploit_scripted_team_is_a_camera_peer():
    """E23: the match format's scripted team plans off the world thread from snapshots of what a team-format seat of
    each robot gets; its commands go through the entrant's action layer, take effect lead_steps after the snapshot,
    are applied as the platform side's commands and replay without planning; a decision of an ended unit is dropped; a
    late one names its late_steps. Platform parity (core 0.4.7, core/parity.py): its camera frame is the one the seat's
    camera delivers (latency_steps older), its commands carry decided_step (the snapshot + LEAD_STEPS) and info_steps,
    and the core's comparison finds only handicaps. (No renderer on the test host: the players play without images
    here; the frame handed to the brain is checked.)"""
    from concurrent.futures import Future

    import coach
    from core import parity

    saved = coach.PROCESS
    coach.PROCESS = False  # a thread of this process: the same results
    try:
        m = SPORT.build(MATCH)
        init = m.platform_init
        m.platform_init = lambda: {**init(), "scene": None}
        assert m.lead_steps() == coach.LEAD_STEPS  # core 0.5.0: no reaction delay D; L = 0 on the joint layer
        snap = m.platform_snapshot()
        allowed = set(DECL["observation"]["fields"]) | {"seat", "phase", "world", "step", "t_sim", "done"}
        assert sorted(snap["robots"]) == [1, 2, 3] and all(set(v) <= allowed for v in snap["robots"].values())
        assert all(v["robot"]["pose"] and "'ball':" not in repr(v) and "ball_pos" not in repr(v)
                   for v in snap["robots"].values())
        assert [c["name"] for c in snap["cams"][2]] == ["head"]
        assert m.platform_parse(1, {"type": "fly"}) is None and m.platform_parse(1, {"type": "walk"}) is None
        rows = []
        for _ in range(4 * coach.EVERY):
            for side, cmd in m.platform_commands(m.k, wait=True):
                assert side == "opponent" and cmd["entity"] in ("1", "2", "3") and "late_steps" not in cmd
                rows.append((m.k, cmd))
                m.apply(side, cmd)
            m.step()
        # decisions every EVERY steps on the unit's grid: the first at the step whose commands take effect EVERY after
        # the placement (k0 = 0 here)
        first = (coach.EVERY - m.lead_steps()) % coach.EVERY
        assert rows and rows[0][0] == first + m.lead_steps() and {c["entity"] for _, c in rows} >= {"1"}
        assert {r for _, r, _ in m.w.acts} <= set(W.TEAM_ROBOTS["B"]) and m.scripted.timing["jobs"] >= 4
        rp = SPORT.build(MATCH)  # the replay: the recorded commands at their steps, no planning
        for _ in range(4 * coach.EVERY):
            for k, cmd in rows:
                if k == rp.k:
                    rp.apply("opponent", cmd)
            rp.step()
        assert rp.state_digest() == m.state_digest() and rp.scripted is None
        team = m.scripted  # a decision of an ended unit is dropped; a late one names its late_steps

        def to_grid():  # to the next step on which the scripted team decides
            while (m.k - team.k0) % coach.EVERY != first:
                m.step()

        to_grid()
        m.platform_commands(m.k, wait=True)
        assert team.jobs
        _ball_out(m.w)
        m.step()
        m.resume()
        k_eff = team.jobs[0]["k_eff"]
        while m.k < k_eff:
            m.step()
        dropped = team.timing["dropped"]
        m.platform_commands(m.k, wait=True)
        assert team.timing["dropped"] == dropped + 1
        fut = Future()

        class Slow:
            ready = Future()

            def submit(self, job):
                return fut

            def close(self):
                pass

        Slow.ready.set_result(None)
        team.brain, team.jobs = Slow(), []
        to_grid()
        k0 = m.k
        # (low-18: the off-ball robots of every level now send commands, so a decision collected after its step above,
        # in to_grid's steps, may already count as late: only this slow decision's count is checked)
        late0 = team.timing["late"]
        m.platform_commands(k0, wait=False)
        while m.k < k0 + m.lead_steps() + 2:
            m.step()
        assert m.platform_commands(m.k, wait=False) == []  # not ready: the world does not wait
        fut.set_result([(2, {"type": "walk", "v": [0.2, 0.0, 0.0]})])
        out = m.platform_commands(m.k, wait=False)
        assert out and out[0][1]["entity"] == "2" and out[0][1]["late_steps"] == 2 and team.timing["late"] == late0 + 1
        assert out[0][1]["decided_step"] == k0 + coach.LEAD_STEPS and out[0][1]["info_steps"] == {"state": k0}
        assert m.apply(*out[0])["robot"] == 2 and m.w.arbs[m.w.idx["B2"]].cmd_req[0] > 0.19
        # parity: the frame its camera gets is the seat's, latency_steps older; the timing fields on every command
        lat = int(DECL["observation"]["latency_steps"])
        assert m.seat_timing.latency("camera") == lat >= 1 and m.seat_timing.lead() == 0
        jobs = []

        class Catch:
            ready = Future()

            def submit(self, job):
                jobs.append(job)
                f = Future()
                f.set_result([(1, {"type": "walk", "v": [0.0, 0.0, 0.0]})])
                return f

            def close(self):
                pass

        Catch.ready.set_result(None)
        team.brain, team.jobs, team.drawn = Catch(), [], True
        frames, got, k_start = {}, None, m.k  # (the core calls platform_commands at every step: here from k_start)
        for _ in range(8 * coach.EVERY):
            frames[m.k] = m.platform_frame()
            for side, cmd in m.platform_commands(m.k, wait=True):
                j = jobs[-1] if jobs else None
                if got is None and j and j["render"] is not None and j["robots"][1]["step"] - lat >= k_start:
                    got = (m.k, cmd)
            if got is not None:
                break
            m.step()
        assert got is not None, "no decision with a delivered frame"
        job = jobs[-1]
        ks = job["robots"][1]["step"]
        assert job["frame"]["frames"][0]["step"] == ks - lat and job["frame"]["delivered_step"] == ks
        assert np.array_equal(np.asarray(job["render"]["qpos"]), frames[ks - lat])
        assert not np.array_equal(frames[ks - lat], frames[ks])  # (the robots move: the old frame is not now's)
        k_eff, cmd = got
        assert cmd["decided_step"] == ks + coach.LEAD_STEPS == k_eff - m.seat_timing.lead()
        assert cmd["info_steps"] == {"state": ks, "camera": ks - lat}
        st = parity.ParityStats()
        low, dec, info = parity.split(cmd)
        st.decision(dec, info)
        st.effect(dec, k_eff)
        diffs = parity.compare(st.report(), m.seat_timing, [])
        assert not parity.undeclared(diffs) and not parity.timing_violations(diffs)
        assert {d["direction"] for d in diffs} == {"handicap"} and "decided_step" not in low
    finally:
        coach.PROCESS = saved


@throw_dependent()
@_patched
def test_scripted_brain_starts_on_the_platform_cpus(monkeypatch):
    """x1 (agent BJ, 2026-11-03): the scripted team's brain, started at its first decision on the world's CPUs, stalled
    the world thread 100-170 ms at the match start (VM x1c: world lag max 52-173 ms). Now the live match service
    (__main__ core.serve) starts it while building the match (during the preparation), its process pinned at the fork
    to the platform side's CPUs (RO_PLATFORM_CPUS within RO_CPUS_ALL, core/workers.platform_cpus); the world's own
    thread keeps its CPUs. Anywhere else (a replay, core/local.py, a test) building the match starts nothing."""
    import importlib.machinery
    import sys

    import coach

    assert SPORT.build(MATCH).scripted is None  # not the live service: nothing started
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        import pytest  # (only here: the sport's image, where tools/ci/sport_test_runner.py runs this file, has none)

        pytest.skip("one CPU: no platform CPUs to keep apart")
    plat = cpus[-1:]
    monkeypatch.setenv("RO_PLATFORM_CPUS", str(plat[0]))
    monkeypatch.setenv("RO_CPUS_ALL", ",".join(map(str, cpus)))
    monkeypatch.setattr(coach, "PROCESS", True)
    monkeypatch.setattr(sys.modules["__main__"], "__spec__", importlib.machinery.ModuleSpec("core.serve", None),
                        raising=False)
    cls = type(SPORT.build(TEAM))
    init = cls.platform_init
    monkeypatch.setattr(cls, "platform_init", lambda self: {**init(self), "scene": None})  # (no renderer needed)
    m = SPORT.build(MATCH)
    try:
        assert m.scripted is not None and m.scripted.brain is not None and m.k == 0
        m.scripted.brain.ready.result(timeout=300)
        impl = m.scripted.brain.impl
        assert type(impl).__name__ == "_Process" and impl.cpus == plat, (type(impl).__name__, getattr(impl, "cpus", 0))
        assert os.sched_getaffinity(impl.proc.pid) == set(plat)
        assert sorted(os.sched_getaffinity(0)) == cpus  # the world's thread: its CPUs unchanged
    finally:
        m.scripted.close()


@_patched
def test_brain_cpus_are_the_platform_domain(monkeypatch):
    """[platform_seat] (low-14): the brain's CPUs are RO_PLATFORM_CPUS within the world container's
    (core/workers.platform_cpus). With the match tasks' compose defaults (the world container 1-6,25-30 plus the
    platform domain 16-23,40-47; RO_PLATFORM_CPUS 16-23,40-47, as a reservation gives it) they are that whole L3 domain
    and no world CPU; none declared: none (the brain shares the world's CPUs, as before)."""
    import coach

    assert isinstance(DECL.get("platform_seat"), dict)  # declared (the formats with opponent = true: the match)
    monkeypatch.setenv("RO_CPUS_ALL", "1-6,25-30,16-23,40-47")
    monkeypatch.setenv("RO_PLATFORM_CPUS", "16-23,40-47")
    assert coach.brain_cpus() == list(range(16, 24)) + list(range(40, 48))
    monkeypatch.delenv("RO_PLATFORM_CPUS")
    assert coach.brain_cpus() == []


def test_gpu_seats_have_the_training_kit():
    """low-14 (2026-11-03): a task whose seat gets a GPU ([pool] gpus = 1: the duels, the GPU-tier matches) must be able
    to use it: the Engineer seat declares the GPU training kit ([seat.low.train_kit]: the seat image starts FROM
    eai-train-base with /opt/train's PyTorch, Warp, MuJoCo Warp, mjlab and rsl_rl, tools/generate.py seat_base); the
    full-load pre-check of 2026-11-03 found the duel's seats with their MIG halves and no torch. Every GPU task is an
    Engineer (low) task, so it has the kit."""
    kit = DECL["seat"]["low"].get("train_kit")
    assert isinstance(kit, dict) and isinstance(kit.get("twins"), list) and kit.get("notes"), kit
    # TWINDEFAULT (11-03, STANDARDS C4): the match world's twin comes first ([seat.low.train_kit] world) and its
    # default is the match: all six robots, both teams (the default itself: test_gpu_kit.test_compose_fields_any_robots)
    world = kit.get("world") or []
    assert world and "(BasketballTwin)" in world[0] and "defaults to the match: 3 v 3" in world[0], world[:1]
    gpu = [t for t in DECL["tasks"] if (t.get("pool") or {}).get("gpus")]
    assert gpu and all(t.get("action_level") == "low" and t.get("track") == "engineer" for t in gpu), gpu
    assert {t["format"] for t in gpu} >= {"duel", "match"}


def test_levels_walk_in_from_the_check_ball():
    """The scripted levels (coach.py, low-11): with the first check ball (its holder 8.4-8.6 m from the ring) each level's
    holder walks in, its first walking command in effect exactly PLACE_S after the
    placement (the placement's decision grid: phase 0 of its programs' data), and shoots a two-point shot within the
    shot clock; low-18: every level's other robots walk to their spacing spots beyond the arc (coach.LEVEL_STYLE
    offball; up to low-17 L1's and L2's stood where the referee placed them). L1 walks its facing's bin's program and
    throws that program's nominal
    throw (coarse_throw: the builder's grid centre, never re-aimed); L2 and L3 the reference's walk-in shot (its
    program choice, its plan for the stance reached: planned P >= 0.9), and score it here (seed 1). (No renderer on the
    test host: the players play without images; the holder needs none.)"""
    import dataclasses

    import builtin_players as bp
    import coach

    saved = coach.PROCESS
    coach.PROCESS = False  # a thread of this process: its players are reachable
    data = bp.walkin_data(W.C.RIM_Z)
    place_k = int(round(bp.PLACE_S / W.CONTROL_DT))
    try:
        for level in (1, 2, 3):
            m = SPORT.build(dataclasses.replace(MATCH_W, level=level, first="B"))
            init = m.platform_init
            m.platform_init = lambda init=init: {**init(), "scene": None}
            w = m.w
            mates0 = {r: w.xy(w.idx[r]).copy() for r in ("B2", "B3")}
            first_walk = None
            while m.k < 520 and m.phase().state == "playing" and not any(e["ev"] == "basket" for e in w.events):
                for side, cmd in m.platform_commands(m.k, wait=True):
                    if first_walk is None and cmd.get("entity") == "1" and cmd.get("type") == "walk" and any(cmd["v"]):
                        first_walk = m.k
                        xy, yaw = w.xy(w.idx["B1"]), w.yaw(w.idx["B1"])
                        bear = bp.wrap(math.atan2(-xy[1], -xy[0]) - yaw)  # the ring's bearing from the holder
                    m.apply(side, cmd)
                m.step()
            assert first_walk == place_k, (level, first_walk)
            rel = next((e for e in w.events if e["ev"] == "release" and e["robot"] == "B1"), None)
            assert rel is not None and rel["kind"] == "shoot" and rel["two_point"] and not rel["slipped"], (level, rel)
            assert 6.8 <= math.hypot(*rel["at"]) <= 7.3 and rel["t"] < W.CHECK["live_s"] + W.SHOT_CLOCK_S - 1.5, rel
            plan = m.scripted.brain.impl.players[1].walkin_last
            assert plan is not None and plan["phase"] == 0, (level, plan)
            if level == 1 or getattr(m.scripted.brain.impl.players[1], "coarse", False):  # (L2: L1's aim when drawn)
                yc = [float(pr["yc"]) + bp.WALKIN_START_DRIFT for pr in data["meta"]["programs"]]  # its facing's bin
                assert abs(yc[plan["p"]] + bear) <= min(abs(y + bear) for y in yc) + 0.005, (plan, bear)
                x, dl, n, _ = coach.coarse_throw(data, plan["p"], 0)
                assert (plan["dl"], plan["ca"], plan["n"]) == (round(dl, 4), round(float(x[0]), 4), n), plan
            else:
                assert plan["P"] >= 0.9, (level, plan)
                assert any(e["ev"] == "basket" and e["robot"] == "B1" for e in w.events), (level, plan)
            assert coach.LEVEL_STYLE[level]["offball"], level
            for r, spot in (("B2", bp.SPACING[0]), ("B3", bp.SPACING[1])):  # (the holder is robot 1: 2 left, 3 right)
                tgt = np.array(bp.court_spot(spot, W.C.ARC_R))
                xy = w.xy(w.idx[r])
                assert np.hypot(*(xy - mates0[r])) > 0.5, (level, r, xy, mates0[r])  # it walked, it did not stand
                assert np.hypot(*(xy - tgt)) < coach.LEVEL_STYLE[level]["spacing_tol"] + 0.2, (level, r, xy, tgt)
            if hasattr(m, "close"):
                m.close()
    finally:
        coach.PROCESS = saved


def test_level2_coarse_on_a_seeded_share_of_its_check_balls():
    """low-15 (the coordinator 11-04): L2 throws L1's coarse aim on L2_COARSE_SHARE of its check balls, drawn per robot
    and check ball from the match's seed (the same draws in a rerun and for every seat's view); L1 always, L3 never."""
    import coach

    spec = __import__("core.local", fromlist=["seat_spec"]).seat_spec(SPORT, TEAM, "B1", plugin=PLUGIN)
    assert 0.0 < coach.L2_COARSE_SHARE < 1.0

    def draws(level, seed, n=200):
        p = coach.robot_player(level, spec, "B1", seed)
        out = []
        for u in range(n):
            p.placement({"stoppages": u, "referee": {"live_in_s": 0.5}, "t": 0.02 * u}, 0.02 * u)
            out.append(bool(getattr(p, "coarse", False)))
        return out

    d2 = draws(2, 7)
    assert d2 == draws(2, 7) and d2 != draws(2, 8)
    assert abs(sum(d2) / len(d2) - coach.L2_COARSE_SHARE) < 0.1, sum(d2)
    assert all(draws(1, 7, 20)) and not any(draws(3, 7, 20))


def test_level_press_gap_is_a_level_style_field():
    """low-18 (the coordinator 11-06): the levels' press distance is their LEVEL_STYLE row's press_gap (L1 / L2 1.2 m,
    the reference's builtin_players.PRESS_GAP, which the reference itself keeps; L3 1.075 m, the owner 11-06): the
    presser walks to the spot press_gap from the held ball on the ball's line to the ring (the ring at the origin)."""
    import mujoco

    import builtin_players as bp
    import coach
    from core import local

    assert bp.PRESS_GAP == 1.2 and [coach.LEVEL_STYLE[k]["press_gap"] for k in (1, 2, 3)] == [1.2, 1.2, 1.075]
    spec = local.seat_spec(SPORT, TEAM, "A1", plugin=PLUGIN)
    w = W.World(seed=3, mode="solo")
    w.place("A1", 3.6, 0.0, math.pi)  # facing the ring, 1.0 m from a held ball at x 4.6
    mujoco.mj_forward(w.m, w.d)
    st = w.self_state("A1")
    ball = (4.6, 0.0, 0.9)

    def press(gap):
        p = coach.Level3(spec, "A1", 1, style={**coach.LEVEL_STYLE[3], "press_arms": "ready", "press_gap": gap})
        p.arms, p.hands = "ready", p.style["press_hands"]  # (the arms and hands already as the press wants them)
        return p.guard(st, ball)

    near, far = press(0.9), press(1.2)  # spots at x 3.7 (0.1 m behind it) and x 3.4 (0.2 m ahead of it)
    assert near["type"] == far["type"] == "walk" and near["v"][0] < 0.0 < far["v"][0], (near, far)
    ref = bp.Reference(spec, "A1", 1)
    ref.arms, ref.hands = "ready", "close"
    assert ref.guard(st, ball) == far  # 1.2: the reference's own press


def test_level_press_backs_off_after_a_foul():
    """low-18 (the coordinator 11-06, the owner's option 2): with LEVEL_STYLE press_gap_after_foul set, once the referee
    has called a foul on the level's team in a check ball its presser keeps that gap for the rest of that check ball
    and its replays, and goes back to press_gap at the next check ball (the other team's, or a new one of its own); read
    from what the level already sees (the referee's team fouls and check ball, the unit's foul stoppages). Off (None)
    for L1 / L2; L3 backs off from 1.075 to 1.2 (the owner 11-06)."""
    import mujoco

    import builtin_players as bp
    import coach
    from core import local

    assert [coach.LEVEL_STYLE[k]["press_gap_after_foul"] for k in (1, 2, 3)] == [None, None, 1.2]
    spec = local.seat_spec(SPORT, TEAM, "A1", plugin=PLUGIN)
    style = {**coach.LEVEL_STYLE[3], "press_arms": "ready", "press_gap": 1.05, "press_gap_after_foul": 1.2}
    p = coach.Level3(spec, "A1", 1, style=style)

    def ref(n, fouls, replay=False, events=()):
        return {"referee": {"check_ball": {"n": n, "replay": replay}, "team_fouls": {"us": fouls, "them": 0}},
                "events": list(events)}

    gaps = []
    for now in (ref(3, 0), ref(3, 0), ref(3, 1, replay=True), ref(3, 1, replay=True), ref(4, 1), ref(5, 1),
                ref(5, 2), ref(6, 2), ref(7, 2, events=[{"ev": "stoppage", "kind": "foul", "robot": "us1",
                                                         "check_ball": 7, "replay": True}])):
        p.note_fouls(now)
        gaps.append(p.press_gap_now())
    # a foul replays check ball 3: 1.2 through its replay; 4, the next one: 1.05 again; a rise seen with check ball 5
    # not a replay (the foul ended the one before): 5 keeps 1.05; a foul stoppage among the unit's events, check ball
    # 7 replayed: 1.2
    assert gaps == [1.05, 1.05, 1.2, 1.2, 1.05, 1.05, 1.05, 1.05, 1.2], gaps
    off = coach.Level3(spec, "A1", 1, style={**style, "press_gap_after_foul": None})
    off.note_fouls(ref(3, 1, replay=True))
    off.note_fouls(ref(3, 2, replay=True))
    assert off.press_gap_now() == 1.05
    # the press's walk with the gap backed off is the one of a press at that gap
    w = W.World(seed=3, mode="solo")
    w.place("A1", 3.6, 0.0, math.pi)
    mujoco.mj_forward(w.m, w.d)
    st = w.self_state("A1")
    p.note_fouls(ref(7, 3, replay=True))
    p.arms, p.hands = "ready", "close"
    q = coach.Level3(spec, "A1", 1, style={**style, "press_gap": 1.2, "press_gap_after_foul": None})
    q.arms, q.hands = "ready", "close"
    assert p.guard(st, (4.6, 0.0, 0.9)) == q.guard(st, (4.6, 0.0, 0.9)) == bp.Reference.guard(q, st, (4.6, 0.0, 0.9))


def test_level3_predicts_its_legs_from_its_own_angles():
    """low-13 (agent BL3): L3's throw starts from its legs' state predicted to its effect step with the velocity
    between the leg angles it measured at its own last two decisions, not the state's dq (the joint sensors' noise
    since low-12): after decisions 0.1 s apart the skill's legs are q2 + lead_s x (q2 - q1) / 0.1 whatever dq says;
    no prediction after a single decision, in a new unit or across a gap beyond LEGS_GAP_S."""
    import copy

    import coach
    import mujoco
    from core import local

    spec = local.seat_spec(SPORT, TEAM, "A1", plugin=PLUGIN)
    w = W.World(seed=3, mode="solo")
    w.place("A1", 8.5, 0.0, math.pi)
    w.hand_ball("A1")
    mujoco.mj_forward(w.m, w.d)
    st0 = w.self_state("A1")
    q1 = np.array(st0["joints"]["q"][:12], float)
    q2 = q1 + np.linspace(-0.01, 0.01, 12)

    def state(q, dq):
        s = copy.deepcopy(st0)
        s["joints"]["q"] = [float(v) for v in q] + list(s["joints"]["q"][12:])
        s["joints"]["dq"] = [float(dq)] * 12 + list(s["joints"]["dq"][12:])
        return s

    def view(t, s, unit=0):
        ref = w.referee("A")
        ref["live_in_s"] = round(max(0.0, W.CHECK["live_s"] - t), 2)
        return {"state": {"t": t, "robot": s, "referee": ref, "events": [], "stoppages": unit, "team": "A",
                          "your_robot": 1}, "observation": {}}

    def legs(p, s):
        return np.array(p._skill_state(s, 0.2)["joints"]["q"][:12])

    p = coach.Level3(spec, "A1", 1)
    s1, s2 = state(q1, 5.0), state(q2, -5.0)  # a dq far from the angles' own velocity: it must not be used
    p.act(view(0.0, s1))
    assert np.allclose(legs(p, s1), q1)  # one decision: no velocity yet
    p.act(view(0.1, s2))
    assert np.allclose(legs(p, s2), q2 + p.lead_s * (q2 - q1) / 0.1, atol=1e-9)
    p.act(view(0.2, s2, unit=1))  # a new unit (placed anew): its first decision, no prediction
    assert np.allclose(legs(p, s2), q2)
    p.act(view(0.2 + coach.LEGS_GAP_S + 0.05, s1, unit=1))  # its last decision too long ago
    assert np.allclose(legs(p, s1), q1)


def test_level3_acts_as_the_camera_coach():
    """low-13 (the coordinator 2026-11-01, agent BL3): L3's three players act under the camera reference coach's act
    scheduler (coach.TeamQueue: builtin_players.CoachReference.act), so it defends as that coach does: one act a
    decision, the holder's first, else the one waiting longest; a robot whose command has not gone out is not asked
    again; a new unit drops the commands not sent. In a match (level 3, the scripted team's check ball first) every
    decision gives at most one command, L3's players are the TeamQueue's, and its holder's walk-in starts PLACE_S
    after the placement (as test_levels_walk_in_from_the_check_ball); L2 has no queue (one act a robot). Its press
    sends no plan back to ARMS_READY while its plan to ARMS_CATCH runs (the coach's would be refused)."""
    import dataclasses

    import builtin_players as bp
    import coach
    from core import local

    class P:  # a player that walks at 0.01 x its number on every call
        def __init__(self, n):
            self.n, self.calls, self.ack_lead_s = n, 0, 0.0

        def act(self, view):
            self.calls += 1
            return {"type": "walk", "v": [0.0, 0.0, 0.01 * self.n]}

    spec = local.seat_spec(SPORT, TEAM, "A1", plugin=PLUGIN)
    ps = {n: P(n) for n in (1, 2, 3)}
    q = coach.TeamQueue(spec, "B", 1, players=ps)

    def view(holder, unit=0):
        robots = {str(n): {"has_ball": n == holder, "fallen": False} for n in ps}
        return {"state": {"t": 0.0, "stoppages": unit, "robots": robots}, "observation": {n: {} for n in ps}}

    assert q.act(view(2))["entity"] == "2"  # the holder first; 1 and 3 wait
    assert [ps[n].calls for n in ps] == [1, 1, 1]
    assert q.act(view(None))["entity"] == "1"  # the oldest (robot order on a tie); 1 and 3 not asked again
    assert [ps[n].calls for n in ps] == [1, 2, 1]
    assert q.act(view(None))["entity"] == "3"
    assert q.act(view(None, unit=1))["entity"] == "1"  # a new unit: the commands not sent dropped, all asked again
    assert [ps[n].calls for n in ps] == [3, 3, 2]

    saved = coach.PROCESS
    coach.PROCESS = False
    place_k = int(round(bp.PLACE_S / W.CONTROL_DT))
    try:
        for level in (2, 3):
            m = SPORT.build(dataclasses.replace(MATCH, level=level, first="B"))
            init = m.platform_init
            m.platform_init = lambda init=init: {**init(), "scene": None}
            per, first_walk = {}, None
            while m.k < 330 and m.phase().state == "playing":
                for side, cmd in m.platform_commands(m.k, wait=True):
                    per[cmd["decided_step"]] = per.get(cmd["decided_step"], 0) + 1
                    if first_walk is None and cmd.get("entity") == "1" and cmd.get("type") == "walk" and any(cmd["v"]):
                        first_walk = m.k
                    m.apply(side, cmd)
                m.step()
            brain = m.scripted.brain.impl
            assert first_walk == place_k, (level, first_walk)
            if level == 3:
                assert isinstance(brain.queue, coach.TeamQueue)
                assert all(brain.queue.players[n] is p for n, p in brain.players.items())
                assert all(isinstance(p, coach.Level3) for p in brain.queue.players.values())
                assert max(per.values()) == 1, per
            else:
                assert brain.queue is None
            if hasattr(m, "close"):
                m.close()
    finally:
        coach.PROCESS = saved

    # L3's press with the coach's arms (coach.Level3.guard; a level style whose press arms are "ready", as L3's up to
    # low-17): a plan back to ARMS_READY while its plan to ARMS_CATCH
    # still runs is not sent (the coach's is refused) and the arms count as ready; after that plan, the press's own
    import types

    import mujoco
    from core.sport import parse_action

    w = W.World(seed=3, mode="solo")
    w.place("A1", 6.0, 0.0, math.pi)
    mujoco.mj_forward(w.m, w.d)
    mm, layer = types.SimpleNamespace(w=w, robot=lambda seat: seat), SPORT.action_layer("low")
    ball = (4.6, 0.1, 0.9)  # a held ball 1.4 m ahead (the ring at the origin)
    ready = {**coach.LEVEL_STYLE[3], "press_arms": "ready"}
    p = coach.Level3(spec, "A1", 1, style=ready)
    p.arms, p.hands = "ready", "close"
    up = p.set_arms(w.self_state("A1"), bp.ARMS_CATCH, "catch")
    assert up is not None and w.command("A1", parse_action(layer, "A1", up, mm, {})) == {}
    for _ in range(4):
        w.advance()
    st = w.self_state("A1")
    assert 0 < st["plans"]["arms"]["done"] < st["plans"]["arms"]["rows"], st["plans"]  # the plan up still runs
    c = p.guard(st, ball)
    assert p.arms == "ready" and (c is None or c.get("type") != "plan"), c  # nothing back down: a walk to the spot
    for _ in range(40):
        w.advance()
    st = w.self_state("A1")
    q = coach.Level3(spec, "A1", 1, style=ready)
    q.arms, q.hands = "catch", "close"
    c = q.guard(st, ball)
    assert q.arms == "ready" and c is not None and c.get("type") == "plan", c  # the plan up done: back to ARMS_READY
    # low-18 (agent VB's screen): L3's own style presses with its arms up (LEVEL_STYLE[3] press_arms "up"): the plan
    # goes to ARMS_UP; an "up" that did not take (its palms below UP_PALMS_MIN with no arm plan running: a refused
    # plan) is sent again
    assert coach.LEVEL_STYLE[3]["press_arms"] == "up"
    r = coach.Level3(spec, "A1", 1)
    r.arms, r.hands = "catch", "close"
    c = r.guard(st, ball)
    goal = bp.arm_plan(st, spec, coach.ARMS_UP)
    assert r.arms == "up" and c is not None and c.get("type") == "plan" and c["q"][-1] == goal["q"][-1], c
    assert max(st["palms"][h][2] for h in ("left", "right")) < coach.UP_PALMS_MIN and not (
        0 < st["plans"]["arms"]["done"] < st["plans"]["arms"]["rows"])
    c = r.guard(st, ball)  # (the plan was never applied: the arms are still low, no plan runs)
    assert r.arms == "up" and c is not None and c.get("type") == "plan", c


def test_exploit_floor_ball_is_live():
    """E28 (D22 dropped in low-10): a ball on the floor is live and a closed hand within reach takes it off the floor
    (D18's hand rule): a robot squats to a ball lying beside its right foot on its own 29 joint targets (study C's
    squat, d22.json seed 0: min-jerk 1.2 s down, the hand closed 0.3 s later, 1.2 s up, then 1 s standing; the gain
    caps, the legs' gravity support fed forward), takes it ("catch" from the floor) and stands up holding it; its
    pelvis stays above the fall line (D20) and no body link touches the floor."""
    import mujoco

    w = W.World(mode="solo")
    w.place("A1", 3.0, 0.0, 0.0)
    for _ in range(25):  # standing on the walker
        w.advance()
    arb, m, d = w.arbs[0], w.m, w.d
    squat = np.array(SQUAT)
    k = mujoco.MjData(m)  # where the ball lies: under the right hand's grip anchor in the squat, the left sole flat
    k.qpos[:] = d.qpos
    k.qpos[arb.qadr] = squat
    k.qpos[w.rigs[0].fqadr + 3 : w.rigs[0].fqadr + 7] = (1, 0, 0, 0)
    mujoco.mj_kinematics(m, k)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, k.xmat[m.body("A1_left_ankle_roll_link").id].reshape(3, 3).T.reshape(9))
    k.qpos[w.rigs[0].fqadr + 3 : w.rigs[0].fqadr + 7] = q
    mujoco.mj_kinematics(m, k)
    b, foot = w.hand_body["A1"][1], m.site("A1_left_foot").id
    rel = (k.xpos[b] + k.xmat[b].reshape(3, 3) @ w.hold_anchor[1] - k.site_xpos[foot])[:2]
    lf = d.site_xpos[foot]
    _ball_at(w, (lf[0] + rel[0], lf[1] + rel[1], W.C.BALL_R + 0.0005), (0.0, 0.0, 0.0))
    for _ in range(10):  # a ball on the floor stays as it is: live, nobody's
        w.advance()
    assert w.holder is None and w.ball_pos()[2] < W.C.BALL_R + 0.01
    q0 = d.qpos[arb.qadr].copy()
    T, hold = 1.2, 0.5

    def at(t):
        return _minjerk(q0, squat, T, t) if t <= T + hold else _minjerk(squat, q0, T, t - T - hold)

    t0, closed, low, caught = w.t(), False, 9.0, None
    while w.t() - t0 < 2 * T + hold + 1.0:
        _send_rows(w, "A1", at, w.t() - t0, 2 * T + hold)
        if not closed and w.t() - t0 >= T + 0.3 - 1e-9:
            w.command("A1", {"type": "grip", "right": "close"})
            closed = True
        w.advance()
        low = min(low, w.height(0))
        caught = caught or next((e for e in w.events if e["ev"] == "catch"), None)
        assert w.fallen["A1"] is None and not w.floor_hits, ("fell", w.t() - t0, w.height(0))
    assert caught is not None and caught["from"] == "floor", w.events
    assert w.holder == "A1" and w.ball_pos()[2] > 0.4 and w.stats["A1"]["slips"] == 0, (w.holder, w.ball_pos())
    assert W.FALL_Z < low < W.FALL_Z + 0.05, low  # study C: 0.467 m, the fall line 0.45 m


def test_duel_legs_mirror_when_the_seats_swap():
    """The two legs of a pair (the Persistent Championship and the Open Arena, the maintainer's page of 10-28): the
    framework swaps the seats and keeps the fixture's first side (framework/competition/schedule.py round_robin@1 and
    round_robin_serial@1, PR #396 arena_serial@1: params.first, else the task's first choice A, in every fixture), and
    the Runner gives it to the world as FIRST_PLAYER. The first check ball goes to FIRST_PLAYER's side and every start
    condition follows the side, never the program on it: one seed and first A build the same placements, holder,
    possession, hand-jitter streams and coin toss in both legs, so the program on side A in leg 2 (the other model)
    gets exactly what the first one had in leg 1. A first of B mirrors the roles (B's robot 1 holds on A's spot, the
    defence stands on the defence's spots, B draws the first hand stream), the same for a schedule that would swap
    the first side instead of the seats."""
    import dataclasses

    fd = DECL["formats"]["duel"]
    assert fd["seats"] == ["A", "B"] and fd["first"][0] == "A"  # the task's first choice: the fixtures' first side
    for seed in (1, 5):
        cfg = dataclasses.replace(DUEL, seed=seed)
        leg1, leg2 = SPORT.build(cfg), SPORT.build(cfg)  # leg 2: the entrants swapped, the fixture the same
        for m in (leg1, leg2):
            w = m.w
            assert w.first == "A" and w.holder == "A1" and w.possession == "A"
            assert [e["team"] for e in w.events if e["ev"] == "tipoff"] == ["A"]
            assert SPORT.spec(cfg, "A", m)["match"]["first_possession"] == "us"
            assert SPORT.spec(cfg, "B", m)["match"]["first_possession"] == "them"
        assert np.array_equal(leg1.w.d.qpos, leg2.w.d.qpos) and leg1.state_digest() == leg2.state_digest()
        for t in ("A", "B"):
            assert leg1.w.hand_rng[t].standard_normal() == leg2.w.hand_rng[t].standard_normal()
        assert leg1.w.stream("coin_toss").uniform() == leg2.w.stream("coin_toss").uniform()
        mb = SPORT.build(dataclasses.replace(cfg, first="B"))  # the roles mirrored: B has the ball
        wa, wb = SPORT.build(cfg).w, mb.w  # (fresh streams: leg1's were drawn above)
        assert wb.holder == "B1" and wb.possession == "B"
        for a, b in zip(W.TEAM_ROBOTS["A"] + W.TEAM_ROBOTS["B"], W.TEAM_ROBOTS["B"] + W.TEAM_ROBOTS["A"]):
            ia, ib = wa.idx[a], wb.idx[b]
            assert np.allclose(wa.xy(ia), wb.xy(ib)) and abs(wa.yaw(ia) - wb.yaw(ib)) < 1e-12, (a, b)
        assert wa.hand_rng["A"].standard_normal() == wb.hand_rng["B"].standard_normal()


def test_exploit_the_seat_has_no_walking_service():
    """E32 (low-15, STANDARDS C4): the Engineer seat gets no walking service ([modes.low] seat_walker none; no task
    overrides it): walk, a joints command's walk and release (any group) are refused (400) and counted per robot; the
    action layer offers neither (seat_schema); /spec and the observation show no walker; the seat's robots are the
    world's plain robots (FALCON never steps for them); the scripted team keeps FALCON; MatchConfig.params walker
    gives the in-process study mode (the sport's walker for the seat, as up to low-14)."""
    import dataclasses

    G = type(SPORT).build.__globals__
    assert DECL["modes"]["low"]["seat_walker"] == "none" and G["SEAT_WALKER"] == "none" and G["TASK_WALKER"] == {}
    assert not [t for t in DECL["tasks"] if t.get("walker") is not None]
    m = SPORT.build(MATCH)
    w = m.w
    assert m.walker == "none" and m.walker_from == "sport" and set(w.plain) == {"A1", "A2", "A3"} and w.rule_d
    assert not (set(w.plain) & set(W.TEAM_ROBOTS["B"]))  # the scripted team: FALCON robots
    layer = SPORT.action_layer("low")
    sch = layer.schema(m, "A")
    assert "walk" not in sch and "release" not in sch and "walk" not in sch["joints"]
    for body in ({"type": "walk", "v": [0.3, 0.0, 0.0]}, {"type": "release", "group": "legs"},
                 {"type": "release", "group": "arms"}, {"type": "release", "group": "waist"},
                 {"type": "joints", "q": [0.0] * 17, "walk": [0.3, 0.0, 0.0]}):
        try:
            layer.parse("A", {**body, "entity": "2"}, m, {})
            raise AssertionError(f"accepted: {body}")
        except Refused as e:
            assert e.code == 400 and "no walking or balance controller" in str(e), e
    assert m.walker_refused == {"A2": 5}
    layer.parse("A", {"type": "joints", "q": [0.0] * 17, "entity": "2"}, m, {})  # 17 targets: the legs keep the hold
    layer.parse("A", {"type": "plan", "groups": ["arms"], "q": [[0.0] * 14], "entity": "2"}, m, {})
    sp = SPORT.spec(MATCH, "A", m)
    assert sp["robot"]["open_control"]["walker"] == "none" and sp["robot"]["open_control"]["walker_offered"] is False
    assert "placement_hold" in sp["robot"] and "walker" not in sp["robot"] and "falls_rule_d" in sp["robot"]
    assert sp["open_control"]["walker_offered"] is False and "1.1-1.3 s" in sp["open_control"]["walker_rule"]
    assert "FALCON" not in json.dumps(sp["robot"]) and "walk" not in sp["act"].split(";")[0].replace("walking", "")
    st = m.observe("A")["robots"]["2"]
    assert st["walker"] == {"name": "none", "active": False, "targets": None, "offered": False}
    _run(m, 20)
    assert all(w.arbs[w.idx[r]].k_walk == 0 for r in ("A1", "A2", "A3"))  # FALCON never steps for a seat robot
    assert all(w.arbs[w.idx[r]].k_walk > 0 for r in ("B1", "B2", "B3"))  # the scripted team's walker runs
    assert m.final_fields()["walker"] == {"entrants": "none", "from": "sport"}
    # the study mode: the sport's walker for the seat (in-process only; never a task's)
    ms = SPORT.build(dataclasses.replace(MATCH, params={"walker": W.WALKER}))
    assert ms.walker == W.WALKER and not ms.w.plain and not ms.w.rule_d
    try:
        SPORT.build(dataclasses.replace(MATCH, params={"walker": "unitree"}))
        raise AssertionError("a walker outside WALKERS")
    except ValueError:
        pass


def test_placement_hold_alone_falls_and_nobody_lifts():
    """D24, D20 (low-15): with no command at all the seat's robots, held at the default gains from the placement (the
    legs at Unitree's deployment PD), sink and fall (measured: the holder 1.10 s, the rest pose 1.34 s, seeds 1-6:
    the texts say "about 1.1-1.3 s"); rule D: nobody lifts them during live play (no get_up after GETUP_S), they stay
    their program's (no limp, commands taken), FALCON never steps; a robot of theirs that is up again counts as got
    up; the scripted team's fallen robot lies limp and is not lifted either; the next check ball places all six
    standing (D20, D5)."""
    import dataclasses

    import mujoco

    m = SPORT.build(dataclasses.replace(MATCH, level=2))
    w = m.w
    assert w.rule_d and w.holder == "A1"
    fell = {}
    for _ in range(250):
        m.step()
        for r in ("A1", "A2", "A3"):
            if r not in fell and w.fallen[r] is not None:
                fell[r] = w.k * W.CONTROL_DT
    assert set(fell) == {"A1", "A2", "A3"} and all(0.8 <= t <= 2.0 for t in fell.values()), fell
    assert abs(fell["A1"] - 1.10) < 0.05 and abs(fell["A2"] - 1.34) < 0.05, fell
    assert all(w.fallen[r] is not None for r in ("A1", "A2", "A3"))  # 5 s, nobody lifted them (GETUP_S 3 s)
    assert not any(e["ev"] == "get_up" for e in w.events)
    a2 = w.arbs[w.idx["A2"]]
    assert set(a2.owner.values()) == {"plan"} and a2.kp[0] > 0  # not limp: the program's
    assert w.why_not("A2", {"type": "joints"}) is None
    assert w.command("A2", {"type": "joints", "q": [float(x) for x in a2.q_b]}) == {}
    i2 = w.idx["A2"]  # A2 up again (its program's work, here a teleport to the standing pose and one stiff row)
    rig = w.rigs[i2]
    rig.place(w.d, rig.rest, pos=(3.0, 6.0, 0.793), yaw=0.0)
    w.d.qvel[:] = 0.0
    mujoco.mj_forward(w.m, w.d)
    kp, kd = a2.open_kp.copy(), a2.open_kd.copy()
    kp[:12], kd[:12] = 500.0, 10.0
    assert w.command("A2", {"type": "joints", "q": [float(x) for x in w.d.qpos[a2.qadr]], "kp": kp.tolist(),
                            "kd": kd.tolist()}) == {}
    for _ in range(5):
        m.step()
    assert w.fallen["A2"] is None and w.getups["A2"] == 1 and any(e["ev"] == "got_up" for e in w.events)
    ib = w.idx["B2"]  # the scripted team: a fallen robot lies limp and nobody lifts it during live play
    w._fall(ib)
    assert w.arbs[ib].kp.max() == 0.0 and "next check ball" in w.why_not("B2", {"type": "walk"})
    for _ in range(200):
        m.step()
        if w.stopped:
            break
    assert w.fallen["B2"] is not None
    if not w.stopped:
        w._stop("violation", restart="B", why="test")
    m.resume()
    assert all(w.fallen[r] is None for r in w.robots)  # the next check ball places all six standing
    ff = m.final_fields()
    assert ff["getting_up"]["A2"]["got_up"] == 1 and ff["getting_up"]["A1"]["down_s"] > 3.0
    assert ff["getting_up"]["B2"]["down_s"] > 0.0
    assert all(ff["walker_usage"][r]["walker_share"] == 0.0 for r in ("A1", "A2", "A3"))


def test_reference_walks_on_its_own_falcon():
    """low-15: the reference's own walker (refwalk/own_falcon.py) is the robot library's FALCON: its weights a byte
    copy of the library's, its parameters [walk.falcon]'s, its forward pass the library's on the parity fixture; on one
    robot (the solo world, a command every world step) it walks a walk / turn / side / back script as the arbiter's
    own walker did (the pelvis within 0.15 m, the heading within 0.15 rad), without a refusal or a fall."""
    import importlib.util as ilu
    import tomllib as _t

    spec = ilu.spec_from_file_location("bb3_own_falcon", HERE / "refwalk" / "own_falcon.py")
    OF = ilu.module_from_spec(spec)
    spec.loader.exec_module(OF)
    lib = HERE.parents[1] / "bodies" / "unitree_g1"
    assert (HERE / "refwalk" / "falcon_g1_29dof.npz").read_bytes() == (lib / "policy" / "falcon_g1_29dof.npz").read_bytes()
    assert (HERE / "refwalk" / "LICENSE.falcon").read_bytes() == (lib / "policy" / "LICENSE.falcon").read_bytes()
    F = _t.loads((lib / "falcon.toml").read_text())["walk"]["falcon"]
    for k, v in OF.FALCON.items():
        assert (k == "weights" and v == Path(F["weights"]).name) or F[k] == v, k
    body = _t.loads((lib / "body.toml").read_text())
    assert list(OF.JOYSTICK_MAX) == list(body["limits"]["walk"]["command_max"])
    f = OF.Falcon()
    obs, act = np.load(lib / "policy" / "falcon_g1_29dof.npz")["parity_obs"], np.load(lib / "policy" / "falcon_g1_29dof.npz")["parity_action"]
    assert max(float(np.max(np.abs(f.forward(o.astype(float)) - r))) for o, r in zip(obs, act)) < 1e-4
    script = [(1.0, (0, 0, 0)), (3.0, (0.5, 0, 0)), (2.0, (0.5, 0, 0.6)), (2.0, (0, 0.3, 0)), (2.0, (-0.3, 0, 0))]
    tb = _mod(HERE / "toolkit_build.py", "bb3_tkb2")
    paths = []
    for own in (False, True):
        w = W.World(seed=1, mode="solo", plain=("A1",) if own else ())
        legs = OF.OwnLegs(tb.spec()) if own else None
        path = []
        for dur, v in script:
            for _ in range(int(round(dur / W.CONTROL_DT))):
                st = w.self_state("A1")
                assert not st["fallen"]
                if own:
                    body = legs.step(st, {"type": "walk", "v": list(v)})
                else:
                    body = {"type": "walk", "v": list(v)}
                assert "refused" not in w.command("A1", body)
                w.advance()
            st = w.self_state("A1")
            path.append((st["pose"]["x"], st["pose"]["y"], st["pose"]["yaw"]))
        paths.append(np.array(path))
    d = np.abs(paths[0] - paths[1])
    assert d[:, :2].max() < 0.15 and d[:, 2].max() < 0.15, d


def _ball_world(mode="solo", cfg=None):
    """A world, its robots' degrees of freedom and their state now (to hold them rigid)."""
    w = SPORT.build(cfg).w if cfg is not None else W.World(mode=mode)
    m = w.m
    rq = np.array([j for j in range(m.nq) if not w.bq <= j < w.bq + 7])
    rv = np.array([j for j in range(m.nv) if not w.bv <= j < w.bv + 6])
    return w, rq, rv, w.d.qpos[rq].copy()


def _ball_steps(w, rq, rv, q0, n, each=None):
    """n physics steps of the ball alone (the robots rigid at q0); each(step) after every step, True stops."""
    import mujoco

    for k in range(n):
        w._ball_forces()
        mujoco.mj_step(w.m, w.d)
        w.d.qpos[rq], w.d.qvel[rv] = q0, 0.0
        if each is not None and each(k):
            return k
    return n


def _ball_at(w, pos, vel=(0.0, 0.0, 0.0), spin=(0.0, 0.0, 0.0)):
    import mujoco

    w.release_all()
    w.d.qpos[w.bq : w.bq + 3], w.d.qpos[w.bq + 3 : w.bq + 7] = pos, (1.0, 0.0, 0.0, 0.0)
    w.d.qvel[w.bv : w.bv + 3], w.d.qvel[w.bv + 3 : w.bv + 6] = vel, spin
    mujoco.mj_forward(w.m, w.d)


def _ball_touches(w):
    """The names of the geoms touching the ball now."""
    d, bg = w.d, w.bg
    out = set()
    for c in range(d.ncon):
        g1, g2 = int(d.contact[c].geom1), int(d.contact[c].geom2)
        if bg in (g1, g2):
            out.add(w.m.geom(g2 if g1 == bg else g1).name)
    return out


def _impact(w, rq, rv, q0, pos, vel, normal, geoms, spin=(0.0, 0.0, 0.0)):
    """One impact: its restitution along `normal`, the ball's (linear, angular) velocity before its first contact with
    `geoms` and after it ends, every geom it touched meanwhile."""
    _ball_at(w, pos, vel, spin)
    st = dict(pre=w.d.qvel[w.bv : w.bv + 6].copy(), post=None, on=False, touched=set())

    def each(k):
        t = _ball_touches(w)
        on = bool(t & geoms)
        st["touched"] |= t
        if not st["on"] and not on:
            st["pre"] = w.d.qvel[w.bv : w.bv + 6].copy()
        if st["on"] and not on:
            st["post"] = w.d.qvel[w.bv : w.bv + 6].copy()
            return True
        st["on"] = on
        return False

    _ball_steps(w, rq, rv, q0, 1500, each)
    assert st["post"] is not None, ("no impact", geoms)
    n = np.asarray(normal, float)
    pre, post = st["pre"], st["post"]
    return float(-(post[:3] @ n) / (pre[:3] @ n)), pre, post, st["touched"]


def test_c1_ball_bounces_as_fibas():
    """C1 (layer C): the ball's bounce on the floor is FIBA's (OBR 2024 Basketball Equipment 2.4, the 3x3 appendix 5.7:
    dropped from 1,800 mm it rebounds to 1,035-1,085 mm, both to the ball's underside; low-10 rebounded to 1.16 m, FIBA's
    2014 rule), and a bounce grips the floor as a real ball does (Cross 2002, Am. J. Phys. 70, 1093: a basketball at
    66 deg from the floor and 2.39 m/s leaves with e_x 0.70 and spin R w / v_x 1.27; low-10, its contact friction a
    weak damper: e_x 0.87, R w / v_x 0.21); a sliding ball rolls after Coulomb friction about mu 0.6."""
    R = W.C.BALL_R
    w, rq, rv, q0 = _ball_world()
    _ball_at(w, (6.0, -3.0, 1.80 + R))
    st = dict(up=False, apex=None)

    def each(k):
        vz = w.d.qvel[w.bv + 2]
        if vz > 0:
            st["up"] = True
        elif st["up"]:
            st["apex"] = float(w.d.qpos[w.bq + 2]) - R
            return True
        return False

    _ball_steps(w, rq, rv, q0, 3000, each)
    assert st["apex"] is not None and 1.035 <= st["apex"] <= 1.085, st
    floor = {"floor"}
    a = math.radians(66.0)
    _, pre, post, _ = _impact(w, rq, rv, q0, (6.0, -3.0, R + 0.003), (2.39 * math.cos(a), 0.0, -2.39 * math.sin(a)),
                           (0, 0, 1), floor)
    ex, spin = post[0] / pre[0], post[4] * R / post[0]
    assert 0.6 <= ex <= 0.8 and spin >= 0.5, (ex, spin)
    _ball_at(w, (4.0, -3.0, R - 5e-5), (3.0, 0.0, 0.0))
    t = _ball_steps(w, rq, rv, q0, 1000, lambda k: abs(w.d.qvel[w.bv] - w.d.qvel[w.bv + 4] * R) < 0.01)
    mu = (3.0 - w.d.qvel[w.bv]) / ((t + 1) * W.PHYS_DT) / 9.81
    assert 0.5 <= mu <= 0.75, mu


def test_c2_backboard_and_ring_rebound():
    """C2 (layer C): a ball dropped onto the backboard from 1.8 m rebounds at least 50 % of that height (FIBA OBR 2024
    Equipment 1.1.9, the 3x3 appendix 3.1.8; the world's board stands, so gravity is turned towards it for the test, the
    world's drag on); the ring returns the ball with e about 0.65 (an ESTIMATE: FIBA rates the ring by a mass drop,
    35-50 % of the energy absorbed, not by a ball)."""
    R = W.C.BALL_R
    w, rq, rv, q0 = _ball_world()
    g = w.m.opt.gravity.copy()
    face = W.C.BOARD_X
    try:
        w.m.opt.gravity[:] = (-9.81, 0.0, 0.0)  # towards the board's face
        _ball_at(w, (face + 1.80 + R, 0.5, W.C.RIM_Z + 0.5))  # above the ring, clear of it
        st = dict(out=False, apex=None)

        def each(k):
            vx = w.d.qvel[w.bv]
            if vx > 0:
                st["out"] = True
            elif st["out"]:
                st["apex"] = float(w.d.qpos[w.bq]) - R - face
                return True
            return False

        _ball_steps(w, rq, rv, q0, 3000, each)
    finally:
        w.m.opt.gravity[:] = g
    assert st["apex"] is not None and 0.50 <= st["apex"] / 1.80 <= 0.65, st
    rims = {f"rim{i}" for i in range(W.C.RIM_SEGMENTS)}
    rc = W.C.RIM_R + W.C.RIM_TUBE
    for v in (3.0, 5.0):  # straight down onto the top of the ring's tube
        e, _, _, _ = _impact(w, rq, rv, q0, (rc, 0.0, W.C.RIM_Z + W.C.RIM_TUBE + R + 0.003), (0.0, 0.0, -v), (0, 0, 1), rims)
        assert 0.55 <= e <= 0.75, (v, e)


def test_c3_ball_meets_the_hands():
    """C3 (layer C, D18): the Dex3-1 stand-in's box touches the ball (low-10 compiled it without contact bits and the
    ball passed through every hand): a loose ball bounces off a hand's box (e about 0.75) and off the torso (about
    0.7; low-10: 0.1, MuJoCo's default); the hand that holds the ball never touches it (the ball ignores its holder
    and, for EXCLUDE_S after a release, its releaser: the grip's point constraint is not fought); an opponent's hand
    swept into a held ball at 1 m/s knocks it loose (the grip's 30 N) and is the only geom touching it."""
    import mujoco

    R = W.C.BALL_R
    w, rq, rv, q0 = _ball_world()
    hand, torso = w.m.geom("A1_right_hand").id, w.m.body("A1_torso_link").id
    d = w.d
    Rh = d.geom_xmat[hand].reshape(3, 3)
    n = -Rh @ np.array(W.PALM_N["right"])  # the back of the hand (the arm at rest: the palm faces the thigh)
    p = d.geom_xpos[hand] + n * (W.HAND_BOX[1] + R + 0.01)
    e, _, _, t = _impact(w, rq, rv, q0, p, -4.0 * n, n, {"A1_right_hand"})
    assert 0.65 <= e <= 0.85 and t == {"A1_right_hand"}, (e, t)
    tg = {w.m.geom(g).name for g in range(w.m.ngeom) if w.m.geom_bodyid[g] == torso and w.m.geom_contype[g]}
    tp = d.xpos[torso].copy()
    e, _, _, _ = _impact(w, rq, rv, q0, (tp[0] + 0.45, tp[1], tp[2] + 0.1), (-4.0, 0.0, 0.0), (1, 0, 0), tg)
    assert 0.55 <= e <= 0.8, e
    # the holder: its hand box at the held ball, the ball never touches its robot
    m = SPORT.build(TEAM)
    w = m.w
    mine = {w.m.geom(g).name for g in range(w.m.ngeom) if w.geom_robot.get(g) == "A1"}
    mine |= {w.m.geom(g).name for g in range(w.m.ngeom) if w.m.geom(g).name.startswith("A1_")}
    seen = set()
    test = w._basket_test

    def hook(p0, z0):
        seen.update(_ball_touches(w))
        test(p0, z0)

    w._basket_test = hook
    _run(m, LIVE + 10)
    assert w.holder == "A1" and not seen & mine and w.grip_force() < 10.0, (w.holder, seen, w.grip_force())
    # an opponent's hand swept into it: every robot held rigid, B2 moved at 1 m/s so the back of its right hand's box
    # meets the ball (horizontally, along its palm's normal)
    d = w.d
    i = w.idx["B2"]
    fq, fv = w.rigs[i].fqadr, w.rigs[i].fvadr
    Rb = d.xmat[w.hand_body["B2"][1]].reshape(3, 3)
    n = Rb @ np.array(W.PALM_N["right"])
    n[2] = 0.0
    n /= np.linalg.norm(n)
    d.qpos[fq : fq + 3] += (w.ball_pos() + n * (2 * W.HAND_BOX[1] + R + 0.03)) - d.site_xpos[w.palm[i, 1]]
    mujoco.mj_forward(w.m, d)
    rq = np.array([j for j in range(w.m.nq) if not w.bq <= j < w.bq + 7])
    rv = np.array([j for j in range(w.m.nv) if not w.bv <= j < w.bv + 6])
    q0, base0 = d.qpos[rq].copy(), d.qpos[fq : fq + 3].copy()
    seen.clear()
    st = dict(n=0, after=set())

    def sweep(p0, z0):
        st["n"] += 1
        d.qpos[rq], d.qvel[rv] = q0, 0.0
        d.qpos[fq : fq + 3] = base0 - n * 1.0 * st["n"] * W.PHYS_DT
        d.qvel[fv : fv + 3] = -n * 1.0
        (seen if w.holder is not None else st["after"]).update(_ball_touches(w))
        test(p0, z0)

    w._basket_test = sweep
    # (the referee off for the sweep: B2's hand, moved at 1 m/s into the ball, also touches A1's hand while A1 holds the
    # ball, which since low-13 is a holder-contact foul, E43; the ball's contacts are this test's subject)
    w._holder_contacts = lambda: []
    _run(m, 4)  # 3 cm in 30 ms, then the push
    del w._holder_contacts
    w._basket_test = test
    assert w.holder is None and any(e["ev"] == "slip" for e in w.events), (w.holder, w.grip_force(), w.stopped)
    assert seen == {"B2_right_hand"} and not st["after"] & mine, (seen, st["after"])
    # the release window: the ball ignores A1 until EXCLUDE_S has passed, then touches it again
    bits = lambda: (int(w.m.geom_contype[w.bg]), int(w.m.geom_conaffinity[w.bg]))  # noqa: E731
    a1 = 1 << w.idx["A1"]
    assert not bits()[1] & a1 and bits()[0] == 0
    _run(m, int(round(W.EXCLUDE_S / W.CONTROL_DT)) + 1)
    if w.holder is None:
        assert bits() == (W.C.BALL_BIT, W.C.ROBOT_MASK), bits()


def test_reference_takes_the_seats_request_limit():
    """low-17 (x1, N9; agent BN's commit be941acc8): the coach reference's live loop sends acts up to the seat's own
    request limit (/spec request_limits.body_max_kib; sport.toml [limits] request_max_kib) less SEAT_BODY_SPARE, so at
    256 KiB a whole-body throw (270 rows of q, qd and tau for 29 joints, about 160 kB) would go as one act instead of a
    SeatStream; without a declared limit it keeps 64 KiB's SEAT_BODY_MAX."""
    import builtin_players as bp
    from core import local

    assert bp.body_max_of({}) == bp.body_max_of(None) == bp.SEAT_BODY_MAX
    assert bp.body_max_of({"request_limits": {"body_max_kib": 64}}) == bp.SEAT_BODY_MAX
    assert bp.body_max_of({"request_limits": {"body_max_kib": 256}}) == 256 * 1024 - bp.SEAT_BODY_SPARE
    rows = [[0.123456] * 29] * 270
    throw = {"type": "joints", "q": rows, "qd": rows, "tau": rows, "grip": [[1.2, "right", "open"]]}
    n = len(json.dumps(throw))
    assert 150_000 < n < 256 * 1024 - bp.SEAT_BODY_SPARE - bp.BATCH_MARGIN, n
    assert bp.too_long(throw) and not bp.too_long(throw, bp.body_max_of({"request_limits": {"body_max_kib": 256}}))
    from core import spec as spec_mod

    kib = spec_mod.request_max_kib(DECL)  # what the live service states in /spec request_limits (core/service.py)
    assert kib == DECL.get("limits", {}).get("request_max_kib", 64), (kib, DECL.get("limits"))
    spec = {**local.seat_spec(SPORT, MATCH, "A", plugin=PLUGIN), "request_limits": {"body_max_kib": kib}}
    coach = bp.CoachReference(spec, "A")
    assert coach.body_max == bp.body_max_of(spec)
    if kib >= 256:
        assert not bp.too_long(throw, coach.body_max - bp.BATCH_MARGIN)


def test_gravity_upper_is_the_former_upper():
    """low-17 (x1: the reference's decision time): Gravity.upper's one-row path (the bodies the waist and the arms need,
    K @ K once, np.cross written out, each subtree summed in body order) gives the former upper's numbers bit for bit,
    on random joint rows and attitudes and on a placed robot's state, at about a third of its time."""
    import builtin_players as bp

    G = bp.gravity()
    rng = np.random.default_rng(17)
    for _ in range(400):
        q = rng.uniform(-2.8, 2.8, 29)
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        assert G.upper(q, quat) == G.upper_former(q, quat)
    w = W.World(mode="solo", plain=("A1",))
    w.place("A1", 6.0, 1.0, 2.5)
    st = w.self_state("A1")
    assert G.upper(st["joints"]["q"], st["pose"]["quat"]) == G.upper_former(st["joints"]["q"], st["pose"]["quat"])


def test_reference_falcon_skips_the_unused_arm_actor():
    """low-17 (x1): the reference's own FALCON (refwalk/own_falcon.py) steps on forward_legs, which leaves out the arm
    actor whose output step() zeroes and never applies nor feeds back (#703 did the same for the world's falcon_legs):
    the same legs action and history bit for bit as forward() then zeroing the arms, on random observations."""
    import builtin_players as bp

    legs = bp.own_legs(None)
    f = legs.f
    rng = np.random.default_rng(3)
    for _ in range(50):
        obs = rng.normal(size=f.history.size)
        a = f.forward(obs)
        a[15:] = 0.0
        assert np.array_equal(a, f.forward_legs(obs))


@throw_dependent()
def test_reference_live_ahead_loop_on_time():
    """low-17 (x1, the maintainer 11-05: the reference's acts take effect at the step they target): the coach
    reference's x1 loop (CoachReference._play_ahead: each world step's batch decided one step ahead, on the state carried
    there by the practice simulator for its walking robot, and sent the moment that step's state comes in) through the
    fake live service: every act takes effect at the step it was decided for (latency 0), all but the first decided
    ahead, the walking robot predicted by its simulator, the walk-in throws go in (as with the low-16 loop, which
    decides on each state as it comes)."""
    lo, hi = W.CHECK["holder_r"]
    for f, ang, yerr in ((0.5, 0.2, -0.1), (0.7, 0.4, -0.25)):
        made, seat, coach = _live_walk_in(round(lo + f * (hi - lo), 4), ang, yerr, ahead=True)
        log = coach.log
        assert made and log["refused"] == 0 and set(log["lat"]) == {"0"}, (f, log)
        assert log["lat_by"].get("ahead", {}).get("0", 0) >= log["acts"] - 2, log["lat_by"]
        assert getattr(coach.players[1], "sim_used", 0) > 0.5 * log["acts"], getattr(coach.players[1], "sim_used", 0)
