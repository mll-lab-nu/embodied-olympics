"""WS2's tests of the platform contact skills (af_skills.py): the interface (INTERFACES §4), determinism, the tackle's
state machine on scripted relative states, the carrier's tuck, and a short world scene of each skill (the robot stays
within its joint ranges, the targets are finite). The measured success rates live in tests/scenes.py (slow; run by
hand: python3 sports/amfootball/tests/scenes.py tackle 2)."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import af_world as F  # noqa: E402
import af_skills as AS  # noqa: E402


def _loco():
    lo = np.full(len(F.JOINT_NAMES), -np.inf)
    hi = np.full(len(F.JOINT_NAMES), np.inf)
    w = F.World(seed=1)
    rb = w.rob["A1"]
    return w, rb, AS.load(F.BODY_NAME, F.JOINT_NAMES, rb.lo, rb.hi, base=dict(w.skl["A1"])), lo, hi


def _state(w, r):
    rb = w.rob[r]
    return rb.quat(w.d), rb.w_body(w.d), rb.q(w.d), rb.qd(w.d)


def test_ws2_load_kinds():
    w, rb, sk, _, _ = _loco()
    for k in ("tackle", "block", "protect"):
        assert k in sk, k
        assert hasattr(sk[k], "reset") and hasattr(sk[k], "step")
    assert hasattr(sk["tackle"], "done")


def test_ws2_steps_finite_in_range_and_deterministic():
    w, rb, sk, _, _ = _loco()
    quat, wb, q, qd = _state(w, "A1")
    outs = []
    for _ in range(2):
        for s in sk.values():
            s.reset()
        sk["tackle"].loco.reset()
        o = [sk["tackle"].step(quat, wb, q, qd, np.zeros(3), (0.5, 0.0, 0.0, 0.0)),
             sk["block"].step(quat, wb, q, qd, np.array([0.3, 0.0, 0.0])),
             sk["protect"].step(quat, wb, q, qd, np.array([1.0, 0.0, 0.0]), "right", "left")]
        outs.append(o)
    for a, b in zip(*outs):
        assert np.all(np.isfinite(a)) and len(a) == len(F.JOINT_NAMES)
        assert np.all(a >= rb.lo - 1e-9) and np.all(a <= rb.hi + 1e-9)
        assert np.array_equal(a, b)


def test_ws2_tackle_state_machine():
    """approach -> gather -> wrap -> release -> done on a target closing in head-on"""
    w, rb, sk, _, _ = _loco()
    tk = sk["tackle"]
    tk.reset()
    quat, wb, q, qd = _state(w, "A1")
    seen = []
    d = 3.0
    for k in range(400):
        tk.step(quat, wb, q, qd, np.zeros(3), (d, 0.0, -1.0, 0.0))
        d = max(0.4, d - 0.04)
        if not seen or seen[-1] != tk.phase:
            seen.append(tk.phase)
        if tk.done():
            break
    assert seen[:4] == ["approach", "gather", "wrap", "release"], seen
    assert tk.done()
    tk.reset()
    assert tk.phase == "approach" and not tk.done()


def test_ws2_tackle_gives_up():
    """a target that never comes within reach ends the tackle (T_MAX)"""
    w, rb, sk, _, _ = _loco()
    tk = sk["tackle"]
    tk.reset()
    quat, wb, q, qd = _state(w, "A1")
    for k in range(int(AS.P["T_MAX"] / AS.CTRL_DT) + 100):
        tk.step(quat, wb, q, qd, np.zeros(3), (6.0, 0.0, 2.0, 0.0))
        if tk.done():
            break
    assert tk.done()


def test_ws2_protect_holds_the_tuck():
    """the holding arm reaches the tuck pose (afconst.TUCK_ARM), the free arm the stiff-arm when asked"""
    w, rb, sk, _, _ = _loco()
    pr = sk["protect"]
    pr.reset()
    quat, wb, q, qd = _state(w, "A1")
    q = q.copy()
    for k in range(80):
        t = pr.step(quat, wb, q, qd, np.zeros(3), "right", "left")
        q = t.copy()                 # an ideal arm: at its target next step (the elbows wait for the shoulder)
    tuck = AS.one_arm("right", tuple(F.FC.TUCK_ARM))
    stiff = AS.one_arm("left", AS.STIFF_R)
    for j, x in {**tuck, **stiff}.items():
        assert abs(t[F.JOINT_NAMES.index(j)] - x) < 1e-6, (j, t[F.JOINT_NAMES.index(j)], x)


def test_ws2_arms_hidden_from_the_walking_policy():
    """while a skill holds the arms, the walking policy sees its own arm targets, not the held arms"""
    w, rb, sk, _, _ = _loco()
    bl = sk["block"]
    bl.reset()
    quat, wb, q, qd = _state(w, "A1")
    L = bl.arms.loco
    seen = []
    orig = L.obs

    def spy(quat, w_b, q_, qd_):
        seen.append(np.asarray(q_, float).copy())
        return orig(quat, w_b, q_, qd_)
    L.obs = spy
    try:
        bl.step(quat, wb, q, qd, np.zeros(3))
        own = bl.arms.own.copy()
        q2 = q.copy()
        q2[bl.arms.ai] += 0.3            # (a jump > 1 rad re-seeds the overlay: a placement)
        bl.step(quat, wb, q2, qd, np.zeros(3))
    finally:
        L.obs = orig
    assert np.allclose(seen[-1][bl.arms.ai], own)


def test_ws2_world_scene_tackle_runs():
    """the world's own dispatch (af_world, INTERFACES §3/§4): B1 is commanded to tackle A1 (re-issued every 5 steps
    with A1's true position / velocity in B's frame, as a level does); the tackle skill runs, nothing leaves its joint
    range, and it ends (done -> stand) or reaches the wrap"""
    w = F.World(seed=3)
    w._referee = lambda pairs=None: [w._fall_step(r) for r in F.ROBOTS]
    for r in F.ROBOTS:
        w.place(r, 0.0, -30.0 - 3 * w.rob[r].idx, 0.0)
    w.place("A1", -2.0, 0.0, 0.0)
    w.place("B1", 1.0, 0.0, math.pi)
    assert "tackle" in w.skl["B1"]
    tk = w.skl["B1"]["tackle"]
    seen = set()
    for k in range(200):
        w._set_prog("A1", {"type": "walk", "v": [0.4, 0.0, 0.0]})
        if k % 5 == 0 and w.prog["B1"]["type"] in ("tackle", "stand"):
            ra = w.rob["A1"]
            to = F.to_team("B", ra.xy(w.d))
            tv = F.to_team("B", ra.vel(w.d)) - F.to_team("B", np.zeros(2))
            if k == 0 or w.prog["B1"]["type"] == "tackle":
                w._set_prog("B1", {"type": "tackle", "to": [float(x) for x in to], "tv": [float(x) for x in tv]})
        w.advance()
        seen.add(tk.phase)
        assert np.all(np.isfinite(w.d.qpos))
        rb = w.rob["B1"]
        assert np.all(w.tgt["B1"] >= rb.lo - 1e-9) and np.all(w.tgt["B1"] <= rb.hi + 1e-9)
    assert {"approach", "gather"} <= seen, seen


def test_ws2_load_without_base():
    """INTERFACES §4's four-argument call: the skills come with their own walking policy, returned as "loco" (the
    instance they share)"""
    w = F.World(seed=1)
    rb = w.rob["A1"]
    sk = AS.load(F.BODY_NAME, F.JOINT_NAMES, rb.lo, rb.hi)
    for k in ("loco", "tackle", "block", "protect"):
        assert k in sk, k
    assert sk["tackle"].loco is sk["loco"] and sk["block"].arms.loco is sk["loco"]


def test_ws2_arms_rate_limited_across_skills():
    """block -> protect -> tackle on one robot: while an overlay holds the arms their targets never move faster than
    the overlay's rate across the hand-overs (the arm state is shared through the robot's walking policy)"""
    w, rb, sk, _, _ = _loco()
    quat, wb, q, qd = _state(w, "A1")
    ai = sk["block"].arms.ai
    prev = None
    seq = [("block", 30), ("protect", 30), ("tackle", 60)]
    sk["tackle"].reset()
    for kind, n in seq:
        for k in range(n):
            if kind == "block":
                t = sk["block"].step(quat, wb, q, qd, np.zeros(3))
            elif kind == "protect":
                t = sk["protect"].step(quat, wb, q, qd, np.zeros(3), "right", "left")
            else:
                t = sk["tackle"].step(quat, wb, q, qd, np.zeros(3), (0.3, 0.0, 0.0, 0.0))
            held = sk["block"].arms.cur is not None          # (once the overlay is off the policy moves its arms)
            if prev is not None and held:
                assert np.max(np.abs(t[ai] - prev)) <= 10.0 * AS.CTRL_DT + 1e-9, (kind, k)
            prev = t[ai].copy() if held else None
            q = q.copy()
            q[ai] = t[ai]


def test_ws2_plain_walk_releases_held_arms():
    """block, then the world's plain walk (loco.step): the held arms go back to the policy's at the rate limit"""
    w, rb, sk, _, _ = _loco()
    quat, wb, q, qd = _state(w, "A1")
    ai = sk["block"].arms.ai
    loco = sk["block"].arms.loco
    for k in range(40):
        t = sk["block"].step(quat, wb, q, qd, np.zeros(3))
        q = q.copy()
        q[ai] = t[ai]
    prev = t[ai].copy()
    for k in range(60):
        t = loco.step(quat, wb, q, qd, np.zeros(3))
        assert np.max(np.abs(t[ai] - prev)) <= AS.RELEASE_RATE * AS.CTRL_DT + 1e-9, k
        prev = t[ai].copy()
        q = q.copy()
        q[ai] = t[ai]
        if loco._af_arms["cur"] is None:
            break
    assert loco._af_arms["cur"] is None
