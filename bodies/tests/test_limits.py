"""bodies/limits.py: the setpoint generator (JerkLimiter) and the output stage (TorqueRateLimiter), numpy only.

The generator must follow a step without overshoot and without ringing at any jerk a step may use (the jerk limit or a
much lower jerk_cap, as limits.jerk_caps() gives on a Panda's shoulder in play: a few hundred rad/s^3), and never
exceed the velocity, acceleration and jerk limits, whatever the reference.
Run: python bodies/tests/test_limits.py (or pytest; the sim image has no pytest)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bodies import limits as AL  # noqa: E402
from bodies import servo as SV  # noqa: E402

DT = 1e-3
ARMS = ("franka_panda", "franka_fr3", "kuka_iiwa14")
CAPS = (None, 100.0, 231.0, 450.0, 1000.0)          # None: the jerk limit; else a jerk_cap on every joint


def swings(e, th):
    """half-cycles of an oscillation of amplitude > th: transitions between e > th and e < -th"""
    s = np.where(e > th, 1, np.where(e < -th, -1, 0))
    s = s[s != 0]
    return int(np.sum(np.diff(s) != 0)) if len(s) else 0


def step_response(body, cap, step, T=3.0, t0=0.1):
    """joint 1's setpoint after the reference steps from 0 to `step` at t0 (the other joints at rest)"""
    lim = AL.load(body)
    g = AL.JerkLimiter(lim, DT, q0=np.zeros(lim.n))
    jc = None if cap is None else np.full(lim.n, cap)
    x = []
    for i in range(int(T / DT)):
        r = np.zeros(lim.n)
        r[0] = step if i * DT >= t0 else 0.0
        x.append(g.step(r, np.zeros(lim.n), jc)[0][0])
    return np.array(x)


def test_step_without_overshoot():
    for body in ARMS:
        for cap in CAPS:
            for step in (0.001, 0.0506, 0.3, 1.5):
                x = step_response(body, cap, step)
                over = float(x.max() - step)
                assert over <= 2e-3, (body, cap, step, over)        # < 0.12 deg: none beyond the discrete steps
                assert np.all(np.abs(x[-1000:] - step) < 1e-4), (body, cap, step)   # settled, at rest


def test_low_jerk_does_not_ring():
    """the regression of 2026-10-11: a 2.9 deg step at jerk_cap 231 rad/s^3 (joint 1 of the table-tennis Panda in
    play) rang in a limit cycle of +-3.5 deg at 2.5 Hz under the former sqrt-law position loop"""
    for cap in (100.0, 231.0, 300.0, 450.0):
        x = step_response("franka_panda", cap, 0.0506, T=4.0)
        e = np.degrees(x[200:] - 0.0506)
        assert swings(e, 0.1) <= 1, (cap, swings(e, 0.1))          # at most the one crossing of the approach
        assert np.max(np.abs(e[-2000:])) < 0.01, cap


def test_hold_at_rest_does_not_ring():
    """a joint already at its reference stays there (no self-excited motion), with any jerk cap"""
    for cap in CAPS:
        lim = AL.load("franka_panda")
        q0 = np.array([0.1, -0.5, 0.2, -2.0, 0.3, 1.6, 0.7])
        g = AL.JerkLimiter(lim, DT, q0=q0)
        jc = None if cap is None else np.full(7, cap)
        for _ in range(2000):
            q, qd, qdd = g.step(q0, np.zeros(7), jc)
        assert np.max(np.abs(q - q0)) < 1e-12 and np.max(np.abs(qd)) < 1e-12, cap


def peaks(body, capmode, seed):
    lim = AL.load(body)
    g = AL.JerkLimiter(lim, DT, q0=np.zeros(lim.n))
    rng = np.random.default_rng(seed)
    pv = pa = pj = 0.0
    prev = np.zeros(lim.n)
    for _ in range(10):
        r0 = rng.uniform(lim.range_lo + 0.1, lim.range_hi - 0.1)
        rd = rng.uniform(-1.0, 1.0, lim.n) * lim.vel * rng.uniform(0.0, 1.3)    # moving, some beyond the limits
        for i in range(800):
            if capmode == "none":
                cap = None
            elif capmode == "fixed":
                cap = np.full(lim.n, 231.0)
            else:                                     # a pose-dependent cap that changes every step
                cap = rng.uniform(120.0, 600.0, lim.n)
            q, qd, qdd = g.step(r0 + rd * i * DT, rd, cap)
            pv = max(pv, float(np.max(np.abs(qd) / lim.vel)))
            pa = max(pa, float(np.max(np.abs(qdd) / lim.acc)))
            pj = max(pj, float(np.max(np.abs(qdd - prev) / DT / lim.jerk)))
            prev = qdd.copy()
    return pv, pa, pj


def test_setpoints_within_the_limits():
    for body in ARMS:
        for capmode in ("none", "fixed", "varying"):
            for seed in (1, 5):
                pv, pa, pj = peaks(body, capmode, seed)
                assert pv <= 1.0 and pa <= 1.0 + 1e-9 and pj <= 1.0 + 1e-9, (body, capmode, seed, pv, pa, pj)


def test_jerk_cap_respected_when_moving_within_the_limits():
    """a reference that is itself slow (well inside the velocity bound) is followed at the capped jerk"""
    lim = AL.load("franka_panda")
    g = AL.JerkLimiter(lim, DT, q0=np.zeros(7))
    cap = np.full(7, 231.0)
    prev, pj = np.zeros(7), 0.0
    for i in range(3000):
        t = i * DT
        r, rd = np.full(7, 0.2 * np.sin(2.0 * t)), np.full(7, 0.4 * np.cos(2.0 * t))
        q, qd, qdd = g.step(r, rd, cap)
        pj = max(pj, float(np.max(np.abs(qdd - prev) / DT / cap)))
        prev = qdd.copy()
    assert pj <= 1.0 + 1e-9, pj


def test_torque_rate_limiter_within_the_limits():
    lim = AL.load("franka_panda")
    trl = AL.TorqueRateLimiter(lim, DT)
    rng = np.random.default_rng(3)
    prev, pr, pt = trl.tau.copy(), 0.0, 0.0
    for _ in range(5000):
        t = trl(rng.normal(0.0, 200.0, 7))
        pr = max(pr, float(np.max(np.abs(t - prev) / DT / lim.dtau)))
        pt = max(pt, float(np.max(np.abs(t) / lim.tau)))
        prev = t.copy()
    assert pr <= 1.0 + 1e-9 and pt <= 1.0, (pr, pt)


def test_one_braking_law():
    assert SV.brake_speed is AL.brake_speed
    d = np.array([0.0, 1e-6, 1e-3, 0.1, 2.0])
    for A, J in ((15.0, 7500.0), (9.0, 231.0), (4.5, 4.5)):
        v = AL.brake_speed(d, A, J)
        # the stop from v (acceleration ramped to A at J, held, ramped back) covers at most d
        dist = np.where(v <= A * A / J, v * np.sqrt(v / J), v * v / (2 * A) + v * A / (2 * J))
        assert np.allclose(dist, d, rtol=1e-9, atol=1e-12), (A, J)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for k, f in tests:
        f()
        print("ok", k)
    print(f"{len(tests)} passed")
