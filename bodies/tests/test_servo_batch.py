"""bodies/servo.py PlanarBase.step_many and bodies/ssl_robot RatePlanarBase.vel_references (the batched setpoint
generators of a world of many robots, SSLX1 10-31) are bit for bit the generators' own step() / vel_reference(),
robot by robot: random states and references (zero acceleration, zero and tiny speeds, exact rest, the brake, the
velocity guard, moving references), compared as bytes. The floating-point kernels differ between CPUs and float
modes (core/floatmode.py: AVX-512 on or off, the BLAS core type), so run this on every host and mode a world runs
on; the comparison holds within one host and mode. With mujoco: a world of robots driven through Group (batched)
against the same world driven rig by rig (Rig.step), qpos compared as bytes.

Run: python bodies/tests/test_servo_batch.py   (or pytest; numpy; the world part needs mujoco)
"""
import copy
import math
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bodies import servo as SV  # noqa: E402
from bodies.ssl_robot import body as SSL  # noqa: E402

DECL = tomllib.loads((ROOT / "bodies" / "ssl_robot" / "body.toml").read_text())
SSL_LIM = SV.BaseLimits.of(DECL["limits"]["base"])


def _b(x):
    return np.asarray(x, float).tobytes()


def _state(b):
    return (_b(b.p), _b(b.v), _b(b.a), _b(b.yaw), _b(b.w), _b(b.wd))


def _random_bases(rng, n, cls=SSL.RatePlanarBase, lim=SSL_LIM, dt=0.01):
    """n generators in random states: some at rest, some with zero acceleration, tiny speeds, fresh from reset
    (Python floats) or after steps (numpy scalars)"""
    out = []
    for i in range(n):
        b = cls(lim, dt)
        kind = i % 6
        q = np.r_[rng.uniform(-6, 6, 2), rng.uniform(-math.pi, math.pi)]
        qd = np.r_[rng.normal(0, 1.5, 2), rng.normal(0, 5)] if kind else np.zeros(3)
        b.reset(q, qd)
        if kind == 2:
            b.a = rng.normal(0, 3, 2)
            b.wd = float(rng.normal(0, 20))
        elif kind == 3:
            b.v = rng.normal(0, 1e-7, 2)                 # below the brake's 1e-6 threshold
        elif kind == 5:                                  # near the speed limit, speeding up (the velocity guard)
            u = rng.normal(0, 1, 2)
            u /= np.linalg.norm(u)
            V, A, J = (float(np.max(x)) for x in (lim.speed, lim.accel, lim.jerk))
            b.v = u * (V - J * dt * dt - A * dt - rng.uniform(0.0, 0.06))
            b.a = u * rng.uniform(0.0, 4.0) + rng.normal(0, 0.3, 2)
        elif kind == 4:
            for _ in range(int(rng.integers(1, 30))):    # numpy scalars after a few steps
                b.step(np.r_[q[:2] + rng.normal(0, 1, 2), q[2] + rng.normal(0, 2)])
        out.append(b)
    return out


def _random_refs(rng, bases):
    r, rd = [], []
    for i, b in enumerate(bases):
        k = rng.integers(0, 5)
        if k == 0:                                       # hold exactly where the setpoint is
            r.append(np.r_[b.p, b.yaw])
            rd.append(np.zeros(3))
        elif k == 1:                                     # a far goal at rest
            r.append(np.r_[rng.uniform(-6, 6, 2), rng.uniform(-4, 4)])
            rd.append(np.zeros(3))
        elif k == 2:                                     # a moving reference (bang-bang plans)
            r.append(np.r_[b.p + rng.normal(0, 0.05, 2), b.yaw + rng.normal(0, 0.1)])
            rd.append(np.r_[rng.normal(0, 2, 2), 0.0])
        elif k == 3:                                     # tiny errors (the linear zones)
            r.append(np.r_[b.p + rng.normal(0, 1e-5, 2), b.yaw + rng.normal(0, 1e-5)])
            rd.append(np.r_[rng.normal(0, 1e-4, 2), rng.normal(0, 1e-3)])
        else:                                            # a spin
            r.append(np.r_[b.p + rng.normal(0, 0.5, 2), b.yaw + 0.2])
            rd.append(np.r_[0.0, 0.0, rng.normal(0, 20)])
    return np.array(r), np.array(rd)


def _check_step_many(rng, make, steps=60):
    A = make()
    B = copy.deepcopy(A)
    for k in range(steps):
        r, rd = _random_refs(rng, A)
        Q, QD, QDD = SV.PlanarBase.step_many(A, r, rd)
        for i, b in enumerate(B):
            q, qd, qdd = b.step(r[i], rd[i])
            assert (_b(q), _b(qd), _b(qdd)) == (_b(Q[i]), _b(QD[i]), _b(QDD[i])), (k, i)
            assert _state(b) == _state(A[i]), (k, i)


def test_step_many_ssl_rate_base():
    rng = np.random.default_rng(1)
    for trial in range(40):
        _check_step_many(rng, lambda: _random_bases(rng, 22))


def test_step_many_library_gains_no_brake_and_mixed_groups():
    """the library's 1 kHz gains, a norm base without a brake, and a batch of mixed limits (stepped in groups;
    an "axes" base robot by robot)"""
    rng = np.random.default_rng(2)
    nob = SV.BaseLimits(3.0, 4.7, 235.0, 20.0, 50.0, 2500.0, "norm")
    axes = SV.BaseLimits(np.array([2.0, 1.5]), np.array([3.0, 2.0]), np.array([100.0, 80.0]), 3.0, 6.0, 60.0, "axes")
    for trial in range(15):
        _check_step_many(rng, lambda: (_random_bases(rng, 9, SV.PlanarBase, nob, 0.001)
                                       + _random_bases(rng, 7, SSL.RatePlanarBase, SSL_LIM, 0.01)
                                       + _random_bases(rng, 3, SV.PlanarBase, axes, 0.001)
                                       + _random_bases(rng, 1, SV.PlanarBase, SSL_LIM, 0.002)))


def test_vel_references():
    rng = np.random.default_rng(3)
    for trial in range(30):
        A = _random_bases(rng, 22)
        B = copy.deepcopy(A)
        for k in range(50):
            vb = rng.normal(0, 2, (22, 2))
            w = rng.normal(0, 8, 22)
            vb[::5] = 0.0                                # the lapsed command: brake to rest
            w[::5] = 0.0
            R, RD = SSL.RatePlanarBase.vel_references(A, vb, w)
            for i, b in enumerate(B):
                r, rd = b.vel_reference(vb[i], w[i])
                assert (_b(r), _b(rd)) == (_b(R[i]), _b(RD[i])), (k, i)
            SV.PlanarBase.step_many(A, R, RD)
            for i, b in enumerate(B):
                b.step(*b.vel_reference(vb[i], w[i]))
                assert _state(b) == _state(A[i]), (k, i)


def test_group_equals_rig_by_rig():
    """a world of eight robots with moves, timed moves, moves ending in motion, velocity commands and pushes: Group
    (batched setpoints) gives the same qpos, bit for bit, as the old Group.step (every rig's own Rig.step)"""
    try:
        import mujoco  # noqa: F401
    except ImportError:
        print("SKIP test_group_equals_rig_by_rig: no mujoco")
        return
    from bodies.ssl_robot.tools.lab import Lab
    robots = [(f"r{i}", "blue" if i % 2 else "yellow", i, (-2.0 + 0.6 * i, 0.4 * (i % 3), 0.3 * i)) for i in range(8)]

    def run(batched):
        lab = Lab(robots, ball=(0.0, -1.0))
        g = SSL.Group(lab.m, lab.rigs)
        if not batched:
            def step(data, g=g):                         # Group.step before step_many: rig by rig
                for r in g.rigs:
                    r.step(g.m, data)
                g._hermite()
            g.step = step
        rng = np.random.default_rng(7)
        for k in range(400):
            if k % 25 == 0:
                for i, r in enumerate(lab.rigs):
                    c = rng.integers(0, 4)
                    if c == 0:
                        r.set_base_target(*rng.uniform(-2, 2, 2), rng.uniform(-3, 3))
                    elif c == 1:
                        r.set_base_target(*rng.uniform(-2, 2, 2), rng.uniform(-3, 3), t=lab.d.time + 1.5,
                                          v_end=rng.normal(0, 0.5, 2))
                    elif c == 2:
                        r.set_base_velocity(*rng.normal(0, 1.5, 2), rng.normal(0, 4), hold_s=0.15)
            g.step(lab.d)
            for _ in range(g.n):
                g.substep(lab.d)
                lab.mj.mj_step(lab.m, lab.d)
        return lab.d.qpos.copy()

    assert run(True).tobytes() == run(False).tobytes()


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name, flush=True)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(e).__name__, e, flush=True)
    sys.exit(1 if fails else 0)
