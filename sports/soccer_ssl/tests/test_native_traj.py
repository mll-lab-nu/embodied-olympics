"""core 0.5.41: Plan2D._sync_T in C (bodies/ssl_robot/_ro_traj) returns exactly the Python version's floats (bits) on
random and edge-case states. Skipped where the module is not built. Also: python3 sports/soccer_ssl/tests/test_native_traj.py N"""
import math
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bodies.ssl_robot import trajectory as T  # noqa: E402


def bits(x):
    return struct.pack("<d", x)


def test_sync_T_bits(n=200000):
    if T._native_sync_T is None:
        from core import natives
        return natives.test_missing("_ro_traj")
    native = T._native_sync_T
    rng = random.Random(7)
    T._native_sync_T = None
    try:
        for i in range(n):
            r = rng.random()
            def pos():
                return rng.uniform(-6.5, 6.5) if r < .8 else rng.choice([0.0, -0.0, 1e-300, 5.0, rng.uniform(-1e-6, 1e-6)])
            def vel():
                return rng.uniform(-4, 4) if r < .8 else rng.choice([0.0, 3.0, -3.0, 1e-12, rng.uniform(-10, 10)])
            p0, v0, p1, v1 = (pos(), pos()), (vel(), vel()), (pos(), pos()), (vel(), vel())
            V = rng.choice([3.0, 2.0, rng.uniform(0.01, 4.0), 1e-12, 0.06])
            A = rng.choice([4.7, 3.0, rng.uniform(0.1, 6.0), 1e-12])
            py = T.Plan2D._sync_T(p0, v0, p1, v1, V, A)
            c = native(p0[0], v0[0], p1[0], v1[0], p0[1], v0[1], p1[1], v1[1], V, A)
            assert bits(py[0]) == bits(c[0]) and bits(py[1]) == bits(c[1]), (p0, v0, p1, v1, V, A, py, c)
            assert type(py[0]) is type(c[0]) is float
    finally:
        T._native_sync_T = native


if __name__ == "__main__":
    print("native:", T._native_sync_T is not None)
    test_sync_T_bits(int(sys.argv[1]) if len(sys.argv) > 1 else 200000)
    print("ok")
