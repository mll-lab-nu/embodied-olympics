"""core 0.5.41: the small native helpers give numpy's floats bit for bit: vnorm (np.linalg.norm of a 2-vector), rot
([[c, -s], [s, c]] @ v), hermite (Group._hermite's tables), World._clipf (float(np.clip(x, lo, hi))).
    python3 sports/soccer_ssl/tests/test_native_small.py [N]     (default 1,000,000 values each; in the sim image)"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.environ.get("EO_SRV") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import bodies.servo as SV
from bodies.ssl_robot import body as SSL
from bodies.ssl_robot import rows as ROWS


def special(rng, n):
    x = rng.normal(0, 1, n) * 10.0 ** rng.integers(-12, 6, n)
    k = rng.integers(0, 12, n)
    x[k == 0] = 0.0
    x[k == 1] = -0.0
    x[k == 2] = rng.choice([1e-300, -1e-300, 5e-324, 1e300, 0.5, 1.0, -1.0])
    return x


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    N = int(argv[0]) if argv else 1_000_000
    NS = ROWS._NROWS
    if NS is None:
        from core import natives
        return natives.test_missing("_ro_sslstep")
    rng = np.random.default_rng(7)
    bad = 0
    a, b = special(rng, N), special(rng, N)
    for i in range(N):
        v = np.array([a[i], b[i]])
        if NS.vnorm(a[i], b[i]).hex() != float(np.linalg.norm(v)).hex():
            bad += 1
    print("vnorm mismatches", bad)
    th = rng.uniform(-10, 10, N // 4)
    nb = 0
    for i in range(len(th)):
        c, s = math.cos(th[i]), math.sin(th[i])
        R = np.array([[c, -s], [s, c]])
        vv = np.array([a[i], b[i]])
        ref = R @ vv
        got = NS.rot(c, s, a[i], b[i])
        if (float(ref[0]).hex(), float(ref[1]).hex()) != (got[0].hex(), got[1].hex()):
            nb += 1
    print("rot mismatches", nb)
    bad += nb
    # _clipf v np.clip
    root = os.environ.get("EO_SRV") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for sport in (os.path.join(root, "sport"), os.path.join(root, "sports", "soccer_ssl")):   # package / repository
        if os.path.isdir(os.path.join(sport, "sim")):
            sys.path.insert(0, sport)
            break
    from sim.world import _clipf
    lo = 4.5 - 0.09
    xs = np.concatenate([special(rng, N // 4) * 3, np.array([lo, -lo, math.nan, 0.0, -0.0, math.inf, -math.inf])])
    nc = sum(1 for x in xs.tolist() if _clipf(x, -lo, lo).hex() != float(np.clip(x, -lo, lo)).hex()
             and not (math.isnan(_clipf(x, -lo, lo)) and math.isnan(float(np.clip(x, -lo, lo)))))
    print("clip mismatches", nc)
    bad += nc
    # hermite: random knots through a real Group's tables v numpy
    nh = 0
    import mujoco
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    hs = [SSL.mount(spec, f"r{i}", "blue", i, pose=(i * 0.5, 0.0, 0.0)) for i in range(3)]
    m = spec.compile(); d = mujoco.MjData(m)
    rigs = [SSL.rig(m, d, h) for h in hs]
    g = SSL.Group(m, rigs)
    for it in range(2000):
        for r in rigs:
            r.knots = [tuple(special(rng, 3) for _ in range(3)), tuple(special(rng, 3) for _ in range(3))]
        SSL.NATIVE_GROUP = False
        g._hermite(); t0 = [x.copy() for x in g.table] + [g.u0.copy()]
        SSL.NATIVE_GROUP = True
        g._hermite(); t1 = list(g.table) + [g.u0]
        if any(x.tobytes() != y.tobytes() for x, y in zip(t0, t1)):
            nh += 1
    print("hermite mismatches", nh)
    bad += nh
    return bad


def test_bit_identical():
    assert not main([]), "mismatches (see above)"


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
