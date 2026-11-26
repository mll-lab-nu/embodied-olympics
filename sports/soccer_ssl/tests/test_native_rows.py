"""core 0.5.41: bodies/servo.py _step_rows in C (bodies/ssl_robot/rows.py, _ro_sslstep step_rows) gives numpy's floats
bit for bit and leaves every generator in the same state, on random states of the SSL robot's base generator
(RatePlanarBase at body.toml's limits, also lowered speeds) with exact zeros, rest, limits and large errors mixed in.
    python3 sports/soccer_ssl/tests/test_native_rows.py [ROWS]     (default 300000 rows; in the sim image, /srv = the package)"""
import copy, math, os, sys
import numpy as np
sys.path.insert(0, os.environ.get("EO_SRV") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import bodies.servo as SV
from bodies.ssl_robot import body as SSL
from bodies.ssl_robot import rows as ROWS


def gen_bases(rng, n, lim):
    out = []
    for i in range(n):
        b = SSL.RatePlanarBase(lim, 0.01)
        k = rng.integers(8)
        b.p = rng.normal(0, 3, 2) if k else np.zeros(2)
        b.yaw = float(rng.normal(0, 3)) if k != 1 else 0.0
        sc = [0.0, 1e-7, 0.5, 2.0, 4.0][rng.integers(5)]
        b.v = rng.normal(0, sc, 2) if rng.random() > 0.15 else np.zeros(2)
        b.a = rng.normal(0, [0.0, 1e-6, 1.0, 4.0, 8.0][rng.integers(5)], 2) if rng.random() > 0.2 else np.zeros(2)
        b.w = float(rng.normal(0, [0, 0.1, 3, 10][rng.integers(4)])) if rng.random() > 0.2 else 0.0
        b.wd = float(rng.normal(0, [0, 1, 30][rng.integers(3)])) if rng.random() > 0.2 else 0.0
        if rng.random() < 0.05:                       # a speed at the guarded limit along a random direction
            d = rng.normal(size=2); b.v = d / np.linalg.norm(d) * float(lim.speed) * rng.uniform(0.95, 1.01)
        out.append(b)
    return out


def gen_ref(rng, bases):
    n = len(bases)
    r = np.empty((n, 3)); rd = np.zeros((n, 3))
    for i, b in enumerate(bases):
        k = rng.integers(6)
        if k == 0:                                    # exactly on the goal
            r[i] = (b.p[0], b.p[1], b.yaw)
        elif k == 1:                                  # near
            r[i] = (b.p[0] + rng.normal(0, 1e-4), b.p[1] + rng.normal(0, 1e-4), b.yaw + rng.normal(0, 1e-4))
        else:
            r[i] = (b.p[0] + rng.normal(0, [0.05, 1, 5, 10][rng.integers(4)]),
                    b.p[1] + rng.normal(0, [0.05, 1, 5][rng.integers(3)]), b.yaw + rng.normal(0, 2))
        if rng.random() < 0.3:
            rd[i] = rng.normal(0, [0.1, 1, 3][rng.integers(3)], 3)
    return r, rd


def state(bs):
    return [(np.asarray(b.p).tobytes(), np.asarray(b.v).tobytes(), np.asarray(b.a).tobytes(), float(b.yaw).hex(),
             float(b.w).hex(), float(b.wd).hex(), type(b.yaw), type(b.p)) for b in bs]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rows = int(argv[0]) if argv else 300000
    if ROWS._NROWS is None:
        from core import natives
        return natives.test_missing("_ro_sslstep")
    rng = np.random.default_rng(20261126)
    full = SV.BaseLimits.of(SSL.load_decl()["limits"]["base"])
    import dataclasses
    done = bad = 0
    while done < rows:
        lim = full if rng.random() < 0.7 else dataclasses.replace(full, speed=float(rng.uniform(0.2, float(full.speed))))
        n = int(rng.integers(2, 31))
        A = gen_bases(rng, n, lim)
        B = copy.deepcopy(A)
        r, rd = gen_ref(rng, A)
        steps = int(rng.integers(1, 4))               # a few steps in a row: the state the generator leaves matters
        for _ in range(steps):
            o1 = SV._step_rows(A, r, rd)                 # bodies/servo.py's numpy rows
            o2 = ROWS._step_rows_native(B, r, rd)        # the C kernel (bodies/ssl_robot/rows.py)
            same = all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(o1, o2)) and state(A) == state(B)
            if not same:
                bad += 1
                if bad <= 5:
                    for x, y, nm in zip(o1, o2, "Q QD QDD".split()):
                        dif = np.nonzero(np.asarray(x) != np.asarray(y))
                        if len(dif[0]):
                            print("DIFF", nm, dif, np.asarray(x)[dif][:4], np.asarray(y)[dif][:4])
            done += n
    print(f"rows {done} mismatching steps {bad}")
    return bad


def test_bit_identical():
    assert not main([]), "mismatches (see above)"


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
