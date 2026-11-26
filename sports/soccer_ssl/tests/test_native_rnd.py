"""core 0.5.41: bodies/ssl_robot/_ro_sslstep rnd(x, n) == round(x, n) (the same type and the same bits, sign of zero
included) on >= 1M values: uniform and log-uniform floats, random bit patterns (denormals, huge values, inf, nan),
exact and near halves k.5 / 10^n, values next to them (+-1..3 ulp), integers and numpy scalars (the round fallback).
    python3 sports/soccer_ssl/tests/test_native_rnd.py [N]          (default 1,200,000)"""
import math, os, struct, sys
import numpy as np
sys.path.insert(0, os.environ.get("EO_SRV") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from core import natives  # noqa: E402

NS = natives.load("_ro_sslstep", "bodies.ssl_robot")


def key(v):
    if isinstance(v, float):
        return (type(v), "nan" if v != v else v.hex())
    return (type(v), repr(v))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if NS is None:
        return natives.test_missing("_ro_sslstep")
    N = int(argv[0]) if argv else 1_200_000
    rng = np.random.default_rng(11)
    vals = []
    q = N // 6
    vals += rng.uniform(-10, 10, q).tolist()
    vals += (rng.choice([-1, 1], q) * 10.0 ** rng.uniform(-30, 20, q)).tolist()
    bits = rng.integers(0, 2 ** 63, q, dtype=np.int64)
    vals += [struct.unpack("<d", struct.pack("<q", int(b) * (1 if i % 2 else -1)))[0] for i, b in enumerate(bits)]
    vals += [x * 2.0 ** -1060 for x in rng.uniform(-4, 4, q // 4).tolist()]      # subnormals
    ns_ = rng.integers(0, 9, q)
    ks = rng.integers(-10 ** 7, 10 ** 7, q)
    halves = [(int(k) + 0.5) / 10.0 ** int(n) for k, n in zip(ks, ns_)]
    vals += halves
    for h in halves[: q // 2]:
        for d in (1, 2, 3):
            vals += [math.nextafter(h, math.inf) if d == 1 else h + d * math.ulp(h), h - d * math.ulp(h)]
    vals += [0.0, -0.0, math.inf, -math.inf, math.nan, 5e-324, -5e-324, 1e308, -1e308, 0.5, 1.5, 2.5, -0.5, 0.05,
             0.15, 0.25, 0.35, 1.005, 2.675, 1e15 + 0.5, 2.0 ** 50, 2.0 ** 50 + 0.5, 2.0 ** 52 + 1]
    bad = fast = 0
    for i, x in enumerate(vals):
        for n in (0, 1, 2, 3, 4, 5, 6, 8, 12, 15, 22, 23, -1):
            if i % 4 and n not in (3, 4, 5):
                continue
            try:
                a = round(x, n)
            except Exception as exc:  # noqa: BLE001
                a = ("exc", type(exc))
            try:
                b = NS.rnd(x, n)
            except Exception as exc:  # noqa: BLE001
                b = ("exc", type(exc))
            if (key(a) if not isinstance(a, tuple) else a) != (key(b) if not isinstance(b, tuple) else b):
                bad += 1
                if bad < 10:
                    print("MISMATCH", repr(x), n, repr(a), repr(b))
            fast += 1
    for x in [np.float64(1.2345), np.float32(2.5), 7, -3, True]:
        for n in (0, 2, 4):
            if key(round(x, n)) != key(NS.rnd(x, n)):
                bad += 1
                print("MISMATCH (type)", repr(x), n)
    print(f"values {len(vals)} comparisons {fast} mismatches {bad}")
    return bad


def test_bit_identical():
    assert not main([]), "mismatches (see above)"


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
