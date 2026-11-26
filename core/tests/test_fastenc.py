"""core 0.5.41: the native reply encoder (core/_fastenc, core/fastenc.py) gives exactly the bytes of the Python path
(seeds.scrub, then http.encode_reply) for hidden-seed and dev-seed replies; it hands back what it cannot do.
Skipped where the native module is not built. Also: python3 core/tests/test_fastenc.py [N]"""
import enum
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import fastenc, seeds  # noqa: E402
from core.http import JsonRaw  # noqa: E402

try:
    import pytest  # noqa: F401
except ImportError:                     # run as a script
    pytest = None

SEED, SALT = 424242, "native-test-salt"
HIDDEN = {"seed": SEED, "salt": SALT, "world": seeds.world_seed("a-sport", SEED, SALT)}


class Colour(enum.IntEnum):
    BLUE = 1
    SEEDY = 424242


def joined(pieces) -> bytes:
    return b"".join(bytes(p) for p in pieces)


def both(value, hidden):
    ref = joined(fastenc.py_encode(value, hidden))
    ints, strs = fastenc._hidden_args(hidden)
    got = joined(fastenc._native.encode(value, ints, strs, fastenc.KEEP, JsonRaw))
    return ref, got


def leaves(rng, hidden):
    w = hidden["world"]
    pool = [None, True, False, 0, -1, 7, 2 ** 70, -2 ** 64, SEED, w, float(SEED), float(w), 1.5, -0.0, 1e-7, 1e16,
            123456.789, 1 / 3, math.inf, -math.inf, math.nan, 5e-324, 1.7976931348623157e308,
            "", "plain", str(SEED), str(w), SALT, "quote\" back\\ nl\n tab\t ctl\x01 del\x7f", "é ü", "\u4e2d\u6587",
            "emoji \U0001F600", "\ud800x" if False else "x", Colour.BLUE, Colour.SEEDY]
    try:
        import numpy as np
        pool += [np.float64(SEED), np.float64(2.5), np.float32(0.1), np.int64(3), np.int64(SEED), np.bool_(True)]
    except ImportError:
        pass
    return rng.choice(pool)


KEYS = ["a", "seed", "world_seed", "seedling", "step", "k", "t_sim", "steps", "x", "vision", "naïve", "",
        "_seed", 5, 1.5, True, None, False]


def tree(rng, hidden, depth=0):
    r = rng.random()
    if depth > 5 or r < .35:
        return leaves(rng, hidden)
    if r < .65:
        return {rng.choice(KEYS): tree(rng, hidden, depth + 1) for _ in range(rng.randrange(0, 6))}
    seq = [tree(rng, hidden, depth + 1) for _ in range(rng.randrange(0, 6))]
    return tuple(seq) if rng.random() < .2 else seq


def test_random_trees(n=3000):
    if fastenc._native is None:
        return skip()
    rng = random.Random(11)
    for i in range(n):
        v = tree(rng, HIDDEN)
        for hidden in (HIDDEN, None, {"seed": SEED, "salt": "", "world": None}):
            ref, got = both(v, hidden)
            assert ref == got, (i, hidden, ref[:300], got[:300])


def test_floats(n=200000):
    """the float fast path (rounded decimals) and the general path against float.__repr__ / json"""
    if fastenc._native is None:
        return skip()
    import struct
    rng = random.Random(5)
    xs = []
    for i in range(n):
        r = rng.random()
        mag = 10 ** rng.randint(-6, 17)
        if r < .5:
            x = round(rng.uniform(-1, 1) * mag, rng.randint(0, 10))
        elif r < .8:
            x = rng.uniform(-1, 1) * mag
        elif r < .9:
            x = struct.unpack("d", struct.pack("Q", rng.getrandbits(64)))[0]
        else:
            x = rng.choice([1e-3, 1e15, 1e16, 9.999999999999999e14, 0.001, 0.0009999999999999998, 1e-4, 2 ** 50,
                            2 ** 53, 0.1 + 0.2, 1 / 3, 5e-324, -0.0, 0.0, 1e22, 123456789012345.6])
        xs.append(x)
    ref = json.dumps(xs, default=float).encode()
    got = joined(fastenc._native.encode(xs, (), (), fastenc.KEEP, JsonRaw))
    if ref != got:
        a, b = json.loads(ref), json.loads(got)
        bad = [(x, json.dumps(x), joined(fastenc._native.encode(x, (), (), fastenc.KEEP, JsonRaw)))
               for x in xs if json.dumps(x).encode() != joined(fastenc._native.encode(x, (), (), fastenc.KEEP, JsonRaw))]
        raise AssertionError(bad[:10])


def test_json_raw():
    if fastenc._native is None:
        return skip()
    raw = JsonRaw(b"iVBORw0KGgo=" * 100)
    for v in ({"now": {"x": 1}, "observation": {"image_png_b64": raw, "seed": 3}},
              {"a": {"b": {"c": {"d": raw}}}}, {"seed": raw}, {"step": {"seed": SEED, "img": raw}}):
        for hidden in (HIDDEN, None):
            ref, got = both(v, hidden)
            assert ref == got
    for v in ({"a": [raw]}, {"a": {"b": {"c": {"d": {"e": raw}}}}}):      # places encode_reply does not splice
        try:
            fastenc._native.encode(v, (), (), fastenc.KEEP, JsonRaw)
            raise AssertionError("expected Fallback")
        except fastenc._native.Fallback:
            pass
        try:
            ref = joined(fastenc.py_encode(v))
        except (TypeError, ValueError):
            ref = None
        try:
            got = joined(fastenc.encode(v))
        except (TypeError, ValueError):
            got = None
        assert ref == got


def test_fallbacks_match():
    if fastenc._native is None:
        return skip()
    from collections import OrderedDict

    class L(list):
        pass
    for v in (OrderedDict(a=1, seed=2), L([1, SEED]), {"x": object()}, {"x": [1, {2, 3}]}, {(1, 2): 3}):
        for hidden in (HIDDEN, None):
            try:
                ref = joined(fastenc.py_encode(v, hidden))
            except (TypeError, ValueError) as e:
                ref = type(e)
            try:
                got = joined(fastenc.encode(v, hidden))
            except (TypeError, ValueError) as e:
                got = type(e)
            assert ref == got, (v, ref, got)
    deep = cur = {}
    for _ in range(300):
        cur["a"] = {}
        cur = cur["a"]
    assert joined(fastenc.encode(deep, HIDDEN)) == joined(fastenc.py_encode(deep, HIDDEN))


def test_scrub_hides():
    if fastenc._native is None:
        return skip()
    v = {"seed": 1, "world_seed": "x", "a": [SEED, float(SEED), str(SEED), SALT, HIDDEN["world"]],
         "step": SEED, "k": {"seed": SEED}}
    out = json.loads(joined(fastenc.encode(v, HIDDEN)))
    assert out == {"seed": -1, "world_seed": -1, "a": [-1, -1.0, "-1", "-1", -1], "step": SEED, "k": {"seed": SEED}}


def skip():
    from core import natives
    natives.test_missing("_ro_fastenc")
    if pytest is not None:
        import pytest as _p
        _p.skip("_ro_fastenc not built")


if __name__ == "__main__":
    print("native:", fastenc.NATIVE)
    test_random_trees(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
    test_floats()
    test_json_raw()
    test_fallbacks_match()
    test_scrub_hides()
    print("ok", fastenc.STATS)
