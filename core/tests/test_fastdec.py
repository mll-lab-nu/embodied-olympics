"""core 0.5.41: the native reply reader (core/_ro_fastdec, core/client.py reply_loads) gives exactly json.loads's objects
(same types, same float bits, same key order) or hands the text back to json. Skipped where it is not built.
Also: python3 core/tests/test_fastdec.py [N]"""
import json
import math
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import client  # noqa: E402

from core import natives  # noqa: E402

D = natives.load("_ro_fastdec", "core")


def same(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return struct.pack("<d", a) == struct.pack("<d", b) or (math.isnan(a) and math.isnan(b))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def check(text: bytes):
    try:
        ref = json.loads(text)
    except ValueError as e:
        ref = e
    try:
        got = D.loads(text)
    except D.Fallback:
        got = None
    if got is None:                     # handed back: reply_loads gives json's answer
        return
    assert not isinstance(ref, Exception), (text[:200], "native accepted what json refuses")
    assert same(ref, got), (text[:300],)


def numbers(rng):
    r = rng.random()
    if r < .3:
        return repr(round(rng.uniform(-1, 1) * 10 ** rng.randint(-8, 18), rng.randint(0, 12)))
    if r < .5:
        return repr(struct.unpack("d", struct.pack("Q", rng.getrandbits(64)))[0])
    if r < .7:
        mant = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 25)))
        frac = "".join(rng.choice("0123456789") for _ in range(rng.randint(0, 25)))
        exp = rng.choice(["", "e5", "E-7", "e+22", "e-22", "e23", "e-400", "e400", "e-0", "E+00"])
        mant = mant.lstrip("0") or "0"
        return rng.choice(["", "-"]) + mant + ("." + frac if frac else "") + exp
    if r < .85:
        return str(rng.randint(-10 ** rng.randint(1, 40), 10 ** rng.randint(1, 40)))
    return rng.choice(["0", "-0", "0.0", "-0.0", "1e22", "1e23", "9007199254740993", "9007199254740993.0",
                       "123456789012345.6", "1234567890123456.7", "0.1", "5e-324", "1.7976931348623157e308",
                       "NaN", "Infinity", "-Infinity", "1E400", "2.2250738585072014e-308", "4.9406564584124654e-324"])


def test_numbers(n=200000):
    if D is None:
        return natives.test_missing("_ro_fastdec")
    rng = random.Random(3)
    texts = [numbers(rng) for _ in range(n)]
    for t in texts:
        check(t.encode())
    check(("[" + ", ".join(texts[:5000]) + "]").encode())


def test_trees_and_strings(n=3000):
    if D is None:
        return natives.test_missing("_ro_fastdec")
    from core.tests.test_fastenc import tree, HIDDEN
    rng = random.Random(9)
    for i in range(n):
        v = tree(rng, HIDDEN)
        try:
            txt = json.dumps(v, default=float)
        except (TypeError, ValueError):
            continue
        check(txt.encode())
        check(json.dumps(v, default=float, indent=rng.choice([None, 1])).encode())
    for s in ['"a\\u00e9\\ud83d\\ude00\\ud800x\\udc00"', '"\\/\\b\\f\\n\\r\\t\\"\\\\"', '{"a": 1, "a": 2, "b": 3}',
              ' [1 , 2 ]\n', '{"a":{}}', '[]', '{}', '"\x01"', '"\xc3\xa9"', '[1,]', '{"a" 1}', '01', '1.', '.5',
              '1e', '1e+', '-', 'tru', '[1] x', '', '  ', '"abc', '"\\x"', '"\\u12"', '{"k": [1, {"k": "v"}]}']:
        check(s.encode("latin-1"))


def test_reply_loads_falls_back():
    assert client.reply_loads(b'{"a": [1, 2.5]}') == {"a": [1, 2.5]}
    assert client.reply_loads('{"é": 1}'.encode()) == {"é": 1}
    try:
        client.reply_loads(b"[1,]")
        raise AssertionError("expected an error")
    except ValueError:
        pass


if __name__ == "__main__":
    print("native:", D is not None)
    test_numbers(int(sys.argv[1]) if len(sys.argv) > 1 else 200000)
    test_trees_and_strings()
    test_reply_loads_falls_back()
    print("ok")
