"""core 0.5.11 (LATEACT 11-01): check_body and check_action check a list of plain numbers in one pass; on random act
bodies they accept, refuse (with the same text) or fail exactly as the item-by-item checks of core 0.5.10 did."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import sport as CS  # noqa: E402
from core.sport import BODY_MAX_ABS, BODY_MAX_DEPTH, BODY_MAX_ITEMS, BODY_MAX_STR, Refused, _lens  # noqa: E402


# ------------------------------------------------------------------ core 0.5.10's checks, verbatim (the reference)
def _old_check_body(value, depth: int = 1) -> None:
    if depth > BODY_MAX_DEPTH:
        raise Refused(f"the request is nested deeper than {BODY_MAX_DEPTH} levels")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        if len(value) > BODY_MAX_STR:
            raise Refused(f"strings are limited to {BODY_MAX_STR} characters")
        return
    if isinstance(value, int):
        if value.bit_length() > 60 or abs(value) > BODY_MAX_ABS:
            raise Refused(f"numbers are limited to +-{BODY_MAX_ABS:g}")
        return
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value) > BODY_MAX_ABS:
            raise Refused(f"numbers must be finite and within +-{BODY_MAX_ABS:g}")
        return
    if isinstance(value, (list, dict)):
        if len(value) > BODY_MAX_ITEMS:
            raise Refused(f"lists and objects are limited to {BODY_MAX_ITEMS} items")
        for k in value if isinstance(value, dict) else ():
            if not isinstance(k, str) or len(k) > BODY_MAX_STR:
                raise Refused("object keys must be strings")
        for x in value.values() if isinstance(value, dict) else value:
            _old_check_body(x, depth + 1)
        return
    raise Refused("unsupported JSON value")


def _old_is_num(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float))


def _old_check_field(kind, name, f, v) -> None:
    t, where = f.get("type", "number"), f"{kind}.{name}"
    if t == "vector":
        lens = _lens(f.get("len"))
        if not isinstance(v, list) or (lens and len(v) not in lens) or not all(_old_is_num(x) for x in v):
            raise Refused(f"{where} must be a list of {f.get('len', 'some')} numbers")
    elif t == "rows":
        lens, top = _lens(f.get("len")), f.get("max_rows")
        if not isinstance(v, list) or (isinstance(top, int) and len(v) > top) or not all(
                isinstance(r, list) and (not lens or len(r) in lens) and all(_old_is_num(x) for x in r) for r in v):
            raise Refused(f"{where} must be a list of rows of {f.get('len', 'some')} numbers"
                          + (f", at most {top} rows" if isinstance(top, int) else ""))
    else:
        CS._check_field(kind, name, f, v)


class _F(float):
    """a float subclass (an in-process player's NumPy float behaves like this)"""


def _odd(rng):
    return rng.choice([float("nan"), float("inf"), -float("inf"), 1e16, -2e15, BODY_MAX_ABS, -BODY_MAX_ABS, 1e15 + 1,
                       True, False, None, "x", "", 3, -7, 2 ** 61, 10 ** 20, 0, _F(0.5), [], {}, [1.0, 2.0],
                       {"a": 1.0}, "y" * (BODY_MAX_STR + 1)])


def _row(rng, n, bad):
    return [(_odd(rng) if bad and rng.random() < 0.05 else rng.uniform(-3.3, 3.3)) for _ in range(n)]


def _body(rng):
    bad = rng.random() < 0.5
    u = rng.random()
    if u < 0.45:
        return {"type": "traj", "k0": rng.randint(0, 9), "entity": "1",
                "q": [_row(rng, 23, bad) for _ in range(rng.choice((1, 4, 16, 50)))]}
    if u < 0.8:
        return {"type": "joints", "entity": "2", "q": _row(rng, rng.choice((22, 23, 24)), bad)}
    deep = x = []
    for _ in range(rng.randint(5, 12)):             # nesting near the depth limit
        y = [rng.uniform(-1, 1) for _ in range(3)] if rng.random() < 0.7 else _row(rng, 3, True)
        x.append(y)
        x = y if rng.random() < 0.6 else x
    return {"type": "traj", "q": deep}


def _outcome(f, *a):
    try:
        f(*a)
        return ("ok",)
    except Exception as exc:  # noqa: BLE001
        return (type(exc).__name__, str(exc))


SCHEMA = {"joints": {"q": {"type": "vector", "len": 23}}, "traj": {"q": {"type": "rows", "len": 23, "max_rows": 50}}}


def test_number_lists_checked_in_one_pass_as_before():
    rng = random.Random(511)
    for n in range(30000):
        b = _body(rng)
        assert _outcome(CS.check_body, b) == _outcome(_old_check_body, b), (n, b)
        kind = b["type"]
        f = SCHEMA[kind]["q"]
        assert _outcome(CS._check_field, kind, "q", f, b["q"]) == _outcome(_old_check_field, kind, "q", f, b["q"]), (n, b)
    for lst in ([], [1.0] * BODY_MAX_ITEMS, [1.0] * (BODY_MAX_ITEMS + 1), [_F(1.0)], [1.0, True], [1, 2.0]):
        assert _outcome(CS.check_body, lst) == _outcome(_old_check_body, lst)
        assert CS._all_num(lst) == all(_old_is_num(x) for x in lst)
    deep = [1.5]
    for _ in range(BODY_MAX_DEPTH - 1):
        deep = [deep]
    for d in (1, BODY_MAX_DEPTH - 1, BODY_MAX_DEPTH, BODY_MAX_DEPTH + 1):   # a float row right at the depth limit
        assert _outcome(CS.check_body, [2.0, 3.0], d) == _outcome(_old_check_body, [2.0, 3.0], d), d
    assert _outcome(CS.check_body, deep) == _outcome(_old_check_body, deep)


def main():
    test_number_lists_checked_in_one_pass_as_before()
    print("ok   test_number_lists_checked_in_one_pass_as_before")
    return 0


if __name__ == "__main__":
    sys.exit(main())
