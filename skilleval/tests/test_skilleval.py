"""Unit tests of skilleval/ on a synthetic sport (skilleval/tests/fixture). Standard library only
(python >= 3.11):

    python3 skilleval/tests/test_skilleval.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.sport import Refused, check_command  # noqa: E402
from skilleval.evaluate import Harness  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixture"


def test_contract_enum_field():
    """An enum field in the core's format validates a request as the core's check_command does, and describe() and
    the act schema made from the contract carry it."""
    c = Harness(FIXTURE, "platform", None).contracts["swing"]
    arm = {"type": "enum", "values": ["left", "right", "both"]}
    assert c.describe()["request"]["arm"] == arm and c.request_schema()["swing"]["arm"] == arm
    for v in ("left", "right", "both", "up", "", ["left"], None, 1):
        why = c.valid_request({"arm": v, "t": 0.5})
        try:
            check_command(c.request_schema(), {"type": "swing", "arm": v, "t": 0.5})
            core_ok = True
        except Refused:
            core_ok = False
        assert (why is None) == core_ok == (v in arm["values"]), (v, why)
        assert why in (None, "arm must be one of ['left', 'right', 'both']"), why


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except Exception:  # noqa: BLE001
            bad += 1
            print("FAIL", n)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
