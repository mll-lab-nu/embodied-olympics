"""Status without the lock (core/turn.py, our branch): while a call holds the lock (an action played under it), a
status gets the seat's own newest snapshot with stale_s instead of waiting; per seat; a short hold (the watchdog) and
a free lock give the live status; before a seat's first reply it waits as before. Standard library + numpy:

    PYTHONPATH=. python3 core/tests/test_turn_status.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import turn as turn_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from core.turn import TurnService  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parent / "fixture_turn" / "plugin.py")
SPORT = load_plugin(PLUGIN)
HOLD_S = 3.0


def service():
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture_turn", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    svc = TurnService(SPORT, PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    return svc, svc.routes(True), svc.routes(False)


def timed(fn, *a):
    t = time.monotonic()
    out = fn(*a)
    return out, time.monotonic() - t


def test_status_during_a_long_action():
    svc, post, get = service()
    for s in ("A", "B"):
        assert post["start"](s, {})[0] == 200
    (code, live), dt = timed(get["status"], "A", {})
    assert code == 200 and "stale_s" not in live and live["state"]["your_turn"], live
    for _ in range(20):                                    # the watchdog's short holds never give a stale reply
        assert "stale_s" not in get["status"]("B", {})[1]
        time.sleep(0.05)
    slow = svc.m.apply

    def apply(seat, cmd):                                  # A's action takes HOLD_S under the lock
        time.sleep(HOLD_S)
        return slow(seat, cmd)
    svc.m.apply = apply
    th = threading.Thread(target=post["act"], args=("A", {"v": 0.5}), daemon=True)
    th.start()
    time.sleep(0.3)
    (code, a), dt = timed(get["status"], "A", {})
    assert code == 200 and dt < turn_mod.STATUS_WAIT_S + 0.5, dt
    assert a["stale_s"] >= 0.3 and a["your_action_in_flight"] and "as of then" in a["stale"], a
    assert a["state"]["seat"] == "A" and a["state"]["turn"] == "you", a["state"]   # A's view before its action
    assert set(a["deadlines"]) == set(live["deadlines"]), (a["deadlines"], live["deadlines"])
    (code, b), dt = timed(get["status"], "B", {})
    assert code == 200 and dt < turn_mod.STATUS_WAIT_S + 0.5 and "your_action_in_flight" not in b, b
    assert b["state"]["seat"] == "B" and b["state"]["turn"] == "opponent", b["state"]   # B's own view
    th.join(HOLD_S + 5)
    code, after = get["status"]("A", {})
    assert code == 200 and "stale_s" not in after and after["state"]["turn"] == "review", after["state"]
    svc.m.apply = slow


def test_first_status_waits_without_a_snapshot():
    svc, post, get = service()
    got = threading.Event()

    def hold():
        with svc.cond:
            got.set()
            time.sleep(2.0)
    threading.Thread(target=hold, daemon=True).start()
    got.wait(5)
    (code, out), dt = timed(get["status"], "A", {})       # A never had a reply: it waits for the lock as before
    assert code == 200 and "stale_s" not in out and dt > 1.5, (dt, out)


def main() -> int:
    for t in (test_status_during_a_long_action, test_first_status_waits_without_a_snapshot):
        t()
        print("ok", t.__name__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
