"""Unit tests of the preparation give-back (core 0.5.34, Chi 11-05 option C; core/phases.py, core/metering/
model_access.py): the model access a seat lost in the preparation moves that seat's own preparation deadline later,
up to the cap; the other seat's deadline does not move; the wall cap moves with the largest give-back; a seat whose own
deadline passed while another is inside its give-back is out of time. Both protocols. Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_giveback.py
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_core as tc  # noqa: E402  (sets READY_TIMEOUT_S=1.5, START_TIMEOUT_S=5, BARRIER_LEAD_S=0.05)
from test_d2d3 import env, rows, until  # noqa: E402

from core import taskspec  # noqa: E402
from core.metering import model_access  # noqa: E402

PREP = 2.0


def outage(svc, seat, start, seconds):
    """A failed model call at t0 + start and the seat's next call `seconds` later, in its gateway log (written at
    once: until the seat's next call the lost time grows with the clock)."""
    t0 = float(svc.t0_epoch)
    recs = [{"model_call": True, "seq": 1, "t0": t0 + start, "t1": t0 + start + 0.05, "status": 503,
             "completed": False},
            {"model_call": True, "seq": 2, "t0": t0 + start + seconds, "t1": t0 + start + seconds + 0.05,
             "status": 200, "completed": True}]
    with open(svc.data / f"think_calls_{seat}.jsonl", "a") as f:
        f.write("".join(json.dumps(r) + "\n" for r in recs))


def make(turn=False, cap=3.0):
    svc, post = (tc.turn_service if turn else tc.service)(["A", "B"], **({} if turn else {"fmt": "duel"}))
    with svc.cond:
        svc.giveback_cap_s = cap               # the TaskSpec's prep_giveback_max_s (see test_taskspec_reads_the_cap)
    return svc, post


def test_taskspec_reads_the_cap():
    ts = taskspec.load({})
    assert ts.prep_giveback_max_s() == 0.0                                 # no file: off
    tol = {"integrity": {"tolerance": {"model_access_lost": {"min_s": 300, "match_fraction": 0.05,
                                                             "prep_giveback_max_s": 600}}}}
    assert dataclasses.replace(ts, data=tol).prep_giveback_max_s() == 600.0
    tol["integrity"]["tolerance"]["model_access_lost"].pop("prep_giveback_max_s")
    assert dataclasses.replace(ts, data=tol).prep_giveback_max_s() == 0.0


def test_live_arithmetic():
    recs = [{"model_call": True, "t0": 10, "t1": 210, "status": 200, "completed": False},     # abandoned stream
            {"model_call": True, "t0": 160, "t1": 310, "status": 503, "completed": False},     # the retry fails
            {"model_call": True, "t0": 320, "t1": 330, "status": 200, "completed": True},
            {"model_call": True, "t0": 400, "t1": 401, "status": 400, "completed": False},     # the agent's own
            {"model_call": True, "t0": 450, "t1": 451, "status": 200, "completed": True}]
    spans = model_access.lost_spans(recs)
    assert spans == [(10, 320)], spans
    assert model_access.within(spans, 100, 1000) == 220


def test_prep_outage_extends_only_that_seats_deadline():
    """B starts at once; A lost 1.5 s in the preparation: A's own deadline is 3.5 s, B's stays 2.0 s; A starts at
    2.8 s and the match is played."""
    with env(PREPARE_TIMEOUT_S=PREP):
        svc, post = make()
        post["start"]("B", {})
        until(lambda: time.monotonic() - svc.t0 > 1.7, 4)
        outage(svc, "A", 0.1, 1.5)                                       # written when the next call came
        until(lambda: svc.giveback["A"] > 0, 4)
        assert svc.giveback == {"A": 1.5, "B": 0.0}, svc.giveback
        until(lambda: time.monotonic() - svc.t0 > 2.4, 4)
        assert svc.phase == "prepare"                                    # the common deadline passed: A still in
        da = svc.status("A")[1]["deadlines"]
        db = svc.status("B")[1]["deadlines"]
        assert da["prepare_given_back_s"] == 1.5 and 0.5 < da["prepare_left_s"] <= 1.2, da
        assert db["prepare_left_s"] == 0.0 and "prepare_given_back_s" not in db, db
        until(lambda: time.monotonic() - svc.t0 > 2.8, 4)
        assert post["start"]("A", {})[0] == 200
        until(lambda: svc.match_t0 is not None, 3)
        fin = tc.finish(svc)
    assert fin["reason"] != "no_show", fin["reason"]
    gb = fin["prep_giveback"]
    assert gb["frozen"] and gb["cap_s"] == 3.0 and gb["extension_s"] == 1.5, gb
    assert gb["seats"]["A"] == {"given_s": 1.5, "lost_s": 1.5} and gb["seats"]["B"]["given_s"] == 0.0, gb
    assert any(r["ev"] == "prep_giveback" and r["seat"] == "A" and r["given_s"] == 1.5 for r in rows(svc))


def test_the_other_seat_is_out_of_time_and_loses_when_the_last_one_starts():
    """Neither starts by 2.0 s; A has 1.5 s back, B none: B is out of time (its late start refused), A starts at
    2.6 s, and at once B loses (no_show) and A wins."""
    with env(PREPARE_TIMEOUT_S=PREP):
        svc, post = make()
        until(lambda: time.monotonic() - svc.t0 > 1.7, 4)
        outage(svc, "A", 0.1, 1.5)
        until(lambda: time.monotonic() - svc.t0 > 2.3, 4)
        code, out = post["start"]("B", {})
        assert code == 409 and out["code"] == "prepare_deadline_passed", (code, out)
        assert svc.phase == "prepare"
        until(lambda: time.monotonic() - svc.t0 > 2.6, 4)
        post["start"]("A", {})
        until(lambda: svc.phase == "over", 2)
        assert time.monotonic() - svc.t0 < 3.3                           # decided at A's start, not at 3.5 s
        fin = tc.finish(svc)
    tc.check_no_show(svc, fin, absent="B", winner="A")
    assert fin["prep_giveback"]["expired"] == ["B"], fin["prep_giveback"]


def test_a_seat_that_never_starts_loses_at_its_own_deadline():
    with env(PREPARE_TIMEOUT_S=PREP):
        svc, post = make()
        post["start"]("B", {})
        until(lambda: time.monotonic() - svc.t0 > 1.7, 4)
        outage(svc, "A", 0.1, 1.5)
        until(lambda: svc.phase == "over", 6)
        took = time.monotonic() - svc.t0
        assert 3.4 < took < 4.3, took                                    # 2.0 + 1.5, not 2.0
        fin = tc.finish(svc)
    tc.check_no_show(svc, fin, absent="A", winner="B")
    assert any(r["ev"] == "prepare_expired" and r["seat"] == "A" for r in rows(svc))


def test_both_seats_out_and_the_cap():
    """A loses access from 0.1 s on (still out: capped at 3 s), B 1 s: B's own deadline 3.0 s, A's 5.0 s; nobody
    starts: B is out of time at 3.0 s, A at 5.0 s, and the match does not count (nobody started)."""
    with env(PREPARE_TIMEOUT_S=PREP):
        svc, post = make()
        outage(svc, "A", 0.1, 8.0)
        outage(svc, "B", 0.2, 1.0)
        until(lambda: time.monotonic() - svc.t0 > 2.5, 4)
        with svc.cond:
            svc.poll_giveback(force=True)
            assert 2.3 <= svc.giveback["A"] <= 2.7 and svc.giveback["B"] == 1.0, svc.giveback   # A's still grows
        until(lambda: svc.phase == "over", 6)
        took = time.monotonic() - svc.t0
        assert 4.9 < took < 5.8, took
        assert svc.giveback == {"A": 3.0, "B": 1.0} and svc.prep_lost["A"] > 4.5, (svc.giveback, svc.prep_lost)
        fin = tc.finish(svc)
    assert fin["reason"] == "incomplete" and not fin["valid_trial"], fin["reason"]
    assert fin["prep_giveback"]["expired"] == ["A", "B"] and fin["prep_giveback"]["extension_s"] == 3.0


def test_the_wall_cap_moves_with_the_largest_give_back():
    with env(PREPARE_TIMEOUT_S=30, RO_WALL_CAP_S=20):
        svc, post = make()
        with svc.cond:
            base = svc.cap_deadline
        outage(svc, "B", 0.05, 1.2)
        until(lambda: svc.giveback["B"] > 0, 4)
        with svc.cond:
            assert abs(svc.cap_deadline - base - 1.2) < 1e-6, (svc.cap_deadline, base)
            svc.end("collected")
        tc.finish(svc)


def test_off_without_a_cap():
    """No prep_giveback_max_s: the rule before 0.5.34 (no give-back, no final.json key)."""
    with env(PREPARE_TIMEOUT_S=PREP):
        svc, post = make(cap=0.0)
        post["start"]("B", {})
        until(lambda: time.monotonic() - svc.t0 > 1.7, 4)
        outage(svc, "A", 0.1, 1.5)
        until(lambda: svc.phase == "over", 4)
        assert time.monotonic() - svc.t0 < 2.8
        fin = tc.finish(svc)
    tc.check_no_show(svc, fin, absent="A", winner="B")
    assert "prep_giveback" not in fin and svc.giveback == {"A": 0.0, "B": 0.0}


def test_turn_protocol():
    """The same rule in the turn protocol: A's own deadline 3.5 s; B (no give-back) is out of time at 2.0 s; A's
    start at 2.6 s decides it."""
    with env(PREPARE_TIMEOUT_S=PREP):
        svc, post = make(turn=True)
        until(lambda: time.monotonic() - svc.t0 > 1.7, 4)
        outage(svc, "A", 0.1, 1.5)
        until(lambda: time.monotonic() - svc.t0 > 2.6, 4)
        assert svc.phase == "prepare"
        d = svc.status("A")[1]["deadlines"]
        assert d["prepare_given_back_s"] == 1.5 and d["prepare_left_s"] > 0.3, d
        assert post["start"]("B", {})[0] == 409
        assert post["start"]("A", {})[0] == 200
        until(lambda: svc.phase == "over", 3)
        fin = tc.finish(svc)
    tc.check_no_show(svc, fin, absent="B", winner="A")
    with env(PREPARE_TIMEOUT_S=PREP):                                  # both start inside their time: play
        svc, post = make(turn=True)
        post["start"]("B", {})
        until(lambda: time.monotonic() - svc.t0 > 1.7, 4)
        outage(svc, "A", 0.1, 1.5)
        until(lambda: time.monotonic() - svc.t0 > 2.6, 4)
        assert svc.phase == "prepare"
        post["start"]("A", {})
        until(lambda: svc.phase == "play", 2)
        assert svc.giveback_frozen and svc.giveback["A"] == 1.5
        with svc.cond:
            svc.end("collected")
        tc.finish(svc)


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for name, f in tests:
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)")
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
