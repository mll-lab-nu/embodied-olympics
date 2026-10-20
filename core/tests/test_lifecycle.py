"""The entrant's lifecycle (IMPL-CORE item 4; fw_pattern §7 decision 3; eo-seat/1 9.7): a review window runs out ->
play resumes, nobody loses (WHY / PLAN still recorded, a missing / empty one goes to the diagnostics), every seat due
ready resumes early; POST /<seat>/resign: the side loses (two sides) or retires (more), any seat of a side may do it;
a harness session's end is only an event (per seat, from the Backend's events file, or every seat); the preparation
deadline decides no_show; the wall-clock cap is a platform safety cut-off (void, never the score); the turn
protocol's per-move review never forfeits; reviews come from any process of the seat (the process recorded); the
platform's stop (SIGUSR2) is a platform fault. Realtime and turn fixtures, in process. Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_lifecycle.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_core as tc  # noqa: E402  (READY_TIMEOUT_S=1.5, START_TIMEOUT_S=5, BARRIER_LEAD_S=0.05)

from core import deploys, taskspec  # noqa: E402
from core.episode import read_rows, replay  # noqa: E402
from core.grading import grade  # noqa: E402


def until(pred, timeout=10.0):
    t = time.time()
    while time.time() - t < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.01)
    raise AssertionError("timed out")


class env:
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        for k, v in self.kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        taskspec.reset()

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        taskspec.reset()


def rows(svc):
    return read_rows(svc.data / "episode.jsonl")


def answer(svc, post, seats, stop):
    """Answer the reviews of `seats` at once until `stop`."""
    while not stop.is_set() and svc.phase != "over":
        if svc.phase == "review":
            for s in seats:
                if s in svc.due() and not svc.seats[s].ready:
                    post["ready"](s, {"why": "w", "plan": "p"})
        time.sleep(0.005)


# ---------------------------------------------------------------------------------------------------- reviews
def test_review_window_resumes_and_records_missing_and_empty_reviews():
    svc, post = tc.service(["A", "B"], fmt="duel")
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "review")
    code, out = post["ready"]("A", {"why": "", "plan": "  "})      # empty: accepted, recorded empty
    assert code == 200 and out["waiting_for"] == ["B"], out
    t = time.monotonic()
    until(lambda: svc.phase != "review", 5)                         # B never: the window (1.5 s) resumes the world
    assert 1.2 < time.monotonic() - t < 3.0
    until(lambda: svc.phase == "review", 10)                        # the next unit: both ready -> resumes early
    t = time.monotonic()
    post["ready"]("A", {"why": "w", "plan": "p"})
    post["ready"]("B", {"why": "w2", "plan": "p2"})
    until(lambda: svc.phase != "review", 5)
    assert time.monotonic() - t < 0.8
    stop = threading.Event()
    threading.Thread(target=answer, args=(svc, post, "AB", stop), daemon=True).start()
    fin = tc.finish(svc)
    stop.set()
    assert fin["reason"] == "match_over" and fin["valid_trial"] and fin["forfeiting"] is None, fin
    assert [x["seat"] for x in fin["review_missing"]] == ["B"], fin["review_missing"]
    a, b = fin["seats"]["A"], fin["seats"]["B"]
    assert a["reviews_due"] == 2 and a["reviews_submitted"] == 2 and a["reviews_empty"] == 1, a
    assert b["reviews_due"] == 2 and b["reviews_submitted"] == 1 and b["reviews_missing"] == 1, b
    assert [r.get("empty") for r in fin["reviews"] if r["seat"] == "A"] == [True, None], fin["reviews"]
    spec = svc.spec("A")[1]
    assert "never loses" in spec["ready"]["review_rule"] and "resign" in spec, spec["ready"]


def test_review_from_any_process_of_the_seat_records_the_process():
    """review.source = seat (core 0.4.0 default): a program's review is accepted, its source and process recorded;
    the research variant shell still refuses it."""
    proc = {"pid": 77, "start": 1, "argv": ["python3", "/app/output/bot.py"], "via": "game", "interactive": False}
    prog = deploys.from_headers({"X-RO-Program-Sha": "abcd", "X-RO-Proc": json.dumps(proc)})
    svc, post = tc.service(["A", "B"], fmt="duel")
    assert svc.ts.options["review.source"] == "seat"
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "review")
    deploys.bind(prog)
    try:
        assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 200
    finally:
        deploys.bind(None)
    post["ready"]("B", {"why": "w", "plan": "p"})
    r = [x for x in rows(svc) if x["ev"] == "ready" and x["seat"] == "A" and x["unit"] == 0 and x["why"] == "w"]
    assert r and r[0]["source"] == "program" and r[0]["proc"]["argv"][-1] == "/app/output/bot.py", r
    svc.end("collected")
    tc.finish(svc)
    with env(RO_READY_FROM_SHELL="1"):                              # the research variant
        svc, post = tc.service(["A", "B"], fmt="duel")
    os.environ["PLAYER_MODE_A"] = "model"
    try:
        svc.seats["A"].mode = "model"
        for s in "AB":
            svc.seats[s].meter.mode = "oracle"
            post["start"](s, {})
        until(lambda: svc.phase == "review")
        deploys.bind(prog)
        try:
            assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 403
        finally:
            deploys.bind(None)
    finally:
        os.environ["PLAYER_MODE_A"] = "oracle"
    svc.end("collected")
    tc.finish(svc)


def test_turn_review_window_passes_the_turn_without_a_forfeit():
    with env(READY_TIMEOUT_S=0.6, CLOCK_S=60):
        svc, post = tc.turn_service(["A", "B"])
    for s in "AB":
        post["start"](s, {})
    assert post["act"]("A", {"v": 0.5})[0] == 200                   # A's review is due; A never sends it
    until(lambda: svc.on_turn == "B" and svc.review_due is None, 5)
    assert svc.phase == "play"
    assert post["act"]("B", {"v": 0.5})[0] == 200
    assert post["ready"]("B", {"why": "", "plan": ""})[0] == 200    # empty: accepted, recorded
    svc.end("collected")
    fin = tc.finish(svc)
    assert fin["review_missing"] == [{"seat": "A", "after_action": 1}], fin["review_missing"]
    assert fin["seats"]["A"]["reviews_missing"] == 1 and fin["seats"]["B"]["reviews_empty"] == 1, fin["seats"]
    assert any(r["ev"] == "review_missing" and r["seat"] == "A" for r in rows(svc))


# ---------------------------------------------------------------------------------------------------- resign
def test_resign_two_sides_the_side_loses_and_replays():
    svc, post = tc.service(["A", "B"], fmt="duel")
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "running")
    code, out = post["resign"]("A", {"confirm": True, "reason": "outplayed"})
    assert code == 200 and out == {**out, "accepted": "resign", "side": "A", "effect": "side_loses"}, out
    fin = tc.finish(svc)
    assert fin["reason"] == "resigned" and fin["match_winner"] == "B" and fin["decided_by"] == "forfeit:resigned"
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    rep = replay(tc.SPORT, rows(svc))
    assert rep["winner"] == "B" and rep["state_sha"] == fin["state_sha"]
    r = [x for x in rows(svc) if x["ev"] == "resign"]
    assert r and r[0]["seat"] == "A" and r[0]["reason"] == "outplayed", r
    out = grade({"cfg": fin["cfg"], **fin}, json.loads((svc.data / "replay_check.json").read_text()), {},
                lambda d: {})
    assert out["valid_trial"] == 1 and out["B_won"] == 1 and out["A_won"] == 0, out


def test_resign_rules_before_t0_in_preparation_and_after_the_end():
    with env(RO_T0="barrier", T0_WAIT_S=30):
        svc, post = tc.service(["A", "B"], fmt="duel")
    code, out = post["resign"]("A", {"confirm": True})              # before t0: 409
    assert code == 409 and out["code"] == "before_t0", out
    svc.arrive("A")
    svc.arrive("B")
    until(lambda: svc.t0_open())
    code, out = post["resign"]("B", {"confirm": True})              # in the preparation: the match ends at once
    assert code == 200 and out["effect"] == "side_loses", out
    fin = tc.finish(svc)
    assert fin["reason"] == "resigned" and fin["match_winner"] == "A" and fin["steps"] == 0, fin
    assert post["resign"]("A", {"confirm": True})[0] == 409


def test_resign_team_any_seat_and_multi_sides_retire():
    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    svc, post = tc.service(list(sides), sides)
    for s in sides:
        threading.Thread(target=post["start"], args=(s, {}), daemon=True).start()
    until(lambda: svc.phase == "running")
    code, out = post["resign"]("A2", {"confirm": True})             # any seat of a side resigns for it
    assert code == 200 and out["side"] == "home" and out["effect"] == "side_loses", out
    fin = tc.finish(svc)
    assert fin["reason"] == "resigned" and fin["match_winner"] == "away" and fin["forfeiting"] == "A2", fin
    assert {fin["seat_status"][s]["state"] for s in ("A1", "A2")} == {"retired"}, fin["seat_status"]
    svc, post = tc.turn_service(["A", "B", "C"], fmt="multi")       # turn, three sides: B retires, A and C go on
    for s in "ABC":
        post["start"](s, {})
    code, out = post["resign"]("B", {"confirm": True})
    assert code == 200 and out["effect"] == "side_retires" and svc.phase == "play", out
    assert post["resign"]("B", {"confirm": True})[1]["code"] == "side_retired"
    th = [threading.Thread(target=tc.play_turn, args=(svc, post, x), daemon=True) for x in ("A", "C")]
    for t in th:
        t.start()
    fin = tc.finish(svc)
    assert fin["reason"] == "match_over" and fin["retired"] == ["B"] and fin["ranking"][-1] == "B", fin
    assert fin["side_outcome"]["B"]["result"] == "dnf" and fin["valid_trial"], fin["side_outcome"]


# ---------------------------------------------------------------------------------------------------- sessions
def test_harness_exits_are_events_per_seat_from_the_backend_file():
    from core import serve
    svc, post = tc.service(["A", "B"], fmt="duel")
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "running")
    f = Path(tempfile.mkdtemp(prefix="lc-ev-")) / "session_events.jsonl"
    with env(RO_SESSION_EVENTS=str(f)):
        assert serve.session_events(svc.data) is None                # no file: every session (Harbor's collect)
        f.write_text(json.dumps({"seat": "A", "event": "harness_exit", "code": 0, "at": "2026-10-20T14:00:00Z"})
                     + "\n")
        ev = serve.session_events(svc.data)
        assert ev == [{"seat": "A", "event": "harness_exit", "code": 0, "at": "2026-10-20T14:00:00Z"}], ev
        svc.collect(ev)
        assert svc.phase in ("running", "review") and list(svc.harness_exits) == ["A"]
        with open(f, "a") as fh:
            fh.write(json.dumps({"seat": "B", "event": "harness_exit", "code": 1}) + "\n")
        svc.collect(serve.session_events(svc.data))                 # only the new line is read
    assert sorted(svc.harness_exits) == ["A", "B"] and len(svc.harness_exits["A"]) == 1
    stop = threading.Event()
    threading.Thread(target=answer, args=(svc, post, "AB", stop), daemon=True).start()
    fin = tc.finish(svc)
    stop.set()
    assert fin["reason"] == "match_over" and fin["valid_trial"], fin       # programs play on: a normal end
    assert sorted(fin["harness_exits"]) == ["A", "B"]
    ex = [r for r in rows(svc) if r["ev"] == "harness_exit"]
    assert [(r["seat"], r["code"]) for r in ex] == [("A", 0), ("B", 1)], ex


def test_platform_stop_is_a_platform_fault():
    from core import serve
    svc, post = tc.service(["A", "B"], fmt="duel")
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "running")
    (svc.data / "abort.json").write_text(json.dumps({"reason": "world_lag", "where": "world"}))
    svc.abort(**serve.abort_request(svc.data))
    fin = tc.finish(svc)
    assert fin["reason"] == "aborted" and fin["termination"] == "platform_fault" and not fin["valid_trial"], fin
    assert fin["faults"][0]["class"] == "platform" and fin["faults"][0]["code"] == "world_lag", fin["faults"]
    assert fin["failure_hint"] == {"class": "infrastructure", "reason": "aborted"}


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    bad = 0
    for name, f in tests:
        if only and not any(o in name for o in only):
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed" if not only else f"{bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
