"""The review rule (the lead's decision 10-21, rule 3: a review is written by the model itself; core/reviews.py,
core/sources.py): a model seat's review is accepted only from the agent's own tool call; a program's is refused (403
with the message, a ready_refused row, counted reviews_refused_program) and may be sent again within the window; the
text is not checked; the window still resumes the world at its deadline and a missing review is recorded; final.json
review_counts per seat. Built-in players are never refused; review.source = seat (a research variant) lets a program
send it. Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_review_rules.py
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_core as tc  # noqa: E402  (READY_TIMEOUT_S=1.5, START_TIMEOUT_S=5, BARRIER_LEAD_S=0.05)

from core import deploys, reviews, taskspec  # noqa: E402
from core.episode import read_rows  # noqa: E402


def ident(interactive: bool):
    proc = {"pid": 77 if not interactive else 5, "start": 1, "via": "game", "interactive": interactive,
            "argv": ["python3", "/app/output/bot.py"] if not interactive else ["game", "ready"]}
    return deploys.from_headers({"X-RO-Program-Sha": "abcd", "X-RO-Proc": json.dumps(proc)})


PROGRAM, AGENT = ident(False), ident(True)


def until(pred, timeout=10.0):
    t = time.time()
    while time.time() - t < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.01)
    raise AssertionError("timed out")


def send(post, seat, why, plan, who):
    deploys.bind(who)
    try:
        return post["ready"](seat, {"why": why, "plan": plan})
    finally:
        deploys.bind(None)


def model(svc, *seats):
    """Model seats without metering (as test_lifecycle does)."""
    for s in seats:
        svc.seats[s].mode = "model"
        svc.seats[s].meter.mode = "oracle"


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


def test_unit_and_message():
    assert reviews.unit_noun({"spec": {"rules": "Play stops: after each point the world freezes for the reviews."}},
                             "realtime") == "point"                  # (framework/task/rules.unit_noun's pattern)
    assert reviews.unit_noun({}, "realtime") == "scoring unit" and reviews.unit_noun({}, "turn") == "action"
    assert reviews.program_message("rally") == ("Reviews must be written by you, not by your programs: think about "
                                                "the rally and send `game ready` yourself.")
    assert not hasattr(reviews, "check")                             # the lead 10-21 (#271): no content checks


# ----------------------------------------------------------------------------------------------- realtime
def test_realtime_program_refused_agent_accepted_and_the_counts():
    with env(READY_TIMEOUT_S="4"):
        svc, post = tc.service(["A", "B"], fmt="duel")
    assert svc.ts.options["review.source"] == "shell"
    model(svc, "A", "B")
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "review")
    code, out = send(post, "A", "w", "p", PROGRAM)                      # a program's review: refused
    assert code == 403 and out["code"] == "review_from_program", out
    assert out["error"].startswith("Reviews must be written by you, not by your programs: think about the "), out
    assert svc.phase == "review" and not svc.seats["A"].ready             # it may send again
    assert send(post, "A", "w", "p", AGENT)[0] == 200                    # the agent's own: accepted, any text
    until(lambda: svc.phase != "review", 8)                              # B never: the window resumes, B missing
    until(lambda: svc.phase == "review", 10)
    assert send(post, "A", "w", "p", AGENT)[0] == 200                    # the same text again: accepted
    assert send(post, "B", "", "", AGENT)[0] == 200                      # empty: accepted, recorded empty
    stop = threading.Event()

    def answer():
        while not stop.is_set() and svc.phase != "over":
            if svc.phase == "review":
                for s in "AB":
                    if s in svc.due() and not svc.seats[s].ready:
                        send(post, s, "w", "p", AGENT)
            time.sleep(0.005)
    threading.Thread(target=answer, daemon=True).start()
    fin = tc.finish(svc)
    stop.set()
    assert fin["reason"] == "match_over" and fin["deterministic"], (fin["reason"], fin["errors"])   # (model seats
    # without a metered session: not a valid trial, which this test does not need)
    rc = fin["review_counts"]
    assert rc["A"] == {"due": 2, "written": 2, "missing": 0, "refused_program": 1, "mode": "model"}, rc["A"]
    assert rc["B"] == {"due": 2, "written": 1, "missing": 1, "refused_program": 0, "mode": "model"}, rc["B"]
    for s in "AB":
        st = fin["seats"][s]
        assert (st["reviews_written"], st["reviews_missing"], st["reviews_refused_program"]) == \
            (rc[s]["written"], rc[s]["missing"], rc[s]["refused_program"])
        assert "reviews_refused_content" not in st
    assert [x["seat"] for x in fin["review_missing"]] == ["B"]
    refused = [(r["seat"], r["reason"]) for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "ready_refused"]
    assert refused == [("A", "program")], refused
    assert all(r["source"] == "agent" for r in fin["reviews"]), fin["reviews"]
    rule = svc.spec("A")[1]["ready"]["review_rule"]
    assert "you write it yourself" in rule and "refused (403)" in rule and "never loses" in rule, rule


def test_builtin_players_are_never_refused():
    svc, post = tc.service(["A", "B"], fmt="duel")                     # oracle seats (test_core.service)
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "review")
        assert send(post, "A", "w", "p", PROGRAM)[0] == 200              # a program: accepted
        assert send(post, "B", "w", "p", None)[0] == 200
    finally:
        svc.end("collected")
        fin = tc.finish(svc)
    assert fin["review_counts"]["A"]["written"] == 1 and fin["review_counts"]["A"]["mode"] == "oracle"


def test_research_variant_seat_takes_a_programs_review():
    with env(RO_READY_FROM_SHELL="0", READY_TIMEOUT_S="4"):
        svc, post = tc.service(["A", "B"], fmt="duel")
    try:
        assert svc.ts.options["review.source"] == "seat"
        model(svc, "A", "B")
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "review")
        assert send(post, "A", "w", "p", PROGRAM)[0] == 200
        r = [x for x in read_rows(svc.data / "episode.jsonl") if x["ev"] == "ready" and x["seat"] == "A"
             and x.get("why") == "w"]
        assert r and r[0]["source"] == "program" and r[0]["proc"]["argv"][-1] == "/app/output/bot.py", r
        assert "a research variant" in svc.spec("A")[1]["ready"]["review_rule"]
    finally:
        svc.end("collected")
        tc.finish(svc)


# ----------------------------------------------------------------------------------------------- turn-based
def test_turn_reviews_follow_the_same_rule():
    svc, post = tc.turn_service(["A", "B"])
    model(svc, "A", "B")
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.on_turn == "A" and svc.phase == "play")
        deploys.bind(AGENT)
        try:
            assert post["act"]("A", {"v": 0.5})[0] == 200
        finally:
            deploys.bind(None)
        code, out = send(post, "A", "w", "p", PROGRAM)
        assert code == 403 and out["code"] == "review_from_program" and "think about the action" in out["error"], out
        assert svc.review_due == "A"
        assert send(post, "A", "w", "p", AGENT)[0] == 200
        until(lambda: svc.on_turn == "B")
        rule = svc.spec("A")[1]["review"]["rule"]
        assert "you write it yourself" in rule, rule
    finally:
        svc.end("collected")
        fin = tc.finish(svc)
    rc = fin["review_counts"]["A"]
    assert (rc["written"], rc["refused_program"]) == (1, 1), rc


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
