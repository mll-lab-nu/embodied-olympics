"""The review rules (the lead's decision 10-21, rule 3: a review is written by the model itself; core/reviews.py,
core/sources.py): a model seat's review is accepted only from the agent's own tool call (a program's: 403, recorded,
counted reviews_refused_program) and when WHY and PLAN are long enough and not a repeat of an earlier review of the
seat (422 review_too_short / review_repeated, counted reviews_refused_content); a refused review may be sent again
within the window, the window still resumes the world at its deadline and a missing review is recorded; final.json
review_counts per seat. Built-in players are never refused; review.source = seat (a research variant) lets a program
send it, the content checks still hold. Run in the sim image:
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
GOOD = [("the return went long because I hit the ball too late after the bounce",
         "move the contact point earlier and aim for the middle of the far half"),
        ("my robot stood too far left so the cross-court ball passed outside its reach",
         "keep the base nearer the centre line and react to the serve direction first"),
        ("the opponent attacked my backhand twice and I answered both too slowly",
         "prepare the backhand stroke while the ball crosses the net and shorten the swing")]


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


# ----------------------------------------------------------------------------------------------- the checks
def test_content_checks_are_mechanical_and_deterministic():
    assert reviews.normalize("  Hit LATE, again!! (x2) ") == "hit late again x2"
    assert reviews.letters("a-b c") == 3
    short = reviews.check("too late", GOOD[0][1], [], "point")
    assert short["code"] == "review_too_short" and short["short"] == ["WHY"] and "point" in short["error"], short
    assert reviews.check(*GOOD[0], [], "point") is None
    earlier = [{"why": GOOD[0][0], "plan": GOOD[0][1], "after_unit": 1}]
    same = reviews.check(GOOD[0][0].upper() + "!", GOOD[0][1] + ".", earlier, "point")
    assert same["code"] == "review_repeated" and same["similarity"] == 1.0 and same["similar_to"] == {"after_unit": 1}
    near = reviews.check(GOOD[0][0].replace("too late", "very late"), GOOD[0][1], earlier, "point")
    assert near["code"] == "review_repeated" and 0.9 <= near["similarity"] < 1.0, near
    assert reviews.check(*GOOD[1], earlier, "point") is None
    a, b = reviews.text_of(*GOOD[0]), reviews.text_of(*GOOD[1])
    assert reviews.similarity(a, b) == reviews.similarity(a, b) < 0.9            # deterministic
    assert reviews.unit_noun({"spec": {"rules": "Play stops: after each point the world freezes for the reviews."}},
                             "realtime") == "point"                  # (framework/task/rules.unit_noun's pattern)
    assert reviews.unit_noun({}, "realtime") == "scoring unit" and reviews.unit_noun({}, "turn") == "action"
    assert reviews.program_message("rally") == ("Reviews must be written by you, not by your programs: think about "
                                                "the rally and send `game ready` yourself.")


# ----------------------------------------------------------------------------------------------- realtime
def test_realtime_program_and_content_refusals_and_the_counts():
    with env(READY_TIMEOUT_S="4"):
        svc, post = tc.service(["A", "B"], fmt="duel")
    assert svc.ts.options["review.source"] == "shell"
    model(svc, "A", "B")
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "review")
    code, out = send(post, "A", *GOOD[0], PROGRAM)                       # a program's review: refused
    assert code == 403 and out["code"] == "review_from_program", out
    assert out["error"].startswith("Reviews must be written by you, not by your programs: think about the "), out
    assert svc.phase == "review" and not svc.seats["A"].ready             # it may send again
    code, out = send(post, "A", *GOOD[0], AGENT)
    assert code == 200, out
    code, out = send(post, "B", "lost it", "do better", AGENT)          # too short: refused, then nothing
    assert code == 422 and out["code"] == "review_too_short" and out["short"] == ["WHY", "PLAN"], out
    until(lambda: svc.phase != "review", 8)                              # the window resumes the world: B missing
    until(lambda: svc.phase == "review", 10)
    code, out = send(post, "A", GOOD[0][0] + " again", GOOD[0][1], AGENT)   # a near repeat of A's first review
    assert code == 422 and out["code"] == "review_repeated" and out["similar_to"]["after_unit"] == 0, out
    assert send(post, "A", *GOOD[1], AGENT)[0] == 200
    assert send(post, "B", *GOOD[2], AGENT)[0] == 200
    stop = threading.Event()

    def answer():
        n = 0
        while not stop.is_set() and svc.phase != "over":
            if svc.phase == "review":
                for s in "AB":
                    if s in svc.due() and not svc.seats[s].ready:
                        n += 1
                        send(post, s, f"review number {n} of seat {s}: " + GOOD[n % 3][0],
                             f"plan number {n}: " + GOOD[n % 3][1], AGENT)
            time.sleep(0.005)
    threading.Thread(target=answer, daemon=True).start()
    fin = tc.finish(svc)
    stop.set()
    assert fin["reason"] == "match_over" and fin["deterministic"], (fin["reason"], fin["errors"])   # (model seats
    # without a metered session: not a valid trial, which this test does not need)
    rc = fin["review_counts"]
    assert rc["A"] == {"due": 2, "written": 2, "missing": 0, "refused_program": 1, "refused_content": 1,
                       "refused_too_short": 0, "refused_repeated": 1, "mode": "model"}, rc["A"]
    assert rc["B"] == {"due": 2, "written": 1, "missing": 1, "refused_program": 0, "refused_content": 1,
                       "refused_too_short": 1, "refused_repeated": 0, "mode": "model"}, rc["B"]
    for s in "AB":
        st = fin["seats"][s]
        assert {k: st[k] for k in ("reviews_written", "reviews_missing", "reviews_refused_program",
                                   "reviews_refused_content")} == \
            {k: rc[s][k.replace("reviews_", "")] for k in ("reviews_written", "reviews_missing",
                                                           "reviews_refused_program", "reviews_refused_content")}
    assert [x["seat"] for x in fin["review_missing"]] == ["B"]
    refused = [(r["seat"], r["reason"]) for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "ready_refused"]
    assert refused == [("A", "program"), ("B", "review_too_short"), ("A", "review_repeated")], refused
    assert all(r["source"] == "agent" for r in fin["reviews"]), fin["reviews"]
    rule = svc.spec("A")[1]["ready"]["review_rule"]
    assert "you write it yourself" in rule and "refused (403)" in rule and "never loses" in rule, rule


def test_builtin_players_are_never_refused():
    svc, post = tc.service(["A", "B"], fmt="duel")                     # oracle seats (test_core.service)
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "review")
        assert send(post, "A", "w", "p", PROGRAM)[0] == 200              # a program, a short text: accepted
        assert send(post, "B", "w", "p", None)[0] == 200
    finally:
        svc.end("collected")
        fin = tc.finish(svc)
    assert fin["review_counts"]["A"]["written"] == 1 and fin["review_counts"]["A"]["mode"] == "oracle"


def test_research_variant_seat_takes_a_programs_review_and_still_checks_it():
    with env(RO_READY_FROM_SHELL="0", READY_TIMEOUT_S="4"):
        svc, post = tc.service(["A", "B"], fmt="duel")
    try:
        assert svc.ts.options["review.source"] == "seat"
        model(svc, "A", "B")
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "review")
        assert send(post, "A", "w", "p", PROGRAM)[1]["code"] == "review_too_short"
        code, out = send(post, "A", *GOOD[0], PROGRAM)
        assert code == 200, out
        r = [x for x in read_rows(svc.data / "episode.jsonl") if x["ev"] == "ready" and x["seat"] == "A"
             and x.get("why") == GOOD[0][0]]
        assert r and r[0]["source"] == "program" and r[0]["proc"]["argv"][-1] == "/app/output/bot.py", r
        assert "a research variant" in svc.spec("A")[1]["ready"]["review_rule"]
    finally:
        svc.end("collected")
        tc.finish(svc)


# ----------------------------------------------------------------------------------------------- turn-based
def test_turn_reviews_follow_the_same_rules():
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
        code, out = send(post, "A", *GOOD[0], PROGRAM)
        assert code == 403 and out["code"] == "review_from_program" and "think about the action" in out["error"], out
        assert svc.review_due == "A"
        assert send(post, "A", "fine", "fine", AGENT)[1]["code"] == "review_too_short"
        assert send(post, "A", *GOOD[0], AGENT)[0] == 200
        until(lambda: svc.on_turn == "B")
        deploys.bind(AGENT)
        try:
            assert post["act"]("B", {"v": 0.5})[0] == 200
        finally:
            deploys.bind(None)
        assert send(post, "B", *GOOD[0], AGENT)[0] == 200                # another seat's: its own history
        until(lambda: svc.on_turn == "A")
        deploys.bind(AGENT)
        try:
            assert post["act"]("A", {"v": 0.5})[0] == 200
        finally:
            deploys.bind(None)
        code, out = send(post, "A", *GOOD[0], AGENT)                    # A's own repeat
        assert code == 422 and out["code"] == "review_repeated" and "after_action" in out["similar_to"], out
        rule = svc.spec("A")[1]["review"]["rule"]
        assert "you write it yourself" in rule, rule
    finally:
        svc.end("collected")
        fin = tc.finish(svc)
    rc = fin["review_counts"]["A"]
    assert (rc["written"], rc["refused_program"], rc["refused_content"], rc["refused_repeated"]) == (1, 1, 2, 1), rc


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
