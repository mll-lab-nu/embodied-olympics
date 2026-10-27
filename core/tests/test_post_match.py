"""The post-match step (core 0.4.9, decided 10-24): with the TaskSpec option final_program = post_match and a request
in deliverables.post_match, every reply that carries a seat's state has `post_match` after the final whistle and never
before (realtime and turn); it never changes the result (the same final scores and state as without it); another
option or a TaskSpec without the text shows nothing. Realtime and turn fixtures, in process. Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_post_match.py
"""
from __future__ import annotations

import dataclasses
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_core as tc  # noqa: E402

REQUEST = {"file": "/app/output/controller.toml", "window_s": 240.0, "token_budget": 20000,
           "text": "The match is over. Write /app/output/controller.toml."}


def with_step(svc, option="post_match", text=True):
    pm = dict(REQUEST) if text else {k: v for k, v in REQUEST.items() if k != "text"}
    svc.ts = dataclasses.replace(svc.ts, options={**svc.ts.options, "final_program": option},
                                 data={**svc.ts.data, "deliverables": {"final_program": option, "post_match": pm}})
    return svc


def until(pred, timeout=20.0):
    t = time.time()
    while time.time() - t < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.01)
    raise AssertionError("timed out")


def answer(svc, post, seats, stop):
    while not stop.is_set() and svc.phase != "over":
        if svc.phase == "review":
            for s in seats:
                if s in svc.due() and not svc.seats[s].ready:
                    post["ready"](s, {"why": "w", "plan": "p"})
        time.sleep(0.005)


def realtime_match(step: bool):
    svc, post = tc.service(["A", "B"], fmt="duel")
    if step:
        with_step(svc)
    seen_before = []
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase in ("running", "review"))
    seen_before.append("post_match" in svc.status("A")[1])
    stop = threading.Event()
    threading.Thread(target=answer, args=(svc, post, "AB", stop), daemon=True).start()
    until(lambda: svc.phase == "review")
    seen_before.append("post_match" in svc.status("A")[1])      # a review is no end
    fin = tc.finish(svc)
    stop.set()
    return svc, post, fin, seen_before


def test_realtime_after_the_final_whistle_only():
    svc, post, fin, before = realtime_match(True)
    assert before == [False, False], before
    code, st = svc.status("A")
    assert code == 200 and st["phase"] == "over", st
    pm = st["post_match"]
    assert pm["text"] == REQUEST["text"] and pm["file"] == REQUEST["file"] and pm["affects_result"] is False, pm
    assert pm["window_s"] == 240.0 and 0 <= pm["left_s"] <= 240 and pm["token_budget"] == 20000, pm
    code, out = post["observe"]("B", {})                       # the 409 "match is over" reply carries it too
    assert code == 409 and "post_match" in (out.get("now") or {}), out


def test_the_result_is_the_same_with_and_without_the_step():
    _, _, with_fin, _ = realtime_match(True)
    _, _, without, _ = realtime_match(False)
    for k in ("scores", "winner", "match_winner", "state_sha", "commands_sha", "steps", "valid_trial", "reason"):
        assert with_fin.get(k) == without.get(k), (k, with_fin.get(k), without.get(k))
    assert "post_match" not in str(with_fin.get("result")), with_fin.get("result")


def test_other_option_or_no_text_shows_nothing():
    for opt, text in (("optional", True), ("post_match", False)):
        svc, post = tc.service(["A", "B"], fmt="duel")
        with_step(svc, opt, text)
        for s in "AB":
            post["start"](s, {})
        svc.end("collected")
        tc.finish(svc)
        assert svc.phase == "over" and "post_match" not in svc.status("A")[1], (opt, text)


def test_turn_after_the_end_only():
    svc, post = tc.turn_service(["A", "B"])
    with_step(svc)
    for s in "AB":
        post["start"](s, {})
    assert "post_match" not in svc.status("A")[1]["state"]
    assert post["act"]("A", {"v": 0.5})[0] == 200
    assert "post_match" not in svc.status("A")[1]["state"]
    svc.end("collected")
    tc.finish(svc)
    st = svc.status("A")[1]["state"]
    assert st["done"] and st["post_match"]["affects_result"] is False and st["post_match"]["file"] == REQUEST["file"]


def test_game_command_echoes_the_request_on_stderr_first():
    """pmpilot 10-25: 2 of 7 Opus agents never read the request because they piped `game status` into a parser or
    `head`; the `game` command now writes it to stderr before the JSON (a reply's top level, `now` or `state`)."""
    import contextlib
    import io
    root = HERE.parents[1]
    sys.path.insert(0, str(root))
    game = {"__name__": "game"}
    src = (root / "core" / "game.py").read_text().replace("@@COMMANDS@@", "{}").replace("@@SHORTCUTS@@", "")
    exec(compile(src, "game", "exec"), game)
    pm = {**REQUEST, "left_s": 200, "affects_result": False}
    for reply in ({"phase": "over", "post_match": pm}, {"error": "not awaiting ready", "now": {"phase": "over",
                  "post_match": pm}}, {"state": {"done": True, "post_match": pm}}):
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            game["show"](reply)
        assert err.getvalue().startswith("POST-MATCH STEP (200 s left): " + REQUEST["text"]), err.getvalue()
        assert '"post_match"' in out.getvalue()
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        game["show"]({"phase": "match", "now": {"phase": "match"}})
    assert err.getvalue() == ""


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for name, f in tests:
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
