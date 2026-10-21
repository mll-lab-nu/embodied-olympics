"""Tests of the package-1 pilot (pilot-pkg1, 2026-10-19): the review policy (TaskSpec review.source, core/sources.py:
shell = only from the agent's own shell, seat = any process of the seat; realtime and turn), the agent's shell named by
the seat (RO_AGENT_SHELLS, players/adapters.toml), practice ground truth behind PRACTICE_TRUTH and realtime practice
worlds (the match's pace and HTTP limits, by the match's own code behind the practice service's /rt proxy). The
sandbox tests moved to core/tests/test_package.py (fw-v1). Run in the sim image:
    docker run --rm --cpus 4 --memory 6g --pids-limit 512 -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \\
        python3 core/tests/test_pkg1.py
"""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_core as tc  # noqa: E402
from test_d2d3 import env, until  # noqa: E402
from test_evalunit import resolve_review, worlds_for  # noqa: E402

from core import deploys, practice  # noqa: E402
from core.sport import Refused  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def shell():
    return deploys.from_headers({"X-RO-Proc": json.dumps({"pid": 5, "start": 1, "argv": ["harness"], "via": "game",
                                                          "interactive": True})})


def policy(name):
    """The review policy for the services made inside (no taskspec.json in tests: its legacy variable)."""
    return env(RO_READY_FROM_SHELL={"shell": "1", "seat": "0"}[name])


def program():
    return deploys.from_headers({"X-RO-Program-Sha": "ab" * 8, "X-RO-Proc": json.dumps(
        {"pid": 9, "start": 1, "argv": ["python3", "bot.py"], "via": "game", "interactive": False})})


# a review that passes the content checks (the lead 10-21, core/reviews.py: long enough, new)
WHY, PLAN = "the ball came faster than my stroke could follow", "start the swing earlier and stay closer to the table"


# ---------------------------------------------------------------------------------------------- the review from the shell
def test_ready_from_program_refused_from_shell_accepted_realtime():
    """review.source = shell: a program's review (or one without identity headers) is refused (403) and the review
    deadline keeps running; the agent's own shell is accepted."""
    with policy("shell"):
        svc, post = tc.service(["A", "B"], fmt="duel")
        for s in "AB":
            svc.seats[s].mode = "model"
        deploys.bind(None)
        assert post["start"]("A", {})[0] == 200 and post["start"]("B", {})[0] == 200   # start: never refused
        until(lambda: svc.phase == "review")
        dl = svc.ready_deadline
        for who in (program(), None):
            deploys.bind(who)
            code, out = post["ready"]("A", {"why": WHY, "plan": PLAN})
            assert code == 403 and "not by your programs" in out["error"], (code, out)
        assert svc.phase == "review" and svc.ready_deadline == dl and not svc.seats["A"].ready
        deploys.bind(shell())
        assert post["ready"]("A", {"why": WHY, "plan": PLAN})[0] == 200
        assert post["ready"]("B", {"why": WHY, "plan": PLAN})[0] == 200
        until(lambda: svc.phase != "review", 2)
        assert svc.seats["A"].stats.get("refused_ready_program") == 2
        svc.end("collected")
        tc.finish(svc)
    deploys.bind(None)


def test_ready_from_program_refused_from_shell_accepted_turn():
    with policy("shell"):
        svc, post = tc.turn_service(["A", "B"])
        for s in "AB":
            svc.seats[s].mode = "model"
        post["start"]("A", {})
        post["start"]("B", {})
        assert svc.on_turn == "A"
        assert post["act"]("A", {"v": 0.5})[0] == 200
        deploys.bind(program())
        code, out = post["ready"]("A", {"why": WHY, "plan": PLAN})
        assert code == 403 and "not by your programs" in out["error"], (code, out)
        assert svc.review_due == "A"
        deploys.bind(shell())
        assert post["ready"]("A", {"why": WHY, "plan": PLAN})[0] == 200 and svc.on_turn == "B"
        svc.end("collected")
        tc.finish(svc)
    deploys.bind(None)


def test_ready_policy_seat_and_builtin_players():
    """review.source = seat (a research variant): a program's ready is accepted and its source recorded; no
    taskspec.json and RO_READY_FROM_SHELL unset: shell, the rule since the lead's decision 10-21 (refused); shell:
    built-in players (oracle) are never refused, whatever the text."""
    for name, mode, code, text in (("seat", "model", 200, (WHY, PLAN)), (None, "model", 403, (WHY, PLAN)),
                                   ("shell", "oracle", 200, ("w", "p"))):
        with (policy(name) if name else env(RO_READY_FROM_SHELL=None)):
            svc, post = tc.service(["A", "B"], fmt="duel")
            assert svc.ts.options["review.source"] == (name or "shell")
            for s in "AB":
                svc.seats[s].mode = mode
            post["start"]("A", {})
            post["start"]("B", {})
            until(lambda: svc.phase == "review")
            deploys.bind(program())
            assert post["ready"]("A", {"why": text[0], "plan": text[1]})[0] == code
            deploys.bind(None)
            if code == 200:
                assert svc.reviews[-1]["source"] == "program", svc.reviews
            svc.end("collected")
            tc.finish(svc)


def test_agent_shells_come_from_the_seat():
    """core 0.3.0: core names no harness. The generic shells are the client's own; the harness's process names come
    from the seat (RO_AGENT_SHELLS, from players/adapters.toml shell_markers), matched as prefixes (a harness binary
    with a platform suffix is the harness)."""
    import importlib
    from core import client
    try:
        with env(RO_AGENT_SHELLS=None):
            importlib.reload(client)
            assert client.SHELL_MARKERS == () and client.agent_shell("tmux") and client.agent_shell("sshd")
            assert not client.agent_shell("harnessbin") and not client.agent_shell("python3")
        with env(RO_AGENT_SHELLS="harnessbin, other "):
            importlib.reload(client)
            assert client.SHELL_MARKERS == ("harnessbin", "other")
            assert client.agent_shell("harnessbin-x86_64-unknown-linux-musl") and client.agent_shell("other")
            assert not client.agent_shell("python3") and client.agent_shell("script")
    finally:
        importlib.reload(client)
    import tomllib
    adapters = tomllib.loads((ROOT / "players" / "adapters.toml").read_text())
    players = tomllib.loads((ROOT / "players" / "players.toml").read_text())["player"]
    for p in players:                            # every model harness has its shell markers
        if p.get("harness") not in (None, "builtin"):
            assert adapters.get(p["harness"], {}).get("shell_markers"), p["harness"]


# ---------------------------------------------------------------------------------------------- practice truth
def test_practice_truth_only_with_package_1():
    for flag in (None, "1"):
        with env(PRACTICE_TRUTH=flag):
            w = worlds_for("throughout", "")
        code, new = w.new({"seed": 1})
        assert code == 200, new
        try:
            if flag is None:
                for op, body in (("truth", {}), ("step", {"acts": [], "n": 1, "truth": True})):
                    try:
                        w.call(op, {"id": new["id"], **body})
                    except Refused as exc:
                        assert "no ground truth" in str(exc)
                    else:
                        raise AssertionError(f"{op} with truth accepted without PRACTICE_TRUTH")
            else:
                code, out = w.call("step", {"id": new["id"], "acts": [], "n": 2, "truth": True})
                assert code == 200 and out["truth"]["k"] >= 2 and "render_state" in out["truth"], out
                code, out = w.call("truth", {"id": new["id"]})
                assert code == 200 and "truth" in out
                calls = w.list()["calls"]
                assert calls["new"] == 1 and calls["with_truth"] == 2 and calls["step"] == 1, calls
        finally:
            w.close(new["id"])


# ---------------------------------------------------------------------------------------------- realtime practice
def http(method, url, body=None, headers=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read()
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read()
        return e.code, json.loads(raw) if raw else {}


def test_realtime_practice_world_pace_and_limits():
    """A realtime practice world through the service's /rt proxy: it waits for start, then advances at the match's
    pace (the same steps per wall second as the official service of the same config, slowdown 1), has the match's
    HTTP limits (core 0.3.0: derived from its robots and control period, /spec `limits`; the official core.http server
    enforces them: test_core, test_fw), and reviews are answered for it."""
    from core.acts import derive_limits
    w = worlds_for("throughout", "")
    srv = practice.make_server(w, practice.help_text({}, w), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    code, new = http("POST", base + "/new", {"seed": 2, "realtime": True})
    assert code == 200 and new["realtime"] and new["seat_api"] == f"/rt/{new['id']}/A/", new
    rt = f"{base}/rt/{new['id']}/A"
    try:
        time.sleep(0.4)
        assert http("GET", rt + "/status")[1]["phase"] == "prepare"           # waits for start
        assert http("POST", rt + "/start", {})[0] == 200
        until(lambda: http("GET", rt + "/status")[1]["phase"] in ("running", "review"), 5)
        # pace: steps per wall second over 2 s (reviews auto-answered) vs. the official service of the same config
        k0, t0 = http("GET", rt + "/status")[1]["step"], time.monotonic()
        time.sleep(2.0)
        k1, t1 = http("GET", rt + "/status")[1]["step"], time.monotonic()
        svc, post = tc.service(["A", "B"], fmt="duel")
        post["start"]("A", {})
        post["start"]("B", {})
        until(lambda: svc.phase in ("running", "review"))
        stop = threading.Event()
        threading.Thread(target=lambda: [resolve_review(svc, post) or time.sleep(0.01)
                                         for _ in iter(stop.is_set, True)], daemon=True).start()
        m0, s0 = svc.m.k, time.monotonic()
        time.sleep(2.0)
        m1, s1 = svc.m.k, time.monotonic()
        stop.set()
        svc.end("collected")
        tc.finish(svc)
        rate_rt, rate_match = (k1 - k0) / (t1 - t0), (m1 - m0) / (s1 - s0)
        assert rate_match > 0 and abs(rate_rt - rate_match) / rate_match < 0.25, (rate_rt, rate_match)
        # the match's limits (core 0.3.0): derived for the practice world's seat (2 robots, 0.01 s x 1)
        lim = http("GET", rt + "/spec")[1]["request_limits"]
        want = derive_limits(0.01, 1.0, {"A": 2})["A"]
        assert (lim["rate_per_s"], lim["open_requests"]) == (want["rate_per_s"], want["open_requests"]), lim
        assert w.list()["calls"].get("rt_status", 0) >= 2
        # /set and /truth on a realtime world; /step is refused
        assert http("POST", base + "/step", {"id": new["id"], "acts": [], "n": 1})[0] == 409
        print(f"     realtime practice {rate_rt:.1f} steps/s, match {rate_match:.1f} steps/s; limits "
              f"{lim['rate_per_s']}/s, {lim['open_requests']} open", flush=True)
    finally:
        http("POST", base + "/close", {"id": new["id"]})
        srv.shutdown()


def test_get_root_is_player_facing():
    with env(PRACTICE_TRUTH="1"):
        w = worlds_for("throughout", "")
    text = practice.help_text({"devworld": {"set": "a ball machine", "note": "n"}}, w)
    for bad in ("/srv", "RO_", "RCB_", "handoff", "olympiad_review", "core.", "PRACTICE_"):
        assert bad not in text, bad
    for good in ("POST /new", "1..50", "at most 4 open worlds", "realtime", "POST /truth", "you"):
        assert good in text, good


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for name, f in tests:
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f}s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
