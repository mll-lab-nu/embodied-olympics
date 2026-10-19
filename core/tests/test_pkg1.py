"""Tests of the package-1 pilot (pilot-pkg1, 2026-10-19): the review only from the agent's own shell (realtime and turn),
practice ground truth behind PRACTICE_TRUTH, realtime practice worlds (the match's pace and rate limits, by the match's
own code behind the practice service's /rt proxy), the practice sandbox library (core/sandbox.py) and the generator's
sandbox cuts. Run in the sim image:
    docker run --rm --cpus 4 --memory 6g --pids-limit 512 -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \\
        python3 core/tests/test_pkg1.py
"""
from __future__ import annotations

import json
import os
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
from test_evalunit import FIXTURE, resolve_review, worlds_for  # noqa: E402

from core import deploys, practice  # noqa: E402
from core.sport import Refused  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def shell():
    return deploys.from_headers({"X-RO-Proc": json.dumps({"pid": 5, "start": 1, "argv": ["claude"], "via": "game",
                                                          "interactive": True})})


def program():
    return deploys.from_headers({"X-RO-Program-Sha": "ab" * 8, "X-RO-Proc": json.dumps(
        {"pid": 9, "start": 1, "argv": ["python3", "bot.py"], "via": "game", "interactive": False})})


# ---------------------------------------------------------------------------------------------- the review from the shell
def test_ready_from_program_refused_from_shell_accepted_realtime():
    with env(RO_READY_FROM_SHELL="1"):
        svc, post = tc.service(["A", "B"], fmt="duel")
        for s in "AB":
            svc.seats[s].mode = "model"
        deploys.bind(None)
        assert post["start"]("A", {})[0] == 200 and post["start"]("B", {})[0] == 200   # start: never refused
        until(lambda: svc.phase == "review")
        dl = svc.ready_deadline
        for who in (program(), None):
            deploys.bind(who)
            code, out = post["ready"]("A", {"why": "w", "plan": "p"})
            assert code == 403 and "from your own shell" in out["error"], (code, out)
        assert svc.phase == "review" and svc.ready_deadline == dl and not svc.seats["A"].ready
        deploys.bind(shell())
        assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 200
        assert post["ready"]("B", {"why": "w", "plan": "p"})[0] == 200
        until(lambda: svc.phase != "review", 2)
        assert svc.seats["A"].stats.get("refused_ready_program") == 2
        svc.end("collected")
        tc.finish(svc)
    deploys.bind(None)


def test_ready_from_program_refused_from_shell_accepted_turn():
    with env(RO_READY_FROM_SHELL="1"):
        svc, post = tc.turn_service(["A", "B"])
        for s in "AB":
            svc.seats[s].mode = "model"
        post["start"]("A", {})
        post["start"]("B", {})
        assert svc.on_turn == "A"
        assert post["act"]("A", {"v": 0.5})[0] == 200
        deploys.bind(program())
        code, out = post["ready"]("A", {"why": "w", "plan": "p"})
        assert code == 403 and "from your own shell" in out["error"], (code, out)
        assert svc.review_due == "A"
        deploys.bind(shell())
        assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 200 and svc.on_turn == "B"
        svc.end("collected")
        tc.finish(svc)
    deploys.bind(None)


def test_ready_rule_off_and_builtin_players():
    """Off (RO_READY_FROM_SHELL unset): a program's ready is accepted; on: built-in players (oracle) never refused."""
    for flag, mode in ((None, "model"), ("1", "oracle")):
        with env(RO_READY_FROM_SHELL=flag):
            svc, post = tc.service(["A", "B"], fmt="duel")
            for s in "AB":
                svc.seats[s].mode = mode
            post["start"]("A", {})
            post["start"]("B", {})
            until(lambda: svc.phase == "review")
            deploys.bind(program())
            assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 200
            deploys.bind(None)
            svc.end("collected")
            tc.finish(svc)


def test_harness_binary_is_interactive():
    """Codex runs `bash -lc CMD` under its own binary: the walk ends at `codex` -> interactive (PILOTRUN 10-19)."""
    from core import client
    assert client.HARNESS_PREFIXES == ("codex", "claude")
    assert "codex-x86_64-unknown-linux-musl".startswith(client.HARNESS_PREFIXES)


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
    pace (the same steps per wall second as the official service of the same config, slowdown 1), refuses a 25-request
    burst with 429s like the official core.http server (RATE 20 per second), and reviews are answered for it."""
    from core.http import RATE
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
        # the match's rate limit: a burst of RATE + 5 requests in well under a second -> some 429
        codes = []
        th = [threading.Thread(target=lambda: codes.append(http("GET", rt + "/status")[0])) for _ in range(RATE + 5)]
        for x in th:
            x.start()
        for x in th:
            x.join()
        assert 429 in codes and 200 in codes, codes
        assert w.list()["calls"].get("rt_status", 0) >= RATE
        # /set and /truth on a realtime world; /step is refused
        assert http("POST", base + "/step", {"id": new["id"], "acts": [], "n": 1})[0] == 409
        print(f"     realtime practice {rate_rt:.1f} steps/s, match {rate_match:.1f} steps/s; burst codes "
              f"{sorted(set(codes))}", flush=True)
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


# ---------------------------------------------------------------------------------------------- sandbox
def test_sandbox_cut():
    sys.path.insert(0, str(ROOT / "tools"))
    import generate
    src = "a = 1\n# >>> sandbox-cut: x\n# sandbox: b = 2\nsecret = 3\n    # <<< sandbox-cut\nc = 4\n"
    assert generate.sandbox_cut(src) == "a = 1\nb = 2\nc = 4\n"
    for f in ("sports/tabletennis/sim/opponent.py", "sports/curling/curling.py"):
        out = generate.sandbox_cut((ROOT / f).read_text())
        compile(out, f, "exec")
        assert "class Opponent" in out or "def opponent_plan" in out
        secret = ("sigma_p=" + "0.020", '"seed": ' + "7202", "def " + "_decide(")   # not spelled out here
        assert not any(x in out for x in secret)


def test_sandbox_library_on_the_fixture():
    with env(RO_PRACTICE_HOME=str(ROOT), RO_PLUGIN_REL="core/tests/fixture/plugin.py", RO_SPORT="fixture",
             RO_FORMAT="duel", RO_SEATS="A,B", RCB_ACTION_LEVEL="low", RO_SLOWDOWN="1", SEAT="A",
             RO_SANDBOX_OPPONENTS="none", RO_PRACTICE_LOG=str(Path(os.environ.get("TMPDIR", "/tmp")) / "rp.jsonl")):
        from core import sandbox
        Path(os.environ["RO_PRACTICE_LOG"]).unlink(missing_ok=True)
        w = sandbox.new(4)
        r = w.step([], n=3, truth=True)
        assert r["truth"]["k"] >= 3 and w.match is w.w.m
        try:
            sandbox.new(1, opponent="L1")
        except Refused as exc:
            assert "black boxes of the practice service" in str(exc)
        else:
            raise AssertionError("L1 built in the sandbox")
        w.close()
        ops = [json.loads(x)["op"] for x in Path(os.environ["RO_PRACTICE_LOG"]).read_text().splitlines()]
        assert ops[:3] == ["new", "step", "close"], ops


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
