"""Unit tests of D2 (ready returns at once; two-phase timing: PREPARE_TIMEOUT_S from the common moment, MATCH_TIMEOUT_S
from the match start; the turn protocol's preparation deadline vs its chess clocks) and D3 (the deployment record:
request headers -> final.json `deploys`; the client's program identity). Pilot 2026-10-18. Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_d2d3.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_core as tc  # noqa: E402  (sets READY_TIMEOUT_S=1.5, START_TIMEOUT_S=5, BARRIER_LEAD_S=0.05)

from core import client, deploys  # noqa: E402
from core.episode import read_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class env:
    """Environment variables for one test (None = unset)."""
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        for k, v in self.kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def until(pred, timeout=10.0):
    t = time.time()
    while not pred():
        if time.time() - t > timeout:
            raise AssertionError("timed out")
        time.sleep(0.01)


def rows(svc):
    return read_rows(svc.data / "episode.jsonl")


# ---------------------------------------------------------------------------------------------------- D2: ready
def test_ready_returns_at_once_in_prepare_and_review_with_two_seats():
    with env(PREPARE_TIMEOUT_S=30):
        svc, post = tc.service(["A", "B"], fmt="duel")
        t = time.monotonic()
        code, out = post["start"]("A", {})
        assert code == 200 and time.monotonic() - t < 1.0, out
        assert out["accepted"] == "ready" and out["resume"] == "when every required seat is ready"
        assert out["waiting_for"] == ["B"] and svc.phase == "prepare", out
        assert out["deadlines"]["prepare_left_s"] > 25, out
        got = {}
        th = threading.Thread(target=lambda: got.update(w=post["wait"]("A", {"dt": 0.1})), daemon=True)
        th.start()                               # A has started: its frozen wait blocks until the world runs
        time.sleep(0.3)
        assert th.is_alive()
        code, out = post["wait"]("B", {"dt": 0.1})      # B owes its start: at once
        assert code == 200 and out["now"]["phase"] == "prepare"
        t = time.monotonic()
        assert post["start"]("B", {})[0] == 200 and time.monotonic() - t < 1.0
        th.join(5)
        assert got["w"][1]["now"]["world"] == "running", got
        until(lambda: svc.phase == "review")
        t = time.monotonic()
        code, out = post["ready"]("A", {"why": "w", "plan": "p"})
        assert code == 200 and time.monotonic() - t < 1.0, out
        assert out["waiting_for"] == ["B"] and svc.phase == "review"
        time.sleep(0.2)
        assert svc.phase == "review"             # B has not sent ready: the world waits (never made ready for B)
        t = time.monotonic()
        assert post["ready"]("B", {"why": "w", "plan": "p"})[0] == 200 and time.monotonic() - t < 1.0
        until(lambda: svc.phase in ("running", "over"), 2)
        spec = svc.spec("A")[1]
        assert spec["ready"]["returns"].startswith("at once") and "wait" in spec["ready"]["resume"]
        assert spec["phases"]["prepare"]["from"] == "service_start" and spec["phases"]["prepare"]["timeout_s"] == 30
        assert spec["failure_rule"] and spec["start"]["opens"] == "service_start"
        svc.end("collected")
        tc.finish(svc)


def test_review_timeout_resumes_and_nobody_loses():
    """Core 0.4.0 (fw_pattern §7 decision 3 b): the review window runs out -> the world runs again, nobody loses, and
    nobody is made ready either: B's missing review is recorded (review_missing) for the diagnostics."""
    svc, post = tc.service(["A", "B"], fmt="duel")
    post["start"]("A", {})
    post["start"]("B", {})
    until(lambda: svc.phase == "review")
    unit = svc.m.unit()
    post["ready"]("A", {"why": "w", "plan": "p"})        # B never reviews: READY_TIMEOUT_S = 1.5
    t = time.monotonic()
    until(lambda: svc.phase == "running" or svc.m.unit() != unit, 5)
    assert time.monotonic() - t > 1.0                    # it waited for B's window, then resumed
    assert svc.phase in ("running", "review", "over") and not svc.seats["B"].ready
    svc.end("collected")
    fin = tc.finish(svc)
    assert fin["forfeiting"] is None and fin["reason"] == "collected", fin
    miss = fin["review_missing"]
    assert miss and miss[0]["seat"] == "B" and miss[0]["after_unit"] == unit, miss
    assert fin["seats"]["B"]["reviews_missing"] >= 1 and fin["seats"]["A"]["reviews_submitted"] >= 1, fin["seats"]
    assert any(r["ev"] == "review_missing" and r["seat"] == "B" for r in rows(svc))


# ---------------------------------------------------------------------------------------------------- D2: phases
def test_prepare_deadline_counts_from_the_common_moment():
    with env(PREPARE_TIMEOUT_S=2.0, START_TIMEOUT_S=5):
        svc, post = tc.service(["A", "B"], fmt="duel")
        time.sleep(1.2)
        post["start"]("A", {})                   # a late first start does not move B's deadline
        until(lambda: svc.phase == "over", 6)
        took = time.monotonic() - svc.t0
        assert took < 2.8, took                  # the old rule: 1.2 + 5 s after the first start
        fin = tc.finish(svc)
    tc.check_no_show(svc, fin)


def test_prepare_deadline_without_prepare_timeout_from_the_service_start():
    """Core 0.2.38: without PREPARE_TIMEOUT_S the window (START_TIMEOUT_S) also opens at the service start (it used to
    open with the first start); see core/tests/test_evalunit.py."""
    with env(PREPARE_TIMEOUT_S=None, START_TIMEOUT_S=1):
        svc, post = tc.service(["A", "B"], fmt="duel")
        time.sleep(1.2)                          # the window has closed: nobody started, the match does not count
        assert svc.spec("A")[1]["phases"]["prepare"]["from"] == "service_start"
        fin = tc.finish(svc)
    assert fin["reason"] == "incomplete" and not fin["valid_trial"], fin


def check_wall_cap(svc, fin):
    """Core 0.4.0 (fw_pattern §7 decision 5): the wall-clock cap is a platform safety cut-off: the match ends
    wall_cap, a platform fault (void), never settled by the score, nobody forfeits."""
    assert fin["reason"] == "wall_cap" and fin["termination"] == "wall_cap" and fin["winner"] is None, fin
    assert not fin["valid_trial"] and fin["forfeiting"] is None, fin
    assert fin["faults"] and fin["faults"][0]["class"] == "platform" and fin["faults"][0]["code"] == "wall_cap", fin
    assert fin["failure_hint"] == {"class": "infrastructure", "reason": "wall_cap"}, fin["failure_hint"]
    assert all(v["state"] == "infra_failure" for v in fin["seat_status"].values()), fin["seat_status"]
    assert any(r["ev"] == "match_timeout" for r in rows(svc))


def test_match_timeout_two_sides_is_a_platform_cut_off():
    with env(PREPARE_TIMEOUT_S=10, MATCH_TIMEOUT_S=0.2):
        svc, post = tc.service(["A", "B"], fmt="duel")
        assert svc.spec("A")[1]["phases"]["match"]["timeout_s"] == 0.2
        for s in "AB":
            threading.Thread(target=tc.play, args=(svc, post, s), daemon=True).start()
        fin = tc.finish(svc)
    check_wall_cap(svc, fin)
    assert fin["steps"] < 90                     # before the fixture's natural end (3 units x 30 steps)
    assert fin["deterministic"], fin


def test_match_timeout_single_side_is_a_platform_cut_off():
    with env(PREPARE_TIMEOUT_S=10, MATCH_TIMEOUT_S=0.2):
        svc, post = tc.service(["A"], fmt="single")
        threading.Thread(target=tc.play, args=(svc, post, "A"), daemon=True).start()
        fin = tc.finish(svc)
    check_wall_cap(svc, fin)


def test_wall_cap_counts_from_t0():
    """eo-taskspec/1 timing.wall_cap_s (RO_WALL_CAP_S here): from t0, through the preparation too."""
    with env(PREPARE_TIMEOUT_S=30, RO_WALL_CAP_S=0.6):
        svc, post = tc.service(["A", "B"], fmt="duel")
        assert svc.deadlines_now()["wall_cap_left_s"] <= 0.6
        fin = tc.finish(svc)                     # nobody starts: the cap, not the preparation window, ends it
    check_wall_cap(svc, fin)
    assert fin["steps"] == 0


def test_turn_prepare_deadline_common_moment_and_clock_starts_with_play():
    with env(PREPARE_TIMEOUT_S=2.0, START_TIMEOUT_S=5):
        svc, post = tc.turn_service(["A", "B"])
        time.sleep(1.2)
        out = post["start"]("A", {})[1]
        assert out["deadlines"]["prepare_left_s"] < 1.0, out
        until(lambda: svc.phase == "over", 6)
        assert time.monotonic() - svc.t0 < 3.2       # the watchdog polls every 0.5 s; old rule: 1.2 + 5
        fin = tc.finish(svc)
    tc.check_no_show(svc, fin)
    with env(PREPARE_TIMEOUT_S=5.0, CLOCK_S=50):
        svc, post = tc.turn_service(["A", "B"])
        time.sleep(1.0)                          # preparation time: no clock runs
        post["start"]("A", {})
        post["start"]("B", {})
        assert svc.phase == "play"
        assert svc.seats["A"].clock_left() > 49.5 and svc.seats["B"].clock_left() > 49.5
        spec = svc.spec("A")[1]
        assert "development world" in spec["clock"]["development_world"] and spec["clock"]["start_window_s"] == 5.0
        st = svc.routes(False)["status"]("A", {})[1]
        assert st["deadlines"]["prepare_left_s"] is None and st["deadlines"]["match_left_s"] is None
        svc.end("collected")
        tc.finish(svc)


def test_turn_match_timeout():
    with env(PREPARE_TIMEOUT_S=10, MATCH_TIMEOUT_S=0.3):
        svc, post = tc.turn_service(["A", "B"])
        post["start"]("A", {})
        post["start"]("B", {})
        fin = tc.finish(svc)
    check_wall_cap(svc, fin)


# ---------------------------------------------------------------------------------------------------- D3
def ident(sha, pid, start=7):
    return deploys.from_headers({"X-RO-Program-Sha": sha, "X-RO-Program-Files": "3",
                                 "X-RO-Proc": json.dumps({"pid": pid, "start": start, "argv": ["python3", "p.py"],
                                                          "via": "game", "interactive": False})})


def test_deploys_rows_from_synthetic_headers():
    svc, post = tc.service(["A", "B"], fmt="duel")
    post["start"]("A", {})
    post["start"]("B", {})
    until(lambda: svc.phase == "running")
    act = {"type": "move", "v": 0.1, "entity": "e0"}
    for who in (ident("aaaa", 11), ident("aaaa", 11), ident("bbbb", 11), ident("bbbb", 12), None):
        deploys.bind(who)
        while svc.phase != "running":            # a review: both seats send ready
            for s in "AB":
                if svc.phase == "review" and not svc.seats[s].ready:
                    post["ready"](s, {"why": "w", "plan": "p"})
            time.sleep(0.01)
        code, out = post["act"]("A", act)
        assert code == 200, out
    deploys.bind(None)
    svc.end("collected")
    fin = tc.finish(svc)
    d = [r for r in fin["deploys"] if r["seat"] == "A"]
    assert [r["n"] for r in d] == [1, 2, 3, 4], d
    assert [r["program_sha"] for r in d] == ["aaaa", "bbbb", "bbbb", None], d
    assert [r["acts"] for r in d] == [2, 1, 1, 1] and all(r["source"] == "client" for r in d)
    assert d[0]["proc"]["pid"] == 11 and d[2]["proc"]["pid"] == 12 and "proc" not in d[3]
    for r in d:
        assert r["effect_k"] is not None and r["effect_k"] >= r["first_k"], r
    assert d[1]["first_k"] >= d[0]["effect_k"]
    ep = rows(svc)
    rec = [r for r in ep if r["ev"] == "act_received" and r["seat"] == "A"]
    assert [r["deploy"] for r in rec] == [1, 1, 2, 3, 4] and rec[0]["client"]["program_sha"] == "aaaa"
    assert len([r for r in ep if r["ev"] == "deploy"]) == 4
    assert fin["deterministic"], fin          # diagnostics only: the replay is unchanged


def test_deploys_turn_and_no_onboard():
    """Core 0.3.0: no on-board controller rows (open control: every act goes through /act); the turn protocol records
    the act's program version."""
    assert not hasattr(deploys.Deploys(), "onboard") and "onboard" not in deploys.ACTORS
    svc, post = tc.turn_service(["A", "B"])
    post["start"]("A", {})
    post["start"]("B", {})
    deploys.bind(ident("cccc", 5))
    try:
        code, out = post["act"]("A", {"v": 0.5})
        assert code == 200, out
    finally:
        deploys.bind(None)
    svc.end("collected")
    fin = tc.finish(svc)
    assert [(r["seat"], r["program_sha"], r["first_k"], r["effect_k"]) for r in fin["deploys"]] == \
        [("A", "cccc", 0, 0)], fin["deploys"]


def test_from_headers_sanitizes():
    assert deploys.from_headers({}) is None
    got = deploys.from_headers({"X-RO-Program-Sha": "zz;rm", "X-RO-Proc": "{bad"})
    assert got is None or got["program_sha"] is None
    got = deploys.from_headers({"X-RO-Proc": json.dumps({"pid": "x", "argv": ["a" * 150] * 20, "via": "evil"})})
    assert got["proc"]["argv"] == ["a" * 150] * 8 and "pid" not in got["proc"] and "via" not in got["proc"]
    assert deploys.from_headers({"X-RO-Proc": json.dumps({"argv": ["a" * 999] * 20})}) is None    # > 4 KiB


def test_client_program_identity():
    d = Path(tempfile.mkdtemp(prefix="d3-prog-"))
    (d / "play.py").write_text("print(1)\n")
    (d / "lib").mkdir()
    (d / "lib" / "ctl.toml").write_text("k = 1\n")
    (d / "views").mkdir()
    (d / "views" / "x.py").write_text("ignored\n")
    (d / "log.txt").write_text("not a program\n")
    cache = {}
    sha1, n1 = client.program_sha(str(d), cache)
    assert n1 == 2 and len(sha1) == 16
    (d / "log.txt").write_text("changed log\n")
    (d / "img.png").write_bytes(b"\x89PNG")
    assert client.program_sha(str(d), cache) == (sha1, 2)       # logs and images never make a new version
    time.sleep(0.01)
    (d / "play.py").write_text("print(2)\n")
    sha2, _ = client.program_sha(str(d), cache)
    assert sha2 != sha1 and client.program_sha(str(d), {})[0] == sha2      # the cache never hides an edit
    me = client.proc_ident("client")
    assert me["pid"] == os.getpid() and me["via"] == "client" and isinstance(me["start"], int)
    with env(RO_PROGRAM_DIR=str(d)):
        h = client.Ident("client").headers()
    got = deploys.from_headers(h)
    assert got["program_sha"] == sha2 and got["program_files"] == 2 and got["proc"]["pid"] == os.getpid(), got
    # the `game` command sends the same headers (core 0.5.3: the same rules without the client module's imports;
    # core/tests/test_game_fast.py compares them in more cases)
    game = {"__name__": "game"}
    exec(compile((ROOT / "core" / "game.py").read_text().replace("@@COMMANDS@@", "{}"), "game", "exec"), game)
    with env(RO_PROGRAM_DIR=str(d)):
        game["_CF"].update(game["_settings"]())
        assert game["ident_headers"]({}) == client.Ident("game", os.getppid()).headers()
    assert game["_client"]() is client


def test_deploys_over_http_from_the_client_and_the_game_command():
    """End to end: core/client.py and the `game` command (core/game.py, run from a program through `sh -c`) send the
    headers; the HTTP layer binds them; final.json names the program process (not the wrapper shell)."""
    import socket
    import subprocess
    from core.http import make_server
    svc, post = tc.service(["A", "B"], fmt="duel")
    svc.period = svc.m.dt * 20       # 0.2 s per step: the match outlasts the subprocesses on a loaded host (it ended
    with socket.socket() as so:      # before the fifth `game act` once, at 10 ms per step)
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    srv = make_server(svc, ("A", "B"), {}, port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    work = Path(tempfile.mkdtemp(prefix="d3-http-"))
    out_dir = work / "output"
    out_dir.mkdir()
    (out_dir / "bot.py").write_text("# the seat's program\n")
    game = (ROOT / "core" / "game.py").read_text().replace("@@COMMANDS@@", "{}").replace("@@SHORTCUTS@@", "")
    (work / "game").write_text(game)
    shutil.copy(ROOT / "core" / "client.py", work / "ro_client.py")      # as in a seat: `game` imports ro_client
    shutil.copy(ROOT / "core" / "taskspec.py", work / "ro_taskspec.py")  # and ro_client its settings (core 0.4.0)
    prog = work / "prog.py"
    act = json.dumps({"type": "move", "v": 0.2, "entity": "e0"})
    prog.write_text("import subprocess, sys\n"
                    f"subprocess.run(['sh', '-c', sys.executable + ' {work / 'game'} act ' + repr({act!r})], "
                    "check=True, stdout=subprocess.DEVNULL)\n")
    try:
        base = f"http://127.0.0.1:{port}"
        with env(RO_PROGRAM_DIR=str(out_dir), SIM_URL=base, SEAT="A"):
            a = client.Seat(base, "A", timeout=10)
            b = client.Seat(base, "B", timeout=10)
            a.call("start", {})
            b.call("start", {})
            until(lambda: svc.phase == "running")
            assert "took_effect" in a.call("act", json.loads(act))
            for _ in range(5):                   # an act that meets a review (409) records nothing: again
                until(lambda: svc.phase == "running" or svc.phase == "review" and
                      [post["ready"](s, {"why": "w", "plan": "p"}) for s in "AB" if not svc.seats[s].ready] and False)
                subprocess.run([sys.executable, str(prog)], check=True, timeout=60, env=dict(os.environ))
                if len(svc.deploys.rows) == 2:
                    break
        svc.end("collected")
        fin = tc.finish(svc)
    finally:
        srv.shutdown()
    d = fin["deploys"]
    assert len(d) == 2, d
    assert d[0]["proc"]["via"] == "client" and d[0]["proc"]["pid"] == os.getpid() and d[0]["program_files"] == 1
    assert d[1]["proc"]["via"] == "game" and d[1]["proc"]["argv"][-1].endswith("prog.py"), d[1]
    assert d[1]["proc"]["interactive"] is False and d[0]["program_sha"] == d[1]["program_sha"]
    assert all(r["effect_k"] is not None for r in d)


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
