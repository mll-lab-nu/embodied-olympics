"""Tests of the evaluation unit (core 0.2.38, pilot-evalunit): the ready barriers (the preparation deadline from the
service start, the review deadline from the freeze, never from a seat's ready; every seat due ready -> run at once;
an early-ready seat keeps developing), one action interface (the actor of every applied act: agent / program /
program_raw; /spec arbitration), the match_start row, and the development access window (devworld_access =
throughout | preparation | preparation_review; turn sports closed off the seat's own turn) through the sim's gate file
and the practice service. Realtime fixture core/tests/fixture, turn fixture core/tests/fixture_turn. Run in the sim
image:
    docker run --rm --cpus 4 --memory 6g --pids-limit 512 -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \\
        python3 core/tests/test_evalunit.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_core as tc  # noqa: E402  (sets READY_TIMEOUT_S=1.5, START_TIMEOUT_S=5, BARRIER_LEAD_S=0.05)
from test_d2d3 import env, ident, rows, until  # noqa: E402

from core import deploys, practice  # noqa: E402
from core.sport import MatchConfig, Refused  # noqa: E402

FIXTURE = str(Path(__file__).resolve().parent / "fixture" / "plugin.py")
FIXTURE_TURN = str(Path(__file__).resolve().parent / "fixture_turn" / "plugin.py")


def resolve_review(svc, post, seats="AB"):
    while svc.phase == "review":
        for s in seats:
            if svc.phase == "review" and not svc.seats[s].ready and s in svc.due():
                post["ready"](s, {"why": "w", "plan": "p"})
        time.sleep(0.01)


# ---------------------------------------------------------------------------------------------- 1. ready barriers
def test_prepare_barrier_two_seats_staggered():
    """A ready at 0.3 s, B at 1.0 s: the match starts right after B (not at the deadline); the deadline is the service
    start + PREPARE_TIMEOUT_S and A's ready does not move it; A keeps using the service while it waits."""
    with env(PREPARE_TIMEOUT_S=6):
        svc, post = tc.service(["A", "B"], fmt="duel")
        dl = svc.ready_deadline
        assert abs(dl - (svc.t0 + 6)) < 1e-6
        time.sleep(0.3)
        code, out = post["start"]("A", {})
        assert code == 200 and svc.ready_deadline == dl and svc.phase == "prepare", out
        assert 5.3 <= out["deadlines"]["prepare_left_s"] <= 5.8, out["deadlines"]
        time.sleep(0.4)                           # A is ready and keeps developing: status / observe answer
        assert svc.status("A", {})[0] == 200 and svc.observe("A", {})[0] == 200
        assert svc.phase == "prepare" and svc.ready_deadline == dl
        time.sleep(0.3)
        t_b = time.monotonic()
        assert post["start"]("B", {})[0] == 200
        until(lambda: svc.match_t0 is not None, 2)
        assert svc.match_t0 - t_b < 0.5, svc.match_t0 - t_b      # at once (BARRIER_LEAD_S), not at the deadline
        assert svc.match_t0 < dl - 4
        ms = [r for r in rows(svc) if r["ev"] == "match_start"]
        assert len(ms) == 1 and ms[0]["k"] == 0, ms
        spec = svc.spec("A")[1]
        assert spec["phases"]["prepare"]["from"] == "service_start" and spec["start"]["opens"] == "service_start"
        svc.end("collected")
        tc.finish(svc)


def test_prepare_deadline_without_prepare_timeout_counts_from_service_start():
    """No PREPARE_TIMEOUT_S: START_TIMEOUT_S is the window, still from the service start (it used to open with the
    first start: an early start then moved the other seat's deadline). Both protocols."""
    with env(PREPARE_TIMEOUT_S=None, START_TIMEOUT_S=1.5):
        svc, post = tc.service(["A", "B"], fmt="duel")
        time.sleep(1.0)
        post["start"]("A", {})
        until(lambda: svc.phase == "over", 4)
        took = time.monotonic() - svc.t0
        assert took < 2.2, took                   # the old rule: 1.0 + 1.5 s
        assert svc.spec("A")[1]["phases"]["prepare"]["from"] == "service_start"
        fin = tc.finish(svc)
    tc.check_no_show(svc, fin)
    with env(PREPARE_TIMEOUT_S=None, START_TIMEOUT_S=1.5):
        svc, post = tc.turn_service(["A", "B"])
        time.sleep(1.0)
        post["start"]("A", {})
        until(lambda: svc.phase == "over", 4)
        assert time.monotonic() - svc.t0 < 2.6       # the watchdog polls every 0.5 s; the old rule: 2.5 + 0.5
        fin = tc.finish(svc)
    tc.check_no_show(svc, fin)


def test_review_barrier_counts_from_the_freeze():
    """Review 1: A ready at +0.2 s, B at +0.6 s: the deadline (freeze + READY_TIMEOUT_S = 1.5 s) never moves, the world
    runs right after B. Review 2: A ready at +0.9 s, B never: at freeze + 1.5 s (not at A's ready + 1.5 s) the world
    runs again (core 0.4.0: nobody loses; B's review is recorded missing)."""
    svc, post = tc.service(["A", "B"], fmt="duel")
    post["start"]("A", {})
    post["start"]("B", {})
    until(lambda: svc.phase == "review")
    t_f, dl = time.monotonic(), svc.ready_deadline
    assert abs(dl - (t_f + 1.5)) < 0.1
    time.sleep(0.2)
    code, out = post["ready"]("A", {"why": "w", "plan": "p"})
    assert code == 200 and svc.ready_deadline == dl, out
    assert 1.1 <= out["deadlines"]["review_left_s"] <= 1.35, out["deadlines"]
    time.sleep(0.4)
    assert svc.phase == "review" and svc.ready_deadline == dl
    t_b = time.monotonic()
    assert post["ready"]("B", {"why": "w", "plan": "p"})[0] == 200
    until(lambda: svc.phase != "review", 1)
    assert time.monotonic() - t_b < 0.4
    until(lambda: svc.phase == "review")
    t_f2, unit = time.monotonic(), svc.m.unit()
    time.sleep(0.9)
    post["ready"]("A", {"why": "w", "plan": "p"})
    until(lambda: svc.phase != "review" or svc.m.unit() != unit, 3)
    assert 1.4 <= time.monotonic() - t_f2 < 1.9, time.monotonic() - t_f2     # A's ready + 1.5 would be > 2.4
    svc.end("collected")
    fin = tc.finish(svc)
    assert fin["forfeiting"] is None and fin["review_missing"][-1]["seat"] == "B", fin


# ---------------------------------------------------------------------------------------------- 2. one interface
def test_actor_of_every_applied_act():
    agent = deploys.from_headers({"X-RO-Program-Sha": "aaaa", "X-RO-Proc": json.dumps(
        {"pid": 40, "start": 1, "argv": ["agent-cli"], "via": "game", "interactive": True})})
    assert deploys.actor_of(agent) == "agent" and deploys.actor_of(ident("bbbb", 50)) == "program"
    assert deploys.actor_of(None) == "program_raw"
    svc, post = tc.service(["A", "B"], fmt="duel")
    post["start"]("A", {})
    post["start"]("B", {})
    act = {"type": "move", "v": 0.1, "entity": "e0"}
    for who in (agent, ident("bbbb", 50), ident("bbbb", 50), None):
        deploys.bind(who)
        until(lambda: svc.phase == "running" or svc.phase == "review" and resolve_review(svc, post) is None
              and False, 5)
        code, out = post["act"]("A", act)
        if code == 409:                           # met a unit end: once more
            resolve_review(svc, post)
            until(lambda: svc.phase == "running", 5)
            code, out = post["act"]("A", act)
        assert code == 200, out
    deploys.bind(None)
    svc.end("collected")
    fin = tc.finish(svc)
    assert fin["control_sources"] == {"A": {"agent": 1, "program": 2, "program_raw": 1}}, fin["control_sources"]
    assert [r["actor"] for r in fin["deploys"]] == ["agent", "program", "program_raw"], fin["deploys"]
    ep = rows(svc)
    assert [r["actor"] for r in ep if r["ev"] == "act_received"] == ["agent", "program", "program", "program_raw"]
    assert sorted(r.get("actor") for r in ep if r["ev"] == "effect") == ["agent", "program", "program", "program_raw"]
    spec = svc.spec("A")[1]
    assert "same act endpoint" in spec["arbitration"] and "latest applied command wins" in spec["arbitration"]
    assert "on-board" not in spec["arbitration"]           # the new framework: no on-board controller
    tsvc, tpost = tc.turn_service(["A", "B"])
    assert "same act endpoint" in tsvc.spec("A")[1]["arbitration"]
    tsvc.end("collected")
    tc.finish(tsvc)
    assert fin["deterministic"], fin            # the record only: the replay is unchanged


# ---------------------------------------------------------------------------------------------- 4. access window
def worlds_for(access, gate, plugin=FIXTURE, seat="A", turn=False):
    with env(DEVWORLD_ACCESS=access, DEVWORLD_GATE=gate, DEVWORLD_PROTOCOL="turn" if turn else None):
        if turn:
            cfg = MatchConfig(sport="fixture_turn", format="duel", seats=("A", "B"), seed=1, first="A",
                              action_level="low")
        else:
            cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0,
                              action_level="low")
        from core import spec as spec_mod
        return practice.Worlds(plugin, cfg, seat, spec_mod.load(plugin))


def expect(code, fn, *a):
    try:
        out = fn(*a)
    except Refused as exc:
        assert exc.code == code, (exc.code, str(exc))
        return str(exc)
    assert out[0] == code, out
    return out[1]


def gate_state(gate):
    return json.loads(Path(gate).read_text())


def test_devworld_access_realtime():
    """throughout: never refused; preparation: open until the match starts, then every world closed and every call
    refused (403); preparation_review: open in the preparation and the reviews, paused (409) while the world runs,
    the open world kept unchanged across the pause. The sim writes the gate: running / review / running / over."""
    for access in ("throughout", "preparation", "preparation_review"):
        gate = os.path.join(tempfile.mkdtemp(prefix="gate-"), "state.json")
        with env(RO_DEVWORLD_GATE=gate if access != "throughout" else None):
            svc, post = tc.service(["A", "B"], fmt="duel")
        w = worlds_for(access, gate)
        try:
            code, new = w.new({"seed": 3})
            assert code == 200, new
            wid = new["id"]
            post["start"]("A", {})                        # A is ready and keeps developing
            code, st = w.call("step", {"id": wid, "acts": [], "n": 5})
            assert code == 200, st
            k_open = st["now"]["step"]
            with env(RO_DEVWORLD_GATE=gate if access != "throughout" else None):
                post["start"]("B", {})
                until(lambda: svc.phase == "running", 2)
                if access == "throughout":
                    assert not os.path.exists(gate)
                    assert w.call("step", {"id": wid, "acts": [], "n": 1})[0] == 200
                    assert w.new({"seed": 4})[0] == 200
                elif access == "preparation":
                    assert gate_state(gate)["state"] == "running"
                    msg = expect(403, w.new, {"seed": 4})
                    assert "preparation" in msg
                    expect(403, w.call, "step", {"id": wid, "acts": [], "n": 1})
                    assert w.w == {} and w.list()["now"] == "closed"
                    until(lambda: svc.phase == "review", 3)
                    expect(403, w.new, {"seed": 4})       # closed for good: also in the reviews
                else:
                    assert gate_state(gate)["state"] == "running"
                    expect(409, w.new, {"seed": 4})
                    expect(409, w.call, "observe", {"id": wid})
                    assert wid in w.w and w.list()["now"] == "paused"
                    until(lambda: svc.phase == "review", 3)
                    # the review gate is written right after the freeze (it reopens practice: late is the safe side)
                    until(lambda: gate_state(gate)["state"] == "review", 2)
                    code, st = w.call("step", {"id": wid, "acts": [], "n": 1})     # the same world, unchanged
                    assert code == 200 and st["now"]["step"] == k_open + 1, st
                    resolve_review(svc, post)
                    until(lambda: svc.phase == "running", 2)
                    assert gate_state(gate)["state"] == "running"
                    expect(409, w.call, "step", {"id": wid, "acts": [], "n": 1})
                svc.end("collected")
                tc.finish(svc)
                if access != "throughout":
                    assert gate_state(gate)["state"] == "over"
                    expect(403 if access == "preparation" else 409, w.new, {"seed": 5})
        finally:
            for i in list(w.w):
                w.close(i)


def test_devworld_turn_closed_on_the_opponents_turn():
    """A turn sport (the user's decision of 2026-10-19): whatever the access value, the seat's development world is
    closed during the opponent's turn (its clock does not run) and open on its own turn (throughout,
    preparation_review); the gate names the seat on turn. preparation: closed since the match start."""
    for access in ("throughout", "preparation_review", "preparation"):
        gate = os.path.join(tempfile.mkdtemp(prefix="gate-"), "state.json")
        with env(RO_DEVWORLD_GATE=gate):
            svc, post = tc.turn_service(["A", "B"])
            wa = worlds_for(access, gate, FIXTURE_TURN, "A", turn=True)
            wb = worlds_for(access, gate, FIXTURE_TURN, "B", turn=True)
            try:
                for w in (wa, wb):
                    assert w.new({"seed": 1})[0] == 200          # the preparation: open for both
                post["start"]("A", {})
                post["start"]("B", {})
                assert svc.phase == "play" and svc.on_turn == "A" and gate_state(gate)["on_turn"] == "A"
                if access == "preparation":
                    expect(403, wa.new, {"seed": 2})
                    expect(403, wb.new, {"seed": 2})
                else:
                    assert wa.new({"seed": 2})[0] == 200          # A on turn: open
                    msg = expect(409, wb.new, {"seed": 2})        # B off turn: closed, its world kept
                    assert "opponent's turn" in msg and len(wb.w) == 1 and wb.list()["now"] == "not_your_turn"
                    assert post["act"]("A", {"v": 0.5})[0] == 200
                    assert gate_state(gate)["on_turn"] == "A"     # A's review: still A's turn (its clock runs)
                    assert wa.new({"seed": 3})[0] == 200
                    assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 200
                    assert svc.on_turn == "B" and gate_state(gate)["on_turn"] == "B"
                    expect(409, wa.new, {"seed": 4})
                    wid = next(iter(wb.w))
                    assert wb.call("observe", {"id": wid})[0] == 200      # B's kept world, open again
                svc.end("collected")
                tc.finish(svc)
                assert gate_state(gate)["state"] == "over"
                expect(403 if access == "preparation" else 409, wb.new, {"seed": 9})
            finally:
                for w in (wa, wb):
                    for i in list(w.w):
                        w.close(i)


def test_practice_refuses_a_bad_access_value():
    try:
        worlds_for("sometimes", "")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown access value was accepted")
    try:
        worlds_for("preparation", "")
    except ValueError:
        pass
    else:
        raise AssertionError("preparation without a gate file was accepted")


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
