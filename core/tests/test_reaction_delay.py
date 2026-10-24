"""The reaction delay D (IMPL-CORE item 3; fw_pattern §7 decision 4; eo-seat/1 9.3): an act the service receives at
step r takes effect at the boundary e = r + D + L, the same for every seat and whatever the seat had seen; up to
K = D + L + 1 acts per robot may be in flight (a parameter: TaskSpec action.in_flight_per_robot); a second act for the
same robot with the same effect step is refused (409 effect_step_conflict); the reply comes after the effect and names
received_step, effect_step and act_id; the derived limits keep the control period's rate, open requests n K + 3.
On the realtime fixture (core/tests/fixture), in process. Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_reaction_delay.py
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
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from core import taskspec  # noqa: E402
from core.episode import load_plugin, read_rows  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

FIXTURE = HERE / "fixture"


@contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        taskspec.reset()
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        taskspec.reset()


def plugin_with(react: int) -> str:
    d = Path(tempfile.mkdtemp(prefix="rd-fixture-"))
    for f in ("plugin.py", "sport.toml"):
        shutil.copy(FIXTURE / f, d / f)
    with open(d / "sport.toml", "a") as f:
        f.write(f"\n[timing]\nreaction_delay_steps = {react}\n")
    return str(d / "plugin.py")


def taskspec_file(**action) -> str:
    d = Path(tempfile.mkdtemp(prefix="rd-ts-"))
    (d / "taskspec.json").write_text(json.dumps({
        "schema": "eo-taskspec/1", "task_key": "fixture-delay", "sport": "fixture", "track": "engineer",
        "protocol": "realtime", "action": action}))
    return str(d / "taskspec.json")


def service(plugin, seats=("A", "B"), sides=None, slowdown=20.0, sport=None, **envs):
    """A running realtime service on the fixture (dt 10 ms: slowdown 20 = 0.2 s per step), both seats started."""
    with env(**{f"PLAYER_MODE_{s}": "oracle" for s in seats}, RO_T0="service_start", READY_TIMEOUT_S="30",
             PREPARE_TIMEOUT_S="60", **envs):
        cfg = MatchConfig(sport="fixture", format="team" if sides else "duel", seats=tuple(seats), seed=1,
                          slowdown=slowdown, sides=sides)
        svc = RealtimeService(sport or load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="rd-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    post = svc.routes(True)
    for s in seats:
        post["start"](s, {})
    until(lambda: svc.phase == "running", 10)
    threading.Thread(target=reviews, args=(svc, post), daemon=True).start()
    return svc, post


def reviews(svc, post):
    while svc.phase != "over":
        if svc.phase == "review":
            for s in list(svc.due()):
                if not svc.seats[s].ready:
                    try:
                        post["ready"](s, {"why": "w", "plan": "p"})
                    except Exception:  # noqa: BLE001
                        pass
        time.sleep(0.01)


def until(pred, timeout=10.0):
    t = time.time()
    while time.time() - t < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.005)
    raise AssertionError("timed out")


def next_step(svc, k=None, margin=10):
    """Wait until the world is running at a step after k (default: the current step), at least `margin` steps before
    the fixture's unit end (every 30 steps), so that an act received now takes effect in this unit."""
    k = svc.m.k if k is None else k
    return until(lambda: svc.phase == "running" and svc.m.k > k and 0 < svc.m.k % 30 <= 30 - margin and svc.m.k, 30)


def finish(svc):
    svc.end("collected")
    until(lambda: svc.finalized and graded(svc), 60)


def graded(svc) -> bool:
    try:
        return bool(json.loads((svc.data / "final.json").read_text()).get("graded_ready"))
    except (OSError, ValueError):
        return False


class Async:
    """An act request in its own thread (the reply comes after the effect)."""

    def __init__(self, post, seat, body):
        self.out = None
        self.t = threading.Thread(target=self.run, args=(post, seat, body), daemon=True)
        self.t.start()

    def run(self, post, seat, body):
        self.out = post["act"](seat, body)

    def get(self, timeout=10):
        self.t.join(timeout)
        assert self.out is not None, "the act did not return"
        return self.out


def mv(entity="e0", v=0.1):
    return {"type": "move", "v": v, "entity": entity}


# ------------------------------------------------------------------------------------------------------- tests
def test_effect_step_is_the_receive_step_plus_d_and_the_reply_follows_the_effect():
    svc, post = service(plugin_with(3))
    try:
        assert svc.react == 3 and svc.k_cap == 4 and svc.limits["A"]["in_flight_per_robot"] == 4
        for _ in range(3):
            next_step(svc)
            code, out = post["act"]("A", mv())
            assert code == 200, out
            assert out["effect_step"] == out["received_step"] + 3 == out["took_effect"]["step"], out
            assert out["now"]["step"] > out["took_effect"]["step"], out              # the receipt after the effect
            assert isinstance(out["act_id"], int) and "late_steps" not in out["took_effect"], out
        rows = [r for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "cmd" and r["seat"] == "A"]
        assert all(r["k"] == r["received_step"] + 3 for r in rows), rows
    finally:
        finish(svc)


def test_a_seat_s_old_observation_does_not_shorten_its_delay():
    """Before core 0.4.0 the delay counted from the state the seat had last been sent (seen): a seat that had not
    observed for a while got its act at the next boundary. Now D counts from the receipt, for every seat."""
    svc, post = service(plugin_with(2))
    try:
        post["observe"]("A", {})                                       # seen = this step
        k = svc.m.k
        until(lambda: svc.m.k >= k + 6 and svc.phase == "running" and svc.m.k % 30 not in (0, 29), 10)
        code, out = post["act"]("A", mv())
        assert code == 200 and out["effect_step"] - out["received_step"] == 2, out
        assert out["took_effect"]["seen_step"] <= k + 1 and out["took_effect"]["step"] - k > 2, out
    finally:
        finish(svc)


def test_team_matches_use_the_receive_step_not_the_side_s_seen():
    sides = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
    svc, post = service(plugin_with(2), seats=tuple(sides), sides=sides)
    get = svc.routes(False)
    stop = threading.Event()

    def poll():                                                       # the teammate polls all the time
        while not stop.is_set():
            get["status"]("A2", {})
            time.sleep(0.01)
    threading.Thread(target=poll, daemon=True).start()
    try:
        for _ in range(3):
            next_step(svc)
            code, out = post["act"]("A1", mv("e1"))
            assert code == 200 and out["effect_step"] == out["received_step"] + 2, out
    finally:
        stop.set()
        finish(svc)


def test_d_plus_one_in_flight_pipeline():
    """K = D + 1 by default: one act per robot per step, D + 1 steps in a row, all in flight together, each taking
    effect D steps after it was received."""
    svc, post = service(plugin_with(3), slowdown=40.0)               # 0.4 s per step
    try:
        k = next_step(svc)
        pend = []
        for i in range(4):
            pend.append(Async(post, "A", mv(v=0.1 * (i + 1))))
            until(lambda: len(svc.flight["A"].get("e0", ())) == i + 1, 5)
            if i < 3:
                kk = svc.m.k
                until(lambda: svc.m.k > kk, 5)
        assert len(svc.flight["A"]["e0"]) == 4                        # D + 1 in flight
        outs = [p.get() for p in pend]
        assert all(c == 200 for c, _ in outs), outs
        steps = [o["took_effect"]["step"] for _, o in outs]
        assert steps == sorted(steps) and len(set(steps)) == 4, steps
        assert all(o["effect_step"] == o["received_step"] + 3 for _, o in outs), outs
        assert k <= outs[0][1]["received_step"]
    finally:
        finish(svc)


def test_same_effect_step_is_409_and_the_in_flight_cap_is_429():
    svc, post = service(plugin_with(0), slowdown=60.0, RO_TASKSPEC=taskspec_file(reaction_delay_steps=3,
                                                                                in_flight_per_robot=2))
    try:
        assert svc.react == 3 and svc.k_cap == 2, (svc.react, svc.k_cap)
        assert svc.limits["A"]["open_requests"] == max(4, 2 * 2 + 3) and svc.limits["A"]["in_flight_per_robot"] == 2
        spec = svc.spec("A")[1]
        assert spec["action"]["in_flight_per_robot"] == 2 and spec["action"]["reaction_delay_steps"] == 3, spec
        assert spec["request_limits"]["in_flight_per_robot"] == 2, spec["request_limits"]
        next_step(svc)
        first = Async(post, "A", mv(v=0.2))
        until(lambda: svc.flight["A"].get("e0"), 5)
        code, out = post["act"]("A", mv(v=0.3))                       # the same step: the same effect step
        assert code == 409 and out["code"] == "effect_step_conflict", (code, out)
        k = svc.m.k
        until(lambda: svc.m.k > k and svc.phase == "running", 5)
        second = Async(post, "A", mv(v=0.4))                          # next step: accepted, 2 in flight
        until(lambda: len(svc.flight["A"].get("e0", ())) == 2, 5)
        k = svc.m.k
        until(lambda: svc.m.k > k, 5)
        if len(svc.flight["A"].get("e0", ())) == 2:                   # still 2 in flight: the cap
            code, out = post["act"]("A", mv(v=0.5))
            assert code == 429 and out["code"] == "in_flight", (code, out)
            assert svc.seats["A"].stats.get("act_busy", 0) >= 1
        assert first.get()[0] == 200 and second.get()[0] == 200
        assert svc.seats["A"].stats.get("refused_conflict") == 1
    finally:
        finish(svc)


def test_client_wait_false_acts_every_step_and_keeps_request_ids():
    """core 0.4.5 (the act-latency review, 10-23): ro_client's blocking act returns after the effect, so a loop of
    blocking acts gets one act per D + 1 steps; Seat.act(..., wait=False) returns at once and, one act sent per control
    period, gets one act per step, each still taking effect D steps after its receipt; the reply keeps its request id,
    and the same id again is a duplicate (never a second effect)."""
    import socket
    from core import client
    from core.http import make_server
    svc, post = service(plugin_with(3), seats=("A",), slowdown=20.0)          # 0.2 s per step, K = 4
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    srv = make_server(svc, ("A",), {}, port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        seat = client.Seat(f"http://127.0.0.1:{port}", "A", timeout=30)
        next_step(svc, margin=20)
        blocking = [seat.act(mv(v=0.1)) for _ in range(3)]                      # each reply after its effect
        assert all("took_effect" in o for o in blocking), blocking
        gaps = [b["received_step"] - a["received_step"] for a, b in zip(blocking, blocking[1:])]
        assert all(g >= 4 for g in gaps), gaps                                  # at most one act per D + 1 steps
        next_step(svc, margin=20)
        t0 = time.monotonic()
        futs = []
        for i in range(6):
            futs.append(seat.act(mv(v=0.1 + 0.01 * i), wait=False))
            assert time.monotonic() - t0 < svc.period * (i + 1), "wait=False must not wait for the effect"
            time.sleep(max(0.0, t0 + (i + 1) * svc.period - time.monotonic()))
        outs = [f.result(timeout=30) for f in futs]
        assert all("took_effect" in o and o["request_id"] == f.request_id for o, f in zip(outs, futs)), outs
        assert all(o["effect_step"] == o["received_step"] + 3 for o in outs), outs
        rs = [o["received_step"] for o in outs]
        assert rs == sorted(rs) and len(set(rs)) == 6 and rs[-1] - rs[0] <= 7, rs   # about one act per step
        again = seat.act(mv(v=0.5), request_id=futs[0].request_id)              # the same id: the first reply
        assert again.get("duplicate") is True and again["act_id"] == outs[0]["act_id"], again
        seat.close()
    finally:
        srv.shutdown()
        finish(svc)


class SlowPlan:
    """A layer whose planning (prepare, off the lock) takes `secs`: with a small L the effect comes late."""

    def __init__(self, inner, secs):
        self.inner, self.secs = inner, secs
        self.worker = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def snapshot(self, seat, cmd, match, ordinal):
        return {"k": match.k}

    def prepare(self, job):
        time.sleep(self.secs)
        return None


class SlowSport:
    def __init__(self, plugin, secs):
        self.base, self.secs = load_plugin(plugin), secs
        self.name, self.protocol, self.revision = self.base.name, self.base.protocol, self.base.revision
        self.workers, self.source_dirs = (), self.base.source_dirs

    def build(self, cfg):
        return self.base.build(cfg)

    def action_layer(self, level):
        return SlowPlan(self.base.action_layer(level), self.secs)


def test_a_late_plan_is_reported_in_the_receipt_and_the_report():
    """L counts the planning budget; a plan that takes longer takes effect late: took_effect.late_steps, and the
    reaction report counts it (planning ran late: the platform's integrity, never the agent's extra time)."""
    plugin = plugin_with(0)
    svc, post = service(plugin, slowdown=10.0, sport=SlowSport(plugin, 0.45),           # 0.1 s per step
                        RO_TASKSPEC=taskspec_file(reaction_delay_steps=1, layer_delay_steps=1))
    try:
        assert svc.react == 1 and svc.plan == 1 and svc.k_cap == 3
        next_step(svc)
        code, out = post["act"]("A", mv())
        assert code == 200 and out["effect_step"] == out["received_step"] + 2, out
        assert out["took_effect"]["late_steps"] >= 1, out
        assert out["took_effect"]["step"] == out["effect_step"] + out["took_effect"]["late_steps"], out
    finally:
        finish(svc)
    fin = json.loads((svc.data / "final.json").read_text())
    by = fin["reaction"]["by_seat"]["A"]
    assert fin["reaction"]["layer_delay_steps"] == 1 and by["late"] >= 1 and by["late_steps_max"] >= 1, fin["reaction"]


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
