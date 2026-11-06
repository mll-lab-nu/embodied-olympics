"""The effect step (core 0.5.0, decided 10-28; eo-seat/1 9.3): an act the service receives at step r takes effect at
the boundary e = r + L (L: the action layer's planning budget, TaskSpec action.layer_delay_steps or sport.toml [timing]
layer_delay_steps; there is no reaction delay D any more), the same for every seat and whatever the seat had seen; up
to K = L + 1 acts per robot may be in flight (a parameter: TaskSpec action.in_flight_per_robot); a second act for the
same robot with the same effect step is refused (409 effect_step_conflict); the reply comes after the effect and names
received_step, effect_step and act_id; at L = 0 an act whose layer plans nothing is queued under the admission's lock,
so one act per robot per step with K = 1 is never late and never refused; the removed declaration is refused (sport.toml
[timing] reaction_delay_steps, TaskSpec action.reaction_delay_steps); final.json `reaction` reports each seat's program
latency (effect step - seen step) as a diagnostic. On the realtime fixture (core/tests/fixture), in process. Run in the
sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_effect_step.py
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


def plugin_with(layer: int | None = None, react: int | None = None) -> str:
    """The realtime fixture in a temporary directory; layer: its sport.toml declares [timing] layer_delay_steps (L);
    react: the removed [timing] reaction_delay_steps (refused)."""
    d = Path(tempfile.mkdtemp(prefix="rd-fixture-"))
    for f in ("plugin.py", "sport.toml"):
        shutil.copy(FIXTURE / f, d / f)
    lines = [f"layer_delay_steps = {layer}"] if layer is not None else []
    lines += [f"reaction_delay_steps = {react}"] if react is not None else []
    if lines:
        with open(d / "sport.toml", "a") as f:
            f.write("\n[timing]\n" + "\n".join(lines) + "\n")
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
def test_effect_step_is_the_receive_step_plus_l_and_the_reply_follows_the_effect():
    svc, post = service(plugin_with(layer=3))
    try:
        assert svc.plan == 3 and svc.k_cap == 4 and svc.limits["A"]["in_flight_per_robot"] == 4
        assert not hasattr(svc, "react")
        spec = svc.spec("A")[1]
        assert "reaction_delay_steps" not in spec["timing"] and "reaction_delay_steps" not in spec["action"], spec
        assert spec["action"]["layer_delay_steps"] == 3 and "r + L" in spec["action"]["rule"], spec["action"]
        for _ in range(3):
            next_step(svc)
            code, out = post["act"]("A", mv())
            assert code == 200, out
            assert out["effect_step"] == out["received_step"] + 3 == out["took_effect"]["step"], out
            assert out["now"]["step"] > out["took_effect"]["step"], out              # the receipt after the effect
            assert isinstance(out["act_id"], int) and "late_steps" not in out["took_effect"], out
            assert "seen_step" not in out["took_effect"] and "reaction_delay_steps" not in out["took_effect"], out
        rows = [r for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "cmd" and r["seat"] == "A"]
        assert all(r["k"] == r["received_step"] + 3 for r in rows), rows
        head = next(r for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "header")
        assert head["timing"] == {"effect_delay_steps": 0, "layer_delay_steps": 3}, head["timing"]
    finally:
        finish(svc)


def test_l0_takes_effect_at_the_next_boundary():
    """No L: K = 1, every act takes effect at the boundary of the step it was received at (e = r), never late."""
    svc, post = service(plugin_with())
    try:
        assert svc.plan == 0 and svc.k_cap == 1 and svc.limits["A"]["in_flight_per_robot"] == 1
        for _ in range(4):
            next_step(svc)
            code, out = post["act"]("A", mv())
            assert code == 200 and out["effect_step"] == out["received_step"] == out["took_effect"]["step"], out
            assert "late_steps" not in out["took_effect"], out
    finally:
        finish(svc)


def test_a_seat_s_old_observation_does_not_change_its_effect_step():
    """The effect step counts from the receipt for every seat: a seat that had not observed for a while still gets
    r + L; how long its program took after the state it answered is its own latency (the reaction report)."""
    svc, post = service(plugin_with(layer=2))
    try:
        post["observe"]("A", {})                                       # seen = this step
        k = svc.m.k
        until(lambda: svc.m.k >= k + 6 and svc.phase == "running" and svc.m.k % 30 not in (0, 29), 10)
        code, out = post["act"]("A", mv())
        assert code == 200 and out["effect_step"] - out["received_step"] == 2, out
        assert out["took_effect"]["step"] - k >= 8, out
    finally:
        finish(svc)
    fin = json.loads((svc.data / "final.json").read_text())
    by = fin["reaction"]["by_seat"]["A"]
    assert by["acts"] == 1 and by["on_time"] == 1 and by["program_latency_steps"]["max"] >= 8, fin["reaction"]
    assert "reaction_delay_steps" not in fin["reaction"] and fin["reaction"]["layer_delay_steps"] == 2


def test_team_matches_use_the_receive_step_not_the_side_s_seen():
    sides = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
    svc, post = service(plugin_with(layer=2), seats=tuple(sides), sides=sides)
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


def test_l_plus_one_in_flight_pipeline():
    """K = L + 1 by default: one act per robot per step, L + 1 steps in a row, all in flight together, each taking
    effect L steps after it was received."""
    svc, post = service(plugin_with(layer=3), slowdown=40.0)         # 0.4 s per step
    try:
        k = next_step(svc)
        pend = []
        for i in range(4):
            pend.append(Async(post, "A", mv(v=0.1 * (i + 1))))
            until(lambda: len(svc.flight["A"].get("e0", ())) == i + 1, 5)
            if i < 3:
                kk = svc.m.k
                until(lambda: svc.m.k > kk, 5)
        assert len(svc.flight["A"]["e0"]) == 4                        # L + 1 in flight
        outs = [p.get() for p in pend]
        assert all(c == 200 for c, _ in outs), outs
        steps = [o["took_effect"]["step"] for _, o in outs]
        assert steps == sorted(steps) and len(set(steps)) == 4, steps
        assert all(o["effect_step"] == o["received_step"] + 3 for _, o in outs), outs
        assert k <= outs[0][1]["received_step"]
    finally:
        finish(svc)


def test_same_effect_step_is_409_and_the_in_flight_cap_is_429():
    svc, post = service(plugin_with(), slowdown=60.0, RO_TASKSPEC=taskspec_file(layer_delay_steps=3,
                                                                               in_flight_per_robot=2))
    try:
        assert svc.plan == 3 and svc.k_cap == 2, (svc.plan, svc.k_cap)
        assert svc.limits["A"]["open_requests"] == max(4, 2 * 2 + 3) and svc.limits["A"]["in_flight_per_robot"] == 2
        spec = svc.spec("A")[1]
        assert spec["action"]["in_flight_per_robot"] == 2 and spec["action"]["layer_delay_steps"] == 3, spec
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


def test_l0_k1_one_act_per_step_under_load():
    """L = 0, K = 1 (the default for a joint layer): a program that sends one act per robot per control step without
    waiting for the replies (ro_client wait=False), on a host kept busy by CPU-bound threads, never meets 429 in_flight
    and is never late: the act is queued under the admission's lock, so no world step passes between its receipt and
    its queueing. Checked per step, whatever the load does to the arrival times: every admitted act takes effect once,
    at the step it was received at, and no two at the same step; two requests that reach the service within one step
    (transport jitter, the program's side, more often the busier the host) share their effect step, and the second is
    refused (409 effect_step_conflict) only for a step an act of the robot that took effect holds. How many acts take
    effect depends on the host's load (on a busy host a request takes several steps and arrivals bunch), so the test
    asserts these rules for every act and step, never a count beyond a few."""
    import re
    import socket
    from collections import Counter
    from core import client
    from core.http import make_server
    svc, post = service(plugin_with(), seats=("A",), slowdown=5.0)            # 50 ms per step, K = 1
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    srv = make_server(svc, ("A",), {}, port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    stop = threading.Event()

    def burn():                                                                 # load: the GIL and the CPU
        x = 0
        while not stop.is_set():
            for i in range(20000):
                x += i * i
    for _ in range(3):
        threading.Thread(target=burn, daemon=True).start()
    try:
        seat = client.Seat(f"http://127.0.0.1:{port}", "A", timeout=30)
        seat.senders()                      # the seat's limits (one /spec call) and its sender threads, before the loop
        sent, k_last = [], None                                                 # (v, future): v names the act
        t_end = time.monotonic() + 60.0
        while time.monotonic() < t_end and svc.phase != "over":                # the fixture's match: 90 steps
            k = svc.m.k
            if svc.phase != "running" or k == k_last or k % 30 in (0, 28, 29):   # (the fixture's units: 30 steps)
                time.sleep(0.002)
                continue
            k_last = k
            v = round(0.1 + 0.001 * len(sent), 6)
            sent.append((v, seat.act(mv(v=v), wait=False)))
        replies = []
        for v, f in sent:
            try:
                replies.append((v, f.result(timeout=30)))
            except Exception as exc:  # noqa: BLE001  (a timeout, a dropped connection: no code, fails below)
                replies.append((v, {"error": repr(exc)}))
        seat.close()
        ok = [(v, o) for v, o in replies if "took_effect" in o]
        other = [o for _, o in replies if "took_effect" not in o]
        conflicts = [o for o in other if o.get("code") == "effect_step_conflict"]
        held = Counter(o["effect_step"] for _, o in ok)                         # step -> acts in effect at it
        print(f"  {len(sent)} acts sent: {len(ok)} in effect ({sum(e + 1 in held for e in held)} at the step after "
              f"another's), {len(conflicts)} effect_step_conflict, {len(other) - len(conflicts)} at a unit's end",
              flush=True)
        # an act sent just before a unit's end may meet the review freeze (409 not_running / unit_ended), the match's
        # end the last ones (match_over); two acts in one step: effect_step_conflict, the rule at any L; never 429
        # in_flight at K = 1, never a timeout or a technical failure
        assert all(o.get("code") in ("not_running", "unit_ended", "match_over", "effect_step_conflict")
                   for o in other), sorted((o.get("code"), o.get("error", "")[:80]) for o in other)
        # every act in effect: at the boundary of its receive step (e = r + 0), never late
        assert all(o["effect_step"] == o["received_step"] == o["took_effect"]["step"] for _, o in ok), ok[:5]
        assert not any(o["took_effect"].get("late_steps") for _, o in ok), [o for _, o in ok if "late_steps" in
                                                                            o["took_effect"]][:3]
        # one act per robot per step: no two acts in effect at the same step
        assert all(n == 1 for n in held.values()), sorted(e for e, n in held.items() if n > 1)
        # a conflict is refused only for a step an act in effect holds (received in that same step): a valid act is
        # never refused
        for o in conflicts:
            m = re.search(r"at step (\d+) \(received at step (\d+)\)", o["error"])
            assert m and int(m.group(1)) == int(m.group(2)) and int(m.group(1)) in held, (o, sorted(held))
        st = svc.seats["A"].stats
        assert not st.get("act_busy") and not st.get("late_acts"), st
        assert st.get("refused_conflict", 0) == len(conflicts), (st, len(conflicts))
        # the episode: every admitted act took effect exactly once, at its effect step, with its own command, and
        # no refused act did (each act's v is its name)
        rows = list(read_rows(svc.data / "episode.jsonl"))
        admitted = Counter((r["effect_step"], r["decision"]["v"]) for r in rows
                           if r["ev"] == "act_received" and r["seat"] == "A")
        applied = Counter((r["k"], r["cmd"]["v"]) for r in rows
                          if r["ev"] == "cmd" and r["seat"] == "A" and r.get("received_step") is not None)
        replied = Counter((o["effect_step"], v) for v, o in ok)
        assert admitted == applied == replied, (sorted(admitted - replied), sorted(applied - replied),
                                                sorted(replied - applied))
        # not vacuous: some acts took effect (how many is the host's load: on a busy host one act's request takes
        # several steps and arrivals bunch; the rules above hold for each of them)
        assert len(ok) >= 5, (len(ok), sorted(held), Counter(o.get("code") for o in other))
    finally:
        stop.set()
        srv.shutdown()
        finish(svc)


def test_client_wait_false_acts_every_step_and_keeps_request_ids():
    """core 0.4.5 (the act-latency review, 10-23): ro_client's blocking act returns after the effect, so a loop of
    blocking acts gets one act per L + 1 steps; Seat.act(..., wait=False) returns at once and, one act sent per control
    period, gets one act per step, each still taking effect L steps after its receipt; the reply keeps its request id,
    and the same id again is a duplicate (never a second effect)."""
    import socket
    from core import client
    from core.http import make_server
    svc, post = service(plugin_with(layer=3), seats=("A",), slowdown=20.0)    # 0.2 s per step, K = 4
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
        assert all(g >= 4 for g in gaps), gaps                                  # at most one act per L + 1 steps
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


def test_the_removed_reaction_delay_is_refused():
    """sport.toml [timing] reaction_delay_steps and TaskSpec action.reaction_delay_steps are refused with the reason
    (core 0.5.0), even = 0: the key no longer means anything."""
    from core import spec as spec_mod
    for decl in ({"timing": {"reaction_delay_steps": 2}}, {"timing": {"reaction_delay_steps": 0}}):
        try:
            spec_mod.check_removed(decl)
            raise AssertionError(f"accepted {decl}")
        except ValueError as exc:
            assert "reaction_delay_steps" in str(exc) and "r + L" in str(exc), exc
    spec_mod.check_removed({"timing": {"layer_delay_steps": 2}})
    assert not hasattr(spec_mod, "reaction_delay")
    plugin = plugin_with(react=1)
    try:
        service(plugin)
        raise AssertionError("a sport.toml with reaction_delay_steps was accepted")
    except ValueError as exc:
        assert "reaction_delay_steps" in str(exc), exc
    try:
        with env(RO_TASKSPEC=taskspec_file(reaction_delay_steps=2, layer_delay_steps=0)):
            taskspec.load()
        raise AssertionError("a TaskSpec with action.reaction_delay_steps was accepted")
    except ValueError as exc:
        assert "reaction_delay_steps" in str(exc) and "regenerate" in str(exc), exc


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
    plugin = plugin_with()
    svc, post = service(plugin, slowdown=10.0, sport=SlowSport(plugin, 0.45),           # 0.1 s per step
                        RO_TASKSPEC=taskspec_file(layer_delay_steps=2))
    try:
        assert svc.plan == 2 and svc.k_cap == 3
        next_step(svc)
        code, out = post["act"]("A", mv())
        assert code == 200 and out["effect_step"] == out["received_step"] + 2, out
        assert out["took_effect"]["late_steps"] >= 1, out
        assert out["took_effect"]["step"] == out["effect_step"] + out["took_effect"]["late_steps"], out
    finally:
        finish(svc)
    fin = json.loads((svc.data / "final.json").read_text())
    by = fin["reaction"]["by_seat"]["A"]
    assert fin["reaction"]["layer_delay_steps"] == 2 and by["late"] >= 1 and by["late_steps_max"] >= 1, fin["reaction"]
    assert by["program_latency_steps"]["max"] >= by["late_steps_max"] + 2, by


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
