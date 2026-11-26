"""Tests of the fw-v1 protocol core (core 0.3.0): the start barrier t0 (POST /<seat>/session, core/phases.py), the
one action pipeline (core/acts.py: request ids, batches, admission per (seat, entity), the boundary order, the derived
HTTP limits), the review policy (core/sources.py), seat status and side outcome, the record envelope (src, trust) and
the TaskSpec (core/taskspec.py). The realtime fixture (core/tests/fixture) and the turn fixture
(core/tests/fixture_turn), in process, over HTTP where the barrier needs it. Run in the sim image:
    docker run --rm --cpus 4 --memory 6g --pids-limit 1024 -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \\
        python3 core/tests/test_fw.py
"""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_core as tc  # noqa: E402  (READY_TIMEOUT_S=1.5, START_TIMEOUT_S=5, BARRIER_LEAD_S=0.05)
from test_d2d3 import env, rows, until  # noqa: E402

from core import acts, client, deploys, taskspec  # noqa: E402
from core.episode import read_rows, replay  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import MatchConfig, Refused  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def barrier(**kw):
    """The generated tasks' start barrier for the services made inside (no taskspec.json in tests: RO_T0)."""
    return env(RO_T0="barrier", **kw)


def realtime(seats, sides=None, fmt="team", slowdown=1.0, loop=True, plugin=None):
    for s in seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format=fmt, seats=tuple(seats), seed=1, slowdown=slowdown, sides=sides)
    sport = tc.SPORT if plugin is None else tc.load_plugin(plugin)
    svc = RealtimeService(sport, plugin or tc.PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="fw-test-")))
    if loop:
        threading.Thread(target=svc.loop, daemon=True).start()
    return svc, svc.routes(True)


def http_server(svc, seats):
    from core.http import make_server
    srv = make_server(svc, tuple(seats), {}, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def call(base, path, body=None, timeout=60, headers=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read()
        return e.code, json.loads(raw) if raw else {}


def shell():
    return deploys.from_headers({"X-RO-Proc": json.dumps({"pid": 5, "start": 1, "argv": ["harness"], "via": "game",
                                                          "interactive": True})})


def program():
    return deploys.from_headers({"X-RO-Program-Sha": "ab" * 8, "X-RO-Proc": json.dumps(
        {"pid": 9, "start": 1, "argv": ["python3", "bot.py"], "via": "game", "interactive": False})})


def resolve_reviews(svc, post, stop):
    """Answer every review at once (a background thread) until `stop` is set."""
    while not stop.is_set() and svc.phase != "over":
        if svc.phase == "review":
            for s in list(svc.due()):
                if not svc.seats[s].ready:
                    post["ready"](s, {"why": "w", "plan": "p"})
        time.sleep(0.005)


# ---------------------------------------------------------------------------------------------- lifecycle
def test_lifecycle_1_2_4_6_seats_same_t0_and_prompt_start_and_resume():
    """1 / 2 / 4 / 6 seats under the start barrier: one t0 for every seat (the last arrival); once every seat has
    started, play begins within 1 s; once every seat due has sent its review, play resumes within 1 s."""
    for n in (1, 2, 4, 6):
        seats = [f"S{i}" for i in range(n)]
        with barrier():
            svc, post = realtime(seats, fmt="team" if n > 1 else "solo")
        srv, base = http_server(svc, seats)
        try:
            got = {}
            th = [threading.Thread(target=lambda s=s: got.__setitem__(s, call(base, f"/{s}/session", {})))
                  for s in seats]
            for i, t in enumerate(th):
                t.start()
                time.sleep(0.05 * (i > 0))
            for t in th:
                t.join(40)
            t0s = {s: r[1].get("t0") for s, r in got.items()}
            assert len(set(t0s.values())) == 1 and None not in t0s.values(), got
            info = svc.t0_info()
            assert info["source"] == "barrier" and info["epoch"] == max(info["arrivals"].values()), info
            for s in seats:
                assert post["start"](s, {})[0] == 200
            t_start = time.monotonic()
            until(lambda: svc.phase == "running", 5)
            assert time.monotonic() - t_start < 1.0, "play began late"
            until(lambda: svc.phase == "review", 10)
            t_rev = time.monotonic()
            for s in seats:
                assert post["ready"](s, {"why": "w", "plan": "p"})[0] == 200
            until(lambda: svc.phase == "running", 5)
            assert time.monotonic() - t_rev < 1.0, "play resumed late"
            svc.end("collected")
            fin = tc.finish(svc)
            assert fin["t0"]["source"] == "barrier" and set(fin["t0"]["arrivals"]) == set(seats), fin["t0"]
        finally:
            srv.shutdown()
            srv.server_close()


# ---------------------------------------------------------------------------------------------- the start barrier
def test_barrier_staggered_arrivals_t0_is_the_last():
    with barrier(T0_WAIT_S=120):
        svc, post = realtime(["A", "B"], fmt="duel")
    srv, base = http_server(svc, ["A", "B"])
    try:
        assert call(base, "/A/spec")[0] == 200               # any request is an arrival
        code, out = post["start"]("A", {})
        assert code == 409 and "session has started" in out["error"], (code, out)
        code, out = call(base, "/A/act", {"type": "move", "v": 0.1, "entity": "e0"})
        assert code == 409 and "session has started" in out["error"], (code, out)
        t = time.monotonic()
        code, out = call(base, "/A/session", {}, timeout=60)  # blocks: B has not arrived ...
        waited = time.monotonic() - t
        assert code == 200 and out["phase"] == "init" and out["waiting_for"] == ["B"], out
        assert waited > 25, waited                            # ... at most 30 s per call
        time.sleep(0.3)
        assert call(base, "/B/session", {})[1]["t0"] is not None
        info = svc.t0_info()
        assert info["source"] == "barrier" and info["epoch"] == info["arrivals"]["B"] > info["arrivals"]["A"], info
        dl = svc.ready_deadline
        assert abs(dl - (svc.t0_mono + svc.prep_window())) < 1e-6        # the preparation counts from t0
        ev = [r["ev"] for r in rows(svc)]
        assert ev.count("session") == 2 and ev.count("t0") == 1, ev
        svc.end("collected")
        tc.finish(svc)
    finally:
        srv.shutdown()
        srv.server_close()


def test_barrier_times_out_after_the_first_arrival():
    with barrier(T0_WAIT_S=1.0):
        svc, post = realtime(["A", "B"], fmt="duel")
    srv, base = http_server(svc, ["A", "B"])
    try:
        t = time.monotonic()
        code, out = call(base, "/A/session", {})
        assert code == 200 and out["source"] == "barrier_timeout" and out["t0"] is not None, out
        assert 0.9 < time.monotonic() - t < 3.0
        assert post["start"]("A", {})[0] == 200
        svc.end("collected")
        fin = tc.finish(svc)
        assert fin["t0"]["source"] == "barrier_timeout" and list(fin["t0"]["arrivals"]) == ["A"], fin["t0"]
        assert fin["seat_status"]["B"]["state"] == "infra_failure", fin["seat_status"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_service_start_mode_and_turn_barrier():
    """timing.t0 = service_start (no taskspec.json: the tools' and tests' default): t0 is the service start, start
    works at once; the turn protocol has the same barrier."""
    with env(RO_T0=None):
        svc, post = realtime(["A", "B"], fmt="duel")
    assert svc.t0_info()["source"] == "service_start" and post["start"]("A", {})[0] == 200
    code, out = post["session"]("B", {})
    assert code == 200 and out["source"] == "service_start" and out["t0"] == svc.t0_info()["epoch"], out
    svc.end("collected")
    tc.finish(svc)
    with barrier():
        tsvc, tpost = tc.turn_service(["A", "B"])
    code, out = tpost["start"]("A", {})
    assert code == 409 and "session has started" in out["error"], (code, out)
    tsvc.arrive("A")
    tsvc.arrive("B")
    assert tsvc.t0_info()["source"] == "barrier"
    assert tpost["start"]("A", {})[0] == 200 and tpost["start"]("B", {})[0] == 200 and tsvc.phase == "play"
    tsvc.end("collected")
    tc.finish(tsvc)


def test_builtin_player_match_opens_through_the_session_barrier():
    """A built-in player match over HTTP (core/client.py: the turn fixture's reference player on both seats, as the
    task's oracle seats run it): each client opens its session, waits for the other, and the match is played to the
    end; the episode has both session rows before the t0 row and the first start after it."""
    with barrier():
        tsvc, _ = tc.turn_service(["A", "B"])
    srv, base = http_server(tsvc, ["A", "B"])
    try:
        ends = {}

        def seat(s, delay):
            time.sleep(delay)
            c = client.Seat(base, s, timeout=60)
            ends[s] = client.play_turn(c, tc.SPORT_TURN.players()["reference"]({}, s, 0))
        th = [threading.Thread(target=seat, args=(s, d), daemon=True) for s, d in (("A", 0.0), ("B", 1.0))]
        for t in th:
            t.start()
        fin = tc.finish(tsvc, 120)
        assert fin["reason"] == "match_over" and fin["valid_trial"], {k: fin.get(k) for k in ("reason", "errors")}
        ev = [(r["ev"], r.get("seat")) for r in rows(tsvc) if r["ev"] in ("session", "t0", "start")]
        assert [e for e, _ in ev[:3]] == ["session", "session", "t0"] and ev[3][0] == "start", ev
        assert fin["t0"]["source"] == "barrier" and fin["schema"] == "ro-final/1"
        assert fin["seat_status"] == {s: {"state": "finished", "why": "match_over", "k": fin["steps"]}
                                      for s in "AB"}, fin["seat_status"]
        assert sorted(x["result"] for x in fin["side_outcome"].values()) == ["lost", "won"], fin["side_outcome"]
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------------------------- request ids
def test_request_id_in_flight_and_after_the_end_one_cmd():
    svc, post = realtime(["A", "B"], fmt="duel", slowdown=20.0)      # 0.2 s per control step
    stop = threading.Event()
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "running", 5)
        threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
        body = {"type": "move", "v": 0.3, "entity": "e0", "request_id": "r-1"}
        got = []
        th = [threading.Thread(target=lambda: got.append(post["act"]("A", dict(body)))) for _ in range(2)]
        th[0].start()
        time.sleep(0.02)                                      # the second arrives while the first is in flight
        th[1].start()
        for t in th:
            t.join(10)
        assert [c for c, _ in got] == [200, 200], got
        assert sum(1 for _, o in got if o.get("duplicate")) == 1 and all(o["request_id"] == "r-1" for _, o in got)
        assert got[0][1]["took_effect"] == got[1][1]["took_effect"]
        code, again = post["act"]("A", dict(body))           # after the end of the first: its reply, at once
        assert code == 200 and again["duplicate"] and again["took_effect"] == got[0][1]["took_effect"]
        r = rows(svc)
        cmds = [x for x in r if x["ev"] == "cmd" and x["seat"] == "A" and x["cmd"].get("v") == 0.3]
        assert len(cmds) == 1, cmds
        assert sum(1 for x in r if x["ev"] == "act_duplicate") == 2
        assert [x["request_id"] for x in r if x["ev"] == "act_received" and x["seat"] == "A"] == ["r-1"]
        code, out = post["act"]("A", {"type": "move", "v": 0.1, "entity": "e1", "request_id": "bad id!"})
        raise AssertionError((code, out))
    except Refused as exc:
        assert "request_id" in str(exc)
    finally:
        stop.set()
        svc.end("collected")
        tc.finish(svc)


def test_request_id_refused_before_admission_is_free_again():
    svc, post = realtime(["A", "B"], fmt="duel")
    code, out = post["act"]("A", {"type": "move", "v": 0.1, "entity": "e0", "request_id": "x1"})
    assert code == 409 and "not running" in out["error"] and out["request_id"] == "x1", out   # before the start
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "running", 5)
    stop = threading.Event()
    threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
    try:
        code, out = post["act"]("A", {"type": "move", "v": 0.1, "entity": "e0", "request_id": "x1"})
        assert code == 200 and not out.get("duplicate") and "took_effect" in out, out
    finally:
        stop.set()
        svc.end("collected")
        tc.finish(svc)


def test_client_resends_with_the_same_id_after_a_dropped_reply():
    """ro_client: the connection drops after the request reached the match (a proxy that closes it before relaying
    the reply): the client sends the act again with the same request_id, the service answers the first reply
    (duplicate) and the act took effect once."""
    svc, post = realtime(["A", "B"], fmt="duel")
    srv, base = http_server(svc, ["A", "B"])
    up = srv.server_address[1]
    lsock = socket.socket()
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(8)
    port = lsock.getsockname()[1]
    dropped = []

    def proxy():
        while True:
            try:
                conn, _ = lsock.accept()
            except OSError:
                return
            with conn:
                data = b""
                while b"\r\n\r\n" not in data:
                    data += conn.recv(65536)
                head, _, rest = data.partition(b"\r\n\r\n")
                n = int(([x.split(b":")[1] for x in head.split(b"\r\n") if x.lower().startswith(b"content-length")]
                         or [b"0"])[0])                    # a GET (core 0.5.4: the client reads /spec first) has none
                while len(rest) < n:
                    rest += conn.recv(65536)
                # one request per connection, as this proxy relays it: ask the match to close after its reply (a
                # client's "Connection: keep-alive" would keep the upstream open and this relay waiting for its end)
                head = b"\r\n".join(x for x in head.split(b"\r\n") if not x.lower().startswith(b"connection:"))
                head += b"\r\nConnection: close"
                with socket.create_connection(("127.0.0.1", up)) as u:
                    u.sendall(head + b"\r\n\r\n" + rest)
                    reply = b""
                    while True:
                        chunk = u.recv(65536)
                        if not chunk:
                            break
                        reply += chunk
                if b"/act " in head and not dropped:
                    dropped.append(head)
                    continue                              # the match got it; the client gets no reply
                conn.sendall(reply)
    threading.Thread(target=proxy, daemon=True).start()
    stop = threading.Event()
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "running", 5)
        threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
        c = client.Seat(f"http://127.0.0.1:{port}", "A", timeout=10)
        c.MIN_GAP_S = 0.0
        out = c.call("act", {"type": "move", "v": 0.7, "entity": "e1"})
        assert dropped and out.get("duplicate") and "took_effect" in out, out
        cmds = [x for x in rows(svc) if x["ev"] == "cmd" and x["cmd"].get("v") == 0.7]
        assert len(cmds) == 1, cmds
    finally:
        stop.set()
        lsock.close()
        srv.shutdown()
        srv.server_close()
        svc.end("collected")
        tc.finish(svc)


def test_a_plain_status_act_loop_keeps_up_with_a_50_hz_world():
    """core 0.5.4: ro_client paces at the seat's /spec request_limits (a sliding second),
    so a plain synchronous loop - status, then a batch act that waits for its reply - acts at about every control step
    of a 50 Hz world (period 20 ms). Up to core 0.4.9 the client spaced any two calls 60 ms apart: one act per ~6
    steps. The limit itself allows it: rate_per_s >= 2 calls per step + spare."""
    svc, post = realtime(["A", "B"], fmt="duel", slowdown=2.0)        # dt 0.01 x 2 = a 20 ms control period
    srv, base = http_server(svc, ["A", "B"])
    stop = threading.Event()
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "running", 5)
        threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
        c = client.Seat(base, "A", timeout=10)
        lim = c.limits()
        assert lim["rate_per_s"] >= 2 * 50 + 10, lim
        k0, eff, t_end, calls = c.call("status")["step"], set(), time.monotonic() + 2.0, 0
        while time.monotonic() < t_end and svc.phase != "over":
            if svc.phase != "running":
                time.sleep(0.005)
                continue
            st = c.call("status")
            out = c.act([{"type": "move", "v": 0.1, "entity": "e0"}, {"type": "move", "v": -0.1, "entity": "e1"}])
            calls += 2
            for r in out.get("results") or []:
                if r.get("took_effect"):
                    eff.add(r["took_effect"]["step"])
            assert st.get("step") is not None
        k1 = c.call("status")["step"]
        steps = k1 - k0
        print(f"    50 Hz loop: {len(eff)} of {steps} steps with an act, {calls} calls", flush=True)
        assert steps >= 20, steps                               # (the fixture's units end often: reviews freeze it)
        assert len(eff) >= 0.4 * steps, (len(eff), steps, calls)  # old client: at most ~0.17 x steps
    finally:
        stop.set()
        srv.shutdown()
        srv.server_close()
        svc.end("collected")
        tc.finish(svc)


# ---------------------------------------------------------------------------------------------- batches
def test_batch_same_boundary_duplicate_entity_and_busy_entity():
    svc, post = realtime(["A", "B"], fmt="duel", slowdown=20.0)
    stop = threading.Event()
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "running", 5)
        threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
        code, out = post["act"]("A", {"acts": [{"type": "move", "v": 0.2, "entity": "e0"},
                                               {"type": "move", "v": -0.2, "entity": "e1"}]})
        assert code == 200 and [r["entity"] for r in out["results"]] == ["e0", "e1"], out
        steps = {r["took_effect"]["step"] for r in out["results"]}
        assert len(steps) == 1, out
        k = steps.pop()
        cmds = [x for x in rows(svc) if x["ev"] == "cmd" and x["seat"] == "A"]
        assert [x["k"] for x in cmds[-2:]] == [k, k] and [x["cmd"]["entity"] for x in cmds[-2:]] == ["e0", "e1"]
        rec = [x for x in rows(svc) if x["ev"] == "act_received" and x["seat"] == "A"]
        assert [x["batch"] for x in rec[-2:]] == [[0, 2], [1, 2]], rec[-2:]
        for bad in ({"acts": [{"type": "move", "v": 0.1, "entity": "e0"}, {"type": "move", "v": 0.2, "entity": "e0"}]},
                    {"acts": [{"type": "move", "v": 0.1}]}, {"acts": []}, {"acts": [1]}):
            try:
                post["act"]("A", bad)
                raise AssertionError(f"accepted {bad}")
            except Refused as exc:
                assert exc.code == 400
        # core 0.5.18: one act out of the schema's range is refused alone, the other takes effect
        code, out = post["act"]("A", {"acts": [{"type": "move", "v": 0.3, "entity": "e0"},
                                               {"type": "move", "v": 5.0, "entity": "e1"}]})
        assert code == 200, (code, out)
        res = {r["entity"]: r for r in out["results"]}
        assert res["e0"]["took_effect"] is not None and res["e1"]["code"] == "invalid" and "error" in res["e1"], out
        assert [x["cmd"]["entity"] for x in rows(svc) if x["ev"] == "cmd" and x["cmd"].get("v") == 0.3] == ["e0"]
        assert not [x for x in rows(svc) if x["ev"] == "cmd" and x["cmd"].get("v") == 5.0]
        try:                                                   # every act refused: the batch as a whole (400)
            post["act"]("A", {"acts": [{"type": "move", "v": 5.0, "entity": "e0"},
                                       {"type": "move", "v": -5.0, "entity": "e1"}]})
            raise AssertionError("accepted a batch of bad acts")
        except Refused as exc:
            assert exc.code == 400
        with svc.cond:                                         # e1 has an act in flight (K = 1): the batch's
            svc.flight["A"]["e1"] = [10 ** 9]                  # e1 meets the in-flight limit
        code, out = post["act"]("A", {"acts": [{"type": "move", "v": 0.5, "entity": "e0"},
                                               {"type": "move", "v": 0.5, "entity": "e1"}]})
        assert code == 429 and "whole batch" in out["error"] and out["code"] == "in_flight", (code, out)
        with svc.cond:
            svc.flight["A"]["e1"] = []
        hold = threading.Thread(target=post["act"], args=("A", {"type": "move", "v": 0.4, "entity": "e1"}))
        hold.start()                                           # e1 in flight for up to a control step (0.2 s)
        until(lambda: svc.flight["A"].get("e1"), 2)
        code, out = post["act"]("A", {"acts": [{"type": "move", "v": 0.5, "entity": "e0"},
                                               {"type": "move", "v": 0.5, "entity": "e1"}]})
        # core 0.4.0: received at the same step as the act in flight, so the same effect step: 409 for the batch
        assert code == 409 and "whole batch" in out["error"] and out["code"] == "effect_step_conflict", (code, out)
        hold.join(5)
        assert not [x for x in rows(svc) if x["ev"] == "cmd" and x["cmd"].get("v") == 0.5]   # nothing of it applied
        tsvc, tpost = tc.turn_service(["A", "B"])
        for s in "AB":
            tpost["start"](s, {})
        try:
            tpost["act"]("A", {"acts": [{"v": 0.5}]})
            raise AssertionError("a turn-based batch accepted")
        except Refused as exc:
            assert exc.code == 400 and "no batches" in str(exc)
        tsvc.end("collected")
        tc.finish(tsvc)
    finally:
        stop.set()
        svc.end("collected")
        tc.finish(svc)


# ---------------------------------------------------------------------------------------------- the boundary order
class _Layer:
    """A layer with a per-step command (tick) and a delayed effect of `delay` steps."""

    def __init__(self, delay=0, tick=True):
        self.delay_steps, self.ticks = delay, tick

    def tick(self, seat, match):
        return {"tick": seat, "k": match.k} if self.ticks else None

    def lower(self, seat, cmd, prepared, match):
        return dict(cmd), {}

    def reply(self, seat, cmd, info, match):
        return info


class _Match:
    dt = 0.01

    def __init__(self):
        self.k, self.u = 0, 0

    def unit(self):
        return self.u


def test_scheduler_order_tick_delayed_then_arrival_order():
    log = []

    def apply(seat, low, item, when):
        log.append((when, seat, low.get("tick") or low.get("n")))
        return {}
    m = _Match()
    sch = acts.Scheduler(_Layer(delay=2), delay=2, apply=apply, seats=lambda: ["A", "B"])
    t = time.monotonic()
    sch.submit([{"seat": "A", "entity": "e0", "cmd": {"n": 1}, "prepared": None, "unit": 0, "arrived": t}])
    done = sch.apply_due(m)                                   # k = 0: ticks, then act 1 lowered (effect at k = 2)
    assert [d["result"]["effect_step"] for d in done] == [2]
    m.k = 2
    sch.submit([{"seat": "B", "entity": "e0", "cmd": {"n": 2}, "prepared": None, "unit": 0, "arrived": t},
                {"seat": "A", "entity": "e1", "cmd": {"n": 3}, "prepared": None, "unit": 0, "arrived": t}])
    log.clear()
    sch.apply_due(m)                                          # k = 2: ticks, the delayed act 1, then 2, 3 lowered
    assert log == [("tick", "A", "A"), ("tick", "B", "B"), ("delayed", "A", 1)], log
    assert [x[3]["cmd"]["n"] for x in sch.scheduled] == [2, 3]
    # a planning budget L (core 0.5.0: e = r + L, no reaction delay): held acts keep their order, before later
    # arrivals; `seen` changes nothing
    log.clear()
    m2 = _Match()
    sch = acts.Scheduler(_Layer(tick=False), delay=0, plan=3, apply=apply, seats=lambda: ["A"])
    sch.submit([{"seat": "A", "entity": "e0", "cmd": {"n": 1}, "prepared": None, "unit": 0, "arrived": t, "seen": 0,
                 "received": 0},
                {"seat": "B", "entity": "e0", "cmd": {"n": 2}, "prepared": None, "unit": 0, "arrived": t, "seen": 0,
                 "received": 1}])
    m2.k = 1
    sch.apply_due(m2)                                         # held: earliest 3 and 4
    sch.submit([{"seat": "A", "entity": "e1", "cmd": {"n": 3}, "prepared": None, "unit": 0, "arrived": t, "seen": 1,
                 "received": 0}])
    assert [x["cmd"]["n"] for x in sch.pending] == [1, 2, 3] and log == []
    m2.k = 3
    sch.apply_due(m2)
    assert log == [("now", "A", 1), ("now", "A", 3)], log    # 1 and 3 due (received 0 + 3), 2 still held
    m2.k = 4
    sch.apply_due(m2)
    assert log[-1] == ("now", "B", 2)
    # an act of an ended unit is dropped
    sch.submit([{"seat": "A", "entity": "e0", "cmd": {"n": 9}, "prepared": None, "unit": 0, "arrived": t}])
    m2.u = 1
    done = sch.apply_due(m2)
    assert done[0]["dropped"] == "unit_changed" and "result" not in done[0]


def test_realtime_boundary_order_unchanged():
    """The match's boundary through acts.Scheduler: a layer tick, then the delayed commands due, then the acts in
    arrival order (the order of core/realtime.py before 0.3.0)."""
    svc, post = realtime(["A", "B"], fmt="duel", loop=False)
    svc.layer.delay_steps = 0
    seen = []
    svc.sched.layer = _Layer(delay=0)
    svc.m.apply = lambda seat, cmd: seen.append((seat, cmd.get("tick", cmd.get("v")))) or {}
    t = time.monotonic()
    svc.sched.scheduled.append([svc.m.k, "B", {"v": "delayed"}, {"seat": "B", "act_id": None}])
    svc.sched.submit([{"seat": "B", "entity": "e0", "cmd": {"type": "move", "v": "b"}, "prepared": None,
                       "unit": svc.m.unit(), "arrived": t, "act_id": None, "deploy": None},
                      {"seat": "A", "entity": "e0", "cmd": {"type": "move", "v": "a"}, "prepared": None,
                       "unit": svc.m.unit(), "arrived": t, "act_id": None, "deploy": None}])
    with svc.cond:
        svc.apply_pending()
    assert seen == [("A", "A"), ("B", "B"), ("B", "delayed"), ("B", "b"), ("A", "a")], seen
    cmd_rows = [r for r in rows(svc) if r["ev"] == "cmd"]
    assert [r["seat"] for r in cmd_rows] == ["A", "B", "B", "B", "A"] and "seen" not in cmd_rows[0]


# ---------------------------------------------------------------------------------------------- limits
def test_derived_limits_values_and_spec():
    d = acts.derive_limits
    assert d(0.01, 10, {"A": 1})["A"]["rate_per_s"] == 23
    assert d(0.01, 20, {"A": 2})["A"]["rate_per_s"] == 23
    assert d(0.02, 10, {"A": 2})["A"]["rate_per_s"] == 23
    assert d(0.02, 1, {"A": 2})["A"]["rate_per_s"] == 135
    assert d(0.02, 1, {"A": 2})["A"]["open_requests"] == 5 and d(0.01, 10, {"A": 0})["A"]["open_requests"] == 4
    assert d(0.01, 1, {"A": 1}, protocol="turn")["A"] == {"rate_per_s": 20, "open_requests": 4, "from": "turn",
                                                           "in_flight_per_entity": 1, "in_flight_per_robot": 1,
                                                           "robots": 1}
    # core 0.4.0 (eo-seat/1 9.9): K acts in flight per robot: open_requests = max(4, n K + 3); the rate unchanged
    assert d(0.01, 10, {"A": 1}, in_flight=3)["A"]["open_requests"] == 6
    assert d(0.01, 10, {"A": 2}, in_flight=3)["A"]["open_requests"] == 9
    assert d(0.01, 10, {"A": 2}, in_flight=3)["A"]["rate_per_s"] == d(0.01, 10, {"A": 2})["A"]["rate_per_s"]
    assert d(0.01, 10, {"A": 2}, in_flight=3)["A"]["in_flight_per_robot"] == 3
    with env(RO_ACT_LIMITS='{"rate_per_s": 50, "open_requests": 6}'):
        ts = taskspec.load()
    assert d(0.01, 10, {"A": 1}, ts)["A"]["rate_per_s"] == 50
    svc, _ = realtime(["A", "B"], fmt="duel", slowdown=10.0, loop=False)
    lim = svc.spec("A")[1]["request_limits"]
    assert (lim["rate_per_s"], lim["open_requests"], lim["robots"]) == (35, 5, 2), lim     # 2 robots, 0.1 s
    svc.end("collected")


def test_sending_at_the_derived_rate_meets_no_429():
    """A seat that acts for each of its robots at once after every effect and observes 10 times a second stays
    within its derived limits: no 429 in 3 s (the fixture: 2 robots, 0.01 s x 10 -> 35 requests per second)."""
    svc, post = realtime(["A", "B"], fmt="duel", slowdown=10.0)
    srv, base = http_server(svc, ["A", "B"])
    stop, codes = threading.Event(), []
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "running", 5)
        threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()

        def actor(e):
            while not stop.is_set():
                code = call(base, "/A/act", {"type": "move", "v": 0.1, "entity": e})[0]
                codes.append(code)
                if code != 200:                              # a review (409): wait as a program would
                    time.sleep(0.1)

        def observer():
            while not stop.is_set():
                codes.append(call(base, "/A/observe", {})[0])
                time.sleep(0.1)
        th = [threading.Thread(target=actor, args=(e,), daemon=True) for e in ("e0", "e1")]
        th.append(threading.Thread(target=observer, daemon=True))
        for t in th:
            t.start()
        time.sleep(3.0)
        stop.set()
        for t in th:
            t.join(5)
        assert 429 not in codes and codes.count(200) > 30, codes
    finally:
        stop.set()
        srv.shutdown()
        srv.server_close()
        svc.end("collected")
        tc.finish(svc)


def test_refusals_are_counted_in_the_seat_stats():
    """Every 429 is counted in the seat's stats (final.json seats.<seat>): the HTTP budget's rate refusals
    (http_429_rate), an act sent while one is in flight for the entity (act_busy), an observation while one is in
    flight (observe_busy). Before, none of them left a record."""
    svc, post = realtime(["A", "B"], fmt="duel", slowdown=20.0)
    srv, base = http_server(svc, ["A", "B"])
    stop = threading.Event()
    try:
        for s in "AB":
            post["start"](s, {})
        until(lambda: svc.phase == "running", 5)
        threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
        rate = svc.limits["A"]["rate_per_s"]
        codes = [call(base, "/A/status")[0] for _ in range(rate + 15)]     # a burst over the rate, within 1 s
        n429 = codes.count(429)
        assert n429 > 0, codes
        assert svc.seats["A"].stats.get("http_429_rate", 0) + svc.seats["A"].stats.get("http_429_open", 0) == n429, \
            (svc.seats["A"].stats, n429)
        assert not any(k.startswith("http_429") for k in svc.seats["B"].stats), svc.seats["B"].stats
        time.sleep(1.1)
        with svc.cond:                                         # e1 has K = 1 act in flight
            svc.flight["A"]["e1"] = [10 ** 9]
        code, _ = post["act"]("A", {"type": "move", "v": 0.5, "entity": "e1"})
        assert code == 429 and svc.seats["A"].stats.get("act_busy") == 1, (code, svc.seats["A"].stats)
        with svc.cond:
            svc.flight["A"]["e1"] = []
        hold = threading.Thread(target=post["act"], args=("A", {"type": "move", "v": 0.4, "entity": "e1"}))
        hold.start()                                           # e1 in flight for up to a control step (0.4 s)
        until(lambda: svc.flight["A"].get("e1"), 2)
        code, _ = post["act"]("A", {"type": "move", "v": 0.5, "entity": "e1"})   # core 0.4.0: the same step: 409
        assert code == 409 and svc.seats["A"].stats.get("refused_conflict") == 1, (code, svc.seats["A"].stats)
        hold.join(5)
        svc.seats["A"].view_lock.acquire()
        try:
            assert post["observe"]("A", {})[0] == 429
        finally:
            svc.seats["A"].view_lock.release()
        assert svc.seats["A"].stats.get("observe_busy") == 1, svc.seats["A"].stats
        svc.end("collected")
        tc.finish(svc)
        final = json.loads((svc.data / "final.json").read_text())
        assert final["seats"]["A"]["act_busy"] == 1 and final["seats"]["A"]["observe_busy"] == 1, final["seats"]["A"]
        assert final["seats"]["A"]["refused_conflict"] == 1, final["seats"]["A"]
        assert final["seats"]["A"].get("http_429_rate", 0) + final["seats"]["A"].get("http_429_open", 0) == n429
    finally:
        stop.set()
        srv.shutdown()
        srv.server_close()
        if svc.phase != "over":
            svc.end("collected")
            tc.finish(svc)


def test_prepare_left_is_in_spec_start_wait_and_realtime_status():
    """Where a real-time seat finds prepare_left_s: /spec phases.left and the deadlines of the start /
    wait replies; core 0.5.14: /status too (the instruction says `game status` shows the time left in the phase; its
    `now` keys stay the practice world's, core/practice.compare_shapes sets the deadlines aside)."""
    svc, post = realtime(["A", "B"], fmt="duel", slowdown=20.0)
    try:
        assert "prepare_left_s" in svc.spec("A")[1]["phases"]["left"], svc.spec("A")[1]["phases"]
        code, out = post["start"]("A", {})
        assert code == 200 and "prepare_left_s" in out["deadlines"], out
        code, out = post["wait"]("B", {"dt": 0.1})          # B still owes its start: wait answers at once
        assert code == 200 and "prepare_left_s" in out["deadlines"], out
        code, out = svc.routes(False)["status"]("A", {})
        assert code == 200 and "phase" in out, sorted(out)
        assert set(out["deadlines"]) >= {"prepare_left_s", "review_left_s", "wall_cap_left_s"}, out
        assert (out["deadlines"]["prepare_left_s"] is None) == (svc.spec("A")[1]["phases"]["left"]["prepare_left_s"]
                                                               is None), out
    finally:
        svc.end("collected")
        tc.finish(svc)


def test_start_row_records_its_source_over_http():
    """`start` over HTTP records who sent it (the ready row of the preparation, unit 0): before, the HTTP
    layer bound the caller's identity for act and ready only, so every start row said program_raw."""
    svc, post = realtime(["A", "B"], fmt="duel", slowdown=20.0)
    srv, base = http_server(svc, ["A", "B"])
    try:
        agent = {"X-RO-Proc": json.dumps({"pid": 5, "start": 1, "argv": ["harness"], "via": "game", "interactive": True})}
        prog = {"X-RO-Program-Sha": "ab" * 8, "X-RO-Proc": json.dumps(
            {"pid": 9, "start": 1, "argv": ["python3", "bot.py"], "via": "game", "interactive": False})}
        assert call(base, "/A/start", {}, headers=agent)[0] == 200
        assert call(base, "/B/start", {}, headers=prog)[0] == 200
        until(lambda: svc.phase == "running", 5)
        src = {x["seat"]: x["source"] for x in rows(svc) if x["ev"] == "ready" and x.get("unit") == 0}
        assert src == {"A": "agent", "B": "program"}, src
    finally:
        srv.shutdown()
        srv.server_close()
        svc.end("collected")
        tc.finish(svc)


def test_client_start_sends_the_identity():
    """An earlier fix bound the caller's identity for `start` in the HTTP layer, but the client (`game
    start`, ro_client.Seat.call) sent the identity headers only with act and ready, so in real matches every start row
    still said program_raw (four models' `game start` from their shell, a four-car race, seed 4). The client sends
    them with start too."""
    svc, post = realtime(["A", "B"], fmt="duel", slowdown=20.0)
    srv, base = http_server(svc, ["A", "B"])
    try:
        for s in "AB":
            client.Seat(base, s, timeout=30, ident=client.Ident("game", os.getpid())).call("start", {})
        until(lambda: svc.phase == "running", 5)
        src = {x["seat"]: x["source"] for x in rows(svc) if x["ev"] == "ready" and x.get("unit") == 0}
        assert set(src) == {"A", "B"} and "program_raw" not in src.values(), src
    finally:
        srv.shutdown()
        srv.server_close()
        svc.end("collected")
        tc.finish(svc)


# ---------------------------------------------------------------------------------------------- sources
def test_review_policy_shell_seat_and_unidentified():
    """shell (the default since the lead's decision 10-21): a program's review refused; seat (a research variant): a
    program's or an unidentified request's review accepted, the source recorded (core/reviews.py)."""
    why, plan = "the ball bounced higher than my plan assumed", "aim the paddle lower and wait for the bounce"
    with env(RO_READY_FROM_SHELL="1"):
        svc, post = realtime(["A", "B"], fmt="duel")
    for s in "AB":
        svc.seats[s].mode = "model"
    post["start"]("A", {})
    post["start"]("B", {})
    until(lambda: svc.phase == "review", 10)
    dl = svc.ready_deadline
    deploys.bind(program())
    code, out = post["ready"]("A", {"why": why, "plan": plan})
    assert code == 403 and svc.ready_deadline == dl and not svc.seats["A"].ready, (code, out)
    deploys.bind(shell())
    assert post["ready"]("A", {"why": why, "plan": plan})[0] == 200
    deploys.bind(None)
    svc.end("collected")
    tc.finish(svc)
    with env(RO_READY_FROM_SHELL="0"):
        svc, post = realtime(["A", "B"], fmt="duel")
    for s in "AB":
        svc.seats[s].mode = "model"
    post["start"]("A", {})
    post["start"]("B", {})
    until(lambda: svc.phase == "review", 10)
    deploys.bind(program())
    assert post["ready"]("A", {"why": why, "plan": plan})[0] == 200
    deploys.bind(None)
    assert post["ready"]("B", {"why": why, "plan": plan})[0] == 200
    r = [x for x in rows(svc) if x["ev"] == "ready" and x.get("why") == why]
    assert [(x["seat"], x["source"]) for x in r] == [("A", "program"), ("B", "program_raw")], r
    svc.end("collected")
    tc.finish(svc)


# ---------------------------------------------------------------------------------------------- seat status, sides
def test_seat_status_and_side_outcome():
    with tc.start_window(1):                                  # no_show: B never starts
        svc, post = realtime(["A", "B"], fmt="duel")
        post["start"]("A", {})
        fin = tc.finish(svc)
    assert fin["reason"] == "no_show" and fin["seat_status"]["B"]["state"] == "timed_out", fin["seat_status"]
    assert fin["seat_status"]["B"]["why"] == "no_show" and fin["seat_status"]["A"]["state"] == "finished"
    assert fin["side_outcome"]["B"]["result"] == "forfeit" and fin["side_outcome"]["A"]["result"] == "won"
    assert fin["failure_hint"] == {"class": "agent", "reason": "no_show"}, fin["failure_hint"]
    svc, post = realtime(["A", "B"], fmt="duel")              # resigned (core 0.4.0): B resigns in play
    post["start"]("A", {})
    post["start"]("B", {})
    until(lambda: svc.phase == "running", 10)
    code, out = post["resign"]("B", {"confirm": True})
    assert code == 200 and out["effect"] == "side_loses" and out["side"] == "B", out
    fin = tc.finish(svc)
    assert fin["reason"] == "resigned" and fin["termination"] == "resigned" and fin["match_winner"] == "A", fin
    assert fin["seat_status"]["B"]["state"] == "retired" and fin["seat_status"]["B"]["why"] == "resigned"
    assert fin["side_outcome"]["B"]["result"] == "forfeit" and fin["side_outcome"]["A"]["place"] == 1
    assert fin["failure_hint"] == {"class": "agent", "reason": "resigned"} and fin["valid_trial"], fin
    assert [(x["side"], x["kind"], x["seat"]) for x in fin["exits"]] == [("B", "resigned", "B")], fin["exits"]
    assert post["resign"]("A", {"confirm": True})[0] == 409            # the match is over
    assert post["resign"]("A", {})[0] == 400                           # resign needs confirm
    svc, post = realtime(["A"], fmt="solo")                 # a single side's session ends in play: an event
    post["start"]("A", {})
    until(lambda: svc.phase == "running", 5)
    svc.collect()
    assert svc.phase in ("running", "review") and svc.harness_exits["A"], svc.phase
    svc.end("collected")
    fin = tc.finish(svc)
    assert fin["seat_status"]["A"]["state"] == "session_ended" and fin["harness_exits"]["A"], fin["seat_status"]
    svc, post = realtime(["A", "B", "C"], fmt="multi")        # three sides: C resigns, retires, the others play on
    for s in "ABC":
        post["start"](s, {})
    until(lambda: svc.phase == "running", 10)
    code, out = post["resign"]("C", {"confirm": True, "reason": "test"})
    assert code == 200 and out["effect"] == "side_retires", out
    st = svc.seat_status()
    assert st["C"]["state"] == "retired" and st["C"]["why"] == "resigned" and st["A"]["state"] == "playing"
    stop = threading.Event()
    threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
    fin = tc.finish(svc, 60)
    stop.set()
    assert fin["reason"] == "match_over" and fin["side_outcome"]["C"]["result"] == "dnf", fin["side_outcome"]
    assert fin["side_outcome"]["C"]["place"] == 3 and {fin["side_outcome"][x]["result"] for x in "AB"} == {"ranked"}
    rows_ = [x for x in read_rows(svc.data / "episode.jsonl") if x["ev"] == "seat_status"]
    assert any(x["seat"] == "C" and x["state"] == "retired" for x in rows_), rows_


def test_turn_clock_review_charged_to_the_actor():
    """Turn-based: the time a seat takes to review is charged to its own chess clock, not the opponent's; a clock
    that runs out during the review loses the match (clock). (The review window is longer than the clock here:
    core 0.4.0 passes the turn on when the window runs out.)"""
    with env(CLOCK_S=2, READY_TIMEOUT_S=30):
        tsvc, tpost = tc.turn_service(["A", "B"])
    for s in "AB":
        tpost["start"](s, {})
    assert tpost["act"]("A", {"v": 0.5})[0] == 200
    b0 = tsvc.seats["B"].clock_left()
    a0 = tsvc.seats["A"].clock_left()
    time.sleep(0.6)
    assert tsvc.seats["A"].clock_left() < a0 - 0.5 and abs(tsvc.seats["B"].clock_left() - b0) < 1e-6
    assert tpost["ready"]("A", {"why": "w", "plan": "p"})[0] == 200
    assert tpost["act"]("B", {"v": 0.5})[0] == 200
    fin = tc.finish(tsvc, 30)                                 # B never reviews: its clock runs out in the review
    assert fin["reason"] == "clock" and fin["forfeiting"] == "B", fin["reason"]
    assert fin["seat_status"]["B"] == {"state": "timed_out", "why": "clock", "k": fin["steps"]}, fin["seat_status"]


# ---------------------------------------------------------------------------------------------- records
def test_rows_have_src_and_trust_and_old_records_replay():
    svc, post = realtime(["A", "B"], fmt="duel")
    stop = threading.Event()
    for s in "AB":
        post["start"](s, {})
    until(lambda: svc.phase == "running", 5)
    threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
    post["act"]("A", {"type": "move", "v": 0.4, "entity": "e0"})
    post["say"]("A", {"text": "hi"}) if svc.channel.enabled else None
    svc.end("collected")
    fin = tc.finish(svc)
    stop.set()
    rs = read_rows(svc.data / "episode.jsonl")
    assert all("src" in r and "trust" in r for r in rs), [r["ev"] for r in rs if "src" not in r]
    by = {r["ev"]: (r["src"], r["trust"]) for r in rs}
    assert by["cmd"] == ("core", "observed") and by["header"] == ("core", "observed"), by
    assert by.get("deploy", ("seat", "declared")) == ("seat", "declared")
    old = [{k: v for k, v in r.items() if k not in ("src", "trust")} for r in rs]
    out = replay(tc.SPORT, old)
    assert out["state_sha"] == fin["state_sha"] == replay(tc.SPORT, rs)["state_sha"]
    assert fin["schema"] == "ro-final/1" and fin["taskspec"]["overrides"] == {} and fin["limits"]["A"]["robots"] == 2


def test_no_show_without_a_session_is_infrastructure():
    """The coordinator's decision of 2026-10-19 (fw-v1-int): a no_show seat that never opened its session (the
    adapter opens it before the agent starts) is void / infrastructure; one that opened it and never started stays
    the agent's no_show (a decided loss)."""
    from core import grading
    base = {"cfg": {"seats": ["A", "B"]}, "reason": "no_show", "finalized": True, "forfeiting": "B",
            "joined": {"A": True, "B": False}, "errors": [], "taskspec": {"sha256": "x", "overrides": {}}}
    out = {"valid_trial": 1, "deterministic": 1}
    never = dict(base, t0={"epoch": 1.0, "source": "barrier_timeout", "arrivals": {"A": 0.5}})
    v = grading.verdict_of(never, out)
    assert (v["status"], v["failure"]["class"], v["failure"]["reason"]) == ("void", "infrastructure", "no_session"), v
    came = dict(base, t0={"epoch": 1.0, "source": "barrier", "arrivals": {"A": 0.5, "B": 0.9}})
    v = grading.verdict_of(came, out)
    assert (v["status"], v["failure"]["class"]) == ("decided", "agent"), v
    old = dict(base, t0={"epoch": 1.0, "source": "service_start", "arrivals": {}})   # no barrier: as before
    assert grading.verdict_of(old, out)["failure"]["class"] == "agent"


def test_team_seat_without_a_session_voids_the_trial_and_teammate_cannot_take_over():
    """A team match (A1 A2 vs B1 B2; A2's harness never comes up): the barrier opens on its timeout
    without A2, A2's side is absent when the preparation closes. final.json agrees with the verifier (void /
    infrastructure / no_session): no winner, A2 infra_failure (no_session), every side void, never a forfeit of A.
    A teammate commands only its own robots (no taking over A2's)."""
    from core import grading
    sides = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
    with barrier(T0_WAIT_S=1.0), tc.start_window(2):
        svc, post = realtime(list(sides), sides=sides, fmt="team")
    srv, base = http_server(svc, list(sides))
    try:
        for s in ("A1", "B1", "B2"):
            assert call(base, f"/{s}/session", {})[0] == 200
        assert svc.t0_info()["source"] == "barrier_timeout" and "A2" not in svc.t0_info()["arrivals"]
        mine, theirs = svc.m.entities("A1"), svc.m.entities("A2")
        if theirs and set(theirs) - set(mine):           # the fixture's entities are per seat: nothing to take over
            other = sorted(set(theirs) - set(mine))[0]
            code, out = post["act"]("A1", {"type": "move", "v": 0.1, "entity": other})
            assert code == 400, (code, out)
        for s in ("A1", "B1", "B2"):
            assert post["start"](s, {})[0] == 200
        fin = tc.finish(svc, 30)
    finally:
        srv.shutdown()
        srv.server_close()
    assert fin["reason"] == "no_show" and fin["forfeiting"] == "A2", (fin["reason"], fin["forfeiting"])
    assert not fin["valid_trial"] and fin["winner"] is None, (fin["valid_trial"], fin["winner"])
    assert fin["seat_status"]["A2"] == {"state": "infra_failure", "why": "no_session", "k": 0}, fin["seat_status"]
    assert {v["result"] for v in fin["side_outcome"].values()} == {"void"}, fin["side_outcome"]
    assert fin["failure_hint"] == {"class": "infrastructure", "reason": "no_session"}, fin["failure_hint"]
    out = tc.graded(svc, fin)
    v = grading.verdict_of(fin, out)
    assert (v["status"], v["failure"]["class"], v["failure"]["reason"]) == ("void", "infrastructure", "no_session"), v
    assert out["valid_trial"] == 0 and out["void"] == 1 and out["failure_infrastructure"] == 1, out


def test_seat_hosts_are_looked_up_once_not_per_connection():
    """The accept thread checks every connection's address against every seat's host; it looked each
    host up through DNS every time (one flooding seat slowed the others' requests). Now a host is looked up once per
    RESOLVE_TTL_S, a miss again at most once a second, a failed lookup again after 1 s."""
    from core import http as h
    calls = []
    table = {"seat_a": "10.0.0.2", "seat_b": "10.0.0.3"}

    def fake(host, port, *a, **k):
        calls.append(host)
        if host not in table:
            raise OSError("no such host")
        return [(2, 1, 6, "", (table[host], 0))]
    real, h.socket.getaddrinfo = h.socket.getaddrinfo, fake
    h._resolved.clear()
    try:
        hosts = {"A": "seat_a", "B": "seat_b", "C": "seat_c"}
        for _ in range(1000):
            assert h.seat_allowed("A", "10.0.0.2", hosts) and not h.seat_allowed("B", "10.0.0.2", hosts)
            assert not h.seat_allowed("C", "10.0.0.2", hosts)
        assert calls.count("seat_a") == 1 and calls.count("seat_b") <= 2 and calls.count("seat_c") <= 2, calls
        table["seat_a"] = "10.0.0.9"                           # the container came back with another address
        time.sleep(1.05)
        assert h.seat_allowed("A", "10.0.0.9", hosts) and not h.seat_allowed("A", "10.0.0.2", hosts)
    finally:
        h.socket.getaddrinfo = real
        h._resolved.clear()


def test_race_one_car_drops_out_the_others_finish_with_their_own_class():
    """A race (more than two sides) where one car drops out. (1) Its seat never opens a session (the
    harness never came up): the barrier opens on its timeout, the car retires as no_show when the start window
    closes, the others race to the end with places 1-2; the verdict stays decided for the race and its `sides` give
    that car void / infrastructure (no_session), the others decided / none. (2) Its seat opened the session and
    started, then stopped answering (missed a review): dnf ready_timeout, decided / agent for that car only. The
    reward gets <seat>_failure_* and <seat>_side_void, and a void side has place 0."""
    from core import grading
    sys.path.insert(0, str(ROOT / "tools" / "olympiad"))
    import matchrun
    out = {"valid_trial": 1, "deterministic": 1}
    with barrier(T0_WAIT_S=1.0):                                # (1) C never arrives
        svc, post = realtime(["A", "B", "C"], fmt="multi")
    for s in "AB":
        svc.arrive(s)
    until(lambda: svc.t0_open(), 5)
    for s in "AB":
        assert post["start"](s, {})[0] == 200
    until(lambda: "C" in svc.retired, 15)
    stop = threading.Event()
    threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
    fin = tc.finish(svc, 60)
    stop.set()
    assert fin["t0"]["source"] == "barrier_timeout" and sorted(fin["t0"]["arrivals"]) == ["A", "B"], fin["t0"]
    assert fin["reason"] == "match_over" and fin["side_outcome"]["C"] == {"result": "dnf", "place": 3,
                                                                           "why": "no_show"}, fin["side_outcome"]
    assert sorted(fin["side_outcome"][x]["place"] for x in "AB") == [1, 2]
    v = grading.verdict_of(fin, out)
    assert (v["status"], v["failure"]["class"]) == ("decided", "none"), v
    assert v["sides"]["C"] == {"result": "dnf", "place": None, "status": "void",
                               "failure": {"class": "infrastructure", "reason": "no_session"}}, v["sides"]
    assert {v["sides"][x]["failure"]["class"] for x in "AB"} == {"none"} and v["sides"]["A"]["status"] == "decided"
    assert any("side C" in e for e in v["failure"]["evidence"]), v
    rec = matchrun.side_records(fin, v, None, fin["sides"], {s: "oracle" for s in "ABC"})
    assert rec["C"]["status"] == "void" and rec["C"]["seats"]["C"]["state"] == "retired", rec
    hr = {"seats": {"B": {"exception_info": {"exception_type": "AgentSetupTimeoutError"}, "agent_setup": {}}}}
    rec = matchrun.side_records(fin, v, hr, fin["sides"], {s: "oracle" for s in "ABC"})
    assert rec["B"]["failure"]["class"] == "infrastructure" and rec["A"]["failure"]["class"] == "none", rec
    with barrier():                                             # (2) C opens its session, starts, then resigns
        svc, post = realtime(["A", "B", "C"], fmt="multi")     # (core 0.4.0: a missed review no longer retires a car)
    for s in "ABC":
        svc.arrive(s)
    for s in "ABC":
        assert post["start"](s, {})[0] == 200
    until(lambda: svc.phase == "review", 10)
    post["ready"]("A", {"why": "w", "plan": "p"})
    post["ready"]("B", {"why": "w", "plan": "p"})
    assert post["resign"]("C", {"confirm": True})[1]["effect"] == "side_retires"
    until(lambda: "C" in svc.retired, 10)
    stop = threading.Event()
    threading.Thread(target=resolve_reviews, args=(svc, post, stop), daemon=True).start()
    fin = tc.finish(svc, 60)
    stop.set()
    v = grading.verdict_of(fin, out)
    assert (v["status"], v["failure"]["class"]) == ("decided", "none"), v
    assert v["sides"]["C"] == {"result": "dnf", "place": 3, "status": "decided",
                               "failure": {"class": "agent", "reason": "resigned"}}, v["sides"]
    duel = dict(fin, sides={"A": "A", "B": "B"}, side_outcome={"A": {"result": "won"}, "B": {"result": "lost"}})
    assert "sides" not in grading.verdict_of(duel, out)        # two sides: as before


def test_taskspec_file_overrides_and_record():
    d = Path(tempfile.mkdtemp(prefix="fw-ts-"))
    spec = {"schema": "ro-taskspec/1", "id": "fixture-duel", "protocol": "eai-standard-realtime/1.0",
            "timing": {"prepare_s": 120, "review_s": 30, "match_s": None, "clock_s": None},
            "options": {"practice.package": "interface", "review.source": "shell", "timing.t0": "barrier"}}
    (d / "taskspec.json").write_text(json.dumps(spec))
    taskspec.reset()
    with env(RO_TASKSPEC=str(d / "taskspec.json"), READY_TIMEOUT_S=None, START_TIMEOUT_S=None, BARRIER_LEAD_S=None,
             CLOCK_S="3600", RO_READY_FROM_SHELL=None):
        ts = taskspec.load()
        assert ts.id == "fixture-duel" and ts.options["practice.package"] == "api" and ts.overrides == {}, ts
        assert ts.timing["prepare_s"] == 120 and ts.timing["review_s"] == 30
        with env(READY_TIMEOUT_S="5", RO_READY_FROM_SHELL="0"):
            ts2 = taskspec.load()
        assert ts2.overrides == {"timing.review_s": 5.0, "options.review.source": "seat"}, ts2.overrides
        svc, post = realtime(["A", "B"], fmt="duel", loop=False)
        assert svc.ts.sha256 and svc.spec("A")[1]["taskspec"] == {"id": "fixture-duel", "options": ts.options}
        svc.end("collected")
        fin = tc.finish(svc)
        assert fin["taskspec"]["id"] == "fixture-duel" and fin["taskspec"]["sha256"] == svc.ts.sha256
    taskspec.reset()
    for bad in ({"practice.access": "never"}, {"act.limits": {"rate_per_s": 0, "open_requests": 4}}, {"nope": 1}):
        (d / "taskspec.json").write_text(json.dumps({**spec, "options": bad}))
        taskspec.reset()
        try:
            with env(RO_TASKSPEC=str(d / "taskspec.json")):
                taskspec.load()
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    taskspec.reset()


def test_persistent_disk_cap_in_spec_and_status():
    """core 0.4.3 (decided 10-21): a persistent match's /spec continuity gives the soft cap (disk_cap, warn_at) and
    what is carried; GET status gives disk {cap_bytes, warn_at, counts}, from which `game status` counts the carried
    state as the snapshot does (credentials and reinstallables not counted): a warning at warn_at, over past the cap.
    A fresh match has no disk."""
    svc, _ = realtime(["A", "B"], fmt="duel", loop=False)
    assert "disk" not in svc.status("A")[1] and "disk_cap" not in svc.continuity_view("A")
    with tempfile.TemporaryDirectory() as tmp:
        work, home = Path(tmp) / "out", Path(tmp) / "home"
        for p, n in ((work / "a.bin", 500), (home / "m.md", 300), (home / ".secret" / "k", 9000),
                     (home / ".cache" / "pkg", 9000)):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * n)
        paths = {"include": [str(work), "$HOME"], "exclude": ["$HOME/.secret"], "skip": ["$HOME/.cache"]}
        cont = {"mode": "persistent", "disk": {"cap_bytes": 1000, "warn_at": 0.8},
                "seats": {s: {"position": 2, "of": 3, "carried": ["workspace", "home"], "paths": paths} for s in "AB"}}
        os.environ["RO_CONTINUITY"] = json.dumps(cont)
        try:
            svc, _ = realtime(["A", "B"], fmt="duel", loop=False)
        finally:
            del os.environ["RO_CONTINUITY"]
        cv = svc.continuity_view("A")
        assert cv == {"mode": "persistent", "position": 2, "of": 3, "carried": ["workspace", "home"],
                      "disk_cap": "1000B", "warn_at": 0.8}, cv
        code, st = svc.status("A")
        assert code == 200 and st["disk"] == {"cap_bytes": 1000, "warn_at": 0.8, "counts": paths}, st.get("disk")
        d = client.disk_status(st["disk"], str(home))
        assert (d["used_bytes"], d["cap_bytes"], d["warn"], d["over"]) == (800, 1000, True, False), d
        (home / "more.bin").write_bytes(b"x" * 300)
        d = client.disk_status(st["disk"], str(home))
        assert d["over"] and d["used_bytes"] == 1100 and "not carried" in d["note"], d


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
