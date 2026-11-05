"""Offline tests of players/harnesses/model_guard.py (the guard against a hung model request) with a fake upstream:
  * a normal request (an SSE stream) passes through unchanged, once;
  * a request whose first attempt hangs before its first byte is sent again after FIRST_BYTE_S and the second
    attempt's answer is relayed, well before the hung one would have answered;
  * a slow but answering request is never thrown away: the earlier attempt stays open and wins (hedged retry);
  * at most RETRIES more attempts; error statuses pass through without a retry; an unreachable target gives 502;
  * the adapters' side: guard_settings (0 = off), guarded() rewrites only the guarded origin.
Standard library only:  python3 players/harnesses/test_model_guard.py"""
import importlib.util
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("ro_model_guard", Path(__file__).with_name("model_guard.py"))
mg = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mg)
mg.RECONNECT_WAIT_S = 0.05

FIRST_BYTE_S = 0.4
CALLS: dict = {}
LOCK = threading.Lock()


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        with LOCK:
            CALLS.setdefault(self.path, []).append(body)
            n = len(CALLS[self.path])
        if self.path == "/v1/hang-once" and n == 1:
            time.sleep(20)                                  # hangs (no byte) far beyond the test
        if self.path == "/v1/slow":
            time.sleep(2.5 * FIRST_BYTE_S)                  # every attempt answers late, but answers
        if self.path == "/v1/hang-always":
            time.sleep(1.5 + 0.1 * n)                       # all late; attempt 1 answers first
        if self.path == "/v1/err":
            msg = b'{"error":"bad request"}'
            self.send_response(400); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg))); self.end_headers(); self.wfile.write(msg)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i in range(3):
            self.wfile.write(f"event: delta\ndata: {{\"attempt\": {n}, \"i\": {i}}}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.05)
        self.close_connection = True


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):   # an abandoned attempt's broken pipe: expected
        pass


UP = start(QuietServer(("127.0.0.1", free_port()), Upstream))
UP_URL = f"http://127.0.0.1:{UP.server_address[1]}"
GUARD = start(mg.serve(free_port(), UP_URL, FIRST_BYTE_S, 3))
GUARD_URL = f"http://127.0.0.1:{GUARD.server_address[1]}"


def post(path, payload=b'{"model":"m","stream":true}', base=GUARD_URL, timeout=15):
    req = urllib.request.Request(base + path, data=payload, method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "codex_exec/test"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), time.monotonic() - t0


def attempts_in(text):
    return {json.loads(line[6:])["attempt"] for line in text.splitlines() if line.startswith("data: ")}


def test_a_normal_stream_passes_through_once():
    status, text, _ = post("/v1/ok", b'{"model":"m","input":[1,2]}')
    assert status == 200 and text.count("event: delta") == 3 and attempts_in(text) == {1}, text
    assert CALLS["/v1/ok"] == [b'{"model":"m","input":[1,2]}']          # the body unchanged, one attempt


def test_a_hung_request_is_sent_again():
    status, text, dt = post("/v1/hang-once")
    assert status == 200 and attempts_in(text) == {2}, text              # the second attempt's answer
    assert FIRST_BYTE_S <= dt < FIRST_BYTE_S + 2, dt                    # not the 20 s of the hung one
    assert len(CALLS["/v1/hang-once"]) == 2 and CALLS["/v1/hang-once"][0] == CALLS["/v1/hang-once"][1]


def test_a_slow_answer_is_kept():
    status, text, dt = post("/v1/slow")
    assert status == 200 and attempts_in(text) == {1}, text              # the first attempt was not thrown away
    assert dt < 2.5 * FIRST_BYTE_S + 1.0, dt
    assert len(CALLS["/v1/slow"]) == 3, len(CALLS["/v1/slow"])          # hedges at 0.4 s and 0.8 s


def test_at_most_retries_more_attempts():
    status, text, _ = post("/v1/hang-always")
    assert status == 200 and attempts_in(text) == {1}, text
    assert len(CALLS["/v1/hang-always"]) == 4, len(CALLS["/v1/hang-always"])   # 1 + RETRIES


def test_error_status_passes_through_without_retry():
    status, text, _ = post("/v1/err")
    assert status == 400 and "bad request" in text and len(CALLS["/v1/err"]) == 1, (status, text)


def test_unreachable_target_gives_502():
    g = start(mg.serve(free_port(), f"http://127.0.0.1:{free_port()}", FIRST_BYTE_S, 2))
    status, text, _ = post("/v1/x", base=f"http://127.0.0.1:{g.server_address[1]}")
    assert status == 502 and "model_guard" in text, (status, text)
    g.shutdown()


def test_codex_stream_idle_setting():
    """VOIDHSL 11-04: the Codex adapters cut a stream that stalled after its first byte at 150 s (Codex: 300 s)."""
    assert mg.codex_stream_settings({}) == {"stream_idle_timeout_ms": 150000}
    assert mg.codex_stream_settings({"RCB_CODEX_STREAM_IDLE_S": "200"}) == {"stream_idle_timeout_ms": 200000}
    assert mg.codex_stream_settings({"RCB_CODEX_STREAM_IDLE_S": "0"}) == {}          # 0: Codex's own default


def test_settings_and_url_rewrite():
    assert mg.guard_settings({}) == (120.0, 3)
    assert mg.guard_settings({"RCB_MODEL_GUARD_FIRST_BYTE_S": "90", "RCB_MODEL_GUARD_RETRIES": "2"}) == (90.0, 2)
    assert mg.guard_settings({"RCB_MODEL_GUARD_FIRST_BYTE_S": "0"}) is None
    assert mg.guard_settings({"RCB_MODEL_GUARD_RETRIES": "0"}) is None
    a = mg.GuardedModelRequests()
    assert a.guarded("http://sim:18090/v1") == "http://sim:18090/v1"     # not started: unchanged
    a._guard_target = mg.origin("http://sim:18090/v1")
    assert a.guarded("http://sim:18090/v1") == f"http://127.0.0.1:{mg.GUARD_PORT}/v1"
    assert a.guarded("http://sim:18090/backend-api/codex") == f"http://127.0.0.1:{mg.GUARD_PORT}/backend-api/codex"
    assert a.guarded("http://sim:18090") == f"http://127.0.0.1:{mg.GUARD_PORT}"
    assert a.guarded("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1"   # another origin


if __name__ == "__main__":
    names = [n for n in sorted(globals()) if n.startswith("test_")]
    bad = 0
    for n in names:
        try:
            globals()[n](); print("ok  ", n)
        except Exception:  # noqa: BLE001
            bad += 1; import traceback; traceback.print_exc(); print("FAIL", n)
    print(f"{len(names) - bad}/{len(names)} passed"); sys.exit(1 if bad else 0)
