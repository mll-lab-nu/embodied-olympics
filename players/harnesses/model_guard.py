#!/usr/bin/env python3
"""Local guard between a harness's CLI (Codex, Claude Code) and its model endpoint: one model request that hangs is
sent again.

Why: a single model request sometimes hangs for 5-30 minutes before its first byte (Astra on Azure and OpenRouter,
2026-10-16: 444 s, 1270 s, ~1950 s) and the seat loses a review on time
(ready_timeout). Neither CLI cuts such a request in time: Codex's stream_idle_timeout_ms did not fire on a 444 s wait
for the first byte, and both CLIs only retry after their own timeouts of several minutes.

What: the CLI talks to this guard on 127.0.0.1 (the harness points its base URL here), the guard forwards each request
unchanged to TARGET (the seat's metering proxy, e.g. http://sim:18090). When a request has no response byte after
FIRST_BYTE_S, the guard sends the same request again, at most RETRIES more times, one every FIRST_BYTE_S (hedged: an
earlier attempt stays open, the first attempt that starts answering is relayed and the others are closed; so a
response that is merely slow is never thrown away, and the guard never waits longer than without it). An attempt that
fails to connect is replaced at once (after 1 s). Once an answer starts, its bytes are relayed as they come
(SSE streams included), with nothing retried. Status codes (4xx/5xx) are relayed as they are: the proxy and the CLI
keep their own retry rules for them.

A closed attempt adds no thinking time: the metering proxy (think_proxy.py) counts a response's usage from its last
event, which a closed attempt never delivers; its think_calls log shows the attempt as not completed.
One log line per request (JSON) on stderr: path, status, attempts, the winning attempt, the time to its first byte.

The Harbor adapters (codex_*.py, claude_think.py) start it in the agent container through GuardedModelRequests and
point their CLI at it; RCB_MODEL_GUARD_FIRST_BYTE_S (default 120) and RCB_MODEL_GUARD_RETRIES (default 3) on the host
set the limits, either 0 = no guard (the CLI talks to the proxy directly, as before).
A stream that stops after its first byte is the CLI's to cut: the Codex adapters set Codex's stream idle timeout
(codex_stream_settings below: 150 s instead of Codex's 300 s; RCB_CODEX_STREAM_IDLE_S on the host, 0 = Codex's own).

Usage (inside the agent container):  python3 model_guard.py PORT TARGET [FIRST_BYTE_S=120] [RETRIES=3]
Standard library only (the Harbor adapters' mixin below needs no import either).
"""
from __future__ import annotations

import http.client
import json
import os
import queue
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection",
              "content-length", "host"}
READ_TIMEOUT_S = 900.0           # once an attempt answers: per read (the metering proxy waits 600 s upstream)
RECONNECT_WAIT_S = 1.0           # before replacing an attempt that failed to connect


def read_body(rfile, headers) -> bytes:
    """A request body by Content-Length or by chunked transfer coding. Antigravity CLI 1.4.12 sends its
    streamGenerateContent bodies chunked: read by Content-Length alone they were forwarded empty and every model call
    came back 400 INVALID_ARGUMENT (GEMSUB 11-05). The body is forwarded with a Content-Length."""
    if "chunked" in (headers.get("Transfer-Encoding") or "").lower():
        parts = []
        while True:
            size = int(rfile.readline().split(b";", 1)[0].strip() or b"0", 16)
            if size == 0:
                while rfile.readline() not in (b"\r\n", b"\n", b""):     # trailers
                    pass
                return b"".join(parts)
            parts.append(rfile.read(size))
            rfile.readline()                                            # the chunk's CRLF
    length = int(headers.get("Content-Length") or 0)
    return rfile.read(length) if length else b""


class Attempt:
    """One upstream request: run() in its own thread puts (attempt, response, first bytes, error) on `results`."""

    def __init__(self, n: int, target: str, method: str, path: str, body: bytes | None, headers: dict, results):
        self.n, self.target, self.method, self.path, self.body, self.headers = n, target, method, path, body, headers
        self.results, self.lock, self.abandoned, self.conn, self.t0 = results, threading.Lock(), False, None, 0.0
        self.done = False

    def run(self) -> None:
        self.t0 = time.monotonic()
        resp, first, err = None, b"", None
        try:
            u = urlsplit(self.target)
            cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            with self.lock:
                if self.abandoned:
                    return
                self.conn = cls(u.hostname, u.port, timeout=READ_TIMEOUT_S)
            self.conn.request(self.method, self.path, body=self.body, headers=self.headers)
            resp = self.conn.getresponse()
            first = resp.read1(65536)
        except Exception as exc:  # noqa: BLE001
            err = exc
        with self.lock:
            if not self.abandoned:
                self.results.put((self, resp, first, err))
                return
        close(resp, self.conn)

    def abandon(self) -> None:
        """Close this attempt (it lost or is no longer wanted); wakes a thread blocked on the socket."""
        with self.lock:
            self.abandoned = True
            conn = self.conn
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        close(None, conn)


def close(resp, conn) -> None:
    for x in (resp, conn):
        try:
            if x is not None:
                x.close()
        except Exception:  # noqa: BLE001
            pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    target = "http://127.0.0.1:18090"
    first_byte_s = 120.0
    retries = 3

    def log_message(self, fmt, *args):  # one JSON line per request instead (log())
        pass

    def log(self, **rec) -> None:
        sys.stderr.write(json.dumps({"t": round(time.time(), 3), "method": self.command, "path": self.path, **rec})
                         + "\n")
        sys.stderr.flush()

    def _forward(self, body: bytes | None) -> None:
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
        results: queue.Queue = queue.Queue()
        attempts: list[Attempt] = []
        errors: list[str] = []
        t0 = time.monotonic()

        def launch() -> float:
            a = Attempt(len(attempts) + 1, self.target, self.command, self.path, body, headers, results)
            attempts.append(a)
            threading.Thread(target=a.run, daemon=True).start()
            return time.monotonic() + self.first_byte_s

        next_at = launch()
        winner = None
        while winner is None:
            more = len(attempts) < 1 + self.retries
            if not more and all(a.done for a in attempts):
                break                                   # every attempt failed
            try:
                a, resp, first, err = results.get(timeout=max(0.0, next_at - time.monotonic()) if more else None)
            except queue.Empty:
                next_at = launch()                      # no byte yet: the same request again, the earlier stays open
                continue
            a.done = True
            if err is None:
                winner = (a, resp, first)
            else:
                errors.append(f"{a.n}: {err!r}"[:200])
                if more:
                    time.sleep(RECONNECT_WAIT_S)
                    next_at = launch()
        for a in attempts:
            if winner is None or a is not winner[0]:
                a.abandon()
        while not results.empty():                      # results put before their attempt was abandoned
            other, r, _first, _err = results.get_nowait()
            close(r, other.conn)
        if winner is None:
            self.log(status=502, attempts=len(attempts), errors=errors)
            msg = json.dumps({"error": {"message": f"model_guard: upstream failure: {errors[-1] if errors else ''}"}})
            self.send_response_only(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg.encode())
            self.close_connection = True
            return
        a, resp, first = winner
        self.log(status=resp.status, attempts=len(attempts), winner=a.n,
                 first_byte_s=round(time.monotonic() - a.t0, 1), waited_s=round(time.monotonic() - t0, 1),
                 **({"errors": errors} if errors else {}))
        try:
            self.send_response_only(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_BY_HOP:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            chunk = first
            while chunk:
                self.wfile.write(chunk)
                self.wfile.flush()
                chunk = resp.read1(65536)
        except Exception as exc:  # noqa: BLE001   (the CLI went away, or the upstream dropped mid-answer)
            self.log(status=resp.status, relay_error=repr(exc)[:200])
        finally:
            close(resp, a.conn)
            self.close_connection = True

    def do_POST(self):
        self._forward(read_body(self.rfile, self.headers))

    def do_GET(self):
        self._forward(None)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(port: int, target: str, first_byte_s: float = 120.0, retries: int = 3, host: str = "127.0.0.1") -> Server:
    handler = type("GuardHandler", (Handler,), {"target": target.rstrip("/"), "first_byte_s": float(first_byte_s),
                                                "retries": int(retries)})
    return Server((host, port), handler)


# ------------------------------------------------------------------------------------------- the Harbor adapters' side
GUARD_PORT = 18081                       # or_proxy.py (the Gemini repair) uses 18080
GUARD_REMOTE_PATH = "/tmp/model_guard.py"
GUARD_LOG = "/logs/agent/model_guard.log"


def guard_settings(env=None) -> tuple[float, int] | None:
    """(first byte limit in s, retries) from RCB_MODEL_GUARD_FIRST_BYTE_S / RCB_MODEL_GUARD_RETRIES, None = off."""
    env = os.environ if env is None else env
    first_byte_s = float(env.get("RCB_MODEL_GUARD_FIRST_BYTE_S", "").strip() or 120)
    retries = int(env.get("RCB_MODEL_GUARD_RETRIES", "").strip() or 3)
    return None if first_byte_s <= 0 or retries <= 0 else (first_byte_s, retries)


CODEX_STREAM_IDLE_S = 150.0   # Codex's own default is 300 s


def codex_stream_settings(env=None) -> dict:
    """The Codex provider keys for a stream that stops after it started (the guard above covers only the wait for the
    first byte): {"stream_idle_timeout_ms": ...} from RCB_CODEX_STREAM_IDLE_S (default CODEX_STREAM_IDLE_S); 0 = {} =
    Codex's own default (300 s).

    Why (VOIDHSL 11-04): a ChatGPT-backend stream answered at once and then sent nothing; Codex waited its default
    300 s, cut it ("idle timeout waiting for SSE") and its retry answered in 32 s, but 300 s alone exceed the
    model-access threshold of most sessions (max(120 s, 5 % of the session)): one such stall voided the match.
    Why 150 s: the longest silence inside a normal response is one reasoning item (no reasoning summary is requested,
    so nothing streams until the item is done); in ~29k response items of the 11-01..11-04 Codex runs the longest gap
    was 108 s and none was over 120 s, so 150 s cuts no normal response. Codex then sends the request again at once
    (stream_max_retries, default 5, backoff from 0.2 s)."""
    env = os.environ if env is None else env
    idle_s = float(env.get("RCB_CODEX_STREAM_IDLE_S", "").strip() or CODEX_STREAM_IDLE_S)
    return {} if idle_s <= 0 else {"stream_idle_timeout_ms": int(round(idle_s * 1000))}


def origin(url: str) -> str:
    u = urlsplit(url)
    return f"{u.scheme}://{u.netloc}"


class GuardedModelRequests:
    """Mixin for a Harbor installed agent: start_model_guard(environment, url) starts the guard in the agent container
    (kept alive by a restart loop) in front of `url`'s origin; guarded(url) is then the URL to give the CLI (same path,
    on the guard). Until the guard answers on its port, guarded() returns `url` unchanged: the CLI talks to the
    endpoint directly, as without the guard."""

    _guard_target: str | None = None

    def guarded(self, url: str | None) -> str | None:
        target = self._guard_target
        if not target or not url or origin(url) != target:
            return url
        u = urlsplit(url)
        return urlunsplit(("http", f"127.0.0.1:{GUARD_PORT}", u.path, u.query, u.fragment))

    async def start_model_guard(self, environment, url: str | None) -> None:
        settings = guard_settings()
        if settings is None or not url:
            return
        first_byte_s, retries = settings
        loop = (f"while :; do python3 {GUARD_REMOTE_PATH} {GUARD_PORT} {origin(url)} {first_byte_s:g} {retries}; "
                "sleep 1; done")
        try:
            await environment.upload_file(Path(__file__), GUARD_REMOTE_PATH)
            result = await self.exec_as_agent(
                environment,
                command=(
                    f"mkdir -p {Path(GUARD_LOG).parent}\n"
                    f"nohup sh -c '{loop}' >>{GUARD_LOG} 2>&1 &\n"
                    "for i in $(seq 1 40); do\n"
                    f"  if python3 -c 'import socket; socket.create_connection((\"127.0.0.1\", {GUARD_PORT}), 1)' "
                    "2>/dev/null; then echo MODEL_GUARD_UP; break; fi\n"
                    "  sleep 0.25\n"
                    "done\n"
                    f"head -c 2000 {GUARD_LOG}; true"
                ),
            )
        except Exception as exc:  # noqa: BLE001   (no guard: the CLI goes to the endpoint directly)
            if getattr(self, "logger", None):
                self.logger.warning("model_guard not started: %r", exc)
            return
        if "MODEL_GUARD_UP" in str(getattr(result, "stdout", "") or ""):
            self._guard_target = origin(url)
        elif getattr(self, "logger", None):
            self.logger.warning("model_guard did not come up; the CLI talks to %s directly", origin(url))


def main(argv) -> int:
    port, target = int(argv[0]), argv[1]
    first_byte_s = float(argv[2]) if len(argv) > 2 else 120.0
    retries = int(argv[3]) if len(argv) > 3 else 3
    server = serve(port, target, first_byte_s, retries)
    sys.stderr.write(f"model_guard: 127.0.0.1:{port} -> {target}, first byte within {first_byte_s:g} s, "
                     f"at most {retries} more attempt(s)\n")
    sys.stderr.flush()
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
