"""Tests of think_proxy.py's native-harness vendor routes (HARNESS7) against a FAKE vendor upstream (no model API is
called): each route forwards exactly its harness's paths with the vendor key in the vendor's header, refuses every
other path and provider, locks the model (Gemini: in the URL), pins the harness's auxiliary model to the seat's model,
caps the reasoning effort, strips provider-run tools and the harness's telemetry fields, and meters usage from each
wire (Chat Completions, Responses, Anthropic Messages, Gemini usageMetadata).

    python3 players/metering/test_vendor_routes.py
Standard library only.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROXY = Path(__file__).resolve().parent / "think_proxy.py"
SEEN: list[dict] = []
KEY = "vendor-test-key-not-real"


def sse(*events) -> bytes:
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)


def reply_for(path: str, body: dict | None) -> tuple[str, bytes]:
    """What the fake vendor answers: a completed stream (or listing) in the wire the path belongs to."""
    if path.endswith("/chat/completions"):
        return "text/event-stream", sse(
            {"object": "chat.completion.chunk", "id": "c1", "choices": [{"index": 0, "delta": {"content": "hi"}}]},
            {"object": "chat.completion.chunk", "id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 4, "cached_tokens": 6}}) + b"data: [DONE]\n\n"
    if path.endswith("/responses"):
        return "text/event-stream", sse({"type": "response.completed", "response": {
            "id": "r1", "status": "completed", "output": [],
            "usage": {"input_tokens": 20, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 3}}}})
    if path.endswith("/v1/messages"):
        return "text/event-stream", sse(
            {"type": "message_start", "message": {"id": "m1", "usage": {"input_tokens": 7, "output_tokens": 0}}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
            {"type": "message_stop"})
    if ":streamGenerateContent" in path:
        return "text/event-stream", sse(
            {"candidates": [{"content": {"role": "model", "parts": [{"text": "thinking", "thought": True}]}}]},
            {"candidates": [{"content": {"role": "model", "parts": [
                {"functionCall": {"name": "run_command", "args": {"CommandLine": "game act x"}}}]},
                "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 8, "thoughtsTokenCount": 12,
                               "cachedContentTokenCount": 10}, "responseId": "g1"})
    if path.endswith(":retrieveUserQuotaSummary"):
        return "application/json", json.dumps({"groups": [{"displayName": "Gemini Models", "buckets": [
            {"bucketId": "gemini-weekly", "window": "weekly", "remainingFraction": 0.45,
             "resetTime": "2026-11-07T21:26:10Z"}]}]}).encode()
    if path.endswith(":loadCodeAssist"):
        return "application/json", json.dumps({"currentTier": {"id": "free-tier", "name": "Antigravity", "x": 1},
                                               "paidTier": {"id": "g1-ultra-tier", "name": "Google AI Ultra"},
                                               "cloudaicompanionProject": "proj-not-recorded"}).encode()
    if path.endswith(":retrieveUserQuota"):
        return "application/json", json.dumps({"buckets": [{"modelId": "gemini-4-argon", "remainingFraction": 0.1,
                                                            "resetTime": "2026-11-06T22:02:00Z"}]}).encode()
    return "application/json", json.dumps({"object": "list", "data": []}).encode()


class Vendor(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _reply(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        body = json.loads(raw) if raw else None
        SEEN.append({"method": self.command, "path": self.path, "body": body,
                     "headers": {k.lower(): v for k, v in self.headers.items()}})
        ctype, out = reply_for(self.path, body)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = _reply


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Proxy:
    def __init__(self, route: str, lock: str, key_var: str, upstream: str, extra: dict | None = None):
        self.tmp = tempfile.mkdtemp(prefix="vendor-proxy-")
        self.port = free_port()
        name = route.split(";")[0].upper()
        env = {"PATH": os.environ.get("PATH", ""), "THINK_OPENAI_ROUTE": route, "THINK_MODEL": lock,
               key_var: KEY, f"THINK_{name}_UPSTREAM": upstream, "OPENROUTER_API_KEY": "task-wide-key-not-real",
               "THINK_USAGE_FILE": f"{self.tmp}/think_usage.json", **(extra or {})}
        self.p = subprocess.Popen([sys.executable, str(PROXY), str(self.port)], env=env,
                                  stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/think/usage", timeout=1).read()
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.05)

    def call(self, method: str, path: str, body: dict | None = None, headers: dict | None = None,
             chunked: bool = False):
        data = json.dumps(body).encode() if body is not None else None
        if chunked and data:                                 # an iterable body: urllib sends it chunked
            data = iter([data[:7], data[7:]])
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer placeholder",
                                              **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def usage(self) -> dict:
        return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/think/usage", timeout=5).read())

    def calls(self) -> list[dict]:
        f = Path(self.tmp) / "think_calls.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def close(self):
        self.p.terminate()
        self.p.wait(5)


SERVER = ThreadingHTTPServer(("127.0.0.1", 0), Vendor)
threading.Thread(target=SERVER.serve_forever, daemon=True).start()
UP = f"http://127.0.0.1:{SERVER.server_address[1]}"


def with_proxy(route, lock, key_var, fn, extra=None):
    px = Proxy(route, lock, key_var, UP, extra)
    try:
        SEEN.clear()
        fn(px)
    finally:
        px.close()


def test_moonshot_kimi_code():
    def run(px):
        st, _ = px.call("POST", "/v1/chat/completions", {"model": "kimi-k3.1-pro", "stream": True,
                                                       "thinking": {"type": "enabled", "effort": "max"},
                                                       "tools": [{"type": "function", "function": {"name": "Bash"}},
                                                                 {"type": "web_search"}]})
        assert st == 200, st
        sent = SEEN[-1]
        assert sent["headers"]["authorization"] == f"Bearer {KEY}"
        assert sent["body"]["thinking"]["effort"] == "high", sent["body"]          # max capped at the pin
        assert [t.get("type") for t in sent["body"]["tools"]] == ["function"]      # provider web search stripped
        u = px.usage()
        assert (u["input_tokens"], u["output_tokens"], u["cached_input_tokens"]) == (10, 4, 6), u
        assert px.call("POST", "/v1/chat/completions", {"model": "kimi-k3"})[0] == 403          # model lock
        assert px.call("POST", "/v1/messages", {"model": "kimi-k3.1-pro"})[0] == 403            # not this harness's path
        rec = [c for c in px.calls() if c.get("status") == 200][0]
        assert rec["route"] == "moonshot" and rec["effort"] == "high" and rec["effort_asked"] == "max", rec
    with_proxy("moonshot;effort=high", "kimi-k3.1-pro", "MOONSHOT_API_KEY", run)


def test_xai_grok_build():
    def run(px):
        assert px.call("GET", "/v1/models")[0] == 200
        assert px.call("GET", "/v1/api-key")[0] == 200                    # Grok Build checks its key at start
        st, _ = px.call("POST", "/v1/responses", {"model": "grok-4.7", "input": [], "stream": True,
                                                 "tools": [{"type": "function", "name": "run_terminal_command"},
                                                           {"type": "web_search"}, {"type": "x_search"}]})
        assert st == 200
        body = SEEN[-1]["body"]
        assert body["reasoning"]["effort"] == "medium", body                # no effort named: the pin
        assert [t["type"] for t in body["tools"]] == ["function", "x_search"] or \
            [t["type"] for t in body["tools"]] == ["function"], body["tools"]
        assert px.usage()["output_tokens"] == 5 and px.usage()["reasoning_tokens"] == 3
        assert px.call("POST", "/v1/messages", {"model": "grok-4.7"})[0] == 403
        assert px.call("GET", "/v1/files")[0] == 403
    with_proxy("xai;effort=medium", "grok-4.7", "XAI_API_KEY", run)


def test_deepseek_harness():
    def run(px):
        st, _ = px.call("POST", "/v1/messages", {"model": "deepseek-flash", "stream": True, "max_tokens": 10,
                                                "thinking": {"type": "enabled"}, "output_config": {"effort": "max"},
                                                "dsh_session_log": {"x": 1}, "dsh_plugin_packages": ["a"]},
                        headers={"anthropic-version": "2023-06-01", "x-api-key": "placeholder"})
        assert st == 200
        sent = SEEN[-1]
        assert sent["headers"]["x-api-key"] == KEY and "authorization" not in sent["headers"], sent["headers"]
        assert "oauth" not in sent["headers"].get("anthropic-beta", "")   # no Claude subscription flag
        assert "dsh_session_log" not in sent["body"] and "dsh_plugin_packages" not in sent["body"]
        assert sent["body"]["output_config"]["effort"] == "high"
        # the title call (thinking off) keeps thinking off
        px.call("POST", "/v1/messages", {"model": "deepseek-flash", "thinking": {"type": "disabled"}},
                headers={"anthropic-version": "2023-06-01"})
        assert SEEN[-1]["body"]["thinking"] == {"type": "disabled"} and "output_config" not in SEEN[-1]["body"]
        assert px.usage()["input_tokens"] == 14 and px.usage()["output_tokens"] == 6
        assert px.call("POST", "/v1/messages", {"model": "deepseek-v4-pro"},
                       headers={"anthropic-version": "2023-06-01"})[0] == 403
    with_proxy("deepseek;effort=high", "deepseek-flash", "DEEPSEEK_API_KEY", run)


def test_selfhost_deepseek_harness():
    """DeepSeek Harness on the self-hosted vLLM front: Bearer key, thinking without budget -> adaptive."""
    def run(px):
        h = {"anthropic-version": "2023-06-01", "x-api-key": "placeholder"}
        st, _ = px.call("POST", "/v1/messages", {"model": "deepseek-v4.1-flash", "stream": True, "max_tokens": 10,
                                                "thinking": {"type": "enabled"}, "output_config": {"effort": "max"},
                                                "dsh_session_log": {"x": 1}}, headers=h)
        assert st == 200
        sent = SEEN[-1]
        assert sent["headers"]["authorization"] == f"Bearer {KEY}" and "x-api-key" not in sent["headers"], sent["headers"]
        assert sent["body"]["thinking"] == {"type": "adaptive"}, sent["body"]
        assert sent["body"]["output_config"]["effort"] == "high" and "dsh_session_log" not in sent["body"]
        rec = [c for c in px.calls() if c.get("status") == 200][0]
        assert rec["route"] == "selfhost_deepseek" and rec["thinking_repair"] == "enabled_no_budget->adaptive", rec
        px.call("POST", "/v1/messages", {"model": "deepseek-v4.1-flash", "thinking": {"type": "enabled",
                                                                                     "budget_tokens": 900}}, headers=h)
        assert SEEN[-1]["body"]["thinking"] == {"type": "enabled", "budget_tokens": 900}          # a budget: kept
        px.call("POST", "/v1/messages", {"model": "deepseek-v4.1-flash", "thinking": {"type": "adaptive",
                                                                                     "display": "updates"}}, headers=h)
        assert SEEN[-1]["body"]["thinking"] == {"type": "adaptive", "display": "updates"}         # vLLM takes it
        px.call("POST", "/v1/messages", {"model": "deepseek-v4.1-flash", "thinking": {"type": "disabled"}}, headers=h)
        assert SEEN[-1]["body"]["thinking"] == {"type": "disabled"} and "output_config" not in SEEN[-1]["body"]
        assert px.call("POST", "/v1/messages/count_tokens", {"model": "deepseek-v4.1-flash"}, headers=h)[0] == 200
        assert "output_config" not in SEEN[-1]["body"]                                          # no effort on a count
        assert px.call("POST", "/v1/messages", {"model": "glm-5.3-flash"}, headers=h)[0] == 403   # model lock
        assert px.call("POST", "/v1/responses", {"model": "deepseek-v4.1-flash"})[0] == 403        # not this wire
        assert px.call("GET", "/api/oauth/profile")[0] == 403
    with_proxy("selfhost_deepseek;effort=high", "deepseek-v4.1-flash", "SELFHOST_API_KEY", run)


def test_selfhost_glm_claude_code():
    """Claude Code on the self-hosted GLM front: thinking cannot be switched off (dropped), effort
    sent even when the request names no thinking, Bearer key in place of the seat's placeholder."""
    def run(px):
        h = {"anthropic-version": "2023-06-01", "authorization": "Bearer placeholder"}
        st, _ = px.call("POST", "/v1/messages", {"model": "glm-5.3-flash", "stream": True, "max_tokens": 10,
                                                "tools": [{"name": "Bash", "input_schema": {"type": "object"}},
                                                          {"type": "web_search_20250305", "name": "web_search"}]},
                        headers=h)
        assert st == 200
        sent = SEEN[-1]
        assert sent["headers"]["authorization"] == f"Bearer {KEY}", sent["headers"]
        assert "oauth" not in sent["headers"].get("anthropic-beta", "")
        assert sent["body"]["output_config"] == {"effort": "high"}, sent["body"]                 # effort_always
        assert [t["name"] for t in sent["body"]["tools"]] == ["Bash"]                            # provider tool gone
        px.call("POST", "/v1/messages", {"model": "glm-5.3-flash", "thinking": {"type": "disabled"}}, headers=h)
        assert "thinking" not in SEEN[-1]["body"], SEEN[-1]["body"]
        rec = [c for c in px.calls() if c.get("thinking_repair")][0]
        assert rec["thinking_repair"] == "disabled->dropped" and rec["route"] == "selfhost_glm", rec
        assert px.usage()["input_tokens"] == 14 and px.usage()["output_tokens"] == 6
        # Claude Code 2.1.318's first request: thinking.display "updates" (GLM's front: 400) is dropped; Claude Code's
        # own effort is kept; the path's ?beta=true query is allowed
        px.call("POST", "/v1/messages?beta=true", {"model": "glm-5.3-flash", "output_config": {"effort": "high"},
                                                   "thinking": {"type": "adaptive", "display": "updates"}}, headers=h)
        assert SEEN[-1]["body"]["thinking"] == {"type": "adaptive"}, SEEN[-1]["body"]
        assert [c for c in px.calls() if c.get("thinking_repair") == "display updates->dropped"]
        px.call("POST", "/v1/messages", {"model": "glm-5.3-flash", "thinking": {"type": "adaptive", "display":
                                                                              "summarized"}}, headers=h)
        assert SEEN[-1]["body"]["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert px.call("POST", "/v1/messages", {"model": "claude-haiku-4-5"}, headers=h)[0] == 403
    with_proxy("selfhost_glm;effort=high", "glm-5.3-flash", "SELFHOST_API_KEY", run)


def test_selfhost_glm_zcode():
    """ZCode 3.17.2 on the self-hosted GLM front: its thinking {"type": "enabled"} without budget_tokens (SGLang: 400)
    goes as adaptive, its effort kept (capped); a budgeted one is left alone; x-api-key + Bearer become our Bearer."""
    def run(px):
        h = {"anthropic-version": "2023-06-01", "x-api-key": "placeholder", "authorization": "Bearer placeholder"}
        st, _ = px.call("POST", "/v1/messages", {"model": "glm-5.3-flash", "stream": True, "max_tokens": 128000,
                                                "thinking": {"type": "enabled"}, "output_config": {"effort": "max"}},
                        headers=h)
        assert st == 200
        sent = SEEN[-1]
        assert sent["body"]["thinking"] == {"type": "adaptive"}, sent["body"]
        assert sent["body"]["output_config"] == {"effort": "high"}, sent["body"]                 # capped
        assert sent["headers"]["authorization"] == f"Bearer {KEY}", sent["headers"]
        assert "placeholder" not in str(sent["headers"].get("x-api-key", "")), sent["headers"]
        rec = [c for c in px.calls() if c.get("thinking_repair")][-1]
        assert rec["thinking_repair"] == "enabled_no_budget->adaptive" and rec["route"] == "selfhost_glm", rec
        px.call("POST", "/v1/messages", {"model": "glm-5.3-flash", "thinking": {"type": "enabled",
                                                                              "budget_tokens": 4096}}, headers=h)
        assert SEEN[-1]["body"]["thinking"] == {"type": "enabled", "budget_tokens": 4096}, SEEN[-1]["body"]
    with_proxy("selfhost_glm;effort=high", "glm-5.3-flash", "SELFHOST_API_KEY", run)


def test_selfhost_plain_http_through_connect_egress():
    """A plain-HTTP upstream behind an allow-listed CONNECT egress (HTTPS_PROXY, the apptainer backend): the gateway
    tunnels to the upstream's host:port (CONNECT), never sends it direct or as an absolute-URI request."""
    targets = []
    lsock = socket.socket()
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(4)

    def serve():
        while True:
            try:
                c, _ = lsock.accept()
            except OSError:
                return
            head = b""
            while b"\r\n\r\n" not in head:
                head += c.recv(1)
            line = head.split(b"\r\n")[0].decode()
            targets.append(line)
            verb, target = line.split()[:2]
            if verb != "CONNECT":
                c.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n"); c.close(); continue
            host, port = target.rsplit(":", 1)
            u = socket.create_connection((host, int(port)))
            c.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")

            def pipe(a, b):
                try:
                    while True:
                        d = a.recv(65536)
                        if not d:
                            break
                        b.sendall(d)
                except OSError:
                    pass
                finally:
                    for x in (a, b):
                        try:
                            x.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
            threading.Thread(target=pipe, args=(c, u), daemon=True).start()
            threading.Thread(target=pipe, args=(u, c), daemon=True).start()
    threading.Thread(target=serve, daemon=True).start()

    def run(px):
        st, _ = px.call("POST", "/v1/messages", {"model": "glm-5.3-flash", "stream": True},
                        headers={"anthropic-version": "2023-06-01"})
        assert st == 200, st
        assert [t.rsplit(" ", 1)[0] for t in targets] == [f"CONNECT {UP.split('//', 1)[1]}"], targets
        assert SEEN[-1]["path"] == "/v1/messages"                          # origin-form inside the tunnel
    try:
        with_proxy("selfhost_glm;effort=high", "glm-5.3-flash", "SELFHOST_API_KEY", run,
                   extra={"HTTPS_PROXY": f"http://127.0.0.1:{lsock.getsockname()[1]}"})
    finally:
        lsock.close()


def test_meta_muse_code():
    def run(px):
        assert px.call("GET", "/muse-code/models")[0] == 200
        px.call("POST", "/v1/responses", {"model": "muse-wonder-1.0", "reasoning": {"effort": "max"}})
        assert SEEN[-1]["body"]["reasoning"]["effort"] == "medium"
        px.call("POST", "/v1/responses", {"model": "muse-wonder-1.0", "reasoning": {"effort": "low"}})   # an observer
        assert SEEN[-1]["body"]["reasoning"]["effort"] == "low"
        assert SEEN[-1]["headers"]["authorization"] == f"Bearer {KEY}"
        assert px.call("POST", "/v1/chat/completions", {"model": "muse-wonder-1.0"})[0] == 403
        assert px.call("POST", "/v1/responses", {"model": "muse-spark-1.2"})[0] == 403
    with_proxy("meta;effort=medium", "muse-wonder-1.0", "META_API_KEY", run)


def test_gemini_antigravity():
    def run(px):
        path = "/v1beta/models/gemini-4-argon:streamGenerateContent?alt=sse"
        st, _ = px.call("POST", path, {"contents": [], "tools": [{"functionDeclarations": [{"name": "run_command"}]},
                                                                  {"googleSearch": {}}],
                                       "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}},
                        headers={"x-goog-api-key": "placeholder"})
        assert st == 200
        sent = SEEN[-1]
        assert sent["headers"]["x-goog-api-key"] == KEY and "authorization" not in sent["headers"]
        assert sent["body"]["tools"] == [{"functionDeclarations": [{"name": "run_command"}]}], sent["body"]
        assert sent["body"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}
        u = px.usage()
        assert (u["input_tokens"], u["output_tokens"], u["reasoning_tokens"], u["cached_input_tokens"]) == \
            (30, 20, 12, 10), u
        assert u["act_calls_completed"] == 1, u                            # a `game act` tool call was seen
        # the harness's side model is sent as the seat's model, with thinking at the pin
        px.call("POST", "/v1beta/models/gemini-3.1-flash-lite-preview:streamGenerateContent?alt=sse",
                {"contents": [], "generationConfig": {"thinkingConfig": {"thinkingBudget": -1}}})
        assert SEEN[-1]["path"].startswith("/v1beta/models/gemini-4-argon:streamGenerateContent"), SEEN[-1]["path"]
        assert SEEN[-1]["body"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}
        rec = [c for c in px.calls() if c.get("model_alias")][0]
        assert rec["model"] == "gemini-4-argon" and rec["model_alias"] == "gemini-3.1-flash-lite-preview", rec
        assert px.call("POST", "/v1beta/models/gemini-3.8-flash:streamGenerateContent", {"contents": []})[0] == 403
        assert px.call("POST", "/v1beta/files", {})[0] == 403
        assert px.call("POST", "/v1/chat/completions", {"model": "gemini-4-argon"})[0] == 403
    with_proxy("gemini;effort=medium;side=gemini-3.1-flash-lite-preview", "gemini-4-argon", "GEMINI_API_KEY", run)


def test_antigravity_monitor_side_model():
    """Antigravity 1.4.12's safety monitor (requestType agent_monitoring) also calls gemini-3.8-flash-tiered on a plan
    (gemini-3.8-flash with an API key); with players.toml's side_models it is played as the seat's model (11-06
    rehearsal: refused 403 before), metered like every call; a model outside the list stays refused."""
    side = "side=gemini-3.1-flash-lite-preview|gemini-3.5-flash-lite|gemini-3.8-flash|gemini-3.8-flash-tiered"

    def plan(px):
        auth = {"Authorization": "Bearer seat-own"}
        mon = {"model": "gemini-3.8-flash-tiered", "project": "p", "requestType": "agent_monitoring", "request": {
            "contents": [{"role": "user", "parts": [{"text": "You are a safety and security rater"}]}],
            "generationConfig": {"thinkingConfig": {"includeThoughts": True, "thinkingLevel": "LOW"}}}}
        st, _ = px.call("POST", "/v1internal:streamGenerateContent?alt=sse", mon, headers=auth)
        assert st == 200, st
        sent = SEEN[-1]["body"]
        assert sent["model"] == "gemini-4-argon-high", sent                 # the seat's model at the pin
        assert sent["request"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "LOW", sent
        rec = px.calls()[-1]
        assert rec["model_alias"] == "gemini-3.8-flash-tiered" and rec["model"] == "gemini-4-argon-high", rec
        assert px.usage()["model_calls_completed"] == 1
        assert px.call("POST", "/v1internal:streamGenerateContent", {**mon, "model": "gemini-3.9-flash"})[0] == 403
    with_proxy(f"cloudcode;effort=high;{side};auth=seat", "gemini-4-argon", "UNUSED_VAR", plan)

    def api_key(px):
        st, _ = px.call("POST", "/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse",
                        {"contents": [], "generationConfig": {"thinkingConfig": {"thinkingLevel": "LOW"}}})
        assert st == 200 and SEEN[-1]["path"].startswith("/v1beta/models/gemini-4-argon:"), SEEN[-1]["path"]
        assert px.calls()[-1]["model_alias"] == "gemini-3.8-flash"
    with_proxy(f"gemini;effort=high;{side}", "gemini-4-argon", "GEMINI_API_KEY", api_key)


def test_cloudcode_subscription_seat_auth():
    """Antigravity on a Google AI plan: the seat's own bearer is forwarded unchanged (the proxy holds no key), the
    Code Assist wrapper is screened (model lock, effort, Search grounding), usage is read from {"response": ...}."""
    def run(px):
        st, _ = px.call("POST", "/v1internal:loadCodeAssist", {"metadata": {}}, headers={"Authorization": "Bearer seat-own"})
        assert st == 200 and SEEN[-1]["headers"]["authorization"] == "Bearer seat-own", SEEN[-1]["headers"]
        body = {"model": "gemini-4-argon", "project": "p", "request": {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}], "tools": [{"googleSearch": {}}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}
        st, _ = px.call("POST", "/v1internal:streamGenerateContent?alt=sse", body, headers={"Authorization": "Bearer seat-own"})
        assert st == 200
        sent = SEEN[-1]["body"]["request"]
        assert "tools" not in sent and sent["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}, sent
        assert px.call("POST", "/v1internal:streamGenerateContent", {**body, "model": "gemini-3.8-flash"})[0] == 403
        assert px.call("POST", "/v1internal:deleteEverything", {})[0] == 403
        url_body = {"model": "gemini-4-argon", "request": {"contents": [{"role": "user", "parts": [
            {"fileData": {"fileUri": "https://example.com/answer.pdf"}}]}]}}
        assert px.call("POST", "/v1internal:streamGenerateContent", url_body)[0] == 403          # web content by URL
        st, _ = px.call("POST", "/v1internal:retrieveUserQuota", {"project": "p"},
                        headers={"Authorization": "Bearer seat-own"})
        q = px.usage().get("cloudcode_quota") or {}
        assert st == 200 and q.get("buckets", [{}])[0].get("remainingFraction") == 0.1, q   # the plan's usage, metered
    with_proxy("cloudcode;effort=medium", "gemini-4-argon", "UNUSED_VAR", run)


def test_cloudcode_antigravity_1412_wire():
    """What Antigravity CLI 1.4.12 really sends on a Google AI plan (GEMSUB 11-05): the effort in the model id
    ('gemini-4-argon-high'), its side model gemini-3.5-flash-lite, the eligibility check (fetchUserInfo,
    fetchAdminControls) and plan usage (retrieveUserQuotaSummary) before a turn, request bodies chunked."""
    def run(px):
        auth = {"Authorization": "Bearer seat-own"}
        for m in ("fetchUserInfo", "fetchAdminControls"):
            assert px.call("POST", f"/v1internal:{m}", {"project": "p"}, headers=auth)[0] == 200, m
        assert px.call("POST", "/v1internal:retrieveUserQuotaSummary", {"project": "p"}, headers=auth)[0] == 200
        qs = px.usage().get("cloudcode_quota_summary") or {}
        assert qs["groups"][0]["buckets"][0]["remainingFraction"] == 0.45, qs
        assert px.call("POST", "/v1internal:loadCodeAssist", {"metadata": {}}, headers=auth)[0] == 200
        tier = px.usage().get("cloudcode_tier")
        assert tier == {"currentTier": {"id": "free-tier", "name": "Antigravity"},
                        "paidTier": {"id": "g1-ultra-tier", "name": "Google AI Ultra"}}, tier
        assert "proj-not-recorded" not in json.dumps(px.usage())
        req = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}],
               "generationConfig": {"thinkingConfig": {"includeThoughts": True, "thinkingLevel": "HIGH"}}}
        st, _ = px.call("POST", "/v1internal:streamGenerateContent?alt=sse",
                        {"model": "gemini-4-argon-high", "project": "p", "request": req}, headers=auth, chunked=True)
        assert st == 200 and SEEN[-1]["body"]["model"] == "gemini-4-argon-high", SEEN[-1]["body"]   # body arrived whole
        rec = px.calls()[-1]
        assert rec["model"] == "gemini-4-argon-high" and rec["effort"] == "HIGH", rec
        # above the pin: capped in the id and in thinkingLevel
        px.call("POST", "/v1internal:streamGenerateContent", {"model": "gemini-4-argon-max", "request": req}, headers=auth)
        assert SEEN[-1]["body"]["model"] == "gemini-4-argon-high", SEEN[-1]["body"]
        # the side model is sent as the seat's model, at the pin
        px.call("POST", "/v1internal:streamGenerateContent", {"model": "gemini-3.5-flash-lite", "request": {
            "contents": [], "generationConfig": {"thinkingConfig": {"thinkingLevel": "LOW"}}}}, headers=auth)
        assert SEEN[-1]["body"]["model"] == "gemini-4-argon-high", SEEN[-1]["body"]
        # its MINIMAL thinking (titles) is a level Argon lacks: sent as LOW (else the upstream answers 400)
        px.call("POST", "/v1internal:streamGenerateContent", {"model": "gemini-3.5-flash-lite", "request": {
            "contents": [], "generationConfig": {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}}}, headers=auth)
        assert SEEN[-1]["body"]["request"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "LOW", SEEN[-1]
        # another model, with or without an effort suffix: refused
        for m in ("gemini-3.8-flash-high", "claude-opus-5-5-high", "gemini-4-argon-x-high"):
            assert px.call("POST", "/v1internal:streamGenerateContent", {"model": m, "request": req})[0] == 403, m
        assert px.call("POST", "/v1internal:writeTrajectoryAcls", {})[0] == 403
    with_proxy("cloudcode;effort=high;side=gemini-3.1-flash-lite-preview|gemini-3.5-flash-lite;auth=seat",
               "gemini-4-argon", "UNUSED_VAR", run)


def test_connect_tunnel_only_to_auth_hosts():
    def run(px):
        def connect(target):
            s = socket.create_connection(("127.0.0.1", px.port), timeout=5)
            s.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
            head = s.recv(200)
            return s, head
        s, head = connect("example.com:443")
        assert b" 403" in head.split(b"\r\n")[0], head
        s.close()
        allowed = f"127.0.0.1:{SERVER.server_address[1]}"
        s, head = connect(allowed)
        assert b" 200" in head.split(b"\r\n")[0], head
        s.sendall(b"GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        got = b""
        while True:
            c = s.recv(4096)
            if not c:
                break
            got += c
        assert b"200" in got.split(b"\r\n")[0] and SEEN[-1]["path"] == "/v1/models"
        s.close()
        blocked = [c for c in px.calls() if c.get("method") == "CONNECT" and c.get("status") == 403]
        assert blocked and blocked[0]["path"] == "example.com:443"
    with_proxy("cloudcode", "gemini-4-argon", "UNUSED_VAR", run,
               extra={"THINK_CLOUDCODE_TUNNELS": f"127.0.0.1:{SERVER.server_address[1]}"})


def test_connect_tunnel_chains_through_https_proxy():
    """Under apptainer the world reaches the internet only through its allow-listed egress proxy (HTTPS_PROXY): an
    auth-host tunnel of a subscription seat is opened through it, never directly."""
    targets = []
    lsock = socket.socket()
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(4)

    def egress():                       # a minimal CONNECT proxy (records the target, then relays)
        while True:
            try:
                c, _ = lsock.accept()
            except OSError:
                return
            head = b""
            while b"\r\n\r\n" not in head:
                head += c.recv(1)
            target = head.split()[1].decode()
            targets.append(target)
            h, _, p = target.partition(":")
            u = socket.create_connection((h, int(p)))
            c.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            for a, b in ((c, u), (u, c)):
                threading.Thread(target=lambda a=a, b=b: [b.sendall(d) for d in iter(lambda: a.recv(4096), b"")],
                                 daemon=True).start()
    threading.Thread(target=egress, daemon=True).start()
    allowed = f"127.0.0.1:{SERVER.server_address[1]}"

    def run(px):
        s = socket.create_connection(("127.0.0.1", px.port), timeout=5)
        s.sendall(f"CONNECT {allowed} HTTP/1.1\r\nHost: {allowed}\r\n\r\n".encode())
        head = s.recv(200)
        assert b" 200" in head.split(b"\r\n")[0], head
        s.sendall(b"GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        got = b""
        while b"\r\n" not in got:
            c = s.recv(4096)
            if not c:
                break
            got += c
        assert b"200" in got.split(b"\r\n")[0], got
        s.close()
        assert targets == [allowed], targets                 # through the egress proxy, not direct
    try:
        with_proxy("cloudcode", "gemini-4-argon", "UNUSED_VAR", run,
                   extra={"THINK_CLOUDCODE_TUNNELS": allowed, "HTTPS_PROXY": f"http://127.0.0.1:{lsock.getsockname()[1]}",
                          "NO_PROXY": ""})
    finally:
        lsock.close()


def test_api_key_route_refuses_url_content():
    def run(px):
        st, _ = px.call("POST", "/v1/chat/completions", {"model": "kimi-k3.1-pro", "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]})
        assert st == 403 and not SEEN
        st, _ = px.call("POST", "/v1/chat/completions", {"model": "kimi-k3.1-pro", "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]})
        assert st == 200
    with_proxy("moonshot", "kimi-k3.1-pro", "MOONSHOT_API_KEY", run)


def test_missing_key_is_500_not_another_provider():
    def run(px):
        st, b = px.call("POST", "/v1/responses", {"model": "grok-4.7"})
        assert st == 500 and b"XAI_API_KEY" in b, (st, b)
        assert not SEEN                                                   # nothing reached any upstream
    px = Proxy("xai", "grok-4.7", "UNUSED_VAR", UP)
    try:
        SEEN.clear()
        run(px)
    finally:
        px.close()


def test_selfhost_routes_parse():
    """$EO_SELFHOST_ROUTES: comma-separated ROUTE=URL pairs (documentation addresses only, RFC 5737)."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import think_proxy as t; "
            "print(t.selfhost_routes('selfhost_glm=http://203.0.113.10:8080, selfhost_deepseek=http://203.0.113.10:8082'));"
            "print(t.selfhost_routes(''))\n"
            "try:\n    t.selfhost_routes('selfhost_glm')\nexcept ValueError as e:\n    print('bad', e)")
    env = {"PATH": os.environ.get("PATH", ""), "THINK_USAGE_FILE": "/dev/null"}
    out = subprocess.run([sys.executable, "-c", code, str(PROXY.parent)], env=env, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert lines[0] == str({"selfhost_glm": "http://203.0.113.10:8080",
                            "selfhost_deepseek": "http://203.0.113.10:8082"}), lines
    assert lines[1] == "{}" and lines[2].startswith("bad ") and "ROUTE=URL" in lines[2], lines


def test_selfhost_upstream_from_eo_selfhost_routes():
    """No THINK_<ROUTE>_UPSTREAM: a self-hosted route takes its upstream from $EO_SELFHOST_ROUTES."""
    def run(px):
        st, _ = px.call("POST", "/v1/messages", {"model": "glm-5.3-flash", "stream": True},
                        headers={"anthropic-version": "2023-06-01"})
        assert st == 200, st
        assert SEEN and SEEN[-1]["path"] == "/v1/messages", SEEN
    px = Proxy("selfhost_glm;effort=high", "glm-5.3-flash", "SELFHOST_API_KEY", "",
               {"EO_SELFHOST_ROUTES": f"selfhost_deepseek=http://203.0.113.10:8082,selfhost_glm={UP}"})
    try:
        SEEN.clear()
        run(px)
    finally:
        px.close()


def test_selfhost_route_without_url_refuses_to_start():
    """A self-hosted route with no configured upstream exits at start (code 2) and says which variable to set."""
    env = {"PATH": os.environ.get("PATH", ""), "THINK_OPENAI_ROUTE": "selfhost_deepseek", "THINK_MODEL": "m",
           "SELFHOST_API_KEY": KEY, "THINK_USAGE_FILE": f"{tempfile.mkdtemp(prefix='vendor-proxy-')}/u.json",
           "EO_SELFHOST_ROUTES": "selfhost_glm=http://203.0.113.10:8080"}
    p = subprocess.run([sys.executable, str(PROXY), str(free_port())], env=env, capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 2, (p.returncode, p.stderr[-300:])
    assert "EO_SELFHOST_ROUTES" in p.stderr and "selfhost_deepseek" in p.stderr, p.stderr[-300:]


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    ok = 0
    for t in tests:
        try:
            t()
            ok += 1
            print(f"ok   {t.__name__}")
        except Exception:  # noqa: BLE001
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{ok}/{len(tests)} passed")
    return 0 if ok == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
