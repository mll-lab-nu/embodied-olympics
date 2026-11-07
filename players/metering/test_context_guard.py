"""Tests of think_proxy.py's context guard (the ~1M-window routes' `max_context_tokens`), against a FAKE vendor upstream
(no model API is called):
  * the estimate: the conversation's reported input tokens plus its new tail; a new or shrunk conversation from its
    bytes; inline images counted as media parts, not as base64 text; the seat's own tokens-per-byte calibration;
  * the refusal: a request past the limit gets the vendor-style "context too long" answer in its harness's dialect,
    nothing reaches the upstream, and the refusal is recorded (think_calls `blocked` + `context_guard`, usage
    `context_guard_trips` / `context_guard_last` / `context_tokens_max`);
  * the dialects: each answer matches the overflow classifier of the pinned harness that gets it, transcribed from
    that harness's own code (HARNESS_CLASSIFIERS), and the recorded runs of the real harnesses against the guard
    (RECORDED, 11-06) say what each harness then did.

    python3 players/metering/test_context_guard.py
Standard library only.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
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
REPORTED_IN = [7]                                      # the input tokens the fake vendor reports


def _load_proxy_module():
    spec = importlib.util.spec_from_file_location("think_proxy_ctx_under_test", PROXY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TP = _load_proxy_module()

# The overflow classifiers of the pinned harnesses (players.toml), transcribed from their own code:
#   claude-code 2.1.318   Cto(): lower-cased message includes "prompt is too long" -> reason prompt_too_long ->
#                         reactive compaction; vBe() reads (actual, limit) tokens from it to size what it drops; A_: the
#                         exact Anthropic wording
#   deepseek-harness 0.2.1-rc.5   @deepseek-ai/dsh-llm isContextWindowExceededError() -> CONTEXT_WINDOW_EXCEEDED ->
#                         @deepseek-ai/dsh-compaction-basic "context-overflow" compaction and retry
#   kimi-code 2.4.1       CONTEXT_OVERFLOW_MESSAGE_PATTERNS (status 400/413/422) -> APIContextOverflowError ->
#                         recoverFromContextOverflow (compaction, retry)
_DSH = [re.compile(r"(?:^|[^a-z0-9])context[\s_-](?:length|window)[\s_-]"
                   r"(?:exceed(?:ed|s)?|overflow(?:ed)?|limit[\s_-]exceeded)(?:$|[^a-z0-9])", re.I),
        re.compile(r"\b(?:maximum|max)(?:\s+(?:allowed|supported))?\s+context\s+(?:length|window)\b", re.I),
        re.compile(r"\b(?:request|prompt|input|messages?)\s+(?:is\s+|are\s+)?too\s+(?:large|long)\s+for\s+"
                   r"(?:(?:this|the)\s+)?(?:model(?:'s)?\s+)?context(?:\s+window)?\b", re.I),
        re.compile(r"\b(?:input|prompt|request)\s+(?:is\s+)?too\s+(?:long|large)\s+for\s+(?:this|the)\s+model\b", re.I),
        re.compile(r"\b(?:input|prompt|request|messages?)\b.{0,40}\b(?:exceed(?:s|ed)?|overflows?|is\s+larger\s+than)\b"
                   r".{0,40}\b(?:the\s+)?(?:model(?:'s)?\s+)?context(?:\s+(?:length|window))?\b", re.I)]
_KIMI = [re.compile(p) for p in (
    r"context[ _-]?length", r"(?:context[ _-]?window.*exceed|exceed.*context[ _-]?window)", r"maximum context",
    r"exceed(?:ed|s|ing)?\s+(?:the\s+)?max(?:imum)?\s+tokens?",
    r"(?:too many tokens.*(?:prompt|input|context)|(?:prompt|input|context).*too many tokens)",
    r"prompt is too long.*maximum", r"input token count.*exceeds?.*maximum number of tokens",
    r"request.*exceed(?:ed|s|ing)?.*model token limit")]
HARNESS_CLASSIFIERS = {
    "claude-code": lambda m: "prompt is too long" in m.lower(),
    "deepseek-harness": lambda m: any(p.search(m) for p in _DSH),
    "kimi-code": lambda m: any(p.search(m.lower()) for p in _KIMI),
}
# What the real harnesses did when the guard refused them (11-06; each through think_proxy with the seat's settings,
# a guard limit of 45,000 tokens, against a fake vendor whose answers grow the conversation ~12k tokens per turn):
RECORDED = {
    "claude-code 2.1.318, selfhost_glm (anthropic)": "2 refusals; reactive compaction (compact_boundary pre 40k -> "
                                                     "post 10.5k) after each; the turn finished DONE",
    "deepseek-harness 0.2.1-rc.5, selfhost_deepseek / deepseek (dsh)": "2 refusals; context-overflow compaction and "
                                                                       "retry after each; the turn finished DONE",
    "deepseek-harness 0.2.1-rc.5, Anthropic wording only (no dsh suffix)": "turn ended: INVALID_REQUEST (why the dsh "
                                                                           "dialect exists)",
    "kimi-code 2.4.1, moonshot (chat)": "1 refusal; 'handoff summary' compaction and retry; then it compacted on its "
                                        "own below the limit it had learned; the turn finished DONE",
    "antigravity 1.4.12, gemini (gemini)": "turn ended with ERROR (agy has no overflow recovery; it compacts on its own "
                                           "at ~256k reported tokens, measured, far below the guard)",
}


def sse(*events) -> bytes:
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)


class Vendor(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        SEEN.append({"path": self.path, "bytes": len(raw)})
        n = REPORTED_IN[0]
        if self.path.endswith("/v1/messages"):
            out = sse({"type": "message_start", "message": {"id": "m1", "usage": {"input_tokens": n, "output_tokens": 0}}},
                      {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
                      {"type": "message_stop"})
        elif self.path.endswith("/chat/completions"):
            out = sse({"object": "chat.completion.chunk", "id": "c1", "choices": [{"index": 0, "delta": {"content": "hi"}}]},
                      {"object": "chat.completion.chunk", "id": "c1", "choices": [{"index": 0, "delta": {},
                                                                                   "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": n, "completion_tokens": 4}}) + b"data: [DONE]\n\n"
        else:                                             # Gemini / Code Assist streamGenerateContent
            out = sse({"response": {"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]},
                                                    "finishReason": "STOP"}],
                                    "usageMetadata": {"promptTokenCount": n, "candidatesTokenCount": 2}}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


SERVER = ThreadingHTTPServer(("127.0.0.1", 0), Vendor)
threading.Thread(target=SERVER.serve_forever, daemon=True).start()
UP = f"http://127.0.0.1:{SERVER.server_address[1]}"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Proxy:
    def __init__(self, route: str, lock: str, key_var: str):
        self.tmp = tempfile.mkdtemp(prefix="ctxguard-proxy-")
        self.port = free_port()
        name = route.split(";")[0].upper()
        env = {"PATH": os.environ.get("PATH", ""), "THINK_OPENAI_ROUTE": route, "THINK_MODEL": lock, key_var: KEY,
               f"THINK_{name}_UPSTREAM": UP, "THINK_USAGE_FILE": f"{self.tmp}/think_usage.json"}
        self.p = subprocess.Popen([sys.executable, str(PROXY), str(self.port)], env=env,
                                  stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/think/usage", timeout=1).read()
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.05)

    def call(self, path: str, body: dict):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     method="POST", headers={"Content-Type": "application/json",
                                                             "Authorization": "Bearer placeholder"})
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


def with_proxy(route, lock, key_var, fn):
    px = Proxy(route, lock, key_var)
    try:
        SEEN.clear()
        REPORTED_IN[0] = 7
        fn(px)
    finally:
        px.close()


def words(n: int) -> str:
    return " ".join(f"word{i}" for i in range(n // 8))


def anthropic_req(model: str, tail_bytes: int = 0, first: str = "play the match") -> dict:
    msgs = [{"role": "user", "content": [{"type": "text", "text": first, "cache_control": {"type": "ephemeral"}}]}]
    if tail_bytes:
        msgs += [{"role": "assistant", "content": [{"type": "text", "text": words(tail_bytes)}]},
                 {"role": "user", "content": [{"type": "text", "text": "go on", "cache_control": {"type": "ephemeral"}}]}]
    return {"model": model, "max_tokens": 100, "stream": True, "system": [{"type": "text", "text": "You are a player."}],
            "messages": msgs}


# ------------------------------------------------------------------------------------------------- pure functions
def test_estimate_usage_plus_tail_and_bytes():
    TP.CTX_ANCHORS.clear(); TP.CTX_RATIOS.clear()
    first = anthropic_req("m")
    body = json.dumps(first).encode()
    m1 = TP.ctx_measure(first, "anthropic", len(body))
    est, basis = TP.ctx_estimate(m1)
    assert basis == "bytes" and est == int(TP.CTX_RATIO_DEFAULT * len(body)), (est, basis, len(body))
    TP.ctx_learn(m1, {"input_tokens": 50, "cache_read_input_tokens": 900_000, "cache_creation_input_tokens": 50})
    grown = anthropic_req("m", tail_bytes=40_000)
    grown["messages"][0]["content"][0].pop("cache_control")              # cache marks moved: same conversation
    gb = json.dumps(grown).encode()
    m2 = TP.ctx_measure(grown, "anthropic", len(gb))
    assert m2["key"] == m1["key"], "cache_control marks must not change the conversation key"
    est, basis = TP.ctx_estimate(m2)
    expect = 900_100 + TP.CTX_RATIO_DEFAULT * (len(gb) - len(body))
    assert basis == "usage+tail" and abs(est - expect) <= 1, (est, expect)
    other = anthropic_req("m", first="another conversation")            # a new conversation: bytes
    ob = json.dumps(other).encode()
    assert TP.ctx_estimate(TP.ctx_measure(other, "anthropic", len(ob)))[1] == "bytes"
    shrunk = dict(first)                                                 # same key, fewer bytes (compacted): bytes
    m3 = TP.ctx_measure(shrunk, "anthropic", len(body) - 10)
    assert TP.ctx_estimate(m3)[1] == "bytes"


def test_media_counted_as_parts_not_base64():
    img = "iVBORw0KGgo" + "A" * 200_000
    payloads = {
        "anthropic": {"messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}}]}]},
        "chat": {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}]}]},
        "gemini": {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": img}}]}]},
        "cloudcode": {"model": "gemini-4-argon-high", "request": {"contents": [
            {"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": img}}]}]}},
    }
    for wire, p in payloads.items():
        m = TP.ctx_measure(p, wire, len(json.dumps(p)))
        assert m["media"] == 1 and m["text"] < 1000 and m["items"] == 1, (wire, m)
    long_text = {"messages": [{"role": "user", "content": [{"type": "text", "text": "plain words " * 5000}]}]}
    assert TP.ctx_measure(long_text, "anthropic", 60_000)["media"] == 0      # long prose is text, not media


def test_ratio_calibration():
    TP.CTX_ANCHORS.clear(); TP.CTX_RATIOS.clear()
    for i in range(5):
        m = {"key": f"k{i}", "items": 3, "text": 100_000, "media": 2}
        TP.ctx_learn(m, {"prompt_tokens": 25_000 + 2 * TP.CTX_MEDIA_TOKENS})
    assert abs(TP.ctx_ratio() - 0.25) < 1e-9, TP.ctx_ratio()
    TP.ctx_learn({"key": "tiny", "items": 1, "text": 500, "media": 0}, {"prompt_tokens": 400})   # < 20 KB: no reading
    TP.ctx_learn({"key": "odd", "items": 1, "text": 50_000, "media": 0}, {"prompt_tokens": 1})   # implausible: none
    assert abs(TP.ctx_ratio() - 0.25) < 1e-9 and len(TP.CTX_RATIOS) == 5
    TP.CTX_RATIOS.clear()


def test_dialects_match_the_harness_classifiers():
    a = TP.ctx_error("anthropic", 951_234, 950_000)
    msg = a["error"]["message"]
    assert a["type"] == "error" and a["error"]["type"] == "invalid_request_error" and set(a) == {"type", "error"}
    assert re.fullmatch(r"prompt is too long: \d+ tokens > \d+ maximum", msg), msg       # Claude Code's own A_ form
    m = re.search(r"prompt is too long[^0-9]*(\d+)\s*tokens?\s*>\s*(\d+)", msg, re.I)    # its vBe(): the gap it drops
    assert m and (int(m.group(1)), int(m.group(2))) == (951_234, 950_000)
    assert HARNESS_CLASSIFIERS["claude-code"](msg)
    assert not HARNESS_CLASSIFIERS["deepseek-harness"](msg), "DSH does not know Anthropic's wording (the dsh dialect)"
    d = TP.ctx_error("dsh", 951_234, 950_000)["error"]["message"]
    assert HARNESS_CLASSIFIERS["deepseek-harness"](d) and HARNESS_CLASSIFIERS["claude-code"](d), d
    c = TP.ctx_error("chat", 951_234, 950_000)
    assert c["error"]["code"] == "context_length_exceeded" and HARNESS_CLASSIFIERS["kimi-code"](c["error"]["message"])
    g = TP.ctx_error("gemini", 951_234, 950_000)["error"]
    assert g["status"] == "INVALID_ARGUMENT" and g["code"] == 400
    assert g["message"] == "The input token count (951234) exceeds the maximum number of tokens allowed (950000)."
    assert set(RECORDED) and all(RECORDED.values())


def test_routes_carry_the_guard():
    guarded = {r: v["context_error"] for r, v in TP.VENDOR_ROUTES.items() if v.get("max_context_tokens")}
    assert guarded == {"moonshot": "chat", "kimi_code": "chat", "deepseek": "dsh", "selfhost_deepseek": "dsh",
                       "gemini": "gemini", "cloudcode": "gemini", "selfhost_glm": "anthropic"}, guarded
    assert all(TP.VENDOR_ROUTES[r]["max_context_tokens"] == 950_000 for r in guarded)
    assert "max_context_tokens" not in TP.VENDOR_ROUTES["xai"] and "max_context_tokens" not in TP.VENDOR_ROUTES["meta"]


# ------------------------------------------------------------------------------------------------- through the proxy
def test_guard_refuses_in_the_anthropic_dialect_and_records_it():
    def run(px):
        st, _ = px.call("/v1/messages", anthropic_req("glm-5.3-flash"))
        assert st == 200 and len(SEEN) == 1
        st, out = px.call("/v1/messages", anthropic_req("glm-5.3-flash", tail_bytes=40_000))    # ~7 + 12k > 5,000
        assert st == 400 and len(SEEN) == 1, (st, out[:200])                                    # nothing forwarded
        err = json.loads(out)
        assert re.fullmatch(r"prompt is too long: \d+ tokens > 5000 maximum", err["error"]["message"]), err
        u = px.usage()
        assert u["context_guard_trips"] == 1 and u["context_guard_last"]["limit"] == 5000, u
        assert u["context_guard_last"]["basis"] == "usage+tail" and u["context_tokens_max"] > 5000, u
        assert u["failed_model_calls"] == 0 and u["blocked_requests"] == 0, u   # not a provider failure
        rec = [c for c in px.calls() if c.get("context_guard")]
        assert len(rec) == 1 and rec[0]["status"] == 400 and rec[0]["model_call"] is False, rec
        assert rec[0]["blocked"].startswith("context_guard") and rec[0]["route"] == "selfhost_glm", rec
        assert rec[0]["context_guard"]["tokens"] == rec[0]["context_tokens_est"] > 5000
        ok = [c for c in px.calls() if c.get("status") == 200]
        assert ok and isinstance(ok[0].get("context_tokens_est"), int)              # every call carries its estimate
        st, _ = px.call("/v1/messages", anthropic_req("glm-5.3-flash", first="a compacted summary"))   # smaller: ok
        assert st == 200 and len(SEEN) == 2
    with_proxy("selfhost_glm;effort=high;max_context=5000", "glm-5.3-flash", "SELFHOST_API_KEY", run)


def test_guard_dsh_dialect():
    def run(px):
        st, out = px.call("/v1/messages", anthropic_req("deepseek-v4.1-flash", tail_bytes=40_000))
        assert st == 400 and not SEEN
        assert HARNESS_CLASSIFIERS["deepseek-harness"](json.loads(out)["error"]["message"])
    with_proxy("selfhost_deepseek;effort=high;max_context=5000", "deepseek-v4.1-flash", "SELFHOST_API_KEY", run)


def test_guard_chat_dialect_kimi():
    def run(px):
        msgs = [{"role": "system", "content": "You are Kimi Code."}, {"role": "user", "content": "play"}]
        st, _ = px.call("/v1/chat/completions", {"model": "kimi-31-pro-nuvora", "stream": True, "messages": msgs})
        assert st == 200
        msgs += [{"role": "assistant", "content": words(40_000)}, {"role": "user", "content": "more"}]
        st, out = px.call("/v1/chat/completions", {"model": "kimi-31-pro-nuvora", "stream": True, "messages": msgs})
        assert st == 400 and len(SEEN) == 1
        assert HARNESS_CLASSIFIERS["kimi-code"](json.loads(out)["error"]["message"])
        assert px.calls()[-1]["context_guard"]["basis"] == "usage+tail"
    with_proxy("moonshot;effort=high;max_context=5000", "kimi-31-pro-nuvora", "MOONSHOT_API_KEY", run)


def test_guard_cloudcode_dialect_and_usage_base():
    def run(px):
        REPORTED_IN[0] = 4_990                                     # the vendor's own count is the base
        req = {"model": "gemini-4-argon-high", "project": "p", "request": {
            "systemInstruction": {"parts": [{"text": "You are Antigravity."}]},
            "contents": [{"role": "user", "parts": [{"text": "play"}]}]}}
        assert px.call("/v1internal:streamGenerateContent?alt=sse", req)[0] == 200
        req["request"]["contents"] += [{"role": "model", "parts": [{"text": "ok " * 20}]},
                                       {"role": "user", "parts": [{"text": "next"}]}]   # ~ +40 tokens of tail
        st, out = px.call("/v1internal:streamGenerateContent?alt=sse", req)
        assert st == 400 and len(SEEN) == 1, st
        assert json.loads(out)["error"]["status"] == "INVALID_ARGUMENT"
        g = px.calls()[-1]["context_guard"]
        assert g["basis"] == "usage+tail" and 5000 < g["tokens"] < 5100, g
    with_proxy("cloudcode;auth=seat;effort=high;max_context=5000", "gemini-4-argon", "UNUSED_KEY", run)


def test_guard_off():
    def run(px):
        st, _ = px.call("/v1/messages", anthropic_req("glm-5.3-flash", tail_bytes=40_000))
        assert st == 200 and px.usage()["context_guard_trips"] == 0
    with_proxy("selfhost_glm;effort=high;max_context=0", "glm-5.3-flash", "SELFHOST_API_KEY", run)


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
