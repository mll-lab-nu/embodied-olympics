"""Tests of think_proxy.py's raw traffic log (THINK_RAW_FILE; Chi 11-05 "save everything") against a FAKE upstream (no
model API is called): every call's request body and whole response are logged, one compressed line per call linked to
think_calls by seq and epoch; a streamed response is reassembled (Anthropic thinking + signature + redacted thinking +
text + tool input; the Responses API's reasoning item with its encrypted_content as given; Chat Completions deltas;
Gemini parts); the credentials never reach the file (Authorization, x-api-key, cookies, the account id, a key in the
query string, the proxy's own upstream credentials); a refused request is logged with its refusal; no file when the
switch is off.

    python3 players/metering/test_think_raw.py
Standard library only.
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_think_proxy import calls, start_proxy  # noqa: E402

SECRETS = ["sk-ant-oat01-SEATSECRETvalue1234567890", "fake-oauth", "fake-openrouter", "fake-chatgpt",
           "COOKIEVALUE123456", "ACCOUNTID-998877", "QUERYKEY-55443322", "XAPIKEY-1122334455"]
ENC = "gAAAAABencryptedReasoningBlob0123456789=="
SIG = "EqQBCkYIBRgCIkD-signature-bytes=="


def sse(handler, objs, anthropic=False):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Connection", "close")
    handler.send_header("Set-Cookie", "session=COOKIEVALUE123456")
    handler.send_header("x-request-id", "req-1")
    handler.end_headers()
    for o in objs:
        line = (b"event: " + o["type"].encode() + b"\n" if anthropic and "type" in o else b"")
        handler.wfile.write(line + b"data: " + json.dumps(o).encode() + b"\n\n")
        handler.wfile.flush()
    if not anthropic and not any("type" in o for o in objs):
        handler.wfile.write(b"data: [DONE]\n\n")


ANTHROPIC = [
    {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
                                          "content": [], "usage": {"input_tokens": 10, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Let me "}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "think."}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": SIG}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "redacted_thinking", "data": "REDACTEDBLOB"}},
    {"type": "content_block_stop", "index": 1},
    {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "Hello "}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "world"}},
    {"type": "content_block_stop", "index": 2},
    {"type": "content_block_start", "index": 3, "content_block": {"type": "tool_use", "id": "tu1", "name": "Bash",
                                                                  "input": {}}},
    {"type": "content_block_delta", "index": 3, "delta": {"type": "input_json_delta", "partial_json": "{\"command\": "}},
    {"type": "content_block_delta", "index": 3, "delta": {"type": "input_json_delta", "partial_json": "\"ls\"}"}},
    {"type": "content_block_stop", "index": 3},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}},
    {"type": "message_stop"},
]
RESPONSES = [
    {"type": "response.created", "response": {"id": "r1", "status": "in_progress"}},
    {"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs1", "encrypted_content": ENC,
                                                   "summary": [{"type": "summary_text", "text": "plan"}]}},
    {"type": "response.output_text.delta", "delta": "hi"},
    {"type": "response.completed", "response": {"id": "r1", "status": "completed", "output": [
        {"type": "reasoning", "id": "rs1", "encrypted_content": ENC, "summary": []},
        {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}],
        "usage": {"input_tokens": 3, "output_tokens": 2}}},
]
CHAT = [
    {"id": "c1", "object": "chat.completion.chunk", "model": "m",
     "choices": [{"index": 0, "delta": {"reasoning_content": "hmm "}}]},
    {"id": "c1", "object": "chat.completion.chunk", "model": "m",
     "choices": [{"index": 0, "delta": {"content": "ok", "tool_calls": [
         {"index": 0, "id": "t1", "function": {"name": "f", "arguments": "{\"a\":"}}]}}]},
    {"id": "c1", "object": "chat.completion.chunk", "model": "m",
     "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]},
                  "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
]


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.close_connection = True
        if self.path.startswith("/v1/messages"):
            sse(self, ANTHROPIC, anthropic=True)
        elif self.path.startswith("/v1/chat/completions"):
            sse(self, CHAT)
        else:
            sse(self, RESPONSES)


def call(port, method, path, body=None, headers=None):
    """One request -> (status, raw reply bytes) (the replies here are event streams)."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def records(path: Path) -> list[dict]:
    with gzip.open(path, "rb") as f:
        return [json.loads(x) for x in f.read().splitlines() if x]


def main() -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    up = f"http://127.0.0.1:{srv.server_address[1]}"
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("ok   " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw = tmp / "think_raw_A.jsonl.zst"
        p, port = start_proxy(tmp, up, THINK_RAW_FILE=str(raw))
        try:
            hdr = {"Authorization": "Bearer " + SECRETS[0], "x-api-key": SECRETS[7], "Cookie": "a=" + SECRETS[4],
                   "chatgpt-account-id": SECRETS[5], "anthropic-version": "2023-06-01",
                   "x-claude-code-session-id": "sess-1"}
            body_a = {"model": "m1", "stream": True, "messages": [{"role": "user", "content": "hi there"}],
                      "thinking": {"type": "enabled", "budget_tokens": 1000}}
            code, _ = call(port, "POST", "/v1/messages?beta=true&key=" + SECRETS[6], body_a, hdr)
            check("anthropic call answered", code == 200)
            body_r = {"model": "m1", "stream": True, "input": [{"role": "user", "content": "go"}],
                      "include": ["reasoning.encrypted_content"]}
            code, _ = call(port, "POST", "/v1/responses", body_r, {"Authorization": "Bearer " + SECRETS[0]})
            check("responses call answered", code == 200)
            code, _ = call(port, "POST", "/v1/chat/completions", {"model": "m1", "stream": True, "messages": []},
                           {"Authorization": "Bearer x"})
            code, _ = call(port, "POST", "/v1/files", {"x": 1}, {"Authorization": "Bearer " + SECRETS[0]})
            check("a path off the allowlist is refused", code == 403)
        finally:
            p.terminate()
            p.wait()
        files = sorted(x.name for x in tmp.iterdir())
        gz = tmp / "think_raw_A.jsonl.gz"
        check("the raw log is gzip members without a zstd module (.zst -> .gz): " + ", ".join(files), gz.is_file())
        recs = records(gz)
        cs = [c for c in calls(tmp, port)]
        check("one raw record per call (4)", len(recs) == 4)
        blob = gz.read_bytes()
        whole = gzip.decompress(blob)
        check("no credential in the raw log", not any(s.encode() in whole for s in SECRETS))
        a = next(r for r in recs if r["path"] == "/v1/messages")
        ca = next(c for c in cs if c.get("path") == "/v1/messages")
        check("seq and epoch link the raw record to think_calls", (a["seq"], a["epoch"]) == (ca["seq"], ca["epoch"]))
        rh = {k.lower(): v for k, v in a["request"]["headers"].items()}
        check("request headers redacted, others kept",
              rh.get("authorization") == "[redacted]" and rh.get("x-api-key") == "[redacted]"
              and rh.get("cookie") == "[redacted]" and rh.get("chatgpt-account-id") == "[redacted]"
              and rh.get("x-claude-code-session-id") == "sess-1")
        check("query key redacted", "key=%5Bredacted%5D" in (a.get("query") or "") and "beta=true" in a["query"])
        check("response Set-Cookie redacted", a["response"]["headers"].get("Set-Cookie") == "[redacted]")
        check("request body as sent", a["request"]["body"] == body_a)
        msg = (a["response"]["assembled"] or {}).get("message") or {}
        blocks = msg.get("content") or []
        check("anthropic thinking reassembled with its signature",
              blocks and blocks[0].get("thinking") == "Let me think." and blocks[0].get("signature") == SIG)
        check("redacted thinking kept as given", len(blocks) > 1 and blocks[1].get("data") == "REDACTEDBLOB")
        check("text and tool input reassembled", len(blocks) > 3 and blocks[2].get("text") == "Hello world"
              and blocks[3].get("input") == {"command": "ls"} and msg.get("stop_reason") == "tool_use")
        check("raw SSE kept whole", "message_stop" in a["response"]["raw"] and a["response"]["streamed"])
        r = next(r for r in recs if r["path"] == "/v1/responses")
        out = ((r["response"]["assembled"] or {}).get("response") or {}).get("output") or []
        check("responses reasoning item with encrypted_content as given",
              out and out[0].get("type") == "reasoning" and out[0].get("encrypted_content") == ENC)
        c = next(r for r in recs if r["path"] == "/v1/chat/completions")
        ch = ((c["response"]["assembled"] or {}).get("choices") or [{}])[0]
        check("chat deltas merged", ch.get("content") == "ok" and ch.get("reasoning_content") == "hmm "
              and ch.get("tool_calls", [{}])[0].get("function", {}).get("arguments") == "{\"a\":1}")
        b = next(r for r in recs if r["path"] == "/v1/files")
        check("refused request logged with its refusal", b.get("blocked") and b["status"] == 403 and b["seq"] is None
              and "think_proxy_refused" in b["response"]["raw"])

        p, port = start_proxy(tmp, up)            # switch off: no raw file
        try:
            call(port, "POST", "/v1/responses", body_r, {"Authorization": "Bearer x"})
        finally:
            p.terminate()
            p.wait()
        check("no raw log without THINK_RAW_FILE", sorted(x.name for x in tmp.glob("think_raw_*")) == [gz.name])

    import importlib.util
    spec = importlib.util.spec_from_file_location("tp", Path(__file__).resolve().parent / "think_proxy.py")
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
    gem = b"".join(b"data: " + json.dumps(o).encode() + b"\n\n" for o in [
        {"candidates": [{"content": {"parts": [{"text": "thinking ", "thought": True}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "more", "thought": True}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "answer", "thoughtSignature": "SIGG"}]},
                         "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 3}}])
    g = tp.assemble(gem, True)
    check("gemini thought parts merged, signature kept",
          g["wire"] == "gemini" and g["parts"][0] == {"text": "thinking more", "thought": True}
          and g["parts"][1].get("thoughtSignature") == "SIGG" and g["finishReason"] == "STOP")
    check("raw_headers drops every credential-like name",
          tp.raw_headers([("Authorization", "x"), ("X-Goog-Api-Key", "y"), ("api-key", "z"), ("x-auth-token", "w"),
                          ("content-type", "j")]) == {"Authorization": "[redacted]", "X-Goog-Api-Key": "[redacted]",
                                                       "api-key": "[redacted]", "x-auth-token": "[redacted]",
                                                       "content-type": "j"})
    srv.shutdown()
    print("all ok" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
