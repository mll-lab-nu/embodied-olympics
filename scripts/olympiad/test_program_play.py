"""Offline checks of a program-play task's metering code: the act rule (think_clock.py) and the Azure failover
(think_proxy.py).

    python3 scripts/olympiad/test_program_play.py tasks/<task>    the task's copies (environment/sim/core/metering/
                                                                  think_clock.py + api_errors.py, environment/sim/
                                                                  metering/think_proxy.py, as tools/generate.py writes them)
    python3 scripts/olympiad/test_program_play.py                 the sources (core/metering/, players/metering/)

1. act rule: with a fake meter file, the act rule program accepts every act, per_response refuses without a new
   response, and a missing meter raises MeterError.
2. failover: the task's think_proxy.py runs against a fake Azure upstream whose first deployment fails inside the
   stream (rate_limit_exceeded), the second answers 429 and the third succeeds. Expected: both requests end on the
   third, 2 recorded switches, 0 failed calls, 0 rate-limit retries; the second request goes straight to the third.
3. API errors (api_errors.py, the model-API validity rule): a recovered stream error is transient (valid), so are 6
   and 50 (only recorded since 2026-10-17); above the sanity cap (> MAX_TRANSIENT_API_ERRORS, or too much of the session
   lost) the trial fails, trailing 429s are unrecovered (invalid); the
   incremental reader waits for a whole line; the failover log of check 2 has no errors.
4. shared files: the task's think_clock.py, api_errors.py and think_proxy.py are byte-identical to the sources
   (core/metering/think_clock.py, core/metering/api_errors.py, players/metering/think_proxy.py).
Exit status 0 when every check passes. Needs only the standard library and curl-free HTTP (urllib).
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def free_port():
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCES = {"think_clock.py": os.path.join(ROOT, "core", "metering"), "api_errors.py": os.path.join(ROOT, "core", "metering"),
           "think_proxy.py": os.path.join(ROOT, "players", "metering")}


def check_clock(meter):
    sys.path.insert(0, meter)
    import think_clock
    # core 0.4.0: the mode, the act rule and the wait are arguments (core/seats.py passes the TaskSpec's; the core
    # reads no environment outside core/taskspec.py)
    f = tempfile.mktemp()
    json.dump({"epoch": "e1", "model_calls_completed": 3, "act_calls_completed": 0, "requests": 3, "in_flight": 0}, open(f, "w"))
    ok = True
    for rule, expect in (("program", [True] * 3), ("per_response", [False] * 3)):
        c = think_clock.ThinkClock(usage_file=f, mode="model", act_rule=rule, rule_wait_s=0.05)
        c.rebase()
        got = [c.decided_by_model() for _ in range(3)]
        print(f"  act rule {rule}: {got}", "OK" if got == expect else "FAIL"); ok &= got == expect
    try:
        think_clock.ThinkClock(usage_file=tempfile.mktemp(), mode="model", act_rule="program").decided_by_model()
        print("  missing meter: accepted FAIL"); ok = False
    except think_clock.MeterError:
        print("  missing meter: refused OK")
    return ok


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    hits = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        m = body["model"]; Upstream.hits.append(m)
        if m == "dep-b":
            self.send_response(429); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}"); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()

        def ev(d):
            self.wfile.write(b"event: " + d["type"].encode() + b"\ndata: " + json.dumps(d).encode() + b"\n\n")
        ev({"type": "response.created", "response": {"id": "r1"}})
        if m == "dep-a":
            ev({"type": "response.failed", "response": {"id": "r1", "status": "failed",
                                                         "error": {"code": "rate_limit_exceeded", "message": "Rate limit"}}})
            return
        ev({"type": "response.output_text.delta", "delta": "hi"})
        ev({"type": "response.completed", "response": {"id": "r1", "status": "completed", "output": [],
                                                       "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}}})


def check_api_errors(meter, calls_file=None):
    sys.path.insert(0, meter)
    import api_errors as ae
    t = [0.0]

    def call(status=200, completed=True, stream_error=False, model_call=True, **kw):
        """A 5 s call; the next one starts 5 s after a completed call, 1 s after a failed one (the harness's retry)."""
        t[0] += 10
        rec = dict(t0=t[0] - 5, t1=t[0], status=status, completed=completed, stream_error=stream_error,
                   model_call=model_call, **kw)
        if not completed:
            t[0] -= 4
        return rec
    ok_ = call
    recovered = [ok_(), ok_(), call(200, False, True), ok_(), ok_()]
    six = [ok_()] + [x for _ in range(6) for x in (call(502, False, True), ok_())]
    cap = ae.MAX_TRANSIENT_API_ERRORS
    at_cap = [ok_() for _ in range(200)] + [x for _ in range(cap) for x in (call(502, False, True), ok_())]
    over_cap = [ok_() for _ in range(200)] + [x for _ in range(cap + 1) for x in (call(502, False, True), ok_())]
    # each failed call (5 s) is retried 30 s after it started: 4 x 35 s lost in a 170 s session
    slow = [dict(ok_(), t0=0, t1=5)] + [x for i in range(4) for x in (
        dict(call(502, False, True), t0=10 + 40 * i, t1=15 + 40 * i), dict(ok_(), t0=45 + 40 * i, t1=50 + 40 * i))]
    trailing = [ok_(), ok_(), call(429, False, True), call(429, False, True), call(429, False, True)]
    retried = [ok_(retries=[{"status": 429, "at": t[0] - 7, "wait_s": 1}])]
    not_model = [ok_(), call(404, False, True, model_call=False)]
    cases = {
        "recovered stream error -> transient, valid": (recovered, None, (1, 0, False)),
        "6 transient -> valid (recorded only)": (six, None, (6, 0, False)),
        f"{cap} transient -> valid": (at_cap, None, (cap, 0, False)),
        f"{cap + 1} transient -> invalid (sanity cap)": (over_cap, None, (cap + 1, 0, True)),
        "4 recovered errors, most of the session lost -> invalid (wait cap)": (slow, None, (4, 0, True)),
        "trailing 429s -> unrecovered, invalid": (trailing, None, (0, 3, True)),
        "429 retried inside the proxy, call completed -> transient": (retried, None, (1, 0, False)),
        "non-model request failing -> no error": (not_model, None, (0, 0, False)),
        "usage counts a failure not in the log -> unrecovered": (recovered, {"failed_model_calls": 2}, (1, 1, True)),
    }
    good = True
    for name, (recs, usage, want) in cases.items():
        r = ae.classify_calls(recs, usage)
        got = (r["transient_api_errors"], r["unrecovered_api_errors"], r["api_failure"])
        print(f"  api errors: {name}: {got}", "OK" if got == want else f"FAIL (want {want})"); good &= got == want
    # incremental reading as the services do it (a line still being written is not read yet)
    tmp = tempfile.mkdtemp()
    usage_file = os.path.join(tmp, "think_usage_A.json")
    path = ae.calls_file_for(usage_file)
    with open(path, "w") as f:
        retry = json.dumps(dict(ok_(), t0=trailing[2]["t1"] + 1, t1=trailing[2]["t1"] + 6))   # its retry
        f.write("".join(json.dumps(r) + "\n" for r in trailing[:3]) + retry[:20])
    first = ae.seat_api_errors(usage_file)
    with open(path, "a") as f:
        f.write(retry[20:] + "\n")
    second = ae.seat_api_errors(usage_file)
    inc = (path.endswith("think_calls_A.jsonl") and (first["unrecovered_api_errors"], first["api_failure"]) == (1, True)
           and (second["transient_api_errors"], second["api_failure"]) == (1, False))
    print("  api errors: incremental reader (partial line, then recovery):", "OK" if inc else f"FAIL {first} {second}")
    good &= inc
    if calls_file:
        r = ae.classify_file(calls_file)
        clean = (r["transient_api_errors"], r["unrecovered_api_errors"], r["api_failure"]) == (0, 0, False)
        print("  api errors: Azure failover log has no errors:", "OK" if clean else f"FAIL {r}"); good &= clean
    return good


def check_failover(meter, proxy_dir):
    up, px = free_port(), free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", up), Upstream)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    tmp = tempfile.mkdtemp()
    env = dict(os.environ, THINK_OPENAI_ROUTE="azure", AZURE_AI_ENDPOINT=f"http://127.0.0.1:{up}", AZURE_AI_API_KEY="dummy",
               AZURE_DEPLOYMENTS="dep-a,dep-b,dep-c", THINK_USAGE_FILE=f"{tmp}/usage.json", THINK_CALLS_FILE=f"{tmp}/calls.jsonl")
    proc = subprocess.Popen([sys.executable, os.path.join(proxy_dir, "think_proxy.py"), str(px)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{px}/think/usage", timeout=1); break
            except Exception:  # noqa: BLE001
                time.sleep(.1)
        texts = []
        for _ in range(2):
            req = urllib.request.Request(f"http://127.0.0.1:{px}/v1/responses", method="POST",
                                         data=json.dumps({"model": "openai/dep-a", "stream": True, "input": "hi"}).encode(),
                                         headers={"Content-Type": "application/json", "Authorization": "Bearer x"})
            texts.append(urllib.request.urlopen(req, timeout=30).read().decode())
    finally:
        proc.terminate(); proc.wait(); srv.shutdown()
    u = json.load(open(f"{tmp}/usage.json"))
    calls = [json.loads(l) for l in open(f"{tmp}/calls.jsonl")]
    checks = {
        "agent saw only completed streams": all("response.completed" in t and "rate_limit" not in t for t in texts),
        "upstream order a, b, c, c": Upstream.hits == ["dep-a", "dep-b", "dep-c", "dep-c"],
        "2 switches recorded": u.get("azure_failovers") == 2,
        "0 failed calls, 0 rate-limit retries": u.get("failed_model_calls") == 0 and u.get("rate_limit_retries") == 0,
        "both calls completed on dep-c": [c.get("azure_deployment") for c in calls] == ["dep-c", "dep-c"] and all(c.get("completed") for c in calls),
    }
    for k, v in checks.items():
        print(f"  failover: {k}:", "OK" if v else "FAIL")
    api_ok = check_api_errors(meter, f"{tmp}/calls.jsonl")
    return all(checks.values()) and api_ok


def check_shared_files(dirs):
    ok = True
    for f, src in SOURCES.items():
        same = open(os.path.join(dirs[f], f), "rb").read() == open(os.path.join(src, f), "rb").read()
        print(f"  shared files: {f} identical to {os.path.relpath(os.path.join(src, f), ROOT)}:", "OK" if same else "FAIL")
        ok &= same
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit(__doc__)
    if len(sys.argv) == 2:                           # a generated task (tools/generate.py, framework v0.2)
        sim = os.path.abspath(os.path.join(sys.argv[1], "environment", "sim"))
        if not os.path.isdir(os.path.join(sim, "core", "metering")):
            sys.exit(f"{sim}: no core/metering/ (not a task written by tools/generate.py)")
        dirs = {"think_clock.py": os.path.join(sim, "core", "metering"), "api_errors.py": os.path.join(sim, "core", "metering"),
                "think_proxy.py": os.path.join(sim, "metering")}
    else:
        dirs = SOURCES
    ok = check_clock(dirs["think_clock.py"])
    ok &= check_failover(dirs["api_errors.py"], dirs["think_proxy.py"])   # then check_api_errors on its call log
    ok &= check_shared_files(dirs)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)
