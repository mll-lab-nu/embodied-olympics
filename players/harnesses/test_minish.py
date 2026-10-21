"""Tests of the minimal shell agent (minish_agent.py, minish.py) without any model call: a local fake Responses API.

    python3 players/harnesses/test_minish.py        (python >= 3.11 for the entry tests; the rest on 3.8+)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
AGENT = HERE / "minish_agent.py"
sys.path.insert(0, str(HERE))
import minish_agent as ma  # noqa: E402


def sse(*events) -> bytes:
    return b"".join(b"event: x\ndata: " + json.dumps(e).encode() + b"\n\n" for e in events)


def completed(output, usage=None) -> dict:
    return {"type": "response.completed",
            "response": {"id": "resp_x", "status": "completed", "output": output,
                         "usage": usage or {"input_tokens": 10, "output_tokens": 3,
                                            "input_tokens_details": {"cached_tokens": 4}}}}


class FakeResponses:
    """A local Responses API: the n-th POST /v1/responses gets script[n] ((status, bytes) or a callable of the request
    body that returns one). Every request body is kept in `seen`."""

    def __init__(self, script):
        self.script, self.seen, self.paths = list(script), [], []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                outer.seen.append({"body": body, "auth": self.headers.get("Authorization")})
                outer.paths.append(self.path)
                step = outer.script.pop(0) if outer.script else (500, b'{"error": "script exhausted"}')
                status, data = step(body) if callable(step) else step
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream" if data.startswith(b"event:") else
                                 "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


def run_agent(url, work, extra=None, via_link=True, timeout=60):
    """Run minish_agent.py as a process (through a link named `minish`, as the adapter does); (rc, transcript rows)."""
    instr = Path(work) / "instruction.md"
    instr.write_text("Make a file and stop.")
    log = Path(work) / "minish.txt"
    exe = [sys.executable]
    if via_link:
        link = Path(work) / "bin" / "minish"
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(sys.executable)
        exe = [str(link)]
    env = dict(os.environ, MINISH_URL=url, MINISH_MODEL="openai/gpt-6-luna", MINISH_LOG=str(log),
               MINISH_CWD=str(Path(work) / "out"), MINISH_BACKOFF_S="0.05", MINISH_RETRIES="2",
               RO_AGENT_SHELLS="minish", PYTHONPATH=str(REPO))
    env.update(extra or {})
    p = subprocess.run(exe + [str(AGENT), "--instruction-file", str(instr)], env=env, capture_output=True, text=True,
                       timeout=timeout)
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    return p.returncode, rows, p


class AgentLoop(unittest.TestCase):
    def test_runs_a_command_returns_its_output_retries_a_5xx_and_stops_without_a_tool_call(self):
        call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "bash",
                "arguments": json.dumps({"command": "echo hello > made.txt && cat made.txt"})}
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"}

        def third(body):
            outs = [it for it in body["input"] if it.get("type") == "function_call_output"]
            assert outs and "hello" in outs[0]["output"] and outs[0]["call_id"] == "call_1", body["input"]
            assert any(it.get("type") == "reasoning" for it in body["input"]), "reasoning items go back"
            return 200, sse({"type": "response.created"}, completed([
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}]))

        fake = FakeResponses([(500, b'{"error": {"message": "upstream hiccup"}}'),
                              (200, sse({"type": "response.created"}, completed([reasoning, call]))),
                              third])
        try:
            with tempfile.TemporaryDirectory() as work:
                rc, rows, p = run_agent(fake.url, work)
                self.assertEqual(rc, 0, p.stdout + p.stderr)
                self.assertEqual((Path(work) / "out" / "made.txt").read_text().strip(), "hello")
        finally:
            fake.close()
        events = [r["event"] for r in rows]
        self.assertEqual(events[0], "start")
        self.assertIn("model_error", events)                      # the 500 ...
        self.assertEqual([r for r in rows if r["event"] == "model_error"][0]["status"], 500)
        self.assertIn("tool_call", events)                        # ... retried, then the command ran
        res = [r for r in rows if r["event"] == "tool_result"][0]
        self.assertEqual(res["exit"], 0)
        self.assertIn("hello", res["output"])
        stop = rows[-1]
        self.assertEqual((stop["event"], stop["reason"]), ("stop", "no_tool_call"))
        self.assertEqual(stop["input_tokens"], 20)                # two completed calls
        self.assertEqual(len(fake.seen), 3)
        self.assertTrue(all(x["auth"] == "Bearer rcb-think-proxy-placeholder" for x in fake.seen))
        self.assertEqual(set(fake.paths), {"/v1/responses"})
        first = fake.seen[0]["body"]
        self.assertEqual(first["model"], "openai/gpt-6-luna")
        self.assertIs(first["store"], False)
        self.assertIs(first["stream"], True)
        self.assertEqual(first["tools"][0]["name"], "bash")
        self.assertEqual(first["input"][0]["content"][0]["text"], "Make a file and stop.")

    def test_a_fatal_status_stops_with_a_non_zero_exit(self):
        fake = FakeResponses([(403, b'{"error": {"message": "model not allowed for this seat"}}')])
        try:
            with tempfile.TemporaryDirectory() as work:
                rc, rows, _ = run_agent(fake.url, work)
        finally:
            fake.close()
        self.assertEqual(rc, 1)
        self.assertEqual(len(fake.seen), 1)                       # 403 is not retried
        self.assertTrue(rows[-1]["reason"].startswith("model_error"))

    def test_a_stream_cut_off_before_completion_is_retried(self):
        call = {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": '{"command": "true"}'}
        fake = FakeResponses([(200, sse({"type": "response.created"})),          # no response.completed
                              (200, sse(completed([call]))),
                              (200, sse(completed([])))])
        try:
            with tempfile.TemporaryDirectory() as work:
                rc, rows, p = run_agent(fake.url, work)
        finally:
            fake.close()
        self.assertEqual(rc, 0, p.stderr)
        errs = [r for r in rows if r["event"] == "model_error"]
        self.assertTrue(errs and "stream closed" in errs[0]["error"])

    def test_commands_from_its_shell_end_the_process_walk_at_the_agent(self):
        """core/client.py's walk from a `game`-like caller: bash -lc (a wrapper) -> minish (argv[0] .../minish)."""
        probe = ("python3 -c 'import os, sys; sys.path.insert(0, os.environ[\"PYTHONPATH\"]); "
                 "from core import client; print(client.proc_ident(\"game\", os.getppid()))'")
        call = {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": json.dumps({"command": probe})}
        fake = FakeResponses([(200, sse(completed([call]))), (200, sse(completed([])))])
        try:
            with tempfile.TemporaryDirectory() as work:
                rc, rows, p = run_agent(fake.url, work)
        finally:
            fake.close()
        self.assertEqual(rc, 0, p.stderr)
        out = [r for r in rows if r["event"] == "tool_result"][0]["output"]
        self.assertIn("'interactive': True", out)
        self.assertIn("minish", out)


class Pieces(unittest.TestCase):
    def test_a_background_job_does_not_block_and_a_timeout_kills_the_command(self):
        with tempfile.TemporaryDirectory() as d:
            t = time.time()
            code, out = ma.run_bash("sleep 30 & echo started", 20, d, 1000)
            self.assertLess(time.time() - t, 10)
            self.assertEqual((code, out.strip()), (0, "started"))
            t = time.time()
            code, _ = ma.run_bash("sleep 30", 1, d, 1000)
            self.assertEqual(code, "timeout")
            self.assertLess(time.time() - t, 10)

    def test_long_output_keeps_head_and_tail(self):
        text = ma.truncate("a" * 50 + "b" * 50, 20)
        self.assertTrue(text.startswith("a" * 10) and text.endswith("b" * 10) and "80 characters omitted" in text)

    def test_the_context_budget_drops_whole_oldest_steps(self):
        conv = ma.Conversation("instruction", budget=600)
        for i in range(10):
            conv.steps.append([{"type": "function_call", "call_id": f"c{i}", "name": "bash", "arguments": "{}"},
                               {"type": "function_call_output", "call_id": f"c{i}", "output": "x" * 50}])
        conv.fit()
        items = conv.items()
        self.assertLessEqual(len(json.dumps(items)), 600)
        self.assertEqual(items[0]["content"][0]["text"], "instruction")
        self.assertIn("earlier steps were dropped", items[1]["content"][0]["text"])
        calls = [it["call_id"] for it in items if it.get("type") == "function_call"]
        outs = [it["call_id"] for it in items if it.get("type") == "function_call_output"]
        self.assertEqual(calls, outs)                              # never half a step
        self.assertEqual(calls[-1], "c9")


@unittest.skipIf(sys.version_info < (3, 11), "the framework needs python >= 3.11")
class EntryAndAdapter(unittest.TestCase):
    def test_the_entry_resolves_with_its_harness_markers_and_harbor_class(self):
        sys.path.insert(0, str(REPO))
        from framework.run import entries
        ev = entries.resolve("luna-minish")
        rec = ev.record
        self.assertEqual(rec["harness"]["name"], "minish")
        self.assertEqual(rec["harness"]["shell_markers"], ["minish"])
        self.assertEqual(rec["harness"]["adapter"]["ref"], "players.harnesses.minish:Minish")
        self.assertEqual(rec["launch"]["persistent_start"], "new_session_with_memory")
        args = entries.harbor_seat_args(ev, "A")
        self.assertIn("A=players.harnesses.minish:Minish@openrouter/openai/gpt-6-luna", args)
        env = entries.seat_env(ev, "A")
        self.assertEqual((env["THINK_MODEL_A"], env["RO_AGENT_SHELLS_A"], env["THINK_OPENAI_ROUTE_A"]),
                         ("gpt-6-luna", "minish", "openrouter"))
        self.assertEqual(entries.seat_env(entries.resolve("astra-minish"), "B")["THINK_OPENAI_ROUTE_B"], "azure")

    def test_the_adapter_sends_no_credential(self):
        try:
            import minish
        except ImportError as e:                                 # harbor is not installed in this interpreter
            self.skipTest(f"harbor not importable: {e}")
        env = minish.agent_env("http://127.0.0.1:18081/v1", "openrouter/openai/gpt-6-luna", "medium")
        self.assertEqual(env["MINISH_MODEL"], "openai/gpt-6-luna")
        self.assertEqual(env["MINISH_KEY"], minish.PLACEHOLDER_KEY)
        self.assertEqual(minish.think_url("http://sim:18090/v1"), "http://sim:18090/v1")
        self.assertEqual(minish.think_url("http://sim:18090"), "http://sim:18090/v1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
