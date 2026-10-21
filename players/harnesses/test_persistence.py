"""Tests of the persistent format inside the seat adapters: the resume policy kwarg, the decision and record of how a
match opens (persistence.py), minish's session file and --resume, and (under the Harbor fork's interpreter) that the
adapters take the kwarg and keep Claude Code's memory on in a persistent match only. No model call, no container.

    python3 players/harnesses/test_persistence.py
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import persistence as ps  # noqa: E402
from test_minish import FakeResponses, completed, sse  # noqa: E402

AGENT = HERE / "minish_agent.py"


class FakeAgent:
    """exec_as_agent records the command; the probe ("PROBE") prints `probe_out`."""

    def __init__(self, probe_out="", fail=False):
        self.cmds, self.probe_out, self.fail = [], probe_out, fail

    async def exec_as_agent(self, environment, command, timeout_sec=None, **kw):
        self.cmds.append(command)
        if self.fail and "resume.json" not in command:
            raise RuntimeError("exec failed")
        return types.SimpleNamespace(stdout=self.probe_out if command == "PROBE" else "", return_code=0)


class Policy(unittest.TestCase):
    def test_kwarg(self):
        for given, want in ((None, None), ("", None), ("last", "last"), ("none", "none"),
                            ("resume_session", "last"), ("new_session_with_memory", "none")):
            kw = {"resume": given} if given is not None else {}
            self.assertEqual(ps.pop_policy(kw), want)
            self.assertNotIn("resume", kw)
        with self.assertRaises(ValueError):
            ps.pop_policy({"resume": "sometimes"})

    def run_open(self, agent, policy, prepare=None):
        return asyncio.run(ps.open_session(agent, None, policy, "PROBE", prepare=prepare))

    def test_last_resumes_when_the_carried_state_has_a_session(self):
        a = FakeAgent(probe_out="/logs/agent/sessions/projects/-app/s1.jsonl\n")
        rec = self.run_open(a, "last", prepare="MERGE")
        self.assertEqual((rec["resumed"], rec["session"]), (True, "/logs/agent/sessions/projects/-app/s1.jsonl"))
        self.assertEqual(a.cmds[:2], ["MERGE", "PROBE"])                       # the merge before the probe
        self.assertIn(ps.RECORD, a.cmds[-1])
        self.assertEqual(json.loads(a.cmds[-1].split("printf %s ", 1)[1].rsplit(" > ", 1)[0].strip("'"))["resumed"],
                         True)

    def test_otherwise_a_new_session(self):
        for policy, why in (("last", "no previous session"), ("none", "new session"), (None, "fresh")):
            rec = self.run_open(FakeAgent(), policy)
            self.assertFalse(rec["resumed"], policy)
            self.assertIn(why, rec["why"])
            self.assertEqual(rec["policy"], policy or "fresh")
        rec = self.run_open(FakeAgent(fail=True), "last")                      # a failed probe: a new session
        self.assertFalse(rec["resumed"])
        self.assertIn("probe failed", rec["why"])


def run_minish(url, work, instruction, *extra_args, session=None):
    (Path(work) / "instruction.md").write_text(instruction)
    env = dict(os.environ, MINISH_URL=url, MINISH_MODEL="openai/gpt-6-luna", MINISH_LOG=str(Path(work) / "t.txt"),
               MINISH_CWD=str(Path(work) / "out"), MINISH_BACKOFF_S="0.05", MINISH_RETRIES="1",
               MINISH_SESSION=session or "", PYTHONPATH=str(REPO))
    return subprocess.run([sys.executable, str(AGENT), "--instruction-file", str(Path(work) / "instruction.md"),
                           *extra_args], env=env, capture_output=True, text=True, timeout=60)


class MinishSession(unittest.TestCase):
    def test_the_session_file_and_resume(self):
        call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "bash",
                "arguments": json.dumps({"command": "echo match-one > notes.txt"})}
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"}
        done = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "deployed"}]}
        seen_resume = {}

        def resumed(body):
            seen_resume["input"] = body["input"]
            return 200, sse(completed([done]))
        fake = FakeResponses([(200, sse(completed([reasoning, call]))), (200, sse(completed([done]))), resumed])
        try:
            with tempfile.TemporaryDirectory() as work:
                sess = str(Path(work) / "state" / "session.json")
                p = run_minish(fake.url, work, "MATCH ONE: play.", session=sess)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                saved = json.loads(Path(sess).read_text())
                self.assertEqual(saved["format"], "minish-session/1")
                self.assertEqual(len(saved["steps"]), 2)
                p = run_minish(fake.url, work, "MATCH TWO: play again.", "--resume", session=sess)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                items = seen_resume["input"]
                texts = [c.get("text") for it in items if it.get("type") == "message"
                         for c in it.get("content") or []]
                self.assertEqual(texts[0], "MATCH ONE: play.")             # the line's first instruction stays
                self.assertEqual(texts[-1], "MATCH TWO: play again.")      # this match's comes last
                self.assertTrue(any(it.get("type") == "function_call_output" and it.get("call_id") == "call_1"
                                    for it in items))                     # the earlier tool call and its output
                self.assertFalse([it for it in items if it.get("type") == "reasoning"])   # encrypted items dropped
                start = [json.loads(x) for x in (Path(work) / "t.txt").read_text().splitlines()
                         if json.loads(x).get("event") == "start"]
                self.assertEqual([s["resumed"] for s in start], [False, True])
        finally:
            fake.close()

    def test_resume_without_a_session_file_starts_new(self):
        done = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}
        fake = FakeResponses([(200, sse(completed([done])))])
        try:
            with tempfile.TemporaryDirectory() as work:
                p = run_minish(fake.url, work, "HELLO", "--resume", session=str(Path(work) / "none.json"))
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertEqual(len(fake.seen[0]["body"]["input"]), 1)
        finally:
            fake.close()


class Adapters(unittest.TestCase):
    """Under the Harbor fork's interpreter only (the adapters are Harbor classes)."""

    def setUp(self):
        import importlib.util  # noqa: PLC0415
        if importlib.util.find_spec("harbor") is None:
            self.skipTest("harbor is not importable here (run under the pinned fork's python)")

    def test_policy_kwarg_and_claude_memory(self):
        import logging  # noqa: PLC0415
        sys.path.insert(0, str(REPO))
        from players.harnesses.claude_think import ClaudeThink  # noqa: PLC0415
        from players.harnesses.codex_openrouter import CodexOpenRouter  # noqa: PLC0415
        from players.harnesses.minish import Minish  # noqa: PLC0415
        log = logging.getLogger("t")
        with tempfile.TemporaryDirectory() as d:
            for resume, memory_off in ((None, True), ("last", False), ("none", False)):
                kw = {"resume": resume} if resume else {}
                a = ClaudeThink(logs_dir=Path(d), model_name="anthropic/claude-opus-5-5", logger=log,
                                think_proxy_url="http://sim:18090/v1", version="2.1.284", **kw)
                self.assertEqual(a._policy, resume)
                env = a._resolve_auth_env()
                self.assertEqual("CLAUDE_CODE_DISABLE_AUTO_MEMORY" in env, memory_off, resume)
            c = CodexOpenRouter(logs_dir=Path(d), model_name="openrouter/openai/gpt-6-luna", logger=log,
                                think_proxy_url="http://sim:18090/v1", version="0.158.0", resume="last")
            self.assertEqual(c._policy, "last")
            m = Minish(logs_dir=Path(d), model_name="openrouter/openai/gpt-6-luna", logger=log,
                       think_proxy_url="http://sim:18090/v1", resume="none")
            self.assertEqual(m._policy, "none")


if __name__ == "__main__":
    unittest.main(verbosity=1)
