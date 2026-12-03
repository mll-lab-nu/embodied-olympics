"""Tests of the persistent format inside the seat adapters: the resume policy kwarg, the decision and record of how a
match opens (persistence.py), and (under the Harbor fork's interpreter) that the adapters take the kwarg and keep Claude Code's memory on in a persistent match only. No model call, no container.

    python3 players/harnesses/test_persistence.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import persistence as ps  # noqa: E402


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
        from players.harnesses.codex_chatgpt_think import CodexChatGPTThink  # noqa: PLC0415
        log = logging.getLogger("t")
        with tempfile.TemporaryDirectory() as d:
            for resume, memory_off in ((None, True), ("last", False), ("none", False)):
                kw = {"resume": resume} if resume else {}
                a = ClaudeThink(logs_dir=Path(d), model_name="anthropic/claude-opus-5-5", logger=log,
                                think_proxy_url="http://sim:18090/v1", version="2.1.284", **kw)
                self.assertEqual(a._policy, resume)
                env = a._resolve_auth_env()
                self.assertEqual("CLAUDE_CODE_DISABLE_AUTO_MEMORY" in env, memory_off, resume)
            for resume in ("last", "none"):
                c = CodexChatGPTThink(logs_dir=Path(d), model_name="openai/gpt-6-astra", logger=log,
                                      think_proxy_url="http://sim:18090/v1", version="0.166.0", resume=resume)
                self.assertEqual(c._policy, resume)


if __name__ == "__main__":
    unittest.main(verbosity=1)
