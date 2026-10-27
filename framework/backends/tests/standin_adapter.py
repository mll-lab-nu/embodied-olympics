"""A stand-in seat adapter for the seat driver's tests (no Harbor, no container): it records what it was asked to do
in its logs_dir and behaves as its kwargs say (setup_s / fail_setup / fail_run)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path


class StandIn:
    def __init__(self, logs_dir, model_name=None, logger=None, setup_s=0, fail_setup=False, fail_run=False, **kw):
        self.logs_dir = Path(logs_dir)
        self.model_name, self.kw = model_name, kw
        self.setup_s, self.fail_setup, self.fail_run = float(setup_s), bool(fail_setup), bool(fail_run)
        self.session_id = None
        self.extra_env = {"STANDIN_FLAG": "1"} if kw.get("with_env") else {}

    def to_agent_info(self) -> dict:
        return {"name": "stand-in", "version": "0.1", "model": self.model_name}

    async def setup(self, environment) -> None:
        if self.setup_s:
            await asyncio.sleep(self.setup_s)
        if self.fail_setup:
            raise RuntimeError("install failed (stand-in)")
        (self.logs_dir / "setup.json").write_text(json.dumps({"container": environment.container,
                                                               "user": environment.default_user, "kw": self.kw,
                                                               "holds_seat": environment.holds_seat,
                                                               "env": environment._merge_env({})}))

    async def run(self, instruction, environment, context) -> None:
        (self.logs_dir / "run.txt").write_text(instruction)
        if self.fail_run:
            raise RuntimeError("the harness exited with 3 (stand-in)")


class ToolKillingStandIn(StandIn):
    """A seat adapter whose harness (tool_killing_harness.py, run in the seat through the environment) starts the
    agent's commands (kwargs tools: a JSON list) and stops every process group it started when it exits."""

    async def run(self, instruction, environment, context) -> None:
        import shlex  # noqa: PLC0415
        work = self.kw["work"]
        await environment.exec(f"mkdir -p {shlex.quote(work)}", timeout_sec=60)
        await environment.upload_file(Path(__file__).with_name("tool_killing_harness.py"), f"{work}/harness.py")
        cmds = " ".join(shlex.quote(c) for c in json.loads(self.kw["tools"]))
        r = await environment.exec(f"python3 {shlex.quote(work)}/harness.py {cmds}", timeout_sec=120)
        (self.logs_dir / "harness.txt").write_text(str(getattr(r, "stdout", "") or ""))
        if getattr(r, "return_code", 0) != 0:
            raise RuntimeError(f"the harness exited with {r.return_code} (stand-in)")
