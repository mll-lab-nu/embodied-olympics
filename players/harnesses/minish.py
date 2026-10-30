"""minish: the minimal shell agent as a Harbor installed agent (FWTEST2 test harness; fw_pattern_1020.md §4 acceptance 2,
fwspec example A `luna-minish@v1`). Players luna-minish and astra-minish (players/players.toml), harness "minish"
(players/adapters.toml). Test branch only.

install  uploads minish_agent.py (standard library only) to /installed-agent/minish and links the seat's python3 there
         as bin/minish: started through that link, the agent's argv[0] is .../minish, the shell marker the adapter
         declares, so the commands it runs count as the agent's own shell (core/client.py), as for Claude Code / Codex.
run      as every adapter: the model guard in front of the seat's metering proxy (model_guard.py), the seat session
         (start barrier), then the harness under run_seat (its exit is only an event; the seat stays until the match is
         over). The agent talks to <think_proxy_url>/responses (OpenAI Responses API, streamed) with a placeholder
         bearer: no credential ever enters the seat; the proxy holds it, routes it (openrouter / azure, the seat's
         THINK_OPENAI_ROUTE) and locks the model (THINK_MODEL).

    tools/olympiad/run_single.sh --task tabletennis-match-wallclock-program-standard --agent luna-minish --level 1
    LUNA_ROUTE=azure tools/olympiad/run_single.sh ... --agent luna-minish      # Luna on the Azure deployments
"""
from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template

try:                                       # the guard against hung model requests (model_guard.py)
    from .model_guard import GuardedModelRequests
    from .persistence import MINISH_SESSION, MINISH_SESSION_FILE, MINISH_STATE, open_session, pop_policy
    from .seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
except ImportError:                        # loaded outside the package
    from model_guard import GuardedModelRequests
    from persistence import MINISH_SESSION, MINISH_SESSION_FILE, MINISH_STATE, open_session, pop_policy
    from seat_session import carry_in, carry_kwargs, open_seat_session, run_seat

INSTALL_DIR = "/installed-agent/minish"
AGENT_FILE = Path(__file__).with_name("minish_agent.py")
TRANSCRIPT = "/logs/agent/minish.txt"
PLACEHOLDER_KEY = "rcb-think-proxy-placeholder"
VERSION = "1"


def think_url(override: str | None = None) -> str:
    """The seat's metering proxy as an OpenAI base URL (.../v1): the seat's think_proxy_url, else RCB_THINK_PROXY_URL."""
    url = (override or os.environ.get("RCB_THINK_PROXY_URL") or "").strip().rstrip("/")
    if not url:
        raise ValueError("minish needs its seat's think_proxy_url or RCB_THINK_PROXY_URL (the metering proxy)")
    return url if url.endswith("/v1") else url + "/v1"


def wire_model(model_name: str | None) -> str:
    """The model name the agent sends: Harbor's 'openrouter/' prefix dropped ('openrouter/openai/gpt-6-luna' ->
    'openai/gpt-6-luna', which OpenRouter takes; the Azure route keeps only the last part itself)."""
    name = str(model_name or "")
    if not name:
        raise ValueError("minish needs a model (players.toml model)")
    return name.split("/", 1)[1] if name.startswith("openrouter/") else name


def agent_env(url: str, model_name: str | None, effort: str | None) -> dict:
    """The agent's environment: where to reach the model and how; never a credential."""
    return {"MINISH_URL": url, "MINISH_MODEL": wire_model(model_name), "MINISH_KEY": PLACEHOLDER_KEY,
            "MINISH_EFFORT": "" if effort is None else str(effort), "MINISH_LOG": TRANSCRIPT,
            "MINISH_SESSION": MINISH_SESSION_FILE}


def run_command(resume: bool = False) -> str:
    """The harness command; `resume`: continue the session file's conversation (the resume policy `last`)."""
    return (f"mkdir -p /logs/agent {MINISH_STATE} && {INSTALL_DIR}/bin/minish {INSTALL_DIR}/minish_agent.py "
            f"--instruction-file {INSTALL_DIR}/instruction.md{' --resume' if resume else ''} 2>&1 | "
            "tee -a /logs/agent/minish.log")


class Minish(GuardedModelRequests, BaseInstalledAgent):
    """A model and one `bash` tool in a loop; see minish_agent.py."""

    def __init__(self, *args, think_proxy_url: str | None = None, reasoning_effort: str | None = "medium", **kwargs):
        kwargs.pop("wake", None)                  # the re-wake settings: not used by this seat
        self._carry = carry_kwargs(kwargs)             # the persistent format's kwargs (HarborBackend)
        self._policy = pop_policy(kwargs)              # persistent: the Entry's resume policy (none | last)
        self._think_proxy_url = think_proxy_url        # this seat's metering proxy (task.toml [[seats]] agent_kwargs)
        self._effort = reasoning_effort
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "minish"

    def version(self) -> str | None:
        v = self._version or VERSION              # Harbor parses --seat-kwarg version=1 as the int 1; AgentInfo
        return None if v is None else str(v)      # takes a string only (FWTEST2 row 8 failed at setup, 10-20)

    def get_version_command(self) -> str | None:
        return f"{INSTALL_DIR}/bin/minish {INSTALL_DIR}/minish_agent.py --version"

    def parse_version(self, stdout: str) -> str:
        return stdout.strip().removeprefix("minish").strip() or VERSION

    async def install(self, environment) -> None:
        await self.exec_as_root(environment, command=f"mkdir -p {INSTALL_DIR}/bin")
        await environment.upload_file(AGENT_FILE, f"{INSTALL_DIR}/minish_agent.py")
        await self.exec_as_root(environment, command=(
            'py=$(command -v python3) || { echo "minish needs python3 in the seat" >&2; exit 1; }; '
            f'ln -sfn "$py" {INSTALL_DIR}/bin/minish && chmod 755 {INSTALL_DIR} {INSTALL_DIR}/bin && '
            f"chmod 644 {INSTALL_DIR}/minish_agent.py && {INSTALL_DIR}/bin/minish {INSTALL_DIR}/minish_agent.py --version"))

    def populate_context_post_run(self, context) -> None:
        """Token totals from the transcript's stop line (the metering proxy keeps the authoritative counts)."""
        path = self.logs_dir / Path(TRANSCRIPT).name
        try:
            lines = path.read_text().splitlines()
        except OSError:
            return
        for line in reversed(lines):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("event") == "stop":
                context.n_input_tokens = rec.get("input_tokens")
                context.n_cache_tokens = rec.get("cached_tokens")
                context.n_output_tokens = rec.get("output_tokens")
                return

    async def setup(self, environment) -> None:
        await carry_in(self, environment, self._carry)   # the carry-in snapshot, before the install (HarborBackend)
        await super().setup(environment)

    async def _harness(self, environment, env: dict, resume: bool = False) -> None:
        await self.exec_as_agent(environment, command=run_command(resume), env=env)

    @with_prompt_template
    async def run(self, instruction, environment, context) -> None:
        url = think_url(self._think_proxy_url)
        local = self.logs_dir / "minish_instruction.md"     # the instruction as a file: no quoting or size limits
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(instruction)
        await environment.upload_file(local, f"{INSTALL_DIR}/instruction.md")
        await self.exec_as_root(environment, command=f"chmod 644 {shlex.quote(INSTALL_DIR + '/instruction.md')}")
        await self.start_model_guard(environment, url)
        env = agent_env(self.guarded(url), self.model_name, self._effort)
        opened = await open_session(self, environment, self._policy, MINISH_SESSION)   # persistent: resume or not
        await open_seat_session(self, environment)           # the start barrier, before the harness
        await run_seat(self, environment, self._harness(environment, env, bool(opened["resumed"])))   # exit: event
