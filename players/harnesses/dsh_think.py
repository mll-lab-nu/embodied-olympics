"""DeepSeek Harness (DSH; DeepSeek, github.com/deepseek-ai/deepseek-harness, npm @deepseek-ai/dsh, developer preview) in
a seat: player `deepseek`. Harbor has no DSH agent, so this adapter is a whole Harbor installed agent.

  install   Node 22 (nvm, as Harbor's Node agents) and `npm install -g @deepseek-ai/dsh@<version>` (pinned; npm checks
            the registry's sha512 integrity of every package); skipped when `dsh --version` already gives the pinned
            version (an apptainer seat: the installed seat image holds it, and the match seat has no network)
  run       `dsh --patch <seat overlay> --profile headless --json [--session-id <id>] <task>`: one task, run to the end,
            JSON events on stdout (tee'd to /logs/agent/dsh.jsonl), the answer in the closing `final` event
  model     DEEPSEEK_BASE_URL=<proxy> (Anthropic Messages: the CLI appends /v1/messages), DEEPSEEK_API_KEY=<placeholder>;
            the proxy's route `deepseek` adds DEEPSEEK_API_KEY and forwards to https://api.deepseek.com/anthropic
  effort    deepseek-flash (DeepSeek-V4.1-Flash-1017) has off | low | high | max, no medium: `high` (its default)
  web       the seat overlay disables the web rows of dsh-base (tool-web, web, web-search-deepseek, web-deepseek-api,
            web-fetch-http): no web_search / web_fetch tool reaches the model; DSH_TELEMETRY_DISABLED=1
  sessions  DSH_HOME=/logs/agent/dsh-home (sessions, the transcript, collected with the seat's logs); the session id of
            the first run is kept in $HOME/.dsh-seat-session, and a resume adopts it (`--session-id`, same cwd)
"""
from __future__ import annotations

import shlex
import uuid

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.installed.node_install import nvm_node_install_snippet
from harbor.agents.options import InstalledAgentOptions

try:
    from .native_think import PLACEHOLDER, SeatThink, bare
except ImportError:                        # loaded outside the package
    from native_think import PLACEHOLDER, SeatThink, bare

PACKAGE = "@deepseek-ai/dsh"
DSH_HOME = "/logs/agent/dsh-home"
OVERLAY = "/logs/agent/dsh-seat.patch.yml"
SESSION_FILE = "$HOME/.dsh-seat-session"
OUTPUT = "/logs/agent/dsh.jsonl"
PATH_SETUP = 'if [ -s "$HOME/.nvm/nvm.sh" ]; then . "$HOME/.nvm/nvm.sh"; fi; export PATH="$HOME/.local/bin:$PATH"; '
WEB_ROWS = ("tool-web", "web", "web-search-deepseek", "web-deepseek-api", "web-fetch-http")


def overlay_yaml(effort: str | None, model: str | None, context_window: int | None = None,
                 compact_at: int | None = None) -> str:
    """The seat's cordis patch over the headless profile: web rows off, the model's default effort and model, and
    (context_window / compact_at, the self-hosted entrant) the model's context window and where automatic compaction
    starts. DSH 0.2.1-rc.5 (@deepseek-ai/dsh-compaction-basic) compacts at floor(min(W x thresholdRatio, W - O - B))
    tokens (W the window, O the request's max_tokens 256000, B the headroom 65536); a model its catalog does not list
    (anything but deepseek-flash / deepseek-v4-pro) gets W = llm-deepseek defaultContextWindow (default 1,000,000, so
    the default trigger is 678,464). compact_at sets thresholdRatio = compact_at / W (it must stay below W - O - B)."""
    rows = [f"- id: {r}\n  disabled: true" for r in WEB_ROWS]
    cfg = []
    if effort:
        cfg.append(f"    reasoningEffort: {effort}")
    if context_window:
        cfg.append(f"    defaultContextWindow: {int(context_window)}")
    llm = "- id: llm-deepseek\n  config:\n" + "\n".join(cfg) if cfg else ""
    model_row = (f"- id: agent-default-model\n  config:\n    provider: deepseek-official\n    model: {model}"
                 if model else "")
    compact = ""
    if compact_at:
        w = int(context_window or 1_000_000)
        if not 0 < int(compact_at) <= w - 256_000 - 65_536:
            raise ValueError(f"compact_at {compact_at} must be in (0, {w - 256_000 - 65_536}] for a {w}-token window")
        compact = f"- id: compaction-basic\n  config:\n    thresholdRatio: {int(compact_at) / w!r}"
    return ("# players/harnesses/dsh_think.py: the seat overlay (no web tools; effort and model pinned)\n"
            + "\n".join(x for x in rows + [llm, model_row, compact] if x) + "\n")


class DshThink(SeatThink, BaseInstalledAgent):
    SESSION_PROBE = f"cat {SESSION_FILE} 2>/dev/null; true"
    END_STREAM = (OUTPUT, "dsh", True)            # how a session ended (session_end.py; the preparation wake)
    options_model = InstalledAgentOptions

    def __init__(self, *args, think_proxy_url: str | None = None, **kwargs):
        kwargs = self._seat_init(kwargs, think_proxy_url)
        self._default_model_row = bool(kwargs.pop("pin_default_model", False))
        # the model's real context window and the automatic-compaction point (overlay_yaml; self-hosted models)
        self._context_window = int(kwargs.pop("context_window", 0) or 0) or None
        self._compact_at = int(kwargs.pop("auto_compact_window", 0) or 0) or None
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "deepseek-harness"

    def get_version_command(self) -> str | None:
        return f"{PATH_SETUP}dsh --version"

    def parse_version(self, stdout: str) -> str:
        lines = [x.strip() for x in stdout.splitlines() if x.strip()]
        return lines[-1] if lines else ""

    def _has_pinned(self, stdout: str) -> bool:
        """`dsh --version` output names the pinned version (the last line, a leading `dsh` / `v` allowed)."""
        last = self.parse_version(stdout or "").split()
        return bool(self._version) and bool(last) and last[-1].lstrip("v") == self._version

    async def install(self, environment) -> None:
        # an installed seat image (apptainer_harness.installed_image) already holds Node (nvm) and DSH at the pinned
        # version in the seat user's home, and the match seat has no network: keep it (REH1106 11-05: the
        # re-install failed "curl: (6) Could not resolve host: raw.githubusercontent.com" under --backend apptainer)
        have = await self.exec_as_agent(environment, command=f"{PATH_SETUP}dsh --version 2>/dev/null || true")
        if self._has_pinned(str(getattr(have, "stdout", "") or "")):
            return
        await self.ensure_system_dependencies(environment, ("curl", "bash", "ca_certificates"))
        spec = f"{PACKAGE}@{self._version}" if self._version else f"{PACKAGE}@latest"
        await self.exec_as_agent(environment, command=(
            "set -euo pipefail\n" + nvm_node_install_snippet() + "\n"
            'mkdir -p "$HOME/.local"\n'
            f"npm install --global --prefix \"$HOME/.local\" {shlex.quote(spec)}\n"
            f"{PATH_SETUP}dsh --version"))

    def _command(self, instruction_var: str) -> str:
        session = (f'sid=$(cat {SESSION_FILE} 2>/dev/null); ' if self._resume else "sid=; ")
        return (f"{PATH_SETUP}cd /app 2>/dev/null || true; {session}"
                f'dsh --patch {OVERLAY} --profile headless --json ${{sid:+--session-id "$sid"}} '
                f'"${instruction_var}" </dev/null 2>/logs/agent/dsh.stderr.log | tee -a {OUTPUT}; rc=${{PIPESTATUS[0]}}; '
                # keep the session id for a resume (the opening `session` event of this run)
                f"python3 -c \"import json,sys\n"
                f"for l in open('{OUTPUT}'):\n"
                f"    try: e=json.loads(l)\n"
                f"    except ValueError: continue\n"
                f"    if e.get('type')=='session' and e.get('sessionId'): sid=e['sessionId']\n"
                f"print(sid)\" > /tmp/.dsh-sid 2>/dev/null && [ -s /tmp/.dsh-sid ] && cp /tmp/.dsh-sid {SESSION_FILE}; "
                "exit $rc")

    def _env(self, var: str, instruction: str) -> dict[str, str]:
        return {"DSH_HOME": DSH_HOME, "DSH_TELEMETRY_DISABLED": "1", "DEEPSEEK_API_KEY": PLACEHOLDER,
                "DEEPSEEK_BASE_URL": self.proxy(), "NO_COLOR": "1", var: instruction}

    @with_prompt_template
    async def _dsh(self, instruction, environment, context) -> None:
        overlay = overlay_yaml(self._effort, bare(self.model_name) if self._default_model_row else None,
                               self._context_window, self._compact_at)
        await self.exec_as_agent(environment, command=(
            f"mkdir -p {DSH_HOME} && printf %s {shlex.quote(overlay)} > {OVERLAY}"))
        var = f"RCB_DSH_TASK_{uuid.uuid4().hex[:8].upper()}"
        await self.exec_as_agent(environment, command=self._command(var), env=self._env(var, instruction))

    async def _run_harness(self, instruction, environment, context) -> None:
        await self._dsh(instruction, environment, context)
