"""Claude Code (Harbor's claude-code agent) for interactive-mode tasks.

With `RCB_THINK_PROXY_URL` set (e.g. http://sim:18090), Claude Code talks to the task sidecar's
scripts/interactive/think_proxy.py instead of api.anthropic.com. The proxy holds the real subscription token
(the sidecar's CLAUDE_CODE_OAUTH_TOKEN, passed by docker compose) and meters every response's tokens for the
game clock; the agent container receives only a placeholder token, so it cannot reach the model around the meter.
Without the variable this behaves exactly like Harbor's claude-code agent.

    RCB_THINK_PROXY_URL=http://sim:18090 harbor run -p tasks/<task> \\
        -a harbor_agents.claude_think:ClaudeThink -m anthropic/claude-opus-5-5 --env-file .env -k 1 -n 1
"""
from __future__ import annotations

import os

from harbor.agents.installed.claude_code import ClaudeCode

PLACEHOLDER_TOKEN = "sk-ant-oat01-rcb-think-proxy-placeholder-000000000000000000000000000000000000000000000000000"


def _think_url(override: str | None = None) -> str | None:
    url = (override or os.environ.get("RCB_THINK_PROXY_URL") or "").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]                 # Claude Code appends /v1/messages itself
    return url or None


def with_web_tools_off(disallowed: str | None) -> str:
    """The --disallowedTools list with WebSearch and WebFetch added (kept once)."""
    names = [t.strip() for t in str(disallowed or "").replace(" ", ",").split(",") if t.strip()]
    return ",".join(names + [t for t in ("WebSearch", "WebFetch") if t not in names])


class ClaudeThink(ClaudeCode):
    def __init__(self, *args, think_proxy_url: str | None = None, direct_native: bool | str = False, **kwargs):
        # think_proxy_url: this agent's metering proxy (a multi-seat task gives every seat its own);
        # default: RCB_THINK_PROXY_URL.
        # direct_native: direct (no-code) play, harbor_agents/direct_native.py: only the `game` MCP tool
        self._think_proxy_url = think_proxy_url
        self._direct_native = str(direct_native).lower() in ("1", "true", "yes")
        if self._direct_native:
            from players.harnesses import direct_native as DN
            kwargs.update(permission_mode="dontAsk", allowed_tools=DN.CLAUDE_ALLOWED, disallowed_tools=DN.CLAUDE_DISALLOWED)
        else:                                     # program play too: no provider-run web tools (anti-cheat G4)
            kwargs["disallowed_tools"] = with_web_tools_off(kwargs.get("disallowed_tools"))
        super().__init__(*args, **kwargs)
        if self._direct_native:
            from harbor.models.task.config import MCPServerConfig
            self.mcp_servers = [s for s in self.mcp_servers if s.name != DN.GAME_MCP["name"]] + [
                MCPServerConfig(transport="stdio", **DN.GAME_MCP)]

    def _resolve_auth_env(self) -> dict[str, str]:
        env = super()._resolve_auth_env()
        url = _think_url(self._think_proxy_url)
        if not url:
            return env
        env.pop("ANTHROPIC_API_KEY", None)
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
        env["CLAUDE_CODE_OAUTH_TOKEN"] = PLACEHOLDER_TOKEN
        env["ANTHROPIC_BASE_URL"] = url
        return env
