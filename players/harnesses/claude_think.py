"""Claude Code (Harbor's claude-code agent) for interactive-mode tasks.

With `RCB_THINK_PROXY_URL` set (e.g. http://sim:18090), Claude Code talks to the task sidecar's
scripts/interactive/think_proxy.py instead of api.anthropic.com. The proxy holds the real subscription token
(the sidecar's CLAUDE_CODE_OAUTH_TOKEN, passed by docker compose) and meters every response's tokens for the
game clock; the agent container receives only a placeholder token, so it cannot reach the model around the meter.
Without the variable this behaves exactly like Harbor's claude-code agent.

    RCB_THINK_PROXY_URL=http://sim:18090 harbor run -p tasks/<task> \\
        -a players.harnesses.claude_think:ClaudeThink -m anthropic/claude-opus-5-5 --env-file .env -k 1 -n 1
"""
from __future__ import annotations

import os

from harbor.agents.installed.claude_code import ClaudeCode

try:                                       # the guard against hung model requests (model_guard.py)
    from .model_guard import GuardedModelRequests
    from .persistence import CLAUDE_SESSION, open_session, pop_policy
    from .seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
    from .wake import pop_kwargs as pop_wake
except ImportError:                        # loaded outside the package
    from model_guard import GuardedModelRequests
    from persistence import CLAUDE_SESSION, open_session, pop_policy
    from seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
    from wake import pop_kwargs as pop_wake

PLACEHOLDER_TOKEN = "sk-ant-oat01-rcb-think-proxy-placeholder-000000000000000000000000000000000000000000000000000"  # public-clean: allow (fake test value)
PLACEHOLDER_API_KEY = "rcb-think-proxy-placeholder-not-a-key"     # gateway_auth = "api_key" (not a credential)


def _think_url(override: str | None = None) -> str | None:
    url = (override or os.environ.get("RCB_THINK_PROXY_URL") or "").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]                 # Claude Code appends /v1/messages itself
    return url or None


def with_web_tools_off(disallowed: str | None) -> str:
    """The --disallowedTools list with WebSearch and WebFetch added (kept once)."""
    names = [t.strip() for t in str(disallowed or "").replace(" ", ",").split(",") if t.strip()]
    return ",".join(names + [t for t in ("WebSearch", "WebFetch") if t not in names])


class ClaudeThink(GuardedModelRequests, ClaudeCode):
    # how a session ended (session_end.py; the preparation wake, Chi 11-05): Harbor tees the stream-json here, per run
    END_STREAM = ("/logs/agent/claude-code.txt", "claude-code", False)

    def __init__(self, *args, think_proxy_url: str | None = None, **kwargs):
        self._carry = carry_kwargs(kwargs)        # the persistent format's kwargs (HarborBackend)
        self._wake = pop_wake(kwargs)             # the re-wake settings (wake.py; the TaskSpec's review.wake)
        self._policy = pop_policy(kwargs)         # persistent: the Entry's resume policy (none | last); None: fresh
        # think_proxy_url: this agent's metering proxy (a multi-seat task gives every seat its own);
        # default: RCB_THINK_PROXY_URL. (direct_native, the no-code configuration of direct play, is on branch
        # archive/direct-play.)
        self._think_proxy_url = think_proxy_url
        # gateway_auth: how the seat's Claude Code authenticates to its proxy (a placeholder either way; the proxy
        # holds the real credential). "oauth" (default): a Claude subscription token, as the Anthropic route expects;
        # "api_key": ANTHROPIC_AUTH_TOKEN (Bearer), Claude Code's API-key mode, for a non-Anthropic Messages backend
        # behind a vendor route (the self-hosted models, SELFHOST 11-05): no subscription flags, no claude.ai calls
        self._gateway_auth = str(kwargs.pop("gateway_auth", "") or "oauth").strip().lower()
        if self._gateway_auth not in ("oauth", "api_key"):
            raise ValueError(f"gateway_auth must be oauth or api_key, got {self._gateway_auth!r}")
        # context_window / auto_compact_window (SELFHOST 11-05): Claude Code 2.1.318 assumes a 200k window for a model
        # its catalog does not know (effective window 180k, compaction at ~167k) and caps CLAUDE_CODE_AUTO_COMPACT_WINDOW
        # by that window, so a non-Anthropic model needs both: CLAUDE_CODE_MAX_CONTEXT_TOKENS (its real window) and
        # CLAUDE_CODE_AUTO_COMPACT_WINDOW (the effective window is that minus 20k output reserve; compaction starts
        # 13k below it). Measured against a fake upstream: 1048576 + 700000 -> effectiveWindow 680000, compaction at
        # 667000 reported tokens (660k: warn only; 600k: ok)
        self._context_window = int(kwargs.pop("context_window", 0) or 0) or None
        self._auto_compact_window = int(kwargs.pop("auto_compact_window", 0) or 0) or None
        kwargs["disallowed_tools"] = with_web_tools_off(kwargs.get("disallowed_tools"))   # no provider-run web tools (anti-cheat G4)
        super().__init__(*args, **kwargs)

    def _resolve_auth_env(self) -> dict[str, str]:
        env = super()._resolve_auth_env()
        if self._policy is None:                        # a fresh match: no auto memory (10-19: a session directory
            env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"  # reused across trials would be a cross-trial channel); a
            #                                             persistent line carries its memory (fw 3.7), so it stays on
        if self._context_window:
            env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(self._context_window)
        if self._auto_compact_window:
            env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(self._auto_compact_window)
        url = _think_url(self._think_proxy_url)
        if not url:
            return env
        env.pop("ANTHROPIC_API_KEY", None)
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
        if self._gateway_auth == "api_key":
            env.pop("CLAUDE_CODE_OAUTH_TOKEN", None)
            env["ANTHROPIC_AUTH_TOKEN"] = PLACEHOLDER_API_KEY
        else:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = PLACEHOLDER_TOKEN
        env["ANTHROPIC_BASE_URL"] = self.guarded(url)
        return env

    async def setup(self, environment) -> None:
        await carry_in(self, environment, self._carry)   # the carry-in snapshot, before the install
        await super().setup(environment)

    async def _rerun(self, prompt, environment, context) -> None:
        """The re-wake (wake.py): the harness again on its own session (Harbor: --continue)."""
        self._resume = True
        try:
            await super().run(prompt, environment, context)
        finally:
            self._resume = False

    async def run(self, instruction, environment, context) -> None:
        await self.start_model_guard(environment, _think_url(self._think_proxy_url))
        opened = await open_session(self, environment, self._policy, CLAUDE_SESSION)   # persistent: resume or not
        self._resume = bool(opened["resumed"])              # Harbor's Claude Code adds --continue
        try:
            await open_seat_session(self, environment)      # core 0.3.0: the start barrier, before the harness
            await run_seat(self, environment, super().run(instruction, environment, context),   # harness exit = event
                           rerun=lambda prompt: self._rerun(prompt, environment, context))   # re-wake
        finally:
            self._resume = False
