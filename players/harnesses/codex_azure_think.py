"""Codex using the trusted simulator's Azure Responses metering proxy.

The Azure key stays in the simulator sidecar. There is no provider fallback.
"""
from __future__ import annotations

import os
import re
from typing import Any

from harbor.agents.installed.codex import Codex
from harbor.agents.model_connection import ModelConnectionSpec, ResolvedModelConnection

try:                                       # the guard against hung model requests (model_guard.py)
    from .model_guard import GuardedModelRequests, codex_stream_settings
    from .persistence import CODEX_MERGE, CODEX_SESSION, open_session, pop_policy
    from .seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
    from .wake import pop_kwargs as pop_wake
except ImportError:                        # loaded outside the package
    from model_guard import GuardedModelRequests, codex_stream_settings
    from persistence import CODEX_MERGE, CODEX_SESSION, open_session, pop_policy
    from seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
    from wake import pop_kwargs as pop_wake


class CodexAzureThink(GuardedModelRequests, Codex):
    # how a session ended (session_end.py; the preparation wake, Chi 11-05): `codex exec --json`, tee'd per run
    END_STREAM = ("/logs/agent/codex.txt", "codex", False)

    MODEL_CONNECTION = ModelConnectionSpec(default_provider="azure")

    def __init__(self, *args, **kwargs):
        self._carry = carry_kwargs(kwargs)        # the persistent format's kwargs (HarborBackend)
        self._wake = pop_wake(kwargs)             # the re-wake settings (wake.py; the TaskSpec's review.wake)
        self._policy = pop_policy(kwargs)         # persistent: the Entry's resume policy (none | last); None: fresh
        kwargs["web_search"] = "disabled"         # anti-cheat: no provider-run web search in any mode
        super().__init__(*args, **kwargs)

    def _think_url(self) -> str:
        url = os.environ.get("RCB_THINK_PROXY_URL", "").strip()
        if not url:
            raise ValueError("RCB_THINK_PROXY_URL is required for metered Azure Codex")
        if os.environ.get("THINK_OPENAI_ROUTE", "").strip().lower() not in ("azure", "azure_sol"):
            raise ValueError("THINK_OPENAI_ROUTE must be azure or azure_sol; no fallback is allowed")
        return url

    @property
    def model_connection(self) -> ResolvedModelConnection:
        # Never resolve or transfer the real Azure credential into the agent.
        return ResolvedModelConnection(
            provider="azure", api_key="rcb-think-proxy-placeholder",
            base_url=self._think_url(), configured_base_url=self._think_url(),
        )

    def _resolve_auth_json_path(self):
        return None

    def _build_effective_config(self, openai_base_url=None) -> dict[str, Any]:
        config = super()._build_effective_config()
        config.setdefault("features", {})["cli_daybreak"] = False   # Codex 0.163+: Daybreak stays off
        config.pop("openai_base_url", None)
        config["model_provider"] = "azure"
        config["web_search"] = "disabled"
        config["model_providers"] = {
            "azure": {
                "name": "Azure (simulator meter)",
                "base_url": self.guarded(self._think_url()),
                "env_key": "OPENAI_API_KEY",
                "wire_api": "responses",
                "supports_websockets": False,
                **codex_stream_settings(),        # a stalled stream is cut at 150 s, not Codex's 300 s (model_guard.py)
            }
        }
        return config

    async def setup(self, environment) -> None:
        await carry_in(self, environment, self._carry)   # the carry-in snapshot, before the install
        await super().setup(environment)

    async def _rerun(self, prompt, environment, context) -> None:
        """The re-wake (wake.py): the harness again on its own session (Harbor: `exec resume --last`)."""
        self._resume = True
        try:
            await super().run(prompt, environment, context)
        finally:
            self._resume = False

    async def run(self, instruction, environment, context) -> None:
        if not re.fullmatch(r"azure/[A-Za-z0-9_.-]+", str(self.model_name or "")):
            raise ValueError("Expected azure/<deployment-name>")
        await self.start_model_guard(environment, self._think_url())
        opened = await open_session(self, environment, self._policy, CODEX_SESSION, prepare=CODEX_MERGE)
        self._resume = bool(opened["resumed"])              # Harbor's Codex runs `exec resume --last`
        try:
            await open_seat_session(self, environment)      # core 0.3.0: the start barrier, before the harness
            await run_seat(self, environment, super().run(instruction, environment, context),   # harness exit = event
                           rerun=lambda prompt: self._rerun(prompt, environment, context))   # re-wake
        finally:
            self._resume = False
