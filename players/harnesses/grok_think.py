"""Grok Build (xAI, github.com/xai-org/grok-build, npm @xai-official/grok / x.ai/cli/install.sh) in a seat: player `grok`.

Harbor's GrokBuild installs the pinned version (`install.sh -s <version>`), writes ~/.grok/config.toml and runs
`grok --single ... --output-format streaming-json --always-approve` under its exit watchdog. This adapter
(native_think.py) points it at the seat's proxy with a placeholder key only:
  XAI_API_KEY=<placeholder>, GROK_XAI_API_BASE_URL=<proxy>/v1   Grok Build checks its key (GET /v1/api-key) and lists
                      models (GET /v1/models) at start; the proxy's route `xai` forwards those two and the model calls
                      (POST /v1/responses) with XAI_API_KEY, and nothing else
  [model.seat] in config.toml     the seat's model (grok-4.7) on the proxy, Responses API, effort `medium`
                      (grok-4.7: low | medium | high | xhigh, default high); the proxy caps the effort too
  --disable-web-search, disable_web_search = true, supports_backend_search = false, and --disallowed-tools for the
                      tools that would call xAI's own services (image/video generation, feedback upload) or wake the
                      session later (scheduler_*)
  [features] telemetry = false, [harness] disable_codebase_upload = true, --no-auto-update (Harbor's defaults)
Sessions: ~/.grok/sessions (copied to /logs/agent/sessions after each run, the transcript); a resume is `--continue`.
"""
from __future__ import annotations

from typing import Any

from harbor.agents.installed.grok_build import GrokBuild

try:
    from .native_think import PLACEHOLDER, SeatThink, bare
except ImportError:                        # loaded outside the package
    from native_think import PLACEHOLDER, SeatThink, bare

SEAT_MODEL = "seat"                        # the config.toml entry the CLI selects (-m seat)
REQUIRED_OFF = ("image_gen", "image_edit", "image_to_video", "reference_to_video", "send_feedback",
                "scheduler_create", "scheduler_delete", "scheduler_list")


class GrokThink(SeatThink, GrokBuild):
    SESSION_PROBE = "find $HOME/.grok/sessions -name chat_history.jsonl 2>/dev/null | head -1; true"

    def __init__(self, *args, think_proxy_url: str | None = None, **kwargs):
        kwargs = self._seat_init(kwargs, think_proxy_url)
        kwargs["disable_web_search"] = True
        super().__init__(*args, **kwargs)
        self._wire_model = bare(self.model_name)          # e.g. grok-4.7: what the proxy's model lock admits
        self._provider, self._model_slug = None, SEAT_MODEL

    def _build_config_toml(self) -> str:
        overlay: dict[str, Any] = {
            "disable_web_search": True,
            "models": {"default": SEAT_MODEL, "session_summary": SEAT_MODEL, "image_description": SEAT_MODEL,
                       "web_search": SEAT_MODEL},
            "model": {SEAT_MODEL: {"model": self._wire_model, "name": self._wire_model,
                                   "base_url": f"{self.proxy()}/v1", "env_key": "XAI_API_KEY",
                                   "api_backend": "responses", "supports_backend_search": False,
                                   **({"supports_reasoning_effort": True, "reasoning_effort": self._effort}
                                      if self._effort else {})}},
        }
        self.options.grok_config = self._deep_merge(dict(self.options.grok_config or {}), overlay)
        return super()._build_config_toml()

    def build_cli_flags(self) -> str:
        off = ",".join(dict.fromkeys(list(REQUIRED_OFF) + self._disabled_tools))
        return " ".join(x for x in (super().build_cli_flags(), "--disable-web-search", f"--disallowed-tools {off}") if x)

    def _build_run_script(self, escaped_instruction: str) -> str:
        script = super()._build_run_script(escaped_instruction)
        if self._resume:                                   # the previous session of this seat (or the carried one)
            script = script.replace(f"--session-id {self._session_id}", "--continue", 1)
        return script

    async def _run_harness(self, instruction, environment, context) -> None:
        # Harbor's run() reads the key and the base URL from the agent's env: placeholders and the proxy only
        self._extra_env.update({"XAI_API_KEY": PLACEHOLDER, "GROK_XAI_API_BASE_URL": f"{self.proxy()}/v1",
                                "GROK_DISABLE_AUTOUPDATER": "1", "GROK_WEB_FETCH": "0", "GROK_MEMORY": "0"})
        await GrokBuild.run(self, instruction, environment, context)
