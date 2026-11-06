"""Kimi Code CLI (Moonshot AI, github.com/MoonshotAI/kimi-code, npm @moonshot-ai/kimi-code) in a seat: player `kimi`.

Harbor's KimiCode installs the pinned npm version and runs `kimi --prompt ... --output-format stream-json` (`--continue`
on a resume). This adapter (native_think.py) keeps an installed harness and points it at the seat's metering proxy:
  install       skipped when `kimi --version` already gives the pinned version (an apptainer seat: the installed seat
                image holds it, and the match seat has no network); otherwise Harbor's install (nvm + npm, pinned)
  api_key       KIMI_MODEL_NAME / _BASE_URL=<proxy>/v1 / _API_KEY=<placeholder> / _PROVIDER_TYPE=kimi: OpenAI-compatible
                Chat Completions; the proxy's route `moonshot` adds the user's MOONSHOT_API_KEY
  subscription  the user's `kimi login` (a Kimi Code membership) copied into the seat (credentials/, owner-only);
                KIMI_CODE_BASE_URL=<proxy>/coding/v1: the proxy's route `kimi_code` forwards the seat's own bearer to
                api.kimi.com, and the token refresh tunnels to auth.kimi.com only (HTTPS_PROXY=<proxy>)
  effort        the model takes low | high | max (default max): `high` (KIMI_MODEL_THINKING_EFFORT); the proxy caps it too
  off           config.toml [tools] disabled = WebSearch, FetchURL, CronCreate, CronDelete, CronList (+ disabled_tools);
                KIMI_DISABLE_TELEMETRY, KIMI_CODE_NO_AUTO_UPDATE, KIMI_DISABLE_CRON
KIMI_CODE_HOME is $HOME/.kimi-code (its credentials never under /logs); after each run its sessions (the transcript,
agents/main/wire.jsonl) are copied to /logs/agent/kimi-sessions.
"""
from __future__ import annotations

import shlex

from harbor.agents.installed.kimi_code import KimiCode

try:
    from .native_think import PLACEHOLDER, SeatThink, bare, think_url
except ImportError:                        # loaded outside the package
    from native_think import PLACEHOLDER, SeatThink, bare, think_url

KIMI_HOME = "$HOME/.kimi-code"
PATH_SETUP = 'if [ -s "$HOME/.nvm/nvm.sh" ]; then . "$HOME/.nvm/nvm.sh"; fi; export PATH="$HOME/.local/bin:$PATH"; '
REQUIRED_OFF = ("WebSearch", "FetchURL", "CronCreate", "CronDelete", "CronList")


def config_toml(disabled: list[str], default_model: str | None = None) -> str:
    names = list(dict.fromkeys(list(REQUIRED_OFF) + list(disabled)))
    return ("# written by players/harnesses/kimi_think.py: no provider-run web tools, no scheduled wake-ups\n"
            + (f'default_model = "{default_model}"\n' if default_model else "")
            + "telemetry = false\n[tools]\ndisabled = [" + ", ".join(f'"{n}"' for n in names) + "]\n")


class KimiThink(SeatThink, KimiCode):
    SESSION_PROBE = "ls -t $HOME/.kimi-code/sessions/*/*/state.json 2>/dev/null | head -1; true"

    def __init__(self, *args, think_proxy_url: str | None = None, **kwargs):
        kwargs = self._seat_init(kwargs, think_proxy_url)
        super().__init__(*args, **kwargs)

    def _has_pinned(self, stdout: str) -> bool:
        """`kimi --version` output names the pinned version (the last word of the last line, a leading `v` allowed)."""
        lines = [x.strip() for x in str(stdout or "").splitlines() if x.strip()]
        last = lines[-1].split() if lines else []
        return bool(self._version) and bool(last) and last[-1].lstrip("v") == self._version

    async def install(self, environment) -> None:
        # an installed seat image (apptainer_harness.installed_image) already holds Node (nvm) and Kimi Code at the
        # pinned version in the seat user's home, and the match seat has no network: keep it (Harbor's install always
        # re-runs nvm + npm, which fails offline, as the DeepSeek Harness seats did)
        have = await self.exec_as_agent(environment, command=f"{PATH_SETUP}kimi --version 2>/dev/null || true")
        if self._has_pinned(str(getattr(have, "stdout", "") or "")):
            return
        await KimiCode.install(self, environment)

    def _runtime_env(self) -> dict[str, str]:
        env = {"KIMI_DISABLE_TELEMETRY": "true", "KIMI_CODE_NO_AUTO_UPDATE": "true", "KIMI_DISABLE_CRON": "1",
               "NO_COLOR": "true"}
        if self.login_in_seat:                    # the user's Kimi Code login, through the proxy
            origin = think_url(self._think_proxy_url)
            env.update({"KIMI_CODE_BASE_URL": f"{self.proxy()}/coding/v1", "HTTPS_PROXY": origin,
                        "https_proxy": origin, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        else:
            env.update({"KIMI_MODEL_NAME": bare(self.model_name), "KIMI_MODEL_PROVIDER_TYPE": "kimi",
                        "KIMI_MODEL_API_KEY": PLACEHOLDER, "KIMI_MODEL_BASE_URL": f"{self.proxy()}/v1",
                        "KIMI_MODEL_MAX_CONTEXT_SIZE": "1048576", "KIMI_MODEL_CAPABILITIES": "image_in,thinking"})
            if self._effort:
                env["KIMI_MODEL_THINKING_EFFORT"] = self._effort
        return env

    async def _run_harness(self, instruction, environment, context) -> None:
        model = f"kimi-code/{bare(self.model_name)}" if self.login_in_seat else None
        await self.exec_as_agent(environment, command=(
            f'export KIMI_CODE_HOME="{KIMI_HOME}"; mkdir -p "$KIMI_CODE_HOME" && printf %s '
            f'{shlex.quote(config_toml(self._disabled_tools, model))} > "$KIMI_CODE_HOME/config.toml"'))
        self._extra_env["KIMI_CODE_HOME"] = await self._home_path(environment)
        try:
            await KimiCode.run(self, instruction, environment, context)
        finally:
            try:
                await self.exec_as_agent(environment, command=(
                    'mkdir -p /logs/agent/kimi-sessions && cp -R "$HOME/.kimi-code/sessions/." '
                    "/logs/agent/kimi-sessions/ 2>/dev/null; true"))
            except Exception:  # noqa: BLE001
                pass

    async def _home_path(self, environment) -> str:
        r = await self.exec_as_agent(environment, command='printf %s "$HOME/.kimi-code"')
        return str(getattr(r, "stdout", "") or "").strip() or "/tmp/.kimi-code"
