"""ZCode (Z.ai, github.com/zai-org/ZCode, Apache-2.0) in a seat: player `glm-flash-sh`. ZCode's Agent CLI (`zcode`, the
terminal agent of the ZCode app) runs one prompt headless (apps/zcode-cli/docs/usage: 02-cli-reference, 13-automation).
Harbor has no ZCode agent, so this adapter is a whole Harbor installed agent.

  install   the official Linux x64 AppImage of the ZCode app at the pinned version (cdn-zcode.z.ai), its sha256
            checked, self-extracted (`--appimage-extract`, no FUSE); kept: resources/glm (the Agent CLI zcode.cjs the
            app runs, CLI 0.17.1 in app 3.17.2), resources/config (its built-in model catalog), resources/tools (rg,
            ugrep, bfs) and the licences, under $HOME/.zcode-app/<version>; Node 24.14.0 (nvm, as Harbor's Node agents;
            the CLI needs Node >= 24). Skipped when $HOME/.zcode-app/<version>/.installed and `zcode --version` are
            there (an apptainer seat: the installed seat image holds it, and the match seat has no network)
  run       `zcode --prompt <task> --cwd /app --mode yolo --disallowed-tools <...> --output-format=stream-json
            [--resume <sid>]`: one task, run to the end, NDJSON events on stdout (tee'd to /logs/agent/zcode.jsonl),
            the closing {"type": "result"} (sessionId, response, usage); exit code 1 on a failed turn
  model     $HOME/.zcode/v2/provider_config.json: one personal provider, api type anthropic-messages, baseUrl = the
            seat's proxy (the CLI appends /v1/messages), apiKey = the placeholder; the proxy's route (selfhost_glm) adds
            the real key. The model id keeps ZCode's own catalog rule for it (glm-5.3: efforts low | high | max,
            max output 128k)
  effort    defaultModelSelection.options.reasoningLevel = the player's effort (high): ZCode sends
            output_config.effort and thinking {"type": "enabled"} without a budget (the proxy's selfhost_glm route
            sends that as adaptive)
  context   ZCode compacts at window - min(max output, 21,000) - 13,000 tokens (core/compact/policy.ts; no switch):
            providerModelRules sets the model's window to auto_compact_window + 34,000, so compaction starts at
            auto_compact_window (700,000 of the server's 1,048,576; ZCode's catalog would say 1,000,000 -> 966,000)
  off       --disallowed-tools: the web tools, the scheduled / off-peak / channel tools (a session that ends is a seat
            that ends) and the interactive ones (no approval client headless); $HOME/.zcode/cli/config.json turns MCP,
            memory, skills, plugins and hooks off. No telemetry is sent without OTEL_* variables
  sessions  ZCode's own store under $HOME/.zcode (cli/db, cli/rollout): carried with $HOME; the session id of the first
            run is kept in $HOME/.zcode-seat-session, and a resume adopts it (--resume, same cwd); after each run the
            rollouts are copied to /logs/agent/zcode-rollout
"""
from __future__ import annotations

import json
import shlex
import uuid

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.installed.node_install import nvm_node_install_snippet
from harbor.agents.options import InstalledAgentOptions

try:
    from .native_think import PLACEHOLDER, SeatThink, bare
except ImportError:                        # loaded outside the package
    from native_think import PLACEHOLDER, SeatThink, bare

# the official AppImage of each pinned app version and its sha256 (the CLI inside: resources/glm/zcode.cjs)
APPIMAGE_URL = "https://cdn-zcode.z.ai/zcode/electron/releases/{v}/linux-x64/ZCode-{v}-linux-x64.AppImage"
APPIMAGE_SHA256 = {"3.17.2": "4a522d45727454188c56833275ae5b4d588ac3b2b87eedee5f7d98f8553a12e1"}
NODE_VERSION = "24.14.0"                   # the CLI's engines: node >= 24 (the repository's mise.toml: 24.14.0)
APP_ROOT = "$HOME/.zcode-app"
SESSION_FILE = "$HOME/.zcode-seat-session"
OUTPUT = "/logs/agent/zcode.jsonl"
ROLLOUT = "/logs/agent/zcode-rollout"
PROVIDER_ID = "eo-seat"
PATH_SETUP = 'if [ -s "$HOME/.nvm/nvm.sh" ]; then . "$HOME/.nvm/nvm.sh"; fi; export PATH="$HOME/.local/bin:$PATH"; '
# never in a seat: web access, tools that wake the session later or reach the vendor's services, and the interactive
# tools a headless run cannot answer (players.py REQUIRED_DISABLED["zcode"] holds the first group)
REQUIRED_OFF = ("WebSearch", "WebFetch", "CronCreate", "CronDelete", "CronList", "CronUpdate", "CronPauseSelf",
                "OffPeakCreate", "OffPeakList", "ReplyToChannel")
INTERACTIVE_OFF = ("AskUserQuestion", "EnterPlanMode", "ExitPlanMode")
COMPACT_RESERVE = 21_000 + 13_000          # ZCode's output reserve cap + its safety buffer (core/compact/policy.ts)
RUNTIME_CONFIG = {"features": {"mcp": False, "memory": False, "skill": False},
                  "memory": {"use": False}, "plugins": {"enabled": False}, "skills": {"enabled": False},
                  "hooks": {"enabled": False}}


def provider_config(proxy: str, model: str, effort: str | None, window: int | None) -> dict:
    """$HOME/.zcode/v2/provider_config.json: the seat's proxy as the one personal provider (the placeholder key)."""
    sel = {"providerId": PROVIDER_ID, "modelId": model}
    if effort:
        sel["options"] = {"reasoningLevel": effort}
    rules = ([{"providerId": PROVIDER_ID, "modelId": model, "config": {"properties": {"contextWindow": int(window)}}}]
             if window else [])
    return {"schemaVersion": 1, "config": {
        "providerConfigRules": {"providerRules": [{
            "providerId": PROVIDER_ID, "providerName": "seat proxy",
            "config": {"group": "standard-personal", "access": {"type": "api-key", "apiKey": PLACEHOLDER},
                       "api": {"type": "anthropic-messages", "baseUrl": proxy}, "personalModelIds": [model]}}]},
        "modelConfigRules": {"providerModelRules": rules, "manualProviderModelRules": []},
        "defaultModelSelection": sel}}


def compact_window(context_window: int | None, compact_at: int | None) -> int | None:
    """The window ZCode is told, so that it compacts at compact_at (None: its own catalog window)."""
    if not compact_at:
        return int(context_window) if context_window else None
    w = int(compact_at) + COMPACT_RESERVE
    if context_window and w > int(context_window):
        raise ValueError(f"auto_compact_window {compact_at} + {COMPACT_RESERVE} exceeds the {context_window}-token window")
    return w


class ZCodeThink(SeatThink, BaseInstalledAgent):
    SESSION_PROBE = f"cat {SESSION_FILE} 2>/dev/null; true"
    END_STREAM = (OUTPUT, "zcode", True)          # how a session ended (session_end.py; the preparation wake)
    options_model = InstalledAgentOptions

    def __init__(self, *args, think_proxy_url: str | None = None, **kwargs):
        kwargs = self._seat_init(kwargs, think_proxy_url)
        self._context_window = int(kwargs.pop("context_window", 0) or 0) or None
        self._compact_at = int(kwargs.pop("auto_compact_window", 0) or 0) or None
        self._appimage_url = str(kwargs.pop("appimage_url", "") or "").strip() or None   # a mirror of the same file
        super().__init__(*args, **kwargs)
        self._window = compact_window(self._context_window, self._compact_at)

    @staticmethod
    def name() -> str:
        return "zcode"

    @property
    def app_dir(self) -> str:
        return f"{APP_ROOT}/{self._version or 'unpinned'}"

    def get_version_command(self) -> str | None:
        return f"cat {self.app_dir}/.installed 2>/dev/null"

    def parse_version(self, stdout: str) -> str:
        lines = [x.strip() for x in str(stdout or "").splitlines() if x.strip()]
        return lines[-1] if lines else ""

    def _has_pinned(self, stdout: str) -> bool:
        """The install marker names the pinned app version and the CLI answers `--version`."""
        lines = [x.strip() for x in str(stdout or "").splitlines() if x.strip()]
        return bool(self._version) and len(lines) >= 2 and lines[0] == self._version and lines[-1][:1].isdigit()

    async def install(self, environment) -> None:
        have = await self.exec_as_agent(environment, command=(
            f"{PATH_SETUP}cat {self.app_dir}/.installed 2>/dev/null && zcode --version 2>/dev/null || true"))
        if self._has_pinned(str(getattr(have, "stdout", "") or "")):
            return
        sha = APPIMAGE_SHA256.get(self._version or "")
        if not sha:
            raise ValueError(f"zcode: no pinned AppImage sha256 for version {self._version!r} "
                             f"(known: {sorted(APPIMAGE_SHA256)})")
        await self.ensure_system_dependencies(environment, ("curl", "bash", "ca_certificates"))
        url = self._appimage_url or APPIMAGE_URL.format(v=self._version)
        d = self.app_dir
        await self.exec_as_agent(environment, command=(
            "set -euo pipefail\n" + nvm_node_install_snippet(NODE_VERSION) + "\n"
            f'd="{d}"; rm -rf "$d" && mkdir -p "$d" "$HOME/.local/bin" && cd "$d"\n'
            f"curl -fsSL --retry 3 -o z.AppImage {shlex.quote(url)}\n"
            f'echo "{sha}  z.AppImage" | sha256sum -c -\n'
            "chmod +x z.AppImage && ./z.AppImage --appimage-extract 'resources/*' >/dev/null\n"
            "mv squashfs-root/resources ./resources && rm -rf squashfs-root z.AppImage "
            "resources/app.asar resources/app.asar.unpacked\n"
            'node_bin="$(command -v node)"; export PATH="$HOME/.local/bin:$PATH"\n'
            # the launcher: the CLI on the pinned Node, its built-in model catalog named (it looks next to zcode.cjs)
            'cat > "$HOME/.local/bin/zcode" <<EOF\n'
            "#!/bin/sh\n"
            'export ZCODE_BUILTIN_PROVIDER_CONFIG_FILE="$d/resources/config/provider/zcode-builtin.json"\n'
            'exec "$node_bin" "$d/resources/glm/zcode.cjs" "\\$@"\n'
            "EOF\n"
            'chmod +x "$HOME/.local/bin/zcode"\n'
            f'v="$(zcode --version)"; printf "%s\\n%s\\n" {shlex.quote(self._version or "")} "$v" > "$d/.installed"\n'
            f'cat "$d/.installed"'))

    def _disallowed(self) -> str:
        return " ".join(dict.fromkeys(list(REQUIRED_OFF) + list(INTERACTIVE_OFF) + list(self._disabled_tools)))

    def _command(self, instruction_var: str) -> str:
        session = (f'sid=$(cat {SESSION_FILE} 2>/dev/null); ' if self._resume else "sid=; ")
        # the session id is kept as soon as this run's first event names it: a session cut off at match end (the seat
        # stopped mid-turn) never reaches the copy after the run, and the next match of a persistent line resumes it
        early = (f"off=$(stat -c %s {OUTPUT} 2>/dev/null || echo 0); "
                 "( for i in $(seq 1 600); do "
                 f"s=$(tail -c +$((off+1)) {OUTPUT} 2>/dev/null | grep -o -m1 '\"sessionId\":\"sess_[^\"]*\"' | "
                 "head -1 | cut -d'\"' -f4); "
                 f"if [ -n \"$s\" ]; then printf '%s\\n' \"$s\" > {SESSION_FILE}; break; fi; sleep 1; done ) & ")
        return (f"{PATH_SETUP}cd /app 2>/dev/null || true; {session}{early}"
                f'zcode --prompt "${instruction_var}" --cwd "$PWD" --mode yolo '
                f"--disallowed-tools {shlex.quote(self._disallowed())} --output-format=stream-json --no-color "
                f'${{sid:+--resume "$sid"}} </dev/null 2>>/logs/agent/zcode.stderr.log | tee -a {OUTPUT}; '
                "rc=${PIPESTATUS[0]}; "
                # keep the session id for a resume (every event of this run names it)
                f"python3 -c \"import json\n"
                f"sid=''\n"
                f"for l in open('{OUTPUT}'):\n"
                f"    try: e=json.loads(l)\n"
                f"    except ValueError: continue\n"
                f"    if isinstance(e, dict) and str(e.get('sessionId') or '').startswith('sess_'): sid=e['sessionId']\n"
                f"print(sid)\" > /tmp/.zcode-sid 2>/dev/null && [ -s /tmp/.zcode-sid ] && "
                f"cp /tmp/.zcode-sid {SESSION_FILE}; "
                f'mkdir -p {ROLLOUT} && cp -R "$HOME/.zcode/cli/rollout/." {ROLLOUT}/ 2>/dev/null; '
                "exit $rc")

    def _env(self, var: str, instruction: str) -> dict[str, str]:
        return {"NO_COLOR": "1", var: instruction}

    @with_prompt_template
    async def _zcode(self, instruction, environment, context) -> None:
        provider = provider_config(self.proxy(), bare(self.model_name), self._effort, self._window)
        await self.exec_as_agent(environment, command=(
            'mkdir -p "$HOME/.zcode/v2" "$HOME/.zcode/cli" && umask 077 && '
            f'printf %s {shlex.quote(json.dumps(provider, indent=1))} > "$HOME/.zcode/v2/provider_config.json" && '
            f'printf %s {shlex.quote(json.dumps(RUNTIME_CONFIG, indent=1))} > "$HOME/.zcode/cli/config.json"'))
        var = f"RCB_ZCODE_TASK_{uuid.uuid4().hex[:8].upper()}"
        await self.exec_as_agent(environment, command=self._command(var), env=self._env(var, instruction))

    async def _run_harness(self, instruction, environment, context) -> None:
        await self._zcode(instruction, environment, context)
