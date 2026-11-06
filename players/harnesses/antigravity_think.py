"""Antigravity CLI (Google, antigravity.google/docs/cli, `agy`) in a seat: player `gemini`.

  install       the pinned release tarball (RELEASES: the official updater manifest's URL and sha512), checked before it
                is unpacked to $HOME/.local/bin/agy; no auto-update
  run           `agy --prompt=<task> --output-format=stream-json --model <m> --effort <e> --dangerously-skip-permissions
                --add-dir $PWD` (`--continue` on a resume); stream-json carries per-step token usage. The `=` form of
                --output-format (agy parses Go-style flags: the same option) is the seat's harness mark
                (wake.HARNESS_MARKS, wake_watch.HARNESS_MARKS): the re-wake's budget stop finds agy, and the wake
                prompt's "your programs running" leaves it out (its command line holds the task text, /app/output)
  api_key       settings modelProvider = "gemini", GEMINI_API_KEY=<placeholder>, GOOGLE_GEMINI_BASE_URL=<proxy>: the
                native Gemini API (POST /v1beta/models/<m>:streamGenerateContent); the proxy's route `gemini` adds the
                user's GEMINI_API_KEY. agy's side models (gemini-3.1-flash-lite-preview: titles, checkpoints; its safety
                monitor's gemini-3.8-flash, on a plan gemini-3.5-flash-lite and gemini-3.8-flash-tiered) are sent as
                the seat's model by the proxy (route option side=...; players.toml side_models)
  subscription  the user's account login (a Google AI plan; tools/eo_login.py google) copied into the seat, owner-only;
                CLOUD_CODE_URL=<proxy>: the Code Assist API (POST /v1internal:*), forwarded by the proxy's route
                `cloudcode` with the seat's own bearer; the OAuth refresh tunnels to the Google auth hosts only
                (HTTPS_PROXY=<proxy>); verified 11-03 with a fake upstream: loadCodeAssist / listExperiments arrive at
                the URL CLOUD_CODE_URL names
  effort        gemini-4-argon: low | medium | high: `high` (players.toml, 11-03; thinkingLevel HIGH; the proxy caps it too)
  web           settings permissions deny read_url(*) and execute_url(*) (web pages, the browser subagent); the proxy
                strips Search grounding / URL context from every request and refuses URL-fetched content
Transcripts: Harbor's collection (brain/.../transcript_full.jsonl, the conversation db) into /logs/agent.
"""
from __future__ import annotations

import json
import shlex

from harbor.agents.installed.antigravity_cli import AntigravityCli
from harbor.agents.installed.base import with_prompt_template

try:
    from .native_think import PLACEHOLDER, SeatThink, bare, think_url
except ImportError:                        # loaded outside the package
    from native_think import PLACEHOLDER, SeatThink, bare, think_url

# the official updater manifest (https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests/
# linux_amd64.json), pinned: version -> (tarball URL, sha512)
RELEASES = {
    "1.4.12": ("https://storage.googleapis.com/antigravity-public/antigravity-cli/1.4.12-4768735748292608/linux-x64/"
               "cli_linux_x64.tar.gz",
               "ea01c73b772187bca928852cf96235f0d846d6da5ebdac188b9ae719597465737f325540d483ee5f3f62d151029001713344972a187ddfb98cc7b97f7204b7f4"),
}
AGY = "$HOME/.local/bin/agy"
SETTINGS = "$HOME/.gemini/antigravity-cli/settings.json"
DENY = ["read_url(*)", "execute_url(*)"]


def settings(api_key_mode: bool, model: str | None) -> dict:
    s = {"permissions": {"deny": list(DENY)}, "allowNonWorkspaceAccess": True, "useG1Credits": False,
         "showFeedbackSurvey": False}
    if api_key_mode:
        s["modelProvider"] = "gemini"
        if model:
            s["customModelsConfig"] = {"customModels": {model: {"modelName": model}}}
    return s


class AntigravityThink(SeatThink, AntigravityCli):
    SESSION_PROBE = "ls -t $HOME/.gemini/antigravity-cli/conversations/*.db 2>/dev/null | head -1; true"
    # how a session ended (session_end.py; the preparation wake): agy exits 0 when Gemini's filter blocks a
    # reply, so its stream's `result` event tells; appended over the runs (`tee -a`)
    END_STREAM = ("/logs/agent/antigravity.jsonl", "antigravity", True)
    # the steps' wall times (session_end.py: when each provider block happened): agy's own transcript, which the
    # adapter collects after every run (_build_collect_trajectory_command)
    STEP_TIMES = ("/logs/agent/antigravity-cli.trajectory.jsonl", "antigravity")

    def __init__(self, *args, think_proxy_url: str | None = None, **kwargs):
        kwargs = self._seat_init(kwargs, think_proxy_url)
        super().__init__(*args, **kwargs)

    @staticmethod
    def _validate_reasoning_effort(reasoning_effort, model_name) -> None:
        return None                                  # effort is ours (self._effort), checked against the model by agy

    async def install(self, environment) -> None:
        if self._version not in RELEASES:
            raise ValueError(f"antigravity: no pinned release for version {self._version!r} "
                             f"(players/harnesses/antigravity_think.py RELEASES: {', '.join(RELEASES)})")
        url, sha512 = RELEASES[self._version]
        # an installed seat image (apptainer_harness.installed_image) already holds the pinned binary in the seat
        # user's home, and the match seat has no egress: keep it (GEMVM 11-05: the re-install failed "Could not
        # resolve host" under --backend apptainer)
        have = await self.exec_as_agent(environment, command=f"{AGY} --version 2>/dev/null || true")
        if self._version in str(getattr(have, "stdout", "") or ""):
            return
        await self.ensure_system_dependencies(environment, ("curl", "ca_certificates", "coreutils"))
        await self.exec_as_agent(environment, command=(
            "set -euo pipefail; d=$(mktemp -d); "
            f"curl -fsSL -o $d/agy.tar.gz {shlex.quote(url)}; "
            f"echo {sha512}  $d/agy.tar.gz | sha512sum -c -; "
            'tar -xzf $d/agy.tar.gz -C $d; mkdir -p "$HOME/.local/bin"; '
            f'mv $d/antigravity {AGY}; chmod 755 {AGY}; rm -rf $d; {AGY} --version'))

    def get_version_command(self) -> str | None:
        return f"{AGY} --version"

    def _env(self) -> dict[str, str]:
        env = {"GEMINI_CLI_TRUST_WORKSPACE": "true", "AGY_CLI_DISABLE_AUTO_UPDATE": "1"}
        origin = think_url(self._think_proxy_url)
        if self.login_in_seat:
            env.update({"CLOUD_CODE_URL": self.proxy(), "HTTPS_PROXY": origin, "https_proxy": origin,
                        "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        else:
            env.update({"GEMINI_API_KEY": PLACEHOLDER, "GOOGLE_GEMINI_BASE_URL": self.proxy()})
        return env

    def _command(self, instruction: str) -> str:
        model = bare(self.model_name)
        parts = [AGY, "--dangerously-skip-permissions", "--output-format=stream-json", '--add-dir "$PWD"',
                 f"--model {shlex.quote(model)}" if model else "",
                 f"--effort {shlex.quote(self._effort)}" if self._effort else "",
                 "--continue" if self._resume else "",
                 f"--prompt={shlex.quote(instruction)}"]
        return (" ".join(p for p in parts if p) +
                " 2>>/logs/agent/antigravity.stderr.log </dev/null | stdbuf -oL tee -a /logs/agent/antigravity.jsonl;"
                " exit ${PIPESTATUS[0]}")

    @with_prompt_template
    async def _agy(self, instruction, environment, context) -> None:
        cfg = json.dumps(settings(not self.login_in_seat, bare(self.model_name)), indent=2)
        await self.exec_as_agent(environment, command=(
            f'mkdir -p "$(dirname {SETTINGS})" && printf %s {shlex.quote(cfg)} > {SETTINGS} && chmod 600 {SETTINGS}'))
        await self.exec_as_agent(environment, command=f"touch {self._RUN_MARKER}")
        try:
            await self.exec_as_agent(environment, command=self._command(instruction), env=self._env())
        finally:
            try:
                await self.exec_as_agent(environment, command=self._build_collect_trajectory_command(scoped=True))
            except Exception:  # noqa: BLE001
                pass

    async def _run_harness(self, instruction, environment, context) -> None:
        await self._agy(instruction, environment, context)
