"""Muse Code (Meta, dev.meta.ai/docs/muse-code, `muse`) in a seat: player `muse`.

  install   the pinned binary (RELEASES: the muse-stable release manifest's artifact URL and sha256), checked before it is
            installed as $HOME/.local/bin/muse; MUSE_NO_AUTO_UPDATE=1 (Harbor's own MuseCode cannot pin a version)
  run       `muse exec --json --yolo --user-input-auto-resolve --disable-web-tools --disable-request-user-input
            --model <m> --reasoning-effort <e> --session-id <id> -c endpoint_transport.base_url=<proxy>/v1
            -c telemetry.enabled=false --prompt-file <task>`; the session id is kept in $HOME/.muse-seat-session, so
            a re-wake and a persistent line's next match continue the same session
  key       META_API_KEY=<placeholder>; the proxy's route `meta` adds the user's META_API_KEY. A Muse Code subscription
            (Power / Maximum: Muse Wonder Full) comes as a Muse-Code-only API key, so the same mode carries it.
            Verified 11-03 with a fake upstream: with endpoint_transport.base_url every request (GET /muse-code/models,
            POST /v1/responses) goes to the URL it names, none to api.meta.ai
  effort    `medium` (none | minimal | low | medium | high | xhigh | max | ultra, default high); the proxy caps it; the
            CLI's own reminder observers run at low on the same model
Transcripts: the session event log ($XDG_DATA_HOME/muse/sessions) copied to /logs/agent/sessions after each run.
"""
from __future__ import annotations

import shlex
import uuid

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.muse_code import MuseCode

try:
    from .native_think import PLACEHOLDER, SeatThink, bare
except ImportError:                        # loaded outside the package
    from native_think import PLACEHOLDER, SeatThink, bare

# https://api.meta.ai/muse-code/channels/muse-stable -> its manifest (checksum_algorithm sha256), pinned
RELEASES = {
    "1.4.14-R7309.1": ("https://lookaside.facebook.com/lookaside/muse/download/?channel=muse&version=1.4.14-R7309.1"
                       "&file=muse-x86-linux",
                       "0809aac7cb58d18f5022b6d05e02aa1974683c0ec430e5f04d25b60ed17de2da"),
}
MUSE = "$HOME/.local/bin/muse"
SESSION_FILE = "$HOME/.muse-seat-session"
PROMPT = "/tmp/muse-seat-prompt.txt"


class MuseThink(SeatThink, MuseCode):
    SESSION_PROBE = f"cat {SESSION_FILE} 2>/dev/null; true"

    def __init__(self, *args, think_proxy_url: str | None = None, **kwargs):
        kwargs = self._seat_init(kwargs, think_proxy_url)
        version = kwargs.pop("version", None)        # Harbor's MuseCode refuses a pin; ours installs it (install)
        super().__init__(*args, **kwargs)
        self._version = version

    async def install(self, environment) -> None:
        if self._version not in RELEASES:
            raise ValueError(f"muse: no pinned release for version {self._version!r} "
                             f"(players/harnesses/muse_think.py RELEASES: {', '.join(RELEASES)})")
        url, sha256 = RELEASES[self._version]
        have = await self.exec_as_agent(environment, command=f"MUSE_NO_AUTO_UPDATE=1 {MUSE} --version 2>/dev/null || true")
        if self._version in str(getattr(have, "stdout", "") or ""):
            return                       # an installed seat image already holds it (the match seat has no egress)
        await self.ensure_system_dependencies(environment, ("curl", "ca_certificates", "coreutils"))
        await self.exec_as_agent(environment, command=(
            "set -euo pipefail; d=$(mktemp -d); "
            f"curl -fsSL -o $d/muse {shlex.quote(url)}; echo {sha256}  $d/muse | sha256sum -c -; "
            f'mkdir -p "$HOME/.local/bin"; mv $d/muse {MUSE}; chmod 755 {MUSE}; rm -rf $d; '
            f"MUSE_NO_AUTO_UPDATE=1 {MUSE} --version"))

    def get_version_command(self) -> str | None:
        return f"MUSE_NO_AUTO_UPDATE=1 {MUSE} --version"

    def _command(self) -> str:
        cfg = [f"endpoint_transport.base_url={shlex.quote(chr(34) + self.proxy() + '/v1' + chr(34))}",
               "telemetry.enabled=false"]
        parts = [MUSE, "exec", "--json", "--yolo", "--user-input-auto-resolve", "--disable-web-tools",
                 "--disable-request-user-input", f"--prompt-file {PROMPT}", '--session-id "$sid"',
                 *(f"-c {c}" for c in cfg)]
        if self.model_name:
            parts.append(f"--model {shlex.quote(bare(self.model_name))}")
        if self._effort:
            parts.append(f"--reasoning-effort {shlex.quote(self._effort)}")
        new_id = str(uuid.uuid4())
        pick = (f'sid=$(cat {SESSION_FILE} 2>/dev/null); [ -n "$sid" ] || sid={new_id}; '
                if self._resume else f"sid={new_id}; ")
        return (pick + f'printf %s "$sid" > {SESSION_FILE}; ' + " ".join(parts) +
                " 2>>/logs/agent/muse-code.stderr.log </dev/null | tee -a /logs/agent/muse-code.jsonl; "
                "exit ${PIPESTATUS[0]}")

    @with_prompt_template
    async def _muse(self, instruction, environment, context) -> None:
        env = {"META_API_KEY": PLACEHOLDER, "MUSE_NO_AUTO_UPDATE": "1"}
        await self.exec_as_agent(environment, command=f"printf %s {shlex.quote(instruction)} > {PROMPT}")
        try:
            await self.exec_as_agent(environment, command=self._command(), env=env)
        finally:
            try:
                await self.exec_as_agent(environment, command=(
                    'mkdir -p /logs/agent/sessions && cp -R "${XDG_DATA_HOME:-$HOME/.local/share}"/muse/sessions/. '
                    "/logs/agent/sessions/ 2>/dev/null; true"))
            except Exception:  # noqa: BLE001
                pass

    async def _run_harness(self, instruction, environment, context) -> None:
        await self._muse(instruction, environment, context)
