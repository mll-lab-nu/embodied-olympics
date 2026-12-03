"""Shared seat plumbing of the native-harness adapters (HARNESS7, 2026-11-03): Kimi Code CLI (kimi_think.py), DeepSeek
Harness (dsh_think.py), Antigravity CLI (antigravity_think.py) and ZCode (zcode_think.py).

Every one of them runs its vendor's own coding agent headless in the seat container, exactly like claude_think.py and
codex_chatgpt_think.py do for Claude Code and Codex:
  * the CLI talks only to the seat's metering proxy (`think_proxy_url` seat kwarg, else RCB_THINK_PROXY_URL), through
    the model guard (model_guard.py); the proxy's vendor route (players/metering/think_proxy.py VENDOR_ROUTES) holds
    the real vendor key, locks the model, pins the auxiliary model, caps the reasoning effort and meters every call;
  * the seat only ever holds PLACEHOLDER (a fixed non-secret string) as its key: the real key never enters the
    container, the image or the repository;
  * provider-run web tools are off in the harness's own configuration, and the proxy strips any that remain;
  * the seat lifecycle is the platform's: the persistent format's carry-in (seat_session.carry_in), the resume policy
    (persistence.open_session), the start barrier (open_seat_session), the harness exit as an event and the re-wake
    on the harness's own session (run_seat + wake.py).
A subclass names its harness's session probe (SESSION_PROBE) and implements _run_harness (the vendor CLI once, resuming
when self._resume is set).
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path

try:
    from .model_guard import GuardedModelRequests
    from .persistence import open_session, pop_policy
    from .seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
    from .wake import pop_kwargs as pop_wake
except ImportError:                        # loaded outside the package
    from model_guard import GuardedModelRequests
    from persistence import open_session, pop_policy
    from seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
    from wake import pop_kwargs as pop_wake

PLACEHOLDER = "rcb-think-proxy-placeholder-not-a-key"


def think_url(override: str | None = None, required: bool = True) -> str | None:
    """The seat's metering proxy origin (a trailing /v1 dropped: each CLI appends its own API path)."""
    url = (override or os.environ.get("RCB_THINK_PROXY_URL") or "").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    if not url and required:
        raise ValueError("a native-harness seat needs its think_proxy_url (or RCB_THINK_PROXY_URL): the seat's "
                         "metering proxy, e.g. http://sim:18090")
    return url or None


def bare(model: str | None) -> str:
    """'moonshot/kimi-k3.1-pro' -> 'kimi-k3.1-pro' (the name the vendor API takes)."""
    return str(model or "").rsplit("/", 1)[-1]


async def _checked(call, what: str, path: str):
    """Await an exec and refuse the seat on a non-zero exit (a login step that did not happen must not pass)."""
    r = await call
    rc = getattr(r, "return_code", None)
    if rc != 0:
        raise RuntimeError(f"subscription login: {what} {path} failed (exit {rc})")
    return r


class SeatThink(GuardedModelRequests):
    """Mixin, first in the MRO before the Harbor agent class: pops the platform's seat kwargs before Harbor sees them
    and wraps the harness run in the seat lifecycle."""

    SESSION_PROBE = "true"          # a command printing the newest previous session in the carried state

    def _seat_init(self, kwargs: dict, think_proxy_url: str | None) -> dict:
        self._carry = carry_kwargs(kwargs)        # the persistent format's kwargs (HarborBackend)
        self._wake = pop_wake(kwargs)             # the re-wake settings (wake.py; the TaskSpec's review.wake)
        self._policy = pop_policy(kwargs)         # persistent: the Entry's resume policy (none | last); None: fresh
        self._think_proxy_url = think_proxy_url
        self._effort = str(kwargs.pop("reasoning_effort", "") or "").strip().lower() or None
        self._disabled_tools = [t for t in str(kwargs.pop("disallowed_tools", "") or "").replace(" ", ",").split(",")
                                if t]
        self._resume = False
        # whose account (players/credentials.py, the user's own file outside the repository): api_key (the seat holds a
        # placeholder, the proxy the key) or subscription (at the proxy, or the login files copied into the seat)
        self._auth_mode = str(kwargs.pop("auth_mode", "") or "api_key")
        self._login_dir = kwargs.pop("login_dir", None)
        self._login_files = [f for f in str(kwargs.pop("login_files", "") or "").split(",") if f]
        return kwargs

    @property
    def login_in_seat(self) -> bool:
        return self._auth_mode == "subscription" and bool(self._login_dir)

    async def install_login(self, environment) -> list[str]:
        """Subscription in the seat: copy the user's login files (relative to their login HOME) to the same place under
        the seat user's HOME, owner-only from their creation on. Never read here: copied as files.

        Each file goes into a fresh root-only (0700) staging directory next to its target, as a private upload where
        the environment offers one (seat_env: created 0600), is handed to the seat user and made owner-only there, and
        is then renamed into place: no other user can read it at any moment, whatever the host's umask. Every step's
        result is checked, and at the end the seat user must be able to read it and nobody else may (any group or
        other permission bit refuses the seat). Returns the seat paths written."""
        if not self.login_in_seat:
            return []
        r = await self.exec_as_agent(environment, command='printf %s "$HOME"')
        home = str(getattr(r, "stdout", "") or "").strip() or "/home/seat"
        user = getattr(environment, "default_user", None)
        private = {"private": True} if getattr(environment, "private_uploads", False) else {}
        q = shlex.quote
        done = []
        for rel in self._login_files:
            src = Path(self._login_dir) / rel
            dst = f"{home}/{rel}"
            if not src.exists():
                continue
            parent, name = str(Path(dst).parent), Path(dst).name
            stage = f"{parent}/.eo-login-{os.urandom(6).hex()}"
            staged = f"{stage}/{name}"
            await _checked(self.exec_as_agent(environment, command=f"mkdir -p {q(parent)}"), "make", parent)
            await _checked(environment.exec(command=f"umask 077 && mkdir -m 700 {q(stage)}", user="root"),
                           "make the private staging directory", stage)
            try:
                if src.is_dir():
                    await environment.upload_dir(src, staged, **private)
                else:
                    await environment.upload_file(src, staged, **private)
                own = f"chown -R {q(str(user))} {q(staged)} 2>/dev/null; " if user not in (None, "") else ""
                await _checked(environment.exec(
                    command=(f"{own}chmod -R go-rwx {q(staged)} && "      # the new login in place before the old
                             f"if [ -d {q(dst)} ] && [ ! -L {q(dst)} ]; then "   # one goes: a file is renamed over,
                             f"mv -T {q(dst)} {q(stage + '/.old')} && "        # a directory moved aside and back
                             f"{{ mv -T {q(staged)} {q(dst)} || {{ mv -T {q(stage + '/.old')} {q(dst)}; exit 1; }}; }}; "
                             f"else mv -T -f {q(staged)} {q(dst)}; fi"),
                    user="root"), "restrict and place", dst)
            finally:
                await environment.exec(command=f"rm -rf {q(stage)}", user="root")
            await _checked(environment.exec(        # any error of find itself fails the check (never "nothing found")
                command=f'open_=$(find {q(dst)} -perm /077 -print -quit) || exit 1; [ -z "$open_" ]',
                user="root"), "owner-only mode on", dst)
            await _checked(self.exec_as_agent(environment, command=f"test -r {q(dst)}"), "seat user reads", dst)
            done.append(dst)
        if not done:
            raise RuntimeError(f"subscription login files not found in the login dir ({len(self._login_files)} expected)")
        return done

    def proxy(self) -> str:
        """The URL the CLI is given: the model guard in front of the seat's proxy (once the guard is up)."""
        return self.guarded(think_url(self._think_proxy_url))

    async def setup(self, environment) -> None:
        await carry_in(self, environment, self._carry)   # the carry-in snapshot, before the install
        await super().setup(environment)
        await self.install_login(environment)            # after the carry-in: a carried state never holds a login

    async def _run_harness(self, instruction, environment, context) -> None:
        raise NotImplementedError

    async def _rerun(self, prompt, environment, context) -> None:
        """The re-wake (wake.py): the harness again on its own session."""
        self._resume = True
        try:
            await self._run_harness(prompt, environment, context)
        finally:
            self._resume = False

    async def run(self, instruction, environment, context) -> None:
        await self.start_model_guard(environment, think_url(self._think_proxy_url))
        opened = await open_session(self, environment, self._policy, self.SESSION_PROBE)
        self._resume = bool(opened["resumed"])
        try:
            await open_seat_session(self, environment)      # the start barrier, before the harness
            await run_seat(self, environment, self._run_harness(instruction, environment, context),
                           rerun=lambda prompt: self._rerun(prompt, environment, context))
        finally:
            self._resume = False
