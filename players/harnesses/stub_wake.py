"""The platform test seat of the re-wake (wake.py): a stub harness, no model, no credentials (players.toml `stub-wake`,
harness `testseat`). It runs the whole seat lifecycle of a model seat through the same code (run_seat, the seat's watch,
the wake prompt, the budget, the records), so a cluster run checks the platform end to end without a model account;
it keeps what it was given (/logs/agent/given_instruction.md, given_rules.md: the brief and Part B of a competition):

    start   deploy the task's reference program (its solution/, uploaded to /solution, solve.sh in a session of its
            own), exit right after the kick-off
    wake    on each wake: resume "the same session" (its state file /logs/agent/stub_session.json), answer the prompt
            (a review window: a short `game ready` from the seat's agent shell; the post-match request:
            /app/output/controller.toml), exit again

Kwargs (players.toml agent_kwargs or --seat-kwarg): load=1 (the legal full-load test seat, stub-load: every usable
CPU and the GPU busy from the kick-off on, see stub_agent.py; load_mem_fraction; seat_memory_mb: the seat's declared
memory, which the backends pass in: framework/backends/model_seats.py adapter_kwargs), stay=1 (stays in session and answers every review itself: it must
never be woken), slow_wake=N (the N-th wake hangs: the wake's wall budget must stop it), wake={...} (the wake
settings, e.g. a small max_wakes to see the cap); prep_end=crash|blocked|idle (the preparation wake: the
first session ends abnormally in the preparation, by its exit code or by its stream only, see stub_agent.py
STUB_PREP_END; the seat must be woken once and then deploy); practice=OPPONENT (practice_s, practice_n): from the start on, play
practice worlds against that opponent (stub_agent.py STUB_PRACTICE; e.g. the champion practice player). The in-seat program is stub_agent.py, run as `eo-stub` (a link to
the seat's python3; adapters.toml [stub] shell_markers), so its reviews count as the agent's own.
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path

from harbor.agents.base import BaseAgent

try:
    from .seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
    from .wake import pop_kwargs as pop_wake
except ImportError:                        # loaded outside the package
    from seat_session import carry_in, carry_kwargs, open_seat_session, run_seat
    from wake import pop_kwargs as pop_wake

HOME = "/tmp/eo_stub"
STATE = "/logs/agent/stub_session.json"
LOG = "/logs/agent/stub.txt"
CMD = f"{HOME}/bin/eo-stub {HOME}/stub_agent.py --eo-stub-harness"


def _on(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


class StubWake(BaseAgent):
    # how a session ended (session_end.py): the stub writes the Antigravity form (prep_end=blocked), appended
    END_STREAM = ("/logs/agent/stub_stream.jsonl", "antigravity", True)

    def __init__(self, *args, solution_dir: str | None = None, stay=None, slow_wake=None, load=None,
                 load_mem_fraction=None, seat_memory_mb=None, practice=None, practice_s=None, practice_n=None,
                 prep_end=None, think_proxy_url: str | None = None, **kwargs):
        self._wake = pop_wake(kwargs)
        self._carry = carry_kwargs(kwargs)
        self._solution_dir = solution_dir
        self._stay = _on(stay)
        self._slow_wake = int(slow_wake or 0)
        self._prep_end = str(prep_end or "").strip().lower()
        if self._prep_end not in ("", "crash", "blocked", "idle"):
            raise ValueError(f"StubWake prep_end must be crash, blocked or idle, not {prep_end!r}")
        self._load = _on(load)
        self._load_mem = load_mem_fraction
        self._seat_mem = int(float(seat_memory_mb)) if seat_memory_mb not in (None, "") else None
        self._practice = (str(practice).strip() or None) if practice else None
        self._practice_s, self._practice_n = practice_s, practice_n
        self._n = 0
        self._proxy = (think_proxy_url or "").rstrip("/")
        for k in ("version",):                    # a model seat's kwargs the stub has no use for
            kwargs.pop(k, None)
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "stub-wake"

    def version(self) -> str:
        return "1"

    async def exec_as_agent(self, environment, command: str, env=None, cwd=None, timeout_sec=None):
        return await environment.exec(command=command, env=env, cwd=cwd, timeout_sec=timeout_sec)

    def _env(self) -> dict:
        env = {"STUB_STAY": "1" if self._stay else "0", "STUB_SLOW_WAKE": str(self._slow_wake or "")}
        if self._prep_end:                          # the preparation wake's test: a first end before the start
            env["STUB_PREP_END"] = self._prep_end
        if self._load:                              # the legal full-load test seat (tools/fullload.py)
            env["STUB_LOAD"] = "1"
            if self._load_mem is not None:
                env["STUB_LOAD_MEM_FRACTION"] = str(self._load_mem)
            if self._seat_mem:
                env["STUB_LOAD_MEMORY_MB"] = str(self._seat_mem)
        if self._practice:                          # practice against an opponent from the start on
            env["STUB_PRACTICE"] = self._practice
            if self._practice_s is not None:
                env["STUB_PRACTICE_S"] = str(self._practice_s)
            if self._practice_n is not None:
                env["STUB_PRACTICE_N"] = str(self._practice_n)
        return env

    async def setup(self, environment) -> None:
        await carry_in(self, environment, self._carry)
        await environment.exec(command=f"mkdir -p {HOME}/bin /logs/agent && ln -sfn \"$(command -v python3)\" "
                                       f"{HOME}/bin/eo-stub", timeout_sec=120)
        await environment.upload_file(Path(__file__).with_name("stub_agent.py"), f"{HOME}/stub_agent.py")

    async def _rerun(self, prompt, environment) -> None:
        self._n += 1
        f = f"{HOME}/prompt_{self._n}.txt"
        await environment.exec(command=f"printf %s {shlex.quote(prompt)} > {f}", timeout_sec=60)
        await environment.exec(command=f"{CMD} wake {STATE} {f} >> {LOG} 2>&1", env=self._env(), timeout_sec=7200)

    async def _record_given(self, instruction, environment) -> None:
        """What the seat was given, kept in the seat's logs for the platform's checks: the instruction as the backend
        handed it to this harness (/logs/agent/given_instruction.md) and `game rules` as the seat reads it
        (/logs/agent/given_rules.md)."""
        import tempfile  # noqa: PLC0415
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
            f.write(instruction or "")
        os.chmod(f.name, 0o644)                   # readable by the seat's user, as the platform's other files
        try:
            await environment.upload_file(f.name, "/logs/agent/given_instruction.md")
        finally:
            Path(f.name).unlink(missing_ok=True)
        await environment.exec(command="game rules > /logs/agent/given_rules.md 2>&1; true", timeout_sec=120)

    async def run(self, instruction, environment, context) -> None:
        if not self._solution_dir or not Path(self._solution_dir).is_dir():
            raise FileNotFoundError(f"StubWake needs the task's solution directory (solution_dir={self._solution_dir!r})")
        await environment.upload_dir(source_dir=self._solution_dir, target_dir="/solution")
        await self._record_given(instruction, environment)
        if self._proxy:     # the world plays a model seat only with a live meter (core/metering/think_clock.py:
            # at least one request through the seat's proxy): one models listing, which reaches no model (the stub's
            # proxy holds no credential: it answers 500) and is no model call
            url = shlex.quote(self._proxy + "/models")
            await environment.exec(command="python3 -c " + shlex.quote(
                "import sys,urllib.request\ntry:\n urllib.request.urlopen(sys.argv[1], timeout=30)\n"
                "except Exception as e:\n print('meter request:', getattr(e, 'code', e))") + f" {url} >> {LOG} 2>&1; true",
                timeout_sec=120)
        await open_seat_session(self, environment)          # as every adapter: the start barrier first

        async def start():
            await environment.exec(command=f"{CMD} start {STATE} >> {LOG} 2>&1", env=self._env(), timeout_sec=86400)
        await run_seat(self, environment, start(), rerun=lambda prompt: self._rerun(prompt, environment))
