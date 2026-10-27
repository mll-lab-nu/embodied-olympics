"""The reference player as a seat adapter of ours (players/harnesses), for what Harbor's built-in oracle agent cannot
do: the persistent carry-in before the start (seat_session.carry_in) and the seat lifecycle around the player
(seat_session.run_seat: its exit is an event, the seat stays until the match is over). It uploads the task's solution/
(the HarborBackend passes solution_dir) to /solution and runs solve.sh, its output in /logs/agent/oracle.txt, as
Harbor's oracle agent does. No model, no credentials. HarborBackend runs every built-in reference player through it,
so its exit is an event and the seat lives until match end + grace on Harbor too.

Two modes for the lifecycle tests (seat kwargs; framework/backends/tests/e2e_harbor_life.py):
    detach=1        the harness deploys the player (solve.sh in the background) and exits at once: the deployed
                    program plays the match on, the seat must stay until the match is over
    linger_s=N      after the player has finished, the harness keeps running N seconds: the seat must be reclaimed
                    at match end + grace all the same
"""
from __future__ import annotations

from pathlib import Path

from harbor.agents.base import BaseAgent

try:
    from .seat_session import carry_in, carry_kwargs, run_seat
except ImportError:                        # loaded outside the package
    from seat_session import carry_in, carry_kwargs, run_seat


def _on(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


class OracleSeat(BaseAgent):
    def __init__(self, *args, solution_dir: str | None = None, detach=None, linger_s=None, **kwargs):
        kwargs.pop("wake", None)                  # the re-wake settings: not used by this seat
        self._carry = carry_kwargs(kwargs)
        self._solution_dir = solution_dir
        self._detach = _on(detach)
        self._linger_s = float(linger_s or 0)
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "oracle-seat"

    def version(self) -> str:
        return "1.0.0"

    async def exec_as_agent(self, environment, command: str, env=None, cwd=None, timeout_sec=None):
        return await environment.exec(command=command, env=env, cwd=cwd, timeout_sec=timeout_sec)

    async def setup(self, environment) -> None:
        await carry_in(self, environment, self._carry)

    async def run(self, instruction, environment, context) -> None:
        if not self._solution_dir or not Path(self._solution_dir).is_dir():
            raise FileNotFoundError(f"OracleSeat needs the task's solution directory (solution_dir={self._solution_dir!r})")
        await environment.upload_dir(source_dir=self._solution_dir, target_dir="/solution")

        solve = "bash /solution/solve.sh > /logs/agent/oracle.txt 2>&1"
        if self._detach:                       # deployed: the program plays on after the harness has exited
            solve = f"(nohup {solve} < /dev/null &) ; echo deployed > /logs/agent/deployed.txt"
        elif self._linger_s > 0:               # the harness outlives the player (and the match)
            solve = f"{solve} ; rc=$? ; sleep {self._linger_s:g} ; exit $rc"

        async def play():
            r = await environment.exec(command=f"mkdir -p /logs/agent && cd /solution && {solve}",
                                       env={"DEBIAN_FRONTEND": "noninteractive"})
            if getattr(r, "return_code", 0) != 0:
                raise RuntimeError(f"solve.sh exited with {r.return_code}")
        await run_seat(self, environment, play())
