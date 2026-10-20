"""The reference player as a seat adapter of ours (players/harnesses), for what Harbor's built-in oracle agent cannot
do: the persistent carry-in before the start (seat_session.carry_in) and the seat lifecycle around the player
(seat_session.run_seat: its exit is an event, the seat stays until the match is over). It uploads the task's solution/
(the HarborBackend passes solution_dir) to /solution and runs solve.sh, its output in /logs/agent/oracle.txt, as
Harbor's oracle agent does. No model, no credentials.
"""
from __future__ import annotations

from pathlib import Path

from harbor.agents.base import BaseAgent

try:
    from .seat_session import carry_in, carry_kwargs, run_seat
except ImportError:                        # loaded outside the package
    from seat_session import carry_in, carry_kwargs, run_seat


class OracleSeat(BaseAgent):
    def __init__(self, *args, solution_dir: str | None = None, **kwargs):
        self._carry = carry_kwargs(kwargs)
        self._solution_dir = solution_dir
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

        async def play():
            r = await environment.exec(command="mkdir -p /logs/agent && cd /solution && "
                                               "bash /solution/solve.sh > /logs/agent/oracle.txt 2>&1",
                                       env={"DEBIAN_FRONTEND": "noninteractive"})
            if getattr(r, "return_code", 0) != 0:
                raise RuntimeError(f"solve.sh exited with {r.return_code}")
        await run_seat(self, environment, play())
