"""Open the seat's session before the harness starts (core 0.3.0: the start barrier, core/phases.py).

Every harness adapter calls open_seat_session() right before it starts its harness: `python3 -m ro_client --session`
in the seat container returns once every seat of the match has arrived (or the barrier's wait ran out), so that every
seat's preparation starts at the same moment t0. A failure (an older task without the endpoint, a seat image without
ro_client, a service that never answers) is only logged: the harness starts all the same."""
from __future__ import annotations

SESSION_COMMAND = "python3 -m ro_client --session"
SESSION_TIMEOUT_S = 960          # > T0_WAIT_S (600 s) + the client's connect wait; RO_SESSION_WAIT_S bounds the client


async def open_seat_session(agent, environment) -> bool:
    """Run SESSION_COMMAND as the agent user; True when the match has opened. Never raises."""
    log = getattr(agent, "logger", None)
    try:
        result = await agent.exec_as_agent(environment, command=f"{SESSION_COMMAND} 2>&1 | tail -c 2000",
                                           timeout_sec=SESSION_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001
        if log:
            log.warning("seat session not opened (the harness starts anyway): %r", exc)
        return False
    out = str(getattr(result, "stdout", "") or "")
    ok = '"session": true' in out
    if log:
        (log.info if ok else log.warning)("seat session: %s", out.strip()[-500:])
    return ok
