"""Phase rules (core 0.3.0, fw-v1): the start barrier t0, the preparation and match deadlines, no-show, abandonment,
the wall-clock match cap, and what final.json says about every seat and side. A mixin of the match service
(core/service.py Service); both protocols (core/realtime.py, core/turn.py) use it.

Start barrier (TaskSpec timing.t0, core/taskspec.py):
    barrier         (generated tasks) the match opens when every seat has arrived: a seat arrives with its first
                    request of any kind (the harness adapter sends POST /<seat>/session before it starts the harness:
                    `python3 -m ro_client --session`; the built-in client loop does the same). t0 = the last arrival,
                    or T0_WAIT_S (timing.t0_wait_s, default 600 s) after the first one ("barrier_timeout"). Until
                    then start / act / ready answer 409 ("the match opens when every seat's session has started"),
                    the other endpoints answer as usual. The preparation deadline counts from t0.
    service_start   (tools that start no Harbor trial; unit tests) t0 = the service start, the rule before 0.3.0.
POST /<seat>/session {} blocks at most SESSION_WAIT_S (30 s): before t0 {"phase": "init", "waiting_for": [seats]}
(the client calls again), from t0 on at once {"t0", "source", "phase", "deadlines"}. Episode rows: `session` (a
seat's first arrival), `t0` (epoch, source, arrivals); final.json `t0` = {"epoch", "source": "barrier" |
"barrier_timeout" | "service_start", "arrivals": {seat: epoch}}.

Seat status (final.json seat_status; an episode row `seat_status` at every change):
    {seat: {"state": "playing" | "finished" | "timed_out" | "session_ended" | "retired" | "infra_failure",
            "why", "k"}}
    timed_out: no_show, ready_timeout or clock; session_ended: decided at the collect only (the official world never
    sees one session end: abandoned, collected); retired: the side retired (more than two sides); infra_failure: a
    technical failure, or no session ever arrived from the seat.
Side outcome (final.json side_outcome, derived from core/outcome.py's decision once the match is over):
    {side: {"result": "won" | "lost" | "ranked" | "forfeit" | "dnf" | "void" | "solo", "place", "why"}}
failure_hint (final.json): the core's own reading {"class": "none" | "agent" | "infrastructure" |
"external_provider", "reason"}; the verifier (core/grading.py, verdict.json) decides.
"""
from __future__ import annotations

SESSION_WAIT_S = 30.0            # POST /session blocks at most this long per call
T0_SOURCES = ("barrier", "barrier_timeout", "service_start")
SEAT_STATES = ("playing", "finished", "timed_out", "session_ended", "retired", "infra_failure")
SIDE_RESULTS = ("won", "lost", "ranked", "forfeit", "dnf", "void", "solo")
FAILURE_CLASSES = ("none", "agent", "infrastructure", "external_provider")
BEFORE_T0 = "the match opens when every seat's session has started"


class PhaseRules:
    """Mixin of Service. Needs self.cfg, self.seats, self.cond, self.ep, self.ts (core/taskspec.py), self.phase,
    self.reason, self.forfeiting, self.retired, self.t0 (monotonic service start). The preparation window, the
    deadlines, no-show, abandonment and the match cap (Service.start_window ... abandon_single before core 0.3.0) move
    here unchanged in a commit of their own."""

    # ------------------------------------------------------------------ the start barrier
    def init_phases(self):
        """At the service start: the barrier state (t0 now when timing.t0 = service_start)."""
        raise NotImplementedError

    def arrive(self, seat: str) -> None:
        """Any request of `seat` (the HTTP layer calls it before the endpoint): the seat's first arrival is recorded
        (a `session` row) and t0 opens when every seat has arrived."""
        raise NotImplementedError

    def open_session(self, seat: str, body: dict | None = None) -> tuple[int, dict]:
        """POST /<seat>/session: blocks until t0 (at most SESSION_WAIT_S); see the module text."""
        raise NotImplementedError

    def t0_open(self) -> bool:
        """With the lock held: has the match opened (t0 set)?"""
        raise NotImplementedError

    def t0_info(self) -> dict:
        """final.json `t0`: {"epoch", "source", "arrivals": {seat: epoch}} (epoch None before t0)."""
        raise NotImplementedError

    def check_t0_wait(self) -> None:
        """With the lock held, from the service's loop: open t0 with source barrier_timeout once T0_WAIT_S has
        passed since the first arrival."""
        raise NotImplementedError

    # ------------------------------------------------------------------ what final.json says
    def seat_status(self) -> dict:
        """final.json seat_status (see the module text)."""
        raise NotImplementedError

    def side_outcome(self) -> dict:
        """final.json side_outcome ({} before the match is over)."""
        raise NotImplementedError

    def failure_hint(self) -> dict:
        """final.json failure_hint: {"class", "reason"}."""
        raise NotImplementedError


__all__ = ["PhaseRules", "SESSION_WAIT_S", "T0_SOURCES", "SEAT_STATES", "SIDE_RESULTS", "FAILURE_CLASSES",
           "BEFORE_T0"]
