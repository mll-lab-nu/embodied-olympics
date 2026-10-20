"""Sources (core 0.3.0, fw-v1): the source tag of a request and the policies the core applies to it. The core names no
harness: which processes are an agent's own shell is the seat's business (players/adapters.toml -> RO_AGENT_SHELLS in
the seat; core/client.py computes the `interactive` flag of the X-RO-Proc header there); here only the tag counts.

Tags (core/deploys.py writes them on every deploy row; final.json control_sources counts them):
    "agent"        the request came from the agent's own shell (X-RO-Proc interactive: the program-process walk ended
                   at the agent's shell or harness)
    "program"      a program process of the seat (via `game` from that program, or the ro_client module)
    "program_raw"  no identity headers: a program speaking HTTP itself (`game` and ro_client always send them)

Review policy (TaskSpec option review.source; core/taskspec.py):
    "seat"    (core 0.4.0 default, fw_pattern §7 decision 3 (ii): the seat is authorised) any process of the seat may
              send it; its tag and process path are recorded (the Judge's "template?" diagnostic, never an authorship
              claim)
    "shell"   a research variant: a model seat's review (realtime ready WHY PLAN in a review, turn-based ready) is
              accepted only with the tag "agent"; any other is refused (403, READY_SHELL_MSG) and the review deadline
              keeps running
Built-in players (PLAYER_MODE oracle / builtin) are never refused. The tag is a declared value (the seat's side
computes it): the "shell" policy is a heuristic over the process chain, recorded as such (trust "declared").
"""
from __future__ import annotations

POLICIES = ("shell", "seat")
TAGS = ("agent", "program", "program_raw")
READY_SHELL_MSG = ("the review must be written by you, from your own shell, not by your program: send "
                   "`game ready \"WHY\" \"PLAN\"` from your shell yourself (the review deadline keeps running)")


def tag(ident: dict | None) -> str:
    """The source tag of a request's identity (core/deploys.from_headers; None: no identity headers)."""
    if not ident:
        return "program_raw"
    proc = ident.get("proc") or {}
    return "agent" if proc.get("interactive") is True else "program"


def review_allowed(policy: str, seat_mode: str, tag: str) -> bool:
    """May a review with source `tag` be accepted from a seat in `seat_mode` ("model", "oracle", "builtin") under
    `policy` ("shell" | "seat")? seat, or a built-in player: always; shell: only from the agent's own shell."""
    if policy not in POLICIES:
        raise ValueError(f"review policy must be one of {POLICIES}, not {policy!r}")
    if policy == "seat" or seat_mode != "model":
        return True
    return tag == "agent"


_CURRENT = object()


def review_refusal(seat_state, policy: str, ident=_CURRENT) -> str | None:
    """READY_SHELL_MSG when this review request must be refused, else None. `ident` defaults to the identity of the
    request being handled (core/deploys.current(), bound by the HTTP layer); None = no identity headers."""
    if ident is _CURRENT:
        from .deploys import current                 # core/deploys.py imports this module
        ident = current()
    mode = getattr(seat_state, "mode", "model")
    return None if review_allowed(policy, mode, tag(ident)) else READY_SHELL_MSG


__all__ = ["tag", "review_allowed", "review_refusal", "POLICIES", "TAGS", "READY_SHELL_MSG"]
