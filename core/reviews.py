"""Review rule (the lead's decision 10-21, rule 3: a review is written by the model itself). A model seat's review
(realtime `game ready "WHY" "PLAN"` in a review window, turn-based `game ready` after each action) is accepted only
when it comes from the agent's own tool call (core/sources.py tag "agent"; review.source = shell, the default); a
program's is refused (403, program_message) and the seat may send it again itself within the window. The window still
resumes the world at its deadline with no score penalty, and a seat that never sent an accepted review is recorded as
missing. The text itself is not checked. Built-in players (PLAYER_MODE oracle / builtin) are platform programs, never
refused.
"""
from __future__ import annotations

import re

_UNIT = re.compile(r"(?:after (?:each|every) ([a-z][a-z -]{1,24}?) the world freezes|"
                   r"freezes after (?:each|every) ([a-z][a-z-]{1,24}))")


def unit_noun(decl: dict, protocol: str) -> str:
    """What a review follows, for the messages: turn-based "action"; realtime, the scoring unit the sport names in its
    own text ("after each point the world freezes"; = framework/task/rules.unit_noun, the instruction's word), else
    "scoring unit"."""
    if protocol == "turn":
        return "action"

    def texts(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from texts(v)
        elif isinstance(x, list):
            for v in x:
                yield from texts(v)
    for sec in (decl.get("spec") or {}, *[v for k, v in decl.items() if k not in ("spec", "deviations", "exploits")],
                decl.get("deviations") or []):
        for v in texts(sec):
            m = _UNIT.search(v)
            if m:
                return (m.group(1) or m.group(2)).strip()
    return "scoring unit"


def program_message(unit: str) -> str:
    return (f"Reviews must be written by you, not by your programs: think about the {unit} and send `game ready` "
            "yourself.")


__all__ = ["unit_noun", "program_message"]
