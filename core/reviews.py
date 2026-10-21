"""Review rules (the lead's decision 10-21, rule 3: a review is written by the model itself). A model seat's review
(realtime `game ready "WHY" "PLAN"` in a review window, turn-based `game ready` after each action) is accepted only
when it comes from the agent's own tool call (core/sources.py tag "agent"; review.source = shell, the default) and
passes two mechanical, deterministic content checks at submission:

    too short   WHY and PLAN each hold at least MIN_CHARS letters or digits (after normalize)
    repeated    the review (WHY and PLAN, normalized) is not identical or near-identical to any review this seat had
                accepted earlier in the match: difflib similarity < SIMILARITY

No model judges a review. A refused review may be sent again within the window; the window still resumes the world at
its deadline with no score penalty, and a seat that never sent an accepted review is recorded as missing. Built-in
players (PLAYER_MODE oracle / builtin) are platform programs, never refused. The thresholds are core/taskspec.py
UNDECIDED review_min_chars and review_similarity (one place to change them).
"""
from __future__ import annotations

import difflib
import re

from . import taskspec

_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)
_UNIT = re.compile(r"(?:after (?:each|every) ([a-z][a-z -]{1,24}?) the world freezes|"
                   r"freezes after (?:each|every) ([a-z][a-z-]{1,24}))")


def normalize(text: str) -> str:
    """Lower case, every run of characters other than letters and digits one space, trimmed."""
    return _NON_WORD.sub(" ", str(text or "").lower()).strip()


def letters(text: str) -> int:
    """How many letters and digits a text holds."""
    return len(normalize(text).replace(" ", ""))


def similarity(a: str, b: str) -> float:
    """difflib's ratio of two normalized texts (deterministic; the quick upper bounds first)."""
    if a == b:
        return 1.0
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if m.real_quick_ratio() < taskspec.UNDECIDED["review_similarity"] or \
            m.quick_ratio() < taskspec.UNDECIDED["review_similarity"]:
        return round(m.quick_ratio(), 4)
    return round(m.ratio(), 4)


def text_of(why: str, plan: str) -> str:
    """A review's text as the repetition check compares it: WHY and PLAN, normalized."""
    return normalize(why) + " | " + normalize(plan)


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


def check(why: str, plan: str, earlier: list, unit: str) -> dict | None:
    """The content checks of one review against the seat's earlier accepted reviews (dicts with why / plan and
    after_unit or after_action): None when it passes, else {"code": review_too_short | review_repeated, "error": the
    message, ...details}."""
    need = int(taskspec.UNDECIDED["review_min_chars"])
    short = [name for name, x in (("WHY", why), ("PLAN", plan)) if letters(x) < need]
    if short:
        return {"code": "review_too_short", "short": short, "min_chars": need,
                "error": (f"{' and '.join(short)} {'is' if len(short) == 1 else 'are'} too short: WHY and PLAN must "
                          f"each say in your own words (at least {need} letters or digits each) why the {unit} went "
                          f"as it did and what you will change. Think about the {unit} and send `game ready \"WHY\" "
                          "\"PLAN\"` again before the review window closes.")}
    mine = text_of(why, plan)
    limit = float(taskspec.UNDECIDED["review_similarity"])
    for r in earlier:
        s = similarity(mine, text_of(r.get("why", ""), r.get("plan", "")))
        if s >= limit:
            where = ({"after_unit": r["after_unit"]} if "after_unit" in r else
                     {"after_action": r.get("after_action")})
            return {"code": "review_repeated", "similarity": s, "similar_to": where,
                    "error": (f"This review repeats one you sent earlier in this match (similarity {s:.2f}): each "
                              f"review must be new. Think about this {unit} and send `game ready \"WHY\" \"PLAN\"` "
                              "again before the review window closes.")}
    return None


__all__ = ["normalize", "letters", "similarity", "text_of", "unit_noun", "program_message", "check"]
