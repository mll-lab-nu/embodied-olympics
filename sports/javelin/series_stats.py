"""javelin's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py; A4
PERSIST, D1 SERIESFEED): the final's standings and every trial as the officials measured it (mark, foul, the release,
the landing), the rounds' winds, and the seat's own robot (its trials, gripper timing errors, power and
self-collision), from the world's final.json. Cheap: no replay. The seat's athlete is the only seat in the final; the
other athletes are the platform's scripted robots, so their trial measurements are public (the officials announce
them) and their gripper timing errors and robot internals are not given."""
from __future__ import annotations

TRIAL_FIELDS = ("round", "bib", "mark", "foul", "release", "landing", "part", "flight_s")   # what the officials measure
TOP_PUBLIC = ("standings", "winds", "field_level", "reference_m")


def _own(sf: dict, you: str):
    bib = (sf.get("bibs") or {}).get(you)
    return bib, (str(bib) if bib is not None else None)


def _trials(sf: dict) -> list:
    return [{k: t[k] for k in TRIAL_FIELDS if k in t} for t in (sf.get("trials") or []) if isinstance(t, dict)]


def series_stats(ctx: dict) -> dict:
    """The seat's own final: its bib, place, best and marks, each of its trials as measured, and the winner's best."""
    final = ctx.get("final") or {}
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else {}
    you = ctx.get("you_side") or ctx.get("you")
    bib, _ = _own(sf, you)
    st = [r for r in (sf.get("standings") or []) if isinstance(r, dict)]
    mine = next((r for r in st if r.get("bib") == bib), None)
    out: dict = {"bib": bib, "trials": [t for t in _trials(sf) if t.get("bib") == bib]}
    if mine:
        out.update({"rank": mine.get("rank"), "best": mine.get("best"), "marks": mine.get("marks"), "athletes": len(st)})
    if st:
        out["winner_best"] = max((r.get("best") or 0.0) for r in st)
    for k in ("field_level", "reference_m"):
        if k in sf:
            out[k] = sf[k]
    return out


# the world events a seat reads after the match (framework/run/series_feed.py public_events): each trial's mark
PUBLIC_EVENTS = {"trial"}


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (D1 SERIESFEED), an allow-list: the standings, every trial
    as measured (mark, foul, release, landing), the rounds' winds, the level and the reference mark; of the seat's own
    robot its bib, its gripper timing errors, its power and its self-collision. Not given: the other athletes' gripper
    timing errors. A new world field reaches no seat until it is listed here."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you = ctx.get("you_side") or ctx.get("you")
    bib, key = _own(sf, you)
    out = {k: sf[k] for k in TOP_PUBLIC if k in sf}
    if "trials" in sf:
        out["trials"] = _trials(sf)
    if bib is not None:
        out["bibs"] = {you: bib}
        jit = (sf.get("release_jitter_s") or {}).get(key)
        if jit is not None:
            out["release_jitter_s"] = {key: jit}
    for k in ("power", "self_collision"):
        v = (sf.get(k) or {}).get(you)
        if v is not None:
            out[k] = {you: v}
    return out
