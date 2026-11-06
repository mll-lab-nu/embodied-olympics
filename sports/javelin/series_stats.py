"""javelin's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py; A4
PERSIST, D1 SERIESFEED): every trial of the seat's final as the officials measured it (mark, foul, the release, the
landing), its best mark, the rounds' winds, and its robot's gripper timing errors, power and self-collision, from the
world's final.json. Cheap: no replay. The seat throws alone: no other athlete, no place."""
from __future__ import annotations

TRIAL_FIELDS = ("round", "mark", "foul", "release", "landing", "part", "flight_s")   # what the officials measure
TOP_PUBLIC = ("winds", "reference_m")


def _trials(sf: dict) -> list:
    return [{k: t[k] for k in TRIAL_FIELDS if k in t} for t in (sf.get("trials") or []) if isinstance(t, dict)]


def series_stats(ctx: dict) -> dict:
    """The seat's final: each of its trials as measured, its marks and its best."""
    final = ctx.get("final") or {}
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else {}
    trials = _trials(sf)
    out: dict = {"trials": trials}
    if trials:
        marks = [t.get("mark") for t in trials]
        out.update({"marks": marks, "best": max((m for m in marks if m is not None), default=0.0)})
    if "reference_m" in sf:
        out["reference_m"] = sf["reference_m"]
    return out


# the world events a seat reads after the match (framework/run/series_feed.py public_events): each trial's mark
PUBLIC_EVENTS = {"trial"}


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (D1 SERIESFEED), an allow-list: every trial as measured (mark,
    foul, release, landing), the rounds' winds and the reference mark; of its robot its gripper timing errors, its
    power and its self-collision. A new world field reaches no seat until it is listed here."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you = ctx.get("you_side") or ctx.get("you")
    out = {k: sf[k] for k in TOP_PUBLIC if k in sf}
    if "trials" in sf:
        out["trials"] = _trials(sf)
    bib = (sf.get("bibs") or {}).get(you)
    if bib is not None:
        jit = (sf.get("release_jitter_s") or {}).get(str(bib))
        if jit is not None:
            out["release_jitter_s"] = jit
    for k in ("power", "self_collision"):
        v = (sf.get(k) or {}).get(you)
        if v is not None:
            out[k] = {you: v}
    return out
