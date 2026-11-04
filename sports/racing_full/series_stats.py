"""racing_full's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py):
format race (racing-full-5). From the world's final.json only (cheap, no replay): the race's classification (public:
the timing screen every team sees), your own row of it, your lap times, and every referee call that involved your car
(contacts and who was blamed and why, penalties, track-limit calls, black-and-white and blue flags, weaving, retiring)
with its race time. The other cars' calls are public too (race control publishes every decision); they are counted
per car, not listed. Other formats: their referee results, as final.json has them."""
from __future__ import annotations

ROW_FIELDS = ("place", "car", "number", "grid", "status", "why", "laps", "race_time_s", "penalties_s", "total_s",
              "best_lap_s", "classified", "points", "track_limits", "at_fault_contacts", "distance_m")
MAX_CALLS = 400


def _r(v):
    return round(v, 3) if isinstance(v, float) else v


def _fields(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else final
    return sf if isinstance(sf, dict) else {}


def series_stats(ctx: dict) -> dict:
    you = ctx.get("you_side") or ctx.get("you")
    sf = _fields(ctx)
    rows = [r for r in sf.get("classification") or [] if isinstance(r, dict)]
    if not rows:                                   # time_trial / passing: the referee's results as they are
        return {"format": (sf.get("config") or {}).get("fmt"), "results": sf.get("results") or []}
    res = [r for r in sf.get("results") or [] if isinstance(r, dict)]
    calls = [c for r in res for c in (r.get("calls") or []) if isinstance(c, dict)]
    mine = [{k: _r(v) for k, v in c.items() if not isinstance(v, (dict, list))} for c in calls
            if you in (c.get("car"), c.get("other"))]       # a call's own numbers (e.g. a contact's gap and moves)
    per_car: dict = {}
    for c in calls:
        if c.get("type") == "finished":
            continue
        per_car.setdefault(str(c.get("car")), {}).setdefault(str(c.get("type")), 0)
        per_car[str(c.get("car"))][str(c.get("type"))] += 1
    own = next((r for r in rows if r.get("car") == you), None)
    laps = [_r(x) for x in (own or {}).get("lap_times_s") or []]
    end = res[-1] if res else {}
    return {"format": "race",
            "you": you,
            "your_result": {k: _r(own[k]) for k in ROW_FIELDS if own and k in own},
            "your_lap_times_s": laps,
            "your_calls": mine[:MAX_CALLS],
            "classification": [{k: _r(r[k]) for k in ROW_FIELDS if k in r} for r in rows],
            "calls_per_car": per_car,
            "race": {"why_it_ended": end.get("why"), "time_s": _r(end.get("time_s")),
                     "green_s": _r(end.get("t_green_s")), "chequered_s": _r(end.get("t_chequered_s"))}}
