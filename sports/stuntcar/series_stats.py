"""stuntcar's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py;
PERSIST4, Chi 11-03): the referee's result of each run of the trick show (run, practice or scored, points, the trick,
turns, execution, why it failed, how it ended, what it hit, the air used and left) with each jump's measured flight
(cleared, difficulty and execution, rotation, rise and airtime, peak g, touchdown sink and roll), the event's total
and its success line, from the world's final.json. Cheap: no replay; the stunt car is alone on its course."""
from __future__ import annotations

RUN_FIELDS = ("run", "practice", "points", "trick", "turns", "execution", "fail", "end", "crash", "air_used_kg",
              "air_left_kg")
JUMP_FIELDS = ("jump", "cleared", "trick", "turns", "points", "dd", "execution", "fail", "roll_deg", "heading_err_deg",
               "max_height_m", "min_clearance_m", "peak_g", "sink_m_s", "airtime_s", "rise_m")


def _r(v):
    return round(v, 3) if isinstance(v, float) else v


def _plain(v) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def series_stats(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else final
    runs, jumps = [], []
    for r in (sf or {}).get("results") or []:
        if not isinstance(r, dict):
            continue
        runs.append({k: _r(r[k]) for k in RUN_FIELDS if k in r and _plain(r[k])})
        for j in r.get("jumps") or []:
            if isinstance(j, dict):
                row = {"run": r.get("run")}
                row.update({k: _r(j[k]) for k in JUMP_FIELDS if k in j and _plain(j[k])})
                jumps.append(row)
    out: dict = {"runs": runs}
    if jumps:
        out["jumps"] = jumps
    for k in ("format", "total", "success", "n_jumps", "skill_air_runs"):
        v = (sf or {}).get(k)
        if _plain(v) and v is not None:
            out[k] = _r(v)
    return out


# the world events a seat reads after the match (framework/run/series_feed.py public_events): the judges' calls
PUBLIC_EVENTS = {"airborne", "touchdown", "crash", "run_over"}
TOP_PUBLIC = ("version", "format", "level", "results", "total", "skill_air_runs", "success", "event_over", "n_jumps")


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED / LEAKAUDIT, Chi 11-04), an allow-list: the
    trick show's results (each run: its air, its jumps as the judges measured them, its points) and the event's
    total; the stunt car is alone on its course, so every run is the seat's own. A new world field reaches no seat
    until it is listed here."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    return {k: sf[k] for k in TOP_PUBLIC if k in sf} if isinstance(sf, dict) else {}
