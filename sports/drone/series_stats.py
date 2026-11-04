"""drone's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py; PERSIST4,
Chi 11-03): the referee's result of each of the seat's flights (round, finished, finish time, gates passed of the
total, laps, why it ended, what it hit, the split time at each gate) and its standing (flights, finished flights, best
times, best gates), from the world's final.json event summary. Cheap: no replay. In a heat format the other drones'
results are public (the referee's results of the heat); they are listed per side as "opponent"."""
from __future__ import annotations

FLIGHT_FIELDS = ("round", "finished", "finish_time_s", "gates_passed", "gates_total", "laps_completed",
                 "last_gate_time_s", "reason", "hit", "disqualified", "start_slot")
STANDING_FIELDS = ("flights", "finished", "best_time_s", "second_time_s", "third_time_s", "best_gates", "warnings")


def _r(v):
    return round(v, 3) if isinstance(v, float) else v


def _event(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else final
    ev = (sf or {}).get("event")
    return ev if isinstance(ev, dict) else {}


def series_stats(ctx: dict) -> dict:
    you = ctx["you_side"]
    ev = _event(ctx)
    flights: dict = {}
    splits: dict = {}
    for n, h in enumerate(ev.get("heats") or [], 1):
        res = (h or {}).get("results") if isinstance(h, dict) else None
        for seat, r in sorted((res or {}).items()):
            if not isinstance(r, dict):
                continue
            who = "you" if seat == you else "opponent"
            row = {"heat": (h.get("number") if isinstance(h.get("number"), int) else n)}
            row.update({k: _r(r[k]) for k in FLIGHT_FIELDS if k in r and r[k] is not None})
            flights.setdefault(who, []).append(row)
            gt = r.get("gate_times")
            if who == "you" and isinstance(gt, list) and gt:
                splits[f"heat {row['heat']}"] = [_r(x) for x in gt[:200]]
    out: dict = {"flights": dict(sorted(flights.items(), key=lambda kv: kv[0] != "you"))}
    st = (ev.get("standings") or {}).get(you)
    if isinstance(st, dict):
        out["standing"] = {k: _r(st[k]) for k in STANDING_FIELDS if st.get(k) is not None}
    if splits:
        out["gate_times_s"] = splits
    for k in ("kind", "winner", "decided_by"):
        if ev.get(k) is not None:
            out[k] = ev[k]
    return out


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED, Chi 11-04): the event's referee results of every
    drone (flights, times, gates, why each flight ended, standings: public in a race) without the world's digests."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    return {k: v for k, v in sf.items() if k not in ("fingerprint", "final_hash")}
