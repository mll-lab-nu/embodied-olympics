"""drone's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py; PERSIST4,
Chi 11-03): the referee's result of each of the seat's flights (round, finished, finish time, gates passed of the
total, laps, why it ended, what it hit, the split time at each gate) and its standing (flights, finished flights, best
times, best gates), from the world's final.json event summary. Cheap: no replay. In a heat format the other drones'
results are public (the referee's results of the heat); they are listed per side as "opponent"."""
from __future__ import annotations

FLIGHT_FIELDS = ("round", "finished", "finish_time_s", "gates_passed", "gates_total", "laps_completed",
                 "last_gate_time_s", "reason", "hit", "disqualified", "start_slot")
STANDING_FIELDS = ("flights", "finished", "course_progress", "best_time_s", "second_time_s", "third_time_s", "best_gates",
                   "warnings")                      # course_progress: revision 22 (the best flight's, the racing score)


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


SCORE_LABEL = {"label": "course progress", "label_zh": "赛道进度"}   # sport.toml [score] label / label_zh


def score_label(ctx: dict) -> dict | None:
    """What the match's score is, for a page that shows it (Chi 11-05, PR #704 Q3): format racing scores the best
    flight's course progress (a finish 1 + (180 s - time) / 180 s, else below 1), which orders flights but is no
    share or ratio, so it is shown as "course progress" with the finished flights next to it. None in the shared
    formats (their score counts heat wins or points)."""
    ev = _event(ctx)
    if ev.get("kind") not in (None, "single"):
        return None
    st = (ev.get("standings") or {}).get(ctx.get("you_side") or "A") or {}
    n, done = st.get("flights"), st.get("finished")
    if not isinstance(n, int) or not isinstance(done, int):
        return dict(SCORE_LABEL)
    return {**SCORE_LABEL, "beside": f"finished flights {done} of {n}", "beside_zh": f"完成 {done}/{n} 轮"}


# the world events a seat reads after the match (framework/run/series_feed.py public_events): the referee's results
PUBLIC_EVENTS = {"gate", "flight_end", "heat", "midair"}
TOP_PUBLIC = ("version", "kind", "level", "event_over")
EVENT_PUBLIC = ("version", "kind", "level", "seats", "over")
HEAT_PUBLIC = ("number", "end", "winner")
RESULT_PUBLIC = FLIGHT_FIELDS + ("gate_times",)              # the timing screen's: every drone's
STANDING_PUBLIC = STANDING_FIELDS + ("times_s",)


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED / LEAKAUDIT, Chi 11-04), an allow-list: the
    event's referee results of every drone (flights, times, gate splits, gates, why each flight ended, standings: a
    race's timing screen). A new world field reaches no seat until it is listed here."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    out = {k: sf[k] for k in TOP_PUBLIC if k in sf}
    ev = sf.get("event")
    if isinstance(ev, dict):
        e2 = {k: ev[k] for k in EVENT_PUBLIC if k in ev}
        heats = []
        for h in ev.get("heats") or []:
            if isinstance(h, dict):
                h2 = {k: h[k] for k in HEAT_PUBLIC if k in h}
                h2["results"] = {seat: {k: r[k] for k in RESULT_PUBLIC if k in r}
                                 for seat, r in (h.get("results") or {}).items() if isinstance(r, dict)}
                heats.append(h2)
        e2["heats"] = heats
        e2["standings"] = {seat: {k: st[k] for k in STANDING_PUBLIC if k in st}
                           for seat, st in (ev.get("standings") or {}).items() if isinstance(st, dict)}
        out["event"] = e2
    return out
