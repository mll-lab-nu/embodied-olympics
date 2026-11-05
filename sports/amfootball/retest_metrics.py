"""amfootball: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json `summary.stats` per robot (A1-A8 / B1-B8: run_m, completions,
catches, tackles, fumbles, recoveries, falls, touchdowns, ...) and `summary.team_stats` (first_downs, fumbles,
...). The program plays team A of format match. Never imported by the simulator (tools/sportlib.py NOT_IN_SIM);
imports nothing of the framework.
"""
from __future__ import annotations

NEEDS_EVENTS = False


def features(final: dict, events: list, seat: str) -> dict:
    sm = final.get("summary") or (final.get("sport_fields") or {}).get("summary") or {}
    stats = sm.get("stats") or {}
    team = seat if seat in ("A", "B") else "A"
    mine = sorted(r for r in stats if r.startswith(team) and r[len(team):].isdigit())
    if not mine:
        return {}

    def tot(k):
        return sum(float((stats.get(r) or {}).get(k) or 0) for r in mine)
    ts = (sm.get("team_stats") or {}).get(team) or {}
    falls = tot("falls")
    return {
        "falls": falls, "falls_per_robot": round(falls / len(mine), 2), "run_m": round(tot("run_m"), 1),
        "robots_moved_50m": sum(1 for r in mine if float((stats.get(r) or {}).get("run_m") or 0) >= 50.0),
        "completions": max(tot("completions"), float(ts.get("completions") or 0)), "catches": tot("catches"),
        "tackles": tot("tackles"), "fumbles": tot("fumbles"), "recoveries": tot("recoveries"),
        "touchdowns": max(tot("touchdowns"), float(ts.get("touchdowns") or 0)),
        "first_downs": ts.get("first_downs"), "plays": ts.get("plays"), "turnovers": ts.get("turnovers"),
        "fouls": tot("fouls"),
    }
