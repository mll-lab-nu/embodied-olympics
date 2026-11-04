"""soccer_hsl: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads only world/final.json: `summary.stats` per robot (A1-A3 / B1-B3: distance_m,
falls, get_ups, incapable, touches, ...), `summary.goals`, `steps`, the seat's applied acts. The program plays team
A of format match (the platform's scripted team or the practice player is B). Never imported by the simulator
(tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport isolation).
"""
from __future__ import annotations

DT = 0.02                       # the World's control step (s)
NEEDS_EVENTS = False            # every metric comes from final.json


def _robots(stats: dict, team: str) -> list:
    return sorted(r for r in stats if r.startswith(team) and r[len(team):].isdigit())


def features(final: dict, events: list, seat: str) -> dict:
    sm = final.get("summary") or {}
    stats = sm.get("stats") or {}
    team = seat if seat in ("A", "B") else "A"
    other = "B" if team == "A" else "A"
    mine, theirs = _robots(stats, team), _robots(stats, other)
    if not mine:
        return {}

    def tot(rs, k):
        return sum(float((stats.get(r) or {}).get(k) or 0) for r in rs)
    steps = final.get("steps") or sm.get("steps") or 0
    minutes = steps * DT / 60.0
    falls = tot(mine, "falls")
    goals = sm.get("goals") or []
    scored = sum(1 for g in goals if g.get("team") == team and not g.get("own_goal"))
    touches, touches_opp = tot(mine, "touches"), tot(theirs, "touches")
    applied = ((final.get("seats") or {}).get(seat) or {}).get("applied") or 0
    fpm = falls / (minutes * len(mine)) if minutes else None
    return {
        "minutes": round(minutes, 2),
        "falls": falls, "get_ups": tot(mine, "get_ups"), "incapable": tot(mine, "incapable"),
        "falls_per_robot_min": None if fpm is None else round(fpm, 3),
        "stays_up": None if fpm is None else bool(fpm <= 0.3 and tot(mine, "incapable") == 0),
        "robots_walked_50m": sum(1 for r in mine if float((stats.get(r) or {}).get("distance_m") or 0) >= 50.0),
        "distance_m": round(tot(mine, "distance_m"), 1),
        "touches": touches, "touch_share": round(touches / (touches + touches_opp), 3) if touches + touches_opp else None,
        "scored": scored, "goals_for": sum(1 for g in goals if g.get("team") == team),
        "goals_against": sum(1 for g in goals if g.get("team") == other),
        "passes_completed": tot(mine, "passes_completed"), "penalties": tot(mine, "penalties"),
        "acts_per_robot_s": round(applied / (minutes * 60 * len(mine)), 2) if minutes else None,
    }
