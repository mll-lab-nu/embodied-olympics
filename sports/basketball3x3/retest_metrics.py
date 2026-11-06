"""basketball3x3: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields: summary.stats (the world's box score per robot:
fga, fgm, falls, distance_m, ...; robots A1-A3 / B1-B3, the seat's team = its letter) and summary.stops (the
referee's stoppages). Never imported by the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework
(sport isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = False
OWN_CHECK_BALLS = 8                 # D2: 16 check balls, 8 for each team in turn (a replayed one is not counted)


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    summ = sf.get("summary") or {}
    stats = summ.get("stats") or {}
    if not isinstance(stats, dict) or not stats:
        return {}
    me = str(seat)[:1]
    own = {r: s for r, s in stats.items() if isinstance(s, dict) and r[:1] == me}
    opp = {r: s for r, s in stats.items() if isinstance(s, dict) and r[:1] != me}

    def tot(rows, k):
        return sum(int(s.get(k) or 0) for s in rows.values())
    falls = [int(s.get("falls") or 0) for s in own.values()]
    walked = sum(float(s.get("distance_m") or 0.0) for s in own.values())
    played = (sf.get("check_balls") or {}).get("played")
    return {
        "falls_max": max(falls) if falls else None,
        "stays_up": None if not falls else max(falls) <= 2,
        "walked_m": round(walked, 2),
        "fga": tot(own, "fga"), "fgm": tot(own, "fgm"),
        "opp_fga": tot(opp, "fga"), "opp_fgm": tot(opp, "fgm"),
        "own_check_balls": OWN_CHECK_BALLS if played == 16 else (played or 0) // 2,
        "points": (sf.get("score") or {}).get(me),
    }
