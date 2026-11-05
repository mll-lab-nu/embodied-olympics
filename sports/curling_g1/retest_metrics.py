"""curling_g1: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields: `log` (every throw: team as side index, 0 = seat
A; release.fault, release.fell) and `ends` (team: the side that scored, -1 = blank). Never imported by the simulator
(tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = False


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    me = 0 if seat == "A" else 1
    own = [r for r in sf.get("log") or [] if r.get("team") == me]
    ends = sf.get("ends") or []
    if not own and not ends:
        return {}
    falls = sum(1 for r in own if (r.get("release") or {}).get("fell"))
    return {"throws_own": len(own), "legal_throws": sum(1 for r in own if not (r.get("release") or {}).get("fault")),
            "falls": falls, "no_fall": falls == 0, "ends_n": len(ends),
            "scoring_ends": sum(1 for e in ends if e.get("team") == me)}
