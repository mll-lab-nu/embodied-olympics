"""badminton_g1: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields: `points` (winner / server / fault as side index,
0 = seat A), `shots` (point, side, serve), `falls`, `feet_moved_m` (per point [side 0, side 1]). Never imported by
the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = False


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    me = 0 if seat == "A" else 1
    points = sf.get("points") or []
    shots = sf.get("shots") or []
    if not points:
        return {}
    by_point: dict = {}
    for s in shots:
        by_point.setdefault(s.get("point"), []).append(s)
    opp_shots = sum(1 for s in shots if s.get("side") != me)
    own_returns = sum(1 for s in shots if s.get("side") == me and not s.get("serve"))
    recv = [p for p in points if p.get("server") is not None and p.get("server") != me and not p.get("let")]
    recv_ok = sum(1 for p in recv if any(s.get("side") == me for s in by_point.get(p.get("point"), [])))
    serves = [p for p in points if p.get("server") == me and not p.get("let")]
    serve_faults = sum(1 for p in serves if p.get("fault") == me
                       and len(by_point.get(p.get("point"), [])) <= 1)
    rallies3 = sum(1 for p in points if len(by_point.get(p.get("point"), [])) >= 3)
    feet = [fm[me] for fm in (sf.get("feet_moved_m") or []) if isinstance(fm, (list, tuple)) and len(fm) > me]
    falls = (sf.get("falls") or {}).get(seat)
    return {
        "points": len(points), "falls": falls, "no_fall": None if falls is None else falls == 0,
        "feet_moved_mean_m": round(sum(feet) / len(feet), 3) if feet else None,
        "returns": own_returns, "opp_shots": opp_shots,
        "receives_ok": recv_ok, "receives": len(recv),
        "serves": len(serves), "serves_legal": len(serves) - serve_faults,
        "rally3_points": rallies3, "points_n": len(points),
    }
