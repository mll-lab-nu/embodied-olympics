"""javelin: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields: `bibs` (the seat's bib) and `trials` (every
athlete's trials as the officials judged them: mark, foul). Only the seat's own trials count. A trial is VALID when it
has a mark and no foul; STANDING when its foul is not a fall; a LEGAL RELEASE when its foul is none of: no release in
time, the throw's style (over the shoulder, along the axis, the back to the arc) or the power cap.
Never imported by the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework.
"""
from __future__ import annotations

import statistics

NEEDS_EVENTS = False
FALL = "the robot fell"
RELEASE_FOULS = ("no release", "not thrown over the shoulder", "not thrown along its axis", "back", "chest", "power")


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    bib = (sf.get("bibs") or {}).get(seat)
    own = [t for t in sf.get("trials") or [] if isinstance(t, dict) and bib is not None and t.get("bib") == bib]
    if not own:
        return {}
    foul = [str(t.get("foul") or "") for t in own]
    marks = [float(t["mark"]) for t, f in zip(own, foul) if not f and t.get("mark") is not None]
    cv = statistics.pstdev(marks) / statistics.mean(marks) if len(marks) >= 3 and statistics.mean(marks) > 0 else None
    return {
        "trials": len(own),
        "standing": sum(1 for f in foul if not f.startswith(FALL)),
        "legal_release": sum(1 for f in foul if not any(k in f for k in RELEASE_FOULS)),
        "valid": len(marks),
        "valid_mark": int(bool(marks)),
        "best": max(marks) if marks else None,
        "cv": cv,
        "consistent": int(cv is not None and cv <= 0.15),
    }
