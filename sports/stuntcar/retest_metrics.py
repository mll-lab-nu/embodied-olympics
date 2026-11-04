"""stuntcar: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields `results` (2 practice runs + 3 scored runs, each
with its `jumps`: cleared, trick, turns, execution, fail, sink_m_s, content.axis_changes / combo_turns). Only the
scored runs count. A jump LANDED: cleared with no fail; SOFT: landed, touchdown sink <= 3 m/s, execution >= 7.
Never imported by the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework.
"""
from __future__ import annotations

NEEDS_EVENTS = False


def _family(trick: str) -> str:
    return str(trick or "none").split("_")[0]


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    runs = [r for r in sf.get("results") or [] if not r.get("practice")]
    if not runs:
        return {}
    jumps = [j for r in runs for j in r.get("jumps") or []]
    landed = [j for j in jumps if j.get("cleared") and not j.get("fail")]
    soft = [j for j in landed if abs(float(j.get("sink_m_s") or 0)) <= 3.0 and float(j.get("execution") or 0) >= 7]
    fams = {_family(j.get("trick")) for j in landed}
    c = lambda j, k: float((j.get("content") or {}).get(k) or 0)  # noqa: E731
    return {
        "jumps": len(jumps), "landed": len(landed), "soft": len(soft),
        "rotation_landed": any(int(j.get("turns") or 0) >= 1 for j in landed),
        "families_landed": len(fams), "two_families": len(fams) >= 2,
        "multi_or_axis": any(int(j.get("turns") or 0) >= 2 or c(j, "axis_changes") >= 1 for j in landed),
        "combo": any((c(j, "axis_changes") >= 1 and int(j.get("turns") or 0) >= 2) or c(j, "combo_turns") >= 1
                     for j in landed),
        "total": sf.get("total"),
    }
