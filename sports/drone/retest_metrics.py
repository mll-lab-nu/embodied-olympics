"""drone: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

The re-test of the drone IS the training-ground drill `trial` (drill.py): every unit is one fixed circuit flown twice
(RCB_DRILL=trial, RCB_DRILL_CASE = the circuit). features(final, events, seat) counts the unit's flights from
world/final.json `drill.rows` (finished, gates_passed, progress, end, hit, crashed). Never imported by the simulator
(tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = False


def _rows(final: dict) -> list:
    d = final.get("drill") or (final.get("sport_fields") or {}).get("drill") or {}
    return [r for r in d.get("rows") or [] if isinstance(r, dict)]


def features(final: dict, events: list, seat: str) -> dict:
    rows = _rows(final)
    if not rows:
        return {}
    shutter = sum(1 for r in rows if str(r.get("hit") or "").startswith("shutter"))
    return {
        "flights": len(rows),
        "gate1": sum(1 for r in rows if int(r.get("gates_passed") or 0) >= 1),
        "lap1": sum(1 for r in rows if float(r.get("progress") or 0) >= 1 / 3 - 1e-6 or r.get("finished")),
        "finished": sum(1 for r in rows if r.get("finished")),
        "no_crash": sum(1 for r in rows if not r.get("crashed")),
        "no_shutter_hit": len(rows) - shutter,
    }


def drill_features(drill: str, rows: list) -> dict:
    return features({"drill": {"rows": rows}}, [], "A")
