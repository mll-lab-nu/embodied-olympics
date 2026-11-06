"""billiards_g1: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields `shots` (the referee's log: player, foul, potted,
call, void; eightball: seat A is player 0, duel: seat B player 1). A void shot (the physics engine's, D10) counts for
nobody. Never imported by the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport
isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = False
FELL = "the robot fell"                     # eightball.stroke_fault: "shot clock: the robot fell (WPA 3.14)"


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    shots = [s for s in (sf.get("shots") or []) if isinstance(s, dict) and not s.get("void")]
    if not shots:
        return {}
    me = 1 if seat == "B" else 0
    mine = [s for s in shots if s.get("player") == me]
    legal = [s for s in mine if not s.get("foul")]
    falls = sum(1 for s in mine if FELL in str(s.get("foul") or ""))
    runs2, visit = 0, 0                      # visits (own shots in a row) potting >= 2 balls legally
    for s in shots + [{"player": None}]:
        if s.get("player") == me:
            visit += 0 if s.get("foul") else len(s.get("potted") or [])
            continue
        runs2 += visit >= 2
        visit = 0
    safeties = safety_ok = 0                 # own legal safeties, and those after which the opponent fouls or pots none
    for i, s in enumerate(shots):
        if s.get("player") != me or s.get("foul") or s.get("call") != "safety":
            continue
        nxt = next((t for t in shots[i + 1:] if t.get("player") != me), None)
        if nxt is None:
            continue
        safeties += 1
        safety_ok += bool(nxt.get("foul")) or not nxt.get("potted")
    return {"shots": len(mine), "legal": len(legal), "falls": falls, "no_fall": falls == 0,
            "pots_legal": sum(len(s.get("potted") or []) for s in legal), "runs2": runs2,
            "safeties": safeties, "safety_ok": safety_ok}
