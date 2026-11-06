"""tabletennis_g1: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields (Match.final_fields): `points` (winner / loser /
server as the world's side "A" / "B", `hits` = the strokes of the point: the serve, then the paddle contacts in turn,
server first; `how`; `let`) and `robots` (falls, keyed by the seat names: "A", "B" or "opponent"). Never imported by the
simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = False


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    me = "A" if seat == "A" else "B"
    points = [p for p in sf.get("points") or [] if not p.get("let")]
    if not points:
        return {}
    touches = incoming = returns = receives = receives_ok = serves = serves_legal = rally3 = 0
    for p in points:
        h, srv, loser = int(p.get("hits") or 0), p.get("server"), p.get("loser")
        fault = str(p.get("how") or "").startswith("serve_fault")
        mine = (h + 1) // 2 if srv == me else h // 2          # my strokes of the point (the server strikes 1, 3, ...)
        theirs = h - mine
        last = None if h == 0 else (srv if h % 2 else ("B" if srv == "A" else "A"))   # who struck last
        bad_last = last is not None and loser == last           # the last stroke went out / into its own half
        incoming += theirs - (1 if last != me and bad_last else 0)
        t = mine - (1 if srv == me and mine else 0)             # my strokes at an incoming ball (not my serve)
        touches += t
        returns += t - (1 if last == me and bad_last and t else 0)
        if srv == me:
            serves += 1
            serves_legal += not fault
        elif h >= 1 and not fault:
            receives += 1
            receives_ok += h >= 3 or (h == 2 and loser != me)    # the serve came back onto its table
        rally3 += h >= 3
    falls = ((sf.get("robots") or {}).get(seat) or {}).get("falls")
    return {
        "points_n": len(points), "falls": falls, "no_fall": None if falls is None else falls == 0,
        "touches": touches, "incoming": incoming, "returns": returns,
        "receives_ok": receives_ok, "receives": receives,
        "serves": serves, "serves_legal": serves_legal,
        "rally3_points": rally3,
    }
