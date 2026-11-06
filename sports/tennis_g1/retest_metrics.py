"""tennis_g1: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields (plugin.TennisG1.final_fields): `points` (per point
the winner / server as world sides "A" / "B", the referee's `how`, the rally's `hits`, `let`, and `robots` {side:
status} with each robot's cumulative `hits` and `falls` at the point's end), `serves` (per serve attempt: server,
serve_no, verdict good / fault / let / dropped, code), `robots` (per side name: falls). The re-test plays format
match as seat A (world side A; the platform's side is "opponent" in the per-side tables, "B" in the points). Never
imported by the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = False
OWN_STROKE_LOST = ("landed out", "did not land in", "into the net", "did not pass the net", "frame or handle",
                   "touched the ball twice", "touched its service again", "before it passed the net")


def features(final: dict, events: list, seat: str) -> dict:
    """Strokes from the referee's own count (a point's `hits`: the strokes it accepted, the serve's strike included;
    the strokes alternate from the server, so the server made ceil(h / 2) of them and the receiver floor(h / 2)); a
    robot's raw racket contacts (robots[].hits) also count dead-ball touches and are not used."""
    sf = final.get("sport_fields") or final
    me = "A" if seat in ("A", None) else str(seat)
    points = [p for p in sf.get("points") or [] if isinstance(p, dict)]
    if not points:
        return {}
    own_returns = own_returns_in = opp_strokes = rally3 = decided = recv = recv_ok = breaks = 0
    for p in points:
        h = p.get("hits") if isinstance(p.get("hits"), int) else 0
        srv = p.get("server")
        server_n, receiver_n = (h + 1) // 2, h // 2
        mine = (server_n - (1 if h else 0)) if srv == me else receiver_n     # the seat's strokes, its serve excluded
        theirs = receiver_n if srv == me else server_n                      # the opponent's, its serve included
        own_returns += mine
        opp_strokes += theirs
        how = str(p.get("how") or "")
        lost_own = p.get("loser") == me and mine > 0 and any(k in how for k in OWN_STROKE_LOST)
        own_returns_in += mine - (1 if lost_own else 0)
        if p.get("winner") is not None and not p.get("let"):
            decided += 1
            rally3 += 1 if h >= 3 else 0
            if srv not in (None, me):
                recv += 1
                recv_ok += 1 if receiver_n >= 1 else 0
                breaks += 1 if p.get("winner") == me else 0
    own_serves = [x for x in sf.get("serves") or [] if isinstance(x, dict) and x.get("server") == me
                  and x.get("verdict") in ("good", "fault")]
    falls = ((sf.get("robots") or {}).get(me) or {}).get("falls")
    return {
        "points": decided, "falls": falls, "no_fall": None if falls is None else falls == 0,
        "serves": len(own_serves), "serves_in": sum(1 for x in own_serves if x.get("verdict") == "good"),
        "returns": own_returns, "returns_in": own_returns_in, "opp_strokes": opp_strokes,
        "receives": recv, "receives_ok": recv_ok, "breaks": breaks,
        "rally3_points": rally3, "points_n": decided,
    }
