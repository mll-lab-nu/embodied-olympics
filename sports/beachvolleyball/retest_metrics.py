"""beachvolleyball: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric / num / den names).

features(final, events, seat) reads world/final.json sport_fields: `order` (the two sides; robots 0, 1 are the first
one's, 2, 3 the other's), `points` (winner side, server robot) and `falls` (per side; recorded since the re-test, None
before), and the World's events (touch: robot; cross: inside the crossing space; t: the world's time, a rally's
events up to its point's t). A possession is a run of one side's touches; the service's is not counted.
drill_features(drill, rows) pools final.json drill.rows (drill.py: serve served / over_net / legal, receive received /
over_net). Never imported by the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport
isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = True


def _fields(final: dict) -> dict:
    return final.get("sport_fields") or final


def possessions(events: list, points: list, order: list) -> list[dict]:
    """Each rally's possessions after the service, in order: {"side", "touches" (robots), "over" (the ball then crossed
    the net inside the crossing space)}."""
    def side(i) -> str:
        return order[0] if int(i) < 2 else order[1]

    out, ev, k = [], sorted((e for e in events if isinstance(e, dict) and "t" in e), key=lambda e: e["t"]), 0
    for p in points:
        owner, cur, served = None, None, False
        while k < len(ev) and ev[k]["t"] <= p["t"] + 1e-9:
            e = ev[k]
            k += 1
            if e.get("kind") == "touch" and e.get("robot") is not None:
                s = side(e["robot"])
                if s != owner:
                    owner = s
                    cur = {"side": s, "touches": [int(e["robot"])], "over": False} if served else None
                    if cur is not None:
                        out.append(cur)
                    served = True
                elif cur is not None:
                    cur["touches"].append(int(e["robot"]))
            elif e.get("kind") == "cross" and e.get("inside") and cur is not None:
                cur["over"] = True
    return out


def features(final: dict, events: list, seat: str) -> dict:
    sf = _fields(final)
    order, points = sf.get("order") or [], sf.get("points") or []
    if len(order) < 2 or not points:
        return {}
    me = seat if seat in order else order[0]
    falls = (sf.get("falls") or {}).get(me) if isinstance(sf.get("falls"), dict) else None
    mine = [x for x in possessions(events, points, order) if x["side"] == me]
    opp_serves = [p for p in points if p.get("server") is not None and (order[0] if p["server"] < 2 else order[1]) != me]
    return {"points": len(points), "won": sum(1 for p in points if p.get("winner") == me),
            "falls": falls, "stays_up": None if falls is None else falls == 0,
            "possessions": len(mine), "over_ok": sum(1 for x in mine if x["over"]),
            "both_touched": sum(1 for x in mine if len(set(x["touches"])) > 1),
            "opp_serves": len(opp_serves), "sideout_won": sum(1 for p in opp_serves if p.get("winner") == me)}


def drill_features(drill: str, rows: list) -> dict:
    rows = [r for r in rows or [] if isinstance(r, dict)]
    out = {"units": len(rows), "over_net": sum(1 for r in rows if r.get("over_net"))}
    if drill == "serve":
        out.update(served=sum(1 for r in rows if r.get("served")), legal=sum(1 for r in rows if r.get("legal")))
    elif drill == "receive":
        out.update(received=sum(1 for r in rows if r.get("received")),
                   received_over=sum(1 for r in rows if r.get("received") and r.get("over_net")))
    return out
