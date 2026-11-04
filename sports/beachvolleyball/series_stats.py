"""beachvolleyball's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py):
per rally who won it, which side served, whether the service was a fault and how the referee ended it (rule, why); per
side the rallies won, the services and the service faults. From the world's final.json (`sport_fields` points, order),
no replay. feed_fields: the public and own part of final.json sport_fields."""
from __future__ import annotations

# the world events a seat reads after the match (framework/run/series_feed.py public_events): the referee's calls and
# the ball's public path (where it crossed the net, where it landed); never a touch (the robot, part and contact point)
PUBLIC_EVENTS = {"unit_over", "match_over", "fall", "get_up", "cross", "land"}
PUBLIC = ("points", "order")                    # the referee's rallies (winner, rule, why, server, fault, score)
OWN_BY_SIDE = ("walker_usage",)                 # per side: this seat's side only


def _side(ctx: dict) -> str:
    you = ctx.get("you_side") or ctx.get("you")
    return str(you)


def _team(sf: dict) -> dict:
    """Robot index -> side: robots 0 and 1 play for order[0], 2 and 3 for order[1]."""
    order = list(sf.get("order") or [])
    return {r: order[r // 2] for r in range(2 * len(order))}


def series_stats(ctx: dict) -> dict:
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    you, team = _side(ctx), _team(sf)
    who = {s: ("you" if s == you else "opponent") for s in set(team.values())}
    rallies, won, served, faults = [], {"you": 0, "opponent": 0}, {"you": 0, "opponent": 0}, {"you": 0, "opponent": 0}
    for p in sf.get("points") or []:
        if not isinstance(p, dict):
            continue
        w, s = who.get(p.get("winner")), who.get(team.get(p.get("server")))
        if w:
            won[w] += 1
        if s:
            served[s] += 1
            faults[s] += bool(p.get("service_fault"))
        rallies.append({"won_by": w, "server": s, "service_fault": bool(p.get("service_fault")),
                        "rule": p.get("rule"), "why": p.get("why"), "t": p.get("t")})
    return {"rallies": rallies, "won": won, "served": served, "service_faults": faults}


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED): the referee's public facts (every rally: winner,
    rule, why, server, service fault, score; the sides' order) and this seat's own entries (its side's walker usage,
    its side's power and its own robots' self-collision record; the power caps are the rule's). Never the other side's
    power, walker usage or self-collision, and never the wind's true value (the seats only see the windsocks)."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you, team = _side(ctx), _team(sf)
    out = {k: sf[k] for k in PUBLIC if k in sf}
    for k in OWN_BY_SIDE:
        v = sf.get(k)
        if isinstance(v, dict) and you in v:
            out[k] = {you: v[you]}
    pw = sf.get("power")
    if isinstance(pw, dict):
        sides = pw.get("sides") or {}
        out["power"] = {"cap_w": pw.get("cap_w"), "sides": {you: sides[you]} if you in sides else {}}
    sc = sf.get("self_collision")
    if isinstance(sc, dict):
        mine = {f"r{r}" for r, s in team.items() if s == you}
        out["self_collision"] = {k: v for k, v in sc.items() if k in mine}
    return out
