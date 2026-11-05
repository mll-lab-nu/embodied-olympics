"""baseball's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py):
per side ("you" / "opponent"), batting (plate appearances, hits, walks, strikeouts, runs; the pitches faced, swung at
and put in play) and pitching (pitches, strike rate); per half-inning, who batted, its runs and how it ended. From the
world's final.json (`pitches`, `decisions`, `game`), no replay. feed_fields: the public and own part of final.json
sport_fields (A4-persist, D1-feed; Chi 11-04)."""
from __future__ import annotations

STRIKES = ("called_strike", "swinging_strike", "foul", "foul_tip", "in_play")   # the umpire's strikes (a ball in play too)


def _fields(ctx: dict) -> dict:
    f = ctx.get("final") or {}
    sf = f.get("sport_fields")
    return sf if isinstance(sf, dict) else f


def series_stats(ctx: dict) -> dict:
    final = _fields(ctx)
    you = ctx["you_side"]
    side = lambda x: None if x is None else ("you" if x == you else "opponent")   # single: the other is "opponent" / "B"
    bat = {w: {"pitches_faced": 0, "swings": 0, "in_play": 0} for w in ("you", "opponent")}
    pitch = {w: {"pitches": 0, "strikes": 0} for w in ("you", "opponent")}
    for p in final.get("pitches") or []:
        b = side(p.get("batting")) if isinstance(p, dict) else None
        if b is None:
            continue
        f = "opponent" if b == "you" else "you"                  # the fielding side threw it
        bat[b]["pitches_faced"] += 1
        bat[b]["swings"] += bool(p.get("swung"))
        bat[b]["in_play"] += p.get("result") == "in_play"
        pitch[f]["pitches"] += 1
        pitch[f]["strikes"] += p.get("result") in STRIKES
    for name, st in (final.get("stats") or {}).items():        # the box score per batting side
        w = side(name)
        if w is None or not isinstance(st, dict):
            continue
        for k in ("plate_appearances", "hits", "walks", "hbp", "runs"):
            if isinstance(st.get(k), (int, float)):
                bat[w][k] = st[k]
        bat[w]["strikeouts"] = int((st.get("outs") or {}).get("strikeout", 0))
    for w in pitch.values():
        w["strike_rate"] = round(w["strikes"] / w["pitches"], 3) if w["pitches"] else None
    halves, cur = [], None
    for d in final.get("decisions") or []:
        if not isinstance(d, dict):
            continue
        key = (d.get("inning"), d.get("top"))
        if cur is None or cur["key"] != key:
            cur = {"key": key, "inning": d.get("inning"), "top": d.get("top"), "batting": None, "runs": 0, "ended": None}
            halves.append(cur)
        if d.get("kind") == "run":
            cur["runs"] += 1
        elif d.get("kind") == "half_over":
            cur["ended"], cur["batting"] = d.get("text"), side(d.get("who"))
    return {"batting": bat, "pitching": pitch,
            "half_innings": [{k: h[k] for k in ("inning", "top", "batting", "runs", "ended")} for h in halves],
            "runs": {side(s): r for s, r in (final.get("runs") or {}).items()}}


# the world events a seat reads after the match (framework/run/series_feed.py public_events): what a spectator sees of
# the robots (a fall, a robot standing up again, two robots bumping); not the ball's touches, releases, slips and
# catches (their speeds are the world's truth: the umpire's decisions say what came of them)
PUBLIC_EVENTS = {"unit_over", "match_over", "fall", "up", "bump"}
# the referee's public facts: the score, the game's state, the umpire's decisions (its log, with the rules), the box
# score per batting side, the umpire's own errors and the opponent's level
PUBLIC = ("runs", "game", "decisions", "stats", "umpire_errors", "level")
OWN = ("power", "walker_usage")        # per side (power: under "sides"): this seat's side only
PITCH_PUBLIC = ("k", "inning", "batting", "result", "swung")   # a pitch the other side threw: the umpire's call only


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED, Chi 11-04): the referee's public facts (PUBLIC),
    this seat's own entries (its robots' power and leg usage), every pitch its own side threw in full and the other
    side's pitches only as the umpire called them (no speed, crossing point or zone value, which are the world's
    truth); never the platform opponent's record (`opponent`: its refusals and throws) nor the robots' self-collision
    record (per robot slot, both sides)."""
    sf = (ctx.get("final") or {}).get("sport_fields")
    if not isinstance(sf, dict):
        return {}
    you = ctx["you_side"]
    out = {k: sf[k] for k in PUBLIC if k in sf}
    for k in OWN:
        v = sf.get(k)
        if k == "power" and isinstance(v, dict):
            sides = v.get("sides") or {}
            out[k] = {"cap_w": v.get("cap_w"), "sides": {you: sides[you]} if you in sides else {}}
        elif isinstance(v, dict) and you in v:
            out[k] = {you: v[you]}
    pitches = []
    for p in sf.get("pitches") or []:
        if isinstance(p, dict):
            mine = p.get("batting") is not None and p.get("batting") != you      # thrown by this seat's side
            pitches.append(p if mine else {k: p[k] for k in PITCH_PUBLIC if k in p})
    if pitches:
        out["pitches"] = pitches
    return out
