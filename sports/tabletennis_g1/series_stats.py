"""tabletennis_g1's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py;
A4-persist, D1-feed): per point who won it, who served and how it ended (the referee's call); per side the points won
on its own serve and on the other's, its service faults and lets; this seat's own falls, reflexes and refused acts.
From the world's final.json (`points`, `serves`, `robots`), no replay. feed_fields: the public and own part of
final.json sport_fields. Standard library only."""
from __future__ import annotations

from collections import Counter

# the world events a seat reads after the match (framework/run/series_feed.py public_events): the referee's calls
PUBLIC_EVENTS = {"point", "unit_over", "match_over"}
# sport_fields every seat sees: the referee's facts (score, points and how each ended, rally hits, the first server,
# undue-delay faults, a disqualification, the level and the result)
PUBLIC = ("score", "hits", "first_server", "delay_faults", "disqualified", "level", "won", "robots_built")
POINT_PUBLIC = ("point", "winner", "loser", "how", "score", "hits", "step", "server", "receiver", "let", "net_touches")
OWN = ("rejected_acts", "robots")          # per seat: this seat's entry only
ROBOT_PUBLIC = ("fallen", "falls", "reflexes")   # another robot: what the broadcast shows (its falls and reflex stops)
SERVE_PUBLIC = ("point", "server", "verdict", "code", "why", "net")   # another side's service: the referee's call only
# never: the seed, the platform opponent's decisions and timing (opponent_decisions, opponent_timing), another side's
# toss and strike (serves[].toss / strike), another robot's saturation and walker counters, the ball machine


def _sides(ctx: dict) -> tuple[str, str, str]:
    """(your world side A / B, your name in sport_fields, the other's name there): format match names robot B
    `opponent` in sport_fields; the duel names both A / B."""
    you = str(ctx.get("you_side") or "A")
    other = "B" if you == "A" else "A"
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    names = set((sf.get("score") or {}) if isinstance(sf, dict) else ())
    other_name = "opponent" if "opponent" in names else other
    return you, you, other_name


def series_stats(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    sf = final.get("sport_fields") or {}
    if not isinstance(sf, dict):
        return {"points": []}
    you, _, _ = _sides(ctx)

    def who(side):
        return None if side is None else ("you" if side == you else "opponent")

    points, won = [], Counter()
    for p in sf.get("points") or []:
        if not isinstance(p, dict):
            continue
        w, srv = who(p.get("winner")), who(p.get("server"))
        points.append({"point": p.get("point"), "won_by": w, "server": srv, "let": bool(p.get("let")),
                       "hits": p.get("hits"), "how": p.get("how")})
        if w is not None and srv is not None:
            won[f"{w}_on_{'own' if w == srv else 'other'}_serve"] += 1
    serves = {"you": Counter(), "opponent": Counter()}
    for s in sf.get("serves") or []:
        if isinstance(s, dict) and who(s.get("server")) in serves:
            serves[who(s.get("server"))][s.get("verdict") or "?"] += 1
    mine = (sf.get("robots") or {}).get(you) or {}
    return {"points": points, "points_won": dict(won),
            "serves": {k: dict(v) for k, v in serves.items()},
            "your_robot": {k: mine.get(k) for k in ("falls", "reflexes", "selfcol_events") if k in mine}}


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (D1-feed, #650): the referee's public facts, every point as the
    referee called it, this seat's own refused acts and robot status in full, the other robot's falls and reflex stops
    only, its own services in full and the other side's as the referee's call (no toss or strike); never the seed or
    the platform opponent's decisions and timing."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you, you_name, other_name = _sides(ctx)
    out = {k: sf[k] for k in PUBLIC if k in sf}
    pts = [{k: p[k] for k in POINT_PUBLIC if k in p} for p in sf.get("points") or [] if isinstance(p, dict)]
    if pts:
        out["points"] = pts
    for k in OWN:
        v = sf.get(k)
        if isinstance(v, dict) and you_name in v:
            out[k] = {you_name: v[you_name]}
    rob = (sf.get("robots") or {}).get(other_name)
    if isinstance(rob, dict):
        out.setdefault("robots", {})[other_name] = {k: rob[k] for k in ROBOT_PUBLIC if k in rob}
    sv = []
    for s in sf.get("serves") or []:
        if isinstance(s, dict):
            sv.append(s if s.get("server") == you else {k: s[k] for k in SERVE_PUBLIC if k in s})
    if sv:
        out["serves"] = sv
    return out
