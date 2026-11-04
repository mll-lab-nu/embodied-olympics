"""badminton_g1's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py):
per point, the contacts (shots) of each side and how the point ended; per side, the shots and serves; this seat's mean
racket speed (another side's racket speed is not public). From the world's final.json (`shots`, `points`), no
replay. feed_fields: the public and own part of final.json sport_fields."""
from __future__ import annotations

from collections import defaultdict


def series_stats(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    seats = list((ctx.get("header") or {}).get("seats") or [])
    you = ctx["you_side"]
    mine = seats.index(you) if you in seats else 0          # the world's side index (0 / 1); format match: 0 is you
    idx = {i: ("you" if i == mine else "opponent") for i in (0, 1)}
    shots = [x for x in final.get("shots") or [] if isinstance(x, dict)]
    per_point = defaultdict(lambda: {"you": 0, "opponent": 0})
    speed = defaultdict(list)
    serves = defaultdict(int)
    for x in shots:
        w = idx.get(x.get("side"))
        if w is None:
            continue
        per_point[x.get("point")][w] += 1
        if w == "you" and isinstance(x.get("racket_speed"), (int, float)):   # the other side's: not public
            speed[w].append(float(x["racket_speed"]))
        if x.get("serve"):
            serves[w] += 1
    points = []
    for p in final.get("points") or []:
        if not isinstance(p, dict):
            continue
        c = per_point.get(p.get("point"), {"you": 0, "opponent": 0})
        points.append({"point": p.get("point"), "won_by": idx.get(p.get("winner")), "server": idx.get(p.get("server")),
                       "contacts_you": c["you"], "contacts_opponent": c["opponent"], "how": p.get("how")})
    return {"points": points,
            "shots": {w: sum(c[w] for c in per_point.values()) for w in ("you", "opponent")},
            "serves": dict(serves),
            "mean_racket_speed_mps": {w: round(sum(v) / len(v), 2) for w, v in speed.items() if v}}


# the world events a seat reads after the match (framework/run/series_feed.py public_events): the umpire's calls
PUBLIC_EVENTS = {"unit_over", "match_over", "fall", "get_up"}
PUBLIC = ("level", "score", "won", "winner", "match_limit", "hits", "points", "falls", "getting_up", "court")
OWN = ("rejected_acts", "control", "self_collision")      # per seat: this seat's entry only
SHOT_PUBLIC = ("k", "point", "serve", "side")              # another side's shot: when and whose, nothing measured


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED, Chi 11-04): the referee's public facts (score,
    points and how each ended, hits, falls, the court), this seat's own entries (its refused acts, control mode, self
    collisions, foot travel per point) and every shot of its own in full; another side's shots only as when and
    whose (no racket speed, contact point or offset); never the platform opponent's decisions."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    seats = list((ctx.get("header") or {}).get("seats") or [])
    you = ctx["you_side"]
    mine = seats.index(you) if you in seats else 0
    out = {k: sf[k] for k in PUBLIC if k in sf}
    for k in OWN:
        v = sf.get(k)
        if isinstance(v, dict) and you in v:
            out[k] = {you: v[you]}
    fm = sf.get("feet_moved_m")
    if isinstance(fm, list):
        out["feet_moved_m_yours"] = [x[mine] if isinstance(x, (list, tuple)) and len(x) > mine else None for x in fm]
    tr = [x for x in sf.get("toss_refused") or [] if isinstance(x, dict) and x.get("side") == mine]
    if tr:
        out["toss_refused_yours"] = tr
    shots = []
    for x in sf.get("shots") or []:
        if isinstance(x, dict):
            shots.append(x if x.get("side") == mine else {k: x[k] for k in SHOT_PUBLIC if k in x})
    if shots:
        out["shots"] = shots
    return out
