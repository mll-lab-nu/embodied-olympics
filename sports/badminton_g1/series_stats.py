"""badminton_g1's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py):
per point, the contacts (shots) of each side and how the point ended; per side, the shots, serves and mean racket
speed. Public facts from the world's final.json (`shots`, `points`), no replay."""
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
        if isinstance(x.get("racket_speed"), (int, float)):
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
