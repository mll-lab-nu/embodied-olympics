"""soccer_hsl's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py):
public facts of the match from the world's events, per side ("you" / "opponent"): goals per robot, the robot-seconds
spent removed (a removal's penalty time), the stoppages by kind and the time the referee added. Cheap: one pass over
the event list, no replay; a penalty shoot-out's kicks (striker, keeper, result) when there was one. (The keeper's ball-in-view share would need the seat's camera frames: not here.)"""
from __future__ import annotations

from collections import Counter, defaultdict


def series_stats(ctx: dict) -> dict:
    you = ctx["you_side"]
    sides = sorted(set(ctx["sides"].values()))

    def who(side):
        return "you" if side == you else "opponent"

    def side_of(e):
        t = e.get("team")
        if t in sides:
            return t
        r = e.get("robot")
        if isinstance(r, str):
            for s in sides:
                if r.startswith(s):
                    return s
        return None
    goals = defaultdict(Counter)
    removed_s = Counter()
    stops, added, pso = Counter(), 0.0, []
    for e in ctx["events"]:
        ev = e.get("ev")
        if ev == "goal":
            scorer = e.get("robot") or "?"
            goals[who(e.get("team"))][scorer + (" (own goal)" if e.get("own_goal") else "")] += 1
        elif ev == "penalty" and isinstance(e.get("seconds"), (int, float)):
            s = side_of(e)
            if s:
                removed_s[who(s)] += float(e["seconds"])
        elif ev == "stoppage":
            stops[str(e.get("kind"))] += 1
        elif ev == "time_added" and isinstance(e.get("added_s"), (int, float)):
            added += float(e["added_s"])
        elif ev == "pso_kick":
            pso.append({"n": e.get("n"), "kicker": who(e.get("team")), "striker": e.get("striker"),
                        "keeper": e.get("keeper"), "result": e.get("result"), "t": e.get("t")})
    return {"goals_by_robot": {k: dict(v) for k, v in goals.items()},
            "robot_seconds_removed": {k: round(v, 1) for k, v in removed_s.items()},
            "stoppages": dict(stops), "time_added_s": round(added, 1),
            **({"penalty_shootout": {"kicks": pso, "goals": {w: sum(1 for k in pso if k["kicker"] == w and
                                                                     k["result"] == "goal")
                                                             for w in ("you", "opponent")}}} if pso else {})}
