"""soccer_hsl's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py):
public facts of the match from the world's events, per side ("you" / "opponent"): goals per robot, the robot-seconds
spent removed (a removal's penalty time), the stoppages by kind and the time the referee added. Cheap: one pass over
the event list, no replay; a penalty shoot-out's kicks (striker, keeper, result) when there was one. (The keeper's ball-in-view share would need the seat's camera frames: not here.)

Per robot (PERSISTBRIEF, Chi 11-03): the world's own per-robot counts (final.json summary.stats): touches, kicks,
passes, dribbles and the seconds spent dribbling, receives, falls, get-ups, removals (penalties), arm touches and the
distance walked. The world records no ball-carry distance and no shots on goal: the dribble seconds are the nearest
record, and nothing is guessed for shots.

Goals (OWNGOAL, Chi 11-03): with the Run's goal chains (ctx "goal_attribution", framework/analyze/goal_attribution.py)
a goal is credited as football statistics credit it: an on-target shot that a defender touched on its way in is the
shooter's goal ("deflected in"), an own goal only when the defending touch turned the ball in; the per-robot goals /
own goals follow it. Without a trace: the referee's last touch, as the world counts it."""
from __future__ import annotations

from collections import Counter, defaultdict


ROBOT_FIELDS = (("touches", "touches"), ("kicks", "kicks"), ("passes_completed", "passes"), ("dribbles", "dribbles"),
                ("dribble_s", "dribble_s"), ("receives", "receives"), ("receives_ok", "receives_ok"),
                ("goals", "goals"), ("own_goals", "own_goals"), ("shootout_goals", "shootout_goals"),
                ("falls", "falls"), ("get_ups", "get_ups"), ("get_up_failed", "get_up_failed"),
                ("penalties", "removals"), ("arm_touches", "arm_touches"), ("distance_m", "walked_m"))


def per_robot(ctx: dict, who, side_of) -> dict:
    """{"you": {robot: {field: n}}, "opponent": {...}} from the world's summary.stats (absent: {})."""
    final = ctx.get("final") or {}
    summ = final.get("summary") or (final.get("sport_fields") or {}).get("summary") or {}
    stats = summ.get("stats") if isinstance(summ, dict) else None
    out: dict = {}
    if not isinstance(stats, dict):
        return out
    for rob, st in sorted(stats.items()):
        if not isinstance(st, dict):
            continue
        s = side_of({"robot": rob})
        if s is None:
            continue
        row = {}
        for key, name in ROBOT_FIELDS:
            v = st.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                row[name] = round(v, 1) if isinstance(v, float) else v
        out.setdefault(who(s), {})[rob] = row
    return dict(sorted(out.items(), key=lambda kv: kv[0] != "you"))


def credited(ctx: dict, side_of) -> dict | None:
    """{robot: {"goals": n, "own_goals": n, "deflected_in": n}} by the ball's path, None without goal chains."""
    ga = ctx.get("goal_attribution")
    if not isinstance(ga, list):
        return None
    out: dict = defaultdict(Counter)
    for g in ga:
        if g.get("by"):
            out[g["by"]]["own_goals" if g.get("own_goal") else "goals"] += 1
        for r in g.get("deflected_by") or []:
            out[r]["deflected_in"] += 1
    return out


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
    att = {g.get("k"): g for g in ctx.get("goal_attribution") or [] if isinstance(g, dict)}
    for e in ctx["events"]:
        ev = e.get("ev")
        if ev == "goal":
            a = att.get(e.get("k"))
            if a is not None:                     # by the ball's path
                scorer = (a.get("by") or "?") + (" (own goal)" if a.get("own_goal") else
                                                 " (deflected in)" if a.get("kind") == "deflected" else "")
            else:                                 # the referee's last touch
                scorer = (e.get("robot") or "?") + (" (own goal)" if e.get("own_goal") else "")
            goals[who(e.get("team"))][scorer] += 1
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
    pr = per_robot(ctx, who, side_of)
    cr = credited(ctx, side_of)
    if cr is not None:                            # goals / own goals by the ball's path (the rest: the world's counts)
        for rows in pr.values():
            for rob, row in rows.items():
                c = cr.get(rob, Counter())
                if "goals" in row or "own_goals" in row:
                    row["goals"], row["own_goals"] = c["goals"], c["own_goals"]
                    row["deflected_in"] = c["deflected_in"]
    return {"per_robot": pr,
            **({"goal_credit": "by the ball's path: a shot already going in when a defender touched it is the "
                               "shooter's goal (deflected in); an own goal only when the defending touch turned the "
                               "ball in"} if cr is not None else {}),
            "goals_by_robot": {k: dict(v) for k, v in goals.items()},
            "robot_seconds_removed": {k: round(v, 1) for k, v in removed_s.items()},
            "stoppages": dict(stops), "time_added_s": round(added, 1),
            **({"penalty_shootout": {"kicks": pso, "goals": {w: sum(1 for k in pso if k["kicker"] == w and
                                                                     k["result"] == "goal")
                                                             for w in ("you", "opponent")}}} if pso else {})}


ROBOT_PUBLIC = {k for k, _ in ROBOT_FIELDS}


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED, Chi 11-04): the match's public summary (score,
    goals, stoppages, shoot-out, how it ended) and the per-robot counts: every count of this seat's robots, the public
    ones (ROBOT_FIELDS) of the other side's (never its kick timing, cancelled or retimed kicks: its commands)."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you = ctx["you_side"]
    out = {k: v for k, v in sf.items() if k != "summary"}
    summ = sf.get("summary")
    if isinstance(summ, dict):
        s2 = {k: v for k, v in summ.items() if k != "stats"}
        stats = summ.get("stats")
        if isinstance(stats, dict):
            s2["stats"] = {rob: (st if rob.startswith(you) else {k: v for k, v in st.items() if k in ROBOT_PUBLIC})
                           for rob, st in stats.items() if isinstance(st, dict)}
        out["summary"] = s2
    return out
