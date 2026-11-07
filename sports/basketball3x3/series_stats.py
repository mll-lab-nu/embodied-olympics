"""basketball3x3's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py):
per check ball, how it ended (a made basket and its points and shooter, a foul with the fouler, the fouled robot and the
rule, a violation, out of bounds, a held ball; whether it was a replay), seen from the seat's side ("you" /
"opponent"); per robot, the box score the world keeps (final.json summary.stats: points, field goals attempted and
made, two-pointers, passes, catches, steals, blocks, rebounds, turnovers, fouls, falls, dribbles, slips, the distance
walked) and the falls rule D record (getting_up: times up again, seconds down); per team, the points, the team fouls and
the team-foul points. From the world's final.json (its event summary: summary.stops, summary.stats), no replay.

feed_fields: the public and own part of final.json sport_fields, an allow-list. Public (what the referee, the scorer
and a spectator see): the score, the check balls, how the game ended, the team fouls and the team-foul points, the
referee's stoppages, every robot's box score and falls. This seat's own robots only: their refused commands, the
platform's plain-PD holds and the safe action, their saturated targets, self collisions and the joint groups' owners.
Never: a robot's release parameters (the world's `release` events: speed, angle, heading, height, the hand), refused
commands or control state of the other side (the scripted team's or the other seat's), the world's revision or any
digest; a new world field reaches no seat until it is listed here."""
from __future__ import annotations

from collections import Counter

BOX = ("points", "fga", "fgm", "two_pa", "two_pm", "passes", "catches", "steals", "blocks", "rebounds", "turnovers",
       "fouls", "falls", "dribbles", "slips", "distance_m")
# the world events a seat reads after the match (framework/run/series_feed.py public_events): the referee's calls and
# what a spectator sees (a catch, a steal, a basket, a fall); never `release` (the thrower's speed, angle, heading,
# height and hand) or `refused` (a robot's refused command)
PUBLIC_EVENTS = {"tipoff", "check_ball", "catch", "steal", "possession", "cleared", "dribble", "dribble_end", "slip",
                 "rim", "blocked", "basket", "basket_not_counted", "from_below", "fall", "get_up", "got_up",
                 "foul_point", "contact_down", "stoppage", "restart", "end"}
PRIVATE_EVENTS = {"release", "refused"}
TOP_PUBLIC = ("format", "level", "first", "check_balls", "score", "end_reason", "level_score", "level_end",
              "team_fouls", "penalty_points", "getting_up")
SUMMARY_PUBLIC = ("score", "winner", "end_reason", "steps", "check_balls", "team_fouls", "penalty_points", "stops",
                  "stats")
OWN_PER_ROBOT = ("refused_commands", "walker_usage", "walker_refused", "falcon_legs_steps", "plain_hold_steps",
                 "saturation")                       # {robot: ...}: this seat's robots only
OWN_SUMMARY = ("owners", "self_collisions")          # summary.{owners, self_collisions}: this seat's robots only
STOP_KEYS = ("kind", "why", "replay", "reviewed", "robot", "robots", "fouled", "rule", "approach",
             "points", "penalty", "how")


def _team(ctx: dict) -> str:
    """This seat's team (the world's side letter: robots A1-A3 / B1-B3)."""
    return str(ctx.get("you_side") or ctx.get("you") or "A")[:1]


def _round(v):
    return round(v, 2) if isinstance(v, float) else v


def series_stats(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else final
    summ = sf.get("summary") if isinstance(sf.get("summary"), dict) else {}
    you = _team(ctx)
    dt = ctx.get("dt")

    def who(team):
        return None if not team else ("you" if str(team)[:1] == you else "opponent")

    def robot_who(r):
        return who(r[:1]) if isinstance(r, str) and r else None

    check_balls, ends = [], Counter()
    for s0 in summ.get("stops") or []:
        if not isinstance(s0, dict):
            continue
        if s0.get("kind") == "end":                  # the 16th check ball's end is the game's (its `last`)
            if not isinstance(s0.get("last"), dict):
                continue
            s = {**s0["last"], "k": s0.get("k"), "score": s0.get("score"), "n": s0.get("check_balls")}
        else:                                        # the world's check_ball: the next one's number (a replay: the same)
            s = {**s0, "n": (s0.get("check_ball") or 0) - (0 if s0.get("replay") else 1)}
        row = {"n": s["n"], **{k: s[k] for k in STOP_KEYS if k in s}}
        if s.get("kind") == "basket":
            row["scored_by"] = who(s.get("team"))
        elif isinstance(s.get("robot"), str):
            row["by"] = robot_who(s["robot"])
        if s.get("restart") and s0.get("kind") != "end":
            row["next_check_ball_to"] = who(s["restart"])
        if isinstance(s.get("k"), int) and dt:
            row["t"] = round(s["k"] * float(dt), 2)
        sc = s.get("score")
        if isinstance(sc, dict):
            row["score_you_opp"] = [sc.get(you), next((v for t, v in sc.items() if t != you), None)]
        check_balls.append(row)
        ends[f"{s.get('kind')}:{s.get('why')}" if s.get("why") else str(s.get("kind"))] += 1
    per_robot: dict = {}
    for r, st in sorted((summ.get("stats") or {}).items()):
        w = robot_who(r)
        if w is None or not isinstance(st, dict):
            continue
        row = {k: _round(st[k]) for k in BOX if isinstance(st.get(k), (int, float)) and not isinstance(st[k], bool)}
        gu = (sf.get("getting_up") or {}).get(r)
        if isinstance(gu, dict):
            row.update({"got_up": gu.get("got_up"), "down_s": gu.get("down_s")})
        per_robot.setdefault(w, {})[r] = row
    per_team = {}
    for t, pts in (sf.get("score") or summ.get("score") or {}).items():
        w = who(t)
        if w:
            per_team[w] = {"points": pts, "team_fouls": (sf.get("team_fouls") or {}).get(t),
                           "team_foul_points": (sf.get("penalty_points") or {}).get(t)}
    out = {"check_balls": check_balls, "ends": dict(ends),
           "per_robot": dict(sorted(per_robot.items(), key=lambda kv: kv[0] != "you")), "per_team": per_team}
    cb = sf.get("check_balls")
    if isinstance(cb, dict):
        out["check_balls_played"] = {"played": cb.get("played"), "of": cb.get("of"), "replays": cb.get("replays")}
    if sf.get("first"):
        out["first_check_ball"] = who(sf["first"])
    if sf.get("end_reason"):
        out["end_reason"] = sf["end_reason"]
    return out


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED / LEAKAUDIT, 11-04), an allow-list: the
    match's public facts (TOP_PUBLIC; summary: SUMMARY_PUBLIC, the referee's stoppages and every robot's box score)
    and this seat's own robots' entries (OWN_PER_ROBOT, OWN_SUMMARY); nothing of the other side's commands or control
    (its refused commands, holds, saturation, owners), no release parameters, no revision or digest."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you = _team(ctx)

    def own(d):
        return {r: v for r, v in d.items() if isinstance(r, str) and r[:1] == you} if isinstance(d, dict) else None

    out = {k: sf[k] for k in TOP_PUBLIC if k in sf}
    summ = sf.get("summary")
    if isinstance(summ, dict):
        s2 = {k: summ[k] for k in SUMMARY_PUBLIC if k in summ}
        if isinstance(s2.get("stats"), dict):
            s2["stats"] = {r: {k: v for k, v in st.items() if k in BOX}
                           for r, st in s2["stats"].items() if isinstance(st, dict)}
        for k in OWN_SUMMARY:
            v = own(summ.get(k))
            if v:
                s2[k] = v
        out["summary"] = s2
    for k in OWN_PER_ROBOT:
        v = own(sf.get(k))
        if v:
            out[k] = v
    sa = sf.get("safe_action")
    if isinstance(sa, dict):
        out["safe_action"] = {k: own(sa.get(k)) or {} for k in ("stands", "parks")}
    ph = (sf.get("plain_holds") or {}).get("exit") if isinstance(sf.get("plain_holds"), dict) else None
    if isinstance(ph, dict) and own(ph):
        out["plain_holds"] = {"exit": own(ph)}
    return out
