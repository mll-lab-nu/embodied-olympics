"""amfootball's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py;
PERSIST4, Chi 11-03): public facts of the match, per side ("you" / "opponent"), from the world's own counts in
final.json summary (af_world.World.summary): per robot (carries, metres run, passes, completions, catches,
interceptions, touchdowns, tackles, fumbles, recoveries, falls, fouls, injuries) and per team (plays, first downs, passes,
completions, runs, penalties, turnovers, fumbles, safeties, touchdowns, tries and tries good, field goals, punts); the scoring plays (who, how, when) and the
stoppages by kind where the world lists them. Cheap: no replay, no event pass. Nothing of a seat beyond what the
world showed both sides."""
from __future__ import annotations

ROBOT_FIELDS = ("carries", "run_m", "passes", "completions", "catches", "interceptions", "touchdowns", "tackles",
                "fumbles", "recoveries", "falls", "fouls", "injured")
TEAM_FIELDS = ("plays", "first_downs", "passes", "completions", "runs", "penalties", "turnovers", "fumbles",
               "safeties", "touchdowns", "tries", "tries_good", "field_goals", "punts")
# the other side's robots (LEAKAUDIT 11-04): what a spectator and the referee see, every one an outcome on the field
# (a pass is a ball that left a hand, a carry a ball held, a tackle a runner downed or stopped); nothing counts
# commands.
OPPONENT_FIELDS = frozenset(ROBOT_FIELDS)
# the world events a seat reads after the match (framework/run/series_feed.py public_events): the referee's
# announcements and what happened on the field, the executed kicks included (kickoff, punt, field_goal, try_kick: the
# referee carries them out in view of both sides); not snap_refused / kick_refused (a refused act: the other side's
# command) nor try_choice (a team's command; the try's spot is public in the ready that follows)
PUBLIC_EVENTS = frozenset({"back_on", "catch", "dead", "fall", "field_goal", "first_down", "foul", "foul_settled",
                           "fumble", "full_time", "get_up", "half_time", "handoff", "incomplete", "injured",
                           "interception", "kickoff", "loose", "offsetting_fouls", "overtime", "pass", "play_time", "punt", "ready",
                           "recovery", "safety", "snap", "stoppage", "tackle", "touchback", "touchdown", "try_kick",
                           "try_over", "turnover_on_downs", "unfair_tactics", "unpile"})


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return round(v, 1) if isinstance(v, float) else v


def _summary(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    s = final.get("summary") or (final.get("sport_fields") or {}).get("summary") or {}
    return s if isinstance(s, dict) else {}


def series_stats(ctx: dict) -> dict:
    you = ctx["you_side"]

    def who(side):
        return "you" if side == you else "opponent"

    summ = _summary(ctx)
    per_robot: dict = {}
    for rob, st in sorted((summ.get("stats") or {}).items()):
        if not isinstance(st, dict) or not isinstance(rob, str) or not rob:
            continue
        mine = rob[0] == you
        row = {k: _num(st.get(k)) for k in ROBOT_FIELDS if _num(st.get(k)) is not None and
               (mine or k in OPPONENT_FIELDS)}
        per_robot.setdefault(who(rob[0]), {})[rob] = row
    per_team = {}
    for side, st in sorted((summ.get("team_stats") or {}).items()):
        if isinstance(st, dict):
            per_team[who(side)] = {k: _num(st.get(k)) for k in TEAM_FIELDS if _num(st.get(k)) is not None}
    out = {"per_robot": dict(sorted(per_robot.items(), key=lambda kv: kv[0] != "you")),
           "per_team": dict(sorted(per_team.items(), key=lambda kv: kv[0] != "you"))}
    scoring = summ.get("scoring")
    if isinstance(scoring, list) and scoring:
        plays = []
        for p in scoring[:100]:
            if isinstance(p, dict):
                q = {k: v for k, v in p.items() if isinstance(v, (str, int, float)) and not isinstance(v, bool)}
                if isinstance(p.get("team"), str):
                    q["team"] = who(p["team"])
                if isinstance(p.get("k"), int) and isinstance(ctx.get("dt"), (int, float)):
                    q["t"] = round(p["k"] * float(ctx["dt"]), 2)
                plays.append(q)
        out["scoring_plays"] = plays
    stops = summ.get("stops")
    if isinstance(stops, list) and stops:
        kinds: dict = {}
        for x in stops:
            if isinstance(x, dict):
                kinds[str(x.get("kind"))] = kinds.get(str(x.get("kind")), 0) + 1
        out["stoppages"] = dict(sorted(kinds.items()))
    return out


TOP_PUBLIC = ("level", "first", "half_s", "score", "end_reason", "world_revision")
SUMMARY_PUBLIC = ("score", "winner", "end_reason", "steps", "scoring", "stops", "team_stats")


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED / LEAKAUDIT, Chi 11-04), an allow-list: the
    match's public summary (score, scoring plays, stoppages, team counts, how it ended), every count of this seat's
    robots and the public ones (OPPONENT_FIELDS) of the other side's, and this seat's own refused-robot count (not
    the other seat's, not a forfeit's reason). A new world field reaches no seat until it is listed here."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you = ctx.get("you_side")
    out = {k: sf[k] for k in TOP_PUBLIC if k in sf}
    summ = sf.get("summary")
    if isinstance(summ, dict):
        s2 = {k: summ[k] for k in SUMMARY_PUBLIC if k in summ}
        stats = summ.get("stats")
        if isinstance(stats, dict):
            s2["stats"] = {rob: (dict(st) if isinstance(rob, str) and rob[:1] == you else
                                 {k: v for k, v in st.items() if k in OPPONENT_FIELDS})
                           for rob, st in stats.items() if isinstance(st, dict)}
        out["summary"] = s2
    seats = sf.get("seats")
    me = ctx.get("you")
    if isinstance(seats, dict) and me in seats and isinstance(seats[me], dict):
        out["seats"] = {me: {k: v for k, v in seats[me].items() if k == "refused_robot"}}
    return out
