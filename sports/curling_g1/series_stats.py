"""curling_g1's hooks for the previous-match feed of a persistent series (framework/run/series_feed.py; STANDARDS
A4-persist and D1-feed, Chi 11-04): series_stats(ctx), each end as the scoreboard and the sheet showed it from the
seat's side (who scored, the points, the running score, the stones of each team in the house when the end was over),
the totals and both teams' delivery faults; feed_fields(ctx), the allow-list of final.json sport_fields the seat sees.
Cheap: no replay. The world writes no referee events in turn play (PUBLIC_EVENTS is empty)."""
from __future__ import annotations

import math

TEE = (0.0, 38.405)                     # curling.py TEE_Y: the far house's centre
IN_HOUSE_M = 1.829 + 0.145              # curling.py HOUSE_R + the stone's radius: a stone touching the house counts

PUBLIC_EVENTS: frozenset = frozenset()  # the referee announces nothing as events in turn play (the ends are in final.json)

# final.json sport_fields a seat may see: what the scoreboard, the sheet after each end and the umpire's foul calls
# show both teams. Left out: the decisions and the throw log (each command, the platform's execution noise, the
# scripted team's plan and its release), ice_kd (the hidden ice of the match) and every field not listed here.
FEED_FIELDS = ("ends", "n_ends_played", "throws", "tiebreak", "level", "points_for", "points_against", "hammer_end_1",
               "stone_share", "delivery_faults", "n_shots", "first_player", "threw_first_in_end_1")


def _team(ctx: dict) -> int:
    """The seat's team index on the sheet: seat A is team 0 (yellow, also in the match format), seat B team 1."""
    return 1 if str(ctx.get("you_side") or ctx.get("you")) == "B" else 0


def _who(team, me: int):
    return None if team is None or team < 0 else ("you" if team == me else "opponent")


def series_stats(ctx: dict) -> dict:
    sf = (ctx.get("final") or {}).get("sport_fields")
    sf = sf if isinstance(sf, dict) else {}
    me = _team(ctx)
    ends = []
    for e in sf.get("ends") or []:
        if not isinstance(e, dict):
            continue
        sc = e.get("score") or [None, None]
        house = [0, 0]
        for s in e.get("stones") or []:
            if isinstance(s, (list, tuple)) and len(s) >= 3 and s[0] in (0, 1):
                house[s[0]] += math.dist((s[1], s[2]), TEE) < IN_HOUSE_M
        ends.append({"end": int(e.get("end", len(ends))) + 1, "scored": _who(e.get("team"), me),
                     "points": e.get("points"), "score_you_opp": [sc[me], sc[1 - me]] if len(sc) == 2 else None,
                     "in_house_you_opp": [house[me], house[1 - me]]})
    out: dict = {"ends": ends}
    if "n_ends_played" in sf:
        out["n_ends_played"] = sf["n_ends_played"]
    if sf.get("tiebreak") is not None:
        out["tiebreak"] = sf["tiebreak"]
    df = sf.get("delivery_faults")
    if isinstance(df, dict):                     # match: {"you", "opponent"}; duel: {"A", "B"}
        mine = "you" if "you" in df else ("B" if me else "A")
        other = "opponent" if "opponent" in df else ("A" if me else "B")
        out["delivery_faults_you_opp"] = [df.get(mine), df.get(other)]
    if "hammer_end_1" in sf:
        out["hammer_end_1"] = sf["hammer_end_1"]
    return out


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED / LEAKAUDIT, Chi 11-04), an allow-list
    (FEED_FIELDS): public facts only; a new world field reaches no seat until it is listed here."""
    sf = (ctx.get("final") or {}).get("sport_fields")
    return {k: sf[k] for k in FEED_FIELDS if k in sf} if isinstance(sf, dict) else {}
