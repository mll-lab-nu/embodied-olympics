"""billiards_g1's hooks for the previous-match feed of a persistent series (framework/run/series_feed.py; STANDARDS
A4-persist and D1-feed). From the world's final.json (`sport_fields`: the shots the referee logged), no replay.

series_stats: per player (you / opponent) the shots, the balls potted on legal shots, the fouls by kind, the calls
made, the safeties and the scratches; how the rack ended. feed_fields: the part of final.json sport_fields a seat sees:
the scoreboard (groups, balls left, shot counts, the result), every shot of its own in full, and of another player's
shots only what the referee announces at the table (the call, the first ball hit, the balls potted and where, the
foul, a cue ball placement); never another player's command (its plan, stance, bridge) or its stroke's measurement
(speed, direction, tip offset), and never the platform opponent's decisions."""
from __future__ import annotations

from collections import Counter

# the world events a seat reads after the match (framework/run/series_feed.py public_events): none, the world emits
# no events; the referee's calls are the shots in sport_fields (feed_fields)
PUBLIC_EVENTS: frozenset = frozenset()
PUBLIC = ("result", "game_over", "tiebreak", "n_shots_total", "n_shots", "eight_on_table", "breaker", "first_player",
          "level", "ball_share", "your_group", "opponent_group", "your_balls_left", "opponent_balls_left",
          "balls_left", "our_shots", "opponent_shots", "our_pots", "our_fouls", "physics_retries", "physics_voids")
SHOT_PUBLIC = ("k", "player", "break", "call", "call_made", "cue_placed_at", "first_hit", "potted", "pockets",
               "cue_ball_pocketed", "off_table", "foul", "eight_respotted", "group_assigned", "keeps_turn",
               "object_balls_to_cushion", "game_over", "result", "void")


def _mine(ctx: dict) -> int:
    """The world's player index of this seat (eightball: seat A is player 0, the platform opponent player 1)."""
    seats = list((ctx.get("header") or {}).get("seats") or [])
    you = ctx.get("you_side")
    return seats.index(you) if you in seats else 0


def _shots(ctx: dict) -> list[dict]:
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    return [x for x in (sf.get("shots") or []) if isinstance(x, dict)] if isinstance(sf, dict) else []


def series_stats(ctx: dict) -> dict:
    mine = _mine(ctx)
    per = {w: {"shots": 0, "potted": 0, "fouls": Counter(), "calls_made": 0, "safeties": 0, "scratches": 0}
           for w in ("you", "opponent")}
    for x in _shots(ctx):
        if x.get("void"):
            continue
        w = "you" if x.get("player") == mine else "opponent"
        s = per[w]
        s["shots"] += 1
        if x.get("foul"):
            s["fouls"][str(x["foul"]).split(":")[0]] += 1
        else:
            s["potted"] += len(x.get("potted") or [])
        s["calls_made"] += bool(x.get("call_made"))
        s["safeties"] += x.get("call") == "safety"
        s["scratches"] += bool(x.get("cue_ball_pocketed"))
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    out = {w: {**s, "fouls": dict(s["fouls"])} for w, s in per.items()}
    if isinstance(sf, dict):
        out["result"] = sf.get("result")
    return out


def feed_fields(ctx: dict) -> dict:
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    mine = _mine(ctx)
    out = {k: sf[k] for k in PUBLIC if k in sf}
    shots = [x if x.get("player") == mine else {k: x[k] for k in SHOT_PUBLIC if k in x} for x in _shots(ctx)]
    if shots:
        out["shots"] = shots
    own = [d for d in sf.get("decisions") or [] if isinstance(d, dict) and d.get("player") == mine]
    if own:
        out["decisions_yours"] = own
    return out
