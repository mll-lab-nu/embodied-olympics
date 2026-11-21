"""soccer_ssl's hook for the previous-match feed of a persistent series (framework/run/series_feed.py).
The generic feed already lists the referee's events (fouls, cards, placements, goals); feed_fields passes
the world's public summary of the match (final.json sport_fields: score, fouls and cards per team, goals with their
scorer, ball placements, how it ended), which the game controller shows both teams."""
from __future__ import annotations

# the world events a seat reads after the match (framework/run/series_feed.py public_events): the game controller's
# and the auto-referees' events, which both teams receive
PUBLIC_EVENTS = {
    "AIMLESS_KICK", "ATTACKER_DOUBLE_TOUCHED_BALL", "ATTACKER_TOO_CLOSE_TO_DEFENSE_AREA",
    "ATTACKER_TOUCHED_BALL_IN_DEFENSE_AREA", "BALL_IN_PLAY", "BALL_LEFT_FIELD_GOAL_LINE", "BALL_LEFT_FIELD_TOUCH_LINE",
    "BALL_PLACED_BY_REFEREE", "BALL_PLACEMENT", "BALL_PLACEMENT_NOT_NEEDED", "BOT_CRASH_DRAWN", "BOT_CRASH_UNIQUE",
    "BOT_DRIBBLED_BALL_TOO_FAR", "BOT_INTERFERED_PLACEMENT", "BOT_KICKED_BALL_TOO_FAST", "BOUNDARY_CROSSING",
    "COIN_TOSS", "DEFENDER_IN_DEFENSE_AREA", "DEFENDER_TOO_CLOSE_TO_KICK_POINT", "FORCE_START", "FREE_KICK",
    "FULL_TIME", "GOAL", "HALF_GAME_TIME_LIMIT", "HALF_TIME", "INVALID_GOAL", "KEEPER_HELD_BALL", "KICKOFF",
    "MATCH_END", "MATCH_GAME_TIME_LIMIT", "MULTIPLE_CARDS", "MULTIPLE_DEFENDERS_WARNING", "MULTIPLE_FOULS",
    "NO_PROGRESS_IN_GAME",
    "NO_ROBOT_TO_REMOVE", "PENALTY_KICK", "PENALTY_KICK_FAILED", "PENALTY_POSITIONS", "PENALTY_RETAKE",
    "PLACEMENT_FAILED",
    "PLACEMENT_INTERFERED", "PLACEMENT_SUCCEEDED", "POSSIBLE_GOAL", "PROPOSAL_REJECTED", "RED_CARD",
    "REPEATED_NO_PROGRESS",
    "ROBOT_MOVED_BY_HANDLER", "ROBOT_REMOVED", "ROBOT_SUBSTITUTED_IN", "ROBOT_SUBSTITUTED_OUT", "SHOOTOUT_KICK",
    "SHOOTOUT_START", "TOO_MANY_ROBOTS", "UNSPORTING_BEHAVIOR_MINOR", "YELLOW_CARD", "YELLOW_CARD_EXPIRED"}
PUBLIC = ("level", "first_kickoff", "score", "end_how", "winner_team", "fouls", "cards", "shootout", "goals", "division",
          "placements", "stops", "forfeit")


def feed_fields(ctx: dict) -> dict:
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    return {k: sf[k] for k in PUBLIC if k in sf} if isinstance(sf, dict) else {}
