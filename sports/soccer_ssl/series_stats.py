"""soccer_ssl's hook for the previous-match feed of a persistent series (framework/run/series_feed.py; SERIESFEED,
Chi 11-04). The generic feed already lists the referee's events (fouls, cards, placements, goals); feed_fields passes
the world's public summary of the match (final.json sport_fields: score, fouls and cards per team, goals with their
scorer, ball placements, how it ended), which the game controller shows both teams."""
from __future__ import annotations

PUBLIC = ("level", "first_kickoff", "score", "end_how", "winner_team", "fouls", "cards", "shootout", "goals", "division",
          "placements", "stops", "forfeit")


def feed_fields(ctx: dict) -> dict:
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    return {k: sf[k] for k in PUBLIC if k in sf} if isinstance(sf, dict) else {}
