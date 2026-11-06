"""athletics' extra statistics for the previous-meeting feed of a persistent series (framework/run/series_feed.py;
STANDARDS A4-persist, D1-feed): each race of the meeting as the referee recorded it (your lane, status, time, why it
ended, how far you got, hurdles down, your reaction to the gun) and the meeting's result (alone: the three attempts'
times and their mean; the duel: the races won), from the world's final.json. Cheap: no replay."""
from __future__ import annotations

RACE_FIELDS = ("lane", "status", "time", "reason", "progress_m", "hurdles_down", "reaction_s")
# final.json sport_fields the seat may see (feed_fields): the referee's public results; owner_switches (who drove each
# joint group, the arbiter's record) only the seat's own robot's
PUBLIC = ("event", "action_level", "rounds", "results", "lane_plan", "race_wins", "best_time", "best_progress_m",
          "attempt_times_s", "mean_time_s", "countback_s", "attempt_progress_m", "countback_progress_m", "world_revision",
          "forfeit")
OWN = ("owner_switches",)


def _plain(v) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def series_stats(ctx: dict) -> dict:
    final = ctx.get("final") or {}
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else final
    sf = sf or {}
    you = ctx.get("you_side")
    races = []
    for i, res in enumerate(sf.get("results") or []):
        if not isinstance(res, dict):
            continue
        row = {"race": i + 1}
        rounds = sf.get("rounds") or []
        if i < len(rounds) and _plain(rounds[i]):
            row["round"] = rounds[i]
        for side, r in res.items():
            if isinstance(r, dict):
                who = "you" if side == you else "opponent"
                row[who] = {k: r[k] for k in RACE_FIELDS if k in r and _plain(r[k])}
        races.append(row)
    out: dict = {"races": races}
    for k in ("event", "action_level"):
        if _plain(sf.get(k)) and sf.get(k) is not None:
            out[k] = sf[k]
    for k in ("best_time", "best_progress_m", "mean_time_s", "attempt_times_s", "attempt_progress_m", "race_wins"):
        v = sf.get(k)
        if isinstance(v, dict) and you in v:
            out[k] = v[you]
            other = [s for s in v if s != you]
            if k in ("best_time", "race_wins") and other:
                out[f"{k}_opponent"] = v[other[0]]
    return out


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (D1-feed, an allow-list): the referee's public results of every
    race and the meeting (both lanes' results are announced in the stadium: times, places, disqualifications), and of
    the arbiter's record only the seat's own robot's (owner_switches). A new world field reaches no seat until it is
    listed here."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you = ctx.get("you_side")
    out = {k: sf[k] for k in PUBLIC if k in sf}
    for k in OWN:
        v = sf.get(k)
        if isinstance(v, dict) and you in v:
            out[k] = {you: v[you]}
    return out
