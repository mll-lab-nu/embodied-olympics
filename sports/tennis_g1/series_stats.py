"""tennis_g1's extra statistics for the previous-match feed of a persistent series (framework/run/series_feed.py;
STANDARDS A4-persist, D1-feed): per point who served, who won it and how (the referee's call), the rally's hits; per
side the serves (first serves in, faults by code, double faults, lets), points won on serve and on return, unreturned
serves, how points were lost, falls; of this seat only its fastest racket at a hit, its refused acts and its robot's
reflexes. From the world's final.json (`points`, `serves`, the per-side tables), no replay.

feed_fields: the part of final.json sport_fields the seat sees, an allow-list: the referee's public facts (score,
points with how each ended, serves as the umpire calls them, undue-delay faults, the level end, the venue) and this
seat's own entries in full; never the other side's internals (its toss positions, ball and racket speeds, its robot's
reflexes, walker and self-collision counts, refused acts, the platform opponent's report) and never the seed.

World sides are "A" / "B" (the plugin's points and serves); the per-side tables are keyed by the plugin's side names
("A" / "B" in format duel, "A" / "opponent" in format match): a seat's own key is its side."""
from __future__ import annotations

from collections import Counter

# the world events a seat reads after the match (framework/run/series_feed.py public_events): the referee's call of
# each point (plugin.Match.step: point, winner, loser, how, score, hits, server, half, let, net_touches; never the
# robots' state); the core's own unit_over / match rows are public anyway
PUBLIC_EVENTS = {"point"}

# final.json sport_fields (plugin.TennisG1.final_fields), each key classified (tests/test_series_stats.py checks that
# every key of a real match's final_fields is in exactly one of these):
PUBLIC = ("score", "hits", "first_server", "decided_by", "level_end", "venue", "game_time_s", "delay_faults",
          "disqualified", "level", "won")          # the scoreboard and the umpire's calls, the court, the level played
OWN = ("rejected_acts", "max_racket_speed_at_hit")  # per side: this seat's entry only
ROBOT_PUBLIC = ("falls", "hits", "fallen")         # another side's robot: what a spectator sees (a fall, a hit)
SERVE_PUBLIC = ("point", "server", "half", "serve_no", "verdict", "code", "bounce")   # another side's serve: the call
PER_POINT = ("points", "serves", "robots")         # filtered entry by entry below
PRIVATE = ("seed", "opponent", "physics_steps")    # the match seed, the platform opponent's report, the world's count

KINDS = (                                          # how a point ended (the referee's text, sim/referee.py _end_point)
    ("let", ("let:",)),
    ("double_fault", ("double fault",)),
    ("undue_delay", ("undue_delay",)),
    ("not_returned", ("did not return", "let the ball bounce back")),
    ("out", ("landed out", "did not land in")),
    ("net", ("into the net", "did not pass the net")),
    ("net_touch", ("touched the net or a post",)),
    ("frame", ("frame or handle",)),
    ("body", ("'s robot",)),                         # the ball touched a robot (the service: the receiver's)
    ("double_hit", ("twice", "touched its service again")),
    ("early_strike", ("before it passed the net", "struck the service before it bounced")),
)


def how_kind(how) -> str:
    h = str(how or "").lower()
    if h.startswith("let"):
        return "let"
    for kind, keys in KINDS[1:]:
        if any(k in h for k in keys):
            return kind
    return "other"


def _fields(final: dict) -> dict:
    sf = final.get("sport_fields")
    return sf if isinstance(sf, dict) else final        # (final.json lifts the sport fields to its top level too)


def _you(ctx: dict) -> str:
    return str(ctx.get("you_side") or ctx.get("you") or "A")


def series_stats(ctx: dict) -> dict:
    sf = _fields(ctx.get("final") or {})
    you = _you(ctx)
    who = lambda s: None if s is None else ("you" if s == you else "opponent")    # noqa: E731
    sides = ("you", "opponent")
    points = [p for p in sf.get("points") or [] if isinstance(p, dict)]
    serves = [x for x in sf.get("serves") or [] if isinstance(x, dict)]
    per = {w: Counter() for w in sides}
    lost = {w: Counter() for w in sides}
    rally, rows = [], []
    for p in points:
        win, srv = who(p.get("winner")), who(p.get("server"))
        kind = how_kind(p.get("how"))
        hits = p.get("hits") if isinstance(p.get("hits"), int) else None
        rows.append({"point": p.get("point"), "server": srv, "half": p.get("half"), "won_by": win, "how": kind,
                     "hits": hits, "score_you": (p.get("score") or {}).get(you),
                     "score_opponent": next((v for k, v in (p.get("score") or {}).items() if k != you), None)})
        if win is None:                                  # a replayed point (let): scores nothing
            if srv:
                per[srv]["points_replayed_on_serve"] += 1
            continue
        if hits is not None:
            rally.append(hits)
        if srv:
            per[srv]["service_points"] += 1
            if win == srv:
                per[srv]["points_won_on_serve"] += 1
                if hits == 1 and kind != "double_fault":
                    per[srv]["unreturned_serves"] += 1   # the serve won the point: never returned
            else:
                per[win]["points_won_on_return"] += 1
        lose = "opponent" if win == "you" else "you"
        lost[lose][kind] += 1
    for x in serves:
        w = who(x.get("server"))
        if w is None:
            continue
        v = x.get("verdict")
        if v in ("good", "fault"):
            n = "first" if x.get("serve_no") == 1 else "second"
            per[w][f"{n}_serves"] += 1
            if v == "good":
                per[w][f"{n}_serves_in"] += 1
            elif x.get("code"):
                per[w][f"fault_{x['code']}"] += 1
        elif v == "let":
            per[w]["serve_lets"] += 1
        elif v == "dropped":
            per[w]["drops_without_swing"] += 1
    for w in sides:
        per[w]["double_faults"] = lost[w]["double_fault"]
    robots = sf.get("robots") if isinstance(sf.get("robots"), dict) else {}
    for k, r in robots.items():
        if isinstance(r, dict):
            w = "you" if k == you else "opponent"
            per[w]["falls"] = r.get("falls")
    delay = sf.get("delay_faults") if isinstance(sf.get("delay_faults"), dict) else {}
    for k, n in delay.items():
        per["you" if k == you else "opponent"]["undue_delay_faults"] = n
    yours = {}
    mine = robots.get(you) if isinstance(robots.get(you), dict) else {}
    for k in ("reflexes", "selfcol_events", "selfcol_peak_n", "hits"):
        if k in mine:
            yours[f"robot_{k}"] = mine[k]
    for k in OWN:
        v = sf.get(k)
        if isinstance(v, dict) and you in v:
            yours[k] = v[you]
    score = sf.get("score") if isinstance(sf.get("score"), dict) else {}
    return {"score": {"you": score.get(you), "opponent": next((v for k, v in score.items() if k != you), None)},
            "decided_by": sf.get("decided_by"), "level_end": sf.get("level_end"),
            "points_played": len(points), "points_replayed": sum(1 for r in rows if r["won_by"] is None),
            "points": rows,
            "per_side": {w: dict(sorted(per[w].items())) for w in sides},
            "points_lost_by": {w: dict(sorted(lost[w].items())) for w in sides},
            "rally_hits": {"mean": round(sum(rally) / len(rally), 2) if rally else None,
                           "max": max(rally) if rally else None, "counts": dict(sorted(Counter(rally).items()))},
            "yours": yours}


def feed_fields(ctx: dict) -> dict:
    """The part of final.json sport_fields the seat sees (SERIESFEED, Chi 11-04; STANDARDS D1-feed): PUBLIC as it is,
    OWN and the robots' table with this seat's entry only (another side's robot: ROBOT_PUBLIC), every point without
    the other robot's state, this seat's serves in full and another side's as the umpire calls them (SERVE_PUBLIC:
    no toss position, no ball speed, no reason text); PRIVATE and every unclassified key never."""
    sf = ((ctx.get("final") or {}).get("sport_fields")) or {}
    if not isinstance(sf, dict):
        return {}
    you = _you(ctx)
    out = {k: sf[k] for k in PUBLIC if k in sf}
    for k in OWN:
        v = sf.get(k)
        if isinstance(v, dict) and you in v:
            out[k] = {you: v[you]}

    def robots(tab):
        if not isinstance(tab, dict):
            return None
        return {k: (r if k == you else {x: r[x] for x in ROBOT_PUBLIC if x in r})
                for k, r in tab.items() if isinstance(r, dict)}

    if isinstance(sf.get("robots"), dict):
        out["robots"] = robots(sf["robots"])
    pts = []
    for p in sf.get("points") or []:
        if isinstance(p, dict):
            q = {k: v for k, v in p.items() if k != "robots"}
            r = robots(p.get("robots"))
            if r is not None:
                q["robots"] = r
            pts.append(q)
    if pts:
        out["points"] = pts
    sv = []
    for x in sf.get("serves") or []:
        if isinstance(x, dict):
            sv.append(x if x.get("server") == you else {k: x[k] for k in SERVE_PUBLIC if k in x})
    if sv:
        out["serves"] = sv
    return out
