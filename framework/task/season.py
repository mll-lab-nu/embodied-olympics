"""The round-robin standings a Task's seat is told about (decisions 10-28 "赛事细则（补）" and 10-30 "自然度（改 10-29）"):
the season section of RULES.md (`game rules`) and the one pointer line of the instruction's Rules section. The
standings themselves are computed by framework/competition/league.py (rule league_table@1) with the same order.

    league_task(ts) -> bool         a two-side Task of a league sport: its match is won on goals and a level match
                                    goes to a shoot-out (sport.toml [tiebreaks] order "goals", then "shootout"), so a
                                    round-robin match can be level after regular time (the football rule of 10-28)
    gait_tiebreak(ts) -> bool       the Engineer track of a legged body: the gait score before lots
    order(ts) -> list[str]          the tiebreak order of the standings
    rules_lines(ts) -> list[str]    RULES.md's season section ([] for other tasks)
    POINTER                         the instruction's line ([] for other tasks: pointer(ts))

The gait score is named only in `game rules`; the instruction says nothing about gait or naturalness (Chi 10-30).
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEAGUE_ORDER = ("goals", "shootout")                      # the first two of a league sport's [tiebreaks] order
LEGGED_KINDS = ("legs", "legged")                         # bodies/<robot>/body.toml [body] kind of a walking robot
POINTER = "Ties on points in the round-robin standings are broken in the order given in `game rules`."


def body_kind(name: str) -> str | None:
    """bodies/<name>/body.toml [body] kind (read without tomllib: the aggregation runs on python 3.10 too)."""
    try:
        text = (REPO / "bodies" / str(name) / "body.toml").read_text()
    except OSError:
        return None
    sec = re.search(r"^\[body\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    m = re.search(r'^kind\s*=\s*"([^"]+)"', sec.group(1) if sec else "", re.M)
    return m.group(1) if m else None


def _entrant_sides(ts: dict) -> list:
    return [s for s in (ts.get("slots") or {}).get("sides") or [] if s.get("kind", "entrant") == "entrant"]


def tiebreak_order(sport: str) -> list[str]:
    """sports/<sport>/sport.toml [tiebreaks] order (read without tomllib: the aggregation runs on python 3.10 too)."""
    try:
        text = (REPO / "sports" / str(sport) / "sport.toml").read_text()
    except OSError:
        return []
    sec = re.search(r"^\[tiebreaks\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    m = re.search(r"^order\s*=\s*\[([^\]]*)\]", sec.group(1) if sec else "", re.M)
    return re.findall(r'"([^"]+)"', m.group(1)) if m else []


def league_sport(sport: str) -> bool:
    return tuple(tiebreak_order(sport)[:2]) == LEAGUE_ORDER


def league_task(ts: dict) -> bool:
    return len(_entrant_sides(ts)) == 2 and league_sport(ts.get("sport") or "")


def gait_tiebreak(ts: dict) -> bool:
    """The gait score breaks ties before lots: a league Task on the Engineer track whose robots are all legged
    (they walk on a gait the model builds; the Athlete track walks on the vendor's interface, and wheeled or planar
    robots have no gait)."""
    if not league_task(ts) or ts.get("track") != "engineer":
        return False
    bodies = {r.get("body") for r in (ts.get("slots") or {}).get("robots") or []}
    return bool(bodies) and all(body_kind(b) in LEGGED_KINDS for b in bodies)


def order(ts: dict) -> list[str]:
    return (["points", "goal difference", "goals scored", "head-to-head", "fewest fouls", "fewest card points"]
            + (["gait score"] if gait_tiebreak(ts) else []) + ["lots"])


def pointer(ts: dict) -> list[str]:
    return [POINTER] if league_task(ts) else []


def rules_lines(ts: dict) -> list[str]:
    """RULES.md's section on the round-robin standings (Championship), for a league Task."""
    if not league_task(ts):
        return []
    gait = gait_tiebreak(ts)
    lines = ["", "## Season: the round-robin standings", "",
             "In a round robin (the Championship) every pair of teams plays one match. Each match scores in the "
             "standings: a win 3 points, a draw 1, a loss 0. A match level after regular time is a draw in the "
             "standings; the shoot-out it then goes to decides that match's winner only (playoffs and other "
             "single matches are decided as stated above). A team that resigns or does not show loses the match.",
             "", "Teams level on points are ranked by, in this order:", "",
             "1. goal difference over the round robin (goals scored minus goals conceded, regular time);",
             "2. goals scored over the round robin;",
             "3. head-to-head: among the teams still level, the points, then the goal difference, then the goals "
             "scored in the matches between them;",
             "4. fewest fouls (the fouls and penalties the referee called on the team's robots in the match);",
             "5. fewest card points (a yellow card 1, a red card 3; a sport without cards: 0);"]
    if gait:
        lines += ["6. the gait score, higher first: in each of the team's round-robin matches, how many of twelve "
                  "walking measures of its robots that lie in the range of human walking, then the mean over its "
                  "matches. The measures are taken on the replayed match, on stretches of at least 3 s in which a "
                  "robot walks forward in play (at least 0.2 m/s along its heading, at most 0.2 m/s sideways, turning "
                  "at most 0.5 rad/s; upright, on the field, not held by the referee; the first second of each "
                  "stretch left out): the stance share (0.58-0.70), the double-support share (0.16-0.40), foot "
                  "slip per step (at most 5 mm), left-right step-time asymmetry (at most 0.06), trunk pitch and "
                  "trunk roll oscillation (0.5-2.5 degrees RMS each), knee flexion range (55-70 degrees), arm swing "
                  "at the shoulder (20-45 degrees), arm swing against the same-side leg (correlation -1 to -0.5), "
                  "the mechanical cost of transport (0.03-0.08), and step length and cadence against a human of the "
                  "robot's leg length at the same speed (0.8-1.25 each). A team with less than 5 s of such walking "
                  "in a match counts 0 for that match. It is used only here, as a tiebreak.",
                  "7. lots (drawn in advance from the competition's identity)."]
    else:
        lines += ["6. lots (drawn in advance from the competition's identity)."]
    return lines


__all__ = ["LEAGUE_ORDER", "POINTER", "league_sport", "tiebreak_order", "league_task", "gait_tiebreak", "order", "pointer", "rules_lines",
           "body_kind"]
