"""Continual-learning dimension: a series of matches against one FIXED opponent, workspace kept between matches.

Each match of the series gives the entrant a result r_t (1 win, 0.5 draw left level, 0 loss) and a score share
s_t = own / (own + opponent) of the sport's points (0:0 counts 0.5), so a shut-out series still shows movement.

Metrics of one series (t = 1 .. K):
    first        s_1                       the level at the first meeting (the initial ability against this opponent)
    adapted      mean of s over the last m the level after learning (m = 4 by default)
    gain         adapted - first
    area         mean of s over the whole series (the area under the learning curve, normalised to [0, 1])
    settled_at   1 + the last match whose result differs from the final result (1 = never changed)
    elo          Elo against the fixed opponent from the last m matches, with the half-win prior of rating.py:
                 400 log10((S + 0.5) / (m - S + 0.5)), S = sum of the last m score shares; the opponent sits at 0, so
                 every entrant's series lands on one scale without replaying anybody
Stopping rule (the series length K is not fixed): play at least k_min matches; stop at the first t >= k_min at which the
last `agree` results are equal; otherwise stop at k_max. Pure functions, no random numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

K = 400.0 / math.log(10.0)


def score_share(own: float, opp: float) -> float:
    tot = own + opp
    return 0.5 if tot == 0 else own / tot


def result_of(own: float, opp: float, decided: str | None = None) -> float:
    """1 / 0.5 / 0 from the points; `decided` ("own" / "opp") settles a level score (shoot-out, tie-break)."""
    if own > opp:
        return 1.0
    if own < opp:
        return 0.0
    return {"own": 1.0, "opp": 0.0}.get(decided or "", 0.5)


@dataclass(frozen=True)
class StopRule:
    k_min: int = 6
    k_max: int = 10
    agree: int = 4


def should_stop(results: list, rule: StopRule = StopRule()) -> tuple:
    """(stop?, reason) after len(results) matches."""
    t = len(results)
    if t >= rule.k_max:
        return True, f"k_max {rule.k_max}"
    if t >= rule.k_min and t >= rule.agree and len(set(results[-rule.agree:])) == 1:
        return True, f"last {rule.agree} results agree"
    return False, ""


def stop_point(results: list, rule: StopRule = StopRule()) -> int:
    """The series length the rule would have played on a recorded series (len(results) if it never stops earlier)."""
    for t in range(1, len(results) + 1):
        if should_stop(results[:t], rule)[0]:
            return t
    return len(results)


def settled_at(results: list) -> int:
    t = len(results)
    while t > 1 and results[t - 2] == results[-1]:
        t -= 1
    return t


def elo_vs_fixed(shares: list) -> float:
    s, n = float(sum(shares)), len(shares)
    return K * math.log((s + 0.5) / (n - s + 0.5))


def elo_interval(shares: list) -> list:
    """Normal 95 % interval on the logit scale (information of n + 1 games at the estimated share)."""
    s, n = float(sum(shares)), len(shares)
    p = (s + 0.5) / (n + 1)
    se = 1.0 / math.sqrt((n + 1) * p * (1 - p))
    c = elo_vs_fixed(shares)
    return [c - 1.959963984540054 * K * se, c + 1.959963984540054 * K * se]


def metrics(shares: list, results: list, m: int = 4) -> dict:
    if not shares or len(shares) != len(results):
        raise ValueError("a series needs one share and one result per match")
    last = shares[-m:]
    adapted = sum(last) / len(last)
    return {"n": len(shares), "first": shares[0], "adapted": adapted, "gain": adapted - shares[0],
            "area": sum(shares) / len(shares), "settled_at": settled_at(results),
            "wins_last": sum(1 for r in results[-m:] if r == 1.0), "elo": elo_vs_fixed(last),
            "elo_interval": elo_interval(last)}


def table(series: dict, m: int = 4, rule: StopRule | None = None) -> list:
    """{entrant: (shares, results)} -> rows strongest-after-learning first. With `rule`, each series is cut where the
    stopping rule would have stopped it. Ties: higher area, then name."""
    rows = []
    for e, (sh, rs) in series.items():
        if rule is not None:
            k = stop_point(rs, rule)
            sh, rs = sh[:k], rs[:k]
        r = metrics(sh, rs, m)
        r["entrant"] = e
        rows.append(r)
    rows.sort(key=lambda r: (-round(r["elo"], 9), -round(r["area"], 9), r["entrant"]))
    for i, r in enumerate(rows):
        r["rank"] = 1 + sum(1 for o in rows if round(o["elo"], 9) > round(r["elo"], 9))
    return rows

