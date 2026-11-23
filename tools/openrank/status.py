"""Provisional / established status of one entrant on one board, from an explicit rule.

An entrant is ESTABLISHED when it has played at least `min_matches` and one of these clauses holds (a clause set to
None is off):
  - width:     the half-width of its 95 % interval is at most `max_halfwidth_elo`;
  - relative:  that half-width is at most `rel_width` times the median half-width of the other entrants of the board
               (as precise as the entrants already on the board; on a board where every pair met once the
               absolute widths stay large, so this is the clause that can apply there);
  - place:     its rank range (Fit.rank_range with `p_sep`) spans at most `max_rank_span` places;
  - cap:       it has played `cap` matches on the board (min_matches does not apply);
  - exhausted: no eligible opponent is left (it met everyone it may meet; min_matches does not apply);
  - placed:    the sequential procedure placed it (schedule procedure "sprt"; min_matches does not apply).
Otherwise it is PROVISIONAL. The result names the clause that decided. Founders (the starting round robin) are
established by definition.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from .rating import Fit


@dataclass(frozen=True)
class StabilityRule:
    min_matches: int = 3
    max_halfwidth_elo: float | None = None
    rel_width: float | None = 1.15
    max_rank_span: int | None = 2
    p_sep: float = 0.95
    cap: int = 12


def status(fit: Fit, entrant: str, rule: StabilityRule, *, exhausted: bool = False, placed: bool = False,
           founders: frozenset = frozenset()) -> dict:
    n = fit.played.get(entrant, 0) if entrant in fit.entrants else 0
    out = {"entrant": entrant, "played": n}
    if entrant in founders:
        out.update(status="established", why="founder")
        return out
    if entrant not in fit.entrants or n == 0:
        out.update(status="provisional", why="no matches")
        return out
    hw = fit.halfwidth(entrant)
    others = [fit.halfwidth(e) for e in fit.entrants if e != entrant and fit.played.get(e, 0) > 0]
    ref = statistics.median(others) if others else None
    best, worst = fit.rank_range(entrant, rule.p_sep)
    out.update(halfwidth_elo=round(hw, 1), board_median_halfwidth_elo=None if ref is None else round(ref, 1),
               rank_range=[best, worst])
    enough = n >= rule.min_matches
    why = ""
    if enough and rule.max_halfwidth_elo is not None and hw <= rule.max_halfwidth_elo:
        why = "width"
    elif enough and rule.rel_width is not None and ref is not None and hw <= rule.rel_width * ref:
        why = "relative"
    elif enough and rule.max_rank_span is not None and worst - best + 1 <= rule.max_rank_span:
        why = "place"
    elif n >= rule.cap:
        why = "cap"
    elif exhausted:
        why = "exhausted"
    elif placed:
        why = "placed"
    out.update(status="established" if why else "provisional", why=why)
    return out
