"""Sequential probability ratio test for placing a new entrant (the stopping rule of procedure "sprt").

For an opponent j already on the board, the two simple hypotheses are
    H0: the entrant is d Elo BELOW j        H1: the entrant is d Elo ABOVE j
The opponents' ratings are taken from the board WITHOUT the entrant's matches (fixed while it is placed), and the
log-likelihood ratio uses ALL of the entrant's matches, not only those against j:
    LLR_j = sum_m [ log P(result_m | theta = theta_j + d) - log P(result_m | theta = theta_j - d) ]
with P(win against o | theta) = 1 / (1 + exp(theta_o - theta)) and a draw as half a win. Wald's bounds:
decided ABOVE j when LLR_j >= log((1 - beta) / alpha), BELOW when LLR_j <= log(beta / (1 - alpha)).
Each match is a game against one opponent, so this is Fishtest's SPRT (elo0 = -d, elo1 = +d against a fixed
reference) with the reference moving along the ladder: a binary insertion where each comparison stops as soon as the
evidence suffices. Using every match lets a one-match-per-pair format reach a decision at all.
"""
from __future__ import annotations

import math

from .rating import K, fit
from .records import time_sorted


def bounds(alpha: float, beta: float) -> tuple:
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


def _loglik_entrant(own, entrant, theta_e, theta):
    ll = 0.0
    for m in own:
        o = m.opponent_of(entrant)
        p = 1.0 / (1.0 + math.exp(theta[o] - theta_e))
        s = m.score_of(entrant)
        ll += s * math.log(p) + (1.0 - s) * math.log(1.0 - p)
    return ll


def llr(own: list, entrant: str, pivot: str, theta: dict, d_elo: float) -> float:
    d = d_elo / K
    return (_loglik_entrant(own, entrant, theta[pivot] + d, theta)
            - _loglik_entrant(own, entrant, theta[pivot] - d, theta))


def decisions(matches: list, entrant: str, pool: list, cfg) -> dict:
    """{opponent: +1 above / -1 below / 0 undecided} and the board ratings used (natural units)."""
    base = [m for m in matches if not m.involves(entrant)]
    own = time_sorted(m for m in matches if m.involves(entrant))
    bf = fit(base, entrants=pool)
    theta = {n: bf.elo(n) / K for n in bf.entrants}
    lo, hi = bounds(cfg.sprt_alpha, cfg.sprt_beta)
    out = {}
    for j in pool:
        x = llr(own, entrant, j, theta, cfg.sprt_elo)
        out[j] = 1 if x >= hi else (-1 if x <= lo else 0)
    return {"decided": out, "theta": theta}


def next_sprt(matches, entrant, pool, eligible, counts, seat, cfg):
    from .schedule import Decision
    info = decisions(matches, entrant, pool, cfg)
    theta = info["theta"]
    ladder = sorted(pool, key=lambda n: (-round(theta[n], 12), n))
    undecided = [j for j in ladder if info["decided"][j] == 0]
    if len(undecided) <= cfg.sprt_undecided:
        return Decision(None, reason=f"placed: {len(undecided)} opponent(s) undecided")
    pivot = undecided[(len(undecided) - 1) // 2]
    if pivot in eligible:
        return Decision(pivot, seat, "sprt", "pivot: middle of the undecided opponents")
    opp = min(eligible, key=lambda o: (round(abs(theta[o] - theta[pivot]), 12), counts.get(o, 0), o))
    return Decision(opp, seat, "sprt", "closest to the pivot (pivot met as often as allowed)")
