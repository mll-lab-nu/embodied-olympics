"""Replay the procedure as if an entrant were new.

`replay_as_new` takes a board's full match table, removes one entrant's matches, and lets the procedure ask for
matches one at a time. An oracle answers each request:
  TableOracle  reveals a real match of the table between the entrant and the requested opponent (the requested seat
               if such a match exists, else any; the earliest unused one). When none is left, that opponent counts
               as unable to play again and leaves the pool for the rest of the replay.
  BTOracle     draws a result from a Bradley-Terry model with given Elo ratings (numpy PCG64, fixed seed), for
               simulated boards with more matches per pair than the real table has.
Same table, same configuration, same seed -> the same replay, decision by decision.
"""
from __future__ import annotations

import math

import numpy as np

from .rating import K, fit
from .records import Match, time_sorted
from .schedule import Config, next_match
from .status import status


class TableOracle:
    def __init__(self, matches: list, entrant: str):
        self.entrant = entrant
        self.left = time_sorted(m for m in matches if m.involves(entrant))

    def play(self, opponent: str, seat: str):
        cands = [m for m in self.left if m.opponent_of(self.entrant) == opponent]
        if not cands:
            return None
        same = [m for m in cands if m.seat_of(self.entrant) == seat]
        m = (same or cands)[0]
        self.left.remove(m)
        return m


class BTOracle:
    def __init__(self, elo: dict, entrant: str, board: str, seed: int, draw: float = 0.0):
        self.elo, self.entrant, self.board, self.draw = dict(elo), entrant, board, draw
        self.rng = np.random.default_rng(seed)
        self.n = 0

    def play(self, opponent: str, seat: str):
        p = 1.0 / (1.0 + math.exp(-(self.elo[self.entrant] - self.elo[opponent]) / K))
        u = float(self.rng.random())
        if u < self.draw:
            s = 0.5
        else:
            s = 1.0 if float(self.rng.random()) < p else 0.0
        self.n += 1
        return Match(self.board, self.entrant, opponent, s, seat_a=seat, order=1e9 + self.n, id=f"sim{self.n}")


def replay_as_new(matches: list, entrant: str, cfg: Config, *, oracle=None, retired: frozenset = frozenset(),
                  pool: list | None = None, max_steps: int = 1000) -> dict:
    """Run the procedure for `entrant` against the rest of the board. Returns the trace and the final fit."""
    base = [m for m in matches if not m.involves(entrant)]
    if pool is None:
        pool = sorted({e for m in base for e in (m.a, m.b)} - set(retired) - {entrant})
    pool = list(pool)
    oracle = oracle or TableOracle(matches, entrant)
    revealed, trace, gone = [], [], []
    reason = "max_steps"
    order0 = max([m.order for m in base], default=0.0) + 1.0
    for _ in range(max_steps):
        d = next_match(base + revealed, entrant, pool, cfg)
        if d.stop:
            reason = d.reason
            break
        m = oracle.play(d.opponent, d.seat)
        if m is None:
            pool.remove(d.opponent)
            gone.append(d.opponent)
            continue
        m = Match(m.board, m.a, m.b, m.score_a, m.seat_a, order0 + len(revealed), m.id)
        revealed.append(m)
        trace.append({"n": len(revealed), "opponent": d.opponent, "seat": m.seat_of(entrant), "step": d.step,
                      "score": m.score_of(entrant)})
    final = fit(base + revealed, entrants=pool + [entrant])
    st = status(final, entrant, cfg.rule, exhausted=reason.startswith("exhausted"), placed=reason.startswith("placed"))
    return {"entrant": entrant, "used": len(revealed), "stop": reason, "trace": trace, "fit": final,
            "status": st, "revealed": revealed, "unavailable": gone}
