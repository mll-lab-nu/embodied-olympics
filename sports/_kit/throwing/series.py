"""The series of trials of a horizontal field event final (World Athletics TR 25), with eight athletes or fewer.

Every athlete has ROUNDS trials. Rounds 1-3 go in the draw order (bib 1, 2, ...); rounds 4-6 in the reverse ranking
after round 3 (TR 25.5: athletes without a valid trial first, in draw order). An athlete is credited with the best
of their trials; a tie is decided by the second best, then the third best and so on (TR 25.22); a complete tie is
decided by a drawing of lots (the last resort, not from the rulebook: there the athletes stay tied).
Pure data: no physics, no seats (athletes are bibs 1..N).
"""
from __future__ import annotations

ROUNDS = 6
REORDER_AFTER = 3


class Series:
    def __init__(self, n: int, lots: list, rounds: int = ROUNDS):
        self.n, self.rounds = n, rounds
        self.marks: dict[int, list] = {b: [] for b in range(1, n + 1)}       # per bib: float mark or None (foul)
        self.lots = dict(zip(range(1, n + 1), lots))                           # per bib: its lot (higher ranks higher)

    # ---------------------------------------------------------------- order
    def order(self, rnd: int) -> list[int]:
        """The bibs in the competing order of round `rnd` (1-based)."""
        bibs = list(range(1, self.n + 1))
        if rnd <= REORDER_AFTER:
            return bibs
        after = {b: self.marks[b][:REORDER_AFTER] for b in bibs}
        return sorted(bibs, key=lambda b: (key(after[b]), b))         # the lowest ranked first; ties in draw order

    def next(self) -> tuple[int, int] | None:
        """(round, bib) of the next trial, or None when the series is over."""
        for rnd in range(1, self.rounds + 1):
            for b in self.order(rnd):
                if len(self.marks[b]) < rnd:
                    return rnd, b
        return None

    def record(self, bib: int, value: float | None) -> None:
        self.marks[bib].append(value)

    # ---------------------------------------------------------------- results
    def best(self, bib: int) -> float | None:
        valid = [m for m in self.marks[bib] if m is not None]
        return max(valid) if valid else None

    def ranking(self) -> list[int]:
        """Bibs best first (TR 25.22, then the lots)."""
        return sorted(self.marks, key=lambda b: (key(self.marks[b]), self.lots[b]), reverse=True)

    def standings(self) -> list[dict]:
        out = []
        for rank, b in enumerate(self.ranking(), 1):
            out.append({"rank": rank, "bib": b, "marks": ["X" if m is None else m for m in self.marks[b]],
                        "best": self.best(b)})
        return out


def key(marks: list) -> tuple:
    """The ranking key: valid marks best first (TR 25.22: best, then second best ...)."""
    valid = sorted((m for m in marks if m is not None), reverse=True)
    return tuple(valid + [-1.0] * (ROUNDS - len(valid)))


def compare(series: Series, a: int, b: int, depth: int | None) -> int | None:
    """Which of two bibs ranks higher by their `depth` best marks (1 = the best only; None = all, TR 25.22), or None
    if those are equal."""
    ka, kb = key(series.marks[a]), key(series.marks[b])
    ka, kb = (ka, kb) if depth is None else (ka[:depth], kb[:depth])
    return None if ka == kb else (a if ka > kb else b)
