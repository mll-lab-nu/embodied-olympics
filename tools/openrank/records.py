"""Match records for the open ranking: loading (hidden seeds stripped first), normalising, solo results.

A head-to-head record (one match) is a dict; the normalised form is `Match`:
    board     the board (one sport, body and track: every board is ranked on its own)
    a, b      the two entrants
    score_a   1 a won, 0 b won, 0.5 a draw (a level result that the sport leaves level)
    seat_a    the seat entrant a held ("A" or "B"; default "A")
    order     position in time (smaller = earlier); ties keep the input order
    id        the match id (informational)
A solo record (one round of a one-entrant event) is `Solo(board, entrant, score, round)`.

Hidden seeds never enter this package: every loader drops each key that contains "seed" (any case) while the JSON is
parsed, at every depth, so a seed value is never held in memory, returned or printed. Positional rows (lists) cannot
be screened by key, so `from_rows` takes explicit column names and drops every column whose name contains "seed".
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SEATS = ("A", "B")


def _no_seed_pairs(pairs):
    return {k: v for k, v in pairs if "seed" not in str(k).lower()}


def strip_seeds(obj):
    """A copy of obj without any dict key containing "seed" (any case), at every depth."""
    if isinstance(obj, dict):
        return {k: strip_seeds(v) for k, v in obj.items() if "seed" not in str(k).lower()}
    if isinstance(obj, list):
        return [strip_seeds(v) for v in obj]
    return obj


def loads(text: str):
    """json.loads with every seed key dropped while parsing."""
    return json.loads(text, object_pairs_hook=_no_seed_pairs)


def load_json(path) -> object:
    """A JSON file (or JSON Lines when the name ends in .jsonl), seed keys dropped while parsing."""
    p = Path(path)
    text = p.read_text()
    if p.suffix == ".jsonl":
        return [loads(line) for line in text.splitlines() if line.strip()]
    return loads(text)


@dataclass(frozen=True)
class Match:
    board: str
    a: str
    b: str
    score_a: float
    seat_a: str = "A"
    order: float = 0.0
    id: str = ""

    def score_of(self, entrant: str) -> float:
        if entrant == self.a:
            return self.score_a
        if entrant == self.b:
            return 1.0 - self.score_a
        raise KeyError(entrant)

    def opponent_of(self, entrant: str) -> str:
        if entrant == self.a:
            return self.b
        if entrant == self.b:
            return self.a
        raise KeyError(entrant)

    def seat_of(self, entrant: str) -> str:
        if entrant == self.a:
            return self.seat_a
        if entrant == self.b:
            return "B" if self.seat_a == "A" else "A"
        raise KeyError(entrant)

    def involves(self, entrant: str) -> bool:
        return entrant in (self.a, self.b)


@dataclass(frozen=True)
class Solo:
    board: str
    entrant: str
    score: float
    round: int = 1


DECIDERS = ("regulation", "overtime", "shootout", "level")
REFUSED_DECIDERS = ("coin_toss",)


def check_decided_by(rec: dict, where: str = "") -> None:
    """A match is decided by the sport's own procedure: regulation, overtime (e.g. NCAA overtime), a penalty
    shoot-out with sudden death until decided (a shoot-out win is a win), or level where the sport has no overtime
    (0.5). A coin toss is no outcome; a shoot-out stopped by the safety cap is a software fault (the run is void)."""
    d = rec.get("decided_by")
    if d is None:
        return
    if d in REFUSED_DECIDERS:
        raise ValueError(f"{where}decided_by {d!r}: a coin toss is no match outcome (football is decided by a "
                         "shoot-out with sudden death; a shoot-out stopped by the safety cap is a void run)")
    if d not in DECIDERS:
        raise ValueError(f"{where}decided_by must be one of {DECIDERS}, got {d!r}")
    if d == "level" and "score_a" in rec and float(rec["score_a"]) != 0.5:
        raise ValueError(f"{where}decided_by 'level' needs score_a 0.5")
    if d in ("overtime", "shootout") and "score_a" in rec and float(rec["score_a"]) not in (0.0, 1.0):
        raise ValueError(f"{where}a match decided by {d} has a winner: score_a must be 1 or 0")


def _score(rec: dict) -> float:
    """a's rating score of an official match: the verdict of the sport's own procedure. Won in overtime or on
    penalties counts as a win, lost as a loss; a level result (only where the sport has no overtime) 0.5. The
    ladder's score-share fit uses regulation goals only."""
    check_decided_by(rec)
    if "score_a" in rec:
        s = float(rec["score_a"])
    elif "winner" in rec:
        w = rec["winner"]
        s = 0.5 if w in (None, "draw", "") else (1.0 if w in ("a", rec.get("a")) else 0.0)
        if w not in (None, "draw", "", "a", "b", rec.get("a"), rec.get("b")):
            raise ValueError(f"winner {w!r} is neither entrant")
    else:
        raise ValueError("a match needs score_a or winner")
    if s not in (0.0, 0.5, 1.0):
        raise ValueError(f"score_a must be 1, 0 or 0.5, got {s}")
    return s


def match_from_dict(rec: dict, board: str | None = None, index: int = 0) -> Match:
    rec = strip_seeds(rec)
    a, b = str(rec["a"]), str(rec["b"])
    if a == b:
        raise ValueError(f"a match needs two different entrants ({a})")
    seat = str(rec.get("seat_a", "A"))
    if seat not in SEATS:
        raise ValueError(f"seat_a must be A or B, got {seat}")
    return Match(board=str(rec.get("board", board or "")), a=a, b=b, score_a=_score(rec), seat_a=seat,
                 order=float(rec.get("order", index)), id=str(rec.get("id", "")))


def matches_from(records: Iterable[dict], board: str | None = None) -> list[Match]:
    """Normalise dict records (seed keys dropped). The input order is the default time order."""
    return [match_from_dict(r, board, i) for i, r in enumerate(records)]


def from_rows(rows: Iterable[list], columns: list[str], board: str | None = None) -> list[Match]:
    """Positional rows with named columns, e.g. columns ["id", "a", "b", "score_a"]. Columns whose name contains
    "seed" are dropped before anything else reads the row."""
    keep = [i for i, c in enumerate(columns) if "seed" not in c.lower()]
    out = []
    for i, row in enumerate(rows):
        rec = {columns[j]: row[j] for j in keep if j < len(row)}
        out.append(match_from_dict(rec, board, i))
    return out


def load_matches(path, board: str | None = None) -> list[Match]:
    """A match table: a JSON list of records, {"matches": [...]}, or JSON Lines; seeds stripped while parsing."""
    data = load_json(path)
    if isinstance(data, dict):
        data = data.get("matches", [])
    return matches_from(data, board)


def solos_from(records: Iterable[dict], board: str | None = None) -> list[Solo]:
    out = []
    for r in records:
        r = strip_seeds(r)
        out.append(Solo(board=str(r.get("board", board or "")), entrant=str(r["entrant"]), score=float(r["score"]),
                        round=int(r.get("round", 1))))
    return out


def boards_of(matches: Iterable[Match]) -> list[str]:
    return sorted({m.board for m in matches})


def on_board(matches: Iterable[Match], board: str) -> list[Match]:
    return [m for m in matches if m.board == board]


def entrants_of(matches: Iterable[Match]) -> list[str]:
    return sorted({e for m in matches for e in (m.a, m.b)})


def time_sorted(matches: Iterable[Match]) -> list[Match]:
    """Stable sort by order (input order breaks ties)."""
    ms = list(matches)
    return [m for _, m in sorted(enumerate(ms), key=lambda t: (t[1].order, t[0]))]
