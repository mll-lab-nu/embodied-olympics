"""The published history of one open board: the only input of every decision.

A history file is JSON. Every key containing "seed" is dropped while it is parsed (records.loads), so a hidden
seed value can never enter a decision; the history names seeds only by their public reference.

    {"protocol": "openrank-protocol/1.4", "revision": "<sport revision>" (optional),
     "board": "episodic" | "continual", "sport": "<sport id>", "rating_version": "1",
     "hidden_cell": "<cell>", "hidden_cell_size": 200, "reveal_sha256": "<sha256 of the reveal>",
     "pool": {... a ladder version as pool.Ladder.as_dict() ...}             (or "pool_file": "<path>")
     "entrants": [{"id", "founder": false, "active": true, "joined": 0, "external_index": 61.2 (optional),
                   "predecessor": "<board model>" (optional)}],
     "records": [ ... in time order ... ]}

Record types (every record may carry "id"; records the protocol scheduled carry "decided_at" = the number of records
that existed when the decision was taken, so an audit recomputes the decision from that prefix, and may carry
"protocol" = the protocol version they were decided under when it is earlier than the history's: the audit counts
those apart and does not recompute them):

    seeding      {"entrant", "rung", "score", "seat"}                            live match v a rung
    replay       {"entrant", "program", "checkpoint", "stage", "opponent", "score", "seat", "unit", "mirror"}
                 offline game against the ladder (unit = public label; stage: seeding | official | series |
                 checkpoint (a Checkpoint Evaluation replay against a reference) | rung (rung addition))
                 (seeding and replay are ladder-scale games: score = score share in regulation goals; or give
                 "goals": [own, opponent] and the score share is computed). A game against the practice player
                 counts the regulation result only: such a record decided by "shootout" or "overtime" is refused
    health       {"entrant", "program", "broken": "" | reason, "side_locked": bool}
                 a program's health from its games: broken (never acts / crashes / side-confused in its own seat)
                 or side-locked (side-confused in its other seat)
    official     {"a", "b", "score_a", "seat_a", "result": "valid" | "no_result", "decided_by" (optional)}
                 Episodic model-v-model match decided by the sport's own procedure; decided_by "regulation",
                 "overtime" (e.g. NCAA overtime), "shootout" (penalty shoot-out with sudden death: a shoot-out win is
                 a win, score_a 1 / 0) or "level" (a sport without overtime: 0.5). A coin toss is no outcome: a
                 record decided by "coin_toss" is refused
    series       {"series", "a", "b", "k", "score_a", "seat_a", "result"}         match k of an official series
    episodic     {"rating_version", "table": [{"entrant", "elo", "sd", "status", "pool_level"}]}
                 (Continual board only) the sport's Episodic board as published, appended whenever an entrant is
                 confirmed there: Continual eligibility and the first series opponent read the latest one
    status       {"entrant", "status": "confirmed", "why"}                         recorded when the rule holds
    retire       {"entrant"}                                                      no longer scheduled

Official and series scores are the verdict of the sport's own procedure for the entrant (or a): 1 win (also won in
overtime or on penalties), 0.5 level (only where the sport has no overtime: our basketball 3x3 and tennis), 0 loss.
A shoot-out that reaches the safety cap is a software fault: the run is void (rerun, never recorded). A no-show by a
model is a loss for its side; a void run is rerun by the runner on the same seed and never appears here; a fixture
whose reruns are used up is recorded with result "no_result" and counts for nobody.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import protocol, records
from .pool import Ladder

TYPES = ("seeding", "replay", "health", "official", "series", "episodic", "status", "retire")


@dataclass
class Entrant:
    id: str
    founder: bool = False
    active: bool = True
    joined: int = 0
    external_index: float | None = None
    predecessor: str | None = None          # the same vendor's previous model on the board (first seeding rung when
                                            # the entrant has no external index value)


@dataclass
class History:
    board: str
    sport: str
    entrants: list
    records: list
    pool: PoolVersion | None = None
    rating_version: str = "1"
    hidden_cell: str = ""
    hidden_cell_size: int = 0
    reveal: str | None = None                       # only after the version closes
    raw: dict = field(default_factory=dict)

    # ----------------------------------------------------------------- views
    def prefix(self, n: int) -> "History":
        return History(self.board, self.sport, self.entrants, self.records[:n], self.pool, self.rating_version,
                       self.hidden_cell, self.hidden_cell_size, self.reveal, self.raw)

    def entrant(self, e: str) -> Entrant:
        for x in self.entrants:
            if x.id == e:
                return x
        raise KeyError(e)

    def active(self, e: str) -> bool:
        if any(r["type"] == "retire" and r["entrant"] == e for r in self.records):
            return False
        return self.entrant(e).active

    def of_type(self, t: str) -> list:
        return [r for r in self.records if r["type"] == t]

    def confirmed(self, e: str) -> bool:
        return self.entrant(e).founder or any(r["type"] == "status" and r["entrant"] == e for r in self.records)

    def episodic_rows(self) -> dict:
        """{entrant: row} of the latest published Episodic table in the history (Continual board), or {}."""
        for r in reversed(self.records):
            if r["type"] == "episodic":
                return {row["entrant"]: row for row in r.get("table", [])}
        return {}

    def official_matches(self) -> list:
        """Valid Episodic matches as records.Match (time order = record order)."""
        out = []
        for i, r in enumerate(self.records):
            if r["type"] == "official" and r.get("result", "valid") == "valid":
                out.append(records.Match(self.sport, r["a"], r["b"], float(r["score_a"]), r.get("seat_a", "A"),
                                         float(i), str(r.get("id", ""))))
        return out

    def scheduled_count(self) -> int:
        """Matches the protocol has scheduled on this board (seeding, official, series): the position j of the next
        one in the committed seed order."""
        return sum(1 for r in self.records if r["type"] in ("seeding", "official", "series"))

    def next_seed(self) -> str | None:
        """The next match's seed reference when the reveal is known (after the version closes: for audits); else the
        position in the committed order."""
        j = self.scheduled_count()
        if self.reveal and self.hidden_cell:
            return protocol.seed_ref(self.reveal, self.hidden_cell, self.hidden_cell_size, j)
        return f"committed-draw position {j} of cell {self.hidden_cell or '?'}"


def _check(rec: dict, i: int):
    t = rec.get("type")
    if t not in TYPES:
        raise ValueError(f"record {i}: unknown type {t!r}")
    if t in ("seeding", "replay"):
        # pool scale: score share in regulation goals; "goals": [own, opponent] gives it
        if "goals" in rec:
            from .pool import score_share
            rec["score"] = score_share(*rec["goals"])
        if "score" in rec and not 0.0 <= float(rec["score"]) <= 1.0:
            raise ValueError(f"record {i}: score must be a score share in [0, 1]")
        opp = rec.get("rung") if t == "seeding" else rec.get("opponent")
        if opp in protocol.LadderParams().regulation_only and rec.get("decided_by") in ("shootout", "overtime"):
            raise ValueError(f"record {i}: a game against the practice player counts the regulation result only "
                             f"(level at full time = 0.5; no shoot-out, no extra time), not {rec['decided_by']!r}")
    else:
        for k in ("score", "score_a"):
            if k in rec and float(rec[k]) not in (0.0, 0.5, 1.0):
                raise ValueError(f"record {i}: {k} must be 1, 0.5 or 0")
        records.check_decided_by(rec, f"record {i}: ")
    if "decided_at" in rec and not 0 <= int(rec["decided_at"]) <= i:
        raise ValueError(f"record {i}: decided_at {rec['decided_at']} must be between 0 and {i}")


def from_dict(d: dict, base: Path | None = None) -> History:
    d = records.strip_seeds(d)
    if d.get("protocol", protocol.PROTOCOL) != protocol.PROTOCOL:
        raise ValueError(f"history of protocol {d.get('protocol')!r}; this code implements {protocol.PROTOCOL}")
    ents = [Entrant(str(e["id"]), bool(e.get("founder", False)), bool(e.get("active", True)), int(e.get("joined", 0)),
                    e.get("external_index"), e.get("predecessor")) for e in d.get("entrants", [])]
    ids = [e.id for e in ents]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate entrant ids")
    recs = list(d.get("records", []))
    for i, r in enumerate(recs):
        _check(r, i)
        for k in ("entrant", "a", "b"):
            if k in r and r[k] not in ids:
                raise ValueError(f"record {i}: {k} {r[k]!r} is not an entrant")
    pool = None
    if "pool" in d:
        pool = Ladder.from_dict(d["pool"])
    elif "pool_file" in d:
        p = Path(d["pool_file"])
        if base is not None and not p.is_absolute():
            p = base / p
        pool = Ladder.from_dict(records.load_json(p))
    rev = str(d.get("revision", ""))
    if pool is not None and rev and pool.revision and rev != pool.revision:
        raise ValueError(f"the ladder was founded on sport revision {pool.revision!r}, the board runs {rev!r}: "
                         "a revision change needs a new founding (a new ladder version 1)")
    return History(str(d.get("board", "episodic")), str(d.get("sport", "")), ents, recs, pool,
                   str(d.get("rating_version", "1")), str(d.get("hidden_cell", "")), int(d.get("hidden_cell_size", 0)),
                   d.get("reveal"), d)


def load(path) -> History:
    p = Path(path)
    return from_dict(records.load_json(p), p.parent)
