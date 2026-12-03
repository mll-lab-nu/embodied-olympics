"""The Open Ranking Protocol, version 1.5: every number the protocol fixes, the published tie-break hash, the committed
seed order and canonical hashing of published records.

Every decision of the protocol (seeding opponent, next official opponent, next series, status, rungs) is a pure
function of the published history and of the parameters below. Where two candidates are equally good, the one with
the smaller tie-break key wins:

    key(parts) = sha256("openrank-protocol/1.5" | part_1 | part_2 | ...) as hex      ("|" joins, UTF-8)

The parts always name the board, the entrant (or program) the decision is about, the candidate, and the number of
records the decision has seen, so a tie is broken differently on every board and every step, and nobody can choose
an entrant name that wins ties everywhere.

Seeds. Each board has a committed hidden seed cell (`hidden-pool/<cell>/<index>`, values held by the trusted runner,
sha256 commitments published before the board opens). The j-th match the protocol schedules on a board (j = 0, 1, ...)
takes the index at position j of the cell's indices ordered by sha256(reveal | cell | index), as the repository's
committed draw (framework/competition/seeds.py, method sha256-rank). sha256(reveal) is published when the board
opens and `reveal` when the board's rating version closes, so every seed choice can be checked afterwards and nobody
can steer a seed to a match before it is played.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

PROTOCOL = "openrank-protocol/1.5"

def key(*parts) -> str:
    """The published tie-break key (lower wins)."""
    return hashlib.sha256("|".join([PROTOCOL] + [str(p) for p in parts]).encode("utf-8")).hexdigest()


def canonical(obj) -> str:
    """Canonical JSON (sorted keys, no spaces, UTF-8): the form every published hash is taken over."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def seed_order(reveal: str, cell: str, pool_size: int) -> list:
    """The cell's indices in committed-draw order: sorted by sha256(reveal|cell|index) (the hex digest), then index."""
    return sorted(range(pool_size), key=lambda i: (hashlib.sha256(f"{reveal}|{cell}|{i}".encode()).hexdigest(), i))


def seed_ref(reveal: str, cell: str, pool_size: int, j: int) -> str:
    """The seed reference of the j-th scheduled match of a board (0-based). Raises when the cell is used up."""
    if j < 0 or j >= pool_size:
        raise ValueError(f"seed cell {cell} has {pool_size} seeds; match {j} needs a new cell (a new rating version)")
    return f"hidden-pool/{cell}/{seed_order(reveal, cell, pool_size)[j]}"


def commitment(reveal: str) -> str:
    """What is published when a board opens: sha256 of the reveal string."""
    return hashlib.sha256(reveal.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class LadderParams:
    """The program pool of v1.4 (unchanged in v1.5) is a LADDER: every rung sorted by level. The references are ordinary rungs."""
    references: tuple = ("L1", "L2", "L3", "PP")   # scripted references (PP = the practice player): ordinary rungs;
                                                     # their results also score finals for the rung choice
    rungs_per_model: int = 2             # a model's most representative Episodic final programs (nearest its median)
    best_rungs: int = 1                  # plus its own strongest (non-broken) Episodic final program
    ref_games: int = 2                   # rung choice only: games v each reference for finals without such results
    founding: str = "round_robin"        # founding: every pair of rungs of different models (each reference counts as a
                                         # model of its own, so the references also meet each other), rung_games each
    fit_prior: float = 0.05              # the joint ladder fit: half-win prior per rung, as a fraction of a game
                                         # (0.05 = a twentieth of a win and of a loss against a virtual rung at the
                                         # centre); v1.3 used 0.5, which squeezed a neighbour-linked ladder
    neighbours: int = 0                  # new rungs: extra neighbour games (other models' rungs and references) on each
                                         # side ... (0, decided 11-23: a new rung joins with its rung-choice games only;
                                         # 3 or 5 may be added when many models crowd the top)
    rung_games: int = 2                  # ... this many games against each (one per seat); also per founding pair
    regulation_only: tuple = ("PP",)     # every game against these (live or offline, seeding included) counts the
                                         # regulation result only: level at full time = 0.5, no shoot-out, no extra
                                         # time (the runner's draws flag); model-v-model matches keep the sport's own
    entrant_rungs: int = 4               # a seeding program plays the rungs nearest its predicted level ...
    entrant_rounds: int = 2              # ... and up to this many more rounds of the nearest rungs not yet played
    keep_below: int | None = None        # upkeep: rungs kept in scheduling below the lowest rung of an active board
                                         # model (lower ones retired from scheduling, kept on record and in the fit);
                                         # None: no retirement (decided 11-23; revisit above ~15 board models)
    index_tie_points: float = 2.0        # external index: scores this close count as the same rung (start higher)
    mirror_colours: bool = False         # the runner mirrors colours / team fields for a frozen program in its other
                                         # seat (it always sees itself as its own team); False until implemented:
                                         # a side-locked program then plays only its official seat
    qual_reference: str = "L1"           # qualification floor: the sport's weakest scripted level (a sport with a lower,
                                         # retest-only level names it, e.g. badminton L1W) ...
    qual_min_share: float = 0.10         # ... a final qualifies as a rung candidate only if it acts, does not crash and
                                         # scores at least this share against it (rung-choice games or existing results)
    fill_broken: bool = False            # a model with fewer qualified finals than rungs_per_model uses only what
                                         # qualifies (1 rung, or none: then it stays off the ladder and out of the
                                         # mapping, still on the board); True: fill up with broken finals (flagged)


@dataclass(frozen=True)
class EpisodicParams:
    pool_matches: int = 2                # seeding: live matches against rungs (the newcomer's seat only runs a model)
    map_min_models: int = 4              # pool -> board mapping: a least-squares line board = a + b x pool level when
                                         # at least this many models are on both; fewer: b = 1, shift only
    map_sd_few: float = 150.0            # Elo: mapping error with fewer than map_min_models shared models (b = 1)
    map_sd_none: float = 300.0           # Elo: no shared model: the board median with this spread
    map_slope_rel: float = 0.4           # a fitted slope more than this fraction away from the ladder's founding slope
                                         # (same design) is flagged: ladder and board disagree
    map_slope_warn: tuple = (0.4, 0.95)  # fallback range when the ladder carries no founding slope (v1.4 fit:
                                         # wheeled soccer -19 founds at b = 0.67; +/- 40 %)
    max_per_pair: int = 1                # official matches per pair (one per pair, as the founding round robin)
    min_official: int = 4                # status: at least this many official matches ...
    rel_width: float = 1.15              # ... and an interval half-width at most this times the board median
    cap: int = 12                        # at most this many official matches
    info_floor: float = 0.05             # status: no eligible opponent carries this much expected information
                                         # (p(1-p) < 0.05: every remaining result is about 95 % certain)
    p_sep: float = 0.95                  # rank range: entrants above / below with at least this probability
    acceptance_share: float = 0.8        # acceptance test of a sport: this share of the cases (a board model entering
                                         # as if new) placed within one rank of its board rank ...
    acceptance_neighbour: float = 0.9    # ... and this share whose first official opponent is a board neighbour


@dataclass(frozen=True)
class ContinualParams:
    series_len: int = 7                  # K: matches per official series (odd: a series without draws has a winner;
                                         # v1.5: 7, the length the v1.0.1 wheeled-soccer series were played over)
    weights: str = "flat"                # every match of a series weighs 1 ("flat"); "linear": match k weighs k;
                                         # "late": only the second half counts
    discount: float = 0.5                # a series counts as discount x n_eff matches of information
    min_series: int = 2                  # at least this many series, against different opponents
    max_series: int = 2                  # a newcomer's entry: one series against each of its 2 nearest Continual
                                         # models (decided 11-23), then confirmed
    rel_width: float = 1.15              # status, as the Episodic board
    map_min_models: int = 4              # Episodic -> Continual mapping: line with at least this many shared models
    map_sd_few: float = 150.0            # Elo: mapping error with fewer shared models (b = 1, shift only)
    map_sd_none: float = 300.0           # Elo: no shared model: the board median with this spread
    map_slope_warn: tuple = (0.6, 1.4)
    p_sep: float = 0.95
    gate_reference: str = "L1"           # Continual eligibility: Episodic status confirmed and pool level at least
    gate_margin_elo: float = 0.0         # this reference's rating (in the pool version in use) plus this margin
    founding: str = "cycle"              # founding plan over the founders (continual.founding_plan): a triangle
    founders_top: int = 3                # founders: the top 3 models of the Episodic board (after pending entrants are
                                         # confirmed); lower models do not enter ("did not enter")
    entry_top: int = 4                   # a later model enters once its Episodic rank is within the top 4
    crossplay_checkpoints: tuple = ("kickoff:1", "final:2", "final:{K}")   # {K} = series_len
    crossplay_units: int = 3


@dataclass(frozen=True)
class Params:
    protocol: str = PROTOCOL
    pool: LadderParams = field(default_factory=LadderParams)
    episodic: EpisodicParams = field(default_factory=EpisodicParams)
    continual: ContinualParams = field(default_factory=ContinualParams)

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT = Params()
