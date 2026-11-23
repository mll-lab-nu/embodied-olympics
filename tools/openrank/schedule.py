"""Next match for a new entrant on one board: a pure function of the board's matches and the configuration.

Three procedures (Config.procedure):

  "design"  the placement of the Open Arena design: blocks of `block` matches against one
            opponent with the seats swapped inside the block; block 1 against the middle of the board, block 2 one
            step up after a winning block or one step down after a losing one (binary search on the ladder),
            block 3 against the nearest rating; then, if `extend`, further blocks against the nearest rating
            until the entrant is established (status.StabilityRule) or reaches `rule.cap` matches.
  "nearest" no fixed placement: every block goes to the eligible opponent whose rating is closest to the
            entrant's current estimate (the most informative single match under Bradley-Terry); stop when
            established or at the cap.
  "sprt"    binary insertion with a sequential probability ratio test (sprt.py): the pivot is the middle of
            the opponents the entrant is not yet decided against; stop when it is decided above or below every
            opponent but `sprt_undecided` of them, or at the cap.

Rules shared by the three:
  - Opponents come only from `pool` (established, active entrants of the board). Retired entrants and entrants
    that cannot play any more are left out of `pool` by the caller, but their past matches stay in the fit.
  - A pair meets at most `max_per_pair` times (default: one block). The founders' round robin played one match
    per pair, so `block=1, max_per_pair=1` reproduces that format; soccer is always one match per pair.
  - Seats: inside a block the seats alternate; a new block starts in the seat the entrant has held less often
    (A on a tie).
  - Every stop decision is taken at a block boundary, so a started pair is always completed.
  - Ties in any choice are broken by fewer meetings with that opponent, then by name: no randomness at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import sprt as sprt_mod
from .rating import Fit, fit
from .records import Match, time_sorted
from .status import StabilityRule, status

PROCEDURES = ("design", "nearest", "sprt")


@dataclass(frozen=True)
class Config:
    procedure: str = "design"
    block: int = 1                         # matches per meeting (1 = one per pair, as the Episodic round robin
                                           # and soccer; 2 = a seat-swapped pair, the original placement design)
    max_per_pair: int | None = None        # default = block
    placement: tuple = ("median", "updown", "nearest")
    extend: bool = True                    # after placement, more blocks until established or the cap
    rule: StabilityRule = field(default_factory=StabilityRule)
    sprt_elo: float = 200.0                # sprt: H1 entrant = pivot + d, H0 = pivot - d (Elo)
    sprt_alpha: float = 0.1
    sprt_beta: float = 0.1
    sprt_undecided: int = 1                # stop when at most this many opponents remain undecided

    @property
    def per_pair(self) -> int:
        return self.max_per_pair if self.max_per_pair is not None else self.block

    def __post_init__(self):
        if self.procedure not in PROCEDURES:
            raise ValueError(f"procedure must be one of {PROCEDURES}")
        if self.block < 1 or self.per_pair < 1:
            raise ValueError("block and max_per_pair must be at least 1")


@dataclass(frozen=True)
class Decision:
    opponent: str | None                   # None = stop
    seat: str | None = None                # the seat the NEW entrant takes
    step: str = ""                         # median / updown / nearest / pair / sprt
    reason: str = ""

    @property
    def stop(self) -> bool:
        return self.opponent is None


def own_matches(matches: list, entrant: str) -> list:
    return time_sorted(m for m in matches if m.involves(entrant))


def blocks_of(own: list, entrant: str, block: int) -> list:
    """The entrant's matches cut into meetings: consecutive matches against one opponent, at most `block` each."""
    out = []
    for m in own:
        o = m.opponent_of(entrant)
        if out and out[-1][0] == o and len(out[-1][1]) < block:
            out[-1][1].append(m)
        else:
            out.append((o, [m]))
    return out


def _seat_for_new_block(own: list, entrant: str) -> str:
    a = sum(1 for m in own if m.seat_of(entrant) == "A")
    return "A" if a <= len(own) - a else "B"


def _pair_counts(own: list, entrant: str) -> dict:
    c = {}
    for m in own:
        o = m.opponent_of(entrant)
        c[o] = c.get(o, 0) + 1
    return c


def _ladder(f: Fit, names: list) -> list:
    """Strongest first; equal ratings by name."""
    return sorted(names, key=lambda n: (-round(f.elo(n), 9), n))


def _nearest(f: Fit, entrant: str, cands: list, counts: dict, target: float | None = None) -> str:
    t = f.elo(entrant) if target is None else target
    return min(cands, key=lambda o: (round(abs(f.elo(o) - t), 9), counts.get(o, 0), o))


def next_match(matches: list, entrant: str, pool: list, cfg: Config, *,
               founders: frozenset = frozenset()) -> Decision:
    """The next match the procedure asks for (or a stop). `matches`: every match of the board so far, the entrant's
    included; `pool`: the opponents it may meet (established, active)."""
    own = own_matches(matches, entrant)
    counts = _pair_counts(own, entrant)
    pool = sorted(set(pool) - {entrant})
    blocks = blocks_of(own, entrant, cfg.block)

    # 1) finish a started meeting (seats swapped)
    if blocks:
        o, ms = blocks[-1]
        if len(ms) < cfg.block and counts.get(o, 0) < cfg.per_pair and o in pool:
            last_seat = ms[-1].seat_of(entrant)
            return Decision(o, "B" if last_seat == "A" else "A", "pair", "complete the meeting with seats swapped")

    eligible = [o for o in pool if counts.get(o, 0) + 1 <= cfg.per_pair]
    seat = _seat_for_new_block(own, entrant)
    if not eligible:
        return Decision(None, reason="exhausted: no eligible opponent left")
    if len(own) >= cfg.rule.cap:
        return Decision(None, reason=f"cap: {len(own)} matches")

    if cfg.procedure == "sprt":
        return sprt_mod.next_sprt(matches, entrant, pool, eligible, counts, seat, cfg)
    f = fit(matches, entrants=pool + [entrant])

    k = len(blocks)
    if cfg.procedure == "design" and k < len(cfg.placement):
        step = cfg.placement[k]
    else:
        st = status(f, entrant, cfg.rule, founders=founders)
        if own and st["status"] == "established":
            return Decision(None, reason=f"established ({st['why']})")
        if cfg.procedure == "design" and not cfg.extend:
            return Decision(None, reason="placement done")
        step = "nearest"

    if step == "median":
        lad = _ladder(f, eligible)
        return Decision(lad[(len(lad) - 1) // 2], seat, "median", "middle of the board")
    if step == "updown" and blocks:
        ref, ms = blocks[-1]
        score = sum(m.score_of(entrant) for m in ms) / len(ms)
        if score != 0.5 and ref in f.entrants:
            if score > 0.5:
                side = _ladder(f, [o for o in eligible if f.elo(o) > f.elo(ref)])
                pick = side[len(side) // 2] if side else None
            else:
                side = _ladder(f, [o for o in eligible if f.elo(o) < f.elo(ref)])
                pick = side[(len(side) - 1) // 2] if side else None
            if pick is not None:
                return Decision(pick, seat, "updown", "stronger after a win" if score > 0.5 else "weaker after a loss")
    return Decision(_nearest(f, entrant, eligible, counts), seat, "nearest", "closest current rating")
