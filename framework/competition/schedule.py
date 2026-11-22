"""Scheduling strategies (`schedule.strategy` = name@version; fwspec competition.schema.yaml). A strategy turns the
frozen parameters and the entrants into planned fixtures: which Task, which entrant in each entrant seat (the Task
declares the slots, platform sides are never filled), which seed, which side moves first, and for persistent lines
the line of each seat and the fixtures it waits for. The Competition driver turns a plan row into a sealed Fixture
when it can be played (fresh: at once; persistent: after both lines' previous fixtures have their results).

    round_robin@1         fresh duel / team: every pair, several seeds, each seed twice with the seats swapped
    round_robin_serial@1  persistent duel: lines per entrant, cycles, a new seed per line and fixture, serial lines
                          (a team format, several seats per side: one line per seat position of the entrant's side,
                          L-<entrant>-<k>; all of an entrant's lines move together)
    round_robin_knockout_serial@1
                          persistent duel: a single round robin in rounds, then a knockout seeded by the round-robin
                          table (semi-finals 1 v 4, 2 v 3, final, bronze); serial lines
    grand_prix@1          N sides in one fixture (races): fixed or rotating seats, rotating start positions
    open_board@1          one entrant against the Task's platform side, the same seed set for everyone, entrants
                          admitted over time (fresh only)
    open_board_serial@1   persistent solo series: one line per entrant (one seat, against nothing or the Task's
                          platform side), the same seeds in the same order for everyone, serial lines
    ladder@1              one entrant against platform opponent levels (one Task per level), all levels or climbing
    heats_final@1         a time trial ranks the entrants, snake-seeded heats, the heats' first places fly a final
                          (a multi-entrant race after FAI F9U / MultiGP: 6 entrants -> two heats of 3 -> a final of 4)

Draws (core 0.5.2): params.draws = allowed | decided (absent = decided). Only the round robins
(round_robin@1, round_robin_serial@1, the round robin of round_robin_knockout_serial@1) may plan fixtures that allow
a draw (a football Championship round robin: a level match ends as a draw); a playoff or an open board is always
decided (the shoot-out). framework/competition/validate.py checks the rest (every Task has a draw point, the
aggregation counts draws) and refuses a round robin of Tasks that all have a draw point when draws is absent: such a
definition writes allowed or decided down.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from itertools import combinations

from . import seeds as seeds_mod


@dataclass
class Planned:
    fixture_id: str
    task: str                                  # task key (one of the competition's tasks)
    seats: dict                                # seat -> entrant
    seed: dict                                 # {kind: hidden, ref} | {kind: dev, value}
    first: str
    labels: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)  # persistent: seat -> line
    depends_on: list = field(default_factory=list)
    draws: bool = False                        # core 0.5.2: the fixture allows a draw (params.draws = allowed)

    def as_event(self) -> dict:
        return {"fixture_id": self.fixture_id, "task": self.task, "seats": dict(self.seats), "seed": dict(self.seed),
                "first": self.first, "labels": dict(self.labels), "lines": dict(self.lines),
                "depends_on": list(self.depends_on), **({"draws": True} if self.draws else {})}


@dataclass
class Context:
    comp: object                               # model.Competition
    tasks: dict                                # task key -> model.TaskInfo (None: unknown)
    entrants: list                             # entrant names, in admission order
    state: object = None                       # ledger.LedgerState (admit / advance)


class StrategyError(ValueError):
    pass


DRAWS = ("allowed", "decided")
# The tiebreak steps that are our last resort, not from the sport's rulebook (sport.toml [tiebreaks] order).
LAST_RESORT = ("coin_toss", "lot", "lots")


def round_robin_draws(ts: dict) -> tuple[str, str]:
    """The sport's own rule for a level round-robin match (Chi 11-22: follow the real sport): ("allowed" | "decided",
    why). It is `eo comp define`'s default for params.draws and what `eo comp check` compares a stated value with.
    Read from the Task's draw point (TaskSpec scoring.draws.after) and its sport's [tiebreaks] order
    (framework/task/season.py):
      - no draw point, or not two entrant sides: decided (nothing to choose);
      - a league sport (football: "goals" then "shootout"): allowed. A level group-stage or league match is a draw
        (FIFA / IFAB competition practice); the shoot-out is a knockout procedure;
      - a tiebreak of the sport's own after the draw point (American football's overtime): decided. The sport plays
        it in every game, so it settles the level match; the coin toss only if it cannot finish;
      - only our last resort after the draw point (the coin toss: 3x3 basketball, which plays no overtime, D2;
        tennis, whose one tie-break game is the match and ends level only at our 10:10 / D8 bounds): allowed, never
        a coin toss.
    Applies to new competition definitions; a played match keeps the rule it was played under."""
    from framework.task import season  # noqa: PLC0415
    ts = ts or {}
    after = ((ts.get("scoring") or {}).get("draws") or {}).get("after")
    sides = [s for s in (ts.get("slots") or {}).get("sides") or [] if s.get("kind", "entrant") == "entrant"]
    if not after or len(sides) != 2:
        return "decided", "not a round-robin Task with a draw point (two entrant sides, TaskSpec scoring.draws)"
    sport = str(ts.get("sport") or "")
    if season.league_sport(sport):
        return "allowed", ("football: a level round-robin (group-stage, league) match is a draw (FIFA / IFAB "
                           "competition practice); the shoot-out is for knockout matches")
    order = season.tiebreak_order(sport)
    later = order[order.index(after) + 1:] if after in order else []
    real = [s for s in later if s not in LAST_RESORT]
    if real:
        return "decided", (f"the sport settles a level match by its own {real[0].replace('_', ' ')} (sport.toml "
                           f"[tiebreaks] order {order}); the coin toss only if that cannot finish")
    return "allowed", ("no tiebreak of the sport's own follows a level score (only the last resort, a coin toss "
                       "not from the rulebook): a level round-robin match is a draw")


def draws_allowed(ctx: Context) -> bool:
    """params.draws (core 0.5.2): allowed -> every planned fixture allows a draw; decided (the default) -> none."""
    v = ctx.comp.params.get("draws", "decided")
    if v not in DRAWS:
        raise StrategyError(f"params.draws {v!r}: one of {', '.join(DRAWS)}")
    return v == "allowed"


def fixture_id(comp, n: int, width: int) -> str:
    base = f"{comp.code}-F{n:0{width}d}"
    return base if comp.official else f"ADHOC-{base}"


def width_for(total: int, minimum: int = 2) -> int:
    return max(minimum, len(str(max(total, 1))))


def line_name(entrant: str, k: int | None = None) -> str:
    """An entrant's line: L-<entrant>; with several seats per side (lines per_entrant_seat) the k-th
    seat of the entrant's side (1-based, the Task's seat order on that side) is line L-<entrant>-<k>."""
    return f"L-{entrant}" if k is None else f"L-{entrant}-{k}"


def multi_seat(task) -> bool:
    """The Task gives an entrant side more than one seat (one seat per robot: a team format)."""
    return task is not None and any(len(s.seats) > 1 for s in task.entrant_sides)


def seat_lines(task, seats: dict) -> dict:
    """{seat: line} of a persistent fixture: one line per entrant (one seat per side), or one line per seat position
    of the entrant's side (several seats per side: the k-th seat continues line L-<entrant>-<k> whichever side it
    sits on, so robot k always continues robot k's work)."""
    if not multi_seat(task):
        return {seat: line_name(e) for seat, e in seats.items()}
    index = {seat: k for s in task.entrant_sides for k, seat in enumerate(s.seats, 1)}
    return {seat: line_name(e, index[seat]) for seat, e in seats.items()}


def side_entrants(seats: dict) -> list:
    """The distinct entrants of a fixture's seats, in seat order (a two-side fixture: [side A's, side B's])."""
    return list(dict.fromkeys(seats.values()))


def seats_for(task, by_side: dict) -> dict:
    """{seat: entrant} filling every entrant seat of each side with that side's entrant (decided 10-21: one Entry may
    fill a side; one entrant, one pseudonym)."""
    out = {}
    for s in task.entrant_sides:
        for seat in s.seats:
            out[seat] = by_side[s.id]
    return out


def seat_sharing(comp, task, seats: dict) -> list[str]:
    """Problems of one fixture's seating (decided 10-21, fwspec decision 13): an entrant on two sides, a side that
    mixes entrants (policies.Policies.seat_sharing_problem, mixed_side_problem)."""
    side_of = task.seat_side
    by_entrant: dict = {}
    by_side: dict = {}
    for seat, e in seats.items():
        by_entrant.setdefault(e, []).append(side_of.get(seat, seat))
        by_side.setdefault(side_of.get(seat, seat), []).append(e)
    out = []
    for e, sides in by_entrant.items():
        p = comp.policies.seat_sharing_problem(comp.official, e, sides)
        if p:
            out.append(p)
    for side, ents in by_side.items():
        p = comp.policies.mixed_side_problem(comp.official, side, ents)
        if p:
            out.append(p)
    return out


class Strategy:
    name = ""
    version = 1
    admits = False                              # entrants may join after the start (open boards)
    persistent = False                          # the strategy plans persistent lines
    draws = False                               # the strategy may plan fixtures that allow a draw (params.draws)

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"

    def _task(self, ctx: Context, key: str | None = None):
        key = key or ctx.comp.params.get("task") or ctx.comp.task_refs[0]["key"]
        if key not in ctx.tasks:
            raise StrategyError(f"task {key!r} is not one of the competition's tasks")
        return key, ctx.tasks[key]

    def _seeds(self, ctx: Context, spec, task) -> list[dict]:
        try:
            out = seeds_mod.parse(spec, pool_size=getattr(task, "pool_size", None),
                                  cell=getattr(task, "seed_cell", None))
        except seeds_mod.SeedError as e:
            raise StrategyError(str(e)) from e
        if not out:
            raise StrategyError("no seeds")
        return out

    def check(self, ctx: Context) -> tuple[list, list]:
        return [], []

    def plan(self, ctx: Context) -> list[Planned]:
        raise NotImplementedError

    def admit(self, ctx: Context, entrant: str, index: int) -> list[Planned]:
        raise StrategyError(f"{self.id} takes no entrants after the start")

    def advance(self, ctx: Context) -> list[Planned]:
        return []


# ------------------------------------------------------------------ round robin (fresh)
class RoundRobin(Strategy):
    """Every pair of entrants (or the pairs named), on every seed; seat_orders both: each seed twice with the seats
    swapped, so each entrant sits on each side once per seed and, with `first` fixed to one side, also moves first
    once per seed. Fixture numbering: pairs in entrant order, then seeds, then seat orders.
    params.draws = allowed: every fixture allows a draw."""
    name = "round_robin"
    draws = True

    def _pairs(self, ctx: Context) -> list[tuple]:
        spec = ctx.comp.params.get("pairs", "all")
        if spec == "all":
            return list(combinations(ctx.entrants, 2))
        if not isinstance(spec, list):
            raise StrategyError("params.pairs: 'all' or a list of [entrant, entrant]")
        out = []
        for p in spec:
            if not (isinstance(p, (list, tuple)) and len(p) == 2 and p[0] != p[1]):
                raise StrategyError(f"params.pairs: {p!r} is not a pair of two entrants")
            for e in p:
                if e not in ctx.entrants:
                    raise StrategyError(f"params.pairs: {e!r} is not an entrant")
            out.append(tuple(p))
        return out

    def _firsts(self, task, spec, seed_index: int) -> list:
        choices = task.first_choices or task.side_ids
        if spec in (None, ""):
            return [task.first_default]
        if spec == "both":
            return list(choices)
        if spec == "rotate":
            return [choices[(seed_index - 1) % len(choices)]]
        if spec not in choices:
            raise StrategyError(f"params.first {spec!r} is not one of the task's first choices {choices}")
        return [spec]

    def check(self, ctx: Context) -> tuple[list, list]:
        errs, warns = [], []
        if ctx.comp.mode != "fresh":
            errs.append(f"{self.id} is a fresh format; a persistent competition uses round_robin_serial@1")
        key, task = self._task(ctx)
        if len(ctx.entrants) < 2:
            errs.append(f"{self.id} needs at least two entrants")
        if task is not None and len(task.entrant_sides) != 2:
            errs.append(f"{self.id} needs a task with two entrant sides ({key} has {len(task.entrant_sides)})")
        if ctx.comp.params.get("seat_orders", "both") not in ("both", "one"):
            errs.append("params.seat_orders: both or one")
        try:
            self._pairs(ctx)
            sd = self._seeds(ctx, ctx.comp.params.get("seeds"), task)
            errs += seeds_mod.problems(sd, official=ctx.comp.official, task=task)
            if len({seeds_mod.key(s) for s in sd}) != len(sd):
                errs.append("params.seeds repeats a seed")
            if task is not None:
                self._firsts(task, ctx.comp.params.get("first"), 1)
        except StrategyError as e:
            errs.append(str(e))
        return errs, warns

    def plan(self, ctx: Context) -> list[Planned]:
        p = ctx.comp.params
        key, task = self._task(ctx)
        if task is None:
            raise StrategyError(f"task {key} is unknown: its slots are needed to plan")
        a_side, b_side = [s.id for s in task.entrant_sides]
        sd = self._seeds(ctx, p.get("seeds"), task)
        both = p.get("seat_orders", "both") == "both"
        rows = []
        for e1, e2 in self._pairs(ctx):
            for si, seed in enumerate(sd, 1):
                orders = [(e1, e2), (e2, e1)] if both else [(e1, e2)]
                for oi, (a, b) in enumerate(orders, 1):
                    firsts = self._firsts(task, p.get("first"), si)
                    for fi, first in enumerate(firsts, 1):
                        labels = {"pair": f"{e1} vs {e2}", "seed_index": si, "order": oi}
                        if len(firsts) > 1:
                            labels["first_index"] = fi
                        rows.append(Planned("", key, seats_for(task, {a_side: a, b_side: b}), seed, first, labels,
                                            draws=draws_allowed(ctx)))
        w = width_for(len(rows))
        for n, r in enumerate(rows, 1):
            r.fixture_id = fixture_id(ctx.comp, n, w)
        return rows


# ------------------------------------------------------------------ persistent round robin (serial lines)
def circle_rounds(entrants: list) -> list[list[tuple]]:
    """A single round robin in rounds of disjoint pairs (circle method; an odd field gives each entrant one bye): every
    pair once, each oriented to give the first seat to the entrant with fewer first seats so far (6 entrants: 5 rounds
    of 3 pairs)."""
    entrants = list(entrants)
    names = entrants[:]
    if len(names) % 2:
        names.append(None)
    n = len(names)
    rounds = []
    order = names[:]
    for _ in range(n - 1):
        rounds.append([(order[i], order[n - 1 - i]) for i in range(n // 2)])
        order = [order[0]] + [order[-1]] + order[1:-1]
    out, a_count = [], {e: 0 for e in entrants}
    for rnd in rounds:
        cur = []
        for x, y in rnd:
            if x is None or y is None:
                continue
            a, b = (x, y) if (a_count[x], entrants.index(x)) <= (a_count[y], entrants.index(y)) else (y, x)
            a_count[a] += 1
            cur.append((a, b))
        out.append(cur)
    return out


def balanced_cycle(entrants: list) -> list[tuple]:
    """One cycle of a two-seat round robin: every pair twice, once in each seat order. The first half lists every pair
    once (circle_rounds, in round order); the second half repeats the pairs with the seats swapped."""
    first_half = [p for rnd in circle_rounds(list(entrants)) for p in rnd]
    return first_half + [(b, a) for a, b in first_half]


LINES = ("per_entrant", "per_entrant_seat")


def lines_problems(ctx: Context, task, sid: str) -> list[str]:
    """continuity.persistent `lines` against the Task's seating: per_entrant (one line per entrant) for one seat per
    side; per_entrant_seat (one line per seat position of the entrant's side, one_seat_per_side false; the
    team duel, three seats of one model per side) for several seats per side."""
    p = ctx.comp.persistent or {}
    lines = p.get("lines", "per_entrant")
    if task is None:
        return []
    if multi_seat(task) and lines != "per_entrant_seat":
        return [f"{sid}: task {task.key} has several seats on a side; continuity.persistent.lines must be "
                "per_entrant_seat (one line per seat position of the entrant's side) with one_seat_per_side false"]
    if not multi_seat(task) and lines != "per_entrant":
        return [f"{sid}: task {task.key} has one seat per side; continuity.persistent.lines is per_entrant"]
    return []


class RoundRobinSerial(Strategy):
    """Persistent round robin: one line per entrant; `cycles` cycles of `cycle_order` (each pair in both seat
    orders); each fixture a seed its two lines have not played (decision 10: so no seat swap on one seed); a fixture is
    made only after the previous fixture of both its lines has a result (its carry_in is then known).
    params.draws = allowed: every fixture allows a draw (the Championship's round robin)."""
    name = "round_robin_serial"
    persistent = True
    draws = True

    def _cycle(self, ctx: Context) -> list[tuple]:
        spec = ctx.comp.params.get("cycle_order")
        if spec is None:
            return balanced_cycle(ctx.entrants)
        out = []
        for p in spec:
            if not (isinstance(p, (list, tuple)) and len(p) == 2 and p[0] != p[1]):
                raise StrategyError(f"params.cycle_order: {p!r} is not [entrant in seat 1, entrant in seat 2]")
            for e in p:
                if e not in ctx.entrants:
                    raise StrategyError(f"params.cycle_order: {e!r} is not an entrant")
            out.append(tuple(p))
        return out

    def _schedule(self, ctx: Context) -> list[tuple]:
        """(cycle, round, a, b) in play order."""
        cycles = int(ctx.comp.params.get("cycles", 1))
        if cycles < 1:
            raise StrategyError("params.cycles >= 1")
        cyc = self._cycle(ctx)
        return [(c, r, a, b) for c in range(1, cycles + 1) for r, (a, b) in enumerate(cyc, 1)]

    def assign_seeds(self, ctx: Context, schedule: list[tuple], pool: list[dict]) -> list[dict]:
        """The seed of each fixture in play order: the first seed in pool order that neither line has played
        (persistent_seeds unique_per_line), or that no fixture has used (distinct)."""
        used_by: dict = {}
        used_any: set = set()
        out = []
        for c, r, a, b in schedule:
            pick = None
            for s in pool:
                k = seeds_mod.key(s)
                if ctx.comp.policies.persistent_seeds == "distinct":
                    ok = k not in used_any
                else:
                    ok = k not in used_by.get(a, set()) and k not in used_by.get(b, set())
                if ok:
                    pick = s
                    break
            if pick is None:
                raise StrategyError(
                    f"the seed pool ({len(pool)} seeds) runs out at cycle {c} round {r} ({a} vs {b}): no hidden seed "
                    "twice in a line (decision 10); give more seeds or a bigger cell")
            k = seeds_mod.key(pick)
            used_by.setdefault(a, set()).add(k)
            used_by.setdefault(b, set()).add(k)
            used_any.add(k)
            out.append(pick)
        return out

    def check(self, ctx: Context) -> tuple[list, list]:
        errs, warns = [], []
        if ctx.comp.mode != "persistent":
            errs.append(f"{self.id} plans persistent lines; the competition's continuity.mode is fresh")
        key, task = self._task(ctx)
        if len(ctx.entrants) < 2:
            errs.append(f"{self.id} needs at least two entrants")
        if task is not None and len(task.entrant_sides) != 2:
            errs.append(f"{self.id} needs a task with two entrant sides")
        errs += lines_problems(ctx, task, self.id)
        mat = ctx.comp.params.get("materialize", "on_predecessors_resolved")
        if mat != "on_predecessors_resolved":
            errs.append("params.materialize: on_predecessors_resolved (a persistent fixture's carry_in is known only "
                        "after the previous fixture of each line has its result)")
        try:
            sched = self._schedule(ctx)
            pool = self._seeds(ctx, ctx.comp.params.get("seeds"), task)
            errs += seeds_mod.problems(pool, official=ctx.comp.official, task=task)
            self.assign_seeds(ctx, sched, pool)
            if task is not None and ctx.comp.params.get("first") not in (None, *task.first_choices):
                errs.append(f"params.first {ctx.comp.params.get('first')!r} is not one of {task.first_choices}")
            per_line: dict = {}
            for _, _, a, b in sched:
                per_line[a] = per_line.get(a, 0) + 1
                per_line[b] = per_line.get(b, 0) + 1
            if len(set(per_line.values())) > 1:
                warns.append(f"lines of different lengths {per_line}: the cumulative preparation differs by line")
        except StrategyError as e:
            errs.append(str(e))
        return errs, warns

    def plan(self, ctx: Context) -> list[Planned]:
        key, task = self._task(ctx)
        if task is None:
            raise StrategyError(f"task {key} is unknown: its slots are needed to plan")
        a_side, b_side = [s.id for s in task.entrant_sides]
        sched = self._schedule(ctx)
        pool = self._seeds(ctx, ctx.comp.params.get("seeds"), task)
        sd = self.assign_seeds(ctx, sched, pool)
        first = ctx.comp.params.get("first") or task.first_default
        w = width_for(len(sched))
        last: dict = {}
        seen_pair: dict = {}
        rows = []
        for n, ((c, r, a, b), seed) in enumerate(zip(sched, sd), 1):
            fid = fixture_id(ctx.comp, n, w)
            pk = (c, frozenset((a, b)))
            seen_pair[pk] = seen_pair.get(pk, 0) + 1
            deps = [last[e] for e in (a, b) if e in last]
            seats = seats_for(task, {a_side: a, b_side: b})
            rows.append(Planned(fid, key, seats, seed, first,
                                {"cycle": c, "round": r, "pair": f"{a} vs {b}", "seat_order": seen_pair[pk]},
                                seat_lines(task, seats), list(dict.fromkeys(deps)),
                                draws=draws_allowed(ctx)))
            last[a] = last[b] = fid
        return rows


# ------------------------------------------------------------------ persistent round robin + knockout (serial lines)
KO_STAGES = ("semi_final", "final", "bronze")


def lot_bit(*parts) -> int:
    """A fixed coin: the low bit of sha256("<part>|<part>|..."), the same on every host."""
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest(), 16) & 1


class RoundRobinKnockoutSerial(RoundRobinSerial):
    """The Persistent duel board (a single round robin plus a knockout): one line per entrant; a single round robin in
    rounds of disjoint pairs (6 entrants: 15 fixtures in 5 rounds, each fixture made once both lines' previous
    fixtures have their results); when every round-robin fixture is terminal (resolved or no_result), the round-robin
    table (aggregate rule points_table@1) seeds the knockout: semi-finals 1 v 4 and 2 v 3, then the final (the
    winners) and the bronze match (the losers); 6 entrants: 19 fixtures in 7 rounds. A knockout fixture continues
    each line from its last commit (carry_in = the line's last submission) and never allows a draw (the sport's own
    tiebreak decides it); a knockout fixture with no result (reruns used up), or a level one, goes to the higher seed.
    Lines that do not qualify stop after the round robin. Knockout seats are drawn by a fixed lot
    (sha256 of competition, fixture, "seats"); `first` is the competition's first side as in the round robin.

    params: rounds ([[[a, b], ...], ...]: the round robin's rounds of disjoint [seat 1, seat 2] pairs; default
            circle_rounds of the entrants), seeds (the pool: a fixture takes the first seed neither line has played),
            knockout {qualify: 4 | 2, bronze: true, seats: lot | higher_seed_first}, draws (allowed: the round robin's
            fixtures may end level; the knockout never), materialize on_predecessors_resolved, first."""
    name = "round_robin_knockout_serial"
    persistent = True
    draws = True
    RULE = "points_table@1"

    # ---------------------------------------------------------------- parameters
    def ko(self, ctx: Context) -> dict:
        k = dict(ctx.comp.params.get("knockout") or {})
        q = int(k.get("qualify", 4))
        if q not in (2, 4):
            raise StrategyError("params.knockout.qualify: 4 (semi-finals, final, bronze) or 2 (a final)")
        seats = k.get("seats", "lot")
        if seats not in ("lot", "higher_seed_first"):
            raise StrategyError("params.knockout.seats: lot or higher_seed_first")
        return {"qualify": q, "bronze": bool(k.get("bronze", True)) and q == 4, "seats": seats}

    def rounds(self, ctx: Context) -> list[list[tuple]]:
        spec = ctx.comp.params.get("rounds")
        if spec is None:
            return circle_rounds(ctx.entrants)
        if not isinstance(spec, list) or not spec:
            raise StrategyError("params.rounds: a list of rounds, each a list of [entrant in seat 1, entrant in "
                                "seat 2]")
        out, seen = [], set()
        for i, rnd in enumerate(spec, 1):
            cur, busy = [], set()
            for p in rnd:
                if not (isinstance(p, (list, tuple)) and len(p) == 2 and p[0] != p[1]):
                    raise StrategyError(f"params.rounds: {p!r} is not [entrant in seat 1, entrant in seat 2]")
                for e in p:
                    if e not in ctx.entrants:
                        raise StrategyError(f"params.rounds: {e!r} is not an entrant")
                    if e in busy:
                        raise StrategyError(f"params.rounds: round {i} names {e} twice (a round's pairs are disjoint)")
                    busy.add(e)
                key = frozenset(p)
                if key in seen:
                    raise StrategyError(f"params.rounds: {p[0]} v {p[1]} twice (a single round robin)")
                seen.add(key)
                cur.append(tuple(p))
            out.append(cur)
        n = len(ctx.entrants)
        if len(seen) != n * (n - 1) // 2:
            raise StrategyError(f"params.rounds: {len(seen)} pairs; a single round robin of {n} entrants has "
                                f"{n * (n - 1) // 2}")
        return out

    def _schedule(self, ctx: Context) -> list[tuple]:
        """(round, index in round, a, b) in play order (RoundRobinSerial's (cycle, round, a, b) shape)."""
        return [(r, i, a, b) for r, rnd in enumerate(self.rounds(ctx), 1) for i, (a, b) in enumerate(rnd, 1)]

    def ko_count(self, ctx: Context) -> int:
        k = self.ko(ctx)
        return 4 if k["qualify"] == 4 and k["bronze"] else 3 if k["qualify"] == 4 else 1

    def total(self, ctx: Context) -> int:
        return len(self._schedule(ctx)) + self.ko_count(ctx)

    def width(self, ctx: Context) -> int:
        return width_for(self.total(ctx))

    # ---------------------------------------------------------------- check / plan
    def check(self, ctx: Context) -> tuple[list, list]:
        errs, warns = [], []
        if ctx.comp.mode != "persistent":
            errs.append(f"{self.id} plans persistent lines; the competition's continuity.mode is fresh")
        key, task = self._task(ctx)
        if task is not None and len(task.entrant_sides) != 2:
            errs.append(f"{self.id} needs a task with two entrant sides")
        errs += lines_problems(ctx, task, self.id)
        if ctx.comp.params.get("materialize", "on_predecessors_resolved") != "on_predecessors_resolved":
            errs.append("params.materialize: on_predecessors_resolved (a persistent fixture's carry_in is known only "
                        "after the previous fixture of each line has its result)")
        if ctx.comp.params.get("cycles", 1) != 1 or ctx.comp.params.get("cycle_order") is not None:
            errs.append(f"{self.id}: a single round robin given by params.rounds (no cycles / cycle_order)")
        rule = (getattr(ctx.comp, "aggregate", None) or {}).get("rule")
        if rule not in (None, self.RULE):
            errs.append(f"aggregate.rule {rule}: {self.id} seeds the knockout by {self.RULE}, the table it publishes")
        try:
            k = self.ko(ctx)
            if len(ctx.entrants) < max(3, k["qualify"]):
                errs.append(f"{self.id} needs at least {max(3, k['qualify'])} entrants (knockout of {k['qualify']})")
            sched = self._schedule(ctx)
            pool = self._seeds(ctx, ctx.comp.params.get("seeds"), task)
            errs += seeds_mod.problems(pool, official=ctx.comp.official, task=task)
            self.assign_seeds(ctx, sched, pool)
            per_line: dict = {}
            for _, _, a, b in sched:
                per_line[a] = per_line.get(a, 0) + 1
                per_line[b] = per_line.get(b, 0) + 1
            longest = max(per_line.values()) + (2 if k["qualify"] == 4 else 1)
            if ctx.comp.policies.persistent_seeds == "distinct":
                need = self.total(ctx)
            else:      # the last knockout fixture: two lines, each at most longest - 1 seeds played, and the seed
                need = 2 * (longest - 1) + 2       # the other knockout fixture of that step took
            if len(pool) < need:
                errs.append(f"the seed pool ({len(pool)} seeds) may run out in the knockout: give at least {need} "
                            "(no hidden seed twice in a line, decision 10)")
            if len(set(per_line.values())) > 1:
                warns.append(f"lines of different lengths {per_line}: the cumulative preparation differs by line")
            if task is not None and ctx.comp.params.get("first") not in (None, *task.first_choices):
                errs.append(f"params.first {ctx.comp.params.get('first')!r} is not one of {task.first_choices}")
        except StrategyError as e:
            errs.append(str(e))
        return errs, warns

    def plan(self, ctx: Context) -> list[Planned]:
        key, task = self._task(ctx)
        if task is None:
            raise StrategyError(f"task {key} is unknown: its slots are needed to plan")
        a_side, b_side = [s.id for s in task.entrant_sides]
        sched = self._schedule(ctx)
        sd = self.assign_seeds(ctx, sched, self._seeds(ctx, ctx.comp.params.get("seeds"), task))
        first = ctx.comp.params.get("first") or task.first_default
        w = self.width(ctx)
        last: dict = {}
        rows = []
        for n, ((r, _, a, b), seed) in enumerate(zip(sched, sd), 1):
            fid = fixture_id(ctx.comp, n, w)
            deps = [last[e] for e in (a, b) if e in last]
            seats = seats_for(task, {a_side: a, b_side: b})
            rows.append(Planned(fid, key, seats, seed, first,
                                {"stage": "round_robin", "round": r, "pair": f"{a} vs {b}"},
                                seat_lines(task, seats), list(dict.fromkeys(deps)),
                                draws=draws_allowed(ctx)))
            last[a] = last[b] = fid
        return rows

    # ---------------------------------------------------------------- the knockout
    @staticmethod
    def stage_rows(state, *stages) -> list:
        return [r for r in state.ordered_rows() if r.labels.get("stage", "round_robin") in stages]

    def seeding(self, ctx: Context) -> list:
        """The round-robin table's order (points_table@1 over the round robin's results, every entrant listed)."""
        from . import aggregate  # noqa: PLC0415  (aggregate imports this module lazily too)
        return [r["entrant"] for r in aggregate.round_robin_table(ctx.comp, ctx.state, ctx.entrants)["rows"]]

    @staticmethod
    def ko_result(row, seed_of: dict) -> tuple:
        """(winner, loser, decided_by) of a terminal knockout row: the Verdict's ranks; one valid ranked side wins;
        no result or a level result: the higher seed."""
        a, b = side_entrants(row.seats)[:2]
        hi, lo = sorted((a, b), key=lambda e: seed_of.get(e, 10 ** 6))
        if row.status != "resolved" or not row.result:
            return hi, lo, "higher seed (no result)"
        res = row.result
        rk = {e: res["ranks"].get(e) for e in (a, b) if (res.get("valid") or {}).get(e)}
        rk = {e: v for e, v in rk.items() if v is not None}
        if len(rk) == 2 and rk[a] != rk[b]:
            w = a if rk[a] < rk[b] else b
            return w, (b if w == a else a), "result"
        if len(rk) == 1:
            w = next(iter(rk))
            return w, (b if w == a else a), "result (the other side has no valid result)"
        return hi, lo, "higher seed (level result)"

    def _last_row(self, state, entrant: str) -> str | None:
        mine = [r for r in state.ordered_rows() if entrant in r.seats.values()]
        return mine[-1].fixture_id if mine else None

    def _ko_seed(self, ctx: Context, task, a: str, b: str, taken: set):
        """The first pool seed neither line has played (or, distinct, no fixture has), nor `taken` this step."""
        pool = self._seeds(ctx, ctx.comp.params.get("seeds"), task)
        used_any, used_by = set(taken), {a: set(), b: set()}
        for r in ctx.state.ordered_rows():
            k = seeds_mod.key(r.seed)
            used_any.add(k)
            for e in r.seats.values():
                if e in used_by:
                    used_by[e].add(k)
        for s in pool:
            k = seeds_mod.key(s)
            if ctx.comp.policies.persistent_seeds == "distinct":
                ok = k not in used_any
            else:
                ok = k not in used_by[a] and k not in used_by[b] and k not in taken
            if ok:
                return s
        raise StrategyError(f"the seed pool ({len(pool)} seeds) has no seed {a} and {b} have both not played")

    def _ko_row(self, ctx: Context, n: int, stage: str, match: str, rnd: int, hi: str, lo: str, seeds_lbl: str,
                taken: set) -> Planned:
        key, task = self._task(ctx)
        a_side, b_side = [s.id for s in task.entrant_sides]
        fid = fixture_id(ctx.comp, n, self.width(ctx))
        swap = self.ko(ctx)["seats"] == "lot" and lot_bit(ctx.comp.id, fid, "seats")
        a, b = (lo, hi) if swap else (hi, lo)
        seed = self._ko_seed(ctx, task, a, b, taken)
        taken.add(seeds_mod.key(seed))
        deps = [d for d in (self._last_row(ctx.state, a), self._last_row(ctx.state, b)) if d]
        first = ctx.comp.params.get("first") or task.first_default
        seats = seats_for(task, {a_side: a, b_side: b})
        return Planned(fid, key, seats, seed, first,
                       {"stage": stage, "round": rnd, "match": match, "seeds": seeds_lbl, "pair": f"{a} vs {b}"},
                       seat_lines(task, seats), list(dict.fromkeys(deps)), draws=False)

    def advance(self, ctx: Context) -> list[Planned]:
        """Semi-finals (or the final of two) once the round robin is all terminal; the final and the bronze match
        once both semi-finals are terminal."""
        if ctx.state is None:
            return []
        k = self.ko(ctx)
        rr = self.stage_rows(ctx.state, "round_robin")
        semis = self.stage_rows(ctx.state, "semi_final")
        finals = self.stage_rows(ctx.state, "final", "bronze")
        if not rr or not all(r.terminal for r in rr):
            return []
        n_rr = len(rr)
        rnd = 1 + max(int(r.labels.get("round", 0)) for r in rr)
        seeding = self.seeding(ctx)
        seed_of = {e: i + 1 for i, e in enumerate(seeding)}
        taken: set = set()
        if k["qualify"] == 2:
            if finals:
                return []
            return [self._ko_row(ctx, n_rr + 1, "final", "F", rnd, seeding[0], seeding[1], "1v2", taken)]
        if not semis:
            return [self._ko_row(ctx, n_rr + 1, "semi_final", "SF1", rnd, seeding[0], seeding[3], "1v4", taken),
                    self._ko_row(ctx, n_rr + 2, "semi_final", "SF2", rnd, seeding[1], seeding[2], "2v3", taken)]
        if finals or len(semis) != 2 or not all(r.terminal for r in semis):
            return []
        sf = sorted(semis, key=lambda r: r.labels["match"])
        res = [self.ko_result(r, seed_of) for r in sf]
        w1, w2 = sorted((res[0][0], res[1][0]), key=seed_of.get)
        out = [self._ko_row(ctx, n_rr + 3, "final", "F", rnd + 1, w1, w2, f"{seed_of[w1]}v{seed_of[w2]}", taken)]
        if k["bronze"]:
            l1, l2 = sorted((res[0][1], res[1][1]), key=seed_of.get)
            out.append(self._ko_row(ctx, n_rr + 4, "bronze", "B", rnd + 1, l1, l2, f"{seed_of[l1]}v{seed_of[l2]}",
                                    taken))
        return out

    def bracket(self, ctx: Context) -> dict:
        """The knockout as the standings show it: seeding (empty until the round robin is complete) and every knockout
        row with its winner."""
        rr = self.stage_rows(ctx.state, "round_robin")
        done = bool(rr) and all(r.terminal for r in rr)
        seeding = self.seeding(ctx) if done else []
        seed_of = {e: i + 1 for i, e in enumerate(seeding)}
        out = []
        for r in self.stage_rows(ctx.state, *KO_STAGES):
            a, b = side_entrants(r.seats)[:2]
            m = {"fixture_id": r.fixture_id, "stage": r.labels["stage"], "match": r.labels.get("match"),
                 "round": r.labels.get("round"), "seeds": [seed_of.get(a), seed_of.get(b)], "a": a, "b": b,
                 "status": r.status, "winner": None, "loser": None, "decided_by": None, "summary": r.summary}
            if r.terminal:
                m["winner"], m["loser"], m["decided_by"] = self.ko_result(r, seed_of)
            out.append(m)
        q = self.ko(ctx)["qualify"]
        return {"seeding": seeding, "qualify": q, "qualified": seeding[:q], "planned_total": self.total(ctx),
                "matches": out}

    def classification(self, ctx: Context) -> dict:
        """The board's places: final winner and loser 1 and 2, bronze winner and loser 3 and 4 (a final of two: 1 and
        2), then the round-robin table's order; places not yet decided keep the round-robin order (final false)."""
        table = self.seeding(ctx)
        br = self.bracket(ctx)
        by = {m["stage"]: m for m in br["matches"]}
        placed, notes = [], {}
        for stage, words in (("final", ("final winner", "final loser")), ("bronze", ("bronze winner", "bronze loser"))):
            m = by.get(stage)
            if m and m["winner"]:
                for e, w in zip((m["winner"], m["loser"]), words):
                    placed.append(e)
                    notes[e] = w
        rest = [e for e in table if e not in placed]
        rows = [{"entrant": e, "rank": i, "note": notes.get(e) or f"round robin {_ordinal(table.index(e) + 1)}"}
                for i, e in enumerate(placed + rest, 1)]
        final = len(br["matches"]) == self.ko_count(ctx) and all(m["winner"] for m in br["matches"])
        return {"rows": rows, "final": final}


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


# ------------------------------------------------------------------ N sides in one fixture
class GrandPrix(Strategy):
    """All entrants in one fixture per race (the Task's entrant seats; platform sides, such as scripted cars, are the
    Task's and stay unfilled). seats: fixed {seat: entrant} or the entrants in order; seat_rotation cyclic shifts them
    one seat per race; first: a side per race, `rotate` (spread over the races) or one side; groups: when there are
    more entrants than seats, the entrants of each race (a list per race, or `cyclic`).

    Persistent mode (continuity.mode persistent, the Task's persistent release; a race format's series, 11-03): one line
    per entrant through every race, all entrants in every race (no groups), the races one after another: race r + 1 is
    planned when race r has resolved (advance()), waits for it (depends_on: the last fixture of each line), and seats
    the entrants by params.grid: `previous_result` (the default: race r's finishing order, the winner in the Task's
    first seat, which a sport whose grid is the seat order puts on pole) or `fixed` (race 1's seating, with
    seat_rotation). A line never plays a seed twice: one seed per race, all different (policy persistent_seeds
    unique_per_line). params.materialize: on_predecessors_resolved."""
    name = "grand_prix"
    persistent = True                           # fresh or persistent (continuity.mode)
    GRIDS = ("previous_result", "fixed")

    def _races(self, ctx: Context) -> int:
        n = int(ctx.comp.params.get("races", 1))
        if n < 1:
            raise StrategyError("params.races >= 1")
        return n

    def _lineups(self, ctx: Context, task) -> list[list]:
        """The entrants of each race in seat order."""
        p = ctx.comp.params
        races = self._races(ctx)
        seats = task.seats
        groups = p.get("groups")
        if groups is None:
            fixed = p.get("seats")
            if isinstance(fixed, dict):
                if set(fixed) != set(seats):
                    raise StrategyError(f"params.seats must name exactly the task's entrant seats {seats}")
                base = [fixed[s] for s in seats]
            else:
                base = list(ctx.entrants)
            if len(base) != len(seats):
                raise StrategyError(f"{len(base)} entrants for {len(seats)} entrant seats: give params.groups (more "
                                    "entrants) or a task with as many entrant seats (the Task declares any platform "
                                    "fill)")
            lineups = [base[:] for _ in range(races)]
        elif groups == "cyclic":
            n, k = len(ctx.entrants), len(seats)
            if n < k:
                raise StrategyError(f"{n} entrants for {k} entrant seats")
            lineups = [[ctx.entrants[(r * k + j) % n] for j in range(k)] for r in range(races)]
        else:
            if not isinstance(groups, list) or len(groups) != races:
                raise StrategyError("params.groups: a list of entrant lists, one per race, or 'cyclic'")
            lineups = []
            for g in groups:
                if len(g) != len(seats) or len(set(g)) != len(g):
                    raise StrategyError(f"params.groups: {g!r} must be {len(seats)} different entrants")
                lineups.append(list(g))
        if p.get("seat_rotation", "none") == "cyclic":
            lineups = [lu[r % len(lu):] + lu[:r % len(lu)] for r, lu in enumerate(lineups)]
        elif p.get("seat_rotation", "none") != "none":
            raise StrategyError("params.seat_rotation: none or cyclic")
        for lu in lineups:
            for e in lu:
                if e not in ctx.entrants:
                    raise StrategyError(f"{e!r} is not an entrant")
        return lineups

    def _firsts(self, ctx: Context, task) -> list:
        races = self._races(ctx)
        spec = ctx.comp.params.get("first")
        choices = task.first_choices or task.side_ids
        if spec in (None, ""):
            return [task.first_default] * races
        if spec == "rotate":
            return [choices[(r * len(choices)) // races] for r in range(races)]
        if isinstance(spec, list):
            if len(spec) != races:
                raise StrategyError(f"params.first: one side per race ({races})")
            out = list(spec)
        else:
            out = [spec] * races
        for f in out:
            if f not in choices:
                raise StrategyError(f"params.first: {f!r} is not one of {choices}")
        return out

    def check(self, ctx: Context) -> tuple[list, list]:
        errs, warns = [], []
        key, task = self._task(ctx)
        p = ctx.comp.params
        if ctx.comp.mode == "persistent":
            if p.get("groups") is not None:
                errs.append(f"{self.id} persistent: every entrant drives every race (no params.groups)")
            if p.get("materialize", "on_predecessors_resolved") != "on_predecessors_resolved":
                errs.append("params.materialize: on_predecessors_resolved (a persistent race's carry_in is known only "
                            "after the previous race has its result)")
            if p.get("grid", "previous_result") not in self.GRIDS:
                errs.append(f"params.grid: one of {', '.join(self.GRIDS)}")
            if ctx.comp.admission:
                errs.append("admission over time is for fresh competitions only")
            try:
                keys = [seeds_mod.key(x) for x in self._seeds(ctx, p.get("seeds"), task)][:self._races(ctx)]
                if len(set(keys)) != len(keys):
                    errs.append("persistent: a line never plays a seed twice; one different seed per race")
            except StrategyError:
                pass                                                    # reported below
        elif p.get("grid") not in (None, "fixed"):
            errs.append("params.grid previous_result: persistent mode only (a fresh grand prix plans every race "
                        "at once)")
        if task is not None and len(task.entrant_sides) < 2:
            errs.append(f"{self.id} needs a task with two or more entrant sides")
        try:
            sd = self._seeds(ctx, ctx.comp.params.get("seeds"), task)
            if len(sd) < self._races(ctx):
                errs.append(f"params.seeds: {len(sd)} seeds for {self._races(ctx)} races")
            errs += seeds_mod.problems(sd, official=ctx.comp.official, task=task)
            if task is not None:
                self._lineups(ctx, task)
                self._firsts(ctx, task)
        except StrategyError as e:
            errs.append(str(e))
        return errs, warns

    def plan(self, ctx: Context) -> list[Planned]:
        key, task = self._task(ctx)
        if task is None:
            raise StrategyError(f"task {key} is unknown: its slots are needed to plan")
        sd = self._seeds(ctx, ctx.comp.params.get("seeds"), task)
        lineups = self._lineups(ctx, task)
        firsts = self._firsts(ctx, task)
        races = self._races(ctx)
        w = width_for(races)
        rows = []
        for r in range(races):
            seats = dict(zip(task.seats, lineups[r]))
            rows.append(Planned(fixture_id(ctx.comp, r + 1, w), key, seats, sd[r], firsts[r],
                                {"race": r + 1, "seed_index": r + 1}))
            if ctx.comp.mode == "persistent":            # race 1 only; the next one when this one has resolved
                rows[-1].lines = {seat: line_name(e) for seat, e in seats.items()}
                rows[-1].labels["grid"] = "race 1: the seating"
                return rows
        return rows

    def advance(self, ctx: Context) -> list[Planned]:
        """Persistent: the next race once every planned one is terminal (its grid by params.grid)."""
        if ctx.comp.mode != "persistent" or ctx.state is None:
            return []
        key, task = self._task(ctx)
        rows = [r for r in ctx.state.ordered_rows() if r.labels.get("race")]
        races = self._races(ctx)
        if not rows or len(rows) >= races or not all(r.terminal for r in rows):
            return []
        last = max(rows, key=lambda r: r.labels["race"])
        n = last.labels["race"] + 1
        if ctx.comp.params.get("grid", "previous_result") == "previous_result":
            lineup = HeatsFinal.placing(last)
            how = f"race {n - 1}'s finishing order"
        else:
            lineup = self._lineups(ctx, task)[n - 1]
            how = "the fixed seating"
        sd = self._seeds(ctx, ctx.comp.params.get("seeds"), task)
        row = Planned(fixture_id(ctx.comp, n, width_for(races)), key, dict(zip(task.seats, lineup)), sd[n - 1],
                      self._firsts(ctx, task)[n - 1], {"race": n, "seed_index": n, "grid": how})
        return [HeatsFinal._continue_lines(ctx, row)]


# ------------------------------------------------------------------ one entrant against the platform
class _Solo(Strategy):
    """Shared by open_board@1 and ladder@1: fixtures of one entrant against the Task's platform side(s)."""
    admits = True

    def _solo_task_problems(self, key, task) -> list[str]:
        if task is None:
            return []
        if len(task.entrant_sides) != 1 or len(task.entrant_sides[0].seats) < 1:
            return [f"{self.id} needs a task with exactly one entrant side ({key} has {len(task.entrant_sides)})"]
        return []

    def _row(self, ctx, key, task, entrant, seed, labels) -> Planned:
        first = ctx.comp.params.get("first") or task.first_default
        return Planned("", key, seats_for(task, {task.entrant_sides[0].id: entrant}), seed, first, labels)

    def _block(self, ctx) -> int:
        return int(ctx.comp.params.get("id_block", 50))

    def _number(self, ctx, index: int, rows_before: int) -> str:
        return fixture_id(ctx.comp, index * self._block(ctx) + rows_before + 1, 4)


class OpenBoard(_Solo):
    """Every entrant plays the same seed set against the Task's platform side (a fixed opponent is a Task condition:
    another level is another Task). Entrants may join later (admission; fresh only); entrant k (0-based, in order of
    joining) gets fixtures <code>-F<k*id_block + i>. params.seed_groups (optional, all committed up front): the active
    group's seeds are used; a new version of an entrant re-enters only with the next group (decision 12)."""
    name = "open_board"

    def _group(self, ctx: Context) -> tuple[str | None, object]:
        groups = ctx.comp.params.get("seed_groups")
        if not groups:
            return None, ctx.comp.params.get("seed_refs", ctx.comp.params.get("seeds"))
        active = getattr(ctx.state, "seed_group", None) or groups[0]["id"]
        for g in groups:
            if g["id"] == active:
                return g["id"], g.get("seeds", g.get("seed_refs"))
        raise StrategyError(f"seed group {active!r} is not in params.seed_groups")

    def check(self, ctx: Context) -> tuple[list, list]:
        errs, warns = [], []
        key, task = self._task(ctx)
        errs += self._solo_task_problems(key, task)
        if ctx.comp.mode == "persistent":
            errs.append(f"{self.id} is a fresh format; a persistent solo series uses open_board_serial@1 (its fixtures "
                        "wait for the line's previous result)")
        if ctx.comp.admission and ctx.comp.mode != "fresh":
            errs.append("admission over time is for fresh competitions only")
        p = ctx.comp.params
        if p.get("same_seeds_for_every_entrant", True) is not True:
            errs.append(f"{self.id}: same_seeds_for_every_entrant must be true (comparable results)")
        try:
            groups = p.get("seed_groups") or [{"id": None, "seeds": p.get("seed_refs", p.get("seeds"))}]
            for g in groups:
                sd = self._seeds(ctx, g.get("seeds", g.get("seed_refs")), task)
                if p.get("seeds_per_entrant") is not None and int(p["seeds_per_entrant"]) != len(sd):
                    errs.append(f"params.seeds_per_entrant {p['seeds_per_entrant']} but {len(sd)} seeds")
                if len(sd) >= self._block(ctx):
                    errs.append(f"{len(sd)} seeds do not fit params.id_block {self._block(ctx)}")
                errs += seeds_mod.problems(sd, official=ctx.comp.official, task=task)
        except StrategyError as e:
            errs.append(str(e))
        return errs, warns

    def _rows_for(self, ctx: Context, entrant: str, index: int) -> list[Planned]:
        key, task = self._task(ctx)
        if task is None:
            raise StrategyError(f"task {key} is unknown: its slots are needed to plan")
        group, spec = self._group(ctx)
        sd = self._seeds(ctx, spec, task)
        rows = []
        for i, seed in enumerate(sd, 1):
            labels = {"entrant": entrant, "seed_index": i}
            if group:
                labels["seed_group"] = group
            r = self._row(ctx, key, task, entrant, seed, labels)
            r.fixture_id = self._number(ctx, index, i - 1)
            rows.append(r)
        return rows

    def plan(self, ctx: Context) -> list[Planned]:
        rows = []
        for k, e in enumerate(ctx.entrants):
            rows += self._rows_for(ctx, e, k)
        return rows

    def admit(self, ctx: Context, entrant: str, index: int) -> list[Planned]:
        return self._rows_for(ctx, entrant, index)


class OpenBoardSerial(_Solo):
    """The persistent solo series (every solo sport gets a persistent series): one line per entrant, every
    entrant plays the same seeds in the same order (comparable results, as open_board@1), one after another: the
    entrant's fixture k is made only after its fixture k - 1 has its result (its carry_in is then known). A seed is
    never played twice in a line (the seed list repeats none); lines are disjoint, so they may run side by side up to
    schedule.concurrency. The Task has one entrant side of one seat, against nothing (a time trial, a trick show) or
    the Task's platform side. Entrants are fixed at the start (no admission in a persistent competition); entrant k
    (0-based) gets fixtures <code>-F<k*id_block + i>."""
    name = "open_board_serial"
    admits = False
    persistent = True

    def check(self, ctx: Context) -> tuple[list, list]:
        errs, warns = [], []
        if ctx.comp.mode != "persistent":
            errs.append(f"{self.id} plans persistent lines; the competition's continuity.mode is fresh (a fresh solo "
                        "board is open_board@1)")
        key, task = self._task(ctx)
        errs += self._solo_task_problems(key, task)
        if task is not None and task.entrant_sides and len(task.entrant_sides[0].seats) != 1:
            errs.append(f"{self.id} needs a task whose entrant side has one seat (one seat per line)")
        if ctx.comp.admission:
            errs.append("admission over time is for fresh competitions only")
        if ctx.comp.policies.persistent_seeds == "distinct":
            errs.append(f"{self.id} plays the same seeds for every entrant: policy persistent_seeds unique_per_line")
        mat = ctx.comp.params.get("materialize", "on_predecessors_resolved")
        if mat != "on_predecessors_resolved":
            errs.append("params.materialize: on_predecessors_resolved (a persistent fixture's carry_in is known only "
                        "after the previous fixture of its line has its result)")
        p = ctx.comp.params
        try:
            sd = self._seeds(ctx, p.get("seed_refs", p.get("seeds")), task)
            keys = [seeds_mod.key(s) for s in sd]
            if len(set(keys)) != len(keys):
                errs.append("the seed list repeats a seed: no hidden seed twice in a line (decision 10)")
            if p.get("seeds_per_entrant") is not None and int(p["seeds_per_entrant"]) != len(sd):
                errs.append(f"params.seeds_per_entrant {p['seeds_per_entrant']} but {len(sd)} seeds")
            if len(sd) >= self._block(ctx):
                errs.append(f"{len(sd)} seeds do not fit params.id_block {self._block(ctx)}")
            errs += seeds_mod.problems(sd, official=ctx.comp.official, task=task)
        except StrategyError as e:
            errs.append(str(e))
        return errs, warns

    def plan(self, ctx: Context) -> list[Planned]:
        key, task = self._task(ctx)
        if task is None:
            raise StrategyError(f"task {key} is unknown: its slots are needed to plan")
        p = ctx.comp.params
        sd = self._seeds(ctx, p.get("seed_refs", p.get("seeds")), task)
        seat = task.entrant_sides[0].seats[0]
        rows = []
        for k, e in enumerate(ctx.entrants):
            prev = None
            for i, seed in enumerate(sd, 1):
                r = self._row(ctx, key, task, e, seed, {"entrant": e, "seed_index": i})
                r.fixture_id = self._number(ctx, k, i - 1)
                r.lines = {seat: line_name(e)}
                r.depends_on = [prev] if prev else []
                prev = r.fixture_id
                rows.append(r)
        return rows


class Ladder(_Solo):
    """One entrant against platform opponent levels, one Task per level (the level is a Task condition), in climbing
    order. mode all_levels: every level planned at once; mode climb (default): the next level is planned once the
    entrant's fixtures at the current level all have results and its win rate there reaches pass.win_rate with at
    least pass.min_valid valid results. Fixture numbers: entrant k gets <code>-F<k*id_block + n>."""
    name = "ladder"

    def _levels(self, ctx: Context) -> list[dict]:
        lv = ctx.comp.params.get("levels")
        if not isinstance(lv, list) or not lv:
            raise StrategyError("params.levels: a list of {task, seeds} in climbing order")
        keys = [r["key"] for r in ctx.comp.task_refs]
        for x in lv:
            if x.get("task") not in keys:
                raise StrategyError(f"params.levels: task {x.get('task')!r} is not one of the competition's tasks")
        return lv

    def _block(self, ctx) -> int:
        return int(ctx.comp.params.get("id_block", 100))

    def _pass(self, ctx: Context) -> tuple[float, int]:
        p = ctx.comp.params.get("pass") or {}
        return float(p.get("win_rate", 0.5)), int(p.get("min_valid", 1))

    def level_name(self, ctx: Context, i: int) -> str:
        lv = self._levels(ctx)[i]
        task = ctx.tasks.get(lv["task"])
        if lv.get("level"):
            return str(lv["level"])
        lvls = [s.level for s in (task.platform_sides if task else []) if s.level]
        return lvls[0] if lvls else f"level-{i + 1}"

    def check(self, ctx: Context) -> tuple[list, list]:
        errs, warns = [], []
        if ctx.comp.mode != "fresh":
            errs.append(f"{self.id} is a fresh format")
        mode = ctx.comp.params.get("mode", "climb")
        if mode not in ("climb", "all_levels"):
            errs.append("params.mode: climb or all_levels")
        try:
            for i, lv in enumerate(self._levels(ctx)):
                task = ctx.tasks.get(lv["task"])
                errs += self._solo_task_problems(lv["task"], task)
                sd = self._seeds(ctx, lv.get("seeds"), task)
                errs += seeds_mod.problems(sd, official=ctx.comp.official, task=task)
            total = sum(len(self._seeds(ctx, lv.get("seeds"), ctx.tasks.get(lv["task"])))
                        for lv in self._levels(ctx))
            if total >= self._block(ctx):
                errs.append(f"{total} fixtures per entrant do not fit params.id_block {self._block(ctx)}")
        except StrategyError as e:
            errs.append(str(e))
        return errs, warns

    def _level_rows(self, ctx: Context, entrant: str, index: int, li: int, before: int) -> list[Planned]:
        lv = self._levels(ctx)[li]
        task = ctx.tasks.get(lv["task"])
        if task is None:
            raise StrategyError(f"task {lv['task']} is unknown: its slots are needed to plan")
        rows = []
        for j, seed in enumerate(self._seeds(ctx, lv.get("seeds"), task), 1):
            r = self._row(ctx, lv["task"], task, entrant, seed,
                          {"entrant": entrant, "level": self.level_name(ctx, li), "level_index": li + 1,
                           "seed_index": j})
            r.fixture_id = self._number(ctx, index, before + len(rows))
            rows.append(r)
        return rows

    def _rows_for(self, ctx: Context, entrant: str, index: int) -> list[Planned]:
        if ctx.comp.params.get("mode", "climb") == "all_levels":
            rows = []
            for li in range(len(self._levels(ctx))):
                rows += self._level_rows(ctx, entrant, index, li, len(rows))
            return rows
        return self._level_rows(ctx, entrant, index, 0, 0)

    def plan(self, ctx: Context) -> list[Planned]:
        rows = []
        for k, e in enumerate(ctx.entrants):
            rows += self._rows_for(ctx, e, k)
        return rows

    def admit(self, ctx: Context, entrant: str, index: int) -> list[Planned]:
        return self._rows_for(ctx, entrant, index)

    def advance(self, ctx: Context) -> list[Planned]:
        """Climb mode: the next level's fixtures of every entrant that just passed its current level."""
        if ctx.comp.params.get("mode", "climb") != "climb" or ctx.state is None:
            return []
        from .aggregate import entrant_score  # noqa: PLC0415  (aggregate imports nothing from here)
        win, min_valid = self._pass(ctx)
        out = []
        for k, e in enumerate(ctx.entrants):
            mine = [r for r in ctx.state.rows.values() if r.labels.get("entrant") == e]
            if not mine:
                continue
            top = max(int(r.labels.get("level_index", 1)) for r in mine)
            cur = [r for r in mine if int(r.labels.get("level_index", 1)) == top]
            if top >= len(self._levels(ctx)) or any(r.status not in ("resolved", "no_result") for r in cur):
                continue
            scores = [entrant_score(r.result, e) for r in cur if r.status == "resolved"]
            scores = [s for s in scores if s is not None]
            if len(scores) < min_valid or sum(scores) / len(scores) < win:
                continue
            out += self._level_rows(ctx, e, k, top, len(mine))
        return out


# ------------------------------------------------------------------ time trial -> heats -> final (a race board)
def snake(ranked: list, groups: int) -> list[list]:
    """Snake seeding of a ranked list into `groups` groups: 1..G left to right, G+1..2G right to left, ... (6 into 2:
    [1, 4, 5] and [2, 3, 6])."""
    out = [[] for _ in range(groups)]
    for i, e in enumerate(ranked):
        r, j = divmod(i, groups)
        out[j if r % 2 == 0 else groups - 1 - j].append(e)
    return out


class HeatsFinal(Strategy):
    """Multi-entrant races after FAI F9U / MultiGP (plan 1): a time trial ranks the entrants (stage `trial`:
    every entrant alone on the trial Task's seeds, ranked by its time-trial score: the mean continuous score, else the
    mean score, over all its trial matches, one without a valid result counted 0; higher first); snake seeding puts
    them into `heats` heats of the heat Task's seat count (6 entrants: [1, 4, 5] and [2, 3, 6]; the heat's seats in seeding order: seat A the best seed, which the sport's heat format uses to break a
    points tie, F9U C.6.4); the first `advance` of each heat fly the final (the final Task: heats x advance seats; heat
    winners first, then the seconds, each tier in time-trial order, F9U Annex C.1 3: the better performer starts
    first); the final's places are places 1..F, the heat places below the advancing
    ones are the next places by heat place, then by the time-trial rank (6 entrants: the two heat thirds are 5 and
    6). Stages are planned as the previous one resolves (advance()); the time trial stays the main score (its own
    table); this strategy's table is the event's classification.

    Persistent mode (EVALOPS E2, 11-03; continuity.mode persistent, the three Tasks' persistent releases): one line
    per entrant through all three stages, each fixture waiting for the previous fixture of every line it seats
    (depends_on), so its carry_in is the line's last commit: the trial runs in seed order, then the entrant's heat,
    then the final for the qualifiers (the others stop after their heat). A line never plays a seed twice: the trial
    seeds, the heat seeds and the final seed are all different (policy persistent_seeds unique_per_line; the same
    trial seeds for every entrant).

    The time-trial score: each line flies N trial matches (params.trial.matches, e.g. 3; one per
    trial seed, the same seeds for every entrant) and scores the mean over all N, a match without a valid result
    counted 0 (trial_scores), so a voided bad match never raises it.

    params: trial {task, seeds, matches (optional: the number of trial seeds, stated)}, heat {task, seeds: one per
            heat, or one for all}, final {task, seeds: [one]},
            heats (2), advance (2), first (a side, default each Task's first), materialize (persistent:
            on_predecessors_resolved)."""
    name = "heats_final"
    persistent = True                           # fresh or persistent (continuity.mode)

    STAGES = ("trial", "heat", "final")

    def _stage(self, ctx: Context, stage: str):
        p = ctx.comp.params.get(stage)
        if not isinstance(p, dict) or "task" not in p:
            raise StrategyError(f"params.{stage}: {{task, seeds}}")
        key, task = self._task(ctx, p["task"])
        return key, task, p

    def _numbers(self, ctx: Context) -> tuple[int, int, int]:
        heats, adv = int(ctx.comp.params.get("heats", 2)), int(ctx.comp.params.get("advance", 2))
        return heats, adv, heats * adv

    def check(self, ctx: Context) -> tuple[list, list]:
        errs, warns = [], []
        if ctx.comp.mode == "persistent":
            if ctx.comp.params.get("materialize", "on_predecessors_resolved") != "on_predecessors_resolved":
                errs.append("params.materialize: on_predecessors_resolved (a persistent fixture's carry_in is known "
                            "only after the previous fixture of each of its lines has its result)")
            if ctx.comp.policies.persistent_seeds == "distinct":
                errs.append(f"{self.id} flies the same trial seeds for every entrant: policy persistent_seeds "
                            "unique_per_line")
            if ctx.comp.admission:
                errs.append("admission over time is for fresh competitions only")
            try:
                keys = {st: [seeds_mod.key(x) for x in self._seeds(ctx, self._stage(ctx, st)[2].get("seeds"),
                                                                    self._stage(ctx, st)[1])]
                        for st in self.STAGES}
                line_keys = keys["trial"] + [keys["heat"][0]] + keys["final"]      # what one line may play
                if len(set(keys["trial"])) != len(keys["trial"]) or \
                        set(keys["trial"]) & set(keys["heat"] + keys["final"]) or \
                        set(keys["heat"]) & set(keys["final"]):
                    errs.append("persistent: a line never plays a seed twice; the trial, heat and final seeds must all "
                                f"differ ({len(line_keys)} per line)")
            except StrategyError:
                pass                                                    # reported below
        try:
            heats, adv, fsize = self._numbers(ctx)
            tk, tt, tp = self._stage(ctx, "trial")
            if "matches" in tp:
                m, nseeds = tp["matches"], len(self._seeds(ctx, tp.get("seeds"), tt))
                if not isinstance(m, int) or isinstance(m, bool) or m < 1 or m != nseeds:
                    errs.append(f"params.trial.matches {m!r}: the time-trial matches per line, one per trial seed "
                                f"({nseeds} seeds)")
            hk, ht, hp = self._stage(ctx, "heat")
            fk, ft, fp = self._stage(ctx, "final")
            if tt is not None and (len(tt.entrant_sides) != 1 or tt.platform_sides):
                errs.append(f"the trial task {tk} must have one entrant side and no platform side (a time trial)")
            size = len(ht.seats) if ht is not None else None
            if ht is not None and ft is not None:
                if len(ht.entrant_sides) != size or len(ft.entrant_sides) != len(ft.seats):
                    errs.append("the heat and final tasks have one seat per entrant side")
                if len(ft.seats) != fsize:
                    errs.append(f"the final task {fk} has {len(ft.seats)} entrant seats; heats x advance = {fsize}")
                if not 0 < adv < size:
                    errs.append(f"params.advance {adv}: between 1 and the heat's {size} seats - 1")
                if len(ctx.entrants) != heats * size:
                    errs.append(f"{len(ctx.entrants)} entrants for {heats} heats of {size}: exactly {heats * size}")
            for stage, task, p, want in (("trial", tt, tp, None), ("heat", ht, hp, (1, heats)), ("final", ft, fp, (1,))):
                sd = self._seeds(ctx, p.get("seeds"), task)
                if want is not None and len(sd) not in want:
                    errs.append(f"params.{stage}.seeds: {len(sd)} seeds (one{' or one per heat' if stage == 'heat' else ''})")
                errs += seeds_mod.problems(sd, official=ctx.comp.official, task=task)
        except StrategyError as e:
            errs.append(str(e))
        return errs, warns

    def _total(self, ctx: Context) -> int:
        _, _, tp = self._stage(ctx, "trial")
        heats, _, _ = self._numbers(ctx)
        return len(ctx.entrants) * len(self._seeds(ctx, tp.get("seeds"), self._stage(ctx, "trial")[1])) + heats + 1

    def _first(self, ctx: Context, task) -> str:
        f = ctx.comp.params.get("first")
        return f if f in (task.first_choices or task.side_ids) else task.first_default

    def plan(self, ctx: Context) -> list[Planned]:
        key, task, p = self._stage(ctx, "trial")
        if task is None:
            raise StrategyError(f"task {key} is unknown: its slots are needed to plan")
        w = width_for(self._total(ctx))
        rows, n = [], 0
        for e in ctx.entrants:
            prev = None
            for i, seed in enumerate(self._seeds(ctx, p.get("seeds"), task), 1):
                n += 1
                r = Planned(fixture_id(ctx.comp, n, w), key, seats_for(task, {task.entrant_sides[0].id: e}),
                            seed, self._first(ctx, task), {"stage": "trial", "entrant": e, "seed_index": i})
                if ctx.comp.mode == "persistent":           # the entrant's trial runs one after another
                    r.lines = {seat: line_name(e) for seat in r.seats}
                    r.depends_on = [prev] if prev else []
                    prev = r.fixture_id
                rows.append(r)
        return rows

    @staticmethod
    def _continue_lines(ctx: Context, row: Planned) -> Planned:
        """Persistent: the row's seats continue their entrants' lines, after each line's last fixture."""
        if ctx.comp.mode != "persistent":
            return row
        row.lines = {seat: line_name(e) for seat, e in row.seats.items()}
        last = {}
        for r in ctx.state.ordered_rows():
            for e in r.seats.values():
                last[e] = r.fixture_id
        row.depends_on = list(dict.fromkeys(last[e] for e in row.seats.values() if e in last))
        return row

    @staticmethod
    def _rows(ctx: Context, stage: str) -> list:
        return [r for r in ctx.state.ordered_rows() if r.labels.get("stage") == stage]

    def trial_matches(self, ctx: Context) -> int:
        """The time-trial matches of each line (each entrant flies every trial seed once): params.trial.matches when
        the definition states it (e.g. 3), else the number of trial seeds; check() holds the two
        equal."""
        _, task, p = self._stage(ctx, "trial")
        m = p.get("matches")
        if isinstance(m, int) and not isinstance(m, bool) and m > 0:
            return m
        return len(self._seeds(ctx, p.get("seeds"), task))

    def trial_scores(self, ctx: Context) -> dict:
        """entrant -> {"trial": its time-trial score or None, "matches": N, "valid", "no_result", "pending" (matches
        still to fly)}.

        The time-trial score is the mean over the line's N trial matches with a match that ended without
        a valid result for the entrant (no_result once its reruns are used up, or its side invalid) counted 0: the sum
        of the valid values / N, so a voided bad match never raises the mean. A run voided for a platform fault and
        replayed under the competition's rerun rule counts as its replay's result (the ledger keeps the fixture's
        final valid Verdict); only a final no_result counts 0. A value is the continuous metric when the results
        carry it, else the score. While trial matches are still to fly the score is the sum so far / N; None while
        none of the entrant's trial matches is decided."""
        _, task, _ = self._stage(ctx, "trial")
        metric = getattr(task, "continuous_metric", None) if task is not None else None
        n = self.trial_matches(ctx)
        acc: dict = {e: {"sum": 0.0, "valid": 0, "no_result": 0} for e in ctx.entrants}
        for r in self._rows(ctx, "trial"):
            e, res = r.labels.get("entrant"), r.result
            a = acc.setdefault(e, {"sum": 0.0, "valid": 0, "no_result": 0})
            if not r.terminal:
                continue
            v = None
            if r.status == "resolved" and res and (res.get("valid") or {}).get(e):
                v = ((res.get("metrics") or {}).get(e) or {}).get(metric) if metric else None
                v = v if v is not None else (res.get("scores") or {}).get(e)
            if v is None:
                a["no_result"] += 1                                     # counts 0
            else:
                a["sum"] += float(v)
                a["valid"] += 1
        return {e: {"trial": (a["sum"] / n if a["valid"] + a["no_result"] else None), "matches": n,
                    "valid": a["valid"], "no_result": a["no_result"],
                    "pending": max(0, n - a["valid"] - a["no_result"])}
                for e, a in acc.items()}

    def trial_ranking(self, ctx: Context) -> list[tuple[str, float | None]]:
        """(entrant, time-trial score) best first (trial_scores: the mean over the N trial matches, a match without a
        valid result counted 0); an entrant with no decided trial match last; ties by the order of admission."""
        sc = {e: s["trial"] for e, s in self.trial_scores(ctx).items()}
        order = sorted(sc, key=lambda e: (sc[e] is None, -(sc[e] or 0.0),
                                          ctx.entrants.index(e) if e in ctx.entrants else len(ctx.entrants)))
        return [(e, sc[e]) for e in order]

    @staticmethod
    def placing(row) -> list:
        """A resolved fixture's entrants in rank order (an invalid side last, in seat order)."""
        res = row.result or {}
        ranks = res.get("ranks") or {}
        seats = list(row.seats.values())
        return sorted(seats, key=lambda e: (ranks.get(e) is None, ranks.get(e) or 0, seats.index(e)))

    def advance(self, ctx: Context) -> list[Planned]:
        if ctx.state is None:
            return []
        heats, adv, _ = self._numbers(ctx)
        trial, heat_rows, final_rows = (self._rows(ctx, s) for s in self.STAGES)
        w = width_for(self._total(ctx))
        n0 = len(trial)
        if trial and all(r.terminal for r in trial) and not heat_rows:
            key, task, p = self._stage(ctx, "heat")
            sd = self._seeds(ctx, p.get("seeds"), task)
            ranked = [e for e, _ in self.trial_ranking(ctx)]
            out = []
            for h, group in enumerate(snake(ranked, heats), 1):
                seats = {seat: e for seat, e in zip(task.seats, group)}
                out.append(self._continue_lines(ctx, Planned(
                    fixture_id(ctx.comp, n0 + h, w), key, seats, sd[(h - 1) % len(sd)], self._first(ctx, task),
                    {"stage": "heat", "heat": h, "seeding": ",".join(str(ranked.index(e) + 1) for e in group)})))
            return out
        if len(heat_rows) == heats and all(r.terminal for r in heat_rows) and not final_rows:
            key, task, p = self._stage(ctx, "final")
            sd = self._seeds(ctx, p.get("seeds"), task)
            places = [self.placing(r) for r in sorted(heat_rows, key=lambda r: r.labels["heat"])]
            trank = [e for e, _ in self.trial_ranking(ctx)]
            lineup = [e for i in range(adv)                             # heat winners first, then the seconds,
                      for e in sorted((pl[i] for pl in places if i < len(pl)), key=trank.index)]   # each by trial rank
            return [self._continue_lines(ctx, Planned(fixture_id(ctx.comp, n0 + heats + 1, w), key,
                                                      dict(zip(task.seats, lineup)), sd[0], self._first(ctx, task),
                                                      {"stage": "final"}))]
        return []

    def classification(self, ctx: Context) -> list[dict]:
        """The event's places: the final's, then each heat place below the advancing ones (by heat place, then by the
        time-trial rank); before the final: [] (no classification yet)."""
        heats, adv, _ = self._numbers(ctx)
        final = [r for r in self._rows(ctx, "final") if r.status == "resolved"]
        heat_rows = sorted(self._rows(ctx, "heat"), key=lambda r: r.labels["heat"])
        if not final:
            return []
        trank = [e for e, _ in self.trial_ranking(ctx)]
        out = [{"entrant": e, "place": i + 1, "stage": "final"} for i, e in enumerate(self.placing(final[0]))]
        places = [self.placing(r) for r in heat_rows]
        size = max((len(p) for p in places), default=0)
        for k in range(adv, size):
            rest = sorted((p[k] for p in places if k < len(p)), key=trank.index)
            for e in rest:
                out.append({"entrant": e, "place": len(out) + 1, "stage": f"heat place {k + 1}"})
        return out


STRATEGIES = {s.id: s for s in (RoundRobin(), RoundRobinSerial(), RoundRobinKnockoutSerial(), GrandPrix(), OpenBoard(),
                                 OpenBoardSerial(), Ladder(), HeatsFinal())}


def get(strategy_id: str) -> Strategy:
    s = STRATEGIES.get(strategy_id)
    if s is None:
        raise StrategyError(f"unknown schedule strategy {strategy_id!r} (known: {', '.join(sorted(STRATEGIES))})")
    return s
