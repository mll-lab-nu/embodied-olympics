"""Scheduling strategies (`schedule.strategy` = name@version; fwspec competition.schema.yaml). A strategy turns the
frozen parameters and the entrants into planned fixtures: which Task, which entrant in each entrant seat (the Task
declares the slots, platform sides are never filled), which seed, which side moves first, and for persistent lines
the line of each seat and the fixtures it waits for. The Competition driver turns a plan row into a sealed Fixture
when it can be played (fresh: at once; persistent: after both lines' previous fixtures have their results).

    round_robin@1         fresh duel / team: every pair, several seeds, each seed twice with the seats swapped
    round_robin_serial@1  persistent duel: lines per entrant, cycles, a new seed per line and fixture, serial lines
    grand_prix@1          N sides in one fixture (races): fixed or rotating seats, rotating start positions
    open_board@1          one entrant against the Task's platform side, the same seed set for everyone, entrants
                          admitted over time (fresh only)
    ladder@1              one entrant against platform opponent levels (one Task per level), all levels or climbing

Draws (core 0.5.2; Chi 10-28 / 10-30): params.draws = allowed | decided (default decided). Only the round robins
(round_robin@1, round_robin_serial@1) may plan fixtures that allow a draw (a football Championship round robin: a
level match ends as a draw); a playoff or an open board is always decided (the shoot-out). framework/competition/
validate.py checks the rest (every Task has a draw point, the aggregation counts draws).
"""
from __future__ import annotations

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


def line_name(entrant: str) -> str:
    return f"L-{entrant}"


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
    once per seed (competitions/PREP_zh.md S1). Fixture numbering: pairs in entrant order, then seeds, then seat orders.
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
def balanced_cycle(entrants: list) -> list[tuple]:
    """One cycle of a two-seat round robin: every pair twice, once in each seat order. The first half lists every pair
    once (round-robin rounds of disjoint pairs, circle method), each oriented to give the first seat to the entrant
    with fewer first seats so far; the second half repeats the pairs with the seats swapped."""
    names = list(entrants)
    if len(names) % 2:
        names.append(None)
    n = len(names)
    rounds = []
    order = names[:]
    for _ in range(n - 1):
        rounds.append([(order[i], order[n - 1 - i]) for i in range(n // 2)])
        order = [order[0]] + [order[-1]] + order[1:-1]
    first_half, a_count = [], {e: 0 for e in entrants}
    for rnd in rounds:
        for x, y in rnd:
            if x is None or y is None:
                continue
            a, b = (x, y) if (a_count[x], entrants.index(x)) <= (a_count[y], entrants.index(y)) else (y, x)
            a_count[a] += 1
            first_half.append((a, b))
    return first_half + [(b, a) for a, b in first_half]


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
        if task is not None and (len(task.entrant_sides) != 2 or any(len(s.seats) != 1 for s in task.entrant_sides)):
            errs.append(f"{self.id} needs a task with two entrant sides of one seat each (one seat per line)")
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
        a_seat, b_seat = task.entrant_sides[0].seats[0], task.entrant_sides[1].seats[0]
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
            rows.append(Planned(fid, key, {a_seat: a, b_seat: b}, seed, first,
                                {"cycle": c, "round": r, "pair": f"{a} vs {b}", "seat_order": seen_pair[pk]},
                                {a_seat: line_name(a), b_seat: line_name(b)}, list(dict.fromkeys(deps)),
                                draws=draws_allowed(ctx)))
            last[a] = last[b] = fid
        return rows


# ------------------------------------------------------------------ N sides in one fixture
class GrandPrix(Strategy):
    """All entrants in one fixture per race (the Task's entrant seats; platform sides, such as scripted cars, are the
    Task's and stay unfilled). seats: fixed {seat: entrant} or the entrants in order; seat_rotation cyclic shifts them
    one seat per race; first: a side per race, `rotate` (spread over the races) or one side; groups: when there are
    more entrants than seats, the entrants of each race (a list per race, or `cyclic`)."""
    name = "grand_prix"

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
        if ctx.comp.mode != "fresh":
            errs.append(f"{self.id} is a fresh format here (persistent lines need one seat per line and serial "
                        "races; not planned by this strategy)")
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
        return rows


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


STRATEGIES = {s.id: s for s in (RoundRobin(), RoundRobinSerial(), GrandPrix(), OpenBoard(), Ladder())}


def get(strategy_id: str) -> Strategy:
    s = STRATEGIES.get(strategy_id)
    if s is None:
        raise StrategyError(f"unknown schedule strategy {strategy_id!r} (known: {', '.join(sorted(STRATEGIES))})")
    return s
