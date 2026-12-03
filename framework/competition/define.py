"""`eo comp define`: the eo-competition/1 definition of one board for one Task, from the Task, the roster and a few
choices, so that sixteen sports x two boards are not written by hand.

    eo comp define --board arena|persistent --task KEY|DIR --entrant ENTRY [--entrant ENTRY ...] --id ID
                   [--seeds SPEC] [--matches N] [--seat-orders both|one] [--draws allowed|decided] [--reruns 1]
                   [--concurrency K] [--rule RULE] [--season S] [--title T] [--code CODE] [--unofficial]
                   [--side-scores higher|lower] [--out FILE] [--records FILE ...]

--side-scores lower: the Task's side scores are lower-is-better (billiards: the balls left), written as
aggregate.side_scores; points_table@1's score difference is then against - for (framework/competition/aggregate.py).

Boards (the release formats, decided 10-28 / 11-02; taxonomy context, framework/competition/taxonomy.py: arena =
open_arena, persistent = olympics_championship, also accepted as --board values, and championship):
    arena       Open Arena. A Task with two entrant sides: round_robin@1, every pair, each seed with the seats swapped
                (--seat-orders both, A first; football: --seat-orders one, one match per pair with the halves
                switching ends). A Task with one entrant side: open_board@1, the same seeds for every entrant.
    persistent  Olympics Championship (was the Persistent Championship): one persistent line per entrant (a
                persistent Task). --format rr+ko (the release's Persistent duel board, EVALOPS 11-03): round_robin_knockout_serial@1, a single round robin
                in the circle method's rounds (6 entrants: 15 fixtures in 5 rounds), then semi-finals 1v4 and 2v3, a
                final and a bronze match seeded by points_table@1 (19 fixtures); --seeds a pool of at least
                2 x (entrants + 1) seeds. --format rr (default):
                round_robin_serial@1 with
                --matches N rounds of disjoint pairs from the circle method (balanced_cycle: each pair once with the
                first seat balanced, then swapped), M/2 fixtures per round at once; a seed per fixture that neither
                line has played (the strategy assigns them from the pool). A Task with one entrant side (a time
                trial, a trick show): open_board_serial@1, each line plays --matches N runs on the
                first N seeds of --seeds, the same for every entrant, every line at once (concurrency = entrants),
                ranked by mean_round@1 (the mean of the N rounds, a round without a valid result counted 0, ties by
                the best round), or by the series rule the Task declares (TaskSpec scoring.series_rule:
                mean_round@1, or the older last_round@1 / best_round@1).

Seeds (--seeds): "indices:18,19" (hidden references hidden-pool/<cell>/<i> of the Task's cell), "cell:<cell>/l1;
indices:18" (a sub-cell), "draw:REVEAL:N" (the committed sha256-rank draw of N distinct seeds, revealed value REVEAL)
or "dev:1,2" (public dev seeds: an unofficial definition only). Entrants: Entry ids (opus@v1) or eo-entry/1 files.

Draws (--draws): left out, a round robin of a Task with a draw point (TaskSpec scoring.draws) gets the sport's own
rule for a level round-robin match (schedule.py round_robin_draws, follow the real sport), written into
the definition: allowed for football (a level group-stage match is a draw) and for a sport whose only
step after a level score is our last-resort coin toss (3x3 basketball, tennis); decided for a sport that settles a
level match by its own extra play (American football's overtime). Any other definition is decided; the knockout of
rr+ko is always decided. An explicit --draws that differs from the sport's rule is written down too (the check
warns). The default applies to new definitions only: played matches keep the rule they were played under.
The definition is checked (framework/competition/validate.py) before it is written; nothing is planned.
"""
from __future__ import annotations

from . import aggregate as agg, model, schedule

PERSISTENT_RULES = {"lines": "per_entrant", "carry": ["workspace", "home"],
                    "disk": {"cap": "20GiB", "mode": "soft", "warn_at": 0.8, "over_cap": "not_carried",
                             "usage_in_status": True},
                    "snapshot_at": "after_seat_stopped", "start_empty": True, "advance_on": "valid_verdict",
                    "no_result": "keep_last_commit_retire_seed", "between_fixtures": "no_compute",
                    "seeds_unique_per_line": True, "one_seat_per_side": True}


BOARD_ALIASES = {"open_arena": "arena", "olympics_championship": "persistent", "championship": "persistent"}


class DefineError(model.CompetitionError):
    pass


def seeds_spec(text: str | None, task: model.TaskInfo, official: bool):
    """The params seed list of --seeds (see the module text)."""
    if not text:
        raise DefineError("--seeds: give indices:I,J, cell:C;indices:I, draw:REVEAL:N or dev:N,M")
    cell = task.seed_cell
    out = {}
    for part in text.split(";"):
        k, _, v = part.strip().partition(":")
        if k == "cell":
            cell = v
        elif k == "indices":
            out = {"pool": "hidden", "cell": cell, "indices": [int(x) for x in v.split(",") if x.strip()]}
        elif k == "draw":
            reveal, _, n = v.rpartition(":")
            out = {"pool": "hidden", "cell": cell, "distinct": int(n), "pool_size": task.pool_size,
                   "draw": {"method": "sha256-rank", "reveal": reveal}}
        elif k == "dev":
            out = {"pool": "dev", "values": [int(x) for x in v.split(",") if x.strip()]}
        else:
            raise DefineError(f"--seeds: unknown part {part!r}")
    if out.get("pool") == "hidden":
        out["cell"] = cell
    if official and out.get("pool") == "dev":
        raise DefineError("--seeds dev: an official definition binds hidden seeds (use --unofficial for dev seeds)")
    return out


def rounds(entrants: list, n: int) -> list:
    """The first n rounds of disjoint pairs [a, b] (seat 1, seat 2) of the balanced two-seat cycle, repeated when n
    exceeds one cycle (2 (M - 1) rounds for an even M)."""
    flat = schedule.balanced_cycle(list(entrants))
    per = max(1, len(entrants) // 2)
    cyc = [flat[i:i + per] for i in range(0, len(flat), per)]
    if not cyc:
        raise DefineError("a persistent board needs at least two entrants")
    out = []
    while len(out) < n:
        out.append(cyc[len(out) % len(cyc)])
    return [[a, b] for rnd in out for a, b in rnd]


def define(*, board: str, task: model.TaskInfo, entrants: list, comp_id: str, seeds: str | None,
           matches: int | None = None, seat_orders: str = "both", draws: str | None = None, reruns: int = 1,
           concurrency: int | None = None, rule: str | None = None, season: str | None = None,
           title: str | None = None, code: str | None = None, official: bool = True, fmt: str = "rr",
           side_scores: str = "higher") -> dict:
    """The eo-competition/1 record. `entrants`: [model.EntryInfo] in order. fmt (persistent duels): rr or rr+ko."""
    board = BOARD_ALIASES.get(board, board)
    if fmt not in ("rr", "rr+ko"):
        raise DefineError("--format: rr or rr+ko")
    if side_scores not in agg.SIDE_SCORES:
        raise DefineError(f"--side-scores: {' or '.join(agg.SIDE_SCORES)}")
    if fmt == "rr+ko" and board != "persistent":
        raise DefineError("--format rr+ko is the Persistent duel board's format (--board persistent)")
    if task is None:
        raise DefineError("the Task is not in the catalog (an official board needs its release record)")
    names = [e.entrant for e in entrants]
    if len(set(names)) != len(names):
        raise DefineError(f"entrants repeat: {names}")
    sides = len(task.entrant_sides)
    sd = seeds_spec(seeds, task, official)
    drawable_rr = sides == 2 and bool(task.draw_after)     # a round robin whose level matches can be draws
    if draws is None:                                      # the sport's own round-robin rule (see the module text)
        draws = schedule.round_robin_draws(task.taskspec or {})[0] if drawable_rr else "decided"
    if draws not in schedule.DRAWS:
        raise DefineError(f"--draws {draws!r}: one of {', '.join(schedule.DRAWS)}")
    params: dict = {"first": task.first_default}
    cont: dict = {"mode": "fresh"}
    if board == "arena":
        if sides == 2:
            strategy = "round_robin@1"
            params.update(pairs="all", seat_orders=seat_orders, seeds=sd, draws=draws)
            n_fixtures = len(names) * (len(names) - 1) // 2 * (2 if seat_orders == "both" else 1) * \
                len(model_seeds(sd, task))
        elif sides == 1:
            strategy = "open_board@1"
            k = len(model_seeds(sd, task))
            params.update(seeds_per_entrant=k, same_seeds_for_every_entrant=True, seed_refs=sd)
            n_fixtures = len(names) * k
        else:
            raise DefineError(f"{task.key}: {sides} entrant sides; arena boards are duels or solo here")
    elif board == "persistent":
        if task.continuity != "persistent":
            raise DefineError(f"{task.key} is a {task.continuity} Task: the Persistent board plays its persistent "
                              "variant (continuity persistent)")
        if fmt == "rr+ko":
            if sides != 2:
                raise DefineError(f"--format rr+ko: {task.key} has {sides} entrant sides; the knockout is for duels")
            if len(names) < 4:
                raise DefineError("--format rr+ko: at least four entrants (semi-finals 1v4, 2v3)")
            strategy = "round_robin_knockout_serial@1"
            rnds = schedule.circle_rounds(names)
            if matches and matches != len(rnds):
                raise DefineError(f"--matches {matches}: a single round robin of {len(names)} entrants has "
                                  f"{len(rnds)} rounds (leave --matches out with --format rr+ko)")
            params.update(rounds=[[[a, b] for a, b in rnd] for rnd in rnds],
                          knockout={"qualify": 4, "bronze": True, "seats": "lot"},
                          materialize="on_predecessors_resolved", seeds=sd, draws=draws)
            n_fixtures = sum(len(r) for r in rnds) + 4
            rule = rule or "points_table@1"
        elif not matches:
            raise DefineError("--matches N: the number of rounds (each line plays one match per round)")
        elif sides == 2:
            strategy = "round_robin_serial@1"
            order = rounds(names, matches)
            params.update(cycles=1, cycle_order=order, materialize="on_predecessors_resolved", seeds=sd, draws=draws)
            n_fixtures = len(order)
        elif sides == 1:                            # the solo series, the same seeds for all
            strategy = "open_board_serial@1"
            pool = model_seeds(sd, task)
            if len(pool) < matches:
                raise DefineError(f"--matches {matches}: the seeds give {len(pool)} (a line never plays a seed twice)")
            refs = [s["ref"] if s["kind"] == "hidden" else s["value"] for s in pool[:matches]]
            params.update(seeds_per_entrant=matches, materialize="on_predecessors_resolved",
                          seeds=refs if pool[0]["kind"] == "hidden" else {"pool": "dev", "values": refs})
            if draws == "allowed":
                raise DefineError("--draws allowed: a solo series plans no fixture that may end in a draw")
            n_fixtures = len(names) * matches
        else:
            raise DefineError(f"{task.key}: {sides} entrant sides; persistent boards are duels or solo series here")
        disk = ((task.taskspec or {}).get("seat_resources") or {}).get("disk") or "20GiB"
        cont = {"mode": "persistent", "persistent": {**PERSISTENT_RULES,
                                                     "disk": {**PERSISTENT_RULES["disk"], "cap": disk}}}
        if schedule.multi_seat(task):                # a team format: one line per seat position
            cont["persistent"].update(lines="per_entrant_seat", one_seat_per_side=False)
    else:
        raise DefineError("--board: arena or persistent")
    if draws == "decided" and not drawable_rr:            # a drawable round robin states decided (validate.py)
        params.pop("draws", None)
    if board == "persistent" and sides == 1 and not rule:   # a solo series ranks by the mean of its
        rule = task.series_rule or "mean_round@1"          # rounds (was last_round@1, EVALOPS 11-03), or by the rule
                                                           # its Task declares (scoring.series_rule)
    from framework.task import season as season_mod  # noqa: PLC0415
    league = draws == "allowed" and season_mod.league_task(task.taskspec or {})
    rule = rule or ("league_table@1" if league else agg.default_rule(task))
    primary = {"pairwise_matrix+bradley_terry@1": ("pairwise_matrix", "bradley_terry"),
               "win_rate@1": ("win_rate", "mean_point_share"), "mean_score@1": ("mean_score", None),
               "points_total@1": ("points_table", "bradley_terry"), "league_table@1": ("league_table", None),
               "points_table@1": ("points_table", "bradley_terry"), "last_round@1": ("last_round", None),
               "best_round@1": ("best_round", None), "mean_round@1": ("mean_round", None)}
    pri, sec = primary.get(rule, (rule.split("@")[0], None))
    per_round = (max(1, len(names) // 2) if sides == 2 else len(names)) if board == "persistent" else n_fixtures
    rec = {"schema": "eo-competition/1", "competition_id": comp_id, "official": official,
           "title": title or f"{task.key} · {'Open Arena' if board == 'arena' else 'Olympics Championship'}",
           "season": season,
           "tasks": [{"ref": dict(task.ref), "equivalence_class": task.equivalence_class or task.key}],
           "entrants": [{"entrant": e.entrant, "entry": dict(e.ref)} for e in entrants],
           "aliasing": {"prefix": "Opponent", "draw": "random_without_replacement", "stable_within": "competition",
                        "reveal": "after_competition"},
           "continuity": cont,
           "schedule": {"strategy": strategy, "concurrency": int(concurrency or per_round), "params": params},
           "rerun": {"max_runs": 1 + int(reruns), "on_faults": ["plugin", "platform", "external", "undetermined"]},
           "aggregate": {"rule": rule, "primary": pri, "secondary": sec, "missing": "no_result",
                         **({"side_scores": side_scores} if side_scores != "higher" else {})},
           "entry_policy": {"budget_cap_usd": None},
           "backends": {"certified_only": bool(official), "allowed": ["apptainer"]}}
    if code:
        rec["code"] = code
    return rec


def model_seeds(spec, task) -> list:
    from . import seeds as seeds_mod  # noqa: PLC0415
    return seeds_mod.parse(spec, pool_size=task.pool_size, cell=task.seed_cell)
