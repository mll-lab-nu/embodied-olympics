"""The layered competition taxonomy (Chi 11-04, before the evaluation): a competition definition says what it is in
five layers, each read on its own:

    context      open_arena | olympics_championship   which board (the Olympics Championship was the Persistent
                                                      Championship; "persistent", "championship" and "arena" are
                                                      accepted as aliases)
    continuity   fresh | persistent                   whether a seat's state carries from match to match
    format       solo | duel | team_duel | race       who meets in one match (team_duel: `control` coach, one seat
                                                      commanding its side's robots, or distributed, a seat per robot)
    structure    repeated_attempts | round_robin | round_robin+knockout | time_trial+heats_final | mass_start |
                 ladder                               how the matches are arranged (a "+" joins stages)
    ranking      mean_score | points_table | mean_round | best_round | last_round | pairwise_bradley_terry |
                 win_rate | points_total | points_total+last_race | league_table | classification |
                 levels_cleared
                                                      how the results become one order (points_total+last_race:
                                                      points_total with ties by the last race first, the F1-style
                                                      series of a six-car race format); `attempts` {n, no_result:
                                                      excluded | counts_zero} where each entrant has n attempts

The versioned ids that implement these layers stay what they were (schedule.strategy, aggregate.rule,
continuity.mode): STRATEGY maps (continuity, structure) to the schedule strategy and RULE maps a ranking to its rule,
so a definition may say either. An old-style definition (no `taxonomy` block) is read as it always was and its
taxonomy is derived (`describe`); a new-style definition declares a `taxonomy` block and may leave the ids out:
`normalize` fills them in, so both plan the same fixtures and rank the same way (tests/test_taxonomy.py proves it
for every definition in the repository and the release tooling). Nothing here changes how a competition runs.

    normalize(rec) -> (rec, problems)      a definition with its ids filled in from its taxonomy block
    describe(rec, tasks=None) -> dict      the full taxonomy (declared fields, the rest derived), for boards and status
    check(rec, tasks) -> [problem]         a declared taxonomy that disagrees with what the definition does
    new_style(rec, tasks=None) -> dict     the same definition written with the taxonomy block and without the ids
"""
from __future__ import annotations

import copy

CONTEXTS = ("open_arena", "olympics_championship")
CONTEXT_ALIASES = {"arena": "open_arena", "open-arena": "open_arena", "open": "open_arena",
                   "championship": "olympics_championship", "persistent": "olympics_championship",
                   "persistent_championship": "olympics_championship", "persistent_champion": "olympics_championship",
                   "olympics-championship": "olympics_championship"}
CONTINUITIES = ("fresh", "persistent")
FORMATS = ("solo", "duel", "team_duel", "race")
CONTROLS = ("coach", "distributed")
STRUCTURES = ("repeated_attempts", "round_robin", "round_robin+knockout", "time_trial+heats_final", "mass_start",
              "ladder")
STRUCTURE_ALIASES = {"heats_final": "time_trial+heats_final", "round_robin_knockout": "round_robin+knockout",
                     "grand_prix": "mass_start"}
NO_RESULT = ("excluded", "counts_zero")
KEYS = ("context", "continuity", "format", "control", "structure", "ranking", "attempts")

# schedule strategy <-> (structure, continuity); None: either continuity (continuity.mode decides)
STRUCTURE_OF = {"round_robin@1": ("round_robin", "fresh"),
                "round_robin_serial@1": ("round_robin", "persistent"),
                "round_robin_knockout_serial@1": ("round_robin+knockout", "persistent"),
                "open_board@1": ("repeated_attempts", "fresh"),
                "open_board_serial@1": ("repeated_attempts", "persistent"),
                "ladder@1": ("ladder", "fresh"),
                "heats_final@1": ("time_trial+heats_final", None),
                "grand_prix@1": ("mass_start", None)}    # persistent: a race format's series (PR #649)
STRATEGY = {}
for _sid, (_st, _c) in STRUCTURE_OF.items():
    for _cc in ((_c,) if _c else CONTINUITIES):
        STRATEGY[(_cc, _st)] = _sid

# aggregation rule <-> ranking
RANKING_OF = {"pairwise_matrix+bradley_terry@1": "pairwise_bradley_terry", "win_rate@1": "win_rate",
              "points_total@1": "points_total", "points_total+last_race@1": "points_total+last_race",
              "mean_score@1": "mean_score", "ladder@1": "levels_cleared",
              "heats_final@1": "classification", "league_table@1": "league_table", "points_table@1": "points_table",
              "last_round@1": "last_round", "best_round@1": "best_round", "mean_round@1": "mean_round"}
RULE = {v: k for k, v in RANKING_OF.items()}
RANKINGS = tuple(RULE)

# the strategies whose entrants each have a fixed number of attempts, and what a missing result counts
ATTEMPT_STRATEGIES = ("open_board@1", "open_board_serial@1", "heats_final@1")


def strategy_id(rec: dict) -> str:
    return str(((rec.get("schedule") or {}).get("strategy")) or "")


def rule_id(rec: dict) -> str:
    return str(((rec.get("aggregate") or {}).get("rule")) or "")


def mode_of(rec: dict) -> str:
    return str(((rec.get("continuity") or {}).get("mode")) or "fresh")


def _ranking_name(v) -> str:
    """A ranking as declared: its name, or name@version of the rule it is (only @1 exists)."""
    s = str(v)
    if s in RANKING_OF:
        return RANKING_OF[s]
    return s[:-2] if s.endswith("@1") else s


def canonical(tx: dict) -> tuple[dict, list]:
    """The declared taxonomy block with aliases resolved, and the problems with its values."""
    problems = []
    out = {}
    for k in tx:
        if k not in KEYS:
            problems.append(f"taxonomy.{k}: unknown field (known: {', '.join(KEYS)})")
    if "context" in tx:
        v = CONTEXT_ALIASES.get(str(tx["context"]), tx["context"])
        if v not in CONTEXTS:
            problems.append(f"taxonomy.context {tx['context']!r}: one of {', '.join(CONTEXTS)}")
        out["context"] = v
    if "continuity" in tx:
        if tx["continuity"] not in CONTINUITIES:
            problems.append(f"taxonomy.continuity {tx['continuity']!r}: one of {', '.join(CONTINUITIES)}")
        out["continuity"] = tx["continuity"]
    if "format" in tx:
        if tx["format"] not in FORMATS:
            problems.append(f"taxonomy.format {tx['format']!r}: one of {', '.join(FORMATS)}")
        out["format"] = tx["format"]
    if "control" in tx:
        if tx["control"] not in CONTROLS:
            problems.append(f"taxonomy.control {tx['control']!r}: one of {', '.join(CONTROLS)}")
        elif tx.get("format") != "team_duel":
            problems.append("taxonomy.control is the team_duel format's control mode (format team_duel)")
        out["control"] = tx["control"]
    if "structure" in tx:
        v = STRUCTURE_ALIASES.get(str(tx["structure"]), tx["structure"])
        if v not in STRUCTURES:
            problems.append(f"taxonomy.structure {tx['structure']!r}: one of {', '.join(STRUCTURES)}")
        out["structure"] = v
    if "ranking" in tx:
        v = _ranking_name(tx["ranking"])
        if v not in RULE:
            problems.append(f"taxonomy.ranking {tx['ranking']!r}: one of {', '.join(RANKINGS)}")
        out["ranking"] = v
    if "attempts" in tx:
        a = tx["attempts"]
        if not isinstance(a, dict) or set(a) - {"n", "no_result"}:
            problems.append("taxonomy.attempts: {n, no_result: excluded | counts_zero}")
        else:
            if "n" in a and (not isinstance(a["n"], int) or isinstance(a["n"], bool) or a["n"] < 1):
                problems.append(f"taxonomy.attempts.n {a['n']!r}: a positive integer")
            if "no_result" in a and a["no_result"] not in NO_RESULT:
                problems.append(f"taxonomy.attempts.no_result {a['no_result']!r}: one of {', '.join(NO_RESULT)}")
        out["attempts"] = a
    return out, problems


def normalize(rec: dict) -> tuple[dict, list]:
    """The definition with schedule.strategy, aggregate.rule and continuity.mode filled in from its taxonomy block
    (when it has one) and the block's aliases resolved; the problems found. A definition without a taxonomy block is
    returned as it is (the same object), so its digest never changes."""
    if not isinstance(rec, dict) or "taxonomy" not in rec:
        return rec, []
    tx = rec.get("taxonomy")
    if not isinstance(tx, dict):
        return rec, ["taxonomy: a mapping {context, continuity, format, control, structure, ranking, attempts}"]
    tx, problems = canonical(tx)
    out = copy.deepcopy(rec)
    out["taxonomy"] = tx
    cont = out.get("continuity")
    if not isinstance(cont, dict):
        cont = out["continuity"] = {}
    if "continuity" in tx:
        if "mode" not in cont:
            cont["mode"] = tx["continuity"]
        elif cont["mode"] != tx["continuity"]:
            problems.append(f"taxonomy.continuity {tx['continuity']} but continuity.mode {cont['mode']}")
    mode = cont.get("mode", "fresh")
    sch = out.get("schedule")
    if not isinstance(sch, dict):
        sch = out["schedule"] = {}
    if "structure" in tx:
        want = STRATEGY.get((mode, tx["structure"]))
        if not sch.get("strategy"):
            if want:
                sch["strategy"] = want
            elif tx["structure"] in STRUCTURES:
                problems.append(f"taxonomy.structure {tx['structure']} has no {mode} schedule strategy (known: "
                                + ", ".join(f"{c} {s}" for c, s in sorted(STRATEGY)) + ")")
        elif sch["strategy"] in STRUCTURE_OF and STRUCTURE_OF[sch["strategy"]][0] != tx["structure"]:
            problems.append(f"taxonomy.structure {tx['structure']} but schedule.strategy {sch['strategy']} is "
                            f"{STRUCTURE_OF[sch['strategy']][0]}")
    elif not sch.get("strategy"):
        problems.append("schedule.strategy or taxonomy.structure: the definition says how its matches are arranged")
    ag = out.get("aggregate")
    if not isinstance(ag, dict):
        ag = out["aggregate"] = {}
    if "ranking" in tx:
        want = RULE.get(tx["ranking"])
        if not ag.get("rule"):
            if want:
                ag["rule"] = want
        elif ag["rule"] in RANKING_OF and RANKING_OF[ag["rule"]] != tx["ranking"]:
            problems.append(f"taxonomy.ranking {tx['ranking']} but aggregate.rule {ag['rule']} is "
                            f"{RANKING_OF[ag['rule']]}")
    elif not ag.get("rule"):
        problems.append("aggregate.rule or taxonomy.ranking: the definition says how results are ranked")
    return out, problems


# ------------------------------------------------------------------ derivation
def format_of_task(task) -> tuple[str | None, str | None]:
    """(format, control) of one Task (model.TaskInfo): one entrant side solo, two a duel (team_duel when a side has
    several robots: coach with one seat commanding them, distributed with several seats), three or more a race."""
    if task is None:
        return None, None
    sides = task.entrant_sides
    if len(sides) == 1:
        return "solo", None
    if len(sides) >= 3:
        return "race", None
    if not sides:
        return None, None
    if any(len(s.seats) > 1 for s in sides):
        return "team_duel", "distributed"
    if any(len(s.robots) > 1 for s in sides):
        return "team_duel", "coach"
    return "duel", None


def _format(rec: dict, tasks: dict | None) -> tuple[str | None, str | None]:
    strategy = strategy_id(rec)
    if strategy in ("heats_final@1", "grand_prix@1"):
        return "race", None
    task = None
    if tasks:
        refs = [t.get("ref") or {} for t in rec.get("tasks") or []]
        task = next((tasks.get(r.get("key")) for r in refs if tasks.get(r.get("key")) is not None), None)
    if task is not None:
        return format_of_task(task)
    if strategy in ("open_board@1", "open_board_serial@1", "ladder@1"):
        return "solo", None
    return None, None                       # a round robin: duel or team_duel, the Task says which


def _attempts(rec: dict) -> dict | None:
    strategy = strategy_id(rec)
    params = (rec.get("schedule") or {}).get("params") or {}
    from . import brief  # noqa: PLC0415  (the brief counts the series the same way)
    if strategy == "heats_final@1":
        n, _ = brief.heats_counts(rec)
        return {"n": n, "no_result": "counts_zero", "stage": "time_trial"}
    if strategy == "open_board_serial@1":
        n = brief.series_length(rec) if mode_of(rec) == "persistent" else None
        return {"n": n or params.get("seeds_per_entrant"),       # mean_round@1 counts a missing round 0 (Chi 11-04 PM)
                "no_result": "counts_zero" if rule_id(rec) == "mean_round@1" else "excluded"}
    if strategy == "open_board@1":
        return {"n": params.get("seeds_per_entrant"), "no_result": "excluded"}
    return None


def _context(rec: dict) -> str:
    """The board of a definition that does not declare one: a fresh competition is the Open Arena, so is a persistent
    solo series (the solo sports' Open Arena series, EVALFLOW 11-04); the other persistent boards (the round robins,
    the knockout, the drone's time trial -> heats -> final) are the Olympics Championship."""
    if mode_of(rec) != "persistent" or strategy_id(rec) == "open_board_serial@1":
        return "open_arena"
    return "olympics_championship"


def describe(rec: dict, tasks: dict | None = None) -> dict:
    """The full taxonomy of a definition: the declared fields of its taxonomy block, the rest derived from its ids
    (and from the Tasks, `tasks`: key -> model.TaskInfo, for the format). `declared` names the declared fields; `ids`
    are the implementation's versioned ids."""
    rec, _ = normalize(rec)
    declared = dict(rec.get("taxonomy") or {}) if isinstance(rec.get("taxonomy"), dict) else {}
    strategy, rule = strategy_id(rec), rule_id(rec)
    fmt, control = _format(rec, tasks)
    structure = (STRUCTURE_OF.get(strategy) or (None,))[0]
    out = {"context": _context(rec), "continuity": mode_of(rec), "format": fmt, "control": control,
           "structure": structure, "stages": structure.split("+") if structure else [],
           "ranking": RANKING_OF.get(rule, rule.split("@")[0] if rule else None), "attempts": _attempts(rec)}
    for k, v in declared.items():
        if k == "attempts" and isinstance(v, dict) and isinstance(out["attempts"], dict):
            out["attempts"] = {**out["attempts"], **v}
        elif k == "structure":
            out[k] = v
            out["stages"] = str(v).split("+")
        else:
            out[k] = v
    out["ids"] = {"strategy": strategy, "rule": rule, "mode": mode_of(rec)}
    out["declared"] = sorted(declared)
    return out


def check(rec: dict, tasks: dict | None = None) -> list[str]:
    """Problems of a declared taxonomy block: bad values, and a declared layer that is not what the definition does
    (its format against its Task, its attempts against its schedule and rule). Old-style definitions: none."""
    rec2, problems = normalize(rec)
    declared = rec2.get("taxonomy") if isinstance(rec2, dict) else None
    if not isinstance(declared, dict):
        return problems
    derived = describe({k: v for k, v in rec2.items() if k != "taxonomy"}, tasks)
    if "format" in declared and derived["format"] and declared["format"] != derived["format"]:
        problems.append(f"taxonomy.format {declared['format']} but the Task makes it {derived['format']}")
    if declared.get("format") == "team_duel" and derived["control"] and \
            declared.get("control", derived["control"]) != derived["control"]:
        problems.append(f"taxonomy.control {declared['control']} but the Task's sides are {derived['control']} "
                        "(coach: one seat commands the side's robots; distributed: a seat per robot)")
    a = declared.get("attempts")
    if isinstance(a, dict):
        d = derived["attempts"]
        if d is None:
            problems.append(f"taxonomy.attempts: {derived['ids']['strategy']} gives no entrant a fixed number of "
                            "attempts")
        else:
            if "n" in a and d.get("n") is not None and a["n"] != d["n"]:
                problems.append(f"taxonomy.attempts.n {a['n']} but the schedule gives each entrant {d['n']}")
            if "no_result" in a and a["no_result"] != d["no_result"]:
                problems.append(f"taxonomy.attempts.no_result {a['no_result']} but {derived['ids']['rule']} counts "
                                f"a missing result as {d['no_result']}")
    return problems


def new_style(rec: dict, tasks: dict | None = None, *, keep_ids: bool = False) -> dict:
    """The same definition written new-style: a taxonomy block (context, continuity, format, control, structure,
    ranking, attempts) and, unless keep_ids, without schedule.strategy, aggregate.rule and continuity.mode."""
    d = describe(rec, tasks)
    tx = {"context": d["context"], "continuity": d["continuity"]}
    if d["format"]:
        tx["format"] = d["format"]
    if d["control"]:
        tx["control"] = d["control"]
    tx["structure"] = d["structure"]
    tx["ranking"] = d["ranking"]
    if d["attempts"] and d["attempts"].get("n"):
        tx["attempts"] = {"n": d["attempts"]["n"], "no_result": d["attempts"]["no_result"]}
    out = copy.deepcopy(rec)
    out.pop("taxonomy", None)
    if not keep_ids:
        if d["structure"] in STRUCTURES and STRATEGY.get((d["continuity"], d["structure"])) == d["ids"]["strategy"]:
            out["schedule"].pop("strategy", None)
        if d["ranking"] in RULE and RULE[d["ranking"]] == d["ids"]["rule"]:
            out["aggregate"].pop("rule", None)
        out["continuity"].pop("mode", None)
    head = {k: out[k] for k in ("schema", "competition_id") if k in out}
    return {**head, "taxonomy": tx, **{k: v for k, v in out.items() if k not in head}}


__all__ = ["normalize", "describe", "check", "new_style", "canonical", "format_of_task", "STRATEGY", "RULE",
           "STRUCTURE_OF", "RANKING_OF", "CONTEXTS", "FORMATS", "STRUCTURES", "RANKINGS"]
