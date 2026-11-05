"""The competition's brief (the unified instruction of 10-30: Competition / Task / Fixture are three layers; coord-home inbox
gpt_prompt_design_1030.md, review-notes ARCHIVE 10-30 "统一提示词"). The Task's instruction and its RULES.md are
frozen with the Task release and say nothing about any competition; when a Competition seats a fixture, the seat gets

    the instruction  framework.task.instruction.compose(text, brief(comp, ts)): the brief's "rules" lines (chapter 2:
                     what this competition is, how a result counts, the standings order where there are standings)
                     and "setup" lines (chapter 3: persistent or fresh, the opponents' continuity) in place of the
                     frozen text's two ad-hoc lines;
    `game rules`     the Task's RULES.md (Part A) followed by part_b(comp, ts) (Part B: the competition's rules:
                     how results count, the standings and their tiebreaks with the gait score where it applies,
                     continuity).

Both are functions of the competition's frozen definition (eo-competition/1) and the Task's TaskSpec only, so every
fixture of one competition and Task gets the same text. Without a competition (an ad-hoc run) the seat gets the
frozen files as they are. No sport is named here: what differs between sports comes from the TaskSpec and the sport's
declarations (framework/task/season.py for the round-robin standings).

    brief(comp, ts) -> {"rules": [...], "setup": [...], "kind": str}
    part_b(comp, ts) -> str
    seat_files(comp, ts, instruction_text, rules_md) -> (instruction, rules)    what a backend writes into a seat
"""
from __future__ import annotations

from framework.task import season

from . import league, taxonomy

RULE_TEXT = {
    "pairwise_matrix+bradley_terry@1": ("every valid result enters the head-to-head record of the entrants, and a "
                                        "Bradley-Terry rating fitted on all results ranks them"),
    "win_rate@1": "entrants are ranked by the share of their matches they win",
    "points_total@1": "each finishing position scores points, and entrants are ranked by their total",
    "points_total+last_race@1": ("each finishing position scores points, and entrants are ranked by their total; "
                                 "entrants level on points are separated by their places in the last race, then by "
                                 "more wins, more second places and so on"),
    "mean_score@1": "entrants are ranked by their mean score over their matches",
    "ladder@1": "entrants climb the opponent levels; a level counts as cleared at the win rate `game rules` states",
    "heats_final@1": ("the final's places come first, then the heat places below the qualifying ones; the time "
                      "trial stays the main score: the mean over all of an entrant's time-trial runs, a run without "
                      "a valid result counting 0"),
    "points_table@1": ("a win scores 3 points in the standings, a draw 1 (only where a match may end level), a loss 0; "
                       "entrants level on points are separated by their score difference, then by the results "
                       "between them, then by a lot fixed before the start"),
    "last_round@1": ("entrants are ranked by their result in the last match of the series; entrants level there are "
                     "separated by their best match of the series"),
    "best_round@1": ("entrants are ranked by their best match of the series; entrants level there are separated by "
                     "their second-best match"),
    "mean_round@1": ("entrants are ranked by the mean of their results over all the matches of the series, a match "
                     "without a valid result counting 0; entrants level there are separated by their best match of "
                     "the series"),
}
SCHEDULE_TEXT = {
    "round_robin@1": "a round robin: every pair of entrants meets",
    "round_robin_serial@1": "a round robin in series: every pair of entrants meets, each entrant playing its matches "
                            "one after another",
    "round_robin_knockout_serial@1": ("a round robin in series, every pair of entrants meeting once, then a knockout: "
                                      "the top four of the round-robin standings play the semi-finals (first against "
                                      "fourth, second against third), the winners the final and the losers the "
                                      "bronze match; a knockout match is never drawn, and one without a valid "
                                      "result goes to the entrant placed higher in the round robin"),
    "grand_prix@1": "a series of races between the entrants",
    "open_board@1": "an open board: every entrant plays the platform's opponent on the same seeds",
    "open_board_serial@1": "a series: every entrant plays the same seeds in the same order, one match after another",
    "ladder@1": "a ladder: every entrant plays the platform's opponent levels in turn",
    "heats_final@1": ("a time trial ranks the entrants, snake-seeded heats follow, and the best of each heat fly a "
                      "final"),
}


def _cont(comp: dict) -> str:
    return ((comp.get("continuity") or {}).get("mode") or "fresh")


def _entrant_sides(ts: dict) -> list:
    return [s for s in (ts.get("slots") or {}).get("sides") or [] if s.get("kind", "entrant") == "entrant"]


def _agent_opponents(ts: dict) -> bool:
    return len(_entrant_sides(ts)) >= 2


def standings_sentence(ts: dict) -> str:
    """The league standings' order in one sentence (season.order); the gait score named where it applies, with what it
    never does (Chi 10-30)."""
    order = [x for x in season.order(ts) if x != "points"]
    words = []
    for x in order:
        if x == "gait score":
            words.append("a gait score that measures how natural (human-like) your robots' walking is (defined in "
                         "`game rules`; it never changes the result of any match, but it can decide your league "
                         "ranking when the earlier criteria are level)")
        else:
            words.append(x)
    head, last = words[:-1], words[-1]
    return ("Ties on points in the round-robin standings are broken by " + ", ".join(head[:-1])
            + (", " if len(head) > 1 else "") + "then " + head[-1] + ", then " + last + "."
            if head else f"Ties on points are broken by {last}.")


def fixture_draws(comp: dict | None, ts: dict) -> bool:
    """The fixtures of this competition allow a draw (schedule.params.draws = allowed, core 0.5.2) and the Task has a
    draw point (TaskSpec scoring.draws): a level match then ends as a draw."""
    params = ((comp or {}).get("schedule") or {}).get("params") or {}
    return params.get("draws") == "allowed" and bool(league.task_draws(ts))


def series_length(comp: dict) -> int | None:
    """The official matches of each entrant's line in a persistent competition (PERSISTIMPL 11-02, mechanism A), when
    every line has the same number; None otherwise (or in a fresh competition)."""
    comp = taxonomy.normalize(comp)[0]     # a new-style definition: its ids from its taxonomy block
    if _cont(comp) != "persistent":
        return None
    sch = comp.get("schedule") or {}
    p = sch.get("params") or {}
    strategy = str(sch.get("strategy") or "")
    if strategy == "round_robin_serial@1":
        names = [e.get("entrant") for e in comp.get("entrants") or []]
        cycles = int(p.get("cycles", 1))
        if p.get("cycle_order") is None:
            return 2 * (len(names) - 1) * cycles if len(names) >= 2 else None
        per: dict = {}
        for a, b in p["cycle_order"]:
            per[a] = per.get(a, 0) + 1
            per[b] = per.get(b, 0) + 1
        counts = {per.get(n, 0) for n in names}
        return counts.pop() * cycles if len(counts) == 1 and 0 not in counts else None
    if strategy == "round_robin_knockout_serial@1":     # the round robin's matches; the knockout comes on top
        return rr_matches(comp)
    if strategy == "grand_prix@1":                  # persistent: every entrant drives every race
        return int(p.get("races", 1))
    if strategy == "open_board_serial@1":           # every line plays the whole seed list
        from . import seeds as seeds_mod  # noqa: PLC0415
        try:
            return len(seeds_mod.parse(p.get("seed_refs", p.get("seeds")))) or None
        except seeds_mod.SeedError:
            return None
    return None


def rr_matches(comp: dict) -> int | None:
    """The round-robin matches of each line of a round_robin_knockout_serial@1 board (entrants - 1)."""
    comp = taxonomy.normalize(comp)[0]     # a new-style definition: its ids from its taxonomy block
    p = ((comp.get("schedule") or {}).get("params") or {})
    names = [e.get("entrant") for e in comp.get("entrants") or []]
    if p.get("rounds"):
        per: dict = {}
        for rnd in p["rounds"]:
            for a, b in rnd:
                per[a] = per.get(a, 0) + 1
                per[b] = per.get(b, 0) + 1
        counts = {per.get(n, 0) for n in names}
        return counts.pop() if len(counts) == 1 and 0 not in counts else None
    return len(names) - 1 if len(names) >= 2 else None


def knockout_sentence(n: int | None) -> str:
    """The series of a round robin + knockout board: its matches and that every one counts."""
    head = f"The series has {n} round-robin matches for you" if n else "The series has a round robin for you"
    return (head + ", then, if you finish in the top four of the round-robin standings, a semi-final and the final "
            "or the bronze match. Every round-robin match counts the same for your round-robin place, which decides "
            "whether and where you enter the knockout, and the knockout decides the medals, so a match you have won "
            "does not finish your work: the next one still counts.")


def heats_counts(comp: dict) -> tuple[int | None, int]:
    """(trial runs per line, places per heat that fly the final) of a heats_final@1 board."""
    comp = taxonomy.normalize(comp)[0]     # a new-style definition: its ids from its taxonomy block
    p = ((comp.get("schedule") or {}).get("params") or {})
    m = (p.get("trial") or {}).get("matches")
    if isinstance(m, int) and not isinstance(m, bool) and m > 0:   # stated (Chi 11-04: the drone's 3)
        return m, int(p.get("advance", 2))
    from . import seeds as seeds_mod  # noqa: PLC0415
    try:
        n = len(seeds_mod.parse((p.get("trial") or {}).get("seeds"))) or None
    except (seeds_mod.SeedError, TypeError):
        n = None
    return n, int(p.get("advance", 2))


def heats_sentence(n: int | None, advance: int) -> str:
    """The series of a persistent time trial -> heats -> final board."""
    runs = (f"{n} time-trial runs" if n and n > 1 else "a time-trial run") if n else "the time trial"
    score = (f"Your time-trial score is the mean over all {n} runs, a run without a valid result counting 0. "
             if n and n > 1 else "")
    return (f"The series has {runs} for you, then a heat, then the final if you finish in the first {advance} of "
            "your heat. " + score + "The time trial seeds the heats and the final decides the places, so a good "
            "result in one match does not finish your work: the next one still counts.")


LAST_ROUND = "last_round@1"
BEST_ROUND = "best_round@1"
MEAN_ROUND = "mean_round@1"


def series_sentence(n: int | None, solo: bool = False, rule: str | None = None) -> str:
    """Mechanism A: the series' length and how its matches count (goals, never technique), by the aggregation rule:
    last_round@1 ranks by the last match (the best match breaks a tie there); best_round@1 by the best match (the
    second best breaks a tie there); mean_round@1 by the mean over all the matches, a match without a valid result
    counting 0 (the best match breaks a tie there); every other rule counts every match the same. `solo`: a series with no agent opponent (a time trial, a trick show): nothing is won against anyone, a good
    result is."""
    head = (f"The series has {n} official matches for you" if n else "The series has several official matches for "
            "you")
    done = "a good result in one match" if solo else "a match you have won"
    if rule == LAST_ROUND:
        return (head + "; `game spec` says which one this is. Your final ranking is your result in the last match of "
                "the series, and your best match of the series breaks a tie there, so " + done + " before the last "
                "does not finish your work: the last match decides.")
    if rule == MEAN_ROUND:
        return (head + "; `game spec` says which one this is. Your final ranking is the mean of your results over all "
                "the matches of the series, a match without a valid result counting 0, and your best match breaks a "
                "tie there, so " + done + " does not finish your work: every match counts as much as the others, the "
                "next one still counts.")
    if rule == BEST_ROUND:
        return (head + "; `game spec` says which one this is. Your final ranking is your best match of the series, and "
                "your second-best match breaks a tie there, so a weak match costs you nothing once a better one is in, "
                "and every match is a chance to improve your best: the next one can still raise it.")
    return (head + "; `game spec` says which one this is. Your final ranking counts the results of the whole series, "
            f"every match as much as the others, so {done} does not finish your work: the next one still counts.")


def brief(comp: dict, ts: dict) -> dict:
    comp = taxonomy.normalize(comp)[0]     # a new-style definition: its ids from its taxonomy block
    title = str(comp.get("title") or comp.get("competition_id") or "this competition")
    rule = str((comp.get("aggregate") or {}).get("rule") or "")
    strategy = str((comp.get("schedule") or {}).get("strategy") or "")
    persistent = _cont(comp) == "persistent"
    agents = _agent_opponents(ts)
    rules = []
    draws = fixture_draws(comp, ts)
    if rule == league.RULE and season.league_task(ts):
        level = ("" if draws else                     # the winner line above states the draw (instruction.win_line)
                 " A match level after regular time counts as a draw in the standings; the shoot-out it then goes to "
                 "decides only that match's winner.")
        rules.append(f"This match is part of {title}, a round robin in which every pair of teams meets: a win scores "
                     f"{league.WIN} points in the standings, a draw {league.DRAW}, a loss {league.LOSS}." + level)
        rules.append(standings_sentence(ts))
        kind = "league"
    else:
        sched = SCHEDULE_TEXT.get(strategy)
        how = RULE_TEXT.get(rule, "results count as Part B of `game rules` states")
        rules.append(f"This match is part of {title}" + (f" ({sched})" if sched else "") + f": {how}. Each match's "
                     "result is decided as stated above.")
        kind = rule or "competition"
    rules.append("Part B of `game rules` has the competition's complete rules.")
    setup = [f"You are playing a match of {title}, a "
             + ("persistent competition: your seat's state carries over from your earlier matches in it to your next "
                "ones (Continuity, below)." if persistent else
                "fresh competition: every match starts from a clean seat.")]
    if persistent and strategy == "round_robin_knockout_serial@1":
        setup.append(knockout_sentence(series_length(comp)))
    elif persistent and strategy == "heats_final@1":
        setup.append(heats_sentence(*heats_counts(comp)))
    elif persistent:                                # PERSISTIMPL 11-02, mechanism A: the tournament objective
        setup.append(series_sentence(series_length(comp), solo=not agents, rule=rule))
    if agents:
        setup.append("Your opponents are agents like you: they carry their state over between their matches and keep "
                     "improving from match to match." if persistent else "Your opponents start each match fresh too.")
    out = {"rules": rules, "setup": setup, "kind": kind}
    if draws:                                       # the fixture's own winner line in place of the decided one
        from framework.task import instruction  # noqa: PLC0415
        solo = not _agent_opponents(ts) and not any(s.get("kind") == "platform"
                                                    for s in (ts.get("slots") or {}).get("sides") or [])
        out["win"] = [instruction.win_line(ts, solo, False), instruction.win_line(ts, solo, True)]
    return out


def part_b(comp: dict, ts: dict) -> str:
    """Part B of `game rules`: the competition's rules for this Task."""
    comp = taxonomy.normalize(comp)[0]     # a new-style definition: its ids from its taxonomy block
    from framework.task import rules as task_rules  # noqa: PLC0415
    title = str(comp.get("title") or comp.get("competition_id") or "this competition")
    rule = str((comp.get("aggregate") or {}).get("rule") or "")
    strategy = str((comp.get("schedule") or {}).get("strategy") or "")
    lines = [task_rules.PART_B, "", f"Competition `{comp.get('competition_id', '-')}`: {title}"
             + (" (official results)." if comp.get("official") else " (unofficial results)."), ""]
    sched = SCHEDULE_TEXT.get(strategy)
    if sched:
        lines += [f"Format: {sched}.", ""]
    if rule == league.RULE and season.league_task(ts):
        lines += season.rules_lines(ts)[1:]
    else:
        lines += ["## How results count", "", RULE_TEXT.get(rule, f"Aggregation rule `{rule}`.").capitalize() + ".",
                  "A match that ends without a valid result after its reruns counts for no one (no result)."]
    cont = comp.get("continuity") or {}
    lines += ["", "## Continuity", ""]
    if _cont(comp) == "persistent":
        p = cont.get("persistent") or {}
        disk = p.get("disk") or {}
        carry = listing_words([{"workspace": "your workspace", "home": "your home directory (your tools' memory and "
                                "session history)"}.get(x, x) for x in p.get("carry") or ["workspace", "home"]])
        lines += [f"- Persistent: {carry} carry over from each of your matches in this competition to your next one; "
                  "every entrant has a line of its own and starts it empty.",
                  "- Nothing runs between matches; neither the platform nor anyone else changes the carried state.",
                  f"- The carried state may use up to {str(disk.get('cap', '-')).replace('GiB', ' GB')} "
                  f"({'soft' if disk.get('mode', 'soft') == 'soft' else 'hard'} cap; `game status` warns at "
                  f"{int(round(float(disk.get('warn_at', 0.8)) * 100))} %); a match whose state is over it at its end "
                  "is not carried: the next match starts from the last carried state.",
                  "- Only a match with a valid result moves your line on; a voided match is replayed from the same "
                  "carried state."]
        if _agent_opponents(ts):
            lines.append("- Your opponents carry their own state over in the same way.")
        n = series_length(comp)
        if strategy == "heats_final@1":
            n, adv = heats_counts(comp)
            lines.append(f"- The series: {n or 'the'} time-trial run{'s' if (n or 2) > 1 else ''} for each entrant, "
                         f"then a heat, then the final for the first {adv} of each heat; every match continues "
                         "from your last carried state.")
        elif strategy == "round_robin_knockout_serial@1":
            lines.append((f"- The series: {n} round-robin matches for each entrant" if n else
                          "- The series: the round robin's matches for each entrant")
                         + ", then a semi-final and the final or the bronze match for the top four; each knockout "
                         "match continues from your last carried state.")
        else:
            lines.append(f"- The series: {n} official matches for each entrant" if n else
                         "- The series: several official matches for each entrant")
            lines[-1] += ("; the ranking is your result in the last of them, your best one breaking a tie there."
                          if rule == LAST_ROUND else
                          "; the ranking is your best result among them, your second best breaking a tie there."
                          if rule == BEST_ROUND else
                          "; the ranking is the mean of your results over all of them (a match without a valid result "
                          "counts 0), your best one breaking a tie there."
                          if rule == MEAN_ROUND else "; the ranking counts every one of them the same.")
            if strategy == "grand_prix@1":
                lines.append(grid_sentence(comp))
    else:
        lines.append("- Fresh: every match starts from a clean seat; nothing carries over between matches.")
    lines += ["", "A side that resigns or does not show loses the match."]
    return "\n".join(lines) + "\n"


def grid_sentence(comp: dict) -> str:
    """A persistent grand_prix@1 series: how each race's seats (the grid of a sport whose grid is the seat order) are
    set."""
    p = (comp.get("schedule") or {}).get("params") or {}
    if p.get("grid", "previous_result") == "previous_result":
        return ("- The races run one after another, every entrant in every race: the first race's seats are the "
                "competition's seating; each later race seats the entrants in the previous race's finishing order "
                "(its winner in the first seat).")
    return "- The races run one after another, every entrant in every race, each in the competition's fixed seating."


def listing_words(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def seat_files(comp: dict | None, ts: dict, instruction_text: str, rules_md: str | None) -> tuple[str, str | None]:
    """The seat's instruction and `game rules` text for a fixture of `comp` (None: ad hoc, the frozen files)."""
    from framework.task import instruction  # noqa: PLC0415
    if not comp:
        return instruction_text, rules_md
    b = brief(comp, ts)
    text = instruction.compose(instruction_text, b)
    rules = None if rules_md is None else rules_md.rstrip("\n") + "\n\n" + part_b(comp, ts)
    return text, rules


__all__ = ["brief", "part_b", "seat_files", "standings_sentence", "series_length"]
