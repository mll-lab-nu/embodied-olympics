"""Checking a Competition definition before it is frozen and planned: the spec's schema (when PyYAML and jsonschema
are installed), then the rules the schema cannot state, then the strategy's own parameter checks. Errors stop a plan;
warnings are reported.

Rules checked here (with the Task releases and Entries when the catalog knows them):
  - the competition id, the fixture-id code, unique entrants, entry ids of the form entrant@vN;
  - an official competition plays frozen releases only, binds hidden seeds by reference,
    seats agent Entries only (a built-in player is for ad-hoc fixtures) and asks for certified backends;
  - every Task release is known (official: an unknown release is an error), not withdrawn, and in the equivalence
    class the competition names; results merge only within one class, so several classes need ladder@1;
  - continuity: persistent rules exactly when the mode is persistent, the schema's constants, every Task with one
    seat per side (decided 10-21: persistent v1 only for such formats, coach matches included), and (policy
    persistent_release) a persistent Task release for a persistent competition, a fresh one for a fresh competition;
    the persistent disk rule `disk` (decided 10-21, replaces snapshot_quota / over_quota): a soft cap the same for
    every entrant, {cap, mode: soft, warn_at: 0.8, over_cap: not_carried, usage_in_status: true} (game status shows
    the use and warns at warn_at; after the match a snapshot over the cap is taken but not carried, the line continues
    from its last commit, recorded on the commit; mode hard waits for a disk quota on the hosts); the cap should be
    the Task's (its persistent TaskSpec's seat_resources.disk, which the Runner applies; a mismatch is a warning while
    the spec draft's example differs);
  - admission over time only for an open board or a ladder in fresh mode;
  - the rerun rule and the aggregation rule are known; controls name roles the draft knows;
  - draws (core 0.5.2): schedule.params.draws = allowed only with a strategy that plans such fixtures (the round
    robins), Tasks that can end in a draw (TaskSpec scoring.draws: the sport's draw point) and an aggregation that
    counts a draw (agg.DRAW_RULES); a round robin whose Tasks all have a draw point must state draws (allowed or
    decided): left out it is an error; a stated value that differs from the sport's own rule for a level
    round-robin match (schedule.py round_robin_draws: football, 3x3 basketball, tennis allowed;
    American football decided by its overtime) is a warning;
  - the Entry digests match the Entry records;
  - a declared taxonomy block (taxonomy.py: context, continuity, format, control, structure, ranking, attempts) has
    known values and says what the definition does (its ids, its Task's format, its attempts).
"""
from __future__ import annotations

from . import aggregate as agg, model, records as records_mod, schedule, taxonomy


def _bytes(v) -> int | None:
    """A common.schema.yaml Size ("20GiB", "512MiB", "20GB", a number of bytes) in bytes; None if unreadable."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v)
    s = str(v or "").strip()
    for suf, mult in (("TiB", 1 << 40), ("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10), ("TB", 10 ** 12),
                      ("GB", 10 ** 9), ("MB", 10 ** 6), ("KB", 10 ** 3), ("B", 1)):
        if s.endswith(suf):
            try:
                return int(float(s[:-len(suf)]) * mult)
            except ValueError:
                return None
    return int(s) if s.isdigit() else None


PERSISTENT_CONSTS = {"start_empty": True, "advance_on": "valid_verdict", "between_fixtures": "no_compute",
                     "seeds_unique_per_line": True,
                     "snapshot_at": "after_seat_stopped", "no_result": "keep_last_commit_retire_seed"}
# lines / one_seat_per_side (the team duel, three seats of one model per side): one line per
# entrant with one seat per side (decided 10-21), or one line per seat position of the entrant's side
PERSISTENT_LINES = {("per_entrant", True), ("per_entrant_seat", False)}


DISK_CONSTS = {"mode": "soft", "over_cap": "not_carried", "usage_in_status": True}


class Report:
    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings}


def check(comp: model.Competition, tasks: dict, entries: dict, *, entrants: list | None = None,
          schema: bool = True, opened: bool = False) -> Report:
    """`tasks`: task key -> TaskInfo or None (unknown); `entries`: entrant -> EntryInfo or None; `opened`: the
    definition's ledger is already open (its definition is frozen: rules that would ask for a change of the
    definition are warnings)."""
    rep = Report()
    rec = comp.rec
    if schema:
        v = records_mod.validator()
        if v.available:
            for e in v.errors(rec):
                rep.error(f"schema: {e}")
        else:
            rep.warn(f"schema check skipped: {v.reason}")
    for p in comp.policy_problems:
        rep.error(p)
    tx_problems = list(comp.taxonomy_problems)   # a declared taxonomy (context ... ranking) that is not what it does
    tx_problems += [p for p in taxonomy.check(rec, tasks) if p not in tx_problems]
    for p in tx_problems:
        rep.error(p)
    if not model.COMPETITION_ID.match(str(rec.get("competition_id", ""))):
        rep.error(f"competition_id {rec.get('competition_id')!r} is not a CompetitionId")
    if rec.get("code") is None:
        rep.warn(f"no code: fixture ids use the derived prefix {comp.code}")
    elif not model.CODE.match(str(rec["code"])):
        rep.error(f"code {rec['code']!r}: 2-8 upper-case letters or digits")

    # entrants
    names = [e.get("entrant") for e in comp.entrants]
    if len(set(names)) != len(names):
        rep.error(f"entrants repeat: {names}")
    ids = [(e.get("entry") or {}).get("entry") for e in comp.entrants]
    if len(set(ids)) != len(ids):
        rep.error("one Entry is listed twice")
    for e in comp.entrants:
        ref = e.get("entry") or {}
        m = model.ENTRY_ID.match(str(ref.get("entry", "")))
        if not m:
            rep.error(f"entrant {e.get('entrant')}: {ref.get('entry')!r} is not entrant@v<version>")
        elif m.group(1) != e.get("entrant"):
            rep.error(f"entrant {e.get('entrant')} but the Entry is {ref.get('entry')} (entrant {m.group(1)})")
        if not model.DIGEST.match(str(ref.get("entry_digest", ""))):
            rep.error(f"entrant {e.get('entrant')}: entry_digest {ref.get('entry_digest')!r}")
        info = entries.get(e.get("entrant"))
        if info is None:
            (rep.error if comp.official else rep.warn)(
                f"entrant {e.get('entrant')}: Entry {ref.get('entry')} is not in the catalog (its digest and kind "
                "cannot be checked)")
            continue
        if info.digest and ref.get("entry_digest") and info.digest != ref.get("entry_digest"):
            rep.error(f"entrant {e.get('entrant')}: entry_digest {ref.get('entry_digest')} but the Entry record has "
                      f"{info.digest}")
        if info.entrant != e.get("entrant"):
            rep.error(f"entrant {e.get('entrant')}: the Entry record belongs to {info.entrant}")
        if comp.official and info.kind != "agent":
            rep.error(f"entrant {e.get('entrant')}: a {info.kind} Entry in an official competition (built-in players "
                      "only play ad-hoc fixtures)")
        cap = (rec.get("entry_policy") or {}).get("budget_cap_usd")
        spend = (((info.record or {}).get("budget") or {}).get("max_usd"))
        if cap is not None and info.kind == "agent" and (spend is None or float(spend) > float(cap)):
            rep.error(f"entrant {e.get('entrant')}: its Entry's budget max_usd {spend} is above the competition's "
                      f"cap {cap} (entry_policy.budget_cap_usd, the same for every entrant)")

    caps = {(((x.record or {}).get("budget") or {}).get("max_usd")) for x in entries.values()
            if x is not None and x.kind == "agent"}
    if len(caps) > 1:
        rep.warn(f"the entrants' model budgets differ {sorted(caps, key=str)}: the same cap for everyone is the rule")

    # tasks
    classes = set()
    for t in comp.tasks:
        ref = t.get("ref") or {}
        info = tasks.get(ref.get("key"))
        classes.add(t.get("equivalence_class") or ref.get("key"))
        if info is None:
            (rep.error if comp.official else rep.warn)(
                f"task {ref.get('key')} release {ref.get('release')} is not in the catalog (official competitions "
                "need its slots, seeds and status)")
            continue
        if comp.official and info.status != "frozen":
            rep.error(f"task {info.key}: release status {info.status}; an official competition plays frozen "
                      "releases only")
        if info.status == "withdrawn":
            rep.error(f"task {info.key}: the release is withdrawn")
        if info.equivalence_class and t.get("equivalence_class") and info.equivalence_class != t["equivalence_class"]:
            rep.error(f"task {info.key}: the competition says equivalence class {t['equivalence_class']}, the release "
                      f"{info.equivalence_class}")
        if comp.policies.persistent_release == "require_persistent":
            if info.continuity is None:
                rep.warn(f"task {info.key} declares no continuity (a gen-1 task): cannot check it is the "
                         f"{comp.mode} variant")
            elif info.continuity != comp.mode:
                rep.error(f"task {info.key} is the {info.continuity} release but the competition is {comp.mode} "
                          "(decision 6: fresh and persistent are two releases; policy persistent_release)")
    if len(classes) > 1 and comp.strategy not in ("ladder@1", "heats_final@1"):
        rep.error(f"tasks in {len(classes)} equivalence classes {sorted(classes)}: one Competition is one ranking, "
                  "results merge within one class only; use one competition per Task condition (or ladder@1, "
                  "heats_final@1)")

    # continuity
    mode = comp.continuity.get("mode")
    if mode not in ("fresh", "persistent"):
        rep.error(f"continuity.mode {mode!r}")
    if (mode == "persistent") != ("persistent" in comp.continuity):
        rep.error("continuity.persistent is given exactly when the mode is persistent")
    if comp.persistent:
        if "one_seat_per_line" in comp.persistent:   # renamed 10-21 (fwspec section 15.10)
            rep.error("continuity.persistent.one_seat_per_line is renamed one_seat_per_side (persistent v1 only for "
                      "formats with one seat per side; decided 10-21)")
        for k, want in PERSISTENT_CONSTS.items():
            if comp.persistent.get(k) != want:
                rep.error(f"continuity.persistent.{k} must be {want!r} (persistent invariant)")
        carry = comp.persistent.get("carry") or []
        if not carry or not set(carry) <= {"workspace", "home"}:
            rep.error("continuity.persistent.carry: workspace and/or home")
        for old in ("snapshot_quota", "over_quota"):  # replaced 10-21 by the soft cap `disk`
            if old in comp.persistent:
                rep.error(f"continuity.persistent.{old} is replaced by continuity.persistent.disk (decided 10-21: "
                          "{cap, mode: soft, warn_at: 0.8, over_cap: not_carried, usage_in_status: true})")
        disk = comp.persistent.get("disk")
        if not isinstance(disk, dict):
            rep.error("continuity.persistent.disk: {cap, mode: soft, warn_at, over_cap: not_carried, "
                      "usage_in_status: true} (the persistent disk's soft cap, the same for every entrant)")
            disk = {}
        else:
            for k, want in DISK_CONSTS.items():
                if disk.get(k) != want:
                    rep.error(f"continuity.persistent.disk.{k} {disk.get(k)!r}: {want!r} (decided 10-21"
                              + ("; mode hard waits for a disk quota on the hosts)" if k == "mode" else ")"))
            wa = disk.get("warn_at")
            if not isinstance(wa, (int, float)) or isinstance(wa, bool) or not 0 < wa <= 1:
                rep.error(f"continuity.persistent.disk.warn_at {wa!r}: a fraction of the cap in (0, 1] (0.8)")
            if not _bytes(disk.get("cap")):
                rep.error(f"continuity.persistent.disk.cap {disk.get('cap')!r}: a size (20GiB)")
        lines = (comp.persistent.get("lines"), comp.persistent.get("one_seat_per_side"))
        if lines not in PERSISTENT_LINES:
            rep.error(f"continuity.persistent lines {lines[0]!r} with one_seat_per_side {lines[1]!r}: per_entrant with "
                      "true (one seat per side, decided 10-21) or per_entrant_seat with false (several seats per side, "
                      "one line per seat position)")
        for t in comp.tasks:          # decided 10-21: one seat per side; or one line per seat position
            info = tasks.get((t.get("ref") or {}).get("key"))
            multi = [s.id for s in (info.entrant_sides if info is not None else []) if len(s.seats) > 1]
            if multi and lines != ("per_entrant_seat", False):
                rep.error(f"task {info.key}: side(s) {multi} have several seats; with one_seat_per_side true persistent "
                          "is only for formats with one seat per side (a coach match, one seat commanding all of its "
                          "side's robots, is one seat; decided 10-21, fwspec decision 13); a team format takes "
                          "lines per_entrant_seat, one_seat_per_side false")
            if info is not None and not multi and lines == ("per_entrant_seat", False):
                rep.error(f"task {info.key} has one seat per side: lines per_entrant, one_seat_per_side true")
        cap = disk.get("cap")
        for t in comp.tasks:
            info = tasks.get((t.get("ref") or {}).get("key"))
            tdisk = (((info.taskspec if info is not None else None) or {}).get("seat_resources") or {}).get("disk")
            if cap and tdisk is not None and _bytes(tdisk) != _bytes(cap):  # a warning: the spec draft's example B
                rep.warn(f"continuity.persistent.disk.cap {cap!r} is not the Task's cap: task {info.key} declares "  # has
                         f"seat_resources.disk {tdisk!r}, which the Runner applies to every seat")     # 40 / 20
    for c in comp.control:
        if c.get("role") not in model.CONTROL_ROLES:
            rep.error(f"control {c.get('competition')}: role {c.get('role')!r} (one of {model.CONTROL_ROLES})")
        if c.get("competition") == comp.id:
            rep.error("a competition is not its own control")
    if comp.control and mode != "persistent":
        rep.warn("controls are listed by the persistent competition they control")

    # admission
    strat = None
    try:
        strat = schedule.get(comp.strategy)
    except schedule.StrategyError as e:
        rep.error(str(e))
    if comp.admission:
        if strat is not None and not strat.admits:
            rep.error(f"admission over time needs an open board or a ladder, not {comp.strategy}")
        if mode != "fresh":
            rep.error("admission over time is for fresh competitions only")
        if comp.admission.get("seeds", "same_set_for_every_entrant") != "same_set_for_every_entrant":
            rep.error("admission.seeds: same_set_for_every_entrant (comparable results)")

    # rerun, aggregation, backends
    rr = comp.rerun
    if int(rr.get("max_runs", 0)) < 1:
        rep.error("rerun.max_runs >= 1")
    bad = set(rr.get("on_faults") or []) - set(model.FAULT_CLASSES)
    if bad:
        rep.error(f"rerun.on_faults: unknown classes {sorted(bad)}")
    if "agent" in (rr.get("on_faults") or []):
        rep.warn("rerun.on_faults lists agent: an agent's own fault is a result, not a reason to rerun")
    ag = comp.aggregate
    if ag.get("rule") not in agg.RULES:
        rep.error(f"aggregate.rule {ag.get('rule')!r} (known: {', '.join(agg.RULES)})")
    dr = (comp.params or {}).get("draws", "decided")
    if dr not in schedule.DRAWS:
        rep.error(f"schedule.params.draws {dr!r}: one of {', '.join(schedule.DRAWS)}")
    elif dr == "allowed":                             # core 0.5.2: a level match may end as a draw
        if strat is not None and not strat.draws:
            rep.error(f"schedule.params.draws allowed: {comp.strategy} plans no fixture that may end in a draw "
                      "(only the round robins do; a playoff or an open board is decided)")
        for key, t in (tasks or {}).items():
            if t is not None and t.taskspec and not t.draw_after:
                rep.error(f"schedule.params.draws allowed: Task {key} cannot end in a draw (its TaskSpec declares no "
                          "scoring.draws: the sport has no draw point, sport.toml [tiebreaks] draw_after)")
        if ag.get("rule") in agg.RULES and ag.get("rule") not in agg.DRAW_RULES:
            rep.error(f"schedule.params.draws allowed: aggregate.rule {ag.get('rule')} does not count a draw (one of "
                      f"{', '.join(agg.DRAW_RULES)})")
        if strat is not None and strat.draws:          # the sport's own rule (schedule.round_robin_draws) says decided
            for key, t in (tasks or {}).items():
                if t is not None and t.taskspec and t.draw_after:
                    rule, why = schedule.round_robin_draws(t.taskspec)
                    if rule == "decided":
                        rep.warn(f"schedule.params.draws allowed: Task {key}: {why}; a round-robin draw is looser "
                                 "than the sport (write draws: decided unless that is intended)")
    elif strat is not None and strat.draws and tasks:
        # a round robin of Tasks that can end level, its fixtures decided: every level match is settled by the sport's
        # later tiebreaks (a shoot-out, a coin toss) and the table counts a full win where the sport's own rules for a
        # round robin say draw. Left out, the default "decided" did this silently in an official release, so for
        # Tasks that all have a draw point the choice must be written down: an error when draws is absent (a warning
        # for a ledger already opened under that definition, which can no longer change), a warning when it says
        # decided where the sport's own rule for a level round-robin match is a draw (schedule.round_robin_draws,
        # 11-22: follow the real sport; decided is that rule where the sport plays its own overtime).
        known = [t for t in tasks.values() if t is not None and t.taskspec]
        drawable = [t for t in known if t.draw_after]
        absent = "draws" not in (comp.params or {})
        if drawable and len(drawable) == len(known) == len(tasks):
            rules = {schedule.round_robin_draws(t.taskspec) for t in drawable}
            want = "allowed" if any(r == "allowed" for r, _ in rules) else "decided"
            why = "; ".join(sorted(w for _, w in rules))
            text = (f"{comp.strategy} plans round-robin fixtures and every Task can end in a draw (TaskSpec "
                    "scoring.draws), but no fixture allows one: level matches go to the sport's later tiebreaks (a "
                    "shoot-out, an overtime or a coin toss) and count as full wins")
            if absent and not opened:
                rep.error(f"schedule.params.draws is not set: {text}; write draws: {want} (the sport's own rule: "
                          f"{why}), or the other value if that is intended")
            elif want == "allowed":
                rep.warn(f"schedule.params.draws {'(absent: decided)' if absent else dr}: {text}; the sport's own "
                         f"rule: {why}; set schedule.params.draws = allowed unless that is intended")
        elif drawable:
            rep.warn(f"schedule.params.draws {dr}: some of the Tasks can end in a draw and others cannot; every "
                     "level match of the drawable Tasks goes to the sport's later tiebreaks")
    if ag.get("rule") == "league_table@1":            # the football round robin (league.py, framework/task/season.py)
        from framework.task import season  # noqa: PLC0415
        from framework.competition import league as league_mod  # noqa: PLC0415
        for key, t in (tasks or {}).items():
            if t is not None and t.taskspec and not season.league_task(t.taskspec):
                rep.error(f"aggregate.rule league_table@1: Task {key} is not a two-side football Task")
            elif t is not None and t.taskspec and not league_mod.task_draws(t.taskspec):
                rep.error(f"aggregate.rule league_table@1: Task {key} cannot end in a draw (its TaskSpec declares no "
                          "scoring.draws; core 0.5.2): a level round-robin match would go to a shoot-out")
        if (comp.params or {}).get("draws") != "allowed":     # the round robin's level matches end as draws (10-28)
            rep.error("aggregate.rule league_table@1: the round robin's fixtures must allow a draw "
                      "(schedule.params.draws = allowed): a level match ends at full time, no shoot-out")
    if ag.get("rule") in ("last_round@1", "best_round@1", "mean_round@1") and comp.strategy != "open_board_serial@1":   # EVALOPS 11-03
        rep.error(f"aggregate.rule {ag.get('rule')} ranks a persistent solo series: schedule open_board_serial@1")
    if ag.get("rule") == "points_table@1":
        for key, t in (tasks or {}).items():
            if t is not None and len(t.entrant_sides) != 2:
                rep.error(f"aggregate.rule points_table@1 ranks duels: Task {key} has {len(t.entrant_sides)} entrant "
                          "sides")
    if ag.get("side_scores") is not None:
        from .aggregate import SIDE_SCORES  # noqa: PLC0415
        if ag["side_scores"] not in SIDE_SCORES:
            rep.error(f"aggregate.side_scores {ag['side_scores']!r}: one of {', '.join(SIDE_SCORES)}")
        elif ag["side_scores"] == "lower" and ag.get("rule") != "points_table@1":
            rep.warn(f"aggregate.side_scores lower is read by points_table@1 only, the rule is {ag.get('rule')}")
    if ag.get("missing", "no_result") != "no_result":
        rep.error("aggregate.missing: no_result")
    if ag.get("secondary") not in (None, "bradley_terry", "mean_point_share", "mean_metric"):
        rep.warn(f"aggregate.secondary {ag.get('secondary')!r} is not computed by this package")
    if comp.official and not (rec.get("backends") or {}).get("certified_only"):
        rep.warn("an official competition should ask for certified backends only (backends.certified_only)")

    # the strategy's own checks
    if strat is not None:
        ctx = schedule.Context(comp=comp, tasks=tasks, entrants=list(entrants or comp.entrant_names))
        try:
            errs, warns = strat.check(ctx)
        except schedule.StrategyError as e:
            errs, warns = [str(e)], []
        for e in errs:
            rep.error(f"{comp.strategy}: {e}")
        for w in warns:
            rep.warn(f"{comp.strategy}: {w}")
        if not errs and all(tasks.get(r["key"]) is not None for r in comp.task_refs):
            try:
                rows = strat.plan(ctx)
            except schedule.StrategyError as e:
                rep.error(f"{comp.strategy}: {e}")
                rows = []
            bad = [(row.fixture_id, p) for row in rows for p in schedule.seat_sharing(comp, tasks[row.task], row.seats)]
            if bad:
                rep.error(f"{bad[0][0]}: {bad[0][1]}" + (f" (and {len(bad) - 1} more)" if len(bad) > 1 else ""))
    return rep
