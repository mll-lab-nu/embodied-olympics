"""The Fixture contract (fwspec fixture.schema.yaml, eo-fixture/1).

A Fixture binds one match's inputs: the Task release, an Entry per entrant seat (the Task declares the slots, the
Fixture only fills them), the anonymous code of every seat's entrant, the seed reference, the first-moving side, the
continuity (fresh / persistent) and each seat's carry-in snapshot, and the Runner's rerun limit. It never changes once
made (fixture_digest = sha256(JCS(record without fixture_digest))); a rerun is a new Run of the same Fixture.

Two kinds:
  official  made by a Competition (or a legacy round script on its behalf); the seed is a protected reference into
            the hidden pool, hidden-pool/<cell>/<i>, which only the trusted Runner resolves;
  adhoc     made by `eo run` / the SDK; the seed is a PUBLIC dev seed of the Task (TaskSpec seeds.dev; a gen-1 task:
            its tests/contract.json official.seeds), results are unofficial, and the hidden pool is never touched.

Draws (core 0.5.2): `draws: true` lets a level match end as a draw (a football round-robin
fixture); only for a Task with a draw point (TaskSpec scoring.draws.after). Absent (the default): the match is decided
(a playoff, the open board: the shoot-out). The Runner passes it to the world as RO_DRAWS=1.

Extension beyond the draft schema: `overrides`, run-time variables of a gen-1 task that
the Task does not fix yet (RCB_LEVEL of a format with levels, RCB_SLOWDOWN). They are part of the Fixture, so every Run of
it uses the same ones, and they make the result unofficial (verdict blocker runtime_override). An eo-taskspec/1 Task
fixes its level and slowdown, so its fixtures have none.
"""
from __future__ import annotations

from pathlib import Path

from . import canon, ids

SCHEMA = "eo-fixture/1"
FAULT_CLASSES = ("agent", "plugin", "platform", "external", "undetermined")
DEFAULT_RERUN = {"max_runs": 3, "on_faults": ["plugin", "platform", "external", "undetermined"]}
# The environment names that carry a match's seed into the world (core.taskspec.HIDDEN_ENV + RCB_SEED_INDEX). Only the
# Runner sets them, from the fixture's seed; an official fixture never overrides them (a dev seed must not ride in).
SEED_ENV = ("DUEL_SEED", "RCB_SEED", "RCB_SEED_SALT", "RCB_SEED_INDEX", "RO_SEED", "RO_SEED_SALT", "RO_SEED_INDEX")


class FixtureError(ValueError):
    pass


def digest_of(fx: dict) -> str:
    return canon.digest(canon.without(fx, "fixture_digest"))


def seal(fx: dict) -> dict:
    out = canon.without(fx, "fixture_digest")
    out["fixture_digest"] = digest_of(out)
    return out


def codes_for(seats: dict, given: dict | None = None) -> dict:
    """One code per entrant (the same entrant in two seats shares its code), drawn fresh unless `given` names it."""
    given = dict(given or {})
    by_entrant: dict = {}
    for s, ref in seats.items():
        if s in given:
            by_entrant.setdefault(ref["entry"], given[s])
    missing = [e for e in dict.fromkeys(r["entry"] for r in seats.values()) if e not in by_entrant]
    drawn = ids.draw_codes(missing, taken=by_entrant.values())
    by_entrant.update(drawn)
    return {s: by_entrant[ref["entry"]] for s, ref in seats.items()}


def carry_none(seats) -> dict:
    return {s: "none" for s in seats}


def make(task, seats: dict, *, kind: str = "adhoc", seed=None, first: str | None = None, competition=None,
         continuity: str = "fresh", carry_in: dict | None = None, codes: dict | None = None,
         rerun: dict | None = None, labels: dict | None = None, fixture_id: str | None = None,
         created_by: str = "cli", depends_on=None, overrides: dict | None = None, draws: bool = False) -> dict:
    """A sealed Fixture. `task` is a TaskView; `seats` {seat: EntryView or EntryRef}; `seed` an int (adhoc: a dev
    seed; default the Task's first) or {"kind": "hidden", "ref": ...} (official)."""
    refs = {s: (e.ref if hasattr(e, "ref") else dict(e)) for s, e in seats.items()}
    if kind == "adhoc":
        if isinstance(seed, dict):
            if seed.get("kind") != "dev":
                raise FixtureError("an ad-hoc fixture takes a public dev seed only, never the hidden pool")
            seed = seed.get("value")
        if seed is None:
            if not task.dev_seeds:
                raise FixtureError(f"task {task.key} declares no public dev seeds: an ad-hoc fixture has none to use")
            seed = task.dev_seeds[0]
        seed_rec = {"kind": "dev", "value": int(seed)}
    else:
        if not (isinstance(seed, dict) and seed.get("kind") == "hidden"):
            raise FixtureError("an official fixture binds a hidden seed reference (hidden-pool/<cell>/<i>)")
        seed_rec = {"kind": "hidden", "ref": seed["ref"]}
    fx = {"schema": SCHEMA,
          "fixture_id": fixture_id or ids.adhoc_fixture_id(),
          "kind": kind,
          "competition": competition if kind == "official" else None,
          "task": {"key": task.key, "release": task.release},
          "seats": refs,
          "codes": codes_for(refs, codes),
          "seed": seed_rec,
          "first": first or (task.first_choices[0] if task.first_choices else task.side_ids[0]),
          "continuity": continuity,
          "carry_in": dict(carry_in) if carry_in is not None else carry_none(refs),
          "rerun": dict(rerun or DEFAULT_RERUN),
          "labels": dict(labels or {}),
          "created": {"by": created_by, "at": ids.utc_now()}}
    if depends_on:
        fx["depends_on"] = list(depends_on)
    if draws:                       # core 0.5.2: a level match may end as a draw (a round-robin fixture)
        fx["draws"] = True
    if overrides:                   # gen-1 tasks only: a run-time level / slowdown (unofficial; see the module text)
        fx["overrides"] = {str(k): str(v) for k, v in overrides.items()}
    fx = seal(fx)
    problems = validate(fx, task)
    if problems:
        raise FixtureError("; ".join(problems))
    return fx


def validate(fx: dict, task=None) -> list[str]:
    """Problems with a Fixture (empty: valid). With the TaskView, also its slots, first choices and dev seeds."""
    bad = []
    if fx.get("schema") != SCHEMA:
        bad.append(f"schema {fx.get('schema')!r} is not {SCHEMA}")
    if not ids.FIXTURE_ID.match(str(fx.get("fixture_id", ""))):
        bad.append(f"fixture_id {fx.get('fixture_id')!r} is not a FixtureId")
    kind, seed = fx.get("kind"), fx.get("seed") or {}
    if kind not in ("official", "adhoc"):
        bad.append(f"kind {kind!r}")
    if kind == "adhoc":
        if fx.get("competition") is not None:
            bad.append("an ad-hoc fixture belongs to no competition")
        if seed.get("kind") != "dev":
            bad.append("an ad-hoc fixture takes a public dev seed only (never the hidden pool)")
        if not str(fx.get("fixture_id", "")).startswith(ids.ADHOC_PREFIX):
            bad.append("an ad-hoc fixture's id starts with ADHOC-")
    if kind == "official":
        if seed.get("kind") != "hidden":
            bad.append("an official fixture binds a hidden seed reference")
        if not fx.get("competition"):
            bad.append("an official fixture names its competition")
    if seed.get("kind") == "hidden" and "value" in seed:
        bad.append("a hidden seed is bound by reference only")
    if seed.get("kind") == "hidden":
        from . import tasks as _tasks  # noqa: PLC0415
        why = _tasks.hidden_ref_problem(str(seed.get("ref") or ""), task)
        if why:
            bad.append(why)
    seats, codes = fx.get("seats") or {}, fx.get("codes") or {}
    if set(codes) != set(seats):
        bad.append("codes must name exactly the fixture's seats")
    for s, c in codes.items():
        if not ids.OPPONENT_CODE.match(str(c)):
            bad.append(f"code {c!r} of seat {s} is not Opponent-<n>")
    by_entrant: dict = {}
    for s, ref in seats.items():
        if by_entrant.setdefault(ref.get("entry"), codes.get(s)) != codes.get(s):
            bad.append(f"entrant {ref.get('entry')} has two codes")
    cont = fx.get("continuity")
    carry = fx.get("carry_in") or {}
    if cont not in ("fresh", "persistent"):
        bad.append(f"continuity {cont!r}")
    if set(carry) != set(seats):
        bad.append("carry_in must name exactly the fixture's seats")
    for s, c in carry.items():
        if cont == "fresh" and c != "none":
            bad.append(f"a fresh fixture carries nothing in (seat {s})")
        if cont == "persistent":
            if not isinstance(c, dict) or not {"line", "position", "of", "snapshot", "from_run"} <= set(c):
                bad.append(f"seat {s}: a persistent carry_in is {{line, position, of, snapshot, from_run}}")
            elif int(c["of"]) < int(c["position"]):
                bad.append(f"seat {s}: position {c['position']} beyond the line's {c['of']} matches")
            elif (c["snapshot"] == "empty") != (c["from_run"] is None):
                bad.append(f"seat {s}: an empty snapshot has no from_run, a snapshot has one")
            elif c["snapshot"] == "empty" and c["position"] != 1:
                bad.append(f"seat {s}: only the first match of a line starts empty")
    if "draws" in fx and not isinstance(fx["draws"], bool):
        bad.append("draws is true or false")
    if fx.get("draws") and task is not None and not getattr(task, "draw_after", None):
        bad.append(f"the fixture allows a draw but Task {getattr(task, 'key', '?')} cannot end in one (its TaskSpec "
                   "declares no scoring.draws: the sport has no draw point)")
    if fx.get("overrides") and not all(isinstance(v, str) for v in fx["overrides"].values()):
        bad.append("overrides are strings (environment values)")
    if kind == "official" and set(fx.get("overrides") or {}) & set(SEED_ENV):
        bad.append("an official fixture's seed comes from its hidden reference only (overrides set "
                   + ", ".join(sorted(set(fx["overrides"]) & set(SEED_ENV))) + ")")
    rr = fx.get("rerun") or {}
    if int(rr.get("max_runs", 0)) < 1:
        bad.append("rerun.max_runs >= 1")
    if not set(rr.get("on_faults") or []) <= set(FAULT_CLASSES):
        bad.append(f"rerun.on_faults outside {FAULT_CLASSES}")
    if fx.get("fixture_digest") and fx["fixture_digest"] != digest_of(fx):
        bad.append("fixture_digest does not match the record (the fixture was changed)")
    if task is not None:
        if (fx.get("task") or {}).get("release") != task.release:
            bad.append(f"task release {(fx.get('task') or {}).get('release')} is not the package's {task.release}")
        if list(seats) != list(task.seats) and set(seats) != set(task.seats):
            bad.append(f"seats {sorted(seats)} must be exactly the task's entrant seats {task.seats}")
        if fx.get("first") not in (task.first_choices or task.side_ids):
            bad.append(f"first {fx.get('first')!r} is not one of {task.first_choices or task.side_ids}")
        if seed.get("kind") == "dev" and int(seed.get("value", -1)) not in task.dev_seeds:
            bad.append(f"dev seed {seed.get('value')} is not one of the task's public dev seeds {task.dev_seeds}")
        if cont and cont not in task.continuity:
            bad.append(f"task {task.key} is {task.continuity[0]} only")
        bad += seating_problems(fx, task)
    return bad


def seating_problems(fx: dict, task) -> list[str]:
    """The seating rules decided 10-21 (fwspec decision 13): a side may be filled by one Entry (one entrant, one
    pseudonym, every seat of the side the same system; any seat resigns for the side); in an official fixture opposing
    sides are never the same Entry and a side never mixes Entries (self-play and mixed sides: ad-hoc fixtures only,
    unofficial); a persistent fixture needs one seat per side (persistent v1; a coach match, one seat commanding all
    of its side's robots, is one seat), unless the Task's side carries one line per seat position (TaskSpec slots
    side persistent_lines per_entrant_seat): then every seat names its own line."""
    bad = []
    seats = fx.get("seats") or {}
    side_of = dict(task.sides or {})
    by_side: dict = {}
    sides_of: dict = {}
    for s, ref in seats.items():
        side = side_of.get(s, s)
        by_side.setdefault(side, []).append(s)
        sides_of.setdefault((ref or {}).get("entry"), set()).add(side)
    if fx.get("continuity") == "persistent":
        multi = {side: ss for side, ss in by_side.items() if len(ss) > 1}
        per_seat = {sd.get("id") for sd in (((getattr(task, "taskspec", None) or {}).get("slots") or {}).get("sides")
                                            or []) if sd.get("persistent_lines") == "per_entrant_seat"}
        if multi and set(multi) <= per_seat:     # a team format: one line per seat position
            ci = fx.get("carry_in") or {}
            lines = [(ci.get(s) or {}).get("line") if isinstance(ci.get(s), dict) else None for s in seats]
            if None in lines or len(set(lines)) != len(lines):
                bad.append(f"task {task.key}: a persistent team fixture carries one line per seat (each seat its own "
                           f"line; got {lines})")
            multi = {}
        if multi:
            bad.append(f"persistent v1 is only for formats with one seat per side: task {task.key} seats "
                       + ", ".join(f"side {k}: {v}" for k, v in sorted(multi.items()))
                       + " (a coach match, one seat commanding all of its side's robots, is one seat; decided 10-21)")
    if fx.get("kind") == "official":
        for e, sides in sides_of.items():
            if len(sides) > 1:
                bad.append(f"Entry {e} sits on sides {sorted(sides)}: opposing sides are never the same Entry in an "
                           "official fixture (self-play is ad hoc only; decided 10-21)")
        for side, ss in by_side.items():
            ents = {(seats[s] or {}).get("entry") for s in ss}
            if len(ents) > 1:
                bad.append(f"side {side} mixes Entries {sorted(str(e) for e in ents)}: a side is filled by one Entry "
                           "in an official fixture (mixed sides are not in the official formats; decided 10-21)")
    return bad


def save(fx: dict, path: Path) -> None:
    canon.write_json(path, fx)


def load(path: Path) -> dict:
    fx = canon.read_json(path)
    if not isinstance(fx, dict):
        raise FixtureError(f"{path}: not a fixture")
    return fx
