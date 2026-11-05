"""Persistent lines (fwspec competition.schema.yaml continuity.persistent): the Competition's
policy over the Runner's snapshot mechanism.

Each entrant has one line. A line starts empty. A fixture of a persistent competition is made only after the previous
fixture of every line it continues has its result, so its carry_in is always a concrete snapshot: the carry-out of
the line's last committed (valid) Run, or `empty` at position 1. After a Run is judged, every seat's line records a
commit: a valid Run's carry-out is committed and becomes the line's next carry-in; a void Run's candidate is recorded
with committed false and dropped, and the Runner's rerun of the same Fixture starts from the same carry-in (the void
run and its rerun share a position). A fixture whose reruns are used up (no_result) takes no position: both lines
stay at their last commit and its seed is retired for both. Seeds never repeat within a line (the strategy assigns
them). Lines are serial by construction; disjoint lines may overlap up to schedule.concurrency (policy
persistent_concurrency).

The fresh control (its preparation time equals the persistent line's cumulative
preparation time) is a separate competition listed in
continuity.control with a role; cumulative_prep() gives the preparation it must have, check_controls() the rules.
"""
from __future__ import annotations

from .schedule import line_name


class CarryError(ValueError):
    pass


class CarryIncomplete(CarryError):
    """A valid Run whose carry-out was not collected (the Run's carry.<seat>.out_failed: the backend kept its remote
    run directory): nothing of it is recorded and its lines do not go on until `eo collect RUN` has taken it."""


def incomplete_carry(attempt) -> list[str]:
    """The seats of a valid Run whose carry-out is still to be collected, as messages (empty: complete)."""
    if not attempt.valid:
        return []              # a void Run never advances: its rerun starts from the same carry-in
    return [f"{attempt.run_id} seat {s}: carry-out not collected ({c['out_failed']}); collect it with "
            f"`eo collect {attempt.run_id}`, then advance"
            for s, c in sorted((attempt.carry or {}).items()) if (c or {}).get("out_failed")]


def lines_of(state, row) -> dict:
    """seat -> line of a ledger row (persistent rows name them; default: the entrant's line)."""
    return {seat: row.lines.get(seat) or line_name(e) for seat, e in row.seats.items()}


def planned_count(state, line: str, policy_of: str, position: int) -> int:
    """carry_in.of: the line's planned fixtures (less its no_result fixtures when the policy shrinks)."""
    rows = [r for r in state.rows.values() if line in r.lines.values()]
    n = len(rows)
    if policy_of == "shrink":
        n -= sum(1 for r in rows if r.status == "no_result")
    return max(n, position)


def can_make(state, row) -> bool:
    """A planned row may become a Fixture: every fixture it waits for has its result."""
    return row.status == "planned" and all(state.rows[d].terminal for d in row.depends_on)


def carry_in(comp, state, row) -> dict:
    """Each seat's carry_in of a fixture about to be made ({seat: "none"} in a fresh competition)."""
    if comp.mode != "persistent":
        return {seat: "none" for seat in row.seats}
    out = {}
    for seat, line in lines_of(state, row).items():
        ln = state.lines.get(line)
        pos = ln.position if ln else 1
        snap = ln.snapshot if ln else "empty"
        frm = ln.from_run if ln else None
        out[seat] = {"line": line, "position": pos, "of": planned_count(state, line, comp.policies.persistent_of, pos),
                     "snapshot": snap, "from_run": frm if snap != "empty" else None}
    return out


def commits_for(comp, state, row, fixture: dict, attempt) -> list[dict]:
    """The commit events of one judged Run of a persistent fixture: committed exactly when the Verdict is valid. The
    Run must have loaded the fixture's carry_in (the Runner records it); a valid Run whose carry-out is not carried
    (over the persistent disk's soft cap: disk.over_cap not_carried, Run carry.<seat>.carried false; or no snapshot)
    carries its carry-in forward unchanged, and the commit says why."""
    out = []
    seed_ref = row.seed.get("ref") if row.seed.get("kind") == "hidden" else None
    for seat, line in lines_of(state, row).items():
        ci = (fixture.get("carry_in") or {}).get(seat)
        want_in = ci.get("snapshot") if isinstance(ci, dict) else None
        got = (attempt.carry or {}).get(seat) or {}
        if got.get("in") not in (None, want_in):
            raise CarryError(f"{attempt.run_id} seat {seat}: the Run loaded {got.get('in')}, the fixture carries in "
                             f"{want_in}")
        ln = state.lines.get(line)
        cur = ln.snapshot if ln else "empty"
        if want_in is not None and want_in != cur:
            raise CarryError(f"{attempt.run_id} seat {seat}: the fixture carries in {want_in} but line {line} is at "
                             f"{cur}")
        out_snap = got.get("out_candidate")
        committed = bool(attempt.valid)
        note = None
        if committed and got.get("carried") is False:          # decided 10-21: the soft cap, never truncated
            note = (f"over the persistent disk's cap ({got.get('disk_bytes')} bytes; snapshot {out_snap} taken, not "
                    "carried): the line continues from its last commit")
            out_snap = cur
        elif committed and got.get("out_failed"):        # never "continue from the last commit" for this
            raise CarryIncomplete(f"{attempt.run_id} seat {seat}: carry-out not collected ({got['out_failed']})")
        elif committed and not out_snap:
            out_snap = cur
            note = "no carry-out snapshot: the line continues from its last commit"
        ev = {"line": line, "entrant": row.seats[seat], "position": ln.position if ln else 1,
              "fixture_id": row.fixture_id, "run_id": attempt.run_id, "carry_in": cur, "carry_out": out_snap,
              "committed": committed, "seed_ref": seed_ref}
        if note:
            ev["note"] = note
        out.append(ev)
    return out


def cumulative_prep(comp, state, task) -> dict:
    """{line: seconds}: the preparation each line accumulates over its planned fixtures (prepare_s per fixture). The
    control is designed from the plan, before any result, so a later no_result does not change it."""
    if task is None or task.prepare_s is None:
        return {}
    out: dict = {}
    for r in state.rows.values():
        for line in lines_of(state, r).values():
            out[line] = out.get(line, 0.0) + float(task.prepare_s)
    return out


def control_requirements(comp, state, task) -> dict:
    """What each control role must look like for this persistent competition."""
    cum = cumulative_prep(comp, state, task)
    vals = sorted(set(cum.values()))
    return {
        "same_prep": {"continuity": "fresh", "prepare_s": task.prepare_s if task else None,
                      "note": "the fresh release of the same task, every fixture with the usual preparation"},
        "cumulative_prep": {"continuity": "fresh", "prepare_s": vals[0] if len(vals) == 1 else vals,
                            "note": "a fresh release whose prepare_s equals the persistent line's cumulative "
                                    "preparation (another Task release: prepare_s and wall_cap_s differ)"},
        "artifact_only": {"continuity": "persistent", "carry": ["workspace"],
                          "note": "a persistent competition that carries the workspace only (work, not memory)"},
        "lines": cum,
    }


def check_controls(comp, state, task, controls: dict) -> list[str]:
    """Problems of the control competitions (id -> (Competition, TaskInfo of its task)) the definition lists."""
    req = control_requirements(comp, state, task)
    bad = []
    mine = {e["entrant"]: e["entry"] for e in comp.entrants}
    for c in comp.control:
        got = controls.get(c["competition"])
        if got is None:
            continue
        other, otask = got
        role = c["role"]
        if {e["entrant"]: e["entry"] for e in other.entrants} != mine:
            bad.append(f"control {other.id}: other entrants or Entries than {comp.id}")
        if role in ("same_prep", "cumulative_prep"):
            if other.mode != "fresh":
                bad.append(f"control {other.id} ({role}) must be fresh")
            want = req[role]["prepare_s"]
            have = otask.prepare_s if otask else None
            if have is not None and want is not None and not isinstance(want, list) and float(have) != float(want):
                bad.append(f"control {other.id} ({role}): prepare_s {have} but the role needs {want}")
            if isinstance(want, list):
                bad.append(f"control {other.id} ({role}): the lines' cumulative preparation differs {want}")
            if otask is not None and task is not None and otask.release == task.release:
                bad.append(f"control {other.id} plays the persistent release itself")
        if role == "artifact_only":
            p = other.persistent or {}
            if other.mode != "persistent" or p.get("carry") != ["workspace"]:
                bad.append(f"control {other.id} (artifact_only) must be persistent with carry [workspace]")
    return bad


def control_definition(comp, state, task, *, role: str, competition_id: str, task_ref: dict,
                       equivalence_class: str | None = None, control_task=None, seeds=None) -> dict:
    """A control competition's eo-competition/1 record (to review, then freeze): the same entrants, aliasing rule
    and rerun rule, a fresh round robin (or for artifact_only a persistent copy carrying the workspace only).
    `control_task` (the TaskInfo of task_ref, when known) gives the equivalence class."""
    equivalence_class = equivalence_class or getattr(control_task, "equivalence_class", None)
    rec = {"schema": "eo-competition/1", "competition_id": competition_id,
           "title": f"{comp.rec.get('title', comp.id)} — control ({role})", "season": comp.season,
           "official": comp.official,
           "tasks": [{"ref": dict(task_ref), "equivalence_class": equivalence_class or task_ref["key"]}],
           "entrants": [dict(e) for e in comp.entrants], "aliasing": dict(comp.aliasing),
           "rerun": comp.rerun, "aggregate": dict(comp.aggregate),
           "entry_policy": dict(comp.rec.get("entry_policy") or {}), "backends": dict(comp.rec.get("backends") or {})}
    if role == "artifact_only":
        p = dict(comp.persistent or {})
        p["carry"] = ["workspace"]
        rec["continuity"] = {"mode": "persistent", "persistent": p}
        rec["schedule"] = dict(comp.schedule)
    else:
        rec["continuity"] = {"mode": "fresh"}
        params = {"pairs": "all", "seat_orders": "both", "first": comp.params.get("first") or (task.first_default
                                                                                              if task else "A")}
        params["seeds"] = seeds if seeds is not None else sorted(
            {r.seed["ref"] for r in state.rows.values() if r.seed.get("kind") == "hidden"},
            key=lambda x: int(x.rsplit("/", 1)[-1]))[:3]
        rec["schedule"] = {"strategy": "round_robin@1", "params": params,
                           "concurrency": int(comp.schedule.get("concurrency") or 1)}
    return rec
