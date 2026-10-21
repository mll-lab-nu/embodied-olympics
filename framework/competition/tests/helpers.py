"""Builders shared by the Competition tests: the dry run's demo catalog and competitions, a fixed clock, minimal
Verdicts and Runner reports."""
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from framework.competition import canon, dryrun, model, records  # noqa: E402
from framework.competition.driver import Driver  # noqa: E402
from framework.competition.runner_port import Attempt, FixtureReport  # noqa: E402

SPEC_EXAMPLES = REPO / "framework" / "competition" / "fwspec" / "examples"


def have_schema_tools() -> bool:
    try:
        import jsonschema  # noqa: F401
        import yaml  # noqa: F401
    except ImportError:
        return False
    return True


def demo():
    """(tasks, entries, catalog, competitions) of the dry run."""
    tasks, entries = dryrun.demo_tasks(), dryrun.demo_entries()
    recs = [r for t in tasks.values() for r in t] + list(entries.values())
    cat = model.RecordCatalog(records.RecordSet(recs), source="test")
    return tasks, entries, cat, dryrun.demo_competitions(tasks, entries)


def comp(rec: dict, **changes) -> model.Competition:
    """A Competition from a definition with top-level or dotted-path changes (a.b.c=value)."""
    rec = copy.deepcopy(rec)
    for path, v in changes.items():
        cur = rec
        parts = path.split("__")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        if v is None and parts[-1] in cur:
            del cur[parts[-1]]
        elif v is not None:
            cur[parts[-1]] = v
    return model.Competition(rec, source="test")


def driver(tmp, comp_: model.Competition, catalog, *, start="2026-10-27T08:00:00Z") -> Driver:
    return Driver.create(comp_, Path(tmp) / comp_.id, catalog, clock=dryrun.Clock(start, 60),
                         alias_rng=random.Random(f"test|{comp_.id}"))


def verdict(fixture: dict, task, run_n: int = 1, *, winner: str | None = None, scores: dict | None = None,
            ranks: dict | None = None, valid: bool = True, fault=("platform", "world_lag"), invalid_sides=()) -> dict:
    """A minimal eo-verdict/1-shaped record for `fixture` (sides from the task's slots)."""
    fid = fixture["fixture_id"]
    side_entries: dict = {}
    for seat, ref in fixture["seats"].items():
        side_entries.setdefault(task.seat_side[seat], {})[seat] = ref["entry"]
    ids = task.side_ids
    if ranks is None:
        order = ([winner] if winner else []) + [s for s in ids if s != winner]
        ranks = {s: i + 1 for i, s in enumerate(order)}
    scores = scores or {s: float(len(ids) - ranks[s]) for s in ids}
    sides = {}
    for s in task.sides:
        ok = valid and s.id not in invalid_sides
        row = {"kind": s.kind, "status": "finished" if ok else "void", "exit": None,
               "score": scores.get(s.id) if ok else None, "rank": ranks.get(s.id) if ok else None,
               "metrics": {"unit_share": 0.5} if ok else {}, "valid": ok}
        if s.kind == "entrant":
            row["entries"] = side_entries[s.id]
        sides[s.id] = row
    firsts = [s for s, r in ranks.items() if r == 1]
    return {"schema": "eo-verdict/1", "fixture_id": fid, "run_id": f"{fid}/run-{run_n}",
            "task_release": fixture["task"]["release"], "valid": valid,
            "official": {"eligible": valid, "blockers": [] if valid else ["invalid"]},
            "termination": "completed" if valid else "platform_fault", "sides": sides,
            "winner": (firsts[0] if len(firsts) == 1 else None) if valid else None,
            "ranking": sorted(ranks, key=lambda s: ranks[s]) if valid else [],
            "faults": [] if valid else [{"class": fault[0], "code": fault[1], "scope": "match",
                                         "effect": "void_match", "evidence": ["platform_events"]}],
            "checks": {}, "diagnostics": {},
            "rerun": {"recommended": not valid, "reason": None if valid else f"{fault[0]}: {fault[1]}"},
            "evidence_digest": canon.digest({"fid": fid, "n": run_n}),
            "judge": {"name": "test", "version": "0", "rules": "sha256:00000000", "digest": "sha256:00000000",
                      "offline": True}, "meta": {}}


def attempt(fixture: dict, task, n: int, *, valid=True, rerun="none", winner=None, ranks=None, out=None,
            **kw) -> Attempt:
    """One judged attempt; persistent fixtures carry out `out` (seat -> digest, default derived) on every seat."""
    persistent = fixture["continuity"] == "persistent"
    carry = {}
    for seat in fixture["seats"]:
        ci = fixture["carry_in"][seat]
        carry[seat] = {"in": "none" if ci == "none" else ci["snapshot"],
                       "out_candidate": ((out or {}).get(seat) or canon.digest({"snap": fixture["fixture_id"],
                                                                                "n": n, "seat": seat}))
                       if persistent else None}
    v = verdict(fixture, task, n, winner=winner, ranks=ranks, valid=valid, **kw)
    return Attempt(f"{fixture['fixture_id']}/run-{n}", n, "judged", valid, rerun,
                   f"{fixture['fixture_id']}/run-{n + 1}" if rerun == "scheduled" else None, v, carry)


def report(fixture_id: str, *attempts) -> FixtureReport:
    return FixtureReport(fixture_id, list(attempts))
