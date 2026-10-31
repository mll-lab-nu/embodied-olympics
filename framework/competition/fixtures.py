"""Turning a planned ledger row into a sealed Fixture (eo-fixture/1; fw_pattern_1020.md §3.2 场次合同).

The Fixture binds the Task release, the Entry of every entrant seat (exactly the Task's entrant seats; platform
sides are the Task's and never filled), each seat's anonymous code (the entrant's code in this competition), the seed
binding, the first-moving side, the continuity and each seat's carry-in, and the Runner's rerun rule. Once made it
never changes: fixture_digest = sha256(JCS(record without fixture_digest)); a rerun is a new Run of the same Fixture.

An official competition makes `official` fixtures (hidden seeds by reference). A competition with official: false
makes `adhoc` fixtures (policy unofficial_fixtures): public dev seeds only, `competition` null as the schema requires
for ad-hoc fixtures, the id prefixed ADHOC-, and the competition named in labels.competition.
"""
from __future__ import annotations

from . import canon

SCHEMA = "eo-fixture/1"


class FixtureError(ValueError):
    pass


def build(comp, task, row, *, entries: dict, codes: dict, carry_in: dict, created_at: str, created_by: str) -> dict:
    """The sealed Fixture of a ledger row. `entries`: entrant -> EntryRef; `codes`: entrant -> Opponent-<n>."""
    official = comp.official
    labels = dict(row.labels)
    if not official:
        labels["competition"] = comp.id
    fx = {"schema": SCHEMA,
          "fixture_id": row.fixture_id,
          "kind": "official" if official else "adhoc",
          "competition": comp.id if official else None,
          "task": dict(comp.task_ref(row.task)),
          "seats": {seat: dict(entries[e]) for seat, e in row.seats.items()},
          "codes": {seat: codes[e] for seat, e in row.seats.items()},
          "seed": dict(row.seed),
          "first": row.first,
          "continuity": comp.mode,
          "carry_in": carry_in,
          "rerun": comp.rerun,
          "labels": labels,
          "created": {"by": created_by, "at": created_at}}
    if row.depends_on:
        fx["depends_on"] = list(row.depends_on)
    if getattr(row, "draws", False):          # core 0.5.2: the strategy's choice (a round-robin fixture)
        fx["draws"] = True
    fx["fixture_digest"] = canon.digest(fx)
    bad = problems(fx, task)
    if bad:
        raise FixtureError(f"{row.fixture_id}: " + "; ".join(bad))
    return fx


def problems(fx: dict, task=None) -> list[str]:
    """What is wrong with a Fixture (against its Task when known)."""
    bad = []
    if fx.get("fixture_digest") != canon.digest(canon.without(fx, "fixture_digest")):
        bad.append("fixture_digest does not match the record")
    kind, seed = fx.get("kind"), fx.get("seed") or {}
    if kind == "official" and (seed.get("kind") != "hidden" or not fx.get("competition")):
        bad.append("an official fixture names its competition and binds a hidden seed by reference")
    if kind == "adhoc" and (seed.get("kind") != "dev" or fx.get("competition") is not None
                            or not str(fx.get("fixture_id", "")).startswith("ADHOC-")):
        bad.append("an ad-hoc fixture has a public dev seed, no competition and an ADHOC- id")
    seats, codes, carry = fx.get("seats") or {}, fx.get("codes") or {}, fx.get("carry_in") or {}
    if set(codes) != set(seats) or set(carry) != set(seats):
        bad.append("codes and carry_in name exactly the fixture's seats")
    by_entry: dict = {}
    for seat, ref in seats.items():
        if by_entry.setdefault(ref["entry"], codes.get(seat)) != codes.get(seat):
            bad.append(f"{ref['entry']} has two codes")
    if len(set(codes.values())) != len(set(by_entry)):
        bad.append("two entries share a code")
    for seat, c in carry.items():
        if (fx.get("continuity") == "fresh") != (c == "none"):
            bad.append(f"carry_in.{seat} {c!r} does not fit continuity {fx.get('continuity')}")
        if isinstance(c, dict) and int(c.get("of", 0)) < int(c.get("position", 1)):
            bad.append(f"carry_in.{seat}: position {c.get('position')} beyond of {c.get('of')}")
    if task is not None:
        if set(seats) != set(task.seats):
            bad.append(f"seats {sorted(seats)} are not the task's entrant seats {sorted(task.seats)}")
        if fx.get("first") not in (task.first_choices or task.side_ids):
            bad.append(f"first {fx.get('first')!r} is not one of {task.first_choices}")
        if (fx.get("task") or {}).get("release") != task.release:
            bad.append("the task release is not the catalog's")
        if fx.get("draws") and not task.draw_after:
            bad.append(f"the fixture allows a draw but Task {task.key} cannot end in one (no scoring.draws)")
        if task.continuity and fx.get("continuity") != task.continuity:
            bad.append(f"continuity {fx.get('continuity')} but the release is the {task.continuity} variant")
    return bad
