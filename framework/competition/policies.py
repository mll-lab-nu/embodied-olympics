"""The Competition's explicit policies: one place for every rule the spec draft leaves open (fwspec_decisions_1020.md)
and for the draft's defaults. A competition may override a policy in its frozen definition under
`schedule.params.policy` (the only free-form object of eo-competition/1); an unknown policy or value is an error.

| policy                   | default                    | values                                     | source |
|--------------------------|----------------------------|--------------------------------------------|--------|
| same_entry_multi_seat    | forbid_official            | forbid_official, forbid, allow_within_side, allow | decision 13 (b), recommendation A: an official fixture never seats one Entry twice; ad-hoc may |
| unofficial_fixtures      | adhoc                      | adhoc                                      | a competition with official: false makes ad-hoc fixtures (public dev seeds, competition null, ADHOC- ids, labels.competition); the draft has no fixture kind for it |
| persistent_release       | require_persistent         | require_persistent, any                    | decision 6 (A): a persistent competition plays a persistent Task release, a fresh one a fresh release |
| persistent_seeds         | unique_per_line            | unique_per_line, distinct                  | decision 10 (A): no hidden seed twice in a line (so no seat swap on one seed); distinct: every fixture a new seed |
| persistent_concurrency   | lines                      | lines, one                                 | decision 11 (A): a line is serial (its next fixture exists only after the previous one has a result); lines: disjoint lines may overlap up to schedule.concurrency; one: one fixture at a time |
| persistent_of            | shrink                     | shrink, keep                               | carry_in.of after a no_result fixture (which takes no position): shrink counts only the line's remaining fixtures |
| open_board_new_version   | new_seed_set_after_period  | new_seed_set_after_period, replace         | admission.new_version (config A); decision 12 (A): a new version re-enters only with the next seed group |

Invariants that are not policies (schema constants, enforced as such): a line starts empty; only a valid verdict
advances a snapshot (a void Run's candidate is recorded as committed false and its rerun starts from the same carry-in);
no hidden seed twice in a line; one seat per line in a fixture; no compute between fixtures; a no_result fixture keeps
both lines at their last commit and retires its seed for both; the snapshot is taken after the seat has stopped.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

CHOICES = {
    "same_entry_multi_seat": ("forbid_official", "forbid", "allow_within_side", "allow"),
    "unofficial_fixtures": ("adhoc",),
    "persistent_release": ("require_persistent", "any"),
    "persistent_seeds": ("unique_per_line", "distinct"),
    "persistent_concurrency": ("lines", "one"),
    "persistent_of": ("shrink", "keep"),
    "open_board_new_version": ("new_seed_set_after_period", "replace"),
}


@dataclass(frozen=True)
class Policies:
    same_entry_multi_seat: str = "forbid_official"
    unofficial_fixtures: str = "adhoc"
    persistent_release: str = "require_persistent"
    persistent_seeds: str = "unique_per_line"
    persistent_concurrency: str = "lines"
    persistent_of: str = "shrink"
    open_board_new_version: str = "new_seed_set_after_period"

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def seat_sharing_problem(self, official: bool, entrant: str, sides: list) -> str | None:
        """Why one entrant may not take these seats of a fixture (None: allowed). `sides` is the side of each seat the
        entrant takes."""
        if len(sides) < 2:
            return None
        p = self.same_entry_multi_seat
        if p == "allow" or (p == "forbid_official" and not official):
            return None
        if p == "allow_within_side" and len(set(sides)) == 1:
            return None
        return (f"{entrant} would take {len(sides)} seats of one fixture (sides {sorted(set(sides))}); policy "
                f"same_entry_multi_seat={p} refuses it (decision 13 (b): an official fixture never seats one Entry "
                "twice)")


DEFAULTS = Policies()


def resolve(competition: dict) -> tuple[Policies, list[str]]:
    """The competition's policies (defaults, the admission rules it states, its overrides) and the problems found."""
    problems = []
    vals = DEFAULTS.as_dict()
    adm = competition.get("admission") or {}
    if adm.get("new_version"):
        vals["open_board_new_version"] = adm["new_version"]
    over = ((competition.get("schedule") or {}).get("params") or {}).get("policy") or {}
    if not isinstance(over, dict):
        problems.append("schedule.params.policy must be a mapping of policy -> value")
        over = {}
    for k, v in over.items():
        if k not in CHOICES:
            problems.append(f"unknown policy {k!r} (known: {', '.join(sorted(CHOICES))})")
            continue
        vals[k] = v
    for k, v in vals.items():
        if v not in CHOICES[k]:
            problems.append(f"policy {k}={v!r} is not one of {CHOICES[k]}")
            vals[k] = getattr(DEFAULTS, k)
    return Policies(**vals), problems
