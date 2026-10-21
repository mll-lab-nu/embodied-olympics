"""The Competition's explicit policies: one place for every rule the spec draft leaves open (fwspec_decisions_1020.md)
and for the draft's defaults. A competition may override a policy in its frozen definition under
`schedule.params.policy` (the only free-form object of eo-competition/1); an unknown policy or value is an error.

| policy                   | default                    | values                                     | source |
|--------------------------|----------------------------|--------------------------------------------|--------|
| same_entry_multi_seat    | one_side                   | one_side, allow                            | decided 10-21 (fwspec decision 13): one Entry may fill one side (every seat of it: one entrant, one pseudonym); opposing sides are never the same Entry and a side never mixes Entries in an official fixture, whatever the policy; allow (self-play, mixed sides) is for unofficial competitions only |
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
    "same_entry_multi_seat": ("one_side", "allow"),
    "unofficial_fixtures": ("adhoc",),
    "persistent_release": ("require_persistent", "any"),
    "persistent_seeds": ("unique_per_line", "distinct"),
    "persistent_concurrency": ("lines", "one"),
    "persistent_of": ("shrink", "keep"),
    "open_board_new_version": ("new_seed_set_after_period", "replace"),
}


@dataclass(frozen=True)
class Policies:
    same_entry_multi_seat: str = "one_side"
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
        entrant takes. Decided 10-21: one Entry may fill one side; it never sits on two sides of an official fixture
        (self-play is unofficial only: policy allow, in a competition with official false)."""
        if len(set(sides)) < 2:
            return None
        if self.same_entry_multi_seat == "allow" and not official:
            return None
        return (f"{entrant} would sit on {len(set(sides))} sides of one fixture ({sorted(set(sides))}); decided 10-21 "
                "(fwspec decision 13): opposing sides are never the same Entry in an official fixture (self-play is "
                "unofficial only: same_entry_multi_seat=allow in a competition with official false)")

    def mixed_side_problem(self, official: bool, side: str, entrants: list) -> str | None:
        """Why a side may not seat these entrants (None: allowed): a side is one Entry (one entrant, one pseudonym,
        any seat resigns for it); a side that mixes Entries is not in the official formats (decided 10-21)."""
        if len(set(entrants)) < 2:
            return None
        if self.same_entry_multi_seat == "allow" and not official:
            return None
        return (f"side {side} would mix entrants {sorted(set(entrants))}; decided 10-21 (fwspec decision 13): a side "
                "is filled by one Entry, mixed sides are not in the official formats (unofficial only: "
                "same_entry_multi_seat=allow in a competition with official false)")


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
            if k == "same_entry_multi_seat" and v in ("forbid_official", "forbid", "allow_within_side"):
                problems.append(f"policy {k}={v!r} is replaced by the rule decided 10-21 (one Entry fills one side; "
                                "never two sides, never a mixed side in an official fixture): one_side (default), or "
                                "allow for an unofficial competition")
            else:
                problems.append(f"policy {k}={v!r} is not one of {CHOICES[k]}")
            vals[k] = getattr(DEFAULTS, k)
    if vals["same_entry_multi_seat"] == "allow" and competition.get("official"):
        problems.append("policy same_entry_multi_seat=allow is for unofficial competitions only (decided 10-21: "
                        "opposing sides are never the same Entry, and a side never mixes Entries, in an official "
                        "fixture)")
        vals["same_entry_multi_seat"] = DEFAULTS.same_entry_multi_seat
    return Policies(**vals), problems
