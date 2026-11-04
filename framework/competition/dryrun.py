"""A dry run of the Competition layer with no model and no simulator: stand-in reference players, demo Task releases,
and a SimulatedRunner that plays each Fixture by a fixed strength model and writes the records a real Run would
leave (eo-run/1, eo-evidence/1, eo-world-report/1, eo-verdict/1), including injected void runs, reruns of the same
fixture, reruns used up, and persistent carry-out snapshots. Everything is deterministic: a fixture's outcome is
drawn from sha256(fixture_digest | attempt).

The stand-ins are declared kind `agent` with model null and harness `reference-player`: the draft allows built-in
players only in ad-hoc fixtures and has no fixture kind for an unofficial competition, so an official dry run needs
entrants of kind agent (see the IMPL-COMP handoff, differences from the draft).

    python3 -m framework.competition.dryrun OUT_DIR [--check]     # the whole scenario, exported (and checked)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import canon, model
from .runner_port import Attempt, FixtureReport

STRENGTH_OF_LEVEL = {"L1": 0.6, "L2": 1.5, "L3": 3.0, "L4": 5.0}


class Clock:
    """Deterministic UTC timestamps: start, then one step per call."""

    def __init__(self, start: str = "2026-10-27T08:00:00Z", step_s: int = 60):
        self.t = datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        self.step = timedelta(seconds=step_s)

    def __call__(self) -> str:
        out = self.t.strftime("%Y-%m-%dT%H:%M:%SZ")
        self.t += self.step
        return out


def _fake(*parts) -> str:
    return canon.digest({"dryrun": [str(p) for p in parts]})


# ------------------------------------------------------------------ stand-in entries and demo tasks
def stand_in_entry(name: str, strength: float, version: int = 1) -> dict:
    rec = {"schema": "eo-entry/1", "entry_id": f"{name}@v{version}", "entrant": name, "version": version,
           "kind": "agent", "display_name": f"Dry-run stand-in {name} (reference player program, no model)",
           "model": None,
           "harness": {"name": "reference-player", "version": "0.1.0",
                       "adapter": {"ref": "dryrun/reference-player@1", "digest": _fake("adapter", "reference-player")},
                       "args": {"strength": strength}, "disabled_tools": [], "shell_markers": ["reference-player"]},
           "credentials": {"refs": [], "scope": "seat"},
           "budget": {"enforcement": "record_only", "max_usd": None, "max_output_tokens": None},
           "launch": {"long_running": True, "session_open": "before_harness",
                      "persistent_start": "new_session_with_memory"},
           "persistence": {"snapshot_include": ["/app/output", "$HOME"], "snapshot_exclude": []}}
    rec["entry_digest"] = canon.digest(rec)
    return rec


def _side(sid: str, robot: str, *, platform: dict | None = None) -> dict:
    if platform:
        return {"id": sid, "kind": "platform", "robots": [robot], "controller": platform}
    return {"id": sid, "kind": "entrant", "robots": [robot], "seats": [{"id": sid, "robots": [robot]}],
            "team_channel": False}


def demo_taskspec(key: str, *, sides: list, first: list, cell: str, continuity: str = "fresh",
                  result: str = "winner", points=None, prepare_s: float = 1800.0, units: int = 12,
                  track: str = "engineer", fmt: str = "duel") -> dict:
    robots = [{"id": r, "body": "demo_arm", "label": f"robot {r}"} for s in sides for r in s["robots"]]
    slow, dt, unit_sim, window, lead = 10, 0.01, 25, 300, 0.2
    max_sim = units * unit_sim
    bound = round(prepare_s + lead + units * window + max_sim * slow, 1)
    return {
        "schema": "eo-taskspec/1", "task_key": key, "title": f"Demo · {key}", "sport": "demo", "world": {"params": {}},
        "track": track, "action_layer": "joint" if track == "engineer" else "skill", "format": fmt,
        "protocol": "realtime", "seat_protocol": "eo-seat/1", "continuity": continuity,
        "slots": {"robots": robots, "sides": sides, "first": {"choices": first, "meaning": "the side that starts"}},
        "timing": {"control_dt_s": dt, "slowdown": slow, "period_s": round(dt * slow, 9),
                   "start_barrier": {"t0_wait_s": 600, "lead_s": lead}, "prepare_s": prepare_s,
                   "wall_cap_s": float(int(bound) + 1200), "grace_s": 300, "clock_s": None},
        "termination": {"rule": {"ref": "demo/units@1", "params": {"units": units},
                                 "text": f"At most {units} scoring units; the side ahead after the last unit wins."},
                        "max_units": units, "max_unit_sim_s": unit_sim, "max_sim_s": max_sim, "wall_bound_s": bound},
        "action": {"layer_delay_steps": 0, "in_flight_per_robot": 1, "limits": "derived",
                   "batch": True, "safe_action": {"on_silence": "hold_last", "on_exit": "park",
                                                  "text": "Without a new command the robot holds its last target."}},
        "sensors": {"renderer": "mujoco-players",
                    "cameras": [{"id": "front", "rate_hz": 25, "width": 320, "height": 240, "latency_steps": 2}],
                    "state": {"fields_ref": "default", "latency_steps": 0}, "reply_views": {"enabled": False}},
        "seat_resources": {"cpus": 2, "memory": "4GiB", "gpus": 0, "disk": "20GiB", "pids": 2048,
                           "pool": "shared_per_seat", "network": {"install": "egress", "play": "world_and_gateway_only"}},
        "practice": {"access": "throughout", "package": "open",
                     "sandbox": {"in_seat": True, "resettable_host": True, "truth": True},
                     "sidecar": {"opponents": ["none", "self"], "max_worlds": 2, "realtime_rehearsal": True}},
        "tools": {"tier": "baseline"},
        "review": {"after": "unit", "window_s": window, "on_timeout": "auto_resume", "early_resume": "all_due_ready",
                   "submitter": "any_seat_process", "why_max_chars": 2000, "plan_max_chars": 2000,
                   "diagnostics": ["missing", "empty", "template"]},
        "integrity": {"tolerance": {"world_lag_p99_s": 0.5, "world_lag_max_s": 2.0, "late_step_p99_s": 0.05,
                                    "render_miss_fraction": 0.01, "render_miss_floor": 2,
                                    "plan_miss_fraction": 0.01, "plan_miss_floor": 2,
                                    "model_access_lost": {"min_s": 120, "match_fraction": 0.05}},
                      "on_exceed": "platform_fault", "abort": "at_breach"},
        "validity": {"unit": "match", "separable_results": False, "separable_test_ref": None,
                     "faults": {"agent": "decide", "plugin": "void", "platform": "void", "external": "void",
                                "undetermined": "void"}},
        "scoring": {"result": result, "hook": "judge", "points": points,
                    "continuous": {"name": "unit_share", "range": [0, 1]}},
        "seeds": {"cell": cell, "official_pool": "seed_pool", "dev": [1, 2, 3]},
    }


def demo_release(ts: dict, *, cls: str | None = None, pool: int = 20) -> tuple[dict, dict]:
    """(lock, release) of a demo TaskSpec, digests computed by the release rule (task-release.schema.yaml)."""
    key = ts["task_key"]
    art = lambda name, inn=None: {"ref": f"demo-{name}@1", "digest": _fake("artifact", name),  # noqa: E731
                                   **({"in": inn} if inn else {})}
    lock = {"schema": "eo-task-lock/1", "task_key": key,
            "taskspec": {"path": "taskspec.json", "digest": canon.digest(ts)},
            "instruction": {"path": "instruction.md", "digest": _fake("instruction", key)},
            "artifacts": {"official_runtime": {"ref": "registry.example/eo-official-demo",
                                               "digest": _fake("image", "official")},
                          "seat_runtime": {"ref": "registry.example/eo-seat-demo", "digest": _fake("image", "seat")},
                          "host_runtime": art("host", "official_runtime"), "world_plugin": art("world", "official_runtime"),
                          "world_decl": art("decl", "official_runtime"), "robot_assets": art("robots"),
                          "judge": art("judge", "official_runtime"), "practice": art("practice", "seat_runtime"),
                          "renderer": art("renderer", "official_runtime"), "rules": art("rules", "seat_runtime")},
            "private": {"seed_pool": {"ref": "private://demo/seeds-v1", "digest": _fake("pool", key),
                                      "commitment": {"scheme": "sha256(sport|seed|salt)", "cell": ts["seeds"]["cell"],
                                                     "count": pool, "published": _fake("commit", ts["seeds"]["cell"])}}},
            "compat": {"world_interface": "eo-world/1", "seat_protocol": "eo-seat/1", "snapshot_format": "eo-snapshot/1"},
            "provenance": {"resolver": "dryrun", "resolved_at": "2026-10-26T08:00:00Z"}}
    pre = {"taskspec": canon.digest(ts), "instruction": lock["instruction"]["digest"],
           "lock": canon.digest(canon.without(lock, "provenance"))}
    rel = {"schema": "eo-task-release/1", "task_key": key, "release": canon.digest({"schema": "eo-task-release/1", **pre}),
           "preimage": pre, "status": "frozen", "frozen_at": "2026-10-26T09:00:00Z", "supersedes": None,
           "equivalence": {"class": cls or f"{key}/eq1", "certified_against": [], "golden": {"cases": 4, "identical": 4},
                           "conformance": {"suite": "eo-conformance@1", "result": "pass"}}}
    return lock, rel


def _level(level: str) -> dict:
    return {"ref": f"opponent_{level.lower()}", "kind": "scripted", "level": level,
            "category": f"a scripted player built into the world (level {level})",
            "params": {"strength": STRENGTH_OF_LEVEL.get(level, 1.0)}}


def demo_tasks() -> dict:
    """key -> (taskspec, lock, release) of the demo Tasks: a two-seat duel (fresh, persistent, and a fresh release
    with the persistent lines' cumulative preparation), a field of six entrant sides plus two scripted cars the Task
    declares, and one entrant against platform levels L1 and L2."""
    duel = [_side("A", "r1"), _side("B", "r2")]
    out = {}
    specs = [
        demo_taskspec("duel-demo-engineer", sides=duel, first=["A", "B"], cell="duel-demo"),
        demo_taskspec("duel-demo-engineer-persistent", sides=duel, first=["A", "B"], cell="duel-demo",
                      continuity="persistent"),
        demo_taskspec("duel-demo-engineer-prep14400", sides=duel, first=["A", "B"], cell="duel-demo",
                      prepare_s=14400.0),
        demo_taskspec("field-demo-engineer", fmt="multi", result="ranking", points=[25, 18, 15, 12, 10, 8, 6, 4],
                      sides=[_side(s, f"r{i}") for i, s in enumerate("ABCDEF", 1)]
                      + [_side("S1", "r7", platform=_level("L1")), _side("S2", "r8", platform=_level("L2"))],
                      first=list("ABCDEF"), cell="field-demo", units=6),
        demo_taskspec("solo-demo-athlete-l1", fmt="single", track="athlete",
                      sides=[_side("A", "r1"), _side("B", "r2", platform=_level("L1"))], first=["A"],
                      cell="solo-l1"),
        demo_taskspec("solo-demo-athlete-l2", fmt="single", track="athlete",
                      sides=[_side("A", "r1"), _side("B", "r2", platform=_level("L2"))], first=["A"],
                      cell="solo-l2"),
        demo_taskspec("trial-demo-engineer-persistent", fmt="trial", result="score", sides=[_side("A", "r1")],
                      first=["A"], cell="trial-demo", continuity="persistent"),
    ]
    for ts in specs:
        lock, rel = demo_release(ts)
        out[ts["task_key"]] = (ts, lock, rel)
    return out


STAND_INS = {"alpha": 2.4, "beta": 1.4, "gamma": 1.0, "delta": 0.7, "epsilon": 0.5, "zeta": 0.35}


def demo_entries() -> dict:
    return {n: stand_in_entry(n, s) for n, s in STAND_INS.items()}


def _ref(tasks, key) -> dict:
    return {"key": key, "release": tasks[key][2]["release"]}


def _tref(tasks, key) -> dict:
    return {"ref": _ref(tasks, key), "equivalence_class": tasks[key][2]["equivalence"]["class"]}


def _entrants(entries, names) -> list:
    return [{"entrant": n, "entry": {"entry": entries[n]["entry_id"], "entry_digest": entries[n]["entry_digest"]}}
            for n in names]


def demo_competitions(tasks: dict, entries: dict) -> dict:
    """id -> eo-competition/1: the five formats, all official (hidden seeds by reference, frozen releases)."""
    common = {"schema": "eo-competition/1", "official": True,
              "aliasing": {"prefix": "Opponent", "draw": "random_without_replacement", "stable_within": "competition",
                           "reveal": "after_competition"},
              "rerun": {"max_runs": 3, "on_faults": ["plugin", "platform", "external", "undetermined"]},
              "entry_policy": {"budget_cap_usd": None}, "backends": {"certified_only": True, "allowed": ["dryrun"]}}
    pw = {"rule": "pairwise_matrix+bradley_terry@1", "primary": "pairwise_matrix", "secondary": "bradley_terry",
          "missing": "no_result"}
    trio = ["alpha", "beta", "gamma"]
    persistent_rules = {"lines": "per_entrant", "carry": ["workspace", "home"], "disk": {"cap": "20GiB", "mode": "soft", "warn_at": 0.8, "over_cap": "not_carried",
                                 "usage_in_status": True}, "snapshot_at": "after_seat_stopped", "start_empty": True,
                        "advance_on": "valid_verdict", "no_result": "keep_last_commit_retire_seed",
                        "between_fixtures": "no_compute", "seeds_unique_per_line": True, "one_seat_per_side": True}
    out = {}
    out["demo-duel-rr"] = {**common, "competition_id": "demo-duel-rr", "code": "DRR", "title": "Demo duel round robin",
                           "season": "demo-season-1", "tasks": [_tref(tasks, "duel-demo-engineer")],
                           "entrants": _entrants(entries, trio), "continuity": {"mode": "fresh"},
                           "schedule": {"strategy": "round_robin@1", "concurrency": 4,
                                        "params": {"pairs": "all", "seats_note": "swap", "seat_orders": "both",
                                                   "first": "A", "seeds": ["hidden-pool/duel-demo/3",
                                                                           "hidden-pool/duel-demo/11",
                                                                           "hidden-pool/duel-demo/17"]}},
                           "aggregate": pw}
    out["demo-duel-rr-cumprep"] = {**common, "competition_id": "demo-duel-rr-cumprep", "code": "DRRC",
                                   "title": "Demo duel round robin, fresh control with the cumulative preparation",
                                   "season": "demo-season-1", "tasks": [_tref(tasks, "duel-demo-engineer-prep14400")],
                                   "entrants": _entrants(entries, trio), "continuity": {"mode": "fresh"},
                                   "schedule": {"strategy": "round_robin@1", "concurrency": 4,
                                                "params": {"pairs": "all", "seat_orders": "both", "first": "A",
                                                           "seeds": ["hidden-pool/duel-demo/5",
                                                                     "hidden-pool/duel-demo/6"]}},
                                   "aggregate": pw}
    out["demo-duel-rrp"] = {**common, "competition_id": "demo-duel-rrp", "code": "DRRP",
                            "title": "Demo duel round robin, persistent lines", "season": "demo-season-1",
                            "tasks": [_tref(tasks, "duel-demo-engineer-persistent")],
                            "entrants": _entrants(entries, trio),
                            "continuity": {"mode": "persistent", "persistent": persistent_rules,
                                           "control": [{"competition": "demo-duel-rr", "role": "same_prep"},
                                                       {"competition": "demo-duel-rr-cumprep",
                                                        "role": "cumulative_prep"}]},
                            "schedule": {"strategy": "round_robin_serial@1", "concurrency": 1,
                                         "params": {"pairs": "all", "cycles": 2, "first": "A",
                                                    "materialize": "on_predecessors_resolved",
                                                    "seeds": {"pool": "hidden", "cell": "duel-demo", "pool_size": 20,
                                                              "distinct": 12,
                                                              "draw": {"method": "sha256-rank",
                                                                       "reveal": "dryrun-reveal-1"}}}},
                            "aggregate": pw}
    six = list(STAND_INS)
    out["demo-trial-series"] = {**common, "competition_id": "demo-trial-series", "code": "DTS",
                                "title": "Demo time trial, persistent solo series", "season": "demo-season-1",
                                "tasks": [_tref(tasks, "trial-demo-engineer-persistent")],
                                "entrants": _entrants(entries, trio),
                                "continuity": {"mode": "persistent", "persistent": persistent_rules},
                                "schedule": {"strategy": "open_board_serial@1", "concurrency": 3,
                                             "params": {"seeds_per_entrant": 3, "first": "A",
                                                        "materialize": "on_predecessors_resolved",
                                                        "seeds": [f"hidden-pool/trial-demo/{i}" for i in (2, 5, 9)]}},
                                "aggregate": {"rule": "mean_score@1", "primary": "mean_score", "secondary": None,
                                              "missing": "no_result"}}
    out["demo-duel-rrko"] = {**common, "competition_id": "demo-duel-rrko", "code": "DKO",   # EVALOPS 11-03
                             "title": "Demo duel, persistent round robin then knockout", "season": "demo-season-1",
                             "tasks": [_tref(tasks, "duel-demo-engineer-persistent")],
                             "entrants": _entrants(entries, six),
                             "continuity": {"mode": "persistent", "persistent": persistent_rules},
                             "schedule": {"strategy": "round_robin_knockout_serial@1", "concurrency": 3,
                                          "params": {"first": "A", "materialize": "on_predecessors_resolved",
                                                     "knockout": {"qualify": 4, "bronze": True, "seats": "lot"},
                                                     "seeds": [f"hidden-pool/duel-demo/{i}" for i in range(16)]}},
                             "aggregate": {"rule": "points_table@1", "primary": "points_table",
                                           "secondary": "bradley_terry", "missing": "no_result"}}
    out["demo-field-gp"] = {**common, "competition_id": "demo-field-gp", "code": "DGP",
                            "title": "Demo field of six, three races", "season": "demo-season-1",
                            "tasks": [_tref(tasks, "field-demo-engineer")], "entrants": _entrants(entries, six),
                            "continuity": {"mode": "fresh", "control": []},
                            "schedule": {"strategy": "grand_prix@1", "concurrency": 1,
                                         "params": {"races": 3, "first": "rotate", "seat_rotation": "cyclic",
                                                    "seeds": ["hidden-pool/field-demo/2", "hidden-pool/field-demo/8",
                                                              "hidden-pool/field-demo/15"]}},
                            "aggregate": {"rule": "points_total@1", "primary": "points_table",
                                          "secondary": "bradley_terry", "missing": "no_result"}}
    out["demo-solo-open"] = {**common, "competition_id": "demo-solo-open", "code": "DSO",
                             "title": "Demo fixed opponent L1, open board", "season": None,
                             "tasks": [_tref(tasks, "solo-demo-athlete-l1")], "entrants": _entrants(entries, trio[:2]),
                             "admission": {"open": True, "seeds": "same_set_for_every_entrant",
                                           "new_version": "new_seed_set_after_period",
                                           "publish_episodes": "never_while_seeds_in_use"},
                             "continuity": {"mode": "fresh"},
                             "schedule": {"strategy": "open_board@1", "concurrency": 4,
                                          "params": {"seeds_per_entrant": 4, "same_seeds_for_every_entrant": True,
                                                     "first": "A",
                                                     "seed_refs": [f"hidden-pool/solo-l1/{i}" for i in (1, 2, 3, 4)]}},
                             "aggregate": {"rule": "win_rate@1", "primary": "win_rate",
                                           "secondary": "mean_point_share", "missing": "no_result"}}
    out["demo-solo-ladder"] = {**common, "competition_id": "demo-solo-ladder", "code": "DSL",
                               "title": "Demo ladder L1 to L2", "season": "demo-season-1",
                               "tasks": [_tref(tasks, "solo-demo-athlete-l1"), _tref(tasks, "solo-demo-athlete-l2")],
                               "entrants": _entrants(entries, trio), "continuity": {"mode": "fresh"},
                               "schedule": {"strategy": "ladder@1", "concurrency": 4,
                                            "params": {"mode": "climb", "pass": {"win_rate": 0.5, "min_valid": 3},
                                                       "first": "A",
                                                       "levels": [{"task": "solo-demo-athlete-l1",
                                                                   "seeds": [f"hidden-pool/solo-l1/{i}"
                                                                             for i in (5, 6, 7, 8)]},
                                                                  {"task": "solo-demo-athlete-l2",
                                                                   "seeds": [f"hidden-pool/solo-l2/{i}"
                                                                             for i in (1, 2, 3, 4)]}]}},
                               "aggregate": {"rule": "ladder@1", "primary": "levels_cleared", "secondary": None,
                                             "missing": "no_result"}}
    del out["demo-duel-rr"]["schedule"]["params"]["seats_note"]
    return out


def demo_season(comp_ids) -> dict:
    return {"schema": "eo-season/1", "season_id": "demo-season-1", "title": "Demo season (dry run)",
            "competitions": list(comp_ids), "totals": "none"}


# ------------------------------------------------------------------ the simulated Runner
class SimulatedRunner:
    """Plays fixtures by a strength model and writes the Run's records under <runs_dir>/<fixture>/run-<n>/.

    faults: {fixture_id: {attempt: (fault class, code)}} voids those attempts; void_all: fixtures void on every
    attempt (reruns used up -> no result). Reruns follow the Fixture's rerun rule, like the Runner: a void attempt
    whose fault class is in rerun.on_faults is rerun (same fixture, same seed, same carry-in) up to rerun.max_runs.
    Persistent: every seat's carry-in must be `empty` at position 1 or a snapshot a valid Run made advanceable
    (as the Runner's snapshot store checks); a valid Run's carry-outs become advanceable."""

    def __init__(self, runs_dir: Path | str, catalog: model.Catalog, *, faults: dict | None = None,
                 void_all=(), clock=None):
        self.runs_dir = Path(runs_dir)
        self.catalog = catalog
        self.faults = faults or {}
        self.void_all = set(void_all)
        self.clock = clock or Clock("2026-10-28T08:00:00Z", 30)
        self.advanceable: dict = {}           # snapshot digest -> valid run that produced it
        self.calls: list = []

    # ---- RunnerPort
    def run(self, fixture: dict) -> FixtureReport:
        fid = fixture["fixture_id"]
        self.calls.append(fid)
        prior = self.collect(fid)
        if prior is not None and prior.status != "incomplete":
            return prior
        task = self.catalog.task(fixture["task"])
        if task is None:
            raise RuntimeError(f"{fid}: unknown task release {fixture['task']}")
        self._check_carry_in(fixture)
        n = len(prior.attempts) if prior else 0
        prev = prior.attempts[-1].run_id if prior and prior.attempts else None
        reason = None
        max_runs = int(fixture["rerun"]["max_runs"])
        while n < max_runs:
            n += 1
            fault = self.faults.get(fid, {}).get(n)
            if fid in self.void_all:
                fault = ("platform", "world_lag")
            recs = self._play(fixture, task, n, prev, reason, fault)
            v = recs["verdict"]
            if v["valid"]:
                break
            if v["rerun"]["recommended"] and n < max_runs:
                recs["run"]["outcome"].update(rerun="scheduled", next_run=f"{fid}/run-{n + 1}")
                self._write(fid, n, recs)
                prev, reason = recs["run"]["run_id"], v["rerun"]["reason"]
                continue
            recs["run"]["outcome"].update(rerun="exhausted" if v["rerun"]["recommended"] else "none")
            self._write(fid, n, recs)
            break
        return self.collect(fid)

    def collect(self, fixture_id: str) -> FixtureReport | None:
        fdir = self.runs_dir / fixture_id
        if not fdir.is_dir():
            return None
        atts = []
        for p in sorted(fdir.glob("run-*"), key=lambda p: int(p.name.split("-")[1])):
            run, verdict = canon.read_json(p / "run.json"), canon.read_json(p / "verdict.json")
            oc = run["outcome"]
            atts.append(Attempt(run["run_id"], run["attempt"], run["state"], bool(verdict["valid"]), oc["rerun"],
                                oc.get("next_run"), verdict, run["carry"]))
        return FixtureReport(fixture_id, atts)

    def records(self, fixture_id: str) -> list[dict]:
        out = []
        fdir = self.runs_dir / fixture_id
        for p in sorted(fdir.glob("run-*"), key=lambda p: int(p.name.split("-")[1])) if fdir.is_dir() else []:
            for name in ("run.json", "evidence.json", "world_report.json", "verdict.json"):
                r = canon.read_json(p / name)
                if r:
                    out.append(r)
        return out

    # ---- internals
    def _check_carry_in(self, fixture: dict) -> None:
        if fixture["continuity"] != "persistent":
            return
        for seat, c in fixture["carry_in"].items():
            if c["snapshot"] == "empty":
                if c["position"] != 1 or c["from_run"] is not None:
                    raise RuntimeError(f"{fixture['fixture_id']} seat {seat}: only a line's first fixture is empty")
                continue
            if self.advanceable.get(c["snapshot"]) != c["from_run"]:
                raise RuntimeError(f"{fixture['fixture_id']} seat {seat}: snapshot {c['snapshot']} was not made "
                                   f"advanceable by a valid run {c['from_run']} (a void run never advances)")

    def _write(self, fid: str, n: int, recs: dict) -> None:
        d = self.runs_dir / fid / f"run-{n}"
        for name, rec in (("run.json", recs["run"]), ("evidence.json", recs["evidence"]),
                          ("world_report.json", recs["world_report"]), ("verdict.json", recs["verdict"])):
            canon.write_json(d / name, rec)
        if recs["verdict"]["valid"]:
            for c in recs["run"]["carry"].values():
                if c.get("out_candidate"):
                    self.advanceable[c["out_candidate"]] = recs["run"]["run_id"]

    def _strengths(self, fixture: dict, task) -> dict:
        out = {}
        side_of = task.seat_side
        for seat, ref in fixture["seats"].items():
            info = self.catalog.entry(ref)
            s = float((((info.record or {}).get("harness") or {}).get("args") or {}).get("strength", 1.0)) \
                if info else 1.0
            out.setdefault(side_of[seat], []).append(s)
        res = {side: sum(v) / len(v) for side, v in out.items()}
        for s in task.platform_sides:
            res[s.id] = float(((s.controller or {}).get("params") or {}).get("strength")
                              or STRENGTH_OF_LEVEL.get(s.level or "", 1.0))
        return res

    def _play(self, fixture, task, n, prev, reason, fault) -> dict:
        fid = fixture["fixture_id"]
        rid = f"{fid}/run-{n}"
        rng = random.Random(hashlib.sha256(f"{fixture['fixture_digest']}|{n}".encode()).hexdigest())
        strength = self._strengths(fixture, task)
        order, pool = [], dict(strength)
        while pool:                                    # Plackett-Luce: draw the finishing order by strength
            tot = sum(pool.values())
            x, acc = rng.random() * tot, 0.0
            for side, s in pool.items():
                acc += s
                if x <= acc:
                    break
            order.append(side)
            del pool[side]
        rank = {side: i + 1 for i, side in enumerate(order)}
        pts = (task.taskspec or {}).get("scoring", {}).get("points")
        if pts:
            score = {s: float(pts[r - 1]) if r - 1 < len(pts) else 0.0 for s, r in rank.items()}
        else:
            score = {s: (5.0 if r == 1 else float(rng.randint(0, 4))) for s, r in rank.items()}
        total = sum(score.values()) or 1.0
        metric = task.continuous_metric or "unit_share"
        lock = task.lock or {}
        art = lock.get("artifacts") or {}
        t_created, t_end, t_judged = self.clock(), self.clock(), self.clock()
        persistent = fixture["continuity"] == "persistent"
        carry = {}
        for seat in fixture["seats"]:
            ci = fixture["carry_in"][seat]
            carry[seat] = {"in": "none" if ci == "none" else ci["snapshot"],
                           "out_candidate": (_fake("snapshot", ci["line"], fid, rid, seat) if persistent else None)}
        world = {"schema": "eo-world-report/1", "run_id": rid, "task_release": fixture["task"]["release"],
                 "t0": {"source": "barrier", "arrivals": {s: t_created for s in fixture["seats"]}},
                 "end": {"reason": "platform_fault" if fault else "completed", "step": rng.randint(5000, 20000)},
                 "result": {"final": not fault, "decided_by": "points",
                            "sides": {s: {"status": "playing" if fault else "finished", "score": score[s],
                                          "rank": None if fault else rank[s],
                                          "metrics": {metric: round(score[s] / total, 6)}} for s in task.side_ids}},
                 "exits": [],
                 "seats": {s: {"arrived": True, "started": True, "acts": rng.randint(1000, 9000), "refused": {},
                               "reviews_due": 3, "reviews_submitted": 3} for s in fixture["seats"]},
                 "integrity": {"world_lag_max_s": 0.9 if fault else 0.05, "late_step_p99_s": 0.01,
                               "render_miss_fraction": 0.0, "plan_miss_fraction": 0.0},
                 "replay": {"state_digest": _fake("state", rid), "commands_digest": _fake("cmds", rid),
                            "steps": 1000, "fresh_process_equal": True}}
        if fault:
            world["end"]["where"] = "world"
        items = [{"name": "episode", "path": "world/episode.jsonl", "digest": _fake("episode", rid), "bytes": 1000,
                  "producer": "host", "trust": "observed"},
                 {"name": "world_report", "path": "world/final.json", "digest": canon.digest(world),
                  "producer": "host", "trust": "observed"},
                 {"name": "platform_events", "path": "backend/platform_events.jsonl",
                  "digest": _fake("events", rid), "producer": "backend", "trust": "observed"}]
        for seat, c in carry.items():
            if persistent and c["in"] not in ("none", "empty"):
                items.append({"name": f"carry.{seat}.in", "path": f"snapshots/{seat}.in.tar",
                              "digest": c["in"], "producer": "backend", "trust": "observed"})
            if c["out_candidate"]:
                items.append({"name": f"carry.{seat}.out", "path": f"snapshots/{seat}.out.tar",
                              "digest": c["out_candidate"], "producer": "backend", "trust": "observed"})
        ev = {"schema": "eo-evidence/1", "run_id": rid, "fixture_id": fid, "task_release": fixture["task"]["release"],
              "items": items, "missing": [], "sealed_at": t_end}
        ev["evidence_digest"] = canon.digest({"items": items, "missing": []})
        official = fixture["kind"] == "official"
        blockers = [] if official else ["adhoc_fixture", "dev_seed"]
        sides = {}
        side_entries = {}
        for seat, ref in fixture["seats"].items():
            side_entries.setdefault(task.seat_side[seat], {})[seat] = ref["entry"]
        for s in task.sides:
            row = {"kind": s.kind, "status": "void" if fault else "finished", "exit": None,
                   "score": None if fault else score[s.id], "rank": None if fault else rank[s.id],
                   "metrics": {} if fault else {metric: round(score[s.id] / total, 6)}, "valid": not fault}
            if s.kind == "entrant":
                row = {"kind": s.kind, "entries": side_entries[s.id], **{k: v for k, v in row.items() if k != "kind"}}
            sides[s.id] = row
        checks = {k: "pass" for k in ("fixture_matches", "release_matches", "images_match_lock",
                                      "fingerprint_meets_requirements", "evidence_complete", "delivered_resources",
                                      "integrity", "replay", "routes_match_entries", "carry_matches",
                                      "platform_services")}
        if not persistent:
            checks["carry_matches"] = "n/a"
        faults = []
        if fault:
            cls, code = fault
            checks["integrity" if cls == "platform" else "platform_services"] = "fail"
            faults.append({"class": cls, "code": code, "scope": "match", "effect": "void_match",
                           "evidence": ["platform_events"], "note": "injected by the dry run"})
        result_kind = task.scoring_result or "winner"
        firsts = [s for s, r in rank.items() if r == 1]
        verdict = {"schema": "eo-verdict/1", "fixture_id": fid, "run_id": rid, "task_release": fixture["task"]["release"],
                   "valid": not fault,
                   "official": {"eligible": not fault and not blockers,
                                "blockers": blockers + (["invalid"] if fault else [])},
                   "termination": "platform_fault" if fault else "completed", "sides": sides,
                   "winner": None if fault or result_kind == "score" else firsts[0],
                   "ranking": [] if fault else sorted(rank, key=lambda s: rank[s]),
                   "faults": faults, "checks": checks, "diagnostics": {"dryrun": True},
                   "rerun": {"recommended": bool(fault) and fault[0] in fixture["rerun"]["on_faults"],
                             "reason": f"{fault[0]}: {fault[1]}" if fault else None},
                   "evidence_digest": ev["evidence_digest"],
                   "judge": {"name": "dryrun-judge", "version": "0.1.0",
                             "rules": (art.get("judge") or {}).get("digest") or _fake("judge"),
                             "digest": _fake("judge-code"), "offline": True},
                   "meta": {"judged_at": t_judged}}
        seats_delivered = {s: {"cpuset": "0-1", "whole_cores": 2, "memory": "4GiB", "gpu": None, "network": "isolated"}
                           for s in fixture["seats"]}
        run = {"schema": "eo-run/1", "run_id": rid, "fixture": {"id": fid, "digest": fixture["fixture_digest"]},
               "attempt": n, "rerun_of": prev, "rerun_reason": reason, "task_release": fixture["task"]["release"],
               "runner": {"name": "dryrun-runner", "version": "0.1.0"},
               "backend": {"id": "dryrun", "kind": "compose", "version": "dryrun 0.1.0",
                           "certification": "cert-dryrun"},
               "state": "judged",
               "timeline": {"created": t_created, "match_end": t_end, "sealed": t_end, "judged": t_judged},
               "admission": {"host": "dryrun", "load_1m": 0.0, "gpu_busy": False, "decision": "admit"},
               "preflight": {"ref": f"runs/{rid}/preflight.json", "result": "accept"},
               "execution_fingerprint": {"backend": "dryrun 0.1.0",
                                         "host": {"name": "dryrun", "cpu_model": "none", "kernel": "none"},
                                         "images": {"official_runtime": (art.get("official_runtime") or {}).get("digest"),
                                                    "seat_runtime": (art.get("seat_runtime") or {}).get("digest")},
                                         "host_runtime": "dryrun", "numeric": {}, "model_routes": {}},
               "delivered": {"world": {"cpuset": "2-3", "whole_cores": 2, "memory": "8GiB"}, "seats": seats_delivered,
                             "timing": {"t0_source": "barrier", "slowdown_measured": 10.0, "world_lag_max_s": 0.05,
                                        "late_step_p99_s": 0.01, "render_miss_fraction": 0.0,
                                        "plan_miss_fraction": 0.0}},
               "sessions": {s: {"arrived": t_created, "harness_exits": []} for s in fixture["seats"]},
               "carry": carry, "evidence": {"ref": f"runs/{rid}/evidence.json", "digest": ev["evidence_digest"]},
               "verdict": {"ref": f"runs/{rid}/verdict.json", "digest": canon.digest(canon.without(verdict, "meta")),
                           "valid": verdict["valid"]},
               "outcome": {"valid": verdict["valid"], "rerun": "none", "next_run": None}}
        recs = {"run": run, "evidence": ev, "world_report": world, "verdict": verdict}
        if verdict["valid"]:
            self._write(fid, n, recs)
        return recs


# ------------------------------------------------------------------ the whole scenario
def scenario(out_dir: Path | str, *, check: bool = False, log=print) -> dict:
    """Build the demo records, plan and run every demo competition with the SimulatedRunner (injected faults: one
    void then a valid rerun in the round robin, the grand prix and a persistent line; one fixture of the persistent
    round robin and one of the open board void until the reruns are used up), admit a late entrant to the open board,
    climb the ladder, aggregate, export every record, and (check=True) run the spec checker over the export."""
    from . import checker, driver as driver_mod, records as records_mod  # noqa: PLC0415
    out = Path(out_dir)
    tasks, entries = demo_tasks(), demo_entries()
    recs = [r for t in tasks.values() for r in t] + list(entries.values())
    catalog = model.RecordCatalog(records_mod.RecordSet(recs), source="dryrun")
    comps = demo_competitions(tasks, entries)
    faults = {"DRR-F11": {1: ("platform", "render_deadline_miss")},
              "DRRP-F05": {1: ("undetermined", "model_call_outcome_unknown")},
              "DGP-F02": {1: ("platform", "gateway_down")}}
    void_all = {"DRRP-F09", "DSO-F0003"}
    drivers, runners, summary = [], [], {}
    order = ["demo-duel-rr", "demo-duel-rr-cumprep", "demo-duel-rrp", "demo-field-gp", "demo-solo-open",
             "demo-solo-ladder"]
    for i, cid in enumerate(order):
        comp = model.Competition(comps[cid], source=f"dryrun:{cid}")
        day = (datetime(2026, 10, 27, tzinfo=timezone.utc) + timedelta(days=i)).strftime("%Y-%m-%d")
        clock = Clock(f"{day}T08:00:00Z", 60)
        d = driver_mod.Driver.create(comp, out / "state" / cid, catalog, clock=clock,
                                     alias_rng=random.Random(f"aliases|{cid}"))
        d.plan()
        runner = SimulatedRunner(out / "runs" / cid, d.catalog, faults=faults, void_all=void_all,
                                 clock=Clock(f"{day}T09:00:00Z", 30))
        if cid == "demo-solo-open":
            d.run(runner)
            d.admit("delta", {"entry": entries["delta"]["entry_id"], "entry_digest": entries["delta"]["entry_digest"]},
                    at="2026-11-02T00:00:00Z")
        d.run(runner)
        d.close()
        rep = d.aggregate()
        drivers.append(d)
        runners.append(runner)
        summary[cid] = {"counts": d.state.counts(), "runs": sum(len(r.runs) for r in d.state.rows.values()),
                        "standings": rep["standings"]["rows"]}
        log(f"{cid}: {summary[cid]['counts']} runs={summary[cid]['runs']}")
    season = demo_season([c for c in order if comps[c]["season"] == "demo-season-1"])
    files = driver_mod.export(out / "export", drivers, runners=runners, extra=[season])
    result = {"summary": summary, "files": [str(f) for f in files]}
    if check:
        res = checker.run(out / "export")
        result["check"] = {"errors": res["errors"], "warnings": res["warnings"], "output": res["output"]}
        log(res["output"].strip().splitlines()[-1] if res["output"].strip() else "checker printed nothing")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--check", action="store_true", help="run the spec checker (needs PyYAML and jsonschema)")
    a = ap.parse_args(argv)
    res = scenario(a.out_dir, check=a.check, log=lambda m: print(m, file=sys.stderr))
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1, default=str)[:20000])
    return 1 if res.get("check", {}).get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
