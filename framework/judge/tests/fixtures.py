"""Synthetic Run evidence for the Judge's tests: legacy Harbor trials (ro-final/1 world reports) and Run directories
(eo-run/1, eo-world-report/1, eo-taskspec/1), written to temporary directories so the loaders are tested too."""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

from framework.judge import canon

T0 = 1_000_000.0          # epoch of the barrier
END = T0 + 2000.0         # epoch of the end row


def ok_call(seq, t0, dur=2.0, **kw):
    return {"model_call": True, "seq": seq, "t0": t0, "t1": t0 + dur, "status": 200, "completed": True, **kw}


def bad_call(seq, t0, dur=2.0, status=200, **kw):
    rec = {"model_call": True, "seq": seq, "t0": t0, "t1": t0 + dur, "status": status, "completed": False, **kw}
    if status == 200:
        rec.setdefault("stream_error", True)
    return rec


def duel_final(**kw) -> dict:
    """A realtime duel A vs B that A won 5:3, every seat a model seat, both arrived at the barrier."""
    d = {"schema": "ro-final/1", "protocol": "eai-standard-realtime/1.0", "cfg": {"seats": ["A", "B"]},
         "sides": {"A": "A", "B": "B"}, "phase": "over", "reason": "match_over", "forfeiting": None, "retired": [],
         "scores": {"A": 5, "B": 3}, "match_winner": "A", "ranking": ["A", "B"], "solo": False,
         "decided_by": "points", "state_sha": "s1", "commands_sha": "c1", "source_sha": "src", "steps": 200,
         "deterministic": True, "finalized": True, "valid_trial": True, "errors": [],
         "meter_error": {"A": False, "B": False}, "proxy_error": {"A": False, "B": False},
         "player_modes": {"A": "model", "B": "model"}, "joined": {"A": True, "B": True},
         "t0": {"epoch": T0, "source": "barrier", "arrivals": {"A": T0 - 5, "B": T0}},
         "taskspec": {"id": "fixture-duel", "sha256": "ab" * 32, "options": {"timing.t0": "barrier"},
                      "overrides": {}},
         "seed": 7, "first": "A", "play": "program", "action_level": "low", "format": "duel",
         "seats": {"A": {"refused_invalid": 2}, "B": {}}}
    d.update(kw)
    return d


def replay_of(d: dict) -> dict:
    return {"state_sha": d["state_sha"], "scores": d["scores"], "winner": d["match_winner"],
            "commands_sha": d["commands_sha"], "source_sha": d["source_sha"], "k": d["steps"]}


def duel_rows(end_reason="match_over", seats=("A", "B"), reviews=True, end_ts=END) -> list:
    rows = [{"ev": "header", "k": 0}]
    for s in seats:
        rows.append({"ev": "session", "seat": s, "epoch": T0, "k": 0})
    rows += [{"ev": "t0", "epoch": T0, "source": "barrier", "k": 0}, {"ev": "match_start", "k": 0, "ts": T0 + 100},
             {"ev": "run", "k": 0}, {"ev": "unit_over", "k": 100, "unit": 1, "reason": "point"}]
    if reviews:
        for s in seats:
            rows.append({"ev": "ready", "seat": s, "unit": 1, "why": f"lost the point {s}", "plan": "aim lower",
                         "source": "agent"})
    rows += [{"ev": "run", "k": 100}, {"ev": "unit_over", "k": 200, "unit": 2, "reason": "match over"},
             {"ev": "end", "k": 200, "reason": end_reason, "ts": end_ts}]
    return rows


def write_trial(root: Path, final: dict | None, rows: list | None = None, calls: dict | None = None,
                usage: dict | None = None, replay: dict | None = "auto", result: dict | None = None) -> Path:
    """A legacy Harbor trial directory under `root`."""
    trial = Path(root) / "job" / "task__trial"
    data = trial / "artifacts" / "data"
    data.mkdir(parents=True, exist_ok=True)
    if final is not None:
        (data / "final.json").write_text(json.dumps(final))
        if replay == "auto":
            replay = replay_of(final)
        if replay is not None:
            (data / "replay_check.json").write_text(json.dumps(replay))
        rows = duel_rows() if rows is None else rows
        (data / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        seats = (final.get("cfg") or {}).get("seats") or []
        calls = {s: [ok_call(1, T0 + 10), ok_call(2, T0 + 500)] for s in seats
                 if (final.get("player_modes") or {}).get(s) == "model"} if calls is None else calls
    for s, recs in (calls or {}).items():
        (data / f"think_calls_{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    for s, u in (usage or {}).items():
        (data / f"think_usage_{s}.json").write_text(json.dumps(u))
    (trial / "result.json").write_text(json.dumps(result or {"exception_info": None, "seats": {}}))
    return trial


def tmpdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="eo-judge-test-"))


# ---------------------------------------------------------------------------------------------- eo-run/1
def v1_taskspec(unit="match", separable=False, test_ref=None, sides=("A", "B"), tolerance=None) -> dict:
    tol = tolerance or {"world_lag_p99_s": 0.5, "world_lag_max_s": 2.0, "late_step_p99_s": 0.05,
                        "render_miss_fraction": 0.01, "render_miss_floor": 2, "plan_miss_fraction": 0.01,
                        "plan_miss_floor": 2, "model_access_lost": {"min_s": 120, "match_fraction": 0.05}}
    return {"schema": "eo-taskspec/1", "task_key": "fixture-duel-engineer", "sport": "fixture",
            "track": "engineer", "action_layer": "joint", "format": "duel" if len(sides) == 2 else "multi",
            "protocol": "realtime", "seat_protocol": "eo-seat/1", "continuity": "fresh",
            "slots": {"robots": [{"id": f"r{i + 1}", "body": "arm"} for i in range(len(sides))],
                      "sides": [{"id": x, "kind": "entrant", "robots": [f"r{i + 1}"],
                                 "seats": [{"id": x, "robots": [f"r{i + 1}"]}]} for i, x in enumerate(sides)],
                      "first": {"choices": list(sides), "meaning": "serves first"}},
            "timing": {"control_dt_s": 0.01, "slowdown": 10, "period_s": 0.1,
                       "start_barrier": {"t0_wait_s": 600, "lead_s": 0.2}, "prepare_s": 1800, "wall_cap_s": 9000,
                       "grace_s": 300, "clock_s": None},
            "seat_resources": {"cpus": 6, "memory": "16GiB", "gpus": 0, "gpu_class": None, "disk": "40GiB",
                               "pids": 512, "pool": "shared_per_seat",
                               "network": {"install": "egress", "play": "world_and_gateway_only"}},
            "integrity": {"tolerance": tol, "on_exceed": "platform_fault", "abort": "at_breach"},
            "validity": {"unit": unit, "separable_results": separable, "separable_test_ref": test_ref,
                         "faults": {"agent": "decide", "plugin": "void", "platform": "void", "external": "void",
                                    "undetermined": "void"}},
            "scoring": {"result": "winner" if len(sides) == 2 else "ranking", "hook": "judge", "points": None,
                        "continuous": {"name": "point_share", "range": [0, 1]}}}


def v1_world(sides=("A", "B"), scores=None, ranks=None, reason="completed", exits=(), where=None, run_id="F-1/run-1",
             release="sha256:" + "0" * 64) -> dict:
    scores = scores or {x: 5 - 2 * i for i, x in enumerate(sides)}
    ranks = ranks or {x: i + 1 for i, x in enumerate(sides)}
    end = {"reason": reason, "step": 200}
    if where:
        end["where"] = where
    return {"schema": "eo-world-report/1", "run_id": run_id, "task_release": release,
            "t0": {"source": "barrier", "arrivals": {x: "2026-11-01T10:00:00Z" for x in sides}},
            "end": end,
            "result": {"final": reason == "completed", "decided_by": "points",
                       "sides": {x: {"status": "finished", "score": scores[x], "rank": ranks[x],
                                     "metrics": {"point_share": 0.5}} for x in sides}},
            "exits": list(exits),
            "seats": {x: {"arrived": True, "started": True, "acts": 40, "refused": {"invalid": 1},
                          "reviews_due": 1, "reviews_submitted": 1, "sources": {"agent": 3, "program": 37}}
                      for x in sides},
            "integrity": {"world_lag_p99_s": 0.1, "world_lag_max_s": 0.2, "late_step_p99_s": 0.01,
                          "render_miss_fraction": 0.0, "plan_miss_fraction": 0.0},
            "replay": {"state_digest": "sha256:" + "1" * 64, "commands_digest": "sha256:" + "2" * 64, "steps": 200,
                       "fresh_process_equal": True}}


def write_run(root: Path, taskspec: dict, world: dict, *, calls: dict | None = None, rows: list | None = None,
              delivered: dict | None = None, events: list | None = None, fixture_kind="adhoc",
              tamper: bool = False, release_override: str | None = None, missing: list | None = None) -> Path:
    """A Run directory in the Runner's layout, sealed (evidence.json), with the Task release files under task/."""
    run = Path(root) / "F-1" / "run-1"
    (run / "world").mkdir(parents=True, exist_ok=True)
    (run / "task").mkdir(parents=True, exist_ok=True)
    (run / "platform").mkdir(parents=True, exist_ok=True)
    sides = [x["id"] for x in taskspec["slots"]["sides"]]
    lock = {"schema": "eo-task-lock/1", "task_key": taskspec["task_key"],
            "artifacts": {"official_runtime": {"ref": "reg/official", "digest": "sha256:" + "a" * 64},
                          "seat_runtime": {"ref": "reg/seat", "digest": "sha256:" + "b" * 64},
                          "judge": {"ref": "fixture-judge@1", "digest": "sha256:" + "c" * 64}},
            "provenance": {"commit": "x"}}
    instruction = b"# Fixture task\n\nPlay well.\n"
    (run / "task" / "taskspec.json").write_text(json.dumps(taskspec))
    (run / "task" / "instruction.md").write_bytes(instruction)
    (run / "task" / "manifest.lock.json").write_text(json.dumps(lock))
    from framework.judge.checks import release_digest
    rel = release_digest(taskspec, instruction, lock)
    claimed = release_override or rel
    (run / "task" / "release.json").write_text(json.dumps({"release": rel, "status": "frozen"}))
    world = copy.deepcopy(world)
    world["task_release"] = claimed
    (run / "world" / "world_report.json").write_text(json.dumps(world))
    rows = rows if rows is not None else [{"ev": "match_start", "k": 0}, {"ev": "end", "k": 200, "ts": END,
                                                                            "reason": world["end"]["reason"]}]
    (run / "world" / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "world" / "replay_check.json").write_text(json.dumps({k: world["replay"][k] for k in
                                                                 ("state_digest", "commands_digest", "steps")}))
    calls = calls if calls is not None else {x: [ok_call(1, END - 900), ok_call(2, END - 100)] for x in sides}
    for s, recs in calls.items():
        (run / "world" / f"think_calls_{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (run / "platform" / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in (events or [])))
    fixture = {"schema": "eo-fixture/1", "fixture_id": "F-1", "kind": fixture_kind, "competition": None,
               "task": {"key": taskspec["task_key"], "release": claimed},
               "seats": {x: {"entry": f"e{x.lower()}@v1", "entry_digest": "sha256:" + "d" * 64} for x in sides},
               "codes": {x: f"Opponent-{i + 1}" for i, x in enumerate(sides)},
               "seed": {"kind": "dev", "value": 2} if fixture_kind == "adhoc" else
               {"kind": "hidden", "ref": "hidden-pool/duel/3"},
               "first": sides[0], "continuity": "fresh", "carry_in": {x: "none" for x in sides},
               "rerun": {"max_runs": 3, "on_faults": ["plugin", "platform", "external", "undetermined"]},
               "labels": {}, "created": {"by": "cli", "at": "2026-11-01T09:00:00Z"}}
    fixture["fixture_digest"] = canon.digest({k: v for k, v in fixture.items() if k != "fixture_digest"})
    (run.parent.parent / "fixture.json").write_text(json.dumps(fixture))
    (run / "fixture.json").write_text(json.dumps(fixture))
    items = []
    for p in sorted(x for x in run.rglob("*") if x.is_file() and x.parent.name in ("world", "platform")):
        rel_path = p.relative_to(run).as_posix()
        name = {"world/world_report.json": "world_report", "world/episode.jsonl": "episode",
                "world/replay_check.json": "replay_check", "platform/events.jsonl": "platform_events"}.get(rel_path)
        if name is None and p.name.startswith("think_calls_"):
            name = "gateway." + p.stem.split("_", 2)[2]
        items.append({"name": name or "file:" + rel_path, "path": rel_path, "digest": canon.file_digest(p),
                      "bytes": p.stat().st_size, "producer": "host", "trust": "observed"})
    items.append({"name": "fixture", "path": "fixture.json", "digest": canon.file_digest(run / "fixture.json"),
                  "bytes": (run / "fixture.json").stat().st_size, "producer": "runner", "trust": "declared"})
    miss = list(missing or [])
    manifest = {"schema": "eo-evidence/1", "run_id": "F-1/run-1", "fixture_id": "F-1", "task_release": claimed,
                "items": items, "missing": miss, "sealed_at": "2026-11-01T11:00:00Z",
                "evidence_digest": canon.digest({"items": items, "missing": miss})}
    (run / "evidence.json").write_text(json.dumps(manifest))
    record = {"schema": "eo-run/1", "run_id": "F-1/run-1", "fixture": {"id": "F-1", "digest": fixture["fixture_digest"]},
              "attempt": 1, "task_release": claimed,
              "backend": {"id": "fake", "kind": "compose", "version": "0", "certification": None},
              "execution_fingerprint": {"backend": "fake", "images": {"official_runtime": "sha256:" + "a" * 64,
                                                                      "seat_runtime": "sha256:" + "b" * 64},
                                        "model_routes": {}},
              "delivered": delivered or {"seats": {x: {"cpuset": "0-5", "whole_cores": 6, "memory": "16GiB",
                                                       "gpu": None, "network": "isolated"} for x in sides}},
              "evidence": {"ref": "evidence.json", "digest": manifest["evidence_digest"]}}
    (run / "run.json").write_text(json.dumps(record))
    if tamper:
        (run / "world" / "episode.jsonl").write_text("{}\n")
    return run
