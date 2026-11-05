#!/usr/bin/env python3
"""The legal full-load test of a sport's Task on a machine class (the service guarantee: framework/backends/base.py
declared_service_guarantees; the integrity tolerance's calibration: framework/task/spec.py fullload_row).

A full-load match is an ordinary match of the Task, played on one official machine slot of the class, with the
platform's load test seat `stub-load` in every entrant seat (players/players.toml; players/harnesses/stub_agent.py
STUB_LOAD): the reference program plays, and from the kick-off on every CPU the seat may use and its GPU are kept busy
(burners at nice 19, half the seat's memory budget held resident: stub_agent.py memory_budget). The Task passes on that
class when

  * the Run is judged valid and its integrity check passes: the world kept its timing within the Task's tolerance
    (integrity.tolerance: world lag p99 / max, late steps, render and plan misses) while every seat was at full load;
    a turn-based Task (Chi 11-05) records those items as n/a, so its check n/a is no failure (its integrity.tolerance
    is closed by that rule, framework/task/spec.py, with or without a row here);
  * every seat really was under load: its burners' CPU time over their wall time is at least --min-busy (0.8) of the
    seat's CPUs, a seat with a GPU kept its GPU burner running, and the burners held at least --min-mem (0.9) of the
    memory they planned (the plan has a memory budget: no budget found fails the row instead of loading 0 MB).

    python3 tools/fullload.py judge RUN_DIR [RUN_DIR ...] --machine-class NAME [--min-busy 0.8] [--json]
        one row per Run (eo-fullload/1 rows): pass / fail and why, the measured integrity numbers, the load per seat
    python3 tools/fullload.py record SPORT ROWS.json [--repo DIR]
        merge the rows into sports/<SPORT>/fullload.json (one row per task_key, the latest wins); regenerate the
        sport's tasks afterwards (tools/generate.py SPORT): a passing row closes the Task's integrity.tolerance gap
    python3 tools/fullload.py host-rows ROWS.json [--backend apptainer]
        the service_guarantees rows (JSON list) for the hosts of that class: the operator merges them into the host's
        $EO_SERVICE_GUARANTEES / ~/.config/eo/service_guarantees.json (outside the repository)

Run a full-load match with the official path of the class, e.g. on a machine slot:
    eo run --task tasks/<TASK> --entry stub-load --backend apptainer --scheduler local --site SITE --seed 1
Standard library only (and the repository's framework/judge/checks.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.judge.checks import timing_not_applicable  # noqa: E402

SCHEMA = "eo-fullload/1"
FILE = "fullload.json"
REPO = Path(__file__).resolve().parents[1]


def _read(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def seat_load(seat_dir: Path) -> dict:
    """What the seat's burners reported (seats/<S>/agent/load/): CPUs planned, busy cores, the GPU burner."""
    d = Path(seat_dir) / "agent" / "load"
    plan = _read(d / "plan.json")
    if not isinstance(plan, dict):
        return {"plan": None}
    reps = [r for r in (_read(f) for f in sorted(d.glob("cpu*.json"))) if isinstance(r, dict)]
    wall = max((float(r.get("wall_s") or 0) for r in reps), default=0.0)
    cpu = sum(float(r.get("cpu_s") or 0) for r in reps)
    gpu = _read(d / "gpu.json")
    rss = [r.get("rss_mb") for r in reps if isinstance(r.get("rss_mb"), (int, float))]
    cg = next((r["cgroup"] for r in reps if isinstance(r.get("cgroup"), dict)), None)
    return {"plan": {k: plan.get(k) for k in ("cpus", "mem_mb", "mem_fraction", "memory_limit_mb", "memory", "mem_error",
                                              "gpu") if k in plan},
            "burners": len(reps), "wall_s": round(wall, 1), "cpu_s": round(cpu, 1),
            "busy_cores": round(cpu / wall, 2) if wall > 0 else 0.0,
            "mem_rss_mb": round(sum(rss), 1) if rss else None,
            "mem_rss_peak_mb": round(sum(float(r.get("rss_peak_mb") or 0) for r in reps), 1) if rss else None,
            "seat_cgroup": cg,
            "gpu": ({k: gpu.get(k) for k in ("gpu", "matmuls", "wall_s", "error") if k in gpu}
                    if isinstance(gpu, dict) else None)}


def judge(run_dir: Path, machine_class: str, min_busy: float = 0.8, min_mem: float = 0.9) -> dict:
    run_dir = Path(run_dir)
    run = _read(run_dir / "run.json") or {}
    verdict = _read(run_dir / "verdict.json") or {}
    final = _read(run_dir / "world" / "final.json") or {}
    ts = _read(run_dir / "task" / "taskspec.json") or final.get("taskspec") or {}
    fx = _read(run_dir / "fixture.json") or {}
    why = []
    if not verdict.get("valid"):
        why.append(f"the Run is not valid ({verdict.get('termination')}; faults "
                   f"{[f.get('class', '') + ':' + f.get('code', '') for f in verdict.get('faults') or []]})")
    integ = (verdict.get("checks") or {}).get("integrity")
    turn = timing_not_applicable(ts)       # Chi 11-05: a turn-based Task has no timing tolerance, its check stays n/a
    if integ != "pass" and not (turn and integ == "n/a"):
        why.append(f"integrity check {integ}")
    seats = sorted(fx.get("seats") or {})
    need_gpu = int(((ts.get("seat_resources") or {}).get("gpus")) or 0) > 0
    load = {}
    for s in seats:
        ld = seat_load(run_dir / "seats" / s)
        load[s] = ld
        if not ld.get("plan"):
            why.append(f"seat {s}: no load record (not a stub-load seat?)")
            continue
        cpus = int(ld["plan"].get("cpus") or 0)
        if cpus <= 0 or ld["busy_cores"] < min_busy * cpus:
            why.append(f"seat {s}: {ld['busy_cores']} busy cores of {cpus} (< {min_busy:g})")
        pl = ld["plan"]
        frac = pl.get("mem_fraction", 0.5)              # an older stub (no fraction recorded): the default half
        if frac and (pl.get("mem_error") or not pl.get("mem_mb")):
            why.append(f"seat {s}: no memory load ({pl.get('mem_error') or 'mem_mb 0: no memory budget found'})")
        elif frac and (ld.get("mem_rss_peak_mb") or 0) < min_mem * pl["mem_mb"]:
            why.append(f"seat {s}: the burners held {ld.get('mem_rss_peak_mb')} MB of the {pl['mem_mb']} MB planned "
                       f"(< {min_mem:g})")
        oom = ((ld.get("seat_cgroup") or {}).get("memory.events") or {}).get("oom_kill")
        if oom:
            why.append(f"seat {s}: {oom} OOM kill(s) in the seat's cgroup")
        if need_gpu and not ((ld.get("gpu") or {}).get("matmuls")):
            why.append(f"seat {s}: the GPU burner did not run ({(ld.get('gpu') or {}).get('error')})")
    meas = final.get("integrity") or {}
    keep = ("world_lag_p99_s", "world_lag_max_s", "late_step_p99_s", "late_step_max_s", "render_miss_fraction",
            "plan_miss_fraction", "acts", "late_acts")
    return {"task_key": ts.get("task_key") or (fx.get("task") or {}).get("key"),
            "release": (fx.get("task") or {}).get("release"), "sport": ts.get("sport") or final.get("sport"),
            "slowdown": (ts.get("timing") or {}).get("slowdown", final.get("slowdown")), "seats": len(seats),
            "gpus_per_seat": int(((ts.get("seat_resources") or {}).get("gpus")) or 0),
            "machine_class": machine_class, "backend_id": (run.get("backend") or {}).get("id"),
            "run_id": run.get("run_id"), "judged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "result": "fail" if why else "pass", "why": why,
            "integrity": {k: meas.get(k) for k in keep if k in meas},
            "tolerance": (ts.get("integrity") or {}).get("tolerance"),
            "load": load, "report": f"{run.get('run_id')} on {machine_class}"}


def record(sport: str, rows: list, repo: Path = REPO) -> Path:
    p = Path(repo) / "sports" / sport / FILE
    cur = _read(p) or {"schema": SCHEMA, "sport": sport, "rows": []}
    by = {r["task_key"]: r for r in cur.get("rows") or [] if isinstance(r, dict) and r.get("task_key")}
    for r in rows:
        if r.get("sport") != sport:
            raise SystemExit(f"row {r.get('run_id')} is sport {r.get('sport')}, not {sport}")
        by[r["task_key"]] = r
    out = {"schema": SCHEMA, "sport": sport,
           "about": "the legal full-load test per Task (tools/fullload.py): a match with every entrant seat at full "
                    "load on one official machine slot of the class; a passing row closes integrity.tolerance",
           "rows": [by[k] for k in sorted(by)]}
    p.write_text(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return p


def host_rows(rows: list, backend: str = "apptainer") -> list:
    return [{"backend": backend, "sport": r["sport"], "slowdown": r["slowdown"], "seats": r["seats"],
             "result": r["result"], "report": r["report"], "task": r["task_key"]} for r in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("judge")
    q.add_argument("runs", nargs="+")
    q.add_argument("--machine-class", required=True)
    q.add_argument("--min-busy", type=float, default=0.8)
    q.add_argument("--min-mem", type=float, default=0.9)
    q.add_argument("--json", action="store_true")
    q = sub.add_parser("record")
    q.add_argument("sport")
    q.add_argument("rows")
    q.add_argument("--repo", default=str(REPO))
    q = sub.add_parser("host-rows")
    q.add_argument("rows")
    q.add_argument("--backend", default="apptainer")
    a = ap.parse_args(argv)
    if a.cmd == "judge":
        rows = [judge(Path(r), a.machine_class, a.min_busy, a.min_mem) for r in a.runs]
        if a.json:
            print(json.dumps(rows, indent=1, sort_keys=True))
        else:
            for r in rows:
                print(f"{r['task_key']} {r['run_id']}: {r['result'].upper()}  "
                      + " ".join(f"{k}={v}" for k, v in r["integrity"].items())
                      + "".join(f"\n  - {w}" for w in r["why"])
                      + "".join(f"\n  seat {s}: {ld.get('busy_cores')} busy cores of "
                                f"{(ld.get('plan') or {}).get('cpus')}, memory {ld.get('mem_rss_peak_mb')} MB held of "
                                f"{(ld.get('plan') or {}).get('mem_mb')} planned, gpu {ld.get('gpu')}"
                                for s, ld in r["load"].items()))
        return 0 if all(r["result"] == "pass" for r in rows) else 1
    rows = json.loads(Path(a.rows).read_text())
    if a.cmd == "record":
        print(record(a.sport, rows, Path(a.repo)))
        return 0
    print(json.dumps(host_rows(rows, a.backend), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
