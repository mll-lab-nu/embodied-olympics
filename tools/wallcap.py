#!/usr/bin/env python3
"""The idle-seat worst case against a Task's time limits (static; tools/check stage 1 runs it on every task).

    python3 tools/wallcap.py [SPORT | TASK_DIR ...] [--json] [--margin 0.15]

An idle seat joins, starts and then holds still: no action, no review, no early end of a race or unit. Its match is
the slowest legal one, so it must end inside the Task's limits as a valid result, never as a void at the cap
(athletics 2026-10-28: six races at their time limits took longer than the 4 h cap, and such a meeting was voided as
platform:wall_cap_exceeded). From the TaskSpec alone (taskspec.json):

  realtime  worst = timing.prepare_s + start_barrier.lead_s + termination.max_units x review.window_s
                    + termination.max_sim_s x timing.slowdown
  turn      worst = timing.prepare_s + start_barrier.lead_s + entrant seats x timing.clock_s + termination.max_platform_s

(framework/task/spec.wall_bound's formula, recomputed here so that a TaskSpec whose wall_bound_s disagrees is caught).
Per task it reports the worst case, the TaskSpec's wall_bound_s, the Runner's safety cap timing.wall_cap_s and the
Harbor agent time limit (the package's task.toml [agent] timeout_sec, else sport.toml [[tasks]] agent_timeout_s), each
with its margin over the worst case, and a status:

  FAIL  wall_cap_s below the worst case or below ceil(1.05 x it) (decided 10-21), the agent limit below the worst
        case, or the TaskSpec's wall_bound_s not the recomputed worst case
  WARN  no finite termination bounds (the worst case is unknown: an idle seat can run into the cap), or the agent
        limit less than --margin (default 15 %) above the worst case
  ok    otherwise

Exit 1 if any task FAILs (WARNs too with --strict). Standard library only; reads no private file.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]
MARGIN = 0.15


def worst_case(ts: dict) -> tuple[float | None, str]:
    """The idle seat's worst-case session from t0 (s), or None and what is missing."""
    tm, te = ts.get("timing") or {}, ts.get("termination") or {}
    prep = float(tm.get("prepare_s") or 0.0)
    lead = float(((tm.get("start_barrier") or {}).get("lead_s")) or 0.0)
    if str(ts.get("protocol", "realtime")).startswith("turn"):
        clock = tm.get("clock_s")
        seats = sum(len(s.get("seats") or []) for s in ((ts.get("slots") or {}).get("sides") or [])
                    if s.get("kind") == "entrant")
        platform = any(s.get("kind") == "platform" for s in ((ts.get("slots") or {}).get("sides") or []))
        if clock is None or (platform and te.get("max_platform_s") is None):
            return None, "timing.clock_s" if clock is None else "termination.max_platform_s"
        return round(prep + lead + seats * float(clock) + float(te.get("max_platform_s") or 0.0), 1), ""
    missing = [k for k in ("max_units", "max_sim_s") if te.get(k) is None]
    if tm.get("slowdown") is None:
        missing.append("timing.slowdown")
    if missing:
        return None, ", ".join(f"termination.{k}" if "." not in k else k for k in missing)
    window = float((ts.get("review") or {}).get("window_s") or 0.0)
    return round(prep + lead + int(te["max_units"]) * window + float(te["max_sim_s"]) * float(tm["slowdown"]), 1), ""


def agent_limit(task: Path) -> tuple[float | None, str]:
    """The Harbor agent time limit: the package's task.toml, else the sport's [[tasks]] agent_timeout_s (default 7200)."""
    tt = task / "task.toml"
    if tt.exists():
        v = (tomllib.loads(tt.read_text()).get("agent") or {}).get("timeout_sec")
        if v is not None:
            return float(v), "task.toml"
    ts = json.loads((task / "taskspec.json").read_text())
    sport = ts.get("sport") or ""
    root = task.resolve().parents[1]               # the task's own checkout (tasks/<id> or build/tasks/<id>)
    root = root if (root / "sports").is_dir() else root.parent if (root.parent / "sports").is_dir() else REPO
    st = root / "sports" / sport / "sport.toml"
    if st.exists():
        sys.path.insert(0, str(REPO))
        from framework.task import spec  # noqa: PLC0415  (the directory name of a [[tasks]] entry)
        for t in tomllib.loads(st.read_text()).get("tasks") or []:
            if spec.task_dir(sport, t.get("format"), t.get("track"), t.get("continuity") or "fresh") == task.name:
                return float(t.get("agent_timeout_s", 7200)), "sport.toml"
    return None, ""


def check_task(task: Path, margin: float = MARGIN) -> dict:
    ts = json.loads((task / "taskspec.json").read_text())
    worst, missing = worst_case(ts)
    cap = (ts.get("timing") or {}).get("wall_cap_s")
    bound = (ts.get("termination") or {}).get("wall_bound_s")
    agent, src = agent_limit(task)
    row = {"task": task.name, "worst_s": worst, "wall_bound_s": bound, "wall_cap_s": cap, "agent_timeout_s": agent,
           "agent_source": src, "problems": [], "warnings": []}
    if worst is None:
        row["warnings"].append(f"no finite termination bounds ({missing}): an idle seat's worst case is unknown")
    else:
        row["cap_margin"] = None if cap is None else round(float(cap) / worst - 1, 4)
        row["agent_margin"] = None if agent is None else round(agent / worst - 1, 4)
        if cap is None or float(cap) < math.ceil(1.05 * worst - 1e-9):
            row["problems"].append(f"wall_cap_s {cap} < ceil(1.05 x worst case {worst}): an idle seat's match is "
                                   "voided at the cap" if cap is None or float(cap) < worst else
                                   f"wall_cap_s {cap} < ceil(1.05 x worst case {worst}) (the safety margin, 10-21)")
        if agent is not None and agent < worst:
            row["problems"].append(f"agent time limit {agent:g} s < worst case {worst}")
        elif agent is not None and agent < (1 + margin) * worst:
            row["warnings"].append(f"agent time limit {agent:g} s less than {margin:.0%} above the worst case {worst}")
        if bound is not None and abs(float(bound) - worst) > 0.15:
            row["problems"].append(f"TaskSpec wall_bound_s {bound} != recomputed worst case {worst}")
    row["status"] = "FAIL" if row["problems"] else "WARN" if row["warnings"] else "ok"
    return row


def task_dirs(arg: str) -> list[Path]:
    p = Path(arg)
    if (p / "taskspec.json").exists():
        return [p]
    for root in (REPO / "tasks", REPO / "build" / "tasks"):
        found = sorted(d for d in root.glob(f"{arg}-*") if (d / "taskspec.json").exists()) if root.is_dir() else []
        if found:
            return found
    raise SystemExit(f"{arg}: neither a task directory (taskspec.json) nor a sport with generated tasks")


def fmt_s(v) -> str:
    return "-" if v is None else f"{float(v):.0f}"


def fmt_m(v) -> str:
    return "-" if v is None else f"{v:+.1%}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--strict", action="store_true", help="WARN fails too")
    a = ap.parse_args(argv)
    rows = [check_task(t, a.margin) for x in a.targets for t in task_dirs(x)]
    if a.json:
        print(json.dumps(rows, indent=1))
    else:
        print("| task | worst case (s) | wall_cap_s | margin | agent limit (s) | margin | status |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            note = "; ".join(r["problems"] + r["warnings"])
            print(f"| {r['task']} | {fmt_s(r['worst_s'])} | {fmt_s(r['wall_cap_s'])} | {fmt_m(r.get('cap_margin'))} | "
                  f"{fmt_s(r['agent_timeout_s'])} | {fmt_m(r.get('agent_margin'))} | {r['status']}"
                  f"{': ' + note if note else ''} |")
    bad = [r for r in rows if r["status"] == "FAIL" or (a.strict and r["status"] == "WARN")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
