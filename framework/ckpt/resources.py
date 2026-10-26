"""The resources a seat had used when each controller snapshot was taken (framework v1 principles C22 / C24: a growth
curve may be read against cumulative resources, and development effort is reported next to it): for every snapshot
of a seat (controllers/<seat>/index.jsonl), the cumulative

    wall_s                  seconds since the seat's start (run.json sessions.<seat>.arrived when the Run record
                            exists, else the seat's first snapshot: the snapshotter's first look at the seat)
    model_calls             model calls the seat had started (the gateway log world/think_calls_<seat>.jsonl: records
                            with model_call true and t0 <= t)
    model_calls_completed   ... of them, completed by t (completed true, t1 <= t)
    calls_in_flight         started by t, not finished by t (their tokens are not counted yet)
    output_tokens           output tokens of the calls finished by t (the gateway counts a call's usage when it ends)
    input_tokens            input tokens (cached included) of the calls finished by t, when the gateway log has them
    cached_input_tokens     per call (input_tokens / cached_input_tokens); otherwise known only where it is exact: 0
                            before the first finished call, the gateway's cumulative count (think_usage_<seat>.json)
                            at or after the seat's last finished call, null in between
    gpu_s                   GPU-seconds allocated to the seat (the Task's seat_resources.gpus x wall_s; 0 for a seat
                            without GPUs). Allocated, not busy: the platform does not meter device utilisation

A quantity the records cannot give is null, never estimated, and `unknown` says why. Times are the snapshot's `t` (the
snapshotter's clock) against the gateway's t0 / t1 (the world host's clock): hosts keep NTP time, so the comparison is
good to well under a poll interval (snap.POLL_S).

    for_seat(run_dir, seat, rows=None) -> {"schema", "seat", "basis", "unknown", "snapshots": [row per snapshot]}
    write(run_dir, seats) -> {seat: record}      controllers/<seat>/resources.json (link.finalize calls it)
    at(run_dir, seat, n) -> row | None           the row of snapshot n (computed when the file is missing)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from framework.run import canon

SCHEMA = "eo-controller-resources/1"
FILE = "resources.json"
FIELDS = ("wall_s", "model_calls", "model_calls_completed", "calls_in_flight", "input_tokens", "cached_input_tokens",
          "output_tokens", "gpu_s")


def _epoch(iso) -> float | None:
    if not isinstance(iso, str) or not iso:
        return None
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _rows(seat_dir: Path) -> list:
    f = seat_dir / "index.jsonl"
    out = []
    if f.is_file():
        for line in f.read_text(errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _calls(run_dir: Path, seat: str) -> list | None:
    """The seat's model-call records (None: no gateway log for this seat)."""
    f = run_dir / "world" / f"think_calls_{seat}.jsonl"
    if not f.is_file():
        return None
    out = []
    for line in f.read_text(errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("model_call") and _num(r.get("t0")) is not None:
            out.append(r)
    return out


def seat_start(run_dir: Path, seat: str, rows: list) -> tuple[float | None, str | None]:
    """(epoch seconds, basis) of the seat's start."""
    run = canon.read_json(run_dir / "run.json", {}) or {}
    t = _epoch(((run.get("sessions") or {}).get(seat) or {}).get("arrived"))
    if t is not None:
        return t, "run.sessions.arrived"
    if rows and _num(rows[0].get("t")) is not None:
        return float(rows[0]["t"]), "first_snapshot"
    return None, None


def seat_gpus(run_dir: Path) -> int | None:
    ts = canon.read_json(run_dir / "task" / "taskspec.json", None)
    if not isinstance(ts, dict):
        return None
    g = (ts.get("seat_resources") or {}).get("gpus")
    return int(g) if isinstance(g, (int, float)) and not isinstance(g, bool) else None


def for_seat(run_dir: Path | str, seat: str, rows: list | None = None) -> dict:
    """The cumulative resources at every snapshot of one seat (see the module text)."""
    run_dir = Path(run_dir)
    rows = rows if rows is not None else _rows(run_dir / "controllers" / seat)
    start, start_basis = seat_start(run_dir, seat, rows)
    calls = _calls(run_dir, seat)
    usage = canon.read_json(run_dir / "world" / f"think_usage_{seat}.json", None)
    gpus = seat_gpus(run_dir)
    unknown: dict = {}
    if start is None:
        unknown["wall_s"] = "no seat start: no run.json session arrival and no snapshot time"
    if calls is None:
        for k in ("model_calls", "model_calls_completed", "calls_in_flight", "input_tokens", "cached_input_tokens",
                  "output_tokens"):
            unknown[k] = f"no gateway log for seat {seat} (world/think_calls_{seat}.jsonl)"
    if gpus is None:
        unknown["gpu_s"] = "the Task's seat_resources.gpus is not in the Run (task/taskspec.json)"
    finished = sorted((float(c["t1"]), c) for c in calls or [] if _num(c.get("t1")) is not None)
    per_call_in = bool(finished) and all(_num(c.get("input_tokens")) is not None for _, c in finished)
    last_end = finished[-1][0] if finished else None
    out = []
    for r in rows:
        t = _num(r.get("t"))
        row = {"n": r.get("n"), "t": t}
        row.update({k: None for k in FIELDS})
        if t is None:
            out.append(row)
            continue
        if start is not None:
            row["wall_s"] = round(max(0.0, t - start), 3)
        if calls is not None:
            done = [c for t1, c in finished if t1 <= t]
            row["model_calls"] = sum(1 for c in calls if float(c["t0"]) <= t)
            row["model_calls_completed"] = sum(1 for c in done if c.get("completed"))
            row["calls_in_flight"] = row["model_calls"] - len(done)
            row["output_tokens"] = sum(int(_num(c.get("output_tokens")) or 0) for c in done)
            if per_call_in:
                row["input_tokens"] = sum(int(c["input_tokens"]) for c in done)
                row["cached_input_tokens"] = sum(int(_num(c.get("cached_input_tokens")) or 0) for c in done)
            elif not done:
                row["input_tokens"] = row["cached_input_tokens"] = 0
            elif last_end is not None and t >= last_end and isinstance(usage, dict) \
                    and _num(usage.get("input_tokens")) is not None:
                row["input_tokens"] = int(usage["input_tokens"])
                row["cached_input_tokens"] = int(_num(usage.get("cached_input_tokens")) or 0)
            else:
                unknown.setdefault("input_tokens", "the gateway log records output tokens per call only; the "
                                                   "cumulative input count (think_usage) is exact only at or after "
                                                   "the seat's last finished call")
                unknown.setdefault("cached_input_tokens", unknown["input_tokens"])
        if gpus is not None and row["wall_s"] is not None:
            row["gpu_s"] = round(gpus * row["wall_s"], 3)
        out.append(row)
    if unknown.get("input_tokens", "").startswith("the gateway") and all(x["input_tokens"] is not None for x in out):
        unknown.pop("input_tokens")
        unknown.pop("cached_input_tokens", None)
    basis = {"start": start_basis, "start_t": start, "gpus": gpus,
             "gpu": "allocated (seat_resources.gpus x wall time), not measured utilisation",
             "tokens": ("per call" if per_call_in else "gateway log: per-call output tokens; cumulative input")
             if calls is not None else None}
    return {"schema": SCHEMA, "seat": seat, "basis": basis, "unknown": unknown, "snapshots": out}


def write(run_dir: Path | str, seats) -> dict:
    """controllers/<seat>/resources.json for every seat that has snapshots."""
    run_dir = Path(run_dir)
    out = {}
    for s in seats:
        d = run_dir / "controllers" / s
        rows = _rows(d)
        if not rows:
            continue
        rec = for_seat(run_dir, s, rows)
        canon.write_json(d / FILE, rec)
        out[s] = rec
    return out


def at(run_dir: Path | str, seat: str, n: int) -> dict | None:
    """The resources row of snapshot n of a seat (from resources.json, else computed now)."""
    run_dir = Path(run_dir)
    rec = canon.read_json(run_dir / "controllers" / seat / FILE, None)
    if not isinstance(rec, dict):
        rec = for_seat(run_dir, seat)
    return next((r for r in rec.get("snapshots") or [] if r.get("n") == int(n)), None)
