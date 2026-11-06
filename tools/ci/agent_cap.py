"""The Harbor agent limit's cap for a task (tools/ci/check-task-fields.sh): 5 h since 2026-10-19 (soccer_hsl: a full
2 x 10 min match at x10 took 3.9 h of the former 4 h) with the usual 30 min of preparation; a task with a longer one
(taskspec.json timing.prepare_s, e.g. soccer_hsl's Engineer standard: 2 h) gets the difference on top. A sport listed
in tools/ci/agent_cap_exceptions.toml gets its own cap instead (with its reason). Standard library only.

    cap_for(task_dir) -> (cap_s, reason or None)
"""
from __future__ import annotations

import json
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10
    import tomli as tomllib

EXCEPTIONS = Path(__file__).resolve().parent / "agent_cap_exceptions.toml"
BASE_S, PREP_IN_BASE_S = 18000.0, 1800.0


def general_cap(prepare_s: float) -> float:
    return BASE_S + max(0.0, float(prepare_s or 0.0) - PREP_IN_BASE_S)


def exceptions(path: Path = EXCEPTIONS) -> dict:
    """{sport: {cap_s, reason}}; an entry without a reason or a positive cap_s is an error (ValueError)."""
    out = tomllib.loads(path.read_text()) if path.is_file() else {}
    for sport, e in out.items():
        if not isinstance(e, dict) or not str(e.get("reason") or "").strip():
            raise ValueError(f"{path.name} [{sport}]: reason missing")
        if not isinstance(e.get("cap_s"), (int, float)) or e["cap_s"] <= 0:
            raise ValueError(f"{path.name} [{sport}]: cap_s must be a positive number of seconds")
    return out


def cap_for(task: Path, path: Path = EXCEPTIONS) -> tuple[float, str | None]:
    ts = Path(task) / "taskspec.json"
    spec = json.loads(ts.read_text()) if ts.is_file() else {}
    cap = general_cap((spec.get("timing") or {}).get("prepare_s") or 0)
    e = exceptions(path).get(spec.get("sport") or "")
    if e is None:
        return cap, None
    if float(e["cap_s"]) <= cap:     # an exception that does not raise the cap is a leftover: drop it
        raise ValueError(f"{path.name} [{spec['sport']}]: cap_s {e['cap_s']} is not above the general cap {cap:g}")
    return float(e["cap_s"]), e["reason"]
