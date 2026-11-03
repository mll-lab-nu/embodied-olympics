"""The sport's declarations (sport.toml next to its plugin.py, docs/framework_zh.md §4.2): data, read by the core
(observation whitelist, team channel, success line, timing), the generator, the checks and the documentation."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path


def load(plugin_path: str | os.PathLike) -> dict:
    p = Path(plugin_path)
    p = p / "sport.toml" if p.is_dir() else p.with_name("sport.toml")
    if not p.exists():
        return {}
    return tomllib.loads(p.read_text())


def whitelist(decl: dict) -> set[str] | None:
    fields = (decl.get("observation") or {}).get("fields")
    return set(fields) if fields is not None else None


# Keys that a sport.toml may no longer declare: the core refuses them (tools/check stage 1 too) with the reason.
REMOVED = {
    ("timing", "reaction_delay_steps"):
        "was removed in core 0.5.0 (decided 10-28): an act takes effect at e = r + L (r: the control step at which "
        "the service admits it, L: the action layer's planning budget, [timing] layer_delay_steps); a program's own "
        "compute and transport time is the program's business, the world does not wait. Delete the key; in-process "
        "screening can simulate a program's latency with tools/screen/play.py --program-latency",
}


def check_removed(decl: dict) -> None:
    """Refuse a declaration that names a removed key (REMOVED): ValueError naming the key and why."""
    for (table, key), why in REMOVED.items():
        if key in (decl.get(table) or {}):
            raise ValueError(f"sport.toml [{table}] {key} {why}")


LAYER_NAMES = {"high": ("skill", "high"), "low": ("joint", "low")}   # a plugin's action level -> the names it is read by


def layer_delay(decl: dict, action_level: str | None) -> int | None:
    """sport.toml [timing] layer_delay_steps (core 0.4.1): the planning budget L of the sport's action layer in control
    steps, the same for every seat; a TaskSpec's own action.layer_delay_steps takes precedence (core/taskspec.py). An
    act received at step r takes effect at r + L (core 0.5.0), its planning done meanwhile off the world thread (the
    layer's plan worker); the sport declares it from the planning time's p99 at the task's slowdown:
    ceil(p99 / (control_dt x slowdown)). One number for every layer, or a table by layer: {skill = N, joint = M}
    (the plugins' level names high / low are read too). None: not declared (the Host's undecided default, 0)."""
    v = (decl.get("timing") or {}).get("layer_delay_steps")
    if isinstance(v, dict):
        names = LAYER_NAMES.get(str(action_level or "high"), (str(action_level),))
        v = next((v[n] for n in names if n in v), None)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"[timing] layer_delay_steps must be an integer >= 0 (control steps), not {v!r}")
    return v


# core 0.5.20 (REQLIMIT, Chi 11-02): the largest request body a seat may send, per sport. sport.toml
# [limits] request_max_kib = N with `measured` (where the measurement is), N a whole number of KiB from 64 to 1024;
# undeclared: 64 KiB, every sport's limit before 0.5.20. Read by the match service (core/http.py) and the practice
# service (core/practice.py), stated in /spec request_limits, the practice usage and every refusal.
REQUEST_KIB_DEFAULT = 64
REQUEST_KIB_MAX = 1024
LIMITS_KEYS = ("request_max_kib", "measured")


def request_max_kib(decl: dict | None) -> int:
    """sport.toml [limits] request_max_kib (core 0.5.20): the request body limit in KiB, REQUEST_KIB_DEFAULT when
    undeclared. ValueError for a declaration out of bounds (a whole number from 64 to REQUEST_KIB_MAX), without
    `measured` (the x1 latency with the largest request and the post-match replay memory of the longest match), or
    with a key of its own."""
    lim = (decl or {}).get("limits")
    if lim is None:
        return REQUEST_KIB_DEFAULT
    if not isinstance(lim, dict):
        raise ValueError("sport.toml [limits] must be a table (request_max_kib = N, measured = \"...\")")
    extra = sorted(set(lim) - set(LIMITS_KEYS))
    if extra:
        raise ValueError(f"sport.toml [limits]: unknown key(s) {', '.join(extra)} (known: {', '.join(LIMITS_KEYS)})")
    v = lim.get("request_max_kib")
    if v is None:
        return REQUEST_KIB_DEFAULT
    if isinstance(v, bool) or not isinstance(v, int) or not REQUEST_KIB_DEFAULT <= v <= REQUEST_KIB_MAX:
        raise ValueError(f"sport.toml [limits] request_max_kib = {v!r}: a whole number of KiB from "
                         f"{REQUEST_KIB_DEFAULT} (the default) to {REQUEST_KIB_MAX} (the cap)")
    if not isinstance(lim.get("measured"), str) or not lim["measured"].strip():
        raise ValueError(f"sport.toml [limits] request_max_kib = {v} needs `measured` = \"<report id>: one-line "
                         "evidence\" (the x1 latency with the largest request, the post-match replay memory of the "
                         f"longest match); without a measurement leave it out ({REQUEST_KIB_DEFAULT} KiB)")
    return v


def request_max_bytes(decl: dict | None) -> int:
    """request_max_kib in bytes: the largest Content-Length the match and practice services read."""
    return request_max_kib(decl) << 10
