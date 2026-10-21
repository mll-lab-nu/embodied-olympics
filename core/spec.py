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


def reaction_delay(decl: dict) -> int:
    """sport.toml [timing] reaction_delay_steps (core 0.2.18): the sport's declared reaction delay D in control
    steps, the same for every seat. In real time an act takes effect at step max(the next control-step boundary, s + D),
    where s is the step of the latest world state the service sent to the seat (any reply's `now`); the act is
    lowered at that step. The screening harness (tools/screen/play.py) plays with the same D. Not declared: 0, every
    act takes effect at the next control-step boundary (the rule before 0.2.18)."""
    v = (decl.get("timing") or {}).get("reaction_delay_steps", 0)
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"[timing] reaction_delay_steps must be an integer >= 0 (control steps), not {v!r}")
    return v


LAYER_NAMES = {"high": ("skill", "high"), "low": ("joint", "low")}   # a plugin's action level -> the names it is read by


def layer_delay(decl: dict, action_level: str | None) -> int | None:
    """sport.toml [timing] layer_delay_steps (core 0.4.1): the planning budget L of the sport's action layer in control
    steps, the same for every seat; a TaskSpec's own action.layer_delay_steps takes precedence (core/taskspec.py). An
    act received at step r takes effect at r + D + L, its planning done meanwhile off the world thread (the layer's
    plan worker); the sport declares it from the planning time's p99 at the task's slowdown: ceil(p99 / (control_dt x
    slowdown)). One number for every layer, or a table by layer: {skill = N, joint = M} (the plugins' level names
    high / low are read too). None: not declared (the Host's undecided default, 0)."""
    v = (decl.get("timing") or {}).get("layer_delay_steps")
    if isinstance(v, dict):
        names = LAYER_NAMES.get(str(action_level or "high"), (str(action_level),))
        v = next((v[n] for n in names if n in v), None)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"[timing] layer_delay_steps must be an integer >= 0 (control steps), not {v!r}")
    return v
