"""Resource limits for every container our tools start on a host (tools/check and its stages, tools/golden.py,
tools/live.py, tools/arm_limits.py, tools/offline_eval.py, tools/screen/, scripts/olympiad/ runners): a runaway match
(a fork loop, a leak) must not take down a shared machine. Not for the Harbor task compose files (Harbor / the hub set
those).

    docker_limits.args(sport=None, pids=None, memory=None) -> ["--pids-limit", "<n>", "--memory", "<size>"]

Precedence, for each flag: $RO_DOCKER_PIDS_LIMIT / $RO_DOCKER_MEMORY (the operator), else the sport's sport.toml
[check] pids_limit / memory (a heavy sport: humanoid soccer, the stunt-car GPU world), else the caller's own value
(a small helper container), else DEFAULT_PIDS_LIMIT / DEFAULT_MEMORY. Standard library only (sport.toml is read with
tomllib when available; without it the sport's setting is skipped).
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_PIDS_LIMIT = 1024       # a match: the sim, its threads, a renderer pool and a player; a fork loop stops here
DEFAULT_MEMORY = "16g"          # the largest in-image stage seen so far (the fairness runs) stays well below
ENV_PIDS, ENV_MEMORY = "RO_DOCKER_PIDS_LIMIT", "RO_DOCKER_MEMORY"
SPORTS = Path(__file__).resolve().parents[1] / "sports"


def sport_check(sport: str | None) -> dict:
    """sport.toml [check] of `sport` ({} when there is none or it cannot be read)."""
    if not sport:
        return {}
    try:
        import tomllib
    except ModuleNotFoundError:          # python 3.10 on a host: no sport setting, the defaults hold
        return {}
    try:
        return (tomllib.loads((SPORTS / sport / "sport.toml").read_text()).get("check") or {})
    except (OSError, ValueError):
        return {}


def args(sport: str | None = None, pids: int | None = None, memory: str | None = None) -> list[str]:
    chk = sport_check(sport)
    p = os.environ.get(ENV_PIDS) or chk.get("pids_limit") or pids or DEFAULT_PIDS_LIMIT
    m = os.environ.get(ENV_MEMORY) or chk.get("memory") or memory or DEFAULT_MEMORY
    p = int(p)
    if p <= 0:
        raise ValueError(f"pids limit must be positive, got {p}")
    return ["--pids-limit", str(p), "--memory", str(m)]
