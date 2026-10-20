"""The execution fingerprint of a Run (fw_pattern_1020.md §3.8 "执行指纹"; eo-run/1 execution_fingerprint).

What this execution actually used: the backend and its version, the host (name, CPU model, kernel, container runtime),
the image digests actually started, the Host runtime version, the numeric-library and thread settings of the world,
and each seat's actual model route read from its gateway log (never copied from the Entry). The Judge checks the
fingerprint against what the Task release requires; replay is promised bit-identical only on certified fingerprints.
"""
from __future__ import annotations

import json
import platform
import subprocess
from collections import Counter
from pathlib import Path

from . import admission, canon

NUMERIC_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LP_NUM_THREADS", "MUJOCO_GL",
                "PYOPENGL_PLATFORM")


def container_runtime() -> str:
    try:
        out = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True,
                             timeout=20).stdout.strip()
        return f"docker {out}" if out else "docker (unknown)"
    except (OSError, subprocess.TimeoutExpired):
        return "none"


def host() -> dict:
    return {"name": admission.hostname(), "cpu_model": admission.cpu_model(), "kernel": platform.release(),
            "container_runtime": container_runtime()}


def model_routes(world_dir: Path, seats) -> dict:
    """{seat: {"route", "deployments_seen", "calls", "failovers"}} from the gateway logs think_calls_<seat>.jsonl:
    the route most model calls took, every deployment / model name served, the number of model calls and of
    deployment failovers. A seat without model calls (a built-in player) gets route "none"."""
    out = {}
    for s in seats:
        f = Path(world_dir) / f"think_calls_{s}.jsonl"
        routes, seen, calls, fo = Counter(), [], 0, 0
        if f.is_file():
            for line in f.read_text(errors="replace").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not r.get("model_call"):
                    continue
                calls += 1
                routes[r.get("route") or "unknown"] += 1
                for name in (r.get("azure_deployment"), r.get("model")):
                    if name and name not in seen:
                        seen.append(name)
                fo += len(r.get("azure_failovers") or [])
        out[s] = {"route": routes.most_common(1)[0][0] if routes else "none", "deployments_seen": seen,
                  "calls": calls, "failovers": fo}
    return out


def numeric(world_env: dict, extra: dict | None = None) -> dict:
    """The world's numeric-library and thread settings (from its container environment) and engine versions."""
    out = {k: world_env.get(k) for k in NUMERIC_KEYS if k in world_env}
    out.update(extra or {})
    return out


def host_runtime(task) -> str:
    """The Host runtime the world runs: core version (TaskSpec) and the digest of the package's core directory."""
    core_dir = Path(task.path) / "environment" / "sim" / "core"
    ver = (task.taskspec or {}).get("core") or "unknown"
    d = canon.tree_digest(core_dir) if core_dir.is_dir() else "unknown"
    return f"core {ver} {d}"


def build(backend: dict, task, images: dict, world_env: dict, world_dir: Path, seats, extra_numeric=None,
          overrides: dict | None = None) -> dict:
    """The full fingerprint (fingerprint.json evidence); `schema_view` gives eo-run/1's object."""
    return {"backend": f"{backend.get('kind')} {backend.get('version')}", "backend_id": backend.get("id"),
            "host": host(), "images": images, "host_runtime": host_runtime(task),
            "numeric": numeric(world_env, extra_numeric), "model_routes": model_routes(world_dir, seats),
            "python": platform.python_version(), "overrides": dict(overrides or {})}


def schema_view(fp: dict) -> dict:
    return {"backend": fp["backend"], "host": fp["host"], "images": fp["images"], "host_runtime": fp["host_runtime"],
            "numeric": fp["numeric"], "model_routes": fp["model_routes"]}
