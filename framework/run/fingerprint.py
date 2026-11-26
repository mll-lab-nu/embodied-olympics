"""The execution fingerprint of a Run (eo-run/1 execution_fingerprint).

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
                "PYOPENGL_PLATFORM", "NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE", "MKL_CBWR")

# The Runner's float mode: a run setting (Runner option float_mode, `eo run --float-mode`, $EO_FLOAT_MODE), default
# portable (decided 10-20). portable = numpy's
# AVX-512 kernels off, OpenBLAS pinned to the Haswell kernel, MKL's conditional bitwise reproducibility COMPATIBLE: the
# same image then plays and replays bit-identically on AMD and Intel CPUs with and without AVX-512 (8 full
# humanoid matches with the released walking policy, which runs through MKL, on 4 CPU types). The world, its replay
# (core.episode runs inside the world) and the platform's opponents (in the world and in the practice services:
# tools/generate.py FLOAT_ENV passes them through) all run under it; native = none of the three set.
PORTABLE_ENV = {"NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR",
                "OPENBLAS_CORETYPE": "Haswell", "MKL_CBWR": "COMPATIBLE"}
FLOAT_MODES = ("portable", "native")
DEFAULT_FLOAT_MODE = "portable"
SIMD_FLAGS = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni",
              "avx512_bf16", "amx_tile")

# Run inside the official world's container (docker exec: the container's own environment): what a bit-identical
# replay depends on besides the image digest. numpy's SIMD features actually enabled (NPY_DISABLE_CPU_FEATURES
# switches some off), the OpenBLAS kernel actually chosen (OPENBLAS_CORETYPE pins one), MuJoCo and numpy versions, the
# BLAS build, the thread settings, the CPU's SIMD flags. The RL-opponent inventory (10-20): a humanoid team match
# replays across CPUs only in the portable mode (AVX-512 off in numpy, OpenBLAS pinned to Haswell).
WORLD_PROBE = r"""
import ctypes, json, os, platform
out = {"python": platform.python_version()}
keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LP_NUM_THREADS", "NPY_DISABLE_CPU_FEATURES",
        "OPENBLAS_CORETYPE", "MKL_CBWR", "MUJOCO_GL")
out["env"] = {k: os.environ[k] for k in keys if k in os.environ}
try:
    import numpy as np
    out["numpy"] = np.__version__
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as F
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as F
    out["numpy_simd"] = sorted(k for k, v in F.items() if v)
    try:
        b = (np.show_config(mode="dicts") or {}).get("Build Dependencies", {}).get("blas", {})
        out["blas_build"] = {k: b.get(k) for k in ("name", "version", "openblas configuration") if b.get(k)}
    except Exception:
        pass
    for line in open("/proc/self/maps"):
        p = line.split()[-1]
        if "openblas" in p and p.endswith(".so"):
            lib = ctypes.CDLL(p)
            for pre in ("scipy_openblas_", "openblas_", ""):
                for suf in ("64_", ""):
                    f = getattr(lib, pre + "get_corename" + suf, None) if pre else getattr(lib, "openblas_get_corename", None)
                    if f is not None:
                        f.restype = ctypes.c_char_p
                        out["blas_core"] = f().decode()
                        break
                if "blas_core" in out:
                    break
            break
except ImportError:
    pass
try:
    import mujoco
    out["mujoco"] = mujoco.__version__
except ImportError:
    pass
nat = {}
for n in ("_ro_fastenc", "_ro_fastdec", "_ro_traj", "_ro_sslstep", "_ro_pd"):   # the image's native modules
    try:
        nat[n[4:]] = (getattr(__import__(n), "SRC", "") or "")[:12] or "built"
    except Exception:
        pass
out["natives_installed"] = nat
flags = set()
for line in open("/proc/cpuinfo"):
    if line.startswith("flags"):
        flags = set(line.split(":", 1)[1].split())
        break
out["cpu_simd"] = sorted(f for f in flags if f.startswith(("avx", "fma", "sse4", "amx")))
print(json.dumps(out))
"""


def float_mode(env: dict) -> str:
    """portable: numpy's wide SIMD switched off (NPY_DISABLE_CPU_FEATURES), OpenBLAS pinned to one kernel
    (OPENBLAS_CORETYPE) and MKL's results made vendor-independent (MKL_CBWR), so the same image replays
    bit-identically on other CPUs of that baseline; native: whatever this CPU offers (replay only on the same CPU
    model and SIMD set). Two of the three (the earlier portable mode) is native: MKL still differs AMD vs Intel."""
    return "portable" if all(env.get(k) for k in PORTABLE_ENV) else "native"


def float_env(mode: str) -> dict:
    """The world environment of a float mode (the Runner adds it to the backend's world environment)."""
    if mode not in FLOAT_MODES:
        raise ValueError(f"float mode must be one of {', '.join(FLOAT_MODES)}, not {mode!r}")
    return dict(PORTABLE_ENV) if mode == "portable" else {}


def cpu_simd() -> list:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                return sorted(f for f in line.split(":", 1)[1].split() if f in SIMD_FLAGS)
    except OSError:
        pass
    return []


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
    """What replay needs besides the image: the float mode, the world's thread and numeric-library settings (its
    container environment), and, from the probe inside the world (WORLD_PROBE, `extra`), the MuJoCo and numpy
    versions, numpy's enabled SIMD features, the OpenBLAS build and the kernel it chose, the CPU's SIMD flags."""
    env = {k: world_env.get(k) for k in NUMERIC_KEYS if k in world_env}
    probe = dict(extra or {})
    env.update(probe.pop("env", {}) or {})
    out = {"float_mode": float_mode(env), "threads": {k: v for k, v in env.items() if k.endswith("_THREADS")},
           "env": env, "cpu_simd": probe.pop("cpu_simd", None) or cpu_simd()}
    out.update(probe)
    out["blas"] = blas_id(out.get("blas_build"), out.get("blas_core"))   # one comparable value (IMPL-JUDGE)
    return out


def blas_id(build, core) -> str | None:
    """The BLAS build and the kernel it runs as one value, e.g. "scipy-openblas 0.3.29 core SkylakeX": what the Judge
    compares between a Run and its replay (framework.judge NUMERIC_KEYS: float_mode, mujoco, blas, threads)."""
    if not build and not core:
        return None
    b = build if isinstance(build, dict) else {}
    name = " ".join(str(x) for x in (b.get("name"), b.get("version")) if x) or (str(build) if build else "")
    return (name + (f" core {core}" if core else "")).strip() or None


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
