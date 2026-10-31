"""The float mode a world plays under, recorded in its episode and restored by its replay (core 0.5.1).

A world's numbers depend on numpy's SIMD kernels and the BLAS kernel as well as on the image: on a CPU with AVX-512 the
same image gives results 1 ulp apart with and without NPY_DISABLE_CPU_FEATURES, and a humanoid match amplifies that
into a different game within a few hundred steps (REPLAYDIV 10-29: a humanoid team match played portable, replayed
natively on the same host, diverged at step 2 in the scripted team's joint targets; its robots fell at step ~1100 and
the replay stopped at a goal the match never had). The Runner sets the float mode of every world (framework/run/
fingerprint.py float_env, default portable); the world records it in its episode header (`numeric`), and the replay
entry points (python -m core.episode, python -m core.spectator) restart themselves under the recorded settings, so an
offline replay needs no flags. Episodes of an earlier core have no `numeric`: the Run's execution fingerprint next to
the world directory (fingerprint.json numeric.env) stands in for it when it is there.

    portable: NPY_DISABLE_CPU_FEATURES (numpy's AVX-512 kernels off), OPENBLAS_CORETYPE=Haswell, MKL_CBWR=COMPATIBLE
    native:   none of the three set
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import taskspec

# the same three as framework/run/fingerprint.py PORTABLE_ENV (core/tests/test_floatmode.py keeps them equal)
PORTABLE_ENV = {"NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR",
                "OPENBLAS_CORETYPE": "Haswell", "MKL_CBWR": "COMPATIBLE"}
KEYS = tuple(PORTABLE_ENV)
MODES = ("portable", "native")
REEXEC = "RO_FLOAT_REEXEC"          # set in the restarted process (it never restarts twice)


def of(env: dict) -> dict:
    """{"float_mode", "env"} of an environment's float settings: portable when all three are set (as the framework's
    fingerprint.float_mode), native otherwise; `env` keeps exactly the ones that are set."""
    e = {k: str(env[k]) for k in KEYS if env.get(k)}
    return {"float_mode": "portable" if len(e) == len(KEYS) else "native", "env": e}


def current() -> dict:
    """This process's float settings (the episode header's `numeric`)."""
    return of({"NPY_DISABLE_CPU_FEATURES": taskspec.setting("NPY_DISABLE_CPU_FEATURES"),
               "OPENBLAS_CORETYPE": taskspec.setting("OPENBLAS_CORETYPE"),
               "MKL_CBWR": taskspec.setting("MKL_CBWR")})


def of_mode(mode: str) -> dict:
    if mode not in MODES:
        raise ValueError(f"float mode must be one of {', '.join(MODES)}, not {mode!r}")
    return of(PORTABLE_ENV if mode == "portable" else {})


def recorded(head: dict, data_dir=None) -> dict | None:
    """The float settings an episode was played under, with where they came from ("source"): its header's `numeric`
    (core 0.5.1); else the Run's execution fingerprint (fingerprint.json numeric.env) in the world directory or the
    one above it (a Run's layout: run-N/fingerprint.json, run-N/world/episode.jsonl); else None (unknown)."""
    num = head.get("numeric")
    if isinstance(num, dict) and isinstance(num.get("env"), dict):
        return {**of(num["env"]), "source": "header"}
    if data_dir is not None:
        d = Path(data_dir)
        for fp in (d / "fingerprint.json", d.parent / "fingerprint.json"):
            try:
                env = (json.loads(fp.read_text()).get("numeric") or {}).get("env")
            except (OSError, ValueError):
                continue
            if isinstance(env, dict):
                return {**of(env), "source": str(fp)}
    return None


def mismatch(want: dict | None, have: dict | None = None) -> str | None:
    """Why this process cannot replay an episode played under `want` bit-identically (None: it can, or `want` is
    unknown)."""
    if want is None:
        return None
    have = have or current()
    diff = [k for k in KEYS if (want["env"].get(k) or None) != (have["env"].get(k) or None)]
    if not diff:
        return None
    now = ", ".join(f"{k}={have['env'].get(k)!r}" for k in diff)
    return (f"the episode was played in float mode {want['float_mode']} ({want.get('source', 'header')}) and this "
            f"process runs {have['float_mode']} ({now}): numpy / BLAS results differ by 1 ulp and the replay "
            f"diverges; run it with {hint(want)}")


def hint(want: dict) -> str:
    """The environment that restores `want`, as shell assignments."""
    if not want["env"]:
        return "env -u " + " -u ".join(KEYS)
    return " ".join(f"{k}='{v}'" for k, v in want["env"].items())


def child_environ(want: dict) -> dict:
    """This process's environment with the float settings of `want` (the others unset) and the restart guard."""
    env = taskspec.process_environ()
    for k in KEYS:
        env.pop(k, None)
    env.update(want["env"])
    env[REEXEC] = "1"
    return env


def ensure(want: dict | None, what: str) -> None:
    """Restart this process (os.execve, the same command line) under `want` when its float settings differ; numpy
    reads NPY_DISABLE_CPU_FEATURES only when it is imported, so the settings cannot change in place. A restarted
    process that still differs raises."""
    why = mismatch(want)
    if why is None:
        return
    if taskspec.setting("RO_FLOAT_REEXEC"):
        raise RuntimeError(f"{what}: still in the wrong float mode after a restart: {why}")
    print(f"{what}: restarting under the episode's float mode {want['float_mode']} ({want.get('source')})",
          file=sys.stderr, flush=True)
    argv = list(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])
    os.execve(sys.executable, [sys.executable, *argv[1:]], child_environ(want))


def parse_mode(argv: list) -> tuple[str, list]:
    """`--float-mode auto | portable | native | ignore` out of a command line (default auto: the recorded one)."""
    argv = list(argv)
    mode = "auto"
    if "--float-mode" in argv:
        i = argv.index("--float-mode")
        mode = argv[i + 1]
        del argv[i:i + 2]
    if mode not in ("auto", "ignore", *MODES):
        raise SystemExit(f"--float-mode must be auto, portable, native or ignore, not {mode!r}")
    return mode, argv


def wanted(mode: str, head: dict, data_dir) -> dict | None:
    """The float settings a replay entry point runs under: the recorded ones (auto), a forced mode, or None (ignore,
    or auto on an episode without a record: a warning)."""
    if mode == "ignore":
        return None
    if mode in MODES:
        return {**of_mode(mode), "source": "--float-mode"}
    want = recorded(head, data_dir)
    if want is None:
        print("warning: the episode records no float mode (core < 0.5.1, no fingerprint.json next to it): replaying "
              f"in this process's {current()['float_mode']} mode; a Run's world plays portable by default (pass "
              "--float-mode portable)", file=sys.stderr, flush=True)
    return want
