#!/usr/bin/env python3
"""Build the core's native modules (core 0.5.41) for the running Python, or for another one's headers.

    python3 core/native/build.py [--include DIR] [--suffix .cpython-312-x86_64-linux-gnu.so] [--cc gcc] [--mjinc DIR]
                                 [--flat DIR] [--only NAME,...] [--strict]

Modules (plain C99 + the CPython API, no third-party build tool):
    _ro_fastenc   core/native/fastenc.c   a reply's seed scrub + JSON encoding in one pass (core/fastenc.py)
    _ro_fastdec   core/native/fastdec.c   the seat client's reply reader and copier (core/client.py)
    _ro_traj      core/native/traj.c      the SSL robot's move planner bisection (bodies/ssl_robot/trajectory.py)
    _ro_sslstep   core/native/sslstep.c   the SSL robot world's physics loop and helpers (bodies/ssl_robot, bodies/servo.py);
                                          needs MuJoCo's headers of the installed version (links nothing: the
                                          libmujoco the bindings loaded is opened at import)
    _ro_pd        core/native/pdstep.c    the library robots' joint PD step (bodies/control/native_pd.py; a sport
                                          opts in by importing it)

Default output: next to their Python users (core/ and bodies/ssl_robot/), for a working tree. --flat DIR writes them
all into one directory as top-level modules (the sim images install them in site-packages: tools/images/native/) and
writes DIR/natives.json (compiler, flags, each module's source sha256). --strict fails on any module that cannot be
built (the images: no silent Python fallback there); without it a missing MuJoCo header only skips _ro_sslstep.

Each module carries the sha256 of its source file (attribute SRC): core/natives.py loads a module only when that
matches the source next to the Python code, so a stale build takes the Python path. The Python path gives the same
results everywhere; the modules only make it faster.

Flags: -O2 with -ffp-contract=off (no fused multiply-add) and no -ffast-math; -fno-builtin-sin/cos/sincos/pow/cbrt
(gcc would merge cos(x), sin(x) into sincos() or inline pow/cbrt, whose last bits may differ from the libm calls
Python and numpy make). the native modules' tests (core/tests/test_fastenc.py, test_fastdec.py, the SSL robot's tests) check the
modules bit for bit against the Python path."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import sysconfig

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SSL = os.path.join(REPO, "bodies", "ssl_robot")
CTL = os.path.join(REPO, "bodies", "control")
CORE = os.path.dirname(HERE)
FLAGS = ["-O2", "-fPIC", "-shared", "-std=gnu99", "-ffp-contract=off", "-fno-fast-math", "-fno-builtin-sin",
         "-fno-builtin-cos", "-fno-builtin-sincos", "-fno-builtin-pow", "-fno-builtin-cbrt", "-Wall",
         "-Wno-unused-function", "-fno-strict-aliasing"]
# (source, module, default output directory, needs MuJoCo's headers)
UNITS = [("fastenc.c", "_ro_fastenc", CORE, False), ("fastdec.c", "_ro_fastdec", CORE, False),
         ("traj.c", "_ro_traj", SSL, False), ("sslstep.c", "_ro_sslstep", SSL, True),
         ("pdstep.c", "_ro_pd", CTL, False)]


def src_sha(src: str) -> str:
    with open(os.path.join(HERE, src), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include", default=sysconfig.get_paths()["include"])
    ap.add_argument("--suffix", default=sysconfig.get_config_var("EXT_SUFFIX"))
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    ap.add_argument("--flat", default=None, help="write every module into this directory (top-level modules)")
    ap.add_argument("--only", default=None, help="comma-separated module names (default: all)")
    ap.add_argument("--strict", action="store_true", help="fail when any selected module cannot be built")
    ap.add_argument("--mjinc", default=None, help="MuJoCo's include dir (default: the installed mujoco package's)")
    a = ap.parse_args(argv)
    if a.mjinc is None:
        try:
            import mujoco
            a.mjinc = os.path.join(os.path.dirname(mujoco.__file__), "include")
        except ImportError:
            pass
    only = set(a.only.split(",")) if a.only else None
    if only and only - {u[1] for u in UNITS}:
        print(f"unknown module(s): {sorted(only - {u[1] for u in UNITS})}", file=sys.stderr)
        return 2
    have_mj = bool(a.mjinc and os.path.isfile(os.path.join(a.mjinc, "mujoco", "mujoco.h")))
    rc, built = 0, {}
    for src, name, out_dir, needs_mj in UNITS:
        if only is not None and name not in only:
            continue
        extra = []
        if needs_mj:
            if not have_mj:
                print(f"no MuJoCo headers: {name} not built (the Python path runs)", flush=True)
                rc = rc or (1 if a.strict else 0)
                continue
            extra = ["-I", a.mjinc, "-ldl"]
        sha = src_sha(src)
        out = os.path.join(a.flat or out_dir, name + a.suffix)
        cmd = [a.cc, *FLAGS, f'-DRO_SRC_SHA256="{sha}"', "-I", a.include, os.path.join(HERE, src), "-o", out] + extra
        print(" ".join(cmd), flush=True)
        r = subprocess.call(cmd)
        if r:
            rc = rc or r
        else:
            built[name] = {"source": f"core/native/{src}", "sha256": sha, "file": os.path.basename(out)}
    if a.flat:
        try:
            cc = subprocess.run([a.cc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        except (OSError, IndexError):
            cc = a.cc
        with open(os.path.join(a.flat, "natives.json"), "w") as f:
            json.dump({"schema": "eo-natives/1", "cc": cc, "flags": FLAGS, "python_include": a.include,
                       "mujoco_include": a.mjinc if have_mj else None, "modules": built}, f, indent=1, sort_keys=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
