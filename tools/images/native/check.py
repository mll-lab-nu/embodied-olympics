"""Every native module of this image loads as the world loads it (core 0.5.41; tools/images/native/Dockerfile runs it
at build time, the CI and the Runner's preflight may run it again): importable as a top-level module, ABI 1, built from
the source recorded in /opt/eo-native/natives.json, _ro_sslstep opens the libmujoco the bindings load and numpy's
BLAS. Exit 1 (and the image build fails) when one does not.

    python3 /opt/eo-native/check.py [--json]"""
import glob
import importlib
import json
import os
import sys

MANIFEST = "/opt/eo-native/natives.json"
WANT = ("_ro_fastenc", "_ro_fastdec", "_ro_traj", "_ro_sslstep", "_ro_pd")


def main() -> int:
    man = json.load(open(MANIFEST))["modules"]
    out, bad = {}, []
    for name in WANT:
        try:
            m = importlib.import_module(name)
        except ImportError as exc:
            bad.append(f"{name}: {exc}")
            continue
        if getattr(m, "ABI", None) != 1:
            bad.append(f"{name}: ABI {getattr(m, 'ABI', None)}")
        if name not in man or getattr(m, "SRC", None) != man[name]["sha256"]:
            bad.append(f"{name}: SRC {getattr(m, 'SRC', None)} not the recorded source")
        out[name] = {"file": m.__file__, "src": getattr(m, "SRC", None)}
    if "_ro_sslstep" in out:
        import mujoco
        import numpy as np
        ns = importlib.import_module("_ro_sslstep")
        libs = sorted(glob.glob(os.path.join(os.path.dirname(mujoco.__file__), "libmujoco.so*")))
        if not (libs and ns.init(libs[0])):
            bad.append("_ro_sslstep: the loaded libmujoco could not be opened")
        blas = sorted(glob.glob(os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs", "*openblas*.so*")))
        if not any(ns.init_blas(lib, f"{p}cblas_ddot{s}", f"{p}cblas_dgemv{s}")
                   for lib in blas for p in ("scipy_", "") for s in ("64_", "")):
            bad.append("_ro_sslstep: numpy's BLAS symbols not found")
        out["mujoco"] = mujoco.__version__
    print(json.dumps({"ok": not bad, "modules": out, "bad": bad}) if "--json" in sys.argv else
          ("natives ok: " + ", ".join(out) if not bad else "natives FAILED:\n  " + "\n  ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
