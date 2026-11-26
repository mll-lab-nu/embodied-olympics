"""The core's native modules (core 0.5.41): which one this process loaded, and from where.

The modules (core/native/*.c, built by core/native/build.py) make the reply path and some sports' world step faster with
exactly the results of the Python path (proofs: the native tests of the sports that use them, core/tests/test_fastenc.py,
test_fastdec.py, test_wire.py; tools/realtime/replay_identity.py over a whole recorded match). Where a module is
missing, switched off or stale, the Python path runs: the same results, only slower.

    load(name, package)   the module or None. Looked up as package.name (a working tree's build, next to its users)
                          and then as a top-level module (the sim images install them in site-packages:
                          tools/images/native/). Loaded only when its ABI is 1 and its SRC (the sha256 of the source it
                          was built from) equals core/native/<source>'s, when that file is here.
    note(name, status)    a user that could not start a loaded module records why (e.g. "python (no BLAS symbols)")
    report()              {"fastenc": "native" | "python", ...} for every module this process tried; final.json
                          `runtime.natives` (core/service.py)
    why()                 the reason per module that runs the Python path

Switches (environment, "0" = the Python path): EO_FASTENC (_ro_fastenc), EO_FASTDEC (_ro_fastdec, the seat's client),
EO_NATIVE_TRAJ (_ro_traj), EO_NATIVE_STEP (_ro_sslstep). docs/ENV.md lists them."""
from __future__ import annotations

import hashlib
import importlib
import os

from . import taskspec

SOURCES = {"_ro_fastenc": "fastenc.c", "_ro_fastdec": "fastdec.c", "_ro_traj": "traj.c", "_ro_sslstep": "sslstep.c",
           "_ro_pd": "pdstep.c"}
SWITCHES = {"_ro_fastenc": "EO_FASTENC", "_ro_fastdec": "EO_FASTDEC", "_ro_traj": "EO_NATIVE_TRAJ",
            "_ro_sslstep": "EO_NATIVE_STEP", "_ro_pd": "EO_NATIVE_PD"}
ABI = 1
HERE = os.path.dirname(os.path.abspath(__file__))
STATUS: dict[str, str] = {}
_MODS: dict[str, object] = {}


def switched_off(name: str) -> bool:
    return name in SWITCHES and (taskspec.setting(SWITCHES[name]) or "").strip() == "0"


def source_sha(name: str) -> str | None:
    """sha256 of core/native/<source> of this tree, or None when the source is not here."""
    try:
        with open(os.path.join(HERE, "native", SOURCES[name]), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except (OSError, KeyError):
        return None


def load(name: str, package: str | None = None):
    if name in _MODS:
        return _MODS[name]
    mod = None
    if switched_off(name):
        STATUS[name] = f"python ({SWITCHES[name]}=0)"
    else:
        found = None
        for full in ([f"{package}.{name}"] if package else []) + [name]:
            try:
                found = importlib.import_module(full)
                break
            except ImportError:
                continue
        want = source_sha(name)
        if found is None:
            STATUS[name] = "python (not built)"
        elif getattr(found, "ABI", None) != ABI:
            STATUS[name] = "python (other ABI)"
        elif want is not None and getattr(found, "SRC", None) != want:
            STATUS[name] = "python (built from another source)"
        else:
            mod, STATUS[name] = found, "native"
    _MODS[name] = mod
    return mod


def note(name: str, status: str):
    STATUS[name] = status
    if status != "native":
        _MODS[name] = None


def report() -> dict:
    return {k[4:]: ("native" if v == "native" else "python") for k, v in sorted(STATUS.items())}


def why() -> dict:
    return {k[4:]: v for k, v in sorted(STATUS.items()) if v != "native"}


def test_missing(what: str):
    """For the tests of the modules: `what` is not loaded here. With EO_NATIVES_REQUIRED=1 (the CI runs the core tests
    in the native sim image) that is an error; else the test reports itself skipped."""
    req = (taskspec.setting("EO_NATIVES_REQUIRED") or "").strip()
    if req == "1" or (req != "0" and os.path.isfile("/opt/eo-native/natives.json")):     # a native sim image
        raise AssertionError(f"{what} is not loaded ({why() or 'not tried'}); EO_NATIVES_REQUIRED=1")
    print(f"skipped: {what} not built here")
