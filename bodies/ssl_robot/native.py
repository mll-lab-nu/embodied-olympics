"""The SSL robot's native modules (core 0.5.41): _ro_traj (the move planner's bisection, trajectory.py) and _ro_sslstep
(the world's physics loop and step helpers, body.py, bodies/servo.py), built from core/native/ by core/native/build.py.

load(name) goes through core/natives.py (switches EO_NATIVE_TRAJ / EO_NATIVE_STEP, the source check, final.json
runtime.natives) when the core is next to this package, else imports the module directly (a tree without the core,
e.g. a seat's training kit). None = the Python path, with the same results."""
from __future__ import annotations

import importlib
import os

_SWITCH = {"_ro_traj": "EO_NATIVE_TRAJ", "_ro_sslstep": "EO_NATIVE_STEP"}


def _natives():
    try:
        from core import natives  # noqa: PLC0415
        return natives
    except ImportError:
        return None


def load(name: str):
    nat = _natives()
    if nat is not None:
        return nat.load(name, __package__)
    if (os.environ.get(_SWITCH[name]) or "").strip() == "0":
        return None
    try:
        mod = importlib.import_module(f"{__package__}.{name}")
    except ImportError:
        return None
    return mod if getattr(mod, "ABI", None) == 1 else None


def note(name: str, status: str):
    nat = _natives()
    if nat is not None:
        nat.note(name, status)
