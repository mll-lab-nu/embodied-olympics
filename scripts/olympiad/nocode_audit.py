"""Moved to players/nocode/nocode_audit.py (v0.2 layout: the no-code restriction belongs to the players part). This shim keeps
`import nocode_audit` (with scripts/olympiad on sys.path) and `python3 scripts/olympiad/nocode_audit.py` working: it loads the moved
file under this module's name, so the old name IS the moved module. Generated tasks copy the moved file
(scripts/olympiad/modes.py)."""
import importlib.util as _u
import sys as _sys
from pathlib import Path as _P

_F = _P(__file__).resolve().parents[2] / "players" / "nocode" / "nocode_audit.py"
_spec = _u.spec_from_file_location(__name__, _F)
_mod = _u.module_from_spec(_spec)
_sys.modules[__name__] = _mod
_spec.loader.exec_module(_mod)
