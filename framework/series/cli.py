"""eo series: the Continual series driver (tools/continual/series.py) as a subcommand of `eo`.

    eo series check  SERIES.json
    eo series plan   SERIES.json
    eo series run    SERIES.json --state DIR [...]
    eo series status --state DIR [--json]
    eo series retry  --state DIR --match K [--note TEXT]

Every argument after `series` goes to the driver unchanged (its own parser prints `eo series --help`); its exit codes
are the command's.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

DRIVER = Path(__file__).resolve().parents[2] / "tools" / "continual" / "series.py"


def _driver():
    """tools/continual/series.py, loaded once under its own module name `series`."""
    mod = sys.modules.get("series")
    if mod is not None and Path(getattr(mod, "__file__", "") or "").resolve() == DRIVER:
        return mod
    spec = importlib.util.spec_from_file_location("series", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["series"] = mod
    spec.loader.exec_module(mod)
    return mod


def _run(a) -> int:
    return _driver().main(list(a.rest), prog="eo series")


def register(sub) -> None:
    p = sub.add_parser("series", add_help=False, prefix_chars="\0",
                       help="a Continual series: check | plan | run | status | retry (eo series --help)")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(f=_run)
