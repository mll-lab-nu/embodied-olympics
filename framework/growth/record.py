"""A re-test Run's record as the growth analysis reads it (offline; credential files are never opened).

    final, events = load(run_dir)      world/final.json and the World's sport events (every dict in the `events`
                                       list of the episode's `event` rows, in order; world/episode.jsonl or its
                                       .zst copy (runjob --keep-root compresses it on the cluster): only the lines
                                       that are event rows are parsed)
    features(sport, final, events, seat)   sports/<sport>/retest_metrics.py features(), {} when the sport has none
The per-sport metric module imports nothing of the framework (sport isolation): it gets plain dicts.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

from . import config as C

EVENT_NEEDLE = b'"ev": "event"'
_MODS: dict = {}


def _lines(ep: Path):
    if ep.is_file():
        with open(ep, "rb") as f:
            yield from f
        return
    z = Path(str(ep) + ".zst")
    if z.is_file() and shutil.which("zstd"):
        p = subprocess.Popen(["zstd", "-q", "-dc", "--long=27", str(z)], stdout=subprocess.PIPE)
        try:
            yield from p.stdout
        finally:
            p.stdout.close()
            p.wait()


def events_of(run_dir: Path) -> list[dict]:
    out = []
    for line in _lines(Path(run_dir) / "world" / "episode.jsonl"):
        if EVENT_NEEDLE not in line[:160]:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("ev") != "event":
            continue
        out += [e for e in row.get("events") or [] if isinstance(e, dict)]
    return out


def load(run_dir, events: bool = True) -> tuple[dict, list]:
    rd = Path(run_dir)
    try:
        final = json.loads((rd / "world" / "final.json").read_text())
    except (OSError, ValueError):
        final = {}
    return final, (events_of(rd) if events else [])


def metrics_module(sport: str):
    if sport in _MODS:
        return _MODS[sport]
    f = C.SPORTS / sport / "retest_metrics.py"
    mod = None
    if f.is_file():
        spec = importlib.util.spec_from_file_location(f"retest_metrics_{sport}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    _MODS[sport] = mod
    return mod


def features(sport: str, final: dict, events: list, seat: str) -> dict:
    mod = metrics_module(sport)
    if mod is None or not hasattr(mod, "features"):
        return {}
    return mod.features(final, events, seat) or {}


def needs_events(sport: str) -> bool:
    mod = metrics_module(sport)
    return bool(getattr(mod, "NEEDS_EVENTS", True)) if mod else False
