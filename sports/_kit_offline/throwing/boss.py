"""The BOSS's data, offline: the table and the wind specialists of a throwing event's BOSS (sports/<event>/boss.json,
boss_techniques.json). The BOSS itself, the runtime, is the event's private module sports/<event>/boss.py (its
docstring says what it does with them); this module imports it from next to the plugin (TABLE, SPECIALIST_FILE,
candidates, shifted, trial), so the table holds exactly what the BOSS throws.

    python3 -m kit_offline.throwing.boss sports/<event>/plugin.py all --ways DIR [--gens G] [--workers N]
does it all (hours): every SPECIALISTS search, one after the other (`search NAME --ways DIR` runs one, to run them
apart), then `table --ways DIR`: the specialists (DIR/<name>.json: each search's way, its last technique) into
boss_techniques.json and the table of every candidate into boss.json (`table` alone keeps boss_techniques.json). The
searches keep under the whole-body power cap (optimize.Guard); the table leaves out every candidate (a technique with
its release shifted) whose trial goes over it (kit.throwing.world.POWER_CAP_KW: a shift moves the power a little; the
power does not depend on the wind, and the BOSS lets go exactly when it plans), so the BOSS never throws one. After a
change of the techniques or the rules: `all`; the sport's test test_boss_table_is_the_simulators says when.
Offline tooling: never in a simulator, a seat or a practice sandbox (sports/_kit_offline/__init__.py has the run line).
"""
from __future__ import annotations

import argparse
import importlib
import itertools
import json
import multiprocessing as mp
import os
import sys

import numpy as np

from kit.throwing import technique

SHIFTS_MS = tuple(range(-10, 21, 2))    # each technique's release shifted by these (ms): the release angle changes
GRID = {"wind_x": tuple(x / 2 for x in range(-10, 11)),            # m/s along the runway (+ = tail wind)
        "wind_y": (-5.0, 0.0, 5.0)}                                # across it (little effect)
SIGMA = 0.08                              # a specialist's search: CMA-ES step from its start (a local refinement)
SPECIALISTS = {                           # name: (wind along the runway m/s, start: a technique, its release shift ms)
    "still_standing": (0.0, "standing", 0), "still_level3": (0.0, "level3", 0),   # (standing is level3_bold since
    # 10-22: still_level3_bold started where still_standing does and found the same technique; 10-23: from level3)
    "head1.25": (-1.25, "standing", 0), "head2.5": (-2.5, "standing", 0), "head3.5": (-3.5, "standing", 0),
    "head4.5": (-4.5, "standing", 0), "head5.0": (-5.0, "standing", 0),
    "tail0.75": (0.75, "level3", 10), "tail1.5": (1.5, "level3", 10), "tail2.25": (2.25, "level3", 15),
    "tail3.0": (3.0, "level3", 15), "tail3.0_level2": (3.0, "level2", 10), "tail3.75": (3.75, "level3", 15),
    "tail4.5": (4.5, "level3", 15), "tail5.0": (5.0, "level3", 15)}


def runtime(plugin: str):
    """The event's BOSS module, sports/<event>/boss.py next to the plugin, as the plugin imports it (its directory first
    on sys.path, as core.episode.load_plugin puts it)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(plugin)))
    return importlib.import_module("boss")


_W = _EV = _CANDS = _B = None


def _init(plugin: str, data: dict) -> None:
    global _W, _EV, _CANDS, _B
    from core.episode import load_plugin
    from kit.throwing.world import PowerMeter, World
    _EV = load_plugin(plugin).ev
    _W = World(_EV)
    _W.power = PowerMeter(_W.vadr)
    _B = runtime(plugin)
    _CANDS = [_B.shifted(t, s).commands(_EV.robot) for _, s, t in _B.candidates(_EV, data)]


def _mark(job) -> tuple[float, bool]:
    """A candidate's mark in a wind (0: not valid) and whether its trial went over the power cap."""
    from kit.throwing.sport import judge
    from kit.throwing.world import POWER_CAP_KW
    c, wx, wy = job
    mark = judge(_EV, _B.trial(_W, *_CANDS[c], (wx, wy, 0.0), 0.0))[0] or 0.0
    p = _W.power.summary()
    return mark, any(p[k + "_kw"] > cap for k, cap in POWER_CAP_KW.items())


def table(plugin: str, workers: int, ways: str | None = None) -> None:
    """The specialists from the ways in `ways` (if given) into boss_techniques.json; every candidate's mark over the
    grid (0: not valid) into boss.json, but the candidates over the power cap (left out)."""
    from core.episode import load_plugin
    here, b = os.path.dirname(os.path.abspath(plugin)), runtime(plugin)
    spec = os.path.join(here, b.SPECIALIST_FILE)
    if ways:
        found = {}
        for name in SPECIALISTS:
            way = technique.load(os.path.join(ways, name + ".json")) if os.path.exists(
                os.path.join(ways, name + ".json")) else {}
            if way:
                found[name] = way[list(way)[-1]]
                print(f"{name}: {list(way)[-1].split('_', 1)[1]} m in its wind {SPECIALISTS[name][0]:+.1f} m/s")
            else:
                print(f"{name}: no valid technique found")
        technique.dump(spec, found)
    ev = load_plugin(plugin).ev
    specialists = technique.load(spec) if os.path.exists(spec) else {}
    names = sorted(ev.techniques) + sorted(specialists)
    data = {"candidates": [[n, s] for n in names for s in SHIFTS_MS], "specialists": specialists}
    grid = list(itertools.product(GRID["wind_x"], GRID["wind_y"]))
    jobs = [(c, *g) for c in range(len(data["candidates"])) for g in grid]
    with mp.Pool(workers, initializer=_init, initargs=(plugin, data)) as pool:
        res = pool.map(_mark, jobs, chunksize=4)
    over = {c for (c, _, _), (_, o) in zip(jobs, res) if o}
    if over:
        print(f"over the power cap, left out: {len(over)} of {len(data['candidates'])} candidates:",
              " ".join(f"{n}{s:+d}" for n, s in (data["candidates"][c] for c in sorted(over))))
    keep = [c for c in range(len(data["candidates"])) if c not in over]
    data["candidates"] = [data["candidates"][c] for c in keep]
    rows = [[m for m, _ in res[c * len(grid):(c + 1) * len(grid)]] for c in keep]
    head = {"command": f"python3 -m kit_offline.throwing.boss sports/{ev.name}/plugin.py table", "grid": GRID,
            "candidates": data["candidates"]}
    with open(os.path.join(here, b.TABLE), "w") as f:      # one candidate's marks per line
        f.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in head.items()))
        f.write(',\n "marks": [\n' + ",\n".join("  " + json.dumps([round(m, 2) for m in r]) for r in rows) + "]\n}\n")
    best = np.array(rows).max(axis=0)
    print(f"{b.TABLE}: {len(rows)} candidates x {len(grid)} winds; some candidate valid in {(best > 0).mean():.3f} of "
          f"them; the best mark per wind along the runway (wind_y 0): "
          + " ".join(f"{wx:+g}:{m:.1f}" for (wx, wy), m in zip(grid, best) if wy == 0.0))


def search(plugin: str, name: str, ways: str, gens: int, workers: int, hours: float | None = None,
           start_from: str | None = None) -> None:
    """One SPECIALISTS search (optimize.py --wind WX 0 --exact --sigma SIGMA from its start), its way written to
    ways/<name>.json; `gens` generations or `hours` of wall clock. start_from (FILE:NAME): start from that technique,
    its release not shifted, instead of the SPECIALISTS start."""
    from kit_offline.throwing import optimize
    wx, start, shift = SPECIALISTS[name]
    here = os.path.dirname(os.path.abspath(plugin))
    os.makedirs(ways, exist_ok=True)
    optimize._init(plugin, (wx, 0.0), True)
    if start_from:
        path, start = start_from.rsplit(":", 1)
        shift = 0
    tech = technique.load(path if start_from else os.path.join(here, "techniques.json"))[start]
    x0 = optimize.x_of(optimize._SEARCH, runtime(plugin).shifted(tech, shift))
    way = optimize.run(plugin, x0, gens, workers, SIGMA, wind=(wx, 0.0), way_path=os.path.join(ways, name + ".json"),
                       exact=True, hours=hours)
    print(f"{name}: {way[-1][0]:.2f} m" if way else f"{name}: no valid technique")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plugin")
    ap.add_argument("what", choices=("all", "search", "table"))
    ap.add_argument("name", nargs="?", help="search: the SPECIALISTS entry")
    ap.add_argument("--ways", help="the searches' ways (DIR/<name>.json)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--gens", type=int, default=1500)
    ap.add_argument("--hours", type=float, help="search: stop each search after this many hours (wall clock)")
    ap.add_argument("--start", metavar="FILE:NAME", help="search: start from this technique (not shifted)")
    a = ap.parse_args()
    if a.what in ("all", "search") and not a.ways:
        raise SystemExit("--ways DIR: where the searches write their ways")
    for name in (SPECIALISTS if a.what == "all" else [a.name] if a.what == "search" else []):
        search(a.plugin, name, a.ways, a.gens, a.workers, a.hours, a.start)
    if a.what != "search":
        table(a.plugin, a.workers, a.ways)


if __name__ == "__main__":
    main()
