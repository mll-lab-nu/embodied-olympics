#!/usr/bin/env python3
"""tools/stateless_check.py: the platform opponent carries nothing from one match to the next (framework v1 principle
B13, T18; next to the parity rows of tools/parity_check.py). A Fixed opponent is a stable reference only if a match
depends on its seed and nothing else: the same seed played alone and played after another match must be the same
match, step for step.

For every format with a platform opponent (core/testkit platform_formats) x opponent level x action level, a fresh
Python process (in the sport's image: the assembled sim, bounded container) plays the reference players

    1. seed S                 the match alone: the first one this process plays
    2. seed S' (S' != S)      another match in the same process
    3. seed S again           after another match

and records the world's state digest after every control step (realtime; turn: after every applied action) of 1 and 3.
The row passes when the two traces are identical; otherwise it names the first step that differs. A platform side is
rebuilt with each match (Sport.build), so what it can carry is process state: module globals, class attributes,
caches, the global random generators (random, numpy.random) instead of core.rng.stream(cfg, name), a policy object
kept at module level that learns or mutates. A failure says the process carried state from match 2 into match 3; the
built-in players of the seats play too, so it may also be theirs (the detail says which formats and levels fail).

Gate: core/parity.py GATE (the parity rows' gate): before its date a failing row is a warning (WARN, exit 0).

    python3 tools/stateless_check.py [SPORT ...] [--all] [--jobs N] [--steps K] [--json OUT]

[check] stateless_steps in sport.toml sets the steps per match (default: [check] parity_steps, else 1000; the turn
protocol: 40 actions). tools/check stage 2 runs it too (a `stateless:` row per format x level x action level).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEED, OTHER_SEED = 3, 11
DEFAULT_STEPS = 1000

# ---------------------------------------------------------------------------------------------- inside the image
# (python3 /out/run.py: /srv is the assembled sim, the working directory; core and the sport import from there)


class _Traced:
    """The sport with build() wrapped: every match it builds records its state digest after each step / action."""

    def __init__(self, sport, trace: list):
        self._sport, self._trace = sport, trace

    def __getattr__(self, name):
        return getattr(self._sport, name)

    def build(self, cfg):
        m = self._sport.build(cfg)
        trace = self._trace
        step, apply = getattr(m, "step", None), getattr(m, "apply", None)

        def traced_step(*a, **kw):
            r = step(*a, **kw)
            trace.append(m.state_digest())
            return r

        def traced_apply(*a, **kw):
            r = apply(*a, **kw)
            trace.append(m.state_digest())
            return r
        if getattr(self._sport, "protocol", None) == "turn":
            if apply is not None:
                m.apply = traced_apply
        elif step is not None:
            m.step = traced_step
        return m


def _play(sport, plugin, cfg, steps: int) -> list:
    from core import local  # noqa: PLC0415
    trace: list = []
    traced = _Traced(sport, trace)
    local.play(traced, cfg, local.make_players(traced, cfg, {s: "reference" for s in cfg.seats}, plugin=plugin),
               render=sport.protocol == "turn", plugin=plugin, max_steps=steps, max_actions=40)
    return trace


def compare(alone: list, between: list, after: list) -> dict:
    """The traces of seed S alone and after seed S' (and of S' itself) compared."""
    first = next((i for i, (a, b) in enumerate(zip(alone, after)) if a != b), None)
    if first is None and len(alone) != len(after):
        first = min(len(alone), len(after))
    return {"steps": len(alone), "steps_after": len(after), "other_seed_steps": len(between),
            "other_seed_differs": between[:len(alone)] != alone[:len(between)],
            "first_difference": first, "same": first is None}


def child(plugin: str, fmt: str, level: str, act: str, steps: int, sport=None, decl=None) -> dict:
    """One fresh process: S alone, S', S again; the two traces of S compared."""
    import dataclasses  # noqa: PLC0415

    from core import spec as spec_mod  # noqa: PLC0415
    from core.episode import load_plugin  # noqa: PLC0415
    from core.sport import MatchConfig  # noqa: PLC0415
    sport = sport if sport is not None else load_plugin(plugin)
    decl = decl if decl is not None else spec_mod.load(plugin)
    f = decl["formats"][fmt]
    lv = None if level in ("", "None") else int(level) if str(level).lstrip("-").isdigit() else level
    cfg = MatchConfig(sport=sport.name, format=fmt, seats=tuple(f["seats"]), seed=SEED,
                      first=(f.get("first") or [f["seats"][0]])[0], action_level=act, sides=f.get("sides"), level=lv)
    alone = _play(sport, plugin, cfg, steps)
    between = _play(sport, plugin, dataclasses.replace(cfg, seed=OTHER_SEED), steps)
    after = _play(sport, plugin, cfg, steps)
    return compare(alone, between, after)


def inner(plugin: str, out: str, steps: int | None = None) -> int:
    """All rows of one sport (each combination in a fresh child process) -> out (JSON rows)."""
    import subprocess  # noqa: PLC0415
    import traceback  # noqa: PLC0415

    from core import parity  # noqa: PLC0415
    from core import spec as spec_mod  # noqa: PLC0415
    from core.episode import load_plugin  # noqa: PLC0415
    from core.testkit import platform_formats, row  # noqa: PLC0415
    sport, decl = load_plugin(plugin), spec_mod.load(plugin)
    chk = decl.get("check") or {}
    steps = int(steps or chk.get("stateless_steps") or chk.get("parity_steps") or DEFAULT_STEPS)
    mode = parity.gate_mode()
    rows = []
    for fmt, f in platform_formats(decl, sport):
        for level in (f.get("levels") or [None]):
            for act in (decl.get("modes") or {}).get("action_levels", ["high"]):
                name = f"stateless:{fmt}:L{level}:{act}"
                try:
                    p = subprocess.run([sys.executable, __file__, "--child", plugin, fmt, str(level), act, str(steps)],
                                       capture_output=True, text=True, timeout=3600)
                    res = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else None
                except Exception:  # noqa: BLE001
                    res, p = None, None
                    err = traceback.format_exc()[-600:]
                if res is None:
                    detail = (p.stderr[-600:] if p is not None else err)
                    rows.append(row(name, False, f"did not run: {detail}"))
                    continue
                if res["same"]:
                    note = "" if res["other_seed_differs"] else " (the other seed played the same steps: weak check)"
                    rows.append(row(name, True, f"seed {SEED} alone = after seed {OTHER_SEED}, "
                                                f"{res['steps']} steps (turn: actions) identical{note}"))
                    continue
                detail = (f"seed {SEED} after seed {OTHER_SEED} differs from seed {SEED} alone from step "
                          f"{res['first_difference']} (of {res['steps']}): the process carried state from one match "
                          "to the next (the opponent's or a built-in player's module state, a global RNG, a cache)")
                if mode == "warn":
                    r = row(name, True, f"WARN until the parity gate ({parity.GATE}): " + detail)
                    r["warn"] = True
                    rows.append(r)
                else:
                    rows.append(row(name, False, detail))
    if not rows:
        rows.append(row("stateless", True, "no format with a platform opponent"))
    Path(out).write_text(json.dumps(rows, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------- on the host
RUN = """import sys
sys.path[:0] = ["/out", "/srv"]
import stateless_check
sys.exit(stateless_check.inner("/srv/sport/plugin.py", "/out/res.json", {steps}))
"""


def one(sport: str, steps: int | None = None) -> dict:
    """The stateless rows of one sport, run in its image."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check  # noqa: PLC0415
    try:
        r = check.in_image(sport, [], script=RUN.format(steps=repr(steps)), files=(str(Path(__file__).resolve()),))
        rows = r.rows or [{"name": "stateless ran", "ok": False, "detail": (r.stderr or r.stdout)[-800:]}]
    except Exception as exc:  # noqa: BLE001
        rows = [{"name": "stateless ran", "ok": False, "detail": f"{type(exc).__name__}: {exc}"}]
    return {"sport": sport, "rows": rows, "ok": all(x["ok"] for x in rows)}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--child"]:                          # inside the image: one fresh process, one combination
        plugin, fmt, level, act, steps = argv[1:6]
        sys.path.insert(0, "/srv")
        print(json.dumps(child(plugin, fmt, level, act, int(steps))))
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sportlib  # noqa: PLC0415
    ap = argparse.ArgumentParser()
    ap.add_argument("sports", nargs="*")
    ap.add_argument("--all", action="store_true", help="every sport (those without a platform opponent pass)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--steps", type=int, help="control steps per match (default: sport.toml [check])")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    sports = a.sports or ([p.name for p in sorted(sportlib.SPORTS.iterdir())
                           if (p / "sport.toml").exists() and not p.name.startswith("_")] if a.all else [])
    if not sports:
        ap.error("name sports or --all")
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        res = list(ex.map(lambda s: one(s, a.steps), sports))
    for r in res:
        for x in r["rows"]:
            tag = ("WARN" if x.get("warn") else "ok  ") if x["ok"] else "FAIL"
            print(f"{tag} {r['sport']} {x['name']}: {str(x['detail'])[:400]}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0 if all(r["ok"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
