#!/usr/bin/env python3
"""One match of a sport's built-in players, in this process (core/local.py: no Docker, no HTTP, no wall clock).
The quickest look at a sport on a laptop: the same world, action layer, referee and episode log as a live match.

    python3 tools/play_local.py SPORT [--format F] [--seed N] [--level high|low] [--players NAME[,NAME...]]
                                [--opponent-level N] [--out DIR] [--no-render]
    python3 tools/play_local.py SPORT --replay DIR     replay DIR's episode in a fresh process and compare

SPORT is a directory under sports/ (e.g. hello). --players names one built-in player per seat in seat order (the
sport's Sport.players(); default: its reference, `reference` where it has one). --out keeps the episode
(DIR/episode.jsonl, DIR/local_result.json). --replay DIR replays that episode (python3 -m core.episode, a fresh
process) and prints "replay matches" when its state_sha equals local_result.json's digest (exit 0), else "replay
differs" (exit 1). --no-render skips the camera images (only for players that do not look at them: e.g. `random`).
Rendering uses MuJoCo's default GL backend; on a machine without a display set MUJOCO_GL=egl (a GPU driver or Mesa
EGL), or MUJOCO_GL=osmesa where EGL is missing (Debian / Ubuntu: libosmesa6). The tool says so when GL fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "framework"))       # skilleval: the image's /opt/eo-sim/skilleval (two-mode sports)
# the match's worker processes (core/workers.py: the platform seat's program, renderers) load the sport afresh and
# need the same two entries (soccer_ssl's skill_api imports skilleval)
os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (str(REPO), str(REPO / "framework"),
                                                       os.environ.get("PYTHONPATH")) if x)

from core import local, spec as spec_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402


def _kit_alias():
    """sports/_kit importable as `kit`, as the image mounts it at /opt/eo-sim/kit (sports that use the shared kit)."""
    import importlib.util
    if "kit" in sys.modules or not (REPO / "sports" / "_kit" / "__init__.py").is_file():
        return
    spec = importlib.util.spec_from_file_location("kit", REPO / "sports" / "_kit" / "__init__.py",
                                                  submodule_search_locations=[str(REPO / "sports" / "_kit")])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kit"] = mod
    spec.loader.exec_module(mod)


def gl_hint(e: BaseException) -> str | None:
    """One line for a GL start-up failure (no display, no EGL / OSMesa library), else None."""
    msg = f"{type(e).__name__}: {e}"
    if not any(w in msg for w in ("OpenGL", "glGetError", "EGL", "OSMesa", "osmesa", "GLFW", "mjr_makeContext")):
        return None
    gl = os.environ.get("MUJOCO_GL", "")
    if gl == "osmesa":
        return ("play_local: MUJOCO_GL=osmesa could not load the OSMesa library (Debian / Ubuntu: sudo apt-get install "
                "libosmesa6 libgl1); MUJOCO_GL=egl works where a GPU driver or Mesa EGL is installed")
    if gl == "egl":
        return ("play_local: MUJOCO_GL=egl found no usable EGL (a GPU driver or Mesa EGL: libegl1); MUJOCO_GL=osmesa "
                "is the fallback (libosmesa6)")
    return ("play_local: rendering found no OpenGL context (no display?): run again with MUJOCO_GL=egl in front (a GPU "
            "driver or Mesa EGL), or MUJOCO_GL=osmesa where EGL is missing (libosmesa6)")


def replay(sport: str, d: Path) -> int:
    """Replay DIR's episode in a fresh process (core.episode) and compare its state_sha with local_result.json."""
    import subprocess  # noqa: PLC0415
    res_p = d / "local_result.json"
    if not res_p.is_file() or not (d / "episode.jsonl").is_file():
        print(f"play_local: {d}: no episode.jsonl / local_result.json (play with --out {d} first)", file=sys.stderr)
        return 2
    want = json.loads(res_p.read_text()).get("digest")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / "framework"),
                                                       str(REPO / "sports" / sport)]))
    r = subprocess.run([sys.executable, "-m", "core.episode", str(REPO / "sports" / sport / "plugin.py"), str(d)],
                       cwd=str(REPO), env=env, capture_output=True, text=True)
    got = None
    for line in reversed(r.stdout.strip().splitlines()):
        try:
            got = json.loads(line).get("state_sha")
            break
        except ValueError:
            continue
    if r.returncode != 0 or got is None:
        print(f"play_local: the replay failed (exit {r.returncode}): {(r.stderr.strip().splitlines() or [''])[-1]}",
              file=sys.stderr)
        return 2
    if got == want:
        print(f"replay matches: state_sha {got} = local_result.json digest (bit for bit)")
        return 0
    print(f"replay differs: state_sha {got}, local_result.json digest {want}")
    return 1


def main(argv=None) -> int:
    try:
        return _main(argv)
    except Exception as e:  # noqa: BLE001  (only GL start-up failures get a hint; the rest is raised as it was)
        hint = gl_hint(e)
        if hint is None:
            raise
        sys.unraisablehook = lambda *_: None      # MuJoCo's half-built Renderer complains again at exit
        print(hint, file=sys.stderr)
        return 2


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sport")
    ap.add_argument("--format", help="a format of sport.toml [formats] (default: the first)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--level", default="high", help="action level: high (Athlete) or low (Engineer)")
    ap.add_argument("--players", help="built-in player names, one per seat in seat order")
    ap.add_argument("--opponent-level", type=int, help="the platform's scripted opponent level in a match format "
                    "(default: the sport's own default)")
    ap.add_argument("--out", help="keep the episode in this directory")
    ap.add_argument("--no-render", action="store_true", help="no camera images (players that do not look)")
    ap.add_argument("--replay", metavar="DIR", help="replay the episode kept in DIR and compare with its result")
    a = ap.parse_args(argv)
    sdir = REPO / "sports" / a.sport
    plugin = str(sdir / "plugin.py")
    if not Path(plugin).is_file():
        ap.error(f"no sport {a.sport!r} (sports/{a.sport}/plugin.py)")
    if a.replay:
        return replay(a.sport, Path(a.replay).resolve())
    sys.path.insert(0, str(sdir))
    _kit_alias()
    decl = spec_mod.load(plugin)
    formats = decl.get("formats") or {}
    fmt = a.format or next(iter(formats), None)
    if fmt not in formats:
        ap.error(f"format {fmt!r}: one of {sorted(formats)}")
    f = formats[fmt]
    sport = load_plugin(plugin)
    seats = tuple(f["seats"])
    table = sport.players()
    if a.players:
        names = a.players.split(",")
        if len(names) == 1:
            names = names * len(seats)
    else:
        default = "reference" if "reference" in table else next(iter(table))
        names = [default] * len(seats)
    if len(names) != len(seats) or any(n not in table for n in names):
        ap.error(f"--players: {len(seats)} name(s) of {sorted(table)}")
    cfg = MatchConfig(sport=sport.name, format=fmt, seats=seats, seed=a.seed, first=(f.get("first") or [seats[0]])[0],
                      action_level=a.level, sides=f.get("sides"), level=a.opponent_level)
    players = local.make_players(sport, cfg, dict(zip(seats, names)), plugin=plugin)
    r = local.play(sport, cfg, players, data=a.out, render=not a.no_render, plugin=plugin)
    keep = {k: r.get(k) for k in ("scores", "winner", "decided_by", "ranking", "k", "digest") if k in r}
    print(json.dumps({"sport": a.sport, "format": fmt, "seed": a.seed, "players": dict(zip(seats, names)), **keep},
                     indent=1, default=str))
    if a.out:
        print(f"episode: {Path(a.out) / 'episode.jsonl'} (replay it and compare: python3 tools/play_local.py {a.sport} "
              f"--replay {a.out})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
