"""What the tools share about sports (stdlib only, python >= 3.11): the declarations (sports/<sport>/sport.toml) and
the assembly of a task's simulator directory, which is what the generator writes into tasks/<id>/environment/sim and
what the golden replay and the checks run:

  <sim>/core/          the match core (one copy)
  <sim>/renderers/     the renderer plugins (the players' images), without renderers/presentation and renderers/sky
                       (spectators only)
  <sim>/metering/      think_proxy.py of players/metering (byte-identical; the core's launcher runs one per seat)
  <sim>/spectator/     broadcast_log.py of scripts/olympiad/broadcast (byte-identical; the spectator broadcast log)
  <sim>/sport/         the sport: sports/<sport>/ without tests/, golden/ and presentation/ (status "sport"), or the legacy
                       simulator files of [legacy] sim plus plugin.py, grade.py, sport.toml (status "wrapper")
"""
from __future__ import annotations

import re
import shutil
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPORTS = REPO / "sports"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")
NOT_IN_SIM = {"tests", "golden", "README.md", "presentation"}   # presentation/: spectator renders only
WRAPPER_FILES = ("plugin.py", "grade.py", "sport.toml")


def names() -> list[str]:
    return sorted(p.parent.name for p in SPORTS.glob("*/sport.toml"))


def decl(sport: str) -> dict:
    return tomllib.loads((SPORTS / sport / "sport.toml").read_text())


def image(sport: str) -> str:
    return decl(sport)["sport"]["image"]


def assemble_sim(sport: str, out: Path, with_tests: bool = False) -> Path:
    """Write the simulator directory of `sport` to `out` (replaced); with_tests: also the sport's tests/ (checks)."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(REPO / "core", out / "core", ignore=IGNORE)
    shutil.copytree(REPO / "renderers", out / "renderers", ignore=lambda dirpath, items: [
        x for x in items if x in ("__pycache__", "README.md") or x.endswith(".pyc") or x.startswith("test_")
        or (Path(dirpath) == REPO / "renderers" and x in ("presentation", "sky"))])   # spectators only, like NOT_IN_SIM
    (out / "metering").mkdir()
    shutil.copy2(REPO / "players" / "metering" / "think_proxy.py", out / "metering" / "think_proxy.py")
    (out / "spectator").mkdir()
    shutil.copy2(REPO / "scripts" / "olympiad" / "broadcast" / "broadcast_log.py", out / "spectator" / "broadcast_log.py")
    d, src = decl(sport), SPORTS / sport
    dst = out / "sport"
    if d["sport"].get("status") == "wrapper":
        legacy = REPO / d["legacy"]["sim"]
        drop = re.compile(d["legacy"].get("drop", "^$"))
        shutil.copytree(legacy, dst, ignore=lambda dirpath, items: [
            x for x in items if x == "__pycache__" or (Path(dirpath) == legacy and drop.match(x))])
        for f in WRAPPER_FILES:
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
    else:
        shutil.copytree(src, dst, ignore=lambda dirpath, items: [
            x for x in items if x in ("__pycache__",) or x.endswith(".pyc")
            or (Path(dirpath) == src and x in NOT_IN_SIM)])
    if with_tests and (src / "tests").is_dir():
        shutil.copytree(src / "tests", dst / "tests", ignore=IGNORE)
    return out
