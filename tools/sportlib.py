"""What the tools share about sports (stdlib only, python >= 3.11): the declarations (sports/<sport>/sport.toml) and
the assembly of a task's simulator directory, which is what the generator writes into tasks/<id>/environment/sim and
what the golden replay and the checks run:

  <sim>/core/          the match core (one copy)
  <sim>/renderers/     the renderer plugins (the players' images), without renderers/presentation (spectators only)
  <sim>/metering/      think_proxy.py of players/metering (byte-identical; the core's launcher runs one per seat)
  <sim>/spectator/     broadcast_log.py of scripts/olympiad/broadcast (byte-identical; the spectator broadcast log)
  <sim>/sport/         the sport: sports/<sport>/ without tests/, golden/ and presentation/ (status "sport"), or the legacy
                       simulator files of [legacy] sim plus plugin.py, grade.py, sport.toml (status "wrapper")
  <sim>/bodies/        only for a sport that declares [arm] body: bodies/limits.py and bodies/<body>/body.toml (the
                       real robot's joint limits and their enforcement, bodies/limits.py)

A sport whose presentation.toml declares `players` (its players' images use the presentation scene, renderer rule 6)
also gets <sim>/sport/presentation/ (the declaration and, under assets/, its models' files with the declared meshes,
checked against their sha256 in renderers/presentation/*.json, with their licences) and <sim>/renderers/presentation/
(the code and manifests, without the lod/ store): offline, and part of source_sha with the rest of the sport.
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


def players_meshes(sport: str) -> str | None:
    """The meshes of the sport's players' presentation scene ("full" or a level of detail), None = spectators only."""
    p = SPORTS / sport / "presentation" / "presentation.toml"
    if not p.is_file():
        return None
    return (tomllib.loads(p.read_text()).get("presentation") or {}).get("players")


def _assets_module():
    """renderers/presentation/assets.py loaded by path (standard library only; the package needs numpy)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ro_presentation_assets",
                                                  REPO / "renderers" / "presentation" / "assets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bundle_presentation(sport: str, sim: Path) -> list[str]:
    """Copy the players' presentation of `sport` into the simulator directory `sim` (see the module docstring);
    returns the bundled model files (relative to <sim>/sport/presentation/assets)."""
    meshes = players_meshes(sport)
    src = SPORTS / sport / "presentation"
    dst = Path(sim) / "sport" / "presentation"
    shutil.copytree(src, dst, ignore=IGNORE)
    shutil.copytree(REPO / "renderers" / "presentation", Path(sim) / "renderers" / "presentation",
                    ignore=lambda dirpath, items: [x for x in items if x in ("__pycache__", "lod", "lod.py")
                                                   or x.endswith(".pyc")])
    decl = tomllib.loads((src / "presentation.toml").read_text())["presentation"]
    assets, out = _assets_module(), []
    for model in sorted({r["model"] for r in decl.get("robot", []) if not r["model"].startswith("./")}):
        out += assets.bundle(model, meshes, dst / "assets")
    return out


def assemble_sim(sport: str, out: Path, with_tests: bool = False) -> Path:
    """Write the simulator directory of `sport` to `out` (replaced); with_tests: also the sport's tests/ (checks)."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(REPO / "core", out / "core", ignore=IGNORE)
    shutil.copytree(REPO / "renderers", out / "renderers", ignore=lambda dirpath, items: [
        x for x in items if x in ("__pycache__", "README.md") or x.endswith(".pyc") or x.startswith("test_")
        or (Path(dirpath) == REPO / "renderers" and x == "presentation")])   # spectators only, like NOT_IN_SIM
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
    if players_meshes(sport) is not None:
        bundle_presentation(sport, out)
    if (d.get("arm") or {}).get("body"):
        copy_arm_limits(d["arm"]["body"], out / "bodies")
    if with_tests and (src / "tests").is_dir():
        shutil.copytree(src / "tests", dst / "tests", ignore=IGNORE)
    return out


def copy_arm_limits(body: str, dst: Path) -> Path:
    """The arm limits of `body` as a sport's simulator needs them (sport.toml [arm] body; bodies/limits.py)."""
    src = REPO / "bodies"
    (dst / body).mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "limits.py", dst / "limits.py")
    shutil.copy2(src / body / "body.toml", dst / body / "body.toml")
    return dst
