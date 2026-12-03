"""The secret set of a Task and the hash scan of its seat and practice sidecar (design
review: no file hash of the reference player, the official opponents or private data may appear in a seat or a
sidecar).

The secret set of a sport: the files no seat and no practice sidecar may hold, by content:
  - private_official    every file of sport.toml [package] private_official (official opponents, hidden data,
                        references, graders, the training ground's fixed scenes)
  - reference_player    the reference player's module ([players] module, default builtin_players.py; the module of
                        [players] reference_class and of [modes.low] oracle_class)
  - reference_skill     [modes.low] reference (the platform's skill implementation), evaluator, boundary,
                        reference_results; private_data: the hidden requests ([modes.low.cases] hidden)
  - grader              the sport's grade hook ([sport] grade), for a sport with a public list
(the first category that names a file wins, in the order reference_player, reference_skill, private_data, grader,
private_official). No sidecar holds any of them (decided 10-21: practice shows public content only, not even the
official opponents as black boxes).
Files of fewer than MIN_BYTES bytes (an empty __init__.py) never count: their content says nothing.

What a seat holds: the files its Dockerfile copies into the image (the build context's COPY sources). What a sidecar
holds: the directory compose mounts into it. scan() hashes both and reports every file whose content is a secret
file's.

    python3 -m framework.task.secretset scan [TASK_DIR ...]    exit 1 on any hit (default: every task of tasks/)
    python3 -m framework.task.secretset show SPORT              the sport's secret set
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

def _task_dirs(*a, **k):
    from .listing import task_dirs  # noqa: PLC0415  (the one Tasks lister: no dot-entry)
    return task_dirs(*a, **k)


REPO = Path(__file__).resolve().parents[2]
SPORTS = REPO / "sports"
MIN_BYTES = 64


def _module_file(sport_dir: Path, ref: str | None) -> str | None:
    """"module:Class" or "module" -> the sport file of the module (posix, relative), if it exists."""
    if not ref:
        return None
    mod = ref.split(":", 1)[0].replace(".", "/")
    for cand in (f"{mod}.py", f"{mod}/__init__.py"):
        if (sport_dir / cand).is_file():
            return cand
    return None


def _expand(sport_dir: Path, rel: str) -> list[str]:
    p = sport_dir / rel
    if p.is_file():
        return [rel]
    if p.is_dir():
        return sorted(q.relative_to(sport_dir).as_posix() for q in p.rglob("*")
                      if q.is_file() and "__pycache__" not in q.parts and not q.name.endswith(".pyc"))
    return []


def secret_files(sport: str, d: dict) -> dict:
    """{file relative to sports/<sport>/: category} of the sport's secret set."""
    sd = SPORTS / sport
    out: dict = {}
    pl = d.get("players") or {}
    lo = ((d.get("modes") or {}).get("low") or {}) if isinstance((d.get("modes") or {}).get("low"), dict) else {}
    for ref in (pl.get("module", "builtin_players"), pl.get("reference_class"), lo.get("oracle_class")):
        f = _module_file(sd, ref)
        if f:
            out.setdefault(f, "reference_player")
    for key in ("reference", "evaluator", "boundary", "reference_results"):
        for f in _expand(sd, lo[key]) if lo.get(key) else []:
            out.setdefault(f, "reference_skill")
    hidden = ((lo.get("cases") or {}).get("hidden"))
    for f in _expand(sd, hidden) if hidden else []:
        out.setdefault(f, "private_data")
    grade = (d.get("sport") or {}).get("grade", "grade.py")
    if (sd / grade).is_file():
        out.setdefault(grade, "grader")
    pk = d.get("package") if isinstance(d.get("package"), dict) else None
    if pk is not None:
        sys.path.insert(0, str(REPO / "tools"))
        import gen_package  # noqa: E402  (tools/gen_package.py)
        man = gen_package.load_manifest(sd, d)
        pp = gen_package.sportlib.practice_player_dir(d) if gen_package.sportlib.retest_levels(d) else None
        for f, g in man["groups"].items():
            if g == "private_official" and not (pp and f.split("/", 1)[0] == pp):
                out.setdefault(f, "private_official")
        # (the practice player's directory, held by private_official when the sport has retest-only platform levels
        # so that no seat gets it, is no official opponent: its own sidecar holds it, framework/task/practice.py
        # checks it as the practice player's files)
    if pk is None:                       # no public list: the grader is not secret, only the categories above
        out = {f: c for f, c in out.items() if c != "grader"}
    return out


def sidecar_allowed(mode: str) -> tuple:
    """The secret categories a practice sidecar may hold: none. Decided 10-21 (SIDECAR rule 1): practice shows public
    content only, so the official opponents' files are never in a sidecar, not even to play them as black boxes
    (the "black_box" mount of 10-19/10-20 is gone; framework/task/practice.py checks the release)."""
    return ()


def public_files(sport: str, d: dict) -> list[str]:
    """The files the sport declares public: [package] shared_physics / public_practice and the sources of [seat]
    files. A secret file with the same content as one of them is a copy of public content (e.g. a robot model the
    reference skill keeps next to its code), not a secret."""
    sd = SPORTS / sport
    out = []
    pk = d.get("package") if isinstance(d.get("package"), dict) else None
    if pk is not None:
        sys.path.insert(0, str(REPO / "tools"))
        import gen_package  # noqa: E402
        out += [f for f, g in gen_package.load_manifest(sd, d)["groups"].items() if g != "private_official"]
    seat = d.get("seat") or {}
    for sec in [seat, *[v for v in seat.values() if isinstance(v, dict)]]:
        for rel in (sec.get("files") or {}).values():
            p = (sd / rel).resolve()
            if p.is_file():
                out.append(p.as_posix())
            elif p.is_dir():
                out += [q.as_posix() for q in p.rglob("*") if q.is_file() and "__pycache__" not in q.parts]
    return out


def secret_hashes(sport: str, d: dict) -> dict:
    """{sha256 hex: [(file, category)]} of the secret set (files of at least MIN_BYTES bytes whose content is not
    also declared public)."""
    sd = SPORTS / sport
    public = {hashlib.sha256((sd / f).read_bytes()).hexdigest() for f in public_files(sport, d)}
    out: dict = {}
    for f, cat in sorted(secret_files(sport, d).items()):
        b = (sd / f).read_bytes()
        h = hashlib.sha256(b).hexdigest()
        if len(b) < MIN_BYTES or h in public:
            continue
        out.setdefault(h, []).append((f, cat))
    return out


def files_of(root: Path) -> dict:
    """{path relative to root: sha256 hex} of every file under root (a file root: itself)."""
    root = Path(root)
    if root.is_file():
        return {root.name: hashlib.sha256(root.read_bytes()).hexdigest()}
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


_COPY = re.compile(r"^\s*(?:COPY|ADD)\s+((?:--\S+\s+)*)(.*)$", re.I)


def dockerfile_sources(dockerfile: Path) -> list[str]:
    """The build-context sources of a Dockerfile's COPY / ADD lines (not --from, not URLs)."""
    text = re.sub(r"\\[ \t]*\n", " ", dockerfile.read_text())
    out = []
    for line in text.splitlines():
        m = _COPY.match(line)
        if not m or "--from" in m.group(1):
            continue
        body = m.group(2).strip()
        srcs = (json.loads(body) if body.startswith("[") else body.split())[:-1]
        out += [s for s in srcs if "://" not in s]
    return out


def seat_contexts(task: Path) -> list[Path]:
    """The build contexts of the task's seat images (environment/seat for a multi-seat task, else environment)."""
    env = Path(task) / "environment"
    return [env / "seat"] if (env / "seat" / "Dockerfile").is_file() else [env]


def seat_image_files(task: Path) -> dict:
    """{context-relative path: sha256} of the files the seat image's Dockerfile copies (and the Dockerfile)."""
    out = {}
    for ctx in seat_contexts(task):
        df = ctx / "Dockerfile"
        out["Dockerfile"] = hashlib.sha256(df.read_bytes()).hexdigest()
        for src in dockerfile_sources(df):
            p = ctx / src
            for rel, h in files_of(p).items():
                out[(src.rstrip("/") + "/" + rel) if p.is_dir() else src] = h
    return out


def sidecar_mounts(task: Path) -> list[Path]:
    """The host directories compose mounts into the practice services (the task's environment-relative mounts)."""
    cf = Path(task) / "environment" / "docker-compose.yaml"
    if not cf.is_file():
        return []
    text, out, svc = cf.read_text(), [], None
    for line in text.splitlines():
        m = re.match(r"^  (\S[^:]*):\s*$", line)
        if m:
            svc = m.group(1)
            continue
        if svc and svc.startswith("practice"):
            mv = re.match(r"^\s+- \./([^:]+):", line)
            if mv:
                p = (Path(task) / "environment" / mv.group(1)).resolve()
                if p not in out:
                    out.append(p)
    return out


def sport_of(task: Path) -> str:
    t = Path(task)
    for f in (t / "taskspec.json", t / "environment" / "sim" / "taskspec.json"):
        if f.is_file():
            return json.loads(f.read_text())["sport"]
    raise ValueError(f"{task}: no taskspec.json")


def scan(task: Path, d: dict | None = None, mode: str | None = None) -> list[str]:
    """Every seat-image or sidecar file whose content is in the sport's secret set: [] = clean. A seat may hold
    none; a sidecar what the switch defaults.toml [practice] sidecar_mount allows (sidecar_allowed)."""
    import tomllib
    from . import defaults
    sport = sport_of(task)
    d = d or tomllib.loads((SPORTS / sport / "sport.toml").read_text())
    allowed = sidecar_allowed(mode or defaults.get("practice.sidecar_mount"))
    secret = secret_hashes(sport, d)
    hits = []
    for rel, h in sorted(seat_image_files(task).items()):
        for f, cat in secret.get(h, []):
            hits.append(f"seat image: {rel} = sports/{sport}/{f} ({cat})")
    for mount in sidecar_mounts(task):
        for rel, h in sorted(files_of(mount).items()):
            for f, cat in secret.get(h, []):
                if cat not in allowed:
                    hits.append(f"practice sidecar: {mount.name}/{rel} = sports/{sport}/{f} ({cat})")
    return hits


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[:1] == ["show"]:
        import tomllib
        s = argv[1]
        d = tomllib.loads((SPORTS / s / "sport.toml").read_text())
        for f, cat in sorted(secret_files(s, d).items()):
            print(f"{cat:17s} {f}")
        return 0
    if argv[:1] == ["scan"]:
        tasks = [Path(x) for x in argv[1:]] or _task_dirs(
            REPO / "tasks", need="task.toml", variants=True)
        bad = 0
        for t in tasks:
            hits = scan(t)
            if hits:
                bad = 1
                print(f"LEAK {t.name}:")
                for h in hits:
                    print(f"  {h}")
        print(f"secret-set scan: {len(tasks)} task(s), " + ("clean" if not bad else "LEAKS FOUND"))
        return bad
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
