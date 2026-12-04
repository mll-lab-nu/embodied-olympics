#!/usr/bin/env python3
"""Hidden official seeds of a sport (core 0.2.14, core/seeds.py; docs/ARCHITECTURE.md §3; docs/DEVELOPING.md "Freeze a
sport"). The set is partitioned into cells, one per format x level (cells(): "<format>/L<level>" for a format with
levels, else "<format>"), each with its own seeds.

    python3 tools/seeds.py new SPORT --count N [--counts CELL=N,...] [--from FILE] [--force]
        a fresh private set (N seeds per cell; --counts overrides single cells), or the seeds of FILE: a JSON object
        {"<format>": [seeds] | {"<level>": [seeds]}} (fresh salts). Written OUTSIDE the repository to
        $RO_SEEDS_DIR/<sport>.hidden_seeds.json (mode 0600; official runs: the restricted directory of the official run
        host, docs/DEVELOPING.md); its public part to sports/<sport>/seed_commitments.json; the registration (sha256,
        counts per cell) to sport.toml [official.hidden_seeds]
    python3 tools/seeds.py add SPORT --counts CELL=N,... [--out FILE]
        new cells (e.g. a format added after the set was registered) in the registered private set: fresh seeds and
        salts for them, every other cell unchanged (its seeds, salts and commitments); the new set to FILE (default in
        place: keep the old one until the new registration lands), the commitments and the registration rewritten
    python3 tools/seeds.py check SPORT [--private FILE]
        registration = public commitments; with the private set on this host (or FILE), also private = registration
    python3 tools/seeds.py resolve TASK_DIR INDEX [--level L]
    python3 tools/seeds.py resolve SPORT INDEX --cell CELL
        "SEED SALT" of entry INDEX of the match's cell (a generated task: its format from tests/contract.json, the level
        from --level), after checking that the private set is the registered one. The run scripts use it for
        --seed hidden:INDEX (tools/olympiad/v02_run.sh run_seed); an offline replay of a hidden-seed episode takes
        the pair as RO_SEED / RO_SEED_SALT
    python3 tools/seeds.py show SPORT
        the public registration (no seeds)

Calibration pool (--pool calibration on new / check / show): a second hidden set per sport, for the opponent
calibration and the reference check (tools/check stage 5) only, never for an official match. The same cells, range
(core.seeds.SEED_RANGE), salts and commitments as the official set; its seeds are disjoint from the official set's
and from the public [official] seeds. Private part: $RO_SEEDS_DIR/<sport>.calibration_seeds.json (0600, "pool":
"calibration"); public part (its registration): sports/<sport>/calibration_commitments.json (sha256, counts,
commitments; not in sport.toml, so registering it moves no task release). tools/check reads it through
calibration_worlds(): the WORLD seeds (core.seeds.world_seed) of a cell's entries, never the seeds.

The private sets never enter git (.gitignore *.hidden_seeds.json, *.calibration_seeds.json;
tools/ci/check-hidden-seeds.sh fails on any file of the private schema in the repository). Python >= 3.10 (tomllib,
else tomli), standard library otherwise.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))
from core import seeds  # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10 (the run hosts' system python)
    import tomli as tomllib


def seeds_dir() -> Path:
    return Path(os.environ.get("RO_SEEDS_DIR") or Path.home() / ".roboolympics" / "seeds")


POOLS = ("official", "calibration")      # the official hidden set; the calibration set (tools/check stage 5)
CALIBRATION_COMMITMENTS = "calibration_commitments.json"   # sports/<sport>/<this>: the calibration set's registration


def private_path(sport: str, pool: str = "official") -> Path:
    return seeds_dir() / (f"{sport}.hidden_seeds.json" if pool == "official" else f"{sport}.{pool}_seeds.json")


def toml_path(sport: str) -> Path:
    return REPO / "sports" / sport / "sport.toml"


def decl(sport: str) -> dict:
    return tomllib.loads(toml_path(sport).read_text())


def cells(d: dict) -> list[str]:
    """The cells of a sport: per format (a preview format has none), "<format>/L<level>" for each level of a one-side format with levels (its
    own `levels`, else [official] levels when it has a scripted opponent; only those in [official] levels: a warm-up
    level has no official seeds), else "<format>" (as tools/olympiad/plan.py levels_of)."""
    out = []
    off = (d.get("official") or {}).get("levels")
    for name, f in (d.get("formats") or {}).items():
        if f.get("preview"):                   # a preview format has no official seeds
            continue
        lv = None
        one_side = len(set((f.get("sides") or {s: s for s in f.get("seats", [])}).values())) == 1
        if len(f.get("seats", [])) == 1 or (one_side and f.get("opponent")):   # one side (several seats: team_match)
            lv = f.get("levels") or (off if f.get("opponent") else None)
            if lv and off:
                lv = [x for x in lv if x in off]
        out += [f"{name}/L{int(x)}" for x in lv] if lv else [name]
    return out


def registration(sport: str) -> dict | None:
    """sport.toml [official.hidden_seeds] + the public commitments, checked (ValueError if they disagree)."""
    hs = (decl(sport).get("official") or {}).get("hidden_seeds")
    if not hs:
        return None
    pub = json.loads((REPO / "sports" / sport / seeds.COMMITMENTS).read_text())
    reg = {"sha256": hs.get("sha256"), "counts": dict(hs.get("counts") or {}), "cells": pub.get("cells")}
    seeds.registered(sport, reg)
    if pub.get("sha256") != reg["sha256"] or pub.get("sport") != sport:
        raise ValueError(f"{seeds.COMMITMENTS}: sport or sha256 differs from sport.toml")
    return reg


def calibration_registration(sport: str) -> dict | None:
    """sports/<sport>/calibration_commitments.json (the calibration set's public part), checked (ValueError when its
    commitments do not hash to its sha256 or its counts); None when the sport has registered none."""
    p = REPO / "sports" / sport / CALIBRATION_COMMITMENTS
    if not p.is_file():
        return None
    pub = json.loads(p.read_text())
    if pub.get("schema") != seeds.PUBLIC or pub.get("pool") != "calibration" or pub.get("sport") != sport:
        raise ValueError(f"sports/{sport}/{CALIBRATION_COMMITMENTS}: not the calibration commitments of {sport} "
                         f"(schema {seeds.PUBLIC}, pool calibration)")
    reg = {"sha256": pub.get("sha256"), "counts": dict(pub.get("counts") or {}), "cells": pub.get("cells")}
    seeds.registered(sport, reg)
    return reg


def pool_registration(sport: str, pool: str = "official") -> dict | None:
    return registration(sport) if pool == "official" else calibration_registration(sport)


def load_private(sport: str, path: str | None = None, pool: str = "official") -> dict:
    p = Path(path) if path else private_path(sport, pool)
    if not p.is_file():
        raise FileNotFoundError(f"the private {pool} seed set of {sport} is not on this host ({p}; set RO_SEEDS_DIR)")
    d = json.loads(p.read_text())
    seeds.check_private(d)
    if d["sport"] != sport:
        raise ValueError(f"{p} is the set of {d['sport']}, not {sport}")
    if d.get("pool", "official") != pool:
        raise ValueError(f"{p} is a {d.get('pool', 'official')} seed set, not the {pool} one")
    return d


def other_pool_seeds(sport: str, pool: str) -> set[int]:
    """The seeds of the sport's other pools present on this host (a new set avoids them: pools never share a seed)."""
    out = set()
    for other in POOLS:
        if other != pool and private_path(sport, other).is_file():
            d = load_private(sport, None, other)
            out |= {int(e["seed"]) for v in d["cells"].values() for e in v}
    return out


def calibration_worlds(sport: str, cell: str, n: int | None = None) -> list[tuple[str, int]]:
    """[(label, world seed)] of the first n entries (all by default) of a cell of the sport's calibration set, after
    checking that the private set on this host is the registered one: label "<cell>#<i>" (a public name), the world
    seed core.seeds.world_seed(sport, seed, salt), i.e. the world a hidden-seed match of that seed plays. The seeds and
    salts never leave this function. FileNotFoundError without the private set, ValueError without a registration
    or with another set, KeyError for a cell the set does not have."""
    reg = calibration_registration(sport)
    if reg is None:
        raise ValueError(f"{sport}: no calibration seed set registered (sports/{sport}/{CALIBRATION_COMMITMENTS})")
    priv = load_private(sport, None, "calibration")
    if seeds.public(priv)["sha256"] != reg["sha256"]:
        raise ValueError(f"{sport}: the private calibration set is not the registered one (sha256 differs)")
    if cell not in priv["cells"]:
        raise KeyError(f"{sport}: the calibration set has no cell {cell!r} ({', '.join(sorted(priv['cells']))})")
    entries = priv["cells"][cell][:n] if n is not None else priv["cells"][cell]
    return [(f"{cell}#{i}", seeds.world_seed(sport, e["seed"], e["salt"])) for i, e in enumerate(entries)]


def register(sport: str, pub: dict) -> None:
    """Write [official.hidden_seeds] (sha256, counts) into sport.toml, right after [official] (replacing an old one)."""
    path = toml_path(sport)
    text = path.read_text()
    counts = ", ".join(f'"{c}" = {n}' for c, n in pub["counts"].items())
    block = (f"[official.hidden_seeds]                 # registered hidden seed set (tools/seeds.py; public commitments: "
             f"{seeds.COMMITMENTS})\nsha256 = \"{pub['sha256']}\"\ncounts = {{ {counts} }}\n")
    old = re.search(r"^\[official\.hidden_seeds\][^\n]*\n(?:(?!\[)[^\n]*\n)*", text, re.M)
    if old:
        text = text[:old.start()] + block + "\n" + text[old.end():].lstrip("\n")
    else:
        off = re.search(r"^\[official\][^\n]*\n(?:(?!\[)[^\n]*\n)*", text, re.M)
        if off is None:
            text = text.rstrip("\n") + "\n\n[official]\n\n" + block
        else:
            body = off.group(0).rstrip("\n") + "\n"
            gap = off.group(0)[len(body):]
            text = text[:off.start()] + body + "\n" + block + gap + text[off.end():]
    path.write_text(text)
    tomllib.loads(path.read_text())          # still valid TOML


def from_file(sport: str, data, want: list[str]) -> dict:
    """{cell: [seeds]} from {"<format>": [seeds] | {"<level>": [seeds]}}."""
    out = {}
    for fmt, v in data.items():
        if isinstance(v, dict):
            for lv, ss in v.items():
                out[f"{fmt}/L{int(lv)}"] = [int(x) for x in ss]
        else:
            out[fmt] = [int(x) for x in v]
    extra = sorted(set(out) - set(want))
    if extra:
        raise ValueError(f"cells {extra} are not cells of {sport} ({want})")
    return out


def given_problem(given: dict, public=()) -> str | None:
    """Why given seeds ({cell: [int]}) cannot become a hidden set, None when they can: every hidden seed is in
    core.seeds.SEED_RANGE and none is a public seed of the sport, so a public dev seed (1, 2, 3, ...), a held-out
    diagnostic seed (e.g. 9101) or a practice world (1 000 000 + S) never enters the hidden pool. The seeds are never
    echoed (only counted)."""
    lo, hi = seeds.SEED_RANGE
    flat = [int(x) for v in given.values() for x in v]
    out = sum(not lo <= x <= hi for x in flat)
    if out:
        return f"hidden seeds are in {lo}..{hi}; {out} given seed(s) are not (dev, diagnostic or practice seeds)"
    pub = len(set(flat) & {int(x) for x in public})
    if pub:
        return f"{pub} given seed(s) are public seeds of the sport ([official] seeds)"
    return None


def cmd_new(a) -> int:
    sport, pool = a.sport, a.pool
    if not toml_path(sport).is_file():
        sys.exit(f"no sports/{sport}/sport.toml")
    dest = private_path(sport, pool)
    if dest.exists() and not a.force:
        sys.exit(f"{dest} exists (a registered set must not be replaced by accident); --force to replace it")
    d = decl(sport)
    want = cells(d)
    created = datetime.date.today().isoformat()
    public_seeds = list((d.get("official") or {}).get("seeds", []))
    others = other_pool_seeds(sport, pool)             # pools never share a seed (when the other set is on this host)
    if a.from_file:
        given = from_file(sport, json.loads(Path(a.from_file).read_text()), want)
        problem = given_problem(given, public_seeds)
        shared = len({int(x) for v in given.values() for x in v} & others)
        if shared and not problem:
            problem = f"{shared} given seed(s) are in another seed pool of the sport (pools never share a seed)"
        if problem:
            sys.exit(f"--from: {problem}")
        priv = seeds.from_seeds(sport, given, created)
    else:
        if not a.count and not a.counts:
            sys.exit("--count N (per cell), --counts CELL=N,... or --from FILE")
        counts = {c: a.count for c in want} if a.count else {}
        for item in filter(None, (a.counts or "").split(",")):
            c, _, n = item.partition("=")
            if c not in want:
                sys.exit(f"{c} is not a cell of {sport}: {want}")
            counts[c] = int(n)
        priv = seeds.new(sport, counts, avoid=[*public_seeds, *others], created=created)
    missing = sorted(set(want) - set(priv["cells"]))
    pub = seeds.public(priv)
    if pool != "official":
        priv["pool"] = pub["pool"] = pool
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dest.parent, 0o700)
    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(priv, f, indent=1)
        f.write("\n")
    tmp.replace(dest)
    if pool != "official":                             # the calibration set: its commitments file is its registration
        (REPO / "sports" / sport / CALIBRATION_COMMITMENTS).write_text(json.dumps(pub, indent=1) + "\n")
        print(f"{sport}: calibration seeds per cell {pub['counts']}" +
              (f" (none for {missing})" if missing else ""))
        print(f"  private (keep it on the check host, back it up, never commit it): {dest}")
        print(f"  public: sports/{sport}/{CALIBRATION_COMMITMENTS} sha256 = {pub['sha256']} (commit it)")
        print(f"  next: tools/check {sport} --stages 5  (the reference check plays these worlds)")
        return 0
    (REPO / "sports" / sport / seeds.COMMITMENTS).write_text(json.dumps(pub, indent=1) + "\n")
    register(sport, pub)
    print(f"{sport}: hidden seeds per cell {pub['counts']}" + (f" (no hidden seeds for {missing})" if missing else ""))
    print(f"  private (keep it on the official run host, back it up, never commit it): {dest}")
    print(f"  public: sports/{sport}/{seeds.COMMITMENTS}, sport.toml [official.hidden_seeds] sha256 = {pub['sha256']}")
    print(f"  next: python3 tools/generate.py {sport}  (the tasks' verifier gets the registration)")
    return 0


def add_cells(priv: dict, counts: dict, avoid=()) -> dict:
    """The private set with new cells (counts = {cell: n}, fresh seeds and salts, none of `avoid` nor of the set);
    every existing cell and entry unchanged, so their commitments and the matches already resolved from them stay.
    ValueError for a cell the set already has."""
    seeds.check_private(priv)
    have = sorted(set(counts) & set(priv["cells"]))
    if have:
        raise ValueError(f"the set already has cell(s) {have}: add only new cells (new --force replaces the set)")
    used = {int(e["seed"]) for v in priv["cells"].values() for e in v} | {int(x) for x in avoid}
    extra = seeds.new(priv["sport"], counts, avoid=used)["cells"]
    out = {**priv, "cells": {**priv["cells"], **extra}}
    seeds.check_private(out)
    return out


def cmd_add(a) -> int:
    """add SPORT --counts CELL=N,... [--out FILE]: new cells (e.g. a new format) in the registered private set; the
    other cells keep their seeds, salts and commitments. The new set goes to FILE (default: in place); the public
    commitments and the registration in the repository are rewritten (the set's sha256 changes)."""
    sport = a.sport
    reg = registration(sport)
    if reg is None:
        sys.exit(f"{sport}: no hidden seed set registered (tools/seeds.py new)")
    priv = load_private(sport)
    old_pub = seeds.public(priv)
    if old_pub["sha256"] != reg["sha256"]:
        sys.exit(f"{sport}: the private set on this host is not the registered one (sha256 differs)")
    d = decl(sport)
    want = cells(d)
    counts = {}
    for item in filter(None, (a.counts or "").split(",")):
        c, _, n = item.partition("=")
        if c not in want:
            sys.exit(f"{c} is not a cell of {sport}: {want}")
        counts[c] = int(n)
    if not counts:
        sys.exit("--counts CELL=N,...")
    public_seeds = list((d.get("official") or {}).get("seeds", []))
    new = add_cells(priv, counts, avoid=[*public_seeds, *other_pool_seeds(sport, "official")])
    new["created"] = f"{priv.get('created', '')} + {datetime.date.today().isoformat()} {','.join(sorted(counts))}"
    pub = seeds.public(new)
    if any(pub["cells"][c] != v for c, v in old_pub["cells"].items()):
        raise ValueError("an existing cell's commitments changed")
    dest = Path(a.out) if a.out else private_path(sport)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(new, f, indent=1)
        f.write("\n")
    tmp.replace(dest)
    (REPO / "sports" / sport / seeds.COMMITMENTS).write_text(json.dumps(pub, indent=1) + "\n")
    register(sport, pub)
    print(f"{sport}: added {counts}; hidden seeds per cell {pub['counts']}")
    print(f"  private (it replaces the registered set when this registration lands; never commit it): {dest}")
    print(f"  public: sports/{sport}/{seeds.COMMITMENTS} sha256 = {pub['sha256']} (commit it with sport.toml)")
    return 0


def cmd_check(a) -> int:
    reg = pool_registration(a.sport, a.pool)
    if reg is None:
        print(f"{a.sport}: no {a.pool} seed set registered (" + ("sport.toml [official.hidden_seeds])" if a.pool ==
              "official" else f"sports/{a.sport}/{CALIBRATION_COMMITMENTS})"))
        return 0
    print(f"{a.sport}: {a.pool} registration ok ({reg['counts']}, sha256 {reg['sha256']})")
    try:
        priv = load_private(a.sport, a.private, a.pool)
    except FileNotFoundError as e:
        print(f"  private set: {e}")
        return 0 if not a.private else 1
    ok = seeds.public(priv)["sha256"] == reg["sha256"]
    print(f"  private set: {'the registered one' if ok else 'NOT the registered one (sha256 differs)'}")
    return 0 if ok else 1


def task_cell(task: Path, level) -> tuple[str, str]:
    """(sport, cell) of a task's match at a level: from the generated package's tests/contract.json, else from the
    committed taskspec.json (a fresh clone: the same sport and format, both written from the task's declaration)."""
    f = task / "tests" / "contract.json"
    c = json.loads((f if f.is_file() else task / "taskspec.json").read_text())
    reg = registration(c["sport"])
    if reg is None:
        raise ValueError(f"{c['sport']}: no hidden seed set registered")
    cell = seeds.cell_of(c["format"], level, reg["cells"])
    if cell is None:
        raise ValueError(f"{c['sport']}: no hidden seeds for format {c['format']} at level {level}")
    return c["sport"], cell


def cmd_resolve(a) -> int:
    if any(Path(a.target, *f).is_file() for f in (("tests", "contract.json"), ("taskspec.json",))):
        sport, cell = task_cell(Path(a.target), a.level)
    else:
        sport, cell = a.target, a.cell
        if not cell:
            sys.exit(f"resolve SPORT INDEX needs --cell ({a.target} is no task directory: tasks/<task> holds a "
                     "taskspec.json)")
    reg = registration(sport)
    if reg is None:
        sys.exit(f"{sport}: no hidden seed set registered")
    seed, salt = seeds.resolve(load_private(sport), cell, a.index, reg)
    print(seed, salt)
    return 0


def cmd_show(a) -> int:
    reg = pool_registration(a.sport, a.pool)
    print(json.dumps({k: reg[k] for k in ("sha256", "counts")} if reg else None))
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("sport")
    n.add_argument("--count", type=int)
    n.add_argument("--counts")
    n.add_argument("--from", dest="from_file")
    n.add_argument("--force", action="store_true")
    n.add_argument("--pool", choices=POOLS, default="official")
    c = sub.add_parser("check")
    c.add_argument("sport")
    c.add_argument("--private")
    c.add_argument("--pool", choices=POOLS, default="official")
    r = sub.add_parser("resolve")
    r.add_argument("target")
    r.add_argument("index", type=int)
    r.add_argument("--level", type=int)
    r.add_argument("--cell")
    ad = sub.add_parser("add")
    ad.add_argument("sport")
    ad.add_argument("--counts", required=True)
    ad.add_argument("--out")
    s = sub.add_parser("show")
    s.add_argument("sport")
    s.add_argument("--pool", choices=POOLS, default="official")
    a = ap.parse_args(argv)
    try:
        return {"new": cmd_new, "add": cmd_add, "check": cmd_check, "resolve": cmd_resolve, "show": cmd_show}[a.cmd](a)
    except (ValueError, FileNotFoundError, IndexError, KeyError) as e:
        print(f"tools/seeds.py {a.cmd}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
