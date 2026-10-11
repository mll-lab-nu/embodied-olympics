#!/usr/bin/env python3
"""Hidden official seeds of a sport (core 0.2.14, core/seeds.py; docs/framework_zh.md §6.4; CONTRIBUTING.md "Freeze").

    python3 tools/seeds.py new SPORT --count N [--from FILE] [--force]
        a fresh private set of N seeds (or the integers of FILE, a JSON document, in document order), kept OUTSIDE the
        repository in $RO_SEEDS_DIR/<sport>.hidden_seeds.json (default ~/.roboolympics/seeds; mode 0600); writes its public part
        sports/<sport>/seed_commitments.json and registers it in sport.toml [official.hidden_seeds] (sha256, count)
    python3 tools/seeds.py check SPORT [--private FILE]
        sport.toml registration = the public commitments; with the private set on this host (or FILE, e.g. a set
        published after the season), also private set = registration
    python3 tools/seeds.py resolve SPORT INDEX
        "SEED SALT" of entry INDEX (0-based) of the private set, after checking it is the registered one (the run
        scripts: --seed hidden:INDEX; scripts/olympiad/v02_run.sh run_seed)
    python3 tools/seeds.py show SPORT
        the public registration (no seeds)

The private set never enters git (.gitignore *.hidden_seeds.json; ci_checks/check-hidden-seeds.sh fails on any file
of the private schema in the repository). Keep a copy of it somewhere safe: without it the sport's official matches
cannot be run. Python >= 3.10 (tomllib, else tomli), standard library otherwise.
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
sys.path.insert(0, str(REPO))
from core import seeds  # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10 (the run hosts' system python)
    import tomli as tomllib


def seeds_dir() -> Path:
    return Path(os.environ.get("RO_SEEDS_DIR") or Path.home() / ".roboolympics" / "seeds")


def private_path(sport: str) -> Path:
    return seeds_dir() / f"{sport}.hidden_seeds.json"


def toml_path(sport: str) -> Path:
    return REPO / "sports" / sport / "sport.toml"


def registration(sport: str) -> dict | None:
    """sport.toml [official.hidden_seeds] + the public commitments, checked (ValueError if they disagree)."""
    off = tomllib.loads(toml_path(sport).read_text()).get("official") or {}
    hs = off.get("hidden_seeds")
    if not hs:
        return None
    pub = json.loads((REPO / "sports" / sport / seeds.COMMITMENTS).read_text())
    reg = {"sha256": hs.get("sha256"), "count": hs.get("count"), "commitments": pub.get("commitments")}
    seeds.registered(sport, reg)
    if pub.get("sha256") != reg["sha256"] or pub.get("sport") != sport:
        raise ValueError(f"{seeds.COMMITMENTS}: sport or sha256 differs from sport.toml")
    return reg


def load_private(sport: str, path: str | None = None) -> dict:
    p = Path(path) if path else private_path(sport)
    if not p.is_file():
        raise FileNotFoundError(f"the private seed set of {sport} is not on this host ({p}; set RO_SEEDS_DIR)")
    d = json.loads(p.read_text())
    seeds.check_private(d)
    if d["sport"] != sport:
        raise ValueError(f"{p} is the set of {d['sport']}, not {sport}")
    return d


def register(sport: str, pub: dict) -> None:
    """Write [official.hidden_seeds] (sha256, count) into sport.toml, right after [official] (replacing an old one)."""
    path = toml_path(sport)
    text = path.read_text()
    block = (f"[official.hidden_seeds]                 # registered hidden seed set (tools/seeds.py; public commitments: "
             f"{seeds.COMMITMENTS})\nsha256 = \"{pub['sha256']}\"\ncount = {pub['count']}\n")
    old = re.search(r"^\[official\.hidden_seeds\][^\n]*\n(?:(?!\[)[^\n]*\n)*", text, re.M)
    if old:
        text = text[:old.start()] + block + text[old.end():]
    else:
        off = re.search(r"^\[official\][^\n]*\n(?:(?!\[)[^\n]*\n)*", text, re.M)
        if off is None:
            text = text.rstrip("\n") + "\n\n[official]\n" + block
        else:
            body = off.group(0).rstrip("\n") + "\n"
            gap = off.group(0)[len(body):]
            text = text[:off.start()] + body + "\n" + block + gap + text[off.end():]
    path.write_text(text)
    tomllib.loads(path.read_text())          # still valid TOML


def ints(x) -> list[int]:
    if isinstance(x, bool):
        return []
    if isinstance(x, int):
        return [x]
    if isinstance(x, dict):
        return [i for v in x.values() for i in ints(v)]
    if isinstance(x, list):
        return [i for v in x for i in ints(v)]
    return []


def cmd_new(a) -> int:
    sport = a.sport
    if not toml_path(sport).is_file():
        sys.exit(f"no sports/{sport}/sport.toml")
    dest = private_path(sport)
    if dest.exists() and not a.force:
        sys.exit(f"{dest} exists (a registered set must not be replaced by accident); --force to replace it")
    created = datetime.date.today().isoformat()
    if a.from_file:
        got = list(dict.fromkeys(ints(json.loads(Path(a.from_file).read_text()))))
        if not got:
            sys.exit(f"no integers in {a.from_file}")
        import secrets
        priv = {"schema": seeds.PRIVATE, "sport": sport, "created": created,
                "seeds": [{"seed": s, "salt": secrets.token_hex(16)} for s in got]}
    else:
        if not a.count:
            sys.exit("--count N (or --from FILE)")
        dev = (tomllib.loads(toml_path(sport).read_text()).get("official") or {}).get("seeds", [])
        priv = seeds.new(sport, a.count, avoid=dev, created=created)
    pub = seeds.public(priv)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dest.parent, 0o700)
    tmp = dest.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(priv, f, indent=1)
        f.write("\n")
    tmp.replace(dest)
    (REPO / "sports" / sport / seeds.COMMITMENTS).write_text(json.dumps(pub, indent=1) + "\n")
    register(sport, pub)
    print(f"{sport}: {pub['count']} hidden seeds")
    print(f"  private (keep it, never commit it): {dest}")
    print(f"  public: sports/{sport}/{seeds.COMMITMENTS}, sport.toml [official.hidden_seeds] sha256 = {pub['sha256']}")
    print(f"  next: python3 tools/generate.py {sport}  (the tasks' verifier gets the registration)")
    return 0


def cmd_check(a) -> int:
    reg = registration(a.sport)
    if reg is None:
        print(f"{a.sport}: no hidden seed set registered (sport.toml [official.hidden_seeds])")
        return 0
    print(f"{a.sport}: registration ok ({reg['count']} seeds, sha256 {reg['sha256']})")
    try:
        priv = load_private(a.sport, a.private)
    except FileNotFoundError as e:
        print(f"  private set: {e}")
        return 0 if not a.private else 1
    ok = seeds.public(priv)["sha256"] == reg["sha256"]
    print(f"  private set: {'the registered one' if ok else 'NOT the registered one (sha256 differs)'}")
    return 0 if ok else 1


def cmd_resolve(a) -> int:
    reg = registration(a.sport)
    if reg is None:
        sys.exit(f"{a.sport}: no hidden seed set registered")
    seed, salt = seeds.resolve(load_private(a.sport), a.index, reg)
    print(seed, salt)
    return 0


def cmd_show(a) -> int:
    reg = registration(a.sport)
    print(json.dumps({k: reg[k] for k in ("sha256", "count")} if reg else None))
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("sport")
    n.add_argument("--count", type=int)
    n.add_argument("--from", dest="from_file")
    n.add_argument("--force", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("sport")
    c.add_argument("--private")
    r = sub.add_parser("resolve")
    r.add_argument("sport")
    r.add_argument("index", type=int)
    s = sub.add_parser("show")
    s.add_argument("sport")
    a = ap.parse_args(argv)
    try:
        return {"new": cmd_new, "check": cmd_check, "resolve": cmd_resolve, "show": cmd_show}[a.cmd](a)
    except (ValueError, FileNotFoundError, IndexError) as e:
        print(f"tools/seeds.py {a.cmd}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
