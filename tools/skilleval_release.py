#!/usr/bin/env python3
"""The two-mode declaration check as this release reads it: framework/skilleval/declare.py's rows, with its "hidden
and public files exist" row replaced for a tree that does not carry the skill diagnostic's hidden requests (they are
withheld from this release; the public practice requests ship). The replaced row checks the public practice file's
content and names only what the tree contains: a withheld file is said to be withheld, never named by its path.

    python3 tools/skilleval_release.py SPORT_DIR ...      print the rows, exit 1 on a failure

Use it in place of `python3 framework/skilleval/declare.py SPORT_DIR` on this release: declare.py is part of every
simulator (its bytes are in each Task's release), so its own row keeps naming the declared hidden file until the next
lock revision. Standard library only; it runs from the checkout (tools/) and from a check's assembled simulator
(tools/sportlib.py assemble_sim with_tests copies it to <sim>/sport/tests/), where it finds the simulator's own
skilleval/ (declare.py, cases.py)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HIDDEN_WITHDRAWN = ("the hidden requests of the optional skill diagnostic are not distributed with this release "
                    "(the public practice requests are)")
ROW = "[modes.low.cases] hidden and public files exist"


def _skilleval_dir() -> Path:
    """framework/skilleval of the checkout (this file in tools/), else the assembled simulator's skilleval/ (this
    file in <sim>/sport/tests/)."""
    here = Path(__file__).resolve().parent
    for d in (here.parent / "framework" / "skilleval", here.parents[1] / "skilleval"):
        if (d / "cases.py").is_file():
            return d
    raise FileNotFoundError("no skilleval library beside this file (framework/skilleval or <sim>/skilleval)")


def _module(name: str):
    d = _skilleval_dir()
    if str(d.parent) not in sys.path:
        sys.path.insert(0, str(d.parent))
    spec = importlib.util.spec_from_file_location(f"_eo_skilleval_{name}", d / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cases_decl(d: dict) -> dict:
    return ((d.get("modes") or {}).get("low") or {}).get("cases") or {}


def hidden_withdrawn(d: dict, sport_dir: Path) -> bool:
    """True when sport.toml declares [modes.low.cases] hidden but the file is not in the tree while the public practice
    file is: the release ships the skill diagnostic's public requests only (the key goes with the next lock revision)."""
    cs = _cases_decl(d)
    return bool(cs.get("hidden")) and not (Path(sport_dir) / cs["hidden"]).exists() \
        and bool(cs.get("public")) and (Path(sport_dir) / cs["public"]).is_file()


def contracts_of(sport_dir: Path, d: dict) -> tuple[dict | None, str | None]:
    """({skill: SkillContract}, None) from the sport's contract module ([modes.high] contract, else skill_api.py), or
    (None, why) when there is none or it does not import here (e.g. it needs the sport's simulator packages)."""
    sport_dir = Path(sport_dir)
    rel = ((d.get("modes") or {}).get("high") or {}).get("contract") or "skill_api.py"
    f = sport_dir / str(rel)
    if not f.is_file():
        return None, f"no contract module ({rel})"
    _skilleval_dir()
    sk = str(_skilleval_dir().parent)
    added = [x for x in (str(sport_dir), sk) if x not in sys.path]
    sys.path[:0] = added
    try:
        spec = importlib.util.spec_from_file_location(f"_eo_contracts_{sport_dir.name}", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        c = getattr(m, "CONTRACTS", None)
        return (dict(c), None) if isinstance(c, dict) and c else (None, f"{rel} has no CONTRACTS")
    except Exception as e:  # noqa: BLE001  (a module that needs the simulator's packages)
        return None, f"{rel} does not import here ({type(e).__name__}: {str(e)[:80]})"
    finally:
        for x in added:
            if x in sys.path:
                sys.path.remove(x)


def request_problem(case: dict, contracts: dict) -> str | None:
    """A practice case's request against the sport's command schema: its skill's contract (the case's "skill", or
    the sport's one contract), else (several skills, none named) at least one of them must accept it."""
    req = case.get("request")
    sk = case.get("skill")
    if sk is not None:
        c = contracts.get(sk)
        return f"skill {sk!r} has no contract" if c is None else c.valid_request(req)
    whys = [c.valid_request(req) for c in contracts.values()]
    if any(w is None for w in whys):
        return None
    return whys[0] if len(whys) == 1 else f"no skill's contract accepts it ({'; '.join(sorted(set(whys)))[:160]})"


def public_cases_problems(path: Path, contracts: dict | None = None) -> list[str]:
    """The public practice file alone, as declare.check reads it beside the hidden one: it loads (one JSON object per
    line), holds at least one case, each case a non-empty string id and a non-empty request object (state and
    reference objects when present), unique ids, and only the practice view (cases.PRACTICE_KEYS); with CONTRACTS,
    every request also within the sport's command schema (request_problem)."""
    cases = _module("cases")
    try:
        pub = cases.load(path)
    except (OSError, ValueError, EOFError) as e:
        return [f"{Path(path).name}: not readable as JSON lines ({type(e).__name__}: {str(e)[:120]})"]
    if not pub:
        return [f"{Path(path).name}: no case"]
    if not all(isinstance(c, dict) for c in pub):
        return [f"{Path(path).name}: a line is not a JSON object"]
    for i, c in enumerate(pub, 1):                 # the case schema: what a practice case is made of
        if not (isinstance(c.get("id"), str) and c["id"].strip()):
            return [f"{Path(path).name}: case {i} has no id (a non-empty string)"]
        if not (isinstance(c.get("request"), dict) and c["request"]):
            return [f"{Path(path).name}: case {c['id']} has no request (a non-empty JSON object)"]
        for k in ("state", "reference"):
            if k in c and not isinstance(c[k], dict):
                return [f"{Path(path).name}: case {c['id']}: {k} is not a JSON object"]
        if contracts:
            why = request_problem(c, contracts)
            if why:
                return [f"{Path(path).name}: case {c['id']}: {why}"]
    return [b for b in cases.problems([], pub) if b != "no hidden case"]


def skilleval_rows(rows, d: dict, sport_dir: Path):
    """declare.check's rows with its "hidden and public files exist" row read for a tree without the hidden requests:
    replaced by a check of the public practice file (public_cases_problems), which passes with HIDDEN_WITHDRAWN as its
    detail only when the file is valid. A tree with neither file gets a failing row naming the public file only."""
    out = []
    cs = _cases_decl(d)
    for name, ok, det in rows:
        if name.startswith(ROW) and cs.get("hidden") and not (Path(sport_dir) / cs["hidden"]).exists():
            pub = Path(sport_dir) / str(cs.get("public") or "")
            if cs.get("public") and pub.is_file():
                contracts, why = contracts_of(sport_dir, d)
                bad = public_cases_problems(pub, contracts)
                name, ok, det = ("[modes.low.cases] the public practice file is valid", not bad,
                                 "; ".join(bad) or HIDDEN_WITHDRAWN
                                 + ("" if contracts else f" (requests not checked against the contract: {why})"))
            else:
                name, ok, det = ("[modes.low.cases] the public practice file is valid", False,
                                 f"no public practice file ({cs.get('public') or 'not declared'}); the hidden "
                                 "requests are withheld from this release")
        out.append((name, ok, det))
    return out


def check(sport_dir: Path, d: dict | None = None):
    """The release's rows for one sport directory (sport.toml read from it unless D is given)."""
    import tomllib
    sport_dir = Path(sport_dir)
    d = d if d is not None else tomllib.loads((sport_dir / "sport.toml").read_text())
    name = str((d.get("sport") or {}).get("name") or sport_dir.name)    # <sim>/sport in an assembled simulator
    return skilleval_rows(_module("declare").check(name, d, sport_dir), d, sport_dir)


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    rc = 0
    for s in argv:
        p = Path(s)
        for name, ok, det in check(p):
            print(f"  {'ok  ' if ok else 'FAIL'} {p.name}: {name}" + (f": {det}" if det else ""))
            rc |= not ok
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
