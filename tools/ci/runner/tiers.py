#!/usr/bin/env python3
"""The golden and sport-test plan of a fw-ci run (.github/workflows/fw-ci.yml): which golden cases a tier replays and
how the work is split into parallel shard jobs. The data (case seconds, long cases, the representative subset) is
tools/ci/runner/golden_tiers.toml.

    tiers.py plan SCOPE_JSON [--github-output FILE]   the shard matrix of tools/ci/scope.py's result (job `scope`)
    tiers.py cases SPORT MODE                         the golden cases MODE (full | pr | rep) replays, one per line
    tiers.py replay SPORT MODE                        replay those cases (tools/golden.py replay_case), as golden.py
                                                      replay prints them; exit 1 on a difference
    tiers.py check                                    every golden case has a time, every listed case exists
    tiers.py core-units FILE...                       the core job's units (tools/ci/runner/core_tests.sh): one
                                                      line each, PHASE<TAB>SECONDS<TAB>FILE<TAB>NAMES (PHASE parallel
                                                      or serial; NAMES empty: the whole file), parallel ones longest first
    tiers.py unit-order < IDS                         the unit test ids of stdin, longest first (test_seconds.toml)

Modes: full = every case; pr = every case but those in [long] (a sport keeps at least its fastest case); rep = the
cases [representative] names (a sport not named there replays nothing), narrowed to the sports the change can reach
(rep_sports: a change of core/, the kit, the golden tooling or the images reaches every sport; a change of
bodies/<robot>/ the sports that use that robot; a change of the CI's own files only the canary sports [canary]).
Plan: the work items are each sport's golden replays (the sum of its cases' seconds) and each sport's own tests
([tests_s]), plus the world smoke; the items go heaviest first to the shard with the least time so far, with
ceil(total / shard_target_s) shards, at most max_shards; the world smoke gets a shard of its own when there are golden
replays too (it then runs beside them on another runner). Output `shards` is a GitHub matrix ({"include": [...]},
each entry: shard, golden, tests, smoke, est_s) and `shards_any` true / false.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = HERE / "golden_tiers.toml"
SECONDS = HERE / "test_seconds.toml"
# a change here can move any sport's replay: the whole representative subset
REP_ALL_PREFIXES = ("core/", "sports/_kit/", "framework/skilleval/", "tools/images/", "renderers/")
REP_ALL_FILES = frozenset({"tools/golden.py", "tools/sportlib.py", "tools/docker_limits.py",
                           "players/metering/think_proxy.py", "tools/olympiad/broadcast/broadcast_log.py",
                           ".dockerignore"})
# the CI's own files: they decide whether and how the replays run, never what a replay computes: the canary sports
CI_PREFIXES = ("tools/ci/", ".github/")


def cfg() -> dict:
    return tomllib.loads(CFG.read_text())


def golden_sports() -> list[str]:
    """The sports with golden cases (sports/<s>/golden/<case>/expected.json)."""
    return sorted(s for s in (p.name for p in (ROOT / "sports").iterdir() if p.is_dir()) if all_cases(s))


def all_cases(sport: str) -> list[str]:
    g = ROOT / "sports" / sport / "golden"
    return sorted(p.name for p in g.glob("*/") if (p / "expected.json").exists()) if g.is_dir() else []


def case_s(c: dict, sport: str, case: str) -> int:
    return int((c.get("case_s", {}).get(sport) or {}).get(case, c["default_case_s"]))


def cases(sport: str, mode: str, c: dict | None = None) -> list[str]:
    c = c or cfg()
    have = all_cases(sport)
    if mode == "full":
        return have
    if mode == "rep":
        return [x for x in c.get("representative", {}).get(sport, []) if x in have]
    if mode == "pr":
        long = set(c.get("long", {}).get(sport, []))
        keep = [x for x in have if x not in long]
        return keep or sorted(have, key=lambda x: case_s(c, sport, x))[:1]
    raise SystemExit(f"unknown mode {mode!r} (full | pr | rep)")


def sport_test_sports() -> list[str]:
    """The sports tools/ci/runner/sport_tests.sh has test files for (its FILES table)."""
    text = (HERE / "sport_tests.sh").read_text()
    return sorted(set(re.findall(r'^\s+\[([a-z0-9_]+)\]="tests/', text, re.M)))


def _sel(v, universe: list[str]) -> list[str]:
    if v == "all":
        return list(universe)
    return [s for s in (v or []) if s in universe]


def _is_test_or_text(path: str) -> bool:
    parts = path.split("/")
    return "tests" in parts[:-1] or parts[-1].startswith("test_") or path.endswith(".md")


def rep_sports(changed: list[str] | None, c: dict | None = None) -> list[str] | str:
    """The sports whose representative cases a shared change replays: "all", or a list (see the module doc). No
    changed paths given (an old scope result): "all"."""
    c = c or cfg()
    if changed is None:
        return "all"
    sys.path.insert(0, str(HERE.parent))
    import scope as scope_mod                           # tools/ci/scope.py: its TOOLCHAIN pattern
    out: set[str] = set()
    for p in changed:
        if _is_test_or_text(p):
            continue
        if p in REP_ALL_FILES or p.startswith(REP_ALL_PREFIXES) or scope_mod.TOOLCHAIN.search(p):
            return "all"
        if p.startswith("bodies/"):
            parts = p.split("/")
            robot = parts[1] if len(parts) > 2 else None
            if not robot or not (ROOT / "bodies" / robot / "body.toml").exists():
                return "all"                             # a shared part of the robot library: every robot
            out |= sports_using(robot)                   # a robot no sport uses: no replay
        elif p.startswith(CI_PREFIXES):
            out |= set(c.get("canary", {}).get("sports", []))
        elif p.startswith("sports/") and len(p.split("/")) > 2:
            out.add(p.split("/")[1])
        else:
            return "all"                                 # anything else of class `all`: when unsure, everything
    return sorted(out)


def sports_using(robot: str) -> set[str]:
    """The sports whose own files name the robot directory (bodies/<robot>, an import of it, its name)."""
    pat = re.compile(rf"\b{re.escape(robot)}\b")
    out = set()
    for d in (ROOT / "sports").iterdir():
        if not d.is_dir() or d.name.startswith("_"):
            continue
        for f in list(d.glob("*.py")) + list(d.glob("*.toml")) + list(d.glob("sim/*.py")):
            try:
                if pat.search(f.read_text(errors="replace")):
                    out.add(d.name)
                    break
            except OSError:
                continue
    return out


def plan(scope: dict, c: dict | None = None) -> list[dict]:
    c = c or cfg()
    mode = scope.get("golden_mode", "full" if scope.get("golden") == "all" else "pr")
    items = []                                           # (seconds, kind, sport)
    golden = scope.get("golden")
    if mode == "rep":
        golden = rep_sports(scope.get("changed"), c)
    for s in _sel(golden, golden_sports()):
        cs = cases(s, mode, c)
        if cs:
            items.append((sum(case_s(c, s, x) for x in cs), "golden", s))
    for s in _sel(scope.get("sport_tests", []), sport_test_sports()):
        items.append((int(c.get("tests_s", {}).get(s, c["default_tests_s"])), "tests", s))
    smoke = scope.get("smoke")
    if mode == "rep" and golden != "all":
        smoke = golden                                   # the world smoke of the same sports
    smoke_n = len(list((ROOT / "sports").glob("*/sport.toml"))) if smoke == "all" else len(smoke or [])
    if smoke_n:
        items.append((smoke_n * int(c["smoke_s_per_sport"]), "smoke", None))
    if not items:
        return []
    total = sum(x[0] for x in items)
    n = max(1, min(int(c["max_shards"]), math.ceil(total / int(c["shard_target_s"]))))
    shards = [{"shard": i, "golden": [], "tests": [], "smoke": "", "est_s": 0} for i in range(n)]
    smoke_item = [x for x in items if x[1] == "smoke"]
    if (smoke_item and len(items) > 1 and n < int(c["max_shards"]) and total > int(c["smoke_alone_over_s"])
            and smoke_item[0][0] >= 60):
        # the world smoke beside the replays, on another runner: a shard of its own
        shards.append({"shard": n, "golden": [], "tests": [], "smoke": "", "est_s": 0})
        sh = shards[-1]
        sh["smoke"] = "all" if smoke == "all" else ",".join(smoke)
        sh["est_s"] = smoke_item[0][0]
        items = [x for x in items if x[1] != "smoke"]
        shards_free = shards[:-1]
    else:
        shards_free = shards
    for secs, kind, s in sorted(items, key=lambda x: (-x[0], x[1], x[2] or "")):
        sh = min(shards_free, key=lambda x: (x["est_s"], x["shard"]))
        sh["est_s"] += secs
        if kind == "smoke":
            sh["smoke"] = "all" if smoke == "all" else ",".join(smoke)
        else:
            sh[kind].append(s)
    for sh in shards:
        sh["golden"], sh["tests"] = ",".join(sorted(sh["golden"])), ",".join(sorted(sh["tests"]))
    return [sh for sh in shards if sh["golden"] or sh["tests"] or sh["smoke"]]


def replay(sport: str, mode: str) -> int:
    import tempfile
    sys.path.insert(0, str(ROOT / "tools"))
    import golden                                        # tools/golden.py: the same replay, case by case
    import sportlib
    want = set(cases(sport, mode))
    have = all_cases(sport)
    gdir = sportlib.SPORTS / sport / sportlib.decl(sport).get("golden", {}).get("episodes", "golden")
    import os
    from concurrent.futures import ThreadPoolExecutor
    jobs = max(1, int(os.environ.get("EO_GOLDEN_CASE_JOBS", "1")))   # golden.sh: its job budget over its sports
    with tempfile.TemporaryDirectory(prefix=f"golden-{sport}-") as tmp:
        sim = sportlib.assemble_sim(sport, Path(tmp) / "sim")
        todo = [p for p in sorted(gdir.glob("*/")) if p.name in want and (p / "expected.json").exists()]
        with ThreadPoolExecutor(max_workers=jobs) as ex:     # each case is its own container (unique name)
            res = list(ex.map(lambda p: golden.replay_case(sport, sim, p, Path(tmp) / "cases"), todo))
    for r in res:
        print(json.dumps(r))
    bad = [r for r in res if not r["ok"]]
    later = len(have) - len(want)
    print(f"golden {sport}: {len(res) - len(bad)}/{len(res)} identical"
          + (f" ({later} case(s) left to the full run, mode {mode})" if later else ""))
    return 1 if bad or not res else 0


def check() -> int:
    c, bad = cfg(), []
    for s in golden_sports():
        for x in all_cases(s):
            if x not in (c.get("case_s", {}).get(s) or {}):
                bad.append(f"{s}/{x}: no time in [case_s] (counts {c['default_case_s']} s)")
    for table in ("long", "representative"):
        for s, xs in c.get(table, {}).items():
            bad += [f"[{table}] {s}/{x}: no such golden case" for x in xs if x not in all_cases(s)]
    for s in sport_test_sports():
        if s not in c.get("tests_s", {}):
            bad.append(f"[tests_s] {s}: no time (counts {c['default_tests_s']} s)")
    print("\n".join(bad) or "golden tiers: every case has a time, every listed case exists")
    return 1 if any("no such" in b for b in bad) else 0


def seconds() -> dict:
    return tomllib.loads(SECONDS.read_text())


def test_functions(path: str) -> list[str]:
    """The module-level test_* functions of a test file, in file order (what its main() runs)."""
    import ast
    tree = ast.parse((ROOT / path).read_text())
    return [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("test_")]


def core_skips(t: dict | None = None) -> dict:
    """{file: {function: reason}} of [core.skip]: known failures left out of the core job until their fix lands (as
    tools/ci/runner/sport_tests.sh's SKIP). Every entry names a test function of its file and gives a reason;
    SystemExit (one line) otherwise."""
    t = t or seconds()
    out = {}
    for f, fns in (t.get("core", {}).get("skip") or {}).items():
        if not isinstance(fns, dict):
            raise SystemExit(f"test_seconds.toml [core.skip] {f}: a table of function = \"reason\"")
        have = set(test_functions(f)) if (ROOT / f).is_file() else set()
        for n, why in fns.items():
            if n not in have:
                raise SystemExit(f"test_seconds.toml [core.skip] {f}: no such function {n} (the skip outlived it: "
                                 "remove the entry)")
            if not isinstance(why, str) or not why.strip():
                raise SystemExit(f"test_seconds.toml [core.skip] {f}: {n} has no reason")
        out[f] = dict(fns)
    return out


def core_units(files: list[str], t: dict | None = None) -> list[tuple[str, float, str, str, str]]:
    """(phase, seconds, file, names, extra) of the core job: the files of [core] split in parts of their functions,
    the [core.serial] functions alone afterwards, every other file whole; the parallel units longest first. A file
    with [core.skip] functions runs its other functions (extra "whole:<names>": what its run "again, alone" runs)
    and each skipped function as a unit of phase "skip" (extra: its reason): the job prints it, runs it, and fails
    when it passes (the skip has outlived its reason)."""
    t = t or seconds()
    core, d = t["core"], float(t["default_s"])
    split, serial = core.get("split", {}), core.get("serial", {})
    skips = core_skips(t)
    par, ser, skp = [], [], []
    for f in files:
        fs = core.get("file_s", {}).get(f, d)
        slow = set(serial.get(f, []))
        skip = skips.get(f, {})
        if f in split or slow or skip:
            names = [n for n in test_functions(f) if n not in skip]
            missing = slow - set(names)
            if missing:
                raise SystemExit(f"test_seconds.toml [core.serial] {f}: no such function {sorted(missing)}")
            whole = ("whole:" + ",".join(names)) if skip else ""
            fsec = core.get("func_s", {}).get(f, {})
            rest = [n for n in names if n not in slow]
            parts = [[] for _ in range(max(1, int(split.get(f, 1))))]
            load = [0.0] * len(parts)
            for n in sorted(rest, key=lambda n: (-float(fsec.get(n, 1)), n)):
                i = min(range(len(parts)), key=lambda i: (load[i], i))
                parts[i].append(n)
                load[i] += float(fsec.get(n, 1))
            for p, l in zip(parts, load):
                if p:
                    par.append(("parallel", round(l if f in split else fs, 1), f, ",".join(p), whole))
            if slow:
                ser.append(("serial", sum(float(fsec.get(n, 5)) for n in slow), f, ",".join(sorted(slow)), whole))
            skp += [("skip", 0.0, f, n, why) for n, why in sorted(skip.items())]
        else:
            par.append(("parallel", float(fs), f, "", ""))
    return sorted(par, key=lambda u: (-u[1], u[2], u[3])) + ser + skp


def unit_order(ids: list[str], t: dict | None = None) -> list[str]:
    t = t or seconds()
    fs = t.get("unit", {}).get("file_s", {})
    return sorted(ids, key=lambda i: (-float(fs.get(i, 2)), ids.index(i)))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("scope_json")
    p.add_argument("--github-output")
    for name in ("cases", "replay"):
        p = sub.add_parser(name)
        p.add_argument("sport")
        p.add_argument("mode", choices=("full", "pr", "rep"))
    sub.add_parser("check")
    p = sub.add_parser("core-units")
    p.add_argument("files", nargs="*")
    sub.add_parser("unit-order")
    a = ap.parse_args(argv)
    if a.cmd == "core-units":
        for u in core_units(a.files):
            print("\t".join(map(str, u)))
        return 0
    if a.cmd == "unit-order":
        print("\n".join(unit_order([x for x in sys.stdin.read().splitlines() if x.strip()])))
        return 0
    if a.cmd == "plan":
        sh = plan(json.loads(Path(a.scope_json).read_text()))
        for x in sh:
            print(f"shard {x['shard']}: ~{x['est_s']} s golden={x['golden'] or '-'} tests={x['tests'] or '-'} "
                  f"smoke={x['smoke'] or '-'}", file=sys.stderr)
        if a.github_output:
            with open(a.github_output, "a") as f:
                f.write(f"shards={json.dumps({'include': sh}, separators=(',', ':'))}\n")
                f.write(f"shards_any={str(bool(sh)).lower()}\n")
        print(json.dumps(sh, indent=1))
        return 0
    if a.cmd == "cases":
        print("\n".join(cases(a.sport, a.mode)))
        return 0
    if a.cmd == "replay":
        return replay(a.sport, a.mode)
    return check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
