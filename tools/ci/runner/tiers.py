#!/usr/bin/env python3
"""The golden and sport-test plan of a fw-ci run (.github/workflows/fw-ci.yml): which golden cases a tier replays and
how the work is split into parallel shard jobs. The data (case seconds, long cases, the representative subset) is
tools/ci/runner/golden_tiers.toml.

    tiers.py plan SCOPE_JSON [--github-output FILE]   the shard matrix of tools/ci/scope.py's result (job `scope`)
    tiers.py cases SPORT MODE                         the golden cases MODE (full | pr | rep) replays, one per line
    tiers.py replay SPORT MODE                        replay those cases (tools/golden.py replay_case), as golden.py
                                                      replay prints them; exit 1 on a difference
    tiers.py check                                    every golden case has a time, every listed case exists

Modes: full = every case; pr = every case but those in [long] (a sport keeps at least its fastest case); rep = the
cases [representative] names (a sport not named there replays nothing).
Plan: the work items are each sport's golden replays (the sum of its cases' seconds) and each sport's own tests
([tests_s]), plus the world smoke; the items go heaviest first to the shard with the least time so far, with
ceil(total / shard_target_s) shards, at most max_shards. Output `shards` is a GitHub matrix ({"include": [...]},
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


def plan(scope: dict, c: dict | None = None) -> list[dict]:
    c = c or cfg()
    mode = scope.get("golden_mode", "full" if scope.get("golden") == "all" else "pr")
    items = []                                           # (seconds, kind, sport)
    for s in _sel(scope.get("golden"), golden_sports()):
        cs = cases(s, mode, c)
        if cs:
            items.append((sum(case_s(c, s, x) for x in cs), "golden", s))
    for s in _sel(scope.get("sport_tests", []), sport_test_sports()):
        items.append((int(c.get("tests_s", {}).get(s, c["default_tests_s"])), "tests", s))
    smoke = scope.get("smoke")
    smoke_n = len(list((ROOT / "sports").glob("*/sport.toml"))) if smoke == "all" else len(smoke or [])
    if smoke_n:
        items.append((smoke_n * int(c["smoke_s_per_sport"]), "smoke", None))
    if not items:
        return []
    total = sum(x[0] for x in items)
    n = max(1, min(int(c["max_shards"]), math.ceil(total / int(c["shard_target_s"]))))
    shards = [{"shard": i, "golden": [], "tests": [], "smoke": "", "est_s": 0} for i in range(n)]
    for secs, kind, s in sorted(items, key=lambda x: (-x[0], x[1], x[2] or "")):
        sh = min(shards, key=lambda x: (x["est_s"], x["shard"]))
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
    with tempfile.TemporaryDirectory(prefix=f"golden-{sport}-") as tmp:
        sim = sportlib.assemble_sim(sport, Path(tmp) / "sim")
        res = [golden.replay_case(sport, sim, p, Path(tmp) / "cases")
               for p in sorted(gdir.glob("*/")) if p.name in want and (p / "expected.json").exists()]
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
    a = ap.parse_args(argv)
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
