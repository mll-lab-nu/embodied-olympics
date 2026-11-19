#!/usr/bin/env python3
"""What a change can affect, so fw CI runs only that (.github/workflows/fw-ci.yml, job `scope`).

    python3 tools/ci/scope.py BASE HEAD [--github-output FILE]

BASE..HEAD is a pull request's merge base and head, or a push's before..after. Prints one JSON object
    {"text_only": bool, "golden": "all" | [sport, ...] | [], "smoke": "all" | [sport, ...] | [], "reasons": [...],
     "files": n}
and, with --github-output (a step's $GITHUB_OUTPUT), the outputs text_only=true|false, golden=all|a,b|"",
golden_any=true|false, smoke=all|a,b|"" and smoke_any=true|false. `smoke` names the sports whose world-builds smoke
runs (tools/ci/world_smoke.py): the golden set, or all when the generator changed.
Since 10-31 (fw-ci jobs unit-tests, static, core) also: static=all|a,b|none (static_scope: the sports whose
generate check and per-task checks run; none: the repository-wide checks only), unit_tests= / core_tests= (JSON: "all" or the
test ids tools/ci/testmap.py picks; [] = the job is skipped), unit_any= / core_any=, and tested=true|false
(--tested WHY: a push whose tree a PR run already passed, tools/ci/already_tested.py: nothing runs).

Each changed path (added, deleted or modified; renames count as a delete and an add) gets one class:
  all        anything shared that can change a world, a replay or a seat: core/, bodies/, renderers/, sports/_kit/, the
             simulator pieces copied into every sim (players/metering/think_proxy.py, the broadcast log,
             framework/skilleval/), the golden tooling (tools/golden.py, sportlib.py, docker_limits.py, tools/ci/runner/,
             this file, testmap.py, already_tested.py, fw-ci.yml), the images (tools/images/, any Dockerfile) and the toolchain (requirements*.txt,
             lock files, pyproject.toml), any other sports/_<helper>/ directory (not a sport: SPORT_NAME), and every
             path this file does not know
  sport      a path under sports/<sport>/ that is not text: that sport's golden replays
  generator  tools/generate.py, tools/gen_package.py, framework/task/ (what a sim and a seat get): code without golden
             replays, but every sport's world smoke
  code       framework/, players/, tools/, competitions/, .github/ (the rest), eo: no golden replay, the unit tests
  text       *.md and README* anywhere (core/README.md, a sport's RULES.md too), docs/, LICENSE, NOTICE; a TOML file under sports/<sport>/ whose parsed tables differ only
             in the prose keys PROSE_KEYS (comments never count): no golden, no unit tests
  generated  tasks/ and framework/task/plugin_facts/<sport>.json (tools/generate.py writes them; its check verifies
             them): they do not decide the scope
The result: golden = "all" if any path is `all`, else the sorted `sport` set; smoke = golden, or "all" with a
`generator` path; text_only = no path is `all`, `sport`, `generator` or `code`. When unsure, a path goes up (sport -> all, text -> code). The paths of a sport's generated outputs are
mapped by generated_sport (also used by tools/ci/check-pr-scope.sh).

Tiers (output `tier`; tools/ci/runner/tiers.py turns them into the jobs of fw-ci.yml):
  docs    text only: the static checks
  code    code without a world: static, the unit tests testmap.py picks (a generator change: every world smoke too)
  sport   the touched sports: static, unit tests, and each touched sport's own tests, world smoke and golden replays
          (golden_mode=pr: every case but the long ones, tools/ci/runner/golden_tiers.toml [long])
  shared  a path of class `all`: static and unit tests as picked, the core tests, every sport's world smoke and the
          representative golden subset (golden_mode=rep: one fast case per physics family); no sport tests
  full    everything (no base: a manual, nightly or release run, or --full: the pull request label full-ci):
          every golden case, every sport's tests, all core and unit tests
  none    a push whose tree a pull request run already tested
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# leaf keys whose string (or list of strings) values are prose for people and prompts, never read by a world
PROSE_KEYS = frozenset({"note", "notes", "open_note", "read_first", "text", "title", "description", "summary"})

ALL_PREFIXES = ("core/", "bodies/", "renderers/", "sports/_kit/", "framework/skilleval/", "tools/images/",
                "tools/ci/runner/")
ALL_FILES = frozenset({"tools/golden.py", "tools/sportlib.py", "tools/docker_limits.py", "tools/ci/scope.py",
                       "tools/ci/testmap.py", "tools/ci/already_tested.py", ".github/workflows/fw-full.yml",
                       "players/metering/think_proxy.py", "tools/olympiad/broadcast/broadcast_log.py",
                       ".github/workflows/fw-ci.yml", ".github/workflows/fw-ci-jobs.yml", ".dockerignore"})
TOOLCHAIN = re.compile(r"(^|/)(Dockerfile[^/]*|requirements[^/]*\.txt|[^/]*\.lock|pyproject\.toml|setup\.py|setup\.cfg"
                       r"|\.python-version|constraints[^/]*\.txt)$")
# the generator: what it copies into a sport's simulator and seat (code: no golden; the world smoke of every sport)
GENERATOR_PREFIXES = ("framework/task/",)
GENERATOR_FILES = frozenset({"tools/generate.py", "tools/gen_package.py"})
CODE_PREFIXES = ("framework/", "players/", "tools/", "competitions/", ".github/")
CODE_FILES = frozenset({".gitignore", ".env.example", "eo"})          # eo: the framework CLI launcher
TEXT_TOP = frozenset({"LICENSE", "NOTICE", "mkdocs.yml", ".readthedocs.yaml", "CITATION.cff"})
TEXT_PREFIXES = (".github/ISSUE_TEMPLATE/", ".github/PULL_REQUEST_TEMPLATE")   # forms for people, read by no code

GENERATED_TASK = re.compile(r"tasks/([a-z0-9_]+)-")                        # sport names may hold "_" (soccer_hsl)
PLUGIN_FACTS = re.compile(r"framework/task/plugin_facts/([a-z0-9_]+)\.json$")
SPORT_NAME = re.compile(r"[a-z0-9][a-z0-9_]*$")   # sports/_kit/, _kit_offline/, _retest_templates/, ...: helper
                                                  # directories, never a sport (no sport.toml)


def generated_sport(path: str) -> str | None:
    """The sport whose generated output `path` is (tasks/<sport>-*, framework/task/plugin_facts/<sport>.json)."""
    m = GENERATED_TASK.match(path) or PLUGIN_FACTS.match(path)
    return m.group(1) if m else None


def is_generated(path: str) -> bool:
    return path.startswith("tasks/") or bool(PLUGIN_FACTS.match(path))


def is_text(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return (path.endswith(".md") or name.startswith("README") or path.startswith("docs/") or path in TEXT_TOP
            or path.startswith(TEXT_PREFIXES))


def strip_prose(v):
    """The value with every prose leaf (PROSE_KEYS: a string or a list of strings) removed, recursively."""
    if isinstance(v, dict):
        return {k: strip_prose(x) for k, x in v.items()
                if not (k in PROSE_KEYS and (isinstance(x, str) or
                                             (isinstance(x, list) and all(isinstance(s, str) for s in x))))}
    if isinstance(v, list):
        return [strip_prose(x) for x in v]
    return v


def toml_prose_only(old: str | None, new: str | None) -> tuple[bool, str]:
    """Do two versions of a TOML file differ only in prose keys? (False for an added, deleted or unparsable file.)"""
    if old is None or new is None:
        return False, "added or deleted"
    import tomllib                                       # here: tools/ci/check-pr-scope.sh imports this on python 3.10
    try:
        a, b = tomllib.loads(old), tomllib.loads(new)
    except tomllib.TOMLDecodeError as e:
        return False, f"does not parse ({e})"
    if strip_prose(a) == strip_prose(b):
        return True, "prose keys or comments only"
    return False, "a non-prose key changed"


def classify(path: str, old: str | None = None, new: str | None = None) -> tuple[str, str | None, str]:
    """(class, sport or None, reason) of one changed path; old / new: the file's text before and after (TOML only)."""
    if is_generated(path):
        return "generated", generated_sport(path), "generated (tools/generate.py check verifies it)"
    parts = path.split("/")
    if is_text(path):                                   # prose anywhere, also core/README.md or a sport's RULES.md
        sport = parts[1] if parts[0] == "sports" and len(parts) > 2 and SPORT_NAME.match(parts[1]) else None
        return "text", sport, "prose"
    if path in ALL_FILES or path.startswith(ALL_PREFIXES):
        return "all", None, "shared by every sport's world, replay or seat"
    if TOOLCHAIN.search(path):
        return "all", None, "image or toolchain"
    if parts[0] == "sports":
        if len(parts) < 3 or not SPORT_NAME.match(parts[1]):
            return "all", None, "sports/ outside a sport"
        sport = parts[1]
        if path.endswith(".toml"):
            ok, why = toml_prose_only(old, new)
            return ("text", sport, why) if ok else ("sport", sport, f"TOML: {why}")
        return "sport", sport, "sport code or data"
    if path in GENERATOR_FILES or path.startswith(GENERATOR_PREFIXES):
        return "generator", None, "the generator (what a sim and a seat get): no golden, every sport's world smoke"
    if path in CODE_FILES or path.startswith(CODE_PREFIXES):
        return "code", None, "code without a world (unit tests)"
    return "all", None, "unknown path (classified upward)"


def scope(changes: list[tuple[str, str | None, str | None]], tests: bool = True) -> dict:
    """changes: (path, old text or None, new text or None); the text only matters for TOML under sports/. tests: also
    pick the unit and core tests (tools/ci/testmap.py)."""
    golden_all, smoke_all, sports, text_only, reasons, classified = False, False, set(), True, [], []
    for path, old, new in changes:
        cls, sport, why = classify(path, old, new)
        classified.append((path, cls, sport, why))
        if cls == "all":
            golden_all = True
        elif cls == "sport":
            sports.add(sport)
        elif cls == "generator":
            smoke_all = True
        if cls in ("all", "sport", "code", "generator"):
            text_only = False
        reasons.append(f"{path}: {cls}{' ' + sport if sport and cls != 'generated' else ''} ({why})")
    golden = "all" if golden_all else sorted(sports)
    smoke = "all" if golden_all or smoke_all else sorted(sports)
    tier = "shared" if golden_all else "sport" if sports else "docs" if text_only else "code"
    res = {"text_only": text_only, "golden": golden, "smoke": smoke, "static": static_scope(classified),
           "tier": tier, "golden_mode": "rep" if tier == "shared" else "pr",
           # a shared change runs no sport's own tests (the full run does); a sport change runs its own
           "sport_tests": [] if tier == "shared" else sorted(sports),
           # the changed paths: tools/ci/runner/tiers.py narrows a shared change's representative goldens with them
           "changed": [p for p, _, _ in changes],
           "reasons": reasons, "files": len(changes)}
    if tests:
        import testmap                           # here: tools/ci/check-pr-scope.sh imports this file on python 3.10
        for kind in ("unit", "core"):
            sel, why = testmap.select(kind, [(p, c, w) for p, c, _, w in classified])
            res[f"{kind}_tests"], res[f"{kind}_reasons"] = sel, why
    return res


def static_scope(classified: list[tuple[str, str, str | None, str]]) -> str | list[str]:
    """The tasks whose generate check and per-task static checks a change needs (fw-ci job `static`): "all", or the
    sorted sports whose sports/<s>/ or tasks/<s>-* paths changed (a sport's change can only change its own tasks;
    prose too: a note is in the instruction). The repository's prose (docs/, a top-level README.md, LICENSE) needs
    none; every other path needs all (the generator copies the core, the bodies, framework/task, ... into each task)."""
    sports = set()
    for path, cls, sport, _ in classified:
        if sport and cls in ("sport", "text", "generated"):
            sports.add(sport)
        elif cls == "text" and (path.startswith("docs/") or "/" not in path):
            continue
        elif path == "tasks/dataset.toml":             # the task list: check-dataset-manifest.sh, which always runs
            continue
        else:
            return "all"
    return sorted(sports)


def git(*a: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=check)


def blob(rev: str, path: str) -> str | None:
    r = git("show", f"{rev}:{path}", check=False)
    return r.stdout if r.returncode == 0 else None


def git_changes(base: str, head: str) -> list[tuple[str, str | None, str | None]]:
    out = git("diff", "--name-only", "--no-renames", base, head).stdout.split("\n")
    paths = [p for p in out if p]
    return [(p, blob(base, p), blob(head, p)) if p.startswith("sports/") and p.endswith(".toml") else (p, None, None)
            for p in paths]


EVERYTHING = {"text_only": False, "golden": "all", "smoke": "all", "static": "all", "unit_tests": "all",
              "core_tests": "all", "tier": "full", "golden_mode": "full", "sport_tests": "all"}
# a push whose tree a pull request's fw-ci run already tested (tools/ci/already_tested.py): nothing to run again
NOTHING = {"text_only": False, "golden": [], "smoke": [], "static": [], "unit_tests": [], "core_tests": [],
           "tier": "none", "golden_mode": "pr", "sport_tests": [], "tested": True}


def resolve(base: str, head: str) -> tuple[dict | None, str]:
    """(None, "") when base..head can be diffed, else the "all" result and why (a new branch, a force push, a
    shallow clone without the base)."""
    if not base or set(base) == {"0"}:
        return {**EVERYTHING, "reasons": ["no base (a new branch or a manual run): all"], "files": 0}, "no base"
    for rev in (base, head):
        if git("cat-file", "-e", f"{rev}^{{commit}}", check=False).returncode != 0:
            return {**EVERYTHING, "reasons": [f"{rev} is not in this clone: all"], "files": 0}, "missing"
    return None, ""


def _list(v) -> str:
    return v if v == "all" else ",".join(v)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base")
    ap.add_argument("head", nargs="?", default="HEAD")
    ap.add_argument("--github-output", help="append text_only=, golden=, golden_any=, smoke=, smoke_any=, static=, "
                    "unit_tests=, unit_any=, core_tests=, core_any=, tested= to this file ($GITHUB_OUTPUT)")
    ap.add_argument("--tested", metavar="WHY", help="this push's tree was already tested (tools/ci/already_tested.py): "
                    "nothing runs")
    ap.add_argument("--full", metavar="WHY", help="run everything (the pull request label full-ci)")
    a = ap.parse_args(argv)
    if a.tested:
        res = {**NOTHING, "reasons": [a.tested], "files": 0}
    elif a.full:
        res = {**EVERYTHING, "reasons": [a.full], "files": 0}
    else:
        res, _ = resolve(a.base, a.head)
        if res is None:
            res = scope(git_changes(a.base, a.head))
    print(json.dumps(res, indent=1))
    g, sm, st, ut, ct = res["golden"], res["smoke"], res["static"], res["unit_tests"], res["core_tests"]
    print(f"scope: text_only={str(res['text_only']).lower()} golden={_list(g) or '(none)'} "
          f"smoke={_list(sm) or '(none)'} static={_list(st) or '(repository checks only)'} "
          f"unit tests={ut if ut == 'all' else len(ut)} core tests={ct if ct == 'all' else len(ct)} "
          f"tier={res['tier']} golden mode={res['golden_mode']} sport tests={_list(res['sport_tests']) or '(none)'}"
          f"{' (already tested)' if res.get('tested') else ''} ({res['files']} file(s))", file=sys.stderr)
    if a.github_output:
        with open(a.github_output, "a") as f:
            f.write(f"text_only={str(res['text_only']).lower()}\n")
            f.write(f"golden={_list(g)}\n")
            f.write(f"golden_any={str(g == 'all' or bool(g)).lower()}\n")
            f.write(f"smoke={_list(sm)}\n")
            f.write(f"smoke_any={str(sm == 'all' or bool(sm)).lower()}\n")
            f.write(f"static={_list(st) or 'none'}\n")      # (an empty output would read as a failed scope)
            for kind, v in (("unit", ut), ("core", ct)):
                f.write(f"{kind}_tests={json.dumps(v, separators=(',', ':'))}\n")
                f.write(f"{kind}_any={str(v == 'all' or bool(v)).lower()}\n")
            f.write(f"tested={str(bool(res.get('tested'))).lower()}\n")
            stt = res["sport_tests"]
            f.write(f"tier={res['tier']}\ngolden_mode={res['golden_mode']}\nsport_tests={_list(stt)}\n"
                    f"sport_tests_any={str(stt == 'all' or bool(stt)).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
