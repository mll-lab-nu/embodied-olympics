#!/usr/bin/env python3
"""Which unit tests a change can affect (fw CI: tools/ci/scope.py picks them, tools/ci/runner/unit.sh and
core_tests.sh run them).

    python3 tools/ci/testmap.py list unit|core [--select FILE]   one test command per line (FILE: JSON "all" or ids)
    python3 tools/ci/testmap.py deps TEST                         what a test reads, as this file maps it
    python3 tools/ci/testmap.py select unit|core PATH ...         the tests changed PATHs select

The tests: UNIT (the list tools/ci/runner/unit.sh ran before, plus test_model_lock.py, moved here from run_all.sh)
and CORE (core/tests/test_*.py, in the sim image). A test's id is its command line ("tools/olympiad/
test_program_play.py tasks/X/" for the per-task copies check).

What a test reads (deps), computed from the sources, never declared by hand:
  - the test file and the repository's Python files it imports, transitively (absolute names resolved from the
    repository root, from the importing file's directory and its parents - the sys.path entries tests add - and, for
    a name found nowhere else, every repository module of that name: a wrong guess only runs a test more often);
  - the repository files and directories these files name in string constants: a path ("tools/olympiad/run_duel.sh",
    "tasks/*/task.toml": its directory), a path built from constants (ROOT / "players" / "players.toml";
    ROOT / "tools" / "olympiad" / f names the whole directory), a file name ("players.toml": every file of that name);
  - a per-task test: its task directory and its sport's sports/<sport>/.
A directory dep covers everything below it; sports/ or tasks/ as a whole means every sport. A change under
sports/<s>/ also counts as a change of tasks/<s>-* (the generator writes them from it).

Which tests a change selects (select):
  - everything when a path is shared (SHARED below: the framework, the core, the bodies, the renderers, the
    generator, sportlib, the CI itself) or is not a file of the repository's known areas (scope.py: class "all");
  - for the core tests also when the sim image, a Dockerfile or a lock changes (scope.py class "all" does that);
  - otherwise the tests whose deps hold a changed path. Prose (scope.py class "text") selects nothing.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# a change here runs every unit test and every core test (shared code runs everything)
SHARED_PREFIXES = ("framework/", "core/", "bodies/", "renderers/", "sports/_kit/", "tools/ci/runner/")
SHARED_FILES = frozenset({"tools/generate.py", "tools/gen_package.py", "tools/sportlib.py", "tools/ci/testmap.py",
                          "tools/ci/scope.py", ".github/workflows/fw-ci.yml", ".github/workflows/fw-ci-jobs.yml",
                          ".github/workflows/fw-full.yml"})

# unit.sh's explicit list (the framework packages' tests come first, then the per-task copies check, then these)
UNIT_FILES = (
    "tools/olympiad/test_dispatch.py", "tools/olympiad/test_program_play.py",
    "@tasks",                                   # tools/olympiad/test_program_play.py tasks/<id>/, one per task
    "tools/olympiad/test_sol_route.py", "tools/olympiad/test_codex_sub.py", "tools/olympiad/test_harbor_guard.py",
    "tools/olympiad/test_run_plan.py", "tools/ci/test_robot_limits.py", "tools/ci/test_hidden_seeds.py",
    "tools/ci/test_agent_cap.py",
    "tools/ci/test_scope.py", "tools/ci/test_testmap.py", "tools/ci/test_tiers.py", "tools/ci/test_public_clean.py",
    "tools/ci/test_check_env_doc.py", "tools/ci/test_ci_runners.py", "tools/tests/test_golden.py",
    "tools/tests/test_play_local.py",
    "tools/tests/test_check.py", "tools/tests/test_eo_launcher.py",
    "tools/tests/test_seed_count.py", "tools/tests/test_docker_limits.py", "tools/olympiad/test_live_queue_resume.py",
    "players/metering/test_think_proxy.py", "players/metering/test_think_raw.py", "players/harnesses/test_model_guard.py",
    "players/metering/test_vendor_routes.py", "players/metering/test_context_guard.py",
    "bodies/tests/test_limits.py", "bodies/tests/test_servo_batch.py", "bodies/gpu/tests/test_chain.py",
    "bodies/tests/test_opencontrol.py", "bodies/tests/test_booster_models.py", "bodies/tests/test_sensing.py",
    "bodies/tests/test_withdrawn.py",
    "bodies/tests/test_gain_bounds.py", "framework/skilleval/tests/test_skilleval.py", "tools/tests/test_generate.py",
    "tools/tests/test_conformance.py", "tools/tests/test_pool.py", "tools/olympiad/test_matchrun.py",
    "tools/tests/test_collect.py",
    "players/harnesses/test_seat_session.py", "players/harnesses/test_stub_wake.py",
    "players/harnesses/test_persistence.py", "players/harnesses/test_prep_wake.py",
    "tools/tests/test_site_config.py", "tools/continual/tests/test_series.py", "framework/run/tests/test_credperm.py",
    "tools/release/tests/test_gates.py",
    "tools/openrank/tests/test_protocol.py", "tools/openrank/tests/test_openrank.py",
    "tools/tests/test_evalunit_tools.py", "tools/tests/test_frozen.py", "tools/tests/test_fullload.py",
    "tools/tests/test_stateless_check.py", "tools/tests/test_wallcap.py", "tools/screen/test_reference_hook.py",
    "bodies/control/test_selfcollision_ik.py", "bodies/gpu/tests/test_twin_gpu.py", "bodies/tests/test_contacts.py",
    "bodies/tests/test_native_pd.py", "bodies/tests/test_ssl_robot.py", "bodies/tests/test_trajopt.py",
    # the run scripts' model lock (fake Harbor; was check-model-lock.sh in run_all.sh, 5 min of the static step)
    "tools/olympiad/test_model_lock.py",
)
PER_TASK = "tools/olympiad/test_program_play.py"


def _task_dirs(root):
    import importlib.util  # noqa: PLC0415  (framework/task/listing.py, standard library only)
    spec = importlib.util.spec_from_file_location("_eo_task_listing", ROOT / "framework" / "task" / "listing.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.task_dirs(root)
SKIP_DIRS = ("tasks/", "build/")               # generated: never a module a test imports
TASK_SPORT = re.compile(r"tasks/([a-z0-9_]+)-")


def unit_tests(root: Path = ROOT) -> list[str]:
    out = []
    for t in sorted(root.glob("framework/*/tests/test_*.py")):
        if not t.name.startswith("test_contract"):         # the backends' contract tests need real stacks
            out.append(t.relative_to(root).as_posix())
    for f in UNIT_FILES:
        if f == "@tasks":
            out += [f"{PER_TASK} {t.relative_to(root).as_posix()}/" for t in _task_dirs(root / "tasks")]
            # (the one Tasks lister: no variant tasks/<id>__<v>/, gitignored; no dot-entry, a writer's leftover)
        elif f not in out:
            out.append(f)
    return out


NOT_IN_CI = ROOT / "tools" / "ci" / "tests_not_in_ci.txt"


def sport_ci_tests(root: Path = ROOT) -> set[str]:
    """The sports' own test files the CI runs (tools/ci/runner/sport_tests.sh FILES)."""
    txt = (root / "tools" / "ci" / "runner" / "sport_tests.sh").read_text()
    return {f"sports/{m.group(1)}/{f}" for m in re.finditer(r'\[([a-z0-9_]+)\]="([^"]*)"', txt) for f in m.group(2).split()}


def not_in_ci(path: Path = NOT_IN_CI) -> dict:
    """path -> why, the test files no CI job runs (tools/ci/tests_not_in_ci.txt)."""
    out = {}
    for line in Path(path).read_text().splitlines() if Path(path).is_file() else []:
        if line.strip() and not line.startswith("#"):
            f, _, why = line.strip().partition(" ")
            out[f] = why.strip()
    return out


def unmapped(root: Path = ROOT) -> dict:
    """{"unmapped": test files no job runs and the exclusion list does not name, "stale": listed ones that are gone or
    mapped, "unreasoned": listed without a why}: tracked test_*.py outside tasks/ and build/."""
    files = [f for f in subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True,
                                       check=True).stdout.split()
             if re.search(r"(^|/)test_[^/]*\.py$", f) and not f.startswith(SKIP_DIRS)]
    mapped = {x.split()[0] for x in unit_tests(root)} | set(core_tests(root)) | sport_ci_tests(root)
    excl = not_in_ci(root / "tools" / "ci" / "tests_not_in_ci.txt")
    return {"unmapped": sorted(set(files) - mapped - set(excl)),
            "stale": sorted(f for f in excl if f not in files or f in mapped),
            "unreasoned": sorted(f for f, why in excl.items() if not why)}


def core_tests(root: Path = ROOT) -> list[str]:
    return [t.relative_to(root).as_posix() for t in sorted(root.glob("core/tests/test_*.py"))]


def tests_of(kind: str) -> list[str]:
    return unit_tests() if kind == "unit" else core_tests()


# ------------------------------------------------------------------------------------------------ the repository
@lru_cache(maxsize=1)
def repo_files() -> tuple[frozenset, frozenset, dict]:
    """(files, directories, basename -> files) of the committed tree (git ls-files)."""
    r = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True, check=True)
    files = frozenset(p for p in r.stdout.split("\0") if p)
    dirs, names = set(), {}
    for p in files:
        parts = p.split("/")
        for i in range(1, len(parts)):
            dirs.add("/".join(parts[:i]))
        names.setdefault(parts[-1], []).append(p)
    return files, frozenset(dirs), names


@lru_cache(maxsize=1)
def module_index() -> dict:
    """last dotted component -> the module files (x.py, x/__init__.py) of that name, outside tasks/ and build/."""
    files, _, _ = repo_files()
    idx = {}
    for p in files:
        if not p.endswith(".py") or p.startswith(SKIP_DIRS):
            continue
        parts = p[:-3].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts:
            idx.setdefault(parts[-1], []).append(p)
    return idx


def _module_at(base: str, dotted: str) -> list[str]:
    files, _, _ = repo_files()
    stem = "/".join(x for x in (base, dotted.replace(".", "/")) if x)
    return [c for c in (stem + ".py", stem + "/__init__.py") if c in files]


def _norm(p: str) -> str:
    parts = []
    for x in p.split("/"):
        if x in ("", "."):
            continue
        if x == "..":
            if parts:
                parts.pop()
            continue
        parts.append(x)
    return "/".join(parts)


def _resolve_path(here: str, s: str) -> set[str]:
    """Repository files / directories (a trailing "/") a path constant names: from the root, from the file's
    directory and its parents. A glob names its directory."""
    s = s.strip()
    if not s or len(s) > 300 or any(c in s for c in " \n\t:$<>|\"'") or s.startswith(("http", "-", "/")):
        return set()
    if "*" in s or "?" in s or "[" in s:
        s = s.split("*")[0].split("?")[0].split("[")[0].rsplit("/", 1)[0] if "/" in s else ""
        if not s:
            return set()
    files, dirs, _ = repo_files()
    out = set()
    bases = [""]
    d = here.rsplit("/", 1)[0] if "/" in here else ""
    while d:
        bases.append(d)
        d = d.rsplit("/", 1)[0] if "/" in d else ""
    for b in bases:
        c = _norm(f"{b}/{s}" if b else s)
        if not c:
            continue
        if c in files:
            out.add(c)
        elif c in dirs:
            out.add(c + "/")
    return out


def _const(n) -> str | None:
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None


def _run(vals: list) -> tuple[list[str], bool] | None:
    """The first run of constants in a path's parts (None = a variable; a leading variable such as ROOT is skipped):
    (the run, whether it reaches the last part). ROOT / "a" / "b" -> (["a", "b"], True); ROOT / "a" / x -> (["a"],
    False): x may be anything under a/."""
    i = 0
    while i < len(vals) and vals[i] is None:
        i += 1
        if i > 1:
            return None                                   # two variables first: nothing known
    run = []
    while i < len(vals) and vals[i] is not None:
        run.append(vals[i])
        i += 1
    return (run, i == len(vals)) if run else None


def _div_parts(n) -> list:
    """X / "a" / y -> [X, "a", y] (the operands of a chain of /)."""
    ops = []
    while isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
        ops.insert(0, n.right)
        n = n.left
    return [n, *ops]


DATA_DIRS = ("sports", "tasks")                # a directory of these named at all: its whole tree (every sport)
LISTING = frozenset({"glob", "rglob", "iterdir", "listdir", "walk", "scandir", "copytree"})


def _keep_dir(d: str, whole: bool) -> bool:
    """A directory a file names: all of it is read when the file lists it (glob, iterdir, copytree, a variable below
    a subdirectory: ROOT / "tools" / "olympiad" / f) or it is sports/ or tasks/ (or below them). Otherwise (ROOT /
    "tools" on sys.path, PLAYERS = ROOT / "players") only the files named elsewhere count (their names: imports,
    "players.toml")."""
    d = d.rstrip("/")
    return d.split("/")[0] in DATA_DIRS or whole


def _path_refs(path: str, vals: list, whole: bool = False) -> set[str]:
    r = _run(vals)
    if not r:
        return set()
    run, to_end = r
    out = set()
    for x in _resolve_path(path, "/".join(run)):
        if not to_end and not x.endswith("/"):
            x = x.rsplit("/", 1)[0] + "/" if "/" in x else ""     # a file then a variable: its directory
            if not x:
                continue
        below = not to_end and x.count("/") >= 2                    # tools/olympiad/ + a variable (not tools/ + x)
        if not x.endswith("/") or _keep_dir(x, whole or below):
            out.add(x)
    return out


def _parts_of(n) -> list | None:
    """The path parts of a / chain, os.path.join(...) or X.joinpath(...) (None: neither)."""
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
        return [_const(o) for o in _div_parts(n)]
    if isinstance(n, ast.Call):
        fn = n.func
        fname = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
        if fname in ("join", "joinpath") and not (isinstance(fn, ast.Attribute) and _const(fn.value)):
            return [_const(a) for a in n.args]
    return None


@lru_cache(maxsize=None)
def file_facts(path: str) -> tuple[frozenset, frozenset]:
    """(repository modules `path` imports, repository files / directories it names) of one file."""
    files, _, names = repo_files()
    try:
        text = (ROOT / path).read_text()
        tree = ast.parse(text, filename=path)
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return frozenset(), frozenset()
    here = path.rsplit("/", 1)[0] if "/" in path else ""
    bases = [""]
    d = here
    while d:
        bases.insert(1, d)
        d = d.rsplit("/", 1)[0] if "/" in d else ""
    mods, refs, inner = set(), set(), set()
    own = re.match(r"sports/([a-z0-9_]+)/", path)

    def _visible(p: str) -> bool:
        """A module found only by its name: a sport's file only for a file of the same sport (sports never import
        each other: check-sport-isolation.sh) or sports/_kit/; a test reaching a sport otherwise names its directory
        (ROOT / "sports" / "badminton_g1", SPORTS / name), which counts above."""
        m = re.match(r"sports/([a-z0-9_]+)/", p)
        return m is None or m.group(1) == "_kit" or (own is not None and own.group(1) == m.group(1))
    stdlib = getattr(sys, "stdlib_module_names", frozenset())

    def absolute(dotted: str, names_: list[str]):
        found = []
        for b in bases:
            found += _module_at(b, dotted)
            for nm in names_:
                found += _module_at(b, f"{dotted}.{nm}" if dotted else nm)
        if not found and dotted and dotted.split(".")[0] not in stdlib:
            for want in [dotted] + [f"{dotted}.{nm}" for nm in names_]:
                found += [p for p in module_index().get(want.rsplit(".", 1)[-1], ())
                          if p[:-3].replace("/__init__", "").replace("/", ".").endswith(want) and _visible(p)]
        mods.update(found)

    bound = {}                                         # NAME = <a path chain>: for NAME.glob(...) below
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            parts = _parts_of(node.value)
            if parts:
                bound[node.targets[0].id] = parts
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                absolute(a.name, [])
        elif isinstance(node, ast.ImportFrom):
            nm = [a.name for a in node.names if a.name != "*"]
            if node.level:
                base = here
                for _ in range(node.level - 1):
                    base = base.rsplit("/", 1)[0] if "/" in base else ""
                mods.update(_module_at(base, node.module or ""))
                for x in nm:
                    mods.update(_module_at(base, f"{node.module}.{x}" if node.module else x))
            else:
                absolute(node.module or "", nm)
        elif isinstance(node, ast.Call):
            fn = node.func
            fname = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            consts = [_const(a) for a in node.args]
            if fname in ("import_module", "__import__") and consts and consts[0]:
                absolute(consts[0].lstrip("."), [])
            elif fname in LISTING:                         # X.glob(...), os.listdir(X), shutil.copytree(X, ...)
                recv = fn.value if isinstance(fn, ast.Attribute) and fname in ("glob", "rglob", "iterdir") \
                    else (node.args[0] if node.args else None)
                parts = bound.get(recv.id) if isinstance(recv, ast.Name) else _parts_of(recv) if recv else None
                if parts:
                    refs.update(_path_refs(path, parts, whole=True))
            parts = _parts_of(node)
            if parts and id(node) not in inner:
                refs.update(_path_refs(path, parts))      # os.path.join(ROOT, "a", "b"), ROOT.joinpath("a", x)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and id(node) not in inner:
            n = node.left
            while isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                inner.add(id(n))                           # only the whole chain counts, never its prefixes
                n = n.left
            ops = _div_parts(node)
            vals = [_const(o) for o in ops]
            if isinstance(ops[0], ast.Name) and ops[0].id in bound:      # FACTS = HERE / "facts"; FACTS / name
                vals = bound[ops[0].id] + vals[1:]
            refs.update(_path_refs(path, vals))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if "/" in s:
                refs.update(r for r in _resolve_path(path, s)
                            if not r.endswith("/") or _keep_dir(r, "*" in s or "?" in s))
            elif s in DATA_DIRS:                           # Path("sports"), os.path.join(root, "tasks")
                refs.add(s + "/")
            elif "." in s and len(s) < 80 and s in names:
                # a file name: every file of that name, except a sport's (tests write fixture sports with plugin.py,
                # sport.toml, episode.jsonl; a test reading a real sport names its directory or imports sportlib,
                # whose SPORTS = REPO / "sports" counts)
                refs.update(p for p in names[s] if not p.startswith(SKIP_DIRS + ("sports/",)))
    return frozenset(mods), frozenset(refs)


@lru_cache(maxsize=None)
def file_deps(path: str) -> frozenset:
    """Every repository file / directory `path` reads: itself, its imports (transitively) and what they name."""
    seen, todo, refs = set(), [path], set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        mods, r = file_facts(p)
        refs |= r
        todo += [m for m in mods if m not in seen]
        todo += [x for x in r if x.endswith(".py") and x not in seen and not x.startswith(SKIP_DIRS)]
    return frozenset(seen | refs)


def test_deps(test: str) -> frozenset:
    argv = test.split()
    deps = set(file_deps(argv[0]))
    for a in argv[1:]:                                      # a per-task test: the task and its sport
        a = a.rstrip("/")
        deps.add(a + "/")
        m = TASK_SPORT.match(a + "/") or TASK_SPORT.match(a)
        if m:
            deps.add(f"sports/{m.group(1)}/")
    return frozenset(deps)


def _covers(dep: str, path: str) -> bool:
    if dep.endswith("/"):
        d = dep.rstrip("/")
        return path == d or path.startswith(dep) or (path.endswith("-") and d == "tasks")
    return path == dep


def _hit(deps: frozenset, path: str) -> bool:
    """Does a change of `path` reach a test with these deps? A sport's change also reaches tasks/<sport>-*."""
    cands = [path]
    m = re.match(r"sports/([a-z0-9_]+)/", path)
    if m:
        cands.append(f"tasks/{m.group(1)}-")                # the generator writes them from the sport
    for c in cands:
        for d in deps:
            if _covers(d, c):
                return True
            if c.endswith("-") and c.startswith("tasks/") and d.startswith(c):
                return True                                 # a dep inside one of the sport's tasks
            if d.endswith("/") and d.rstrip("/") in ("sports", "tasks") and c.startswith(("sports/", "tasks/")):
                return True
    return False


def shared(path: str) -> bool:
    return path in SHARED_FILES or path.startswith(SHARED_PREFIXES)


# the core tests (sim image) run whole only for these: the core (not its tests: a change of core/tests/ runs the core
# tests that read the changed files), the bodies, the renderers (the core imports both), the sim image, Dockerfiles and
# locks, and the core job's own scripts. Any other change of the CI itself (workflows, tools/ci/) runs CORE_CANARY: the
# core job must still run, what it tests cannot change.
CORE_ALL_PREFIXES = ("core/", "bodies/", "renderers/", "tools/images/")
CORE_ALL_FILES = frozenset({"tools/ci/runner/core_tests.sh", "tools/ci/run_test_funcs.py",
                            "tools/ci/runner/test_seconds.toml", ".dockerignore"})
CORE_CI_PREFIXES = ("tools/ci/", ".github/workflows/")
CORE_CANARY = ("core/tests/test_draws.py",)


def core_all(path: str, cls: str, why: str) -> bool:
    import scope
    if path.startswith("core/tests/"):
        return False
    return (path.startswith(CORE_ALL_PREFIXES) or path in CORE_ALL_FILES or bool(scope.TOOLCHAIN.search(path))
            or (cls == "all" and ("unknown" in why or "outside a sport" in why)))


@lru_cache(maxsize=None)
def core_deps(test: str) -> frozenset:
    """What a core test reads itself: the test, its helpers in core/tests/ and what these name or import (not the
    core's own imports, transitively: a core change runs every core test anyway)."""
    seen, todo, out = set(), [test], set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        mods, refs = file_facts(p)
        out |= mods | refs
        todo += [m for m in mods if m.startswith("core/tests/")]
    return frozenset(out | seen)


def select(kind: str, changes: list[tuple]) -> tuple[str | list[str], list[str]]:
    """("all" | [test ids], reasons) for the changed (path, scope.py class[, scope.py reason]) tuples."""
    reasons, tests = [], tests_of(kind)
    for p, cls, *why in changes:
        why = why[0] if why else ""
        if cls == "generated":                         # tasks/, plugin_facts/<s>.json: only by the deps below
            continue
        if kind == "unit" and (cls == "all" or shared(p)):
            return "all", [f"{p}: shared ({cls}): every unit test"]
        if kind == "core" and core_all(p, cls, why):
            return "all", [f"{p}: the core, bodies, renderers, the sim image or the core job: every core test"]
    live = [p for p, cls, *_ in changes if cls != "text"]
    picked = []
    if kind == "core":
        ci = [p for p in live if p.startswith(CORE_CI_PREFIXES)]
        if ci:
            picked += [t for t in CORE_CANARY if t in tests]
            reasons += [f"{t}: canary of the core job ({ci[0]}: the CI itself)" for t in CORE_CANARY]
    for t in tests:
        deps = test_deps(t) if kind == "unit" else core_deps(t)
        hit = next((p for p in live if _hit(deps, p)), None)
        if hit is not None and t not in picked:
            picked.append(t)
            reasons.append(f"{t}: reads {hit}")
    return picked, reasons


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("list")
    a1.add_argument("kind", choices=("unit", "core"))
    a1.add_argument("--select", help='a JSON file: "all" or a list of test ids')
    a2 = sub.add_parser("deps")
    a2.add_argument("test", nargs="+")
    a3 = sub.add_parser("select")
    a3.add_argument("kind", choices=("unit", "core"))
    a3.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        tests = tests_of(a.kind)
        if a.select:
            try:                           # an empty file is no selection (never "all"): it fails like a broken one
                sel = json.loads(Path(a.select).read_text())
            except (OSError, ValueError) as e:
                print(f"testmap: --select {a.select}: {e}", file=sys.stderr)
                return 1
            if sel != "all":
                if not (isinstance(sel, list) and all(isinstance(x, str) for x in sel)):
                    print(f'testmap: --select {a.select}: "all" or a list of test ids, not {sel!r}'[:300], file=sys.stderr)
                    return 1
                missing = sorted(set(sel) - set(tests))
                if missing:                    # an id no test list has: a renamed or removed test, never "nothing"
                    print(f"testmap: --select {a.select}: not {a.kind} tests: {', '.join(missing)}", file=sys.stderr)
                    return 1
                want = set(sel)
                tests = [t for t in tests if t in want]
        print("\n".join(tests))
    elif a.cmd == "deps":
        print("\n".join(sorted(test_deps(" ".join(a.test)))))
    else:
        import scope
        res, why = select(a.kind, [(p, *scope.classify(p)[::2]) for p in a.paths])
        print(json.dumps({"tests": res, "reasons": why}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
