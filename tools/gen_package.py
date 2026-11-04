#!/usr/bin/env python3
"""The practice sandbox by the sport's public module manifest (framework_arch_zh.md "练习环境"; the frozen interface of
review-notes/handoff/fw_code_design_zh.md): which files of a sport a seat's fully open practice sandbox holds
(TaskSpec option practice.package = "open"), the import boundary that keeps the official opponents and the hidden data
out of it, and the sandbox tree with its MANIFEST.json.

sport.toml:

    [package]                       # paths relative to sports/<sport>/; globs: * and ? within a name, ** across;
                                    # a plain directory path stands for everything under it
    shared_physics = [...]          # the world, robots, contacts, observation, action layer, referee (match + practice)
    public_practice = [...]         # practice scenes, ball machine / placement, the seat's toolkit
    private_official = [...]        # official opponents, hidden data, the training ground's fixed scenes, references,
                                    # graders: only the official world and the practice service (a black box) get them
    lazy_private = ["plugin.py:scripted"]   # FILE:MODULE, a function-level import of a private module that a public
                                    # file may make (reached only when the official opponent is built)
    transitional_cut = []           # public files still cut by `# >>> sandbox-cut` markers (a warning; empty it by
                                    # splitting the file)
    learned = ["rl/skills"]         # the sport's learned weights (the platform's trained skills and policies), files of
                                    # a public group: the practice world has them all; an Engineer seat's sandbox only
                                    # those its toolkit declares by sha256 (weights isolation, Chi 10-30)
    not_weights = ["sim/instance.npz"]   # files of a weight type (*.npz, ...) that hold data, not learned weights
    skill_code = ["skills.py", "../../bodies/<robot>/walker.py"]   # the platform's skill implementation (code that
                                    # runs, loads or lays out its trained skills and policies; a path may name the
                                    # robot library's file): an Engineer seat holds none of it unless its toolkit
                                    # declares it by sha256 (Chi 10-30); the practice world keeps it
    (a sport without [package] declares learned / not_weights / skill_code in a table [isolation] of their own)

Rules (check_boundary):
  - every file of sports/<sport>/ is in exactly one group, outside tests/, golden/, screen/, diag* and the other parts
    that never enter a simulator directory (tools/sportlib.py NOT_IN_SIM: README.md, presentation/,
    seed_commitments.json); a file in no group or in several fails the generation;
  - a shared_physics / public_practice file imports no private_official module at module level (class bodies and
    module-level try / if blocks count as module level), and inside functions only the ones lazy_private names;
    importlib.import_module / __import__ with a constant name count as imports;
  - a transitional_cut file is checked, and shipped, as cut: its private regions are replaced by their `# sandbox: `
    lines; it must have cut markers and be in a public group; a public file with cut markers must be listed;
  - practice.package = "open" needs no violation; a sport with violations gets no open task (the generator refuses).

The sandbox (build_sandbox): the task's simulator directory (tools/sportlib.py assemble_sim) without the platform parts
a seat never needs (metering/, spectator/, core/tests/, skilleval/tests/) and without the sport's private_official
files; the transitional cuts applied. With keep_weights (a set of sha256: an Engineer seat's toolkit), a learned weight
(is_weight: a file of [package] learned, or any *.npz / .pt / .pth / .onnx / .safetensors / .ckpt) whose sha256 is not
in the set is left out too (MANIFEST "withheld_weights"); the practice world (the sidecar) keeps the full tree.
MANIFEST.json:

    {"schema": "ro-sandbox/1", "sport": NAME, "package_sha256": the [package] declaration's hash,
     "files": {PATH: {"sha256": ..., "group": "platform" | "shared_physics" | "public_practice", "cut"?: true}},
     "withheld": [the task's private_official files, by path], "transitional_cut": [PATH, ...]}

PATH is relative to the sandbox root (/opt/practice in the seat): core/..., sport/... The audit's copy check
(tools/pkg1_audit.py) matches the files' sha256; the leak check (tools/pkg1_leakcheck.py) probes the seat for the
withheld files.

    python3 tools/gen_package.py check [SPORT ...]     manifest + import boundary of the sports with [package]; exit 1
                                                       on a manifest error, or on a violation of a sport whose
                                                       [options] practice_package is "open"
    python3 tools/gen_package.py groups SPORT          every file and its group
    python3 tools/gen_package.py imports SPORT         every import between the sport's files (module / function level)
    python3 tools/gen_package.py build SPORT OUT       the sandbox of the sport's simulator directory (a look)

Standard library only (python >= 3.11).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sportlib  # noqa: E402

GROUPS = ("shared_physics", "public_practice", "private_official")
PUBLIC = ("shared_physics", "public_practice")
KEYS = (*GROUPS, "lazy_private", "transitional_cut", "learned", "not_weights", "skill_code")
OPTIONAL_KEYS = ("learned", "not_weights", "skill_code")      # in the package hash only when declared
WEIGHT_SUFFIXES = (".npz", ".pt", ".pth", ".onnx", ".safetensors", ".ckpt")   # learned weights by their file type
EXEMPT = {"tests", "golden", "screen", "__pycache__", *sportlib.NOT_IN_SIM}   # top-level names under sports/<sport>/
PLATFORM_EXCLUDE = ("metering", "spectator", "core/tests", "skilleval/tests")  # under the sim directory
SCHEMA = "ro-sandbox/1"
CUT_OPEN, CUT_CLOSE, CUT_LINE = "# >>> sandbox-cut", "# <<< sandbox-cut", "# sandbox: "


class ManifestError(ValueError):
    """The [package] declaration is malformed, or a file is in no group or in several (the generation fails)."""


# ------------------------------------------------------------------------------------------------- the transitional cut
def sandbox_cut(text: str) -> str:
    """The sandbox's copy of a transitional_cut file: every `# >>> sandbox-cut` ... `# <<< sandbox-cut` region replaced
    by its `# sandbox: ` lines (uncommented). Moved from tools/generate.py (pilot-pkg1)."""
    out, cut = [], False
    for line in text.split("\n"):
        st = line.strip()
        if st.startswith(CUT_OPEN):
            if cut:
                raise ValueError("a nested # >>> sandbox-cut region")
            cut = True
            continue
        if st.startswith(CUT_CLOSE):
            if not cut:
                raise ValueError("a # <<< sandbox-cut without its # >>> sandbox-cut")
            cut = False
            continue
        if cut:
            if st.startswith(CUT_LINE):
                out.append(line[:len(line) - len(line.lstrip())] + st[len(CUT_LINE):])
            continue
        out.append(line)
    if cut:
        raise ValueError("an unterminated # >>> sandbox-cut region")
    return "\n".join(out)


def has_cut(text: str) -> bool:
    return any(x.strip().startswith(CUT_OPEN) for x in text.split("\n"))


def cut_lines(text: str) -> list[str]:
    """The lines a transitional cut removes (stripped, without the markers and the `# sandbox: ` stand-ins)."""
    out, cut = [], False
    for line in text.split("\n"):
        st = line.strip()
        if st.startswith(CUT_OPEN):
            cut = True
        elif st.startswith(CUT_CLOSE):
            cut = False
        elif cut and st and not st.startswith(CUT_LINE):
            out.append(st)
    return out


# ----------------------------------------------------------------------------------------------------- the manifest
def _glob_rx(pat: str) -> re.Pattern:
    """A [package] path as a regex over relative posix paths: * and ? within a name, ** across names; a pattern
    without a glob character also matches everything under it (a directory)."""
    p = pat.strip().strip("/")
    out, i = "", 0
    while i < len(p):
        c = p[i]
        if p.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif p.startswith("**", i):
            out, i = out + ".*", i + 2
        elif c == "*":
            out, i = out + "[^/]*", i + 1
        elif c == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(c), i + 1
    if not any(c in p for c in "*?"):
        out += "(?:/.*)?"
    return re.compile(out + r"\Z")


def exempt(rel: str, decl: dict | None = None) -> bool:
    """A sport file no [package] group holds. decl (sport.toml): a sport with retest-only platform levels
    (sportlib.retest_levels) has its practice player in the simulator directory, so that directory is held (by
    private_official: withheld from every seat and checked by the leak probe)."""
    top = rel.split("/", 1)[0]
    if decl is not None and sportlib.retest_levels(decl) and top == sportlib.practice_player_dir(decl):
        return False
    return top in EXEMPT or top.startswith("diag") or rel.endswith(".pyc")


def sport_files(sport_dir: Path) -> list[str]:
    """The files of a sport directory that a [package] group must hold (relative posix paths, sorted)."""
    sport_dir = Path(sport_dir)
    decl = sportlib.tomllib.loads((sport_dir / "sport.toml").read_text()) if (sport_dir / "sport.toml").is_file() else None
    return sorted(p.relative_to(sport_dir).as_posix() for p in sport_dir.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts
                  and not exempt(p.relative_to(sport_dir).as_posix(), decl))


def package_decl(decl: dict) -> dict | None:
    pk = decl.get("package")
    return pk if isinstance(pk, dict) else None


def package_sha256(decl: dict) -> str | None:
    pk = package_decl(decl)
    if pk is None:
        return None
    return hashlib.sha256(json.dumps({k: pk.get(k, []) for k in KEYS if k not in OPTIONAL_KEYS or k in pk},
                                     sort_keys=True).encode()).hexdigest()


def load_manifest(sport_dir, decl: dict, files: list[str] | None = None) -> dict:
    """The sport's [package] applied to its files: {"groups": {rel: group}, "lazy": {(file, module)}, "cut": [rel],
    "unused": [patterns that match no file], "warnings": [...]}. `files` (default: sport_files(sport_dir)) lets the
    sandbox build apply the manifest to a simulator directory's sport/. Raises ManifestError (every problem listed)
    when [package] is missing or malformed or a file is in no group or in several."""
    sport_dir = Path(sport_dir)
    pk = package_decl(decl)
    name = (decl.get("sport") or {}).get("name", sport_dir.name)
    if pk is None:
        raise ManifestError(f"{name}: sport.toml has no [package] (the public module manifest)")
    errs = [f"{name}: [package] {k}: unknown key (known: {', '.join(KEYS)})" for k in pk if k not in KEYS]
    for k in KEYS:
        v = pk.get(k, [])
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
            errs.append(f"{name}: [package] {k} must be a list of paths")
    if errs:
        raise ManifestError("\n".join(errs))
    repo = files is None
    files = sport_files(sport_dir) if repo else sorted(files)
    rx = {g: [(p, _glob_rx(p)) for p in pk.get(g, [])] for g in GROUPS}
    groups, used = {}, set()
    for f in files:
        hit = []
        for g in GROUPS:
            ps = [p for p, r in rx[g] if r.match(f)]
            used.update((g, p) for p in ps)
            if ps:
                hit.append(g)
        if not hit:
            errs.append(f"{name}: {f} is in no [package] group")
        elif len(hit) > 1:
            errs.append(f"{name}: {f} is in several [package] groups: {', '.join(hit)}")
        else:
            groups[f] = hit[0]
    cut = []
    for c in pk.get("transitional_cut", []):
        c = c.strip().strip("/")
        if c not in files:                              # a simulator directory may lack it; the sport may not
            if repo:
                errs.append(f"{name}: transitional_cut {c}: no such file of the sport")
            continue
        if c not in groups:
            continue                                    # reported above (no group / several)
        if groups[c] not in PUBLIC:
            errs.append(f"{name}: transitional_cut {c} is {groups[c]}: only a public file can be cut")
            continue
        cut.append(c)
    lazy = set()
    for e in pk.get("lazy_private", []):
        f, sep, mod = e.partition(":")
        if not sep or not f.strip() or not mod.strip():
            errs.append(f"{name}: lazy_private {e!r} must be FILE:MODULE (e.g. plugin.py:scripted)")
            continue
        lazy.add((f.strip(), mod.strip()))
    for lp in pk.get("skill_code", []):                 # the platform's skill code: an existing file or directory
        q = (sport_dir / lp.strip()).resolve()
        if repo and not q.exists():
            errs.append(f"{name}: skill_code {lp}: no such file or directory")
    for lp in [*pk.get("learned", []), *pk.get("not_weights", [])]:   # weights isolation: public files of the sport
        lp = lp.strip().strip("/")
        hit = [f for f in files if f == lp or f.startswith(lp + "/")]
        if repo and not hit:
            errs.append(f"{name}: learned {lp}: no such file or directory of the sport")
        bad = sorted({groups[f] for f in hit if f in groups and groups[f] not in PUBLIC})
        if bad:
            errs.append(f"{name}: learned {lp} is {', '.join(bad)}: learned weights listed here are public files")
    if errs:
        raise ManifestError("\n".join(errs))
    warn = [f"{name}: {c} is shipped with the transitional sandbox cut (split it, then empty transitional_cut)"
            for c in cut]
    unused = [p for g in GROUPS for p, _ in rx[g] if (g, p) not in used]
    return {"sport": name, "groups": groups, "lazy": lazy, "cut": cut, "unused": unused, "warnings": warn}


# ------------------------------------------------------------------------------------------------- the import boundary
def _imports(tree: ast.AST) -> list[dict]:
    """Every import of a module: {"module", "level", "names", "line", "lazy"}; lazy = inside a function or lambda.
    importlib.import_module / __import__ with a constant name count too."""
    out = []

    def visit(node, lazy):
        for ch in ast.iter_child_nodes(node):
            inner = lazy or isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(ch, ast.Import):
                for a in ch.names:
                    out.append({"module": a.name, "level": 0, "names": [], "line": ch.lineno, "lazy": lazy})
            elif isinstance(ch, ast.ImportFrom):
                out.append({"module": ch.module or "", "level": ch.level or 0, "names": [a.name for a in ch.names],
                            "line": ch.lineno, "lazy": lazy})
            elif isinstance(ch, ast.Call) and ch.args and isinstance(ch.args[0], ast.Constant) \
                    and isinstance(ch.args[0].value, str):
                fn = ch.func
                fname = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
                if fname in ("import_module", "__import__"):
                    m = ch.args[0].value
                    lvl = len(m) - len(m.lstrip("."))
                    out.append({"module": m.lstrip("."), "level": lvl, "names": [], "line": ch.lineno, "lazy": lazy})
            visit(ch, inner)

    visit(tree, False)
    return out


# (file, text) -> its imports (or the SyntaxError): the generator reads one sport's files once per package group,
# seat and practice service (some 15 times a task); parsing depends only on the text, so each text is parsed once
_IMPORTS_OF_TEXT: dict[tuple[str, str], list[dict] | SyntaxError] = {}


def _text_imports(rel: str, text: str) -> list[dict] | SyntaxError:
    key = (rel, text)
    if key not in _IMPORTS_OF_TEXT:
        try:
            _IMPORTS_OF_TEXT[key] = _imports(ast.parse(text, filename=rel))
        except SyntaxError as exc:
            _IMPORTS_OF_TEXT[key] = exc
    return _IMPORTS_OF_TEXT[key]


def _module_file(base: Path, dotted: str, sport_dir: Path) -> str | None:
    """The sport file of module `dotted` under directory `base` (a .py file or a package's __init__.py)."""
    if not dotted:
        cand = [base / "__init__.py"]
    else:
        p = base.joinpath(*dotted.split("."))
        cand = [p.with_name(p.name + ".py"), p / "__init__.py"]
    for c in cand:
        if c.is_file():
            try:
                return c.relative_to(sport_dir).as_posix()
            except ValueError:
                return None
    return None


def resolve(sport_dir: Path, rel: str, imp: dict, roots: list[Path]) -> list[str]:
    """The sport files an import of the file `rel` refers to (empty for the core, bodies and third-party modules).
    Absolute names are looked up in the importing file's directory, the sport directory, then every directory of the
    sport with Python files (sys.path entries the sport adds itself, e.g. tabletennis sim/)."""
    here = (sport_dir / rel).parent
    if imp["level"]:
        base = here
        for _ in range(imp["level"] - 1):
            base = base.parent
        bases = [base]
    else:
        bases = [here, sport_dir, *[r for r in roots if r not in (here, sport_dir)]]
    out = []
    for base in bases:
        f = _module_file(base, imp["module"], sport_dir)
        if f is None and imp["level"] == 0:
            continue
        if f is not None:
            out.append(f)
        pkg = base.joinpath(*imp["module"].split(".")) if imp["module"] else base
        if pkg.is_dir() or not imp["module"]:            # from PKG import SUBMODULE
            for n in imp["names"]:
                g = _module_file(pkg, n, sport_dir)
                if g is not None:
                    out.append(g)
        if out or imp["level"]:
            break
    return sorted(set(out))


def import_graph(sport_dir, groups: dict | None = None, cut: list[str] | None = None) -> list[dict]:
    """Every import of one sport file by another: {"file", "line", "lazy", "module", "target"}. Files in `cut` are
    read as cut (sandbox_cut); only the files of `groups` are read when it is given."""
    sport_dir = Path(sport_dir)
    files = [f for f in (sorted(groups) if groups is not None else sport_files(sport_dir)) if f.endswith(".py")]
    roots = sorted({(sport_dir / f).parent for f in files})
    edges = []
    for rel in files:
        text = (sport_dir / rel).read_text()
        if cut and rel in cut:
            text = sandbox_cut(text)
        imps = _text_imports(rel, text)
        if isinstance(imps, SyntaxError):
            edges.append({"file": rel, "line": imps.lineno or 0, "lazy": False, "module": "", "target": None,
                          "error": f"syntax error: {imps.msg}"})
            continue
        for imp in imps:
            for t in resolve(sport_dir, rel, imp, roots):
                if t != rel:
                    edges.append({"file": rel, "line": imp["line"], "lazy": imp["lazy"],
                                  "module": "." * imp["level"] + imp["module"], "target": t})
    return edges


def _lazy_ok(lazy: set, rel: str, edge: dict) -> bool:
    """Is the function-level import `edge` of file `rel` declared in lazy_private? MODULE is the name as imported, or
    the private file's path without .py, or its stem."""
    t = edge["target"]
    names = {edge["module"].lstrip("."), t[:-3] if t.endswith(".py") else t, Path(t).stem,
             t[:-len("/__init__.py")] if t.endswith("/__init__.py") else t}
    return any(f == rel and m in names for f, m in lazy)


def check_boundary(sport_dir, decl: dict) -> list[str]:
    """The import boundary of the sport's [package]: one line per violation ([] = clean). Raises ManifestError on a
    malformed manifest (load_manifest)."""
    sport_dir = Path(sport_dir)
    man = load_manifest(sport_dir, decl)
    groups, out = man["groups"], []
    for rel in sorted(groups):
        if groups[rel] in PUBLIC and rel.endswith(".py") and rel not in man["cut"]:
            try:
                if has_cut((sport_dir / rel).read_text()):
                    out.append(f"{rel}: has `# >>> sandbox-cut` markers but is not in transitional_cut")
            except UnicodeDecodeError:
                pass
    for c in man["cut"]:
        text = (sport_dir / c).read_text()
        if not has_cut(text):
            out.append(f"{c}: in transitional_cut without any `# >>> sandbox-cut` region")
        try:
            sandbox_cut(text)
        except ValueError as exc:
            out.append(f"{c}: {exc}")
    pub = {f: g for f, g in groups.items() if g in PUBLIC}
    used_lazy = set()
    for e in import_graph(sport_dir, pub, man["cut"]):
        if e.get("error"):
            out.append(f"{e['file']}:{e['line']}: {e['error']}")
            continue
        if groups.get(e["target"]) != "private_official":
            continue
        if not e["lazy"]:
            out.append(f"{e['file']}:{e['line']}: imports the private module {e['target']} at module level "
                       f"({e['module'] or '.'})")
        elif not _lazy_ok(man["lazy"], e["file"], e):
            out.append(f"{e['file']}:{e['line']}: imports the private module {e['target']} inside a function, "
                       f"not declared in lazy_private ({e['file']}:{Path(e['target']).stem})")
        else:
            used_lazy.add(e["file"])
    for f, m in sorted(man["lazy"]):
        if f not in groups:
            out.append(f"lazy_private {f}:{m}: no such file of the sport")
        elif groups[f] not in PUBLIC:
            out.append(f"lazy_private {f}:{m}: {f} is {groups[f]} (only a public file needs a lazy import)")
    return out


def warnings(sport_dir, decl: dict) -> list[str]:
    """The transitional cuts and the [package] paths that match no file (CI warnings, never a failure)."""
    man = load_manifest(sport_dir, decl)
    return man["warnings"] + [f"{man['sport']}: [package] path {p!r} matches no file" for p in man["unused"]]


# ------------------------------------------------------------------------------------------------------- the sandbox
def _platform_skip(rel: str) -> bool:
    return any(rel == x or rel.startswith(x + "/") for x in PLATFORM_EXCLUDE)


def sandbox_taskspec(text: str) -> str:
    """The sandbox's copy of the runtime TaskSpec without the post-match request's text (deliverables.post_match.text,
    core 0.4.9): the world shows it only after the final whistle, and /opt/practice is readable during the match
    (pmpilot 10-25: 4 of 9 drone agents read it there while preparing). The practice world never shows the step."""
    ts = json.loads(text)
    pm = (ts.get("deliverables") or {}).get("post_match")
    if isinstance(pm, dict):
        pm.pop("text", None)
    return json.dumps(ts, indent=1, sort_keys=True) + "\n"


def learned_paths(decl: dict, key: str = "learned") -> list[str]:
    """sport.toml [package] learned (or not_weights, skill_code): paths relative to the sport directory. A sport without
    a public package ([package]) declares them in [isolation] (the same keys): its seat image is checked all the same
    (framework/task/practice.py, kinds "weights" and "skills")."""
    out = []
    for table in ("package", "isolation"):
        pk = decl.get(table) if isinstance(decl.get(table), dict) else {}
        out += [str(x).strip("/") for x in pk.get(key) or [] if str(x).strip("/") not in out]
    return out


def _under(rel: str, paths) -> bool:
    return any(rel == x or rel.startswith(x + "/") for x in paths)


def is_weight(rel: str, learned=(), not_weights=()) -> bool:
    """A learned weight: a file of the sport's [package] learned paths, or a file of a weight type (WEIGHT_SUFFIXES)
    that [package] not_weights does not name (rel relative to the sport directory; a file outside it: by type)."""
    if _under(rel, not_weights):
        return False
    return rel.lower().endswith(WEIGHT_SUFFIXES) or _under(rel, learned)


def skill_hashes(sport_dir, decl: dict) -> set:
    """sha256 of the files of the sport's [package] skill_code paths (a path relative to the sport directory; "../../"
    reaches the repository, e.g. the robot library's walking-policy code)."""
    sport_dir = Path(sport_dir).resolve()
    repo = sport_dir.parents[1]
    out = set()
    for lp in learned_paths(decl, "skill_code"):
        p = (sport_dir / lp).resolve()
        if repo not in p.parents and p != repo:
            continue
        for f in ([p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.endswith(".pyc"):
                out.add(hashlib.sha256(f.read_bytes()).hexdigest())
    return out


def weight_hashes(sport_dir, decl: dict) -> tuple[set, set]:
    """(sha256 of the files of the sport's learned paths, sha256 of its not_weights files): the weights check
    (framework/task/practice.py, kind "weights") tells weights from data by content."""
    sport_dir = Path(sport_dir)
    out = []
    for key in ("learned", "not_weights"):
        hs = set()
        for lp in learned_paths(decl, key):
            p = sport_dir / lp
            for f in ([p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []):
                if f.is_file() and "__pycache__" not in f.parts:
                    hs.add(hashlib.sha256(f.read_bytes()).hexdigest())
        out.append(hs)
    return out[0], out[1]


def build_sandbox(sim_dir, decl: dict, out, keep_weights: set | None = None, skill_sha: set | None = None) -> dict:
    """The practice sandbox of a task: `out` (replaced) = the task's simulator directory `sim_dir` without
    PLATFORM_EXCLUDE and the sport's private_official files, the transitional cuts applied, plus MANIFEST.json.
    keep_weights (a set of sha256; None: no filter): only the learned weights with one of these contents stay (an
    Engineer seat's sandbox: its toolkit's declared weights); the others are listed in "withheld_weights". With it,
    skill_sha (the sport's skill_code contents, skill_hashes): a file with one of these contents stays only when
    keep_weights has it too ("withheld_skills").
    -> the manifest. Raises ManifestError when a file of the simulator's sport/ is in no group (or several)."""
    sim_dir, out = Path(sim_dir), Path(out)
    sport = sim_dir / "sport"
    sfiles = [p.relative_to(sport).as_posix() for p in sport.rglob("*")
              if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc")]
    render = {f for f in sfiles if f.split("/", 1)[0] == "presentation"}   # the players' scene (renderer rule 6)
    skip = {f for f in sfiles if exempt(f, decl) and f not in render}     # a sim assembled with the sport's tests
    man = load_manifest(sport, decl, [f for f in sfiles if f not in render and f not in skip])
    if out.exists():
        shutil.rmtree(out)
    files, withheld, held_weights, held_skills = {}, [], [], []
    learned, not_weights = learned_paths(decl), learned_paths(decl, "not_weights")
    for p in sorted(sim_dir.rglob("*")):
        rel = p.relative_to(sim_dir).as_posix()
        if p.is_dir() or "__pycache__" in p.parts or rel.endswith(".pyc"):
            continue
        if rel.startswith("sport/"):
            srel = rel[len("sport/"):]
            if srel in skip:
                continue
            group = "platform" if srel in render else man["groups"][srel]
            if group == "private_official":
                withheld.append(rel)
                continue
        else:
            if _platform_skip(rel):
                continue
            srel, group = None, "platform"
        if keep_weights is not None:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h not in keep_weights:
                if is_weight(srel, learned, not_weights) if srel is not None else is_weight(rel):
                    held_weights.append(rel)        # weights isolation: not declared by the seat's toolkit
                    continue
                if skill_sha and h in skill_sha:
                    held_skills.append(rel)         # the platform's skill code: not declared by the seat's toolkit
                    continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        row = {"group": group}
        if srel is not None and srel in man["cut"]:
            dst.write_text(sandbox_cut(p.read_text()))
            row["cut"] = True
        elif rel == "taskspec.json" and "post_match" in p.read_text():
            dst.write_text(sandbox_taskspec(p.read_text()))   # the post-match request never in the seat's files
        else:
            shutil.copy2(p, dst)
        row["sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
        files[rel] = dict(sorted(row.items()))
    manifest = {"schema": SCHEMA, "sport": man["sport"], "package_sha256": package_sha256(decl), "files": files,
                "withheld": withheld, "transitional_cut": [f"sport/{c}" for c in man["cut"]]}
    if keep_weights is not None:
        manifest["withheld_weights"] = held_weights
        manifest["withheld_skills"] = held_skills
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def read_manifest(path) -> dict:
    """A sandbox's MANIFEST.json as {"files": {path: {"sha256", "group"}}, "withheld": [...], ...}; the pilot's
    format ({path: sha256}, pilot-pkg1) is read as files of group "unknown"."""
    d = json.loads(Path(path).read_text())
    if d.get("schema") == SCHEMA:
        return d
    return {"schema": None, "files": {k: {"sha256": v, "group": "unknown"} for k, v in d.items()}, "withheld": [],
            "transitional_cut": []}


# ----------------------------------------------------------------------------------------------------------- the CLI
def practice_package_default(decl: dict) -> str:
    """The sport's declared default of practice.package: [options] practice_package, else the legacy
    [devworld] package ("interface" reads as "api"), else "api"."""
    v = (decl.get("options") or {}).get("practice_package") or (decl.get("devworld") or {}).get("package") or "api"
    return "api" if v == "interface" else v


def check_sports(names: list[str]) -> int:
    bad = 0
    for s in names:
        d = sportlib.decl(s)
        src = sportlib.SPORTS / s
        if package_decl(d) is None:
            print(f"{s}: no [package] (practice.package = open unavailable)")
            continue
        try:
            v = check_boundary(src, d)
            w = warnings(src, d)
        except ManifestError as exc:
            bad = 1
            print(f"{s}: MANIFEST ERROR\n  " + str(exc).replace("\n", "\n  "))
            continue
        pkg = practice_package_default(d)
        tag = "OK" if not v else "VIOLATIONS" if pkg == "open" else "violations (practice_package = api: no open task)"
        print(f"{s}: {tag}; practice_package = {pkg}; {len(v)} violation(s), {len(w)} warning(s)")
        for x in v:
            print(f"  violation: {x}")
        for x in w:
            print(f"  warning: {x}")
        if v and pkg == "open":
            bad = 1
    return bad


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "check":
        names = rest or [s for s in sportlib.names() if package_decl(sportlib.decl(s)) is not None]
        return check_sports(names)
    if cmd == "groups":
        man = load_manifest(sportlib.SPORTS / rest[0], sportlib.decl(rest[0]))
        for f, g in sorted(man["groups"].items()):
            print(f"{g:17s} {f}{'  (transitional cut)' if f in man['cut'] else ''}")
        return 0
    if cmd == "imports":
        for e in import_graph(sportlib.SPORTS / rest[0]):
            print(f"{e['file']}:{e['line']} {'function' if e['lazy'] else 'module  '} {e['module']} -> {e['target']}")
        return 0
    if cmd == "build":
        s, out = rest[0], Path(rest[1])
        with tempfile.TemporaryDirectory(prefix=f"sandbox-{s}-") as tmp:
            sim = sportlib.assemble_sim(s, Path(tmp) / "sim")
            m = build_sandbox(sim, sportlib.decl(s), out)
        print(f"{out}: {len(m['files'])} files, {len(m['withheld'])} withheld, cut {m['transitional_cut']}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
