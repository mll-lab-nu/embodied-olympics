#!/usr/bin/env python3
"""Rewrite the repository's old root paths (before the root tidy-up, PR "tidy/root") to their new homes.

For an open branch: merge (or rebase onto) main, then run

    python3 tools/repath.py --move     # git mv files your branch added under an old directory
    python3 tools/repath.py            # rewrite old paths in the files your branch changed against origin/main
    git diff                           # read it, then commit

    # a merge conflict that is only about the moved paths: keep your side, then rewrite it
    git checkout --ours FILE && python3 tools/repath.py FILE && git add FILE

    python3 tools/repath.py --base REF # compare with REF instead of origin/main (the merge base of REF and HEAD)
    python3 tools/repath.py --all      # every tracked text file
    python3 tools/repath.py --check    # exit 1 if a file in scope still names an old path (nothing written)
    python3 tools/repath.py FILE...    # only these files

Only root-relative mentions are rewritten: `scripts/olympiad/run_duel.sh`, `$repo/ci_checks/run_all.sh`,
`./scripts/x`, `/data/.../roboolympics-foo/images/...`; `docs/images/`, `/opt/skilleval`, `<sim>/kit` are left
alone. Python path joins (`REPO / "scripts" / "olympiad"`), `parents[N]` / `dirname "$0"/..` depth after a move
one level deeper (ci_checks, skilleval, kit, images, pilots) and bare directory names are not rewritten: grep for them.
pm/ and pilots/{airhockey_modes,curling_practice} were deleted from main; they are on branch archive/pilots.

Inside a generated simulator (and in a sport's own code) the shared libraries keep their import names: the sport
writes `from kit import aero` and `from skilleval.contract import ...`; tools/sportlib.py copies sports/_kit/ to
<sim>/kit/ and framework/skilleval/ to <sim>/skilleval/.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# old root path -> new path; the most specific first (the first match wins)
MOVES: list[tuple[str, str]] = [
    ("harbor_agents/", "players/harnesses/"),     # the shims are gone; the adapters were already there
    ("seasons/PREP_zh.md", "competitions/PREP_zh.md"),
    ("seasons/README.md", "competitions/README.md"),   # merged
    ("seasons/", "competitions/"),
    ("pm/", "tools/pm/"),                         # deleted from main (archive/pilots); only a branch's own pm/ files
    ("pilots/", "tools/pilots/"),                 # soccer_joint; airhockey_modes, curling_practice: branch archive/pilots
    ("images/", "tools/images/"),
    ("scripts/", "tools/"),                       # scripts/olympiad -> tools/olympiad, scripts/pool_alloc.py -> tools/...
    ("kit/", "sports/_kit/"),
    ("skilleval/", "framework/skilleval/"),
    ("ci_checks/", "tools/ci/"),
]
MODULES = [("harbor_agents.", "players.harnesses.")]   # Harbor --agent-import-path module:Class

_PRE = r"(?P<pre>(?:^|(?<=[^A-Za-z0-9_./\-]))(?:\$\{?[A-Za-z_][A-Za-z0-9_]*\}?/|\./|/[^\s'\"`()]*?roboolympics[A-Za-z0-9_\-]*/)?)"
_PAT = re.compile(_PRE + "(?P<old>" + "|".join(re.escape(o) for o, _ in MOVES) + r")(?P<seg>[A-Za-z0-9_.*?{}$\-]*)", re.M)
_MOD = re.compile(r"(?<![A-Za-z0-9_./\-])(?P<old>" + "|".join(re.escape(o) for o, _ in MODULES) + r")(?=[A-Za-z_])")
_NEW = dict(MOVES)
_NEWMOD = dict(MODULES)
_LINK = re.compile(r"(?P<pre>\]\(|href=\"|src=\")(?P<target>[^)\"#\s:]+)(?P<post>[#)\"])")
SELF = {"tools/repath.py"}
# files that name the generated simulator's layout (<sim>/skilleval/, <sim>/kit/) or the old layout on purpose
KEEP = {"README.md", "NOTICE", "competitions/README.md", "core/tests/test_package.py", "framework/skilleval/README.md",
        "tools/ci/check-no-host-paths.sh", "tools/ci/check-skilleval.py", "tools/gen_package.py"}


def _exists(new: str, seg: str) -> bool:
    """The rewritten mention points into this checkout: its first path segment exists under the new prefix (a
    file prefix such as seasons/PREP_zh.md must exist itself). A bare `scripts/` names the legacy tree: kept."""
    if not new.endswith("/"):
        return (REPO / new).exists()
    if not seg:
        return new != "tools/"
    seg = seg.rstrip(".")
    if "{" in seg or "$" in seg:              # a template (f"skilleval/{VERSION}", "$c.sh"): the directory decides
        return "{" not in seg[:1] and (REPO / new).is_dir() and new != "tools/"
    return bool(seg) and (any(REPO.glob(new + seg)) if any(c in seg for c in "*?") else (REPO / new / seg).exists())


def rewrite(text: str) -> str:
    def sub(m: re.Match) -> str:
        new = _NEW[m.group("old")]
        if not _exists(new, m.group("seg")):
            return m.group(0)
        return m.group("pre") + new + m.group("seg")
    text = _PAT.sub(sub, text)
    return _MOD.sub(lambda m: _NEWMOD[m.group("old")], text)


def _map(rel: str) -> str | None:
    for old, new in MOVES:
        if rel == old.rstrip("/") or rel.startswith(old):
            return new.rstrip("/") + rel[len(old.rstrip("/")):]
    return None


def _unmap(rel: str) -> str | None:
    for old, new in MOVES:
        if rel.startswith(new) and old.endswith("/"):
            return old + rel[len(new):]
    return None


def fix_links(rel: str, text: str) -> str:
    """Relative links (Markdown / HTML) of a file that point to a path that moved, or that broke because the file
    itself moved: rewritten relative to where the file is now. Links that resolve stay as they are."""
    here = (REPO / rel).parent
    olddir = _unmap(rel)
    bases = [here] + ([(REPO / olddir).parent] if olddir else [])

    def sub(m: re.Match) -> str:
        t = m.group("target")
        if t.startswith(("/", "http", "mailto")) or (here / t).exists():
            return m.group(0)
        for b in bases:
            try:
                r = os.path.relpath(os.path.normpath(b / t), REPO)
            except ValueError:
                continue
            if r.startswith(".."):
                continue
            cand = [r] + ([_map(r)] if _map(r) else [])
            for c in cand:
                if c and (REPO / c).exists():
                    nt = os.path.relpath(REPO / c, here) + ("/" if t.endswith("/") and not c.endswith("/") else "")
                    return m.group("pre") + nt + m.group("post")
        return m.group(0)
    return _LINK.sub(sub, text)


def tracked() -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\0") if p]


def branch_files(base: str) -> list[str]:
    """Tracked files the branch changed (added, modified, renamed) since its merge base with `base`."""
    mb = subprocess.run(["git", "-C", str(REPO), "merge-base", base, "HEAD"], capture_output=True, text=True,
                        check=True).stdout.strip()
    out = subprocess.run(["git", "-C", str(REPO), "diff", "--name-only", "--diff-filter=AMR", "-z", mb],
                         capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\0") if p]


def move() -> int:
    n = 0
    for p in tracked():
        for old, new in MOVES:
            if old.endswith("/") and p.startswith(old):
                dst = REPO / (new + p[len(old):])
                if dst.exists():
                    print(f"skip {p}: {dst.relative_to(REPO)} exists (merge by hand)")
                    break
                dst.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["git", "-C", str(REPO), "mv", p, str(dst.relative_to(REPO))], check=True)
                print(f"moved {p} -> {dst.relative_to(REPO)}")
                n += 1
                break
    print(f"repath --move: {n} file(s) moved")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--check", action="store_true", help="report, write nothing; exit 1 if anything would change")
    ap.add_argument("--move", action="store_true", help="git mv tracked files still under an old directory")
    ap.add_argument("--all", action="store_true", help="every tracked text file (default: the branch's changed files)")
    ap.add_argument("--base", default="origin/main", help="the branch's changes are against this ref's merge base")
    a = ap.parse_args()
    if a.move:
        return move()
    files = a.files or [p for p in (tracked() if a.all else branch_files(a.base)) if p not in SELF | KEEP]
    changed = 0
    for rel in files:
        p = REPO / rel if not Path(rel).is_absolute() else Path(rel)
        if not p.is_file() or p.is_symlink():
            continue
        try:
            text = p.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        new = rewrite(text)
        if p.suffix in (".md", ".html"):
            new = fix_links(str(p.relative_to(REPO)), new)
        if new != text:
            changed += 1
            print(f"{'would rewrite' if a.check else 'rewrote'} {rel}")
            if not a.check:
                p.write_text(new)
    print(f"repath: {changed} file(s) {'name old paths' if a.check else 'rewritten'}")
    return 1 if (a.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
