#!/usr/bin/env python3
"""Unfilled placeholders in the documentation: a release must not ship a forgotten one.

  python3 tools/ci/check-placeholders.py [--root DIR] [--allow FILE]

Scans the tracked Markdown files outside sports/ and tasks/ for placeholders an author leaves to fill in later:
an upper-case name in angle brackets (`<CONTACT>`, `<DATASET_URL>`), a `TODO-...` URL, `TODO(someone)`, "to be added"
and "tag pending". Every hit must be listed in the allowlist (default tools/ci/placeholders_allowed.txt): generic
metavariables of a command line (`<SEAT>`, `<VAR>`) for good, and the owner's open items until they are filled. Exit
status 1 on a hit the allowlist does not name; an allowlist line that no longer matches anything is reported (so the
list shrinks as the items are filled) but does not fail.
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PATTERN = re.compile(r"<[A-Z][A-Z0-9_]{2,}>|https?://TODO-[A-Za-z0-9_-]*|TODO\([a-z]+\)|to be added|tag pending",
                     re.IGNORECASE)
UPPER = re.compile(r"<[A-Z][A-Z0-9_]{2,}>")


def load_allow(path: Path) -> list[tuple[str, str]]:
    rules = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        glob, _, token = s.partition(" ")
        if not token.strip():
            sys.exit(f"{path}:{n}: want '<path glob> <placeholder text>'")
        rules.append((glob, token.strip()))
    return rules


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(HERE.parents[2]))
    ap.add_argument("--allow", default=str(HERE.parent / "placeholders_allowed.txt"))
    a = ap.parse_args(argv)
    root = Path(a.root)
    rules = load_allow(Path(a.allow))
    files = subprocess.run(["git", "-C", str(root), "ls-files", "*.md"], capture_output=True, text=True,
                           check=True).stdout.split()
    files = [f for f in files if not f.startswith(("sports/", "tasks/"))]
    bad, used = [], set()
    for rel in files:
        try:
            lines = (root / rel).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for n, line in enumerate(lines, 1):
            for m in PATTERN.finditer(line):
                tok = m.group(0)
                if tok.startswith("<") and not UPPER.fullmatch(tok):      # <a href...> and other lower-case tags
                    continue
                hit = [i for i, (g, t) in enumerate(rules) if fnmatch.fnmatch(rel, g) and t.lower() == tok.lower()]
                if hit:
                    used.update(hit)
                else:
                    bad.append(f"{rel}:{n}: unfilled placeholder {tok!r}")
    for i, (g, t) in enumerate(rules):
        if i not in used:
            print(f"placeholders: allowlist line '{g} {t}' matches nothing any more (remove it)")
    for b in bad:
        print(b)
    print(f"placeholders: {len(files)} Markdown file(s), {len(bad)} unfilled placeholder(s) not in {Path(a.allow).name}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
