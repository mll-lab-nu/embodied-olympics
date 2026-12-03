#!/usr/bin/env python3
"""No document asks the reader to check out a git tag other than the published release tag.

    python3 tools/ci/check-doc-tags.py

The published tag is RELEASE_TAG. Earlier versions (v1.0.0, its release candidates) may be named as facts about the
first edition, identified by their commits; a document must not send the reader to them as tags. Scans the tracked
Markdown files outside sports/ and tasks/ for (1) `git checkout` / `git switch` / `clone --branch` of a version name,
(2) "check out" or "tag" followed by a version name, (3) a "tag" column or heading with an earlier version. Exit 1 on a
hit, with file:line.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE_TAG = "v1.0.1"
VER = r"`?(v\d+\.\d+\.\d+(?:-[A-Za-z0-9.]+)?)`?"
PATTERNS = [
    re.compile(r"git\s+(?:checkout|switch)\s+(?:--detach\s+)?" + VER),
    re.compile(r"--branch[ =]" + VER),
    re.compile(r"check\s*out\s+(?:the\s+)?(?:tag\s+)?" + VER, re.IGNORECASE),
    re.compile(r"\btags?\s+" + VER, re.IGNORECASE),
    re.compile(VER + r"\s+tag\b", re.IGNORECASE),
]


def main() -> int:
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.md"], capture_output=True, text=True,
                           check=True).stdout.split()
    bad = []
    for rel in files:
        if rel.startswith(("sports/", "tasks/")):
            continue
        try:
            lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for n, line in enumerate(lines, 1):
            for pat in PATTERNS:
                for m in pat.finditer(line):
                    if m.group(1) != RELEASE_TAG:
                        bad.append(f"{rel}:{n}: refers to {m.group(1)} as a tag to check out (only {RELEASE_TAG} is "
                                   f"published; name an earlier version by its commit)")
    for b in bad:
        print(b)
    print(f"doc tags: {len(files)} Markdown file(s), {len(bad)} reference(s) to an unpublished tag")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
