#!/usr/bin/env python3
"""Every environment variable of the repository is documented in docs/ENV.md, and docs/ENV.md lists no variable the
code no longer has. Static, standard library only, about a second.

    check-env-doc.py [--root DIR] [--list]

The names: every token (RO|RCB|EO)_[A-Z0-9_]+ in the tracked .py / .sh / .bash / .yml / .yaml / .toml files, the
Dockerfiles and the extensionless scripts with a #! line (git ls-files), outside SKIP_PREFIXES (generated task copies,
the sports and tools that leave the repository). IGNORE names the few tokens of that shape that are no environment
variable (a Python constant, an output marker, a stale mention in a comment), each with its reason.

docs/ENV.md: the first cell of every table row holds one or more `NAME`s in backticks. A name may be a pattern with
placeholders: <SEAT> (a seat id: A, B2), <KIND> (a worker kind: CAMERA, PLAN), <N> (a number), <VAR>, <ID>, <ROLE>
(any upper-case word, a free word). A code name is documented when a row names it or a pattern matches it.

Findings:
  missing   a name in the code that no row documents (add a row to docs/ENV.md; new variables use the EO_ prefix)
  stale     a row whose name no code has any more: an exact name no scanned file mentions, or a pattern that matches
            no code name and whose literal part up to the first placeholder (e.g. RO_SEAT_ENV_) appears in no file
            followed by a placeholder-like character ({, $, <, a lower-case letter)

Exit status: 0 clean, 1 on a finding, 2 when the scan cannot run (no git, no docs/ENV.md)."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = "docs/ENV.md"
SELF = ("tools/ci/check-env-doc.py", "tools/ci/test_check_env_doc.py")
LEAVING = ("airhockey", "archery", "badminton", "basketball", "billiards", "bowling", "curling", "darts", "discgolf",
           "discus", "fencing", "flagfootball", "foosball", "golf", "racing", "sim3d", "soccer", "tabletennis", "tennis",
           "tennis_h1")
SKIP_PREFIXES = ("tasks/", "framework/task/plugin_facts/", "tools/olympiad/", "tools/pilots/soccer_joint/",
                 "tools/sim3d_strong/", *(f"sports/{s}/" for s in LEAVING))
SUFFIXES = {".py", ".sh", ".bash", ".yml", ".yaml", ".toml"}
IGNORE = {
    "EO_FACTS": "a line marker on the facts probe's stdout (framework/task/facts.py), not a variable",
    "EO_VERDICT_FIELDS": "a class constant in tools/conformance.py",
    "RO_PRACTICE": "a Python string constant in tools/generate.py (the seat's ro_practice.py source)",
    "RO_HARBOR_PIN": "a shell variable of tools/olympiad/v02_run.sh that framework/backends/harbor.py parses from the "
                     "file; never read from the environment",
    "RO_SIM_BASE": "mentioned in a comment of core/practice.py; nothing reads it",
    "RO_CAMERA_MODEL": "mentioned in comments of core/realtime.py and core/stream.py; nothing reads it",
}

NAME = re.compile(r"(?<![A-Za-z0-9_])((?:RO|RCB|EO)_[A-Z0-9_]*[A-Z0-9])(?![A-Za-z0-9_{$<*])")
FRAGMENT = re.compile(r"(?<![A-Za-z0-9_])((?:RO|RCB|EO)_[A-Z0-9_]*_)(?=[a-z{$<*])")
ROW = re.compile(r"^\|\s*([^|]*`[^|]*)\|")
DOC_NAME = re.compile(r"`((?:RO|RCB|EO)_[A-Za-z0-9_<>]+)`")
PLACEHOLDERS = {"SEAT": "[A-Z][0-9]{0,2}", "KIND": "[A-Z]{1,16}", "N": "[0-9]+", "VAR": "[A-Z][A-Z0-9_]*",
                "ID": "[A-Za-z0-9]+", "ROLE": "[A-Za-z0-9]+"}


def scanned(files: list[str]) -> list[str]:
    out = []
    for f in files:
        if f in SELF or f.startswith(SKIP_PREFIXES):
            continue
        p = Path(f)
        if p.suffix in SUFFIXES or p.name.startswith("Dockerfile") or not p.suffix:
            out.append(f)
    return out


def tracked(root: Path) -> list[str]:
    r = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"git ls-files failed in {root}: {r.stderr.strip()}")
    return [f for f in r.stdout.split("\0") if f]


def code_names(root: Path, files: list[str]) -> tuple[dict, set]:
    """{name: first "file:line"} of the full names, and the set of fragments (a name's literal part before a
    placeholder: RO_SEAT_ENV_ in f"RO_SEAT_ENV_{var}_{seat}")."""
    names, frags = {}, set()
    for f in scanned(files):
        try:
            text = (root / f).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if not Path(f).suffix and not text.startswith("#!") and not Path(f).name.startswith("Dockerfile"):
            continue                                    # an extensionless data file, not a script
        if "RO_" not in text and "RCB_" not in text and "EO_" not in text:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for m in NAME.finditer(line):
                names.setdefault(m.group(1), f"{f}:{i}")
            frags.update(FRAGMENT.findall(line))
    return names, frags


def doc_names(text: str) -> dict:
    """{documented name or pattern: line number} from the first cell of the table rows."""
    out = {}
    for i, line in enumerate(text.splitlines(), 1):
        m = ROW.match(line)
        if m:
            for n in DOC_NAME.findall(m.group(1)):
                out.setdefault(n, i)
    return out


def pattern_re(name: str) -> re.Pattern:
    parts = re.split(r"<([A-Z]+)>", name)
    rx = "".join(re.escape(p) if k % 2 == 0 else PLACEHOLDERS.get(p, "[A-Za-z0-9_]+") for k, p in enumerate(parts))
    return re.compile(f"^{rx}$")


def findings(names: dict, frags: set, documented: dict) -> tuple[list, list]:
    exact = {n for n in documented if "<" not in n}
    patterns = {n: pattern_re(n) for n in documented if "<" in n}
    missing = sorted(n for n in names if n not in IGNORE and n not in exact
                     and not any(rx.match(n) for rx in patterns.values()))
    stale = sorted(n for n in exact if n not in names)
    for n, rx in patterns.items():
        lead = n.split("<", 1)[0]
        if not any(rx.match(c) for c in names) and lead not in frags:
            stale.append(n)
    return missing, sorted(stale)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT, help="the repository (default: this checkout)")
    ap.add_argument("--list", action="store_true", help="print every code name with where it is first seen")
    a = ap.parse_args(argv)
    doc = a.root / DOC
    if not doc.is_file():
        print(f"FAIL [env doc] {DOC} is missing")
        return 2
    try:
        names, frags = code_names(a.root, tracked(a.root))
    except (RuntimeError, OSError) as e:
        print(f"FAIL [env doc] {e}")
        return 2
    documented = doc_names(doc.read_text(encoding="utf-8"))
    if a.list:
        for n in sorted(names):
            print(f"{n}\t{names[n]}{'  (ignored: ' + IGNORE[n] + ')' if n in IGNORE else ''}")
    missing, stale = findings(names, frags, documented)
    for n in missing:
        print(f"FAIL [env doc] {n} ({names[n]}) is not in {DOC}: add a row (Variable | Default | Meaning | Read in)")
    for n in stale:
        print(f"FAIL [env doc] {DOC}:{documented[n]}: {n} is in no scanned file any more: remove the row")
    live = [n for n in names if n not in IGNORE]
    by = {p: sum(n.startswith(p + "_") for n in live) for p in ("RO", "RCB", "EO")}
    print(f"env doc: {len(live)} names in the code (RO_ {by['RO']}, RCB_ {by['RCB']}, EO_ {by['EO']}), "
          f"{len(documented)} names documented in {DOC}; {len(missing)} missing, {len(stale)} stale")
    return 1 if missing or stale else 0


if __name__ == "__main__":
    sys.exit(main())
