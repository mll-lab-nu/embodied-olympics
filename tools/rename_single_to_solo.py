#!/usr/bin/env python3
"""Rename the competition format `single` to `solo` (Chi 11-05): one entrant competes alone for a result (distance,
time, score: javelin, discus, sprints, a racing time trial), ranked by the mean of its rounds. In sport "singles" is
1 v 1 (our duel); "solo" is performing alone. Backward compatibility is not kept (past results are demos).

    python3 tools/rename_single_to_solo.py [--root DIR] [--dry-run | --check] [-v]
    python3 tools/rename_single_to_solo.py --private-seeds FILE [FILE ...]
    python3 tools/generate.py && python3 tools/generate.py check        # then regenerate the tasks

Idempotent: a second run changes nothing (--check exits 1 if anything is left to rename). Meant for any branch based
on a tree with the format `single`: rebase, run it, regenerate the tasks, review `git diff`, commit. Before running,
look for a format that is already called `solo` next to a `single` one (`git grep -n '"solo": {'`): both would
become one key (tools/test_golden.py had both; its one-seat-against-a-scripted-opponent fixture is now `scripted`).

What it renames (the format id and every name derived from it; the classification is in the PR / handoff
review-notes/handoff/solorename.md):
  paths     tasks/<sport>-single-<...>/ -> tasks/<sport>-solo-<...>/ (git mv; then tools/generate.py rewrites them),
            sports/<sport>/golden/single-<case>/ -> solo-<case>/, tools/olympiad/run_single.sh -> run_solo.sh
  content   the quoted id "single" / 'single' (MatchConfig(format=...), sport.toml format = / formats = lists, the
            TaskSpec preset of framework/task/spec.py, the legacy run kinds of tools/olympiad, the drone / racing
            event kind), [formats.single], hidden-seed cells single/L<n>, task names <sport>-single-<...>, golden
            case names single-<s|random|high|low>..., `single`, "single format", "format single", the preset lists
            single | duel / single / duel / [single, duel], run_single(.sh) / run_{single,..} / run_(single|..),
            --script single, EO_TEST_SINGLE and shapes.single() (framework/run/tests)
  goldens   sports/*/golden/*/episode.jsonl[.gz]: only the header line's cfg format (the rest of the episode is
            recorded data: a baseball "single" hit stays); expected.json: its "source" line
  seeds     sports/*/seed_commitments.json: the cells are re-keyed and the set's sha256 (it hashes the cell names,
            core/seeds.py set_sha256) recomputed, here and in sport.toml [official.hidden_seeds] sha256; the
            commitments themselves are unchanged. The PRIVATE sets ($RO_SEEDS_DIR/<sport>.hidden_seeds.json, outside
            git) need the same re-keying: --private-seeds FILE ... rewrites their cell names in place (mode kept;
            prints cell names only, never a seed or salt)
What it leaves (ordinary English or another meaning): "a single spike", single-seat / single-robot / single source,
a baseball single (hit), a darts single ring, a disc-golf single tree, the soccer_ssl camera layout "single",
badminton / tennis "singles", the plugins' boolean attributes `self.single` (one seat) and `job["single"]`,
framework/analyze/single.py (the analysis of one run), the legacy broadcaster (tools/olympiad/broadcast*, its
recorded logs carry mode "single"), historical reports (docs/benchmarks/archive, docs/audits; docs/benchmarks: the run script's name only), table
tennis texts (its one-seat format is `match`) and docs/TAXONOMY.md.
"""
from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# files never touched by the content rules
SKIP = [
    "tools/rename_single_to_solo.py", "tools/test_rename_single_to_solo.py",
    "docs/TAXONOMY.md",                                   # RoboPaint structure `single`
    "docs/benchmarks/archive/*", "docs/audits/*",         # historical records
    "docs/screening/soccer_ssl/render/*",                 # camera layout "single"
    "sports/soccer_ssl/sim/camera.py",                    # camera layout "single"
    "tools/olympiad/broadcast.py", "tools/olympiad/broadcast/*", "tools/olympiad/test_broadcast_*",
    "tools/olympiad/testdata/*",                          # the legacy broadcaster and its recorded logs
    "sports/*/golden/*/episode.jsonl", "sports/*/golden/*/episode.jsonl.gz",   # header only (golden_headers)
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp", "*.mp4", "*.gz", "*.npz", "*.npy", "*.pdf", "*.stl", "*.obj",
]
# the prose rules (format names in sentences) also leave these: legacy Season-1 texts whose "single" is a legacy task
PROSE_SKIP = ["sports/soccer/README.md", "sports/soccer_hsl/README.md", "sports/tabletennis/*"]
# legacy Season-1 docs: only the renamed run script's name (their "single" is the legacy single-player task)
ID_ONLY = {"docs/benchmarks/*": ("run-script",)}
# a line matching one of these keeps its "single" (another meaning on the same line as a quoted "single")
KEEP_LINE = [re.compile(p) for p in (
    r'"single",\s*"double"', r'"walk",\s*"single"', r'kind="single",\s*bases',   # baseball hits
    r'"ring":\s*"single"',                                                         # darts ring
    r'kind="single"\)',                                                            # disc golf single trees
    r'\bjobs?(?:\[0\])?\["single"\]', r'"single":\s*(?:self\.|match\.)?single\b',                   # badminton / tennis job flag
)]
# the README format labels of the sports whose format was `single`
SOLO_READMES = [f"sports/{s}/README.md" for s in (
    "archery", "basketball", "beachvolleyball", "bowling", "discgolf", "discus", "golf", "hello", "javelin")]

W = r"(?<![\w-])"          # word start that is not after a hyphen
RULES = [  # (name, pattern, replacement, files (globs, None = all), prose)
    ("quoted", re.compile(r"""(["'])single\1"""), r"\1solo\1", None, False),
    ("formats.single", re.compile(r"\bformats\.single\b"), "formats.solo", None, False),
    ("cell", re.compile(r"\bsingle/L(\d)"), r"solo/L\1", None, False),
    ("task-name", re.compile(r"(?<=[a-z0-9_])-single-(?=[a-z])"), "-solo-", None, False),
    ("golden-case", re.compile(W + r"single-(?=(?:s\d+|random|high|low)\b)"), "solo-", None, False),
    ("preset-list", re.compile(r"\bsingle(?=\s*(?:\||/|,)\s*duel\b)"), "solo", None, False),
    ("preset-list", re.compile(r"(?<=\[)single(?=,\s*duel\b)"), "solo", None, False),
    ("run-script", re.compile(r"\brun_single\b"), "run_solo", None, False),
    ("run-script", re.compile(r"(?<=run_[{(])single(?=[,|])"), "solo", None, False),
    ("script-arg", re.compile(r"--script single\b"), "--script solo", None, False),
    ("yaml", re.compile(r"\bformat: single\b"), "format: solo", None, False),
    ("zh-colon", re.compile(W + r"single(?=：)"), "solo", None, False),
    ("test-shape", re.compile(r"\bEO_TEST_SINGLE\b"), "EO_TEST_SOLO", None, False),
    ("test-shape", re.compile(r"\bshapes\.single\(\)"), "shapes.solo()", None, False),
    ("test-shape", re.compile(r"\bdef single\(\) -> str:"), "def solo() -> str:", ["framework/run/tests/shapes.py"], False),
    ("test-shape", re.compile(r"^(\s+)single\(\)(\s+one entrant)", re.M), r"\1solo()  \2", ["framework/run/tests/shapes.py"], False),
    ("test-shape", re.compile(r"\bSINGLE\b"), "SOLO", ["framework/run/tests/test_run.py"], False),
    ("backticked", re.compile(r"`single`"), "`solo`", None, True),
    ("prose", re.compile(W + r"single(?=[- ]format)"), "solo", None, True),
    ("prose", re.compile(W + r"Single(?=[- ]format)"), "Solo", None, True),
    ("prose", re.compile(r"\b([Ff]ormats?) single\b"), r"\1 solo", None, True),
    ("prose", re.compile(r"\*\*Single\*\*"), "**Solo**", SOLO_READMES, True),
    ("prose", re.compile(W + r"Single:(?= )"), "Solo:", SOLO_READMES, True),
    ("fixup", re.compile(r"\bsolo solo\b"), "solo", None, True),
]


def git(root, *a, check=True) -> str:
    return subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=check).stdout


def match(path: str, globs) -> bool:
    return any(fnmatch.fnmatch(path, g) for g in globs)


def rename_paths(root: Path, files: list[str], dry: bool, log) -> list[tuple[str, str]]:
    """The directories / files named after the format: tasks/<x>-single-<y>, sports/<s>/golden/single-<case>,
    tools/olympiad/run_single.sh."""
    moves = {}
    for f in files:
        p = f.split("/")
        if p[0] == "tasks" and len(p) > 2 and re.search(r"(?<=[a-z0-9_])-single-(?=[a-z])", p[1]):
            moves["tasks/" + p[1]] = "tasks/" + re.sub(r"(?<=[a-z0-9_])-single-(?=[a-z])", "-solo-", p[1])
        elif p[0] == "sports" and len(p) > 3 and p[2] == "golden" and re.match(r"single-", p[3]):
            moves["/".join(p[:4])] = "/".join(p[:3] + ["solo-" + p[3][len("single-"):]])
        elif f == "tools/olympiad/run_single.sh":
            moves[f] = "tools/olympiad/run_solo.sh"
    done = []
    for a, b in sorted(moves.items()):
        if (root / b).exists():
            log(f"  path: {b} exists already; {a} left (merge them by hand)")
            continue
        log(f"  mv {a} -> {b}")
        if not dry:
            git(root, "mv", a, b)
        done.append((a, b))
    return done


def rewrite(path: str, text: str, counts: dict) -> str:
    prose_ok = not match(path, PROSE_SKIP)
    only = next((v for g, v in ID_ONLY.items() if fnmatch.fnmatch(path, g)), None)
    out = []
    for line in text.splitlines(keepends=True):
        keep = any(k.search(line) for k in KEEP_LINE)
        for name, pat, rep, globs, prose in RULES:
            if (globs is not None and not match(path, globs)) or (prose and not prose_ok):
                continue
            if only is not None and name not in only:
                continue
            if keep and name in ("quoted", "backticked", "prose"):
                continue
            line, n = pat.subn(rep, line)
            if n:
                counts[name] = counts.get(name, 0) + n
        out.append(line)
    return "".join(out)


def golden_headers(root: Path, files: list[str], dry: bool, counts: dict, log) -> None:
    """A golden episode keeps every recorded row; only its header's cfg format changes (the replay reads the format
    from there). expected.json: its "source" line through the content rules."""
    hdr = re.compile(r'("format":\s*)"single"')
    for f in files:
        if not fnmatch.fnmatch(f, "sports/*/golden/*/episode.jsonl*"):
            continue
        p = root / f
        raw = p.read_bytes()
        gz = f.endswith(".gz")
        data = gzip.decompress(raw) if gz else raw
        first, sep, rest = data.partition(b"\n")
        line = first.decode()
        if '"ev": "header"' not in line and '"ev":"header"' not in line:
            continue
        new, n = hdr.subn(r'\1"solo"', line, count=1)
        if not n:
            continue
        counts["golden-header"] = counts.get("golden-header", 0) + 1
        log(f"  header {f}")
        if not dry:
            body = new.encode() + sep + rest
            p.write_bytes(gzip.compress(body, mtime=0) if gz else body)


def set_sha256(sport: str, cells: dict) -> str:   # = core/seeds.py set_sha256 (SET_SCHEMA "ro-hidden-seeds/2")
    text = "ro-hidden-seeds/2\n" + sport + "\n"
    for c in sorted(cells):
        text += f"[{c}]\n" + "".join(x + "\n" for x in cells[c])
    return hashlib.sha256(text.encode()).hexdigest()


def reseal_seeds(root: Path, dry: bool, counts: dict, log) -> None:
    """After the cells' re-keying: the set's sha256 hashes the cell names, so seed_commitments.json and sport.toml
    [official.hidden_seeds] sha256 get the digest of the re-keyed cells (same commitments)."""
    for pub in sorted(root.glob("sports/*/seed_commitments.json")):
        d = json.loads(pub.read_text())
        cells, old = d.get("cells") or {}, d.get("sha256")
        if not old or not cells:
            continue
        new = set_sha256(d["sport"], cells)
        if new == old:
            continue
        counts["seed-sha256"] = counts.get("seed-sha256", 0) + 1
        log(f"  sha256 {pub.parent.name}: {old[:12]} -> {new[:12]}")
        if dry:
            continue
        pub.write_text(pub.read_text().replace(old, new))
        toml = pub.parent / "sport.toml"
        if toml.exists() and old in toml.read_text():
            toml.write_text(toml.read_text().replace(old, new))


def rekey_private(paths: list[str]) -> int:
    """Re-key the cells of private seed sets in place (single -> solo, single/L<n> -> solo/L<n>). Prints cell names
    only."""
    for f in paths:
        p = Path(f)
        d = json.loads(p.read_text())
        cells = d.get("cells") or {}
        ren = {c: re.sub(r"^single(?=$|/)", "solo", c) for c in cells}
        if all(a == b for a, b in ren.items()):
            print(f"{p.name}: nothing to re-key ({', '.join(sorted(cells))})")
            continue
        d["cells"] = {ren[c]: v for c, v in cells.items()}
        mode = p.stat().st_mode & 0o777
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".")
        with os.fdopen(fd, "w") as fh:
            json.dump(d, fh, indent=1)
            fh.write("\n")
        os.chmod(tmp, mode)
        os.replace(tmp, p)
        print(f"{p.name}: " + ", ".join(f"{a} -> {b}" for a, b in ren.items() if a != b))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--dry-run", action="store_true", help="report, change nothing")
    ap.add_argument("--check", action="store_true", help="exit 1 if anything is left to rename (implies --dry-run)")
    ap.add_argument("--private-seeds", nargs="+", metavar="FILE", help="re-key private seed sets instead")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.private_seeds:
        return rekey_private(a.private_seeds)
    root, dry = Path(a.root), a.dry_run or a.check
    log = print if a.verbose else (lambda *_: None)
    files = git(root, "ls-files").split("\n")
    files = [f for f in files if f]
    counts: dict = {}
    moves = rename_paths(root, files, dry, log)
    counts["paths"] = len(moves)
    if not dry:
        files = [f for f in git(root, "ls-files").split("\n") if f]
    changed = 0
    for f in files:
        if match(f, SKIP):
            continue
        p = root / f
        if not p.is_file() or p.is_symlink():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if "single" not in text and "Single" not in text and "SINGLE" not in text:
            continue
        new = rewrite(f, text, counts)
        if new != text:
            changed += 1
            log(f"  edit {f}")
            if not dry:
                p.write_text(new, encoding="utf-8")
    counts["files"] = changed
    golden_headers(root, files, dry, counts, log)
    reseal_seeds(root, dry, counts, log)
    left = {k: v for k, v in counts.items() if v}
    print(("would change: " if dry else "changed: ") + (", ".join(f"{k} {v}" for k, v in sorted(left.items())) or "nothing"))
    if not dry and moves:
        print("next: python3 tools/generate.py && python3 tools/generate.py check")
    return 1 if a.check and (left.keys() - {"files"} or left.get("files")) else 0


if __name__ == "__main__":
    sys.exit(main())
