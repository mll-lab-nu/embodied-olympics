#!/usr/bin/env python3
"""Entry-identity gate: the Entry digest of every players/players.toml row against the as-run table.

    python3 tools/release/entry_gate.py                       this tree against releases/as_run_v1.0.1.json
    python3 tools/release/entry_gate.py DIR_A DIR_B           two trees (checkouts or extracts with players/ and
                                                              framework/): DIR_A as-run, DIR_B the candidate

An Entry's digest is what a match record names (framework/run/entries.py): a row whose digest changed is a new
entrant. New rows are reported. A kept row with another digest, a row that no longer resolves, a row without an id or
with an id another row has, and a row gone from the candidate that releases/retired_v1.0.1.json does not declare
(with its as-run digest and a reason) fail (exit 1), whatever the other side holds.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "releases" / "as_run_v1.0.1.json"
CODE = r'''
import json, sys
sys.path.insert(0, ".")
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from framework.run import entries
out = []
for p in tomllib.loads(open("players/players.toml").read())["player"]:
    try:
        e = entries.resolve(p["id"])
        out.append([p.get("id"), getattr(e, "digest", None) or e.record.get("digest")])
    except Exception as x:
        out.append([p.get("id"), "ERROR " + type(x).__name__])
print(json.dumps(out))
'''


def rows_table(rows) -> dict:
    """[[id, digest], ...] in players.toml order -> {id: digest}, each row validated on its own: a row without an id
    and every repeat of an id become error values (a repeated row is never folded into one), so they fail whatever
    they are compared with, the same tree included."""
    out, seen = {}, {}
    for i, row in enumerate(rows, 1):
        rid, dig = (row + [None, None])[:2] if isinstance(row, list) else (None, None)
        if not (isinstance(rid, str) and rid.strip()):
            out[f"<row {i} without an id>"] = "ERROR row without an id"
            continue
        seen[rid] = seen.get(rid, 0) + 1
        out[rid] = dig if seen[rid] == 1 else f"ERROR {rid} is {seen[rid]} rows (one row per id)"
    return out


def entry_digests(root: Path) -> dict:
    """id -> Entry digest of every players.toml row, resolved by that tree's own framework (a fresh process)."""
    r = subprocess.run([sys.executable, "-c", CODE], cwd=str(root), capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    if r.returncode != 0 or not lines:
        raise SystemExit(f"entry gate: {root}: the rows did not resolve: {(r.stderr.strip().splitlines() or [''])[-1]}")
    return rows_table(json.loads(lines[-1]))


def bad_digest(x) -> bool:
    """A row that did not resolve to an Entry digest (an error string, an empty value)."""
    return not (isinstance(x, str) and x.startswith("sha256:"))


def compare(a: dict, b: dict, retired: dict | None = None) -> dict:
    """Every candidate row is validated on its own: a row that does not resolve fails even when the as-run side
    failed the same way (two equal error strings are no identity)."""
    retired = retired or {}
    gone = sorted(set(a) - set(b))
    return {"identical": sorted(i for i in b if a.get(i) == b[i] and not bad_digest(b[i])),
            "new": sorted(set(b) - set(a)),
            "retired": [i for i in gone if retired.get(i) == a[i]],
            "differ": sorted((i, a.get(i), b[i]) for i in b if bad_digest(b[i]))
            + sorted((i, a[i], b[i]) for i in b if i in a and a[i] != b[i] and not bad_digest(b[i]))
            + [(i, a[i], "gone, not in releases/retired_v1.0.1.json" if i not in retired else
                f"retired as {retired[i]}, not its as-run digest") for i in gone if retired.get(i) != a[i]]}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if len(argv) == 2:
        a, b, label = entry_digests(Path(argv[0])), entry_digests(Path(argv[1])), argv[0]
    elif not argv:
        try:
            tab = json.loads(TABLE.read_text())
        except (OSError, ValueError) as e:
            print(f"entry gate: {TABLE}: {e}", file=sys.stderr)
            return 2
        a, b, label = tab["entries"], entry_digests(REPO), f"{TABLE.name} ({tab.get('as_run_commit', '?')[:9]})"
    else:
        print("usage: entry_gate.py [DIR_A DIR_B]", file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import identity_gate  # noqa: PLC0415
    r = compare(a, b, identity_gate.load_retired()["entries"] if len(argv) != 2 else {})
    print(f"entry gate against {label}: as-run rows {len(a)}, rows {len(b)}; identical {len(r['identical'])}; "
          f"new {len(r['new'])}; retired {len(r['retired'])}; differing {len(r['differ'])}")
    for i, x, y in r["differ"]:
        print(f"  DIFFERS {i}: {x} -> {y}")
    return 1 if r["differ"] else 0


if __name__ == "__main__":
    sys.exit(main())
