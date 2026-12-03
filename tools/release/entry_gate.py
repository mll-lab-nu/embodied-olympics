#!/usr/bin/env python3
"""Entry-identity gate: the Entry digest of every players/players.toml row against the as-run table.

    python3 tools/release/entry_gate.py                       this tree against releases/as_run_v1.0.1.json
    python3 tools/release/entry_gate.py DIR_A DIR_B           two trees (checkouts or extracts with players/ and
                                                              framework/): DIR_A as-run, DIR_B the candidate

An Entry's digest is what a match record names (framework/run/entries.py): a row whose digest changed is a new
entrant. Rows dropped from the candidate and new rows are reported; a kept row with another digest, or a row that no
longer resolves, fails (exit 1).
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
out = {}
for p in tomllib.loads(open("players/players.toml").read())["player"]:
    try:
        e = entries.resolve(p["id"])
        out[p["id"]] = getattr(e, "digest", None) or e.record.get("digest")
    except Exception as x:
        out[p["id"]] = "ERROR " + type(x).__name__
print(json.dumps(out))
'''


def entry_digests(root: Path) -> dict:
    """id -> Entry digest of every players.toml row, resolved by that tree's own framework (a fresh process)."""
    r = subprocess.run([sys.executable, "-c", CODE], cwd=str(root), capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    if r.returncode != 0 or not lines:
        raise SystemExit(f"entry gate: {root}: the rows did not resolve: {(r.stderr.strip().splitlines() or [''])[-1]}")
    return json.loads(lines[-1])


def compare(a: dict, b: dict) -> dict:
    return {"identical": sorted(i for i in b if a.get(i) == b[i]), "new": sorted(set(b) - set(a)),
            "dropped": sorted(set(a) - set(b)),
            "differ": sorted((i, a[i], b[i]) for i in b if i in a and a[i] != b[i])
            + sorted((i, None, b[i]) for i in b if i not in a and str(b[i]).startswith("ERROR"))}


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
    r = compare(a, b)
    print(f"entry gate against {label}: as-run rows {len(a)}, rows {len(b)}; identical {len(r['identical'])}; "
          f"new {len(r['new'])}; dropped {len(r['dropped'])}; differing {len(r['differ'])}")
    for i, x, y in r["differ"]:
        print(f"  DIFFERS {i}: {x} -> {y}")
    return 1 if r["differ"] else 0


if __name__ == "__main__":
    sys.exit(main())
