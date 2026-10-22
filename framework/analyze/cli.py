"""eo analyze: post-match analysis of sealed Runs (offline, no model calls).

  eo analyze RUN_DIR [--json] [--out DIR] [--no-write]
        writes analysis.json + analysis.md next to the Run (or in DIR); --json prints the analysis
  eo analyze --compare RUN_DIR... [--seat S] [--json] [--out DIR]
        a series (a persistent line or a set of fresh Runs): a row per Run for seat S (default: the first seat),
        trends and findings; prints the table (or JSON), and writes compare.json + compare.md into DIR when given

RUN_DIR is a Run directory (run.json), a fixture directory (its last attempt) or a Run ID under the runs root.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import compare as cmp_mod
from .load import RunDirError, load
from .render import markdown
from .single import analyze


def write(a: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pj, pm = out_dir / "analysis.json", out_dir / "analysis.md"
    pj.write_text(json.dumps(a, indent=1, ensure_ascii=False, default=str) + "\n")
    pm.write_text(markdown(a))
    return pj, pm


def run_one(ref, out: Path | None = None, write_files: bool = True) -> dict:
    d = load(ref)
    a = analyze(d)
    if write_files:
        write(a, out or d.path)
    return a


def cmd_analyze(a) -> int:
    try:
        if a.compare:
            outs = [run_one(r, write_files=False) for r in a.runs]
            c = cmp_mod.compare(outs, a.seat)
            if a.out:
                o = Path(a.out)
                o.mkdir(parents=True, exist_ok=True)
                (o / "compare.json").write_text(json.dumps(c, indent=1, ensure_ascii=False, default=str) + "\n")
                (o / "compare.md").write_text(cmp_mod.markdown(c))
            print(json.dumps(c, indent=1, ensure_ascii=False, default=str) if a.json else cmp_mod.markdown(c))
            return 0
        if len(a.runs) != 1:
            raise SystemExit("eo analyze: give one RUN_DIR (or --compare RUN_DIR...)")
        d = load(a.runs[0])
        res = analyze(d)
        if not a.no_write:
            pj, pm = write(res, Path(a.out) if a.out else d.path)
        if a.json:
            print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
        else:
            print(markdown(res))
            if not a.no_write:
                print(f"wrote {pj} and {pm}", file=sys.stderr)
        return 0
    except RunDirError as e:
        raise SystemExit(f"eo analyze: {e}") from e


def register(sub) -> None:
    p = sub.add_parser("analyze", help="post-match analysis of a Run (or --compare a series)",
                       description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--compare", action="store_true", help="a series: one row per Run, trends, findings")
    p.add_argument("--seat", default=None, help="--compare: the seat to follow (default: the first)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", default=None, help="write the files here instead of next to the Run")
    p.add_argument("--no-write", action="store_true", help="print only")
    p.set_defaults(f=cmd_analyze)
