"""Validate a Run directory's records against the framework spec's JSON Schemas (fwspec/*.schema.yaml, draft-07 in
YAML): fixture.json (in the fixture directory), run.json, evidence.json, preflight.json, verdict.json, and the
entries the fixture names (the runs' _entries store). Needs PyYAML and jsonschema (the spec's own checker needs them
too); the spec directory comes from --spec or $EO_FWSPEC_DIR (it is not part of this repository yet).

    python3 -m framework.run.spec_check RUN_DIR [RUN_DIR ...] [--spec DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

RECORDS = {"run.json": "eo-run/1", "evidence.json": "eo-evidence/1", "preflight.json": "eo-preflight/1",
           "verdict.json": "eo-verdict/1"}


def load_schemas(spec_dir: Path):
    import yaml  # noqa: PLC0415
    by_id, by_title = {}, {}
    for f in sorted(glob.glob(str(Path(spec_dir) / "*.schema.yaml"))):
        s = yaml.safe_load(open(f, encoding="utf-8"))
        by_id[s["$id"]] = s
        if str(s.get("title", "")).startswith("eo-"):
            by_title[s["title"]] = s
    return by_id, by_title


def validate_record(rec: dict, by_id: dict, by_title: dict) -> list[str]:
    import jsonschema  # noqa: PLC0415
    schema = by_title.get(rec.get("schema"))
    if schema is None:
        return [f"no schema {rec.get('schema')!r} in the spec"]
    resolver = jsonschema.RefResolver(base_uri=schema["$id"], referrer=schema, store=by_id)
    v = jsonschema.Draft7Validator(schema, resolver=resolver)
    return [f"{'/'.join(map(str, e.absolute_path)) or '(top)'}: {e.message[:300]}"
            for e in sorted(v.iter_errors(rec), key=lambda e: list(map(str, e.absolute_path)))]


def check_run_dir(run_dir: Path, spec_dir: Path) -> dict:
    by_id, by_title = load_schemas(spec_dir)
    run_dir = Path(run_dir)
    out = {}
    fx = run_dir.parent / "fixture.json"
    files = [(fx, "eo-fixture/1")] + [(run_dir / f, t) for f, t in RECORDS.items()]
    for p, title in files:
        if not p.is_file():
            out[p.name] = ["missing"]
            continue
        rec = json.loads(p.read_text())
        out[p.name] = validate_record(rec, by_id, by_title)
    f = json.loads(fx.read_text()) if fx.is_file() else {}
    store = run_dir.parent.parent / "_entries"
    for seat, ref in (f.get("seats") or {}).items():
        p = store / (str(ref.get("entry_digest", "")).split(":", 1)[-1] + ".json")
        if p.is_file():
            out[f"entry {seat} {ref.get('entry')}"] = validate_record(json.loads(p.read_text()), by_id, by_title)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--spec", default=os.environ.get("EO_FWSPEC_DIR"))
    a = ap.parse_args(argv)
    if not a.spec:
        print("give --spec DIR or set EO_FWSPEC_DIR (the fwspec directory with *.schema.yaml)", file=sys.stderr)
        return 2
    bad = 0
    for d in a.run_dirs:
        res = check_run_dir(Path(d), Path(a.spec))
        for name, errs in res.items():
            bad += len(errs)
            print(f"{d} {name}: {'ok' if not errs else ''}")
            for e in errs:
                print(f"    {e}")
    print(f"{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
