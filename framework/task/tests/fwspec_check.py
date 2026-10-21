#!/usr/bin/env python3
"""Validate generated Task records against the framework spec's schemas (review-notes/handoff/fwspec/*.schema.yaml,
the draft's own checker check_examples.py for loading them): every task's taskspec.json (eo-taskspec/1),
manifest.json (eo-task-manifest/1), manifest.lock.json (eo-task-lock/1) and release.json (eo-task-release/1), plus
the digest chain (lock -> taskspec / instruction, release -> preimage). Needs PyYAML and jsonschema (not in CI's
python: run it with an interpreter that has them, e.g. the Harbor venv).

    python fwspec_check.py SCHEMA_DIR TASK_DIR [TASK_DIR ...] [--summary]

Exit 1 on any schema error. Errors on fields the lock names as gaps are counted apart ("gap"), the rest are
"divergence"."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
from framework.task import canon  # noqa: E402
from framework.task.lock import without_provenance  # noqa: E402

FILES = {"taskspec.json": "eo-taskspec/1", "manifest.json": "eo-task-manifest/1",
         "manifest.lock.json": "eo-task-lock/1", "release.json": "eo-task-release/1"}


def load_checker(schema_dir: Path):
    spec = importlib.util.spec_from_file_location("check_examples", schema_dir / "check_examples.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv) -> int:
    summary = "--summary" in argv
    argv = [a for a in argv if a != "--summary"]
    schema_dir, tasks = Path(argv[0]), [Path(a) for a in argv[1:]]
    ce = load_checker(schema_dir)
    store, by_type = ce.load_schemas()
    if ce.ERRORS:
        print("schema errors:", ce.ERRORS)
        return 2
    kinds: Counter = Counter()
    bad = 0
    for t in tasks:
        lock = json.loads((t / "manifest.lock.json").read_text())
        gaps = " ".join(g["path"] for g in (lock.get("provenance") or {}).get("gaps") or [])
        for f, kind in FILES.items():
            rec = json.loads((t / f).read_text())
            for e in ce.validator(by_type[kind], store).iter_errors(rec):
                path = ".".join(str(p) for p in e.absolute_path)
                head = path.split(".")[0] if path else ""
                gap = bool(path) and any(seg and seg in gaps for seg in (path, ".".join(path.split(".")[:2]),
                                                                        head))
                kinds["gap" if gap else "divergence"] += 1
                if not gap:
                    bad = 1
                if not summary or not gap:
                    print(f"{'GAP ' if gap else 'DIVERGENCE '}{t.name}/{f}: {path}: {e.message[:200]}")
        ts = json.loads((t / "taskspec.json").read_text())
        rel = json.loads((t / "release.json").read_text())
        inst = (t / "instruction.md").read_text()
        want = {"lock.taskspec": canon.digest_json(ts), "lock.instruction": canon.digest_text(inst)}
        have = {"lock.taskspec": lock["taskspec"]["digest"], "lock.instruction": lock["instruction"]["digest"]}
        pre = {"taskspec": canon.digest_json(ts), "instruction": canon.digest_text(inst),
               "lock": canon.digest_json(without_provenance(lock))}
        if rel["preimage"] != pre:
            have["release.preimage"], want["release.preimage"] = rel["preimage"], pre
        if rel["release"] != canon.digest_json({"schema": "eo-task-release/1", **pre}):
            have["release"], want["release"] = rel["release"], "recomputed"
        for k in have:
            if have[k] != want[k]:
                bad = 1
                print(f"DIGEST {t.name}: {k} {have[k]} != {want[k]}")
    print(f"{len(tasks)} task(s): {kinds['divergence']} divergence(s), {kinds['gap']} gap field error(s)")
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
