"""Checks of a Task package against its own lock file and release, for the Runner at the start of a match and for the
Judge after it (the Runner checks the image digests at the start; the Judge
checks the fingerprint).

    verify_package(task_dir, images=False) -> report
        recomputes, from the package's files, the digest of every component the lock names (framework.task.lock
        components), the TaskSpec and instruction digests, and the release digest over the three files, and compares
        them with manifest.lock.json and release.json; with images=True also checks that this host has the lock's
        official image with exactly its digest (docker). report = {"ok", "task_key", "release", "problems": [...],
        "components": {name: digest}}. ok is False on any difference: the Runner must not start the match.

    task_identity(dir) -> {"task_key", "release", "preimage"}
        the release recomputed from taskspec.json, instruction.md and manifest.lock.json in `dir` (a Task directory,
        or the verifier's /tests/task copy of them)

    python3 -m framework.task.verify TASK_DIR [--images] [--json]      exit 1 when the package does not match
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import canon, images
from .lock import components, without_provenance
from .release import release_digest, read_task


def task_identity(path: Path) -> dict:
    ts, inst, lock = read_task(path)
    rel, pre = release_digest(ts, inst, lock)
    return {"task_key": ts["task_key"], "release": rel, "preimage": pre}


def verify_package(task: Path, check_images: bool = False, inspect=None) -> dict:
    task = Path(task)
    problems = []
    ts, inst, lock = read_task(task)
    rel, pre = release_digest(ts, inst, lock)
    rec_path = task / "release.json"
    if rec_path.is_file():
        rec = json.loads(rec_path.read_text())
        if rec.get("release") != rel:
            problems.append(f"release.json says {rec.get('release')}, the three files give {rel}")
    else:
        problems.append("no release.json")
    if lock["taskspec"]["digest"] != canon.digest_json(ts):
        problems.append("taskspec.json differs from the lock's digest")
    if lock["instruction"]["digest"] != canon.digest_text(inst):
        problems.append("instruction.md differs from the lock's digest")
    if lock.get("task_key") != ts.get("task_key"):
        problems.append(f"task_key {ts.get('task_key')} != the lock's {lock.get('task_key')}")
    comp = components(task)
    arts = lock["artifacts"]
    for name, dg in sorted(comp.items()):
        want = (arts.get(name) or {}).get("digest")
        if want is None:
            problems.append(f"{name}: in the package, not in the lock")
        elif want != dg:
            problems.append(f"{name}: the package has {dg}, the lock {want}")
    for name in sorted(set(arts) - set(comp) - {"official_runtime", "practice_player_runtime", "world_decl"}):
        problems.append(f"{name}: in the lock, not in the package")
    tests = task / "tests" / "task"
    if tests.is_dir():
        try:
            if task_identity(tests)["release"] != rel:
                problems.append("tests/task (the Judge's copy) is another release")
        except (OSError, ValueError, KeyError) as e:
            problems.append(f"tests/task: {e}")
    if check_images:
        problems += [f"image {p}" for p in (images.verify_local(lock, inspect) if inspect else
                                             images.verify_local(lock))]
    return {"ok": not problems, "task_key": ts["task_key"], "release": rel, "preimage": pre,
            "lock_digest": canon.digest_json(without_provenance(lock)), "components": comp, "problems": problems}


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    rep = verify_package(Path(argv[0]), check_images="--images" in argv)
    if "--json" in argv:
        print(json.dumps(rep, indent=1, sort_keys=True))
    else:
        print(f"{rep['task_key']} {rep['release']}: " + ("package matches its lock" if rep["ok"] else "MISMATCH"))
        for p in rep["problems"]:
            print(f"  {p}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
