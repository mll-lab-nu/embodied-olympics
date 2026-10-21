"""Task releases (fw_pattern_1020.md 3.8; fwspec task-release.schema.yaml): the Task's formal identity is its release
digest over the TaskSpec, the instruction and the lock file, each canonicalized first:

    d_spec  = sha256(JCS(taskspec.json))
    d_inst  = sha256(instruction.md as UTF-8 with LF line ends)
    d_lock  = sha256(JCS(manifest.lock.json without provenance))
    release = sha256(JCS({"schema": "eo-task-release/1", "taskspec": d_spec, "instruction": d_inst, "lock": d_lock}))

`task_key` is the readable name, `release` the identity: a change of the implementation gives a new release, never a
new name. The generator writes the candidate record (status candidate) next to the Task; `freeze` registers a frozen
record in the release registry, which never overwrites a record (releases/<task_key>/<release hex>.json; another
registry with EO_RELEASES). Only a release whose lock has no gap and whose official image is pinned can be frozen.

    python3 -m framework.task.release digest TASK_DIR             the release digest of a Task directory
    python3 -m framework.task.release freeze TASK_DIR [--equivalence CERT.json] [--registry DIR] [--allow-gaps]
    python3 -m framework.task.release show TASK_KEY [--registry DIR]   the registered releases of a task key
"""
from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path

from . import canon
from .lock import without_provenance

SCHEMA = "eo-task-release/1"
REPO = Path(__file__).resolve().parents[2]
REGISTRY = Path(os.environ.get("EO_RELEASES") or REPO / "releases")


class ReleaseError(ValueError):
    """A release that cannot be registered (a gap, an overwrite, a digest that does not match)."""


def preimage(taskspec: dict, instruction: str, lock: dict) -> dict:
    return {"taskspec": canon.digest_json(taskspec), "instruction": canon.digest_text(instruction),
            "lock": canon.digest_json(without_provenance(lock))}


def release_digest(taskspec: dict, instruction: str, lock: dict) -> tuple[str, dict]:
    pre = preimage(taskspec, instruction, lock)
    return canon.digest_json({"schema": SCHEMA, **pre}), pre


def candidate(taskspec: dict, instruction: str, lock: dict) -> dict:
    """The candidate record the generator writes as release.json (status candidate: development and screening,
    results unofficial)."""
    rel, pre = release_digest(taskspec, instruction, lock)
    return {"schema": SCHEMA, "task_key": taskspec["task_key"], "release": rel, "preimage": pre,
            "status": "candidate", "frozen_at": None, "supersedes": None,
            "equivalence": {"class": f"{taskspec['task_key']}/{rel[len(canon.PREFIX):len(canon.PREFIX) + 12]}",
                            "certified_against": [], "golden": None, "conformance": None}}


def read_task(task: Path) -> tuple[dict, str, dict]:
    task = Path(task)
    ts = json.loads((task / "taskspec.json").read_text())
    inst = (task / "instruction.md").read_text()
    lock = json.loads((task / "manifest.lock.json").read_text())
    return ts, inst, lock


def task_release(task: Path) -> dict:
    """{"task_key", "release", "preimage"} recomputed from a Task directory's three files."""
    ts, inst, lock = read_task(task)
    rel, pre = release_digest(ts, inst, lock)
    return {"task_key": ts["task_key"], "release": rel, "preimage": pre}


def record_path(task_key: str, release: str, registry: Path = None) -> Path:
    registry = Path(registry or REGISTRY)
    return registry / task_key / (release[len(canon.PREFIX):] + ".json")


def registered(task_key: str, registry: Path = None) -> list[dict]:
    """The registered records of a task key, oldest frozen first."""
    d = Path(registry or REGISTRY) / task_key
    rows = [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.is_dir() else []
    return sorted(rows, key=lambda r: (r.get("frozen_at") or "", r["release"]))


def lookup(release: str, registry: Path = None) -> dict | None:
    """The registered record of a release digest (any task key), None when it is not registered."""
    root = Path(registry or REGISTRY)
    hexd = release[len(canon.PREFIX):]
    for p in root.glob(f"*/{hexd}.json") if root.is_dir() else []:
        return json.loads(p.read_text())
    return None


def register(rec: dict, registry: Path = None) -> Path:
    """Write a record into the registry; an existing record is never replaced (the same bytes are a no-op)."""
    p = record_path(rec["task_key"], rec["release"], registry)
    text = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    if p.exists():
        if p.read_text() == text:
            return p
        raise ReleaseError(f"{p}: a record of this release is registered already (records are never overwritten)")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(text)
    os.link(tmp, p)                                     # fails if p appeared meanwhile: no overwrite race
    tmp.unlink()
    return p


def bounds_problem(ts: dict) -> str | None:
    """Why a TaskSpec cannot be frozen for its time bounds (the lead 10-21, FWSPEC-1 option A), else None: the sport
    must declare finite termination bounds (termination.wall_bound_s, the worst-case legal duration) and the safety
    cap must be at least that + 5 % (timing.wall_cap_s = ceil(1.05 x wall_bound_s))."""
    import math  # noqa: PLC0415
    bound = (ts.get("termination") or {}).get("wall_bound_s")
    if not isinstance(bound, (int, float)) or bound <= 0:
        return ("no finite termination bounds (sport.toml [termination]: max_units, max_sim_s ...): the worst-case "
                "legal duration and so the safety cap are unknown; a Task without them cannot freeze")
    cap = (ts.get("timing") or {}).get("wall_cap_s") or 0
    if cap < math.ceil(1.05 * bound - 1e-9):
        return f"wall_cap_s {cap} < ceil(1.05 x wall_bound_s {bound})"
    return None


def freeze(task: Path, equivalence: dict | None = None, registry: Path = None, allow_gaps: bool = False,
           now: str | None = None) -> dict:
    """Register the Task's release as frozen. Refuses a lock with gaps (unless allow_gaps, for rehearsals), an image
    that is not pinned by digest, a practice that exposes an official opponent (framework/task/practice.py; decided
    10-21: practice shows public content only) and a certificate that is not for this release."""
    ts, inst, lock = read_task(task)
    rel, pre = release_digest(ts, inst, lock)
    unbounded = bounds_problem(ts)
    if unbounded and not allow_gaps:  # decided 10-21 (FWSPEC-1 A): never frozen without a finite worst case (a
        raise ReleaseError(f"{ts['task_key']}: {unbounded}")      # rehearsal registry with --allow-gaps aside)
    gaps = (lock.get("provenance") or {}).get("gaps") or []
    if gaps and not allow_gaps:
        raise ReleaseError(f"{ts['task_key']}: the lock has {len(gaps)} gap(s), e.g. {gaps[0]['path']}: "
                           f"{gaps[0]['why']} (a frozen release needs every evaluation dependency declared)")
    if not canon.is_digest(lock["artifacts"]["official_runtime"]["digest"]):
        raise ReleaseError("the official image is not pinned by digest")
    from . import practice  # noqa: PLC0415     (decided 10-21: practice shows public content only)
    pv = practice.violations(Path(task))      # an exposed official opponent always refuses; a declared one is the
    if allow_gaps and practice.marked(Path(task)):    # gap practice.sidecar.opponents (rehearsals may waive gaps)
        pv = [v for v in pv if v["kind"] == "exposed"]
    if pv:
        raise ReleaseError(f"{ts['task_key']}: its practice exposes an official opponent ({pv[0]['kind']}: "
                           f"{pv[0]['where']}: {pv[0]['what']}); decided 10-21: practice shows public content only")
    prev = [r for r in registered(ts["task_key"], registry) if r["status"] == "frozen" and r["release"] != rel]
    rec = candidate(ts, inst, lock)
    rec.update(status="frozen",
               frozen_at=now or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               supersedes=prev[-1]["release"] if prev else None)
    if equivalence is not None:
        if equivalence.get("new") != rel:
            raise ReleaseError(f"the certificate is for {equivalence.get('new')}, not {rel}")
        if equivalence.get("verdict") != "equivalent":
            raise ReleaseError(f"the certificate's verdict is {equivalence.get('verdict')}: no equivalence")
        old = lookup(equivalence["old"], registry)
        rec["equivalence"] = {"class": (old or {}).get("equivalence", {}).get("class", rec["equivalence"]["class"]),
                              "certified_against": [equivalence["old"]],
                              "golden": {"cases": equivalence["golden"]["cases"],
                                         "identical": equivalence["golden"]["identical"]},
                              "conformance": equivalence["conformance"]}
    register(rec, registry)
    return rec


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]

    def opt(name):
        if name in rest:
            i = rest.index(name)
            v = rest[i + 1]
            del rest[i:i + 2]
            return v
        return None
    reg = opt("--registry")
    if cmd == "digest":
        print(json.dumps(task_release(Path(rest[0])), indent=1))
        return 0
    if cmd == "freeze":
        cert = opt("--equivalence")
        allow = "--allow-gaps" in rest
        rest = [x for x in rest if x != "--allow-gaps"]
        try:
            rec = freeze(Path(rest[0]), json.loads(Path(cert).read_text()) if cert else None,
                         Path(reg) if reg else None, allow)
        except ReleaseError as e:
            print(f"freeze refused: {e}", file=sys.stderr)
            return 1
        print(json.dumps(rec, indent=1, sort_keys=True))
        return 0
    if cmd == "show":
        for r in registered(rest[0], Path(reg) if reg else None):
            print(f"{r['release']} {r['status']} {r.get('frozen_at')} class={r['equivalence']['class']}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
