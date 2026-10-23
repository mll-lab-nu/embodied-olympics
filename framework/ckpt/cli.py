"""`eo controllers RUN_DIR ...`: every controller snapshot of the given Runs, per seat, in order (a Persistent line:
give its Runs in round order; each Run's fixture says its line and position).

    eo controllers RUN_DIR [RUN_DIR ...] [--seat S] [--versions] [--json]

--versions keeps one row per distinct controller (controller_sha: the program files, the config / data files it reads,
the weights) with
the snapshots and deploy rows that had it. The rows come from <run>/controllers/ (framework/ckpt): never part of the
Run's evidence."""
from __future__ import annotations

import json
from pathlib import Path

from framework.run import canon

from . import link


def versions(run_dir: Path, seat: str | None = None, distinct: bool = False) -> list[dict]:
    """The controller snapshots of one Run: [{run, line, position, seat, n, at, k, why, digest, output_sha,
    program_sha, files, unstored, procs, deploys, manifest}] (distinct: one row per digest, first snapshot, with
    `snapshots` and `deploys` of every snapshot that had it)."""
    run_dir = Path(run_dir)
    ctl = run_dir / "controllers"
    rec = canon.read_json(run_dir / "run.json", {}) or {}
    fx = canon.read_json(run_dir / "fixture.json", {}) or {}
    summ = canon.read_json(ctl / "summary.json", {}) or {}
    out = []
    for s in sorted(p.name for p in ctl.iterdir() if p.is_dir() and (p / "index.jsonl").is_file()) \
            if ctl.is_dir() else []:
        if seat and s != seat:
            continue
        ci = (fx.get("carry_in") or {}).get(s) or {}
        sd = ((summ.get("seats") or {}).get(s) or {}).get("snapshot_deploys") or {}
        rows = []
        for r in link.rows_of(ctl / s):
            rows.append({"run": rec.get("run_id") or str(run_dir), "line": ci.get("line") if isinstance(ci, dict)
                         else None, "position": ci.get("position") if isinstance(ci, dict) else None, "seat": s,
                         "n": r["n"], "at": r.get("t"), "k": r.get("k"), "why": r.get("why"), "digest": r["digest"],
                         "output_sha": r.get("output_sha"), "program_sha": r.get("program_sha"),
                         "config_sha": r.get("config_sha"), "controller_sha": r.get("controller_sha"),
                         "changed": r.get("changed") or {},
                         "files": r.get("files"), "unstored": r.get("unstored"),
                         "procs": [" ".join(p.get("argv") or []) for p in r.get("procs") or []],
                         "deploys": sd.get(str(r["n"])) or [], "manifest": str(ctl / s / r["manifest"])})
        if distinct:
            seen: dict = {}
            for r in rows:                          # a version: program + config / data files + weights
                key = r.get("controller_sha") or r["digest"]
                d = seen.get(key)
                if d is None:
                    seen[key] = dict(r, snapshots=[r["n"]])
                else:
                    d["snapshots"].append(r["n"])
                    d["deploys"] = sorted(set(d["deploys"]) | set(r["deploys"]))
            rows = list(seen.values())
        out += rows
    return out


def cmd_controllers(a) -> int:
    rows = []
    for rd in a.runs:
        rows += versions(Path(rd), a.seat, a.versions)
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    if not rows:
        print("no controller snapshots")
        return 1
    for r in rows:
        where = f"{r['line']}#{r['position']} " if r.get("line") else ""
        snaps = f" snapshots {r['snapshots']}" if "snapshots" in r else ""
        print(f"{where}{r['run']} {r['seat']} n={r['n']:<3} k={r['k']!s:<6} {','.join(r['why']):<14} "
              f"{(r.get('controller_sha') or r['digest'][7:19])[:12]} out={r['output_sha']} cfg={r.get('config_sha')} "
              f"changed={r.get('changed') or {}} files={r['files']} deploys={r['deploys']}{snaps} "
              f"{'; '.join(r['procs'])[:120]}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("controllers", help="the controller snapshots of Runs (each deploy of each seat)")
    p.add_argument("runs", nargs="+", help="Run directories (a Persistent line: in round order)")
    p.add_argument("--seat", default=None)
    p.add_argument("--versions", action="store_true", help="one row per distinct controller")
    p.add_argument("--json", action="store_true")
    p.set_defaults(f=cmd_controllers)
