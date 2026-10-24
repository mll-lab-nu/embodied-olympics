"""After the match: a Run's controller snapshots tied to the world's deployment rows (core/deploys.py: final.json
`deploys`), the entrant's own declaration (controller.toml), and one summary per Run.

A deploy row names its version by program_sha (the act headers: sha256[:16] over /app/output's program files), the
program process (pid in the seat, start time) and its step range (first_k .. last_k). Each row is linked to the
snapshot that holds its files:
    proc+sha   a snapshot taken while that process ran, with those files (output_sha == program_sha)
    sha        the first snapshot with those files
    proc       a snapshot taken while that process ran (its files hashed differently: e.g. more files than the
               client hashes)
    time       none of these: the last snapshot at or before its first act (the world's step k), else the first after
A program speaking HTTP itself sends no identity (actor program_raw, program_sha None: one row for all its acts): the
row gets every snapshot taken during its acts and the program hashes observed from outside (`observed_program_sha`),
so its versions are known after all.

controller.toml (optional, written by the agent in /app/output or any watched root): {entry = "command" | [argv],
cwd = "...", deps = ["pkg==1.2", ...] | "requirements.txt", env = {...}} is read from each snapshot that holds one and
is what the replay starts (framework/ckpt/replay.py); without it the replay starts the program process of the seat's
last deploy row (its `proc`, as recorded in the snapshot that ran it).
"""
from __future__ import annotations

import json
from pathlib import Path

from framework.run import canon

from . import snap

SCHEMA = "eo-controllers/1"
DECLARE = "controller.toml"


def rows_of(seat_dir: Path) -> list:
    f = Path(seat_dir) / "index.jsonl"
    out = []
    if f.is_file():
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def manifest(seat_dir: Path, n: int) -> dict | None:
    return canon.read_json(Path(seat_dir) / f"snap_{int(n):03d}.json")


def _proc_in(row: dict, proc: dict | None) -> bool:
    if not proc or proc.get("pid") is None:
        return False
    return any(p.get("nspid") == proc.get("pid") and (proc.get("start") is None or p.get("start") == proc["start"])
               for p in row.get("procs") or [])


def link_deploy(d: dict, rows: list) -> dict:
    """The snapshot of one deploy row (see the module text)."""
    sha, proc = d.get("program_sha"), d.get("proc")
    out = {"seat": d.get("seat"), "deploy_n": d.get("n"), "actor": d.get("actor"), "program_sha": sha,
           "first_k": d.get("first_k"), "last_k": d.get("last_k"), "acts": d.get("acts"),
           "proc": proc if isinstance(proc, dict) else None}
    if not rows:
        return {**out, "snapshot": None, "by": None}
    if sha is None and d.get("actor") == "program_raw":
        a, b = d.get("first_k"), d.get("last_k")
        during = [r for r in rows if r.get("k") is not None and a is not None and b is not None and a <= r["k"] <= b]
        before = [r for r in rows if r.get("k") is not None and a is not None and r["k"] <= a]
        pick = (before[-1:] + during) or rows[-1:]
        return {**out, "snapshot": pick[0]["n"], "by": "time", "snapshots": [r["n"] for r in pick],
                "observed_program_sha": sorted({r["output_sha"] for r in pick}),
                "observed_all_program_sha": sorted({r["program_sha"] for r in pick})}
    both = [r for r in rows if sha and r.get("output_sha") == sha and _proc_in(r, proc)]
    if both:
        return {**out, "snapshot": both[0]["n"], "by": "proc+sha"}
    same = [r for r in rows if sha and r.get("output_sha") == sha]
    if same:
        return {**out, "snapshot": same[0]["n"], "by": "sha"}
    ran = [r for r in rows if _proc_in(r, proc)]
    if ran:
        return {**out, "snapshot": ran[0]["n"], "by": "proc", "observed_program_sha": ran[0]["output_sha"]}
    k = d.get("first_k")
    timed = [r for r in rows if r.get("k") is not None and k is not None]
    before = [r for r in timed if r["k"] <= k]
    after = [r for r in timed if r["k"] > k]
    pick = (before[-1:] or after[:1] or rows[-1:])[0]
    return {**out, "snapshot": pick["n"], "by": "time", "observed_program_sha": pick["output_sha"]}


def declared(seat_dir: Path, store: snap.Store, man: dict) -> dict | None:
    """The entrant's controller.toml in a snapshot ({path, entry, cwd, deps, env} or {path, error})."""
    hits = sorted((p for p in (man.get("files") or {}) if p.rsplit("/", 1)[-1] == DECLARE),
                  key=lambda p: (not p.startswith("/app/output/"), p.count("/"), p))
    if not hits:
        return None
    path = hits[0]
    sha, _size, _mode, cls = man["files"][path]
    try:
        import tomllib  # noqa: PLC0415
        with store.open(cls, sha) as f:
            d = tomllib.loads(f.read().decode())
    except Exception as e:  # noqa: BLE001
        return {"path": path, "error": f"{type(e).__name__}: {e}"[:300]}
    entry = d.get("entry")
    deps = d.get("deps")
    return {"path": path, "entry": entry if isinstance(entry, (str, list)) else None,
            "cwd": d.get("cwd") if isinstance(d.get("cwd"), str) else None,
            "deps": deps if isinstance(deps, (str, list)) else None,
            "env": {str(k): str(v) for k, v in (d.get("env") or {}).items()} if isinstance(d.get("env"), dict)
            else None}


def finalize(run_dir: Path, store_root: str | Path, seats=None) -> dict | None:
    """controllers/deploys.json and controllers/summary.json of a Run whose snapshots are in place (None: none)."""
    run_dir = Path(run_dir)
    out = run_dir / "controllers"
    if not out.is_dir():
        return None
    store = snap.Store(str(store_root))
    final = canon.read_json(run_dir / "world" / "final.json", {}) or {}
    deploys = [d for d in final.get("deploys") or [] if isinstance(d, dict)]
    seat_names = sorted(seats or [p.name for p in out.iterdir() if p.is_dir() and (p / "index.jsonl").is_file()])
    links, summary = [], {"schema": SCHEMA, "store": str(store_root), "seats": {}}
    for s in seat_names:
        rows = rows_of(out / s)
        mine = [link_deploy(d, rows) for d in deploys if d.get("seat") == s]
        links += mine
        by_snap: dict = {}
        for ln in mine:
            for n in ln.get("snapshots") or ([ln["snapshot"]] if ln.get("snapshot") else []):
                by_snap.setdefault(n, []).append(ln["deploy_n"])
        last = rows[-1] if rows else None
        decl, over, weights = None, [], {}
        if last:
            man = manifest(out / s, last["n"]) or {}
            decl = declared(out / s, store, man)
            weights = man.get("weights") or {}
            over = sorted({p for r in rows for p in (manifest(out / s, r["n"]) or {}).get("weights", {})
                           .get("over_quota", [])}) if any(r.get("over_quota") for r in rows) else []
        summary["seats"][s] = {
            "snapshots": len(rows), "last": last["n"] if last else None,
            "versions": len({r["digest"] for r in rows}),
            # a controller version = program files + the config / data files it reads + its weights (snap.py)
            "controller_versions": len({r.get("controller_sha") or r["digest"] for r in rows}),
            "program_versions": len({r.get("program_sha") for r in rows}),
            "config_versions": len({r.get("config_sha") for r in rows}),
            "changes": {k: sum(1 for r in rows if (r.get("changed") or {}).get(k)) for k in
                        ("program", "config", "weights", "state")},
            "deploys": [{"deploy_n": ln["deploy_n"], "snapshot": ln.get("snapshot"), "by": ln.get("by"),
                         "actor": ln.get("actor")} for ln in mine],
            "snapshot_deploys": {str(k): v for k, v in sorted(by_snap.items())},
            "weights": weights, "over_quota": over, "declared": decl,
            "bytes_new": sum(r.get("new_bytes") or 0 for r in rows),
            "why": {w: sum(1 for r in rows if w in (r.get("why") or [])) for w in
                    ("start", "files", "config", "weights", "proc", "end")}}
    canon.write_json(out / "deploys.json", {"schema": SCHEMA, "deploys": links,
                                            "deploys_overflow": final.get("deploys_overflow")})
    canon.write_json(out / "summary.json", summary)
    return summary
