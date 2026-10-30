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
        gw = ((summ.get("seats") or {}).get(s) or {}).get("gateway") or {}     # link.gateway_use (T16)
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
                         "deploys": sd.get(str(r["n"])) or [], "manifest": str(ctl / s / r["manifest"]),
                         "gateway_requests": ((gw.get("by_snapshot") or {}).get(str(r["n"]), 0)
                                              if gw.get("basis") == "gateway_log" else None)})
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


def cmd_replay(a) -> int:
    """eo replay-controller: rerun a controller snapshot (framework/ckpt/replay.py)."""
    import os  # noqa: PLC0415
    from . import replay  # noqa: PLC0415
    if a.runs_dir:
        os.environ["EO_RUNS_DIR"] = str(Path(a.runs_dir).resolve())
    kw = {"vs": a.vs, "level": a.level, "backend": a.backend, "site": a.site, "scheduler": a.scheduler,
          "grace_s": a.grace}
    log = lambda m: print(f"[replay-controller] {m}", flush=True)  # noqa: E731
    gw = {"gateway": a.gateway}                 # the post-match step keeps its own (the default, cut)
    if a.post_match:                    # the post-match step's check of a Run (framework/ckpt/postmatch.py)
        from framework.run import tasks  # noqa: PLC0415
        from . import postmatch  # noqa: PLC0415
        fx = canon.read_json(Path(a.run) / "fixture.json", {}) or {}
        task = tasks.resolve((fx.get("task") or {}).get("key"))
        res = postmatch.run(Path(a.run), [a.seat], task, log=log, acts=a.acts, match_s=a.match_s, **kw)
        print(json.dumps(res["seats"][a.seat], indent=1))
        r = res["seats"][a.seat]
        return 0 if r.get("playable") == "yes" or (r.get("fallback") or {}).get("playable") == "yes" else 1
    drop = tuple(a.drop or ())
    if a.playable:
        row = replay.playable(a.run, a.seat, snapshot=a.snapshot, deploy=a.deploy,
                              seed=int(a.seeds.split(",")[0]) if a.seeds else None, acts=a.acts,
                              match_s=a.match_s, log=log, state=a.state or "restore", drop=drop, **gw, **kw)
        print(json.dumps(row, indent=1))
        return 0 if row["playable"] == "yes" else 1
    if not a.seeds:
        raise SystemExit("eo replay-controller: give --seeds (held-out seeds; never the hidden official ones)")
    res = replay.run_matches(a.run, a.seat, snapshot=a.snapshot, deploy=a.deploy,
                             seeds=[int(x) for x in a.seeds.split(",") if x], parallel=a.parallel, out=a.out,
                             log=log, state=a.state or "fresh", drop=drop, **gw, **kw)
    print(json.dumps({"pooled": res["pooled"], "snapshot": res["snapshot"], "launch": res["launch"],
                      "state": res["state"], "state_files": len(res["state_files"]),
                      "gateway": res["gateway"], "depends_on_online_model": res["depends_on_online_model"],
                      **({"seed_warning": res["seed_warning"]} if res.get("seed_warning") else {})},
                     indent=1))
    return 0


def cmd_post_match(a) -> int:
    """eo post-match: the deferred post-match checks (framework/ckpt/postmatch.py; post_match_check = record, the
    default when a batch scheduler ran the match), one Run after another."""
    import os  # noqa: PLC0415
    from framework.run import tasks  # noqa: PLC0415
    from . import postmatch  # noqa: PLC0415
    if a.runs_dir:
        os.environ["EO_RUNS_DIR"] = str(Path(a.runs_dir).resolve())
    todo = postmatch.pending(a.paths)
    if a.list:
        for rd, seats in todo:
            print(f"{rd}\t{','.join(seats)}")
        return 0
    log = lambda m: print(f"[post-match] {m}", flush=True)  # noqa: E731
    kw = {"backend": a.backend, "site": a.site, "scheduler": a.scheduler, "grace_s": a.grace}
    bad = 0
    for rd, seats in todo:
        fx = canon.read_json(rd / "fixture.json", {}) or canon.read_json(rd.parent / "fixture.json", {}) or {}
        try:
            task = tasks.resolve((fx.get("task") or {}).get("key"))
            res = postmatch.run(rd, seats, task, log=log, **kw)
        except Exception as e:  # noqa: BLE001  (one Run's failure never stops the batch)
            bad += 1
            log(f"{rd}: {type(e).__name__}: {e}")
            continue
        for s, r in res["seats"].items():
            fb = r.get("fallback") or {}
            log(f"{rd} {s}: {r.get('submitted')} playable={r.get('playable')}"
                + (f" fallback={fb.get('playable')}" if fb.get("used") else ""))
    log(f"{len(todo)} Run(s) checked, {bad} failed")
    return 1 if bad else 0


def register(sub) -> None:
    p = sub.add_parser("controllers", help="the controller snapshots of Runs (each deploy of each seat)")
    p.add_argument("runs", nargs="+", help="Run directories (a Persistent line: in round order)")
    p.add_argument("--seat", default=None)
    p.add_argument("--versions", action="store_true", help="one row per distinct controller")
    p.add_argument("--json", action="store_true")
    p.set_defaults(f=cmd_controllers)
    p = sub.add_parser("replay-controller", help="rerun a seat's controller snapshot (no model) on seeds vs a level / "
                       "opponent, or its playable check (--playable)")
    p.add_argument("run", help="the Run directory whose snapshot is replayed")
    p.add_argument("--seat", required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--snapshot", type=int, default=None, help="snapshot n (default: the last deploy "
                   "row's process with the files it actually ran: its program files as loaded, the newest config / "
                   "data / weights files; the final files when only those changed after it)")
    g.add_argument("--deploy", type=int, default=None, help="the snapshot linked to this deploy row")
    p.add_argument("--vs", default="oracle", help="the task's other entrant seats: an entry (oracle, nop, a file) or "
                   "RUN_DIR:SEAT[#N] (another snapshot)")
    p.add_argument("--level", default=None, help="the platform opponent's level (RCB_LEVEL)")
    p.add_argument("--seeds", default=None, help="comma-separated; a non-dev seed is recorded as the fixture's "
                   "seed override (diagnostic, unofficial)")
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--backend", default="compose", choices=("compose", "apptainer"))
    p.add_argument("--site", default=None)
    p.add_argument("--scheduler", default=None, choices=("slurm", "local"))
    p.add_argument("--grace", type=float, default=20.0)
    p.add_argument("--runs-dir", default=None, help="where the replay Runs go (default: $EO_RUNS_DIR / runs/)")
    p.add_argument("--out", default=None, help="metrics.json's directory (default <run>/controllers/replays/...)")
    p.add_argument("--playable", action="store_true", help="the playable check: one short match on the first dev "
                   "seed (or --seeds' first), ended after --acts applied acts or --match-s s")
    p.add_argument("--post-match", action="store_true", help="the post-match step's check: the seat's controller.toml "
                   "(collected after the post-match window) checked for playability, else the fallback (the last "
                   "deploy's program); controllers/postmatch.json")
    p.add_argument("--acts", type=int, default=20)
    p.add_argument("--match-s", type=float, default=300)
    p.add_argument("--state", default=None, choices=("fresh", "restore"), help="the program's own runtime state "
                   "(files it wrote while it ran: a learned map, a pickled state, logs; framework/ckpt/replay.py "
                   "state_files): fresh leaves it out, restore puts it back. Default fresh for the re-test on --seeds, "
                   "restore for --playable; recorded in launch.json and metrics.json / playable.json")
    p.add_argument("--drop", action="append", default=None, metavar="GLOB", help="also treat seat paths matching "
                   "GLOB as runtime state (repeatable; e.g. '*/course_map.json')")
    p.add_argument("--gateway", default="cut", choices=("cut", "allow"), help="the replayed seat's model gateway: "
                   "cut (default: every model request refused, no token spent) or allow (no model lock; the replay "
                   "adds no credentials); recorded in launch.json with whether the version contacted the gateway in "
                   "its match")
    p.set_defaults(f=cmd_replay)
    p = sub.add_parser("post-match", help="the deferred post-match checks: every Run under the paths whose "
                       "controllers/postmatch.json has an unchecked seat (post_match_check = record)")
    p.add_argument("paths", nargs="+", help="Run directories or directories holding Runs")
    p.add_argument("--list", action="store_true", help="only list the pending Runs and seats")
    p.add_argument("--backend", default="compose", choices=("compose", "apptainer"))
    p.add_argument("--site", default=None)
    p.add_argument("--scheduler", default=None, choices=("slurm", "local"))
    p.add_argument("--grace", type=float, default=20.0)
    p.add_argument("--runs-dir", default=None, help="where the replay Runs go (default: $EO_RUNS_DIR / runs/)")
    p.set_defaults(f=cmd_post_match)
