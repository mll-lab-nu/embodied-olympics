"""Replaying a controller snapshot (opponent_capability_design section 4.1 "可重启检查", 4.3 "冻结评测命令"): a frozen
controller restarted in a clean seat, with no model, through the same Runner and backends as a match.

A snapshot becomes a built-in Entry of kind `controller` (an eo-entry/1 record whose harness adapter is "controller"
and whose args pin the snapshot's digest): its seat gets /solution = a directory made from the snapshot
    files.tar     every stored file of the snapshot at its seat path (/app/output/..., $HOME/..., /tmp/...)
    launch.json   what to start: the entrant's controller.toml when the snapshot holds one (entry, cwd, env), else the
                  program process of the seat's last deploy row (at or before the snapshot): the process that sent its
                  acts (the row's `proc`: pid in the seat + start time) as a snapshot recorded it (argv, cwd, the
                  environment without secrets and without the platform's own variables), else (no deploy row) the
                  program processes recorded at that snapshot or the newest earlier one that has one. The harness's
                  own processes (the harness itself: adapters.toml shell_markers; a script of its package copied into
                  the seat, e.g. the model-request guard) are never started: a match ends with the program gone and only those left, so the last snapshot alone would
                  restart the guard
Which snapshot's files (the default, no --snapshot / --deploy): what the last deploy row's process actually ran
(framework/ckpt/link.py fielded(): its program files as it loaded them, never an edit it did not load, with the newest
config / data / weights files not shown unread, e.g. a plan.json it re-reads each jump), so the seat's last snapshot
when only those changed after the deploy: launch.json `files` = final | deploy | fielded | snapshot says which was
used, `loaded` / `runs_snapshot` / `programs_ran` how, `changed_after_deploy` what changed since what it ran.
    launch.py     opens the seat's session, starts the processes (in a session of their own), sends `start`, answers
                  every review window at once ("a frozen controller", never changed: the status's `ready` map says
                  when this seat still owes one), restarts a process that exits early (at most RESTARTS times),
                  records everything in /logs/agent/launch.jsonl
    solve.sh      the built-in entry's start (the backends run /solution/solve.sh, as for the reference player)
The seat's files are restored, never edited: unstored files (over the weights quota) are listed in launch.json
`missing`. Nothing is installed (the seats have no network; the image is the Task's).

The program's own runtime state (framework_v1 principle A23, task T15): `state` fresh (the default of the frozen
re-test, run_matches / eo replay-controller --seeds) leaves out of files.tar the files the snapshots show the program
itself wrote at run time (state_files(): a file a program process held open for writing, `written_by_program`; a
config / data file a machine kept rewriting, `high_frequency`; a log / state / history file by its name or directory,
as snap.is_config tells them; a non-program file under /tmp; the operator's --drop globs), so a learned map or a
pickled state of the previous match never comes along; the program files, the config / data files the agent wrote and
the weights stay. `state` restore puts every stored file back as before (the playable check's default: can the
controller as it stood restart). Both record it: launch.json `state` and `state_dropped` / `state_restored` ({path:
why}), the entry's args, metrics.json and playable.json.

The model gateway (framework_v1 principle A23, task T16): `gateway` cut (the default) locks the replayed seat's
metering proxy to a model name no model has (GATEWAY_CUT, the seat's THINK_MODEL_<seat>), so every model request of
the frozen controller is refused (403, logged as blocked) and a re-test never spends tokens; allow leaves the proxy as
the backend gives a built-in seat (no model lock; the replay adds no credentials). launch.json records `gateway` and
`gateway_contacted` (did this version contact the gateway in its match: framework/ckpt/link.py gateway_use(), the
requests of the deploy row the replay starts, else of the snapshot) with `depends_on_online_model`; metrics.json and
playable.json repeat them with each replay match's own `gateway_requests` (its gateway log).

    controller_entry(run_dir, seat, snapshot=None, deploy=None, state="fresh", drop=(), gateway="cut") -> EntryView
    solution_dir(entry, task) -> Path          (the backends call it for a `controller` entry)
    run_matches(...) / playable(...)           framework/ckpt/cli.py: eo replay-controller
The team workspace copy (a format with several seats per side; Chi 11-05): when the Run kept the seat's own copy of
the team workspace as of the match end (controllers/<seat>/team_copy.json, snap.team_copy), its files join the
restored files at their seat path (e.g. /team/...), so a program that reads the team workspace finds it in the replay;
launch.json `team_copy` {path, files, bytes, digest, unstored} records it (team=False leaves it out). A Run from before
the copy was kept has none (launch.json says nothing).
A declaration may also come from outside the snapshots (`declare`): the post-match step's controller.toml, which
the seat writes after the final whistle (framework/ckpt/postmatch.py) and comes first; declare=False ignores every
controller.toml (that step's fallback: the last deploy's program process).
The replays are diagnostics: unofficial ad-hoc fixtures (a diagnostic seed is passed as the fixture's recorded seed
override), never shown to the agent, never changing its match result.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
from pathlib import Path

from framework.run import canon

from . import link, snap

KIND = "controller"
STATES = ("fresh", "restore")                       # the program's own runtime state left out / restored (A23)
GATEWAYS = ("cut", "allow")
GATEWAY_CUT = "eo-replay-gateway-cut"                # the cut seat's model lock: no model has this name
RESTARTS = 3
READY_TRIES = 5                                     # a review's ready, sent again while the status says it is owed
PLAYABLE_ACTS = 20                                  # the playable check: applied acts that make a controller playable
MIN_CONCLUSION_SEEDS = 6                            # a pooled re-test on fewer distinct seeds: a warning, not a block
                                                    # (also tools/screen/gates.py and tools/offline_eval.py)
PLATFORM_ENV = ("HOME", "PATH", "PWD", "OLDPWD", "SHLVL", "_", "HOSTNAME", "TERM", "SEAT", "SIM_URL", "LANG", "LC_ALL",
                "USER", "LOGNAME", "SHELL", "MAIL", "PYTHONUNBUFFERED", "TMPDIR")
PLATFORM_PREFIX = ("RO_", "RCB_", "THINK_", "ANTHROPIC", "OPENAI", "AZURE", "OPENROUTER", "NODE_",
                   "NPM_", "NVM_", "HARBOR", "EO_", "APPTAINER", "SINGULARITY", "SLURM", "GIT_", "SSH_", "XDG_",
                   "DEBIAN", "GPG_", "PYTHON_SHA", "PYTHON_VERSION", "PYTHON_PIP", "PIP_", "COLUMNS", "LINES",
                   "CUDA_VISIBLE", "NVIDIA_")


def _store(run_dir: Path) -> snap.Store:
    summ = canon.read_json(Path(run_dir) / "controllers" / "summary.json", {}) or {}
    root = summ.get("store") or str(Path(run_dir).parents[1] / "_controllers")
    return snap.Store(root)


def deploys_of(run_dir: Path, seat: str) -> list:
    """The seat's deploy rows (controllers/deploys.json), by deploy_n, each with its program process `proc` (pid in the
    seat, start time, argv; from the world's final.json when deploys.json does not carry it)."""
    run_dir = Path(run_dir)
    ds = [dict(d) for d in (canon.read_json(run_dir / "controllers" / "deploys.json", {}) or {}).get("deploys") or []
          if isinstance(d, dict) and d.get("seat") == seat]
    if any(not d.get("proc") for d in ds):
        raw = {d.get("n"): d for d in (canon.read_json(run_dir / "world" / "final.json", {}) or {}).get("deploys")
               or [] if isinstance(d, dict) and d.get("seat") == seat}
        for d in ds:
            pr = (raw.get(d.get("deploy_n")) or {}).get("proc")
            if not d.get("proc") and isinstance(pr, dict):
                d["proc"] = pr
    return sorted(ds, key=lambda d: d.get("deploy_n") or 0)


def _changed(seat_dir: Path, a: int, b: int) -> dict:
    """The files that differ between snapshots a and b, by kind (program | config | weights | other): {kind: n} plus
    up to 10 paths per kind under `paths`."""
    ma, mb = link.manifest(seat_dir, a) or {}, link.manifest(seat_dir, b) or {}
    fa, fb = ma.get("files") or {}, mb.get("files") or {}
    cfg = set(ma.get("config_files") or []) | set(mb.get("config_files") or [])
    kinds: dict = {}
    for path in sorted(set(fa) | set(fb)):
        va, vb = fa.get(path), fb.get(path)
        if va and vb and va[0] == vb[0]:
            continue
        v = vb or va
        kind = ("program" if snap.is_program(path) else "weights" if v[3] == "weights" else
                "config" if path in cfg else "other")
        kinds.setdefault(kind, []).append(path)
    out = {k: len(v) for k, v in sorted(kinds.items())}
    if kinds:
        out["paths"] = {k: v[:10] for k, v in sorted(kinds.items())}
    return out


def _declaration(seat_dir: Path, store: snap.Store, man: dict, declare=None) -> dict | None:
    """What a replay takes as the entrant's declaration: `declare` itself when it is one (the post-match step's
    controller.toml, framework/ckpt/postmatch.py), none when it is False (the fallback: the last deploy's program),
    else the controller.toml the snapshot holds."""
    if declare is False:
        return None
    if isinstance(declare, dict):
        return declare
    return link.declared(seat_dir, store, man)


def target(run_dir: Path, seat: str, snapshot: int | None = None, deploy: int | None = None, declare=None) -> dict:
    """What a replay restores and starts: {n: the snapshot whose files are restored, files: final | deploy | fielded |
    snapshot, deploy: the deploy row whose program process is started (None: none at or before n), deploy_snapshot,
    changed_after_deploy, loaded, runs_snapshot, programs}. snapshot: that snapshot, with the last deploy linked at or
    before it; deploy: that row and its snapshot; neither: the final files when they hold a controller.toml (launch_of
    starts what it declares), else the seat's last deploy row's process with the files it actually ran
    (link.fielded(): the newest config / data / weights files, so the final files when only those changed after it,
    unless a config version is shown unread; program files the process never loaded are restored as it ran them:
    `programs` {path: entry} over that snapshot's files; loaded, runs_snapshot); without a recorded process, the final
    files when the /app/output program files are still the deployed ones, else that deploy's snapshot. declare
    (_declaration): a declaration given from outside the snapshots (the final files with it), or False (any
    controller.toml ignored)."""
    ctl = Path(run_dir) / "controllers"
    rows = link.rows_of(ctl / seat)
    if not rows:
        raise FileNotFoundError(f"{run_dir}: no controller snapshots of seat {seat}")
    by_n = {r["n"]: r for r in rows}
    linked = [d for d in deploys_of(run_dir, seat) if d.get("snapshot") is not None and d["snapshot"] in by_n]
    if snapshot is not None:
        if snapshot not in by_n:
            raise KeyError(f"seat {seat} has no snapshot {snapshot} (1..{rows[-1]['n']})")
        before = [d for d in linked if d["snapshot"] <= snapshot]
        return {"n": int(snapshot), "files": "snapshot", "deploy": before[-1] if before else None}
    if deploy is not None:
        hit = next((d for d in linked if d.get("deploy_n") == deploy), None)
        if hit is None:
            raise KeyError(f"seat {seat}: no snapshot linked to deploy {deploy}")
        return {"n": int(hit["snapshot"]), "files": "deploy", "deploy": hit, "deploy_snapshot": int(hit["snapshot"])}
    last = rows[-1]
    dec = _declaration(ctl / seat, _store(run_dir), link.manifest(ctl / seat, last["n"]) or {}, declare)
    if not linked or (dec and dec.get("entry")):        # controller.toml in the final files: what it says, first
        return {"n": int(last["n"]), "files": "final", "deploy": linked[-1] if linked else None}
    d = linked[-1]
    dn = int(d["snapshot"])
    out = {"deploy": d, "deploy_snapshot": dn}
    fv = link.fielded(ctl / seat, rows, linked, link.loaded(ctl / seat, rows, linked, _store(run_dir)))
    if fv is not None:                              # what the row's process actually ran (link.loaded())
        ran = int(fv["runs_snapshot"])
        out.update(loaded=fv["loaded"], runs_snapshot=ran, programs=fv["programs"])
        if ran != last["n"]:
            out["changed_after_deploy"] = _changed(ctl / seat, ran, last["n"])
        return {**out, "n": int(fv["snapshot"]), "files": fv["files"]}
    if dn != last["n"]:
        out["changed_after_deploy"] = _changed(ctl / seat, dn, last["n"])
    if by_n[dn].get("output_sha") == last.get("output_sha"):
        return {**out, "n": int(last["n"]), "files": "final"}
    return {**out, "n": dn, "files": "deploy"}


def pick(run_dir: Path, seat: str, snapshot: int | None = None, deploy: int | None = None, declare=None) -> int:
    """The snapshot number whose files a replay restores (target())."""
    return target(run_dir, seat, snapshot, deploy, declare)["n"]


def _helpers() -> tuple:
    """The harnesses' own code a seat may run: the file names of the packages their adapters live in (players.toml
    agent_import_path; a harness copies a helper of its package into the seat, e.g. its model-request guard), so the
    core names none. () when the roster cannot be read."""
    try:
        from framework.run import entries  # noqa: PLC0415
        repo = Path(__file__).resolve().parents[2]
        names: set = set()
        for p in entries.roster():
            mod = str(p.get("agent_import_path") or "").split(":")[0]
            if p.get("harness") in (None, "builtin") or "." not in mod:
                continue
            d = repo.joinpath(*mod.split(".")[:-1])
            if d.is_dir():
                names |= {f.name for f in d.glob("*.py") if f.name != "__init__.py"}
        return tuple(sorted(names))
    except Exception:  # noqa: BLE001
        return ()


def _is_helper(argv, helpers) -> bool:
    """A harness helper: a script of the harnesses' packages (by file name) outside the entrant's /app/output."""
    for a in list(argv or [])[1:]:
        a = str(a)
        if a.startswith("-") or a.startswith("/app/output/"):
            continue
        if a.rsplit("/", 1)[-1] in helpers:
            return True
    return False


def _same_proc(p: dict, proc: dict) -> bool:
    return p.get("nspid") == proc.get("pid") and (proc.get("start") is None or p.get("start") == proc["start"])


def deploy_proc(seat_dir: Path, rows: list, d: dict, near: int | None = None) -> dict | None:
    """A deploy row's program process as a snapshot recorded it ({argv, cwd, env, procs_from}): the process with the
    row's pid in the seat and start time, in the snapshot nearest `near` (the row's linked snapshot) that ran it; else
    the row's own argv (procs_from None: no cwd or environment recorded); None: the row names no process."""
    proc = d.get("proc") or {}
    if proc.get("pid") is not None:
        near = near if near is not None else d.get("snapshot")
        order = sorted((r for r in rows if any(_same_proc(p, proc) for p in r.get("procs") or [])),
                       key=lambda r: (abs(r["n"] - near) if near is not None else 0, -r["n"]))
        for r in order:
            for p in (link.manifest(seat_dir, r["n"]) or {}).get("procs") or []:
                if _same_proc(p, proc) and p.get("argv"):
                    return {"argv": [str(a) for a in p["argv"]], "cwd": p.get("cwd"), "env": p.get("env") or {},
                            "procs_from": r["n"]}
    if proc.get("argv"):
        return {"argv": [str(a) for a in proc["argv"]], "cwd": None, "env": {}, "procs_from": None}
    return None


def _harness_prefixes() -> tuple:
    """The model harnesses' own variables: each harness of players/players.toml by its first word, upper-cased, as a
    prefix (so the core names no harness; an empty tuple when the roster cannot be read)."""
    try:
        from framework.run import entries  # noqa: PLC0415
        names = {str(p.get("harness")) for p in entries.roster() if p.get("harness") not in (None, "builtin")}
    except Exception:  # noqa: BLE001
        return ()
    return tuple(sorted({n.replace("_", "-").split("-")[0].upper() for n in names if n}))


def _clean_env(env: dict) -> dict:
    out = {}
    drop = PLATFORM_PREFIX + _harness_prefixes()
    for k, v in (env or {}).items():
        if v == "<redacted>" or k in PLATFORM_ENV or k.startswith(drop):
            continue
        out[k] = v
    return out


def _cwd_of(argv: list, files: list) -> str:
    """A process recorded without its working directory: the directory of the snapshot file its script names (a
    relative path), else /app/output."""
    for a in argv[1:]:
        if a.startswith("-") or "/" in a.lstrip("./") and a.startswith("/"):
            continue
        rel = a[2:] if a.startswith("./") else a
        hits = [f for f in files if f.endswith("/" + rel)]
        if hits:
            hits.sort(key=lambda f: (not f.startswith("/app/output/"), f.count("/")))
            return hits[0][: -len(rel) - 1]
    return "/app/output"


def launch_of(run_dir: Path, seat: str, n: int, store: snap.Store, tgt: dict | None = None, declare=None) -> dict:
    """What the replay starts (see the module text): source declared | deploy | recorded | none. declare: as in
    target() (a given declaration wins; False: the snapshot's controller.toml is ignored)."""
    ctl = Path(run_dir) / "controllers" / seat
    man = link.manifest(ctl, n) or {}
    dec = _declaration(ctl, store, man, declare)
    if dec and dec.get("entry"):
        argv = dec["entry"] if isinstance(dec["entry"], list) else ["bash", "-lc", dec["entry"]]
        return {"source": "declared", "declared": dec, "snapshot": n,
                "procs": [{"argv": [str(a) for a in argv], "cwd": dec.get("cwd") or "/app/output",
                           "env": dec.get("env") or {}}]}
    helpers = _helpers()
    files = sorted(man.get("files") or {})
    rows = link.rows_of(ctl)
    d = (tgt or {}).get("deploy")
    if d:
        rec = deploy_proc(ctl, rows, d)
        if rec and not _is_helper(rec["argv"], helpers):
            return {"source": "deploy", "snapshot": n, "deploy_n": d.get("deploy_n"), "procs_from": rec["procs_from"],
                    "procs": [{"argv": rec["argv"], "cwd": rec.get("cwd") or _cwd_of(rec["argv"], files),
                               "env": _clean_env(rec.get("env"))}]}
    for m in range(n, 0, -1):
        mm = man if m == n else (link.manifest(ctl, m) or {})
        procs = [p for p in mm.get("procs") or [] if p.get("argv") and not _is_helper(p["argv"], helpers)]
        if procs:
            procs.sort(key=lambda p: (p.get("start") or 0, p.get("pid") or 0))
            seen, out = set(), []
            for p in procs:
                if (p.get("ppid") in {q.get("pid") for q in procs}) and any(
                        q.get("pid") == p.get("ppid") for q in out):
                    continue                         # a child of a program already started (it starts it again)
                key = tuple(p["argv"])
                if key in seen:
                    continue
                seen.add(key)
                out.append(p)
            mfiles = sorted((mm.get("files") or {}))
            return {"source": "recorded", "snapshot": n, "procs_from": m,
                    "procs": [{"argv": p["argv"], "cwd": p.get("cwd") or _cwd_of(p["argv"], mfiles),
                               "env": _clean_env(p.get("env"))} for p in out]}
    return {"source": "none", "snapshot": n, "procs": []}


def state_files(seat_dir: Path, n: int, man: dict, drop=()) -> dict:
    """The program's own runtime state among snapshot n's stored files, {path: why} (the module text): why =
    written_by_program | high_frequency (in any of the seat's snapshots 1..n) | written_name | tmp | drop (an operator
    glob, fnmatch on the seat path; the only rule that may name a program file)."""
    import fnmatch  # noqa: PLC0415
    seat_dir = Path(seat_dir)
    written, hf = set(), set()
    for r in link.rows_of(seat_dir):
        if int(r.get("n") or 0) > int(n):
            continue
        m = man if int(r["n"]) == int(n) else (link.manifest(seat_dir, r["n"]) or {})
        written |= set(m.get("written_by_program") or [])
        hf |= set(m.get("high_frequency") or [])
    out = {}
    for path in sorted(man.get("files") or {}):
        if any(fnmatch.fnmatch(path, g) for g in drop or ()):
            out[path] = "drop"
        elif snap.is_program(path):
            continue
        elif path in written:
            out[path] = "written_by_program"
        elif path in hf:
            out[path] = "high_frequency"
        elif path.startswith("/tmp/"):
            out[path] = "tmp"
        elif (snap.ext_of(path) in snap.CONFIG_EXT + snap.LOG_EXT and not snap.is_config(path)
              and (man["files"][path][1] or 0) <= snap.CONFIG_MAX):
            out[path] = "written_name"
    return out


def gateway_contacted(run_dir: Path, seat: str, n: int, deploy: dict | None) -> dict:
    """Did the replayed version contact the model gateway in its match (controllers/summary.json seats.<s>.gateway,
    link.gateway_use)? {basis, requests (None: unknown), of: deploy N | snapshot N}."""
    gw = (((canon.read_json(Path(run_dir) / "controllers" / "summary.json", {}) or {}).get("seats") or {})
          .get(seat) or {}).get("gateway")
    if not isinstance(gw, dict):
        return {"basis": "not_recorded", "requests": None}
    if gw.get("basis") == "none":
        return {"basis": "none", "requests": 0}
    if deploy and deploy.get("deploy_n") is not None:
        return {"basis": gw.get("basis"), "requests": int((gw.get("by_deploy") or {}).get(str(deploy["deploy_n"]), 0)),
                "of": f"deploy {deploy['deploy_n']}"}
    return {"basis": gw.get("basis"), "requests": int((gw.get("by_snapshot") or {}).get(str(n), 0)),
            "of": f"snapshot {n}"}


def team_copy_of(run_dir: Path, seat: str) -> dict | None:
    """The seat's kept team workspace copy (snap.TEAM_COPY), None when the Run has none."""
    tc = canon.read_json(Path(run_dir) / "controllers" / seat / snap.TEAM_COPY, None)
    return tc if isinstance(tc, dict) and tc.get("schema") == snap.TEAM_COPY_SCHEMA and tc.get("path") else None


def with_team_copy(man: dict, tc: dict) -> dict:
    """The manifest with the team copy's files, links and unstored files added (its paths are under its own root,
    never a snapshot root: nothing is replaced)."""
    return dict(man, files={**(man.get("files") or {}), **(tc.get("files") or {})},
                links={**(man.get("links") or {}), **(tc.get("links") or {})},
                unstored={**(man.get("unstored") or {}), **(tc.get("unstored") or {})})


def controller_entry(run_dir: Path, seat: str, snapshot: int | None = None, deploy: int | None = None,
                     store_dir: Path | None = None, declare=None, state: str = "fresh", drop=(),
                     gateway: str = "cut", team: bool = True):
    """A built-in Entry that replays one controller snapshot (the record pins the snapshot's digest and what it
    starts). The directory it names holds the manifest and launch.json; solution_dir() builds the rest. state: fresh
    leaves the program's own runtime state (state_files()) out of the restored files, restore keeps it."""
    from framework.run import entries  # noqa: PLC0415
    if state not in STATES:
        raise ValueError(f"state {state!r}: one of {STATES}")
    if gateway not in GATEWAYS:
        raise ValueError(f"gateway {gateway!r}: one of {GATEWAYS}")
    run_dir = Path(run_dir).resolve()
    tgt = target(run_dir, seat, snapshot, deploy, declare)
    n = tgt["n"]
    store = _store(run_dir)
    man = link.manifest(run_dir / "controllers" / seat, n)
    if tgt.get("programs"):                         # the program files the process ran (link.fielded())
        man = link.with_programs(man, tgt["programs"])
    launch = launch_of(run_dir, seat, n, store, tgt, declare)
    sf = state_files(run_dir / "controllers" / seat, n, man, drop)
    launch["state"] = state
    if state == "fresh":                            # the program's own runtime state stays behind (A23)
        man = dict(man, files={p: v for p, v in (man.get("files") or {}).items() if p not in sf},
                   unstored={p: v for p, v in (man.get("unstored") or {}).items() if p not in sf})
        launch["state_dropped"] = sf
    else:
        launch["state_restored"] = sf
    if drop:
        launch["state_drop_globs"] = list(drop)
    tc = team_copy_of(run_dir, seat) if team else None
    if tc is not None:                              # the seat's team workspace copy as of the match end
        man = with_team_copy(man, tc)
        launch["team_copy"] = {"path": tc["path"], "files": len(tc.get("files") or {}), "bytes": tc.get("bytes"),
                               "digest": tc.get("digest"), "unstored": len(tc.get("unstored") or {})}
    launch["missing"] = sorted(man.get("unstored") or {})
    launch["files"] = tgt["files"]                  # final | deploy | snapshot: which snapshot's files are restored
    for k in ("deploy_snapshot", "changed_after_deploy", "loaded", "runs_snapshot"):
        if tgt.get(k) is not None:
            launch[k] = tgt[k]
    if tgt.get("programs"):
        launch["programs_ran"] = sorted(tgt["programs"])
    if tgt.get("deploy"):
        launch.setdefault("deploy_n", tgt["deploy"].get("deploy_n"))
    launch["gateway"] = gateway                     # cut: every model request of the replayed seat refused (T16)
    launch["gateway_contacted"] = gateway_contacted(run_dir, seat, n, tgt.get("deploy"))
    launch["depends_on_online_model"] = (None if launch["gateway_contacted"]["requests"] is None
                                         else launch["gateway_contacted"]["requests"] > 0)
    rid = (canon.read_json(run_dir / "run.json", {}) or {}).get("run_id") or run_dir.name
    key = canon.digest({"manifest": man["digest"], "files": man["files"], "links": man.get("links"),
                        "launch": launch})
    hexd = key.split(":", 1)[1]
    d = Path(store_dir or store.root) / "replays" / hexd[:24]
    d.mkdir(parents=True, exist_ok=True)
    canon.write_json(d / "manifest.json", man)
    canon.write_json(d / "launch.json", launch)
    (d / "store").write_text(str(store.root))
    rec = dict(entries.resolve("oracle").record)
    rec.pop("entry_digest", None)
    name = f"ctl-{hexd[:10]}-{seat.lower()}{n}"
    rec.update(entry_id=f"{name}@v1", entrant=name, display_name=f"controller {rid} {seat}#{n}")
    rec["harness"] = dict(rec["harness"], adapter={"ref": KIND, "digest": key},
                          args={"controller": {"dir": str(d), "run": rid, "seat": seat, "snapshot": n,
                                               "digest": man["digest"], "launch": launch["source"],
                                               "files": launch["files"], "deploy": launch.get("deploy_n"),
                                               "state": state, "state_files": sorted(sf),
                                               **({"team_copy": launch["team_copy"]} if tc is not None else {}),
                                               "argv": [p["argv"] for p in launch["procs"]]}})
    rec["harness"]["args"]["controller"].update(gateway=gateway,
                                                 depends_on_online_model=launch["depends_on_online_model"])
    src = Path(os.environ.get("EO_RUNS_DIR") or run_dir.parents[1]) / "_entry_src" / f"{name}.json"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(json.dumps(rec, indent=1, sort_keys=True))
    ev = entries.resolve(str(src))
    entries.keep(ev)
    return ev


def is_controller(entry) -> bool:
    return bool(entry is not None and entry.builtin and
                (entry.record.get("harness") or {}).get("adapter", {}).get("ref") == KIND)


LAUNCH_PY = r'''#!/usr/bin/env python3
"""A frozen controller (framework/ckpt/replay.py): session, its processes, start, reviews answered, nothing changed."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))       # /solution
L = os.environ.get("EO_REPLAY_LOGS") or "/logs/agent"    # (the tests: a directory of their own)
POLL_S = float(os.environ.get("EO_REPLAY_POLL_S") or 2)
os.makedirs(L, exist_ok=True)
LOG = open(os.path.join(L, "launch.jsonl"), "a")
def log(ev, **kw):
    LOG.write(json.dumps(dict(kw, ev=ev, t=round(time.time(), 3))) + "\n"); LOG.flush()
cfg = json.load(open(os.path.join(HERE, "launch.json")))
sess = subprocess.Popen([sys.executable, "-m", "ro_client", "--session"], cwd=HERE,
                        stdout=open(os.path.join(L, "session.txt"), "w"), stderr=subprocess.STDOUT)
procs = []
def spawn(i, p):
    cwd = p.get("cwd") if p.get("cwd") and os.path.isdir(p["cwd"]) else "/app/output"
    env = dict(os.environ); env.update(p.get("env") or {})
    out = open(os.path.join(L, "controller_%d.log" % i), "ab")
    try:
        pr = subprocess.Popen(p["argv"], cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        log("spawn_failed", i=i, argv=p["argv"], error=str(e)); return None
    log("spawn", i=i, argv=p["argv"], cwd=cwd, pid=pr.pid); return pr
for i, p in enumerate(cfg.get("procs") or []):
    procs.append([p, spawn(i, p), 0])
if not procs:
    log("nothing_to_start", source=cfg.get("source"))
time.sleep(POLL_S)
def game(*a, timeout=60):
    try:
        r = subprocess.run(["game"] + list(a), capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except Exception as e:
        return -1, str(e)
rc, out = game("start"); log("start", rc=rc, out=out[-300:])
try:                                        # this seat's name (the task's client module next to launch.py)
    import ro_client
    SEAT = ro_client.settings()["seat"]
except Exception:
    SEAT = os.environ.get("SEAT") or ""
answered = {}
def review_key(st):
    """One review window: the world step it froze at (+ the unit counters a status may carry)."""
    now = st.get("now") if isinstance(st.get("now"), dict) else {}
    return json.dumps([st.get(x, now.get(x)) for x in ("unit", "units", "k", "step", "run", "heat")] +
                      [len(st.get("results") or now.get("results") or [])])
def review_due(st):
    """This seat still owes the open review its ready: the status's `ready` map, else once per review window."""
    rd = st.get("ready") if isinstance(st.get("ready"), dict) else (st.get("now") or {}).get("ready")
    key = review_key(st)
    if isinstance(rd, dict) and SEAT in rd:
        return not rd.get(SEAT) and answered.get(key, 0) < READY_TRIES_N, key
    return key not in answered, key
while True:
    rc, out = game("status")
    try:
        st = json.loads(out)
    except ValueError:
        st = {}
    ph = st.get("phase") or (st.get("now") or {}).get("phase")
    if ph == "over" or st.get("done"):
        log("over"); break
    if ph == "review":                      # every review window, at once (the code is frozen: nothing to review)
        due, key = review_due(st)
        if due:
            answered[key] = answered.get(key, 0) + 1
            rc, out = game("ready", "a frozen controller (replay)", "unchanged")
            log("ready", rc=rc, out=out[-200:], review=key, attempt=answered[key])
    for row in procs:
        p, pr, n = row
        if pr is not None and pr.poll() is not None and n < RESTARTS_N and ph not in ("over",):
            log("exited", argv=p["argv"], code=pr.returncode, restarts=n)
            row[1], row[2] = spawn(procs.index(row), p), n + 1
    time.sleep(POLL_S)
for p, pr, n in procs:
    if pr is not None and pr.poll() is None:
        try:
            os.killpg(pr.pid, 15)
        except OSError:
            pass
'''.replace("RESTARTS_N", str(RESTARTS)).replace("READY_TRIES_N", str(READY_TRIES))

SOLVE_SH = """#!/bin/bash
# A frozen controller (framework/ckpt/replay.py): its files restored at their seat paths, then launch.py.
mkdir -p /logs/agent /app/output
tar -xf /solution/files.tar -C / --no-same-owner > /logs/agent/restore.txt 2>&1 || true
cd /solution && exec python3 /solution/launch.py
"""


def launcher_digest() -> str:
    """sha256[:8] of launch.py + solve.sh: part of a built /solution's directory name."""
    return hashlib.sha256((LAUNCH_PY + "\0" + SOLVE_SH).encode()).hexdigest()[:8]


def solution_dir(entry, task) -> Path:
    """The /solution of a controller entry for this task (built once: files.tar, launch.json, launch.py, solve.sh,
    and the task's own client module for the session)."""
    c = (entry.record["harness"].get("args") or {}).get("controller") or {}
    d = Path(c["dir"])
    rel = str(getattr(task, 'release', '') or 'task').split(':')[-1][:12]
    sol = d / f"solution-{rel}-{launcher_digest()}"        # a changed launch.py / solve.sh: built again
    if (sol / "solve.sh").is_file():
        return sol
    man = canon.read_json(d / "manifest.json")
    store = snap.Store((d / "store").read_text().strip())
    tmp = sol.with_name(sol.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(tmp / "files.tar", "w", format=tarfile.PAX_FORMAT) as tf:
        for path, (sha, size, mode, cls) in sorted((man.get("files") or {}).items()):
            ti = tarfile.TarInfo(path.lstrip("/"))
            ti.size, ti.mode, ti.mtime = size, mode or 0o644, 0
            with store.open(cls, sha) as f:
                tf.addfile(ti, f)
        for path, target in sorted((man.get("links") or {}).items()):
            ti = tarfile.TarInfo(path.lstrip("/"))
            ti.type, ti.linkname = tarfile.SYMTYPE, target
            tf.addfile(ti, io.BytesIO(b""))
    shutil.copy2(d / "launch.json", tmp / "launch.json")
    (tmp / "launch.py").write_text(LAUNCH_PY)
    (tmp / "solve.sh").write_text(SOLVE_SH)
    os.chmod(tmp / "solve.sh", 0o755)
    tsol = Path(task.path) / "solution"
    for name in ("ro_client.py", "ro_taskspec.py"):
        if (tsol / name).is_file():
            shutil.copy2(tsol / name, tmp / name)
    if sol.exists():
        shutil.rmtree(sol)
    tmp.rename(sol)
    return sol


# ---------------------------------------------------------------------------------------------- running replays
def _task_of(run_dir: Path):
    from framework.run import tasks  # noqa: PLC0415
    fx = canon.read_json(Path(run_dir) / "fixture.json", {}) or {}
    t = fx.get("task") or {}
    tv = tasks.resolve(t.get("key"))
    return tv, tv.release != t.get("release")


def _backend(kind: str, site=None, scheduler=None):
    from framework.backends import make  # noqa: PLC0415
    if kind == "apptainer":
        return make("apptainer", site=site, scheduler=scheduler)
    return make(kind)


def opponent(spec: str, state: str = "fresh", gateway: str = "cut"):
    """--vs for the other entrant seats: a players.toml id (oracle, nop, ...), an entry file, or RUN_DIR:SEAT[#N]
    (another controller snapshot, with the same `state` rule as the replayed one)."""
    from framework.run import entries  # noqa: PLC0415
    if ":" in spec and Path(spec.rsplit(":", 1)[0]).is_dir():
        rd, _, rest = spec.rpartition(":")
        seat, _, n = rest.partition("#")
        return controller_entry(Path(rd), seat, int(n) if n else None, state=state, gateway=gateway)
    return entries.resolve(spec)


def one_match(run_dir, seat, entry, seed, *, vs="oracle", level=None, backend="compose", site=None,
              scheduler=None, grace_s=20.0, stop=None, log=None, state="fresh") -> dict:
    """One replay match: the controller on `seat`, `vs` on the task's other entrant seats, a fixed seed (a public dev
    seed as is; any other as the fixture's recorded seed override), at most one execution (no automatic rerun).
    stop: {"acts": N, "match_s": S} ends the match early (the playable check) once the controller's seat has N
    applied acts or S seconds of match time passed."""
    import threading  # noqa: PLC0415
    import time  # noqa: PLC0415
    from framework.run import entries, fixture as fxm, runner  # noqa: PLC0415
    tv, _ = _task_of(run_dir)
    mode = ((entry.record.get("harness") or {}).get("args") or {}).get("controller", {}).get("gateway", "cut")
    ents = {s: (entry if s == seat else opponent(vs, state, mode)) for s in tv.seats}
    for ev in ents.values():
        entries.keep(ev, runner.runs_root() / "_entries")
    cut = gateway_seat_env(ents)
    over = {}
    if level is not None:
        over["RCB_LEVEL"] = str(level)
    dev = int(seed) if int(seed) in (tv.dev_seeds or []) else (tv.dev_seeds or [1])[0]
    if int(seed) != dev:
        over.update(DUEL_SEED=str(int(seed)), RCB_SEED=str(int(seed)))
    fixture = fxm.make(tv, ents, seed=dev, created_by="replay-controller", overrides=over or None,
                       rerun={"max_runs": 1, "on_faults": list(fxm.DEFAULT_RERUN["on_faults"])},
                       **check_continuity(tv, ents))
    b = _backend(backend, site, scheduler)
    # a check is no series match: no feed and no series video (its one-match line is its own)
    r = runner.Runner(b, options={"grace_s": grace_s, "series_feed": "off", **({"seat_env": cut} if cut else {})})
    hooks = {}
    ended = {}
    if stop:
        def running(be, h):
            def watch():
                t_end = None
                while not h.__dict__.get("ended"):
                    fin = be.world_final(h) or {}
                    t0 = (fin.get("t0") or {}).get("epoch") if isinstance(fin.get("t0"), dict) else None
                    st = (fin.get("seats") or {}).get(seat) or {}
                    if fin.get("phase") == "over":
                        return
                    if t0 and t_end is None:
                        t_end = float(t0) + float(stop.get("match_s") or 300)
                    if stop_reached(st, stop) or (t_end and time.time() > t_end):
                        ended.update(at=time.time(), applied=st.get("applied"), observations=st.get("observations"))
                        be.abort(h, reason="diagnostic_end", where="replay-controller")
                        return
                    time.sleep(3)
            threading.Thread(target=watch, daemon=True).start()
        hooks["running"] = running
    recs = r.run(fixture, hooks=hooks)
    rec = recs[-1]
    rd = runner.runs_root() / rec["fixture"]["id"] / f"run-{rec['attempt']}"
    fin = canon.read_json(rd / "world" / "final.json", {}) or {}
    v = canon.read_json(rd / "verdict.json", {}) or {}
    st = (fin.get("seats") or {}).get(seat) or {}
    side = (tv.sides or {}).get(seat, seat)
    scores = {s: (x or {}).get("score") for s, x in (v.get("sides") or {}).items()}
    mine = scores.get(side)
    other = [x for s, x in scores.items() if s != side and isinstance(x, (int, float))]
    share = (mine / (mine + sum(other))) if isinstance(mine, (int, float)) and (mine + sum(other)) else None
    out = {"seed": int(seed), "run_id": rec["run_id"], "run_dir": str(rd), "state": rec["state"],
           "valid": rec["outcome"]["valid"], "winner": v.get("winner"), "side": side, "scores": scores,
           "won": v.get("winner") == side if v.get("winner") is not None else None, "score_share": share,
           "joined": (fin.get("joined") or {}).get(seat), "observations": st.get("observations"),
           "applied": st.get("applied"), "refused": st.get("refused"), "refused_invalid": st.get("refused_invalid"),
           "ended_early": ended or None, "exits": _exits(rd / "seats" / seat / "agent" / "launch.jsonl"),
           "gateway": "cut" if seat in cut else "allow", "gateway_requests": replay_gateway(rd, seat)}
    if log:
        log(f"seed {seed}: {out['state']} valid={out['valid']} winner={out['winner']} scores={scores} "
            f"applied={out['applied']} observations={out['observations']}")
    return out


def gateway_seat_env(ents: dict) -> dict:
    """{seat: {THINK_MODEL_<seat>: GATEWAY_CUT}} for every controller seat whose replay cuts the gateway: the seat's
    metering proxy then refuses every model request (no model has that name)."""
    out = {}
    for s, ev in ents.items():
        c = ((ev.record.get("harness") or {}).get("args") or {}).get("controller") if is_controller(ev) else None
        if c is not None and c.get("gateway", "cut") == "cut":
            out[s] = {f"THINK_MODEL_{s}": GATEWAY_CUT}
    return out


def replay_gateway(rd: Path, seat: str) -> dict | None:
    """The replay match's own gateway log of the seat: {requests, model_calls, refused} (None: no log)."""
    f = Path(rd) / "world" / f"think_calls_{seat}.jsonl"
    if not f.is_file():
        return None
    n = m = refused = 0
    for line in f.read_text(errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        n += 1
        m += bool(rec.get("model_call"))
        refused += bool(rec.get("blocked")) or int(rec.get("status") or 0) >= 400
    return {"requests": n, "model_calls": m, "refused": refused}


def stop_reached(st: dict, stop: dict) -> bool:
    """The playable check's early end: the controller's seat has `acts` applied acts. Observations are not needed: a
    program may take its state from its act replies alone and never observe."""
    return int(st.get("applied") or 0) >= int(stop.get("acts") or PLAYABLE_ACTS)


def _exits(path: Path) -> int:
    """How often launch.py saw a started process exit early (its `exited` rows in /logs/agent/launch.jsonl)."""
    n = 0
    try:
        for line in Path(path).read_text(errors="replace").splitlines():
            try:
                n += json.loads(line).get("ev") == "exited"
            except ValueError:
                continue
    except OSError:
        return 0
    return n


def playable_verdict(m: dict, launch: str, acts: int = PLAYABLE_ACTS) -> tuple:
    """(playable, reason, why_not) of one playable-check match. playable = the restarted program joined and at least
    `acts` of its acts were accepted and took effect (the world's `applied` count); observations are recorded, never
    required. reason: ok | no_process (nothing to start) | error (the replay match itself failed) | crashed (the
    program exited early) | illegal_acts (the world refused at least as many acts as it applied) | no_acts (too few
    acts)."""
    if launch == "none":
        return False, "no_process", "nothing to start (no program process recorded, no controller.toml)"
    if m.get("error"):
        return False, "error", m["error"]
    applied = int(m.get("applied") or 0)
    refused = int(m.get("refused") or 0) + int(m.get("refused_invalid") or 0)
    if m.get("joined") and applied >= acts:
        return True, "ok", None
    if int(m.get("exits") or 0) > 0:
        return False, "crashed", f"the program exited early {m['exits']} time(s); {applied} applied acts"
    if refused and refused >= applied:
        return False, "illegal_acts", f"{refused} acts refused, {applied} applied"
    if not m.get("joined"):
        return False, "no_acts", "never joined"
    return False, "no_acts", f"{applied} applied acts (fewer than {acts})"


def pooled(rows: list) -> dict:
    """offline_eval's pooled result: matches, valid, wins, win rate, mean score share (own / (own + others))."""
    val = [r for r in rows if r.get("valid")]
    wins = sum(1 for r in val if r.get("won"))
    sh = [r["score_share"] for r in val if r.get("score_share") is not None]
    return {"matches": len(rows), "valid": len(val), "wins": wins,
            "win_rate": round(wins / len(val), 4) if val else None,
            "mean_score_share": round(sum(sh) / len(sh), 4) if sh else None}


def seed_warning(seeds) -> str | None:
    """The warning for a pooled re-test over these seeds, None when it has MIN_CONCLUSION_SEEDS distinct ones."""
    n = len({int(s) for s in seeds})
    if n >= MIN_CONCLUSION_SEEDS:
        return None
    return (f"the pooled re-test rests on {n} distinct seed(s) < {MIN_CONCLUSION_SEEDS}: a weak basis for a "
            "conclusion (add held-out seeds)")


def check_continuity(tv, ents) -> dict:
    """The check match's continuity: fresh where the Task allows it; a persistent-only Task (the persistent releases)
    gets a one-match persistent line that starts empty, since the files the check restores come from the controller
    snapshot, never from a carry-in (PERSISTIMPL 11-02: the check refused every persistent Task, `task ... is
    persistent only`)."""
    cont = list(getattr(tv, "continuity", None) or ["fresh"])
    if "fresh" in cont:
        return {}
    return {"continuity": cont[0],
            "carry_in": {s: {"line": f"check-{s}-{getattr(ents[s], 'entrant', s)}", "position": 1, "of": 1,
                             "snapshot": "empty", "from_run": None} for s in tv.seats}}


def run_matches(run_dir, seat, *, snapshot=None, deploy=None, seeds=(), parallel=1, out=None, log=None,
                state="fresh", drop=(), gateway="cut", **kw) -> dict:
    """eo replay-controller: snapshot k of a seat on each seed (in parallel), metrics.json in `out`. state: fresh (the
    default, A23) or restore (the program's own runtime state, state_files()); gateway: cut (the default) or allow
    (the module text). Fewer than MIN_CONCLUSION_SEEDS distinct seeds: a warning (stderr, metrics.json
    `seed_warning`); the re-test still runs."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import time  # noqa: PLC0415
    warn = seed_warning(seeds)
    if warn:
        print(f"WARNING [replay-controller] {warn}", file=sys.stderr, flush=True)
    run_dir = Path(run_dir).resolve()
    ev = controller_entry(run_dir, seat, snapshot, deploy, state=state, drop=drop, gateway=gateway)
    kw["state"] = state
    n = ev.record["harness"]["args"]["controller"]["snapshot"]
    out = Path(out or run_dir / "controllers" / "replays" / f"{seat}-{n}-{time.strftime('%Y%m%dT%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, int(parallel))) as ex:
        futs = [ex.submit(one_match, run_dir, seat, ev, s, log=log, **kw) for s in seeds]
        rows = []
        for s, f in zip(seeds, futs):
            try:
                rows.append(f.result())
            except Exception as e:  # noqa: BLE001
                rows.append({"seed": int(s), "error": f"{type(e).__name__}: {e}"[:400]})
    res = {"schema": "eo-controller-replay/1", "run": str(run_dir), "seat": seat, "snapshot": n,
           "entry": ev.ref, "launch": ev.record["harness"]["args"]["controller"]["launch"],
           "files": ev.record["harness"]["args"]["controller"].get("files"),
           "deploy": ev.record["harness"]["args"]["controller"].get("deploy"),
           "state": state, "state_files": _state_record(ev),
           **_gateway_record(ev),
           "settings": {k: v for k, v in kw.items() if k in ("vs", "level", "backend")}, "matches": rows,
           "pooled": pooled([r for r in rows if "error" not in r]), **({"seed_warning": warn} if warn else {})}
    canon.write_json(out / "metrics.json", res)
    return res


def _state_record(ev) -> dict:
    """{path: why} of the program's own runtime state the replay left out (fresh) or restored (restore)."""
    d = (((ev.record.get("harness") or {}).get("args") or {}).get("controller") or {}).get("dir")
    la = (canon.read_json(Path(d) / "launch.json", {}) or {}) if d else {}
    return la.get("state_dropped") or la.get("state_restored") or {}


def _gateway_record(ev) -> dict:
    """The replay's gateway setting and what the replayed version did in its match (launch.json)."""
    d = (((ev.record.get("harness") or {}).get("args") or {}).get("controller") or {}).get("dir")
    la = (canon.read_json(Path(d) / "launch.json", {}) or {}) if d else {}
    return {k: la.get(k) for k in ("gateway", "gateway_contacted", "depends_on_online_model")}


def playable(run_dir, seat, *, snapshot=None, deploy=None, seed=None, acts=PLAYABLE_ACTS, match_s=300, log=None,
             declare=None, state="restore", drop=(), gateway="cut", **kw) -> dict:
    """The playable check: the snapshot restarted in a clean seat for a short match on a fixed seed (the task's first
    public dev seed), ended once it has `acts` applied acts or after `match_s` s of match time. playable = it joined
    and at least `acts` of its acts were accepted and took effect (playable_verdict; observations are recorded, not
    required). -> controllers/playable.json (one row per check, with `reason`) and the seat's `playable` in
    controllers/summary.json (by snapshot; "<n>/<launch>" for a check with a `declare` given: the post-match step's
    controller.toml, or its fallback). state: restore by default (can the controller as it stood restart; the frozen
    re-test, run_matches, defaults to fresh); recorded in the row."""
    run_dir = Path(run_dir).resolve()
    ev = controller_entry(run_dir, seat, snapshot, deploy, declare=declare, state=state, drop=drop,
                          gateway=gateway)
    kw["state"] = state
    c = ev.record["harness"]["args"]["controller"]
    tv, changed = _task_of(run_dir)
    seed = seed if seed is not None else (tv.dev_seeds or [1])[0]
    try:
        m = one_match(run_dir, seat, ev, seed, stop={"acts": acts, "match_s": match_s}, log=log, **kw)
    except Exception as e:  # noqa: BLE001
        m = {"error": f"{type(e).__name__}: {e}"[:400]}
    ok, reason, why = playable_verdict(m, c["launch"], acts)
    row = {"seat": seat, "snapshot": c["snapshot"], "digest": c["digest"], "launch": c["launch"],
           "files": c.get("files"), "deploy": c.get("deploy"), "argv": c.get("argv"), "seed": seed,
           "state": state, "state_files": _state_record(ev),
           "playable": "yes" if ok else "no", "reason": reason, "acts_needed": acts, "task_release_changed": changed,
           "match": m, "why_not": why, **_gateway_record(ev)}
    ctl = run_dir / "controllers"
    rows = (canon.read_json(ctl / "playable.json", {}) or {}).get("checks") or []
    rows.append(row)
    canon.write_json(ctl / "playable.json", {"schema": "eo-controller-playable/1", "checks": rows})
    summ = canon.read_json(ctl / "summary.json", {}) or {}
    if seat in (summ.get("seats") or {}):
        key = str(c["snapshot"]) if declare is None else f"{c['snapshot']}/{c['launch']}"
        summ["seats"][seat].setdefault("playable", {})[key] = row["playable"]
        canon.write_json(ctl / "summary.json", summ)
    return row
