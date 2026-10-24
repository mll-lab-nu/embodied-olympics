"""Replaying a controller snapshot (opponent_capability_design section 4.1 "可重启检查", 4.3 "冻结评测命令"): a frozen
controller restarted in a clean seat, with no model, through the same Runner and backends as a match.

A snapshot becomes a built-in Entry of kind `controller` (an eo-entry/1 record whose harness adapter is "controller"
and whose args pin the snapshot's digest): its seat gets /solution = a directory made from the snapshot
    files.tar     every stored file of the snapshot at its seat path (/app/output/..., $HOME/..., /tmp/...)
    launch.json   what to start: the entrant's controller.toml when the snapshot holds one (entry, cwd, env), else the
                  program processes recorded at that snapshot (argv, cwd, the environment without secrets and without
                  the platform's own variables), else at the newest earlier snapshot that has one
    launch.py     opens the seat's session, starts the processes (in a session of their own), sends `start`, answers
                  each review ("a frozen controller", never changed), restarts a process that exits early (at most
                  RESTARTS times), records everything in /logs/agent/launch.jsonl
    solve.sh      the built-in entry's start (the backends run /solution/solve.sh, as for the reference player)
The seat's files are restored, never edited: unstored files (over the weights quota) are listed in launch.json
`missing`. Nothing is installed (the seats have no network; the image is the Task's).

    controller_entry(run_dir, seat, snapshot=None, deploy=None) -> EntryView
    solution_dir(entry, task) -> Path          (the backends call it for a `controller` entry)
    run_matches(...) / playable(...)           framework/ckpt/cli.py: eo replay-controller
The replays are diagnostics: unofficial ad-hoc fixtures (a diagnostic seed is passed as the fixture's recorded seed
override), never shown to the agent, never changing its match result.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
from pathlib import Path

from framework.run import canon

from . import link, snap

KIND = "controller"
RESTARTS = 3
PLAYABLE_ACTS = 20                                  # the playable check: applied acts that make a controller playable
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


def pick(run_dir: Path, seat: str, snapshot: int | None = None, deploy: int | None = None) -> int:
    """The snapshot number: given, or the one a deploy row is linked to, or (neither) the seat's last snapshot."""
    ctl = Path(run_dir) / "controllers"
    rows = link.rows_of(ctl / seat)
    if not rows:
        raise FileNotFoundError(f"{run_dir}: no controller snapshots of seat {seat}")
    if snapshot is not None:
        if not any(r["n"] == snapshot for r in rows):
            raise KeyError(f"seat {seat} has no snapshot {snapshot} (1..{rows[-1]['n']})")
        return int(snapshot)
    if deploy is not None:
        ds = (canon.read_json(ctl / "deploys.json", {}) or {}).get("deploys") or []
        hit = next((d for d in ds if d.get("seat") == seat and d.get("deploy_n") == deploy), None)
        if not hit or hit.get("snapshot") is None:
            raise KeyError(f"seat {seat}: no snapshot linked to deploy {deploy}")
        return int(hit["snapshot"])
    return int(rows[-1]["n"])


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


def launch_of(run_dir: Path, seat: str, n: int, store: snap.Store) -> dict:
    """What the replay starts (see the module text)."""
    ctl = Path(run_dir) / "controllers" / seat
    man = link.manifest(ctl, n) or {}
    dec = link.declared(ctl, store, man)
    if dec and dec.get("entry"):
        argv = dec["entry"] if isinstance(dec["entry"], list) else ["bash", "-lc", dec["entry"]]
        return {"source": "declared", "declared": dec, "snapshot": n,
                "procs": [{"argv": [str(a) for a in argv], "cwd": dec.get("cwd") or "/app/output",
                           "env": dec.get("env") or {}}]}
    for m in range(n, 0, -1):
        mm = man if m == n else (link.manifest(ctl, m) or {})
        procs = [p for p in mm.get("procs") or [] if p.get("argv")]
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
            files = sorted((mm.get("files") or {}))
            return {"source": "recorded", "snapshot": n, "procs_from": m,
                    "procs": [{"argv": p["argv"], "cwd": p.get("cwd") or _cwd_of(p["argv"], files),
                               "env": _clean_env(p.get("env"))} for p in out]}
    return {"source": "none", "snapshot": n, "procs": []}


def controller_entry(run_dir: Path, seat: str, snapshot: int | None = None, deploy: int | None = None,
                     store_dir: Path | None = None):
    """A built-in Entry that replays one controller snapshot (the record pins the snapshot's digest and what it
    starts). The directory it names holds the manifest and launch.json; solution_dir() builds the rest."""
    from framework.run import entries  # noqa: PLC0415
    run_dir = Path(run_dir).resolve()
    n = pick(run_dir, seat, snapshot, deploy)
    store = _store(run_dir)
    man = link.manifest(run_dir / "controllers" / seat, n)
    launch = launch_of(run_dir, seat, n, store)
    launch["missing"] = sorted(man.get("unstored") or {})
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
                                               "digest": man["digest"], "launch": launch["source"]}})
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
L = "/logs/agent"
os.makedirs(L, exist_ok=True)
LOG = open(os.path.join(L, "launch.jsonl"), "a")
def log(ev, **kw):
    LOG.write(json.dumps(dict(kw, ev=ev, t=round(time.time(), 3))) + "\n"); LOG.flush()
cfg = json.load(open("/solution/launch.json"))
sess = subprocess.Popen([sys.executable, "-m", "ro_client", "--session"], cwd="/solution",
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
time.sleep(2)
def game(*a, timeout=60):
    try:
        r = subprocess.run(["game"] + list(a), capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except Exception as e:
        return -1, str(e)
rc, out = game("start"); log("start", rc=rc, out=out[-300:])
answered = set()
while True:
    rc, out = game("status")
    try:
        st = json.loads(out)
    except ValueError:
        st = {}
    ph = st.get("phase") or (st.get("now") or {}).get("phase")
    if ph == "over" or st.get("done"):
        log("over"); break
    if ph == "review":
        key = json.dumps(st.get("unit") or st.get("units") or st.get("k"))
        if key not in answered:
            answered.add(key)
            rc, out = game("ready", "a frozen controller (replay)", "unchanged"); log("ready", rc=rc, out=out[-200:])
    for row in procs:
        p, pr, n = row
        if pr is not None and pr.poll() is not None and n < RESTARTS_N and ph not in ("over",):
            log("exited", argv=p["argv"], code=pr.returncode, restarts=n)
            row[1], row[2] = spawn(procs.index(row), p), n + 1
    time.sleep(2)
for p, pr, n in procs:
    if pr is not None and pr.poll() is None:
        try:
            os.killpg(pr.pid, 15)
        except OSError:
            pass
'''.replace("RESTARTS_N", str(RESTARTS))

SOLVE_SH = """#!/bin/bash
# A frozen controller (framework/ckpt/replay.py): its files restored at their seat paths, then launch.py.
mkdir -p /logs/agent /app/output
tar -xf /solution/files.tar -C / --no-same-owner > /logs/agent/restore.txt 2>&1 || true
cd /solution && exec python3 /solution/launch.py
"""


def solution_dir(entry, task) -> Path:
    """The /solution of a controller entry for this task (built once: files.tar, launch.json, launch.py, solve.sh,
    and the task's own client module for the session)."""
    c = (entry.record["harness"].get("args") or {}).get("controller") or {}
    d = Path(c["dir"])
    sol = d / f"solution-{str(getattr(task, 'release', '') or 'task').split(':')[-1][:12]}"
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


def opponent(spec: str):
    """--vs for the other entrant seats: a players.toml id (oracle, nop, ...), an entry file, or RUN_DIR:SEAT[#N]
    (another controller snapshot)."""
    from framework.run import entries  # noqa: PLC0415
    if ":" in spec and Path(spec.rsplit(":", 1)[0]).is_dir():
        rd, _, rest = spec.rpartition(":")
        seat, _, n = rest.partition("#")
        return controller_entry(Path(rd), seat, int(n) if n else None)
    return entries.resolve(spec)


def one_match(run_dir, seat, entry, seed, *, vs="oracle", level=None, backend="compose", site=None,
              scheduler=None, grace_s=20.0, stop=None, log=None) -> dict:
    """One replay match: the controller on `seat`, `vs` on the task's other entrant seats, a fixed seed (a public dev
    seed as is; any other as the fixture's recorded seed override), at most one execution (no automatic rerun).
    stop: {"acts": N, "match_s": S} ends the match early (the playable check) once the controller's seat has N
    applied acts or S seconds of match time passed."""
    import threading  # noqa: PLC0415
    import time  # noqa: PLC0415
    from framework.run import entries, fixture as fxm, runner  # noqa: PLC0415
    tv, _ = _task_of(run_dir)
    ents = {s: (entry if s == seat else opponent(vs)) for s in tv.seats}
    for ev in ents.values():
        entries.keep(ev, runner.runs_root() / "_entries")
    over = {}
    if level is not None:
        over["RCB_LEVEL"] = str(level)
    dev = int(seed) if int(seed) in (tv.dev_seeds or []) else (tv.dev_seeds or [1])[0]
    if int(seed) != dev:
        over.update(DUEL_SEED=str(int(seed)), RCB_SEED=str(int(seed)))
    fixture = fxm.make(tv, ents, seed=dev, created_by="replay-controller", overrides=over or None,
                       rerun={"max_runs": 1, "on_faults": list(fxm.DEFAULT_RERUN["on_faults"])})
    b = _backend(backend, site, scheduler)
    r = runner.Runner(b, options={"grace_s": grace_s})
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
           "ended_early": ended or None, "exits": _exits(rd / "seats" / seat / "agent" / "launch.jsonl")}
    if log:
        log(f"seed {seed}: {out['state']} valid={out['valid']} winner={out['winner']} scores={scores} "
            f"applied={out['applied']} observations={out['observations']}")
    return out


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


def run_matches(run_dir, seat, *, snapshot=None, deploy=None, seeds=(), parallel=1, out=None, log=None, **kw) -> dict:
    """eo replay-controller: snapshot k of a seat on each seed (in parallel), metrics.json in `out`."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    import time  # noqa: PLC0415
    run_dir = Path(run_dir).resolve()
    ev = controller_entry(run_dir, seat, snapshot, deploy)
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
           "settings": {k: v for k, v in kw.items() if k in ("vs", "level", "backend")}, "matches": rows,
           "pooled": pooled([r for r in rows if "error" not in r])}
    canon.write_json(out / "metrics.json", res)
    return res


def playable(run_dir, seat, *, snapshot=None, deploy=None, seed=None, acts=PLAYABLE_ACTS, match_s=300, log=None,
             **kw) -> dict:
    """The playable check: the snapshot restarted in a clean seat for a short match on a fixed seed (the task's first
    public dev seed), ended once it has `acts` applied acts or after `match_s` s of match time. playable = it joined
    and at least `acts` of its acts were accepted and took effect (playable_verdict; observations are recorded, not
    required). -> controllers/playable.json (one row per check, with `reason`) and the seat's `playable` in
    controllers/summary.json."""
    run_dir = Path(run_dir).resolve()
    ev = controller_entry(run_dir, seat, snapshot, deploy)
    c = ev.record["harness"]["args"]["controller"]
    tv, changed = _task_of(run_dir)
    seed = seed if seed is not None else (tv.dev_seeds or [1])[0]
    try:
        m = one_match(run_dir, seat, ev, seed, stop={"acts": acts, "match_s": match_s}, log=log, **kw)
    except Exception as e:  # noqa: BLE001
        m = {"error": f"{type(e).__name__}: {e}"[:400]}
    ok, reason, why = playable_verdict(m, c["launch"], acts)
    row = {"seat": seat, "snapshot": c["snapshot"], "digest": c["digest"], "launch": c["launch"], "seed": seed,
           "playable": "yes" if ok else "no", "reason": reason, "acts_needed": acts, "task_release_changed": changed,
           "match": m, "why_not": why}
    ctl = run_dir / "controllers"
    rows = (canon.read_json(ctl / "playable.json", {}) or {}).get("checks") or []
    rows.append(row)
    canon.write_json(ctl / "playable.json", {"schema": "eo-controller-playable/1", "checks": rows})
    summ = canon.read_json(ctl / "summary.json", {}) or {}
    if seat in (summ.get("seats") or {}):
        summ["seats"][seat].setdefault("playable", {})[str(c["snapshot"])] = row["playable"]
        canon.write_json(ctl / "summary.json", summ)
    return row
