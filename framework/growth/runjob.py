#!/usr/bin/env python3
"""One growth re-test job (framework/growth): a frozen program snapshot (or the sport's reference program) in one
match of the fixed re-test task, with NO model: the seat's model gateway is cut (framework/ckpt/replay.py GATEWAY_CUT)
and the result records the seat's own gateway log, so `model_calls` must be 0.

This file is run as a script against a CODE TREE (--tree): the tree the Persistent line ran on (its tasks, its
framework.run / framework.ckpt / backends). It imports nothing of its own package, so a newer growth tool can drive
an older tree. It adapts the tree's machinery for a CPU-only cluster re-test without changing any file:

  * the snapshot store: the one controllers/summary.json records when it exists here, else the collected copy next to
    the runs (<line>/_controllers);
  * the seats: no GPU (unless the job's seat_gpus: retest.toml seat.gpus > 0 keeps the task's GPU seats, on a site
    with a [gpu] table), --seat-cpus CPUs (and --seat-mem-gb); the world / platform seat sizes when given; the platform
    seat's CPUs reach the world as RCB_PLATFORM_CPUS=last:N (a Slurm cgroup's CPU list is renumbered inside the world
    container);
  * concurrency between jobs sharing one entries directory: snapshot builds, SIF conversions and SIF verifications are
    serialised by file locks (one sha256 of a SIF per site and image, cached);
  * robustness on shared login nodes: a scheduler state DONE must hold for a minute (an ssh blip read as DONE ended
    live matches), a failed node-shape query is retried;
  * state = fresh keeps the directories of the program's dropped runtime files (a program then still opens its log
    file in a directory that held only logs);
  * repairs as the Checkpoint Evaluation ran them (opt-in per job `ckptfix`; the program's stored files are never
    edited): add_files [{path, sha256, size, src}] puts files the snapshot rule left out (media, over-quota weights)
    back at their seat path, each sha-checked against the official match's own copy; start_retry (start_tries,
    start_gap_s): the frozen launcher re-sends `start` until the world accepts it or the match is over (a first
    `start` sent before the world's session opened was refused and never sent again: a no-show); declare false: the
    replay starts the last deploy's process (the platform's stated fallback when the post-match controller.toml
    cannot start). The solution of such a job is built in its own directory (its launcher text is tagged).
  * --keep-root: the seats' output stays on the cluster (KEEP_ROOT/<fixture>/<run>/seats/<seat>/, only a manifest of
    path / size / sha256 comes back) and the world's large *.jsonl are zstd'ed there before the copy back.

    python3 runjob.py --tree TREE --job JOB.json --site SITE.toml [--scheduler slurm|local] --runs-dir D
                      --entries-dir E --out RESULT.json [--keep-root DIR] [--node-cores 0-127 --ledger L]

JOB (framework/growth/plan.py writes it): {id, kind = replay | reference | drill | team, task, seed, plays_as, run,
seat, which = final | deploy:N | snapshot:N, level, env {NAME: value}, seat_cpus, seat_mem_gb, world_cpus,
platform_cpus, reference (kind reference: the entry the seat plays), opponents_entry (other entrant seats; default
the task's own opponent entry `oracle`)}. Kind team (a team format's re-test): `sides` {side: {line,
seats: {seat: {run, seat, which} | {entry}}}}: every seat of the re-test task replays its own match seat's frozen
program the same way (one controller entry per seat, each seat's gateway cut, the seat sizes for every one of them);
the result adds per side `sides_acted`, `gateway_cut_ok` holds for every replayed seat, and `team_copy` compares
each seat's restored team workspace copy (the Run's controllers/<seat>/team_copy.json, framework/ckpt/replay.py) with
the re-test world's own kick-off manifest of the copies.
RESULT: the job, the replay Run's scores / winner / verdict state / faults, the World's final.json `scores`,
`summary`-free metrics (the analysis reads the Run directory itself), per seat applied acts and the gateway log, and
flags: gateway_cut_ok (model_calls == 0 for the replayed seat), gpu_needed (the program asked for CUDA in a seat
without a GPU: re-run in a GPU slot), program_acted.
"""
from __future__ import annotations

import argparse
import fcntl
import io
import json
import threading
import os
import re
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

GPU_PATTERNS = re.compile(rb"(CUDA (error|driver)|no CUDA-capable device|torch\.cuda\.is_available\(\) *(is|==) *False|"
                          rb"Found no NVIDIA driver|cudaGetDeviceCount|CUDA_VISIBLE_DEVICES.*empty|"
                          rb"AssertionError: Torch not compiled with CUDA|RuntimeError: No CUDA GPUs are available)")


def fake_topology(spec: str, l3: int = 8):
    cpus = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        cpus += range(int(a), int(b or a) + 1)
    return [{"threads": [c], "l3": f"{(c // l3) * l3}-{(c // l3) * l3 + l3 - 1}"} for c in cpus]


def _locked(path: Path):
    def deco(fn):
        def w(*k, **kw):
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a+") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                try:
                    return fn(*k, **kw)
                finally:
                    fcntl.flock(lf, fcntl.LOCK_UN)
        return w
    return deco


def gpu_needed(run_dir: Path, seat: str) -> bool:
    """The replayed program asked for a GPU the seat does not have (its logs under seats/<seat>/)."""
    d = Path(run_dir) / "seats" / seat
    if not d.is_dir():
        return False
    for p in d.rglob("*"):
        if p.is_file() and p.suffix in (".log", ".jsonl", ".txt", ".err", ".out") and p.stat().st_size < 64 << 20:
            try:
                if GPU_PATTERNS.search(p.read_bytes()):
                    return True
            except OSError:
                continue
    return False


START_OLD = 'rc, out = game("start"); log("start", rc=rc, out=out[-300:])'


def start_retry_launcher(lp: str, tries: int = 240, gap_s: float = 2.0) -> str:
    """The frozen launcher's text with ckptfix start_retry: `game start` sent again every gap_s seconds until the world
    takes it, at most `tries` times in all, or until the match is over. A start is taken only when its reply parses,
    carries no http_status >= 400 (nor -1, a dropped connection) and no error other than "ready already submitted"
    or "already started" (the turn-based world, core/turn.py: a start whose reply was lost was taken), or "not awaiting
    ready" (the real-time world, core/realtime.py: play has begun) when `game status` shows this seat in: its ready
    flag set, or play under way with no side retired (a side with a seat that never started loses or retires at the
    start, core/phases.py close_start_window):
    `game start` exits 0 on a refused reply (the world's 409 before every seat's session has started), so its exit
    code says nothing. Each distinct refusal is logged once (start_refused), the success with its try count
    (start_taken), a start never taken as start_failed (read by start_failures: the job fails with one sentence)."""
    new = ('rc, out = game("start"); log("start", rc=rc, out=out[-300:])\n'
           'def _joined():\n'
           '    try:\n'
           '        import ro_client as _rc\n'
           '        _me = _rc.settings()["seat"]\n'
           '    except Exception:\n'
           '        _me = os.environ.get("SEAT") or ""\n'
           '    try:\n'
           '        _st = json.loads(game("status")[1])\n'
           '    except ValueError:\n'
           '        return False\n'
           '    _in = [x for x in (_st, _st.get("now"), _st.get("state")) if isinstance(x, dict)]\n'
           '    if any(isinstance(x.get("ready"), dict) and x["ready"].get(_me) for x in _in):\n'
           '        return True\n'
           '    _ph = next((x.get("phase") for x in _in if x.get("phase")), None)\n'
           '    return _ph not in (None, "init", "prepare", "over") and not any(x.get("done") or x.get("retired") for x in _in)\n'
           'def _start_why(rc, out):\n'
           '    try:\n'
           '        _o = json.loads(out)\n'
           '    except ValueError:\n'
           '        return "no JSON reply (rc %%s)" %% rc\n'
           '    if not isinstance(_o, dict):\n'
           '        return "no JSON object in the reply (rc %%s)" %% rc\n'
           '    if _o.get("error") in ("ready already submitted", "already started"):\n'
           '        return None\n'
           '    if _o.get("error") == "not awaiting ready" and _joined():\n'
           '        return None\n'
           '    _h = _o.get("http_status")\n'
           '    if _o.get("error") or (isinstance(_h, int) and (_h >= 400 or _h < 0)):\n'
           '        return str(_o.get("error") or "http %%s" %% _h)[:200]\n'
           '    return None if rc == 0 else "rc %%s" %% rc\n'
           '_tries, _seen, _why = 1, set(), _start_why(rc, out)\n'
           'while _why is not None and _tries < %d:\n'
           '    if _why not in _seen:\n'
           '        _seen.add(_why); log("start_refused", reason=_why, tries=_tries)\n'
           '    time.sleep(%s)\n'
           '    _rc, _o = game("status")\n'
           '    try:\n'
           '        _st = json.loads(_o)\n'
           '    except ValueError:\n'
           '        _st = {}\n'
           '    _in = [x for x in (_st, _st.get("now"), _st.get("state")) if isinstance(x, dict)]\n'
           '    if any(x.get("done") or x.get("phase") == "over" for x in _in): log("start_retry_stop", phase="over"); break\n'
           '    rc, out = game("start"); _tries += 1; log("start", rc=rc, out=out[-300:], retry=_tries - 1)\n'
           '    _why = _start_why(rc, out)\n'
           'if _why is None:\n'
           '    log("start_taken", tries=_tries)\n'
           'else:\n'
           '    log("start_failed", tries=_tries, reason=_why)\n'
           % (int(tries), float(gap_s)))
    if START_OLD not in lp:
        raise RuntimeError("ckptfix start_retry: launcher text not found in this tree")
    return lp.replace(START_OLD, new, 1)


def start_failures(run_dir, seats) -> dict:
    """{seat: {"tries", "reason"}} of the replayed seats whose launcher never had its `game start` taken
    (start_failed in seats/<seat>/agent/launch.jsonl)."""
    out = {}
    for s in seats:
        f = Path(run_dir) / "seats" / s / "agent" / "launch.jsonl"
        try:
            lines = f.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if isinstance(e, dict) and e.get("ev") == "start_failed":
                out[s] = {"tries": e.get("tries"), "reason": e.get("reason")}
    return out


def no_play(rec: dict, job: dict) -> str | None:
    """Why a judged re-test is no measurement although its verdict may say valid: the world ran 0 steps, or a replayed
    seat never joined (a launcher that never started): the other side would win without a match. None otherwise
    (drills and references are not held to it)."""
    if (job or {}).get("kind") not in ("replay", "team") or rec.get("state") != "judged":
        return None
    if rec.get("steps") == 0:
        return "the world ran 0 steps"
    never = sorted(s for s, x in (rec.get("seats") or {}).items() if "from" in x and x.get("joined") is False)
    return f"replayed seat(s) {', '.join(never)} never joined" if never else None


def adapt(a, rec: dict, job: dict | None = None) -> None:
    """The tree's machinery, adapted for the CPU-only cluster re-test (see the module text)."""
    from framework.run import alloc, canon, tasks  # noqa: PLC0415
    from framework.ckpt import replay, snap  # noqa: PLC0415
    from framework.backends import apptainer_site as asite, apptainer_plan as aplan  # noqa: PLC0415
    from framework.backends import apptainer_images as aimg, apptainer as abk  # noqa: PLC0415
    edir = Path(a.entries_dir)

    def store(run_dir):
        summ = canon.read_json(Path(run_dir) / "controllers" / "summary.json", {}) or {}
        root = summ.get("store")
        if not root or not Path(root).is_dir():
            root = str(Path(run_dir).parents[1] / "_controllers")
        return snap.Store(root)
    replay._store = store

    _state = asite.Scheduler.state

    def state_held(self, jid, *args, **kw):         # Scheduler.state's own arguments (fail_unknown) pass through
        st = _state(self, jid, *args, **kw)
        if st == "DONE" and self.kind == "local":
            for _ in range(4):
                time.sleep(15)
                again = _state(self, jid, *args, **kw)
                if again != "DONE":
                    return again
        return st
    asite.Scheduler.state = state_held
    if not a.seat_gpus:                         # a CPU re-test (the default); seat_gpus > 0: the task's GPU seats stay
        aplan.gpus_of = lambda svc: (0, "")
    if a.seat_mem_gb:                           # the seat's memory: the plan takes it from the compose file's mem_limit
        _lc = aplan.load_compose

        def load_compose_seat_mem(path):
            comp = _lc(path)
            for sv in (comp.get("services") or {}).values():   # the seat services are the ones the Task builds
                if sv.get("build") and sv.get("mem_limit"):
                    sv["mem_limit"] = f"{int(a.seat_mem_gb)}g"
            svs = comp.get("services") or {}        # the practice service idles in a re-test (a frozen program never practises)
            for nm, sv in svs.items():
                if nm == "practice" or nm.startswith("practice_") and not nm.startswith("practice_player"):
                    if sv.get("mem_limit"):
                        sv["mem_limit"] = "3g"
            wm = (job or {}).get("world_mem_gb")
            if wm and ((comp.get("services") or {}).get("sim") or {}).get("mem_limit"):
                comp["services"]["sim"]["mem_limit"] = f"{int(wm)}g"
            return comp
        aplan.load_compose = load_compose_seat_mem
    # the job's own world variables (a drill: RCB_DRILL / RCB_DRILL_CASE) reach the world even where the task's compose
    # file does not declare them (the apptainer plan passes the world only its compose environment, substituted)
    extra = sorted(k for k in ((job or {}).get("env") or {}) if k not in ("RCB_LEVEL",))
    if extra:
        _env_of = aplan.env_of

        def env_of_world(svc, env):
            out = _env_of(svc, env)
            raw = svc.get("environment") or {}
            keys = raw if isinstance(raw, dict) else {x.split("=", 1)[0]: None for x in raw}
            if "RO_PLUGIN" in keys or "RO_SEED" in keys:            # the world's service
                out.update({k: str(env[k]) for k in extra if env.get(k) not in (None, "")})
            return out
        aplan.env_of = env_of_world
        rec["world_extra_env"] = extra
    if a.scheduler == "local" and a.node_cores:
        topo = fake_topology(a.node_cores)
        alloc.PA.topology = lambda: topo
        alloc.PA.docker_pinned = lambda: set()
        alloc.PA.gpus = lambda *x, **k: []

    _resolve = tasks.resolve

    def resolve_cpu(ref, *k, **kw):
        t = _resolve(ref, *k, **kw)
        t.per_seat = dict(t.per_seat, gpus=min(int(t.per_seat.get("gpus") or 0), a.seat_gpus), cpus=a.seat_cpus)
        if a.seat_mem_gb:
            t.per_seat["memory"] = int(a.seat_mem_gb * 2 ** 30)
        if not a.seat_gpus:
            t.gpu_seats = []
        if a.platform_cpus:
            m = (t.taskspec or {}).get("machine") or {}
            if (m.get("platform_seat") or {}).get("vcpu"):
                m["platform_seat"] = dict(m["platform_seat"], vcpu=a.platform_cpus)
        if a.world_cpus:
            t.world = dict(t.world, cpus=a.world_cpus)
        if (job or {}).get("world_image"):          # a retest-only level that needs another world image (the task's own image plus a
            t.images = dict(t.images or {}, official_runtime=job["world_image"])   # held-out opponent's program): recorded in the result
        return t
    tasks.resolve = resolve_cpu
    if (job or {}).get("world_image"):
        abk.ApptainerBackend._check_lock = lambda self, h: None
        rec["world_image"] = job["world_image"]
    sp = (job or {}).get("state_patch")
    if sp:                                          # a re-test-only patch of the world's state (11-08, racing time trial:
        _, _tver = tasks._task_package()            # own.status as the race API gives it): the patched component is the only
        if _tver is not None:                       # lock difference waived, and only at the recorded digest; recorded in the result
            _vp = _tver.verify_package

            def verify_patched(d, *k, **kw):
                r = _vp(d, *k, **kw)
                comp, want = sp["component"], sp["digest"]
                mine = [x for x in r.get("problems") or [] if x.startswith(f"{comp}: the package has {want}, the lock ")]
                if mine and (r.get("components") or {}).get(comp) == want:
                    r = dict(r, problems=[x for x in r["problems"] if x not in mine], waived=mine, state_patch=sp)
                    r["ok"] = not r["problems"]
                return r
            _tver.verify_package = verify_patched
        rec["state_patch"] = sp

    lock = _locked(edir / ".build.lock")
    _ce = replay.controller_entry

    def entry_checked(run_dir, seat, *k, **kw):     # a stored file whose blob is missing or short is left out, listed
        ev = _ce(run_dir, seat, *k, **kw)
        d = Path(ev.record["harness"]["args"]["controller"]["dir"])
        man = canon.read_json(d / "manifest.json")
        st = snap.Store((d / "store").read_text().strip())
        bad = {p: v for p, v in (man.get("files") or {}).items()
               if not os.path.exists(st.path(v[3], v[0])) or os.path.getsize(st.path(v[3], v[0])) != v[1]}
        old_bad = canon.read_json(d / "dropped_corrupt.json") if (d / "dropped_corrupt.json").is_file() else None
        if old_bad is not None and set(old_bad) != set(bad):   # GROWTH4 11-08: blobs arrived since this cached entry was
            for sol in d.glob("solution-*"):                    # stripped: its /solution (keyed by release, not by the
                shutil.rmtree(sol, ignore_errors=True)          # manifest) is built again from the whole manifest
            (d / "dropped_corrupt.json").unlink()
        if bad:
            man["files"] = {p: v for p, v in man["files"].items() if p not in bad}
            canon.write_json(d / "manifest.json", man)
            canon.write_json(d / "dropped_corrupt.json", bad)
            for sol in d.glob("solution-*"):
                shutil.rmtree(sol, ignore_errors=True)
        if (d / "dropped_corrupt.json").is_file():
            rec["dropped_corrupt"] = sorted(canon.read_json(d / "dropped_corrupt.json"))
        return ev
    replay.controller_entry = lock(entry_checked)

    _sd = replay.solution_dir
    cfx = (job or {}).get("ckptfix") or {}
    if cfx:                                         # ckptfix: own launcher text (own solution dir), see the module text
        import hashlib as _hl                        # noqa: PLC0415
        tag = _hl.sha256(json.dumps(cfx, sort_keys=True).encode()).hexdigest()[:12]
        lp = replay.LAUNCH_PY
        if cfx.get("start_retry"):
            lp = start_retry_launcher(lp, int(cfx.get("start_tries") or 240), float(cfx.get("start_gap_s") or 2.0))
        replay.LAUNCH_PY = lp + "# ckptfix %s\n" % tag
        rec["ckptfix"] = dict(cfx, tag=tag)

    def add_ckpt_files(sol):
        files = cfx.get("add_files") or []
        if not files or not (sol / "files.tar").is_file():
            return
        with tarfile.open(sol / "files.tar", "r") as tf:
            have = {m.name for m in tf.getmembers()}
        done = []
        with tarfile.open(sol / "files.tar", "a", format=tarfile.PAX_FORMAT) as tf:
            for f in files:
                name = f["path"].lstrip("/")
                if name in have:
                    done.append({"path": f["path"], "skipped": "in snapshot"})
                    continue
                import hashlib as _hl                # noqa: PLC0415
                data = Path(f["src"]).read_bytes()
                sha = _hl.sha256(data).hexdigest()
                if sha != f["sha256"] or (f.get("size") is not None and len(data) != int(f["size"])):
                    raise RuntimeError(f"ckptfix add_files {f['path']}: sha {sha[:12]} != {f['sha256'][:12]}")
                ti = tarfile.TarInfo(name)
                ti.size, ti.mode, ti.mtime = len(data), int(f.get("mode") or 0o644), 0
                tf.addfile(ti, io.BytesIO(data))
                done.append({"path": f["path"], "sha256": sha, "size": len(data)})
        lj = canon.read_json(sol / "launch.json") or {}
        lj["ckptfix_added"] = done
        canon.write_json(sol / "launch.json", lj)
        rec.setdefault("ckptfix", dict(cfx))["added"] = done
    SEAT_ALIAS = """# the growth re-test's seat alias: a frozen program that names the seat it had in its match (B) plays in the
# re-test task's one seat (A): ro_client.Seat gets the re-test's seat name. Nothing else changes; the program's files are as stored.
import builtins, os
_map = dict(x.split("=", 1) for x in os.environ.get("RO_RETEST_SEAT_MAP", "").split(",") if "=" in x)
_imp = builtins.__import__
_done = set()
def _patch(m):
    cls = getattr(m, "Seat", None)
    if cls is None or id(m) in _done:
        return
    _done.add(id(m))
    init = cls.__init__
    def __init__(self, base, seat=None, *a, **k):
        return init(self, base, _map.get(seat, seat), *a, **k)
    cls.__init__ = __init__
def __import__(name, *a, **k):
    m = _imp(name, *a, **k)
    if name.split(".")[0] == "ro_client":
        import sys
        if "ro_client" in sys.modules:
            _patch(sys.modules["ro_client"])
    return m
builtins.__import__ = __import__
"""

    def solution_with_dirs(entry, task):
        sol = _sd(entry, task)
        if cfx.get("add_files"):
            add_ckpt_files(sol)
        launch = canon.read_json(sol / "launch.json") or {}
        me = (job or {}).get("plays_as") or "A"
        was = (((entry.record.get("harness") or {}).get("args") or {}).get("controller") or {}).get("seat")
        if job and job.get("kind") != "team" and was and was != me and not launch.get("seat_alias"):
            (sol / "seat_alias").mkdir(exist_ok=True)
            (sol / "seat_alias" / "sitecustomize.py").write_text(SEAT_ALIAS)
            for pr in launch.get("procs") or []:
                ev = dict(pr.get("env") or {})
                ev["PYTHONPATH"] = "/solution/seat_alias" + (":" + ev["PYTHONPATH"] if ev.get("PYTHONPATH") else "")
                ev["RO_RETEST_SEAT_MAP"] = f"{was}={me}"
                ev["SEAT"] = me
                pr["env"] = ev
            launch["seat_alias"] = {was: me}
            canon.write_json(sol / "launch.json", launch)
            rec["seat_alias"] = {was: me}
        want = set()
        for pth in launch.get("state_dropped") or {}:
            par = Path(pth).parent
            while str(par) not in ("/", "/app", "/home", "/tmp", "/home/player", "."):
                want.add(str(par).lstrip("/"))
                par = par.parent
        if want and (sol / "files.tar").is_file():
            with tarfile.open(sol / "files.tar", "r") as tf:
                have = {m.name.rstrip("/") for m in tf.getmembers()}
                have |= {str(Path(m.name).parent) for m in tf.getmembers()}
            add = sorted(d for d in want if d not in have)
            if add:
                with tarfile.open(sol / "files.tar", "a", format=tarfile.PAX_FORMAT) as tf:
                    for d in add:
                        ti = tarfile.TarInfo(d)
                        ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, 0
                        tf.addfile(ti)
        return sol
    replay.solution_dir = lock(solution_with_dirs)

    aimg.SifStore.ensure = _locked(edir / ".sif.lock")(aimg.SifStore.ensure)
    _ver = aimg.SifStore.verify
    vcache = edir / "sif_verified.json"

    def verify_cached(self, image_id):
        with open(edir / ".verify.lock", "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                key = f"{self.site.name}|{image_id}|{self.path(image_id)}"
                done = json.loads(vcache.read_text()) if vcache.is_file() else {}
                if key in done:
                    hit = done[key]
                    if hit.get("ok") and hit.get("sif_sha256"):   # [site] verify = job: the node checks the SIF
                        self.expected[self.path(image_id)] = hit["sif_sha256"]   # against this digest
                    return hit
                v = {}
                for _ in range(3):
                    v = _ver(self, image_id)
                    if v.get("ok"):
                        done[key] = {k: v.get(k) for k in ("ok", "sif", "sif_sha256", "record")}
                        vcache.write_text(json.dumps(done, indent=1))
                        return v
                    if v.get("sif_sha256"):
                        return v
                    time.sleep(20)
                return v
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
    aimg.SifStore.verify = verify_cached

    if hasattr(abk.ApptainerBackend, "shape"):
        _shape = abk.ApptainerBackend.shape

        def shape_retry(self):
            for _ in range(4):
                sh = _shape(self)
                if not sh.get("error"):
                    return sh
                self._shape = None
                time.sleep(15)
            return _shape(self)
        abk.ApptainerBackend.shape = shape_retry

    if a.docker_map:
        # images built elsewhere (this host's docker unavailable): {ref or tag: {"id", "repo_digests"}}; their SIFs
        # are already in the site's image store. Any other image is refused at once (never a docker call here).
        from framework.backends import docker as dk  # noqa: PLC0415
        dmap = json.loads(Path(a.docker_map).read_text())

        def _ident(ref):
            if ref not in dmap:
                raise asite.SiteError(f"image {ref} is not in --docker-map (no docker on this host)")
            return {"ref": ref, "id": dmap[ref]["id"], "repo_digests": dmap[ref].get("repo_digests") or []}
        dk.image_identity = _ident
        dk.image_present = lambda ref: ref in dmap
        dk.ensure_image = lambda ref, log=print: _ident(ref) and None
        dk.build_image = lambda ctx, tag, dockerfile="Dockerfile", log=print: (_ident(tag), tag)[1]
        rec["docker_map"] = sorted(dmap)
        from framework.run import fingerprint as fpm  # noqa: PLC0415
        from framework.task import images as timg  # noqa: PLC0415
        byid = {v["id"]: v for v in dmap.values()}

        def inspect_map(ref):                       # the Runner's start check of the Task's pinned images
            v = dmap.get(ref) or byid.get(ref)
            return {"Id": v["id"], "RepoDigests": v.get("repo_digests") or []} if v else None
        timg.docker_inspect = inspect_map
        timg.verify_local.__defaults__ = (inspect_map,)
        fpm.container_runtime = lambda: "none (images from a docker map)"

    tl = os.environ.get("EO_GROWTH_TIME_LIMITS") or str(Path(a.entries_dir).parents[1] / "time_limits.json")
    if job and os.path.isfile(tl):
        # the scheduler's time limit of this re-test (minutes per sport, the operator's file: $EO_GROWTH_TIME_LIMITS or <work>/time_limits.json): a short limit starts sooner
        # on a busy cluster (backfill) and bounds the job; a sport not listed keeps the site's
        lims = json.loads(Path(tl).read_text())
        lim = lims.get(str(job.get("sport")))
        if lim:
            abk.ApptainerBackend._job_time = lambda self, task, wall_cap_s: float(lim) * 60
            rec["time_limit_min"] = lim

    if a.keep_root:
        import shlex  # noqa: PLC0415
        _copy = abk.ApptainerBackend._copy

        def copy_lean(self, h, run_dir, crashes, what, remote, local, seat=None, extra=()):
            q = shlex.quote
            if what == "world":
                cmd = (f"cd {q(remote)} 2>/dev/null && for f in $(find . -name '*.jsonl' -size +1M); do "
                       "nice zstd -q -19 --long=27 -T2 -f \"$f\" -o \"$f.zst\" && zstd -q -t --long=27 \"$f.zst\" && "
                       "[ \"$(zstd -q -dc --long=27 \"$f.zst\" | sha256sum)\" = \"$(sha256sum < \"$f\")\" ] && rm -f \"$f\"; "
                       "done; true")
                try:
                    self.tr.run(cmd, timeout=1800)
                except Exception as e:  # noqa: BLE001  (the raw files are copied, as before)
                    rec.setdefault("keep_notes", []).append(f"remote zstd failed: {e}"[:300])
            if what.startswith("output.") and seat:
                keep = f"{a.keep_root}/{run_dir.parent.name}/{run_dir.name}/seats/{seat}"
                cmd = (f"mkdir -p {q(keep)} && cp -a {q(remote)}/. {q(keep)}/ && cd {q(keep)} && "
                       "find . -type f -print0 | xargs -0 -r sha256sum | while read h p; do "
                       "printf '%s\\t%s\\t%s\\n' \"$p\" \"$(stat -c %s \"$p\")\" \"$h\"; done")
                try:
                    r = self.tr.run(cmd, timeout=3600)
                    if r.returncode == 0:
                        rows = [ln.split("\t") for ln in r.stdout.decode(errors="replace").splitlines()
                                if ln.count("\t") == 2]
                        d = run_dir / local
                        d.mkdir(parents=True, exist_ok=True)
                        (d.parent / f"{d.name}.remote_manifest.json").write_text(json.dumps(
                            {"kept_at": f"{self.site.ssh or self.site.name}:{keep}", "site": self.site.name,
                             "files": [{"path": p, "size": int(z), "sha256": hh} for p, z, hh in rows]}, indent=1))
                        return None
                    rec.setdefault("keep_notes", []).append(f"keep copy rc {r.returncode}: copied back instead")
                except Exception as e:  # noqa: BLE001
                    rec.setdefault("keep_notes", []).append(f"keep copy failed: {e}"[:300])
            return _copy(self, h, run_dir, crashes, what, remote, local, seat=seat, extra=extra)
        abk.ApptainerBackend._copy = copy_lean


def _replayed(replay, spec: dict, entries_dir: str, state: str, declare=None):
    """One frozen program: the controller entry of a match seat's snapshot (spec {run, seat, which}) and its record.
    declare False (ckptfix): the post-match controller.toml is ignored, the last deploy's process starts."""
    w = str(spec.get("which") or "final")
    snap_n = int(w.split(":")[1]) if w.startswith("snapshot:") else None
    dep = int(w.split(":")[1]) if w.startswith("deploy:") else None
    ev = replay.controller_entry(Path(spec["run"]), spec["seat"], snap_n, dep, store_dir=Path(entries_dir),
                                 state=state or "fresh", gateway="cut", declare=declare)
    c = ev.record["harness"]["args"]["controller"]
    return ev, {"from": f"{spec['run']}:{spec['seat']}", "which": w, "snapshot": c["snapshot"],
                "deploy": c.get("deploy"), "files": c.get("files"), "argv": c.get("argv"), "launch": c.get("launch"),
                "gateway": c.get("gateway"), "depends_on_online_model": c.get("depends_on_online_model"),
                "entry": ev.entry_id, **({"team_copy": c["team_copy"]} if c.get("team_copy") else {})}


def team_copy_check(rd: Path, job: dict, rec: dict) -> dict:
    """Each replayed seat's restored team workspace copy against the re-test's own kick-off manifest of the copies
    (world/team_space.json: {sides: {side: {seats: {seat: {entries: {rel: sha256 | "dir"}}}}}}): {seat: {state:
    match | differs | no_manifest | no_copy, kept, restored, missing, changed}}."""
    try:
        ts = json.loads((Path(rd) / "world" / "team_space.json").read_text())
    except (OSError, ValueError):
        ts = None
    seen = {}
    for sd in ((ts or {}).get("sides") or {}).values():
        seen.update((sd or {}).get("seats") or {})
    out = {}
    for side, sp in (job.get("sides") or {}).items():
        for s, spec in (sp.get("seats") or {}).items():
            if not spec.get("run"):
                continue
            tc = (rec["seats"].get(s) or {}).get("team_copy")
            try:
                kept = json.loads((Path(spec["run"]) / "controllers" / spec["seat"] / "team_copy.json").read_text())
            except (OSError, ValueError):
                kept = None
            if not tc or not kept:
                out[s] = {"state": "no_copy"}
                continue
            root = kept["path"].rstrip("/") + "/"
            want = {p[len(root):]: v[0] for p, v in (kept.get("files") or {}).items() if p.startswith(root)}
            if s not in seen:
                out[s] = {"state": "no_manifest", "kept": len(want)}
                continue
            got = {k: v for k, v in ((seen[s] or {}).get("entries") or {}).items() if v != "dir"}
            missing = sorted(k for k in want if k not in got)
            changed = sorted(k for k in want if k in got and got[k] != want[k])
            out[s] = {"state": "match" if not missing and not changed else "differs", "kept": len(want),
                      "restored": len(got), "missing": missing[:20], "changed": changed[:20]}
    return out


def seat_entries(job: dict, tv, entries_dir: str, rec: dict) -> dict:
    """{seat: EntryView} of the re-test match (rec["seats"] records each): the replayed program(s), the reference,
    the built-in opponents."""
    from framework.run import entries  # noqa: PLC0415
    from framework.ckpt import replay  # noqa: PLC0415
    me = job.get("plays_as") or "A"
    ents = {}
    if job["kind"] == "team":
        side_of = dict(tv.sides or {})
        for side, sp in sorted((job.get("sides") or {}).items()):
            for s, spec in sorted((sp.get("seats") or {}).items()):
                if s not in tv.seats:
                    raise ValueError(f"seat {s} of side {side} is not a seat of {job['task']} ({sorted(tv.seats)})")
                if side_of.get(s, s) != side:
                    raise ValueError(f"seat {s} is on side {side_of.get(s, s)} of {job['task']}, not {side}")
                if spec.get("run"):
                    ents[s], rec["seats"][s] = _replayed(replay, spec, entries_dir, job.get("state"))
                else:
                    ents[s] = entries.resolve(spec.get("entry") or "oracle")
                    rec["seats"][s] = {"builtin": spec.get("entry") or "oracle"}
                rec["seats"][s]["side"] = side
        missing = [s for s in tv.seats if s not in ents]
        if missing:
            raise ValueError(f"team re-test: seats {missing} of {job['task']} have no program")
        return ents
    if job["kind"] in ("replay", "drill"):
        dcl = False if (job.get("ckptfix") or {}).get("declare") is False else None
        ents[me], rec["seats"][me] = _replayed(replay, {"run": job["run"], "seat": job["seat"],
                                                        "which": job.get("which")}, entries_dir, job.get("state"), dcl)
    else:
        ents[me] = entries.resolve(job.get("reference") or "oracle")
        rec["seats"][me] = {"builtin": job.get("reference") or "oracle"}
    for s in tv.seats:
        if s not in ents:
            ents[s] = entries.resolve(job.get("opponents_entry") or "oracle")
            rec["seats"][s] = {"builtin": job.get("opponents_entry") or "oracle"}
    return ents


IDLE_PROBE = r"""
import os, json, socket, http.client, sys
me, mode, reason = sys.argv[1], sys.argv[2], sys.argv[3]
raw = next((v for k, v in os.environ.items() if k.endswith("SEAT_HOSTS")), "")
pairs = dict(x.replace(":", "=", 1).split("=", 1) for x in raw.replace(";", ",").split(",") if x.strip() and ("=" in x or ":" in x))
host = pairs.get(me)
addr = socket.gethostbyname(host) if host else "127.0.0.1"
port = int(os.environ.get("RCB_PORT") or 8000)
c = http.client.HTTPConnection("127.0.0.1", port, timeout=20, source_address=(addr, 0))
if mode == "status":
    c.request("GET", f"/{me}/status")
else:
    c.request("POST", f"/{me}/resign", body=json.dumps({"confirm": True, "reason": reason}), headers={"Content-Type": "application/json"})
r = c.getresponse(); b = r.read().decode()
try:
    d = json.loads(b)
except ValueError:
    d = {"raw": b[:300]}
st = d.get("state") or d.get("now") or {}
print(json.dumps({"code": r.status, "addr": addr, "your_turn": st.get("your_turn"), "phase": st.get("phase"), "done": st.get("done"), "accepted": d.get("accepted"), "error": d.get("error")}))
"""


def idle_cap_sport(sport: str) -> bool:
    """Whether the re-test idle cap applies to a sport: the sports named in $EO_RETEST_IDLE_SPORTS (comma list) when it
    is set, else every sport whose sport.toml declares protocol = "turn" (the turn-based sports of this release, the set
    the Checkpoint Evaluation ran the cap on)."""
    env = os.environ.get("EO_RETEST_IDLE_SPORTS")
    if env is not None:
        return sport in {x for x in env.split(",") if x}
    p = Path(__file__).resolve().parents[2] / "sports" / sport / "sport.toml"
    if not sport or not p.is_file():
        return False
    import tomllib
    return (tomllib.loads(p.read_text()).get("sport") or {}).get("protocol") == "turn"


def idle_cap_watch(runs_dir: str, fid: str, me: str, cap_s: float, stop, rec: dict, poll_s: float = 30.0) -> None:
    """Re-test rule (11-07): a seat on its turn with no action for cap_s loses (it resigns through the world's own seat
    endpoint, called from inside the world over the management channel's exec); the official matches are untouched. Only
    for the turn sports (idle_cap_sport). Writes rec["idle_cap"]."""
    import glob, shlex, time as _t                               # noqa: E401
    n = 0
    while not stop.wait(poll_s):
        runs = sorted(glob.glob(f"{runs_dir}/{fid}_run-*"), key=os.path.getmtime)
        if not runs:
            continue
        R = Path(runs[-1]); ep = R / "world_data" / "episode.jsonl"
        if not ep.is_file():
            continue
        last = None; start = None; over = False
        try:
            for ln in ep.read_text(errors="replace").splitlines():
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                ev = e.get("ev")
                if ev == "match_start":
                    start = float(e.get("ts") or 0)
                elif ev == "act_received" and e.get("seat") == me:
                    last = float(e.get("ts") or 0)
                elif ev in ("match_end", "over", "final", "resign", "forfeit"):
                    over = True
        except OSError:
            continue
        ref = last or start
        if over or not ref or _t.time() - ref < cap_s:
            continue

        def exec_world(mode):
            nonlocal n
            n += 1
            cid = f"idle-{int(_t.time() * 1000)}-{n}"
            cmd = "python3 -c " + shlex.quote(IDLE_PROBE) + " " + " ".join(shlex.quote(x) for x in (me, mode, f"re-test idle cap: no action for {int(cap_s)} s on its turn (rule 11-07)"))
            (R / "mgmt").mkdir(exist_ok=True)
            tmp = R / "mgmt" / f".{cid}.tmp"; tmp.write_text(json.dumps({"op": "exec", "cmd": cmd, "id": cid}))
            tmp.replace(R / "mgmt" / f"cmd-{int(_t.time() * 1000)}-{n:04d}.json")
            for _ in range(60):
                o = R / "mgmt" / f"out-{cid}.json"
                if o.is_file():
                    try:
                        out = json.loads(o.read_text())
                        return json.loads((out.get("stdout") or "").strip().splitlines()[-1])
                    except (ValueError, IndexError):
                        return {"error": (o.read_text())[:300]}
                _t.sleep(2)
            return {"error": "no reply from the management channel"}
        stt = exec_world("status")
        rec.setdefault("idle_cap_checks", []).append({"at": _t.time(), "idle_s": round(_t.time() - ref), **{k: stt.get(k) for k in ("code", "your_turn", "phase", "done", "error")}})
        if stt.get("your_turn") and not stt.get("done") and stt.get("phase") == "play":
            rs = exec_world("resign")
            rec["idle_cap"] = {"cap_s": cap_s, "idle_s": round(_t.time() - ref), "last_act_ts": last, "resign": rs, "at": _t.time()}
            return


def fixture_of(job: dict, tv, ents: dict, rec: dict, platform_cpus=None) -> dict:
    """The re-test match's ad-hoc fixture: the job's seed (a public dev seed as is, any other as the recorded seed
    override), its level and world variables, one execution (no automatic rerun)."""
    from framework.run import fixture as fxm  # noqa: PLC0415
    over = {str(k): str(v) for k, v in (job.get("env") or {}).items()}
    if job.get("level") is not None:
        over["RCB_LEVEL"] = str(job["level"])
    if platform_cpus:
        over["RCB_PLATFORM_CPUS"] = f"last:{platform_cpus}"
        over["RO_PLATFORM_UNDERSIZE"] = "allow"
    seed = int(job["seed"])
    dev = seed if seed in (tv.dev_seeds or []) else (tv.dev_seeds or [1])[0]
    if seed != dev:
        over.update(DUEL_SEED=str(seed), RCB_SEED=str(seed))
    rec["overrides"] = over
    return fxm.make(tv, ents, seed=dev, created_by="growth-retest", overrides=over or None,
                    rerun={"max_runs": 1, "on_faults": list(fxm.DEFAULT_RERUN["on_faults"])})


def team_flags(job: dict, rec: dict, cut: dict) -> None:
    """A team re-test's flags: per side whether its programs acted, every replayed seat's gateway cut held."""
    acted = {}
    for side, sp in (job.get("sides") or {}).items():
        acted[side] = any(bool((rec["seats"].get(s) or {}).get("applied")) for s in sp.get("seats") or {})
    rec["sides_acted"] = acted
    replayed = [s for s, x in rec["seats"].items() if "from" in x]
    rec["gateway_cut_ok"] = bool(replayed) and all(
        s in cut and int(((rec["seats"][s].get("gateway_requests") or {}).get("model_calls")) or 0) == 0
        for s in replayed)
    rec["program_acted"] = bool(acted) and all(acted.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", required=True)
    ap.add_argument("--job", required=True, help="the job (JSON file, or a JSON object)")
    ap.add_argument("--site", required=True)
    ap.add_argument("--scheduler", default="slurm", choices=("slurm", "local"))
    ap.add_argument("--node-cores", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--entries-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-root", default="")
    ap.add_argument("--grace", type=float, default=20.0)
    ap.add_argument("--dry", action="store_true", help="build the entries and the fixture, do not run")
    ap.add_argument("--docker-map", default="", help="JSON {image ref or tag: {id, repo_digests}} of images built on "
                    "another host whose SIFs are in the site's store: no docker call on this host")
    a = ap.parse_args(argv)
    job = json.loads(a.job) if a.job.lstrip().startswith("{") else json.loads(Path(a.job).read_text())
    for k in ("seat_cpus", "seat_mem_gb", "world_cpus", "platform_cpus"):
        setattr(a, k, job.get(k))
    a.seat_cpus = int(a.seat_cpus or 8)
    a.seat_gpus = int(job.get("seat_gpus") or 0)     # retest.toml seat.gpus: the re-test keeps the seat's GPU
    for k in ("runs_dir", "entries_dir", "out", "site") + (("docker_map",) if a.docker_map else ()):
        setattr(a, k, str(Path(getattr(a, k)).resolve()))
    if a.ledger:
        os.environ["RCB_POOL_LEDGER"] = str(Path(a.ledger).resolve())
    os.environ["EO_RUNS_DIR"] = a.runs_dir
    tree = Path(a.tree).resolve()
    sys.path.insert(0, str(tree))
    os.chdir(tree)
    rec = {"job": job, "tree": str(tree), "started": time.time(), "seats": {}}
    try:
        from framework.run import canon, entries, runner, tasks  # noqa: PLC0415
        from framework.ckpt import replay  # noqa: PLC0415
        adapt(a, rec, job)
        tv = tasks.resolve(job["task"])
        rec["task_release"] = tv.release
        Path(a.entries_dir).mkdir(parents=True, exist_ok=True)
        me = job.get("plays_as") or "A"
        ents = seat_entries(job, tv, a.entries_dir, rec)
        for ev in ents.values():
            entries.keep(ev, runner.runs_root() / "_entries")
        cut = replay.gateway_seat_env(ents)
        rec["gateway_cut_seats"] = sorted(cut)
        fixture = fixture_of(job, tv, ents, rec, a.platform_cpus)
        if a.dry:
            rec["dry"] = True
            rec["fixture"] = fixture.get("fixture_id") if isinstance(fixture, dict) else None
        else:
            b = replay._backend("apptainer", a.site, a.scheduler)
            cf = Path(a.entries_dir).parents[1] / "constraints.json"   # the operator's file: a sport's node constraint overrides the site's
            if cf.is_file() and (json.loads(cf.read_text()).get(str(job.get("sport"))) is not None):
                b.site.slurm["sbatch_extra"] = [x for x in (b.site.slurm.get("sbatch_extra") or []) if not x.startswith("--constraint")] + \
                    [f"--constraint={json.loads(cf.read_text())[str(job.get('sport'))]}"]
            r = runner.Runner(b, options={"grace_s": a.grace, "series_feed": "off",   # a re-test: no series
                                          **({"seat_env": cut} if cut else {})})
            stop_idle = threading.Event()
            if idle_cap_sport(str(job.get("sport") or "")) and getattr(b, "site", None) is not None and not b.site.ssh:
                fid = fixture.get("fixture_id") if isinstance(fixture, dict) else None
                if fid:
                    threading.Thread(target=idle_cap_watch, daemon=True, args=(b.site.runs_dir(), fid, me,
                                     float(os.environ.get("EO_RETEST_IDLE_CAP_S", "600")), stop_idle, rec)).start()
            try:
                last = r.run(fixture, hooks={})[-1]
            finally:
                stop_idle.set()
            rd = runner.runs_root() / last["fixture"]["id"] / f"run-{last['attempt']}"
            fin = canon.read_json(rd / "world" / "final.json", {}) or {}
            v = canon.read_json(rd / "verdict.json", {}) or {}
            faults = [f.get("code") for f in (v.get("faults") or [])]
            rec.update(run_id=last["run_id"], run_dir=str(rd), state=last["state"], valid=last["outcome"]["valid"],
                       winner=v.get("winner"), sides=dict(tv.sides or {}),
                       scores={s: (x or {}).get("score") for s, x in (v.get("sides") or {}).items()},
                       faults=faults, fault_notes=[(f.get("note") or "")[:300] for f in (v.get("faults") or [])],
                       wscores=fin.get("scores"), wwinner=fin.get("winner") or fin.get("match_winner"),
                       steps=fin.get("steps"))
            # the fixed re-test gives the frozen program fewer resources than its match (a CPU seat): a verdict whose
            # only faults are under_resourced is still a measurement (recorded, not hidden)
            # --keep-root compresses the world's episode on the cluster before the copy back, so the local judge reads
            # "missing episode" (evidence_missing): the measurement stands when that is the only evidence fault and
            # the compressed episode came back (episode_zst)
            ep_zst = (rd / "world" / "episode.jsonl.zst").is_file()
            notes = [(f.get("code"), f.get("note") or "") for f in (v.get("faults") or [])]
            rec["episode_zst"] = ep_zst
            rec["valid_waived"] = bool(fin.get("scores")) and last["state"] == "judged" and all(
                c == "under_resourced" or (c == "evidence_missing" and ep_zst and "missing episode" in n)
                or (c == "resigned" and rec.get("idle_cap"))       # the re-test idle cap (11-07): a loss, measured
                or (c == "image_mismatch" and job.get("world_image"))
                or (c == "render_deadline_miss" and float((fin.get("integrity") or {}).get(
                    "render_miss_fraction") or 1) <= float(job.get("render_miss_ok", 0.05)))
                for c, n in notes)
            for s in ents:
                st = (fin.get("seats") or {}).get(s) or {}
                rec["seats"][s].update(joined=(fin.get("joined") or {}).get(s), applied=st.get("applied", st.get("n_act")),   # a turn sport counts n_act
                                       observations=st.get("observations"), refused=st.get("refused"),
                                       gateway_requests=replay.replay_gateway(rd, s))
            why = no_play(rec, job)                  # a "valid" game nobody played is no measurement
            if why:
                rec["no_play"] = why
            sf = start_failures(rd, [s for s, x in rec["seats"].items() if "from" in x])
            if sf:
                s, x = sorted(sf.items())[0]
                rec["start_failed"] = sf
                rec["error"] = (f"seat {s}: the frozen program's `game start` was refused {x.get('tries')} times "
                                f"({x.get('reason')}); it never started, so this game is no measurement")
            if job["kind"] == "team":
                team_flags(job, rec, cut)
                rec["team_copy"] = team_copy_check(rd, job, rec)
                rec["gpu_needed"] = any(gpu_needed(rd, s) for s, x in rec["seats"].items() if "from" in x)
            else:
                g = (rec["seats"][me].get("gateway_requests") or {})
                rec["gateway_cut_ok"] = (me not in cut and job["kind"] == "reference") or \
                    (me in cut and int(g.get("model_calls") or 0) == 0)
                rec["program_acted"] = bool(rec["seats"][me].get("applied"))
                rec["gpu_needed"] = gpu_needed(rd, me)
            if fin.get("drill") is not None:
                rec["drill"] = fin.get("drill")
    except BaseException as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        rec["traceback"] = traceback.format_exc()[-4000:]
    rec["ended"] = time.time()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # tmp + rename, as queue.write_res (not imported: this script runs against another tree's framework/): `eo growth
    # status` / `collect` may read res/ while the queue still runs
    rec.update(slimmed=True, slim_pending=True)     # a feeder still running old code must not slim this Run: slim_keep below decides (status tool)
    tmp = Path(a.out).with_name(Path(a.out).name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))
    os.replace(tmp, a.out)
    print(json.dumps({k: rec.get(k) for k in ("state", "valid", "valid_waived", "wscores", "faults",
                                                "gateway_cut_ok", "gpu_needed", "error")}), flush=True)
    return 0 if not rec.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
