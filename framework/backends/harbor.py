"""HarborBackend: the pinned multi-seat Harbor fork as one execution backend (Harbor
is wrapped as a backend; the Run and the match semantics are ours).

Harbor does the deployment of one match: the compose stack, every seat's harness installed with egress and then cut off
the internet, the harness started (the adapters in players/harnesses open the seat session first and keep the seat
until the match is over: run_seat), the artifacts downloaded and its own verifier. Harbor's job and trial are internal
to this backend: the job is named after our Run, its directory is <run>/platform/harbor/, and nothing outside this
module reads a Harbor name. The Runner gets the same contract as from ComposeBackend: the world's files under
<run>/world, each seat's workspace under <run>/seats/<seat>/output, the platform events, the delivered resources.

The harbor binary must be the pinned fork (harbor_guard of tools/olympiad/v02_run.sh, the one implementation of the
guard); check() refuses otherwise. Snapshots (the persistent format) are not supported by this backend in v1: check()
refuses a persistent fixture (ComposeBackend takes it). Credentials: the caller's environment (what the legacy run
scripts export per seat) and --env-file are passed to Harbor as they are; nothing here reads them.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from framework.run import alloc, canon, carry, entries as entmod, ids, stop
from framework.run.fingerprint import PORTABLE_ENV
from framework.run.tasks import size_text
from . import docker as dk
from . import base
from . import crash_files
from . import model_seats as ms
from .base import Backend, BackendError, EventLog, Plan
from .compose import _container_resources, _net_internal, _seat_group, _svc_of

REPO = Path(__file__).resolve().parents[2]
V02 = REPO / "tools" / "olympiad" / "v02_run.sh"
POLL_S = 5.0


CARRY_ADAPTERS = "players.harnesses."     # our adapters load a carry-in snapshot; Harbor's built-in agents cannot
ORACLE_SEAT = "players.harnesses.oracle_seat:OracleSeat"


def agent_user_of(task_dir: Path) -> str | None:
    """task.toml [agent] user: the user Harbor runs the harness as (gen-2: "player"); None = the image's USER."""
    try:
        import tomllib  # noqa: PLC0415
    except ImportError:  # python 3.10
        import tomli as tomllib  # type: ignore  # noqa: PLC0415
    try:
        return ((tomllib.loads((Path(task_dir) / "task.toml").read_text()).get("agent") or {}).get("user")) or None
    except (OSError, ValueError):
        return None


def carry_cap() -> int:
    return carry.cap_bytes()


# the repository of the pinned multi-seat Harbor fork (RO_HARBOR_PIN), as runs record it
FORK = "CHIGUI0/harbor"  # public-clean: allow (a dependency's repository name)


def harbor_bin() -> str:
    return os.environ.get("HARBOR") or "harbor"


def pin() -> str | None:
    m = re.search(r"^RO_HARBOR_PIN=([0-9a-f]{40})", V02.read_text(), re.M) if V02.is_file() else None
    return m.group(1) if m else None


def guard(harbor: str | None = None) -> tuple[bool, str]:
    """(ok, message) of harbor_guard (v02_run.sh) for the given binary."""
    r = subprocess.run(["bash", "-c", f'source "{V02}"; harbor_guard && echo HARBOR_GUARD_PASSED'],
                       capture_output=True, text=True, timeout=180,
                       env={**os.environ, "HARBOR": harbor or harbor_bin()})
    ok = r.returncode == 0 and "HARBOR_GUARD_PASSED" in r.stdout
    lines = [x for x in (r.stderr or r.stdout).strip().splitlines() if x.strip()]
    mine = [x for x in lines if x.startswith("harbor:")]       # the guard's own sentence, whole (never cut mid-way)
    return ok, (mine[-1] if mine else (lines[-1] if lines else "")).strip()


def job_name(run_id: str) -> str:
    """Harbor's job name for our Run (Harbor names: [A-Za-z0-9._-])."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", ids.slug(run_id))


def compose_project(trial_name: str) -> str:
    """The compose project Harbor gives a trial's environment (harbor environments/docker: <trial>__env, sanitized)."""
    name = (trial_name + "__env").lower()
    if not re.match(r"^[a-z0-9]", name):
        name = "0" + name
    return re.sub(r"[^a-z0-9_-]", "-", name)


def _mirror(src: Path, dst: Path, texts: dict) -> None:
    """A copy of the package directory `src` at `dst` (hard links where the file system allows, else copies; symbolic
    links kept as links) with the files `texts` (relative path -> text) written in place of the package's own."""
    src, dst = Path(src), Path(dst)
    for d, dirs, files in os.walk(src):
        rel = Path(d).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in dirs + files:
            s, t = Path(d) / name, dst / rel / name
            if s.is_symlink():
                os.symlink(os.readlink(s), t)
            elif name in files and str(rel / name) not in texts:
                try:
                    os.link(s, t)
                except OSError:                    # another file system, or links not allowed: a copy
                    shutil.copy2(s, t)
        dirs[:] = [x for x in dirs if not (Path(d) / x).is_symlink()]
    for rel, text in texts.items():
        f = dst / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists() or f.is_symlink():
            f.unlink()                             # never write through a link into the package
        f.write_text(text)


def competition_package(task, plan, brief: dict) -> tuple[Path, Path]:
    """A competition's fixture on Harbor (the unified instruction of 10-30): Harbor gives each seat the instruction file
    of the package it runs (the seat's own file of task.toml [[seats]], else instruction.md) and the seat image's
    /opt/rules/RULES.md as `game rules`. The Run gets its own copy of the package, <run>/platform/package/, with each
    seat's instruction file holding the text the Runner composed (Plan.brief), and a compose overlay that binds the
    composed `game rules` (Part A + Part B) read-only over every seat's /opt/rules/RULES.md (the seat image stays the
    locked one). Returns (the package directory, the overlay file)."""
    seats = ms.task_seats(task.path)
    texts = {}
    for s, text in brief["instruction"].items():
        rel = (seats.get(s) or {}).get("instruction") or "instruction.md"
        if texts.get(rel, text) != text:
            raise BackendError(f"seats sharing {rel} were given different instructions")
        texts[rel] = text
    pkg = plan.run_dir / "platform" / "package"
    if pkg.exists():
        shutil.rmtree(pkg)
    _mirror(task.path, pkg, texts)
    rules = plan.run_dir / "platform" / "rules" / "RULES.md"
    rules.parent.mkdir(parents=True, exist_ok=True)
    rules.write_text(brief["rules"])
    os.chmod(rules, 0o644)
    services = {}
    for s in plan.entries:
        svc = (seats.get(s) or {}).get("service") or (getattr(task, "services", None) or {}).get(s)
        if not svc:
            raise BackendError(f"seat {s}: no compose service to give the competition's rules to")
        services[svc] = {"volumes": [{"type": "bind", "source": str(rules.resolve()), "target": ms.SEAT_RULES_PATH,
                                      "read_only": True}]}
    overlay = plan.run_dir / "platform" / "competition_rules.compose.json"
    overlay.write_text(json.dumps({"services": services}, indent=1, sort_keys=True))
    return pkg, overlay



def service_images(task_path) -> list:
    """The images the task's compose file names by image ID (sha256:...): the pinned official images."""
    from .apptainer_plan import load_compose  # noqa: PLC0415
    comp = Path(task_path) / "environment" / "docker-compose.yaml"
    if not comp.is_file():
        return []
    return sorted({str(s["image"]) for s in (load_compose(comp).get("services") or {}).values()
                   if isinstance(s, dict) and not s.get("build") and str(s.get("image") or "").startswith("sha256:")})


def seat_builds(task_path) -> list:
    """[(build context, Dockerfile)] of the images the task's compose file builds (the seat images)."""
    from .apptainer_plan import load_compose  # noqa: PLC0415
    comp = Path(task_path) / "environment" / "docker-compose.yaml"
    if not comp.is_file():
        return []
    out = []
    for s in (load_compose(comp).get("services") or {}).values():
        b = (s or {}).get("build")
        if b:
            b = {"context": b} if isinstance(b, str) else b
            item = ((comp.parent / str(b.get("context") or ".")).resolve(), str(b.get("dockerfile") or "Dockerfile"))
            if item not in out:
                out.append(item)
    return out

class HarborHandle:
    def __init__(self, plan: Plan, cmd: list, env: dict, jobs_dir: Path, job: str, events: EventLog):
        self.plan, self.cmd, self.env, self.jobs_dir, self.job, self.events = plan, cmd, env, jobs_dir, job, events
        self.proc: subprocess.Popen | None = None
        self.trial: Path | None = None
        self.project: str | None = None
        self.inspected: dict = {}
        self.stop = threading.Event()
        self.watch: subprocess.Popen | None = None
        self.started = None
        self.released = False
        self.ended = None
        self.log_file = None
        self.net_internal: dict = {}
        self.numeric: dict = {}
        self.tail = None                          # base.GatewayTail: the live gateway logs (the integrity monitor)
        self.ckpt = None                          # framework.ckpt.Watcher: the controller snapshots


class HarborBackend(Backend):
    kind = "harbor"
    version = "harbor-backend 0.1.0"
    delivers_series_feed = False     # no series feed here, so its Runs neither draw nor wait for its video

    def __init__(self, backend_id: str | None = None, harbor: str | None = None, env_file: str | None = None,
                 log=None, certification: str | None = None, render_video: bool | None = None):
        super().__init__(backend_id=backend_id, certification=certification)
        self.harbor = harbor or harbor_bin()
        self.env_file = env_file
        self.render_video = render_video
        self.log = log or (lambda *a: print("[harbor]", *a, flush=True))
        p = pin()
        self.version = f"harbor-backend 0.1.0 ({FORK}@{p[:8] if p else 'unpinned'})"

    def capabilities(self) -> dict:
        from framework.run import admission  # noqa: PLC0415
        gpus = _gpus()
        return {"schema": "eo-backend-capability/1", "backend_id": self.backend_id, "kind": "harbor",
                "version": self.version,
                "hosts": [{"name": admission.hostname(), "physical_cores": len(alloc.PA.topology()),
                           "reserved_cores": 0, "memory": "unknown", "gpus": [g["index"] for g in gpus],
                           "cpu_model": admission.cpu_model()}],
                "certification": {"id": self.certification, "suites": [], "passed_at": None},
                "capabilities": {
                    "max_seats": 16,
                    "topology": {"world": 1, "gateway": "per_seat_identity", "practice_sidecar": "per_seat"},
                    "isolation": {"seat_network": "isolated", "cross_seat": "deny", "egress_after_install": "cut"},
                    "cpu": {"whole_cores": True, "cpuset": True, "smt_share": False},
                    "memory": {"pool": "per_container"},
                    "gpu": {"exclusive_per_seat": True, "max_per_match": len(gpus)},
                    "network": {"networks_per_match": "2n+1", "address_pool_free": 0},
                    "snapshot": {"supported": True, "method": "carry-in by the seat adapter before the install "
                                 "(players/harnesses seat_session.carry_in); carry-out by docker cp of the stopped "
                                 "seat (Harbor keeps the containers); over the quota: carry_nothing (no disk limit on "
                                 "these hosts)", "max_size": size_text(carry_cap())},
                    "seat_auth": "address",
                    "events": ["container_start", "container_exit", "harness_start", "harness_exit", "egress_cut",
                               "match_start", "match_end", "fault_injected", "cleanup"],
                    "collect": True, "long_running_harness": True, "safeguards": dict(self.SAFEGUARDS),
                    "service_guarantees": base.declared_service_guarantees("harbor")}}

    def launchable(self, entry) -> str | None:
        ip = str(entry.player.get("agent_import_path") or "")
        if entry.builtin and ip in ("oracle", "nop"):
            return None
        if ":" in ip:
            return None
        return "no Harbor agent class for this entry"

    def check(self, run_id, request, entries, reserve=True, task=None, mode="official", carry_in=None) -> dict:
        ok, msg = guard(self.harbor)
        # Harbor runs the task's compose as it is: the reserved cpusets reach the containers only through the
        # task's own RCB_POOL_CPUS_<seat> variables, so a task without a pool reserves nothing here
        pinned = task is None or task.pool
        pre = super().check(run_id, request, entries, reserve=reserve and ok and pinned, task=task, mode=mode,
                            carry_in=carry_in)
        pre["checks"].append({"name": "harbor_pinned_fork", "need": pin() or "pinned", "offer": "yes" if ok else msg,
                              "ok": ok})
        if request.get("snapshot"):                   # persistent: every seat's adapter must load the carry-in
            for seat, ev in entries.items():
                ip = str(ev.player.get("agent_import_path") or "")
                ok_c = ip.startswith(CARRY_ADAPTERS) or (ev.builtin and ip == "oracle")   # oracle: OracleSeat
                pre["checks"].append({"name": f"carry.{seat}", "need": "an adapter that loads the carry-in",
                                      "offer": ip if ok_c else f"{ip}: Harbor's own agent cannot ({ORACLE_SEAT} "
                                      "plays the reference player and can)", "ok": ok_c})
        if task is not None and not task.pool:        # Harbor runs the task's compose as it is: no cpuset to fill in
            pre["checks"].append({"name": "seat_cpuset", "need": "whole cores pinned per seat", "offer": "CPU quota "
                                  "only (the task declares no [pool]; ComposeBackend pins it)", "ok": False})
        if base.verdict_of(pre["checks"], mode) == "refuse":      # the one waiver rule (base.WAIVABLE_CATEGORIES)
            if pre.get("reservation"):
                alloc.release(pre["reservation"]["key"])
            pre["result"], pre["reservation"] = "refuse", None
        return pre

    def free_networks(self) -> int | None:
        return dk.free_networks()

    # ------------------------------------------------------------------ provision / start
    def provision(self, plan: Plan) -> HarborHandle:
        task = plan.task
        events = EventLog(plan.run_dir / "platform" / "events.jsonl")
        if plan.series_feed:                 # delivered by the compose, apptainer and fake backends only
            events.add("series_feed_skipped", seats=sorted(plan.series_feed), why="not delivered by the harbor backend")
        jobs = plan.run_dir / "platform" / "harbor"
        jobs.mkdir(parents=True, exist_ok=True)
        job = job_name(plan.run_id)
        env = dict(os.environ)                                    # the caller's per-seat credentials, if any
        for k in PORTABLE_ENV:                                    # the float mode is the Runner's run setting alone
            env.pop(k, None)                                      # (plan.world_env), never the operator's shell
        env.update({"RCB_PLAYER_MODE": "oracle" if all(e.builtin for e in plan.entries.values()) else "model",
                    "PYTHONPATH": str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")})
        if self.render_video is not None:
            env["RCB_RENDER_VIDEO"] = "1" if self.render_video else "0"
        env.setdefault("RCB_RENDER_VIDEO", "0")
        env.update(plan.world_env)
        env["RO_SEAT_GRACE_S"] = str(plan.grace_s)          # the seat adapters' grace after the match (run_seat)
        from framework.run.runner import outer_bound_s  # noqa: PLC0415
        env["RO_SEAT_HOLD_MAX_S"] = str(int(outer_bound_s(task, plan.wall_cap_s)))   # never hold a seat past it
        for s, e in plan.seat_env.items():
            env.update(e)
        env.update((plan.reservation or {}).get("env") or {})
        if any(e.builtin for e in plan.entries.values()) and not env.get("RO_T0"):
            nop = [s for s, e in plan.entries.items() if e.builtin and e.player.get("agent_import_path") == "nop"]
            if nop:
                env["RO_T0"] = "service_start"       # a nop seat never opens its session (tools/live.py --harbor)
        args = []
        for s, ev in plan.entries.items():
            ip = str(ev.player.get("agent_import_path") or "")
            if ev.builtin and ip == "oracle":         # the reference player through our seat adapter: its exit is an
                args += ["--seat", f"{s}={ORACLE_SEAT}"]   # event, the seat lives until match end + grace (rule 3)
                ip = ORACLE_SEAT
            else:
                args += entmod.harbor_seat_args(ev, s)
            if ip == ORACLE_SEAT:
                args += ["--seat-kwarg", f"{s}:solution_dir={task.path / 'solution'}"]
            for k, v in ((plan.options.get("seat_kwargs") or {}).get(s) or {}).items():   # tests: adapter modes
                args += ["--seat-kwarg", f"{s}:{k}={v}"]
            if plan.carry_out:                         # persistent: the adapter loads the carry-in before its install
                sp = plan.snapshot_paths.get(s) or {}
                kw = {"carry_dir": plan.run_dir / "carry", "carry_seat": s,
                      "carry_include": ",".join(sp.get("include") or []),
                      "carry_exclude": ",".join(sp.get("exclude") or []),
                      "carry_skip": ",".join(sp.get("skip") or []),
                      "resume": entmod.resume_policy(ev)}   # the Entry's resume policy (none | last)
                if s in plan.carry_in:
                    kw["carry_in"] = plan.carry_in[s]["tar"]
                args += [x for k, v in kw.items() if v != "" for x in ("--seat-kwarg", f"{s}:{k}={v}")]
        pkg, overlay = task.path, None
        brief = ms.plan_brief(plan)        # a competition's fixture: the composed instruction and `game rules`
        if brief is not None:
            pkg, overlay = competition_package(task, plan, brief)
            events.add("competition_rules", seats=sorted(plan.entries), digest=brief["digests"]["rules"])
            events.add("competition_instruction", digests=dict(brief["digests"]["instruction"]))
        for ctx, df in seat_builds(task.path):          # Harbor builds the seat image: its pinned base first
            dk.ensure_bases(ctx, df, log=self.log)        # (FROM the kit's base, pulled under its new name)
        for img in service_images(task.path):           # Harbor's compose names the pinned images by their IDs
            dk.ensure_image(img, log=self.log)
            if dk.store_ref(img) != img:
                raise BackendError(f"the harbor backend needs Docker's classic image store: this host's store knows "
                                   f"the pinned image {img[:19]} only by its manifest digest (--backend compose "
                                   "works on both stores)")
        cmd = [self.harbor, "run", "-p", str(pkg), *args]
        if overlay is not None:
            cmd += ["--extra-docker-compose", str(overlay)]
        if plan.carry_out:                             # keep the stopped containers: the carry-out reads them
            cmd += ["--ek", "keep_containers=true"]
        ef = plan.options.get("env_file") or self.env_file
        if ef:
            cmd += ["--env-file", str(ef)]
        cmd += ["-k", "1", "-n", "1", "-r", "0", "-o", str(jobs), "--job-name", job]
        canon.write_json(plan.run_dir / "platform" / "harbor_command.json",
                         {"argv": cmd[1:], "job": job, "env_keys": sorted(k for k in env if k not in os.environ
                                                                          or env[k] != os.environ.get(k))})
        return HarborHandle(plan, cmd, env, jobs, job, events)

    def start(self, h: HarborHandle) -> None:
        h.log_file = open(h.plan.run_dir / "platform" / "harbor.log", "w")
        h.proc = subprocess.Popen(h.cmd, stdout=h.log_file, stderr=subprocess.STDOUT, env=h.env,
                                  cwd=str(REPO), start_new_session=True)
        h.started = time.time()
        h.events.add("backend_start", pid=h.proc.pid, job=h.job)
        threading.Thread(target=self._follow, args=(h,), daemon=True).start()
        for i, tmpl in enumerate(h.plan.options.get("watchers") or []):   # record-only diagnostics on the job
            argv = [str(x).format(job_dir=h.jobs_dir / h.job, pid=os.getpid(), repo=REPO) for x in tmpl]
            lf = open(h.plan.run_dir / "platform" / f"watcher_{i}.log", "w")
            w = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO), env=dk.minimal_env(
                {"PYTHONPATH": str(REPO)}))
            h.events.add("watcher_start", argv=argv[1:3], pid=w.pid)

    def _follow(self, h: HarborHandle) -> None:
        """Find Harbor's trial and its compose project, follow its containers' events, inspect them while they run."""
        while not h.stop.is_set() and h.trial is None:
            trials = [d for d in (h.jobs_dir / h.job).glob("*") if d.is_dir()]
            if trials:
                h.trial = trials[0]
                h.project = compose_project(h.trial.name)
                h.events.add("trial", project=h.project)
                break
            if h.proc and h.proc.poll() is not None:
                return
            time.sleep(1)
        if h.trial is None:
            return
        f = h.plan.run_dir / "platform" / "docker_events.jsonl"
        h.watch = subprocess.Popen(["docker", "events", "--filter", f"label=com.docker.compose.project={h.project}",
                                    "--format", "{{json .}}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   text=True, env=dk.minimal_env())

        def pump():
            with f.open("a") as out:
                for line in h.watch.stdout:
                    out.write(line)
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    act = e.get("Action") or ""
                    attrs = (e.get("Actor") or {}).get("Attributes") or {}
                    svc = attrs.get("com.docker.compose.service")
                    if act == "start":
                        h.events.add("container_start", service=svc)
                    elif act in ("die", "oom", "kill"):
                        h.events.add({"die": "container_exit", "oom": "oom_kill", "kill": "container_kill"}[act],
                                     service=svc, code=attrs.get("exitCode"), signal=attrs.get("signal"))
        threading.Thread(target=pump, daemon=True).start()
        seen_egress = set()
        started = ended = False
        probed = not h.plan.options.get("probe_isolation")
        seat_svcs = {s: h.plan.task.services.get(s) for s in h.plan.entries}
        while not h.stop.is_set():                        # inspect the live containers: delivered values, egress cut
            cs = dk.inspect(dk.project_containers(h.project, all_=False))
            for c in cs:
                svc = _svc_of(c)
                if svc:
                    h.inspected[svc] = c
                for n in ((c.get("NetworkSettings") or {}).get("Networks") or {}):
                    if n not in h.net_internal:            # read while the network exists (Harbor removes it)
                        h.net_internal[n] = _net_internal(n)
                nets = ((c.get("NetworkSettings") or {}).get("Networks") or {}).keys()
                if svc and svc.startswith("seat") and svc not in seen_egress and cs and \
                        not any("egress" in n for n in nets) and _had_egress(h, svc):
                    seen_egress.add(svc)
                    h.events.add("egress_cut", service=svc)
            if h.ckpt is None and h.plan.controllers and all(v in h.inspected for v in seat_svcs.values()):
                self._ckpt_start(h, seat_svcs)
            if not probed and cs and len(seen_egress) == len(seat_svcs) and \
                    all(v in h.inspected for v in seat_svcs.values()):   # after the install: egress cut everywhere
                probed = True
                self._probe(h, seat_svcs)
            cid = self._world_cid(h)
            if cid:
                h.world_seen = True
            if cid and not h.numeric:                     # the world's numeric stack as it runs (replay conditions)
                from framework.run import fingerprint  # noqa: PLC0415
                r = dk.sh(["docker", "exec", cid, "python3", "-c", fingerprint.WORLD_PROBE], timeout=120)
                try:
                    h.numeric = json.loads((r.stdout or "").strip().splitlines()[-1])
                except (ValueError, IndexError):
                    h.numeric = {"error": (r.stderr or r.stdout or "")[-300:]}
                canon.write_json(h.plan.run_dir / "platform" / "world_runtime.json", h.numeric)
            if cid and not started:                       # the match timeline, read from the world's own files
                r = dk.sh(["docker", "exec", cid, "sh", "-c",
                           "grep -m1 -c -E '\"ev\": \"(run|start|turn)\"' /data/episode.jsonl"], timeout=60)
                if r.stdout.strip().isdigit() and int(r.stdout.strip()) > 0:
                    started = True
                    h.events.add("match_start")
            if cid and started and not ended:
                r = dk.sh(["docker", "exec", cid, "cat", "/data/final.json"], timeout=60)
                try:
                    fin = json.loads(r.stdout or "{}")
                except ValueError:
                    fin = {}
                if fin.get("graded_ready") and fin.get("reason"):
                    ended = True
                    h.events.add("match_end", reason=fin.get("reason"))
                    if h.ckpt is not None:
                        h.ckpt.finish("end")
            if h.proc and h.proc.poll() is not None:
                break
            h.stop.wait(POLL_S)

    def _probe(self, h: HarborHandle, seat_svcs: dict) -> dict:
        from .base import isolation_probe  # noqa: PLC0415

        def ex(seat, argv):
            c = h.inspected.get(seat_svcs[seat]) or {}
            r = dk.sh(["docker", "exec", c.get("Id", ""), *argv], timeout=120)
            return r.stdout
        names = sorted(h.inspected)
        res = isolation_probe(ex, seat_svcs, names)
        canon.write_json(h.plan.run_dir / "platform" / "isolation.json", res)
        h.events.add("isolation_probe", ok=all(v.get("ok") for v in res.values()))
        return res

    def events(self, h: HarborHandle) -> list[dict]:
        return list(h.events.rows)

    def wait(self, h: HarborHandle, deadline: float) -> dict:
        while h.proc.poll() is None:
            if stop.requested():                       # an operator stop (eo comp run): Harbor ends, then the
                _terminate(h.proc)                     # Runner's cleanup path releases the Run
                h.ended = {"ended": "operator_stop"}
                raise KeyboardInterrupt("operator stop")
            if time.time() > deadline:
                h.events.add("wall_cap")
                _terminate(h.proc)
                h.ended = {"ended": "wall_cap"}
                break
            try:
                h.proc.wait(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                pass
        rc = h.proc.returncode
        h.events.add("backend_exit", code=rc)
        if h.ended is None:
            h.ended = {"ended": "harbor_exit", "code": rc}
        if not getattr(h, "world_seen", False) and not h.events.of("match_start"):
            exc = self._trial_exception(h)                  # the environment never came up (e.g. the address pool):
            if exc:                                         # a provisioning failure, the Run's abort reason
                raise BackendError(f"Harbor could not start the environment: {exc}")
        return dict(h.ended)

    @staticmethod
    def _trial_exception(h: HarborHandle) -> str | None:
        """The exception of the Run's Harbor trial (result.json), if any: type and the end of its message."""
        for f in sorted((h.plan.run_dir / "platform" / "harbor").glob("*/*/result.json")):
            info = (canon.read_json(f, {}) or {}).get("exception_info") or {}
            if info.get("exception_type"):
                return f"{info['exception_type']}: {str(info.get('exception_message') or '')[-400:]}"
        return None

    def _world_cid(self, h: HarborHandle) -> str | None:
        if not h.project:
            return None
        r = dk.sh(["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={h.project}",
                   "--filter", "label=com.docker.compose.service=sim"], timeout=60)
        return r.stdout.split()[0] if r.stdout.split() else None

    def live_metrics(self, h: HarborHandle) -> dict:
        """The Host's integrity block of the world's final.json (base.integrity_of); read without a management
        event (it is only a read)."""
        from .base import integrity_of  # noqa: PLC0415
        from .base import GatewayTail, model_seats  # noqa: PLC0415
        cid = self._world_cid(h)
        if not cid:
            return {}
        r = dk.sh(["docker", "exec", cid, "cat", "/data/final.json"], timeout=60)
        try:
            final = json.loads(r.stdout or "")
        except ValueError:
            final = {}
        out = integrity_of(final)
        if isinstance(final, dict) and final.get("phase") == "over":
            return {**out, "over": True}             # nothing left to end: the monitor stops
        from .base import heartbeat_of  # noqa: PLC0415
        hb = heartbeat_of(final)
        if hb:
            out["heartbeat"] = hb
        if getattr(h, "tail", None) is None:
            h.tail = GatewayTail(model_seats(h.plan), lambda s, off: dk.sh(
                ["docker", "exec", self._world_cid(h) or cid, "sh", "-c",
                 f"tail -c +{int(off) + 1} /data/think_calls_{s}.jsonl 2>/dev/null"], timeout=60).stdout)
        access = h.tail.access()
        if access:
            out["model_access"] = access
        return out

    def world_exec(self, h: HarborHandle, cmd: str, user: str = "root"):
        cid = self._world_cid(h)
        if not cid:
            raise BackendError("no running world container")
        r = dk.sh(["docker", "exec", "-u", user, cid, "sh", "-c", cmd], timeout=120)
        h.events.add("management", cmd=cmd[:120], code=r.returncode)
        return r

    def force_end(self, h: HarborHandle, why: str = "") -> dict:
        from .base import stop_world  # noqa: PLC0415
        return stop_world(self._world_cid(h), h.events, why)

    def inject(self, h: HarborHandle, fault: str) -> dict:
        if fault.startswith("stall_world"):
            from .compose import stall_world  # noqa: PLC0415
            return stall_world(self._world_cid(h), fault, h.events)
        if fault != "kill_world":
            raise NotImplementedError(fault)
        t = time.time()
        cid = self._world_cid(h)
        while not cid and time.time() - t < 600 and h.proc and h.proc.poll() is None:
            time.sleep(1)                                  # Harbor brings the world up after its own setup
            cid = self._world_cid(h)
        if not cid:
            raise BackendError("no running world container")
        h.world_seen = True                                # it came up: its death is the world's, not the setup's
        dk.sh(["docker", "kill", cid], timeout=120)
        h.events.add("fault_injected", fault=fault, service="sim")
        return {"killed": cid[:12]}

    # ------------------------------------------------------------------ collect / release
    def collect(self, h: HarborHandle, run_dir: Path) -> dict:
        run_dir = Path(run_dir)
        missing = []
        trial = h.trial
        world = run_dir / "world"
        world.mkdir(parents=True, exist_ok=True)
        if trial is None:
            missing.append({"name": "world_report", "reason": "Harbor made no trial"})
            return {"missing": missing, "events": list(h.events.rows)}
        data = trial / "artifacts" / "data"
        if data.is_dir():
            for p in data.iterdir():
                if p.is_file():
                    shutil.copy2(p, world / p.name)
        if not (world / "final.json").is_file() and (trial / "verifier" / "final.json").is_file():
            shutil.copy2(trial / "verifier" / "final.json", world / "final.json")
        if not (world / "episode.jsonl").is_file() and (trial / "verifier" / "episode.jsonl").is_file():
            shutil.copy2(trial / "verifier" / "episode.jsonl", world / "episode.jsonl")
        if not (world / "final.json").is_file():
            missing.append({"name": "world_report", "reason": "Harbor collected no final.json"})
        result = canon.read_json(trial / "result.json") or {}
        crashes = crash_files.Ledger(run_dir, h.events)      # core dumps: not copied, recorded

        def copy(src, dst, seat):
            rows = []
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=crash_files.copytree_ignore(src, rows))
            crashes.note(dst, rows, seat)
        for s in h.plan.entries:
            src = trial / "artifacts" / "seats" / s / "app" / "output"
            if src.is_dir():
                copy(src, run_dir / "seats" / s / "output", s)
            elif len(h.plan.entries) == 1 and (trial / "artifacts" / "app" / "output").is_dir():
                copy(trial / "artifacts" / "app" / "output", run_dir / "seats" / s / "output", s)
            ag = trial / "agents" / s
            if ag.is_dir():
                copy(ag, run_dir / "seats" / s / "agent", s)
            sr = (result.get("seats") or {}).get(s) or {}
            ex = (sr.get("agent_execution") or {})
            st = (sr.get("agent_setup") or {})
            if st.get("started_at"):
                h.events.add("harness_install", at=ids.epoch_of(st.get("finished_at")), seat=s,
                             started=st.get("started_at"), finished=st.get("finished_at"))
            early = canon.read_json(ag / "harness_exit.json") if (ag / "harness_exit.json").is_file() else None
            reclaimed = canon.read_json(ag / "harness_reclaimed.json") \
                if (ag / "harness_reclaimed.json").is_file() else None
            if reclaimed:                                  # match end + grace with the harness still running: an
                h.events.add("harness_reclaimed", at=float(reclaimed.get("at") or time.time()), seat=s,   # event
                             why=reclaimed.get("why"), during_match=False, by="backend")
            if early and early.get("at"):                  # the harness's own exit, before the seat was released
                h.events.add("harness_exit", at=float(early["at"]), seat=s,
                             code=0 if early.get("status") == "ok" else None, status=early.get("status"))
            elif ex.get("finished_at"):                    # Harbor's own record of when the seat's agent returned
                exc = (sr.get("exception_info") or {}).get("exception_type")
                h.events.add("harness_exit", at=ids.epoch_of(ex.get("finished_at")), seat=s,
                             code=None if exc or reclaimed else 0, exception=exc,
                             **({"reclaimed": True} if reclaimed else {}))
            if ex.get("finished_at"):                      # when the seat's adapter returned (Harbor's record)
                h.events.add("seat_released", at=ids.epoch_of(ex.get("finished_at")), seat=s)
        crash_rows = crashes.write()
        carry_out = self._carry(h, run_dir) if h.plan.carry_out else {}
        exc = (result.get("exception_info") or {}).get("exception_type")
        if exc:
            h.events.add("backend_error", exception=exc,
                         message=str((result.get("exception_info") or {}).get("exception_message"))[:300])
        sim = h.inspected.get("sim") or {}
        world_env = dict(x.split("=", 1) for x in ((sim.get("Config") or {}).get("Env") or []) if "=" in x)
        for k in [k for k in world_env if k.startswith(("RO_SEED", "DUEL_SEED", "RCB_SEED")) or
                  any(t in k for t in ("KEY", "TOKEN", "SECRET", "ACCOUNT", "ENDPOINT"))]:
            world_env.pop(k)                              # neither the seed nor a credential enters a record
        seat_svcs = set(h.plan.task.services.values())
        seat_img = next((c.get("Image") for n, c in h.inspected.items() if n in seat_svcs), None)
        from framework.task.images import canonical_id  # noqa: PLC0415   (containerd store: manifest -> pinned ID)
        images = {"official_runtime": canonical_id(sim.get("Image")), "seat_runtime": seat_img}
        canon.write_json(run_dir / "platform" / "images.json", images)
        if h.ckpt:
            h.ckpt.finish("end")
            try:
                from framework.ckpt import link  # noqa: PLC0415
                link.finalize(run_dir, h.plan.controllers["store"], seats=list(h.plan.entries))
            except Exception as e:  # noqa: BLE001
                print(f"[harbor] controller snapshots: link failed: {type(e).__name__}: {e}", flush=True)
        return {"missing": missing, "carry_out": carry_out, "world_env": world_env, "events": list(h.events.rows),
                "images": images, "numeric": h.numeric, "crash_artifacts": crash_rows}

    def _ckpt_start(self, h: HarborHandle, seat_svcs: dict) -> None:
        """Every seat's controller snapshots (framework/ckpt), once Harbor's seat containers run."""
        from .base import container_home  # noqa: PLC0415
        h.ckpt = False                                    # tried once
        try:
            from framework.ckpt.docker_reader import start_watcher  # noqa: PLC0415
            user = agent_user_of(h.plan.task.path)
            cs = {s: h.inspected.get(v) or {} for s, v in seat_svcs.items()}
            h.ckpt = start_watcher(h.plan, {s: c.get("Id") for s, c in cs.items()},
                                   {s: container_home(c, user) for s, c in cs.items()},
                                   {s: {"id": c.get("Image")} for s, c in cs.items()},
                                   world_cid=self._world_cid(h))
        except Exception as e:  # noqa: BLE001  (a diagnostic: the match goes on without it)
            print(f"[harbor] controller snapshots off: {type(e).__name__}: {e}", flush=True)

    def _carry(self, h: HarborHandle, run_dir: Path) -> dict:
        """persistent: check each seat's loaded carry-in (the state its adapter read back) against the snapshot's
        digest, then snapshot each stopped seat (Harbor kept the containers) as ComposeBackend does."""
        from .base import container_home, snapshot_seat  # noqa: PLC0415
        out = {}
        cdir = Path(run_dir) / "carry"
        cs = {_svc_of(c): c for c in dk.inspect(dk.project_containers(h.project))} if h.project else {}
        agent_user = agent_user_of(h.plan.task.path)
        for s in h.plan.entries:
            sp = h.plan.snapshot_paths.get(s) or {}
            c = cs.get(h.plan.task.services.get(s, "")) or {}
            home = container_home(c, agent_user) if c else "/root"
            include = entmod.expand_home(sp.get("include") or [], home)
            exclude = entmod.expand_home(sp.get("exclude") or [], home)
            skip = entmod.expand_home(sp.get("skip") or [], home)
            st = cdir / f"{s}.in.state.tar"
            if s in h.plan.carry_in:
                got = carry.state_digest([("/", st.read_bytes())], exclude, skip)[0] if st.is_file() else None
                tar = h.plan.carry_in[s].get("tar")
                roots = carry.roots_present(tar, include) if tar and Path(tar).is_file() else None
                canon.write_json(cdir / f"{s}.in.json", {"expected": h.plan.carry_in[s]["digest"], "loaded": got,
                                                         "include": include, "roots": roots, "exclude": exclude,
                                                         "skip": skip})
                h.events.add("carry_in_loaded", seat=s, digest=got, expected=h.plan.carry_in[s]["digest"])
            st.unlink(missing_ok=True)
            if not c:
                continue
            if (c.get("State") or {}).get("Running"):
                h.events.tearing_down()
                dk.sh(["docker", "stop", "-t", "10", c["Id"]], timeout=120)
            h.events.add("seat_reclaimed", seat=s)
            out[s] = snapshot_seat(h.plan, h.events, s, c["Id"], include, exclude, home, run_dir, skip=skip)
        return out

    def release(self, h: HarborHandle) -> dict:
        if h.released:
            return {}
        h.released = True
        if h.ckpt:
            h.ckpt.finish("released")
        h.events.tearing_down()
        if h.proc is not None and h.proc.poll() is None:
            _terminate(h.proc)
        h.stop.set()
        delivered = {"world": {}, "seats": {}}
        try:
            delivered = self._delivered(h)
        except Exception as e:  # noqa: BLE001
            delivered["error"] = str(e)[:300]
        left, mine = [], 0
        if h.project:
            # the trial's environment and, when Harbor kept the containers (persistent: keep_containers), its
            # verifier's separate environment (<trial>__verifier__trial) too
            projects = [h.project]
            if h.project.endswith("__env"):
                projects.append(h.project[:-len("__env")] + "__verifier__trial")
            for proj in projects:                      # safeguard (c): by the trial's compose projects, never a pattern
                mine += len(dk.project_containers(proj))
                dk.sh(["docker", "compose", "-p", proj, "down", "-v", "--remove-orphans", "-t", "5"], timeout=300)
                for cid in dk.project_containers(proj):
                    dk.sh(["docker", "rm", "-f", cid], timeout=120)
                for net in dk.project_networks(proj):
                    dk.sh(["docker", "network", "rm", net], timeout=120)
                left += dk.project_containers(proj) + dk.project_networks(proj)
        if h.watch is not None:
            h.watch.terminate()
        if h.log_file:
            h.log_file.close()
        key = (h.plan.reservation or {}).get("key")
        if key:
            alloc.release(key)
        for s in h.plan.entries:
            h.events.add("seat_reclaimed", seat=s)
        h.events.add("cleanup", leftovers=left, reservation_released=bool(key))
        delivered["released_at"] = ids.utc_now()
        delivered["leftovers"] = left
        delivered["removed"] = {"at": delivered["released_at"], "count": mine,
                                "leftover": sum(len(dk.project_containers(p)) for p in projects) if h.project else 0}
        canon.write_json(h.plan.run_dir / "platform" / "delivered.json", delivered)
        return delivered

    def _delivered(self, h: HarborHandle) -> dict:
        from framework.run import admission  # noqa: PLC0415
        task, cs = h.plan.task, h.inspected
        out = {"world": {**_container_resources(cs.get("sim")), "host": admission.hostname()}, "seats": {}}
        for s in h.plan.entries:
            group = [cs[g] for g in _seat_group(task, s) if g in cs]
            res = [_container_resources(c) for c in group]
            cpus = sorted({x for r in res for x in alloc.parse(r.get("cpuset") or "")})
            seat_c = cs.get(task.services.get(s, "")) or {}
            nets = sorted(((seat_c.get("NetworkSettings") or {}).get("Networks") or {}).keys())
            internal = all(h.net_internal.get(n, False) for n in nets) if nets else None
            cut = [e["at"] for e in h.events.of("egress_cut") if e.get("service") == task.services.get(s)]
            quota = sum((r.get("nano_cpus") or 0) for r in res) / 1e9
            rec = {"cpuset": alloc.PA.fmt_list(cpus),
                   "whole_cores": alloc.whole_cores(alloc.PA.fmt_list(cpus)),
                   "memory": size_text(sum(r.get("memory_bytes") or 0 for r in res)) or "0MiB",
                   "gpu": next((r.get("gpu") for r in res if r.get("gpu")), None),
                   "pids": sum(r.get("pids") or 0 for r in res),
                   "network": ("isolated: " if internal else "networks: ") + ",".join(
                       n.replace((h.project or "") + "_", "") for n in nets),
                   "cpu_quota": quota}
            if cut:
                rec["egress_cut"] = cut[0]
            out["seats"][s] = rec
        return out


_GPUS = None


def _gpus() -> list:
    global _GPUS
    if _GPUS is None:
        _GPUS = alloc.PA.gpus()
    return _GPUS


def _had_egress(h: HarborHandle, svc: str) -> bool:
    try:
        return bool(re.search(r"egress_" + re.escape(svc.split("_", 1)[-1]) + r"\b",
                              (h.plan.task.path / "environment" / "docker-compose.yaml").read_text()))
    except OSError:
        return False


def _terminate(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, 15)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, 9)
        except OSError:
            proc.kill()
