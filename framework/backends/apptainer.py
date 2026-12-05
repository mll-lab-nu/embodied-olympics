"""ApptainerBackend: a match in apptainer (or singularity) containers, under Slurm or directly on one machine, for hosts
without docker - HPC clusters among them. The same backend contract as ComposeBackend (base.py; the contract tests
framework/backends/tests/test_contract.py), from the same Task package (its docker-compose.yaml says what runs).

    ./eo run --backend apptainer --scheduler slurm|local --site SITE.toml --task ... --entry ...

The site file (apptainer_site.example.toml; $EO_APPTAINER_SITE) holds everything about where the match runs: the
submit host (this machine, or an ssh destination), the shared work directory, the node-local scratch, the apptainer
binary and its setup lines, the Slurm account / partition / limits, the egress allowlists per model route. Nothing of
a particular cluster is in the repository.

One Run = one job on one node (apptainer_plan.py makes it from the compose file):
  isolation      every container in its own network namespace with loopback only (`--net --network none`); the links
                 are unix-socket relays, one directory per (server, caller) pair, mounted only into those two; a seat
                 mounts nothing of another seat; the world tells its seats apart by the relay's source address, as on
                 docker by the container's address (SEAT_HOSTS, THINK_CLIENT_HOST)
  resources      the world, each seat's pool (its container and the sidecars the compose file pins to the seat's
                 cpuset), each other sidecar and each seat driver: one job step each, with its own cgroup (Slurm
                 `srun --exact`: cpus and memory; local: a systemd user scope for memory and pids, taskset to the
                 cores the pool ledger reserved); each step records what it got (stepinfo.py) -> delivered.json
  egress         none for the seats, ever (their harness is installed in their image beforehand: no install-time
                 egress to cut); each model seat's metering proxy in the world reaches only its own model API, through
                 an allow-listed CONNECT proxy of the job controller (the site's [egress.allow] per route)
  credentials    by pointing at files only: per Run, each declared variable is extracted on the submit side straight
                 into the world's 0600 env file (a pipe, never through this process or an argument), which the job
                 controller moves to the node's local disk and deletes before anything starts; `remote:` files are
                 read on the node itself
  management     the Runner drops commands into the world's own management directory (abort, the session channel,
                 the numeric probe) and the controller's queue (kill_world, stall_world, reclaim, stop)
  evidence       the world's /data, each seat's /app/output and /logs/agent, the controller's events, the steps'
                 resource readings, the images' provenance: collected into the Run directory, sealed and judged by the
                 Runner exactly as for ComposeBackend (`eo judge` re-judges offline)

Model seats: the seat image with the entry's harness installed by the adapter's own setup() (on this host, docker,
with egress: apptainer_harness.py), converted to a SIF; on the node the adapter runs unchanged in its seat driver
(the pinned Harbor fork, a driver image), in a step of its own, reaching its seat only through the exec channel.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import threading
import time
from pathlib import Path

from framework.run import alloc, canon, carry, entries as entmod, ids, stop
from framework.run.tasks import size_text
from . import base
from . import crash_files
from . import docker as dk
from . import model_seats as ms
from .apptainer_images import SifStore
from .apptainer_site import Scheduler, Site, SiteError, Transport, fmt_time, parse_time, size_mb
from .base import Backend, BackendError, EventLog, Plan, TransportFault, giveback_extension_s

NODE_FILES = Path(__file__).resolve().parent / "apptainer_node"
POLL_S = float(os.environ.get("EO_APPTAINER_POLL_S") or 3.0)   # seconds between two reads of a match's status files
WALL_CAP_MARGIN_S = float(os.environ.get("EO_WALL_CAP_MARGIN_S", 300))
LINK_WARN_S = float(os.environ.get("EO_LINK_WARN_S", 300))       # the submit side unreachable this long: said once
LINK_PATIENCE_S = float(os.environ.get("EO_LINK_PATIENCE_S", 1800))  # after the match: how long to wait for it
CONTROLLER = {"cpus": 1, "mem_mb": 2048}              # the job controller and the egress proxies (the batch step)


def _say(*a) -> None:
    """The backend's default log line: runner.say (a write error to a closed terminal or pipe is dropped)."""
    from framework.run.runner import say  # noqa: PLC0415
    say(*a)

class ApptainerHandle:
    def __init__(self, plan: Plan, events: EventLog, rdir: str):
        self.plan, self.events, self.rdir = plan, events, rdir
        self.jid: str | None = None
        self.bundle = None
        self.images: dict = {}
        self.sifs: dict = {}
        self.kinds: dict = {}
        self.summary: dict = {}
        self.summary_at = 0.0
        self.ev_offset = 0
        self.harness_done: dict = {}
        self.started = None
        self.ended = None
        self.numeric: dict = {}
        self.released = False
        self.reclaimed = False
        self.tail = None
        self.cred_sources: dict = {}
        self.cred_found: dict = {}
        self.mgmt_seq = 0
        self.seen_start = False
        self.homes: dict = {}
        self.harness_info: dict = {}
        self.poll_lock = threading.Lock()
        self.link_down_since: float | None = None   # the submit side unreachable since (None: reachable)
        self.link_fails = 0
        self.link_warned = False
        self.failed: list = []        # the collect's transfers that failed (the remote run directory is then kept)
        self.carry_failed: dict = {}  # seat -> why its carry-out was not collected


class ApptainerBackend(Backend):
    kind = "apptainer"
    version = "apptainer-backend 0.1.0"

    def __init__(self, site: str | Site | None = None, scheduler: str | None = None, backend_id: str | None = None,
                 certification: str | None = None, log=None, video: bool = False, keep: bool = False,
                 env_file: str | None = None, credentials: list | None = None):
        self.site = site if isinstance(site, Site) else Site.load(site, scheduler)
        super().__init__(backend_id=backend_id or f"apptainer-{self.site.name}-{self.site.scheduler}",
                         certification=certification)
        self.log = log or (lambda *a: _say("[apptainer]", *a))   # a dead terminal or pipe never breaks a cleanup
        self.tr = Transport(self.site, self.log)
        self.sched = Scheduler(self.site, self.tr)
        self.store = SifStore(self.tr, self.log, self.sched)
        self.video, self.keep = video, keep
        self.env_file = env_file
        self.credentials = list(credentials or [])
        self._shape = None

    def descriptor(self) -> dict:
        d = super().descriptor()
        d["site"] = self.site.describe()
        return d

    def executes_here(self) -> bool:
        """The local scheduler on this machine runs the match here; a Slurm job (or a site reached over ssh) runs it on
        the allocated node, whose load the job controller records (status/node.json)."""
        return self.site.scheduler == "local" and not self.site.ssh

    # ------------------------------------------------------------------ capabilities and check
    def shape(self) -> dict:
        if self._shape is None:
            try:
                self._shape = self.sched.node_shape()
            except SiteError as e:
                self._shape = {"cpus": 0, "mem_mb": 0, "max_time_s": None, "error": str(e)[:200]}
        return self._shape

    def capabilities(self) -> dict:
        sh = self.shape()
        cg = self.site.cgroup()
        return {"schema": "eo-backend-capability/1", "backend_id": self.backend_id, "kind": "apptainer",
                "version": self.version,
                "hosts": [{"name": self.site.name, "physical_cores": int(sh.get("cpus") or 0), "reserved_cores": 0,
                           "memory": size_text((sh.get("mem_mb") or 0) << 20) or "0GiB",
                           "gpus": list(range(self.gpus_per_node())),
                           "cpu_model": None}],
                "certification": {"id": self.certification, "suites": [], "passed_at": None},
                "capabilities": {
                    "max_seats": 16,
                    "topology": {"world": 1, "gateway": "per_seat_identity", "practice_sidecar": "per_seat"},
                    "isolation": {"seat_network": "isolated", "cross_seat": "deny", "egress_after_install": "cut"},
                    "cpu": {"whole_cores": cg, "cpuset": True, "smt_share": False},
                    "memory": {"pool": "per_step" if cg else "not_enforced"},
                    "gpu": {"exclusive_per_seat": self.site.scheduler == "slurm" and cg,
                            "max_per_match": self.gpus_per_node(), "models": self.gpu_models(),
                            "min_driver": self.site.min_driver()},
                    "network": {"networks_per_match": "none: loopback-only namespaces and unix-socket relays",
                                "address_pool_free": 0},
                    "snapshot": {"supported": True,
                                 "method": "the seat's declared roots unpacked on the node before any step starts "
                                           "(digest checked) and packed there once the seats are reclaimed; the "
                                           "deterministic tar built on this side (framework/run/carry.py); over the "
                                           "quota: carry_nothing",
                                 "max_size": size_text(carry.cap_bytes())},
                    "seat_auth": "address",
                    "events": ["job_submitted", "job_start", "step_start", "container_exit", "oom_kill",
                               "harness_start", "harness_exit", "harness_reclaimed", "match_start", "match_end",
                               "seat_reclaimed", "fault_injected", "cleanup"],
                    "collect": True, "long_running_harness": True, "safeguards": dict(self.SAFEGUARDS),
                    "service_guarantees": base.declared_service_guarantees("apptainer")}}

    def gpus_per_node(self) -> int:
        """GPUs one node of the site offers: [gpu] per_node (Slurm), this machine's (local)."""
        if self.site.scheduler == "local":
            return len(alloc.PA.gpus())
        return self.site.gpus_per_node()

    def gpu_models(self) -> list[str]:
        """The site's GPU model ([gpu] model, the name nvidia-smi gives) for the pre-start check's gpu_model row;
        locally this machine's. The model a seat really got is read on the node (delivered, gpu probe)."""
        if self.site.scheduler == "local":
            return super().gpu_models()
        m = self.site.gpu.get("model")
        return [str(m)] * max(1, self.gpus_per_node()) if m else []

    def launchable(self, entry) -> str | None:
        if entry.builtin and _builtin_kind(entry) in ("oracle", "nop"):
            return None
        if ms.is_adapter(entry):
            from . import apptainer_harness as ah  # noqa: PLC0415
            return ah.why_not(entry)
        return "ApptainerBackend launches the built-in entries and the seat adapters of players/harnesses only"

    def free_networks(self) -> int | None:
        return 0

    def networks_needed(self, request: dict, entries: dict, task=None) -> int:
        return 0                                          # no docker network: loopback-only namespaces

    def check(self, run_id, request, entries, reserve=True, task=None, mode="official", carry_in=None) -> dict:
        """The base pre-start check (local scheduler: the whole cores reserved in this machine's pool ledger, as
        ComposeBackend; Slurm: the scheduler reserves them when the job starts), with the rows that differ on a site:
        the site reachable and its apptainer able to run a container with no network; the node's shape (cpus, memory,
        the job's time limit against the Task's bound) instead of this machine's; per-step resource enforcement
        (cgroup) as a resource_shape row (a site whose steps get affinity only may run dev matches, recorded);
        the images (their SIFs on the site, or the locked docker images here to convert); the model seats'
        credentials and egress allowlists."""
        local = self.site.scheduler == "local"
        pre = super().check(run_id, request, entries, reserve=reserve and local, task=task, mode=mode,
                            carry_in=carry_in)
        rows = [r for r in pre["checks"] if r["name"] not in ("memory", "networks") and
                not r["name"].startswith("image.")]
        if not local:
            rows = [r for r in rows if r["name"] != "whole_cores"]
        add = []

        def row(name, need, offer, ok):
            add.append({"name": name, "need": need, "offer": offer, "ok": bool(ok)})
        site_ok, why = self._site_ok()
        row("site_reachable", f"{self.site.scheduler} site {self.site.name}: work directory, apptainer with "
            "--network none", why, site_ok)
        sh = self.shape()
        need = self._job_size(request, entries)
        if not local and not self.site.slurm_memory():   # the nodes declare no memory: nothing is reserved
            row("memory", size_text(need["mem_mb"] << 20), "not managed by the site's scheduler (no --mem; the job "
                "has the whole node, its steps no memory limit)", False)
        else:
            row("memory", size_text(need["mem_mb"] << 20), size_text((sh.get("mem_mb") or 0) << 20) or "unknown",
                not sh.get("mem_mb") or need["mem_mb"] <= sh["mem_mb"])
        if not local:
            row("whole_cores", need["cpus"], int(sh.get("cpus") or 0), need["cpus"] <= int(sh.get("cpus") or 0))
        cg = self.site.cgroup()
        if request["per_seat"]["gpus"]:
            drv = self.site.gpu.get("driver")
            row("gpu_driver", f"NVIDIA driver >= {self.site.min_driver()}", f"{drv} (declared)" if drv else
                "checked on the node at provisioning (gpu probe)", not drv or _major(drv) >= self.site.min_driver())
        row("seat_cpuset", "each seat's pool in its own cgroup (cpuset, memory)",
            "cgroup per step" if cg else "CPU affinity only, memory not enforced per step (the site's scheduler has "
            "no per-step cgroup)", cg)
        tmax = sh.get("max_time_s")
        if task is not None and not local:
            from framework.run.runner import outer_bound_s  # noqa: PLC0415
            want = self._job_time(task, float(request.get("wall_cap_s") or task.wall_cap_s))
            row("job_time_limit", fmt_time(outer_bound_s(task, float(request.get("wall_cap_s") or task.wall_cap_s))),
                fmt_time(want) + (f" (the site's max {fmt_time(tmax)})" if tmax else ""),
                want >= outer_bound_s(task, float(request.get("wall_cap_s") or task.wall_cap_s)))
        if task is not None:
            for name, want, have in self._image_rows(task):
                row(f"image.{name}", want, have, have.startswith("ok"))
        for s, ev in entries.items():
            if ms.is_adapter(ev):
                src = ms.credential_sources(s, ev, self.env_file, self.credentials)
                text = (task.path / "environment" / "docker-compose.yaml").read_text() if task is not None else ""
                add.append(_credential_row(s, ev, text, src, self.tr))
                route = _route(ev)
                allow = self.site.allow(route)
                row(f"egress.{s}", f"the seat's model API ({route})", "none needed" if route == "none" else
                    (", ".join(allow) or "no allowlist for this route in the site file ([egress.allow])"),
                    route == "none" or bool(allow))
        pre["checks"] = rows + add
        if base.verdict_of(pre["checks"], mode) == "refuse":
            if pre.get("reservation"):
                alloc.release(pre["reservation"]["key"])
            pre["result"], pre["reservation"] = "refuse", None
        else:
            pre["result"] = "accept"
            if not local:
                pre["reservation"] = {"host": self.site.name, "cpusets": None, "gpu": None, "networks": 0,
                                      "until": "release", "key": None, "env": {},
                                      "scheduler": "slurm: the job's steps get their cpusets when it starts"}
        return pre

    def _site_ok(self) -> tuple[bool, str]:
        try:
            out = self.tr.text(f"mkdir -p {shlex.quote(self.site.runs_dir())} && [ -w {shlex.quote(self.site.runs_dir())} ]"
                               f" && echo workdir-ok\n{self.site.prelude()}\n{self.site.apptainer} --version",
                               timeout=120, login=bool(self.site.setup))
        except SiteError as e:
            return False, str(e)[:200]
        lines = [x for x in out.strip().splitlines() if x.strip()]
        ok = "workdir-ok" in lines and any(("apptainer" in x or "singularity" in x) and "version" in x for x in lines)
        return ok, (lines[-1] if lines else "no answer")[:160]

    def _job_size(self, request: dict, entries: dict) -> dict:
        n = int(request["seats"])
        side = 1 + 2                                       # a practice player per seat (1 cpu), its driver (model seats)
        cpus = int(request["world"]["cpus"]) + n * (int(request["per_seat"]["cpus"]) + side) + CONTROLLER["cpus"]
        mem = size_mb(request["world"]["memory"]) + n * (size_mb(request["per_seat"]["memory"]) + 3072) + \
            CONTROLLER["mem_mb"]
        return {"cpus": cpus, "mem_mb": mem}

    def _job_time(self, task, wall_cap_s: float) -> float:
        from framework.run.runner import outer_bound_s  # noqa: PLC0415
        sl = self.site.slurm
        if sl.get("time"):
            return parse_time(sl["time"])
        want = outer_bound_s(task, wall_cap_s) + 1800       # + provisioning, collection
        tmax = self.shape().get("max_time_s")
        return min(want, tmax) if tmax else want

    def _image_rows(self, task) -> list:
        """(name, the locked digest, "ok: ..." | why not) for the official image: its SIF in the site's store with a
        provenance naming the locked image, or the locked image on this host (converted at provisioning)."""
        out = []
        for name, want, have in base.lock_images(task):
            if want and self.store.present(want):
                out.append((name, want, f"ok: SIF on the site ({self.store.path(want)})"))
            elif have and base.digest_matches(want, have):
                out.append((name, want, "ok: on this host, converted at provisioning"))
            else:
                out.append((name, want, f"absent: neither its SIF on the site nor the image here ({have})"))
        return out

    # ------------------------------------------------------------------ provision
    def provision(self, plan: Plan) -> ApptainerHandle:
        from . import apptainer_plan as ap  # noqa: PLC0415
        task = plan.task
        events = EventLog(plan.run_dir / "platform" / "events.jsonl")
        slug = ids.slug(plan.run_id)
        h = ApptainerHandle(plan, events, f"{self.site.runs_dir()}/{slug}")
        try:
            h.kinds = {s: ("adapter" if ms.is_adapter(ev) else _builtin_kind(ev)) for s, ev in plan.entries.items()}
            sifs, adapters = self._images(h)
            egress = {s: self.site.allow(_route(ev)) for s, ev in plan.entries.items()
                      if h.kinds[s] == "adapter" and _route(ev) != "none"}
            b = ap.build(task, plan, sifs=sifs, entry_kinds=h.kinds, egress=egress, site=self.site,
                         video=self.video, adapters=adapters)
            b.job["slug"] = slug
            b.job["keep_node_tmp"] = bool(self.keep)
            if self.site.verify == "job":                # [site] verify = job: the node checks every SIF first
                b.job["sif_verify"] = [{"sif": p, "sha256": self.store.expected.get(p)}
                                       for p in sorted(set(sifs.values()))]
            h.bundle = b
            from framework.ckpt import replay  # noqa: PLC0415
            for s, ev in plan.entries.items():           # a frozen controller: its own /solution
                if replay.is_controller(ev):
                    b.uploads[f"seats/{s}/solution"] = replay.solution_dir(ev, task)
                elif ms.import_path(ev) == ms.STUB_SEAT:   # the re-wake test seat: the reference program, read by
                    b.uploads[f"seats/{s}/agent_host/solution"] = Path(task.path) / "solution"   # its driver
            self._carry_job(h)
            self._fullsave_job(h)
            for s, d in plan.series_feed.items():        # persistent: the previous match's feed, in the seat's /app
                b.uploads[f"seats/{s}/fs/app/series"] = Path(d)      # prev/ and library/
            ck = self._ckpt_job(h)
            if ck:
                b.job["ckpt"] = ck
            self._stage(h)
            self._credentials(h)
            need_cpus = sum(st["cpus"] for st in b.steps) + CONTROLLER["cpus"]
            need_gpus = sum(int(st.get("gpus") or 0) for st in b.steps)
            b.job["job_gpus"] = need_gpus
            need_mem = sum(st["mem_mb"] for st in b.steps) + CONTROLLER["mem_mb"]
            from framework.run.runner import outer_bound_s  # noqa: PLC0415
            tlim = self._job_time(task, plan.wall_cap_s)
            if need_gpus:                                # job.json again: the steps without GPUs ask for none
                self.tr.write(f"{h.rdir}/job.json", json.dumps(b.job, indent=1, sort_keys=True), mode="644")
            h.jid = self.sched.submit(h.rdir, f"eo-{slug[:40]}", need_cpus, need_mem, tlim, gpus=need_gpus)
            events.add("job_submitted", job=h.jid, scheduler=self.site.scheduler, cpus=need_cpus,
                       memory=size_text(need_mem << 20), time_limit=fmt_time(tlim),
                       outer_bound=fmt_time(outer_bound_s(task, plan.wall_cap_s)))
            self.log(f"job {h.jid} submitted ({self.site.scheduler}, {need_cpus} cpus, {need_mem} MiB, "
                     f"{fmt_time(tlim)})")
            self._await_start(h)
            self._await_ready(h)
            self._carry_in_check(h)
            self._await_drivers(h)
            if getattr(h, "node_creds", None):
                self._credentials_check(h)
            self._probe(h)
            self._gpu_check(h)
            h.numeric = self._world_probe(h)
            return h
        except BaseException:
            self.release(h)
            raise

    def _images(self, h: ApptainerHandle) -> tuple[dict, dict]:
        """{key: SIF path} for the plan (world, seat, seat:<S>, driver) and the model seats' driver specs."""
        task, plan = h.plan.task, h.plan
        ref = (task.images or {}).get("official_runtime")
        if not ref:
            raise BackendError("the task names no official runtime image")
        w = self.store.ensure(ref)
        sifs = {"world": w["sif"]}
        h.images["sim"] = {"id": w["docker_id"], "repo_digests": w["repo_digests"], "ref": ref,
                           "sif": w["sif"], "sif_sha256": w["sif_sha256"]}
        from . import apptainer_plan as _ap  # noqa: PLC0415
        for own in _ap.own_images(task):                 # a sidecar's own image (the practice player's): its SIF too
            o = self.store.ensure(own)
            sifs[_ap.OWN_IMAGE + own] = o["sif"]
            h.images[f"{_ap.OWN_IMAGE}{own}"] = {"id": o["docker_id"], "repo_digests": o["repo_digests"], "ref": own,
                                                 "sif": o["sif"], "sif_sha256": o["sif_sha256"]}
        ctx, dockerfile = _seat_context(task)
        tag = f"eo-seat/{dk.slug(task.key, 40)}-{dk.slug(ctx.name, 12)}:{dk.tree_hash(ctx)}"   # ComposeBackend's tag
        dk.build_image(ctx, tag, dockerfile, log=self.log)
        s = self.store.ensure(tag)
        sifs["seat"] = s["sif"]
        seat_ident = {"id": s["docker_id"], "repo_digests": s["repo_digests"], "ref": tag, "sif": s["sif"],
                      "sif_sha256": s["sif_sha256"]}
        adapters = {}
        for seat, ev in plan.entries.items():
            svc = task.services[seat]
            if h.kinds[seat] != "adapter":
                sifs[f"seat:{seat}"] = s["sif"]
                h.images[svc] = seat_ident
                continue
            from . import apptainer_harness as ah  # noqa: PLC0415
            inst = ah.installed_image(task, ev, seat, tag, h.plan.run_dir, log=self.log)
            si = self.store.ensure(inst["tag"])
            sifs[f"seat:{seat}"] = si["sif"]
            h.images[svc] = {**seat_ident, "installed": {"id": si["docker_id"], "ref": inst["tag"], "sif": si["sif"],
                                                          "sif_sha256": si["sif_sha256"], **inst["record"]}}
            h.harness_info[seat] = inst["record"]
            if "driver" not in sifs:
                drv = self.store.ensure(ah.driver_image(log=self.log))
                sifs["driver"] = drv["sif"]
                h.images["driver"] = {"id": drv["docker_id"], "sif": drv["sif"], "sif_sha256": drv["sif_sha256"]}
            adapters[seat] = ah.driver_spec(task, ev, seat, plan)
        self._check_lock(h)
        return sifs, adapters

    def _check_lock(self, h: ApptainerHandle) -> None:
        from .compose import ComposeBackend  # noqa: PLC0415
        ComposeBackend._check_lock(self, h.plan, h)       # the same rule: the world's image is the locked one

    def _stage(self, h: ApptainerHandle) -> None:
        """The Run's directory on the submit side: the controller and entries, the generated files, the Task's
        directories the containers bind, the seats' writable directories, the world's env file (0600)."""
        b, plan = h.bundle, h.plan
        stage = plan.run_dir / "platform" / "apptainer" / "bundle"
        if stage.exists():
            shutil.rmtree(stage)
        (stage / "ctl").mkdir(parents=True)
        for f in NODE_FILES.iterdir():
            if f.is_file() and f.suffix in (".py", ".sh"):
                shutil.copy2(f, stage / "ctl" / f.name)
        from framework.ckpt import snap as ckpt_snap  # noqa: PLC0415  (the node's controller snapshots: stdlib only)
        shutil.copy2(ckpt_snap.__file__, stage / "ctl" / "ckpt_snap.py")
        from framework.ckpt import gpu as ckpt_gpu  # noqa: PLC0415  (the seats' GPU use, sampled next to them)
        shutil.copy2(ckpt_gpu.__file__, stage / "ctl" / "ckpt_gpu.py")
        from framework.run import fscapture  # noqa: PLC0415  (the seats' filesystem capture: stdlib only)
        shutil.copy2(fscapture.__file__, stage / "ctl" / "fscapture.py")
        for rel, text in b.files.items():
            p = stage / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        canon.write_json(stage / "job.json", b.job)
        dirs = ["status", "ctlq", "mgmt", "world_data"] + [f"logs/{n}" for n in b.containers] + \
            [f"vol/{v}" for v in b.job.get("vol_dirs") or []]
        for s in plan.entries:
            dirs += [f"gate/{s}", f"seats/{s}/fs/app/output", f"seats/{s}/fs/logs/agent",
                     f"seats/{s}/fs/var/log/ro_practice", f"seats/{s}/home", f"seats/{s}/driver",
                     f"seats/{s}/agent_host"]
        for d in dirs:
            (stage / d).mkdir(parents=True, exist_ok=True)
        if any(k == "adapter" for k in h.kinds.values()):
            for pkg in ("framework", "players"):          # the seat driver's code (the adapters, seat_env, ...)
                shutil.copytree(Path(base.__file__).resolve().parents[2] / pkg, stage / "repo" / pkg,
                                ignore=shutil.ignore_patterns("__pycache__", "tests", "*.pyc"))
        self.tr.mkdir(h.rdir)
        self.tr.put(stage, h.rdir, extra=("--exclude", "world.env"))
        for rel, local in b.uploads.items():
            self.tr.mkdir(f"{h.rdir}/{rel}")
            self.tr.put(local, f"{h.rdir}/{rel}")
        self.tr.write(f"{h.rdir}/world.env", b.world_env)
        h.events.add("staged", dir=h.rdir, files=len(b.files), uploads=sorted(b.uploads))

    def _ckpt_job(self, h: ApptainerHandle) -> dict | None:
        """job.json `ckpt`: what the node's controller snapshots read (ckpt_node.py): per seat its service, the seat
        paths and where they are on the node (/app and the seat user's home in the Run directory, /tmp in the node's
        scratch: apptainer's --workdir), the Entry's excluded and reinstallable paths, the image's identity."""
        cfg, b = h.plan.controllers, h.bundle
        if not cfg:
            return None
        from framework.ckpt import rules_for, team_path, team_volume  # noqa: PLC0415
        seats = {}
        for s in h.plan.entries:
            svc = h.plan.task.services[s]
            c = b.containers.get(svc)
            home = c.home[1] if c is not None and c.home else None
            rules = rules_for(cfg, (h.plan.snapshot_paths or {}).get(s), home or "/nonexistent-home")
            roots = [r for r in rules.roots if home or not r.startswith("/nonexistent-home")]
            mounts = [["/app", f"$R/seats/{s}/fs/app"], ["/tmp", f"$NT/work/{svc}/tmp"]]
            if home:
                mounts.insert(0, [home, f"$R/seats/{s}/home"])
            img = h.images.get(svc) or {}
            seats[s] = {"svc": svc, "home": home, "roots": roots, "mounts": mounts, "exclude": rules.exclude,
                        "skip": rules.skip,
                        "image": {k: img[k] for k in ("id", "ref", "sif_sha256") if img.get(k)} or None}
            tp = team_path(h.plan.task, s)
            vol = team_volume(getattr(c, "volumes", None), tp) if c is not None else None
            if vol:                                   # the seat's team workspace copy (its named volume's directory)
                seats[s]["team"] = [tp, f"$R/vol/{vol}"]
        from framework.ckpt import postmatch  # noqa: PLC0415
        pm = postmatch.settings(h.plan.task)          # the post-match step: keep snapshotting through its window, so
        after = float((pm or {}).get("window_s") or 0)   # the files a submission names are in the last snapshot
        return {"seats": seats, "weights_quota": cfg["weights_quota"], "poll_s": cfg["poll_s"],
                "small_max": cfg["small_max"], "markers": cfg.get("markers") or [], "stop_wait_s": 180,
                **({"after_end_s": after + 15.0} if after else {})}

    def _ckpt_collect(self, h: ApptainerHandle, run_dir: Path) -> None:
        """The node's controller snapshots into the Run directory (controllers/, never sealed) and their blobs into
        the shared store (merged: blobs are immutable, nothing is deleted)."""
        cfg = h.plan.controllers
        if not cfg or not (h.bundle and h.bundle.job.get("ckpt")):
            return
        try:
            self._ckpt_fetch(h.rdir, Path(run_dir), cfg["store"], list(h.plan.entries))
        except Exception as e:  # noqa: BLE001  (never fails the Run; the remote directory is kept for `eo collect`)
            self.log(f"controller snapshots: collect failed: {type(e).__name__}: {e}")
            h.failed.append({"kind": "ckpt", "what": "controllers", "remote": f"{h.rdir}/ckpt",
                             "store": str(cfg["store"]), "seats": list(h.plan.entries),
                             "error": f"{type(e).__name__}: {e}"[-300:]})

    def _ckpt_fetch(self, rdir: str, run_dir: Path, store, seats: list) -> None:
        if self.tr.exists(f"{rdir}/ckpt/store"):
            self.tr.get(f"{rdir}/ckpt/store", Path(store), delete=False, extra=("--ignore-existing",))
        for s in seats:
            if self.tr.exists(f"{rdir}/ckpt/{s}"):
                self.tr.get(f"{rdir}/ckpt/{s}", run_dir / "controllers" / s)
        b = self.tr.read(f"{rdir}/status/ckpt.log")
        if b:
            (run_dir / "controllers" / "node.log").write_bytes(b[-200000:])
        from framework.ckpt import link  # noqa: PLC0415
        link.finalize(run_dir, store, seats=list(seats))

    # ------------------------------------------------------------------ persistent carry (framework/run/carry.py)
    def _seat_paths(self, h: ApptainerHandle, s: str) -> tuple[str | None, list, list, list, list]:
        """(the seat user's home, include, exclude, skip, mounts [[seat path, node path]]) of a seat's snapshot."""
        from .apptainer_plan import SEAT_WRITABLE  # noqa: PLC0415
        svc = h.plan.task.services[s]
        c = h.bundle.containers.get(svc)
        home = c.home[1] if c is not None and c.home else None
        sp = (h.plan.snapshot_paths or {}).get(s) or {"include": ["/app/output", "$HOME"], "exclude": []}
        hm = home or "/nonexistent-home"
        inc = [p for p in entmod.expand_home(sp.get("include") or [], hm) if home or not p.startswith(hm)]
        mounts = [[p, f"$R/seats/{s}/fs{p}"] for p in SEAT_WRITABLE] + [["/tmp", f"$NT/work/{svc}/tmp"]]
        if home:
            mounts.append([home, f"$R/seats/{s}/home"])
        return (home, inc, entmod.expand_home(sp.get("exclude") or [], hm),
                entmod.expand_home(sp.get("skip") or [], hm), mounts)

    def _carry_job(self, h: ApptainerHandle) -> None:
        """job.json `carry` (persistent): each seat's roots, where they are on the node, its carry-in tar (uploaded
        with the bundle; the node unpacks it before any step starts: carry_node.py) and whether to pack a
        carry-out once the seats are reclaimed."""
        plan, b = h.plan, h.bundle
        if not plan.carry_out and not plan.carry_in:
            return
        spec = {}
        for s in plan.entries:
            home, inc, exc, skip, mounts = self._seat_paths(h, s)
            h.homes[s] = home
            spec[s] = {"include": inc, "exclude": exc, "skip": skip, "mounts": mounts}
            cin = plan.carry_in.get(s)
            if cin:
                tar = Path(cin["tar"])
                b.uploads[f"carry_in/{s}"] = tar
                spec[s]["in_tar"] = f"carry_in/{s}/{tar.name}"
        b.job["carry"] = spec
        b.job["carry_out"] = bool(plan.carry_out)

    def _fullsave_job(self, h: ApptainerHandle) -> None:
        """job.json `fullsave` (11-05, framework/run/fullsave.py): per seat the capture spec and where each of its
        roots is on the node (fs_capture), and where its practice service's journal is (practice_log); the controller
        writes them under RUN_DIR/fullsave/ once the seats are stopped (jobctl.py fullsave)."""
        from framework.run import fullsave  # noqa: PLC0415
        plan, b = h.plan, h.bundle
        save = plan.save or {}
        if not (save.get("fs_capture") or save.get("practice_log")):
            return
        seats = {}
        for s in plan.entries:
            home, _inc, _exc, _skip, mounts = self._seat_paths(h, s)
            row = {}
            if save.get("fs_capture"):
                spec = fullsave.seat_spec(plan, s, home)
                roots = []
                for r in spec["roots"]:
                    m = max((m for m in mounts if r == m[0].rstrip("/") or r.startswith(m[0].rstrip("/") + "/")),
                            key=lambda m: len(m[0]), default=None)
                    if m is not None:
                        roots.append([r, m[1] + r[len(m[0].rstrip("/")):]])
                row.update(spec=spec, roots=roots)
            if save.get("practice_log"):
                pr = next((c.name for c in b.containers.values() if c.role != "world" and c.seat == s
                           and c.name.split("_")[0] == "practice" and "player" not in c.name), None)
                if pr:
                    row["practice"] = f"$NT/work/{pr}{fullsave.PRACTICE_JOURNAL}"
            seats[s] = row
        b.job["fullsave"] = {"seats": seats, "wait_s": 3600}

    def _fullsave_collect(self, h: ApptainerHandle, run_dir: Path, crashes) -> None:
        """The controller's fullsave output: each seat's capture into seats/<S>/fs_capture/, the practice journals
        into world/practice_<S>.jsonl. The seats are reclaimed first (a void or aborted Run too), then the step is
        awaited (status/fullsave.json, or the job's end)."""
        if not (h.bundle and (h.bundle.job.get("fullsave") or {}).get("seats")) or not h.jid:
            return
        try:
            if not h.reclaimed:
                self._reclaim(h)
            base_poll(lambda: self.tr.exists(f"{h.rdir}/status/fullsave.json") or
                      self.tr.exists(f"{h.rdir}/status/done.json") or self.sched.state(h.jid) == "DONE", 3600)
        except Exception as e:  # noqa: BLE001
            h.events.add("fullsave_wait_failed", error=f"{type(e).__name__}: {e}"[:300])
        for s in h.plan.entries:
            if self.tr.exists(f"{h.rdir}/fullsave/fs/{s}/manifest.json"):
                try:
                    self._copy(h, run_dir, crashes, f"fs_capture.{s}", f"{h.rdir}/fullsave/fs/{s}",
                               f"seats/{s}/fs_capture", seat=s)
                except SiteError:
                    pass
        if self.tr.exists(f"{h.rdir}/fullsave/practice"):
            tmp = run_dir / "platform" / "apptainer" / "practice_in"
            try:
                self._copy(h, run_dir, crashes, "practice", f"{h.rdir}/fullsave/practice",
                           "platform/apptainer/practice_in")
                (run_dir / "world").mkdir(parents=True, exist_ok=True)
                for f in sorted(tmp.glob("practice_*.jsonl")):
                    os.replace(f, run_dir / "world" / f.name)
                shutil.rmtree(tmp, ignore_errors=True)
            except SiteError:
                pass

    def _carry_in_check(self, h: ApptainerHandle) -> None:
        """The node unpacked each carry-in before the seats started: its loaded state's digest must be the snapshot's
        (as ComposeBackend checks after loading; a mismatch is the Run's provisioning failure)."""
        if not h.plan.carry_in:
            return
        got = self.tr.read_json(f"{h.rdir}/status/carry_in.json") or {}
        for s, c in h.plan.carry_in.items():
            r = got.get(s) or {}
            home, inc, exc, skip, _m = self._seat_paths(h, s)
            canon.write_json(h.plan.run_dir / "carry" / f"{s}.in.json",
                             {"expected": c["digest"], "loaded": r.get("digest"), "include": inc,
                              "roots": r.get("roots"), "exclude": exc, "skip": skip,
                              **({"unmapped": r["unmapped"]} if r.get("unmapped") else {}),
                              **({"error": r["error"]} if r.get("error") else {})})
            h.events.add("carry_in_loaded", seat=s, digest=r.get("digest"), expected=c["digest"])
            if r.get("digest") != c["digest"]:
                raise BackendError(f"seat {s}: the loaded state {r.get('digest') or r.get('error')} is not the "
                                   f"carry-in snapshot {c['digest']}")

    def _carry_out(self, h: ApptainerHandle, run_dir: Path) -> dict:
        """The carry-out snapshots: the node packs each reclaimed seat's roots (carry_node.pack), this side builds
        and stores the snapshot from those streams exactly as the docker backends do (base.snapshot_streams).
        A seat whose carry-out could not be collected (the node packed none, the copy failed even after the
        transport's retries) is recorded in h.carry_failed and h.failed: the remote run directory is then kept and
        `eo collect RUN` takes the snapshot later (retry_collect); the line never goes on without it."""
        if not h.plan.carry_out or not h.jid:
            return {}
        rows = {}
        for s in h.plan.entries:
            home, inc, exc, skip, _m = self._seat_paths(h, s)
            rows[s] = {"kind": "carry_out", "what": f"carry_out.{s}", "seat": s, "remote": f"{h.rdir}/carry_out/{s}",
                       "include": inc, "exclude": exc, "skip": skip, "home": home or "",
                       "declared": list((h.plan.snapshot_paths.get(s) or {}).get("exclude") or []),
                       "cap": h.plan.snapshot_cap, "store": str(h.plan.snapshot_store.root)}

        def failed(s, e):
            why = f"{type(e).__name__}: {e}"[-300:]
            h.carry_failed[s] = why
            h.failed.append({**rows[s], "error": why})
            self.log(f"seat {s}: carry-out not collected: {why}")
        try:
            if not h.reclaimed:
                self._reclaim(h)
        except Exception as e:  # noqa: BLE001
            for s in h.plan.entries:
                failed(s, e)
            return {}
        out = {}
        for s in h.plan.entries:
            try:
                ok = base_poll(lambda: self.tr.exists(f"{h.rdir}/carry_out/{s}/roots.json") or
                               self.tr.exists(f"{h.rdir}/status/done.json"), 900)
                if not ok or not self.tr.exists(f"{h.rdir}/carry_out/{s}/roots.json"):
                    raise BackendError(f"seat {s}: the node packed no carry-out")
                out[s] = self._carry_seat(h.plan, h.events, rows[s], Path(run_dir))
            except Exception as e:  # noqa: BLE001
                failed(s, e)
        return out

    def _carry_seat(self, plan, events: EventLog, row: dict, run_dir: Path) -> dict:
        """One seat's packed carry-out (row: a _carry_out row) copied here and stored as its snapshot."""
        s = row["seat"]
        raw = run_dir / "carry" / f"{s}.raw"
        try:
            self.tr.get(row["remote"], raw)
            roots = json.loads((raw / "roots.json").read_text())
            files = [open(raw / name, "rb") for _r, name in roots]
            try:
                return base.snapshot_streams(plan, events, s, [(r, f) for (r, _n), f in zip(roots, files)],
                                             row["include"], row["exclude"], row["home"], run_dir, skip=row["skip"])
            finally:
                for f in files:
                    f.close()
        finally:
            shutil.rmtree(raw, ignore_errors=True)

    def _credentials(self, h: ApptainerHandle) -> None:
        """Each model seat's declared credentials for its metering proxy alone (RO_SEAT_ENV_<VAR>_<seat> in the
        world's env, core/launch.py). A `remote:PATH` file (kept on the site) is read on the node by the job
        controller (credentials.json: names and paths only). A local file goes through a pipe: `bash` sources it and
        prints the one variable into ssh's stdin, appended to the world's 0600 env file, which the controller moves
        to the node's disk before anything starts; this process never holds a value. Recorded: names and paths."""
        plan = h.plan
        node = []
        for s, ev in plan.entries.items():
            if h.kinds[s] != "adapter":
                continue
            rows = ms.credential_sources(s, ev, self.env_file or plan.options.get("env_file"), self.credentials)
            h.cred_sources[s] = rows
            for c in rows:
                to = f"RO_SEAT_ENV_{c['var']}_{s}"
                if c["file"].startswith("remote:"):
                    node.append({"seat": s, "var": c["var"], "to": to, "file": c["file"].split(":", 1)[1],
                                 "from": c["from"], "key": c["to"]})
                    continue
                emit = (f"set -a; . {shlex.quote(c['file'])} >/dev/null 2>&1 </dev/null; "
                        f"v=$(printenv -- {shlex.quote(c['from'])}); "
                        f"[ -n \"$v\" ] && printf \"%s='%s'\\n\" {shlex.quote(to)} \"$v\"; true")
                self.tr.pipe_in(["bash", "-c", emit], f"umask 077; cat >> {shlex.quote(h.rdir)}/world.env",
                                timeout=120)
                got = self.tr.run(f"grep -c '^{to}=' {shlex.quote(h.rdir)}/world.env").stdout.decode().strip()
                h.cred_found[c["to"]] = got not in ("", "0")
        h.node_creds = node
        if node:
            self.tr.write(f"{h.rdir}/credentials.json", json.dumps(node, sort_keys=True))
        self._credentials_check(h, final=not node)

    def _credentials_check(self, h: ApptainerHandle, final: bool = True) -> None:
        """After the node read the remote ones (its `credential` events): every variable each model seat's gateway reads
        (model_seats.required_credentials) has a non-empty value, else BackendError naming the seat and the variable."""
        for e in h.events.of("job.credential"):
            key = next((c["key"] for c in getattr(h, "node_creds", []) if c["seat"] == e.get("seat")
                        and c["var"] == e.get("var")), None)
            if key:
                h.cred_found[key] = bool(e.get("found"))
        canon.write_json(h.plan.run_dir / "platform" / "credentials.json",
                         ms.credentials_record(h.cred_sources, h.cred_found))
        if not final:
            return
        ms.check_found(h.cred_sources, h.cred_found, {s: h.plan.entries[s] for s in h.cred_sources})

    def _await_start(self, h: ApptainerHandle) -> None:
        wait_s = float(self.site.slurm.get("queue_wait_s") or 21600) if self.site.scheduler == "slurm" else 300
        t_end, last, seen = time.time() + wait_s, 0.0, 0.0
        while True:
            stop.check()
            try:
                st = self.sched.state(h.jid, fail_unknown=True)
            except SiteError:                      # unknown for too long: the job's own output file decides first
                if self.site.scheduler == "slurm" and self.tr.exists(f"{h.rdir}/status/job.out"):
                    st = "RUNNING"
                else:
                    raise
            if st in ("PENDING", "UNKNOWN") and self.site.scheduler == "slurm" and time.time() - seen >= 60:
                seen = time.time()                 # the scheduler cache is minutes old (or unreadable): the job's own
                if self.tr.exists(f"{h.rdir}/status/job.out"):      # output file (Slurm creates it at start) says
                    st = "RUNNING"                                  # it runs
            if st == "RUNNING":
                h.events.add("job_start", job=h.jid)
                return
            if st == "DONE":
                raise BackendError(f"job {h.jid} ended before it ran ({self._tail(h, 'status/job.out')})")
            if time.time() > t_end:
                if self.site.scheduler == "slurm" and self.tr.exists(f"{h.rdir}/status/job.out"):
                    st = "RUNNING"                 # it started after the last look: the deadline does not stand
                    h.events.add("job_start", job=h.jid)
                    return
                raise BackendError(f"job {h.jid} did not start within {wait_s:g} s (queue)")
            if time.time() - last > 600:
                self.log(f"job {h.jid}: {st}")
                h.events.add("job_queued", job=h.jid, state=st)
                last = time.time()
            time.sleep(10)

    def _poll(self, h: ApptainerHandle, force: bool = False, strict: bool = False, retries: int = 4) -> dict:
        """The controller's summary and its new events (one round trip), every event into the Run's EventLog (one
        poll at a time: the Runner's integrity monitor polls from its own thread). When the submit side cannot be
        reached the last summary stands (`strict`: TransportFault instead); the outage is the platform's own event
        (platform_link_lost / platform_link_restored), never the world's."""
        with h.poll_lock:
            return self._poll_locked(h, force, strict, retries)

    def _poll_locked(self, h: ApptainerHandle, force: bool = False, strict: bool = False, retries: int = 4) -> dict:
        if not force and time.time() - h.summary_at < 1.0:
            return h.summary
        sep = "\n@@EO-EVENTS@@\n"
        q = shlex.quote(h.rdir)
        try:
            r = self.tr.run(f"cat {q}/status/summary.json 2>/dev/null; printf '{sep.strip()}\\n'; "
                            f"tail -c +{h.ev_offset + 1} {q}/status/events.jsonl 2>/dev/null", timeout=120,
                            retries=retries)
            text = (r.stdout or b"").decode(errors="replace")
            err = None if sep.strip() + "\n" in text else \
                f"rc {r.returncode}: {(r.stderr or b'').decode(errors='replace').strip()[-300:]}"
        except SiteError as e:                     # the command timed out over ssh
            text, err = "", str(e)[-300:]
        if err is not None:                        # the shell never ran: no reading, nothing about the job
            self._link_down(h, err)
            if strict:
                raise TransportFault(err)
            return h.summary
        self._link_up(h)
        head, _, evs = text.partition(sep.strip() + "\n")
        try:
            h.summary = json.loads(head) if head.strip() else h.summary
        except ValueError:
            pass
        h.summary_at = time.time()
        whole = evs[:evs.rfind("\n") + 1]
        h.ev_offset += len(whole.encode())
        for line in whole.splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            self._event(h, e)
        return h.summary

    def _event(self, h: ApptainerHandle, e: dict) -> None:
        """A controller event as a platform event: a step's exit is the exit of each of its containers."""
        kind, t = e.pop("ev", None), e.pop("t", None)
        if kind == "step_exit":
            st = next((x for x in (h.bundle.steps if h.bundle else []) if x["name"] == e.get("step")), {})
            for m in st.get("members") or [e.get("step")]:
                kw = {"service": m, "code": e.get("code"), "step": e.get("step")}
                if e.get("by"):
                    kw["by"] = e["by"]
                h.events.add("oom_kill" if e.get("oom") else "container_exit", at=t, **kw)
        elif kind == "step_start":
            st = next((x for x in (h.bundle.steps if h.bundle else []) if x["name"] == e.get("step")), {})
            for m in st.get("members") or [e.get("step")]:
                h.events.add("container_start", at=t, service=m, step=e.get("step"))
        elif kind == "seat_reclaimed":
            h.events.add("seat_reclaimed", at=t, seat=e.get("seat"))
        elif kind:
            h.events.add(f"job.{kind}", at=t, **e)

    def _await_ready(self, h: ApptainerHandle) -> None:
        t_end = time.time() + float(os.environ.get("EO_APPTAINER_READY_S") or 1800)
        while True:
            stop.check()
            sm = self._poll(h, force=True)
            if sm.get("seats_ready") and all(sm["seats_ready"].get(s) for s in h.plan.entries):
                h.events.add("ready", seats=sorted(h.plan.entries))
                return
            dead = [n for n, v in (sm.get("steps") or {}).items() if v.get("ended")]
            if dead:
                raise BackendError(f"step(s) {', '.join(dead)} ended before the seats were ready: "
                                   + "; ".join(self._tail(h, f"status/step_{n}.log", 300) for n in dead))
            if self.sched.state(h.jid, fail_unknown=True) == "DONE" or self.tr.exists(f"{h.rdir}/status/done.json"):
                raise BackendError(f"job {h.jid} ended during provisioning: {self._tail(h, 'status/job.out')} "
                                   f"{self._tail(h, 'status/events.jsonl', 600)}")
            if time.time() > t_end:
                raise BackendError("the seats were not ready within the provisioning window")
            time.sleep(POLL_S)

    def _await_drivers(self, h: ApptainerHandle) -> None:
        """Every model seat's driver has run its adapter's setup() through the exec channel (the harness found
        installed; as ComposeBackend awaits the install before the start): harness_install events; a failed setup
        is the Run's provisioning failure."""
        seats = [s for s, k in h.kinds.items() if k == "adapter"]
        if not seats:
            return
        t_end = time.time() + ms.setup_timeout_s() + 300
        done: dict = {}
        while len(done) < len(seats):
            stop.check()
            for s in seats:
                if s not in done:
                    st = self.tr.read_json(f"{h.rdir}/seats/{s}/driver/setup.json")
                    if isinstance(st, dict) and "ok" in st:
                        done[s] = st
            if len(done) < len(seats):
                steps = (self._poll(h, force=True).get("steps") or {})
                gone = [s for s in seats if s not in done and (steps.get(f"driver_{s}") or {}).get("ended")]
                if gone:
                    raise BackendError(f"harness install failed: the seat driver of {', '.join(gone)} ended without "
                                       f"its setup record ({self._tail(h, f'status/step_driver_{gone[0]}.log', 300)})")
                if time.time() > t_end:
                    raise BackendError(f"harness install failed: no setup record from {sorted(set(seats) - set(done))}")
                time.sleep(POLL_S)
        bad = []
        for s, st in done.items():
            agent = st.get("agent") or {}
            h.events.add("harness_install", at=ids.epoch_of(st.get("finished_at")), seat=s,
                         started=st.get("started_at"), finished=st.get("finished_at"), harness=agent.get("name"),
                         version=agent.get("version"), ok=bool(st.get("ok")))
            if not st.get("ok"):
                err = st.get("error") or {}
                bad.append(f"seat {s}: {err.get('type')}: {str(err.get('message'))[-300:]}")
        if bad:
            raise BackendError("harness install failed (the harness should already be in the seat's image): "
                               + "; ".join(bad))

    def _tail(self, h: ApptainerHandle, rel: str, n: int = 400) -> str:
        b = self.tr.read(f"{h.rdir}/{rel}") or b""
        return b.decode(errors="replace")[-n:].replace("\n", " | ")

    def _probe(self, h: ApptainerHandle) -> dict:
        """Each seat's isolation probe (run by its entry before anything of the entrant): the world answers, no other
        seat's service resolves, no other seat's gateway answers, no internet, no DNS."""
        res = {}
        for s in h.plan.entries:
            svc = h.plan.task.services[s]
            r = self.tr.read_json(f"{h.rdir}/logs/{svc}/probe.json") or {"error": "no probe result"}
            r["ok"] = (r.get("world") is True and r.get("internet") is False and r.get("dns") is not True
                       and not any((r.get("resolve_others") or {}).values())
                       and not any((r.get("other_ports") or {}).values()))
            res[s] = r
        canon.write_json(h.plan.run_dir / "platform" / "isolation.json", res)
        h.events.add("isolation_probe", ok=all(v.get("ok") for v in res.values()))
        if not all(v.get("ok") for v in res.values()):
            raise BackendError(f"isolation probe failed: {json.dumps(res)[:600]}")
        return res

    def _gpu_check(self, h: ApptainerHandle) -> dict:
        """Each GPU seat's probe (gpu_probe.py, run by its entry before anything of the entrant): nvidia-smi works
        inside its image and shows its GPU(s), the driver is new enough for the seat images' CUDA stacks, the GPU
        stack's caches are writable, PyTorch (when the image has it) runs a CUDA operation, and the seat can compute
        on no more devices than it was given (`usable`: the GPUs / MIG instances a CUDA context and an allocation
        succeeded on, whatever CUDA_VISIBLE_DEVICES was set to: another seat's GPU in reach is unfair). Any of these
        failing is the platform's: the Run's provisioning failed (BackendError). The isolation check applies to a
        step with a reserved device (the pool ledger's or the scheduler's); a local step without one is recorded."""
        out, bad = {}, []
        iso = self.site.gpu_isolation()
        for st in h.bundle.steps:
            if st["kind"] != "seat" or not st.get("gpus"):
                continue
            s, svc = st["seat"], h.plan.task.services[st["seat"]]
            r = self.tr.read_json(f"{h.rdir}/logs/{svc}/gpu_probe.json") or {"error": "no gpu probe result"}
            why = []
            if not (r.get("nvidia_smi") or {}).get("ok"):
                why.append("nvidia-smi does not work inside the seat image")
            if len(r.get("devices") or []) < st["gpus"]:
                why.append(f"{len(r.get('devices') or [])} GPU(s) visible, {st['gpus']} reserved")
            if r.get("driver") and _major(r["driver"]) < self.site.min_driver():
                why.append(f"driver {r['driver']} < {self.site.min_driver()}")
            use = r.get("usable")
            if use is not None and len(use) > st["gpus"] and (st.get("gpu_devices") or self.site.scheduler == "slurm"):
                why.append(f"the seat can use {len(use)} GPU device(s), {st['gpus']} reserved "
                           f"({st.get('gpu_devices') or 'scheduler'}): {', '.join(use)} ([gpu] isolation {iso})")
            r["isolation"] = {"mode": iso, "reserved": st.get("gpu_devices") or None, "usable": use}
            if (r.get("writable") or {}).get("WARP_CACHE_PATH") is False:
                why.append("WARP_CACHE_PATH not writable")
            cuda = [t for t in r.get("torch") or [] if t.get("cuda_build")]
            if cuda and not any(t.get("ok") for t in cuda):
                why.append("no CUDA build of PyTorch in the image can run a CUDA operation: " + "; ".join(
                    f"{t.get('python')}: {t.get('error') or ('available' if t.get('available') else 'no GPU')}"
                    for t in cuda))
            r["ok"] = not why
            r["problems"] = why
            out[s] = r
            if why:
                bad.append(f"seat {s}: " + "; ".join(why))
        if out:
            canon.write_json(h.plan.run_dir / "platform" / "gpu.json", out)
            h.events.add("gpu_probe", ok=not bad, isolation=iso, seats={s: {"driver": v.get("driver"), "devices": [
                d.get("name") for d in v.get("devices") or []], "usable": v.get("usable"),
                "reserved": (v.get("isolation") or {}).get("reserved"), "torch": [
                    (t.get("python"), t.get("ok")) for t in v.get("torch") or [] if t.get("cuda_build")]}
                for s, v in out.items()})
        if bad:
            raise BackendError("GPU check failed: " + " | ".join(bad))
        return out

    def _world_probe(self, h: ApptainerHandle) -> dict:
        from framework.run import fingerprint  # noqa: PLC0415
        r = self.world_exec(h, "python3 -c " + shlex.quote(fingerprint.WORLD_PROBE), record=False)
        try:
            out = json.loads((r.stdout or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            out = {"error": (r.stderr or r.stdout or "")[-300:]}
        canon.write_json(h.plan.run_dir / "platform" / "world_runtime.json", out)
        return out

    # ------------------------------------------------------------------ management
    def _mgmt(self, h: ApptainerHandle, cmd: dict) -> str:
        h.mgmt_seq += 1
        name = f"cmd-{int(time.time() * 1000):013d}-{h.mgmt_seq:04d}.json"
        self.tr.write(f"{h.rdir}/mgmt/{name}", json.dumps(cmd), mode="600")
        return name

    def _ctl(self, h: ApptainerHandle, cmd: str) -> None:
        h.mgmt_seq += 1
        self.tr.write(f"{h.rdir}/ctlq/{int(time.time() * 1000):013d}-{h.mgmt_seq:04d}", cmd + "\n")

    def world_exec(self, h: ApptainerHandle, cmd: str, user: str = "root", record: bool = True, timeout: float = 180):
        """A command in the world container (the management side), through its management directory."""
        import subprocess  # noqa: PLC0415
        rid = f"{int(time.time() * 1000)}-{h.mgmt_seq + 1}"
        self._mgmt(h, {"op": "exec", "cmd": cmd, "id": rid, "timeout": timeout})
        out = base_poll(lambda: self.tr.read_json(f"{h.rdir}/mgmt/out-{rid}.json"), timeout + 30)
        if record:
            h.events.add("management", cmd=cmd[:120], code=(out or {}).get("code"))
        return subprocess.CompletedProcess(cmd, (out or {}).get("code", 1), (out or {}).get("stdout", ""),
                                           (out or {}).get("stderr", "no answer from the world"))

    def abort(self, h: ApptainerHandle, reason: str = "platform_fault", where: str = "") -> dict:
        self._mgmt(h, {"op": "abort", "reason": reason, "where": where or "platform", "at": ids.utc_now(),
                       "by": "runner"})
        h.events.add("management", cmd=f"abort {reason}")
        return {"abort": reason, "where": where}

    def force_end(self, h: ApptainerHandle, why: str = "") -> dict:
        self._ctl(h, "kill_world")
        h.events.add("world_stopped", service="sim", by="runner", why=why)
        return {"stopped": "world"}

    def inject(self, h: ApptainerHandle, fault: str) -> dict:
        """kill_world: the world's step killed; stall_world:<s>: the world's step stopped for s seconds (SIGSTOP /
        SIGCONT to every process of the step), then it goes on."""
        if fault != "kill_world" and not fault.startswith("stall_world"):
            raise NotImplementedError(fault)
        self._ctl(h, fault)
        h.events.add("fault_injected", fault=fault, service="sim")
        return {"queued": fault}

    def world_final(self, h: ApptainerHandle) -> dict | None:
        return (self._poll(h, force=True) or {}).get("final")

    def live_metrics(self, h: ApptainerHandle) -> dict:
        """base.Backend.live_metrics from the job controller's summary: the world's final.json and the controller's
        own judgment of the Host's beat (jobctl.Beat, on the node's clock: `heartbeat.node`, with the summary's time
        `t` so the monitor also sees a controller that stopped writing). TransportFault when the submit side cannot
        be reached (one quick retry: the monitor backs off on its own)."""
        from .base import GatewayTail, heartbeat_of, integrity_of, model_seats  # noqa: PLC0415
        sm = self._poll(h, strict=True, retries=1) or {}
        final = sm.get("final")
        out = integrity_of(final)
        hb = heartbeat_of(final)
        if hb and isinstance(sm.get("heartbeat"), dict):
            hb["node"] = {**sm["heartbeat"], "t": sm.get("t")}
        if (final or {}).get("phase") == "over":
            return {**out, "over": True, **({"heartbeat": hb} if hb else {})}
        if hb:
            out["heartbeat"] = hb
        if h.tail is None:
            h.tail = GatewayTail(model_seats(h.plan), lambda s, off: (self.tr.read(
                f"{h.rdir}/world_data/think_calls_{s}.jsonl", off, retries=1) or b"").decode(errors="replace"))
        try:
            access = h.tail.access()
        except SiteError as e:                     # the gateway logs could not be read: the next poll reads them
            self._link_down(h, str(e)[-300:])
            raise TransportFault(str(e)[-300:]) from e
        if access:
            out["model_access"] = access
        return out

    def _link_down(self, h: ApptainerHandle, err: str) -> None:
        now = time.time()
        h.link_fails += 1
        if h.link_down_since is None:
            h.link_down_since, h.link_warned = now, False
            h.events.add("platform_link_lost", where="transport", error=err)
            self.log(f"job {h.jid}: the submit side is unreachable ({err[-160:]}); the match goes on, retrying")
        elif not h.link_warned and now - h.link_down_since >= LINK_WARN_S:
            h.link_warned = True
            h.events.add("platform_link_long", where="transport", down_s=round(now - h.link_down_since, 1),
                         failures=h.link_fails, error=err)
            self.log(f"job {h.jid}: the submit side unreachable for {now - h.link_down_since:.0f} s; the match "
                     "goes on, retrying")

    def _link_up(self, h: ApptainerHandle) -> None:
        if h.link_down_since is None:
            h.link_fails = 0
            return
        down = time.time() - h.link_down_since
        h.events.add("platform_link_restored", where="transport", down_s=round(down, 1), failures=h.link_fails)
        self.log(f"job {h.jid}: the submit side reachable again after {down:.0f} s ({h.link_fails} failed reads)")
        h.link_down_since, h.link_fails, h.link_warned = None, 0, False

    def _await_link(self, h: ApptainerHandle) -> None:
        """After the match: wait (up to LINK_PATIENCE_S) for an unreachable submit side before the steps that must
        write or copy there (the reclaim, the collection); a match that ended well is not lost to an outage."""
        if not self.tr.await_link(LINK_PATIENCE_S, log=self.log):
            self.log(f"job {h.jid}: the submit side still unreachable after {LINK_PATIENCE_S:g} s")

    # ------------------------------------------------------------------ start, events, wait
    def start(self, h: ApptainerHandle) -> None:
        for s, ev in h.plan.entries.items():
            self.tr.write(f"{h.rdir}/gate/{s}/go", ids.utc_now() + "\n", mode="644")
            k = h.kinds[s]
            h.events.add("harness_start", seat=s, harness=ms.import_path(ev) if k == "adapter" else
                         ("none" if k == "nop" else k))
            if k == "nop":
                h.harness_done[s] = True
        h.started = time.time()

    def events(self, h: ApptainerHandle) -> list[dict]:
        return list(h.events.rows)

    def _poll_harness(self, h: ApptainerHandle) -> None:
        sm = self._poll(h)
        for s, x in (sm.get("harness") or {}).items():
            if not x or h.harness_done.get(s):
                continue
            h.harness_done[s] = True
            h.events.add("harness_exit", at=x.get("at"), seat=s, code=x.get("code"),
                         **({"exception": x["exception"]} if x.get("exception") else {}))
            self._session_event(h, s, x.get("code"))

    def _session_event(self, h: ApptainerHandle, seat: str, code) -> None:
        try:
            rt = canon.read_json(Path(h.plan.task.path) / "environment" / "sim" / "taskspec.json", {}) or {}
            if tuple(int(x) for x in str(rt.get("core") or "0").split(".")[:2]) < (0, 4):
                return
            self._mgmt(h, {"op": "session_event", "line": {"seat": seat, "event": "harness_exit", "code": code,
                                                          "at": ids.utc_now()}})
        except Exception:  # noqa: BLE001
            pass

    def wait(self, h: ApptainerHandle, deadline: float) -> dict:
        t0 = None
        while True:
            stop.check()
            sm = self._poll(h, force=True)
            self._poll_harness(h)
            fin = sm.get("final") or {}
            if not h.seen_start and (fin.get("t0") or {}).get("epoch"):
                h.seen_start = True
                h.events.add("match_start")
            t0 = t0 or (fin.get("t0") or {}).get("epoch")
            if fin.get("graded_ready") and fin.get("reason"):
                h.ended = {"ended": "world", "reason": fin.get("reason")}
                h.events.add("match_end", reason=fin.get("reason"))
                break
            world = (sm.get("steps") or {}).get("world") or {}
            if world.get("ended") or sm.get("stopping") or self.sched.state(h.jid) == "DONE":
                h.ended = {"ended": "world_exited", "reason": None}
                h.events.add("match_end", reason="world_exited")
                break
            ext = giveback_extension_s(fin)          # core 0.5.34: the preparation give-back moved the Host's cap
            cap = float(t0) + h.plan.wall_cap_s + ext + WALL_CAP_MARGIN_S if t0 else deadline
            if time.time() > min(cap, deadline):
                h.events.add("wall_cap", wall_cap_s=h.plan.wall_cap_s, t0=t0, fallback=True,
                             **({"giveback_s": ext} if ext else {}))
                self.abort(h, reason="wall_cap_exceeded", where="runner")
                t = time.time()
                while time.time() - t < 900:
                    fin = (self._poll(h, force=True).get("final") or {})
                    if fin.get("graded_ready") or ((h.summary.get("steps") or {}).get("world") or {}).get("ended"):
                        break
                    time.sleep(POLL_S)
                h.ended = {"ended": "wall_cap", "reason": fin.get("reason")}
                h.events.add("match_end", reason="wall_cap")
                break
            time.sleep(POLL_S)
        t_end = time.time() + max(0.0, h.plan.grace_s)
        while time.time() < t_end:
            self._poll_harness(h)
            stop.pause(min(POLL_S, max(0.0, t_end - time.time())))
        self._poll_harness(h)
        self._reclaim(h)
        # a persistent Run: the world goes on drawing the match's whole broadcast video (its own CPUs; the seats are
        # reclaimed already); the Run is collected, and the line's next match prepared, only once it is ready
        # (base.await_series_video)
        from .base import await_series_video  # noqa: PLC0415

        def world_alive():
            sm = self._poll(h, force=True)
            return not (((sm.get("steps") or {}).get("world") or {}).get("ended") or sm.get("stopping"))
        await_series_video(h.plan, h.events, lambda: self._poll(h, force=True).get("final") or {}, world_alive,
                           lambda: None, pause=stop.pause)
        return dict(h.ended or {})

    def _note_reclaims(self, h: ApptainerHandle) -> None:
        started = {e.get("seat") for e in h.events.of("harness_start")}
        for s in h.plan.entries:
            if s in started and not h.harness_done.get(s) and \
                    not any(e.get("seat") == s for e in h.events.of("harness_reclaimed")):
                h.events.add("harness_reclaimed", seat=s, why=f"match over + grace {h.plan.grace_s:g} s",
                             during_match=False, by="backend")

    def _reclaim(self, h: ApptainerHandle) -> None:
        """Match end + grace: every seat's steps (its pool, its sidecars, its driver) stopped by the controller."""
        if h.reclaimed or not h.jid:
            return
        self._await_link(h)
        self._note_reclaims(h)
        h.events.tearing_down()
        self._ctl(h, "reclaim")
        names = [st["name"] for st in h.bundle.steps if st["kind"] != "world"]

        def gone():
            sm = self._poll(h, force=True)
            steps = sm.get("steps") or {}
            return all(not (steps.get(n) or {}).get("alive") for n in names) or sm.get("stopping")
        base_poll(gone, 180)
        if not any(e.get("ev") == "seat_reclaimed" for e in h.events.rows):
            for s in h.plan.entries:
                h.events.add("seat_reclaimed", seat=s)
        h.reclaimed = True

    # ------------------------------------------------------------------ collect and release
    def collect(self, h: ApptainerHandle, run_dir: Path) -> dict:
        """Everything of the Run from the remote run directory. A copy that fails (even after the transport's
        retries) while its source is there, a carry-out not collected, the controller snapshots not collected: each
        is a row of h.failed; release() then keeps the remote run directory and records it (remote_kept.json, the
        Run's remote_kept) for `eo collect RUN` (retry_collect), which removes it once everything is here."""
        try:
            return self._collect(h, Path(run_dir))
        except BaseException as e:
            if not h.failed:
                h.failed.append({"kind": "collect", "what": "run directory", "remote": h.rdir, "local": "remote",
                                 "error": f"{type(e).__name__}: {e}"[-300:]})
            raise

    def _copy(self, h: ApptainerHandle, run_dir: Path, crashes, what: str, remote: str, local: str,
              seat: str | None = None, extra=()) -> None:
        """_get_clean of one item; a failed copy is a row of h.failed when its source is there (or the link cannot
        tell): a path the match never wrote is only missing, as before."""
        try:
            self._get_clean(remote, run_dir / local, crashes, seat=seat, extra=extra)
        except SiteError as e:
            try:
                there = self.tr.run(f"[ -e {shlex.quote(remote)} ]", timeout=60).returncode != 1
            except SiteError:
                there = True
            if there:
                h.failed.append({"kind": "copy", "what": what, "remote": remote, "local": local, "extra": list(extra),
                                 **({"seat": seat} if seat else {}), "error": str(e)[-300:]})
            raise

    def _collect(self, h: ApptainerHandle, run_dir: Path) -> dict:
        self._await_link(h)
        self._note_reclaims(h)
        missing = []
        crashes = crash_files.Ledger(run_dir, h.events)
        world = run_dir / "world"
        try:
            self._copy(h, run_dir, crashes, "world", f"{h.rdir}/world_data", "world", extra=("--exclude", "server.pid"))
        except SiteError as e:
            missing.append({"name": "world_report", "reason": f"the world's /data could not be copied ({e})"[:300]})
        (world / "server.pid").unlink(missing_ok=True)
        for s in h.plan.entries:
            try:
                self._copy(h, run_dir, crashes, f"output.{s}", f"{h.rdir}/seats/{s}/fs/app/output",
                           f"seats/{s}/output", seat=s)
            except SiteError:
                missing.append({"name": f"snapshots.{s}", "reason": "the seat's /app/output could not be copied"})
            try:
                self._copy(h, run_dir, crashes, f"agent.{s}", f"{h.rdir}/seats/{s}/fs/logs/agent",
                           f"seats/{s}/agent", seat=s)
            except SiteError:
                pass
            if h.kinds.get(s) == "adapter":
                try:
                    self._copy(h, run_dir, crashes, f"driver.{s}", f"{h.rdir}/seats/{s}/driver",
                               f"platform/seats/{s}", seat=s, extra=("--exclude", "spec.json"))
                except SiteError:
                    pass
        try:
            self._poll(h, force=True)
        except SiteError:
            pass
        for what, rel, local in (("status", "status", "platform/apptainer/status"),
                                 ("logs", "logs", "platform/apptainer/logs")):
            try:
                self._copy(h, run_dir, crashes, what, f"{h.rdir}/{rel}", local)
            except SiteError:
                pass
        self._fullsave_collect(h, run_dir, crashes)
        crash_rows = crashes.write()
        images = {"official_runtime": (h.images.get("sim") or {}).get("id"),
                  "seat_runtime": next((v.get("id") for k, v in h.images.items()
                                        if k in h.plan.task.services.values()), None),
                  "official_runtime_ref": (h.images.get("sim") or {}).get("repo_digests") or
                  [(h.images.get("sim") or {}).get("ref")],
                  "seat_runtime_ref": next((v.get("ref") for k, v in h.images.items()
                                            if k in h.plan.task.services.values()), None),
                  "sif": {k: {"sif": v.get("sif"), "sif_sha256": v.get("sif_sha256"),
                              **({"installed": v["installed"]} if v.get("installed") else {})}
                          for k, v in h.images.items()}}
        canon.write_json(run_dir / "platform" / "images.json", images)
        from .compose import scrub_env  # noqa: PLC0415
        wenv = dict(h.bundle.containers["sim"].env) if h.bundle else {}
        wenv = scrub_env(wenv, {c[k] for rows in h.cred_sources.values() for c in rows for k in ("var", "to")})
        runtime = {s: {**ms.seat_runtime(ev, None, [], [{**c, "found": h.cred_found.get(c["to"])}
                                                          for c in h.cred_sources.get(s) or []], None),
                       "runner": "seat_driver (apptainer step)" if h.kinds.get(s) == "adapter" else "builtin",
                       **({"installed_image": h.harness_info[s]} if s in h.harness_info else {})}
                   for s, ev in h.plan.entries.items()}
        canon.write_json(run_dir / "platform" / "seat_runtime.json", runtime)
        try:
            carry_out = self._carry_out(h, run_dir)
        finally:
            self._ckpt_collect(h, run_dir)
        return {"missing": missing, "carry_out": carry_out, "world_env": wenv, "events": list(h.events.rows),
                **({"carry_failed": dict(h.carry_failed)} if h.carry_failed else {}),
                **({"collect_failed": [{"what": r["what"], "error": r["error"]} for r in h.failed]}
                   if h.failed else {}),
                "images": {"official_runtime": images["official_runtime"], "seat_runtime": images["seat_runtime"]},
                "numeric": h.numeric, "seat_runtime": runtime, "crash_artifacts": crash_rows}

    def _get_clean(self, remote: str, local: Path, crashes, seat: str | None = None, extra=()) -> None:
        """tr.get without the crash artefacts (core dumps, framework/backends/crash_files.py): listed on the submit
        side first and left out of the copy, so they never travel; whatever the copy still brought is removed here.
        Each one is recorded (platform/crash_artifacts.json, a crash_artifact_excluded event)."""
        rows = []
        try:
            r = self.tr.run(crash_files.scan_cmd(remote.rstrip("/")), timeout=300)
            if r.returncode == 0:
                rows = crash_files.parse_scan(r.stdout.decode(errors="replace"), remote.rstrip("/"))
        except SiteError:
            rows = []                      # no listing: the copy runs as before, prune() below still applies
        try:
            self.tr.get(remote, local, extra=(*extra, *crash_files.rsync_excludes(rows)))
        finally:
            crashes.note(local, rows, seat)
            crashes.note(local, crash_files.prune(local), seat)

    def _reap(self, h: ApptainerHandle, left: list) -> list:
        """Local scheduler, the job DONE: whatever its steps left on the machine ends (apptainer_node/reap.py: their
        scopes and process groups, SIGTERM then SIGKILL), also when the controller never reached its end. A step still
        alive after that stays a leftover (cleanup event, delivered.json)."""
        if self.site.scheduler == "slurm":
            return left
        try:
            text = self.tr.text(f"cd {shlex.quote(h.rdir)}\n{self.site.prelude()}\n{self.site.python} ctl/reap.py "
                                f"{shlex.quote(h.rdir)}", login=bool(self.site.setup), timeout=180)
            out = json.loads(text.strip().splitlines()[-1])
        except (SiteError, ValueError, IndexError) as e:
            h.events.add("reap_failed", error=str(e)[:200])
            return left
        if out.get("reaped"):
            h.events.add("steps_reaped", steps=out["reaped"])
        still = set(out.get("left") or [])
        return [n for n in left if n.startswith("job ") or n in still] + sorted(still - set(left))

    def _job_state(self, h: ApptainerHandle) -> str:
        """The match job's state from its own files first (status/done.json: its controller finished;
        status/job.out: Slurm started it), then from the scheduler's consolidated poll, which may be up to
        [slurm] poll_s old: a job the poll still lists as PENDING but whose output exists is RUNNING."""
        if self.tr.exists(f"{h.rdir}/status/done.json"):
            return "DONE"
        st = self.sched.state(h.jid)
        if st == "PENDING" and self.tr.exists(f"{h.rdir}/status/job.out"):
            return "RUNNING"
        return st

    def release(self, h: ApptainerHandle) -> dict:
        if h.released:
            return {}
        h.released = True
        h.events.tearing_down()
        delivered: dict = {"world": {}, "seats": {}}
        left = []
        ended = not h.jid                                # the job is known to have ended (its run dir may go)
        if h.jid:
            errs = []                                    # each step guarded on its own: a transport error in the
            try:                                         # stop never skips the cancel
                for s in h.plan.entries:                 # a driver still waiting at its gate: told not to run
                    self.tr.run(f"touch {shlex.quote(h.rdir)}/gate/{s}/no", timeout=60)
                self._ctl(h, "stop")
                done = self._job_state(h) in ("PENDING", "DONE") or base_poll(
                    lambda: self._job_state(h) == "DONE", 150, every=3)
                if not done:
                    h.events.add("job_cancel", job=h.jid, why="the controller did not stop in time")
            except Exception as e:  # noqa: BLE001
                errs.append(f"stop: {e}")
            try:
                finished = self.tr.exists(f"{h.rdir}/status/done.json")
            except Exception:  # noqa: BLE001
                finished = False
            try:
                if not finished:
                    self.sched.cancel(h.jid)             # unless its controller finished: never a job left running
            except Exception as e:  # noqa: BLE001
                errs.append(f"cancel: {e}")
            try:
                # the job's own status/done.json is the better witness of its end (_job_state): the scheduler's
                # consolidated answer may be [slurm] poll_s old and still say RUNNING for a job that has finished
                ended = finished
                if not ended:                            # cancelled, or its controller did not finish: wait for it
                    base_poll(lambda: self.sched.state(h.jid) == "DONE", 120, every=5)
                    if self.sched.state(h.jid) == "DONE":
                        ended = True
                    else:
                        try:
                            ended = self.tr.exists(f"{h.rdir}/status/done.json")
                        except Exception:  # noqa: BLE001
                            ended = False
                if not ended:
                    left.append(f"job {h.jid}")
                self._poll(h, force=True)
                left += [n for n, v in (h.summary.get("steps") or {}).items()
                         if v.get("alive") or v.get("lingering")]
                left = self._reap(h, left)
                delivered = self._delivered(h)
            except Exception as e:  # noqa: BLE001
                errs.append(str(e))
            if errs:
                delivered["error"] = "; ".join(errs)[:300]
            if not ended and f"job {h.jid}" not in left:
                left.append(f"job {h.jid}")
            try:
                self.tr.get(f"{h.rdir}/status", h.plan.run_dir / "platform" / "apptainer" / "status")
            except SiteError:
                pass
        for s in h.plan.entries:
            if s not in {e.get("seat") for e in h.events.of("seat_reclaimed")}:
                h.events.add("seat_reclaimed", seat=s)
        kept = bool(h.failed and h.jid)          # a transfer of the collect failed: the remote copy is all there is
        if not ended:                            # the job may still run: its control files stay where it reads them
            delivered["job_outstanding"] = {"job": h.jid, "dir": h.rdir}
            h.events.add("cleanup_failed", error=f"job {h.jid} not known to have ended: its run directory is kept")
            self.log(f"job {h.jid} may still be running: its run directory {h.rdir} is kept; cancel the job, then "
                     "remove the directory")
        try:
            self.tr.run(f"rm -f {shlex.quote(h.rdir)}/world.env", timeout=60)
            if not (self.site.keep_remote or self.keep or kept or not ended):
                self.tr.run(f"rm -rf {shlex.quote(h.rdir)}", timeout=600)
        except SiteError as e:
            h.events.add("cleanup_failed", error=str(e)[:200])
        if kept:
            delivered["remote_kept"] = self._keep(h)
        key = (h.plan.reservation or {}).get("key")
        if key:
            alloc.release(key)
        h.events.add("cleanup", leftovers=left, reservation_released=bool(key), job=h.jid)
        delivered["released_at"] = ids.utc_now()
        delivered["leftovers"] = left
        delivered["removed"] = {"at": delivered["released_at"], "count": len(h.bundle.steps) if h.bundle else 0,
                                "leftover": len(left)}
        canon.write_json(h.plan.run_dir / "platform" / "delivered.json", delivered)
        return delivered

    # ------------------------------------------------------------------ a kept remote run directory
    def _keep(self, h: ApptainerHandle) -> dict:
        """The collect left something behind: the remote run directory stays, recorded in <run>/remote_kept.json
        (what failed, how to copy it, the site file; never sealed) for `eo collect RUN`. Returns the Run record's
        remote_kept."""
        run_dir = Path(h.plan.run_dir)
        retry = f"eo collect {run_dir}"
        rec = {"schema": KEPT_SCHEMA, "backend": self.kind, "site": self.site.path, "scheduler": self.site.scheduler,
               "run_id": h.plan.run_id, "dir": h.rdir, "job": h.jid, "at": ids.utc_now(), "failures": h.failed,
               "retry": retry}
        canon.write_json(run_dir / KEPT_FILE, rec)
        whats = [r["what"] for r in h.failed]
        h.events.add("remote_kept", dir=h.rdir, failures=whats)
        self.log(f"{h.plan.run_id}: NOT everything was collected ({', '.join(whats)}): the remote run directory "
                 f"{h.rdir} is kept. Retry the collect later with: {retry}"
                 + (" (a Persistent line cannot go on before it succeeds)" if h.carry_failed else ""))
        return kept_view(rec)

    def retry_collect(self, run_dir: Path) -> dict:
        """`eo collect RUN`: the failed transfers of a kept remote run directory again (remote_kept.json). Copies
        of sealed evidence go to <run>/late/ (the Run was sealed and judged without them; they never change its
        evidence), a carry-out becomes its snapshot as in the match, the controller snapshots go to controllers/.
        Once nothing is left the remote directory is removed (unless the site or --keep keeps it)."""
        run_dir = Path(run_dir)
        kept = canon.read_json(run_dir / KEPT_FILE)
        if not isinstance(kept, dict) or not kept.get("dir"):
            raise BackendError(f"{run_dir}: no kept remote run directory ({KEPT_FILE})")
        if kept.get("done_at"):
            return {"collected": [], "failed": [], "carry_out": {}, "removed": kept.get("removed"),
                    "remote_kept": kept_view(kept), "already": True}
        if not self.tr.await_link(LINK_PATIENCE_S, log=self.log):
            raise BackendError(f"the submit side is unreachable: {kept['dir']} stays, retry later")
        from types import SimpleNamespace  # noqa: PLC0415
        events = EventLog(run_dir / "late" / "events.jsonl")     # never the sealed platform/events.jsonl
        crashes = crash_files.Ledger(run_dir)
        done, still, carry_out = [], [], {}
        for row in kept.get("failures") or []:
            try:
                if row["kind"] in ("copy", "collect"):
                    self._get_clean(row["remote"], run_dir / "late" / row.get("local", "remote"), crashes,
                                    seat=row.get("seat"), extra=tuple(row.get("extra") or ()))
                elif row["kind"] == "carry_out":
                    if not self.tr.exists(f"{row['remote']}/roots.json"):
                        raise BackendError(f"seat {row['seat']}: the node packed no carry-out")
                    plan = SimpleNamespace(snapshot_cap=row.get("cap"), run_id=kept.get("run_id"),
                                           snapshot_store=carry.SnapshotStore(Path(row["store"])))
                    carry_out[row["seat"]] = {**self._carry_seat(plan, events, row, run_dir),
                                              "declared": row.get("declared") or [], "store": row["store"]}
                elif row["kind"] == "ckpt":
                    self._ckpt_fetch(kept["dir"], run_dir, row["store"], row["seats"])
                else:
                    raise BackendError(f"unknown kind {row['kind']!r}")
                done.append(row["what"])
            except Exception as e:  # noqa: BLE001
                still.append({**row, "error": f"{type(e).__name__}: {e}"[-300:]})
        kept["failures"] = still
        kept.setdefault("retries", []).append({"at": ids.utc_now(), "collected": done,
                                               "failed": [r["what"] for r in still]})
        removed = False
        if not still:
            if not (self.site.keep_remote or self.keep):
                r = self.tr.run(f"rm -rf {shlex.quote(kept['dir'])}", timeout=600)
                removed = r.returncode == 0
            kept["done_at"], kept["removed"] = ids.utc_now(), removed
        canon.write_json(run_dir / KEPT_FILE, kept)
        if still:
            self.log(f"{kept.get('run_id')}: still not collected: {', '.join(r['what'] for r in still)}; "
                     f"{kept['dir']} stays. Retry: {kept.get('retry') or f'eo collect {run_dir}'}")
        else:
            self.log(f"{kept.get('run_id')}: collected {', '.join(done) or 'nothing left'}; remote run directory "
                     + ("removed" if removed else f"{kept['dir']} left in place (keep)"))
        return {"collected": done, "failed": still, "carry_out": carry_out, "removed": removed,
                "remote_kept": kept_view(kept)}

    def _delivered(self, h: ApptainerHandle) -> dict:
        """What each step really got (its stepinfo.py reading): cpuset, whole cores (by the node's topology),
        memory, pids; a seat = its pool's step plus its other sidecars' steps."""
        node = self.tr.read_json(f"{h.rdir}/status/node.json") or {}
        sib = node.get("thread_siblings") or {}

        def res(name):
            return self.tr.read_json(f"{h.rdir}/status/res_{name}.json") or {}

        def view(r, st):
            cpus = r.get("cpus_allowed") or ""
            lim = r.get("memory_bytes")
            mem = lim or r.get("mem_total_bytes")       # no limit (a site whose steps get none): the node's memory
            return {"cpuset": cpus, "whole_cores": _whole_cores(cpus, sib), "memory_bytes": mem or 0,
                    "memory": size_text(mem or 0) if mem else "0MiB", "pids": r.get("pids_max") or 0,
                    "cgroup_cpuset": r.get("cpuset"), "requested": {"cpus": st["cpus"], "mem_mb": st["mem_mb"]},
                    "memory_limited": bool(lim), "cpuset_by": "cgroup" if (r.get("cpuset") or "") == cpus
                    else "affinity", "host": r.get("host"),
                    "gpu": _gpu_text(r.get("gpu")) if st.get("gpus") else None}
        steps = {st["name"]: st for st in h.bundle.steps}
        w = view(res("world"), steps["world"])
        out = {"world": {**w, "host": node.get("host")}, "seats": {}, "node": {k: node.get(k) for k in (
            "host", "job", "scheduler", "apptainer", "cpu_model", "python", "load_1m")}}
        for s in h.plan.entries:
            pool = view(res(f"seat_{s}"), steps[f"seat_{s}"])
            others = {n: view(res(n), st) for n, st in steps.items() if st.get("seat") == s and n != f"seat_{s}"}
            mem = (pool.get("memory_bytes") or 0) + sum(v.get("memory_bytes") or 0 for n, v in others.items()
                                                       if steps[n]["kind"] == "sidecar")
            out["seats"][s] = {"cpuset": pool["cpuset"], "whole_cores": pool["whole_cores"],
                               "memory": size_text(mem) if mem else "0MiB", "gpu": pool.get("gpu"),
                               "pids": pool["pids"],
                               "network": "isolated: own network namespace (loopback only), unix-socket relays to "
                                          "the world, its gateway and its practice",
                               "memory_layout": "parent_cgroup",      # one step (cgroup) holds the seat's pool
                               "containers": {**{m: pool for m in steps[f"seat_{s}"]["members"]},
                                              **{n: v for n, v in others.items()}}}
        return out


KEPT_FILE = "remote_kept.json"          # in the Run directory, never sealed (evidence.DIRS / TOP leave it out)
KEPT_SCHEMA = "eo-remote-kept/1"


def kept_view(kept: dict) -> dict:
    """run.schema remote_kept: where the kept remote run directory is, what is still not collected, the retry."""
    out = {"dir": kept.get("dir"), "at": kept.get("at"), "retry": kept.get("retry"),
           "failures": [{"what": r.get("what"), "error": r.get("error")} for r in kept.get("failures") or []]}
    if kept.get("done_at"):
        out.update(collected_at=kept["done_at"], removed=bool(kept.get("removed")))
    return out


def _major(version) -> int:
    try:
        return int(str(version).strip().split(".")[0])
    except ValueError:
        return 0


def _gpu_text(g) -> str | None:
    """A step's GPU(s) as delivered: "<name> <uuid>[, ...]" from its own nvidia-smi reading."""
    devs = (g or {}).get("devices") or []
    if not devs:
        vis = ((g or {}).get("env") or {}).get("CUDA_VISIBLE_DEVICES")
        return f"CUDA_VISIBLE_DEVICES={vis}" if vis else None
    return ", ".join(f"{d.get('name')} {d.get('uuid')}" for d in devs)


def base_poll(fn, timeout_s: float, every: float = 2.0):
    t_end = time.time() + timeout_s
    while True:
        v = fn()
        if v or time.time() > t_end:
            return v
        time.sleep(every)


def _whole_cores(cpuset: str, siblings: dict) -> int:
    cpus = set(alloc.parse(cpuset))
    if not cpus:
        return 0
    if not siblings:
        return len(cpus)
    cores = {tuple(sorted(alloc.parse(v))) for v in siblings.values()}
    return sum(1 for c in cores if c and set(c) <= cpus)


def _seat_context(task) -> tuple[Path, str]:
    """(build context, Dockerfile) of the seat image: the seat service's `build` in the task's compose file (the
    generator writes either environment/seat or the environment directory itself)."""
    from . import apptainer_plan as ap  # noqa: PLC0415
    comp = Path(task.path) / "environment" / "docker-compose.yaml"
    svcs = (ap.load_compose(comp).get("services") or {})
    for seat in task.seats:
        b = (svcs.get(task.services.get(seat)) or {}).get("build")
        if b:
            b = {"context": b} if isinstance(b, str) else b
            return (comp.parent / str(b.get("context") or ".")).resolve(), str(b.get("dockerfile") or "Dockerfile")
    raise BackendError("the task's compose builds no seat image")


def _builtin_kind(ev) -> str:
    """oracle | nop; a frozen controller snapshot (framework/ckpt/replay.py) runs as the oracle does, from its own
    /solution."""
    k = str(ev.player.get("agent_import_path") or (ev.record["harness"]["adapter"] or {}).get("ref"))
    return "oracle" if k == "controller" else k


_route = ms.seat_route        # the model API a seat's gateway calls (model_seats.py)


def remote_secret_mode(tr, path: str) -> str | None:
    """A `remote:` credentials file's mode on the submit side, where it is read: why it may not hold a secret (group
    or other users can read it; framework/run/credperm.py's rule), or None. EO_ALLOW_OPEN_SECRETS=1 skips it."""
    if os.environ.get("EO_ALLOW_OPEN_SECRETS") == "1":
        return None
    out = tr.run(f"stat -L -c %a {shlex.quote(path)}").stdout.decode(errors="replace").strip()
    try:
        mode = int(out.split()[-1], 8)
    except (ValueError, IndexError):
        return f"its mode could not be read ({out[:40]!r})"
    return f"mode {mode:03o}" if mode & 0o077 else None


def remote_secret_place(tr, path: str, what: str = "credentials file") -> str | None:
    """A `remote:` credentials file in a place where it may not be kept, as the one line a local file gets
    (framework/run/credperm.py): inside the repository when the submit side is this machine, or inside the site's
    work directory (shared with the nodes, copied back with the Runs). The path is resolved on the submit side
    (readlink -f); a path that cannot be resolved is refused too. `what`: the noun of the sentence (a login folder
    the operator placed on the site: remote_login_problem). Names and paths only."""
    from framework.run import credperm  # noqa: PLC0415
    if os.environ.get("EO_ALLOW_OPEN_SECRETS") == "1":
        return None
    out = tr.run(f"readlink -f -- {shlex.quote(path)}").stdout.decode(errors="replace").strip()
    real = out.splitlines()[-1].strip() if out else ""
    if not real.startswith("/"):
        return f"{what} remote:{path}: its place on the submit side could not be resolved"
    if not getattr(tr, "remote", False) and credperm.inside_repo(real):
        return credperm.inside_message(f"remote:{path}") if what == "credentials file" else \
            f"{what} remote:{path} is inside the repository: keep it outside the clone (mode 700)"
    site = getattr(tr, "site", None)
    work = str(getattr(site, "workdir", "") or "").rstrip("/")
    if work:
        wr = tr.run(f"readlink -f -- {shlex.quote(work)}").stdout.decode(errors="replace").strip()
        wr = (wr.splitlines()[-1].strip() if wr else "").rstrip("/") or work
        if real == wr or real.startswith(wr + "/"):
            return (f"{what} remote:{path} is inside the site's work directory {work} (shared with the "
                    "nodes and copied back with the Runs): keep it outside, e.g. ~/.config/eo/ on the submit side "
                    f"(mode {'600' if what == 'credentials file' else '700'})")
    return None


def remote_login_problem(tr, seat: str, p) -> str | None:
    """Why the login folder the operator placed on the site for `seat` (players/credentials.py remote_login_dir) may
    not be used, checked on the submit side before the match: the node's check (apptainer_plan.login_check_cmd: it
    exists, holds the required login files, folder and files readable by their owner only), then its place
    (remote_secret_place: outside the site's work directory, and outside the repository when the submit side is this
    machine). The node runs the same check again before any seat starts. None when it may. Paths and modes only."""
    from . import apptainer_plan as ap  # noqa: PLC0415
    cmd = ap.login_check_cmd(seat, p.remote_login_dir, p.files, p.required)
    if os.environ.get("EO_ALLOW_OPEN_SECRETS") == "1":
        cmd = "EO_ALLOW_OPEN_SECRETS=1\n" + cmd
    r = tr.run(cmd)
    if r.returncode != 0:
        out = (r.stdout or b"").decode(errors="replace").strip()
        return (out.splitlines()[-1] if out else
                f"seat {seat}: login folder remote:{p.remote_login_dir} could not be checked on the submit side "
                f"(rc {r.returncode})")
    return remote_secret_place(tr, p.remote_login_dir, what="login folder")


def _credential_row(seat: str, ev, compose_text: str, rows: list, tr: Transport) -> dict:
    """A model seat's credentials: declared, a source for each, the compose slot; files exist (a local file
    readable here, a `remote:` file on the submit side); every variable the seat's gateway reads has a non-empty value
    there (model_seats.required_credentials; probed in a child shell that prints only found / none). Names and paths
    only."""
    refs = list((ev.record.get("credentials") or {}).get("refs") or [])
    name, need = f"credentials.{seat}", f"seat-scoped: {', '.join(refs) or 'none'}"
    if not refs:
        return {"name": name, "need": need, "offer": "none declared", "ok": True}
    if not rows and (lr := ms.seat_login_row(seat, ev, remote=True)) is not None:   # a subscription login in the
        if lr["ok"] and (p := ms.remote_login(ev)) is not None:                    # seat; one placed on the site:
            if (why := remote_login_problem(tr, seat, p)):                          # checked there
                return {**lr, "offer": why, "ok": False}
        return lr
    if not rows:
        return {"name": name, "need": need, "offer": "no credentials file for this seat (--env-file FILE, or "
                "--credential SEAT:VAR=FILE[:VARIABLE]; FILE may be remote:PATH on the submit side)", "ok": False}
    bad, open_ = [], []
    for c in rows:
        f = c["file"]
        if f.startswith("remote:"):
            path = f.split(":", 1)[1]
            if not tr.exists(path):
                bad.append(f)
            elif (where := remote_secret_place(tr, path)):    # inside the checkout / the work dir: as a local file
                return {"name": name, "need": need, "offer": where, "ok": False}
            elif (why := remote_secret_mode(tr, path)):       # the policy of framework/run/credperm.py, where it is read
                open_.append(f"{f} ({why})")
        elif not os.access(f, os.R_OK):
            bad.append(f)
    if bad:
        return {"name": name, "need": need, "offer": f"not readable: {', '.join(sorted(set(bad)))}", "ok": False}
    if open_:
        return {"name": name, "need": need, "offer": "credentials file readable by its group or other users on the "
                f"submit side: {', '.join(sorted(set(open_)))}; chmod 600 it there", "ok": False}
    slots = [c["var"] for c in rows if "${" + c["to"] not in compose_text]
    if slots:
        return {"name": name, "need": need, "offer": f"the task's compose has no per-seat slot for {', '.join(slots)}",
                "ok": False}
    found = dk.probe_secrets([(c["file"], c["from"], c["to"]) for c in rows if not c["file"].startswith("remote:")])
    for c in rows:                    # a `remote:` file on the submit side: the same test there, its answer only
        if c["file"].startswith("remote:"):
            probe = (f"( set -a; . {shlex.quote(c['file'].split(':', 1)[1])} >/dev/null 2>&1 </dev/null; "
                     f"[ -n \"$(printenv -- {shlex.quote(c['from'])})\" ] ) && echo found || echo none")
            found[c["to"]] = tr.run(probe).stdout.decode(errors="replace").strip() == "found"
    return ms.found_row(seat, ev, rows, found)
