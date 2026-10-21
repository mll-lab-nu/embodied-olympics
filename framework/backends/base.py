"""The Backend contract (fw_pattern_1020.md §3.1 Backend, §3.3 "Runner 和 Backend 的分工"; fwspec
backend-capability.schema.yaml, preflight.schema.yaml).

A Backend supplies one match's compute, isolation and topology: one official world, N seats (one isolated container
per seat, each seat's containers sharing its resource pool), a gateway identity per seat. The Runner decides WHAT runs
(Run ID, Task release, Fixture, Entries, reruns); the Backend decides whether and HOW it can run:

    capabilities()            what this backend can deliver (eo-backend-capability/1)
    check(request)            the pre-start check against the capabilities and the live capacity: accept with a
                              reservation (cpusets, GPUs) or refuse; it never degrades a match (eo-preflight/1)
    provision(plan) -> h      images, networks, containers, the carry-in snapshot loaded into each seat
    start(h)                  the world and every seat's entry launched (harness exit is an event, never a withdrawal)
    events(h)                 platform events so far: container start / exit / OOM, harness exits, egress cut, ...
    wait(h, deadline)         until the world reports the match over, the world dies, or the wall cap
    collect(h, run_dir)       the world's files, the gateway logs, each seat's workspace, the carry-out snapshots
    release(h) -> delivered   tear everything down (also after a failure) and report what was actually delivered

Every method after provision() must work on a handle whose provisioning failed halfway: release() always cleans up.
"""
from __future__ import annotations

import abc
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from framework.run import alloc, canon, ids
from framework.run.tasks import size_bytes, size_text


class BackendError(RuntimeError):
    """A backend failure during provision / start / collect (the Run is aborted, sealed, judged, cleaned up)."""


class Refused(RuntimeError):
    """The pre-start check refused the match (the Run is `refused`; nothing was started)."""


@dataclass
class Plan:
    run_id: str
    run_dir: Path
    task: object                                   # framework.run.tasks.TaskView
    fixture: dict
    entries: dict                                  # seat -> EntryView
    world_env: dict = field(default_factory=dict)  # seed, first, codes, overrides (never written to the run dir)
    seat_env: dict = field(default_factory=dict)   # seat -> {VAR: value}
    reservation: dict = field(default_factory=dict)
    carry_in: dict = field(default_factory=dict)   # seat -> {"tar": Path, "digest": str} (persistent, non-empty)
    carry_out: bool = False                        # persistent: snapshot every seat when it is reclaimed
    snapshot_cap: int | None = None                # bytes: the Task's snapshot quota (the same for every entrant)
    snapshot_paths: dict = field(default_factory=dict)  # seat -> {"include": [...], "exclude": [...]} ($HOME as is)
    snapshot_store: object = None                  # framework.run.carry.SnapshotStore
    wall_cap_s: float = 7200.0
    grace_s: float = 120.0
    inject: list = field(default_factory=list)     # fault injections: [{"fault", "after_s"}] (tests)
    hooks: dict = field(default_factory=dict)      # test hooks: {"running": fn(backend, handle)}
    options: dict = field(default_factory=dict)    # backend-specific (env_file, harbor, ...)


CONTAINER_EVENTS = ("container_exit", "container_kill", "oom_kill")


class EventLog:
    """Platform events of one Run: appended as they happen to <run_dir>/platform/events.jsonl. A container event
    carries `during_match` (false once the match has ended: the seats' reclaim and the teardown are no fault; the
    Judge's R-PLATFORM-EVENT reads it) and, from the teardown on, `by: backend`."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.rows: list[dict] = []
        self.match_ended_at: float | None = None
        self.teardown_at: float | None = None

    def add(self, ev: str, at: float | None = None, **kw) -> dict:
        """One event; `at` (epoch seconds) when it happened earlier than now (read from a backend's own record)."""
        t = time.time() if at is None else float(at)
        if ev == "match_end" and self.match_ended_at is None:
            self.match_ended_at = t
        if ev in CONTAINER_EVENTS:
            kw.setdefault("during_match", self.match_ended_at is None or t < self.match_ended_at)
            if self.teardown_at is not None and t >= self.teardown_at:
                kw.setdefault("by", "backend")
        row = {"at": ids.utc_of(t), "t": round(t, 3), "ev": ev, **kw}
        with self.lock:
            self.rows.append(row)
            with self.path.open("a") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        return row

    def tearing_down(self) -> None:
        """The backend starts removing the Run's containers: what dies from now on is the backend's doing."""
        if self.teardown_at is None:
            self.teardown_at = time.time()

    def of(self, ev: str) -> list[dict]:
        with self.lock:
            return [r for r in self.rows if r["ev"] == ev]


class Backend(abc.ABC):
    kind = "abstract"
    version = "0.0.0"

    def __init__(self, backend_id: str | None = None, certification: str | None = None):
        self.backend_id = backend_id or f"{self.kind}-{_host()}"
        self.certification = certification

    def descriptor(self) -> dict:
        return {"id": self.backend_id, "kind": self.kind, "version": self.version, "certification": self.certification}

    # ---------------------------------------------------------------- the contract
    @abc.abstractmethod
    def capabilities(self) -> dict: ...

    def launchable(self, entry) -> str | None:
        """None when this backend can launch the entry, else why not."""
        return None

    # checks a dev-mode run may waive (results then carry the blocker waived_requirements); any other unmet check
    # refuses in both modes (the match could not be held as declared at all)
    # docker networks are live capacity: too few and the backend cannot even create the stack, so a dev run refuses
    # (no Run used) instead of failing at provisioning as a void Run that spends the rerun budget (FWTEST2 10-21:
    # both row 2 duels on host-3, "all predefined address pools have been fully subnetted")
    WAIVABLE = ("backend_certified", "service_guarantee", "whole_cores_capability", "memory",
                "release_frozen", "snapshot_quota")

    def check(self, run_id: str, request: dict, entries: dict, reserve: bool = True, task=None,
              mode: str = "official", carry_in: dict | None = None) -> dict:
        """The eo-preflight/1 record. Compares the request with the capabilities and the live capacity. official
        mode: any unmet check refuses (never a degraded match); dev mode: the WAIVABLE ones are waived (recorded,
        the result unofficial). On accept the whole cores (and GPUs) are reserved in the shared pool ledger under the
        Run's slug until release()."""
        cap = self.capabilities()
        c = cap["capabilities"]
        rows = []

        def row(name, need, offer, ok):
            r = {"name": name, "need": need, "offer": offer, "ok": bool(ok)}
            if not r["ok"] and mode == "dev" and name in self.WAIVABLE:
                r["waived"] = True
            rows.append(r)
        cert = cap["certification"].get("id")
        row("backend_certified", True, bool(cert), bool(cert))
        if task is not None:                          # official runs take frozen releases only (fw 3.8)
            row("release_frozen", "frozen", task.status, task.status == "frozen")
            from framework.run import tasks as _tasks  # noqa: PLC0415
            rep = _tasks.verify_at_start(task, check_images=os.environ.get("EO_VERIFY_IMAGES", "1") != "0")
            if rep is not None:                       # the Task package's check: never waived (a different task)
                row("task_package", "matches its lock", "ok" if rep["ok"] else "; ".join(rep["problems"][:3])[:200],
                    rep["ok"])
            for name, want, have in lock_images(task):
                row(f"image.{name}", want, have or f"absent on this host (load the pinned image by its ID: ssh <a host "
                    f"that has it> docker save {want} | docker load)", bool(have) and digest_matches(want, have))
        if task is not None and isinstance(getattr(task, "taskspec", None), dict) and \
                task.taskspec.get("schema") == "eo-taskspec/1":
            from framework.task.release import bounds_problem  # noqa: PLC0415
            why = bounds_problem(task.taskspec)       # decided 10-21: an official Run needs the worst-case bound;
            row("termination_bounds", "finite (wall_cap_s = ceil(1.05 x wall_bound_s))",   # a dev Run only warns
                "yes" if why is None else (why if mode == "official" else f"warning (dev): {why}"[:240]),
                why is None or mode != "official")
        row("seats", request["seats"], c["max_seats"], request["seats"] <= c["max_seats"])
        if request.get("whole_cores"):
            row("whole_cores_capability", True, c["cpu"]["whole_cores"], c["cpu"]["whole_cores"])
        if request["per_seat"]["gpus"]:
            row("gpus", request["per_seat"]["gpus"] * request["seats"], c["gpu"]["max_per_match"],
                request["per_seat"]["gpus"] * request["seats"] <= c["gpu"]["max_per_match"])
        need_mem = (size_bytes(request["per_seat"]["memory"]) or 0) * request["seats"] + \
            (size_bytes(request["world"]["memory"]) or 0)
        free_mem = _mem_available()
        row("memory", size_text(need_mem), size_text(free_mem) or "unknown", free_mem is None or need_mem <= free_mem)
        nets = self.free_networks()
        need_nets = self.networks_needed(request, entries, task)
        row("networks", need_nets, nets if nets is not None else "unknown", nets is None or nets >= need_nets)
        if request.get("snapshot"):
            row("snapshot_support", True, c["snapshot"]["supported"], c["snapshot"]["supported"])
            quota = int(request.get("snapshot_quota") or 0)
            store = request.get("snapshot_store")
            if quota and store:                       # the store must hold every seat's snapshot at the quota
                free = _free_bytes(store)
                row("snapshot_quota", size_text(quota), size_text(free) if free is not None else "unknown",
                    free is None or free >= quota * request["seats"])
            missing = [f"{s} {v['digest']}" for s, v in (carry_in or {}).items() if not Path(v["tar"]).is_file()]
            if carry_in:
                row("carry_in_present", ", ".join(f"{s} {v['digest'][:15]}" for s, v in carry_in.items()),
                    "in the snapshot store" if not missing else f"missing: {missing}", not missing)
        sg = request.get("service_guarantee") or {}
        have = [g for g in c.get("service_guarantees") or [] if g.get("sport") == sg.get("sport")
                and g.get("seats", 0) >= sg.get("seats", 0) and g.get("result") == "pass"
                and (sg.get("slowdown") is None or g.get("slowdown") == sg.get("slowdown"))]
        row("service_guarantee", f"{sg.get('sport')} x{sg.get('slowdown')}, {sg.get('seats')} seats",
            f"pass ({have[0]['report']})" if have else "no full-load certificate", bool(have))
        row("long_running_harness", True, c["long_running_harness"], c["long_running_harness"])
        row("collect", True, c["collect"], c["collect"])
        for seat, ev in entries.items():
            why = self.launchable(ev)
            row(f"launch.{seat}", ev.entry_id, "yes" if why is None else why, why is None)
        reservation = None
        ok_so_far = all(r["ok"] or r.get("waived") for r in rows)
        unit = getattr(task, "cpu_unit", "thread") if task is not None else "thread"
        seat_cpus = alloc.logical(request["per_seat"]["cpus"], unit)    # logical CPUs per seat for the allocator
        tpc = alloc.threads_per_core()
        need_cores = request["seats"] * -(-seat_cpus // tpc) + -(-int(request["world"]["cpus"]) // tpc)  # physical
        if os.environ.get("EO_POOL") == "off":          # tests and dry runs only: no reservation, compose defaults
            row("whole_cores", need_cores, "not reserved (EO_POOL=off)", True)
        elif ok_so_far and reserve:
            try:
                gpu_seats = [s for s in entries if request["per_seat"]["gpus"] > 0]
                env = alloc.reserve(ids.slug(run_id), {s: seat_cpus for s in entries},
                                    request["world"]["cpus"], gpu_seats)
                cpusets = {"world": env.get("RCB_SIM_CPUS")}
                cpusets.update({s: env.get(f"RCB_POOL_CPUS_{s}") for s in entries})
                reservation = {"host": _host(), "cpusets": cpusets,
                               "gpu": {s: env[f"RCB_POOL_GPU_{s}"] for s in entries if f"RCB_POOL_GPU_{s}" in env}
                               or None, "networks": request["networks"], "until": "release",
                               "key": ids.slug(run_id), "env": env}
                row("whole_cores", need_cores, need_cores, True)
            except alloc.NoRoom as e:
                row("whole_cores", need_cores, str(e)[:120], False)
        result = "accept" if all(r["ok"] or r.get("waived") for r in rows) else "refuse"
        if result == "refuse" and reservation:
            alloc.release(reservation["key"])
            reservation = None
        return {"schema": "eo-preflight/1", "run_id": run_id, "mode": mode, "backend_id": self.backend_id,
                "request": {k: request[k] for k in ("seats", "per_seat", "world", "networks", "snapshot",
                                                     "wall_cap_s", "service_guarantee")},
                "checks": rows, "result": result, "reservation": reservation}

    @abc.abstractmethod
    def provision(self, plan: Plan): ...

    @abc.abstractmethod
    def start(self, h) -> None: ...

    @abc.abstractmethod
    def events(self, h) -> list[dict]: ...

    @abc.abstractmethod
    def wait(self, h, deadline: float) -> dict: ...

    @abc.abstractmethod
    def collect(self, h, run_dir: Path) -> dict: ...

    @abc.abstractmethod
    def release(self, h) -> dict: ...

    def inject(self, h, fault: str) -> dict:
        """A deliberate fault (tests): "kill_world" stops the official world mid-match."""
        raise NotImplementedError(f"{self.kind}: fault {fault!r} not supported")

    # ---------------------------------------------------------------- the Host management channel (not eo-seat/1)
    ABORT_FILE = "/data/abort.json"           # core 0.4.0: RO_ABORT_FILE's default, <RCB_DATA>/abort.json

    def world_exec(self, h, cmd: str, user: str = "root"):
        """Run a command in the official world's container (the management side; seats cannot address it)."""
        raise NotImplementedError(f"{self.kind}: no management channel")

    def abort(self, h, reason: str = "platform_fault", where: str = "") -> dict:
        """End the match early through the Host's management channel (fwspec integrity.abort = at_breach; the
        wall-clock fallback): {"reason", "where"} is written to ABORT_FILE in the world, then the Host gets SIGUSR2
        (core 0.4.0: the platform ends the match, a platform fault; SIGUSR1 only says the harness sessions ended).
        The Runner seals, judges (platform fault) and reruns."""
        req = json.dumps({"reason": reason, "where": where or "platform", "at": ids.utc_now(), "by": "runner"})
        self.world_exec(h, "printf %s " + _shq(req) + " > " + self.ABORT_FILE + " && kill -USR2 $(cat /data/server.pid)")
        return {"abort": reason, "where": where}

    def live_metrics(self, h) -> dict:
        """Integrity readings while the match runs: the Host's integrity block (world_lag_max_s, ...) and
        `model_access` {seat: {lost_s, gateway_s, provider_s, unknown_s}} from the live gateway logs; {} when the
        backend cannot read them yet. The Runner's monitor (framework/run/monitor.py) compares them with the Task's
        tolerance."""
        return {}

    def force_end(self, h, why: str = "") -> dict:
        """Stop the official world when the Host could not end the match itself (hung or frozen: the heartbeat):
        the backend's wait then sees the world gone. A stopped world after the Runner's integrity_breach event is the
        platform ending its own match (the Judge's R-INTEGRITY fault says why)."""
        raise NotImplementedError(f"{self.kind}: no force end")

    SAFEGUARDS = {"reclaim_seats_after_grace": True, "end_run_if_no_arrival": True, "remove_containers_at_end": True}

    def record_event(self, h, ev: str, **kw) -> dict | None:
        """A platform event of the Run decided outside the backend (the Runner's monitor: integrity_breach)."""
        events = getattr(h, "events", None)
        return events.add(ev, **kw) if events is not None else None

    def free_networks(self) -> int | None:
        return None

    def networks_needed(self, request: dict, entries: dict, task=None) -> int:
        """The docker networks this backend creates for the match, which the pre-start check compares with the free
        ones (never waived): the Task's request (2n+1) unless the backend builds a smaller stack."""
        return int(request["networks"])

    def release_reservation(self, preflight: dict) -> None:
        res = (preflight or {}).get("reservation") or {}
        if res.get("key"):
            alloc.release(res["key"])


PROBE = r"""
import json, socket, sys
others = [h for h in sys.argv[1].split(",") if h]
out = {"resolve_others": {}, "world": None, "internet": None}
for h in others:
    try:
        socket.getaddrinfo(h, None)
        out["resolve_others"][h] = True
    except OSError:
        out["resolve_others"][h] = False
def conn(host, port):
    try:
        s = socket.create_connection((host, port), 3)
        s.close()
        return True
    except OSError:
        return False
import time
t = time.time()
while not conn("sim", 8000) and time.time() - t < 90:     # the world may still be starting its service
    time.sleep(1)
out["world"] = conn("sim", 8000)
out["internet"] = conn("1.1.1.1", 53) or conn("8.8.8.8", 53)
print(json.dumps(out))
"""


def isolation_probe(exec_in_seat, seat_services: dict, all_services, groups: dict | None = None) -> dict:
    """The multi-seat isolation probe (certification suite multi_seat_isolation / network): from inside every seat,
    the other seats' services must not resolve, the official world must answer, the internet must not. exec_in_seat
    (seat, argv) -> stdout; groups: {seat: the services of its own pool} (a single seat's `practice` sidecar is its
    own). {seat: {"resolve_others", "world", "internet", "ok"}}."""
    out = {}
    for seat, svc in seat_services.items():
        mine = {svc} | {n for n in all_services if n.endswith("_" + seat.lower())} | set((groups or {}).get(seat) or [])
        others = sorted(n for n in all_services if n not in mine and n != "sim" and n != "main")
        try:
            raw = exec_in_seat(seat, ["python3", "-c", PROBE, ",".join(others)])
            r = json.loads((raw or "").strip().splitlines()[-1])
        except Exception as e:  # noqa: BLE001
            r = {"error": str(e)[:200]}
        r["ok"] = (r.get("world") is True and r.get("internet") is False
                   and not any((r.get("resolve_others") or {}).values()))
        out[seat] = r
    return out


def lock_images(task) -> list:
    """[(artifact, locked digest, the local image's identity)] for the images a non-stub lock pins (the official
    world's image by its compose reference); [] for a stub lock (nothing to check: an unfrozen task)."""
    if not isinstance(task.lock, dict) or task.lock.get("stub"):
        return []
    from . import docker as dk  # noqa: PLC0415
    out = []
    art = task.lock.get("artifacts") or {}
    want = (art.get("official_runtime") or {}).get("digest")
    ref = (task.images or {}).get("official_runtime")
    if want and ref:
        ident = dk.image_identity(ref)
        out.append(("official_runtime", want, ident.get("id") or (ident.get("repo_digests") or [None])[0]))
    return out


def digest_matches(want: str, have: str) -> bool:
    """A locked digest against a local image's Id (sha256:...) or RepoDigest (repo@sha256:...)."""
    h = str(have).split("@", 1)[-1]
    return bool(want) and (h == want or h.endswith(str(want).split(":", 1)[-1]))


def container_streams(cid: str, include: list) -> list:
    """[(seat path, tar bytes)] of `docker cp <cid>:<path> -` for every include path the container has (a running or
    stopped container)."""
    import subprocess  # noqa: PLC0415
    from . import docker as dk  # noqa: PLC0415
    out = []
    for path in include:
        r = subprocess.run(["docker", "cp", f"{cid}:{path}", "-"], capture_output=True, timeout=1800,
                           env=dk.minimal_env())
        if r.returncode != 0:
            if b"No such container:path" in r.stderr or b"Could not find the file" in r.stderr:
                continue                                 # an include path the seat does not have
            raise BackendError(f"docker cp {path}: {r.stderr.decode(errors='replace')[-300:]}")
        out.append((path, r.stdout))
    return out


def container_home(c: dict, user: str | None = None) -> str:
    """The home of the user a seat's harness runs as, from a running or stopped container (`docker inspect` dict):
    HOME in its environment, else the user's line in the container's own /etc/passwd (gen-2 seat images run as the
    non-root `player`, /home/player, without HOME in the image config), else /root."""
    import io  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import tarfile  # noqa: PLC0415
    cfg = c.get("Config") or {}
    env = dict(x.split("=", 1) for x in cfg.get("Env") or [] if "=" in x)
    if env.get("HOME"):
        return env["HOME"]
    user = str(user or cfg.get("User") or "").split(":")[0]
    if user in ("", "root", "0") or not c.get("Id"):
        return "/root"
    r = subprocess.run(["docker", "cp", f"{c['Id']}:/etc/passwd", "-"], capture_output=True, timeout=60)
    if r.returncode == 0:
        try:
            with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
                m = next((m for m in t.getmembers() if m.isfile()), None)
                text = t.extractfile(m).read().decode(errors="replace") if m else ""
        except tarfile.TarError:
            text = ""
        for line in text.splitlines():
            f = line.split(":")
            if len(f) >= 6 and user in (f[0], f[2]) and f[5]:
                return f[5]
    return "/root"


def snapshot_seat(plan: Plan, events: EventLog, seat: str, cid: str, include: list, exclude: list, home: str,
                  run_dir: Path, skip: list | None = None) -> dict:
    """The carry-out snapshot of one stopped seat (fw_pattern_1020.md §3.7): its include paths without the declared
    credential paths and without what the harness reinstalls (skip: its program, package caches), size-capped, into
    the content-addressed store; carry/<seat>.out.json and the manifest as evidence. Shared by ComposeBackend and
    HarborBackend."""
    from framework.run import carry  # noqa: PLC0415
    tmp = Path(run_dir) / "carry" / f"{seat}.out.tar"
    man = carry.build(container_streams(cid, include), exclude, tmp, cap=plan.snapshot_cap, skip=skip or ())
    rec = {k: man[k] for k in ("digest", "bytes", "files", "excluded", "reinstallable", "over_cap", "cap")}
    rec.update(include=include, exclude=exclude, skip=list(skip or []), home=home, taken_at=ids.utc_now())
    if man["digest"]:
        plan.snapshot_store.put(tmp, man, plan.run_id, seat)
    else:
        events.add("snapshot_over_cap", seat=seat, bytes=man["bytes"], cap=man["cap"])
    canon.write_json(Path(run_dir) / "carry" / f"{seat}.out.json", rec)
    canon.write_json(Path(run_dir) / "carry" / f"{seat}.out.manifest.json",
                     {"format": man["format"], "digest": man["digest"], "entries": man["entries"]})
    events.add("carry_out", seat=seat, digest=man["digest"], bytes=man["bytes"], excluded=man["excluded"],
               reinstallable_bytes=man["reinstallable"]["bytes"])
    return rec


def _shq(s: str) -> str:
    import shlex  # noqa: PLC0415
    return shlex.quote(s)


def _free_bytes(path) -> int | None:
    """Free bytes on the filesystem that holds `path` (its nearest existing parent)."""
    import shutil  # noqa: PLC0415
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def _host() -> str:
    from framework.run import admission  # noqa: PLC0415
    return admission.hostname()


def _mem_available() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def write_delivered(run_dir: Path, delivered: dict) -> None:
    canon.write_json(Path(run_dir) / "platform" / "delivered.json", delivered)


class GatewayTail:
    """The model seats' gateway logs (think_calls_<seat>.jsonl in the world's /data) read while the match runs, a
    chunk at a time: read(seat, offset) -> the file's text from that byte on ("" when there is none). Only whole
    lines are taken (the proxy writes ASCII JSON, one record a line). access() is each seat's time lost so far
    (framework/judge/gateway.py model_access, the Judge's own arithmetic)."""

    def __init__(self, seats, read):
        self.seats, self.read = list(seats), read
        self.offset = {s: 0 for s in self.seats}
        self.records: dict = {s: [] for s in self.seats}

    def poll(self) -> None:
        for s in self.seats:
            text = self.read(s, self.offset[s]) or ""
            whole = text[:text.rfind("\n") + 1]
            if not whole:
                continue
            self.offset[s] += len(whole.encode())
            for line in whole.splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    self.records[s].append(rec)

    def access(self) -> dict:
        from framework.judge import gateway  # noqa: PLC0415
        self.poll()
        return {s: gateway.model_access(r) for s, r in self.records.items() if r}


def model_seats(plan) -> list:
    """The seats whose entries call a model (every entry but the built-in players)."""
    return [s for s, ev in (plan.entries or {}).items() if not getattr(ev, "builtin", False)]


def heartbeat_of(final) -> dict | None:
    """The Host's beat in a final.json (core 0.4.0's reporter rewrites it every second): elapsed_s (the Host's own
    clock), steps, phase, t0 (epoch; None before the start barrier opened) and how many seats arrived; None without
    a final.json."""
    if not isinstance(final, dict) or not final:
        return None
    t0 = final.get("t0") if isinstance(final.get("t0"), dict) else {}
    return {"elapsed_s": final.get("elapsed_s"), "steps": final.get("steps"), "phase": final.get("phase"),
            "t0": t0.get("epoch"), "arrivals": len(t0.get("arrivals") or {})}


def stop_world(cid: str | None, events, why: str) -> dict:
    """Backend.force_end for a docker world: unpause it (a frozen container cannot be killed) and kill it."""
    import subprocess  # noqa: PLC0415
    if not cid:
        return {"stopped": None}
    subprocess.run(["docker", "unpause", cid], capture_output=True, timeout=60)
    subprocess.run(["docker", "kill", cid], capture_output=True, timeout=120)
    events.add("world_stopped", service="sim", by="runner", why=why)
    return {"stopped": cid[:12]}


def integrity_of(final) -> dict:
    """The Host's integrity readings in a final.json (core 0.4.0 rewrites it every second while the match runs; its
    keys are the TaskSpec tolerance's: world_lag_p99_s, world_lag_max_s, late_step_p99_s, render_miss_fraction,
    plan_miss_fraction, ...): {} when there is none yet."""
    got = (final or {}).get("integrity") if isinstance(final, dict) else None
    if not isinstance(got, dict):
        return {}
    return {k: v for k, v in got.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
