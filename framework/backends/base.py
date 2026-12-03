"""The Backend contract and the split of work between the Runner and the Backend (fwspec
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
                              (core dumps left out and recorded: crash_files.py, platform/crash_artifacts.json)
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


def platform_vcpu(taskspec: dict | None, level=None) -> int:
    """The platform seat's vCPUs to reserve for a Run: the TaskSpec's machine.platform_seat.vcpu (the task's size: the
    largest of its format's levels), or, for a Run of a level with a size of its own (core 0.5.13, sport.toml
    [platform_seat] level_cpus: machine.platform_seat.by_level), that level's; 0 without a platform seat."""
    ps = ((taskspec or {}).get("machine") or {}).get("platform_seat") or {}
    n = int(ps.get("vcpu") or 0)
    if n and level not in (None, ""):
        n = int((ps.get("by_level") or {}).get(str(level), n))
    return n


def compose_platform_vcpu(task) -> int:
    """The platform seat's size its compose file declares (the world's RO_PLATFORM_CPUS default:
    "${RCB_PLATFORM_CPUS:-16,40}" -> 2 CPUs, "${RCB_PLATFORM_CPUS:?4 vCPU: ...}" -> 4); 0 without one."""
    import re  # noqa: PLC0415
    try:
        text = (Path(task.path) / "environment" / "docker-compose.yaml").read_text()
    except (AttributeError, OSError, TypeError):
        return 0
    m = re.search(r"RO_PLATFORM_CPUS:\s*\"?\$\{RCB_PLATFORM_CPUS(:-|-|:\?|\?)([^}\"]*)\}", text)
    if not m:
        return 0
    if m.group(1).endswith("?"):
        n = re.match(r"\s*(\d+)", m.group(2))
        return int(n.group(1)) if n else 0
    from framework.run import alloc  # noqa: PLC0415
    try:
        return len(alloc.parse(m.group(2)))
    except ValueError:
        return 0


# Operator settings of the run host that every match's world receives (compose and apptainer alike): the generated
# compose declares each as ${VAR:-} in the sim service (tools/generate.py sim_env), and the backends fill it from the
# environment of the process that runs the match (the world runs with a clean environment otherwise). Values never
# enter the repository or a Task.
#   EO_SELFHOST_ROUTES   the self-hosted model routes' upstreams (ROUTE=URL,...): think_proxy inside the world, the
#                        apptainer site's egress allow-list on the host (apptainer_site.selfhost_routes)
HOST_ENV = ("EO_SELFHOST_ROUTES",)


def host_env(environ=None) -> dict:
    """{VAR: value} of HOST_ENV set (non-empty) in `environ` (default: this process's environment)."""
    environ = os.environ if environ is None else environ
    return {k: str(environ[k]) for k in HOST_ENV if environ.get(k)}


def platform_env(task, env: dict, level=None) -> dict:
    """RCB_PLATFORM_CPUS for a task whose world runs a platform seat when the deployment gave none (no reservation:
    EO_POOL off, a backend without a pool): "last:N", the world container's last N CPUs (core/workers.py
    platform_cpus), never the compose default, which names CPUs of the reference 48-vCPU machine and lies outside
    the world's CPUs on any other host (then the seat gets no CPU and the match refuses to start). {} when not
    needed."""
    if env.get("RCB_PLATFORM_CPUS"):
        return {}
    n = platform_vcpu(getattr(task, "taskspec", None), level) or compose_platform_vcpu(task)
    return {"RCB_PLATFORM_CPUS": f"last:{n}"} if n else {}


class BackendError(RuntimeError):
    """A backend failure during provision / start / collect (the Run is aborted, sealed, judged, cleaned up)."""


class TransportFault(BackendError):
    """Backend.live_metrics could not reach the match (a remote backend's ssh or transport failure, a timeout): a
    fault of the platform's communication, which says nothing about the world. The Runner's monitor retries with a
    back-off and never takes it for a stalled world; the match goes on."""


class Refused(RuntimeError):
    """The pre-start check refused the match (the Run is `refused`; nothing was started)."""



SERIES_DIR = "/app/series"          # a persistent seat's feed: prev/ (its previous match) and library/ (every earlier one)
#                                     (framework/run/series_feed.py SERIES_ROOT)


def series_tar(local_dir) -> bytes:
    """A seat's series feed (prev/, library/<match>/) as a tar for `docker cp - CONTAINER:/`: app/series and everything
    under it (never an entry for /app itself), owned by root, directories 0755 and files 0644, so the seat reads it and
    cannot change it."""
    import io  # noqa: PLC0415
    import tarfile  # noqa: PLC0415
    buf = io.BytesIO()
    root = Path(local_dir)
    with tarfile.open(fileobj=buf, mode="w") as tf:
        ti = tarfile.TarInfo("app/series")
        ti.type, ti.mode, ti.uid, ti.gid = tarfile.DIRTYPE, 0o755, 0, 0
        tf.addfile(ti)
        for f in sorted(root.rglob("*")):
            rel = "app/series/" + f.relative_to(root).as_posix()
            if f.is_dir() and not f.is_symlink():
                ti = tarfile.TarInfo(rel)
                ti.type, ti.mode, ti.uid, ti.gid = tarfile.DIRTYPE, 0o755, 0, 0
                tf.addfile(ti)
            elif f.is_file() and not f.is_symlink():
                ti = tarfile.TarInfo(rel)
                ti.size, ti.mode, ti.uid, ti.gid = f.stat().st_size, 0o644, 0, 0
                with open(f, "rb") as x:
                    tf.addfile(ti, x)
    return buf.getvalue()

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
    controllers: dict | None = None                # controller checkpoints (framework/ckpt config()); None: off
    series_feed: dict = field(default_factory=dict)  # seat -> local dir: its series feed (prev/, library/; persistent, from
    #                                                  match 2 on; framework/run/series_feed.py), put at SERIES_DIR
    wall_cap_s: float = 7200.0
    grace_s: float = 120.0                         # the seats live this long after the match
    video_wait_s: float = 0.0                      # persistent: the most a backend waits, after the seats'
    #                                                reclaim, for the world's complete broadcast video (0: none)
    inject: list = field(default_factory=list)     # fault injections: [{"fault", "after_s"}] (tests)
    hooks: dict = field(default_factory=dict)      # test hooks: {"running": fn(backend, handle)}
    options: dict = field(default_factory=dict)    # backend-specific (env_file, harbor, ...)
    save: dict = field(default_factory=dict)       # 11-05 "save everything" (framework/run/fullsave.py settings):
    #                                                fs_capture, think_raw, practice_log, fs_cap, fs_level, fs_roots
    brief: dict | None = None                      # a competition's fixture: what each seat gets (model_seats.seat_brief:
    #                                                the composed instruction per seat, `game rules` = Part A + Part B);
    #                                                None: ad hoc, the frozen files as they are


CONTAINER_EVENTS = ("container_exit", "container_kill", "oom_kill")

VIDEO_PENDING = ("pending", "drawing")      # core 0.5.25: final.json video_state while the series video is not ready
VIDEO_POLL_S = 2.0


def await_series_video(plan: Plan, events, read_final, alive, poll_harness, pause=time.sleep) -> dict:
    """After the match of a persistent Run, once its seats are reclaimed (match end + grace; the broadcast
    video is the platform's output, always complete, and only the NEXT match needs it): while the world's final.json
    says the video is pending or being drawn, the backend keeps the world (never the seats) and the Run is not
    collected, so the line's next match is not prepared yet; poll_harness: anything still to note. Ends when the world
    says ready or failed, the world stops, or plan.video_wait_s runs out. Events series_video_wait (when there was something to wait for) and series_video {state, waited_s,
    why}. -> {"state", "waited_s"}; a world that names no video state (another core, no series video): no wait."""
    t = time.time()
    fin = read_final() or {}
    state = fin.get("video_state")
    if not plan.video_wait_s or state not in VIDEO_PENDING:
        if plan.video_wait_s and state in ("ready", "failed"):       # ready before the backend looked: said all the same
            why = None if state == "ready" else ((fin.get("video_info") or {}).get("why") or state)
            events.add("series_video", state=state, waited_s=0.0, **({"why": str(why)[:300]} if why else {}))
        return {"state": state, "waited_s": 0.0}
    events.add("series_video_wait", state=state)
    while True:
        poll_harness()
        fin = read_final() or {}
        state = fin.get("video_state")
        if state not in VIDEO_PENDING:
            break
        if not alive():
            state = "world_exited"
            break
        if time.time() - t > plan.video_wait_s:
            state = "timeout"
            break
        pause(VIDEO_POLL_S)
    waited = round(time.time() - t, 1)
    why = None if state == "ready" else ((fin.get("video_info") or {}).get("why") or state)
    events.add("series_video", state=state, waited_s=waited, **({"why": str(why)[:300]} if why else {}))
    return {"state": state, "waited_s": waited}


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


# ------------------------------------------------------------------ the pre-start check's categories (decision 7)
# Every row of the pre-start check carries a category (fwspec preflight.schema.yaml). Dev mode (development,
# screening) may waive an unmet row only of these three (decided 10-21, fwspec decision 7: the resource shape, the
# backend's certification, the GPU model); the Run then goes ahead with the row recorded `waived` and the verdict's
# blocker waived_requirements (an unofficial result). The service guarantee (the sport's legal full-load result on
# this host) is part of the backend's certification: a dev Run may waive it, an official Run requires it.
WAIVABLE_CATEGORIES = ("resource_shape", "certification", "gpu_model")
# Never waived, in dev mode as in official mode: the five the decision names ...
NEVER_WAIVED = ("isolation", "no_internet", "observation_whitelist", "evidence_sealing", "network_capacity")
# ... and the categories it does not list (fwspec section 8: topology, harness, snapshot, timing; the coordinator's
# reading of 10-21, decided for the lead, who may overrule it)
NEVER_WAIVED_UNLISTED = ("topology", "harness", "snapshot", "timing")
CATEGORIES = WAIVABLE_CATEGORIES + NEVER_WAIVED + NEVER_WAIVED_UNLISTED
# Live capacity that is not there right now is never waived whatever its category: there is nothing to run on (the
# cores the reservation could not get, the free docker networks); the Runner tries again later.
LIVE_CAPACITY = ("whole_cores", "networks")
CHECK_CATEGORY = {
    "backend_certified": "certification",
    "release_frozen": "certification",        # an official Run plays frozen releases only; a dev Run plays candidates
    "task_package": "topology",               # the package the world runs matches the Task's lock (another package
    "seats": "topology",                      # is another Task: never waived)
    "isolation": "isolation",
    "no_internet": "no_internet",
    "observation_whitelist": "observation_whitelist",
    "collect": "evidence_sealing",            # every evidence file collected, then sealed by the Runner
    "whole_cores_capability": "resource_shape",
    "seat_cpuset": "resource_shape",
    "gpus": "resource_shape",
    "gpu_model": "gpu_model",
    "memory": "resource_shape",
    "whole_cores": "resource_shape",
    "host_capacity": "topology",              # the Task needs more whole cores than this host has: never waived
    "networks": "network_capacity",
    "snapshot_support": "snapshot",
    "snapshot_quota": "snapshot",
    "carry_in_present": "snapshot",
    "service_guarantee": "certification",     # part of the backend's certification: dev may waive it
    "long_running_harness": "harness",
    "seat_adapters": "harness",
    "harbor_pinned_fork": "harness",
    "termination_bounds": "timing",           # spec1021/deadline (#280): an official Run needs the Task's worst-case
    #                                           bound; a dev Run only warns (the row stays ok), never a waiver
    "site_reachable": "topology",             # ApptainerBackend: its site answers and runs a container with no network
    "job_time_limit": "resource_shape",       # ApptainerBackend under a scheduler: the job's time covers the bound
    "gpu_driver": "resource_shape",           # ApptainerBackend: the site's NVIDIA driver is new enough (also checked
    #                                           inside every GPU seat at provisioning, never waived there)
}
PREFIX_CATEGORY = (("image.", "topology"), ("build_context.", "topology"), ("launch.", "harness"), ("seat_spec.", "topology"),
                   ("credentials.", "harness"), ("carry.", "snapshot"), ("egress.", "harness"))
assert not set(WAIVABLE_CATEGORIES) & set(NEVER_WAIVED + NEVER_WAIVED_UNLISTED)
assert set(CHECK_CATEGORY.values()) | {c for _, c in PREFIX_CATEGORY} <= set(CATEGORIES)


def category_of(name: str) -> str:
    """The category of a pre-start check row (KeyError: an uncategorised check, which no backend may add)."""
    if name in CHECK_CATEGORY:
        return CHECK_CATEGORY[name]
    for prefix, cat in PREFIX_CATEGORY:
        if name.startswith(prefix):
            return cat
    raise KeyError(f"pre-start check {name!r} has no category (framework/backends/base.py CHECK_CATEGORY)")


def waivable(r: dict, mode: str) -> bool:
    """Whether an unmet row may be waived: dev mode, a waivable category, not live capacity."""
    return (mode == "dev" and not r.get("ok") and r.get("category") in WAIVABLE_CATEGORIES
            and r.get("name") not in LIVE_CAPACITY)


def unreadable_build_files(root: Path, limit: int = 5) -> list[str]:
    """Files (and directories) under a Task's build contexts that other users cannot read (or enter): an image built
    from them carries those permissions, and the container's non-root user cannot read the file (a clone made with a
    restrictive umask, e.g. 027 or 077). At most `limit` of them."""
    bad = []
    root = Path(root)
    if not root.is_dir():
        return bad
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames:
            if (os.stat(os.path.join(dirpath, n)).st_mode & 0o005) != 0o005:
                bad.append(os.path.relpath(os.path.join(dirpath, n), root) + "/")
        for n in filenames:
            q = os.path.join(dirpath, n)
            if not os.path.islink(q) and not os.stat(q).st_mode & 0o004:
                bad.append(os.path.relpath(q, root))
        if len(bad) >= limit:
            break
    return bad[:limit]


def make_build_context_readable(root: Path) -> None:
    """Give other users read (and directory search) permission on a Task's own build context, `<task>/environment/`:
    a generated, untracked directory whose modes the copy from a restrictive-umask clone carried along. Digests hash
    contents, never modes (framework/task/canon.py), so a Task's release is unchanged. Nothing outside `root` is
    touched; files this user does not own are left for the check to name."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        for n in dirnames + filenames:
            q = os.path.join(dirpath, n)
            try:
                if os.path.islink(q):
                    continue
                st = os.stat(q)
                want = st.st_mode | (0o055 if os.path.isdir(q) else 0o044)
                if os.path.isfile(q) and st.st_mode & 0o100:
                    want |= 0o011
                if want != st.st_mode:
                    os.chmod(q, want & 0o7777)
            except OSError:
                continue


def build_context_remedy(bad: list[str], ctx: Path | str | None = None) -> str:
    where = str(ctx) if ctx else "tasks/ build/tasks/"
    return (f"{len(bad)}+ file(s) of the Task's build context are not readable by other users (e.g. "
            f"environment/{bad[0]}): the image would carry those permissions and its non-root user could not read "
            f"them. Run `chmod -R a+rX {where}` (the build context only, never a directory that holds credentials), "
            "or clone with umask 022")


def host_capacity_problem(seats: int, seat_cpus: int, world_cpus: int, platform_cpus: int, tpc: int,
                          host_cores: int) -> str | None:
    """One sentence when the Task's whole-core reservation cannot fit this host at all (not just now): the cores
    and vCPUs it needs against those the host has. None when it fits (it may still wait for busy cores)."""
    tpc = max(1, int(tpc))
    need = seats * -(-seat_cpus // tpc) + -(-world_cpus // tpc) + -(-platform_cpus // tpc)
    if need <= host_cores:
        return None
    return (f"this Task needs {need} whole cores ({need * tpc} vCPUs: {seats} seat(s) of {seat_cpus}, the world "
            f"{world_cpus}" + (f", the platform seat {platform_cpus}" if platform_cpus else "") + f"); this host has "
            f"{host_cores} ({host_cores * tpc} vCPUs). Run it on a larger host (EO_POOL=off skips the reservation, "
            "for tests only: the match would not keep real time)")


def finish_row(r: dict, mode: str) -> dict:
    """A row with its category and the waiver the rule allows (and no other: a `waived` set elsewhere is dropped)."""
    r["category"] = category_of(r["name"])
    r.pop("waived", None)
    if waivable(r, mode):
        r["waived"] = True
    return r


def verdict_of(rows: list, mode: str) -> str:
    """accept when every row is met or waived by the rule (every row re-finished: a backend cannot waive more)."""
    for r in rows:
        finish_row(r, mode)
    return "accept" if all(r["ok"] or r.get("waived") for r in rows) else "refuse"


def declared_service_guarantees(kind: str) -> list[dict]:
    """The legal full-load test results declared for this host (backend-capability service_guarantees): the JSON list
    in $EO_SERVICE_GUARANTEES, else ~/.config/eo/service_guarantees.json, rows {backend: compose | harbor | "*", sport,
    slowdown, seats, result: pass | fail, report, task?}; [] without one. Kept outside the repository like the official
    host roster (framework/run/admission.py). The service guarantee is part of the backend's certification (category
    certification), so a host without a passing row for a Task's sport, slowdown and seats runs no official match of
    it; a dev Run waives the row (recorded, the result unofficial)."""
    f = Path(os.environ.get("EO_SERVICE_GUARANTEES") or Path.home() / ".config" / "eo" / "service_guarantees.json")
    try:
        rows = json.loads(f.read_text()) if f.is_file() else []
    except (OSError, ValueError):
        return []
    keep = ("sport", "slowdown", "seats", "result", "report", "task")
    return [{k: r[k] for k in keep if k in r} for r in rows if isinstance(r, dict)
            and r.get("backend", "*") in ("*", kind) and {"sport", "seats", "result", "report"} <= set(r)]


def declared_certification(kind: str, backend_id: str | None = None) -> str | None:
    """The certification id declared for this backend on this host (backend-capability certification.id): the JSON
    list in $EO_BACKEND_CERTIFICATIONS, else ~/.config/eo/certifications.json, rows {backend: compose | harbor |
    apptainer | "*", backend_id?: one backend id (e.g. apptainer-<site>-<scheduler>), id, report}; the first row of
    this kind (and of this backend id, when the row names one) gives the id; None without one. Kept outside the
    repository like the official host roster and the service guarantees: who certified the host, and against what,
    is the operator's record (report). A backend given an explicit certification keeps it."""
    f = Path(os.environ.get("EO_BACKEND_CERTIFICATIONS") or Path.home() / ".config" / "eo" / "certifications.json")
    try:
        rows = json.loads(f.read_text()) if f.is_file() else []
    except (OSError, ValueError):
        return None
    for r in rows if isinstance(rows, list) else []:
        if not (isinstance(r, dict) and r.get("id") and r.get("report")):
            continue
        if r.get("backend", "*") not in ("*", kind):
            continue
        if r.get("backend_id") and r["backend_id"] != backend_id:
            continue
        return str(r["id"])
    return None


def gpu_class_matches(want: str, name: str) -> bool:
    """A GPU device name is of the TaskSpec's gpu_class: "<model>" ("rtx4090" for "NVIDIA GeForce RTX 4090") or
    "<model>/mig-<profile>" (the official class "rtxpro6000/mig-2g.48gb+gfx": half an RTX PRO 6000, one
    MIG instance; gpu_models() names a MIG instance "<GPU name> MIG <profile>"). With a profile only an instance of
    that profile matches: a whole card, or another slice, is not of the class."""
    import re  # noqa: PLC0415
    norm = lambda x: re.sub(r"[^a-z0-9]", "", str(x).lower())  # noqa: E731
    model, _, profile = str(want).partition("/")
    n = norm(name)
    if not norm(model) or norm(model) not in n:
        return False
    if not profile:
        return True
    mig = re.search(r"\bMIG\s+(\S+)", str(name))
    if not mig:
        return False
    want_p, have_p = str(profile).removeprefix("mig-"), mig.group(1)
    if "+" in have_p or "+" not in want_p:
        return norm(want_p) == norm(have_p)
    # `nvidia-smi -L` names an instance by its base profile ("MIG 2g.48gb" for the RTX PRO 6000 halves, 10-31), not
    # its "+gfx" variant: the base must agree; the graphics part is not visible in the listing
    return norm(want_p.split("+", 1)[0]) == norm(have_p)


class Backend(abc.ABC):
    kind = "abstract"
    version = "0.0.0"
    delivers_series_feed = True      # puts a persistent seat's series feed at SERIES_DIR (and waits for the world's
    #                                  series video after the match: await_series_video)

    def __init__(self, backend_id: str | None = None, certification: str | None = None):
        self.backend_id = backend_id or f"{self.kind}-{_host()}"
        # the operator's declared certification of this host's backend (declared_certification) unless one is given
        self.certification = certification or declared_certification(self.kind, self.backend_id)

    def descriptor(self) -> dict:
        return {"id": self.backend_id, "kind": self.kind, "version": self.version, "certification": self.certification}

    def executes_here(self) -> bool:
        """True when the match runs on this machine (its load and GPUs are the Run's admission check,
        framework/run/admission.py); a backend that runs it on a scheduler's node or a remote host says False."""
        return True

    # ---------------------------------------------------------------- the contract
    @abc.abstractmethod
    def capabilities(self) -> dict: ...

    def launchable(self, entry) -> str | None:
        """None when this backend can launch the entry, else why not."""
        return None

    def check(self, run_id: str, request: dict, entries: dict, reserve: bool = True, task=None,
              mode: str = "official", carry_in: dict | None = None) -> dict:
        """The eo-preflight/1 record. Compares the request with the capabilities and the live capacity; every row
        carries its category (CHECK_CATEGORY). official mode: any unmet check refuses (never a degraded match); dev
        mode: an unmet row of a WAIVABLE_CATEGORIES category is waived (recorded, the result unofficial), any other
        refuses (decided 10-21, fwspec decision 7). On accept the whole cores (and GPUs) are reserved in the shared
        pool ledger under the Run's slug until release()."""
        cap = self.capabilities()
        c = cap["capabilities"]
        rows = []

        def row(name, need, offer, ok):
            rows.append(finish_row({"name": name, "need": need, "offer": offer, "ok": bool(ok)}, mode))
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
                row(f"image.{name}", want, have or f"absent on this host: pull or build the image first (the Task's "
                    f"tag; or load the pinned image by its ID: ssh <a host that has it> docker save {want} | docker "
                    "load), then start again", bool(have) and digest_matches(want, have))
        if task is not None and isinstance(getattr(task, "taskspec", None), dict) and \
                task.taskspec.get("schema") == "eo-taskspec/1":
            from framework.task.release import bounds_problem  # noqa: PLC0415
            why = bounds_problem(task.taskspec)       # decided 10-21: an official Run needs the worst-case bound;
            row("termination_bounds", "finite (wall_cap_s = ceil(1.05 x wall_bound_s))",   # a dev Run only warns
                "yes" if why is None else (why if mode == "official" else f"warning (dev): {why}"[:240]),
                why is None or mode != "official")
        row("seats", request["seats"], c["max_seats"], request["seats"] <= c["max_seats"])
        # the never-waived capabilities (decision 7): isolation, no internet, the observation whitelist (the seat
        # reaches the world only through the Host's seat API, which applies it), evidence sealing (collect)
        iso = c.get("isolation") or {}
        row("isolation", "isolated seat network, no route between seats",
            f"{iso.get('seat_network')}, cross_seat {iso.get('cross_seat')}",
            iso.get("seat_network") == "isolated" and iso.get("cross_seat") == "deny")
        row("no_internet", "no internet after the install (play: world and gateway only)",
            f"egress after install: {iso.get('egress_after_install')}", iso.get("egress_after_install") == "cut")
        topo = c.get("topology") or {}
        row("observation_whitelist", "the seat reads the world only through the Host's seat API (its whitelist)",
            f"world {topo.get('world')}, seat_auth {c.get('seat_auth')}",
            topo.get("world") == 1 and c.get("seat_auth") in ("address", "token"))
        if request.get("whole_cores"):
            row("whole_cores_capability", True, c["cpu"]["whole_cores"], c["cpu"]["whole_cores"])
        if request["per_seat"]["gpus"]:
            row("gpus", request["per_seat"]["gpus"] * request["seats"], c["gpu"]["max_per_match"],
                request["per_seat"]["gpus"] * request["seats"] <= c["gpu"]["max_per_match"])
            want = ((getattr(task, "taskspec", None) or {}).get("seat_resources") or {}).get("gpu_class") \
                if task is not None else None
            if want:
                names = self.gpu_models()
                row("gpu_model", want, ", ".join(names) or "unknown",
                    bool(names) and all(gpu_class_matches(want, n) for n in names))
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
            f"pass ({have[0]['report']})" if have else "no full-load certificate registered on this host "
            "($EO_SERVICE_GUARANTEES or ~/.config/eo/service_guarantees.json; part of the backend's certification: "
            "an official Run requires it, a dev Run waives it)", bool(have))
        if task is not None and getattr(self, "builds_images", True):
            make_build_context_readable(Path(task.path) / "environment")     # its own generated context only
            bad = unreadable_build_files(Path(task.path) / "environment")
            row("build_context.readable", "every file readable by other users (the containers' non-root user)",
                "ok" if not bad else build_context_remedy(bad, Path(task.path) / "environment"), not bad)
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
        if os.environ.get("EO_POOL") != "off" and reserve:   # a host too small for the Task: no wait will help
            plat0 = (platform_vcpu(getattr(task, "taskspec", None), request.get("level"))
                     or compose_platform_vcpu(task)) if task is not None else 0
            cap = host_capacity_problem(request["seats"], seat_cpus, int(request["world"]["cpus"]), int(plat0 or 0),
                                        tpc, len(alloc.PA.topology()))
            if cap:
                row("host_capacity", need_cores, cap, False)
                ok_so_far = False
        if os.environ.get("EO_POOL") == "off":          # tests and dry runs only: no reservation, compose defaults
            row("whole_cores", need_cores, "not reserved (EO_POOL=off)", True)
        elif ok_so_far and reserve:
            try:
                gpu_seats = [s for s in entries if request["per_seat"]["gpus"] > 0]
                # the platform seat: its Run's level's size (core 0.5.13: by_level), else the task's
                plat = platform_vcpu(getattr(task, "taskspec", None), request.get("level")) or \
                    compose_platform_vcpu(task)        # a task whose TaskSpec does not size it: its compose's
                env = alloc.reserve(ids.slug(run_id), {s: seat_cpus for s in entries},
                                    request["world"]["cpus"], gpu_seats, platform=plat)
                cpusets = {"world": env.get("RCB_SIM_CPUS")}
                cpusets.update({s: env.get(f"RCB_POOL_CPUS_{s}") for s in entries})
                reservation = {"host": _host(), "cpusets": cpusets,
                               "gpu": {s: env[f"RCB_POOL_GPU_{s}"] for s in entries if f"RCB_POOL_GPU_{s}" in env}
                               or None, "networks": request["networks"], "until": "release",
                               "key": ids.slug(run_id), "env": env}
                row("whole_cores", need_cores, need_cores, True)
            except alloc.NoRoom as e:                  # whole: it names who holds the cores
                row("whole_cores", need_cores, str(e)[:1500], False)
        result = verdict_of(rows, mode)
        if result == "refuse" and reservation:
            alloc.release(reservation["key"])
            reservation = None
        return {"schema": "eo-preflight/1", "run_id": run_id, "mode": mode, "backend_id": self.backend_id,
                "request": {k: request[k] for k in ("seats", "per_seat", "world", "networks", "snapshot",
                                                     "wall_cap_s", "service_guarantee")},
                "checks": rows, "result": result, "reservation": reservation}

    def gpu_models(self) -> list[str]:
        """The device names of this host's allocatable GPU units (tools/pool_alloc.py gpus; [] without GPUs): a GPU
        in MIG mode gives one name per MIG instance, "<GPU name> MIG <profile>" (the unit a seat gets:
        gpu_class_matches)."""
        from framework.run import alloc  # noqa: PLC0415
        return [str(g["name"]) for g in alloc.PA.gpus() if g.get("name")]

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

    def world_final(self, h) -> dict | None:
        """The world's final.json as it is now (the Host rewrites it every second while the match runs); None when the
        backend cannot read it."""
        return None

    def live_metrics(self, h) -> dict:
        """Integrity readings while the match runs: the Host's integrity block (world_lag_max_s, ...) and
        `model_access` {seat: {lost_s, gateway_s, provider_s, unknown_s}} from the live gateway logs; {} when the
        backend cannot read them yet. The Runner's monitor (framework/run/monitor.py) compares them with the Task's
        tolerance. `heartbeat` is the Host's beat (heartbeat_of), with `node` when a controller next to the world
        judged it there (its own clock: host_s / world_s, how long the Host has not beaten / the world not stepped,
        worst_s the longest such stall so far). A backend that cannot reach the match raises TransportFault (no
        reading at all from a backend that can always reach it, {}: the world's container frozen or gone)."""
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

    def retry_collect(self, run_dir) -> dict:
        """`eo collect RUN`: the transfers a remote backend's collect could not finish, again, from the remote run
        directory it kept (ApptainerBackend). {collected, failed, carry_out: {seat: snapshot record}, removed,
        remote_kept}. A backend that runs on this machine keeps nothing."""
        raise BackendError(f"{self.kind}: this backend keeps no remote run directory to collect from")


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
out["internet"] = conn("1.1.1.1", 53) or conn("8.8.8.8", 53)   # public resolvers; public-clean: allow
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
    """The carry-out snapshot of one stopped seat: its include paths without the declared
    credential paths and without what the harness reinstalls (skip: its program, package caches), size-capped, into
    the content-addressed store; carry/<seat>.out.json and the manifest as evidence. Shared by ComposeBackend and
    HarborBackend."""
    return snapshot_streams(plan, events, seat, container_streams(cid, include), include, exclude, home, run_dir,
                            skip=skip)


def snapshot_streams(plan: Plan, events: EventLog, seat: str, streams: list, include: list, exclude: list, home: str,
                     run_dir: Path, skip: list | None = None) -> dict:
    """snapshot_seat from the seat's root streams [(seat path, tar bytes or binary file of `docker cp <path> -`)]
    however the backend read them (ApptainerBackend: packed on the node, framework/backends/apptainer_node/
    carry_node.py)."""
    from framework.run import carry  # noqa: PLC0415
    tmp = Path(run_dir) / "carry" / f"{seat}.out.tar"
    man = carry.build(streams, exclude, tmp, cap=plan.snapshot_cap, skip=skip or ())
    rec = {k: man[k] for k in ("digest", "bytes", "files", "excluded", "reinstallable", "over_cap", "cap")}
    rec.update(include=include, exclude=exclude, skip=list(skip or []), home=home, taken_at=ids.utc_now())
    plan.snapshot_store.put(tmp, man, plan.run_id, seat)        # taken over the cap too (kept, never carried)
    if man["over_cap"]:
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
        """{seat: model_access}, with `credential_failures` (framework/run/monitor.py) for a seat whose first calls
        failed for its credentials (the monitor's early stop) and `auth_streak` for a seat whose latest calls did (the
        monitor's whole-session stop, seat_auth_breach)."""
        from framework.judge import gateway  # noqa: PLC0415
        from framework.run.monitor import auth_streak, credential_failures  # noqa: PLC0415
        self.poll()
        out = {}
        for s, r in self.records.items():
            if r:
                out[s] = gateway.model_access(r)
                cf = credential_failures(r)
                if cf:
                    out[s]["credential_failures"] = cf
                st = auth_streak(r)
                if st:
                    out[s]["auth_streak"] = st
        return out


def model_seats(plan) -> list:
    """The seats whose entries call a model (every entry but the built-in players)."""
    return [s for s, ev in (plan.entries or {}).items() if not getattr(ev, "builtin", False)]


def giveback_extension_s(final) -> float:
    """How much later the Host's own wall cap comes for the preparation give-back (core 0.5.34):
    final.json prep_giveback.extension_s, the largest seat's give-back (0 without one). A backend's wall-cap fallback
    (t0 + wall_cap_s + its margin) moves by it."""
    gb = (final or {}).get("prep_giveback") if isinstance(final, dict) else None
    v = gb.get("extension_s") if isinstance(gb, dict) else None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0.0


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
