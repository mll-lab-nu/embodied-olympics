"""The Runner's view of a Task release (fwspec task-release / task-lock).

The Runner needs from a Task: its release digest (the formal identity), whether that release is frozen, the slot
structure (entrant seats, sides, platform opponents, first-mover choices), the public dev seeds, the seat resources and
time caps (the capability contract), the images to check at the start, and the package directory a backend runs.

Release resolution belongs to the Task package (framework/task). Until it lands this module computes the release itself,
by the rule of task-release.schema.yaml:
    d_spec = sha256(JCS(taskspec.json)), d_inst = sha256(instruction.md bytes), d_lock = sha256(JCS(lock - provenance))
    release = sha256(JCS({"schema": "eo-task-release/1", "taskspec": d_spec, "instruction": d_inst, "lock": d_lock}))
with the task's manifest.lock.json when it has one, else a STUB lock (`stub: true`): the images by tag and the
package tree digest (the per-task core copy is what freezes a task today). A stub release is never `frozen`, so its
results are unofficial. Hook: when framework.task exposes resolve_release(ref) the Runner uses it instead (the cross-package
interface).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import canon

REPO = Path(__file__).resolve().parents[2]
try:
    import tomllib
except ModuleNotFoundError:                       # python 3.10: tomli reads the same TOML
    import tomli as tomllib                       # type: ignore[no-redef]

SIZE = re.compile(r"^\s*([0-9.]+)\s*([kKmMgGtT])?(i?[bB])?\s*$")


def size_bytes(v) -> int | None:
    """'12g' / '16GiB' / 4096 (MB in task.toml) / '512m' -> bytes."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    m = SIZE.match(str(v))
    if not m:
        return None
    mult = {None: 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}[(m.group(2) or "").lower() or None]
    return int(float(m.group(1)) * mult)


def size_text(n: int | None) -> str | None:
    """bytes -> '16GiB' / '512MiB' (common.schema.yaml Size)."""
    if n is None:
        return None
    for unit, mult in (("TiB", 1 << 40), ("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= mult and n % mult == 0:
            return f"{n // mult}{unit}"
    return f"{round(n / (1 << 20), 1)}MiB"


def load_toml(p: Path) -> dict:
    return tomllib.loads(Path(p).read_text())


def load_yaml_compose(p: Path) -> dict:
    """The generated compose file (JSON-compatible YAML subset is not guaranteed): PyYAML when present, else
    `docker compose config` is the caller's business; here a small reader of the keys the Runner needs."""
    try:
        import yaml  # type: ignore
        return yaml.safe_load(Path(p).read_text()) or {}
    except ImportError:
        return _mini_compose(Path(p).read_text())


def _mini_compose(text: str) -> dict:
    """services.<name>.{image, cpus, mem_limit, cpuset, build} of a generated compose file (two-space indents)."""
    out: dict = {"services": {}}
    svc = None
    section = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        ind = len(line) - len(line.lstrip())
        s = line.strip()
        if ind == 0:
            section = s.rstrip(":")
            svc = None
            continue
        if section == "services" and ind == 2 and s.endswith(":"):
            svc = out["services"].setdefault(s[:-1], {})
            continue
        if section == "services" and svc is not None and ind == 4 and ":" in s:
            k, _, v = s.partition(":")
            v = re.sub(r"\s+#.*$", "", v).strip().strip('"')      # an inline comment is not part of the value
            if k in ("image", "cpus", "mem_limit", "cpuset", "pids_limit"):
                svc[k] = v
            elif k == "build":
                svc["build"] = v or {"context": "."}
    return out


@dataclass
class TaskView:
    """What the Runner and the backends read of one Task release."""
    key: str
    path: Path                       # the package directory a backend runs (Harbor format today)
    schema: str                      # ro-taskspec/1 (generator gen-1) or eo-taskspec/1
    taskspec: dict
    release: str                     # sha256:... the Task release digest
    status: str                      # candidate | frozen | withdrawn
    preimage: dict
    lock: dict
    lock_source: str                 # manifest.lock.json | stub | framework.task
    sport: str
    format: str
    protocol: str                    # realtime | turn
    seats: list = field(default_factory=list)          # entrant seats, in order
    sides: dict = field(default_factory=dict)          # seat -> side
    platform_sides: list = field(default_factory=list)  # [{"side", "category"}]
    first_choices: list = field(default_factory=list)
    dev_seeds: list = field(default_factory=list)
    seed_cell: str | None = None
    hidden_cells: list = field(default_factory=list)
    services: dict = field(default_factory=dict)       # seat -> compose service of its container
    per_seat: dict = field(default_factory=dict)       # {"cpus", "memory" (bytes), "gpus", "pids", "disk"}
    world: dict = field(default_factory=dict)          # {"cpus", "memory" (bytes)}
    pool: bool = False               # the compose pins each seat's containers to one cpuset (RCB_POOL_CPUS_<seat>)
    gpu_seats: list = field(default_factory=list)
    wall_cap_s: float = 7200.0
    grace_s: float = 120.0
    prepare_s: float | None = None
    slowdown: float | None = None
    images: dict = field(default_factory=dict)         # {"official_runtime": tag or digest ref, "seat_runtime": build dir}
    continuity: tuple = ("fresh", "persistent")
    verified: dict | None = None     # the Task package's check at the start (framework.task.verify report)
    snapshot_quota: int = 20 << 30   # bytes: the persistent snapshot cap, the same for every entrant (decision 9)
    cpu_unit: str = "thread"         # per_seat cpus counts logical CPUs, handed out on whole cores (10-20 decision:
    #                                  the Judge compares len(cpuset)); EO_CPU_UNIT=core reserves physical cores

    @property
    def draw_after(self) -> str | None:
        """TaskSpec scoring.draws.after (core 0.5.2): the Task can end in a draw where a fixture allows it."""
        return (((self.taskspec or {}).get("scoring") or {}).get("draws") or {}).get("after")

    @property
    def side_ids(self) -> list:
        out = []
        for s in self.seats:
            if self.sides.get(s, s) not in out:
                out.append(self.sides.get(s, s))
        return out + [p["side"] for p in self.platform_sides if p["side"] not in out]

    def requirements(self, persistent: bool = False) -> dict:
        """The capability contract this Task asks of a backend (eo-preflight/1 request)."""
        n = len(self.seats)
        return {"seats": n,
                "per_seat": {"cpus": int(self.per_seat.get("cpus") or 1),
                             "memory": size_text(self.per_seat.get("memory")) or "4GiB",
                             "gpus": int(self.per_seat.get("gpus") or 0),
                             "disk": size_text(self.per_seat.get("disk")) or "20GiB"},
                "world": {"cpus": int(float(self.world.get("cpus") or 1)),
                          "memory": size_text(self.world.get("memory")) or "8GiB"},
                "networks": 2 * n + 1, "snapshot": bool(persistent), "wall_cap_s": float(self.wall_cap_s),
                "service_guarantee": {"sport": self.sport, "slowdown": self.slowdown, "seats": n},
                "whole_cores": bool(self.pool),
                **({"snapshot_quota": int(self.snapshot_quota)} if persistent else {})}


# ------------------------------------------------------------------ locating and reading a task package
def task_dirs() -> list[Path]:
    roots = [REPO / "tasks", REPO / "build" / "tasks"]
    extra = os.environ.get("EO_TASK_PATH", "")
    roots += [Path(p) for p in extra.split(os.pathsep) if p]
    return [r for r in roots if r.is_dir()]


def locate(ref: str | Path) -> Path:
    """A task directory from a path or a task key (tasks/<key>, build/tasks/<key>, $EO_TASK_PATH)."""
    p = Path(ref)
    if p.is_dir() and ((p / "task.toml").is_file() or (p / "taskspec.json").is_file()):
        return p.resolve()
    key = str(ref).split("@", 1)[0]
    for root in task_dirs():
        if (root / key).is_dir():
            return (root / key).resolve()
    for root in task_dirs():                      # a gen-2 Task by its task_key (its directory keeps the old id)
        from framework.task import listing  # noqa: PLC0415  (the one Tasks lister: no dot-entry)
        for f in (d / "taskspec.json" for d in listing.task_dirs(root, need="taskspec.json", variants=True)):
            if (canon.read_json(f, {}) or {}).get("task_key") == key:
                return f.parent.resolve()
    if _generated.get(key) is None and re.fullmatch(r"[a-z0-9][a-z0-9_-]{2,120}", key):
        _generated[key] = _generate_ensure(key)[0]      # a generated sport's task not written yet (build/tasks)
        if _generated[key]:
            return locate(ref)
    raise FileNotFoundError(f"no task {ref!r} (tasks/, build/tasks/, $EO_TASK_PATH)")


_generated: dict = {}


def _taskspec_file(d: Path) -> Path:
    for p in (d / "taskspec.json", d / "environment" / "sim" / "taskspec.json", d / "tests" / "taskspec.json"):
        if p.is_file():
            return p
    raise FileNotFoundError(f"{d}: no taskspec.json")


def stub_lock(d: Path, key: str, d_spec: str, d_inst: str, images: dict) -> dict:
    """The lock of a package without manifest.lock.json: images by tag (not frozen) and the package tree digest."""
    pkg = {}
    for sub in ("environment", "tests", "solution"):
        if (d / sub).is_dir():
            pkg[sub] = canon.tree_digest(d / sub)
    if (d / "task.toml").is_file():
        pkg["task.toml"] = canon.file_digest(d / "task.toml")
    return {"schema": "eo-task-lock/1", "stub": True, "task_key": key,
            "taskspec": {"path": "taskspec.json", "digest": d_spec},
            "instruction": {"path": "instruction.md", "digest": d_inst},
            "artifacts": {"official_runtime": {"ref": images.get("official_runtime"), "digest": None},
                          "seat_runtime": {"ref": "build:environment/seat", "digest": pkg.get("environment")}},
            "package": pkg}


def release_of(d_spec: str, d_inst: str, lock: dict) -> tuple[str, dict]:
    pre = {"taskspec": d_spec, "instruction": d_inst, "lock": canon.digest(canon.without(lock, "provenance"))}
    return canon.digest({"schema": "eo-task-release/1", **pre}), pre


def _contract(d: Path) -> dict:
    return canon.read_json(d / "tests" / "contract.json", {}) or {}


def _compose_resources(d: Path, seats: list, services: dict) -> tuple[dict, dict, bool, list, str | None]:
    f = d / "environment" / "docker-compose.yaml"
    if not f.is_file():
        return {}, {}, False, [], None
    text = f.read_text()
    comp = load_yaml_compose(f)
    svcs = comp.get("services") or {}
    world = svcs.get("sim") or {}
    per = {"cpus": None, "memory": 0, "gpus": 0, "pids": 0}
    first = seats[0] if seats else "A"
    group = [services.get(first, "main")] + [n for n in svcs if n.endswith("_" + first.lower())
                                              and n.split("_")[0] in ("practice", "skill", "ctrl")]
    for n in group:
        s = svcs.get(n) or {}
        per["memory"] += size_bytes(s.get("mem_limit")) or 0
        per["pids"] += int(s.get("pids_limit") or 0)
        c = s.get("cpus")
        if c is not None:
            per["cpus"] = max(per["cpus"] or 0, float(c))
    pool = "RCB_POOL_CPUS_" in text
    gpu_seats = sorted(set(re.findall(r"RCB_POOL_GPU_([A-Z0-9]+):-", text)))
    return (per, {"cpus": world.get("cpus"), "memory": size_bytes(world.get("mem_limit"))}, pool, gpu_seats,
            world.get("image"))


def view(ref: str | Path, task_package=None) -> TaskView:
    """The TaskView of a task package (a path or key; `key@sha256:...` pins the release: a mismatch raises)."""
    want = str(ref).split("@", 1)[1] if "@" in str(ref) else None
    d = locate(ref)
    spec_file = _taskspec_file(d)
    spec = canon.read_json(spec_file)
    if not isinstance(spec, dict):
        raise ValueError(f"{spec_file}: not a JSON object")
    schema = spec.get("schema", "ro-taskspec/1")
    key = spec.get("task_key") or spec.get("id") or d.name
    tt = load_toml(d / "task.toml") if (d / "task.toml").is_file() else {}
    contract = _contract(d)
    services = {s["name"]: s["service"] for s in tt.get("seats", []) if "name" in s and "service" in s}
    if schema.startswith("eo-taskspec/"):
        tv = _from_eo_spec(d, key, spec, services)
    else:
        tv = _from_ro_spec(d, key, spec, tt, contract, services)
    d_spec = canon.digest(spec)
    inst = d / "instruction.md"
    d_inst = canon.bytes_digest(inst.read_bytes().replace(b"\r\n", b"\n")) if inst.is_file() else canon.digest(None)
    lock_file = d / "manifest.lock.json"
    if lock_file.is_file():
        lock, src = canon.read_json(lock_file, {}), "manifest.lock.json"
    else:
        lock, src = stub_lock(d, key, d_spec, d_inst, tv.images), "stub"
    release, pre = release_of(d_spec, d_inst, lock)
    status = "candidate"
    rel_file = d / "release.json"                    # a frozen release record (task-release.schema.yaml)
    rel = canon.read_json(rel_file, {}) if rel_file.is_file() else {}
    if rel.get("release") == release and rel.get("status") in ("frozen", "withdrawn") and src != "stub":
        status = rel["status"]
    tv.release, tv.status, tv.preimage, tv.lock, tv.lock_source = release, status, pre, lock, src
    tv.snapshot_quota = snapshot_quota_of(spec)
    if want and want != release:
        raise ValueError(f"task {key}: the package's release is {release}, the reference pins {want}")
    return tv


def _from_ro_spec(d: Path, key: str, spec: dict, tt: dict, contract: dict, services: dict) -> TaskView:
    fmt = spec.get("format") or contract.get("format") or ""
    seats = list(spec.get("seats") or contract.get("formats", {}).get(fmt, {}).get("seats") or ["A"])
    sides = dict(spec.get("sides") or {s: s for s in seats})
    fmt_decl = (contract.get("formats") or {}).get(fmt) or {}
    platform = []
    if fmt_decl.get("opponent"):                       # a scripted opponent in the world: a platform side
        taken = set(sides.values())
        pside = next(x for x in ("B", "C", "D", "O") if x not in taken)
        platform.append({"side": pside, "category": fmt_decl.get("opponent_name") or "scripted opponent",
                         "levels": fmt_decl.get("levels") or []})
    first = list(fmt_decl.get("first") or sorted(set(sides.values())))
    official = contract.get("official") or {}
    dev = [int(x) for x in official.get("seeds") or []]
    hidden = sorted(((official.get("hidden_seeds") or {}).get("cells") or {}).keys()) \
        if isinstance((official.get("hidden_seeds") or {}).get("cells"), dict) else []
    res = spec.get("resource") or {}
    per, world, pool, gpu_seats, image = _compose_resources(d, seats, services)
    if res.get("cpus"):
        per["cpus"] = res["cpus"]
    per["gpus"] = int(res.get("gpus") or 0)
    if res.get("memory") and not per.get("memory"):
        per["memory"] = size_bytes(res["memory"])
    timing = spec.get("timing") or {}
    agent_timeout = float(((tt.get("agent") or {}).get("timeout_sec")) or 7200)
    opts = spec.get("options") or {}
    proto = "turn" if "turn" in str(spec.get("protocol", "")) else "realtime"
    return TaskView(key=key, path=d, schema=spec.get("schema", "ro-taskspec/1"), taskspec=spec, release="",
                    status="candidate", preimage={}, lock={}, lock_source="", sport=spec.get("sport", ""),
                    format=fmt, protocol=proto, seats=seats, sides=sides, platform_sides=platform,
                    first_choices=first, dev_seeds=dev, seed_cell=spec.get("seed_cell"), hidden_cells=hidden,
                    services=services or {s: ("main" if len(seats) == 1 else f"seat_{s.lower()}") for s in seats},
                    per_seat=per, world=world, pool=pool, gpu_seats=gpu_seats, wall_cap_s=agent_timeout,
                    grace_s=float(os.environ.get("EO_GRACE_S", "120")), prepare_s=timing.get("prepare_s"),
                    slowdown=opts.get("timing.slowdown"),
                    images={"official_runtime": image, "seat_runtime": "environment/seat"})


def _from_eo_spec(d: Path, key: str, spec: dict, services: dict) -> TaskView:
    slots = spec.get("slots") or {}
    seats, sides, platform = [], {}, []
    for side in slots.get("sides") or []:
        if side.get("kind") == "entrant":
            for s in side.get("seats") or []:
                seats.append(s["id"])
                sides[s["id"]] = side["id"]
        else:
            ctl = side.get("controller") or {}
            platform.append({"side": side["id"], "category": ctl.get("level") or ctl.get("kind") or "platform"})
    res = spec.get("seat_resources") or {}
    timing = spec.get("timing") or {}
    seeds = spec.get("seeds") or {}
    per = {"cpus": res.get("cpus"), "memory": size_bytes(res.get("memory")), "gpus": int(res.get("gpus") or 0),
           "pids": res.get("pids"), "disk": size_bytes(res.get("disk"))}
    comp_per, world, pool, gpu_seats, image = _compose_resources(d, seats, services)
    return TaskView(key=key, path=d, schema=spec["schema"], taskspec=spec, release="", status="candidate",
                    preimage={}, lock={}, lock_source="", sport=spec.get("sport", ""), format=spec.get("format", ""),
                    protocol=spec.get("protocol", "realtime"), seats=seats, sides=sides, platform_sides=platform,
                    first_choices=list((slots.get("first") or {}).get("choices") or sorted(set(sides.values()))),
                    dev_seeds=[int(x) for x in seeds.get("dev") or []], seed_cell=seeds.get("cell"),
                    hidden_cells=[seeds["cell"]] if seeds.get("cell") else [],
                    services=services or {s: f"seat_{s.lower()}" for s in seats}, per_seat=per, world=world,
                    pool=pool, gpu_seats=gpu_seats, wall_cap_s=float(timing.get("wall_cap_s") or 7200),
                    cpu_unit=os.environ.get("EO_CPU_UNIT") or "thread",
                    grace_s=float(timing.get("grace_s") if timing.get("grace_s") is not None else 120),
                    prepare_s=timing.get("prepare_s"), slowdown=timing.get("slowdown"),
                    images={"official_runtime": image, "seat_runtime": "environment/seat"},
                    continuity=(spec.get("continuity"),) if spec.get("continuity") else ("fresh", "persistent"))


def series_cap_default() -> int:
    """The persistent snapshot cap in bytes when the TaskSpec declares none: the Task package's one place for
    undecided items (framework/task/defaults.toml [series] snapshot_cap_gb, decision 9; the persistent instruction's
    Series section promises the same number), else 20 GiB."""
    try:
        from framework.task import defaults  # type: ignore  # noqa: PLC0415
        return int(float(defaults.get("series.snapshot_cap_gb")) * (1 << 30))
    except (ImportError, KeyError, TypeError, ValueError, OSError):
        return 20 << 30


def disk_warn_at() -> float:
    """The fraction of the persistent disk's soft cap at which `game status` warns (decided 10-21: 80 %; framework/
    task/defaults.toml [series] disk_warn_at), the same for every entrant."""
    try:
        from framework.task import defaults  # type: ignore  # noqa: PLC0415
        return float(defaults.get("series.disk_warn_at"))
    except (ImportError, KeyError, TypeError, ValueError, OSError):
        return 0.8


def snapshot_quota_of(spec: dict) -> int:
    """The snapshot cap of a persistent Task: its TaskSpec's seat_resources.disk (the workspace and home a seat may
    carry; 20GiB in the persistent TaskSpecs; 10-20 decision), else the Task package's default. A fresh TaskSpec's
    disk (40GiB, no quota) is not a snapshot cap: the default then."""
    spec = spec or {}
    q = size_bytes((spec.get("seat_resources") or {}).get("disk")) if spec.get("continuity") == "persistent" else None
    return int(q) if q else series_cap_default()


def _task_package():
    """framework.task's release and verify modules, or (None, None) before it is merged."""
    try:
        from framework.task import release as trel, verify as tver  # type: ignore  # noqa: PLC0415
        return trel, tver
    except ImportError:
        return None, None


def _generate_ensure(tid: str) -> tuple[bool, str]:
    """`tools/generate.py ensure TID` (TID = the task's directory name): write the task's package if the directory
    holds none or it does not match the lock, then check it; (ok, the generator's last words)."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415
    gen = REPO / "tools" / "generate.py"
    if not gen.is_file() or '["ensure"]' not in gen.read_text():
        return False, "this tools/generate.py has no `ensure` (gen-1)"
    r = subprocess.run([sys.executable, str(gen), "ensure", tid], capture_output=True, text=True, timeout=1800,
                       cwd=str(REPO))
    return r.returncode == 0, (r.stdout + r.stderr)[-400:]


def ensure_package(d: Path, key: str | None = None) -> None:
    """A gen-2 Task directory holds only the Task's own files in git (taskspec.json, instruction.md, manifest.json,
    manifest.lock.json, release.json); the Harbor package a backend runs is a build product: `tools/generate.py
    ensure <directory name>` writes it before a match, or rewrites one that does not match the lock (a package left
    by an older generation). The check at the start (Backend.check row task_package) verifies it again."""
    _, tver = _task_package()
    if (d / "task.toml").is_file() and (d / "environment").is_dir():
        if tver is None or tver.verify_package(d, check_images=False).get("ok"):
            return
    ok, said = _generate_ensure(d.name)
    if not ok or not (d / "task.toml").is_file():
        raise ValueError(f"task {key or d.name}: no package matching its lock; `generate.py ensure {d.name}` "
                         f"failed: {said}")


def resolve(ref: str | Path) -> TaskView:
    """The Task release a Fixture names. A gen-2 Task (manifest.lock.json next to taskspec.json) is resolved through
    the Task package when it is merged (framework.task.release: the release from the three files; its frozen status
    from the registry of frozen releases); a gen-1 task (the per-task core copy) through the stub of this module."""
    trel, _ = _task_package()
    d = locate(ref)
    gen2 = (d / "manifest.lock.json").is_file() and (d / "taskspec.json").is_file()
    if gen2:
        spec = canon.read_json(d / "taskspec.json", {}) or {}
        ensure_package(d, spec.get("task_key"))
    tv = view(ref)
    if gen2 and trel is not None:
        ident = trel.task_release(d)
        want = str(ref).split("@", 1)[1] if "@" in str(ref) else None
        if want and want != ident["release"]:
            raise ValueError(f"task {ident['task_key']}: the package's release is {ident['release']}, the reference "
                             f"pins {want}")
        tv.release, tv.preimage = ident["release"], ident["preimage"]
        tv.lock, tv.lock_source = canon.read_json(d / "manifest.lock.json", {}) or {}, "framework.task"
        rec = trel.lookup(tv.release)
        tv.status = (rec or {}).get("status") or "candidate"
    return tv


def verify_at_start(tv: TaskView, check_images: bool = True) -> dict | None:
    """The Task package's own check at the start of a match (framework.task.verify.verify_package: every component
    and the official image against the lock): None when the Task package is not merged or the task is gen-1."""
    _, tver = _task_package()
    if tver is None or not (tv.path / "manifest.lock.json").is_file():
        return None
    tv.verified = dict(tver.verify_package(tv.path, check_images=check_images), images_checked=bool(check_images))
    return tv.verified


def lock_images(tv: TaskView, started: dict) -> tuple[dict, dict]:
    """(the images as the lock pins them, the images as built) for the Run record's execution fingerprint. A gen-2
    lock pins the seat image by its build context ("build:environment/seat": a docker build is not reproducible), and
    the Task package's check at the start verified that context: the record then carries the context's digest (what
    the Judge compares with the lock) and the image built from it goes to `built`."""
    images, built = dict(started or {}), {}
    art = ((tv.lock or {}).get("artifacts") or {}) if isinstance(tv.lock, dict) and not tv.lock.get("stub") else {}
    for name, a in art.items():
        if name in images and str((a or {}).get("ref") or "").startswith("build:"):
            ver = tv.verified or {}
            ctx = (ver.get("components") or {}).get(name)
            if ver.get("ok") and ctx:
                built[name], images[name] = images[name], ctx
    return images, built


def hidden_ref(cell: str, index: int) -> str:
    """hidden-pool/<cell>/<i> (common.schema.yaml Seed): the cell lowercased (match/L1 -> match/l1)."""
    return f"hidden-pool/{cell.lower()}/{int(index)}"


def parse_hidden_ref(ref: str) -> tuple[str, int, int | None]:
    """(cell as the seed tools name it, index, level): hidden-pool/match/l1/3 -> ("match/L1", 3, 1)."""
    m = re.fullmatch(r"hidden-pool/([a-z0-9/_-]+)/([0-9]{1,4})", ref or "")
    if not m:
        raise ValueError(f"not a hidden seed reference: {ref!r}")
    cell, idx = m.group(1), int(m.group(2))
    lm = re.fullmatch(r"(.+)/l([0-9]+)", cell)
    if lm:
        return f"{lm.group(1)}/L{lm.group(2)}", idx, int(lm.group(2))
    return cell, idx, None


def hidden_seed_key(ref: str) -> tuple[int, int | None]:
    """The seed a hidden reference resolves to, as the Runner resolves it (tools/seeds.py resolve TASK INDEX
    [--level L]: the Task, the index as an integer and the level; the cell's name is not used). Two references with
    the same key are the same seed: hidden-pool/duel/1 and hidden-pool/duel/01 (and, on one Task, any other cell
    with index 1). ValueError for a reference the Runner cannot resolve."""
    _, idx, level = parse_hidden_ref(ref)
    return idx, level


def canonical_hidden_ref(ref: str) -> str:
    """hidden-pool/<cell lowercased>/<index without leading zeros> (ValueError when not a reference)."""
    cell, idx, _ = parse_hidden_ref(ref)
    return hidden_ref(cell, idx)


_REG_CELLS: dict = {}


def registered_cells(sport: str) -> list | None:
    """The cells of a sport's registered hidden seed set (tools/seeds.py registration: sport.toml
    [official.hidden_seeds] and the public commitments; never a seed), None when it has none or it cannot be read."""
    if sport not in _REG_CELLS:
        try:
            import importlib.util  # noqa: PLC0415
            import sys as _sys  # noqa: PLC0415
            tools = str(REPO / "tools")
            if tools not in _sys.path:
                _sys.path.insert(0, tools)
            spec = importlib.util.spec_from_file_location("_eo_seeds_tool", REPO / "tools" / "seeds.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            reg = mod.registration(sport)
            _REG_CELLS[sport] = sorted((reg or {}).get("cells") or {}) or None
        except Exception:  # noqa: BLE001  (no registration on this tree: the cell is checked by name only)
            _REG_CELLS[sport] = None
    return _REG_CELLS[sport]


def _fmt_level(cell: str) -> tuple[str, int | None]:
    m = re.fullmatch(r"(.+)/[lL]([0-9]+)", cell)
    return (m.group(1).lower(), int(m.group(2))) if m else (cell.lower(), None)


def resolve_hidden_cell(ref: str, task) -> tuple[tuple | None, str | None]:
    """((cell, index), None): the seed a reference binds on this Task, as the Runner resolves it (tools/seeds.py
    resolve TASK INDEX [--level L]: the Task's format, the reference's level and index; core/seeds.cell_of picks
    "<format>/L<level>" when registered, else "<format>"); or (None, why). The reference's format must be the Task's
    own (its declared seed cell without the level), and a Task whose cell names a level (e.g. racing/L2) plays
    that level only. A Task whose format the sport's seed registration lacks runs on public dev seeds only: refused. Two references with the same (cell, index) are one seed: duel/1, duel/01 and duel/l1/1 on a
    duel without levels."""
    try:
        cell, idx, level = parse_hidden_ref(ref)
    except ValueError:
        return None, f"{ref!r} is not a hidden seed reference (hidden-pool/<cell>[/l<level>]/<index of 1-4 digits>)"
    if task is None:
        return (cell.lower(), idx), None
    declared = [str(c) for c in (getattr(task, "hidden_cells", None) or
                                  ([task.seed_cell] if getattr(task, "seed_cell", None) else []))]
    if not declared:
        return (cell.lower(), idx), None
    ref_fmt, _ = _fmt_level(cell)
    ok = [d for d in declared if _fmt_level(d)[0] == ref_fmt]
    if not ok:
        return None, f"{ref!r}: pool {ref_fmt!r} is not the Task's hidden cell ({', '.join(sorted(set(declared)))})"
    fmt, fixed = _fmt_level(ok[0])
    if fixed is not None and level != fixed:
        return None, f"{ref!r}: the Task plays its hidden cell {ok[0]} only (hidden-pool/{fmt}/l{fixed}/<index>)"
    sport = getattr(task, "sport", "") or ""
    reg = registered_cells(sport) or []
    cells = [c for c in reg if _fmt_level(c)[0] == fmt]
    if not cells:      # the Task's own cell, but the sport registers no hidden seeds of that format: refused here,
        # before any run (tools/seeds.py task_cell would fail late); cell names only, never a seed
        return None, (f"{ref!r}: {getattr(task, 'key', '') or 'this Task'} runs on public dev seeds only (the "
                      f"{sport or 'sport'} seed registration has no hidden cell {fmt}"
                      + (f"; its hidden cells: {', '.join(reg)})" if reg else ")"))
    lvl = f"{fmt}/L{int(level)}" if level is not None else None
    got = lvl if lvl in cells else (fmt if fmt in cells else None)
    if got is None:
        return None, (f"{ref!r}: no registered hidden seeds for {fmt}" + (f" at level {level}" if level is not None
                      else " without a level") + f" (cells: {', '.join(cells)})")
    return (got, idx), None


def hidden_ref_problem(ref: str, task=None) -> str | None:
    """Why a hidden reference cannot bind a seed on this Task (one line), or None (resolve_hidden_cell)."""
    return resolve_hidden_cell(ref, task)[1]
