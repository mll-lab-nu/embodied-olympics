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
    snapshot_paths: dict = field(default_factory=dict)  # seat -> {"include": [...], "exclude": [...]} ($HOME as is)
    snapshot_store: object = None                  # framework.run.carry.SnapshotStore
    wall_cap_s: float = 7200.0
    grace_s: float = 120.0
    inject: list = field(default_factory=list)     # fault injections: [{"fault", "after_s"}] (tests)
    hooks: dict = field(default_factory=dict)      # test hooks: {"running": fn(backend, handle)}
    options: dict = field(default_factory=dict)    # backend-specific (env_file, harbor, ...)


class EventLog:
    """Platform events of one Run: appended as they happen to <run_dir>/platform/events.jsonl."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.rows: list[dict] = []

    def add(self, ev: str, **kw) -> dict:
        row = {"at": ids.utc_now(), "t": round(time.time(), 3), "ev": ev, **kw}
        with self.lock:
            self.rows.append(row)
            with self.path.open("a") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        return row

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

    def check(self, run_id: str, request: dict, entries: dict, reserve: bool = True,
              task=None) -> dict:
        """The eo-preflight/1 record. Compares the request with the capabilities and live capacity; on accept the
        reservation (cpusets / GPUs from the shared pool ledger) is held under the Run's slug until release()."""
        cap = self.capabilities()
        c = cap["capabilities"]
        rows = []

        def row(name, need, offer, ok):
            rows.append({"name": name, "need": need, "offer": offer, "ok": bool(ok)})
        row("seats", request["seats"], c["max_seats"], request["seats"] <= c["max_seats"])
        if request.get("whole_cores"):
            row("cpu.whole_cores", True, c["cpu"]["whole_cores"], c["cpu"]["whole_cores"])
        row("gpu.per_seat", request["per_seat"]["gpus"], c["gpu"]["max_per_match"],
            request["per_seat"]["gpus"] * request["seats"] <= c["gpu"]["max_per_match"] or
            request["per_seat"]["gpus"] == 0)
        if request.get("snapshot"):
            row("snapshot", True, c["snapshot"]["supported"], c["snapshot"]["supported"])
        row("long_running_harness", True, c["long_running_harness"], c["long_running_harness"])
        row("collect", True, c["collect"], c["collect"])
        need_mem = (size_bytes(request["per_seat"]["memory"]) or 0) * request["seats"] + \
            (size_bytes(request["world"]["memory"]) or 0)
        free_mem = _mem_available()
        row("memory", size_text(need_mem), size_text(free_mem), free_mem is None or need_mem <= free_mem)
        nets = self.free_networks()
        row("networks", request["networks"], nets if nets is not None else "unknown",
            nets is None or nets >= request["networks"])
        for seat, ev in entries.items():
            why = self.launchable(ev)
            row(f"launch.{seat}", ev.entry_id, "yes" if why is None else why, why is None)
        reservation = None
        if os.environ.get("EO_POOL") == "off":          # tests and dry runs only: no reservation, compose defaults
            reserve = False
            row("cpu.capacity", "whole cores", "not reserved (EO_POOL=off)", True)
        if all(r["ok"] for r in rows) and reserve:
            try:
                gpu_seats = [s for s in entries if request["per_seat"]["gpus"] > 0] if not task else \
                    [s for s in entries if (task.gpu_seats and s in task.gpu_seats) or request["per_seat"]["gpus"] > 0]
                env = alloc.reserve(ids.slug(run_id), {s: request["per_seat"]["cpus"] for s in entries},
                                    request["world"]["cpus"], gpu_seats)
                reservation = {"key": ids.slug(run_id), "env": env, "held_until": "release"}
                row("cpu.capacity", sum(request["per_seat"]["cpus"] for _ in entries) + request["world"]["cpus"],
                    "reserved", True)
            except alloc.NoRoom as e:
                row("cpu.capacity", request["per_seat"]["cpus"] * request["seats"] + request["world"]["cpus"],
                    str(e)[:120], False)
        result = "accept" if all(r["ok"] for r in rows) else "refuse"
        if result == "refuse" and reservation:
            alloc.release(reservation["key"])
            reservation = None
        return {"schema": "eo-preflight/1", "run_id": run_id, "backend_id": self.backend_id,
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

    def free_networks(self) -> int | None:
        return None

    def release_reservation(self, preflight: dict) -> None:
        res = (preflight or {}).get("reservation") or {}
        if res.get("key"):
            alloc.release(res["key"])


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
