"""Whole-core CPU and GPU allocation for a Run (principle 5; the per-seat resource pool, D4).

One ledger with the legacy runners: tools/pool_alloc.py ($RCB_POOL_LEDGER, flock-protected). A Run reserves disjoint
whole physical cores for the official world and for each seat's pool (every container of the seat shares the seat's
cpuset), and one free GPU per GPU seat; the reservation is held under the Run's slug and released by the backend.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _pool_alloc():
    spec = importlib.util.spec_from_file_location("eo_pool_alloc", REPO / "tools" / "pool_alloc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PA = _pool_alloc()
NoRoom = PA.NoRoom


def reserve(key: str, seats: dict, world_cpus: int, gpu_seats=(), smt_share: bool = False, platform: int = 0) -> dict:
    """{"RCB_SIM_CPUS", "RCB_PLATFORM_CPUS", "RCB_POOL_CPUS_<seat>", "RCB_POOL_GPU_<seat>"} for the Run `key`;
    world_cpus = the world's container (with the platform seat's `platform` CPUs, each group whole cores of one L3
    domain when one holds it); raises NoRoom."""
    return PA.allocate(key, {s: int(n) for s, n in seats.items()}, int(world_cpus) - int(platform), list(gpu_seats),
                       smt_share, platform=int(platform), holder=PA.holder())   # the Runner's process holds it


def release(key: str) -> bool:
    return PA.release(key)


def parse(cpuset: str) -> list[int]:
    return PA.parse_list(cpuset or "")


def whole_cores(cpuset: str) -> int:
    """How many physical cores lie wholly inside the cpuset (both hyperthreads, when the core has two)."""
    cpus = set(parse(cpuset))
    if not cpus:
        return 0
    n = 0
    for core in PA.topology():
        th = set(core["threads"])
        if th and th <= cpus:
            n += 1
    return n


def threads_per_core() -> int:
    """Hardware threads per physical core on this host (2 with SMT on the 4090 machines)."""
    return max((len(c["threads"]) for c in PA.topology()), default=1) or 1


def logical(n: int, unit: str) -> int:
    """A CPU count in the allocator's unit (logical CPUs): `n` whole cores are n x threads per core."""
    return int(n) * (threads_per_core() if unit == "core" else 1)


def seat_sizes(task, seats=None) -> dict:
    """{seat: logical CPUs} of a TaskView's seats (the pool size the task declares)."""
    n = int(float(task.per_seat.get("cpus") or 1))
    return {s: n for s in (seats or task.seats)}
