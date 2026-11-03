"""Worker processes for slow per-seat work outside the world lock (rendering, planning): one process per (kind, seat),
one request in flight. The sport answers Sport.worker_init(kind, seat, cfg) and Sport.worker_call(obj, kind, job);
the kind "camera" is the core's own: the sport's camera definitions drawn by the task's renderer (core/observe.py)."""
from __future__ import annotations

import json
import os
import pickle
import select
import struct
import subprocess
import sys
import threading
import time


def _send(f, obj):
    """One message: its pickle and (X1RT 11-02) its out-of-band buffers (pickle protocol 5: a pickle.PickleBuffer in
    obj, e.g. a camera frame's image), each written as it is: the reader takes them without a copy."""
    bufs: list = []
    b = pickle.dumps(obj, protocol=5, buffer_callback=bufs.append)
    raws = [x.raw() for x in bufs]
    f.write(struct.pack("<QI", len(b), len(raws)) + b"".join(struct.pack("<Q", r.nbytes) for r in raws) + b)
    for r in raws:
        f.write(r)
    f.flush()


PIPE_BYTES = 1 << 20                # a worker's reply pipe (Linux F_SETPIPE_SZ; at most fs.pipe-max-size, 1 MiB by default)


def _read(f, n, deadline):
    """n bytes read into one buffer (not re-copied per chunk: a camera frame is up to a few MB)."""
    buf = bytearray(n)
    view = memoryview(buf)
    fd, got = f.fileno(), 0
    while got < n:
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise TimeoutError("worker timed out")
        k = os.readv(fd, [view[got:]])
        if not k:
            raise EOFError("worker closed")
        got += k
    return buf


def _big_pipe(f):
    """Make a worker's reply pipe PIPE_BYTES large (Linux; elsewhere, or refused, it stays as it is). A pipe holds
    64 KiB by default, so a frame of 1 MB arrived in ~16 reads, and each read gives up the GIL and waits for it while
    the world thread runs Python; with 1 MiB it arrives in 1-2 reads."""
    try:
        import fcntl
        try:
            with open("/proc/sys/fs/pipe-max-size") as fh:
                size = min(PIPE_BYTES, int(fh.read()))
        except (OSError, ValueError):
            size = PIPE_BYTES
        fcntl.fcntl(f.fileno(), getattr(fcntl, "F_SETPIPE_SZ", 1031), size)
    except (ImportError, OSError):
        pass


def _recv(f, deadline=None):
    n, k = struct.unpack("<QI", _read(f, 12, deadline))
    sizes = struct.unpack(f"<{k}Q", _read(f, 8 * k, deadline)) if k else ()
    head = _read(f, n, deadline)
    # X1RT 11-02: the out-of-band buffers (a frame's image) are read into buffers of their own and handed to the
    # unpickler as they are: an image of a few MB is never copied again in this process (each copy held the GIL that
    # the world thread waits for when its physics step returns)
    return pickle.loads(head, buffers=[_read(f, m, deadline) for m in sizes])


def _cpu_list(v: str) -> set:
    """"4-7,9" -> {4, 5, 6, 7, 9}"""
    cpus = set()
    for part in str(v).split(","):
        if part.strip():
            a = part.split("-")
            cpus.update(range(int(a[0]), int(a[-1]) + 1))
    return cpus


def affinity(name: str, kind: str | None = None, seat: str | None = None):
    """Pin this process to the CPUs in environment variable `name` (e.g. "4-7,9"), if set (core/taskspec.py
    ENV_PATTERNS RO_<KIND>_<SEAT>_CPUS); else a plan worker (kind "plan", core 0.5.6) to its seat's own plan CPUs
    (plan_cpus, when RO_PLAN_CPUS gives them); else, with the world on its own CPU (core 0.5.5, RO_WORLD_CPU), to
    every CPU of the world's container (container_cpus) but the world's, the host threads' (host_cpus), a platform
    side's planner CPUs and every seat's plan CPUs (when any other is left); X1RT 11-02: the world's whole core
    (world_core: its SMT siblings too) is left free."""
    from . import taskspec
    v = taskspec.setting(name) or ""
    if v:
        os.sched_setaffinity(0, _cpu_list(v))
        return
    if kind == "plan" and seat is not None:
        own = plan_cpus().get(str(seat))
        if own:
            os.sched_setaffinity(0, own)
            return
    allc = container_cpus()
    keep = allc - platform_cpus(allc)                           # core 0.5.5: a platform side's planner CPUs
    for c in plan_cpus(allc).values():                          # core 0.5.6: every seat's plan workers' CPUs
        keep -= c
    w = world_cpu()
    if w is not None:
        keep -= world_core() | host_cpus()
    if keep and keep != set(os.sched_getaffinity(0)):
        os.sched_setaffinity(0, keep)


def container_cpus() -> set:
    """core 0.5.5: the CPUs of the world's container: RO_CPUS_ALL (the world process's affinity when it started, set by
    pin_host_threads and inherited by every process it starts: their own affinity may be narrower), else this
    thread's affinity."""
    from . import taskspec
    v = (taskspec.setting("RO_CPUS_ALL") or "").strip()
    if v:
        try:
            c = _cpu_list(v)
        except ValueError:
            c = set()
        if c:
            return c
    return set(os.sched_getaffinity(0))


def platform_cpus(aff=None) -> set:
    """core 0.5.5: the CPUs RO_PLATFORM_CPUS keeps for a platform side's planner process ('last:N': the last N of the
    CPUs `aff`, default the world's container's; or a list such as '20-27'), within them; empty when not set or when
    it would leave nothing else."""
    from . import taskspec
    spec = (taskspec.setting("RO_PLATFORM_CPUS") or "").strip()
    if not spec:
        return set()
    try:
        aff = sorted(container_cpus() if aff is None else aff)
    except (AttributeError, OSError):
        return set()
    try:
        if spec.startswith("last:"):
            n = int(spec.split(":", 1)[1])
            return set(aff[-n:]) if 0 < n < len(aff) else set()
        out = _cpu_list(spec)
    except ValueError:
        return set()
    out &= set(aff)
    return out if out != set(aff) else set()


def plan_cpus(aff=None) -> dict:
    """core 0.5.6 (Chi 10-31: the Athlete track's platform planning in dedicated per-seat plan workers): {seat: its
    plan workers' CPUs}: RO_PLAN_CPUS (N, the same for every seat) CPUs per seat of RO_SEATS, in seat order, the
    container's CPUs just below a platform seat's (RO_PLATFORM_CPUS, the container's last ones); exclusive: no render
    worker, camera worker, world thread, host thread or other seat runs there. {} when not set, or when they would
    leave the world fewer than 2 CPUs."""
    from . import taskspec
    try:
        n = int(taskspec.setting("RO_PLAN_CPUS") or 0)
    except ValueError:
        return {}
    seats = [s for s in (taskspec.setting("RO_SEATS") or "").split(",") if s.strip()]
    if n <= 0 or not seats:
        return {}
    try:
        allc = sorted(container_cpus() if aff is None else aff)
    except (AttributeError, OSError):
        return {}
    rest = [c for c in allc if c not in platform_cpus(set(allc))]
    if len(rest) < n * len(seats) + 2:
        return {}
    block = rest[len(rest) - n * len(seats):]
    return {s: set(block[i * n:(i + 1) * n]) for i, s in enumerate(seats)}


def plan_workers() -> int:
    """core 0.5.6: the plan workers of each seat (RO_PLAN_WORKERS, default 1; sport.toml plan_workers)."""
    from . import taskspec
    try:
        return max(1, int(taskspec.setting("RO_PLAN_WORKERS") or 1))
    except ValueError:
        return 1


def world_cpu() -> int | None:
    """core 0.5.5: the world thread's own CPU (RO_WORLD_CPU: "first" = the lowest CPU of the world's container, or a
    CPU number in it), None when not set or not in the container's CPUs (then nothing is pinned)."""
    from . import taskspec
    v = (taskspec.setting("RO_WORLD_CPU") or "").strip()
    if not v:
        return None
    try:
        aff = sorted(container_cpus())
    except (AttributeError, OSError):
        return None
    if v == "first":
        return aff[0] if len(aff) > 1 else None
    try:
        c = int(v)
    except ValueError:
        return None
    return c if c in aff and len(aff) > 1 else None


def smt_siblings(c: int) -> set:
    """X1RT 11-02: the CPUs sharing CPU c's physical core (Linux sysfs thread_siblings_list; {c} where unknown)."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{int(c)}/topology/thread_siblings_list") as fh:
            return _cpu_list(fh.read().strip()) | {c}
    except (OSError, ValueError):
        return {c}


def world_core() -> set:
    """X1RT 11-02: with the world thread on its own CPU (RO_WORLD_CPU), the CPUs of the world's process: the world's
    CPU and, with RO_WORLD_CORE = 1 (the default), its SMT siblings within the container (they hold the host threads,
    host_cpus: no drawing process shares the world's physical core), when at least 4 other CPUs are left; else the
    world's CPU only. Empty when the world is not pinned."""
    from . import taskspec
    w = world_cpu()
    if w is None:
        return set()
    if (taskspec.setting("RO_WORLD_CORE") or "1").strip() == "0":
        return {w}
    try:
        allc = container_cpus()
    except (AttributeError, OSError):
        return {w}
    core = smt_siblings(w) & allc | {w}
    rest = allc - platform_cpus(allc) - set().union(*plan_cpus(allc).values()) - core
    return core if len(rest) >= 4 else {w}


def host_cpus() -> set:
    """core 0.5.5 (BMX1 10-31): with the world thread on its own CPU, the CPUs of the world process's other threads
    (the HTTP handlers, the frame threads, the reporter, the episode writer, a sport's helper threads): the
    container's next RO_HOST_CPUS CPUs after the world's (not a platform planner's), when at least 3 others remain
    for the workers; else none (those threads then share the workers' CPUs). X1RT 11-02: first the world's SMT
    siblings (world_core: the world's physics keeps the GIL, so these threads run mostly between its steps), then
    whole cores after it, up to RO_HOST_CPUS CPUs."""
    from . import taskspec
    w = world_cpu()
    if w is None:
        return set()
    try:
        allc = container_cpus()
        n = max(1, int(taskspec.setting("RO_HOST_CPUS") or 1))
    except (AttributeError, OSError, ValueError):
        return set()
    out = world_core() - {w}
    others = sorted(allc - platform_cpus(allc) - set().union(*plan_cpus(allc).values()) - world_core())
    later = [c for c in others if c > w] + [c for c in others if c < w]
    for c in later:
        if len(out) >= n:
            break
        if c not in out:
            out |= smt_siblings(c) & set(others) | {c}
    if len(others) - len(out - world_core()) < 3:
        return set()
    return out


def pin_host_threads() -> list | None:
    """core 0.5.5 (BMX1 10-31): called by the world process's main thread before it starts any thread or process:
    records the container's CPUs (RO_CPUS_ALL, inherited by every process started afterwards) and, with the world
    thread on its own CPU, pins the calling thread to host_cpus(): every thread created afterwards inherits them (the
    world's loop then moves to its own CPU, pin_world_thread; the worker processes to theirs, affinity). -> the host
    CPUs (sorted) or None. Why (EPYC 7V13, a 24-CPU world, x1 duel at L = 2): with these threads free to run on the
    drawing processes' CPUs, one of them holding the GIL waited for a CPU behind the drawing (CFS: up to its 24 ms
    latency) while the world thread, inside its step, waited for the GIL: world steps of 16-30 ms, late frames
    0.3-0.6 %."""
    try:
        aff = set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None
    from . import taskspec
    taskspec.process_default("RO_CPUS_ALL", ",".join(str(c) for c in sorted(aff)))   # (kept when already given)
    h = host_cpus()
    if not h:
        return None
    try:
        os.sched_setaffinity(0, h)
    except OSError:
        return None
    return sorted(h)


def leave_platform_cpus() -> list | None:
    """core 0.5.6 (core/platform_seat.py): called by the world process's main thread before it starts any thread or
    process: records the container's CPUs (RO_CPUS_ALL, inherited by every process started afterwards; kept when
    already given) and moves the calling thread, so every thread and process started afterwards, off the platform
    seat's CPUs (RO_PLATFORM_CPUS) and every seat's plan CPUs (RO_PLAN_CPUS): the platform seat's program and the
    plan workers alone run on them (they pin themselves there), as a player seat's program alone runs on its
    container's. -> the CPUs left to the world (sorted), or None (none reserved)."""
    try:
        aff = set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None
    from . import taskspec
    taskspec.process_default("RO_CPUS_ALL", ",".join(str(c) for c in sorted(aff)))
    p = platform_cpus() | set().union(*plan_cpus().values())      # (and every seat's plan CPUs)
    keep = aff - p
    if not p or not keep:
        return None
    try:
        os.sched_setaffinity(0, keep)
    except OSError:
        return None
    return sorted(keep)


def pin_world_thread() -> int | None:
    """core 0.5.5: pin the calling thread (the world's loop) to world_cpu(); -> the CPU, or None (nothing pinned).
    Linux: sched_setaffinity on the thread's own id; the process's other threads keep theirs (the host CPU after
    pin_host_threads, else the whole affinity), and the worker processes leave that CPU free (affinity()). The GIL
    switch interval stays Python's 5 ms: at 0.5 ms the world lag p99 fell from ~2.6 to 0.6 ms (EPYC 7V13, x1 duel at
    L = 2) but the HTTP handlers, interrupted ten times as often, admitted twice as many acts a step late (~35 % of
    the x1 reference's trajs instead of ~15 %)."""
    import threading
    c = world_cpu()
    if c is None:
        return None
    try:
        os.sched_setaffinity(threading.get_native_id(), {c})
    except (AttributeError, OSError):
        return None
    return c


def hold_gil_in_physics() -> str:
    """X1RT 11-02: with RO_WORLD_GIL = hold (the default), mujoco.mj_step in this process (the world's) runs without
    releasing Python's GIL: the same C function (libmujoco's mj_step through ctypes.PyDLL, so the same bits), called
    on the model's and data's addresses. Why: the binding releases the GIL for every physics step (5-10 per control
    step) and must take it back after each; with any other thread of the process busy in Python (the HTTP handlers,
    the frame threads, the reporter) each take waited up to the switch interval (5 ms): a 9-G1 control step of 1.8 ms
    took 28 ms beside one busy thread (3.0 ms with the GIL held; core-x1 report). The other threads then run between
    the world's steps, or after the switch interval. -> "hold" or "release" (as asked or as it fell back)."""
    from . import taskspec
    if (taskspec.setting("RO_WORLD_GIL") or "hold").strip() != "hold":
        return "release"
    try:
        import ctypes
        import glob
        import mujoco
        if getattr(mujoco.mj_step, "_ro_holds_gil", False):
            return "hold"
        libs = sorted(glob.glob(os.path.join(os.path.dirname(mujoco.__file__), "libmujoco.so*")))
        fn = ctypes.PyDLL(libs[0]).mj_step                  # PyDLL: the GIL is kept during the call
        fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_void_p], None
    except (ImportError, OSError, IndexError, AttributeError):
        return "release"
    bound = mujoco.mj_step

    def mj_step(m, d, nstep=1):
        if not isinstance(m, mujoco.MjModel) or not isinstance(d, mujoco.MjData):
            return bound(m, d, nstep)
        for _ in range(int(nstep)):
            fn(m._address, d._address)
    mj_step._ro_holds_gil = True
    mujoco.mj_step = mj_step
    return "hold"


FULL_GC_NEVER = 1 << 30                # gen 2's threshold out of reach: no automatic full collection


class GcWatch:
    """X1RT 11-03: how long Python's cyclic collector stopped the world's process (a gc.callbacks entry): per
    generation the collections, their total and their longest time (s). A full collection walks every tracked object
    with the GIL held: a beach-volleyball duel's world stopped 84 ms once (k 3107, 40 s in, no event), and the frames of
    the steps it then caught up counted as drawn late."""

    def __init__(self, mode: str):
        self.mode, self.t0 = mode, None
        self.n, self.total, self.max = [0, 0, 0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

    def __call__(self, phase, info):
        if phase == "start":
            self.t0 = time.perf_counter()
        elif self.t0 is not None:
            d, g = time.perf_counter() - self.t0, min(2, int(info.get("generation", 0)))
            self.t0 = None
            self.n[g] += 1
            self.total[g] += d
            self.max[g] = max(self.max[g], d)

    def report(self) -> dict:
        return {"mode": self.mode, "collections": list(self.n), "total_s": [round(x, 4) for x in self.total],
                "max_s": [round(x, 4) for x in self.max]}

    def close(self):
        import gc
        if self in gc.callbacks:
            gc.callbacks.remove(self)
        if self.mode == "young" and gc.get_threshold()[2] == FULL_GC_NEVER:
            t0, t1, _ = gc.get_threshold()
            gc.set_threshold(t0, t1, 10)


def world_gc() -> GcWatch:
    """X1RT 11-03, the world's process (RO_WORLD_GC): young (the default) = no automatic full collection while the
    match runs (the young generations as before, ~0.1-1 ms each; the reporter's gc.freeze every 10 s keeps the
    long-lived objects out of them, so cyclic garbage that got old stays until the end, as the frozen does; a full
    collection between units stopped the HTTP threads up to 150 ms and made late observations); auto = Python's own.
    -> the GcWatch, in gc.callbacks (final.json integrity.gc)."""
    import gc
    from . import taskspec
    mode = "auto" if (taskspec.setting("RO_WORLD_GC") or "young").strip() == "auto" else "young"
    if mode == "young":
        t0, t1, _ = gc.get_threshold()
        gc.set_threshold(t0, t1, FULL_GC_NEVER)
    w = GcWatch(mode)
    gc.callbacks.append(w)
    return w


class ProcessWorker:
    def __init__(self, plugin: str, kind: str, seat: str, cfg: dict, timeout: float = 30.0):
        self.timeout, self.lock = timeout, threading.Lock()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.proc = subprocess.Popen([sys.executable, "-m", "core.workers", plugin, kind, seat, json.dumps(cfg)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=root)
        _big_pipe(self.proc.stdout)
        if _recv(self.proc.stdout, time.monotonic() + 120) != "ready":
            self.close()
            raise RuntimeError("worker startup failed")

    def call(self, job, wait: bool = False):
        """One job; a second one in flight is refused (BlockingIOError) unless `wait` (then it queues)."""
        if not self.lock.acquire(blocking=wait):
            raise BlockingIOError("one request per seat and worker may be in flight")
        try:
            _send(self.proc.stdin, job)
            ok, value = _recv(self.proc.stdout, time.monotonic() + self.timeout)
            if not ok:
                raise RuntimeError(value)
            return value
        except Exception:
            self.close()
            raise
        finally:
            self.lock.release()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# Core 0.4.0 (the world thread first, fwspec integrity): a worker runs at a lower CPU priority than the world's
# process, so that drawing and planning never take the CPU the world's clock needs; a drawing or a plan that comes
# late is counted (render_miss, plan_miss), a world that falls behind would void the match
WORKER_NICE = {"render": 5, "camera": 5, "plan": 2}
# core 0.5.6 (core/platform_seat.py): a platform seat's program runs at the seat's priority (0), on its own CPUs


def main(plugin, kind, seat, cfg_json):
    from .episode import load_plugin
    from .sport import MatchConfig
    if kind != "platform":                         # core 0.5.6: a platform seat pins itself (platform_seat.py)
        affinity(f"RO_{kind.upper()}_{seat}_CPUS", kind, seat)
    try:
        os.nice(WORKER_NICE.get(kind, 0))
    except OSError:
        pass
    sport = load_plugin(plugin)
    cfg = MatchConfig.from_json(json.loads(cfg_json))
    cpus = None
    if kind == "plan":                             # core 0.5.6: its CPUs in the first reply (final.json plan_workers)
        try:
            cpus = sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = None
    if kind == "platform":                         # core 0.5.6: a platform seat's program (its CPUs in the 1st reply)
        from .platform_seat import worker_main_init
        obj, cpus = worker_main_init(sport, seat, cfg)
        call = lambda o, k, job: o.decide(job)  # noqa: E731
    elif kind == "camera":
        from .observe import CameraWorker, camera_opts, camera_scene, players_scene
        from . import spec as spec_mod
        from . import taskspec
        decl = spec_mod.load(plugin)            # core 0.5.4: [observation.camera_lod], the camera-only simplification
        obj = CameraWorker(camera_scene(players_scene(sport, plugin, cfg), plugin, decl), cfg.renderer,
                           procs=int(taskspec.setting("RO_CAMERA_PROCS") or 1), opts=camera_opts(decl))
        call = lambda o, k, job: o.draw_job(job)  # noqa: E731  (observation or reply images)
    else:
        obj = sport.worker_init(kind, seat, cfg)
        call = sport.worker_call
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                   # stray prints of the simulator go to stderr
    sys.stdout = sys.stderr
    _send(out, "ready")
    while True:
        try:
            job = _recv(sys.stdin.buffer)
        except EOFError:
            return
        t0 = time.monotonic()
        try:
            res = call(obj, kind, job)
            res = dict(res) if res is not None else {}
            res["worker_s"] = time.monotonic() - t0
            if cpus is not None:
                res["cpus"], cpus = cpus, None
            _send(out, (True, res))
        except Exception as exc:  # noqa: BLE001
            _send(out, (False, repr(exc)))


if __name__ == "__main__":
    main(*sys.argv[1:])
