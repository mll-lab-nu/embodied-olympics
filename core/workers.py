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
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<Q", len(b)) + b)
    f.flush()


def _read(f, n, deadline):
    buf = b""
    fd = f.fileno()
    while len(buf) < n:
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise TimeoutError("worker timed out")
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("worker closed")
        buf += chunk
    return buf


def _recv(f, deadline=None):
    (n,) = struct.unpack("<Q", _read(f, 8, deadline))
    return pickle.loads(_read(f, n, deadline))


def affinity(name: str):
    """Pin this process to the CPUs in environment variable `name` (e.g. "4-7,9"), if set (core/taskspec.py
    ENV_PATTERNS RO_<KIND>_<SEAT>_CPUS); else, with the world on its own CPU (core 0.5.5, RO_WORLD_CPU), to every CPU
    of this process's affinity but that one (when any other is left)."""
    from . import taskspec
    v = taskspec.setting(name) or ""
    if v:
        cpus = set()
        for part in v.split(","):
            a = part.split("-")
            cpus.update(range(int(a[0]), int(a[-1]) + 1))
        os.sched_setaffinity(0, cpus)
        return
    w = world_cpu()
    if w is not None:
        rest = set(os.sched_getaffinity(0)) - {w}
        if rest:
            os.sched_setaffinity(0, rest)


def world_cpu() -> int | None:
    """core 0.5.5: the world thread's own CPU (RO_WORLD_CPU: "first" = the lowest CPU of this process's affinity, or a
    CPU number in it), None when not set or not in the affinity (then nothing is pinned)."""
    from . import taskspec
    v = (taskspec.setting("RO_WORLD_CPU") or "").strip()
    if not v:
        return None
    try:
        aff = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None
    if v == "first":
        return aff[0] if len(aff) > 1 else None
    try:
        c = int(v)
    except ValueError:
        return None
    return c if c in aff and len(aff) > 1 else None


def pin_world_thread() -> int | None:
    """core 0.5.5: pin the calling thread (the world's loop) to world_cpu(); -> the CPU, or None (nothing pinned).
    Linux: sched_setaffinity on the thread's own id; the process's other threads (the HTTP handlers) keep the whole
    affinity, and the worker processes leave that CPU free (affinity())."""
    import threading
    c = world_cpu()
    if c is None:
        return None
    try:
        os.sched_setaffinity(threading.get_native_id(), {c})
    except (AttributeError, OSError):
        return None
    return c


class ProcessWorker:
    def __init__(self, plugin: str, kind: str, seat: str, cfg: dict, timeout: float = 30.0):
        self.timeout, self.lock = timeout, threading.Lock()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.proc = subprocess.Popen([sys.executable, "-m", "core.workers", plugin, kind, seat, json.dumps(cfg)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=root)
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


def main(plugin, kind, seat, cfg_json):
    from .episode import load_plugin
    from .sport import MatchConfig
    affinity(f"RO_{kind.upper()}_{seat}_CPUS")
    try:
        os.nice(WORKER_NICE.get(kind, 0))
    except OSError:
        pass
    sport = load_plugin(plugin)
    cfg = MatchConfig.from_json(json.loads(cfg_json))
    if kind == "camera":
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
            res["worker_s"] = time.monotonic() - t0
            _send(out, (True, res))
        except Exception as exc:  # noqa: BLE001
            _send(out, (False, repr(exc)))


if __name__ == "__main__":
    main(*sys.argv[1:])
