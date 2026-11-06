"""The cameras' renderer processes (tennis_g1-7, the x1 release; built and measured as the test overlay of 2026-11-02).

A tile is a pure function of (camera, qpos, ball, text) (plugin.View.tile), so drawing it in another process with its
own GL context gives the same pixels (checked: the same PNG bytes in 1-8 processes and at 1, 2, 4 llvmpipe threads).
  TilePool       n spawned renderer processes: the platform's levels (sim/platform_side.Brain, detection stays in the
                 level's process, frame by frame in step order) and the seat's render worker (plugin.View.draw)
  CaptureFeed /  the seat's tiles drawn when the world takes the camera snapshot, not when the seat observes (below)
  CaptureCache
SETTINGS: the process and thread counts (pixel-neutral); environment TENNIS_G1_<KEY> overrides one (measurements).
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

SETTINGS = {"brain_render_procs": 4,      # a level's renderer processes (its 2 tiles every 2 steps)
            "view_render_procs": 3,       # the seat's render worker's renderer processes
            "lp_threads": 2,              # llvmpipe threads per renderer process
            "capture_tiles": True}        # the seat's tiles drawn at capture (never in a practice service)


def settings() -> dict:
    k = dict(SETTINGS)
    for key, v in list(k.items()):
        env = os.environ.get(f"TENNIS_G1_{key.upper()}")
        if env is not None:
            k[key] = env.strip().lower() in ("1", "true", "yes", "on") if isinstance(v, bool) else int(env)
    return k


KNOBS = settings()


def capture_on() -> bool:
    """Tiles at capture in a live match service only: a practice service (PRACTICE_SEAT set) runs several worlds in one
    process, synchronously (no frame deadline)."""
    return bool(KNOBS.get("capture_tiles")) and not os.environ.get("PRACTICE_SEAT")


def renderer_env():
    """Before the first GL context of a process: llvmpipe's thread count (pixels unchanged)."""
    lp = int(KNOBS.get("lp_threads") or 0)
    if lp > 0:
        os.environ["LP_NUM_THREADS"] = str(lp)


# ------------------------------------------------------------------ the pool's processes
_VIEW = None


def _init(paths: list, side: str):
    global _VIEW
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:                                   # the core's worker placement: off the world thread's and host CPUs
        from core.workers import affinity
        affinity("RO_TENNIS_TILES_CPUS", "render")
    except Exception:  # noqa: BLE001
        pass
    renderer_env()
    import plugin
    _VIEW = plugin.View(side)
    _VIEW.tile(0, _VIEW.rd.qpos.copy(), (0.0, 0.0, -5.0), "warm-up")
    _VIEW.cache.clear()


def _draw(job):
    ci, qpos, ball, text = job
    im = _VIEW.tile(ci, qpos, ball, text)
    _VIEW.cache.clear()                    # each tile is asked of the pool once: keep no copies here
    return im


class TilePool:
    """n spawned renderer processes for `side`; submit() -> AsyncResults of uint8 tiles (H x W x 3)."""

    def __init__(self, side: str, n: int):
        import multiprocessing as mp
        self.n = int(n)
        paths = [str(HERE), str(HERE.parent)] + [p for p in sys.path if p]
        self.pool = mp.get_context("spawn").Pool(self.n, initializer=_init, initargs=(paths, side))

    def submit(self, jobs: list) -> list:
        return [self.pool.apply_async(_draw, (j,)) for j in jobs]

    def map(self, jobs: list) -> list:
        return [r.get() for r in self.submit(jobs)]

    def close(self):
        try:
            self.pool.terminate()
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------------ tiles drawn at capture (x1: the seat's frame deadline)
# The seat's tiles are drawn when the world takes a camera snapshot (every CAM_EVERY steps), not when the seat asks
# for an observation: the world process sends each new snapshot (step, played step, ball, qpos: about 1 KB) as one
# datagram on an abstract Unix socket named by the world process's pid and the side; the seat's render worker (a child
# of that process, core/workers.py ProcessWorker) receives it, draws the snapshot's tiles in its TilePool at once and
# keeps them; its render job (plugin.View.draw) then takes them from there (waiting for one still being drawn) and draws
# only what it does not find. The same tile function and arguments, so the same pixels. The world never waits: a send
# that would block, or one nobody receives (no render worker: core/local.py), is dropped. Never in a practice service.
_HEAD = struct.Struct("<qqI")


def capture_addr(pid: int, side: str) -> bytes:
    return f"\0tennis_g1_capture_{int(pid)}_{side}".encode()


def pack_snap(snap: dict) -> bytes:
    ball = [float(x) for x in snap["ball"]]
    return (_HEAD.pack(int(snap["k"]), int(snap["played_k"]), len(ball)) + struct.pack(f"<{len(ball)}d", *ball)
            + np.ascontiguousarray(snap["qpos"], dtype=np.float64).tobytes())


def unpack_snap(msg: bytes) -> dict:
    k, played_k, nb = _HEAD.unpack_from(msg, 0)
    o = _HEAD.size
    ball = struct.unpack_from(f"<{nb}d", msg, o)
    qpos = np.frombuffer(msg, dtype=np.float64, offset=o + 8 * nb).copy()
    return {"k": int(k), "played_k": int(played_k), "ball": tuple(float(x) for x in ball), "qpos": qpos}


class CaptureFeed:
    """The world's side (plugin.TennisG1.step, under the world lock): each new snapshot to every seat's render worker,
    never blocking."""
    BACKOFF = 50                           # snapshots skipped after a send nobody received (about 1 s)

    def __init__(self, sides):
        import socket
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.addrs = {s: capture_addr(os.getpid(), s) for s in sides}
        self.off = {s: 0 for s in sides}
        self.last = None
        self.stats = {"sent": 0, "full": 0, "nobody": 0}

    def push(self, snap):
        if snap is None or snap is self.last:
            return
        self.last = snap
        msg = None
        for s, a in self.addrs.items():
            if self.off[s] > 0:
                self.off[s] -= 1
                continue
            if msg is None:
                msg = pack_snap(snap)
            try:
                self.sock.sendto(msg, a)
                self.stats["sent"] += 1
            except BlockingIOError:        # the worker's queue is full: this one is drawn at the observation
                self.stats["full"] += 1
            except OSError:                # nobody listens (yet): try again in a while
                self.stats["nobody"] += 1
                self.off[s] = self.BACKOFF


class CaptureCache:
    """The seat's side (its render worker, plugin.TennisG1Sport.worker_init): receives the snapshots, draws their tiles
    in `pool` (a TilePool) as they arrive and keeps the last `cap` tiles. job_of(ci, snap) -> (key, tile job) is
    plugin.View's own (the key and arguments of View.tile)."""

    def __init__(self, side: str, pool: "TilePool", ncams: int, job_of, cap: int = 64):
        import socket
        import threading
        self.pool, self.ncams, self.job_of, self.cap = pool, int(ncams), job_of, int(cap)
        self.max_pending = 2 * pool.n + 2  # more in flight than this: the pool is behind; the observation draws it
        self.lock = threading.Lock()
        self.tiles: dict = {}              # key -> tile, oldest first
        self.pending: dict = {}            # key -> AsyncResult
        self.stats = {"snaps": 0, "drawn": 0, "skipped": 0, "failed": 0, "hit": 0, "waited": 0, "miss": 0}
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.bind(capture_addr(os.getppid(), side))   # OSError if another worker has it: no capture here
        threading.Thread(target=self._run, name="tennis-capture", daemon=True).start()

    def _run(self):
        from functools import partial
        while True:
            try:
                snap = unpack_snap(self.sock.recv(1 << 16))
            except (OSError, struct.error, ValueError):
                continue
            self.stats["snaps"] += 1
            for ci in range(self.ncams):
                key, job = self.job_of(ci, snap)
                with self.lock:
                    if key in self.tiles or key in self.pending:
                        continue
                    if len(self.pending) >= self.max_pending:
                        self.stats["skipped"] += 1
                        continue
                    self.pending[key] = self.pool.pool.apply_async(
                        _draw, (job,), callback=partial(self._done, key), error_callback=partial(self._failed, key))

    def _done(self, key, im):
        with self.lock:
            self.pending.pop(key, None)
            self.tiles[key] = im
            self.stats["drawn"] += 1
            while len(self.tiles) > self.cap:
                self.tiles.pop(next(iter(self.tiles)))

    def _failed(self, key, _exc):
        with self.lock:
            self.pending.pop(key, None)
            self.stats["failed"] += 1

    def lookup(self, key):
        """(tile, None) when drawn, (None, AsyncResult) while it is being drawn, (None, None) when never captured."""
        with self.lock:
            im = self.tiles.get(key)
            if im is not None:
                self.stats["hit"] += 1
                return im, None
            r = self.pending.get(key)
            self.stats["waited" if r is not None else "miss"] += 1
            return None, r
