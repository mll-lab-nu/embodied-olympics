"""The scripted pair's planner in a process of its own (scripted.Team.submit; one per pair). In a thread of the world's
process its plans held the interpreter's lock (the GIL) for seconds and stalled the world's steps (live at x10: world
step p99 74 ms, worst 0.8 s); here they run beside it.

A job is pickled on the world thread at its snapshot (the pickle is the copy: World.copy's state, bit for bit): the
world's MjData as its fixed-size arrays (written into the worker's own MjData; the arena, the contacts and constraints,
is made again by the next mj_step), its MjModel by reference (the worker compiles the same scene XML), the scene XML,
the policies' weights and the planner's body sent once (`shared`), modules by name. The worker rebuilds the snapshot,
calls the job's function and sends back its result. Same snapshot, same result: the worker's world moves on as the
copy would.

    w = Worker(world.xml, world.n, world.model)   # the process starts (a fresh interpreter); it compiles the model
                                         # and takes the world's actuator settings (actuators)
    fut = w.submit(fn, args, shared=[...])   # a concurrent.futures.Future of fn(*args), made in the worker
    w.close()                            # (also when the Worker is collected and at exit; the worker also ends when
                                         # its socket closes: the world's process gone)

Worker(..., procs=N): the worker also keeps N processes of its own (on its CPUs: the platform seat's) for the plays'
independent parts, pmap (scripted.Team.rx_stances: the stances of each arm and angle). The same results in the same
order as without them (pmap runs them in turn when there are none): only the time changes.
"""
from __future__ import annotations

import importlib
import io
import os
import pickle
import queue
import socket
import subprocess
import sys
import threading
import traceback
import types
import weakref
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing.connection import Connection

import mujoco
import numpy as np

_FIELDS: dict = {}                       # id(model) -> (model, the MjData fields of a fixed size)
_POOL = None                             # (in a worker with procs: its processes for pmap)


def _call(job):
    fn, args = job
    return fn(*args)


def pmap(fn, jobs: list) -> list:
    """[fn(*args) for args in jobs], in the worker's processes when it has them (the same results, in order)."""
    if _POOL is None or len(jobs) < 2:
        return [fn(*a) for a in jobs]
    return list(_POOL.map(_call, [(fn, a) for a in jobs]))


def fork(fn, *args):
    """fn(*args) in a forked copy of this process (os.fork: its state as it is now, copied on write, nothing pickled
    but the result), beside what this process does next: a handle for joined(). (The planner's process:
    scripted.Team.rx_grid.)"""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                         # (the copy: the result down the pipe, then gone at once)
        os.close(r)
        try:
            data = pickle.dumps((True, fn(*args)))
        except BaseException:                            # noqa: BLE001 (raised again in joined)
            data = pickle.dumps((False, traceback.format_exc()))
        with os.fdopen(w, "wb") as f:
            f.write(data)
        os._exit(0)
    os.close(w)
    return pid, r


def joined(h):
    """A fork's result (waited for)."""
    pid, r = h
    with os.fdopen(r, "rb") as f:
        data = f.read()
    os.waitpid(pid, 0)
    ok, out = pickle.loads(data)
    if not ok:
        raise RuntimeError(f"a forked call failed:\n{out}")
    return out


def actuators(model) -> dict:
    """The model's actuator arrays (actuator_*): what the world changes after compiling its XML (bodies/servo.py
    implicit_actuators: affine bias, no ctrl clamp, for the implicit PD damping), sent with the scene so that the
    worker's compiled model steps as the world's (without them its snapshot stepped on with the damping cancelled)."""
    return {k: getattr(model, k).copy() for k in dir(model)
            if k.startswith("actuator_") and isinstance(getattr(model, k, None), np.ndarray)}


def _warm():
    import plan  # noqa: F401
    import tactics  # noqa: F401
    return os.getpid()


def fields(model) -> list:
    """The MjData arrays whose size the model fixes (not the arena's: contacts and constraints, made again each step)."""
    got = _FIELDS.get(id(model))
    if got is None or got[0] is not model:
        d = mujoco.MjData(model)
        got = _FIELDS[id(model)] = (model, [k for k in dir(d) if not k.startswith("_")
                                            and isinstance(getattr(d, k, None), np.ndarray) and getattr(d, k).size])
    return got[1]


_PLAIN = frozenset((str, int, float, bool, type(None), tuple, list, dict, bytes, pickle.PickleBuffer))


class _Out(pickle.Pickler):
    def __init__(self, f, sent: dict, shared: dict):
        super().__init__(f, protocol=5)
        self.sent, self.shared, self.datas = sent, shared, set()

    def persistent_id(self, o):
        if type(o) in _PLAIN and id(o) not in self.shared:   # (most of a snapshot's 23 000 objects: at once; the
            return None                                      # same bytes, the pickle 1.5x faster)
        if isinstance(o, types.ModuleType):
            return ("mod", o.__name__)
        if isinstance(o, mujoco.MjModel):
            return ("model",)
        if isinstance(o, mujoco.MjData):
            if id(o) in self.datas:
                return ("data",)
            self.datas.add(id(o))
            return ("data", {k: getattr(o, k) for k in fields(o.model)}, float(o.time))
        if id(o) in self.shared:
            if id(o) in self.sent:
                return ("once", id(o))
            self.sent[id(o)] = o                         # (kept: its id never reused)
            return ("once", id(o), pickle.dumps(o, protocol=5))
        return None


class _In(pickle.Unpickler):
    def __init__(self, f, model, data, once: dict):
        super().__init__(f)
        self.model, self.data, self.once = model, data, once

    def persistent_load(self, pid):
        kind = pid[0]
        if kind == "mod":
            return importlib.import_module(pid[1])
        if kind == "model":
            return self.model
        if kind == "data":
            if len(pid) > 1:
                for k, v in pid[1].items():
                    getattr(self.data, k)[...] = v
                self.data.time = pid[2]
            return self.data
        if len(pid) > 2:
            self.once[pid[1]] = pickle.loads(pid[2])
        return self.once[pid[1]]


def serve(fd: int, procs: int = 0):
    """(The worker, on socket `fd`.) The scene first (its XML and robots: the model, as World builds it), then jobs
    until the socket closes: each (run, blob) answered (True, result) or (False, the traceback); a job dropped before
    it ran (run False) is only read (its once-sent objects kept). procs: its processes for pmap (started now)."""
    global _POOL
    import robot as RB
    if procs > 0:
        import multiprocessing
        _POOL = ProcessPoolExecutor(procs, mp_context=multiprocessing.get_context("spawn"))
        [f.result() for f in [_POOL.submit(_warm) for _ in range(procs)]]
    conn = Connection(fd)
    xml, n, act = conn.recv()
    model = mujoco.MjModel.from_xml_string(xml)
    RB.contact_bits(model, n)
    for k, v in (act or {}).items():                     # (the world's actuator settings: actuators)
        getattr(model, k)[...] = v
    data, once = mujoco.MjData(model), {}
    while True:
        try:
            run, blob = conn.recv()
        except (EOFError, OSError):
            return
        try:
            fn, args = _In(io.BytesIO(blob), model, data, once).load()
            out = (True, fn(*args) if run else None)
        except Exception:                                # noqa: BLE001 (raised again in the world's process)
            out = (False, traceback.format_exc())
        try:
            conn.send(out)
        except OSError:
            return


class Worker:
    """One planner process and the thread that feeds it (jobs in turn, as a one-thread pool: a job cancelled before it
    started never runs)."""

    def __init__(self, xml: str, n: int, model=None, procs: int = 0):
        ours, theirs = socket.socketpair()               # (a fresh interpreter, not multiprocessing's spawn: that
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))   # imports __main__ again)
        self.proc = subprocess.Popen([sys.executable, "-c",
                                      f"import planproc; planproc.serve({theirs.fileno()}, {int(procs)})"],
                                     pass_fds=(theirs.fileno(),), env=env)
        theirs.close()
        self.conn = Connection(ours.detach())
        self.sent, self.jobs = {}, queue.SimpleQueue()
        self.jobs.put((None, (xml, n, None if model is None else actuators(model))))
        threading.Thread(target=self._feed, args=(self.conn, self.jobs), daemon=True,
                         name="scripted-planner-feed").start()
        self._close = weakref.finalize(self, Worker._stop, self.jobs, self.proc)

    def submit(self, fn, args, shared=()) -> Future:
        """fn(*args) in the worker; args pickled now (the snapshot); `shared`: objects sent once (read only)."""
        f = io.BytesIO()
        _Out(f, self.sent, {id(o): o for o in shared}).dump((fn, args))
        fut = Future()
        self.jobs.put((fut, f.getvalue()))
        return fut

    def close(self):
        self._close()

    @staticmethod
    def _feed(conn, jobs):
        while (item := jobs.get()) is not None:
            fut, blob = item
            try:
                if fut is None:                          # the scene
                    conn.send(blob)
                    continue
                run = fut.set_running_or_notify_cancel()
                conn.send((run, blob))
                ok, res = conn.recv()
            except (EOFError, OSError) as e:
                if fut is not None and not fut.done():
                    fut.set_exception(RuntimeError(f"the planner process is gone: {e!r}"))
                continue
            if run:
                fut.set_result(res) if ok else fut.set_exception(RuntimeError(f"in the planner process:\n{res}"))
        conn.close()

    @staticmethod
    def _stop(jobs, proc):
        jobs.put(None)
        try:
            proc.wait(2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
