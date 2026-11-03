"""The practice player's candidates rehearsed side by side (mode strong: MODES workers at most, one a core it may use,
none on one core): worker processes, each with its own stroke builder (pp_stroke.Builder), each candidate one
pp_stroke.plan_shot in a worker. The player hands its candidates in rank order and reads their results in that order
(Pool.ordered): what it sends does not depend on which worker finished first. A worker counts its own
pp_stroke.WORK; each result carries the work it took.
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os

import pp_plan as P
import pp_stroke as K

_B = None                                           # the worker's stroke builder


def cores():
    """The cores this process may use: its CPU affinity, and fewer under its cgroup's CPU quota (a container's
    cpus: cgroup v2 cpu.max, v1 cpu.cfs_quota_us)."""
    n = len(os.sched_getaffinity(0))
    for f, g in (("/sys/fs/cgroup/cpu.max", None), ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                                                     "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            q, per = open(f).read().split() if g is None else (open(f).read().strip(), open(g).read().strip())
        except (OSError, ValueError):
            continue
        if q not in ("max", "-1"):
            n = min(n, max(1, int(q) // int(per)))
        break
    return n


def _init(cfg):
    global _B
    K.configure(**cfg)
    _B = K.Builder()


def accept(kind, args):
    """The accept test of plan_shot, rebuilt in the worker: the break legal on this rack, the shot doing what it was
    chosen for as the table will play it, or the shot confirmed at the aim errors (pp_player._try)."""
    if kind == "break":
        here, sc = args
        return lambda o: P.break_legal(o, here, sc)[0]
    if kind == "exact":
        c, pos, state, sc = args
        return lambda o: P.exact(c, o, pos, state, sc)[0]
    if kind == "confirm":
        c, pos, state = args
        return lambda o: P.confirm(c, o, pos, state)
    return None


def attempt(job):
    """One candidate's stroke rehearsed -> (plan or None, its report or why not, the log, the work it took)."""
    w0, log = K.WORK[0], []
    plan, out = K.plan_shot(_B, job["cue"], job["aim"], job["v"], job["here"], log=log, deadline=job["deadline"],
                            far_ok=job["far_ok"], work_cap=w0 + job["work"], accept=accept(*job["accept"]),
                            rehearsals=job["rehearsals"], bias=job["bias"], late_ok=job["late_ok"])
    return plan, out, log, K.WORK[0] - w0


class Pool:
    def __init__(self, n, cfg):
        self.n = n
        self.ex = cf.ProcessPoolExecutor(n, mp_context=mp.get_context("fork"), initializer=_init, initargs=(cfg,))
        self.busy = []                              # futures still running from an earlier turn

    def ordered(self, jobs):
        """Each (key, job) of the iterable submitted, at most n ahead of the one read; yields (key, result) in the
        jobs' order. Closing the generator cancels the jobs not started (the running ones finish unread)."""
        it, ahead = iter(jobs), []
        cf.wait(self.busy)                          # a turn's workers start free
        try:
            while True:
                while len(ahead) < self.n:
                    nxt = next(it, None)
                    if nxt is None:
                        break
                    ahead.append((nxt[0], self.ex.submit(attempt, nxt[1])))
                if not ahead:
                    return
                key, f = ahead.pop(0)
                yield key, f.result()
        finally:
            for _, f in ahead:
                f.cancel()
            self.busy = [f for _, f in ahead if not f.cancelled()]
