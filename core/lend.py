"""The world's vCPUs lent to the seats' practice services in the preparation (X1RT 11-03, task 44; sport.toml
[devworld] lend_world_cpus = true).

Before the match starts the world does not run, so each seat's practice service gets a share of the world's vCPUs on
top of its seat's own: its container's cpuset is RCB_PRACTICE_CPUS_<seat> (tools/pool_alloc.py: the seat's pool plus a
share of the world's whole cores). Only the platform runs there (core.practice and the sport's code; a seat drives its
practice worlds over HTTP and its own programs run in its own container, whose cpuset never holds a world vCPU).

Before the world first runs it asks every practice service to give the share back (POST /lend/return): the service pins
every task of its process tree to its seat's vCPUs (PRACTICE_OWN_CPUS) and checks each one. The world checks that no
reply names a world vCPU, records the replies (final.json integrity.lend) and runs only after every seat's is back, or
after RETURN_S with a technical failure (Service.errors). The return is one-way and repeatable: a seat that calls it
itself only gives its own share back early.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request

RETURN_S = 10.0                 # the world's wait for every practice service's reply


def cpu_set(spec) -> set[int]:
    """A CPU list ("8-11,32-35") as a set; an empty or malformed list: an empty set."""
    out = set()
    try:
        for part in str(spec or "").split(","):
            if part.strip():
                lo, _, hi = part.strip().partition("-")
                out.update(range(int(lo), int(hi or lo) + 1))
    except ValueError:
        return set()
    return out


def cpu_str(cpus) -> str:
    """A set of CPUs as a CPU list ("8-11,32-35")."""
    s, out, i = sorted(cpus), [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1:
            j += 1
        out.append(str(s[i]) if i == j else f"{s[i]}-{s[j]}")
        i = j + 1
    return ",".join(out)


def tree_tasks(root: int) -> list[int]:
    """Every thread of `root` and of its descendants (/proc): the practice service's own tasks, never another's."""
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    pids, todo = [], [root]
    while todo:
        p = todo.pop()
        pids.append(p)
        todo += kids.get(p, [])
    out = []
    for p in pids:
        try:
            out += [int(t) for t in os.listdir(f"/proc/{p}/task")]
        except OSError:
            continue
    return out


class Lender:
    """The practice service's side: its seat's own vCPUs (PRACTICE_OWN_CPUS) and the one-way return."""

    def __init__(self, own: str | None):
        self.own = cpu_set(own) & set(os.sched_getaffinity(0))
        self.lent = bool(self.own) and self.own != set(os.sched_getaffinity(0))
        self.returned_at = None
        self.lock = threading.Lock()

    def give_back(self) -> dict:
        """Pin every task of this process tree to the seat's own vCPUs and check each one -> the reply
        {"returned", "lent", "cpus", "tasks", "wrong", "ms"} ("cpus": what its tasks may use now)."""
        t0 = time.monotonic()
        with self.lock:
            if not self.lent:               # nothing lent (no PRACTICE_OWN_CPUS, or the container has no more)
                cpus = set(os.sched_getaffinity(0))
                return {"returned": True, "lent": False, "cpus": cpu_str(cpus), "tasks": 0, "wrong": [], "ms": 0.0}
            for tid in tree_tasks(os.getpid()):
                try:
                    os.sched_setaffinity(tid, self.own)
                except OSError:             # gone meanwhile
                    pass
            n, wrong = 0, []
            for tid in tree_tasks(os.getpid()):
                try:
                    allowed = os.sched_getaffinity(tid)
                except OSError:
                    continue
                n += 1
                if not allowed <= self.own:
                    wrong.append(tid)
            if self.returned_at is None and not wrong:
                self.returned_at = time.time()
            return {"returned": not wrong, "lent": True, "cpus": cpu_str(self.own), "tasks": n, "wrong": wrong[:10],
                    "ms": round((time.monotonic() - t0) * 1000, 2)}


def practice_urls(spec: str | None) -> dict[str, str]:
    """RO_LEND_PRACTICE ("A=http://practice_a:8100,B=...") as {seat: url}; {} = nothing lent."""
    out = {}
    for part in str(spec or "").split(","):
        seat, _, url = part.strip().partition("=")
        if seat and url:
            out[seat] = url.rstrip("/")
    return out


def ask_back(urls: dict[str, str], world: set[int], timeout: float = RETURN_S) -> dict:
    """The world's side: ask every seat's practice service to give the world's vCPUs back, at once ->
    {"ok", "wait_s", "seats": {seat: reply + "ok"}}: a seat is ok when its reply says returned and names no vCPU of
    the world's container."""
    t0, out = time.monotonic(), {}

    def one(seat, url):
        try:
            req = urllib.request.Request(url + "/lend/return", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                rep = json.loads(r.read() or b"{}")
        except Exception as exc:  # noqa: BLE001  (an unreachable service: not returned)
            rep = {"returned": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        on_world = cpu_set(rep.get("cpus")) & world
        rep["ok"] = bool(rep.get("returned")) and bool(rep.get("cpus")) and not on_world
        if on_world:
            rep["on_world"] = cpu_str(on_world)
        out[seat] = rep

    threads = [threading.Thread(target=one, args=(s, u), daemon=True) for s, u in urls.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join(max(0.0, timeout + 1 - (time.monotonic() - t0)))
    for s in urls:
        out.setdefault(s, {"returned": False, "ok": False, "error": "no reply"})
    return {"ok": all(r["ok"] for r in out.values()), "wait_s": round(time.monotonic() - t0, 4), "seats": out}
