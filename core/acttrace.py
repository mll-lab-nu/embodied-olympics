"""core 0.5.41, diagnostic (off by default): timestamps of the act cycle's phases, world side.

EO_ACT_TRACE=<path> turns it on: the world thread's step section (due, lock, apply, step, end) and each request's
phases (headers read, body parsed, admission, wake after the effect, reply state composed, reply encoded, reply
written) are appended as rows to an in-memory list and written to <path> (JSON lines) by a daemon thread every 2 s.
Every timestamp is time.monotonic() (the host's clock, so a seat-side trace on the same host lines up). Nothing here
changes what the world does or replies; with the variable unset every hook is a no-op test of a module flag."""
from __future__ import annotations

import json
import threading
import time

from . import taskspec

PATH = taskspec.setting("EO_ACT_TRACE") or ""
on = bool(PATH)
_rows: list = []
_local = threading.local()
mono = time.monotonic


def step(*row):
    """World thread: (k, due, t_in, t_lock, t_apply, t_step, t_end)."""
    _rows.append(("w", *row))


def req_begin(seat, ep):
    _local.r = {"s": seat, "ep": ep, "t_hdr": mono()}


def mark(key, value=None):
    r = getattr(_local, "r", None)
    if r is not None:
        r[key] = mono() if value is None else value


def req_end():
    r = getattr(_local, "r", None)
    if r is not None:
        r["t_sent"] = mono()
        _rows.append(("r", r))
        _local.r = None


def _dump():
    while True:
        time.sleep(2)
        n = len(_rows)
        if not n:
            continue
        rows = _rows[:n]
        del _rows[:n]
        with open(PATH, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if on:
    threading.Thread(target=_dump, name="act-trace-dump", daemon=True).start()
