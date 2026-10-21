"""The operator's stop, shared by every Runner in the process (FWINT2 10-20).

`eo run` runs one Runner in the main thread: SIGTERM / SIGINT raise KeyboardInterrupt there (runner.stop_on_signals).
`eo comp run` runs a Runner per fixture in worker threads, where no signal arrives: the handler sets STOP instead,
the competition stops handing out fixtures, and every running Runner sees it at its next check (the backends' wait
loops, the pause before a refused Run is retried): check() raises KeyboardInterrupt in that thread, so the Runner's
own operator-stop path runs there (collect, release: the compose stack down and the pool-ledger booking freed; seal,
judge void).
"""
from __future__ import annotations

import threading

STOP = threading.Event()


def requested() -> bool:
    return STOP.is_set()


def check() -> None:
    """Raise KeyboardInterrupt in the calling thread when the operator asked to stop."""
    if STOP.is_set():
        raise KeyboardInterrupt("operator stop")


def pause(seconds: float) -> None:
    """Sleep up to `seconds`, ending early (with KeyboardInterrupt) when the operator asks to stop."""
    if STOP.wait(max(0.0, float(seconds))):
        raise KeyboardInterrupt("operator stop")
