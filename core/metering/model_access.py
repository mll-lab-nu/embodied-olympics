"""A seat's model access lost during the preparation, read live from its gateway log (core 0.5.34, Chi 11-05 option C).

The world gives the time a seat could not reach its model service in the preparation back to that seat: its own
preparation deadline moves later by it, up to the Task's cap (TaskSpec integrity.tolerance.model_access_lost
prep_giveback_max_s; core/phases.py). This module measures that time from the seat's gateway log (think_calls_<seat>.jsonl,
next to its usage file; the metering proxy writes one record per request when it ends).

The arithmetic is the model access rule's (framework/judge/gateway.py: model_access, outage_summary with moved_on): a
failed model call of a service-side cause (platform: the gateway's account or routing, external: the provider,
undetermined) costs the time from its start to the start of the seat's next call (also a call the seat sent while the
failed one was still open: its client gave up on it), to its own end when no call followed; the gateway's own 429
waits count too; overlaps count once. The agent's own failures (bad requests, its budget, its client going away) cost
nothing. The judge keeps its own copy (a judge rule is frozen with the Task); framework/judge/tests/test_judge.py checks
that both agree on the same calls.

A call is seen once its record is written (when it ends): a call still open is not counted yet. Standard library only.
"""
from __future__ import annotations

import bisect
import json
import os

AGENT_STATUS = {400, 413, 422}
PLATFORM_STATUS = {401, 403, 402, 404, 429}
DOWNSTREAM_ERRORS = {"BrokenPipeError", "ConnectionAbortedError"}
AMBIGUOUS_ERRORS = {"ConnectionResetError"}
UPSTREAM_ERRORS = {"ConnectionResetError", "TimeoutError", "timeout", "IncompleteRead", "RemoteDisconnected",
                   "URLError", "ProtocolError", "ChunkedEncodingError", "ReadTimeout", "SSLError", "OSError",
                   "HTTPException", "ConnectionRefusedError"}
SERVICE_CLASSES = ("platform", "external", "undetermined")


def _num(v, default):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def cause_class(rec: dict) -> str | None:
    """The cause class of a failed call (agent | platform | external | undetermined; gateway.py cause()), None for a
    successful call or a record that is not a model call."""
    if rec.get("blocked"):
        return "agent"
    if not rec.get("model_call"):
        return None
    status, err = rec.get("status"), rec.get("error")
    if status == 200 and rec.get("completed") is True:
        return None
    if rec.get("budget_refused"):
        return "agent"
    name = err.split("(")[0].split(":")[0].strip() if isinstance(err, str) else None
    if name in DOWNSTREAM_ERRORS and status in (None, 200):
        return "agent"
    if name in AMBIGUOUS_ERRORS and status in (None, 200):
        return "undetermined"
    if err == "missing_upstream_credentials":
        return "platform"
    moves = (rec.get("azure_failovers") or rec.get("failovers") or [])
    if moves:
        why = " ".join(str(m.get("reason", "")) for m in moves if isinstance(m, dict)).lower()
        if "rate_limit" in why or "429" in why:
            return "platform"
        if isinstance(status, int) and (status in AGENT_STATUS or status == 404):
            return "platform"
    if isinstance(status, int) and not isinstance(status, bool):
        if status in AGENT_STATUS:
            return "agent"
        if status in PLATFORM_STATUS:
            return "platform"
        if 500 <= status < 600:
            return "external"
        if status == 200:
            return "external"
    if name in UPSTREAM_ERRORS:
        return "external"
    return "undetermined"


def lost_spans(records: list) -> list:
    """[(start, end)]: the merged spans of model access a seat lost (service-side causes, moved_on; the gateway's own
    429 waits), in time order."""
    calls = [r for r in records if isinstance(r, dict) and r.get("model_call")]
    starts, failed, spans = [], [], []
    for rec in calls:
        stop = _num(rec.get("t1"), _num(rec.get("t0"), 0.0))
        start = min(_num(rec.get("t0"), stop), stop)
        bisect.insort(starts, start)
        if cause_class(rec) in SERVICE_CLASSES:
            failed.append((start, stop))
        rt = rec.get("retries") if isinstance(rec.get("retries"), list) else []
        for r in rt:
            if isinstance(r, dict):
                wait = _num(r.get("wait_s"), 0.0)
                if wait > 0:
                    at = _num(r.get("at"), stop)
                    spans.append((at, at + wait))
    for start, stop in failed:
        j = bisect.bisect_left(starts, stop)
        until = starts[j] if j < len(starts) else stop       # the seat's first call after this one ended
        i = bisect.bisect_right(starts, start)
        if i < len(starts) and starts[i] < stop:
            until = starts[i]                                # it sent another call while this one was still open
        spans.append((start, until))
    out: list = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def within(spans: list, lo: float, hi: float) -> float:
    """Seconds of `spans` inside [lo, hi]."""
    return sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in spans)


class SeatAccess:
    """One seat's gateway log, read incrementally (only complete lines; a replaced file is read again)."""

    def __init__(self, calls_file: str | None):
        self.calls_file = calls_file
        self.offset = 0
        self.records: list = []

    def read(self) -> None:
        if not self.calls_file:
            return
        try:
            with open(self.calls_file, "rb") as f:
                f.seek(0, os.SEEK_END)
                if f.tell() < self.offset:
                    self.offset, self.records = 0, []
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return
        end = data.rfind(b"\n")
        if end < 0:
            return
        self.offset += end + 1
        for line in data[:end].splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and rec.get("model_call"):
                    self.records.append(rec)

    def lost_between(self, lo: float, hi: float) -> float:
        """Seconds of model access lost inside [lo, hi] (epoch seconds) by the calls logged so far."""
        return within(lost_spans(self.records), lo, hi)
