"""The Runner's integrity monitor (the lead's decision 10-21, FWSPEC-4 ①: integrity.abort = at_breach, on by default).

While the match runs, every POLL_S seconds the monitor reads the backend's live readings (Backend.live_metrics: the
Host's integrity block of final.json, each model seat's time lost to model-service failures from the live gateway
log) and compares the maximum and cumulative ones with the Task's tolerance:

  world_lag_max_s     the world's single lag spike over integrity.tolerance.world_lag_max_s (2.0 s): where "world"
  model access lost   a seat's lost time over max(min_s, match_fraction x the Task's WORST-CASE session duration,
                      preparation + match; Chi 10-21): a certain breach, since the verdict's threshold uses the
                      actual duration (t0 to the match end), which is never longer (termination.wall_bound_s; without
                      declared bounds the safety cap wall_cap_s, both counted from t0, which no legal session
                      outlasts). where "gateway.<seat>" (the gateway: platform),
                      "provider.<seat>" (external), "model.<seat>" (undetermined or mixed)

Ratios (the lag p99, late-step p99, render and plan miss fractions) can still come back under their tolerance and are
judged after the match. At a breach the monitor records the platform event integrity_breach {metric, value, limit,
where, seat?} and ends the match through the Host's management channel (Backend.abort, reason integrity_abort): the
Host ends it as a platform fault, the Judge gives termination integrity_abort and the fault's class by `where`, and the
Runner reruns the fixture. The monitor is off only when the Task does not declare at_breach, or for a non-official
fixture whose Runner option integrity_abort (EO_INTEGRITY_ABORT) is "off" (diagnostic runs that want the whole match).
"""
from __future__ import annotations

import os
import threading

POLL_S = float(os.environ.get("EO_MONITOR_POLL_S", 5.0))


def enabled(task, fixture: dict, options: dict) -> bool:
    integ = (getattr(task, "taskspec", None) or {}).get("integrity") or {}
    if integ.get("abort") != "at_breach":
        return False
    switch = str(options.get("integrity_abort") or os.environ.get("EO_INTEGRITY_ABORT") or "on").lower()
    return switch != "off" or fixture.get("kind") == "official"      # an official match is always guarded


def worst_session_s(taskspec: dict) -> float | None:
    """The Task's worst-case session duration, preparation and match (Chi 10-21: the model access rule counts the
    whole session; wall seconds from t0 to the match end): termination.wall_bound_s when the sport declares its
    bounds, else the safety cap wall_cap_s (both counted from t0)."""
    timing = taskspec.get("timing") or {}
    bound = (taskspec.get("termination") or {}).get("wall_bound_s")
    if isinstance(bound, (int, float)) and bound > 0:
        return float(bound)
    cap = timing.get("wall_cap_s")
    return float(cap) if isinstance(cap, (int, float)) and cap > 0 else None


def model_access_limit(taskspec: dict) -> dict:
    from framework.judge import gateway  # noqa: PLC0415
    tol = ((taskspec.get("integrity") or {}).get("tolerance") or {}).get("model_access_lost")
    return tol if isinstance(tol, dict) else dict(gateway.MODEL_ACCESS_DEFAULT)


def breach(readings: dict, taskspec: dict) -> dict | None:
    """The first maximum / cumulative breach in the live readings, or None: {metric, value, limit, where, seat?}."""
    from framework.judge import gateway  # noqa: PLC0415
    tol = (taskspec.get("integrity") or {}).get("tolerance") or {}
    lim = tol.get("world_lag_max_s")
    lag = readings.get("world_lag_max_s")
    if isinstance(lim, (int, float)) and isinstance(lag, (int, float)) and lag > lim:
        return {"metric": "world_lag_max_s", "value": lag, "limit": lim, "where": "world"}
    access = readings.get("model_access") or {}
    if access:
        limit = gateway.access_threshold(model_access_limit(taskspec), worst_session_s(taskspec))
        for seat, acc in sorted(access.items()):
            classes = gateway.access_faults(acc, limit)
            if not classes:
                continue
            cls = max(classes, key=lambda c: acc.get(gateway.CAUSE_KEYS[c], 0)) if len(classes) > 1 else classes[0]
            prefix = {"platform": "gateway", "external": "provider"}.get(cls, "model")
            return {"metric": "model_access_lost", "value": acc.get("lost_s"), "limit": limit,
                    "where": f"{prefix}.{seat}", "seat": seat,
                    "access": {k: acc.get(k) for k in ("lost_s", "gateway_s", "provider_s", "unknown_s")}}
    return None


class Monitor:
    """One Run's monitor thread: start(), stop(); `fired` holds the breach it ended the match for."""

    def __init__(self, backend, h, taskspec: dict, log, poll_s: float | None = None):
        self.backend, self.h, self.taskspec, self.log = backend, h, taskspec, log
        self.poll_s = POLL_S if poll_s is None else float(poll_s)
        self.halt = threading.Event()
        self.fired: dict | None = None
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def start(self) -> "Monitor":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.halt.set()

    def set(self) -> None:                     # the Runner's old interface (a threading.Event)
        self.stop()

    def _watch(self) -> None:
        while not self.halt.wait(self.poll_s):
            try:
                readings = self.backend.live_metrics(self.h) or {}
            except Exception:  # noqa: BLE001  (a reading that failed is no breach)
                continue
            if readings.get("over"):                 # the match is over: the Judge has the rest
                return
            found = breach(readings, self.taskspec)
            if found:
                self.end(found)
                return

    def end(self, found: dict) -> None:
        """Record the breach and end the match through the Host's management channel."""
        self.fired = found
        self.log(f"integrity breach: {found['metric']} {found['value']} > {found['limit']} at {found['where']}: "
                 "ending the match (management channel)")
        try:
            self.backend.record_event(self.h, "integrity_breach", **found)
        except Exception as e:  # noqa: BLE001
            self.log(f"integrity breach event not recorded: {e}")
        try:
            self.backend.abort(self.h, "integrity_abort", found["where"])
        except Exception as e:  # noqa: BLE001
            self.log(f"abort failed: {e}")
