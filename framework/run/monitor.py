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


FORCE_END_S = float(os.environ.get("EO_FORCE_END_S", 60.0))   # after an abort the Host did not carry out
HEARTBEAT_DEFAULT_S = 30.0


def max_stall_s(taskspec: dict) -> float | None:
    """timing.heartbeat.max_stall_s of a realtime Task (the draft's 30 s when it declares none); None for a turn-based
    one (its world moves only when a seat acts and its Host reports only then: no heartbeat to read)."""
    if taskspec.get("protocol") not in (None, "realtime"):
        return None
    v = ((taskspec.get("timing") or {}).get("heartbeat") or {}).get("max_stall_s")
    return float(v) if isinstance(v, (int, float)) and v > 0 else HEARTBEAT_DEFAULT_S


def arrival_deadline_s(taskspec: dict) -> float:
    """Safeguard (b): seconds after the world's service start by which some seat must have opened its session: the
    start barrier's wait plus the whole preparation window (a later arrival could not start before its deadline)."""
    timing = taskspec.get("timing") or {}
    wait = (timing.get("start_barrier") or {}).get("t0_wait_s") or 600.0
    return float(wait) + float(timing.get("prepare_s") or 1800.0)


class Heartbeat:
    """The world-progress heartbeat (decided 10-21): the Host rewrites final.json every second (core 0.4.0's
    reporter: elapsed_s grows) and, while the match runs, its step count grows. Neither for max_stall_s wall seconds
    (or no reading at all: the world's container frozen or gone) is a platform hang. During a review freeze and the
    preparation the world does not step by rule: only the Host's own beat counts then."""

    def __init__(self, limit: float, clock=None):
        import time  # noqa: PLC0415
        self.limit, self.clock = limit, clock or time.time
        self.beat = self.steps = None            # (value, wall time it last changed)
        self.phase = None

    def see(self, hb: dict | None) -> dict | None:
        now = self.clock()
        if hb:
            if self.beat is None or hb.get("elapsed_s") != self.beat[0]:
                self.beat = (hb.get("elapsed_s"), now)
            if self.steps is None or hb.get("steps") != self.steps[0] or hb.get("phase") != self.phase:
                self.steps = (hb.get("steps"), now)
            self.phase = hb.get("phase")
        if self.beat is None:                    # no Host seen yet: the backend's own start-up bounds apply
            return None
        host = now - self.beat[1]
        world = now - self.steps[1] if self.phase == "running" else 0.0
        stalled = max(host, world)
        if stalled > self.limit:
            return {"metric": "max_stall_s", "value": round(stalled, 1), "limit": self.limit, "where": "world_stall",
                    "stalled": "host" if host >= world else "world"}
        return None


class Monitor:
    """One Run's monitor thread: start(), stop(). Integrity breaches and the heartbeat (when integrity.abort =
    at_breach is on: `guard`) and safeguard (b), no seat arrived (always). `fired` holds what ended the match."""

    def __init__(self, backend, h, taskspec: dict, log, poll_s: float | None = None, guard: bool = True):
        self.backend, self.h, self.taskspec, self.log = backend, h, taskspec, log
        self.poll_s = POLL_S if poll_s is None else float(poll_s)
        self.guard = guard
        limit = max_stall_s(taskspec) if guard else None
        self.heartbeat = Heartbeat(limit) if limit else None
        self.no_arrival_after = arrival_deadline_s(taskspec)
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
            except Exception:  # noqa: BLE001  (no reading: the heartbeat sees nothing new)
                readings = {}
            if readings.get("over"):                 # the match is over: the Judge has the rest
                return
            hb = readings.get("heartbeat")
            found = None
            if self.guard:
                found = breach(readings, self.taskspec)
                if found is None and self.heartbeat is not None:
                    found = self.heartbeat.see(hb)
            if found:
                self.end(found)
                return
            if hb and not hb.get("t0") and not hb.get("arrivals") and \
                    (hb.get("elapsed_s") or 0) >= self.no_arrival_after:
                self.end({"metric": "no_arrival", "value": hb.get("elapsed_s"), "limit": self.no_arrival_after,
                          "where": "no_arrival"}, event="no_arrival", reason="no_arrival")
                return

    def end(self, found: dict, event: str = "integrity_breach", reason: str = "integrity_abort") -> None:
        """Record what happened and end the match through the Host's management channel; a Host that does not end
        it within FORCE_END_S (hung, frozen) gets its world stopped (Backend.force_end)."""
        self.fired = found
        self.log(f"{event}: {found['metric']} {found['value']} > {found['limit']} at {found['where']}: ending the "
                 "match (management channel)")
        try:
            self.backend.record_event(self.h, event, **found)
        except Exception as e:  # noqa: BLE001
            self.log(f"{event} event not recorded: {e}")
        try:
            self.backend.abort(self.h, reason, found["where"])
        except Exception as e:  # noqa: BLE001
            self.log(f"abort failed: {e}")
        if self.halt.wait(FORCE_END_S):
            return                                   # the backend's wait ended (the Runner stopped the monitor)
        try:
            over = (self.backend.live_metrics(self.h) or {}).get("over")
        except Exception:  # noqa: BLE001
            over = False
        if not over:
            self.log(f"the Host did not end the match within {FORCE_END_S:g} s: stopping the world")
            try:
                self.backend.force_end(self.h, found["where"])
            except Exception as e:  # noqa: BLE001
                self.log(f"force end failed: {e}")
