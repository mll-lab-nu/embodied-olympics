"""The Runner's integrity monitor (decided 10-21: integrity.abort = at_breach, on by default).

While the match runs, every POLL_S seconds the monitor reads the backend's live readings (Backend.live_metrics: the
Host's integrity block of final.json, each model seat's time lost to model-service failures from the live gateway
log) and compares the maximum and cumulative ones with the Task's tolerance:

  world_lag_max_s     the world's single lag spike over integrity.tolerance.world_lag_max_s (2.0 s): where "world"
  model access lost   a seat's lost time over max(min_s, match_fraction x the Task's WORST-CASE session duration,
                      preparation + match) + the preparation give-back cap: a
                      certain breach, since the verdict's threshold uses the actual duration (t0 to the match end),
                      which is never longer (termination.wall_bound_s; without declared bounds the safety cap
                      wall_cap_s, both counted from t0, which no legal session outlasts; + the give-back cap, by
                      which the preparation may grow), and the verdict leaves out at most the cap (the given-back
                      preparation outage). where "gateway.<seat>" (the gateway: platform),
                      "provider.<seat>" (external), "model.<seat>" (undetermined or mixed)

A turn-based Task (protocol not realtime, its timing tolerances recorded as n/a) is judged on model access
lost only: no world-lag spike stops its match (framework/judge/checks.py timing_not_applicable).

Ratios (the lag p99, late-step p99, render and plan miss fractions) can still come back under their tolerance and are
judged after the match. At a breach the monitor records the platform event integrity_breach {metric, value, limit,
where, seat?} and ends the match through the Host's management channel (Backend.abort, reason integrity_abort): the
Host ends it as a platform fault, the Judge gives termination integrity_abort and the fault's class by `where`, and the
Runner reruns the fixture. The monitor is off only when the Task does not declare at_breach, or for a non-official
fixture whose Runner option integrity_abort (EO_INTEGRITY_ABORT) is "off" (diagnostic runs that want the whole match).

Always on, like the no-arrival safeguard (2026-10-29): a seat whose gateway cannot authenticate (more than
CREDENTIAL_ABORT max_consecutive model calls in a row failed as "credentials not set in the sidecar" or 401 / 403,
within its first window_s) cannot play; waiting for the model-access tolerance cost a host 34 min once. The monitor
records integrity_breach {metric credential_failures, where credentials.<seat>} and ends the match the same way: the
world's final.json gets the platform fault integrity_abort at credentials.<seat>, the Judge voids the Run (an integrity
abort), and the Runner does not rerun it (credential_stop: the same credentials would fail again). Transient errors
(5xx, 429, broken streams) never count toward it.

Also always on, at any time of the session (2026-11-06): a seat whose account rejects its calls later on (a login
replaced mid-session: every call 401) is stopped within SEAT_AUTH_LOST (5 rejected calls in a row, or 120 s of them
with no call reaching the model): platform events seat_auth_lost and integrity_breach {metric seat_auth_lost, where
gateway.<seat>}, the Judge's platform model_access_lost of that seat. The Runner's rerun then waits for fresh
credentials: its pre-start credential probe (framework/run/credprobe.py) refuses a start on rejected ones.

A backend that cannot reach the match (a remote one whose ssh link is down: base.TransportFault) gives no reading,
and that says nothing about the world: the monitor retries with a back-off (up to LINK_BACKOFF_MAX_S between tries),
keeps the match running however long the outage lasts, and judges the heartbeat again on the next reading. Where a
controller next to the world judges the beat on its own clock (heartbeat.node), its verdict counts, including a stall
that happened while the link was down. If the match ended normally while the link was down and the node saw a stall
over max_stall_s in that time, the result stays valid: the monitor only records the platform event
heartbeat_stall_seen, which the Judge does not turn into a fault.
"""
from __future__ import annotations

import os
import threading

POLL_S = float(os.environ.get("EO_MONITOR_POLL_S", 5.0))
LINK_BACKOFF_MAX_S = float(os.environ.get("EO_LINK_BACKOFF_MAX_S", 60.0))


def enabled(task, fixture: dict, options: dict) -> bool:
    integ = (getattr(task, "taskspec", None) or {}).get("integrity") or {}
    if integ.get("abort") != "at_breach":
        return False
    switch = str(options.get("integrity_abort") or os.environ.get("EO_INTEGRITY_ABORT") or "on").lower()
    return switch != "off" or fixture.get("kind") == "official"      # an official match is always guarded


def worst_session_s(taskspec: dict) -> float | None:
    """The Task's worst-case session duration, preparation and match (the model access rule counts the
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
    from framework.judge.checks import timing_not_applicable  # noqa: PLC0415
    tol = (taskspec.get("integrity") or {}).get("tolerance") or {}
    lim = tol.get("world_lag_max_s")
    lag = readings.get("world_lag_max_s")
    # a turn-based Task has no timing threshold: only model access lost below can stop its match
    if not timing_not_applicable(taskspec) and isinstance(lim, (int, float)) and isinstance(lag, (int, float)) and \
            lag > lim:
        return {"metric": "world_lag_max_s", "value": lag, "limit": lim, "where": "world"}
    access = readings.get("model_access") or {}
    if access:
        tol = model_access_limit(taskspec)
        cap = gateway.giveback_cap(tol)
        worst = worst_session_s(taskspec)
        limit = round(gateway.access_threshold(tol, None if worst is None else worst + cap) + cap, 1)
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


# The early stop for a seat whose gateway cannot authenticate (2026-10-29): more than `max_consecutive` model calls in a
# row failed as platform/credentials (the variable is not set in the sidecar) or platform/auth (401 / 403; the judge's
# gateway.cause), each started within `window_s` of the seat's first model call. In the 856 seat logs on record by
# 10-29 such a run never recovered and always began at the seat's first call (24 x 401 over 1834 s; twice 11 x "not
# set in the sidecar" over ~185 s, the harness's retry ladder at 0, 0.6, 1.8, 3.9 ... s), while the transient errors
# are of other causes (429 runs up to 9 calls, 5xx and broken streams longer) and never count here. Three in a row take
# the harness about 2 s; one stray 401 alone does not stop a match. window_s covers that retry ladder (~3 min); a later
# loss of access is SEAT_AUTH_LOST's (below).
CREDENTIAL_ABORT = {"max_consecutive": 2, "window_s": 300.0}
CREDENTIAL_CODES = {("platform", "credentials"), ("platform", "auth")}


def credential_failures(records: list, window_s: float | None = None) -> dict | None:
    """The longest run of consecutive model calls of one seat that failed for its credentials (CREDENTIAL_CODES) among
    the calls started within `window_s` of its first model call: {count, codes, first_t0, last_t0}; None without one.
    Any other model call (a success, a transient error) ends a run."""
    from framework.judge import gateway  # noqa: PLC0415
    window = CREDENTIAL_ABORT["window_s"] if window_s is None else float(window_s)

    def start(r):
        v = r.get("t0") if isinstance(r.get("t0"), (int, float)) else r.get("t1")
        return float(v) if isinstance(v, (int, float)) else 0.0
    calls = sorted((r for r in records if isinstance(r, dict) and r.get("model_call")), key=start)
    if not calls:
        return None
    t0 = start(calls[0])
    best, run = None, []
    for r in calls:
        if start(r) - t0 > window:
            break
        c = gateway.cause(r)
        if c in CREDENTIAL_CODES:
            run.append((r, c))
            if best is None or len(run) > best["count"]:
                best = {"count": len(run), "codes": sorted({f"{k[0]}/{k[1]}" for _, k in run}),
                        "first_t0": start(run[0][0]), "last_t0": start(r)}
        else:
            run = []
    return best


def credential_breach(readings: dict) -> dict | None:
    """The first seat whose gateway cannot authenticate (credential_failures over CREDENTIAL_ABORT), or None:
    {metric, value, limit, where: credentials.<seat>, seat, codes, window_s}."""
    limit = CREDENTIAL_ABORT["max_consecutive"]
    for seat, acc in sorted((readings.get("model_access") or {}).items()):
        cf = (acc or {}).get("credential_failures") or {}
        if cf.get("count", 0) > limit:
            return {"metric": "credential_failures", "value": cf["count"], "limit": limit,
                    "where": f"credentials.{seat}", "seat": seat, "codes": cf.get("codes") or [],
                    "window_s": CREDENTIAL_ABORT["window_s"]}
    return None


# Whole-session loss of model access (REH1106, 2026-11-05: a subscription's login was replaced 2 h into a session; its
# seat's next 125 calls all answered 401 and the match was voided only 30 min later, by the model-access tolerance):
# at ANY time in the preparation or the match, a seat whose CURRENT run of credential failures (CREDENTIAL_CODES: 401 /
# 403, credentials not set in the sidecar) reaches max_consecutive calls, or spans no_success_s seconds from its first
# to its last failure with at least min_failures of them, has lost its account: the monitor records the platform events
# seat_auth_lost {seat, count, codes, ...} (for whoever delivers the credentials: quarantine the account, re-deliver)
# and integrity_breach {metric seat_auth_lost, where gateway.<seat>}, and ends the match (the Judge: platform
# model_access_lost of that seat, void). The Runner may rerun the fixture; its pre-start credential probe
# (framework/run/credprobe.py) refuses the rerun until the seat's credentials were re-delivered.
# A call that reached the model (a success, or the model's own 400 / 413 / 422, or a client that left while the answer
# streamed) ends the run; transient errors (429 and the gateway's own 429 waits, 5xx, broken streams, connection
# errors) neither count nor end it: a rate limit is the account's quota, not lost access. The logs on record have no
# 401 / 403 between successes of one seat in more than 2 in a row; the harnesses' retry ladders send 5 calls in well
# under 120 s. Environment overrides: EO_SEAT_AUTH_MAX_CONSECUTIVE, EO_SEAT_AUTH_NO_SUCCESS_S.
SEAT_AUTH_LOST = {"max_consecutive": int(os.environ.get("EO_SEAT_AUTH_MAX_CONSECUTIVE") or 5),
                  "no_success_s": float(os.environ.get("EO_SEAT_AUTH_NO_SUCCESS_S") or 120.0),
                  "min_failures": 2}


def _reached_model(c) -> bool:
    """The call reached the model (its credentials were accepted): a success, the model's own refusal of the request,
    or a client that left while the answer streamed."""
    from framework.judge import gateway  # noqa: PLC0415
    return c is None or (c[0] == "agent" and (c[1] in gateway.AGENT_STATUS.values() or c[1] == "client_disconnect"))


def auth_streak(records: list) -> dict | None:
    """The seat's CURRENT run of credential failures (CREDENTIAL_CODES) since its last call that reached the model, at
    any time of the session: {count, codes, first_t0, last_t0, span_s, last_ok_t0}; None when its latest such call
    succeeded or it has no failure of that kind since."""
    from framework.judge import gateway  # noqa: PLC0415

    def start(r):
        v = r.get("t0") if isinstance(r.get("t0"), (int, float)) else r.get("t1")
        return float(v) if isinstance(v, (int, float)) else 0.0
    calls = sorted((r for r in records if isinstance(r, dict) and r.get("model_call")), key=start)
    run, codes, last_ok = [], set(), None
    for r in calls:
        c = gateway.cause(r)
        if c in CREDENTIAL_CODES:
            run.append(start(r))
            codes.add(f"{c[0]}/{c[1]}")
        elif _reached_model(c):
            run, codes, last_ok = [], set(), start(r)
    if not run:
        return None
    return {"count": len(run), "codes": sorted(codes), "first_t0": run[0], "last_t0": run[-1],
            "span_s": round(run[-1] - run[0], 3), "last_ok_t0": last_ok}


def seat_auth_breach(readings: dict, limits: dict | None = None) -> dict | None:
    """The first seat that lost its account mid-session (auth_streak over SEAT_AUTH_LOST), or None:
    {metric seat_auth_lost, value (the failures in a row), limit, where gateway.<seat>, seat, codes, first_t0, last_t0,
    span_s, no_success_s}."""
    lim = dict(SEAT_AUTH_LOST, **(limits or {}))
    for seat, acc in sorted((readings.get("model_access") or {}).items()):
        st = (acc or {}).get("auth_streak") or {}
        n = int(st.get("count") or 0)
        if n >= lim["max_consecutive"] or (n >= lim["min_failures"] and
                                           float(st.get("span_s") or 0) >= lim["no_success_s"]):
            return {"metric": "seat_auth_lost", "value": n, "limit": lim["max_consecutive"],
                    "where": f"gateway.{seat}", "seat": seat, "codes": st.get("codes") or [],
                    "first_t0": st.get("first_t0"), "last_t0": st.get("last_t0"), "span_s": st.get("span_s"),
                    "no_success_s": lim["no_success_s"]}
    return None


def seat_auth_lost(run_dir) -> dict | None:
    """The Run's seat_auth_lost event (the monitor's whole-session stop), or None."""
    for e in _run_events(run_dir):
        if e.get("ev") == "seat_auth_lost":
            return e
    return None


def _run_events(run_dir) -> list:
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    try:
        lines = (Path(run_dir) / "platform" / "events.jsonl").read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict):
            out.append(e)
    return out


def credential_stop(run_dir) -> dict | None:
    """The Runner's credential stop of a Run (its integrity_breach event at credentials.<seat>), or None: a rerun of the
    same fixture would fail the same way, so the Runner does not rerun it."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    try:
        lines = (Path(run_dir) / "platform" / "events.jsonl").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict) and e.get("ev") == "integrity_breach" and e.get("metric") == "credential_failures":
            return e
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
    (or no reading at all from a backend that reached the match: the world's container frozen or gone) is a platform
    hang. During a review freeze and the preparation the world does not step by rule: only the Host's own beat
    counts then. A reading the backend could not take (TransportFault) is never passed here.

    With `node` in the beat (a controller next to the world judged it on its own clock: host_s, world_s, worst_s)
    that judgment counts, and here only whether the controller's own summary time `t` still moves."""

    def __init__(self, limit: float, clock=None):
        import time  # noqa: PLC0415
        self.limit, self.clock = limit, clock or time.time
        self.beat = self.steps = None            # (value, wall time it last changed)
        self.phase = None
        self.ctl = None                          # (the controller's summary time, wall time it last changed)

    def see(self, hb: dict | None) -> dict | None:
        now = self.clock()
        node = (hb or {}).get("node")
        if isinstance(node, dict) and isinstance(node.get("host_s"), (int, float)):
            return self._node(node, now)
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

    def _node(self, node: dict, now: float) -> dict | None:
        if self.ctl is None or node.get("t") != self.ctl[0]:
            self.ctl = (node.get("t"), now)
        host, world = float(node.get("host_s") or 0), float(node.get("world_s") or 0)
        worst = max(float(node.get("worst_s") or 0), host, world)   # the longest stall the node saw, this one too
        ctl = now - self.ctl[1]                  # the controller stopped writing (its node frozen or gone)
        stalled = max(worst, ctl)
        if stalled > self.limit:
            kind = "controller" if ctl > worst else (node.get("worst_kind") or ("host" if host >= world else "world"))
            return {"metric": "max_stall_s", "value": round(stalled, 1), "limit": self.limit, "where": "world_stall",
                    "stalled": kind, "judged": "node"}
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
        self.link_down_since: float | None = None   # no reading from the backend since (TransportFault)
        self.link_fails = 0
        self.link = {"failures": 0, "outages": 0, "longest_s": 0.0}
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def start(self) -> "Monitor":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.halt.set()

    def set(self) -> None:                     # the Runner's old interface (a threading.Event)
        self.stop()

    def _watch(self) -> None:
        from framework.backends.base import TransportFault  # noqa: PLC0415
        delay = self.poll_s
        while not self.halt.wait(delay):
            delay = self.poll_s
            try:
                readings = self.backend.live_metrics(self.h) or {}
            except TransportFault as e:              # the match could not be reached: nothing about the world
                delay = self._link_lost(e)
                continue
            except Exception:  # noqa: BLE001  (no reading: the heartbeat sees nothing new)
                readings = {}
            self._link_back()
            if readings.get("over"):                 # the match is over: the Judge has the rest
                self._stall_after_the_end(readings.get("heartbeat"))
                return
            hb = readings.get("heartbeat")
            found = credential_breach(readings)      # always: a seat that cannot reach its model cannot play
            if found is None:                        # always: a seat whose account was lost mid-session
                found = seat_auth_breach(readings)
                if found is not None:
                    self._seat_auth_event(found)
            if found is None and self.guard:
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

    def _seat_auth_event(self, found: dict) -> None:
        """The platform event seat_auth_lost: the seat, how many calls in a row its account rejected and since when
        (what a driver reads to quarantine the account and re-deliver credentials before the rerun)."""
        row = {k: found.get(k) for k in ("seat", "codes", "first_t0", "last_t0", "span_s")}
        row.update(count=found.get("value"), action="quarantine the seat's account; re-deliver its credentials "
                   "before the next start")
        self.log(f"seat_auth_lost: seat {found.get('seat')}: {found.get('value')} model calls in a row rejected "
                 f"({', '.join(found.get('codes') or [])}) over {found.get('span_s')} s")
        try:
            self.backend.record_event(self.h, "seat_auth_lost", **row)
        except Exception as e:  # noqa: BLE001
            self.log(f"seat_auth_lost event not recorded: {e}")

    def _link_lost(self, e) -> float:
        """One failed reading: count it, say it once, and wait longer before the next (doubling up to
        LINK_BACKOFF_MAX_S). The match goes on; the backend records the outage as its own platform event."""
        import time  # noqa: PLC0415
        if self.link_down_since is None:
            self.link_down_since, self.link_fails = time.time(), 0
            self.log(f"monitor: no reading ({str(e)[:160]}): the link to the match, not the world; retrying")
        self.link_fails += 1
        self.link["failures"] += 1
        return min(LINK_BACKOFF_MAX_S, self.poll_s * (2 ** min(self.link_fails, 8)))

    def _link_back(self) -> None:
        import time  # noqa: PLC0415
        if self.link_down_since is None:
            return
        down = time.time() - self.link_down_since
        self.link["outages"] += 1
        self.link["longest_s"] = max(self.link["longest_s"], round(down, 1))
        self.log(f"monitor: reading again after {down:.0f} s ({self.link_fails} failed)")
        self.link_down_since, self.link_fails = None, 0

    def _stall_after_the_end(self, hb) -> None:
        """The match ended while the monitor could not see it: a stall the node's controller saw in that time is
        recorded (heartbeat_stall_seen), not acted on: the match's result stays valid."""
        node = (hb or {}).get("node") or {}
        worst = node.get("worst_s")
        if not self.guard or self.heartbeat is None or not isinstance(worst, (int, float)) or \
                worst <= self.heartbeat.limit:
            return
        found = {"metric": "max_stall_s", "value": worst, "limit": self.heartbeat.limit, "where": "world_stall",
                 "stalled": node.get("worst_kind"), "judged": "node", "from": node.get("worst_from")}
        self.log(f"heartbeat_stall_seen: {worst} s > {self.heartbeat.limit} s (the match already over)")
        try:
            self.backend.record_event(self.h, "heartbeat_stall_seen", **found)
        except Exception as e:  # noqa: BLE001
            self.log(f"heartbeat_stall_seen event not recorded: {e}")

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
