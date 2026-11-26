"""One action pipeline (core 0.3.0, fw-v1): every act of a seat, sent from the agent's shell (`game act`) or by a
program (`game`, ro_client, raw HTTP), goes through the same steps, in the match (realtime and turn-based) and, for the
boundary step, in the practice service's synchronous worlds (core/practice.py):

    parse_action -> request_id (duplicates) -> admission per (seat, entity) -> ActionQueue.submit -> wait for the
    effect -> record (act_received, cmd, effect rows; the deploy record)

Request ids. An act may carry `request_id` (1-64 characters of [A-Za-z0-9_-]); the reply carries it back. The same id
from the same seat again: while the first request is in flight the second waits for it; once it is done the first
reply comes back with "duplicate": true; either way the act takes effect at most once (an `act_duplicate` row). A
seat's latest MAX_IDS ids are kept. An id is bound to the first request that passes the duplicate check; a request
refused before admission (400, 409, 429) frees its id, so a retry with that id is a new request. ro_client sends an id
with every act and resends with the same id when the connection drops before the reply.

Batches (realtime only). {"acts": [act, ...], "request_id": ...}: every act names its `entity`; an entity twice is a
400 for the whole batch, an entity with an act in flight a 429 for the whole batch (core 0.5.18: an act its layer
refuses, 400 or 409, is refused alone, its result {"entity", "error", "code": invalid | refused}; only a batch whose
every act is refused is refused as a whole); the whole batch takes effect at
the same control-step boundary; the reply is {"call": "act", "results": [{"entity", "took_effect"} | {"entity",
"error"}], "now", "request_id"}.

Admission. One act in flight per (seat, entity) (a seat without entities: one per seat); another one meanwhile is
refused (429), never queued. The HTTP limits of a seat (core/http.py) are derived from its robots (derive_limits),
so that a program that sends one act per robot per control step (and observes) never meets a 429.

Boundaries (ActionQueue; core 0.4.0: the one action-application code of the live match, the practice worlds and the
in-process matches of core/local.py that record the golden episodes; it was called Scheduler, the name stays as an
alias). At a control-step boundary the order is fixed: the layer's per-step command (layer.tick, a platform resource
such as a flight controller's velocity loop) for every seat, then the delayed commands due, then the pending acts in
arrival order; an act whose effect step has not come yet (r + L, the layer's planning budget) keeps its place before
later arrivals.
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from . import taskspec

REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
MAX_IDS = 512                    # request ids kept per seat
DUPLICATE_WAIT_S = 600.0         # a duplicate waits at most this long for the first request's reply
TURN_LIMITS = {"rate_per_s": 20, "open_requests": 4}        # the turn protocol: the limits before core 0.3.0
RATE_FLOOR, OPEN_FLOOR, RATE_SPARE, RATE_MARGIN = 20, 4, 10, 1.25


@dataclass
class Act:
    """One act as the pipeline handles it (a batch is several, sharing request_id and arrival)."""
    seat: str
    entity: str
    cmd: dict
    request_id: str | None
    seen: int | None
    arrived: float
    batch: tuple[int, int] = (0, 1)              # (position, batch size)


def derive_limits(dt: float, slowdown: float, entities: dict[str, int], spec=None, protocol: str = "realtime",
                  in_flight: int = 1) -> dict:
    """The HTTP limits of every seat: {seat: {"rate_per_s", "open_requests", "in_flight_per_robot": K,
    "in_flight_per_entity": K (the name before 0.4.0), "robots", "from"}}.

    act.limits = "derived" (TaskSpec, default): period_s = dt x slowdown, n = the seat's robots, K = in_flight (acts
    per robot received and not yet in effect: L + 1 by default, core/realtime.py); rate_per_s = max(20,
    ceil(1.25 n / period_s) + 10) (10: observations and status; the rate is the control period's, whatever K),
    open_requests = max(4, n K + 3) (eo-seat/1 9.9: K open act requests per robot, each waiting for its effect). The
    turn protocol keeps 20 / s and 4. The floors are the limits before core 0.3.0, so no task is tighter than it was.
    act.limits = {"rate_per_s", "open_requests"}: those, for every seat. `spec`: the TaskSpec (core/taskspec.py) or
    None (derived)."""
    fixed = (getattr(spec, "options", None) or {}).get("act.limits", "derived") if spec is not None else "derived"
    k_cap = max(1, int(in_flight or 1))
    out = {}
    for seat, n in entities.items():
        n = max(1, int(n or 0))
        if isinstance(fixed, dict):
            lim = {"rate_per_s": int(fixed["rate_per_s"]), "open_requests": int(fixed["open_requests"]),
                   "from": "taskspec"}
        elif protocol == "turn":
            lim = {**TURN_LIMITS, "from": "turn"}
        else:
            period = float(dt) * float(slowdown)
            if not period > 0:
                raise ValueError("derive_limits: dt x slowdown must be positive")
            per_s = round(RATE_MARGIN * n / period, 9)          # 1.25 x 2 / 0.02 must give 125, not 125.00000000000001
            lim = {"rate_per_s": max(RATE_FLOOR, math.ceil(per_s) + RATE_SPARE),
                   "open_requests": max(OPEN_FLOOR, n * k_cap + 3), "from": "derived"}
        kk = 1 if protocol == "turn" else k_cap
        out[seat] = {**lim, "in_flight_per_robot": kk, "in_flight_per_entity": kk, "robots": n}
    return out


class ActionQueue:
    """The boundary step, shared by the match (core/realtime.py), the practice service's synchronous worlds
    (core/practice.py) and the in-process matches (core/local.py: the golden recordings). Items are dicts the caller
    makes: {"seat", "entity", "cmd", "prepared", "unit", "arrived" (clock() of the arrival), "received" (the step the
    world was at when the act was admitted: its receive step r), "seen" (optional, diagnostics: the step of the latest
    world state the seat had been sent; None or absent: unknown)} plus anything the caller needs back.

    Effect step (core 0.5.0, decided 10-28; eo-seat/1 9.3): an act received at step r takes effect at the boundary
    e = r + L (r: the step the world is at when the service admits it, the same rule for every seat and never the
    seat's own `seen`; L: the action layer's planning budget, TaskSpec action.layer_delay_steps, 0 when not declared
    and 0 on the joint layer). There is no declared reaction delay any more (core 0.2.18 - 0.4.9 had D, e = r + D + L):
    a program's own compute and transport time is the program's business, the world does not wait for it. The queue
    sets "earliest" = e; an item submitted after its e (the planning or the world ran late) takes effect at the next
    boundary and its result names late_steps. An item without "received" (core/local.py's built-in players) takes
    effect at the next boundary.

    When an item is resolved it gets either "result" (the reply's took_effect: step, t_sim, wall_s_after_request,
    late_steps when late, and the layer's reply fields; a delayed effect also names its effect_step; core 0.5.0: no
    seen_step / reaction_delay_steps, they came with D) and "images" (reply_job's job, immediate effects only) or
    "dropped" (why).

    Planning ahead (core 0.4.1): a layer that has the attribute `lead_steps` gets L there (the queue sets it), so its
    snapshot (taken under the lock at the receipt step r = match.k) can plan, in the layer's plan worker, for the
    effect step r + lead_steps, and its lower() at that step is cheap (an act whose plan arrives later takes effect
    late, and the layer re-times it from the state then). core/local.py and the practice worlds have no wall clock:
    their acts take effect at their boundary (core/local.py: lead_steps = 0), planned synchronously.

    Platform commands (core 0.4.1, eo-world/1 optional hook Match.platform_commands(k, wait) -> [(side, low)]): the
    commands of a platform side (a scripted opponent inside the world) that take effect at the boundary before step k,
    e.g. a stroke its planner computed off the world thread from a snapshot of an earlier step. They are applied right
    after the layer's ticks through apply(side, low, None, "platform"), so they are recorded as command rows and the
    replay applies them at the same step (it never plans). `wait` = platform_wait: True where there is no wall clock
    (core/local.py, the practice service's synchronous worlds: the plugin waits for every command due at k, so the
    match is a function of its inputs), False in real time (the world never waits: a command takes effect when its
    planner has it, core/realtime.py).

    Platform parity (core 0.4.7, core/parity.py; core 0.5.0): a platform side's command follows a seat's
    act's rule, e = r + L: r is the step at which the queue receives it (the boundary where platform_commands returns
    it), L the seat's planning budget; it is held until then. Its planner's own time is its program latency, as a
    seat program's is: never a plan miss. A command that names its decision step (`decided_step`, the step of the
    world state it answers, and optionally `info_steps` {channel: step}) is measured: its program latency = effect step
    - decision step (platform_parity: {side: ParityStats}); the two fields are stripped before apply. A command without
    decided_step is counted as untimed.

    The caller's hooks:
        apply(seat, low, item, when) -> info   apply one low-level command to the match (and record it); when =
                                               "tick" (item None), "platform" (seat = the platform side, item None),
                                               "delayed" (the act's item) or "now"
        seats() -> [seat, ...]                 the seats whose layer.tick runs (in order)
        reply_job(seat, low, info) -> job      optional: the reply images' job of an immediate effect
        on_effect(item, info)                  optional: item["result"] was just set (info: what took effect)
        on_drop(item, why)                     optional: the item will never take effect (or, for a scheduled
                                               item, its delayed command is cancelled)
        on_platform(side, low, info)           optional: a platform command took effect (its timing: low's
                                               "late_steps", the plugin's report)
    """

    def __init__(self, layer, *, delay: int = 0, apply, seats, reply_job=None, on_effect=None,
                 on_drop=None, tick_errors: str = "raise", clock=time.monotonic, plan: int = 0,
                 platform_wait: bool = True, on_platform=None, platform: bool = True):
        """delay: the layer's effect delay after lowering (ActionLayer.delay_steps, 0 in every sport); plan: L, the
        layer's planning budget (TaskSpec action.layer_delay_steps); platform_wait: see the class text. Core 0.5.0:
        keyword-only (the positional `react`, the removed reaction delay D, is refused rather than taken as `delay`).
        platform (core 0.5.23): False = this queue never takes the world's platform commands (a second queue of the
        same world, for seats at another action level: core/realtime.py lanes; the first queue takes them)."""
        if tick_errors not in ("raise", "ignore"):
            raise ValueError("tick_errors must be raise or ignore")
        self.layer, self.delay = layer, int(delay or 0)
        self.plan = int(plan or 0)
        self.apply, self.seats, self.reply_job = apply, seats, reply_job
        self.on_effect, self.on_drop = on_effect, on_drop
        self.tick_errors, self.clock = tick_errors, clock
        self.platform_wait, self.on_platform = bool(platform_wait), on_platform
        self.platform = bool(platform)
        self.pending: list[dict] = []            # acts waiting for their boundary, in arrival order
        self.scheduled: list[list] = []          # [effect_k, seat, low, item]: lowered acts with a delayed effect
        self.platform_pending: list[list] = []   # core 0.4.7: [effect_k, seq, side, low, decided]: held
        self.platform_seq = 0
        self.platform_parity: dict = {}          # side -> parity.ParityStats (core 0.4.7)
        if hasattr(layer, "lead_steps"):         # core 0.4.1: a layer that plans for the effect step
            layer.lead_steps = self.lead()

    def lead(self) -> int:
        """L: the steps from an act's receipt to its effect (core 0.5.0: no reaction delay)."""
        return self.plan

    def submit(self, items: list[dict]) -> None:
        """Queue acts for their effect step (a batch: all of them, in order, so they take effect together)."""
        for item in items:
            base = item.get("received")
            if base is not None:
                item["earliest"] = int(base) + self.lead()
            self.pending.append(item)

    def apply_due(self, match, k: int | None = None, *, tick: bool = True, delayed: bool = True) -> list[dict]:
        """At the boundary before control step k (default match.k): layer.tick for every seat, the delayed commands
        due, then the pending acts in arrival order (an act whose effect step r + L has not come stays, in its place).
        Returns the items resolved here (took effect, scheduled for a delayed effect, or dropped), in order.

        tick / delayed = False: only the pending acts, at a boundary whose tick and delayed commands were already
        applied (core/local.py: a built-in player acts at the boundary, after the world state of this step has been
        observed; the live match's acts arrive between boundaries and take one call)."""
        k = match.k if k is None else k
        lay_tick = getattr(self.layer, "tick", None) if tick else None
        if lay_tick is not None:
            for seat in self.seats():
                try:
                    low = lay_tick(seat, match)
                except Exception:  # noqa: BLE001
                    if self.tick_errors == "raise":
                        raise
                    low = None
                if low is not None:
                    self.apply(seat, low, None, "tick")
        plat = getattr(match, "platform_commands", None) if tick and self.platform else None
        if plat is not None or (tick and self.platform_pending):   # core 0.4.1: the platform side's commands due at
            from .parity import ParityStats, split                 # k (core 0.5.6: a platform seat's, received)
            for side, low in (plat(k, wait=self.platform_wait) if plat is not None else None) or ():
                low, decided, info_steps = split(low)
                st = self.platform_parity.setdefault(str(side), ParityStats())
                if decided is not None:
                    st.decision(decided, info_steps)
                    if self.lead() > 0:              # core 0.5.0: e = r + L, r = this boundary (its receipt)
                        self.platform_seq += 1
                        st.held += 1
                        self.platform_pending.append([k + self.lead(), self.platform_seq, side, low, decided])
                        continue
                self.platform_pending.append([k, 0, side, low, decided])
            due = sorted((x for x in self.platform_pending if x[0] <= k), key=lambda x: (x[0], x[1]))
            self.platform_pending = [x for x in self.platform_pending if x[0] > k]
            for e, _seq, side, low, decided in due:
                self.platform_parity[str(side)].effect(decided, k)      # its program latency: k - decided
                info = self.apply(side, low, None, "platform") or {}
                if self.on_platform is not None:
                    self.on_platform(side, low, info)
        due = [x for x in self.scheduled if x[0] <= k] if delayed else []
        if delayed:
            self.scheduled = [x for x in self.scheduled if x[0] > k]
        for _k, seat, low, item in due:
            self.apply(seat, low, item, "delayed")
        done, batch, self.pending = [], self.pending, []
        for item in batch:
            seat = item["seat"]
            if item["unit"] != match.unit():
                item["dropped"] = "unit_changed"
                if self.on_drop is not None:
                    self.on_drop(item, "unit_changed")
                done.append(item)
                continue
            if item.get("earliest", 0) > k:          # held until its effect step r + L
                self.pending.append(item)
                continue
            low, info = self.layer.lower(seat, item["cmd"], item["prepared"], match)
            if self.delay:
                self.scheduled.append([k + self.delay, seat, low, item])
                info = {"effect_step": k + self.delay, **info}
            else:
                applied = self.apply(seat, low, item, "now") or {}
                if self.reply_job is not None:
                    item["images"] = self.reply_job(seat, low, applied)
                info = {**applied, **info}
            elapsed = self.clock() - item["arrived"]
            late = k - item["earliest"] if item.get("earliest") is not None else 0
            item["result"] = {"step": k, "t_sim": k * match.dt, "wall_s_after_request": elapsed,
                              **({"late_steps": late} if late > 0 else {}),
                              **self.layer.reply(seat, item["cmd"], info, match)}
            if self.on_effect is not None:
                self.on_effect(item, info)
            done.append(item)
        return done

    def platform_receive(self, side: str, cmds: list, decided: int, received: int, info_steps: dict | None = None):
        """Core 0.5.6 (core/platform_seat.py): a platform seat's commands, received at step `received` (the step the
        world was at when its reply arrived; with the service's lock held), in effect at received + L like a seat's
        act, applied at that boundary in order; measured as decided at `decided` (the step of the observation they
        answer) with the information of `info_steps`."""
        from .parity import ParityStats
        st = self.platform_parity.setdefault(str(side), ParityStats())
        for low in cmds:
            st.decision(int(decided), info_steps)
            self.platform_seq += 1
            if self.lead() > 0:
                st.held += 1
            self.platform_pending.append([int(received) + self.lead(), self.platform_seq, side, low, int(decided)])

    def parity_report(self) -> dict:
        """Core 0.4.7: {side: the measured timing of its platform commands} (core/parity.py ParityStats.report)."""
        return {side: st.report() for side, st in self.platform_parity.items()}

    def waiting(self, seat: str) -> int:
        """The acts of `seat` queued and not yet lowered (held until r + L, or not yet at a boundary)."""
        return sum(1 for x in self.pending if x["seat"] == seat)

    def drop_all(self, why: str) -> list[dict]:
        """Every act waiting for its boundary or its delayed effect will never take effect (the unit or the match is
        over): the queues are cleared; returns the items (the delayed commands first, then the pending acts: the
        order core/local.py always logged them in)."""
        out = [x[3] for x in self.scheduled]
        for x in self.platform_pending:              # core 0.4.7: a held platform command never takes effect either
            self.platform_parity[str(x[2])].dropped += 1
        self.platform_pending = []
        for item in self.pending:
            item["dropped"] = why
            out.append(item)
        self.pending, self.scheduled = [], []
        if self.on_drop is not None:
            for item in out:
                self.on_drop(item, why)
        return out


class RequestLog:
    """A seat's request ids (the latest MAX_IDS): id -> {"done": bool, "code", "reply"}. Used with the service's
    condition (`cond`, held by the caller)."""

    def __init__(self, cond, size: int = MAX_IDS):
        self.cond, self.size, self.ids = cond, size, OrderedDict()

    def claim(self, rid: str) -> dict | None:
        """With cond held: None = a new id, now in flight; else the entry of the earlier request with this id."""
        got = self.ids.get(rid)
        if got is not None:
            return got
        self.ids[rid] = {"done": False, "code": None, "reply": None}
        while len(self.ids) > self.size:
            old = next(iter(self.ids))
            if not self.ids[old]["done"]:            # never forget a request in flight
                break
            self.ids.popitem(last=False)
        return None

    def finish(self, rid: str, code: int, reply: dict, keep: bool = True):
        """With cond held: the request with this id is done. keep=False (refused before admission): the id is free
        again (a waiting duplicate still gets this reply)."""
        e = self.ids.get(rid)
        if e is None:
            return
        e.update(done=True, code=code, reply=reply)
        if not keep:
            del self.ids[rid]
        self.cond.notify_all()

    def wait(self, entry: dict, timeout: float = DUPLICATE_WAIT_S) -> tuple[int, dict] | None:
        """With cond held: the first request's (code, reply) once it is done; None if it is still in flight after
        `timeout` seconds."""
        end = time.monotonic() + timeout
        while not entry["done"]:
            left = end - time.monotonic()
            if left <= 0:
                return None
            self.cond.wait(min(.5, left))
        return entry["code"], entry["reply"]


def batch_of(body) -> list | None:
    """The acts of a batch request ({"acts": [act, ...]}), None for a single act; a malformed batch is a 400."""
    from .sport import Refused
    if not isinstance(body, dict) or "acts" not in body:
        return None
    acts = body["acts"]
    extra = sorted(set(body) - {"acts"})
    if extra:
        raise Refused(f"a batch is {{\"acts\": [act, ...], \"request_id\": ...}}; unknown field(s) {extra}")
    if not isinstance(acts, list) or not acts or not all(isinstance(a, dict) for a in acts):
        raise Refused("acts must be a non-empty list of act objects, one per entity")
    return acts


def request_id_of(body) -> str | None:
    """The request id of an act body (None without one); a malformed one is the player's 400 (Refused)."""
    from .sport import Refused
    rid = body.get("request_id") if isinstance(body, dict) else None
    if rid is None:
        return None
    if not isinstance(rid, str) or not REQUEST_ID.fullmatch(rid):
        raise Refused("request_id must be 1-64 characters of A-Z, a-z, 0-9, _ and -")
    return rid


_req = threading.local()


def bind_request(rid: str | None):
    """The request id of the act being handled in this thread (ActPipeline.handle; the protocol records it)."""
    _req.rid = rid


def current_request() -> str | None:
    return getattr(_req, "rid", None)


# core 0.5.41, off by default (EO_EARLY_FINISH=1 turns it on): an act's request id is finished in the same lock
# section in which its reply's state is composed (core/realtime.py act_effect), so the reply does not wait for the lock
# a second time (behind the other seat's reply composition: p50 0.4-0.8 ms on older server CPUs). The stored and
# returned reply are the same dict the old path stores; any reply the protocol step changes afterwards (refused batch
# entries, images) takes the old path.
EARLY_FINISH = (taskspec.setting("EO_EARLY_FINISH") or "").strip() == "1"


def allow_early_finish(flag: bool) -> None:
    """core 0.5.41: the protocol step says whether it returns act_effect's reply unchanged (no refused batch entries)."""
    _req.early_ok = bool(flag)


def early_finish_ok() -> bool:
    """In the request's thread: may act_effect finish this request's id under its own lock section?"""
    return EARLY_FINISH and getattr(_req, "rid", None) is not None and getattr(_req, "early_ok", False)


class ActPipeline:
    """The match's request entry for /act (realtime and turn-based); the service (core/realtime.py, core/turn.py)
    owns the world, the lock (`cond`), the seats and the records, and gives the pipeline its protocol step
    `service.act_step(seat, body) -> (code, reply, admitted)`:

        handle(seat, body, ident) -> (code, reply)
            1. the request id (request_id_of; 400 if malformed): a duplicate waits for the first reply or returns it
               ("duplicate": true, an act_duplicate row); never applied twice
            2. the protocol step: parse_action (core/sport.py) of each act (a batch: every act names its entity, no
               entity twice; turn: a single act only) -> admission: one act in flight per (seat, entity), else 429 ->
               realtime: ActionQueue.submit and wait for the boundary; turn: the act takes effect at once -> records
               (act_received with request_id, cmd, effect; the deploy record, core/deploys.py)
            3. the reply carries `request_id`; the id stays bound to the reply once the act was admitted (it reached
               the world), else it is free again
    See the module text for batches and request ids."""

    def __init__(self, service):
        self.svc = service
        self.ids = {s: RequestLog(service.cond) for s in service.cfg.seats}

    def handle(self, seat: str, body: dict, ident=None) -> tuple[int, dict]:
        from .sport import Refused
        if ident is not None:
            from . import deploys
            deploys.bind(ident)
        svc = self.svc
        rid = request_id_of(body)
        if rid is not None:
            body = {k: v for k, v in body.items() if k != "request_id"}
            with svc.cond:
                first = self.ids[seat].claim(rid)
                if first is not None:                # the same request again: never applied twice
                    got = self.ids[seat].wait(first)
                    svc.diag("act_duplicate", seat=seat, k=svc.m.k, request_id=rid, in_flight=got is None,
                             first_code=None if got is None else got[0])
                    if got is None:
                        return 409, {"error": "the first request with this request_id is still in flight",
                                     "request_id": rid}
                    return got[0], {**got[1], "duplicate": True}
        bind_request(rid)
        _req.early_ok, _req.early = False, None
        from . import acttrace as _tl               # act-cycle trace (diagnostic; off unless EO_ACT_TRACE)
        if _tl.on:
            _tl.mark("t_claim")
        admitted, code, out = False, 500, {"error": "technical failure"}
        try:
            code, out, admitted = svc.act_step(seat, body)
        except Refused as exc:
            code, out = exc.code, {"error": str(exc)}
            raise
        finally:
            early, _req.early, _req.early_ok = getattr(_req, "early", None), None, False
            bind_request(None)
            if rid is not None:
                if early is not None and early[0] is out and early[1] == code and admitted:
                    out = early[2]                  # finished under the composing lock section already
                else:
                    out = {**out, "request_id": rid}
                    with svc.cond:
                        self.ids[seat].finish(rid, code, out, keep=admitted)
        return code, out

    def finish_early(self, seat: str, code: int, out: dict) -> None:
        """With the service's lock held (core/realtime.py act_effect, early_finish_ok()): finish this thread's
        request id with the reply `out` (the dict the protocol step returns unchanged); handle() then skips its own
        lock section and returns the same stored reply."""
        rid = current_request()
        if rid is None:
            return
        stored = {**out, "request_id": rid}
        self.ids[seat].finish(rid, code, stored, keep=True)
        _req.early = (out, code, stored)


Scheduler = ActionQueue        # the name before core 0.4.0 ("ActionQueue; no longer a scheduler")


__all__ = ["Act", "ActionQueue", "Scheduler", "ActPipeline", "RequestLog", "derive_limits", "request_id_of", "bind_request",
           "current_request", "batch_of", "REQUEST_ID", "MAX_IDS", "TURN_LIMITS"]
