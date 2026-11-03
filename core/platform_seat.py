"""Platform seats (core 0.5.6; Chi 10-31, a framework rule): a platform opponent (the official scripted levels L1-L3 and
any other opponent the platform runs) plays as a player seat does.

    budget       its program runs in a process of its own (core/workers.py, kind "platform"), pinned to CPUs of its
                 own: RO_PLATFORM_CPUS ("last:N" of the world's container; the generator gives the world's container N
                 CPUs more and its other processes leave them free, core/workers.affinity). N is the seat budget of
                 the task's track (TRACK_CPUS: Athlete 16, Engineer 16; sport.toml [platform_seat] cpus overrides it)
    observation  it sees what Match.platform_observe(side, k) gives at step k: the side's channel with the seat's
                 latency (core/parity.py: what a seat of its team gets L steps late; the plugin's rule), taken under
                 the world's lock right after each step (and when a unit starts running), as a seat's frame is
    act path     its commands come back as a seat's acts do: received at r, the step the world is at when its reply
                 arrives (stamped under the world's lock, as Service.act_admit stamps an act), in effect at r + L
                 (core/acts.py ActionQueue.platform_receive: L the seat's planning budget), applied through
                 Match.apply(side, low) and recorded as command rows; a replay applies the rows and never runs it.
                 A reply for an ended unit (or one that arrives while the world is frozen) is dropped, as a seat's
                 act would be refused then. Its own compute time is its program latency (final.json
                 integrity.platform_parity, reaction.platform), never a plan miss
    no clock     core/local.py, the golden recordings, the practice service's synchronous worlds: the world waits for
                 the reply to step k's observation and receives it at r = k (a program that takes no time: the rule
                 of the built-in seats there), so the match stays a function of its inputs

The sport (all optional; a sport without them keeps its platform side inside the world, or its own
Match.platform_commands):

    sport.toml [platform_seat]        formats = [...] (default: the formats that declare opponent = true), cpus = N
                                      (default: the track's seat budget), level_cpus = {"L" = N} (core 0.5.13: a level
                                      measured to need another size, e.g. a held-out opponent; a task is sized for the
                                      largest of the levels its format names, a run of another level sizes its own)
    MatchConfig.platform_seat         set by the Host before it builds the match ({"cpus", "mode"}; cpus the match's
                                      level's; the episode header records it, so a replay builds the same match: no
                                      inline decisions)
    RO_PLATFORM_CPUS                  pinned (a deployment's CPUs) and fewer than cpus: a real-time match refuses to
                                      start (core 0.5.13: never a starved opponent in silence), unless
                                      RO_PLATFORM_UNDERSIZE=allow (a measurement; integrity.platform_seat undersized)
    Match.platform_seats() -> [side]  the sides played by a platform seat in this match ([] : none, e.g. a duel)
    Match.platform_observe(side, k)   under the lock: the observation of step k (plain, picklable data), or None
                                      (nothing this step)
    Sport.platform_program(side, cfg) the program (in its process): .decide(job) -> {"commands": [low, ...],
                                      "info_steps": {channel: step}?}; job = {"k", "unit", "obs"}; every job of a match
                                      in order (a program keeps its own state, e.g. a level's reaction buffer)
"""
from __future__ import annotations

import os
import queue as queue_mod
import threading
import time
from dataclasses import replace

KIND = "platform"
TRACK_CPUS = {"athlete": 16, "engineer": 16}   # the official seat size by track (Chi 10-31, SEATCPU B: one L3 domain)
PROGRAM_TIMEOUT_S = 60.0                       # one reply of the program (a stuck program: a technical failure)
MODES = ("process", "inline")


def declared(decl: dict, fmt: str | None) -> dict | None:
    """sport.toml [platform_seat] as it applies to format `fmt` (None: the format's platform side, if any, is not a
    platform seat). Default formats: those with opponent = true."""
    ps = decl.get("platform_seat")
    if not isinstance(ps, dict) or ps.get("enabled") is False:
        return None
    fmts = ps.get("formats")
    if fmts is None:
        fmts = [f for f, v in (decl.get("formats") or {}).items() if isinstance(v, dict) and v.get("opponent")]
    if fmt not in fmts:
        return None
    return dict(ps)


def level_cpus(ps: dict | None) -> dict:
    """[platform_seat] level_cpus as {level (int): CPUs (int)} (core 0.5.13; {} without one)."""
    return {int(k): int(v) for k, v in ((ps or {}).get("level_cpus") or {}).items()}


def cpus_for(decl: dict, fmt: str | None, track: str | None, level=None) -> int | None:
    """The platform seat's CPUs for format `fmt` and track `track` (None: no platform seat): of a match at `level`
    (its level_cpus entry, else cpus), or, level None, of the task: the largest over the levels the format names
    (core 0.5.13; a level outside them, e.g. a held-out opponent, is sized by its run)."""
    ps = declared(decl, fmt)
    if ps is None:
        return None
    base = int(ps["cpus"]) if ps.get("cpus") is not None else \
        TRACK_CPUS.get(str(track or "athlete"), TRACK_CPUS["athlete"])
    by = level_cpus(ps)
    if level not in (None, ""):
        try:
            return by.get(int(level), base)
        except (TypeError, ValueError):
            return base
    named = set()
    for x in ((decl.get("formats") or {}).get(fmt) or {}).get("levels") or []:
        try:
            named.add(int(x))
        except (TypeError, ValueError):
            pass
    return max([base] + [n for lv, n in by.items() if lv in named])


def pinned_short(need: int, environ=None) -> dict | None:
    """core 0.5.13: {"need", "have"} when the deployment pins the platform seat (RO_PLATFORM_CPUS) to fewer CPUs than
    its match needs (cpus_for at the match's level), else None (enough, or not pinned: a test, a tool)."""
    from . import taskspec, workers
    if not (taskspec.setting("RO_PLATFORM_CPUS", environ=environ) or "").strip():
        return None
    have = len(workers.platform_cpus())
    return {"need": int(need), "have": have} if have < int(need) else None


def admit_size(cfg, environ=None) -> dict | None:
    """core 0.5.13: a real-time platform seat (its own process) pinned to fewer CPUs than its match's level needs
    (cfg.platform_seat cpus) refuses to start (ValueError: never a starved opponent in silence), unless
    RO_PLATFORM_UNDERSIZE=allow (a measurement at a smaller size) -> {"need", "have"} recorded in final.json
    integrity.platform_seat; None: enough, or not pinned."""
    short = pinned_short(int((getattr(cfg, "platform_seat", None) or {}).get("cpus") or 0), environ)
    if short is None:
        return None
    from . import taskspec
    if (taskspec.setting("RO_PLATFORM_UNDERSIZE", environ=environ) or "refuse").strip().lower() != "allow":
        raise ValueError(f"platform seat: this match (level {getattr(cfg, 'level', None)}) needs {short['need']} CPUs "
                         f"(sport.toml [platform_seat] cpus / level_cpus) and RO_PLATFORM_CPUS gives {short['have']}: "
                         f"allocate {short['need']} (tools/pool_alloc.py alloc --platform {short['need']}, or "
                         "RCB_PLATFORM_CPUS / RCB_SIM_CPUS), or RO_PLATFORM_UNDERSIZE=allow for a measurement")
    return short


def config(cfg, decl: dict, ts=None, environ=None):
    """cfg with MatchConfig.platform_seat set when the sport declares a platform seat for its format (unchanged when
    it has one already, e.g. from an episode header, and for a format without one)."""
    if getattr(cfg, "platform_seat", None) is not None:
        return cfg
    track = getattr(cfg, "track", None) or getattr(ts, "track", None)
    n = cpus_for(decl, getattr(cfg, "format", None), track, getattr(cfg, "level", None))
    if n is None:
        return cfg
    from . import taskspec
    mode = (taskspec.setting("RO_PLATFORM_SEAT", environ=environ) or "process").strip().lower()
    if mode not in MODES:
        raise ValueError(f"RO_PLATFORM_SEAT must be one of {list(MODES)}, not {mode!r}")
    return replace(cfg, platform_seat={"cpus": int(n), "mode": mode})


def sides(m, cfg) -> list[str]:
    """The sides of match `m` that a platform seat plays (the plugin's answer; none without cfg.platform_seat)."""
    if not getattr(cfg, "platform_seat", None):
        return []
    f = getattr(m, "platform_seats", None)
    return [str(s) for s in (f() if f is not None else ()) or ()]


class _Inline:
    """The program in this process (mode "inline": a diagnostic, never official)."""

    def __init__(self, prog):
        self.prog = prog

    def call(self, job, wait=True):
        t0 = time.monotonic()
        res = dict(self.prog.decide(job) or {})
        res["worker_s"] = time.monotonic() - t0
        return res

    def close(self):
        pass


class _Dist:
    """Samples of one quantity (seconds or steps) as a histogram (bins of `res`: a whole match's samples cost O(bins)
    to report, never a sort under the world's lock) -> {n, mean, p50, p99, max}."""

    def __init__(self, res: float = 1e-4):
        self.res, self.h, self.n, self.sum, self.mx = float(res), {}, 0, 0.0, None

    def add(self, x):
        x = float(x)
        b = int(round(x / self.res))
        self.h[b] = self.h.get(b, 0) + 1
        self.n += 1
        self.sum += x
        self.mx = x if self.mx is None or x > self.mx else self.mx

    def report(self, nd=6):
        if not self.n:
            return {"n": 0}
        items = sorted(dict(self.h).items())

        def q(p):
            want, c = p * (self.n - 1), 0
            for b, m in items:
                c += m
                if c > want:
                    return b * self.res
            return items[-1][0] * self.res
        return {"n": self.n, "mean": round(self.sum / self.n, nd), "p50": round(q(.5), nd), "p99": round(q(.99), nd),
                "max": round(self.mx, nd)}


class PlatformSeats:
    """The platform seats of one match (module text). live=True (a real-time Service): one thread per side feeds its
    program in order and stamps each reply's receipt under `lock` at the world's step now(); live=False (no wall
    clock): observe() waits for the reply and receives it at the observation's own step."""

    def __init__(self, sport, plugin: str, cfg, m, *, receive, live: bool, lock=None, now=None, accept=None,
                 on_error=None, worker_factory=None):
        self.sides = sides(m, cfg)
        self.live, self.receive = bool(live), receive
        self.lock = lock if lock is not None else threading.RLock()
        self.now = now if now is not None else (lambda: m.k)
        self.accept = accept if accept is not None else (lambda unit: m.unit() == unit)
        self.on_error = on_error
        self.mode = (cfg.platform_seat or {}).get("mode", "process") if self.sides else None
        self.undersized = None                            # core 0.5.13: pinned to fewer CPUs than the level needs
        if self.sides and self.live and self.mode == "process" and worker_factory is None:
            self.undersized = admit_size(cfg)
        self.workers: dict = {}
        self.queues: dict = {}
        self.replies: dict = {}
        self.threads: dict = {}
        self.dead: set = set()
        self.stats = {s: {"observations": 0, "replies": 0, "commands": 0, "dropped_replies": 0, "backlog_max": 0,
                          "observe_s": _Dist(), "program_s": _Dist(), "receipt_steps": _Dist(1.0), "cpus": None}
                      for s in self.sides}
        for side in self.sides:
            if worker_factory is not None:
                self.workers[side] = worker_factory(side)
            elif self.mode == "inline":
                self.workers[side] = _Inline(sport.platform_program(side, cfg))
            else:
                from .workers import ProcessWorker
                self.workers[side] = ProcessWorker(plugin, KIND, side, cfg.to_json(), timeout=PROGRAM_TIMEOUT_S)
            if self.live:
                # two threads per side: the feeder sends the observations to the program in order and reads its
                # replies; the receiver takes the world's lock to stamp them (every reply waiting then, at once). A
                # feeder that waited for the lock itself (it is held through each world step) answered at most about
                # one observation per step: a backlog never drained (SCRIPTSEAT-SSL smoke, 10-31: up to 51 steps)
                self.queues[side] = queue_mod.SimpleQueue()
                self.replies.setdefault(side, queue_mod.SimpleQueue())
                for fn, nm in ((self._loop, "feed"), (self._recv_loop, "recv")):
                    th = threading.Thread(target=fn, args=(side,), daemon=True, name=f"platform-seat-{side}-{nm}")
                    self.threads[f"{side}:{nm}"] = th
                    th.start()

    def __bool__(self):
        return bool(self.sides)

    # ------------------------------------------------------------------ the world's side (under its lock)
    def observe(self, m, k: int, unit) -> None:
        """Right after step k (and when a unit starts running): each side's observation of step k to its program."""
        for side in self.sides:
            if side in self.dead:
                continue
            st = self.stats[side]
            t0 = time.perf_counter()
            obs = m.platform_observe(side, int(k))
            st["observe_s"].add(time.perf_counter() - t0)
            if obs is None:
                continue
            st["observations"] += 1
            job = {"k": int(k), "unit": unit, "obs": obs}
            if self.live:
                self.queues[side].put(job)
                st["backlog_max"] = max(st["backlog_max"], self.queues[side].qsize())
                continue
            res = self._call(side, job)
            if res is not None:
                self._received(side, job, res, int(k))

    # ------------------------------------------------------------------ the program's side
    def _call(self, side, job):
        try:
            res = self.workers[side].call(job, wait=True)
        except Exception as exc:  # noqa: BLE001  (the program or its process failed: a technical failure)
            self.dead.add(side)
            if self.on_error is not None:
                self.on_error(side, exc)
                return None
            raise
        st = self.stats[side]
        st["program_s"].add(float(res.get("worker_s") or 0.0))
        if st["cpus"] is None and res.get("cpus") is not None:
            st["cpus"] = list(res["cpus"])
        return res

    def _received(self, side, job, res, r: int):
        st = self.stats[side]
        st["replies"] += 1
        st["receipt_steps"].add(r - job["k"])
        cmds = list(res.get("commands") or ())
        if cmds:
            st["commands"] += len(cmds)
            self.receive(side, cmds, job["k"], r, res.get("info_steps"))

    def _loop(self, side):
        q = self.queues[side]
        while True:
            job = q.get()
            if job is None:
                return
            res = self._call(side, job)
            if res is None:
                self.replies[side].put(None)
                return
            self.replies[side].put((job, res))

    def _recv_loop(self, side):
        """The replies of `side`'s program, received under the world's lock at the step the world is at then (as a
        seat's act is admitted): one lock for every reply that has arrived meanwhile, in order."""
        rq = self.replies[side]
        while True:
            got = [rq.get()]
            while True:                                   # every reply already here goes in with it
                try:
                    got.append(rq.get_nowait())
                except queue_mod.Empty:
                    break
            stop = any(x is None for x in got)
            got = [x for x in got if x is not None]
            if got:
                with self.lock:
                    r = int(self.now())
                    for job, res in got:
                        if not self.accept(job["unit"]):
                            self.stats[side]["dropped_replies"] += 1
                            continue
                        self._received(side, job, res, r)
            if stop:
                return

    # ------------------------------------------------------------------ records
    def report(self) -> dict:
        """final.json integrity.platform_seat: per side the observations sent, replies, commands, dropped replies, the
        program's time per observation, the steps from an observation to its reply's receipt, the backlog's maximum,
        the observation's cost on the world thread and the program's CPUs."""
        out = {}
        for side, st in self.stats.items():
            out[side] = {"mode": self.mode, "observations": st["observations"], "replies": st["replies"],
                         "commands": st["commands"], "dropped_replies": st["dropped_replies"],
                         "backlog_max": st["backlog_max"], "cpus": st["cpus"], "failed": side in self.dead,
                         "program_s": st["program_s"].report(), "receipt_steps": st["receipt_steps"].report(3),
                         "observe_s": st["observe_s"].report(),
                         **({"undersized": dict(self.undersized)} if self.undersized else {})}
        return out

    def close(self):
        for q in self.queues.values():
            q.put(None)                                   # the feeder ends, then (its None) the receiver
        for th in self.threads.values():
            th.join(timeout=5)
        for w in self.workers.values():
            try:
                w.close()
            except Exception:  # noqa: BLE001
                pass


def worker_main_init(sport, side: str, cfg):
    """core/workers.py main, kind "platform": pin this process to the platform seat's CPUs (RO_PLATFORM_CPUS within
    the world's container) and build the program -> (program, its CPUs)."""
    from . import workers
    cpus = workers.platform_cpus()
    if cpus:
        try:
            os.sched_setaffinity(0, cpus)
        except OSError:
            pass
    try:
        have = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        have = None
    return sport.platform_program(side, cfg), have


# ------------------------------------------------------------------------------------------------------- turn sports
# Our branch (pingyue 11-03, not on main; Chi's question 53, "give core/turn.py the platform seat", assumed answered
# yes): a turn sport's platform side (its scripted levels) plays as a player seat does for its budget: its program
# runs in a process of its own, pinned to the platform seat's CPUs (RO_PLATFORM_CPUS, as above; the generator sizes
# them from sport.toml [platform_seat] as for a real-time sport). There is no wall clock to keep: when the side
# decides, the world asks its program and waits for the reply (the no-clock rule above), so a match stays a function
# of its inputs and a replay that rebuilds the match gets the same decisions.
#
#     turn_seat(plugin, cfg, side, sport, timeout_s) -> TurnSeat | None   the plugin calls it where its side decides
#                                       (None: cfg.platform_seat unset, e.g. a recording made before: the plugin
#                                       decides in its own process, as before)
#     TurnSeat.decide(job) -> dict      job and reply plain (picklable) data; the program is the real-time one's:
#                                       Sport.platform_program(side, cfg).decide(job), one instance for the match
#     Match.platform_turn_seats()       -> {side: TurnSeat}: the turn service reports them (final.json platform_seat)
#                                       and closes them when the match ends

class TurnSeat:
    """A turn sport's platform side: its program behind decide(job), in its own process ("process") or here
    ("inline": a diagnostic, never official)."""

    def __init__(self, worker, mode: str):
        self.worker, self.mode = worker, mode
        self.decisions, self.cpus, self.failed = 0, None, False
        self.program_s = _Dist()

    def decide(self, job) -> dict:
        """The program's reply to `job`, waited for (a failed or stuck program raises: a technical failure)."""
        try:
            res = self.worker.call(job, wait=True)
        except Exception:
            self.failed = True
            raise
        self.decisions += 1
        self.program_s.add(float(res.get("worker_s") or 0.0))
        if self.cpus is None and res.get("cpus") is not None:
            self.cpus = list(res["cpus"])
        return res

    def __deepcopy__(self, memo):
        return None                                   # a copy of a match (a clone, core/diagnose.py) holds no process:
                                                      # the plugin's copy decides in its own process (same decisions)

    def report(self) -> dict:
        return {"mode": self.mode, "decisions": self.decisions, "cpus": self.cpus, "failed": self.failed,
                "program_s": self.program_s.report()}

    def close(self):
        try:
            self.worker.close()
        except Exception:  # noqa: BLE001
            pass


def turn_seat(plugin: str, cfg, side: str, sport=None, timeout_s: float | None = None):
    """The TurnSeat of `side` when the match plays it as a platform seat (cfg.platform_seat, set by config()), else
    None. `sport`: the plugin's Sport, for mode "inline" (else loaded from `plugin`). `timeout_s`: one decision's
    limit (default PROGRAM_TIMEOUT_S, a real-time sport's; a turn sport's planner may think longer, e.g. one that
    plays trial shots), past it a technical failure."""
    ps = getattr(cfg, "platform_seat", None)
    if not ps:
        return None
    if ps.get("mode") == "inline":
        if sport is None:
            from .episode import load_plugin
            sport = load_plugin(plugin)
        return TurnSeat(_Inline(sport.platform_program(side, cfg)), "inline")
    from .workers import ProcessWorker
    return TurnSeat(ProcessWorker(plugin, KIND, side, cfg.to_json(),
                                  timeout=float(timeout_s) if timeout_s else PROGRAM_TIMEOUT_S), "process")


class TurnSeats:
    """The turn service's view of a match's platform seats (Match.platform_turn_seats(); none: empty)."""

    def __init__(self, m):
        f = getattr(m, "platform_turn_seats", None)
        self.seats = dict(f() or {}) if f is not None else {}

    def __bool__(self):
        return bool(self.seats)

    def report(self) -> dict:
        return {side: s.report() for side, s in self.seats.items()}

    def close(self):
        for s in self.seats.values():
            s.close()
