"""The every-step camera (core 0.5.4; Chi 10-30, the camera model of the real-time launch): a seat's cameras take one
frame at EVERY control step and the frames are drawn in the background while the world runs on; an observation
returns AT ONCE the frame taken L steps before (L = the task's declared camera latency, eo-taskspec/1
sensors.cameras[].latency_steps), one frame per observation. Declared by the task (TaskSpec sensors.delivery =
"every_step"; a gen-1 task: sport.toml [observation] camera_model = "stream"; RO_CAMERA_MODEL, an override).

    world thread (under the lock)      after each step k: the seat's camera job (Views.camera_job: render_state() and
                                       Match.cameras(seat)) -> FrameStream.submit(k, unit, job); nothing is drawn here
    FrameStream (per seat)             K drawing threads (RO_CAMERA_WORKERS, sport.toml [observation] render_workers),
                                       each driving one camera worker process (core/workers.py, nice 5; each with
                                       RO_CAMERA_PROCS tile processes, core/observe.TilePool): first in, first out,
                                       so K frames are drawn at once; a frame's job snapshot is taken under the lock,
                                       so the picture is the world at step k whatever the drawing cost
    observe at step k                  the frame of step k - L if drawn (on time), else the observation waits for it
                                       (a render miss, counted; a frame dropped from an overlong backlog: the newest
                                       drawn frame before it); no frame of an earlier unit (a placement in between) is
                                       ever shown: in a unit's first L steps the reply has no image

The world never waits for a drawing (it only takes the job snapshot), and nothing drawn enters the match record, the
replay or any hash: the camera model changes what a seat sees and when, never the world (determinism untouched).
The frames' delivery is measured per frame against its available step k + L (`ready_steps`: the world's step when
the drawing ended minus k; a frame later than L steps is a miss whether or not a seat asked for it), reported in
final.json integrity.camera_stream."""
from __future__ import annotations

import bisect
import collections
import itertools
import threading
import time

KEEP_STEPS = 64                      # drawn frames kept per seat (an observation needs the one L steps back)


def pct(xs, ps=(50, 90, 99)) -> dict | None:
    if not xs:
        return None
    s = sorted(xs)
    out = {f"p{p}": s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))] for p in ps}
    out.update(max=s[-1], n=len(s))
    return out


def pct_hist(h: dict, ps=(50, 90, 99)) -> dict | None:
    """pct of the values a histogram {value: count} holds, without listing them (X1RT 11-03: a 90 000-item list, built
    and sorted in the reporter thread, held the GIL off the world thread for ~20 ms)."""
    n = sum(h.values())
    if not n:
        return None
    keys = sorted(h)
    cum = list(itertools.accumulate(h[k] for k in keys))
    out = {f"p{p}": keys[bisect.bisect_right(cum, min(n - 1, int(round(p / 100 * (n - 1)))))] for p in ps}
    out.update(max=keys[-1], n=n)
    return out


def rounded(d: dict | None, nd: int = 4) -> dict | None:
    """pct's values rounded (the same as pct of the rounded values: rounding keeps the order)."""
    return None if d is None else {k: (v if k == "n" else round(v, nd)) for k, v in d.items()}


def tail(d, last: int | None) -> list:
    """The last `last` items of a list or deque (all when last is None)."""
    return list(d) if not last else list(itertools.islice(d, max(0, len(d) - last), None))


class FrameStream:
    """One seat's every-step frames. make_worker(i) -> an object with call(job, wait=True) -> {"png", "tiles", ...}
    and close() (core/workers.ProcessWorker of the camera kind); worker 0 may be given (the seat's existing render
    worker, shared with the request path of a frozen world). step_now() -> the world's current step (read without the
    lock: a measurement only)."""

    def __init__(self, make_worker, k_workers: int, latency: int, step_now, first_worker=None,
                 max_backlog: int | None = None, warm_job=None):
        self.make_worker, self.k, self.L = make_worker, max(1, int(k_workers)), int(latency)
        self.step_now = step_now
        self.max_backlog = max(self.k, int(max_backlog or 4 * self.k))
        self.cond = threading.Condition()
        self.pending = collections.deque()           # (k, unit, job, t_taken)
        self.ready: dict = {}                        # k -> (out, unit)
        self.metas: dict = {}                        # k -> the camera job's metadata (a sport's own fields; core 0.5.5)
        self.dropped: set = set()                    # frames never drawn (backlog, failure): never waited for
        self.queued: set = set()                     # frames taken and not yet drawn (queued or being drawn)
        self.unit_first: dict = {}                   # unit -> its first frame's step
        self.first_worker = first_worker
        self.warm_job = warm_job                     # drawn once by every worker as it starts (not a frame)
        self.started = threading.Event()             # every worker is up (or failed to start)
        self.up = 0
        self.workers, self.threads = [], []
        self.closed = False
        self.stats = {"frames_taken": 0, "frames_drawn": 0, "frames_dropped": 0, "frames_failed": 0,
                      "frames_ready_late": 0, "backlog_max": 0}
        self.ready_steps = collections.Counter()     # k_done - k -> frames
        self.draw_s = collections.deque(maxlen=50000)
        self.wait_s = collections.deque(maxlen=50000)    # an observation's wait for a late frame (s)
        for i in range(self.k):
            th = threading.Thread(target=self.run, args=(i,), daemon=True, name=f"ro-frames-{i}")
            th.start()
            self.threads.append(th)

    # ------------------------------------------------------------------ drawing
    def start_worker(self, i: int):
        """Start worker i and draw the warm-up job (the renderer's first drawing builds its contexts: ~0.5 s), so that
        no frame of the match waits for a worker's start (a worker started at the first frame made the first frames
        14-17 steps late at x1)."""
        w = None
        try:
            w = self.first_worker if (i == 0 and self.first_worker is not None) else self.make_worker(i)
            if self.warm_job is not None:
                w.call(self.warm_job, wait=True)
        except Exception:  # noqa: BLE001  (run() tries again at its first frame)
            w = None
        with self.cond:
            if w is not None:
                self.workers.append(w)
            self.up += 1
            if self.up >= self.k:
                self.started.set()
        return w

    def run(self, i: int):
        w = self.start_worker(i)
        while True:
            with self.cond:
                while not self.pending and not self.closed:
                    self.cond.wait(0.5)
                if self.closed:
                    return
                k, unit, job, t_taken = self.pending.popleft()
            if w is None:
                try:
                    w = self.first_worker if (i == 0 and self.first_worker is not None) else self.make_worker(i)
                    with self.cond:
                        self.workers.append(w)
                except Exception:  # noqa: BLE001  (counted; the frame is never shown)
                    self.lost(k)
                    time.sleep(1.0)
                    continue
            t0 = time.monotonic()
            try:
                out = w.call(job, wait=True)
            except Exception:  # noqa: BLE001
                self.lost(k)
                if self.closed:
                    return
                if w is self.first_worker:
                    self.first_worker = None
                w = None
                continue
            t1 = time.monotonic()
            k_done = int(self.step_now())
            with self.cond:
                self.ready[k] = (out, unit)
                self.queued.discard(k)
                self.stats["frames_drawn"] += 1
                self.draw_s.append(t1 - t0)
                late = k_done - k
                self.ready_steps[late] += 1
                if late > self.L:
                    self.stats["frames_ready_late"] += 1
                if len(self.ready) > KEEP_STEPS:
                    for old in sorted(self.ready)[:len(self.ready) - KEEP_STEPS]:
                        del self.ready[old]
                for old in [x for x in self.metas if x not in self.ready and x not in self.queued]:
                    del self.metas[old]
                self.cond.notify_all()

    def lost(self, k):
        with self.cond:
            self.stats["frames_failed"] += 1
            self.dropped.add(k)
            self.queued.discard(k)
            self.cond.notify_all()

    def submit(self, k: int, unit, job, meta=None):
        """Under the world lock, after step k: the frame of step k (its job is a snapshot: nothing is drawn here);
        meta: the camera job's metadata, returned with the frame (meta_of)."""
        if job is None or self.closed:
            return
        with self.cond:
            if meta:
                self.metas[int(k)] = dict(meta)
            self.unit_first.setdefault(unit, int(k))
            self.pending.append((int(k), unit, job, time.monotonic()))
            self.queued.add(int(k))
            self.stats["frames_taken"] += 1
            while len(self.pending) > self.max_backlog:      # a backlog this long is late anyway: drop the oldest
                old = self.pending.popleft()
                self.stats["frames_dropped"] += 1
                self.dropped.add(old[0])
                self.queued.discard(old[0])
            self.stats["backlog_max"] = max(self.stats["backlog_max"], len(self.pending))
            if len(self.dropped) > 4 * KEEP_STEPS:
                for old in sorted(self.dropped)[:len(self.dropped) - 2 * KEEP_STEPS]:
                    self.dropped.discard(old)
            self.cond.notify()

    # ------------------------------------------------------------------ delivery
    def first_of(self, unit) -> int | None:
        with self.cond:
            return self.unit_first.get(unit)

    def _poll(self, target: int, unit, final: bool):
        """With self.cond held: (k, out) as get() answers it, or None while the frame of `target` is being drawn
        (unless `final`: then the newest drawn frame of the unit before it)."""
        hit = self.ready.get(target)
        if hit is not None and hit[1] == unit:
            return target, hit[0]
        first = self.unit_first.get(unit)
        if first is None or target < first:
            return None, None
        if not final and target in self.queued and not self.closed:     # being drawn
            return None
        ks = [k for k, (_, u) in self.ready.items() if u == unit and first <= k <= target]
        return (max(ks), self.ready[max(ks)][0]) if ks else (None, None)

    def now(self, target: int, unit):
        """(k, out, meta) as get() answers it without waiting, or None while the frame of `target` is being drawn
        (X1RT 11-02: an observation then takes the frame in the same world-lock section as its step)."""
        with self.cond:
            r = self._poll(target, unit, final=False)
            if r is None:
                return None
            return r[0], r[1], (dict(self.metas.get(r[0]) or {}) if r[0] is not None else {})

    def get(self, target: int, unit, timeout: float) -> tuple:
        """(k, out, waited_s): the frame of step `target` (of `unit`), waiting while it is being drawn (at most
        `timeout` s); a frame that will never be drawn (dropped, failed): the newest drawn frame of the unit before it.
        (None, None, waited) when there is no frame of the unit at or before target."""
        t0 = time.monotonic()
        end = t0 + timeout
        with self.cond:
            while True:
                r = self._poll(target, unit, final=time.monotonic() >= end)
                if r is not None:
                    waited = time.monotonic() - t0
                    if r[0] == target and waited > 0.0005:
                        self.wait_s.append(waited)
                    return r[0], r[1], waited
                self.cond.wait(min(0.05, max(0.001, end - time.monotonic())))

    def meta_of(self, k) -> dict:
        with self.cond:
            return dict(self.metas.get(k) or {})

    # ------------------------------------------------------------------ report
    def report(self, last: int | None = None) -> dict:
        """The stream's final.json report; `last` (the mid-match final.json): draw_s and observe_wait_s over the last
        this many (ready_steps: the histogram, over all)."""
        with self.cond:
            st = dict(self.stats)
            rs = dict(self.ready_steps)
            draw = tail(self.draw_s, last)
            wait = tail(self.wait_s, last)
        n = sum(rs.values())
        hist = {str(k): rs[k] for k in sorted(rs)}
        return {**st, "workers": self.k, "latency_steps": self.L, "ready_steps_hist": hist,
                "ready_steps": pct_hist(rs), "draw_s": rounded(pct(draw)), "observe_wait_s": rounded(pct(wait)),
                "miss_fraction": round(st["frames_ready_late"] / n, 6) if n else None}

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()
            ws = list(self.workers)
        for w in ws:
            if w is self.first_worker:              # the seat's render worker: the service closes it
                continue
            try:
                w.close()
            except Exception:  # noqa: BLE001
                pass
