"""Protocol eai-standard-turn/1.0: turns decided by the plugin (Match.to_move), one chess clock per seat (CLOCK_S of
wall time, running only on its own turn, service time excluded; out of time = the match is lost), and after every
action that does not end the match its actor reviews (ready WHY PLAN) before play goes on.

Phases: prepare (until every seat sent start; the start window from t0: a side that has not started by then loses,
"no_show"; if none started, incomplete) -> play -> over. Core 0.4.0 (fw_pattern §7 decision 3): the review after an
action has a window (TaskSpec timing.review_s) on the actor's clock; when it runs out the turn passes on, the missing
review recorded, never a loss; the review is written by the agent itself (the lead 10-21, core/reviews.py).
POST /<seat>/resign: the side leaves. The
sessions' end (the collect) is only an event; a seat that stops playing on its turn loses on its clock. The
wall-clock cap is a platform safety cut-off (reason wall_cap, void). On its own turn a seat's clock runs whatever it
does, also while it uses the development world (N16). Deployment record (D3, core/deploys.py): every act's program
identity; record only.
An action or review out of turn: 409; one action in flight per seat: 429. With more than two sides a side that loses
on the clock retires while the others play on (the one exit rule, core/phases.py); observations may carry a query
(observation parameters) that the sport validates.
Images (core 0.2.8): the observation's cameras and an action's reply images (Match.reply_views) are snapshotted under
the lock and drawn after it is released, so drawing never blocks the other seats; the seat's clock stands still
while its images are drawn. The core tells the sport whose review is due (Match.awaiting_review).
Status without the lock (our branch): a status that does not get the lock within STATUS_WAIT_S (another call holds it:
an action and its consequences are played under it, e.g. a platform opponent's whole turn) does not wait on: it gets
the seat's own newest snapshot (the state of its last reply, kept per seat: a seat's state is its own view) with
`stale_s`, saying that its state, clock_left_s and deadlines are as of the snapshot; before a seat's first reply it
waits as before.
"""
from __future__ import annotations

import base64
import copy
import threading
import time
import traceback

from . import deploys as deploys_mod
from . import sources
from . import taskspec as taskspec_mod
from .acts import ActPipeline, batch_of, current_request, derive_limits
from .diaglog import jsonable, view_steps
from .service import Service
from .realtime import query_of
from .sport import FINISHED, PluginFault, Refused, parse_action

WAIT_MAX_S = 60.0
STATUS_WAIT_S = 1.0      # our branch: a status waits this long for the lock (a short call, the watchdog), then stale
# One action interface (core 0.2.38): the public arbitration rule, /spec `arbitration`.
ARBITRATION = ("every action of a seat, sent by you from your shell (game act) or by a program you run, goes through "
               "the same act endpoint under the same rules: no other or faster channel. One action may be in flight "
               "(429 otherwise, never queued) and only on your turn; the first valid action of the turn is played "
               "and the turn passes to its review. One action per request (no batches). An action may carry a "
               "request_id (1-64 characters of A-Z a-z 0-9 _ -): the same id again (a resend after a lost reply) "
               "gets the first reply, marked duplicate, and is never played twice (game and ro_client do this for "
               "you). The record (final.json deploys / control_sources) names the "
               "source of every played action: agent (your own shell), program (a program process, via game act or "
               "the ro_client module), program_raw (no identity headers: a program speaking HTTP itself; it works the "
               "same, recorded as a program of unknown version)")
REVIEW_MAX_CHARS = 2000


class TurnService(Service):
    protocol = "turn"
    protocol_id = "eai-standard-turn/1.0"

    def __init__(self, *a, **kw):
        self.ts = kw.get("ts") or taskspec_mod.load(kw.get("environ"))   # the task's options (core/taskspec.py)
        c = self.ts.timing.get("clock_s")
        self.clock_s = float(c) if c is not None else 3600.0
        super().__init__(*a, clock_s=self.clock_s, **kw)
        self.start_deadline = self.on_turn = self.review_due = None
        # ready barrier (core 0.2.38): ONE preparation deadline for every seat, from the common moment (core 0.3.0:
        # t0, the start barrier, or the service start); no seat's start moves it. Before t0: none (on_t0 sets it)
        self.start_deadline = (time.time() - (time.monotonic() - self.t0_mono) + self.prep_window()
                               if self.t0_open() else None)
        self.match_deadline = None               # D2: MATCH_TIMEOUT_S after the match start (begin)
        self.cap_deadline = self.wall_cap_deadline()             # core 0.4.0: timing.wall_cap_s after t0 (monotonic)
        self.review_deadline = None              # core 0.4.0: the actor's review window (monotonic), then play goes on
        for st in self.seats.values():
            st.stats.update(n_act=0, n_observe=0, n_wait=0, refused_busy=0, refused_turn=0, refused_not_model=0,
                            refused_invalid=0, n_reviews=0)
        self.pipeline = ActPipeline(self)         # core 0.3.0: one action pipeline (core/acts.py)
        self.limits = derive_limits(0.0, 0.0, {s: len(self.m.entities(s)) for s in self.cfg.seats}, self.ts,
                                    protocol="turn")
        # our branch (core/platform_seat.py TurnSeat; Chi's question 53 assumed yes): the match's platform sides, each a
        # program in its own process that the plugin asks on its side's turn; reported in final.json, closed at the end
        from .platform_seat import TurnSeats
        self.pseats = TurnSeats(self.m)
        self.snaps = {}      # our branch: seat -> its newest reply's state under the lock (stale_status)

    def routes(self, post):
        fns = ({"start": self.start, "observe": self.observe, "act": self.act, "ready": self.ready, "wait": self.wait}
               if post else {"spec": self.spec, "status": self.status})
        out = {ep: self.guarded(ep, fn) for ep, fn in fns.items()}
        if post:
            out["act"] = self.pipeline.handle     # request ids (core/acts.py), then the guarded act (act_step)
            out["say"] = self.say
            out["session"] = self.open_session    # core 0.3.0: the start barrier (never charged to a clock)
            out["resign"] = self.resign           # core 0.4.0: the side leaves the match
        out["team"] = self.team                    # read-only, never consumes (core 0.2.20)
        return out

    @property
    def review_due(self):
        return self._review_due

    @review_due.setter
    def review_due(self, seat):
        """The seat whose review is due; the sport sees it as Match.awaiting_review (core 0.2.8). Core 0.4.0: its
        window (TaskSpec timing.review_s) starts now; when it runs out the turn passes on, nobody loses."""
        self._review_due = seat
        self.m.awaiting_review = seat
        self.review_deadline = (time.monotonic() + self.review_window()) if seat is not None else None
        if seat is not None:
            self.seats[seat].count("reviews_due")

    def review_window(self) -> float:
        """A review's window (TaskSpec timing.review_s; READY_TIMEOUT_S), on the actor's clock; a task that declares
        none (None, or 0: gen-2's "the review is on the chess clock") gets taskspec.UNDECIDED turn_review_window_s:
        a missing review never loses the match (eo-seat/1 9.7), so the turn passes on at some point."""
        v = self.ts.timing.get("review_s")
        return float(v) if v else float(taskspec_mod.UNDECIDED["turn_review_window_s"])

    def guarded(self, ep, fn):
        """Every call runs under the lock, its service time is taken off the caller's clock, final.json follows. A
        handler may return (code, reply, job): the job (images) is drawn after the lock is released, with the
        caller's clock stopped, and attached to the reply as `observation`."""
        def run(seat, body):
            if ep == "spec":
                return fn(seat, body)
            if ep != "status":
                return locked(seat, body)
            if not self.cond.acquire(timeout=STATUS_WAIT_S):  # our branch: the lock is held (an action is played)
                stale = self.stale_status(seat)
                if stale is not None:
                    return stale
                self.cond.acquire()                     # the seat's first call: no snapshot yet, wait as before
            try:
                return locked(seat, body)
            finally:
                self.cond.release()

        def locked(seat, body):
            st = self.seats[seat]
            if ep == "act" and not st.act_lock().acquire(blocking=False):
                with self.cond:
                    st.count("refused_busy")
                return 429, {"refused": True, "busy": True, "error": "busy: one action at a time"}
            try:
                with self.cond:
                    t = time.time()
                    try:
                        res = fn(seat, body)
                    except Exception as exc:  # noqa: BLE001
                        if any(c.__name__ == "Refused" for c in type(exc).__mro__):    # PluginFault too (0.4.0)
                            raise
                        traceback.print_exc()
                        self.failure(ep, exc)
                        return 500, {"error": "technical failure"}      # details: the logs, never the player
                    finally:
                        if ep not in ("wait", "status"):
                            self.busy(seat, t)
                            self.write_final()
                    self.snap(seat, res[1])
                    if len(res) == 2 or res[2] is None:
                        return res[:2]
                    st.freeze(time.time())
                return self.finish_images(ep, seat, *res)
            finally:
                if ep == "act":
                    st.act_lock().release()
        return run

    def snap(self, seat, out):
        """With the lock held (our branch): keep the seat's newest state (any reply that carries one) and the deadlines
        of this moment, for a status that finds the lock held (stale_status). Per seat: a state is its seat's view."""
        if isinstance(out, dict) and isinstance(out.get("state"), dict):
            self.snaps[seat] = (time.monotonic(), time.time(), copy.deepcopy(out["state"]),
                                copy.deepcopy(out.get("deadlines") or self.deadlines_now(seat)))

    def stale_status(self, seat):
        """Off the lock (our branch): the seat's own newest snapshot as the status reply, None before its first reply.
        Its state, clock_left_s and deadlines are those of the snapshot (stale_s ago); your_action_in_flight: the
        seat's own action is the call being played."""
        snap = self.snaps.get(seat)
        if snap is None:
            return None
        t, epoch, state, deadlines = snap
        age = round(time.monotonic() - t, 1)
        out = {"state": copy.deepcopy(state), "deadlines": copy.deepcopy(deadlines), "stale_s": age,
               "as_of": round(epoch, 3),
               "stale": (f"the match service is busy (an action is being played): this is your state of {age} s ago; "
                         "its state, clock_left_s and deadlines are as of then, not now")}
        if self.seats[seat].act_lock().locked():
            out["your_action_in_flight"] = True
        return 200, out

    def finish_images(self, ep, seat, code, out, job):
        """Off the lock: draw `job` and attach it (observe: the camera images; act: the result of the action)."""
        st = self.seats[seat]
        try:
            obs = self.reply_images(seat, job) if ep == "act" else self.observe_images(seat, job, out["observation"])
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            with self.cond:
                st.thaw(time.time())
            self.failure(f"{ep}_images", exc)
            with self.cond:
                self.write_final()
            return 500, {**out, "error": "technical failure"}
        with self.cond:
            st.thaw(time.time())
            self.write_final()
        out["observation"] = obs
        return code, out

    def observe_images(self, seat, job, meta) -> dict:
        out = self.draw(seat, job)
        obs = dict(meta)
        if out is not None:
            obs = {"image_png_b64": base64.b64encode(out["png"]).decode(), **meta}
            if out.get("tiles"):
                obs["tiles"] = out["tiles"]
        return obs

    def spec_core(self):
        return {"clock": {"total_s": self.clock_s, "runs": "on your turn only (your actions and your reviews); the "
                          "time the service is busy does not count; out of time = you lose the match",
                          "starts": "with play (after every seat has started): the preparation deadline is separate",
                          "development_world": "whatever you do on your turn counts, also using the development "
                                               "world (practice service); on the opponent's turn nothing is charged",
                          "start_window_s": self.prep_window()},
                "start": self.start_rule(),
                "review": {"timeout_s": self.review_window(),
                           "rule": "after each of your actions you review it (ready WHY PLAN) on your own clock; " +
                                   self.review_authorship() + "; when the window runs out play goes on: a missing "
                                   "review never loses the match, it is recorded (review_missing)"},
                "resign": {"endpoint": "POST /<seat>/resign {\"confirm\": true}",
                           "rule": "your side leaves the match: with two sides it loses and the match ends; with more "
                                   "it retires and the others play on"},
                "arbitration": ARBITRATION,
                "phases": self.phase_rules(),
                "failure_rule": self.failure_rule(),
                "decision_rule": ("program play: your own program may act without a new model response; one action "
                                  "in flight" if self.ts.runtime.get("act_rule") == "program" else
                                  "a new model response before every action")}

    # ------------------------------------------------------------------ clock and turns
    def set_turn(self, seat):
        now = time.time()
        if self.on_turn is not None:
            self.seats[self.on_turn].stop_turn(now)
        self.on_turn = seat
        if seat is not None:
            self.seats[seat].start_turn(now)
            self.ep.write("turn", seat=seat, clock_left_s=round(self.seats[seat].clock_left(), 1))
            if self.phase == "play":            # the development world of the seat on turn opens (core/practice.py)
                self.devgate("running")
        self.cond.notify_all()

    def gate_extra(self) -> dict:
        return {"on_turn": self.on_turn}

    def busy(self, seat, t):
        st = self.seats[seat]
        if self.on_turn == seat and st.turn_t0 is not None:
            st.turn_busy += time.time() - max(t, st.turn_t0)

    def on_end(self):
        self.set_turn(None)

    def lose(self, seat, why):
        if super().lose(seat, why):              # retired; the others play on
            self.review_due = None if self.review_due == seat else self.review_due
            if self.phase == "play" and (self.on_turn == seat or self.on_turn is None
                                         or self.seats[self.on_turn].retired):
                self.set_turn(self.m.to_move())
            return True
        return False

    # ------------------------------------------------------------------ replies
    def state(self, seat, query=None, since=None):
        others = [s for s in self.cfg.seats if s != seat]
        if self.phase == "prepare":
            turn = "start" if not self.seats[seat].joined else "waiting for the opponent to start"
        elif self.phase == "over":
            turn = "over"
        elif self.on_turn == seat:
            turn = "review" if self.review_due == seat else "you"
        else:
            turn = "opponent"
        out = {"seat": seat, "phase": self.phase, "turn": turn, "your_turn": turn in ("you", "review"),
               "awaiting_review": self.review_due == seat, "done": self.phase == "over",
               **self.observation(seat, query, since), "clock_left_s": round(self.seats[seat].clock_left(), 1)}
        if self.retired:
            out["retired"] = list(self.retired)
        if len(others) == 1:
            out["opponent_clock_left_s"] = round(self.seats[others[0]].clock_left(), 1)
        if self.phase == "over":
            o = self.outcome()
            w, side = o.winner, self.cfg.side_of(seat)
            out.update({"reason": self.reason, "won": w == side,
                        "winner": None if w is None else ("you" if w == side else "opponent")})
            pm = getattr(self, "post_match_view", lambda: None)()   # core 0.4.9: after the whistle (practice: none)
            if pm:
                out["post_match"] = pm
            if len(self.cfg.side_list()) > 2:
                out["place"] = o.ranking.index(side) + 1 if side in o.ranking else None
        return out

    def status(self, seat, body=None):
        out = {"state": self.state(seat, since=self.team_since(body)), "deadlines": self.deadlines_now(seat)}
        disk = self.disk_view(seat)                  # persistent: the soft cap (`game status` adds the use)
        if disk:
            out["disk"] = disk
        return 200, out

    def gate(self, seat):
        if self.phase == "over":                   # core 0.2.26: 409 and the final state, nothing drawn
            return 409, {"error": "the match is over", "state": self.state(seat)}
        early = self.before_t0(seat)               # core 0.3.0: the start barrier
        if early:
            return early
        if self.phase == "prepare":
            return 409, {"error": "the match has not started (both players must send start)", "state": self.state(seat)}
        return None

    def start(self, seat, body):
        st = self.seats[seat]
        early = self.before_t0(seat)               # core 0.3.0: the start barrier
        if early:
            return early
        if self.phase != "prepare" or st.joined:
            return 409, {"error": "already started", "state": self.state(seat)}
        late = self.prep_refused(seat)             # core 0.5.34: its own deadline passed (give-back)
        if late:
            return late[0], {**late[1], "state": self.state(seat)}
        st.meter.check_ready()
        st.joined = True
        self.ep.write("start", seat=seat)
        if all(s.joined for s in self.seats.values()):
            self.begin()
        elif self.prep_decide_now():               # core 0.5.34: the last seat inside its give-back started
            self.start_deadline = time.time()
        self.cond.notify_all()
        return 200, {"started": True, "state": self.state(seat), "deadlines": self.deadlines_now(seat)}

    def begin(self):
        self.phase, self.start_deadline = "play", None
        self.match_t0 = time.monotonic()                  # D2: the match starts (the chess clocks start with it)
        if self.match_window() is not None:
            self.match_deadline = time.time() + self.match_window()
        self.mark_match_start()                           # snapshot point (a); devworld gate (core 0.2.38)
        self.bc.event("run")
        self.bc.frame(force=True)
        self.set_turn(self.m.to_move())

    def observe(self, seat, body):
        g = self.gate(seat)
        if g:
            return g
        query = query_of(body)
        since = self.team_since(body)
        self.seats[seat].count("n_observe")
        (job, meta), now = self.query_guard(seat, query, lambda: (self.camera_job(seat, query),
                                                                   self.state(seat, query, since)))
        obs_id = self.seats[seat].stats["n_observe"]           # diagnostics (core 0.2.25): never replayed
        self.diag("observe", seat=seat, obs_id=obs_id, k=self.m.k, view_steps=view_steps(meta, job, self.m.k),
                  query=query)
        self.acts.observed(seat, obs_id)
        return 200, {"state": now, "observation": dict(meta)}, job     # drawn off the lock

    def act_step(self, seat, body):
        """The protocol step of the action pipeline (core/acts.py): one action, under the lock with the seat's clock
        (guarded) -> (code, reply, admitted: the action was played or the clock ran out)."""
        if batch_of(body) is not None:
            raise Refused("turn-based: one action per request (no batches)")
        code, out = self.guarded("act", self.act)(seat, body)
        return code, out, code == 200

    def act(self, seat, body):
        g = self.gate(seat)
        if g:
            return g
        st = self.seats[seat]
        if self.on_turn != seat or self.review_due == seat:
            st.count("refused_turn")
            why = "review your last action first" if self.review_due == seat else "it is not your turn"
            return 409, {"error": why, "state": self.state(seat)}
        try:
            cmd = parse_action(self.layer, seat, body, self.m, {"clock_left_s": {s: x.clock_left() for s, x in
                                                                                 self.seats.items()}})
        except Refused as exc:                  # a malformed action: the player's own error, never a failure
            if isinstance(exc, PluginFault):      # core 0.4.0: the plugin's fault (recorded), not the player's
                self.plugin_fault(seat, exc)
            else:
                self.refused_invalid(seat, exc)
            raise
        if not st.meter.decided_by_model():
            st.count("refused_not_model")
            return 429, {"refused": True, "error": "refused: no new model response since your previous action"}
        st.count("n_act")
        if st.clock_left() < 0:
            self.lose(seat, "clock")
            return 200, {"clock_forfeit": "your clock ran out: you lose the match", "state": self.state(seat)}
        low, info = self.layer.lower(seat, cmd, None, self.m)
        act_id = self.acts.new(seat)                           # diagnostics (core 0.2.25): act -> observation -> effect
        dep = self.deploy_client(seat, self.m.k)               # D3: the program version that sent it
        rid = current_request()
        self.diag("act_received", seat=seat, k=self.m.k, act_id=act_id, obs_id_last=self.acts.last_obs.get(seat),
                  decision=cmd, client=deploys_mod.current(), deploy=dep["n"] if dep else None,
                  actor=dep["actor"] if dep else None, **({"request_id": rid} if rid else {}))
        self.ep.write("cmd", k=self.m.k, seat=seat, cmd=low, model_call=st.meter.last_call(),
                      clock_used_s=round(st.clock_used(), 1))
        k_cmd = self.m.k
        applied = self.m.apply(seat, low) or {}
        self.deploys.effect(dep, k_cmd)
        self.diag("effect", seat=seat, act_id=act_id, k=k_cmd, info=jsonable(applied),
                  **({"rejected": True} if "rejected" in applied else {}))
        job = self.reply_job(seat, low, applied)              # the result's images: snapshot now, drawn off the lock
        info = {**applied, **info}
        self.bc.frame(force=True)
        self.bc.event("action", seat=seat, scores=self.m.scores())
        if self.m.phase().state == FINISHED:
            self.end("match_over")
        else:
            self.review_due = seat
        return 200, {**self.layer.reply(seat, cmd, info, self.m), "state": self.state(seat)}, job

    def ready(self, seat, body):
        g = self.gate(seat)
        if g:
            return g
        st = self.seats[seat]
        if self.review_due != seat:
            st.count("refused_turn")
            return 409, {"error": "no review is due from you now (reviews follow each of your actions)",
                         "state": self.state(seat)}
        if body.get("unit") is not None:                  # core 0.5.32 (REVIEWUNIT): real-time review windows only
            return 400, {"error": "turn-based reviews follow each of your actions: send `game ready \"WHY\" "
                                  "\"PLAN\"` without --unit", "code": "bad_request", "state": self.state(seat)}
        why, plan = body.get("why", ""), body.get("plan", "")
        if not (isinstance(why, str) and isinstance(plan, str)):
            return 400, {"error": "ready needs two texts: WHY and PLAN", "code": "bad_request"}
        if len(why) > REVIEW_MAX_CHARS or len(plan) > REVIEW_MAX_CHARS:
            return 400, {"error": f"WHY and PLAN are limited to {REVIEW_MAX_CHARS} characters each",
                         "code": "bad_request"}
        refused = self.review_gate(seat, why, plan, {"after_action": int(self.m.k)})   # the lead 10-21 (rule 3)
        if refused:
            return refused[0], {**refused[1], "state": self.state(seat)}
        ident = deploys_mod.current()
        empty = not why.strip() or not plan.strip()   # core 0.4.0: accepted, recorded for the diagnostics
        rv = {"seat": seat, "after_action": self.m.k, "why": why.strip(), "plan": plan.strip(),
              "clock_used_s": round(st.clock_used(), 1), "source": sources.tag(ident),
              **({"proc": ident["proc"]} if (ident or {}).get("proc") else {}), **({"empty": True} if empty else {})}
        self.reviews.append(rv)
        st.count("n_reviews")
        st.count("reviews_submitted")
        st.count("reviews_written")
        if empty:
            st.count("reviews_empty")
        self.ep.write("review", **rv)
        self.review_due = None
        if st.clock_left() < 0:
            self.lose(seat, "clock")
            return 200, {"accepted": "review recorded", "clock_forfeit": "your clock ran out: you lose the match",
                         "state": self.state(seat)}
        if self.m.to_move() != seat:
            self.set_turn(self.m.to_move())
        return 200, {"accepted": "review recorded", "state": self.state(seat)}

    def wait(self, seat, body):
        try:
            timeout = min(WAIT_MAX_S, max(0.0, float(body.get("timeout_s", WAIT_MAX_S))))
        except (TypeError, ValueError, OverflowError):
            return 400, {"error": "timeout_s must be a number"}
        since = self.team_since(body)
        self.seats[seat].count("n_wait")
        deadline = time.time() + timeout
        while self.phase != "over" and self.on_turn != seat and time.time() < deadline:
            self.cond.wait(min(1.0, max(0.01, deadline - time.time())))
        return 200, {"state": self.state(seat, since=since)}

    # ------------------------------------------------------------------ watchdog, collect
    def loop(self):
        while True:
            time.sleep(0.5)
            with self.cond:
                if self.finalizing:
                    return
                if self.match_deadline is not None and time.time() > self.match_deadline:
                    self.match_deadline = None
                    if self.phase == "play":
                        self.time_up("match_s")         # the legacy cap from the match start ran out
                    continue
                if self.cap_deadline is not None and time.monotonic() > self.cap_deadline:
                    self.cap_deadline = None
                    if self.phase != "over":
                        self.time_up("wall_cap_s")      # core 0.4.0: the safety cut-off from t0
                    continue
                if self.phase == "play" and self.review_due is not None and self.review_deadline is not None \
                        and time.monotonic() > self.review_deadline:
                    self.review_timeout()               # core 0.4.0: play goes on, nobody loses
                if self.phase == "prepare" and not self.t0_open():
                    self.check_t0_wait()                # core 0.3.0: the start barrier's own deadline
                elif self.phase == "prepare":
                    self.poll_giveback()                # core 0.5.34: the preparation give-back
                if self.phase == "prepare" and self.start_deadline and time.time() >= self.start_deadline:
                    nxt = self.prep_hold()              # core 0.5.34: a seat may be inside its give-back
                    if nxt is not None:
                        self.start_deadline = time.time() + (nxt - time.monotonic())
                    else:
                        self.start_deadline = None
                        if self.close_start_window():
                            self.begin()
                elif self.phase == "play" and self.on_turn and self.seats[self.on_turn].clock_left() < 0:
                    self.lose(self.on_turn, "clock")

    def review_timeout(self):
        """With the lock held: the actor's review window ran out (core 0.4.0, fw_pattern §7 decision 3: a missing
        review never loses): a review_missing row, and the turn passes on as after a review."""
        seat = self.review_due
        self.seats[seat].count("reviews_missing")
        self.review_missing.append({"seat": seat, "after_action": int(self.m.k)})
        self.diag("review_missing", seat=seat, after_action=self.m.k)
        self.review_due = None
        if self.seats[seat].clock_left() < 0:
            self.lose(seat, "clock")
            return
        if self.m.to_move() != seat:
            self.set_turn(self.m.to_move())
        self.cond.notify_all()

    def deadlines_now(self, seat: str | None = None) -> dict:
        """With the lock held: Service.deadlines_now + (core 0.5.14) `review_left_s`: what is left of the review window
        of the seat whose review is due (yours when state.awaiting_review), else None; `game time` shows it."""
        out = super().deadlines_now(seat)
        rd = getattr(self, "review_deadline", None)
        out["review_left_s"] = (max(0.0, round(rd - time.monotonic(), 1))
                                if rd is not None and self.phase == "play" and self.review_due is not None else None)
        return out

    def on_t0(self):
        """The start barrier opened (core/phases.py): the preparation deadline and the wall-clock cap count from t0."""
        if self.phase == "prepare":
            self.start_deadline = self.t0_epoch + self.prep_window()
        self.cap_deadline = self.wall_cap_deadline()

    def resign_now(self, seat):
        return self.state(seat)

    def collect(self, events: list | None = None):
        """Harness sessions ended (SIGUSR1; core 0.4.0, fw_pattern §7 decision 3): only an event (core/phases.py
        session_end). The seats stay in the match; a seat that stops playing on its turn loses on its chess clock."""
        def run():
            with self.cond:
                self.session_end(events)
        threading.Thread(target=run, daemon=True).start()

    def extra_final(self):
        return {"clock_s": self.clock_s, "clock_used_s": {s: round(st.clock_used(), 1) for s, st in self.seats.items()},
                "started": {s: st.joined for s, st in self.seats.items()},
                **({"platform_seat": self.pseats.report()} if self.pseats else {})}
