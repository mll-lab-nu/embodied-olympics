"""Phase rules (core 0.3.0, fw-v1): the start barrier t0, the preparation and match deadlines, no-show, abandonment,
the wall-clock match cap, and what final.json says about every seat and side. A mixin of the match service
(core/service.py Service); both protocols (core/realtime.py, core/turn.py) use it.

Start barrier (TaskSpec timing.t0, core/taskspec.py):
    barrier         (generated tasks) the match opens when every seat has arrived: a seat arrives with its first
                    request of any kind (the harness adapter sends POST /<seat>/session before it starts the harness:
                    `python3 -m ro_client --session`; the built-in client loop does the same). t0 = the last arrival,
                    or T0_WAIT_S (timing.t0_wait_s, default 600 s) after the first one ("barrier_timeout"). Until
                    then start / act / ready answer 409 ("the match opens when every seat's session has started"),
                    the other endpoints answer as usual. The preparation deadline counts from t0.
    service_start   (tools that start no Harbor trial; unit tests) t0 = the service start, the rule before 0.3.0.
POST /<seat>/session {} blocks at most SESSION_WAIT_S (30 s): before t0 {"phase": "init", "waiting_for": [seats]}
(the client calls again), from t0 on at once {"t0", "source", "phase", "deadlines"}. Episode rows: `session` (a
seat's first arrival), `t0` (epoch, source, arrivals); final.json `t0` = {"epoch", "source": "barrier" |
"barrier_timeout" | "service_start", "arrivals": {seat: epoch}}.

Seat status (final.json seat_status; an episode row `seat_status` at every change):
    {seat: {"state": "playing" | "finished" | "timed_out" | "session_ended" | "retired" | "infra_failure",
            "why", "k"}}
    timed_out: no_show, ready_timeout or clock; session_ended: decided at the collect only (the official world never
    sees one session end: abandoned, collected); retired: the side retired (more than two sides); infra_failure: a
    technical failure, or no session ever arrived from the seat.
Side outcome (final.json side_outcome, derived from core/outcome.py's decision once the match is over):
    {side: {"result": "won" | "lost" | "ranked" | "forfeit" | "dnf" | "void" | "solo", "place", "why"}}
failure_hint (final.json): the core's own reading {"class": "none" | "agent" | "infrastructure" |
"external_provider", "reason"}; the verifier (core/grading.py, verdict.json) decides.
"""
from __future__ import annotations

import json
import os
import time

SESSION_WAIT_S = 30.0            # POST /session blocks at most this long per call
T0_SOURCES = ("barrier", "barrier_timeout", "service_start")
SEAT_STATES = ("playing", "finished", "timed_out", "session_ended", "retired", "infra_failure")
SIDE_RESULTS = ("won", "lost", "ranked", "forfeit", "dnf", "void", "solo")
FAILURE_CLASSES = ("none", "agent", "infrastructure", "external_provider")
BEFORE_T0 = "the match opens when every seat's session has started"


class PhaseRules:
    """Mixin of Service. Needs self.cfg, self.seats, self.cond, self.ep, self.ts (core/taskspec.py), self.phase,
    self.reason, self.forfeiting, self.retired, self.t0 (monotonic service start). The preparation window, the
    deadlines, no-show, abandonment and the match cap (Service.start_window ... abandon_single before core 0.3.0) move
    here unchanged in a commit of their own."""

    # ------------------------------------------------------------------ moved from core/service.py (core 0.3.0)
    def start_window(self) -> float:
        """The preparation window when the task sets none (TaskSpec timing.prepare_s None): 1800 s (realtime: the
        review window, RealtimeService.start_window)."""
        return 1800.0

    # ------------------------------------------------------------------ D2: two-phase timing (pilot 2026-10-18)
    def prepare_window(self) -> float | None:
        """TaskSpec timing.prepare_s (D2; PREPARE_TIMEOUT_S, else START_TIMEOUT_S, else taskspec.json; core 0.3.0):
        the preparation phase, counted from the match service start, the same moment for every seat (they all got
        the task then); a side with a seat that has not sent start by then loses (no_show). Not set: the protocol's
        fallback (Service.start_window), from the same moment (core 0.2.38: it used to open with the first start, so
        that an early start moved the other seats' deadline)."""
        v = self.ts.timing.get("prepare_s")
        return float(v) if v is not None else None

    def prep_window(self) -> float:
        """The preparation window in seconds (core 0.2.38, ready barrier): PREPARE_TIMEOUT_S, else the start window
        START_TIMEOUT_S. Always counted from the service start (self.t0), the common moment of every seat; no seat's
        start or ready ever moves it."""
        p = self.prepare_window()
        return p if p is not None else self.start_window()

    def match_window(self) -> float | None:
        """TaskSpec timing.match_s (D2; MATCH_TIMEOUT_S): the match phase, counted from the match start (the first
        run); when it runs out the match ends as at the collect (Service.time_up). Not set: no limit but the
        session's."""
        v = self.ts.timing.get("match_s")
        return float(v) if v is not None else None

    def deadlines_now(self) -> dict:
        """With the lock held: what is left of the two phases (wall seconds; None: not running / no limit)."""
        now = time.monotonic()
        p, m = self.prep_window(), self.match_window()
        prep = (max(0.0, round(self.t0 + p - now, 1)) if self.match_t0 is None and self.phase == "prepare"
                else None)
        match = (max(0.0, round(self.match_t0 + m - now, 1)) if m is not None and self.match_t0 is not None
                 and self.phase != "over" else None)
        return {"prepare_left_s": prep, "match_left_s": match}

    def failure_rule(self) -> str:
        """N18: what happens to a seat whose program crashes, goes silent or answers late (sport.toml [timing]
        failure_rule, else the protocol's generic rule)."""
        own = (self.decl.get("timing") or {}).get("failure_rule")
        if own:
            return str(own)
        if self.protocol == "turn":
            return ("nothing is played for you: if your program crashes or stops, the game waits for your action "
                    "while your chess clock runs; when it runs out you lose the match (clock)")
        return ("nothing is sent for you: if your program crashes, stops sending acts or answers late, the world goes "
                "on with the commands already in force (the action layer's own rule: a target or setpoint holds "
                "until a new act replaces it); a late act takes effect when it arrives, at the next control step")

    def phase_rules(self) -> dict:
        """/spec `phases` (D2): the two phases and how play resumes after ready."""
        p, m = self.prep_window(), self.match_window()
        out = {"prepare": {"timeout_s": p, "from": "service_start", "rule": self.start_rule()["rule"]},
               "match": {"timeout_s": m, "from": "match_start",
                         "rule": ("no limit of its own: the match ends by the rules or when your session ends"
                                  if m is None else
                                  f"the match must end within {m:g} s of wall time from its start; when that runs "
                                  "out it ends as when the player sessions end: a single side loses (abandoned), "
                                  "otherwise the match ends unfinished (collected: no winner, not a valid trial)")},
               "left": self.deadlines_now(), "failure_rule": self.failure_rule()}
        return out

    def time_up(self):
        """With the lock held: MATCH_TIMEOUT_S ran out (D2). Conservative, as at the collect: a single side whose
        match runs loses ("abandoned", a valid loss; Service.abandon_single); otherwise the match ends "collected"
        (unfinished, no winner, not a valid trial). No sport declares a time rule of its own yet."""
        self.diag("match_timeout", k=self.m.k, phase=self.phase)
        if not self.abandon_single():
            self.end("collected")

    def mark_match_start(self):
        """With the lock held, once: the match starts (every required seat is ready: the first run / begin). A
        diagnostic `match_start` row (never replayed; tools/snapshot_watch.py freezes the seats' programs on it: the
        match-start snapshot), and the development-world gate says "running" (Service.devgate)."""
        self.diag("match_start", k=self.m.k, wall_s=round(time.monotonic() - self.t0, 3))
        self.devgate("running")

    def devgate(self, state, **extra):
        """With the lock held: the development-world gate (core 0.2.38, devworld_access; core/practice.py). When
        RO_DEVWORLD_GATE names a file (the generator's compose, devworld_access != throughout: a volume shared with the
        seats' practice services only, never the seats), write the world's state there: "running" (the match runs:
        at its start and at every resume), "review" (frozen for a review), "over". No file yet = the preparation. The
        practice service closes ("preparation": from the match start on) or pauses ("preparation_review": while the
        state is running or over) the development world. A write failure is a technical failure (the trial's access
        window would not hold)."""
        path = self.gate_path
        if not path:
            return
        self.gate_seq = getattr(self, "gate_seq", 0) + 1
        try:
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"state": state, "match_started": True, "seq": self.gate_seq, "k": self.m.k,
                           "ts": round(time.time(), 3), **self.gate_extra(), **extra}, f)
            os.replace(tmp, path)
        except OSError as exc:
            self.errors.append({"where": "devworld_gate", "error": str(exc)[:300]})

    def gate_extra(self) -> dict:
        """Protocol fields of the gate (turn: the seat on turn)."""
        return {}

    def start_rule(self) -> dict:
        """The start window as /spec states it (both protocols). Core 0.2.38: it always opens at the service start
        (the common moment), whether PREPARE_TIMEOUT_S or only START_TIMEOUT_S is set."""
        if len(self.cfg.side_list()) == 1:
            return {"window_s": self.prep_window(), "opens": "service_start",
                    "rule": "the window opens when the match service starts; send start (you are ready) before it "
                            "closes, else, or if your session ends before you start, you lose the match (no_show); "
                            "start returns at once and the match begins right after it"}
        return {"window_s": self.prep_window(), "opens": "service_start",
                "rule": "preparation: the window opens when the match service starts, the same moment for every "
                        "seat, and no seat's start moves it; send start (you are ready) before it closes; the match "
                        "begins as soon as every seat has started (start returns at once: learn when play begins "
                        "from status or wait; you may go on developing meanwhile); a side with a seat that has not "
                        "started when it closes, or when every player session has ended, loses the match (no_show); "
                        "if no side starts, the match does not count"}

    def absent_sides(self) -> list:
        """With the lock held: the sides (not retired) of which some seat has not started, in seat order."""
        absent = []
        for s in self.cfg.seats:
            side = self.cfg.side_of(s)
            if not self.seats[s].joined and side not in self.retired and side not in absent:
                absent.append(side)
        return absent

    def close_start_window(self, at="start_timeout") -> bool:
        """With the lock held, when the start window ran out in prepare (core rule 5, docs/framework_zh.md §9; core
        0.2.2), or at the collect before the start (Service.no_show_at_collect, core 0.2.7; `at` names the logged
        row). A side is absent if any of its seats has not started. With two or more sides and at least one side
        present, every absent side loses ("no_show", a valid forfeit): with two sides the present side wins; with more,
        an absent side retires if the sport lets the others play on (Match.retire), else the match ends there. If no
        side is present the match is incomplete (a technical failure, no winner). A single-side format (whose window
        opens when the service starts) is a valid loss ("no_show", success 0). True = the match goes on with the
        present sides, who have all started."""
        absent = self.absent_sides()
        present = [x for x in self.active_sides() if x not in absent]
        self.ep.write(at, started={s: st.joined for s, st in self.seats.items()}, absent=absent)
        if not absent:
            return True
        if len(self.cfg.side_list()) == 1:          # a single player (or team) who never started: a valid loss
            self.lose(next(s for s in self.cfg.seats if not self.seats[s].joined), "no_show")
            return False
        if not present:
            self.end("incomplete")
            return False
        for side in absent:
            seat = next(s for s in self.cfg.seats_of(side) if not self.seats[s].joined)
            if not self.lose(seat, "no_show"):
                return False
        return True

    def no_show_at_collect(self) -> bool:
        """With the lock held, at the collect (every player session has ended) before the match has started: the
        session end is a no-show, decided at once instead of when the start window closes (core rule 5,
        docs/framework_zh.md §9; core 0.2.7). Every side that has not started loses ("no_show", a valid forfeit;
        Service.close_start_window): a single side (alone or against a scripted opponent) has a valid loss (success 0);
        with two sides the present side wins; with more, the absent sides retire or the match ends as at the window.
        If no side has started (with two or more sides) nothing is decided here: the match does not count, as before
        (the caller ends it unfinished). True = the match ended; False = not before the start, no side present, or
        present sides would play on (more than two sides; the caller ends the match unfinished)."""
        if self.phase != "prepare" or self.in_play():
            return False
        if len(self.cfg.side_list()) > 1 and not [x for x in self.active_sides() if x not in self.absent_sides()]:
            return False
        return not self.close_start_window("collect_before_start")

    def in_play(self) -> bool:
        """With the lock held: the match has started (play has begun, or every seat has started and play is about to
        begin) and is not over."""
        if self.phase == "prepare":
            return all(st.joined for st in self.seats.values())
        return self.phase != "over"

    def abandon_single(self) -> bool:
        """With the lock held, at the collect (the verifier collects once every player session has ended): a single
        side (alone or against a scripted opponent) whose match has started and is not over loses, "abandoned", a
        valid loss (success 0), in both protocols (core rule 6, docs/framework_zh.md §9; core 0.2.6). Ending the
        session early (the player thinks it is done, gives up, hits the agent time limit or runs out of context) is the
        player's own problem; API and infrastructure failures are Harbor agent errors, rerun, not handled here. Before
        the start the session end is a no-show (Service.no_show_at_collect, core rule 5, core 0.2.7). True = the side
        lost."""
        if len(self.cfg.side_list()) != 1 or not self.in_play():
            return False
        self.lose(self.cfg.seats[0], "abandoned")
        return True

    # ------------------------------------------------------------------ the start barrier
    def init_phases(self):
        """At the service start: the barrier state (t0 now when timing.t0 = service_start)."""
        raise NotImplementedError

    def arrive(self, seat: str) -> None:
        """Any request of `seat` (the HTTP layer calls it before the endpoint): the seat's first arrival is recorded
        (a `session` row) and t0 opens when every seat has arrived."""
        raise NotImplementedError

    def open_session(self, seat: str, body: dict | None = None) -> tuple[int, dict]:
        """POST /<seat>/session: blocks until t0 (at most SESSION_WAIT_S); see the module text."""
        raise NotImplementedError

    def t0_open(self) -> bool:
        """With the lock held: has the match opened (t0 set)?"""
        raise NotImplementedError

    def t0_info(self) -> dict:
        """final.json `t0`: {"epoch", "source", "arrivals": {seat: epoch}} (epoch None before t0)."""
        raise NotImplementedError

    def check_t0_wait(self) -> None:
        """With the lock held, from the service's loop: open t0 with source barrier_timeout once T0_WAIT_S has
        passed since the first arrival."""
        raise NotImplementedError

    # ------------------------------------------------------------------ what final.json says
    def seat_status(self) -> dict:
        """final.json seat_status (see the module text)."""
        raise NotImplementedError

    def side_outcome(self) -> dict:
        """final.json side_outcome ({} before the match is over)."""
        raise NotImplementedError

    def failure_hint(self) -> dict:
        """final.json failure_hint: {"class", "reason"}."""
        raise NotImplementedError


__all__ = ["PhaseRules", "SESSION_WAIT_S", "T0_SOURCES", "SEAT_STATES", "SIDE_RESULTS", "FAILURE_CLASSES",
           "BEFORE_T0"]
