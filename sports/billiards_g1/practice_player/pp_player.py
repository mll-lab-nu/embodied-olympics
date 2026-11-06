"""billiards_g1's practice player (sport.toml [devworld.practice_player]): our own black-box player program, not an
official opponent level. It plays a practice world's other seat at the low level, as a seat would, and sends one whole
stroke of joint rows with the mechanical bridge (pp_stroke: inverse kinematics and rehearsals in the toolkit's stroke
stage). It uses the seat's public toolkit (/srv/robot in its container: stage.py, stroke_codec.py, kit/, bodies/) and
the image's pooltool only, imports no official code and reads nothing of its opponent's.

Its modes (C3 11-02: the default is the strongest program we have, a weaker one stays selectable; the seat picks
one with /new scene {"practice_player": MODE}, its view's state.practice_player.mode):
  strong  (default) the table's true state (sport.toml truth_state: the practice world gives its own seat every
          ball's position, state.practice_player.truth), its own shot choice (pp_plan: pooltool look-ahead) and its
          strokes with the 11-02 improvements (the side correction, the hand above the ball's centre near a cushion,
          the break rehearsed, a legal stroke rather than a held one). Measured 11-02 on a cluster, 40 games each, it
          beat the platform reference's shot choice played with the same strokes (a copy, then dropped) against the
          reference and levels 1-3 (sport.toml strength)
  l1      about level 1 (the version of 11-02 3a21e5a77): the head camera's looks (pp_eyes: 6 views from both long
          sides), its own shot choice, its plain strokes
  (PP_MODE in the environment overrides the view's mode: screen/practice_player_strength.py --pp)
Its thinking a turn: MODES wall at most (strong 60 s), or the seat's /new scene {"think_s": T} (plugin PP_THINK_S,
20-600 s): more is slower and stronger (more candidates rehearsed; 600 s: the retest-only level, plugin PPOpponent).
A turn: the candidates best first, each rehearsed in the stroke stage (the cue in the V, the contact clean), its
measured cue state played out again (pp_plan.confirm; strong: as the table will play it, pp_plan.exact) and checked as
the arbiter checks it (stage.check_plan); the first that passes is sent; else the first rehearsed one legal (strong:
legal as the table will play it, pp_plan.exact_legal); else a rescue (strong); else a held stroke (a foul) so the game
goes on. A stroke sent from a table that is still there at its next turn did not play (a foul: the stroke not played)
and is not sent again from it. Asked again for the same shot (its act was refused), or on an error of its own, it
sends the held stroke.
"""
from __future__ import annotations

import math
import os
import sys
import time

if os.path.isdir("/srv/robot"):                     # its container: the seat's toolkit (sport.toml toolkit = true)
    sys.path.insert(0, "/srv/robot")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import pp_eyes as E  # noqa: E402
import pp_plan as P  # noqa: E402
import pp_pool as Q  # noqa: E402
import pp_stroke as K  # noqa: E402

W, L, R = E.W, E.L, E.R
OFF = 0.5                                           # m: the looks stand this far outside the cushions
LOOKS = [{"x": -OFF, "y": y, "yaw": 0.0, "bridge": "rest"} for y in (0.35, L / 2, L - 0.35)] + \
        [{"x": W + OFF, "y": y, "yaw": 180.0, "bridge": "rest"} for y in (0.35, L / 2, L - 0.35)]
V_BREAK = 1.75                                      # m/s: the break's top (/spec robot facts: break speed_cap_m_s); its
BREAK_CUE = (W / 2, 0.30)                           # rest stroke lands it from here (behind the head string), full on
                                                    # the apex: pooltool, 11 of 16 racks break legally (1.5 m/s: 4-7)
WORK_TURN, WORK_CAND = 60, 20                       # a turn's and a candidate's rehearsal work at most (pp_stroke.WORK:
                                                    # builds and stage runs; 2.5 s each on one core of a loaded desktop)
WALL_S = os.environ.get("PP_WALL_S")              # s: a turn's wall-clock cap (else its view's think_s, the seat's /new
                                                    # scene, else MODES wall; sport.toml timeout_s above the most)
STRONG_BREAKS = ((W / 2 - 0.05, 0.30), (W / 2 + 0.05, 0.30), (W / 2 - 0.10, 0.30))   # strong's break: the cue
                                                    # ball's places, full on the apex, the next when no rehearsal at
                                                    # one breaks this rack legally; the first chosen offline (a stroke
                                                    # is the same on every rack): its rehearsal (a -0.05) breaks legally
                                                    # in 0.64 of match racks 1-60 at the match's scatter (pooltool),
                                                    # from (W/2, 0.30) 0.58
BREAK_A, BREAK_V_MIN = 0.12, 1.6                    # strong's break: a rehearsal sent with the tip's sideways miss
                                                    # within BREAK_A ball radii, not below the centre, V0 >= V_MIN
                                                    # (pooltool, match racks 1-40, b 0.1: a 0 breaks legally in 29,
                                                    # +-0.3 in 18, +-0.6 in 0-2; a draw, b -0.3, in 0)
BREAK_REHEARSALS = 6                                # the break's whole strokes rehearsed at most at a place
TRIES = 10                                          # candidates tried in the stroke stage, best first
TRIAL_K, TRIAL_GOOD = 3, 1.0 + 0.9 * P.POS_W        # its scatter known: up to this many strokes that do what they
                                                    # were chosen for, then the best sent; a pot leaving a next pot
                                                    # this likely is sent at once
RESCUE_S, RESCUE_WORK, RESCUE_SPOTS = 60.0, 40, 4   # s, work, places: the rescue's (pp_plan.rescue) share of a turn
                                                    # (MODES rescue_s, a third of a shorter turn at most): half its
                                                    # look-ahead, half its rehearsals
RESCUE_MIN_S = 30.0                                 # s: no rescue with a smaller share (a turn under 90 s: its time
                                                    # all to the ranked candidates; one is 25-40 s on one cluster core)
BIAS_N, BIAS_MIN = 8, 3                             # first rehearsals' aim misses a bridge's bias is the median of
WORKERS = os.environ.get("PP_WORKERS")              # worker processes (else MODES workers at most, one a core it may
                                                    # use: pp_pool.cores; one: none, its candidates rehearsed here)
NEAR_DEG = 2.0                                      # deg: a candidate this near a stroke that could not be built
                                                    # (from the same place) is not tried
SAME_M = 0.02                                       # m: a table "still there" (each ball within this of where it was)
MODES = {                                           # truth: the true table (else the looks); the strokes' 11-02
    "strong": dict(truth=True, hand_above=True, side=True, cue_above=K.CUE_HIGH, merge=True, bias=True, workers=4,
                   break_rehearsals=BREAK_REHEARSALS, legal_fallback=True, rescue=True, rescue_s=RESCUE_S, wall=60.0,
                   work=100, break_clean=True, break_cues=STRONG_BREAKS),
    "l1": dict(truth=False, hand_above=False, side=False, cue_above=K.CUE_ABOVE, merge=False, bias=False, workers=1,
               break_rehearsals=None, legal_fallback=False, rescue=False, rescue_s=RESCUE_S, wall=180.0,
               work=WORK_TURN, break_clean=False, break_cues=(BREAK_CUE,)),
}                                                   # improvements (7c76838a3, 1603ebe53, 38779c34c) on or off
HOLD_STANCE = [-0.8, L / 2, 0.0]                    # the held stroke's stance (a foul: no contact)


class Player:
    """The practice player of one seat (core/practice_player.py: Class(spec, seat, seed).act(view))."""

    def __init__(self, spec, seat, seed=0):
        self.seat, self.rng = seat, np.random.default_rng(seed)
        self.mode, self.M = None, None                 # its mode (MODES), from its view
        self.scatter = None                          # its coming shot's scatter at contact (truth, mode strong)
        self.B = None                                # the stroke builder (the stage's model), made on first use
        self.log = []                                # one line a stroke: what it sent and why (screen/ reads it)
        self.last_k = None                           # the shot number of its last act
        self.sent = None                             # (the table it sent its last stroke from, that stroke's key)
        self.banned = set()                          # strokes that did not play from this table: not sent again
        self.pool = None                             # its worker processes (MODES workers > 1, pp_pool)
        self.misses = {}                             # bridge -> its first rehearsals' aim misses (MODES bias)

    def act(self, view):
        state = view.get("state") or {}
        if state.get("result") is not None or state.get("game_over"):
            return None
        on_table = list(state.get("balls_on_table") or [])
        if state.get("cue_ball_on_table", True) and not state.get("ball_in_hand"):
            on_table = ["cue"] + on_table
        pp = state.get("practice_player") or {}         # (the practice world's, its own seat's only)
        mode = os.environ.get("PP_MODE") or pp.get("mode") or "strong"
        if mode != self.mode:
            self.mode, self.M = mode, MODES[mode]
            cfg = {k: self.M[k] for k in ("hand_above", "side", "cue_above", "merge")}
            K.configure(**cfg)
            n = int(WORKERS) if WORKERS else min(self.M["workers"], Q.cores())
            if self.pool is not None:
                self.pool.ex.shutdown(cancel_futures=True)
            self.pool = Q.Pool(n, cfg) if n > 1 else None
        self.wall = float(WALL_S or pp.get("think_s") or self.M["wall"])   # the turn's thinking at most
        truth = (pp.get("truth") or {}).get("balls") if self.M["truth"] else None
        self.scatter = (pp.get("truth") or {}).get("scatter") if self.M["truth"] else None
        if truth is not None:                        # the true table (truth_state): no looks
            balls = {b: (float(truth[b][0]), float(truth[b][1])) for b in on_table if b in truth}
        else:
            obs = view.get("observations")
            if not obs:
                return {"observe": [dict(q) for q in LOOKS]}
            balls = E.table(obs, on_table)
        if self.B is None and self.pool is None:
            self.B = K.Builder()
        self.note = {"seen": len(balls), "expected": len(on_table), "cue_seen": "cue" in balls, "tried": 0,
                     "table": {b: [round(float(p[0]), 3), round(float(p[1]), 3)] for b, p in sorted(balls.items())}}
        t0 = time.monotonic()
        try:
            body = self.choose(state, balls)
        except Exception as e:  # noqa: BLE001  (a bug of its own: a held stroke rather than no act, the game goes on)
            bih = state.get("ball_in_hand")
            spots = P.placements(balls, not str(bih).startswith("anywhere")) if bih else []
            body = self._hold((spots[0] if spots else np.array(BREAK_CUE)) if bih else None,
                              call=None if state.get("break_shot") else "safety", why=repr(e)[:120])
        self.log.append(dict(self.note, s=round(time.monotonic() - t0, 1)))
        return body

    # ------------------------------------------------------------------ the shot
    def choose(self, state, balls):
        t0 = time.monotonic()
        bih = state.get("ball_in_hand")
        kitchen = bool(bih) and not str(bih).startswith("anywhere")
        spots = P.placements(balls, kitchen) if bih else []
        k = (state.get("shot_number"), tuple(sorted(balls)))
        again = k[0] is not None and k == self.last_k   # asked again for the same shot: its last act was refused
        self.last_k = k
        far = sorted(spots, key=lambda p: -min([np.linalg.norm(p - np.asarray(q)) for b, q in balls.items()
                                                 if b != "cue"] or [1.0]))
        hold_at = (far[int(again) % len(far)] if far else np.array(BREAK_CUE)) if bih else None
        hold_call = None if state.get("break_shot") else "safety"
        if again:
            return self._hold(hold_at, call=hold_call, why="asked again (its last act refused)")
        if self.sent is not None and same_table(self.sent[0], balls):
            self.banned.add(self.sent[1])           # its last stroke did not play (a foul): not from here again
        elif self.sent is not None:
            self.banned.clear()
        self.sent, self.table_now = None, dict(balls)
        pos = {b: tuple(p) for b, p in balls.items() if b != "cue"}
        brk = bool(state.get("break_shot"))
        if brk:
            cands = iter([P.Cand(np.array(c, float), None, math.degrees(math.atan2(0.75 * L - c[1], W / 2 - c[0])),
                                 V_BREAK, 0.0, {}) for c in self.M["break_cues"]])
        else:
            if not bih and "cue" not in balls:      # not seen: nothing to aim from (a held stroke)
                return self._hold(why="cue ball not seen")
            ranked = P.rank(state, balls)
            self.note.update(cands=len(ranked), best=[repr(c) for c in ranked[:3]])
            cands = iter(ranked[:TRIES])
            self.note.update(ranked_s=round(time.monotonic() - t0, 1),
                             cue=None if bih else [round(float(x), 3) for x in balls["cue"]])
        more = brk and self.M["break_rehearsals"] is not None   # the break: the turn's work and more rehearsals
        rescue = self.M["rescue"] and not brk and self.wall / 3 >= RESCUE_MIN_S
        w0 = K.WORK[0]
        self.legal = None                           # a rehearsed stroke not confirmed but legal in every draw
        keep = min(self.M["rescue_s"], self.wall / 3) if rescue else 0.0   # the rescue's share
        body = self._try(cands, pos, state, t0, self.wall - keep, w0 + self.M["work"], more, brk)
        if body is None and self.legal is not None:   # better than a held stroke (a foul): sent as it is
            plan, c = self.legal
            body = self._command(plan, c)
            if K.check(body) is None:
                self.note.update(value=round(c.value, 2), fallback=True, work=K.WORK[0] - w0)
                return body
            body = None
        if body is None and rescue:                 # any legal hit rather than a foul (pp_plan.rescue)
            starts = [balls["cue"]] if not bih else (far[::max(1, len(far) // RESCUE_SPOTS)][:RESCUE_SPOTS] or [hold_at])
            rc = P.rescue(state, balls, starts, deadline=t0 + self.wall - keep / 2)
            self.note.update(rescue=len(rc), rescue_s=round(time.monotonic() - t0, 1))
            body = self._try(iter(rc), pos, state, t0, self.wall, K.WORK[0] + RESCUE_WORK, False, False)
            if body is not None:
                self.note["rescued"] = True
        self.note["work"] = K.WORK[0] - w0
        if body is not None:
            return body
        return self._hold(hold_at, call=hold_call, why="no candidate rehearsed well")

    def _try(self, cands, pos, state, t0, wall, w_end, more, brk):
        """The candidates in order, each rehearsed (pp_stroke.plan_shot). Its own scatter known (truth.scatter, mode
        strong): each rehearsed stroke is played out as the table will play it (pp_plan.exact), up to TRIAL_K that do
        what they were chosen for are kept and the best outcome is sent (a pot that leaves a next pot at once), as
        the BOSS tries its best few; the break from the next place while it does not break this rack legally
        (pp_plan.break_legal), from the first if none does. Else the first confirmed one (pp_plan.confirm, at the aim
        errors). Its act body, or None (self.legal: the first rehearsed one legal in every draw though not
        confirmed)."""
        sc = self.scatter
        trials, spare, failed = [], None, []
        done = self._rehearsed(cands, pos, state, t0, wall, w_end, more, brk, failed)
        for c, here, plan, out, log in done:
            if plan is None:
                self.note.setdefault("fails", []).append(f"{c.call}: {str(out)[:40]} [{fail_steps(log)}]")
                if out in ("no stroke reaches", "the cue touches another ball"):
                    failed.append((tuple(c.cue), c.aim))
                continue
            if brk and sc is not None:
                bl = P.break_legal(out, here, sc)
                self.note["break_legal"] = list(bl)
                self.note.setdefault("break_places", []).append([round(float(c.cue[0]), 3), bool(bl[0])])
                if not bl[0]:                       # the next place; this one sent if none breaks legally
                    spare = spare or (0.0, plan, c, out)
                    continue
            if sc is not None and not brk:
                ok, val = P.exact(c, out, pos, state, sc)
            else:
                ok, val = c.call is None or P.confirm(c, out, pos, state), c.value
            if not ok:
                self.note.setdefault("unconfirmed", []).append(c.call)
                if self.legal is None and self.M["legal_fallback"] and (
                        P.exact_legal(c, out, pos, state, sc) if sc is not None and not brk
                        else P.confirm(c, out, pos, state, legal_only=True)):
                    self.legal = (plan, c)
                continue
            why = K.check(self._body(plan, c))
            if why is not None:
                self.note.setdefault("refusable", []).append(why[:80])
                continue
            trials.append((val, plan, c, out))
            if sc is None or brk or len(trials) >= TRIAL_K or val >= TRIAL_GOOD:
                break
        done.close()                                # (the workers' candidates not started are dropped)
        if not trials and spare is not None and K.check(self._body(spare[1], spare[2])) is None:
            trials = [spare]
        if not trials:
            return None
        val, plan, c, out = max(trials, key=lambda t: t[0])
        self.note.update(value=round(val, 2), trials=[f"{t[2].call}={t[0]:.2f}" for t in trials])
        if sc is not None:                          # what it expects the table to do (screen/ compares)
            o = P.S.play(dict(pos, cue=tuple(c.cue)), *P.at_contact(out, sc))
            self.note["pred"] = None if o is None else sorted(o["potted"])
        return self._command(plan, c)

    def _rehearsed(self, cands, pos, state, t0, wall, w_end, more, brk, failed):
        """(c, the table with its cue ball, plan or None, its report or why not, the log) of each candidate rehearsed
        (pp_stroke.plan_shot), in order: here one by one, or side by side in the workers (MODES workers, pp_pool)."""
        sc = self.scatter
        work = (lambda: w_end - K.WORK[0]) if more else (lambda: min(w_end - K.WORK[0], WORK_CAND))   # noqa: E731
        reh = self.M["break_rehearsals"] if more else K.REHEARSALS
        bias = self._bias()

        def wanted():
            for c in cands:
                if time.monotonic() - t0 > wall - 10.0 or K.WORK[0] >= w_end:
                    return
                if stroke_key(c) in self.banned:
                    self.note.setdefault("banned", []).append(c.call)
                    continue
                if any(math.dist(c.cue, q) < 0.005 and abs((c.aim - a + 180.0) % 360.0 - 180.0) < NEAR_DEG
                       for q, a in failed):
                    self.note["near_failed"] = self.note.get("near_failed", 0) + 1   # a neighbour could not be built
                    continue
                self.note["tried"] += 1
                yield c, dict(pos, cue=tuple(c.cue))

        def spec(c, here):                          # its accept test (pp_pool._accept)
            if brk:
                return ("break", (here, sc)) if sc is not None else ("clean", ()) if self.M["break_clean"] else \
                    (None, ())
            if sc is not None:
                return "exact", (c, pos, state, sc)
            return (None, ()) if c.call is None else ("confirm", (c, pos, state))

        if self.pool is None:
            for c, here in wanted():
                kind, args = spec(c, here)
                accept = self._break_ok if kind == "clean" else Q.accept(kind, args)
                log = []
                plan, out = K.plan_shot(self.B, (float(c.cue[0]), float(c.cue[1])), c.aim, c.v, here, log=log,
                                        deadline=t0 + wall, work_cap=K.WORK[0] + work(),
                                        far_ok=c.call is not None or brk, accept=accept, rehearsals=reh, bias=bias,
                                        late_ok=self.M["legal_fallback"])
                self._learn(log, bias)
                yield c, here, plan, out, log
            return
        jobs = ((c, dict(cue=(float(c.cue[0]), float(c.cue[1])), aim=c.aim, v=c.v, here=here, deadline=t0 + wall,
                         work=work(), far_ok=c.call is not None or brk, accept=spec(c, here), rehearsals=reh,
                         bias=bias, late_ok=self.M["legal_fallback"])) for c, here in wanted())
        for c, (plan, out, log, w) in self.pool.ordered(jobs):
            K.WORK[0] += w
            self._learn(log, bias)
            yield c, dict(pos, cue=tuple(c.cue)), plan, out, log

    def _bias(self):
        """The aim's usual miss of each bridge (mode bias): the median of its last BIAS_N first rehearsals' misses,
        with BIAS_MIN of them at least (pp_stroke.plan_shot bias), else None."""
        if not self.M["bias"]:
            return None
        return {b: float(np.median(x[-BIAS_N:])) for b, x in self.misses.items() if len(x) >= BIAS_MIN}

    def _learn(self, log, bias):
        """Its first rehearsal's aim miss (as built without the bias) from a plan_shot log, kept by bridge."""
        if bias is None:
            return
        bridge = None
        for x in log:
            if x[0] in K.BRIDGES:
                bridge = x[0]
            elif x[0] == "stroke" and not isinstance(x[-1], dict) and x[1] is not None and bridge is not None:
                self.misses.setdefault(bridge, []).append(float(x[1]) + bias.get(bridge, 0.0))
                return

    @staticmethod
    def _break_ok(out):
        """A break rehearsal to send: the tip on the ball's vertical centre line (side spin spreads the rack less),
        not below the centre (a draw breaks illegally), near full speed."""
        return abs(out.get("a", 1.0)) <= BREAK_A and out.get("b", -1.0) >= 0.0 and out.get("V0", 0.0) >= BREAK_V_MIN

    def _body(self, plan, c):
        extra = {}
        if c.call is not None:
            extra["call"] = c.call
        if "cue" not in self.table_now:             # ball in hand: where it places the cue ball
            extra.update(cue_x=round(float(c.cue[0]), 5), cue_y=round(float(c.cue[1]), 5))
        return K.command(plan, extra)

    def _command(self, plan, c):
        self.note["sent"] = c.call or "break"
        self.sent = (self.table_now, stroke_key(c))
        return self._body(plan, c)

    def _hold(self, cue=None, call="safety", why=""):
        """A stroke that never reaches the ball (a foul), so that the game goes on."""
        self.note.update(sent="held", why=why)
        body = {"type": "stroke", "bridge": K.BRIDGES[0], "stance": list(HOLD_STANCE),
                "rows": [[round(float(q), 6) for q in K.ST.carry(K.BRIDGES[0])]]}
        if call is not None:
            body["call"] = call
        if cue is not None:
            body.update(cue_x=round(float(cue[0]), 5), cue_y=round(float(cue[1]), 5))
        return body


def fail_steps(log):
    """A failed plan_shot's log in short: each build, settle and stroke step that failed (bridge: why), counted."""
    out = {}
    for x in log:
        if x[0] in K.BRIDGES:
            k = f"{x[0]} build: {str(x[3])[:30]}" if x[3] is not None else None
        elif x[0] in ("settle", "rebuild"):
            k = f"{x[0]}: {str(x[-1])[:30]}"
        elif x[0] == "stroke" and isinstance(x[-1], dict):
            k = "stroke: " + ",".join(f for f, v in x[-1].items() if v not in (None, True, False, 0, 0.0, [])
                                      or (f in ("contact", "in_groove") and not v))
        else:
            k = None
        if k:
            out[k] = out.get(k, 0) + 1
    return "; ".join(f"{k} x{n}" for k, n in out.items())


def stroke_key(c):
    """A candidate's stroke as the table sees it: where the cue ball is, the direction, the call."""
    return (round(float(c.cue[0]), 2), round(float(c.cue[1]), 2), round(float(c.aim) % 360.0), c.call)


def same_table(a, b):
    """The same balls, each within SAME_M of where it was."""
    return set(a) == set(b) and all(math.dist(a[k], b[k]) <= SAME_M for k in a)
