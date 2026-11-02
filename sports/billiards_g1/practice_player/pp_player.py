"""billiards_g1's practice player (sport.toml [devworld.practice_player]): our own black-box player program, not an
official opponent level. It plays a practice world's other seat at the low level, as a seat would: it sees the table
only through its head camera's looks (pp_eyes), chooses its shot with its own look-ahead (pp_plan: called pots with
position play, safeties and ball-in-hand places, each played out on pooltool from the balls it saw, pp_sim), and
sends one whole stroke of joint rows with the mechanical bridge (pp_stroke: inverse kinematics and rehearsals in the
toolkit's stroke stage). It uses the seat's public toolkit (/srv/robot in its container: stage.py, stroke_codec.py,
kit/, bodies/) and the image's pooltool only, imports no official code and reads nothing of its opponent's.

A turn: the first call asks for LOOKS (6 views from both long sides); the second perceives the balls and sends the
stroke: the candidates best first, each rehearsed in the stroke stage (the cue in the V, the contact clean), its
measured cue state played out again (pp_plan.confirm) and checked as the arbiter checks it (stage.check_plan); the
first that passes is sent; else the first rehearsed one legal in every draw; else a held stroke (a foul) so the
game goes on. Asked again for the same shot (its act was refused), or on an error of its own, it sends the held
stroke.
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
WALL_S = float(os.environ.get("PP_WALL_S", "180"))  # s: a turn's wall-clock cap (timeout_s 240), for slow machines
BREAK_REHEARSALS = 6                                # the break's whole strokes rehearsed at most (its speed and line)
TRIES = 10                                          # candidates tried in the stroke stage, best first
HOLD_STANCE = [-0.8, L / 2, 0.0]                    # the held stroke's stance (a foul: no contact)


class Player:
    """The practice player of one seat (core/practice_player.py: Class(spec, seat, seed).act(view))."""

    def __init__(self, spec, seat, seed=0):
        self.seat, self.rng = seat, np.random.default_rng(seed)
        self.B = None                                # the stroke builder (the stage's model), made on first use
        self.log = []                                # one line a stroke: what it sent and why (screen/ reads it)
        self.last_k = None                           # the shot number of its last act

    def act(self, view):
        state = view.get("state") or {}
        if state.get("result") is not None or state.get("game_over"):
            return None
        obs = view.get("observations")
        if not obs:
            return {"observe": [dict(q) for q in LOOKS]}
        on_table = list(state.get("balls_on_table") or [])
        if state.get("cue_ball_on_table", True) and not state.get("ball_in_hand"):
            on_table = ["cue"] + on_table
        balls = E.table(obs, on_table)
        if self.B is None:
            self.B = K.Builder()
        self.note = {"seen": len(balls), "expected": len(on_table), "cue_seen": "cue" in balls, "tried": 0}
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
        pos = {b: tuple(p) for b, p in balls.items() if b != "cue"}
        if state.get("break_shot"):
            u = np.array([W / 2, 0.75 * L]) - np.array(BREAK_CUE)
            cands = [P.Cand(np.array(BREAK_CUE), None, math.degrees(math.atan2(u[1], u[0])), V_BREAK, 0.0, {})]
        else:
            if not bih and "cue" not in balls:      # not seen: nothing to aim from (a held stroke)
                return self._hold(why="cue ball not seen")
            cands = P.rank(state, balls)
            self.note.update(cands=len(cands), best=[repr(c) for c in cands[:3]], ranked_s=round(time.monotonic() - t0, 1),
                             cue=None if bih else [round(float(x), 3) for x in balls["cue"]])
        w0 = K.WORK[0]
        legal = None                                # a rehearsed stroke not confirmed but legal in every draw
        for c in cands[:TRIES]:
            if time.monotonic() - t0 > WALL_S - 10.0 or K.WORK[0] - w0 >= WORK_TURN:
                break
            self.note["tried"] += 1
            brk = bool(state.get("break_shot"))     # the break: its one candidate, the turn's work and more rehearsals
            plan, out = K.plan_shot(self.B, (float(c.cue[0]), float(c.cue[1])), c.aim, c.v, dict(pos, cue=tuple(c.cue)),
                                    deadline=t0 + WALL_S,
                                    work_cap=w0 + WORK_TURN if brk else min(w0 + WORK_TURN, K.WORK[0] + WORK_CAND),
                                    far_ok=c.call is not None or brk,
                                    accept=None if c.call is None else (lambda o, c=c: P.confirm(c, o, pos, state)),
                                    rehearsals=BREAK_REHEARSALS if brk else K.REHEARSALS)
            if plan is None:
                continue
            if c.call is not None and not P.confirm(c, out, pos, state):
                self.note.setdefault("unconfirmed", []).append(c.call)
                if legal is None and P.confirm(c, out, pos, state, legal_only=True):
                    legal = (plan, c)
                continue
            body = self._command(plan, c.cue, c.call, place=bih is not None)
            why = K.check(body)
            if why is None:
                self.note.update(value=round(c.value, 2), work=K.WORK[0] - w0)
                return body
            self.note.setdefault("refusable", []).append(why[:80])
        self.note["work"] = K.WORK[0] - w0
        if legal is not None:                       # better than a held stroke (a foul): sent as it is
            plan, c = legal
            body = self._command(plan, c.cue, c.call, place=bih is not None)
            if K.check(body) is None:
                self.note.update(value=round(c.value, 2), fallback=True)
                return body
        return self._hold(hold_at, call=hold_call, why="no candidate rehearsed well")

    def _command(self, plan, cue, call, place):
        self.note["sent"] = call or "break"
        extra = {}
        if call is not None:
            extra["call"] = call
        if place:
            extra.update(cue_x=round(float(cue[0]), 5), cue_y=round(float(cue[1]), 5))
        return K.command(plan, extra)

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
