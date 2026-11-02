"""billiards_g1's practice player (sport.toml [devworld.practice_player]): our own black-box player program, not an
official opponent level. It plays a practice world's other seat at the low level, as a seat would: it sees the table
only through its head camera's looks (pp_eyes), chooses a called shot by plain geometry (pp_player: the ghost ball,
clear lines, no position play, no spin), and sends one whole stroke of joint rows with the mechanical bridge (pp_stroke:
inverse kinematics and rehearsals in the toolkit's stroke stage). It uses the seat's public toolkit only (/srv/robot in
its container: stage.py, stroke_codec.py, kit/, bodies/) and imports no official code.

A turn: the first call asks for LOOKS (6 views from both long sides); the second perceives the balls and sends the
stroke: the best shots (by cut angle and distances) tried in order until one rehearses well (the cue in the V, the
contact clean), else a safety at its nearest ball, else a held stroke (a foul) so the game goes on.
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
import pp_stroke as K  # noqa: E402

W, L, R = E.W, E.L, E.R
OFF = 0.5                                           # m: the looks stand this far outside the cushions
LOOKS = [{"x": -OFF, "y": y, "yaw": 0.0, "bridge": "rest"} for y in (0.35, L / 2, L - 0.35)] + \
        [{"x": W + OFF, "y": y, "yaw": 180.0, "bridge": "rest"} for y in (0.35, L / 2, L - 0.35)]
# where a pocketed ball goes: a point a little inside each pocket's mouth
POCKETS = {"lb": (0.014, 0.014), "lc": (-0.012, L / 2), "lt": (0.014, L - 0.014),
           "rb": (W - 0.014, 0.014), "rc": (W + 0.012, L / 2), "rt": (W - 0.014, L - 0.014)}
POCKET_CLEAR = 0.065 + R                            # m: a placed cue ball this far from a pocket's centre at least
MAX_CUT = 70.0                                      # deg
V_MIN, V_MAX, V_BREAK = 0.6, 1.25, 1.3             # m/s: the rest's cap is 1.3 (/spec bridges.speed_cap_m_s)
BREAK_CUE = (W / 2, 0.40)                           # the cue ball for the break (above the head string)
HEAD_STRING_Y = L / 4
BUDGET_S = 150.0                                    # s: the time a turn spends on rehearsals at most
TRIES = 4                                           # shots tried in the stroke stage
HOLD_STANCE = [-0.8, L / 2, 0.0]                    # the held stroke's stance (a foul: no contact)
SOLIDS, STRIPES = [str(i) for i in range(1, 8)], [str(i) for i in range(9, 16)]


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _clear(a, b, balls, skip, width=2 * R):
    """No ball of balls (but skip) within width of the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = float(d @ d)
    for k, p in balls.items():
        if k in skip:
            continue
        t = 0.0 if n < 1e-12 else min(1.0, max(0.0, float((np.asarray(p) - a) @ d) / n))
        if np.linalg.norm(a + t * d - p) < width:
            return False
    return True


def _behind_clear(cue, u, balls):
    """The cue and the rest behind the cue ball clear of the other balls (the cue's line back 0.65 m, the rest's head
    0.2-0.5 m back and 0.12 m to each side)."""
    lat = np.array([-u[1], u[0]])
    for k, p in balls.items():
        if k == "cue":
            continue
        r = np.asarray(p) - cue
        x, y = float(r @ u), float(r @ lat)
        if -0.65 < x < 0.0 and abs(y) < 2 * R + 0.012:
            return False
        if -0.5 < x < -0.2 and abs(y) < 0.12 + R:
            return False
    return True


def targets(state) -> list[str]:
    """The balls the player may call: the 8 when it is on it, else its group's (any but the 8 on an open table)."""
    if state.get("on_the_8"):
        return ["8"]
    g = str(state.get("your_group") or "open")
    if g.startswith("solids"):
        return SOLIDS
    if g.startswith("stripes"):
        return STRIPES
    return SOLIDS + STRIPES


def shots(cue, balls, legal):
    """Called shots by the ghost ball, best first: [(score, ball, pocket, aim_deg, speed)]."""
    out = []
    for b in legal:
        if b not in balls:
            continue
        t = np.asarray(balls[b], float)
        for pk, a in POCKETS.items():
            to_pocket = np.asarray(a) - t
            ghost = t - 2 * R * _unit(to_pocket)
            to_ghost = ghost - cue
            d1, d2 = float(np.linalg.norm(to_ghost)), float(np.linalg.norm(to_pocket))
            if d1 < 0.02:
                continue
            u = to_ghost / d1
            cut = math.degrees(math.acos(max(-1.0, min(1.0, float(u @ _unit(to_pocket))))))
            if cut > MAX_CUT:
                continue
            if not (_clear(cue, ghost, balls, {"cue", b}) and _clear(t, a, balls, {"cue", b})
                    and _behind_clear(cue, u, balls)):
                continue
            score = math.cos(math.radians(cut)) ** 2 / (1.0 + d1 + 1.5 * d2)
            v = float(np.clip(0.45 + 0.45 * (d1 + d2 / max(0.3, math.cos(math.radians(cut)))), V_MIN, V_MAX))
            out.append((score, b, pk, math.degrees(math.atan2(u[1], u[0])) % 360.0, v))
    return sorted(out, reverse=True)


def placements(balls, kitchen):
    """Where to put the cue ball in hand: a grid of the legal places (above the head string in the kitchen)."""
    out = []
    for x in np.arange(0.10, W - 0.05, 0.08):
        for y in np.arange(0.10, (HEAD_STRING_Y - 0.02) if kitchen else L - 0.05, 0.08):
            p = np.array([x, y])
            if any(np.linalg.norm(p - np.asarray(q)) < 2 * R + 0.01 for k, q in balls.items() if k != "cue"):
                continue
            if any(math.hypot(x - (0.0 if k[0] == "l" else W), y - {"b": 0.0, "c": L / 2, "t": L}[k[1]]) <
                   POCKET_CLEAR for k in POCKETS):
                continue
            out.append(p)
    return out


class Player:
    """The practice player of one seat (core/practice_player.py: Class(spec, seat, seed).act(view))."""

    def __init__(self, spec, seat, seed=0):
        self.seat, self.rng = seat, np.random.default_rng(seed)
        self.B = None                                # the stroke builder (the stage's model), made on first use
        self.last = None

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
        return self.choose(state, balls)

    # ------------------------------------------------------------------ the shot
    def choose(self, state, balls):
        t0 = time.monotonic()
        bih = state.get("ball_in_hand")
        if state.get("break_shot"):
            cue = np.array(BREAK_CUE)
            apex = np.array([W / 2, 0.75 * L])
            u = apex - cue
            plan = self._plan(cue, math.degrees(math.atan2(u[1], u[0])), V_BREAK, balls, t0)
            if plan is None:
                return self._hold(cue if bih else None, call=None)
            return self._command(plan, cue, None, place=bih is not None)
        legal = targets(state)
        if bih:
            kitchen = not str(bih).startswith("anywhere")
            cands = []
            for p in placements(balls, kitchen):
                s = shots(p, balls, legal)
                if s:
                    cands.append((s[0][0], p, s[0]))
            cands.sort(key=lambda c: -c[0])
            tries = [(p, s) for _, p, s in cands[:TRIES]]
        else:
            if "cue" not in balls:                   # not seen: nothing to aim from (a held stroke)
                return self._hold()
            cue = np.asarray(balls["cue"], float)
            tries = [(cue, s) for s in shots(cue, balls, legal)[:TRIES]]
        for cue, (score, b, pk, aim, v) in tries:
            plan = self._plan(cue, aim, v, balls, t0)
            if plan is not None:
                return self._command(plan, cue, f"{b}:{pk}", place=bih is not None)
        cue = np.asarray(balls.get("cue", tries[0][0] if tries else (W / 2, 0.4)), float)
        for b in sorted((b for b in legal if b in balls), key=lambda b: np.linalg.norm(np.asarray(balls[b]) - cue)):
            u = np.asarray(balls[b]) - cue          # a safety: straight at the nearest legal ball
            plan = self._plan(cue, math.degrees(math.atan2(u[1], u[0])) % 360.0, 0.7, balls, t0)
            if plan is not None:
                return self._command(plan, cue, "safety", place=bih is not None)
            break
        return self._hold(cue if bih else None)

    def _plan(self, cue, aim, v, balls, t0):
        if time.monotonic() - t0 > BUDGET_S:
            return None
        pos = {k: tuple(p) for k, p in balls.items() if k != "cue"}
        pos["cue"] = (float(cue[0]), float(cue[1]))
        plan, _ = K.plan_shot(self.B, pos["cue"], aim, v, pos)
        return plan

    def _command(self, plan, cue, call, place):
        extra = {}
        if call is not None:
            extra["call"] = call
        if place:
            extra.update(cue_x=round(float(cue[0]), 5), cue_y=round(float(cue[1]), 5))
        return K.command(plan, extra)

    def _hold(self, cue=None, call="safety"):
        """A stroke that never reaches the ball (a foul), so that the game goes on."""
        body = {"type": "stroke", "bridge": K.BRIDGE, "stance": list(HOLD_STANCE),
                "rows": [[round(float(q), 6) for q in K.ST.carry(K.BRIDGE)]]}
        if call is not None:
            body["call"] = call
        if cue is not None:
            body.update(cue_x=round(float(cue[0]), 5), cue_y=round(float(cue[1]), 5))
        return body
