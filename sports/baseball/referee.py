"""The umpire: one pitch and the play after it, judged from the world (where the ball, the bat and the robots are, the
world's events), one rule per method. The count, the runners and the score are innings.py's.

A pitch (Play) goes PITCH -> (the batter hits it) BATTED -> (fair) LIVE, and ends with a decision:
  ("call", "ball" | "strike" | "foul" | "hbp")   a pitch not put in play (innings.Innings.pitch)
  ("play", reached)                               a fair ball, the batter-runner out (0) or safe on base 1..4
Rules (MLB Official Baseball Rules 2026 with this sport's deviations, sport.toml):
- the pitch (Definitions: Strike, Ball): crossing the plate's middle plane inside the zone (field.in_zone) is a strike;
  swung at (the bat square before the ball reached the plate) and missed, a strike; touching the ground first, or
  outside the zone, a ball; called once the ball is past the batter (a contact behind the plate's middle is a batted
  ball); touching the batter's body (not the bat) before the plate, a dead ball: unswung a hit by pitch (5.05(b)(2)),
  swung at a strike; not released
  within PITCH_CLOCK s, a ball (5.07(c), the pitch timer); released off the rubber, a ball (6.02(b): illegal pitch).
- the batted ball (Definitions: Fair Ball, Foul Ball): caught in the air, the batter is out whether fair or foul
  (5.09(a)(1)); off the net, behind the plate, or first touching the ground (or a robot) in foul territory before
  passing first or third base, foul; past those bases, first landing beyond them, or stopping (or picked up) before
  them, fair or foul by where it is; over the fence fair on the fly, a home run (5.05(a)(5)); bouncing over it, two
  bases (5.05(a)(6)).
- the batter-runner (5.09(b)): out if a fielder holding the ball has a foot on first base before the runner touches it
  (the force), or touches the runner with the ball (its glove or throwing hand within TAG_M) while it is off a base
  (the tag); it may overrun first (5.09(b)(4)); safe on a base (or overrunning first), the play ends once a fielder has
  held the ball HOLD_S, or after PLAY_S. The other runners are ghost runners (innings.py, D3).
- the fielders' stations (D11): at the release every fielder's pelvis where field.station_problem allows, else a ball
  (as an illegal pitch).
- contact (D12): a batted ball touching the batter in the box is foul; out of the box, before a fielder touched it, the
  batter-runner is out (5.09(b)(7)). The batter-runner touching (bump events) the fielder fielding the batted ball
  (fielder_on_ball: before any fielder touched it, the fielder whose glove pocket comes nearest the ball's predicted
  path, within FIELDING_M) is out (6.01(a): interference); touching a fair ball's fielder that neither holds the ball,
  fields it nor is the one a thrown ball flies to (the nearest to its path, within FIELDING_M) is awarded the base it
  runs to (6.01(h): obstruction). Touching the holder is the tag's business.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import ball as BL
import field as F
import robots as R
from world import FENCE, GROUND, NET

PITCH, BATTED, LIVE = "pitch", "batted", "live"
PITCH_CLOCK = 15.0                     # s: the pitcher's time to release (5.07(c): 15 s with the bases empty)
RUBBER_M = 0.6                         # m: the pitcher's pelvis from the rubber's middle at the release
PITCH_S = 2.0                          # s: a released pitch not at the plate by then is a ball
PLAY_S = 30.0                          # s: the longest play
HOLD_S = 1.0                           # s: a fielder holding the ball this long with the runner on a base ends the play
TAG_M = 0.06                           # m: a tag: the holding hand's box (or glove) this close to the runner's body
OVERRUN_M = 2.5                        # m: past first along the line, the batter-runner may come back untagged
STOPPED = 0.05                         # m/s: a ball this slow has stopped
PAST = -0.3                            # m: a pitch this far behind the plate's back point is past the batter
OVER = F.FENCE + 0.1                   # m: a ball this far from the plate has left the field
FIELDING_M = 1.0                       # m: a fielder fields the ball (or a throw comes to it) its pocket this near the
                                       # ball's predicted path (D12)
PATH_S = 1.5                           # s: the predicted path's length


class Play:
    """One pitch and its play; feed it every control step (step), read `decision` (None until it ends)."""

    def __init__(self, start_k: int, dt: float):
        self.k0, self.dt = start_k, dt
        self.state = PITCH
        self.released = None            # control step of the pitcher's release
        self.swung = False              # the bat came square while the pitch was on its way
        self.grounded = False           # the pitch touched the ground before the plate
        self.zone = None                # the pitch through the zone (at the plate's middle), once it is there
        self.prev_ball = None
        self.prev_bat = None
        self.hit_k = None
        self.touched = False            # the batted ball touched the ground, the net or a robot
        self.fielded = False            # a fielder touched (or caught) the batted ball
        self.base = 0                   # the batter-runner's last base touched safely
        self.held_since = None
        self.decision = None

    def _end(self, *decision):
        self.decision = tuple(decision)

    # ------------------------------------------------------------------ each control step
    def step(self, k: int, w, events: list[dict]) -> None:
        """Control step k of world w after its step, with its events."""
        if self.decision is None and self.state == PITCH:
            self._pitch(k, w, events)
        if self.decision is None and self.state == BATTED:
            self._batted(w, events)
        if self.decision is None and self.state == LIVE:
            self._live(k, w, events)
        self.prev_ball = w.ball_pos()

    def _square(self, w) -> bool:
        """Did the bat come square this step (its axis turning through the world's -y)?"""
        knob, a = w.bat_axis()
        ang = math.atan2(a[1], a[0])
        crossed = self.prev_bat is not None and self.prev_bat < -math.pi / 2 <= ang and ang - self.prev_bat < 1.5
        self.prev_bat = ang
        return crossed

    def _pitch(self, k, w, events):
        square = self._square(w)
        if self.released is None:
            if any(e["ev"] == "release" and e["robot"] == R.PITCHER for e in events):
                self.released = k
                x, y = w.team.pos(R.PITCHER)
                if math.hypot(x - (F.PITCH + F.RUBBER[1] / 2), y) > RUBBER_M:
                    self._end("call", "ball")                       # an illegal pitch
                elif any(F.station_problem(*w.team.pos(i)) for i in R.FIELDERS):
                    self._end("call", "ball")                       # a fielder where it may not stand (D11)
            elif (k - self.k0) * self.dt > PITCH_CLOCK:
                self._end("call", "ball")                           # the pitch timer
            return
        self.swung = self.swung or square
        for e in events:
            if e["ev"] == "bat":
                self.hit_k, self.state = k, BATTED
                return
            if e["ev"] == "touch" and e["what"] == R.BATTER:          # dead at once (5.05(b)(2), 5.09(a)(2))
                return self._end("call", "strike" if self.swung else "hbp")
            if e["ev"] == "touch" and e["what"] == GROUND:
                self.grounded = True
        p, p0 = w.ball_pos(), self.prev_ball
        if self.zone is None and p[0] <= F.ZONE_X < p0[0]:         # through the plate's middle plane: the call
            f = (p0[0] - F.ZONE_X) / (p0[0] - p[0])
            y, z = p0[1] + f * (p[1] - p0[1]), p0[2] + f * (p[2] - p0[2])
            self.zone = not self.grounded and F.in_zone(y, z, BL.RADIUS)
        past = p[0] < PAST or any(e["ev"] == "touch" and e["what"] in (NET, GROUND) and p[0] < F.ZONE_X
                                  for e in events)
        if past or (k - self.released) * self.dt > PITCH_S:        # by the batter (a deep contact still counts)
            self._end("call", "strike" if self.swung or self.zone else "ball")

    def _batted(self, w, events):
        """A batted ball until it is fair, foul or caught."""
        if self._interference(w, events):
            return self._end("play", 0)
        for e in events:
            if e["ev"] == "catch" and not self.touched:
                return self._end("play", 0)                         # caught on the fly: out (fair or foul)
            self.fielded = self.fielded or e["ev"] == "catch" or e["ev"] == "touch" and e["what"] in R.DEFENCE
            if e["ev"] != "touch":
                continue
            p = w.ball_pos()
            if e["what"] == R.BATTER and not self.fielded:
                if self._in_box(w):
                    return self._end("call", "foul")                # off the batter in the box
                if F.fair(p[0], p[1]):
                    return self._end("play", 0)                     # the batter-runner hit by its fair ball
            if e["what"] == FENCE and not self.touched:
                return self._end("play", 4) if F.fair(p[0], p[1]) else self._end("call", "foul")
            self.touched = True
            if e["what"] == NET or p[0] < 0.0:
                return self._end("call", "foul")
            if e["what"] == GROUND and math.hypot(p[0], p[1]) >= F.BASE:
                return self._decide(p)                              # first landing beyond the bases
            if 0 <= e["what"] < R.N:
                return self._decide(p)                              # touched by a robot
        p, v = w.ball_pos(), w.ball_vel()
        if math.hypot(p[0], p[1]) >= OVER:
            return self._end("play", 2 if self.touched else 4)
        if self.touched and (math.hypot(p[0], p[1]) >= F.BASE or np.linalg.norm(v) < STOPPED):
            self._decide(p)                                         # past the bases on the ground, or stopped

    def _decide(self, p):
        if F.fair(p[0], p[1]):
            self.state = LIVE
        else:
            self._end("call", "foul")

    def _live(self, k, w, events):
        """A fair ball in play: the batter-runner against the fielders."""
        for e in events:
            self.fielded = self.fielded or e["ev"] == "catch" or e["ev"] == "touch" and e["what"] in R.DEFENCE
            if e["ev"] == "touch" and e["what"] == R.BATTER and not self.fielded:
                return self._end("play", 0)                         # the batter-runner hit by the fair ball
        if self._interference(w, events):
            return self._end("play", 0)
        if self._obstruction(w, events):
            return self._end("play", min(4, self.base + 1))
        p = w.ball_pos()
        if math.hypot(p[0], p[1]) >= OVER:
            return self._end("play", 2)                             # bounced over the fence
        on = self._on_base(w)
        if on is not None and on > self.base:
            self.base = on
            if on == 4:
                return self._end("play", 4)                         # round the bases: an inside-the-park home run
        liable = on is None and not self._overrun(w)
        holder = w.hands.holder
        if holder is None:
            self.held_since = None
        else:
            i = holder[0]
            if self.base == 0 and any(F.on_base(1, x, y) for x, y in self._feet(w, i)):
                return self._end("play", 0)                         # forced out at first
            if liable and self._tag(w, i):
                return self._end("play", 0)                         # tagged out
            self.held_since = k if self.held_since is None else self.held_since
            safe = on if on is not None else self.base if self._overrun(w) else None   # on a base, or past first
            if safe is not None and safe >= 1 and (k - self.held_since) * self.dt >= HOLD_S:
                return self._end("play", safe)
        if (k - self.hit_k) * self.dt > PLAY_S:
            self._end("play", self.base)

    # ------------------------------------------------------------------ the batter-runner
    def _feet(self, w, i) -> list:
        return [w.data.xpos[b][:2] for b in w.team.feet[i]]

    def _on_base(self, w) -> int | None:
        """The highest base the batter-runner has a foot on, of those it may reach (up to the next one), or None."""
        feet = self._feet(w, R.BATTER)
        for b in range(min(self.base + 1, 4), 0, -1):
            if b == 4 and any(math.hypot(x - F.PLATE_FRONT / 2, y) <= F.PLATE_W for x, y in feet):
                return 4
            if b < 4 and any(F.on_base(b, x, y) for x, y in feet):
                return b
        return None

    def _overrun(self, w) -> bool:
        """Past first base along the foul line, within OVERRUN_M of it (5.09(b)(4))."""
        if self.base != 1:
            return False
        x, y = w.team.pos(R.BATTER)
        bx, by = F.base_xy(1)
        along, across = ((x - bx) - (y - by)) / math.sqrt(2), ((x - bx) + (y - by)) / math.sqrt(2)
        return 0.0 <= along <= OVERRUN_M and abs(across) <= 1.0

    def _tag(self, w, i) -> bool:
        """Fielder i's holding hand (its glove's leather or its throwing hand) within TAG_M of the batter-runner's
        body."""
        m, d = w.model, w.data
        names = R.GLOVE_GEOMS if w.hands.holder[1] == "glove" else ("hand",)
        return any(mujoco.mj_geomDistance(m, d, m.geom(R.prefix(i) + n).id, gb, 0.2, None) <= TAG_M
                   for n in names for gb in w.body_geoms[R.BATTER])

    # ------------------------------------------------------------------ contact (D12)
    def _in_box(self, w) -> bool:
        x, y = w.team.pos(R.BATTER)
        return F.BOX_X[0] <= x <= F.BOX_X[1] and F.BOX_IN <= y <= F.BOX_OUT

    def _bumped(self, events) -> list[int]:
        """The fielders the batter-runner touched this step."""
        return [a + b - R.BATTER for a, b in (e["robots"] for e in events if e["ev"] == "bump") if R.BATTER in (a, b)]

    def _on_ball(self, w) -> int | None:
        """The fielder fielding the ball or the one a throw flies to (fielder_on_ball), the ball free."""
        if w.hands.holder is not None:
            return None
        path = BL.track(w.ball_pos(), w.ball_vel(), x_end=-10.0, h=0.01, t_max=PATH_S)[:, 1:4]
        pockets = {i: w.data.site_xpos[w.model.site(f"{R.prefix(i)}pocket").id] for i in R.DEFENCE}
        return fielder_on_ball(path, pockets)

    def _interference(self, w, events) -> bool:
        """6.01(a): the batter-runner touched the fielder fielding the batted ball (no fielder has touched it yet)."""
        bumped = self._bumped(events)
        return bool(bumped) and not self.fielded and self._on_ball(w) in bumped

    def _obstruction(self, w, events) -> bool:
        """6.01(h): the batter-runner touched a fielder that neither holds the ball, fields the batted ball nor is the
        one a throw flies to."""
        holder = w.hands.holder[0] if w.hands.holder is not None else None
        bumped = [i for i in self._bumped(events) if i != holder]
        return bool(bumped) and any(i != self._on_ball(w) for i in bumped)


def fielder_on_ball(path, pockets: dict) -> int | None:
    """The fielder whose glove pocket comes nearest the ball's predicted path (rows x, y, z from where it is now), if
    within FIELDING_M."""
    P = np.asarray(path, float)
    best = min(((float(np.min(np.linalg.norm(P - np.asarray(q, float), axis=1))), i) for i, q in pockets.items()),
               default=(math.inf, None))
    return best[1] if best[0] <= FIELDING_M else None
