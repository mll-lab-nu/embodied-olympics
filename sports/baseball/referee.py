"""The umpire: the world's physics turned into the rules engine's events every control step (rules.py decides; this
file only judges what happened on the field). One Umpire per pitch and its play: from the placing (the rules' phase
`pitch`) through the release, the pitch, the batted ball and the runners to time (the play over: rules.Game.time).

What it judges, from where the ball, the bat and the robots are and the world's events (world.py), each with the
rules engine's event (rules.py, its module docstring):
- the pitch (Definitions: Strike, Ball): released by the pitcher (pitch_released; within PITCH_CLOCK s of the placing,
  18 s with a runner on base, else a ball: the pitch timer, OBR 5.07(c); released off the rubber, or a fielder off
  its station, or the catcher out of its box: a ball, D10, D11; slower than SLIP_MPS towards the plate, the ball
  slipped from the hand (rules.py D12): over a foul line within PITCH_S a ball, else no_pitch, or balk with a runner on
  base, the timer running on at the next placing; the timer run out or the ball slipped is a delay first, rules.py
  D14: from the 4th in a row the batter to first instead); reaching the batter (crossing the plate's middle
  plane, a bat contact or touching the batter: pitch_reached_batter, LL 7.13); the result (pitch_result): crossing
  the plane inside the zone (field.in_zone) a called strike, swung at (the bat square before the ball reached the
  plate) and missed a swinging strike, touching the ground first or outside the zone a ball, touching the batter's body
  dead at once (5.06(c)(1)): swung at, or in the strike zone (where it crossed the plate's middle plane or, touching
  the batter first, where its flight before the touch would cross it), a strike; else a hit by pitch if the batter
  tried to avoid it (its trunk moved AVOID_M away from the pitch's line since the release), a ball if not (5.05(b)(2):
  no award either way); met by the bat a batted ball (a bunt if the bat's sweet spot
  moved slower than BUNT_MPS) or, held by the catcher before it touched anything else within FOUL_TIP_S, a foul tip;
  the catcher holding the pitch before it touched the ground or anything else (catcher_caught, clean or not: a third
  strike waits for it).
- the batted ball (Definitions: Fair Ball, Foul Ball; D12): caught by a fielder's glove before it touched the ground,
  the fence or the net (fly_caught, fair or foul); off the net, behind the plate, or first touching the ground or a
  robot in foul territory before passing first or third base, foul; past those bases, first landing beyond them, or
  stopping (or touched by a fielder) before them, fair or foul by where it is (fair: infield if it is in the
  infield then, field.infield); over the fence fair in flight a home run, bouncing over it a ground-rule double
  (out_of_play); touching a runner (the batter-runner out of its box) before a fielder touched it, interference in
  fair territory (5.09(b)(7)), foul in foul territory and off the batter in its box; a fair fly whose apex is at least
  IFLY_APEX high and whose landing is in the infield, with 0-1 out and runners on first and second: an infield fly.
- the runners (real robots): a foot on a bag (field.on_base, BAG_MARGIN for the foot's size; home plate within HOME_R)
  is base_touched, leaving it runner_left_base (before the pitch reached the batter: left early, LL 7.13); the
  batter-runner leaving first along the foul line within OVERRUN_M (OBR 5.09(b)(4) Exception: overrun=True), then
  turning out of that lane towards second (reported again, liable).
- the fielders: one holding the ball with a foot on a bag (force_base); its holding hand (the glove's leather, or the
  throwing hand's box) within TAG_M of a runner's body (tag, every step it touches); within ATTEMPT_M of a runner off
  its base, a tag attempt: the runner more than PATH_M (3 ft) off its base path then is out (off_path, 5.09(b)(1)).
- the running lane (5.09(a)(11)): a fielder's throw after a fair ball touching the batter-runner in the last half of
  its way to first with a foot out of the lane (the 3 ft beyond the foul line): out (interference).
- the batter hitting the ball with a foot on the ground entirely outside its box (6.03(a)(1)): out (interference).
- contact (D12): a runner touching the fielder fielding the batted ball (its glove's pocket nearest the ball's
  predicted path, within FIELDING_M, before a fielder touched the ball) interferes (interference); a runner off its
  base touching a fielder that neither holds the ball, fields it nor is the one a throw flies to, standing in its way
  (within OBSTRUCT_M of its base path) while the runner moves along that path (6.01(h): the fielder "impedes the
  progress"), is obstructed and
  awarded the base after its last (obstruction; the batter-runner and the catcher touching within INCIDENTAL_M of the
  plate is incidental); the batter (its body or the bat) and the catcher touching before the pitch has reached the
  plate: where they touch says who caused it (batters_area). In the batter's box or over the plate the catcher
  reached in: catcher's interference (obstruction of the batter, 6.01(c)); anywhere else the batter reached out:
  batter's interference (the batter out, 6.03(a)(3)), or, its swing already square, a strike only (6.03(a)(3)
  Comment: the backswing hitting the catcher).
- the ball out of play: past the fence, behind the backstop or into the stands (field.in_play_area) after a throw or a
  pitch: a thrown ball out of play from its release's time (out_of_play "thrown").
- time (D8, rules.py D6): a fielder holding the ball in the infield (or round the plate) and no runner moving (none
  went MOVING over the last TIME_S) for TIME_S; or no runner moving and the ball not moving (held or still) for STALL_S; or PLAY_S after the release; after
  a pitch not put in play, no runner moving for TIME_S after its result (none on the field: EMPTY_S): the runners did
  not try to advance (a steal, a wild pitch), the platform returns the ball to the pitcher. A dead ball is the
  match's to end (match.py: DEAD_S, then time).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import ball as BL
import field as F
import robots as R
import rules
from world import DT, FENCE, GROUND, NET

PITCH_CLOCK, PITCH_CLOCK_ON = 15.0, 18.0   # s: the pitcher's time to release, the bases empty or not (OBR 5.07(c))
RUBBER_M = 0.6                         # m: the pitcher's pelvis from the rubber's middle at the release
SLIP_MPS = 2.0                         # m/s: a release slower than this towards the plate slipped from the hand (D12)
PITCH_S = 2.0                          # s: a released pitch not judged by then: judged
FOUL_TIP_S = 0.3                       # s after the contact: a batted ball held first by the catcher is a foul tip
CATCH_WAIT_S = 1.5                     # s after the plate: a pitch the catcher has not held by then is not caught
TIME_S = 1.0                           # s: a fielder holding the ball in the infield, no runner moving: time
STALL_S = 3.0                          # s: no runner moving and the ball not moving: time
EMPTY_S = 0.5                          # s: with no runner on the field, a pitch not put in play: time
PLAY_S = 110.0                         # s: the longest play from the release (60 s on the 10 m diamond, x the
                                       # base path's 1.83 on Little League's)
MOVING = 0.3                           # m: a runner that went farther than this over the last TIME_S moves (a
                                       # speed test, 0.15 m/s, took a robot standing on its base on FALCON, which
                                       # sways and drifts 0.15-0.27 m/s, for one advancing: time came only at PLAY_S
                                       # a pitch with a runner on base)
STOPPED = 0.05                         # m/s: a ball this slow has stopped
TAG_M = 0.06                           # m: a tag: the holding hand's box (or glove) this close to the runner's body
NEAR_M = 1.2                           # m: pelvises nearer than this are checked for a tag
OVERRUN_M, OVERRUN_W = 2.5, 1.0        # m: past first along the line and across it: the overrun's lane
BAG_MARGIN = 0.06                      # m: a foot's sole point this near a bag's square touches it (half a foot's width)
HOME_R = 0.3                           # m: a foot this near the plate's middle touches home
PAST = -0.3                            # m: a pitch this far behind the plate's back point is past the batter
AVOID_M = 0.05                         # m: the batter's trunk moving this far away from the pitch's line between the
                                       # release and the touch tried to avoid it (OBR 5.05(b)(2)(B) leaves it to the
                                       # umpire: a step back, a duck or a lean away all move the trunk farther)
BUNT_MPS = 3.0                         # m/s: a contact with the sweet spot slower than this is a bunt
IFLY_APEX = 3.0                        # m: an infield fly's apex at least this high
FIELDING_M = 1.0                       # m: a fielder fields the ball (or a throw comes to it) its pocket this near the
                                       # ball's predicted path (D12)
PATH_S = 1.5                           # s: the predicted path's length
INCIDENTAL_M = 3.0                     # m: the batter-runner touching the catcher this near the plate: incidental
OBSTRUCT_M = F.PATH_CLEAR               # m: a fielder this near a runner's base path stands in its way (6.01(h); the
                                       # distance a runner on the path touches it: D11's two G1 half widths and a margin)
PATH_M = 0.914                         # m: 3 ft: a runner farther than this off its base path avoiding a tag is out
                                       # (5.09(b)(1); the robot's size, not scaled)
ATTEMPT_M = 1.2                        # m: a fielder holding the ball this near a runner (pelvises: NEAR_M) attempts a tag
LANE_W = 0.914                         # m: the running lane's width beyond the first base line (5.09(a)(11): 3 ft)
LANE_EXIT_M = 1.0                      # m: before first base's bag the batter-runner may leave the lane to touch it (a
                                       # G1's stride and reach; 5.09(a)(11) Comment: "in the immediate vicinity")
FOOT_OUT_M = 0.11                      # m: a foot's sole point this far beyond a line is entirely past it (half a G1
                                       # sole's length)
FOOT_UP_M = 0.05                       # m: a foot's sole point higher than this is off the ground
BUMP_M = 0.2                           # m: after a bump, the batter's and the catcher's nearest geoms within this


def fielder_on_ball(path, pockets: dict) -> int | None:
    """The fielder whose glove pocket comes nearest the ball's predicted path (rows x, y, z from where it is now), if
    within FIELDING_M."""
    P = np.asarray(path, float)
    best = min(((float(np.min(np.linalg.norm(P - np.asarray(q, float), axis=1))), i) for i, q in pockets.items()),
               default=(math.inf, None))
    return best[1] if best[0] <= FIELDING_M else None


def batters_area(x: float, y: float) -> bool:
    """Is (x, y) the batter's: in its box (field.BOX_X, BOX_IN-BOX_OUT) or over the plate, up to the box's inner line?
    The catcher touching the batter or the bat there reached in (6.01(c)); touched anywhere else, the batter reached out
    (6.03(a)(3))."""
    in_box = F.BOX_X[0] <= x <= F.BOX_X[1] and F.BOX_IN <= y <= F.BOX_OUT
    return in_box or (0.0 <= x <= F.PLATE_FRONT and -F.PLATE_W / 2 <= y <= F.BOX_IN)


def touching(b: int, x: float, y: float) -> bool:
    """Is a foot's sole point (x, y) on base b (1-3, 4 = home), with BAG_MARGIN (HOME_R)?"""
    if b == rules.HOME:
        return math.hypot(x - F.PLATE_FRONT / 2, y) <= HOME_R
    cx, cy = F.base_xy(b)
    c = math.cos(math.pi / 4)
    u, v = ((x - cx) + (y - cy)) * c, (-(x - cx) + (y - cy)) * c
    return abs(u) <= F.BAG / 2 + BAG_MARGIN and abs(v) <= F.BAG / 2 + BAG_MARGIN


class Umpire:
    """One pitch and its play in match `m` (match.Baseball: its world W, its rules engine game, its robots): feed it
    every control step (step); it reports to the rules engine through m.report (which keeps the decisions and acts on
    them: parks robots). `over` once it has called time."""

    def __init__(self, m, k0: int):
        self.m, self.k0 = m, k0
        self.released = None             # control step of the pitcher's release
        self.slipped = None              # control step the ball slipped from the pitcher's hand (D12)
        self.reached = False             # the pitch reached the batter (reported)
        self.judged = False              # the pitch's result reported
        self.swung = False               # the bat came square while the pitch was on its way
        self.prev_bat = None
        self.pitch_touched = None        # what the pitch first touched (GROUND, NET, a robot) before the catcher held it
        self.crossed = None              # the step the pitch crossed the plate's plane (or met the bat / the batter)
        self.zone = None                 # the pitch through the zone at the plate's middle
        self.caught = None               # the catcher held the pitch clean (True), not (False), or not yet judged
        self.contact = None              # (control step, bunt) of the bat's contact, its result pending (foul tip)
        self.batted = False              # in_play reported: the batted ball is the play's
        self.touched = False             # the batted ball touched the ground, the fence, the net or a robot
        self.grounded = False            # it touched the ground (a home run needs none)
        self.fielded = False             # a fielder touched or caught the batted ball
        self.deflect = None              # where a fielder first touched the batted ball in the air (x, y)
        self.thrown = False              # a fielder has thrown the ball since the batted ball
        self.apex_done = False           # the infield fly judged at its apex
        self.throw_t = None              # the latest throw's release time (the pitch's first)
        self.prev_ball = None
        self.prev_flight = None          # the pitch's velocity and spin at the step before (its flight before a touch)
        self.at_release = None           # (the batter's slot, its trunk, the ball's position and velocity) at the release
        self.touch: dict = {}            # rid -> the bases its feet touch now
        self.overrun = None              # the batter-runner's overrun: "lane" (protected), None
        self.forcing: set = set()        # (fielder, base): holding the ball with a foot on the bag
        self.still_since = None          # control step since which time's conditions hold (TIME_S / STALL_S)
        self.trail: dict = {}            # rid -> its robot's positions over the last TIME_S (moving: MOVING)
        self.attempts: dict = {}         # rid -> its base path set at a tag attempt (from, to: x, y; 5.09(b)(1))
        self.progress: dict = {}         # rid -> its robot's positions over the last TIME_S, every step (6.01(h))
        self.judged_k = None             # control step time's wait began with no runner on the field
        self.over = False
        self.info: dict = {"result": None}   # the pitch's record (match.pitches)

    # ------------------------------------------------------------------ helpers
    @property
    def g(self):
        return self.m.game

    def t(self, k: int) -> float:
        return round(k * DT, 3)

    def report(self, k: int, event: str, *args, **kw):
        return self.m.report(self.t(k), event, *args, **kw)

    def feet(self, w, i) -> list:
        arb = w.team.arbs[i]
        return [w.data.site_xpos[s][:2] for s in arb.foot_site.values()]

    def bases_touched(self, w, i) -> set:
        out = set()
        for x, y in self.feet(w, i):
            for b in (1, 2, 3, rules.HOME):
                if touching(b, x, y):
                    out.add(b)
        return out

    def runners(self) -> dict:
        """rid -> its slot, for the rules' runners on the field (not yet home) that have a robot."""
        slots = self.m.slots
        return {r["rid"]: slots[r["rid"]] for r in self.g.runners() if r["base"] < rules.HOME and r["rid"] in slots}

    # ------------------------------------------------------------------ each control step
    def step(self, k: int, w, events: list[dict]) -> None:
        """Control step k of world w after its step, with its events."""
        if self.over or self.g.over:
            return
        for e in events:
            if e["ev"] == "power" and self.g.phase != rules.DEAD:
                self._power(k, w, e)
        if self.g.phase == rules.DEAD:
            return
        if self.g.phase == rules.PITCH:
            self._before(k, w, events)
        if self.g.phase == rules.LIVE and not self.over:
            halves = self.g.halves
            if not self.judged or self.contact is not None:
                self._pitch(k, w, events)
            elif self.caught is None and self.g.play.get("k_wait"):
                self._catch(k, w, events)
            if self.batted and self.g.play.get("batted") == "air" and self.g.halves == halves:
                self._batted(k, w, events)
            if self.g.phase == rules.LIVE and self.g.halves == halves:
                self._runners(k, w)
            if self.g.phase == rules.LIVE and self.g.halves == halves:
                self._fielders(k, w)
            if self.g.phase == rules.LIVE and self.g.halves == halves:
                self._base_paths(k, w)
            if self.g.phase == rules.LIVE and self.g.halves == halves:
                self._lane(k, w, events)
            if self.g.phase == rules.LIVE and self.g.halves == halves:
                self._contact(k, w, events)
            if self.g.phase == rules.LIVE and self.g.halves == halves:
                self._out_of_play(k, w)
            if self.g.phase == rules.LIVE and self.g.halves == halves:
                self._time(k, w)
        self.prev_ball = w.ball_pos()
        if self.released is not None and not self.judged:
            self.prev_flight = (w.ball_vel(), w.ball_spin())

    # ------------------------------------------------------------------ the power cap (rules.py D16)
    def _power(self, k, w, e) -> None:
        """A robot over the power cap (world.meter_power's event): a fielder's foul, the batter's (holding its bat:
        at the plate, or a batter-runner while its batted ball is in the air) or a runner's, reported to the rules."""
        i = e["robot"]
        if i in R.DEFENCE:
            role, rid = "fielding", R.prefix(i)
        else:
            rid = next((r for r, s in self.m.slots.items() if s == i), None)
            if rid is None:
                return                                         # a slot not in the game (parked)
            role = "batter" if w.bat_held(i) else "runner"
        g, judged = self.g, self.judged
        before = g.phase
        self.report(k, "power", rid, role)
        self.info.setdefault("power", []).append({"k": k, "robot": R.prefix(i), "role": role, "cap": e.get("cap"),
                                                  "w": e.get("w")})
        if g.phase == rules.DEAD and not judged and role in ("fielding", "batter"):
            if before == rules.PITCH:
                self.released = k
                self.info.update(k=k, speed=None)
            self.judged = True
            self.info.update(result="ball" if role == "fielding" else "power_strike", why="over the power cap (D16)")

    # ------------------------------------------------------------------ the pitch
    def _before(self, k, w, events):
        """The pitcher has the ball: the runners on their bases (leaving early: LL 7.13), the release, the clock."""
        self._runners(k, w)
        self._square(w)
        if self.g.phase != rules.PITCH:
            return
        if self.slipped is not None:
            self._slip(k, w)
            return
        if any(e["ev"] == "release" and e["robot"] == R.PITCHER for e in events):
            if -float(w.ball_vel()[0]) < SLIP_MPS:
                self.slipped = k
                return
            self.released = k
            self.throw_t = self.t(k)
            self.report(k, "pitch_released")
            self.info.update(k=k, speed=round(float(np.linalg.norm(w.ball_vel())), 2))
            b = self.m.batter_slot()
            if b is not None:
                self.at_release = (b, w.data.xpos[w.team.torso[b]].copy(), w.ball_pos(), w.ball_vel())
            x, y = w.team.pos(R.PITCHER)
            why = None
            if math.hypot(x - (F.PITCH + F.RUBBER[1] / 2), y) > RUBBER_M:
                why = "illegal pitch: off the rubber (D10)"
            elif any(F.station_problem(*w.team.pos(i)) for i in R.FIELDERS):
                why = "a fielder off its station (D11)"
            elif not F.in_catcher_box(*w.team.pos(R.CATCHER)):
                why = "the catcher out of its box (D11)"
            if why:
                self._result(k, "ball", why=why)
            return
        clock = PITCH_CLOCK_ON if any(r is not None for r in self.g.bases()) else PITCH_CLOCK
        if (k - self.k0) * DT > clock:
            self.report(k, "delay", "the pitch timer ran out")
            if self.g.phase != rules.PITCH:                    # the batter awarded first (D14)
                return
            self.released = k
            self.info.update(k=k, speed=None)
            self.report(k, "pitch_released")
            self._result(k, "ball", why="the pitch timer (OBR 5.07(c))")

    def _slip(self, k, w):
        """D12 (OBR 6.02(b) Comment): the slipped ball crossing a foul line within PITCH_S is a pitch, a ball; else no
        pitch (the bases empty) or a balk, the ball back with the pitcher, its pitch timer running on (match.reset)."""
        x, y, _ = w.ball_pos()
        crossed = not F.fair(x, y)
        if not crossed and (k - self.slipped) * DT <= PITCH_S:
            return
        self.report(k, "delay", "the ball dropped")
        if self.g.phase != rules.PITCH:                        # the batter awarded first (D14)
            return
        if crossed:
            self.released = k
            self.info.update(k=k, speed=None)
            self.report(k, "pitch_released")
            self._result(k, "ball", why="the ball slipped over a foul line (OBR 6.02(b) Comment)")
            return
        self.m.clock_k0 = self.k0
        self.report(k, "balk" if any(r is not None for r in self.g.bases()) else "no_pitch")

    def _square(self, w) -> bool:
        """Did the bat come square this step (its axis turning through the world's -y)?"""
        if not w.bat_held():
            self.prev_bat = None
            return False
        knob, a = w.bat_axis()
        ang = math.atan2(a[1], a[0])
        crossed = self.prev_bat is not None and self.prev_bat < -math.pi / 2 <= ang and ang - self.prev_bat < 1.5
        self.prev_bat = ang
        return crossed

    def _result(self, k, kind, bunt=False, why=None, touched=False):
        self.judged = True
        self.info.update(result=kind, swung=self.swung, zone=self.zone, **({"why": why} if why else {}),
                         **({"touched": True} if touched else {}))
        self.report(k, "pitch_result", kind, bunt=bunt, **({"touched": True} if touched else {}))
        if kind == "in_play":
            self.batted = True

    def _pitch(self, k, w, events):
        """The pitch on its way (or a contact whose result waits for a foul tip)."""
        square = self._square(w)
        if self.contact is not None:                   # a contact: a foul tip if the catcher holds it first
            kc, bunt = self.contact
            if any(e["ev"] == "catch" and e["robot"] == R.CATCHER for e in events):
                self.contact = None
                self.caught = True
                return self._result(k, "foul_tip")
            hit = any(e["ev"] in ("touch", "catch") for e in events)
            if (k - kc) * DT >= FOUL_TIP_S or hit or w.hands.holder is not None:
                self.contact = None
                self._result(k, "in_play", bunt=bunt)   # this step's touches: the batted ball's (step)
            return
        self.swung = self.swung or square
        batter = self.m.batter_slot()
        for e in events:
            if e["ev"] == "bat" and not self.judged:
                if batter is not None and self._out_of_box(w, batter):   # 6.03(a)(1): the batter out, the ball dead
                    self.judged = True
                    self.info.update(result="batter_out_of_box")
                    return self.report(k, "interference", self.g.batter, why="hitting the ball with a foot out of "
                                       "the batter's box", rule="OBR 6.03(a)(1)")
                self._reach(k)
                sp = self._sweet_speed(w)
                self.contact = (k, sp < BUNT_MPS)
                self.info.update(contact={"exit": e.get("exit"), "bat_mps": round(sp, 2)})
                return
            if e["ev"] == "touch" and e["what"] == batter and batter is not None and self.pitch_touched in (None, GROUND):
                self._reach(k)                         # dead at once (5.06(c)(1))
                bounced, self.pitch_touched = self.pitch_touched == GROUND, batter
                kind = self._touched_batter(w, batter, bounced)
                self._result(k, kind, touched=True)
                if "strike" in kind:
                    self._caught(k, True)              # (a dead ball: never a dropped third strike)
                return
            if e["ev"] == "touch" and self.pitch_touched is None and e["what"] != R.CATCHER:
                self.pitch_touched = e["what"]
            if e["ev"] == "catch" and e["robot"] == R.CATCHER and self.caught is None:
                self.caught = self.pitch_touched is None
        p, p0 = w.ball_pos(), self.prev_ball
        if self.crossed is None and p0 is not None and p[0] <= F.ZONE_X < p0[0]:   # the plate's middle plane
            f = (p0[0] - F.ZONE_X) / (p0[0] - p[0])
            y, z = p0[1] + f * (p[1] - p0[1]), p0[2] + f * (p[2] - p0[2])
            self.zone = self.pitch_touched is None and F.in_zone(y, z, BL.RADIUS)
            self.crossed = k
            self.info.update(cross=[round(float(y), 3), round(float(z), 3)])
            self._reach(k)
        if self.judged:
            return
        past = p[0] < PAST or self.caught is not None or (self.pitch_touched in (NET, GROUND) and p[0] < F.ZONE_X)
        if past or (k - self.released) * DT > PITCH_S:
            self._reach(k)
            kind = "swinging_strike" if self.swung else "called_strike" if self.zone else "ball"
            self._result(k, kind)
            if self.caught is not None:
                self._caught(k, self.caught)

    def _reach(self, k):
        if not self.reached:
            self.reached = True
            self.report(k, "pitch_reached_batter")

    def _touched_batter(self, w, b, bounced: bool) -> str:
        """The pitch touched batter b (5.05(b)(2); Definitions: Strike (f), (g)): swung at, a swinging strike; in the
        strike zone, a called strike; else a hit by pitch if the batter tried to avoid it, a ball if not."""
        if self.swung:
            return "swinging_strike"
        if self._zone_at_touch(bounced):
            return "called_strike"
        return "hbp" if self._avoided(w, b) else "ball"

    def _zone_at_touch(self, bounced: bool) -> bool:
        """Was the pitch in the strike zone when it touched the batter? Judged as every pitch is, where it crossed the
        plate's middle plane; touching the batter before, where its flight before the touch would have crossed it (a
        pitch off the ground never)."""
        if self.crossed is None and not bounced and self.prev_flight is not None:
            v, spin = self.prev_flight
            r = BL.fly_to_x(self.prev_ball, v, spin, x_stop=F.ZONE_X, h=0.002, t_max=1.0)
            self.zone = r is not None and F.in_zone(r[1][1], r[1][2], BL.RADIUS)
            if r is not None:
                self.info.update(cross=[round(float(r[1][1]), 3), round(float(r[1][2]), 3)])
        return bool(self.zone)

    def _avoided(self, w, b) -> bool:
        """Did batter b try to avoid the pitch: its trunk moved AVOID_M away from the pitch's line (across it) since
        the release? (A trunk on the line: AVOID_M across it, any way.)"""
        if self.at_release is None or self.at_release[0] != b:
            return False
        _, q0, p, v = self.at_release
        d = v / (np.linalg.norm(v) or 1.0)
        off, move = q0 - p, w.data.xpos[w.team.torso[b]] - q0
        off, move = off - (off @ d) * d, move - (move @ d) * d
        n = float(np.linalg.norm(off))
        away = float(move @ off) / n if n > 0.01 else float(np.linalg.norm(move))
        self.info.update(avoid_m=round(away, 3))
        return away >= AVOID_M

    def _out_of_box(self, w, i) -> bool:
        """A foot of robot i on the ground with its sole point FOOT_OUT_M beyond the batter's box's lines (6.03(a)(1):
        entirely outside the box)."""
        for site in w.team.arbs[i].foot_site.values():
            x, y, z = w.data.site_xpos[site]
            out = max(F.BOX_X[0] - x, x - F.BOX_X[1], F.BOX_IN - y, y - F.BOX_OUT)
            if z <= FOOT_UP_M and out > F.LINE_W / 2 + FOOT_OUT_M:
                return True
        return False

    def _sweet_speed(self, w) -> float:
        m, d = w.model, w.data
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, m.site(R.BAT_P + "bat_sweet").id, v, 0)
        return float(np.linalg.norm(v[3:]))

    def _catch(self, k, w, events):
        """A third strike waiting for the catcher: held clean, or not (touching anything else first, past it, late)."""
        for e in events:
            if e["ev"] == "touch" and self.pitch_touched is None and e["what"] != R.CATCHER:
                self.pitch_touched = e["what"]
            if e["ev"] == "catch" and e["robot"] == R.CATCHER:
                return self._caught(k, self.pitch_touched is None)
        late = self.crossed is not None and (k - self.crossed) * DT > CATCH_WAIT_S
        if self.pitch_touched is not None or late or w.ball_pos()[0] < F.CATCHER[0] - 1.5:
            self._caught(k, False)

    def _caught(self, k, clean: bool):
        self.caught = bool(clean)
        self.info["caught"] = self.caught
        if self.g.phase == rules.LIVE:
            self.report(k, "catcher_caught", self.caught)

    # ------------------------------------------------------------------ the batted ball
    def _batted(self, k, w, events):
        """A batted ball until it is fair, foul or caught. A fielder touching it in the air leaves it a fly that can be
        caught; fair or foul then by where the fielder touched it (Definitions: Fair Ball, Foul Ball)."""
        p = w.ball_pos()
        runner_of = {s: rid for rid, s in self.m.slots.items()}
        for e in events:
            if e["ev"] == "catch" and not self.touched:
                self.fielded = True
                return self.report(k, "fly_caught", R.POSITIONS.get(e["robot"], e["robot"]))
            if e["ev"] == "catch":
                self.fielded = True
            if e["ev"] != "touch":
                continue
            what = e["what"]
            if what in runner_of and not self.fielded:            # a runner (or the batter-runner) touched
                rid = runner_of[what]
                if what == self.m.batter_slot() and self._in_box(w, what):
                    return self.report(k, "foul")                 # off the batter in its box
                if F.fair(p[0], p[1]):
                    return self.report(k, "interference", rid)    # 5.09(b)(7), 6.01(a)
                return self.report(k, "foul")
            if what in R.DEFENCE or what in runner_of:            # a fielder (or a runner after one) touched it
                self.fielded = True
                if self.deflect is None:
                    self.deflect = (float(p[0]), float(p[1]))
                if p[2] > BL.RADIUS + 0.05:
                    continue                                       # in the air: still a fly
                return self._decide(k, self.deflect)
            first_touch = not self.touched
            self.touched = True
            self.grounded = self.grounded or what == GROUND
            if self.deflect is not None:
                return self._decide(k, self.deflect)
            if what == NET or p[0] < 0.0:
                return self.report(k, "foul")
            if what == GROUND and math.hypot(p[0], p[1]) >= F.BASE:
                return self._decide(k, p)                         # first landing beyond the bases
            if what == FENCE and first_touch:
                return self._decide(k, p)                         # off the fence on the fly: by where it is
        v = w.ball_vel()
        if not self.touched and not self.apex_done and v[2] <= 0.0 and self.prev_ball is not None:
            self.apex_done = True
            self._infield_fly(k, p, v)
        if self.touched and (math.hypot(p[0], p[1]) >= F.BASE or np.linalg.norm(v) < STOPPED):
            self._decide(k, p)                                    # past the bases on the ground, or stopped
        elif self.deflect is not None and np.linalg.norm(v) < STOPPED:
            self._decide(k, self.deflect)

    def _decide(self, k, p):
        if F.fair(p[0], p[1]):
            self.report(k, "fair", infield=F.infield(p[0], p[1]))
        else:
            self.report(k, "foul")

    def _infield_fly(self, k, p, v):
        """At the apex of a fly: an infield fly when it is high enough, lands in the infield, and the rules allow it."""
        if p[2] < IFLY_APEX or not self.g.infield_fly_possible():
            return
        land = BL.track(p, v, x_end=-10.0, h=0.01, t_max=4.0)
        x, y = land[-1, 1], land[-1, 2]
        under = land[land[:, 3] <= BL.RADIUS]
        if len(under):
            x, y = under[0, 1], under[0, 2]
        if F.fair(x, y) and F.infield(x, y, margin=0.0):
            self.report(k, "infield_fly")

    def _in_box(self, w, i) -> bool:
        x, y = w.team.pos(i)
        return F.BOX_X[0] <= x <= F.BOX_X[1] and F.BOX_IN <= y <= F.BOX_OUT

    # ------------------------------------------------------------------ the runners
    def _runners(self, k, w):
        """Each runner's feet on the bags: base_touched on a new touch, runner_left_base on leaving (the batter-runner's
        overrun of first along the line, then its turn towards second)."""
        g = self.g
        info = {r["rid"]: r for r in g.runners()}
        n = round(TIME_S / DT)
        for rid, slot in self.runners().items():
            self.progress[rid] = (self.progress.get(rid, []) + [tuple(w.team.pos(slot))])[-(n + 1):]
            now = self.bases_touched(w, slot)
            before = self.touch.get(rid)
            self.touch[rid] = now
            if before is None:                                     # first seen: its touches as they are (a runner
                before = {info[rid]["base"]} & now if info[rid]["on_base"] else set()   # placed on its bag)
                for b in sorted(now - before):
                    self.report(k, "base_touched", rid, b)
                continue
            for b in sorted(now - before):
                self.report(k, "base_touched", rid, b)
                if g.phase == rules.DEAD:
                    return
            for b in sorted(before - now):
                over = b == 1 and info[rid]["start"] == 0 and self._in_lane(w, slot)
                self.report(k, "runner_left_base", rid, b, overrun=over)
                if over:
                    self.overrun = rid
                if g.phase == rules.DEAD:
                    return
            if self.overrun == rid and 1 not in now and not self._in_lane(w, slot):
                self.overrun = None                                # out of the lane towards second: liable again
                self.report(k, "runner_left_base", rid, 1, overrun=False)

    def _in_lane(self, w, i) -> bool:
        """Past first base along the foul line, within OVERRUN_M and OVERRUN_W of it (5.09(b)(4))."""
        x, y = w.team.pos(i)
        bx, by = F.base_xy(1)
        along, across = ((x - bx) - (y - by)) / math.sqrt(2), ((x - bx) + (y - by)) / math.sqrt(2)
        return -0.5 <= along <= OVERRUN_M and abs(across) <= OVERRUN_W

    # ------------------------------------------------------------------ the fielders
    def _fielders(self, k, w):
        """The holder's foot on a bag (force_base, once per touch) and its holding hand on a runner (tag)."""
        holder = w.hands.holder
        if holder is None:
            self.forcing = set()
            return
        i, side = holder
        name = R.POSITIONS.get(i, i)
        now = {(i, b) for b in self.bases_touched(w, i)}
        for _, b in sorted(now - self.forcing):
            self.report(k, "force_base", name, b)
            if self.g.phase != rules.LIVE:
                return
        self.forcing = now
        m, d = w.model, w.data
        names = R.GLOVE_GEOMS if side == "glove" else ("hand",)
        hand = [m.geom(R.prefix(i) + n).id for n in names]
        me = np.asarray(w.team.pos(i))
        for rid, slot in self.runners().items():
            if np.linalg.norm(np.asarray(w.team.pos(slot)) - me) > NEAR_M:
                continue
            if any(mujoco.mj_geomDistance(m, d, h, gb, 0.2, None) <= TAG_M for h in hand for gb in w.body_geoms[slot]):
                self.report(k, "tag", name, rid)
                if self.g.phase != rules.LIVE:
                    return

    # ------------------------------------------------------------------ contact (D12)
    def _on_ball(self, w) -> int | None:
        """The fielder fielding the ball or the one a throw flies to (fielder_on_ball), the ball free."""
        if w.hands.holder is not None:
            return None
        path = BL.track(w.ball_pos(), w.ball_vel(), x_end=-10.0, h=0.01, t_max=PATH_S)[:, 1:4]
        pockets = {i: w.data.site_xpos[w.model.site(f"{R.prefix(i)}pocket").id] for i in R.DEFENCE}
        return fielder_on_ball(path, pockets)

    def _contact(self, k, w, events):
        """Bumps between a runner (or the batter) and a fielder: interference, obstruction; the batter and the catcher
        before the pitch reaches the plate: catcher's or batter's interference, by where they touch (batters_area)."""
        bumps = [tuple(e["robots"]) for e in events if e["ev"] == "bump"]
        batter = self.m.batter_slot()
        if not self.judged and self.released is not None and batter is not None and self.crossed is None and \
                self.contact is None:
            at = self._batter_on_catcher(w, batter, any(set(b) == {batter, R.CATCHER} for b in bumps))
            if at is not None:
                rid = self.g.batter
                if batters_area(*at):                             # the catcher reached in: catcher's interference
                    self.judged = True                            # (6.01(c))
                    self.info.update(result="catcher_interference")
                    return self.report(k, "obstruction", rid, 1)
                if self.swung:                                    # the backswing: a strike only (6.03(a)(3) Comment;
                    self._reach(k)                                # as a swung pitch touching the batter)
                    self._result(k, "swinging_strike")
                    return self._caught(k, True)
                self.judged = True                                # the batter reached out: batter's interference
                self.info.update(result="batter_interference")    # (6.03(a)(3))
                return self.report(k, "interference", rid)
        if not bumps:
            return
        runners = self.runners()
        slot_rid = {s: rid for rid, s in runners.items()}
        holder = w.hands.holder[0] if w.hands.holder is not None else None
        on_ball = None
        info = {r["rid"]: r for r in self.g.runners()}
        for a, b in bumps:
            for run, fld in ((a, b), (b, a)):
                if run not in slot_rid or fld not in R.DEFENCE:
                    continue
                rid = slot_rid[run]
                if on_ball is None:
                    on_ball = self._on_ball(w) if holder is None else -1
                if self.batted and not self.fielded and fld == on_ball:
                    self.info.setdefault("calls", []).append(["interference", rid, R.POSITIONS[fld]])
                    return self.report(k, "interference", rid)      # 6.01(a)
                incidental = fld == R.CATCHER and info[rid]["base"] == 0 and \
                    math.hypot(*w.team.pos(run)) < INCIDENTAL_M          # leaving the plate past the catcher
                if fld != holder and fld != on_ball and not info[rid]["on_base"] and not incidental and \
                        self._impedes(w, fld, run, info[rid]):
                    self.info.setdefault("calls", []).append(["obstruction", rid, R.POSITIONS[fld]])
                    return self.report(k, "obstruction", rid, min(rules.HOME, info[rid]["base"] + 1))   # 6.01(h)

    def _impedes(self, w, fld: int, run: int, r: dict) -> bool:
        """6.01(h): a fielder impedes the progress of a runner (robot run) only standing in its way, its pelvis within
        OBSTRUCT_M of the base path from the base the runner last touched to the next (the batter-runner's on past
        first along its overrun), while the runner makes progress along that path, either way: farther than MOVING
        along it over the last TIME_S (the umpire's moving runner; a shorter record: faster than MOVING / TIME_S). A
        runner standing or swaying by its base has no progress to impede."""
        a = np.asarray(F.base_xy(r["base"]))
        c = np.asarray(F.base_xy(min(r["base"] + 1, rules.HOME)))
        if r["base"] == 0:
            c = c + (c - a) / np.linalg.norm(c - a) * OVERRUN_M
        if F._to_segment(tuple(w.team.pos(fld)), a, c) > OBSTRUCT_M:
            return False
        u = (c - a) / np.linalg.norm(c - a)
        trail = self.progress.get(r["rid"]) or [tuple(w.team.pos(run))]
        if len(trail) <= round(TIME_S / DT):
            return abs(float(np.asarray(w.team.vel(run)) @ u)) > MOVING / TIME_S
        return abs(float(np.subtract(trail[-1], trail[0]) @ u)) > MOVING

    def _base_paths(self, k, w):
        """5.09(b)(1): a fielder holding the ball within ATTEMPT_M of a runner off its base attempts a tag; the runner's
        base path is then the straight line from where it is to the base it runs to (the next, or back to the one it
        last touched: where its velocity points more); more than PATH_M off that line while the attempt lasts (until
        they are ATTEMPT_M + PATH_M apart, the runner on a base or the ball not held): out."""
        holder = w.hands.holder
        if holder is None:
            self.attempts = {}
            return
        me = np.asarray(w.team.pos(holder[0]))
        info = {r["rid"]: r for r in self.g.runners()}
        for rid, slot in self.runners().items():
            r, p = info[rid], np.asarray(w.team.pos(slot))
            far = float(np.linalg.norm(p - me))
            if r["on_base"] or r["protected"] or far > ATTEMPT_M + PATH_M or (rid not in self.attempts and
                                                                                far > ATTEMPT_M):
                self.attempts.pop(rid, None)
                continue
            if rid not in self.attempts:
                v = np.asarray(w.team.vel(slot))
                ends = [np.asarray(F.base_xy(b)) for b in (min(r["base"] + 1, rules.HOME), r["base"])]
                lean = [float(v @ (e - p)) / max(float(np.linalg.norm(e - p)), 1e-6) for e in ends]
                self.attempts[rid] = (p.copy(), ends[0] if lean[0] >= lean[1] else ends[1])
                continue
            a, b = self.attempts[rid]
            u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
            off = abs(float((p - a) @ np.array([-u[1], u[0]])))
            if off > PATH_M:
                self.info.setdefault("calls", []).append(["off_path", rid, round(off, 2)])
                self.report(k, "off_path", rid)
                self.attempts.pop(rid, None)
                if self.g.phase != rules.LIVE:
                    return

    def _lane(self, k, w, events):
        """5.09(a)(11): a fielder's throw after a fair batted ball touching the batter-runner in the last half of its
        way to first (from BASE / 2 to LANE_EXIT_M short of the bag) with a foot out of the running lane (the 3 ft
        beyond the foul line, its lines in it; a sole point BAG_MARGIN past them): out (interference), the ball dead."""
        if not self.thrown or w.hands.holder is not None or self.g.play.get("batted") != "fair":
            return
        br = next((r for r in self.g.runners() if r["start"] == 0 and r["base"] == 0), None)
        slot = self.m.slots.get(br["rid"]) if br is not None else None
        if slot is None or not any(e["ev"] == "touch" and e["what"] == slot for e in events):
            return
        x, y = w.team.pos(slot)
        if not F.BASE / 2 <= (x - y) / math.sqrt(2) <= F.BASE - F.BAG - LANE_EXIT_M:
            return
        across = [(fx + fy) / math.sqrt(2) for fx, fy in self.feet(w, slot)]      # fair side positive
        edge = F.LINE_W / 2 + BAG_MARGIN
        if any(a > edge or a < -LANE_W - edge for a in across):
            self.info.setdefault("calls", []).append(["running_lane", br["rid"]])
            self.report(k, "interference", br["rid"], why="out of the running lane, the throw to first touching it",
                        rule="OBR 5.09(a)(11)")

    def _batter_on_catcher(self, w, batter: int, bumped: bool):
        """Where the batter touches the catcher's body or glove: with the bat (which meets no robot in the physics:
        scene.contact_bits), or, the two having bumped this step (bumped), with its body (the nearest geoms within
        BUMP_M). The (x, y) midway between the nearest points, or None."""
        m, d = w.model, w.data
        mine = list(w.body_geoms[R.CATCHER]) + [m.geom(R.prefix(R.CATCHER) + g).id for g in R.GLOVE_GEOMS]
        groups = []
        if w.bat_held() and np.linalg.norm(d.xpos[w.bat] - d.xpos[w.team.pelvis[R.CATCHER]]) <= 1.6:
            groups.append(([m.geom(f"{R.BAT_P}bat_{n}").id for n in R.BAT["s"]], 0.05, 0.0))
        if bumped:
            groups.append((w.body_geoms[batter], BUMP_M + 0.05, BUMP_M))
        ft, best = np.zeros(6), None
        for geoms, dmax, within in groups:
            for a in geoms:
                for b in mine:
                    dist = mujoco.mj_geomDistance(m, d, a, b, dmax, ft)
                    if dist <= within and (best is None or dist < best[0]):
                        best = (dist, (float(ft[0] + ft[3]) / 2, float(ft[1] + ft[4]) / 2))
            if best is not None:
                return best[1]
        return None

    # ------------------------------------------------------------------ out of play, time
    def _out_of_play(self, k, w):
        """The ball out of the playing field (field.in_play_area): a batted ball over the fence fair in flight a home
        run, bouncing out fair a ground-rule double, untouched in foul territory foul; after a throw (or a pitch) a
        thrown ball out of play."""
        p = w.ball_pos()
        if w.hands.holder is not None or F.in_play_area(p[0], p[1]):
            return
        state = self.g.play.get("batted")
        if self.batted and not self.thrown and state in ("air", "fair") and not self.g.play.get("ifly"):
            if state == "air" and not F.fair(p[0], p[1]) and self.deflect is None:
                return self.report(k, "foul")                      # into the stands untouched in foul territory
            hr = state == "air" and not self.grounded and F.fair(p[0], p[1]) and math.hypot(p[0], p[1]) >= F.FENCE
            kind = "home_run" if hr else "ground_rule_double"
            self.info["out_of_play"] = kind
            return self.report(k, "out_of_play", kind)
        if self.throw_t is not None and state != "air":
            self.info["out_of_play"] = "thrown"
            return self.report(k, "out_of_play", "thrown", t_throw=self.throw_t)

    def throw_released(self, k):
        """A fielder's throw left its hand at step k (match.py: a release by a defence robot after the pitch)."""
        self.throw_t = self.t(k)
        self.thrown = self.thrown or self.batted

    def _time(self, k, w):
        """Time (rules.Game.time) once the play has stopped (module docstring)."""
        if not self.judged or self.contact is not None or (self.batted and self.g.play.get("batted") == "air"):
            return
        if self.g.play.get("k_wait"):
            return
        runners = self.runners()
        if not runners and not self.batted:                    # no runner: a pitch not put in play ends at once
            if self.judged_k is None:
                self.judged_k = k
            if (k - self.judged_k) * DT >= EMPTY_S:
                self.over = True
                self.report(k, "time")
            return
        trail = self.trail
        n = round(TIME_S / DT)
        for rid, s in runners.items():
            trail[rid] = (trail.get(rid, []) + [tuple(w.team.pos(s))])[-(n + 1):]
        moving = any(math.dist(trail[r][0], trail[r][-1]) > MOVING or len(trail[r]) <= n and
                     math.hypot(*w.team.vel(s)) > MOVING / TIME_S for r, s in runners.items())
        holder = w.hands.holder
        held_in = holder is not None and (F.infield(*w.team.pos(holder[0])) or F.near_home(*w.team.pos(holder[0])))
        held_in = held_in or not self.batted            # a pitch not put in play: the runners' choice alone
        still = holder is not None or float(np.linalg.norm(w.ball_vel())) < STOPPED or not self.batted
        if moving or not still:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = k
        waited = 0.0 if self.still_since is None else (k - self.still_since) * DT
        long = self.released is not None and (k - self.released) * DT > PLAY_S
        if (held_in and waited >= TIME_S) or waited >= STALL_S or long:
            self.over = True
            self.report(k, "time")
