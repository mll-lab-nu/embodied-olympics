"""The scripted team of the single format (levels 1-3), part of the world: it reads the true state and plays through
the high level's skills (skills.lower -> match.do; not logged, as every scripted opponent).

Pitching: after a delay into the pitch clock, a speed and a spot in the zone, aimed with the throw's calibration
(throwing.aim_pitch); level 3 remembers how the batter did against each speed and goes where it did worst.
Batting: at the release the pitch's true flight to the swing's contact plane; it swings at what it judges a strike
(errors in time and height by level), then runs to first base.
Fielding (tactics.py): the fielder with the earliest catch chases it (a ball on the ground: to where it comes to the
middle of the scoop's reach, still and facing it, then the scoop; one in the air: the stick's pocket up to it), the
one nearest first base covers it (waiting off the runner's way until a teammate has the ball); the holder steps on
first if it is near, else turns to the coverer and throws, the coverer's pocket meeting the throw.
"""
from __future__ import annotations

import math

import numpy as np

import ball as BL
import batting
import field as F
import fielding
import poses
import robots as R
import skills
import tactics
import throwing
from core.rng import stream
from world import DT

LEVELS = {   # the pitcher's delay into the clock (s), speeds (those that reach the zone: about 7-11.4 m/s; from 8.5
    #          a batter that sees the release barely starts its swing in time), spread (m) about its spot; the
    #          batter's errors (s, m) and the share of strikes and balls it swings at; the pitcher's memory of the
    #          batter (it pitches the speed the batter did worst against). Level 2 plays as the reference does
    #          (step 4's true-state reference), level 1 weaker, level 3 stronger (faster pitches, a sharper batter)
    1: {"delay": 2.0, "speeds": (7.0,), "spread": 0.20, "dt": 0.04, "dh": 0.06, "swing": (0.6, 0.4), "learn": 0},
    2: {"delay": 1.5, "speeds": (7.0, 8.5), "spread": 0.06, "dt": 0.01, "dh": 0.02, "swing": (0.9, 0.1), "learn": 1},
    3: {"delay": 1.0, "speeds": (8.5, 10.0), "spread": 0.04, "dt": 0.005, "dh": 0.01, "swing": (0.95, 0.05),
        "learn": 1},
}
REPLAN = 10                                     # control steps between fielding plans
AWAY = -0.05                                    # m: the pitcher's spots centred this far to the outside (the batter
                                                # stands close to the plate: a pitch inside hits it)


class Team:
    def __init__(self, match, side: str, level: int):
        self.m, self.side, self.lv = match, side, LEVELS[level]
        self.rng = stream(match.cfg, f"scripted/{side}")
        self.geo = fielding.geometry()
        self.memory = {}                        # speed -> [pitches, batter on base]: the batter's record (the levels that learn)
        self.unit = None

    # ------------------------------------------------------------------ each control step
    def act(self):
        m = self.m
        if m.stage == "over" or m.review:
            return
        if m.n_unit != self.unit:                       # a new pitch: nothing done, sent or under way
            self.unit, self.done, self.sent, self.moves = m.n_unit, set(), {}, {}
            self.busy, self.thrown, self.cover, self.chaser, self.down = {}, False, None, None, {}
            self.approach = None                       # (the chaser's ball point, the way it faces it)
            self.held = None                           # the holder last seen
        if self.side == m.batting():
            self.bat()
        else:
            self.pitch()
            if m.stage == "play" and (m.k - m.play.hit_k) % REPLAN == 0:
                self.field()

    def send(self, cmd):
        """A skill's act through the high level's lowering, once per distinct act and role in this pitch."""
        key = cmd.get("entity", cmd["type"])
        if self.sent.get(key) == cmd:
            return
        low, _ = skills.lower(self.m, self.side, cmd)
        if low["type"] != "noop":
            self.m.do(self.side, low)
            self.sent[key] = cmd

    # ------------------------------------------------------------------ pitching
    def pitch(self):
        m = self.m
        if m.stage != "ready" or "pitch" in self.done or (m.k - m.play.k0) * DT < self.lv["delay"]:
            return
        self.done.add("pitch")
        speeds = self.lv["speeds"]
        if self.lv["learn"] and self.memory:              # where the batter did worst so far
            speed = min(speeds, key=lambda s: (lambda r: r[1] / r[0] if r[0] else 0.5)(self.memory.get(s, [0, 0])))
        else:
            speed = speeds[int(self.rng.integers(len(speeds)))]
        mid = 0.5 * (F.ZONE_LO + F.ZONE_HI)
        target = (float(self.rng.normal(AWAY, self.lv["spread"])), mid + float(self.rng.normal(0.0, self.lv["spread"])))
        team = m.W.team
        el, az, c, _ = throwing.aim_pitch(speed, target, team.pos(R.PITCHER), team.heading(R.PITCHER))
        self.last_speed = speed
        self.send({"type": "pitch", "speed": c["speed"], "elevation": el, "azimuth": math.degrees(az)})

    def learned(self, on_base: bool):
        """The plate appearance's end: the batter's record against the last speed (level 3's memory)."""
        r = self.memory.setdefault(getattr(self, "last_speed", None), [0, 0])
        r[0] += 1
        r[1] += int(on_base)

    # ------------------------------------------------------------------ batting
    def bat(self):
        m, W = self.m, self.m.W
        if m.stage == "pitch" and "swing" not in self.done:
            self.done.add("swing")
            p, v = W.ball_pos(), W.ball_vel()
            hit = BL.fly_to_x(p, v, x_stop=batting.contact(0.5 * (F.ZONE_LO + F.ZONE_HI))["x"])
            if hit is None:
                return
            _, q, _ = hit
            hit = BL.fly_to_x(p, v, x_stop=batting.contact(q[2], q[1])["x"])  # the contact plane where it comes
            if hit is None:
                return
            t, q, _ = hit
            strike = F.in_zone(q[1], q[2], BL.RADIUS)
            if self.rng.random() > self.lv["swing"][0 if strike else 1]:
                return
            self.send({"type": "swing", "t": m.k * DT + t + float(self.rng.normal(0.0, self.lv["dt"])),
                       "height": float(np.clip(q[2] + self.rng.normal(0.0, self.lv["dh"]), 0.3, 0.8)),
                       "y": float(np.clip(q[1] + self.rng.normal(0.0, self.lv["dh"]), -0.4, 0.4))})
        if m.stage == "play" and "run" not in self.done:
            self.done.add("run")
            _, (x, y) = tactics.first_base_spots(self.geo)      # through the bag, past it (5.09(b)(4))
            self.send({"type": "move", "entity": "batter", "x": x, "y": y, "face": -math.pi / 4, "speed": 0.8})

    # ------------------------------------------------------------------ fielding
    def field(self):
        """Every REPLAN steps of a play: the chaser to the ball (the ball on the ground at the middle of its scoop's
        reach: there, still and facing it, the scoop; in the air, the stick's pocket up to it), the coverer waiting
        by first base; the holder turns to the coverer and slings it (skills) or steps on the bag; a throw on its
        way: the coverer's pocket to it."""
        m, W, geo = self.m, self.m.W, self.geo
        pos = {r: tuple(W.team.pos(R_OF[r])) for r in FIELD_ROLES}
        busy = {r for r in FIELD_ROLES if m.k < self.busy.get(r, 0)}       # scooping, throwing
        bag, _ = tactics.first_base_spots(geo)
        holder = W.hands.holder
        if holder is None:
            track = tactics.path(geo, W.ball_pos(), W.ball_vel())
            if self.thrown:                                  # our throw on its way: the coverer's pocket to the
                c = self.cover                               # point of its way nearest its ready pocket
                lo, hi = geo["pocket_stand"]
                (cx, cy), h = pos[c], W.team.heading(R_OF[c])
                fx, fy, fz = poses.READY["pocket"]
                ready = (cx + fx * math.cos(h) - fy * math.sin(h), cy + fx * math.sin(h) + fy * math.cos(h), fz)
                x, y, z = min(((x, y, z) for _, x, y, z, _ in track
                               if lo <= z <= hi and math.dist((x, y), pos[c]) <= geo["reach"]),
                              key=lambda q: math.dist(q, ready), default=ready)
                self.send({"type": "glove", "entity": c, "x": float(x), "y": float(y), "z": float(z)})
                return
            free = {r: pos[r] for r in FIELD_ROLES if r not in busy or r in self.down}
            chaser, plans = tactics.assign(geo, free, track)
            kept = self.chaser in plans and plans[self.chaser] is not None
            if kept and chaser != self.chaser and plans[chaser][0] > plans[self.chaser][0] - SWITCH_S:
                chaser = self.chaser                         # the chaser keeps the ball unless another is much sooner
            if self.chaser in busy or self.chaser in self.down:
                chaser = self.chaser                         # its head down: it waits for the ball
            self.chaser = chaser
            if self.cover is None or self.cover == chaser:
                self.cover = min((r for r in FIELD_ROLES if r != chaser), key=lambda r: math.dist(pos[r], bag))
            self.move(self.cover, tactics.cover_wait(geo), WAIT_FACE)
            if chaser is None or chaser in busy and chaser not in self.down:
                return
            reach = self.scoop_reach(chaser)                 # the ball comes by within its reach: the head down on
            low_track = [(t, x, y) for t, x, y, z, _ in track if z <= geo["radius"] + 0.03]   # its way, kept there
            near = min(low_track, key=lambda q: math.dist(q[1:], reach), default=None)
            moving = math.hypot(*W.team.vel(R_OF[chaser])) > STILL_MPS
            if near is not None and math.dist(near[1:], reach) <= IN_REACH and (
                    chaser in self.down or not moving or np.linalg.norm(W.ball_vel()) > SLOW_BALL):
                _, xc, yc = near
                if chaser not in self.down:
                    self.move(chaser, pos[chaser], W.team.heading(R_OF[chaser]))      # stop where it is
                    self.act_for(chaser, {"type": "scoop", "entity": chaser, "x": float(xc), "y": float(yc)},
                                 geo["scoop_s"])
                    self.down[chaser] = (xc, yc)
                elif math.dist(self.down[chaser], (xc, yc)) > TRACK_TOL:          # the way moved: the head after it
                    self.send({"type": "glove", "entity": chaser, "x": float(xc), "y": float(yc),
                               "z": fielding.SCOOP_Z})
                    self.down[chaser] = (xc, yc)
                return
            self.down.pop(chaser, None)
            if plans.get(chaser) is None:                    # the ball gone by: a chaser again next time
                self.chaser = None
                return
            t, (x, y, z), low = plans[chaser]
            face = None
            if self.approach is not None and math.dist(self.approach[0], (x, y)) < APPROACH_KEEP:
                face = self.approach[1]                      # the same ball's point: the same way in
            elif low:
                v = W.ball_vel()
                face = math.atan2(-v[1], -v[0]) if math.hypot(v[0], v[1]) > 0.3 else None
            sx, sy, face = tactics.spot_for(geo, pos[chaser], (x, y), low, face)
            self.approach = ((x, y), face)
            i = R_OF[chaser]
            still = math.hypot(*W.team.vel(i)[:2]) < STILL_MPS
            facing = abs((face - W.team.heading(i) + math.pi) % (2 * math.pi) - math.pi) < SCOOP_FACE
            if low and math.dist(pos[chaser], (sx, sy)) < ARRIVE and still and facing and t <= geo["scoop_s"] + 0.2:
                reach = self.scoop_reach(chaser)             # the ball's way nearest the scoop's reach
                x, y, _ = min(((x, y, z) for _, x, y, z, _ in track), key=lambda q: math.dist(q[:2], reach))
                self.act_for(chaser, {"type": "scoop", "entity": chaser, "x": float(x), "y": float(y)}, geo["scoop_s"])
                return
            far = math.dist(pos[chaser], (sx, sy)) > NEAR_SPOT     # a far spot moves with the ball: fewer restarts
            self.move(chaser, (sx, sy), face, CHASE_TOL if far else MOVE_TOL)
            if not low and t <= 0.4:
                self.send({"type": "glove", "entity": chaser, "x": float(x), "y": float(y), "z": float(z)})
            return
        role = ROLE_OF[holder[0]]
        if self.held != holder:                              # a new catch froze its arms where they were: its next
            self.held = holder                               # move afresh (the stick up first: skills.move)
            self.moves.pop(role, None)
            self.sent.pop(role, None)
        if self.down.pop(role, None) is not None:            # its scoop has the ball: no longer busy with it
            self.busy.pop(role, None)
            busy.discard(role)
        if role in busy:
            return                                           # throwing
        if m.play.base >= 1:
            self.move(role, pos[role], None)                 # safe at first: stand, the ball held up
            return
        self.thrown = False                                  # caught (or the throw never left): no throw on its way
        if self.cover is None or self.cover == role and math.dist(pos[role], bag) >= RUN_BAG:
            self.cover = min((r for r in FIELD_ROLES if r != role), key=lambda r: math.dist(pos[r], bag))
        if role != self.cover:
            self.move(self.cover, bag, math.atan2(pos[role][1] - bag[1], pos[role][0] - bag[0]))   # on the bag now
        if math.dist(pos[role], bag) < RUN_BAG or role == self.cover:
            if math.dist(pos[role], bag) > ARRIVE:           # runs the ball to the bag; on it, stands still (a move
                self.move(role, bag, None)                   # swings the stick back up: the ball could spill)
            return
        c = pos[self.cover]
        d = math.dist(c, pos[role])                          # the coverer's pocket held out towards the thrower
        to = (c[0] - CATCH_OUT * (c[0] - pos[role][0]) / d, c[1] - CATCH_OUT * (c[1] - pos[role][1]) / d)
        speed = self.sling_speed(pos[role], to)
        heading, i = tactics.sling_heading(geo, pos[role], to, speed), R_OF[role]
        if abs((heading - W.team.heading(i) + math.pi) % (2 * math.pi) - math.pi) > FACE_TOL:
            self.move(role, pos[role], heading, (MOVE_TOL[0], FACE_TOL / 2))   # turned so that its sling heads to the
            return                                                             # coverer first
        if any(math.hypot(*W.team.vel(j)) > STILL_MPS or abs(W.team.turn_rate(j)) > TURN_STILL
               for j in (i, R_OF[self.cover])):
            return                                           # it and the coverer still: the sling as calibrated
        throw = self.throw_for(pos[role], to, W.team.heading(i), speed)
        if throw is None:
            self.move(role, bag, None)                       # no throw there it can make: run the ball over
            return
        sp, el, az = throw
        self.act_for(role, {"type": "throw", "entity": role, "speed": sp, "elevation": el, "azimuth": az}, THROW_S)
        self.send({"type": "glove", "entity": self.cover, "x": to[0], "y": to[1], "z": CATCH_Z})
        self.thrown = True

    def sling_speed(self, frm, to) -> float:
        """The slowest of THROW_SPEEDS that reaches a teammate's pocket at `to` from frm rising at most SLING_EL."""
        return next((s for s in THROW_SPEEDS
                     if tactics.throw_to(self.geo, (*frm, RELEASE_Z), (*to, CATCH_Z), s)[1] <= SLING_EL),
                    THROW_SPEEDS[-1])

    def throw_for(self, frm, to, facing, speed: float) -> tuple | None:
        """The first of THROW_SPEEDS from `speed` on the sling's calibration makes (throwing.choose within
        throwing.TOLERANCE) from a fielder at frm facing `facing` to a teammate's pocket at `to`, aimed from that
        release's point at its speed (a few rounds, within 0.5 m/s), rising at most SLING_EL: (speed, elevation,
        azimuth), or None."""
        T = throwing.TABLES["glove"]
        for speed in [s for s in THROW_SPEEDS if s >= speed]:
            at, sp = (*frm, RELEASE_Z), speed
            for _ in range(3):
                sp, el, az = tactics.throw_to(self.geo, at, (*to, CATCH_Z), sp)
                rel = (az - math.degrees(facing) + 180.0) % 360.0 - 180.0
                c = throwing.choose(sp, el, rel, T)
                at, sp = throwing.release_point(c, frm, facing), float(np.clip(c["speed"], speed - 0.5, speed + 0.5))
            sp, el, az = tactics.throw_to(self.geo, at, (*to, CATCH_Z), sp)
            rel = (az - math.degrees(facing) + 180.0) % 360.0 - 180.0
            miss = (abs(c["speed"] - sp), abs(c["elevation"] - el), abs(c["azimuth"] - rel))
            if el <= SLING_EL and all(x <= tol for x, tol in zip(miss, throwing.TOLERANCE)):
                return sp, el, az
        return None

    def scoop_reach(self, role) -> tuple[float, float]:
        """The middle of the ground a fielder's scoop reaches (geo scoop_reach) where it stands now."""
        i = R_OF[role]
        (x, y), h = self.m.W.team.pos(i), self.m.W.team.heading(i)
        f, s = self.geo["scoop_reach"]
        return x + f * math.cos(h) - s * math.sin(h), y + f * math.sin(h) + s * math.cos(h)

    def act_for(self, role, cmd, seconds: float):
        """A skill that takes `seconds` (a scoop, a throw): sent, the role left alone meanwhile."""
        self.send(cmd)
        self.busy[role] = self.m.k + round(seconds / DT)
        self.moves.pop(role, None)

    def move(self, role, xy, face, tol=None):
        """A move, sent again only if its point or facing changed by tol (m, rad; MOVE_TOL: each move restarts the
        walk)."""
        last, tol = self.moves.get(role), tol or MOVE_TOL
        if last is not None and math.dist(last[0], xy) < tol[0] and (
                face is None and last[1] is None or face is not None and last[1] is not None and
                abs((face - last[1] + math.pi) % (2 * math.pi) - math.pi) < tol[1]):
            return
        self.moves[role] = (tuple(xy), face)
        self.send({"type": "move", "entity": role, "x": float(xy[0]), "y": float(xy[1]), "face": face, "speed": 0.8})


FIELD_ROLES = ("pitcher", "fielder1", "fielder2", "fielder3")
ARRIVE = 0.25                                   # m: a chaser this near its spot is there
IN_REACH = 0.35                                 # m: the ball's way this near the middle of the scoop's reach: in reach
TRACK_TOL = 0.03                                # m: the head on the ground follows the ball's way this closely
MOVE_TOL = (0.2, 0.3)                           # m, rad
CHASE_TOL, NEAR_SPOT = (0.5, 0.6), 1.0          # m, rad; m: a chaser farther than NEAR_SPOT from its spot moves again
                                                # only for a change this large (each move restarts the walk)
FACE_TOL, TURN_STILL = 0.1, 0.1                 # rad, rad/s: facing its sling's heading within this and turning
                                                # slower (and still: STILL_MPS), the holder throws
CATCH_OUT, CATCH_Z = 0.5, 1.2                   # m: the coverer's pocket held out towards the thrower, its height
RUN_BAG = 2.5                                   # m: a holder this near first base runs the ball to it
THROW_SPEEDS = (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0)   # m/s: a throw to first base, the slowest the sling makes
                                                       # (D9: the faster, the more scatter)
RELEASE_Z = 1.7                                 # m: a sling's release height, a first guess (throw_for)
SLING_EL = 30.0                                 # deg: a throw's speed the slowest that rises at most this
THROW_S = 1.6                                   # s: from the throw's send to past its release (standing still, the
                                                # lead to the load, the sling)
SLOW_BALL = 0.3                                 # m/s: a ball this slow is scooped by a chaser standing still only
STILL_MPS = 0.1                                 # m/s: a chaser this slow at its spot, facing the ball within
SCOOP_FACE = 0.4                                # rad, scoops
SWITCH_S = 0.5                                  # s: another fielder takes over the chase only if this much sooner
APPROACH_KEEP = 0.3                             # m: the ball's point moving less, the chaser keeps its way in
WAIT_FACE = math.pi * 3 / 4                     # rad: the waiting coverer faces the infield
R_OF = {"pitcher": R.PITCHER, "fielder1": 2, "fielder2": 3, "fielder3": 4}
ROLE_OF = {v: k for k, v in R_OF.items()}
