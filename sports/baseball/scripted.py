"""The scripted team of the single format (levels 1-3), part of the world: it reads the true state and plays through
the high level's skills (skills.lower -> match.do; not logged, as every scripted opponent). A minimal team for the
5-a-side game (the peer-level opponents are a later step): every role, the simplest plays.

Pitching: after a delay into the pitch timer, a speed and a spot (SPOTS: level 1 the zone's quadrants, level 3 its
edges and corners and, ahead in the count, low and away below it), missed by the level's spread, aimed with the
throw's calibration (throwing.aim_pitch); levels 2 and 3 remember how the batters did against each speed and go where
they did worst half the time.
Catching: once the release's scatter has turned the pitch, the catcher's glove to the pitch's true flight
(catching.py: the point in the air its IK table reaches in the crouch, clear of the platform's swing at the pitch,
nearest its ready pocket; a minimum-jerk move of the waist and the glove arm); judged, it stands up out of its crouch.
Legs: the platform's runner (runner_legs: by level, RUNNER); it stops with one foot ahead, so before a scoop a
staggered fielder squares its stance (skills square: FALCON stands it, then the runner again).
Batting: at the release the pitch's true flight to the swing's contact plane; the batter swings at what it judges a
strike (errors in time and height by level), then runs through first base.
Running: a runner forced by the batter-runner runs to the next base once the batted ball is on the ground (a fly:
it waits; caught, it goes back to its base); the others hold; from level 2 every runner takes the next base while a
fair ball is free beyond the infield.
Fielding (tactics.py): the fielder with the earliest catch chases it (a ball on the ground: to where it comes to the
middle of the scoop's reach, still and facing it, then the scoop: crouched, the glove down; one in the air: the
glove's pocket up to it; the catcher only near the plate), the one nearest first base covers it (waiting off the
runner's way, on the bag once a teammate is about to field it); the holder stands up if crouched, steps on first if it
is near, else turns and throws to the bag, the coverer's glove meeting the throw there; once the batter-runner is on
first (or out) the holder brings the ball into the infield (time).
"""
from __future__ import annotations

import math

import numpy as np

import ball as BL
import batting
import catching
import field as F
import fielding
import hands
import poses
import robots as R
import rules
import skills
import tactics
import throwing
from core.rng import stream
from match import LINEUP, POS_ROBOT
from world import DT

AWAY = -0.12                                    # m: the pitcher's spots centred this far to the outside (the batter
                                                # stands close to the plate: with D9's scatter a pitch aimed inside hit
                                                # it in 8-22 % of the plate appearances; from 6.5 m -0.08 hit it 5 %
                                                # of the pitches)
MID = 0.5 * (F.ZONE_LO + F.ZONE_HI)
OUT_EDGE = -F.ZONE_HALF + 0.05                 # m: the zone's outer side a pitcher works (none inside: AWAY)
LOW, HIGH = F.ZONE_LO + 0.06, F.ZONE_HI - 0.06
SPOTS = {    # the pitcher's spots at the zone's plane (y, z)
    "middle": ((AWAY, MID),),
    "quadrants": tuple((y, z) for y in (AWAY - 0.07, AWAY + 0.07) for z in (MID - 0.08, MID + 0.08)),
    "edges": tuple((y, z) for y in (OUT_EDGE, AWAY) for z in (LOW, MID, HIGH) if (y, z) != (AWAY, MID)),
}
CHASE = (OUT_EDGE, F.ZONE_LO - 0.10)            # low and away below the zone: ahead in the count, a pitch to chase
LEARNT = 0.5                                    # the share of pitches at the speed the batters did worst against
LEVELS = {   # the pitcher's delay into the clock (s), speeds (from the 6.5 m rubber: 8-10.5 m/s, about Little League's
    #          flight time at the fastest), spots (SPOTS), the share of chase pitches when ahead (CHASE), spread (m)
    #          about its spot; the batter's errors (s, m) and the share of strikes and balls it swings at; the
    #          pitcher's memory of the batters (learn); runners taking the next base on a free ball (extra)
    1: {"delay": 2.0, "speeds": (8.0, 9.0), "spots": "quadrants", "chase": 0.0, "spread": 0.08, "dt": 0.04, "dh": 0.06,
        "swing": (0.6, 0.4), "learn": 0, "extra": False},
    2: {"delay": 1.5, "speeds": (8.0, 9.5), "spots": "quadrants", "chase": 0.0, "spread": 0.06, "dt": 0.005,
        "dh": 0.01, "swing": (0.95, 0.1), "learn": 1, "extra": True},
    3: {"delay": 1.0, "speeds": (8.5, 9.5, 10.5), "spots": "edges", "chase": 0.5, "spread": 0.04, "dt": 0.003,
        "dh": 0.006, "swing": (0.95, 0.05), "learn": 1, "extra": True},
}
RUNNER_POLICY = "runner.runner"                 # the scripted team's running policy: the module with Runner and install
                                                # (runner/runner.py: v1, beach volleyball's; v2 replaces it here, its
                                                # caps below re-measured)
RUNNER = {1: (1.0, 0.5, 1.0), 2: (1.5, 0.7, 1.5), 3: (2.0, 0.9, 2.0), 4: (2.5, 1.0, 2.3)}
# the legs by level (the user's decision 2026-10-22): the platform's runner (runner/runner.py, beach volleyball's) at
# these caps, forward and sideways (m/s), turning (rad/s); level 4 for the strongest level (BOSS) to come
RUNNER_ACCEL = (6.0, 6.0, 12.0)                 # the runner's command rate limit (vx, vy, wz per s: the runner study's)
RUNNER_LAG = (0.3, 0.3, 0.2)                    # s: the navigator's model of it (navigate.py: speeding up, slowing
                                                # down, sideways; the runner study's, _local/bbfeas/runner)
REPLAN = 10                                     # control steps between fielding plans
FIELD_ROLES = ("pitcher", "first", "short", "centre", "catcher")
R_OF = POS_ROBOT
ROLE_OF = R.POSITIONS


def runner_legs(level: int) -> tuple:
    """The scripted team's legs at `level` for g1team.Players.set_control: (key, install, walking): install(arb) puts
    the platform's runner on the arbiter's legs with the level's caps (backwards at most 1.5 m/s), walking its limits
    for the navigator."""
    f, side, turn = RUNNER[level]
    cap = (f, min(f, 1.5), side, turn)
    walking = {"vx_max_m_s": f, "vy_max_m_s": side, "wz_max_rad_s": turn, "accel_m_s2": 4.0, "vy_gain": 0.93,
               "min_speed_m_s": 0.3, "min_turn_rad_s": min(0.9, turn), "heading_gain_1_s": 3.0, "lag": RUNNER_LAG}

    def install(arb):
        import importlib
        mod = importlib.import_module(RUNNER_POLICY)
        mod.install(arb, mod.Runner(), cap=cap, accel=RUNNER_ACCEL)
    return f"{RUNNER_POLICY}-L{level}", install, walking


def warm():
    """What the scripted team's first acts would compute at the world's step, done before the match: its pitcher's
    releases' crossings at its settled place (throwing.crossings_at), the throw tables' stacks (throwing.stacked), the
    catcher's planner and data (catching.planner, catching.data)."""
    if "pitcher/plain" in R.SETTLED and throwing.TABLES["hand"]:
        x, y, h = R.settled_pose("pitcher/plain", *F.MOUND)
        throwing.crossings_at((x, y), h)
    for T in throwing.TABLES.values():
        if T:
            throwing.stacked(T)
    catching.planner()
    catching.data()


class Team:
    def __init__(self, match, side: str, level: int):
        self.m, self.side, self.lv, self.level = match, side, LEVELS[level], level
        self.legs = runner_legs(level)          # its robots' legs (match.hand_over)
        self.rng = stream(match.cfg, f"scripted/{side}")
        self.geo = fielding.geometry()
        self.memory = {}                        # speed -> [pitches, batter on base]: the batters' record
        self.unit = None
        self.pa = None                          # (inning, top, plate appearances) of the batter last pitched to
        warm()

    # ------------------------------------------------------------------ each control step
    def act(self):
        m = self.m
        if m.stage == "over" or m.review:
            return
        if m.n_unit != self.unit:                       # a new pitch: nothing done, sent or under way
            self.unit, self.done, self.sent, self.moves = m.n_unit, set(), {}, {}
            self.busy, self.thrown, self.cover, self.chaser, self.down = {}, False, None, None, {}
            self.approach = None                       # (the chaser's ball point, the way it faces it, head-on)
            self.held = None                           # the holder last seen
            self.to_bag = False                        # the coverer on the bag (a teammate about to field it)
            self.moved = {}                            # role -> the control step of its last move sent
            self.racing = False                        # the holder walks the ball to the bag (it is there first)
            self.targets = {}                          # runner -> the base it runs to
        if self.side == m.batting():
            self.bat()
            if m.stage == "play" and m.k % REPLAN == 0:
                self.run()
        else:
            self.pitch()
            self.catch()
            if m.stage == "play" and (m.k - m.ump.released) % REPLAN == 0:
                self.catcher_up()
                self.field(None if m.ump.batted else ("catcher",))   # a pitch not held: the catcher gets it

    def send(self, cmd):
        """A skill's act through the high level's lowering, once per distinct act and role in this pitch (a glove
        re-aimed only when its point moved GLOVE_TOL: re-aimed every plan, it jerked its robot over)."""
        key = cmd.get("entity", cmd["type"])
        old = self.sent.get(key)
        if old == cmd or cmd["type"] == "glove" == (old or {}).get("type") and \
                math.dist((old["x"], old["y"], old["z"]), (cmd["x"], cmd["y"], cmd["z"])) < GLOVE_TOL:
            return
        low, _ = skills.lower(self.m, self.side, cmd)
        if low["type"] != "noop":
            self.m.do(self.side, low)
            self.sent[key] = cmd

    # ------------------------------------------------------------------ pitching and catching
    def pitch(self):
        m = self.m
        if m.stage != "ready" or "pitch" in self.done or (m.k - m.ump.k0) * DT < self.lv["delay"]:
            return
        self.done.add("pitch")
        g = m.game
        pa = (g.inning, g.top, g.pa[g.batting()])
        if self.pa is not None and pa != self.pa:          # the last plate appearance ended: its record
            self.learned(any(d["kind"] == "batter_runner" or d["kind"] == "award" and d["who"] == self.pa_batter
                             for d in g.log[self.pa_log:]))
        self.pa, self.pa_batter, self.pa_log = pa, g.next_batter(), len(g.log)
        speeds = self.lv["speeds"]
        if self.lv["learn"] and self.memory and self.rng.random() < LEARNT:     # where the batters did worst so far
            speed = min(speeds, key=lambda s: (lambda r: r[1] / r[0] if r[0] else 0.5)(self.memory.get(s, [0, 0])))
        else:
            speed = speeds[int(self.rng.integers(len(speeds)))]
        spots = SPOTS[self.lv["spots"]]
        balls, strikes, _ = g.count()
        ahead = strikes > balls and self.rng.random() < self.lv["chase"]
        y, z = CHASE if ahead else spots[int(self.rng.integers(len(spots)))]
        target = (float(self.rng.normal(y, self.lv["spread"])), float(self.rng.normal(z, self.lv["spread"])))
        team = m.W.team
        el, az, c, _ = throwing.aim_pitch(speed, target, team.pos(R.PITCHER), team.heading(R.PITCHER))
        self.last_speed = speed
        self.send({"type": "pitch", "speed": c["speed"], "elevation": el, "azimuth": math.degrees(az)})

    def learned(self, on_base: bool):
        """A plate appearance's end: the batter's record against the last speed (the levels that learn)."""
        r = self.memory.setdefault(getattr(self, "last_speed", None), [0, 0])
        r[0] += 1
        r[1] += int(on_base)

    def catch(self):
        """The catcher's catch of the pitch on its way (once its scatter has turned it: catching.catch, the feasibility
        study's planner), the catcher busy with it until CATCHER_WAIT past the catch's time; once its glove holds the
        ball (still in its crouch), or that time is past without it, its arm brought in (catching.bring_in), busy until
        that has run."""
        m, W = self.m, self.m.W
        holder = W.hands.holder
        if "catch" in self.done and not {"in", "rise", "up"} & self.done and \
                (holder == (R.CATCHER, "glove") or m.k >= self.busy.get("catcher", 0)):   # caught, or gone by: the arm
            self.done.add("in")                                                         # in (left out, it tipped over)
            cmd = catching.bring_in(W)
            if "rejected" not in m.do(self.side, {**cmd, "entity": "catcher"}):
                self.busy["catcher"] = m.k + len(cmd["q"])
            return
        if m.stage != "pitch" or "catch" in self.done or holder is not None or \
                (m.k - m.ump.released) * DT <= hands.CLEAR_S:
            return
        self.done.add("catch")
        cmd, info = catching.catch(W)
        if cmd is not None and "rejected" not in m.do(self.side, {**cmd, "entity": "catcher"}):
            self.busy["catcher"] = m.k + math.ceil((info["t"] + CATCHER_WAIT) / DT)   # (none: it waits)

    # ------------------------------------------------------------------ batting and running
    def bat(self):
        m, W = self.m, self.m.W
        b = m.game.batter
        if b is None or m.stage != "pitch" or "swing" in self.done or (m.k - m.ump.released) * DT <= hands.CLEAR_S:
            return
        self.done.add("swing")                                           # (the release's scatter turned the ball)
        p, v, w = W.ball_pos(), W.ball_vel(), W.ball_spin()               # its spin's lift too (without it the
        hit = BL.fly_to_x(p, v, w, x_stop=batting.contact(0.5 * (F.ZONE_LO + F.ZONE_HI))["x"])   # swings missed)
        if hit is None:
            return
        _, q, _ = hit
        hit = BL.fly_to_x(p, v, w, x_stop=batting.contact(q[2], q[1])["x"])   # the contact plane where it comes
        if hit is None:
            return
        t, q, _ = hit
        strike = F.in_zone(q[1], q[2], BL.RADIUS)
        if self.rng.random() > self.lv["swing"][0 if strike else 1]:
            return
        self.send({"type": "swing", "t": m.k * DT + t + float(self.rng.normal(0.0, self.lv["dt"])),
                   "height": float(np.clip(q[2] + self.rng.normal(0.0, self.lv["dh"]), 0.3, 0.8)),
                   "y": float(np.clip(q[1] + self.rng.normal(0.0, self.lv["dh"]), -0.4, 0.4))})

    def run(self):
        """Every REPLAN steps of a play: each runner to the base it runs to (module docstring)."""
        m, W, g = self.m, self.m.W, self.m.game
        if g.phase != rules.LIVE:
            return
        state = g.play.get("batted")
        p = W.ball_pos()
        free_deep = state == "fair" and W.hands.holder is None and not F.infield(p[0], p[1], margin=3.0)
        for r in g.runners():
            rid, base, start = r["rid"], r["base"], r["start"]
            if base >= rules.HOME or rid not in m.slots:
                continue
            ent = LINEUP[rid]
            if W.fallen(m.slots[rid]):                       # down: its move sent afresh once it is stood up
                self.moves.pop(ent, None)
                self.sent.pop(ent, None)
                continue
            if start == 0 and base == 0:                     # the batter-runner: through first
                _, (x, y) = tactics.first_base_spots(self.geo)
                self.move(ent, (x, y), -math.pi / 4)
                continue
            target = self.targets.get(rid, base)          # hold the base it last touched (back to it if off)
            if r["must_retouch"] or state == "caught":
                target = start                               # a caught fly: back to tag up
            elif r["forced"] and (state == "fair" or state == "air" and m.ump.touched or g.play.get("k_run")):
                target = max(target, start + 1)              # forced: on once the batted ball is on the ground
            elif self.lv["extra"] and free_deep and base == target and r["on_base"]:
                target = min(rules.HOME, base + 1)
            self.targets[rid] = target
            if base == target and r["on_base"]:
                continue
            self.move(ent, F.base_xy(target), facing_next(target) if target < rules.HOME else None)

    # ------------------------------------------------------------------ fielding
    def field(self, only=None):
        """Every REPLAN steps of a play (only: these fielders; a loose pitch: the catcher): the chaser to the ball (the
        ball on the ground at the middle of its scoop's reach: there, still and facing it, the scoop; in the air, the
        glove's pocket up to it), the coverer waiting by first base; the holder stands up if crouched, turns to the coverer and throws it (skills) or steps on the
        bag; a throw on its way: the coverer's glove to it; the batter-runner on first or out: the ball into the
        infield."""
        m, W, geo = self.m, self.m.W, self.geo
        pos = {r: tuple(W.team.pos(R_OF[r])) for r in FIELD_ROLES}
        busy = {r for r in FIELD_ROLES if m.k < self.busy.get(r, 0)}       # scooping, throwing
        bag, _ = tactics.first_base_spots(geo)
        holder = W.hands.holder
        fallen = {r for r in FIELD_ROLES if W.fallen(R_OF[r])}
        br = self.batter_runner()                            # the batter-runner short of first: (rid, slot) or None
        for r in fallen:                                     # its commands lost: sent afresh once it is stood up
            for d in (self.moves, self.sent, self.busy, self.down):
                d.pop(r, None)
        if holder is None:
            if self.thrown:                                  # our throw on its way: the coverer's glove to it
                self.send(meet(geo, W, self.cover))
                return
            track = tactics.path(geo, W.ball_pos(), W.ball_vel())
            near_plate = math.hypot(*track[-1][1:3]) < CATCHER_FIELDS if track else False
            free = {r: pos[r] for r in (only or FIELD_ROLES) if r not in fallen and (r not in busy or r in self.down)
                    and (r != "catcher" or near_plate or only)}
            chaser, plans = tactics.assign(geo, free, track)
            kept = self.chaser in plans and plans[self.chaser] is not None
            if kept and chaser != self.chaser and plans[chaser][0] > plans[self.chaser][0] - SWITCH_S:
                chaser = self.chaser                         # the chaser keeps the ball unless another is much sooner
            if self.chaser in busy or self.chaser in self.down:
                chaser = self.chaser                         # its head down: it waits for the ball
            self.chaser = chaser
            if (self.cover is None or self.cover == chaser or self.cover in fallen) and only is None:
                self.cover = min((r for r in FIELD_ROLES if r not in (chaser, "catcher") and r not in fallen),
                                 key=lambda r: math.dist(pos[r], bag), default=None)
            if self.cover is not None and self.to_bag and chaser is not None and not self.first_taken(bag):
                self.move(self.cover, bag, math.atan2(pos[chaser][1] - bag[1], pos[chaser][0] - bag[0]))
            elif self.cover is not None:
                self.move(self.cover, tactics.cover_wait(geo), WAIT_FACE)
            if chaser is None or chaser in busy and chaser not in self.down:
                return
            reach = self.scoop_reach(chaser)                 # the ball comes by within its reach: the head down on
            low_track = [(t, x, y) for t, x, y, z, _ in track if z <= geo["radius"] + 0.03]   # its way, kept there
            near = min(low_track, key=lambda q: math.dist(q[1:], reach), default=None)
            speed = math.hypot(*W.team.vel(R_OF[chaser]))
            moving = speed > STILL_MPS or abs(W.team.turn_rate(R_OF[chaser])) > TURN_STILL   # (a turn going on turns
                                                                                           # its scoop away)
            crouched = self.crouched(chaser)
            in_time = near is not None and (near[0] >= (fielding.SCOOP_S if crouched else geo["scoop_s"]) or
                                            math.dist(low_track[-1][1:], reach) <= IN_REACH)   # or it stops there
            on_runner = W.team.walker_on[R_OF[chaser]] is not None      # the runner's legs: still and square to
            if near is not None and math.dist(near[1:], reach) <= IN_REACH and (chaser in self.down or in_time) and (
                    chaser in self.down or not moving or not on_runner and np.linalg.norm(W.ball_vel()) > SLOW_BALL
                    and speed < SCOOP_V):                                            # crouch (moving, it fell)
                if chaser not in self.down and self.stagger(chaser):
                    if near[0] >= geo["scoop_s"] + SQUARE_S:
                        self.act_for(chaser, {"type": "square", "entity": chaser}, SQUARE_S)   # square, then scoop
                    return                                                   # staggered without the time: no crouch
                _, xc, yc = near
                if chaser not in self.down:
                    self.move(chaser, pos[chaser], W.team.heading(R_OF[chaser]))      # stop where it is
                    self.to_bag = True
                    self.act_for(chaser, {"type": "scoop", "entity": chaser, "x": float(xc), "y": float(yc)},
                                 geo["scoop_s"])
                    self.down[chaser] = (xc, yc)
                elif math.dist(self.down[chaser], (xc, yc)) > TRACK_TOL:          # the way moved: the glove after it
                    self.send({"type": "scoop", "entity": chaser, "x": float(xc), "y": float(yc)})
                    self.down[chaser] = (xc, yc)
                return
            if chaser in self.down and m.k < self.busy.get(chaser, 0):
                return                                       # its scoop under way (it moves the reach): left to finish
            self.down.pop(chaser, None)
            if plans.get(chaser) is None:                    # the ball gone by: a chaser again next time
                self.chaser = None
                return
            t, (x, y, z), low = plans[chaser]
            face, head_on, v = None, False, W.ball_vel()
            rolling = math.hypot(v[0], v[1]) > SLOW_BALL
            if self.approach is not None and math.dist(self.approach[0], (x, y)) < APPROACH_KEEP and (
                    rolling or not self.approach[2]):
                face, head_on = self.approach[1:]            # the same ball's point: the same way in (a head-on
                                                             # one only while it rolls)
            elif low and rolling and v[0] * (pos[chaser][0] - x) + v[1] * (pos[chaser][1] - y) > 0:
                face, head_on = math.atan2(-v[1], -v[0]), True   # rolling its way: met head-on, into the glove
            sx, sy, face = tactics.spot_for(geo, pos[chaser], (x, y), low, face)
            self.approach = ((x, y), face, head_on)
            i = R_OF[chaser]
            still = math.hypot(*W.team.vel(i)[:2]) < STILL_MPS and abs(W.team.turn_rate(i)) < TURN_STILL
            facing = abs((face - W.team.heading(i) + math.pi) % (2 * math.pi) - math.pi) < SCOOP_FACE
            reach = self.scoop_reach(chaser)                 # the ball's way nearest the scoop's reach
            xr, yr = min(((q[1], q[2]) for q in track), key=lambda q: math.dist(q, reach))
            if low and math.dist(pos[chaser], (sx, sy)) < ARRIVE and still and facing and \
                    t > geo["scoop_s"] + SQUARE_S and self.stagger(chaser):
                self.act_for(chaser, {"type": "square", "entity": chaser}, SQUARE_S)   # its feet squared first
                return
            if low and math.dist(pos[chaser], (sx, sy)) < ARRIVE and still and facing and t <= geo["scoop_s"] + 0.2 \
                    and math.dist((xr, yr), reach) <= IN_REACH and not self.stagger(chaser):
                self.to_bag = True
                self.act_for(chaser, {"type": "scoop", "entity": chaser, "x": float(xr), "y": float(yr)},
                             geo["scoop_s"])
                return
            if self.low(chaser, lambda z: z < LOW_Z) and (
                    math.dist(pos[chaser], (sx, sy)) > FINE_TOL[0] or not facing):
                self.act_for(chaser, {"type": "stand", "entity": chaser}, STAND_BUSY)   # up before it walks
                return
            far = math.dist(pos[chaser], (sx, sy)) > NEAR_SPOT     # a far spot moves with the ball: fewer restarts
            self.move(chaser, (sx, sy), face, CHASE_TOL if far else FINE_TOL if low else MOVE_TOL, hold_face=True)
            if not low and t <= 0.4:
                self.to_bag = True
                self.send(glove(chaser, (x, y, z), -W.ball_vel()))
            return
        role = ROLE_OF[holder[0]]
        if self.held != holder:                              # a new catch froze its arms where they were: its next
            self.held = holder                               # move afresh
            self.moves.pop(role, None)
            self.sent.pop(role, None)
        if self.down.pop(role, None) is not None:            # its scoop has the ball: no longer busy with it
            self.busy.pop(role, None)
            busy.discard(role)
        if role in busy:
            return                                           # scooping, standing up, throwing
        if self.crouched(role):
            self.act_for(role, {"type": "stand", "entity": role}, STAND_BUSY)   # up first, the ball held
            return
        if br is None:                                       # no force at first: the ball into the infield
            if not F.infield(*pos[role]) and not F.near_home(*pos[role]):
                self.move(role, (F.PITCH, 0.0), None)
            else:
                self.move(role, pos[role], None)
            return
        self.thrown = False                                  # caught (or the throw never left): no throw on its way
        runner = W.team.pos(br[1])
        if self.racing or math.dist(pos[role], bag) + RACE_M < math.dist(runner, bag):
            self.racing = True                               # there before the batter-runner: it walks the ball over
            if self.cover not in (None, role):
                self.move(self.cover, tactics.cover_wait(geo), WAIT_FACE)        # off the bag
            if math.dist(pos[role], bag) > ARRIVE:
                self.move(role, bag, None)
            return
        if self.cover is None or self.cover in fallen or self.cover == role and math.dist(pos[role], bag) >= RUN_BAG:
            self.cover = min((r for r in FIELD_ROLES if r not in (role, "catcher") and r not in fallen),
                             key=lambda r: math.dist(pos[r], bag), default=role)    # none up: it runs it over
        if role != self.cover and self.first_taken(bag):
            self.move(self.cover, tactics.cover_wait(geo), WAIT_FACE)   # the runner still on the bag: beside it
        elif role != self.cover:
            self.move(self.cover, bag, math.atan2(pos[role][1] - bag[1], pos[role][0] - bag[0]))   # on the bag now
        if math.dist(pos[role], bag) < RUN_BAG or role == self.cover:
            if math.dist(pos[role], bag) > ARRIVE:           # runs the ball to the bag; on it, stands still
                self.move(role, bag, None)
            return
        (to, speed, heading), i = self.bag_throw(pos[role]), R_OF[role]
        throw = self.throw_for(pos[role], to, W.team.heading(i), speed)   # across its body as it faces, if it can
        if throw is None and math.dist(to, pos[role]) > THROW_REACH:
            self.move(role, bag, None)                       # too far for a throw: it runs the ball towards the bag
            return
        if throw is None and abs((heading - W.team.heading(i) + math.pi) % (2 * math.pi) - math.pi) > FACE_TOL:
            self.move(role, pos[role], heading, (TURN_POS_TOL, FACE_TOL / 2), hold_face=True)   # turned towards the
            return                                                                              # bag in place
        if throw is None:
            self.move(role, bag, None)                       # no throw there it can make: run the ball over
            return
        if math.hypot(*W.team.vel(i)) > THROW_STILL[0] or abs(W.team.turn_rate(i)) > THROW_STILL[1] or \
                (m.k - self.moved.get(role, -10 ** 9)) * DT < SETTLE_S:
            if self.moves.get(role) is not None and self.moves[role][1] is None:
                self.move(role, pos[role], W.team.heading(i))   # walking the ball in: within reach, it stops
            return                                           # about still (its turn done) for the throw
        if math.dist(pos[self.cover], bag) > ARRIVE or math.hypot(*W.team.vel(R_OF[self.cover])) > STILL_MPS:
            return                                           # the coverer set on the bag first (gloving a throw
                                                             # as it walked, it fell)
        sp, el, az = throw
        d = math.dist(to, pos[role])
        self.act_for(role, {"type": "throw", "entity": role, "speed": sp, "elevation": el, "azimuth": az}, THROW_S)
        self.send(glove(self.cover, (*to, CATCH_Z), (pos[role][0] - to[0], pos[role][1] - to[1], OPEN_UP * d)))
        self.thrown = True

    def stagger(self, role) -> bool:
        """Is role's stance staggered (the runner's stop: a foot more than STAGGER_M ahead of the other) with its legs on
        the runner? The platform's crouch from there falls about half the time: the scoop squares it first (FALCON)."""
        i = R_OF[role]
        team = self.m.W.team
        return team.walker_on[i] == "run" and team.arbs[i].owner["legs"] == "walk" and \
            abs(team.staggered(i)) > STAGGER_M

    def first_taken(self, bag) -> bool:
        """Is a runner of the other side still at first base, or the batter-runner about to reach it with no throw
        on its way (the coverer on the bag would run into it: obstruction)?"""
        m = self.m
        starts = {r["rid"]: r["start"] for r in m.game.runners()}
        for rid, s in m.slots.items():
            d = math.dist(m.W.team.pos(s), bag)
            if starts.get(rid, 0) >= 1 and d < FIRST_TAKEN or starts.get(rid) == 0 and d < RUNNER_CLOSE and \
                    not self.thrown:
                return True
        return False

    def crouched(self, role) -> bool:
        """Crouched by a plan (a scoop's crouch: stood up by a plan; the catcher's squat on the walking policy's height
        command is not: a plan from it threw it over)."""
        return self.low(role, fielding.crouched)

    def low(self, role, below) -> bool:
        """Is role's pelvis low by `below` (pelvis z -> bool), its legs not on the walking policy (a squat)?"""
        i = R_OF[role]
        W = self.m.W
        return below(float(W.data.qpos[W.team.rigs[i].fqadr + 2])) and W.team.arbs[i].owner["legs"] != "walk"

    def catcher_up(self):
        """Once the pitch is judged and the catcher is done with it (busy: its catch's time past, or the ball brought
        in), the catcher stands up out of its crouch: its legs to the platform's crouch first (catching.to_crouch: the
        platform's stand from the catcher's deeper crouch fell forwards), then the platform's stand (fielding.stand: its
        legs eased to the walker's stance, then released to it); busy meanwhile: no walk before it stands (from the
        crouch it falls)."""
        m = self.m
        if "up" in self.done or m.k < self.busy.get("catcher", 0) or m.W.fallen(R.CATCHER):
            return
        if "rise" in self.done or not self.low("catcher", lambda z: z < LOW_Z):
            self.done.add("up")
            if "rise" in self.done:
                self.act_for("catcher", {"type": "stand", "entity": "catcher"}, STAND_BUSY)
            return
        self.done.add("rise")
        cmd = catching.to_crouch(m.W)
        if "rejected" not in m.do(self.side, {**cmd, "entity": "catcher"}):
            self.busy["catcher"] = m.k + len(cmd["q"])

    def batter_runner(self):
        """The batter-runner still short of first base: (its lineup id, its slot), or None."""
        m = self.m
        r = next((r for r in m.game.runners() if r["start"] == 0 and r["base"] == 0), None)
        if r is None or r["rid"] not in m.slots:
            return None
        return r["rid"], m.slots[r["rid"]]

    def bag_throw(self, frm) -> tuple:
        """A throw to first from frm: the coverer's glove on the bag held out towards frm, the speed (throw_speed) and
        the facing it throws from (tactics.throw_heading)."""
        bag, _ = tactics.first_base_spots(self.geo)
        d = max(1e-6, math.dist(bag, frm))
        to = (bag[0] - CATCH_OUT * (bag[0] - frm[0]) / d, bag[1] - CATCH_OUT * (bag[1] - frm[1]) / d)
        speed = self.throw_speed(frm, to)
        return to, speed, tactics.throw_heading(self.geo, frm, to, speed)

    def throw_speed(self, frm, to) -> float:
        """The slowest of THROW_SPEEDS that reaches a teammate's glove at `to` from frm rising at most THROW_EL."""
        return next((s for s in THROW_SPEEDS
                     if tactics.throw_to(self.geo, (*frm, RELEASE_Z), (*to, CATCH_Z), s)[1] <= THROW_EL),
                    THROW_SPEEDS[-1])

    def throw_for(self, frm, to, facing, speed: float) -> tuple | None:
        """The first of THROW_SPEEDS from `speed` on the throw's calibration makes (throwing.choose within
        throwing.TOLERANCE) from a fielder at frm facing `facing` to a teammate's glove at `to`, aimed from that
        release's point at its speed with its spin (aim_throw; a few rounds, within 0.5 m/s), rising at most
        THROW_EL: (speed, elevation, azimuth), or None."""
        T = throwing.TABLES["fielder"]
        for speed in [s for s in THROW_SPEEDS if s >= speed]:
            sp, el, az = tactics.throw_to(self.geo, (*frm, RELEASE_Z), (*to, CATCH_Z), speed)
            for _ in range(3):
                rel = (az - math.degrees(facing) + 180.0) % 360.0 - 180.0
                c = throwing.choose(sp, el, rel, T)
                at, sp = throwing.release_point(c, frm, facing), float(np.clip(c["speed"], speed - 0.5, speed + 0.5))
                el, az = aim_throw(at, (*to, CATCH_Z), sp, c["spin"], facing)
            rel = (az - math.degrees(facing) + 180.0) % 360.0 - 180.0
            miss = (abs(c["speed"] - sp), abs(c["elevation"] - el), abs(c["azimuth"] - rel))
            if el <= THROW_EL and all(x <= tol for x, tol in zip(miss, throwing.TOLERANCE)):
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

    def move(self, role, xy, face, tol=None, hold_face=False):
        """A move, sent again only if its point or facing changed by tol (m, rad; MOVE_TOL: each move restarts the
        walk); hold_face: facing `face` all the way (a chaser comes in facing the ball, turning as it walks: no turn on
        the spot, which the walk's last metre, kept on its heading, otherwise leaves for there)."""
        last, tol = self.moves.get(role), tol or MOVE_TOL
        if last is not None and math.dist(last[0], xy) < tol[0] and (
                face is None and last[1] is None or face is not None and last[1] is not None and
                abs((face - last[1] + math.pi) % (2 * math.pi) - math.pi) < tol[1]):
            return
        self.moves[role], self.moved[role] = (tuple(xy), face), self.m.k
        self.send({"type": "move", "entity": role, "x": float(xy[0]), "y": float(xy[1]), "face": face,
                   "speed": RUNNER[self.level][0],
                   "hold_face": hold_face and face is not None})


def facing_next(b: int) -> float:
    (x0, y0), (x1, y1) = F.base_xy(b), F.base_xy(b + 1)
    return math.atan2(y1 - y0, x1 - x0)


def glove(role, xyz, face) -> dict:
    """The glove act: role's pocket to xyz, its opening facing along `face` (left to the skill if it is about 0)."""
    cmd = {"type": "glove", "entity": role, "x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}
    n = float(np.linalg.norm(face))
    return cmd if n < 1e-3 else {**cmd, "face": [round(float(x) / n, 4) for x in face]}


def aim_throw(at, to, speed: float, spin, facing: float) -> tuple[float, float]:
    """(elevation, azimuth) deg of a throw released at `at` (world) at `speed` with its release's spin (rad/s in the
    thrower's frame: forward, left, up; a fielder's side-arm throw's lift drops it half a metre over 6 m) passing `to`:
    its flight (ball.track: drag and lift) bisected on the elevation, then its azimuth turned by the miss across, twice
    more."""
    c, s = math.cos(facing), math.sin(facing)
    w = (c * spin[0] - s * spin[1], s * spin[0] + c * spin[1], spin[2])
    at, to = np.asarray(at, float), np.asarray(to, float)
    dist, az = math.hypot(*(to[:2] - at[:2])), math.atan2(to[1] - at[1], to[0] - at[0])
    goal = math.atan2(to[1] - at[1], to[0] - at[0])
    for _ in range(3):
        lo, hi, p = -15.0, 45.0, None
        for _ in range(16):
            el = 0.5 * (lo + hi)
            e = math.radians(el)
            v = speed * np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
            P = BL.track(at, v, w, x_end=-1e9)[:, 1:]
            far = np.hypot(P[:, 0] - at[0], P[:, 1] - at[1]) >= dist
            p = P[int(np.argmax(far))] if far.any() else None
            lo, hi = (el, hi) if p is None or p[2] < to[2] else (lo, el)
        if p is None:
            break
        az += goal - math.atan2(p[1] - at[1], p[0] - at[0])      # the curve's miss across, turned away
    return el, math.degrees(az)


def meet(geo, W, role, low: float | None = None, x_max: float | None = None) -> dict | None:
    """The glove act meeting a ball in the air (a throw, a pitch): role's pocket to the point of its flight (ball.track,
    with its spin: the throw's lift moves it by a pocket's size) within its standing reach (down to `low` if given)
    nearest its ready pocket, open against the ball; with x_max (the catcher: behind the swing) only points with x
    up to it, and None if there is none."""
    lo, hi = geo["pocket_stand"]
    lo = lo if low is None else low
    i = R_OF[role]
    (cx, cy), h = W.team.pos(i), W.team.heading(i)
    fx, fy, fz = poses.READY["pocket"]
    ready = (cx + fx * math.cos(h) - fy * math.sin(h), cy + fx * math.sin(h) + fy * math.cos(h), fz)
    pts = [(x, y, z) for _, x, y, z in BL.track(W.ball_pos(), W.ball_vel(), W.ball_spin(), x_end=-5.0)
           if lo <= z <= hi and math.dist((x, y), (cx, cy)) <= geo["reach"] and (x_max is None or x <= x_max)]
    if not pts and x_max is not None:
        return None
    x, y, z = min(pts, key=lambda q: math.dist(q, ready), default=ready)
    return glove(role, (x, y, z), -W.ball_vel())


ARRIVE = 0.25                                   # m: a chaser this near its spot is there
IN_REACH = 0.10                                 # m: the ball's way this near the middle of the scoop's reach: in reach
                                                # (skill_api scoop: the glove takes a ball 0.25-0.5 m in front and
                                                # 0.22-0.36 m left of the pelvis; at 0.35 most scoops missed)
TRACK_TOL = 0.03                                # m: the head on the ground follows the ball's way this closely
MOVE_TOL = (0.2, 0.3)                           # m, rad
FINE_TOL = (0.05, 0.1)                          # m, rad: a chaser near its spot for a ball on the ground (the ball
                                                # into the scoop's reach) moves again for this much
CHASE_TOL, NEAR_SPOT = (0.5, 0.6), 1.0          # m, rad; m: a chaser farther than NEAR_SPOT from its spot moves again
                                                # only for a change this large (each move restarts the walk)
STAND_BUSY = fielding.STAND_S + fielding.STAND_HOLD_S + 0.1   # s: a stand and its legs' release (a walk sent with it
                                                               # is refused)
TURN_POS_TOL = 0.5                              # m: a holder turning in place is not walked back for its drift
SETTLE_S = 0.8                                  # s: a holder throws no sooner after a move sent it (the walking
                                                # policy's lag: a turn starting during the throw turned it 2 m off)
FACE_TOL, TURN_STILL = 0.1, 0.1                 # rad: the holder faces its throw's heading within this; rad/s: a
                                                # chaser turning slower (and still: STILL_MPS) scoops
THROW_STILL = (0.2, 0.3)                        # m/s, rad/s: a holder this slow and turning throws (a standing G1
                                                # sways at 0.1-0.3 rad/s: a stricter gate held the throw for seconds)
CATCH_OUT, CATCH_Z = 0.5, 1.0                   # m: the coverer's glove held out towards the thrower, its height
OPEN_UP = 0.2                                   # the coverer's glove open towards the thrower and this much up per m
RACE_M = 0.8                                    # m: a holder this much nearer first base than the batter-runner
                                                # walks the ball there (no throw: as fast, and surer)
RUN_BAG = 2.5                                   # m: a holder this near first base runs the ball to it
THROW_REACH = 10.5                              # m: a holder farther from its target walks the ball nearer first (the
                                                # fielder's table's fastest, 10.5 m/s at up to 40 deg, carries ~11 m)
THROW_SPEEDS = (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.5)   # m/s: a throw to first base, the slowest the throw makes (D9:
                                                        # the faster, the more scatter; 10.5: the table's fastest)
RELEASE_Z = fielding.RELEASE_AT[2]              # m: a throw's release height, a first guess (throw_for)
THROW_EL = 40.0                                 # deg: a throw's speed the slowest that rises at most this (the
                                                # fielder's table reaches 40 deg up at 10.5 m/s: about 10 m)
THROW_S = fielding.THROW_PREP_S + 0.2           # s: from the throw's send to past its release
SCOOP_V = 0.3                                   # m/s: a chaser slower than this may crouch for a ball on its way
STAGGER_M = 0.12                                # m: a stance staggered more than this is squared before a scoop
SQUARE_S = 2.0                                  # s: the square (skills: held 0.2 s, handed to FALCON, its stance squared)
GLOVE_TOL = 0.05                                # m: a glove re-aimed only when its point moved this much
SLOW_BALL = 0.3                                 # m/s: a ball this slow is scooped by a chaser standing still only
LOW_Z = 0.6                                     # m: a fielder's pelvis this low (in or into a crouch) stands up before
                                                # it walks (the walking policy from lower falls; the ready stance 0.67)
STILL_MPS = 0.1                                 # m/s: a chaser this slow at its spot, facing the ball within
SCOOP_FACE = 0.4                                # rad, scoops
SWITCH_S = 0.5                                  # s: another fielder takes over the chase only if this much sooner
APPROACH_KEEP = 0.3                             # m: the ball's point moving less, the chaser keeps its way in
WAIT_FACE = math.pi * 3 / 4                     # rad: the waiting coverer faces the infield
CATCHER_WAIT = 0.1                              # s: the catcher left to its catch this long past the catch's time
FIRST_TAKEN = 1.2                               # m: a runner this near the coverer's spot on first is still there
RUNNER_CLOSE = 2.0                              # m: the batter-runner this near first with no throw coming: too late,
                                                # the coverer steps off the bag
CATCHER_FIELDS = 6.0                            # m: the catcher chases a batted ball stopping this near home only
