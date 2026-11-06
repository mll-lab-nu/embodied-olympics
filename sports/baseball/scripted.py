"""The official opponent of the match format (sport.toml [formats.match] levels 1-3, D13, D14), part of the world (not
logged, as every scripted opponent); make() builds it by level:
  Team      the platform's team: every role through the high level's skills (skills.lower -> Team.do -> match.do),
            knowing the world's true state through a few methods (ball, pitch_seen, ball_landed, ball_free_deep,
            runner_xy); its tactics and execution by level (LEVELS, RUNNER). The base of both:
  PeerTeam  levels 1-2, peers of a player (D13): those methods answered by its sight (Sight, Track) and the referee's
            information, its commands through the players' interface (SideLayer) on the open-control arbiter;
  Privileged  level 3, the top level (D14): Team's true state plus its privileges (your commands read, its scatter
            cancelled).
The rest of this text is Team's play.

Pitching: after a delay into the pitch timer, a speed and a spot (SPOTS: levels 1-2 the zone's quadrants, level 3 its
edges and corners and, ahead in the count, low and away below it), missed by the level's spread, aimed with the
throw's calibration (throwing.aim_pitch); levels 2 and 3 remember how the batters did against each speed and go where
they did worst half the time.
Catching: once the release's scatter has turned the pitch, the catcher's glove to the pitch's true flight
(catching.py: the point in the air its IK table reaches in the crouch, clear of the platform's swing at the pitch,
nearest its ready pocket; a minimum-jerk move of the waist and the glove arm); judged, it stands up out of its crouch.
Legs: the platform's runner (runner_legs: one for every level, RUNNER_LEGS's caps), each move at its level's speed
(RUNNER); it stops with one foot ahead, so before a scoop a staggered fielder squares its stance (skills square:
FALCON stands it, then the runner again).
Batting: from the release the pitch's flight (pitch_seen), called a strike or a ball where the umpire calls it (the
plate's middle plane); the batter swings at what it calls a strike, the swing whose barrel meets the pitch (swing_meet:
on the sweet spot, beyond the sweet spots' reach towards the tip; errors in time and height by level), then runs through
first base; a pitch out of the zone that would meet its body it bails from (skills bail: BODY_Y, BODY_Z).
Running: a runner forced by the batter-runner runs to the next base once the batted ball is on the ground (a fly:
it waits; caught, it goes back to its base); the others hold; from level 2 every runner takes the next base while a
fair ball is free beyond the infield.
Fielding (tactics.py): the fielder with the earliest catch chases it (a ball on the ground: to where it comes to the
middle of the scoop's reach, still and facing it, then the scoop: crouched, the glove down; one in the air: the
glove's pocket up to it; the catcher only near the plate), the one nearest first base covers it (waiting off the
runner's way, on the bag once a teammate is about to field it); the holder stands up if crouched, steps on first if it
is near, else turns and throws to the bag, the coverer receiving it there (receiving.catch_throw: on the open-control
arbiter, built as the throw is given; a throw it missed is chased again); once the batter-runner is on first (or out)
the holder brings the ball into the infield (time).
"""
from __future__ import annotations

import copy
import functools
import math
import os
import pickle
import types

import numpy as np

import ball as BL
import batting
import builtin_players as BP
import catching
import field as F
import fielding
import lowcmd
import poses
import receiving
import referee
import robots as R
import rules
import simplify
import skills
import tactics
import throwing
from core import parity
from core.rng import stream
from core.sport import Refused
from g1team import ARBITER_STATE, KINEMATICS, POLICY_STATE
from match import BROADCAST, CENTREFIELD, DECL, LINEUP, POS_ROBOT, WAIST_YAW, Baseball
from renderers.base import CameraDef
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
BODY_Y, BODY_Z = (0.25, 0.68), (0.0, 1.35)     # m: a pitch through the batter's plane (F.BATTER_SPOT's x) within
                                                # these meets its body standing in the box (its geoms' extent): out
                                                # of the strike zone, the batter bails (D18: else a ball, not a hit by
                                                # pitch)
BARREL_S = np.linspace(R.BAT["s"]["barrel"][0], R.BAT["length"], 14) - R.SWEET   # m along the bat from its sweet
                                                # spot: the barrel's points a batter aims (the knob's side -0.11 m, the
                                                # tip +0.15 m: the bat's COR 0.46 and 0.41 there, 0.50 at the sweet spot)
MEET_OK = 0.02                                  # m: a pitch this near the barrel's axis meets it as well as on it (a
                                                # touch within 6.6 cm: the barrel's radius and the ball's)
MEET_SWEET = 0.1                                # m of that distance worth a metre along the bat from the sweet spot
LEARNT = 0.5                                    # the share of pitches at the speed the batters did worst against
LEVELS = {   # the pitcher's delay into the clock (s), speeds (from the 6.5 m rubber: 8-10.5 m/s, about Little League's
    #          flight time at the fastest), spots (SPOTS), the share of chase pitches when ahead (CHASE), spread (m)
    #          about its spot; the batter's errors (s, m) and the share of strikes and balls it swings at; the
    #          pitcher's memory of the batters (learn); runners taking the next base on a free ball (extra); a
    #          fielder's throw (throw: quick, throwing.quick_throw; table, the calibrated side-arm throw.py plan)
    1: {"delay": 2.0, "speeds": (8.0, 9.0), "spots": "quadrants", "chase": 0.0, "spread": 0.12, "dt": 0.06, "dh": 0.06,
        "swing": (0.6, 0.4), "learn": 0, "extra": False, "throw": "table"},   # the lowest level: wild, late
    2: {"delay": 1.5, "speeds": (8.0, 9.5), "spots": "quadrants", "chase": 0.0, "spread": 0.06, "dt": 0.005,
        "dh": 0.01, "swing": (0.95, 0.1), "learn": 1, "extra": True, "throw": "quick"},
    3: {"delay": 1.0, "speeds": (8.5, 9.5, 10.5), "spots": "edges", "chase": 0.6, "spread": 0.0, "dt": 0.0,
        "dh": 0.0, "swing": (1.0, 0.0), "learn": 1, "extra": True, "throw": "quick"},
    #          3: the top level (Privileged): no error of its own; its scatter cancelled, it pitches 8.5, 9.5 and 10.5
    #          m/s, each exactly on its spot, and learns as level 2 does (the speed the batters did worst against; shade).
    #          The coordinator's change of 2026-10-25: at 10.5 m/s alone the truth reference's fair balls repeated (19
    #          of 23 the same 16.1 m/s liner at 22 degrees, landing 27.6 m out: a hit each time). baseball-g1-15
    #          (the unified level rule, 11-06): three official levels; g1-14's level 3 (delay 1.0 s, speeds 8.5 / 9.5 /
    #          10.5 m/s at the edges, chase 0.5, spread 0.04 m, swing errors 0.003 s / 0.006 m, swings at 0.95 / 0.05,
    #          run 2.0 m/s, sight 1.0, 3 looks) dropped; g1-14's level 4 is level 3 (README.md, the ladder)
}
RUNNER_POLICY = "runner.runner"                 # the official opponent's running policy: the module with Runner, install
                                                # and CAP (runner/runner.py: v2, beach volleyball's iteration 4000, a
                                                # pelvis height command; the coordinator's switch of 2026-10-23)
RUNNER = {1: (1.0, 0.5, 1.0), 2: (1.5, 0.7, 1.5), 3: (2.5, 1.0, 2.3)}
# the running speeds by level (the user's decision 2026-10-22): forward and sideways (m/s), turning (rad/s); level 3
# the top level's (Privileged). Levels differ only in their decisions (UPDATE v0.1 section 2; the coordinator's 10-31): every
# level's legs are the same platform runner (runner_legs: RUNNER_LEGS's caps, within the policy's validated envelope
# runner.CAP: v2 forward 3.0, back 1.2, sideways 1.0, turn 1.57 rad/s) and a level's program moves its robots at its
# forward speed (move: the walk_plan goal's speed, the navigator's top); the sideways and turning entries are no
# longer a level's (a goal carries one speed: the runner's caps bound them)
TOP = 3                                         # the top official level: privileged (Privileged, D14)
RUNNER_LEGS = TOP                               # the level whose caps the platform runner has for every level
TOOLS_RUNNER = (2.0, 0.9, 2.0)                  # the runner's caps the calibrations, B9 and their tests use (g1-14's
                                                # level 3, dropped from the levels at g1-15: runner_caps takes them)
FIELD_V = 2.0                                   # m/s: a fielder's forward speed at every level at least (task 54,
                                                # 11-03: chasing the ball at a level's own 1.0-1.5 m/s, the two lowest had
                                                # the ball 20 s after the bat); its runners keep their level's (RUNNER)
RUNNER_ACCEL = (5.0, 5.0, 10.0)                 # the runner's command rate limit (vx, vy, wz per s: v2's runner.ACCEL)
RUNNER_LAG = (0.45, 0.65, 0.3)                  # s: the navigator's model of it (navigate.py: speeding up, slowing
                                                # down, sideways; beach volleyball's navcal.py fit of v2)
LOWER_H = 0.55                                  # m: v2's pelvis height before a scoop's crouch until 11-03 (the runner
                                                # study, _local/bbfeas/runner tests2.py "h55": 30 of 30 scoops, no
                                                # fall; in matches the crouch from there turned the ball out of reach:
                                                # stagger), kept for the runner's height tests
REPLAN = simplify.steps(0.1)                    # control steps between fielding plans (0.1 s)
FIELD_ROLES = ("pitcher", "first", "short", "centre", "catcher")
R_OF = POS_ROBOT
ROLE_OF = R.POSITIONS


def runner_caps(level: int = RUNNER_LEGS) -> tuple:
    """The runner's command caps at `level` (forward, backward, sideways m/s, turn rad/s): RUNNER's within the policy's
    validated envelope (runner.CAP; backwards at most 1.5 m/s and the forward cap); default: the platform runner's
    for every level (RUNNER_LEGS)."""
    import importlib
    f, side, turn = level if isinstance(level, tuple) else RUNNER[level]
    cap = (f, min(f, 1.5), side, turn)
    env = getattr(importlib.import_module(RUNNER_POLICY), "CAP", None)
    return cap if env is None else tuple(min(a, b) for a, b in zip(cap, env))


def field_speed(level: int) -> float:
    """A fielder's forward speed at `level` (m/s): the level's runners' (RUNNER), at least FIELD_V, within the runner's
    caps (runner_caps: RUNNER_LEGS's, the platform runner every level's legs have)."""
    return min(max(RUNNER[level][0], FIELD_V), runner_caps(RUNNER_LEGS)[0])


def runner_legs(level: int | None = None) -> tuple:
    """The scripted team's legs for g1team.Players.set_control: (key, install, walking): install(arb) puts the
    platform's runner on the arbiter's legs with its caps (runner_caps: every level's, RUNNER_LEGS; a tool may ask
    for a level's own), walking its limits for the navigator."""
    cap = runner_caps(RUNNER_LEGS if level is None else level)
    f, _, side, turn = cap
    walking = {"vx_max_m_s": f, "vy_max_m_s": side, "wz_max_rad_s": turn, "accel_m_s2": 4.0, "vy_gain": 0.93,
               "min_speed_m_s": 0.3, "min_turn_rad_s": min(0.9, turn), "heading_gain_1_s": 3.0, "lag": RUNNER_LAG}

    def install(arb):
        import importlib
        mod = importlib.import_module(RUNNER_POLICY)
        mod.install(arb, shared_runner(mod), cap=cap, accel=RUNNER_ACCEL)
    name = "platform" if level is None else "tools" if isinstance(level, tuple) else f"L{level}"
    return f"{RUNNER_POLICY}-{name}", install, walking


_RUNNER_WEIGHTS: dict = {}                      # policy module -> a Runner never stepped, its weights read-only


def shared_runner(mod):
    """mod.Runner() on weights shared by every robot's runner: each Runner makes its own float64 copy of the ~3 MB
    weights (five to nine in a match missed the cache at every tick); the first one's arrays, read-only, serve every
    later one (the same values: bit for bit). The first Runner() is kept as it was built (never stepped) and every
    robot's is a deep copy of it with the weights shared: the weights file read once (speed-up item 10: 40-50 ms an
    install, in the program's step). runner/ stays byte-identical to beach volleyball's copy."""
    first = _RUNNER_WEIGHTS.get(mod.__name__)
    if first is None:
        first = _RUNNER_WEIGHTS[mod.__name__] = mod.Runner()
        for x in (*(a for layer in first.layers for a in layer), first.mean, first.std):
            x.flags.writeable = False
    shared = (first.layers, *first.layers, *(a for layer in first.layers for a in layer), first.mean, first.std)
    return copy.deepcopy(first, {id(x): x for x in shared})


def warm(open_control: bool = False):
    """What the scripted team's first acts would compute at the world's step, done before the match: its pitcher's
    releases' crossings at its settled place (held as the platform's robots are, plain: the peers and the top level too,
    match.hand_over plain_hold; throwing.crossings_at: 2.6-3.1 s at the first pitch when missed), the throw tables'
    stacks (throwing.stacked), the catcher's planner and data (catching.planner, catching.data), on the open-control
    arbiter the receiver's table and models (receiving.warm), the quick throw's releases (throwing._releases) and
    inverse-dynamics model (throwing.InvDyn), the runner's weights (shared_runner) and the batter's swing targets and
    their barrels (swing_aims)."""
    swing_aims()
    key = "pitcher/plain"
    if key in R.SETTLED and throwing.TABLES["hand"]:
        x, y, h = R.settled_pose(key, *F.MOUND)
        throwing.crossings_at((x, y), h, throwing.hand(open_control))   # the open team's pitcher senses (hand)
    for T in throwing.TABLES.values():
        if T:
            throwing.stacked(T)
    catching.planner()
    catching.data()
    if open_control:
        receiving.warm()                        # the receiver's IK table and models (catch_throw)
    if open_control and getattr(throwing, "QUICK", None):
        throwing._releases("runner")            # the quick throw's releases on the runner (its first call ~0.1 s)
        throwing._INV.setdefault("glove", throwing.InvDyn("glove"))   # its inverse dynamics' arm model (speed-up
        #                                         item 10: compiled from XML, 40-60 ms in the first quick throw's step)
    if open_control:                            # the runner's weights (speed-up item 10: read in its first
        import importlib                        # robot's install, 40-50 ms)
        shared_runner(importlib.import_module(RUNNER_POLICY))


class FastReach(fielding.Reach):
    """fielding.Reach's pose within a world step's budget (an open team's own reach): its seeds' solves, the wrist
    roll's search and the final solve without the self-collision avoidance (1 ms an iteration, 30 times the solve's
    own: a pose took 110-175 ms), then FAST_REFINE iterations with it from there (every self-collision pair kept
    2 cm apart, as Reach's)."""

    def _solve(self, pocket, base_pos, base_quat, q, joints):
        q, err = self.K.solve([{"site": "pocket", "pos": pocket}], base_pos, base_quat, q, joints=np.asarray(joints),
                              iters=60, max_step=0.15, avoid_self_collision=False)
        return q, float(err[0])

    def pose(self, pocket, base_pos, base_quat, q29, face=(0.0, 0.0, 1.0), roll_step=None, joints=fielding.ARM,
             axes=None):
        if axes is not None:
            task = [{"site": "pocket", "pos": pocket, "R": np.asarray(axes, float), "rot_w": 0.5}]
            q, _ = self.K.solve(task, base_pos, base_quat, np.asarray(q29, float), joints=np.asarray(joints),
                                iters=80, max_step=0.15, avoid_self_collision=False)
        else:
            q17, _ = super().pose(pocket, base_pos, base_quat, q29, face, roll_step, joints)
            q = np.r_[np.asarray(q29, float)[:12], q17]
            task = [{"site": "pocket", "pos": pocket}]
        q, err = self.K.solve(task, base_pos, base_quat, q, joints=np.asarray(joints), iters=FAST_REFINE,
                              max_step=0.15)
        return q[12:29], float(err[0])


class _Own:
    """An open team's glove's reach's view of its robots (fielding.Reacher reads its own robots' state and gravity
    model, as a player's program has them) and its plans sent as its commands (Team.do: PeerTeam's through the
    players' interface)."""

    def __init__(self, team):
        self.team = team

    def __getattr__(self, name):
        if name == "team" or name.startswith("__"):      # (a copy being built has no team yet)
            raise AttributeError(name)
        return getattr(self.team.m.W.team, name)

    def command(self, i, cmd):
        info = self.team.do({**cmd, "entity": self.team.m.entity_of(i)}, reach=True)
        return info.get("rejected")


class Team:
    OPEN = False                                # its robots on the players' open-control arbiter (PeerTeam, Privileged): its
                                                # glove's reach its own (the world's refuses an open-control robot)
    THROW_SEEN = 0                              # control steps a throw has flown before its receiver is given the
                                                # ball's state (PeerTeam: its sight's new way)
    SEES = {"truth": "the world's true state (Team's ball, pitch_seen, ball_landed, ball_free_deep, runner_xy)"}
                                                # its channels (core/parity.py PlatformLink.model: report only)

    def __init__(self, match, side: str, level: int):
        self.m, self.side, self.lv, self.level = match, side, LEVELS[level], level
        self.link = match.link_for(side)        # core 0.4.7 (core/parity.py): its commands at the seat's timing (submit)
        for ch, how in self.SEES.items():
            self.link.model(ch, how)
        self.legs = runner_legs()               # its robots' legs (match.hand_over): every level's runner
        self.rng = stream(match.cfg, f"scripted/{side}")
        self.geo = fielding.geometry()
        self.chase_geo = dict(self.geo, walk=field_speed(level), turn_s=self.geo["turn_s"] + RACE_LAG_S)
                                                # a chase's plan (tactics.assign) on foot at its level's caps, its
                                                # start and stop (race_s): the ball met on its way, not followed
        self.memory = {}                        # speed -> [pitches, batter on base]: the batters' record
        self.spray, self.spray_u = [], None     # the batters' balls past SPRAY_R: their angles (rad, +y third), the
                                                # last unit recorded (the levels that learn: shade)
        self.unit = None
        self.pa = None                          # (inning, top, plate appearances) of the batter last pitched to
        self.throws = {"quick": 0, "not": {}, "received": 0, "caught": 0, "fly": 0, "fly_caught": 0}   # its quick
                                                # throws made, why not, the throws its receivers met and caught, the
                                                # fly balls its receivers met and caught (final.json opponent)
        if self.OPEN:
            self.reach = fielding.Reacher()     # its glove's reaches, in its program (fielding.Reacher's, FastReach)
            self.reach.ik = FastReach()
            self.own = _Own(self)
            self.holding = None                 # its robot holding the ball last step
        warm(self.OPEN)

    # ------------------------------------------------------------------ each control step
    def act(self):
        m = self.m
        if m.stage == "over" or m.review:
            return
        self.due()                                      # its commands decided D + L steps ago (none: D + L = 0)
        if m.n_unit != self.unit:                       # a new pitch: nothing done, sent or under way
            self.unit, self.done, self.sent, self.moves = m.n_unit, set(), {}, {}
            self.pitch_try = None                      # its pitch's plan sent: (k0, its arbiter's step at k0, tries)
            self.busy, self.thrown, self.cover, self.chaser, self.down = {}, False, None, None, {}
            self.approach = None                       # (the chaser's ball point, the way it faces it, head-on)
            self.held = None                           # the holder last seen
            self.moved = {}                            # role -> the control step of its last move sent
            self.racing = False                        # the holder walks the ball to the bag (it is there first)
            self.targets = {}                          # runner -> the base it runs to
            self.ease_due = {}                         # role -> the step by which its throw's rows have begun
            self.quick = {}                            # role -> its quick throw under way (throwing.QuickThrow)
            self.no_quick = {}                         # role -> m from the coverer's glove its last quick throw failed
            self.flying = {}                           # role -> the step its stop under a fly ball was sent (fly)
            self.recv = {}                             # role -> [its catch of our throw (receiving.Receiver), the
                                                       # step it ends by if the ball has not left the hand]
            self.k_free = None                         # the step the ball left the hand (None: held)
            self.settling = {}                         # role -> settle's state ("move", "stop": a ball at rest
                                                       # brought into its scoop's reach)
            self.scooped = {}                          # role -> the control step its scoop was sent
            self.calm = {}                             # role -> (the step it was last seen still, plans running)
            self.restless = {}                         # role -> the control step it last moved (settled)
            self.handing = {}                          # role -> the step its stop for FALCON was sent, ("off", the
                                                       # step it may try again) or "done" (to_falcon)
            if self.OPEN:                              # its own reaches end with the play (the world's: match.reset);
                self.reach.jobs.clear()                # one left on moved a placed pitcher's arms: it fell
        if self.OPEN:
            self.reaches()
        self.eases()
        if self.side == m.batting():
            self.bat()
            if m.stage == "play" and m.k % REPLAN == 0:
                self.run()
        else:
            self.pitch()
            self.catch()
            if m.stage == "play":
                self.note_restless()
            if m.stage == "play" and (m.k - m.ump.released) % REPLAN == 0:
                self.catcher_up()
                self.field(None if m.ump.batted else ("catcher",))   # a pitch not held: the catcher gets it
        self.quick_steps()                              # after field: a quick throw begun this step sends its throw
                                                        # now (QuickThrow.step at its own step; before field, its
                                                        # first command was never sent and the aim's rows jerked the
                                                        # arms 0.4 s into the sling, 3 kW)
        self.receives()

    def send(self, cmd, lead: int = 0):
        """A skill's act through the high level's lowering, once per distinct act and role in this pitch (a glove
        re-aimed only when its point moved GLOVE_TOL: re-aimed every plan, it jerked its robot over); lead: its
        commands' steps (k0) this many control steps later (a pitch sent again). The lowered command, or None."""
        key = cmd.get("entity", cmd["type"])
        old = self.sent.get(key)
        if old == cmd or cmd["type"] == "glove" == (old or {}).get("type") and \
                math.dist((old["x"], old["y"], old["z"]), (cmd["x"], cmd["y"], cmd["z"])) < GLOVE_TOL:
            return
        if cmd["type"] == "lower":                      # the runner's pelvis height (v2): its walking service's input
            self.runner_height(cmd["entity"], cmd["height"])
            self.sent[key] = cmd
            return
        low, _ = skills.lower(self.m, self.side, cmd)
        if lead:
            low = later_by(low, lead)
        if low["type"] != "noop":
            self.do(low)
            self.sent[key] = cmd
            return low
        return None

    def do(self, low, reach: bool = False) -> dict:
        """One of its low-level commands now (a batch's each, through apply). On the open-control arbiter (OPEN) a
        reach starts its own (fielding.Reacher) and an upper-body command of a robot, not its reach's own, ends it."""
        m, kind = self.m, low["type"]
        if kind == "noop":
            return {}
        if kind == "batch":
            infos = [self.do(c, reach) for c in low["cmds"]]
            bad = [x["rejected"] for x in infos if "rejected" in x]
            return {"rejected": "; ".join(bad)} if bad else {}
        if kind == "release" and low.get("group") == "legs" and low.get("walker") != "stand" and \
                low.get("entity") in R_OF:      # the runner takes the legs back at its walking height (v2: a lower
            self.runner_height(low["entity"])   # left in force crouched it at once from the plan's stance, 2.2-3.1 kW)
        if self.OPEN and kind == "reach":
            i = m.robot_of(self.side, low["entity"])
            if i is None:
                return {"rejected": "not on the field"}
            self.reach.start(i, (low["x"], low["y"], low["z"]), low["s"], max(m.k, low.get("k0") or m.k),
                             low.get("face"))
            return {}
        if self.OPEN and not reach and low.get("q") is not None and low.get("entity") in m.roles_of(self.side):
            i = m.robot_of(self.side, low["entity"])
            if i is not None and (kind != "plan" or set(low["groups"]) & {"waist", "arms"}):
                self.reach.stop(i)
        return self.apply(low)

    def apply(self, low) -> dict:
        """One low-level command to the match (match.do; PeerTeam: through the players' interface; Privileged: its scatter
        cancelled), through its link (submit)."""
        return self.submit(low, lambda c: self.m.do(self.side, c))

    def submit(self, cmd, run) -> dict:
        """cmd decided now, run(cmd) once it takes effect (core 0.4.7, core/parity.py; 10-24: the seat's timing):
        its link's submit and due, D + L control steps after the state it answers, as a seat's act (D + L = 0: at once,
        run's answer returned; later: {} now, run by due)."""
        self.link.submit(self.m.k, [(cmd, run)], self.info_steps())
        return self.due().get(id(cmd), {})

    def due(self) -> dict:
        """Its commands in effect now (link.due), each run in order: id(cmd) -> run's answer. In its program (a
        platform seat: Mirror) each is run on its copy of the match (what it reads next this step sees it, as in the
        world) and goes to the world in its reply (Mirror.sent: in effect at r + L there)."""
        out, sent = {}, getattr(self.m, "sent", None)
        for c, run in self.link.due(self.m.k):
            out[id(c)] = run(c) or {}
            if sent is not None:
                sent.append(c)
        return out

    def info_steps(self) -> dict:
        """The steps of the information its decision now answers (core/parity.py): the true state (Team, Privileged;
        sport.toml [[asymmetry]] BP2, BP3): now, or (a platform seat) the ball's and your robots' at the camera
        latency."""
        return {"truth": self.m.k - getattr(self.m, "ball_age", 0)}

    def reaches(self):
        """Its own reaches each control step (OPEN): a robot of its that has just caught the ball in its glove brings its
        arms to rest (Reacher.hold), every reach due a solve sends its plan."""
        m = self.m
        h = m.W.hands.holder                    # its own robots' holding (the observation's robots: holding)
        mine = h if h is not None and m.entity_of(h[0]) in m.roles_of(self.side) else None
        if mine is not None and mine != self.holding and mine[1] == "glove":
            self.reach.hold(self.own, mine[0], m.k)
        self.holding = mine
        self.reach.step(self.own, m.W.data, m.k)

    # ------------------------------------------------------------------ what it knows (the platform's team: the
    # world's true state; PeerTeam overrides each with what their sight and the referee tell them)
    def ball(self) -> tuple:
        """The ball now: (position, velocity, spin); a platform seat's (Mirror: the ball as it was ball_age steps
        ago) its flight carried on to now while no robot holds it (ahead)."""
        W = self.m.W
        p, v, w = W.ball_pos(), W.ball_vel(), W.ball_spin()
        age = getattr(self.m, "ball_age", 0)
        if age and W.hands.holder is None and getattr(self.m, "ball_held", None) is None:
            p, v = ahead(p, v, w, age * DT)
        return p, v, w

    def pitch_seen(self):
        """The pitch's flight now, (position, velocity, spin), once known well enough to swing at or catch; or None
        (a platform seat: while the ball it sees, ball_age steps old, is still in the pitcher's hand)."""
        if getattr(self.m, "ball_held", None) is not None:
            return None
        return self.ball()

    def ball_landed(self) -> bool:
        """Has the batted ball touched the ground, the fence, the net or a robot?"""
        return bool(self.m.ump.touched)

    def ball_free_deep(self) -> bool:
        """Is the ball loose (no fielder holds it) beyond the infield (3 m round it)?"""
        W = self.m.W
        p = W.ball_pos()
        return W.hands.holder is None and not F.infield(p[0], p[1], margin=3.0)

    def runner_xy(self, slot) -> tuple:
        """Where the other side's robot in offence slot `slot` (a runner) is."""
        return tuple(self.m.W.team.pos(slot))

    def heard(self, side, cmd, k: int):
        """The other side's command that took effect at step k (the top level reads them: Privileged.heard); nothing here."""

    def hear(self, i: int, k: int, c: dict):
        """The other side's command c to its robot i that took effect at step k (Privileged.hear); nothing here."""

    def record(self) -> dict:
        """final.json opponent: what it is (its level, its kind)."""
        return {"level": self.level, "kind": "platform", "throws": self.throws}

    # ------------------------------------------------------------------ pitching and catching
    def pitch(self):
        m = self.m
        self.pitch_again()
        if m.stage != "ready" or "pitch" in self.done or (m.k - m.ump.k0) * DT < self.lv["delay"]:
            return
        self.done.add("pitch")
        g = m.game
        pa = (g.inning, g.top, g.pa[g.batting()])
        if self.pa is not None and pa != self.pa:          # the last plate appearance ended: its record
            self.learned(any(d["kind"] == "batter_runner" or d["kind"] == "award" and d["who"] == self.pa_batter
                             for d in g.log[self.pa_log:]))
        self.pa, self.pa_batter, self.pa_log = pa, g.next_batter(), len(g.log)
        self.shade()
        speeds = self.lv["speeds"]
        if self.lv["learn"] and self.memory and self.rng.random() < LEARNT:     # where the batters did worst so far
            speed = min(speeds, key=lambda s: (lambda r: r[1] / r[0] if r[0] else 0.5)(self.memory.get(s, [0, 0])))
        else:
            speed = speeds[int(self.rng.integers(len(speeds)))]
        y, z = self.spot(g)
        target = (float(self.rng.normal(y, self.lv["spread"])), float(self.rng.normal(z, self.lv["spread"])))
        team = m.W.team
        xy, h = team.pos(R.PITCHER), team.heading(R.PITCHER)
        sx, sy, sh = R.settled_pose("pitcher/plain", *F.MOUND)
        if math.hypot(xy[0] - sx, xy[1] - sy) <= AIM_SNAP[0] and abs((h - sh + math.pi) % (2 * math.pi) - math.pi) \
                <= AIM_SNAP[1]:
            xy, h = (sx, sy), sh                        # the settled pose's crossings, flown before the match (warm)
        el, az, c, _ = throwing.aim_pitch(speed, target, xy, h, T=throwing.hand(team.arbs[R.PITCHER].sense is not None))
        self.last_speed = speed
        tries = 0 if self.pitch_try is None else self.pitch_try[2] + 1
        low = self.send({"type": "pitch", "speed": c["speed"], "elevation": el, "azimuth": math.degrees(az)},
                        lead=REPITCH_LEAD * tries)
        k0 = min((c["k0"] for c in (low or {}).get("cmds", [low or {}]) if c.get("type") == "plan" and
                  c.get("k0") is not None), default=None)
        self.pitch_try = None if k0 is None else (k0, int(team.arbs[R.PITCHER].step_i) + k0 - m.k, tries)
        self.ease_due["pitcher"] = m.k + simplify.steps(4.0)   # its arms back to the ready pose after the pitch
                                                        # (eases: the runner took the legs at the follow-through:
                                                        # 2 falls in 4 L2 matches 1-2 s after the hand-off)

    def pitch_again(self):
        """Its pitch's plan not taken REPITCH_AFTER steps past its step (k0) (the platform seat's reply late, past k0:
        its rows of steps past skipped, the world refused its jump; 11-01, vast x1, L3 seed 1: walks, the bases
        loaded): the pitch again, REPITCH_LEAD steps later a try, while the pitch timer leaves it the time."""
        m, t = self.m, self.pitch_try
        if t is None or t[0] is None or m.stage != "ready" or "pitch" not in self.done or \
                m.k < t[0] + REPITCH_AFTER:
            return
        self.pitch_try = None
        if m.W.team.arbs[R.PITCHER].last_plan_step >= t[1]:
            return                                      # taken (a plan taken before k0 is another's: one sent before,
                                                        # as late)
        if (m.k - m.ump.k0 + REPITCH_LEAD * (t[2] + 1)) * DT + REPITCH_S > referee.PITCH_CLOCK:
            return                                      # no time left: the timer's ball
        self.pitch_try = (None, None, t[2])
        self.done.discard("pitch")
        self.sent.pop("pitch", None)

    def spot(self, g) -> tuple:
        """Where its pitch aims at the zone's plane (y, z), before its spread: ahead in the count, at its level's share,
        the chase spot (low and away below the zone), else one of its level's spots."""
        spots = SPOTS[self.lv["spots"]]
        balls, strikes, _ = g.count()
        ahead = strikes > balls and self.rng.random() < self.lv["chase"]
        return CHASE if ahead else spots[int(self.rng.integers(len(spots)))]

    def shade(self):
        """The levels that learn: once SPRAY_N of the batters' balls have gone past SPRAY_R, the centre fielder from
        the next pitch on at SHADE_R from home on their median angle (a spray chart's shade; first and short at their
        default stations)."""
        if not self.lv["learn"] or len(self.spray) < SPRAY_N:
            return
        a = max(-SHADE_MAX, min(SHADE_MAX, float(np.median(self.spray))))
        first, short, _ = F.default_stations()
        self.apply({"type": "align", "stations": [list(first), list(short), list(shade_spot(a))]})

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
            if "rejected" not in self.do({**cmd, "entity": "catcher"}):
                self.busy["catcher"] = m.k + len(cmd["q"])
            return
        if m.stage != "pitch" or "catch" in self.done or holder is not None:
            return
        seen = self.pitch_seen()                    # the pitch's flight as the team knows it (None: not yet)
        if seen is None:
            return
        self.done.add("catch")
        cmd, info = catching.catch(W, ball=seen)
        if cmd is not None and "rejected" not in self.do({**cmd, "entity": "catcher"}):
            self.busy["catcher"] = m.k + math.ceil((info["t"] + CATCHER_WAIT) / DT)   # (none: it waits)

    # ------------------------------------------------------------------ batting and running
    def bat(self):
        m = self.m
        b = m.game.batter
        if b is None or m.stage != "pitch" or "swing" in self.done:
            return
        seen = self.pitch_seen()                                         # (the release's scatter turned the ball)
        if seen is None:                                                 # not known well enough yet
            return
        self.done.add("swing")
        p, v, w = seen                                                   # its spin's lift too (without it the
        call = BL.fly_to_x(p, v, w, x_stop=F.ZONE_X)                     # swings missed): called where the umpire
        if call is None:                                                 # calls it, the plate's middle plane
            return
        strike = F.in_zone(call[1][1], call[1][2], BL.RADIUS)
        at = None if strike else BL.fly_to_x(p, v, w, x_stop=F.BATTER_SPOT[0])
        if at is not None and BODY_Y[0] < at[1][1] < BODY_Y[1] and BODY_Z[0] < at[1][2] < BODY_Z[1]:
            self.send({"type": "bail"})
            return
        if self.rng.random() > self.lv["swing"][0 if strike else 1]:
            return
        hit = BL.fly_to_x(p, v, w, x_stop=batting.contact(MID)["x"])     # the sweet spot's own aim: the pitch where
        if hit is not None:                                              # it crosses its swing's contact plane
            hit = BL.fly_to_x(p, v, w, x_stop=batting.contact(hit[1][2], hit[1][1])["x"])
        got = swing_meet(p, v, w, None if hit is None else (float(np.clip(hit[1][2], 0.3, 0.8)),
                                                      float(np.clip(hit[1][1], -0.4, 0.4))))
        if got is None:
            return
        t, height, y, _ = got
        self.send({"type": "swing", "t": m.k * DT + t + float(self.rng.normal(0.0, self.lv["dt"])),
                   "height": float(np.clip(height + self.rng.normal(0.0, self.lv["dh"]), 0.3, 0.8)),
                   "y": float(np.clip(y + self.rng.normal(0.0, self.lv["dh"]), -0.4, 0.4))})

    def run(self):
        """Every REPLAN steps of a play: each runner to the base it runs to (module docstring)."""
        m, W, g = self.m, self.m.W, self.m.game
        if g.phase != rules.LIVE:
            return
        state = g.play.get("batted")
        free_deep = state == "fair" and self.ball_free_deep()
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
                if W.team.handoff[m.slots[rid]] is not None:
                    continue                                 # its swing's legs not yet on its walker: the run after
                    # (sent at the swing's end, the bat dropped and the upper body eased on the held legs as the
                    # follow-through turned it at 3-5 rad/s: round 9's 2 batter falls; no swing without a run fell)
                _, (x, y) = tactics.first_base_spots(self.geo)
                self.move(ent, (x, y), -math.pi / 4)
                continue
            target = self.targets.get(rid, base)          # hold the base it last touched (back to it if off)
            if r["must_retouch"] or state == "caught":
                target = start                               # a caught fly: back to tag up
            elif r["forced"] and (state == "fair" or state == "air" and self.ball_landed() or g.play.get("k_run")):
                target = max(target, start + 1)              # forced: on once the batted ball is on the ground
            elif self.lv["extra"] and free_deep and base == target and r["on_base"]:
                target = min(rules.HOME, base + 1)
            self.targets[rid] = target
            if base == target and r["on_base"]:
                continue
            self.move(ent, F.base_xy(target), facing_next(target) if target < rules.HOME else None)

    # ------------------------------------------------------------------ fielding
    def field(self, only=None):
        """Every REPLAN steps of a play: the fielders with the ball to play (play_ball), then the others out of the
        runners' ways (clear_paths: after this step's chaser and coverer are chosen, so that none of them is sent two
        moves a step, 11-01)."""
        self.play_ball(only)
        m = self.m
        holder = m.W.hands.holder
        held_by = ROLE_OF.get(holder[0]) if holder is not None else None
        busy = {r for r in FIELD_ROLES if m.k < self.busy.get(r, 0)} | set(self.recv)
        fallen = {r for r in FIELD_ROLES if m.W.fallen(R_OF[r])}
        self.clear_paths({r: tuple(m.W.team.pos(R_OF[r])) for r in FIELD_ROLES},
                         [r for r in FIELD_ROLES if r not in busy | fallen | set(self.down) | set(self.quick) |
                          {self.chaser, self.cover, held_by, "catcher"}])

    def play_ball(self, only=None):
        """Every REPLAN steps of a play (only: these fielders; a loose pitch: the catcher): the chaser to the ball (the
        ball on the ground at the middle of its scoop's reach: there, still and facing it, the scoop; in the air, the
        glove's pocket up to it; a fly ball one can reach: fly), the coverer on first base (beside it once the
        batter-runner is about there: first_taken); the holder stands up if crouched, walks the ball to the bag if it
        is there sooner (race_s), else turns to the coverer and throws it (skills); a throw on its way: the coverer's
        glove to it; the batter-runner on first or out: the ball into the infield."""
        m, W, geo = self.m, self.m.W, self.geo
        pos = {r: tuple(W.team.pos(R_OF[r])) for r in FIELD_ROLES}
        busy = {r for r in FIELD_ROLES if m.k < self.busy.get(r, 0)} | set(self.recv)   # scooping, throwing,
                                                                                        # receiving
        bag, _ = tactics.first_base_spots(geo)
        holder = W.hands.holder
        fallen = {r for r in FIELD_ROLES if W.fallen(R_OF[r])}
        br = self.batter_runner()                            # the batter-runner short of first: (rid, slot) or None
        for r in fallen:                                     # its commands lost: sent afresh once it is stood up
            for d in (self.moves, self.sent, self.busy, self.down, self.settling, self.scooped, self.handing):
                d.pop(r, None)
        held_by = ROLE_OF.get(holder[0]) if holder is not None else None
        if holder is None:
            if self.thrown:                                  # our throw on its way: the coverer's glove to it
                self.receive()
                return
            bp, bv, _ = self.ball()
            if self.spray_u != m.n_unit and math.hypot(bp[0], bp[1]) > SPRAY_R and F.fair(bp[0], bp[1]):
                self.spray_u = m.n_unit                      # the batter's ball past the infield: its angle
                self.spray.append(math.atan2(bp[1], bp[0]))
            track = tactics.path(geo, bp, bv)
            near_plate = math.hypot(*track[-1][1:3]) < CATCHER_FIELDS if track else False
            free = {r: pos[r] for r in (only or FIELD_ROLES) if r not in fallen and (r not in busy or r in self.down)
                    and (r != "catcher" or near_plate or only)}
            if self.OPEN and not self.ball_landed() and self.fly(free, pos, bag, br):
                return                                       # a fly ball one of them can be under: caught there
            chaser, plans = tactics.assign(self.chase_geo, free, track)
            kept = self.chaser in plans and plans[self.chaser] is not None
            if kept and chaser != self.chaser and plans[chaser][0] > plans[self.chaser][0] - SWITCH_S:
                chaser = self.chaser                         # the chaser keeps the ball unless another is much sooner
            if self.chaser in busy or self.chaser in self.down:
                chaser = self.chaser                         # its head down: it waits for the ball
            self.chaser = chaser
            if (self.cover is None or self.cover == chaser or self.cover in fallen) and only is None:
                self.cover = min((r for r in FIELD_ROLES if r not in (chaser, "catcher") and r not in fallen),
                                 key=lambda r: math.dist(pos[r], bag), default=None)
            if self.cover in self.recv:
                pass                                         # its catch's glove still coming back (receives)
            elif self.cover is not None and chaser is not None and br is not None and not self.first_taken(bag):
                self.cover_move(pos, *cover_spot(pos[chaser]))
            elif self.cover is not None:
                self.cover_move(pos, BP.cover_wait(tactics.base_xy(geo, 1)), WAIT_FACE)
            if chaser is None or chaser in busy and chaser not in self.down:
                return
            k_scoop = self.scooped.get(chaser)
            if k_scoop is not None and self.crouched(chaser) and m.k >= self.busy.get(chaser, 0) and \
                    (m.k - k_scoop) * DT > geo["scoop_s"] + SCOOP_GIVEUP_S:
                for d in (self.scooped, self.down, self.settling, self.handing):   # its scoop missed (the glove
                    d.pop(chaser, None)                              # short of the ball): up, for another try
                self.act_for(chaser, {"type": "stand", "entity": chaser}, STAND_BUSY)
                return
            reach = self.scoop_reach(chaser)                 # the ball comes by within its reach: the head down on
            low_track = [(t, x, y) for t, x, y, z, _ in track if z <= geo["radius"] + 0.03]   # its way, kept there
            near = min(low_track, key=lambda q: math.dist(q[1:], reach), default=None)
            speed = math.hypot(*W.team.vel(R_OF[chaser]))
            moving = speed > STILL_MPS or abs(W.team.turn_rate(R_OF[chaser])) > TURN_STILL or (   # (a turn going on
                W.team.walker_on[R_OF[chaser]] == "stand" and not self.steady(chaser, (STILL_MPS, TURN_STILL)))  # turns
                                                                                           # its scoop away)
            if chaser in self.down and W.team.arbs[R_OF[chaser]].owner["legs"] == "walk":
                self.down.pop(chaser)                        # its crouch lost (the walker has its legs: it moves):
                self.busy.pop(chaser, None)                  # no scoop sent again from there (it toppled)
            crouched = self.crouched(chaser)
            in_time = near is not None and (near[0] >= (fielding.SCOOP_S if crouched else geo["scoop_s"]) or
                                            math.dist(low_track[-1][1:], reach) <= IN_REACH)   # or it stops there
            on_runner = W.team.walker_on[R_OF[chaser]] is not None      # the runner's legs: still and square to
            if near is not None and math.dist(near[1:], reach) <= IN_REACH and (chaser in self.down or in_time) and (
                    chaser in self.down or not moving or not on_runner and np.linalg.norm(bv) > SLOW_BALL
                    and speed < SCOOP_V):                                            # crouch (moving, it fell)
                if chaser not in self.down and self.stagger(chaser):
                    act, secs = self.prep(chaser)
                    if near[0] >= geo["scoop_s"] + secs or math.hypot(bv[0], bv[1]) < SLOW_BALL:
                        self.act_for(chaser, act, secs)                      # lowered or squared, then the scoop
                    return                                                   # not ready without the time: no crouch
                _, xc, yc = near
                if chaser not in self.down:
                    if not self.scoop(chaser, (xc, yc)):
                        return                                       # not poised for the crouch yet
                    self.down[chaser] = (xc, yc)
                elif math.dist(self.down[chaser], (xc, yc)) > TRACK_TOL and crouched:   # the way moved: the glove
                    # after it, once crouched (a scoop sent on the way down crouched it afresh: it slid and fell)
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
            face, head_on, v = None, False, bv
            rolling = math.hypot(v[0], v[1]) > SLOW_BALL
            if low and self.to_falcon(chaser, (x, y), t, rolling):
                return                                       # its last metre on FALCON
            if low and not rolling and math.dist(self.scoop_reach(chaser), (x, y)) < (
                    SETTLE_OUT if chaser in self.settling else SETTLE_NEAR):
                self.settle(chaser, (x, y))                  # a ball at rest by it: brought into its scoop's reach
                return
            self.settling.pop(chaser, None)
            if self.approach is not None and math.dist(self.approach[0], (x, y)) < APPROACH_KEEP and (
                    rolling or not self.approach[2]):
                face, head_on = self.approach[1:]            # the same ball's point: the same way in (a head-on
                                                             # one only while it rolls)
            elif low and rolling and v[0] * (pos[chaser][0] - x) + v[1] * (pos[chaser][1] - y) > 0:
                face, head_on = math.atan2(-v[1], -v[0]), True   # rolling its way: met head-on, into the glove
            sx, sy, face = tactics.spot_for(dict(geo, scoop_reach=self.reach_offset(chaser)), pos[chaser], (x, y),
                                            low, face)
            self.approach = ((x, y), face, head_on)
            i = R_OF[chaser]
            still = self.steady(chaser, (STILL_MPS, TURN_STILL))
            facing = abs((face - W.team.heading(i) + math.pi) % (2 * math.pi) - math.pi) < SCOOP_FACE
            reach = self.scoop_reach(chaser)                 # the ball's way nearest the scoop's reach
            xr, yr = min(((q[1], q[2]) for q in track), key=lambda q: math.dist(q, reach))
            if low and math.dist(pos[chaser], (sx, sy)) < ARRIVE and still and facing and \
                    (t > geo["scoop_s"] + self.prep(chaser)[1] or not rolling) and self.stagger(chaser):
                self.act_for(chaser, *self.prep(chaser))     # lowered (v2) or its feet squared (v1) first
                return
            if low and math.dist(pos[chaser], (sx, sy)) < ARRIVE and still and facing and t <= geo["scoop_s"] + 0.2 \
                    and math.dist((xr, yr), reach) <= IN_REACH and not self.stagger(chaser):
                self.scoop(chaser, (xr, yr))
                return
            if self.low(chaser, lambda z: z < LOW_Z) and (
                    math.dist(pos[chaser], (sx, sy)) > FINE_TOL[0] or not facing):
                self.act_for(chaser, {"type": "stand", "entity": chaser}, STAND_BUSY)   # up before it walks
                return
            far = math.dist(pos[chaser], (sx, sy)) > NEAR_SPOT     # a far spot moves with the ball: fewer restarts
            self.move(chaser, (sx, sy), face, CHASE_TOL if far else FINE_TOL if low else MOVE_TOL, hold_face=True)
            if not low and t <= 0.4:
                self.send(glove(chaser, (x, y, z), -bv))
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
            if not W.team.plan_ready(R_OF[role]):        # its catch's hold just planned (Reacher.hold): the stand
                return                                   # next time (refused, it waited STAND_BUSY crouched)
            self.sent.pop(role, None)                    # (sent again while it is down: one refused in its catch's
            self.act_for(role, {"type": "stand", "entity": role}, STAND_BUSY)   # step left it crouched) up first,
            return                                                              # the ball held
        if br is None:                                       # no force at first: the ball into the infield
            if not F.infield(*pos[role]) and not F.near_home(*pos[role]):
                self.move(role, (F.PITCH, 0.0), None)
            else:
                self.move(role, pos[role], None)
            return
        self.thrown = False                                  # caught (or the throw never left): no throw on its way
        runner = self.runner_xy(br[1])
        if self.racing or self.race_s(pos[role], bag) + RACE_S < math.dist(runner, bag) / RUNNER_GUESS:
            self.racing = True                               # there before the batter-runner: it walks the ball over
            if self.cover not in (None, role):
                self.cover_move(pos, BP.cover_wait(tactics.base_xy(geo, 1)), WAIT_FACE)        # off the bag
            if math.dist(pos[role], bag) > ARRIVE:
                self.move(role, bag, None)
            return
        if self.cover is None or self.cover in fallen or self.cover == role and math.dist(pos[role], bag) >= RUN_BAG:
            self.cover = min((r for r in FIELD_ROLES if r not in (role, "catcher") and r not in fallen),
                             key=lambda r: math.dist(pos[r], bag), default=role)    # none up: it runs it over
        if role != self.cover and self.cover in self.recv:
            pass                                             # its catch's glove still coming back (receives)
        elif role != self.cover and self.first_taken(bag, throw=True):
            self.cover_move(pos, BP.cover_wait(tactics.base_xy(geo, 1)), WAIT_FACE)   # the runner still on the bag: beside it
        elif role != self.cover:
            self.cover_move(pos, *cover_spot(pos[role]))   # on the bag now, facing the holder
        if math.dist(pos[role], bag) < RUN_BAG or role == self.cover:
            if math.dist(pos[role], bag) > ARRIVE:           # runs the ball to the bag; on it, stands still
                self.move(role, bag, None)
            return
        if self.OPEN and self.lv.get("throw") == "quick":   # the quick throw (throwing.quick_throw): its own way
            return self.quick_throw(role, pos, bag)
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
        if not self.steady(role, THROW_STILL, THROW_N) or (m.k - self.moved.get(role, -10 ** 9)) * DT < SETTLE_S:
            if self.moves.get(role) is not None and self.moves[role][1] is None:
                self.move(role, pos[role], W.team.heading(i))   # walking the ball in: within reach, it stops
            return                                           # about still (its turn done) for the throw
        if math.dist(pos[self.cover], cover_spot(pos[role])[0]) > ARRIVE or \
                math.hypot(*W.team.vel(R_OF[self.cover])) > STILL_MPS:
            return                                           # the coverer set on the bag first (gloving a throw
                                                             # as it walked, it fell)
        sp, el, az = throw
        d = math.dist(to, pos[role])
        self.act_for(role, {"type": "throw", "entity": role, "speed": sp, "elevation": el, "azimuth": az}, THROW_S)
        self.ease_due[role] = m.k + round(THROW_S / DT) + simplify.steps(1.0)  # its arms back after it
        if not self.receiver(pos[role], m.k + round(THROW_S / DT)):
            self.send(glove(self.cover, (*to, CATCH_Z), (pos[role][0] - to[0], pos[role][1] - to[1], OPEN_UP * d)))
        self.thrown = True

    def quick_throw(self, role, pos, bag):
        """The holder's throw to first on the open-control arbiter: the quick throw (throwing.quick_throw, the R4
        agent's: a glove sling, its release and waist aim chosen for a catch in the air or on one hop, its aim closed at
        the drive), the when and where this team's: within QUICK_REACH of the coverer's glove (else it runs the ball
        towards the bag, and stops there for the throw), facing it (turned in place first), about still for SETTLE_S,
        the coverer set on the bag; none to be made: it runs the ball nearer (QUICK_RETRY) for another."""
        m, W = self.m, self.m.W
        i = R_OF[role]
        to, _, _ = self.bag_throw(pos[role])
        d = math.dist(to, pos[role])
        if d > QUICK_REACH or d > self.no_quick.get(role, math.inf) - QUICK_RETRY:
            self.move(role, bag, None)                   # too far (or as far as its last try): nearer first
            return
        face = math.atan2(to[1] - pos[role][1], to[0] - pos[role][0])
        if abs((face - W.team.heading(i) + math.pi) % (2 * math.pi) - math.pi) > FACE_TOL:
            self.move(role, pos[role], face, (TURN_POS_TOL, FACE_TOL / 2), hold_face=True)
            return
        if not self.steady(role, THROW_STILL, THROW_N) or (m.k - self.moved.get(role, -10 ** 9)) * DT < SETTLE_S:
            if self.moves.get(role) is not None and self.moves[role][1] is None:
                self.move(role, pos[role], W.team.heading(i))   # walking the ball in: within reach, it stops (a
            return                                              # walk never steadies: no throw, task 54)
        if math.dist(pos[self.cover], cover_spot(pos[role])[0]) > ARRIVE or \
                math.hypot(*W.team.vel(R_OF[self.cover])) > STILL_MPS:
            return
        qt, why = throwing.quick_throw(W.team, i, role, to, m.k, low=fielding.POCKET_STAND[0],   # caught standing,
                                       air=QUICK_AIR)                                           # chest high
        if qt is None:
            key = str(why).split(":")[0][:60]
            self.throws["not"][key] = self.throws["not"].get(key, 0) + 1
            self.no_quick[role] = d
            self.move(role, bag, None)                   # no quick throw from here: it runs the ball nearer
            return
        self.throws["quick"] += 1
        self.quick[role] = qt
        self.busy[role] = qt.release_k + round(QUICK_AFTER_S / DT)
        self.moves.pop(role, None)
        self.ease_due[role] = qt.release_k + simplify.steps(2.0)  # its arms back to the ready pose after the sling
        self.thrown = True
        x, y, z = qt.meet[:3]
        if not self.receiver(pos[role], qt.release_k):
            self.send(glove(self.cover, (x, y, max(z, fielding.POCKET_STAND[0])), (pos[role][0] - x, pos[role][1] - y,
                                                                                   OPEN_UP * d)))
        self.planned(qt)

    def planned(self, qt):
        """Its quick throw qt given (the release planned: QuickThrow.release); PeerTeam's sight follows it from
        there."""

    def flight_rows(self):
        """The loose ball's flight from now as rows (t s from now, x, y, z, hops) for its receivers, or None (then
        ball(): the platform's team's true state)."""
        return None

    def quick_steps(self):
        """Each control step, every quick throw under way: what it sends now (QuickThrow.step: the throw, its aim at
        the drive, the aim kept on to the release)."""
        m = self.m
        for role, qt in list(self.quick.items()):
            i = R_OF[role]
            if m.k > qt.release_k + 2 or m.W.fallen(i):
                del self.quick[role]
                continue
            cmd = qt.step(m.k, m.W.team.heading(i))
            if cmd is not None:
                self.do(cmd)

    def receive(self):
        """The coverer meeting our throw: its glove's pocket to the point of the ball's flight (as the team knows it;
        throwing._flights: drag, lift, one hop) within its standing reach (QUICK_ACROSS across, from the standing
        glove's lowest, fielding.POCKET_STAND, up to the air's AIR_Z: the quick throw chosen for it, low) nearest its
        ready pocket, open against it; the table throw's meet without a hop."""
        W = self.m.W
        if self.cover in self.recv:                     # its receiver's (receives)
            return
        if not (self.OPEN and self.lv.get("throw") == "quick"):
            self.send(meet(self.geo, W, self.cover, ball=self.ball()))
            return
        p, v, w = self.ball()
        Fl = throwing._flights(np.asarray(p, float)[None], np.asarray(v, float)[None], np.asarray(w, float)[None])[0]
        Fl = Fl[~np.isnan(Fl[:, 1])]
        i = R_OF[self.cover]
        (cx, cy), h = W.team.pos(i), W.team.heading(i)
        fx, fy, fz = poses.READY["pocket"]
        ready = np.array([cx + fx * math.cos(h) - fy * math.sin(h), cy + fx * math.sin(h) + fy * math.cos(h), fz])
        P = Fl[:, 1:4]
        ok = (P[:, 2] >= fielding.POCKET_STAND[0]) & (P[:, 2] <= throwing.AIR_Z[1]) & \
            (np.hypot(P[:, 0] - cx, P[:, 1] - cy) <= QUICK_ACROSS)
        if not ok.any():
            return
        j = int(np.flatnonzero(ok)[np.argmin(np.linalg.norm(P[ok] - ready, axis=1))])
        pt = P[j]
        d = Fl[min(j + 1, len(Fl) - 1), 1:4] - Fl[max(j - 1, 0), 1:4]
        self.send(glove(self.cover, pt, -d))

    def receiver(self, frm, release_k: int, role=None) -> bool:
        """The coverer's (or role's: a fly ball's) catch of the ball from frm released by step release_k
        (receiving.catch_throw, on the open-control arbiter: its joints commands), built as the throw is given (it
        turns to face the thrower and plants first); False off it (the glove's reach then: receive)."""
        role = role or self.cover
        if not self.OPEN or role is None:
            return False
        i = R_OF[role]
        rc = receiving.catch_throw(self.m.W.team, i, role, self.m.k,
                                   set_height=lambda h, r=role: self.runner_height(r, h), face_from=frm)
        self.recv[role] = [rc, release_k + round(RECV_LATE_S / DT)]
        self.k_free = None
        self.reach.stop(i)                              # its own glove's reach, if any, ended (its catch: the
                                                        # receiver's)
        self.moves.pop(role, None)
        self.sent.pop(role, None)
        self.throws["received" if role == self.cover else "fly"] += 1
        return True

    def fly(self, free, pos, bag, br) -> bool:
        """A batted ball in the air (fly_catch): the free fielder soonest under it (on foot at its level's caps:
        race_s) walks to its spot facing the ball's way in; there (FLY_NEAR) or FLY_RECV_S before the ball, stopped,
        then its catch (receiver: in the air, or on the hop) once slower than FLY_STILL or FLY_LAST_S before it; the
        coverer to first meanwhile. False: none can be there (the chase's)."""
        role = next(iter(self.recv), None)
        if role is not None and role != self.cover:
            return True                                  # its catch under way (receives)
        plan = self.fly_catch(free)
        if plan is None:
            return False
        role, t, spot, face = plan
        self.chaser = role
        if self.cover is None or self.cover == role:
            self.cover = min((r for r in free if r not in (role, "catcher")), key=lambda r: math.dist(pos[r], bag),
                             default=None)
        if self.cover is not None and br is not None and not self.first_taken(bag) and self.cover not in self.recv:
            self.cover_move(pos, *cover_spot(pos[role]))
        near = math.dist(pos[role], spot) < FLY_NEAR
        if not (near or t <= FLY_RECV_S):
            self.flying.pop(role, None)
            self.move(role, spot, face, MOVE_TOL)
            return True
        if role not in self.flying:
            self.stop(role)
            self.flying[role] = self.m.k
            return True
        if math.hypot(*self.m.W.team.vel(R_OF[role])) < FLY_STILL or t <= FLY_LAST_S:
            self.receiver(self.ball()[0][:2], self.m.k, role)
        return True

    def fly_catch(self, free) -> tuple | None:
        """A fly ball's catch: (role, t s from now, the spot (x, y) to stand at, the facing) for the free fielder
        soonest there of those that can be (race_s within the time; the chaser kept while it can), the ball coming down
        through FLY_Z (its flight: receiving.predict, before its first landing) inside the fence; or None."""
        p, v, w = self.ball()
        if p[2] < FLY_Z[0] or not free:
            return None
        tr = receiving.predict(p, v, w, t_max=FLY_T, h=0.02)
        tr = tr[tr[:, 4] == 0]
        down = np.flatnonzero((tr[1:, 3] < tr[:-1, 3]) & (tr[1:, 3] <= FLY_Z[1]) & (tr[1:, 3] >= FLY_Z[0])) + 1
        if not len(down):
            return None
        j = int(down[-1])                                # the lowest: the most time
        t, x, y = (float(c) for c in tr[j, :3])
        if math.hypot(x, y) > self.geo["fence"] - 1.0:
            return None
        vx, vy = tr[j, 1:3] - tr[j - 1, 1:3]
        face = math.atan2(-vy, -vx)
        fwd, left = FLY_POCKET
        spot = (x - fwd * math.cos(face) + left * math.sin(face), y - fwd * math.sin(face) - left * math.cos(face))
        need = {r: self.race_s(xy, spot) for r, xy in free.items()}
        role = min(need, key=need.get)
        if self.chaser in need and (need[self.chaser] <= t or self.chaser in self.flying):
            role = self.chaser                           # the chaser keeps it while it makes it
        if need[role] > t and role not in self.flying:
            return None
        return role, t, spot, face

    def receives(self):
        """Each control step, every receiver under way (receiver): its command now (Receiver.step: the ball as the
        team knows it once it has left the hand THROW_SEEN steps, the glove holding it). One done, its robot down, or
        the ball still in the thrower's hand RECV_LATE_S past the release ends (its held legs back to the walker);
        the ball not caught, no throw on its way (field: a chase again). PeerTeam: its sight's flight from now
        (flight_rows) instead, once it has one."""
        m, W = self.m, self.m.W
        h = W.hands.holder
        self.k_free = None if h is not None else m.k if self.k_free is None else self.k_free
        for role, (rc, late) in list(self.recv.items()):
            i = R_OF[role]
            held = h == (i, "glove")
            if held and not rc.caught:
                self.throws["caught" if role == self.cover else "fly_caught"] += 1
            stuck = h is not None and not held and m.k > late
            if h is None and m.k > late and not rc.done and self.gone_by(i):
                cmd = rc.gone(m.k)                       # missed (or no catch point chosen): its glove back, and
                if cmd:                                  # the ball chased again (field)
                    self.do(cmd)
                self.thrown = False
            if rc.done or W.fallen(i) or stuck:
                del self.recv[role]
                if stuck and rc.held is not None:
                    self.do({"type": "joints", "entity": role, "walk": [0.0, 0.0, 0.0]})
                if h is None:
                    self.thrown = False
                continue
            seen = h is None and m.k - self.k_free >= self.THROW_SEEN
            rows = self.flight_rows() if h is None else None
            if rows is not None:
                cmd = rc.step(m.k, track=rows if len(rows) > 1 else None, holding=held)
            else:
                cmd = rc.step(m.k, ball=self.ball() if seen else None, holding=held)
            if cmd:
                self.do(cmd)

    def gone_by(self, i) -> bool:
        """Has the loose ball gone by robot i (GONE_M past its pelvis and going away, or still on the ground there)?"""
        p, v, _ = self.ball()
        d = np.asarray(p[:2], float) - np.asarray(self.m.W.team.pos(i), float)
        if float(np.linalg.norm(v)) < GONE_STILL:
            return p[2] < 0.15 and float(np.hypot(*d)) > fielding.POCKET_STAND[0]
        return float(np.hypot(*d)) > GONE_M and float(d @ np.asarray(v[:2], float)) > 0.0

    def clear_paths(self, pos, idle):
        """Fielders with nothing to do (idle) out of the other side's runners' ways: one within CLEAR_M of the way from
        a runner off its base to its next base, ahead of it, steps out square to that way to CLEAR_M + CLEAR_OUT, on
        its own side (a fielder neither holding nor fielding the ball that impedes a runner obstructs it: OBR 6.01(h),
        Definitions: Obstruction); one in two runners' ways, out of the nearer one's (one move a step)."""
        m = self.m
        ways = [(self.runner_xy(m.slots[r["rid"]]), F.base_xy(r["base"] + 1)) for r in m.game.runners()
                if not r["on_base"] and r["base"] < rules.HOME and r["rid"] in m.slots]
        for role, to in BP.clear_spots(pos, idle, ways).items():       # builtin_players.clear_spots (the reference's
            self.move(role, to, None)                                   # idle fielders step out there too)

    def cover_move(self, pos, to, face):
        """The coverer to `to` facing `face`, unless its walk there crosses the way of a runner bound for second or
        beyond (yield_spot): then it waits off that way on its own side and crosses behind the runner once it has
        passed. (The first baseman's station is behind the first-second path; walking from it to the bag or beside
        it, it ran into the runner from first (L3 s34's repro): in 26 of the level's 29 obstruction awards of round 6
        the coverer stood within 0.6 m of that path, OBR 6.01(h). A fielder gives a runner the base path unless it
        holds the ball or fields it: OBR Definitions, Obstruction.)"""
        spot = self.yield_spot(pos[self.cover], to)
        if spot is None:
            self.move(self.cover, to, face)
        else:
            self.move(self.cover, spot, None)

    def yield_spot(self, p, q):
        """Where a fielder walking from p to q waits for a runner bound for second or beyond (off its base, or forced
        off it): builtin_players.yield_spot, the runner where runner_xy puts it. The batter-runner's way to first is
        not: the coverer takes the bag for a throw there (first_taken)."""
        m = self.m
        ways = [(self.runner_xy(m.slots[r["rid"]]), F.base_xy(r["base"] + 1)) for r in m.game.runners()
                if 1 <= r["base"] < rules.HOME and r["rid"] in m.slots and not (r["on_base"] and not r["forced"])]
        return BP.yield_spot(p, q, ways, self.geo["walk"])

    def runner(self, role):
        """role's runner policy while it has the legs, or None."""
        i = R_OF[role]
        team = self.m.W.team
        return team.arbs[i].rig.policy if team.walker_on[i] == "run" and team.arbs[i].owner["legs"] == "walk" else None

    def stagger(self, role) -> bool:
        """Is role not ready to crouch for a scoop: on the runner? Its crouch from the runner (lowered to LOWER_H or
        not) turned it 0.19 rad on average, spread 0.15 rad, and 3 of 4 of its scoops missed (the ball turned out of
        the left arm's reach); from FALCON's squared stance the turn is CROUCH_TURN's, spread 0.05 rad (task 54,
        11-03: 37 and 51 crouches). The scoop squares it on FALCON first (prep)."""
        return self.runner(role) is not None

    def prep(self, role) -> tuple[dict, float]:
        """The act readying role for a scoop's crouch and its time (stagger): its feet squared on FALCON."""
        return {"type": "square", "entity": role}, SQUARE_S

    def runner_height(self, role, h=None):
        """role's runner's pelvis height command (v2; None: the nominal walking height)."""
        team = self.m.W.team
        i = R_OF[role]
        pol = team.arbs[i].rig.policy if team.walker_on[i] == "run" else None
        if pol is not None and getattr(pol, "height_nominal", None) is not None:      # a command (submit)
            self.submit({"type": "height", "entity": role, "height": h},
                        lambda c: pol.set_height(pol.height_nominal if c["height"] is None else c["height"]))

    def first_taken(self, bag, throw: bool = False) -> bool:
        """Is a runner of the other side still at first base, or the batter-runner about to reach it with no throw
        on its way or to come (throw: a teammate holds the ball to throw it there; the coverer on the bag would run
        into it: obstruction)? (The sight team's batter-runner is RUNNER_GUESS from the contact on, ahead of the
        players' walker by 1-2 m: the coverer stepped off as the holder turned to throw, and the throw waited for it.)"""
        m = self.m
        starts = {r["rid"]: r["start"] for r in m.game.runners()}
        for rid, s in m.slots.items():
            d = math.dist(self.runner_xy(s), bag)
            if starts.get(rid, 0) >= 1 and d < FIRST_TAKEN or starts.get(rid) == 0 and d < RUNNER_CLOSE and \
                    not (self.thrown or throw):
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
        if "rejected" not in self.do({**cmd, "entity": "catcher"}):
            self.busy["catcher"] = m.k + len(cmd["q"])

    def race_s(self, frm, to) -> float:
        """s a fielder at frm takes on foot to `to` at its level's fielding speed (field_speed), its start and stop."""
        return math.dist(frm, to) / field_speed(self.level) + RACE_LAG_S

    def batter_runner(self):
        """The batter-runner still short of first base: (its lineup id, its slot), or None."""
        m = self.m
        r = next((r for r in m.game.runners() if r["start"] == 0 and r["base"] == 0), None)
        if r is None or r["rid"] not in m.slots:
            return None
        return r["rid"], m.slots[r["rid"]]

    def bag_throw(self, frm) -> tuple:
        """A throw to first from frm: the coverer's glove on the bag (cover_spot) held out towards frm, the speed
        (throw_speed) and the facing it throws from (tactics.throw_heading)."""
        bag = cover_spot(frm)[0]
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
        THROW_EL: (speed, elevation, azimuth), or None (at once for a target outside the table's directions:
        THROW_AZ_OUT)."""
        T = throwing.TABLES["fielder"]
        rel, head = throwing.stacked(T)[0][:, 3], math.atan2(to[1] - frm[1], to[0] - frm[0])
        lo, hi, r = float(rel.min()), float(rel.max()), (math.degrees(head - facing) + 180.0) % 360.0 - 180.0
        if math.dist(frm, to) > THROW_AZ_NEAR and not lo <= r <= hi and \
                min((lo - r) % 360.0, (r - hi) % 360.0) > THROW_AZ_OUT:
            return None                                  # its direction outside the table's (THROW_AZ_OUT)
        for speed in [s for s in THROW_SPEEDS if s >= speed]:
            if throw_carry(speed + 0.5) + CARRY_MARGIN < math.dist(frm, to):
                continue                                 # it cannot carry that far (speed + 0.5: the clip below)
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
        """Where on the ground a ball is now for a fielder's scoop to take it at the middle of its reach (reach_offset)
        where it stands now."""
        i = R_OF[role]
        (x, y), h = self.m.W.team.pos(i), self.m.W.team.heading(i)
        f, s = self.reach_offset(role)
        return x + f * math.cos(h) - s * math.sin(h), y + f * math.sin(h) + s * math.cos(h)

    def reach_offset(self, role) -> tuple[float, float]:
        """Forward and left of role's pelvis now, the ball that its scoop takes at the middle of its reach (geo
        scoop_reach, the crouched pelvis's): crouched, that middle; standing, the crouch's turn and sit back undone
        (CROUCH_TURN, CROUCH_BACK)."""
        f, s = self.geo["scoop_reach"]
        W, i = self.m.W, R_OF[role]
        if fielding.crouched(float(W.data.qpos[W.team.rigs[i].fqadr + 2])):
            return f, s
        a = CROUCH_TURN
        return f * math.cos(a) - s * math.sin(a) - CROUCH_BACK, f * math.sin(a) + s * math.cos(a)

    def eases(self):
        """A thrower's waist and arms eased back to the ready pose over EASE_S from its throw's last row (a fielder's
        throw stands on the walker; left at the throw's finish, across the body, runner v2 fell standing in 9 of 240
        throws, eased in 1: screen/throwfall.py): sent once its throw's rows are under way, to start at their end."""
        m = self.m
        for role, by in list(self.ease_due.items()):
            i = R_OF[role]
            end = skills.motion_end(m.W.team, i)
            if end is None:
                if m.k > by or m.W.fallen(i):
                    del self.ease_due[role]
                continue
            k_end, q_end = end
            if k_end - m.k > 2:
                continue
            del self.ease_due[role]
            rows = fielding.ease(np.asarray(q_end, float), np.asarray(R.READY[R.PITCHER], float), EASE_S)[1:]
            low = m.W.team.lower(i, {"goal": None, "face": None, "wait": False, "rows": rows, "k0": int(k_end),
                                     "now": q_end})
            self.do({**low, "entity": role})

    def act_for(self, role, cmd, seconds: float):
        """A skill that takes `seconds` (a scoop, a throw): sent, the role left alone meanwhile."""
        self.send(cmd)
        self.busy[role] = self.m.k + round(seconds / DT)
        self.moves.pop(role, None)

    def scoop(self, role, xy) -> bool:
        """role's scoop of the ball at xy (skills: crouched, the glove down), its walk stopped first (stop); the
        crouch has the legs: the runner's height back to its nominal. Standing, only once poised (else nothing sent:
        False)."""
        i = R_OF[role]
        if not fielding.crouched(float(self.m.W.data.qpos[self.m.W.team.rigs[i].fqadr + 2])):
            rolling = math.hypot(*self.ball()[1][:2]) > SLOW_BALL
            if not self.poised(role) or not rolling and not self.settled(role):
                return False
            self.stop(role)                              # (crouched already: the scoop's reach only, legs kept)
        self.settling.pop(role, None)
        self.scooped[role] = self.m.k
        self.act_for(role, {"type": "scoop", "entity": role, "x": float(xy[0]), "y": float(xy[1])},
                     self.geo["scoop_s"])
        self.runner_height(role)
        return True

    def poised(self, role) -> bool:
        """Is standing role balanced for a crouch: its centre of mass's capture point along its heading (the centre of
        mass ahead of the ankles' middle plus its forward speed times sqrt(z / g)) at least CROUCH_CP? (The crouch
        sits the hips back: from a backward drift with the centre of mass over the ankles, at -0.034 and -0.040 m, it
        sat down; at 0.0 and +0.07 m it held: round 4's scoop falls, 5 of 9, screen probe of L3 s3, s13, s15.)"""
        W, i = self.m.W, R_OF[role]
        team = W.team
        h = team.heading(i)
        u = np.array([math.cos(h), math.sin(h)])
        com = np.asarray(W.data.subtree_com[team.rigs[i].base_body][:3], float)
        ahead = float((com[:2] - team.feet_xy(i)) @ u)
        vf = float(np.asarray(team.vel(i)[:2], float) @ u)
        return ahead + vf * math.sqrt(max(com[2], 0.1) / 9.81) >= CROUCH_CP

    def note_restless(self):
        """Each control step of a play: the step each fielder last moved faster than CROUCH_STILL (m/s, rad/s) or
        had its legs off its walker (settled)."""
        team, k = self.m.W.team, self.m.k
        for r in FIELD_ROLES:
            i = R_OF[r]
            if math.hypot(*team.vel(i)) > CROUCH_STILL[0] or abs(team.turn_rate(i)) > CROUCH_STILL[1] or \
                    team.arbs[i].owner["legs"] != "walk":
                self.restless[r] = k

    def settled(self, role) -> bool:
        """Has standing role been still (CROUCH_STILL) on its walker for CROUCH_SETTLE_S? (A ball at rest: round 9's
        crouches sent as it slowed through the gates' speed, 0.3 m/s 0.1-0.2 s before, or 0.1 s after a stand gave
        the legs back, tipped it forward: 3 of its 4 scoop falls.)"""
        return (self.m.k - self.restless.get(role, -10 ** 9)) * DT >= CROUCH_SETTLE_S

    def settle(self, role, ball):
        """A ball at rest about role's scoop's reach (SETTLE_NEAR): the ball brought to the reach's middle by a turn
        in place (the navigator's, as a holder turns to throw) once it is the reach's distance away (within
        SETTLE_RING), else by a short move to the spot facing that way (no move restarted for less than SETTLE_TOL:
        each restarts the walk; the runner's small moves and stops sway 0.1-0.3 m/s, its heading drifts: a chaser
        left to settle at a fixed spot circled the ball for seconds); within IN_REACH: stopped, about still
        (SETTLE_STILL), lowered (v2: prep), then the scoop at the ball; down with it out of reach: up first."""
        W = self.m.W
        i = R_OF[role]
        if self.low(role, lambda z: z < LOW_Z):              # down, the ball out of its scoop's reach: up first
            self.settling.pop(role, None)
            self.act_for(role, {"type": "stand", "entity": role}, STAND_BUSY)
            return
        if W.team.arbs[i].owner["legs"] != "walk":           # its legs not the walker's (being handed back): waits
            return
        (x, y), h = W.team.pos(i), W.team.heading(i)
        f0, l0 = self.reach_offset(role)
        face = math.atan2(ball[1] - y, ball[0] - x) - math.atan2(l0, f0)   # the ball at the reach's bearing
        if math.dist(self.scoop_reach(role), ball) <= IN_REACH:
            if self.settling.get(role) != "stop":
                self.stop(role)
                self.settling[role] = "stop"
            if self.steady(role, SETTLE_STILL):
                if self.stagger(role):
                    self.act_for(role, *self.prep(role))     # lowered (v2) first
                elif self.scoop(role, ball):
                    self.down[role] = tuple(ball)
            return
        if self.settling.get(role) == "stop":
            self.moves.pop(role, None)                       # stopped: a move afresh
        self.settling[role] = "move"
        if abs(math.dist((x, y), ball) - math.hypot(f0, l0)) <= SETTLE_RING:
            self.move(role, (x, y), face, (TURN_POS_TOL, SETTLE_TOL[1]), hold_face=True)   # turned in place
        else:
            spot = (ball[0] - f0 * math.cos(face) + l0 * math.sin(face), ball[1] - f0 * math.sin(face) -
                    l0 * math.cos(face))
            self.move(role, spot, face, SETTLE_TOL, hold_face=True)

    def to_falcon(self, role, ball, t: float, rolling: bool) -> bool:
        """The last metre to a ball on the ground on FALCON (the players' walker: its small moves track well, the
        runner's barely move and drift): a chaser on the runner, its scoop's reach within FINE_M of the ball's point
        (a rolling one's FINE_T away or more), slowed to HAND_V (turning slower than HAND_W), is stopped; steady
        (HAND_STILL for HAND_N plans: the square holds its legs where they are, held mid-step it toppled; the runner
        stopped still sways 0.1-0.4 m/s) within HAND_WAIT_S, its legs to FALCON (skills square), else the runner's own
        way in for HAND_RETRY_S, then again; its moves near there keep FALCON (move: walker "stand"), its scoop's stand
        hands the legs back to the runner. Did it act (or wait)?"""
        team, i, k = self.m.W.team, R_OF[role], self.m.k
        if team.walker_on[i] != "run" or team.arbs[i].owner["legs"] != "walk" or self.low(role, lambda z: z < LOW_Z):
            return False
        h = self.handing.get(role)
        if h == "done" or isinstance(h, tuple) and k < h[1] or math.dist(self.scoop_reach(role), ball) > FINE_M or \
                rolling and t < FINE_T:
            return False
        if h is None or isinstance(h, tuple):
            if math.hypot(*team.vel(i)) > HAND_V or abs(team.turn_rate(i)) > HAND_W or \
                    team.steadiness(i)[0] > HAND_TILT:
                return False
            self.stop(role)
            self.handing[role] = k
            return True
        if not self.steady(role, HAND_STILL, HAND_N) or team.steadiness(i)[0] > HAND_TILT:
            if (k - h) * DT <= HAND_WAIT_S:
                return True
            self.handing[role] = ("off", k + round(HAND_RETRY_S / DT))   # not steady: the runner's own way in a while
            return False
        self.handing[role] = "done"
        self.sent.pop(role, None)
        self.act_for(role, {"type": "square", "entity": role}, HAND_S)
        return True

    def steady(self, role, lim, n_min: int | None = None) -> bool:
        """Is role still (slower than lim: m/s, rad/s) now and at n_min plans running (default: STEADY_N on FALCON,
        whose stepping sways the pelvis: a scoop sent at a still moment crouched it mid-step and it fell; 1 on the
        runner)?"""
        team, i, k = self.m.W.team, R_OF[role], self.m.k
        now = math.hypot(*team.vel(i)[:2]) < lim[0] and abs(team.turn_rate(i)) < lim[1]
        k_last, n = self.calm.get(role, (None, 0))
        if k_last != k:
            n = (n + 1 if k_last is not None and k - k_last <= REPLAN else 1) if now else 0
            self.calm[role] = (k, n)
        n_min = n_min or (STEADY_N if team.walker_on[i] == "stand" else 1)
        fresh = team.walker_on[i] == "stand" and (k - self.moved.get(role, -10 ** 9)) * DT < FALCON_SETTLE_S
        return now and n >= n_min and not fresh          # (a move just sent: FALCON about to step; a scoop's crouch
                                                         # 0.2 s after one, it walked into it at 0.5 m/s and fell)

    def stop(self, role):
        """role's walk stopped where it is, now: a move would wait for a motion under way to end (skills move: a
        throw's or an ease's rows) and a crouch's plan sent after it drops only its plan part (waiting.later), so its
        walk took the legs mid-crouch (the runner stood it up hard, it toppled); a walk sent now drops it."""
        self.moves.pop(role, None)
        self.sent.pop(role, None)                        # (its next act sent whatever it sent before)
        self.do({**self.m.W.team.lower(R_OF[role], {"goal": None, "face": None, "wait": False, "rows": None}),
                 "entity": role})

    def move(self, role, xy, face, tol=None, hold_face=False):
        """A move, sent again only if its point or facing changed by tol (m, rad; MOVE_TOL: each move restarts the
        walk); hold_face: facing `face` all the way (a chaser comes in facing the ball, turning as it walks: no turn on
        the spot, which the walk's last metre, kept on its heading, otherwise leaves for there). One a robot a control
        step: a later one that step is not sent (its arbiter takes one plan per 20 ms; refused, it was still kept as
        sent, so the robot was never sent there: a coverer left off its base for a second or more, 11-01)."""
        if self.moved.get(role) == self.m.k:
            return
        last, tol = self.moves.get(role), tol or MOVE_TOL
        if last is not None and math.dist(last[0], xy) < tol[0] and (
                face is None and last[1] is None or face is not None and last[1] is not None and
                abs((face - last[1] + math.pi) % (2 * math.pi) - math.pi) < tol[1]):
            return
        self.moves[role], self.moved[role] = (tuple(xy), face), self.m.k
        d = math.dist(self.m.W.team.pos(R_OF[role]), xy) if role in R_OF else 0.0
        if d > NEAR_SPOT:
            self.runner_height(role)                     # a walk: the runner's walking height (v2)
        fine = role in R_OF and self.m.W.team.walker_on[R_OF[role]] == "stand" and d < FALCON_KEEP   # FALCON's last
                                                         # metre (to_falcon)
        self.send({"type": "move", "entity": role, "x": float(xy[0]), "y": float(xy[1]), "face": face,
                   "speed": field_speed(self.level) if role in R_OF else RUNNER[self.level][0],
                   "hold_face": hold_face and face is not None, "at_once": True,
                   **({"walker": "stand"} if fine else {})})


@functools.cache
def shade_spot(a: float) -> tuple[float, float]:
    """The shaded centre fielder's station on the angle a (rad from the centre line): SHADE_R from home, or nearer home
    on that line until SHADE_CLEAR from the base paths (at SHADE_R on 18.29 m bases it stood on the second-third
    path, 0.6 m the rule's: its align refused, task 54 11-03)."""
    r = SHADE_R
    while r > F.MIN_HOME and (F.station_problem(r * math.cos(a), r * math.sin(a)) is not None or min(
            F._to_segment((r * math.cos(a), r * math.sin(a)), F.base_xy(b), F.base_xy(b + 1)) for b in range(4))
            < SHADE_CLEAR):
        r -= 0.25
    return r * math.cos(a), r * math.sin(a)


def swing_aims() -> tuple[np.ndarray, np.ndarray]:
    """The swings a batter aims (batting.targets: n x 2, height and y) and their barrels at the contact (batting.bat_at
    at BARREL_S: n x len(BARREL_S) x 3)."""
    T = batting.targets()
    return np.asarray(T, float), np.array([batting.bat_at(h, y, BARREL_S) for h, y in T])


def swing_meet(p, v, w, first=None) -> tuple[float, float, float, float] | None:
    """The swing that meets the pitch (now at p with velocity v and spin w): of the swing targets (swing_aims, and
    `first`: the sweet spot's own aim, height and y), the one whose barrel the pitch passes nearest as the bat is at its
    contact (within MEET_OK, the nearer its sweet spot: MEET_SWEET), as (s from now to its contact: the pitch at that
    point of the barrel, height, y, the pitch's distance from the barrel's axis there m); None if no barrel is on the
    pitch's way. A pitch beyond the sweet spots' reach (the zone's outer edge, its bottom: their contacts span y -0.12
    to 0.14 m, z 0.40 to 0.68 m) is met by the barrel towards the tip, which runs out and down from it."""
    T, P = swing_aims()
    if first is not None:
        T = np.vstack([np.asarray(first, float)[None], T])
        P = np.concatenate([batting.bat_at(*first, BARREL_S)[None], P])
    tr = BL.track(p, v, w, x_end=float(P[..., 0].min()) - 0.01, h=0.002)
    x = tr[::-1, 1]                                                     # rising
    ok = (P[..., 0] >= x[0]) & (P[..., 0] <= x[-1])                     # on the pitch's way (not past it, not after it
    if len(tr) < 2 or not ok.any():                                     # lands)
        return None
    yb, zb, tb = (np.interp(P[..., 0], x, tr[::-1, c]) for c in (2, 3, 0))
    d = np.where(ok, np.hypot(yb - P[..., 1], zb - P[..., 2]), np.inf)
    i, j = np.unravel_index(int(np.argmin(np.maximum(d, MEET_OK) + MEET_SWEET * np.abs(BARREL_S)[None])), d.shape)
    return float(tb[i, j]), float(T[i, 0]), float(T[i, 1]), float(d[i, j])


def cover_spot(frm) -> tuple[tuple[float, float], float]:
    """Where the coverer stands on first base facing a thrower (or the ball's holder) at frm: builtin_players.cover_spot
    (the reference's coverer stands there too)."""
    return BP.cover_spot(F.base_xy(1), frm)


def facing_next(b: int) -> float:
    (x0, y0), (x1, y1) = F.base_xy(b), F.base_xy(b + 1)
    return math.atan2(y1 - y0, x1 - x0)


def glove(role, xyz, face) -> dict:
    """The glove act: role's pocket to xyz, its opening facing along `face` (left to the skill if it is about 0)."""
    cmd = {"type": "glove", "entity": role, "x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}
    n = float(np.linalg.norm(face))
    return cmd if n < 1e-3 else {**cmd, "face": [round(float(x) / n, 4) for x in face]}


@functools.cache
def table_reach() -> tuple[float, float, float]:
    """The fielder's table's farthest release point from the pelvis (m), its highest release (m) and its fastest
    spin (rad/s)."""
    S = throwing.stacked(throwing.TABLES["fielder"])[0]
    return (float(np.hypot(S[:, 4], S[:, 5]).max()), float(S[:, 6].max()),
            float(np.linalg.norm(S[:, 8:11], axis=1).max()))


def throw_carry(v0: float) -> float:
    """The farthest (m) from the thrower's pelvis a throw at most v0 fast and rising at most THROW_EL from the
    table's highest release passes CATCH_Z high coming down: a bound (no drag; the lift's largest push, c_lift at
    most 0.09 + 0.6 s with the table's fastest spin, taken against gravity and forward at once; the farthest
    release point added)."""
    off, z0, w_max = table_reach()
    a = BL.K_LIFT / BL.MASS * (0.09 * v0 * v0 + 0.6 * BL.RADIUS * w_max * v0)
    g, e = 9.81 - a, math.radians(THROW_EL)
    vx, vz = v0 * math.cos(e), v0 * math.sin(e)
    disc = vz * vz - 2.0 * g * (CATCH_Z - z0)
    if disc < 0:
        return off
    t = (vz + math.sqrt(disc)) / g
    return off + vx * t + 0.5 * a * t * t


_AIMS: dict = {}                                 # aim_throw's answers by their arguments' exact bits (throw_for's
                                                 # rounds ask the same again once its release settles)


def aim_throw(at, to, speed: float, spin, facing: float) -> tuple[float, float]:
    """(elevation, azimuth) deg of a throw released at `at` (world) at `speed` with its release's spin (rad/s in the
    thrower's frame: forward, left, up; a fielder's side-arm throw's lift drops it half a metre over 6 m) passing `to`:
    its flight (ball.track: drag and lift) bisected on the elevation, then its azimuth turned by the miss across, twice
    more."""
    key = np.array([*at, *to, speed, *spin, facing], float).tobytes()
    got = _AIMS.get(key)
    if got is None:
        if len(_AIMS) >= 256:
            _AIMS.clear()
        got = _AIMS[key] = _aim_throw(at, to, speed, spin, facing)
    return got


def _aim_throw(at, to, speed: float, spin, facing: float) -> tuple[float, float]:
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
            p = BL.beyond(at, v, w, at, dist, x_end=-1e9)
            lo, hi = (el, hi) if p is None or p[2] < to[2] else (lo, el)
        if p is None:
            break
        az += goal - math.atan2(p[1] - at[1], p[0] - at[0])      # the curve's miss across, turned away
    return el, math.degrees(az)


def meet(geo, W, role, low: float | None = None, x_max: float | None = None, ball=None) -> dict | None:
    """The glove act meeting a ball in the air (a throw, a pitch): role's pocket to the point of its flight (ball.track,
    with its spin: the throw's lift moves it by a pocket's size) within its standing reach (down to `low` if given)
    nearest its ready pocket, open against the ball (ball: its (position, velocity, spin) as known, default the
    world's); with x_max (the catcher: behind the swing) only points with x
    up to it, and None if there is none."""
    lo, hi = geo["pocket_stand"]
    lo = lo if low is None else low
    i = R_OF[role]
    (cx, cy), h = W.team.pos(i), W.team.heading(i)
    fx, fy, fz = poses.READY["pocket"]
    ready = (cx + fx * math.cos(h) - fy * math.sin(h), cy + fx * math.sin(h) + fy * math.cos(h), fz)
    p, v, w = ball if ball is not None else (W.ball_pos(), W.ball_vel(), W.ball_spin())
    pts = [(x, y, z) for _, x, y, z in BL.track(p, v, w, x_end=-5.0)
           if lo <= z <= hi and math.dist((x, y), (cx, cy)) <= geo["reach"] and (x_max is None or x <= x_max)]
    if not pts and x_max is not None:
        return None
    x, y, z = min(pts, key=lambda q: math.dist(q, ready), default=ready)
    return glove(role, (x, y, z), -np.asarray(v, float))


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
EASE_S = 0.8                                    # s: a thrower's waist and arms back to the ready pose (eases)
FAST_REFINE = 6                                 # FastReach's iterations with the self-collision avoidance
REPITCH_AFTER = simplify.steps(0.5)             # control steps past its plan's step: a pitch not taken by then is sent again
REPITCH_LEAD = simplify.steps(1.0)              # control steps: each try's plan this much later than the last's (its
                                                # reply as late again still before its step)
REPITCH_S = 3.0                                 # s: a pitch's plan to its release and more (a try only with the time)
AIM_SNAP = (0.04, 0.02)                         # m, rad: a pitcher this near its settled pose aims from that pose (its
                                                # crossings flown before the match; throwing.CROSS_NEAR's 1 cm, 0.002
                                                # rad: the held stance sways past it, and a pose not flown costs 2.6 s
                                                # of the world's step)
QUICK_REACH = 14.5                              # m: a holder this near the coverer's glove throws (quick_throw: one hop
                                                # caught 90 % up to 14.5 m, R4's throw study), farther it runs it in
QUICK_RETRY = 2.0                               # m: a quick throw that failed tried again only this much nearer
QUICK_AFTER_S = 0.3                             # s: the thrower left alone this long after its release
COVER_FOOT, FOOT_Y = BP.COVER_FOOT, BP.FOOT_Y   # m: shared with the reference (builtin_players.cover_spot)
QUICK_AIR = (0.8, 1.25)                         # m: the quick throw in the air chosen for the coverer's chest (its
                                                # receiver at first, runner legs: air 0.7-1.0 m caught 6 of 8, below
                                                # 0.7 m 1 of 4: screen/receive.py; a throw at 0.3-0.5 m hit the turf)
GONE_M, GONE_STILL = 1.0, 0.5                   # m, m/s: a throw this far past its receiver and going away (or still
                                                # on the ground) has gone by: the receiver ends, the chase goes on
CLEAR_M, CLEAR_OUT = BP.CLEAR_M, BP.CLEAR_OUT   # m: shared with the reference (builtin_players.yield_spot)
RECV_LATE_S = 0.5                               # s: a receiver ends if the ball is still in the thrower's hand this
                                                # long past the throw's release (it never left)
QUICK_ACROSS = 0.7                              # m: the coverer's glove meets the throw this near its pelvis
STAND_BUSY = fielding.STAND_S + fielding.STAND_HOLD_S + 0.1   # s: a stand and its legs' release (a walk sent with it
                                                               # is refused)
TURN_POS_TOL = 0.5                              # m: a holder turning in place is not walked back for its drift
SETTLE_S = 0.8                                  # s: a holder throws no sooner after a move sent it (the walking
                                                # policy's lag: a turn starting during the throw turned it 2 m off)
FACE_TOL, TURN_STILL = 0.1, 0.1                 # rad: the holder faces its throw's heading within this; rad/s: a
                                                # chaser turning slower (and still: STILL_MPS) scoops
THROW_STILL = (0.2, 0.3)                        # m/s, rad/s: a holder this slow and turning throws (a standing G1
                                                # sways at 0.1-0.3 rad/s: a stricter gate held the throw for seconds)
THROW_N = 3                                     # plans running (steady): a gate on one moment passed between swings
                                                # of 0.6-1.6 rad/s; the throws went 0.9 m wide, or high and late
CATCH_OUT, CATCH_Z = 0.5, 1.0                   # m: the coverer's glove held out towards the thrower, its height
OPEN_UP = 0.2                                   # the coverer's glove open towards the thrower and this much up per m
RACE_S = 1.0                                    # s: a holder there this much sooner than the batter-runner (on foot at
                                                # its level's caps: race_s) walks the ball there (no throw: surer)
RACE_LAG_S = 1.1                                # s: a walk's start and stop (RUNNER_LAG: speeding up, slowing down)
SPRAY_R, SPRAY_N = 10.0, 3                      # m, balls: a batted ball this far from home counts in the spray
SHADE_R = 23.0                                  # m: the shaded centre fielder's depth (0.7 of the fence: MLB centre
                                                # fielders start 312-318 ft from home, 0.8 of a 400 ft fence; ours
                                                # shallower: its throws carry about 10 m)
SHADE_CLEAR = 1.0                               # m: its station this far from the base paths at least (the default
                                                # stations' margin: field.default_stations)
SHADE_MAX = math.radians(35)                    # its angle at most this off the centre line
FLY_Z = (0.8, 1.3)                              # m: the ball's centre this high coming down where a standing receiver
                                                # takes a fly ball (fly_catch: chest to high)
FLY_T = 4.0                                     # s: a fly ball's flight predicted this far
FLY_POCKET = (0.30, 0.15)                       # m: the catch's point ahead of and left of the pelvis (receiving
                                                # POCKET_READY, GLOVE_SIDE)
FLY_NEAR = 0.4                                  # m: a fly ball's catcher this near its spot stops there
FLY_RECV_S = 1.4                                # s: or the ball this soon down: it stops where it is
FLY_STILL = 0.3                                 # m/s: stopped this slow, its catch (receiving.catch_throw) begins
FLY_LAST_S = 0.8                                # s: or the ball this soon down
RUN_BAG = 2.5                                   # m: a holder this near first base runs the ball to it
THROW_REACH = 10.5                              # m: a holder farther from its target walks the ball nearer first (the
                                                # fielder's table's fastest, 10.5 m/s at up to 40 deg, carries ~11 m)
THROW_SPEEDS = (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.5)   # m/s: a throw to first base, the slowest the throw makes (D9:
                                                        # the faster, the more scatter; 10.5: the table's fastest)
RELEASE_Z = fielding.RELEASE_AT[2]              # m: a throw's release height, a first guess (throw_for)
THROW_EL = 40.0                                 # deg: a throw's speed the slowest that rises at most this (the
                                                # fielder's table reaches 40 deg up at 10.5 m/s: about 10 m)
THROW_AZ_OUT, THROW_AZ_NEAR = 25.0, 4.0         # deg, m: a target farther than THROW_AZ_NEAR this far outside the
                                                # fielder's table's release directions (from the facing: -71 to 151
                                                # deg) has no throw there: the release point's offset (0.74 m: 11 deg
                                                # at 4 m), aim_throw's turn for the curve and throwing.TOLERANCE's 3 deg
                                                # move the aim less; throw_for skips the search (each such search took
                                                # 0.25-0.95 s of the world's step while a holder turned: stage 6's
                                                # realtime voids)
CARRY_MARGIN = 0.1                              # m: throw_carry's bound beyond the flights' steps (ball.track's
                                                # h = 2 ms)
THROW_S = fielding.THROW_PREP_S + 0.2           # s: from the throw's send to past its release
SCOOP_V = 0.3                                   # m/s: a chaser slower than this may crouch for a ball on its way
STAGGER_M = 0.12                                # m: a stance staggered more than this is squared before a scoop (b9)
CROUCH_TURN = 0.066                             # rad: the pelvis's turn (to its left) as FALCON's squared stance
                                                # crouches, the feet planted (task 54, 11-03: 51 crouches, top level and
                                                # L3; 5.3 rad more per m of the left foot behind, unused: FALCON's
                                                # small steps as it settles change that by 2-4 cm, its point then
                                                # jumped 0.1 m and the fielder circled the ball)
CROUCH_BACK = 0.018                             # m: and the pelvis this much back
SQUARE_S = 2.0                                  # s: the square (skills: held 0.2 s, handed to FALCON, its stance squared)
GLOVE_TOL = 0.05                                # m: a glove re-aimed only when its point moved this much
SLOW_BALL = 0.3                                 # m/s: a ball this slow is scooped by a chaser standing still only
LOW_Z = 0.6                                     # m: a fielder's pelvis this low (in or into a crouch) stands up before
                                                # it walks (the walking policy from lower falls; the ready stance 0.67)
STILL_MPS = 0.1                                 # m/s: a chaser this slow at its spot, facing the ball within
SCOOP_FACE = 0.4                                # rad, scoops
SWITCH_S = 0.5                                  # s: another fielder takes over the chase only if this much sooner
APPROACH_KEEP = 0.3                             # m: the ball's point moving less, the chaser keeps its way in
WAIT_FACE = BP.WAIT_FACE                        # rad: the waiting coverer faces the infield (shared)
CATCHER_WAIT = 0.1                              # s: the catcher left to its catch this long past the catch's time
FIRST_TAKEN = 1.2                               # m: a runner this near the coverer's spot on first is still there
RUNNER_CLOSE = 2.0                              # m: the batter-runner this near first with no throw coming: too late,
                                                # the coverer steps off the bag
SETTLE_NEAR, SETTLE_OUT = 0.6, 1.0              # m: a ball at rest this near the middle of a chaser's scoop's reach is
                                                # brought into it (settle), until it is this far
SETTLE_RING = 0.08                              # m: the ball this near the reach's distance from the pelvis: a turn
SETTLE_TOL = (0.1, 0.15)                        # m, rad: settle's move sent again for a change this large
SETTLE_STILL = (0.15, 0.3)                      # m/s, rad/s: stopped this slow and turning, it scoops
FINE_M, FINE_T = 1.0, 1.0                       # m, s: a chaser's scoop's reach this near a ball on the ground (a
                                                # rolling one's point this far ahead) hands its legs to FALCON
HAND_V, HAND_W = 0.4, 0.8                       # m/s, rad/s: slowed to this (the square holds its legs 0.2 s)
HAND_S = 0.3                                    # s: the square's hold and hand-off (skills SQUARE_HOLD, the gate)
HAND_WAIT_S, HAND_RETRY_S = 1.5, 1.0           # s: stopped for FALCON, steady by then or not handed (again after)
HAND_STILL, HAND_N = (0.2, 0.5), 2              # m/s, rad/s; plans running: steady for the hand-off
HAND_TILT = 0.2                                 # rad: and its pelvis tilted less (the square holds its legs where
                                                # they are: tilted 0.28 and drifting forward it tipped on, past the
                                                # hand-off's gate, g1team HANDOFF_TILT 0.3, and fell on its held legs:
                                                # 3 of round 4's 9 falls; one handed at 0.17 stood)
CROUCH_CP = -0.015                              # m: a standing fielder crouches for a scoop only with its capture
                                                # point this far behind its ankles' middle at most (poised)
CROUCH_STILL, CROUCH_SETTLE_S = (0.2, 0.5), 0.3  # m/s, rad/s; s: a standing fielder crouches for a ball at rest
                                                # only once this still on its walker this long (settled)
STEADY_N = 3                                    # plans running: still on FALCON (its stepping sways the pelvis)
FALCON_SETTLE_S = 0.8                           # s: on FALCON, not still this soon after a move sent (its lag: 0.65 s)
FALCON_KEEP = 1.5                               # m: a move this short on FALCON keeps it (farther: the runner)
SCOOP_GIVEUP_S = 1.0                            # s: crouched this long past its scoop's time, the ball not in the
                                                # glove, it stands up for another try
CATCHER_FIELDS = 6.0                            # m: the catcher chases a batted ball stopping this near home only


# ============================================================================================ levels 1-2: the peers
LOOK = max(1, simplify.steps(0.05))   # control steps between looks (50 ms: the camera reference's view rate, VIEW_S)
LAT = max(1, simplify.steps(0.03))    # control steps a look of a Sight alone is old (30 ms) (PeerTeam's: your images' age, the seat's
                                # camera latency: camera_latency; up to g1-10 3, your frames then 9 steps old)
SIGMA_PX = 0.6                  # px: an image point's error at a scale of 1.0, the camera reference's (fitted: screen/fit_sight.py)
MISS = 0.12                     # a camera's look missed by chance (fitted: the reference saw 77 % of a pitch's looks)
Z_BIAS = 0.013                  # m: a look's centre this high (fitted: the reference's spot is the ball's lit top)
OUTLIER, OUTLIER_M = 0.01, 0.5  # a look's chance of a gross error (another white spot) and its size per axis (m)
MIN_PX = 1.6                    # px: a ball smaller across than this is not seen (full-size camera reference: 2 px)
SIGHT = {1: 3.0, 2: 1.8}                # the noise's scale by level (REF_SIGHT: the camera reference's)
REF_SIGHT = 1.0                         # the camera reference's own scale (Sight("reference"): the fit, the tests;
                                        # g1-14's level 3, dropped at g1-15)
NEED = {1: 5, 2: 4}                     # looks of a pitch before its swing or catch is decided (fewer when late)
SWING_LATE = 0.50               # s: a pitch this near its contact is decided on what has been seen (2 looks at least)
RUNNER_GUESS = BP.RUNNER_GUESS  # m/s: the other side's runners' speed it assumes (shared with the reference)
JUMP = 0.25                     # m: a look this far off the ball's fitted way starts a new one (a bounce, a catch,
                                # a throw) once the next look agrees with it
GROUND = BL.RADIUS + 0.06       # m: a ball seen this low is on the ground
RECENT = 6                      # looks: the ball in play's fit over at most these
REST_LOOKS, REST_MIN, REST_V = 20, 8, 0.2   # looks, looks, m/s: a ball on the ground whose latest REST_LOOKS (at
                                # least REST_MIN) fit slower than REST_V is at rest at their mean (a look's error on
                                # the ground: 8-14 cm along the broadcast camera's line at L2; RECENT's fit of a still
                                # ball moved 6-10 cm and rolled at 0.4-0.7 m/s)
REST_JUMP = 0.5                 # m: two looks running this far off the mean of those start them afresh (Track.rested)
PITCH_BOX = ((2.5, BP.Eye.FIRST_X), (-1.2, 1.2), (0.3, 2.2))   # a pitch's first look (clear of the pitcher's hand)
THROW_PRIOR = (0.06, 0.2)       # m, m/s per axis: its quick throw's planned release (QuickThrow.release) as the ray
                                # track's prior (the true flights about it, screen/receive.py's quick throws to first:
                                # 0.01-0.11 m, 0.03-0.48 m/s, rms per axis 0.05 m, 0.17 m/s; the plan alone drifted
                                # 0.12-0.75 m off by the catch)
BAT_PRIOR = (0.05, 30.0)        # m, m/s: a batted ball's, from its first paired look in the play (any velocity)
HOP_PRIOR = (0.10, 1.5)         # m, m/s: after a bounce, the hop's predicted state (receiving.HOP)
RAY_FLOOR = 0.005               # m: a ray's error across at least this (the spot's own size)
RAY_GATE = (0.15, 3.7)          # m, sigma: a ray this far across the prediction (both: the ray's error and the
                                # fit's together; 3.7: 99.9 % of 2-D) is another white spot (OUTLIER_M), not fitted
RAY_LOST = 3                    # looks running with no ray kept: the ball's way changed (a catch, a deflection)
RAY_RELIN = (0.05, 0.3)         # m, m/s: a correction this large re-integrates the nominal flight about it
RAY_TRUST = 1.0                 # m/s: its velocity known this well (the fit's standard error, the worst axis): used
RAY_T = 3.0                     # s: the nominal flight predicted this far
BAT_TRUST_S = 0.3               # s: a batted ball's ray track not trusted this long after its start is dropped


HEAD = {"fovy_deg": 80.0, "width": 320, "height": 240}     # the sight model's head camera: the players' before
HEAD_POS, HEAD_DOWN = (0.08, 0.0, 0.42), 0.3                # 2026-10-29 (kept until the peer levels' refit)


def head_camera(st, name):
    """The sight model's head camera: HEAD_POS from the robot's (x, y, z), turned by the trunk's heading (yaw plus the
    waist's yaw joint), looking along it and down HEAD_DOWN per metre."""
    h = st["yaw"] + st["joints"][WAIST_YAW]
    c, s = math.cos(h), math.sin(h)
    pos = [st["x"] + HEAD_POS[0] * c - HEAD_POS[1] * s, st["y"] + HEAD_POS[0] * s + HEAD_POS[1] * c,
           st["z"] + HEAD_POS[2]]
    return {"name": name, "pos": pos, "lookat": [pos[0] + c, pos[1] + s, pos[2] - HEAD_DOWN], **HEAD}


def camera(c: dict) -> BP.Cam:
    """A fixed camera as /spec describes it (its pose and intrinsics: renderers.base.CameraDef)."""
    return BP.Cam({**c, **CameraDef.from_dict(c).intrinsics()})


class Sight:
    """The peer levels' looks at the ball (PeerTeam): the only reader of the ball's true state. record() each control
    step (the world's ball); look() its look now at the ball LAT steps before."""

    def __init__(self, level, rng):
        self.cams = [(camera(c), c["width"], c["height"]) for c in (BROADCAST, CENTREFIELD)]
        self.scale, self.rng = (REF_SIGHT if level == "reference" else SIGHT[level]), rng
        self.lat = LAT                          # control steps its ring holds the ball back (PeerTeam: the looks' age)
        self.ring: list = []                    # the ball's true centre over the last lat + 1 control steps
        self.rays: list = []                    # the last look's rays: (camera centre, unit direction to the spot,
        self.paired = None                      # its angular error, rad), the spot's error as the look's; its pair's
                                                # point (two rays that met), or None

    def record(self, p):
        self.ring = (self.ring + [np.asarray(p, float)])[-(self.lat + 1):]

    def look(self, flight: bool, ground: bool = True, heads=None):
        """Its look now (a point, or None): in a pitch's flight (flight) only two rays that meet; else one camera's
        ray on the ground if they do not (its own fielders' head cameras first, heads(): head_camera dicts; the
        nearest that sees it), unless not `ground` (its own throw in the air: a look of it there from one
        camera, on the ground 5-30 m beyond, restarted its way (Track's JUMP) and its receiver found no catch, 0 of 6
        of round 4's quick throws caught; screen probe of L2 s34's). Its rays (rays: each camera's that saw it, the
        spot's errors as the point's) and its pair's point (paired) for RayTrack. (The fixed cameras alone lose the
        ball past about 16 m from home: under MIN_PX in the broadcast camera, behind the centre-field one; round 8's
        fielders within 1 m of a ball they never picked up, 16 of 24, had it out of their sight.)"""
        self.rays, self.paired = [], None
        if not self.ring:
            return None
        p, rng = self.ring[0], self.rng
        noise, miss, gross = rng.normal(0.0, SIGMA_PX * self.scale, (2, 2)), rng.random(2), rng.random()
        off = rng.normal(0.0, OUTLIER_M, 3)
        rays = []
        for (cam, w, h), e, u in zip(self.cams, noise, miss):
            uv = cam.project(p)
            depth = float((p - cam.pos) @ cam.fw)
            if uv is None or depth <= 0 or 2 * cam.f * BL.RADIUS / depth < MIN_PX or u < MISS or \
                    not (0 <= uv[0] < w and 0 <= uv[1] < h):
                rays.append(None)
                continue
            rays.append(cam.ray(uv[0] + e[0], uv[1] + e[1]))
            q = cam.pos + rays[-1] * depth / float(rays[-1] @ cam.fw) + (0.0, 0.0, Z_BIAS) + \
                (off if gross < OUTLIER else 0.0)                    # the spot's error as a point look's
            self.rays.append((cam.pos, BP.unit(q - cam.pos), SIGMA_PX * self.scale / cam.f))
        (a, _, _), (b, _, _) = self.cams
        out = None
        if rays[0] is not None and rays[1] is not None:
            q, gap = BP.closest(a.pos, rays[0], b.pos, rays[1])
            if q is not None and gap < (BP.PAIR_FLIGHT if flight else BP.PAIR_M):
                out = q
                self.paired = q + (0.0, 0.0, Z_BIAS) + (off if gross < OUTLIER else 0.0)
        if out is None and not flight and ground and heads is not None:
            out = self.head_look(p, heads())
        if out is None and not flight and ground and rays[0] is not None and rays[0][2] < -1e-6:
            out = a.pos + rays[0] * (BL.RADIUS - a.pos[2]) / rays[0][2]      # one camera: on the ground
        if out is not None:
            out = out + (0.0, 0.0, Z_BIAS) + (off if gross < OUTLIER else 0.0)
        return out

    def head_look(self, p, heads):
        """The ball at p on the ground from the nearest of the head cameras (dicts) that sees it (as look's: MIN_PX
        across, in its frame, MISS by chance, its image point SIGMA_PX off by level): its ray's point there, or None."""
        best = None
        for c in heads:
            cam = camera(c)
            e, u = self.rng.normal(0.0, SIGMA_PX * self.scale, 2), self.rng.random()
            uv, depth = cam.project(p), float((p - cam.pos) @ cam.fw)
            if uv is None or depth <= 0 or 2 * cam.f * BL.RADIUS / depth < MIN_PX or u < MISS or \
                    not (0 <= uv[0] < c["width"] and 0 <= uv[1] < c["height"]) or (best is not None and depth >= best[0]):
                continue
            ray = cam.ray(uv[0] + e[0], uv[1] + e[1])
            if ray[2] < -1e-6:
                best = (depth, cam.pos + ray * (BL.RADIUS - cam.pos[2]) / ray[2])
        return None if best is None else best[1]


def rolled(v0: float, dt: float) -> tuple[float, float]:
    """A ball rolling at v0 m/s: the metres it goes in dt s and its speed then, slowed at fielding.ROLL_DECEL to a
    stop (tactics.path's roll; the grass's drag BL.GRASS_K is 0)."""
    t = min(max(dt, 0.0), v0 / fielding.ROLL_DECEL)
    return v0 * t - 0.5 * fielding.ROLL_DECEL * t * t, v0 - fielding.ROLL_DECEL * t


class Track:
    """Its own fits of the ball's way from its looks (t, point): a pitch's (kind "pitch": builtin_players.Flight under
    gravity from its first look clear of the pitcher's hand) or the ball in play's (kind "play": its latest looks, a
    new way from a look JUMP off once the next agrees)."""

    def __init__(self, kind: str):
        self.kind, self.pts, self.pending = kind, [], None
        self.rest: list = []                    # its latest looks on the ground near each other (REST_LOOKS, a
        self.far = None                         # new run once two agree REST_JUMP off): a ball at rest (at)
        self.fl = BP.Flight()
        self.landed = False                     # a look of the ball in play on the ground

    def add(self, t, p):
        if p is None:
            return
        p = np.asarray(p, float)
        if self.kind == "pitch":
            if not self.fl.pts:
                if all(lo < x < hi for x, (lo, hi) in zip(p, PITCH_BOX)):
                    self.fl.add(t, p)
                return
            if len(self.fl.pts) == 1:
                t0, q = self.fl.pts[0]
                if all(lo < x < hi for x, (lo, hi) in zip((p - q) / max(t - t0, 1e-6), BP.PITCH_V)):
                    self.fl.add(t, p)
                return
            if np.linalg.norm(p - self.fl.at(t)) < BP.GATE:
                self.fl.add(t, p)
            return
        if p[2] < GROUND:
            self.landed = True
        guess = self.at(t)
        if guess is None or np.linalg.norm(p - guess[0]) < JUMP:
            self.pts = (self.pts + [(t, p)])[-RECENT:]
            self.pending = None
        elif self.pending is not None and np.linalg.norm(p - self.pending[1]) < JUMP + 2.0 * (t - self.pending[0]) * \
                max(1.0, float(np.linalg.norm(self.velocity()))):
            self.pts, self.pending = [self.pending, (t, p)], None              # a new way (the last two agree)
        else:
            self.pending = (t, p)
        self.rested(t, p)

    def rested(self, t, p):
        """Its looks on the ground near each other (rest), apart from the way's fit: a look at rest is off 8-14 cm
        along the broadcast camera's line (L2), so the way's JUMP restarts it often."""
        if p[2] >= GROUND:
            self.rest, self.far = [], None
        elif len(self.rest) >= 3 and math.dist(p[:2], np.mean([q[1][:2] for q in self.rest], 0)) > REST_JUMP:
            if self.far is not None and math.dist(p[:2], self.far[1][:2]) < REST_JUMP:
                self.rest, self.far = [self.far, (t, p)], None
            else:
                self.far = (t, p)
        else:
            self.rest, self.far = (self.rest + [(t, p)])[-REST_LOOKS:], None

    def n(self) -> int:
        return len(self.fl.pts) if self.kind == "pitch" else len(self.pts)

    def velocity(self):
        got = self.at(self.pts[-1][0]) if self.pts else None
        return np.zeros(3) if got is None else got[1]

    def at(self, t):
        """(position, velocity) at time t from its fit, or None."""
        if self.kind == "pitch":
            fit = self.fl.fit()
            if fit is None:
                return None
            t0, p0, v, a = fit
            return self.fl.at(t, fit), v + a * (t - t0)
        if not self.pts:
            return None
        if len(self.pts) == 1:
            return self.pts[0][1].copy(), np.zeros(3)
        T = np.array([q[0] for q in self.pts])
        P = np.array([q[1] for q in self.pts])
        t0 = T[-1]
        s = T - t0
        A = np.stack([np.ones_like(s), s], 1)
        if P[-1][2] < GROUND and P[-2][2] < GROUND:            # rolling: on the ground
            if len(self.rest) >= REST_MIN:                     # at rest: the mean of its looks there (RECENT's fit
                R_ = np.array([q[1] for q in self.rest])       # of a ball at rest: 6-10 cm off, 0.4-0.7 m/s)
                Tr = np.array([q[0] for q in self.rest])
                vr = np.polyfit(Tr - Tr[-1], R_[:, :2], 1)[0]
                if math.hypot(*vr) < REST_V:
                    m = R_.mean(0)
                    m[2] = BL.RADIUS
                    return m, np.zeros(3)
            (p0, v), *_ = np.linalg.lstsq(A, P, rcond=None)
            p0[2], v[2] = BL.RADIUS, 0.0
            dt, sp = t - t0, float(np.hypot(v[0], v[1]))
            if dt <= 0.0 or sp < 1e-9:
                return p0 + v * dt, v
            d, s1 = rolled(sp, dt)                      # past its last look: slowed to a stop on the grass (on at
            return p0 + v / sp * d, v / sp * s1         # its last speed, the chaser of a ball no longer seen
                                                        # walked after it to the fence: L1-L3, 11-03)
        P = P.copy()
        P[:, 2] += 0.5 * BP.G * s * s                           # in the air: under gravity
        (p0, v), *_ = np.linalg.lstsq(A, P, rcond=None)
        dt = t - t0
        return p0 + v * dt - np.array([0.0, 0.0, 0.5 * BP.G * dt * dt]), v - np.array([0.0, 0.0, BP.G * dt])


class RayTrack:
    """A ball in flight from its looks' rays (Sight.rays: a camera's centre, the unit direction to the spot, at the
    look's frame time): its way the nominal flight (receiving.predict from a state at t0: gravity, drag, lift, the
    turf's hop) moved by a correction, x(t) = N(t) + dp + dv (t - t0), fitted by least squares over every ray since
    t0 (two constraints across each, weighted by its camera's angular error times the range) and the state's prior
    (prior: its error per axis, m and m/s); a correction large enough re-integrates the nominal about it (RAY_RELIN).
    A pair of rays is the paired look's triangulation, each ray with its own weight. A ray RAY_GATE off the fit is
    dropped (another white spot); RAY_LOST running: the way changed (a catch, a deflection), lost. Past the nominal's
    landing (a bounce) a new fit from its hop's predicted state (HOP_PRIOR) over the rays since. rays=False: the prior
    alone (its planned flight)."""

    def __init__(self, t0, p, v, w, prior, rays: bool = True):
        self.use, self.w, self.lost, self.miss, self.hops = rays, np.asarray(w, float), False, 0, 0
        self.start(t0, p, v, prior)

    def start(self, t0, p, v, prior):
        self.t0, self.prior = float(t0), np.repeat(np.asarray(prior, float), 3)
        self.x_prior = np.r_[np.asarray(p, float), np.asarray(v, float)]
        self.rays: list = []                    # (t, centre, across 1, across 2, angular error)
        self.AtA = np.diag(self.prior ** -2.0)
        self.nominal(self.x_prior)

    def nominal(self, x):
        self.x_nom, self.d = np.array(x, float), np.zeros(6)
        N = receiving.predict(x[:3], x[3:], self.w, t_max=RAY_T, h=0.005)
        N[:, 0] += self.t0
        N[:, 4] += self.hops
        self.N = N
        hop = np.flatnonzero(N[:, 4] > self.hops)
        self.t_land = float(N[hop[0] - 1, 0]) if len(hop) else math.inf

    def pos(self, t):
        return self.pos_many(np.array([float(t)]))[0]

    def at(self, t):
        """(position, velocity) at time t."""
        e = 0.5 * DT
        return self.pos(t), (self.pos(t + e) - self.pos(t - e)) / (2 * e)

    def rows(self, t):
        """Its flight from time t on: rows (t s from t, x, y, z, hops)."""
        N = self.N[self.N[:, 0] > t]
        out = np.vstack([np.r_[t, self.pos(t), N[0, 4] if len(N) else self.hops][None], N])
        out[1:, 1:4] += self.d[:3] + self.d[3:] * (out[1:, :1] - self.t0)
        out[:, 0] -= t
        return out

    def add(self, t, rays):
        """A look's rays at frame time t (none before t0)."""
        if self.lost or not self.use or t < self.t0 - 1e-9 or not rays:
            return
        if t > self.t_land + DT:                # past its landing: the hop's state, a new fit from there
            hop = np.flatnonzero(self.N[:, 4] > self.hops)
            j = int(hop[0])
            if j + 1 < len(self.N):
                th = float(self.N[j, 0])
                p, v = self.at(th + 1e-6)[0], (self.pos(float(self.N[j + 1, 0])) - self.pos(th)) / max(
                    float(self.N[j + 1, 0]) - th, 1e-6)
                self.hops += 1
                self.w = np.zeros(3)
                self.start(th, p, v, HOP_PRIOR)
        kept = 0
        for c, d, sig in rays:
            a = np.cross(d, (0.0, 0.0, 1.0))
            a = BP.unit(a if np.linalg.norm(a) > 1e-6 else np.cross(d, (1.0, 0.0, 0.0)))
            ray = (float(t), np.asarray(c, float), a, np.cross(d, a), float(sig))
            if self.gate(ray):
                self.rays.append(ray)
                kept += 1
        if kept:
            self.fit()
        self.miss = 0 if kept else self.miss + 1
        if self.miss >= RAY_LOST:
            self.lost = True

    def gate(self, ray) -> bool:
        """Is the ray within RAY_GATE of the fit's prediction (across it: RAY_GATE[0] m at least, else RAY_GATE[1]
        times the ray's and the prediction's error together)? Else another white spot."""
        t, c, a, b, sig = ray
        q = self.pos(t) - c
        tau = t - self.t0
        try:
            cov = np.linalg.inv(self.AtA)
        except np.linalg.LinAlgError:
            return True
        J = np.array([np.r_[a, tau * a], np.r_[b, tau * b]])
        S = J @ cov @ J.T + np.eye(2) * max(sig * float(np.linalg.norm(q)), RAY_FLOOR) ** 2
        r = np.array([q @ a, q @ b])
        return math.hypot(*r) < RAY_GATE[0] or float(r @ np.linalg.solve(S, r)) < RAY_GATE[1] ** 2

    def fit(self):
        """The correction over its rays."""
        R_ = self.rays
        T = np.array([r[0] for r in R_])
        C, E1, E2 = (np.array([r[k] for r in R_]) for k in (1, 2, 3))
        self.solve(T, C, E1, E2, np.array([r[4] for r in R_]))

    def pos_many(self, T):
        N = self.N
        Nt = np.stack([np.interp(T, N[:, 0], N[:, c]) for c in (1, 2, 3)], 1)
        return Nt + self.d[:3] + (T - self.t0)[:, None] * self.d[3:]

    def solve(self, T, C, E1, E2, sig):
        """The correction (least squares: the rays across, the prior), re-integrating the nominal (RAY_RELIN)."""
        for _ in range(3):
            A = [np.diag(1.0 / self.prior)]
            y = [(self.x_prior - self.x_nom) / self.prior]
            if len(T):
                Nt = np.stack([np.interp(T, self.N[:, 0], self.N[:, c]) for c in (1, 2, 3)], 1)
                S = np.maximum(sig * np.linalg.norm(Nt - C, axis=1), RAY_FLOOR)
                tau = (T - self.t0)[:, None]
                for E in (E1, E2):
                    A.append(np.c_[E, tau * E] / S[:, None])
                    y.append(-np.einsum("ij,ij->i", E, Nt - C) / S)
            A, y = np.vstack(A), np.concatenate(y)
            self.d, *_ = np.linalg.lstsq(A, y, rcond=None)
            self.AtA = A.T @ A
            if np.linalg.norm(self.d[:3]) < RAY_RELIN[0] and np.linalg.norm(self.d[3:]) < RAY_RELIN[1]:
                return
            self.nominal(self.x_nom + self.d)    # re-integrated about the corrected state, solved again
        self.d = np.zeros(6)                     # (the last re-integration's: its nominal is the fit)

    def trusted(self) -> bool:
        """Its velocity known within RAY_TRUST (every axis's standard error), not lost."""
        if self.lost:
            return False
        try:
            cov = np.linalg.inv(self.AtA)
        except np.linalg.LinAlgError:
            return False
        return bool(np.sqrt(np.max(np.diag(cov)[3:])) <= RAY_TRUST)


class SideLayer(lowcmd.PlanLayer):
    """The players' low-level interface for a side: lowcmd.PlanLayer's parse and checks, for the robots that side
    commands now (the open-control schema, joints included)."""

    def schema(self, match, side):
        return lowcmd.schema(match.roles_of(side), True)




class PeerTeam(Team):
    """Levels 1-2 of the official opponent, peers of a player (sport.toml D13; the release rules: the same observation,
    delays and joint interface as a player's program): Team's tactics and the platform's calibrated motions, computed
    in its own program, with only what a player has.
      sight     Sight (information-equivalent to the camera reference's; no image drawn: the frame budget): a look every
                LOOK control steps at the ball as your images show it (camera_latency: 2 steps before), its centre
                projected into the broadcast and
                centre-field cameras (their /spec poses and intrinsics), each image point moved by SIGHT[level] x
                SIGMA_PX px of Gaussian noise, lost outside the image, under MIN_PX across or by chance (MISS), then
                triangulated as the camera reference's eye does (builtin_players.Eye: two rays within PAIR_FLIGHT in a
                pitch's flight, PAIR_M after; else, after the pitch, the broadcast ray's point on the ground), Z_BIAS
                high (the ball's lit top), OUTLIER of the looks a white spot taken for the ball. Fitted to the camera
                reference's looks at pitches (screen/fit_sight.py); after the contact the cameras' geometry only (the
                reference's own eye, which looks for new white spots, sees a batted ball in 3-47 % of its looks). Its
                fits of the flight are its own: Track's of its looks' points; RayTrack's of their rays (a ball in the
                air seen by one camera: its own quick throw from the release it planned, a batted ball from its first
                paired look in the play), its receivers' flight (flight_rows) and its fielders' ball.
      referee   the observation's game and its own robots' state; never the other side's robots (a runner where the
                referee's bases put it, assumed RUNNER_GUESS m/s along its way from when it was seen leaving its
                base: the batter-runner from the contact).
      commands  every command through the players' low-level interface (SideLayer: lowcmd.PlanLayer's parse and checks),
                at once (D = 0), its robots on the players' open-control arbiter (gains within the caps, feed-forward
                torques); its glove's reach its own (fielding.Reacher's IK in its program, each solution a plan through
                that interface). Exceptions (the user's decisions of 2026-10-22): its legs on the platform's runner
                (every level's, runner_legs), FALCON squaring the runner's stop before a scoop (a release naming the
                walker), and its batter, pitcher and catcher placed held as the platform's are (match.hand_over
                plain_hold: the stance its motions were calibrated in).
    The levels differ only in their decisions: sight (SIGHT), the looks of a pitch before its swing or catch (NEED) and
    Team's tactics and execution (LEVELS; the speed of its moves, RUNNER).
    """
    OPEN = True
    THROW_SEEN = 2 * LOOK                       # (its first looks of a throw still fit the ball's way in the hand)
    SEES = {"state": "Match.observe's game (the referee) and its own robots' state, now",
            "camera": "Sight: a geometric model of the broadcast, centre-field and its own fielders' head cameras, "
                      "the ball your images' latency before each look (sport.toml [[asymmetry]] BP1)"}
    RAYS = True                                 # its ray tracks fit its looks' rays (False: a throw's planned
                                                # flight alone). Its two cameras both see a throw to first seldom
                                                # (0-4 paired looks of it) and one camera's look put it on the
                                                # ground: its receiver found no catch point, 0 of 6 of round 4's
                                                # quick throws caught; the planned flight alone drifts 0.15 m off
                                                # by the catch (1 of 9 held on screen/receive.py's quick throws to
                                                # first, 9 of 9 on the true ball)

    def __init__(self, match, side: str, level: int):
        super().__init__(match, side, level)
        self.sight = Sight(level, stream(match.cfg, f"sight/{side}"))
        self.age = camera_latency(match.cfg)    # control steps a look is old: your images' (the seat's camera latency)
        self.sight.lat = self.age - getattr(match, "ball_age", 0)   # (a platform seat: its observation's ball is old)
        self.need = NEED[level]
        self.layer = SideLayer()
        self.track, self.track_key = Track("play"), None
        self.k_off = {}                         # (runner, base) -> the step it was first seen off that base in the
                                                # play (the referee's bases: runner_xy's clock)
        self.rt, self.rt_kind, self.rt_k0 = None, None, None   # its ray track of the ball in flight (RayTrack):
                                                # its own quick throw's ("throw", from its planned release at step
                                                # rt_k0) or the batted ball's ("bat", once per play: "tried")
        self.refused: dict = {}                 # its commands the interface refused (why -> count): none expected
        self.look_k = None                      # the step of the ball its newest look of this pitch saw (info_steps)

    # ------------------------------------------------------------------ each control step
    def act(self):
        m = self.m
        self.sight.record(m.W.ball_pos())       # the world's ball, for its sight only
        key = (m.n_unit, m.stage == "pitch" or m.stage == "ready")
        if key != self.track_key:               # a new pitch, or its play: a new way to follow
            self.track_key = key
            self.track = Track("pitch" if key[1] else "play")
            if key[1]:
                self.look_k = None              # a new pitch: no look of it yet
            self.k_off = {}
            self.rt, self.rt_kind = None, None
        if m.stage == "play":
            for r in m.game.runners():
                if r["on_base"]:
                    self.k_off.pop((r["rid"], r["base"]), None)
                else:
                    self.k_off.setdefault((r["rid"], r["base"]), m.k)
        h = m.W.hands.holder                    # its own robot holding the ball (its robots' state): no flight
        if h is not None and m.entity_of(h[0]) in m.roles_of(self.side) and self.rt is not None and \
                (self.rt_kind != "throw" or m.k > self.rt_k0 + 2):
            self.rt, self.rt_kind = None, "tried"
        if m.stage in ("pitch", "play") and m.k % LOOK == 0:
            self.see(m)
        super().act()

    def see(self, m):
        """A look: its Track's point (no ground point while a throw of its own or a batted ball's ray track is in the
        air: one camera's look put the ball on the ground there), its rays to the ray track; a batted ball's ray track
        begun at its first paired look in the play, dropped if not trusted within BAT_TRUST_S."""
        t = (m.k - self.age) * DT
        self.look_k = m.k - self.age
        air = self.thrown or self.rt_kind == "bat" and self.rt is not None and self.rt.hops == 0 and \
            t <= self.rt.t_land
        heads = lambda: [head_camera(m.W.team.state(i), e) for e, i in m.on_field(self.side).items()]   # noqa: E731
        self.track.add(t, self.sight.look(m.stage == "pitch", ground=not air, heads=heads))
        if m.stage != "play":
            return
        if self.rt is not None:
            self.rt.add(t, self.sight.rays)
            if self.rt_kind == "bat" and not self.rt.trusted() and t - self.rt.t0 > BAT_TRUST_S:
                self.rt, self.rt_kind = None, "tried"
        elif self.rt_kind is None and m.ump.batted and self.sight.paired is not None:
            self.rt = RayTrack(t, self.sight.paired, np.zeros(3), np.zeros(3), BAT_PRIOR, self.RAYS)
            self.rt_kind = "bat"
            self.rt.add(t, self.sight.rays)

    def planned(self, qt):
        if qt.release is not None:              # its quick throw's flight: from the release planned
            self.rt = RayTrack(qt.release_k * DT, *qt.release, THROW_PRIOR, self.RAYS)
            self.rt_kind, self.rt_k0 = "throw", qt.release_k

    def flight(self):
        """Its ray track while it holds (trusted; a batted ball's to its landing, then its Track's looks), or None."""
        rt = self.rt
        if rt is None or not rt.trusted() or self.rt_kind == "bat" and (rt.hops or self.m.k * DT > rt.t_land):
            return None
        return rt

    def flight_rows(self):
        rt = self.flight()
        return None if rt is None else rt.rows(self.m.k * DT)

    # ------------------------------------------------------------------ what it knows (sight and referee)
    def ball(self) -> tuple:
        rt = self.flight()
        if rt is not None:
            p, v = rt.at(self.m.k * DT)
            return p, v, rt.w
        got = self.track.at(self.m.k * DT)
        if got is None:
            p = self.track.pts[-1][1] if self.track.kind == "play" and self.track.pts else np.array([F.PITCH, 0, 1.0])
            return np.asarray(p, float), np.zeros(3), np.zeros(3)
        return got[0], got[1], np.zeros(3)

    def pitch_seen(self):
        tr = self.track
        if tr.kind != "pitch" or tr.n() < 2:
            return None
        p, v, w = self.ball()
        if tr.n() < self.need:
            hit = BL.fly_to_x(p, v, w, x_stop=F.ZONE_X)
            if hit is not None and hit[0] > SWING_LATE:
                return None                     # another look still leaves the time
        return p, v, w

    def ball_landed(self) -> bool:
        if self.rt_kind == "bat" and self.rt is not None and self.rt.trusted():
            return bool(self.rt.hops) or self.m.k * DT > self.rt.t_land
        return self.track.kind == "play" and self.track.landed

    def ball_free_deep(self) -> bool:
        p, _, _ = self.ball()
        return p[2] < 0.15 and not F.infield(p[0], p[1], margin=3.0)

    def runner_xy(self, slot) -> tuple:
        m = self.m
        rid = next((r for r, s in m.slots.items() if s == slot), None)
        r = next((r for r in m.game.runners() if r["rid"] == rid), None)
        if r is None:
            return F.base_xy(0)
        if r["on_base"] or r["base"] >= rules.HOME:
            return F.base_xy(min(r["base"], rules.HOME))
        return BP.runner_guess(F.base_xy(r["base"]), F.base_xy(r["base"] + 1),
                               (m.k - self.k_off.get((rid, r["base"]), m.k)) * DT)

    def record(self) -> dict:
        return {"level": self.level, "kind": "peer", "refused": dict(sorted(self.refused.items())),
                "throws": self.throws}

    def info_steps(self) -> dict:
        """Its decision's information (core/parity.py): the referee and its own robots now (state) and the ball of its
        newest look of this pitch (camera), none before the first."""
        k = self.m.k
        return {"state": k} if self.look_k is None else {"state": k, "camera": self.look_k}

    # ------------------------------------------------------------------ its commands: the players' interface
    def apply(self, low) -> dict:
        """One of its commands (a skill's lowering, its catcher's plan, its reach's plan) through the players'
        low-level interface (SideLayer.parse, then match.do as a seat's); a release naming the walker switches the
        legs' walking service (the user's exception)."""
        m = self.m
        if low["type"] == "release" and "walker" in low:
            return self.submit(low, lambda c: m.do(self.side, c))
        try:
            cmd = self.layer.parse(self.side, low, m, {})
        except Refused as e:
            why = str(e)
            self.refused[why[:100]] = self.refused.get(why[:100], 0) + 1
            return {"rejected": why}

        def run(c):
            info = m.do(self.side, c)
            if "rejected" in info:
                why = str(info["rejected"])
                self.refused[why[:100]] = self.refused.get(why[:100], 0) + 1
            return info
        return self.submit(cmd, run)


# ============================================================================================ level 3: the top level
SWING_YAW = 0.5                 # rad: rows turning the batter's waist this much are a swing
AHEAD = simplify.steps(0.1)     # control steps: rows running on this far past the pitch's time are committed
FALSE_READS = 2                 # committed swings read that never came (the bat never square): read no more


class Privileged(Team):
    """Level 3, the top level: the official opponent's strongest level, privileged, not a peer, played as a platform
    seat (Program; sport.toml D14; the release rules: the top level may use the true state and more compute, every asymmetry
    declared). Team with
    every advantage it has over a player:
      truth      the ball's true state (position, velocity, spin) and every robot's, its own and yours (Team's);
      commands   your commands as they take effect (match.do -> heard): your batter's joint rows sent before its pitch
                 that run on past it and turn the waist SWING_YAW are a committed swing, and it then throws its chase
                 pitch (CHASE: low and away, under the zone), except at three balls; after FALSE_READS such reads
                 whose pitch your batter did not swing at, it no longer believes the read (a pitcher fooled twice);
      execution  its release scatter (D9) drawn from its stream and cancelled (do: exact): its pitches at 8.5-10.5
                 m/s, each exactly on its spot, and level 2's memory of the batters (LEVELS[3] learn); its batter
                 without timing or height error, swinging at every strike it reads and at no ball (LEVELS[3]);
      legs       its moves at RUNNER[3]'s 2.5 m/s on the platform's runner (every level's; its caps RUNNER_LEGS's);
      skills     the platform's (its glove's reach by the platform's IK, FALCON squaring), unchecked by the players'
                 interface, on the same open-control arbiter as yours (OPEN; placed held as the platform's are).
    Its physics are the levels': the same G1 model, limits and servo, the power audit; no GPU-trained part yet.
    """

    OPEN = True
    SEES = {"truth": "the world's true state (Team's) and your commands as they take effect (heard; sport.toml "
                     "[[asymmetry]] BP2, BP3)"}

    def __init__(self, match, side: str, level: int = TOP):
        super().__init__(match, side, TOP)
        self.cmds: dict = {}                    # the other side's robot -> (step, command) of its latest command
        self.reads = {"commands": 0, "committed_swings": 0, "false": 0}
        self.read_at = None                     # the pitch (its index in match.pitches) thrown on a read

    def apply(self, low) -> dict:
        return self.submit(low, lambda c: self.m.do(self.side, c, exact=True))   # its release scatter drawn and
                                                                                  # cancelled

    def heard(self, side, cmd, k: int):
        """Your command that took effect at step k (each of a batch's): kept per robot."""
        for i, c in heard_robots(self.m, side, cmd):
            self.hear(i, k, c)

    def hear(self, i: int, k: int, c: dict):
        self.cmds[i] = (k, c)
        self.reads["commands"] += 1

    def committed_swing(self) -> bool:
        """Has your batter's latest command rows that run on past now + AHEAD and turn its waist SWING_YAW (a swing
        sent before the pitch)?"""
        b = self.m.batter_slot()
        got = self.cmds.get(b) if b is not None else None
        if got is None:
            return False
        k, c = got
        q = c.get("q")
        if q is None or c.get("type") not in ("plan", "walk_plan", "joints"):
            return False
        Q = np.atleast_2d(np.asarray(q, float))
        k0 = int(c.get("k0", k))
        if k0 + len(Q) < self.m.k + AHEAD:
            return False
        if c["type"] == "joints":
            col = 12 if Q.shape[1] == 29 else 0          # all 29 joints, or the 17 of the waist and arms
        else:
            groups = c.get("groups") or []
            if "waist" not in groups:
                return False
            col = 12 if "legs" in groups else 0
        yaw = Q[max(0, self.m.k - k0):, col]
        return yaw.size > 0 and float(yaw.max() - yaw.min()) >= SWING_YAW

    def record(self) -> dict:
        return {"level": TOP, "kind": "privileged", "reads": dict(self.reads), "throws": self.throws}

    def spot(self, g) -> tuple:
        pitches = self.m.pitches
        if self.read_at is not None and len(pitches) > self.read_at:
            self.reads["false"] += not pitches[self.read_at].get("swung")
            self.read_at = None
        if g.count()[0] < 3 and self.reads["false"] < FALSE_READS and self.committed_swing():
            self.reads["committed_swings"] += 1
            self.read_at = len(pitches)
            return CHASE
        return super().spot(g)


def make(match, side: str, level: int):
    """The match format's official opponent at `level`: 1-2 the peers (PeerTeam), 3 the top level (Privileged)."""
    return Privileged(match, side, level) if level >= TOP else PeerTeam(match, side, level)


# ============================================================================================ the platform seat
# Core 0.5.6 (core/platform_seat.py; UPDATE v0.1 1.4, 10-31): the official opponent plays as a player seat. Its
# program (Program: the same team, PeerTeam or Privileged, deciding as in the world) runs in a process of its own on the
# seat's CPUs and reads only its observation (Feed, built by the world after each step: plain, picklable data), which
# it loads into its own copy of the match (Mirror: the same model and rules, never stepped); its commands go back in
# its reply, are received like a seat's acts (at r, the step the world is at then) and take effect at r + L
# (match.platform_apply). Its observation of step k, at the seat's latencies (core/parity.py SeatTiming):
#   state    (the seat's state latency, 0: what Match.observe gives you) the referee's information (the game, the
#            umpire's calls, the stage), its own robots on the field (their joints, poses and controllers' memory: what
#            its commands left there) and which robots are parked, fallen, hold the ball or the bat;
#   camera   (the seat's camera latency, 2: your images' age) the ball (the peers' sight looks at it, Sight; the top level
#            reads it, carried on to now: ahead) and your robots on the field;
#   heard    (the top level only, D14; at the camera latency) your commands as they took effect.
PSEAT_LAT_ENV = "RO_BASEBALL_PSEAT_LAT"     # a test's camera latency of the observation (steps; the equivalence check
                                            # with the team inside the world: 0)


def camera_latency(cfg) -> int:
    """Your images' age in control steps (the seat's camera latency: MatchConfig.timing, else sport.toml)."""
    return int(parity.seat_timing(cfg, DECL).latency("camera") or 0)


def seat_latencies(cfg) -> dict:
    """The platform seat's observation latencies (steps): the seat's state and camera latencies (PSEAT_LAT_ENV: a
    test's camera latency)."""
    t = parity.seat_timing(cfg, DECL)
    cam = os.environ.get(PSEAT_LAT_ENV)
    return {"state": int(t.latency("state") or 0), "camera": int(cam) if cam not in (None, "") else
            int(t.latency("camera") or 0)}


def ahead(p, v, w, t: float, h: float = 0.001) -> tuple:
    """The ball's flight from (p, v, spin w) carried on t seconds (gravity, drag, lift: ball.py's), or rolling on as
    it is on the ground: (position, velocity)."""
    p, v = np.array(p, float), np.array(v, float)
    if p[2] <= BL.RADIUS + 0.01 and abs(v[2]) < 0.5:
        return p + v * t * np.array([1.0, 1.0, 0.0]), v
    n = max(1, int(round(t / h)))
    h = t / n
    for _ in range(n):
        a = np.array(BL._accel(*v, *w))
        p, v = p + h * v + 0.5 * h * h * a, v + h * a
        if p[2] < BL.RADIUS:
            p[2] = BL.RADIUS
            break
    return p, v


def heard_robots(m, side, cmd) -> list:
    """Side's command as it took effect: (its robot, the command) for each of a batch's that names one on the field."""
    out = []
    for c in (cmd["cmds"] if cmd.get("type") == "batch" else [cmd]):
        ent = c.get("entity")
        if ent is None:
            continue
        i = m.robot_of(side, ent) if ent in m.roles_of(side) else None
        if i is not None:
            out.append((i, c))
    return out


PLAN_ROWS = ("Q", "QD", "TAU")          # an arbiter plan's rows: never written in place (bodies/control arbiter.py,
                                        # opencontrol.py make a new plan), so each plan's go to the program once


def plans_out(sent: dict, i, plans: dict) -> dict:
    """Feed side (speed-up item 7): robot i's arbiter plans for its observation, each plan's rows (PLAN_ROWS) only the
    first time: a plan whose rows went already (the same arrays, by identity; `sent` keeps them) goes as ("same", its
    keys, its other entries), which plans_in completes from the rows it kept. Up to 0.17 MB a robot a step before."""
    out = {}
    for g, P in plans.items():
        rows = tuple(P.get(f) for f in PLAN_ROWS)
        last = sent.get((i, g))
        if last is not None and all(x is y for x, y in zip(rows, last)):
            out[g] = ("same", list(P), {f: v for f, v in P.items() if f not in PLAN_ROWS})
        else:
            sent[(i, g)] = rows
            out[g] = P
    return out


def plans_in(got: dict, i, plans: dict) -> dict:
    """Mirror side: plans_out's plans as the arbiter has them (the same keys in the same order, the same values)."""
    out = {}
    for g, P in plans.items():
        if isinstance(P, tuple):
            _, keys, rest = P
            rows = dict(zip(PLAN_ROWS, got[(i, g)]))
            out[g] = {f: rows[f] if f in PLAN_ROWS else rest[f] for f in keys}
        else:
            got[(i, g)] = tuple(P.get(f) for f in PLAN_ROWS)
            out[g] = P
    return out


def robot_index(team, i) -> tuple:
    """Robot i's indices into the world's data: its qpos and qvel (free joint and joints) and its own bodies', geoms',
    sites' and dofs' entries of each KINEMATICS field (g1team.Players.save's)."""
    r, a = team.rigs[i], team.arbs[i]
    own = team.own(i)
    kin = [(f, np.asarray(own[kind], int)) for kind, fs in KINEMATICS.items() for f in fs]
    return np.r_[r.fqadr:r.fqadr + 7, a.qadr], np.r_[r.fvadr:r.fvadr + 6, a.vadr], kin


def kin_index(index, own) -> list:
    """The KINEMATICS fields of robots `own` at once (speed-up item 7: one read and one write per field, not one per
    robot): [(field, the robots' indices concatenated, the shape of the field's rows)] (index(i): robot_index)."""
    out = []
    for j, (f, _) in enumerate(index(own[0])[2] if own else ()):
        out.append((f, np.concatenate([index(i)[2][j][1] for i in own])))
    return out


def kin_read(d, ki) -> np.ndarray:
    """The fields of kin_index from MuJoCo's data, as one flat array (the same values)."""
    return np.concatenate([getattr(d, f)[ix].ravel() for f, ix in ki]) if ki else np.zeros(0)


def kin_write(d, ki, flat):
    """kin_read's array back into MuJoCo's data."""
    o = 0
    for f, ix in ki:
        a = getattr(d, f)
        n = len(ix) * (a[0].size if a.ndim > 1 else 1)
        a[ix] = flat[o:o + n].reshape((len(ix),) + a.shape[1:])
        o += n


class Feed:
    """The world's side of the platform seat (module section): the official opponent's observation of each step
    (observe: Match.platform_observe) and, for the top level, your commands as they take effect (heard)."""

    def __init__(self, match, side: str, level: int):
        self.m, self.side, self.level = match, side, int(level)
        self.lat = seat_latencies(match.cfg)
        self.ring: list = []                    # [(k, unit, state, camera)] of this unit, oldest first
        self.heard_q: list = []                 # (k, robot, command) of your commands, not yet observed (the top level)
        self.k_last = None                      # the last step observed (one observation per step)
        self.log_sent = 0                       # the game's decisions already sent (the log only grows)
        self.idx: dict = {}                     # robot -> robot_index (fixed)
        self.kin_ix: dict = {}                  # own robots -> kin_index
        self.plans_sent: dict = {}              # (robot, group) -> the plan rows sent (plans_out); only when every
        self.delta = self.lat["state"] == 0     # state is sent, the step it is built (state latency 0)

    def index(self, i):
        if i not in self.idx:
            self.idx[i] = robot_index(self.m.W.team, i)
        return self.idx[i]

    def heard(self, side, cmd, k: int):
        """Your command that took effect at step k (match.do): kept for the top level's observation (heard_robots)."""
        if self.level >= TOP:
            self.heard_q += [(int(k), i, c) for i, c in heard_robots(self.m, side, cmd)]
            if len(self.heard_q) > 4096:        # never observed (a replay): the oldest go
                del self.heard_q[:-4096]

    def robot(self, i) -> bytes:
        """Its robot i as the world carries it on (g1team.Players.save's: its joints (its bodies' last poses: state's
        kin, every robot's at once), its arbiter's and walking policy's memory, its walk_plan, waiting and refused
        commands, its control and walker), pickled at once (a copy: taken under the world's lock)."""
        W = self.m.W
        T, d = W.team, W.data
        a = T.arbs[i]
        qi, vi, _ = self.index(i)
        pol = type(a.rig.policy).__name__
        return pickle.dumps({
            "q": d.qpos[qi], "v": d.qvel[vi],
            "arb": [plans_out(self.plans_sent, i, a.plans) if f == "plans" and self.delta else getattr(a, f)
                    for f in ARBITER_STATE], "tau": a.act.tau, "pol": pol,
            "pol_state": [getattr(a.rig.policy, f) for f in POLICY_STATE.get(pol, ())],
            "plan": T.plans[i], "pending": T.pending[i], "waiting": T.waiting[i], "refused": T.refused[i],
            "handoff": T.handoff[i], "control": T.control[i], "held_plain": i in T.held_plain,
            "walker_on": T.walker_on[i], "open": i in T.open}, protocol=pickle.HIGHEST_PROTOCOL)

    def state(self, k: int) -> dict:
        m, W = self.m, self.m.W
        own = sorted(m.on_field(self.side).values())
        u = m.ump
        return {"k": int(k), "stage": m.stage, "unit": m.n_unit, "review": m.review,
                "slots": sorted(m.slots.items()), "game": m.game.state(log=False), "log_len": len(m.game.log),
                "ump": {f: getattr(u, f) for f in ("k0", "released", "batted", "touched", "judged")},
                "swung": [p.get("swung") for p in m.pitches], "holder": W.hands.holder,
                "batter_slot": W.batter_slot, "parked": sorted(W.team.parked), "team_k": W.team.k,
                "fell": {i: W.fell[i] for i in own if i in W.fell}, "robots": {i: self.robot(i) for i in own},
                "kin": (own, kin_read(W.data, self.kin_index(own))), "note": m.pnote}

    def kin_index(self, own) -> list:
        key = tuple(own)
        if key not in self.kin_ix:
            self.kin_ix[key] = kin_index(self.index, own)
        return self.kin_ix[key]

    def camera(self, k: int) -> dict:
        m, W = self.m, self.m.W
        d = W.data
        other = m.sides[0] if self.side == m.sides[1] else m.sides[1]
        return {"k": int(k), "ball": (d.qpos[W.bq:W.bq + 7].copy(), d.qvel[W.bv:W.bv + 6].copy()),
                "holder": W.hands.holder,      # who held the ball then (the ball's state and its holder: one time)
                "robots": {i: (d.qpos[self.index(i)[0]], d.qvel[self.index(i)[1]])
                           for i in sorted(m.on_field(other).values())}}

    def observe(self, k: int):
        """Its observation of step k (module section), or None (this step observed already)."""
        m = self.m
        if self.k_last is not None and k <= self.k_last:
            return None
        self.k_last = k
        unit = m.n_unit
        self.ring = [e for e in self.ring if e[1] == unit] + [(int(k), unit, self.state(k), self.camera(k))]

        def pick(lat):                          # the newest at or before k - lat (none yet: the unit's first)
            got = [e for e in self.ring if e[0] <= k - lat]
            return got[-1] if got else self.ring[0]
        es, ec = pick(self.lat["state"]), pick(self.lat["camera"])
        keep = min(es[0], ec[0])
        self.ring = [e for e in self.ring if e[0] >= keep]
        st = es[2]
        log = m.game.log[self.log_sent:st["log_len"]]
        self.log_sent = st["log_len"]
        heard = [h for h in self.heard_q if h[0] <= k - self.lat["camera"]]
        if heard:
            self.heard_q = self.heard_q[len(heard):]
        return {"state": st, "camera": ec[3], "log": log, "heard": heard}


class Mirror(Baseball):
    """The platform seat's copy of the match in its program (module section): the same world model, rules and
    sides, never stepped; each observation loaded into it (load), so the team's decisions read it as they read the
    world (its referee, its robots and their controllers, the ball and your robots as old as your images); the
    commands its team sends are run on it at once (what it reads next this step sees them) and go to the world
    (sent)."""
    MIRROR = True

    def __init__(self, cfg, side: str):
        super().__init__(cfg)
        self.side = side
        self.lat = seat_latencies(cfg)
        self.ball_age = self.lat["camera"]      # steps old: the ball and your robots in its observation
        self.ball_held = None                   # its holder then (a hand: not yet seen in flight)
        self.sent = None                        # the commands its team sent this step (Team.due)
        self.log: list = []                     # the game's decisions so far (sent as they come)
        self.idx: dict = {}
        self.legs = runner_legs()
        self.plans_got: dict = {}               # (robot, group) -> the plan rows received (plans_in)
        self.kin_ix: dict = {}                  # own robots -> kin_index

    def link_for(self, side) -> parity.PlatformLink:
        """Its commands run at once on its copy (the world receives them like a seat's acts: r + L there)."""
        return parity.PlatformLink(parity.SeatTiming(), side)

    def index(self, i):
        if i not in self.idx:
            self.idx[i] = robot_index(self.W.team, i)
        return self.idx[i]

    def load(self, k: int, obs: dict):
        """The observation of step k: the match as it says."""
        st, cam = obs["state"], obs["camera"]
        W = self.W
        T, d = W.team, W.data
        self.k, self.ball_age = int(k), int(k) - int(cam["k"])
        self.ball_held = cam["holder"]          # the ball's holder when the ball was as it sees it (Team.ball)
        self.stage, self.n_unit, self.review = st["stage"], st["unit"], st["review"]
        self.slots = {int(rid): int(sl) for rid, sl in st["slots"]}
        self.log.extend(obs["log"])
        self.game = rules.Game.restore(st["game"])
        self.game.log = self.log
        self.ump = types.SimpleNamespace(**st["ump"])
        self.pitches = [{"swung": x} for x in st["swung"]]
        W.hands.holder = st["holder"]
        W.batter_slot = st["batter_slot"]
        T.parked = {i: None for i in st["parked"]}
        W.fell = dict(st["fell"])
        T.k = st["team_k"]
        for i, blob in st["robots"].items():
            self.robot(i, pickle.loads(blob))
        own, flat = st["kin"]                   # their bodies' last poses, every robot's at once (Feed.state)
        key = tuple(own)
        if key not in self.kin_ix:
            self.kin_ix[key] = kin_index(self.index, own)
        kin_write(d, self.kin_ix[key], flat)
        (q, v), bq, bv = cam["ball"], W.bq, W.bv
        d.qpos[bq:bq + 7], d.qvel[bv:bv + 6] = q, v
        for i, (q, v) in cam["robots"].items():
            qi, vi, _ = self.index(i)
            d.qpos[qi], d.qvel[vi] = q, v

    def robot(self, i, b: dict):
        """Its robot i as the world carries it on (Feed.robot): its control and walker first (the arbiter and the
        walking policy of their kinds), then their memory and its joints (its bodies' last poses: load, every robot's
        at once)."""
        T, d = self.W.team, self.W.data
        legs = None if b["control"][1] is None else self.legs
        T.set_control(i, b["open"], legs, plain_hold=b["held_plain"])
        if b["walker_on"] is not None and T.walker_on[i] != b["walker_on"]:
            w, arb = T.walkers[i][b["walker_on"]], T.arbs[i]
            rig, L = arb.rig, arb.GROUPS["legs"]
            rig.policy, rig.lkp, rig.lkd, rig.residual = w["policy"], w["lkp"], w["lkd"], False
            arb.walk_kp, arb.walk_kd, arb.residual = w["walk_kp"], w["walk_kd"], False
            arb.rest[L], arb.cmd_max, arb.cmd_step = w["rest"], w["cmd_max"], w["cmd_step"]
            T.walkings[i], T.walker_on[i] = w["walking"], b["walker_on"]
        a = T.arbs[i]
        assert type(a.rig.policy).__name__ == b["pol"], (i, type(a.rig.policy).__name__, b["pol"])
        qi, vi, _ = self.index(i)
        d.qpos[qi], d.qvel[vi] = b["q"], b["v"]
        for f, x in zip(ARBITER_STATE, b["arb"]):
            setattr(a, f, plans_in(self.plans_got, i, x) if f == "plans" else x)
        a.act.tau = b["tau"]
        for f, x in zip(POLICY_STATE.get(b["pol"], ()), b["pol_state"]):
            setattr(a.rig.policy, f, x)
        T.plans[i], T.pending[i], T.waiting[i] = b["plan"], b["pending"], b["waiting"]
        T.refused[i], T.handoff[i] = b["refused"], b["handoff"]


def later_by(low: dict, lead: int) -> dict:
    """A lowered command (or batch) with its steps (k0) lead control steps later."""
    if low.get("type") == "batch":
        return {**low, "cmds": [later_by(c, lead) for c in low["cmds"]]}
    return {**low, "k0": low["k0"] + lead} if low.get("k0") is not None else low


_ATOM = frozenset((float, int, str, bool, type(None)))   # plain already: returned as they are


def plain(x):
    """A command as plain JSON data (numpy's numbers and arrays as Python's: the same values). Speed-up item 10: the
    Python numbers first and inline (a pitch's rows are thousands of them: up to 40 ms a pitch before), a numeric
    array in one tolist() (its Python numbers: what the element-wise walk gave)."""
    t = type(x)
    if t in _ATOM:
        return x
    if t is list or t is tuple:
        return [v if type(v) in _ATOM else plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): v if type(v) in _ATOM else plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.dtype.kind in "biuf" else plain(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


class Program:
    """The official opponent's program as a platform seat (core/platform_seat.py: plugin.platform_program), in its
    own process: its team (make: PeerTeam or Privileged) on its copy of the match (Mirror), fed every observation in order
    (decide): it decides as it did inside the world; its reply is the commands it sent (plain data) and, when its
    record changed, a note of it (final.json opponent)."""

    def __init__(self, side: str, cfg):
        self.side, self.level = side, int(cfg.level or 1)
        self.m = Mirror(cfg, side)
        self.team = make(self.m, side, self.level)
        self.noted = None                       # the record it last sent

    def decide(self, job) -> dict:
        obs, m = job["obs"], self.m
        m.load(job["k"], obs)
        for k, i, c in obs["heard"]:
            self.team.hear(i, k, c)
        m.sent = []
        self.team.act()
        cmds = [plain(c) for c in m.sent]
        m.sent = None
        rec = plain(self.team.record())
        if rec != obs["state"]["note"] and rec != self.noted:
            cmds.append({"type": "note", "record": rec})
            self.noted = rec
        return {"commands": cmds, "info_steps": self.team.info_steps()}
