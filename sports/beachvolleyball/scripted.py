"""The scripted pair of the match format (levels 1 and 2, peers: information-equivalent to a player; level 3, the
privileged level: privileged.py): two robots that
see the ball as a player's cameras do (peer.py Eyes: its true position plus noise fitted to the camera reference's
perception, 50 Hz, the camera latency, filtered by their own least-squares fit of its flight; the wind read off the
windsocks and measured by the ball's flights; never the other side's robots: the receivers where the rules put them),
command their robots through the same arbiter as a player's (rows of joint targets) and plan through the platform's
planner (plan.py, previews on their own robots). A level is how noisy their sight is (eyes: a scale of the fitted
noise, 1 the camera reference's), how late they react, how far off they aim, how many touches they play (touches: a
beginner plays every ball straight back over; L2 and L3 pass to the partner, who attacks) and whether they serve at
the receiver that has returned their services worse (target: L2, L3). The upper bound (b9.py) and L3 (privileged.py)
read the true state instead (no eyes: read_m, wind_m_s).

They receive with a block (a still straight arm, its wrist on its stop: plan.py), its normal for a pass to the
partner's spot SET or, a level of one touch, back over the net (L2 and L3: an active block, back over when it can,
else the pass, whose partner blocks it back over when no stroke is in time; tactics.Flight.block_aim), standing where the arm meets
the ball (plan.block_plan), planned a step a play (receive: a cheap first plan right after the ball is seen, then each
play one walk's preview and the arm aimed on it, the arm planned again on the trunk at the contact near the end; each
play's cost bounded, the latest plan in force; the upper bound plans its own way, block_best). Before the other side's
service their receivers walk to READY (L2 and L3 staggered: READY_STAGGER); a peer plays a flight once its
reading is steady (STEADY). They serve with two hands, as players do (a recipe of serves.json: servefit.py): the server
turns to aim it, then its left palm tosses the ball (aimed by the toss's previews on the world's copy) while its right
arm winds up and strikes it near the
top of its flight; they attack with the strokes of the library (strokes.py): the attacker walks to where a stroke meets
the pass, aimed into the other
half, and once it stands picks of the strokes whose contact the ball's path meets in time the one the model sends
nearest the aim; a stroke is made only once its preview with the ball (the world's copy) sends it in. Every level aims
its next service by half its last one's landing error. The partner keeps GIVE out of the hitter's way. The levels are set so that simple
players lose to each and L2 beats L1, L3 beats L2 (levels.py; README.md, the calibration).

Planning off the world thread (core 0.4.1, Match.platform_commands): in a match the pair's plays that plan (a block,
an attack, a stroke, a service: searches over previews) never run inside Match.step. A control step's play runs there
only if it plans nothing (the commands it sends take effect at the next step); a play that would plan is made instead
in the pair's own process (planproc: a thread of the world's process held its GIL and stalled the world's steps) from
a snapshot (Ahead: the world copied at step k, pickled, and stepped on PLAN_LEAD steps, SERVE_LEAD
for a service's stroke, RX_LEAD for a touch's first receive play (L2's and L3's receive plays: RX_FRESH's
rx_lead), with the commands in force; a peer's rally as of
the snapshot), as the play of step k + lead, and its commands take effect then,
handed to the Host by due() and recorded as command rows (the replay applies them and never plans); meanwhile the pair
plays nothing more; its next look comes react steps after the snapshot's (at once while it sees nothing to play).
Without a wall clock (core/local.py, the screening, golden) due() waits for the plan: the match is a function of its
inputs; in real time a plan that comes late takes effect at a later boundary (late_steps: a plan
miss). lead 0 (b9.py, drill.py: the upper bound) plays every step at once on the world itself, as before."""
from __future__ import annotations

import copy
import functools
import json
import math
import time
from pathlib import Path

import numpy as np

import court
import navigate as NV
import peer
import plan as P
import planproc
import referee as REF
import strokes as S
import tactics as T
from core.rng import stream
from court import ANTENNA_Y, HALF_L, HALF_W, NET_TOP, SCALE, SERVICE_LINE
from referee import in_service_flight
from tactics import COLS, Flight
from world import OPEN_ARM_GAINS

SETTLE = 50                    # control steps from a placement to the server's first move (the robots settle)
HIGH = 4.0                     # m: the levels' services rise their serve_high above this if a recipe can (a style: no
                               # apex minimum in the official rule)
# Court positions below: set on the 12 x 6 m court of revisions 8-17, times court.SCALE (D7; task 27's bench scaled
# them so); the net's height, reach and aim errors are not scaled.
RECEIVERS = (3.6 * SCALE, 1.5 * SCALE)   # m: where the rules put the receivers (plugin RECEIVERS_X, RECEIVERS_Y: D4)
STEADY = (5, 0.15)             # a peer plays a flight once it has seen it this often and long (the camera reference's
                               # steady estimate: builtin_players.Reference.decide)
READY = (4.0 * SCALE, 1.3 * SCALE)
                               # m: where the pair's receivers wait for a service (off the net, either side of the
                               # middle: b9.py WAIT; the runner goes forwards at 3 m/s, backwards at 1)
READY_NEAR = (3.4 * SCALE, 1.3 * SCALE)
                               # m: the levels' (tech "ready"): a high service dropping short is reached (the
                               # reference's, 40 matches against level 4, now L3, on the 12 m court: its first touch the body
                               # 10 of 61 from 4.0, 0 of 52 from 3.4; 100 services of every kind: 28 points of the
                               # receive from 3.4, 19 from 4.0, 28 from 3.0, which misses more deep ones)
READY_STAGGER = ((2.1 * SCALE, 1.3 * SCALE), (4.2 * SCALE, 1.3 * SCALE))
                               # m: staggered receivers (tech "ready" as two spots), one near the net for the short
                               # services, one deep (beach volleyball has no positional fault: FIVB 7.4); task 27's
                               # bench, 0.35 and 0.7 of the half: L3 19 of 60 short services received against 3
                               # (0.7 court), any 34 of 100 against 30; the old service limit (no short services) 29 of
                               # 60 against 31
SERVE_LEGS = "falcon_legs"     # the server's legs in the rallies it serves (prepare): FALCON on the legs only, which
                               # stands still (on the runner the trunk sways 5-14 deg as it stands: its tosses scattered,
                               # 0 of 4 services legal, 7 of 8 on FALCON)
PLAN_LEAD = 20                 # control steps from a play's snapshot to its effect (planned off the world thread: 2 s
                               # of wall time at x10 for its plans, measured: Team.timing)
SERVE_LEAD = 100               # a service's (its search previews up to SERVE_PREVIEWS tosses: about 3 s of CPU, 8 s on a
                               # cluster node; the server stands still meanwhile): its aim and stroke planned in one play
                               # as soon as the robots settle, the world stepped on to its rows' step: SERVE_AT -
                               # SETTLE, its rows SERVE_AT after the whistle (when servefit rehearsed the recipes:
                               # SETTLES); a recipe served before is previewed once (Team.serve_memo)

SWING, SWING_RISE = 2.0, 1.2                           # the levels' active pass (tech "swing", "rise"): the palm
                                                       # pushing along its normal at 2 m/s through the contact (the most
                                                       # the arm's joint speeds give, plan.block_push), its pass rising
                                                       # 1.2 m (the bent arm's palm, tactics.PUSH_MEFF, sends few passes
                                                       # higher; 2 m left most receives without a pass)
PUSH_Z0 = (1.0, 1.3, 1.6)                              # m: a block back over the net (the last touch) met first at these
                                                       # heights in turn (plan.block_plan): a pass coming down steeply
                                                       # goes over only met higher
RX = {"iters": 100, "normals": 9}                      # the levels' block search per play (receive:
                                                       # plan.block_meet's IK rounds and normals; its cost bounded)
RX_FRESH = {"rx_lead": 2, "rx_grid": (0.06, 0.12)}     # the levels' receive plays: planned rx_lead control
                                                       # steps ahead (in place of RX_LEAD and PLAN_LEAD): the fresher
                                                       # a play (its snapshot to its effect), the better the receive
                                                       # (task 30's seat bench, L3, 200 services: lead 20 46
                                                       # received well, 10 71, 5 82); live, as far ahead as such plays
                                                       # take (live_lead). rx_grid: m, a play that previews the walk
                                                       # tries its goal moved this far too (6 ways each), each in a
                                                       # fork at once, the best kept (receive; 80 -> 94 of 200)
LIVE_S = {"receive": 0.25, "rx1": 1.15, "rx": 0.8}    # s: live (a platform seat with a wall clock), a receive play is
LIVE_Q, LIVE_N, LIVE_MAX = 0.5, 8, 60                  # planned at least as far ahead as this quantile of the pair's
                                                       # last LIVE_N plays of its kind took (a touch's first; its
                                                       # second, the walk previewed; the others) at the match's pace,
                                                       # these before it has 3 (about a Xeon 8592+'s medians):
                                                       # about on time, its walk and arm take effect near the step its
                                                       # previews start from (late, the walk starts later than
                                                       # planned, the arm's rows skip the steps past or are refused;
                                                       # later still on time, the walk starts later: task 30's seat
                                                       # bench at x2, L3, 200 services: lead 2 18 received
                                                       # well, these 29, the 0.9 quantile 26, 0.8 x these 21); at
                                                       # most LIVE_MAX control steps (a play's state that old is
                                                       # worth little)
# L1, a beginner: slow (0.25 s), aims loose, serves high, short and in the middle, plays every ball straight back.
# eyes: the level's sight, x the camera reference's noise (revision 18, task 27's bench: L3, now L2, 1 -> 0.25 received 7 -> 17
# of 100 legal services on the 0.7 court; revisions 18-23 graded the levels by sight, 4, 1, 0.25). target: serves at
# the receiver that returns them worse. legs: each
# level's walker (World.give; the user's decisions of 10-22: the runner for every level, FALCON only for
# the players; the server on SERVE_LEGS while it serves).
# The levels see and receive alike (the user's decision of 11-02, task 41): the same sight (EYES: L3's, now L2's, s of revision
# 18-23) and the same receive (RECEIVE: the active block, the receivers staggered, rx_lead, rx_grid); they differ only in
# reaction (react: control steps, 0.25, 0.20, 0.15 s), touches, aim and services.
# Their service is received by task 42's policy (tech "policy"; the user's decision of 11-02, rev 25): both receivers
# from the toss until the first touch (Team.policy_play), the planner after it.
EYES = 0.25
POLICY = Path(__file__).resolve().parent / "receiver" / "receiver_g1.npz"   # the receiving policy's weights
RX_EVERY = 2                                           # control steps a policy step (50 Hz, as it was trained)
SECOND = POLICY.with_name("second_g1.npz")             # the second touch's policy (task 42, 11-03; tech "second"): the
                                                       # partner from our receive until its touch (Team.second_play)
SECOND_STEPS = 300                                     # control steps it plays at most (the pass is down by then)
SECOND_AFTER = 30                                      # control steps it plays on after the partner's touch (trained
                                                       # on 1 s after it: a fall then a failure; task 42)
RECEIVE = {"swing": SWING, "rise": SWING_RISE, "ready": READY_STAGGER, **RX, **RX_FRESH, "policy": True,
           "second": True}
LEVELS = {1: {"react": 25, "aim_m": 3.0, "touches": 1, "eyes": EYES, "serve_x": (3.0 * SCALE, 4.6 * SCALE),
              "serve_y": 0.6 * SCALE, "serve_aim_m": 0.3, "serve_high": 0.6, "legs": "runner", "families": ("mid",),
              **RECEIVE, "second_react": 25, "second_err": 0.07},
          2: {"react": 15, "aim_m": 0.6, "touches": 2, "eyes": EYES, "serve_x": (1.5 * SCALE, 5.6 * SCALE),
              "serve_y": 2.3 * SCALE, "serve_aim_m": 0.6, "serve_high": -HIGH, "target": True, "legs": "runner",
              "families": ("mid", "short", "deep"), "serves": "serves_fast.json", **RECEIVE,
              "second_react": 5, "second_err": 0.0}}
                                                       # serves: the level's service table (default serves.json; L2
                                                       # and L3: the flat, fast ones, servefit.py --fast; recipes;
                                                       # L2 no apex wish: -HIGH)
                                                       # (revision 35, the unified level rule of 11-06: three official
                                                       # levels; L2 is the peer level 3 of revisions 18-34, the peer
                                                       # level 2 of then dropped (it did not beat L1 head to head:
                                                       # 36 of 60), level 4 became L3: README.md, the calibration)
LATENCY = 2                                            # control steps: a look usable this late (sport.toml
                                                       # [observation] latency_steps: a player's frames)
TOP = 3                                                # L3, the strongest level (privileged.py: non-peer; team())
KEYS = {1: 1, 2: 3, TOP: 4}                            # a level's random streams' name (stream(cfg, "scripted/<key>")):
                                                       # its number in revision 34 (L2 was level 3, L3 level 4), so
                                                       # each level draws as it did
COURT = (HALF_L, HALF_W, NET_TOP, ANTENNA_Y, SERVICE_LINE)
SET = (1.8, 0.0)                                       # where the pass goes (x from the net, y): the attack is made there
DEFEND = 4.0 * SCALE                                   # m off the net: where the pair waits after its attack
GIVE = 0.8                                             # m: the partner keeps at least this far from where the hitter
                                                       # stands (two robots after one ball meet arm to arm)
RISE = 0.8                                             # m: a block's pass rises at least this above the contact
                                                       # (a tech's "rise"; its "swing", m/s: the levels'
                                                       # receive an active block, plan.block_push)
SERVE_TURN = 0.7                                       # rad: the server faces at most this far off the net
SERVE_AT = 150                                         # control steps from the whistle to a service's rows: as its
                                                       # recipes were rehearsed (servefit.SETTLES), FALCON's stance
                                                       # settled; the server serves facing as it stands (a turn on its
                                                       # feet changes how its stroke meets the ball)
SERVE_TRIES = 4                                        # recipes (their tosses aimed) tried at one heading
SERVE_PREVIEWS = 16                                    # previews one service's search makes at most (its cost bounded:
                                                       # SERVE_LEAD); none legal: the best of them is served
SERVE_TURN_TOL = 0.1                                   # rad: a recipe tried at the heading turned to if aimed within
SERVE_RETRY = 120                                      # control steps after SERVE_AT that other recipes are tried
                                                       # while none previewed is legal (the 5 s clock: 12.4.4)
SERVE_LAST = 360                                       # control steps after the whistle a live service's search stops
                                                       # (the world's step by the wall clock: Team.now_k) and the best
                                                       # previewed is served: its contact 75 steps after its rows, the
                                                       # seat's round trip, before 12.4.4's 500
SERVE_AFTER = 10                                       # control steps a service's preview watches after its contact
GAP = 0.04                                             # m: a stroke meets the ball whose centre passes this close
                                                       # (across) to its contact's
PREVIEWS = 6                                           # strokes previewed for one hit
TOSS_TRIES = 4                                         # a service's toss aimed by its preview's released ball
SEARCH = 8                                             # a stroke's timing made up by its previews' balls; a
                                                       # service's toss aimed again (BALL_SCATTER)
BALL_SCATTER = 0.015                                   # m: how far a service's toss is aimed off the recipe's ball
DELAYS = np.arange(-0.03, 0.0301, 0.002)               # s: a stroke's timing tried against the ball along its preview
MARGIN = (0.15, 0.1)                                   # m: in the pair's model a ball lands this far inside the lines
                                                       # and passes this far above the net (and the service's 4 m)
NET_CLEAR = 0.45                                       # m: no stroke from a pelvis closer to the net
BEST_AZ = np.radians((30.0, 50.0, 70.0))               # the upper bound's blocks (tech "late"): the arm this far
                                                       # outwards of the heading,
BEST_AZ_COST = 0.05                                    # m a stance's rank loses per rad of it (the arm far out leans
                                                       # the robot more);
BEST_TRIES = 6                                         # the nearest stances previewed;
BEST_FIX = (0.4, 0.25)                                 # s before the contact: the arm planned again (and at "late");
BEST_ITERS = 200                                       # rounds of its arm's posture (plan.block_arm; the levels' 60);
BEST_AIM = 2                                           # times its walk's goal is moved by where a preview stops it;
BEST_PREVIEWS = 2                                      # times its arm is planned again on a preview's trunk;
                                                       # (a tech may bound the search: tries, iters, aims, previews and
                                                       # normals, plan.block_meet's; L3's, in real time)
BEST_TILT, BEST_WAIST = math.radians(5.0), 0.35        # rad: a trunk leaning more is turned back by the waist (its roll
                                                       # and pitch at most this far)
BEST_BALL, BEST_AFTER = True, 10                       # its previews fly the true ball too (World.preview ball): a block
                                                       # whose preview receives it (received) first; a late plan only
                                                       # if the arm sent does not; control steps watched past the contact
RECEIVED = (0.6, 0.15)                                 # m: a preview's receive rises this far, lands this far inside
BEST_LEAN = (math.radians(65.0), 0.3)                  # rad: a block's normal rising above this, the trunk leaned back
                                                       # as far (at most 0.3 rad: Team.braced)
BEST_REAIM = 2                                         # times its walk's goal is moved by its heel's miss of the path
RX_FIX = 0.5                                           # s before the contact: the levels' walk no longer
                                                       # planned again, only the arm (receive)
RX_LATE = 0.12                                         # s before the contact: nothing planned again
RX_THERE = 0.03                                        # m: a walk's preview stopping this near its stance is not
                                                       # made again while the stance moves less (receive)
RX_PREVIEWS = 1                                        # times a play's arm is planned again on its preview's trunk
RX_FIX_PREVIEWS = 2                                    # ... and near the contact (its previews short)
RX_WALK_PREVIEWS = 0                                   # ... and in a play that previewed the walk
RX_AIM = 0.4                                           # m: a walk's goal moved at most this far off its stance
RX_JUMP = 1.0                                          # m: a stance this far off the last one planned is taken only
                                                       # if the next play's reading has it too (a peer's misreading)
RX_LEAD = 10                                           # control steps a touch's first receive play is planned ahead
                                                       # (cheap: no preview; then PLAN_LEAD)
RX_SPOT = (1.0, 0.0)                                   # (x off the net, y): the partner waits there for the pass
                                                       # (policy_play) and sends it back over: met there 1.3-1.6 m up,
                                                       # a block at SWING returns it in almost any wind (11-03:
                                                       # tactics.block_aim, 30 winds; 1.9 m off the net, about 1 in 8)
RX_MEET_Z = 1.0                                        # m: the receiver meets the service about where it comes down
                                                       # through this height (the partner's spot clear of there)
RX_AZ_COST = 0.05                                      # m a stance's rank loses per rad of its arm's outward angle
RX_KEEP = True                                         # a block whose commands in force receive the ball in their
                                                       # preview is kept (receive: no new walk or arm for it), at any
                                                       # time before the contact; False: only within RX_FIX of it


class Defer(Exception):
    """A play that plans, met on the world thread: it is made off it (Team.act); its argument: the gate it passed
    (Team.gate), which the play made off the thread passes too."""


VOLATILE = ("m", "lead", "planning", "job", "ready", "done", "n_jobs", "pool", "procs", "timing", "outbox", "defer",
            "passed", "clock")
ROLLBACK = ("wait", "serving", "seen", "aimed", "serve_err", "served_to", "planned", "attack", "ball_key", "block")
                                                       # what a play may change before it meets a plan (and its random
                                                       # stream): put back then (Team.act)
                                                       # (the pair's own bookkeeping: not part of a play's memory)


class Team:
    def __init__(self, match, robots, level, lead=PLAN_LEAD, tech=None, lag=None):
        self.m, self.robots, self.tech = match, robots, tech or LEVELS[level]
        self.lead = lead                                # 0: every play at once on the world itself
        self.lag = lag                                  # a platform seat's (Seat): the steps from the state it sees to
                                                        # the first its commands can take effect at (L + the act path's
                                                        # lead: Volley.seat_lag); None: in the
                                                        # world (the tools' pair)
        self.planning = lag is not None                 # the Host asks for the pair's commands (due): it plans. A
        self.job, self.ready, self.done = None, [], -1  # replay never does (the rows carry the commands): the play
        self.n_jobs, self.pool, self.outbox, self.defer = 0, None, None, False   # being planned; rows due; the step
        self.procs = 0                                  # its planner's processes for a play's parts (planproc.pmap;
                                                        # a platform seat live: its CPUs but the program's and the planner's)
        self.passed = None                              # the gate a play off the thread passed at its snapshot
        self.rx_refused = set()                         # a platform seat's robots whose plan its copy saw refused
        self.clock = None                               # a platform seat live (Seat.decide): (the world's step it last
                                                        # heard of, the wall clock then, steps a wall second): now_k
        self.timing = {"jobs": 0, "late": 0, "late_steps": [], "plan_s": [], "serve_s": [], "waited_s": [],
                       "inline": 0, "live_s": {}}       # (adopted; live_s: a seat's receive plays by kind, live_lead)
        self.ch = {}                                    # robot -> (placement, channels): plan.channels
        self.control = "open" if robots[0] in match.W.open else "arbiter"   # its robots' arbiter: its strokes' table and
                                                        # its services' recipes measured on it
        self.gains = OPEN_ARM_GAINS if self.control == "open" else {}   # its strokes' and services' gains (world.py)
        self.g = stream(match.cfg, f"scripted/{KEYS.get(level, level)}")
        ball = match.W.spec["ball"] | {"air_density_kg_m3": match.W.spec["air_density_kg_m3"]}
        if self.tech.get("eyes"):                       # a peer: its sight (peer.Eyes), the windsocks, then flights
            self.eyes = peer.Eyes(self.tech["eyes"], stream(match.cfg, f"eyes/{KEYS.get(level, level)}"),
                                  LATENCY if lag is None else 0)   # (a seat's world: L steps late already)
            self.winds, self.wind_seen = [self.eyes.socks(match.W.wind)], -1
            self.flight = Flight(ball, self.winds[0])
        else:                                           # the truth (read_m, wind_m_s off it)
            self.flight = Flight(ball, match.W.wind[:2] + self.g.normal(0, self.tech["wind_m_s"], 2))
            self.eyes = None
        self.stand = match.robot_spec["walking"]["stand_trunk_m"]
        self.misses, self.served_to = {}, None   # the receivers' services not returned (the serves won), whose
        self.serve_memo = {}                    # (server, recipe) -> its last legal service's toss (the robot's frame)
                                                # and stroke delay: tried first, one preview (serve_stroke); False: a
                                                # search found none (the recipe tried last: serve)
        self.serve_err, self.aimed = {}, None    # half -> our services' landing (x, y) past their aim (half the
        self.new_rally()                         # error more after each)

    def prepare(self):
        """Before a rally's placement (Volley.setup; a robot's policy starts fresh there): each robot's legs, the level's
        (World.give), the server's SERVE_LEGS."""
        give_legs(self.m.W, self.robots, self.m.server, self.tech)

    def new_rally(self):
        self.watch(over=True)
        p = self.m.points[-1] if self.m.points else None         # our service won the last point: its receiver
        if p and self.served_to is not None and p["server"] in self.robots and p["winner"] == self.m.team[p["server"]]:
            self.misses[self.served_to] = self.misses.get(self.served_to, 0) + 1   # did not return it
        self.served_to = None
        if self.job is not None:                                 # a play of the last rally: dropped (its process
            self.job["fut"].cancel()                             # finishes unused)
        self.job, self.ready = None, []
        self.planned, self.wait, self.block = None, int(self.tech["react"]), None
        self.ball_key = None                                     # (our side, our touches) while we have the ball: a
                                                                 # new one, a new block
        self.serving, self.attack = None, None                   # the service's plan and step; the attack's plan
        self.aimed, self.seen = None, None                       # (half, aim) of our service in flight, its flight
                                                                 # seen (last state)
        self.rx_reset = (getattr(self, "rx_policy", None) is not None    # (the last rally's: rx_edges; a policy
                         or getattr(self, "sp", None) is not None)       # played in it)
        self.rx_policy = None                                    # their service: the policy's state while it
                                                                 # plays (policy_play), False once it handed over
        self.sp = None                                           # the second touch's policy: its state while it
                                                                 # plays (second_play), False once done
        self.sp_t = None                                         # the touch it played after (once each: the
                                                                 # touch's time)

    # ------------------------------------------------------------------ the world thread and the pair's own
    def act(self):
        """The pair's part of control step k (Volley.control, before the world steps): lead 0, its play at once; else,
        while no play is being planned, its play if it plans nothing (its commands into rows due at k + 1), or the
        play of step k + lead planned in the pair's process from a snapshot now (think)."""
        m = self.m
        if self.peer() and not m.k % peer.EVERY and (self.planning or not self.lead):
            self.look()
        self.rx_edges()
        if not self.lead:
            return self.play()
        if not self.planning or m.k <= self.done:
            return
        if self.job is not None:                                 # (their service: the policy plays at once; a play
            if not (self.policy_on() or self.second_on()):       # planned before it, dropped)
                return
            self.job["fut"].cancel()
            self.job = None
        saved = copy.deepcopy(({k: self.__dict__[k] for k in ROLLBACK if k in self.__dict__}, self.g.bit_generator.state))
        self.outbox, self.defer = [], True
        try:
            self.play()
        except Defer as gate:                                    # (nothing was sent before a plan: play() sends only
            self.__dict__.update(saved[0])                       # after its plans, or plans nothing)
            self.g.bit_generator.state = saved[1]
            self.submit(self.memory(), gate.args[0] if gate.args else None)
        else:
            self.timing["inline"] += 1
            if self.outbox:                                      # (handed over at k + 1 on the world of step k: core 0.4.7)
                self.ready.append((m.k + 1, {"type": "scripted", "cmds": self.outbox, "decided_step": m.k + 1,
                                             "info_steps": {"truth": m.k}}))
        finally:
            self.outbox, self.defer = None, False

    def memory(self) -> dict:
        """A copy of what the pair's plays read and change (not its bookkeeping, VOLATILE; its channels' rows are only
        ever replaced, never changed: copied two levels deep)."""
        out = copy.deepcopy({k: v for k, v in self.__dict__.items() if k not in VOLATILE and k != "ch"})
        out["ch"] = {i: (placed, dict(ch)) for i, (placed, ch) in self.ch.items()}
        return out

    def submit(self, saved, gate=None):
        """The play of step k + lead planned in the pair's process (planproc) from the match now (Ahead: its world
        pickled here, under the world's lock), from the pair's memory `saved`, passing `gate` (the one it passed now)."""
        m = self.m
        fresh = self.tech.get("rx_lead") if self.lead else None        # (a receive play: tech rx_lead)
        lead = (SERVE_LEAD if gate == "serve" else fresh if fresh and gate in ("receive", "rx") else
                RX_LEAD if gate == "receive" and self.lead else self.lead) + (self.lag or 0)
        kind = ("rx1" if self.block is not None and not self.block["steps"] else gate) if gate == "rx" else gate
        if fresh and kind in LIVE_S:
            lead = max(lead, (self.lag or 0) + self.live_lead(kind))
        self.n_jobs += 1
        if self.pool is None:
            self.pool = planproc.Worker(m.W.xml, m.W.n, m.W.model, self.procs)
        self.job = {"id": self.n_jobs, "k": m.k, "k_eff": m.k + lead, "serve": gate == "serve", "kind": kind}
        ahead = Ahead(m, referee=not self.peer())
        self.job["fut"] = self.pool.submit(think, (type(self), self.lead, saved, ahead, lead, gate, self.clock),
                                           shared=[*m.W.weights(), m.body, m.W.xml])

    def due(self, k: int, wait: bool = True) -> list:
        """The pair's command rows that take effect at the boundary before step k (Volley.platform_commands): the rows
        of plays made on the world thread, then the play planned in its process once its step has come and the plan is
        done (wait: no wall clock, waited for; else a plan not done comes at a later boundary, with its late_steps). A
        late service starts its rows then (the server stands still: its toss and stroke only move on)."""
        self.planning = True
        out = [r for kk, r in self.ready if kk <= k]
        self.ready = [x for x in self.ready if x[0] > k]
        j = self.job
        if j is None or j["k_eff"] > k or "row" in j or not (wait or j["fut"].done()):
            return out
        t0 = time.perf_counter()
        state, cmds, plan_s = j["fut"].result()                 # (the planner's error raised here)
        self.timing["waited_s"].append(time.perf_counter() - t0)
        self.timing["serve_s" if j["serve"] else "plan_s"].append(plan_s)
        late = k - j["k_eff"]
        if late and j["serve"]:
            cmds = [[i, dict(c, k0=c["k0"] + late) if "k0" in c else c] for i, c in cmds]
        j["state"], j["row"] = state, {"type": "scripted", "job": j["id"], "cmds": cmds, "decided_step": j["k_eff"],
                                       "info_steps": {"truth": j["k"]},          # (core 0.4.7: handed over at its
                                       # effect step as a seat's act at its receipt step; its world: the snapshot's)
                                       **({"late_steps": late} if late > 0 else {})}
        return out + [j["row"]]

    def install(self, row) -> dict:
        """A row takes effect (the Host's apply at its boundary; a replay's recorded row): its commands sent in turn;
        live, a planned play's memory becomes the pair's (its step's play done)."""
        why = [w for i, c in row.get("cmds", []) if (w := self.m.W.command(int(i), c))]
        self.adopt(row)
        return {"effect_step": self.m.k, **({"refused": why} if why else {})}

    def adopt(self, row):
        """A row of ours took effect: the play planned for it done, its memory the pair's."""
        j = self.job
        if j is not None and j.get("row") is not None and row.get("job") == j["id"]:
            self.__dict__.update({k: v for k, v in j["state"].items() if k != "eyes"})   # (its looks: the world's)
            self.wait = max(1, self.wait - (self.m.k - j["k"]))   # (its next look react steps after its snapshot's)
            self.job, self.done = None, self.m.k
            self.timing["jobs"] += 1
            if row.get("late_steps"):
                self.timing["late"] += 1
                self.timing["late_steps"].append(row["late_steps"])

    def take(self, b: int, live: bool) -> list:
        """(A platform seat, Seat.) The rows to send after the play of boundary b: the plays made at once, then the
        play planned in the pair's process once it is done (live: as soon as it is; without a wall clock at the
        boundary where a reply still takes effect at its step, k_eff - lag, waited for there: the match a function of
        its inputs). The serve row says so (Volley.platform_apply: a late service starts its rows then)."""
        out = [{k: v for k, v in r.items() if k not in ("decided_step", "info_steps")} for _, r in self.ready]
        self.ready = []
        j = self.job
        if j is not None and "row" not in j and (j["fut"].done() if live else b >= j["k_eff"] - self.lag):
            state, cmds, plan_s = j["fut"].result()            # (the planner's error raised here)
            self.timing["serve_s" if j["serve"] else "plan_s"].append(plan_s)
            if j["kind"] in LIVE_S:
                self.timing["live_s"].setdefault(j["kind"], []).append(plan_s)
            j["state"], j["row"] = state, {"type": "scripted", "job": j["id"], "cmds": cmds, "k_eff": j["k_eff"],
                                           "plan_s": round(plan_s, 3), **({"serve": True} if j["serve"] else {})}
            out.append(j["row"])
        return out

    def timing_report(self) -> dict:
        """Its planning against its budgets (measurement only): plays planned off the world thread and made on it, the
        late ones (control steps), the plans' seconds (p50, p99, max; in a rally, of a service) and, without a wall
        clock, the waits."""
        t = self.timing
        q = lambda v, p: round(float(np.percentile(v, p)), 3) if v else None    # noqa: E731
        return {"lead": self.lead, "serve_lead": SERVE_LEAD, "planned": t["jobs"], "inline": t["inline"],
                "late": t["late"], "late_steps_max": max(t["late_steps"], default=0),
                **{k: {"n": len(t[k]), "p50": q(t[k], 50), "p99": q(t[k], 99), "max": q(t[k], 100)}
                   for k in ("plan_s", "serve_s")},
                "waited_s_max": round(max(t["waited_s"], default=0.0), 3)}

    def plans(self, gate=None):
        """At the start of a play that plans (after `gate`, if it passed one): on the world thread (act), made off it
        instead."""
        if self.defer:
            raise Defer(gate)

    def gate(self, name, ok) -> bool:
        """A play's gate (when it may start to plan: the server turned, the hitter standing at its stance): ok; off the
        thread, the gate its snapshot passed passes (its snapshot is `lead` steps older than its world)."""
        return ok or self.passed == name

    def live_lead(self, kind) -> int:
        """Live (clock): the control steps a receive play of this kind takes at the match's pace (LIVE_Q of the
        pair's last LIVE_N, LIVE_S before 3; LIVE_MAX at most); 0 without a clock."""
        if self.clock is None:
            return 0
        v = self.timing["live_s"].get(kind, [])[-LIVE_N:]
        return min(LIVE_MAX, math.ceil((float(np.quantile(v, LIVE_Q)) if len(v) >= 3 else LIVE_S[kind]) * self.clock[2]))

    def now_k(self) -> float:
        """The world's step now: the match's own; a platform seat's play planned live (clock), the step the world
        has reached by the wall clock (the last it heard of, on at the match's pace since)."""
        c = self.clock
        return self.m.k if c is None else c[0] + (time.monotonic() - c[1]) * c[2]

    def overdue(self, s) -> bool:
        """A live service out of time (SERVE_LAST steps after its whistle by now_k): the best previewed served."""
        return self.clock is not None and self.now_k() >= s["t0"] + SERVE_LAST

    def send(self, i, low):
        """A low-level command for robot i: at once (lead 0), else into the play's rows (and on the snapshot's world,
        so that the play's later previews see it)."""
        if self.outbox is None:
            return self.m.W.command(i, low)
        self.outbox.append([int(i), plain(low)])
        return self.m.W.command(i, low) if isinstance(self.m, Ahead) else None

    # ------------------------------------------------------------------ a play
    def play(self):
        m = self.m
        r = m.rally
        key = (r.owner, r.hits) if r.owner == m.side_of_robot(self.robots[0]) else None
        if key != self.ball_key:                         # a touch of ours since: the block of the last ball is done
            self.ball_key, self.block = key, None
        if self.policy_play() or self.second_play():     # their service: the receiving policy plays, then the
            return                                       # second touch's
        if self.peer() and any(n > self.wind_seen for n, _ in self.eyes.done):
            self.plans()                                 # a flight seen long enough: the wind it measured
            self.measure_wind()
        if not r.served:                                 # the service is the server's own timing, not a reaction
            if m.server in self.robots:
                self.serve()
            elif self.planned is None:
                self.stand_ready()
            return
        self.watch()
        if self.attack and self.strike():                # an attack's stroke once its robot stands
            return
        self.wait -= 1
        if self.wait > 0:
            return
        h = m.side_of_robot(self.robots[0])
        hits = r.hits if r.owner == h else 0
        own = r.last is not None and r.last.get("robot") in self.robots      # (our own pass: no steady estimate)
        ball = None if hits >= 3 else self.see(None if own else STEADY)
        if ball is None:                                         # (nothing seen of this flight yet: a look again at
            self.wait = int(self.tech["react"]) if hits >= 3 else 0     # the next step)
            return
        path = self.flight.path(*ball)
        nxt = hits + 1 if r.owner == h else 1
        if not self.coming(path, h):                     # going (or gone) to the other half: not ours to play
            return self.away(h)
        self.wait = int(self.tech["react"])
        last = r.last.get("robot") if r.owner == h and r.last else None
        if self.role(nxt) == 3 and nxt > 1 and not (self.block and self.block["nxt"] == nxt):
            self.plan_attack(path, h, last, ball)
            if self.attack is None and self.tech.get("swing"):  # (no stroke in time for the pass: an active
                self.plan_block(path, h, nxt, last, ball)        # block sends it back over)
        else:
            self.plan_block(path, h, nxt, last, ball)

    def policy_on(self) -> bool:
        """Their service, from the toss until the first touch after it (tech "policy"): the receiving policy plays."""
        m, r = self.m, self.m.rally
        return (bool(self.tech.get("policy")) and self.rx_policy is not False and m.server not in self.robots
                and r.tossed and (not r.served or in_service_flight(r)))

    def rx_edges(self):
        """(Before a play, outside its rollback: never lost to a Defer.) The policy's ends: handed over (the first
        touch: the robots it drove told to stop walking, the partner on its way to the pass not; the planner's play
        from then) and a new rally after a rally it
        played (its last commands may take effect after the placement, the platform applying rows of the last rally:
        a walk would go on all rally: both robots stopped, their waist and arms to where they were placed)."""
        m, cmds = self.m, []
        stop = {"type": "walk", "v": [0.0, 0.0, 0.0]}
        if isinstance(self.rx_policy, dict) and not self.policy_on():
            rp, r = self.rx_policy, m.rally
            cmds = [[i, stop] for i in self.robots if i != rp.get("set")]
            self.rx_policy, self.wait = False, 0             # (our own pass: seen all along, no reaction to wait)
            if (self.tech.get("second") and SECOND.exists() and rp.get("set") is not None and r.last
                    and r.last.get("robot") == rp["who"] and r.hits == 1):
                e = self.tech.get("second_err", 0.0)                 # our receive: the partner the policy's;
                self.sp = {"who": rp["set"], "k0": m.k, "st": None, "touch": None,   # a level's error of the
                           "err": (self.g.normal(0, e, 3), self.g.normal(0, 2 * e, 3)) if e else None}   # pass
                self.sp_t = r.last.get("t")
        r, h = m.rally, m.side_of_robot(self.robots[0])
        if (not isinstance(self.sp, dict) and self.rally_second() and r.received and r.owner == h and r.hits == 1
                and r.last and r.last.get("robot") in self.robots and r.last.get("t") != self.sp_t):
            self.sp = {"who": next(i for i in self.robots if i != r.last["robot"]), "k0": m.k, "st": None,
                       "touch": None, "err": None, "rally": True}   # a rally's first touch of ours (a pass): the
            self.attack, self.sp_t = None, r.last.get("t")         # partner the policy's (RX_SPOT: rx_partner)
        if isinstance(self.sp, dict) and not self.second_on():
            cmds.append([self.sp["who"], stop])
            self.sp, self.wait = False, 0
        if self.rx_reset:
            self.rx_reset = False
            cmds = [[i, c] for i in self.robots for c in
                    (stop, {"type": "plan", "groups": ["waist", "arms"], "q": [plain(m.W.arbs[i].q_b[12:29])]})]
        if not cmds:
            return
        if not self.lead:
            for i, c in cmds:
                m.W.command(i, c)
        elif self.planning:
            self.ready.append((m.k + 1, {"type": "scripted", "cmds": cmds, "decided_step": m.k + 1,
                                         "info_steps": {"truth": m.k}}))

    def rally_second(self) -> bool:
        """Whether a rally's first touch of ours (not the service's receive: policy_play's) hands the partner to the
        second touch's policy too: a level of two touches (tech second; L1 sends its first touch over)."""
        return bool(self.tech.get("second")) and SECOND.exists() and self.tech.get("touches", 2) >= 2

    def second_on(self) -> bool:
        """From our receive (the receiving policy's touch) until SECOND_AFTER control steps after the next touch (the
        partner's or any), at most SECOND_STEPS: the second touch's policy plays the partner."""
        sp, m = self.sp, self.m
        if not isinstance(sp, dict):
            return False
        r = m.rally
        if sp["touch"] is None and (r.hits != 1 or r.owner != m.side_of_robot(self.robots[0])):
            sp["touch"] = m.k
        return m.k - sp["k0"] < SECOND_STEPS and (sp["touch"] is None or m.k - sp["touch"] < SECOND_AFTER)

    def second_play(self) -> bool:
        """Our receive's pass played by the second touch's policy (task 42's, receiver/receiver.py's network with
        SECOND's weights, 50 Hz): the partner, from where it waited for the pass (RX_SPOT), sends it over the net; the
        ball as the pair sees it (no reaction: our own pass, seen all along; none until it has an estimate). The
        receiver stands (stopped at the hand-over). True while it plays."""
        if not self.second_on():
            return False
        m, sp = self.m, self.sp
        if (m.k - sp["k0"]) % RX_EVERY:
            return True
        i = sp["who"]
        ball = self.see() if m.k - sp["k0"] >= self.tech.get("second_react", 0) else None   # (a level's: tech)
        if ball is not None and sp["err"] is not None:
            ball = (ball[0] + sp["err"][0], ball[1] + sp["err"][1])
        h = m.side_of_robot(self.robots[0])
        if ball is not None and sp.get("rally") and not self.coming(self.flight.path(*ball), h):
            sp["k0"] = m.k - SECOND_STEPS                # (our first touch sent it over: the planner's again)
            return True
        sp["st"] = self.policy_step(second(), i, sp["st"], ball, h)
        self.rx_refused.clear()
        return True

    def policy_step(self, net, i, st, ball, h):
        """One step of a policy (receiver.Receiver `net`, shared: its state per robot) for robot i from its state st
        (None: fresh, from the arms' targets now; a refused plan: on from the arms' targets, upper_ahead), seeing ball
        (or None) on half h: its commands sent; its state after."""
        if st is None:
            net.reset(self.m.W.arbs[i].q_b[12:29])
        else:
            net.raw, net.cmd, net.ub = (x.copy() for x in st)
            if i in self.rx_refused:                     # its last rows never came: on from the arms' targets
                net.ub = upper_ahead(self.m.W.arbs[i], self.lag or 0)
        walk, rows = net.act(net.observe(rx_state(self.m.W, i), ball, h))
        for c in net.commands(walk, rows):
            self.send(i, c)
        return net.raw.copy(), net.cmd.copy(), net.ub.copy()

    def policy_play(self) -> bool:
        """Their service received by the policy (receiver/receiver.py, task 42's: a 50 Hz network that gives the
        runner a walking command and the waist and arms their targets) in place of the planner, both our robots, every
        RX_EVERY control steps from their toss until the first touch: the ball seen `react` control steps after the
        service (a peer level by its eyes, a steady flight; L3 the truth) and given to the robot nearer where it
        comes down (by the pair's flight; none if it is not coming to us), the other seeing none until then; from
        then the other is the planner's, on its way to where the pass goes (RX_SPOT, clear of the receiver: 11-03, the
        partners stood 1.3 m off the pass and the pair won 3 % of the rallies after a good receive). True while it
        plays; once it hands over the planner plays on (the pass, the attack)."""
        if not self.policy_on():
            if self.rx_policy is not None:
                self.rx_policy = False
            return False
        m, h = self.m, self.m.side_of_robot(self.robots[0])
        if self.rx_policy is None:                       # (the toss: it takes both robots over as they stand)
            self.rx_policy = {"k0": None, "who": None, "st": {i: None for i in self.robots}}
        rp = self.rx_policy
        if m.rally.served and rp["k0"] is None:
            rp["k0"] = m.k
        if m.k % RX_EVERY:
            return True
        ball = self.see(STEADY) if rp["k0"] is not None and m.k - rp["k0"] >= int(self.tech["react"]) else None
        if ball is not None and rp["who"] is None:
            path = self.flight.path(*ball)
            if self.coming(path, h):
                land = path[-1][1][:2]
                rp["who"] = min(self.robots, key=lambda i: math.dist(self.pos(i), land))
                rp["set"] = next(i for i in self.robots if i != rp["who"])     # the partner off the policy: to where
                got = self.flight.down_through(path, RX_MEET_Z)               # the pass goes (RX_SPOT), clear of
                at = land if got is None else got[1][:2]                       # the receiver
                spot = self.clear_of(np.array((h * RX_SPOT[0], RX_SPOT[1])), at, h)
                self.intent(rp["set"], {"type": "move", "x": spot[0], "y": spot[1], "yaw": 0.0 if h < 0 else math.pi})
        rx = receiver()
        for i in self.robots:
            if i == rp.get("set"):
                continue
            rp["st"][i] = self.policy_step(rx, i, rp["st"][i], ball if i == rp["who"] else None, h)
        self.rx_refused.clear()
        return True

    def see(self, steady=None):
        """The ball as the pair judges it now: (position, velocity) by its sight (a peer), or the truth off by read_m
        (per look); None if it has not seen this flight yet (steady: (looks, s) at least, a peer's)."""
        if self.peer():
            return self.eyes.state(self.flight, float(self.m.W.data.time), steady)
        b, e = self.m.W.ball, self.tech["read_m"]
        return b.p + self.g.normal(0, e, 3), b.v + self.g.normal(0, 4 * e, 3)

    def measure_wind(self):
        """A peer's reading of the wind: the windsocks', then the mean with the winds its flights measured
        (peer.wind)."""
        for n, obs in self.eyes.done:
            if n > self.wind_seen:
                w = peer.wind(self.flight, obs)
                if w is not None:
                    self.winds.append(w)
                self.wind_seen = n
        self.flight.wind = np.r_[np.mean(self.winds, axis=0), 0.0]

    def peer(self) -> bool:
        """Whether the pair sees as a peer (its level's eyes; the upper bound, b9.py BEST, and L3 read the truth)."""
        return bool(self.tech.get("eyes")) and self.eyes is not None

    def look(self):
        """(The world's thread, every peer.EVERY steps.) A peer's look at the ball in flight (peer.Eyes.look)."""
        m, b = self.m, self.m.W.ball
        if b.held is not None:
            return
        r, t = m.rally, float(m.W.data.time)
        self.eyes.look(t, b.p, m.side_of_robot(self.robots[0]), t - (r.last["t"] if r.last else r.whistle_t))

    def receivers(self, i) -> list:
        """The other side's robots and where they stand: a peer's, where the rules put them at the service (plugin
        RECEIVERS_X, RECEIVERS_Y); else their true places."""
        them = [k for k in range(4) if self.m.team[k] != self.m.team[i]]
        if not self.peer():
            return [(k, self.pos(k)) for k in them]
        h = -self.m.side_of_robot(i)
        return [(k, (h * RECEIVERS[0], y)) for k, y in zip(them, (-RECEIVERS[1], RECEIVERS[1]))]

    def stand_ready(self):
        """Their service to come: our robots to where receivers wait for it (READY, tech "ready": the levels' and
        L3's READY_NEAR; either side of the middle as placed), facing the net. tech "ready" may be two spots
        (READY_STAGGER): the receiver on y < 0 waits at the first, the other at the second."""
        h, ready = self.m.side_of_robot(self.robots[0]), self.tech.get("ready", READY)
        self.planned = "ready"
        for i in self.robots:
            left = self.pos(i)[1] >= 0
            x, y = ready[left] if isinstance(ready[0], tuple) else ready
            self.intent(i, {"type": "move", "x": h * x, "y": math.copysign(y, 1.0 if left else -1.0),
                            "yaw": 0.0 if h < 0 else math.pi})

    def away(self, h):
        """The ball going (or gone) to the other half: not ours to play; after our touch both go back to defend."""
        if self.planned != "defend" and self.m.rally.last_side == h:
            self.planned, self.attack = "defend", None
            self.defend(h)

    # ------------------------------------------------------------------ receiving: a block
    def plan_block(self, path, h, nxt, last, ball=None):
        """Our block of this touch (a pass to SET, or back over for a level of one touch; ball: the ball now as the
        pair judges it, for its previews, or None): the levels' in steps (receive); the upper bound
        (tech "late") blocks its own way (block_best)."""
        if self.tech.get("late") is not None:
            self.plans()
            return self.block_best(path, h, nxt, last)
        self.plans("receive" if self.block is None or self.block["nxt"] != nxt else "rx")
        return self.receive(path, h, nxt, last, ball)

    def receive(self, path, h, nxt, last, ball=None):
        """The levels' block, planned a step a play (each play's cost bounded: a real-time plan comes
        within its lead), the latest one always in force. Its first play: rx_start. Each later play, with the ball as
        the pair judges it now (ball: for its previews; a foreseen one, none): nothing new while the commands in force
        receive the ball in their preview (RX_KEEP); while the contact is more than RX_FIX s
        off, the stance planned again (the same robot, arm and outward angle, else the other arm; none: a new start; one
        more than RX_JUMP off the last only if the next play's reading has it too); unless the last preview (the
        walk's, or the arm's after it) stopped the trunk within RX_THERE of a stance that moved less than that, the walk
        previewed until the contact (on the runner the trunk sways and sinks), its goal moved by where the preview stops
        it and by the palm's heel's miss of the ball's path (RX_AIM at most); then the arm (aimed_block on the trunk at
        the stance as the last walk's preview had it, with the ball: the waist turning the trunk upright; once round
        after a walk's preview, else RX_PREVIEWS + 1 times); nearer, the arm planned again on the trunk its robot will
        have at the contact (World.ahead) unless the arm sent receives the ball in its preview; none within RX_LATE s of
        the contact. A play makes at most two previews to the contact."""
        b = self.block
        if b is None or b["nxt"] != nxt:
            return self.rx_start(path, h, nxt, last)
        m, W = self.m, self.m.W
        left = b["k_c"] - m.k
        if left < RX_LATE * P.RATE:
            return
        who, arm, over = b["who"], b["arm"], self.returns(nxt)
        if RX_KEEP and ball is not None and b.get("ok") and \
                self.received(W.preview(who, [], left, after=BEST_AFTER, ball=ball)["ball"], h):
            if not b["steps"]:                               # the commands in force receive it in its preview: kept
                self.rx_partner(b, h)                        # (the partner out of the way)
            b["steps"] += 1
            return
        st = W.robot_state(who)
        if left <= RX_FIX * P.RATE:                          # the arm planned again on the trunk at the contact
            if not RX_KEEP and ball is not None and b.get("ok") and \
                    self.received(W.preview(who, [], left, after=BEST_AFTER, ball=ball)["ball"], h):
                return                                       # (the arm sent receives it in its preview)
            ahead = W.ahead(who, left)
            fine = path if ball is None else self.flight.path(*ball, t_max=left / P.RATE + 0.3, dt=0.005)
            fine = [x for x in fine if max(0.04, left / P.RATE - 0.12) <= x[0] <= left / P.RATE + 0.3]
            if len(fine) < 2:                                # (the ball as judged now: past the contact)
                return
            trunk = P.torso_frame(ahead, [ahead[k] for k in ("x", "y", "z", "yaw")])
            aim = self.aimed_block(who, arm, b["n"], trunk, fine, [], functools.partial(self.rx_rows, st["arm_targets"],
                                   arm, fix=True), st, (ahead["vx"], ahead["vy"]), ball, RX_FIX_PREVIEWS, over)
            return self.rx_sent(b, aim)
        other = "left" if arm == "right" else "right"
        got = self.rx_stances(path, h, nxt, [who], b["tz"], [(arm, b["az"])]) or \
            self.rx_stances(path, h, nxt, [who], b["tz"], [(other, b["az"])])
        if not got:                                          # (the ball's path has moved far: a new start)
            return self.rx_start(path, h, nxt, last)
        _, _, arm, az, (t, centre, n, stand, yaw) = got[0]
        if math.dist(stand, b["stand"]) > RX_JUMP:           # a reading far off the last: trusted once it repeats
            b["jump"] = not b.get("jump")
            return None if b["jump"] else self.rx_start(path, h, nxt, last)
        near = [x for x in path if abs(x[0] - t) <= 0.15]
        if len(near) < 2:
            return
        if not b["steps"]:                                   # (the reading kept: the partner out of the way)
            self.rx_partner(b, h)
        goal = stand + (np.asarray(b["goal"], float) - b["stand"])         # (the stance moved with the ball's path)
        walked = "tR" in b and b["miss"] < RX_THERE and math.dist(stand, b["stand"]) < RX_THERE
        b.update(jump=False, arm=arm, az=az, n=n, p=centre, stand=stand, goal=goal)
        if not walked and self.tech.get("rx_grid"):          # (the walk's goals tried at once: rx_grid)
            return self.rx_grid(b, goal, (who, arm, n, stand, yaw, near, st, ball, over, int(round(t * P.RATE))))
        if not walked:                                       # the walk: previewed, its goal moved
            tp, tR, v = W.preview(who, self.rx_walk(who, goal, yaw), int(round(t * P.RATE)))["trunk"]
            braced, _ = self.braced(tR, np.asarray(st["joints"][P.WAIST_YAW:P.WAIST_YAW + 3], float), n)
            d = P.block_miss(m.body, self.flight.r, st["arm_targets"], arm, n, (np.r_[stand, tp[2]], braced), near,
                             swing=self.tech.get("swing", 0.0))
            b.update(goal=self.rx_aim(stand, goal + (stand - tp[:2]) + (0.0 if d is None else d[:2])), tz=float(tp[2]),
                     tR=tR, v=v, miss=math.dist(stand, tp[:2]))
            self.send(who, self.rx_walk(who, b["goal"], yaw))
        aim = self.aimed_block(who, arm, n, (np.r_[stand, b["tz"]], b["tR"]), near, [self.rx_walk(who, b["goal"], yaw)],
                               functools.partial(self.rx_rows, st["arm_targets"], arm), st, b["v"], ball,
                               RX_PREVIEWS if walked else RX_WALK_PREVIEWS, over)
        self.rx_sent(b, aim)

    def rx_grid(self, b, goal, args):
        """The walk's goal and the goals tech rx_grid off it (6 ways each), each walked and its arm aimed
        (rx_walked; the others in forks at once); the one whose arm receives the ball in its preview, nearest its plan,
        kept and sent."""
        who, yaw = args[0], args[4]
        goals = [goal + r * np.array([math.cos(a), math.sin(a)]) for i, r in enumerate(self.tech["rx_grid"])
                 for a in np.arange(6) * math.pi / 3 + i * math.pi / 6]
        forks = [planproc.fork(self.rx_walked, g, *args) for g in goals]
        tries = [self.rx_walked(goal, *args)] + [planproc.joined(f) for f in forks]
        got = min(tries, key=lambda c: (True, 1.0) if c["aim"] is None else (not c["aim"][4], c["aim"][3]))
        b.update({k: got[k] for k in ("goal", "tz", "tR", "v", "miss")})
        self.send(who, self.rx_walk(who, b["goal"], yaw))
        self.rx_sent(b, got["aim"])

    def rx_walked(self, goal, who, arm, n, stand, yaw, near, st, ball, over, k_t) -> dict:
        """A receive play's walk to `goal` previewed until the contact (k_t steps on), its goal moved by where the
        preview stops it and by the palm's heel's miss of the ball's path (RX_AIM at most), then the arm aimed on the
        trunk at the stance as the preview has it (aimed_block, RX_WALK_PREVIEWS): {goal, tz, tR, v, miss, aim}."""
        m, W = self.m, self.m.W
        tp, tR, v = W.preview(who, self.rx_walk(who, goal, yaw), k_t)["trunk"]
        braced, _ = self.braced(tR, np.asarray(st["joints"][P.WAIST_YAW:P.WAIST_YAW + 3], float), n)
        d = P.block_miss(m.body, self.flight.r, st["arm_targets"], arm, n, (np.r_[stand, tp[2]], braced), near,
                         swing=self.tech.get("swing", 0.0))
        out = {"goal": self.rx_aim(stand, goal + (stand - tp[:2]) + (0.0 if d is None else d[:2])), "tz": float(tp[2]),
               "tR": tR, "v": v, "miss": math.dist(stand, tp[:2])}
        out["aim"] = self.aimed_block(who, arm, n, (np.r_[stand, out["tz"]], tR), near,
                                      [self.rx_walk(who, out["goal"], yaw)], functools.partial(self.rx_rows,
                                      st["arm_targets"], arm), st, v, ball, RX_WALK_PREVIEWS, over)
        return out

    def rx_sent(self, b, aim):
        """The arm aimed (aimed_block's result, or None: the arm as it was) sent; the block's contact and normal with
        it, and the walk's miss of its stance as that preview has it (the arm moves the robot; a walk's preview made
        earlier, as the robot was faster, goes stale)."""
        if aim is not None:
            cmd, t, n, off, ok, tp = aim
            self.send(b["who"], cmd)
            b.update(k_c=self.m.k + int(round(t * P.RATE)), n=n, off=off, ok=ok, why=None,
                     miss=math.dist(b["stand"], tp[:2]))
        b["steps"] += 1

    def rx_start(self, path, h, nxt, last):
        """receive's first play of a touch (cheap: planned RX_LEAD ahead, no preview): the stance its robot gets
        nearest by the contact (rx_stances); the robot walks there (its goal moved by where the navigator's model stops
        it) and its arm moves into the block (block_stance's posture on the upright trunk)."""
        m, W = self.m, self.m.W
        tz = self.block["tz"] if self.block is not None else self.stand
        got = self.rx_stances(path, h, nxt, [self.pick(nxt, None, last)] if nxt > 1 else self.robots, tz)
        if not got:
            return
        _, who, arm, az, (t, centre, n, stand, yaw) = got[0]
        st = W.robot_state(who)
        goal = self.rx_aim(stand, 2 * stand - self.rx_reach(who, stand, yaw, t))
        self.send(who, self.rx_walk(who, goal, yaw))
        q = P.block_posture(m.body, arm, P.rot_z(yaw).T @ n, st["arm_targets"], iters=self.tech.get("iters", BEST_ITERS))
        rows = None if q is None else self.rx_rows(st["arm_targets"], arm, t, q)
        if rows is not None:
            skip = max(0, len(rows) - W.arbs[who].max_rows)
            self.send(who, dict(P.block_cmd(m.body, st, rows[skip:], arm), k0=W.k + 1 + skip))
        self.planned = (who, nxt)
        self.block = {"who": who, "arm": arm, "k_c": m.k + int(round(t * P.RATE)), "stand": stand, "yaw": yaw,
                      "p": centre, "n": n, "nxt": nxt, "az": az, "goal": goal, "tz": tz, "steps": 0,
                      "why": None if rows is not None else "the arm cannot move into the block in time"}

    def rx_partner(self, b, h):
        """The partner of the block's robot out of its way: to where the pass goes (a level of one touch: back to
        defend), GIVE clear of the stance."""
        other = next(i for i in self.robots if i != b["who"])
        to = (h * RX_SPOT[0], RX_SPOT[1]) if self.rally_second() else (h * (SET[0] + 0.5), SET[1])  # (the second
        spot = self.clear_of(np.array(to if self.role(b["nxt"]) == 1 else                       # touch's policy's
                                      (h * DEFEND, -math.copysign(1.0, b["p"][1] or 1))), b["stand"], h)   # start)
        self.intent(other, {"type": "move", "x": spot[0], "y": spot[1], "yaw": 0.0 if h < 0 else math.pi})

    def rx_stances(self, path, h, nxt, robots, tz, arms=None):
        """The stances for a block of the ball on path (plan.block_plan; arms: (arm, outwards angle) pairs, all of
        BEST_AZ by default) by `robots` at trunk height tz, the nearest its robot gets by the contact first (rx_short,
        RX_AZ_COST):
        [(cost, robot, arm, angle, (the time, the palm's centre, the normal, where to stand, the heading))]."""
        out, arms = [], arms or [(a, z) for a in ("right", "left") for z in BEST_AZ]
        plans = planproc.pmap(P.block_plan, [(self.m.body, self.flight, path, h, arm, (h * SET[0], SET[1]), COURT[:4],
                                              tz, self.returns(nxt), self.tech.get("rise", RISE), az,
                                              self.tech.get("iters", BEST_ITERS), self.tech.get("swing", 0.0),
                                              PUSH_Z0 if nxt > 1 else (1.0,)) for arm, az in arms])
        for (arm, az), got in zip(arms, plans):          # (each its own: in the planner's processes, if it has them)
            if got is None or got[0] < 0.3:
                continue
            out += [(self.rx_short(i, got[3], got[4], got[0]) + RX_AZ_COST * az, i, arm, az, got) for i in robots]
        return sorted(out, key=lambda c: c[0])

    def rx_short(self, i, stand, yaw, t) -> float:
        """How far short of `stand` robot i stops t s on, walking there facing yaw (rx_reach), in m."""
        return math.dist(self.rx_reach(i, stand, yaw, t), stand)

    def rx_reach(self, i, stand, yaw, t):
        """Where robot i is t s on, walking to `stand` facing yaw (the navigator's lag model, navigate.reach: a heading
        that turns the way sideways or back is slower)."""
        W = self.m.W
        nav = NV.Navigator(W.walking[i], stand[0], stand[1], None, yaw, hold_face=True, lag=W.lags[i] or NV.LAG)
        return NV.reach(nav, W.robot_state(i), int(round(t * P.RATE)))

    @staticmethod
    def rx_aim(stand, goal):
        """A walk's goal moved at most RX_AIM off its stance (a robot that cannot get there walks to it)."""
        off = np.asarray(goal, float) - stand
        return stand + off * min(1.0, RX_AIM / max(1e-9, float(np.linalg.norm(off))))

    def rx_walk(self, i, goal, yaw):
        """A walk to `goal` facing yaw, from the play's step (k0: a live play that comes early waits for it)."""
        return {"type": "walk_plan", "goal": [float(goal[0]), float(goal[1]), self.m.W.walking[i]["vx_max_m_s"]],
                "face": yaw, "hold_face": True, "k0": int(self.m.W.k)}

    def rx_rows(self, arms, arm, t, q, fix=False):
        """A block's arm rows from the arms sent now to `arm`'s angles q, t s before the contact (plan.block_rows; too
        soon for its move, or fix: the late move, plan.block_fix; tech "swing": an active block, plan.block_push)."""
        if self.tech.get("swing"):
            return P.block_push(self.m.body, arms, t, arm, q, self.tech["swing"], fix)
        rows = None if fix else P.block_rows(self.m.body, arms, t, arm, q)
        return rows if rows is not None else P.block_fix(self.m.body, arms, t, arm, q)

    def block_best(self, path, h, nxt, last):
        """The upper bound's block (b9.py BEST; the true ball): once a touch, of the stances (either arm, BEST_AZ
        outwards of the heading) the BEST_TRIES nearest a robot are previewed (the robot walking there, its own walker
        on its solo world, until the contact), planned again for the trunk's height the preview has then, its goal
        moved BEST_AIM times by where the preview stops it; the one it gets nearest to is made: the robot walks there
        and its arm moves into the block on the preview's trunk (its lean) where its straight arm meets the ball's
        path, planned again on its previews' trunks (aimed_block; the trunk upright, leaned back under a steep ball:
        braced), its goal moved BEST_REAIM times by its heel's miss of the path; a stance whose preview with the true
        ball receives it (BEST_BALL: received) first; then the arm is planned again on the trunk the robot will have
        at the contact (World.ahead) BEST_FIX and `late` s before it (fix_block), unless the arm sent receives it in its
        preview."""
        m, W = self.m, self.m.W
        b = self.block
        if b is not None and b["nxt"] == nxt:
            return self.fix_block(b)

        swing = self.tech.get("swing", 0.0)                # (tech "swing": an active block, plan.block_push)

        def plan(arm, az, stand_trunk):
            got = P.block_plan(m.body, self.flight, path, h, arm, (h * SET[0], SET[1]), COURT[:4], stand_trunk,
                               self.role(nxt) == 3, self.tech.get("rise", RISE), az, self.tech.get("iters", BEST_ITERS),
                               swing)
            return None if got is None or got[0] < 0.3 else got

        walk, truth = self.rx_walk, (W.ball.p, W.ball.v) if BEST_BALL else None
        cands = []
        for arm in ("right", "left"):
            for az in BEST_AZ:
                got = plan(arm, az, self.stand)
                for i in ([] if got is None else [self.pick(nxt, got[3], last)] if nxt > 1 else self.robots):
                    cands.append((math.hypot(*(np.array(self.pos(i)) - got[3])), i, arm, az, got))
        best = None
        cands.sort(key=lambda c: c[0] + BEST_AZ_COST * c[3])
        for _, i, arm, az, (t, _, _, stand, yaw) in cands[:self.tech.get("tries", BEST_TRIES)]:
            tp, tR, v = W.preview(i, walk(i, stand, yaw), int(round(t * P.RATE)))["trunk"]
            got = plan(arm, az, float(tp[2]))                  # (the trunk's height the runner has then)
            if got is None:
                continue
            t, centre, n, stand, yaw = got
            goal = np.asarray(stand, float)
            for _ in range(self.tech.get("aims", BEST_AIM)):  # its goal moved by where the preview stops it
                goal = goal + stand - tp[:2]
                tp, tR, v = W.preview(i, walk(i, goal, yaw), int(round(t * P.RATE)))["trunk"]
            st = W.robot_state(i)

            def rows_of(t_, q, arms=st["arm_targets"], arm=arm):
                return P.block_push(m.body, arms, t_, arm, q, swing) if swing else P.block_rows(m.body, arms, t_, arm, q)
            near = [x for x in path if abs(x[0] - t) <= 0.15]
            aim = self.aimed_block(i, arm, n, (tp, tR), near, [walk(i, goal, yaw)], rows_of, st, v, truth)
            for _ in range(BEST_REAIM):                        # its goal moved by its heel's miss of the path
                if aim is not None and aim[3] < 0.02 and aim[4]:
                    break
                tR2, _ = self.braced(tR, np.asarray(st["joints"][P.WAIST_YAW:P.WAIST_YAW + 3], float), n)
                d = P.block_miss(m.body, self.flight.r, st["arm_targets"], arm, n, (tp, tR2), near, swing=swing)
                if d is None or math.hypot(d[0], d[1]) < 0.01:
                    break
                goal2, stand2 = goal + d[:2], np.asarray(stand, float) + d[:2]
                tp2, tR2, v2 = W.preview(i, walk(i, goal2, yaw), int(round(t * P.RATE)))["trunk"]
                aim2 = self.aimed_block(i, arm, n, (tp2, tR2), near, [walk(i, goal2, yaw)], rows_of, st, v2, truth)
                if aim2 is None or aim is not None and (not aim2[4], aim2[3]) >= (not aim[4], aim[3]):
                    break
                goal, stand, tp, tR, v, aim = goal2, stand2, tp2, tR2, v2, aim2
                got = (t, centre, n, stand, yaw)
            miss = math.hypot(tp[0] - stand[0], tp[1] - stand[1])
            key = miss + (aim[3] + (0.0 if aim[4] else 1.0) if aim is not None else 9.0)
            if best is None or key < best[0]:
                best = (key, i, arm, az, got, goal, aim, miss)
            if aim is not None and aim[3] < 0.02 and aim[4]:
                break
        if best is None:
            return
        _, who, arm, az, (t, centre, n, stand, yaw), goal, aim, miss = best
        st, cmd, off, why = W.robot_state(who), None, None, "the arm cannot meet the ball (a block)"
        if aim is not None:
            (cmd, t, n, off, *_), why = aim, None
        self.send(who, walk(who, goal, yaw))
        if cmd is not None:
            self.send(who, cmd)
        self.planned = (who, nxt)
        self.block = {"who": who, "arm": arm, "k_c": m.k + int(round(t * P.RATE)), "stand": stand, "yaw": yaw,
                      "p": centre, "n": n, "nxt": nxt, "fixed": set(), "why": why, "az": round(math.degrees(az)),
                      "miss": round(miss, 3), "off": off}
        other = next(i for i in self.robots if i != who)
        spot = self.clear_of(np.array((h * (SET[0] + 0.5), SET[1]) if self.role(nxt) == 1 else
                                      (h * DEFEND, -math.copysign(1.0, centre[1] or 1))), stand, h)
        self.intent(other, {"type": "move", "x": spot[0], "y": spot[1], "yaw": 0.0 if h < 0 else math.pi})

    def fix_block(self, b):
        """The block's arm planned again on the trunk its robot will have at the contact (World.ahead: its solo world as
        it goes; plan.block_meet: a normal near the planned one whose straight arm meets the ball's path, still a
        pass), once at each of BEST_FIX and `late` s before the contact."""
        m, W = self.m, self.m.W
        left = b["k_c"] - m.k
        due = [f for f in (*BEST_FIX, self.tech["late"]) if f not in b["fixed"] and left <= f * P.RATE + 0.5]
        if not due or left < 2:
            return
        b["fixed"].update(due)
        if BEST_BALL and b.get("off") is not None and \
                self.received(W.preview(b["who"], [], left, after=BEST_AFTER, ball=(W.ball.p, W.ball.v))["ball"],
                              m.side_of_robot(b["who"])):
            b.setdefault("fixes", []).append((left, "kept"))  # (the arm sent receives it in its preview)
            return
        st, now = W.ahead(b["who"], left), W.robot_state(b["who"])
        trunk = P.torso_frame(st, [st["x"], st["y"], st["z"], st["yaw"]])
        ball = W.ball
        path = [x for x in self.flight.path(ball.p, ball.v, t_max=left / P.RATE + 0.3, dt=0.005)
                if x[0] >= max(0.04, left / P.RATE - 0.12)]
        got = self.aimed_block(b["who"], b["arm"], b["n"], trunk, path, [],
                               lambda t, q: P.block_push(m.body, now["arm_targets"], t, b["arm"], q, self.tech["swing"],
                                                         True) if self.tech.get("swing") else
                               P.block_fix(m.body, now["arm_targets"], t, b["arm"], q), now,
                               (st["vx"], st["vy"]), (ball.p, ball.v) if BEST_BALL else None)
        why = "no normal near the planned one meets the ball and passes" if got is None else None
        if got is not None:                                   # the contact where the arm meets the ball
            cmd, t, b["n"], b["off"], *_ = got
            b["k_c"] = m.k + int(round(t * P.RATE))
            self.send(b["who"], cmd)
        b.setdefault("fixes", []).append((left, why))

    def aimed_block(self, who, arm, n, trunk, path, before, rows_of, now, v=(0.0, 0.0), ball=None, previews=None,
                    over=False):
        """A block's arm on `trunk` (the trunk at the contact): where its straight arm meets the ball on `path`
        (plan.block_meet, a normal near n), its rows (rows_of(the time, the arm's angles): from the robot's state now),
        previewed (World.preview: the commands `before`, then them, until the contact) and planned again on the trunk
        the preview has then (the arm's swing moves the robot), BEST_PREVIEWS times: the one whose palm's centre in the
        preview is nearest its plan's (across the normal): (its command, the time, the normal, that miss in m, whether
        it receives, the trunk's position in that preview) or None. v: the trunk's horizontal velocity then (the palm
        moves with it: the ball's rebound); ball: the ball now for the previews (received), or none; previews: in place
        of the tech's; over: a block back over the net (a level of one touch) or a pass. A trunk leaning more than
        BEST_TILT is turned back upright by the waist's roll and pitch (with_waist)."""
        m, W = self.m, self.m.W
        h, side, best = m.side_of_robot(who), 0 if arm == "left" else 1, None
        waist = np.asarray(now["joints"][P.WAIST_YAW:P.WAIST_YAW + 3], float)
        for _ in range((self.tech.get("previews", BEST_PREVIEWS) if previews is None else previews) + 1):
            tp, tR = (np.asarray(x, float) for x in trunk)
            tR, waist = self.braced(tR, waist, n)
            got = P.block_meet(m.body, self.flight, now["arm_targets"], arm, n, (tp, tR), path, h,
                               (h * SET[0], SET[1]), COURT[:4], self.tech.get("rise", RISE),
                               self.tech.get("iters", BEST_ITERS), np.r_[v[:2], 0.0], self.tech.get("normals"), over,
                               self.tech.get("swing", 0.0))
            rows = None if got is None else rows_of(got[0], got[1])
            if rows is None:
                break
            t, q, n2 = got
            skip = max(0, len(rows) - W.arbs[who].max_rows)    # (a plan has at most max_rows rows: its first ones,
            cmd = self.with_waist(who, dict(P.block_cmd(m.body, now, rows[skip:], arm), k0=W.k + 1 + skip), now,
                                  waist, t, skip)              # the arm still, dropped, it starts that much later)
            seen = W.preview(who, before + [cmd], int(round(t * P.RATE)), after=BEST_AFTER if ball is not None else 0,
                             ball=ball)
            err = m.body.fk(tp, tR, arm, q)[0] - seen["palms"][side][0]
            err = float(np.linalg.norm(err - (err @ n2) * n2))
            ok = self.received(seen["ball"], h) if ball is not None else True
            if best is None or (not ok, err) < (not best[4], best[3]):
                best = (cmd, t, n2, round(err, 4), ok, seen["trunk"][0])
            if err < 0.005:
                break
            trunk, v = seen["trunk"][:2], seen["trunk"][2]
        return best

    @staticmethod
    def braced(tR, waist, n):
        """The trunk's rotation tR turned by the waist's roll and pitch (angles `waist`: yaw, roll, pitch; each at most
        BEST_WAIST): upright if it leans more than BEST_TILT, and leaned back as far as the block's normal n rises
        above BEST_LEAN[0] (at most BEST_LEAN[1] rad: a straight arm pointing up meets its shoulder's stop; leaning
        back gives it room). (the rotation, the waist's angles)"""
        z = tR[:, 2]
        lean = math.acos(max(-1.0, min(1.0, float(z[2]))))
        back = min(BEST_LEAN[1], max(0.0, math.asin(max(-1.0, min(1.0, float(n[2])))) - BEST_LEAN[0]))
        if back > 0.0:                                    # the rotation to the trunk upright, leaned back
            yaw = math.atan2(tR[1, 0], tR[0, 0])
            D = tR.T @ P.rot_z(yaw) @ P.axis_mat((0.0, 1.0, 0.0), -back)
            ang = math.acos(max(-1.0, min(1.0, (np.trace(D) - 1.0) / 2.0)))
            vec = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
            rot = vec * (ang / (2.0 * math.sin(ang)) if ang > 1e-6 else 0.5)
        elif lean > BEST_TILT:                            # upright
            rot = lean * (tR.T @ np.cross(z, [0.0, 0.0, 1.0]) / math.sin(lean))
        else:
            return tR, waist
        turn = np.clip(waist[1:] + rot[:2], -BEST_WAIST, BEST_WAIST) - waist[1:]
        return (tR @ P.axis_mat((1.0, 0.0, 0.0), turn[0]) @ P.axis_mat((0.0, 1.0, 0.0), turn[1]),
                waist + np.r_[0.0, turn])

    def received(self, events, h) -> bool:
        """Whether a preview's ball (World.preview ball events) is received: its first touch a palm's, then rising
        RECEIVED[0] above the contact and coming down RECEIVED[1] inside the court, over the net inside the crossing
        space if it crosses (b9.py's good receive, with margins)."""
        touch = next(((p, v) for _, e, p, v in events if e["kind"] == "touch"), None)
        if touch is None or next(e for _, e, _, _ in events if e["kind"] == "touch").get("part") != "palm":
            return False
        p, v = touch
        path = self.flight.path(p, v, t_max=6.0)
        if max(x[1][2] for x in path) < p[2] + RECEIVED[0]:
            return False
        for (_, a, _), (_, b, _) in zip(path, path[1:]):
            c = court.crossing(a, b)
            if c is not None and (c[2] + self.flight.r < NET_TOP or not court.in_crossing_space(c, self.flight.r)):
                return False
        end = path[-1][1]
        return abs(end[0]) <= HALF_L - RECEIVED[1] and abs(end[1]) <= HALF_W - RECEIVED[1]

    def with_waist(self, who, cmd, now, waist, t, skip=0):
        """An arm command (block_cmd) with the waist going to angles `waist` too (a minimum-jerk move done 0.1 s before
        the contact, t s on, at the body's servo gains; from the command's start, `skip` steps from now), or as it is
        if the waist stays."""
        w0 = np.asarray(now["joints"][P.WAIST_YAW:P.WAIST_YAW + 3], float)
        if np.allclose(waist, w0, atol=1e-3):
            return cmd
        arb, n = self.m.W.arbs[who], len(cmd["q"])
        k_b = max(1, int(round((t - 0.1) * P.RATE)) - skip)
        rows = np.array([w0 + P.minjerk(min(1.0, k / k_b)) * (waist - w0) for k in range(1, n + 1)])
        qd = np.diff(np.vstack([w0, rows]), axis=0) * P.RATE
        ix = slice(P.WAIST_YAW, P.WAIST_YAW + 3)
        return {**cmd, "groups": ["waist", "arms"], "q": np.c_[rows, cmd["q"]].round(4).tolist(),
                "qd": np.c_[qd, cmd["qd"]].round(4).tolist(), "kp": np.r_[arb.servo_kp[ix], cmd["kp"]].tolist(),
                "kd": np.r_[arb.servo_kd[ix], cmd["kd"]].tolist(), "tau": np.c_[np.zeros((n, 3)), cmd["tau"]].tolist()}

    # ------------------------------------------------------------------ attacking: a stroke
    def plan_attack(self, path, h, last, ball):
        """Our attack: where the hitter (not the robot of the last touch) stands for a stroke that meets the pass and
        sends it at our aim in the other half (aim_stroke), the walk there; the stroke itself once it stands
        (strike)."""
        self.plans()
        who = next(i for i in self.robots if i != last) if last in self.robots else self.robots[0]
        if self.attack and self.attack["who"] == who:
            return
        target = self.target(h)
        got = self.aim_stroke(who, path, h, target)
        if got is None:
            return
        stand, yaw = got
        self.planned = ("attack", who)
        self.attack = {"who": who, "h": h, "target": target, "stand": stand, "yaw": yaw}
        self.intent(who, {"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": yaw})
        other = next(i for i in self.robots if i != who)
        spot = self.clear_of(np.array((h * DEFEND, -math.copysign(1.0, stand[1] or 1))), stand, h)
        self.intent(other, {"type": "move", "x": spot[0], "y": spot[1], "yaw": 0.0 if h < 0 else math.pi})

    def aim_stroke(self, i, path, h, target):
        """(where to stand, the heading) for robot i's stroke at a ball on `path` (tactics.attack_aim): the robot can
        walk there in time (about: its walk at half its walker's top speed, the library's windup, HOLD_MIN and LEAD
        before the contact) and stands no
        nearer the net than NET_CLEAR on our half; its ball crosses into the other half (over); or None."""
        st, lib = self.m.W.robot_state(i), P.library()
        tab = lib.table(self.control, "right")
        lead = (tab[:, COLS["k"]] + lib.n_windup + P.HOLD_MIN + P.LEAD) / P.RATE

        speed = 0.5 * self.m.W.walking[i]["vx_max_m_s"]             # (on average: it speeds up, turns, stops)

        def can(rows, t, stand):
            d = np.hypot(stand[:, 0] - st["x"], stand[:, 1] - st["y"])
            walk = d / speed + np.where((d < 0.08) & bool(self.tech.get("swing")), 0.0, 0.6)   # (an active pass's
                                                     # partner already there: no start and stop)
            return (t > walk + lead[rows]) & (h * stand[:, 0] > NET_CLEAR)
        got = T.attack_aim(self.flight, tab, path, target, self.over(h), can)
        return None if got is None else got[1:]

    def strike(self) -> bool:
        """The attack's stroke (stroke), once its robot stands at its stance; whether the attack is over (made, or the
        ball past)."""
        a = self.attack
        st = self.m.W.robot_state(a["who"])
        if not self.gate("strike", math.hypot(st["x"] - a["stand"][0], st["y"] - a["stand"][1]) <= 0.08 and
                         math.hypot(st["vx"], st["vy"]) <= 0.1 and not self.m.k % 3):      # (a look every 30 ms)
            return False
        self.plans("strike")
        ball = self.see()
        if ball is None:
            return False
        got = self.stroke(a["who"], self.flight.path(*ball), a["target"], self.over(a["h"]), P.LEAD, ball)
        if got is None:
            return False
        self.attack = None
        return self.together(a["who"], [{"type": "stroke", "q": got[0], "qd": got[1]}])

    def stroke(self, i, path, target, judge, start: int, ball):
        """Robot i's stroke of its right arm at a ball on path (Flight.path, the time from now) whose rows start
        `start` control steps from now (the ball for the previews: ball): of the library's contacts (the robot as it
        stands then) the path meets (tactics.meeting, GAP) in time (the windup within the planner's share of the
        joints' speeds, HOLD_MIN), those whose ball the model sends in (judge) first, then the rest, nearest target
        first, a stroke at most once, timed (timed). Its rows (q, qd), or None."""
        W, lib = self.m.W, P.library()
        st = W.ahead(i, start)
        arms = np.asarray(st["arm_targets"], float)
        tab, vmax = lib.table(self.control, "right"), self.m.body.vmax
        rows, t, B, vo = T.meeting(self.flight, tab, np.array([st["x"], st["y"], st["yaw"]]), path, GAP)
        var, k = tab[rows, COLS["variant"]].astype(int), tab[rows, COLS["k"]].astype(int)
        n_w = np.array([S.windup_steps(lib.params[v], arms, "right", vmax, P.STROKE_SHARE) for v in var])
        hold = np.floor(t * P.RATE) - start - n_w - k                          # the contact's step from the rows'
        land, top, cross = self.flight.fly(B, vo)
        ok = np.flatnonzero(hold >= P.HOLD_MIN - DELAYS[0] * P.RATE)
        order = ok[np.lexsort((np.hypot(*(land[ok, :2] - target).T), ~judge(land[ok], top[ok], cross[ok])))]
        tried = set()
        for j in order:
            if var[j] in tried or len(tried) >= PREVIEWS:
                continue
            tried.add(var[j])
            got = self.timed(i, path, target, judge, lambda q, qd: [dict(P.stroke_cmd(q, qd), k0=W.k + start, **self.gains)], ball,
                             var[j], "right", arms, n_w[j], hold[j], k[j])
            if got:
                return got
        return None

    def timed(self, i, path, target, judge, make, ball, v, side, arms, n_w, hold, k):
        """Stroke v by arm `side` (its windup n_w steps from the arms then, hold steps held, its contact k steps into
        it; make(q, qd) -> the commands that carry its rows, from now) timed to the ball on path: previewed on the
        world's copy without the ball (within the limits: plan.fits), its palm's track; the ball's contact along it
        (strokes.along) for each delay of DELAYS; the delay whose ball the model sends nearest target among those
        judge passes, previewed with the ball; the model made up by the preview's ball, SEARCH times. Its rows (q, qd)
        once a preview's ball goes in, else None."""
        W, lib, vmax = self.m.W, P.library(), self.m.body.vmax
        Q, QD = S.rows(lib.params[v], arms, side, int(n_w), int(hold), 0.0, vmax)
        cmds = make(Q, QD)
        K = int(cmds[-1].get("k0", W.k) - W.k + n_w + hold + k)               # the contact's step from now
        palm = {"left": 0, "right": 1}[side]
        seen = W.preview(i, cmds, K + 8, track=(palm, K - 8, K + 8))         # (no ball: no impulse)
        if not P.fits(seen):
            return None
        fine = [(q + path[0][0], p, u) for q, p, u in self.flight.path(path[0][1], path[0][2], dt=0.001,
                                                                       t_max=K / P.RATE + 0.1 - path[0][0])]
        tc, pc, vc = S.along(seen["track"], fine, self.flight.r, self.flight.e, self.flight.m, DELAYS)
        met = np.flatnonzero(np.isfinite(tc))
        bias, tried = np.zeros(3), set()
        for _ in range(SEARCH):                                            # the delay: the model, made up by what
            land, top, cross = self.flight.fly(pc[met], vc[met] + bias)       # the previews' balls did
            score = np.hypot(*(land[:, :2] - target).T) + 100.0 * ~judge(land, top, cross) + 50.0 * np.abs(DELAYS[met])
            left = [x for x in met[np.argsort(score)] if x not in tried]
            if not left:
                break
            tried.add(left[0])
            d = DELAYS[left[0]]
            steps = int(math.floor(d * P.RATE + 1e-9))
            if hold + steps < P.HOLD_MIN:
                break
            Q, QD = S.rows(lib.params[v], arms, side, int(n_w), int(hold) + steps, d - steps / P.RATE, vmax)
            touch = next((x for x in W.preview(i, make(Q, QD), K + steps + 6, ball=ball)["ball"]
                          if x[1]["kind"] == "touch"), None)
            if touch is None or touch[1]["part"] != "palm":
                continue
            if judge(*self.flight.fly(touch[2], touch[3][None]))[0]:
                return Q, QD
            bias = touch[3] - vc[left[0]]
        return None

    # ------------------------------------------------------------------ serving
    def serve(self):
        """Our service, step by step: the robots settle; the aim and the recipes for it (serve_plan); at SERVE_AT the
        two-hand service by them, facing as the server stands (serve_stroke), the first whose preview's ball is a
        legal service; none: planned again (the recipes tried left out), until SERVE_RETRY steps on (then the best
        previewed)."""
        m = self.m
        i = m.server
        if self.serving is None:                                  # (the robots settle on their feet after a placement)
            self.serving = {"step": "settle", "until": m.k + SETTLE, "at": m.k + SERVE_AT, "tried": set(), "t0": m.k}
        s = self.serving
        if s["step"] == "settle":
            if m.k < s["until"]:
                return
            self.plans("serve")                                   # (the aim and the stroke: one play)
            plan = self.serve_plan(i, s["tried"])
            if plan is None:                                      # (none: looked for again 0.1 s later)
                s["until"] = m.k + 10
                return
            self.serving = s = dict(plan, step="ready", at=s["at"], tried=s["tried"], t0=s["t0"])
        if s["step"] == "ready":                                  # its rows from SERVE_AT (planned SERVE_LEAD before)
            if not self.gate("serve", m.k >= s["at"] - SERVE_LEAD - (self.lag or 0)):
                return
            self.plans("serve")
            todo = [x[0] for x in self.serve_recipes(i, s["target"], s["h"], s["apex"]) if x[0] not in s["tried"]]
            todo.sort(key=lambda j: self.serve_memo.get((i, j)) is False)   # (those this robot found none by: last)
            budget, best = [SERVE_PREVIEWS], None
            for j in todo[:SERVE_TRIES]:
                if budget[0] <= 1 or self.overdue(s):
                    break
                s["tried"].add(j)
                got = self.serve_stroke(i, self.recipes()[j], s, budget, j)
                if (got is None or got[0] > 0) and budget[0] > 0 and not self.overdue(s):
                    self.serve_memo[(i, j)] = False                # (searched through: none legal)
                if got is not None and (best is None or got[0] < best[0]):
                    best = got
                if best is not None and best[0] == 0:
                    break
            late = m.k >= s["t0"] + SERVE_AT + SERVE_RETRY or self.overdue(s)   # (no time for other recipes: the
                                                                                # best served; from the whistle: a
                                                                                # retry's "at" is its own)
            if best is not None and (best[0] == 0 or late) and self.together(i, best[1]):
                s["step"], self.aimed = "served", (s["h"], s["aim"])
                return
            self.serving = {"step": "settle", "until": m.k, "at": m.k + SERVE_LEAD + (self.lag or 0),
                            "tried": s["tried"], "t0": s["t0"]}

    def serve_plan(self, i, tried=()):
        """The service's aim (the level's spread, at the worse receiver, less half our last landing error) and its
        apex (as high as the level likes if a recipe can, else any legal service, else None: any service, the
        nearest the target, its legality aside: a peer's reading of the wind may leave it none, and it serves all the
        same, not into 12.4.4's 5 s), if a recipe reaches it (serve_recipes; not one of `tried`); or None. A search
        (20 ms of flights): planned off the world thread."""
        self.plans()
        h = self.m.side_of_robot(i)
        aim = self.serve_aim(i, h)
        target = aim - self.serve_err.get(h, np.zeros(2))
        for apex in (HIGH + self.tech["serve_high"], 0.0, None):   # as high as the level likes, else any legal
                                                                  # service, else any
            got = [x for x in self.serve_recipes(i, target, h, apex) if x[0] not in tried]
            if got:
                break
        return {"h": h, "aim": aim, "target": target, "apex": apex} if got else None

    def serve_aim(self, i, h) -> np.ndarray:
        """Where our service from half h should come down (the level's spread, at the worse receiver: target), and
        which receiver it is served to (served_to)."""
        tx = -h * float(self.g.uniform(*self.tech["serve_x"])) + float(self.g.normal(0, self.tech["serve_aim_m"]))
        y0 = float(self.g.uniform(-self.tech["serve_y"], self.tech["serve_y"]))
        them = self.receivers(i)
        if self.tech.get("target") and len(set(self.misses.get(k, 0) for k, _ in them)) > 1:   # at the worse receiver
            y0 = float(np.clip(max(them, key=lambda x: self.misses.get(x[0], 0))[1][1], -self.tech["serve_y"],
                               self.tech["serve_y"]))
        self.served_to = min(them, key=lambda x: math.hypot(x[1][0] - tx, x[1][1] - y0))[0]
        ty = float(np.clip(y0 + self.g.normal(0, self.tech["serve_aim_m"]), -HALF_W + 0.2, HALF_W - 0.2))
        return np.array([tx, ty])

    def serve_recipes(self, i, target, h, apex, near=None):
        """The service recipes of the level's families (none of them: of any; serves.json: servefit.py) whose ball the
        model sends in as a legal service (apex None: any service) from robot i facing as it stands, nearest target
        first (tactics.recipe_aim; within `near` m of it if given): [(recipe, heading)]."""
        st, recs, fam = self.m.W.robot_state(i), self.recipes(), self.tech.get("families")
        judge = self.legal(h, apex) if apex is not None else (lambda land, top, cross: np.ones(len(land), bool))
        got = T.recipe_aim(self.flight, recs, (st["x"], st["y"]), target, judge,
                           0.0 if h < 0 else math.pi, SERVE_TURN, st["yaw"], math.pi)
        got = [x for x in got if fam is None or recs[x[0]].get("family") in fam] or got   # (none: any family)
        if near is None:
            return got
        R, o = P.rot_z(st["yaw"]), np.array([st["x"], st["y"], 0.0])
        land = [self.flight.fly(o + R @ recs[j]["point"], (R @ recs[j]["v_out"])[None])[0][0] for j, _ in got]
        return [x for x, p in zip(got, land) if math.hypot(*(p[:2] - target)) <= near]

    def recipes(self) -> list:
        """Our service recipes (the level's table: recipes)."""
        return recipes(self.control, self.tech.get("serves", "serves.json"))

    def serve_stroke(self, i, rec, s, budget, key=None):
        """Our two-hand service by a recipe (serves.json), the robot as it stands: its rows (plan.serve_rows), the toss
        aimed by the world's copy at the recipe's ball at its contact step (its velocity corrected TOSS_TRIES times by
        the preview's released ball: plan.toss_step on where the pair's flight model has it then; at first by the
        wind's drift in the pair's model, as the reference's toss; the best of them kept); then timed as an
        attack is (timed): the right palm's track previewed without the ball, the tossed ball's path in the pair's
        model from its release, their contact for each delay of DELAYS (strokes.along: the impulse law); the delay
        whose ball the model sends in as a legal service nearest the target previewed with the ball, the model made
        up by the preview's ball, while budget[0] previews are left (each one counted off). (rank, the stroke intent)
        of the best previewed: rank 0 a ball the model takes for a legal service (made at once), 1 one legal without
        the pair's margins, else 2 + its landing's distance from the target; or None. key: the recipe's index: its last
        legal service by this robot (serve_memo: the toss in the robot's frame, the delay) previewed first, once, and
        made if still legal (a search costs a dozen previews: seconds of the 5 s clock at x1)."""
        W, body = self.m.W, self.m.body
        st = W.robot_state(i)
        R, o = P.rot_z(st["yaw"]), np.array([st["x"], st["y"], 0.0])
        B, k_c, v = o + R @ np.array(rec["ball_at"]), rec["k_c"], R @ np.array(rec["v_toss"])
        gains = self.gains if i in W.open else dict(zip(("kp", "kd"), (x.tolist() for x in P.serve_gains(W.arbs[i]))))
        judge, close = self.legal(s["h"], s["apex"] or 0.0), self.legal(s["h"], s["apex"] or 0.0, (0.0, 0.0))
        T_ = (k_c - rec["k_toss"]) / P.RATE - 0.1                # (about: from the release to the contact)
        p0, calm = W.ball.p + [0.0, 0.0, 0.1], copy.copy(self.flight)
        calm.wind = np.zeros(3)
        v = v - (self.flight.path(p0, v, t_max=T_)[-1][1] - calm.path(p0, v, t_max=T_)[-1][1]) / (T_ * P.TOSS_GAIN)

        def rows(v, d=0.0):                                      # the rows, the right arm's ramps d s later
            steps = int(math.floor(d * P.RATE + 1e-9))
            Q, QD, why = P.serve_rows(S, body, st, st["arm_targets"], np.array(rec["params"]), rec["n_windup"],
                                      rec["n_hold"] + steps, rec["k_toss"], v, body.vmax, d - steps / P.RATE)
            return None if why else dict(P.stroke_cmd(Q, QD), **gains)

        def rank(land, top, cross):
            far = np.hypot(*(land[:, :2] - s["target"]).T)
            return np.where(judge(land, top, cross), 0.0, np.where(close(land, top, cross), 1.0, 2.0 + far))

        def served(c, d):                                        # the rank of rows c (delay d) previewed with the ball
            seen = W.preview(i, c, k_c + int(math.ceil(d * P.RATE)) + SERVE_AFTER, ball="held")
            touch = [x for x in seen["ball"] if x[1]["kind"] == "touch"]
            if not (touch and seen["self_force"] <= P.SELF_FORCE and all(x[1]["part"] == "palm" for x in touch)):
                return None, None                                # (the speeds: the track's preview, its rows'; the
            return float(rank(*self.flight.fly(touch[-1][2], touch[-1][3][None]))[0]), touch   # ball's impulse may
                                                                 # then push a joint faster)
        memo = self.serve_memo.get((i, key)) if key is not None else None
        if memo and budget[0] > 1:                   # (served before: that toss and delay, previewed once)
            c = rows(R @ np.asarray(memo[0]), memo[1])
            if c is not None:
                budget[0] -= 1
                if served(c, memo[1])[0] == 0.0:
                    return 0.0, [{"type": "stroke", "q": c["q"], "qd": c["qd"], **gains, "k0": W.k}]
        tries = []
        for _ in range(TOSS_TRIES):
            if budget[0] <= 2 or self.overdue(s):                # (two left: the palm's track and one service)
                break
            c = rows(v)
            if c is None:
                return None
            budget[0] -= 1
            rel = next((x for x in W.preview(i, c, rec["k_toss"] + 25, ball="held")["ball"] if x[1]["kind"] == "toss"),
                       None)
            if rel is None or k_c - rel[0] < 5:
                return None
            t = (k_c - rel[0]) / P.RATE
            path = self.flight.path(rel[2], rel[3], t_max=t + 0.02, dt=0.002)
            tries.append((v, rel, B - next((q for q in path if q[0] >= t), path[-1])[1]))
            err = [float(np.linalg.norm(x[2])) for x in tries]
            if err[-1] < 0.002 or err[-1] > 2.0 * min(err):      # (aimed; or going astray)
                break
            v = P.toss_step([(a, b) for a, _, b in tries], t)
        if not tries:
            return None
        v, rel, _ = min(tries, key=lambda x: float(np.linalg.norm(x[2])))     # (the best toss)
        budget[0] -= 1
        seen = W.preview(i, rows(v), k_c + 8, track=(1, k_c - 8, k_c + 8))     # (no ball: no impulse)
        if not P.fits(seen) or not seen["track"]:
            return None
        fine = [(rel[0] / P.RATE + q, p, u) for q, p, u in self.flight.path(rel[2], rel[3], dt=0.001,
                                                                           t_max=(k_c + 8 - rel[0]) / P.RATE)]
        tc, pc, vc = S.along(seen["track"], fine, self.flight.r, self.flight.e, self.flight.m, DELAYS)
        met, bias, tried, best = np.flatnonzero(np.isfinite(tc)), np.zeros(3), set(), None
        while budget[0] > 0 and not self.overdue(s):
            left = np.array([x for x in met if x not in tried], int)
            if not len(left):
                break
            score = rank(*self.flight.fly(pc[left], vc[left] + bias)) + 10.0 * np.abs(DELAYS[left])
            j = int(left[np.argmin(score)])
            tried.add(j)
            c = rows(v, DELAYS[j])
            if c is None:
                continue
            budget[0] -= 1
            got, touch = served(c, DELAYS[j])
            if got is None:
                continue
            if best is None or got < best[0]:
                best = (got, [{"type": "stroke", "q": c["q"], "qd": c["qd"], **gains, "k0": W.k}])
            if got == 0.0:
                if key is not None:
                    self.serve_memo[(i, key)] = ((R.T @ v).tolist(), float(DELAYS[j]))
                break
            bias = touch[-1][3] - vc[j]
        return best

    def over(self, h):
        """The flights from half h that the pair takes for in (tactics.over, MARGIN, its reading of the wind)."""
        return lambda land, top, cross: T.over(land, top, cross, h, COURT, self.flight.r, MARGIN)

    def legal(self, h, apex, margin=MARGIN):
        """The flights from half h the pair takes for legal services rising to apex (tactics.legal_service)."""
        return lambda land, top, cross: T.legal_service(land, top, cross, h, COURT, self.flight.r, margin, apex)

    # ------------------------------------------------------------------ the rest of the play
    def target(self, h) -> np.ndarray:
        """Our aim in the other half (the level's spread)."""
        aim = self.tech["aim_m"]
        tx = -h * float(self.g.uniform(3.2 * SCALE, HALF_L - 0.8 * SCALE)) + float(self.g.normal(0, aim))
        ty = float(np.clip(self.g.uniform(-HALF_W + 0.8 * SCALE, HALF_W - 0.8 * SCALE) + self.g.normal(0, aim),
                           -HALF_W + 0.2, HALF_W - 0.2))
        return np.array([float(np.clip(tx, -HALF_L + 0.3, HALF_L - 0.3)), ty])

    @staticmethod
    def clear_of(spot, stand, h) -> list:
        """The partner's spot moved GIVE away from where the hitter stands if nearer (on our half)."""
        off = spot - np.asarray(stand[:2], float)
        if np.linalg.norm(off) < GIVE:
            u = off / np.linalg.norm(off) if np.linalg.norm(off) > 1e-6 else np.array([0.0, -math.copysign(1, stand[1])])
            spot = np.asarray(stand[:2], float) + GIVE * u
        return [h * min(HALF_L, max(0.5, h * float(spot[0]))), min(HALF_W, max(-HALF_W, float(spot[1])))]

    def watch(self, over=False):
        """Our service in flight: its last state; once it is played or down, half its landing's error past the aim
        more into serve_err."""
        r = self.m.rally
        if not self.aimed:
            return
        if not over and in_service_flight(r) and r.last["robot"] in self.robots:
            if not self.m.k % 10:                                # (a look every 0.1 s)
                self.seen = self.see() or self.seen
            return
        if self.seen:
            h, aim = self.aimed
            got = np.array(self.flight.path(*self.seen)[-1][1][:2])
            self.serve_err[h] = self.serve_err.get(h, np.zeros(2)) + 0.5 * (got - aim)
        self.aimed = self.seen = None

    def defend(self, h):
        """After our attack: both back to defence."""
        yaw = 0.0 if h < 0 else math.pi
        for i, y in zip(self.robots, (1.5 * SCALE, -1.5 * SCALE)):
            self.intent(i, {"type": "move", "x": h * DEFEND, "y": y, "yaw": yaw})

    def coming(self, path, h) -> bool:
        """The ball comes down on our half (or near it)."""
        return path[-1][1][0] * h > -0.5

    def pick(self, nxt, p, last) -> int:
        if nxt == 1:
            return min(self.robots, key=lambda i: math.hypot(*(np.array(self.pos(i)) - p[:2])))
        return next(i for i in self.robots if i != last) if last in self.robots else self.robots[0]

    def pos(self, i):
        st = self.m.W.robot_state(i)
        return st["x"], st["y"]

    def role(self, nxt) -> int:
        """Our hit number nxt as 1 (the pass to the partner) or 3 (over the net): a level that plays fewer touches
        sends its last one over."""
        return 3 if nxt >= self.tech.get("touches", 2) else 1

    def returns(self, nxt) -> bool:
        """Whether our block of hit nxt sends the ball back over the net first: our last touch (role 3), or any active
        block's (tech swing: back over when it can, else the pass; the pass's partner's block back over when no stroke
        meets the pass in time)."""
        return self.role(nxt) == 3 or bool(self.tech.get("swing"))

    def intent(self, i, cmd) -> None:
        low, _ = P.lower_intent(P.channels(self.ch, self.m.W, i), self.m, i, cmd)
        if low:
            self.send(i, low)

    def together(self, i, cmds) -> bool:
        """Apply intents of robot i: all checked first (a hit that fails would leave the robot moved to the wrong spot),
        then lowered and sent in turn (a hit's preview sees the walk sent before it, and refuses a swing that would hit
        the body, as the players'). Whether every one was made (a walk may go without its hit: the robot is on its
        way)."""
        ch = dict(P.channels(self.ch, self.m.W, i))
        if any(P.check(ch, self.m, i, cmd) for cmd in cmds):
            return False
        for cmd in cmds:
            low, why = P.lower_intent(P.channels(self.ch, self.m.W, i), self.m, i, cmd)
            if why:
                return False
            if low:
                self.send(i, low)
        return True


def team(match, robots, level, **kw) -> Team:
    """The platform's pair of a level: Team (levels 1, 2) or, level TOP (L3), privileged.Privileged."""
    if level == TOP:
        import privileged
        return privileged.Privileged(match, robots, level, **kw)
    return Team(match, robots, level, **kw)


@functools.cache
def receiver():
    """The receiving policy (receiver/receiver.py; its state, per robot, kept by Team.policy_play)."""
    from receiver.receiver import Receiver
    return Receiver(POLICY)


@functools.cache
def second():
    """The second touch's policy (SECOND; its state kept by Team.second_play)."""
    from receiver.receiver import Receiver
    return Receiver(SECOND)


_RX_BODY: dict = {}


def upper_ahead(arb, d: int) -> np.ndarray:
    """The waist and arms' targets in force when a plan sent now is taken, d control steps on (the rows the arbiter
    has, or holds; d 0: now): what its first row must continue (the arbiter's continuity check). Once its copy saw
    a plan of the receiving policy refused (Seat.boundary; one plan per 20 ms: at x1 a reply a step late and the
    next on time reach the world a step apart), the policy's rows start there, not at its own last rows: else every
    later plan would start too far from the arms' targets, refused in turn (task 42: the arms froze for the rally;
    while none is refused its own last rows are these, a reply late or not)."""
    q = arb.q_b[12:29].copy()
    if d > 0:
        for g in ("waist", "arms"):
            if arb.owner[g] == "plan":
                P = arb.plans[g]
                q[arb.GROUPS[g] - 12] = P["Q"][min(P["i"] + d - 1, len(P["Q"]) - 1)]
    return q


def rx_state(W, i) -> dict:
    """Robot i's state as the receiving policy reads it (Receiver.robot_state; its own robot: the pelvis, the 29
    joints)."""
    import robot as RB
    from receiver.receiver import Receiver
    key = (id(W.model), i)
    got = _RX_BODY.get(key)
    if got is None or got[0] is not W.model:
        m, pelvis = W.model, W.pelvis[i]
        jnt = m.body_jntadr[pelvis]
        ids = [m.joint(RB.prefix(i) + j).id for j in RB.JOINTS]
        got = _RX_BODY[key] = (W.model, pelvis, int(m.jnt_qposadr[jnt]), int(m.jnt_dofadr[jnt]),
                               np.array([m.jnt_qposadr[j] for j in ids]), np.array([m.jnt_dofadr[j] for j in ids]))
    return Receiver.robot_state(W.data, *got[1:])


def tech_of(level: int) -> dict:
    """A level's tech (LEVELS; L3's: privileged.TECH)."""
    if level == TOP:
        import privileged
        return privileged.TECH
    return LEVELS[level]


def give_legs(W, robots, server, tech):
    """Before a rally's placement (a robot's policy starts fresh there): the pair's legs, the level's (World.give),
    the server's SERVE_LEGS. A rule of the world (Volley.setup gives them when the pair plays as a platform seat)."""
    for i in robots:
        want = SERVE_LEGS if i == server else tech.get("legs")
        if want and W.walkers[i] != want:
            W.give(i, want)


class Seat:
    """The scripted pair as a platform seat (core 0.5.6, core/platform_seat.py; v0.1 1.4, 10-31): its program, in a
    process of its own on the seat's CPUs (Sport.platform_program). It plays as it played inside the world (Team: the
    same plays, the same planner process for the plays that plan, planproc), on its own copy of the match: the match
    built from the same configuration and played on with exactly what the world applied (Volley.platform_observe:
    every command row of both sides and every resume, at its step), L steps late (L: the seat's camera latency,
    [observation] latency_steps): at the observation of step k its copy has played boundary k - L (the rows of it
    applied, the pair's play made on it) and no more. Its commands come back as a seat's acts do: received at r, in
    effect at r + the act path's lead (core/acts.py platform_receive; the joint layer's 0, sport.toml [timing]), so a
    play made at boundary b takes effect at b + L + lead at the earliest (Team.lag); a play that plans is planned
    that far ahead plus its planning budget (PLAN_LEAD, RX_LEAD, SERVE_LEAD), its rows with their steps (k0: early ones wait, late ones skip the steps past; a late service
    starts its rows then: Volley.platform_apply).

    What the pair reads is what it read in the world: a level (1-3) its own robots and the ball through its eyes
    (peer.Eyes: the true ball with the fitted noise; no further latency: its copy is L steps late), L3 the copy
    itself (the truth, your robots and your commands in force). Without a wall clock (core/local.py, the golden
    recordings) a planned play is waited for at the last boundary where it still takes effect at its step: the
    match is a function of its inputs; live (MatchConfig.slowdown set) it is sent as soon as it is planned. The copy
    must stay the world: a boundary out of step (a step it cannot play) is a technical failure, never a guess."""

    def __init__(self, sport, cfg):
        self.m = m = sport.build(cfg)                    # (seat mode: no pair inside it; its feed off)
        m.feed = None
        m.W.power, m.W.self_contacts = None, lambda: None   # (the power audit and the self-collision records:
                                                         # recorded only, read at the match's end, by the world's
                                                         # own; not kept by its copy: 5 % of a step, its state the
                                                         # same bit for bit)
        self.L = int(m.seat_lat)
        self.team = team(m, [i for i in range(4) if m.team[i] == "scripted"], int(cfg.level or 1), lag=m.seat_lag)
        self.live = getattr(cfg, "slowdown", None) is not None
        self.rate = P.RATE / float(cfg.slowdown) if self.live else None   # the match's steps a wall second
        if self.live:                                    # its planner's processes: the seat's CPUs but this one's and
            self.team.procs = max(0, int((cfg.platform_seat or {}).get("cpus") or 0) - 2)     # the planner's; all
            self.team.pool = planproc.Worker(m.W.xml, m.W.n, m.W.model, self.team.procs)   # started now (the first
                                                         # play's plan would wait a second for them)
        self.b, self.rows = 0, {}                        # the next boundary to play (the copy at its state); rows by step

    def decide(self, job) -> dict:
        obs = job["obs"]
        if self.live:                                    # (the world's step when it sent this: its plays' clock)
            self.team.clock = (int(obs["to"]) + self.L, time.monotonic(), self.rate)
        for row in obs["rows"]:
            if row[0] < self.b:
                raise RuntimeError(f"a row of step {row[0]} came after the copy played it (at {self.b})")
            self.rows.setdefault(int(row[0]), []).append(row[1:])
        out = []
        while self.b <= obs["to"] and not self.m.over:
            out += self.boundary(self.b)
            self.m.step()
            self.b += 1
        if self.live and not self.m.over:
            out += self.team.take(self.b - 1, True)
        return {"commands": out, "info_steps": {"truth": int(obs["to"])}} if out else {"commands": []}

    def boundary(self, b: int) -> list:
        """Boundary b of the copy: the rows the world applied there, in order (the pair's own: its plan adopted), then
        the pair's play (as Volley.control made it before the world's step) and the rows to send."""
        m, T = self.m, self.team
        for e in self.rows.pop(b, ()):
            if e[0] == "resume":
                r = m.rally
                m.resume()
                if m.rally is not r:                     # (a new rally: Volley.setup)
                    T.new_rally()
            else:
                own = [int(i) for i, c in e[2].get("cmds", ()) if c.get("type") == "plan" and "k0" not in c] \
                    if e[1] == "scripted" else []
                last = {i: m.W.arbs[i].last_plan_step for i in own}
                m.apply(e[1], e[2])
                if e[1] == "scripted":
                    T.adopt(e[2])
                    T.rx_refused |= {i for i in own if m.W.arbs[i].last_plan_step == last[i]}   # (refused)
        if m.k != b or m.waiting:
            raise RuntimeError(f"the copy left the world at boundary {b} (its step {m.k}, waiting {m.waiting})")
        T.act()
        return T.take(b, self.live)


def think(cls, pair_lead, saved, ahead, lead, gate=None, clock=None):
    """(In the pair's process: planproc.) The match `lead` steps on (ahead.run), the play of that step by a pair (a
    `cls`, its lead `pair_lead`) of memory `saved`: (its memory after it, the commands it sent, the seconds it took).
    clock: a platform seat's live (Team.now_k)."""
    t0 = time.perf_counter()
    ahead.run(lead)
    other = object.__new__(cls)
    other.__dict__.update(saved)
    other.m, other.lead, other.outbox, other.defer, other.passed = ahead, pair_lead, [], False, gate
    other.clock = clock
    if other.peer():                                    # (its previews fly a ball in its own reading of the wind)
        ahead.W.wind = other.flight.wind.copy()
    other.play()
    return ({k: v for k, v in other.__dict__.items() if k not in VOLATILE}, other.outbox, time.perf_counter() - t0)


class Ahead:
    """What the pair reads of the match `steps` control steps on (think: a play planned off the world thread): the
    world copied at the snapshot (pickled under the world's lock: Team.submit) and stepped on with the commands in force
    (the other side's too: it does not know their next ones), the rally fed the world's events by the referee (referee;
    a peer's: the rally as of the snapshot, which its sight then has: no touch of the next steps foretold), the time.
    The play's commands go to this world (send: its later previews see them)."""

    def __init__(self, m, referee=True):
        self.W, self.rally, self.points = m.W, m.rally, m.points          # (the match's own: the pickle is the copy)
        self.referee = referee
        self.k, self.server, self.team, self.half = m.k, m.server, m.team, dict(m.half)
        self.body, self.robot_spec, self.cfg = m.body, m.robot_spec, m.cfg

    def side_of_robot(self, i) -> int:
        return self.half[self.team[i]]

    def run(self, steps: int):
        over = None if self.referee else True
        for _ in range(steps):
            for ev in self.W.step():
                if over is None:
                    ev = dict(ev, **({"side": self.side_of_robot(ev["robot"])} if ev["kind"] in ("touch", "net") else {}))
                    over = REF.decide(self.rally, ev)
            self.k += 1


_SCALARS = frozenset((float, int, bool, str, type(None)))   # what plain() gives back as it is


def plain(x):
    """A command as JSON gives it back (lists, floats, ints, str): the row the Host records and the replay applies.
    A list of plain scalars and a numeric array are converted in C (the same values: time and latency §4, the world
    thread's Python; a joints command of 300 rows x 29 element by element took ~1 ms under the world's lock)."""
    if type(x) in _SCALARS:
        return x
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, np.ndarray) and x.ndim and x.dtype.kind in "biuf":
        return x.tolist()
    if isinstance(x, (list, tuple, np.ndarray)):
        if not isinstance(x, np.ndarray) and _SCALARS.issuperset(map(type, x)):
            return list(x)
        return [plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x)
    return str(x) if isinstance(x, np.str_) else x


@functools.cache
def recipes(control: str = "arbiter", table: str = "serves.json") -> list:
    """The platform's two-hand services of a control (serves.json, servefit.py table: rehearsed with FALCON on the
    legs, the server standing servefit.SETTLES; "open": the low level's, every robot of its matches; "arbiter": the
    high level's): the right arm's stroke (strokes.rows params, windup, hold), the left palm's toss (its start, its
    velocity in the robot's frame), the contact step and the ball's centre then (ball_at: the robot's frame), the ball
    sent out (point, v_out: its state just after), its family (mid, short, deep) and how robust it is. table: another
    table (serves_fast.json: L2's and L3's); missing or without rows of the control: serves.json's."""
    path = Path(__file__).resolve().parent / table
    got = [r for r in json.loads(path.read_text()) if r["control"] == control] if path.exists() else []
    return got or (recipes(control) if table != "serves.json" else [])
