"""beachvolleyball: 2 v 2 beach volleyball by Unitree G1 humanoids, real time. The four groups of contract ②
(core/sport.py):
  world        World (world.py): four G1s of the robot library in MuJoCo, each driven only through its joint-group
               arbiter (FALCON walking the legs); the ball (court.py) by impulses on the palms, bodies and the net; a
               practice world of opponent "none" has your two robots only (the other side off the field: not built)
  actions      low: the arbiter's own commands for a robot: walk (FALCON's velocity command), plan (rows of joint
               targets for some of legs / waist / arms), walk_plan (a walk: v or v as rows;
               with a plan) (open control: joints too; no goal: the player walks its robots, no toss: its arm tosses
               the ball off the palm); high: move / hit / toss, lowered by plan.py (not public: imported only for
               them) into walk_plan commands (move: a goal the world walks to; toss, hit: the arms' plan)
  referee      referee.py rules a rally from the world's events; this file keeps the score, the side switches every
               5 points and the service order (FIVB 12.2); one set to 15 (2 ahead), capped at 16-all; one service a point (a
               service fault loses it); and the falls
               (D11: a robot not up within 3 s of a fall is stood up where it lies)
  observation  observe: score, service, the side's hits, its half, its own robots' bodies; cameras: each own robot's
               head camera only (the real G1's D435i, fixed on the trunk, tilted 30 deg up: the robot looks elsewhere by
               turning its waist or body; the user's decision of 2026-10-29) (the ball and the other robots only in
               the images)
The side that serves first starts on the half x < 0 with robots 0 and 1; a seat commands its robots as entities
"1" and "2" (team format: one robot, "1").
"""
from __future__ import annotations

import functools
import math
import os
import time

import mujoco
import numpy as np

import referee as R
import robot as RB
import scenery
import wind as windmod
from court import HALF_L, HALF_W, SCALE
from core.rng import stream
from core.spec import load
from core.sport import (FINISHED, PLAYING, UNIT_OVER, LowLayer, MatchBase, Phase, Refused, check_command, parse_action,
                        sha_json)
from skill_api import HIT
import world as WD
from world import DT, World, scene_assets, scene_xml

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = load(HERE)
WALKER = DECL["body"]["walker"]                              # the legs' walking policy; /spec walking: its table
DECL["spec"].update(walker=WALKER, walking=DECL["walking"][WALKER])
LOW = DECL["modes"]["low"]
OPEN = LOW.get("official", "skill") == "open"                # the low level is open robot control (the user's decision
if OPEN:                                                     # of 2026-10-18): its players' robots on an OpenArbiter
    DECL["spec"]["open_walker"] = LOW.get("walker", "falcon_legs")   # with this walker (FALCON on the legs only)
# the players' walking service: only when [seat.low] policies lists FALCON (v0.1 1.6: none by default, the user 10-31:
# none given); without it the players' legs are theirs (world.py walkerless) and the layer has no walking command
PLAYER_WALKER = bool({"falcon", "falcon_lowerbody"} & set(DECL["seat"]["low"].get("policies") or []))
PRACTICE_SEED0 = 1_000_000                                   # D1: practice seed S runs world seed 1 000 000 + S
PP_DECL = (DECL.get("devworld") or {}).get("practice_player") or {}
PRACTICE_PLAYERS = ("practice_player", *(PP_DECL.get("variants") or {}))   # the practice player and its variants (C3.6)
PRACTICE_OPPONENTS = ("none", *PRACTICE_PLAYERS, "self")    # sport.toml [devworld] opponents: never an official level
                                                             # (decided 10-21: practice shows public content only)
PP_TRUTH = bool(PP_DECL.get("truth_state"))                  # C3.3 (declared): the practice player (not its variants)
RETEST_LEVELS = tuple(int(x) for x in PP_DECL.get("platform_levels") or ())   # the match format's retest-only levels
                                                             # (tools/sportlib.retest_levels; GROWTH, as #664 / #665):
                                                             # never offered to a seat; the platform seat then plays the
                                                             # other side with the practice player (PPProgram)


def robots_on_field(cfg) -> int:
    """The robots the world is built with: four; two in a practice world of opponent "none" (core/practice.py: the
    other side's robots are off the field, not built: your side alone with the ball launcher)."""
    alone = len(cfg.side_list()) == 1 and ((cfg.params or {}).get("practice") or {}).get("opponent") == "none"
    return 2 if alone else 4


def _service_defaults():
    """(As soccer's.) Work around a setting the v0.2 generator does not pass to the sim service yet (tools/generate.py
    sim_env): the seats' sides of the team format (RO_SIDES; without them every seat is its own side and a team seat
    finds no robot of its own). core.serve imports the plugin before it reads the environment, so this default reaches
    its MatchConfig; a set value always wins. Mesa's llvmpipe starts one render thread per host CPU in every render
    worker: with four seats' camera workers that alone exceeds the sim container's pids_limit, and two threads draw the
    same pixels."""
    e = os.environ
    sides = DECL["formats"].get(e.get("RO_FORMAT", ""), {}).get("sides")
    if e.get("RO_SPORT") == DECL["sport"]["name"] and sides and not e.get("RO_SIDES"):
        e["RO_SIDES"] = ",".join(f"{k}={v}" for k, v in sides.items())
    e.setdefault("LP_NUM_THREADS", "2")


_service_defaults()
S = DECL["spec"]
REVISION = DECL["sport"]["revision"]
WIND_POLES = [[-4.0 * SCALE, HALF_W + 2.5, 2.0], [4.0 * SCALE, HALF_W + 2.5, 2.0]]   # in the far free zone; the
                                                             # mouths at 2.0 m (3.6 m before 11-01: about 30 deg above
                                                             # the head camera's horizon from the court, outside its
                                                             # +-21 deg; a calm sock hangs 1.8 m, its tail 0.2 m up)
AREA = (HALF_L + 3.5, HALF_W + 3.0)                          # m: |x|, |y| within the boards (the free zone: 3.5 m
                                                             # beyond the end lines, 3 m beyond the sidelines; not
                                                             # scaled with the court: D7)
HEAD = {"width": 424, "height": 240}                         # the head camera's image: one of the D435i's colour
                                                             # modes (its optics: /spec robot); 640 x 360 up to
                                                             # 2026-11-02 (revision 22: real time on the CPU)
ROBOT = RB.spec(S["walking"], S["walker"])
SERVE_PALM = (0.28, 0.05, 0.10)                              # the server's left palm (trunk frame), facing up, the
                                                             # ball resting on it in front of the chest (/spec server)
SERVER_ARMS = [-0.3523, 0.6679, -0.5621, -0.063, 0.8149, -0.4026, -0.0088] + RB.ARM_REST[7:]   # its left arm:
                                                             # plan.Body.ik of SERVE_PALM, rounded (a test checks);
                                                             # the right arm at rest, free to wind up
MAX_ROWS = RB.B.decl["lowlevel"]["max_rows"]                 # a walk_plan's walking rows (3 s)
NUM = {"type": "number", "digits": 4}
TOSS_H = (0.2, 1.6)                                          # m: the high level's toss (plan.py toss: higher, the palm
                                                             # would leave its reach or a joint its speed)
TOSS_D = 0.8                                                 # m: how far aside a toss may go (dx, dy)
TOSS_DOC = ("the server's left palm, the ball resting on it, rises and brakes: the ball leaves it fast enough to "
            "rise this high above where it leaves (plan.py toss: previewed, the palm's velocity at the release "
            "corrected by the ball's)")
TOSS_DXY = "how far {} of where it rested (the robot's frame) the ball comes back down to that height (no drag, no wind)"
SERVER_DOC = {"palm": "left", "palm_centre_trunk_m": list(SERVE_PALM), "arms": SERVER_ARMS,
              "text": "the server's start pose (service): its left palm's centre at palm_centre_trunk_m (x forward, y "
                      "left, z up from the trunk, torso_link), facing up, the ball resting on it; arms: its 14 arm "
                      "angles (/spec robot joints order, left arm first), the right arm at rest"}
FALL_UP_S = 3.0                                              # D11: not up within 3 s of a fall: stood up
STAND_UP_NET, STAND_UP_APART = 0.5, 0.7                      # m: where (off the net, off the other robots)
RECEIVERS_X, RECEIVERS_Y = 3.6 * SCALE, 1.5 * SCALE          # D4: the receivers' spots (off the net, either side)
STALL_STEPS = 6000                                           # steps of a world frozen between rallies without a resume:
                                                             # a diverged replay (no harness steps a frozen world this long)
MATE = (2.4 * SCALE, 1.2 * SCALE)                            # D4: the server's partner's spot


FEED_UNSEEN = 1000                                           # steps of a seat-mode match nobody observes (a replay):
                                                             # its feed for the platform seat dropped
PIN = {"pin_first": True}                                   # MatchConfig params: the seat serves first (first_toss)


def first_toss(cfg) -> int:
    """The coin toss (FIVB 7.1; its winner taken to serve), drawn from the seed (core.rng stream "coin_toss", as
    billiards' break and curling's hammer), in every format (the duel and the team since revision 20: FIRST_PLAYER's
    side served first, and with the service deciding most points the first order decided the match): 0 the first
    side serves first (FIRST_PLAYER's; the seat's in the match format), 1 the other (the scripted pair). Swapping the
    first order with the same seed swaps who serves first. A practice world or a config with params
    {"pin_first": true} (the studies and checks that stage a service of the seat) keeps the first side first."""
    p = cfg.params or {}
    if p.get("practice") or p.get("pin_first"):
        return 0
    return int(stream(cfg, "coin_toss").integers(2))


class Volley(MatchBase):
    dt = DT

    def __init__(self, cfg):
        self.cfg, self.k = cfg, 0
        self.robot_spec = ROBOT
        sides = cfg.side_list()
        self.single = len(sides) == 1
        first = cfg.first if cfg.first in sides else sides[0]
        self.order = [first] + [s for s in sides if s != first] + (["scripted"] if self.single else [])
        if first_toss(cfg) == 1:                                # FIVB 7.1: the coin toss (its winner serves)
            self.order.reverse()
        self.team = {0: self.order[0], 1: self.order[0], 2: self.order[1], 3: self.order[1]}
        self.practice = dict((cfg.params or {}).get("practice") or {})     # a practice world (D1; core/practice.py)
        self.no_opponent = self.single and self.practice.get("opponent") == "none"   # the launcher only
        retest = cfg.level is not None and int(cfg.level) in RETEST_LEVELS
        if retest and not self.single:
            raise ValueError(f"opponent level {cfg.level}: a retest-only level of the match format")
        self.pp = retest and not self.no_opponent and not self.practice   # the other side is the practice player
        if self.pp and not getattr(cfg, "platform_seat", None):           # (PPProgram, in the platform seat)
            raise ValueError(f"opponent level {cfg.level} (the practice player, retest only) plays only as a platform "
                             "seat (MatchConfig.platform_seat)")
        self.n = robots_on_field(cfg)                        # 2 without an opponent: robots 2 and 3 are not built
        self.open = cfg.action_level == "low" and OPEN       # open robot control: every robot (the scripted pair's
        players = [i for i in range(self.n) if self.team[i] != "scripted" or self.pp]   # commands through the players'
                                                             # interface; the practice player's robots are a player's)
        self.W = World(S, windmod.draw(cfg, "match", S["wind_max_m_s"]), WIND_POLES, n=self.n,
                       open_robots=range(self.n) if self.open else (), players=players,
                       walkerless=players if self.open and not PLAYER_WALKER else (), sensing_seed=cfg.seed)
        self.launches = 0                                    # practice: balls launched (practice_set)
        self.fall = R.Falls(self.n, FALL_UP_S)               # D11
        self.fall_log: list = []                             # [t, robot] of each fall (recorded only: final_fields)
        self._owner = None                                   # (robot_contacts: geom -> robot)
        self.score = {s: 0 for s in self.order[:2]}
        self.half = {self.order[0]: -1, self.order[1]: 1}
        self.serving, self.last_server = self.order[0], {self.order[0]: None, self.order[1]: None}
        self.server = 0                                      # 12.2: robot 0 serves first
        self.points: list[dict] = []
        self.scored = False                                  # the last rally ended with a point
        self.rally = None
        self.channels: dict = {}                             # robot -> (placement, its planner channels: plan.py)
        self.over = False
        self.waiting = False                                 # a rally ended: frozen until resume()
        self.frozen = 0                                      # steps asked for while frozen (STALL_STEPS)
        # the observation built once per seat and match state in a real-time world (time and latency §4, soccer_ssl
        # 14e663637): an observe and the act replies of one step share it; _mut counts every change of the match
        # between steps (a step, a command, a resume, a practice launch or placement): the cache's key with the step
        self._mut = 0
        self._obs = {} if cfg.slowdown is not None else None
        # core 0.5.6 (v0.1 1.4, 10-31: core/platform_seat.py): with MatchConfig.platform_seat (the Host's, every
        # match of the match format) the scripted pair plays as a player seat: its program (scripted.Seat) in a process
        # of its own plays on its own copy of the match, fed what the world applied (platform_observe: every command
        # row and resume at its step, L steps late); its commands come back as a seat's acts (apply("scripted", row):
        # platform_apply); the world gives its robots their legs (setup) and decides nothing for it. Without one (the
        # tools' matches: b9.py, drill.py, levels.py; an episode recorded before) the pair plays inside the world
        self.scripted = None
        self.seat_mode = self.single and not self.no_opponent and bool(getattr(cfg, "platform_seat", None))
        self.feed, self.fed_to = ([] if not self.pp else None), -1   # seat mode: what the world applied, not yet
                                                             # observed (platform_observe); the last boundary given (the
                                                             # practice player keeps no copy of the match: no feed)
        if self.seat_mode:
            from core import parity
            tm = parity.seat_timing(cfg, DECL)
            self.seat_lat = max(1, tm.latency("camera") or 0)   # L: what the pair sees is this late
            self.seat_lag = self.seat_lat + tm.lead()            # + the act path's lead (r + lead): the first step a
                                                                 # play made on what it sees can take effect at
        elif self.single and not self.no_opponent:
            import scripted
            self.scripted = scripted.team(self, [i for i in range(4) if self.team[i] == "scripted"], int(cfg.level or 1))
        self.setup()

    @property
    def body(self):
        """The planner's robot (plan.Body): the high level's and the scripted pair's."""
        return planner_body()

    # ------------------------------------------------------------------ seats and robots
    def robots_of(self, seat) -> list[int]:
        side = self.cfg.side_of(seat)
        own = [i for i in range(self.n) if self.team[i] == side]
        if len(self.cfg.seats_of(side)) == 2:                # team format: one robot per seat
            return [own[self.cfg.seats_of(side).index(seat)]]
        return own

    def entities(self, seat):
        return tuple(str(k + 1) for k in range(len(self.robots_of(seat))))

    def robot(self, seat, entity) -> int:
        return self.robots_of(seat)[int(entity) - 1]

    def side_of_robot(self, i) -> int:
        return self.half[self.team[i]]

    # ------------------------------------------------------------------ rallies
    def setup(self):
        """Between rallies (frozen): the robots to their places, the ball to the server, the whistle."""
        srv_side, rcv_side = self.serving, [s for s in self.order[:2] if s != self.serving][0]
        self.last_server[srv_side] = self.server
        h = self.half[srv_side]
        if self.scripted:                                    # its robots' legs for this rally (before they are placed)
            self.scripted.prepare()
        elif self.seat_mode and not self.pp:                 # (the practice player's robots: their legs are its own)
            import scripted
            scripted.give_legs(self.W, [i for i in range(4) if self.team[i] == "scripted"], self.server,
                               scripted.tech_of(int(self.cfg.level or 1)))
        for i in range(self.n):                              # (without an opponent: your two robots only)
            hi = self.half[self.team[i]]
            yaw = 0.0 if hi < 0 else math.pi
            if i == self.server:                             # holding the ball forward on its left palm
                self.W.place(i, hi * (HALF_L + 0.6), 0.0, yaw, SERVER_ARMS)
            elif self.team[i] == srv_side:
                self.W.place(i, hi * MATE[0], MATE[1], yaw)
            else:
                k = [j for j in range(4) if self.team[j] == rcv_side].index(i)
                self.W.place(i, hi * RECEIVERS_X, (-RECEIVERS_Y, RECEIVERS_Y)[k], yaw)
        self.fall.reset()
        mujoco.mj_forward(self.W.model, self.W.data)
        self.W.hold(self.server)
        self.W.ball.v = np.zeros(3)
        self.W.ball_step()
        self.rally = R.Rally(self.server, h, float(self.W.data.time))
        if self.scripted:
            self.scripted.new_rally()

    def step(self):
        self._mut += 1
        if self.over:
            return []
        if self.waiting:                                     # the core resumes every rally's end before it steps (the
            self.frozen += 1                                 # episode's resume row): a world stepped this long without
            if self.frozen > STALL_STEPS:                    # one is a replay that left its recording; fail, never loop
                raise RuntimeError(f"stepped {self.frozen} times at step {self.k} while the rally is over and nothing "
                                   "resumed it: the replay diverged from its recording (a golden of an older revision "
                                   "must be recorded again)")
            return []
        self.frozen = 0
        if self.feed is not None and self.fed_to < 0 and self.k > FEED_UNSEEN:   # (nobody observes it: a replay, a
            self.feed = None                                                     # tool; the feed kept no longer)
        self.control()
        events = self.W.step()
        self.k += 1
        t = float(self.W.data.time)
        self.falls(t)
        if self.no_opponent:                                 # practice, the launcher: no service clock; a rally's
            out = R.rally_clock(self.rally, t, S["rally_cap_s"]) if self.rally.served else None   # from its ball
        else:
            out = R.serve_clock(self.rally, t) or R.rally_clock(self.rally, t, S["rally_cap_s"])
        for ev in events:
            if out:
                break
            ev = dict(ev)
            if ev["kind"] in ("touch", "net"):
                ev["side"] = self.side_of_robot(ev["robot"])
            if ev["kind"] == "touch":
                ev["near"] = self.intruders(ev["side"])
            out = R.decide(self.rally, ev)
        for ev in () if out else self.robot_contacts():
            out = R.decide(self.rally, ev)
            if out:
                break
        if out:
            self.end_rally(*out)
        return events

    def intruders(self, side) -> list[int]:
        """11.2 (referee.hinder): the robots of the side other than `side` standing in side's half (their pelvis past
        the net's plane) within R.INTERFERE_M of the ball (horizontally)."""
        b, out = self.W.ball.p, []
        for j in range(self.n):
            sj = self.side_of_robot(j)
            if sj != side:
                x, y = self.W.ground_xy(j)
                if x * sj < 0 and math.hypot(x - b[0], y - b[1]) < R.INTERFERE_M:
                    out.append(j)
        return out

    def robot_contacts(self) -> list[dict]:
        """11.4.1 (referee.opponent_contact): the contacts between robots of the two sides after this control step's
        last physics step, each a bump event (the robots, their halves, the contact point)."""
        d = self.W.data
        if self._owner is None:                              # geom -> its robot (-1: none)
            self._owner = np.full(self.W.model.ngeom, -1, np.int64)
            for g, i in self.W.owner.items():
                self._owner[g] = i
        g = d.contact.geom[:d.ncon]
        if not len(g):
            return []
        a, b = self._owner[g[:, 0]], self._owner[g[:, 1]]
        out = []
        for k in np.nonzero((a >= 0) & (b >= 0) & (a != b))[0]:
            i, j = int(a[k]), int(b[k])
            si, sj = self.side_of_robot(i), self.side_of_robot(j)
            if si != sj:
                out.append({"kind": "bump", "robots": [i, j], "sides": [si, sj], "t": round(float(d.time), 4),
                            "point": [float(x) for x in d.contact[int(k)].pos]})
        return out

    def control(self):
        """The platform's part of a control step: the scripted pair's play (scripted.py: what plans, off this thread)."""
        if self.scripted:
            self.scripted.act()

    def platform_commands(self, k, wait=True):
        """The scripted pair's command rows due at step k (core 0.4.1, Match.platform_commands; scripted.Team.due):
        planned in its own thread from a snapshot, installed through apply("scripted", row) and recorded, so the
        replay installs them without planning."""
        return [("scripted", row) for row in self.scripted.due(k, wait)] if self.scripted else []

    def falls(self, t):
        """D11 (referee.Falls): a fall is no fault; a robot not back in a standing or walking posture within FALL_UP_S
        of its fall is stood up where its pelvis lies, on its own half at least STAND_UP_NET off the net and
        STAND_UP_APART from the other robots, facing the net, its plan dropped."""
        W = self.W
        was = list(self.fall.down)
        due = self.fall.due(t, W.fallen, W.upright)
        self.fall_log += [[round(t, 3), i] for i, d in enumerate(was) if d is None and (self.fall.down[i] is not None
                                                                                       or i in due)]
        for i in due:
            h = self.side_of_robot(i)
            p = W.ground_xy(i)
            p[0] = h * max(STAND_UP_NET, h * p[0])
            p = R.stand_spot(p, [W.ground_xy(j) for j in range(self.n) if j != i], STAND_UP_APART)
            self.W.place(i, float(p[0]), float(p[1]), 0.0 if h < 0 else math.pi)

    def launch(self, p, v):
        """Practice without an opponent (D1 /set): the ball in flight from p at v now, as the opposing side's ball
        just played over (any rally under way ends without a point: a new rally from this ball). The referee rules
        it as a ball coming over (not a service), your side's hits and the landing as in a match."""
        self._mut += 1
        W, t = self.W, float(self.W.data.time)
        opp_half = -self.half[self.order[0]]
        r = R.Rally(next(i for i in range(4) if self.team[i] == self.order[1]), opp_half, t)
        r.tossed = r.served = True
        r.owner, r.hits, r.last_side, r.attack_done = opp_half, 1, opp_half, True
        r.last = {"kind": "launch", "robot": -1, "t": t, "side": opp_half}
        self.rally = r
        W.ball.held, W.ball.p, W.ball.v = None, np.asarray(p, float).copy(), np.asarray(v, float).copy()
        W.ball.top = W.ball.top_before = float(W.ball.p[2])
        W.data.mocap_pos[W.ball_mocap] = W.ball.p
        self.launches += 1

    def end_rally(self, winner_half, rule, why):
        winner = next(s for s in self.order[:2] if self.half[s] == winner_half)
        srv = self.half[self.serving]
        service_fault = winner_half != srv and not self.rally.received                  # (it loses the point)
        if self.no_opponent:                                 # practice, the launcher: no set end,
            self.score[winner] += 1                          # no side switch; your side serves (or a launch comes)
            launched = self.rally.last is not None and self.rally.last.get("kind") == "launch" or \
                self.rally.serving_side != srv
            self.points.append({"winner": winner, "rule": rule, "why": why, "server": None if launched else self.server,
                                "launched": launched, "service_fault": winner_half != self.rally.serving_side and not
                                self.rally.received and not launched, "score": dict(self.score),
                                "t": round(float(self.W.data.time), 3)})
            self.scored, self.waiting = False, True
            return
        self.scored = True
        self.score[winner] += 1
        self.points.append({"winner": winner, "rule": rule, "why": why, "server": self.server,
                            "service_fault": service_fault, "score": dict(self.score),
                            "t": round(float(self.W.data.time), 3)})
        a, b = (self.score[s] for s in self.order[:2])
        if (max(a, b) >= S["set_points"] and abs(a - b) >= 2) or max(a, b) > S["cap_points"]:
            self.over = True
            return
        if sum(self.score.values()) % S["serves_per_turn"] == 0:    # D14: the service in turns of serves_per_turn points
            self.serving = next(s for s in self.order[:2] if s != self.serving)
            mates, prev = [i for i in range(4) if self.team[i] == self.serving], self.last_server[self.serving]
            self.server = mates[0] if prev is None else next(i for i in mates if i != prev)   # its robots in turn
        self.waiting = True

    def resume(self):
        self._mut += 1
        if self.feed is not None and self.seat_mode:         # (the platform seat's copy resumes there too)
            self.feed.append((self.k, "resume"))
        if self.waiting and not self.over:
            if self.scored and sum(self.score.values()) % S["switch_every"] == 0:
                for s in self.half:
                    self.half[s] = -self.half[s]
            self.waiting = False
            self.setup()

    # ------------------------------------------------------------------ the platform seat (core 0.5.6)
    def platform_seats(self):
        """The scripted pair plays as a player seat (MatchConfig.platform_seat): scripted.Seat."""
        return ["scripted"] if self.seat_mode else []

    def platform_observe(self, side, k):
        """Under the world's lock after step k (and when a rally starts): the pair's observation of step k, L steps
        late (L: the seat's camera latency): what the world applied at every boundary up to k - L not yet given (each
        command row of both sides and each resume, in order: (step, "cmd", seat, command) or (step, "resume")) and that
        boundary ({"to": k - L, "rows": [...]}), or None (nothing new). Its program plays its copy of the match on
        with them (scripted.Seat): the levels read the ball off it through their eyes, the BOSS the truth and your
        commands in force (sport.toml [formats.match] boss_text)."""
        if side == "scripted" and self.pp:
            return self.pp_view(k)
        if side != "scripted" or not self.seat_mode or self.feed is None:
            return None
        to = int(k) - self.seat_lat
        n = 0
        while n < len(self.feed) and self.feed[n][0] <= to:
            n += 1
        rows, self.feed = self.feed[:n], self.feed[n:]
        if not rows and to <= self.fed_to:
            return None
        self.fed_to = max(self.fed_to, to)
        return {"to": to, "rows": rows}

    def pp_view(self, k) -> dict | None:
        """A retest-only level (RETEST_LEVELS): the practice player's view of step k, as its practice world gives it
        (core/practice.py pp_view; sport.toml [devworld.practice_player] truth_state): the other side's state through
        the whitelist with its side's ground truth on each robot (practice_truth_of), no images; None while no rally is
        in play (the practice world asks it only then). "wall": when it was taken (PPProgram skips a stale one)."""
        if self.waiting or self.over:
            return None
        from core.observe import filter_fields
        if "whitelist" not in _PP:
            from core import spec as spec_mod
            _PP["whitelist"] = spec_mod.whitelist(DECL)
        st, _ = filter_fields(self.observe("scripted"), _PP["whitelist"])
        t = practice_truth_of(self, "scripted")
        st["robots"] = {e: dict(r, practice_truth=t) for e, r in st["robots"].items()}
        view = {"state": {"seat": "B", "phase": "running", "world": "running", "step": int(k), "t_sim": k * DT,
                          "done": False, **st}, "observation": {}}
        return {"view": view, "wall": time.monotonic()}

    def platform_apply(self, row) -> dict:
        """A row of the pair's program takes effect (received as a seat's act, at r + the act path's lead): its commands sent in turn
        (rows with k0: an early one waits for its step, a late one skips the steps past); a service planned for step
        k_eff that comes later starts its rows then (the server stands still meanwhile: its toss and stroke only move
        on, as before core 0.5.6)."""
        cmds, late = row.get("cmds", []), self.k - int(row.get("k_eff", self.k))
        if row.get("serve") and late > 0:
            cmds = [[i, dict(c, k0=c["k0"] + late) if "k0" in c else c] for i, c in cmds]
        why = [w for i, c in cmds if (w := self.W.command(int(i), c))]
        return {"effect_step": self.k, **({"late_steps": late} if late > 0 else {}), **({"refused": why} if why else {})}

    # ------------------------------------------------------------------ referee
    def phase(self):
        if self.over:
            return Phase(FINISHED, reason="match_over")
        if self.waiting:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason="point")
        return Phase(PLAYING)

    def scores(self):
        return {s: self.score[s] for s in self.order[:2] if s != "scripted"}

    def continuous_score(self):
        """sport.toml [score] (core 0.2.14): each side's share of the set's points, 0-1 (0.5 before any point); the
        scripted pair's points count (scores() leaves them out)."""
        total = sum(self.score.values())
        return {s: self.score[s] / total if total else 0.5 for s in self.score}

    def tiebreaks(self):
        def points(m):
            a, b = (m.score[s] for s in m.order[:2])
            return None if a == b else (m.order[0] if a > b else m.order[1])
        return [("set_score", points)]

    def state_digest(self):
        return sha_json({"k": self.k, "score": self.score, "points": self.points,
                         "ball": self.W.ball.state(), "down": self.fall.down,
                         "q": [round(float(x), 6) for x in self.W.data.qpos],
                         "arbiters": [[round(float(x), 6) for x in a.memory()] for a in self.W.arbs],
                         "navigators": [g.memory() if g else None for g in self.W.goals],
                         "waiting": [w.memory() for w in self.W.waiting]})

    # ------------------------------------------------------------------ observation
    def observe(self, seat, query=None):
        """The seat's observation (sport.toml [observation] fields); in a real-time world built once per seat and
        match state (_mut): a copy of the same dict until something changes the match."""
        if self._obs is None:
            return self.observation(seat)
        key = (self.k, self._mut)
        hit = self._obs.get(seat)
        if hit is None or hit[0] != key:
            hit = self._obs[seat] = (key, self.observation(seat))
        return dict(hit[1])

    def observation(self, seat):
        side = self.cfg.side_of(seat)
        opp = [s for s in self.order[:2] if s != side][0]
        mine = self.robots_of(seat)
        r = self.rally
        out = {"score": {"you": self.score[side], "opponent": self.score[opp]}, "half": self.half[side],
               "time_s": round(float(self.W.data.time), 3),
               "situation": "between_rallies" if self.waiting or self.over else ("rally" if r.served else "service"),
               "serving": self.serving == side,
               "server": str(mine.index(self.server) + 1) if self.server in mine else None,
               "service_clock_s": round(max(0.0, R.SERVE_S - (float(self.W.data.time) - r.whistle_t)), 3)
               if not r.served else None,
               "your_hits": r.hits if r.owner == self.half[side] else 0,
               "robots": {str(n + 1): self.W.robot_state(i) | {
                   "holding_ball": self.W.ball.held == i,
                   "tossed_s": round(r.toss_t, 3) if r.toss_t is not None and r.server == i else None}
                          for n, i in enumerate(mine)}}
        if self.points:
            p = self.points[-1]
            out["last_point"] = {"winner": "you" if p["winner"] == side else "opponent", "rule": p["rule"],
                                 "why": p["why"]}
        return out

    def cameras(self, seat, query=None):
        W = self.W
        return [head_camera(W.model, W.data, i, f"head{n + 1}") for n, i in enumerate(self.robots_of(seat))]

    def render_state(self):
        d, W = self.W.data, self.W
        ball = [float(x) for x in W.ball.p]
        shadows = [scenery.shadow_at(d.xpos[W.pelvis[i]], 0.45) if i < self.n else [0.0, 0.0, -5.0]
                   for i in range(4)]                        # (a robot not on the field: its disc under the sand)
        shadows.append(scenery.shadow_at(ball) if ball[2] > 0 else [0.0, 0.0, -5.0])
        pos = [list(p) for p in WIND_POLES] + [ball] + shadows
        quat = [windmod.sock_quat(W.wind)] * 2 + [[1.0, 0.0, 0.0, 0.0]] * (1 + len(shadows))
        return {"qpos": [float(x) for x in d.qpos], "mocap_pos": pos, "mocap_quat": quat}

    def unit(self) -> int:
        """The rally under way (an act begun in an earlier one is dropped): one per point."""
        return len(self.points)

    def final_fields(self):
        """The sport's fields, and each robot's self-collision record (bodies/selfcollision.py Monitor: recorded
        only)."""
        return {"points": self.points, "order": self.order[:2],
                "wind": [round(float(x), 3) for x in self.W.wind[:2]],
                "self_collision": {RB.prefix(i).rstrip("_"): a.rig.selfcol.summary() for i, a in enumerate(self.W.arbs)},
                "power": self.power_record(),
                **({"walker_usage": self.walker_usage()} if self.W.open else {}),
                "falls": {s: sum(1 for _, i in self.fall_log if self.team[i] == s) for s in self.order[:2]},
                "fall_log": [[t, self.team[i], str(sum(1 for j in range(i) if self.team[j] == self.team[i]) + 1)]
                             for t, i in self.fall_log],
                **({"level": int(self.cfg.level or 1)} if self.single else {}),
                **({"scripted_timing": self.scripted.timing_report()} if self.scripted else {})}

    def power_record(self) -> dict:
        """The power audit (world.PowerMeter; recorded only, not enforced; baseball's final.json power): the limits,
        per side (the scripted pair's too) and robot (its entity) the peak 10 ms and 1 s means of its positive
        mechanical power with their game times and the steps / windows above the limits, and the robots over one."""
        out = {"cap_w": {"peak": WD.POWER_PEAK_W, "sustained": WD.POWER_SUSTAINED_W, "window_s": WD.POWER_WINDOW_S},
               "sides": {}, "over": []}
        for i in range(self.n):
            side = self.team[i]
            ent = str(sum(1 for j in range(i) if self.team[j] == side) + 1)
            rec = out["sides"].setdefault(side, {})[ent] = self.W.power.record(i)
            if rec["over_peak"] or rec["over_sustained"]:
                out["over"].append({"side": side, "entity": ent, "peak_w": rec["peak_w"],
                                    "sustained_w": rec["sustained_w"]})
        return out

    def walker_usage(self) -> dict:
        """Open robot control (S3, recorded only, not scored): per side and robot (its entity), whether the player used
        the walking policy for its legs (bodies/control/opencontrol.py walker_usage: steps, the legs' steps per owner,
        walker_share, used, switches)."""
        out: dict = {}
        for side in self.order[:2]:
            if side == "scripted":
                continue
            mine = [i for i in range(self.n) if self.team[i] == side]
            out[side] = {str(n + 1): self.W.walker_usage(i) for n, i in enumerate(mine)}
        return out

    def broadcast_frame(self):
        """The spectator frame (core.spectator): the robots' poses (qpos) with the time, the ball and the score."""
        return {"q": [round(float(x), 5) for x in self.W.data.qpos], "t": round(float(self.W.data.time), 3),
                "ball": [round(float(x), 3) for x in self.W.ball.p], "score": dict(self.score)}

    # ------------------------------------------------------------------ actions
    def schema(self, seat):
        return low_schema(self.entities(seat), open_control=self.open, walker=PLAYER_WALKER)

    def apply(self, seat, cmd):
        self._mut += 1
        if self.feed is not None and self.seat_mode:         # (the platform seat's copy applies it too)
            import scripted
            self.feed.append((self.k, "cmd", seat, scripted.plain(cmd)))
        if seat == "scripted" and self.pp:                   # the practice player's act body, checked as a seat's
            try:
                cmd = parse_action(PlanLayer(), "scripted", cmd, self, {})
            except Refused as e:
                return {"refused": str(e)}
            why = self.W.command(self.robot("scripted", cmd["entity"]), cmd)
            return {"refused": why} if why else {"effect_step": self.k}
        if seat == "scripted":                               # a platform row: the scripted pair's commands
            return self.platform_apply(cmd) if self.seat_mode else self.scripted.install(cmd)
        i = self.robot(seat, cmd["entity"])
        why = self.W.command(i, cmd)
        return {"refused": why} if why else {"effect_step": self.k}


@functools.cache
def planner_body():
    """plan.Body of the robot: plan.py is the platform's planner (private: never in a seat or its practice sandbox),
    imported only when the high level or the scripted pair plans."""
    import plan as P
    return P.Body(ROBOT)


def head_camera(m, d, i, name):
    """Robot i's head camera (the real G1's D435i colour camera, robot.d435i) where it is now."""
    c = m.camera(f"{RB.prefix(i)}{RB.CAMERA}").id
    pos, Rc = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    return {"name": name, "pos": [float(x) for x in pos], "lookat": [float(x) for x in pos - Rc[:, 2]],
            "up": [float(x) for x in Rc[:, 1]], "fovy_deg": float(m.cam_fovy[c]), **HEAD, "mount": head_mount(m, c, i)}


def head_mount(m, c, i) -> dict:
    """SPECLEAK (11-02, core 0.5.15): where robot i's head camera sits on its body, the only pose /spec gives of it
    (the core drops the world pose of a camera with a `mount`; the reference reads its own robot's state and /spec
    head_camera, never a camera's world pose)."""
    body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.cam_bodyid[c])) or ""
    pre = RB.prefix(i)
    return {"body": body[len(pre):] if body.startswith(pre) else body,
            "position_m": [round(float(x), 5) for x in m.cam_pos[c]],
            "quat_wxyz": [round(float(x), 6) for x in m.cam_quat[c]],
            "convention": "MuJoCo camera in the body's frame: looks along its -z, image up = its +y"}


# ------------------------------------------------------------------------------------------------ action layers
GROUPS = RB.layout(RB.B)[1]                                  # the arbiter's joint groups: legs, waist, arms


K0_DOC = ("optional: the control step it takes over at (row 0 of its rows); until then the robot goes on with the "
          "commands before it; a step past: at once, its rows of steps past skipped")


JOINTS_DOC = ("open robot control (bodies/control/opencontrol.py OpenArbiter.command, passed unchanged): q = joint "
              "targets in /spec robot joints order, all 29 (the legs become yours) or the 17 of the waist and arms "
              "(the legs keep their owner), one row or up to 300 rows (one per 10 ms control step from the next; the "
              "last row stays the target); walk = the walking service's command [vx, vy, wz] (the legs to the "
              "walker from the next step; with 29 targets their leg values are ignored); qd = optional velocity "
              "targets (q's shape or one row); kp / kd = optional PD gains, one number or one per joint of q, any "
              ">= 0 (above /spec open_control pd kp_max / kd_max, the simulator's stability bound: clipped to it and "
              "reported; without them /spec open_control pd kp / kd, Unitree's walking deployment's); tau = optional feed-forward torques (q's shape or one row; with the PD torque saturated by "
              "the motors' torque-speed curves and efforts). Targets are saturated at the joint ranges and speed "
              "limits, not refused; no gravity compensation on the joints you command (send it as tau)")


JOINTS_DOC_NO_WALKER = (
    "open robot control (bodies/control/opencontrol.py OpenArbiter.command, passed unchanged): q = joint targets in "
    "/spec robot joints order, all 29 (the legs too) or the 17 of the waist and arms (the legs keep their targets), one "
    "row or up to 300 rows (one per 10 ms control step from the next; the last row stays the target); qd = optional "
    "velocity targets (q's shape or one row); kp / kd = optional PD gains, one number or one per joint of q, any >= 0 "
    "(above /spec open_control pd kp_max / kd_max, the simulator's stability bound: clipped to it and reported; "
    "without them /spec open_control pd kp / kd, Unitree's walking deployment's); tau = optional feed-forward torques "
    "(q's shape or one row; with the PD torque saturated by the motors' torque-speed curves and efforts). Targets are "
    "saturated at the joint ranges and speed limits, not refused; no gravity compensation on the joints you command "
    "(send it as tau). No walking policy is given: the legs are yours from every placement (held where they stand at "
    "the platform gains until you command them; on those gains alone a robot falls within about 1.3 s)")


def low_schema(entities, open_control: bool = False, walker: bool = True):
    """The low level: the robot library's arbiter commands for one robot (bodies/control/arbiter.py); with
    open_control also joints (OpenArbiter.command). No toss: the server's arm tosses the ball off its palm. walker
    False (no walking policy given, PLAYER_WALKER): no walk, no walk_plan, no joints walk. No release (the user's
    decision of 2026-11-03: a group is the player's until another command takes it)."""
    ents = list(entities)
    ent = {"type": "enum", "values": ents, "default": ents[0], "doc": "which of your robots"}
    rows = {"type": "rows", "max_rows": RB.B.decl["lowlevel"]["max_rows"]}
    joints = {"joints": {"entity": ent, "q": {"type": "vector or rows", "unit": "rad", "doc": JOINTS_DOC},
                         "walk": {"type": "vector", "len": 3, "unit": "[m/s, m/s, rad/s]",
                                  "doc": "the walking service's command (the legs to the walker)"},
                         "qd": {"type": "vector or rows", "unit": "rad/s", "doc": "optional velocity targets"},
                         "kp": {"type": "number or list", "doc": "optional PD gains, any >= 0 (/spec open_control pd)"},
                         "kd": {"type": "number or list", "doc": "optional PD gains, any >= 0 (/spec open_control pd)"},
                         "tau": {"type": "vector or rows", "unit": "N m", "doc": "optional feed-forward torques"}}}
    if not walker:
        joints["joints"].pop("walk")
        joints["joints"]["q"] = {**joints["joints"]["q"], "doc": JOINTS_DOC_NO_WALKER}
    out = ({**joints} if open_control else {}) | {"walk": {"entity": ent, "v": {"type": "vector", "len": 3, "unit": "[m/s, m/s, rad/s]",
                                          "doc": "FALCON's velocity command [vx forward, vy left, wz] in the robot's "
                                                 "frame, held until replaced; the legs go (back) to FALCON"}},
            "plan": {"entity": ent, "groups": {"type": "list", "doc": "some of legs, waist, arms, in that order"},
                     "q": {**rows, "unit": "rad", "doc": "one row of joint targets per 10 ms control step from the "
                                                         "next one: the groups' joints side by side"},
                     "qd": {**rows, "unit": "rad/s", "doc": "optional velocity targets"},
                     "tau": {**rows, "unit": "N m", "doc": "optional feed-forward torques"},
                     "kp": {"type": "number or list", "doc": "optional: one gain or one per joint"},
                     "kd": {"type": "number or list", "doc": "optional: one gain or one per joint"},
                     "k0": {"type": "integer", "doc": K0_DOC}},
            "walk_plan": {"entity": ent,
                          "v": {"type": "vector or rows", "unit": "[m/s, m/s, rad/s]",
                                "doc": "a walking command (held), or one per control step (then standing)"},
                          "groups": {"type": "list", "doc": "the plan's groups, as plan's"},
                          "q": {**rows, "unit": "rad"}, "qd": {**rows, "unit": "rad/s"}, "tau": {**rows, "unit": "N m"},
                          "kp": {"type": "number or list"}, "kd": {"type": "number or list"},
                          "k0": {"type": "integer", "doc": K0_DOC}}}
    if not walker:
        del out["walk"], out["walk_plan"]
    return out


def numbers(v, what, rows=False):
    """v as finite floats (a list of rows of equal length with rows=True), or Refused."""
    try:
        a = np.asarray(v, float)
    except (TypeError, ValueError):
        raise Refused(f"{what} must be numbers") from None
    if (rows and a.ndim != 2) or not np.isfinite(a).all():
        raise Refused(f"{what} must be {'rows of ' if rows else ''}finite numbers")
    return a.tolist()


class PlanLayer(LowLayer):
    """The low level: the arbiter's commands (their content is checked by the arbiter when applied: a refused one is
    answered with the reason and changes nothing)."""

    def __init__(self):
        super().__init__(None)

    def parse(self, seat, body, match, ctx):
        if not isinstance(body, dict):
            raise Refused("the action must be a JSON object")
        kinds = match.schema(seat)
        kind = body.get("type")
        if kind not in kinds:
            raise Refused(f"type must be one of {sorted(kinds)}" + (": " + WD.WALKERLESS if kind in (
                "walk", "walk_plan") else ""))
        if kind == "joints" and "walk" in body and "walk" not in kinds["joints"]:
            raise Refused(WD.WALKERLESS)
        if kind == "joints" and "joints" in kinds:           # open control: to the arbiter as it is (its checks)
            fields = ("q", "walk", "qd", "tau", "kp", "kd")
            out = check_command({"joints": {"entity": kinds["joints"]["entity"]}},
                                {k: v for k, v in body.items() if k not in fields})
            for k in fields:
                if k in body:
                    out[k] = numbers(body[k], k)
            if "q" not in out and "walk" not in out:
                raise Refused("joints needs q, walk or both")
            return out
        if kind == "walk":
            out = check_command({"walk": {"entity": kinds["walk"]["entity"]}},
                                {k: v for k, v in body.items() if k != "v"})
            v = numbers(body.get("v"), "v")
            if len(v) != 3:
                raise Refused("v must be [vx, vy, wz]")
            return {**out, "v": v}
        if kind in ("plan", "walk_plan"):
            if any(k in body for k in ("goal", "face", "hold_face")):    # the world's navigation is the high level's
                raise Refused("no goal at the low level: your program walks the robot (walk, or walk_plan v)")
            fields = ("groups", "q", "qd", "tau", "kp", "kd", "k0", "v")
            out = check_command({kind: {"entity": kinds[kind]["entity"]}},
                                {k: v for k, v in body.items() if k not in fields})
            if kind == "plan" and "v" in body:
                raise Refused("plan takes groups, q, qd, tau, kp, kd (a walk too: walk_plan)")
            if "v" in body:
                v = numbers(body["v"], "v")
                if np.shape(v)[-1:] != (3,) or np.ndim(v) not in (1, 2) or len(v) > MAX_ROWS:
                    raise Refused(f"v must be [vx, vy, wz] or up to {MAX_ROWS} rows of them")
                out["v"] = v
            if kind == "plan" or "q" in body:
                groups = body.get("groups")
                if not isinstance(groups, list) or not groups or any(g not in GROUPS for g in groups):
                    raise Refused(f"groups must be a list of some of {list(GROUPS)}")
                out["groups"] = groups
                for k in ("q", "qd", "tau"):
                    if k in body or k == "q":
                        out[k] = numbers(body.get(k), k, rows=True)
                for k in ("kp", "kd"):
                    if k in body:
                        out[k] = numbers(body[k], k)
            elif any(k in body for k in ("groups", "qd", "tau", "kp", "kd")):
                raise Refused("a plan needs q")
            if "k0" in body:
                k0 = body["k0"]
                if isinstance(k0, bool) or not isinstance(k0, (int, float)) or k0 != int(k0) or k0 < 0:
                    raise Refused("k0 must be a control step (an integer)")
                out["k0"] = int(k0)
            return out
        raise Refused(f"type must be one of {sorted(kinds)}")


class HighLayer(LowLayer):
    """The high level: intents per robot channel (walk, arms), lowered to walk_plan commands (plan.py, imported here
    only: the low level never needs it)."""
    level = "high"

    def __init__(self):
        super().__init__(None)

    def schema(self, match, seat):
        ents = list(match.entities(seat))
        ent = {"type": "enum", "values": ents, "default": ents[0], "doc": "which of your robots"}
        return {"move": {"entity": ent, "x": {**NUM, "min": -AREA[0], "max": AREA[0], "unit": "m"},
                         "y": {**NUM, "min": -AREA[1], "max": AREA[1], "unit": "m"},
                         "yaw": {**NUM, "min": -math.pi, "max": math.pi, "unit": "rad", "doc": "the facing at the end"}},
                "hit": {"entity": ent, **HIT.request_schema()["hit"]},           # the skill (skill_api.py)
                "toss": {"entity": ent, "height": {**NUM, "min": TOSS_H[0], "max": TOSS_H[1], "unit": "m",
                                                    "doc": TOSS_DOC},
                         **{k: {**NUM, "min": -TOSS_D, "max": TOSS_D, "default": 0.0, "unit": "m",
                                "doc": TOSS_DXY.format(way)} for k, way in (("dx", "forward"), ("dy", "left"))}}}

    def parse(self, seat, body, match, ctx):
        return check_command(self.schema(match, seat), body)

    def snapshot(self, seat, cmd, match, ordinal):
        """A hit's job for prepare (off the world lock): the world as it is now, copied."""
        if cmd.get("type") != "hit":
            return None
        import plan as P
        i = match.robot(seat, cmd["entity"])
        walk = P.walk_of(P.channels(match.channels, match.W, i), match.k)
        return {"k": match.k, "i": i, "cmd": cmd, "world": match.W.copy(), "body": match.body, "walk": walk}

    def prepare(self, job):
        """A hit's swing, planned and previewed on the copied world (plan.swing)."""
        import plan as P
        return dict(P.swing(job["body"], job["world"], job["i"], job["cmd"], job["walk"]), k=job["k"])

    def lower(self, seat, cmd, prepared, match):
        """The intent as the low-level command it lowers to (plan.lower_intent: walk_plan; a hit's swing prepared off
        the lock, its rows from this step on); one the robot cannot do lowers to an empty walk_plan (nothing changes)
        and says why."""
        i = match.robot(seat, cmd["entity"])
        import plan as P
        low, why = P.lower_intent(P.channels(match.channels, match.W, i), match, i, cmd, prepared)
        info = {"not_done": why, **hit_hint(match, i, cmd, why)} if why else {}
        return {"type": "walk_plan", "entity": cmd["entity"], **(low or {})}, info


STROKES_DOC = ("the platform's strokes (plan.py, strokes.py): a hit of one palm faster than swing_max_m_s is made as a "
               "stroke of its library when the hit (the palm's centre, normal and speed along it, the robot's frame as it "
               "stands at the contact) is within the hit's tolerances of one of its contacts (else not done, with where "
               "to stand and face: stand_at, face); a hit slower than block_speed_m_s by one palm (not holding the ball) "
               "is a block: the arm straight along n, the wrist's yaw on its stop (an effective mass of 5-12 kg: the ball "
               "rebounds), the palm's centre where that arm puts it (else stand_at); other hits the IK swing. Some of "
               "the library's contacts of the right arm (the left arm's: y and the y components negated), each row "
               "[stroke, control step after the stroke's start, the palm face's point (m: x forward, y left of the "
               "pelvis, z up from the ground, the robot's frame at the stroke's start), the face's normal, its velocity "
               "(m/s), the effective mass there (kg)] (the palm's centre: the point less 0.026 m along the normal), "
               "from the arm at rest: its windup about windup_s, its hold at least hold_s, then the stroke (in_s at least "
               "0.2 s + windup_s + hold_s + its step / 100 s). A server tosses with its left palm (dx, dy as needed) and "
               "strokes with its right")


@functools.cache
def strokes_spec() -> dict:
    """/spec strokes (the high level): the platform's stroke library in brief (plan.spec_strokes)."""
    import plan as P
    return {"text": STROKES_DOC, "swing_max_m_s": P.SWING_MAX, "block_speed_m_s": P.BLOCK_SPEED,
            "windup_s": P.library().n_windup / P.RATE, "hold_s": P.HOLD_MIN / P.RATE, **P.spec_strokes()}


def hit_hint(match, i, cmd, why: str) -> dict:
    """What would let robot i make a hit it cannot (its body's facts): too soon -> the least in_s; out of reach ->
    where to stand for it (stand_at: tactics.stance for a swing, where a block's straight arm puts the palm at p, where
    and facing which way (face) a stroke of the library meets it), about how long the walk there takes (walk_s:
    forward at the walking speed, sideways at vy_gain of it, plus the walking policy's lag) and, for a swing, the
    nearest point the palm reaches from where the trunk will be (/spec robot reach); into the body or too fast -> what
    to change."""
    if cmd["type"] != "hit":
        return {}
    import plan as P
    from tactics import stance
    kind = P.style(match.W, i, cmd)
    st, w = match.W.robot_state(i), match.robot_spec["walking"]
    if why == "too soon":
        return {"least_in_s": round(P.least_in_s(match.body, st["arm_targets"], cmd["arm"], kind), 2)}
    p, n = np.asarray(cmd["p"], float), np.asarray(cmd["n"], float) / np.linalg.norm(cmd["n"])
    walk = P.walk_of(P.channels(match.channels, match.W, i), match.k)

    def walk_s(xy):                                                      # about how long the walk there takes
        d = P.rot_z(-st["yaw"])[:2, :2] @ (np.asarray(xy, float) - [st["x"], st["y"]])     # the robot's frame
        return round(float(max(abs(d[0]) / w["vx_max_m_s"], abs(d[1]) / (w["vy_max_m_s"] * w["vy_gain"])) + P.LAG[0]), 1)
    if kind == "stroke":
        got = P.stroke_stance(match.body, cmd["arm"], p, n, cmd["speed"]) if why.startswith("no stroke") else None
        return {} if got is None else {"stand_at": [round(got[0], 2), round(got[1], 2)], "face": round(got[2], 3),
                                       "walk_s": walk_s(got[:2])}
    if kind == "block":
        tp = P.block(match.body, st, st["arm_targets"], cmd["in_s"] - P.LEAD / P.RATE, cmd["arm"], p, n, walk)[2]
        if tp is None or not why.startswith("the palm cannot be there"):
            return {}
        xy = np.array([st["x"], st["y"]]) + tp[:2] - P.trunk_at(st, cmd["in_s"] - P.LEAD / P.RATE, walk,
                                                                 w["vy_gain"])[:2]
        return {"stand_at": [round(float(x), 2) for x in xy], "walk_s": walk_s(xy)}
    if not why.startswith("the palm cannot be there"):
        return {"try": "the other arm, or a contact farther from the trunk"} if "body" in why else {}
    facing = (math.cos(st["yaw"]), math.sin(st["yaw"]))
    stand, _ = stance(p, n, facing, cmd["arm"], p[2] > 1.1, w["stand_trunk_m"])
    root = P.trunk_at(st, cmd["in_s"], walk, w["vy_gain"])
    tp, tR = P.torso_frame(st, root)
    q = tR.T @ (p - tp)                                                  # the trunk's frame at the contact
    bands = match.robot_spec["reach"]
    band = min(bands, key=lambda b: abs(q[2] - sum(b["z"]) / 2))
    ys = {"left": band["y"], "right": [-band["y"][1], -band["y"][0]],
          "both": [max(band["y"][0], -band["y"][1]), min(band["y"][1], -band["y"][0])]}[cmd["arm"]]
    near = np.clip(q, [band["x"][0], ys[0], band["z"][0]], [band["x"][1], ys[1], band["z"][1]])
    return {"stand_at": [round(float(x), 2) for x in stand], "walk_s": walk_s(stand),
            "nearest_p": [round(float(x), 3) for x in tp + tR @ near]}


class VolleySport:
    name, protocol, revision, source_dirs, workers = "beachvolleyball", "realtime", REVISION, [HERE], ("render",)

    def build(self, cfg):
        drill = os.environ.get("RCB_DRILL")               # a training-ground drill (drill.py), never a match
        if drill:
            import drill as D
            return D.make(drill, cfg, Volley)
        m = Volley(cfg)
        pp_truth(m)
        return m

    def action_layer(self, level):
        return HighLayer() if level == "high" else PlanLayer()

    def platform_program(self, side, cfg):
        """core 0.5.6: the scripted pair's program (scripted.Seat), built in the platform seat's process; at a retest-only
        level the practice player (PPProgram)."""
        if cfg.level is not None and int(cfg.level) in RETEST_LEVELS:
            return PPProgram(self, cfg)
        import scripted
        return scripted.Seat(self, cfg)   # fw-v1: the dormant skill-in-the-loop wiring removed

    def scene(self, cfg):
        from renderers.base import Scene
        xml, assets = scene_assets(scene_xml(S, WIND_POLES, n=robots_on_field(cfg)))   # [observation.camera_lod]
        return Scene(xml=xml, assets=assets)

    def spec(self, cfg, seat, match):
        """/spec: the cameras, the robot, the windsocks; the skill API's contract at both levels; at the low level also
        the open control's numbers, the toolkit, and the deliverable of the optional diagnostic (sport.toml [modes.low]:
        a hit of your own, evaluated after the match, not scored)."""
        from renderers.base import CameraDef
        cams = match.cameras(seat)
        lo = DECL["modes"]["low"]
        skill = {"skill_contract": HIT.describe(), "strokes": strokes_spec()} if cfg.action_level != "low" else {
            "skill_contract": HIT.describe(lo["deliverable"]),
            "toolkit": {"manifest": lo["toolkit_path"], "practice_requests": lo["cases"]["practice_path"],
                        "tools": lo["tools"], "forbidden": lo["forbidden"]}}
        if cfg.action_level == "low" and getattr(match, "open", False):    # open robot control: the interface's numbers
            arb = match.W.arbs[match.robots_of(seat)[0]]
            skill["open_control"] = {
                **arb.spec(), "action": "joints: " + JOINTS_DOC,
                "observation": "observation robots[E] also has targets (the 29 in force), owners (legs / waist / arms: "
                               "walk = the walker, plan = yours, hold = the body holds them), walker (name, active: it has "
                               "the legs, targets: its latest 12 leg targets, computed in the shadow while you have the "
                               "legs) and saturated (the joints whose targets were saturated this step)",
                "walker_usage": "whether you used the walking policy for the legs is recorded per robot (the match "
                                "record, final.json walker_usage); it is not scored",
                "skills": "none: no hit, no kick (a kick is refused), no walking to a goal",
                "walker_service": "optional: FALCON on the legs only (walker above), by walk, walk_plan v or joints "
                                  "walk; its command clipped to the G1's joystick range (walker command_max, "
                                  "command_accel); its use recorded (walker_usage), not scored"}
            if not PLAYER_WALKER:                            # v0.1 1.6: no walking policy given
                skill["open_control"].update(
                    action="joints: " + JOINTS_DOC_NO_WALKER,
                    observation="observation robots[E] also has targets (the 29 in force), owners (legs / waist / "
                                "arms: plan = yours, hold = the body holds them) and saturated (the joints whose "
                                "targets were saturated this step)",
                    walker_service="none: no walking policy is given ([seat.low] policies = []); walk, walk_plan "
                                   "and joints walk are refused")
                skill["open_control"].pop("walker_usage", None)
                skill["open_control"].pop("walker", None)
        pinhole = lambda c: dict(c, **CameraDef.from_dict(c).intrinsics())          # noqa: E731
        from core.service import CAMERA_POSE                        # no world pose of a head camera (core 0.5.15)
        return {**skill, "cameras": [{k: v for k, v in pinhole(c).items() if k not in CAMERA_POSE} for c in cams],
                "head_camera": {**match.robot_spec["head_camera"], **HEAD,
                                "looks": "the real G1's head camera (the D435i's colour camera where Unitree's URDF "
                                         "puts it, tilted 30 deg up) fixed on the trunk: pos, forward and up in the "
                                         "trunk's frame (torso_link: x forward, z up), so it turns with the waist and "
                                         "rolls and pitches with the trunk"},
                "windsocks": WIND_POLES, "robot": match.robot_spec, "walker": S["walker"], "walking": S["walking"],
                "walking_note": "walker, walking and robot.walking are the high level's FALCON; at the low level no "
                                "walking policy is given and only the joint ranges, joint speeds and motor curves "
                                "limit your robots",
                "server": SERVER_DOC}

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "random": bp.Random, "open_reference": bp.OpenReference}

    # ------------------------------------------------------------------ the development world (D1, core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene=None, first=None):
        """The practice world's config: world seed PRACTICE_SEED0 + seed, the task's action level (the same robots,
        arbiters and walker as your match's), never an official opponent (decided 10-21):
          none             the match format: your side A alone with the ball launcher (the other side's robots off
                           the field, not built: robots_on_field)
          practice_player  the duel's world: you on your side (a single seat: A), the practice player (sport.toml
                           [devworld.practice_player], core/practice_player.py: a player program of its own in its own
                           container) on the other, at the low level as a duel's other seat (open robot control on
                           both sides); `first`: you | opponent
          self             format duel only: the duel's world, both sides yours; `first`: A | B"""
        from core.sport import MatchConfig
        if opponent not in PRACTICE_OPPONENTS:
            raise Refused(f"opponent must be one of {list(PRACTICE_OPPONENTS)}")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < PRACTICE_SEED0:
            raise Refused(f"seed must be an integer in [0, {PRACTICE_SEED0})")
        if cfg.format not in ("match", "duel"):
            raise Refused("practice worlds are for the single and duel formats")
        params = {k: v for k, v in (cfg.params or {}).items() if k != "practice"}
        me = seat if cfg.format == "duel" and seat in ("A", "B") else "A"
        other = "B" if me == "A" else "A"
        if opponent == "none":
            if first not in (None, "you"):
                raise Refused("first: the ball launcher always plays to you (opponent none)")
            seats, side0, prac = ("A",), "A", {"opponent": "none"}
        elif opponent in PRACTICE_PLAYERS:
            side0 = {None: me, "you": me, "opponent": other}.get(first)
            if side0 is None:
                raise Refused(f"first must be you or opponent (opponent {opponent})")
            seats, prac = ("A", "B"), {"opponent": opponent, "seat": me, "practice_player": other}
        else:
            if cfg.format != "duel":
                raise Refused("opponent self: format duel only (both sides yours)")
            side0 = first or "A"
            if side0 not in ("A", "B"):
                raise Refused("first must be A or B (opponent self)")
            seats, prac = ("A", "B"), {"opponent": "self"}
        return MatchConfig(sport=cfg.sport, format="match" if len(seats) == 1 else "duel", seats=seats,
                           seed=PRACTICE_SEED0 + seed, first=side0, slowdown=cfg.slowdown, level=None,
                           action_level=cfg.action_level, play=cfg.play, params={**params, "practice": prac},
                           renderer=cfg.renderer)

    def practice_seats(self, cfg_practice, seat):
        pr = (cfg_practice.params or {}).get("practice") or {}
        if pr.get("opponent") in PRACTICE_PLAYERS:
            return (pr.get("seat"),)
        return {"self": ("A", "B")}.get(pr.get("opponent"), ("A",))

    def practice_set(self, match, seat, body):
        """/set (opponent "none" only): the launcher. {"launch": {"p": [x, y, z], "v": [vx, vy, vz]}}: a ball in flight
        from p (the opponents' side of the net) at v, the opposing side's ball just played over: a new rally (D1: the
        reply has no world quantities). No serve: drawing a legal service takes the flight model's launch solver
        (tactics.py), a player's helper that is not public (the practice service runs the public files only)."""
        if not getattr(match, "no_opponent", False):
            raise Refused('/set launches balls in a practice world without an opponent (opponent "none")')
        extra = sorted(set(body) - {"id", "launch"})
        if extra:
            raise Refused(f"unknown fields {extra}: /set takes launch {{p, v}}")
        L = body.get("launch")
        if not isinstance(L, dict) or set(L) != {"p", "v"}:
            raise Refused("launch is {p: [x, y, z], v: [vx, vy, vz]}")
        p, v = (np.asarray(numbers(L[k], k), float) for k in ("p", "v"))
        if p.shape != (3,) or v.shape != (3,):
            raise Refused("p and v have 3 numbers each")
        lo, hi = np.array(LAUNCH_BOX[0]), np.array(LAUNCH_BOX[1])
        if (p < lo).any() or (p > hi).any() or p[0] * match.half[match.order[0]] > -0.2:
            raise Refused(f"p must be on the opponents' side of the net (at least 0.2 m), within {LAUNCH_BOX}")
        if np.linalg.norm(v) > LAUNCH_SPEED:
            raise Refused(f"the launch speed is at most {LAUNCH_SPEED} m/s")
        if match.over:
            raise Refused("the practice world is over")
        if match.waiting:
            match.resume()
        match.launch(p, v)
        return {"ok": True, "launched": match.launches}

    def practice_scene(self, match, seat, scene):
        """/new scene: {"robots": {"1": [x, y, yaw], "2": [...]}}: your robots placed standing there (on your half, at
        least 0.3 m off the net, within the boards: AREA) before play; the next rally places them as a match
        does."""
        if not scene:
            return
        if set(scene) - {"robots"} or not isinstance(scene.get("robots"), dict):
            raise Refused('scene is {"robots": {"1": [x, y, yaw], ...}}')
        mine, h = match.robots_of(seat), match.half[match.cfg.side_of(seat)]
        for e, xyz in scene["robots"].items():
            if e not in match.entities(seat):
                raise Refused(f"no robot {e!r} of yours")
            x, y, yaw = numbers(xyz, f"robot {e}")
            if x * h < 0.3 or abs(x) > AREA[0] or abs(y) > AREA[1]:
                raise Refused(f"a robot stands on your half, at least 0.3 m off the net, |x| <= {AREA[0]}, "
                              f"|y| <= {AREA[1]}")
            match.W.place(mine[int(e) - 1], x, y, yaw, SERVER_ARMS if mine[int(e) - 1] == match.server else None)
        mujoco.mj_forward(match.W.model, match.W.data)
        match._mut += 1


_PP: dict = {}                                               # (pp_view: the whitelist, once)


class PPProgram:
    """A retest-only level's platform seat program (RETEST_LEVELS; sport.toml [devworld.practice_player]
    platform_levels; framework/growth's strongest tier): the practice player (practice_player/strong.py Strong, its
    default mode; in the simulator directory only when the levels are declared: tools/sportlib.py) plays the other
    side as it plays its seat in a practice world with opponent practice_player: its /spec that world's (seat B), its
    view Volley.pp_view (its side's state and true ball and wind), its act a view (joint-layer commands: one robot's,
    or a batch {"acts": [...]} of both), checked as a seat's acts (Volley.apply). In real time a view that waited more than one control
    step for it (its program still on an earlier one) is skipped: as in a practice world it decides on the newest
    state when nothing of its is in flight. Without a wall clock (core/local.py) it answers every view."""

    def __init__(self, sport, cfg):
        import sys
        from core import local
        from core.sport import MatchConfig
        d = os.path.join(HERE, "practice_player")
        if not os.path.isfile(os.path.join(d, "strong.py")):
            raise ValueError(f"opponent level {cfg.level} needs the practice player in the simulator directory")
        if d not in sys.path:
            sys.path.insert(0, d)
        import strong                                    # noqa: PLC0415  (private: [package] private_official)
        duel = MatchConfig(sport=cfg.sport, format="duel", seats=("A", "B"), seed=int(cfg.seed), first="A",
                           action_level=cfg.action_level, level=None)
        pcfg = sport.practice_config(duel, "A", "practice_player", 0)
        self.player = strong.Strong(local.seat_spec(sport, pcfg, "B", plugin=os.path.join(HERE, "plugin.py")), "B",
                                    int(cfg.seed))
        self.stale_s = DT * float(cfg.slowdown) if getattr(cfg, "slowdown", None) is not None else None
        self.skipped = 0

    def decide(self, job) -> dict:
        obs = job["obs"]
        if self.stale_s is not None and time.monotonic() - float(obs["wall"]) > self.stale_s:
            self.skipped += 1
            return {"commands": []}
        body = self.player.act(obs["view"])
        return {"commands": body["acts"] if isinstance(body, dict) and "acts" in body else [body] if body else []}


def practice_truth_of(m, seat) -> dict:
    """The practice player's ground truth of its side (C3.3): the ball's position (m), velocity (m/s) and holder (None
    in flight, else "you" or "opponent": seat's side or not), the wind (m/s; x, y), in the world's frame as the robots'
    states."""
    W, held = m.W, m.W.ball.held
    if held is not None:
        held = "you" if held in m.robots_of(seat) else "opponent"
    return {"ball": {"pos": [round(float(x), 4) for x in W.ball.p], "vel": [round(float(x), 4) for x in W.ball.v],
                     "held": held},
            "wind": [round(float(x), 4) for x in W.wind[:2]]}


def pp_truth(m) -> None:
    """sport.toml [devworld.practice_player] truth_state: in a practice world with opponent practice_player, the
    practice player's seat (never the practising seat; never in a match) also observes its side's ground truth
    (practice_truth_of) on each of its robots' states: robots.<n>.practice_truth (inside a whitelisted field), and
    draws no camera images (it does not use them: no rendering cost). Its variants (camera_partner) see as before."""
    pr =(m.cfg.params or {}).get("practice") or {}
    if not PP_TRUTH or pr.get("opponent") != "practice_player" or not pr.get("practice_player"):
        return
    with_truth(m, pr["practice_player"])


def with_truth(m, seat) -> None:
    """m.observation wrapped: seat's robots carry practice_truth (the practice world above; the practice player's
    strength screening, screen/pp_strength.py, on its side of a match world)."""
    observation, cameras = m.observation, m.cameras

    def observed(s):
        out = observation(s)
        if s == seat:
            t = practice_truth_of(m, seat)
            out["robots"] = {e: dict(r, practice_truth=t) for e, r in out["robots"].items()}
        return out
    m.observation = observed
    m.cameras = lambda s, query=None: [] if s == seat else cameras(s, query)


LAUNCH_BOX = ((-AREA[0], -AREA[1], 0.1), (AREA[0], AREA[1], 6.0))   # m: where the practice launcher may put a ball
LAUNCH_SPEED = 25.0                                          # m/s


SPORT = VolleySport()

