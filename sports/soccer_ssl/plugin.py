"""soccer_ssl: wheeled robot soccer after the RoboCup Small Size League (docs/ARCHITECTURE.md §2): Division A 11 v 11
(the configuration since soccer_ssl-2; sim/division.py, use_division()). The seven preview formats (overhead camera
images, Division B 5 v 5, the team format, the onboard cameras) are archived on archive/soccer_ssl-preview-formats.

Twenty-two SSL robots after TIGERs Mannheim's v2020 (bodies/ssl_robot: omnidirectional base, kicker, chip
kicker, dribbler) and an orange golf ball on the 12 x 9 m field, two halves of 300 s of playing time, the
automatic referee of sim/referee.py (Division A: the robots place the ball). The formats on one world (sim/world.py):
  match    one seat (A, a coach) commands the blue team against the scripted yellow team (official levels 1-3,
           L1 < L2 < L3); the scripted team uses the same skills through the same checks (skill_api.py)
  duel     seat A commands blue, seat B yellow (one program per team, as in real SSL)

The four groups of contract ②:
  world        SSLMatch.step(): the scripted team's commands (match format), then World.step() (one 10 ms control
               step = 10 physics steps of 1 ms); state_digest(): qpos, qvel, time, step and the referee's score
  actions      the skill API (skill_api.py, its single source): move / kick / dribble per robot (entity = robot
               number), the robot handler's substitute, and batch (several robots' commands at one boundary); every
               command is carried out at the control-step boundary where the core applies it (World.execute) and the
               reply carries its immediate status (the Athlete track); the low level (the Engineer track,
               lowlevel_api.py, its single source) is the robots' radio: one RobotControl message of the SSL
               simulation protocol per act (each robot's local velocity, kick speed and angle, dribbler speed, as
               the league's simulators take it), and the robot handler's substitute; no pose target, the base follows
               the velocity at the real limits and a robot drops its command when it is not renewed within 0.1 s
  referee      phase(): a goal, half time, full time before a shoot-out and every shoot-out kick end a unit (the world
               freezes for the reviews); tiebreaks(): goals -> shoot-out -> coin toss, the referee's own decision
  observation  Division A's main formats (perception vision, soccer_ssl-3): observe_vision(): SSL-Vision's detection
               packets (sim/vision.py), the tracker's frame, the GC's Referee message, the own robots' state, the
               referee in the team frame and the unit's events; no images, no truth (cameras() is empty); the
               renderer draws only the replay video: spectator_scene() (11-05, spectator_view.py) = scene() (sim/
               camera.py's visual settings) with the robots' numbers on their tops and sides, drawn with
               render_state() (the same bodies and joints)
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())
REVISION = DECL["sport"]["revision"]
SPEC = DECL["spec"]
# a match never runs on the stand-in robot (sim/stub_robot.py): without bodies/ssl_robot (sport.toml [body] copies it
# into a task) the world raises (sim/field.py default_body)
os.environ.setdefault("RCB_SSL_BODY", "library")
# Mesa's llvmpipe starts one thread per host CPU in each render worker; two per worker draw the same pixels
os.environ.setdefault("LP_NUM_THREADS", "2")

import numpy as np  # noqa: E402

import lowlevel_api as LL  # noqa: E402
import skill_api as K  # noqa: E402
import spectator_view as SV  # noqa: E402  (the replay video's numbers, spectators only)
from core import parity  # noqa: E402  (core 0.4.7: the platform side under the seat's timing)
from core.rng import stream  # noqa: E402
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, check_command  # noqa: E402
from sim import camera as CAM  # noqa: E402
from sim import division as DIV  # noqa: E402
from sim import vision as VIS  # noqa: E402
from sim import field as F  # noqa: E402
from sim import referee as RF  # noqa: E402  (its timings, read at run time: configure() sets the division's)
from sim import world as W  # noqa: E402
from sim.frames import TEAMS, other, to_team  # noqa: E402

N = K.ROBOTS_PER_TEAM  # robots per team of the division in use (use_division)
TEAM_OF = {"A": "blue", "B": "yellow"}  # side -> world team (blue = team A, attacks +x in the first half)
OPP = "opponent"  # the scripted team's side in the match format
PRACTICE_PLAYER = "practice_player"  # the practice player's opponent name (sport.toml [devworld.practice_player]; the framework's, every sport)
PRACTICE_PLAYERS = (PRACTICE_PLAYER, *(((DECL.get("devworld") or {}).get(PRACTICE_PLAYER) or {}).get("variants") or {}))
VISION_DELAY_STEPS = int(round(float(SPEC["vision"]["latency_s"]) / W.CONTROL_DT))
DEFAULT_LEVEL = int(DECL["formats"]["match"].get("default_level", 2))
LEVELS = tuple(DECL["formats"]["match"]["levels"])
# the own robots' state in the observation (sport.toml [own_state]): "vision" (the release since
# soccer_ssl-12, S14: only what a real SSL team gets, its robots in SSL-Vision's detections and the radio feedback, no
# pose, no velocity) or "exact" (soccer_ssl-11d and before: pose and velocity from the robots' own sensors, exact and
# without delay; an option for experiments). A match option: MatchConfig.params own_state (RO_PARAMS), else
# [own_state] default; it applies to every team of the match (the player seats and the scripted levels alike; TIGERs
# Sumatra always runs its own tracker on the detections)
OWN_STATE = dict(DECL.get("own_state") or {})
OWN_STATE_MODES = ("exact", "vision")


def own_state_mode(cfg) -> str:
    """the match's own-state mode (cfg.params own_state, else sport.toml [own_state] default, else "vision")."""
    v = (getattr(cfg, "params", None) or {}).get("own_state") or OWN_STATE.get("default") or "vision"
    if v not in OWN_STATE_MODES:
        raise ValueError(f"own_state must be one of {list(OWN_STATE_MODES)}, not {v!r}")
    return str(v)


UNIT_ENDS = {"GOAL": "goal", "HALF_TIME": "half_time", "FULL_TIME": "full_time"}   # the reviews (soccer_ssl-2:
# no review after each shoot-out kick; at most GOAL_REVIEWS goals are reviewed: the finite bound, sport.toml
# [termination])
EVENTS_KEEP, EVENTS_SLACK = 2000, 2000  # SSLMatch.step trims World.events to the newest EVENTS_KEEP
GOAL_REVIEWS = int((DECL.get("termination") or {}).get("goal_reviews", 8))
POS_KEYS = ("location", "kick_location", "start", "end")
ROBOT_KEYS = ("robot", "victim", "kicked_by", "kicker")

# ---------------------------------------------------------------------------------------------- the schemas
SINGLE = ("move", "kick", "dribble", "substitute")   # the high level's command types (the low level's: LL.SCHEMA)
CHANNEL = {"move": "base"}                             # a robot's independent channels (one command each per batch)


def _schemas():
    """the act schemas of both levels from their contracts (skill_api.py: high, Athlete; lowlevel_api.py: low,
    Engineer) of the division in use."""
    global SUBST, BATCH, SCHEMA, LOW_SCHEMA
    SUBST = {"to": dict(K.SUBSTITUTE["args"]["to"])}
    BATCH = {"commands": dict(K.BATCH["args"]["commands"])}
    SCHEMA = {**{n: c.request_schema()[n] for n, c in K.CONTRACTS.items()}, "substitute": SUBST, "batch": BATCH}
    # the low level: the robots' radio (RobotControl of the SSL simulation protocol) and the robot handler
    LL.configure()
    LOW_SCHEMA = LL.SCHEMA


def division_of(fmt) -> str:
    """the division a format plays (sport.toml [formats.*] division; Division A unless it says otherwise)."""
    return str((DECL["formats"].get(str(fmt)) or {}).get("division", DIV.DEFAULT)).upper()


def use_division(fmt) -> str:
    """Point the field, the referee, the world, the cameras, the skill contract and the schemas at the division of
    format `fmt` (one match per process; sim/division.py)."""
    global N
    name = division_of(fmt)
    d = DIV.use(name)
    K.configure(d)
    N = K.ROBOTS_PER_TEAM
    _schemas()
    return name


_schemas()


def robots_of(seat: str) -> tuple[int, ...]:
    """The robots a seat commands: a team seat (A, B) all of its team (11 in Division A, 5 in B), a robot seat
    (A0 ... B4) its own."""
    return (int(seat[1:]),) if len(seat) > 1 else tuple(range(N))


def check_act(schema: dict, body, robots: tuple, on_field) -> dict:
    """One act body (single command or batch) -> the clean command, for a player's seat and for the scripted team
    alike (raises Refused: 400 malformed, 409 a robot that is off the field). `robots`: the numbers it commands;
    on_field(number) -> bool."""
    if not isinstance(body, dict):
        raise Refused("the action must be a JSON object")
    if LL.TYPE in schema and LL.is_robot_control(body):   # the low level's radio command (lowlevel_api.parse)
        try:
            return LL.parse(body, robots, on_field)
        except LL.BadCommand as exc:
            raise Refused(str(exc)) from None
    single = [k for k in schema if k != "batch"]           # the level's command types
    if body.get("type") == "batch" and "batch" in schema:
        if set(body) - {"type", "commands"}:
            raise Refused(f"unknown field(s) {sorted(set(body) - {'type', 'commands'})} for batch")
        cmds = body.get("commands")
        bmax = int(schema["batch"]["commands"]["max_items"])
        if not isinstance(cmds, list) or not 1 <= len(cmds) <= bmax:
            raise Refused(f"batch: commands must be a list of 1 to {bmax} commands")
        out, seen = [], set()
        for c in cmds:
            if not isinstance(c, dict) or c.get("type") not in single:
                raise Refused(f"batch: each command is one of {single}")
            if "entity" not in c and len(robots) > 1:
                raise Refused("batch: every command needs its entity (the robot's number)")
            one = check_act(schema, c, robots, on_field)
            key = (one["entity"], CHANNEL.get(one["type"], one["type"]))
            if key in seen:
                raise Refused(f"batch: robot {one['entity']} has two {key[1]} commands")
            seen.add(key)
            out.append(one)
        return {"type": "batch", "commands": out}
    if body.get("type") not in single:
        if LL.TYPE in schema:
            raise Refused(f"unknown action type {body.get('type')!r}: an act is a RobotControl {{\"robot_commands\": "
                          "[...]} (SSL simulation protocol) or {\"type\": \"substitute\", ...}")
        raise Refused(f"unknown action type {body.get('type')!r}; one of {single + ['batch']}")
    avoid = None
    if body.get("type") == "move" and "avoid" in schema.get("move", {}) and "avoid" in body:
        avoid = avoid_circles(body["avoid"])
        body = {k: v for k, v in body.items() if k != "avoid"}
    cmd = check_command({k: v for k, v in schema.items() if k in single}, body)
    if "avoid" in cmd:
        cmd["avoid"] = avoid
    ents = tuple(str(r) for r in robots)
    ent = cmd.get("entity") if "entity" in cmd else (ents[0] if len(ents) == 1 else None)
    if ent is None:
        raise Refused(f"entity: which robot? one of {list(ents)}")
    if ent not in ents:
        raise Refused(f"entity must be one of {list(ents)}")
    cmd["entity"] = ent
    if cmd["type"] != "substitute" and not on_field(int(ent)):
        raise Refused(f"robot {ent} is off the field (`substitute` with to = on brings it back)", 409)
    return cmd


def avoid_circles(v):
    """move's `avoid` (skill_api.py): None, or up to K.AVOID_MAX circles [x, y] or [x, y, r] (your frame) ->
    [[x, y, r], ...] (r defaults to K.AVOID_R); an empty list is None. Raises Refused (HTTP 400)."""
    if v is None:
        return None
    if not isinstance(v, list) or len(v) > K.AVOID_MAX:
        raise Refused(f"avoid must be a list of at most {K.AVOID_MAX} circles [x, y] or [x, y, r]")
    out = []
    for i, c in enumerate(v):
        if not (isinstance(c, list) and len(c) in (2, 3)
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in c)):
            raise Refused(f"avoid[{i}] must be [x, y] or [x, y, r] (finite numbers, metres, your frame)")
        x, y = float(c[0]), float(c[1])
        r = float(c[2]) if len(c) == 3 else K.AVOID_R
        if abs(x) > K.X_MAX or abs(y) > K.Y_MAX:
            raise Refused(f"avoid[{i}]: the centre must be within |x| <= {K.X_MAX:g}, |y| <= {K.Y_MAX:g}")
        if not 0.0 <= r <= K.AVOID_R_MAX:
            raise Refused(f"avoid[{i}]: r must be in [0, {K.AVOID_R_MAX:g}]")
        out.append([round(x, 6), round(y, 6), round(r, 6)])
    return out or None


# ---------------------------------------------------------------------------------------------- the opponents
SUMATRA_LEVEL = 4   # opponents/sumatra.py LEVEL (held-out evaluation opponent; not in [formats.match] levels)


def _sumatra():
    """opponents/sumatra.py, imported only for level 4 (sport.toml [package] lazy_private: plugin.py:opponents)."""
    return importlib.import_module("opponents.sumatra")


def platform_team(cfg) -> str:
    """The scripted (platform) team's colour in the match format: the team that has no seat. The seat's team is its
    side's (TEAM_OF: A blue, B yellow), so a match task whose one seat is A plays the scripted team as yellow (every
    released task) and one whose seat is B (SEATVAR 11-11: generate.py --variant seat=B) plays it as blue."""
    seats = tuple(getattr(cfg, "seats", None) or ("A",))
    return other(TEAM_OF.get(str(seats[0])[:1], "blue"))


def scripted_team(level: int, team: str, rng):
    """The scripted team of a level (line D: sports/soccer_ssl/opponents ScriptedTeam(level, team, rng)); until it
    is delivered, the placeholder below."""
    try:
        mod = importlib.import_module("opponents")
        return mod.ScriptedTeam(int(level), team, rng, field=F.geometry())
    except ModuleNotFoundError as e:
        if e.name != "opponents":
            raise
        return Placeholder(int(level), team, rng)


class Placeholder:
    """PLACEHOLDER scripted team until line D delivers sports/soccer_ssl/opponents (not an official level): the keeper
    follows the ball across its goal; the field robot nearest to the ball goes behind it and kicks it towards the
    opponent goal with an armed flat kick; the others hold their spots. Reads the truth with a reaction delay (0.4 s
    at level 1, 0.3 at 2, 0.2 at 3), decides every 0.1 s. Commands through the same skills and checks."""

    SPOTS = {1: (-1.5, 1.2), 2: (-1.5, -1.2), 3: (-2.6, 0.6), 4: (-2.6, -0.6), 5: (-1.5, 2.6), 6: (-1.5, -2.6),
             7: (-3.6, 1.2), 8: (-3.6, -1.2), 9: (-3.0, 2.6), 10: (-3.0, -2.6)}   # scaled to the field in act()

    def __init__(self, level, team, rng):
        self.level, self.team, self.rng = level, team, rng
        self.delay = {1: 40, 2: 30, 3: 20}.get(level, 30)
        self.buf: list = []
        self.last: dict = {}

    def act(self, truth):
        self.buf.append(truth)
        if len(self.buf) <= self.delay or truth["step"] % 10:
            if len(self.buf) > self.delay + 1:
                del self.buf[0]
            return []
        seen = self.buf[-1 - self.delay]
        del self.buf[: max(0, len(self.buf) - self.delay - 1)]
        ref, now = seen["referee"], truth["t"]
        bx, by = seen["ball"]["pos"][:2]
        us = {n: r for n, r in seen["us"].items() if r["on_field"]}
        cmds = []
        play = ref["command"] in ("RUNNING",) or (
            ref["command"] in ("KICKOFF", "FREE_KICK", "PENALTY") and ref["for_team"] == "us"
        )
        chaser = None
        if play:
            field = [n for n in us if n != 0]
            if field:
                chaser = min(field, key=lambda n: math.hypot(us[n]["pose"][0] - bx, us[n]["pose"][1] - by))
        for n, r in us.items():
            x, y = r["pose"][:2]
            if n == 0:
                gx, gy, th = -(F.HALF_L - 0.15), float(np.clip(by, -F.GOAL_W * 0.45, F.GOAL_W * 0.45)), 0.0
            elif n == chaser:
                th = math.atan2(-by, F.HALF_L - bx)
                gx, gy = bx - 0.1 * math.cos(th), by - 0.1 * math.sin(th)
                cmds.append({"type": "kick", "entity": str(n), "speed": 4.0, "armed_for": 0.5})
            else:
                sx, sy = self.SPOTS.get(n, (-2.0, 0.0))
                gx, gy, th = sx * F.HALF_L / 4.5, sy * F.HALF_W / 3.0, 0.0
            if not play and math.hypot(gx - bx, gy - by) < 0.7:  # keep away from the ball in a stop
                gy += 0.8 if gy >= by else -0.8
            d = math.hypot(gx - x, gy - y)
            move = {"type": "move", "entity": str(n), "x": round(gx, 3), "y": round(gy, 3), "theta": round(th, 3)}
            if not play:
                move["t"] = round(now + 0.2 + d / 1.0, 3)  # slow in a stop (1.5 m/s limit)
            prev = self.last.get(n)
            if (
                prev is None
                or math.hypot(prev[0] - gx, prev[1] - gy) > 0.05
                or abs(prev[2] - th) > 0.1
                or prev[3] != play
            ):
                cmds.append(move)
                self.last[n] = (gx, gy, th, play)
        return cmds


# ---------------------------------------------------------------------------------------------- the match
class SSLMatch(MatchBase):
    # core 0.5.41 (core/wire.py): the lists inside `now` whose items never change once shown (a delivered SSL-Vision
    # packet stays the same object in Vision.frames): a client that reads the wire gets each item once
    wire_lists = (("vision", "packets"),)

    def __init__(self, cfg):
        self.cfg = cfg
        self.division = use_division(cfg.format)
        sides = cfg.side_list()
        self.single = len(sides) == 1
        # a practice world's public opponent "none" (core/practice.py; SSLSport.practice_config): the other team is
        # off the field: its robots are not built (World(teams=...): not in the model, the vision or the scene), no
        # scripted team, no official level
        self.practice_none = (cfg.params or {}).get("practice_opponent") == "none"
        self.level = 0 if self.practice_none else (int(cfg.level or DEFAULT_LEVEL) if self.single else 0)
        # level 4 (11-01): TIGERs Sumatra, a held-out evaluation opponent (opponents/sumatra.py): only as a
        # platform seat (its own process), only where Sumatra is in the image; never in a practice world
        self.sumatra = self.single and not self.practice_none and self.level == SUMATRA_LEVEL
        if self.sumatra:
            if not getattr(cfg, "platform_seat", None):
                raise ValueError("level 4 (TIGERs Sumatra) plays only as a platform seat (MatchConfig.platform_seat)")
            if not _sumatra().available():
                raise ValueError("level 4 (TIGERs Sumatra) needs the eai-olympiad-ssl-sumatra image (tools/images/olympiad-ssl-sumatra)")
        elif self.single and not self.practice_none and self.level not in LEVELS:
            raise ValueError(f"opponent level must be one of {list(LEVELS)}")
        # the scripted team plays the team the seat does not (platform_team: yellow for seat A, blue for seat B)
        self.opp_team = platform_team(cfg) if self.single else "yellow"
        first = str(cfg.first or "A")[:1]
        self.first_team = TEAM_OF.get(first, "blue")
        self.perception = "vision"  # SSL-Vision's detections (the archived previews had camera images / onboard)
        self.own_state = own_state_mode(cfg)   # S14: "vision" (the own robots from SSL-Vision) or "exact" (experiments)
        self.gc = GCState()
        # in a real-time world SSL-Vision's frames are drawn in a process of their own (sim/vision.py
        # VisionProc: the same packets, off the world thread); RCB_SSL_VISION_PROC=0 draws them here
        self.vproc = (VIS.VisionProc() if self.perception == "vision" and cfg.slowdown is not None
                      and os.environ.get("RCB_SSL_VISION_PROC", "1") != "0" else None)
        self.w = W.World(
            vision_proc=self.vproc,
            ssl_vision=self.perception == "vision",
            seed=int(cfg.seed),
            first_kickoff=self.first_team,
            n_per_team=N,
            vision_delay_steps=VISION_DELAY_STEPS,
            teams=teams_of(cfg),
        )
        # a fixture that allows a draw (core 0.5.2, MatchConfig.draws = "goals": the Championship round robin): a
        # level full time ends the match as a draw, no shoot-out (S5's shoot-out stays for every other fixture)
        self.w.referee.draws = bool(getattr(cfg, "draws", None))
        # the referee options under study (sim/referee.py parse_rules: crash=autoref, pushing=autoref|off,
        # ball_holding=off; the defaults judge as soccer_ssl-10 declares): an experiment switch, recorded as an event
        rules = os.environ.get("RCB_SSL_REFEREE_RULES", "")
        if rules:
            from sim.referee import parse_rules  # noqa: PLC0415

            self.w.referee.rules = parse_rules(rules)
            self.w.referee.event("REFEREE_RULES", **self.w.referee.rules)
        self.dt = W.CONTROL_DT
        self.gc.update(self.w)  # the GC's first command (PREPARE_KICKOFF of the first kicking team)
        self.opp = (
            SUMATRA_LEVEL if self.sumatra   # a marker: its program runs in the platform seat's process only
            else scripted_team(self.level, self.opp_team, stream(cfg, "opponent:yellow"))
            if self.single and not self.practice_none
            else None
        )
        # the scripted levels are peers (10-22): in the SSL-Vision formats they see SSL-Vision's packets with the
        # same realism as the player, from their own noise stream (one per level; the physics never depends on it)
        self.opp_vision = None
        if self.opp is not None and self.perception == "vision":
            self.opp_vision = VIS.Vision(stream(cfg, f"vision:opponent:L{self.level}"), proc=self.vproc)
            self.opp_vision.capture(self.w)
        self.opp_refused = 0
        # core 0.4.7 (10-24, core/parity.py): the scripted team's commands go through the seat's act timing: decided
        # on the state of step k, they take effect at k + L (core 0.5.0: no reaction delay D; L = 0), as the player's acts;
        # it observes through the seat's channel (state: what Match.observe gives a seat now; SSL-Vision's packets 40 ms
        # after capture)
        self.link = None
        if self.opp is not None:
            self.link = parity.PlatformLink(parity.seat_timing(cfg, DECL), OPP)
            self.link.model("state", "SSL-Vision packets (its own noise stream) + its own robots' sensors + the referee")
        # core 0.5.6 (core/platform_seat.py): with MatchConfig.platform_seat the scripted team
        # plays as a player seat: its program (SSLSport.platform_program: the same ScriptedTeam, the same rng stream)
        # runs in a process of its own; the world only takes its view after every step (platform_observe: the
        # PlatformLink's channel at the seat's latency, its own SSL-Vision stream captured here as before) and applies
        # the commands the core hands back, received like a seat's acts (apply(OPP, ...)); step() decides nothing
        self.seat_mode = self.opp is not None and bool(getattr(cfg, "platform_seat", None))
        self._mut = 0  # bumped by every change of the match between steps (observe's cache)
        self._obs_cache = {} if cfg.slowdown is not None else None   # real-time worlds (a test may poke the world)
        self.stopped = None  # the unit end now under review
        self.stops: list = []
        self.unit_ev0 = 0  # first event of the current unit
        self.n_ev = 0
        self.forfeited = None

    @property
    def k(self):
        return self.w.k

    # ------------------------------------------------------------------------------------------ sides
    def team_of_seat(self, seat):
        """blue for side A (seats A, A0..A4), yellow for side B."""
        return TEAM_OF[seat[0]]

    def side_of_team(self, team):
        seats = [s for s in self.cfg.seats if self.team_of_seat(s) == team]
        return self.cfg.side_of(seats[0]) if seats else OPP

    def entities(self, seat):
        return tuple(str(r) for r in robots_of(seat))

    def on_field_fn(self, team):
        return lambda n: bool(self.w.on_field.get((team, int(n)), False))

    def parse(self, seat, body, schema):
        return check_act(schema, body, robots_of(seat), self.on_field_fn(self.team_of_seat(seat)))

    # ------------------------------------------------------------------------------------------ world
    def step(self):
        w = self.w
        self._mut += 1
        if self.opp is not None and not self.seat_mode and w.referee.stage != "POST_GAME":
            ch = "state" if self.opp_vision is not None else "truth"
            view = self.link.sense(ch, w.k, self.opponent_view() if self.opp_vision is not None
                                   else w.truth_view(self.opp_team))
            cmds = []
            for body in (self.opp.act(view) if view is not None else None) or []:
                try:
                    cmds.append(check_act(SCHEMA, body, tuple(range(N)), self.on_field_fn(self.opp_team)))
                except Refused:
                    self.opp_refused += 1
            if cmds:
                self.link.submit(w.k, cmds)      # in effect at k + L (core/parity.py), as a seat's act
        if self.link is not None:
            for cmd in self.link.due(w.k):
                self.execute(self.opp_team, cmd)
        w.step()
        if self.opp_vision is not None:
            self.opp_vision.capture(w)
        self.gc.update(w)
        new = w.events[self.n_ev :]
        self.n_ev = len(w.events)
        if self.n_ev > EVENTS_KEEP + EVENTS_SLACK:
            # keep the world's event list short: an 11 v 11 match makes ~200k command events, and a heap that grows
            # all match long made the garbage collector's full passes (and the world's lag) grow with it; only the
            # newest events of the current unit are ever read (events_for: the last 40), the goals come from the
            # referee's own list
            cut = self.n_ev - EVENTS_KEEP
            del w.events[:cut]
            self.n_ev -= cut
            self.unit_ev0 = max(0, self.unit_ev0 - cut)
        for e in new:
            kind = UNIT_ENDS.get(e.get("type"))
            if kind == "goal" and sum(1 for x in self.stops if x["kind"] == "goal") >= GOAL_REVIEWS:
                kind = None  # later goals are not reviewed (the bound on reviews)
            if kind and self.stopped is None and w.referee.stage != "POST_GAME":
                self.stopped = dict(kind=kind, k=w.k, score=dict(w.referee.score), team=e.get("team"))
                self.stops.append(self.stopped)
        return [e for e in new if e.get("type") not in ("skill", "robot_event")]

    def platform_report(self):
        """core 0.4.7: the scripted team's measured timing (core/parity.py PlatformLink); as a platform seat (core
        0.5.6) the core's queue measures it (its commands' decision and receipt steps)."""
        return {OPP: self.link.report()} if self.link is not None and not self.seat_mode else {}

    def platform_seats(self):
        """core 0.5.6: the scripted team plays as a player seat (MatchConfig.platform_seat)."""
        return [OPP] if self.seat_mode else []

    def platform_observe(self, side, k):
        """core 0.5.6, under the lock after step k: the scripted team's view of step k, the one the in-world decision
        read (the PlatformLink's channel at the seat's latency: SSL-Vision's packets of its own stream, its robots'
        sensors and the referee; the truth in a preview format), with the step of the snapshot it answers."""
        w = self.w
        if side != OPP or not self.seat_mode or w.referee.stage == "POST_GAME":
            return None
        ch = "state" if self.opp_vision is not None else "truth"
        now = self.opponent_view() if self.opp_vision is not None else w.truth_view(self.opp_team)
        if self.sumatra:                 # level 4: what a real SSL team's software gets, the GC message too
            now["gc"] = self.gc.message(w)
        view = self.link.sense(ch, k, now)
        if view is None:
            return None
        return {"view": view, "info_steps": {ch: self.link.last.get(ch)}}

    def opponent_view(self) -> dict:
        """what the scripted team gets in the SSL-Vision formats, as a player of its team: its own robots' state (pose,
        velocity, break beam: their own sensors, S14), the referee (team frame) and SSL-Vision's packets of the last
        0.1 s (its own noise stream); no ball or opponent coordinates."""
        w = self.w
        tm = self.opp_team
        tv = w.truth_view(tm, them=False)
        us = {}
        vis = self.own_state == "vision"
        for n, r in tv["us"].items():
            rig = w.rigs[(tm, int(n))]
            if r.get("on_field") and hasattr(rig, "ball_in_beam"):     # the beam only (rig.state() has it too)
                beam = rig.ball_in_beam()
            else:
                st = rig.state() if (r.get("on_field") and hasattr(rig, "state")) else {}
                beam = bool(st.get("ball_in_beam", False))
            # own_state "vision": no pose and no velocity, its robots only in the detections (its tracker:
            # opponents ScriptedTeam.vision_view, builtin_players.OwnTracker)
            us[n] = (dict(on_field=bool(r.get("on_field")), ball_in_beam=beam) if vis else dict(r, ball_in_beam=beam))
        out = {"t": tv["t"], "step": w.k, "team": tm, "sign": w.sign(tm), "us": us,
               "referee": tv["referee"], "vision": self.opp_vision.packets(w.k, 10)}
        if vis:
            out["own_state"] = "vision"
        return out

    def execute_platform(self, body) -> dict:
        """core 0.5.6: one command of the scripted team's program, checked at its effect step as the in-world path
        checked it (check_act with the skill schema and the yellow robots on the field; refused: counted) and
        executed for yellow."""
        try:
            cmd = check_act(LOW_SCHEMA if self.sumatra else SCHEMA, body, tuple(range(N)), self.on_field_fn(self.opp_team))
        except Refused as exc:
            self.opp_refused += 1
            return {"rejected": str(exc)[:200]}
        return self.execute(self.opp_team, cmd)

    def execute(self, team, cmd) -> dict:
        self._mut += 1
        if cmd["type"] == "batch":
            return {"results": [self.execute(team, c) for c in cmd["commands"]]}
        if cmd["type"] == LL.TYPE:
            return self.execute_radio(team, cmd)
        args = {k: v for k, v in cmd.items() if k not in ("type", "entity")}
        r = self.w.execute(team, int(cmd["entity"]), cmd["type"], args)
        out = {"robot": int(cmd["entity"]), "skill": cmd["type"], "status": r.get("status")}
        for k in ("eta", "target", "max_speed", "avoiding", "wait_s", "reason", "until", "vel_body", "slip_rad_s"):
            if k in r and not (self.own_state == "vision" and k in W.OWN_STATE_VISION_DROP):
                out[k] = r[k]
        return out

    def execute_radio(self, team, cmd) -> dict:
        """One RobotControl (lowlevel_api.parse) at the boundary: each robot's RobotCommand to its firmware
        (World._radio); a robot that left the field since the check is skipped (errors, as the simulators skip a robot
        they do not have). The reply mirrors RobotControlResponse: errors, feedback (dribbler_ball_contact), and the
        results per robot."""
        errors, results, feedback = list(cmd.get("errors") or []), [], []
        for c in cmd["commands"]:
            n = int(c["entity"])
            if not self.on_field_fn(team)(n):
                errors.append({"id": n, "code": "ROBOT_OFF_FIELD", "message": f"robot {n} is off the field: skipped"})
                continue
            r = self.w.execute(team, n, "radio", {k: v for k, v in c.items() if k != "entity"})
            results.append({"robot": n, **{k: r[k] for k in ("status", "until", "kick", "kick_angle_used", "wait_s",
                                                              "dribbler", "reason") if k in r}})
            feedback.append({"id": n, "dribbler_ball_contact": bool(r.get("ball_in_beam", False))})
        return {"results": results, "errors": errors, "feedback": feedback}

    def state_digest(self):
        w, d = self.w, self.w.data
        h = hashlib.sha256()
        for a in (d.qpos, d.qvel, d.act, np.array([d.time, w.k], float)):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        ref = w.referee
        h.update(
            repr(
                (
                    ref.stage,
                    ref.state,
                    ref.half,
                    round(ref.play_time, 6),
                    sorted(ref.score.items()),
                    sorted(ref.fouls.items()),
                    ref.winner,
                    sorted((f"{t}{n}", v) for (t, n), v in w.on_field.items()),
                )
            ).encode()
        )
        return h.hexdigest()

    def schema(self, seat):
        return SCHEMA if self.cfg.action_level != "low" else LOW_SCHEMA

    def apply(self, seat, cmd):
        """A command takes effect now (the control-step boundary). A robot that left the field since the request was
        checked: that command is not carried out ({"rejected"} for a single command)."""
        if seat == OPP:                  # core 0.5.6: a platform seat's command (the scripted team, received by the core)
            return self.execute_platform(cmd)
        team = self.team_of_seat(seat)
        if self.w.referee.stage == "POST_GAME" or self.stopped is not None:
            return {"rejected": "the world is stopped"}
        if cmd["type"] not in ("batch", "substitute", LL.TYPE) and not self.on_field_fn(team)(cmd["entity"]):
            return {"rejected": f"robot {cmd['entity']} is off the field"}
        return self.execute(team, cmd)

    # ------------------------------------------------------------------------------------------ referee
    def phase(self):
        if self.w.referee.stage == "POST_GAME":
            return Phase(FINISHED, reason="match_over")
        if self.stopped is not None:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason=self.stopped["kind"])
        return Phase(PLAYING)

    def resume(self):
        self._mut += 1
        self.stopped = None
        self.unit_ev0 = len(self.w.events)

    def unit(self):
        return len(self.stops)

    def forfeit(self, seat, why):
        self._mut += 1
        self.forfeited = (seat, why)
        return False

    def scores(self):
        return {self.side_of_team(t): self.w.referee.score[t] for t in TEAMS}

    def end_how(self):
        e = next((e for e in reversed(self.w.referee.events) if e.get("type") == "MATCH_END"), None)
        return e.get("how") if e else None

    def tiebreaks(self):
        """The referee's decision, named: more goals after two halves (or the early end at 10 goals, §4.4.3) -> the
        shoot-out (§10: 5 kicks each, then sudden death until a team leads after the same number of attempts; IFAB
        Law 10) -> only if 100 rounds stay level (a software fault: event SHOOTOUT_SAFETY_CAP) a seeded coin toss (S5,
        not from the rulebook). A fixture that allows a draw (sport.toml [tiebreaks] draw_after = "goals"): a level
        full time is a draw (no winner, no shoot-out; core/outcome.py decides it)."""

        def by(test):
            def rule(m):
                ref = m.w.referee
                if ref.stage != "POST_GAME" or ref.winner is None or not test(m):
                    return None
                return m.side_of_team(ref.winner)

            return rule

        coin = lambda m: (m.w.referee.shootout or {}).get("coin") is not None  # noqa: E731
        return [
            ("goals", by(lambda m: m.end_how() in ("REGULAR_TIME", "EARLY_TERMINATION"))),
            ("shootout", by(lambda m: m.end_how() == "SHOOTOUT" and not coin(m))),
            ("coin_toss", by(lambda m: True)),
        ]

    # ------------------------------------------------------------------------------------------ observation
    def team_event(self, e: dict, team: str):
        """A referee event as `team` sees it (team frame, us / them), or its own robot's event; None otherwise."""
        if e.get("type") in ("skill", "robot_event"):
            x = self.w.own_event(e, team)
            if x is not None and self.own_state == "vision":   # nothing computed from the exact pose
                x = {k: v for k, v in x.items() if k not in W.OWN_STATE_VISION_DROP and k != "err_m"}
            return x
        s = self.w.sign(team)
        out = {}
        for k, v in e.items():
            if k == "type":
                out["kind"] = v
            elif k in ("team", "winner"):
                out[k] = None if v is None else ("us" if v == team else "them")
            elif k in ROBOT_KEYS and isinstance(v, str) and v.rstrip("0123456789") in TEAMS and v[-1:].isdigit():
                tm = v.rstrip("0123456789")  # "blue10" -> blue, 10 (Division A has two-digit numbers)
                out[k] = ("us" if tm == team else "them") + v[len(tm) :]
            elif k in POS_KEYS and isinstance(v, (list, tuple)) and len(v) == 2:
                out[k] = [round(c, 3) for c in to_team(s, float(v[0]), float(v[1]))]
            elif isinstance(v, dict) and set(v) == set(TEAMS):
                out[k] = {"us": v[team], "them": v[other(team)]}
            elif k == "stage" or k == "half" or k == "t" or k == "play_time" or not isinstance(v, (dict, list)):
                out[k] = v
            elif isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v):
                out[k] = v
        return out

    def events_for(self, team):
        """the last 40 events of the current unit `team` sees (newest last). Walks back from the newest: a unit
        without a goal holds tens of thousands of command events in 11 v 11, and a forward pass made every
        observation cost O(unit length)."""
        out = []
        ev = self.w.events
        # an event's view per (event, team, side's sign) is made once (events are never changed after they
        # are recorded); the memo holds the event itself, so its id is not reused while the entry lives; each call
        # returns fresh copies of the views
        memo = getattr(self, "_ev_memo", None)
        if memo is None or len(memo) > 8192:
            memo = self._ev_memo = {}
        sgn = self.w.sign(team)
        for i in range(len(ev) - 1, self.unit_ev0 - 1, -1):
            e = ev[i]
            hit = memo.get((id(e), team, sgn))
            if hit is not None and hit[0] is e:
                x = hit[1]
            else:
                x = self.team_event(e, team)
                memo[(id(e), team, sgn)] = (e, x)
            if x is not None:
                out.append(dict(x))
                if len(out) == 40:
                    break
        out.reverse()
        return out

    def observe(self, seat, query=None):
        """observe_vision, built once per seat and world state (a 100 Hz program's observe and its act's
        reply `now` see the same step; each build reads the world under the service's lock): the cache holds while
        nothing changed the match (the step, a command, a resume, a forfeit, a practice /set: _obs_key); in a
        real-time world only (cfg.slowdown), where nothing else changes it"""
        if self._obs_cache is None:
            return self.observe_vision(seat, query)
        try:
            key = self._obs_key(query)
        except (TypeError, ValueError):
            return self.observe_vision(seat, query)
        hit = self._obs_cache.get(seat)
        if hit is not None and hit[0] == key:
            return dict(hit[1])
        out = self.observe_vision(seat, query)
        self._obs_cache[seat] = (key, out)
        return dict(out)

    def _obs_key(self, query):
        w = self.w
        return (w.k, float(w.data.time), self._mut, len(w.events), self.n_ev, self.unit_ev0, self.stopped is None,
                w.referee.stage, None if query is None else json.dumps(query, sort_keys=True))

    def observe_vision(self, seat, query=None):
        """The main observation of Division A (soccer_ssl-3, 10-22): what a real SSL team receives. `vision`: the
        SSL-Vision SSL_WrapperPackets delivered in the last vision_window_s (default 0.1 s; query
        {"vision_window_s": up to 1.0}; every camera's frame, empty or not; millimetres, radians, the vision = world
        frame); `tracked`: the automatic referee's tracker output (TrackerWrapperPacket, metres); `gc`: the game
        controller's Referee message (SSL_Referee fields, the vision frame); plus the robots' own feedback (`robots`),
        the referee's information in your team's frame (`referee`, the same facts as `gc`) and the unit's events. No
        ground truth: no ball or robot coordinates other than the detections and the tracker."""
        w, team = self.w, self.team_of_seat(seat)
        win = 0.1
        if isinstance(query, dict) and query.get("vision_window_s") is not None:
            try:
                win = min(1.0, max(0.01, float(query["vision_window_s"])))
            except (TypeError, ValueError):
                raise Refused("vision_window_s must be a number of seconds (0.01 - 1.0)")
        V = w.ssl_vision
        kc = V.latest_capture(w.k)
        out = {
            "team": {
                "colour": team,
                "your_robots": list(robots_of(seat)),
                "keeper": 0,
                "opponent": "none" if self.practice_none else "scripted" if self.single else "player",
            },
            "frame": {
                "attack_sign": w.sign(team),
                "note": "your commands, robots and referee: your team's frame (you attack +x), metres; vision, "
                "tracked and gc: the SSL-Vision (= world) frame as real SSL software gets them (vision and gc in "
                "millimetres, tracked in metres); team (x, y) = attack_sign * vision (x, y) / 1000",
            },
            "vision": {
                "packets": V.packets(w.k, int(round(win / W.CONTROL_DT))),
                "window_s": round(win, 3),
                "latest_t_capture": None if kc is None else round(kc * W.CONTROL_DT, 4),
            },
            "tracked": {
                "source_name": "autoref tracker (platform)",
                "tracked_frame": V.tracked(w.k),
            },
            "gc": self.gc.message(w),
            "robots": {str(n): w.own_state((team, n), self.own_state) for n in robots_of(seat)},
            "referee": w.referee_view(team),
            "events": self.events_for(team),
        }
        if self.stopped is not None:
            st = self.stopped
            out["stoppage"] = {
                "kind": st["kind"],
                "score": {"us": st["score"][team], "them": st["score"][other(team)]},
                **({"team": "us" if st["team"] == team else "them"} if st.get("team") else {}),
            }
        ref = w.referee
        if ref.stage == "POST_GAME":
            so = ref.shootout
            out["result"] = {
                "score": {"us": ref.score[team], "them": ref.score[other(team)]},
                "winner": None if ref.winner is None else "us" if ref.winner == team else "them",   # None: a draw
                "how": self.end_how(),
                "shootout": None if not so else {"us": so["goals"][team], "them": so["goals"][other(team)]},
            }
        return out

    def cameras(self, seat, query=None):
        return []  # no images: the players get SSL-Vision's detections (observe_vision)

    def render_state(self):
        return {"qpos": [float(x) for x in self.w.vision_frame()[1]]}

    def broadcast_frame(self):
        ref = self.w.referee
        return {
            "q": [round(float(x), 5) for x in self.w.data.qpos],
            "score": dict(ref.score),
            "half": ref.half,
            "play_time": round(ref.play_time, 2),
            "command": ref.state,
            "stage": ref.stage,
        }

    def final_fields(self):
        ref = self.w.referee
        out = {
            "level": self.level,
            "first_kickoff": self.first_team,
            "score": dict(ref.score),
            "end_how": self.end_how(),
            "winner_team": ref.winner,
            "fouls": dict(ref.fouls),
            "cards": {t: dict(v) for t, v in ref.cards_given.items()},
            "shootout": None if ref.shootout is None else dict(ref.shootout["goals"]),
            "goals": [
                {k: e.get(k) for k in ("t", "half", "play_time", "team", "robot", "penalty")}
                for e in self.w.referee.events
                if e.get("type") == "GOAL"
            ],
            "division": self.division,
            "placements": {  # Division A (§5.2): the robots' ball placements per team
                t: {
                    k: sum(1 for e in ref.events if e.get("type") == ev and e.get("team") == t)
                    for k, ev in (("succeeded", "PLACEMENT_SUCCEEDED"), ("failed", "PLACEMENT_FAILED"))
                }
                for t in TEAMS
            },
            "world_revision": W.REVISION,
            "goal_chains": self.w.goal_chains.export(),  # OWNGOAL 11-03: each goal's touches, for the attribution
            "stops": len(self.stops),
            "forfeit": None if not self.forfeited else {"seat": self.forfeited[0], "why": self.forfeited[1]},
        }
        if self.opp is not None:
            out["opponent"] = {"class": type(self.opp).__name__, "refused": self.opp_refused}
        return out


class SkillLayer:
    """The action layer of both levels: the act body (a command or a batch) checked against the level's schema (and
    the robots' state: a robot off the field is refused with 409); the command takes effect at the next boundary."""

    worker = None
    delay_steps = 0

    def __init__(self, level):
        self.level = level

    def schema(self, match, seat):
        return SCHEMA if self.level != "low" else LOW_SCHEMA

    def parse(self, seat, body, match, ctx):
        return match.parse(seat, body, self.schema(match, seat))

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def lower(self, seat, cmd, prepared, match):
        return cmd, {}

    def reply(self, seat, cmd, info, match):
        return info


# ---------------------------------------------------------------------------------------------- the GC's message
_STAGE = {"FIRST_HALF": "NORMAL_FIRST_HALF", "SECOND_HALF": "NORMAL_SECOND_HALF", "SHOOTOUT": "PENALTY_SHOOTOUT",
          "POST_GAME": "POST_GAME"}


GC_ACTION_MIN_S = 1800.0  # engine/process_tick.go: current_action_time_remaining is held at -30 min at the least
GC_TIMEOUTS, GC_TIMEOUT_S = 4, 300.0  # config/config.go Normal.Timeouts / TimeoutDuration (what the GC announces)
# soccer_ssl-19: the referee's events the game controller sends as game events (ssl-game-controller v3.20.2
# proto/state/ssl_gc_game_event.proto GameEvent.Type; the rest, e.g. BALL_IN_PLAY or the warnings, are platform events)
GC_GAME_EVENTS = frozenset((
    "BALL_LEFT_FIELD_TOUCH_LINE", "BALL_LEFT_FIELD_GOAL_LINE", "AIMLESS_KICK", "ATTACKER_TOO_CLOSE_TO_DEFENSE_AREA",
    "DEFENDER_IN_DEFENSE_AREA", "BOUNDARY_CROSSING", "KEEPER_HELD_BALL", "BOT_DRIBBLED_BALL_TOO_FAR", "BOT_PUSHED_BOT",
    "BOT_HELD_BALL_DELIBERATELY", "BOT_TIPPED_OVER", "BOT_DROPPED_PARTS", "ATTACKER_TOUCHED_BALL_IN_DEFENSE_AREA",
    "BOT_KICKED_BALL_TOO_FAST", "BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN", "DEFENDER_TOO_CLOSE_TO_KICK_POINT",
    "BOT_TOO_FAST_IN_STOP", "BOT_INTERFERED_PLACEMENT", "EXCESSIVE_BOT_SUBSTITUTION", "POSSIBLE_GOAL", "GOAL",
    "INVALID_GOAL", "ATTACKER_DOUBLE_TOUCHED_BALL", "PLACEMENT_SUCCEEDED", "PENALTY_KICK_FAILED", "NO_PROGRESS_IN_GAME",
    "PLACEMENT_FAILED", "MULTIPLE_CARDS", "MULTIPLE_FOULS", "BOT_SUBSTITUTION", "TOO_MANY_ROBOTS",
    "UNSPORTING_BEHAVIOR_MINOR", "UNSPORTING_BEHAVIOR_MAJOR"))


def gc_game_event(e: dict) -> dict:
    """one referee event as the game controller's GameEvent (proto JSON names): type, created_timestamp (microseconds,
    the clock of packet_timestamp) and its own message (the type in lower case) with by_team, by_bot and location
    (metres, the vision frame) where the event has them; a receiver keeps the fields its message defines."""
    t = e["type"]
    body = {}
    if e.get("team") in TEAMS:
        body["by_team"] = e["team"].upper()
    rb = str(e.get("robot") or "")
    if rb.lstrip("bluyelow").isdigit():
        body["by_bot"] = int(rb.lstrip("bluyelow"))
    loc = e.get("location")
    if isinstance(loc, (list, tuple)) and len(loc) == 2:
        body["location"] = {"x": round(float(loc[0]), 3), "y": round(float(loc[1]), 3)}
    if t.startswith("UNSPORTING_BEHAVIOR"):
        body["reason"] = str(e.get("rule") or e.get("reason") or "")
    return {"type": t, "created_timestamp": int(round(float(e.get("t", 0.0)) * 1e6)), t.lower(): body}


class GCState:
    """The game controller's Referee message (ssl-game-controller, proto/ssl_gc_referee_message.proto SSL_Referee)
    rebuilt from the platform's referee (sim/referee.py) every control step: the command the GC would have sent
    (STOP, BALL_PLACEMENT_<TEAM>, PREPARE_KICKOFF_<TEAM>, PREPARE_PENALTY_<TEAM>, NORMAL_START, DIRECT_FREE_<TEAM>,
    FORCE_START), its counter and time, the next command, the stage, both teams' info, the designated position
    (millimetres, the vision frame), blue_team_on_positive_half, current_action_time_remaining. No halt and no
    timeouts (S4); game_events: the game events since the last running command (soccer_ssl-19, as the GC: its
    statemachine/change_command.go clears them when a running command is issued; gc_game_event; up to soccer_ssl-18 the
    types of the newest five referee events)."""

    def __init__(self):
        self.cmd, self.team, self.counter, self.t_cmd = "HALT", None, 0, 0.0
        self.prev_state = None
        self.deadline = None  # the end of the running restart's action time (game seconds), kept into RUNNING
        self.events: list = []  # the game events since the last running command (gc_game_event)
        self.ev_n = 0  # the referee events read so far
        self.platform_fouls = {t: 0 for t in TEAMS}  # fouls the GC has no event for (ROBOTS_OUT_OF_POSITION, S1)

    def _command(self, ref):
        st, ft = ref.state, ref.for_team
        T = (ft or "").upper()
        if ref.stage == "POST_GAME":
            return ("HALT", None)
        if st == "STOP":
            return ("STOP", None)
        if st == "BALL_PLACEMENT":
            return (f"BALL_PLACEMENT_{T}", ft)
        if st == "PREPARE_KICKOFF":
            return (f"PREPARE_KICKOFF_{T}", ft)
        if st == "PREPARE_PENALTY":
            return (f"PREPARE_PENALTY_{T}", ft)
        if st in ("KICKOFF", "PENALTY"):
            return ("NORMAL_START", None)
        if st == "FREE_KICK":
            return (f"DIRECT_FREE_{T}", ft)
        if st == "RUNNING":  # the GC's command stays the last one; after a stop it is FORCE_START
            return ("FORCE_START", None) if self.cmd in ("STOP", "HALT") or self.cmd.startswith("BALL_PLACEMENT") \
                else (self.cmd, self.team)
        return (self.cmd, self.team)

    @staticmethod
    def _restart_deadline(ref):
        """the end of the action time of the restart in progress, or None: a free kick's FreeKickTimeout (5 s A, 10 s
        B), a kick-off's or penalty's PrepareTimeout (10 s), from the command (the referee's restart_t0, which a
        defender too close to the kick point resets, as the GC resets the timer: change_gameevent.go)."""
        if ref.state == "FREE_KICK":
            return ref.restart_t0 + RF.FREE_KICK_TIMEOUT_S
        if ref.state == "KICKOFF":
            return ref.restart_t0 + RF.KICKOFF_TIMEOUT_S
        if ref.state == "PENALTY":
            t0 = (ref.penalty or {}).get("t0", ref.restart_t0)
            return t0 + RF.PENALTY_TIMEOUT_S
        return None

    def _action_left(self, ref, st, now) -> float:
        """current_action_time_remaining as the ssl-game-controller v3.20.2 sends it. On a new command
        (statemachine/change_command.go currentActionTimeRemainingForCommand): BALL_PLACEMENT the ball-placement time
        (30 s), DIRECT the free-kick timeout (5 s A / 10 s B), KICKOFF / PENALTY (the PREPARE_ commands) and
        NORMAL_START the prepare timeout (10 s), any other command (STOP, FORCE_START, HALT) 0. It counts down while
        the command is a running one (DIRECT, NORMAL_START, FORCE_START) or BALL_PLACEMENT (engine/process_tick.go
        countCurrentActionTime), on past 0 (to -30 min) while the game runs on under the same command; it stands still
        in STOP and the PREPARE_ commands. Up to soccer_ssl-18 it was 0 except in ball placement, so the practice
        player read every free kick's, kick-off's and penalty's time as up at once (Sumatra DelayFreeKickCalc,
        OneOnOneShooterRole.timeAlmostUp)."""
        cmd = self.cmd
        if cmd.startswith("BALL_PLACEMENT"):
            left = st.get("placement_time_left")
            return float(left) if left is not None else 0.0
        if cmd.startswith("PREPARE_"):
            return RF.PREPARE_MAX_S
        if cmd.startswith("DIRECT_FREE") or cmd == "NORMAL_START":
            d = self._restart_deadline(ref)
            d = self.deadline if d is None else d
            left = (d - now) if d is not None else 0.0
        elif cmd == "FORCE_START":
            left = -(now - self.t_cmd)
        else:
            return 0.0
        return max(left, -GC_ACTION_MIN_S)

    def update(self, w):
        ref = w.referee
        d = self._restart_deadline(ref)
        if d is not None:
            self.deadline = d
        key = (ref.state, ref.for_team, ref.stage)
        if key != self.prev_state:
            self.prev_state = key
            cmd, team = self._command(ref)
            if cmd != self.cmd:
                self.cmd, self.team = cmd, team
                self.counter += 1
                self.t_cmd = float(w.data.time)
                if cmd in ("NORMAL_START", "FORCE_START") or cmd.startswith("DIRECT_FREE"):
                    self.events = []  # GC change_command.go: a running command resets the game events
        new = ref.events[self.ev_n:]
        self.ev_n = len(ref.events)
        for e in new:
            if e.get("type") == "ROBOTS_OUT_OF_POSITION" and e.get("foul") and e.get("team") in TEAMS:
                self.platform_fouls[e["team"]] += 1
        self.events.extend(gc_game_event(e) for e in new if e.get("type") in GC_GAME_EVENTS)

    def message(self, w) -> dict:
        ref = w.referee
        st = ref.status()
        us = lambda s: int(round(s * 1e6))  # noqa: E731  (microseconds)

        def team_info(t):
            return {
                "name": t.upper(),
                "score": st["score"][t],
                "red_cards": st["red_cards"][t],
                "yellow_card_times": [us(x) for x in st["yellow_cards"][t]],
                "yellow_cards": ref.cards_given[t]["yellow"],
                "timeouts": GC_TIMEOUTS,              # soccer_ssl-19: the GC's (none is ever taken here, S4)
                "timeout_time": us(GC_TIMEOUT_S),
                "goalkeeper": 0,
                # soccer_ssl-19: the GC counts only its own events' fouls (statemachine incrementsFoulCounter), not the
                # platform's ROBOTS_OUT_OF_POSITION (S1)
                "foul_counter": max(0, st["fouls"][t] - self.platform_fouls[t]),
                "ball_placement_failures": st["placement_failures"][t],
                "can_place_ball": bool(st["robot_placement"]),
                "max_allowed_bots": st["allowed_robots"][t],
                "ball_placement_failures_reached": st["placement_failures"][t] >= 5,
                "bot_substitution_allowed": False,
            }

        # the GC clears its next command once a running command is issued (ssl-game-controller statemachine
        # change_command.go: NextCommand = nil when the command IsRunning): sent only while it is pending (stop,
        # placement, prepare). Before this fix the last free kick's DIRECT_FREE_<team> stayed in every message
        # through the shoot-out, so Sumatra (GameState.isNextStandardSituationForThem + BallResponsibilityCalc
        # noOffensiveInterceptorPossible with < 6 robots) gave no robot the ball and never took its shoot-out kick.
        pending = ref.state in ("STOP", "BALL_PLACEMENT", "PREPARE_KICKOFF", "PREPARE_PENALTY")
        nc = st.get("next_command") if pending else None
        if ref.state in ("PREPARE_KICKOFF", "PREPARE_PENALTY"):
            # a preparation names its own command next (the GC: a kick-off or penalty stays NextCommand until the
            # normal start; the first kick-off from the GC's initial NextCommand), whatever stop came before
            nc = ("KICKOFF" if ref.state == "PREPARE_KICKOFF" else "PENALTY", ref.for_team)
        nxt = None
        if nc:
            name, t = nc
            T = (t or "").upper()
            nxt = {"KICKOFF": f"PREPARE_KICKOFF_{T}", "PENALTY": f"PREPARE_PENALTY_{T}",
                   "FREE_KICK": f"DIRECT_FREE_{T}", "FORCE_START": "FORCE_START"}.get(name, name)
        stage = _STAGE.get(ref.stage, ref.stage)
        stage_left = st["time_left"] if ref.stage in ("FIRST_HALF", "SECOND_HALF") else 0.0
        action_left = self._action_left(ref, st, float(w.data.time))
        px, py = st["placement"]
        return {
            "packet_timestamp": us(float(w.data.time)),
            "stage": stage,
            "stage_time_left": us(stage_left),
            "command": self.cmd,
            "command_counter": self.counter,
            "command_timestamp": us(self.t_cmd),
            "yellow": team_info("yellow"),
            "blue": team_info("blue"),
            # soccer_ssl-19: none once a running command is issued (change_command.go:57-58 PlacementPos = nil); up to
            # soccer_ssl-18 the last placement target stayed in every message of open play
            "designated_position": {"x": round(px * 1000.0, 1), "y": round(py * 1000.0, 1)} if pending else None,
            "blue_team_on_positive_half": w.sign("blue") < 0,
            "next_command": nxt,
            "current_action_time_remaining": us(action_left),
            "game_events": [dict(e) for e in self.events],
            "match_type": "FRIENDLY",
        }


# ---------------------------------------------------------------------------------------------- the scene
_SCENE: dict = {}


def teams_of(cfg) -> tuple:
    """The teams whose robots are built: both, except in a practice world of opponent none (core/practice.py,
    SSLSport.practice_config), where only the seat's team is (the other team is off the field)."""
    if (cfg.params or {}).get("practice_opponent") == "none" and cfg.seats:
        return (TEAM_OF[str(cfg.seats[0])[0]],)
    return TEAMS


def _robot_geometry(body) -> dict:
    """The robot's radius, height and front chord (bodies/ssl_robot body.toml [geometry]; the stand-in's defaults)."""
    g = body.load_decl()["geometry"] if hasattr(body, "load_decl") else {}
    return {"radius": g.get("radius", 0.089), "height": g.get("height", 0.148), "front": g.get("front", 0.0715)}


def spectator_scene_xml(teams=TEAMS) -> str:
    """The replay video's scene (spectators only, 11-05; spectator_view.py): scene_xml's match scene with each
    robot's top pattern replaced by a team-coloured cover with its number, and its number on its sides; the same
    bodies and joints (the same qpos: the video draws render_state())."""
    teams = tuple(t for t in TEAMS if t in teams)
    key = ("spectator", DIV.current(), teams)
    if key not in _SCENE:
        from sim.world import kickoff_formation

        poses = {r: p for r, p in kickoff_formation(N, 0, half=1, kicking="blue").items() if r[0] in teams}
        spec, handles = F.build_scene(N, 0, poses=poses)
        CAM.add_cameras(spec, handles["field"])
        SV.add_numbers(spec, handles, _robot_geometry(handles["body"]))
        _SCENE[key] = spec.to_xml()
    return _SCENE[key]


def scene_xml(teams=TEAMS) -> str:
    """The match scene for the renderers: the field, the ball and the robots of `teams` (sim/field.py build_scene, the
    same model the world compiles) with the overhead cameras' visual settings (sim/camera.py add_cameras: no MSAA, even
    light)."""
    teams = tuple(t for t in TEAMS if t in teams)
    key = ("xml", DIV.current(), teams)
    if key not in _SCENE:
        from sim.world import kickoff_formation

        poses = {r: p for r, p in kickoff_formation(N, 0, half=1, kicking="blue").items() if r[0] in teams}
        spec, handles = F.build_scene(N, 0, poses=poses)
        CAM.add_cameras(spec, handles["field"])
        _SCENE[key] = spec.to_xml()
    return _SCENE[key]


# ---------------------------------------------------------------------------------------------- built-in players
class Stand:
    """Never acts."""

    def __init__(self, spec, seat, seed):
        pass

    def act(self, view):
        return None


class Random:
    """Random moves of random robots (a check policy; own state only)."""

    def __init__(self, spec, seat, seed):
        self.rng = np.random.default_rng(int(seed) * 7919 + sum(map(ord, seat)))
        self.ents = [str(n) for n in robots_of(seat)]

    def act(self, view):
        st = view["state"]
        if st.get("world") not in (None, "running"):
            return None
        e = self.ents[int(self.rng.integers(len(self.ents)))]
        if not ((st.get("robots") or {}).get(e) or {}).get("on_field", True):
            return None
        return {
            "type": "move",
            "entity": e,
            "x": float(self.rng.uniform(-(F.HALF_L - 0.5), F.HALF_L - 0.5)),
            "y": float(self.rng.uniform(-(F.HALF_W - 0.2), F.HALF_W - 0.2)),
            "theta": float(self.rng.uniform(-3.1, 3.1)),
        }


class KickOff:
    """A simple camera-free player (own state and the referee only; NOT the reference player): at its own kick-off
    the kicker (robot 1, on its spot behind the ball) drives through the ball with an armed flat kick; every robot
    otherwise stays where it is. Used for the golden recordings until line D's players exist."""

    def __init__(self, spec, seat, seed):
        self.mine = robots_of(seat)
        self.done_at = None

    def act(self, view):
        st = view["state"]
        ref = st.get("referee") or {}
        if st.get("world") not in (None, "running") or 1 not in self.mine:
            return None
        if ref.get("command") == "KICKOFF" and ref.get("for_team") == "us" and self.done_at != ref.get("play_time"):
            self.done_at = ref.get("play_time")
            return {
                "type": "batch",
                "commands": [
                    {"type": "kick", "entity": "1", "speed": 3.0, "armed_for": 2.0},
                    {"type": "move", "entity": "1", "x": 0.2, "y": 0.0, "theta": 0.0},
                ],
            }
        return None


class ScriptedSeat:
    """core 0.5.6 (core/platform_seat.py): the scripted team's program in its own process: the ScriptedTeam of the
    match's level with the match's rng stream, fed every view of the match in order (its own reaction buffer and
    decision cadence, as in the world)."""

    def __init__(self, cfg):
        use_division(cfg.format)
        level = int(cfg.level or DEFAULT_LEVEL)
        self.team = scripted_team(level, platform_team(cfg), stream(cfg, "opponent:yellow"))

    def decide(self, job):
        obs = job["obs"]
        bodies = list(self.team.act(obs["view"]) or [])
        return {"commands": bodies, "info_steps": obs.get("info_steps")} if bodies else {"commands": []}


class SSLSport:
    name, protocol, revision, source_dirs, workers = "soccer_ssl", "realtime", REVISION, [HERE], ("render",)

    def platform_program(self, side, cfg):
        """core 0.5.6: the scripted team's program (ScriptedSeat), built in the platform seat's process; level 4:
        TIGERs Sumatra (opponents/sumatra.py SumatraProgram, the eai-olympiad-ssl-sumatra image only)."""
        if cfg.level is not None and int(cfg.level) == SUMATRA_LEVEL:
            use_division(cfg.format)
            vis = VIS.Vision(stream(cfg, "vision:geometry"))
            fg = F.geometry()
            extra = {"boundary_width_goal_line": int(round((float(fg["wall_x"]) - float(fg["half_length"])) * 1000))} \
                if fg.get("wall_x") is not None and fg.get("half_length") is not None else {}
            return _sumatra().SumatraProgram(cfg, colour=platform_team(cfg),
                                             spec_geometry={"vision": vis.geometry(), "extra": extra})
        return ScriptedSeat(cfg)

    def build(self, cfg):
        return SSLMatch(cfg)

    def action_layer(self, level):
        if level not in ("high", "low"):
            raise ValueError("soccer_ssl has the action levels high (the skill API) and low (the robots' radio: "
                             "SSL simulation protocol RobotControl)")
        return SkillLayer(level)

    def scene(self, cfg):
        from renderers.base import Scene

        use_division(cfg.format)
        return Scene(xml=scene_xml(teams_of(cfg)))

    def spectator_scene(self, cfg):
        """The replay video's scene (core 0.2.28; spectators only, 11-05): the match scene with the robots'
        numbers (spectator_scene_xml). The players get no images; their observation, the world and the twin never
        use it."""
        from renderers.base import Scene

        use_division(cfg.format)
        return Scene(xml=spectator_scene_xml(teams_of(cfg)))

    def spec(self, cfg, seat, m):
        team = m.team_of_seat(seat)
        low = cfg.action_level == "low"
        # the low level (the Engineer track) replaces the skill texts with its own (sport.toml [spec_low])
        level = dict(DECL.get("spec_low") or {}) if low else {}
        contract = {"control_contract": LL.describe()} if low else {"skill_contract": K.describe()}
        # soccer_ssl-12: the own robots' mode (sport.toml [own_state]); [spec], [spec_low] and
        # lowlevel_api.describe() carry the default's ("vision") texts, another mode ("exact", experiments) its own
        mode = getattr(m, "own_state", OWN_STATE.get("default", "vision"))
        T = dict(OWN_STATE.get(mode) or {})
        level = {**level, "own_state": mode, **({"own_state_note": T["note"]} if T.get("note") else {})}
        if mode != OWN_STATE.get("default", "vision") and "observation" in T:
            level["observation"] = T["observation_low" if low else "observation"]
            if low:
                contract["control_contract"] = dict(contract["control_contract"], feedback=T["feedback_low"])
                was, now = T["actions_low"]
                level["actions"] = str(level.get("actions", "")).replace(was, now)
        return {
            **level,
            "team": team,
            "team_color": team,
            "your_robots": list(robots_of(seat)),
            "action_level": "low" if low else "high",
            **contract,
            "act": (
                "one RobotControl of the SSL simulation protocol (protobuf JSON) per act: {'robot_commands': [{'id': "
                "N, 'move_command': {'local_velocity': {'forward': m/s, 'left': m/s, 'angular': rad/s}}, 'kick_speed': "
                "m/s, 'kick_angle': deg, 'dribbler_speed': rpm}, ...]} (every robot's whole command at one boundary; "
                "control_contract robot_control), or the robot handler's {'type': 'substitute', 'entity': 'N', 'to': "
                "'off' | 'on'}; N = your robot's number "
                if low else
                "one command per robot: {'type': 'move' | 'kick' | 'dribble' | 'substitute', 'entity': 'N', ...} "
                "or {'type': 'batch', 'commands': [...]} (several robots at one boundary); N = your robot's number "
            ) + str(list(robots_of(seat))),
            # the act timing a program plans with (core/parity.py seat_timing: the task's L, else the sport's):
            # an act takes effect command_delay_steps control steps after the step it arrives at
            "latency": {"command_delay_steps": parity.seat_timing(cfg, DECL).lead(), "control_dt_s": W.CONTROL_DT,
                        "vision_delay_s": round(VIS.DELAY_STEPS * W.CONTROL_DT, 3)},
            "match": {
                "format": cfg.format,
                "division": m.division,
                "robots_per_team": N,
                "half_s": m.w.referee.half_s,
                "first_kickoff": "us" if m.first_team == team else "them",
                "opponent": ("none: the other team is off the field (practice)" if m.practice_none
                             else "scripted team" if m.single else "another player"),
                "opponent_level": m.level if m.single else None,
            },
            "field_geometry": F.geometry(),
            "vision_pattern": {
                **CAM.PATTERN,
                "note": "robot frame x forward, y left (metres); ids by the colours of "
                "the dots front-left, front-right, back-left, back-right (P pink, G green)",
            },
            "cameras_note": "four overhead cameras 4.0 m above the carpet, straight down; image right = world +x, "
            "image up = world +y; tiles in reading order: top-left (x < 0, y > 0), top-right, bottom-left, "
            "bottom-right; the images show the world vision.latency_s ago (vision.t_capture)",
            "robot_top_height_m": 0.148,
            **(
                {
                    "perception": "vision",
                    "cameras_note": "no images: SSL-Vision's detections (observation.vision.packets: one "
                    "SSL_WrapperPacket per camera and frame, ~66.7 Hz, delivered 40 ms after capture; noise, missed "
                    "and false detections as the SSL's RC2021 simulator realism; deviation S2) and the automatic "
                    "referee's tracker (observation.tracked)",
                    "vision_geometry": m.w.ssl_vision.geometry(),
                    "vision_realism": {
                        **VIS.REALISM,
                        "frame_hz": round(1.0 / VIS.FRAME_DT, 2),
                        "delivery_delay_s": round(VIS.DELAY_STEPS * W.CONTROL_DT, 3),
                        "processing_s": VIS.PROCESSING_S,
                        "source": "ER-Force simulator realism RC2021 (github.com/robotics-erlangen/framework "
                        "config/simulator-realism/RC2021.txt)",
                    },
                }
                if getattr(m, "perception", None) == "vision"
                else {}
            ),
        }

    # ---------------------------------------------------------------------------------- the practice world (core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene, first=None):
        """Public practice opponents (decided 10-21; 10-30): "none" (the other team is OFF THE FIELD: its robots
        are not built, SSLMatch / World(teams=...); your team, the ball and the referee are the match's), in the duel
        formats "self" (you drive both teams), and the black-box practice player
        "practice_player" (sport.toml [devworld.practice_player]; 11-03: TIGERs Sumatra, practice_player/champion.py in
        its own container): the duel's world (format match -> duel; a duel task's own format) with you on your seat's team
        (format match: blue, seat A) and Sumatra commanding the other team at the Engineer level. The scripted levels
        L1-L3 are official opponents and never offered."""
        import dataclasses

        def first_side(me):
            # "first" (you / opponent / A / B) is honoured with every opponent; with none and self it was
            # dropped and the match's first (A, blue) kicked off: seat B's "first": "you" gave the kick-off to blue
            # (found by a seat in its practice)
            f = {"you": me, "opponent": "B" if me == "A" else "A"}.get(str(first), str(first))
            if f not in ("A", "B"):
                raise Refused("first must be you, opponent, A or B")
            return f

        if opponent == "none":
            params = {**(cfg.params or {}), "practice_opponent": "none"}
            single = (seat,) if seat in cfg.seats else cfg.seats[:1]
            sides = {single[0]: cfg.side_of(single[0])} if cfg.sides else None
            extra = {}
            if first is not None:
                me = cfg.side_of(single[0])
                extra["first"] = first_side(me)
                if extra["first"] != me:
                    raise Refused("first: with opponent none the other team is off the field; only you can kick off")
            return dataclasses.replace(cfg, seats=single, sides=sides, level=None, params=params, format=cfg.format,
                                       **extra)
        if opponent == "self":
            if len(cfg.side_list()) < 2:
                raise Refused("opponent self: only in the duel formats (you drive both teams); here: none")
            extra = {}
            if first is not None:
                extra["first"] = first_side(cfg.side_of(seat) if seat in cfg.seats else "A")
            return dataclasses.replace(cfg, level=None, **extra)
        if opponent in PRACTICE_PLAYERS:
            fmt = cfg.format
            if len(cfg.side_list()) < 2:                    # a match task: the duel's world of its division
                fmt = fmt.replace("match", "duel", 1)
                if fmt not in DECL["formats"] or len(DECL["formats"][fmt].get("seats") or ()) != 2:
                    raise Refused(f"opponent {opponent}: no duel world for format {cfg.format}", 409)
                me = "A"
            else:
                if cfg.sides:
                    raise Refused(f"opponent {opponent}: only in the team-seat formats (one coach per team)", 409)
                me = seat if seat in ("A", "B") else "A"
            pp = "B" if me == "A" else "A"
            f = first if first is not None else (cfg.first or "A")
            f = {"you": me, "opponent": pp}.get(str(f), str(f))
            if f not in ("A", "B"):
                raise Refused("first must be you, opponent, A or B")
            params = {**(cfg.params or {}), "practice_opponent": opponent, "practice_seat": me}
            return dataclasses.replace(cfg, format=fmt, seats=("A", "B"), sides=None, level=None, first=f,
                                       params=params)
        raise Refused(f"unknown practice opponent {opponent!r}: none (the other team off the field), {PRACTICE_PLAYER} (the "
                      "practice player, TIGERs Sumatra) or, in a duel, self (the scripted levels are official opponents: "
                      "never in practice)")

    def practice_seats(self, cfg_p, seat):
        pr = cfg_p.params or {}
        if pr.get("practice_opponent") == "none":
            return (cfg_p.seats[0],)
        if pr.get("practice_opponent") in PRACTICE_PLAYERS:
            return (pr.get("practice_seat") or "A",)
        return tuple(cfg_p.seats)

    def practice_set(self, m, seat, body):
        """/set: place robots and the ball in your team's frame and let play run (the referee's state becomes
        RUNNING): {"robots": {"N": [x, y, theta]}, "opponents": {"N": [x, y, theta]}, "ball": {"xy": [x, y],
        "v": [vx, vy]}}. Placed robots stand at rest at their spot until you command them (the other team's: until its
        player commands them). Opponent none: the other team is off the field, so "opponents" is refused (409)."""
        from sim.frames import to_world, vec_to_team

        if not isinstance(body, dict):
            raise Refused("set takes a JSON object")
        m._mut += 1                                  # observe's cache
        team = m.team_of_seat(seat)
        s = m.w.sign(team)
        lx, ly = F.WALL_X - F.ROBOT_R, F.WALL_Y - F.ROBOT_R

        def pose(v, what):
            if not (isinstance(v, (list, tuple)) and len(v) in (2, 3)
                    and all(isinstance(c, (int, float)) and math.isfinite(c) for c in v)):
                raise Refused(f"{what}: [x, y] or [x, y, theta] in your frame")
            x, y = float(v[0]), float(v[1])
            if abs(x) > lx or abs(y) > ly:
                raise Refused(f"{what}: inside the walls (|x| <= {lx:g}, |y| <= {ly:g})")
            return to_world(s, x, y, float(v[2]) if len(v) == 3 else 0.0)

        if body.get("opponents") and getattr(m, "practice_none", False):
            raise Refused("opponents: this practice world (opponent none) has no other team: its robots are off the "
                          "field (not built), so there is nothing to place; open a world with opponent "
                          f"{PRACTICE_PLAYER} (or self in a duel) to practise against robots", 409)
        moved = False
        for key, tm in (("robots", team), ("opponents", "blue" if team == "yellow" else "yellow")):
            for n, v in (body.get(key) or {}).items():
                rid = (tm, int(n)) if str(n).isdigit() else None
                if rid not in m.w.rigs or not m.w.on_field[rid]:
                    raise Refused(f"{key}: no robot {n!r} on the field")
                m.w._reset_robot(rid, pose(v, f"{key}.{n}"))
                moved = True
        b = body.get("ball")
        if b is not None:
            if not isinstance(b, dict):
                raise Refused('ball: {"xy": [x, y], "v": [vx, vy]}')
            x, y, _ = pose(b.get("xy"), "ball.xy")
            v = b.get("v") or [0.0, 0.0]
            vx, vy = vec_to_team(s, float(v[0]), float(v[1]))  # the frame change is its own inverse
            if math.hypot(vx, vy) > 8.5:
                raise Refused("ball.v: at most 8.5 m/s")
            m.w.ball.place(x, y, vel=(vx, vy, 0.0))
            moved = True
        if moved:
            ref = m.w.referee
            if ref.stage in ("FIRST_HALF", "SECOND_HALF"):
                ref.force("RUNNING", ball=m.w.ball.pos)
            m.w.mj.mj_forward(m.w.model, m.w.data)
        return {"ok": True}

    def practice_scene(self, m, seat, scene):
        if scene:
            self.practice_set(m, seat, scene)

    def practice_truth(self, m, seat):
        """package 1: the practice world's ground truth in your team's frame (ball, both teams, the referee; opponent
        none: `them` is empty, the other team is off the field)."""
        return {"truth": m.w.truth_view(m.team_of_seat(seat))}

    def players(self):
        out = {"stand": Stand, "random": Random, "kickoff": KickOff, "reference": KickOff}
        try:
            import builtin_players as bp  # line D: the reference player and the check policies

            out.update(bp.PLAYERS if hasattr(bp, "PLAYERS") else {"reference": bp.Reference})
        except ModuleNotFoundError as e:
            if e.name != "builtin_players":
                raise
        return out


def reference_match(format="match", level=None, seed=1, perception="truth", render=None, max_steps=None,
                    action_level="high"):
    """tools/check stage 5 ([reference] match): one match of the sport's reference player (sport.toml [players]
    reference, line D's builtin_players) against the scripted team, through the platform's skills only, played as
    core/local.py plays a realtime match (every 5 control steps the seat acts on its view; reviews end at once).
    perception "camera": the player sees what a seat sees (the whitelisted observation and the camera images);
    "truth": the same player with World.truth_view of its team in its view's state (`truth`, which its perception
    then uses instead of the images; never part of an agent's observation) and no images drawn. action_level "low": the
    Engineer track's oracle (the same player on the low level: builtin_players.LowLevel, its decisions sent as one
    RobotControl per call, its moves lowered to local velocities).
    -> {"won", "scores": [ours, theirs], "report": {"goals": [ours, all], "fouls": [ours, all], "cards": [ours, all],
    "refused": [refused acts, acts]}}."""
    from core.local import make_players
    from core.sport import MatchConfig, parse_action

    f = DECL["formats"][format]
    cfg = MatchConfig(
        sport="soccer_ssl",
        format=format,
        seats=tuple(f["seats"]),
        seed=int(seed),
        first="A",
        level=level,
        action_level=action_level,
        sides=f.get("sides"),
    )
    plugin = os.path.join(HERE, "plugin.py")
    seat = cfg.seats[0]
    player = make_players(SPORT, cfg, {seat: DECL["players"]["reference"]}, plugin=plugin)[seat]
    m, layer = SPORT.build(cfg), SPORT.action_layer(action_level)
    draw = (perception == "camera") if render is None else bool(render)
    views = None
    if draw:
        from core.local import Views

        views = Views(SPORT, cfg, m, DECL, True, plugin)
    acts = refused = 0
    limit = int(max_steps or 10**7)
    while m.phase().state != FINISHED and m.k < limit:
        if m.phase().state == UNIT_OVER:
            m.resume()
        if m.k % 5 == 0:
            extra = {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt, "done": False}
            if views is not None:
                v = views.view(seat, extra)
            else:
                v = {"state": {"seat": seat, **extra, **m.observe(seat)}, "observation": {}}
            if perception == "truth":
                v["state"]["truth"] = m.w.truth_view(m.team_of_seat(seat))
            body = player.act(v)
            if body is not None:
                acts += 1
                try:
                    cmd = parse_action(layer, seat, body, m, {})
                    low, _ = layer.lower(seat, cmd, None, m)
                    if "rejected" in (m.apply(seat, low) or {}):
                        refused += 1
                except Refused:
                    refused += 1
        m.step()
    ref, team = m.w.referee, m.team_of_seat(seat)
    them = other(team)
    winner = ref.winner if m.phase().state == FINISHED else None
    cards = {t: sum(ref.cards_given[t].values()) for t in TEAMS}
    return {
        "won": winner == team,
        "scores": [ref.score[team], ref.score[them]],
        "report": {
            "goals": [ref.score[team], ref.score[team] + ref.score[them]],
            "fouls": [ref.fouls[team], ref.fouls[team] + ref.fouls[them]],
            "cards": [cards[team], cards[team] + cards[them]],
            "refused": [refused, acts],
        },
    }


SPORT = SSLSport()
