"""basketball3x3 (Engineer track): the Embodied Olympics v0.2 sport (docs/ARCHITECTURE.md §2): FIBA 3x3 basketball for
six Unitree G1 of the robot library. Three formats on one world:
  match   one coach seat (A) commands the three robots of team A (entities 1-3) against the platform's scripted team B
          (the side "opponent", levels 1-3: coach.py, private; it plans off the world thread, platform_commands)
  duel    two coach seats (A, B), each commands its team's three robots
  team    PREVIEW: one seat per robot (A1-A3 against B1-B3, sides A and B; teammates talk only through the core's team
          channel)
One track is published, the Engineer track (sport.toml [modes.low] official = "open"): open joint-level control; a
player gets its robots' model, every joint through the robot library's open-control arbiter with the real limits,
and a public toolkit (the robot library itself, an IK library, a practice simulator, the GPU training kit); nothing
else (low-15, STANDARDS C4 of 2026-11-03): no walking, balance, hold or get-up controller for its robots, not even at a
placement (world.py: the seat's robots are the world's plain robots), and develops the sport's skills itself. A
throw skill of its own (/app/output/skill/throw.py) is optional: if the final program directory holds one, it is
evaluated after the match as a diagnostic, reported separately, never scored.

The four groups of contract ②:
  world        BasketballMatch.step() = World.advance() (one 20 ms world step); state_digest() = World.state_sha()
  actions      low (the robot's commands, world.py): joints {q, walk, qd, tau, kp, kd, grip} (OpenArbiter.command:
               29 targets take the legs, 17 = waist + arms; saturated, counted) | walk {v} (FALCON, optional) |
               plan {groups, q, qd, tau, kp, kd, grip} (rows of joint targets, refused beyond the real limits) |
               release {group} | grip {left, right}; a coach seat's act names its robot ("entity": "1" | "2" | "3";
               one act in flight per robot, batches)
  referee      the game is 16 check balls in turn (D2, the owner 2026-10-31); phase(): a stoppage (a made basket, a
               violation, a foul, a held ball) ends a check ball and is a unit end reviewed by every seat (one per side
               in the coach formats; the platform side has none), the first 40 only (D23); resume() = World.resume()
               (the next check ball); tiebreaks(): points -> the seeded coin toss (a level score: sport.toml
               [tiebreaks]); draw_after = "points" (core 0.5.2): a level score is a draw where the fixture allows one
  observation  observe(): the own robot's state (a coach seat: its three robots', "robots"), the referee's information,
               the team's events of the current unit; no ball or other robot coordinates; cameras(): each own robot's
               head camera (the G1's D435i colour stand-in; a coach seat: three tiles head1, head2, head3)
The match record (final_fields): per robot the walking service's use (walker_usage: 0 for a seat's robot) and the
saturated targets; the entrants' walking service (walker: none, task_walker) and its refusals (walker_refused); the
world steps each seat robot spent on the platform's plain-PD hold, by why (plain_hold_steps: placement, exit) and the
exit's holds (plain_holds); with fall rule D the get-ups (getting_up). A seat's robots never have FALCON
(World(plain=...)): every placement holds each joint where the referee put it by plain joint PD at the interface's
default gains (world.RobotArbiter.plain_hold) until the player's commands replace it; silence keeps the commands in
force (hold_last); on exit every joint holds its last target by plain PD. The walk command, a joints command's walk
and release (any group: the body's hold has gravity compensation) are refused. The FALCON-offered path (falcon_legs_steps,
safe_action stands / parks) is kept for in-process studies only (MatchConfig.params walker = the sport's walker).
"""

from __future__ import annotations

import json
import math
import os
import threading
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())
REVISION = DECL["sport"]["revision"]
FORMAT_SEATS = {name: tuple(f["seats"]) for name, f in DECL["formats"].items()}
FORMAT_SIDES = {name: f.get("sides") for name, f in DECL["formats"].items()}


def _service_defaults():
    """As soccer: the team format's sides reach core.serve through RO_SIDES (the generator does not pass them yet)."""
    e = os.environ
    if e.get("RO_SPORT") != DECL["sport"]["name"] or e.get("RO_FORMAT") not in FORMAT_SEATS:
        return
    sides = FORMAT_SIDES.get(e["RO_FORMAT"])
    if sides and not e.get("RO_SIDES"):
        e["RO_SIDES"] = ",".join(f"{k}={v}" for k, v in sides.items())


_service_defaults()
os.environ.setdefault("LP_NUM_THREADS", "2")

import numpy as np  # noqa: E402

import court as C  # noqa: E402
import world as W  # noqa: E402
from core import parity  # noqa: E402  (core 0.4.7: the scripted team under the seat's timing)
from core.rng import stream  # noqa: E402
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, SchemaLayer, parse_action  # noqa: E402
from skill_api import THROW as THROW_CONTRACT  # noqa: E402

ROBOT_SPEC = json.loads(open(os.path.join(HERE, "seat", "lib", "g1_spec.json")).read())
OPP = "opponent"  # the platform's scripted team (format match)
LEVELS = tuple(int(x) for x in DECL["formats"]["match"]["levels"])  # its levels (coach.py: development opponents, 2026-10-27)
DEFAULT_LEVEL = 2  # MatchConfig.level unset (RO_LEVEL empty): level 2, as soccer_hsl
# retest-only platform levels (sport.toml [devworld.practice_player] platform_levels; tools/sportlib.py retest_levels): at
# such a level the match format's team B is played by the practice player (practice_player/team.py, in the simulator
# directory only when the sport declares them) as it plays a practice world (PPTeam below). Never a task level, never
# offered to a seat (not in [formats.match] levels or [official]); format match only.
PP_DECL = (DECL.get("devworld") or {}).get("practice_player") or {}
RETEST_LEVELS = tuple(int(x) for x in PP_DECL.get("platform_levels") or ())
PP_EVERY = max(1, int(PP_DECL.get("every") or 5))
PP_DIR = os.path.join(HERE, "practice_player")
PRIVATE_EVENTS = ("fall", "get_up", "got_up", "catch", "release", "slip", "refused")
CAMERA = dict(name="head", width=480, height=360)  # the head_left camera of bodies/unitree_g1 (58 deg vertical)
# The live service's request limit (core/http.py: a POST body of at most 64 KiB; larger: HTTP 400 "request too large",
# nothing done), stated to the players (the owner 2026-10-31; sport.toml [spec] requests says the same): a full command
# of 300 rows is about 180 kB of JSON (the reference's 270-row throw of q, qd and tau 163 kB, its pick-up 125 kB)
REQUEST_MAX_BYTES = 65536
REQUEST_DOC = (
    "one request (an act, or a batch of acts) is at most 64 KiB of JSON (65,536 bytes; a larger one is refused, HTTP "
    "400 'request too large', and changes nothing); a joints command or a plan of 300 rows of q, qd and tau for 29 "
    "joints is about 180 kB, so send a long one in parts: its first rows (and its hand events) as one joints command, "
    "then, before those rows run out, a joints command with the rows from the control step it takes effect at (the "
    "rows of a new joints command start at the next control step; the hand events still to come are kept when it "
    "carries none): the robot runs the same targets as from the one long command. The platform's reference sends its "
    "270-row throw so: about 90 rows an act, the next part when 40 rows (0.4 s) of the last are left, each timed for "
    "the world step it takes effect at"
)
ROW_LENS = "3 12 14 15 17 26 29"  # a plan's columns: the joints of its groups (legs 12, waist 3, arms 14)
GRIP_DOC = (
    "optional hand events [[t_s, hand, state], ...]: hand left | right | both, state open | close, t_s after the "
    "command takes effect (1 ms resolution, <= 3 s); they replace the hand events still to come"
)
JOINTS_DOC = (
    "open robot control (bodies/control/opencontrol.py OpenArbiter.command, passed unchanged): q = joint targets in "
    "/spec robot joints order, all 29 (legs, waist, arms: the legs become yours) or the 17 of the waist and the arms "
    "(the legs keep their owner), one row or up to 300 rows (one per 10 ms control step from the next; the last row "
    "stays the target). Targets are saturated at the joint ranges and at the speed limits from the previous step's "
    "target (counted: observation robot.saturated, the match record's saturation), not refused; a malformed command "
    "is refused and changes nothing; " + REQUEST_DOC
)
SCHEMA = {
    "joints": {
        "q": {"type": "vector or rows", "unit": "rad", "doc": JOINTS_DOC},
        "walk": {
            "type": "vector",
            "len": 3,
            "unit": "[m/s, m/s, rad/s]",
            "doc": "optional: the walking service's command [vx, vy, wz] (the legs to FALCON from the next step; "
            "with 29 targets their leg values are then ignored; refused where no walking service is offered)",
        },
        "qd": {"type": "vector or rows", "unit": "rad/s", "doc": "optional velocity targets (q's shape, or one row)"},
        "tau": {
            "type": "vector or rows",
            "unit": "N m",
            "doc": "optional feed-forward torques (q's shape, or one row; saturated at the URDF effort)",
        },
        "kp": {"type": "number or list", "doc": "optional: one gain or one per column of q, >= 0 as the real G1's LowCmd "
               "takes it (above kp_max, the simulator's numerical-stability bound: clipped and counted)"},
        "kd": {"type": "number or list", "doc": "optional: one gain or one per column of q, >= 0 (no bound: the damping "
               "is integrated implicitly)"},
        "grip": {"type": "list", "doc": GRIP_DOC},
    },
    "walk": {
        "v": {
            "type": "vector",
            "len": 3,
            "min": -1.6,
            "max": 1.6,
            "digits": 4,
            "unit": "[m/s, m/s, rad/s]",
            "doc": "the walking service (FALCON's released policy, optional): its velocity command in the robot's "
            "frame [vx forward, vy left, wz counter-clockwise], held until replaced; clipped to the G1's real joystick "
            "range and FALCON's training range ([-0.8, 0.8] x [-0.5, 0.5] x [-1, 1]), no rate limit (as Unitree's "
            "deployment); FALCON stands below 0.2 m/s and, with no speed, below 0.2 rad/s; the legs go to FALCON at "
            "once (the waist and the arms stay yours or held); refused where no walking service is offered "
            "(the Engineer seat: no walking or balance controller is given)",
        },
    },
    "plan": {
        "groups": {"type": "list", "doc": "the joint groups the rows drive, in order: some of legs, waist, arms"},
        "q": {
            "type": "rows",
            "len": ROW_LENS,
            "max_rows": 300,
            "unit": "rad",
            "doc": "one row of joint targets per 10 ms control step from the next one (the groups' joints side by "
            "side in the robot's joint order); the plan is refused (nothing changes) unless every row is inside the "
            "joint ranges and the speed limits (row to row, and the first row from the group's current target)",
        },
        "qd": {"type": "rows", "len": ROW_LENS, "max_rows": 300, "unit": "rad/s", "doc": "optional velocity targets"},
        "tau": {
            "type": "rows",
            "len": ROW_LENS,
            "max_rows": 300,
            "unit": "N m",
            "doc": "optional feed-forward torques",
        },
        "kp": {"type": "number or list", "doc": "optional: one gain or one per joint, >= 0 (above kp_max, the simulator's "
               "numerical-stability bound: clipped)"},
        "kd": {"type": "number or list", "doc": "optional: one gain or one per joint, >= 0 (no bound: the damping is "
               "integrated implicitly)"},
        "grip": {"type": "list", "doc": GRIP_DOC},
    },
    "release": {
        "group": {
            "type": "enum",
            "values": ["legs", "waist", "arms"],
            "doc": "the legs to FALCON (at once: a walk of 0), the waist / the arms held by the body where they are; "
            "refused where no walking service is offered (every group: no walker, and the body's hold has gravity "
            "compensation)",
        }
    },
    "grip": {
        "left": {"type": "enum", "values": ["open", "close"]},
        "right": {"type": "enum", "values": ["open", "close"]},
    },
}
GROUP_N = {"legs": 12, "waist": 3, "arms": 14}
# The safe action (sport.toml [safe_action.engineer]; never zero torque: the robot stands on the walking policy).
# on_silence finish_then_ready: a seat that has sent no command for SILENCE_S of world time (the world frozen for a
# review does not count) gets each robot whose leg and waist rows (a plan's or a joints command's) are done stood on
# the walking policy (STAND: the legs to the walker, walking command 0; under open control the walker drives the legs
# only, so the waist and the arms hold their last targets, the hands stay as they are); its next command takes over.
# SILENCE_S = None switches to hold_last (the commands in force stay). on_exit park: Match.failsafe stands every robot
# of a side that left at once (the internal command PARK, never a player's).
SILENCE_S = 2.0
STAND = {"type": "walk", "v": [0.0, 0.0, 0.0]}
PARK = {"type": "park"}

# The entrants' walking service (low-15, STANDARDS C4 of 2026-11-03: no walking policy in an Engineer seat): none.
# [modes.low] seat_walker = "none" is every task's (a [[tasks]] entry's walker overrides it; none does). The walk
# command, a joints command's walk and release (any group) are refused in the action layer (400, NO_WALKER, counted per
# robot in final_fields walker_refused; RobotLayer.parse, never replayed), the action layer offers neither (seat_schema:
# core's [seat.low] policies check), and the world holds the seat's robots by plain PD only (World(plain=...)): no
# FALCON at a placement, in the safe action (hold_last) or on exit (plain PD at the gains in force). [modes.low] walker
# (FALCON on the legs) is the scripted team's, and the entrants' only in in-process studies (MatchConfig.params walker).
WALKERS = (W.WALKER, "none")
NO_WALKER = ("no walking or balance controller is given (walker none): walk, joints with walk and release are "
             "refused; drive every joint yourself with joint targets or plans")
LEGS_CAUSES = ("placement", "safe_action", "exit", "player")  # why FALCON has an entrant robot's legs (final_fields)
HOLD_CAUSES = ("placement", "exit")  # why the platform's plain hold holds a seat robot (final_fields)
TASK_WALKER = {str(t["id"]): t["walker"] for t in DECL.get("tasks", []) if t.get("id") and t.get("walker") is not None}
SEAT_WALKER = str(DECL["modes"]["low"].get("seat_walker", "none"))  # the entrants' walking service (C4: none)


def seat_schema(offered: bool) -> dict:
    """SCHEMA as a seat's action layer offers it (game spec, the plugin facts' actions): a seat without the walking
    service (walker none: every Engineer seat since low-15) has no walk and no release command and no joints walk
    field (core's [seat.low] policies check, 10-31: a seat that lists no FALCON cannot be offered `walk`); parse()
    still refuses them (NO_WALKER, counted walker_refused)."""
    if offered:
        return SCHEMA
    out = {k: v for k, v in SCHEMA.items() if k not in ("walk", "release")}
    out["joints"] = {k: v for k, v in SCHEMA["joints"].items() if k != "walk"}
    return out


def _task_ids() -> tuple[str, ...]:
    """The running task's ids: its TaskSpec's id and variant_of (the sim service's taskspec.json, core/taskspec.py;
    the generator writes the task directory's id there); none without a TaskSpec (in-process tools, the tests)."""
    try:
        from core import taskspec

        ts = taskspec.load()
    except (ImportError, OSError, ValueError):  # no readable TaskSpec: the sport's default (the Service read it already)
        return ()
    return tuple(str(x) for x in (ts.id, (ts.data or {}).get("variant_of")) if x)


def task_walker(cfg) -> tuple[str, str]:
    """(the walking service the entrant's commands get, where it comes from): MatchConfig.params["walker"] (in-process
    tools and tests; RO_PARAMS in a service, an override the record keeps), else the running task's [[tasks]] walker
    (TASK_WALKER by its TaskSpec id), else [modes.low] walker. ValueError for any other value than WALKERS."""
    p = (cfg.params or {}).get("walker")
    if p is not None:
        val, src = p, "params"
    else:
        tid = next((x for x in _task_ids() if x in TASK_WALKER), None)
        val, src = (TASK_WALKER[tid], f"task {tid}") if tid else (SEAT_WALKER, "sport")
    if val not in WALKERS:
        raise ValueError(f"walker must be one of {list(WALKERS)}, not {val!r} ({src})")
    return val, src


def robots_of(seat: str) -> tuple[str, ...]:
    """The robots a seat commands: a coach seat (A, B: formats match, duel) its team's three, a robot seat (A1 ... B3:
    format team) its own."""
    if seat in W.TEAMS:
        return W.TEAM_ROBOTS[seat]
    return (seat,) if seat in W.ROBOTS else ()


def seat_side(cfg) -> str:
    """Format match (SEATVAR 11-11): the team the one coach seat commands, run parameter `seat_side` (RO_PARAMS
    {"seat_side": "A" | "B"}): A (the default: as before) or B (team B's three robots B1-B3 with their red accents, as
    the duel's seat B sees them); the platform's scripted team plays the other team. Both teams attack the one ring
    and the referee places the robots by their role in the check ball, so the rules and the court are the same."""
    v = str((cfg.params or {}).get("seat_side") or "A").strip().upper()
    if v not in W.TEAMS:
        raise ValueError(f"seat_side must be A or B, not {v!r}")
    return v


def match_first(cfg, mine: str) -> str:
    """Format match (SEATVAR 11-11): the team with the first check ball, run parameter `first` (RO_PARAMS {"first":
    "A" | "B"}: team A or team B, the duel's meaning of [formats.duel] first); none: MatchConfig.first if set, else the
    seat's own team (as before: rc4's seat, team A, holds the first check ball)."""
    v = (cfg.params or {}).get("first")
    if v in (None, ""):
        return str(cfg.first or mine)
    v = str(v).strip().upper()
    if v not in W.TEAMS:
        raise ValueError(f"first must be A or B, not {v!r}")
    return v


def head_camera(m, d, robot: str, name=None) -> dict:
    c = m.camera(f"{robot}_head_left").id
    pos, R = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    return {
        "name": name or CAMERA["name"],
        "pos": [float(x) for x in pos],
        "lookat": [float(x) for x in pos - R[:, 2]],
        "up": [float(x) for x in R[:, 1]],
        "fovy_deg": float(m.cam_fovy[c]),
        "width": CAMERA["width"],
        "height": CAMERA["height"],
    }


class BasketballMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg = cfg
        # SEATVAR 11-11: the team each seat commands (team_of: a coach seat's own letter, a robot seat's robot's team);
        # in the match format (one coach seat against the scripted team) the seat's team is seat_side's, the first
        # check ball the run parameter first's; without the parameters exactly as before
        self.team_of = {s: s[0] for s in cfg.seats}
        params = cfg.params or {}
        given = any(params.get(x) not in (None, "") for x in ("seat_side", "first"))
        if given and (params.get("practice") or len(cfg.seats) != 1 or cfg.seats[0] not in W.TEAMS):
            raise ValueError("seat_side / first: the match format (one coach seat against the scripted team) only")
        if given:
            self.team_of = {cfg.seats[0]: seat_side(cfg)}
            first = match_first(cfg, self.team_of[cfg.seats[0]])[:1]
        else:
            first = str(cfg.first or "A")[:1]
        self.first = first if first in W.TEAMS else "A"
        # the task's walking service for the entrant's commands (task_walker: FALCON offered, or none); a seat's
        # robots in a task without it are the world's plain robots (no FALCON at any time: World(plain=...))
        self.walker, self.walker_from = task_walker(cfg)
        # a practice world (devworld.py; RO_PARAMS of a match never has the key): its opponent, the practice player's
        # team (its robots walk on FALCON, the platform side's, as the scripted levels'), the World mode (opponent none:
        # your team alone)
        self.practice, self.pp_team, mode = None, None, "3v3"
        if (cfg.params or {}).get("practice"):
            import devworld

            self.practice, self.pp_team, mode = devworld.opponent_of(cfg), devworld.pp_team(cfg), devworld.world_mode(cfg)
        plain = () if self.walker != "none" else tuple(r for s in cfg.seats if s != self.pp_team
                                                       for r in self.seat_robots(s))
        # core 0.5.2: a fixture that allows a draw (MatchConfig.draws = sport.toml [tiebreaks] draw_after, "points"): a
        # level score at the end is a draw (the world's end_reason "draw", no winner, no coin)
        self.w = W.World(seed=int(cfg.seed), first=self.first, stream=lambda name: stream(cfg, name),
                         draws=bool(getattr(cfg, "draws", None)), plain=plain, mode=mode)
        self.dt = W.CONTROL_DT
        self.forfeited = None
        self._kin, self._kin_lock = None, threading.Lock()
        self.silence_k = None if SILENCE_S is None else int(round(SILENCE_S / W.CONTROL_DT))
        self.last_cmd_k = {s: 0 for s in cfg.seats if s != self.pp_team}  # each seat's latest command's world step
        self.stood = {s: set() for s in cfg.seats}  # its robots the safe action has stood since then
        # format match: the team without a seat is the platform's scripted team (coach.py, built at its first
        # platform_commands: a replay applies its recorded commands and never plans)
        seated = {r for s in cfg.seats for r in self.seat_robots(s)}
        self.platform_team = None if self.practice else next(
            (t for t in W.TEAMS if not set(W.TEAM_ROBOTS[t]) & seated), None)
        self.level = self._level(cfg) if self.platform_team else None
        if cfg.level not in (None, "") and int(cfg.level) in RETEST_LEVELS and self.platform_team is None:
            raise ValueError(f"level {int(cfg.level)} (the practice player, retest only) plays only in the match format")
        self.scripted = None
        self.walker_refused: dict = {}  # the refusals of the walking service (walker none)
        # the platform's safe action (sport.toml [safe_action.engineer]) per entrant robot: stands (on silence, STAND
        # issued) and parks (on exit); and the world steps in which FALCON had an entrant robot's legs, by why (the
        # placement's hold until the player's first command, the safe action, a side that left, the player's walk)
        self.entrant_robots = tuple(r for s in cfg.seats for r in self.seat_robots(s) if r not in plain)  # the FALCON-offered path (studies)
        self.safe_action = {"stands": {}, "parks": {}}
        self.falcon_steps = {r: dict.fromkeys(LEGS_CAUSES, 0) for r in self.entrant_robots}
        self.plain_steps = {r: dict.fromkeys(HOLD_CAUSES, 0) for r in plain}  # world steps on the plain hold
        self.plain_holds = {"exit": {}}  # the exit's plain holds per robot
        self.legs_cause = dict.fromkeys(self.entrant_robots, "placement")
        self.placed_seen = {r: self.w.placements[r] for r in self.entrant_robots}
        # core 0.4.7 (core/parity.py): the seat's timing the scripted team plays under (MatchConfig.timing, the Host's;
        # else sport.toml: L, the camera latency; core 0.5.0: no D)
        self.seat_timing = parity.seat_timing(cfg, DECL)
        if self.platform_team and live_service():
            self.prestart()

    def prestart(self):
        """The live match service (core.serve) builds the match while the seats prepare: the scripted team's brain
        starts now, on the platform side's CPUs (coach.brain_cpus), so its start-up (imports, the scene, the renderer)
        is over before the world runs (agent BJ, x1 2026-11-03: started at its first decision, on the world's CPUs, it
        stalled the world thread 100-170 ms at the match start, and its robots stood until it had started). A replay,
        core/local.py and the tests never start it here: their first decision does, as before."""
        if self.scripted is None:
            self.scripted = self._platform_team()
        self.scripted.prestart(self)

    def _platform_team(self):
        """The platform side's team B: the scripted team (coach.ScriptedTeam, levels 1-3), or at a retest-only level
        the practice player (PPTeam)."""
        # SEATVAR 11-11: on either team its players' random streams are keyed by its role, team B (the match format's
        # default arrangement), so a seat on team B meets the same opponent draws as a seat on team A
        if self.level in RETEST_LEVELS:
            return PPTeam(int(self.cfg.seed), self.platform_team, role="B")
        import coach  # lazy_private (sport.toml [package]): the official scripted team, never in a seat

        return coach.ScriptedTeam(self.level, int(self.cfg.seed), self.platform_team, self.seat_timing, role="B")

    @staticmethod
    def _level(cfg):
        """The scripted team's level: MatchConfig.level (RO_LEVEL), else the platform slot's (L1 ... L3), else
        DEFAULT_LEVEL."""
        lv = cfg.level
        if lv is None and cfg.platform:
            c = next(iter(cfg.platform.values()), None) or {}
            lv = str(c.get("level") or "").lstrip("L") or None
        lv = int(lv) if lv is not None else DEFAULT_LEVEL
        if lv not in LEVELS and lv not in RETEST_LEVELS:
            raise ValueError(f"opponent level must be one of {list(LEVELS)}")
        return lv

    @property
    def k(self):
        return self.w.k

    def robots_of(self, seat) -> tuple[str, ...]:
        """The robots of a seat, or of the platform side (format match: "opponent", team B; SEATVAR seat_side B: the
        seat team B's, the platform side team A's)."""
        if seat == OPP and self.platform_team:
            return W.TEAM_ROBOTS[self.platform_team]
        return self.seat_robots(seat)

    def seat_robots(self, seat) -> tuple[str, ...]:
        """The robots a seat commands (SEATVAR 11-11: a coach seat its team's three by team_of; else robots_of)."""
        t = self.team_of.get(seat)
        if t is not None and seat in W.TEAMS:
            return W.TEAM_ROBOTS[t]
        return robots_of(seat)

    def seat_team(self, seat) -> str:
        """The team a seat plays for (SEATVAR 11-11: team_of; a name outside the seats, as a robot's, its own letter)."""
        return self.team_of.get(seat) or str(seat)[0]

    def entities(self, seat):
        """What a seat commands (core: one act in flight per entity): its robots' numbers in their team."""
        return tuple(r[1] for r in self.robots_of(seat))

    def walker_offered(self, seat) -> bool:
        """Whether `seat`'s commands may use the walking service: the platform side always (the scripted team of the
        format match), an entrant seat unless the task's walker is "none" (task_walker)."""
        return seat == OPP or self.walker != "none" or (self.pp_team is not None and seat == self.pp_team)

    def own_state(self, seat, robot) -> dict:
        """`robot`'s own state as `seat` observes it (World.self_state); the walker field says whether the walking
        service is offered, and without it the walker's leg targets (FALCON's, computed in the shadow) are withheld:
        only whether it holds the robot standing (active) remains."""
        st = self.w.self_state(robot)
        if self.walker_offered(seat):
            st["walker"]["offered"] = True
        else:  # no walker at all for this robot (FALCON never runs for it)
            st["walker"] = {"name": "none", "active": False, "targets": None, "offered": False}
        return st

    def robot(self, seat, entity=None) -> str:
        rs = self.robots_of(seat)
        if not rs:
            raise Refused(f"seat {seat} has no robot")
        if entity is None or str(entity) == "":
            if len(rs) == 1:
                return rs[0]
            raise Refused(f"name the robot: entity one of {[r[1] for r in rs]} (your team's robot numbers)")
        for r in rs:
            if r[1] == str(entity):
                return r
        raise Refused(f"entity must be one of {[r[1] for r in rs]}")

    def side_of_team(self, team):
        seats = [s for s in self.cfg.seats if self.seat_team(s) == team]
        if not seats:
            return OPP
        sides = {self.cfg.side_of(s) for s in seats}
        return sides.pop() if len(sides) == 1 else team

    # ---------------------------------------------------------------- world
    def step(self):
        self._silence()
        self._count_falcon()
        n = len(self.w.events)
        self.w.advance()
        if self.w.done and self.scripted is not None:  # the scripted team's process ends with the match
            self.scripted.close()
        return self.w.events[n:]

    def _silence(self):
        """The safe action on silence (SILENCE_S, finish_then_ready): at the boundary of this step, after the
        commands due (a replay applies the same commands at the same steps, so it does the same)."""
        w = self.w
        if self.silence_k is None or w.stopped or w.done:
            return
        for seat, k0 in self.last_cmd_k.items():
            if w.k - k0 < self.silence_k or not self.walker_offered(seat):  # no walker: hold_last (nothing issued)
                continue
            for r in self.seat_robots(seat):
                if r not in self.stood[seat] and self._stand(r):
                    self.stood[seat].add(r)

    def _placed(self, r):
        """A new placement of entrant robot r (World.placements: a check ball, a get-up) since we last looked: FALCON
        holds it standing until the player's first command (the cause "placement")."""
        n = self.w.placements[r]
        if n != self.placed_seen[r]:
            self.placed_seen[r], self.legs_cause[r] = n, "placement"

    def _count_falcon(self):
        """The world step about to run: each entrant robot whose legs FALCON has, counted by why (falcon_legs_steps;
        the commands due and the safe action of this boundary already applied); each plain robot on the platform's
        plain hold (a group's plan is the platform's: from a placement until the player's commands replace it, or
        from the exit), by why (plain_hold_steps)."""
        w = self.w
        for r in self.entrant_robots:
            self._placed(r)
            if w.arbs[w.idx[r]].owner["legs"] == "walk":
                self.falcon_steps[r][self.legs_cause[r]] += 1
        for r, c in self.plain_steps.items():
            why = w.arbs[w.idx[r]].on_platform_hold()
            if why:
                c[why.split(":", 1)[1]] += 1

    def _stand(self, r) -> bool:
        """Robot r stood on the walking policy (True: done, or it stands already, or it is down: a fallen robot is
        stood up on the walking policy); False while the rows of its legs or waist still run (OpenArbiter: a plan's or
        a joints command's, the group the player's, "plan", with rows not yet started)."""
        w = self.w
        if w.fallen[r] is not None:
            return True
        arb = w.arbs[w.idx[r]]
        for g in ("legs", "waist"):
            p = arb.plans.get(g)
            if arb.owner[g] == "plan" and p is not None and p["i"] < len(p["Q"]):
                return False
        if arb.owner["legs"] == "walk" and not np.any(arb.cmd_req):
            return True
        w.command(r, dict(STAND))
        if r in self.legs_cause:  # an entrant robot: one use of the safe action (final_fields safe_action stands)
            self._placed(r)
            self.safe_action["stands"][r] = self.safe_action["stands"].get(r, 0) + 1
            self.legs_cause[r] = "safe_action"
        return True

    def state_digest(self):
        return self.w.state_sha()

    def schema(self, seat):
        return seat_schema(self.walker_offered(seat))

    def apply(self, seat, cmd):
        w = self.w
        if cmd.get("type") == "park":  # Match.failsafe (on_exit park): every robot of the seat stands, at once
            if w.stopped or w.done:
                return {"rejected": "the world is stopped"}  # the check ball places them standing anyway
            for r in self.seat_robots(seat):
                if (w.fallen[r] is None or w.rule_d) and r in self.plain_steps:  # every joint holds its last target by plain
                    arb = w.arbs[w.idx[r]]  # PD at the gains in force (no feed-forward, no walker; never zero torque)
                    arb.plain_hold(w.d, W.PLAIN_HOLD + ":exit", q=arb.q_b, gains=(arb.kp.copy(), arb.kd.copy()))
                    self.plain_holds["exit"][r] = self.plain_holds["exit"].get(r, 0) + 1
                elif w.fallen[r] is None:
                    w.command(r, dict(STAND))
                    if r in self.legs_cause:  # final_fields safe_action parks
                        self._placed(r)
                        self.safe_action["parks"][r] = self.safe_action["parks"].get(r, 0) + 1
                        self.legs_cause[r] = "exit"
            return {"parked": [int(r[1]) for r in self.seat_robots(seat)]}
        if seat in self.last_cmd_k:
            self.last_cmd_k[seat], self.stood[seat] = w.k, set()
        robot = self.robot(seat, cmd.get("entity"))
        if w.stopped or w.done:
            return {"rejected": "the world is stopped"}
        low = {k: v for k, v in cmd.items() if k not in ("entity", "late_steps", *parity.TIMING_KEYS)}
        why = w.why_not(robot, low)
        if why:
            return {"rejected": why}
        out = w.command(robot, low)
        if robot in self.legs_cause and "refused" not in out and (
            low.get("type") == "walk" or low.get("walk") is not None
            or (low.get("type") == "release" and low.get("group") == "legs")
        ):  # the player's own walk (a task with the walking service): FALCON has the legs at its request
            self._placed(robot)
            self.legs_cause[robot] = "player"
        return {"robot": int(robot[1]), **out}

    # ---------------------------------------------------------------- the platform side (format match)
    platform_side = OPP

    def platform_commands(self, k, wait=True):
        """Core 0.4.1: the scripted team's commands due at the boundary before step k (coach.ScriptedTeam: planned in
        its own process from snapshots, never on the world thread; recorded, so a replay applies them)."""
        if self.platform_team is None or self.w.done:
            if self.scripted is not None:
                self.scripted.close()
            return []
        if self.scripted is None:
            self.scripted = self._platform_team()
        return self.scripted.due(self, int(k), bool(wait))

    def lead_steps(self) -> int:
        """The steps from a scripted decision's snapshot to its effect: the scripted team's own steps (private)
        + the seat's L (core 0.5.0: no D; core/parity.py: its commands take effect L after its decision step, as a
        seat's act after its receipt)."""
        if self.level in RETEST_LEVELS:  # the practice player: decided on the state it answers (PPTeam)
            return self.seat_timing.lead()
        import coach

        return int(coach.LEAD_STEPS) + self.seat_timing.lead()

    def platform_parse(self, n, body):
        """A scripted robot's act through the entrant's action layer (the same shapes and checks); None if refused."""
        try:
            return parse_action(RobotLayer(), OPP, {**body, "entity": str(n)}, self, {})
        except Refused:
            return None

    def platform_frame(self):
        """This step's camera frame (core/parity.py PlatformLink.sense keeps it): the qpos the players' cameras draw."""
        return np.array(self.frame_qpos(), dtype=float, copy=True)

    def platform_snapshot(self, frame=None, frame_step=None, step=None) -> dict:
        """Under the world lock: what each scripted robot's player sees now (a team-format seat's observation of that
        robot: the state of now, state latency 0) and the frame its head camera delivers now (`frame`: the qpos of
        the step `frame_step`, the seat's camera latency older; core/parity.py), with the seat's frame stamps; no
        frame: no image (render None; the cameras of now only name them)."""
        w, team = self.w, self.platform_team
        extra = {"phase": "running", "world": "running", "step": w.k, "t_sim": w.k * self.dt, "done": False}
        robots = {int(r[1]): {"seat": r, **extra, **self.robot_view(team, r, OPP)} for r in W.TEAM_ROBOTS[team]}
        with self._kin_lock:
            d = self._kin_data(frame)
            cams = {int(r[1]): [head_camera(w.m, d, r)] for r in W.TEAM_ROBOTS[team]}
        if frame is None:
            return {"robots": robots, "render": None, "cams": cams, "frame": None}
        lat = self.seat_timing.latency("camera")
        k_out = int(w.k if step is None else step)
        fs = int(k_out if frame_step is None else frame_step)
        stamps = {"step": k_out, "latency_steps": lat, "delivered_step": k_out,
                  "frames": [{"source": "camera", "step": fs, "available_step": fs + lat, "late": False, "tile": 0}]}
        return {"robots": robots, "render": {"qpos": [float(x) for x in frame]}, "cams": cams, "frame": stamps}

    def platform_init(self) -> dict:
        """What the scripted team's process needs: the players' scene and renderer (its cameras are drawn as a
        player's) and each robot's team-format /spec."""
        from core.observe import players_scene

        team = self.platform_team
        return {
            "scene": players_scene(SPORT, os.path.join(HERE, "plugin.py"), self.cfg),
            "renderer": self.cfg.renderer or os.environ.get("RCB_RENDERER") or None,
            "specs": {int(r[1]): json.loads(json.dumps(SPORT.spec(self.cfg, r, self))) for r in W.TEAM_ROBOTS[team]},
        }

    def failsafe(self, seat, mode="park"):
        """eo-world/1 safe_action on_exit (sport.toml [safe_action.engineer] hold; any mode): the internal park command,
        which apply() carries out (the seat's robots hold every joint's last target by plain PD at the gains in force:
        never zero torque, no walker; a FALCON-offered study seat's robots stand on the walker); the Host applies and
        logs it as the seat's command row."""
        return dict(PARK)

    # ---------------------------------------------------------------- referee
    def phase(self):
        w = self.w
        if w.done:
            return Phase(FINISHED, reason=w.end_reason or "match_over")
        if w.stopped:  # D23: a stoppage beyond the reviewed ones (world.UNREVIEWED_RESTART "unit") has no review
            review = tuple(self.cfg.seats) if w.stopped.get("reviewed", True) else ()
            return Phase(UNIT_OVER, review=review, reason=w.stopped["kind"])
        return Phase(PLAYING)

    def resume(self):
        self.w.resume()

    def unit(self):
        return self.w.units

    def forfeit(self, seat, why):
        self.forfeited = (seat, why)
        return False

    def scores(self):
        return {self.side_of_team(t): self.w.score[t] for t in W.TEAMS}

    def tiebreaks(self):
        """The world's winner rule, named (sport.toml [tiebreaks] order): more points when the game ends (after its
        16th check ball, D2, or at the world-time cap, D23) -> the seeded fair coin toss, the last resort for a level
        score (also 0 : 0; the world's end_reason "coin_toss", final_fields level_score: analyses and the screening
        count it as a draw). "points" returns None on a level score and sport.toml [tiebreaks] draw_after = "points"
        (core 0.5.2, the owner 2026-10-31): in a fixture that allows a draw (MatchConfig.draws; the world's draws) the
        core ends such a match as a draw (core/outcome.decide never asks the coin; the world tosses none: end_reason
        "draw", winner None)."""

        def points(m):
            w = m.w
            if not w.done or w.score["A"] == w.score["B"]:
                return None
            return m.side_of_team(max(W.TEAMS, key=lambda t: w.score[t]))

        return [
            ("points", points),
            ("coin_toss", lambda m: m.side_of_team(m.w.winner) if m.w.done else None),
        ]

    def level_end(self):
        """The record of a game that ended level (None otherwise): the score, when (after the 16th check ball,
        "check_balls", or at the world-time cap, "time_cap"), what decided the result (draw: the fixture allows one;
        coin_toss: the last resort, with its winner). Analyses count such a game as level, never as a win."""
        w = self.w
        if not w.done or w.end_reason not in ("coin_toss", "draw"):
            return None
        end = w.stops[-1] if w.stops and w.stops[-1].get("kind") == "end" else {}
        return {"score": {self.side_of_team(t): w.score[t] for t in W.TEAMS}, "after": end.get("after"),
                "result": w.end_reason,
                "coin_toss_winner": self.side_of_team(w.winner) if w.end_reason == "coin_toss" else None}

    def ranking(self):
        if not self.w.done:
            return None
        win = self.w.winner  # (None: a draw, the seats in their order)
        return [s for s in self.cfg.seats if self.seat_team(s) == win] + \
            [s for s in self.cfg.seats if self.seat_team(s) != win]

    # ---------------------------------------------------------------- observation
    def rname(self, team, robot):
        return ("us" if robot[0] == team else "them") + robot[1]

    def events_for(self, team):
        """The referee's events of the current unit as the team sees them: its own robots' private events only;
        robots as us1 / them2, teams as us / them."""
        w = self.w
        stops = w.unit_stops()  # D23: a stoppage restarted at once does not end the unit
        if w.stopped or w.done:  # the unit that just ended (a stoppage and the cap's end in one step: one unit)
            stops = [s for s in stops[:-1] if s["k"] < stops[-1]["k"]]
        k0 = stops[-1]["k"] if stops else -1
        out = []
        for e in w.events:
            if e["k"] <= k0:
                continue
            if e["ev"] in PRIVATE_EVENTS and not (e.get("robot") or "?")[0] == team:
                continue
            e2 = {}
            for key, v in e.items():
                if key in ("robot", "fouled", "victim") and isinstance(v, str) and v in W.ROBOTS:
                    v = self.rname(team, v)
                elif key in ("team", "restart", "winner") and v in W.TEAMS:
                    v = "us" if v == team else "them"
                elif key == "score" and isinstance(v, dict):
                    v = {"us": v[team], "them": v[W.OTHER[team]]}
                elif key in ("at",):
                    continue
                e2[key] = v
            out.append(e2)
        return out[-30:]

    def robot_view(self, team, robot, seat=None) -> dict:
        """A team-format seat's observation of `robot` (its own state, the referee's information, the team's events);
        `seat`: whose (default the robot's own seat; OPP: the scripted team's player of that robot)."""
        w = self.w
        return {
            "team": team,
            "your_robot": int(robot[1]),
            "t": round(w.t(), 3),
            "step": w.k,
            "stoppages": len(w.stops),
            "referee": w.referee(team),
            "robot": self.own_state(robot if seat is None else seat, robot),
            "events": self.events_for(team),
        }

    def observe(self, seat, query=None, team=None):
        """`team`: the team observed (SEATVAR 11-11; PPTeam names its own team); default the seat's (seat_team)."""
        w = self.w
        team = team or self.seat_team(seat)
        if seat in W.TEAMS:  # a coach seat: its three robots' own states
            out = {
                "team": team,
                "your_robots": [int(r[1]) for r in W.TEAM_ROBOTS[team]],
                "t": round(w.t(), 3),
                "step": w.k,
                "stoppages": len(w.stops),
                "referee": w.referee(team),
                "robots": {r[1]: self.own_state(seat, r) for r in W.TEAM_ROBOTS[team]},
                "events": self.events_for(team),
            }
        else:
            out = self.robot_view(team, self.robot(seat))
        if w.stopped:
            st = w.stopped
            out["stoppage"] = {
                "kind": st["kind"],
                "why": st.get("why"),
                "score": {"us": st["score"][team], "them": st["score"][W.OTHER[team]]},
                "ball_to": "us" if st["restart"] == team else "them",  # the next check ball's team (D2)
                "replay": bool(st.get("replay")),  # a foul on the team of this check ball: it is played again
                "check_ball": st.get("check_ball"),  # the next one's number (of 16)
                **({"penalty_points": st["penalty"]} if st.get("penalty") else {}),
                **({"robot": self.rname(team, st["robot"])} if st.get("robot") else {}),
            }
        if self.pp_team is not None and seat == self.pp_team and self.pp_mode() == "truth":
            import devworld  # practice only (declared: sport.toml [devworld.practice_player] truth_state): the

            out["referee"] = dict(out["referee"], practice_truth=devworld.pp_truth(w))  # practice player's seat
        if w.done:
            out["result"] = {
                "score": {"us": w.score[team], "them": w.score[W.OTHER[team]]},
                "winner": None if w.winner is None else "us" if w.winner == team else "them",  # None: a draw
                "how": w.end_reason,  # check_balls, time_cap; a level score: coin_toss, or draw (a fixture with draws)
            }
        return out

    def pp_mode(self):
        """The practice player's mode in its practice world (devworld.PP_MODES), else None."""
        import devworld

        return devworld.pp_mode(self.cfg)

    def frame_qpos(self):
        w = self.w
        if (w.stopped or w.done) and w.review_hist:
            return w.review_hist[-1]["qpos"]
        return w.d.qpos

    def _kin_data(self, qpos=None):
        """Our own MjData at the frame the cameras show (default: now; the world's MjData is never touched); hold
        _kin_lock."""
        import mujoco

        if self._kin is None:
            self._kin = mujoco.MjData(self.w.m)
        d = self._kin
        d.qpos[:] = self.frame_qpos() if qpos is None else qpos
        mujoco.mj_kinematics(self.w.m, d)
        mujoco.mj_camlight(self.w.m, d)
        return d

    def cameras(self, seat, query=None):
        """Each own robot's head camera: a robot seat's "head", a coach seat's head1, head2, head3 (robots 1-3)."""
        with self._kin_lock:
            d = self._kin_data()
            if seat in W.TEAMS:
                return [head_camera(self.w.m, d, r, f"{CAMERA['name']}{r[1]}") for r in self.seat_robots(seat)]
            return [head_camera(self.w.m, d, self.robot(seat))]

    def render_state(self):
        return {"qpos": [float(x) for x in self.frame_qpos()]}

    def broadcast_frame(self):
        w = self.w
        return {
            "q": [round(float(x), 5) for x in w.d.qpos],
            "score": dict(w.score),
            "check_ball": f"{min(w.played + 1, W.GAME_UNITS)}/{W.GAME_UNITS}",
            "clock": round(w.clock(), 2),
            "shot_clock": round(w.shot_clock(), 2),
        }

    def final_fields(self):
        w = self.w
        out = {
            "first": w.first,
            "check_balls": {"played": w.played, "of": W.GAME_UNITS, "replays": w.replays},  # D2
            "score": dict(w.score),
            # check_balls (all 16 played), time_cap (D23); a level score: coin_toss, or draw (a fixture with draws)
            "end_reason": w.end_reason,
            # a level score at the end: a draw for analyses and the screening (neither side won), whether the seeded
            # coin toss (the last resort) decided the result or the fixture allowed a draw (core 0.5.2 draw_after)
            "level_score": w.end_reason in ("coin_toss", "draw"),
            "level_end": self.level_end(),
            "team_fouls": dict(w.team_fouls),  # D6: from the 7th each foul gives the fouled team a point
            "penalty_points": dict(w.penalty_points),
            "summary": w.summary(),
            "world_revision": REVISION,
            "format": self.cfg.format,
            "level": self.level,
            "refused_commands": dict(w.refusals),
            "walker_usage": {r: w.walker_usage(i) for i, r in enumerate(w.robots)},  # recorded, not scored
            # the task's walking service for the entrants (task_walker) and their refused walker commands per robot
            # (without it, walker_usage counts only the platform's standing: placements, the safe action, on exit)
            "walker": {"entrants": self.walker, "from": self.walker_from},
            "walker_refused": dict(sorted(self.walker_refused.items())),
            # the platform's safe action per entrant robot (stands: a silent seat's robots stood on FALCON after
            # SILENCE_S; parks: a side that left) and the world steps in which FALCON had each entrant robot's legs, by
            # why (placement: from a placement to the player's first command; safe_action; exit; player: its walk)
            "safe_action": {"stands": dict(sorted(self.safe_action["stands"].items())),
                            "parks": dict(sorted(self.safe_action["parks"].items())), "silence_s": SILENCE_S},
            "falcon_legs_steps": {r: dict(v) for r, v in sorted(self.falcon_steps.items())},  # FALCON-offered seats
            # the world steps each seat robot spent on the platform's plain-PD hold (no FALCON), by
            # why: placement (a placement or a get-up, until the player's commands replace the hold), exit; and the
            # exit's holds; walker_usage shows FALCON's share (0 for these robots)
            "plain_hold_steps": {r: dict(v) for r, v in sorted(self.plain_steps.items())},
            "plain_holds": {"exit": dict(sorted(self.plain_holds["exit"].items()))},
            # falls rule D ([modes.low] fall_rule): nobody lifts a fallen robot during live play (either team);
            # per robot: got_up = times it got up by itself, down_s = world time spent down before that or the next
            # check ball (falls: stats)
            **({"getting_up": {r: {"got_up": w.getups[r], "down_s": round(w.down_k[r] * W.CONTROL_DT, 2)}
                               for r in w.robots}} if w.rule_d else {}),
            "saturation": {r: w.saturation(i) for i, r in enumerate(w.robots)},
            "forfeit": None
            if not self.forfeited
            else {"seat": self.forfeited[0], "team": self.seat_team(self.forfeited[0]), "why": self.forfeited[1]},
        }
        return out


class PPTeam:
    """A retest-only platform level (RETEST_LEVELS; the growth re-test, never a task level): the match format's team B
    played by the practice player (practice_player/team.py PracticeTeam, its default mode truth) as it plays a practice
    world: team B's coach-seat observation (BasketballMatch.observe("B"): its robots' states, the referee, its team's
    events) with the ball's true state as the referee's practice_truth (devworld.pp_truth, its declared truth_state), no
    images; a decision every PP_EVERY world steps (k a multiple of it, as a practice world times it) while a unit is in
    play and none is in flight; its act (one a decision, naming its robot) through the seat's action layer
    (platform_parse) at the boundary of the state it answers (decided_step = that step: its commands take effect the
    seat's L after it, core/acts.py; a practice world's timing). Its robots walk on FALCON (the platform side's, as the
    scripted team's). It decides in a thread of its own (off the world thread); wait=False (real time): a decision not
    ready yet takes effect when it is (late_steps). Same interface as coach.ScriptedTeam."""

    def __init__(self, seed, team="B", role=None):
        self.seed, self.team = int(seed), team
        self.role = team if role is None else role  # SEATVAR 11-11: its player's seat name (its random streams' key)
        self.p, self.ex, self.jobs = None, None, []
        self.timing = {"jobs": 0, "late": 0, "late_steps_max": 0, "dropped": 0, "refused": 0, "errors": 0}

    def _start(self, match):
        """Its thread and its practice player, loaded by path from the simulator directory (practice_player/)."""
        if self.ex is None:
            import concurrent.futures as cf

            self.ex = cf.ThreadPoolExecutor(1, thread_name_prefix="practice-player")
            spec = json.loads(json.dumps(SPORT.spec(match.cfg, self.team, match, team=self.team), default=float))
            spec.update(practice_player={"mode": "truth"}, action={"layer_delay_steps": int(match.seat_timing.lead())})
            self.ready = self.ex.submit(self._load, spec)
        return self.ready

    def _load(self, spec):
        import importlib.util
        import sys

        f = os.path.join(PP_DIR, "team.py")
        if not os.path.isfile(f):
            raise RuntimeError(f"level {RETEST_LEVELS}: the practice player is not in the simulator directory ({f})")
        if PP_DIR not in sys.path:
            sys.path.append(PP_DIR)  # its own modules (levels.py, reference_play.py)
        sp = importlib.util.spec_from_file_location("basketball3x3_practice_team", f)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        self.p = mod.PracticeTeam(spec, self.role, self.seed)

    def view(self, match, k):
        """Team B's view as a practice world gives it (core/practice.py pp_view): its observation with the true ball."""
        import devworld

        st = match.observe(self.team, team=self.team)
        st["referee"] = dict(st["referee"], practice_truth=devworld.pp_truth(match.w))
        st = {"seat": self.team, "phase": "running", "world": "running", "step": int(k), "t_sim": k * match.dt,
              "done": False, **st}
        return {"state": json.loads(json.dumps(st, default=float)), "observation": {}}

    def due(self, match, k, wait):
        out = []
        playing = match.phase().state == "playing"
        if playing and not self.jobs and int(k) % PP_EVERY == 0:
            ready = self._start(match)
            if wait or ready.done():
                if wait:
                    ready.result()  # (a start that failed raises here)
                if ready.exception() is None:
                    view = self.view(match, k)
                    self.timing["jobs"] += 1
                    self.jobs.append({"k": int(k), "unit": match.unit(), "fut": self.ex.submit(self.p.act, view)})
                else:
                    self.timing["errors"] += 1
        while self.jobs:
            job = self.jobs[0]
            if job["unit"] != match.unit():
                self.jobs.pop(0)
                self.timing["dropped"] += 1
                continue
            if not job["fut"].done() and not wait:
                break
            self.jobs.pop(0)
            try:
                body = job["fut"].result()
            except Exception:  # noqa: BLE001 - real time: a failed decision is none (counted), the world goes on
                if wait:
                    raise
                self.timing["errors"] += 1
                body = None
            if not isinstance(body, dict):
                continue
            late = int(k) - job["k"]
            n = body.get("entity", body.get("robot"))
            cmd = None if n is None else match.platform_parse(n, {x: v for x, v in body.items() if x != "robot"})
            if cmd is None:
                self.timing["refused"] += 1
                continue
            if late > 0:
                self.timing["late"] += 1
                self.timing["late_steps_max"] = max(self.timing["late_steps_max"], late)
            out.append((match.platform_side, {**cmd, **({"late_steps": late} if late > 0 else {}),
                                              "decided_step": job["k"], "info_steps": {"state": job["k"]}}))
        return out

    def prestart(self, match):
        self._start(match)

    def close(self):
        if self.ex is not None:
            close = getattr(self.p, "close", None)
            if callable(close):
                close()
            self.ex.shutdown(wait=False)
            self.ex = None


def _rows(name, v, n_cols, maxn=300):
    if not isinstance(v, list) or not 1 <= len(v) <= maxn:
        raise Refused(f"{name}: 1..{maxn} rows")
    for r in v:
        if not isinstance(r, list) or len(r) != n_cols:
            raise Refused(f"{name}: every row has {n_cols} numbers (the groups' joints)")
    return v


def _numbers(name, v):
    """v as finite floats (a number, a list or rows: its shape kept), or Refused (400)."""
    if isinstance(v, bool):
        raise Refused(f"{name} must be numbers")
    try:
        a = np.asarray(v, float)
    except (TypeError, ValueError):
        raise Refused(f"{name} must be numbers") from None
    if a.ndim > 2 or not np.isfinite(a).all():
        raise Refused(f"{name} must be finite numbers, a list or rows of them")
    return a


def _joint_rows(name, v, widths=(29, 17), maxn=300):
    """A joints command's q / qd / tau: one row or 1..maxn rows of one of `widths` numbers."""
    a = _numbers(name, v)
    rows = a[None] if a.ndim == 1 else a
    if a.ndim == 0 or rows.shape[1] not in widths or not 1 <= len(rows) <= maxn:
        raise Refused(f"{name}: one row or 1..{maxn} rows of {' or '.join(map(str, widths))} joint values "
                      "(all 29, or the 17 of the waist and the arms)")
    return a.tolist()


def _grip(g):
    """A plan's or a joints command's hand events, checked: [[t_s (0..3), left|right|both, open|close], ...]."""
    if not isinstance(g, list) or len(g) > 20:
        raise Refused("grip: a list of at most 20 [t_s, hand, state] events")
    out = []
    for e in g:
        if not (
            isinstance(e, list)
            and len(e) == 3
            and isinstance(e[0], (int, float))
            and not isinstance(e[0], bool)
            and 0 <= e[0] <= 3.0
            and e[1] in ("left", "right", "both")
            and e[2] in ("open", "close")
        ):
            raise Refused("grip events are [t_s (0..3), left|right|both, open|close]")
        out.append([round(float(e[0]), 3), e[1], e[2]])
    return out


class RobotLayer(SchemaLayer):
    """The low level: one robot's command (joints, walk, plan, release, grip), checked here for shape (400); the real
    limits are applied by the library's open-control arbiter when the command takes effect: a joints command's targets
    saturated at the joint ranges and speed limits (counted), a plan refused beyond them ({"refused": reason}, nothing
    changes), the gains within the body's caps. A fallen robot's commands are refused (409). A coach seat's act names
    its robot ("entity", or "robot" as an alias): one of its own team's."""

    def schema(self, match, seat):
        offered = getattr(match, "walker_offered", None)  # (the evaluator's solo world: the sport's walker)
        return seat_schema(offered is None or offered(seat))

    def parse(self, seat, body, match, ctx):
        if not isinstance(body, dict) or body.get("type") not in SCHEMA:
            raise Refused(f"type must be one of {list(SCHEMA)}")
        t = body["type"]
        extra = set(body) - set(SCHEMA[t]) - {"type", "entity", "robot"}
        if extra:
            raise Refused(f"unknown field(s) {sorted(extra)} for {t}")
        cmd = {"type": t}
        if t == "walk":
            if "v" not in body:
                raise Refused("walk needs v")
            v = _numbers("v", body["v"])
            if v.shape != (3,):
                raise Refused("v must be [vx, vy, wz]")
            cmd["v"] = [round(float(x), 4) for x in v]
        elif t == "joints":
            if "q" not in body and "walk" not in body:
                raise Refused("joints needs q, walk or both")
            if "q" in body:
                cmd["q"] = _joint_rows("q", body["q"])
                width = np.shape(cmd["q"])[-1]
                for k in ("qd", "tau"):
                    if body.get(k) is not None:
                        cmd[k] = _joint_rows(k, body[k], widths=(width,))
                for k in ("kp", "kd"):
                    if body.get(k) is not None:
                        g = _numbers(k, body[k])
                        if g.ndim > 1 or (g.ndim == 1 and len(g) != width):
                            raise Refused(f"{k}: one number or one per column of q ({width})")
                        cmd[k] = g.tolist()
            elif any(body.get(k) is not None for k in ("qd", "tau", "kp", "kd")):
                raise Refused("qd, tau, kp and kd go with q")
            if body.get("walk") is not None:
                w = _numbers("walk", body["walk"])
                if w.shape != (3,):
                    raise Refused("walk must be [vx, vy, wz]")
                cmd["walk"] = [round(float(x), 4) for x in w]
            if body.get("grip") is not None:
                cmd["grip"] = _grip(body["grip"])
        elif t == "plan":
            groups = body.get("groups")
            if (
                not isinstance(groups, list)
                or not groups
                or any(g not in GROUP_N for g in groups)
                or len(set(groups)) != len(groups)
                or groups != sorted(groups, key=list(GROUP_N).index)
            ):
                raise Refused("groups: some of legs, waist, arms, in that order")
            n = sum(GROUP_N[g] for g in groups)
            cmd["groups"] = list(groups)
            cmd["q"] = _rows("q", body.get("q"), n)
            for k in ("qd", "tau"):
                if body.get(k) is not None:
                    cmd[k] = _rows(k, body[k], n)
                    if len(cmd[k]) != len(cmd["q"]):
                        raise Refused(f"{k} needs as many rows as q")
            for k in ("kp", "kd"):
                v = body.get(k)
                if v is None:
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    cmd[k] = float(v)
                elif isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) for x in v):
                    cmd[k] = [float(x) for x in v]
                else:
                    raise Refused(f"{k}: a number or one per joint ({n})")
            if body.get("grip") is not None:
                cmd["grip"] = _grip(body["grip"])
        elif t == "release":
            if body.get("group") not in GROUP_N:
                raise Refused("release needs group: legs, waist or arms")
            cmd["group"] = body["group"]
        elif t == "grip":
            for side in ("left", "right"):
                if side in body:
                    if body[side] not in ("open", "close"):
                        raise Refused(f"{side}: open or close")
                    cmd[side] = body[side]
            if len(cmd) == 1:
                raise Refused("grip needs left and/or right")
        ent = body.get("entity", body.get("robot"))
        if "entity" in body and "robot" in body and str(body["entity"]) != str(body["robot"]):
            raise Refused("robot and entity disagree")
        robot = match.robot(seat) if ent is None else match.robot(seat, str(ent))  # (the evaluator's solo world has
        if ent is not None or len(getattr(match, "entities", lambda s: ())(seat)) > 1:  # robot(seat) only)
            cmd["entity"] = robot[1]  # a coach seat's act names its robot (the core's admission key)
        offered = getattr(match, "walker_offered", None)  # (the evaluator's solo world: the sport's walker)
        if offered is not None and not offered(seat) and (t == "walk" or "walk" in cmd or t == "release"):
            refused = getattr(match, "walker_refused", None)
            if refused is not None:
                refused[robot] = refused.get(robot, 0) + 1
            raise Refused(NO_WALKER)
        why = match.w.why_not(robot, cmd)
        if why:
            raise Refused(why, 409)
        return cmd

    def reply(self, seat, cmd, info, match):
        return info


class ThrowLayer(SchemaLayer):
    """The throw skill's request schema (skill_api.py THROW): the high level of this sport is not published (sport.toml
    [modes] action_levels = ["low"]: no skill is given; a throw of the player's own is the optional, unscored
    diagnostic); the layer exists so that the post-match evaluator can check that the contract is one schema
    (framework/skilleval/evaluate.py --checks)."""

    level = "high"

    def schema(self, match, seat):
        return THROW_CONTRACT.request_schema()

    def parse(self, seat, body, match, ctx):
        raise Refused("basketball3x3 publishes the Engineer track only (open joint-level control): no skill is given")


def scene_xml(fmt="team", lod="25k", robots=W.ROBOTS):
    """The format's model as MJCF text (the renderer compiles its own copy; the players' meshes: bodies 25k); robots:
    the world's (a practice world against nobody builds your team only: devworld.robots)."""
    return W.scene_xml(robots, lod=lod)


def live_service() -> bool:
    """This process is the live match service (python -m core.serve: core/launch.py starts it), not a replay
    (core.episode), core/local.py, the practice service or a test."""
    import sys

    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return getattr(spec, "name", None) == "core.serve"


class Basketball3x3:
    name, protocol, revision, source_dirs, workers = "basketball3x3", "realtime", REVISION, [HERE], ("render",)

    def build(self, cfg):
        return BasketballMatch(cfg)

    def action_layer(self, level):
        if level == "high":
            return ThrowLayer()
        if level != "low":
            raise ValueError("basketball3x3 has the low level (and the throw contract's schema as 'high')")
        return RobotLayer()

    def scene(self, cfg):
        from renderers.base import Scene

        if (cfg.params or {}).get("practice"):
            import devworld

            return Scene(xml=scene_xml(cfg.format, robots=devworld.robots(cfg)))
        return Scene(xml=scene_xml(cfg.format))

    def spec(self, cfg, seat, m, team=None):
        # SEATVAR 11-11: the seat's team (BasketballMatch.seat_team: seat_side in the match format); `team`: named by
        # the caller (PPTeam, the platform's practice player, names its own team)
        team = team or (m.seat_team(seat) if hasattr(m, "seat_team") else seat[0])
        w = m.w
        lo = DECL["modes"]["low"]
        cam = head_camera_intrinsics()
        coach = seat in W.TEAMS  # formats match and duel: the seat commands its team's three robots
        who = {"your_robots": [int(r[1]) for r in W.TEAM_ROBOTS[team]]} if coach else {"your_robot": int(m.robot(seat)[1])}
        if m.platform_team and team != m.platform_team:
            opp = (
                f"the platform's scripted team (level {m.level} of {list(LEVELS)}): three robots like yours on the same "
                "joint interface, each played on its own head camera and its own state (as a team-format player)"
            )
        elif m.practice:  # a practice world (devworld.py)
            opp = {"none": "nobody (practice): your team alone on the court, every check ball yours",
                   "practice_player": "the practice player (practice, a non-official tier above the official levels): "
                                      "level 3's players without the scripted team's handicaps, on its own side's true "
                                      "ball position, its robots walking on FALCON's released policy, the platform's",
                   "self": "your own other seat (practice: both teams yours)"}.get(m.practice, "practice")
        else:
            opp = "another player's team (one seat commanding its three robots)" if coach else "another team of players"
        # the task's walking service (task_walker); the scripted team's robots (platform_init) always have it
        getw = getattr(m, "walker_offered", None)
        offered = getw is None or getw(OPP if m.platform_team and team == m.platform_team else seat)
        walker = (
            "the optional walking service: FALCON's released policy on the legs (" + W.WALKER + "), its use recorded "
            "(walker_usage, not scored)"
            if offered
            else "nothing is given for your robots: no walking, balance, hold or get-up controller, not even at a "
            "placement; your commands drive every joint. At every check ball (the start and every stoppage's restart) "
            "the referee places all six robots standing and holds every joint of yours where it put it by plain joint "
            "PD at the default gains (no gravity compensation, no balance term; the legs at Unitree's deployment PD, "
            "the waist and the arms at Unitree's walking-deployment gains: robot placement_hold) until your commands "
            "replace it; with that hold alone a placed G1 sinks and falls in about 1.1-1.3 s. " + (
                "Falls (rule D): during live play nobody lifts a fallen robot, yours or the scripted team's; a fallen "
                f"robot of yours stays yours (your commands keep running; it is up again when its pelvis is at least "
                f"{W.UP_Z:g} m high, its trunk within {math.degrees(W.UP_TILT):.0f} degrees of vertical and no body "
                "link touches the floor) or stays down until the next check ball"
                if m.w.rule_d else
                f"Falls: a fallen robot is stood up where it lies {W.GETUP_S:g} s later and held there by the same "
                "plain PD"
            ) + ". "
            "Silent, your robots keep the commands in force; if your side leaves, every joint holds its last target "
            "by plain PD. The scripted team (format match) walks on FALCON's released policy, the platform's"
        )
        out = {
            "team": team,
            **who,
            "mode": (
                '3v3, your seat commands your team\'s three robots: every act names its robot, "entity": "1" | "2" | '
                '"3" (one act in flight per robot; a batch {"acts": [...]} sends several at once); the observation\'s '
                '"robots" holds each one\'s state, its image one head-camera tile per robot (head1, head2, head3)'
                if coach
                else "3v3, one robot per seat"
            ),
            "act": (
                (
                    '{"type": "joints", "q": 29 or 17 targets (one row or rows), "walk": [vx, vy, wz], "qd": .., '
                    '"tau": .., "kp": .., "kd": .., "grip": [[t_s, hand, state]]} | {"type": "walk", "v": [vx, vy, wz]} | '
                    '{"type": "plan", "groups": [...], "q": rows, "qd": rows, "tau": rows, "kp": .., "kd": .., '
                    '"grip": [[t_s, hand, state]]} | {"type": "release", "group": G} | '
                    if offered else
                    '{"type": "joints", "q": 29 or 17 targets (one row or rows), "qd": .., "tau": .., "kp": .., '
                    '"kd": .., "grip": [[t_s, hand, state]]} | {"type": "plan", "groups": [...], "q": rows, '
                    '"qd": rows, "tau": rows, "kp": .., "kd": .., "grip": [[t_s, hand, state]]} | '
                )
                + '{"type": "grip", "left": open|close, "right": open|close}'
                + "; " + REQUEST_DOC
            ),
            "request_max_bytes": REQUEST_MAX_BYTES,
            "simulator": "mujoco 3.3.7; the robot library's Unitree G1 (bodies/unitree_g1 " + W.B.revision + ", 29 "
            "DOF), every motor torque through the library's output stage (Unitree's motor curves, the "
            "URDF effort); every joint through the library's open-control arbiter (bodies/control/opencontrol.py: "
            "joint targets saturated at the real joint ranges and speed limits, plans refused beyond them, any gains "
            ">= 0 as the real LowCmd takes them, a kp above the simulator's numerical-stability bound clipped); "
            + walker,
            "open_control": {**open_control_spec(m), "walker_offered": offered, "walker_rule": walker},
            "match": {
                "players_per_team": 3,
                "check_balls": W.GAME_UNITS,  # D2: the game, 8 for each team in turn, the first team's first
                "check_balls_per_team": W.GAME_UNITS // 2,
                "end": f"after the {W.GAME_UNITS}th check ball: more points wins; a level score (also 0 : 0) is a "
                "draw where this fixture allows one (result.draws), otherwise the seeded fair coin toss decides it "
                "(the last resort); a match that reaches world_time_cap_s first ends there by the same rule",
                "team_foul_penalty_from": W.TEAM_FOUL_PENALTY,  # D6: from a team's 7th foul each gives a point
                "team_foul_penalty_points": W.PENALTY_POINTS,
                "shot_clock_s": W.SHOT_CLOCK_S,
                "check_ball_live_s": W.CHECK["live_s"],
                "reviewed_stoppages_max": W.MAX_REVIEWED_STOPS,  # D23: every later stoppage restarts at once
                "world_time_cap_s": W.TIME_CAP_S,  # D23: the match ends here (points, then a draw or the coin toss)
                "first_possession": "us" if m.first == team else "them",  # the first check ball
                "opponent": opp,
                "world_step_s": W.CONTROL_DT,
            },
            "frame": "the court's frame, the same for both teams (one basket): origin on the floor under the ring's "
            "centre, +x from the baseline into the court, +y to the left when facing +x, z up; yaw "
            "counter-clockwise from +x",
            "court": dict(
                baseline_x_m=round(C.BASE_X, 4),
                top_x_m=round(C.TOP_X, 4),
                half_width_m=C.HALF_W,
                arc_radius_m=C.ARC_R,
                arc_side_y_m=C.ARC_SIDE_Y,
                free_throw_x_m=round(C.FT_X, 4),
                lane_half_width_m=C.LANE_HALF,
                no_charge_radius_m=C.NOCHARGE_R,
                size="FIBA 3x3: the official half court, 15 x 11 m",
            ),
            "hoop": dict(
                ring_centre_xy_m=[0.0, 0.0],
                ring_height_m=C.RIM_Z,
                ring_inner_radius_m=C.RIM_R,
                backboard_front_x_m=round(C.BOARD_X, 4),
                backboard_size_m=[2 * C.BOARD_HALF[0], 2 * C.BOARD_HALF[1]],
                backboard_lower_edge_m=round(C.BOARD_Z0, 4),
                net_length_m=C.NET_DEPTH,
            ),
            "ball": dict(
                radius_m=C.BALL_R,
                mass_kg=C.BALL_KG,
                air_density=C.AIR_RHO,
                drag_coefficient=C.BALL_CD,
                magnus_k=C.MAGNUS_K,
                colour="orange",
                restitution_floor=0.80,  # FIBA's 2024 drop test (court.SOLREF_FLOOR; tests C1)
                restitution_board=0.76,  # FIBA: at least 50 % rebound height from 1.8 m (court.SOLREF_BOARD; C2)
                restitution_ring=0.65,  # an estimate (court.SOLREF_RIM; C2)
                restitution_robot=0.7,  # an estimate: 0.68 off the torso, 0.76 off a hand's box (court.SOLREF_BALL; C3)
                contact_friction=C.PAIR_FRICTION[0],  # the floor, the ring, the board (court.SOLREF_FRICTION; C1)
                rolling_deceleration_mps2=C.ROLL_DECEL,
            ),
            "robot": ROBOT_SPEC,
            "camera": cam,
            "check_ball": {
                "holder_distance_m": list(W.CHECK["holder_r"]),
                "holder_angle_rad": W.CHECK["holder_angle"],
                "holder_facing_jitter_rad": W.CHECK["holder_yaw"],
                "mates_xy_m": [list(x) for x in W.CHECK["mates"]],
                "defence": f"its robot 1 {W.CHECK['guard_ahead']:.1f} m in front of the holder, towards the ring; "
                "the others at "
                + str([list(x) for x in W.CHECK["guards"]]),
                "jitter_m": W.CHECK["jitter"],
                "holder_pose": "robot 1 of the team with the ball, on a seeded spot "
                f"{W.CHECK['holder_r'][0]:.2f}-{W.CHECK['holder_r'][1]:.2f} m from the ring (holder_distance_m: "
                f"{W.CHECK['holder_r'][0] - C.ARC_R:.2f}-{W.CHECK['holder_r'][1] - C.ARC_R:.2f} m behind the arc; "
                "low-11), its right arm in "
                "carry_right_arm, the ball in its closed right hand",
            },
            "rules": {
                "two_point": "a field goal counts 2 when the shooter's pelvis is outside the arc at the release",
                "clear": "after the defence gains the ball, it must be taken out beyond the arc (the holder's "
                "pelvis) before a basket counts",
                "check_balls": f"the game is {W.GAME_UNITS} check balls, {W.GAME_UNITS // 2} for each team in turn (the "
                "first: first_possession): each starts with its team's check ball and ends at a made basket (by either "
                "team) or at a stoppage (a violation, the shot clock's included, out of bounds, a held ball, a foul); "
                "the next one is the other team's, whoever caused the end; a foul by the other team on the team whose "
                "check ball it is (or a double foul while that team had the ball) replays it, not counted; within a "
                "check ball play is live: a steal or a defensive rebound plays on, and its basket counts (once "
                "cleared) and ends the check ball (D2)",
                "after_a_basket": "the check ball ends at once: nobody takes the ball under the ring, and the next "
                "check ball is placed (D2, D5)",
                "fouls": f"pushing and contact with the ball's holder (D6), judged on the approaches before the "
                f"impact: each robot's mean pelvis velocity towards the other over the {W.PUSH_PRE_S} s before the "
                f"pair's contact (a pair's contacts each within {W.PUSH_WINDOW_S} s of the last are one chain, each "
                f"impact of it after {W.PUSH_PRE_S} s apart measured anew; a robot's motion within {W.PUSH_SETTLE_S} s "
                "of its placement by the referee counts as none, and a fallen robot's, lying until it is stood up, "
                "too). The ball's holder (holding the ball at the start or the end of the contact's world step) is "
                f"fouled at a contact when the opponent came towards it faster than {W.PUSH_MOVING_V} m/s (a standing "
                "robot's sway is below it), whatever its own speed and whether or not anyone falls: called at the "
                "contact, once per impact (a body that knocks the held ball loose before it touches the holder "
                "touches a robot no longer holding it, unless that body is down or not upright and moves into the "
                "ball: D25 below; no "
                "offensive foul: a holder walking into a defender is judged "
                f"by the defender's approach). A robot that falls within {W.PUSH_WINDOW_S} s ({W.PUSH_WINDOW_K} "
                "world steps) of a contact with an opponent is that opponent's foul when, at an impact of the chain, "
                "the opponent came towards it faster than it came towards the opponent by more than "
                f"{W.PUSH_MIN_V} m/s (its own speed away counts as 0), or, at a contact while it held the ball, "
                f"faster than {W.PUSH_MOVING_V} m/s; only the contacts of the check ball under way count; the "
                "stoppage names the rule (contact, holder or relative) and the approach (m/s). A robot of the team "
                "without the ball that is down (fallen) or not upright (its pelvis below "
                f"{W.UP_Z} m, its trunk more than {round(math.degrees(W.UP_TILT))} degrees from vertical, or a body "
                "link on the floor) and whose body, at its impact on the ball's holder or the ball it holds (in a world "
                f"step that starts with the ball held), moves into it faster than {W.DOWN_MOVING_V} m/s fouls the holder "
                "(D25: rule contact_down, the approach that speed; the impact as D6's: the first contact, anew only "
                f"after {W.PUSH_WINDOW_S} s without one; a holder that walks into a still lying robot, or a loose or "
                "flying ball that hits one, is no foul). Team fouls: from a "
                f"team's {W.TEAM_FOUL_PENALTY}th foul of the game each of its fouls, that one included, also gives the "
                f"fouled team {W.PENALTY_POINTS} point (it keeps the ball); a double foul counts for both teams and "
                "gives no point (its check ball replayed if that team had the ball)",
                "from_below": "a ball that rises up through the ring has entered the basket from below (FIBA OBR Art. "
                "31): never a basket; a violation (the end of the check ball)",
                "dribble": f"walking with the ball is dribbling (your robot's dribble: held, dribbling, ended): a "
                f"holder that walks (its walking command non-zero) or whose pelvis gets {W.DRIBBLE_START_M} m from "
                f"where it took the ball is dribbling until for {W.DRIBBLE_STOP_S} s it has not walked and its pelvis "
                f"has moved less than {W.DRIBBLE_STOP_M} m; then it may not dribble again "
                "(D19); while it dribbles an opponent's closed hand that reaches the ball takes it (the hand rule)",
                "travelling_m": W.TRAVEL_M,
                "floor_ball": "a ball on the floor is live: any robot may pick it up (the hand rule; D22 dropped in "
                "low-10)",
                "loose_ball_s": W.LOOSE_S,
                "held_ball": f"nobody holds the ball for loose_ball_s, or it rests on the ring, the bracket or the "
                f"board for {W.LODGED_S:g} s: a held ball, the end of the check ball (D11)",
                "fall": (f"pelvis below {W.FALL_Z} m or a body link on the floor. Rule D: during live play "
                         "nobody lifts a fallen robot, on either team: yours stays your program's and is up again when "
                         f"its pelvis is at least {W.UP_Z} m high, its trunk within "
                         f"{math.degrees(W.UP_TILT):.0f} degrees of vertical and no body link touches the floor; the "
                         "scripted team's lies limp; every check ball places all six robots standing"
                         if m.w.rule_d else
                         f"pelvis below {W.FALL_Z} m or a body link on the floor: limp, stood up after {W.GETUP_S} s"),
                "hand": "D18 (sport.toml): the Dex3-1 stand-in, with the Dex3-1's 0.71 kg in each hand (the wrist-yaw "
                "link with the hand: 0.795 kg; /spec robot); a closed hand takes a ball whose centre comes "
                f"within {W.REACH_M:.3f} m of its palm point moving at most {W.CATCH_VREL} m/s relative "
                f"to the palm; a held ball slips out when holding it takes more than {W.GRIP_SLIP_N} N; "
                f"an opening hand lets go {W.HAND_OPEN_S} s after its command, in a game plus N(0, "
                f"{W.RELEASE_JITTER_S} s) (the ball keeps the hand's velocity)",
            },
            "skill_contract": THROW_CONTRACT.describe(lo["deliverable"]),
            "toolkit": {
                "manifest": lo["toolkit_path"],
                "practice_requests": lo["cases"]["practice_path"],
                "tools": lo["tools"],
                "forbidden": lo["forbidden"],
            },
        }
        if m.pp_team is not None and team == m.pp_team:  # the practice player's seat in its practice world: its mode
            out["practice_player"] = {"mode": m.pp_mode()}
        return out

    def players(self):
        import builtin_players as bp

        return {"reference": bp.Reference, "stand": bp.Stand, "random": bp.Random}

    # ---------------------------------------------------------------- the practice service (core/practice.py)
    # devworld.py (public) holds the logic: worlds none (your team alone: the other team is not built), practice_player
    # (the duel's world, the practice player on the other team: sport.toml [devworld.practice_player]) and self (the
    # duel, both teams yours); the official levels L1-L3 and the reference are never a practice opponent (decided 10-21).
    # /set: the check ball, referee placements of robots and the ball.
    def practice_config(self, cfg, seat, opponent, seed, scene, first=None):
        import devworld

        return devworld.config(cfg, seat, opponent, seed, scene, first, refused=Refused)

    def practice_seats(self, cfg_practice, seat):
        import devworld

        return devworld.seats(cfg_practice, seat)

    def practice_set(self, match, seat, body):
        import devworld

        return devworld.set_(match, seat, body, refused=Refused)

    def practice_scene(self, match, seat, scene):
        import devworld

        devworld.scene(match, seat, scene, refused=Refused)


_OPEN: dict = {}


def open_control_spec(m) -> dict:
    """The open-control interface's numbers (OpenArbiter.spec: joints and groups, ranges, speeds, efforts, the PD law
    and the platform's gains, the caps, the walker) and how the walker's use is recorded."""
    if "o" not in _OPEN:
        out = m.w.arbs[0].spec()
        out["walker_usage"] = ("whether you used the walking service for your robot's legs is recorded per robot (the "
                               "match record, final.json walker_usage: control steps per owner of the legs, the "
                               "walker's share, switches); it is not scored")
        out["saturation"] = ("a joints command's targets beyond a joint's range or faster than its speed limit from "
                             "the previous step's target are saturated (observation robot.saturated: the joints this "
                             "world step; the match record's saturation: the control steps per joint and kind)")
        _OPEN["o"] = out
    return _OPEN["o"]


_CAM: dict = {}


def head_camera_intrinsics() -> dict:
    """The head camera relative to the pelvis (the waist at 0), in the vision convention (x right, y down, z ahead),
    and its pinhole intrinsics."""
    if "c" not in _CAM:
        import math

        import mujoco
        import numpy as np

        w = W.World(mode="solo")
        m, d = w.m, w.d
        rig = w.rigs[0]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        c = m.camera("A1_head_left").id
        Rp = d.xmat[rig.base_body].reshape(3, 3)
        Rc = d.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T = np.eye(4)
        T[:3, :3] = Rp.T @ Rc
        T[:3, 3] = Rp.T @ (d.cam_xpos[c] - d.xpos[rig.base_body])
        fy = (CAMERA["height"] / 2) / math.tan(math.radians(float(m.cam_fovy[c])) / 2)
        _CAM["c"] = dict(
            tile_px=[CAMERA["width"], CAMERA["height"]],
            fovy_deg=float(m.cam_fovy[c]),
            intrinsics=[[fy, 0.0, CAMERA["width"] / 2], [0.0, fy, CAMERA["height"] / 2], [0.0, 0.0, 1.0]],
            cam_to_pelvis=[[round(float(x), 5) for x in row] for row in T],
            mount=f"the G1's head (bodies/unitree_g1 head_left, the D435i stand-in), tilted {W.HEAD_PITCH} rad down",
        )
    return _CAM["c"]


SPORT = Basketball3x3()
