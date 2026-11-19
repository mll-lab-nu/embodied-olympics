"""soccer_hsl: humanoid soccer on the RoboCup HSL Rule Book 2026 (a copy of sports/soccer, the 2 v 2 sport
soccer-2v2-11, changed to the HSL rules: README). The Embodied Olympics v0.2 sport (docs/ARCHITECTURE.md §2).

Robot soccer 3 v 3 under the RoboCup Humanoid Soccer League rules (sport.toml lists the deviations): six full official
Booster humanoids (world soccer-rc-9: bodies/booster_t1_23dof, the Booster T1 with 23 DoF, by default; bodies/booster_t2
with SOCCER_BODY), one ball, the HSL M-Field, two halves of 10 game minutes and a penalty shoot-out when level. Formats
on one world (soccer.World):
  match   one seat (A) plays the robots of team A against the scripted team B inside the world (levels 1-3)
  duel    one seat per team (A, B), each commands its robots
  team    one seat per robot (A1 .. B3; sides A and B); teammates talk only through the core's team channel
  team_match  one seat per robot of team A against the scripted team B inside the world, the levels of `match`

The simulator: soccer.py (world, skill layer, referee; the scripted coach is coach.py), skills.py (the Athlete track's
learned skills: rl/skills/<body>/*.npz), soccer_scene.py (the MuJoCo scene, the head cameras; the robots from the robot
library's body entries, bodies/vendor_body.py). The four groups of contract ②:
  world        SoccerMatch.step() = World.advance() (one 20 ms control step); state_digest() = World.state_sha() (qpos,
               qvel, time, step, score)
  actions      Athlete (high): walk [vx, vy, wz] | stand | kick power speed aim style, per robot = per entity ("1",
               "2", ...: the robot's number in its team), executed by the skill layer; Engineer (low): rows of joint
               targets for every joint of the body; one act in flight per (seat, robot); applied at the next control
               step, replacing the robot's command under way (World.command); a penalized robot's command is refused,
               and at the high level a fallen one's (its skill layer is getting it up)
  referee      phase(): a stoppage (goal, half time, dropped ball, each shoot-out kick, ...) is a unit end reviewed by
               every seat; resume() = World.resume(); tiebreaks(): goals -> shoot-out -> sudden death -> coin toss,
               the legacy winner rule split into named steps (the world decides, the core reads it)
  observation  observe(): own robots' state (team frame), the referee's information, the referee events of the
               current unit, no ball or opponent coordinates; cameras(): one head camera per own robot (on its head
               link, from the robot's current pose, or from the last frame before the stoppage during a review), drawn
               by the task's renderer from scene() (soccer_scene's MJCF + the body's meshes) and render_state() (qpos)
"""
from __future__ import annotations

import json
import math
import os
import threading
import tomllib
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())
REVISION = DECL["sport"]["revision"]
FORMAT_SEATS = {name: tuple(f["seats"]) for name, f in DECL["formats"].items()}
FORMAT_SIDES = {name: f.get("sides") for name, f in DECL["formats"].items()}
# perception (sport.toml [formats.<f>] perception): "onboard" = each robot's head camera (match, duel, team);
# "overhead" = the fixed overhead cameras of overhead.py, no head cameras (match_overhead, duel_overhead)
FORMAT_PERCEPTION = {name: f.get("perception", "onboard") for name, f in DECL["formats"].items()}


def _service_defaults():
    """Work around a setting the v0.2 generator does not pass to the sim service yet (tools/generate.py sim_env; see
    README "Core hooks"): the seats' sides of the team format (RO_SIDES; without them every seat would be its own side
    and the team channel would stay off). core.serve imports the plugin before it reads the environment, so this
    default reaches its MatchConfig; a set value always wins. (The slowdown comes from the generator: RCB_SLOWDOWN,
    default [timing] slowdown.)"""
    e = os.environ
    if e.get("RO_SPORT") != DECL["sport"]["name"] or e.get("RO_FORMAT") not in FORMAT_SEATS:
        return
    sides = FORMAT_SIDES.get(e["RO_FORMAT"])
    if sides and not e.get("RO_SIDES"):
        e["RO_SIDES"] = ",".join(f"{k}={v}" for k, v in sides.items())


_service_defaults()
# Mesa's llvmpipe (MUJOCO_GL=osmesa) starts one render thread per host CPU in every render worker: with four seats'
# camera workers that alone exceeds the generated sim container's pids_limit (256) and the service cannot fork. Two
# threads per worker draw the same pixels (the thread count never changes an image).
os.environ.setdefault("LP_NUM_THREADS", "2")

import soccer as S  # noqa: E402  (the legacy simulator; reads its own defaults from the environment at import)
import soccer_scene as SC  # noqa: E402
import overhead as OH  # noqa: E402
from core import parity  # noqa: E402  (core 0.4.7: the scripted team under the seat's timing)
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, SchemaLayer  # noqa: E402

OPP = "opponent"                        # the scripted team's side in the `match` format
PRIVATE_EVENTS = ("pass", "fall", "get_up", "get_up_attempt", "get_up_failed", "kick_cancelled", "kick_late",
                  "receive_over", "dribble_lost")
VEC = {"type": "vector", "len": 3, "min": -1.0, "max": 1.0, "digits": 4}
_WLO, _WHI = S.WALK_LO, S.WALK_HI
WALK_DOC = ("body-frame velocity command [vx forward, vy left, wz counter-clockwise], each in [-1, 1], scaled per axis "
            "onto the walking skill's range: a positive component times (%g m/s, %g m/s, %g rad/s), a negative one "
            "times (%g m/s, %g m/s, %g rad/s) (v = [1, 0, 0] runs forward at %g m/s)" % (
                _WHI[0], _WHI[1], _WHI[2], -_WLO[0], -_WLO[1], -_WLO[2], _WHI[0]))
# soccer-rc-11 (2026-10-31): the head. `look` moves only the head (the body's command goes on); every body command
# takes an optional `head` [yaw, pitch] as well (one act per robot per batch: walk and head in one act)
LOOK_DOC = ("the head's request: yaw (+ = left) and pitch (+ = down) in rad, clipped to the head joints' ranges "
            "(game spec robot.head); one of them alone keeps the other; or `at` [x, y] (m, your robot's frame when the "
            "command arrives: x ahead, y left; then a fixed point on the field at the ball centre's height, %g m) that "
            "the head keeps at the image centre while the robot moves; speed: at most this many rad/s (default and "
            "most: the head motor's speed limit); {\"type\": \"look\"} alone: back to the walking skill's hold "
            "%s rad. The body's command goes on unchanged" % (S.LOOK_AT_Z, list(S.HEAD_HOLD)))
HEAD_FIELD = {"type": "vector", "len": 2, "min": -3.3, "max": 3.3, "digits": 4, "default": None, "unit": "rad",
              "doc": "optional: the head's request [yaw, pitch] with this command (as `look` with yaw and pitch; "
                     "omitted: the head keeps its request)"}
SCHEMA = {
    "walk": {"v": {**VEC, "unit": "[-1, 1] x the walking skill's range", "doc": WALK_DOC}},
    "stand": {},
    "look": {"yaw": {"type": "number", "min": -3.3, "max": 3.3, "digits": 4, "default": None, "unit": "rad",
                     "doc": "the head's yaw (+ = left; clipped to the range)"},
             "pitch": {"type": "number", "min": -3.3, "max": 3.3, "digits": 4, "default": None, "unit": "rad",
                       "doc": "the head's pitch (+ = down; clipped to the range)"},
             "at": {"type": "vector", "len": 2, "min": -30.0, "max": 30.0, "digits": 3, "default": None, "unit": "m",
                    "doc": "optional: a field point [x, y] in your robot's frame now (x ahead, y left) to keep the "
                           "camera on"},
             "speed": {"type": "number", "min": 0.05, "max": round(max(S.HEAD_SPEED_MAX), 2), "digits": 3,
                       "default": None, "unit": "rad/s",
                       "doc": "optional: the head's top speed (default: the motor's limit)"}},
    "receive": {},
    "dribble": {"v": {"type": "vector", "len": 2, "min": -S.DRIBBLE_V[1], "max": S.DRIBBLE_V[1], "digits": 3,
                      "default": None, "unit": "m/s",
                      "doc": "the ball's requested velocity [vx ahead, vy left] in the robot's own frame when the "
                             "command arrives (a fixed direction on the field from then on); its speed clipped to "
                             "%g-%g m/s; omitted or zero: straight ahead at %g m/s; a new dribble while one runs "
                             "changes it" % (S.DRIBBLE_V[0], S.DRIBBLE_V[1], S.DRIBBLE_V[0])}},
    "kick": {"power": {"type": "number", "min": 0.0, "max": 1.0, "digits": 4, "default": 1.0,
                       "doc": "the ball's target speed off the foot %g + %g power m/s, power 1 = the strong kick (about "
                              "%g m/s); `speed` sets it directly" % (S.KICK_SPEED["min"], S.KICK_SPEED["max"] -
                                                                     S.KICK_SPEED["min"], S.KICK_SPEED["strong"])},
             "speed": {"type": "number", "min": S.KICK_SPEED["min"], "max": S.KICK_SPEED["strong"], "digits": 3,
                       "default": None, "unit": "m/s",
                       "doc": "optional (instead of power): the ball's target speed off the foot, a pass at %g-%g m/s; "
                              "above %g the strong kick (about %g m/s); the ball rolls at %g m/s^2. The kick's direction "
                              "scatters by about %g deg (sd; the real robot's)"
                              % (S.KICK_SPEED["min"], S.KICK_SPEED["max"], S.KICK_SPEED["max"], S.KICK_SPEED["strong"],
                                 S.ROLL_DECEL, round(math.degrees(S.KICK_AIM_SD), 1))},
             "aim": {"type": "number", "min": -S.INTERIM["aim_max"], "max": S.INTERIM["aim_max"], "digits": 4,
                     "default": 0.0, "unit": "rad",
                     "doc": "the kick's direction relative to the robot's heading (+ = to the left)"},
             "at": {"type": "vector", "len": 3, "min": -10.0, "max": 10.0, "digits": 3, "default": None,
                    "unit": "[s, m, m]",
                    "doc": "optional, the timed kick [t, x, y] (the ball's centre at (x, y) of your frame t s from "
                           "now): accepted for the learned kick skill; the interim kick ignores it"},
             "foot": {"type": "enum", "values": ["right", "left"], "default": None,
                      "doc": "optional: the preferred kicking foot (omitted: either; the learned kick skill's; the "
                             "interim kick ignores it)"},
             "v": {**VEC, "default": None, "unit": "[-1, 1] x the walking skill's range",
                   "doc": "optional: the walking command on the approach (the learned kick skill's; the interim kick "
                          "ignores it)"},
             "style": {"type": "enum", "values": ["swing", "push", "step"], "default": "swing",
                       "doc": "kept for the command's shape; on the full-body robots every style is the same kick: "
                              + S.INTERIM_DOC}},
}


for _k in ("walk", "stand", "kick", "receive", "dribble"):
    SCHEMA[_k]["head"] = HEAD_FIELD


# The low level (Agent as Robotics Engineer, the joint level): per robot a row of joint targets for every joint of
# the body (the entry's order) for the next control step, or a plan of rows; no skill layer (soccer.World joint).
JOINT_ORDER = list(S.JOINT_NAMES)
NJ = S.NJ
LOW_SCHEMA = {
    "joints": {"q": {"type": "vector", "len": NJ, "digits": 5, "unit": "rad",
                     "doc": "the %d joint targets for the next control step (order: spec robot.joint_level.joints); "
                            "clipped to the joint ranges (spec robot.joint_level.range_rad), never refused for "
                            "being outside them; a non-finite value refuses the command" % NJ}},
    "traj": {"k0": {"type": "integer", "min": 0, "doc": "control step of the first row; when it is already past, the rows of the steps gone are skipped (the plan acts from its row for the current step)"},
             "q": {"type": "rows", "len": NJ, "max_rows": S.TRAJ_MAX,
                   "doc": "row i = the %d joint targets of control step k0 + i (each clipped like joints; a "
                          "non-finite value refuses the command); after "
                          "the last row the robot holds it; a new joints / traj replaces the rest of the plan" % NJ}},
    "hold": {},
}
# No ground truth at either level (2026-10-21): the joint level sees what the Athlete level sees (the head cameras,
# its own robots' state, the referee); sports/soccer's pilot switch RCB_SOCCER_FULLSTATE does not exist here. A task
# with the true state would be a separate, declared Task.


def _has_nat_gait(variant=None) -> bool:
    """The scripted teams' gait (nat_gait.py and rl/scripted/<body>/loco_nat.npz) is in this tree: the match's and the
    practice service's (sport.toml [package] shared_physics + learned / skill_code), never an Engineer seat's sandbox."""
    try:
        import nat_gait as NG
    except ImportError:
        return False
    return os.path.isfile(NG.nat_path(S.BODY_NAME, variant))


# the practice player's modes (scene practice_player; practice_player/team.py) and those whose team walks on the
# scripted levels' nat gait (soccer-rc-14: strong; tactic)
PRACTICE_MODES = ("tactic4", "tactic3", "tactic2", "tactic", "strong", "loco", "camera")
NAT_MODES = ("tactic4", "tactic3", "tactic2", "tactic", "strong")
# PPTRAIN-HSL2: a mode's own practice-world gait (rl/scripted/<body>/loco_nat_<variant>.npz; nat_gait.nat_path), used
# where that file is in the tree (else the nat gait)
PRACTICE_GAIT = {"tactic2": "pp2", "tactic3": "pp3", "tactic4": "pp3"}
PRACTICE_DEFAULT = "tactic4"                      # soccer-rc-23 (PPTRAIN-HSL3 11-04); -20: tactic3; soccer-rc-17 (PPTRAIN-HSL3 11-03); -16: tactic2; -15: tactic; -14: strong

# soccer-rc-24: the retest-only platform levels (sport.toml [devworld.practice_player] platform_levels,
# tools/sportlib.retest_levels): off the official ladder (in no format's levels, no seed cell, nothing a seat is told),
# accepted only by format match with its platform seat. At such a level team B is the practice player at its default
# mode (PRACTICE_DEFAULT, whichever that is), playing as it plays a practice world: the high level, its declared true
# state (referee.practice_truth), its mode's practice-world gait, a view every [devworld.practice_player] every steps;
# its program (practice_player/, in the simulator directory for this) runs in the platform seat's process
# (PracticePlayerProgram), its acts parsed by the high level's layer at their effect step (SoccerMatch.apply).
PP_DECL = (DECL.get("devworld") or {}).get("practice_player") or {}
PP_PLATFORM_LEVELS = tuple(int(x) for x in PP_DECL.get("platform_levels") or ())
PP_EVERY = int(PP_DECL.get("every") or 5)


# SEATVAR-HSL (11-11): format match_b = format match with the seat on team B and the scripted team (a level L1-L3,
# or the practice player at a retest-only platform level) on team A; the world, referee, cameras, levels and timing are
# format match's. MATCH_FORMATS: the formats with one seat (side) against the scripted team of a level.
MATCH_FORMATS = ("match", "match_b")
# SEATVAR-TURN (11-11): format team_match_b = format team_match with the three seats on team B (B1 the goalkeeper, each
# in team B's own frame, as the team duel's seats B1-B3) and the scripted team of the level on team A; scripted_team()
# below gives the scripted team's world team for it (A), as for match_b


def scripted_team(cfg) -> str:
    """The world team the scripted team plays: the team that has no seat in a one-side format (match, team_match: B;
    match_b: A); B in every other configuration (a duel or a team format has no scripted team)."""
    own = {str(s)[0] for s in (cfg.seats or ())}
    return S.OTHER[own.pop()] if len(own) == 1 and len(set(cfg.side_of(s) for s in cfg.seats)) == 1 else "B"


def pp_platform_level(cfg) -> bool:
    """Does the match's level name a retest-only platform level (the practice player as team B)?"""
    lv = getattr(cfg, "level", None)
    try:
        return lv not in (None, "") and int(lv) in PP_PLATFORM_LEVELS
    except (TypeError, ValueError):
        return False


def practice_player_truth(w, team) -> dict:
    """The true state the practice player's seat reads in a practice world (declared, sport.toml
    [devworld.practice_player] truth_state): the ball (x, y, z) and its velocity and every robot ("us1".., "them1"..:
    x, y, yaw, fallen, bench) in the team's frame, now (no latency)."""
    return w.truth_full(team)


def robots_of(seat: str) -> tuple[str, ...]:
    """The robots a seat commands: a team seat (A, B) both of its team's, a robot seat (A1 ... B2) its own."""
    return (seat,) if seat in SC.ROBOTS else S.TEAM_ROBOTS[seat[0]]


def head_camera(m, d, robot: str) -> dict:
    """The robot's head camera as a renderer camera definition (pose from MjData d after mj_kinematics + mj_camlight)."""
    c = m.camera(f"{robot}:egocentric").id
    pos, R = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)          # MuJoCo camera: looks along -z, image up = +y
    return {"name": f"robot{robot[1]}", "pos": [float(x) for x in pos],
            "lookat": [float(x) for x in pos - R[:, 2]], "up": [float(x) for x in R[:, 1]],
            "fovy_deg": SC.CAM_FOVY_DEG, "width": SC.TILE[0], "height": SC.TILE[1], "mount": head_mount(m, c, robot)}


def head_mount(m, c: int, robot: str) -> dict:
    """soccer-rc-12: where the head camera sits on its robot, the only pose /spec gives of it (core
    0.5.15 drops the world pose of a camera with a `mount`; before, /spec gave the camera's true world pose, i.e. the
    robot's exact pose, also in the formats without exact self-localization)."""
    import mujoco
    body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.cam_bodyid[c])) or ""
    return {"body": body[len(robot) + 1:] if body.startswith(robot + ":") else body,
            "position_m": [round(float(x), 5) for x in m.cam_pos[c]],
            "quat_wxyz": [round(float(x), 6) for x in m.cam_quat[c]],
            "convention": "MuJoCo camera in the body's frame: looks along its -z, image up = its +y; it turns with "
                          "the head joints (robot.head)"}


DECENTRAL_FORMATS = ("team", "team_match", "team_match_b")   # SEATVAR-TURN 11-11: team_match_b   # the one-seat-per-robot formats, both levels (2026-10-22): no exact
                                    # pose; the coach formats (match, duel) keep exact self-localization (D14)
ODO = dict(scale_sd=0.03, yaw_scale_sd=0.02, gyro_bias_sd=0.005, teleport_m=0.08)


def _tilt_quat(q):
    """The attitude (w x y z) with its yaw removed: roll and pitch as an IMU measures them without a heading."""
    w, x, y, z = (float(v) for v in q)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s_ = math.cos(-yaw / 2), math.sin(-yaw / 2)              # q_tilt = q_z(-yaw) * q
    return [c * w - s_ * z, c * x - s_ * y, c * y + s_ * x, c * z + s_ * w]


class Odometry:
    """A leg-odometry estimate per robot (the decentralized format): the trunk's horizontal motion and heading change
    each control step, in the robot's own odometry frame (zero at the match start), with a seeded per-robot scale
    error and gyro bias (ODO; no other noise), integrated from the robot's own motion: a referee's placement (a
    teleport: period start, the bench, the shoot-out) is not seen, as a real robot does not feel being carried."""

    def __init__(self, w, robots):
        self.k = {}
        for r in robots:
            g = np.random.default_rng([int(w.seed), 31337, ord(r[0]), int(r[1:])])
            self.k[r] = dict(scale=1.0 + g.normal(0, ODO["scale_sd"]), yscale=1.0 + g.normal(0, ODO["yaw_scale_sd"]),
                             bias=g.normal(0, ODO["gyro_bias_sd"]), pose=np.zeros(3), prev=None)
        self.update(w)

    def update(self, w):
        for r, o in self.k.items():
            rb = w.rob[r]
            xy, yaw = rb.xy(w.d), rb.yaw(w.d)
            if o["prev"] is not None:
                pxy, pyaw = o["prev"]
                d = xy - pxy
                dyaw = (yaw - pyaw + math.pi) % (2 * math.pi) - math.pi
                if float(np.hypot(*d)) <= ODO["teleport_m"] and abs(dyaw) < 0.5:
                    c, s_ = math.cos(pyaw), math.sin(pyaw)
                    db = np.array([c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]]) * o["scale"]
                    th = o["pose"][2]
                    o["pose"][0] += math.cos(th) * db[0] - math.sin(th) * db[1]
                    o["pose"][1] += math.sin(th) * db[0] + math.cos(th) * db[1]
                    o["pose"][2] += dyaw * o["yscale"] + o["bias"] * S.CONTROL_DT
            o["prev"] = (xy.copy(), yaw)

    def view(self, w, r, st):
        """The robot's state without the simulator's pose: no pose, velocity, heading or trunk velocity; the attitude
        without its yaw; the odometry estimate instead."""
        st = dict(st)
        for k in ("pose", "velocity", "trunk_vel"):
            st.pop(k, None)
        if isinstance(st.get("imu"), dict):
            st["imu"] = {k: v for k, v in st["imu"].items() if k != "yaw"}
        if st.get("trunk_quat") is not None:
            st["trunk_quat"] = [round(v, 6) for v in _tilt_quat(st["trunk_quat"])]
        p = self.k[r]["pose"]
        st["odometry"] = {"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "yaw": round(float(p[2]), 4)}
        return st


class SoccerMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg = cfg
        self.single = len(set(cfg.side_of(s) for s in cfg.seats)) == 1   # one side (match, team_match): vs Coach
        pr = (cfg.params or {}).get("practice") or {}
        # the practice service's opponent "none" (core/practice.py, Soccer.practice_config): team B is off the field
        # (World absent: out of the world, no contacts, in no state; no scripted coach); never set by a match
        self.no_opponent = pr.get("opponent") == "none" and self.single
        # soccer-rc-24: a retest-only platform level (PP_PLATFORM_LEVELS): team B is the practice player at
        # its default mode, in format match only and only as its platform seat (never a duel, a practice world or the
        # world's own coach)
        self.pp_mode = None
        self.opp = scripted_team(cfg)        # the scripted team's world team (B; A in format match_b)
        if pp_platform_level(cfg):
            if getattr(cfg, "format", None) not in MATCH_FORMATS or pr or not self.single:
                raise ValueError(f"level {cfg.level} (the practice player as the platform's opponent, a retest-only "
                                 "level) is played in format match only")
            if not getattr(cfg, "platform_seat", None):
                raise ValueError(f"level {cfg.level} (the practice player as the platform's opponent) plays only as "
                                 "the platform seat (MatchConfig.platform_seat)")
            self.pp_mode = PRACTICE_DEFAULT
            pr = {"opponent": "practice_player", "mode": self.pp_mode}   # the practice world's gait (below); cfg unchanged
        self.level = 0 if self.no_opponent else int(cfg.level or 1) if self.single else 0   # default: level 1 (soccer-rc-30; the former level 2, the default before)
        if self.single and not self.no_opponent and self.level not in S.SCRIPTED_LEVELS and not self.pp_mode:
            raise ValueError(f"opponent level must be one of {list(S.SCRIPTED_LEVELS)}")
        first = str(cfg.first or "A")[:1]
        self.first = first if first in S.TEAMS else "A"
        self.joint_level = (cfg.action_level or "high") == "low"
        # each seat's action level: the task's, except a practice world's practice player seat (the black-box practice player plays
        # its team at the high level, the seat's team at the joint level: a mixed-level world)
        self.levels = {s: (cfg.action_level or "high") for s in cfg.seats}
        self.levels.update(pr.get("levels") or {})
        if self.pp_mode:
            self.levels[self.opp] = "high"                # the practice player's level (its acts: SoccerMatch.apply)
        joint = tuple(sorted({s[0] for s in cfg.seats if self.levels[s] == "low"}))
        # core 0.5.6 (core/platform_seat.py): with MatchConfig.platform_seat the scripted team
        # plays as a player seat: its coach decides in a process of its own (Soccer.platform_program, coach.CoachProgram)
        # from the world's snapshot of every step (platform_observe), its commands received like a seat's acts and
        # applied through apply(OPP, ...); the world never asks its coach (World remote). A replay builds the same.
        self.seat_mode = bool(getattr(cfg, "platform_seat", None)) and self.single and not self.no_opponent
        # soccer-rc-14: the strong practice player's team walks on the scripted teams' gait (the
        # nat gait, the official levels' walking skill; 10-30 approved it for the practice player, kept off then
        # only because the camera practice team needed the camera head hold); where the gait is not in the tree (an
        # Engineer seat's own /opt/practice: weights isolation) it stays on Loco
        nat = {self.opp: "own"} if pr.get("opponent") == "practice_player" and pr.get("mode", PRACTICE_DEFAULT) in NAT_MODES \
            and S.SCRIPTED_GAIT == "nat" and _has_nat_gait() else None
        gv = PRACTICE_GAIT.get(pr.get("mode", PRACTICE_DEFAULT)) if nat else None
        if gv and _has_nat_gait(gv):
            nat = {self.opp: "own@" + gv}
        self.w = S.World(scripted={self.opp: self.level} if self.single and not self.no_opponent and not self.pp_mode
                         else None,
                         seed=int(cfg.seed), first_kickoff=self.first, joint=joint, nat_gait=nat,
                         absent=(self.opp,) if self.no_opponent else (), remote=(self.opp,) if self.seat_mode else ())
        # a fixture that allows a draw (core 0.5.2, MatchConfig.draws = "goals": the Championship round robin): a level
        # full time ends the match as a draw, no shoot-out (HSL Law 14's shoot-out stays for every other fixture)
        self.w.draws = bool(getattr(cfg, "draws", None))
        self.dt = S.CONTROL_DT
        self._ev_n = len(self.w.events)                  # step()'s event cursor
        # core 0.4.7 (10-24, core/parity.py): the scripted team plays under the seat's timing: its commands through
        # the seat's act timing (e = k + L; L = 0 here) and its camera model at the seat's camera latency (10
        # steps; it was 5, the screening's)
        timing = parity.seat_timing(cfg, DECL)
        for t, c in self.w.coaches.items():
            c.cam_latency = timing.latency("camera")
            c.link = parity.PlatformLink(timing, t)
        self.forfeited = None                 # (seat, why): a core decision (the world itself never changes on it)
        self.refused = {s: 0 for s in cfg.seats}     # acts refused at the request (robot penalized or fallen)
        self.overhead = FORMAT_PERCEPTION.get(getattr(cfg, "format", None) or "", "onboard") == "overhead"
        self._lag = max(0, int(round(OH.VISION_LATENCY_S / S.CONTROL_DT)))   # overhead images: steps behind
        self._qhist = deque(maxlen=self._lag + 1)    # the last qpos per control step (the overhead images' frame)
        self._kin, self._kin_lock = None, threading.Lock()
        # 2026-10-22: the one-seat-per-robot formats (team, team_match; both levels) get no exact pose: its own
        # head camera, body / joint state, IMU attitude, a leg-odometry estimate and the referee (Law 3.8; the coach
        # formats keep exact self-localization, D14)
        self.decentral = getattr(cfg, "format", None) in DECENTRAL_FORMATS
        self.odo = Odometry(self.w, [r for s in cfg.seats for r in robots_of(s)]) if self.decentral else None

    @property
    def k(self):
        return self.w.k

    # ---------------------------------------------------------------- sides
    def side_of_team(self, team):
        """The side of a world team: the side of its seats (A, B; the team format's sides A and B); the scripted team
        B of the match format (no seat) is "opponent"."""
        seats = [s for s in self.cfg.seats if s[0] == team]
        if not seats:
            return OPP
        sides = {self.cfg.side_of(s) for s in seats}
        return sides.pop() if len(sides) == 1 else team

    # ---------------------------------------------------------------- world
    def step(self):
        # The events since the last step, also any an act raised between two steps (World.command runs
        # in apply, before advance); before, only advance's events were returned (the same fix as flagfootball's,
        # where the episode missed every snap and the fouls at the snap)
        n = min(getattr(self, "_ev_n", 0), len(self.w.events))
        self.w.advance()
        if self.odo is not None:
            self.odo.update(self.w)
        if self.overhead:
            self._qhist.append(self.w.d.qpos.copy())
        self._ev_n = len(self.w.events)
        return self.w.events[n:]

    def state_digest(self):
        return self.w.state_sha()

    def is_joint(self, seat) -> bool:
        """The seat's robots are under joint control (its action level is low)."""
        return self.levels.get(seat, "high") == "low"

    def schema(self, seat):
        return LOW_SCHEMA if self.is_joint(seat) else SCHEMA

    def entities(self, seat):
        return tuple(r[1] for r in robots_of(seat))

    def robot(self, seat, entity) -> str:
        num = str(entity or self.entities(seat)[0])
        for r in robots_of(seat):
            if r[1] == num:
                return r
        raise Refused(f"you command robot(s) {list(self.entities(seat))}")

    def why_not(self, robot, kind=None):
        w = self.w
        if w.penalty[robot] is not None:
            if robot in w.lying and robot in w.joint:      # soccer-rc-13: lying at its penalty spot, the program gets
                return None                                # it up (rows act until it stands)
            return f"robot {robot[1]} is penalized ({w.penalty[robot]['why']})"
        if w.fallen[robot] is not None and robot not in w.joint:
            return (f"robot {robot[1]} has fallen; its skill layer is getting it up (HSL: started within "
                    f"{S.GETUP_START_S:g} s, at most {S.GETUP_ATTEMPTS} attempts, else a removal penalty)")
        if kind in S.BALL_SKILL_CMDS:
            return w.ball_skill_missing(robot, kind)
        return None

    def platform_seats(self):
        """core 0.5.6: the scripted team's side, when it plays as a player seat."""
        return [OPP] if self.seat_mode else []

    def platform_observe(self, side, k):
        """core 0.5.6: the coach's snapshot of step k (coach.snapshot: the truth of its frame every step, the referee
        state and its robots' programs at its decision steps); CamView, in the program, gives the level what its
        team's cameras show at the players' camera latency (as in the world before). At a retest-only platform level
        (soccer-rc-24) the practice player's view instead (pp_view)."""
        if self.pp_mode:
            return self.pp_view(k)
        import coach as _coach
        c = self.w.coaches[self.opp]
        return _coach.snapshot(self.w, self.opp, c.lv["every"])

    def pp_view(self, k):
        """soccer-rc-24: what the practice player sees at step k, as a practice world gives it (core/practice.py
        pp_view): every PP_EVERY steps of play, team B's `now` (the core keys and the match's whitelisted observation
        of team B, its seat's) with the declared true state (referee.practice_truth); no images (sport.toml
        [devworld.practice_player] realtime_images = false). The first view also carries its /spec (pp_spec)."""
        w = self.w
        if k % PP_EVERY or w.stopped or w.done:
            return None
        from core import spec as _spec
        from core.observe import filter_fields
        if getattr(self, "_pp_allowed", None) is None:
            self._pp_allowed = _spec.whitelist(DECL)
        state, _ = filter_fields(self.observe(self.opp), self._pp_allowed)
        state = {"seat": self.opp, "phase": "running", "done": False, "world": "running", "step": int(k),
                 "t_sim": k * self.dt, **state}
        state["referee"] = dict(state.get("referee") or {}, practice_truth=practice_player_truth(w, self.opp))
        view = {"state": state, "observation": {}}
        if not getattr(self, "_pp_spec_sent", False):
            view["spec"] = self.pp_spec()
            self._pp_spec_sent = True
        return json.loads(json.dumps(view, default=float))

    def pp_spec(self) -> dict:
        """The practice player's /spec, as a practice world gives its seat (core/practice.py pp_seat_spec): the duel's
        seat B at the high level, its mode."""
        import dataclasses
        from core.local import seat_spec
        cfg = dataclasses.replace(self.cfg, format="duel", seats=("A", "B"), sides=None, level=None,
                                  action_level="high")
        sp = seat_spec(SPORT, cfg, self.opp, m=self, plugin=os.path.join(HERE, "plugin.py"))
        sp["practice_player"] = {"mode": self.pp_mode}
        return sp

    def apply(self, seat, cmd):
        """A command takes effect at this control step (World.command). A robot that is penalized (or, at the high
        level, fallen) at the boundary keeps its course: the command is refused. The scripted team's command (core
        0.5.6, its platform seat: {robot, cmd}) is set as the coach inside the world set it (World._set_prog); at a
        retest-only platform level (soccer-rc-24) it is the practice player's act body, read by the high level's
        layer as team B's (refused as a seat's act would be)."""
        w = self.w
        if seat == OPP and self.pp_mode:
            if w.stopped or w.done:
                return {"rejected": "the world is stopped"}
            from core.sport import parse_action
            refused = dict(self.refused)
            try:
                c = parse_action(RobotLayer(), self.opp, cmd, self, {})
            except Refused as e:
                self.refused = refused                    # team B is no seat of the match: no seat's count
                return {"rejected": str(e)}
            return self.apply(self.opp, c)
        if seat == OPP and self.seat_mode:
            if w.stopped or w.done:
                return {"rejected": "the world is stopped"}
            w._set_prog(cmd["robot"], cmd["cmd"])
            return {}
        robot = self.robot(seat, cmd.get("entity"))
        if w.stopped or w.done:
            return {"rejected": "the world is stopped"}
        why = self.why_not(robot, cmd["type"])
        if why:
            return {"rejected": why}
        t = cmd["type"]
        if self.is_joint(seat):
            if t == "hold":
                w.command(robot, {"type": "joints", "q": [float(x) for x in w.jrow[robot]]})
            elif t == "joints":
                w.command(robot, {"type": "joints", "q": [float(x) for x in cmd["q"]]})
            else:
                w.command(robot, {"type": "traj", "k0": int(cmd.get("k0", w.k)), "q": [[float(x) for x in r] for r in cmd["q"]]})
            return {"robot": int(robot[1]), "k": w.k}
        head = {"head": [float(x) for x in cmd["head"]]} if cmd.get("head") is not None else {}
        if t == "look":                                   # soccer-rc-11: the head only
            w.command(robot, {"type": "look", **{k: (list(cmd[k]) if k == "at" else float(cmd[k]))
                                                 for k in ("yaw", "pitch", "at", "speed") if cmd.get(k) is not None}})
        elif t == "walk":
            w.command(robot, {"type": "walk", "v": list(cmd["v"]), **head})
        elif t == "receive":
            w.command(robot, {"type": "receive", **head})
        elif t == "dribble":
            w.command(robot, {"type": "dribble", "v": None if cmd.get("v") is None else [float(x) for x in cmd["v"]],
                              **head})
        elif t == "kick":
            w.command(robot, {"type": "kick", "power": cmd["power"], "aim": cmd.get("aim", 0.0),
                              "style": cmd.get("style", "swing"),
                              **({"foot": cmd["foot"]} if cmd.get("foot") else {}),
                              **({"speed": float(cmd["speed"])} if cmd.get("speed") is not None else {}),
                              **({"at": list(cmd["at"])} if cmd.get("at") is not None else {}),
                              **({"v": list(cmd["v"])} if cmd.get("v") is not None else {}), **head})
        else:
            w.command(robot, {"type": "stand", **head})
        return {"robot": int(robot[1])}

    # ---------------------------------------------------------------- referee
    def phase(self):
        w = self.w
        if w.done:
            return Phase(FINISHED, reason=w.end_reason or "match_over")
        if w.stopped:
            # 2026-10-22: no review between the shoot-out's kicks (the next kick is set up at once); soccer-rc-13
            # (11-02): none after a dropped ball either (a global game stuck, or a ball over the boards in 2 v 2):
            # one side alone could produce one by keeping off the ball 30 s, 120 s of frozen development time each
            review = () if w.stopped["kind"] in NO_REVIEW_STOPS else tuple(self.cfg.seats)
            return Phase(UNIT_OVER, review=review, reason=w.stopped["kind"])
        return Phase(PLAYING)

    def resume(self):
        self.w.resume()

    def unit(self):
        return len(self.w.stops)

    def forfeit(self, seat, why):
        self.forfeited = (seat, why)
        return False

    def scores(self):
        out = {}
        for t in S.TEAMS:
            out[self.side_of_team(t)] = self.w.score[t]
        return out

    def tiebreaks(self):
        """The legacy winner rule (soccer.World: _finish / _pso_winner), named: more goals (in regulation or by the
        mercy rule) -> the shoot-out's 3 kicks each -> sudden death ranked by the HSL kick categories -> the seeded
        coin toss (the last resort, not from the rulebook). A fixture that allows a draw ([tiebreaks] draw_after =
        "goals", core 0.5.2): a level full time ends the world with no winner, the core calls it a draw."""
        def by(*hows):
            return lambda m: m.side_of_team(m.w.winner) if m.w.done and m.w.end_reason in hows else None
        return [("goals", by("regulation", "mercy")), ("shootout", by("pso")),
                ("sudden_death", by("pso_sudden_death")),
                ("coin_toss", lambda m: m.side_of_team(m.w.winner) if m.w.done and m.w.winner else None)]

    def ranking(self):
        """Only when the core gives every seat of the team format its own side (no MatchConfig.sides): the winning
        team's seats first."""
        if not self.w.done or self.w.winner is None:
            return None
        win = self.w.winner
        return [s for s in self.cfg.seats if s[0] == win] + [s for s in self.cfg.seats if s[0] != win]

    # ---------------------------------------------------------------- observation
    def rname(self, team, robot):
        return ("us" if robot[0] == team else "them") + robot[1]

    def events_for(self, team):
        """The referee's events of the current unit (since the previous stoppage; during a review, the unit that
        just ended), as the team sees them: touches and passes are not announced, falls only of its own robots;
        robots as us1 / them2, teams as us / them. Pure: computed from the world's event list."""
        w = self.w
        stops = w.stops[:-1] if (w.stopped or w.done) else w.stops
        k0 = stops[-1]["k"] if stops else -1
        out = []
        for e in w.events:
            if e["k"] <= k0:
                continue
            if e["ev"] in PRIVATE_EVENTS and not (e.get("robot") or "?")[0] == team:
                continue
            e2 = {}
            for key, v in e.items():
                if key in ("robot", "to", "striker", "keeper") and isinstance(v, str) and v in SC.ROBOTS:
                    v = self.rname(team, v)
                elif key == "team" and v in S.TEAMS:
                    v = "us" if v == team else "them"
                elif key == "score" and isinstance(v, dict):
                    v = {"us": v[team], "them": v[S.OTHER[team]]}
                elif key == "winner" and v in S.TEAMS:
                    v = "us" if v == team else "them"
                elif key == "spot":
                    continue
                e2[key] = v
            out.append(e2)
        return out[-30:]

    def observe(self, seat, query=None):
        w, team = self.w, seat[0]
        out = {"team": team, "your_robots": [int(r[1]) for r in robots_of(seat)], "stoppages": len(w.stops),
               "referee": w.referee(team),
               "robots": {r[1]: w.self_state(r) for r in robots_of(seat)}, "events": self.events_for(team)}
        if self.is_joint(seat):
            for r in robots_of(seat):
                out["robots"][r[1]].update(w.joint_state(r))
        if self.odo is not None:                           # decentralized: no pose from the simulator
            for r in robots_of(seat):
                out["robots"][r[1]] = self.odo.view(w, r, out["robots"][r[1]])
        if w.stopped:
            st = w.stopped
            out["stoppage"] = {"kind": st["kind"], "score": {"us": st["score"][team], "them": st["score"][S.OTHER[team]]},
                               **({"team": "us" if st.get("team") == team else "them"} if st.get("team") else {}),
                               **({"robot": self.rname(team, st["robot"])} if st.get("robot") else {})}
        pr = (self.cfg.params or {}).get("practice") or {}
        if pr.get("opponent") == "practice_player" and seat[0] == "B":   # it plays team B (you: A)
            # practice only (declared: sport.toml [devworld.practice_player] truth_state): the
            # black-box practice player's seat (the team you do not play) reads the true state, the ball and every
            # robot in its team's frame; your seat never does
            out["referee"] = dict(out["referee"], practice_truth=practice_player_truth(w, team))
        if w.done:
            pso = w.pso_score()
            out["result"] = {"score": {"us": w.score[team], "them": w.score[S.OTHER[team]]},
                             "winner": None if w.winner is None else "us" if w.winner == team else "them",   # None: draw
                             "how": w.end_reason,
                             "shootout": None if not pso else {"us": pso[team], "them": pso[S.OTHER[team]]}}
        return out

    def frame_qpos(self):
        """The qpos the cameras show: now, or during a review (and after the end) the last frame before the stoppage
        (the world has already placed the restart; the legacy service showed the same frame)."""
        w = self.w
        if (w.stopped or w.done) and w.review_hist:
            return w.review_hist[-1]["qpos"]
        if self.overhead and self._qhist:              # the overhead vision: the world VISION_LATENCY_S ago
            return self._qhist[0]
        return w.d.qpos

    def cameras(self, seat, query=None):
        if self.overhead:                                  # fixed cameras: no robot pose in them
            return OH.camera_defs(seat[0])
        import mujoco
        with self._kin_lock:                               # /spec reads the cameras without the core's world lock
            if self._kin is None:
                self._kin = mujoco.MjData(self.w.m)        # our own data: the world's MjData is never touched
            d = self._kin
            d.qpos[:] = self.frame_qpos()
            mujoco.mj_kinematics(self.w.m, d)
            mujoco.mj_camlight(self.w.m, d)                # the cameras' world poses
            return [head_camera(self.w.m, d, r) for r in robots_of(seat)]

    def render_state(self):
        return {"qpos": [float(x) for x in self.frame_qpos()]}

    def broadcast_frame(self):
        w = self.w
        return {"q": [round(float(x), 5) for x in w.d.qpos], "score": dict(w.score), "period": w.period,
                "clock": round(w.clock(), 2), "state": w.state}

    def platform_report(self):
        """core 0.4.7: the scripted team's measured timing (core/parity.py PlatformLink), by its team."""
        return {t: c.link.report() for t, c in self.w.coaches.items()
                if getattr(c, "link", None) is not None and t not in self.w.remote}   # (a platform seat: the core's)

    def final_fields(self):
        """The legacy final.json fields the Season-1 readers use (live_board, broadcast, regrade_transient)."""
        w = self.w
        out = {"level": self.level, "first_kickoff": w.first_kickoff, "half_s": S.HALF_S, "score": dict(w.score),
               "end_reason": w.end_reason, "summary": w.summary(), "world_revision": S.REVISION,
               "goal_chains": w.goal_chains.export(),     # OWNGOAL 11-03: each goal's touches, for the attribution
               "forfeit": None if not self.forfeited else {"seat": self.forfeited[0], "team": self.forfeited[0][0],
                                                           "why": self.forfeited[1]}}
        if any(self.refused.values()):
            out["seats"] = {s: {"refused_robot": n} for s, n in self.refused.items()}
        return out


class RobotLayer(SchemaLayer):
    """The one action level: the schema's command for one robot ("entity": its number; "robot" is accepted as an
    alias, as in the legacy service). A command for a robot that is penalized (high level: or fallen) now is refused
    (409)."""

    def parse(self, seat, body, match, ctx):
        if isinstance(body, dict) and "robot" in body:
            body = dict(body)
            r = body.pop("robot")
            if "entity" in body and str(body["entity"]) != str(r):
                raise Refused("robot and entity disagree")
            body["entity"] = str(r)
        cmd = super().parse(seat, body, match, ctx)
        why = match.why_not(match.robot(seat, cmd.get("entity")), cmd.get("type"))
        if why:
            match.refused[seat] = match.refused.get(seat, 0) + 1
            raise Refused(why, 409)
        return cmd

    def reply(self, seat, cmd, info, match):
        return {"robot": int(cmd["entity"]), **info}


NO_REVIEW_STOPS = ("pso_kick", "global_game_stuck", "ball_out")   # stoppages without a review (the play goes on at once;
                                                                  # ball_out stops only over the boards: a dropped ball)
# soccer-rc-28: a row value outside the joint ranges is clipped by
# the world (soccer.World._joint_targets), as rule D13, the interface text, the seat's robot_sim.limit_row and the GPU
# twin (bodies/gpu/twin.py limit) say; up to soccer-rc-27 |value| > 3.3 refused the whole command (HTTP 400: THS-F01
# Terra's get-up rows, 72 474 refusals). Only a value that is not a finite number is refused.
_PLAIN = frozenset((int, float))


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except OverflowError:                                 # an int too large for a float
        return False


def _traj_rows_each(q):
    """traj rows checked number by number (the only path up to 11-01; now the path of a refusal and of values that
    are not plain JSON numbers, e.g. NumPy scalars from an in-process player)."""
    rows = []
    for i, r in enumerate(q):
        row = []
        for j, x in enumerate(r):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not _finite(x):
                raise Refused(f"traj.q[{i}][{j}] must be a finite number")
            row.append(round(float(x), 5))
        rows.append(row)
    return rows


def traj_rows(q):
    """The rows of a traj (a list of lists of NJ values) checked as one array (LATEACT 11-01: number by number a
    50-row batch of three robots took ~5 ms of the world process's GIL): the same refusals, in the same order (the
    first bad value row by row: a batch with any bad value goes the number-by-number way) and the same values
    (round(float(x), 5) of each) as _traj_rows_each."""
    if not all(set(map(type, r)) <= _PLAIN for r in q):   # bool, str, None, NumPy scalars ...: number by number
        return _traj_rows_each(q)
    try:
        a = np.array(q, dtype=np.float64)
    except OverflowError:                                 # an int too large for a float: number by number
        return _traj_rows_each(q)
    if not np.isfinite(a).all():
        return _traj_rows_each(q)                         # a refusal: the number-by-number path names the value
    return [[round(x, 5) for x in r] for r in a.tolist()]


class JointLayer(RobotLayer):
    """The low level: joints / traj / hold for one robot (same entity rule and 409 for a penalized robot; a fallen
    robot's rows are taken: the program gets it up). `traj` (rows of NJ) is checked here: core.sport.check_command has no rows type (pilot fix 2026-10-13: the first
    pilot sessions saw every traj refused with "q must be a finite number")."""

    def parse(self, seat, body, match, ctx):
        if not (isinstance(body, dict) and body.get("type") == "traj"):
            return super().parse(seat, body, match, ctx)
        body = dict(body)
        if "robot" in body:
            r = body.pop("robot")
            if "entity" in body and str(body["entity"]) != str(r):
                raise Refused("robot and entity disagree")
            body["entity"] = str(r)
        extra = set(body) - {"type", "k0", "q", "entity"}
        if extra:
            raise Refused(f"unknown fields {sorted(extra)}")
        q = body.get("q")
        if not isinstance(q, list) or not 1 <= len(q) <= S.TRAJ_MAX or any(
                not isinstance(r, list) or len(r) != NJ for r in q):
            raise Refused(f"traj.q must be a list of 1-{S.TRAJ_MAX} rows of {NJ} numbers")
        rows = traj_rows(q)
        k0 = body.get("k0", match.k)
        if isinstance(k0, bool) or not isinstance(k0, (int, float)) or k0 != int(k0) or k0 < 0:
            raise Refused("traj.k0 must be a non-negative integer")
        ents = tuple(match.entities(seat))
        ent = str(body.get("entity", ents[0]))
        if ent not in ents:
            raise Refused(f"entity must be one of {list(ents)}")
        cmd = {"type": "traj", "k0": int(k0), "q": rows, "entity": ent}
        why = match.why_not(match.robot(seat, ent))
        if why:
            match.refused[seat] = match.refused.get(seat, 0) + 1
            raise Refused(why, 409)
        return cmd


def scene_xml():
    """soccer_scene's model as MJCF text plus the body's meshes and the ball's texture (the renderer compiles its own
    copy; the team colours are in the spec)."""
    xml, assets = SC.scene_text(SC.build_spec())
    assets[SC.BALL_TEXTURE] = open(os.path.join(SC.MODELS_DIR, SC.BALL_TEXTURE), "rb").read()
    return xml, assets


# The joint level's own texts for the /spec keys that sport.toml [spec] writes for the high level (the joint-level
# pilot v3: v1/v2 showed the walk / stand / kick text and the camera-only observation here).
BODY_TITLE = S.BODY.decl["body"]["title"]
ROW_RULE = "no per-step rate limit on the leg joints' targets (10-27: no mainstream framework has one; smoothness comes from the action-rate penalties of training; the torque and speed limits of the motor curves and the vendor's safety stops stay); arm joints would keep their vendor controller's limits where a body declares them (Franka / KUKA style): the Booster T1 and T2 publish none for their arms, so none apply"
SIM_TEXT = ("mujoco 3.3.7 (5 ms physics, 20 ms control steps); six %s robots (bodies/%s revision %s: the vendor's "
            "official model, joint ranges, armature and torque-speed curves; the platform's fixed PD from the armature "
            "every 5 ms behind a 20 ms action latency)" % (BODY_TITLE, S.BODY_NAME, S.BODY.revision))
# The joint level's own texts for the /spec keys that sport.toml [spec] writes for the high level (the joint-level
# pilot v3: v1/v2 showed the walk / stand / kick text and the camera-only observation here).
JOINT_SPEC_TEXT = {
    "actions": ("the joint level (Agent as Robotics Engineer): per robot (entity = its number) {\"type\": \"joints\", \"q\": "
               "[%d joint targets, rad]} for the next 20 ms control step, {\"type\": \"traj\", \"k0\": K, \"q\": [[%d], "
               "...]} a plan of up to 50 rows from control step K (rows of steps already past are skipped; a new act replaces the rest of the plan; after its "
               "last row the robot keeps that row), {\"type\": \"hold\"} (keep the row in effect). Order and ranges: "
               "joint_level.joints / range_rad (every joint of the robot: head, arms, waist, legs). Each row is limited "
               "to the ranges (" + ROW_RULE + "), then the platform's PD every 5 ms "
               "with fixed gains (joint_level.pd) behind a 20 ms action latency, then the motors (the vendor's "
               "torque-speed curves and torque limits). There is no skill layer at this level: balance, walking, "
               "turning, kicking and getting up after a fall are yours (HSL 2026: a fallen robot must get up by itself; "
               "robot.fallen_robots). A command for a penalized robot is refused (HTTP 409); a fallen robot takes your "
               "rows; one act per robot in flight; it takes effect at the next control-step boundary") % (NJ, NJ),
    "observation": "per own robot its state (pose in your frame, velocity, IMU, trunk height, fallen, getting_up, "
                   "penalized) and the joint level's fields (joint_pos, joint_vel, trunk_quat w x y z, gyro, "
                   "accelerometer, trunk_pos_z, trunk_vel, row, plan_rows_left, held_s, step; in the formats team and "
                   "team_match (one seat per robot): no pose, velocity, heading or trunk_vel from the simulator, the "
                   "attitude without its yaw, and `odometry` {x, y, yaw}: your robot's leg-odometry estimate in its own "
                   "frame, zero at the match start, with a few per cent scale error and a small gyro drift; a referee's "
                   "placement (period start, the bench, the shoot-out) is not in it: localize yourself from your camera "
                   "and odometry); the referee's information (score, period, clock, kick-off, every robot's penalty, the "
                   "shoot-out) and its events of the current unit; per own robot one head-camera tile (480 x 360, 80 "
                   "degree vertical field of view, tile robotN; the camera is on the head link: your head joints aim it): "
                   "the ball and the other robots only from the cameras (no ball or opponent coordinates are served). "
                   "`game status` returns the state without images (cheap: read it every control step); `game observe` "
                   "adds the camera tiles",
    "simulator": SIM_TEXT + "; your robots under joint control (the simulator runs no skill for them; your toolkit "
                 "has the platform's learned walking skill as an optional tool, /opt/robot/lib/skills.py); the scripted "
                 "team (match format) plays on the skill layer inside the world",
}


class Soccer:
    name, protocol, revision, source_dirs, workers = "soccer_hsl", "realtime", REVISION, [HERE], ("render",)

    def build(self, cfg):
        return SoccerMatch(cfg)

    def platform_program(self, side, cfg):
        """core 0.5.6 (core/platform_seat.py): the scripted team's program in its platform seat's process: the coach of
        the match's level (as World builds it: coach.make_coach) at the seat's camera latency (core/parity.py); at a
        retest-only platform level (soccer-rc-24) the practice player (PracticePlayerProgram)."""
        if pp_platform_level(cfg):
            return PracticePlayerProgram(int(cfg.seed), scripted_team(cfg))
        import coach as _coach
        return _coach.CoachProgram(scripted_team(cfg), int(cfg.level or 1), parity.seat_timing(cfg, DECL).latency("camera"))

    def action_layer(self, level):
        if level == "high":
            return RobotLayer()
        if level == "low":
            return JointLayer()
        raise ValueError("soccer's action levels: high (walk / stand / kick per robot), low (leg joint targets)")

    # ---------------------------------------------------------------- the practice service (D1, core/practice.py)
    # A practice world is the match's own world (SoccerMatch: the same scene, robots, limits, skill layer, referee,
    # cameras), seed 1 000 000 + S, with one of three opponents (sport.toml [devworld]; the official scripted levels
    # L1-L3 are never a practice opponent, decided 10-21):
    #   none  format match's world, team B off the field (World absent): drills against nobody
    #   practice_player   the duel's world with the black-box practice player (sport.toml [devworld.practice_player], practice_player/ in its own container,
    #         core/practice_player.py) playing team B at the high level from team B's own observation (cameras, own robots,
    #         referee); you play team A at your task's level
    #   self  the duel itself with both teams yours (team B in its own frame, as a duel opponent sees it)
    # In every world you are team A, in team A's frame (you attack +x), whatever your match seat. /set places robots
    # and the ball (team A's frame).
    PRACTICE_OPPONENTS = ("none", "practice_player", "self")
    PRACTICE_SEED_BASE = 1_000_000

    def practice_config(self, cfg, seat, opponent, seed, scene):
        import dataclasses
        if cfg.format not in ("match", "match_b", "duel", "team_match", "team_match_b", "team"):  # a seat of a format
            raise Refused(f"no practice worlds for the {cfg.format} format")   # with one seat per robot gets all three
                                                                               # robots of team A (its side's, in A's frame)
        seed = int(seed)
        if not 0 <= seed < self.PRACTICE_SEED_BASE:
            raise Refused(f"seed must be an integer in [0, {self.PRACTICE_SEED_BASE})")
        scene = dict(scene or {})
        if set(scene) - {"first", "practice_player"}:
            raise Refused('scene: only {"first": "you" | "opponent"} (opponent self: "A" | "B") and, opponent '
                          'practice_player, {"practice_player": "tactic4" | "tactic3" | "tactic2" | "tactic" | "strong" | "loco" | "camera"}')
        mode = scene.pop("practice_player", None)
        if mode is not None and (opponent != "practice_player" or mode not in PRACTICE_MODES):
            raise Refused('scene.practice_player: "tactic4", "tactic3", "tactic2", "tactic", "strong", "loco" or "camera" (default %s), opponent practice_player only' % PRACTICE_DEFAULT)
        first = {"you": "A", "opponent": "B"}.get(scene.get("first") or cfg.first or "A", scene.get("first") or "A")
        if first not in S.TEAMS:
            raise Refused("scene.first must be you or opponent (opponent self: A or B)")
        params = {k: v for k, v in (cfg.params or {}).items() if k != "practice"}
        base = dict(seed=self.PRACTICE_SEED_BASE + seed, first=first, slowdown=None, sides=None)
        if opponent == "none":
            return dataclasses.replace(cfg, format="match", seats=("A",), level=None,
                                       params={**params, "practice": {"opponent": "none", "seat": seat}}, **base)
        if opponent == "practice_player":
            return dataclasses.replace(cfg, format="duel", seats=("A", "B"), level=None,
                                       params={**params, "practice": {"opponent": "practice_player", "seat": seat,
                                                                      "levels": {"B": "high"},
                                                                      **({"mode": mode} if mode else {})}}, **base)
        if opponent == "self":
            return dataclasses.replace(cfg, format="duel", seats=("A", "B"), level=None,
                                       params={**params, "practice": {"opponent": "self", "seat": seat}}, **base)
        raise Refused(f"opponent must be one of {list(self.PRACTICE_OPPONENTS)} (the official levels L1-L3 are "
                      "never a practice opponent)")

    def practice_scene(self, match, seat, scene):
        """/new scene: already applied by practice_config ({first}, {practice_player}: part of the world's config).
        Without this hook core/practice.py refused every scene, {first} included."""
        return None

    def practice_seats(self, cfg_practice, seat):
        """Your seats in a practice world: A (your team, in team A's frame whatever your match seat is); B too in a
        "self" world (the practice player plays B in an "practice_player" world)."""
        pr = (cfg_practice.params or {}).get("practice") or {}
        return ("A", "B") if pr.get("opponent") == "self" else ("A",)

    def practice_truth(self, match, seat):
        """Package 1 (the in-seat sandbox and the practice service's /truth): the ball and every robot in team A's
        frame. Practice only: the match never serves it (sport.toml [observation] has no truth)."""
        return {"truth": match.w.truth_full("A")}

    def practice_set(self, match, seat, body):
        """/set: place robots and the ball, in team A's frame (you attack +x).
        {"robots": {"1": {"xy": [x, y], "yaw": a}, ...}, "opponents": {"1": {...}}, "ball": {"xy": [x, y], "v": [vx, vy]}}
        A placed robot stands upright at the body's rest pose (the joint level: held 1 s as after a referee's
        placement). Only where the robots and ball go; nothing derived
        is returned."""
        w = match.w
        if w.done:
            raise Refused("this practice world is over")
        extra = set(body) - {"id", "robots", "opponents", "ball"}
        if extra:
            raise Refused(f"unknown fields {sorted(extra)}; /set takes robots, opponents, ball")
        team = "A"
        lim_x, lim_y = SC.PLAY_X - 0.2, SC.PLAY_Y - 0.2

        def xy_of(v, what):
            if (not isinstance(v, (list, tuple)) or len(v) != 2
                    or not all(isinstance(c, (int, float)) and not isinstance(c, bool) and np.isfinite(c) for c in v)):
                raise Refused(f"{what} must be [x, y] (numbers, metres)")
            if abs(v[0]) > lim_x or abs(v[1]) > lim_y:
                raise Refused(f"{what} must lie within |x| <= {lim_x:.2f}, |y| <= {lim_y:.2f}")
            return float(v[0]), float(v[1])

        todo = []
        if body.get("opponents") and w.absent:
            raise Refused("opponents: there are none in this practice world (opponent none: the other team is off the "
                          "field); open one with opponent practice_player or self to place opponents", 409)
        for key, t in (("robots", team), ("opponents", S.OTHER[team])):
            group = body.get(key) or {}
            if not isinstance(group, dict):
                raise Refused(f"{key} must be {{\"N\": {{\"xy\": [x, y], \"yaw\": a}}}}")
            for ent, p in group.items():
                name = f"{t}{ent}"
                if name not in w.rob:
                    raise Refused(f"{key}: no robot {ent!r} (robots are {', '.join(str(i + 1) for i in range(S.N))})")
                if not isinstance(p, dict) or set(p) - {"xy", "yaw"}:
                    raise Refused(f"{key}.{ent} must be {{\"xy\": [x, y], \"yaw\": a}}")
                if w.on_bench(name):
                    raise Refused(f"{key}.{ent} is penalized (off the pitch)", 409)
                x, y = xy_of(p.get("xy"), f"{key}.{ent}.xy")
                yaw = p.get("yaw", 0.0)
                if not isinstance(yaw, (int, float)) or isinstance(yaw, bool) or not np.isfinite(yaw):
                    raise Refused(f"{key}.{ent}.yaw must be a number (rad)")
                todo.append(("robot", name, (x, y, float(yaw))))
        ball = body.get("ball")
        if ball is not None:
            if not isinstance(ball, dict) or set(ball) - {"xy", "v"}:
                raise Refused('ball must be {"xy": [x, y], "v": [vx, vy]}')
            bx, by = xy_of(ball.get("xy"), "ball.xy")
            v = ball.get("v", [0.0, 0.0])
            if (not isinstance(v, (list, tuple)) or len(v) != 2 or not all(
                    isinstance(c, (int, float)) and not isinstance(c, bool) and np.isfinite(c) and abs(c) <= 10.0
                    for c in v)):
                raise Refused("ball.v must be [vx, vy] with |v| <= 10 m/s")
            todo.append(("ball", None, (bx, by, float(v[0]), float(v[1]))))
        if not todo:
            raise Refused("nothing to place: give robots, opponents or ball")
        import mujoco
        placed = []
        for kind, name, p in todo:
            if kind == "robot":
                x, y = S.from_team(team, p[:2])
                w.place(name, float(x), float(y), S.yaw_to_team(team, p[2]))   # team A's frame = the world frame
                w.fallen[name] = None
                w.hold[name] = 0
                placed.append(f"{'robots' if name[0] == team else 'opponents'}.{name[1:]}")
            else:
                x, y = S.from_team(team, p[:2])
                vx, vy = S.from_team(team, p[2:])
                w.place_ball(float(x), float(y))
                w.d.qvel[w._bv:w._bv + 2] = [float(vx), float(vy)]
                placed.append("ball")
        mujoco.mj_forward(w.m, w.d)
        return {"ok": True, "placed": placed}

    def scene(self, cfg):
        from renderers.base import Scene
        xml, assets = scene_xml()
        return Scene(xml=xml, assets=assets)

    def spec(self, cfg, seat, m):
        out = self._spec(cfg, seat, m)
        pr = (cfg.params or {}).get("practice") or {}
        if pr.get("opponent") == "practice_player" and seat[0] == "B":   # it plays team B (you: A)
            # practice only: the practice player's seat learns its mode (scene practice_player)
            out["practice_player"] = {"mode": pr.get("mode") or PRACTICE_DEFAULT}
        if m.overhead:
            out["camera"] = {
                "overhead": OH.calibration(seat[0]),
                "tiles": "two overhead cameras, one per half, in this order: overhead0 over your own half (your "
                         "x < 0), overhead1 over the opponents' half; no head cameras in this format",
                "frame": "every tile is a map of its half in YOUR team's frame: image right = your +x (you attack "
                         "x = +5), image up = your +y; the cameras look straight down from height %g m (pos, lookat, "
                         "up, fovy_deg in your frame; pinhole: u = cx + f * x_right / depth, v = cy - f * y_up / "
                         "depth, depth = height above the point's plane)" % OH.CAMERA_HEIGHT,
                "latency_s": OH.VISION_LATENCY_S,
                "latency": "the images show the world latency_s ago (as RoboCup SSL's shared vision); your robots' "
                           "own state is exact and current",
                "heights_m": {"ball_centre": S.BALL_R, "trunk_top_about": 0.85, "head_top_about": OH.ROBOT_TOP},
                "note": "ideal images (no noise, no lens distortion); the ball is white with black pentagons, team A wears blue, team B "
                        "red; a robot seen from above shows its head and shoulders, displaced outwards from the "
                        "point under it by height / camera height x its distance from the camera's axis"}
        return out

    def _spec(self, cfg, seat, m):
        team = seat[0]
        robots = robots_of(seat)
        ents = [int(r[1]) for r in robots]
        out = {
            "team": team, "your_robots": ents,
            "act": ('{"type": "walk", "v": [vx, vy, wz], "entity": "N"} | {"type": "stand", "entity": "N"} | '
                    '{"type": "kick", "power": P, "speed": S, "aim": A, "foot": "right"|"left", "entity": "N"} | '
                    '{"type": "receive", "entity": "N"} | {"type": "dribble", "v": [vx, vy], "entity": "N"} | '
                    '{"type": "look", "yaw": Y, "pitch": P, "at": [x, y], "speed": W, "entity": "N"}; every command '
                    'but look also takes "head": [yaw, pitch]; N = your robot\'s number ' + str(ents) +
                    ' ("robot": N is accepted too); one act in flight per robot'),
            **({"act": ('{"type": "joints", "q": [%d joint targets], "entity": "N"} | {"type": "traj", "k0": K, '
                        '"q": [[%d], ...], "entity": "N"} | {"type": "hold", "entity": "N"}; N = your robot\'s number '
                        + str(ents) + '; one act in flight per robot; it takes effect at the next 20 ms control step') % (NJ, NJ),
                "joint_level": {
                    "joints": JOINT_ORDER,
                    "range_rad": [[round(float(lo), 4), round(float(hi), 4)] for lo, hi in
                                  zip(m.w._jlo[robots[0]], m.w._jhi[robots[0]])],
                    "rows": "clipped to range_rad; %s" % ROW_RULE,
                    "pd": {"kp": [round(float(x), 3) for x in S.BODY.kp], "kd": [round(float(x), 4) for x in S.BODY.kd],
                           "law": "tau = kp (target - q) - kd qd every 5 ms; the target is your row of 20 ms ago (the "
                                  "action latency); the gains from each joint's armature J: kp = J (2 pi f)^2, kd = 2 "
                                  "zeta J (2 pi f), f %g Hz, zeta %g (the vendor's, fixed)" % (
                                      S.BODY.decl["controller"]["natural_freq_hz"], S.BODY.decl["controller"]["damping_ratio"]),
                           "action_latency_s": S.BODY.latency_s, "physics_dt_s": S.PHYS_DT},
                    "motors": "bodies/%s [motors]: the vendor's torque-speed curve per motor (full torque up to the "
                              "knee speed, falling to zero at the speed limit; braking keeps the peak) and torque "
                              "limit (bodies/vendor_body.py JointPD, servo.Actuators); no thermal model, no bus cap "
                              "(the body-realism rule A + B)" % S.BODY_NAME,
                    "stance_on_placement": [round(float(x), 4) for x in m.w._jstance["joints"]],
                    "stand_height_m": m.w.base_z,
                    "hold_after_placement_s": S.PLACE_HOLD_S,
                    "fallen": "your rows keep acting: get the robot up yourself (robot.fallen_robots: attempts are "
                              "counted from the trunk's height; no referee lifts it)",
                    "no_skills": "no skill layer at this level: walking, balance, kicking and getting up are yours"}}
               if m.is_joint(seat) else {}),
            "player_identity": SC.identity_spec(),
            "simulator": SIM_TEXT + " on the learned skill layer (skills.py: loco, getup; the kick is interim until the "
                                    "learned kick skill is in)",
            "match": {"players_per_team": S.N, "goalkeeper": None if not S.GOALKEEPER else S.GOALKEEPER,
                      "halves": 2, "half_s": S.HALF_S,
                      "added_time": "a period lasts half_s plus referee.added_s (HSL Law 7.6; whole minutes, at "
                                    "most %g s, for global game stuck: /spec referee)" % S.ALLOWANCE_MAX_S,
                      "first_kickoff": "us" if m.first == team else "them",
                      "opponent": "scripted team" if m.single else "another player", "opponent_level":
                          m.level if m.single else None,
                      "shootout": {"kicks_per_team": S.PSO_KICKS, "sudden_death_rounds": S.PSO_SD_ROUNDS,
                                   "time_per_kick_s": S.PSO_TIME_S,
                                   "goal": "every kick at the same goal: referee.shootout.goal_x (your frame)"},
                      "rulebook": "RoboCup Humanoid Soccer League Rule Book 2026 v1.1.1 (Large division, M-Field); "
                                  "the deviations are listed in the task's README",
                      "states": {"flow": "every kick-off, dropped ball and penalty kick: ready (your robots walk to "
                                         "legal positions themselves; %g s, %g s before a penalty kick), set (%g s: "
                                         "stand still; a robot that moves more than %g m after the first %g s of set, "
                                         "or kicks, gets an in-place penalty of %g s), then playing; the clock stands "
                                         "still only in a period's first ready and set" % (
                                             S.READY_S, S.PK_READY_S, S.SET_S, S.SET_MOVE_M, S.SET_SETTLE_S,
                                             S.INPLACE_S),
                                 "where": "referee.game_controller: state (ready | set | playing | finished), set_play "
                                          "(none | throw_in | goal_kick | corner_kick | direct_free_kick | "
                                          "penalty_kick), kicking_team (us | them | null), secs_remaining",
                                 "kick_off": "at set: the other team in its own half and outside the centre circle; "
                                             "the kicking team in its own half or the centre circle, at most one robot "
                                             "outside its own half (it must take the kick-off); with 3 or more "
                                             "robots on the field two different robots must touch the ball before "
                                             "the kicking team can score",
                                 "dropped_ball": "every robot in its own half, outside the centre circle; the ball is "
                                                 "in play at once",
                                 "starting_positions": "at each period's start the robots stand on their own half's "
                                                       "touchline (your y = -%g)" % S.HALF_W,
                                 "illegal_position": "a robot in a wrong place at set gets the removal penalty "
                                                     "(not counted for the increments)"},
                      "restarts": {"kick_in": "ball over a touchline: the other team's indirect free kick on the line",
                                   "goal_kick": "over the goal line, last touched by the attackers: direct free kick "
                                                "from the goal area's corner; opponents outside the penalty area",
                                   "corner_kick": "over the goal line, last touched by the defenders: direct free "
                                                  "kick from the corner",
                                   "pushing_near_ball": "pushing within %g m of the ball: direct free kick where the "
                                                        "ball is; in the offender's own penalty area: a penalty kick"
                                                        % S.CENTER_R,
                                   "free_kick": "the kicking team has %g s; opponents must leave the %g m radius "
                                                "within %g s (a robot back from a removal penalty while the free kick runs: "
                                                "within that time of its return; else removal penalty)" % (
                                                    S.FREE_KICK_S, S.CENTER_R,
                                                                                       S.FK_LEAVE_S),
                                   "failed_free_kick": "a free kick the kicking team has not taken after %g s expires "
                                                       "(event ball_free with failed: true; set_play none): play "
                                                       "resumes normally, either team may play the ball at once and "
                                                       "the defending team may score directly (HSL Law 13.4); no game "
                                                       "stuck is judged before (see referee)" % S.FREE_KICK_S}},
            "frame": "your team's frame: you attack the goal at x = +%g and defend the goal at x = -%g; y to the left "
                     "when facing +x; z up; yaw counter-clockwise from +x" % (S.HALF_L, S.HALF_L),
            "pitch": {"field_length": 2 * S.HALF_L, "field_width": 2 * S.HALF_W, "goal_width": S.GOAL_W,
                      "goal_height": S.GOAL_H, "goal_depth": SC.GOAL_D, "centre_circle_radius": S.CENTER_R,
                      "penalty_mark_from_goal_line": S.PEN_MARK,
                      "penalty_area": {"length": SC.PEN_AREA[0], "width": SC.PEN_AREA[1]},
                      "goal_area": {"length": SC.GOAL_AREA[0], "width": SC.GOAL_AREA[1]},
                      "corner_arc_radius": SC.CORNER_ARC, "line_width": SC.LINE_W,
                      "border_strip_m": SC.BORDER,
                      "boundary": "no boards: a ball wholly over a line is out (kick-in, goal kick or corner kick); "
                                  "a robot that leaves the carpet (the field plus the border strip) is penalized"},
            "ball": {"radius": S.BALL_R, "mass_kg": 0.452,
                     "colour": "white with 12 black pentagons (the classic 32-panel FIFA size 5 ball); the field "
                               "lines, the goalposts and the jersey numbers are white too",
                     "rolling_deceleration_mps2": S.ROLL_DECEL},
            "robot": {"body": "%s (bodies/%s, revision %s; %d joints: %s)" % (
                          BODY_TITLE, S.BODY_NAME, S.BODY.revision, NJ, ", ".join(JOINT_ORDER)),
                      "body_id": S.BODY_NAME,
                      "stand_height_m": m.w.base_z,
                      "walk": {"scale": WALK_DOC, "range_min": [round(float(x), 3) for x in _WLO],
                               "range_max": [round(float(x), 3) for x in _WHI],
                               "rate": "the walking skill moves its command toward yours by at most %s (m/s^2, m/s^2, "
                                       "rad/s^2); the robot's state shows it as command.walk_now (in the walk's units)"
                                       % [float(x) for x in (S.skl_mod().CMD_ACC if not m.is_joint(seat) else ())],
                               "skill": "a learned whole-body walking policy (rl/skills/%s/loco.npz; NumPy float64); "
                                        "the head goes where look puts it (robot.head; else the hold %s rad, yaw "
                                        "and pitch)" % (S.BODY_NAME, list(S.HEAD_HOLD))},
                      "walk_limits": dict(S.CMD_LIMITS),
                      "head": {"joints": S.HEAD_JOINTS,
                               "range_rad": [[round(float(lo), 4), round(float(hi), 4)]
                                             for lo, hi in zip(m.w.head_lo, m.w.head_hi)],
                               "speed_max_rad_s": [round(x, 2) for x in S.HEAD_SPEED_MAX],
                               "hold_rad": list(S.HEAD_HOLD),
                               "look": LOOK_DOC,
                               "control": "the skill layer moves its head goal toward your request at most speed x "
                                          "20 ms per control step and holds the head there against its own weight "
                                          "(the PD target offset by the head's gravity torque); the head reaches a "
                                          "new goal within about 0.2-0.3 s; the walking, kick and ball skills keep "
                                          "their balance with the head anywhere in its range",
                               "state": "robots.N.head: yaw and pitch (the joints now), goal (the skill layer's "
                                        "goal now), look (hold | angles | at), cam_to_trunk at those angles"},
                      "joint_limits": {"joints": JOINT_ORDER,
                                       "velocity_rad_s": [round(float(x), 3) for x in S.BODY.limits()["speed_rad_s"]],
                                       "torque_nm": [round(float(x), 2) for x in S.BODY.limits()["torque_nm"]],
                                       "torque_speed": "the vendor's curve per motor (bodies/%s body.toml [motors])"
                                                       % S.BODY_NAME},
                      "kick": {"now": (S.STAND_KICK_DOC if S.is_stand_kick(m.w.skl[robots[0]].get("kick"))
                                       else "the learned kick skill" if "kick" in m.w.skl[robots[0]] else S.INTERIM_DOC),
                               "learned_stand_kick": S.STAND_KICK_DOC, "speed_mps": "speed, else %g + %g power (power 1: the strong "
                                                                     "kick, %g m/s)" % (
                                   S.KICK_SPEED["min"], S.KICK_SPEED["max"] - S.KICK_SPEED["min"], S.KICK_SPEED["strong"]),
                               "aim_max_rad": S.INTERIM["aim_max"], "aim_scatter_sd_deg": round(math.degrees(S.KICK_AIM_SD), 1)},
                      "ball_skills": {
                          "available": [k for k in S.BALL_SKILL_CMDS if k in m.w.skl[robots[0]]],
                          "receive": "receive {}: the robot traps a rolling ball at its control point ahead of the "
                                     "trunk (the learned receive skill on top of the walking skill); it hands back to "
                                     "the walking skill (then stands) when the ball is under control (event "
                                     "receive_over result ok), escapes (failed) or at the skill's time limit (timeout)",
                          "dribble": "dribble {v: [vx, vy]}: the learned dribble walks the ball at that velocity (m/s, "
                                     "your robot's frame when the command arrives, then a fixed direction on the "
                                     "field; speed %g-%g m/s); it runs until your next command, or until the ball is "
                                     "lost (more than 1.5 m away: event dribble_lost, then the robot stands)"
                                     % S.DRIBBLE_V,
                          "missing": "a body without the skill's weights refuses the command (HTTP 409, the reason "
                                     "names the missing skill); `available` lists the ones your robots have"},
                      "strike_zone": {"push": S.STRIKE_ZONE,
                                      "note": "the interim kick walks through a ball lying ahead on the kick's line "
                                              "(at most 0.35 m off it, at most %g m ahead): line up behind it"
                                              % S.INTERIM["max_m"]},
                      "fallen_robots": {
                          "fallen": "the trunk below %g m or tilted more than %g deg" % (S.FALL_Z, math.degrees(S.FALL_TILT)),
                          "get_up": "robots get up by themselves (no referee lifts them, HSL 2026): standing (the trunk "
                                    "at least %g m high, within %g deg of vertical) for %g s ends the fall"
                                    % (S.UP_Z, math.degrees(S.UP_TILT), S.UP_HOLD_S),
                          "attempt": "the trunk rising %g m above its lowest since the fall (or the last failed "
                                     "attempt); it fails when the trunk sinks back below that low + %g m and does not "
                                     "rise %g m above it again within %g s (quick rise-and-fall cycles are one "
                                     "attempt), or after %g s"
                                     % (S.ATTEMPT_RISE_M, S.ATTEMPT_RISE_M / 2, S.ATTEMPT_RISE_M, S.ATTEMPT_MERGE_S,
                                        S.ATTEMPT_MAX_S),
                          "incapable": "no attempt within %g s, or %d failed attempts (%d when another robot touched "
                                       "it while it was down): a removal penalty that does not count towards the "
                                       "increments" % (S.GETUP_START_S, S.GETUP_ATTEMPTS, S.GETUP_ATTEMPTS_DISTURBED),
                          "athlete": "your fallen robot's skill layer gets it up (the learned get-up; limp %g s, then "
                                     "runs of at most %g s with %g s limp between); your commands are refused until it "
                                     "stands" % (S.FALL_SETTLE_S, S.GETUP_RUN_S, S.LIMP_S),
                          "allowed": "getting up is allowed in ready, set, playing and during any penalty",
                          "removed_while_fallen": "a robot removed while it is fallen (incapable, or any removal while "
                                                  "down) is put down at its penalty spot lying on its back with its "
                                                  "body along the touchline (the whole robot outside the field, "
                                                  "nobody holds it); it may get up there (Athlete: its skill layer "
                                                  "does; Engineer: your rows act on it, its state shows penalized."
                                                  "lying); once it has stood %g s it is held standing at the spot; "
                                                  "its penalty ends only once it stands (lying, the penalty runs on "
                                                  "past its time); still lying %g s after its penalty time ran out, "
                                                  "its robot handler stands it up at the spot and it serves %g s "
                                                  "more (event handler_assist), then re-enters; a half's end clears "
                                                  "it as every penalty" % (S.UP_HOLD_S, S.HANDLER_ASSIST_S,
                                                                           S.HANDLER_EXTRA_S),
                          "goal": "a fallen robot against the goalposts or net is not leaving the field (the fall "
                                  "rules apply)"},
                      "stance": "feet (outer edges) more than %g x the shoulder width (%g m) apart for more than %g s: "
                                "incapable (a removal penalty)" % (S.STANCE_FACTOR, round(m.w.shoulder_w, 3), S.STANCE_S),
                      "arms": "an arm or hand moving into the ball relative to the trunk (outside a fall or get-up; the goalkeeper in its "
                              "own penalty area may): a removal penalty, the ball put back where it touched; a goal "
                              "off an arm during a fall or get-up does not count (goal kick)",
                      "fall_trunk_height_m": S.FALL_Z},
            "camera": {"per_robot": "head camera (tile robotN of the observation)", "tile_px": list(SC.TILE),
                       "fovy_deg": SC.CAM_FOVY_DEG, "intrinsics": SC.intrinsics(),
                       "mount": {"link": S.BW["head_link"], "cam_to_head": SC.cam_to_head(),
                                 "head_joints": S.HEAD_JOINTS},
                       "cam_to_trunk": m.w.cam_to_trunk([0.0, 0.0] if m.is_joint(seat) else list(S.HEAD_HOLD)),
                       "cam_to_trunk_head": [0.0, 0.0] if m.is_joint(seat) else list(S.HEAD_HOLD),
                       "head_chain": {k: (np.round(v, 6).tolist() if k.startswith("T_") else v)
                                      for k, v in m.w.head_chain.items()},
                       "note": "cam_to_trunk maps camera coordinates (x right, y down, z forward) to the trunk frame "
                               "(x forward, y left, z up) at the head angles cam_to_trunk_head (yaw, pitch); the head "
                               "moves the camera: every robot's state carries head.cam_to_trunk at its head angles of "
                               "that step (use the state of the frame's step for a frame), and head_chain gives it for "
                               "any angles: T_trunk_yaw . Rot(yaw_axis, yaw) . T_yaw_pitch . Rot(pitch_axis, pitch) . "
                               "T_pitch_cam; the trunk's pose is your robot's pose (x, y, yaw) with the IMU's roll and "
                               "pitch, at trunk_height above the floor. The `cameras` list of this spec gives each head "
                               "camera's mount and intrinsics, no world pose (soccer-rc-12)"},
            "penalties": {"removal_s": S.PENALTY_S, "increment_s": S.PENALTY_INC_S, "ball_holding_s": S.HOLD_S,
                          "ball_holding_keeper_s": S.HOLD_KEEPER_S, "in_place_s": S.INPLACE_S,
                          "served": "beside your own penalty mark just outside your touchline (your y < -%g; robot N "
                                    "at x = -%g + %g (N - 1)); when it ends your robot walks back onto the field itself "
                                    "(a robot removed while fallen: see fallen_robots.removed_while_fallen)"
                                    % (S.HALF_W, S.HALF_L - S.PEN_MARK, S.BENCH_SPACING_M)},
            "referee": {"robot_radius_m": S.ROBOT_R,
                        "distances": "from a robot's edge = the distance from its trunk centre minus robot_radius_m "
                                     "(the HSL GameController autoreferee's)",
                        "local_game_stuck": {"ball_moved_at_most_m": S.LOCAL_STUCK_M, "for_s": S.LOCAL_STUCK_S,
                                             "robot_within_m": S.LOCAL_STUCK_NEAR_M,
                                             "counted": "the for_s are counted only while a robot is within "
                                                        "robot_within_m of the still ball; nobody there for more than "
                                                        "%g s and they start again; the ball stays where it is"
                                                        % S.LOCAL_STUCK_GAP_S,
                                             "then": "the robot nearest the ball (of those within) gets a removal "
                                                     "penalty that does not count towards the increments"},
                        "during_set_play": "no game stuck of either kind while a set play runs (set_play not "
                                           "none: a free kick, kick-off or penalty kick before its ball is in play); "
                                           "the counts start when it ends (the GameController autoreferee's)",
                        "global_game_stuck": {"no_robot_within_m": S.GLOBAL_STUCK_NEAR_M, "for_s": S.GLOBAL_STUCK_S,
                                              "then": "dropped ball",
                                              "also": "a ball that has not moved %g m in %g s of play, whoever is "
                                                      "near it (stoppage why: ball still)"
                                                      % (S.LOCAL_STUCK_M, S.STILL_STUCK_S),
                                              "time_added": "HSL Law 7.6 allowance for time lost: each call (either "
                                                            "kind) adds %g s (the %g s nobody played the ball, the "
                                                            "dropped ball's ready and set) to the period's time lost; "
                                                            "the period runs on by that total rounded up to whole "
                                                            "minutes, at most %g s a period, from the call (referee "
                                                            "added_s)" % (S.GLOBAL_STUCK_S + S.READY_S + S.SET_S,
                                                                          S.GLOBAL_STUCK_S, S.ALLOWANCE_MAX_S)},
                        "clear_ball": {"touching_with_centre_within_m_of_trunk": S.ROBOT_R, "for_s": S.CLEAR_BALL_S,
                                       "touch_gap_s": S.TOUCH_DEBOUNCE_S,
                                       "placed_ahead_of_edge_m": S.CLEAR_BALL_M, "penalty": None},
                        "untangling": {"locked_s": S.UNTANGLE_S, "moving_less_than_m": S.UNTANGLE_MOVE_M,
                                       "moved_to_from_ball_m": S.UNTANGLE_BALL_M,
                                       "locked": "two opponents touching each other (gaps up to %g s) or both "
                                                 "touching the ball" % S.PUSH_GAP_S, "penalty": None}},
        }
        if m.is_joint(seat):
            out.update(JOINT_SPEC_TEXT)        # sport.toml [spec] describes the high level
            # the skill layer (walk, kick, ball skills, their weights' paths) is not described to an Engineer seat:
            # its robots have none, and it holds nothing of the platform's skills its toolkit does not give (10-30)
            out["robot"] = {k: v for k, v in out["robot"].items()
                            if k not in ("walk", "walk_limits", "head", "kick", "ball_skills", "strike_zone")}
        return out

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "chase": bp.Chase, "stand": bp.Stand, "random": bp.Random,
                "reference_step": bp.StepReference, "chase_step": bp.StepChase,
                "reference_overhead": bp.OverheadReference, "chase_overhead": bp.OverheadChase}


class PracticePlayerProgram:
    """soccer-rc-24: the practice player (practice_player/team.py Practice, its mode from the spec the first
    view carries: PRACTICE_DEFAULT) as the platform seat's program at a retest-only platform level: each view of
    SoccerMatch.pp_view in, its act body (one robot's command, or none) out as the command."""

    def __init__(self, seed: int, team: str = "B"):
        import sys
        d = os.path.join(HERE, "practice_player")      # in the simulator directory for the retest levels only
        if not os.path.isfile(os.path.join(d, "team.py")):
            raise RuntimeError("the practice player (practice_player/) is not in this tree: the retest-only platform "
                               "levels need the simulator directory tools/sportlib.py assembles for them")
        if d not in sys.path:
            sys.path.insert(0, d)
        self.seed, self.p, self.team = int(seed), None, team

    def decide(self, job):
        view = job["obs"]
        if self.p is None:
            import team as _pp_team                   # practice_player/team.py
            self.p = _pp_team.Practice(view["spec"], self.team, self.seed)
        body = self.p.act({"state": view["state"], "observation": view.get("observation") or {}})
        return {"commands": [body] if body else []}


SPORT = Soccer()
