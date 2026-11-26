"""The world of wheeled robot soccer (SSL Division A 11 v 11; Division B 5 v 5 as a preview; sim/division.py): field +
ball + 2 x n robots in one MuJoCo model, the skills' entry point, and the automatic referee (referee.py).

Time (interfaces v1 §2): 1 ms physics steps; one control step = 10 ms = 10 physics steps. `apply()` queues a skill
command; it takes effect at the start of the next control step. `step()` advances one control step:
  1. the queued commands go to the robots' rigs (world -> rig: set_base_target / kick / dribble);
  2. every robot's rig.step() writes its actuators (and fires its kicker);
  3. 10 physics steps; after each one the world records which robots touch the ball, which robot pairs touch (with
     the velocities just before a new contact) and the ball's state;
  4. the referee judges the control step and returns its actions (placing the ball, moving / removing robots), which
     the world carries out.

Random numbers come only from core.rng streams named by the seed (kick errors per robot, the kick-off formation's
jitter, the shoot-out coin toss), so a match replays bit-exactly from (seed, commands).

Robots: `field.default_body()` (bodies.ssl_robot once line A has delivered it, else sim/stub_robot.py); both have
mount(spec, name, team, number, pose, lod) -> handles and rig(model, data, handles, limits) -> Rig (interfaces v1 §3).
The world additionally uses Rig.reset(pose, data) when the referee moves a robot (an extension requested from A).
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import os
import sys
from types import SimpleNamespace

import numpy as np

from . import ball as BALL
from . import field as F
from . import goal_chain as GC
from .frames import TEAMS, attack_sign, other, to_team, to_world, vec_to_team, wrap
from .referee import KEEPER, Referee

_here = os.path.dirname(os.path.abspath(__file__))
for _d in (os.path.dirname(os.path.dirname(os.path.dirname(_here))), os.path.dirname(os.path.dirname(_here))):
    if os.path.isdir(os.path.join(_d, "core")) and _d not in sys.path:
        sys.path.insert(0, _d)
from core import rng as RNG  # noqa: E402

SPORT = "soccer_ssl"
REVISION = "soccer_ssl-world-3"  # world-3 (OWNGOAL 11-03): every goal's touch chain recorded (sim/goal_chain.py; data only, play unchanged); world-2: divisions (A main: robot ball placement, goal substitution area); world-1: World.execute, substitute, vision delay, truth views
CONTROL_DT, SUBSTEPS = 0.01, 10
# the physics sub-steps in C when the body offers it (bodies/ssl_robot Group.substeps_native); 0 = Python only
NATIVE_STEP = (os.environ.get("EO_NATIVE_STEP") or "").strip() != "0"
FAST_EXEC = NATIVE_STEP   # a move's clip and speed limit on Python floats (the same values as numpy's)


def _native_rnd():
    if not NATIVE_STEP:
        return None
    try:
        from bodies.ssl_robot import native as nm
        ns = nm.load("_ro_sslstep")
        return ns.rnd if ns is not None else None
    except Exception:  # noqa: BLE001
        return None


_RND = _native_rnd()       # bodies/ssl_robot/_ro_sslstep rnd = round(x, n) bit for bit (tests/test_native_rnd.py)


def _clipf(x: float, lo: float, hi: float) -> float:
    """float(np.clip(x, lo, hi)) for floats: numpy 2's min(max(x, lo), hi), NaN propagated"""
    m = x if (x != x or x > lo) else lo
    return m if (m != m or m < hi) else hi
SKILLS = ("move", "kick", "dribble")
FIRMWARE = ("vel", "radio")  # the robot's firmware: vel (the base's velocity mode, robot frame; tests and tools) and
# radio, one robot's RobotCommand of the SSL simulation protocol (the Engineer track, lowlevel_api.py; World._radio)
COMMANDS = SKILLS + FIRMWARE + ("substitute",)
VISION_DELAY_STEPS = 4  # 40 ms of game time: the camera images show the world 4 control steps ago (SSL vision about
# 45 ms: ER-Force RC2021 preset 35 + 10 ms, MCT 2017 53 +- 16 ms, ZJUNlict 2020 40-60 ms; proposal §3.1, §5.3)
# own robot events a player may see (bodies/ssl_robot Rig events) and the fields of each (the rest is truth: the
# kick's real speed and direction error, the ball's velocity)
OWN_EVENT_FIELDS = {
    "kicked": ("t", "mode", "speed_cmd", "ball"),  # ball: whether the ball blocked the beam (own sensor)
    "kick_expired": ("t", "mode"),
    "kicker_not_ready": ("t", "wait_s", "charge"),
    "kick_clipped": ("t", "mode", "speed"),
    "base_resync": ("t", "err_m"),
    "base_timeout": ("t",),  # a velocity command lapsed (not renewed within its hold): the robot brakes to rest
}
# own_state = "vision": the own robots' fields a real team does not get from its robots' radio feedback (the
# SSL simulation protocol's RobotFeedback: id, dribbler_ball_contact, a simulator-specific `custom`): the pose and the
# velocity (SSL-Vision gives them), and what the skill controller derives from the exact pose (eta, avoiding)
OWN_STATE_VISION_DROP = frozenset(("pose", "vel", "vel_body", "eta", "avoiding"))
PARK_Y = -(F.WALL_Y + F.WALL_T + 0.17)  # removed robots wait outside the walls (the walking area, §2.1.2)
SUB_Y = -(F.HALF_W + F.MARGIN / 2)  # a robot put in enters in the field margin (§9.1.2)
N_DEFAULT = 11  # robots per team of the configured division (configure())


def configure(d: dict):
    """The parking and substitution spots and the team size of one division (sim/division.py; field.configure first)."""
    global PARK_Y, SUB_Y, N_DEFAULT
    PARK_Y = -(F.WALL_Y + F.WALL_T + 0.17)
    SUB_Y = -(F.HALF_W + F.MARGIN / 2)
    N_DEFAULT = int(d["robots"])


# ----------------------------------------------------------------------------------------------- formations
# Division A (11 per team, 12 x 9 m): keeper in front of its goal, a kicker at the ball, a front line just outside the
# centre circle, two wings, a midfield, four defenders outside the 3.6 x 1.8 m defense area
_SPOTS_A_KICK = [(-5.6, 0.0), (-0.25, 0.0), (-1.0, 1.4), (-1.0, -1.4), (-1.3, 3.0), (-1.3, -3.0), (-2.6, 0.0),
                 (-3.2, 2.2), (-3.2, -2.2), (-3.8, 0.9), (-3.8, -0.9)]
_SPOTS_A_DEF = [(-5.6, 0.0), (-0.9, 0.0), (-1.0, 1.4), (-1.0, -1.4), (-1.3, 3.0), (-1.3, -3.0), (-2.6, 0.0),
                (-3.2, 2.2), (-3.2, -2.2), (-3.8, 0.9), (-3.8, -0.9)]


def _team_spots(n, kicking: bool):
    """team-frame spots for a kick-off (§5.3.2: own half, outside the centre circle; the kicker inside it)."""
    if F.DIVISION == "A":
        return (_SPOTS_A_KICK if kicking else _SPOTS_A_DEF)[:n]
    if kicking:
        spots = [(-4.2, 0.0), (-0.25, 0.0), (-1.2, 1.5), (-1.2, -1.5), (-2.8, 0.0), (-2.2, 2.4)]
    else:
        spots = [(-4.2, 0.0), (-0.9, 0.0), (-1.2, 1.5), (-1.2, -1.5), (-2.8, 0.0), (-2.2, -2.4)]
    return spots[:n]


def _penalty_slots(bx):
    """the spots of the robots that wait 1 m behind the ball (§5.3.5): one row 1.25 m behind it (Division B: the
    eight spots of soccer_ssl-1), two rows across the field in Division A."""
    if F.DIVISION != "A":
        return [(bx - 1.25, y) for y in (-2.6, -1.95, -1.3, -0.65, 0.65, 1.3, 1.95, 2.6)]
    ys = [round(-4.0 + 0.8 * i, 3) for i in range(11)]  # -4.0 .. 4.0
    ys = [y for y in ys if abs(y) > 0.3]
    return [(bx - 1.25, y) for y in ys] + [(bx - 1.75, y + 0.4) for y in ys if abs(y + 0.4) <= 4.2]


def kickoff_formation(n, seed, half=1, kicking="blue"):
    """{(team, number): world pose} for a kick-off; seed = None gives the nominal spots, else up to 0.1 m of seeded
    jitter on the field robots other than the kicker (proposal §2.4)."""
    rng = (
        RNG.stream(SimpleNamespace(sport=SPORT, seed=seed), f"formation:{half}:{kicking}") if seed is not None else None
    )
    out = {}
    for team in TEAMS:
        s = attack_sign(team, half)
        for k, (x, y) in enumerate(_team_spots(n, team == kicking)):
            if rng is not None and k >= 1 and not (team == kicking and k == 1):
                x, y = x + float(rng.uniform(-0.1, 0.1)), y + float(rng.uniform(-0.1, 0.1))
            out[(team, k)] = to_world(s, x, y, 0.0)
    return out


def penalty_formation(n, half, kicking, ball):
    """legal spots for a penalty kick (§5.3.5): the defending keeper on its goal line, the kicker 0.35 m behind the
    ball, everybody else more than 1 m behind the ball."""
    s = attack_sign(kicking, half)
    bx = ball[0] * s  # the ball in the kicking team's frame
    out = {}
    slots = _penalty_slots(bx)
    k = 0
    for team in TEAMS:
        for num in range(n):
            if team == kicking and num == 1:
                x, y, yaw = bx - 0.35, 0.0, 0.0
            elif team != kicking and num == KEEPER:
                x, y, yaw = F.HALF_L - 0.05, 0.0, math.pi
            elif team == kicking and num == KEEPER:
                x, y, yaw = -(F.HALF_L - 0.3), 0.0, 0.0
            else:
                x, y = slots[k % len(slots)]
                yaw = 0.0 if team == kicking else math.pi
                k += 1
            out[(team, num)] = to_world(s, x, y, yaw)
    return out


def shootout_formation(n, kicking, kicker_number, half=2):
    """§10: only the kicker and the opponent keeper on the field."""
    s = attack_sign(kicking, half)
    mx, _ = F.penalty_mark(s)
    defending = "yellow" if kicking == "blue" else "blue"
    poses = {
        (kicking, kicker_number): to_world(s, mx * s - 0.35, 0.0, 0.0),
        (defending, KEEPER): to_world(s, F.HALF_L - 0.05, 0.0, math.pi),
    }
    parked = [(t, k) for t in TEAMS for k in range(n) if (t, k) not in poses]
    return poses, parked


def park_pose(team, number):
    x0 = F.HALF_L + 0.1
    x = (-x0 + 0.3 * number) if team == "blue" else (x0 - 0.3 * number)
    return (x, PARK_Y, math.pi / 2)


# where a returning robot enters (soccer_ssl-17, S11): its team's substitution area (§9.1.2: the field margin within
# 1 m of the halfway line), own half, the first free spot from 0.3 m out; free as the league's simulation controller
# judges it (ssl-simulation-controller handler_robot_count.go isFreeOfObstacles: no robot within 0.2 m), and the ball
# at least the stop distance away (§5.1.1, 0.5 m), so a robot never enters on the ball or inside another robot
ENTRY_X = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.2, 0.1)
ENTRY_ROBOT_CLEAR = 0.2
ENTRY_BALL_CLEAR = 0.5


def entry_pose(team, half, robots, ball):
    """The pose where the team's returning robot enters, or None when no spot of its substitution area is free (the
    return then waits, as the league's controller adds no robot without a free spot). robots: the (x, y) of every
    robot on the field (both teams); ball: the ball's (x, y)."""
    s = attack_sign(team, min(half, 2))
    for d in ENTRY_X:
        x = -s * d
        if all(math.hypot(x - o[0], SUB_Y - o[1]) >= ENTRY_ROBOT_CLEAR for o in robots) and math.hypot(
            x - ball[0], SUB_Y - ball[1]
        ) >= ENTRY_BALL_CLEAR:
            return (x, SUB_Y, math.pi / 2)
    return None


def hget(h, key, default=None):
    """a mount handle's field: line A's Handles dataclass or the stub's dict."""
    if isinstance(h, dict):
        return h.get(key, default)
    return getattr(h, key, default)


def base_joints(h):
    return hget(h, "base_joints") or hget(h, "joints")


# ----------------------------------------------------------------------------------------------- base reader
class _Base:
    """position and velocity of a robot's base from its joints: three joints (slide x, slide y, hinge yaw) named in
    handles['base_joints'], or a free joint on the robot's root body."""

    def __init__(self, model, handles):
        import mujoco

        self.kind = None
        names = base_joints(handles)
        if names:
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
            self.q = [int(model.jnt_qposadr[i]) for i in ids]
            self.v = [int(model.jnt_dofadr[i]) for i in ids]
            self.kind = "planar"
        else:
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hget(handles, "body", hget(handles, "name")))
            j = int(model.body_jntadr[b])
            assert (
                j >= 0 and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            ), "robot base: no base_joints, no free joint"
            self.qa, self.va = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
            self.kind = "free"

    def pose_vel(self, qpos, qvel):
        if self.kind == "planar":
            return (qpos[self.q[0]], qpos[self.q[1]], qpos[self.q[2]]), (
                qvel[self.v[0]],
                qvel[self.v[1]],
                qvel[self.v[2]],
            )
        w, x, y, z = qpos[self.qa + 3 : self.qa + 7]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return (qpos[self.qa], qpos[self.qa + 1], yaw), (qvel[self.va], qvel[self.va + 1], qvel[self.va + 5])

    def vel_index(self):
        return (self.v[0], self.v[1]) if self.kind == "planar" else (self.va, self.va + 1)

    def set_pose(self, data, pose):
        x, y, yaw = pose
        if self.kind == "planar":
            data.qpos[self.q[0]], data.qpos[self.q[1]], data.qpos[self.q[2]] = x, y, yaw
            for a in self.v:
                data.qvel[a] = 0.0
        else:
            data.qpos[self.qa : self.qa + 2] = (x, y)
            data.qpos[self.qa + 3 : self.qa + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
            data.qvel[self.va : self.va + 6] = 0.0


# ----------------------------------------------------------------------------------------------- the world
class World:
    def __init__(
        self,
        seed: int = 0,
        level=None,
        n_per_team: int | None = None,
        body=None,
        first_kickoff: str = "blue",
        half_s: float = 300.0,
        cameras: bool = False,
        lod: str = "sim",
        vision_delay_steps: int = VISION_DELAY_STEPS,
        vision_period: int = 1,
        ssl_vision: bool = False,
        teams: tuple = TEAMS,
        vision_proc=None,
    ):
        """teams: the teams whose robots are built (default both). A practice world of opponent none
        (plugin.py SSLMatch) builds one team only: the other team's robots are not in the model at all (no bodies,
        no rigs, no vision detections); the referee's actions for them are skipped (_act). vision_proc: a
        sim/vision.py VisionProc that draws the SSL-Vision frames off this thread (the same packets)."""
        import mujoco

        self.seed, self.level = int(seed), level
        self.n = int(n_per_team if n_per_team is not None else N_DEFAULT)
        self.division = F.DIVISION
        cfg = SimpleNamespace(sport=SPORT, seed=self.seed)
        self.cfg = cfg
        self.teams = tuple(t for t in TEAMS if t in teams)
        if not self.teams:
            raise ValueError(f"teams must name at least one of {TEAMS}")
        poses = {rid: p for rid, p in kickoff_formation(self.n, self.seed, half=1, kicking=first_kickoff).items()
                 if rid[0] in self.teams}
        self.spec, self.handles = F.build_scene(self.n, self.seed, body=body, poses=poses, lod=lod)
        self.body = self.handles["body"]
        self.camera_names = []
        if cameras:
            from . import camera  # line C (sim/camera.py)

            self.camera_names = camera.add_cameras(self.spec, self.handles["field"])
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        self.ball = BALL.BallState(m, d)
        self.ids = sorted(self.handles["robots"])
        self.base = {rid: _Base(m, self.handles["robots"][rid]) for rid in self.ids}
        self.rigs = {}
        params = inspect.signature(self.body.rig).parameters
        for rid in self.ids:
            h = self.handles["robots"][rid]
            stream = RNG.stream(cfg, f"kick:{rid[0]}{rid[1]}")
            if "rng" in params:
                kw = dict(rng=stream)
            elif "seed" in params:
                kw = dict(seed=int(stream.integers(2**31)))
            else:
                kw = {}
            self.rigs[rid] = self.body.rig(m, d, h, None, **kw)
        self.rig_list = [self.rigs[rid] for rid in self.ids]
        # move's max_speed and avoid (skill_api.py, soccer_ssl-5): each rig's own base limits (a move lowers the speed
        # for itself) and the detour state of the moves with obstacles
        self.full_lim = {rid: getattr(self.rigs[rid], "base_lim", None) for rid in self.ids}
        self.avoid: dict = {}
        self.substep_rigs = [r for r in self.rig_list if hasattr(r, "substep")]
        # line A's fast path (bodies/ssl_robot/body.py Group, what SSL.step_world uses): one plan per control step,
        # one vectorised PD per physics step; the world keeps its own physics loop to see every sub-step's contacts
        self.group = self.body.Group(m, self.rig_list) if hasattr(self.body, "Group") else None
        for rid in self.ids:
            self._reset_robot(rid, poses[rid])
        self.ball.place(0.0, 0.0)
        mujoco.mj_forward(m, d)
        # geom -> robot index (-1: not a robot)
        root = m.body_rootid
        robot_root = {}
        for i, rid in enumerate(self.ids):
            h = self.handles["robots"][rid]
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hget(h, "body", hget(h, "name")))
            robot_root[int(root[b])] = i
        self.geom_robot = np.array([robot_root.get(int(root[m.geom_bodyid[g]]), -1) for g in range(m.ngeom)], int)
        self.geom_robot_list = self.geom_robot.tolist()
        self._geom_robot64 = np.ascontiguousarray(self.geom_robot, np.int64)
        self.ball_geom = self.ball.geom
        self.vel_idx = np.array([self.base[rid].vel_index() for rid in self.ids], int)  # (N, 2)
        self.on_field = {rid: True for rid in self.ids}
        self.referee = Referee(
            self.n,
            first_kickoff=first_kickoff,
            seed=self.seed,
            half_s=half_s,
            rng=RNG.stream(cfg, "coin"),
            placement_rng=RNG.stream(cfg, "placement"),
        )
        # every goal's touch chain (sim/goal_chain.py, OWNGOAL 11-03): data for the goal attribution, read only
        self.goal_chains = GC.GoalChains(dict(
            g=BALL.G, r=BALL.RADIUS, k=0.4, mu_slide=BALL.MU_SLIDE, roll_decel=BALL.ROLL_DECEL, restitution=0.54,
            air_eps=0.003, line_x=F.OUT_X, half_w=F.GOAL_W / 2, h=F.GOAL_H, touch_y=F.OUT_Y))
        self._gc_ev, self._gc_lt = 0, None
        self.queue: list = []
        self.events: list = []
        self.radio_until: dict = {}  # rid -> game time its RobotCommand lapses (the firmware's command timeout)
        self.radio_last: dict = {}   # rid -> its last RobotCommand's result (a command event only when it changes)
        self._ev_seen = 0
        self.pair_last = {}
        self.k = 0
        self.mj = mujoco
        # the frames the cameras show (vision latency): qpos after each control step, the newest last
        self.vision_delay = max(0, int(vision_delay_steps))
        self.vision_period = max(1, int(vision_period))  # the cameras take a frame every vision_period control steps
        self.qpos_hist: list = [(self.k, d.qpos.copy())]
        # SSL-Vision's detection frames for the players (the main perception of Division A, sim/vision.py); the noise
        # comes from its own stream: the physics never depends on it
        self.ssl_vision = None
        if ssl_vision:
            from .vision import Vision

            self.ssl_vision = Vision(RNG.stream(cfg, "vision"), proc=vision_proc)
            self.ssl_vision.capture(self)
            self.referee.camera_ball = True  # soccer_ssl-18: a placement counts on the ball the cameras see

    # ------------------------------------------------------------------------------------------------ robots
    def _reset_robot(self, rid, pose):
        rig = self.rigs[rid]
        self.avoid.pop(rid, None)  # a robot moved by the handler or the referee forgets its detour
        self.base[rid].set_pose(self.data, pose)
        if hasattr(rig, "place"):  # line A (interfaces v1.1): teleport at rest, hold there
            rig.place(self.data, *pose)
        elif hasattr(rig, "reset"):
            rig.reset(pose, self.data)
        else:
            rig.set_base_target(*pose)

    def robot_pose(self, rid):
        p, v = self.base[rid].pose_vel(self.data.qpos, self.data.qvel)
        return tuple(float(a) for a in p), tuple(float(a) for a in v)

    def robot_poses(self) -> dict:
        """{rid: (x, y, yaw)} of every robot: robot_pose's pose, the same floats, from one read of qpos"""
        if getattr(self, "_pose_q", None) is None:
            planar = all(self.base[rid].kind == "planar" for rid in self.ids)
            self._pose_q = np.array([self.base[rid].q for rid in self.ids], int) if planar else False
            self._pose_v = np.array([self.base[rid].v for rid in self.ids], int) if planar else False
        if self._pose_q is False:
            return {rid: self.robot_pose(rid)[0] for rid in self.ids}
        return dict(zip(self.ids, map(tuple, self.data.qpos[self._pose_q].tolist())))

    def kick_point(self, rid):
        """world (x, y) where the ball rests against the robot's kicker (its 'kick' / 'kicker' site)."""
        h = self.handles["robots"][rid]
        sites = hget(h, "sites")
        name = sites["kick"] if isinstance(sites, dict) and "kick" in sites else hget(h, "kicker_site")
        sid = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_SITE, name)
        self.mj.mj_forward(self.model, self.data)
        return float(self.data.site_xpos[sid][0]), float(self.data.site_xpos[sid][1])

    def remove_robot(self, rid):
        self.on_field[rid] = False
        self._reset_robot(rid, park_pose(*rid))

    def return_robot(self, rid, pose):
        self.on_field[rid] = True
        self._reset_robot(rid, pose)

    def substitute_out(self, team, number) -> str:
        """§9.2: take a robot off from the substitution area (the agent's robot handler)."""
        rid = (team, int(number))
        self.referee.robots = self._robot_table()
        self.referee.ball = np.r_[self.ball.pos, self.ball.vel].astype(float)
        if not self.referee.can_substitute_out(rid):
            return "not_in_substitution_area"
        self.remove_robot(rid)
        self.referee.on_field[rid] = False
        self.referee.event("ROBOT_SUBSTITUTED_OUT", team, rid)
        self.mj.mj_forward(self.model, self.data)
        return "ok"

    # ------------------------------------------------------------------------------------------------ skills
    def apply(self, team, number, skill, args=None) -> dict:
        """A skill command for robot (team, number) in the team's frame (interfaces v1 §2; proposal §5.1):
        move(x, y, theta, t=None, v_end=None), kick(speed, mode="flat"|"chip", armed_for=0), dribble(rpm).
        Validated now, carried out at the next control step. t is the world time (s) to arrive by."""
        rid = (team, int(number))
        if rid not in self.rigs:
            return dict(status="refused", reason="no_such_robot")
        if not self.on_field[rid]:
            return dict(status="refused", reason="robot_off_field")
        if skill not in SKILLS + FIRMWARE:
            return dict(status="refused", reason="unknown_skill")
        args = dict(args or {})
        for k, v in args.items():
            if v is not None and k != "mode" and not np.all(np.isfinite(np.asarray(v, float))):
                return dict(status="refused", reason=f"non_finite_{k}")
        self.queue.append((rid, skill, args))
        return dict(status="queued", effective_step=self.k + 1)

    def execute(self, team, number, skill, args=None) -> dict:
        """A command for robot (team, number) carried out NOW, at the control-step boundary (the plugin calls it when
        the core applies an act, right before step()): the skills move / kick / dribble (team frame, skill_api.py) and
        the robot handler's substitute. Returns the immediate feedback (status, eta, target ...), also kept as a
        "skill" event. Unlike apply() (queue for the next step) the result is known at once; both take effect at the
        same physics step."""
        rid = (team, int(number))
        if rid not in self.rigs:
            return dict(status="refused", reason="no_such_robot")
        if skill not in COMMANDS:
            return dict(status="refused", reason="unknown_skill")
        if skill == "substitute":
            return self._substitute(rid, (args or {}).get("to"))
        if not self.on_field[rid]:
            return dict(status="refused", reason="robot_off_field")
        return self._execute(rid, skill, dict(args or {}))

    def _substitute(self, rid, to) -> dict:
        """the robot handler (§5.5.1, §9.2, S11): off = after a card, while the team has too many robots on the field,
        any robot named is taken off; otherwise from the substitution area only. on = nothing (status "automatic",
        soccer_ssl-17): the platform brings robots back for both teams alike (Referee._auto_returns); up to
        soccer_ssl-14 `on` put the robot back at once, with no wait, a right only a team with a program had."""
        team, number = rid
        res = dict(type="skill", robot=f"{team}{number}", skill="substitute", to=to, t=round(float(self.data.time), 4))
        ref = self.referee
        if to == "off":
            if not self.on_field[rid]:
                res["status"] = "already_off_field"
            elif sum(1 for r in self.ids if r[0] == team and self.on_field[r]) > ref.allowed(team):
                self.remove_robot(rid)
                ref.on_field[rid] = False
                ref.card_offender[team] = None
                ref.event("ROBOT_SUBSTITUTED_OUT", team, rid, reason="card")
                self.mj.mj_forward(self.model, self.data)
                res["status"] = "ok"
            else:
                res["status"] = self.substitute_out(team, number)
        elif to == "on":
            res["status"] = "already_on_field" if self.on_field[rid] else "automatic"
        else:
            res["status"] = "refused"
        self.events.append(res)
        return res

    # ------------------------------------------------------------------------------------------------ move's speed, detours
    def _set_speed(self, rid, v):
        """A move's cruise speed limit (skill_api.py max_speed): the rig's base limits with the speed lowered to v;
        acceleration, braking and jerk stay the robot's. v None or at least the robot's speed: the robot's own limits
        (a command without max_speed, e.g. one recorded before soccer_ssl-5 or a direct World call). Returns the speed
        in force."""
        rig, full = self.rigs[rid], self.full_lim.get(rid)
        if full is None or not hasattr(rig, "pb"):  # a body without the library's setpoint generator: its own limits
            return None
        top = float(full.speed) if FAST_EXEC and type(full.speed) is float else float(np.max(full.speed))
        if v is None or float(v) >= top - 1e-9:
            lim = full
        else:
            sp = np.minimum(full.speed, float(v)) if isinstance(full.speed, np.ndarray) else float(v)
            lim = dataclasses.replace(full, speed=sp)
        rig.base_lim = lim
        rig.pb.lim = lim
        return float(lim.speed) if FAST_EXEC and type(lim.speed) is float else float(np.max(lim.speed))

    AVOID_LOOK = 0.6  # m: a detour aims this far beyond the tangent point (the setpoint generator brakes towards a
    # pose target, so a robot slows while it goes round: measured about 2.3 m/s past a circle at the default speed)
    AVOID_EXTRA = 0.01  # m: the tangent is taken at r + this, so the robot's centre passes outside r

    def _detour(self, A, p):
        """the detour point of a move with obstacles from the robot's position p (world frame), or None when the
        straight line to the target crosses none of the circles (skill_api.py: the first circle on the way, its
        tangent on the shorter side, kept for that circle until the move ends)."""
        gx, gy = A["goal"][0], A["goal"][1]
        px, py = float(p[0]), float(p[1])
        dx, dy = gx - px, gy - py
        D = math.hypot(dx, dy)
        if D < 1e-6:
            return None
        best = None
        for i, (cx, cy, r) in enumerate(A["circles"]):
            if r <= 0.0 or math.hypot(gx - cx, gy - cy) < r:  # a target inside the circle: the circle is ignored
                continue
            dc = math.hypot(cx - px, cy - py)
            if dc <= r:  # the robot inside the circle: it leaves on its straight line
                continue
            u = ((cx - px) * dx + (cy - py) * dy) / D  # along the line
            uu = min(max(u, 0.0), D)
            if math.hypot(px + dx / D * uu - cx, py + dy / D * uu - cy) >= r:
                continue
            if best is None or u < best[0]:
                best = (u, i, cx, cy, r, dc)
        if best is None:
            return None
        _, i, cx, cy, r, dc = best
        R = min(r + self.AVOID_EXTRA, dc * (1.0 - 1e-9))
        alpha = math.asin(R / dc)
        base = math.atan2(cy - py, cx - px)
        lt = math.sqrt(max(0.0, dc * dc - R * R))
        side = A["side"].get(i)
        if side is None:  # the shorter way round: robot -> tangent point -> target
            lengths = []
            for sd in (1.0, -1.0):
                a = base + sd * alpha
                tx, ty = px + lt * math.cos(a), py + lt * math.sin(a)
                lengths.append(lt + math.hypot(gx - tx, gy - ty))
            side = 1.0 if lengths[0] <= lengths[1] else -1.0
            A["side"][i] = side
        a = base + side * alpha
        L = lt + self.AVOID_LOOK
        lx, ly = F.WALL_X - F.ROBOT_R, F.WALL_Y - F.ROBOT_R
        return (float(np.clip(px + L * math.cos(a), -lx, lx)), float(np.clip(py + L * math.sin(a), -ly, ly)))

    def _avoid_step(self, rid):
        """once per control step for a move with obstacles: head for the detour point while the straight line is
        blocked, then the move itself (its t and v_end) once the way is clear."""
        A = self.avoid[rid]
        if not self.on_field[rid]:
            self.avoid.pop(rid, None)
            return
        rig = self.rigs[rid]
        wp = self._detour(A, self.robot_pose(rid)[0])
        if wp is None:
            if A["detour"] is not None:
                A["detour"] = None
                rig.set_base_target(*A["goal"], t=A["t"], v_end=A["v_end"])
            return
        last = A["detour"]
        if last is None or math.hypot(wp[0] - last[0], wp[1] - last[1]) > 0.02:
            A["detour"] = wp
            rig.set_base_target(wp[0], wp[1], A["goal"][2])

    def _execute(self, rid, skill, a):
        rig = self.rigs[rid]
        s = attack_sign(rid[0], min(self.referee.half, 2))
        rnd = _RND if (_RND is not None and FAST_EXEC) else round   # round(x, n), the same floats, in C
        res = dict(type="skill", robot=f"{rid[0]}{rid[1]}", skill=skill, t=rnd(float(self.data.time), 4))
        if skill == "radio":
            return self._radio(rid, rig, a)
        if skill != "move":
            self.avoid.pop(rid, None)
            if skill in FIRMWARE:  # the low level's base commands run at the robot's own limits
                self._set_speed(rid, None)
        if skill == "move":
            cap = self._set_speed(rid, a.get("max_speed"))
            if cap is not None and a.get("max_speed") is not None:
                res["max_speed"] = round(cap, 4)
            x, y, yaw = to_world(s, float(a["x"]), float(a["y"]), float(a.get("theta") or 0.0))
            lx, ly = F.WALL_X - F.ROBOT_R, F.WALL_Y - F.ROBOT_R
            if FAST_EXEC:   # np.clip's result on two floats without numpy (NaN kept, the bound when equal)
                cx, cy = _clipf(float(x), -lx, lx), _clipf(float(y), -ly, ly)
            else:
                cx, cy = float(np.clip(x, -lx, lx)), float(np.clip(y, -ly, ly))
            ve = a.get("v_end") or (0.0, 0.0)
            vex, vey = (ve[0], ve[1]) if s > 0 else (-ve[0], -ve[1])
            r = rig.set_base_target(cx, cy, wrap(yaw), t=a.get("t"), v_end=(vex, vey))
            self.avoid.pop(rid, None)
            if a.get("avoid"):  # obstacles named by the player (team frame -> world, as the target)
                circles = []
                for ox, oy, orad in a["avoid"]:
                    wx, wy, _ = to_world(s, float(ox), float(oy), 0.0)
                    circles.append((wx, wy, float(orad)))
                A = dict(goal=(cx, cy, wrap(yaw)), t=a.get("t"), v_end=(vex, vey), circles=circles, side={},
                         detour=None)
                self.avoid[rid] = A
                self._avoid_step(rid)
                res["avoiding"] = A["detour"] is not None
            res["status"] = "clipped" if (cx, cy) != (x, y) else (r or {}).get("status", "ok")
            if isinstance(r, dict) and "eta" in r:
                res["eta"] = r["eta"]
            tx, ty, tyaw = to_team(s, cx, cy, wrap(yaw))
            res["target"] = [rnd(tx, 4), rnd(ty, 4), rnd(tyaw, 4)]
        elif skill == "vel":  # the robot's own frame: no team / world frame change
            r = rig.set_base_velocity(float(a["vx"]), float(a["vy"]), float(a["omega"]), a.get("hold_s"))
            res["status"], res["until"] = r["status"], r["until"]
        elif skill == "kick":
            res["status"] = rig.kick(float(a.get("speed", 0.0)), a.get("mode", "flat"), float(a.get("armed_for", 0.0)))
            if res["status"] == "kicker_not_ready":
                k = rig.kicker
                res["wait_s"] = round(k.wait_s(k.need(float(a.get("speed", 0.0)), a.get("mode", "flat"))), 3)
        else:
            res["status"] = rig.dribble(float(a.get("rpm", 0.0))) or "ok"
        self.events.append(res)
        return res

    def _radio(self, rid, rig, a) -> dict:
        """One robot's RobotCommand of the SSL simulation protocol (lowlevel_api.py; the ER-Force simulator's
        SimRobot::setCommand / begin): the robot's WHOLE command, replacing its previous one. move = [forward, left,
        angular] (robot frame) or None (no drive: the base brakes to rest at its limits); kick_speed > 0 arms the kicker
        until the command lapses (kick_angle > 0: the chip kicker at its fixed angle), 0 disarms it; dribbler_speed
        (rpm), 0 = off. The command lapses after the firmware's command timeout (Rig.cmd_timeout, body.toml [drive]
        command_timeout_s = 0.1 s) unless the next one comes: the base brakes to rest (Rig, event base_timeout), the
        dribbler stops and the kicker is disarmed (World.step). A command event is kept only when the robot's result
        changes (a team sends every robot's command every frame)."""
        self.avoid.pop(rid, None)
        self._set_speed(rid, None)
        n_ev = len(rig.events)
        f, l, w = a.get("move") or (0.0, 0.0, 0.0)
        r = rig.set_base_velocity(float(f), float(l), float(w), None)
        out = dict(status=r["status"], until=r["until"])
        rpm = float(a.get("dribbler_speed") or 0.0)
        out["dribbler"] = (rig.dribble(rpm) or "ok") if rpm > 0.0 else "off"
        if rpm <= 0.0:
            rig.dribble(0.0)
        ks = float(a.get("kick_speed") or 0.0)
        k = rig.kicker
        if ks > 0.0:
            chip = float(a.get("kick_angle") or 0.0) > 0.0
            mode = "chip" if chip else "flat"
            out["kick"] = rig.kick(ks, mode, rig.cmd_timeout)
            out["kick_angle_used"] = round(math.degrees(k.chip_angle), 3) if chip else 0.0
            if out["kick"] == "kicker_not_ready":
                out["wait_s"] = round(k.wait_s(k.need(min(ks, k.chip_max if chip else k.flat_max), mode)), 3)
        else:
            k.armed, k.pending = None, None
            out["kick"] = "off"
        self.radio_until[rid] = r["until"]
        key = (out["status"], out["kick"], out["dribbler"])
        if self.radio_last.get(rid) == key:
            del rig.events[n_ev:]                 # the same result as the robot's previous command: no new events
        else:
            self.radio_last[rid] = key
            self.events.append(dict(type="skill", robot=f"{rid[0]}{rid[1]}", skill="radio",
                                    t=round(float(self.data.time), 4), **out))
        out["ball_in_beam"] = bool(rig._ball_near(self.data) and rig.ball_in_beam())   # the reply's feedback
        return out

    def _radio_timeouts(self):
        """the firmware's command timeout of the radio commands (World._radio): a robot whose RobotCommand lapsed
        stops its dribbler and disarms its kicker (its base brakes by itself, Rig's velocity mode)."""
        t = float(self.data.time)
        for rid, until in list(self.radio_until.items()):
            if t >= until - 1e-9:
                rig = self.rigs[rid]
                rig.dribble(0.0)
                rig.kicker.armed, rig.kicker.pending = None, None
                del self.radio_until[rid]
                self.radio_last.pop(rid, None)

    # ------------------------------------------------------------------------------------------------ stepping
    def _robot_table(self):
        if getattr(self, "_pose_q", None) is None:
            self.robot_poses()
        if self._pose_q is False:
            out = {}
            for rid in self.ids:
                p, v = self.robot_pose(rid)
                out[rid] = (p[0], p[1], p[2], v[0], v[1], v[2])
            return out
        d = self.data                                        # robot_pose's floats, one read of qpos and qvel
        return dict(zip(self.ids, map(tuple, np.hstack([d.qpos[self._pose_q], d.qvel[self._pose_v]]).tolist())))

    def step(self):
        """one 10 ms control step."""
        m, d, mj = self.model, self.data, self.mj
        if self.referee.stage == "POST_GAME":
            return
        for rid, skill, a in self.queue:
            if self.on_field[rid]:
                self._execute(rid, skill, a)
        self.queue = []
        if self.radio_until:
            self._radio_timeouts()
        for rid in list(self.avoid):  # the moves with obstacles: detour or straight, from where the robot is now
            self._avoid_step(rid)
        d.xfrc_applied[self.ball.body] = 0.0  # (the stub's dribbler; line A uses qfrc_applied: untouched)
        if self.group is not None:
            self.group.step(d)
        else:
            for rig in self.rig_list:
                rig.step(m, d)
        n = SUBSTEPS
        touches, pairs, crashes = [], [], []
        N = len(self.ids)
        nat = None
        if self.group is not None and NATIVE_STEP:
            # the loop below in C with the GIL released (bodies/ssl_robot/body.py Group.substeps_native), bit for
            # bit; the contact bookkeeping of a physics step whose contacts involve a robot is called back right after it
            found = {}
            nat = self.group.substeps_native(m, d, n, self.vel_idx, self._geom_robot64, self.ball.qa, self.ball.va,
                                             lambda k, vprev: found.__setitem__(k, self._contacts(d, vprev, crashes)))
        if nat is not None:
            sub_t, ballk, _ = nat
            for k in range(n):
                tk, pk = found.get(k) or (set(), set())
                touches.append(tk)
                pairs.append({(self.ids[a], self.ids[b]) for a, b in pk})
        else:
            sub_t = np.empty(n)
            ballk = np.empty((n, 6))
            for k in range(n):
                vprev = d.qvel[self.vel_idx]  # (N, 2) base velocities just before the step
                if self.group is not None:  # interfaces v1.1: servo, dribbler, kicker at 1 kHz
                    self.group.substep(d)
                else:
                    for rig in self.substep_rigs:
                        rig.substep(m, d)
                mj.mj_step(m, d)
                sub_t[k] = d.time
                ballk[k, :3] = self.ball.pos
                ballk[k, 3:] = self.ball.vel
                tk, pk = self._contacts(d, vprev, crashes)
                touches.append(tk)
                pairs.append({(self.ids[a], self.ids[b]) for a, b in pk})
        self.k += 1
        kicks = self._rig_events(sub_t)
        snap = dict(
            t=float(d.time),
            dt=CONTROL_DT,
            robots=self._robot_table(),
            on_field=dict(self.on_field),
            sub_t=sub_t,
            ball=ballk,
            touches=touches,
            kicks=kicks,
            crashes=crashes,
            pairs=pairs,
        )
        if self.ssl_vision is not None and self.referee.state == "BALL_PLACEMENT":
            snap["ball_frames"] = self._delivered_ball_frames()
        actions = self.referee.update(snap)
        if actions:
            self._act(actions)
        ev = self.referee.events
        if len(ev) > self._ev_seen:
            self.events.extend(ev[self._ev_seen :])
            self._ev_seen = len(ev)
        self._goal_chain_step()
        assert N == len(self.ids)
        self.qpos_hist.append((self.k, d.qpos.copy()))
        if self.ssl_vision is not None:
            self.ssl_vision.capture(self)
        if len(self.qpos_hist) > self.vision_delay + self.vision_period:
            del self.qpos_hist[0]

    def _contacts(self, d, vprev, crashes):
        """one physics step's contacts (step's loop, right after mj_step): the robots touching the ball and the robot
        pairs in contact (as robot indices); a new collision of a pair goes to crashes"""
        nc = d.ncon
        tk, pk = set(), set()
        if nc:
            # the contacts' geoms as robot indices (-1: none), in Python (a handful of contacts per physics step;
            # the sets are filled in the order of the former array version: ball-robot pairs of either order,
            # then the robot pairs in contact order)
            gl = d.contact.geom[:nc].tolist()
            gr = self.geom_robot_list
            bg = self.ball_geom
            rr = [(gr[g0], gr[g1]) for g0, g1 in gl]
            for (g0, g1), (r0, r1) in zip(gl, rr):
                if g0 == bg and r1 >= 0:
                    tk.add(self.ids[r1])
            for (g0, g1), (r0, r1) in zip(gl, rr):
                if g1 == bg and r0 >= 0:
                    tk.add(self.ids[r0])
            for i, j in ((r0, r1) for r0, r1 in rr if r0 >= 0 and r1 >= 0 and r0 != r1):
                a, b = (int(i), int(j)) if i < j else (int(j), int(i))
                if (a, b) in pk:
                    continue
                pk.add((a, b))
                if d.time - self.pair_last.get((a, b), -1e9) > 0.1 + 1e-9:  # a new collision (S1)
                    qa, qb = self.ids[a], self.ids[b]
                    crashes.append(
                        dict(
                            t=float(d.time),
                            a=qa,
                            b=qb,
                            pa=self.robot_pose(qa)[0][:2],
                            pb=self.robot_pose(qb)[0][:2],
                            va=tuple(vprev[a]),
                            vb=tuple(vprev[b]),
                        )
                    )
            for key in pk:
                self.pair_last[key] = float(d.time)
        return tk, pk

    def _delivered_ball_frames(self):
        """soccer_ssl-18: the SSL-Vision frames delivered to the players at this control step (captured DELAY_STEPS
        before), as [(t_capture, [(x, y) of each ball detection of the four cameras])] (the referee judges a ball
        placement on the ball the cameras see, Referee._placement_seen). Reads only: the same packets the players
        get."""
        v = self.ssl_vision
        kd = self.k - v.delay
        v._resolve(kd)
        out = []
        for kc, pk in v.frames:
            if kc == kd:
                balls = [(b["x"] / 1000.0, b["y"] / 1000.0) for p in pk for b in p["detection"]["balls"]]
                out.append((pk[0]["detection"]["t_capture"] if pk else kc * 0.01, balls))
        return out

    def _goal_chain_step(self):
        """the ball and the referee's touches of this control step into the goal chains (sim/goal_chain.py); reads
        only: the robots touching at the step's last sub-step and the referee's last touch when it changed (last)"""
        ref = self.referee
        lt = ref.last_touch
        touched = sorted(f"{t}{i}" for t, i in (getattr(ref, "_touching", None) or ()))
        key = (lt[0], lt[1]) if lt else None
        if lt is not None and key != self._gc_lt:
            name = f"{lt[0][0]}{lt[0][1]}"
            touched = [x for x in touched if x != name] + [name]
        self._gc_lt = key
        evs = ref.events
        new, self._gc_ev = evs[self._gc_ev :], len(evs)
        goals = [dict(t=e.get("t"), team=e.get("team"), robot=e.get("robot"), sign=int(ref.sign(e.get("team"))),
                      penalty=bool(e.get("penalty")), half=e.get("half")) for e in new if e.get("type") == "GOAL"]
        b = self.ball
        self.goal_chains.step(self.k, GC.ball_row(b.pos, b.vel, b.spin, b.d.qpos[b.qa + 3 : b.qa + 7]), touched,
                              lt is None, goals)

    def _rig_events(self, sub_t):
        """the rigs' events of this control step (dicts with "event" (line A) or "type" (stub)); a kick is a touch of
        the ball at the physics sub-step it fired in."""
        kicks = []
        for rid in self.ids:
            rig = self.rigs[rid]
            evs = rig.take_events() if hasattr(rig, "take_events") else rig.events
            for e in list(evs):
                ev = dict(e) if isinstance(e, dict) else dict(event=str(e))
                typ = ev.pop("type", None) or ev.get("event")
                ev["event"] = typ
                ev["type"] = "robot_event"
                ev["robot"] = f"{rid[0]}{rid[1]}"
                if typ == "kicked":
                    kicks.append((float(ev.get("t", sub_t[0])), rid))
                self.events.append(ev)
            if not hasattr(rig, "take_events"):
                rig.events.clear()
        return kicks

    def _act(self, actions):
        for a in actions:
            if a[0] != "place_ball" and a[1] not in self.rigs:
                continue  # a robot of a team that is not built (a practice world of opponent none)
            if a[0] == "place_ball":
                self.ball.place(a[1], a[2])
            elif a[0] == "move_robot":
                self._reset_robot(a[1], a[2])
            elif a[0] == "remove_robot":
                self.remove_robot(a[1])
            elif a[0] == "return_robot":
                self.return_robot(a[1], a[2])
        self.mj.mj_forward(self.model, self.data)

    def run(self, seconds: float, policy=None):
        """step for `seconds` of world time; policy(world) may issue commands before each step."""
        for _ in range(int(round(seconds / CONTROL_DT))):
            if self.referee.stage == "POST_GAME":
                break
            if policy is not None:
                policy(self)
            self.step()

    # ------------------------------------------------------------------------------------------------ views
    def snapshot(self) -> dict:
        """the truth, for the referee's record and the match log (never for a player)."""
        robots = []
        for rid in self.ids:
            p, v = self.robot_pose(rid)
            st = self.rigs[rid].state() if hasattr(self.rigs[rid], "state") else {}
            robots.append(
                dict(
                    team=rid[0],
                    number=rid[1],
                    on_field=self.on_field[rid],
                    pose=[round(x, 5) for x in p],
                    vel=[round(x, 5) for x in v],
                    rig=st,
                )
            )
        return dict(
            t=round(float(self.data.time), 4),
            step=self.k,
            revision=REVISION,
            ball=dict(pos=[round(float(x), 5) for x in self.ball.pos], vel=[round(float(x), 5) for x in self.ball.vel]),
            robots=robots,
            referee=self.referee.status(),
        )

    def vision_frame(self):
        """(step, qpos) of the frame the cameras show now: the state VISION_DELAY_STEPS control steps ago (the
        oldest kept frame early in a match). Pure."""
        if self.vision_period == 1:
            return self.qpos_hist[0]
        want = (max(0, self.k - self.vision_delay) // self.vision_period) * self.vision_period
        return next((h for h in self.qpos_hist if h[0] == want), self.qpos_hist[0])

    def sign(self, team) -> int:
        """+1 if `team` attacks +x (world) now (the shoot-out keeps the second half's ends)."""
        return attack_sign(team, min(self.referee.half, 2))

    def own_state(self, rid, mode: str = "exact") -> dict:
        """What robot rid's own sensors and controller know (team frame): pose and velocity (exact here, declared,
        S14), the bar, the capacitor, the armed kick, the break beam, its target and eta. No ball,
        no other robot (the grip's internal state `dribbler_engaged` is not a sensor and is left out).
        mode "vision" (the match option own_state = "vision"): what a real SSL team's radio feedback carries,
        no pose and no velocity (OWN_STATE_VISION_DROP: pose, vel, vel_body and what the skill controller computes
        from the exact pose, eta and avoiding); the team finds its robots in SSL-Vision's detections as everything
        else."""
        rnd = _RND if (_RND is not None and FAST_EXEC) else round   # round(x, n), the same floats, in C
        s = self.sign(rid[0])
        out = dict(number=rid[1], on_field=bool(self.on_field[rid]))
        if not self.on_field[rid]:
            return out
        st = self.rigs[rid].state() if hasattr(self.rigs[rid], "state") else {}
        if mode == "vision":
            st = {k: v for k, v in st.items() if k not in OWN_STATE_VISION_DROP}
        else:
            p, v = self.robot_pose(rid)
            x, y, yaw = to_team(s, p[0], p[1], p[2])
            vx, vy = vec_to_team(s, v[0], v[1])
            out.update(pose=[rnd(x, 5), rnd(y, 5), rnd(yaw, 5)],
                       vel=[rnd(vx, 5), rnd(vy, 5), rnd(v[2], 5)])
        if "vel_body" in st:
            out["vel_body"] = [rnd(float(a), 5) for a in st["vel_body"]]
        for k in ("dribbler_rpm", "dribbler_target_rpm", "kicker_charge", "kicker_wait_max_s", "ball_in_beam"):
            if k in st:
                out[k] = rnd(float(st[k]), 3) if isinstance(st[k], float) else st[k]
        if "kicker_armed" in st:
            out["kicker_armed"] = st["kicker_armed"]
        tg = st.get("target")
        A = self.avoid.get(rid)
        if A is not None:  # a move with obstacles: its own target (the detour point is the controller's)
            if mode != "vision":
                out["avoiding"] = A["detour"] is not None
            if tg:
                g = A["goal"]
                tg = dict(tg, x=g[0], y=g[1], yaw=g[2], t=A["t"], v_end=A["v_end"])
        if tg:
            tx, ty, tyaw = to_team(s, tg["x"], tg["y"], tg["yaw"])
            ve = vec_to_team(s, *tg["v_end"]) if tg.get("v_end") is not None else (0.0, 0.0)
            out["target"] = dict(
                x=rnd(tx, 4),
                y=rnd(ty, 4),
                theta=rnd(tyaw, 4),
                t=tg.get("t"),
                v_end=[rnd(float(ve[0]), 4), rnd(float(ve[1]), 4)],
            )
        if st.get("eta") is not None:
            out["eta"] = st["eta"]
        if st.get("base_cmd") is not None:  # the velocity command in force (the low level)
            bc = st["base_cmd"]
            out["base_cmd"] = dict(vel_body=[rnd(float(x), 4) for x in bc["vel_body"]], until=bc["until"],
                                   lapsed=bc["lapsed"])
        return out

    def own_event(self, e: dict, team: str):
        """A rig or skill event of `team`'s own robots as the team sees it (None for anything else): the robot as its
        number, only the fields its own sensors know (OWN_EVENT_FIELDS)."""
        r = e.get("robot") or ""
        if not r.startswith(team):
            return None
        num = int(r[len(team) :])
        if e.get("type") == "skill":
            keep = {k: v for k, v in e.items() if k not in ("type", "robot")}
            return dict(kind="command", robot=num, **keep)
        if e.get("type") == "robot_event":
            name = e.get("event")
            if name not in OWN_EVENT_FIELDS:
                return None
            out = dict(kind=name, robot=num, **{k: e[k] for k in OWN_EVENT_FIELDS[name] if k in e})
            if "ball" in out:
                out["ball_in_beam"] = out.pop("ball")
            return out
        return None

    def truth_view(self, team, them: bool = True) -> dict:
        """The truth in `team`'s frame, for the scripted opponents only (never a player's observation): the game
        time, the ball (position, velocity), both teams' robots (pose, velocity, on the field) and the referee's
        status with `us` / `them` (them=False: `them` left out)."""
        s = self.sign(team)
        bp, bv = self.ball.pos, self.ball.vel
        bx, by = to_team(s, float(bp[0]), float(bp[1]))
        bvx, bvy = vec_to_team(s, float(bv[0]), float(bv[1]))

        def robots(tm):
            out = {}
            for rid in self.ids:
                if rid[0] != tm:
                    continue
                p, v = self.robot_pose(rid)
                x, y, yaw = to_team(s, p[0], p[1], p[2])
                vx, vy = vec_to_team(s, v[0], v[1])
                out[rid[1]] = dict(on_field=bool(self.on_field[rid]), pose=[x, y, yaw], vel=[vx, vy, v[2]])
            return out

        return dict(
            t=float(self.data.time),
            step=self.k,
            team=team,
            ball=dict(pos=[bx, by, float(bp[2])], vel=[bvx, bvy, float(bv[2])]),
            us=robots(team),
            **({"them": robots(other(team))} if them else {}),
            referee=self.referee_view(team),
        )

    def referee_view(self, team) -> dict:
        """The game controller's information as `team` sees it (rulebook §2.3.2; team frame, us / them)."""
        st = self.referee.status()
        s = self.sign(team)
        who = {team: "us", other(team): "them", None: None}
        nc = st.get("next_command")
        px, py = to_team(s, *st["placement"])
        out = dict(
            stage=st["stage"],
            half=st["half"],
            command=st["command"],
            for_team=who.get(st["for_team"]),
            next_command=None if not nc else [nc[0], who.get(nc[1])],
            play_time=st["play_time"],
            time_left=st["time_left"],
            score={"us": st["score"][team], "them": st["score"][other(team)]},
            fouls={"us": st["fouls"][team], "them": st["fouls"][other(team)]},
            yellow_cards_left_s={"us": st["yellow_cards"][team], "them": st["yellow_cards"][other(team)]},
            red_cards={"us": st["red_cards"][team], "them": st["red_cards"][other(team)]},
            allowed_robots={"us": st["allowed_robots"][team], "them": st["allowed_robots"][other(team)]},
            on_field={
                "us": sum(1 for r in self.ids if r[0] == team and self.on_field[r]),
                "them": sum(1 for r in self.ids if r[0] != team and self.on_field[r]),
            },
            placement=[round(px, 4), round(py, 4)],
            placement_time_left=st["placement_time_left"],  # BALL_PLACEMENT (Division A): seconds left to place
            placement_failures={"us": st["placement_failures"][team], "them": st["placement_failures"][other(team)]},
            robot_placement=st["robot_placement"],  # Division A: the robots place the ball (B: the referee)
            keeper=st["keeper"],
            attack_sign=s,
            winner=who.get(st["winner"]),
        )
        rd = self.referee.remove_deadline.get(team)
        if rd is not None:
            out["remove_robot_within_s"] = round(max(0.0, rd - self.referee.t), 2)
        so = st.get("shootout")
        if so:
            out["shootout"] = dict(
                goals={"us": so["goals"][team], "them": so["goals"][other(team)]},
                kicks={"us": list(so["kicks"][team]), "them": list(so["kicks"][other(team)])},
            )
        return out

    def drain_events(self) -> list:
        ev, self.events = self.events, []
        return ev
