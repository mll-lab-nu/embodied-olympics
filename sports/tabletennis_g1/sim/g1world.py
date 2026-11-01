"""The table-tennis world of tabletennis_g1: one or two Unitree G1 humanoids (the robot library, bodies/unitree_g1),
each holding a real racket in its right hand, at the two ends of the venue's table (scene/tt_venue.xml: the ball,
table, net and floor of sports/tabletennis revision wallclock-15, realistic restitution).

    W = World(("A", "B"))                    # robot A at y < 0 facing +y, robot B at y > 0 facing -y
    W.place_all()                            # both standing still in the ready pose at home (each point, rule G3)
    W.robots["A"].command(W.d, q=..., kp=..., kd=..., walk=...)   # the robot's joint interface (OpenArbiter)
    W.step()                                 # one 10 ms control step: 10 physics steps of 1 ms

The robot (rule G1 in sport.toml): bodies/unitree_g1 (g1-7: MuJoCo Menagerie's model, Unitree's armature per motor, URDF limits and
motor torque-speed curves, the joint sensors of body.toml [sensing], self-collision pairs of body.toml [self_collision]) with the library's paddle on the right wrist
mount, re-weighed to a real racket (blade with rubbers 0.145 kg, handle and wrist connector 0.075 kg). Its 29 joints
are driven through the library's open-control arbiter (bodies/control/opencontrol.py OpenArbiter, gains "capped": PD
at 1 kHz on the joint sensors' reading (seeded by the match seed, both robots alike), targets held over the 10 ms
step, saturated at the joint ranges and speed limits, the agent's gains any non-negative value clipped at the
simulator's stability bound ([lowlevel.stability]), no feed-forward, every torque through the motor curves); no
walking policy (g1tt-10, framework v0.1: the rig's walker slot is seat/lib/g1_hold.py's "hold", the legs are the
program's from every point's start; up to g1tt-9 FALCON's walking policy was an optional service, "falcon_legs").

The real-limit rules of the table-tennis family, applied to the G1 (rule G2):
  joint-velocity reflex  a joint faster than REFLEX x its URDF speed -> the robot stops: its joints hold the pose of the
                         trigger at the gains in force for REFLEX_RECOVER_S, commands are refused meanwhile, then the
                         robot holds that pose until its next command
  collision reflex       the robot's links or racket pressing on the table with more than COLLISION_REFLEX_N -> the same
                         (re-armed after COLLISION_REARM_STEPS physics steps off the table)
  fall                   pelvis below FALL_Z above the floor or tilted more than 60 degrees: the robot lies where it fell
                         (joints held) until the point ends
  self-collision         physical (the racket and arm can hit the torso); recorded (onsets above SELFCOL_N, the peak)
Plain float64 numpy and MuJoCo, single thread: deterministic. Each robot's own frame: A's is the world, B's is the world
turned by 180 degrees about z (x, y, z) -> (-x, -y, z): both robots stand at home (-0.30, -1.52) in their own frame.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import mujoco as mj

HERE = Path(__file__).resolve().parent
for _root in (HERE.parent.parent, HERE.parent.parent.parent):   # sim/ in a task (bodies/ next to the sport); the repo
    if (_root / "bodies" / "servo.py").is_file():
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))
        break

VENUE = HERE / "scene" / "tt_venue.xml"
CONTROL_DT = 0.01                       # the control step
SUBSTEPS = 10                           # physics steps of 1 ms per control step
MERGE_GAP_S = 0.005                     # contacts with the same object closer than this in time count as one
FLOOR_Z = -0.76
END_Y = -1.37                           # your end line (own frame)
TABLE_X, TABLE_Y, NET_Z = 0.7625, 1.37, 0.1525
BALL_R = 0.02
REFLEX = 1.05                           # x the URDF joint speed: the joint-velocity reflex
REFLEX_RECOVER_S = 1.0
COLLISION_REFLEX_N = 20.0
COLLISION_REARM_STEPS = 100             # physics steps (0.1 s) off the table before the collision reflex re-arms
FALL_Z = 0.45                           # pelvis height above the floor below which the robot has fallen
FALL_UP = 0.5                           # cos(60 deg): the pelvis tilted more than this has fallen
SELFCOL_N = 20.0                        # self-contact force recorded as an event
BLADE_KG, HANDLE_KG = 0.145, 0.075      # a real racket (blade + rubbers; handle + printed wrist connector)
BLADE_PAIR = dict(solref="-600000 -121.06", friction="0.8 0.8 0.005 0.0001 0.0001", solimp="0.98 0.99 0.001 0.5 2",
                  solreffriction="-0.0 -200.0")   # the ball-blade pair of the venue (normal restitution 0.80)
HOME = np.array([-0.30, -1.52])         # every point starts with the pelvis here (own frame): 0.15 m behind the end
                                        # line, 0.30 m to the left (the forehand side towards the table's centre)
SIDES = ("A", "B")
OTHER = {"A": "B", "B": "A"}
PREFIX = {"A": "A_", "B": "B_"}
MIR = np.array([-1.0, -1.0, 1.0])
WALKER = "hold"                         # g1tt-10 (framework v0.1, [seat.low] policies = []): no walking policy (seat/lib/
                                        # g1_hold.py); g1tt-1 to -9: "falcon_legs", FALCON as an optional walking service
# The ready pose every point starts in (29 joints, Unitree SDK order): knees bent, the racket in front of the body at
# about the table's height (the stance the learned striker of the reference was trained from; sport.toml G3)
READY_Q = np.array([-0.35, 0.0, 0.0, 0.75, -0.4, 0.0, -0.35, 0.0, 0.0, 0.75, -0.4, 0.0, 0.0, 0.0, 0.0,
                    0.2, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, -0.601, -0.18, 0.152, 0.596, -0.225, 1.254, -1.3])
READY_KP = np.array([40.179, 99.098, 40.179, 99.098, 28.501, 28.501, 40.179, 99.098, 40.179, 99.098, 28.501, 28.501,
                     40.179, 28.501, 28.501] + [14.251] * 5 + [16.778] * 2 + [14.251] * 5 + [16.778] * 2)
READY_KD = np.array([2.558, 6.309, 2.558, 6.309, 1.814, 1.814, 2.558, 6.309, 2.558, 6.309, 1.814, 1.814,
                     2.558, 1.814, 1.814] + [0.907] * 5 + [1.068] * 2 + [0.907] * 5 + [1.068] * 2)


def mir(v):
    return np.asarray(v, float) * MIR


def own(side, v):
    """World <-> side's own frame (B's frame is the world turned by 180 degrees about z; the map is its own inverse)."""
    return mir(v) if side == "B" else np.array(v, float)          # a copy (never a view of the live state)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


QZ_PI = np.array([0.0, 0.0, 0.0, 1.0])  # 180 degrees about z


def own_quat(side, q):
    """A world orientation (w, x, y, z) in side's own frame."""
    q = np.asarray(q, float)
    return quat_mul(QZ_PI, q) if side == "B" else q.copy()


def qrot(q, v):
    w, x, y, z = q
    qv = np.array([x, y, z])
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def g1_body():
    from bodies import load_body
    if str(HERE.parent / "seat" / "lib") not in sys.path:
        sys.path.insert(0, str(HERE.parent / "seat" / "lib"))
    import g1_hold
    g1_hold.install(READY_Q[:12])                       # the walker "hold": no policy (g1tt-10)
    return load_body("unitree_g1")


def home_world(side):
    """(x, y) of side's home in the world."""
    return own(side, np.r_[HOME, 0.0])[:2]


def yaw_of(side):
    return math.pi / 2 if side == "A" else -math.pi / 2


def scene_xml(sides=SIDES, self_collision=True) -> str:
    """The venue + one G1 per side (pelvis over its home, facing the net) with the racket on its right wrist."""
    B = g1_body()
    root = ET.parse(VENUE).getroot()
    infos = {}
    for s in sides:
        hx, hy = home_world(s)
        infos[s] = B.mount(root, PREFIX[s], (hx, hy, FLOOR_Z), yaw_of(s), hand="paddle", arm="right",
                           self_collision=self_collision)
    con = root.find("contact")
    for s in sides:
        for g in root.iter("geom"):
            n = g.get("name") or ""
            if n == PREFIX[s] + "hand_blade":
                g.set("mass", repr(BLADE_KG))
            elif n == PREFIX[s] + "hand_handle":
                g.set("mass", repr(HANDLE_KG))
        ET.SubElement(con, "pair", geom1="geom_ball", geom2=PREFIX[s] + "hand_blade", **BLADE_PAIR)
    return ET.tostring(root, encoding="unicode")


_MODEL_CACHE: dict = {}


def model(sides=SIDES, self_collision=True) -> mj.MjModel:
    key = (tuple(sides), bool(self_collision))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = scene_xml(sides, self_collision)
    return mj.MjModel.from_xml_string(_MODEL_CACHE[key])


def subtree(m, root: int) -> set:
    out = {root}
    for b in range(m.nbody):
        p = b
        while p > 0 and p not in out:
            p = int(m.body_parentid[p])
        if p in out:
            out.add(b)
    return out


class Robot:
    """One G1 of the world: its rig, its open-control arbiter (the joint interface), its reflexes and records."""

    def __init__(self, W: "World", side: str):
        from bodies.control.opencontrol import OpenArbiter
        m = W.m
        self.W, self.side, self.prefix = W, side, PREFIX[side]
        self.rig = W.B.rig(m, self.prefix, arm="right", hand="paddle", walker=WALKER)
        self.arb = OpenArbiter(self.rig, gains="capped", sensing=(W.sensing_seed, 0))   # #417: the joint sensors, the
        # match seed, stream 0 for both robots (bodies/sensing.py parity: the same noise sequence on both sides)
        self.JOINTS = list(self.arb.JOINTS)
        self.qadr, self.vadr = self.arb.qadr, self.arb.vadr
        self.root_q, self.root_v = self.rig.fqadr, self.rig.fvadr
        self.pelvis = self.rig.base_body
        self.bodies = subtree(m, self.pelvis)
        self.geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.bodies}
        gid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n)
        self.blade = gid(self.prefix + "hand_blade")
        self.site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, self.prefix + "hand_center")
        assert self.blade >= 0 and self.site >= 0
        self.vlim = self.arb.speed.copy()
        self.yaw = yaw_of(side)
        self.home = home_world(side)
        d0 = mj.MjData(m)
        d0.qpos[self.qadr] = READY_Q
        mj.mj_kinematics(m, d0)
        fz = min(d0.geom_xpos[g][2] - m.geom_size[g][0] for g in self.geoms if m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE)
        self.stand_z = float(d0.qpos[self.root_q + 2] - (fz - FLOOR_Z))
        self.n_reflex = 0
        self.n_collision_reflex = 0
        self.falls = 0
        self.fall_log: list = []
        self.selfcol_events = 0
        self.selfcol_peak = 0.0
        self.reset_records()

    def reset_records(self):
        self.hold = None                  # joint targets held while stopped (reflex) or fallen
        self.hold_until = None            # sim time the reflex ends (None with a hold: fallen until the point ends)
        self.fallen = False
        self.reflex = None                # (sim time, "speed" | "table") of the current stop
        self._off_table = COLLISION_REARM_STEPS
        self._selfcol_on = False
        self.f_table = 0.0
        self.f_self = 0.0

    # ------------------------------------------------------------------ placing
    def place(self, d):
        """Standing still in the ready pose at home (rule G3), the arbiter reset: until the robot is commanded its
        legs are held at the ready pose at the body's leg PD (the vendor's deployment gains) and the body holds its
        waist and arms (its servo gains with gravity compensation); no walker (g1tt-10: the legs are the program's
        from the start of every point)."""
        q, v = d.qpos, d.qvel
        q[self.root_q:self.root_q + 3] = [self.home[0], self.home[1], self.stand_z]
        q[self.root_q + 3:self.root_q + 7] = [math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2)]
        q[self.qadr] = READY_Q
        v[self.root_v:self.root_v + 6] = 0.0
        v[self.vadr] = 0.0
        self.rig.policy.reset()
        self.rig.walk.reset()
        self.arb.reset(d, legs="agent")                     # until commanded: the legs held at the ready pose,
        self.arb.act.reset()                                # the waist and arms held by the body in the ready pose
        self.reset_records()

    # ------------------------------------------------------------------ the joint interface
    def blocked(self) -> str | None:
        """Why the robot takes no command now (None: it does)."""
        if self.fallen:
            return "your robot has fallen: it lies until the point ends"
        if self.hold is not None:
            return (f"your robot is stopped by its {self.reflex[1] if self.reflex else ''} reflex until "
                    f"t = {self.hold_until:.2f} s")
        return None

    def command(self, d, q=None, walk=None, kp=None, kd=None, qd=None):
        """A joint command (OpenArbiter.command): None if taken, else the reason it was refused."""
        why = self.blocked()
        if why:
            return why
        return self.arb.command(d, q=q, walk=walk, qd=qd, kp=kp, kd=kd)

    # ------------------------------------------------------------------ the control step
    def begin_step(self, d):
        if self.hold is not None and self.hold_until is not None and d.time >= self.hold_until - 1e-9:
            self.hold, self.hold_until, self.reflex = None, None, None      # the reflex is over: hold this pose
            self.arb.command(d, q=d.qpos[self.qadr].copy(), kp=np.minimum(self.arb.kp, self.arb.kp_max),
                             kd=np.minimum(self.arb.kd, self.arb.kd_max))
        self.arb.begin_step(d)            # (the walker slot is "hold": no policy, nothing in the shadow)

    def apply(self, d, j):
        if self.hold is None:
            self.arb.apply(d, j)
            return
        q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
        self.arb.act.write(d, self.arb.kp * (self.hold - q) - self.arb.kd * qd)

    def after_substep(self, d):
        """The reflexes and the fall, after a physics step (f_table, f_self from the world's contact scan)."""
        if self.f_self > SELFCOL_N and not self._selfcol_on:
            self.selfcol_events += 1
        self._selfcol_on = self.f_self > SELFCOL_N
        self.selfcol_peak = max(self.selfcol_peak, self.f_self)
        self._off_table = 0 if self.f_table > COLLISION_REFLEX_N else self._off_table + 1
        if self.hold is None and not self.fallen:
            vr = float(np.max(np.abs(d.qvel[self.vadr]) / self.vlim))
            why = "speed" if vr > REFLEX else ("table" if self.f_table > COLLISION_REFLEX_N else None)
            if why:
                self.reflex = (round(float(d.time), 4), why)
                self.n_reflex += 1
                self.n_collision_reflex += why == "table"
                self.hold = d.qpos[self.qadr].copy()
                self.hold_until = float(d.time) + REFLEX_RECOVER_S
        if not self.fallen:                 # g1tt-10: scalar (x1: every physics step; was qrot with np.cross)
            j = self.root_q
            x, y = float(d.qpos[j + 4]), float(d.qpos[j + 5])
            up_z = 1.0 - 2.0 * (x * x + y * y)  # the pelvis z axis's world z (a unit quaternion w, x, y, z)
            if float(d.qpos[j + 2]) < FLOOR_Z + FALL_Z or up_z < FALL_UP:
                self.fallen = True
                self.falls += 1
                self.fall_log.append(round(float(d.time), 3))
                self.hold, self.hold_until = d.qpos[self.qadr].copy(), None

    # ------------------------------------------------------------------ the robot's own state (own frame)
    def state(self, d) -> dict:
        """What the robot's sensors and the venue's motion capture give, in its own frame: joints (encoders, the
        motors' torques), the pelvis IMU (orientation, angular velocity in the pelvis frame, gravity in the pelvis
        frame), the pelvis's position and velocity (motion capture), the racket's centre and face normal."""
        s, j, v = self.side, self.root_q, self.root_v
        R = d.xmat[self.pelvis].reshape(3, 3)
        quat = own_quat(s, d.qpos[j + 3:j + 7])
        fwd = qrot(quat, np.array([1.0, 0.0, 0.0]))
        Rp = d.site_xmat[self.site].reshape(3, 3)
        q, qd = self.arb.measured(d)          # the joint sensors' latest sample (#417: what the PD reads too)
        return dict(q=q, qd=qd, tau=d.ctrl[self.arb.aid].copy(),
                    target=self.arb.q_b.copy(), kp=self.arb.kp.copy(), kd=self.arb.kd.copy(),
                    pelvis=own(s, d.qpos[j:j + 3]), pelvis_vel=own(s, d.qvel[v:v + 3]), quat=quat,
                    gyro=d.qvel[v + 3:v + 6].copy(), gravity=R.T @ np.array([0.0, 0.0, -1.0]),
                    yaw=float(math.atan2(fwd[1], fwd[0])),
                    paddle_pos=own(s, d.site_xpos[self.site]), paddle_normal=own(s, Rp[:, 0]),
                    paddle_vel=own(s, self.W.site_vel(self.site)))

    def status(self) -> dict:
        return {"fallen": self.fallen, "reflex": None if self.hold is None or self.fallen else self.reflex[1],
                "reflex_until": None if self.hold_until is None else round(self.hold_until, 3),
                "reflexes": self.n_reflex, "falls": self.falls, "selfcol_events": self.selfcol_events}

    def memory(self) -> np.ndarray:
        return np.r_[self.arb.memory(), self.arb.act.tau, self.arb.act.h,
                     [-1.0] if self.hold is None else self.hold, [self.hold_until or -1.0, float(self.fallen),
                                                                  self._off_table, self.n_reflex, self.falls]]


class World:
    """The venue with the robots of `sides` (module docstring). The ball's free joint is qpos[0:7]."""

    def __init__(self, sides=SIDES, self_collision=True, sensing_seed=0):
        self.B = g1_body()
        self.sensing_seed = int(sensing_seed)   # the joint sensors' seed (#417; Game: the match seed)
        self.sides = tuple(sides)
        self.m = m = model(self.sides, self_collision)
        self.d = mj.MjData(m)
        bj = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "ball")
        assert m.jnt_qposadr[bj] == 0 and m.jnt_dofadr[bj] == 0, "the ball must be qpos[0:7]"
        gid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n)
        self.g_ball, self.g_table, self.g_net, self.g_floor = gid("geom_ball"), gid("geom_table"), gid("geom_net"), gid("floor")
        mj.mj_resetData(m, self.d)
        self.robots = {s: Robot(self, s) for s in self.sides}
        self._geom_side = {}
        for s, r in self.robots.items():
            for g in r.geoms:
                self._geom_side[g] = s
        self._blade_side = {r.blade: s for s, r in self.robots.items()}
        self._f6 = np.zeros(6)
        self._jac = np.zeros((3, m.nv))
        self.sim_steps_total = 0
        self.k = 0
        self.substep_hook = None
        self.place_all()

    # ------------------------------------------------------------------ resets
    def place_all(self, ball=None):
        """Every robot standing still in the ready pose at home; the ball parked (or at ball = (p, v, w))."""
        d = self.d
        for r in self.robots.values():
            r.place(d)
        self.set_ball(*(ball or (np.array([0.0, 0.0, -5.0]), np.zeros(3), np.zeros(3))))
        d.qacc_warmstart[:] = 0.0
        mj.mj_forward(self.m, d)

    def set_ball(self, p, v, w=None):
        d = self.d
        d.qpos[0:3] = p
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[0:3] = v
        d.qvel[3:6] = 0.0 if w is None else w      # the free joint's angular velocity (local = world at identity)

    def ball(self):
        """(position, velocity, spin) of the ball in the world."""
        d = self.d
        R = np.zeros(9)
        mj.mju_quat2Mat(R, d.qpos[3:7])
        return d.qpos[0:3].copy(), d.qvel[0:3].copy(), R.reshape(3, 3) @ d.qvel[3:6]

    def site_vel(self, site) -> np.ndarray:
        mj.mj_jacSite(self.m, self.d, self._jac, None, site)
        J = self._jac.copy()
        J[:, 0:6] = 0.0                     # the ball's own dofs
        return J @ self.d.qvel

    # ------------------------------------------------------------------ one control step
    def step(self, scan=None):
        """One 10 ms control step: each robot's arbiter (the command's row due, the walker), then SUBSTEPS physics steps,
        each followed by the contact scan (`scan(contacts)`: the referee's ball events), the reflexes and the fall."""
        m, d = self.m, self.d
        for r in self.robots.values():
            r.begin_step(d)
        for j in range(1, SUBSTEPS + 1):
            for r in self.robots.values():
                r.apply(d, j)
            self.v_pre = d.qvel[0:3].copy()
            mj.mj_step(m, d)
            ball = self._contacts()
            for r in self.robots.values():
                r.after_substep(d)
            if scan is not None:
                scan(ball)
            if self.substep_hook is not None:
                self.substep_hook()
        self.k += 1
        self.sim_steps_total += SUBSTEPS

    def _contacts(self) -> list:
        """This physics step's ball contacts [(kind, contact)] (kind: table_top_A / table_top_B / table_side, paddle_S,
        robot_S, net, floor, other), each robot's pressure on the table and largest self-contact force, and the
        robots touching the net assembly (net_touch)."""
        m, d = self.m, self.d
        for r in self.robots.values():
            r.f_table, r.f_self = 0.0, 0.0
        self.net_touch = set()
        out = []
        bg = self.g_ball
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if bg in (g1, g2):
                other = g2 if g1 == bg else g1
                if other == self.g_table:
                    nz = float(c.frame[2]) * (1 if g1 == self.g_table else -1)
                    top = nz > 1e-6 and abs(c.pos[0]) <= TABLE_X + 0.001 and abs(c.pos[1]) <= TABLE_Y + 0.001
                    kind = ("table_A" if c.pos[1] < 0 else "table_B") if top else "table_side"
                elif other in self._blade_side:
                    kind = "paddle_" + self._blade_side[other]
                elif other == self.g_net:
                    kind = "net"
                elif other == self.g_floor:
                    kind = "floor"
                elif other in self._geom_side:
                    kind = "robot_" + self._geom_side[other]
                else:
                    kind = "other"
                out.append((kind, c))
                continue
            s1, s2 = self._geom_side.get(g1), self._geom_side.get(g2)
            if s1 is not None and s1 == s2:
                mj.mj_contactForce(m, d, i, self._f6)
                r = self.robots[s1]
                r.f_self = max(r.f_self, abs(self._f6[0]))
            elif (s1 is None) != (s2 is None):
                s = s1 or s2
                o = g2 if s1 else g1
                if o == self.g_net:
                    self.net_touch.add(s)
                elif o == self.g_table:
                    mj.mj_contactForce(m, d, i, self._f6)
                    self.robots[s].f_table += abs(self._f6[0])
        return out

    # ------------------------------------------------------------------ the digest
    def state_sha(self) -> str:
        d = self.d
        h = hashlib.sha256()
        for a in (d.qpos, d.qvel, d.act, d.qacc_warmstart, d.ctrl, np.array([d.time])):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        for s in self.sides:
            h.update(np.ascontiguousarray(self.robots[s].memory(), dtype=np.float64).tobytes())
        return h.hexdigest()


def ready_state_json() -> str:
    return json.dumps({"ready_q": READY_Q.tolist(), "home": HOME.tolist()})
