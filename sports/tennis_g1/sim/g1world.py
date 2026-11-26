"""The tennis world of tennis_g1: one or two Unitree G1 humanoids (the robot library, bodies/unitree_g1), each holding
a tennis racket rigidly on its right wrist (court.HAND: default ATHLETE's connector-mounted racket; the junior and adult
rackets switches; mounted by the sport itself, seat/lib/g1_racket.py: the library's G1 without a hand, the racket under
its wrist mount, the self-collision pairs planned by bodies/selfcollision.py with the racket as the arm's tool), on the
venue of court.py (default: the ITF red court, the stage 3
ball). Structure and rules of tabletennis_g1 (PR #293, sim/g1world.py there); the ball, its court
bounce, net cord and racket law are ball.py's.

    W = World(("A", "B"))                    # robot A at y < 0 facing +y, robot B at y > 0 facing -y
    W.place("A", (x, y), yaw)                # standing still in the ready pose at a spot of its own frame (rule G3)
    W.robots["A"].command(W.d, q=..., kp=..., kd=..., walk=...)   # the joint interface (OpenArbiter)
    W.step(scan)                             # one 10 ms control step: 10 physics steps of 1 ms, the ball beside them

The robot (rule G1): bodies/unitree_g1 g1-7 (MuJoCo Menagerie's model with Unitree's armature per motor, Unitree's URDF
limits and motor torque-speed curves, self-collision pairs of body.toml [self_collision], the racket included) driven
through the library's open-control arbiter (bodies/control/opencontrol.py OpenArbiter, gains "capped": PD at 1 kHz,
targets held over the 10 ms step, saturated at the joint ranges and speed limits; the player's kp / kd any
non-negative values, a kp above the simulator's stability bound clipped to it ([lowlevel.stability]; #417), the
damping integrated implicitly ([controller] pd_damping); no feed-forward; every torque through the motor curves), the
joints' sensors as the real robot's (bodies/sensing.py, body.toml [sensing]: the encoder quantum, position and velocity
noise; the PD and the robot's observed q / qd read the same sample; seeded by the match seed, the same stream for both
robots: World(sensing_seed=)), FALCON's walking policy an optional service for the legs.

The venue's solid parts: the floor, the net (two boxes whose top follows the cord from the posts to the strap) and
the posts collide with the robots and their rackets (every robot geom: contype 4 against conaffinity 5; the feet
contype 1). The racket is swept against the net plane too (a fast racket could pass a thin box in 1 ms): either
counts as touching the net (ITF Rule 24 g, judged by the referee).

The ball is not a MuJoCo body (drawn as a mocap sphere of its true size): ball.ball_advance at every 1 ms physics step
(court bounces, net cord, into the net), then for each racket the swept test (its centre crossing the moving string
plane between the two physics steps, inside the strung ellipse: a hit; inside the frame's outer ellipse: the frame),
then the ball against every other robot geom (mj_geomDistance, after a bounding-sphere filter): a touch (Rule 24 i).
A hit is a two-body impact with the robot's effective mass at the contact point (ball.py) and its reaction impulse
is applied to the racket at the contact point (xfrc_applied, spread over ball.DWELL_S): the arm recoils (M10).

The real-limit rules (rule G2, as tabletennis_g1's):
  joint-velocity reflex  a joint faster than REFLEX x its URDF speed -> the robot stops: its joints hold the pose of the
                         trigger at the gains in force for REFLEX_RECOVER_S, commands are refused meanwhile, then it
                         holds that pose until its next command
  collision reflex       the robot pressing on the net or a post with more than COLLISION_REFLEX_N -> the same
  fall                   pelvis below FALL_Z above the floor or tilted more than 60 degrees: the robot lies where it
                         fell (joints held) until the point ends
  self-collision         physical (the racket and arm can hit the torso and legs); recorded (onsets above SELFCOL_N)
Plain float64 numpy and MuJoCo, single thread: deterministic. Each robot's own frame: A's is the world, B's is the world
turned by 180 degrees about z ((x, y, z) -> (-x, -y, z)).
"""
from __future__ import annotations

import hashlib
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
for _p in (HERE, HERE.parent / "seat" / "lib"):       # the racket's mount (seat/lib/g1_racket.py: shared with the
    if str(_p) not in sys.path:                        # robot-only simulator of the toolkit)
        sys.path.insert(0, str(_p))

import ball as BL  # noqa: E402
import court as CO  # noqa: E402
import g1_racket  # noqa: E402

CONTROL_DT = 0.01                       # the control step
SUBSTEPS = 10                           # physics steps of 1 ms per control step
PHYS_DT = CONTROL_DT / SUBSTEPS
FLOOR_Z = 0.0
HAND, ARM = CO.HAND, "right"            # the racket on the right wrist mount (rule G1; court.HAND: the switch)
RACKETS, RACKET = CO.RACKETS, CO.RACKET
WALKER = "falcon_legs"                  # the optional walking service (FALCON on the legs only: the arms are yours)
REFLEX = 1.05                           # x the URDF joint speed: the joint-velocity reflex
REFLEX_RECOVER_S = 1.0
COLLISION_REFLEX_N = 20.0               # pressing on the net or a post
FALL_Z = 0.45                           # pelvis height above the floor below which the robot has fallen
FALL_UP = 0.5                           # cos(60 deg): the pelvis tilted more than this has fallen
SELFCOL_N = 20.0                        # self-contact force recorded as an event
NET_HALF_T = 0.01                       # the net's collision box: 2 cm thick (a real net is a mesh; ESTIMATE so that a
                                        # 1 ms step of a link cannot jump it; the racket is also swept)
HIT_COOLDOWN = int(round(BL.DWELL_S / PHYS_DT)) + 1   # physics steps a racket cannot hit again (one contact)
DWELL_STEPS = int(round(BL.DWELL_S / PHYS_DT))
TOUCH_GATE = 2.0                        # m: the ball within this of a pelvis: test it against that robot's geoms
SIDES = ("A", "B")
OTHER = {"A": "B", "B": "A"}
PREFIX = {"A": "A_", "B": "B_"}
MIR = np.array([-1.0, -1.0, 1.0])
# The ready pose (29 joints, Unitree SDK order): FALCON's standing legs, the waist straight, the left arm at the body's
# rest, the right arm holding the racket in front of the body (the strings' centre about 0.24 m right, 0.76 m ahead,
# 0.75 m high, the shaft pointing forward, the face to the left). G3: every point starts in it.
READY_Q = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                    0.0, 0.0, 0.0,
                    0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0,
                    -0.4, -0.25, -1.0, 1.3, 0.6, 0.3, 1.0])


def mir(v):
    return np.asarray(v, float) * MIR


def own(side, v):
    """World <-> side's own frame (B's frame is the world turned by 180 degrees about z; the map is its own inverse)."""
    return mir(v) if side == "B" else np.asarray(v, float)


def own_vec(side, v):
    return own(side, v)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


QZ_PI = np.array([0.0, 0.0, 0.0, 1.0])  # 180 degrees about z


def cross3(a, b):
    """np.cross(a, b), faster for two float64 3-vectors (numpy's own arithmetic, numpy/_core/numeric.py cross: each
    component a_i b_j - a_j b_i, the products rounded, then the difference; no fused multiply-add): the same bits.
    Anything else (other shapes, dtypes, lists, broadcasting) goes to np.cross."""
    if type(a) is np.ndarray and type(b) is np.ndarray and a.shape == (3,) and b.shape == (3,) \
            and a.dtype == np.float64 and b.dtype == np.float64:
        a0, a1, a2 = a.tolist()
        b0, b1, b2 = b.tolist()
        return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])
    return np.cross(a, b)


def own_quat(side, q):
    q = np.asarray(q, float)
    return quat_mul(QZ_PI, q) if side == "B" else q.copy()


def qrot(q, v):
    w, x, y, z = q
    qv = np.array([x, y, z])
    t = 2.0 * cross3(qv, v)
    return v + w * t + cross3(qv, t)


def g1_body():
    from bodies import load_body
    return load_body("unitree_g1")


def own_yaw_to_world(side, yaw):
    return yaw if side == "A" else yaw + math.pi


# ------------------------------------------------------------------------------------------------ the venue's XML
def venue_xml() -> ET.Element:
    """The court (floor, surface, lines: drawn), the net and posts (solid), the ball (a mocap sphere, drawn only)."""
    L, W, S = CO.COURT_Y, CO.COURT_X, CO.SERVICE_Y
    root = ET.fromstring('<mujoco model="tennis_g1"><compiler angle="radian" autolimits="true"/>'
                         '<option timestep="0.001" integrator="implicitfast"/><size memory="64M"/>'
                         '<visual><headlight diffuse=".55 .55 .55" specular=".2 .2 .2"/>'
                         '<global offwidth="1280" offheight="720"/><quality shadowsize="0"/></visual>'
                         '<default/><asset/><worldbody/><contact/></mujoco>')
    asset, world = root.find("asset"), root.find("worldbody")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1=".62 .72 .85", rgb2=".25 .3 .4",
                  width="16", height="16")
    ET.SubElement(world, "light", pos="0 0 12", dir="0 0 -1", diffuse="0.6 0.6 0.6", castshadow="false")
    ET.SubElement(world, "geom", name="floor", type="plane", size="30 30 0.1", contype="1", conaffinity="5",
                  friction="1 0.005 0.0001", rgba="0.30 0.46 0.36 1")
    ET.SubElement(world, "geom", name="surface", type="box", pos="0 0 0.0004",
                  size=f"{W + CO.RUNSIDE} {L + CO.RUNBACK} 0.0004", contype="0", conaffinity="0",
                  rgba="0.22 0.36 0.58 1")
    lw = 0.05                                       # ITF Rule 1: lines 2.5-5 cm (the baselines up to 10 cm)
    lines = [(0.0, L - lw / 2, W, lw / 2), (0.0, -L + lw / 2, W, lw / 2),               # baselines
             (W - lw / 2, 0.0, lw / 2, L), (-W + lw / 2, 0.0, lw / 2, L),               # singles sidelines
             (0.0, S - lw / 2, W, lw / 2), (0.0, -S + lw / 2, W, lw / 2),               # service lines
             (0.0, S / 2, lw / 2, S / 2), (0.0, -S / 2, lw / 2, S / 2),                 # centre service line
             (0.0, L - lw - 0.05, lw / 2, 0.05), (0.0, -L + lw + 0.05, lw / 2, 0.05)]   # centre marks (10 cm)
    for i, (x, y, hx, hy) in enumerate(lines):
        ET.SubElement(world, "geom", name=f"line{i}", type="box", pos=f"{x} {y} 0.0009", size=f"{hx} {hy} 0.0002",
                      contype="0", conaffinity="0", rgba="0.96 0.96 0.96 1")
    P, H0, H1 = CO.NET_POST, CO.NET_H, CO.NET_POST_H
    th = math.atan2(H1 - H0, P)                     # the cord's slope from the strap to a post
    hz = H1 / 2 + 0.06
    for sx, nm in ((1, "net_r"), (-1, "net_l")):
        a = -sx * th                                # rotation about y: the top edge rises towards |x| = P
        mx, mz = sx * P / 2, (H0 + H1) / 2          # the top edge's midpoint
        cx, cz = mx - hz * (-math.sin(a)), mz - hz * math.cos(a)
        q = (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)
        ET.SubElement(world, "geom", name=nm, type="box", pos=f"{cx!r} 0 {cz!r}",
                      quat=" ".join(repr(x) for x in q), size=f"{P / 2 / math.cos(th)!r} {NET_HALF_T} {hz!r}",
                      contype="0", conaffinity="5", rgba="0.08 0.08 0.1 0.45")
        ET.SubElement(world, "geom", name=nm + "_band", type="box", pos=f"{mx!r} 0 {mz - 0.03!r}",
                      quat=" ".join(repr(x) for x in q), size=f"{P / 2 / math.cos(th)!r} {NET_HALF_T + 0.002} 0.03",
                      contype="0", conaffinity="0", rgba="0.97 0.97 0.97 1")
    for sx in (-1, 1):
        ET.SubElement(world, "geom", name=f"post{'r' if sx > 0 else 'l'}", type="cylinder",
                      pos=f"{sx * P!r} 0 {(H1 + 0.025) / 2!r}", size=f"{CO.STICK_R} {(H1 + 0.025) / 2!r}",
                      contype="0", conaffinity="5", rgba="0.2 0.2 0.22 1")
    b = ET.SubElement(world, "body", name="ball", mocap="true", pos=" ".join(map(str, BL.PARK)))
    r, g, bb = CO.BALL["rgb"]
    ET.SubElement(b, "geom", name="ball", type="sphere", size=repr(BL.BALL_R), contype="0", conaffinity="0",
                  rgba=f"{r} {g} {bb} 1")
    return root


def home_world(side, xy_own):
    return own(side, np.r_[np.asarray(xy_own, float), 0.0])[:2]


def scene_xml(sides=SIDES, self_collision=True) -> str:
    """The venue + one G1 per side (standing at its baseline's centre, facing the net) with the racket."""
    root = venue_xml()
    for s in sides:
        hx, hy = home_world(s, (0.0, -CO.COURT_Y - 0.6))
        g1_racket.mount(root, PREFIX[s], (hx, hy, FLOOR_Z), own_yaw_to_world(s, math.pi / 2), HAND, arm=ARM,
                        self_collision=self_collision)
    return ET.tostring(root, encoding="unicode")


_MODEL_CACHE: dict = {}


def model(sides=SIDES, self_collision=True) -> mj.MjModel:
    key = (tuple(sides), bool(self_collision))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = scene_xml(sides, self_collision)
    m = mj.MjModel.from_xml_string(_MODEL_CACHE[key])
    m.vis.quality.offsamples = 0          # tennis_g1-7: the cameras without multisampling (MSAA 0; the owner 11-02, D10):
    return m                              # a tile about 2.2 x cheaper; nothing of the physics reads it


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

    def __init__(self, W: "World", side: str, mode: str = "walker"):
        from bodies.control.opencontrol import OpenArbiter
        try:                              # the native PD step (bodies/control/native_pd.py; opt-in)
            from bodies.control import native_pd  # noqa: F401
        except ImportError:
            pass
        m = W.m
        self.W, self.side, self.prefix = W, side, PREFIX[side]
        # mode (tennis_g1-7, B5): "walker" (FALCON on the legs: the platform's robot, the practice player's), "none" (a
        # seat's robot, nothing given: no walking policy at all, every placement held by plain PD at the interface's
        # default gains, sim/nothing.py) or "held" (as "none", the legs held stiff: a practice world's robot that
        # nobody drives). "none" / "held" build no FALCON (a seat's practice sandbox holds none of its files)
        if mode not in ("walker", "none", "held"):
            raise ValueError(f"robot mode {mode!r}: walker, none or held")
        self.mode = mode
        if mode == "walker":
            self.rig = W.B.rig(m, self.prefix, arm=ARM, hand=None, walker=WALKER)   # the racket: g1_racket.mount
        else:
            import nothing as NG
            self.rig = NG.rig_none(W.B, m, self.prefix, arm=ARM, hand=None)
        # the joint sensors (bodies/sensing.py): the match seed, stream 0 for both robots (parity: the same noise
        # sequence; one draw per robot per 1 ms PD step, held or not, so the two streams stay aligned)
        self.arb = OpenArbiter(self.rig, gains="capped", sensing=(int(W.sensing_seed), 0))
        if mode != "walker":
            self.arb._walk_targets = lambda d: None    # no walking policy ever runs for this robot
        self.JOINTS = list(self.arb.JOINTS)
        self.qadr, self.vadr = self.arb.qadr, self.arb.vadr
        self.root_q, self.root_v = self.rig.fqadr, self.rig.fvadr
        self.pelvis = self.rig.base_body
        self.bodies = subtree(m, self.pelvis)
        gid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n)
        self.hand = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, self.prefix + "hand")
        self.site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, self.prefix + "hand_center")
        self.tip = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, self.prefix + "hand_tip")
        self.head_geoms = {gid(self.prefix + "hand_" + n) for n in RACKET["head"]}   # the swept test's (not touches)
        assert min(self.hand, self.site, self.tip, *self.head_geoms) >= 0
        coll = lambda g: m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
        self.geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.bodies}
        # the ball's touch test: every collision geom of the robot but the racket's head (the strings' swept test) and
        # the kick's sensing boxes; the racket's grip and throat are in it (rule D3)
        self.touch_geoms = np.array(sorted(
            g for g in self.geoms if coll(g) and g not in self.head_geoms
            and "foot_strike" not in (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or "")))
        self.racket_geoms = {g for g in self.geoms if int(m.geom_bodyid[g]) == self.hand}
        self.feet = [g for g in self.geoms if m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g] == 1]
        self.vlim = self.arb.speed.copy()
        d0 = mj.MjData(m)
        d0.qpos[self.qadr] = READY_Q
        mj.mj_kinematics(m, d0)
        fz = min(d0.geom_xpos[g][2] - m.geom_size[g][0] for g in self.feet)
        self.stand_z = float(d0.qpos[self.root_q + 2] - (fz - FLOOR_Z))
        self.n_reflex = 0
        self.n_collision_reflex = 0
        self.falls = 0
        self.fall_log: list = []
        self.selfcol_events = 0
        self.selfcol_peak = 0.0
        self.hits = 0
        self.reset_records()

    def reset_records(self):
        self.hold = None                  # joint targets held while stopped (reflex) or fallen
        self.hold_until = None            # sim time the reflex ends (None with a hold: fallen until the point ends)
        self.fallen = False
        self.reflex = None                # (sim time, "speed" | "net") of the current stop
        self._selfcol_on = False
        self.f_net = 0.0
        self.f_self = 0.0
        self.net_touch = False            # this physics step: touching the net or a post (a contact or the sweep)
        self.foot_floor = []              # this physics step: the feet's floor contacts (world x, y)
        self.cooldown = 0                 # physics steps before its strings can hit again
        self.impulse = None               # [force (world), point (racket local), steps left]: the hit's reaction
        self.prev_pose = None             # the string plane at the previous physics step: (centre, R)

    # ------------------------------------------------------------------ placing
    def place(self, d, xy_own, yaw_own=math.pi / 2, q=None):
        """Standing still at xy_own (own frame), facing yaw_own, in the ready pose (rule G3), the arbiter reset: until
        commanded the walker (FALCON) keeps it standing and the body holds its waist and arms."""
        q0 = READY_Q if q is None else np.asarray(q, float)
        x, y = home_world(self.side, xy_own)
        yaw = own_yaw_to_world(self.side, yaw_own)
        qp, v = d.qpos, d.qvel
        qp[self.root_q:self.root_q + 3] = [x, y, self.stand_z]
        qp[self.root_q + 3:self.root_q + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        qp[self.qadr] = q0
        v[self.root_v:self.root_v + 6] = 0.0
        v[self.vadr] = 0.0
        self.rig.policy.reset()
        self.rig.walk.reset()
        self.arb.reset(d, legs="walk")
        self.arb.act.reset()
        self.reset_records()
        if self.mode != "walker":                    # B5: no walker; every joint held by plain PD (sim/nothing.py)
            import nothing as NG
            NG.plain_hold(self, d, stiff=self.mode == "held")

    # ------------------------------------------------------------------ the joint interface
    def blocked(self) -> str | None:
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
        self.arb.begin_step(d)

    def apply(self, d, j):
        if self.hold is None:
            self.arb.apply(d, j)
        else:                                          # the hold of a reflex or a fall: the PD on the sensors'
            q, qd = d.qpos[self.qadr], d.qvel[self.vadr]   # reading (one draw per step, as arbiter.apply), the damping
            if self.arb.sense is not None:                 # integrated as the body's ([controller] pd_damping)
                q, qd = self.arb.sense.measure(q, qd)
            self.arb.act.write(d, self.arb.kp * (self.hold - q) - self.arb.kd * qd, self.arb.kd)
        x = d.xfrc_applied[self.hand]
        x[:] = 0.0
        if self.impulse is not None:                   # the hit's reaction on the racket at the contact point
            F, p_loc, left = self.impulse
            R = d.xmat[self.hand].reshape(3, 3)
            p = d.xpos[self.hand] + R @ p_loc
            x[0:3] = F
            x[3:6] = cross3(p - d.xipos[self.hand], F)
            self.impulse = None if left <= 1 else [F, p_loc, left - 1]

    def after_substep(self, d):
        """The reflexes and the fall, after a physics step (f_net, f_self from the world's contact scan)."""
        if self.f_self > SELFCOL_N and not self._selfcol_on:
            self.selfcol_events += 1
        self._selfcol_on = self.f_self > SELFCOL_N
        self.selfcol_peak = max(self.selfcol_peak, self.f_self)
        if self.cooldown:
            self.cooldown -= 1
        if self.hold is None and not self.fallen:
            vr = float(np.max(np.abs(d.qvel[self.vadr]) / self.vlim))
            why = "speed" if vr > REFLEX else ("net" if self.f_net > COLLISION_REFLEX_N else None)
            if why:
                self.reflex = (round(float(d.time), 4), why)
                self.n_reflex += 1
                self.n_collision_reflex += why == "net"
                self.hold = d.qpos[self.qadr].copy()
                self.hold_until = float(d.time) + REFLEX_RECOVER_S
        if not self.fallen:
            root = d.qpos[self.root_q:self.root_q + 7]
            up = qrot(root[3:7], np.array([0.0, 0.0, 1.0]))
            if root[2] < FLOOR_Z + FALL_Z or up[2] < FALL_UP:
                self.fallen = True
                self.falls += 1
                self.fall_log.append(round(float(d.time), 3))
                self.hold, self.hold_until = d.qpos[self.qadr].copy(), None

    # ------------------------------------------------------------------ the racket
    def racket_pose(self, d):
        """(strings' centre, rotation: columns = face normal, width, shaft) in the world."""
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def point_velocity(self, d, p):
        v6 = np.zeros(6)
        mj.mj_objectVelocity(self.W.m, d, mj.mjtObj.mjOBJ_BODY, self.hand, v6, 0)
        # mj_objectVelocity of a body (flg_local 0): [angular, linear at the body's centre of mass xipos]
        return v6[3:] + cross3(v6[:3], np.asarray(p, float) - d.xipos[self.hand])

    def effective_mass(self, d, p, n) -> float:
        """The whole robot's effective mass at point p of the racket along unit n: 1 / (n J M^-1 J^T n)."""
        m = self.W.m
        jp = self.W._jac
        mj.mj_jac(m, d, jp, None, np.asarray(p, float), self.hand)
        y = jp.T @ np.asarray(n, float)
        x = np.zeros(m.nv)
        mj.mj_solveM(m, d, x.reshape(1, -1), y.reshape(1, -1))
        return 1.0 / max(float(y @ x), 1e-9)

    def speed(self, d) -> float:
        v6 = np.zeros(6)
        mj.mj_objectVelocity(self.W.m, d, mj.mjtObj.mjOBJ_SITE, self.site, v6, 0)
        return float(np.linalg.norm(v6[3:]))

    # ------------------------------------------------------------------ the robot's own state (own frame)
    def state(self, d) -> dict:
        s, j, v = self.side, self.root_q, self.root_v
        R = d.xmat[self.pelvis].reshape(3, 3)
        quat = own_quat(s, d.qpos[j + 3:j + 7])
        fwd = qrot(quat, np.array([1.0, 0.0, 0.0]))
        c, Rr = self.racket_pose(d)
        v6 = np.zeros(6)
        mj.mj_objectVelocity(self.W.m, d, mj.mjtObj.mjOBJ_SITE, self.site, v6, 0)
        q, qd = self.arb.measured(d)                     # the joint sensors' latest reading (bodies/sensing.py)
        return dict(q=q, qd=qd, tau=self.arb.act.applied(d),
                    target=self.arb.q_b.copy(), kp=self.arb.kp.copy(), kd=self.arb.kd.copy(),
                    pelvis=own(s, d.qpos[j:j + 3]), pelvis_vel=own(s, d.qvel[v:v + 3]), quat=quat,
                    gyro=d.qvel[v + 3:v + 6].copy(), gravity=R.T @ np.array([0.0, 0.0, -1.0]),
                    yaw=float(math.atan2(fwd[1], fwd[0])),
                    racket_pos=own(s, c), racket_normal=own(s, Rr[:, 0]), racket_shaft=own(s, Rr[:, 2]),
                    racket_vel=own(s, v6[3:]), racket_tip=own(s, d.site_xpos[self.tip]))

    def feet_xy(self, d) -> list:
        """The feet's contact spheres on the floor (own frame x, y), every foot sphere within 1 cm of the floor."""
        out = []
        for g in self.feet:
            p = d.geom_xpos[g]
            if p[2] - self.W.m.geom_size[g][0] <= FLOOR_Z + 0.01:
                out.append(own(self.side, p)[:2])
        return out

    def status(self) -> dict:
        return {"fallen": self.fallen, "reflex": None if self.hold is None or self.fallen else self.reflex[1],
                "reflex_until": None if self.hold_until is None else round(self.hold_until, 3),
                "reflexes": self.n_reflex, "falls": self.falls, "selfcol_events": self.selfcol_events,
                "walker": self.arb.owner["legs"] == "walk", "hits": self.hits}

    def memory(self) -> np.ndarray:
        imp = [-1.0] * 7 if self.impulse is None else list(self.impulse[0]) + list(self.impulse[1]) + [self.impulse[2]]
        return np.r_[self.arb.memory(), self.arb.act.tau, self.arb.act.h,
                     [-1.0] if self.hold is None else self.hold,
                     [self.hold_until or -1.0, float(self.fallen), self.n_reflex, self.falls, self.cooldown, self.hits],
                     imp]


class World:
    """The venue with the robots of `sides` (module docstring) and the ball (b_p, b_v, b_w; mode parked | held |
    live)."""

    def __init__(self, sides=SIDES, self_collision=True, sensing_seed: int = 0, modes: dict | None = None):
        self.B = g1_body()
        self.sensing_seed = int(sensing_seed)          # the joint sensors' noise stream (the match seed)
        self.sides = tuple(sides)
        self.m = m = model(self.sides, self_collision)
        self.d = mj.MjData(m)
        gid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n)
        self.g_floor, self.g_ball = gid("floor"), gid("ball")
        self.g_net = {gid("net_r"), gid("net_l"), gid("postr"), gid("postl")}
        self.ball_mocap = int(m.body_mocapid[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "ball")])
        self._jac = np.zeros((3, m.nv))
        self._f6 = np.zeros(6)
        self._ft = np.zeros(6)
        mj.mj_resetData(m, self.d)
        self.robots = {s: Robot(self, s, (modes or {}).get(s, "walker")) for s in self.sides}   # modes: Robot
        self._geom_side = {}
        for s, r in self.robots.items():
            for g in r.geoms:
                self._geom_side[g] = s
        self.sim_steps_total = 0
        self.k = 0
        self.substep_hook = None
        self.ball_clear()
        for s in self.sides:
            self.robots[s].place(self.d, (0.0, -CO.COURT_Y - 0.6))
        mj.mj_forward(m, self.d)

    # ------------------------------------------------------------------ the ball
    def ball_clear(self):
        """The ball parked (below the court: not drawn, not in play)."""
        self.b_p, self.b_v, self.b_w = BL.PARK, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        self.b_mode = "parked"
        self._draw_ball()

    def ball_hold(self, p):
        """The ball at rest at p (the toss device), drawn, not in play."""
        self.b_p, self.b_v, self.b_w = tuple(float(x) for x in p), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        self.b_mode = "held"
        self._draw_ball()

    def ball_set(self, p, v, w=(0.0, 0.0, 0.0)):
        """The ball in play at p with velocity v and spin w (world)."""
        self.b_p = tuple(float(x) for x in p)
        self.b_v = tuple(float(x) for x in v)
        self.b_w = tuple(float(x) for x in w)
        self.b_mode = "live"
        for r in self.robots.values():
            r.prev_pose = None
        self._draw_ball()

    def _draw_ball(self):
        self.d.mocap_pos[self.ball_mocap] = self.b_p

    def ball(self):
        return np.array(self.b_p), np.array(self.b_v), np.array(self.b_w)

    # ------------------------------------------------------------------ placing
    def place(self, side, xy_own, yaw_own=math.pi / 2):
        self.robots[side].place(self.d, xy_own, yaw_own)

    def settle(self):
        self.d.qacc_warmstart[:] = 0.0
        self.d.xfrc_applied[:] = 0.0
        mj.mj_forward(self.m, self.d)

    # ------------------------------------------------------------------ one control step
    def step(self, scan=None):
        """One 10 ms control step: each robot's arbiter, then SUBSTEPS physics steps, each followed by the contact scan,
        the ball's step (court, net, rackets, robots) and the reflexes; `scan(events)` gets each physics step's ball
        and net events (the referee's input)."""
        m, d = self.m, self.d
        for r in self.robots.values():
            r.begin_step(d)
        for j in range(1, SUBSTEPS + 1):
            for r in self.robots.values():
                r.apply(d, j)
            mj.mj_step(m, d)
            self._contacts()
            events = self._ball_step() if self.b_mode == "live" else []
            self._net_sweep()
            for r in self.robots.values():
                r.after_substep(d)
                if r.net_touch:
                    events.append({"kind": "net_touch", "side": r.side})
            if self.b_mode != "parked":
                self._draw_ball()
            if scan is not None:
                scan(events)
            if self.substep_hook is not None:
                self.substep_hook()
        self.k += 1
        self.sim_steps_total += SUBSTEPS

    def _contacts(self):
        """Each robot's pressure on the net and posts, its largest self-contact force, its feet on the floor."""
        m, d = self.m, self.d
        for r in self.robots.values():
            r.f_net, r.f_self, r.net_touch = 0.0, 0.0, False
            r.foot_floor = []
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            s1, s2 = self._geom_side.get(g1), self._geom_side.get(g2)
            if s1 is not None and s1 == s2:
                mj.mj_contactForce(m, d, i, self._f6)
                r = self.robots[s1]
                r.f_self = max(r.f_self, abs(self._f6[0]))
            elif (s1 is None) != (s2 is None):
                s = s1 or s2
                o = g2 if s1 else g1
                if o in self.g_net:
                    mj.mj_contactForce(m, d, i, self._f6)
                    r = self.robots[s]
                    r.f_net += abs(self._f6[0])
                    r.net_touch = True
                elif o == self.g_floor:
                    g = g1 if s1 else g2
                    if g in self.robots[s].feet:
                        self.robots[s].foot_floor.append(own(s, c.pos)[:2].copy())

    def _net_sweep(self):
        """A racket passing through the net between two physics steps (its centre and tip against the net's plane,
        below the cord, inside the posts) touches it too."""
        d = self.d
        for r in self.robots.values():
            pts = (d.site_xpos[r.site].copy(), d.site_xpos[r.tip].copy())
            prev = getattr(r, "_net_prev", None)
            r._net_prev = pts
            if prev is None or r.net_touch:
                continue
            for p0, p1 in zip(prev, pts):
                if (p0[1] > 0) != (p1[1] > 0) and p0[1] != p1[1]:
                    f = p0[1] / (p0[1] - p1[1])
                    x, z = p0[0] + f * (p1[0] - p0[0]), p0[2] + f * (p1[2] - p0[2])
                    if abs(x) <= CO.NET_POST and z <= CO.net_top(x) + 0.005:
                        r.net_touch = True

    def _ball_step(self) -> list:
        d = self.d
        p0 = self.b_p
        p, v, w, e = BL.ball_advance(self.b_p, self.b_v, self.b_w)
        self.b_p, self.b_v, self.b_w = p, v, w
        t = round(float(d.time), 6)
        out = []
        if e is not None:
            if e[0] == "net":
                self.b_mode = "dead"
                out.append({"kind": "net", "t": t, "k": self.k, "x": e[1], "z": e[2], "pos": list(p)})
            elif e[0] == "cord":
                out.append({"kind": "cord", "t": t, "k": self.k, "x": e[1], "z": e[2], "pos": list(p)})
            else:
                out.append({"kind": "bounce", "t": t, "k": self.k, "x": e[1], "y": e[2], "pos": list(p)})
        for r in self.robots.values():
            c1, R1 = r.racket_pose(d)
            prev, r.prev_pose = r.prev_pose, (c1, R1)
            if prev is None or r.cooldown or self.b_mode != "live":
                continue
            ev = self._check_hit(r, prev, (c1, R1), np.array(p0), np.array(self.b_p))
            if ev is not None:
                out.append(dict(ev, t=t, k=self.k))
        if self.b_mode == "live":
            out += self._touch(t)
        return out

    def _check_hit(self, r, prev, cur, p0, p1):
        """The swept test (tn.Phys._check_hit, tennis_h1 robot.py): the ball's centre comes within its radius of the
        string plane between two physics steps; inside the strung ellipse a hit, inside the frame's outer ellipse the
        frame."""
        c0, R0 = prev
        c1, R1 = cur
        n0, n1 = R0[:, 0], R1[:, 0]
        s0, s1 = float((p0 - c0) @ n0), float((p1 - c1) @ n1)
        side = 1.0 if s0 >= 0 else -1.0
        a0, a1 = side * s0, side * s1
        if not (a0 >= BL.BALL_R > a1):
            return None
        f = (a0 - BL.BALL_R) / (a0 - a1)
        pc = c0 + f * (c1 - c0)
        ps = p0 + f * (p1 - p0)
        nn = n0 + f * (n1 - n0)
        nn = nn / np.linalg.norm(nn)
        rr = ps - pc
        la, lb = float(rr @ R1[:, 1]), float(rr @ R1[:, 2])
        rho2 = (la / BL.STRUNG_A) ** 2 + (lb / BL.STRUNG_B) ** 2
        if rho2 > 1.0:
            if (la / BL.FRAME_A) ** 2 + (lb / BL.FRAME_B) ** 2 <= 1.0:
                r.cooldown = HIT_COOLDOWN
                return {"kind": "frame", "side": r.side, "pos": [round(float(x), 4) for x in ps]}
            return None
        d = self.d
        pt = pc + (rr - (rr @ nn) * nn)                  # the contact point on the strings
        v_pt = r.point_velocity(d, pt)
        n_out = side * nn
        m_eff = r.effective_mass(d, pt, n_out)
        v_in = np.array(self.b_v)
        v_out, w_out, e, eA, J = BL.racket_impact(v_in, self.b_w, n_out, v_pt, rho2, m_eff)
        self.b_p = tuple(float(x) for x in pt + n_out * (BL.BALL_R + 0.0005))
        self.b_v, self.b_w = v_out, w_out
        Rh = d.xmat[r.hand].reshape(3, 3)
        r.impulse = [-np.asarray(J) / BL.DWELL_S, Rh.T @ (pt - d.xpos[r.hand]), DWELL_STEPS]
        r.cooldown = HIT_COOLDOWN
        r.hits += 1
        return {"kind": "hit", "side": r.side, "pos": [round(float(x), 4) for x in ps],
                "offcentre": round(math.sqrt(rho2), 3), "racket_vel": [round(float(x), 3) for x in v_pt],
                "normal": [round(float(x), 4) for x in n_out], "v_in": [round(float(x), 3) for x in v_in],
                "v_out": [round(x, 3) for x in v_out], "speed": round(float(np.linalg.norm(v_out)), 3),
                "spin_out": [round(x, 1) for x in w_out], "e": round(e, 4), "e_apparent": round(eA, 4),
                "m_eff": round(m_eff, 4), "impulse": [round(float(x), 5) for x in J],
                "racket_speed": round(float(np.linalg.norm(v_pt)), 3)}

    def _touch(self, t) -> list:
        """The ball against every robot geom but the rackets' heads (Rule 24 i; D3 the grip and throat)."""
        m, d = self.m, self.d
        p = np.array(self.b_p)
        out = []
        ft = self._ft
        for r in self.robots.values():
            if np.linalg.norm(p - d.xpos[r.pelvis]) > TOUCH_GATE:
                continue
            G = r.touch_geoms
            dist = np.linalg.norm(d.geom_xpos[G] - p, axis=1) - m.geom_rbound[G] - BL.BALL_R
            near = G[dist <= 0.005]
            if len(near) == 0:
                continue
            d.geom_xpos[self.g_ball] = p
            for g in near:
                if mj.mj_geomDistance(m, d, int(g), self.g_ball, 0.05, ft) <= 0.0:
                    kind = "racket_handle" if int(m.geom_bodyid[g]) == r.hand else "body"
                    out.append({"kind": kind, "side": r.side, "t": t, "k": self.k, "pos": list(self.b_p),
                                "geom": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, int(g))})
                    break
        return out

    # ------------------------------------------------------------------ the digest
    def state_sha(self) -> str:
        d = self.d
        h = hashlib.sha256()
        for a in (d.qpos, d.qvel, d.act, d.qacc_warmstart, d.ctrl, np.array([d.time]),
                  np.array(self.b_p + self.b_v + self.b_w, float)):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        h.update(self.b_mode.encode())
        for s in self.sides:
            h.update(np.ascontiguousarray(self.robots[s].memory(), dtype=np.float64).tobytes())
        return h.hexdigest()
