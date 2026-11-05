"""The stroke stage: a Unitree G1 at the pool table strokes the cue in MuJoCo; at the instant the cue tip meets the
cue ball the stage measures the stroke (V0, phi, theta, a, b) that pooltool then plays (eightball.simulate).

    import stage as ST
    out = ST.run(pos, "rest", stance, rows, qd=None, kp=None, kd=None, cap_s=15.0, record=False, tau=None,
                 grip_m=None, ext_m=0.0, controller=None)
    ST.legal_stance(stance, "hand")        # None, or why the robot may not stand there

pos: the balls at rest, {id: (x, y)} in pooltool's frame (playing surface x in [0, W], y in [0, L]); stance: (x, y,
yaw) of the robot's floor point under the pelvis and its facing (rad, + = left of +x), where the platform teleports
it in the CARRY posture (run() rounds it as the match rounds a stroke command's stance: x, y and the yaw in degrees
to 6 decimals; match_stance); bridge: "hand" (a V-guide block on the left hand, closed by a finger loop over the
cue once the cue lies in it: LOOP_GAP above it; on the rail top), "cloth" (the same block on a taller base, standing
on the cloth: a player's closed bridge) or "rest" (a
mechanical bridge held at its butt end; its head stands on the cloth or the rail top on two feet, HEAD_H below the
notch); grip_m: where the right hand holds the cue, m behind the dome centre (default GRIP[bridge]; the player's
choice per stroke: the weld's pose is
set before the run, CARRY is settled once per grip); rows: full-body joint targets (29 joints, the arbiter's order:
legs, waist, arms), one per 10 ms control step from the first step (the first continues CARRY's target); kp, kd:
per joint or per row (a new plan is sent where they change: stiff to hold still, soft for a fast stroke); qd, tau:
their joint speeds and torques (the arbiter's velocity and torque feed-forward; tau: the arbiter's own TAU, which a
fast stroke needs because a 10 ms zero-order-hold target at a stiff gain saturates the 5 N m wrists); kp, kd default to
READY_GAINS; ext_m: the cue's extender (EXTENDERS; one compiled model per length); controller: the closed loop, an
object with `period` (control steps, >= the arbiter's plan interval) and `step(sensors) -> plan | None`, called every
period steps with what the robot measures (World.sensors: plain lists of its encoders, motor torques and IMU, the
step and its time); a plan it returns ({"rows", and optionally "qd", "tau", "kp", "kd"}, the arbiter's terms, from this
step on) replaces the rest of the rows (a column left out keeps its last row). The rows go to the arbiter as plans of
at most MAX_ROWS, each sent 10 steps before the last runs out. The stage ends at the dome-ball contact, at a fall,
at a refused plan, or at cap_s.
It returns

    contact      the cue's tip dome met the cue ball (the stage ended there)
    t_contact_s  when (from the first row's step), interpolated inside the physics step
    V0, phi, theta, a, b, v_lateral   the stroke at that instant: the dome centre's speed along the cue axis (m/s);
                 the axis' azimuth (deg CCW from +x, butt to tip) and elevation (deg, tip down = +); the dome centre's
                 offset from the ball centre across the axis over R (a: + = right, unit(u x z); b: + = up, right x u);
                 the dome centre's speed across the axis (pooltool ignores it)
    touched      [{"by", "ball", "t"}]: every first touch of a robot / cue / bridge part with a ball (the dome on the
                 cue ball excepted), by part name
    fell         when the robot fell (D16: the pelvis below FALL_Z, the trunk tilted more than 60 deg, or more than
                 FALL_N borne over FALL_S where no weight is allowed: World._fallen) or None
    refused      the arbiter's reason if it refused a plan ({"step", "why"}) or None
    replans      how many times the controller returned a plan
    loop_closed_s  when the hand bridge's finger closed over the cue (None: never, or the rest)
    loose_s      when the right hand's grip loosened to the pivot (the cue seated in the bridge; None: never)
    in_groove    (at contact) the cue lay in the bridge's V then: the grip loosened to the pivot and the cue's axis
                 within GROOVE_TOL of the V's seat where it crosses the bridge's frame (D21: else a foul)
    bridge_load_n  (at contact) the bridge's mean normal force on the table (the cloth or a rail) over the last
                 BRIDGE_LOAD_S before contact (D21: below BRIDGE_LOAD_MIN_N, the bridge floated: a foul)
    frames       (record=True) qpos rows every 10 ms for a broadcast, with the balls' positions in ball_xyz

The world (pooltool's 7-ft table, real size): floor at z = 0, cloth at CLOTH_Z, rails of RAIL_W to RAIL_TOP, the
table a solid box down to the floor (rails + apron: the robot cannot stand inside the outline). The robot is the
robot library's G1 (bodies/unitree_g1, no hand mounted) driven only through the joint arbiter (bodies/control/
arbiter.py: one plan of all three groups at a time, every motor torque through the library's servo); the cue (pooltool's
CueSpecs: 0.567 kg, 1.4732 m, tip dome radius 0.0106045 m, shaft radius 0.0065 at the tip to 0.02 at the butt) is held
by the right hand: firmly (kit.grip's weld) while the robot carries it, loosely once it lies in the bridge's V (the
pivot: a ball joint at the grip point, a MuJoCo connect; the hand pushes and carries the cue but no longer turns it, so
the line from the grip to the groove aims it, and without the bridge it falls); the bridge is welded to the left hand
(kit.grip). The cue rests in the bridge's V groove by real MuJoCo
contacts (explicit pairs); the cue and the bridge meet the robot's body as the library's held tools (pairs with every
self-collision geom but their own hand and the link above), the table and the floor by the collision bits. The balls
are mocap bodies with no contact (one model serves every table): the dome-ball contact and every touch are found
geometrically after each physics step (the dome as the sphere pooltool's tip model uses: |dome centre - ball centre|
= R + TIP_R). Deterministic: the same inputs give the same output, bit for bit (one compiled model per bridge, cached,
reset to the same ready state before every run).
"""
from __future__ import annotations

import functools
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from bodies import load_body
from bodies import selfcollision as SC
from bodies.control.arbiter import Arbiter, layout
from kit import grip

BODY = load_body("unitree_g1")
JOINTS, GROUPS, _ = layout(BODY)


class Hold:
    """The G1 rig's walker slot without a walking policy (UPDATE v0.1 1.6: the seat is given no platform policy, so the
    robot library's walker modules, bodies/unitree_g1/body.py WALKERS, are not in it, and the rig of a floating base
    always builds one). Its targets are the body's [legs] stance at the body's leg PD (the same numbers as Unitree's
    walker), whatever the state. A stroke never gives the legs to a walker (every plan owns all 29 joints), so a stroke
    is the same, bit for bit, as with Unitree's walker. A workaround in the sport, not a library change (as
    curling_g1's and tabletennis_g1's seat/lib/g1_hold.py)."""

    def __init__(self, decl: dict, **_kw):
        legs = decl["legs"]
        self.default = np.array(legs["stance"], float)
        self.kp, self.kd = np.array(legs["kp"], float), np.array(legs["kd"], float)

    def reset(self):
        pass

    def step(self, *args, **kwargs):
        return self.default.copy()

    def state(self):
        return np.zeros(0)

    def wrist_torque(self, kp):
        return 0.0


def _install_hold() -> None:
    """Register the walker "hold" (Hold) in this process's copy of the robot library's G1 body (idempotent)."""
    from bodies.unitree_g1 import body as BM
    if WALKER in BM.G1Body.walkers:
        return
    orig = BM.walker_class
    BM.walker_class = lambda walker: Hold if walker == WALKER else orig(walker)
    BM.G1Body.walkers = tuple(BM.G1Body.walkers) + (WALKER,)


WALKER = "hold"
_install_hold()
GROUP_ORDER = ["legs", "waist", "arms"]
NJ = len(JOINTS)
DT = BODY.dt / BODY.substeps                     # 1 ms physics
SUBSTEPS = BODY.substeps                         # 10 per 10 ms control step
LL = BODY.decl["lowlevel"]
MAX_ROWS = int(LL["max_rows"])
FALL_Z = 0.45                                    # m: a pelvis lower than this has fallen (as sports/_kit/throwing)
FALL_TILT_COS = 0.5                              # the trunk (torso_link) tilted more than 60 deg from vertical has fallen
FALL_N, FALL_S = 82.0, 0.1                       # weight borne where D16 allows none (a quarter of the G1's), averaged
READY_S = 3.0                                    # the robot settles in CARRY this long when a model is built

# ---------------------------------------------------------------- the table (pooltool Table.default(): 7 ft)
W, L = 0.9906, 1.9812                            # playing surface (cushion-nose lines), pooltool's frame
R = 0.028575                                     # ball radius
CLOTH_Z = 0.74
BALL_Z = CLOTH_Z + R
NOSE_H = 0.036576                                # cushion nose above the cloth (pooltool)
RAIL_TOP = CLOTH_Z + 0.04                        # WPA: 29.25-31 in (0.743-0.787 m) to the rail top
RAIL_W = 0.14                                    # rail outer edge outside the nose line
OUTLINE = (-RAIL_W, W + RAIL_W, -RAIL_W, L + RAIL_W)   # the table body on the floor: x0, x1, y0, y1
BALLS = ("cue",) + tuple(str(i) for i in range(1, 16))
PARK = np.array([0.0, 0.0, -10.0])               # where an absent (pocketed) ball waits

# ---------------------------------------------------------------- the cue (pooltool CueSpecs defaults)
CUE_M = 0.567
CUE_LEN = 1.4732
TIP_R = 0.0106045                                # the tip dome's radius: its centre TIP_R behind the tip's front
R_TIP, R_BUTT = 0.0065, 0.02                     # shaft radius at the tip and at the butt
PRO_TAPER = 0.33                                 # m behind the tip at the tip radius (a real shaft's "pro taper"):
                                                 # the part that slides in the bridge has one radius, so the cue's
                                                 # height in the groove does not change during the stroke
CAP_X = math.sqrt(TIP_R ** 2 - R_TIP ** 2)       # the dome's rim (the shaft's front face) ahead of the dome centre
BUTT_X = TIP_R - CUE_LEN                         # the butt end in the cue's frame (origin: the dome centre, +x: tip)


EXTENDERS = (0.0, 0.30, 0.60)                   # m: add-on extenders at the butt (WPA 1.4(a)): the cue 1.47, 1.77 or
EXT_M_PER_M = 0.5                                # 2.07 m long; 0.15 kg per 0.30 m, the butt's radius


def cue_radius(s):
    """The shaft radius s m behind the tip's front (an extender beyond the butt: the butt's radius)."""
    s = np.asarray(s, float)
    return np.where(s <= PRO_TAPER, R_TIP, np.minimum(R_BUTT, R_TIP + (R_BUTT - R_TIP) * (s - PRO_TAPER) /
                                                      (CUE_LEN - PRO_TAPER)))


def butt_x(ext_m: float = 0.0) -> float:
    """The cue's (or the extender's) butt end in the cue's frame."""
    return BUTT_X - float(ext_m)


@functools.lru_cache(maxsize=4)
def cue_inertia(ext_m: float = 0.0) -> tuple[float, float, float, float]:
    """(centre of mass x in the cue's frame, axial inertia, transverse inertia about the centre of mass, mass) of the
    shaft profile at uniform density (CUE_M: its balance point 0.45 m from the butt, as a real cue's) and the
    extender (EXT_M_PER_M, a solid cylinder of the butt's radius)."""
    s = np.linspace(0.0, CUE_LEN + ext_m, 20001)
    r = cue_radius(s)
    ds = s[1] - s[0]
    core = s <= CUE_LEN
    rho_l = np.where(core, CUE_M * r ** 2 / (np.sum(r[core] ** 2) * ds), EXT_M_PER_M)   # kg per m along the cue
    mass = float(np.sum(rho_l) * ds)
    x = TIP_R - s
    xc = float(np.sum(rho_l * x) * ds / mass)
    ia = float(np.sum(rho_l * r ** 2 / 2) * ds)
    it = float(np.sum(rho_l * ((x - xc) ** 2 + r ** 2 / 4)) * ds)
    return xc, ia, it, mass


# The grip: where on the cue the right hand holds it (the weld's point, m behind the dome centre) and how the cue
# lies in the hand (right_wrist_yaw_link's frame: x along the hand). Set per bridge (why: skill.py's docstring).
GRIP = {"hand": 0.75, "cloth": 0.9, "rest": 1.15}
PALM = (0.07, 0.0, 0.0)                          # the grip point in the hand frame: in the rubber hand's fist, clear of
                                                 # the wrist's collision shell (it ends at x = 0.042)
CUE_IN_HAND = (0.0, 1.0, 0.0)                    # the cue's axis (to the tip) in the hand frame: across the palm


def _rot_from_x(x_axis, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """A rotation whose x axis is x_axis (unit) and whose z axis is as close to `up` as possible."""
    x = np.asarray(x_axis, float) / np.linalg.norm(x_axis)
    up = np.asarray(up, float)
    y = np.cross(up, x)
    if np.linalg.norm(y) < 1e-9:
        y = np.cross((1.0, 0.0, 0.0) if abs(x[0]) < 0.9 else (0.0, 1.0, 0.0), x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def _quat(Rm) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(Rm, float).reshape(9))
    return q


def cue_hold(bridge: str, grip_m: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(pos, quat) of the cue's frame in the right hand's frame (kit.grip.weld_xml), the hand grip_m behind the dome
    centre (default GRIP[bridge])."""
    Rc = _rot_from_x(CUE_IN_HAND, up=(-1.0, 0.0, 0.0))    # the cue's z (its 'up' before rolling) towards the wrist
    g = GRIP[bridge] if grip_m is None else float(grip_m)
    pos = np.asarray(PALM) + g * np.asarray(CUE_IN_HAND)
    return pos, _quat(Rc)


def _fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def cue_xml(ext_m: float = 0.0) -> tuple[str, str]:
    """(asset, inner body) XML of the cue in its frame: the front PRO_TAPER as a cylinder (its front face at the dome's
    rim, so nothing of the shaft reaches past the dome sphere), the rest a frustum mesh, an extender of ext_m behind
    the butt (a cylinder); its inertia (cue_inertia)."""
    n = 24
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    x1 = TIP_R - PRO_TAPER
    ring = lambda x, r: np.column_stack([np.full(n, x), r * np.cos(a), r * np.sin(a)])
    verts = np.vstack([ring(x1 + 1e-4, R_TIP), ring(BUTT_X, R_BUTT)])
    xc, ia, it, mass = cue_inertia(ext_m)
    asset = f'<mesh name="cue_butt" vertex="{_fmt(verts)}"/>' \
            '<material name="cue_shaft" rgba="0.93 0.86 0.68 1"/><material name="cue_butt" rgba="0.35 0.18 0.08 1"/>' \
            '<material name="cue_tip" rgba="0.15 0.35 0.75 1"/>'
    inner = f"""<inertial pos="{xc:.9g} 0 0" mass="{mass:.9g}" diaginertia="{ia:.9g} {it:.9g} {it:.9g}"/>
      <geom name="cue_front" type="cylinder" fromto="{CAP_X:.9g} 0 0 {x1:.9g} 0 0" size="{R_TIP}" material="cue_shaft"
            contype="1" conaffinity="0" mass="0"/>
      <geom name="cue_back" type="mesh" mesh="cue_butt" material="cue_butt" contype="1" conaffinity="0" mass="0"/>
      <geom name="cue_dome" type="sphere" pos="{CAP_X - 0.004:.9g} 0 0" size="{R_TIP * 0.62:.9g}" material="cue_tip"
            contype="0" conaffinity="0" mass="0" group="1"/>"""
    if ext_m > 0:
        inner += f"""
      <geom name="cue_ext" type="cylinder" fromto="{BUTT_X:.9g} 0 0 {butt_x(ext_m):.9g} 0 0" size="{R_BUTT}"
            rgba="0.1 0.1 0.1 1" contype="1" conaffinity="0" mass="0"/>"""
    return asset, inner


# ---------------------------------------------------------------- the bridges
# The bridge's frame: origin on the cue's axis where the cue lies in the groove (the cue's front radius R_TIP), x
# along the groove (towards the tip), z up out of the V. The V: two walls at 45 degrees, its apex R_TIP sqrt(2) below.
V_APEX = R_TIP * math.sqrt(2.0)
V_WALL = 0.012                                   # half the wall's height along its slope
V_T = 0.002                                      # half its thickness
BRIDGES = ("cloth", "hand", "rest")              # (the scripted players' order: a player's stance first)
HANDS = ("hand", "cloth")                        # the bridges of the left hand's V block
BASE_DROP = {"hand": 0.0, "cloth": 0.026}        # m: the V block's base this much deeper (its top where it is): on the
                                                 # cloth a player's closed bridge holds the cue ~5.3 cm up (the cue at
                                                 # ~4.5 deg: the rail's 2.7 cm block put it below the ball's centre; at
                                                 # 4.5 cm the cue's thick part crossed the head rail 1 mm clear with
                                                 # the cue ball 0.35 m out)
BRIDGE_M = {"hand": 0.05, "cloth": 0.05, "rest": 0.25}   # kg (the V block; the rest: listings give 195 g for a
                                                         # retractable rest with a brass head, 259 g for a 55.5 in
                                                         # telescoping one)
REST_HEAD_M = 0.05                               # kg of it in the zinc-alloy or brass head (the rest along the shaft)
REST_HEAD_MU = 0.35                              # the head's sliding friction on the cloth: no measured value exists;
                                                 # the middle of the plausible 0.2-0.5 (a ball slides on cloth at 0.2).
                                                 # With MuJoCo's default 1.0 the head stuck and jumped sideways
                                                 # (docs/screening/billiards_g1/diag/rest_params.json)
REST_LEN = 1.2                                   # m, head to butt (WPA mechanical bridge)
REST_R = 0.007
REST_ALPHA, REST_BETA = 20.0, 8.0               # deg: the shaft leaves the head back, 20 deg to the left of the cue
REST_DIR = (-math.cos(math.radians(REST_ALPHA)) * math.cos(math.radians(REST_BETA)),   # and rising 8 deg (in the
            math.sin(math.radians(REST_ALPHA)) * math.cos(math.radians(REST_BETA)),    # bridge frame, which pitches
            math.sin(math.radians(REST_BETA)))                                         # with the cue)
REST_FOOT = np.array([-0.012, 0.0, -0.018])      # where the shaft leaves the head (behind and below the notch)
HEAD_H = 0.05                                    # the notch's cue axis above the bottom of the head's feet: the head
                                                 # stands on the cloth (axis 0.79 m) or on the rail top (0.83 m)
# The hand's closed bridge (the index finger looped over the cue): a bar across the V's top, LOOP_GAP above the cue
# lying in the V, so the cue slides in a closed channel and cannot lift out of the V or settle beside it. The finger
# closes once the cue lies in the V (stage.World.run: the bar moves from inside the hand's base to the top); open
# while the cue comes down onto the V.
LOOP_R, LOOP_GAP = 0.002, 0.001
LOOP_Z = R_TIP + LOOP_GAP + LOOP_R               # the bar's axis above the cue's
LOOP_HALF = 2 * V_WALL * math.sqrt(0.5)          # m: half its length, out to the walls' top edges
HAND_BASE_Z = -V_APEX - 0.012                    # the hand's base block (the finger's bar folded inside it)
SEATED = 0.0005                                  # m: the cue lies in the V (its axis this near the V's seat)
GROOVE_TOL = 0.002                               # m: at contact the cue still lies in the V (D21; the closed bar is
                                                 # LOOP_GAP above the cue, the rest's V is open)
BRIDGE_LOAD_S = 0.1                              # s: the bridge's load on the table, averaged before contact (D21)
ROT_X90 = f"{math.sqrt(0.5):.9g} {math.sqrt(0.5):.9g} 0 0"     # a capsule's axis along y


def _v_walls(half_len: float, wall: float = V_WALL) -> str:
    """The two walls of the V groove (along x, apex V_APEX below the origin; `wall`: half each wall's height along
    its slope)."""
    out = []
    for sgn, name in ((1, "vl"), (-1, "vr")):
        e = np.array([0.0, sgn * math.sqrt(0.5), math.sqrt(0.5)])     # up the wall's surface
        n = np.array([0.0, -sgn * math.sqrt(0.5), math.sqrt(0.5)])    # its normal into the groove
        c = np.array([0.0, 0.0, -V_APEX]) + e * wall - n * V_T
        ang = sgn * math.pi / 4
        q = (math.cos(ang / 2), math.sin(ang / 2), 0.0, 0.0)
        out.append(f'<geom name="bridge_{name}" type="box" pos="{_fmt(c)}" quat="{_fmt(q)}" '
                   f'size="{half_len} {wall} {V_T}" material="bridge" contype="1" conaffinity="0" mass="0"/>')
    return "\n      ".join(out)


def bridge_xml(bridge: str) -> str:
    """The bridge's inner body XML in its frame: its inertia and geoms."""
    m = BRIDGE_M[bridge]
    if bridge in HANDS:
        base_z, drop = HAND_BASE_Z, BASE_DROP[bridge]
        geoms = f"""{_v_walls(0.012)}
      <geom name="bridge_base" type="box" pos="0 0 {base_z - drop / 2:.6g}" size="0.012 0.016 {0.006 + drop / 2:.6g}"
            material="bridge"
            contype="1" conaffinity="0" mass="0"/>
      <geom name="bridge_loop" type="capsule" pos="0 0 {base_z:.6g}" quat="{ROT_X90}" size="{LOOP_R} {LOOP_HALF:.6g}"
            material="bridge" contype="1" conaffinity="0" mass="0"/>"""
        inertial = f'<inertial pos="0 0 {base_z:.6g}" mass="{m}" diaginertia="1e-5 1e-5 1e-5"/>'
    else:
        d = np.asarray(REST_DIR)
        butt = REST_FOOT + REST_LEN * d
        mid = REST_FOOT + 0.5 * REST_LEN * d
        it = m * REST_LEN ** 2 / 12
        if REST_HEAD_M > 0:                           # a heavy head: the shaft's rest of the mass along its length
            head = np.array([-0.004, 0.0, -V_APEX - 0.018])
            ms = m - REST_HEAD_M
            com = (ms * mid + REST_HEAD_M * head) / m
            it = ms * (REST_LEN ** 2 / 12 + float((mid - com) @ (mid - com))) + \
                REST_HEAD_M * float((head - com) @ (head - com))
            mid = com
        mu = "" if REST_HEAD_MU is None else f' friction="{REST_HEAD_MU} 0.005 0.0001" priority="1"'   # on the cloth
        geoms = f"""{_v_walls(0.004)}
      <geom name="bridge_head" type="box" pos="-0.004 0 {-V_APEX - 0.018:.6g}" size="0.004 0.03 0.012"
            material="bridge" contype="1" conaffinity="0" mass="0"{mu}/>
      <geom name="bridge_foot_l" type="sphere" pos="-0.004 0.028 {-HEAD_H + 0.006:.6g}" size="0.006" material="bridge"
            contype="1" conaffinity="0" mass="0"{mu}/>
      <geom name="bridge_foot_r" type="sphere" pos="-0.004 -0.028 {-HEAD_H + 0.006:.6g}" size="0.006"
            material="bridge" contype="1" conaffinity="0" mass="0"{mu}/>
      <geom name="bridge_shaft" type="capsule" fromto="{_fmt(REST_FOOT)} {_fmt(butt)}" size="{REST_R}"
            material="bridge" contype="1" conaffinity="0" mass="0"/>"""
        inertial = f'<inertial pos="{_fmt(mid)}" mass="{m}" diaginertia="{it:.6g} {it:.6g} 1e-5"/>'
    return f"""{inertial}
      {geoms}"""


# The bridge in the left hand (left_wrist_yaw_link's frame): pos and quat of the bridge's frame.
BRIDGE_HOLD = {"hand": ((0.12, 0.0, -0.045), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),   # the V under the fingertips
               "rest": ((0.075, 0.0, 0.0), None, None)}
BRIDGE_HOLD["cloth"] = BRIDGE_HOLD["hand"]


def bridge_hold(bridge: str) -> tuple[np.ndarray, np.ndarray]:
    """(pos, quat) of the bridge's frame in the left hand's frame."""
    p, x_axis, z_axis = BRIDGE_HOLD[bridge]
    if bridge in HANDS:
        Rb = np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis])
        return np.asarray(p, float), _quat(Rb)
    # the rest: its butt in the palm, the shaft across the hand (as the cue in the right hand)
    d = np.asarray(REST_DIR)
    Rb_shaft = _rot_from_x(-d)                    # a frame with x along butt -> head
    butt = REST_FOOT + REST_LEN * d
    # the bridge frame seen from a frame at the butt whose x is the shaft: R_bs = Rb_shaft^T, origin -butt
    Rh = _rot_from_x(CUE_IN_HAND, up=(-1.0, 0.0, 0.0))      # the shaft's frame in the hand frame
    Rhb = Rh @ Rb_shaft.T                         # bridge frame in the hand frame
    pos = np.asarray(p, float) + Rhb @ (-butt)
    return pos, _quat(Rhb)


# ---------------------------------------------------------------- the model
OPTION = f'<option timestep="{DT}" integrator="implicitfast" cone="elliptic"/>'
GROUND = 'friction="0.8 0.02 0.002" conaffinity="7"'      # the robot's body (4), its feet, the cue, the bridge (1)
TABLE = 'contype="0" conaffinity="5"'                     # the robot's body (4), the cue and the bridge (1)
HELD = "heldcol"                                          # the cue's and the bridge's pairs with the robot
GROOVE = 'friction="0.15 0.005 0.0001" solref="0.004 1"'  # the cue sliding in the bridge's groove (smooth)
WELD_SOLIMP = "0.99 0.999 0.001 0.5 2"
# The loose grip (the pivot): a player's cue hand cradles the cue loosely, pushes it along its line and lets it
# pivot; the bridge sets the line. A weld would hold the cue level in the hand alone and leave the bridge nothing to
# do; the pivot carries no moment, so the cue's direction is the line from the grip point to the groove.
PIVOT = "cue_pivot"
# The sleeve (10-27, the user's: a sleeve a little wider than the cue, so that a cue no bridge holds wobbles): until
# the cue lies in a bridge the right hand holds it by the pivot (the grip point fixed: the hand still pushes and
# carries it) inside a sleeve SLEEVE_GAP wider than the shaft all round and 2 SLEEVE_HALF long (clamp_xml), in which
# the cue turns by up to atan(SLEEVE_GAP / SLEEVE_HALF) (1.4 deg at 1 mm, 2.9 at 2 mm): a ring of SLEEVE_N capsules at
# the sleeve's front end, explicit pairs with the cue. Once the cue lies in the bridge the ring opens (the loose grip).
# None: the weld until then (billiards_g1-6).
SLEEVE_GAP = 0.001
SLEEVE_HALF = 0.04
SLEEVE_N, SLEEVE_R = 12, 0.003
SLEEVE_OFF = (0.0, 0.0, -20.0)                    # where the open ring's capsules wait (the hand's frame)
BALL_RGBA = {"cue": "0.97 0.96 0.9 1", "8": "0.05 0.05 0.05 1"}
_COLORS = ["0.95 0.8 0.1", "0.1 0.25 0.8", "0.85 0.1 0.1", "0.4 0.15 0.55", "0.95 0.45 0.1", "0.1 0.5 0.2",
           "0.5 0.1 0.1"]


def _ball_rgba(b: str) -> str:
    if b in BALL_RGBA:
        return BALL_RGBA[b]
    return _COLORS[(int(b) - 1) % 8 if int(b) < 8 else (int(b) - 9) % 7] + " 1"


def table_xml() -> str:
    """The table: the body (cloth top) down to the floor over the outline, and the four rails."""
    x0, x1, y0, y1 = OUTLINE
    g = [f'<geom name="table_bed" type="box" pos="{W / 2} {L / 2} {CLOTH_Z / 2}" size="{(x1 - x0) / 2} '
         f'{(y1 - y0) / 2} {CLOTH_Z / 2}" material="cloth" {TABLE}/>']
    h = (RAIL_TOP - CLOTH_Z) / 2
    z = CLOTH_Z + h
    for name, (cx, cy, sx, sy) in {"rail_l": (-RAIL_W / 2, L / 2, RAIL_W / 2, L / 2 + RAIL_W),
                                   "rail_r": (W + RAIL_W / 2, L / 2, RAIL_W / 2, L / 2 + RAIL_W),
                                   "rail_b": (W / 2, -RAIL_W / 2, W / 2, RAIL_W / 2),
                                   "rail_t": (W / 2, L + RAIL_W / 2, W / 2, RAIL_W / 2)}.items():
        g.append(f'<geom name="{name}" type="box" pos="{cx} {cy} {z}" size="{sx} {sy} {h}" material="rail" {TABLE}/>')
    return "\n    ".join(g)


def balls_xml() -> str:
    return "\n    ".join(f'<body name="ball_{b}" mocap="true" pos="{_fmt(PARK)}"><geom name="ball_{b}" type="sphere" '
                         f'size="{R}" rgba="{_ball_rgba(b)}" contype="0" conaffinity="0"/></body>' for b in BALLS)


def held_pairs(root: ET.Element, tool: str, hand: str) -> None:
    """A held tool against the robot (the robot library's rule: a tool in a hand meets the body; sports/_kit/throwing/world.py
    held_pairs): pairs between each collision geom of `tool` and each geom of the robot's own pairs, but those of the
    hand that holds it and of the link one joint above (they overlap at the grip by design)."""
    parent = {c: b for b in root.iter("body") for c in b.findall("body")}
    hb = next(b for b in root.iter("body") if b.get("name") == hand)
    own = (hand, parent[hb].get("name"))
    owner = {g.get("name"): b.get("name") for b in root.iter("body") for g in b.findall("geom") if g.get("name")}
    robot = sorted({p.get(k) for p in root.find("contact").findall("pair") if SC.is_tag(p.get("name"), "selfcol")
                    for k in ("geom1", "geom2")})
    mine = [g.get("name") for g in next(b for b in root.iter("body") if b.get("name") == tool).iter("geom")
            if g.get("contype", "1") != "0"]
    plan = SC.Plan(f"{HELD}_{tool}", excluded=[(tool, b, "the hand that holds it and the link one joint above")
                                                 for b in own])
    plan.pairs = [(a, g, tool, owner[g], f"{tool}_body") for a in mine for g in robot if owner[g] not in own]
    SC.add_pairs(root, plan)


def world_xml(bridge: str, ext_m: float = 0.0) -> str:
    cue_asset, cue_inner = cue_xml(ext_m)
    root = ET.fromstring(f"""<mujoco model="billiards_g1_{bridge}">
  <compiler angle="radian" autolimits="true"/>
  {OPTION}
  <visual><global offwidth="1280" offheight="800"/><headlight ambient="0.35 0.35 0.35" diffuse="0.4 0.4 0.4"/>
    <map znear="0.01" zfar="30"/><quality shadowsize="4096"/></visual>
  <statistic extent="3" center="0.5 1 0.8"/>
  <asset>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.42 0.36 0.3" rgb2="0.38 0.32 0.27" width="256"
             height="256"/>
    <material name="floor" texture="floor" texrepeat="12 12"/>
    <material name="cloth" rgba="0.08 0.42 0.22 1"/><material name="rail" rgba="0.36 0.2 0.1 1"/>
    <material name="bridge" rgba="0.75 0.75 0.78 1"/>
    {cue_asset}
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 5" dir="0.2 0.3 -1" diffuse="0.6 0.6 0.6" castshadow="false"/>
    <geom name="floor" type="plane" size="20 20 0.1" material="floor" {GROUND}/>
    {table_xml()}
    {balls_xml()}
    <body name="cue" pos="0 0 -5"><freejoint name="cue"/>{cue_inner}{sleeve_xml(bridge)}</body>
    <body name="bridge" pos="0 0 -6"><freejoint name="bridge"/>{bridge_xml(bridge)}</body>
  </worldbody>
  <contact/>
</mujoco>""")
    BODY.mount(root, "", (0.0, 0.0, 0.0), 0.0, hand=None)
    held_pairs(root, "cue", "right_wrist_yaw_link")
    held_pairs(root, "bridge", "left_wrist_yaw_link")
    con = root.find("contact")
    cue_geoms = ["cue_front", "cue_back"] + (["cue_ext"] if ext_m > 0 else [])
    bridge_geoms = [g.get("name") for g in next(b for b in root.iter("body") if b.get("name") == "bridge").iter("geom")]
    for i, (a, b) in enumerate((a, b) for a in cue_geoms for b in bridge_geoms):
        con.append(ET.fromstring(f'<pair name="groove_{i}" geom1="{a}" geom2="{b}" {GROOVE}/>'))
    eq = ET.SubElement(root, "equality")
    p, q = cue_hold(bridge)
    eq.append(ET.fromstring(grip.weld_xml("cue_grip", "right_wrist_yaw_link", "cue", p, q)))
    p, q = bridge_hold(bridge)
    eq.append(ET.fromstring(grip.weld_xml("bridge_grip", "left_wrist_yaw_link", "bridge", p, q)))
    eq.append(ET.fromstring(f'<connect name="{PIVOT}" body1="right_wrist_yaw_link" body2="cue" anchor="{_fmt(PALM)}" '
                            f'active="false" solref="0.002 1"/>'))   # the loose grip (World.loosen); off at reset
    for w in eq:                                  # a firm grip: MuJoCo's default impedance (0.9) lets the cue turn
        w.set("solimp", WELD_SOLIMP)              # 1.3 deg in the hand under the 1-5 N m of its own weight and the
                                                  # groove's push; 0.99 holds it to 0.08 deg
    for parent in root.iter("body"):              # no rubber hands (open hands, the cue through a palm): tools on
        for g in list(parent.findall("geom")):    # the wrists hold the cue and the bridge (looks only; the welds and
                                                  # the pivot hold)
            if g.get("mesh", "").endswith("_rubber_hand"):
                parent.remove(g)
    for name, tool in (("bridge", cradle_xml(bridge)), ("right_wrist_yaw_link", clamp_xml(bridge))):
        next(b for b in root.iter("body") if b.get("name") == name).extend(ET.fromstring(f"<a>{tool}</a>"))
    if SLEEVE_GAP is not None:
        hand = next(b for b in root.iter("body") if b.get("name") == "right_wrist_yaw_link")
        for k, (p, t) in enumerate(zip(sleeve_ring(GRIP[bridge]), _ring_tangents())):
            h = 0.03 * math.tan(math.pi / SLEEVE_N) + 0.001        # long enough to close the ring at the butt's radius
            hand.append(ET.fromstring(f'<geom name="sleeve_{k}" type="capsule" fromto="{_fmt(p - h * t)} '
                                      f'{_fmt(p + h * t)}" size="{SLEEVE_R}" contype="0" conaffinity="0" group="4" '
                                      f'mass="0" rgba="0 0 0 0"/>'))
            for a in cue_geoms:
                con.append(ET.fromstring(f'<pair name="sleeve_{k}_{a}" geom1="sleeve_{k}" geom2="{a}" {GROOVE}/>'))
    return ET.tostring(root, encoding="unicode")


def _ring_axes():
    """Two unit axes across the cue in the hand's frame."""
    d = np.asarray(CUE_IN_HAND, float)
    e1 = np.cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0))
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _ring_tangents() -> list:
    e1, e2 = _ring_axes()
    return [-math.sin(a) * e1 + math.cos(a) * e2 for a in 2 * math.pi * np.arange(SLEEVE_N) / SLEEVE_N]


def sleeve_ring(grip_m: float) -> np.ndarray:
    """The ring's capsule centres (SLEEVE_N x 3, the hand's frame) for the cue held grip_m behind the dome centre:
    round the sleeve's front end, the shaft's surface SLEEVE_GAP inside the capsules (the shaft's radius there)."""
    e1, e2 = _ring_axes()
    c = np.asarray(PALM) + SLEEVE_HALF * np.asarray(CUE_IN_HAND)
    a = float(cue_radius(grip_m + TIP_R - SLEEVE_HALF)) + SLEEVE_GAP + SLEEVE_R
    return np.array([c + a * (math.cos(t) * e1 + math.sin(t) * e2)
                     for t in 2 * math.pi * np.arange(SLEEVE_N) / SLEEVE_N])


TOOL_VIS = 'contype="0" conaffinity="0" group="1" mass="0" rgba="0.18 0.18 0.2 1"'   # the wrist tools: looks only


def cradle_xml(bridge: str) -> str:
    """The cradle that replaces the left hand (visual geoms in the bridge's frame): a disk on the wrist's flange and a
    strut from it to the V block's left side, or to a sleeve round the rest's shaft near its butt."""
    p, q = bridge_hold(bridge)
    Rhb = np.zeros(9)
    mujoco.mju_quat2Mat(Rhb, q)
    Rhb = Rhb.reshape(3, 3)
    flange = Rhb.T @ (np.array([0.042, 0.0, 0.0]) - p)       # where the rubber hand sat, in the bridge frame
    axis = Rhb.T @ np.array([1.0, 0.0, 0.0])
    vis = TOOL_VIS
    out = [f'<geom name="cradle_disk" type="cylinder" fromto="{_fmt(flange)} {_fmt(flange + 0.012 * axis)}" '
           f'size="0.03" {vis}/>']
    if bridge in HANDS:
        end = np.array([0.0, V_WALL * 2 * math.sqrt(0.5) + V_T, -0.004])
    else:
        d = np.asarray(REST_DIR)
        end = REST_FOOT + (REST_LEN - 0.05) * d
        out.append(f'<geom name="cradle_sleeve" type="cylinder" fromto="{_fmt(end - 0.03 * d)} '
                   f'{_fmt(end + 0.03 * d)}" size="{REST_R + 0.005}" {vis}/>')
    out.append(f'<geom name="cradle_strut" type="capsule" fromto="{_fmt(flange + 0.006 * axis)} {_fmt(end)}" '
               f'size="0.008" {vis}/>')
    return "\n".join(out)


def sleeve_radius(grip_m: float) -> float:
    """The drawn sleeve's radius: 4 mm over the shaft's at the grip."""
    return float(cue_radius(grip_m + TIP_R)) + 0.004


def clamp_xml(bridge: str) -> str:
    """The clamp that replaces the right hand (visual geoms in right_wrist_yaw_link's frame): a disk on the wrist's
    flange and the ball of a ball joint at the grip point (PALM), round the sleeve (sleeve_xml, on the cue): the pivot
    (a ball joint) holds the cue there and lets it turn in the hand once it lies in a bridge (10-28, the user's: the
    sleeve drawn on the wrist cut through the cue as the wrist swung)."""
    return (f'<geom name="clamp_disk" type="cylinder" fromto="0.042 0 0 0.054 0 0" size="0.03" {TOOL_VIS}/>\n'
            f'<geom name="clamp_ball" type="sphere" pos="{_fmt(PALM)}" size="{sleeve_radius(GRIP[bridge]) + 0.004:.4g}" '
            f'{TOOL_VIS}/>')


def sleeve_xml(bridge: str) -> str:
    """The sleeve round the cue at the grip point, 8 cm long (a visual geom in the cue's frame, x to the tip: the grip
    GRIP[bridge] behind the dome centre; World.set_grip and sleeve_follow move it to the shot's grip). It turns with
    the cue in the clamp's ball."""
    g = GRIP[bridge]
    return (f'<geom name="cue_sleeve" type="cylinder" fromto="{-g - 0.04:.6g} 0 0 {-g + 0.04:.6g} 0 0" '
            f'size="{sleeve_radius(g):.4g}" {TOOL_VIS}/>')


def sleeve_follow(m, d) -> None:
    """For a renderer of recorded frames (its model does not know the shot's grip): the drawn sleeve at the point of
    the cue's axis the right hand holds now (PALM); after mj_kinematics or mj_forward."""
    g, h, c = m.geom("cue_sleeve").id, m.body("right_wrist_yaw_link").id, m.body("cue").id
    Rc = d.xmat[c].reshape(3, 3)
    x = float((Rc.T @ (d.xpos[h] + d.xmat[h].reshape(3, 3) @ np.asarray(PALM) - d.xpos[c]))[0])
    m.geom_pos[g] = (x, 0.0, 0.0)
    m.geom_size[g, 0] = sleeve_radius(-x)
    d.geom_xpos[g] = d.xpos[c] + Rc @ m.geom_pos[g]


# ---------------------------------------------------------------- the robot standing ready (CARRY)
# CARRY: the body's stance legs ([legs] stance, the numbers of Unitree's walker: the seat has no walker parameters)
# (the feet side by side: where the teleport puts the robot down, whatever the bridge; a player's stance, e.g. the left
# foot ahead, is the player's own to step into with its joints: 10-27, the user's), the waist straight; the
# right forearm pointing back and out with the cue upright across the palm behind the right hip; the left arm at the
# body's rest pose with the V block (hand), or the rest upright behind the left hip, held at its butt end; nothing in
# front of or beside the robot, so it may stand at the rail in a turned stance; the wrists set (by IK) so that both
# stand plumb.
_LEGS = tuple(BODY.decl["legs"]["stance"])
_RIGHT = (0.0, -0.2, -2.3, 0.0, 1.438, 0.0099, -0.1488)
CARRY_ARMS = {"hand": ((-1.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0), _RIGHT),   # the hand's V held up in front (above the rail
                                                                     # top: the way to the rail never cuts the table)
              "rest": ((0.0, 0.2, 2.3002, 0.0706, 1.6894, 0.0004, -0.0621), _RIGHT)}
CARRY_ARMS["cloth"] = CARRY_ARMS["hand"]
SETTLE_AT = (-3.0, -3.0)                         # where a new model's robot settles (far from the table)


def carry(bridge: str) -> np.ndarray:
    """The CARRY joint targets (29, the arbiter's order)."""
    left, right = CARRY_ARMS[bridge]
    return np.array(_LEGS + (0.0, 0.0, 0.0) + left + right, float)


# The ready gains' caps per group: the robot library's former [lowlevel] kp_max / kd_max (up to core 0.5.0), kept as
# this sport's own constants so that a plan without gains holds the stroke's tuned stiffness (main #417 removed the
# library's caps: any non-negative gain, clipped only at the simulator's stability bound, bodies/control/arbiter.py).
READY_KP_CAP = {"legs": 1000.0, "waist": 500.0, "arms": 400.0}
READY_KD_CAP = {"legs": 20.0, "waist": 15.0, "arms": 10.0}


def default_gains() -> tuple[np.ndarray, np.ndarray]:
    """kp, kd of a plan without its own (as sports/_kit/throwing): each motor's peak torque at 0.1 rad, damping 3 % of it,
    within READY_KP_CAP / READY_KD_CAP."""
    L = BODY.decl["limits"]
    torque = np.r_[[L["leg"]["torque_nm"][i % 6] for i in range(12)], L["waist"]["torque_nm"], L["arm"]["torque_nm"],
                   L["arm"]["torque_nm"]]
    kp_cap = np.concatenate([[READY_KP_CAP[g]] * len(GROUPS[g]) for g in GROUP_ORDER])
    kd_cap = np.concatenate([[READY_KD_CAP[g]] * len(GROUPS[g]) for g in GROUP_ORDER])
    kp = np.minimum(torque / 0.1, kp_cap)
    return kp, np.minimum(0.03 * kp, kd_cap)


READY_GAINS = default_gains()


class World:
    """One bridge's and cue length's compiled model, its arbiter and the robot settled in CARRY (built once per grip:
    world(bridge, ext_m))."""

    def __init__(self, bridge: str, ext_m: float = 0.0):
        self.bridge, self.ext = bridge, float(ext_m)
        self.m = m = mujoco.MjModel.from_xml_string(world_xml(bridge, ext_m))
        self.d = mujoco.MjData(m)
        self.rig = BODY.rig(m, "", hand=None, walker=WALKER)
        self.arb = Arbiter(self.rig)
        self.root, self.pelvis = self.rig.fqadr, self.rig.base_body
        self.eqs = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, n) for n in ("cue_grip", "bridge_grip")]
        self.pivot = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, PIVOT)
        cue = m.body("cue").id
        self.cq, self.cv = int(m.jnt_qposadr[m.body_jntadr[cue]]), int(m.jnt_dofadr[m.body_jntadr[cue]])
        self.mocap = {b: int(m.body_mocapid[m.body("ball_" + b).id]) for b in BALLS}
        self.ball_geom = {b: m.geom("ball_" + b).id for b in BALLS}
        # the parts that may touch a ball: the robot's collision geoms, the cue, the bridge
        tools = {m.body("cue").id: "cue", m.body("bridge").id: "bridge"}
        part, gid = [], []
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.body_rootid[b] == self.pelvis:
                part.append(m.body(b).name)
            elif b in tools:
                part.append(tools[b])
            else:
                continue
            gid.append(g)
        self.parts, self.gid = part, np.array(gid)
        self.rb = m.geom_rbound[self.gid].copy()
        self.table = [m.geom(n).id for n in ("table_bed", "rail_l", "rail_r", "rail_b", "rail_t")]
        # D16's falls (the G1 sports' rule): weight on a robot part other than the feet on the floor, or other than the
        # left wrist (the hand bridge's mount) on the cloth; the bridge and the rest are tools, a rail any part may lean on
        names = [m.body(int(b)).name for b in m.geom_bodyid]
        robot = m.body_rootid[m.geom_bodyid] == self.pelvis
        feet = np.array([n.startswith(("left_ankle", "right_ankle")) for n in names])
        wrist = np.array([n.startswith("left_wrist") for n in names])
        bad = np.zeros((m.ngeom, m.ngeom), bool)
        for env, allowed in ((m.geom("floor").id, feet), (m.geom("table_bed").id, wrist)):
            bad[env] |= robot & ~allowed
        self.bad = bad | bad.T
        self.torso = m.body("torso_link").id
        self.borne = np.zeros(int(round(FALL_S / DT)))     # the last FALL_S of weight borne, one row per physics step
        self.f6 = np.zeros(6)
        self.loop = m.geom("bridge_loop").id if bridge in HANDS else None    # the closed bridge's finger
        self.bridge_id = m.body("bridge").id
        # D21: the bridge's contacts with the table (the rest's head and feet; the hand bridges: the left hand, which
        # carries the V block, or the block itself, on the cloth or a rail): their normal force, one row per physics
        # step over the last BRIDGE_LOAD_S
        on_table = np.zeros((m.ngeom, m.ngeom), bool)
        mine = np.nonzero(m.geom_bodyid == self.bridge_id)[0]
        if bridge in HANDS:
            mine = np.concatenate([mine, np.nonzero(wrist)[0]])
        for t in self.table:
            on_table[mine, t] = on_table[t, mine] = True
        self.on_table = on_table
        self.load = np.zeros(int(round(BRIDGE_LOAD_S / DT)))
        self.carry = carry(bridge)
        self.sleeve = None if SLEEVE_GAP is None else np.array([m.geom(f"sleeve_{k}").id for k in range(SLEEVE_N)])
        self.grip, self._ready = None, {}
        self.cue_sleeve = m.geom("cue_sleeve").id
        self.set_grip(GRIP[bridge])

    def set_grip(self, grip_m: float | None) -> None:
        """Hold the cue grip_m behind the dome centre (the weld's relative pose; default GRIP[bridge]); the robot's
        settled CARRY for that grip (settled once per grip, cached)."""
        g = round(float(GRIP[self.bridge] if grip_m is None else grip_m), 6)
        if g == self.grip:
            return
        p, q = cue_hold(self.bridge, g)
        self.m.eq_data[self.eqs[0], 3:6] = p
        self.m.eq_data[self.eqs[0], 6:10] = q
        self.m.geom_pos[self.cue_sleeve] = (-g, 0.0, 0.0)          # the drawn sleeve at the grip (looks only)
        self.m.geom_size[self.cue_sleeve, 0] = sleeve_radius(g)
        self.grip = g
        if self.sleeve is not None:
            self.sleeve_at = sleeve_ring(g)
        if g not in self._ready:
            self._ready[g] = self._settle()
        self.ready = self._ready[g]

    # ------------------------------------------------------------ standing ready
    def _hold(self) -> None:
        """The cue and the bridge where the welds hold them (after the robot's qpos is set)."""
        for e in self.eqs:
            grip.place(self.m, self.d, e)

    def _ready_up(self) -> None:
        """The arbiter afresh and the robot holding CARRY (a one-row plan at READY_GAINS) for the arbiter's plan
        interval, so the first row of a stroke is taken at once (as sports/_kit/throwing world.ready_up)."""
        mujoco.mj_forward(self.m, self.d)
        self.arb.reset(self.d)
        why = self.arb.plan(self.d, GROUP_ORDER, [self.carry], kp=READY_GAINS[0], kd=READY_GAINS[1])
        assert why is None, why
        for _ in range(int(LL["min_plan_interval_steps"])):
            self._idle()

    def _idle(self) -> None:
        self.arb.begin_step(self.d)
        for j in range(1, SUBSTEPS + 1):
            self.arb.apply(self.d, j)
            mujoco.mj_step(self.m, self.d)

    def _settle(self) -> np.ndarray:
        """The qpos of the robot standing still in CARRY at SETTLE_AT facing +x, after READY_S; the hand's finger open
        and the sleeve's ring at this grip whatever the last stroke left (the same pose however the world was used)."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        self.close_loop(False)
        if self.sleeve is not None:
            m.geom_pos[self.sleeve] = self.sleeve_at
        d.qpos[self.root:self.root + 2] = SETTLE_AT
        d.qpos[self.arb.qadr] = self.carry
        self._hold()
        self._ready_up()
        while d.time < READY_S:
            self._idle()
        return d.qpos.copy()

    def place(self, stance, pos: dict | None = None, grip_m: float | None = None) -> None:
        """The robot in CARRY at stance (x, y, yaw) holding the cue grip_m behind the dome, still, the balls at pos
        (absent ones parked), time 0."""
        self.set_grip(grip_m)
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.ready
        x, y, yaw = (float(v) for v in stance)
        c, s = math.cos(yaw), math.sin(yaw)
        r = self.root
        px, py = d.qpos[r] - SETTLE_AT[0], d.qpos[r + 1] - SETTLE_AT[1]
        d.qpos[r:r + 2] = x + c * px - s * py, y + s * px + c * py
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]), d.qpos[r + 3:r + 7].copy())
        d.qpos[r + 3:r + 7] = q
        self._hold()
        self.close_loop(False)
        if self.sleeve is not None:                  # the cue in the sleeve: the pivot at the grip, the ring round it
            self.loosen()
            m.geom_pos[self.sleeve] = self.sleeve_at
        for b in BALLS:
            xy = (pos or {}).get(b)
            d.mocap_pos[self.mocap[b]] = PARK if xy is None else (float(xy[0]), float(xy[1]), BALL_Z)
        self._ready_up()

    def close_loop(self, closed: bool) -> None:
        """The hand's finger over the cue (the bar LOOP_GAP above it) or folded into the base (open)."""
        if self.loop is not None:
            self.m.geom_pos[self.loop] = (0.0, 0.0, LOOP_Z if closed else HAND_BASE_Z)
            self.loop_closed = closed

    def loosen(self) -> None:
        """The right hand's grip from the weld to the pivot, at the grip point where it is now (no jump); with the
        pivot on already (the sleeve), the sleeve's ring opens."""
        m, d = self.m, self.d
        if d.eq_active[self.pivot]:
            m.geom_pos[self.sleeve] = SLEEVE_OFF
            return
        hand, cue = m.eq_obj1id[self.pivot], m.eq_obj2id[self.pivot]
        a = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ np.asarray(PALM)
        m.eq_data[self.pivot, 3:6] = d.xmat[cue].reshape(3, 3).T @ (a - d.xpos[cue])
        d.eq_active[self.eqs[0]], d.eq_active[self.pivot] = 0, 1

    def seated(self) -> bool:
        """Whether the cue lies in the V (its axis within SEATED of the seat where it crosses the bridge's frame)."""
        d = self.d
        Rb = d.xmat[self.bridge_id].reshape(3, 3)
        o = Rb.T @ (d.qpos[self.cq:self.cq + 3] - d.xpos[self.bridge_id])
        x = np.zeros(9)
        mujoco.mju_quat2Mat(x, d.qpos[self.cq + 3:self.cq + 7])
        w = Rb.T @ x.reshape(3, 3)[:, 0]
        p = o - (o[0] / w[0]) * w
        return abs(p[1]) < SEATED and abs(p[2]) < SEATED

    def in_groove(self) -> bool:
        """Whether the cue's axis lies within GROOVE_TOL of the V's seat where it crosses the bridge's frame (D21)."""
        d = self.d
        Rb = d.xmat[self.bridge_id].reshape(3, 3)
        o = Rb.T @ (d.qpos[self.cq:self.cq + 3] - d.xpos[self.bridge_id])
        x = np.zeros(9)
        mujoco.mju_quat2Mat(x, d.qpos[self.cq + 3:self.cq + 7])
        w = Rb.T @ x.reshape(3, 3)[:, 0]
        p = o - (o[0] / w[0]) * w
        return bool(abs(p[1]) < GROOVE_TOL and abs(p[2]) < GROOVE_TOL)

    def _bridge_load(self) -> float:
        """The bridge's normal force on the table now (N; D21)."""
        m, d = self.m, self.d
        if not d.ncon:
            return 0.0
        g = d.contact.geom
        f = 0.0
        for c in np.nonzero(self.on_table[g[:, 0], g[:, 1]])[0]:
            mujoco.mj_contactForce(m, d, int(c), self.f6)
            f += self.f6[0]
        return f

    # ------------------------------------------------------------ a stroke
    def sensors(self, k: int) -> dict:
        """What the robot itself measures, as plain lists: its joint encoders (q, qd; the arbiter's order) and motor
        torques (tau), its pelvis IMU (orientation w x y z in the world, angular velocity in the pelvis frame); the
        control step k and its time."""
        d = self.d
        return {"step": int(k), "t": round(k * BODY.dt, 6), "q": d.qpos[self.arb.qadr].tolist(),
                "qd": d.qvel[self.arb.vadr].tolist(), "tau": d.actuator_force[self.arb.aid].tolist(),
                "imu_quat": d.qpos[self.root + 3:self.root + 7].tolist(),
                "imu_gyro": d.qvel[self.rig.fvadr + 3:self.rig.fvadr + 6].tolist()}

    def run(self, pos, stance, rows, qd=None, kp=None, kd=None, cap_s=15.0, record=False, tau=None, grip_m=None,
            lead=10, controller=None) -> dict:
        m, d, arb = self.m, self.d, self.arb
        self.place(stance, pos, grip_m)
        self.borne[:] = 0.0
        self.load[:] = 0.0
        rows = np.atleast_2d(np.asarray(rows, float))
        n = len(rows)
        full = lambda v, dflt: None if v is None and dflt is None else \
            np.array(np.broadcast_to(np.asarray(dflt if v is None else v, float), (n, NJ)))
        plan = {"rows": rows, "qd": full(qd, None), "tau": full(tau, None), "kp": full(kp, READY_GAINS[0]),
                "kd": full(kd, READY_GAINS[1])}
        out = {"contact": False, "t_contact_s": None, "V0": None, "phi": None, "theta": None, "a": None, "b": None,
               "v_lateral": None, "touched": [], "fell": None, "refused": None, "replans": 0, "loop_closed_s": None,
               "loose_s": None}
        frames = [] if record else None
        balls = {b: np.array([*pos[b], BALL_Z], float) for b in BALLS if b in pos}
        bnames = list(balls)
        bxyz = np.array([balls[b] for b in bnames]) if balls else np.zeros((0, 3))
        seen = set()
        cue_ball = balls.get("cue")
        rr = R + TIP_R
        k, steps = 0, int(round(cap_s / BODY.dt))
        sent_end, last_send, stale, cut = 0, -10 ** 9, True, False   # the rows the arbiter has, when it got them
        gap = int(LL["min_plan_interval_steps"])
        while k < steps:
            if out["loose_s"] is None and self.seated():  # the cue lies in the bridge: the finger closes over it
                if self.loop is not None:                   # (the hand bridge) and the grip loosens to the pivot
                    self.close_loop(True)
                    out["loop_closed_s"] = round(k * BODY.dt, 4)
                self.loosen()
                out["loose_s"] = round(k * BODY.dt, 4)
            if controller is not None and k > 0 and k % controller.period == 0:
                new = controller.step(self.sensors(k))     # the closed loop: the plan from here on, or None
                if new is not None:
                    n = k + len(new["rows"])
                    for key in plan:                       # a column the controller leaves out keeps its last row
                        old = plan[key]
                        if old is None and new.get(key) is None:
                            continue
                        nv = new.get(key)
                        tail = np.broadcast_to(np.asarray(nv, float), (n - k, NJ)) if nv is not None else \
                            np.broadcast_to(old[min(k, len(old) - 1)], (n - k, NJ))
                        head = old[:k] if old is not None else np.zeros((k, NJ))
                        plan[key] = np.vstack([head, tail])
                    stale = True
                    out["replans"] += 1
            kp_, kd_ = plan["kp"], plan["kd"]
            change = k > 0 and k < n and ((kp_[k] != kp_[k - 1]).any() or (kd_[k] != kd_[k - 1]).any())
            due = k < n and (stale or change or (k >= sent_end - lead and sent_end < n and not cut))
            if due and k - last_send >= gap:
                end = k + 1
                while end < min(n, k + MAX_ROWS) and not ((kp_[end] != kp_[k]).any() or (kd_[end] != kd_[k]).any()):
                    end += 1
                part = slice(k, end)
                why = arb.plan(d, GROUP_ORDER, plan["rows"][part], None if plan["qd"] is None else plan["qd"][part],
                               None if plan["tau"] is None else plan["tau"][part], kp=kp_[k], kd=kd_[k])
                if why is not None:
                    out["refused"] = {"step": k, "why": why}
                    break
                sent_end, last_send, stale, cut = end, k, False, end < min(n, k + MAX_ROWS)
            arb.begin_step(d)
            for j in range(1, SUBSTEPS + 1):
                arb.apply(d, j)
                c0, v0 = d.qpos[self.cq:self.cq + 3].copy(), d.qvel[self.cv:self.cv + 3].copy()
                q0 = d.qpos[self.cq + 3:self.cq + 7].copy()
                mujoco.mj_step(m, d)
                t = (k * SUBSTEPS + j) * DT
                self.load[(k * SUBSTEPS + j) % len(self.load)] = self._bridge_load()
                if cue_ball is not None:
                    c1 = d.qpos[self.cq:self.cq + 3]
                    if np.linalg.norm(c1 - cue_ball) <= rr:
                        self._measure(out, c0, c1, v0, d.qvel[self.cv:self.cv + 3], q0, d.qpos[self.cq + 3:self.cq + 7],
                                      cue_ball, t)
                        out["in_groove"] = bool(out["loose_s"] is not None and self.in_groove())   # D21
                        out["bridge_load_n"] = round(float(self.load.mean()), 3)
                        if record:
                            frames.append(d.qpos.copy())
                        out["touched"] = sorted(out["touched"], key=lambda e: (e["t"], e["by"], e["ball"]))
                        return self._done(out, frames, bnames, bxyz)
                if len(bnames):
                    self._touches(out, bnames, bxyz, seen, t)
                if self._fallen(k * SUBSTEPS + j) and out["fell"] is None:
                    out["fell"] = round(t, 4)
            if record:
                frames.append(d.qpos.copy())
            k += 1
            if out["fell"] is not None:
                break
        return self._done(out, frames, bnames, bxyz)

    def _done(self, out, frames, bnames, bxyz) -> dict:
        if frames is not None:
            out["frames"] = frames
            out["ball_xyz"] = {b: [float(v) for v in x] for b, x in zip(bnames, bxyz)}
        return out

    def _fallen(self, i: int) -> bool:
        """D16's fall at physics step i: the pelvis below FALL_Z, the trunk tilted more than 60 deg, or more than FALL_N
        borne where no weight is allowed (self.bad), averaged over the last FALL_S."""
        m, d = self.m, self.d
        f = 0.0
        if d.ncon:
            g = d.contact.geom
            for c in np.nonzero(self.bad[g[:, 0], g[:, 1]])[0]:
                mujoco.mj_contactForce(m, d, int(c), self.f6)
                f += self.f6[0]
        self.borne[i % len(self.borne)] = f
        return bool(d.qpos[self.root + 2] < FALL_Z or d.xmat[self.torso, 8] < FALL_TILT_COS
                    or self.borne.mean() > FALL_N)

    def _touches(self, out, bnames, bxyz, seen, t) -> None:
        """First touches of a robot / cue / bridge part with a ball (bounding spheres, then MuJoCo's distance)."""
        m, d = self.m, self.d
        gx = d.geom_xpos[self.gid]
        gap = np.linalg.norm(gx[:, None, :] - bxyz[None, :, :], axis=2) - self.rb[:, None] - R
        for i, bi in zip(*np.nonzero(gap < 0.0)):
            key = (self.parts[i], bnames[bi])
            if key in seen:
                continue
            if mujoco.mj_geomDistance(m, d, int(self.gid[i]), self.ball_geom[bnames[bi]], 0.01, None) <= 0.0:
                seen.add(key)
                out["touched"].append({"by": key[0], "ball": key[1], "t": round(t, 4)})

    @staticmethod
    def _measure(out, c0, c1, v0, v1, q0, q1, ball, t) -> None:
        """The stroke at the dome-ball contact, interpolated inside the physics step that crossed it."""
        rr = R + TIP_R
        dd, e0 = c1 - c0, c0 - ball
        A, Bq, C = dd @ dd, e0 @ dd, e0 @ e0 - rr * rr
        s = 0.0 if C <= 0 or A <= 0 else float(np.clip((-Bq - math.sqrt(max(Bq * Bq - A * C, 0.0))) / A, 0.0, 1.0))
        x0, x1 = np.zeros(9), np.zeros(9)
        mujoco.mju_quat2Mat(x0, q0)
        mujoco.mju_quat2Mat(x1, q1)
        u = x0.reshape(3, 3)[:, 0] + s * (x1.reshape(3, 3)[:, 0] - x0.reshape(3, 3)[:, 0])
        u /= np.linalg.norm(u)
        c = c0 + s * dd
        v = v0 + s * (v1 - v0)
        right = np.cross(u, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        up = np.cross(right, u)
        e = c - ball
        vu = float(v @ u)
        out.update(contact=True, t_contact_s=round(t - (1.0 - s) * DT, 6), V0=vu,
                   phi=math.degrees(math.atan2(u[1], u[0])) % 360.0, theta=math.degrees(math.asin(-u[2])),
                   a=float(e @ right) / R, b=float(e @ up) / R, v_lateral=float(np.linalg.norm(v - vu * u)))

    def legal(self, stance, grip_m: float | None = None) -> str | None:
        """None if the robot in CARRY at stance stands clear of the table (1 cm), else why not."""
        self.place(stance, {}, grip_m)
        mujoco.mj_forward(self.m, self.d)
        for i, g in enumerate(self.gid):
            for t in self.table:
                if mujoco.mj_geomDistance(self.m, self.d, int(g), t, 0.02, None) < 0.01:
                    return f"{self.parts[i]} within 1 cm of the table ({self.m.geom(t).name})"
        return None


@functools.lru_cache(maxsize=6)
def world(bridge: str, ext_m: float = 0.0) -> World:
    if bridge not in BRIDGES:
        raise ValueError(f"bridge must be one of {BRIDGES} (got {bridge!r})")
    if not any(abs(ext_m - e) < 1e-9 for e in EXTENDERS):
        raise ValueError(f"extender must be one of {EXTENDERS} m (got {ext_m!r})")
    return World(bridge, ext_m)


def match_stance(stance) -> list:
    """stance (x, y, yaw in rad) as the match receives it in a stroke command: x, y (m) and the yaw in degrees rounded
    to 6 decimals, the yaw back in rad."""
    x, y, yaw = (float(v) for v in stance)
    return [round(x, 6), round(y, 6), math.radians(round(math.degrees(yaw), 6))]


def run(pos: dict, bridge: str, stance, rows, qd=None, kp=None, kd=None, cap_s: float = 15.0, record: bool = False,
        tau=None, grip_m: float | None = None, ext_m: float = 0.0, controller=None, rounded: bool = True) -> dict:
    """One stroke from CARRY at stance (see the module docstring), the stance rounded as the match rounds a command's
    (match_stance), so that a rehearsal stands where the match stands; rounded=False: the stance as given (the
    platform's own strokes, which no command rounds)."""
    return world(bridge, ext_m).run(pos, match_stance(stance) if rounded else stance, rows, qd, kp, kd, cap_s, record,
                                    tau, grip_m, controller=controller)


def legal_stance(stance, bridge: str, grip_m: float | None = None, ext_m: float = 0.0) -> str | None:
    """None if the robot may stand at stance (x, y, yaw) in CARRY: its feet, body, cue and bridge 1 cm clear of the
    table; else why not."""
    return world(bridge, ext_m).legal(stance, grip_m)


def check_plan(bridge: str, stance, rows, qd=None, kp=None, kd=None, tau=None, grip_m=None,
               ext_m: float = 0.0) -> str | None:
    """Why the arbiter would refuse these rows run from CARRY at stance, or why the robot may not stand there (None:
    neither): their shapes, the joint ranges, the joints' speed limits row to row and from CARRY's target to the first
    row, the feed-forward speeds and torques within the limits, the gains within body.toml [lowlevel]'s caps."""
    if bridge not in BRIDGES:
        return f"bridge must be one of {BRIDGES} (got {bridge!r})"
    W = world(bridge, ext_m)
    A = W.arb
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[1] != NJ or len(rows) < 1 or not np.all(np.isfinite(rows)):
        return f"rows must be finite, n x {NJ}"
    bad = np.argwhere((rows < A.lo - 1e-9) | (rows > A.hi + 1e-9))
    if len(bad):
        r, c = bad[0]
        return f"row {r}: {JOINTS[c]} = {rows[r, c]:.4f} outside its range [{A.lo[c]:.4f}, {A.hi[c]:.4f}]"
    step = A.speed * BODY.dt * (1 + 1e-6) + 1e-12
    moves = np.abs(np.diff(np.vstack([W.carry, rows]), axis=0)) > step
    if moves.any():
        r, c = np.argwhere(moves)[0]
        return (f"{'the first row' if r == 0 else f'rows {r - 1}->{r}'}: {JOINTS[c]} moves faster than "
                f"{A.speed[c]:g} rad/s" + (" from CARRY's target" if r == 0 else ""))
    for name, x, lim in (("qd", qd, A.speed), ("tau", tau, A.tau_max)):
        if x is None:
            continue
        x = np.asarray(x, float)
        if x.shape != rows.shape or not np.all(np.isfinite(x)):
            return f"{name} must be finite, the rows' shape"
        if (np.abs(x) > lim * (1 + 1e-6)).any():
            return f"{name} above a joint's limit"
    for name, x in (("kp", kp), ("kd", kd)):        # any non-negative gain (main #417, LowCmd); the arbiter clips one
        if x is None:                               # above the simulator's stability bound and reports gain_clipped
            continue
        x = np.asarray(x, float)
        if x.shape not in ((NJ,), rows.shape):
            return f"{name} must have {NJ} values, or one row of them per row"
        x = np.broadcast_to(x, rows.shape)
        if not np.all(np.isfinite(x)) or (x < 0).any():
            return f"{name} must be finite and non-negative"
    return legal_stance(stance, bridge, grip_m, ext_m)
