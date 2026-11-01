"""curling_g1: one delivery of a stone by the robot library's Unitree G1 in MuJoCo (shared spec:
progress/reports/14-curling-g1-impl/design.md; feasibility: the step-0 spike, its configuration B).

One delivery, both action levels:
  1. the slide pose (slide_pose.json): the left (sliding) foot flat on the ice, the right leg trailing on its toe, the
     left palm pad on the ice (a curler's stabiliser), the right hand on the stone's handle; settled at rest
     (`python3 delivery.py pose`), then the robot and the stone turned about the hack point (the origin) by the
     delivery angle, so the stone starts on the ray of that angle (R5(c): right-handed delivery from the left hack,
     the stone on the centre line), and moved start_x along the hack (|start_x| <= START_X_MAX);
  2. the push-off (a declared deviation: the leg drive out of the hack is not simulated): robot and stone start at
     rest; the thrower's push rows (`accel`, one acceleration per 20 ms from t = 0, at most PUSH_ROWS rows of
     0..ACCEL_MAX m/s^2, their speed sum(accel) x 20 ms at most PUSH_OFF_MAX) accelerate every body of robot and
     stone alike along the delivery angle (a uniform force m_body x a on each: the hand carries no load, since the
     G1's wrist could not push a 20 kg stone at these accelerations);
  3. the slide: the robot library's open control (Drive: bodies/control/opencontrol.py OpenArbiter, gains="capped",
     feedforward=True; every torque through its output stage, the motor curves and the URDF effort). The legs are the
     platform's, locked at the pose (a PD at body.toml [lowlevel]'s gain caps plus the settle's feed-forward, frozen);
     the waist and both arms are held at the pose (the body's hold: its servo gains with gravity compensation) until
     the plan's rows start, then follow them (one row of 17 targets per 20 ms, sent to the arbiter as two 10 ms
     targets, half way and the row, with the rows' slope as the velocity target; the plan's own gains kp / kd
     within body.toml [lowlevel] caps, default the platform's [controller] gains, and feed-forward torques tau,
     saturated at the effort; no gravity compensation on the plan's joints: send it as tau, gravity_tau); the stone
     held by a floating grip (model_xml); the ice's Coulomb friction applied by the sport (IceFriction). A spin is
     the plan's own handle turn (the high level's: skill.py's standard turn as rows, built from the settled turn and
     side tables here);
  4. the release at the thrower's time release_s (the first 1 ms step at or after it; WCF R5(e): the hand must let
     go before the stone reaches the near hog line, HOG_Y: a stone whose front edge reaches it still held is removed
     from play); the plan goes on after it (the hand off the handle is the thrower's own move: the skill lifts it
     with the turn table's lift); AFTER_S more of the robot (falls, touches of the moving stone: a burned stone,
     WCF R9(a)(I), removed from play), then the robot leaves the sheet (not simulated). The platform's skill
     (skill.py, the high level) releases at planned_release_s: when the stone's centre reaches Y_RELEASE by the
     declared slide.

Results: the stone's state at the release (x, y, vx, vy, its yaw rate omega and the spin rule's verdict), the release
time, a fall (before the release: a delivery fault, the stone is removed from play; after it: recorded only), a robot
touch of the moving stone after the release (it removes the stone, R9(a)(I)), the sensor log every 20 ms up to log_s
(joints, joint speeds, pelvis attitude in the delivery frame and gyro) with the self-collision record at log_s. The
slide is the declared model (pushed, time_to_y): robot and stone pushed together by the push rows and slowing
together at `decel`, along the angle. cut_s ends the player's sensors at the release (its time is the command's,
whatever the execution scatter) or, for a release too late, CUT_M before the stone's front edge reaches the near hog
line by that model from the COMMANDED push, so the sensors never show the scatter's effect on the release (E7).
Deterministic: float64, no clock, no random numbers; the same input gives the same output bit for bit.

Frame: the curling game's (curling.py): the hack is the origin, +y down the sheet, +x right, the ice at z = 0.
Delivery angles in degrees from +y, + = towards +x (right), as the game's.

Contact bits of the model:
  1  the "ice" contacts: the ice plane, the G1's foot spheres (the slider soles), the stone's running band, the left
     palm pad: frictionless in MuJoCo (condim 1), IceFriction applies the friction (MuJoCo's own friction makes a fast
     low-friction sliding contact chatter: a stone at 3 m/s on 12 band spheres has a normal force of 196 +- 90 N,
     contacts appearing and vanishing; spike ice_chatter_test.py)
  4  the G1's collision meshes (body.toml: contype 4, conaffinity 0); the ice has conaffinity 1 | 4 | 16, so a knee,
     shin or hand mesh on the ice is a real contact (friction 1, MuJoCo's default): the fall signal
  16 the holding hand's link (HAND_LINK's collision mesh: contype 16 instead of 4, the hold is a weld, not finger
     contacts): the one robot part the handle ignores while it is held
  2  the stone (contype 2): the granite has conaffinity FREE_AFF = 1 | 4 | 16 (every robot part hits it, held or
     not), the handle (post and grip) HELD_AFF = 1 | 4 while held (every robot part but the holding hand's link)
     and FREE_AFF from the release on (the hand too), so the robot cannot pass through the stone, and a touch of the
     moving stone after the release is a contact (the stone body's body_conaffinity, which MuJoCo's broad phase
     filters by, bodies/README.md §4.2, is FREE_AFF from the build on). The kick's strike boxes (contype 8: sensing
     volumes) touch nothing

    D = shared()                                               # built once per process (about 0.5 s)
    P = push_rows(2.8)                                         # the push to 2.8 m/s at ACCEL_MAX (the last row less)
    r = D.run(P, angle, rows=Q, k0=k0, start_x=sx, release_s=t, log_s=D.cut_s(P, angle, t), tau=D.gravity_tau(Q))
    r = D.run(P, angle, release_s=t)                           # no plan: the pose held, no turn (no spin)
    D.check_plan(Q, k0, kp=None, kd=None, tau=None)            # None or why the plan is refused (run raises it)
    D.spec()                                                   # the plan interface's numbers (row joints, ranges, ...)

    python3 delivery.py pose                                   # regenerate slide_pose.json's settled block
    python3 delivery.py run --push-off 3.0 --angle 1.5         # one delivery (the pose held), with its wall time
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
_ROOT = HERE.parent                      # sim/ in a task (bodies/ next to the sport); sports/ in a checkout
if not (_ROOT / "bodies").is_dir():
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _checkout_alias(name: str, path: Path) -> None:
    """A checkout keeps the shared libraries at sports/_kit/ and framework/skilleval/; a task's simulator has them as
    <sim>/kit and <sim>/skilleval beside the sport (tools/sportlib.py assemble_sim). Import them by those names in a
    checkout too (lowlevel/seat.py, lowlevel/evaluator.py make-cases)."""
    if name in sys.modules or (_ROOT / name).is_dir() or not (path / "__init__.py").is_file():
        return
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
    sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[name])


_checkout_alias("kit", _ROOT / "sports" / "_kit")
_checkout_alias("skilleval", _ROOT / "framework" / "skilleval")
from bodies import load_body, sensing as SN, servo as SV  # noqa: E402
from bodies.control.opencontrol import OpenArbiter  # noqa: E402
from bodies.unitree_g1.body import ARM, LEGS, TORSO  # noqa: E402
from kit import grip  # noqa: E402

sys.path.insert(0, str(HERE / "seat" / "lib"))
import g1_hold  # noqa: E402  (no walking policy: the rig's walker slot holds the legs' pose; the seat's, its practice's)
sys.path.pop(0)

POSE_FILE = HERE / "slide_pose.json"        # private_official (it holds the skill's side table); a practice tree has
SEAT_DIR = HERE / "seat"                     # only the low level's toolkit made from it (seat_pose)
BODY = load_body("unitree_g1")
DECL = BODY.decl
LL = DECL["lowlevel"]

# ---------------------------------------------------------------------------------------------------------- timing
DT = BODY.dt / BODY.substeps             # 0.001 s (body.toml [controller.step]); at 0.002 s the leg PD oscillates
                                         # (spike: a false robot yaw rate of 0.5 rad/s at the release)
ROW_DT = 0.02                            # one low-level row per 20 ms (the spec; [lowlevel]'s plan interval)
ROW_STEPS = int(round(ROW_DT / DT))
LOG_STEPS = ROW_STEPS                    # the sensor log: every 20 ms
MAX_ROWS = int(LL["max_rows"])           # 300 rows (6 s at 20 ms)
MAX_K0 = 1000                            # the first row's step at most (20 s; a delivery is over by then)
T_MAX = 30.0                             # s: the latest release (a delivery stops here)
CHECK_STEPS = 10                         # the fall check every 10 ms

# ---------------------------------------------------------------------------------------------------------- the sheet
Y_RELEASE = 8.5                          # m: the platform's release line (skill.py): its skill lets go when the stone's
                                         # centre reaches it by the declared slide (1.56 m before the near hog line)
HOG_Y = 10.059                           # m: the near hog line (curling.NEAR_HOG_Y): the hand must let go before the
                                         # stone's front edge (its centre y + STONE_R) reaches it (WCF R5(e))
AFTER_S = 1.0                            # s of the robot after the release (falls, touches of the stone)
ACCEL_MAX = 9.1                          # m/s^2: each push row's acceleration is 0 .. this (the action layer checks it):
                                         # elite curlers' mean push-off acceleration, the speed of the centre of mass at
                                         # hack disengagement over the push's duration, of the fastest group (men's
                                         # take-outs: 3.030 m/s in 0.332 s; Bi et al. 2026, Sci Rep 16:32423, Table 1;
                                         # a human's peak is higher, so the cap is conservative)
PUSH_ROWS = 32                           # the push has at most this many 20 ms rows (0.64 s): the longest group's mean
                                         # + 2 SD (women's guards, 0.456 +- 0.096 s; ibid.)
PUSH_OFF_MAX = 3.45                      # m/s: the push's speed, sum(accel) x 20 ms, is at most this (the action layer
                                         # checks it); the slide then releases at up to ~3.23 m/s, the human top
                                         # (curling.V_MAX 3.2); men's take-outs leave the hack at 3.030 + 2 x 0.178 =
                                         # 3.39 m/s (mean + 2 SD; ibid.)
ANGLE_MAX_DEG = 5.0                      # deg: the delivery angle's range is +- this (the action layer checks it)
ACCEL_LIMIT = 12.0                       # m/s^2, m/s, deg: run() refuses more (the execution scatter may push a command a
PUSH_OFF_LIMIT = 4.5                     # little beyond the action ranges; the spike tested 2.4-4.2 m/s, +-2 deg)
ANGLE_LIMIT_DEG = 10.0
STOPPED = 0.005                          # m/s: a held stone slower than this has stopped (no release)
START_X_MAX = 0.05                       # m: robot and stone may start this far left or right of their place in the
                                         # hack (start_x: within the hack's width), at both levels
CUT_M = 0.6                              # m: the player's sensors end at the release, or for a release too late when the
                                         # stone's front edge, by the declared slide from the commanded push-off, is this
                                         # far short of the near hog line (cut_s): more than
                                         # the push-off scatter moves the stone by then (5 sigma of the player's 0.004
                                         # m/s: at most 0.18 m, the 9 s slide to a 0.5 m/s release) plus what arm and
                                         # waist can push it ahead of the pose's grip (under 0.35 m: in the pose the
                                         # grip is 0.433 m from the shoulder, of the arm's 0.466 m reach; single-joint
                                         # moves to the joints' limits pushed it 0.017 m at most or toppled the robot),
                                         # so a hog-line fault never falls inside the sensors (E7)
SENSOR_DIGITS = 4                        # the sensors' resolution: 1e-4 rad, rad/s, quaternion units (a G1 joint
                                         # encoder resolves about 4e-4 rad); with the same command the push-off scatter
                                         # changes the sensors by less than this at in-play speeds (E7: 1e-6..8e-6 for
                                         # 5 sigma draws at releases of 2.1-3.1 m/s, 1.3e-4 at 0.6 m/s)
SENSOR_NOISE = {"pelvis_quat": 5e-4, "pelvis_gyro": 0.004}
                                         # 1 sigma of the IMU's noise in a match (quaternion units, rad/s; a MEMS gyro at
                                         # 50 Hz), drawn from its own stream per throw (sensor_key); rehearsals and tests (no
                                         # key) have none. The joints and joint speeds are the joint sensors' reading, the
                                         # PD's own (bodies/sensing.py, body.toml [sensing]: the encoder's quantum, 1.89e-4
                                         # rad + 5.47e-5 |qd| s, 0.05 rad/s; the throw's stream, Drive.sense_from): they bury
                                         # the push-off scatter's trace (E7)
FAULT_FALL = "delivery fault: the robot fell before the release"      # run()'s fault reasons (the stone leaves play)
FAULT_TOUCH = "delivery fault: the robot touched the moving stone after the release (a burned stone, R9(a)(I))"
FAULT_HOG = "delivery fault: the stone reached the near hog line before the release (R5(e))"
FAULT_NO_RELEASE = "delivery fault: the stone stopped before the release"
RELEASE_SPEED_MAX = 3.35                 # m/s (curling_g1-12): the push alone tops out at about 3.27 at the release (the
                                         # push cap 3.45 m/s), this is 10 sigma of the execution scatter above it; the
                                         # fastest human releases are about 3.2 m/s (Harms 2000). The arm can add more
                                         # (an elbow flick before the release reached 4.0 m/s, 2026-11-01)
FAULT_FAST = (f"delivery fault: the stone left the hand faster than {RELEASE_SPEED_MAX} m/s (faster than any human "
              "release; the arm pushed it)")

# ---------------------------------------------------------------------------------------------------------- the ice
MU_FOOT = 0.01                           # the sliding foot's and the trailing toe's slider soles (must be equal: with a
                                         # larger toe friction the robot yaws, 0.09-0.27 deg of direction at toe 0.02)
MU_PALM = 0.01                           # the left palm pad
MU_STONE = 0.008                         # the stone's running band: 0.078 m/s^2, about a draw's deceleration
V_EPS = 0.02                             # m/s: the Coulomb force is viscous below this slip speed

# ---------------------------------------------------------------------------------------------------------- the stone
STONE_R = 0.145                          # m (curling.py R)
STONE_H = 0.114                          # m: the granite's height
STONE_MASS = 19.96                       # kg: WCF R1(a) at most 19.96 kg (44 lb), handle included
BAND_R, BAND_N, BAND_S = 0.0625, 12, 0.004   # the running band: 12 spheres (4 mm) on a ring about 125 mm across
GRIP = (0.0, -0.03, 0.17)                # the grip point in the stone frame (origin on the ice at its axis): the grip
                                         # bar along x, 3 cm behind the axis, 0.17 m up (a gooseneck handle)
HANDLE_Z, HANDLE_TILT = 0.04, 0.35       # the floating grip's vertical travel (m) and tilt (rad) on the stone

# ---------------------------------------------------------------------------------------------------------- the robot
KP_LEG = 1000.0                          # N m/rad: the legs locked in the slide pose (the platform's lock; until
KD_LEG = 20.0                            # curling_g1-11 body.toml [lowlevel]'s leg gain caps, which #417 removed)
KI_SETTLE = 5000.0                       # N m/(rad s): the settle's integral (the feed-forward; frozen afterwards)
SETTLE_S = 1.0                           # s at rest in the pose to settle it
DROP_M = 0.10                            # a fall: the pelvis this much lower than at the push-off,
TILT_DEG = 15.0                          # or the torso tilted this much (roll or pitch, from the push-off),
                                         # or a robot body other than the slider soles and the palm pad on the ice
LIFT = (0.05, 0.0, 0.03)                 # m: the turn table's lift (the skill's move after the release; the hand moves
LIFT_S = 0.5                             # this much in the robot's frame: right, forward, up), minimum jerk over LIFT_S:
                                         # out to the right and up, off the
                                         # handle (the gap to the stone 1.0 s after the release: 44-51 mm, 26-35 mm
                                         # without). The arm points down at the handle, so a pure 12 cm lift took 40-150
                                         # deg of joint motion and tilted the robot 5.5 deg, and backing off towards
                                         # the body hit the robot's own knee; this one: 13-25 deg, tilt <= 0.33 deg

# ---------------------------------------------------------------------------------------------------------- the spin
SPIN_OMEGA = 0.5                         # rad/s: the stone's yaw rate at the release that is a spin (ccw: +)
TURN_MID = math.radians(-50.0)           # the standard turn's centre (skill.py): 50 deg clockwise of the pose's handle
                                         # (12 o'clock), ccw from -95 to -5 deg, cw back. The right arm is well
                                         # conditioned there; turning the hand counter-clockwise past about +15 deg
                                         # brings it near a singularity (a sideways hand motion needs 2-4 times the
                                         # joint motion, the IK table turns irregular past +30 deg), and a turn from
                                         # -45 to +45 deg scattered ccw releases by +-0.1 deg at low speed
PSI_DEG = (-115.0, 15.0, 2.5)            # the turn table: handle angles from, to, step (deg; 0 = the pose)
D_SIDE = 0.02                            # m: the side table's step (the hand moved sideways, its joints per metre)

# ---------------------------------------------------------------------------------------------------------- joints
LOG_JOINTS = list(LEGS) + list(TORSO) + [f"left_{a}_joint" for a in ARM] + [f"right_{a}_joint" for a in ARM]
ROW_JOINTS = LOG_JOINTS[12:]             # a low-level row: waist yaw, roll, pitch, left arm 7, right arm 7 (the
                                         # Unitree SDK order, as bodies/control/arbiter.py)
RIGHT = slice(10, 17)                    # the right (stone) arm in a row
HAND_LINK = "right_wrist_yaw_link"       # the holding hand's link (no hand mounted: right_mount, welded to the handle, is
                                         # on it); in the slide and the standard turn its mesh stays 23 mm from the grip
HAND_BIT = 16                            # its contype (the module docstring's contact bits)
HELD_AFF = 1 | 4                         # the handle's conaffinity while held: every robot part but the hand's link
FREE_AFF = 1 | 4 | HAND_BIT              # the granite's, the ice's and, from the release on, the handle's
HANDLE_GEOMS = ("handle_post", "handle_grip")


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_of(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def rotvec(R) -> np.ndarray:
    """The rotation vector (axis * angle, rad) of the rotation matrix R."""
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, quat_of(R), 1.0)
    return v


# ---------------------------------------------------------------------------------------------------------- the model
def model_xml(pose: dict) -> str:
    """The delivery's world: the ice, the library's G1 (no hand: the right hand holds the stone's grip by a weld) with a
    palm pad in its left hand, the stone with its floating grip, the hold."""
    root = ET.Element("mujoco", model="curling_g1_delivery")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=repr(DT), integrator="implicitfast", cone="elliptic", impratio="1")
    ET.SubElement(root, "size", memory="64M")
    for sec in ("default", "asset", "worldbody"):
        ET.SubElement(root, sec)
    wb = root.find("worldbody")
    ET.SubElement(wb, "light", pos="0 -2 4", dir="0 0.4 -1", directional="true", diffuse="0.8 0.8 0.8")
    ET.SubElement(wb, "geom", name="ice", type="plane", size="2.4 25 0.1", pos="0 20 0", rgba="0.92 0.95 1 1",
                  contype="1", conaffinity=str(FREE_AFF), friction="0.01 0.005 0.0001", condim="1")
    BODY.mount(root, "", (0.0, 0.0, 0.0), math.pi / 2, hand=None, arm="right")
    hand = 0
    for b in root.iter("body"):
        n = b.get("name", "")
        if n == HAND_LINK:                                               # the holding hand's link: its own bit
            for g in b.findall("geom"):
                if g.get("class") == "g1_collision":
                    g.set("contype", str(HAND_BIT))
                    hand += 1
        if n in ("left_ankle_roll_link", "right_ankle_roll_link"):       # the slider soles (priority 1 in model.xml:
            for g in b.findall("geom"):                                  # their friction is the contact's)
                if g.get("class") == "g1_foot":
                    g.set("friction", f"{MU_FOOT!r} 0.005 0.0001")
                    g.set("condim", "1")
        if n == "left_mount":                                            # the palm pad (a slider, 50 g)
            P = pose["palm_pad"]
            ET.SubElement(b, "geom", name="palm_pad", type="sphere", size=repr(P["radius_m"]),
                          pos=" ".join(repr(float(v)) for v in P["pos"]), priority="1",
                          friction=f"{MU_PALM!r} 0.005 0.0001", contype="1", conaffinity="1", condim="1",
                          rgba="0.1 0.6 0.1 1", mass="0.05")
    assert hand, f"{HAND_LINK}: no collision geom"
    st = ET.SubElement(wb, "body", name="stone", pos="0 0.6 0")       # origin on the ice at its axis
    ET.SubElement(st, "freejoint", name="stone_free")
    Izz = 0.5 * STONE_MASS * STONE_R ** 2
    Ixx = STONE_MASS * (3 * STONE_R ** 2 + STONE_H ** 2) / 12
    ET.SubElement(st, "inertial", pos=f"0 0 {STONE_H / 2 + 0.004!r}", mass=repr(STONE_MASS),
                  diaginertia=f"{Ixx!r} {Ixx!r} {Izz!r}")
    ET.SubElement(st, "geom", name="stone_body", type="cylinder", size=f"{STONE_R!r} {(STONE_H - 0.006) / 2!r}",
                  pos=f"0 0 {0.006 + (STONE_H - 0.006) / 2!r}", rgba="0.35 0.35 0.38 1", contype="2",
                  conaffinity=str(FREE_AFF), mass="0")
    ET.SubElement(st, "geom", name="stone_top", type="cylinder", size=f"{STONE_R * 0.75!r} 0.004",
                  pos=f"0 0 {STONE_H!r}", rgba="0.85 0.15 0.15 1", contype="0", conaffinity="0", mass="0")
    ET.SubElement(st, "geom", name="handle_post", type="capsule",
                  fromto=f"0 0.03 {STONE_H!r} 0 {GRIP[1]!r} {GRIP[2]!r}", size="0.012", rgba="0.85 0.15 0.15 1",
                  contype="2", conaffinity=str(HELD_AFF), mass="0")
    ET.SubElement(st, "geom", name="handle_grip", type="capsule",
                  fromto=f"-0.05 {GRIP[1]!r} {GRIP[2]!r} 0.05 {GRIP[1]!r} {GRIP[2]!r}", size="0.014",
                  rgba="0.85 0.15 0.15 1", contype="2", conaffinity=str(HELD_AFF), mass="0")
    for k in range(BAND_N):
        a = 2 * math.pi * k / BAND_N
        ET.SubElement(st, "geom", name=f"band{k}", type="sphere", size=repr(BAND_S),
                      pos=f"{BAND_R * math.cos(a)!r} {BAND_R * math.sin(a)!r} {BAND_S!r}", priority="1",
                      friction=f"{MU_STONE!r} 0.005 0.0001", contype="1", conaffinity="1", condim="1",
                      rgba="0.2 0.2 0.2 1", mass="0")
    # the floating grip: a light body on the stone (a vertical slide and two tilt hinges) that the hand holds, so the
    # hold passes horizontal force and yaw torque only: the robot neither leans on the stone nor lifts it, and the
    # stone carries its own weight (spike: with a rigid hold the stone carried 82-235 N under pose errors, and the
    # release took a support away)
    hb = ET.SubElement(st, "body", name="handle", pos=" ".join(repr(float(v)) for v in GRIP))
    ET.SubElement(hb, "inertial", pos="0 0 0", mass="0.05", diaginertia="1e-5 1e-5 1e-5")
    ET.SubElement(hb, "joint", name="handle_z", type="slide", axis="0 0 1", range=f"{-HANDLE_Z!r} {HANDLE_Z!r}",
                  damping="2", armature="0.01")
    for ax, nm in (("1 0 0", "handle_tx"), ("0 1 0", "handle_ty")):
        ET.SubElement(hb, "joint", name=nm, type="hinge", axis=ax, range=f"{-HANDLE_TILT!r} {HANDLE_TILT!r}",
                      damping="0.05", armature="0.001")
    eq = ET.SubElement(root, "equality")                # the hold (sports/_kit/grip.py; its relpose from slide_pose.json)
    ET.SubElement(eq, "weld", name="hold", body1="right_mount", body2="handle", relpose="0 0 0 1 0 0 0",
                  solref="0.002 1")
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


class Addr:
    """Name -> index helpers of the compiled model."""

    def __init__(self, m):
        self.m = m
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.jid, self.bid, self.gid = jid, bid, gid
        self.pelvis, self.torso, self.stone = bid("pelvis"), bid("torso_link"), bid("stone")
        self.handle, self.mount = bid("handle"), bid("right_mount")
        self.ice = gid("ice")
        self.eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "hold")
        fj = int(m.body_jntadr[self.pelvis])
        self.fq, self.fv = int(m.jnt_qposadr[fj]), int(m.jnt_dofadr[fj])
        sj = int(m.body_jntadr[self.stone])
        self.sq, self.sv = int(m.jnt_qposadr[sj]), int(m.jnt_dofadr[sj])
        self.log_q = np.array([m.jnt_qposadr[jid(n)] for n in LOG_JOINTS])
        self.log_v = np.array([m.jnt_dofadr[jid(n)] for n in LOG_JOINTS])
        self.row_q, self.row_v = self.log_q[12:], self.log_v[12:]
        self.lo = m.jnt_range[[jid(n) for n in ROW_JOINTS], 0].copy()
        self.hi = m.jnt_range[[jid(n) for n in ROW_JOINTS], 1].copy()
        robot = np.array([m.body_rootid[m.geom_bodyid[g]] == self.pelvis and
                          bool(m.geom_contype[g] or m.geom_conaffinity[g]) for g in range(m.ngeom)])
        sole = np.zeros(m.ngeom, bool)
        for s in ("left", "right"):
            b = bid(f"{s}_ankle_roll_link")
            sole |= (m.geom_bodyid == b) & (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        self.palm = gid("palm_pad")
        sole[self.palm] = True
        self.is_robot = robot                                   # every robot geom that can touch something
        self.is_bad_on_ice = robot & ~sole                      # a robot geom other than the soles and the pad
        self.is_stone = np.array([m.body_rootid[m.geom_bodyid[g]] == self.stone for g in range(m.ngeom)])
        self.handle_geoms = [gid(n) for n in HANDLE_GEOMS]       # held: they ignore the hand's link (HELD_AFF)
        self.sliders = np.array([g for g in range(m.ngeom) if m.geom_condim[g] == 1 and g != self.ice], int)
        self.robot_q = np.array([int(m.jnt_qposadr[j]) + i for j in range(m.njnt)          # the robot's qpos (its free
                                 if m.body_rootid[m.jnt_bodyid[j]] == self.pelvis           # joint, then its joints in
                                 for i in range(7 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1)])   # model order)

    def joint_qpos(self, d) -> dict:
        """Every joint's qpos by name (the free joints' 7 numbers)."""
        m, out = self.m, {}
        for j in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            a = int(m.jnt_qposadr[j])
            k = 7 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
            out[n] = [float(v) for v in d.qpos[a:a + k]]
        return out

    def set_joint_qpos(self, d, q: dict) -> None:
        m = self.m
        for n, v in q.items():
            j = self.jid(n)
            if j < 0:
                raise ValueError(f"slide_pose.json: joint {n!r} is not in the model (run: python3 delivery.py pose)")
            a = int(m.jnt_qposadr[j])
            d.qpos[a:a + len(v)] = v


# ---------------------------------------------------------------------------------------------------------- the ice
class IceFriction:
    """Coulomb friction of the slider contacts on the ice, applied by the sport (the contacts are frictionless in
    MuJoCo, see the module docstring): per contact F = -mu N v_t / max(|v_t|, V_EPS) at the contact point (N: the
    contact's normal force of the last step; v_t: the point's velocity along the ice), summed per body into
    xfrc_applied (a force at the body's centre of mass and its torque). mu is each slider geom's friction[0]."""

    def __init__(self, m, A: Addr):
        self.ice = A.ice
        self.mu = np.zeros(m.ngeom)
        self.mu[A.sliders] = m.geom_friction[A.sliders, 0]
        self.bodies = np.unique(m.geom_bodyid[A.sliders])
        slot = np.full(m.nbody, -1)
        slot[self.bodies] = np.arange(len(self.bodies))
        self.gbody = m.geom_bodyid.copy()                       # per geom: its body, its body's slot, its root
        self.gslot = slot[m.geom_bodyid]
        self.groot = m.body_rootid[m.geom_bodyid]
        self.nb = len(self.bodies)
        self.acc = np.zeros((self.nb, 6))

    def apply(self, d) -> None:
        """xfrc_applied of the slider bodies from the contacts of the last step (vectorised, written out by
        component: np.cross and np.add.at cost more than the rest together)."""
        xf = d.xfrc_applied
        xf[self.bodies] = 0.0
        if d.ncon == 0:
            return
        con = d.contact
        g = con.geom
        ice = self.ice
        g0, g1 = g[:, 0], g[:, 1]
        other = np.where(g0 == ice, g1, g0)
        adr = con.efc_address
        sel = np.flatnonzero(((g0 == ice) | (g1 == ice)) & (self.mu[other] > 0) & (adr >= 0))
        if sel.size == 0:
            return
        gs = other[sel]
        b = self.gbody[gs]
        p = con.pos[sel]
        N = np.maximum(d.efc_force[adr[sel]], 0.0)
        cv = d.cvel[b]                                     # (angular, linear) at the root's subtree centre of mass
        r = p - d.subtree_com[self.groot[gs]]
        wx, wy, wz = cv[:, 0], cv[:, 1], cv[:, 2]
        vx = cv[:, 3] + wy * r[:, 2] - wz * r[:, 1]        # the contact point's velocity along the ice
        vy = cv[:, 4] + wz * r[:, 0] - wx * r[:, 2]
        k = -self.mu[gs] * N / np.maximum(np.sqrt(vx * vx + vy * vy), V_EPS)
        Fx, Fy = k * vx, k * vy
        q = p - d.xipos[b]                                 # the torque about the body's centre of mass
        s, nb, acc = self.gslot[gs], self.nb, self.acc
        acc[:, 0] = np.bincount(s, Fx, nb)
        acc[:, 1] = np.bincount(s, Fy, nb)
        acc[:, 3] = np.bincount(s, -q[:, 2] * Fy, nb)
        acc[:, 4] = np.bincount(s, q[:, 2] * Fx, nb)
        acc[:, 5] = np.bincount(s, q[:, 0] * Fy - q[:, 1] * Fx, nb)
        xf[self.bodies] = acc


# ---------------------------------------------------------------------------------------------------------- the robot
def log_index(rob, A):
    """The logged joints (A.log_q, LOG_JOINTS) as indices into the drive's joint order (rob.qadr: its sensors'
    reading, OpenArbiter.measured)."""
    at = {int(a): i for i, a in enumerate(rob.qadr)}
    return np.array([at[int(a)] for a in A.log_q])


class Drive(OpenArbiter):
    """The G1's drive in the delivery: the robot library's open control (bodies/control/opencontrol.py OpenArbiter,
    gains="capped", feedforward=True: every torque through its output stage, the motor curves and the URDF effort),
    10 ms control steps of 1 ms physics. The legs are the platform's: locked at the pose (a PD at KP_LEG, KD_LEG,
    body.toml [lowlevel]'s caps, plus the settle's feed-forward); the waist and arms are held at the pose's targets
    (the body's hold: its servo gains with gravity compensation) until the plan's rows start (row(): the arbiter's
    command, only the 17 upper-body joints, so the legs keep the platform's lock). The rig's self-collision monitor
    every physics step (recorded only, as rig.apply does). The monitor counts only the robot's own contact pairs, so
    in a step without any robot-robot contact it is given an empty contact list (NO_CONTACTS): the same record (its
    update then only counts the step), without its search of every contact (a fifth of the delivery's time)."""

    NO_CONTACTS = SimpleNamespace(ncon=0)

    def __init__(self, m, A: Addr, leg_q, leg_ff):
        g1_hold.install(leg_q)                      # the walker slot without a policy (seat/lib/g1_hold.py; v0.1: a seat
        # and its practice hold no walking policy); the legs are the lock's in every delivery, never a walker's
        super().__init__(BODY.rig(m, "", arm="right", hand=None, walker=g1_hold.NAME), gains="capped", feedforward=True)
        assert list(self.JOINTS) == LOG_JOINTS and KP_LEG <= self.kp_max[0]
        self.is_robot = A.is_robot
        self.leg_q = np.asarray(leg_q, float).copy()
        self.leg_ff = np.asarray(leg_ff, float).copy()
        self.up_ix = np.r_[self.GROUPS["waist"], self.GROUPS["arms"]]
        self.row_speed = self.speed[self.up_ix]

    def lock(self, d, target, key=None) -> None:
        """After the robot is placed: the legs locked at the pose, the waist and arms held at target (17), the
        monitor afresh, the joint sensors' stream restarted (sense_from)."""
        self.sense_from(key)
        self.reset(d, legs="agent")
        self.plans["legs"] = dict(Q=self.leg_q[None], QD=None, TAU=self.leg_ff[None].copy(), i=0,
                                  kp=np.full(12, KP_LEG), kd=np.full(12, KD_LEG), clip=True, take=False)
        self.q_a[self.up_ix] = self.q_b[self.up_ix] = target
        self.rig.selfcol.reset()

    def sense_from(self, key) -> None:
        """The joint sensors' stream for one delivery (bodies/sensing.py, body.toml [sensing]: the PD acts on the
        measured joint state): from the throw's key (a match's throw: Match.sensor_key, the same for the two sides'
        corresponding throws), else the sensors' seed-0 stream; restarted at every delivery, so a delivery never
        depends on the ones before it (a keyless one is the seat's rehearsal's, lib/slide.py, bit for bit)."""
        self.sense.reset()
        if key is not None:
            self.sense.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([*map(int, key), SN.SALT, 1])))

    def set_leg_ff(self, ff) -> None:
        """The legs' feed-forward from the next control step (the settle's integral)."""
        self.leg_ff[:] = ff
        self.plans["legs"]["TAU"][0] = ff

    def row(self, d, prev, row, tau, kp, kd) -> None:
        """One plan row over the next 20 ms: the targets half way, then the row (10 ms each), the rows' slope as the
        velocity target, the row's feed-forward torques (17) and the plan's gains (None: the platform's)."""
        q = np.vstack([(prev + row) / 2.0, row])
        why = self.command(d, q=q, qd=(row - prev) / ROW_DT, tau=tau, kp=kp, kd=kd)
        if why:
            raise ValueError(why)

    def hold_row(self, d, row, tau, kp, kd) -> None:
        """After the last row: the last row held at rest (velocity target 0), its feed-forward torques kept."""
        why = self.command(d, q=row, tau=tau, kp=kp, kd=kd)
        if why:
            raise ValueError(why)

    def physics_step(self, d, k) -> None:
        """Physics step k's torques (a control step every BODY.substeps steps) and the self-collision record."""
        j = k % self.substeps
        if j == 0:
            self.begin_step(d)
        g = d.contact.geom
        own = d.ncon and np.any(self.is_robot[g[:, 0]] & self.is_robot[g[:, 1]])
        self.rig.selfcol.update(d if own else self.NO_CONTACTS)
        self.apply(d, j + 1)


# ---------------------------------------------------------------------------------------------------------- the IK
def solve_ik(m, d, qa, va, body, p_t, R_t, w, q0, lo, hi, iters=300):
    """Damped least squares on joints (qa, va) for `body`'s frame at (p_t, R_t), the errors weighted per world axis
    (w: x, y, z, rotation about x, y, z), a pull towards q0 in the null space, within [lo, hi]. Returns (q, position
    error, rotation error vector), the errors unweighted."""
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    W = np.asarray(w, float)
    n = len(qa)
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        ep = p_t - d.xpos[body]
        er = rotvec(R_t @ d.xmat[body].reshape(3, 3).T)
        e = np.r_[ep, er] * W
        if np.linalg.norm(e) < 1e-8:
            break
        mujoco.mj_jacBody(m, d, jp, jr, body)
        J = np.r_[jp[:, va], jr[:, va]] * W[:, None]
        Jinv = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(6))
        dq = Jinv @ e + 0.05 * (np.eye(n) - Jinv @ J) @ (q0 - d.qpos[qa])
        d.qpos[qa] = np.clip(d.qpos[qa] + np.clip(dq, -0.1, 0.1), lo, hi)
    mujoco.mj_kinematics(m, d)
    return d.qpos[qa].copy(), p_t - d.xpos[body], rotvec(R_t @ d.xmat[body].reshape(3, 3).T)


TURN_W = (1.0, 1.0, 0.1, 0.03, 0.03, 0.3)     # the turn: the grip's horizontal position and yaw matter, the floating
                                               # grip takes up height and tilt within its travel (equal weights leave
                                               # 2-9 mm of horizontal error beyond 43 deg; these 0.02 mm, 3 mm high)
LIFT_W = (1.0, 1.0, 1.0, 0.3, 0.3, 0.3)        # the lift: the hand's position (and its attitude, softly)


def turn_tables(m, qpos, A: Addr, psis):
    """The right arm's joints that turn the stone by psi about its own vertical axis (the stone flat, in place) from
    the settled configuration qpos, solved outwards from psi = 0, each from its neighbour; per psi the joint change
    that moves the hand by LIFT from there, and the joint change per metre that moves it sideways (to the right of
    the delivery line; the side table, from a D_SIDE step). Returns (turn (n, 7), lift (n, 7), side (n, 7), errors per
    psi: (horizontal position m, height m, yaw rad, tilt rad))."""
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    qa, va = A.row_q[RIGHT], A.row_v[RIGHT]
    lo, hi = A.lo[RIGHT] + 0.02, A.hi[RIGHT] - 0.02
    p0, R0 = d.xpos[A.mount].copy(), d.xmat[A.mount].reshape(3, 3).copy()
    axis = d.xpos[A.stone].copy()
    q_start = d.qpos[qa].copy()
    n = len(psis)
    turn, lift, side, errs = np.zeros((n, 7)), np.zeros((n, 7)), np.zeros((n, 7)), [None] * n
    i0 = int(np.argmin(np.abs(psis)))
    for order in (range(i0, n), range(i0, -1, -1)):
        d.qpos[qa] = q_start
        for i in order:
            Rz = rotz(psis[i])
            q, ep, er = solve_ik(m, d, qa, va, A.mount, axis + Rz @ (p0 - axis), Rz @ R0, TURN_W, q_start, lo, hi)
            turn[i] = q
            errs[i] = (float(np.hypot(ep[0], ep[1])), float(ep[2]), float(er[2]), float(np.hypot(er[0], er[1])))
    for i in range(n):                                   # the lift from each turn configuration
        d.qpos[:] = qpos
        d.qpos[qa] = turn[i]
        mujoco.mj_kinematics(m, d)
        p, R = d.xpos[A.mount].copy(), d.xmat[A.mount].reshape(3, 3).copy()
        q, _, _ = solve_ik(m, d, qa, va, A.mount, p + np.array(LIFT), R, LIFT_W, turn[i], lo, hi)
        lift[i] = q - turn[i]
        d.qpos[qa] = turn[i]
        Rz = rotz(psis[i])
        q, _, _ = solve_ik(m, d, qa, va, A.mount, axis + Rz @ (p0 - axis) + np.array([D_SIDE, 0.0, 0.0]), Rz @ R0,
                           TURN_W, turn[i], lo, hi)
        side[i] = (q - turn[i]) / D_SIDE
    return turn, lift, side, errs


# ---------------------------------------------------------------------------------------------------------- set-up
def load_pose(path=POSE_FILE) -> dict:
    return json.loads(Path(path).read_text())


def seat_pose() -> dict:
    """The pose rebuilt from the low level's public toolkit files (seat/slide.json, seat/delivery.xml: lowlevel/seat.py
    makes them from slide_pose.json, and tests/test_lowlevel.py checks that they have not drifted): the practice
    tree's, which has no slide_pose.json (sport.toml [package] private_official). It holds what run() reads, bit for
    bit: the pose's targets, the palm pad, the hold's relpose, the legs' feed-forward, the settled start (the keyframe)
    and the turn table that the lift after the release reads; not the side table (the platform skill's)."""
    K = json.loads((SEAT_DIR / "slide.json").read_text())
    root = ET.parse(SEAT_DIR / "delivery.xml").getroot()
    pad = next(g for g in root.iter("geom") if g.get("name") == "palm_pad")
    T = K["lift_table"]
    return {"pose": {"joints": {**dict(zip(K["leg_joints"], K["leg_targets"])),
                                **dict(zip(K["row_joints"], K["pose_targets"]))}},
            "palm_pad": {"radius_m": float(pad.get("size")), "pos": [float(v) for v in pad.get("pos").split()]},
            "settled": {"relpose": K["relpose"], "leg_tau_ff_nm": K["leg_tau_ff_nm"],
                        "start_qpos": [float(v) for v in root.find("keyframe/key").get("qpos").split()],
                        "turn": {"psi": [math.radians(v) for v in T["psi_deg"]], "right_arm": T["right_arm"],
                                 "lift": T["lift"]}}}


def pose_key(pose: dict) -> str:
    """The settle's inputs (the pose, the model's constants, the robot's revision): the settled block is stale when
    this differs from the one it was made with."""
    inp = dict(pose=pose["pose"], palm=pose["palm_pad"], body=DECL["body"]["revision"],
               k=[DT, KP_LEG, KD_LEG, KI_SETTLE, SETTLE_S, MU_FOOT, MU_PALM, MU_STONE, V_EPS, STONE_MASS, STONE_R,
                  STONE_H, list(GRIP), HANDLE_Z, HANDLE_TILT, TURN_MID, list(PSI_DEG), list(LIFT), LIFT_W, TURN_W,
                  D_SIDE])
    return hashlib.sha256(json.dumps(inp, sort_keys=True).encode()).hexdigest()[:16]


def settled_digest(pose: dict) -> str:
    """A digest of the settled block (the start, the feed-forward, the turn's tables): what skill.py's calibration was
    made from."""
    return hashlib.sha256(json.dumps(pose["settled"], sort_keys=True).encode()).hexdigest()[:16]


def upper_targets(joints: dict) -> np.ndarray:
    return np.array([joints[n] for n in ROW_JOINTS], float)


def settle(pose: dict) -> dict:
    """The settled block of slide_pose.json (deterministic): the pose placed (its joints, pelvis, stone; the hold's
    relpose taken from that placement), SETTLE_S at rest with the legs' integral (the feed-forward; frozen
    afterwards), shifted in x to put the stone's axis on the centre line, 0.3 s more at rest with the feed-forward
    frozen (the support loads); the turn and lift tables from the settled state."""
    m = mujoco.MjModel.from_xml_string(model_xml(pose))
    A = Addr(m)
    d = mujoco.MjData(m)
    P = pose["pose"]
    joints = P["joints"]
    d.qpos[A.fq:A.fq + 3] = P["pelvis_pos"]
    d.qpos[A.fq + 3:A.fq + 7] = P["pelvis_quat"]
    for n, v in joints.items():
        d.qpos[m.jnt_qposadr[A.jid(n)]] = v
    d.qpos[A.sq:A.sq + 7] = [0.0, P["stone_y"], 0.0, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_kinematics(m, d)
    Rh = d.xmat[A.mount].reshape(3, 3)
    rel_p = Rh.T @ (d.xpos[A.handle] - d.xpos[A.mount])
    rel_q = quat_of(Rh.T @ d.xmat[A.handle].reshape(3, 3))
    m.eq_data[A.eq][0:3] = 0.0
    m.eq_data[A.eq][3:6] = rel_p
    m.eq_data[A.eq][6:10] = rel_q
    d.eq_active[A.eq] = 1
    mujoco.mj_forward(m, d)
    leg_q = np.array([joints[n] for n in LEGS])
    rob = Drive(m, A, leg_q, np.zeros(12))
    fric = IceFriction(m, A)
    up = upper_targets(joints)
    rob.lock(d, up)
    ff = np.zeros(12)
    for k in range(int(round(SETTLE_S / DT))):
        rob.physics_step(d, k)
        fric.apply(d)
        mujoco.mj_step(m, d)
        ff += KI_SETTLE * (leg_q - d.qpos[rob.qadr[:12]]) * DT    # the legs' integral (then frozen)
        rob.set_leg_ff(ff)
    dx = -d.qpos[A.sq]                                   # the stone's axis to the centre line (robot and stone)
    d.qpos[A.fq] += dx
    d.qpos[A.sq] += dx
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    for a in (A.fq, A.sq):                               # the free joints' quaternions at a fixed point of MuJoCo's
        q = d.qpos[a + 3:a + 7]                          # normalization: the seat's keyframe (normalized by the
        for _ in range(4):                               # compiler) and the match's start (by mj_forward) then agree
            mujoco.mju_normalize4(q)                     # bit for bit
    start = A.joint_qpos(d)
    d2 = mujoco.MjData(m)                                # 0.3 s more at rest: the loads (a record)
    d2.qpos[:] = d.qpos
    mujoco.mj_forward(m, d2)
    rob.lock(d2, up)
    loads = {"slide_foot": 0.0, "toe": 0.0, "palm": 0.0, "stone": 0.0}
    groups = support_groups(m, A)
    for k in range(300):
        rob.physics_step(d2, k)
        fric.apply(d2)
        mujoco.mj_step(m, d2)
    f6 = np.zeros(6)
    for i in range(d2.ncon):
        c = d2.contact[i]
        if A.ice in (c.geom1, c.geom2):
            g = c.geom2 if c.geom1 == A.ice else c.geom1
            mujoco.mj_contactForce(m, d2, i, f6)
            for k, s in groups.items():
                if g in s:
                    loads[k] += float(f6[0])
    psis = np.radians(np.arange(PSI_DEG[0], PSI_DEG[1] + PSI_DEG[2] / 2, PSI_DEG[2]))
    turn, lift, side, errs = turn_tables(m, d.qpos.copy(), A, psis)
    settled_up = d.qpos[A.row_q]
    turn = turn + (up[RIGHT] - settled_up[RIGHT])        # the table's psi = 0 row is the pose's targets (the sag kept)
    e = np.array(errs)
    used = np.abs(psis - TURN_MID) <= math.pi / 4 + 0.05  # the turn before the release
    hz = start["handle_z"][0]
    return {
        "key": pose_key(pose),
        "relpose": [float(v) for v in m.eq_data[A.eq][3:10]],
        "start": start,
        "leg_tau_ff_nm": [float(v) for v in rob.leg_ff],
        "support_n": {k: round(v, 1) for k, v in loads.items()},
        "sag_deg": {n: round(math.degrees(d.qpos[m.jnt_qposadr[A.jid(n)]] - joints[n]), 3) for n in joints},
        "turn": {"psi": [float(v) for v in psis], "right_arm": turn.tolist(), "lift": lift.tolist(),
                 "side": side.tolist(),
                 "worst_error_used": {"horizontal_mm": round(1000 * float(e[used, 0].max()), 2),
                                      "height_mm": round(1000 * float(np.abs(e[used, 1]).max()), 2),
                                      "yaw_deg": round(math.degrees(float(np.abs(e[used, 2]).max())), 3),
                                      "tilt_deg": round(math.degrees(float(e[used, 3].max())), 3)},
                 "handle_z_m": round(hz, 5)},
    }


def support_groups(m, A: Addr) -> dict:
    """The ice contacts' groups (for the support loads)."""
    side = lambda s: {g for g in range(m.ngeom) if m.geom_bodyid[g] == A.bid(f"{s}_ankle_roll_link")
                      and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE}
    return {"slide_foot": side("left"), "toe": side("right"), "palm": {A.palm},
            "stone": {g for g in range(m.ngeom) if A.is_stone[g] and m.geom_contype[g] == 1}}


# ---------------------------------------------------------------------------------------------------------- rows
def push_speed(accel) -> float:
    """The push's speed (m/s): sum(accel) x 20 ms (the ice's friction not counted)."""
    return float(np.sum(np.asarray(accel, dtype=float))) * ROW_DT


def push_rows(push_off: float, a: float = ACCEL_MAX) -> list:
    """The push to push_off (m/s) at the constant acceleration a, the last row less (rounded to 6 decimals; the speed
    within 1e-6 of push_off): the skill's and the simple baselines' push."""
    n = max(1, math.ceil(round(push_off / (a * ROW_DT), 9)))
    if n > PUSH_ROWS:
        raise ValueError(f"push_off {push_off} m/s needs {n} rows at {a} m/s^2 (at most {PUSH_ROWS})")
    return [a] * (n - 1) + [round(push_off / ROW_DT - a * (n - 1), 6)]


def check_push(accel, a_max=ACCEL_MAX, v_max=PUSH_OFF_MAX) -> str | None:
    """The push rows: 1..PUSH_ROWS finite accelerations (m/s^2) each 0..a_max, their speed at most v_max. None or
    the reason."""
    try:
        P = np.asarray(accel, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return "accel must be a list of numbers (m/s^2, one per 20 ms)"
    if P.ndim != 1 or not 1 <= len(P) <= PUSH_ROWS or not np.all(np.isfinite(P)):
        return f"accel must be a list of 1..{PUSH_ROWS} finite numbers (m/s^2, one per 20 ms)"
    if (P < 0).any() or (P > a_max + 1e-9).any():
        return f"each push row is 0..{a_max} m/s^2"
    if push_speed(P) > v_max + 1e-9:
        return f"the push's speed sum(accel) x {ROW_DT} s is at most {v_max} m/s"
    return None


def check_gains(rows, kp, kd, tau) -> str | None:
    """A plan's optional gains and feed-forward torques, as the arbiter takes them (OpenArbiter.command): kp, kd one
    number or 17, finite, non-negative (a kp above the simulator's stability bound is clipped to it by the arbiter:
    #417); tau one row of 17 or one per row, finite
    (saturated at the joints' effort, not refused). None or the reason."""
    for v, name in ((kp, "kp"), (kd, "kd")):
        if v is None:
            continue
        try:
            a = np.asarray(v, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return f"{name} must be one number or 17"
        if a.ndim > 1 or (a.ndim == 1 and len(a) != 17) or not np.all(np.isfinite(a)):
            return f"{name} must be one number or 17 ({', '.join(ROW_JOINTS)})"
        if (a < 0).any():
            return f"{name} must be non-negative"
    if tau is not None:
        try:
            a = np.asarray(tau, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return "tau must be one row of 17 numbers or one per row"
        a = a[None] if a.ndim == 1 else a
        if a.ndim != 2 or a.shape[1] != 17 or len(a) not in (1, len(rows)) or not np.all(np.isfinite(a)):
            return "tau must be one row of 17 finite numbers or one per row"
    return None


def check_plan(rows, k0, pose_row, lo, hi, speed) -> str | None:
    """A low-level plan against the body's limits: 1..MAX_ROWS rows of 17 finite targets (ROW_JOINTS), each inside
    the joints' ranges and within their speed limits from the row before (the first from the pose's targets, which
    hold until the first row; bodies/servo.py check_row); k0 an integer 0..MAX_K0. None or the reason."""
    if isinstance(k0, bool) or not isinstance(k0, (int, np.integer)) or not 0 <= int(k0) <= MAX_K0:
        return f"k0 must be an integer 0..{MAX_K0}"
    try:
        Q = np.asarray(rows, dtype=float)
    except (TypeError, ValueError, OverflowError):                 # OverflowError: an integer too large for a float
        return "rows must be a list of rows of 17 numbers"
    if Q.ndim != 2 or Q.shape[1] != 17:
        return f"rows must be a list of rows of 17 numbers ({', '.join(ROW_JOINTS)})"
    if not 1 <= Q.shape[0] <= MAX_ROWS:
        return f"a plan has 1..{MAX_ROWS} rows"
    prev = np.asarray(pose_row, float)
    for i, u in enumerate(Q):
        why = SV.check_row(u, prev, None, lo, hi, speed, None, ROW_DT)
        if why:
            return f"row {i}: {why} (joints {', '.join(ROW_JOINTS)})"
        prev = u
    return None


# ------------------------------------------------------------------------------------------------------- one delivery
_SHARED: list = []


def shared() -> "Delivery":
    """The process's one Delivery (the plugin, the skill and the action layers share it; the model compiles once)."""
    if not _SHARED:
        _SHARED.append(Delivery())
    return _SHARED[0]


class Delivery:
    """The delivery's MuJoCo world, built once (the model compiles in about a second): run() starts every delivery
    from the stored settled state."""

    def __init__(self, pose_file=POSE_FILE, pose: dict | None = None):
        if pose is None:                                       # a practice tree: from the seat's toolkit (seat_pose)
            pose = load_pose(pose_file) if Path(pose_file).is_file() else seat_pose()
        self.pose = pose
        S = pose.get("settled")
        if not S or ("start_qpos" not in S and S.get("key") != pose_key(pose)):
            raise RuntimeError(f"{Path(pose_file).name}: the settled block is missing or stale "
                               "(run: python3 delivery.py pose)")
        self.m = m = mujoco.MjModel.from_xml_string(model_xml(pose))
        self.A = A = Addr(m)
        m.eq_data[A.eq][0:3] = 0.0
        m.eq_data[A.eq][3:10] = S["relpose"]
        self.d = d = mujoco.MjData(m)
        joints = pose["pose"]["joints"]
        self.pose_row = upper_targets(joints)
        self.robot = Drive(m, A, [joints[n] for n in LEGS], S["leg_tau_ff_nm"])
        self.log_ix = log_index(self.robot, A)    # the logged joints in the joint sensors' reading
        self.fric = IceFriction(m, A)
        self.push_bodies = np.array([b for b in range(m.nbody) if m.body_rootid[b] in (A.pelvis, A.stone)])
        self.push_mass = m.body_mass[self.push_bodies].copy()      # the push: m_body x a on each of these
        self.push_fric = np.isin(self.push_bodies, self.fric.bodies)  # those that IceFriction writes every step
        T = S["turn"]
        self.psi = np.array(T["psi"])
        self.dpsi = float(self.psi[1] - self.psi[0])
        self.turn = np.array(T["right_arm"])
        self.lift = np.array(T["lift"])
        self.side = np.array(T["side"]) if "side" in T else None   # the skill's (skill.py): not in seat_pose
        mr, ms = float(m.body_subtreemass[A.pelvis]), float(m.body_subtreemass[A.stone])
        self.decel = float(-m.opt.gravity[2]) * (MU_FOOT * mr + MU_STONE * ms) / (mr + ms)   # m/s^2: robot and stone
        # held together (every robot slider has MU_FOOT's friction, the stone carries its weight): 0.0907 m/s^2
        mujoco.mj_resetData(m, d)                              # the start state: the settled pose
        if "start_qpos" in S:
            d.qpos[:] = S["start_qpos"]
        else:
            A.set_joint_qpos(d, S["start"])
        self.r0 = float(d.qpos[A.sq + 1])                      # m: the stone's centre from the hack point at the start
        d.eq_active[A.eq] = 1
        mujoco.mj_forward(m, d)
        self.q_start = d.qpos.copy()
        self._dg = mujoco.MjData(m)                            # gravity_tau's scratch state
        n = int(T_MAX / (LOG_STEPS * DT)) + 2
        self._log = (np.zeros(n), np.zeros((n, 29)), np.zeros((n, 29)), np.zeros((n, 4)), np.zeros((n, 3)))

    # -------------------------------------------------------------- the tables and the declared slide
    def arm_at(self, psi: float):
        """The right arm's targets (7) for the handle turned by psi (the turn table, linear between its rows), their
        derivative per radian of psi, and the table row and fraction."""
        x = (min(max(psi, self.psi[0]), self.psi[-1]) - self.psi[0]) / self.dpsi
        i = min(int(x), len(self.psi) - 2)
        f = x - i
        a, b = self.turn[i], self.turn[i + 1]
        return a + (b - a) * f, (b - a) / self.dpsi, i, f

    def side_at(self, i: int, f: float) -> np.ndarray:
        """The right arm's joints per metre of a sideways hand motion at table row i, fraction f."""
        return self.side[i] + (self.side[i + 1] - self.side[i]) * f

    def time_to_line(self, s: float, v: float) -> float:
        """The time (s) to slide s metres from speed v (m/s) at the slide's deceleration (inf: it stops short)."""
        a, q = self.decel, v * v - 2.0 * self.decel * s
        return math.inf if q < 0.0 or v <= 0.0 else (v - math.sqrt(q)) / a

    def path_m(self, angle: float, y: float) -> float:
        """The stone's slide (m) from its start until its centre reaches y along the delivery angle (deg): it starts
        r0 from the hack point on the ray of the angle (start_x moves it along the hack, not along the ray)."""
        return y / math.cos(math.radians(angle)) - self.r0

    def pushed(self, accel) -> tuple[float, float, float]:
        """The declared push: (its end s, the path m, the speed m/s there) of robot and stone from rest, each push row
        accelerating them for 20 ms at its acceleration less decel (they do not slide back: the speed stays >= 0)."""
        v = s = 0.0
        for a in accel:
            net = float(a) - self.decel
            dt = ROW_DT if net >= 0.0 else min(ROW_DT, v / -net)
            s += v * dt + 0.5 * net * dt * dt
            v = max(v + net * dt, 0.0)
        return len(accel) * ROW_DT, s, v

    def time_to_y(self, accel, angle: float, y: float) -> float:
        """When the stone's centre reaches y by the declared slide (robot and stone pushed by the push rows along the
        angle, then slowing at decel); inf if it stops short."""
        s_y, v, s = self.path_m(angle, y), 0.0, 0.0
        for i, a in enumerate(accel):                          # within the push
            net = float(a) - self.decel
            dt = ROW_DT if net >= 0.0 else min(ROW_DT, v / -net)
            ds = v * dt + 0.5 * net * dt * dt
            if s + ds >= s_y:
                r = s_y - s                                    # v tau + net tau^2 / 2 = r
                tau = r / v if abs(net) < 1e-12 else (-v + math.sqrt(max(v * v + 2.0 * net * r, 0.0))) / net
                return i * ROW_DT + tau
            s, v = s + ds, max(v + net * dt, 0.0)
        return len(accel) * ROW_DT + self.time_to_line(s_y - s, v)

    def planned_release_s(self, accel, angle: float) -> float:
        """The platform skill's release: when the stone's centre reaches Y_RELEASE by the declared slide."""
        return self.time_to_y(accel, angle, Y_RELEASE)

    def hog_s(self, accel, angle: float) -> float:
        """When the stone's front edge reaches the near hog line by the declared slide (a release at or after it is a
        hog-line fault, give or take the slide's model error and the execution scatter); inf if it stops short."""
        return self.time_to_y(accel, angle, HOG_Y - STONE_R)

    def cut_s(self, accel, angle: float, release_s: float) -> float:
        """The end of the player's sensors for a COMMANDED push, angle and release (never the actual push, E7): the
        release, or earlier when the stone's front edge is CUT_M short of the near hog line by the declared slide, or
        when the slide stops if it stops before that, at most T_MAX."""
        t = self.time_to_y(accel, angle, HOG_Y - STONE_R - CUT_M)
        if not math.isfinite(t):
            t_p, _, v = self.pushed(accel)
            t = t_p + v / self.decel
        return min(float(release_s), t, T_MAX)

    def gravity_tau(self, rows) -> list:
        """Per row, the 17 upper-body joints' gravity torques (N m, MuJoCo qfrc_bias at rest) with the robot in the
        settled start and its upper body at the row: the feed-forward that the body's hold gives and a plan's joints
        do not get (rounded to 6 decimals). The skill sends it as its plan's tau."""
        m, d, A = self.m, self._dg, self.A
        out = []
        for r in rows:
            d.qpos[:] = self.q_start
            d.qpos[A.row_q] = r
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            out.append([round(float(v), 6) for v in d.qfrc_bias[A.row_v]])
        return out

    def spec(self) -> dict:
        """What a player needs to know of the delivery: the push and plan interfaces, the sensors, the declared
        slide."""
        rob, ix = self.robot, self.robot.up_ix
        r = lambda a: [round(float(v), 6) for v in a]                                            # noqa: E731
        return {"row_joints": list(ROW_JOINTS), "row_dt_s": ROW_DT, "max_rows": MAX_ROWS, "max_k0": MAX_K0,
                "pose_targets": r(self.pose_row), "lo": r(self.A.lo), "hi": r(self.A.hi),
                "speed_rad_s": r(rob.row_speed), "effort_nm": r(rob.tau_max[ix]),
                "kp_default": r(rob.open_kp[ix]), "kd_default": r(rob.open_kd[ix]),
                "kp_stability_bound": r(rob.kp_max[ix]),
                "pd_law": "tau = kp (q_target - q) + kd (qd_target - qd) + tau_ff at 1 kHz, the targets held over each "
                          "10 ms (half way to the row, then the row), qd_target = the rows' slope (0 after the last "
                          "row); no gravity compensation on the plan's joints (send it as tau); tau saturated at "
                          "effort_nm; through the motors' torque-speed curves",
                "log_joints": list(LOG_JOINTS), "log_dt_s": LOG_STEPS * DT, "hog_line_y_m": HOG_Y,
                "stone_radius_m": STONE_R, "release_max_s": T_MAX, "after_s": AFTER_S,
                "push_row_dt_s": ROW_DT, "push_rows_max": PUSH_ROWS, "push_accel_max_m_s2": ACCEL_MAX,
                "push_off_max_m_s": PUSH_OFF_MAX, "angle_max_deg": ANGLE_MAX_DEG,
                "start_x_max_m": START_X_MAX, "slide_decel_m_s2": round(self.decel, 6),
                "stone_start_m": round(self.r0, 6), "sensors_cut_m": CUT_M}

    def check_plan(self, rows, k0=0, kp=None, kd=None, tau=None) -> str | None:
        rob = self.robot
        return (check_plan(rows, k0, self.pose_row, self.A.lo, self.A.hi, rob.row_speed)
                or check_gains(rows, kp, kd, tau))

    # -------------------------------------------------------------- the delivery
    def deliver(self, cmd: dict, scatter=(0.0, 0.0), *, after_s: float = AFTER_S, sensor_key=None,
                frames_every: float | None = None) -> dict:
        """The low level's deliver command {accel, angle, release_s, start_x (optional, 0), plan (optional): {k0,
        rows, kp, kd, tau (optional)}} after the execution scatter (dv, da): run() with the push rows scaled so that
        their speed is push_speed(accel) + dv (at least 0) and angle + da, released at the command's release_s, the
        sensor log ending at cut_s of the COMMANDED push, angle and release; with sensor_key (a match's throw) the
        joint sensors draw the throw's stream and the IMU gets SENSOR_NOISE. frames_every: run()'s (the replay videos
        only)."""
        dv, da = scatter
        accel = [float(a) for a in cmd["accel"]]
        v = push_speed(accel)
        f = max(v + dv, 0.0) / v if v > 0.0 else 1.0
        plan = cmd.get("plan") or {}
        return self.run([a * f for a in accel], float(cmd["angle"]) + da, rows=plan.get("rows"), k0=plan.get("k0", 0),
                        kp=plan.get("kp"), kd=plan.get("kd"), tau=plan.get("tau"),
                        start_x=cmd.get("start_x", 0.0), release_s=cmd["release_s"],
                        log_s=self.cut_s(accel, cmd["angle"], cmd["release_s"]),
                        after_s=after_s, sensor_key=sensor_key, frames_every=frames_every)

    def run(self, accel, angle: float, rows=None, k0: int = 0, start_x: float = 0.0, *, kp=None, kd=None, tau=None,
            release_s: float, log_s: float = math.inf, after_s: float = AFTER_S, sensor_key=None,
            frames_every: float | None = None) -> dict:
        """One delivery: the push rows accel (m/s^2, one per 20 ms from t = 0: robot and stone, at rest, pushed alike
        along the delivery angle, deg from +y, + = right), robot and stone turned about the hack point by the angle
        and then moved start_x (m, + = right, |start_x| <= START_X_MAX) along the hack. release_s: the hand lets go
        at the first step at or after it (s from the push's start, 0..T_MAX). rows=None: the pose's targets held
        (the body's hold; no handle turn: no spin). rows given: the upper-body targets (ROW_JOINTS) of one row per
        20 ms from row step k0 (row i over [(k0 + i) ROW_DT, (k0 + i + 1) ROW_DT]: half way from the row before, the
        first from the pose's, then the row, 10 ms each, the rows' slope the velocity target), with the plan's gains
        kp, kd (one number or 17; None: the platform's) and feed-forward torques tau (one row of 17 or one per row;
        None: 0); before k0 the body holds the pose's targets, after the last row the last row holds (velocity target
        0, its tau kept). The plan goes on after the release (nothing of the arm is the platform's). log_s: the
        sensor log and the self-collision record given with it end there (s from the push's start; the player's:
        cut_s of the COMMANDED push and angle). after_s: the robot after the release (calibration: 0). Raises
        ValueError on a bad request. Returns dict(x, y, vx, vy, w, fault, fell, omega, spin, speed, direction_deg, t_release, released,
        fell_t, touched_stone, touched_t, log, log_self_collisions, self_collisions, diag): the stone's state at the
        release for the ice model (x, y, vx, vy; not released: where it was, at rest) and its spin by the spin rule
        (w = sign(omega) pi/2 rad/s if |omega| >= SPIN_OMEGA, else 0; spin 'ccw' / 'cw' / None); fault None or the
        reason the stone leaves play (FAULT_FALL: the robot fell before the release, FAULT_HOG: the stone's front edge
        reached the near hog line before it, FAULT_NO_RELEASE: the stone stopped before it, FAULT_FAST: it left the hand faster than RELEASE_SPEED_MAX, FAULT_TOUCH: the robot
        touched the moving stone after it); fell: a fall at any time; the times from the push-off; log every 20 ms up to log_s, log_self_collisions the rig's record
        (bodies/selfcollision.py) at log_s, self_collisions at the end (the only non-scalar fields: these and
        diag). frames_every (s; the replay videos only, None in a match): also "frames", the robot's qpos (its free
        joint and its joints, Addr.robot_q) and the stone's (its free joint) every frames_every s of simulated time
        from the start to the end of the run, [{t, robot, stone}]; recorded, never fed back (every other field is
        the same with or without it; None: no "frames" key)."""
        angle, start_x, release_s, log_s = (float(v) for v in (angle, start_x, release_s, log_s))
        why = check_push(accel, ACCEL_LIMIT, PUSH_OFF_LIMIT)
        if why:
            raise ValueError(why)
        accel = np.asarray(accel, float)
        if not (math.isfinite(angle) and abs(angle) <= ANGLE_LIMIT_DEG):
            raise ValueError(f"angle must be within +-{ANGLE_LIMIT_DEG} deg")
        if not (math.isfinite(start_x) and abs(start_x) <= START_X_MAX):
            raise ValueError(f"start_x must be within +-{START_X_MAX} m")
        if not (math.isfinite(release_s) and 0.0 <= release_s <= T_MAX):
            raise ValueError(f"release_s must be 0..{T_MAX} s")
        if math.isnan(log_s):
            raise ValueError("log_s must be a time (s) or inf")
        if frames_every is not None and not (math.isfinite(frames_every) and frames_every > 0.0):
            raise ValueError("frames_every must be a time (s) > 0")
        plan = None
        if rows is not None:
            why = self.check_plan(rows, k0, kp, kd, tau)
            if why:
                raise ValueError(why)
            Q = np.asarray(rows, float)
            T = np.zeros((len(Q), 17)) if tau is None else np.broadcast_to(np.asarray(tau, float), (len(Q), 17))
            plan = dict(Q=np.vstack([self.pose_row, Q]), tau=T, k0=int(k0),     # Q[0]: the targets before k0
                        kp=None if kp is None else np.asarray(kp, float), kd=None if kd is None else np.asarray(kd, float))
        elif kp is not None or kd is not None or tau is not None:
            raise ValueError("kp, kd and tau go with the plan's rows")
        m, d, A = self.m, self.d, self.A
        try:
            return self._run(m, d, A, self.robot, self.fric, accel, angle, plan, start_x,
                             math.ceil(round(release_s / DT, 6)), log_s, after_s, sensor_key, frames_every)
        finally:
            m.geom_conaffinity[A.handle_geoms] = HELD_AFF     # the model as built (the release changes these)

    def _run(self, m, d, A, rob, fric, accel, angle, plan, start_x, k_rel, log_s, after_s, sensor_key=None,
             frames_every=None):
        # the start: the settled state turned about the origin by the delivery angle, moved start_x along the hack,
        # at rest; then the push rows
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.q_start
        th = -math.radians(angle)                         # + angle = towards +x = a turn about -z
        Rz, qz = rotz(th), np.array([math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)])
        for a in (A.fq, A.sq):
            d.qpos[a:a + 3] = Rz @ d.qpos[a:a + 3]
            d.qpos[a] += start_x
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, qz, d.qpos[a + 3:a + 7].copy())
            d.qpos[a + 3:a + 7] = q
        q_frame = np.array([qz[0], 0.0, 0.0, -qz[3]])     # the world into the delivery frame (the start turned back)
        d.eq_active[A.eq] = 1
        a = math.radians(angle)
        push_f = self.push_mass[:, None] * np.array([math.sin(a), math.cos(a), 0.0])   # N per m/s^2 of the push
        pb = self.push_bodies
        k_push = len(accel) * ROW_STEPS                    # the push's steps
        mujoco.mj_forward(m, d)
        rob.lock(d, self.pose_row, sensor_key)
        if plan is not None:
            Q, T, k0, kp, kd = plan["Q"], plan["tau"], plan["k0"], plan["kp"], plan["kd"]
        z0 = float(d.xpos[A.pelvis][2])
        R0 = d.xmat[A.torso].reshape(3, 3)
        roll0, pitch0 = math.asin(R0[2, 1]), math.asin(-R0[2, 0])
        lt, lq, lqd, lquat, lgyro = self._log
        nlog = 0
        sc_log = None
        sq, sv = A.sq, A.sv
        is_robot, is_stone, bad_ice, ice = A.is_robot, A.is_stone, A.is_bad_on_ice, A.ice
        released = False
        t_rel = fell_t = touched_t = None
        rel = {}
        drop_max = tilt_max = 0.0
        k = 0
        k_end = None
        fault = None
        frames = None if frames_every is None else []          # the replay videos' frames (recorded only)
        fe = None if frames_every is None else max(1, int(round(frames_every / DT)))
        frame = lambda: {"t": round(k * DT, 3), "robot": d.qpos[A.robot_q].tolist(),           # noqa: E731
                         "stone": d.qpos[sq:sq + 7].tolist()}
        while True:
            t = k * DT
            if fe is not None and k % fe == 0:
                frames.append(frame())
            if t > log_s and sc_log is None:
                sc_log = rob.rig.self_collisions()        # the record the player gets: up to log_s
            if k % LOG_STEPS == 0 and t <= log_s:
                lt[nlog] = t
                q_m, qd_m = rob.measured(d)           # the joint sensors' reading (the PD's; bodies/sensing.py)
                lq[nlog] = q_m[self.log_ix]
                lqd[nlog] = qd_m[self.log_ix]
                mujoco.mju_mulQuat(lquat[nlog], q_frame, d.qpos[A.fq + 3:A.fq + 7])   # the IMU: yaw from the start
                lgyro[nlog] = d.qvel[A.fv + 3:A.fv + 6]   # the free joint's angular velocity: in the pelvis frame
                nlog += 1
            if k_end is not None and k >= k_end:
                break
            ys, vys = d.qpos[sq + 1], d.qvel[sv + 1]
            if not released and k >= k_rel:               # the release (kit/grip.release: the stone keeps its velocity)
                grip.release(m, d, A.eq)
                m.geom_conaffinity[A.handle_geoms] = FREE_AFF     # from now on the hand's link hits the handle too
                released, t_rel = True, t
                wz = float((d.xmat[A.stone].reshape(3, 3) @ d.qvel[sv + 3:sv + 6])[2])
                rel = dict(x=float(d.qpos[sq]), y=float(ys), vx=float(d.qvel[sv]), vy=float(vys), omega=wz,
                           t_release=t)
                k_end = k + int(round(after_s / DT))
                if k_end == k:
                    break
            if not released and ys >= HOG_Y - STONE_R:
                fault = FAULT_HOG                         # still held at the near hog line (R5(e))
                break
            if not released and k >= k_push and (vys < STOPPED or t >= T_MAX):
                fault = FAULT_NO_RELEASE                  # the stone stopped before the release
                break
            if plan is not None and k % ROW_STEPS == 0:   # the upper body: the plan's row due (Drive.row)
                i = k // ROW_STEPS - k0                   # row i moves from Q[i] (the row before) to Q[i + 1]
                if 0 <= i < len(T):
                    rob.row(d, Q[i], Q[i + 1], T[i], kp, kd)
                elif i == len(T):
                    rob.hold_row(d, Q[-1], T[-1], kp, kd)
            rob.physics_step(d, k)
            fric.apply(d)
            if k <= k_push:                               # the push: m_body x a on every body of robot and stone
                xf = d.xfrc_applied
                f = push_f * accel[k // ROW_STEPS] if k < k_push else 0.0 * push_f
                xf[pb, :3] = np.where(self.push_fric[:, None], xf[pb, :3], 0.0) + f
            mujoco.mj_step(m, d)
            k += 1
            n = d.ncon
            if released and touched_t is None and n:      # a robot touch of the moving stone
                g = d.contact.geom[:n]
                if np.any((is_robot[g[:, 0]] & is_stone[g[:, 1]]) | (is_robot[g[:, 1]] & is_stone[g[:, 0]])):
                    touched_t = k * DT
            if k % CHECK_STEPS == 0 and fell_t is None:   # a fall
                drop = z0 - d.xpos[A.pelvis][2]
                R = d.xmat[A.torso].reshape(3, 3)
                tilt = max(abs(math.degrees(math.asin(R[2, 1]) - roll0)),       # roll, pitch: yaw-independent
                           abs(math.degrees(math.asin(-R[2, 0]) - pitch0)))
                drop_max, tilt_max = max(drop_max, drop), max(tilt_max, tilt)
                on_ice = False
                if n:
                    g = d.contact.geom[:n]
                    on_ice = bool(np.any(((g[:, 0] == ice) & bad_ice[g[:, 1]]) | ((g[:, 1] == ice) & bad_ice[g[:, 0]])))
                if drop > DROP_M or tilt > TILT_DEG or on_ice:
                    fell_t = k * DT
                    if not released:
                        fault = FAULT_FALL                # a delivery fault: the stone is removed from play
                        break
        if frames is not None and frames[-1]["t"] != round(k * DT, 3):
            frames.append(frame())                       # the run's last state
        if not released:
            rel = dict(x=float(d.qpos[sq]), y=float(d.qpos[sq + 1]), vx=0.0, vy=0.0, omega=0.0, t_release=None)
        elif touched_t is not None:
            fault = FAULT_TOUCH                           # the moving stone touched: it is removed from play
        if released and fault is None and math.hypot(rel["vx"], rel["vy"]) > RELEASE_SPEED_MAX:
            fault = FAULT_FAST                            # faster than any human release: removed from play
        sc = rob.rig.self_collisions()
        sp = math.hypot(rel["vx"], rel["vy"])
        om = rel["omega"]
        spun = released and abs(om) >= SPIN_OMEGA
        if sensor_key is not None and nlog:        # a match's throw: the IMU's noise, its own stream (E7)
            rng = np.random.default_rng([*map(int, sensor_key), 0x5E45])
            lgyro = np.asarray(lgyro, dtype=float)[:nlog] + rng.normal(0.0, SENSOR_NOISE["pelvis_gyro"], (nlog, 3))
            lquat = np.asarray(lquat, dtype=float)[:nlog] + rng.normal(0.0, SENSOR_NOISE["pelvis_quat"], (nlog, 4))
            lquat /= np.linalg.norm(lquat, axis=1, keepdims=True)
        r4 = lambda row: [round(float(x), SENSOR_DIGITS) for x in row]                       # noqa: E731
        log = [{"t": round(float(lt[i]), 3), "joints": r4(lq[i]), "joint_speeds": r4(lqd[i]),
                "pelvis_quat": r4(lquat[i]), "pelvis_gyro": r4(lgyro[i])}
               for i in range(nlog)]
        return {**rel, "w": math.copysign(math.pi / 2, om) if spun else 0.0,
                "spin": ("ccw" if om > 0 else "cw") if spun else None,
                "speed": sp, "direction_deg": math.degrees(math.atan2(rel["vx"], rel["vy"])) if released else None,
                "released": released, "fault": fault, "fell": fell_t is not None, "fell_t": fell_t,
                "touched_stone": touched_t is not None, "touched_t": touched_t, "log": log,
                "log_self_collisions": sc if sc_log is None else sc_log, "self_collisions": sc,
                "diag": {"pelvis_drop_max_m": float(drop_max), "tilt_max_deg": float(tilt_max), "steps": k,
                         "sim_s": k * DT},
                **({} if frames is None else {"frames": frames})}


# ---------------------------------------------------------------------------------------------------------- CLI
def _cmd_pose(a) -> None:
    pose = load_pose(a.file)
    pose["settled"] = settle(pose)
    Path(a.file).write_text(json.dumps(pose, indent=1) + "\n")
    S = pose["settled"]
    print("settled:", S["support_n"], "legs ff", [round(v, 2) for v in S["leg_tau_ff_nm"]])
    print("turn table, worst error over the turn:", S["turn"]["worst_error_used"], "handle z", S["turn"]["handle_z_m"])
    print("then: python3 skill.py calibrate (the skill's side gains and tables are made from this block)")


def _cmd_run(a) -> None:
    t0 = time.perf_counter()
    D = Delivery(a.file)
    t1 = time.perf_counter()
    P = push_rows(a.push_off)
    r = D.run(P, a.angle, release_s=D.planned_release_s(P, a.angle))
    t2 = time.perf_counter()
    for k in ("log", "log_self_collisions"):
        r.pop(k)
    print(json.dumps(r, indent=1, default=float))
    print(f"build {t1 - t0:.2f} s, delivery {t2 - t1:.2f} s ({r['diag']['steps']} steps)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", default=str(POSE_FILE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pose", help="regenerate the settled block of slide_pose.json")
    r = sub.add_parser("run", help="one delivery, the pose held, released at the platform's release line (a throw "
                                   "with its turn: python3 skill.py)")
    r.add_argument("--push-off", type=float, default=3.0, help="the push's speed (m/s), at ACCEL_MAX")
    r.add_argument("--angle", type=float, default=0.0)
    a = ap.parse_args(argv)
    {"pose": _cmd_pose, "run": _cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
