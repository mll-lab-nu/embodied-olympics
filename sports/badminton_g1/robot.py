"""The robot of G1 badminton: the robot library's Unitree G1 (bodies/unitree_g1, g1-4) holding a badminton racket
(racket.xml: 0.675 m, 0.09 kg) on its right wrist (drawn in an adapter in place of the hand: scene.py), FALCON walking
the legs, every joint through the library's arbiter (bodies/control/arbiter.py) and servo (Unitree's motor torque-speed
curves, URDF limits), self-collision on (the library's pairs; the racket is the right arm's tool: tool x body, tool x
own arm). From beach volleyball's robot.py: one robot per model, the racket instead of palms.

spec(): what plan.Body needs (the arms' chains from torso_link to the tool: the racket's head centre and face normal
on the right arm, the palm on the left), the joints' speeds, the walking table, keep-out boxes.
"""
from __future__ import annotations

import copy
import math
import os
import threading
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from bodies import load_body
from bodies.control.arbiter import layout
from bodies.unitree_g1.body import STAND_Z  # noqa: F401

# this sport's robot physics step (sport.toml [timing] physics_dt_s; the robot library's default stays as it is): the
# library's G1 is shared by every sport in a process, so the sport steps a copy of it at its own physics step
PHYSICS_DT = float(tomllib.loads((Path(__file__).resolve().parent / "sport.toml").read_text())["timing"]["physics_dt_s"])
B = copy.copy(load_body("unitree_g1"))
B.substeps = int(round(B.dt / PHYSICS_DT))         # robot physics substeps per 10 ms control step (2 ms: 5)
assert abs(B.substeps * PHYSICS_DT - B.dt) < 1e-12, "sport.toml physics_dt_s must divide the control step"
HAND = "badminton"
# the racket is this sport's tool, registered with the robot at import (the library's bodies/hands stays as it is: its
# directory is hashed into other sports' toolkits): an absolute file path (body.py joins it onto bodies/hands)
B.hands.setdefault(HAND, {"file": str(Path(__file__).resolve().parent / "racket.xml"), "status": "ready",
                          "sports": ["badminton_g1"], "contact": [], "site": "center",
                          "note": "a badminton racket in a handshake grip (BWF Law 3: 0.675 m, 0.09 kg, head 0.23 x "
                                  "0.20 m, head centre 0.54 m beyond the mount); face normal = the site's x"})
SITE = "hand_center"                               # the racket head's centre (the tool site); its x = the face normal
FALL_Z = 0.45
UP_Z, UP_TILT = 0.60, 0.6                          # up on its feet (match.py: a joint-layer robot is placed for a point
                                                   # only when up): the pelvis >= 0.60 m (0.79 standing; a crouch to
                                                   # 0.6 is still up), the trunk within 0.6 rad (34 deg) of vertical
D435_PITCH = 0.8307767239493009                    # rad: the real G1's head camera (Intel RealSense D435i) is pitched DOWN
                                                   # 47.6 deg (Unitree g1_29dof.urdf d435_joint rpy "0 0.8308 0", on the
                                                   # torso at (0.058, 0.018, 0.420)); 10-21..10-27 this sport tilted it UP
                                                   # 23 deg (-0.4), which no real G1 has
REMOUNT_PITCH = -0.4                               # rad: this sport's camera re-mount, tilted UP 23 deg (sport.toml D12,
                                                   # decided 10-28): with the factory mount a G1 has a shuttle in flight
                                                   # in view in 2 % of the frames, re-mounted 53 % (diag/eyediag.py)
HEAD_PITCH = float(os.environ.get("BMG1_HEAD_PITCH", REMOUNT_PITCH))   # diagnostics may override (never official)
CAM_FOVY = float(os.environ.get("BMG1_FOVY", "58"))                  # deg: the D435i depth stream's vertical field of
                                                   # view (87 x 58 deg); diagnostics may override (never official)
JOINTS = layout(B)[0]                              # legs (left, right), waist, left arm, right arm
READY = (0.2, -0.2, 0.0, -0.9, 0.0, 0.0, 0.0)     # the right arm's ready posture: the racket up in front-right
                                                   # cameras' view (the pilot's READY=overhead)
ARM_REST = list(B.decl["rest"]["other_arm"]) + list(READY)
PALM_LEFT = (0.106, -0.010, 0.008)                 # beach volleyball's left palm centre (wrist_yaw_link frame)
# FALCON's walking table (beach volleyball sport.toml [walking.falcon], measured there on the same body)
WALKING = dict(vx_max_m_s=0.8, vy_max_m_s=float(os.environ.get("BMG1_WALK_VY", "0.5")), wz_max_rad_s=1.0,
               accel_m_s2=float(os.environ.get("BMG1_WALK_ACCEL", "2.0")), stand_trunk_m=0.78, vy_gain=0.76,
               min_speed_m_s=0.2, min_turn_rad_s=0.2, heading_gain_1_s=3.0)


# ---------------------------------------------------------------------------------------------- the joint layer's robot
def stance29(decl) -> list:
    """The stance of all 29 joints (legs, waist, left arm, right arm): body.toml [legs] stance (the vendor's deployment
    stance), the waist and the arms at 0. The same numbers as FALCON's default_angles (falcon.toml [walk.falcon],
    tests/test_badminton_g1.py checks it), read from the public body declaration: the walker's file is in no Engineer
    seat."""
    return [float(x) for x in decl["legs"]["stance"]] + [0.0] * 17


class NoWalker:
    """The Engineer track's G1 has no walking policy (Chi 10-30, "nothing given"): this stand-in takes the policy's
    place in the library's rig and arbiter (bodies/unitree_g1/body.py G1Rig, bodies/control/arbiter.py) without a
    network or weights: the stance the robot is placed in (stance29: the body's leg stance, body.toml [legs] stance,
    the waist and the arms at 0) and the legs' default gains (Unitree's deployment PD, body.toml [legs] kp / kd, as
    bodies/control/opencontrol.py gives the agent's legs). Only body.toml: an Engineer seat's practice sandbox holds no
    walker's file (falcon.toml, unitree_walk.toml: bodies/policies.toml). It never steps."""

    def __init__(self, decl, arm_actor=False):
        self.default_all = np.array(stance29(decl), float)
        self.default = self.default_all[:12].copy()
        self.kp = np.array(decl["legs"]["kp"], float)
        self.kd = np.array(decl["legs"]["kd"], float)
        self.arm_actor = False
        self.reset()

    def reset(self):
        self.action = np.zeros(0)
        self.history = np.zeros(0)
        self.heading = None
        self.targets = self.default.copy()

    def state(self):
        return np.zeros(0)

    def step(self, *a, **k):
        raise RuntimeError("the joint layer's robot has no walking policy")

    def wrist_torque(self, kp):
        return np.zeros(len(kp))


_RIG_LOCK = threading.Lock()


def rig(m, pre: str, rest, walker: str):
    """The library's G1 rig of this sport's robot. walker "falcon_legs": FALCON on the legs (the Athlete track, the
    platform's opponent, the practice partner); "none": no walking policy at all (the Engineer track: NoWalker in the
    policy's place; FALCON's module is never asked for its weights, so a seat without them builds this robot)."""
    if walker != "none":
        return B.rig(m, pre, hand=HAND, walker=walker, rest=rest)
    import importlib
    import sys
    import types
    name = "bodies.unitree_g1.falcon"
    with _RIG_LOCK:                                  # the rig builds FALCON's object by name: NoWalker for this one
        try:
            FM, stub = importlib.import_module(name), None
        except ImportError:                          # an Engineer seat's practice sandbox holds no policy code
            FM = stub = types.ModuleType(name)       # (Chi 10-30): a stand-in module for the rig's import
            sys.modules[name] = stub
        real, FM.Falcon = getattr(FM, "Falcon", None), NoWalker
        try:
            r = B.rig(m, pre, hand=HAND, walker="falcon_legs", rest=rest)
        finally:
            if stub is not None:
                sys.modules.pop(name, None)
            else:
                FM.Falcon = real
    r.walker = "none"
    return r


def mount(root: ET.Element, pre: str = "r0_", accent=None) -> dict:
    """The G1 with its racket into a scene (at the origin facing +x: the world places it)."""
    return B.mount(root, pre, (0.0, 0.0, 0.0), 0.0, hand=HAND, arm="right", accent=accent, head_pitch=HEAD_PITCH)


def robot_only_xml() -> str:
    root = ET.fromstring(B.robot_only_xml(hand=HAND, fixed_base=False, self_collision=True))
    ET.SubElement(root.find("worldbody"), "geom", name="floor", type="plane", size="10 10 0.1", contype="1",
                  conaffinity="5")
    return ET.tostring(root, encoding="unicode")


def tool_chain(m, d, pre: str = "") -> dict:
    """Each arm's kinematic chain from torso_link at zero angles (as beach volleyball's arm_chain) and its tool frame
    in the wrist_yaw_link's frame: the right arm's racket centre (rotation: its x = the face normal), the left palm."""
    out = {}
    for side in ("left", "right"):
        links = []
        for j in (JOINTS[15:22] if side == "left" else JOINTS[22:]):
            jid = m.joint(pre + j).id
            b = m.jnt_bodyid[jid]
            links.append({"joint": j, "pos": [float(x) for x in m.body_pos[b]],
                          "quat": [float(x) for x in m.body_quat[b]],
                          "axis": [float(x) for x in m.jnt_axis[jid]],
                          "range": [float(x) for x in m.jnt_range[jid]]})
        wl = m.body(pre + f"{side}_wrist_yaw_link").id
        if side == "right":
            s = m.site(pre + SITE).id
            Rw = d.xmat[wl].reshape(3, 3)
            pos = Rw.T @ (d.site_xpos[s] - d.xpos[wl])
            rot = Rw.T @ d.site_xmat[s].reshape(3, 3)
        else:
            pos, rot = np.array(PALM_LEFT), np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])   # x = the palm's y
        out[side] = {"links": links, "tool_pos": [float(x) for x in pos], "tool_rot": rot.tolist()}
    return out


KEEP_OUT = {"torso": ("torso_link",), "pelvis": ("pelvis",),
            "left_thigh": ("left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link"),
            "right_thigh": ("right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link")}


def stand() -> list:
    return stance29(B.decl)[:15] + ARM_REST


def keep_out(m, standing) -> dict:
    d = mujoco.MjData(m)
    d.qpos[[m.jnt_qposadr[m.joint(j).id] for j in JOINTS]] = standing
    mujoco.mj_kinematics(m, d)
    t = m.body("torso_link").id
    out = {}
    for part, links in KEEP_OUT.items():
        pts = []
        for g in range(m.ngeom):
            if m.geom_group[g] == 3 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and \
                    m.body(m.geom_bodyid[g]).name in links:
                a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
                w = d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T
                pts.append((w - d.xpos[t]) @ d.xmat[t].reshape(3, 3))
        p = np.vstack(pts)
        out[part] = [[float(lo), float(hi)] for lo, hi in zip(p.min(0), p.max(0))]
    return out


def spec() -> dict:
    m = mujoco.MjModel.from_xml_string(robot_only_xml())
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    L, standing = B.decl["limits"], stand()
    speed = [L["leg"]["speed_rad_s"][k % 6] for k in range(12)] + L["waist"]["speed_rad_s"] + \
        L["arm"]["speed_rad_s"] * 2
    joints = [{"name": j, "range": [float(x) for x in m.jnt_range[m.joint(j).id]], "speed_rad_s": s}
              for j, s in zip(JOINTS, speed)]
    return {"joints": joints, "stand": standing, "arm_chain": tool_chain(m, d), "keep_out": keep_out(m, standing),
            "walking": dict(WALKING)}
