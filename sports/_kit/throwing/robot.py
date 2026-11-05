"""The thrower: the robot library's Unitree G1 (bodies/unitree_g1, no hand mounted) holding an implement in its right
hand, as the throwing code needs it: its 29 joints in the arbiter's order (bodies/control/arbiter.py: legs, waist,
arms), their ranges (the model) and limits (body.toml), its stand (the walking policy's default legs, the body's rest
waist and arms; a hold may stand with its own throwing arm, ARMS), the hand and where each implement sits in it.

The model, the servo and the limits are the library's: world.py mounts the body (BODY.mount) and drives it through
the arbiter; nothing here changes them.
"""
from __future__ import annotations

import functools
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np

from bodies import load_body
from bodies.control.arbiter import layout
from bodies.unitree_g1.body import short  # noqa: F401  ('left_hip_pitch_joint' -> 'hip_pitch')

BODY = load_body("unitree_g1")
JOINTS, GROUPS, _ = layout(BODY)
HAND = "right_wrist_yaw_link"                     # the throwing hand
FALL_Z = 0.45                                     # m: a pelvis lower than this has fallen
# the hold of each implement at the right palm (the frame of right_wrist_yaw_link: x along the hand, the palm facing
# +y (its normal; the rubber hand is 4.6 cm thick along y), the thumb's side +z (the hand 10.7 cm wide along z)).
# javelin: across the palm, the tip along the palm's normal; javelin_fist (opt-in): in a fist, the shaft across the
# palm's width on its face, the tip out at the thumb (2026-10-22: of the holds compared, the farthest valid one with the
# throw along the axis, style.Aligned)
HOLDS = {"disc": ((0.10, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
         "javelin": ((0.10, 0.0, 0.0), (0.70711, 0.0, 0.0, 0.70711)),
         "javelin_fist": ((0.10, 0.02, 0.0), (0.70711, 0.0, -0.70711, 0.0)),
         "ball": ((0.10, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
         "hammer": ((0.10, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))}
# the throwing arm's stand for a hold whose implement does not fit the body's rest arm (its 7 joints, shoulder to
# wrist); the other holds stand with the rest arm. javelin_fist: the javelin 4 cm clear of the robot and 0.2 m off the
# ground, its tip ahead
ARMS = {"javelin_fist": (0.171, -0.224, -0.028, 1.237, -0.003, -0.017, -0.011)}
CHIN = ("torso_link", (0.071, 0.0, 0.39))         # under the head, on the front of the torso's collision shell (2026-10-11)
SHOULDERS = ("left_shoulder_pitch_link", "right_shoulder_pitch_link")


@dataclass(frozen=True)
class Joint:
    name: str
    lo: float
    hi: float
    speed: float                      # rad/s (body.toml [limits])
    torque: float                     # N m, the URDF effort (the motor curve: bodies/servo.py)


@dataclass(frozen=True)
class Thrower:
    joints: tuple[Joint, ...]
    home: tuple                       # the stand: the policy's default legs, the rest waist and arms
    hand: str
    grip_pos: tuple
    grip_quat: tuple
    name: str = "unitree_g1"


@functools.lru_cache(maxsize=1)
def joints() -> tuple[Joint, ...]:
    """The 29 joints in the arbiter's order: ranges from the compiled model, limits from body.toml."""
    root = ET.fromstring(BODY.robot_only_xml(hand=None, fixed_base=False))
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    L = BODY.decl["limits"]
    out = []
    for name in JOINTS:
        lo, hi = (float(x) for x in m.jnt_range[m.joint(name).id])
        group, i = _limit_slot(name)
        out.append(Joint(name, lo, hi, float(L[group]["speed_rad_s"][i]), float(L[group]["torque_nm"][i])))
    return tuple(out)


def _limit_slot(name: str) -> tuple[str, int]:
    """(body.toml [limits] group, index) of a joint."""
    k = JOINTS.index(name)
    if k in GROUPS["legs"]:
        return "leg", k % 6
    if k in GROUPS["waist"]:
        return "waist", k - GROUPS["waist"][0]
    return "arm", (k - GROUPS["arms"][0]) % 7


def motor(name: str) -> dict:
    """A joint's motor curve (body.toml [motors]): peak torque y1 (along the motion; y2 braking) up to x1 rad/s, then
    falling to 0 at x2."""
    M = BODY.decl["motors"]
    c = M[M["assign"][short(name)]]
    return {"x1_rad_s": c["X1"], "x2_rad_s": c["X2"], "y1_nm": c["Y1"], "y2_nm": c["Y2"]}


def rounded(v, digits: int = 4) -> list[float]:
    return [round(float(x), digits) for x in np.ravel(v)]


def home() -> tuple:
    L, R = BODY.decl["legs"], BODY.decl["rest"]       # the body's stance (body.toml [legs]: no walker's data)
    pitch, yaw = R["waist"]
    return tuple(float(x) for x in (*L["stance"], yaw, 0.0, pitch, *R["other_arm"], *R["arm"]))


def thrower(hold: str) -> Thrower:
    """The G1 holding an implement in its right hand with the hold `hold` (HOLDS: disc | javelin | javelin_fist | ball
    | hammer), standing with its right arm at ARMS[hold] (else the body's rest arm: home())."""
    arm = ARMS.get(hold)
    stand = home() if arm is None else home()[:-7] + tuple(float(x) for x in arm)
    return Thrower(joints(), stand, HAND, *HOLDS[hold])


def stand() -> np.ndarray:
    return np.asarray(home(), float)
