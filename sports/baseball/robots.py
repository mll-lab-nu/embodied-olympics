"""The players for the simulator: the robot model (robot_model.py, what the seat gets) and the platform's knowledge of
it: the walking policy WALKER that walks the legs, the stances placed robots stand in (STANDS: calibrate.py stands),
the ready and set poses (READY, SET: poses.py), the falls' thresholds, the crouch's reach, the planner's arm model.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from robot_model import *  # noqa: F401,F403  (the model: slots, equipment, mount, the role models)
from robot_model import B, BATTER, PITCHER, OFFENCE, bat_body, dress, GRIP, PALM

WALKER = "agile"                             # the walking policy (rig walker=): AGILE drifts least standing (D6)
PELVIS_Z = 0.690                             # m: the pelvis standing on AGILE (it stands at 0.67-0.71 m)
FALL_Z, FALL_TILT = 0.25, math.radians(60)   # fallen: the pelvis below FALL_Z, the trunk tilted beyond FALL_TILT, or
                                             # a body part other than a foot on the ground (a crouch: pelvis ~0.35 m)

SCOOP_REACH = (0.40, 0.30)      # m: crouched, a ball on the ground the glove takes (forward, left of the pelvis: the
                                # crouch's glove on the ground just behind it; reached along forwards 0.2-0.45)
CROUCHED_Z = 0.5                # m: a fielder whose pelvis is below this is crouched


def walker_policy():
    """The walking policy WALKER as the library's rig makes it (bodies/unitree_g1 agile.py, falcon.py)."""
    if WALKER == "falcon":
        from bodies.unitree_g1.falcon import Falcon as Policy
    else:
        from bodies.unitree_g1.agile import Agile as Policy
    return Policy(B.decl)


STANCE = [float(x) for x in walker_policy().default]   # the walking policy's stance: the legs
READY = {   # the ready poses by role (the arbiter's 17 waist and arm joints; poses.py): the batter's load, a fielder's
    BATTER: (-0.9, 0.0, 0.0, -0.2786, 0.2545, -0.4462, -0.7655, -1.8572, 0.0609,
             0.7719, -0.5052, -0.2361, 0.3559, -0.2433, -0.0979, -0.5926, 0.108),
    PITCHER: (0.0, 0.0, 0.0, -0.4906, 0.2439, -0.4356, 0.2925, 1.167, 0.4604,
              1.5185, 0.1959, -0.2659, 0.0725, 0.1813, -0.01, -0.7062, 0.0424)}

SET = (0.0, 0.0, 0.0, -0.9512, 0.298, -0.5508, 0.7875, 0.9242, -1.1814, 1.6144, -1.0588, -0.322, 0.7039, 0.6775,
       -0.6013, -0.9969, -1.4435)   # the set position: the glove and the throwing palm together before the chest (a
#                                  pitcher's set, where every throw starts: a fielder's hand takes the ball from its
#                                  glove there, hands.TRANSFER_R; poses.py set_position)

STANDS = {  # the stances placed robots stand in (calibrate.py stands: the walking policy's after STANDING steps
    #         standing, a fielder's after FIELDER_STANDING at the set position): its legs' 12 joints, its pelvis's
    #         height and tilt (its quaternion without the yaw), and where standing moved it (x, y in its frame,
    #         heading)
    "batter": {"legs": [-0.2974, 0.0019, -0.0095, 0.6747, -0.362, -0.0178, -0.2928, -0.0613, -0.0926, 0.7066, -0.3964,
                        -0.0029], "z": 0.754, "tilt": [0.99994, 0.00728, -0.00766, 6e-05],
               "moved": [-0.0229, -0.0101, 0.05]},
    "pitcher": {"legs": [-0.3036, 0.0315, 0.038, 0.6577, -0.3657, -0.0101, -0.3036, -0.0283, -0.0364, 0.6572, -0.3654,
                         0.0085], "z": 0.7576, "tilt": [0.99997, -0.00014, 0.00714, 0.0],
                "moved": [-0.0166, -0.0006, -0.0002]},
    "fielder": {"legs": [-0.7097, 0.0387, -0.0231, 1.2604, -0.5846, -0.0434, -0.7098, -0.0368, 0.0235, 1.2614,
                         -0.5855, 0.0414], "z": 0.6672, "tilt": [0.99985, 0.00024, 0.01707, -0.0],
                "moved": [-0.071, -0.0008, 0.0007]}}


def stance(i: int) -> dict:
    """Robot i's placed stance (STANDS): an offence robot's (the batter's, a runner's) and the pitcher's shallow (held
    at the pitch: handing the legs back from deeper throws the robot up), a fielder's and the catcher's its ready
    crouch (on the walking policy: its glove reaches low)."""
    return STANDS["batter" if i in OFFENCE else "pitcher" if i == PITCHER else "fielder"]


def placed_pose(i: int) -> tuple:
    """Robot i's waist and arms as placed: the pitcher at the set position, the others at their role's ready pose."""
    return SET if i == PITCHER else READY[role(i)]


def arm_model_xml(r: int) -> str:
    """The planner's model of a robot of role r: the library's G1 with its pelvis fixed upright (no legs), dressed,
    the batter's bat rigid in its left hand (its weight on the arms; the right hand's connect left out)."""
    root = ET.fromstring(B.robot_only_xml(hand=None, fixed_base=True))
    dress(root, "", r)
    if r == BATTER:
        hand = next(b for b in root.iter("body") if b.get("name") == "left_wrist_yaw_link")
        hand.append(bat_body("", PALM, GRIP, free=False))
    pelvis = root.find("worldbody").find("body")
    pelvis.set("pos", f"0 0 {PELVIS_Z}")
    return ET.tostring(root, encoding="unicode")
