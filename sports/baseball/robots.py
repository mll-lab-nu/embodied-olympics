"""The players for the simulator: the robot model (robot_model.py, what the seat gets) and the platform's knowledge of
it: the players' walking policy WALKER, the stances placed robots stand in (STANDS) and their static leg torques
(stance_torques), the ready and set poses (READY, SET: poses.py), the falls' thresholds, the crouch's reach, the
planner's arm model.
"""
from __future__ import annotations

import functools
import math
import xml.etree.ElementTree as ET

import numpy as np

from robot_model import *  # noqa: F401,F403  (the model: slots, equipment, mount, the role models)
from robot_model import B, BATTER, CATCHER, PITCHER, OFFENCE, bat_body, dress, static_leg_torques, GRIP, PALM

WALKER = "falcon_legs"                       # the players' walking policy (rig walker=; [modes.low] walker): FALCON
                                             # on the legs only (the user's decision 2026-10-22; the scripted team's
                                             # legs: the platform's runner, scripted.py)
PELVIS_Z = 0.690                             # m: the planner's arm model's pelvis (a standing G1: 0.67-0.79 m)
FALL_Z, FALL_TILT = 0.20, math.radians(60)   # fallen: the pelvis below FALL_Z or tilted beyond FALL_TILT, or
                                             # a part other than the feet and the glove bearing weight on the ground
                                             # (the catcher's crouch: the pelvis at 0.28-0.29 m, 0.25 m reaching out)
SUPPORT_N, SUPPORT_S = 0.25 * 9.81 * 33.3, 0.1   # N, s: a part other than the feet and the glove pressing on the ground
                                             # with more than a quarter of the robot's weight on average over 0.1 s
                                             # bears weight (a fall; the runner's shins graze the ground in its stride
                                             # with ~0 N, a knock lasts under 30 ms; D6)

POWER_PEAK_W, POWER_SUSTAINED_W = 2700.0, 1000.0   # W: the whole robot's cap (the user's decision 2026-10-22, all G1
                                             # sports; estimates: _local/g1-power-cap.md): the sum over the joints of
                                             # the positive mechanical power max(tau qd, 0), its mean over a 10 ms
                                             # control step at most POWER_PEAK_W, its 1 s moving mean at most
                                             # POWER_SUSTAINED_W (world.py meters it; audited, not enforced)
POWER_WINDOW_S = 1.0

SCOOP_REACH = (0.40, 0.30)      # m: crouched, a ball on the ground the glove takes (forward, left of the pelvis: the
                                # crouch's glove on the ground just behind it; reached along forwards 0.2-0.45)
CROUCHED_Z = 0.5                # m: a fielder whose pelvis is below this is crouched


def walker_policy():
    """The players' walking policy WALKER as the library's rig makes it (bodies/unitree_g1 falcon.py: its legs only)."""
    from bodies.unitree_g1.falcon import Falcon
    return Falcon(B.decl, arm_actor=False)


STANCE = [float(x) for x in walker_policy().default]   # the players' walking policy's stance: the legs
READY = {   # the ready poses by role (the arbiter's 17 waist and arm joints; poses.py): the batter's load, a fielder's
    BATTER: (-0.9, 0.0, 0.0, -0.2786, 0.2545, -0.4462, -0.7655, -1.8572, 0.0609,
             0.7719, -0.5052, -0.2361, 0.3559, -0.2433, -0.0979, -0.5926, 0.108),
    PITCHER: (0.0, 0.0, 0.0, -0.4906, 0.2439, -0.4356, 0.2925, 1.167, 0.4604,
              1.5185, 0.1959, -0.2659, 0.0725, 0.1813, -0.01, -0.7062, 0.0424)}

SET = (0.0, 0.0, 0.0, -0.9512, 0.298, -0.5508, 0.7875, 0.9242, -1.1814, 1.6144, -1.0588, -0.322, 0.7039, 0.6775,
       -0.6013, -0.9969, -1.4435)   # the set position: the glove and the throwing palm together before the chest (a
#                                  pitcher's set, where every throw starts: a fielder's hand takes the ball from its
#                                  glove there, hands.TRANSFER_R; poses.py set_position)

STANDS = {  # the stances the batter, the pitcher and the catcher are placed in at a pitch, their legs held there
    #         (stance_hold): the legs' 12 joints, the pelvis's height and tilt (its quaternion without the yaw), and
    #         where standing moved it (x, y in its frame, heading). The batter's and the pitcher's: AGILE's shallow
    #         stance after 0.5 s standing (recorded by the former calibrate.py stands; their swings and pitches are
    #         calibrated in it); the catcher's: crouch_low, the feasibility study's (_local/bbfeas/catcher: each leg
    #         hip pitch -2.03, knee 2.60, ankle pitch -0.87 against its stop, the soles flat, the pelvis 0.291 m)
    "batter": {"legs": [-0.2974, 0.0019, -0.0095, 0.6747, -0.362, -0.0178, -0.2928, -0.0613, -0.0926, 0.7066, -0.3964,
                        -0.0029], "z": 0.754, "tilt": [0.99994, 0.00728, -0.00766, 6e-05],
               "moved": [-0.0229, -0.0101, 0.05]},
    "pitcher": {"legs": [-0.3036, 0.0315, 0.038, 0.6577, -0.3657, -0.0101, -0.3036, -0.0283, -0.0364, 0.6572, -0.3654,
                         0.0085], "z": 0.7576, "tilt": [0.99997, -0.00014, 0.00714, 0.0],
                "moved": [-0.0166, -0.0006, -0.0002]},
    "catcher": {"legs": [-2.03, 0.0, 0.0, 2.6, -0.87, 0.0, -2.03, 0.0, 0.0, 2.6, -0.87, 0.0], "z": 0.2928,
                "tilt": [0.988771, 0.0, 0.149438, 0.0], "moved": [0.0, 0.0, 0.0]}}
CATCHER_READY = (0.3463, 0.0, 0.3, -0.3375, 0.2493, 0.3065, -0.2955, -1.9721, 0.4395, 1.2497, 0.2, -0.4, 0.0, 1.2, 0.0,
                 0.0, 0.0)   # the catcher's ready arms in crouch_low (the study's crouch_lowW: the waist yawed 0.35 to
#                              the glove side and pitched 0.30 forward, the glove low before the knees, the throwing
#                              arm tucked in)


def stance(i: int) -> dict | None:
    """Robot i's placed stance (STANDS) if it is placed at the pitch with its legs held (the batter's, the pitcher's,
    the catcher's: stance_hold); None for the others (the fielders, the runners: placed in their walker's own stance,
    the legs on it)."""
    return STANDS["batter"] if i == BATTER else STANDS["pitcher"] if i == PITCHER else \
        STANDS["catcher"] if i == CATCHER else None


def stance_of(i: int, batting: bool) -> dict | None:
    """The stance robot i is placed in at a pitch: the batter's in the box (any offence slot that bats), the
    pitcher's, the catcher's; None for every other robot."""
    if i in OFFENCE:
        return STANDS["batter"] if batting else None
    return stance(i)


def placed_pose(i: int) -> tuple:
    """Robot i's waist and arms as placed: the pitcher at the set position, the catcher at its ready arms, the others
    at their role's ready pose."""
    return SET if i == PITCHER else CATCHER_READY if i == CATCHER else READY[role(i)]


@functools.lru_cache(maxsize=None)
def stance_torques(name: str, upper: tuple) -> tuple:
    """The 12 static leg torques that hold stance STANDS[name] with the waist and arms at `upper` (17): the role's
    robot standing flat-footed (robot_model.static_leg_torques: the batter with its bat); stance_hold feeds them
    forward."""
    r = BATTER if name == "batter" else PITCHER
    return tuple(round(x, 3) for x in static_leg_torques(r, np.r_[STANDS[name]["legs"], upper]))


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
