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

# the platform's own holds' gains (the stances it places, the partner's held legs, the quick throw's ceiling): the G1's
# former body.toml [lowlevel] kp_max / kd_max (legs 1000 / 20, waist 500 / 15, arms 400 / 10; removed from main by
# #417 6e64a26ff: any non-negative gain is allowed now, only the simulator's stability bound clips), kept as explicit
# gains so the placed stances stand as calibrated; joint order: legs 12, waist 3, arms 14
HOLD_KP = np.array([1000.0] * 12 + [500.0] * 3 + [400.0] * 14)
HOLD_KD = np.array([20.0] * 12 + [15.0] * 3 + [10.0] * 14)

SCOOP_REACH = (0.40, 0.30)      # m: crouched, a ball on the ground the glove takes (forward, left of the pelvis: the
                                # crouch's glove on the ground just behind it; reached along forwards 0.2-0.45)
CROUCHED_Z = 0.5                # m: a fielder whose pelvis is below this is crouched


STANCE = [float(x) for x in B.decl["legs"]["stance"]]   # the legs' stance: body.toml [legs] (the vendor's deployment
                                                        # stance, the walking policy's default too; read from the body,
                                                        # so the seat's practice code needs no walker file)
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
SETTLED: dict = {
    'batter/open': {'pos': [-0.0228022, -0.0106711, 0.7540114], 'quat': [0.9996311, 0.0077136, -0.0074176, 0.0249637],
        'vel': [2.4e-06, -1.6e-06, 4e-07], 'angvel': [2.6e-06, 5.6e-06, -2.9e-06], 'q': [-0.2971099, 0.0019426,
        -0.0095505, 0.6742043, -0.3617657, -0.0189568, -0.2930863, -0.0607431, -0.0929527, 0.7070999, -0.3967815,
        -0.0034545, -0.9000582, 0.0026687, 0.0030715, -0.2785194, 0.256838, -0.4450442, -0.7648079, -1.8539163,
        0.0630002, 0.779975, -0.500494, -0.2378589, 0.3563561, -0.2405921, -0.0988585, -0.5901291, 0.1099799],
        'qd': [6e-07, -3.83e-05, 1.87e-05, -1.7e-06, -3.4e-06, 1.31e-05, -3.4e-06, 3.63e-05, -1.93e-05, -2.2e-06,
        -3.2e-06, -1.57e-05, 9e-07, -1.7e-06, 2.4e-06, 1e-07, 2e-07, 2e-07, 1e-07, -1e-07, -7e-07, 2e-07, -4e-07,
        4e-07, 2e-07, 5e-07, -2e-07, 1.2e-06, 1e-07], 'tau': [1.3889283, -0.3818942, 0.2091202, -6.8742405, 6.1057301,
        1.3655158, 1.6183286, 0.5364183, -0.3839459, -12.6928769, 8.4685591, 0.7527965, 0.1536139, -1.5727392,
        -7.9829367, -2.4160837, -0.4068757, 0.3044732, -1.4662815, -0.3220374, -0.2064055, -0.6566455, -4.9407702,
        0.2003534, -0.8882256, -2.1329407, 0.2094249, -0.2636507, -0.2116695]},
    'pitcher/open': {'pos': [-0.0165311, -0.0005994, 0.7576041], 'quat': [0.9999725, -0.0001337, 0.0074209,
        -5.91e-05], 'vel': [2.09e-05, -0.0, 1.1e-06], 'angvel': [1e-07, 3.89e-05, 4e-07], 'q': [-0.3039391, 0.0313419,
        0.038093, 0.6573424, -0.3662537, -0.0103228, -0.3038989, -0.0281745, -0.0364748, 0.6568496, -0.3659225,
        0.0087279, 9e-07, 4.19e-05, 0.0011071, -0.9512, 0.298, -0.5508, 0.7874999, 0.9242, -1.1814001, 1.6144,
        -1.0574132, -0.3219706, 0.7046871, 0.6780626, -0.6023558, -0.9968638, -1.4424708], 'qd': [-5.4e-06, -1.93e-05,
        9.7e-06, -1.14e-05, -1.94e-05, 7e-06, -5.2e-06, 1.94e-05, -9.6e-06, -1.14e-05, -1.95e-05, -7.1e-06, -1e-07,
        0.0, 9.1e-06, -0.0, 1e-07, 0.0, 8e-07, -1e-07, 3e-07, -0.0, -0.0, -1e-07, -0.0, 7e-07, 1e-07, 3e-07, 0.0],
        'tau': [6.6332342, -1.1345273, 0.45382, -3.974147, 12.6010719, 0.2446547, 6.5780243, 0.9801652, -0.3850495,
        -3.8334124, 12.5029036, -0.2627587, 0.0026244, 0.409221, -13.45697, -6.2863186, 1.152235, 1.5461812,
        -1.7298307, -0.5424489, -0.0080537, 0.191692, -5.7080118, -1.1310981, -1.4644795, -1.2045375, 0.2935781,
        -0.0061681, -0.0648689]},
    'catcher/open': {'pos': [0.0022662, -2.24e-05, 0.2905615], 'quat': [0.9887572, 1.5e-06, 0.1495289, -0.0004765],
        'vel': [-0.0, 0.0, -0.0], 'angvel': [-0.0, -0.0, -0.0], 'q': [-2.0300078, -1.2e-06, -1e-07, 2.5999998,
        -0.87001, 4.9e-06, -2.0299991, -1e-06, 1.1e-06, 2.5999945, -0.8700055, 2.8e-06, 0.3463, 0.0, 0.3, -0.3375,
        0.2493, 0.3065, -0.2955, -1.9721, 0.4395, 1.2497, 0.2, -0.4, -0.0, 1.2, 0.0, -0.0, -0.0], 'qd': [0.0, 0.0,
        -0.0, 0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, 0.0, -0.0, -1e-07, -0.0, -0.0, 0.0, -0.0, -0.0, -0.0, 0.0,
        -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0, 0.0], 'tau': [13.2627554, 0.1712048, 0.4741137, -30.5558096, 7.1030254,
        -0.0868927, 9.745117, -0.0980055, -0.271148, -25.6104867, 6.2084677, -0.0847855, 0.9378056, -2.6113349,
        -16.7468472, -1.4916251, 2.0059504, 1.0588843, -2.5950442, -0.3583805, -0.0201498, -0.4517824, 3.9134888,
        -1.4339373, -0.1942251, 0.8918724, -0.0020544, 0.1644696, -0.0386113]},
    'batter/plain': {'pos': [-0.0216124, -0.0116965, 0.7528962], 'quat': [0.9996001, 0.00864, -0.0079297, 0.0257324],
        'vel': [3.46e-05, 1.7e-06, 2.4e-06], 'angvel': [1.2e-06, 6.67e-05, 1.12e-05], 'q': [-0.2982984, 0.0018228,
        -0.0094823, 0.6823897, -0.3677734, -0.0197313, -0.2948301, -0.0619204, -0.0921931, 0.7187344, -0.4055723,
        -0.0038609, -0.9003311, 0.0013855, 0.0001806, -0.2787842, 0.254256, -0.4459471, -0.7655968, -1.8571595,
        0.0607256, 0.7718151, -0.5049037, -0.2364662, 0.3556745, -0.2432303, -0.0978592, -0.5926311, 0.1079647],
        'qd': [-1.48e-05, 1.3e-06, -7e-07, -2.29e-05, -2.43e-05, -9e-07, -8.3e-06, -3.1e-06, 7e-07, -2.37e-05,
        -2.89e-05, 3e-06, 6e-06, -1.3e-05, 1.85e-05, -1e-07, 1.8e-06, 1.9e-06, 1e-07, -1e-07, -1.1e-06, -3e-07,
        -2.5e-06, 2.5e-06, 9e-07, 3.3e-06, -2e-07, 1.6e-06, 1e-07], 'tau': [0.8986774, 0.0771866, -0.0177155,
        -7.689272, 5.7738801, 1.9312901, 2.030268, 0.620418, -0.4068734, -12.133948, 9.1728193, 0.9608796, 0.1654433,
        -1.5895738, -7.9195804, -3.4943068, -1.1814098, 1.256813, -2.7252886, -0.3651787, -0.7522179, -1.4180465,
        -3.6474878, -0.2685555, -0.7058116, -1.3299128, 0.1016926, -0.098567, -0.081887]},
    'pitcher/plain': {'pos': [-0.0075766, -0.0005975, 0.7570359], 'quat': [0.9998729, -0.0001713, 0.0159393,
        -8.32e-05], 'vel': [0.0011509, -2e-07, 4.16e-05], 'angvel': [-5e-07, 0.0021507, -1e-06], 'q': [-0.3107042,
        0.0321338, 0.037822, 0.6608415, -0.3797552, -0.0108513, -0.3106293, -0.0287975, -0.0362783, 0.6602029,
        -0.379318, 0.0092392, -1.65e-05, 1.78e-05, 0.0028412, -0.9513915, 0.2980697, -0.5507367, 0.7875923, 0.9241759,
        -1.1813524, 1.6144007, -1.0579148, -0.3220291, 0.7044439, 0.6779976, -0.6015535, -0.9968669, -1.4433437],
        'qd': [-0.0003184, 4.84e-05, 2e-07, -0.0006731, -0.0009852, -5.73e-05, -0.0003193, -4.64e-05, 3e-06,
        -0.0006727, -0.0009845, 5.53e-05, -5.4e-06, -7e-07, 0.0006553, -4.4e-06, 9.5e-06, 4.8e-06, 4.66e-05, -3.5e-06,
        1.66e-05, -2.2e-06, -1e-06, -9.2e-06, -2.5e-06, 3.95e-05, 1.8e-06, 1.19e-05, 9e-07], 'tau': [7.1102106,
        -0.6347055, 0.1780407, -3.1287016, 14.0739241, 0.7524133, 7.0353725, 0.4984285, -0.1217855, -2.9901313,
        13.9367589, -0.7402343, 0.008338, 0.4121035, -13.9870987, -6.2443675, 1.1380294, 1.5326263, -1.7493872,
        -0.5373448, -0.0181825, 0.1917438, -5.6760824, -1.1192563, -1.4535318, -1.2224213, 0.2903744, -0.0133347,
        -0.0645245]},
    'catcher/plain': {'pos': [0.0005407, 0.0003631, 0.2821352], 'quat': [0.989589, -0.0015788, 0.1439129, -0.0003751],
        'vel': [0.0, -0.0, 0.0], 'angvel': [0.0, 0.0, -0.0], 'q': [-2.0423847, -0.0004408, -0.0010746, 2.6292419,
        -0.8754739, 0.0008092, -2.0404302, -0.0002191, -0.0005267, 2.6268512, -0.8750666, 0.0010235, 0.3445747,
        0.0040466, 0.3107944, -0.3416653, 0.2486858, 0.3057098, -0.295721, -1.9722167, 0.4394933, 1.249343, 0.1960616,
        -0.402206, -0.0002906, 1.1988093, 2.6e-06, -0.0002555, -6.38e-05], 'qd': [-0.0, 0.0, -0.0, -0.0, -0.0, -0.0,
        -0.0, -0.0, 0.0, -0.0, -0.0, 0.0, 0.0, 1e-07, 0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0,
        0.0, -0.0, 0.0, -0.0], 'tau': [12.3847194, 0.4407934, 1.0746086, -29.2418916, 5.4738714, -0.8092246,
        10.4302498, 0.2191307, 0.5267417, -26.8512169, 5.0666434, -1.0234571, 0.862664, -2.5573049, -16.8231936,
        -1.5128636, 1.9866717, 1.0450894, -2.6005955, -0.3613214, -0.0173151, -0.4541932, 3.8973679, -1.461582,
        -0.198744, 0.8862827, -0.0020204, 0.1632017, -0.0394653]},
}   # "stance/open" | "stance/plain" -> the state a robot placed in that stance (STANDS) and held
#                      there (World.stand_ready) is in after HOLD steps of standing, relative to its placement
#                      (World.state_of): written by calibrate.py settled; World.stand_ready puts it there


def settled_pose(key: str, x: float, y: float, yaw: float) -> tuple[float, float, float]:
    """Where a robot placed at (x, y, yaw) in stance `key` (SETTLED's) stands once settled: (x, y, heading)."""
    st, c, s = SETTLED[key], math.cos(yaw), math.sin(yaw)
    (dx, dy, _), (w, qx, qy, qz) = st["pos"], st["quat"]
    return x + c * dx - s * dy, y + s * dx + c * dy, yaw + math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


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


@functools.lru_cache(maxsize=None)
def held_torques(i: int, q: tuple) -> tuple:
    """The 12 static leg torques that hold robot i (its role's model and implements) standing flat-footed at the 29
    joints q (robot_model.static_leg_torques): fed forward to hold a placed player's robot that has no walking policy
    (g1team.Players.own_hold)."""
    return tuple(round(x, 3) for x in static_leg_torques(i, np.asarray(q, float)))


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
