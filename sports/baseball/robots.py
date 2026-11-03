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
import simplify

if simplify.CTRL_MS != 10:                   # RCB_BB_CTRL_MS (simplify.py): every rig's arbiter at this control step
    B.dt = simplify.CTRL_S                   # (one plan row a step, its targets interpolated over the physics steps)
    B.decl["lowlevel"]["min_plan_interval_steps"] = max(1, int(round(0.02 / B.dt)))   # a plan at most every 20 ms
if simplify.PHYS_MS != 1:                    # RCB_BB_PHYS_MS (simplify.py): every rig's arbiter and servo at this
    B.substeps = int(round(B.dt / simplify.PHYS_S))   # physics step (the library reads body.substeps per rig)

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
                                             # POWER_SUSTAINED_W (world.py meters it; over a cap is a foul, D20)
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
    'batter/open': {'pos': [-0.0227854, -0.0106329, 0.7540371], 'quat': [0.9996285, 0.007765, -0.007417, 0.0250503],
        'vel': [0.0005668, -0.0005069, -0.0008375], 'angvel': [-0.0043735, -0.0020433, 0.0202169], 'q': [-0.2969634,
        0.0017165, -0.0094913, 0.6739429, -0.3616948, -0.0190016, -0.2930229, -0.0609679, -0.0929719, 0.707088,
        -0.3968074, -0.0036707, -0.9001796, 0.0024387, 0.0029297, -0.2785736, 0.2568422, -0.4450864, -0.7647842,
        -1.8539194, 0.0630187, 0.7799665, -0.5004274, -0.2378904, 0.3563382, -0.2406352, -0.0988039, -0.5901723,
        0.1099354], 'qd': [-0.0055616, -0.0055183, -0.0199729, 0.0095034, 0.0007002, 0.0032818, 0.0076311, -0.0020752,
        -0.0141685, 0.0010236, -0.0026974, 0.0005037, -0.0109138, 0.0066627, 0.0012186, -0.0076272, 0.0007098,
        0.0027093, 0.0027411, -0.0054858, -0.0013337, 0.0006633, -0.0017095, -0.0020062, -0.0001969, -0.0023516,
        0.0027199, 0.0022418, -0.0026846], 'tau': [0.1763868, 1.8247703, 1.3016435, -5.7564147, 6.5602058, 1.7816568,
        1.6710239, 0.8484256, 0.5814825, -12.4586664, 7.6277899, 1.5252275, -0.7171476, -1.6793306, -7.2994414,
        -2.7394774, -0.8532752, 0.1690456, -1.1163853, -0.3513888, -0.2107025, -0.7011704, -5.0199658, 0.1795948,
        -0.7070882, -2.181161, 0.3509521, -0.2186662, -0.2209551]},
    'pitcher/open': {'pos': [-0.0166373, -0.0005923, 0.7576216], 'quat': [0.9999728, -0.000157, 0.0073707,
        -0.0001276], 'vel': [0.0009248, -0.0005856, -0.0011331], 'angvel': [-0.0052078, -0.0050742, -0.0032871],
        'q': [-0.3039521, 0.03139, 0.0380694, 0.6572999, -0.36609, -0.0102955, -0.3039322, -0.028088, -0.0364735,
        0.6567336, -0.3657046, 0.0087248, 0.0001274, -4.44e-05, 0.0013397, -0.95132, 0.2980326, -0.550616, 0.7874225,
        0.9243218, -1.1814672, 1.6143261, -1.0573624, -0.3219177, 0.7048289, 0.677839, -0.6025575, -0.9968406,
        -1.4424838], 'qd': [0.0012833, 0.008339, -0.0005355, 0.0146854, -0.0074285, -0.0014514, 0.0047021, 0.0074208,
        -0.0018229, 0.0043638, -0.001336, -0.0024758, -0.0006534, 0.0045903, -0.0003048, 0.0057662, 0.0030713,
        0.0047561, -0.0147333, -0.0060562, -0.00343, 0.0010928, -0.0053328, 8.37e-05, 0.0149054, -0.0018887,
        -0.0023546, 0.0007983, 0.003813], 'tau': [7.5868646, -1.1973116, -0.3854101, -3.0673242, 11.9474906, 0.086121,
        7.6340455, 3.3668511, -0.6179418, -4.6369414, 10.0591279, 0.8044474, 0.1309564, 0.9703529, -13.5185756,
        -6.9868465, 0.9260369, 1.9643114, -2.6242988, -0.5607569, -0.1211451, 0.1698922, -5.6927798, -1.1479549,
        -1.2895617, -1.0867291, 0.4330435, -0.1309913, -0.0688134]},
    'catcher/open': {'pos': [0.0020786, -7.46e-05, 0.2905718], 'quat': [0.9887588, 4.66e-05, 0.1495192, -0.000311],
        'vel': [-0.0012702, 4.84e-05, -0.0006184], 'angvel': [0.0027262, -0.0041376, -0.0074836], 'q': [-2.0299043,
        -0.0001128, 0.0001478, 2.5999769, -0.8701897, -2.67e-05, -2.0300694, -0.0002377, 0.0001325, 2.6000386,
        -0.8700306, -9e-06, 0.3462513, 8.6e-05, 0.3000665, -0.3373993, 0.249363, 0.3064042, -0.2956636, -1.9721067,
        0.4394402, 1.2497313, 0.2000943, -0.4001245, 0.0004276, 1.1998765, -0.0001052, 2.03e-05, -2.17e-05],
        'qd': [0.0010185, 0.0057753, -0.0027877, 0.0015265, 0.0035536, 0.002691, -0.0076922, 0.0096957, -0.0026613,
        -0.0016098, 0.0069695, -0.0023299, 0.0018289, -0.005638, 0.0095656, -0.011299, -0.0033969, -0.0052883,
        0.0063511, 0.0062473, 0.0002746, -0.0010653, -0.0059169, -0.0014751, 0.0383113, 0.0007738, 0.0076851,
        -0.0013576, 0.0026327], 'tau': [13.3139821, -0.6061802, 1.5262533, -30.7049788, 7.8808939, -0.745434,
        8.4317433, 1.7847649, 1.0186978, -25.5443327, 6.5721829, -0.0287737, 0.4984726, -2.4861532, -16.4031356,
        -1.9100081, 2.0616865, 1.0067194, -2.5434782, -0.5031298, 0.0451707, -0.4589932, 3.7849515, -1.6124367,
        -0.5426822, 0.8425676, 0.1971586, 0.1868709, -0.0031105]},
    'batter/plain': {'pos': [-0.0216206, -0.011667, 0.7529069], 'quat': [0.9996003, 0.0086283, -0.0079359, 0.0257271],
        'vel': [6.7e-06, 6e-07, 8e-07], 'angvel': [0.0, 1.43e-05, 9.7e-06], 'q': [-0.2983032, 0.0017954, -0.0094677,
        0.6824042, -0.367778, -0.0197627, -0.2948248, -0.0619293, -0.0921884, 0.7187208, -0.4055625, -0.0038664,
        -0.9003308, 0.0013846, 0.0001797, -0.2787871, 0.2542538, -0.4459383, -0.7656027, -1.8571591, 0.0607207,
        0.7718114, -0.5048969, -0.2364698, 0.3556709, -0.2432273, -0.0978584, -0.5926309, 0.1079638], 'qd': [-6.3e-06,
        1.7e-06, -3e-07, -7.5e-06, 1e-07, -5e-07, -7e-07, -1.9e-06, 1.7e-06, -8e-06, -4.1e-06, 1.5e-06, 2.6e-06,
        -7.2e-06, 7.3e-06, -1e-07, 7e-07, 7e-07, -2e-07, -0.0, -3e-07, -2e-07, -1.1e-06, 1.1e-06, 3e-07, 1e-06, -0.0,
        3e-07, 0.0], 'tau': [0.9033488, 0.1046007, -0.0323167, -7.7040988, 5.7779563, 1.9627192, 2.0247837, 0.6293212,
        -0.411608, -12.1206432, 9.1625448, 0.9663549, 0.1653629, -1.5891727, -7.9189711, -3.493177, -1.1805304,
        1.2532929, -2.7228997, -0.3653539, -0.7502683, -1.4165684, -3.6502266, -0.2671077, -0.7043642, -1.3310793,
        0.1013428, -0.0986243, -0.0815297]},
    'pitcher/plain': {'pos': [-0.0075895, -0.0005978, 0.7570455], 'quat': [0.999873, -0.0001711, 0.0159355, -8.3e-05],
        'vel': [0.0008628, -2e-07, 3.4e-05], 'angvel': [-4e-07, 0.001634, -1.3e-06], 'q': [-0.3107138, 0.0321185,
        0.0378296, 0.6608316, -0.379779, -0.010859, -0.310639, -0.0287824, -0.0362858, 0.6601928, -0.3793418,
        0.0092466, -1.67e-05, 1.78e-05, 0.0028673, -0.9513912, 0.2980701, -0.5507365, 0.787595, 0.9241758, -1.1813517,
        1.6144006, -1.0579144, -0.3220295, 0.7044439, 0.6779996, -0.6015534, -0.9968665, -1.4433437],
        'qd': [-0.0002586, 5.03e-05, -5.9e-06, -0.0005376, -0.0007343, -4.83e-05, -0.0002595, -4.87e-05, 8.2e-06,
        -0.0005373, -0.0007337, 4.67e-05, -4.9e-06, -7e-07, 0.0005919, -4.7e-06, 1e-05, 4.5e-06, 4.14e-05, -2.7e-06,
        1.33e-05, -1.8e-06, -1e-06, -9.5e-06, -2.2e-06, 3.41e-05, 1.4e-06, 9.3e-06, 7e-07], 'tau': [7.1187087,
        -0.6194576, 0.1705227, -3.1213111, 14.0929906, 0.7599049, 7.0439296, 0.4832972, -0.1144021, -2.9825342,
        13.9558365, -0.7474629, 0.0084348, 0.4121123, -13.9992561, -6.2444894, 1.1378737, 1.5325755, -1.7503856,
        -0.5373105, -0.0184372, 0.191783, -5.6762487, -1.1191021, -1.4535327, -1.2231842, 0.2903572, -0.0135028,
        -0.0645384]},
    'catcher/plain': {'pos': [0.000541, 0.0003568, 0.2821638], 'quat': [0.9895712, -0.0015533, 0.1440355, -0.0004468],
        'vel': [0.0, 0.0, -0.0], 'angvel': [-0.0, 0.0, -0.0], 'q': [-2.0423726, -0.0004421, -0.0010798, 2.629232,
        -0.8757308, 0.0008136, -2.0404523, -0.0002224, -0.0005366, 2.6268543, -0.8752992, 0.0010329, 0.3445726,
        0.0040512, 0.310802, -0.341669, 0.2486851, 0.305709, -0.2957215, -1.9722169, 0.4394933, 1.2493426, 0.1960587,
        -0.4022085, -0.000291, 1.1988084, 2.6e-06, -0.0002557, -6.39e-05], 'qd': [-0.0, 0.0, -0.0, -0.0, -0.0, -0.0,
        -0.0, -0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0,
        -0.0, 0.0, -0.0], 'tau': [12.3725554, 0.4420606, 1.0798464, -29.2319965, 5.730797, -0.8136423, 10.4523482,
        0.2224307, 0.536583, -26.8542508, 5.299247, -1.0328749, 0.8637088, -2.5596203, -16.8269792, -1.511381,
        1.9869506, 1.0454171, -2.600396, -0.3612494, -0.0173384, -0.4540522, 3.8985217, -1.4606004, -0.198612,
        0.886638, -0.002021, 0.1632788, -0.0394372]},
}   # "stance/open" | "stance/plain" -> the state a robot placed in that stance (STANDS) and held
#                      there (World.stand_ready) is in after HOLD steps of standing, relative to its placement
#                      (World.state_of): written by calibrate.py settled; World.stand_ready puts it there
SETTLED_2MS: dict = {
    'pitcher/open': {'pos': [-0.0158073, -0.0006068, 0.7572938], 'quat': [0.9999685, -0.0001555, 0.0079416,
        -6.33e-05], 'vel': [1.01e-05, -0.0003593, -0.0007313], 'angvel': [0.0063689, -0.0011546, 0.0137358],
        'q': [-0.3039346, 0.0314778, 0.0381132, 0.6571934, -0.3664411, -0.0101254, -0.3039556, -0.0281016, -0.0363844,
        0.6567434, -0.3658176, 0.0087923, -0.0004783, 0.000489, 0.0006776, -0.9511607, 0.2978923, -0.5509797,
        0.787658, 0.9245375, -1.1814286, 1.6143924, -1.0574976, -0.3217781, 0.7046714, 0.6783246, -0.6024099,
        -0.9967707, -1.4425149], 'qd': [-0.0024361, -0.0113503, -0.010956, -0.0003143, 0.0004524, -0.0141832,
        -0.0018978, -0.0128979, -0.0075013, 0.0104568, -0.0015707, -0.0009529, -0.0032056, 0.008283, 0.0001504,
        0.0019195, 0.0036113, -0.0025345, -0.003551, -0.0041692, 0.0024149, -0.000519, -0.0102602, 0.0040455,
        0.0004682, 0.0052958, 0.0063475, 0.0025537, 0.0012136], 'tau': [6.8491854, -3.4135842, 1.013748, -3.6980968,
        12.7347824, -0.490248, 7.7342787, -0.2070848, 0.2980869, -3.0883852, 11.8709299, -0.8989628, -0.1471419,
        1.2121996, -13.1584174, -6.3684771, 1.3743825, 1.7156879, -1.8456359, -0.4450606, -1.38e-05, 0.1811455,
        -5.6173655, -1.0689422, -1.9074634, -1.3378585, 0.3633732, -0.0031939, -0.1081519]},
    'pitcher/plain': {'pos': [-0.0065172, -0.000594, 0.7567308], 'quat': [0.9998603, -0.000177, 0.0167132, -7.79e-05],
        'vel': [1.9e-06, 0.0, -1e-07], 'angvel': [-1e-07, 3e-06, -1e-07], 'q': [-0.3107596, 0.0323641, 0.0377117,
        0.6607081, -0.3799227, -0.0106636, -0.3106847, -0.0290215, -0.0361707, 0.6600767, -0.3794837, 0.0090589,
        -1.8e-05, 1.7e-05, 0.0029902, -0.9514016, 0.2980741, -0.5507332, 0.7875998, 0.9241747, -1.1813496, 1.6144006,
        -1.0579223, -0.322033, 0.7044413, 0.678004, -0.6015528, -0.996865, -1.4433437], 'qd': [-2e-07, 1.97e-05,
        -8.9e-06, -9e-07, -6e-07, -4.6e-06, -3e-07, -1.96e-05, 8.9e-06, -9e-07, -7e-07, 4.6e-06, -0.0, -0.0, 5e-07,
        -0.0, 0.0, 0.0, 0.0, -0.0, 0.0, -0.0, -0.0, -0.0, -0.0, 0.0, 0.0, 0.0, 0.0], 'tau': [7.1595996, -0.8644189,
        0.2884153, -3.0080476, 14.2226747, 0.5636923, 7.0847106, 0.7218495, -0.2294407, -2.8766614, 14.0836912,
        -0.5590112, 0.0090004, 0.4124941, -14.0521262, -6.2403744, 1.1363552, 1.5312945, -1.7519136, -0.5368792,
        -0.0191617, 0.1917539, -5.6730882, -1.1178116, -1.4525302, -1.2245818, 0.2901272, -0.0139886, -0.0645395]},
}
#   at a 2 ms physics step (RCB_BB_PHYS_MS, simplify.py) the pitcher's entries instead (calibrate.py settled at 2 ms,
#   standing calibrate.SETTLED_HOLD_2MS steps): placed in the 1 ms state it swayed (its pelvis 1.1 mm, +-0.6 mm with a
#   period of about 1 s, for about 3 s) and a pitch's turn at its release went with the sway's phase (0.12 m at the
#   plate a degree): each scripted level's delay before its pitch had its own lateral miss (L2 +0.22 m, L3 -0.12 m)
if simplify.PHYS_MS == 2:
    SETTLED = {**SETTLED, **SETTLED_2MS}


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
