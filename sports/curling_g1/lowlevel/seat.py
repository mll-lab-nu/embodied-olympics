"""curling_g1's low-level toolkit files made from the simulator's own delivery (delivery.py), so the player's
rehearsal and the match share one model (sport.toml [seat.low] ships them; seat/toolkit.toml lists them; the sport
test test_the_players_robot_model_is_the_sports checks they have not drifted from what this script makes now):

  seat/delivery.xml   the delivery's world (delivery.model_xml): the ice, the library's G1 in the slide pose with the
                      left palm pad, the stone with its floating grip, the hold (a weld, its relpose the settled one);
                      keyframe `start` = the settled robot and stone in the hack, at rest (delivery angle 0, start_x 0)
  seat/robot_only.xml the robot alone (the library's floating G1, no hand) with a site `grip` where the right hand holds
                      the handle (the hold's relpose): the model for the player's IK
  seat/slide.json     the numbers of the delivery that are not in the models: the pose's targets, the locked legs'
                      targets, gains and feed-forward, the hand's lift after the release (the platform's: by the
                      nearest arm configuration of its turn table), the near hog line, the fall rule, the sensors' end,
                      the row interface (seat/lib/slide.py reads it)

Both models load their mesh files from bodies/unitree_g1/meshes beside them (the seat's copy of the robot library,
/opt/robot/bodies: the same as the simulator's).

  python3 sports/curling_g1/lowlevel/seat.py          (repo root) rewrite the three files
"""
from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, *(q for q in SPORT_DIR.parents if (q / "bodies").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import delivery as D  # noqa: E402
import render as R  # noqa: E402  (the head camera: the same pose and field of view as the players' images)

SEAT = SPORT_DIR / "seat"
SEAT_MESHES = "bodies/unitree_g1/meshes"   # the models load their meshes from the seat's copy of the robot library
HEADER = (" curling_g1 low-level toolkit (sports/curling_g1/lowlevel/seat.py makes this file from delivery.py; do not "
          "edit). Meshes: bodies/unitree_g1/meshes beside this file. ")


def _fmt(v) -> str:
    return " ".join(repr(float(x)) for x in v)


def _seat_meshes(root: ET.Element) -> None:
    root.find("compiler").set("meshdir", SEAT_MESHES)
    for m in root.iter("mesh"):
        m.set("file", Path(m.get("file")).name)


def delivery_xml(dl) -> str:
    root = ET.fromstring(D.model_xml(dl.pose))
    root.insert(0, ET.Comment(HEADER))
    _seat_meshes(root)
    S = dl.pose["settled"]
    root.find("equality").find("weld").set("relpose", _fmt(S["relpose"]))
    kf = ET.SubElement(root, "keyframe")
    ET.SubElement(kf, "key", name="start", qpos=_fmt(dl.q_start))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def _head_camera(root: ET.Element) -> None:
    """The head camera as the players' images have it: the real G1's D435i, tilted R.HEAD_PITCH down (render.py)."""
    b = next(b for b in root.iter("body") if b.get("name") == "head_cam")
    b.set("quat", _fmt((math.cos(R.HEAD_PITCH / 2), 0.0, math.sin(R.HEAD_PITCH / 2), 0.0)))
    R._d435i(root)


def robot_only_xml(dl) -> str:
    root = ET.fromstring(D.BODY.robot_only_xml(hand=None, arm="right", fixed_base=False, meshdir=SEAT_MESHES))
    _head_camera(root)
    root.insert(0, ET.Comment(HEADER))
    rel = dl.pose["settled"]["relpose"]
    mount = next(b for b in root.iter("body") if b.get("name") == "right_mount")
    ET.SubElement(mount, "site", name="grip", pos=_fmt(rel[:3]), quat=_fmt(rel[3:7]))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def slide_json(dl) -> str:
    S = dl.pose["settled"]
    out = {
        "about": "curling_g1: the delivery's numbers beside delivery.xml (lowlevel/seat.py makes this file from the "
                 "simulator's delivery.py; seat/lib/slide.py reads it). Frame: the hack is the origin, +y down the "
                 "sheet, +x right, the ice at z = 0; angles in degrees from +y, + = towards +x",
        "relpose": [float(v) for v in S["relpose"]],
        "row_joints": list(D.ROW_JOINTS),
        "log_joints": list(D.LOG_JOINTS),
        "leg_joints": list(D.LEGS),
        "pose_targets": [float(v) for v in dl.pose_row],
        "leg_targets": [float(v) for v in dl.robot.leg_q],
        "leg_tau_ff_nm": [float(v) for v in dl.robot.leg_ff],
        "kp_leg": D.KP_LEG, "kd_leg": D.KD_LEG,
        "lift_table": {"about": "the platform skill's move after the release (the hand off the handle is the "
                                "thrower's own move; a table you may use): the turn goes on to the end of the 20 ms row "
                                "in which the hand lets go, then the right arm stops at its targets there and adds the "
                                "lift of the nearest right_arm row (least squares over the 7 joints), minimum jerk over "
                                "lift_s; right_arm: the arm configurations of the handle "
                                "turned by psi_deg",
                       "psi_deg": [round(math.degrees(v), 6) for v in dl.psi], "right_arm": dl.turn.tolist(),
                       "lift": dl.lift.tolist()},
        "lift_s": D.LIFT_S,
        "dt_s": D.DT, "row_dt_s": D.ROW_DT, "max_rows": D.MAX_ROWS, "max_k0": D.MAX_K0, "t_max_s": D.T_MAX,
        "check_steps": D.CHECK_STEPS,
        "hog_line_y_m": D.HOG_Y, "stone_radius_m": D.STONE_R, "after_s": D.AFTER_S, "stopped_m_s": D.STOPPED,
        "push_rows_max": D.PUSH_ROWS, "push_accel_max_m_s2": D.ACCEL_MAX, "push_off_max_m_s": D.PUSH_OFF_MAX,
        "angle_max_deg": D.ANGLE_MAX_DEG, "start_x_max_m": D.START_X_MAX,
        "push_accel_limit_m_s2": D.ACCEL_LIMIT, "push_off_limit_m_s": D.PUSH_OFF_LIMIT,
        "angle_limit_deg": D.ANGLE_LIMIT_DEG,
        "sensors_cut_m": D.CUT_M, "sensor_digits": D.SENSOR_DIGITS,
        "sensor_noise_1sigma": {"about": "the match adds this Gaussian noise to the pelvis attitude and gyro of a "
                                         "throw's sensor log (its own stream; the rehearsal's: none); the joints and "
                                         "joint speeds are the joint sensors' reading (bodies/sensing.py, the PD's: a "
                                         "match's throw its own stream, the rehearsal the seed-0 stream)",
                               **D.SENSOR_NOISE},
        "drop_m": D.DROP_M, "tilt_deg": D.TILT_DEG, "spin_omega_rad_s": D.SPIN_OMEGA,
        "ice": {"v_eps_m_s": D.V_EPS, "mu_foot": D.MU_FOOT, "mu_palm": D.MU_PALM, "mu_stone": D.MU_STONE,
                "law": "per slider contact on the ice F = -mu N v_t / max(|v_t|, v_eps) at the contact point (N: the "
                       "contact's normal force of the last step, v_t: the point's velocity along the ice; mu: the "
                       "slider geom's friction[0] in delivery.xml), summed per body into xfrc_applied"},
        "faults": {"fall": D.FAULT_FALL, "hog": D.FAULT_HOG, "no_release": D.FAULT_NO_RELEASE, "touch": D.FAULT_TOUCH,
                   "fast": D.FAULT_FAST},
        "release_speed_max_m_s": D.RELEASE_SPEED_MAX,
        "contacts": {"about": "the stone is solid to the robot: the granite collides with every robot part (conaffinity "
                              "in delivery.xml), the handle with every robot part but the holding hand's link (its "
                              "collision mesh has contype 16) while the stone is held; at the release the handle's "
                              "conaffinity becomes released_conaffinity, so the hand's link hits it too (a robot touch "
                              "of the moving stone removes the stone)",
                     "hand_link": D.HAND_LINK, "handle_geoms": list(D.HANDLE_GEOMS),
                     "released_conaffinity": D.FREE_AFF},
    }
    return json.dumps(out, indent=1) + "\n"


def models() -> dict[str, str]:
    """{file name in seat/: its text}."""
    dl = D.Delivery()
    return {"delivery.xml": delivery_xml(dl), "robot_only.xml": robot_only_xml(dl), "slide.json": slide_json(dl)}


def main() -> None:
    SEAT.mkdir(exist_ok=True)
    for name, text in models().items():
        (SEAT / name).write_text(text)
        print(SEAT / name)


if __name__ == "__main__":
    main()
