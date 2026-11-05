"""The ready poses (robots.READY): the batter's load (the bat up behind its right shoulder, both hands on it) and a
fielder's ready stance (the glove up in front of its chest, open forwards; the throwing hand by the belt), solved with the robot library's
IK (bodies/control/kinematics.py: every self-collision pair >= 2 cm apart) on the IK model (robots.ik_xml) with the
pelvis where the walking policy stands it. A developer's tool: `python3 poses.py` prints them for robots.py.
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np
from bodies.control.kinematics import Kinematics

import robots as R

UPPER = slice(12, 29)
BASE, QUAT = (0.0, 0.0, R.PELVIS_Z), (1.0, 0.0, 0.0, 0.0)
# the targets in the robot's frame (x forward, y left, z up; m)
LOAD = {"waist_yaw": -0.9, "knob": (0.18, -0.12, 0.92), "axis": (-0.5, -0.6, 0.6)}   # the bat up and back
READY = {"pocket": (0.35, 0.12, 0.95),                # the glove up in front of the chest,
         "axes": ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),   # its fingers up, its opening forwards
         "right": (0.1959, -0.2659, 0.0725, 0.1813, -0.01, -0.7062, 0.0424)}   # the throwing arm by the belt
KNOB_LOW = 0.70                                  # m: the hands' lowest at contact


def _kin(r: int) -> Kinematics:
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
        f.write(R.ik_xml(r))
    try:
        return Kinematics(f.name)
    finally:
        os.unlink(f.name)


def aligned(Rc: np.ndarray, axis) -> np.ndarray:
    """The rotation closest to Rc whose z points along `axis` (the bat's frame: its axis is -z; the glove's pocket: z
    the net's normal)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    v, c = np.cross(Rc[:, 2], a), float(Rc[:, 2] @ a)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + vx + vx @ vx / (1 + c)) @ Rc


def batter() -> tuple:
    K = _kin(R.BATTER)
    q = np.zeros(29)
    q[:12] = R.STANCE
    q[12] = LOAD["waist_yaw"]
    q[15:22] = (0.0, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0)
    q[22:29] = (0.0, -0.3, 0.0, 1.0, 0.0, 0.0, 0.0)
    K.set_state(BASE, QUAT, q)
    _, Rc = K.site_pose("bat_knob")
    q, e1 = K.solve([{"site": "bat_knob", "pos": LOAD["knob"], "R": aligned(Rc, -np.asarray(LOAD["axis"])), "rot_w": 0.5}],
                    BASE, QUAT, q, joints=np.arange(15, 22), iters=100, max_step=0.1)
    K.set_state(BASE, QUAT, q)
    grip, _ = K.site_pose("bat_rgrip")
    q, e2 = K.solve([{"site": "right_palm", "pos": grip}], BASE, QUAT, q, joints=np.arange(22, 29), iters=100,
                    max_step=0.1)
    return q[UPPER], max(e1[0], e2[0]), K.min_self_distance(q, BASE, QUAT)


def contact(height: float, y: float = 0.0) -> tuple:
    """The batter at contact: the waist turned to the pitcher, the bat square (pointing forward; its barrel tilted down
    below KNOB_LOW for a low ball, as a batter's), its sweet spot about `height` above the floor in front, the hands
    `y` nearer the batter (a pitch inside: + ; a swing's start for calibrate.py)."""
    K = _kin(R.BATTER)
    q = np.zeros(29)
    q[:12] = R.STANCE
    q[12:29] = R.READY[R.BATTER]
    q[12] = 0.0
    K.set_state(BASE, QUAT, q)
    _, Rc = K.site_pose("bat_knob")
    kz = max(height, KNOB_LOW)
    drop = (kz - height) / (R.SWEET - R.BAT["grip_left"])               # the sine of the barrel's tilt down
    knob = (0.26 - y, 0.09, kz)
    axis = (math.sqrt(1.0 - drop * drop), 0.0, -drop)
    q, e1 = K.solve([{"site": "bat_knob", "pos": knob, "R": aligned(Rc, -np.asarray(axis)), "rot_w": 0.5}],
                    BASE, QUAT, q, joints=np.r_[14, np.arange(15, 22)], iters=150, max_step=0.1)
    K.set_state(BASE, QUAT, q)
    grip, _ = K.site_pose("bat_rgrip")
    q, e2 = K.solve([{"site": "right_palm", "pos": grip}], BASE, QUAT, q, joints=np.arange(22, 29), iters=150,
                    max_step=0.1)
    return q[UPPER], max(e1[0], e2[0]), K.min_self_distance(q, BASE, QUAT)


def fielder() -> tuple:
    """A fielder ready: the glove up in front (its pocket at READY["pocket"], the pocket site's axes READY["axes"]),
    the waist upright, the throwing arm by the belt (the pitcher's ball in its hand)."""
    K = _kin(R.PITCHER)
    q = np.zeros(29)
    q[:12] = R.STANCE
    q[15:22] = (-1.0, 0.3, 0.0, 0.5, 0.0, 0.0, 0.0)
    q[22:29] = READY["right"]
    rot = np.array(READY["axes"], float).T                        # the site's x, y, z as columns
    q, e = K.solve([{"site": "pocket", "pos": READY["pocket"], "R": rot, "rot_w": 0.3}], BASE, QUAT, q,
                   joints=np.arange(15, 22), iters=300, max_step=0.1)
    return q[UPPER], e[0], K.min_self_distance(q, BASE, QUAT)


SET = {"pocket": (0.30, 0.0, 1.0),                    # the glove in front of the chest's middle,
            "axes": ((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),   # its fingers up, open to the right,
            "palm_off": 0.045,                       # the throwing palm this far out of the opening,
            "palm_axes": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0))}   # its fingers up, facing the pocket


def set_position() -> tuple:
    """The set position (robots.SET): the glove's pocket and the throwing palm together in front of the chest, the
    palm facing into the pocket (hands.TRANSFER_R), the waist upright."""
    K = _kin(R.PITCHER)
    q = np.zeros(29)
    q[:12] = R.STANCE
    q[12:29] = R.READY[R.PITCHER]
    pocket = np.array(SET["pocket"], float)
    opening = np.array(SET["axes"][2], float)
    q, e = K.solve([{"site": "pocket", "pos": pocket, "R": np.array(SET["axes"], float).T, "rot_w": 0.3},
                    {"site": "right_palm", "pos": pocket + SET["palm_off"] * opening,
                     "R": np.array(SET["palm_axes"], float).T, "rot_w": 0.3}],
                   BASE, QUAT, q, joints=np.arange(15, 29), iters=400, max_step=0.1)
    return q[UPPER], float(max(e)), K.min_self_distance(q, BASE, QUAT)


if __name__ == "__main__":
    for name, f in (("batter", batter), ("fielder", fielder), ("set", set_position)):
        q, err, dmin = f()
        print(name, "error", round(float(err), 4), "closest self-collision pair", round(dmin[0], 4), dmin[1])
        print("   ", tuple(round(float(x), 4) for x in q))
