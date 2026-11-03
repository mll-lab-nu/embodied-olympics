"""basketball_twin_model: the basketball twin's model and the match world's numbers, numpy and the standard library only
(the GPU twin, basketball_twin_gpu.py, builds on it; a CPU program may use it with MuJoCo directly).

    import basketball_twin_model as BTM
    xml = BTM.compose()                          # MJCF text: the court, the hoop, the ball, the six G1s A1..A3, B1..B3
    xml = BTM.compose(("A1", "B1"))              # the same world with only these robots (the others' elements dropped)
    BTM.RULES["hoop"]["rim_z"]                   # the match world's numbers (basketball_twin_rules.json)
    BTM.is_two_point(x, y), BTM.in_court(x, y)   # the court's geometry (court.py), numpy or scalars
    BTM.MIRROR_PERM, BTM.MIRROR_SIGN             # the 29 joints mirrored left <-> right (the court's y -> -y)

The model is the match world's own (world.scene_xml(world.ROBOTS) with world.contact_bits written into the geoms,
generated into /opt/ro/basketball_twin.xml by seat/make_basketball_twin.py) without what only draws: the same masses,
inertias, collision geoms, contact parameters, contact bits, ball pairs, self-collision pairs and grip constraints as
the match (its compiled physics is checked to be the match's step for step). compose() drops the robots a twin does
not field (every element named after them: bodies, motors, contact pairs, grip constraints); the others keep their
contact bits.
"""
from __future__ import annotations

import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _kit_path():
    """bodies.gpu importable: the kit's copy in a seat (/opt/robot/lib/bodies/gpu) or a repository checkout's, also when
    the seat's robot library (/opt/ro/bodies, without gpu/) was imported first as `bodies`."""
    for p in ("/opt/robot/lib", os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))):
        if os.path.isdir(os.path.join(p, "bodies", "gpu")):
            if p not in sys.path:
                sys.path.insert(0, p)
            mod = sys.modules.get("bodies")
            if mod is not None and not any(os.path.isdir(os.path.join(d, "gpu")) for d in getattr(mod, "__path__", [])):
                mod.__path__.append(os.path.join(p, "bodies"))
            return


_kit_path()


def seat_file(name: str) -> str:
    """/opt/ro/<name> (or the sport's seat/ directory in a repository checkout)."""
    for p in (os.path.join(os.path.dirname(HERE), name), f"/opt/ro/{name}"):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(name)


with open(seat_file("basketball_twin_rules.json")) as _fh:
    RULES = json.load(_fh)

ROBOTS = tuple(RULES["robots"]["names"])                       # A1 A2 A3 B1 B2 B3 (robot k has contact bit k)
TEAMS = ("A", "B")
CT = RULES["court"]
HP = RULES["hoop"]
BALL_R = RULES["ball"]["radius"]
STAND_Z = RULES["robots"]["stand_z"]
N_JOINTS = 29
JOINTS = ("left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
          "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
          "waist_yaw", "waist_roll", "waist_pitch",
          "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll",
          "left_wrist_pitch", "left_wrist_yaw",
          "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
          "right_wrist_pitch", "right_wrist_yaw")


def _mirror_maps():
    """The joints under the court's mirror y -> -y: left and right swap; a roll or yaw joint (axis x or z) turns the
    other way, a pitch joint (axis y) the same way."""
    perm, sign = [], []
    for j in JOINTS:
        other = j.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        perm.append(JOINTS.index(other))
        sign.append(-1.0 if ("roll" in j or "yaw" in j) else 1.0)
    return np.array(perm), np.array(sign)


MIRROR_PERM, MIRROR_SIGN = _mirror_maps()


def robot_names(robots=None) -> list[str]:
    """The robots of a twin in the match's order (default all six)."""
    if robots is None:
        return list(ROBOTS)
    bad = [r for r in robots if r not in ROBOTS]
    if bad or not robots or len(set(robots)) != len(robots):
        raise ValueError(f"robots must be distinct names of {ROBOTS}")
    return [r for r in ROBOTS if r in robots]


def compose(robots=None) -> str:
    """The twin's MJCF text: the match model with these robots (default all six; the others' elements dropped)."""
    keep = set(robot_names(robots))
    drop = tuple(r + "_" for r in ROBOTS if r not in keep)
    root = ET.parse(seat_file("basketball_twin.xml")).getroot()
    if not drop:
        return ET.tostring(root, encoding="unicode")

    def named_after_dropped(el):
        return any(v.startswith(drop) for k, v in el.attrib.items() if k in ("name", "geom1", "geom2", "body1",
                                                                                "body2", "joint", "site", "objname"))

    def prune(parent):
        for ch in list(parent):
            if named_after_dropped(ch):
                parent.remove(ch)
            else:
                prune(ch)
    prune(root)
    return ET.tostring(root, encoding="unicode")


def chain_of(robots=None, sensing: bool = True):
    """The twin's execution chain: the seat robot's chain (/opt/ro/g1_basketball_chain.json, the match's) once per
    robot, the joints and motors named "<robot>_<joint>" (bodies/gpu/chain.py Chain); sensing False: the joint sensors
    off (comparisons only). Returns (the twin's chain, one robot's chain)."""
    from bodies.gpu.chain import ARRAYS, Chain
    c = Chain.from_json(seat_file("g1_basketball_chain.json"))
    rs = robot_names(robots)
    d = c.to_dict()
    d.pop("schema")
    R = len(rs)
    d["joints"] = [f"{r}_{j}" for r in rs for j in c.joints]
    d["actuators"] = [f"{r}_{a}" for r in rs for a in c.actuators]
    for k in ARRAYS:
        v = getattr(c, k)
        d[k] = None if v is None else np.tile(np.asarray(v, float), R)
    if c.envelope is not None:
        d["envelope"] = {f: np.tile(c.envelope[f], R) for f in c.envelope}
    d["sensing"] = None if (c.sensing is None or not sensing) else {f: np.tile(c.sensing[f], R) for f in c.sensing}
    d["agent"] = list(c.agent) * R
    d["gravity_comp"] = list(c.gravity_comp) * R
    d["prefix"] = ""
    d["source"] = f"{c.source}; once per robot ({', '.join(rs)})"
    return Chain(**d), c


def is_two_point(x, y):
    """A field goal's value by where the shooter's pelvis was at the release (court.is_two_point): outside the arc."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.where(np.abs(y) >= CT["arc_side_y"], True,
                   np.where(x <= CT["arc_side_x"], False, np.hypot(x, y) > CT["arc_r"]))
    return out


def in_court(x, y, margin: float = 0.0):
    """Inside the boundary lines (court.in_court: the lines are out of bounds)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return (CT["base_x"] + margin < x) & (x < CT["top_x"] - margin) & (np.abs(y) < CT["half_w"] - margin)


def check_ball_spots(team: str, r0: float, a0: float, yaw_off: float, jitter_xy) -> list[tuple]:
    """The match's check-ball formation (world.World._check_ball) for given draws: the holder (robot 1 of `team`) r0
    from the ring at angle a0 from the court's axis facing the ring + yaw_off; its mates on the wings; the other
    team's robot 1 guard_ahead in front of the holder, its mates between the ring and the wings; jitter_xy: 5 (dx, dy)
    for the mates, the holder's guard and its mates in that order. Returns [(robot, x, y, yaw)] in the match's order."""
    cb = RULES["check_ball"]
    other = "B" if team == "A" else "A"
    o = [f"{team}{i}" for i in (1, 2, 3)]
    dfn = [f"{other}{i}" for i in (1, 2, 3)]
    hx, hy = r0 * math.cos(a0), r0 * math.sin(a0)
    f = (r0 - cb["guard_ahead"]) / r0
    spots = list(zip(o[1:], cb["mates"])) + [(dfn[0], (hx * f, hy * f))] + list(zip(dfn[1:], cb["guards"]))
    out = [(o[0], hx, hy, math.atan2(-hy, -hx) + yaw_off)]
    for (r, (x, y)), (dx, dy) in zip(spots, jitter_xy):
        x, y = x + dx, y + dy
        face = math.atan2(-y, -x) if r[0] == team else math.atan2(hy - y, hx - x)
        out.append((r, x, y, face))
    return out
