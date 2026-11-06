"""The robot of beach volleyball: the robot library's Unitree G1 (bodies/unitree_g1, no hand attachment: its rubber
hands), four in one model (every name prefixed r0_ .. r3_), each driven only through the library's joint-group arbiter
(bodies/control/arbiter.py) with FALCON (bodies/unitree_g1/falcon.py) as the walking policy of its legs. Added for the
sport:
  palm      a massless box over each rubber hand (the hand's own size), the surface that plays the ball (either face)
  contacts  robot k's collision geoms (the library's, its palms) get contact bit k: they touch the sand, the net and
            the other robots, never their own robot (the library keeps robots apart: contype 4 / conaffinity 0)
  accent    the torso in the team's colour (a mount parameter of the library)
  camera    the library's head camera (head_left) made the real G1's: the D435i's colour camera (69.4 x 42.5 deg)
            where Unitree's URDF puts it on the trunk, tilted 30 deg up (HEAD_PITCH; the real one looks 47.6 deg down)
/spec robot (spec()): the 29 joints in the arbiter's order (ranges, the speed and torque limits), the arm chains with
the palms (the planner's kinematics), the walking (sport.toml [spec] walking), the head camera in the trunk's frame.
"""
from __future__ import annotations

import copy
import math
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from bodies import load_body
from bodies import selfcollision as SC
from bodies.control.arbiter import layout
from bodies.unitree_g1.body import STAND_Z  # noqa: F401  (world.py: RB.STAND_Z)

# this sport's robot physics step (sport.toml [timing] physics_dt_s; the robot library's default, 1 ms, stays as it is):
# the library's G1 is shared by every sport in a process, so the sport steps a copy of it at its own physics step (as
# sports/badminton_g1/robot.py). The seat ships this file without sport.toml (sport.toml [seat] files): SEAT_PHYSICS_DT
# there, the same step (test_physics_step_declared)
SEAT_PHYSICS_DT = 0.002
_TOML = Path(__file__).resolve().parent / "sport.toml"
PHYSICS_DT = (float(tomllib.loads(_TOML.read_text())["timing"]["physics_dt_s"]) if _TOML.is_file()
              else SEAT_PHYSICS_DT)
B = copy.copy(load_body("unitree_g1"))
B.substeps = int(round(B.dt / PHYSICS_DT))         # robot physics substeps per 10 ms control step (2 ms: 5)
assert abs(B.substeps * PHYSICS_DT - B.dt) < 1e-12, "sport.toml physics_dt_s must divide the control step"
N = 4
PALM = {"left": (0.106, -0.010, 0.008), "right": (0.108, 0.009, 0.010)}   # the box centre in the wrist_yaw_link frame
PALM_HALF = (0.065, 0.026, 0.052)                  # x along the hand, y the palm's normal, z across the hand
ROBOT_MASK = (1 << N) - 1                          # contact bits 0..3: the robots; the sand and the net touch them all
FALL_Z = 0.45                                      # m: a pelvis lower than this has fallen
UPRIGHT = (0.6, math.radians(30))                  # standing again: the pelvis above 0.6 m, the trunk within 30 deg
HEAD_PITCH = -math.radians(30)                     # rad, + down: the head camera tilted 30 deg up (the user's decision
                                                   # of 2026-11-02, revision 23; level before: the receivers saw the
                                                   # serve in 40 % of the frames to the net, 30 deg up 90 %). The real
                                                   # G1's D435i looks 0.8308 rad down (URDF d435_joint): a deviation
D435I_POS = (0.0576235, 0.01753, 0.41987)          # m: the D435i on torso_link (Unitree g1_29dof.urdf d435_joint)
D435I_FOVY = 42.5                                  # deg: the D435i's colour camera, 69.4 x 42.5 (Intel's D435 brief)
CAMERA = "head_left"
JOINTS = layout(B)[0]                              # the arbiter's order: legs (left, right), waist, left arm, right arm
ARM_REST = list(B.decl["rest"]["other_arm"]) + list(B.decl["rest"]["arm"])     # left, right (the rig's arm: right)


def prefix(i: int) -> str:
    return f"r{i}_"


def add_palms(root: ET.Element, pre: str, robot: int | None = None) -> None:
    """Each hand's palm: a massless box geom (contact) and a site at its centre (kinematics), both <side>_palm. With
    robot k its contact bits as contact_bits gives them, in the XML: MuJoCo builds each body's collision tree when it
    compiles and leaves out the geoms whose contype and conaffinity are both 0, so bits set only after compiling never
    touch the sand, the net or another robot (only the explicit <pair>s). Without (the toolkit's model) 0 / 0."""
    bodies = {b.get("name"): b for b in root.find("worldbody").iter("body")}
    bits = (0, 0) if robot is None else (1 << robot, ROBOT_MASK & ~(1 << robot))
    for side, pos in PALM.items():
        link, at = bodies[f"{pre}{side}_wrist_yaw_link"], " ".join(map(str, pos))
        ET.SubElement(link, "geom", name=f"{pre}{side}_palm", type="box", pos=at, size=" ".join(map(str, PALM_HALF)),
                      rgba="0 0 0 0", contype=str(bits[0]), conaffinity=str(bits[1]), mass="0", group="3")
        ET.SubElement(link, "site", name=f"{pre}{side}_palm", pos=at, size="0.01", group="5")


def palm_pairs(root: ET.Element, pre: str, start: int) -> int:
    """The palms in the robot's self-collision (bodies/selfcollision.py): against its trunk, legs and other arm, as
    the arms' own links are; the library's plan, made from the XML before add_palms, leaves them out.
    Named on after the mount's pairs (<tag>_<start + k>), so the rig's Monitor records them too. The number added."""
    names = {f"{pre}left_palm", f"{pre}right_palm"}
    p = SC.plan(root, B.decl["self_collision"], prefix=pre,
                select=lambda a: a.get("name") in names or SC.is_collision_geom(a))
    con = root.find("contact")
    mine = [x for x in p.pairs if x[0] in names or x[1] in names]
    for k, (g1, g2, *_r) in enumerate(mine):
        ET.SubElement(con, "pair", name=f"{p.tag}_{start + k}", geom1=g1, geom2=g2, solref=SC.SOLREF)
    return len(mine)


def d435i(root: ET.Element, p: str) -> None:
    """The head camera of robot prefix p as the real G1's: the D435i where the URDF puts it, tilted HEAD_PITCH, its
    colour camera's field of view (the library's head_left: the depth camera's 58 deg, 3 cm off)."""
    b = next(b for b in root.iter("body") if b.get("name") == f"{p}head_cam")
    b.set("pos", " ".join(repr(x) for x in D435I_POS))
    b.set("quat", " ".join(repr(x) for x in (math.cos(HEAD_PITCH / 2), 0.0, math.sin(HEAD_PITCH / 2), 0.0)))
    c = next(c for c in b.iter("camera") if c.get("name") == f"{p}{CAMERA}")
    c.set("pos", "0 0 0")
    c.set("fovy", repr(D435I_FOVY))


def mount(root: ET.Element, i: int, accent) -> None:
    """Robot i into the scene's XML tree (placed later: World.place) with its palms, self-collision on (the robot
    library's pairs and the palms')."""
    got = B.mount(root, prefix(i), (0.0, 0.0, 0.0), 0.0, hand=None, accent=accent, head_pitch=HEAD_PITCH)
    d435i(root, prefix(i))
    add_palms(root, prefix(i), i)
    palm_pairs(root, prefix(i), got["selfcol_pairs"])


def robot_only_xml(meshes: bool = True) -> str:
    """One G1 alone (floating base, standing at the origin) with its palms and the sport's camera tilt; without meshes
    (the low level's toolkit model: kinematics, masses and inertias are the bodies' own, no mesh file needed) its mesh
    geoms (looks, and the collision hulls) left out."""
    root = ET.fromstring(B.robot_only_xml(hand=None, fixed_base=False, self_collision=meshes))   # (the pairs name
                                                                                                # mesh geoms)
    d435i(root, "")
    add_palms(root, "")
    if meshes:
        palm_pairs(root, "", len(root.find("contact")))
    if not meshes:
        for parent in list(root.iter()):
            for g in [c for c in parent if c.tag == "geom" and (c.get("mesh") or c.get("type") == "mesh")]:
                parent.remove(g)
        for asset in root.iter("asset"):
            for mesh in asset.findall("mesh"):
                asset.remove(mesh)
        for d in root.iter("default"):                       # the classes' mesh geoms
            for g in d.findall("geom"):
                if g.get("type") == "mesh":
                    del g.attrib["type"]
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def arm_chain(m) -> dict:
    """Each arm's kinematic chain from the torso (torso_link's frame): per link its offset (pos, quat) from the parent
    at zero angles, its joint axis and range; then the palm box (centre, half sizes; its normal is the link's y)."""
    out = {}
    for side in ("left", "right"):
        links = []
        for j in JOINTS[15:22] if side == "left" else JOINTS[22:]:
            jid = m.joint(j).id
            b = m.jnt_bodyid[jid]
            links.append({"joint": j, "pos": [round(float(x), 6) for x in m.body_pos[b]],
                          "quat": [round(float(x), 6) for x in m.body_quat[b]],
                          "axis": [round(float(x), 6) for x in m.jnt_axis[jid]],
                          "range": [round(float(x), 6) for x in m.jnt_range[jid]]})
        out[side] = {"links": links, "palm_pos": list(PALM[side]), "palm_half": list(PALM_HALF), "palm_normal": "y"}
    return out


def head_camera(m, d) -> dict:
    """The head camera in the trunk's frame (torso_link: x forward, z up): position, viewing direction, image up."""
    c, t = m.camera(CAMERA).id, m.body("torso_link").id
    Rt, Rc = d.xmat[t].reshape(3, 3), d.cam_xmat[c].reshape(3, 3)
    r = lambda v: [round(float(x), 5) for x in v]
    return {"pos_in_trunk_m": r(Rt.T @ (d.cam_xpos[c] - d.xpos[t])), "forward_in_trunk": r(Rt.T @ -Rc[:, 2]),
            "up_in_trunk": r(Rt.T @ Rc[:, 1]), "fovy_deg": float(m.cam_fovy[c])}


KEEP_OUT = {"torso": ("torso_link",), "pelvis": ("pelvis",),            # the arms stay out of these (no self-
            "left_thigh": ("left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link"),          # collision)
            "right_thigh": ("right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link")}


def stand(walker: str) -> list:
    """A standing robot's 29 targets with that walking policy (its legs' and waist's stance), the arms at rest."""
    if walker == "agile":
        from bodies.unitree_g1.agile import Agile
        return [float(x) for x in Agile(B.decl).default] + [0.0, 0.0, 0.0] + ARM_REST
    falcon = (B.decl.get("walk") or {}).get("falcon")       # (the seat's practice copy holds no walker files: the body's
    if falcon is None:                                      # [legs] stance, FALCON's default_angles' same numbers, waist 0)
        return [float(x) for x in B.decl["legs"]["stance"]] + [0.0, 0.0, 0.0] + ARM_REST
    return list(falcon["default_angles"][:15]) + ARM_REST


def keep_out(m, standing) -> dict:
    """Per part of KEEP_OUT, the box about its collision meshes (their vertices) in torso_link's frame, the robot
    standing (standing: stand's targets): [[x0, x1], [y0, y1], [z0, z1]] (m)."""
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
        out[part] = [[round(float(lo), 4), round(float(hi), 4)] for lo, hi in zip(p.min(0), p.max(0))]
    return out


def reach(m, standing, samples: int = 4000) -> list:
    """Where the left palm's centre can be (the right one's: y mirrored), in torso_link's frame, the robot standing:
    per 0.1 m band of height, the forward (x) and left (y) ranges over arm postures sampled within the joint ranges
    with the palm outside keep_out. [{z: [lo, hi], x: [min, max], y: [min, max]}] (m)."""
    d = mujoco.MjData(m)
    qadr = [m.jnt_qposadr[m.joint(j).id] for j in JOINTS]
    d.qpos[qadr] = standing
    arm = [k for k, j in enumerate(JOINTS) if j.startswith(("left_shoulder", "left_elbow", "left_wrist"))]
    lo, hi = m.jnt_range[[m.joint(JOINTS[k]).id for k in arm]].T
    site, t = m.site("left_palm").id, m.body("torso_link").id
    boxes = [np.array(b) for b in keep_out(m, standing).values()]
    pts = []
    for q in np.random.default_rng(0).uniform(lo, hi, (samples, len(arm))):
        d.qpos[[qadr[k] for k in arm]] = q
        mujoco.mj_kinematics(m, d)
        x = (d.site_xpos[site] - d.xpos[t]) @ d.xmat[t].reshape(3, 3)
        if all(((x < b[:, 0]) | (x > b[:, 1])).any() for b in boxes):
            pts.append(x)
    p = np.array(pts)
    out = []
    for z0 in np.arange(-0.6, 0.9, 0.1):
        band = p[(p[:, 2] >= z0) & (p[:, 2] < z0 + 0.1)]
        if len(band):
            out.append({"z": [round(float(z0), 2) + 0.0, round(float(z0) + 0.1, 2) + 0.0],
                        "x": [round(float(band[:, 0].min()), 2), round(float(band[:, 0].max()), 2)],
                        "y": [round(float(band[:, 1].min()), 2), round(float(band[:, 1].max()), 2)]})
    return out


def spec(walking, walker: str) -> dict:
    """/spec robot: the G1 of the robot library as this sport mounts it, standing as that walking policy has it."""
    m = mujoco.MjModel.from_xml_string(robot_only_xml())
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    L, standing = B.decl["limits"], stand(walker)
    speed = [L["leg"]["speed_rad_s"][k % 6] for k in range(12)] + L["waist"]["speed_rad_s"] + \
        L["arm"]["speed_rad_s"] * 2
    joints = [{"name": j, "range": [round(float(x), 6) for x in m.jnt_range[m.joint(j).id]], "speed_rad_s": s,
               "torque_nm": float(m.actuator_ctrlrange[m.actuator(f"m_{j}").id, 1])} for j, s in zip(JOINTS, speed)]
    return {"robot": f"Unitree G1, 29 DOF: the robot library's bodies/{B.name} (revision {B.revision})",
            "geometry": {"height_m": B.decl["body"]["height_m"], "mass_kg": B.decl["body"]["mass_kg"]},
            "joints": joints, "stand": standing, "arm_chain": arm_chain(m), "keep_out": keep_out(m, standing),
            "reach": reach(m, standing),
            "walking": walking,
            "head_camera": head_camera(m, d)}


def contact_bits(m, n: int = N) -> None:
    """Robot k's collision geoms (the library's and its palms; not the kick's strike boxes) get contact bit k: they
    touch the other robots and whatever has the robots' bits (the sand, the net), never their own robot."""
    for k in range(n):
        bit, root = 1 << k, m.body(f"{prefix(k)}pelvis").id
        palms = {f"{prefix(k)}left_palm", f"{prefix(k)}right_palm"}
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] != root:
                continue
            palm = m.geom(g).name in palms
            if not palm and m.geom_conaffinity[g] == 0 and m.geom_contype[g] in (0, 8):
                m.geom_contype[g] = 0                       # visual, or a kick strike box (no kick here): off
                continue
            m.geom_contype[g], m.geom_conaffinity[g] = bit, ROBOT_MASK & ~bit
    body_bits(m)


def body_bits(m) -> None:
    """Each body's contype / conaffinity again as its geoms' (bitwise or): MuJoCo sums them per body when it compiles
    and skips a pair of bodies whose sums do not match before it looks at their geoms."""
    for b in range(m.nbody):
        geoms = slice(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
        m.body_contype[b] = np.bitwise_or.reduce(m.geom_contype[geoms]) if m.body_geomnum[b] else 0
        m.body_conaffinity[b] = np.bitwise_or.reduce(m.geom_conaffinity[geoms]) if m.body_geomnum[b] else 0


if __name__ == "__main__":                                   # the low level's toolkit model (seat/g1_robot_only.xml)
    from pathlib import Path
    out = Path(__file__).resolve().parent / "seat" / "g1_robot_only.xml"
    out.write_text(robot_only_xml(meshes=False))
    print(out)
