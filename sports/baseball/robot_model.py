"""The players' model (the seat's /opt/ro/sim/robot_model.py: the robot model builder, no platform knowledge): nine of
the robot library's Unitree G1 (bodies/unitree_g1: MuJoCo Menagerie's model, its 29 motors on the library's servo, its
self-collision pairs) as MJCF, with the sport's equipment.

Five a side (deviation D2). The physics model is the same every half-inning: robots DEFENCE are the fielding side's
(the pitcher, the catcher, the first baseman, the shortstop, the centre fielder: each a youth glove on the left hand
and the Dex3-1 throwing hand on the right), robots OFFENCE the batting side's slots (the batter with the bat and up to
three runners). Robot 0 is an offence slot and robot 1 the pitcher, so that the small worlds of the calibrations (the
first n robots: the batter, then the pitcher, then the fielders) are the match's robots.
- The bat (a youth bat, D7) is a free body held by both hands of the slot that bats: a `weld` to its left (bottom)
  hand at the knob, a `connect` from its right palm on the handle (one pair of equalities per offence slot, the
  batter's active). Its self-collision pairs with each offence slot are planned with the bat in that slot's left hand
  (bat_pairs), the right hand excluded (it wraps the handle).
- A fielder's left hand wears a youth glove (D7: a body welded to the wrist over the robot's own hand: its leather
  back, thumb and finger walls and web round a pocket open on the palm's side, the site `<p>pocket` at its middle, its
  z the opening's normal), its right hand is the Dex3-1 stand-in of basketball's D18 (a massless collision box of its
  size, the palm site `<p>right_palm`).
Contacts are set on the compiled model (the match's scene.contact_bits; robot_sim.contact_bits alone); the XML's geoms
of the sport are visual or neutral. The simulator's placing knowledge (the stances, the ready and set poses) is
robots.py's, not here.
"""
from __future__ import annotations

import copy
import copy
import dataclasses
import math
import xml.etree.ElementTree as ET

from bodies import load_body
from bodies import selfcollision as SC
from bodies.control.arbiter import layout

B = load_body("unitree_g1")
PHYS_S, CONE = 0.002, "elliptic"             # the match's physics step (s) and friction cone (the release's: simplify.py,
                                             # the user's decision of 2026-11-01): the seat's models and robot_sim
CTRL_S = 0.02                                # s: the match's control step, one plan row a step (simplify.py's default)
_LL0 = copy.deepcopy(B.decl["lowlevel"])     # body.toml's [lowlevel]: its step counts of row_dt_s (10 ms) each


def set_control_step(dt: float):
    """Every rig's arbiter at control steps of dt s (one plan row a step, held over it): body.toml's [lowlevel] step
    counts (of its row_dt_s) kept in seconds: a plan at most every 20 ms, the legs' handover blend 0.3 s, its stability
    window 0.4 s and its timeout 2 s (bodies/control/arbiter.py); max_rows stays a count of rows."""
    LL, f = B.decl["lowlevel"], float(_LL0["row_dt_s"]) / dt
    B.dt = LL["row_dt_s"] = dt
    LL["min_plan_interval_steps"] = max(1, round(_LL0["min_plan_interval_steps"] * f))
    for k in ("blend_steps", "stable_window", "timeout_steps"):
        LL["handover"][k] = max(1, round(_LL0["handover"][k] * f))


set_control_step(CTRL_S)
JOINTS = layout(B)[0]                        # the arbiter's order: legs (left, right), waist, left arm, right arm
N = 9
BATTER, PITCHER, FIELDERS, CATCHER = 0, 1, (2, 3, 4), 5   # robot 0: the first offence slot (the batter of the small
OFFENCE = (BATTER, 6, 7, 8)                              # worlds); FIELDERS: first, short, centre (stationed: align)
DEFENCE = (PITCHER, *FIELDERS, CATCHER)
POSITIONS = {PITCHER: "pitcher", CATCHER: "catcher", 2: "first", 3: "short", 4: "centre"}   # the fielding entities
HEAD_PITCH = 0.25                            # rad: the head cameras' tilt down (the library's default 0.6 looks at feet)
D435I_POS = (0.0576235, 0.01753, 0.41987)    # m: the players' head camera (match.head_camera): the real G1's D435i on
                                             # torso_link (Unitree g1_29dof.urdf d435_joint), mounted level
D435I_FOVY = 42.5                            # deg: its colour camera's vertical field of view (69.4 x 42.5 deg)
PALM = (0.08, 0.0, 0.0)                      # the palm's centre in its wrist_yaw_link's frame
PALM_N = {"left": -1.0, "right": 1.0}        # the palm faces this way along the wrist frame's y (medially)
GRIP = (0.226139, -0.51305, 0.266377, 0.784018)   # the bat's frame in the left palm's (the bat along its -z)
BAT = {"length": 0.686, "mass": 0.454, "cm": 0.56,            # 27 in, 16 oz (drop -11), balance 0.56 L from the knob
       "r": {"handle": 0.0125, "taper": 0.019, "barrel": 0.0286},   # 2 1/4 in barrel (USA Baseball standard)
       "s": {"handle": (0.0, 0.30), "taper": (0.30, 0.43), "barrel": (0.43, 0.686)}, "m_taper": 0.08,
       "grip_left": 0.045, "grip_right": 0.135, "sweet_from_end": 0.15}
SWEET = BAT["length"] - BAT["sweet_from_end"]                 # m from the knob
GLOVE = {   # the youth glove on the left hand (D7), in its wrist link's frame (x along the hand, the palm towards -y):
    # (name, centre, half sizes, kg): 0.40 kg in all (youth leather gloves of 10.5-11.5 in: about 0.35-0.45 kg)
    "parts": (("glove_back", (0.12, -0.027, 0.0), (0.115, 0.006, 0.085), 0.22),       # over the palm, 0.23 x 0.17 m
              ("glove_fingers", (0.13, -0.065, -0.085), (0.105, 0.035, 0.008), 0.07),
              ("glove_thumb", (0.10, -0.065, 0.085), (0.08, 0.035, 0.008), 0.06),
              ("glove_web", (0.235, -0.065, 0.0), (0.008, 0.035, 0.07), 0.05)),
    "pocket": (0.17, -0.072, 0.0),          # the pocket's middle, at the web's foot (where a glove catches; with
                                            # the fingers down on the ground, a hand's width up): a ball there
                                            # touches no wall
    "normal": (0.7071068, 0.7071068, 0.0, 0.0)}   # the pocket site's frame: its z = the wrist's -y, out of the opening
HAND_BOX = {"size": (0.066, 0.034, 0.053), "centre": (0.10, 0.0, 0.0)}   # Dex3-1: 175 x 88 x 77 mm (half sizes ~)
GRIPPED = {"bodies": ["right_wrist_yaw_link", "bat"],          # names without the robot's prefix
           "reason": "the right (top) hand holds the handle (an equality connect at its palm): its hull wraps it"}
TAKES = {"bodies": ["right_wrist_yaw_link", "glove"],
         "reason": "the throwing hand reaches into the glove to take the ball (the set position, hands.TRANSFER_R)"}
BAT_RGBA = "0.7 0.53 0.33 1"
JERSEY = {BATTER: "0.13 0.22 0.5 1", PITCHER: "0.62 0.12 0.14 1"}   # the offence navy, the defence red (by role:
JERSEY_PARTS = ("pelvis", "torso_link", "hip_roll", "hip_yaw", "knee",   # the model is the same every half-inning)
                "shoulder")                                             # the sleeves
NONE = 'contype="0" conaffinity="0"'
LEATHER, LACE, POCKET_RGBA = "0.64 0.42 0.22 1", "0.36 0.21 0.10 1", "0.55 0.35 0.18 1"   # saddle tan
GLOVE_LOOKS = (   # the glove as seen (no contact, no mass; its leather parts themselves unseen), in GLOVE's frame: a
    # youth fielder's glove about 26 cm from the heel to the finger tips: the palm's thin shell and the pocket's darker
    # leather, the back over the hand with four finger stalls, the little-finger side and the thumb, the web, the heel's
    # roll, the binding along the opening and the web's laces
    ('type="ellipsoid" pos="0.125 -0.028 0" size="0.125 0.012 0.092"', LEATHER),
    ('type="ellipsoid" pos="0.13 -0.041 0" size="0.085 0.006 0.06"', POCKET_RGBA),
    ('type="ellipsoid" pos="0.09 0 0" size="0.09 0.024 0.085"', LEATHER),
    *((f'type="capsule" fromto="0.06 0.002 {z} 0.22 0.002 {z}" size="0.017"', LEATHER)
      for z in (-0.06, -0.02, 0.02, 0.06)),
    ('type="ellipsoid" pos="0.125 -0.058 -0.082" size="0.115 0.045 0.02"', LEATHER),
    ('type="ellipsoid" pos="0.095 -0.058 0.082" size="0.09 0.045 0.02"', LEATHER),
    ('type="ellipsoid" pos="0.235 -0.06 0" size="0.016 0.045 0.08"', LEATHER),
    ('type="capsule" fromto="0.008 -0.03 -0.08 0.008 -0.03 0.08" size="0.016"', LEATHER),
    ('type="capsule" fromto="0.035 -0.1 -0.082 0.225 -0.1 -0.082" size="0.005"', LACE),
    ('type="capsule" fromto="0.03 -0.1 0.082 0.17 -0.1 0.082" size="0.005"', LACE),
    ('type="capsule" fromto="0.235 -0.102 -0.07 0.235 -0.102 0.07" size="0.005"', LACE),
    *((f'type="capsule" fromto="0.251 {y} -0.065 0.251 {y} 0.065" size="0.003"', LACE)
      for y in (-0.04, -0.062, -0.084)))


def prefix(i: int) -> str:
    return f"r{i}_"


def role(i: int) -> int:
    """Robot i's role: BATTER (an offence slot: no glove; the bat while it bats) or PITCHER (a defence robot: the glove
    and the throwing hand; the fielders and the catcher field like the pitcher)."""
    return BATTER if i in OFFENCE else PITCHER


def tool_tag(i: int) -> str:
    """The tag of robot i's implement's self-collision pairs (after its prefix)."""
    return "selfcol_bat" if role(i) == BATTER else "selfcol_hands"


def fmt(v) -> str:
    return " ".join(f"{x:.7g}" for x in v)


def _bat_masses() -> tuple[float, float, float]:
    """Handle, taper and barrel masses putting the centre of mass BAT["cm"] of the length from the knob."""
    s, mt = BAT["s"], BAT["m_taper"]
    c = [0.5 * sum(s[k]) for k in ("handle", "taper", "barrel")]
    rest = BAT["mass"] - mt
    mb = (BAT["cm"] * BAT["length"] * BAT["mass"] - mt * c[1] - rest * c[0]) / (c[2] - c[0])
    return rest - mb, mt, mb


def bat_body(p: str, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), free: bool = True,
             parts: str | None = None) -> ET.Element:
    """The bat as a body (free: with its free joint), named <p>bat, its geoms and sites <parts>bat_* (default p): its
    axis along the body's -z from the knob at z = grip_left (the left palm's point) downwards; sites at the knob, the
    right hand's grip, the sweet spot, the tip."""
    q = p if parts is None else parts
    def z(s):                                                      # the bat's z of the point s from the knob
        return BAT["grip_left"] - s
    geoms = []
    for (name, (s0, s1)), mass in zip(BAT["s"].items(), _bat_masses()):
        r = BAT["r"][name]
        a0 = s0 + (r if s0 == 0.0 else 0.0)                          # the capsules' caps inside the bat's ends
        a1 = s1 - (r if s1 == BAT["length"] else 0.0)
        geoms.append(f'<geom name="{q}bat_{name}" type="capsule" fromto="0 0 {z(a0):.5f} 0 0 {z(a1):.5f}" '
                     f'size="{r}" mass="{mass:.5f}" rgba="{BAT_RGBA}" {NONE}/>')
    sites = "".join(f'<site name="{q}bat_{n}" pos="0 0 {z(s):.5f}" size="0.01"/>'
                    for n, s in (("knob", 0.0), ("rgrip", BAT["grip_right"]), ("sweet", SWEET),
                                 ("tip", BAT["length"])))
    joint = "<freejoint/>" if free else ""
    return ET.fromstring(f'<body name="{p}bat" pos="{fmt(pos)}" quat="{fmt(quat)}">{joint}{"".join(geoms)}{sites}'
                         '</body>')


BAT_P = "r0_"                                # the bat's own prefix: the match's bat is r0_bat (robot 0's)


def bat_equalities(p: str, active: bool = True) -> list[ET.Element]:
    """Offence slot p's hands on the bat: the left palm welded to it (GRIP), the right palm connected to the handle
    (inactive unless the slot bats)."""
    on = "" if active else ' active="false"'
    return [ET.fromstring(f'<weld name="{p}bat_left" body1="{p}left_wrist_yaw_link" body2="{BAT_P}bat" '
                          f'relpose="{fmt(PALM)} {fmt(GRIP)}" solref="0.002 1"{on}/>'),
            ET.fromstring(f'<connect name="{p}bat_right" site1="{p}right_palm" site2="{BAT_P}bat_rgrip" '
                          f'solref="0.004 1"{on}/>')]


def glove(p: str) -> ET.Element:
    """The glove (GLOVE) as a body welded to the left wrist link (a child without a joint): its leather parts (geoms
    `<p>glove_*`, contact bits set by scene.contact_bits: they meet the ball), its looks (GLOVE_LOOKS) and the pocket's
    site."""
    body = ET.fromstring(f'<body name="{p}glove"/>')
    for name, pos, size, mass in GLOVE["parts"]:
        body.append(ET.fromstring(f'<geom name="{p}{name}" type="box" pos="{fmt(pos)}" size="{fmt(size)}" '
                                  f'mass="{mass}" rgba="0 0 0 0" {NONE}/>'))      # seen as GLOVE_LOOKS
    for look, rgba in GLOVE_LOOKS:
        body.append(ET.fromstring(f'<geom {look} rgba="{rgba}" density="0" {NONE}/>'))
    body.append(ET.fromstring(f'<site name="{p}pocket" pos="{fmt(GLOVE["pocket"])}" quat="{fmt(GLOVE["normal"])}" '
                              'size="0.02"/>'))
    return body


GLOVE_GEOMS = tuple(name for name, *_ in GLOVE["parts"])


def throwing_hand(p: str) -> list[ET.Element]:
    """The right hand: the Dex3-1-sized box (massless) and the palm's site."""
    return [ET.fromstring(f'<geom name="{p}hand" type="box" pos="{fmt(HAND_BOX["centre"])}" '
                          f'size="{fmt(HAND_BOX["size"])}" mass="0" rgba="0.2 0.2 0.22 1" {NONE}/>')]


def _implement_pairs(root: ET.Element, p: str, names: set, tag: str, exclude=()) -> SC.Plan:
    decl = {**B.decl["self_collision"]}
    decl["exclude"] = [*decl.get("exclude", []), *exclude]
    full = SC.plan(root, decl, prefix=p, select=lambda a: SC.is_collision_geom(a) or a.get("name") in names)
    return dataclasses.replace(full, tag=p + tag, pairs=[x for x in full.pairs if names & set(x[:2])])


def bat_pairs(root: ET.Element, p: str) -> SC.Plan:
    """The bat's self-collision pairs with offence slot p's body, planned on a copy with the bat in its left hand (the
    left hand holds it; the right hand wraps the handle: GRIPPED); the pairs name the match's bat (<BAT_P>bat_*)."""
    t = copy.deepcopy(root)
    wb = t.find("worldbody")
    wb.remove(next(b for b in wb.findall("body") if b.get("name") == BAT_P + "bat"))
    hand = next(b for b in t.iter("body") if b.get("name") == p + "left_wrist_yaw_link")
    hand.append(bat_body(p, PALM, GRIP, free=False, parts=BAT_P))
    return _implement_pairs(t, p, {f"{BAT_P}bat_{k}" for k in BAT["s"]}, "selfcol_bat", [GRIPPED])


def dress(root: ET.Element, p: str, i: int) -> None:
    """Player p's colours (its role's jersey on the trunk and thighs; nothing white: the ball is) and attachments:
    palm sites; a fielder's glove and throwing hand."""
    bodies = {b.get("name"): b for b in root.iter("body") if (b.get("name") or "").startswith(p)}
    for name, b in bodies.items():
        if any(k in name for k in JERSEY_PARTS):
            for g in b.findall("geom"):
                if g.get("class") == f"{p}g1_visual" and g.get("material") != f"{p}g1_m_black" and \
                        "logo" not in (g.get("mesh") or ""):
                    g.attrib.pop("material", None)
                    g.set("rgba", JERSEY[role(i)])
    for side in ("left", "right"):
        ET.SubElement(bodies[f"{p}{side}_wrist_yaw_link"], "site", name=f"{p}{side}_palm", pos=fmt(PALM), size="0.01")
    if role(i) == BATTER:
        return
    bodies[f"{p}left_wrist_yaw_link"].append(glove(p))
    for el in throwing_hand(p):
        bodies[f"{p}right_wrist_yaw_link"].append(el)


def mount(root: ET.Element, i: int) -> None:
    """Robot i into the scene's tree (placed later: world.py), dressed, its implements' self-collision pairs added
    (the batter's bat must be in the tree already: scene.py)."""
    p = prefix(i)
    B.mount(root, p, (0.0, 0.0, 0.0), 0.0, hand=None, head_pitch=HEAD_PITCH)
    dress(root, p, i)
    eq = root.find("equality")
    if role(i) == BATTER:
        SC.add_pairs(root, bat_pairs(root, p))
        for el in bat_equalities(p, active=i == BATTER):
            eq.append(el)
    else:
        SC.add_pairs(root, _implement_pairs(root, p, {p + g for g in (*GLOVE_GEOMS, "hand")}, "selfcol_hands", [TAKES]))


def ik_xml(r: int) -> str:
    """A robot of role r alone with a free base (the library's IK model: bodies/control/kinematics.py), dressed, the
    batter's bat rigid in its left hand."""
    root = ET.fromstring(B.robot_only_xml(hand=None, fixed_base=False))
    dress(root, "", r)
    if r == BATTER:
        hand = next(b for b in root.iter("body") if b.get("name") == "left_wrist_yaw_link")
        hand.append(bat_body("", PALM, GRIP, free=False))
        SC.add_pairs(root, bat_pairs_rigid(root))
    else:
        SC.add_pairs(root, _implement_pairs(root, "", {*GLOVE_GEOMS, "hand"}, "selfcol_hands", [TAKES]))
    return ET.tostring(root, encoding="unicode")


def bat_pairs_rigid(root: ET.Element) -> SC.Plan:
    """bat_pairs of a tree whose bat is already in the left hand (no prefix)."""
    return _implement_pairs(root, "", {f"bat_{k}" for k in BAT["s"]}, "selfcol_bat", [GRIPPED])


SEAT_MODELS = {BATTER: "g1_batter.xml", PITCHER: "g1_fielder.xml"}   # the low level's toolkit models (seat/)


def robot_only_xml(r: int) -> str:
    """A robot of role r alone, floating base, standing at the origin, as this sport mounts it (dressed: the batter's
    bat rigid in its left hand, a fielder's glove and throwing hand; the palm and pocket sites; the head camera
    the players' D435i), without meshes: the low level's toolkit model (seat/, SEAT_MODELS) for the kinematics
    library (bodies/control/kinematics.py): the joints, the bodies' masses and inertias (the implements' included),
    no mesh file needed (the mesh geoms, looks and collision hulls, and the self-collision pairs naming them, left
    out)."""
    root = ET.fromstring(B.robot_only_xml(hand=None, fixed_base=False, self_collision=False,
                                          option={"timestep": f"{PHYS_S}", "integrator": "implicitfast", "cone": CONE}))
    b = next(b for b in root.iter("body") if b.get("name") == "head_cam")
    b.set("pos", fmt(D435I_POS))
    b.set("quat", "1 0 0 0")
    c = next(c for c in b.iter("camera") if c.get("name") == "head_left")
    c.set("pos", "0 0 0")
    c.set("fovy", fmt((D435I_FOVY,)))
    dress(root, "", r)
    if r == BATTER:
        hand = next(b for b in root.iter("body") if b.get("name") == "left_wrist_yaw_link")
        hand.append(bat_body("", PALM, GRIP, free=False))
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
    root.set("model", f"baseball_g1_{'batter' if r == BATTER else 'fielder'}")
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def static_leg_torques(r: int, q, mu: float = 0.6) -> list[float]:
    """The 12 leg torques (N m, the joints' order) that hold a robot of role r still at the 29 joints q, standing
    flat-footed on its soles (the pelvis pitched by the left leg's hip, knee and ankle pitch sum, so that the soles
    are flat): the robot's weight (robot_only_xml: the implements' included) balanced by the ground forces of least
    norm at the soles' 8 contact spheres inside the friction cone (mu), the rest by the joints. What the platform feeds
    forward to hold a placed stance (/spec open_control placing); numpy and MuJoCo only."""
    import mujoco
    import numpy as np
    m = mujoco.MjModel.from_xml_string(robot_only_xml(r))
    d = mujoco.MjData(m)
    jid = [m.joint(n).id for n in JOINTS]
    qadr, vadr = np.array([m.jnt_qposadr[j] for j in jid]), np.array([m.jnt_dofadr[j] for j in jid])
    q = np.asarray(q, float)
    pitch = -(q[0] + q[3] + q[4])
    spheres = [(b, g) for b in (m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")) for g in range(m.ngeom)
               if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    d.qpos[0:7] = (0.0, 0.0, 1.0, math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0)
    d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d)
    d.qpos[2] = 1.0 - min(d.geom_xpos[g][2] - m.geom_size[g][0] for _, g in spheres)
    mujoco.mj_forward(m, d)
    dofs = np.r_[0:6, vadr]
    g = d.qfrc_bias[dofs].copy()
    J = []
    for b, gid in spheres:
        jp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, None, d.geom_xpos[gid] - [0.0, 0.0, m.geom_size[gid][0]], b)
        J.append(jp[:, dofs])
    J = np.vstack(J)
    A = J[:, :6].T
    f = np.linalg.lstsq(A, g[:6], rcond=None)[0]
    for _ in range(50):                       # into the friction cone, re-balanced on the base
        F3 = f.reshape(-1, 3)
        F3[:, 2] = np.maximum(F3[:, 2], 0.0)
        t = np.linalg.norm(F3[:, :2], axis=1)
        F3[:, :2] *= np.where(t > mu * F3[:, 2], mu * F3[:, 2] / np.maximum(t, 1e-9), 1.0)[:, None]
        f = F3.ravel()
        f = f + np.linalg.lstsq(A, g[:6] - A @ f, rcond=None)[0]
    return [float(x) for x in (g[6:] - J[:, 6:].T @ f)[:12]]


if __name__ == "__main__":                                   # the low level's toolkit models (seat/g1_*.xml)
    from pathlib import Path
    for r, name in SEAT_MODELS.items():
        out = Path(__file__).resolve().parent / "seat" / name
        out.write_text(robot_only_xml(r))
        print(out)
