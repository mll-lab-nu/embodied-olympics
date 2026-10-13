"""The players: five of the robot library's Unitree G1 (bodies/unitree_g1: MuJoCo Menagerie's model, its 29 motors on
the library's servo, its self-collision pairs; the legs walked by the walking policy WALKER), as MJCF.

Robot 0 bats; robots 1-4 field (1 pitches). The physics model is the same for every half-inning: the batting team
commands robot 0, the fielding team robots 1-4 (deviation D2).
- The batter's bat (a youth bat, D7) is a free body held by both hands: a `weld` to the left (bottom) hand at the knob,
  a `connect` from the right palm on the handle. Dropping the bat lets both go (the bat falls); the next plate
  appearance puts it back in the hands (world.py). Its self-collision pairs are planned with the bat in the left hand
  (bat_pairs), the right hand excluded (it wraps the handle).
- A fielder's left hand holds the scoop stick (D7, instead of a glove: a 0.7 m shaft and a lacrosse head of 0.25 x
  0.16 m, its pocket the site `<p>pocket`; catching and scooping: hands.py), its right hand is the Dex3-1 stand-in of basketball's D18 (a
  massless collision box of its size, the palm site `<p>right_palm`).
Contacts are set on the compiled model (scene.contact_bits); the XML's geoms of the sport are visual or neutral.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import xml.etree.ElementTree as ET

from bodies import load_body
from bodies import selfcollision as SC
from bodies.control.arbiter import layout

B = load_body("unitree_g1")
JOINTS = layout(B)[0]                        # the arbiter's order: legs (left, right), waist, left arm, right arm
WALKER = "agile"                             # the walking policy (rig walker=): AGILE drifts least standing (D6)
N = 5
BATTER, PITCHER, FIELDERS = 0, 1, (2, 3, 4)
DEFENCE = (PITCHER,) + FIELDERS
PELVIS_Z = 0.690                             # m: the pelvis standing on AGILE (it stands at 0.67-0.71 m)
HEAD_PITCH = 0.25                            # rad: the head cameras' tilt down (the library's default 0.6 looks at feet)
FALL_Z, FALL_TILT = 0.25, math.radians(60)   # fallen: the pelvis below FALL_Z, the trunk tilted beyond FALL_TILT, or
                                             # a body part other than a foot on the ground (a crouch: pelvis ~0.35 m)

PALM = (0.08, 0.0, 0.0)                      # the palm's centre in its wrist_yaw_link's frame
PALM_N = {"left": -1.0, "right": 1.0}        # the palm faces this way along the wrist frame's y (medially)
GRIP = (0.226139, -0.51305, 0.266377, 0.784018)   # the bat's frame in the left palm's (the bat along its -z)
BAT = {"length": 0.686, "mass": 0.454, "cm": 0.56,            # 27 in, 16 oz (drop -11), balance 0.56 L from the knob
       "r": {"handle": 0.0125, "taper": 0.019, "barrel": 0.0286},   # 2 1/4 in barrel (USA Baseball standard)
       "s": {"handle": (0.0, 0.30), "taper": (0.30, 0.43), "barrel": (0.43, 0.686)}, "m_taper": 0.08,
       "grip_left": 0.045, "grip_right": 0.135, "sweet_from_end": 0.15}
SWEET = BAT["length"] - BAT["sweet_from_end"]                 # m from the knob
GLOVE = {"shaft": (0.10, 0.80), "shaft_r": 0.012,             # the scoop stick in the left hand (D7: instead of the
         "head": (0.125, 0.08, 0.02), "mass": (0.18, 0.12),  # glove; a lacrosse stick): its shaft along the hand (wrist
         "pocket": (0.925, 0.0, 0.0), "pocket_r": 0.12}      # frame x), its head (0.25 x 0.16 m, half sizes; a men's
                                                             # lacrosse head's size), the pocket at its middle, its
                                                             # catching radius
SCOOP_REACH = (0.65, -0.1)      # m: standing, the middle of the ground the pocket reaches (forward, left of the pelvis)
CROUCHED_Z = 0.5                # m: a fielder whose pelvis is below this is crouched
HAND_BOX = {"size": (0.066, 0.034, 0.053), "centre": (0.10, 0.0, 0.0)}   # Dex3-1: 175 x 88 x 77 mm (half sizes ~)
GRIPPED = {"bodies": ["right_wrist_yaw_link", "bat"],          # names without the robot's prefix
           "reason": "the right (top) hand holds the handle (an equality connect at its palm): its hull wraps it"}
LEATHER, BAT_RGBA = "0.55 0.33 0.16 1", "0.78 0.6 0.38 1"
STICK = "0.25 0.25 0.28 1"
JERSEY = {BATTER: "0.13 0.22 0.5 1", PITCHER: "0.62 0.12 0.14 1"}   # the batter navy, the fielders red (by role:
JERSEY_PARTS = ("pelvis", "torso_link", "hip_roll", "hip_yaw", "knee")   # the model is the same every half-inning)
NONE = 'contype="0" conaffinity="0"'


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
    PITCHER: (0.0, 0.0, 0.0, 0.7955, 0.3025, 0.0888, 0.0568, -0.0511, -1.4012,
              0.186, 0.1959, -0.2659, 0.0725, 0.1813, -0.01, -0.7062, 0.0424)}

STANDS = {  # the stance a placed robot stands in, by role (calibrate.py stands: the walking policy's after STANDING
    #         steps standing): its legs' 12 joints, its pelvis's height and tilt (its quaternion without the yaw), and
    #         where standing moved it (x, y in its frame, heading)
    BATTER: {"legs": [-0.5691, -0.0993, -0.0998, 1.0378, -0.4942, -0.0151, -0.4929, -0.175, -0.0982, 1.0778,
                      -0.6013, 0.0555], "z": 0.704, "tilt": [0.99981, 0.01341, 0.01392, -0.00019],
             "moved": [-0.0335, 0.0015, 0.189]},
    PITCHER: {"legs": [-0.6401, 0.0143, -0.0368, 1.2091, -0.6348, -0.0353, -0.6441, -0.0069, 0.048, 1.2088,
                       -0.6307, 0.0371], "z": 0.6786, "tilt": [0.99946, 5e-05, 0.03278, -0.0],
              "moved": [-0.0306, 0.0008, -0.0083]}}


def prefix(i: int) -> str:
    return f"r{i}_"


def role(i: int) -> int:
    """Robot i's role: BATTER or PITCHER (fielders field like the pitcher)."""
    return BATTER if i == BATTER else PITCHER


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


def bat_body(p: str, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), free: bool = True) -> ET.Element:
    """Batter p's bat as a body (free: with its free joint), named <p>bat: its axis along the body's -z from the knob
    at z = grip_left (the left palm's point) downwards; sites at the knob, the right hand's grip, the sweet spot, the
    tip."""
    def z(s):                                                      # the bat's z of the point s from the knob
        return BAT["grip_left"] - s
    geoms = []
    for (name, (s0, s1)), mass in zip(BAT["s"].items(), _bat_masses()):
        r = BAT["r"][name]
        a0 = s0 + (r if s0 == 0.0 else 0.0)                          # the capsules' caps inside the bat's ends
        a1 = s1 - (r if s1 == BAT["length"] else 0.0)
        geoms.append(f'<geom name="{p}bat_{name}" type="capsule" fromto="0 0 {z(a0):.5f} 0 0 {z(a1):.5f}" '
                     f'size="{r}" mass="{mass:.5f}" rgba="{BAT_RGBA}" {NONE}/>')
    sites = "".join(f'<site name="{p}bat_{n}" pos="0 0 {z(s):.5f}" size="0.01"/>'
                    for n, s in (("knob", 0.0), ("rgrip", BAT["grip_right"]), ("sweet", SWEET),
                                 ("tip", BAT["length"])))
    joint = "<freejoint/>" if free else ""
    return ET.fromstring(f'<body name="{p}bat" pos="{fmt(pos)}" quat="{fmt(quat)}">{joint}{"".join(geoms)}{sites}'
                         '</body>')


def bat_equalities(p: str) -> list[ET.Element]:
    """The batter's hands on the bat: the left palm welded to it (GRIP), the right palm connected to the handle."""
    return [ET.fromstring(f'<weld name="{p}bat_left" body1="{p}left_wrist_yaw_link" body2="{p}bat" '
                          f'relpose="{fmt(PALM)} {fmt(GRIP)}" solref="0.002 1"/>'),
            ET.fromstring(f'<connect name="{p}bat_right" site1="{p}right_palm" site2="{p}bat_rgrip" '
                          'solref="0.004 1"/>')]


def glove(p: str) -> list[ET.Element]:
    """The scoop stick in the left hand (GLOVE): its shaft, its head (the geom `<p>glove`, contact bits as the hands')
    and the pocket's site."""
    x0, x1 = GLOVE["shaft"]
    ms, mh = GLOVE["mass"]
    return [ET.fromstring(f'<geom name="{p}stick" type="capsule" fromto="{x0} 0 0 {x1} 0 0" size="{GLOVE["shaft_r"]}" '
                          f'mass="{ms}" rgba="{STICK}" {NONE}/>'),
            ET.fromstring(f'<geom name="{p}glove" type="box" pos="{fmt(GLOVE["pocket"])}" '
                          f'size="{fmt(GLOVE["head"])}" mass="{mh}" rgba="{LEATHER}" {NONE}/>'),
            ET.fromstring(f'<site name="{p}pocket" pos="{fmt(GLOVE["pocket"])}" size="0.02"/>')]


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
    """The bat's self-collision pairs with its batter's body, planned on a copy with the bat in the left hand (the
    left hand holds it; the right hand wraps the handle: GRIPPED)."""
    t = copy.deepcopy(root)
    wb = t.find("worldbody")
    wb.remove(next(b for b in wb.findall("body") if b.get("name") == p + "bat"))
    hand = next(b for b in t.iter("body") if b.get("name") == p + "left_wrist_yaw_link")
    hand.append(bat_body(p, PALM, GRIP, free=False))
    return _implement_pairs(t, p, {f"{p}bat_{k}" for k in BAT["s"]}, "selfcol_bat", [GRIPPED])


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
    for el in glove(p):
        bodies[f"{p}left_wrist_yaw_link"].append(el)
    for el in throwing_hand(p):
        bodies[f"{p}right_wrist_yaw_link"].append(el)


def mount(root: ET.Element, i: int) -> None:
    """Robot i into the scene's tree (placed later: world.py), dressed, its implements' self-collision pairs added
    (the batter's bat must be in the tree already: scene.py)."""
    p = prefix(i)
    B.mount(root, p, (0.0, 0.0, 0.0), 0.0, hand=None, head_pitch=HEAD_PITCH)
    dress(root, p, i)
    eq = root.find("equality")
    if i == BATTER:
        SC.add_pairs(root, bat_pairs(root, p))
        for el in bat_equalities(p):
            eq.append(el)
    else:
        SC.add_pairs(root, _implement_pairs(root, p, {p + "stick", p + "glove", p + "hand"}, "selfcol_hands"))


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
        SC.add_pairs(root, _implement_pairs(root, "", {"stick", "glove", "hand"}, "selfcol_hands"))
    return ET.tostring(root, encoding="unicode")


def bat_pairs_rigid(root: ET.Element) -> SC.Plan:
    """bat_pairs of a tree whose bat is already in the left hand (no prefix)."""
    return _implement_pairs(root, "", {f"bat_{k}" for k in BAT["s"]}, "selfcol_bat", [GRIPPED])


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
