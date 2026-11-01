"""The MJCF of the match: the ground, the fence and the backstop net (the physical field), the ball, the bat and the
nine players (robots.py: five defence robots, four offence slots); the field's looks (markings, stands, boards: scenery.py) are visual geoms only. The same text is the
physics model (world.py) and the renderers' scene (Sport.scene).

Contacts are set on the compiled model (contact_bits), every geom's bits by what it is: robot k's collision geoms bit k
(they meet the other robots, the ground, the ball, the walls and the bat, never their own robot: its self-collision
pairs are explicit), its glove's parts HANDS (they meet the other robots, the ground, the walls and the ball: soft
leather, the default contact; catching and holding are hands.py) and its throwing hand's box HANDS (not the ball:
holding is hands.py), the ground FLOOR, the ball BALL, the fence and the net WALL, the bat BAT (it meets the ground and
the walls; the ball off the bat is ball.impact). The ball's bounces off the ground, the fence and the net are explicit
pairs with their restitution.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import ball as BL
import field as F
import robots as R
import scenery

H = 0.001                                         # s: the physics step
ROBOTS = (1 << R.N) - 1                           # bits 0..8: the robots
FLOOR, BALL, WALL, BAT, HANDS = (1 << k for k in range(R.N, R.N + 5))
# the ball's bounces on the ground fitted to natural turfgrass (Brosnan, McNitt & Schlossberg 2007, J. Test. Eval. 35(6),
# "Pennbounce": the speed kept by a ball at 40.2 / 31.0 m/s and 0.44 / 0.61 rad below level, 0.41-0.45 / 0.27-0.29 /
# 0.43-0.46 / 0.35-0.37): nominal restitution 0.25 and friction 1.3 on this soft contact (the ball sinks 5-9 cm at those
# speeds, which takes the place of the grass's ploughing: a stiffer one spins the ball up and keeps 0.58-0.63 at 40.2 m/s,
# 0.44 rad) keep 0.41 / 0.29 / 0.47 / 0.33, vertical 0.37-0.42; its rolling friction 0.007 m slows a rolling ball
# 1.2-1.3 m/s^2 (ball.GRASS_K 0: no drag in proportion to speed; natural turf slows a rolling soccer ball 0.45-1.5 m/s^2
# in 90 % of tests, Gabrielsen, ISSS: the nearest public rolling data, a baseball none; its upper part, the smaller ball
# sitting deeper in the grass); 0.3 off the padded fence, 0.1 into the net (direct stiffness and damping: nominal
# e = exp(-pi z / sqrt(1 - z^2)), z = b / 2 sqrt(k))
BOUNCE = {"ground": ("-20000 -114.19", "1.3 1.3 0.005 0.007 0.007"), "fence": ("-20000 -108", "0.4 0.4 0.005 0 0"),
          "net": ("-5000 -136", "0.8 0.8 0.01 0 0")}
GRASS = "0.24 0.5 0.24 1"                         # the ground's colour without the looks
FAR = (F.FENCE + 35.0) / 30.0                     # the far clip plane (x the extent, 30 m): 35 m past the fence (the
                                                  # hill, the scoreboard, the towers beyond it: 60 m at a 25 m fence)


def fence() -> str:
    """The outfield fence: boxes on an arc of radius F.FENCE between the foul lines (WALL)."""
    n, t = 36, 0.15
    out = []
    for k in range(n):
        a0, a1 = -math.pi / 4 + k * (math.pi / 2) / n, -math.pi / 4 + (k + 1) * (math.pi / 2) / n
        a = 0.5 * (a0 + a1)
        r = F.FENCE + t / 2
        half = r * math.tan(0.5 * (a1 - a0)) + 0.01
        out.append(f'<geom name="fence{k}" type="box" pos="{r * math.cos(a):.4f} {r * math.sin(a):.4f} '
                   f'{F.FENCE_H / 2}" euler="0 0 {a:.5f}" size="{t / 2} {half:.4f} {F.FENCE_H / 2}" '
                   f'rgba="0.08 0.3 0.2 1"/>')
    return "\n".join(out)


def scene_xml(n: int = R.N, looks: bool = True) -> str:
    """The match's MJCF (the first n robots: n < 9 for a small world, the batter alone, the batter and the pitcher, a
    preview); with looks the ballpark (scenery.py: visual geoms only, a robot moves the same bit for bit without
    them)."""
    ground = 'material="grass"' if looks else f'rgba="{GRASS}"'      # the looks' grass: scenery.py
    root = ET.fromstring(f"""<mujoco model="baseball">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{H}" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.45 0.45 0.45" diffuse="0.35 0.35 0.35"/>
    <map znear="0.002" zfar="{FAR:.3f}"/><quality shadowsize="0" offsamples="0"/></visual>
  <statistic extent="30"/>
  <default/>
  <asset>{scenery.assets() if looks else ""}</asset>
  <worldbody>
    {scenery.lights()}
    <geom name="ground" type="plane" size="40 40 0.1" {ground}/>
    {scenery.xml() if looks else ""}
    {fence()}
    <geom name="net" type="box" pos="{F.BACKSTOP} 0 {F.BACKSTOP_H / 2}" size="0.02 {F.NET_HALF} {F.BACKSTOP_H / 2}"
          rgba="0.15 0.15 0.15 0.5"/>
    <body name="ball" pos="0 0 -1"><freejoint/>
      <inertial pos="0 0 0" mass="{BL.MASS}" diaginertia="{BL.INERTIA} {BL.INERTIA} {BL.INERTIA}"/>
      <geom name="ball" type="sphere" size="{BL.RADIUS}" rgba="0.97 0.97 0.95 1" condim="6"/>
    </body>
  </worldbody>
  <contact/>
  <equality/>
</mujoco>""")
    if n > R.BATTER:
        root.find("worldbody").append(R.bat_body(R.prefix(R.BATTER), (0.0, 0.0, -2.0)))
    for i in range(n):
        R.mount(root, i)
    if looks:
        scenery.players(root)                               # the players' materials (visual only)
    eq = root.find("equality")
    for i in R.DEFENCE:                                     # the holds of the ball (hands.py), inactive
        if i < n:
            for side, hand in (("glove", "left"), ("hand", "right")):
                eq.append(ET.fromstring(f'<weld name="{R.prefix(i)}{side}_ball" body1="{R.prefix(i)}{hand}_wrist_yaw_link" '
                                        'body2="ball" active="false" solref="0.004 1"/>'))
    contact = root.find("contact")
    for kind, geoms in (("ground", ["ground"]), ("net", ["net"]), ("fence", [f"fence{k}" for k in range(36)])):
        solref, friction = BOUNCE[kind]
        for g in geoms:
            contact.append(ET.fromstring(f'<pair geom1="ball" geom2="{g}" condim="6" solref="{solref}" '
                                         f'friction="{friction}"/>'))
    share_meshes(root)
    return ET.tostring(root, encoding="unicode")


def share_meshes(root: ET.Element) -> None:
    """One mesh asset per file (each robot's mount declares its own copy of every G1 mesh): the declarations alike but
    for the name merged into the first, its geoms naming it. The same file compiles to the same mesh, so the model's
    numbers are the same; MuJoCo's bounding-volume trees, one per mesh asset, are a ninth (mj_collision clears a flag per
    tree node every physics step: 1.3 MB with a copy per robot, 0.3 MB shared)."""
    asset, first, alias = root.find("asset"), {}, {}
    for ms in list(asset.findall("mesh")):
        if "file" not in ms.attrib:
            continue
        key = tuple(sorted((k, v) for k, v in ms.attrib.items() if k != "name"))
        if key in first:
            alias[ms.get("name")] = first[key]
            asset.remove(ms)
        else:
            first[key] = ms.get("name")
    for g in root.iter("geom"):
        if g.get("mesh") in alias:
            g.set("mesh", alias[g.get("mesh")])


def scene_assets(xml: str | None = None) -> dict:
    """{file name: bytes} of every mesh file the scene's MJCF names (the G1's meshes), for the renderers' Scene: MuJoCo
    takes an asset of a mesh's file name before the file on disk, so the same bytes draw the same, and a sport's
    camera-only meshes of the same names (sport.toml [observation.camera_lod], core/observe.camera_scene) replace
    them in the players' images only (the physics reads the files: World builds from the text alone)."""
    import os
    import re
    out = {}
    for f in sorted(set(re.findall(r'<mesh [^>]*file="([^"]+)"', xml or scene_xml()))):
        with open(f, "rb") as fh:
            b = fh.read()
        assert out.setdefault(os.path.basename(f), b) == b, f"two mesh files named {os.path.basename(f)}"
    return out


def contact_bits(m: mujoco.MjModel, n: int = R.N) -> None:
    """Every geom's contact bits by what it is (module docstring), on the compiled model."""
    owner = {}                                              # body -> robot
    for i in range(n):
        root = m.body(R.prefix(i) + "pelvis").id
        for b in range(m.nbody):
            r = b
            while r != 0 and r != root:
                r = m.body_parentid[r]
            if r == root:
                owner[b] = i
    for g in range(m.ngeom):
        name, b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "", m.geom_bodyid[g]
        if name == "ground":
            ct, ca = FLOOR, ROBOTS | HANDS | BAT
        elif name == "ball":
            ct, ca = BALL, 0                                # its bounces: explicit pairs; robots meet it by their bits
        elif name == "net" or name.startswith("fence"):
            ct, ca = WALL, ROBOTS | HANDS | BAT
        elif name.startswith(R.prefix(R.BATTER) + "bat_"):
            ct, ca = BAT, 0
        elif name.endswith("_strike"):                     # the library's kick strike boxes: sensing volumes
            ct, ca = 0, 0
        elif b in owner and name.startswith(R.prefix(owner[b])) and name[len(R.prefix(owner[b])):] in R.GLOVE_GEOMS:
            ct, ca = HANDS, (ROBOTS & ~(1 << owner[b])) | BALL
        elif b in owner and name == R.prefix(owner[b]) + "hand":
            ct, ca = HANDS, ROBOTS & ~(1 << owner[b])
        elif b in owner and (m.geom_contype[g] or m.geom_conaffinity[g]):
            k = owner[b]
            ct, ca = 1 << k, (ROBOTS & ~(1 << k)) | BALL
        else:
            continue
        m.geom_contype[g], m.geom_conaffinity[g] = ct, ca
    for b in range(m.nbody):                               # the broad phase filters by the bodies' bits: their geoms'
        gs = slice(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
        m.body_contype[b] = np.bitwise_or.reduce(m.geom_contype[gs], initial=0)
        m.body_conaffinity[b] = np.bitwise_or.reduce(m.geom_conaffinity[gs], initial=0)
