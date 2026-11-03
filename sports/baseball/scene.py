"""The MJCF of the match: the ground, the fence and the backstop net (the physical field), the ball, the bat and the
nine players (robots.py: five defence robots, four offence slots); the field's looks (markings, stands, boards: scenery.py) are visual geoms only. The same text is the
physics model (world.py) and the renderers' scene (Sport.scene).

Contacts are set on the compiled model (contact_bits), every geom's bits by what it is; the bat's, the gloves' parts' and
the throwing hands' boxes (no bits in the robot model) are also written into the MJCF before the compile
(compile_bits): MuJoCo builds each body's bounding-volume tree of its collision geoms at the compile, and a geom left
out of it is never in collision detection whatever bits it gets later (the throwing hands' boxes, before 11-03). robot k's collision geoms bit k
(they meet the other robots, the ground, the ball, the walls and the bat, never their own robot: its self-collision
pairs are explicit), its glove's parts HANDS (they meet the other robots, the ground, the walls and the ball: soft
leather, the default contact; catching and holding are hands.py) and its throwing hand's box HANDS (not the ball:
holding is hands.py), the ground FLOOR, the ball BALL, the fence and the net WALL, the bat BAT (it meets the ground and
the walls; the ball off the bat is ball.impact). The ball's bounces off the ground, the fence and the net are explicit
pairs with their restitution.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import ball as BL
import field as F
import robots as R
import scenery
import simplify

H = simplify.PHYS_S                               # s: the physics step (0.001; RCB_BB_PHYS_MS: simplify.py)
CONE = "" if simplify.CONE == "pyramidal" else f' cone="{simplify.CONE}"'   # MuJoCo's default cone (simplify.py)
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
if simplify.CONE == "elliptic":                   # the elliptic cone (simplify.py: 2 ms) keeps less of a steep hop's
    BOUNCE["ground"] = ("-20000 -108.2", "2.86 2.86 0.005 0.0064 0.0064")   # speed: refitted to the 1 ms world's
    # bounces in the game's range (the hop fit's 45 landings and vh 6-15, vz -2 to -8 m/s: speed kept, restitution,
    # spin after) and its roll (1.23 m/s^2), the 1 ms world being fitted to the data above (Brosnan et al. 2007;
    # Gabrielsen): calibrate.hop's k_vh 0.554, e_vz 0.377 (1 ms 0.560, 0.383). The slide friction 2.86 is not a
    # measured ball-on-grass coefficient: it is the parameter of MuJoCo's soft contact under the elliptic cone (its
    # friction shared with the rolling resistance in one cone, the ball sinking 1-9 cm) that gives those bounces
GRASS = "0.24 0.5 0.24 1"                         # the ground's colour without the looks
FAR = (F.FENCE + 35.0) / 30.0                     # the far clip plane (x the extent, 30 m): 35 m past the fence (the
                                                  # hill, the scoreboard, the towers beyond it: 60 m at a 25 m fence)


def fence() -> str:
    """The outfield fence: boxes on an arc of radius F.FENCE between the foul lines (WALL), each in a static body of its
    own (field_body)."""
    n, t = 36, 0.15
    out = []
    for k in range(n):
        a0, a1 = -math.pi / 4 + k * (math.pi / 2) / n, -math.pi / 4 + (k + 1) * (math.pi / 2) / n
        a = 0.5 * (a0 + a1)
        r = F.FENCE + t / 2
        half = r * math.tan(0.5 * (a1 - a0)) + 0.01
        out.append(field_body(f'<geom name="fence{k}" type="box" pos="{r * math.cos(a):.4f} {r * math.sin(a):.4f} '
                              f'{F.FENCE_H / 2}" euler="0 0 {a:.5f}" size="{t / 2} {half:.4f} {F.FENCE_H / 2}" '
                              f'rgba="0.08 0.3 0.2 1"/>'))
    return "\n".join(out)


def field_body(geom: str) -> str:
    """A field part's colliding geom in a static body of its own: the broad phase pairs a robot's body with the parts
    near it only (in the world body, whose box the ground plane makes infinite, every robot body was tested against
    the ground, the 36 fence boxes and the net every physics step)."""
    return f"<body>{geom}</body>"


def scene_xml(n: int = R.N, looks: bool = True, parts: tuple | None = None) -> str:
    """The match's MJCF (the first n robots: n < 9 for a small world, the batter alone, the batter and the pitcher, a
    preview); with looks the ballpark (scenery.py: visual geoms only, a robot moves the same bit for bit without
    them)."""
    ground = 'material="grass"' if looks else f'rgba="{GRASS}"'      # the looks' grass: scenery.py
    root = ET.fromstring(f"""<mujoco model="baseball">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{H}" integrator="implicitfast"{CONE}/>
  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.45 0.45 0.45" diffuse="0.35 0.35 0.35"/>
    <map znear="0.002" zfar="{FAR:.3f}"/><quality shadowsize="0" offsamples="0"/></visual>
  <statistic extent="30"/>
  <default/>
  <asset>{scenery.assets(parts) if looks else ""}</asset>
  <worldbody>
    {scenery.lights()}
    {field_body(f'<geom name="ground" type="plane" size="40 40 0.1" {ground}/>')}
    {scenery.xml(parts) if looks else ""}
    {fence()}
    {field_body(f'<geom name="net" type="box" pos="{F.BACKSTOP} 0 {F.BACKSTOP_H / 2}" '
                f'size="0.02 {F.NET_HALF} {F.BACKSTOP_H / 2}" rgba="0.15 0.15 0.15 0.5"/>')}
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
    compile_bits(root, n)
    share_meshes(root)
    return ET.tostring(root, encoding="unicode")


def compile_bits(root: ET.Element, n: int = R.N) -> None:
    """The bits contact_bits gives the bat, robot k's glove parts and its throwing hand's box, written into the MJCF
    (they have none in the robot model) so that the compile puts them in their bodies' bounding-volume trees."""
    for ge in root.iter("geom"):
        name = ge.get("name") or ""
        if name.startswith(R.prefix(R.BATTER) + "bat_"):
            ct, ca = BAT, 0
        else:
            k = next((i for i in range(n) if name.startswith(R.prefix(i))), None)
            part = None if k is None else name[len(R.prefix(k)):]
            if part in R.GLOVE_GEOMS:
                ct, ca = HANDS, (ROBOTS & ~(1 << k)) | BALL
            elif part == "hand":
                ct, ca = HANDS, ROBOTS & ~(1 << k)
            else:
                continue
        ge.set("contype", str(ct))
        ge.set("conaffinity", str(ca))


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


def _sphere(n: int):
    """Vertices and faces of the unit sphere: n sides round, n // 2 | 1 rings (odd: no vertex on the equator)."""
    rings = n // 2 | 1
    th = (np.arange(rings) + 0.5) * np.pi / rings
    ph = np.arange(n) * 2 * np.pi / n
    v = [(0, 0, 1)] + [(math.sin(t) * math.cos(f), math.sin(t) * math.sin(f), math.cos(t)) for t in th for f in ph]
    v += [(0, 0, -1)]
    f = [(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]
    for i in range(rings - 1):
        a, b = 1 + i * n, 1 + (i + 1) * n
        f += [x for j in range(n) for x in ((a + j, b + j, b + (j + 1) % n), (a + j, b + (j + 1) % n, a + (j + 1) % n))]
    last = 1 + rings * n
    f += [(last, 1 + (rings - 1) * n + (j + 1) % n, 1 + (rings - 1) * n + j) for j in range(n)]
    return np.asarray(v, float), np.asarray(f, int)


def _shape(look: str, n: int):
    """A glove look's (robot_model.GLOVE_LOOKS: an ellipsoid or a capsule) vertices and faces, outwards."""
    a = dict(re.findall(r'(\w+)="([^"]*)"', look))
    size = [float(x) for x in a["size"].split()]
    v, f = _sphere(n)
    if a["type"] == "ellipsoid":
        c = np.array([float(x) for x in a["pos"].split()])
        v = v * np.array(size) + c
        out = v[f].mean(1) - c
    else:                                                   # a capsule: the hemispheres' halves moved apart
        p0, p1 = (np.array([float(x) for x in a["fromto"].split()][k:k + 3]) for k in (0, 3))
        ax = p1 - p0
        h = np.linalg.norm(ax) / 2
        z = ax / (2 * h)
        x = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        loc = v * size[0] + np.where(v[:, 2:3] > 0, h, -h) * np.array([0, 0, 1.0])
        v = (p0 + p1) / 2 + loc @ np.stack([x, y, z])
        cen = v[f].mean(1) - (p0 + p1) / 2
        out = cen - np.outer(cen @ z, z) * (np.abs(cen @ z) < h)[:, None]
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, out) < 0
    f[flip] = f[flip][:, ::-1]
    return v, f


def glove_meshes(xml: str, n: int) -> str:
    """Each glove's looks (robot_model.GLOVE_LOOKS: 17 ellipsoids and capsules) as one mesh per colour, n sides round
    (drawing only: a CPU renderer pays per geom); the same shapes, colours and material."""
    import robot_model as RM
    root = ET.fromstring(xml)
    asset = root.find("asset")
    groups: dict = {}
    for look, rgba in RM.GLOVE_LOOKS:
        groups.setdefault(rgba, []).append(_shape(look, n))
    for k, (rgba, parts) in enumerate(groups.items()):
        vs, fs, off = [], [], 0
        for v, f in parts:
            vs.append(v)
            fs.append(f + off)
            off += len(v)
        v, f = np.concatenate(vs), np.concatenate(fs)
        asset.append(ET.fromstring(f'<mesh name="glove_look{k}" inertia="shell" '
                                   f'vertex="{" ".join(f"{x:.5f}" for x in v.ravel())}" '
                                   f'face="{" ".join(str(i) for i in f.ravel())}"/>'))
    for body in root.iter("body"):
        if not (body.get("name") or "").endswith("glove"):
            continue
        looks = [g for g in body.findall("geom") if not g.get("name")]
        keep = {g.get("rgba"): g for g in looks}
        for g in looks:
            body.remove(g)
        for k, rgba in enumerate(groups):
            g = keep[rgba]
            for key in ("type", "pos", "size", "fromto"):
                g.attrib.pop(key, None)
            g.set("type", "mesh")
            g.set("mesh", f"glove_look{k}")
            body.append(g)
    return ET.tostring(root, encoding="unicode")


def _box(size):
    """A box's 8 corners and 12 faces (outwards) in its own frame."""
    v = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * np.asarray(size)
    f = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
                  (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    return v, f


def merge_meshes(xml: str, meshes: str | None = None) -> str:
    """Each body's opaque visual boxes and meshes of one material and colour as one mesh, the bodies fixed to the
    world (the fence's 36 static bodies, scene.field_body) as the world body's (drawing only: a CPU renderer pays per
    geom): the fence's pads, a G1's torso parts, each wrist's two; the same triangles, colours and materials. The
    meshes' triangles are those of `meshes` (camera_lod's directory: its files replace the scene's of the same names)
    when given. Bodies and geoms as MuJoCo numbers them (bodies depth first, a body's geoms in order)."""
    import os
    assets = scene_assets(xml)
    if meshes:
        assets.update({f: open(os.path.join(meshes, f), "rb").read() for f in os.listdir(meshes) if f in assets})
    m = mujoco.MjModel.from_xml_string(xml, assets)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)                              # the fixed bodies' geoms in the world frame
    root = ET.fromstring(xml)
    order = []                                              # [(body element, its geom elements)] in body id order

    def walk(el):
        order.append((el, el.findall("geom")))
        for c in el.findall("body"):
            walk(c)
    walk(root.find("worldbody"))
    assert len(order) == m.nbody
    groups: dict = {}                                       # (body drawn in, group, material, rgba) -> [(geom, el, parent)]
    for b, (el, geoms) in enumerate(order):
        assert len(geoms) == m.body_geomnum[b], (b, len(geoms), m.body_geomnum[b])
        for j, ge in enumerate(geoms):
            g = int(m.body_geomadr[b]) + j
            assert (ge.get("name") or None) == mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), (b, j)
            if m.geom_group[g] < 3 and m.geom_rgba[g, 3] == 1 and m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_BOX,
                                                                                      mujoco.mjtGeom.mjGEOM_MESH):
                at = 0 if m.body_weldid[b] == 0 else b
                key = (at, int(m.geom_group[g]), int(m.geom_matid[g]), tuple(np.round(m.geom_rgba[g], 4)))
                groups.setdefault(key, []).append((g, ge, el))
    asset, n, gone = root.find("asset"), 0, set()
    for (at, *_), parts in groups.items():
        if len(parts) < 2:
            continue
        vs, fs, off = [], [], 0
        for g, _, _ in parts:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                v, f = _box(m.geom_size[g])
            else:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
            if at == 0:                                     # world frame
                rot, pos = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            else:                                           # the body's frame
                rot = np.zeros(9)
                mujoco.mju_quat2Mat(rot, m.geom_quat[g])
                rot, pos = rot.reshape(3, 3), m.geom_pos[g]
            vs.append(v @ rot.T + pos)
            fs.append(np.asarray(f) + off)
            off += len(v)
        v, f = np.concatenate(vs), np.concatenate(fs)
        asset.append(ET.fromstring(f'<mesh name="merged{n}" inertia="shell" '
                                   f'vertex="{" ".join(f"{x:.6f}" for x in v.ravel())}" '
                                   f'face="{" ".join(str(i) for i in f.ravel())}"/>'))
        new = ET.Element("geom", {k: v for k, v in parts[0][1].attrib.items() if k not in (
            "name", "pos", "quat", "euler", "axisangle", "xyaxes", "zaxis", "size", "fromto")})
        new.attrib.update({"type": "mesh", "mesh": f"merged{n}", "pos": "0 0 0", "quat": "1 0 0 0",
                           "contype": "0", "conaffinity": "0"})
        for _, ge, el in parts:
            el.remove(ge)
            gone.add(ge.get("name"))
        order[at][0].append(new)
        n += 1
    for sec in root.findall("contact") + root.findall("sensor"):   # what names a merged geom (contact pairs): unused
        for el in list(sec):                                        # in drawing
            if {el.get(k) for k in ("geom", "geom1", "geom2")} & (gone - {None}):
                sec.remove(el)
    return ET.tostring(root, encoding="unicode")


LOOK_KEYS = ("scenery", "flat", "glove_mesh", "merge")     # sport.toml [observation.camera_lod]: baseball's own


def players_xml(look: dict | None = None, meshes: str | None = None) -> str:
    """The MJCF of the players' images (Sport.scene): the match's scene_xml() with the drawing-only choices of
    sport.toml [observation.camera_lod] (`look`; none of them: scene_xml() as it is): `scenery` (a list of
    scenery.PARTS: only those parts of the park, e.g. the field's ground, chalk, fence and backstop without the stands,
    the crowd and the land beyond), `flat` (true: scenery.flat, textures as their mean colours, no sky box) and
    `glove_mesh` (n: each glove's 17 looks as one mesh per colour, n sides round: glove_meshes) and `merge` (true:
    each body's boxes and meshes of one material as one mesh, merge_meshes; `meshes`: camera_lod's directory). Visual geoms and
    visual attributes only: the same bodies, joints and cameras, and the physics (world.py) never reads it. (A coarser
    tessellation of the built-in shapes, visual/quality numslices, was tried and left out: the ball's facets darken it
    below the camera reference's BRIGHT in the centre-field camera.)"""
    look = dict(look or {})
    parts = look.get("scenery")
    if parts is not None:
        bad = sorted(set(parts) - set(scenery.PARTS))
        assert not bad, f"camera_lod scenery: unknown parts {bad} (scenery.PARTS: {scenery.PARTS})"
    xml = scene_xml(parts=None if parts is None else tuple(p for p in scenery.PARTS if p in parts))
    if look.get("flat"):
        xml = scenery.flat(xml)
    if look.get("glove_mesh"):
        xml = glove_meshes(xml, int(look["glove_mesh"]))
    if look.get("merge"):
        xml = merge_meshes(xml, meshes)
    return xml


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
