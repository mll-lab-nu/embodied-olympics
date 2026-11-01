"""What the venue looks like (visual only: no contacts, no mass, so nothing here changes the physics). An athletics
stadium: grass with mowing stripes, a red 8-lane 400 m track around the infield with a synthetic apron and a kerb, a
bowl of stands all round (a seated crowd with aisles, textures.py) behind a front wall of LED boards, two video boards
at the ends; the boards show the event's name only (spectators' renders may add the marks: dressing(marks=)). In
the kit's default scene ("arena") inside a hall (one tier, walls, a dark roof with trusses and light panels, no sky);
in the variant "stadium" (dressing(variant=), a sport's sport.toml [observation] scene, or
$RO_THROWS_SCENE) in the open: two tiers, a ring roof with floodlights along its edge, a city's towers in the haze, a
sky with clouds (a cube texture), for spectators also the competition's people and gear (_crew: judges with flags, the
EDM, broadcast camera rigs). On the infield the throwing circle (concrete, white rim, the white lines that mark its
halves, on a synthetic apron) with the cage of the discus and the hammer (netting on steel posts, World Athletics' U
shape) or the runway and arc (with the lines at its ends, TR 32.9), the sector lines, an arc every tenth of the
venue's reach (10 m for reach_m 100) with its distance painted on the grass and on an upright board beside both sector
lines, two windsocks on poles beside the sector, and a magenta peg at the thrower's last landing. A fill light
softens the sun's shadows. Plus the two cameras of the athlete on turn. Nothing orange or magenta (the windsocks' and
the peg's colours). Where the cameras and the poles stand is a LAYOUT per kind of venue: a circle or a runway with a
100 m landing area, or a short one (reach_m < 50: the shot put and the hammer of a 1.3 m robot).

dressing(venue, variant, event) gives the asset XML (textures, materials, meshes), the worldbody XML, the texture
files and the touch-up of the model (world.world_xml calls it on the finished model: the robot's and the implement's
materials, the javelin's grip, the variant's headlight and haze; visual only); world.world_xml puts them in the model.
Mocap bodies, in order: the windsocks, then the peg.

The players' images (dressing(camera=True): Sport.scene, which the players' camera draws every control step on the
CPU) take a lighter build of the same venue (UPDATE_v0.1 §3): the untextured boxes and cylinders (the markings, the
painted digits, the lamps, the posts, the trusses) merged into one mesh per look (one drawing call each instead of
about 600), the robot's 25k meshes (the robot library's players' level of detail), no shadows; the multisampling and
the ground's grid are the sport's camera_lod (sport.toml). The physics world (World: dressing without camera) and the
spectators' video (crew) take the venue as it is."""
from __future__ import annotations

import math
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from kit import wind as windmod
from kit.throwing import robot as R, textures

WHITE, CONCRETE = "0.96 0.96 0.96 1", "0.62 0.62 0.6 1"
POLE_H = 4.0
VIS = 'contype="0" conaffinity="0"'
APRON_R = 3.3                         # a caged circle sits on a synthetic apron this wide (inside the cage),
APRON_M = 0.8                         # an open one on an apron this far beyond its rim
CAGE_R, CAGE_MOUTH, NET_M = 3.0, 7.0, 0.25  # the cage: its netting this far behind the circle's centre and to the
                                            # sides, its mouth (6 m wide) this far in front (TR 35.4); its cords
                                            # this far apart

CAMERA_LOD = "25k"      # the robot's meshes in the players' images (bodies/unitree_g1 body.toml [body] meshes)
CYL_SIDES = 24          # a merged cylinder's sides (the players' images)

DEPTH = 0.1             # markings on the ground are slabs reaching this far below it (thin ones shadow themselves)
# the stadium (World Athletics' standard 400 m track): the infield's middle, half the straight, the inner radius,
# 8 lanes of 1.22 m; the stands' front wall beyond a 4 m apron
STADIUM_X, HALF_STRAIGHT, INNER_R, LANES, LANE_W, APRON = 35.0, 42.195, 36.5, 8, 1.22, 4.0
OUTER_R = INNER_R + LANES * LANE_W
FRONT = OUTER_R + APRON                # the stands' front wall, from the track's kerb line
WALL_H = 1.0                           # its height: LED boards on it
BEND = 24                              # straight pieces of a bend (stands, roof, boards)
STRIPE = {"long": 5.0, "short": 2.5}                  # the mowing stripes' width (m)
# the 7-segment font of the distances painted on the grass: segments as (u, v, along v?) in a unit digit 1 wide, 2 high
SEGMENTS = {"a": (0.0, 1.0, False), "b": (0.5, 0.5, True), "c": (0.5, -0.5, True), "d": (0.0, -1.0, False),
            "e": (-0.5, -0.5, True), "f": (-0.5, 0.5, True), "g": (0.0, 0.0, False)}
DIGITS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc",
          "8": "abcdefg", "9": "abcdfg"}


def _slab(top) -> tuple[float, float]:
    """(centre z, half height) of a ground marking whose top is `top` (m above the ground)."""
    return (top - DEPTH) / 2, (top + DEPTH) / 2


def _seg(a, b, width, rgba, top=0.005):
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0)
    yaw = math.atan2(y1 - y0, x1 - x0)
    z, h = _slab(top)
    return (f'<geom type="box" pos="{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {z:.4f}" '
            f'size="{L / 2:.3f} {width / 2} {h:.4f}" euler="0 0 {yaw:.5f}" rgba="{rgba}" {VIS}/>')


def _arc(c, r, a0, a1, width, rgba, step_deg=2.0):
    n = max(2, int(abs(a1 - a0) / step_deg))
    pts = [(c[0] + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
            c[1] + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    return "".join(_seg(pts[i], pts[i + 1], width, rgba) for i in range(n))


# the athlete's cameras behind the throw and beside the landing area (pos, lookat, fovy) and the windsocks' poles (x, y)
LAYOUT = {
    "circle": {"behind": ([-12.0, -7.0, 10.0], [45.0, 0.0, 0.0], 40.0),
               "side": ([50.0, -42.0, 14.0], [52.0, 0.0, 0.0], 62.0), "poles": ([14.0, 14.0], [42.0, -26.0])},
    "arc": {"behind": ([-16.0, -7.0, 10.0], [50.0, 0.0, 0.0], 40.0),
            "side": ([62.0, -44.0, 15.0], [64.0, 0.0, 0.0], 62.0), "poles": ([24.0, 14.0], [52.0, -26.0])},
    "short": {"behind": ([-4.0, -1.5, 3.0], [7.0, 0.0, 0.0], 50.0),
              "side": ([7.0, -11.0, 4.0], [7.0, 0.0, 0.0], 62.0), "poles": ([6.0, 5.0], [10.0, -5.0])},
}


IN_CAGE = ([-2.75, -0.9, 2.8], [6.0, 0.0, -0.6], 58.0)


def layout(venue) -> dict:
    """The venue's camera and pole layout; behind a short venue's caged circle the camera stands inside the cage (from
    behind it, the netting a metre away would fill the view)."""
    lay = LAYOUT["short" if venue.reach_m < 50 else venue.kind]
    if venue.cage_m and venue.reach_m < 50:
        lay = {**lay, "behind": IN_CAGE}
    return lay


def poles(venue) -> list[list[float]]:
    """The windsocks' mouths (on top of their poles), beside the sector."""
    return [[x, y, POLE_H] for x, y in layout(venue)["poles"]]


VARIANTS = ("arena", "stadium")         # the scene: an indoor hall or the open stadium
DEFAULT = "arena"                       # the throws' scene (Chi, 10-16) unless the sport declares its own (sport.toml
                                        # [observation] scene, sport.ThrowSport)
VARIANT_ENV = "RO_THROWS_SCENE"         # selects a variant (visual only: robustness tests); unset: the sport's
TITLES = {"shot": "SHOT PUT", "shotput": "SHOT PUT", "shot_put": "SHOT PUT"}   # else "<EVENT> THROW"
# the stands: tiers (the concourse's rise before it, rows, tread, rise per row), the roof ring (from, to beyond the
# front wall; its underside's height), the hall's roof
TIERS = {"arena": ((0.0, 22, 1.0, 0.55),), "stadium": ((0.0, 18, 1.0, 0.55), (2.6, 14, 0.85, 0.62))}
ROOF = (7.0, 33.0, 30.0)
HALL_H = 30.0
LIGHTS = {   # sun (or the hall's key light, nearly from above: the walls cast no long shadows; its shadow box
             # centred west of the infield's middle: none of its edge's acne in the cameras' views), fill, more
    "stadium": ['<light directional="true" pos="0 0 30" dir="0.35 0.45 -1" diffuse="0.8 0.77 0.7" '
                'specular="0.3 0.3 0.28" castshadow="true"/>',
                '<light directional="true" pos="0 0 30" dir="-0.4 0.3 -1" diffuse="0.15 0.17 0.21" specular="0 0 0" '
                'castshadow="false"/>'],
    "arena": ['<light directional="true" pos="-6 5 20" dir="0.12 0.16 -1" diffuse="0.72 0.72 0.7" '
              'specular="0.2 0.2 0.2" castshadow="true"/>',
              '<light directional="true" pos="0 0 30" dir="-0.4 0.3 -1" diffuse="0.15 0.15 0.15" specular="0 0 0" '
              'castshadow="false"/>',
              '<light directional="true" pos="0 0 28" dir="0 0 -1" diffuse="0.18 0.18 0.2" specular="0 0 0" '
              'castshadow="false"/>']}
HEADLIGHT = {"stadium": ("0.3 0.31 0.34", "0.14 0.14 0.14"), "arena": ("0.25 0.25 0.27", "0.15 0.15 0.15")}


def variant_of(variant: str | None = None, default: str | None = None) -> str:
    """An argument, else $RO_THROWS_SCENE, else the sport's `default`, else DEFAULT."""
    v = variant or os.environ.get(VARIANT_ENV) or default or DEFAULT
    if v not in VARIANTS:
        raise ValueError(f"scene variant {v!r}: one of {VARIANTS}")
    return v


def title(event: str) -> str:
    """The event's name on the boards: e.g. JAVELIN THROW."""
    return TITLES.get(event, f"{event} throw".upper()) if event else ""


def dressing(venue, variant: str | None = None, event: str = "", default: str | None = None,
             marks: tuple = (), crew: bool = False, camera: bool = False) -> tuple:
    """(asset XML, worldbody XML, texture files, touch-up) of everything the venue looks like, in the scene `variant`
    (variant_of: an argument, else $RO_THROWS_SCENE, else the sport's `default`, else DEFAULT), the boards showing
    `event`'s name (title()). For spectators only (never the players' images: Sport.spectator_scene, showcase renders):
    `crew` draws the competition's people and gear in the open stadium (_crew), `marks` (lines of text: a recorded
    match's marks) go on the video boards (a texture cannot follow a match). `camera`: the players' images' lighter
    build (the module's doc: merged markings, the robot's 25k meshes, no shadows; never the physics world's)."""
    v = variant_of(variant, default)
    body = LIGHTS[v] + [_track(), _bowl(v), _boards(v), _scoreboards(v), _hall() if v == "arena" else _skyline()]
    body += [_infield(venue), _cage(venue), _sector(venue), _markers(venue), _windsocks(venue), _peg()]
    if crew and v == "stadium":
        body.append(_crew(venue))
    files = {**textures.files(v, title(event)), **textures.distances(_distances(venue))}
    if marks:
        files["venue_score.png"] = textures.scoreboard(title(event) or " ", tuple(marks))
    assets, body = _assets(v, len(_distances(venue))), "\n    ".join(b for b in body if b)
    if camera:
        merged, body = _merged(assets, body)
        assets += merged
    return assets, body, files, lambda root: _touch_up(root, v, camera)


def _merged(assets: str, body: str) -> tuple[str, str]:
    """The players' images' build (dressing(camera=True)): the venue's untextured, opaque, visual-only boxes and
    cylinders, those of one look (material, colour) in one mesh, the rest of `body` as it is. The pieces' poses and
    sizes as MuJoCo reads them (a model of their own, compiled); boxes exact, cylinders CYL_SIDES-sided. Returns (the
    meshes' asset XML, the new worldbody XML)."""
    import mujoco
    import numpy as np
    mats = {m.get("name"): m for m in ET.fromstring(f"<a>{assets}</a>").iter("material")}

    def opaque(g):
        rgba = g.get("rgba") or (mats[g.get("material")].get("rgba") if g.get("material") else None) or "1 1 1 1"
        return float(rgba.split()[3]) >= 1.0
    root = ET.fromstring(f"<w>{body}</w>")
    pieces = [g for g in root if g.tag == "geom" and g.get("type") in ("box", "cylinder")
              and g.get("contype") == "0" and g.get("conaffinity") == "0" and g.get("group") is None
              and not (g.get("material") and mats[g.get("material")].get("texture")) and opaque(g)]
    if not pieces:
        return "", body
    bare = "".join(ET.tostring(ET.Element("geom", {k: v for k, v in g.attrib.items() if k not in ("material", "rgba")}),
                               encoding="unicode") for g in pieces)
    m = mujoco.MjModel.from_xml_string(f'<mujoco><compiler angle="radian"/><worldbody>{bare}</worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    looks: dict = {}                                       # (material, rgba) -> (vertices, faces)
    for i, g in enumerate(pieces):
        p, Rm, (a, b, c) = d.geom_xpos[i], d.geom_xmat[i].reshape(3, 3), m.geom_size[i]
        if g.get("type") == "box":
            loc = np.array([[sx * a, sy * b, sz * c] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            tri = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),     # -x, +x, -y
                   (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]     # +y, -z, +z
        else:                                              # radius a, half length b along the geom's z
            ang = 2 * math.pi * np.arange(CYL_SIDES) / CYL_SIDES
            ring = np.c_[a * np.cos(ang), a * np.sin(ang)]
            loc = np.r_[np.c_[ring, -b * np.ones(CYL_SIDES)], np.c_[ring, b * np.ones(CYL_SIDES)], [[0, 0, -b], [0, 0, b]]]
            n, lo, hi = CYL_SIDES, 2 * CYL_SIDES, 2 * CYL_SIDES + 1
            tri = [t for k in range(n) for t in ((k, (k + 1) % n, n + (k + 1) % n), (k, n + (k + 1) % n, n + k),
                                                  (lo, (k + 1) % n, k), (hi, n + k, n + (k + 1) % n))]
        tri = [t if np.cross(loc[t[1]] - loc[t[0]], loc[t[2]] - loc[t[0]]) @ (loc[list(t)].mean(0)) > 0
               else (t[0], t[2], t[1]) for t in tri]          # each face outwards (a piece is convex about its centre)
        verts, faces = looks.setdefault((g.get("material"), g.get("rgba")), ([], []))
        base = sum(len(v) for v in verts)
        verts.append(p + loc @ Rm.T)
        faces += [(base + x, base + y, base + z) for x, y, z in tri]
        root.remove(g)
    asset, geoms = [], []
    for k, ((mat, rgba), (verts, faces)) in enumerate(looks.items()):
        v = " ".join(f"{x:.4f}" for x in np.concatenate(verts).ravel())
        f = " ".join(str(x) for t in faces for x in t)
        asset.append(f'<mesh name="venue_merged{k}" vertex="{v}" face="{f}"/>')
        look = (f' material="{mat}"' if mat else "") + (f' rgba="{rgba}"' if rgba else "")
        geoms.append(f'<geom type="mesh" mesh="venue_merged{k}"{look} {VIS}/>')
    rest = [ET.tostring(e, encoding="unicode") for e in root]
    return "".join(asset), "\n    ".join(geoms + rest)


def _assets(variant: str, boards: int) -> str:
    """The sky (the hall's dark one indoors), the grass, the crowd, the boards (textures.py's files), the other
    materials and the meshes (the track, the stands, the roof)."""
    sky = ('<texture name="sky" type="skybox" file="venue_sky.png" gridsize="3 4" gridlayout="' + textures.CUBE + '"/>'
           if variant == "stadium" else '<texture name="sky" type="skybox" builtin="gradient" '
           'rgb1="0.05 0.055 0.065" rgb2="0.09 0.095 0.11" width="256" height="256"/>')
    out = [sky,
           '<texture name="grass" type="2d" file="venue_grass.png"/><material name="grass" texture="grass" '
           'texrepeat="150 150" specular="0"/>',
           '<texture name="venue_stripe" type="2d" file="venue_stripe.png"/><material name="venue_stripe" '
           'texture="venue_stripe" texrepeat="0.25 0.25" texuniform="true" specular="0"/>']
    out += [f'<texture name="venue_crowd{i}" type="2d" file="venue_crowd{i}.png"/>'
            f'<material name="venue_crowd{i}" texture="venue_crowd{i}" specular="0"/>' for i in range(2)]
    out.append('<material name="venue_crowd_shade" texture="venue_crowd1" rgba="0.62 0.63 0.68 1" specular="0"/>')
    out += ['<texture name="venue_tartan" type="2d" file="venue_tartan.png"/><material name="venue_track" '
            'texture="venue_tartan" texrepeat="0.5 0.5" texuniform="true" specular="0.05"/>',
            '<material name="venue_track_mesh" texture="venue_tartan" specular="0.05"/>',   # the meshes' own texcoords
            '<texture name="venue_apron" type="2d" file="venue_apron.png"/><material name="venue_apron" '
            'texture="venue_apron" texrepeat="0.5 0.5" texuniform="true" specular="0.05"/>',
            '<texture name="venue_score" type="2d" file="venue_score.png"/><material name="venue_score" '
            'texture="venue_score" texrepeat="1 1" emission="0.35" specular="0.1"/>']
    out += [f'<texture name="venue_led{i}" type="2d" file="venue_led{i}.png"/><material name="venue_led{i}" '
            f'texture="venue_led{i}" texrepeat="1 1" emission="0.3" specular="0.05"/>'
            for i in range(len(textures.LED_SCHEMES))]
    out += [f'<texture name="venue_dist{i}" type="2d" file="venue_dist{i}.png"/><material name="venue_dist{i}" '
            f'texture="venue_dist{i}" texrepeat="1 1" specular="0.1"/>' for i in range(boards)]
    tex = [("venue_concrete", "0.6 0.6 0.58", "0.66 0.66 0.64", 0.2, 8)]          # (name, colour, speckles, how
                                                                                  # many, repeats)
    out += [f'<texture name="{n}" type="2d" builtin="flat" rgb1="{a}" mark="random" random="{r}" markrgb="{b}" '
            f'width="256" height="256"/><material name="{n}" texture="{n}" texrepeat="{k} {k}" texuniform="true" '
            f'specular="0.1"/>' for n, a, b, r, k in tex]
    out += ['<material name="venue_lamp" rgba="1 0.98 0.92 1" emission="0.7"/>',
            '<material name="venue_steel" rgba="0.3 0.32 0.34 1" specular="0.3"/>',
            '<material name="venue_frame" rgba="0.1 0.11 0.13 1" specular="0.2"/>',
            '<material name="venue_net" rgba="0.8 0.81 0.83 1"/>',
            '<material name="venue_wall" rgba="0.5 0.52 0.55 1" specular="0.05"/>',
            '<material name="venue_ribbon" texture="venue_led0" emission="0.25" specular="0.05"/>',
            '<material name="venue_roof" rgba="0.86 0.87 0.89 1" emission="0.25" specular="0.15"/>',
            '<material name="venue_kerb" rgba="0.82 0.83 0.85 1" specular="0.4"/>',
            '<material name="venue_hall" rgba="0.16 0.17 0.19 1" specular="0.05"/>',      # the hall: walls,
            '<material name="venue_ceiling" rgba="0.08 0.085 0.1 1" specular="0"/>',      # roof, trusses and
            '<material name="venue_truss" rgba="0.32 0.33 0.36 1" specular="0.2"/>',      # light panels
            '<material name="venue_panel" rgba="0.95 0.96 1 1" emission="0.9"/>',
            # the robot's and the javelin's finish (_touch_up)
            '<material name="venue_jav_head" rgba="0.86 0.87 0.9 1" specular="0.9" shininess="0.9"/>',
            '<material name="venue_jav_shaft" rgba="0.88 0.89 0.92 1" specular="0.6" shininess="0.7"/>',
            '<material name="venue_jav_band" rgba="0.78 0.1 0.13 1" specular="0.6" shininess="0.7"/>',
            '<material name="venue_jav_tail" rgba="0.12 0.2 0.45 1" specular="0.5" shininess="0.6"/>',
            '<material name="venue_jav_grip" rgba="0.1 0.16 0.38 1" specular="0.05"/>']
    if variant == "stadium":
        out += ['<texture name="venue_windows" type="2d" file="venue_windows.png"/><material name="venue_tower" '
                'texture="venue_windows" texrepeat="0.0625 0.018" texuniform="true" rgba="0.82 0.87 0.95 1" '
                'emission="0.45" specular="0"/>']
    out.append(_prism("venue_track", _oval(OUTER_R), _oval(INNER_R), -DEPTH, 0.002))
    out.append(_prism("venue_apron_ring", _oval(FRONT + 0.2), _oval(OUTER_R), -DEPTH, 0.0015))
    out.append(_prism("venue_kerb", _oval(INNER_R), _oval(INNER_R - 0.05), -DEPTH, 0.05))
    out += [_prism(f"venue_lane{k}", _oval(INNER_R + k * LANE_W + 0.025), _oval(INNER_R + k * LANE_W - 0.025),
                   -DEPTH, 0.006) for k in range(1, LANES + 1)]
    out += _stand_meshes(variant)
    return "".join(out)


# ------------------------------------------------------------------------------------------------ the stadium's shape
def _oval(r, n=48) -> list[tuple[float, float]]:
    """The track's shape at distance r from its kerb line, counter-clockwise: two half circles and the straights."""
    pts = []
    for side, a0 in ((1, -90.0), (-1, 90.0)):
        cx = STADIUM_X + side * HALF_STRAIGHT
        pts += [(cx + r * math.cos(math.radians(a0 + 180.0 * i / n)), r * math.sin(math.radians(a0 + 180.0 * i / n)))
                for i in range(n + 1)]
    return pts


def _pieces(r, n=BEND) -> list[list[tuple[float, float]]]:
    """The loop at distance r from the kerb line in four polylines, counter-clockwise: the east bend (n straight
    pieces), the north straight, the west bend, the south straight."""
    def bend(cx, a0):
        return [(cx + r * math.cos(math.radians(a0 + 180.0 * i / n)), r * math.sin(math.radians(a0 + 180.0 * i / n)))
                for i in range(n + 1)]
    e, w = STADIUM_X + HALF_STRAIGHT, STADIUM_X - HALF_STRAIGHT
    return [bend(e, -90.0), [(e, r), (w, r)], bend(w, 90.0), [(w, -r), (e, -r)]]


def _chords(r, length) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The loop at distance r as chords: a bend's pieces, a straight cut into pieces about `length` long."""
    out = []
    for p in _pieces(r):
        if len(p) == 2:
            k = max(1, round(math.dist(*p) / length))
            p = [(p[0][0] + (p[1][0] - p[0][0]) * i / k, p[0][1] + (p[1][1] - p[0][1]) * i / k) for i in range(k + 1)]
        out += list(zip(p, p[1:]))
    return out


def _facing(a, b) -> str:
    """xyaxes of a board on the chord a -> b of the counter-clockwise loop, its face (local +z, where a 2D texture
    reads right) turned to the infield: local x to the right of someone looking out, y up."""
    d = (b[0] - a[0], b[1] - a[1])
    n = math.hypot(*d)
    return f"{-d[0] / n:.5f} {-d[1] / n:.5f} 0 0 0 1"


def _prism(name, outer, inner, z0, z1) -> str:
    """A flat ring between two closed loops of the same length (counter-clockwise), from z0 to z1, as a mesh."""
    n = len(outer)
    rings = [outer, inner]
    vert = [(x, y, z) for z in (z1, z0) for ring in rings for x, y in ring]
    ot, it, ob, ib = (lambda i, k=k: k * n + i % n for k in range(4))
    face = []
    for i in range(n):
        j = i + 1
        face += [(ot(i), ot(j), it(j)), (ot(i), it(j), it(i)), (ob(i), ib(j), ob(j)), (ob(i), ib(i), ib(j)),
                 (ob(i), ob(j), ot(j)), (ob(i), ot(j), ot(i)), (ib(i), it(j), ib(j)), (ib(i), it(i), it(j))]
    v = " ".join(f"{c:.3f}" for p in vert for c in p)
    f = " ".join(str(k) for t in face for k in t)
    uv = " ".join(f"{c / 2:.3f}" for p in vert for c in p[:2])               # a texture tile every 2 m
    return f'<mesh name="{name}" vertex="{v}" face="{f}" texcoord="{uv}"/>'


def _slope(name, r0, z0, r1, z1, thick, u_m, v_m) -> str:
    """A sloping band all round the loop, from distance r0 at height z0 up to r1 at z1, `thick` deep (its front face
    reaching the ground below z0 when thick >= z0), as one mesh of four solid pieces (the bends and the straights);
    texture coordinates: u along the loop (u_m metres a tile, on its middle line), v down the slope (v_m a tile; None:
    one tile from the back edge to the front): the image's top up the slope."""
    vert, face, uv = [], [], []
    slope = 1.0 if v_m is None else math.hypot(r1 - r0, z1 - z0) / v_m
    for a_, b_, m_ in zip(_pieces(r0), _pieces(r1), _pieces((r0 + r1) / 2)):
        base, n = len(vert), len(a_)
        u = [0.0]                                         # to the right of someone looking out: against the loop
        for p, q in zip(m_, m_[1:]):
            u.append(u[-1] - math.dist(p, q) / u_m)
        for i in range(n):                                # per point: front top, back top, front bottom, back bottom
            vert += [(*a_[i], z0), (*b_[i], z1), (*a_[i], z0 - thick), (*b_[i], z1 - thick)]
            uv += [(u[i], slope), (u[i], 0.0), (u[i], slope), (u[i], 0.0)]   # v = 0: the image's top row
        at, bt, ab, bb = (lambda i, k=k, base=base: base + 4 * i + k for k in range(4))
        for i in range(n - 1):
            j = i + 1
            face += [(bt(i), bt(j), at(j)), (bt(i), at(j), at(i)), (bb(i), ab(j), bb(j)), (bb(i), ab(i), ab(j)),
                     (ab(i), at(j), ab(j)), (ab(i), at(i), at(j)), (bb(i), bb(j), bt(j)), (bb(i), bt(j), bt(i))]
        e = n - 1
        face += [(at(0), bb(0), bt(0)), (at(0), ab(0), bb(0)), (at(e), bt(e), bb(e)), (at(e), bb(e), ab(e))]
    v = " ".join(f"{c:.3f}" for p in vert for c in p)
    f = " ".join(str(k) for t in face for k in t)
    t = " ".join(f"{c:.4f}" for p in uv for c in p)
    return f'<mesh name="{name}" vertex="{v}" face="{f}" texcoord="{t}"/>'


def _tiers(variant: str) -> list[tuple[float, float, float, float, float]]:
    """The stands' tiers as (r0, z0, r1, z1, row depth along the slope): from the front wall up and back."""
    out, r, z = [], FRONT + 0.3, WALL_H
    for gap, rows, tread, rise in TIERS[variant]:
        if gap:
            r, z = r + 0.6, z + gap
        out.append((r, z, r + rows * tread, z + rows * rise, math.hypot(tread, rise)))
        r, z = r + rows * tread, z + rows * rise
    return out


def _stand_meshes(variant: str) -> list[str]:
    """The tiers (a crowd tile: CROWD seats along, its rows up), the concourse's fascia between them (an LED ribbon
    board: the event's name), the roof ring."""
    c = textures.CROWD
    tiers = _tiers(variant)
    out = [_slope(f"venue_tier{k}", r0, z0, r1, z1, z0 + 0.5 if k == 0 else 1.0, c["seats"] * textures.SEAT_M,
                  c["rows"] * row) for k, (r0, z0, r1, z1, row) in enumerate(tiers)]
    out += [_slope(f"venue_fascia{k}", a[2], a[3], b[0], b[1] - 0.05, 0.6,
                   8 * math.hypot(b[0] - a[2], b[1] - a[3]), None) for k, (a, b) in enumerate(zip(tiers, tiers[1:]))]
    if variant == "stadium":
        out.append(_prism("venue_roof", _oval(FRONT + ROOF[1], BEND), _oval(FRONT + ROOF[0], BEND), ROOF[2],
                          ROOF[2] + 1.2))
    return out


def _track() -> str:
    """The track, its apron out to the stands and its kerb (meshes of _assets), the white lane lines."""
    out = [f'<geom type="mesh" mesh="venue_track" material="venue_track_mesh" {VIS}/>',
           f'<geom type="mesh" mesh="venue_apron_ring" material="venue_track_mesh" {VIS}/>',
           f'<geom type="mesh" mesh="venue_kerb" material="venue_kerb" {VIS}/>']
    out += [f'<geom type="mesh" mesh="venue_lane{k}" rgba="{WHITE}" {VIS}/>' for k in range(1, LANES + 1)]
    return "\n    ".join(out)


def _bowl(variant: str) -> str:
    """The stands all round (the lower tier's crowd in the sun, an upper tier's under the roof in its shade), the
    concourse between tiers; outdoors the ring roof on posts at the back, floodlights along its inner edge."""
    tiers = _tiers(variant)
    mats = ["venue_crowd0", "venue_crowd_shade"]
    out = [f'<geom type="mesh" mesh="venue_tier{k}" material="{mats[k]}" {VIS}/>' for k in range(len(tiers))]
    out += [f'<geom type="mesh" mesh="venue_fascia{k}" material="venue_ribbon" {VIS}/>' for k in range(len(tiers) - 1)]
    if variant == "stadium":
        r_back, z_back = tiers[-1][2] + 0.5, tiers[-1][3]
        r_in, z_roof = FRONT + ROOF[0], ROOF[2]
        out.append(f'<geom type="mesh" mesh="venue_roof" material="venue_roof" {VIS}/>')
        for a, b in _chords(r_back, 14.0):                  # a post behind the top row, a truss under the roof
            (x, y), d = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), (b[0] - a[0], b[1] - a[1])
            o = (d[1] / math.hypot(*d), -d[0] / math.hypot(*d))                # out of the stadium
            out.append(f'<geom type="cylinder" fromto="{x:.2f} {y:.2f} {z_back - 1:.2f} {x:.2f} {y:.2f} {z_roof:.2f}" '
                       f'size="0.35" material="venue_wall" {VIS}/>')
            L = r_back - r_in
            out.append(f'<geom type="box" pos="{x - o[0] * L / 2:.2f} {y - o[1] * L / 2:.2f} {z_roof - 0.45:.2f}" '
                       f'size="{L / 2:.2f} 0.18 0.45" euler="0 0 {math.atan2(o[1], o[0]):.4f}" material="venue_truss" '
                       f'{VIS}/>')
        for a, b in _chords(r_in + 0.8, 6.0):                              # floodlights under the roof's edge
            x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            out.append(f'<geom type="box" pos="{x:.2f} {y:.2f} {z_roof - 0.25}" size="1.1 0.18 0.25" '
                       f'xyaxes="{_facing(a, b)}" material="venue_lamp" {VIS}/>')
    return "\n    ".join(out)


def _boards(variant: str) -> str:
    """The front wall of the stands: LED boards (about 7 m each, the event's name on them, three colour schemes)."""
    out = []
    for i, (a, b) in enumerate(_chords(FRONT, 7.0)):
        x, y, L = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, math.dist(a, b)
        out.append(f'<geom type="box" pos="{x:.3f} {y:.3f} {WALL_H / 2}" size="{L / 2 + 0.02:.3f} {WALL_H / 2} 0.1" '
                   f'xyaxes="{_facing(a, b)}" material="venue_led{i % len(textures.LED_SCHEMES)}" {VIS}/>')
    return "\n    ".join(out)


def _scoreboards(variant: str) -> str:
    """A video board at both ends of the stadium facing the infield, the event's name on it, hung from the roof (the
    hall's or the ring's)."""
    top = HALL_H if variant == "arena" else ROOF[2]
    r = FRONT + 8.5                                                      # under the roof's edge
    out = []
    for sx in (1, -1):
        x = STADIUM_X + sx * (HALF_STRAIGHT + r)
        xy = f"0 {-sx} 0 0 0 1"                                            # facing the infield
        out.append(f'<geom type="box" pos="{x:.2f} 0 21" size="13.4 5.4 0.5" xyaxes="{xy}" material="venue_frame" '
                   f'{VIS}/>')
        out.append(f'<geom type="box" pos="{x - sx * 0.52:.2f} 0 21" size="12.8 5.0 0.05" xyaxes="{xy}" '
                   f'material="venue_score" {VIS}/>')
        out += [f'<geom type="cylinder" fromto="{x:.2f} {y} 26.4 {x:.2f} {y} {top}" size="0.12" material="venue_steel" '
                f'{VIS}/>' for y in (-9.0, 9.0)]
    return "\n    ".join(out)


def _hall() -> str:
    """The indoor hall around the stadium: walls beyond the stands and behind the bends, a dark roof HALL_H up with
    trusses across it and rows of light panels under them."""
    back = _tiers("arena")[-1][2] + 3.0
    x0, x1 = STADIUM_X - HALF_STRAIGHT - back, STADIUM_X + HALF_STRAIGHT + back
    xc, hx, hz = (x0 + x1) / 2, (x1 - x0) / 2, HALL_H / 2
    out = [f'<geom type="box" pos="{xc:.1f} {s * back:.1f} {hz}" size="{hx:.1f} 0.5 {hz}" material="venue_hall" {VIS}/>'
           for s in (-1, 1)]
    out += [f'<geom type="box" pos="{x:.1f} 0 {hz}" size="0.5 {back:.1f} {hz}" material="venue_hall" {VIS}/>'
            for x in (x0, x1)]
    out.append(f'<geom type="box" pos="{xc:.1f} 0 {HALL_H + 0.5}" size="{hx:.1f} {back:.1f} 0.5" '
               f'material="venue_ceiling" {VIS}/>')
    for k, x in enumerate(np_range(x0 + 6.0, x1 - 6.0, 12.0)):                # trusses across, panels between
        out.append(f'<geom type="box" pos="{x:.1f} 0 {HALL_H - 1.0}" size="0.4 {back:.1f} 1.0" material="venue_truss" '
                   f'{VIS}/>')
        out += [f'<geom type="box" pos="{x + 6.0:.1f} {y:.1f} {HALL_H - 1.6}" size="2.5 1.2 0.1" '
                f'material="venue_panel" {VIS}/>' for y in np_range(-back + 10.0, back - 10.0, 14.0)]
    return "\n    ".join(out)


def np_range(a: float, b: float, step: float) -> list[float]:
    n = int((b - a) // step)
    return [a + i * step for i in range(n + 1)]


def _skyline() -> str:
    """A city's towers in the haze around the stadium, 340-390 m from the infield's middle (within the far plane);
    their windows face the stadium; placed from a fixed seed."""
    g = random.Random(7)
    out = []
    for i in range(16):
        ang = g.uniform(-1.0, 1.0) * math.pi
        d, w, h = g.uniform(340, 390), g.uniform(12, 22), g.uniform(40, 95)
        o = (math.cos(ang), math.sin(ang))
        out.append(f'<geom type="box" pos="{STADIUM_X + d * o[0]:.1f} {d * o[1]:.1f} {h / 2:.1f}" '
                   f'size="{w / 2:.1f} {h / 2:.1f} {w / 2 * g.uniform(0.6, 1.2):.1f}" '
                   f'xyaxes="{o[1]:.4f} {-o[0]:.4f} 0 0 0 1" material="venue_tower" {VIS}/>')
    return "\n    ".join(out)


# ------------------------------------------------------------------------------------------------ the infield
def _infield(venue) -> str:
    """Mowing stripes across the straight part of the infield; the circle or the runway."""
    width = STRIPE["short" if venue.reach_m < 50 else "long"]
    n = int(2 * HALF_STRAIGHT / width)
    x0 = STADIUM_X - n * width / 2
    z, h = _slab(0.001)
    out = [f'<geom type="box" pos="{x0 + (k + 0.5) * width:.3f} 0 {z}" size="{width / 2} {INNER_R} {h}" '
           f'material="venue_stripe" {VIS}/>' for k in range(0, n, 2)]
    if venue.kind == "circle":
        r = venue.radius
        (za, ha), (zr, hr), (zc, hc) = _slab(0.0015), _slab(0.002), _slab(0.003)   # the apron, the white rim, the
        out.append(f'<geom type="cylinder" pos="0 0 {za}" size="{APRON_R if venue.cage_m else r + APRON_M} {ha}" '
                   f'material="venue_apron" {VIS}/>')                          # concrete inside it
        out.append(f'<geom type="cylinder" pos="0 0 {zr}" size="{r + 0.02} {hr}" rgba="{WHITE}" {VIS}/>')
        out.append(f'<geom type="cylinder" pos="0 0 {zc}" size="{r} {hc}" material="venue_concrete" {VIS}/>')
        out += [f'<geom type="box" pos="0.025 {s * (r + 0.395):.4f} {zr}" size="0.025 0.375 {hr}" rgba="{WHITE}" '
                f'{VIS}/>' for s in (-1, 1)]                                # TR 32: the white lines, 0.75 m, 50 mm
    else:
        w = venue.runway_width
        z, h = _slab(0.002)
        out.append(f'<geom type="box" pos="-18.5 0 {z}" size="18.5 {w / 2} {h}" material="venue_track" {VIS}/>')
        out += [_seg((-37.0, s * w / 2), (0.0, s * w / 2), 0.05, WHITE) for s in (-1, 1)]
        a = math.degrees(math.asin(w / 2 / venue.radius))
        out.append(_arc(venue.centre, venue.radius, -a, a, 0.07, WHITE, 1.0))
        xe = venue.centre[0] + math.sqrt(venue.radius ** 2 - (w / 2) ** 2)   # TR 32.9: 0.75 m lines from the arc's
        out += [_seg((xe, s * w / 2), (xe, s * (w / 2 + 0.75)), 0.07, WHITE) for s in (-1, 1)]   # ends, outward
    return "\n    ".join(out)


def _cage(venue) -> str:
    """The cage of the discus and the hammer (TR 35.4, 37.4; venue.cage_m high, 0: none): netting on steel posts, a
    half circle CAGE_R behind the circle's centre and straight sides to its mouth, 6 m wide, CAGE_MOUTH in front of it.
    The netting is drawn as cords NET_M apart (a translucent sheet would still cast a solid shadow over the circle).
    Drawn only: it stops nothing."""
    h = venue.cage_m
    if not h:
        return ""
    r, m = CAGE_R, CAGE_MOUTH
    pts = ([(m, r), (m / 2, r)] + [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
                                   for a in range(90, 271, 30)] + [(m / 2, -r), (m, -r)])
    out = [f'<geom type="cylinder" fromto="{x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} {h}" size="0.05" material="venue_steel" '
           f'{VIS}/>' for x, y in pts]
    cord = 'size="0.003" material="venue_net"'
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, round(math.hypot(x1 - x0, y1 - y0) / NET_M))
        for i in range(1, n):
            x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
            out.append(f'<geom type="cylinder" fromto="{x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} {h}" {cord} {VIS}/>')
        for z in (h * i / round(h / NET_M) for i in range(1, round(h / NET_M))):
            out.append(f'<geom type="cylinder" fromto="{x0:.3f} {y0:.3f} {z:.3f} {x1:.3f} {y1:.3f} {z:.3f}" {cord} '
                       f'{VIS}/>')
        out.append(f'<geom type="cylinder" fromto="{x0:.3f} {y0:.3f} {h} {x1:.3f} {y1:.3f} {h}" size="0.03" '
                   f'material="venue_steel" {VIS}/>')
    return "\n    ".join(out)


def _distances(venue) -> tuple[str, ...]:
    """The distances of the arcs (every tenth of the reach), as written on the grass and the boards."""
    return tuple(f"{k * venue.reach_m / 10:g}" for k in range(1, 10))


def _sector(venue) -> str:
    """The sector lines, an arc every tenth of the reach (thicker at half), its distance painted beside both lines."""
    c, half, reach = venue.centre, venue.sector_deg / 2, venue.reach_m
    w, wide = (x * min(1.0, 3 * reach / 100) for x in (0.15, 0.35))       # line widths
    out = []
    for s in (-1, 1):
        a = math.radians(s * half)
        r0 = venue.radius
        out.append(_seg((c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a)),
                        (c[0] + reach * math.cos(a), c[1] + reach * math.sin(a)), w, WHITE))
    for k, text in enumerate(_distances(venue), start=1):
        r = venue.radius + k * reach / 10
        out.append(_arc(c, r, -half, half, w if k % 5 else wide, WHITE))
        out += [_label(text, c, r, s * half, s, 0.012 * reach) for s in (-1, 1)]
    return "\n    ".join(out)


def _label(text, c, r, line_deg, side, h) -> str:
    """`text` painted on the grass at distance r from c, just outside the sector line at line_deg (side +1: left),
    upright for someone looking out from the circle; digits h high."""
    dw, gap, t = 0.55 * h, 0.3 * h, 0.15 * h
    width = len(text) * dw + (len(text) - 1) * gap
    a = math.radians(line_deg) + side * math.asin(min(1.0, (width / 2 + h) / r))
    er, et = (math.cos(a), math.sin(a)), (math.sin(a), -math.cos(a))      # outward; to the right looking outward
    px, py = c[0] + r * er[0], c[1] + r * er[1]
    out, (z, hz) = [], _slab(0.005)
    for i, ch in enumerate(text):
        u0 = -width / 2 + dw / 2 + i * (dw + gap)
        for sg in DIGITS.get(ch, ""):
            su, sv, vertical = SEGMENTS[sg]
            u, v = u0 + su * dw, sv * h / 2
            x, y = px + u * et[0] + v * er[0], py + u * et[1] + v * er[1]
            yaw = math.atan2(er[1], er[0]) if vertical else math.atan2(et[1], et[0])
            half = (h / 2 if vertical else dw) / 2 + t / 2
            out.append(f'<geom type="box" pos="{x:.3f} {y:.3f} {z:.4f}" size="{half:.4f} {t / 2:.4f} {hz:.4f}" '
                       f'euler="0 0 {yaw:.4f}" rgba="{WHITE}" {VIS}/>')
    return "".join(out)


def _markers(venue) -> str:
    """An upright distance board (dark digits on white in a dark frame, textures.distance_board) on a post outside
    both sector lines at every arc, beyond the painted distance, facing the circle."""
    c, half, reach = venue.centre, venue.sector_deg / 2, venue.reach_m
    k_ = max(0.35, reach / 100)                                           # the boards' scale
    w, h, top, off = 1.4 * k_, 0.8 * k_, 1.5 * k_, 4.0 * k_                 # size, height of the middle, beyond the line
    out = []
    for k in range(1, 10):
        r = venue.radius + k * reach / 10
        for side in (-1, 1):
            a = math.radians(side * half) + side * math.asin(min(1.0, off / r))
            px, py = c[0] + r * math.cos(a), c[1] + r * math.sin(a)
            o = (math.cos(a), math.sin(a))                                  # out from the circle: the board faces back
            out.append(f'<geom type="cylinder" fromto="{px:.3f} {py:.3f} 0 {px:.3f} {py:.3f} {top:.3f}" '
                       f'size="{0.04 * k_:.3f}" material="venue_steel" {VIS}/>')
            out.append(f'<geom type="box" pos="{px - 0.05 * k_ * o[0]:.3f} {py - 0.05 * k_ * o[1]:.3f} {top:.3f}" '
                       f'size="{w / 2:.3f} {h / 2:.3f} {0.02 * k_:.3f}" xyaxes="{o[1]:.4f} {-o[0]:.4f} 0 0 0 1" '
                       f'material="venue_dist{k - 1}" {VIS}/>')
    return "\n    ".join(out)


def _windsocks(venue) -> str:
    out = []
    for i, p in enumerate(poles(venue)):
        out.append(f'<geom type="cylinder" fromto="{p[0]} {p[1]} 0 {p[0]} {p[1]} {POLE_H}" size="0.06" '
                   f'rgba="0.9 0.9 0.9 1" {VIS}/>')
        out.append(windmod.sock_xml(f"sock{i}"))
    return "\n    ".join(out)


def _peg() -> str:
    return ('<body name="peg" mocap="true" pos="0 0 -50">'
            f'<geom type="cylinder" fromto="0 0 0 0 0 1.6" size="0.05" rgba="1 0 1 1" {VIS}/>'
            f'<geom type="box" pos="0 0.3 1.4" size="0.01 0.3 0.2" rgba="1 0 1 1" {VIS}/></body>')


# ------------------------------------------------------------------------------------------------ the competition
UNIFORM = {"official": ("0.13 0.18 0.34 1", "0.33 0.34 0.37 1", "0.95 0.95 0.95 1"),   # jacket, trousers, cap
           "crew": ("0.1 0.1 0.11 1", "0.18 0.19 0.22 1", "0.1 0.1 0.11 1")}
SKIN = "0.8 0.62 0.5 1"
RIG = 'material="venue_steel"'


def _figure(x, y, yaw, kind="official", z=0.0, hold=None) -> list[str]:
    """A person standing at (x, y, z) facing yaw (rad), 1.77 m: legs, body, arms, head, cap (drawn only); `hold`:
    "flags" (a white and a red flag, down at the sides) or "pole" (the EDM's reflector on its pole)."""
    jacket, trousers, cap = UNIFORM[kind]
    c, s = math.cos(yaw), math.sin(yaw)

    def at(f, l, h):                                            # forward, left, up -> the world
        return f"{x + f * c - l * s:.3f} {y + f * s + l * c:.3f} {z + h:.3f}"
    out = [f'<geom type="capsule" fromto="{at(0, l, 0.08)} {at(0, l, 0.85)}" size="0.065" rgba="{trousers}" {VIS}/>'
           for l in (-0.1, 0.1)]
    out.append(f'<geom type="capsule" fromto="{at(0, 0, 0.98)} {at(0, 0, 1.36)}" size="0.17" rgba="{jacket}" {VIS}/>')
    out += [f'<geom type="capsule" fromto="{at(0, l, 1.45)} {at(0.08, 1.08 * l, 0.88)}" size="0.05" rgba="{jacket}" '
            f'{VIS}/>' for l in (-0.23, 0.23)]
    out.append(f'<geom type="sphere" pos="{at(0, 0, 1.65)}" size="0.11" rgba="{SKIN}" {VIS}/>')
    out.append(f'<geom type="ellipsoid" pos="{at(0.02, 0, 1.73)}" size="0.12 0.12 0.05" euler="0 0 {yaw:.4f}" '
               f'rgba="{cap}" {VIS}/>')
    if hold == "flags":
        for l, rgba in ((-0.26, "0.97 0.97 0.97 1"), (0.26, "0.8 0.1 0.12 1")):
            out.append(f'<geom type="cylinder" fromto="{at(0.1, l, 0.95)} {at(0.16, l, 0.3)}" size="0.01" '
                       f'rgba="0.25 0.2 0.15 1" {VIS}/>')
            out.append(f'<geom type="box" pos="{at(0.18, l + (0.14 if l > 0 else -0.14), 0.5)}" size="0.005 0.14 0.12" '
                       f'euler="0 0 {yaw:.4f}" rgba="{rgba}" {VIS}/>')
    elif hold == "pole":
        out.append(f'<geom type="cylinder" fromto="{at(0.3, -0.25, 0)} {at(0.3, -0.25, 1.9)}" size="0.013" '
                   f'rgba="0.95 0.95 0.95 1" {VIS}/>')
        out.append(f'<geom type="cylinder" pos="{at(0.3, -0.25, 1.95)}" size="0.04 0.04" rgba="0.75 0.77 0.8 1" '
                   f'{VIS}/>')
    return out


def _tower(x, y, h, yaw) -> list[str]:
    """A broadcast camera's scaffold tower at (x, y): four posts with cross bracing, a platform h up with a railing,
    the camera on its head (facing yaw) and its operator."""
    w = 1.0
    corners = [(x + a, y + b) for a, b in ((-w, -w), (w, -w), (w, w), (-w, w))]
    out = [f'<geom type="cylinder" fromto="{px:.2f} {py:.2f} 0 {px:.2f} {py:.2f} {h + 1.0:.2f}" size="0.05" {RIG} {VIS}/>'
           for px, py in corners]
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):          # an X on each face, rails at the top
        out.append(f'<geom type="cylinder" fromto="{ax:.2f} {ay:.2f} 0 {bx:.2f} {by:.2f} {h:.2f}" size="0.03" {RIG} {VIS}/>')
        out.append(f'<geom type="cylinder" fromto="{bx:.2f} {by:.2f} 0 {ax:.2f} {ay:.2f} {h:.2f}" size="0.03" {RIG} {VIS}/>')
        out.append(f'<geom type="cylinder" fromto="{ax:.2f} {ay:.2f} {h + 1.0:.2f} {bx:.2f} {by:.2f} {h + 1.0:.2f}" '
                   f'size="0.03" {RIG} {VIS}/>')
    out.append(f'<geom type="box" pos="{x:.2f} {y:.2f} {h:.2f}" size="{w + 0.15} {w + 0.15} 0.05" '
               f'material="venue_frame" {VIS}/>')
    c, s = math.cos(yaw), math.sin(yaw)
    out.append(f'<geom type="cylinder" fromto="{x:.2f} {y:.2f} {h:.2f} {x:.2f} {y:.2f} {h + 1.3:.2f}" size="0.04" '
               f'material="venue_frame" {VIS}/>')
    out.append(f'<geom type="box" pos="{x:.2f} {y:.2f} {h + 1.42:.2f}" size="0.28 0.13 0.15" euler="0 0 {yaw:.4f}" '
               f'material="venue_frame" {VIS}/>')
    out.append(f'<geom type="cylinder" fromto="{x + 0.28 * c:.2f} {y + 0.28 * s:.2f} {h + 1.44:.2f} {x + 0.62 * c:.2f} '
               f'{y + 0.62 * s:.2f} {h + 1.44:.2f}" size="0.08" material="venue_frame" {VIS}/>')
    return out + _figure(x - 0.6 * c, y - 0.6 * s, yaw, "crew", z=h + 0.05)


def _railcam(x0, x1, y, at) -> list[str]:
    """A rail camera beside the runway: two rails from x0 to x1 on sleepers, the dolly at x = `at`, its camera turned
    to the runway (+y if y < 0)."""
    side = 1 if y < 0 else -1
    out = [f'<geom type="box" pos="{(x0 + x1) / 2:.2f} {y + d:.2f} 0.06" size="{(x1 - x0) / 2:.2f} 0.025 0.04" {RIG} {VIS}/>'
           for d in (-0.3, 0.3)]
    out += [f'<geom type="box" pos="{x:.2f} {y:.2f} 0.015" size="0.07 0.45 0.02" material="venue_frame" {VIS}/>'
            for x in np_range(x0 + 0.3, x1 - 0.3, 1.5)]
    out.append(f'<geom type="box" pos="{at:.2f} {y:.2f} 0.25" size="0.45 0.42 0.12" material="venue_frame" {VIS}/>')
    out.append(f'<geom type="cylinder" fromto="{at:.2f} {y:.2f} 0.37 {at:.2f} {y:.2f} 1.05" size="0.05" {RIG} {VIS}/>')
    out.append(f'<geom type="box" pos="{at:.2f} {y:.2f} 1.15" size="0.13 0.25 0.12" material="venue_frame" {VIS}/>')
    out.append(f'<geom type="cylinder" fromto="{at:.2f} {y + side * 0.25:.2f} 1.16 {at:.2f} {y + side * 0.55:.2f} 1.16" '
               f'size="0.07" material="venue_frame" {VIS}/>')
    return out


def _edm(x, y, yaw) -> list[str]:
    """The EDM that measures the throws: a tripod, the instrument (its lens towards yaw) and its operator."""
    c, s = math.cos(yaw), math.sin(yaw)
    out = [f'<geom type="cylinder" fromto="{x + 0.45 * math.cos(a):.3f} {y + 0.45 * math.sin(a):.3f} 0 {x:.3f} {y:.3f} '
           f'1.35" size="0.015" rgba="0.75 0.7 0.55 1" {VIS}/>' for a in (yaw, yaw + 2.1, yaw - 2.1)]
    out.append(f'<geom type="box" pos="{x:.3f} {y:.3f} 1.5" size="0.1 0.09 0.14" euler="0 0 {yaw:.4f}" '
               f'rgba="0.9 0.91 0.9 1" {VIS}/>')
    out.append(f'<geom type="cylinder" fromto="{x + 0.08 * c:.3f} {y + 0.08 * s:.3f} 1.55 {x + 0.22 * c:.3f} '
               f'{y + 0.22 * s:.3f} 1.55" size="0.045" rgba="0.12 0.12 0.13 1" {VIS}/>')
    return out + _figure(x - 0.55 * c, y - 0.55 * s, yaw, hold=None)


def _crew(venue) -> str:
    """The competition around the throw (the open stadium; drawn only, nothing orange or magenta, nothing between
    the athlete's cameras and the windsocks): the judges by the landing area outside both sector lines with their
    flags and one holding the EDM's reflector, the EDM beside the foul line with its operator, a judge at the foul
    line; the broadcast's cameras: a tower under the athlete's side camera (behind it, out of its view), platforms at
    the front of the stands and a rail camera beside a runway."""
    c, half, reach, r0 = venue.centre, venue.sector_deg / 2, venue.reach_m, venue.radius

    def polar(r, deg):
        return c[0] + r * math.cos(math.radians(deg)), c[1] + r * math.sin(math.radians(deg))

    def facing(p, q):
        return math.atan2(q[1] - p[1], q[0] - p[0])
    out = []
    land = r0 + 0.2 * reach                                             # where the judges stand
    for side in (-1, 1):
        p = polar(land, side * (half + math.degrees(math.asin(min(1.0, 3.0 / land)))))
        out += _figure(*p, facing(p, c), hold="flags")
    p = polar(r0 + 0.15 * reach, half + math.degrees(math.asin(min(1.0, 2.2 / (r0 + 0.15 * reach)))))
    out += _figure(*p, facing(p, c), hold="pole")
    near = r0 + 1.5 + (CAGE_MOUTH if venue.cage_m else 0.0)             # beside the foul line (outside a cage)
    e = polar(near, -(half + 25.0))
    out += _edm(*e, facing(e, polar(land, 0.0)))
    j = polar(near, half + 22.0)
    out += _figure(*j, facing(j, c), hold="flags")
    pos, look, _ = layout(venue)["side"]                                # a tower under the side camera (behind it)
    yaw = math.atan2(look[1] - pos[1], look[0] - pos[0])
    out += _tower(pos[0] - 4.5 * math.cos(yaw), pos[1] - 4.5 * math.sin(yaw), pos[2] - 2.0, yaw)
    for x, sy in ((0.0, -1), (45.0, -1), (20.0, 1)):                    # platforms at the front of the stands
        y, yaw = sy * (FRONT + 1.6), -sy * math.pi / 2
        out.append(f'<geom type="box" pos="{x} {y:.2f} 1.9" size="1.3 1.1 0.08" material="venue_frame" {VIS}/>')
        out += _figure(x - 0.5, y + 0.5 * sy, yaw, "crew", z=1.98)
        out.append(f'<geom type="box" pos="{x + 0.3} {y:.2f} 3.35" size="0.13 0.28 0.15" material="venue_frame" {VIS}/>')
        out.append(f'<geom type="cylinder" fromto="{x + 0.3} {y:.2f} 1.98 {x + 0.3} {y:.2f} 3.2" size="0.04" '
                   f'material="venue_frame" {VIS}/>')
    if venue.kind == "arc":
        out += _railcam(-36.0, -4.0, -(venue.runway_width / 2 + 1.6), -14.0)
    return "\n    ".join(out)


# ------------------------------------------------------------------------------------------------ the model's finish
ROBOT_LOOK = {"g1_m_metal": {"rgba": "0.55 0.565 0.6 1", "specular": "0.45", "shininess": "0.55"},
              "g1_m_black": {"rgba": "0.1 0.105 0.115 1", "specular": "0.35", "shininess": "0.6"}}
JAVELIN = {"tip": "venue_jav_head", "shaft": "venue_jav_shaft", "tail": "venue_jav_tail"}
GRIP_M = 0.15                          # the javelin's cord grip over its centre of mass (TR 32.2: 150-160 mm)
BAND_M = 0.45                          # a red band on the shaft ahead of the grip (paint: a visual geom)


def _touch_up(root: ET.Element, variant: str, camera: bool = False) -> None:
    """The finished model's look (visual only): the robot's materials (ROBOT_LOOK), the javelin's metal head, its
    shaft and tail, a cord grip and a painted band (visual geoms without mass or contacts: they are not in the body's
    collision bounds, smaller than its geoms' bounding spheres), the variant's headlight, far plane, haze and shadow
    box; `camera` (the players' images): the robot's CAMERA_LOD meshes, no light casting shadows."""
    if camera:
        lods = R.BODY.decl["body"]["meshes"]
        for m in root.iter("mesh"):
            f = Path(m.get("file") or "")
            if f.parent.name == lods["standard"] and (f.parent.parent / lods[CAMERA_LOD] / f.name).is_file():
                m.set("file", str(f.parent.parent / lods[CAMERA_LOD] / f.name))
        for li in root.iter("light"):
            li.set("castshadow", "false")
    for m in root.iter("material"):
        m.attrib.update(ROBOT_LOOK.get(m.get("name"), {}))
    imp = next((b for b in root.iter("body") if b.get("name") == "implement"), None)
    geoms = {g.get("name"): g for g in ([] if imp is None else imp.findall("geom"))}
    if imp is not None and set(JAVELIN) <= set(geoms):
        for name, mat in JAVELIN.items():
            geoms[name].attrib.pop("rgba", None)
            geoms[name].set("material", mat)
        r = float(geoms["shaft"].get("size").split()[0])
        for a, b, dr, mat in ((-GRIP_M / 2, GRIP_M / 2, 0.0025, "venue_jav_grip"),
                              (GRIP_M / 2, GRIP_M / 2 + BAND_M, 0.0004, "venue_jav_band")):
            ET.SubElement(imp, "geom", type="cylinder", fromto=f"{a} 0 0 {b} 0 0", size=f"{r + dr}", mass="0",
                          contype="0", conaffinity="0", material=mat)
    vis = root.find("visual")
    amb, dif = HEADLIGHT[variant]
    vis.find("headlight").attrib.update(ambient=amb, diffuse=dif)
    if variant == "stadium":
        vis.find("map").attrib.update(zfar="40", haze="0.12", shadowclip="5")   # the towers within 800 m; the sky's
                                                                                # own haze; the sun's shadows over the
                                                                                # whole bowl (no acne at the box's edge)
        vis.find("rgba").set("haze", "0.7 0.8 0.9 1")


def cameras(venue) -> list[dict]:
    """The athlete's two views: from behind the throw down the sector, and from beside the landing area."""
    lay = layout(venue)
    return [{"name": n, "pos": lay[n][0], "lookat": lay[n][1], "fovy_deg": lay[n][2], "width": 640, "height": 360}
            for n in ("behind", "side")]
