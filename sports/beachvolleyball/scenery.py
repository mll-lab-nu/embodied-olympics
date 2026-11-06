"""The venue's looks (MJCF, nothing here collides or touches the physics): an official competition's centre court in
deep blue, white and the sand's colour. Two variants (sport.toml [scene] variant, RO_SCENE_VARIANT overrides it for
robustness tests; the generated tasks use the default). Both have the court (sand with its grain, relief and
footprints, blue tapes, a black mesh net with its white bands, striped antennae, padded posts), its people at FIVB's
positions (the first referee on his stand, the second referee, the scorer's table with two officials, two line judges
with flags, four ball retrievers, camera operators), the teams' areas (chairs under umbrellas), printed boards at the
free zone's edge, a closed bowl of four stands full of spectators, a big screen over one end stand and the broadcast
camera's tower behind the other:
  outdoor  in the late afternoon sun: floodlight masts at the bowl's corners (the court's sand glows in their pool),
           a cable camera over the court, the sea and the far shore in the haze beyond the bowl, a painted sky (clouds
           and the sun's glow);
  arena    an indoor hall: the sand pit on the hall floor, higher stands, the event's banner on the far wall, a dark
           roof with its trusses and lamp banks, lights on the court, no sky.
Everything is laid out from court.py's constants when the scene is built (the court, the net, the free zone, the
stands). The shading is static and cheap for a CPU renderer: the sun (or the lamps) and a fill, no shadow maps (they
would draw the scene twice); the venue's shadows baked on the sand along the light, soft discs under the robots and
the ball (mocap, placed by the plugin's render state), the sand's relief baked into its texture along the sun, the
spectators painted on the stands' slopes (one textured quad a stand, a few seated in 3-D in front). The many small
parts are batched into one mesh per colour (a CPU renderer pays per geom). Text shows only the sport's name. No
yellow and no orange: those are the ball's and the windsocks' colours in the images (builtin_players.yellow /
orange). Run as a script, it writes the textures (the sand, the sky, the crowd, the banner, the boards' print, the
sea) into scene/."""
from __future__ import annotations

import functools
import math
import os
import random

import tomllib

import numpy as np

import court

VIS = 'contype="0" conaffinity="0"'
HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "scene")
VARIANTS = ("arena", "outdoor")
DRESSING = ("near", "far", "print", "haze", "flood", "shade_core", "shade_rim", "footprints", "contact")
                                                 # the meshes that only dress the venue (its people and furniture, the
                                                 # stands, the prints, the haze, the floodlights, the baked shadows, the
                                                 # footprints): world.scene_assets gives them as files that the players'
                                                 # cameras draw as nothing ([observation.camera_lod]); the court's
                                                 # tapes, net, antennae and posts, the sand and the sea stay
SUN = (0.35, 0.25, -1.0)                         # outdoor: the sun's direction (the directional light)
LAMPS = (0.06, 0.04, -1.0)                       # arena: the lamp banks' light, nearly straight down
MESH = 0.10                                      # m: the net's squares
FREE_END, FREE_SIDE = 3.5, 3.0                   # m: the free zone, from the end lines and the sidelines to the boards
NEAR, END_GAP = 8.0, 1.5                         # m: the near sideline to the near stand (between them: the scorer's
                                                 # table, the teams' parasols, the sideline camera); the end boards to
                                                 # the end stands
SEA_GAP = 14.0                                   # m: the far boards to the surf (outdoor: beyond the far stand)
POOL = 0.12                                      # outdoor: the floodlights' pool on the court (the court's sand glows)
BOARD_H, PANEL_M = 0.9, 2.1                      # m: the boards' height; a printed panel's width (scene/ads.png: 3)
ROW_RISE, ROW_DEPTH, FRONT_H, WALL = 0.48, 0.8, 1.1, 0.25    # m: a row of the stands; their front wall's height and
                                                 # the walls' thickness
CROWD_M, CROWD_ROWS = 8.0, 4                     # m and rows of the painted crowd (scene/crowd.png), tiled
ROW_VIEW = 0.62                                  # m: a row's height in that picture (as a camera above the court sees it)
ROWS = {"outdoor": (9, 7, 8), "arena": (14, 9, 12)}         # the stands' rows: the far side, the near side, each end
HALL_H = 15.0                                    # m: the hall's height
WHITE, NET, TAPE, RED, STEEL = "0.95 0.95 0.95 1", "0.04 0.04 0.05 1", "0.1 0.32 0.82 1", "0.85 0.12 0.15 1", \
    "0.72 0.74 0.78 1"
VEIL = "0.04 0.04 0.05 0.2"                      # the net seen from afar: its cords' haze
NAVY, PAD = "0.06 0.11 0.3 1", "0.1 0.2 0.5 1"
STAND = "0.86 0.88 0.9 1"                       # the stands' back walls: painted steel
SKINS = ("0.85 0.66 0.55 1", "0.55 0.4 0.3 1", "0.72 0.55 0.42 1")
HAIR = ("0.12 0.1 0.08 1", "0.3 0.2 0.12 1", "0.2 0.2 0.2 1")
FANS = ("0.93 0.93 0.92 1", "0.93 0.93 0.92 1", "0.8 0.82 0.84 1", "0.58 0.72 0.86 1", "0.16 0.22 0.4 1",
        "0.72 0.28 0.25 1", "0.3 0.42 0.7 1")          # the spectators' shirts: mostly white and light, team colours
OFFICIAL, SHORTS, TABLE, CAMERA = "0.1 0.18 0.4 1", "0.14 0.14 0.17 1", "0.9 0.91 0.93 1", "0.16 0.16 0.18 1"
HILLS, CITY = "0.46 0.56 0.58 1", ("0.66 0.7 0.78 1", "0.6 0.65 0.73 1", "0.72 0.76 0.83 1")   # in the haze
COAST_Y = 290.0                                  # m: the far shore across the bay (inside the cameras' 400 m)
FOOT = "0.5 0.4 0.26"                            # footprints: darker, damper sand
FLOOR, WALL_C, ROOF, TRUSS = "0.16 0.17 0.2 1", "0.1 0.11 0.14 1", "0.06 0.065 0.08 1", "0.33 0.35 0.38 1"
LAMP = "1 0.98 0.93 1"
SHADE = "0.25 0.18 0.1"                          # the shadows' colour (baked and the discs)
CELL = 0.02                                      # m: the raster of the baked shadows
SHADOWS = ("r0", "r1", "r2", "r3", "ball")       # mocap shadow discs, in this order after the ball
FONTS = ("/usr/share/fonts/truetype/noto/NotoSans-CondensedBlackItalic.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-BoldOblique.ttf")
NAME = "BEACH VOLLEYBALL"                        # the only text in the venue


@functools.lru_cache(maxsize=1)
def _toml_variant() -> str:
    """sport.toml [scene] variant, else outdoor; read once (render_state asks at every step, for the shadows)."""
    with open(os.path.join(HERE, "sport.toml"), "rb") as f:
        return (tomllib.load(f).get("scene") or {}).get("variant", "outdoor")


def variant() -> str:
    """The scene variant: RO_SCENE_VARIANT, else sport.toml [scene] variant, else outdoor."""
    v = os.environ.get("RO_SCENE_VARIANT") or _toml_variant()
    if v not in VARIANTS:
        raise ValueError(f"scene variant {v!r}: one of {VARIANTS}")
    return v


def light_dir(v=None):
    return SUN if (v or variant()) == "outdoor" else LAMPS


def headlight(v=None) -> str:
    """The camera's own light: ambient only, nearly (the sky's light from everywhere); dimmer indoors."""
    return "0.35 0.35 0.37" if (v or variant()) == "outdoor" else "0.26 0.26 0.28"


def sky(v=None) -> str:
    """The skybox: the painted sky outdoors (scene/sky.png, a cube map); indoors the hall's darkness beyond the walls."""
    if (v or variant()) == "outdoor":
        return f'<texture name="sky" type="skybox" file="{os.path.join(TEX, "sky.png")}" gridsize="3 4" ' \
               f'gridlayout=".U..LFRB.D.."/>'
    return '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.07 0.075 0.09" rgb2="0.03 0.03 0.04" ' \
           'width="64" height="64"/>'


def ring():
    """The court's half lengths and the boards' (the free zone inside them), from court.py now."""
    L, W = court.HALF_L, court.HALF_W
    return L, W, L + FREE_END, W + FREE_SIDE


class Batch:
    """Closed triangle meshes gathered per colour: one mesh, one geom and one material (matte unless `specular`) a
    colour."""

    def __init__(self, specular=0.08):
        self.parts: dict[str, tuple[list, list]] = {}
        self.specular = specular

    def add(self, colour, verts, faces):
        vs, fs = self.parts.setdefault(colour, ([], []))
        n = len(vs)
        vs += [[float(x) for x in v] for v in verts]
        fs += [[a + n, b + n, c + n] for a, b, c in faces]

    def box(self, colour, centre, half, yaw=0.0):
        """A box, upright, turned by yaw about the vertical."""
        c, h = np.asarray(centre, float), np.asarray(half, float)
        R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        corners = [c + R @ (np.array(s) * h) for s in
                   ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
        self.add(colour, corners, ((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                                   (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)))

    def rod(self, colour, p0, p1, r, sides=8):
        """A prism of `sides` round the segment p0 -> p1 (a cylinder), capped."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        a = (p1 - p0) / np.linalg.norm(p1 - p0)
        u = np.cross(a, [0, 0, 1] if abs(a[2]) < 0.9 else [1, 0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(a, u)
        ring_ = [r * (math.cos(2 * math.pi * k / sides) * u + math.sin(2 * math.pi * k / sides) * w)
                 for k in range(sides)]
        verts = [p0 + q for q in ring_] + [p1 + q for q in ring_] + [p0, p1]
        faces = []
        for k in range(sides):
            j = (k + 1) % sides
            faces += [(k, j, sides + j), (k, sides + j, sides + k), (2 * sides, j, k), (2 * sides + 1, sides + k, sides + j)]
        self.add(colour, verts, faces)

    def slab(self, colour, P, u0, u1, poly):
        """A prism across u0..u1 of a stand's frame P (stand_frame) whose section is the convex polygon `poly` of
        (w, z) points."""
        n = len(poly)
        verts = [P(u, w, z) for u in (u0, u1) for w, z in poly]
        faces = [(0, k + 1, k) for k in range(1, n - 1)] + [(n, n + k, n + k + 1) for k in range(1, n - 1)]
        for k in range(n):
            j = (k + 1) % n
            faces += [(k, j, n + j), (k, n + j, n + k)]
        self.add(colour, verts, faces)

    def leaf(self, colour, centre, length, width, yaw, droop):
        """A palm frond: a flat diamond, drooping by `droop` rad, pointing along yaw."""
        c, s = math.cos(yaw), math.sin(yaw)
        d = np.array([c * math.cos(droop), s * math.cos(droop), -math.sin(droop)])
        side = np.array([-s, c, 0.0])
        up = np.cross(d, side)
        p = np.asarray(centre, float)
        verts = [p - length * d, p + length * d, p - width * side, p + width * side, p + 0.03 * up, p - 0.03 * up]
        self.add(colour, verts, ((0, 3, 4), (3, 1, 4), (1, 2, 4), (2, 0, 4), (0, 5, 3), (3, 5, 1), (1, 5, 2), (2, 5, 0)))

    def blob(self, colour, centre, radii, n=8, m=5):
        """A low-poly ellipsoid: n around, m from pole to pole."""
        c, r = np.asarray(centre, float), np.asarray(radii, float)
        verts = [c - r * (0, 0, 1)]
        for i in range(1, m):
            th = math.pi * i / m - math.pi / 2
            verts += [c + r * (math.cos(th) * math.cos(2 * math.pi * j / n), math.cos(th) * math.sin(2 * math.pi * j / n),
                               math.sin(th)) for j in range(n)]
        verts.append(c + r * (0, 0, 1))
        faces = [(0, 1 + (j + 1) % n, 1 + j) for j in range(n)]
        for i in range(m - 2):
            a, b = 1 + i * n, 1 + (i + 1) * n
            faces += [f for j in range(n) for f in ((a + j, a + (j + 1) % n, b + (j + 1) % n), (a + j, b + (j + 1) % n, b + j))]
        a = 1 + (m - 2) * n
        faces += [(a + j, a + (j + 1) % n, len(verts) - 1) for j in range(n)]
        self.add(colour, verts, faces)

    def triangles(self, skip=()) -> np.ndarray:
        """Every triangle but those of the colours in skip, (n, 3, 3)."""
        return np.concatenate([np.asarray(vs)[np.asarray(fs)] for c, (vs, fs) in self.parts.items() if c not in skip])

    def xml(self, name="decor", emission=None):
        """(<asset> meshes and materials, <worldbody> geoms); with an emission each colour glows by it (things in the
        haze, the lamps)."""
        assets, geoms = [], []
        for k, (colour, (vs, fs)) in enumerate(sorted(self.parts.items())):
            v = " ".join(f"{x:.4f}" for p in vs for x in p)
            f = " ".join(str(i) for t in fs for i in t)
            glow = f'emission="{emission}" specular="0"' if emission is not None else f'specular="{self.specular}"'
            assets.append(f'<mesh name="{name}{k}" inertia="shell" vertex="{v}" face="{f}"/>'
                          f'<material name="{name}{k}" rgba="{colour}" {glow} shininess="0.4"/>')
            geoms.append(f'<geom type="mesh" mesh="{name}{k}" material="{name}{k}" {VIS}/>')
        return "".join(assets), "".join(geoms)


class Quads:
    """Textured quads gathered per material, one mesh each. Corners: bottom-left, bottom-right, top-right, top-left
    as seen from the side that shows; the picture's u runs u0 -> u1 across, v from v0 at the bottom to v1 at the top
    (a texture's top row is v = 0; it repeats past 0..1)."""

    def __init__(self):
        self.parts: dict[str, tuple[list, list, list]] = {}

    def add(self, material, corners, u0=0.0, u1=1.0, v0=1.0, v1=0.0):
        vs, ts, fs = self.parts.setdefault(material, ([], [], []))
        n = len(vs)
        vs += [[float(x) for x in p] for p in corners]
        ts += [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
        fs += [[n, n + 1, n + 2], [n, n + 2, n + 3]]

    def xml(self, name="print"):
        assets, geoms = [], []
        for k, (mat, (vs, ts, fs)) in enumerate(sorted(self.parts.items())):
            v = " ".join(f"{x:.4f}" for p in vs for x in p)
            t = " ".join(f"{x:.4f}" for p in ts for x in p)
            f = " ".join(str(i) for tri in fs for i in tri)
            assets.append(f'<mesh name="{name}{k}" inertia="shell" vertex="{v}" texcoord="{t}" face="{f}"/>')
            geoms.append(f'<geom type="mesh" mesh="{name}{k}" material="{mat}" {VIS}/>')
        return "".join(assets), "".join(geoms)


def stand_frame(centre, out):
    """A frame on a side of the court: P(u, w, z) with u to the right seen from the court, w away from the court
    (along `out`), z up, from `centre` on the ground; and its yaw (Batch.box's x along u, y along w)."""
    n = np.array([out[0], out[1], 0.0], float)
    t = np.array([n[1], -n[0], 0.0])
    c = np.array([centre[0], centre[1], 0.0])
    return (lambda u, w, z: c + u * t + w * n + np.array([0.0, 0.0, z])), math.atan2(t[1], t[0])


def lbox(b, colour, P, yaw, u0, u1, w0, w1, z0, z1):
    """A box between u0..u1, w0..w1, z0..z1 of a frame."""
    b.box(colour, P((u0 + u1) / 2, (w0 + w1) / 2, (z0 + z1) / 2), ((u1 - u0) / 2, (w1 - w0) / 2, (z1 - z0) / 2), yaw)


def print_on(q, material, P, u0, u1, w, z0, z1, uv=None):
    """A printed face across u0..u1 at w, z0..z1 of a frame, facing the court; its picture tiled by PANEL_M across
    (or the picture's u range `uv`)."""
    a, b = uv or (0.0, (u1 - u0) / (3 * PANEL_M))
    q.add(material, [P(u0, w, z0), P(u1, w, z0), P(u1, w, z1), P(u0, w, z1)], a, b)


# ------------------------------------------------------------------------------------------------ the court
def tapes(b: Batch):
    """The court's boundary tapes (6 cm, blue) on the sand (no service line: the official rule)."""
    L, W, t = court.HALF_L, court.HALF_W, 0.03
    for x, y, sx, sy in ((0, W, L + t, t), (0, -W, L + t, t), (L, 0, t, W), (-L, 0, t, W)):
        b.box(TAPE, (x, y, 0.003), (sx, sy, 0.003))


def net(b: Batch):
    """The net: black cords every MESH m to its ends, a white band at the top (8 cm) and at the bottom (5 cm), the side
    bands (5 cm) over the sidelines inside the antennae, the edge cords and the cables to the posts; a faint dark
    veil over the mesh (the cords' haze from afar, where the cords themselves are thinner than a pixel)."""
    H, top, bottom, A = court.NET_HALF, court.NET_TOP, court.NET_TOP - court.NET_DEPTH, court.ANTENNA_Y
    b.box(VEIL, (0, 0, (top + bottom) / 2), (0.0005, H, (top - bottom) / 2 - 0.05))
    for y in np.arange(-H, H + 1e-9, MESH):
        b.box(NET, (0, y, (top + bottom) / 2), (0.0015, 0.0015, (top - bottom) / 2))
    for z in np.arange(bottom, top + 1e-9, MESH):
        b.box(NET, (0, 0, z), (0.0015, H, 0.0015))
    b.box(WHITE, (0, 0, top - 0.04), (0.006, H, 0.04))
    b.box(WHITE, (0, 0, bottom + 0.025), (0.006, H, 0.025))
    for s in (-1, 1):
        b.box(WHITE, (0, s * (A - 0.035), (top + bottom) / 2), (0.007, 0.025, (top - bottom) / 2))
        post = H + 0.35
        b.rod(NET, (0, s * H, bottom), (0, s * H, top), 0.006, 4)
        for z in (top - 0.04, bottom + 0.025):
            b.rod(NET, (0, s * H, z), (0, s * post, z + 0.03), 0.005, 4)


def antennae(b: Batch):
    """Two antennae at the outer edge of the side bands, red and white in 10 cm stripes."""
    for s in (-1, 1):
        for k, z in enumerate(np.arange(court.NET_TOP - court.NET_DEPTH, court.ANTENNA_TOP - 1e-9, 0.1)):
            b.rod(RED if k % 2 == 0 else WHITE, (0, s * court.ANTENNA_Y, z),
                  (0, s * court.ANTENNA_Y, min(court.ANTENNA_TOP, z + 0.1)), 0.01)


def posts(b: Batch):
    """The posts 0.35 m beyond the net's ends: padded to the top (dark blue, two white rings), a steel cap."""
    y, top = court.NET_HALF + 0.35, court.NET_TOP + 0.15
    for s in (-1, 1):
        b.rod(PAD, (0, s * y, 0), (0, s * y, top), 0.11, 12)
        for z in (top - 0.32, top - 0.2):
            b.rod(WHITE, (0, s * y, z), (0, s * y, z + 0.05), 0.113, 12)
        b.rod(STEEL, (0, s * y, top), (0, s * y, top + 0.03), 0.06, 8)


def person(b: Batch, x, y, yaw, shirt, skin, hair, seated=False, z=0.0, k=1.0):
    """A person 1.75 m tall (times k) facing yaw, standing on z or seated (a seat 0.45 m up): legs, a shirt, arms at
    the sides, a head with its hair. Returns at(forward, left, up) in the person's frame (for what they hold)."""
    c, s = math.cos(yaw), math.sin(yaw)

    def at(f, side, h):                                 # forward, to the left, up
        return (x + k * (f * c - side * s), y + k * (f * s + side * c), z + k * h)

    def box(colour, f, side, h, half):
        b.box(colour, at(f, side, h), [k * v for v in half], yaw)
    hip = 0.5 if seated else 0.9
    for side in (-0.1, 0.1):
        if seated:
            box(SHORTS, 0.18, side, 0.5, (0.22, 0.075, 0.075))
            box(SHORTS, 0.38, side, 0.24, (0.06, 0.06, 0.24))
        else:
            box(SHORTS, 0, side, 0.45, (0.075, 0.075, 0.45))
    box(shirt, 0, 0, hip + 0.3, (0.12, 0.2, 0.3))
    for side in (-0.26, 0.26):
        box(shirt, 0, side, hip + 0.45, (0.06, 0.06, 0.15))
        box(skin, 0.02, side, hip + 0.15, (0.05, 0.05, 0.16))
    b.blob(skin, at(0, 0, hip + 0.75), (0.1 * k, 0.09 * k, 0.12 * k), 8, 5)
    b.blob(hair, at(-0.02, 0, hip + 0.79), (0.1 * k, 0.095 * k, 0.09 * k), 8, 4)
    return at


def referee_stand(b: Batch):
    """The first referee's stand beside the far post (his eyes about 0.5 m above the net), the referee on it."""
    y0, h = court.NET_HALF + 1.05, max(0.5, court.NET_TOP - 1.15)
    for dx in (-0.3, 0.3):
        for dy in (-0.3, 0.3):
            b.rod(STEEL, (dx, y0 + dy, 0), (dx, y0 + dy, h), 0.022, 6)
        for k in range(1, int(h / 0.3) + 1):             # the ladder's rungs at the back
            b.rod(STEEL, (dx, y0 + 0.3, 0.3 * k), (-dx, y0 + 0.3, 0.3 * k), 0.012, 4)
    b.box(PAD, (0, y0, h), (0.36, 0.36, 0.03))
    b.box(PAD, (0, y0 - 0.33, h + 0.5), (0.36, 0.03, 0.08))     # the rail in front of him
    for dx in (-0.33, 0.33):
        b.rod(STEEL, (dx, y0 - 0.33, h), (dx, y0 - 0.33, h + 0.45), 0.015, 4)
    person(b, 0, y0 + 0.05, -math.pi / 2, OFFICIAL, SKINS[0], HAIR[1], z=h + 0.03)


def boards(b: Batch, q: Quads):
    """Advertising boards round the free zone: navy boxes, their faces towards the court printed (scene/ads.png)."""
    _, _, bx, by = ring()
    for centre, out, half in (((0, by), (0, 1), bx), ((0, -by), (0, -1), bx), ((bx, 0), (1, 0), by - 0.05),
                              ((-bx, 0), (-1, 0), by - 0.05)):
        P, yaw = stand_frame(centre, out)
        lbox(b, NAVY, P, yaw, -half, half, 0, 0.08, 0, BOARD_H)
        print_on(q, "ads", P, -half, half, -0.003, 0.03, BOARD_H - 0.03)


def officials(b: Batch, q: Quads):
    """The match's people round the court (FIVB's positions): the scorer's table behind the near boards (its front
    printed) with two officials, the second referee by the near post, two line judges with their flags at opposite
    corners, a ball retriever in each corner of the free zone, camera operators at the court's side."""
    L, W, bx, by = ring()
    P, yaw = stand_frame((0, -(by + 1.0)), (0, -1))
    lbox(b, TABLE, P, yaw, -1.0, 1.0, 0, 0.6, 0.72, 0.76)
    lbox(b, NAVY, P, yaw, -1.0, 1.0, 0, 0.04, 0, 0.72)
    print_on(q, "ads", P, -1.0, 1.0, -0.003, 0.05, 0.68, (0.0, 1.0 / 3))
    for k, u in enumerate((-0.45, 0.45)):
        p = P(u, 0.85, 0)
        b.box(NAVY, P(u, 0.95, 0.45), (0.22, 0.2, 0.03), yaw)
        person(b, p[0], p[1], math.pi / 2, OFFICIAL, SKINS[k + 1], HAIR[k], seated=True)
    person(b, 0.6, -(court.NET_HALF + 0.8), math.pi / 2, OFFICIAL, SKINS[2], HAIR[0])
    for s in (-1, 1):                                  # line judges: on the corners' diagonals, facing the court
        at = person(b, s * (L + 1.2), s * (W + 1.2), math.atan2(-s, -s), OFFICIAL, SKINS[1 - s // 2], HAIR[2])
        b.rod(STEEL, at(0.12, -0.3, 0.75), at(0.12, -0.3, 1.25), 0.01, 4)
        b.box(RED, at(0.12, -0.3 - 0.17, 1.12), (0.01, 0.17, 0.12), math.atan2(-s, -s))
    for sx in (-1, 1):                                 # ball retrievers, smaller, in white
        for sy in (-1, 1):
            person(b, sx * (bx - 0.45), sy * (by - 0.45), math.atan2(-sy, -sx), WHITE, SKINS[(sx + sy + 2) % 3],
                   HAIR[1], k=0.8)
    for x, y, face in ((-(L + 2.2), -(by - 0.5), 0.6), (L + 2.2, -(by - 0.5), math.pi - 0.6),
                       (L + 2.2, by - 0.5, math.pi + 0.6)):                    # camera operators
        at = person(b, x, y, face, CAMERA, SKINS[0], HAIR[0])
        b.box(CAMERA, at(0.12, -0.16, 1.62), (0.18, 0.07, 0.09), face)
        b.rod(CAMERA, at(0.28, -0.16, 1.62), at(0.42, -0.16, 1.62), 0.045, 8)


def team_area(b: Batch, x, y):
    """A team's area behind the near boards: two navy chairs under a navy and white umbrella."""
    top = np.array([x, y, 2.3])
    b.rod(WHITE, (x, y, 0), top, 0.025, 6)
    for k in range(8):
        a0, a1 = 2 * math.pi * k / 8, 2 * math.pi * (k + 1) / 8
        rim = [top + [1.1 * math.cos(a), 1.1 * math.sin(a), -0.35] for a in (a0, a1)]
        b.add(NAVY if k % 2 else WHITE, [top + [0, 0, 0.12], *rim], ((0, 1, 2), (0, 2, 1)))
    for dx in (-0.35, 0.35):
        b.box(NAVY, (x + dx, y, 0.42), (0.22, 0.2, 0.03))
        b.box(NAVY, (x + dx, y - 0.2, 0.7), (0.22, 0.02, 0.28))
        for ex in (-0.18, 0.18):
            b.rod(STEEL, (x + dx + ex, y + 0.15, 0), (x + dx + ex, y + 0.15, 0.42), 0.012, 4)
            b.rod(STEEL, (x + dx + ex, y - 0.18, 0), (x + dx + ex, y - 0.18, 0.42), 0.012, 4)


# ------------------------------------------------------------------------------------------------ the stands
def stand(b: Batch, q: Quads, centre, out, length, rows, seed):
    """A grandstand along a side, `centre` the middle of its front on the ground, rising away along `out`: the front
    wall printed, the spectators painted on the seats' slope (the picture tiled, shifted by seed) with a few seated
    in 3-D in the front row, the closed sides, the back wall above the top row printed towards the court. Returns
    its frame and the top row's (w, z)."""
    P, yaw = stand_frame(centre, out)
    h, wt, zt = length / 2, WALL + rows * ROW_DEPTH, FRONT_H + rows * ROW_RISE
    lbox(b, NAVY, P, yaw, -h, h, 0, WALL, 0, FRONT_H)
    print_on(q, "ads", P, -h, h, -0.003, 0.08, FRONT_H - 0.08)
    g = random.Random(seed)
    u0 = g.uniform(0, 1)
    q.add("crowd", [P(-h, WALL, FRONT_H), P(h, WALL, FRONT_H), P(h, wt, zt), P(-h, wt, zt)], u0, u0 + length / CROWD_M,
          rows / CROWD_ROWS, 0.0)
    for u in np.arange(-h + 0.6, h - 0.5, 0.55):        # the front row in 3-D, facing the court
        if g.random() < 0.4:
            p = P(u + g.uniform(-0.05, 0.05), WALL + 0.32, FRONT_H - 0.42)
            person(b, p[0], p[1], yaw - math.pi / 2, g.choice(FANS), g.choice(SKINS), g.choice(HAIR), True, p[2])
    for u in (-h - 0.2, h):
        b.slab(NAVY, P, u, u + 0.2, [(0, 0), (wt, 0), (wt, zt + 0.5), (0, FRONT_H + 0.5)])
    lbox(b, STAND, P, yaw, -h, h, wt, wt + WALL, 0, zt + 1.0)
    print_on(q, "ads", P, -h, h, wt - 0.003, zt + 0.15, zt + 0.95)
    return P, yaw, wt, zt


def stands(b: Batch, q: Quads, rows) -> dict:
    """A bowl of four stands: the long sides behind the far boards and behind the near side's officials (and the
    sideline camera) run on past the ends, so the end stands between them close the corners. Their frames and tops by
    side."""
    _, W, bx, by = ring()
    far, near, end = rows
    lo, hi = -(W + NEAR), by + 0.6                     # the end stands from the near stand's front to the far one's
    long = 2 * (bx + END_GAP + WALL + end * ROW_DEPTH + WALL)
    out = {"far": stand(b, q, (0, hi), (0, 1), long, far, 1), "near": stand(b, q, (0, lo), (0, -1), long, near, 2)}
    for s in (-1, 1):
        out[s] = stand(b, q, (s * (bx + END_GAP), (lo + hi) / 2), (s, 0), hi - lo - 0.45, end, 3 + s)
    return out


def screen(b: Batch, q: Quads, top):
    """The big screen on the back wall of an end stand, the sport's name on it."""
    P, yaw, wt, zt = top
    lbox(b, NAVY, P, yaw, -4.3, 4.3, wt - 0.1, wt + 0.15, zt + 0.9, zt + 4.6)
    for u in (-3.4, 3.4):
        lbox(b, STEEL, P, yaw, u - 0.1, u + 0.1, wt + 0.15, wt + 0.35, 0, zt + 4.2)
    q.add("ads", [P(-4.1, wt - 0.103, zt + 1.1), P(4.1, wt - 0.103, zt + 1.1), P(4.1, wt - 0.103, zt + 4.4),
                  P(-4.1, wt - 0.103, zt + 4.4)], 0.0, 1.0 / 3)


def camera_tower(b: Batch, top):
    """The main broadcast camera behind an end stand: a scaffold tower, its platform over the stand's back, the
    camera on its tripod and its operator."""
    P, yaw, wt, zt = top
    w0, h = wt + 0.9, zt + 2.2
    for du in (-0.9, 0.9):
        for dw in (-0.6, 0.6):
            b.rod(STEEL, P(du, w0 + dw, 0), P(du, w0 + dw, h), 0.04, 6)
    for z in np.arange(1.5, h, 1.5):
        lbox(b, STEEL, P, yaw, -0.95, 0.95, w0 - 0.65, w0 - 0.55, z - 0.03, z + 0.03)
    lbox(b, NAVY, P, yaw, -1.1, 1.1, w0 - 0.9, w0 + 0.8, h, h + 0.12)
    lbox(b, WHITE, P, yaw, -1.1, 1.1, w0 - 0.92, w0 - 0.88, h + 0.12, h + 1.0)       # the railing's banner
    c = P(0.0, w0 - 0.5, h + 1.45)
    b.box(CAMERA, c, (0.3, 0.16, 0.16), yaw)
    b.rod(CAMERA, c, P(0.0, w0 - 1.05, h + 1.45), 0.1, 10)
    b.rod(STEEL, P(0.0, w0 - 0.5, h + 0.12), P(0.0, w0 - 0.5, h + 1.3), 0.03, 4)
    p = P(0.0, w0 + 0.05, h + 0.12)
    person(b, p[0], p[1], yaw - math.pi / 2, CAMERA, SKINS[2], HAIR[0], z=p[2])


def floodlights(b: Batch, glow: Batch, tops) -> list:
    """Floodlight masts behind the bowl's four corners, their lamp banks (glowing) turned to the court; the mast
    heads' points (the cable camera hangs from them)."""
    _, W, bx, by = ring()
    xs = bx + END_GAP + tops[1][2] + 1.5
    heads = []
    for sy, y in ((1, by + 0.6 + tops["far"][2] + 1.5), (-1, -(W + NEAR + tops["near"][2] + 1.5))):
        for sx in (-1, 1):
            x, h = sx * xs, 22.0
            yaw = math.atan2(-y, -sx * xs) + math.pi / 2           # the bank's face towards the court's middle
            b.rod(STEEL, (x, y, 0), (x, y, h), 0.3, 8)
            b.box(STEEL, (x, y, h + 1.0), (1.8, 0.2, 1.1), yaw)
            f = np.array([-sx * xs, -y]) / math.hypot(xs, y) * 0.22
            glow.box(LAMP, (x + f[0], y + f[1], h + 1.0), (1.7, 0.03, 1.0), yaw)
            heads.append((x, y, h + 2.1))
    return heads


def cablecam(b: Batch, heads):
    """The cable camera over the court: four thin cables from the mast heads to its camera, high over one half."""
    c = np.array([-0.3 * court.HALF_L, 0.2 * court.HALF_W, 10.0])
    for h in heads:
        b.rod(CAMERA, h, c, 0.012, 4)
    b.box(CAMERA, c - [0, 0, 0.25], (0.2, 0.2, 0.2))
    b.rod(CAMERA, c - [0, 0, 0.35], c - [0, 0, 0.6], 0.08, 8)


def coast(b: Batch):
    """The far shore across the bay, in the haze: a ridge of low hills and a city's towers on the water."""
    g = random.Random(17)
    xs = np.arange(-260.0, 261.0, 20.0)
    verts, faces = [], []
    for x in xs:                                       # a cross-section: the shore, the crest, the back
        h = 2 + 2 * (1 + math.sin(x / 70.0 + 1.0)) + g.uniform(0, 2)
        verts += [(x, COAST_Y, 0.0), (x, COAST_Y + 25, h), (x, COAST_Y + 60, 0.0)]
    n = len(xs)
    for i in range(n - 1):
        a, c = 3 * i, 3 * (i + 1)
        faces += [(a, c, c + 1), (a, c + 1, a + 1), (a + 1, c + 1, c + 2), (a + 1, c + 2, a + 2), (a, a + 2, c + 2),
                  (a, c + 2, c)]
    faces += [(0, 1, 2), (3 * n - 3, 3 * n - 1, 3 * n - 2)]
    b.add(HILLS, verts, faces)
    x = -150.0
    while x < 10:                                      # a few degrees high from the court, the tallest in the middle
        w = g.uniform(3, 7)
        h = g.uniform(3, 9) * (1.6 if -100 < x < -40 else 1.0)
        b.box(g.choice(CITY), (x + w / 2, COAST_Y + 4, h / 2), (w / 2, g.uniform(3, 6), h / 2))
        x += w + g.uniform(2, 8)


def hall(b: Batch, lamps: Batch, tops, q: Quads):
    """arena: the hall round the stands: four walls, the roof with its trusses, the lamp banks over the court (they
    glow; the lights themselves are lights()), the event's banner on the far wall."""
    L, W, bx, by = ring()
    x1 = bx + END_GAP + tops[1][2] + 1.5
    y0, y1 = -(W + NEAR + tops["near"][2] + 1.5), by + 0.6 + tops["far"][2] + 1.5
    cy, hy = (y0 + y1) / 2, (y1 - y0) / 2
    for s in (-1, 1):
        b.box(WALL_C, (s * x1, cy, HALL_H / 2), (0.2, hy, HALL_H / 2))
    for y in (y0, y1):
        b.box(WALL_C, (0, y, HALL_H / 2), (x1, 0.2, HALL_H / 2))
    b.box(ROOF, (0, cy, HALL_H), (x1, hy, 0.2))
    for y in np.arange(cy - hy + 3, cy + hy - 2, 4.0):
        b.rod(TRUSS, (-x1, y, HALL_H - 1.4), (x1, y, HALL_H - 1.4), 0.12, 6)
    for x in np.arange(-x1 + 3, x1 - 2, 4.0):
        b.rod(TRUSS, (x, y0, HALL_H - 1.0), (x, y1, HALL_H - 1.0), 0.1, 6)
    for x in np.linspace(-0.75 * L, 0.75 * L, 4):
        for y in np.linspace(-0.9 * W, 0.9 * W, 3):
            lamps.box(LAMP, (x, y, HALL_H - 1.7), (0.7, 0.35, 0.06))
    P, _ = stand_frame((0, y1 - 0.21), (0, 1))
    q.add("banner", [P(-6, 0, 8.6), P(6, 0, 8.6), P(6, 0, 9.8), P(-6, 0, 9.8)])
    return x1, y0, y1


def footprints() -> tuple[str, str]:
    """Footprints in the sand where the robots walk: short tracks over both halves of the court and the free zone
    near it, and between the teams' areas and the court, a G1's foot (22 x 10 cm) a step; one flat mesh."""
    L, W, _, by = ring()
    g = np.random.default_rng(3)
    v, f = [], []

    def track(x, y, yaw, steps, turn):
        for k in range(steps):
            c, s = math.cos(yaw), math.sin(yaw)
            side = 0.09 if k % 2 else -0.09
            cx, cy, i0 = x - s * side, y + c * side, len(v)
            v.append((cx, cy))
            v.extend((cx + c * 0.11 * math.cos(t) - s * 0.05 * math.sin(t), cy + s * 0.11 * math.cos(t) + c * 0.05 * math.sin(t))
                     for t in np.linspace(0, 2 * math.pi, 8, endpoint=False))
            f.extend((i0, i0 + 1 + j, i0 + 1 + (j + 1) % 8) for j in range(8))
            x, y, yaw = x + 0.35 * c, y + 0.35 * s, yaw + g.normal(0, turn)
    for _ in range(int(12 * (L + 0.2) * (W + 0.4))):   # about 3 tracks a square metre
        track(g.choice([-1, 1]) * g.uniform(0.4, L + 0.6), g.uniform(-W - 0.4, W + 0.4), g.uniform(0, 2 * math.pi),
              int(g.integers(2, 6)), 0.3)
    for sx in (-1, 1):                                 # to and from the team's area
        for _ in range(4):
            x0, y0 = sx * (L - 0.5) + g.normal(0, 0.3), -(by + 0.8) + g.normal(0, 0.2)
            yaw = math.atan2(-W + 0.4 - y0, sx * L * 0.4 - x0) + g.normal(0, 0.1)
            track(x0, y0, yaw, int(math.hypot(sx * L * 0.4 - x0, W - 0.4 - y0) / 0.35), 0.05)
    return flat("footprints", v, f, 0.003, f"{FOOT} 0.12")


def contacts() -> tuple[str, str]:
    """Contact shade on the sand where things stand: round the posts, the referee stand's legs and the umbrellas'
    poles, along the boards' feet inside the free zone; one flat mesh."""
    L, _, bx, by = ring()
    yr = court.NET_HALF + 1.05
    discs = [(0, s * (court.NET_HALF + 0.35), 0.26) for s in (-1, 1)]
    discs += [(dx, yr + dy, 0.07) for dx in (-0.3, 0.3) for dy in (-0.3, 0.3)]
    discs += [(sx * (L - 0.5), -(by + 1.3), 0.1) for sx in (-1, 1)]
    v, f = [], []
    for x, y, r in discs:
        n = len(v)
        v += [(x, y)] + [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        f += [(n, n + 1 + j, n + 1 + (j + 1) % 12) for j in range(12)]
    for x0, y0, x1, y1 in ((-bx, by - 0.12, bx, by), (-bx, -by, bx, -by + 0.12), (bx - 0.12, -by, bx, by),
                           (-bx, -by, -bx + 0.12, by)):
        n = len(v)
        v += [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        f += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    return flat("contact", v, f, 0.0065, f"{SHADE} 0.3")


def flat(name, v, f, z, rgba) -> tuple[str, str]:
    """A flat visual mesh at height z of the 2-D vertices v and triangles f (a flat mesh takes a shell inertia)."""
    vs = " ".join(f"{x:.3f} {y:.3f} {z}" for x, y in v)
    return (f'<mesh name="{name}" inertia="shell" vertex="{vs}" face="{" ".join(str(i) for t in f for i in t)}"/>',
            f'<geom type="mesh" mesh="{name}" rgba="{rgba}" {VIS}/>')


# ------------------------------------------------------------------------------------------------ the scene
def textures() -> str:
    """The pictures and their materials (scene/, written by write_textures)."""
    tex = lambda n: f'<texture name="{n}" type="2d" file="{os.path.join(TEX, n + ".png")}"/>'   # noqa: E731
    return (tex("sand") + tex("banner") + tex("ads") + tex("crowd") + tex("sea")
            + '<material name="banner" texture="banner" specular="0.05"/>'
            + '<material name="ads" texture="ads" specular="0.15" shininess="0.5" emission="0.25"/>'   # LED
            + '<material name="crowd" texture="crowd" specular="0"/>')


def court_side(v):
    """What every variant has: the court's tapes, net and antennae (play), its people and furniture (near; with play
    and the posts the casters of baked shadows), the posts, the bowl of stands with the big screen and the camera
    tower, the printed quads; and the stands' tops."""
    play, near, steel, far, q = Batch(), Batch(), Batch(specular=0.5), Batch(), Quads()
    for part in (tapes, net, antennae):
        part(play)
    referee_stand(near)
    posts(steel)
    boards(near, q)
    officials(near, q)
    L, W, _, by = ring()
    for sx in (-1, 1):
        team_area(near, sx * (L - 0.5), -(by + 1.3))
    tops = stands(far, q, ROWS[v])
    screen(far, q, tops[1])
    camera_tower(far, tops[-1])
    return play, near, steel, far, q, tops


@functools.lru_cache(maxsize=4)
def build(v: str, dims: tuple):
    """(<asset> body, <worldbody> body) of the venue in variant v for the court of dims (court_dims())."""
    play, near, steel, far, q, tops = court_side(v)
    foot_mesh, foot_geom = (a + c for a, c in zip(footprints(), contacts()))
    _, W, bx, by = ring()
    if v == "outdoor":
        glow, haze = Batch(), Batch()
        cablecam(far, floodlights(far, glow, tops))
        coast(haze)
        sea = by + SEA_GAP                             # the surf's line, beyond the far stand
        light, extra = SUN, tuple(a + c for a, c in zip(haze.xml("haze", 0.15), glow.xml("flood", 1.0)))
        ground = ('<material name="sand" texture="sand" texrepeat="16 16" specular="0" shininess="0"/>'
                  f'<material name="court" texture="sand" texrepeat="{2 * bx / 5:.3f} {2 * by / 5:.3f}" specular="0" '
                  f'shininess="0" emission="{POOL}"/>'
                  '<material name="sea_near" texture="sea" texrepeat="60 6" rgba="0.2 0.62 0.74 1" specular="0.6" '
                  'shininess="0.9"/>'
                  '<material name="sea_far" texture="sea" texrepeat="60 46" rgba="0.14 0.42 0.66 1" specular="0.6" '
                  'shininess="0.9"/>',
                  f'<geom name="ground" type="plane" size="40 40 0.1" material="sand" {VIS}/>'
                  f'<geom name="court_plane" type="plane" size="{bx} {by} 0.1" pos="0 0 0.0005" material="court" {VIS}/>'  # floodlit
                  f'<geom type="box" pos="0 {sea} 0.012" size="300 1 0.01" rgba="0.93 0.95 0.96 1" {VIS}/>'   # the surf
                  f'<geom type="box" pos="0 {sea + 16} 0.01" size="300 15 0.01" material="sea_near" {VIS}/>'
                  f'<geom type="box" pos="0 {(sea + 31 + COAST_Y) / 2} 0.01" size="300 {(COAST_Y - sea - 31) / 2} 0.01" '
                  f'material="sea_far" {VIS}/>')                    # to the far shore
    else:
        room, lamps = Batch(), Batch()
        x1, y0, y1 = hall(room, lamps, tops, q)
        px, p0, p1 = bx + END_GAP, -(W + NEAR), by + 0.6           # the sand pit, inside the stands
        light, extra = LAMPS, tuple(a + c for a, c in zip(room.xml("hall"), lamps.xml("lamp", 1.0)))
        ground = (f'<material name="sand" texture="sand" texrepeat="{2 * px / 5:.2f} {(p1 - p0) / 5:.2f}" specular="0" '
                  f'shininess="0"/><material name="floor" rgba="{FLOOR}" specular="0.15" shininess="0.3"/>',
                  f'<geom name="ground" type="plane" size="{x1} {(y1 - y0) / 2} 0.1" pos="0 {(y0 + y1) / 2} -0.002" '
                  f'material="floor" {VIS}/>'
                  f'<geom name="court_plane" type="plane" size="{px} {(p1 - p0) / 2} 0.1" pos="0 {(p0 + p1) / 2} 0" '
                  f'material="sand" {VIS}/>')                     # (both variants name it: [observation.camera_lod])
    shade_meshes, shade_geoms = baked_shadows(np.concatenate([b.triangles(skip=(NET, VEIL)) for b in (play, near)]
                                                             + [steel.triangles()]), light)
    parts = [play.xml("play"), near.xml("near"), steel.xml("steel"), far.xml("far"), q.xml("print"), extra]
    assets = textures() + ground[0] + "".join(p[0] for p in parts) + shade_meshes + foot_mesh
    body = ground[1] + "".join(p[1] for p in parts) + foot_geom + shade_geoms
    return assets, body


def court_dims() -> tuple:
    return (court.HALF_L, court.HALF_W, court.NET_TOP, court.NET_DEPTH, court.NET_HALF,
            court.ANTENNA_Y, court.ANTENNA_TOP)


def assets(v=None) -> str:
    return build(v or variant(), court_dims())[0]


def xml(v=None) -> str:
    """The venue (but the shadows), for the worldbody."""
    return build(v or variant(), court_dims())[1]


def baked_shadows(tris, light=SUN, cell=CELL, name="shade") -> tuple[str, str]:
    """The static venue's shadows on the sand along the light (the robots' and the ball's are the discs): its
    triangles projected and rasterized (cell), so overlaps do not darken twice; a core and a soft rim a cell wide,
    each one flat mesh of rectangles. Flat parts (the tapes) cast nothing."""
    from PIL import Image, ImageDraw
    t = tris[(tris[..., 2] > 0.05).any(axis=1)]
    p = (t[..., :2] + t[..., 2:3] / -light[2] * np.array(light[:2])).reshape(-1, 3, 2)
    lo = p.reshape(-1, 2).min(axis=0) - 2 * cell
    w, h = (np.ceil((p.reshape(-1, 2).max(axis=0) - lo) / cell) + 3).astype(int)
    img = Image.new("1", (int(w), int(h)))
    draw = ImageDraw.Draw(img)
    for tri in (p - lo) / cell:
        draw.polygon([tuple(v) for v in tri], fill=1)
    core = np.asarray(img, bool)
    grown = core.copy()
    for axis in (0, 1):
        for step in (-1, 1):
            grown |= np.roll(core, step, axis=axis)
    assets, geoms = [], []
    for part, mask, alpha in (("core", core, 0.26), ("rim", grown & ~core, 0.13)):
        v, f = [], []
        for a, b, j0, j1 in rectangles(mask):
            x0, x1, y0, y1 = lo[0] + a * cell, lo[0] + b * cell, lo[1] + j0 * cell, lo[1] + j1 * cell
            n = len(v)
            v += [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            f += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
        mesh, geom = flat(f"{name}_{part}", v, f, 0.007, f"{SHADE} {alpha}")       # over the tapes
        assets.append(mesh)
        geoms.append(geom)
    return "".join(assets), "".join(geoms)


def rectangles(mask) -> list[tuple[int, int, int, int]]:
    """(a, b, j0, j1) covering mask exactly: the runs [a, b) of a row, carried down the rows j0..j1-1 that have the
    same run."""
    started, out = {}, []
    for j, row in enumerate(mask):
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        runs = set(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))
        for r in sorted(set(started) - runs):
            out.append((*r, started.pop(r), j))
        for r in sorted(runs - set(started)):
            started[r] = j
    return out + [(*r, j0, len(mask)) for r, j0 in sorted(started.items())]


def lights(v=None) -> str:
    """outdoor: the sun (warm white, along SUN) and the sky's bluish fill from the other side; arena: two spots from
    the lamp banks on the court (the stands darker) and a dim fill. No shadow maps (a CPU renderer would draw the
    scene twice: the baked shadows and the discs stand in)."""
    if (v or variant()) == "arena":
        x = 0.6 * court.HALF_L
        return "".join(f'<light pos="{s * x:.2f} 0 {HALL_H - 2}" dir="{-s * x / 40:.3f} 0 -1" cutoff="50" exponent="5" '
                       f'diffuse="0.64 0.62 0.58" specular="0.3 0.3 0.28" attenuation="1 0 0" castshadow="false"/>'
                       for s in (-1, 1)) + \
            ('<light directional="true" pos="0 0 20" dir="0.1 0.3 -1" diffuse="0.2 0.2 0.22" specular="0 0 0" '
             'castshadow="false"/>')
    fill = (-SUN[0], -SUN[1], 0.6 * SUN[2])
    return (f'<light directional="true" pos="0 0 20" dir="{SUN[0]} {SUN[1]} {SUN[2]}" diffuse="1 0.88 0.7" '
            f'specular="0.45 0.44 0.42" castshadow="false"/>'
            f'<light directional="true" pos="0 0 20" dir="{fill[0]} {fill[1]} {fill[2]}" diffuse="0.14 0.17 0.22" '
            f'specular="0 0 0" castshadow="false"/>')


def satin(root) -> None:
    """The robots' finish: the library's black parts a soft graphite, its metal a brushed light alloy (both satin);
    the team's kit: the torso in the team's colour (the mount's accent) with the chest's maker's mark painted over in
    it, the hip shell a darker shade of it. Visual geoms only (no mass)."""
    visual = [g for g in root.iter("geom") if "visual" in g.get("class", "")]
    kit = {g.get("mesh")[:-len("g1_torso_link")]: g.get("rgba") for g in visual
           if (g.get("mesh") or "").endswith("g1_torso_link") and g.get("rgba")}      # robot prefix -> its accent
    for g in visual:
        mesh = g.get("mesh") or ""
        for pre, accent in kit.items():
            if mesh == f"{pre}g1_logo_link":
                g.set("rgba", accent)
            elif mesh == f"{pre}g1_pelvis_contour_link":
                g.set("rgba", " ".join(f"{0.7 * float(c):.3f}" for c in accent.split()[:3]) + " 1")
    for mt in root.iter("material"):
        name = mt.get("name", "")
        if name.endswith("g1_m_black"):
            mt.set("rgba", "0.13 0.135 0.15 1")
            mt.set("specular", "0.3")
            mt.set("shininess", "0.35")
        elif name.endswith("g1_m_metal"):
            mt.set("rgba", "0.74 0.75 0.78 1")
            mt.set("specular", "0.6")
            mt.set("shininess", "0.75")


def shadow_bodies() -> str:
    """Soft shadow discs (mocap, placed each frame by the render state) under the robots and the ball."""
    out = []
    for n in SHADOWS:                                  # two discs: a soft rim and a darker core
        r = 0.11 if n == "ball" else 0.32
        out.append(f'<body name="shadow_{n}" mocap="true" pos="0 0 -5">'
                   f'<geom type="cylinder" size="{r} 0.001" rgba="{SHADE} 0.24" {VIS}/>'
                   f'<geom type="cylinder" pos="0 0 0.0005" size="{0.7 * r:.3f} 0.001" rgba="{SHADE} 0.3" {VIS}/></body>')
    return "".join(out)


def shadow_at(p, size_height: float = 0.0):
    """Where the light puts the shadow of a point p (on the sand, offset along the light by the height)."""
    d = light_dir()
    k = max(0.0, p[2] - size_height) / -d[2]
    return [p[0] + d[0] * k, p[1] + d[1] * k, 0.004]


# ------------------------------------------------------------------------------------------------ textures
def write_textures() -> None:
    """scene/: sand.png (tileable grain and relief, lit along SUN), sky.png (a cube map: the sky's gradient, clouds,
    the sun's glow), crowd.png (rows of seated spectators, tileable), banner.png (the event's name), ads.png (the
    boards' three panels: the sport's name) and sea.png (the swell)."""
    from PIL import Image
    os.makedirs(TEX, exist_ok=True)
    g = np.random.default_rng(7)
    Image.fromarray(sand_png(g)).save(os.path.join(TEX, "sand.png"))
    Image.fromarray(sky_png(np.random.default_rng(5))).save(os.path.join(TEX, "sky.png"))
    crowd_png(random.Random(11)).save(os.path.join(TEX, "crowd.png"))
    banner_png().save(os.path.join(TEX, "banner.png"))
    ads_png().save(os.path.join(TEX, "ads.png"))
    n = 512
    yy = np.mgrid[0:n, 0:n][0] / n
    swell = np.sin(2 * np.pi * 8 * yy + 2.0 * noise(g, n, 12)) * 0.5 + 0.5          # crests along the shore (x)
    v = 0.86 + 0.1 * swell + 0.05 * noise(g, n, 4) + 0.08 * (swell > 0.93)            # bright crests, fine chop
    Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).convert("RGB").save(os.path.join(TEX, "sea.png"))


def noise(g, n, scale):
    """Tileable n x n noise: white noise low-passed in the frequency domain, unit deviation."""
    f = np.fft.fft2(g.normal(size=(n, n)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    v = np.real(np.fft.ifft2(f * np.exp(-(k * scale) ** 2)))
    return v / v.std()


def sand_png(g, n=512):
    """5 m of sand (the ground repeats it): a height field of soft clumps, trampled hollows and faint wind ripples,
    shaded as the sun lights it, with the grains' speckle; light warm beige (blue stays above 0.35 x green: never the
    ball's yellow)."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    height = (0.6 * noise(g, n, 9) + 0.35 * noise(g, n, 3) + 1.0 * noise(g, n, 40)
              + 0.25 * np.sin(2 * np.pi * (9 * xx + 4 * yy) + 2.5 * noise(g, n, 25)))
    gy, gx = np.gradient(height)
    sun = -np.array(SUN[:2]) / np.hypot(*SUN[:2])
    relief = np.clip(0.06 * (gx * sun[0] - gy * sun[1]), -0.12, 0.12)     # image rows run towards -y
    tone = 0.03 * noise(g, n, 60) + 0.02 * noise(g, n, 12)
    grain = 0.05 * (g.random((n, n)) - 0.5) - 0.12 * (g.random((n, n)) < 0.012) + 0.08 * (g.random((n, n)) < 0.01)
    shade = 1 + relief + tone + grain
    base = np.array([0.88, 0.81, 0.64])
    return (np.clip(base * shade[..., None], 0, 1) * 255).astype(np.uint8)


def value_noise(g, x, y, octaves=5):
    """Fractal value noise at the points (x, y) (any shape), on a 64-periodic lattice, about 0..1."""
    lattice = g.random((octaves, 64, 64))
    out, amp, total = np.zeros_like(x), 1.0, 0.0
    for o in range(octaves):
        f = 2 ** o
        xs, ys = x * f, y * f
        x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
        fx, fy = xs - x0, ys - y0
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        L = lattice[o]
        a, b = L[x0 % 64, y0 % 64], L[(x0 + 1) % 64, y0 % 64]
        c, d = L[x0 % 64, (y0 + 1) % 64], L[(x0 + 1) % 64, (y0 + 1) % 64]
        out += amp * (a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy)
        total += amp
        amp *= 0.5
    return out / total


def sky_png(g, n=384):
    """The sky as a cube map (MuJoCo's cross layout, 4 x 3 faces of n px): deep blue overhead fading to a pale haze
    at the horizon, fair-weather cumulus on a cloud layer, the sun's glow (white: never the ball's yellow); below the
    horizon the sea's haze."""
    s = -np.array(SUN) / np.linalg.norm(SUN)           # towards the sun
    k = (np.arange(n) + 0.5) / n
    u, v = np.meshgrid(k, k)
    faces = {"R": ((1, 0, 0), (0, 0, 1)), "B": ((0, 1, 0), (0, 0, 1)), "L": ((-1, 0, 0), (0, 0, 1)),
             "F": ((0, -1, 0), (0, 0, 1)), "U": ((0, 0, 1), (0, 1, 0)), "D": ((0, 0, -1), (0, 1, 0))}
    img = np.zeros((3 * n, 4 * n, 3))
    for cell, key in enumerate(".U..LFRB.D.."):
        if key == ".":
            continue
        f, up = (np.array(a, float) for a in faces[key])
        r = np.cross(f, up)                            # a face shows mirrored: its left column is the view's right
        d = f + (1 - 2 * u)[..., None] * r + (1 - 2 * v)[..., None] * up
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        e = d[..., 2]
        t = 1 - np.exp(-np.clip(e, 0, 1) * 4.5)
        col = np.array([0.8, 0.87, 0.95]) + t[..., None] * (np.array([0.2, 0.43, 0.8]) - [0.8, 0.87, 0.95])
        below = np.clip(-e * 12, 0, 1)[..., None]
        col = col * (1 - below) + below * np.array([0.62, 0.72, 0.8])
        with np.errstate(divide="ignore", invalid="ignore"):
            cx, cy = d[..., 0] / np.maximum(e, 0.03), d[..., 1] / np.maximum(e, 0.03)
        dens = value_noise(np.random.default_rng(3), cx * 0.9 + 7.3, cy * 0.9 + 2.1)
        cloud = np.clip((dens - 0.56) / 0.12, 0, 1) * np.clip((e - 0.02) / 0.1, 0, 1)
        lit = 0.84 + 0.16 * np.clip((dens - 0.56) / 0.2, 0, 1)
        col = col * (1 - cloud[..., None]) + cloud[..., None] * (lit[..., None] * np.array([1.0, 1.0, 1.0]) *
                                                                 np.array([0.97, 0.98, 1.0]))
        a = d @ s
        col = col + (0.3 * np.exp((a - 1) * 25) + 0.7 * np.exp((a - 1) * 900))[..., None] * np.array([1.0, 0.98, 0.94])
        row, c = divmod(cell, 4)
        img[row * n:(row + 1) * n, c * n:(c + 1) * n] = col
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def font(size):
    from PIL import ImageFont
    for path in FONTS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def fitted(draw, text, width, size):
    """The largest font up to `size` px in which text fits `width`, and the text's width."""
    while True:
        f = font(size)
        w = draw.textlength(text, font=f)
        if w <= width or size <= 8:
            return f, w
        size -= 2


def banner_png():
    """The event's name on navy, a sand-coloured stripe at the top and the bottom (1600 x 160: 12 x 1.2 m)."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1600, 160), (16, 28, 76))
    d = ImageDraw.Draw(img)
    f, w = fitted(d, NAME, 1480, 120)
    d.text(((1600 - w) / 2, 80), NAME, font=f, fill=(244, 246, 250), anchor="lm")
    d.rectangle([0, 0, 1599, 9], fill=(214, 188, 140))
    d.rectangle([0, 150, 1599, 159], fill=(214, 188, 140))
    return img


def ads_png():
    """Three panels (640 x 256 each, a board's PANEL_M wide), each only the sport's name: white on navy, navy on
    white, white on deep blue; a stripe at the top, a wave under the name."""
    from PIL import Image, ImageDraw
    panels = (((16, 28, 76), (244, 246, 250), (214, 188, 140)), ((240, 243, 247), (16, 28, 76), (16, 28, 76)),
              ((28, 58, 130), (244, 246, 250), (214, 188, 140)))     # deep blue, white and the sand's colour
    img = Image.new("RGB", (640 * len(panels), 256))
    d = ImageDraw.Draw(img)
    for k, (bg, fg, stripe) in enumerate(panels):
        x0 = 640 * k
        d.rectangle([x0, 0, x0 + 639, 255], fill=bg)
        d.rectangle([x0, 0, x0 + 639, 13], fill=stripe)
        f, w = fitted(d, NAME, 580, 104)
        d.text((x0 + 320 - w / 2, 122), NAME, font=f, fill=fg, anchor="lm")
        wave = [(x0 + 320 - w / 2 + i, 200 + 7 * math.sin(i / 22)) for i in range(int(w))]
        d.line(wave, fill=stripe, width=6)
    return img


def crowd_png(g, px_m=128, row_px=80):
    """Spectators seated in CROWD_ROWS rows on CROWD_M m of a stand, as a camera above the court sees them (a row
    ROW_VIEW high), tileable both ways: each row a light or a darker step with a shadow line under its people, navy
    seat backs, the people soft shapes (a torso, a head) mostly in white and light clothes, some in the teams'
    colours, an aisle with its steps at the left. Painted at twice the size, back row first, on three periods (the
    middle kept), then scaled down and softened (no single-pixel detail to shimmer at a distance)."""
    from PIL import Image, ImageDraw, ImageFilter
    k = 2                                              # painted at k x the size
    W, H, row = int(CROWD_M * px_m) * k, CROWD_ROWS * row_px * k, row_px * k
    pm, pz = px_m * k, row / ROW_VIEW                  # px a metre across and up
    img = Image.new("RGB", (W, 3 * H))
    d = ImageDraw.Draw(img)
    shirts = ((240, 240, 238),) * 7 + ((214, 218, 224), (214, 218, 224), (150, 182, 212), (96, 150, 196), (58, 70, 105), (184, 80, 72),
                                        (80, 110, 170), (120, 150, 130), (205, 130, 130), (70, 140, 150), (52, 52, 56))
    skins = ((226, 184, 160), (200, 156, 128), (160, 116, 92), (112, 80, 62))
    hairs = ((44, 36, 30), (84, 62, 44), (150, 126, 96), (60, 60, 64), (230, 230, 228))
    aisle = 0.9 * pm
    people = []
    for r in range(CROWD_ROWS):
        x = aisle + (0.1 + 0.27 * (r % 2)) * pm          # every other row half a seat along
        while x < W - 0.45 * pm:
            people.append((r, x + g.uniform(-0.04, 0.04) * pm, g.random() < 0.88, g.choice(shirts), g.choice(skins),
                           g.choice(hairs), g.random(), g.random()))
            x += 0.55 * pm
    for rr in range(3 * CROWD_ROWS - 1, -1, -1):       # back to front, rows of three periods
        base = 3 * H - rr * row                        # this row's step (image y of its bottom edge)
        step = 0.2 * row
        tone = (176, 180, 188) if rr % 2 else (150, 155, 164)
        d.rectangle([0, base - row, W, base], fill=(118, 124, 136))
        d.rectangle([0, base - step, W, base], fill=tone)
        d.rectangle([0, base - step, W, base - step + 0.07 * row], fill=(70, 74, 84))        # the shadow line
        d.rectangle([0, base - row, aisle, base], fill=(172, 176, 182))
        for j in range(3):                             # the aisle's steps
            y = base - j * row / 3
            d.rectangle([0, y - 0.05 * row, aisle, y], fill=(228, 230, 234))
        for r, x, here, shirt, skin, hair, pose, extra in people:
            if r != rr % CROWD_ROWS:
                continue
            for dx in (-W, 0, W):
                spectator(d, x + dx, base - step, pm, pz, here, shirt, skin, hair, pose, extra)
    img = img.crop((0, H, W, 2 * H)).resize((W // k, H // k), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.7))
    a = np.asarray(img).astype(float)
    a *= 1 + 0.03 * (np.random.default_rng(2).random(a.shape[:2])[..., None] - 0.5)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def spectator(d, x, foot, pm, pz, here, shirt, skin, hair, pose, extra):
    """One seat at x whose seat front is at image y = foot: a navy seat back, and a seated spectator in front of it
    (a torso with round shoulders, a head; a white cap or hair; now and then both arms up)."""
    d.rounded_rectangle([x - 0.2 * pm, foot - 0.42 * pz, x + 0.2 * pm, foot], 0.05 * pm, fill=(36, 58, 112))
    if not here:
        return
    sh = foot - 0.32 * pz                              # the shoulders
    d.rounded_rectangle([x - 0.2 * pm, sh, x + 0.2 * pm, foot + 0.02 * pz], 0.1 * pm, fill=shirt)
    d.rectangle([x - 0.19 * pm, foot - 0.07 * pz, x + 0.19 * pm, foot], fill=tuple(int(c * 0.8) for c in shirt))
    hw, hh = 0.11 * pm, 0.13 * pz                      # the head's half width and height
    hc = sh - 0.03 * pz - hh
    if pose < 0.08:                                    # cheering
        for s in (-1, 1):
            d.line([(x + s * 0.18 * pm, sh + 0.05 * pz), (x + s * 0.26 * pm, sh - 0.4 * pz)], fill=skin,
                   width=int(0.065 * pm))
    d.ellipse([x - hw, hc - hh, x + hw, hc + hh], fill=skin)
    if extra < 0.18:                                   # a white cap
        d.chord([x - hw - 2, hc - hh - 2, x + hw + 2, hc + 0.5 * hh], 180, 360, fill=(246, 246, 244))
    else:
        d.chord([x - hw - 1, hc - hh - 1, x + hw + 1, hc + 0.5 * hh], 170, 370, fill=hair)


if __name__ == "__main__":
    write_textures()
