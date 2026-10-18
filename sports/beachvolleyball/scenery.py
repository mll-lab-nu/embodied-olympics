"""The venue's looks (MJCF, nothing here collides or touches the physics). Two variants (sport.toml [scene] variant,
RO_SCENE_VARIANT overrides it for robustness tests; the generated tasks use the default): "arena", the default, an indoor
beach-volleyball hall (a sand pit on the hall floor, high stands on four sides, a dark roof with its trusses and lamp
banks, lights on the court, no sky; the windsocks stay: the wind is the game's), and "outdoor", a beach centre court: sand with grain and
wind ripples, court tapes, a mesh net with its bands, padded posts, striped antennae, a referee's stand, advertising
boards round the court, stands of spectators behind the far side and both ends, the teams' parasols and chairs, palm
trees, the sea with its surf and sails, clouds; and soft shadows under the robots and the ball (mocap discs placed by
the plugin's render state, along the sun). The many small parts are batched into one mesh per colour (a CPU renderer
pays per geom). No yellow and no orange: those are the ball's and the windsocks' colours in the images. Run as a
script, it writes the textures (the sand, the banner, the boards' advertising) into scene/."""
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
MESH = 0.10                                      # m: the net's squares
BOARD_X, BOARD_Y, BOARD_H = 7.5, 5.2, 0.8        # m: the boards round the court (inside them: the free zone)
SHIRTS = ("0.15 0.25 0.55 1", "0.9 0.9 0.92 1", "0.2 0.5 0.3 1", "0.75 0.15 0.2 1", "0.35 0.2 0.5 1",
          "0.1 0.1 0.12 1", "0.3 0.6 0.75 1")
SKINS = ("0.85 0.66 0.55 1", "0.55 0.4 0.3 1", "0.72 0.55 0.42 1")
WHITE, NET, TAPE, RED, STEEL, PAD = ("0.95 0.95 0.95 1", "0.08 0.08 0.1 1", "0.12 0.3 0.8 1", "0.85 0.12 0.15 1",
                                     "0.72 0.74 0.78 1", "0.12 0.2 0.45 1")
LEAF, BARK, SEAT = "0.18 0.48 0.2 1", "0.42 0.32 0.22 1", "0.62 0.64 0.68 1"
LEAF_DARK, BARK_DARK, NUT = "0.12 0.36 0.15 1", "0.33 0.25 0.17 1", "0.3 0.2 0.12 1"
HAIR = ("0.12 0.1 0.08 1", "0.3 0.2 0.12 1", "0.55 0.45 0.3 1", "0.2 0.2 0.2 1")
FLAGS = ("0.85 0.25 0.2 1", "0.2 0.4 0.85 1", "0.95 0.95 0.95 1")      # the teams' colours, and white
HILLS, CITY = "0.46 0.56 0.58 1", ("0.66 0.7 0.78 1", "0.6 0.65 0.73 1", "0.72 0.76 0.83 1")   # in the haze
BUOY = ("0.85 0.15 0.15 1", "0.95 0.95 0.95 1")
COAST_Y = 290.0                                  # m: the far shore across the bay (inside the cameras' 400 m)
FOOT = "0.5 0.4 0.26"                            # footprints: darker, damper sand
CAPS, CHAIR, SAIL = ("0.95 0.95 0.95 1", "0.12 0.22 0.45 1"), "0.12 0.3 0.62 1", "0.96 0.97 0.98 1"
VARIANTS = ("arena", "outdoor")
SUN = (0.35, 0.25, -1.0)                         # outdoor: the sun's direction (the directional light)
LAMPS = (0.06, 0.04, -1.0)                       # arena: the lamp banks' light, nearly straight down
HALL_X, HALL_Y, HALL_H = 19.0, 15.0, 15.0        # m: the hall's half lengths and its height
PIT_X, PIT_Y = 9.0, 6.6                          # m: the sand pit's half lengths (the boards and the free zone inside)
FLOOR, WALL, ROOF, TRUSS = "0.16 0.17 0.2 1", "0.1 0.11 0.14 1", "0.06 0.065 0.08 1", "0.33 0.35 0.38 1"
HALL_SEAT, LAMP = "0.2 0.22 0.28 1", "1 0.98 0.93 1"


def variant() -> str:
    """The scene variant: RO_SCENE_VARIANT, else sport.toml [scene] variant, else arena."""
    v = os.environ.get("RO_SCENE_VARIANT")
    if not v:
        with open(os.path.join(HERE, "sport.toml"), "rb") as f:
            v = (tomllib.load(f).get("scene") or {}).get("variant", "arena")
    if v not in VARIANTS:
        raise ValueError(f"scene variant {v!r}: one of {VARIANTS}")
    return v


def light_dir(v=None):
    return SUN if (v or variant()) == "outdoor" else LAMPS


def headlight(v=None) -> str:
    """The camera's own light: ambient only, nearly (it flattens the shapes); dimmer indoors."""
    return "0.34 0.34 0.36" if (v or variant()) == "outdoor" else "0.26 0.26 0.28"


def sky(v=None) -> str:
    """The skybox: the sky outdoors; indoors the hall's darkness beyond the walls (the walls close it)."""
    rgb = ("0.3 0.53 0.86", "0.86 0.92 0.98") if (v or variant()) == "outdoor" else ("0.07 0.075 0.09", "0.03 0.03 0.04")
    return f'<texture name="sky" type="skybox" builtin="gradient" rgb1="{rgb[0]}" rgb2="{rgb[1]}" width="256" height="256"/>'
SHADE = "0.25 0.18 0.1"                          # the shadows' colour (baked and the discs)
CELL = 0.02                                      # m: the raster of the baked shadows
SHADOWS = ("r0", "r1", "r2", "r3", "ball")       # mocap shadow discs, in this order after the ball
PALMS = ((-13.5, 7.5, 0.3), (-14.2, -5.0, -0.2), (13.8, 7.0, 0.5), (14.4, -4.0, 0.1), (-10.5, -9.0, 0.4),
         (11.0, -9.4, -0.3))
PARASOLS = ((-5.6, -6.7), (5.6, -6.7))           # the teams' areas, beside the near side (behind the sideline camera)


class Batch:
    """Closed triangle meshes gathered per colour."""

    def __init__(self):
        self.parts: dict[str, tuple[list, list]] = {}

    def add(self, colour, verts, faces):
        vs, fs = self.parts.setdefault(colour, ([], []))
        n = len(vs)
        vs += [[float(x) for x in v] for v in verts]
        fs += [[a + n, b + n, c + n] for a, b, c in faces]

    def box(self, colour, centre, half):
        """An upright box."""
        c, h = np.asarray(centre, float), np.asarray(half, float)
        corners = [c + np.array(s) * h for s in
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
        ring = [r * (math.cos(2 * math.pi * k / sides) * u + math.sin(2 * math.pi * k / sides) * w) for k in range(sides)]
        verts = [p0 + q for q in ring] + [p1 + q for q in ring] + [p0, p1]
        faces = []
        for k in range(sides):
            j = (k + 1) % sides
            faces += [(k, j, sides + j), (k, sides + j, sides + k), (2 * sides, j, k), (2 * sides + 1, sides + k, sides + j)]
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
        """(<asset> meshes, <worldbody> geoms); with an emission, each colour a material that glows by it (things in
        the haze, clouds)."""
        assets, geoms = [], []
        for k, (colour, (vs, fs)) in enumerate(sorted(self.parts.items())):
            v = " ".join(f"{x:.4f}" for p in vs for x in p)
            f = " ".join(str(i) for t in fs for i in t)
            assets.append(f'<mesh name="{name}{k}" vertex="{v}" face="{f}"/>')
            if emission is None:
                geoms.append(f'<geom type="mesh" mesh="{name}{k}" rgba="{colour}" {VIS}/>')
            else:
                assets.append(f'<material name="{name}{k}" rgba="{colour}" emission="{emission}" specular="0"/>')
                geoms.append(f'<geom type="mesh" mesh="{name}{k}" material="{name}{k}" {VIS}/>')
        return "".join(assets), "".join(geoms)


def tapes(b: Batch):
    """The court's boundary tapes (6 cm, blue) and its service lines (D12), on the sand."""
    L, W, S, t = court.HALF_L, court.HALF_W, court.SERVICE_LINE, 0.03
    for x, y, sx, sy in ((0, W, L + t, t), (0, -W, L + t, t), (L, 0, t, W), (-L, 0, t, W), (S, 0, t, W),
                         (-S, 0, t, W)):
        b.box(TAPE, (x, y, 0.003), (sx, sy, 0.003))


def net(b: Batch):
    """The net: dark strands every MESH m, a white band at the top (7 cm) and at the bottom, side bands."""
    H, top, bottom = court.NET_HALF, court.NET_TOP, court.NET_TOP - court.NET_DEPTH
    for y in np.arange(-H, H + 1e-9, MESH):
        b.box(NET, (0, y, (top + bottom) / 2), (0.002, 0.002, (top - bottom) / 2))
    for z in np.arange(bottom, top + 1e-9, MESH):
        b.box(NET, (0, 0, z), (0.002, H, 0.002))
    b.box(WHITE, (0, 0, top - 0.035), (0.006, H, 0.035))
    b.box(WHITE, (0, 0, bottom + 0.025), (0.006, H, 0.025))
    for s in (-1, 1):
        b.box(WHITE, (0, s * (H - 0.025), (top + bottom) / 2), (0.006, 0.025, (top - bottom) / 2))


def antennae(b: Batch):
    """Two antennae over the sidelines, red and white in 10 cm stripes."""
    for s in (-1, 1):
        for k, z in enumerate(np.arange(court.NET_TOP - court.NET_DEPTH, court.ANTENNA_TOP - 1e-9, 0.1)):
            b.rod(RED if k % 2 == 0 else WHITE, (0, s * court.ANTENNA_Y, z),
                  (0, s * court.ANTENNA_Y, min(court.ANTENNA_TOP, z + 0.1)), 0.01)


def posts(b: Batch):
    """The posts 0.5 m beyond the net's ends: padded (dark blue) to 0.2 m below the net's top, steel above."""
    y, pad, top = court.NET_HALF + 0.5, court.NET_TOP - 0.2, court.NET_TOP + 0.2
    for s in (-1, 1):
        b.rod(PAD, (0, s * y, 0), (0, s * y, pad), 0.09, 12)
        b.rod(STEEL, (0, s * y, pad), (0, s * y, top), 0.04)


def referee_stand(b: Batch):
    """The first referee's stand beside the far post: four legs, a platform with a back."""
    y0, h = court.NET_HALF + 1.1, 1.3
    for dx in (-0.3, 0.3):
        for dy in (-0.3, 0.3):
            b.rod(STEEL, (dx, y0 + dy, 0), (dx, y0 + dy, h), 0.02, 6)
    b.box(PAD, (0, y0, h), (0.36, 0.36, 0.03))
    b.box(WHITE, (0, y0 + 0.33, h + 0.35), (0.36, 0.02, 0.32))


def boards(b: Batch) -> str:
    """Advertising boards round the court: navy boxes (batched), their faces towards the court printed (one textured
    plane a side, scene/ads.png; xyaxes: the print's right and up as seen from the court)."""
    h, out = BOARD_H / 2, []
    for x, y, sx, sy, right, mat in ((0, BOARD_Y, 7.0, 0.04, "1 0 0", "ads_side"), (0, -BOARD_Y, 7.0, 0.04, "-1 0 0", "ads_side"),
                                     (BOARD_X, 0, 0.04, BOARD_Y - 0.2, "0 -1 0", "ads_end"),
                                     (-BOARD_X, 0, 0.04, BOARD_Y - 0.2, "0 1 0", "ads_end")):
        b.box(PAD, (x, y, h), (sx, sy, h))
        n = (-np.sign(x) * (sx + 0.002), -np.sign(y) * (sy + 0.002))
        out.append(f'<geom type="plane" pos="{x + n[0]:.3f} {y + n[1]:.3f} {h}" size="{max(sx, sy)} {h} 1" '
                   f'xyaxes="{right} 0 0 1" material="{mat}" {VIS}/>')
    return "".join(out)


def crowd(b: Batch, g, spots, top, along_y: bool):
    """Spectators sitting at `spots` on a step `top` high, facing the court, some seats empty: a shirt, a head, hair or
    a cap; some with their arms up, a few waving a flag."""
    for x, y in spots:
        if g.random() < 0.85:
            shirt = (0.1, 0.16, 0.24) if along_y else (0.16, 0.1, 0.24)
            colour, skin = g.choice(SHIRTS), g.choice(SKINS)
            b.box(colour, (x, y, top + 0.24), shirt)
            b.box(skin, (x, y, top + 0.6), (0.08, 0.08, 0.1))
            if g.random() < 0.3:
                b.box(g.choice(CAPS), (x, y, top + 0.715), (0.09, 0.09, 0.02))
            else:
                b.box(g.choice(HAIR), (x, y, top + 0.71), (0.085, 0.085, 0.02))
            arms = g.random()
            if arms < 0.15:                                   # cheering
                for s in (-1, 1):
                    dx, dy = (0, s * 0.19) if along_y else (s * 0.19, 0)
                    b.box(colour, (x + dx, y + dy, top + 0.62), (0.035, 0.035, 0.2))
                    b.box(skin, (x + dx, y + dy, top + 0.86), (0.04, 0.04, 0.04))
            elif arms < 0.19:                                 # a flag
                dx, dy = (0, 0.19) if along_y else (0.19, 0)
                b.rod(STEEL, (x + dx, y + dy, top + 0.4), (x + dx, y + dy, top + 1.25), 0.01, 4)
                half = (0.005, 0.18, 0.11) if along_y else (0.18, 0.005, 0.11)
                b.box(g.choice(FLAGS), (x + dx + half[0], y + dy + half[1], top + 1.13), half)


def stands(b: Batch):
    """Stands of four steps behind the far side and both ends, a spectator on most seats."""
    g = random.Random(11)

    def seats(lo, hi):
        out, v = [], lo
        while v < hi:
            out.append(v)
            v += 0.48 + g.random() * 0.1
        return out
    for k in range(4):
        y, top = 6.4 + 0.7 * k, 0.5 * (k + 1)
        b.box(SEAT, (0, y, top / 2), (7, 0.35, top / 2))
        crowd(b, g, [(x, y) for x in seats(-6.7, 6.8)], top, False)
    for s in (-1, 1):
        for k in range(4):
            x, top = s * (8.6 + 0.7 * k), 0.5 * (k + 1)
            b.box(SEAT, (x, 0, top / 2), (0.35, 4.6, top / 2))
            crowd(b, g, [(x, y) for y in seats(-4.3, 4.4)], top, True)


def parasol(b: Batch, x, y):
    """A team's parasol (red and white segments) over two chairs."""
    top = np.array([x, y, 2.3])
    b.rod(WHITE, (x, y, 0), top, 0.025, 6)
    for k in range(8):
        a0, a1 = 2 * math.pi * k / 8, 2 * math.pi * (k + 1) / 8
        rim = [top + [1.1 * math.cos(a), 1.1 * math.sin(a), -0.35] for a in (a0, a1)]
        b.add(RED if k % 2 else WHITE, [top + [0, 0, 0.12], *rim], ((0, 1, 2), (0, 2, 1)))
    for dx in (-0.35, 0.35):
        b.box(CHAIR, (x + dx, y, 0.42), (0.22, 0.2, 0.03))
        b.box(CHAIR, (x + dx, y - 0.2, 0.7), (0.22, 0.02, 0.28))
        for ex in (-0.18, 0.18):
            b.rod(STEEL, (x + dx + ex, y + 0.15, 0), (x + dx + ex, y + 0.15, 0.42), 0.012, 4)
            b.rod(STEEL, (x + dx + ex, y - 0.18, 0), (x + dx + ex, y - 0.18, 0.42), 0.012, 4)


def sails(b: Batch):
    """Small sailing boats out at sea (a white hull, a white sail), and the swimming zone's line of buoys."""
    for x in np.arange(-36.0, 37.0, 4.0):
        b.blob(BUOY[int(x / 4) % 2], (x, 44.0, 0.15), (0.3, 0.3, 0.25), 6, 4)
    for x, y, sz in ((-70, 75, 1.0), (25, 95, 1.3), (90, 70, 0.8), (-140, 150, 1.6), (60, 180, 2.0), (170, 130, 1.4),
                     (-30, 220, 2.4)):
        b.box(SAIL, (x, y, 0.3 * sz), (2.0 * sz, 0.6 * sz, 0.3 * sz))
        b.add(SAIL, [(x - 1.2 * sz, y, 0.6 * sz), (x + 1.4 * sz, y, 0.6 * sz), (x, y, 4.5 * sz)], ((0, 1, 2), (0, 2, 1)))


def palm(b: Batch, x, y, lean):
    """A palm tree: a leaning trunk of ten ringed segments, coconuts under a crown of twelve fronds in two tiers."""
    p = np.array([x, y, 0.0])
    for k in range(10):
        q = p + [lean * 0.125, 0.0, 0.5]
        b.rod(BARK if k % 2 else BARK_DARK, p, q, 0.16 - 0.0075 * k, 7)
        p = q
    for k in range(4):
        a = 2 * math.pi * (k + 0.5) / 4
        b.blob(NUT, p + [0.16 * math.cos(a), 0.16 * math.sin(a), -0.12], (0.08, 0.08, 0.09), 6, 4)
    for k in range(12):
        a = 2 * math.pi * k / 12 + (0.2 if k % 2 else 0.0)
        low = k % 2
        b.leaf(LEAF_DARK if low else LEAF, p + [1.1 * math.cos(a), 1.1 * math.sin(a), -0.3 - 0.25 * low], 1.2,
               0.28, a, 0.35 + 0.35 * low)


def hall(b: Batch, lamps: Batch):
    """arena: the hall round the court: four walls, the roof with its trusses, and the lamp banks over the court (they
    glow; the lights themselves are lights())."""
    for s in (-1, 1):
        b.box(WALL, (s * HALL_X, 0, HALL_H / 2), (0.2, HALL_Y, HALL_H / 2))
        b.box(WALL, (0, s * HALL_Y, HALL_H / 2), (HALL_X, 0.2, HALL_H / 2))
    b.box(ROOF, (0, 0, HALL_H), (HALL_X, HALL_Y, 0.2))
    for y in np.arange(-12.0, 12.1, 4.0):
        b.rod(TRUSS, (-HALL_X, y, HALL_H - 1.4), (HALL_X, y, HALL_H - 1.4), 0.12, 6)
    for x in np.arange(-16.0, 16.1, 4.0):
        b.rod(TRUSS, (x, -HALL_Y, HALL_H - 1.0), (x, HALL_Y, HALL_H - 1.0), 0.1, 6)
    for x in (-4.5, -1.5, 1.5, 4.5):
        for y in (-3.0, 0.0, 3.0):
            lamps.box(LAMP, (x, y, HALL_H - 1.7), (0.7, 0.35, 0.06))
    for s in (-1, 1):                                   # the sand pit's padded edge
        b.box(PAD, (0, s * PIT_Y, 0.06), (PIT_X, 0.08, 0.06))
        b.box(PAD, (s * PIT_X, 0, 0.06), (0.08, PIT_Y, 0.06))


def hall_stands(b: Batch):
    """arena: high stands on four sides, a spectator on most seats: far side and ends from the pit's edge up, the near
    side behind the sideline and broadcast cameras (y -6.5, -8.5) and not over them."""
    g = random.Random(11)

    def seats(lo, hi):
        out, v = [], lo
        while v < hi:
            out.append(v)
            v += 0.48 + g.random() * 0.1
        return out
    for side, y0, rows in ((1, PIT_Y + 0.4, 11), (-1, -10.0, 7)):
        for k in range(rows):
            y, top = side * (abs(y0) + 0.7 * k), 0.5 * (k + 1)
            b.box(HALL_SEAT, (0, y, top / 2), (PIT_X + 1.0, 0.35, top / 2))
            crowd(b, g, [(x, y) for x in seats(-PIT_X, PIT_X + 0.1)], top, False)
    for s in (-1, 1):
        for k in range(10):
            x, top = s * (PIT_X + 0.9 + 0.7 * k), 0.5 * (k + 1)
            b.box(HALL_SEAT, (x, 0, top / 2), (0.35, PIT_Y + 0.3, top / 2))
            crowd(b, g, [(x, y) for y in seats(-PIT_Y + 0.4, PIT_Y - 0.3)], top, True)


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


def clouds(b: Batch):
    """Cumulus over the bay: low ones over the far shore (they show above it from the court), higher ones nearer;
    puffs of flattened ellipsoids."""
    g = random.Random(5)
    for low in (True, False):
        for _ in range(9):
            x, y = g.uniform(-240, 240), g.uniform(230, 270) if low else g.uniform(170, 230)
            z, w = (g.uniform(30, 40), g.uniform(14, 24)) if low else (g.uniform(45, 70), g.uniform(10, 18))
            for _ in range(g.randint(4, 7)):
                r = w * g.uniform(0.45, 0.8)
                b.blob("1 1 1 1", (x + g.uniform(-w, w), y + g.uniform(-0.3 * w, 0.3 * w), z + g.uniform(0, 0.35 * r)),
                       (r, 0.8 * r, 0.42 * r), 10, 5)


def footprints() -> tuple[str, str]:
    """Footprints in the sand where the robots walk: short tracks on both halves of the court and between the teams'
    areas and the court, a G1's foot (22 x 10 cm) a step; one flat mesh."""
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
    for _ in range(120):
        track(g.choice([-1, 1]) * g.uniform(0.4, 3.6), g.uniform(-1.9, 1.9), g.uniform(0, 2 * math.pi),
              int(g.integers(2, 6)), 0.3)
    for sx in (-1, 1):                                 # to and from the team's parasol
        for _ in range(4):
            x0, y0 = sx * 5.6 + g.normal(0, 0.3), -6.0 + g.normal(0, 0.2)
            yaw = math.atan2(-1.6 - y0, sx * 2.5 - x0) + g.normal(0, 0.1)
            track(x0, y0, yaw, 13, 0.05)
    return flat("footprints", v, f, 0.003, f"{FOOT} 0.12")


def flat(name, v, f, z, rgba) -> tuple[str, str]:
    """A flat visual mesh at height z of the 2-D vertices v and triangles f (a flat mesh takes a shell inertia)."""
    vs = " ".join(f"{x:.3f} {y:.3f} {z}" for x, y in v)
    return (f'<mesh name="{name}" inertia="shell" vertex="{vs}" face="{" ".join(str(i) for t in f for i in t)}"/>',
            f'<geom type="mesh" mesh="{name}" rgba="{rgba}" {VIS}/>')


@functools.lru_cache(maxsize=2)
def build(v: str):
    """(<asset> body, <worldbody> body) of the venue in variant v."""
    b = Batch()                                        # round the court: they cast the baked shadows
    for part in (tapes, net, antennae, posts, referee_stand):
        part(b)
    prints = boards(b)
    textures = (f'<texture name="sand" type="2d" file="{os.path.join(TEX, "sand.png")}"/>'
                f'<texture name="banner" type="2d" file="{os.path.join(TEX, "banner.png")}"/>'
                f'<material name="banner" texture="banner" texrepeat="1 1" specular="0"/>'
                f'<texture name="ads" type="2d" file="{os.path.join(TEX, "ads.png")}"/>'
                f'<material name="ads_side" texture="ads" texrepeat="{14 / 6:.4f} 1" specular="0.1"/>'   # three panels
                f'<material name="ads_end" texture="ads" texrepeat="{2 * (BOARD_Y - 0.2) / 6:.4f} 1" specular="0.1"/>')
    foot_mesh, foot_geom = footprints()
    if v == "outdoor":
        return outdoor(b, prints, textures, foot_mesh, foot_geom)
    room, lamps = Batch(), Batch()
    hall(room, lamps)
    hall_stands(room)
    shade_meshes, shade_geoms = baked_shadows(b.triangles(skip=(NET,)), LAMPS)   # (the hall's own: under it, unseen)
    meshes, geoms = b.xml()
    room_meshes, room_geoms = room.xml("hall")
    lamp_meshes, lamp_geoms = lamps.xml("lamp", 1.0)
    by = HALL_Y - 0.25                                 # the event's name over the far stand, on the wall
    banner = (f'<geom type="box" pos="0 {by} 9.5" size="6 0.6 0.01" euler="1.5708 0 0" material="banner" {VIS}/>'
              f'<geom type="box" pos="0 {by + 0.03} 9.5" size="6.05 0.02 0.65" rgba="0.08 0.12 0.3 1" {VIS}/>')
    assets = (textures + f'<material name="sand" texture="sand" texrepeat="{2 * PIT_X / 5:.2f} {2 * PIT_Y / 5:.2f}" '
              f'specular="0" shininess="0"/><material name="floor" rgba="{FLOOR}" specular="0.15" shininess="0.3"/>'
              f'{meshes}{room_meshes}{lamp_meshes}{shade_meshes}{foot_mesh}')
    body = (f'<geom name="ground" type="plane" size="{HALL_X} {HALL_Y} 0.1" pos="0 0 -0.002" material="floor" {VIS}/>'
            f'<geom type="plane" size="{PIT_X} {PIT_Y} 0.1" material="sand" {VIS}/>'
            + geoms + room_geoms + lamp_geoms + prints + banner + foot_geom + shade_geoms)
    return assets, body


def outdoor(b: Batch, prints, textures, foot_mesh, foot_geom):
    """The outdoor variant: a beach centre court (stands behind the far side and both ends, palms, parasols, the sea
    with its boats and buoys, the far shore, clouds)."""
    for part in (stands, sails):
        part(b)
    for p in PALMS:
        palm(b, *p)
    for x, y in PARASOLS:
        parasol(b, x, y)
    meshes, geoms = b.xml()
    frame = Batch()                                    # the banner's frame casts a shadow too; the net's cords hardly
    frame.box(SHADE, (0, 9.03, 3.1), (6.05, 0.02, 0.65))
    shade_meshes, shade_geoms = baked_shadows(np.concatenate([b.triangles(skip=(NET,)), frame.triangles()]), SUN)
    far, sky_b = Batch(), Batch()
    coast(far)
    clouds(sky_b)
    far_meshes, far_geoms = far.xml("far", 0.15)
    cloud_meshes, cloud_geoms = sky_b.xml("cloud", 0.6)
    assets = (textures + f'<material name="sand" texture="sand" texrepeat="16 16" specular="0" shininess="0"/>'
              f'<texture name="sea" type="2d" file="{os.path.join(TEX, "sea.png")}"/>'     # swell along the shore
              f'<material name="sea_near" texture="sea" texrepeat="60 6" rgba="0.2 0.62 0.74 1" specular="0.6" '
              f'shininess="0.9"/>'
              f'<material name="sea_far" texture="sea" texrepeat="60 46" rgba="0.14 0.42 0.66 1" specular="0.6" '
              f'shininess="0.9"/>'
              f'{meshes}{shade_meshes}{far_meshes}{cloud_meshes}{foot_mesh}')     # to 6 m, a board high
    banner = (f'<geom type="box" pos="0 9.0 3.1" size="6 0.6 0.01" euler="1.5708 0 0" material="banner" {VIS}/>'
              f'<geom type="box" pos="0 9.03 3.1" size="6.05 0.02 0.65" rgba="0.08 0.12 0.3 1" {VIS}/>')
    sea = (f'<geom type="box" pos="0 31 0.012" size="300 1 0.01" rgba="0.93 0.95 0.96 1" {VIS}/>'     # the surf
           f'<geom type="box" pos="0 47 0.01" size="300 15 0.01" material="sea_near" {VIS}/>'
           f'<geom type="box" pos="0 {(62 + COAST_Y) / 2} 0.01" size="300 {(COAST_Y - 62) / 2} 0.01" material="sea_far" '
           f'{VIS}/>')                                      # to the far shore
    body = (f'<geom name="ground" type="plane" size="40 40 0.1" material="sand" {VIS}/>' + geoms + prints + banner
            + sea + far_geoms + cloud_geoms + foot_geom + shade_geoms)
    return assets, body


def assets(v=None) -> str:
    return build(v or variant())[0]


def xml(v=None) -> str:
    """The venue (but the shadows), for the worldbody."""
    return build(v or variant())[1]


def baked_shadows(tris, light=SUN) -> tuple[str, str]:
    """The static venue's shadows on the sand along SUN (the robots' and the ball's are the discs): its triangles
    projected and rasterized (CELL), so overlaps do not darken twice; a core and a soft rim a cell wide, each one flat
    mesh of rectangles. Flat parts (the tapes) and the boats at sea cast nothing."""
    from PIL import Image, ImageDraw
    t = tris[(tris[..., 2] > 0.05).any(axis=1) & (tris[..., 1].mean(axis=1) < 25)]
    p = (t[..., :2] + t[..., 2:3] / -light[2] * np.array(light[:2])).reshape(-1, 3, 2)
    lo = p.reshape(-1, 2).min(axis=0) - 2 * CELL
    w, h = (np.ceil((p.reshape(-1, 2).max(axis=0) - lo) / CELL) + 3).astype(int)
    img = Image.new("1", (int(w), int(h)))
    draw = ImageDraw.Draw(img)
    for tri in (p - lo) / CELL:
        draw.polygon([tuple(v) for v in tri], fill=1)
    core = np.asarray(img, bool)
    grown = core.copy()
    for axis in (0, 1):
        for step in (-1, 1):
            grown |= np.roll(core, step, axis=axis)
    assets, geoms = [], []
    for name, mask, alpha in (("shade_core", core, 0.24), ("shade_rim", grown & ~core, 0.12)):
        v, f = [], []
        for a, b, j0, j1 in rectangles(mask):
            x0, x1, y0, y1 = lo[0] + a * CELL, lo[0] + b * CELL, lo[1] + j0 * CELL, lo[1] + j1 * CELL
            n = len(v)
            v += [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            f += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
        mesh, geom = flat(name, v, f, 0.007, f"{SHADE} {alpha}")       # over the tapes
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
    """outdoor: the sun (warm, along SUN) and the sky's bluish fill from the other side; arena: two spots from the lamp
    banks on the court (the stands darker) and a dim fill. No shadow maps (a CPU renderer would draw the scene twice:
    the shadow discs stand in)."""
    if (v or variant()) == "arena":
        return "".join(f'<light pos="{x} 0 {HALL_H - 2}" dir="{-x / 40:.3f} 0 -1" cutoff="48" exponent="6" '
                       f'diffuse="0.62 0.6 0.56" specular="0.25 0.25 0.24" attenuation="1 0 0" castshadow="false"/>'
                       for x in (-3.5, 3.5)) + \
            ('<light directional="true" pos="0 0 20" dir="0.1 0.3 -1" diffuse="0.18 0.18 0.2" specular="0 0 0" '
             'castshadow="false"/>')
    fill = (-SUN[0], -SUN[1], 0.6 * SUN[2])
    return (f'<light directional="true" pos="0 0 20" dir="{SUN[0]} {SUN[1]} {SUN[2]}" diffuse="0.8 0.76 0.68" '
            f'specular="0.3 0.3 0.28" castshadow="false"/>'
            f'<light directional="true" pos="0 0 20" dir="{fill[0]} {fill[1]} {fill[2]}" diffuse="0.16 0.18 0.22" '
            f'specular="0 0 0" castshadow="false"/>')


def satin(root) -> None:
    """The robots' materials (the library's black and metal) with a satin sheen."""
    for mt in root.iter("material"):
        if mt.get("name", "").endswith(("g1_m_black", "g1_m_metal")):
            mt.set("specular", "0.45")
            mt.set("shininess", "0.55")


def shadow_bodies() -> str:
    """Soft shadow discs (mocap, placed each frame by the render state) under the robots and the ball."""
    out = []
    for n in SHADOWS:                                  # two discs: a soft rim and a darker core
        r = 0.11 if n == "ball" else 0.32
        out.append(f'<body name="shadow_{n}" mocap="true" pos="0 0 -5">'
                   f'<geom type="cylinder" size="{r} 0.001" rgba="{SHADE} 0.18" {VIS}/>'
                   f'<geom type="cylinder" pos="0 0 0.0005" size="{0.7 * r:.3f} 0.001" rgba="{SHADE} 0.22" {VIS}/></body>')
    return "".join(out)


def shadow_at(p, size_height: float = 0.0):
    """Where the light puts the shadow of a point p (on the sand, offset along the light by the height)."""
    d = light_dir()
    k = max(0.0, p[2] - size_height) / -d[2]
    return [p[0] + d[0] * k, p[1] + d[1] * k, 0.004]


# ------------------------------------------------------------------------------------------------ textures
def write_textures() -> None:
    """scene/sand.png (tileable grain and wind ripples), scene/banner.png (the event's name over the stand),
    scene/ads.png (the boards' panels) and scene/sea.png (the swell)."""
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(TEX, exist_ok=True)
    g = np.random.default_rng(7)
    n = 512

    def noise(scale):                                  # tileable: white noise low-passed in the frequency domain
        f = np.fft.fft2(g.normal(size=(n, n)))
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
        v = np.real(np.fft.ifft2(f * np.exp(-(k * scale) ** 2)))
        return v / v.std()
    yy, xx = np.mgrid[0:n, 0:n] / n
    ripple = np.sin(2 * np.pi * (6 * xx + 2 * yy) + 1.5 * noise(20))
    shade = 1 + 0.035 * noise(30) + 0.025 * noise(6) + 0.02 * ripple + 0.05 * (g.random((n, n)) - 0.5)
    base = np.array([0.86, 0.77, 0.57])
    Image.fromarray((np.clip(base * shade[..., None], 0, 1) * 255).astype(np.uint8)).save(os.path.join(TEX, "sand.png"))
    img = Image.new("RGB", (1600, 160), (20, 31, 77))
    d = ImageDraw.Draw(img)
    text, size = "BEACH VOLLEYBALL", 92
    while True:                                        # the largest font that fits with a margin
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        w = d.textlength(text, font=font)
        if w < 1500:
            break
        size -= 2
    d.text(((1600 - w) / 2, 80 - size * 0.6), text, font=font, fill=(240, 242, 248))
    d.rectangle([0, 0, 1599, 9], fill=(38, 120, 200))
    d.rectangle([0, 150, 1599, 159], fill=(38, 120, 200))
    img.save(os.path.join(TEX, "banner.png"))
    panels = (("BEACH VOLLEYBALL", (20, 31, 77), (240, 242, 248)), ("2 v 2", (235, 238, 242), (20, 31, 77)),
              ("BEACH VOLLEYBALL", (16, 96, 104), (240, 242, 248)))
    img = Image.new("RGB", (640 * len(panels), 256))
    d = ImageDraw.Draw(img)
    for k, (text, bg, fg) in enumerate(panels):
        d.rectangle([640 * k, 0, 640 * k + 639, 255], fill=bg)
        d.rectangle([640 * k, 0, 640 * k + 639, 15], fill=(38, 120, 200))
        size = 96
        while True:                                    # the largest font that fits the panel with a margin
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
            w = d.textlength(text, font=font)
            if w < 560:
                break
            size -= 2
        d.text((640 * k + (640 - w) / 2, 136 - size * 0.6), text, font=font, fill=fg)
    img.save(os.path.join(TEX, "ads.png"))
    swell = np.sin(2 * np.pi * 8 * yy + 2.0 * noise(12)) * 0.5 + 0.5          # crests along the shore (x)
    v = 0.86 + 0.1 * swell + 0.05 * noise(4) + 0.08 * (swell > 0.93)            # bright crests, fine chop
    Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).convert("RGB").save(os.path.join(TEX, "sea.png"))


if __name__ == "__main__":
    write_textures()
