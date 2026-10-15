"""The ballpark's looks (MJCF; nothing here collides or weighs anything: every geom is a static world geom with
contype="0" conaffinity="0", so the physics is the same bit for bit without it). Everything is placed from field.py's
constants (the bases' distance F.BASE, the fence's radius F.FENCE, the pitching distance F.PITCH, the backstop), so the
park follows the calibration: the stands, the bullpens, the towers and the scoreboard stand relative to the fence and
the foul lines.

What is drawn:
  the ground   the grass's mowing crosshatch (passes along both foul lines: the ground plane's texture), the
               infield grass's checker, the clay (textured: the skin, the dirt round home, the mound, the cut-outs at
               first and third, the on-deck circles), the warning track in front of the fence (crushed brick);
  chalk        the foul lines to the fence, the batter's boxes, the catcher's box; the bases, home plate and the
               pitcher's plate (white, on the ground);
  the fence    its padding (panels and seams), a yellow top line, the distances in metres (painted digits), the yellow
               foul poles with their screens; the batter's eye: a matte green-black wall beyond centre field between the
               bleachers, high enough to back a pitch's flight seen from the plate;
  the park     a grandstand behind the backstop and along both foul lines (spectators on the front rows, a crowd
               texture behind, LED ribbon boards "BASEBALL"; a steel roof over its upper rows from third base round to
               first, the press box under it behind home plate), the dugouts in front of it (bench, players, bat
               rack), a bullpen down each line (mound, rubber, plate, bench), bleachers beyond the outfield corners, a
               scoreboard over the right-field bleachers (a line score: innings 1-9, R H E, two rows; ball, strike,
               out), six light towers, a sky with clouds (scene/sky.png, a cube map);
  outside      a paved concourse round the park, a lawn with two rows of trees; in the sky's cube map the land, the
               woods and a hazy skyline on the horizon.

Colour rule: the players find the white ball (0.97 0.97 0.95) by colour, and a lit face is brightened up to about
1.4x (the headlight and the sun; an emissive one about 2x), so every colour off the ground keeps a channel at most
MAX_LOW (an emissive one half that): no white or pale shirts, lamps, text, clouds or sky anywhere behind the ball's
path; white only on the ground (CHALK), and the ground outside the field keeps the rule too. The only text is
"BASEBALL", digits and the scoreboard's labels. build() checks the colours, write_textures() the textures. The many
small parts are batched into one mesh per look (a CPU renderer pays per geom). Run as a script, it writes the
textures into scene/.
"""
from __future__ import annotations

import functools
import math
import os
import random

import numpy as np

import field as F

VIS = 'contype="0" conaffinity="0"'
HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "scene")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MAX_LOW = 0.5                                     # every colour off the ground keeps a channel at most this
# the flat layers' tops above the ground (m), 3 mm apart (no z-fighting in the far views)
DIRT_Z, GRASS_Z, CUT_Z, CHALK_Z, PLATE_Z, BAG_H = 0.003, 0.006, 0.009, 0.012, 0.015, 0.04
ARC = 95 / 90                                     # the infield arc's radius about the pitcher's plate (bases; 95 ft)
PATH, SKIN_FOUL = 0.45, 0.6                       # m: the base paths' dirt inside the lines; the skin's reach outside
HOME_R, MOUND_R, CUT_R, DECK_R = 2.0, 0.9, 0.75, 0.5   # m: the dirt circles round home (holds the full-size boxes),
                                                  # the mound, the bags at first and third; the on-deck circles
CATCHER_HW = 0.546                                # m: the catcher's box's half width (OBR 2.01: 43 in)
WARNING, FENCE_T = 1.0, 0.15                      # m: the warning track's width; the fence's thickness (scene.py)
NET_HALF = 3.0                                    # m: the backstop net's half width (scene.py)
STRIPE = F.BASE / 5                               # m: a mowing pass's width (the outfield: passes along both lines)
CHECKS = 6                                        # the infield grass's checker: squares along a side
CLAY_TILE = 2.0                                   # m: the clay's and the track's texture tile
PANEL = 1.2                                       # m: about a fence pad's width
NUM_H = 0.42                                      # the distance digits' height, a share of the fence's
DIGIT_ASPECT = 64 / 96                            # scene/digits.png: a digit's cell, wide / high
EYE_DEG, EYE_GAP = 14.0, 3.0                      # deg: the batter's eye's half width seen from home; to the bleachers
EYE_Z, APEX_Z = 1.2, 1.5                          # m: a batter's eyes; a slow pitch's top, halfway to the plate
STAND_GAP = 0.4                                   # m: the grandstand behind the net and beside its ends
WALL_H, WALL_T, TREAD, RISE, FLOOR0 = 1.1, 0.25, 0.85, 0.45, 0.5   # m: the stands' front wall; a row; the 1st floor
SEAT, FULL = 0.55, 0.92                           # m: a seat's width; the share of seats taken
CROWD_TILE = (16, 4)                              # scene/crowd.png: seats x rows
RIBBON = (0.45, 0.05, 3.2)                        # m: the ribbon's top and bottom below the wall's top; a print
DUGOUT = (1.8, 3.4, 1.0)                          # m: from the grandstand's corner along its side, length, depth
BULLPEN = (0.8, 0.45, 1.5)                        # m: after the dugout along the side; from the wall; the lane's width
CHALK = "0.96 0.96 0.94 1"                        # white: on the ground only
PAD, SEAM, YELLOW = "0.08 0.3 0.2 1", "0.03 0.13 0.08 1", "0.95 0.78 0.1 1"
CONCRETE, SEATS, STEEL = "0.4 0.4 0.42 1", "0.12 0.22 0.42 1", "0.3 0.32 0.35 1"
SHADE, BENCH, ROOF, BAT = "0.06 0.07 0.08 1", "0.42 0.27 0.15 1", "0.12 0.17 0.27 1", "0.62 0.42 0.22 1"
HEDGE = "0.05 0.15 0.07 1"                        # the junipers at the batter's eye's foot
GLASS, ROOFS = "0.1 0.14 0.2 1", "0.24 0.26 0.29 1"   # the press box's windows; the grandstand's roof
BARK = "0.28 0.2 0.13 1"                          # the trees' trunks; their leaves (materials leaf0..3)
LEAVES = ("0.12 0.28 0.11 1", "0.17 0.34 0.13 1", "0.09 0.22 0.1 1", "0.2 0.32 0.1 1")
ROOF_REACH, ROOF_FRONT, ROOF_Z = 0.55, 0.42, 2.2  # the roof: along each side (a share of it); its front edge (a share
                                                  # of the stands' depth); its underside above the back wall's top
PRESS = (1.3, 1.75)                               # m: the press box's depth, height on the back wall behind home
PARK_C = (5.0, 0.0)                               # the outside's centre (rays from it: the concourse, the lawn)
PLAZA, OUT_R, PLAZA_Z, LAWN_Z = 4.0, 34.0, 0.02, 0.04   # m: the concourse's width past the park's hull; the lawn's
                                                  # reach from PARK_C; their heights (above the ground: no z-fighting)
PAVE_TILE, LAWN_TILE = 3.0, 6.0                   # m: the concourse's and the lawn's texture tiles
TEAMS = ("0.12 0.2 0.45 1", "0.55 0.1 0.12 1")    # the dugouts' and bullpens' players: third base's, first base's
SHIRTS = ("0.12 0.2 0.45 1", "0.75 0.15 0.15 1", "0.2 0.35 0.75 1", "0.2 0.5 0.28 1", "0.9 0.45 0.1 1",
          "0.45 0.45 0.48 1", "0.1 0.1 0.12 1", "0.85 0.68 0.15 1", "0.45 0.12 0.2 1", "0.15 0.45 0.5 1",
          "0.6 0.08 0.1 1", "0.08 0.12 0.3 1", "0.4 0.24 0.5 1", "0.8 0.38 0.5 1", "0.5 0.35 0.2 1",
          "0.3 0.3 0.32 1", "0.5 0.55 0.3 1", "0.25 0.45 0.65 1", "0.85 0.72 0.3 1", "0.6 0.08 0.1 1")
SKINS = ("0.85 0.64 0.5 1", "0.62 0.45 0.33 1", "0.4 0.28 0.2 1", "0.75 0.55 0.42 1")
HAIR = ("0.07 0.05 0.04 1", "0.22 0.13 0.07 1", "0.42 0.28 0.14 1", "0.32 0.31 0.3 1")
CAPS = ("0.12 0.2 0.45 1", "0.75 0.15 0.15 1")
# materials: (attributes, kind): "ground" (on the ground: free of the rule), "lit" or "emissive" (an rgba or a texture
# off the ground, checked against MAX_LOW or MAX_LOW / 2)
MATERIALS = {
    "turf": ('texture="turf" specular="0"', "ground"),
    "clay": ('texture="clay" specular="0"', "ground"),
    "clay2": ('texture="clay" rgba="0.93 0.86 0.83 1" specular="0"', "ground"),
    "track": ('texture="track" specular="0"', "ground"),
    "pad": ('texture="pad" specular="0.5" shininess="0.5"', "lit"),
    "digits": ('texture="digits" specular="0.5" shininess="0.5"', "lit"),
    "eye": ('rgba="0.04 0.085 0.06 1" specular="0" shininess="0"', "lit"),
    "crowd": ('texture="crowd" specular="0"', "lit"),
    "ribbon": ('texture="ribbon" emission="0.35" specular="0"', "emissive"),
    "board": ('texture="board" emission="0.4" specular="0"', "emissive"),
    "lamps": ('texture="lamps" emission="0.6" specular="0"', "emissive"),
    "pave": ('texture="pave" specular="0"', "ground"),
    "lawn": ('texture="lawn" specular="0"', "ground"),
    **{f"leaf{k}": (f'rgba="{c}" specular="0.05" shininess="0.1"', "lit") for k, c in enumerate(LEAVES)},
}
TEXTURES = {"grass": "ground", "turf": "ground", "clay": "ground", "track": "ground", "pave": "ground",
            "lawn": "ground", "pad": "lit", "digits": "lit", "crowd": "lit", "ribbon": "emissive", "board": "emissive",
            "lamps": "emissive", "sky": "lit"}
SKY_LAYOUT = ".U..LFRB.D.."                       # scene/sky.png: the cube's faces in a 4 x 3 cross
_PHI = (1 + 5 ** 0.5) / 2
ICO_V = np.array([(-1, _PHI, 0), (1, _PHI, 0), (-1, -_PHI, 0), (1, -_PHI, 0), (0, -1, _PHI), (0, 1, _PHI),
                  (0, -1, -_PHI), (0, 1, -_PHI), (_PHI, 0, -1), (_PHI, 0, 1), (-_PHI, 0, -1), (-_PHI, 0, 1)]) / \
    math.hypot(1, _PHI)                               # an icosahedron's corners (unit radius) and faces
ICO_F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]


def _subdivide(vs, fs):
    """Each triangle of a unit sphere's mesh cut in four (the new corners pushed onto the sphere)."""
    vs, cache, out = [tuple(v) for v in vs], {}, []

    def mid(a, b):
        if (b, a) in cache:
            return cache[(b, a)]
        m = np.add(vs[a], vs[b])
        vs.append(tuple(m / np.linalg.norm(m)))
        cache[(a, b)] = len(vs) - 1
        return cache[(a, b)]
    for a, b, c in fs:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    vs = np.array(vs)
    return vs, [f if np.cross(vs[f[1]] - vs[f[0]], vs[f[2]] - vs[f[0]]) @ vs[list(f)].sum(0) > 0 else f[::-1]
                for f in out]                                         # turned outwards


BALL_V, BALL_F = _subdivide(ICO_V, ICO_F)         # 42 corners, 80 faces: a tree crown's ball


class Batch:
    """Seen-only triangles gathered into one mesh per look (an rgba, or "mat:<material>" with texture coordinates or
    none): a few geoms for many parts. MuJoCo culls back faces: closed parts are turned outwards, flat ones up."""

    def __init__(self):
        self.parts: dict[str, tuple[list, list, list]] = {}

    def add(self, look, verts, faces, uv=None):
        vs, fs, ts = self.parts.setdefault(look, ([], [], []))
        n = len(vs)
        vs += [[float(x) for x in v] for v in verts]
        fs += [[a + n, b + n, c + n] for a, b, c in faces]
        ts += [[float(x) for x in t] for t in uv or ()]

    def prism(self, look, ring, offset):
        """A closed prism: the planar convex polygon `ring` (3D points) swept by the vector `offset`."""
        ring = np.asarray(ring, float)
        k = len(ring)
        verts = np.vstack([ring, ring + np.asarray(offset, float)])
        faces = [(0, i + 1, i) for i in range(1, k - 1)] + [(k, k + i, k + i + 1) for i in range(1, k - 1)]
        for i in range(k):
            j = (i + 1) % k
            faces += [(i, j, k + j), (i, k + j, k + i)]
        vol = sum(np.dot(verts[a], np.cross(verts[b], verts[c])) for a, b, c in faces)
        self.add(look, verts, faces if vol > 0 else [(a, c, b) for a, b, c in faces])

    def box(self, look, centre, half, yaw=0.0):
        """A box turned by yaw about z (half sizes along its own axes)."""
        c, s = math.cos(yaw), math.sin(yaw)
        hx, hy, hz = half
        ring = [(centre[0] + c * u - s * v, centre[1] + s * u + c * v, centre[2] - hz)
                for u, v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
        self.prism(look, ring, (0, 0, 2 * hz))

    def slab(self, look, pts, z0, z1):
        """A convex footprint (x, y) from z0 up to z1."""
        self.prism(look, [(x, y, z0) for x, y in pts], (0, 0, z1 - z0))

    def flat(self, look, pts, z, uv=None):
        """A flat convex polygon at height z, facing up; uv: its texture coordinates as a function of (x, y)."""
        pts = np.asarray(pts, float)
        area = np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
        pts = pts if area > 0 else pts[::-1]
        self.add(look, [(x, y, z) for x, y in pts], [(0, i, i + 1) for i in range(1, len(pts) - 1)],
                 [uv(x, y) for x, y in pts] if uv else None)

    def quad(self, look, corners, uv, facing):
        """A one-sided textured quad (corners in order, their uv: v = 0 is the image's top row), its face turned
        towards the vector `facing`."""
        p = np.asarray(corners, float)
        normal = np.cross(p[1] - p[0], p[3] - p[0])
        self.add(look, p, [(0, 1, 2), (0, 2, 3)] if normal @ facing > 0 else [(0, 2, 1), (0, 3, 2)], uv)

    def rod(self, look, p0, p1, r, sides=8):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        a = (p1 - p0) / np.linalg.norm(p1 - p0)
        u = np.cross(a, [0, 0, 1] if abs(a[2]) < 0.9 else [1, 0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(a, u)
        ring = [p0 + r * (math.cos(2 * math.pi * k / sides) * u + math.sin(2 * math.pi * k / sides) * w)
                for k in range(sides)]
        self.prism(look, ring, p1 - p0)

    def blob(self, look, centre, radii, g: random.Random, jitter=0.15):
        """A lumpy ball (a tree's crown): a sphere's mesh scaled by radii, each corner moved in or out by up to
        `jitter`."""
        k = 1 + np.array([g.uniform(-jitter, jitter) for _ in BALL_V])
        self.add(look, BALL_V * np.asarray(radii, float) * k[:, None] + np.asarray(centre, float), BALL_F)

    def xml(self) -> tuple[str, str]:
        """(<asset> meshes, <worldbody> geoms)."""
        assets, geoms = [], []
        for k, (look, (vs, fs, ts)) in enumerate(sorted(self.parts.items())):
            assert not ts or len(ts) == len(vs), f"{look}: texture coordinates for some parts only"
            tex = f' texcoord="{" ".join(f"{x:.4f}" for t in ts for x in t)}"' if ts else ""
            vert = " ".join(f"{x:.4f}" for v in vs for x in v)
            assets.append(f'<mesh name="park{k}" inertia="shell" vertex="{vert}"{tex} '
                          f'face="{" ".join(str(i) for f in fs for i in f)}"/>')
            paint = f'material="{look[4:]}"' if look.startswith("mat:") else f'rgba="{look}"'
            geoms.append(f'<geom type="mesh" mesh="park{k}" {paint} {VIS}/>')
        return "".join(assets), "".join(geoms)


# ------------------------------------------------------------------------------------------------ plane geometry
def polar(r, deg):
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def disc(c, r, n=48):
    return [(c[0] + r * math.cos(2 * math.pi * k / n), c[1] + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def clip(poly, a, b, c):
    """The convex polygon cut to the half plane a x + b y <= c."""
    out = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def strip(a, c, w):
    """The rectangle of width w along the segment a -> c."""
    d = np.subtract(c, a, dtype=float)
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * w / 2
    return [tuple(a - n), tuple(c - n), tuple(c + n), tuple(a + n)]


def outward(p, q):
    """The unit normal of the segment p -> q away from the diamond's middle."""
    d = np.subtract(q, p, dtype=float)
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    return n if n @ (np.add(p, q) / 2 - (F.BASE / math.sqrt(2), 0.0)) > 0 else -n


def offsets(line, d):
    """The polyline `line` moved d outwards (mitred corners)."""
    pts = np.asarray(line, float)
    ns = [outward(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    ms = [ns[0]] + [(ns[i - 1] + ns[i]) / (1 + ns[i - 1] @ ns[i]) for i in range(1, len(ns))] + [ns[-1]]
    return pts + d * np.array(ms)


def band(line, d0, d1):
    """Per segment of `line` the quad between its offsets d0 and d1."""
    a, c = offsets(line, d0), offsets(line, d1)
    return [[a[i], a[i + 1], c[i + 1], c[i]] for i in range(len(line) - 1)]


def ground_uv(tile, deg=0.0, origin=(0.0, 0.0)):
    """Texture coordinates of a ground point: tiles of `tile` metres, turned by deg about `origin`."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return lambda x, y: ((c * (x - origin[0]) + s * (y - origin[1])) / tile,
                         (-s * (x - origin[0]) + c * (y - origin[1])) / tile)


CLAY_UV = ground_uv(CLAY_TILE)


def hull(pts):
    """The convex hull of 2D points, counter-clockwise."""
    pts = sorted(set(map(tuple, np.round(np.asarray(pts, float), 3))))

    def chain(ps):
        out = []
        for p in ps:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) -
                                     (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    return np.array(chain(pts) + chain(pts[::-1]))


def exit_range(poly, c, d):
    """How far the ray from c (inside the convex polygon `poly`, counter-clockwise) along the unit vector d runs in
    it."""
    e = np.roll(poly, -1, axis=0) - poly
    n = np.stack([e[:, 1], -e[:, 0]], axis=1)                         # outward normals
    nd = n @ d
    return float(np.min(np.einsum("ij,ij->i", n, poly - c)[nd > 1e-12] / nd[nd > 1e-12]))


class Side:
    """The grandstand's side along the foul line on side s (+1: third base's, y > 0; -1: first base's): from its
    corner beside the backstop to its end at the foul pole; u along it, n away from the field, t and d along them."""

    def __init__(self, s: int):
        xb, yb = F.BACKSTOP - STAND_GAP, NET_HALF + STAND_GAP
        xe = F.FENCE / math.sqrt(2)
        self.corner, self.end = np.array([xb, s * yb]), np.array([xe, s * (xe + yb - xb)])
        self.length = float(np.linalg.norm(self.end - self.corner))
        self.u, self.n = (self.end - self.corner) / self.length, outward(self.corner, self.end)

    def at(self, t, d):
        return self.corner + t * self.u + d * self.n

    def box(self, b: Batch, look, t, d, z):
        """A box with t (along u), d (along n) and z as (low, high) pairs."""
        c = self.at((t[0] + t[1]) / 2, (d[0] + d[1]) / 2)
        b.box(look, (*c, (z[0] + z[1]) / 2), ((t[1] - t[0]) / 2, (d[1] - d[0]) / 2, (z[1] - z[0]) / 2),
              math.atan2(self.u[1], self.u[0]))

    def flat(self, b: Batch, look, t, d, z, uv=None):
        b.flat(look, [self.at(tt, dd) for tt, dd in ((t[0], d[0]), (t[1], d[0]), (t[1], d[1]), (t[0], d[1]))], z, uv)


# ------------------------------------------------------------------------------------------------ the field
def ground(b: Batch):
    """The skin (the arc about the pitcher's plate, a little past the foul lines, short of the warning track), the
    infield grass inside the base paths (a checker along the paths), the dirt circles and the on-deck circles, the
    warning track along the fence."""
    skin = disc((F.PITCH, 0.0), ARC * F.BASE, 96)
    for s in (-1, 1):
        skin = clip(skin, -1.0, s * 1.0, SKIN_FOUL)                  # s y - x <= SKIN_FOUL
    for deg in range(-45, 46, 5):                                     # never past the warning track
        skin = clip(skin, math.cos(math.radians(deg)), math.sin(math.radians(deg)), F.FENCE - WARNING)
    b.flat("mat:clay", skin, DIRT_Z, CLAY_UV)
    r, h = F.BASE / math.sqrt(2), (F.BASE / 2 - PATH) * math.sqrt(2)
    b.flat("mat:turf", [(r - h, 0), (r, -h), (r + h, 0), (r, h)], GRASS_Z,
           ground_uv(2 * (F.BASE - 2 * PATH) / CHECKS, 45.0, (r - h, 0.0)))   # a texture tile: 2 x 2 squares
    for c, rad in (((F.PLATE_FRONT / 2, 0.0), HOME_R), ((F.PITCH + 0.1, 0.0), MOUND_R), (F.base_xy(1), CUT_R),
                   (F.base_xy(3), CUT_R)):
        b.flat("mat:clay2", disc(c, rad), CUT_Z, CLAY_UV)
    for s in (-1, 1):                                                 # between home and the dugouts
        b.flat("mat:clay2", disc(0.55 * dugout_centre(Side(s)), DECK_R, 32), CUT_Z, CLAY_UV)
    for k in range(36):
        a0, a1 = -45 + 2.5 * k, -45 + 2.5 * (k + 1)
        b.flat("mat:track", [polar(F.FENCE - WARNING, a0), polar(F.FENCE, a0), polar(F.FENCE, a1),
                             polar(F.FENCE - WARNING, a1)], DIRT_Z, CLAY_UV)


def plate(b: Batch, apex, axis, z):
    """A home plate (chalk) with its apex at `apex`, its front edge towards the unit vector `axis`."""
    hw, side = F.PLATE_W / 2, F.PLATE_FRONT - 0.216                     # its sides 8.5 in
    a, p = np.asarray(axis, float), np.array([-axis[1], axis[0]], float)
    b.flat(CHALK, [np.asarray(apex) + x * a + y * p for x, y in
                   ((0, 0), (side, -hw), (F.PLATE_FRONT, -hw), (F.PLATE_FRONT, hw), (side, hw))], z)


def rubber(b: Batch, front, axis, z):
    """A pitcher's plate (chalk), its front edge's middle at `front`, its back along the unit vector `axis`."""
    a, p = np.asarray(axis, float), np.array([-axis[1], axis[0]], float)
    w, dp = F.RUBBER[0] / 2, F.RUBBER[1]
    b.flat(CHALK, [np.asarray(front) + x * a + y * p for x, y in ((0, -w), (dp, -w), (dp, w), (0, w))], z)


def chalk(b: Batch):
    """The foul lines (from the batter's boxes to the fence), both batter's boxes, the catcher's box; the bags, home
    plate and the pitcher's plate."""
    w, x0, x1 = F.LINE_W, F.BOX_X[0], F.BOX_X[1]
    lines = [((x1, s * x1), polar(F.FENCE, s * 45)) for s in (-1, 1)]
    for s in (-1, 1):
        y0, y1 = s * F.BOX_IN, s * F.BOX_OUT
        lines += [((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))]
    xc = max(x0 - 2.44, F.BACKSTOP + 0.3)                              # the catcher's box (8 ft), short of the net
    lines += [((x0, CATCHER_HW), (xc, CATCHER_HW)), ((x0, -CATCHER_HW), (xc, -CATCHER_HW)),
              ((xc, -CATCHER_HW), (xc, CATCHER_HW))]
    for a, c in lines:
        b.flat(CHALK, strip(np.array(a), np.array(c), w), CHALK_Z)
    plate(b, (0.0, 0.0), (1.0, 0.0), PLATE_Z)
    rubber(b, (F.PITCH, 0.0), (1.0, 0.0), PLATE_Z)
    for k in (1, 2, 3):
        x, y = F.base_xy(k)
        b.slab(CHALK, disc((x, y), F.BAG / math.sqrt(2), 4), 0.0, BAG_H)    # a square, its sides at 45 degrees


def fence(b: Batch):
    """The fence's padding (panels with seams, a yellow top line), the distance markers (the radius in metres, at the
    panels' middles near the lines and in the alleys), the foul poles (each with its screen on the fair side) and the
    batter's eye beyond centre field."""
    step, top = 90 / 36, F.FENCE_H - 0.05                             # scene.fence's boxes; the padding under the line
    panels = max(1, round(F.FENCE * math.pi / 2 / PANEL))
    for k in range(36):
        a0, a1, mid = -45 + step * k, -45 + step * (k + 1), math.radians(-45 + step * (k + 0.5))
        rq = (F.FENCE - 0.004) / math.cos(math.radians(step / 2))     # on a plane 4 mm before the box's face
        p0, p1 = polar(rq, a0), polar(rq, a1)
        u0, u1 = (a0 + 45) / 90 * panels, (a1 + 45) / 90 * panels
        b.quad("mat:pad", [(*p0, 0.0), (*p1, 0.0), (*p1, top), (*p0, top)], [(u0, 1), (u1, 1), (u1, 0), (u0, 0)],
               (-math.cos(mid), -math.sin(mid), 0))
        half = (F.FENCE + FENCE_T) * math.tan(math.radians(step / 2)) + 0.012
        b.box(YELLOW, (*polar(F.FENCE + FENCE_T / 2, math.degrees(mid)), F.FENCE_H - 0.02),
              (FENCE_T / 2 + 0.006, half, 0.025), mid)
    for deg in (-40, -(EYE_DEG + 45) / 2, (EYE_DEG + 45) / 2, 40):
        i = min(panels - 1, int((deg + 45) / 90 * panels))
        distance_marker(b, f"{F.FENCE:.0f}", -45 + (i + 0.5) * 90 / panels, NUM_H * F.FENCE_H, top / 2)
    pole = F.FENCE_H + 1.0 + 0.2 * F.FENCE
    for s in (-1, 1):
        a = math.radians(45 * s)
        x, y = polar(F.FENCE + FENCE_T / 2, 45 * s)
        b.rod(YELLOW, (x, y, 0), (x, y, pole), 0.06)
        fair = np.array([s * math.sin(a), -s * math.cos(a)])         # along the fence towards centre field
        b.box(YELLOW, (x + 0.22 * fair[0], y + 0.22 * fair[1], (F.FENCE_H + pole - 0.3) / 2),
              (0.01, 0.16, (pole - 0.3 - F.FENCE_H) / 2), a)
        b.rod(YELLOW, (x, y, pole), (x, y, pole + 0.08), 0.09)
    batters_eye(b)


def distance_marker(b: Batch, text, deg, h, zc):
    """`text` in painted digits (scene/digits.png: 0-9 in a row) h high, centred zc high on the fence's padding at
    angle deg, read from home."""
    a = math.radians(deg)
    right = np.array([math.sin(a), -math.cos(a)])                     # the reader's right, facing the fence
    c = np.array(polar(F.FENCE - 0.01, deg))                         # a plane in front of the padding
    w = h * DIGIT_ASPECT
    for i, ch in enumerate(text):
        u0, k = -len(text) * w / 2 + i * w, int(ch)
        p0, p1 = c + u0 * right, c + (u0 + w) * right
        b.quad("mat:digits", [(*p0, zc - h / 2), (*p1, zc - h / 2), (*p1, zc + h / 2), (*p0, zc + h / 2)],
               [(k / 10, 1), ((k + 1) / 10, 1), ((k + 1) / 10, 0), (k / 10, 0)], (-math.cos(a), -math.sin(a), 0))



def eye_height(r: float) -> float:
    """The batter's eye's height at radius r: over a pitch's flight (APEX_Z high halfway) seen from EYE_Z at the
    plate."""
    return EYE_Z + (APEX_Z - EYE_Z) * r / (F.PITCH / 2)


def batters_eye(b: Batch):
    """A matte green-black wall right behind the centre-field fence between the bleachers (uniform: the backdrop of
    a pitch seen from the plate), a dark cornice on it, concrete pilasters at its ends, a juniper hedge at its foot
    between it and the fence, its steel frame behind."""
    r0, n = F.FENCE + FENCE_T + 0.3, 16
    h, a = eye_height(r0), EYE_DEG + EYE_GAP
    for k in range(n):
        a0, a1 = -a + 2 * a * k / n, -a + 2 * a * (k + 1) / n
        b.slab("mat:eye", [polar(r0, a0), polar(r0 + 0.3, a0), polar(r0 + 0.3, a1), polar(r0, a1)], 0.0, h)
        b.slab(SEAM, [polar(r0 - 0.06, a0), polar(r0 + 0.36, a0), polar(r0 + 0.36, a1), polar(r0 - 0.06, a1)], h,
               h + 0.14)
        b.slab(HEDGE, [polar(F.FENCE + FENCE_T + 0.02, a0), polar(r0 - 0.01, a0), polar(r0 - 0.01, a1),
                       polar(F.FENCE + FENCE_T + 0.02, a1)], 0.0, F.FENCE_H + 0.18)
    for s in (-1, 1):                                                 # the pilasters
        c = np.array(polar(r0 + 0.12, s * (a - 0.6)))
        b.box(CONCRETE, (*c, (h + 0.25) / 2), (0.32, 0.22, (h + 0.25) / 2), math.radians(s * (a - 0.6)))
    for deg in np.linspace(-a + 1, a - 1, 6):                         # the frame: posts and braces behind
        p, q = np.array(polar(r0 + 0.4, deg)), np.array(polar(r0 + 0.4 + 0.45 * h, deg))
        b.rod(STEEL, (*p, 0), (*p, h), 0.07, 6)
        b.rod(STEEL, (*q, 0), (*p, 0.85 * h), 0.05, 6)


# ------------------------------------------------------------------------------------------------ the park
def people(b: Batch, g: random.Random, line, floor):
    """Spectators seated along `line` on a row whose floor is `floor` high: a shirt, a head, some a cap, some an arm
    up."""
    for p, q in zip(line[:-1], line[1:]):
        d = q - p
        n, yaw = int(np.linalg.norm(d) / SEAT), math.atan2(d[1], d[0])
        for j in range(n):
            if g.random() < FULL:
                x, y = p + d * (j + 0.5) / n
                shirt, k = g.choice(SHIRTS), g.uniform(0.85, 1.1)     # k: a body's size
                top = floor + 0.42 + 0.52 * k                         # the shoulders
                b.box(shirt, (x, y, top - 0.26 * k), ((0.17 + 0.03 * k) * k, 0.13, 0.26 * k), yaw)
                b.box(g.choice(SKINS), (x, y, top + 0.13), (0.1, 0.1, 0.11), yaw)
                if g.random() < 0.35:
                    b.box(g.choice(CAPS), (x, y, top + 0.26), (0.11, 0.11, 0.025), yaw)
                elif g.random() < 0.85:                               # hair
                    b.box(g.choice(HAIR), (x, y, top + 0.23), (0.105, 0.105, 0.035), yaw)
                if g.random() < 0.12:                                 # an arm up
                    side = 0.24 if g.random() < 0.5 else -0.24
                    b.box(shirt, (x + side * math.cos(yaw), y + side * math.sin(yaw), top + 0.14),
                          (0.05, 0.05, 0.2), yaw)


def stands(b: Batch, g: random.Random, line, rows: int, crowd: int):
    """Stands behind the front edge `line` (a polyline, the field on its inner side): a padded wall with the LED
    ribbon on its face, `rows` rows of seats with spectators, the crowd (a textured slope) on `crowd` rows behind, a
    back wall, both ends closed. Returns the stands' depth and height."""
    edge = [WALL_T + k * TREAD for k in range(rows + crowd + 1)]       # the rows' front edges
    floor = [FLOOR0 + k * RISE for k in range(rows + crowd + 1)]
    depth, top = edge[-1], floor[-1] + 1.2
    for q in band(line, 0.0, WALL_T):
        b.slab(PAD, q, 0.0, WALL_H)
    face, z0, z1 = offsets(line, -0.003), WALL_H - RIBBON[0], WALL_H - RIBBON[1]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(face, axis=0), axis=1))]) / RIBBON[2]
    for i in range(len(line) - 1):
        n = outward(line[i], line[i + 1])
        u = s if np.dot(face[i + 1] - face[i], (n[1], -n[0])) > 0 else -s   # left to right seen from the field
        b.quad("mat:ribbon", [(*face[i], z0), (*face[i + 1], z0), (*face[i + 1], z1), (*face[i], z1)],
               [(u[i], 1), (u[i + 1], 1), (u[i + 1], 0), (u[i], 0)], (-n[0], -n[1], 0))
    for k in range(rows):
        for q in band(line, edge[k], edge[k + 1]):
            b.slab(CONCRETE, q, 0.0, floor[k])
        for q in band(line, edge[k] + 0.45, edge[k] + 0.75):
            b.slab(SEATS, q, floor[k], floor[k] + 0.42)
        people(b, g, offsets(line, edge[k] + 0.6), floor[k])
    for q in band(line, edge[rows], edge[rows] + 0.05):                 # the crowd's front riser
        b.slab(CONCRETE, q, 0.0, floor[rows])
    lo, hi = offsets(line, edge[rows]), offsets(line, depth)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(lo, axis=0), axis=1))]) / (CROWD_TILE[0] * SEAT)
    v = crowd / CROWD_TILE[1]
    for i in range(len(line) - 1):
        b.quad("mat:crowd", [(*lo[i], floor[rows]), (*lo[i + 1], floor[rows]), (*hi[i + 1], floor[-1]),
                             (*hi[i], floor[-1])], [(s[i], v), (s[i + 1], v), (s[i + 1], 0), (s[i], 0)], (0, 0, 1))
    for q in band(line, depth, depth + 0.3):
        b.slab(CONCRETE, q, 0.0, top)
    for q in band(line, depth - 0.02, depth):                       # a fascia along the back wall's top
        b.slab(SEATS, q, top - 0.55, top)
    for i, j in ((0, 1), (-1, -2)):                                   # the ends: a wall across the section
        p, e = np.asarray(line[i], float), np.subtract(line[j], line[i], dtype=float)
        n = outward(line[i], line[j])
        e = 0.3 * e / np.linalg.norm(e)
        sec = [(0, 0), (depth + 0.3, 0), (depth + 0.3, top), (0, WALL_H)]
        b.prism(CONCRETE, [(*(p + d * n), z) for d, z in sec], (*e, 0))
    return depth + 0.3, top


def seated(b: Batch, g: random.Random, sd: Side, t, d, seat_z, team):
    """A player in the team's colours seated on a bench at (t, d), facing the field: a jersey, a head, a cap."""
    p, yaw = sd.at(t, d), math.atan2(sd.u[1], sd.u[0])
    b.box(team, (*p, seat_z + 0.28), (0.18, 0.12, 0.26), yaw)
    b.box(g.choice(SKINS), (*p, seat_z + 0.65), (0.09, 0.09, 0.1), yaw)
    b.box(team, (*p, seat_z + 0.76), (0.1, 0.1, 0.03), yaw)


def dugout_centre(sd: Side):
    t0, length, dd = DUGOUT
    return sd.at(t0 + length / 2, -dd / 2)


def dugout(b: Batch, g: random.Random, sd: Side, team):
    """A dugout in front of the grandstand's side (towards the field): a dark floor and back, padded ends, a roof
    with a padded lip, a bench with players, a bat rack and helmets, a rail along its front."""
    t0, length, dd = DUGOUT
    t1 = t0 + length
    sd.flat(b, SHADE, (t0, t1), (-dd, 0.0), CUT_Z)
    sd.box(b, SHADE, (t0, t1), (-0.03, -0.005), (0.0, WALL_H))
    sd.box(b, ROOF, (t0 - 0.1, t1 + 0.1), (-dd - 0.05, 0.0), (WALL_H, WALL_H + 0.1))
    sd.box(b, PAD, (t0 - 0.12, t1 + 0.12), (-dd - 0.15, -dd + 0.05), (WALL_H - 0.12, WALL_H + 0.16))
    sd.box(b, YELLOW, (t0 - 0.12, t1 + 0.12), (-dd - 0.152, -dd - 0.13), (WALL_H + 0.1, WALL_H + 0.13))
    for t in (t0, t1):
        sd.box(b, PAD, (t - 0.06, t + 0.06), (-dd, 0.0), (0.0, WALL_H))
    sd.box(b, BENCH, (t0 + 0.2, t1 - 0.2), (-0.5, -0.15), (0.32, 0.4))
    for t in np.arange(t0 + 0.45, t1 - 0.3, 0.55):
        if g.random() < 0.7:
            seated(b, g, sd, t, -0.33, 0.4, team)
    sd.box(b, STEEL, (t1 - 0.5, t1 - 0.1), (-0.14, -0.02), (0.8, 0.83))   # the bat rack and the helmets' shelf
    for k in range(5):
        t = t1 - 0.45 + 0.07 * k
        b.rod(BAT, (*sd.at(t, -0.2), 0.0), (*sd.at(t + 0.02, -0.08), 0.78), 0.022, 6)
    for t in (t1 - 0.42, t1 - 0.28, t1 - 0.14):
        sd.box(b, team, (t - 0.05, t + 0.05), (-0.13, -0.03), (0.83, 0.9))
    sd.box(b, STEEL, (t0, t1), (-dd - 0.02, -dd + 0.02), (0.74, 0.78))
    for t in np.linspace(t0 + 0.05, t1 - 0.05, 5):
        sd.box(b, STEEL, (t - 0.02, t + 0.02), (-dd - 0.02, -dd + 0.02), (0.0, 0.78))


def bullpen(b: Batch, g: random.Random, sd: Side, team):
    """A bullpen in foul territory down the line, along the grandstand after the dugout (when it fits before the
    pole): a clay lane with a mound and a rubber at the outfield end, a plate F.PITCH from it, a bench with relievers."""
    after, wall, lane = BULLPEN
    t0 = DUGOUT[0] + DUGOUT[1] + after
    t1 = t0 + F.PITCH + 1.6
    if t1 > sd.length - 0.6:
        return
    d0, d1 = -wall - lane, -wall
    sd.flat(b, "mat:clay", (t0, t1), (d0, d1), DIRT_Z, CLAY_UV)
    mound = sd.at(t1 - 0.7, (d0 + d1) / 2)
    b.flat("mat:clay2", disc(mound, 0.6, 32), CUT_Z, CLAY_UV)
    front = mound - F.RUBBER[1] / 2 * sd.u                            # the rubber's front edge, towards the plate
    rubber(b, front, sd.u, PLATE_Z)
    plate(b, front - F.PITCH * sd.u, sd.u, PLATE_Z)
    sd.box(b, BENCH, (t0 + 0.2, t0 + 1.8), (-0.4, -0.08), (0.3, 0.38))
    for t in (t0 + 0.55, t0 + 1.35):
        seated(b, g, sd, t, -0.25, 0.38, team)


def tower(b: Batch, p, height):
    """A light tower at p: a tapered steel pole, a catwalk, a bank of lamps (scene/lamps.png) facing the field."""
    b.rod(STEEL, (*p, 0), (*p, 0.6 * height), 0.24)
    b.rod(STEEL, (*p, 0.6 * height), (*p, height), 0.16)
    yaw = math.atan2(-p[1], 0.45 * F.FENCE - p[0])
    f, r = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    b.box(STEEL, (*(p + 0.25 * f), height - 0.1), (0.4, 1.9, 0.04), yaw)            # the catwalk
    b.box(STEEL, (*(p + 0.1 * f), height + 0.65), (0.14, 1.8, 0.75), yaw)
    q = p + 0.25 * f
    lo, hi = height, height + 1.3
    b.quad("mat:lamps", [(*(q - 1.7 * r), lo), (*(q + 1.7 * r), lo), (*(q + 1.7 * r), hi), (*(q - 1.7 * r), hi)],
           [(0, 1), (1, 1), (1, 0), (0, 0)], (*f, 0))


def scoreboard(b: Batch, r, deg, z0):
    """The scoreboard over the right-field bleachers' back: a line score (scene/board.png) in a dark frame on steel
    legs, its face towards home."""
    h = 0.08 * F.FENCE + 0.2
    w = 2.6 * h
    a = math.radians(deg)
    f = np.array([math.cos(a), math.sin(a)])                         # from home to it
    right = np.array([math.sin(a), -math.cos(a)])                    # the reader's right
    c = np.array(polar(r, deg))
    for sgn in (-1, 1):
        for back in (0.15, 0.55):
            p = c + sgn * 0.38 * w * right + back * f
            b.rod(STEEL, (*p, 0), (*p, z0 + 0.05), 0.1, 6)
    b.box(SHADE, (*(c + 0.12 * f), z0 + h / 2), (0.12, w / 2 + 0.12, h / 2 + 0.12), a)
    b.box(YELLOW, (*(c - 0.005 * f), z0 + h + 0.1), (0.01, w / 2 + 0.12, 0.02), a)
    p = c - 0.012 * f
    corners = [(*(p - w / 2 * right), z0), (*(p + w / 2 * right), z0), (*(p + w / 2 * right), z0 + h),
               (*(p - w / 2 * right), z0 + h)]
    b.quad("mat:board", corners, [(0, 1), (1, 1), (1, 0), (0, 0)], (-f[0], -f[1], 0))


def park(b: Batch):
    """The grandstand (behind the backstop, along both foul lines to the poles; the dugouts and the bullpens in front
    of it), the bleachers beyond the outfield corners (outside the batter's eye), the towers, the scoreboard."""
    g = random.Random(11)
    sides = {s: Side(s) for s in (-1, 1)}
    grand = [sides[-1].end, sides[-1].corner, sides[1].corner, sides[1].end]
    depth, top = stands(b, g, grand, 4, 6)
    canopy(b, sides, depth, top)
    r0 = F.FENCE + FENCE_T + 0.3
    for s, sd in sides.items():
        arc = [polar(r0, s * a) for a in np.linspace(EYE_DEG + EYE_GAP, 45, 7)]
        bdepth, btop = stands(b, g, arc, 3, 4)
        team = TEAMS[0 if s > 0 else 1]
        dugout(b, g, sd, team)
        bullpen(b, g, sd, team)
        for frac in (0.3, 1.0):
            tower(b, sd.at(frac * sd.length, depth + 1.5), top + 4 + 0.5 * F.FENCE)
        tower(b, np.array(polar(r0 + bdepth + 1.5, s * 40)), btop + 4 + 0.5 * F.FENCE)
    scoreboard(b, r0 + bdepth + 0.25, -(EYE_DEG + EYE_GAP + 45) / 2, btop - 0.35)


def along(line, step):
    """Points about `step` apart along the polyline `line` (its ends included)."""
    out = []
    for p, q in zip(line[:-1], line[1:]):
        n = max(1, math.ceil(np.linalg.norm(np.subtract(q, p)) / step))
        out += [np.add(p, np.subtract(q, p) * k / n) for k in range(n)]
    return np.array(out + [line[-1]], float)


def canopy(b: Batch, sides, depth, top):
    """The grandstand's roof from third base round to first (ROOF_REACH of each side): a steel deck over the upper
    rows, a navy fascia at its front, columns and struts at the back; the press box on the back wall behind home
    plate (glass between concrete bands, mullions). Above the broadcast camera and behind it."""
    t = ROOF_REACH * sides[1].length
    line = [sides[-1].at(t, 0.0), sides[-1].corner, sides[1].corner, sides[1].at(t, 0.0)]
    z0, front = top + ROOF_Z, ROOF_FRONT * depth
    for q in band(line, front, depth + 0.2):
        b.slab(ROOFS, q, z0, z0 + 0.22)
    for q in band(line, front - 0.06, front):
        b.slab(SEATS, q, z0 - 0.3, z0 + 0.26)
    back, mid = offsets(line, depth + 0.1), offsets(line, 0.62 * depth)
    for k in range(len(line) - 1):
        n = max(1, round(np.linalg.norm(back[k + 1] - back[k]) / 4.5))
        for j in range(n + 1):
            p = back[k] + (back[k + 1] - back[k]) * j / n
            q = mid[k] + (mid[k + 1] - mid[k]) * j / n
            b.rod(STEEL, (*p, top), (*p, z0), 0.09, 6)
            b.rod(STEEL, (*p, z0 - 1.3), (*q, z0), 0.05, 6)
    home = [sides[-1].corner, sides[1].corner]
    d0, d1 = depth - PRESS[0], depth
    for z, h, inset, look in ((top, 0.45, 0.0, CONCRETE), (top + 0.45, 1.0, 0.06, GLASS),
                              (top + 0.45 + 1.0, PRESS[1] - 1.45, 0.0, CONCRETE)):
        for q in band(home, d0 + inset, d1):
            b.slab(look, q, z, z + h)
    u = (home[1] - home[0]) / np.linalg.norm(home[1] - home[0])
    for p in along(offsets(home, d0 + 0.03), 1.1)[1:-1]:
        b.box(CONCRETE, (*p, top + 0.95), (0.035, 0.035, 0.5), math.atan2(u[1], u[0]))


def outline(r0):
    """Under the park's stands (counter-clockwise about PARK_C): the bleachers and the batter's eye at r0 + 0.35
    from home, the grandstand 1 m in from its front, across the gaps by the foul poles."""
    sides = {s: Side(s) for s in (-1, 1)}
    grand = offsets([sides[-1].end, sides[-1].corner, sides[1].corner, sides[1].end], 1.0)
    arc = [polar(r0 + 0.35, a) for a in np.linspace(-45, 45, 31)]
    return along([*arc, *grand[::-1], arc[0]], 2.0)


def surroundings(b: Batch):
    """Outside the park (rays from PARK_C): a paved concourse from under the stands to PLAZA past the park's hull, a
    lawn out to OUT_R with two staggered rows of trees (low beyond the outfield). Farther off is the sky's (_sky): a
    renderer hides what lies past about 40 m (the skybox's cube round the camera)."""
    g = random.Random(23)
    ring = hull([v[:2] for vs, _, _ in b.parts.values() for v in vs])
    c = np.array(PARK_C)
    inner = outline(F.FENCE + FENCE_T + 0.3)
    dirs = (inner - c) / np.linalg.norm(inner - c, axis=1)[:, None]
    mid = np.array([c + (exit_range(ring, c, d) + PLAZA) * d for d in dirs])
    out = c + OUT_R * dirs
    for i in range(len(inner) - 1):
        b.flat("mat:pave", [inner[i], inner[i + 1], mid[i + 1], mid[i]], PLAZA_Z, ground_uv(PAVE_TILE))
        b.flat("mat:lawn", [mid[i], mid[i + 1], out[i + 1], out[i]], LAWN_Z, ground_uv(LAWN_TILE))
    for row, (step, reach) in enumerate(((4.0, 1.8), (5.0, 4.8))):
        for deg in np.arange(row * 2.0, 360.0, step):
            deg += g.uniform(-1, 1)
            low = abs((deg + 180) % 360 - 180) < 70
            if low and g.random() < 0.4:
                continue
            d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
            p = c + (exit_range(ring, c, d) + PLAZA + reach + g.uniform(-0.8, 0.8)) * d
            tree(b, p, g.uniform(4.0, 6.0) if low else g.uniform(6.0, 9.5), g)


def tree(b: Batch, p, h, g):
    """A tree h high at p: a trunk, a crown of three lumpy balls (matte leaves)."""
    b.rod(BARK, (*p, 0.0), (*p, 0.5 * h), 0.08 + 0.012 * h, 6)
    leaves, w = f"mat:leaf{g.randrange(len(LEAVES))}", g.uniform(0.22, 0.3) * h
    b.blob(leaves, (*p, 0.64 * h), (w, w, 0.26 * h), g)
    for _ in range(2):
        a = g.uniform(0, 2 * math.pi)
        b.blob(leaves, (p[0] + 0.5 * w * math.cos(a), p[1] + 0.5 * w * math.sin(a), g.uniform(0.55, 0.8) * h),
               (0.62 * w, 0.62 * w, 0.18 * h), g)


def check_colours(b: Batch):
    """The colour rule (module docstring): off the ground, nothing near white."""
    lit = [(look, MAX_LOW) for look in b.parts if look != CHALK and not look.startswith("mat:")]
    lit += [(a.split('rgba="')[1].split('"')[0], MAX_LOW if kind == "lit" else MAX_LOW / 2)
            for a, kind in MATERIALS.values() if "rgba" in a and kind != "ground"]
    for rgba, low in lit:
        if min(map(float, rgba.split()[:3])) > low:
            raise ValueError(f"scenery colour {rgba} is near white (a channel must be <= {low})")


@functools.lru_cache(maxsize=1)
def build() -> tuple[str, str]:
    """(<asset> body, <worldbody> body) of the park."""
    b = Batch()
    for part in (ground, chalk, fence, park, surroundings):           # surroundings: last (the park's hull)
        part(b)
    check_colours(b)
    meshes, geoms = b.xml()
    tex = "".join(f'<texture name="{n}" type="2d" file="{os.path.join(TEX, n + ".png")}"/>'
                  for n in TEXTURES if n != "sky")
    tex += (f'<texture name="sky" type="skybox" file="{os.path.join(TEX, "sky.png")}" gridsize="3 4" '
            f'gridlayout="{SKY_LAYOUT}"/>')
    mats = "".join(f'<material name="{n}" {a}/>' for n, (a, _) in MATERIALS.items())
    rep = 1 / (2 * math.sqrt(2) * STRIPE)                            # a plane's texrepeat: tiles per metre (a
                                                                      # tile: 2 passes each way, along the diagonals)
    mats += f'<material name="grass" texture="grass" texuniform="true" texrepeat="{rep:.5f} {rep:.5f}" specular="0"/>'
    return tex + mats + meshes, geoms


def assets() -> str:
    """The sky, the textures, the materials (the ground's: "grass") and the meshes, for the <asset>."""
    return build()[0]


def xml() -> str:
    """The park's geoms, for the worldbody."""
    return build()[1]


# ------------------------------------------------------------------------------------------------ textures
def _fit(draw, text, width, size):
    from PIL import ImageFont
    while True:                                                       # the largest font that fits the width
        font = ImageFont.truetype(FONT, size)
        if draw.textlength(text, font=font) < width:
            return font
        size -= 2


def _rgb(s):
    """An "r g b a" string as 8-bit RGB."""
    return tuple(int(255 * float(x)) for x in s.split()[:3])


def _noise(g, n, scale):
    """Tileable smooth noise n x n (white noise low-passed in the frequency domain), unit deviation."""
    f = np.fft.fft2(g.normal(size=(n, n)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    v = np.real(np.fft.ifft2(f * np.exp(-(k * scale) ** 2)))
    return v / v.std()


def _save(name, img):
    from PIL import Image
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(os.path.join(TEX, name + ".png"))


def _ground_textures(g):
    """grass (a tile: the mowing crosshatch, two passes each way along the diagonals: light-light, dark-dark and mixed
    diamonds), turf (2 x 2 checker squares), clay, track, pave (the concourse's slabs), lawn (outside: unmown)."""
    n = 256
    v, u = np.mgrid[0:n, 0:n] / n
    blades = 0.025 * _noise(g, n, 1.5) + 0.02 * _noise(g, n, 8)

    def passes(w):                                                    # +1 light, -1 dark, soft edges
        return np.clip((0.25 - np.abs(w % 1 - 0.5)) * 40, -1, 1)
    shade = 1 + 0.075 * passes(u + v) + 0.075 * passes(u - v) + blades
    _save("grass", np.array([0.25, 0.51, 0.23]) * shade[..., None])
    cell = np.sign(np.sin(2 * np.pi * u) * np.sin(2 * np.pi * v) + 1e-9)
    _save("turf", np.array([0.25, 0.52, 0.24]) * (1 + 0.06 * cell + blades)[..., None])
    grain = 0.05 * _noise(g, n, 1) + 0.035 * _noise(g, n, 6) + 0.03 * _noise(g, n, 40)
    specks = (g.random((n, n)) < 0.01) * -0.12
    _save("clay", np.array([0.62, 0.43, 0.3]) * (1 + grain + specks)[..., None])
    grit = 0.07 * _noise(g, n, 1) + 0.04 * _noise(g, n, 4) + (g.random((n, n)) < 0.03) * -0.15
    _save("track", np.array([0.47, 0.31, 0.23]) * (1 + grit)[..., None])
    h = np.random.default_rng(7)                                      # (g's draws stay the sky's)
    joint = ((u * 2) % 1 < 0.012) | ((v * 2) % 1 < 0.012)             # 2 x 2 slabs, PAVE_TILE / 2 each
    slab = 0.03 * np.sign(np.sin(np.pi * np.floor(2 * u) + 2.1 * np.floor(2 * v)))
    _save("pave", np.array([0.42, 0.4, 0.37]) * (1 + slab + 0.03 * _noise(h, n, 3) - 0.25 * joint)[..., None])
    _save("lawn", np.array([0.21, 0.4, 0.17]) * (1 + 0.06 * _noise(h, n, 6) + 0.04 * _noise(h, n, 1.5))[..., None])


def _horizon(az):
    """The skyline at the azimuths az (deg): (the woods' and the buildings' tops in degrees above the horizon, each
    azimuth's building tone), downtown round az 0 (beyond centre field), lower blocks all round."""
    r = random.Random(17)
    bins = np.zeros(3600)
    tone = np.ones(3600)
    for k in range(150):
        mid = r.uniform(-28, 28) if k < 45 else r.uniform(0, 360)
        w = r.uniform(0.8, 2.6) if k < 45 else r.uniform(1.0, 3.5)
        h = r.uniform(2.0, 5.5) if k < 45 else r.uniform(0.8, 2.2)
        idx = np.arange(int((mid - w / 2) * 10), int((mid + w / 2) * 10)) % 3600
        taller = bins[idx] < h
        bins[idx[taller]], tone[idx[taller]] = h, r.uniform(0.82, 1.12)
    i = (np.asarray(az) * 10).astype(int) % 3600
    t = np.radians(az)
    woods = 0.75 + 0.35 * np.sin(3 * t + 1) * np.sin(7 * t) + 0.25 * np.sin(23 * t + 2) + 0.12 * np.sin(61 * t)
    return woods, bins[i], tone[i]


def _sky(g, n=256):
    """The sky's cube map (SKY_LAYOUT): a blue gradient up from the horizon, cumulus clouds in blue-grey, on the
    horizon (_horizon) a hazy skyline behind the woods, the land below it (no white: the red channel at most
    MAX_LOW)."""
    zenith, horizon = np.array([0.24, 0.44, 0.77]), np.array([0.46, 0.63, 0.86])
    top, base = np.array([0.5, 0.67, 0.9]), np.array([0.4, 0.5, 0.66])
    lattice = g.random((4, 64, 64))

    def fbm(x, y):                                                    # value noise, 4 octaves, about [0, 1]
        out, amp, tot = 0.0, 1.0, 0.0
        for o in range(4):
            xs, ys = x * 2 ** o, y * 2 ** o
            x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
            fx, fy = xs - x0, ys - y0
            fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
            G = lattice[o]
            a, b_ = G[y0 % 64, x0 % 64], G[y0 % 64, (x0 + 1) % 64]
            c, d = G[(y0 + 1) % 64, x0 % 64], G[(y0 + 1) % 64, (x0 + 1) % 64]
            out = out + amp * ((a * (1 - fx) + b_ * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
            tot += amp
            amp *= 0.5
        return out / tot
    faces = {"R": lambda u, v: (np.ones_like(u), 2 * u - 1, 1 - 2 * v), "B": lambda u, v: (1 - 2 * u, np.ones_like(u), 1 - 2 * v),
             "L": lambda u, v: (-np.ones_like(u), 1 - 2 * u, 1 - 2 * v), "F": lambda u, v: (2 * u - 1, -np.ones_like(u), 1 - 2 * v),
             "U": lambda u, v: (2 * u - 1, 1 - 2 * v, np.ones_like(u)), "D": lambda u, v: (2 * u - 1, 2 * v - 1, -np.ones_like(u))}
    img = np.zeros((3 * n, 4 * n, 3))
    v, u = (np.mgrid[0:n, 0:n] + 0.5) / n
    for k, ch in enumerate(SKY_LAYOUT):
        if ch == ".":
            continue
        x, y, z = faces[ch](u, v)
        r = np.sqrt(x * x + y * y + z * z)
        x, y, z = x / r, y / r, z / r
        e = np.clip(z, 0, 1)
        col = horizon + (zenith - horizon) * (e ** 0.6)[..., None]
        px, py = 1.5 * x / (z + 0.12), 1.5 * y / (z + 0.12)          # the clouds' layer, seen from below
        dens = np.clip((fbm(px + 7.3, py + 1.9) - 0.53) / 0.1, 0, 1) * np.clip((z - 0.02) / 0.12, 0, 1)
        light = np.clip(0.35 + 1.4 * (fbm(2.3 * px + 3.1, 2.3 * py + 5.7) - 0.5) + 0.45 * dens, 0, 1)
        cloud = base + (top - base) * light[..., None]
        col = col + (cloud - col) * (dens ** 0.8)[..., None]
        el, az = np.degrees(np.arcsin(z)), np.degrees(np.arctan2(y, x)) % 360
        woods, city, tone = _horizon(az)
        haze = np.clip(1 - el / 6, 0, 1)[..., None]                    # hazier low down
        blocks = (np.array([0.3, 0.34, 0.4]) * tone[..., None]) * (1 - 0.35 * haze) + horizon * 0.35 * haze
        col = np.where((el < city)[..., None], blocks, col)
        col = np.where((el < woods)[..., None], np.array([0.2, 0.3, 0.27]) + 0.02 * np.sin(9 * az)[..., None], col)
        land = np.array([0.23, 0.32, 0.22]) * (1 - 0.25 * np.clip(-z * 3, 0, 1))[..., None]
        col = np.where((el < 0)[..., None], land, col)
        r0, c0 = divmod(k, 4)
        img[r0 * n:(r0 + 1) * n, c0 * n:(c0 + 1) * n] = col
    img[..., 0] = np.minimum(img[..., 0], MAX_LOW - 0.01)
    _save("sky", img)


def _crowd():
    """scene/crowd.png: CROWD_TILE seats x rows, 64 px each (a riser, seat backs, spectators: shirts of every shade,
    sizes, heads, hair or caps, some arms up; the back rows behind, drawn first)."""
    from PIL import Image, ImageDraw
    cols, rows = CROWD_TILE
    img = Image.new("RGB", (64 * cols, 64 * rows), (24, 40, 80))
    d = ImageDraw.Draw(img)
    r = random.Random(3)

    def shade(rgba, k):                                               # a colour a little lighter or darker (the rule)
        rgb = _rgb(rgba)
        return tuple(int(c * min(k, 127 / min(rgb))) for c in rgb)
    for row in range(rows):
        y = 64 * row
        d.rectangle([0, y + 56, 64 * cols - 1, y + 63], fill=(70, 70, 74))                     # the riser
        for k in range(cols):
            x = 64 * k
            d.rectangle([x + 5, y + 38, x + 59, y + 56], fill=(18, 30, 62), outline=(12, 20, 44))   # the seat
            if r.random() >= FULL:
                continue
            shirt, skin = shade(r.choice(SHIRTS), r.uniform(0.8, 1.08)), _rgb(r.choice(SKINS))
            dx, half, lift = r.randint(-5, 5), r.randint(13, 18), r.randint(-3, 4)
            cx = x + 32 + dx
            d.rounded_rectangle([cx - half, y + 26 - lift, cx + half, y + 58], 7, fill=shirt)
            if r.random() < 0.15 and row > 0:                                                     # an arm up
                ax = cx + (-half - 5 if r.random() < 0.5 else half)
                d.rectangle([ax, y + 2 - lift, ax + 5, y + 32 - lift], fill=shirt)
                d.ellipse([ax - 1, y - 3 - lift, ax + 6, y + 4 - lift], fill=skin)
            hy = y + 6 - lift
            d.ellipse([cx - 10, hy, cx + 10, hy + 22], fill=skin)
            if r.random() < 0.35:
                d.rectangle([cx - 11, hy - 1, cx + 11, hy + 6], fill=_rgb(r.choice(CAPS)))
                d.rectangle([cx - 4, hy + 5, cx + 15, hy + 8], fill=_rgb(r.choice(CAPS)))          # the bill
            elif r.random() < 0.85:                                                                # hair
                hair = _rgb(r.choice(HAIR))
                d.chord([cx - 11, hy - 1, cx + 11, hy + 16], 180, 360, fill=hair)
                if r.random() < 0.3:                                                               # long
                    d.rectangle([cx - 11, hy + 6, cx - 7, hy + 26], fill=hair)
                    d.rectangle([cx + 7, hy + 6, cx + 11, hy + 26], fill=hair)
    img.save(os.path.join(TEX, "crowd.png"))


def _ribbon():
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1024, 128), (12, 20, 45))
    d = ImageDraw.Draw(img)
    font = _fit(d, "BASEBALL", 820, 100)
    w = d.textlength("BASEBALL", font=font)
    d.text(((1024 - w) / 2, 64), "BASEBALL", font=font, fill=(250, 185, 35), anchor="lm")
    for y in (0, 120):
        d.rectangle([0, y, 1023, y + 7], fill=(30, 100, 190))
    img.save(os.path.join(TEX, "ribbon.png"))


def _board():
    """scene/board.png: BASEBALL over a line score (innings 1-9, R H E; AWAY and HOME, the game not begun) and the
    count's lamps (BALL, STRIKE, OUT; unlit)."""
    from PIL import Image, ImageDraw
    W, H = 1040, 400
    img = Image.new("RGB", (W, H), (12, 14, 18))
    d = ImageDraw.Draw(img)
    amber, label, grid, cell = (255, 176, 20), (235, 205, 50), (60, 64, 72), (24, 27, 33)
    d.rectangle([4, 4, W - 5, H - 5], outline=(90, 78, 30), width=4)
    font = _fit(d, "BASEBALL", 420, 64)
    d.text((W / 2, 46), "BASEBALL", font=font, fill=amber, anchor="mm")
    cols = [str(k) for k in range(1, 10)] + ["R", "H", "E"]
    x0, cw, y0, rh = 200, 64, 96, 62
    small, big = _fit(d, "HOME", 150, 40), _fit(d, "0", 60, 46)
    for j, c in enumerate(cols):
        x = x0 + j * cw + (20 if j >= 9 else 0)
        d.text((x + cw / 2, y0 + rh / 2), c, font=small, fill=label, anchor="mm")
        for i, score in enumerate(("0", "")):                         # the top of the 1st: nothing yet
            y = y0 + (i + 1) * rh
            d.rectangle([x + 3, y + 3, x + cw - 3, y + rh - 3], fill=cell, outline=grid, width=2)
            text = "0" if j >= 9 else (score if j == 0 else "")
            if text:
                d.text((x + cw / 2, y + rh / 2), text, font=big, fill=amber, anchor="mm")
    for i, team in enumerate(("AWAY", "HOME")):
        d.text((x0 - 20, y0 + (i + 1.5) * rh), team, font=small, fill=label, anchor="rm")
    y = y0 + 3 * rh + 30
    x = 120
    for name, k in (("BALL", 3), ("STRIKE", 2), ("OUT", 2)):
        d.text((x, y + 20), name, font=small, fill=label, anchor="lm")
        x += d.textlength(name, font=small) + 18
        for _ in range(k):
            d.ellipse([x, y + 4, x + 32, y + 36], fill=(40, 44, 50), outline=grid, width=2)
            x += 42
        x += 50
    img.save(os.path.join(TEX, "board.png"))


def _lamps():
    """scene/lamps.png: a bank of 8 x 4 lamps (warm yellow, lit) in a dark frame."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (256, 128), (28, 30, 34))
    d = ImageDraw.Draw(img)
    for i in range(4):
        for j in range(8):
            cx, cy = 16 + 32 * j, 16 + 32 * i
            for rr, col in ((13, (150, 120, 30)), (10, (230, 190, 45)), (6, (255, 225, 60))):
                d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=col)
    img.save(os.path.join(TEX, "lamps.png"))


def _pad_and_digits():
    """scene/pad.png (a fence pad: the padding's green, seams at its sides, a fold under the top line) and
    scene/digits.png (0-9 in yellow on the padding's green, cells DIGIT_ASPECT wide)."""
    from PIL import Image, ImageDraw
    pad, seam, fold = _rgb(PAD), _rgb(SEAM), tuple(int(0.8 * c) for c in _rgb(PAD))
    img = Image.new("RGB", (128, 128), pad)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 2, 127], fill=seam)
    d.rectangle([125, 0, 127, 127], fill=seam)
    d.rectangle([0, 9, 127, 11], fill=fold)
    d.rectangle([0, 122, 127, 124], fill=fold)
    img.save(os.path.join(TEX, "pad.png"))
    ch, cw = 96, round(96 * DIGIT_ASPECT)
    img = Image.new("RGB", (10 * cw, ch), pad)
    d = ImageDraw.Draw(img)
    font = _fit(d, "0", cw - 6, 104)
    for k in range(10):
        d.text((k * cw + cw / 2, ch / 2), str(k), font=font, fill=_rgb(YELLOW), anchor="mm")
    img.save(os.path.join(TEX, "digits.png"))


def write_textures() -> None:
    """Every texture of scene/ (TEXTURES), checked by the colour rule (an emissive one at half the limit)."""
    from PIL import Image
    os.makedirs(TEX, exist_ok=True)
    g = np.random.default_rng(5)
    _ground_textures(g)
    _sky(g)
    _crowd()
    _ribbon()
    _board()
    _lamps()
    _pad_and_digits()
    for name, kind in TEXTURES.items():
        a = np.asarray(Image.open(os.path.join(TEX, name + ".png")).convert("RGB"))
        if kind != "ground":
            low = MAX_LOW if kind == "lit" else MAX_LOW / 2
            assert (a.min(axis=2) <= 255 * low).all(), name


if __name__ == "__main__":
    write_textures()
