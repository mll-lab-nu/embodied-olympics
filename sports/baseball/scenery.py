"""The ballpark's looks (MJCF; nothing here collides or weighs anything: every geom is a static world geom with
contype="0" conaffinity="0", so the physics is the same bit for bit without it). Everything is placed from field.py's
constants (the bases' distance F.BASE, the fence's radius F.FENCE, the pitching distance F.PITCH, the backstop), so the
park follows the calibration: the stands, the bullpens, the towers and the scoreboard stand relative to the fence and
the foul lines; the field's own shapes (the skin's arc, the base paths, the clay circles, the coach's boxes) are a
Little League field's scaled by F.BASE (FT). The park is a championship one (as Little League's own stadium): a
grandstand with a roof and a press box, a hill beyond the outfield fence, a video scoreboard, television cameras, tall
light towers.

What is drawn:
  the ground   the grass's mowing stripes (light and dark passes from home out: the ground plane's texture), the
               infield grass's fine checker, a shade lighter, the red clay (textured: the skin, the base paths, the
               circle round home, the pitcher's circle (flat: the ground is), the cut-outs at first and third, the
               on-deck circles), the warning track in front of the fence (crushed brick);
  chalk        the foul lines to the fence, the batter's boxes, the catcher's box, the runner's lane to first, the
               coach's boxes, the on-deck circles' rings; the bases, home plate and the pitcher's plate (white, on the
               ground);
  the backstop behind its net (scene.py): posts, rails, a padded kick board and the net's dark cords;
  the fence    its padding (panels and seams), a yellow top line, the distances in metres (painted digits), the yellow
               foul poles with their screens; the batter's eye: a matte green-black wall beyond centre field, high
               enough to back a pitch's flight seen from the plate;
  the park     a grandstand behind the backstop and along both foul lines (spectators on the front rows, a crowd
               texture behind, LED ribbon boards "BASEBALL"; a steel roof over its upper rows from third base round to
               first, the press box under it behind home plate), the dugouts in front of it (bench, players, bat
               rack), a bullpen down each line (mound, rubber, plate, bench), the grass hill beyond the outfield fence
               (spectators sitting on it, some on blankets, outside the batter's eye; a path on its crest), the video
               scoreboard on the hill in right-centre (BASEBALL, a video panel, a line score: innings 1-6, R H E,
               VISITORS and HOME; ball, strike, out), television cameras (on the roof behind home and at its ends, in
               wells by the dugouts, on a platform beside the batter's eye), eight light towers with two banks each, a
               late-afternoon sky with soft clouds (scene/sky.png, a cube map);
  outside      a paved concourse round the park, a lawn with two rows of trees and a tree line at its edge; in the
               sky's cube map farmland fading into the haze, low hills, the woods and a city on the horizon.

Colour rule: the players find the white ball (0.97 0.97 0.95) by colour, and a lit face is brightened up to about
1.5x (the headlight and the key: lights(); an emissive one about 2x), so every colour off the ground keeps a
channel at most MAX_LOW (an emissive one half that): no white or pale shirts, lamps, text, clouds or sky anywhere
behind the ball's path; white only on the ground (CHALK), and the ground outside the field keeps the rule too. The
only text is "BASEBALL", digits and the scoreboard's labels (no logo, no other name). build() checks the colours,
write_textures() the textures. The many small parts are batched into one mesh per look (a CPU renderer pays per geom),
each a matte material unless SHINE. players() dresses the robots' looks (materials only) on the match's tree;
lights() are the scene's lights. Run as a script, it writes the textures into scene/.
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
# the field's shapes are a Little League field's (60 ft bases: 18.29 m) scaled to F.BASE: FT is its foot here
FT = 0.3048 * F.SCALE                             # m
SKIN_C, SKIN_R = 46 * FT, 50 * FT                 # the infield skin's arc: 50 ft about Little League's pitching plate
                                                  # (46 ft from home; F.PITCH is the batter's, D1)
PATH, SKIN_FOUL = 3 * FT, 3 * FT                  # the base paths' clay inside the lines; the skin's reach outside
CUT_R, DECK_R = 8.5 * FT, 2.5 * FT                # the cut-outs round first and third; the on-deck circles
MOUND_R, MOUND_AHEAD = 5 * FT, 1.5 * FT           # the pitcher's circle (flat: no mound) and its middle ahead of
                                                  # the rubber's front edge
HOME_R = max(10 * FT, math.hypot(F.BOX_X[1] - F.PLATE_FRONT / 2, F.BOX_OUT) + 0.3)   # the circle round home: holds
                                                  # the full-size boxes
LANE = (3 * FT, F.BASE / 2)                       # the runner's lane: its line's distance outside the first-base
                                                  # line, where it starts (OBR 5.09(a)(11): the last half to first)
COACH = (8 * FT, 15 * FT, 4 * FT)                 # the coach's boxes: from the lines, long, deep
CATCHER_HW = 0.546                                # m: the catcher's box's half width (OBR 2.01: 43 in)
WARNING, FENCE_T = 1.0, 0.15                      # m: the warning track's width; the fence's thickness (scene.py)
NET_HALF = F.NET_HALF                             # m: the backstop net's half width (scene.py)
STRIPE = F.BASE / 5                               # m: a mowing pass's width (the outfield: stripes from home out)
CHECKS = 12                                       # the infield grass's fine checker: squares along a side
CLAY_TILE = 2.0                                   # m: the clay's and the track's texture tile
PANEL = 1.2                                       # m: about a fence pad's width
NUM_H = 0.42                                      # the distance digits' height, a share of the fence's
DIGIT_ASPECT = 64 / 96                            # scene/digits.png: a digit's cell, wide / high
EYE_DEG, EYE_GAP = 14.0, 3.0                      # deg: the batter's eye's half width seen from home; to the hill's
                                                  # spectators
BERM, HILL_FULL = (14.0, 5.0, 2.5), 0.8          # m: the hill beyond the fence: its depth, its height, its crest
                                                  # path's width; the share of its places taken
CF_CAM, CF_DECK = EYE_DEG + EYE_GAP + 2.0, 2.5    # deg: the centre-field camera's platform, first-base side of the
                                                  # batter's eye; m: its deck's height over the hill
CAMERA, CREW = "0.17 0.18 0.2 1", ("0.1 0.12 0.2 1", "0.12 0.12 0.13 1")   # the cameras; their crews' shirts
TOWER_H = 0.75                                    # the light towers' height above the stands or the hill, a share of
                                                  # the fence's radius
BLANKETS = ("0.55 0.12 0.15 1", "0.15 0.3 0.55 1", "0.75 0.6 0.2 1", "0.25 0.45 0.3 1", "0.45 0.3 0.5 1")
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
POST, CORD = "0.07 0.09 0.08 1", "0.1 0.11 0.11 1"   # the backstop's posts and rails; its net's cords
GLASS, ROOFS, RIBS = "0.1 0.14 0.2 1", "0.2 0.26 0.3 1", "0.27 0.33 0.37 1"   # the press box's windows; the
                                                  # grandstand's roof, its seams
BARK = "0.28 0.2 0.13 1"                          # the trees' trunks; their leaves (materials leaf0..3)
LEAVES = ("0.12 0.28 0.11 1", "0.17 0.34 0.13 1", "0.09 0.22 0.1 1", "0.2 0.32 0.1 1")
ROOF_REACH, ROOF_FRONT, ROOF_Z = 0.45, 0.42, 2.2  # the roof: along each side (a share of it); its front edge (a share
                                                  # of the stands' depth); its underside above the back wall's top
PRESS = (1.3, 1.75)                               # m: the press box's depth, height on the back wall behind home
PARK_C = (5.0, 0.0)                               # the outside's centre (rays from it: the concourse, the lawn)
PLAZA, LAWN, PLAZA_Z, LAWN_Z = 4.0, 14.0, 0.02, 0.04   # m: the concourse's width past the park's hull; the lawn's
                                                  # beyond it; their heights (above the ground: no z-fighting)
PAVE_TILE, LAWN_TILE = 3.0, 6.0                   # m: the concourse's and the lawn's texture tiles
TEAMS = ("0.12 0.2 0.45 1", "0.55 0.1 0.12 1")    # the dugouts' and bullpens' players: third base's, first base's
SHIRTS = ("0.12 0.2 0.45 1", "0.75 0.15 0.15 1", "0.2 0.35 0.75 1", "0.2 0.5 0.28 1", "0.9 0.45 0.1 1",
          "0.45 0.45 0.48 1", "0.1 0.1 0.12 1", "0.85 0.68 0.15 1", "0.45 0.12 0.2 1", "0.15 0.45 0.5 1",
          "0.6 0.08 0.1 1", "0.08 0.12 0.3 1", "0.4 0.24 0.5 1", "0.8 0.38 0.5 1", "0.5 0.35 0.2 1",
          "0.3 0.3 0.32 1", "0.5 0.55 0.3 1", "0.25 0.45 0.65 1", "0.85 0.72 0.3 1", "0.6 0.08 0.1 1")
SKINS = ("0.85 0.64 0.5 1", "0.62 0.45 0.33 1", "0.4 0.28 0.2 1", "0.75 0.55 0.42 1")
HAIR = ("0.07 0.05 0.04 1", "0.22 0.13 0.07 1", "0.42 0.28 0.14 1", "0.32 0.31 0.3 1")
CAPS = ("0.12 0.2 0.45 1", "0.75 0.15 0.15 1")
MATTE = (0.1, 0.15)                               # a plain look's specular and shininess (paint, cloth, concrete)
SHINE = {STEEL: (0.45, 0.6), GLASS: (0.5, 0.8), YELLOW: (0.25, 0.4)}   # the shinier ones
# the players' looks (players()): the G1's materials by name, the kit's materials (an rgba on the geom wins)
G1_LOOKS = {"g1_m_metal": {"rgba": "0.36 0.38 0.41 1", "specular": "0.3", "shininess": "0.6"},
            "g1_m_black": {"rgba": "0.12 0.12 0.13 1", "specular": "0.25", "shininess": "0.5"}}
KIT = {"kit_cloth": 'specular="0.08" shininess="0.1"', "kit_leather": 'specular="0.15" shininess="0.35"',
       "kit_wood": 'specular="0.25" shininess="0.6"'}
GRIP = "0.08 0.08 0.09 1"                         # the bat handle's tape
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
    "berm": ('texture="grass" specular="0"', "ground"),
    "lawn": ('texture="lawn" specular="0"', "ground"),
    **{f"leaf{k}": (f'rgba="{c}" specular="0.05" shininess="0.1"', "lit") for k, c in enumerate(LEAVES)},
}
TEXTURES = {"grass": "ground", "turf": "ground", "clay": "ground", "track": "ground", "pave": "ground",
            "lawn": "ground", "pad": "lit", "digits": "lit", "crowd": "lit", "ribbon": "emissive", "board": "emissive",
            "lamps": "emissive", "sky": "lit"}
SKY_LAYOUT = ".U..LFRB.D.."                       # scene/sky.png: the cube's faces in a 4 x 3 cross
SKY_N, SKY_EYE = 512, 30.0                        # px: a face of the sky's cube; m: the eye's height its land is
                                                  # drawn for (the stands' and the towers' views)
FIELD = (150.0, 95.0)                             # m: a field of the land beyond the park
SUN = (150.0, 30.0)                               # deg: the sun's azimuth (behind third base) and elevation: the sky's
                                                  # glow and the key light's azimuth (lights())
KEY_EL, KEY = 72.0, ("0.74 0.68 0.61", "0.25 0.23 0.2")   # deg: the key light's elevation (high: it lights the ball's
                                                  # top for both fixed cameras); its diffuse (warm) and specular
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

    def blob(self, look, centre, radii, g: random.Random, jitter=0.15, fine=True):
        """A lumpy ball (a tree's crown): a sphere's mesh (fine: 80 faces, else the icosahedron's 20) scaled by radii,
        each corner moved in or out by up to `jitter`."""
        vs, fs = (BALL_V, BALL_F) if fine else (ICO_V, ICO_F)
        k = 1 + np.array([g.uniform(-jitter, jitter) for _ in vs])
        self.add(look, vs * np.asarray(radii, float) * k[:, None] + np.asarray(centre, float), fs)

    def xml(self) -> tuple[str, str]:
        """(<asset> meshes and the plain looks' materials (matte unless SHINE), <worldbody> geoms)."""
        assets, geoms = [], []
        for k, (look, (vs, fs, ts)) in enumerate(sorted(self.parts.items())):
            assert not ts or len(ts) == len(vs), f"{look}: texture coordinates for some parts only"
            tex = f' texcoord="{" ".join(f"{x:.4f}" for t in ts for x in t)}"' if ts else ""
            vert = " ".join(f"{x:.4f}" for v in vs for x in v)
            assets.append(f'<mesh name="park{k}" inertia="shell" vertex="{vert}"{tex} '
                          f'face="{" ".join(str(i) for f in fs for i in f)}"/>')
            mat = look[4:] if look.startswith("mat:") else f"park{k}"
            if not look.startswith("mat:"):
                spec, shine = SHINE.get(look, MATTE)
                assets.append(f'<material name="{mat}" rgba="{look}" specular="{spec}" shininess="{shine}"/>')
            geoms.append(f'<geom type="mesh" mesh="park{k}" material="{mat}" {VIS}/>')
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
    """The skin (the arc about Little League's pitching plate, a little past the foul lines, short of the warning
    track), the infield grass inside the base paths (a checker along the paths), the clay circles (home, the pitcher's,
    the cut-outs at first and third) and the on-deck circles, the warning track along the fence."""
    skin = disc((SKIN_C, 0.0), SKIN_R, 96)
    for s in (-1, 1):
        skin = clip(skin, -1.0, s * 1.0, SKIN_FOUL)                  # s y - x <= SKIN_FOUL
    for deg in range(-45, 46, 5):                                     # never past the warning track
        skin = clip(skin, math.cos(math.radians(deg)), math.sin(math.radians(deg)), F.FENCE - WARNING)
    b.flat("mat:clay", skin, DIRT_Z, CLAY_UV)
    r, h = F.BASE / math.sqrt(2), (F.BASE / 2 - PATH) * math.sqrt(2)
    b.flat("mat:turf", [(r - h, 0), (r, -h), (r + h, 0), (r, h)], GRASS_Z,
           ground_uv(2 * (F.BASE - 2 * PATH) / CHECKS, 45.0, (r - h, 0.0)))   # a texture tile: 2 x 2 squares
    for c, rad in (((F.PLATE_FRONT / 2, 0.0), HOME_R), ((F.PITCH - MOUND_AHEAD, 0.0), MOUND_R), (F.base_xy(1), CUT_R),
                   (F.base_xy(3), CUT_R)):
        b.flat("mat:clay2", disc(c, rad, 64), CUT_Z, CLAY_UV)
    for s in (-1, 1):                                                 # between home and the dugouts
        b.flat("mat:clay2", disc(deck_centre(Side(s)), DECK_R, 32), CUT_Z, CLAY_UV)
    for k in range(36):
        a0, a1 = -45 + 2.5 * k, -45 + 2.5 * (k + 1)
        b.flat("mat:track", [polar(F.FENCE - WARNING, a0), polar(F.FENCE, a0), polar(F.FENCE, a1),
                             polar(F.FENCE - WARNING, a1)], DIRT_Z, CLAY_UV)


def ring(b: Batch, look, c, r, w, z, n=32):
    """A flat ring at height z: radius r outside, w wide."""
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        b.flat(look, [(c[0] + rr * math.cos(a), c[1] + rr * math.sin(a)) for rr, a in
                      ((r - w, a0), (r, a0), (r, a1), (r - w, a1))], z)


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
    """The foul lines (from the batter's boxes to the fence), both batter's boxes, the catcher's box, the runner's lane
    to first, the coach's boxes, the on-deck circles' rings; the bags, home plate and the pitcher's plate."""
    w, x0, x1 = F.LINE_W, F.BOX_X[0], F.BOX_X[1]
    lines = [((x1, s * x1), polar(F.FENCE, s * 45)) for s in (-1, 1)]
    for s in (-1, 1):
        y0, y1 = s * F.BOX_IN, s * F.BOX_OUT
        lines += [((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))]
    xc = max(x0 - 2.44, F.BACKSTOP + 0.3)                              # the catcher's box (8 ft), short of the net
    lines += [((x0, CATCHER_HW), (xc, CATCHER_HW)), ((x0, -CATCHER_HW), (xc, -CATCHER_HW)),
              ((xc, -CATCHER_HW), (xc, CATCHER_HW))]

    def foul(s, t, d):                                                # t along the line on side s, d outside it
        return np.array(polar(t, 45 * s)) + d * np.array([-1.0, s * 1.0]) / math.sqrt(2)
    lane, start = LANE
    lines += [(foul(-1, start, 0.0), foul(-1, start, lane)), (foul(-1, start, lane), foul(-1, F.BASE, lane))]
    near, length, deep = COACH
    for s in (-1, 1):                                                 # open towards the field
        ta, tb = 0.85 * F.BASE - length / 2, 0.85 * F.BASE + length / 2
        lines += [(foul(s, ta, near + deep), foul(s, tb, near + deep)), (foul(s, ta, near), foul(s, ta, near + deep)),
                  (foul(s, tb, near), foul(s, tb, near + deep))]
    for a, c in lines:
        b.flat(CHALK, strip(np.array(a), np.array(c), w), CHALK_Z)
    for s in (-1, 1):
        ring(b, CHALK, deck_centre(Side(s)), DECK_R, w, CHALK_Z)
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


def backstop(b: Batch):
    """Behind the backstop net (scene.py: seen through it, never in front of it): its posts, the top and middle rails,
    a padded kick board along its foot and the net's mesh (dark cords)."""
    x, h, hw = F.BACKSTOP - 0.05, F.BACKSTOP_H, NET_HALF
    for y in np.linspace(-hw, hw, 5):
        b.rod(POST, (x - 0.04, y, 0.0), (x - 0.04, y, h + 0.05), 0.045, 8)
    for z in (h, 0.55 * h):
        b.rod(POST, (x - 0.04, -hw, z), (x - 0.04, hw, z), 0.025, 8)
    b.box(PAD, (x - 0.12, 0.0, 0.25), (0.05, hw, 0.25))
    for y in np.arange(-hw, hw + 1e-6, 0.12):                         # the cords: a 12 cm mesh
        b.quad(CORD, [(x, y - 0.006, 0.0), (x, y + 0.006, 0.0), (x, y + 0.006, h), (x, y - 0.006, h)],
               None, (1, 0, 0))
    for z in np.arange(0.12, h, 0.12):
        b.quad(CORD, [(x, -hw, z - 0.006), (x, hw, z - 0.006), (x, hw, z + 0.006), (x, -hw, z + 0.006)],
               None, (1, 0, 0))


# ------------------------------------------------------------------------------------------------ the park
def people(b: Batch, g: random.Random, line, floor):
    """Spectators seated along `line` on a row whose floor is `floor` high: a shirt, a head, some a cap, some an arm
    up."""
    for p, q in zip(line[:-1], line[1:]):
        d = q - p
        n, yaw = int(np.linalg.norm(d) / SEAT), math.atan2(d[1], d[0])
        for j in range(n):
            if g.random() < FULL:
                person(b, g, p + d * (j + 0.5) / n, floor + 0.42, yaw)


def person(b: Batch, g: random.Random, xy, seat, yaw, shirt=None):
    """A seated spectator at xy on a seat `seat` high facing yaw + 90 deg: a shirt, a head, some a cap, some an arm
    up."""
    x, y = xy
    shirt, k = shirt or g.choice(SHIRTS), g.uniform(0.85, 1.1)        # k: a body's size
    top = seat + 0.52 * k                                             # the shoulders
    b.box(shirt, (x, y, top - 0.26 * k), ((0.17 + 0.03 * k) * k, 0.13, 0.26 * k), yaw)
    b.box(g.choice(SKINS), (x, y, top + 0.13), (0.1, 0.1, 0.11), yaw)
    if g.random() < 0.35:
        b.box(g.choice(CAPS), (x, y, top + 0.26), (0.11, 0.11, 0.025), yaw)
    elif g.random() < 0.85:                                           # hair
        b.box(g.choice(HAIR), (x, y, top + 0.23), (0.105, 0.105, 0.035), yaw)
    if g.random() < 0.12:                                             # an arm up
        side = 0.24 if g.random() < 0.5 else -0.24
        b.box(shirt, (x + side * math.cos(yaw), y + side * math.sin(yaw), top + 0.14), (0.05, 0.05, 0.2), yaw)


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


def deck_centre(sd: Side):
    """The on-deck circle on side sd: on the way from home to the dugout, clear of the circle round home."""
    p = dugout_centre(sd)
    return p * max(0.55, (HOME_R + DECK_R + 0.3) / np.linalg.norm(p))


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
    """A light tower at p (a championship field's: tall, two banks): a tapered steel pole, a catwalk under each bank of
    lamps (scene/lamps.png), the banks' frames, all facing the field."""
    b.rod(STEEL, (*p, 0), (*p, 0.6 * height), 0.28)
    b.rod(STEEL, (*p, 0.6 * height), (*p, height + 2.6), 0.18)
    yaw = math.atan2(-p[1], 0.45 * F.FENCE - p[0])
    f, r = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    q = p + 0.25 * f
    for lo in (height, height + 1.45):
        b.box(STEEL, (*(p + 0.25 * f), lo - 0.1), (0.4, 2.5, 0.04), yaw)            # the catwalk
        b.box(STEEL, (*(p + 0.1 * f), lo + 0.65), (0.14, 2.4, 0.75), yaw)
        b.quad("mat:lamps", [(*(q - 2.3 * r), lo), (*(q + 2.3 * r), lo), (*(q + 2.3 * r), lo + 1.3),
                             (*(q - 2.3 * r), lo + 1.3)], [(0, 1), (1, 1), (1, 0), (0, 0)], (*f, 0))


def scoreboard(b: Batch, r, deg, z0):
    """The video scoreboard on the hill's crest in right-centre (scene/board.png: BASEBALL, the video panel, the line
    score, the count) in a dark frame on steel legs, its face towards home."""
    h = 0.2 * F.FENCE + 0.5
    w = 2.0 * h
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
    of it), the hill beyond the outfield fence, eight light towers, the video scoreboard on the hill in right-centre,
    the television cameras."""
    g = random.Random(11)
    sides = {s: Side(s) for s in (-1, 1)}
    grand = [sides[-1].end, sides[-1].corner, sides[1].corner, sides[1].end]
    depth, top = stands(b, g, grand, 4, 6)
    canopy(b, sides, depth, top)
    r1 = berm(b, g)
    for s, sd in sides.items():
        team = TEAMS[0 if s > 0 else 1]
        dugout(b, g, sd, team)
        bullpen(b, g, sd, team)
        for frac in (0.3, 1.0):
            tower(b, sd.at(frac * sd.length, depth + 1.5), top + TOWER_H * F.FENCE)
        for deg in (EYE_DEG + EYE_GAP + 4, 38):
            tower(b, np.array(polar(r1 + 1.5, s * deg)), BERM[1] + TOWER_H * F.FENCE)
    scoreboard(b, r1 + 1.0, -(EYE_DEG + EYE_GAP + 45) / 2, BERM[1] + 1.2)
    cameras(b, g, sides, depth, top, r1)


def cameras(b: Batch, g: random.Random, sides, depth, top, r1):
    """The television cameras with their operators: two on a platform on the roof behind home, one at each end of
    the roof (first and third), one in a well by each dugout, one on a platform on the hill beside the batter's
    eye."""
    deck = top + ROOF_Z + 0.22
    home = offsets([sides[-1].corner, sides[1].corner], ROOF_FRONT * depth + 0.9)
    mid = (home[0] + home[1]) / 2
    b.box(STEEL, (*mid, deck + 0.05), (0.9, 2.2, 0.05))
    b.rod(YELLOW, (mid[0] + 0.85, mid[1] - 2.2, deck + 1.0), (mid[0] + 0.85, mid[1] + 2.2, deck + 1.0), 0.025, 6)
    for dy in (-1.1, 1.1):
        tv_camera(b, g, mid + (0.2, dy), deck + 0.1, math.atan2(-mid[1] - dy, 0.4 * F.BASE - mid[0]))
    for s, sd in sides.items():
        p = sd.at(ROOF_REACH * sd.length - 1.3, ROOF_FRONT * depth + 0.9)
        b.box(STEEL, (*p, deck + 0.05), (0.8, 0.8, 0.05))
        tv_camera(b, g, p, deck + 0.1, math.atan2(-p[1], 0.3 * F.BASE - p[0]))
        w = sd.at(DUGOUT[0] - 0.75, -0.75)                            # the camera well
        sd.flat(b, SHADE, (DUGOUT[0] - 1.35, DUGOUT[0] - 0.15), (-1.35, -0.15), CUT_Z + 0.002)
        tv_camera(b, g, w, 0.0, math.atan2(-w[1], F.PITCH - w[0]))
    r = F.FENCE + FENCE_T + 3.2
    c = np.array(polar(r, -CF_CAM))
    z = float(berm_z(r)) + LAWN_Z
    yaw = math.atan2(-c[1], -c[0])
    for dx, dy in ((-0.7, -0.7), (0.7, -0.7), (0.7, 0.7), (-0.7, 0.7)):
        b.rod(STEEL, (c[0] + dx, c[1] + dy, z - 0.3), (c[0] + dx, c[1] + dy, z + CF_DECK), 0.05, 6)
    b.box(STEEL, (*c, z + CF_DECK + 0.04), (0.85, 0.85, 0.04), yaw)
    tv_camera(b, g, c, z + CF_DECK + 0.08, yaw)


def tv_camera(b: Batch, g: random.Random, p, z, yaw):
    """A television camera on a tripod at p (its feet z high) facing yaw, its operator standing behind it."""
    f, r = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    p = np.asarray(p, float)
    head = z + 1.3
    for k in range(3):                                                # the tripod
        a = yaw + 2 * math.pi * k / 3 + math.pi / 3
        b.rod(STEEL, (*(p + 0.36 * np.array([math.cos(a), math.sin(a)])), z), (*p, head - 0.14), 0.016, 4)
    b.box(CAMERA, (*p, head), (0.27, 0.12, 0.15), yaw)                # the body, the lens, the viewfinder
    b.rod(CAMERA, (*(p + 0.25 * f), head + 0.02), (*(p + 0.62 * f), head + 0.02), 0.075, 8)
    b.box(SHADE, (*(p - 0.05 * f + 0.17 * r), head + 0.1), (0.08, 0.05, 0.06), yaw)
    q = p - 0.55 * f                                                  # the operator
    b.box(SHADE, (*q, z + 0.42), (0.1, 0.15, 0.42), yaw)
    b.box(g.choice(CREW), (*q, z + 1.1), (0.12, 0.2, 0.3), yaw)
    b.box(g.choice(SKINS), (*q, z + 1.53), (0.1, 0.1, 0.11), yaw)
    b.box(SHADE, (*(q + 0.05 * f), z + 1.66), (0.12, 0.11, 0.03), yaw)  # a headset's band, a cap


def berm_z(r):
    """The hill's height at radius r from home (the slope from just behind the batter's eye to its crest path)."""
    r0, r1 = F.FENCE + FENCE_T + 0.65, F.FENCE + FENCE_T + 0.3 + BERM[0]
    return BERM[1] * np.clip((r - r0) / (r1 - BERM[2] - r0), 0, 1) ** 1.15


def berm(b: Batch, g: random.Random):
    """The hill beyond the outfield fence from foul pole to foul pole (Little League's home: a grass slope behind the
    fence): its mown grass, a path along its crest, a retaining wall behind, spectators sitting on it outside the
    batter's eye (some on blankets). Returns its back's radius."""
    r0, r1 = F.FENCE + FENCE_T + 0.35, F.FENCE + FENCE_T + 0.3 + BERM[0]
    rs = np.concatenate([np.linspace(r0, r1 - BERM[2], 7), [r1]])
    angles = np.linspace(-45, 45, 37)
    for a0, a1 in zip(angles[:-1], angles[1:]):
        for ra, rb in zip(rs[:-1], rs[1:]):
            look = "mat:pave" if ra >= r1 - BERM[2] - 1e-6 else "mat:berm"
            za, zb = float(berm_z(ra)) + LAWN_Z, float(berm_z(rb)) + LAWN_Z
            pts = [(*polar(ra, a0), za), (*polar(ra, a1), za), (*polar(rb, a1), zb), (*polar(rb, a0), zb)]
            b.quad(look, pts, [ground_uv(PAVE_TILE if look == "mat:pave" else LAWN_TILE)(x, y) for x, y, _ in pts],
                   (0, 0, 1))
        b.slab(CONCRETE, [polar(r1, a0), polar(r1 + 0.3, a0), polar(r1 + 0.3, a1), polar(r1, a1)], 0.0,
               BERM[1] + LAWN_Z + 0.9)                                # the wall behind, its parapet
    for s in (-1, 1):                                                 # the ends by the foul poles
        e = np.array(polar(1.0, s * 45))
        prof = [(*(e * r), z) for r, z in ((r0, 0.0), (r1 + 0.3, 0.0), (r1 + 0.3, BERM[1] + 0.95),
                                           (r1 - BERM[2], BERM[1] + 0.05))]
        n = np.array([-e[1], e[0]]) * s * 0.3
        b.prism(CONCRETE, prof, (*n, 0.0))
    for deg in np.arange(-45 + 1.2, 45 - 1.0, 1.9):                  # the spectators, outside the batter's eye
        if abs(deg) < EYE_DEG + EYE_GAP + 1 or abs(deg + CF_CAM) < 2.2:   # the batter's eye; the camera platform
            continue
        for r in np.arange(r0 + 1.4, r1 - BERM[2] - 0.4, 1.05):
            if g.random() > HILL_FULL:
                continue
            a = deg + g.uniform(-0.6, 0.6)
            x, y = polar(r + g.uniform(-0.3, 0.3), a)
            yaw = math.atan2(-y, -x) - math.pi / 2                    # facing home
            z = float(berm_z(math.hypot(x, y))) + LAWN_Z
            if g.random() < 0.3:                                      # a blanket
                c, sn = math.cos(yaw), math.sin(yaw)
                corners = [(x + c * u - sn * v, y + sn * u + c * v) for u, v in ((-0.7, -0.5), (0.7, -0.5),
                                                                              (0.7, 0.45), (-0.7, 0.45))]
                b.quad(g.choice(BLANKETS), [(cx, cy, float(berm_z(math.hypot(cx, cy))) + LAWN_Z + 0.015)
                                            for cx, cy in corners], None, (0, 0, 1))
            person(b, g, (x, y), z + 0.12, yaw)
    return r1 + 0.3


def along(line, step):
    """Points about `step` apart along the polyline `line` (its ends included)."""
    out = []
    for p, q in zip(line[:-1], line[1:]):
        n = max(1, math.ceil(np.linalg.norm(np.subtract(q, p)) / step))
        out += [np.add(p, np.subtract(q, p) * k / n) for k in range(n)]
    return np.array(out + [line[-1]], float)


def canopy(b: Batch, sides, depth, top):
    """The grandstand's roof from third base round to first (ROOF_REACH of each side): a steel deck with standing
    seams over the upper rows, a navy fascia at its front, columns and struts at the back; the press box on the back
    wall behind home plate (glass between concrete bands, mullions). Above the broadcast camera and behind it."""
    t = ROOF_REACH * sides[1].length
    line = [sides[-1].at(t, 0.0), sides[-1].corner, sides[1].corner, sides[1].at(t, 0.0)]
    z0, front = top + ROOF_Z, ROOF_FRONT * depth
    for q in band(line, front, depth + 0.2):
        b.slab(ROOFS, q, z0, z0 + 0.22)
        n = max(1, round(np.linalg.norm(q[1] - q[0]) / 0.9))
        for j in range(1, n):                                         # the standing seams, front to back
            b.slab(RIBS, strip(q[0] + (q[1] - q[0]) * j / n, q[3] + (q[2] - q[3]) * j / n, 0.05), z0 + 0.22,
                   z0 + 0.25)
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
    """Under the park's stands (counter-clockwise about PARK_C): the hill and the batter's eye at r0 + 0.35 from home,
    the grandstand 1 m in from its front, across the gaps by the foul poles."""
    sides = {s: Side(s) for s in (-1, 1)}
    grand = offsets([sides[-1].end, sides[-1].corner, sides[1].corner, sides[1].end], 1.0)
    arc = [polar(r0 + 0.35, a) for a in np.linspace(-45, 45, 31)]
    return along([*arc, *grand[::-1], arc[0]], 2.0)


def surroundings(b: Batch):
    """Outside the park (rays from PARK_C): a paved concourse from under the stands to PLAZA past the park's hull, a
    lawn LAWN wide beyond it with two staggered rows of trees near the concourse (low beyond the outfield) and a
    tree line of plainer trees along its outer edge. Farther off is the sky's (_sky: the land, the hills)."""
    g = random.Random(23)
    ring = hull([v[:2] for vs, _, _ in b.parts.values() for v in vs])
    c = np.array(PARK_C)
    inner = outline(F.FENCE + FENCE_T + 0.3)
    dirs = (inner - c) / np.linalg.norm(inner - c, axis=1)[:, None]
    mid = np.array([c + (exit_range(ring, c, d) + PLAZA) * d for d in dirs])
    out = mid + LAWN * dirs
    for i in range(len(inner) - 1):
        b.flat("mat:pave", [inner[i], inner[i + 1], mid[i + 1], mid[i]], PLAZA_Z, ground_uv(PAVE_TILE))
        b.flat("mat:lawn", [mid[i], mid[i + 1], out[i + 1], out[i]], LAWN_Z, ground_uv(LAWN_TILE))
    for row, (step, reach) in enumerate(((4.0, 1.8), (5.0, 4.8), (2.6, LAWN - 3.0), (2.2, LAWN - 1.2))):
        for deg in np.arange(row * 2.0, 360.0, step):
            deg += g.uniform(-1, 1)
            low = abs((deg + 180) % 360 - 180) < 70
            if low and row < 2 and g.random() < 0.4:
                continue
            d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
            p = c + (exit_range(ring, c, d) + PLAZA + reach + g.uniform(-0.8, 0.8)) * d
            tree(b, p, g.uniform(4.0, 6.0) if low else g.uniform(6.0, 9.5), g, fine=row < 2)


def tree(b: Batch, p, h, g, fine=True):
    """A tree h high at p: a trunk, a crown of three lumpy balls (matte leaves; fine: the rounder mesh)."""
    b.rod(BARK, (*p, 0.0), (*p, 0.5 * h), 0.08 + 0.012 * h, 6 if fine else 4)
    leaves, w = f"mat:leaf{g.randrange(len(LEAVES))}", g.uniform(0.22, 0.3) * h
    b.blob(leaves, (*p, 0.64 * h), (w, w, 0.26 * h), g, fine=fine)
    for _ in range(2):
        a = g.uniform(0, 2 * math.pi)
        b.blob(leaves, (p[0] + 0.5 * w * math.cos(a), p[1] + 0.5 * w * math.sin(a), g.uniform(0.55, 0.8) * h),
               (0.62 * w, 0.62 * w, 0.18 * h), g, fine=fine)


def check_colours(b: Batch):
    """The colour rule (module docstring): off the ground, nothing near white."""
    lit = [(look, MAX_LOW) for look in b.parts if look != CHALK and not look.startswith("mat:")]
    lit += [(a.split('rgba="')[1].split('"')[0], MAX_LOW if kind == "lit" else MAX_LOW / 2)
            for a, kind in MATERIALS.values() if "rgba" in a and kind != "ground"]
    for rgba, low in lit:
        if min(map(float, rgba.split()[:3])) > low:
            raise ValueError(f"scenery colour {rgba} is near white (a channel must be <= {low})")


PARTS = ("ground", "chalk", "fence", "backstop", "park", "surroundings")


@functools.lru_cache(maxsize=4)
def build(parts: tuple | None = None) -> tuple[str, str]:
    """(<asset> body, <worldbody> body) of the park; with parts only those of its parts (PARTS: their function names)."""
    b = Batch()
    for part in (ground, chalk, fence, backstop, park, surroundings):   # surroundings: last (the park's hull)
        if parts is None or part.__name__ in parts:
            part(b)
    check_colours(b)
    meshes, geoms = b.xml()
    tex = "".join(f'<texture name="{n}" type="2d" file="{os.path.join(TEX, n + ".png")}"/>'
                  for n in TEXTURES if n != "sky")
    tex += (f'<texture name="sky" type="skybox" file="{os.path.join(TEX, "sky.png")}" gridsize="3 4" '
            f'gridlayout="{SKY_LAYOUT}"/>')
    mats = "".join(f'<material name="{n}" {a}/>' for n, (a, _) in MATERIALS.items())
    rep = 1 / (2 * STRIPE)                                            # a plane's texrepeat: tiles per metre (a
                                                                      # tile: a light and a dark pass)
    mats += f'<material name="grass" texture="grass" texuniform="true" texrepeat="{rep:.5f} {rep:.5f}" specular="0"/>'
    return tex + mats + meshes, geoms


def assets(parts: tuple | None = None) -> str:
    """The sky, the textures, the materials (the ground's: "grass"; the players' looks: KIT) and the meshes, for the
    <asset> (parts: build)."""
    return build(parts)[0] + "".join(f'<material name="{n}" {a}/>' for n, a in KIT.items())


def xml(parts: tuple | None = None) -> str:
    """The park's geoms, for the worldbody (parts: build)."""
    return build(parts)[1]


@functools.lru_cache(maxsize=None)
def mean_colour(texture: str) -> tuple:
    """The mean colour (0-1) of scene/<texture>.png."""
    from PIL import Image
    with Image.open(os.path.join(TEX, texture + ".png")) as im:
        return tuple(float(c) / 255 for c in np.asarray(im.convert("RGB"), float).reshape(-1, 3).mean(0))


def flat(xml: str) -> str:
    """The players' images' flat looks ([observation.camera_lod] flat, scene.players_xml; drawing only): every textured
    material in its texture's mean colour (times its own rgba), no textures, no sky box (the background: MuJoCo's
    clear colour), no painted digits (scene/digits.png's quads on the fence: their mean would be a blot); the shapes,
    the colours of the untextured looks and the lights as they are. A CPU renderer pays for each textured pixel."""
    import re

    def material(mt):
        a = mt.group(0)
        tex = re.search(r' texture="([^"]+)"', a)
        if not tex:
            return a
        rgba = re.search(r' rgba="([^"]+)"', a)
        own = [float(x) for x in rgba.group(1).split()] if rgba else [1.0, 1.0, 1.0, 1.0]
        c = [m * o for m, o in zip(mean_colour(tex.group(1)), own)] + [own[3]]
        a = re.sub(r' (texture|texrepeat|texuniform|rgba)="[^"]*"', "", a)
        return a.replace("<material ", f'<material rgba="{" ".join(f"{x:.4f}" for x in c)}" ', 1)
    xml = re.sub(r"<material [^>]*/>", material, xml)
    xml = re.sub(r"<texture [^>]*/>", "", xml)
    return re.sub(r'<geom [^>]*material="digits"[^>]*/>', "", xml)


def lights() -> str:
    """The scene's light (scene.py's worldbody, with or without the looks): one warm key from the sun's side, high (a
    second light costs a CPU renderer about 10 %, shadows about 4x); the headlight (scene.py) is the fill, and with it
    the key keeps the ball as white as before in both fixed cameras (the camera reference's BRIGHT)."""
    a, e = math.radians(SUN[0]), math.radians(KEY_EL)
    travel = " ".join(f"{-c:.4f}" for c in (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
    return (f'<light directional="true" pos="0 0 30" dir="{travel}" diffuse="{KEY[0]}" specular="{KEY[1]}" '
            'castshadow="false"/>')


# ------------------------------------------------------------------------------------------------ the players
def players(root) -> None:
    """The players' looks on the match's MJCF tree (robots.py's colours kept; visual attributes only): the G1's own
    materials (G1_LOOKS: satin graphite for its light grey parts, no near-white on a robot), the jerseys as cloth,
    the gloves' leather, the bat's lacquered wood and its handle's grip tape (GRIP)."""
    for mt in root.iter("material"):
        for suffix, attrs in G1_LOOKS.items():
            if (mt.get("name") or "").endswith(suffix):
                mt.attrib.update(attrs)
    for body in root.iter("body"):
        name = body.get("name") or ""
        for g in body.findall("geom"):
            if name.endswith("glove") and not g.get("name"):
                g.set("material", "kit_leather")
            elif (g.get("name") or "").endswith(("bat_taper", "bat_barrel")):
                g.set("material", "kit_wood")
            elif (g.get("name") or "").endswith("bat_handle"):
                g.set("material", "kit_wood")
                g.set("rgba", GRIP)
            elif (g.get("class") or "").endswith("g1_visual") and g.get("rgba") and not g.get("material"):
                g.set("material", "kit_cloth")                       # a jersey (robots.dress: its rgba)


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
    """grass (the outfield and foul ground, a tile: two mowing passes, a light and a dark stripe, low contrast),
    turf (the infield grass, a shade lighter: 2 x 2 squares of a fine checker), clay, track, pave (the concourse's
    slabs), lawn (outside: unmown)."""
    n, m = 256, 512                                                   # the mown grass at 512 px: its blades
    y, x = np.mgrid[0:m, 0:m] / m
    blades = 0.03 * _noise(g, m, 1.2) + 0.02 * _noise(g, m, 6) + 0.012 * _noise(g, m, 30)

    def passes(w):                                                    # +1 light, -1 dark, soft edges
        return np.clip((0.25 - np.abs(w % 1 - 0.5)) * 30, -1, 1)
    _save("grass", np.array([0.22, 0.46, 0.2]) * (1 + 0.06 * passes(x) + blades)[..., None])   # stripes along x
    cell = np.sign(np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y) + 1e-9)
    _save("turf", np.array([0.25, 0.5, 0.21]) * (1 + 0.03 * cell + blades)[..., None])
    v, u = np.mgrid[0:n, 0:n] / n
    grain = 0.05 * _noise(g, n, 1) + 0.035 * _noise(g, n, 6) + 0.03 * _noise(g, n, 40)
    specks = (g.random((n, n)) < 0.01) * -0.12
    _save("clay", np.array([0.66, 0.4, 0.27]) * (1 + grain + specks)[..., None])            # red infield mix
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


def _fbm(lattice, x, y):
    """Value noise of the lattices (octaves, each 64 x 64, wrapped), about [0, 1], at the points (x, y)."""
    out, amp, tot = 0.0, 1.0, 0.0
    for o, G in enumerate(lattice):
        xs, ys = x * 2 ** o, y * 2 ** o
        x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
        fx, fy = xs - x0, ys - y0
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        a, b_ = G[y0 % 64, x0 % 64], G[y0 % 64, (x0 + 1) % 64]
        c, d = G[(y0 + 1) % 64, x0 % 64], G[(y0 + 1) % 64, (x0 + 1) % 64]
        out = out + amp * ((a * (1 - fx) + b_ * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        tot += amp
        amp *= 0.5
    return out / tot


def _sky(g, n=SKY_N):
    """The sky's cube map (SKY_LAYOUT), a late afternoon: deep blue overhead to a golden haze on the horizon, warmer
    towards the sun (SUN: a glow, no disc), soft clouds high up; on the horizon low blue hills, the woods and the city
    (_horizon) in the haze; below it the land as seen from the stands' height (SKY_EYE): fields, hedgerows and woods
    fading into the haze. Drawn at twice the size and averaged; no white: every texel's lowest channel at most
    MAX_LOW (the excess taken off all three)."""
    zenith, high = np.array([0.17, 0.33, 0.66]), np.array([0.33, 0.52, 0.8])
    cool, warm = np.array([0.5, 0.62, 0.76]), np.array([0.92, 0.7, 0.46])     # the horizon away from / towards the sun
    lattice = g.random((4, 64, 64))
    ground = g.random((4, 64, 64))
    a, e = np.radians(SUN[0]), np.radians(SUN[1])
    sun = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    palette = np.array([(0.23, 0.38, 0.16), (0.3, 0.43, 0.18), (0.46, 0.44, 0.24), (0.19, 0.33, 0.14),
                        (0.36, 0.42, 0.2)])
    faces = {"R": lambda u, v: (np.ones_like(u), 2 * u - 1, 1 - 2 * v), "B": lambda u, v: (1 - 2 * u, np.ones_like(u), 1 - 2 * v),
             "L": lambda u, v: (-np.ones_like(u), 1 - 2 * u, 1 - 2 * v), "F": lambda u, v: (2 * u - 1, -np.ones_like(u), 1 - 2 * v),
             "U": lambda u, v: (2 * u - 1, 1 - 2 * v, np.ones_like(u)), "D": lambda u, v: (2 * u - 1, 2 * v - 1, -np.ones_like(u))}
    img = np.zeros((3 * n, 4 * n, 3))
    s = 2 * n                                                         # drawn at 2 x, averaged
    v, u = (np.mgrid[0:s, 0:s] + 0.5) / s
    for k, ch in enumerate(SKY_LAYOUT):
        if ch == ".":
            continue
        x, y, z = faces[ch](u, v)
        r = np.sqrt(x * x + y * y + z * z)
        x, y, z = x / r, y / r, z / r
        el, az = np.degrees(np.arcsin(z)), np.degrees(np.arctan2(y, x)) % 360
        towards = np.clip((x * sun[0] + y * sun[1] + z * sun[2] - 0.1) / 0.9, 0, 1)
        horizon = cool + (warm - cool) * (0.25 + 0.75 * towards ** 1.5)[..., None]
        t = np.clip(el / 50, 0, 1)
        col = horizon + (high - horizon) * np.clip(t * 3, 0, 1)[..., None] ** 0.8
        col = col + (zenith - col) * (t ** 1.3)[..., None]
        col = col + np.array([0.3, 0.16, -0.05]) * (towards ** 8)[..., None]           # the sun's glow
        px, py = 1.2 * x / (z + 0.25), 1.2 * y / (z + 0.25)          # the clouds' layer, seen from below: soft, high
        dens = np.clip((_fbm(lattice, px + 7.3, py + 1.9) - 0.56) / 0.14, 0, 1) * np.clip((el - 12) / 15, 0, 1)
        light = np.clip(0.45 + 1.2 * (_fbm(lattice, 2.3 * px + 3.1, 2.3 * py + 5.7) - 0.5), 0, 1)
        lit = np.array([0.62, 0.62, 0.72]) + (np.array([0.95, 0.74, 0.6]) - np.array([0.62, 0.62, 0.72])) * \
            towards[..., None]
        cloud = np.array([0.42, 0.47, 0.62]) + (lit - np.array([0.42, 0.47, 0.62])) * light[..., None]
        col = col + (cloud - col) * (0.85 * dens ** 0.9)[..., None]
        woods, city, tone = _horizon(az)
        t_ = np.radians(az)
        hills = 0.9 + 0.55 * np.sin(2 * t_ + 1.3) + 0.35 * np.sin(5 * t_ + 0.4) + 0.12 * np.sin(13 * t_ + 2.0)
        col = np.where((el < hills)[..., None], np.array([0.3, 0.4, 0.45]) * 0.45 + horizon * 0.55, col)
        blocks = np.array([0.3, 0.33, 0.4]) * tone[..., None] * 0.6 + horizon * 0.4
        col = np.where((el < city)[..., None], blocks, col)
        col = np.where((el < woods)[..., None], np.array([0.13, 0.23, 0.14]) * 0.7 + horizon * 0.3, col)
        dep = np.radians(np.clip(-el, 1e-3, 90))                     # below the horizon: the land
        dist = np.minimum(SKY_EYE / np.tan(dep), 1e5)
        gx, gy = dist * np.cos(np.radians(az)), dist * np.sin(np.radians(az))
        fx = 0.92 * gx + 0.39 * gy + FIELD[0] / 2                      # fields FIELD m, on a grid turned 23 deg,
        fy = -0.39 * gx + 0.92 * gy + FIELD[1] / 2                     # the park inside one
        ix, iy = np.floor(fx / FIELD[0]), np.floor(fy / FIELD[1])
        pick = (np.sin(ix * 12.9898 + iy * 78.233) * 43758.5453) % 1  # each field's crop
        land = palette[(pick * len(palette)).astype(int) % len(palette)]
        land = land * (1 + 0.14 * (_fbm(ground, gx / 60, gy / 60) - 0.5))[..., None]
        ex, ey = fx - ix * FIELD[0], fy - iy * FIELD[1]               # hedgerows along the fields' edges
        hedge = (np.minimum(np.minimum(ex, FIELD[0] - ex), np.minimum(ey, FIELD[1] - ey)) < 2.0)[..., None]
        woodland = (_fbm(ground, gx / 900 + 3.3, gy / 900 + 9.1) > 0.6)[..., None]
        land = np.where(hedge | woodland, np.array([0.11, 0.21, 0.11]) *
                        (1 + 0.2 * (_fbm(ground, gx / 25, gy / 25) - 0.5))[..., None], land)
        haze = (1 - np.exp(-dist / 2200))[..., None]
        land = land + (horizon * 0.92 - land) * haze
        col = np.where((el < 0)[..., None], land, col)
        col = col - np.maximum(0, col.min(axis=2) - (MAX_LOW - 0.01))[..., None]     # the colour rule
        r0, c0 = divmod(k, 4)
        img[r0 * n:(r0 + 1) * n, c0 * n:(c0 + 1) * n] = col.reshape(n, 2, n, 2, 3).mean(axis=(1, 3))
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
    """scene/board.png, the video scoreboard (2:1): BASEBALL over the video panel (a diamond's lines on a deep blue:
    no text) beside the line score (Little League's innings 1-6, R H E; VISITORS and HOME, the game not begun), the
    count's lamps (BALL, STRIKE, OUT; unlit) along the foot."""
    from PIL import Image, ImageDraw
    W, H = 1024, 512
    img = Image.new("RGB", (W, H), (10, 12, 16))
    d = ImageDraw.Draw(img)
    amber, label, grid, cell = (255, 176, 20), (235, 205, 50), (60, 64, 72), (22, 25, 31)
    d.rectangle([3, 3, W - 4, H - 4], outline=(90, 78, 30), width=4)
    d.rectangle([12, 12, W - 13, 84], fill=(14, 30, 64))
    font = _fit(d, "BASEBALL", 460, 72)
    d.text((W / 2, 49), "BASEBALL", font=font, fill=amber, anchor="mm")
    x0, y0, x1, y1 = 16, 98, 488, 418                                 # the video panel
    for k in range(y1 - y0):                                          # deep blue, darker at the foot
        c = 1 - 0.5 * k / (y1 - y0)
        d.line([x0, y0 + k, x1, y0 + k], fill=(int(18 * c), int(48 * c), int(96 * c)))
    cx, cy, rr = (x0 + x1) / 2, y1 - 40, 170                          # the diamond's lines
    pts = [(cx, cy), (cx + rr, cy - rr * 0.62), (cx, cy - 2 * rr * 0.62), (cx - rr, cy - rr * 0.62)]
    d.line(pts + [pts[0]], fill=(40, 130, 70), width=6)
    d.ellipse([cx - 26, cy - rr * 0.62 - 16, cx + 26, cy - rr * 0.62 + 16], fill=(150, 90, 50))   # the mound
    for px, py in pts:
        d.rectangle([px - 9, py - 9, px + 9, py + 9], fill=(130, 120, 50))
    cols = [str(k) for k in range(1, 7)] + ["R", "H", "E"]
    gx, cw, gy, rh = 640, 40, 120, 70                                 # the line score
    small, big = _fit(d, "VISITORS", 128, 30), _fit(d, "0", 34, 40)
    for j, c in enumerate(cols):
        x = gx + j * cw + (14 if j >= 6 else 0)
        d.text((x + cw / 2, gy + rh / 2), c, font=small, fill=label, anchor="mm")
        for i, score in enumerate(("0", "")):                         # the top of the 1st: nothing yet
            y = gy + (i + 1) * rh
            d.rectangle([x + 2, y + 4, x + cw - 2, y + rh - 4], fill=cell, outline=grid, width=2)
            text = "0" if j >= 6 else (score if j == 0 else "")
            if text:
                d.text((x + cw / 2, y + rh / 2), text, font=big, fill=amber, anchor="mm")
    for i, team in enumerate(("VISITORS", "HOME")):
        d.text((gx - 10, gy + (i + 1.5) * rh), team, font=small, fill=label, anchor="rm")
    x, y = 60, 446
    for name, k in (("BALL", 3), ("STRIKE", 2), ("OUT", 2)):
        d.text((x, y + 20), name, font=small, fill=label, anchor="lm")
        x += d.textlength(name, font=small) + 16
        for _ in range(k):
            d.ellipse([x, y + 4, x + 32, y + 36], fill=(40, 44, 50), outline=grid, width=2)
            x += 42
        x += 70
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
