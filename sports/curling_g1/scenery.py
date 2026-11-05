"""The arena round the match's sheet (MJCF for drawing only: every geom here is in the world body with contype =
conaffinity = 0; render.scene_xml adds it), laid out as a championship curling venue on television:
  the field of play  five sheets side by side, A-E from the left seen from the near end (the match's is C, in the
                     middle; the others empty, with their own houses, lines and hacks), padded dividers, end boards
                     with the sheet's letter, white pebbled ice inside the rink's dark-blue dasher boards;
  scoreboards        one hung over each end of every sheet (its letter, the two teams' stones, the hammer, ends 1-8,
                     the total, the thinking-time clocks: a static layout, the scores blank), two end video boards
                     and a centre-hung scoreboard;
  broadcast          camera platforms behind both ends of sheet C (the near one where sport.toml's [broadcast] camera
                     stands), a rail camera along the right side, a high camera in the near end stand, overhead
                     cameras over both houses of sheet C (the far one is the players' house camera); the officials'
                     timing table at the near end;
  stands             tiered seating on four sides (slate seats, concrete steps with light nosings, aisles with
                     half-steps and handrails, vomitories, a glass balustrade), seated spectators in winter clothing,
                     some in the teams' colours (yellow, red);
  the hall           walls with ribbon boards and a row of suites, a ceiling with trusses carrying rows of LED lamps.
The only words anywhere are the sport's name ("CURLING"); no emblem, logo or sponsor (scenery_tex.py writes the
textures, scene/*.png).

The players' cameras (render.CAMERAS) keep their poses; what they see: the house camera looks straight down from 20 m,
so nothing hangs between it and the sheet (the lamps, trusses and the camera's own housing are above 20 m, the sheet
scoreboards beyond the far end, the centre-hung scoreboard over mid-rink); in its image the sheet stays neutral white,
so the granite's bluish grey is the only grey there (the camera-only reference finds the stones by it:
builtin_players.perceive), and the dividers and the next sheets' ice lie beyond the sheet's sides. The hack camera
looks down from 5 m: it sees the far end (the end board, the camera platform behind it, the rink boards, the first
rows of the far stand); the scoreboards hang above its view (their bottom above 5 m). Many small parts are batched
into one mesh per colour (a CPU renderer pays per geom)."""
from __future__ import annotations

import functools
import math
import os
import random

import numpy as np

import curling as C

VIS = 'contype="0" conaffinity="0"'
HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "scene")
LETTERS = "ABCDE"                                # the sheets from the left seen from the near end (the match's: C)

# the sheets (WCF dimensions; the hack of the match's sheet is the origin, +y down the sheet)
NEAR_TEE, FAR_TEE = 3.658, C.TEE_Y
NEAR_HOG, FAR_HOG = C.NEAR_HOG_Y, C.HOG_Y
NEAR_BACK, FAR_BACK = 1.829, C.BACK_Y
FAR_HACK = FAR_TEE + NEAR_TEE                    # the far end's hack line (the near one: y = 0)
HOG_W, LINE_W = 0.102, 0.0128                    # m: the hog lines' width, every other line's (R1(b): 13 mm at most)
# the lines across the sheet (name, centre y, half width), each laid from its WCF edge (R1(b)): the hog lines' inside
# edges (the house side) at NEAR_HOG / FAR_HOG, the back lines' outside edges at NEAR_BACK / FAR_BACK, the tee lines
# centred; the courtesy lines (R1(b) VI: 0.152 m long at each side line) 1.219 m outside the hog lines
LINES = (("near_hog", NEAR_HOG + HOG_W / 2, HOG_W / 2), ("far_hog", FAR_HOG - HOG_W / 2, HOG_W / 2),
         ("near_tee", NEAR_TEE, LINE_W / 2), ("far_tee", FAR_TEE, LINE_W / 2),
         ("near_back", NEAR_BACK + LINE_W / 2, LINE_W / 2), ("far_back", FAR_BACK - LINE_W / 2, LINE_W / 2))
COURTESY_Y, COURTESY_L = (NEAR_HOG + HOG_W + 1.219, FAR_HOG - HOG_W - 1.219), 0.152
HACK_IN, HACK_W = 0.076, 0.08                    # m: a hack's inside edge from the centre line (R1(e)), its width
NEAR_END, FAR_END = (NEAR_TEE + FAR_TEE) / 2 - 22.91, (NEAR_TEE + FAR_TEE) / 2 + 22.91   # the end boards' centre
                                                 # lines: their inside edges (0.05 m nearer) 45.720 m apart (R1(a))
DIV = 0.10                                       # m: the dividers' width
PITCH = 2 * C.HALF_W + DIV                       # m: sheet to sheet
SHEETS = (-2, -1, 0, 1, 2)                       # x = k * PITCH, A .. E
NEIGHBOURS = (-2, -1, 1, 2)                      # the other sheets
DIVIDERS = tuple(s * (C.HALF_W + DIV / 2 + k * PITCH) for k in range(3) for s in (-1, 1))
MID = (NEAR_TEE + FAR_TEE) / 2                   # the rink's middle (y)

# the rink and the stands
RINK_X, RINK_Y, CORNER = 13.0, 30.5, 7.0         # m: the rink inside its boards: half width, half length, corner radius
BOARD_H, BOARD_T = 1.07, 0.12                    # m: the dasher boards
BOARD_REPEAT = 12.0                              # m: the boards' print repeats (scene/boards.png: three 4 m panels)
WALK = 1.6                                       # m: the walkway between the boards and the stands
ROWS_SIDE, ROWS_END = 16, 12                     # rows of seats
ROW_D, ROW_H, SEAT_W = 0.8, 0.4, 0.52            # m: a row's depth and rise, a seat's width
SECTION, AISLE = 7.5, 1.1                        # m: a block of seats, the aisle between two
STAND_FRONT_H, GLASS_H = 1.3, 0.85               # m: the stands' front wall (the first row's tread), its glass
VOM_W, VOM_ROWS = 2.2, 6                         # m, rows: a vomitory's width, the rows it cuts
OCCUPIED = 0.86                                  # the share of seats taken
HALL_X = RINK_X + WALK + 0.4 + ROW_D * ROWS_SIDE  # m: the side walls (behind the side stands' last row)
HALL_YN = MID - RINK_Y - WALK - 0.4 - ROW_D * ROWS_END   # m: the end walls
HALL_YF = MID + RINK_Y + WALK + 0.4 + ROW_D * ROWS_END
ROOF_Z = 26.0                                    # m: the ceiling
TRUSS_Z = (22.6, 24.6)                           # m: the trusses' chords; the lamps hang under them, above the house
LAMP_Z = 22.3                                    # camera (20 m: behind it)
SCORE_Z, SCORE_HALF = 6.6, (1.5, 0.55)           # m: the sheet scoreboards' centre and half size (bottom above 5 m)
NEAR_PLATFORM, FAR_PLATFORM = (0.0, -5.4), (1.3, FAR_END + 4.4)   # m: the camera platforms behind the ends of
                                                 # sheet C (x, y; the far one beside its centre line)
RAIL_X = RINK_X + BOARD_T + 0.75                 # m: the rail camera's track on the right walkway
HOUSE_CAM_Y = 36.2                               # m: the players' house camera (render.CAMERAS), 20 m up

ICE = "0.975 0.976 0.978 1"                      # neutral white: never the granite's bluish grey
REFLECTANCE = 0.1                                # the spectators' scene only (a CPU renderer draws the scene twice)
BLUE, RED, WHITE, LINE = "0.03 0.26 0.66 1", "0.78 0.05 0.08 1", "0.97 0.97 0.97 1", "0.07 0.07 0.07 1"
PAD, PAD_TOP, RUBBER = "0.06 0.09 0.22 1", "0.2 0.27 0.46 1", "0.05 0.05 0.055 1"
BOARD, CAP, KICK = "0.045 0.085 0.21 1", "0.84 0.86 0.89 1", "0.025 0.035 0.075 1"
FLOOR, CONCRETE, NOSING = "0.085 0.09 0.1 1", "0.33 0.335 0.35 1", "0.62 0.63 0.64 1"
SEAT, FASCIA, METAL = "0.15 0.2 0.31 1", "0.06 0.09 0.19 1", "0.62 0.64 0.67 1"
GLASS = "0.72 0.82 0.88 0.14"
WALL, PANELS = "0.16 0.17 0.2 1", ("0.22 0.235 0.27 1", "0.17 0.18 0.21 1")   # lit a little by the ice (emission)
SUITE, SUITE_LIGHT, MOUTH = "0.06 0.075 0.1 1", "0.95 0.86 0.7 1", "0.012 0.012 0.015 1"
CEILING, TRUSS = "0.27 0.28 0.31 1", "0.56 0.58 0.61 1"
HOUSING, LAMP = "0.13 0.13 0.14 1", "1 0.99 0.96 1"
CAMERA, LENS, PLATFORM = "0.07 0.07 0.075 1", "0.78 0.79 0.8 1", "0.05 0.05 0.055 1"
TABLE, SCREEN = "0.9 0.9 0.91 1", "0.62 0.74 0.92 1"
# the spectators: winter clothing (mostly dark and muted), the teams' colours on some
COATS = ("0.055 0.055 0.06 1", "0.11 0.11 0.12 1", "0.2 0.2 0.21 1", "0.36 0.36 0.37 1", "0.55 0.55 0.56 1",
         "0.74 0.73 0.7 1", "0.07 0.1 0.19 1", "0.17 0.22 0.31 1", "0.11 0.18 0.14 1", "0.27 0.27 0.19 1",
         "0.3 0.08 0.1 1", "0.27 0.19 0.13 1", "0.5 0.41 0.29 1", "0.22 0.27 0.36 1", "0.1 0.23 0.25 1")
COAT_W = (6, 9, 8, 5, 3, 2, 8, 5, 3, 2, 2, 3, 2, 3, 1)
TEAM_COATS = {"yellow": ("0.82 0.64 0.12 1", "0.88 0.74 0.22 1"), "red": ("0.66 0.09 0.11 1", "0.55 0.07 0.09 1")}
SKINS = ("0.8 0.62 0.51 1", "0.7 0.53 0.42 1", "0.56 0.4 0.3 1", "0.41 0.29 0.21 1", "0.86 0.7 0.59 1")
HAIR = ("0.06 0.05 0.045 1", "0.16 0.11 0.075 1", "0.29 0.2 0.13 1", "0.5 0.4 0.27 1", "0.36 0.35 0.34 1",
        "0.66 0.65 0.63 1")
HATS = ("0.07 0.07 0.08 1", "0.13 0.17 0.3 1", "0.62 0.62 0.63 1", "0.35 0.08 0.1 1")
TROUSERS = ("0.05 0.05 0.055 1", "0.11 0.11 0.12 1", "0.14 0.17 0.24 1", "0.25 0.25 0.26 1", "0.23 0.2 0.16 1")
STAFF = ("0.06 0.08 0.16 1", "0.04 0.04 0.045 1")   # the officials' blazers, the camera operators' clothes

BOX = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
SIDES = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
TOP, BOTTOM = [(4, 5, 6), (4, 6, 7)], [(0, 2, 1), (0, 3, 2)]


def ccw(pts):
    """Four (x, y) corners counter-clockwise seen from above."""
    pts = [tuple(p) for p in pts]
    area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    return pts if area > 0 else pts[::-1]


class Batch:
    """Triangle meshes gathered per colour (one geom each)."""

    def __init__(self):
        self.parts: dict[str, list] = {}                    # colour -> [vertex arrays, face arrays, vertex count]

    def add(self, colour, verts, faces):
        part = self.parts.setdefault(colour, [[], [], 0])
        verts = np.asarray(verts, float).reshape(-1, 3)
        part[0].append(verts)
        part[1].append(np.asarray(faces, int).reshape(-1, 3) + part[2])
        part[2] += len(verts)

    def prism(self, colour, levels, cap=True, bottom=False):
        """Stacked levels [(z, four (x, y) corners counter-clockwise from above)]: their sides, the top level's cap,
        the bottom level's face only if asked (most parts stand on something)."""
        verts, faces = [], []
        for i, (z, pts) in enumerate(levels):
            verts += [(x, y, z) for x, y in pts]
            if i:
                faces += [tuple(4 * (i - 1) + v for v in f) for f in SIDES]
        n = 4 * (len(levels) - 1)
        faces += [tuple(n - 4 + v for v in f) for f in TOP] if cap else []
        faces += BOTTOM if bottom else []
        self.add(colour, verts, faces)

    def box(self, colour, centre, half, bottom=False):
        """An upright box."""
        (cx, cy, cz), (hx, hy, hz) = centre, half
        pts = [(cx + sx * hx, cy + sy * hy) for sx, sy in BOX]
        self.prism(colour, [(cz - hz, pts), (cz + hz, pts)], bottom=bottom)

    def span(self, colour, x0, x1, y0, y1, z0, z1):
        self.box(colour, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                 (abs(x1 - x0) / 2, abs(y1 - y0) / 2, abs(z1 - z0) / 2))

    def slab(self, colour, p0, p1, width, z0, z1):
        """A box of `width` from p0 to p1 (x, y) between heights z0 and z1, any direction."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        n = np.array([-d[1], d[0]]) * width / 2
        pts = ccw([p0 - n, p1 - n, p1 + n, p0 + n])
        self.prism(colour, [(z0, pts), (z1, pts)])

    def loft(self, colour, origin, u, v, levels):
        """A body through rectangles [(z, du, dv, hu, hv)]: centred du along u and dv along v from origin (x, y), half
        sizes hu, hv (u x v = +z: u to the right of v)."""
        u, v, o = np.asarray(u, float), np.asarray(v, float), np.asarray(origin, float)
        self.prism(colour, [(z, [tuple(o + (du + su * hu) * u + (dv + sv * hv) * v) for su, sv in BOX])
                            for z, du, dv, hu, hv in levels])

    def beam(self, colour, p0, p1, w):
        """A square beam w wide from p0 to p1 (x, y, z), any direction."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        c = np.cross(d, a)
        ring = [(a * sa + c * sc) * w / 2 for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        verts = [p0 + r for r in ring] + [p1 + r for r in ring]
        self.add(colour, verts, SIDES + TOP + BOTTOM)

    def quad(self, colour, pts):
        """A flat quadrilateral, pts (x, y, z) counter-clockwise seen from its front."""
        self.add(colour, pts, [(0, 1, 2), (0, 2, 3)])

    def rect(self, colour, x0, x1, y0, y1, z, down=False):
        """A flat rectangle facing up (down: facing down)."""
        pts = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        self.quad(colour, pts[::-1] if down else pts)

    def wall(self, colour, p0, p1, z0, z1):
        """An upright rectangle from p0 to p1 (x, y), facing the left of p0 -> p1."""
        (x0, y0), (x1, y1) = p0, p1
        self.quad(colour, [(x1, y1, z0), (x0, y0, z0), (x0, y0, z1), (x1, y1, z1)])

    def annulus(self, colour, cx, cy, r0, r1, z, n=72):
        """A flat ring (a disc when r0 = 0) facing up."""
        t = 2 * np.pi * np.arange(n) / n
        k, j = np.arange(n), (np.arange(n) + 1) % n
        if r0 <= 0:
            verts = np.vstack([[cx, cy, z], np.column_stack([cx + r1 * np.cos(t), cy + r1 * np.sin(t), np.full(n, z)])])
            self.add(colour, verts, np.column_stack([np.zeros(n, int), 1 + k, 1 + j]))
            return
        verts = np.vstack([np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t), np.full(n, z)]) for r in (r0, r1)])
        self.add(colour, verts, np.vstack([np.column_stack([k, n + k, n + j]), np.column_stack([k, n + j, j])]))

    def xml(self, name, material=None) -> tuple[str, str]:
        """(<asset> meshes, <worldbody> geoms); material(colour) -> extra material attributes or None. Vertices in
        whole millimetres (the mesh's scale makes them metres)."""
        assets, geoms = [], []
        for k, (colour, (vs, fs, _n)) in enumerate(sorted(self.parts.items())):
            v = " ".join(map(str, np.rint(np.vstack(vs) * 1000).astype(int).ravel().tolist()))
            f = " ".join(map(str, np.vstack(fs).ravel().tolist()))
            assets.append(f'<mesh name="{name}{k}" inertia="shell" scale="0.001 0.001 0.001" vertex="{v}" face="{f}"/>')
            extra = material(colour) if material else None
            if extra is None:
                geoms.append(f'<geom type="mesh" mesh="{name}{k}" rgba="{colour}" {VIS}/>')
            else:
                assets.append(f'<material name="{name}{k}" rgba="{colour}" {extra}/>')
                geoms.append(f'<geom type="mesh" mesh="{name}{k}" material="{name}{k}" {VIS}/>')
        return "".join(assets), "".join(geoms)


def printed(pos, half, right, material) -> str:
    """A printed face: a plane at pos, half = (half width, half height), right = the print's right as seen from the
    front (its up is +z)."""
    return (f'<geom type="plane" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" size="{half[0]:.4f} {half[1]:.4f} 1" '
            f'xyaxes="{right[0]} {right[1]} 0 0 0 1" material="{material}" {VIS}/>')


# ------------------------------------------------------------------------------------------------ people
def seated(b: Batch, x, y, z, f, coat, trousers, skin, hair, size=1.0, lean=0.0):
    """A seated person: the torso over (x, y), z the floor under the seat, facing f (unit (fx, fy)); the thighs, a
    jacket from the hips to the shoulders, a head with its neck, hair or a hat."""
    u = (f[1], -f[0])
    s, b0 = size, lean - 0.02
    b.loft(trousers, (x, y), u, f, [(z + 0.42, 0, 0.13, 0.165, 0.2), (z + 0.57, 0, 0.12, 0.165, 0.19)])
    b.loft(coat, (x, y), u, f, [(z + 0.5, 0, -0.01, 0.175, 0.12), (z + 0.94 * s, 0, b0, 0.2 * s, 0.11),
                                (z + 1.03 * s, 0, b0, 0.11, 0.075)])
    head(b, x, y, z + 1.0 * s, u, f, b0 + 0.01, skin, hair, s)


def head(b: Batch, x, y, z, u, f, dv, skin, hair, s=1.0):
    """A head on its neck from z (the shoulders' top), dv along f from (x, y); the hair (or a hat) over its crown."""
    b.loft(skin, (x, y), u, f, [(z, 0, dv, 0.045, 0.05), (z + 0.08, 0, dv + 0.005, 0.072, 0.085),
                                (z + 0.29 * s, 0, dv, 0.074, 0.088)])
    b.loft(hair, (x, y), u, f, [(z + 0.17 * s, 0, dv - 0.02, 0.082, 0.095),
                                (z + 0.315 * s, 0, dv - 0.015, 0.068, 0.08)])


def standing(b: Batch, x, y, z, f, coat, trousers, skin, hair):
    """A standing person on the floor z at (x, y), facing f: legs, a jacket, a head (a headset's band over it)."""
    u = np.array((f[1], -f[0]))
    for s in (-1, 1):
        b.loft(trousers, np.add((x, y), s * 0.09 * u), u, f, [(z, 0, 0.02, 0.07, 0.09), (z + 0.86, 0, 0, 0.08, 0.1)])
    b.loft(coat, (x, y), u, f, [(z + 0.82, 0, 0, 0.18, 0.12), (z + 1.36, 0, 0, 0.21, 0.12),
                                (z + 1.45, 0, 0, 0.11, 0.08)])
    head(b, x, y, z + 1.42, u, f, 0.0, skin, hair)


# ------------------------------------------------------------------------------------------------ the sheets
def sheet_marks(b: Batch, x: float):
    """Another sheet's markings at x: both houses, the tee, back, hog, centre and hack lines (the match's own sheet
    has its named geoms in render.scene_xml)."""
    for ty in (NEAR_TEE, FAR_TEE):
        for r0, r1, colour in ((1.219, C.HOUSE_R, BLUE), (0.610, 1.219, WHITE), (0.152, 0.610, RED), (0, 0.152, WHITE)):
            b.annulus(colour, x, ty, r0, r1, 0.0008)
    z, w, h = 0.0016, C.HALF_W, LINE_W / 2
    for name, y, half in LINES:
        b.rect(RED if "hog" in name else LINE, x - w, x + w, y - half, y + half, z)
    for y in COURTESY_Y:
        for s in (-1, 1):
            b.rect(LINE, *sorted((x + s * w, x + s * (w - COURTESY_L))), y - h, y + h, z)
    b.rect(LINE, x - h, x + h, 0.0, FAR_HACK, z)
    for y in (0.0, FAR_HACK):
        b.rect(LINE, x - 0.229, x + 0.229, y - h, y + h, z)


def hacks(b: Batch, x: float, ends=(0.0, FAR_HACK)):
    """The hacks: two rubber footholds astride the centre line, behind the hack line, their inside edges HACK_IN from
    it (R1(e))."""
    for y in ends:
        back = -1 if y < MID else 1
        for s in (-1, 1):
            b.box(RUBBER, (x + s * (HACK_IN + HACK_W / 2), y + back * 0.1, 0.012), (HACK_W / 2, 0.1, 0.012))


def dividers(b: Batch) -> str:
    """The padded dividers between the sheets and outside the outer ones, and the end boards of every sheet, their
    faces towards the ice printed with the sport's name and the sheet's letter (scene/endboard_<letter>.png)."""
    out = []
    y0, y1 = NEAR_END - 0.05, FAR_END + 0.05
    for x in DIVIDERS:
        b.box(PAD, (x, (y0 + y1) / 2, 0.05), (DIV / 2, (y1 - y0) / 2, 0.05))
        b.box(PAD_TOP, (x, (y0 + y1) / 2, 0.104), (DIV / 2, (y1 - y0) / 2, 0.004))
    for k, letter in zip(SHEETS, LETTERS):
        x = k * PITCH
        for y, s in ((NEAR_END, 1), (FAR_END, -1)):
            b.box(PAD, (x, y, 0.14), (C.HALF_W, 0.05, 0.14))
            b.box(PAD_TOP, (x, y, 0.284), (C.HALF_W, 0.05, 0.004))
            out.append(printed((x, y + s * 0.0515, 0.14), (C.HALF_W - 0.05, 0.12), (-s, 0), f"endboard_{letter}"))
    return "".join(out)


# ------------------------------------------------------------------------------------------------ the rink
def rink_outline(n_corner=10) -> list[tuple[float, float]]:
    """The inside of the dasher boards, counter-clockwise from the near right corner's start."""
    pts = []
    for cx, cy, a0 in ((RINK_X - CORNER, MID - RINK_Y + CORNER, -90), (RINK_X - CORNER, MID + RINK_Y - CORNER, 0),
                       (-RINK_X + CORNER, MID + RINK_Y - CORNER, 90), (-RINK_X + CORNER, MID - RINK_Y + CORNER, 180)):
        for k in range(n_corner + 1):
            a = math.radians(a0 + 90 * k / n_corner)
            pts.append((cx + CORNER * math.cos(a), cy + CORNER * math.sin(a)))
    return pts


def rink(b: Batch, floor: Batch) -> str:
    """The dasher boards round the rink (dark blue, a light top rail, a dark kick plate; the straight parts printed
    with the sport's name, scene/boards.png), the corners' ice covered outside the boards, the walkway's floor."""
    pts = rink_outline()
    out = []
    for p, q in zip(pts, pts[1:] + pts[:1]):
        mid = np.array([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2])
        d = np.array(q) - np.array(p)
        if np.linalg.norm(d) < 1e-6:
            continue
        nrm = np.array([d[1], -d[0]]) / np.linalg.norm(d)      # outward (the outline runs counter-clockwise)
        a, c = np.array(p) + nrm * BOARD_T / 2, np.array(q) + nrm * BOARD_T / 2
        b.slab(BOARD, a, c, BOARD_T, 0.0, BOARD_H)
        b.slab(KICK, a - nrm * 0.004, c - nrm * 0.004, BOARD_T, 0.0, 0.16)
        b.slab(CAP, a, c, BOARD_T + 0.04, BOARD_H, BOARD_H + 0.05)
        length = float(np.linalg.norm(d))
        if length > 5:                                          # a straight side: printed panels
            right = (-d[0] / length, -d[1] / length)           # seen from the ice (outward normal behind)
            out.append(printed((mid[0] - nrm[0] * 0.003, mid[1] - nrm[1] * 0.003, 0.58), (length / 2 - 0.1, 0.36),
                               (round(right[0], 6), round(right[1], 6)), "boards_x" if abs(d[0]) > abs(d[1])
                               else "boards_y"))
    # the ice plane is the rink's bounding rectangle: cover its corners outside the boards
    for cx, cy, a0, (ex, ey) in ((RINK_X - CORNER, MID - RINK_Y + CORNER, -90, (RINK_X, MID - RINK_Y)),
                                 (RINK_X - CORNER, MID + RINK_Y - CORNER, 0, (RINK_X, MID + RINK_Y)),
                                 (-RINK_X + CORNER, MID + RINK_Y - CORNER, 90, (-RINK_X, MID + RINK_Y)),
                                 (-RINK_X + CORNER, MID - RINK_Y + CORNER, 180, (-RINK_X, MID - RINK_Y))):
        arc = [(cx + CORNER * math.cos(math.radians(a0 + 90 * k / 10)),
                cy + CORNER * math.sin(math.radians(a0 + 90 * k / 10)), 0.003) for k in range(11)]
        floor.add(FLOOR, [(ex, ey, 0.003)] + arc, [(0, k + 2, k + 1) for k in range(10)])   # facing up
    X, Y0, Y1 = RINK_X + WALK, MID - RINK_Y - WALK, MID + RINK_Y + WALK
    for x0, x1, y0, y1 in ((-X, X, Y0, MID - RINK_Y), (-X, X, MID + RINK_Y, Y1),
                           (RINK_X, X, MID - RINK_Y, MID + RINK_Y),
                           (-X, -RINK_X, MID - RINK_Y, MID + RINK_Y)):
        floor.rect(FLOOR, x0, x1, y0, y1, 0.0)
    return "".join(out)


# ------------------------------------------------------------------------------------------------ the stands
class Stand:
    """One side's stand in its own frame: `a` along its rows, `o` away from the ice from the front wall's face (at
    `front` from the rink's centre line, on side s); rows of seats over [lo, hi] along a; cuts [(a0, a1, k0, k1)]: no
    seats there in rows k0 .. k1 - 1 (vomitories: also no steps nor front wall; the camera's platform)."""

    def __init__(self, axis, s, front, lo, hi, rows, voms=(), cam=None):
        self.axis, self.s, self.front, self.lo, self.hi, self.rows = axis, s, front, lo, hi, rows
        self.voms = [(v - VOM_W / 2, v + VOM_W / 2) for v in voms]
        self.cam = cam                                  # (a0, a1, k0): the camera platform's place

    def p(self, a, o):
        """The world (x, y) of (a, o)."""
        r = self.front + o
        return (self.s * r, a) if self.axis == "x" else (a, MID + self.s * r)

    def facing(self):
        return (-self.s, 0.0) if self.axis == "x" else (0.0, -self.s)

    def span(self, b, colour, a0, a1, o0, o1, z0, z1):
        pts = ccw([self.p(a0, o0), self.p(a1, o0), self.p(a1, o1), self.p(a0, o1)])
        b.prism(colour, [(z0, pts), (z1, pts)])

    def cut(self, a, k) -> bool:
        if k < VOM_ROWS and any(a0 - 0.1 < a < a1 + 0.1 for a0, a1 in self.voms):
            return True
        return self.cam is not None and self.cam[0] < a < self.cam[1] and k >= self.cam[2]

    def pieces(self, k):
        """[(a0, a1)]: row k's run between the vomitories it is cut by."""
        out, a = [], self.lo
        for v0, v1 in (self.voms if k < VOM_ROWS else []):
            out.append((a, v0))
            a = v1
        return out + [(a, self.hi)]


def row_o(k):
    return 0.2 + ROW_D * k, 0.2 + ROW_D * (k + 1)       # a row's front and back (o)


def tread(k):
    return STAND_FRONT_H + ROW_H * k


def sections(lo, hi):
    """The seat blocks between lo and hi: SECTION long, an aisle (AISLE) between two."""
    n = max(1, round((hi - lo + AISLE) / (SECTION + AISLE)))
    w = (hi - lo - (n - 1) * AISLE) / n
    return [(lo + k * (w + AISLE), lo + k * (w + AISLE) + w) for k in range(n)]


def stand(st: Stand, b: Batch, crowd: Batch, glass: Batch, glow: Batch, g: random.Random):
    """A stand: the front wall (fascia) with its glass and rail, the rows of concrete steps with light nosings, the
    seat backs, a spectator on most seats (an empty one's seat folded up), the aisles' half-steps and handrails, the
    vomitories (their mouths, rails), the back rail."""
    f = st.facing()
    for a0, a1 in st.pieces(0):                         # the front wall, its glass, its rail
        st.span(b, FASCIA, a0, a1, 0.0, 0.2, 0.0, STAND_FRONT_H)
        st.span(glass, GLASS, a0, a1, 0.08, 0.1, STAND_FRONT_H, STAND_FRONT_H + GLASS_H)
        st.span(b, METAL, a0, a1, 0.06, 0.12, STAND_FRONT_H + GLASS_H, STAND_FRONT_H + GLASS_H + 0.04)
    secs = sections(st.lo, st.hi)
    for k in range(st.rows):
        o0, o1 = row_o(k)
        top = tread(k)
        for a0, a1 in st.pieces(k):
            st.span(b, CONCRETE, a0, a1, o0, o1, 0.0, top)
            st.span(b, NOSING, a0, a1, o0, o0 + 0.05, top, top + 0.006)
        for i, (s0, s1) in enumerate(secs):
            bias = ("yellow", None, "red", None)[(i + (st.s > 0)) % 4]
            for a0, a1 in st.pieces(k):                 # the seat backs
                lo, hi = max(a0, s0), min(a1, s1)
                if hi > lo:
                    st.span(b, SEAT, lo, hi, o1 - 0.12, o1 - 0.06, top + 0.38, top + 0.82)
            n = int((s1 - s0) / SEAT_W)
            for j in range(n):
                a = s0 + (s1 - s0 - n * SEAT_W) / 2 + (j + 0.5) * SEAT_W
                if st.cut(a, k):
                    continue
                if g.random() < OCCUPIED:
                    spectator(crowd, g, st, a, k, bias)
                else:                                   # the seat folded up
                    st.span(b, SEAT, a - 0.21, a + 0.21, o1 - 0.26, o1 - 0.19, top + 0.3, top + 0.74)
            if i + 1 < len(secs):                       # the aisle: a half-step at the back of the row
                a0, a1 = s1, secs[i + 1][0]
                if not st.cut((a0 + a1) / 2, k):
                    st.span(b, CONCRETE, a0, a1, o0 + ROW_D / 2, o1, top, top + ROW_H / 2)
                    st.span(b, NOSING, a0, a1, o0 + ROW_D / 2, o0 + ROW_D / 2 + 0.05, top + ROW_H / 2,
                            top + ROW_H / 2 + 0.006)
    for i in range(len(secs) - 1):                      # the aisles' handrails
        a = (secs[i][1] + secs[i + 1][0]) / 2
        k0 = VOM_ROWS if any(v0 - 0.1 < a < v1 + 0.1 for v0, v1 in st.voms) else 0
        oa, ob = row_o(k0)[0] + 0.2, row_o(st.rows - 1)[1] - 0.2      # along the steps' slope (ROW_H / ROW_D)
        (x0, y0), (x1, y1) = st.p(a, oa), st.p(a, ob)
        b.beam(METAL, (x0, y0, tread(k0) + 0.9), (x1, y1, tread(k0) + 0.9 + (ob - oa) * ROW_H / ROW_D), 0.04)
    for v0, v1 in st.voms:                              # the vomitories: the floor, the mouth, the rails round them
        o1 = row_o(VOM_ROWS - 1)[1]
        st.span(b, FLOOR, v0 - 0.1, v1 + 0.1, 0.0, o1, 0.0, 0.01)
        st.span(glow, MOUTH, v0 + 0.15, v1 - 0.15, o1 - 0.02, o1, 0.0, 2.3)
        for a in (v0 - 0.08, v1 + 0.08):
            (x0, y0), (x1, y1) = st.p(a, 0.2), st.p(a, o1)
            b.beam(METAL, (x0, y0, STAND_FRONT_H + 0.95), (x1, y1, tread(VOM_ROWS - 1) + 0.95), 0.04)
        (x0, y0), (x1, y1) = st.p(v0 - 0.1, o1 + 0.05), st.p(v1 + 0.1, o1 + 0.05)
        b.beam(METAL, (x0, y0, tread(VOM_ROWS) + 0.9), (x1, y1, tread(VOM_ROWS) + 0.9), 0.04)
    o_back = row_o(st.rows - 1)[1]
    st.span(b, METAL, st.lo, st.hi, o_back - 0.04, o_back, tread(st.rows - 1) + 1.0, tread(st.rows - 1) + 1.04)


def spectator(crowd: Batch, g: random.Random, st: Stand, a: float, k: int, bias: str | None):
    """A spectator in seat a of row k: mostly dark, muted winter clothing; in a section that leans to one team, more
    of its colour (a jacket, a scarf, a hat); a few hold up a small flag in it."""
    team = bias if bias and g.random() < 0.3 else ("yellow", "red")[g.random() < 0.5] if g.random() < 0.05 else None
    coat = g.choice(TEAM_COATS[team]) if team and g.random() < 0.55 else g.choices(COATS, COAT_W)[0]
    hair = g.choice(HATS) if g.random() < 0.18 else g.choice(HAIR)
    if team and g.random() < 0.3:
        hair = TEAM_COATS[team][0]
    o0, _o1 = row_o(k)
    x, y = st.p(a + g.uniform(-0.03, 0.03), o0 + 0.47)
    f, z, lean = st.facing(), tread(k), g.uniform(-0.03, 0.02)
    seated(crowd, x, y, z, f, coat, g.choice(TROUSERS), g.choice(SKINS), hair, g.uniform(0.94, 1.06), lean)
    u = np.array((f[1], -f[0]))
    if team and coat not in TEAM_COATS[team] and g.random() < 0.5:   # a scarf round the neck
        crowd.loft(TEAM_COATS[team][0], (x, y), u, f, [(z + 0.99, 0, lean - 0.015, 0.155, 0.1),
                                                       (z + 1.08, 0, lean - 0.015, 0.085, 0.07)])
    if team and g.random() < 0.06:                      # a small flag on a stick
        p = np.array((x, y)) + 0.22 * u + 0.12 * np.array(f)
        crowd.beam(METAL, (*p, z + 0.75), (*p, z + 1.75), 0.015)
        q = p + 0.3 * u
        crowd.box(TEAM_COATS[team][0], ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, z + 1.6),
                  (abs(q[0] - p[0]) / 2 + 0.006, abs(q[1] - p[1]) / 2 + 0.006, 0.12))


def stands(b: Batch, crowd: Batch, glass: Batch, glow: Batch):
    """The four stands round the hall: the sides along the rink and its walkways (two vomitories each), the ends across
    the whole hall, round the corners (four each; the near one with the high camera's platform at its top)."""
    g = random.Random(23)
    side = (MID - RINK_Y - WALK, MID + RINK_Y + WALK)
    for s in (-1, 1):
        stand(Stand("x", s, RINK_X + WALK, *side, ROWS_SIDE, voms=(MID - 13.5, MID + 13.5)), b, crowd, glass, glow, g)
    for s in (-1, 1):
        cam = (-1.5, 1.5, ROWS_END - 3) if s < 0 else None
        stand(Stand("y", s, RINK_Y + WALK, -HALL_X + 0.2, HALL_X - 0.2, ROWS_END, voms=(-20.5, -7.4, 7.4, 20.5),
                    cam=cam), b, crowd, glass, glow, g)


# ------------------------------------------------------------------------------------------------ the hall
def hall(b: Batch, glow: Batch, lamps: Batch) -> str:
    """The hall's walls behind the stands (ribbon boards, a row of suites, panelled above), the ceiling, the trusses
    across the hall with rows of LED lamps over the rink, the end video boards."""
    X, Yn, Yf, H = HALL_X, HALL_YN, HALL_YF, ROOF_Z
    for s in (-1, 1):
        b.box(WALL, (s * (X + 0.2), MID, H / 2), (0.2, (Yf - Yn) / 2 + 0.4, H / 2))
    for y in (Yn - 0.2, Yf + 0.2):
        b.box(WALL, (0, y, H / 2), (X + 0.4, 0.2, H / 2))
    b.box(CEILING, (0, MID, H + 0.2), (X + 0.4, (Yf - Yn) / 2 + 0.4, 0.2), bottom=True)
    out = []
    zs = tread(ROWS_SIDE - 1) + 1.4                     # the ribbon boards over the stands, the suites, the panels
    ze = tread(ROWS_END - 1) + 1.4
    walls = [((X, Yn), (X, Yf), zs), ((-X, Yf), (-X, Yn), zs), ((-X, Yn), (X, Yn), ze), ((X, Yf), (-X, Yf), ze)]
    for (p0, p1, z) in walls:                           # each wall p0 -> p1 with the hall on its left
        length = math.dist(p0, p1)
        n = np.array([p1[1] - p0[1], -(p1[0] - p0[0])]) / length   # the right of p0 -> p1: towards the wall
        inner = lambda p, d=0.0: tuple(np.array(p) - n * d)   # noqa: E731
        right = tuple(round(float(v), 6) for v in (np.array(p0) - np.array(p1)) / length)   # seen from the hall
        mid = inner(((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2), 0.02)
        out.append(printed((mid[0], mid[1], z), (length / 2, 0.45), right,
                           "ribbon_y" if abs(p1[1] - p0[1]) > abs(p1[0] - p0[0]) else "ribbon_x"))
        end_wall = abs(p1[0] - p0[0]) > abs(p1[1] - p0[1])
        z0, z1 = z + 0.9, z + 3.1                        # the suites: dark glass, mullions, their lights
        runs = [(0.0, 0.5 - 5.4 / length), (0.5 + 5.4 / length, 1.0)] if end_wall else [(0.0, 1.0)]
        for t0, t1 in runs:
            q0 = inner(np.add(p0, t0 * np.subtract(p1, p0)), 0.03)
            q1 = inner(np.add(p0, t1 * np.subtract(p1, p0)), 0.03)
            b.wall(SUITE, q0, q1, z0, z1)
            glow.wall(SUITE_LIGHT, inner(q0, 0.01), inner(q1, 0.01), z1 - 0.12, z1 - 0.06)
            seg = math.dist(q0, q1)
            for t in np.arange(0.0, seg + 1e-6, 2.5):
                c = np.add(q0, t / seg * np.subtract(q1, q0))
                b.beam(METAL, (*inner(c, 0.04), z0), (*inner(c, 0.04), z1), 0.06)
            b.beam(METAL, (*inner(q0, 0.06), z0), (*inner(q1, 0.06), z0), 0.1)
        for i, t in enumerate(np.arange(0.0, length - 1e-6, 3.0)):   # the panels above, two greys in turn
            c0 = np.add(p0, t / length * np.subtract(p1, p0))
            c1 = np.add(p0, min(t + 3.0, length) / length * np.subtract(p1, p0))
            b.wall(PANELS[i % 2], inner(c0, 0.02), inner(c1, 0.02), z1 + 0.3, H)
        if end_wall:                                     # the video board over the end stand
            y, sy = p0[1], (1 if p0[1] < MID else -1)
            b.box(CAMERA, (0, y + sy * 0.15, z + 3.0), (5.3, 0.15, 1.85))
            out.append(printed((0, y + sy * 0.31, z + 3.0), (5.0, 1.6), (-sy, 0), "video"))
    trusses(b, lamps)
    return "".join(out)


def trusses(b: Batch, lamps: Batch):
    """Trusses across the hall every 6 m (two chords and a zig-zag web), a lamp bar between two, and the LED lamps
    under both over the rink every 2.4 m: dark housings, their faces glowing down."""
    X, (zb, zt) = HALL_X, TRUSS_Z
    for y in MID + 6.0 * np.arange(-5, 6):
        b.beam(TRUSS, (-X, y, zt), (X, y, zt), 0.16)
        b.beam(TRUSS, (-X, y, zb), (X, y, zb), 0.16)
        xs = np.arange(-X, X + 1e-6, 2.0)
        for x0, x1 in zip(xs, xs[1:]):
            up = int(round((x0 + X) / 2)) % 2 == 0      # the web: up and down in turn
            b.beam(TRUSS, (x0, y, zb if up else zt), (x1, y, zt if up else zb), 0.07)
        for yl in (y, y + 3.0) if y < MID + 29 else (y,):
            if yl != y:
                b.beam(TRUSS, (-RINK_X, yl, zb + 0.1), (RINK_X, yl, zb + 0.1), 0.1)
            for x in np.arange(-12.0, 12.01, 2.4):
                b.box(HOUSING, (x, yl, LAMP_Z + 0.12), (0.3, 0.22, 0.14))
                lamps.rect(LAMP, x - 0.26, x + 0.26, yl - 0.18, yl + 0.18, LAMP_Z - 0.025, down=True)
    for x in (-7.5, 7.5):                                # the catwalks along the hall
        b.span(TRUSS, x - 0.5, x + 0.5, MID - 31, MID + 31, zb - 0.05, zb + 0.02)
        for s in (-1, 1):
            b.beam(METAL, (x + s * 0.5, MID - 31, zb + 1.0), (x + s * 0.5, MID + 31, zb + 1.0), 0.04)


def centre_scoreboard() -> str:
    """The centre-hung scoreboard over the middle of the rink: a dark box, its four faces lit (scene/cube.png)."""
    x, y, z, hx, hy, hz = 0.0, MID, 15.5, 2.4, 2.4, 1.3
    out = [f'<geom type="box" pos="{x} {y} {z}" size="{hx} {hy} {hz}" rgba="0.05 0.05 0.06 1" {VIS}/>',
           f'<geom type="box" pos="{x} {y} {z + hz + 0.15}" size="{hx * 0.8} {hy * 0.8} 0.15" rgba="0.12 0.12 0.13 1" '
           f'{VIS}/>',
           f'<geom type="box" pos="{x} {y} {z - hz - 0.1}" size="{hx * 0.9} {hy * 0.9} 0.1" rgba="0.12 0.12 0.13 1" '
           f'{VIS}/>']
    for (nx, ny), right in (((0, -1), (1, 0)), ((0, 1), (-1, 0)), ((-1, 0), (0, -1)), ((1, 0), (0, 1))):
        out.append(printed((x + nx * (hx + 0.003), y + ny * (hy + 0.003), z), (hx - 0.08, hz - 0.08), right, "cube"))
    for sx in (-1, 1):
        out.append(f'<geom type="box" pos="{x + sx * 1.5} {y} {(z + hz + 0.3 + TRUSS_Z[0]) / 2}" '
                   f'size="0.02 0.02 {(TRUSS_Z[0] - z - hz - 0.3) / 2}" rgba="{TRUSS}" {VIS}/>')
    return "".join(out)


# ------------------------------------------------------------------------------------------------ officials, TV
def sheet_scoreboards(b: Batch) -> str:
    """A scoreboard hung over each end of every sheet, both faces lit (scene/sheetboard_<letter>.png: the players see
    one down the sheet, the end stand the other): a dark frame on two cables up to the trusses; its bottom above the
    hack camera (5 m: it looks down)."""
    out = []
    (hw, hh), z = SCORE_HALF, SCORE_Z
    for k, letter in zip(SHEETS, LETTERS):
        x = k * PITCH
        for y, s in ((NEAR_END - 1.0, 1), (FAR_END + 1.0, -1)):
            b.box(CAMERA, (x, y, z), (hw + 0.08, 0.11, hh + 0.08))
            for side in (s, -s):
                out.append(printed((x, y + side * 0.115, z), (hw, hh), (-side, 0), f"sheetboard_{letter}"))
            for sx in (-1, 1):
                b.beam(METAL, (x + sx * hw * 0.7, y, z + hh + 0.08), (x + sx * hw * 0.7, y, TRUSS_Z[0]), 0.015)
    return "".join(out)


def tv_camera(b: Batch, crowd: Batch, x, y, z, f, lens_z, operator=True):
    """A broadcast camera on a pedestal standing on z at (x, y), looking along f (unit (fx, fy)) from lens_z: its
    body, the long lens, the viewfinder, the pan bars; its operator behind it."""
    f, u = np.array(f, float), np.array((f[1], -f[0]))
    p = np.array((x, y))
    b.beam(CAMERA, (*p, z), (*p, lens_z - 0.16), 0.12)
    for a in (0, 2.1, 4.2):                              # the pedestal's feet
        d = np.cos(a) * u + np.sin(a) * f
        b.beam(CAMERA, (*p, z + 0.25), (*(p + 0.45 * d), z + 0.02), 0.04)
    b.loft(CAMERA, p - 0.1 * f, u, f, [(lens_z - 0.16, 0, 0, 0.12, 0.3), (lens_z + 0.16, 0, 0, 0.12, 0.3)])
    b.loft(LENS, p + 0.4 * f, u, f, [(lens_z - 0.1, 0, 0, 0.1, 0.22), (lens_z + 0.1, 0, 0, 0.1, 0.22)])
    b.loft(CAMERA, p - 0.25 * f + 0.1 * u, u, f, [(lens_z + 0.16, 0, 0, 0.05, 0.08), (lens_z + 0.3, 0, 0, 0.07, 0.08)])
    for s in (-1, 1):
        q = p - 0.3 * f + s * 0.12 * u
        b.beam(METAL, (*q, lens_z - 0.1), (*(q - 0.5 * f + s * 0.15 * u), lens_z - 0.25), 0.03)
    if operator:
        q = p - 0.85 * f
        standing(crowd, q[0], q[1], z, tuple(f), STAFF[1], STAFF[1], SKINS[1], HAIR[1])
        crowd.loft(CAMERA, q, u, f, [(z + 1.69, 0, 0.0, 0.085, 0.03), (z + 1.73, 0, 0.0, 0.085, 0.03)])  # headset


def broadcast(b: Batch, crowd: Batch):
    """The broadcast positions: the camera platforms behind both ends of sheet C (the near one's camera where
    sport.toml's [broadcast] camera stands, its back to the hack camera), the rail camera along the right side, the
    high camera on its platform at the top of the near end stand, the overhead cameras over both houses of sheet C
    (the far one's housing just above the players' house camera, behind it)."""
    for (x, y), s, h in ((NEAR_PLATFORM, 1, 0.9), (FAR_PLATFORM, -1, 0.6)):
        b.box(PLATFORM, (x, y, h / 2), (0.95, 0.75, h / 2))
        b.box(FASCIA, (x, y + s * 0.751, h / 2), (0.95, 0.002, h / 2))
        for sx in (-1, 1):                               # the rails round its back
            b.beam(METAL, (x + sx * 0.93, y - s * 0.73, h), (x + sx * 0.93, y - s * 0.73, h + 1.0), 0.04)
        b.beam(METAL, (x - 0.93, y - s * 0.73, h + 1.0), (x + 0.93, y - s * 0.73, h + 1.0), 0.04)
        tv_camera(b, crowd, x, y + s * 0.15, h, (0, s), h + 1.5)
    b.span(METAL, RAIL_X - 0.24, RAIL_X - 0.2, NEAR_END + 1.0, FAR_END - 1.0, 0.0, 0.05)    # the rail camera
    b.span(METAL, RAIL_X + 0.2, RAIL_X + 0.24, NEAR_END + 1.0, FAR_END - 1.0, 0.0, 0.05)
    for y in np.arange(NEAR_END + 1.2, FAR_END - 1.0, 1.2):
        b.span(PLATFORM, RAIL_X - 0.32, RAIL_X + 0.32, y - 0.05, y + 0.05, 0.0, 0.03)
    b.box(PLATFORM, (RAIL_X, 26.0, 0.2), (0.33, 0.5, 0.15))
    tv_camera(b, crowd, RAIL_X, 26.0, 0.35, (-1, 0), 1.75, operator=False)
    standing(crowd, RAIL_X + 0.15, 27.0, 0.0, (-1, 0), STAFF[1], STAFF[1], SKINS[2], HAIR[0])
    o0 = row_o(ROWS_END - 3)[0]                          # the high camera: a platform over the top rows
    y0, y1 = MID - RINK_Y - WALK - o0, MID - RINK_Y - WALK - row_o(ROWS_END - 1)[1]
    deck = tread(ROWS_END - 1) + 0.1
    b.span(PLATFORM, -1.5, 1.5, y1, y0, tread(ROWS_END - 3), deck)
    b.beam(METAL, (-1.5, y0, deck + 1.0), (1.5, y0, deck + 1.0), 0.04)
    tv_camera(b, crowd, 0.0, y0 - 0.9, deck, (0, 1), deck + 1.6)
    for y in (HOUSE_CAM_Y, 2 * MID - HOUSE_CAM_Y):       # the overhead cameras (housings above 20 m)
        b.box(CAMERA, (0, y, 20.35), (0.2, 0.25, 0.25))
        b.beam(METAL, (0, y, 20.6), (0, y, TRUSS_Z[0]), 0.05)


def officials(b: Batch, crowd: Batch, glow: Batch) -> str:
    """The officials' timing table at the near end (left): a low stage, a white table with a navy skirt, three
    officials facing the sheets with their monitors, a time clock facing the ice (scene/clock.png)."""
    x0, x1, y = -11.0, -6.6, -7.3
    b.span(PLATFORM, x0 - 0.4, x1 + 0.4, y - 1.4, y + 0.6, 0.0, 0.25)
    b.span(TABLE, x0, x1, y - 0.1, y + 0.5, 0.96, 1.0)
    b.span(FASCIA, x0, x1, y + 0.48, y + 0.5, 0.25, 0.96)
    b.span(KICK, x0, x1, y + 0.501, y + 0.505, 0.85, 0.9)
    for i, x in enumerate(np.linspace(x0 + 0.7, x1 - 0.7, 3)):
        seated(crowd, x, y - 0.55, 0.25, (0, 1), STAFF[0], STAFF[1], SKINS[i % 3], HAIR[(2 * i) % 5])
        b.span(CAMERA, x - 0.26, x + 0.26, y + 0.12, y + 0.16, 1.02, 1.36)
        glow.quad(SCREEN, [(x - 0.24, y + 0.115, 1.04), (x + 0.24, y + 0.115, 1.04), (x + 0.24, y + 0.115, 1.34),
                           (x - 0.24, y + 0.115, 1.34)])          # facing the official
    b.span(CAMERA, x1 - 0.5, x1 - 0.1, y + 0.3, y + 0.42, 1.0, 1.2)            # the time clock
    return printed((x1 - 0.3, y + 0.425, 1.1), (0.18, 0.07), (-1, 0), "clock")


# ------------------------------------------------------------------------------------------------ the scene parts
@functools.lru_cache(maxsize=1)
def build() -> tuple[str, str]:
    """(<asset> body, <worldbody> body) of the arena (the ice's material: assets())."""
    marks, decor, floor, crowd, glass, glow, lamps = Batch(), Batch(), Batch(), Batch(), Batch(), Batch(), Batch()
    for k in NEIGHBOURS:
        sheet_marks(marks, k * PITCH)
        hacks(marks, k * PITCH)
    hacks(marks, 0.0, ends=(FAR_HACK,))                         # the match's near hack: the robot's start, drawn bare
    prints = dividers(decor) + rink(decor, floor) + sheet_scoreboards(decor)
    stands(decor, crowd, glass, glow)
    prints += hall(decor, glow, lamps)
    broadcast(decor, crowd)
    prints += officials(decor, crowd, glow)
    shiny = (BOARD, CAP, METAL, LENS, TABLE, SUITE)

    def look(c):
        return ('specular="0.15" shininess="0.3"' if c in (PAD, PAD_TOP) else       # the dividers: as the house
                'specular="0.3" shininess="0.5"' if c in shiny else                  # camera saw them before
                'emission="0.35" specular="0"' if c in (WALL, CEILING) + PANELS else None)   # lit by the ice
    parts = [marks.xml("marks"), floor.xml("floor"), decor.xml("decor", look),
             crowd.xml("crowd"), glass.xml("glass", lambda c: 'specular="0.6" shininess="0.9"'),
             glow.xml("glow", lambda c: 'emission="0.9" specular="0"'),
             lamps.xml("lamp", lambda c: 'emission="1" specular="0"')]
    tex = [("ice", "ice.png"), ("boards", "boards.png"), ("video", "video.png"), ("cube", "cube.png"),
           ("ribbon", "ribbon.png"), ("clock", "clock.png")]
    tex += [(f"{n}_{c}", f"{n}_{c}.png") for n in ("endboard", "sheetboard") for c in LETTERS]
    mats = [f'<material name="boards_x" texture="boards" texrepeat="{2 * (RINK_X - CORNER) / BOARD_REPEAT:.4f} 1" '
            'specular="0.25" shininess="0.4"/>',
            f'<material name="boards_y" texture="boards" texrepeat="{2 * (RINK_Y - CORNER) / BOARD_REPEAT:.4f} 1" '
            'specular="0.25" shininess="0.4"/>',
            '<material name="video" texture="video" texrepeat="1 1" emission="0.75" specular="0"/>',
            '<material name="cube" texture="cube" texrepeat="1 1" emission="0.7" specular="0"/>',
            '<material name="clock" texture="clock" texrepeat="1 1" emission="0.8" specular="0"/>',
            f'<material name="ribbon_y" texture="ribbon" texrepeat="{(HALL_YF - HALL_YN) / 16:.4f} 1" emission="0.7" '
            'specular="0"/>',
            f'<material name="ribbon_x" texture="ribbon" texrepeat="{2 * HALL_X / 16:.4f} 1" emission="0.7" '
            'specular="0"/>']
    mats += [f'<material name="endboard_{c}" texture="endboard_{c}" texrepeat="1 1" specular="0.15"/>'
             f'<material name="sheetboard_{c}" texture="sheetboard_{c}" texrepeat="1 1" emission="0.75" specular="0"/>'
             for c in LETTERS]
    assets = ("".join(f'<texture name="{n}" type="2d" file="{os.path.join(TEX, f)}"/>' for n, f in tex)
              + "".join(mats) + "".join(a for a, _ in parts))
    body = (f'<geom name="ice" type="box" pos="0 {MID} -0.01" size="{RINK_X} {RINK_Y} 0.01" material="ice" {VIS}/>'
            + "".join(g for _, g in parts) + prints + centre_scoreboard())
    return assets, body


def assets(spectators: bool = False) -> str:
    """The arena's assets; the ice reflects (REFLECTANCE) in the spectators' scene only."""
    ice = (f'<material name="ice" texture="ice" texuniform="true" texrepeat="0.5 0.5" rgba="{ICE}" specular="0.3" '
           f'shininess="0.8"' + (f' reflectance="{REFLECTANCE}"' if spectators else "") + '/>')
    return ice + build()[0]


def worldbody() -> str:
    return build()[1]


def lights() -> str:
    """The hall's light: a key from above (the lamp rows, slightly from the near end) and a dim fill. No shadow maps
    (a CPU renderer would draw the scene again for each)."""
    return ('<light directional="true" pos="0 21 25" dir="0.08 0.22 -1" diffuse="0.5 0.5 0.5" specular="0.3 0.3 0.3" '
            'castshadow="false"/>'
            '<light directional="true" pos="0 21 25" dir="-0.3 -0.35 -1" diffuse="0.16 0.16 0.17" specular="0 0 0" '
            'castshadow="false"/>')
