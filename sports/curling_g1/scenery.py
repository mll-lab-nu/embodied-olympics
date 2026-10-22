"""The arena round the match's sheet (MJCF for drawing only: every geom here is in the world body with contype =
conaffinity = 0; render.scene_xml adds it). A World Curling hall: five sheets side by side (the match's in the middle;
the others empty, with their own houses, lines and hacks), padded dividers and end boards printed with the sport's
name, pebbled ice over the whole rink inside its dasher boards (sport-name panels), stands with spectators on four
sides, a dark roof with rows of lamps over the dividers and a centre-hung scoreboard. The only text is "CURLING".

The players' cameras (render.CAMERAS) keep their poses; what they see: the house camera looks straight down from 20 m,
so nothing hangs between it and the sheet (the lamps hang over the dividers 14 m up, the scoreboard over mid-rink, the
trusses above 20 m); in its image the sheet stays neutral white, so the granite's bluish grey is the only grey there
(the camera-only reference finds the stones by it: builtin_players.perceive), and the dividers and the next sheets' ice
lie beyond the sheet's sides. The hack camera sees the far end: the end board, the rink boards, the first rows of the
far stand. Many small parts are batched into one mesh per colour (a CPU renderer pays per geom). Run as a script, it
writes the textures (scene/*.png)."""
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
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"     # write_textures only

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
NEIGHBOURS = (-2, -1, 1, 2)                      # the other sheets, x = k * PITCH
DIVIDERS = tuple(s * (C.HALF_W + DIV / 2 + k * PITCH) for k in range(3) for s in (-1, 1))
MID = (NEAR_TEE + FAR_TEE) / 2                   # the rink's middle (y)
RINK_X, RINK_Y, CORNER = 13.0, 30.5, 7.0         # m: the rink inside its boards: half width, half length, corner radius
BOARD_H, BOARD_T = 1.07, 0.12                    # m: the dasher boards
WALK = 1.6                                       # m: the walkway between the boards and the stands
ROWS_SIDE, ROWS_END = 16, 12                     # rows of seats
ROW_D, ROW_H, SEAT_W = 0.8, 0.4, 0.52            # m: a row's depth and rise, a seat's width
SECTION, AISLE = 7.5, 1.1                        # m: a block of seats, the aisle between two
HALL_X = RINK_X + WALK + 0.4 + ROW_D * ROWS_SIDE  # m: the side walls (behind the side stands' last row)
HALL_YN = MID - RINK_Y - WALK - 0.4 - ROW_D * ROWS_END   # m: the end walls
HALL_YF = MID + RINK_Y + WALK + 0.4 + ROW_D * ROWS_END
STAND_FRONT_H = 1.3                              # m: the stands' front wall (the first row's top)
ROOF_Z = 26.0                                    # m: above the house camera (20 m)
LAMP_Z = 14.0                                    # m: the lamp rows over the dividers

ICE = "0.975 0.976 0.978 1"                      # neutral white: never the granite's bluish grey
REFLECTANCE = 0.1                                # the spectators' scene only (a CPU renderer draws the scene twice)
BLUE, RED, WHITE, LINE = "0.03 0.26 0.66 1", "0.78 0.05 0.08 1", "0.97 0.97 0.97 1", "0.07 0.07 0.07 1"
PAD, PAD_TOP, RUBBER = "0.06 0.09 0.22 1", "0.2 0.27 0.46 1", "0.05 0.05 0.055 1"
BOARD, RAIL, KICK = "0.93 0.94 0.95 1", "0.06 0.16 0.42 1", "0.06 0.09 0.22 1"
FLOOR, STEP, WALL, ROOF, TRUSS = ("0.11 0.11 0.12 1", "0.16 0.16 0.18 1", "0.075 0.078 0.09 1", "0.04 0.04 0.045 1",
                                  "0.3 0.31 0.34 1")
SEATS = ("0.1 0.17 0.4 1", "0.5 0.08 0.1 1")     # the sections' seats
LAMP = "1 0.98 0.93 1"
SHIRTS = ("0.1 0.14 0.32 1", "0.66 0.67 0.69 1", "0.48 0.09 0.11 1", "0.07 0.07 0.08 1", "0.14 0.3 0.19 1",
          "0.28 0.4 0.56 1", "0.58 0.47 0.15 1", "0.28 0.18 0.33 1", "0.38 0.38 0.4 1", "0.62 0.28 0.12 1",
          "0.18 0.24 0.38 1", "0.56 0.49 0.4 1")      # muted: the stands are lit less than the ice
SKINS = ("0.74 0.58 0.47 1", "0.52 0.37 0.27 1", "0.64 0.48 0.37 1", "0.34 0.24 0.17 1")
HAIR = ("0.08 0.06 0.05 1", "0.26 0.18 0.11 1", "0.5 0.41 0.27 1", "0.2 0.2 0.2 1", "0.62 0.62 0.6 1")
FLAGS = (("0.75 0.1 0.14 1", "0.9 0.9 0.9 1"), ("0.1 0.24 0.58 1", "0.9 0.76 0.1 1"),
         ("0.1 0.42 0.24 1", "0.9 0.9 0.9 1"))


CORNERS = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)],
                   float)
SIDES = [(4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
BOTTOM = [(0, 2, 1), (0, 3, 2)]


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

    def box(self, colour, centre, half, bottom=False):
        """An upright box (its bottom face only if asked: most stand on something)."""
        self.add(colour, np.asarray(centre, float) + CORNERS * np.asarray(half, float),
                 SIDES + (BOTTOM if bottom else []))

    def slab(self, colour, p0, p1, width, z0, z1):
        """A box of `width` from p0 to p1 (x, y) between heights z0 and z1, any direction."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        n = np.array([-d[1], d[0]]) * width / 2
        q = [p0 - n, p1 - n, p1 + n, p0 + n]
        self.add(colour, [(x, y, z0) for x, y in q] + [(x, y, z1) for x, y in q], SIDES)

    def rect(self, colour, x0, x1, y0, y1, z):
        """A flat rectangle facing up."""
        self.add(colour, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2), (0, 2, 3)])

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
    faces towards the ice printed (scene/endboard.png)."""
    out = []
    y0, y1 = NEAR_END - 0.05, FAR_END + 0.05
    for x in DIVIDERS:
        b.box(PAD, (x, (y0 + y1) / 2, 0.05), (DIV / 2, (y1 - y0) / 2, 0.05))
        b.box(PAD_TOP, (x, (y0 + y1) / 2, 0.104), (DIV / 2, (y1 - y0) / 2, 0.004))
    for k in (-2, -1, 0, 1, 2):
        x = k * PITCH
        for y, s in ((NEAR_END, 1), (FAR_END, -1)):
            b.box(PAD, (x, y, 0.14), (C.HALF_W, 0.05, 0.14))
            b.box(PAD_TOP, (x, y, 0.284), (C.HALF_W, 0.05, 0.004))
            out.append(printed((x, y + s * 0.0515, 0.14), (C.HALF_W - 0.05, 0.12), (-s, 0), "endboard"))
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
    """The dasher boards round the rink (white, a navy top rail and kick plate; the straight parts printed with
    panels, scene/boards.png), the corners' ice covered outside the boards, the walkway's floor to the stands."""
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
        b.slab(RAIL, a, c, BOARD_T + 0.04, BOARD_H, BOARD_H + 0.05)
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
def spectator(b: Batch, g: random.Random, x, y, top, facing):
    """A seated spectator at (x, y) on a row `top` high, facing the ice along `facing` (unit (fx, fy)): a shirt, a
    head, hair or a cap; some cheer with their arms up, a few wave a flag."""
    fx, fy = facing
    side = (abs(fy), abs(fx))                                  # the shoulders' axis (x or y)
    shirt, skin = g.choice(SHIRTS), g.choice(SKINS)
    w, d = 0.17, 0.11
    b.box(shirt, (x, y, top + 0.29), (w * side[0] + d * abs(fx), w * side[1] + d * abs(fy), 0.27))
    b.box(skin, (x + 0.01 * fx, y + 0.01 * fy, top + 0.68), (0.08, 0.08, 0.1))
    b.box(g.choice(HAIR) if g.random() < 0.75 else g.choice(SHIRTS), (x - 0.01 * fx, y - 0.01 * fy, top + 0.79),
          (0.085, 0.085, 0.025))
    r = g.random()
    if r < 0.12:                                               # cheering
        for s in (-1, 1):
            ax, ay = x + s * 0.2 * side[0], y + s * 0.2 * side[1]
            b.box(shirt, (ax, ay, top + 0.66), (0.035, 0.035, 0.2))
            b.box(skin, (ax, ay, top + 0.9), (0.04, 0.04, 0.04))
    elif r < 0.15:                                             # a flag
        ax, ay = x + 0.22 * side[0], y + 0.22 * side[1]
        b.box(TRUSS, (ax, ay, top + 0.9), (0.008, 0.008, 0.45))
        c1, c2 = g.choice(FLAGS)
        for k, c in enumerate((c1, c2)):
            b.box(c, (ax + (0.2 * side[0]), ay + (0.2 * side[1]), top + 1.22 - 0.1 * k),
                  (0.2 * side[0] + 0.004, 0.2 * side[1] + 0.004, 0.05))


def sections(lo, hi):
    """The seat blocks between lo and hi: SECTION long, an aisle (AISLE) between two."""
    n = max(1, round((hi - lo + AISLE) / (SECTION + AISLE)))
    w = (hi - lo - (n - 1) * AISLE) / n
    return [(lo + k * (w + AISLE), lo + k * (w + AISLE) + w) for k in range(n)]


def stands(b: Batch, crowd: Batch):
    """Rows of seats behind the walkway on the four sides (the sides from the rink's straight boards, the ends across
    the rink), a spectator on most seats; their backs and the walls behind them up to the roof."""
    g = random.Random(23)
    X0, Y0n, Y0f = RINK_X + WALK, MID - RINK_Y - WALK, MID + RINK_Y + WALK
    side_y = (MID - RINK_Y + 2.0, MID + RINK_Y - 2.0)
    end_x = (-RINK_X + 1.0, RINK_X - 1.0)
    for s in (-1, 1):                                          # the long sides (x)
        b.box(WALL, (s * (X0 + 0.1), MID, STAND_FRONT_H / 2), (0.1, (side_y[1] - side_y[0]) / 2, STAND_FRONT_H / 2))
        b.box(RAIL, (s * (X0 + 0.1), MID, STAND_FRONT_H + 0.03), (0.12, (side_y[1] - side_y[0]) / 2, 0.03))
        for k in range(ROWS_SIDE):
            x, top = s * (X0 + 0.2 + ROW_D * (k + 0.5)), STAND_FRONT_H + ROW_H * k
            b.box(STEP, (x, MID, top / 2), (ROW_D / 2, (side_y[1] - side_y[0]) / 2, top / 2))
            for y0, y1 in sections(*side_y):                  # the seat backs, a band per section
                b.box(SEATS[int(round((y0 - side_y[0]) / SECTION)) % 2], (x + s * 0.3, (y0 + y1) / 2, top + 0.25),
                      (0.04, (y1 - y0) / 2, 0.25))
                for y in np.arange(y0 + SEAT_W / 2, y1 - SEAT_W / 2 + 1e-6, SEAT_W):
                    if g.random() < 0.82:
                        spectator(crowd, g, x + s * 0.12, y, top, (-s, 0))
    for s, y0 in ((-1, Y0n), (1, Y0f)):                        # the ends (y)
        b.box(WALL, (0, y0 + s * 0.1, STAND_FRONT_H / 2), ((end_x[1] - end_x[0]) / 2 + 0.5, 0.1, STAND_FRONT_H / 2))
        b.box(RAIL, (0, y0 + s * 0.1, STAND_FRONT_H + 0.03), ((end_x[1] - end_x[0]) / 2 + 0.5, 0.12, 0.03))
        for k in range(ROWS_END):
            y, top = y0 + s * (0.2 + ROW_D * (k + 0.5)), STAND_FRONT_H + ROW_H * k
            b.box(STEP, (0, y, top / 2), ((end_x[1] - end_x[0]) / 2 + 0.5, ROW_D / 2, top / 2))
            for x0, x1 in sections(*end_x):
                b.box(SEATS[1 - int(round((x0 - end_x[0]) / SECTION)) % 2], ((x0 + x1) / 2, y + s * 0.3, top + 0.25),
                      ((x1 - x0) / 2, 0.04, 0.25))
                for x in np.arange(x0 + SEAT_W / 2, x1 - SEAT_W / 2 + 1e-6, SEAT_W):
                    if g.random() < 0.82:
                        spectator(crowd, g, x, y + s * 0.12, top, (0, -s))


def hall(b: Batch, lamps: Batch) -> str:
    """The hall's walls behind the stands, its corners, the roof with its trusses, the lamp rows over the dividers and
    a glowing ribbon board over the stands (scene/ribbon.png)."""
    X, Yn, Yf, H = HALL_X, HALL_YN, HALL_YF, ROOF_Z
    for s in (-1, 1):
        b.box(WALL, (s * (X + 0.2), MID, H / 2), (0.2, (Yf - Yn) / 2 + 0.4, H / 2))
    for y in (Yn - 0.2, Yf + 0.2):
        b.box(WALL, (0, y, H / 2), (X + 0.4, 0.2, H / 2))
    b.box(ROOF, (0, MID, H + 0.2), (X + 0.4, (Yf - Yn) / 2 + 0.4, 0.2))
    h = STAND_FRONT_H + ROW_H * ROWS_SIDE                      # the corners between the side and end stands
    for sx in (-1, 1):
        for y0, y1 in ((Yn, MID - RINK_Y + 2.0), (MID + RINK_Y - 2.0, Yf)):
            b.box(WALL, (sx * (RINK_X - 0.5 + X) / 2, (y0 + y1) / 2, h / 2),
                  ((X - RINK_X + 0.5) / 2, (y1 - y0) / 2, h / 2))
    for x in np.arange(-X + 3, X - 2, 6.0):                     # trusses across, above the house camera
        b.box(TRUSS, (x, MID, H - 1.6), (0.15, (Yf - Yn) / 2, 0.15))
        b.box(TRUSS, (x, MID, H - 3.0), (0.08, (Yf - Yn) / 2, 0.08))
    for y in np.arange(Yn + 4, Yf - 2, 8.0):
        b.box(TRUSS, (0, y, H - 2.3), (X, 0.1, 0.1))
    for x in DIVIDERS:                                          # the lamp rows, 14 m over the dividers
        b.box(TRUSS, (x, MID, LAMP_Z + 0.25), (0.06, RINK_Y - 3.0, 0.06))
        for y in np.arange(MID - RINK_Y + 4.0, MID + RINK_Y - 3.9, 3.0):
            b.box(TRUSS, (x, y, LAMP_Z + 0.1), (0.32, 0.32, 0.08))
            lamps.box(LAMP, (x, y, LAMP_Z), (0.28, 0.28, 0.03), bottom=True)
    out = []
    z = STAND_FRONT_H + ROW_H * ROWS_SIDE + 1.0                 # the ribbon boards over the stands
    for s in (-1, 1):
        out.append(printed((s * (X - 0.005), MID, z), ((Yf - Yn) / 2, 0.45), (0, -s), "ribbon_y"))
    ze = STAND_FRONT_H + ROW_H * ROWS_END + 1.0
    for y, s in ((Yn + 0.005, 1), (Yf - 0.005, -1)):
        out.append(printed((0, y, ze), (X, 0.45), (-s, 0), "ribbon_x"))
        b.box(TRUSS, (0, y + s * 0.03, ze + 2.25), (5.25, 0.03, 1.8))              # the video boards over the ends
        out.append(printed((0, y + s * 0.07, ze + 2.25), (5.0, 1.6), (-s, 0), "scoreboard"))
    return "".join(out)


def scoreboard() -> str:
    """The centre-hung scoreboard over the middle of the rink: a dark box, the sport's name on its four faces
    (scene/scoreboard.png), lit."""
    x, y, z, hx, hy, hz = 0.0, MID, 15.5, 2.4, 2.4, 1.3
    out = [f'<geom type="box" pos="{x} {y} {z}" size="{hx} {hy} {hz}" rgba="0.05 0.05 0.06 1" {VIS}/>',
           f'<geom type="box" pos="{x} {y} {z + hz + 0.15}" size="{hx * 0.8} {hy * 0.8} 0.15" rgba="0.12 0.12 0.13 1" '
           f'{VIS}/>',
           f'<geom type="box" pos="{x} {y} {z - hz - 0.1}" size="{hx * 0.9} {hy * 0.9} 0.1" rgba="0.12 0.12 0.13 1" '
           f'{VIS}/>']
    for (nx, ny), right in (((0, -1), (1, 0)), ((0, 1), (-1, 0)), ((-1, 0), (0, -1)), ((1, 0), (0, 1))):
        out.append(printed((x + nx * (hx + 0.003), y + ny * (hy + 0.003), z), (hx - 0.08, hz - 0.08), right,
                           "scoreboard"))
    out.append(f'<geom type="box" pos="{x} {y} {(z + hz + 0.3 + ROOF_Z - 1.6) / 2}" '
               f'size="0.03 0.03 {(ROOF_Z - 1.6 - z - hz - 0.3) / 2}" rgba="{TRUSS}" {VIS}/>')
    return "".join(out)


# ------------------------------------------------------------------------------------------------ the scene parts
@functools.lru_cache(maxsize=1)
def build() -> tuple[str, str]:
    """(<asset> body, <worldbody> body) of the arena (the ice's material: assets())."""
    marks, decor, floor, crowd, lamps = Batch(), Batch(), Batch(), Batch(), Batch()
    for k in NEIGHBOURS:
        sheet_marks(marks, k * PITCH)
        hacks(marks, k * PITCH)
    hacks(marks, 0.0, ends=(FAR_HACK,))                         # the match's near hack: the robot's start, drawn bare
    prints = dividers(decor) + rink(decor, floor)
    stands(decor, crowd)
    prints += hall(decor, lamps)
    parts = [marks.xml("marks"), floor.xml("floor"), decor.xml("decor", lambda c: 'specular="0.15" shininess="0.3"'
                                                                 if c in (BOARD, PAD, PAD_TOP, RAIL) else None),
             crowd.xml("crowd"), lamps.xml("lamp", lambda c: 'emission="1" specular="0"')]
    tex = (f'<texture name="ice" type="2d" file="{os.path.join(TEX, "ice.png")}"/>'
           f'<texture name="boards" type="2d" file="{os.path.join(TEX, "boards.png")}"/>'
           f'<material name="boards_x" texture="boards" texrepeat="{2 * (RINK_X - CORNER) / 12:.4f} 1" specular="0.2"/>'
           f'<material name="boards_y" texture="boards" texrepeat="{2 * (RINK_Y - CORNER) / 12:.4f} 1" specular="0.2"/>'
           f'<texture name="endboard" type="2d" file="{os.path.join(TEX, "endboard.png")}"/>'
           f'<material name="endboard" texture="endboard" texrepeat="1 1" specular="0.1"/>'
           f'<texture name="scoreboard" type="2d" file="{os.path.join(TEX, "scoreboard.png")}"/>'
           f'<material name="scoreboard" texture="scoreboard" texrepeat="1 1" emission="0.6" specular="0"/>'
           f'<texture name="ribbon" type="2d" file="{os.path.join(TEX, "ribbon.png")}"/>'
           f'<material name="ribbon_y" texture="ribbon" texrepeat="{(HALL_YF - HALL_YN) / 16:.4f} 1" emission="0.7" '
           f'specular="0"/><material name="ribbon_x" texture="ribbon" texrepeat="{2 * HALL_X / 16:.4f} 1" '
           f'emission="0.7" specular="0"/>')
    assets = tex + "".join(a for a, _ in parts)
    body = (f'<geom name="ice" type="box" pos="0 {MID} -0.01" size="{RINK_X} {RINK_Y} 0.01" material="ice" {VIS}/>'
            + "".join(g for _, g in parts) + prints + scoreboard())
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


# ------------------------------------------------------------------------------------------------ textures
def _fit(draw, text, width, size):
    from PIL import ImageFont
    while True:                                        # the largest font that fits
        font = ImageFont.truetype(FONT, size)
        w = draw.textlength(text, font=font)
        if w <= width:
            return font, w
        size -= 2


def stone_icon(d, cx, cy, r, body, handle):
    """A curling stone seen from the side, drawn flat (the boards' panels): the granite body with its striking band,
    the handle's post and its bar."""
    d.rounded_rectangle([cx - r, cy - 0.3 * r, cx + r, cy + 0.5 * r], radius=0.28 * r, fill=body)
    d.rectangle([cx - r, cy + 0.04 * r, cx + r, cy + 0.14 * r], fill=tuple(c // 2 for c in body))
    d.rectangle([cx - 0.1 * r, cy - 0.55 * r, cx + 0.1 * r, cy - 0.28 * r], fill=handle)
    d.rounded_rectangle([cx - 0.3 * r, cy - 0.72 * r, cx + 0.72 * r, cy - 0.52 * r], radius=0.1 * r, fill=handle)


def write_textures() -> None:
    """scene/ice.png (the pebble, neutral grey levels), scene/boards.png (the dasher boards' panels), scene/endboard.png
    (the end boards' print), scene/scoreboard.png (its faces) and scene/ribbon.png (the ribbon boards)."""
    from PIL import Image, ImageDraw
    os.makedirs(TEX, exist_ok=True)
    g = np.random.default_rng(5)
    n = 512                                            # 2 m of ice: 4 mm a texel

    def noise(scale):                                  # tileable: white noise low-passed in the frequency domain
        f = np.fft.fft2(g.normal(size=(n, n)))
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
        v = np.real(np.fft.ifft2(f * np.exp(-(k * scale) ** 2)))
        return v / v.std()
    pebble = np.zeros((n, n))
    for _ in range(9000):                              # droplets: a bright crown, a faint shadow beside it
        y, x, r = g.integers(0, n), g.integers(0, n), g.uniform(0.8, 2.2)
        yy, xx = np.ogrid[-4:5, -4:5]
        bump = (np.exp(-(xx ** 2 + yy ** 2) / (2 * r * r))
                - 0.5 * np.exp(-((xx - 1.5) ** 2 + (yy - 1.5) ** 2) / (2 * r * r)))
        ys, xs = (np.arange(y - 4, y + 5) % n)[:, None], (np.arange(x - 4, x + 5) % n)[None, :]
        pebble[ys, xs] += bump
    streak = noise(3)
    streak = np.repeat(streak.mean(axis=0, keepdims=True), n, axis=0)   # faint scrape marks along the sheet (v)
    v = 0.996 + 0.012 * pebble / np.abs(pebble).max() + 0.003 * streak + 0.003 * noise(40)   # mostly white (1)
    img = (np.clip(v, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.stack([img] * 3, axis=-1)).save(os.path.join(TEX, "ice.png"))
    navy, white, blue, red = (14, 24, 58), (240, 242, 246), (8, 66, 168), (196, 16, 26)
    W, H = 640, 256                                    # a panel: 4 m x 0.72 m on the boards
    panels = (("CURLING", navy, white, None), ("CURLING", white, navy, "stone"), ("CURLING", blue, white, None))
    img = Image.new("RGB", (W * len(panels), H))
    d = ImageDraw.Draw(img)
    for k, (text, bg, fg, icon) in enumerate(panels):
        x0 = W * k
        d.rectangle([x0, 0, x0 + W - 1, H - 1], fill=bg)
        d.rectangle([x0, 0, x0 + W - 1, 10], fill=red if k != 1 else blue)
        d.rectangle([x0 + W - 4, 0, x0 + W - 1, H - 1], fill=(200, 204, 210))
        width = 400 if icon else 560
        font, w = _fit(d, text, width, 150)
        tx = x0 + (W - w) / 2 + (60 if icon else 0)
        d.text((tx, H / 2 + 5), text, font=font, fill=fg, anchor="lm")
        if icon:
            stone_icon(d, x0 + 90, H / 2 + 10, 60, (120, 124, 132), red)
    img.save(os.path.join(TEX, "boards.png"))
    img = Image.new("RGB", (2048, 128), navy)          # the end boards: 4.65 m x 0.24 m
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 2047, 5], fill=blue)
    font, w = _fit(d, "CURLING", 700, 110)
    for cx in (512, 1536):
        d.text((cx, 68), "CURLING", font=font, fill=white, anchor="mm")
    d.text((1024, 68), "•", font=font, fill=(150, 160, 190), anchor="mm")
    img.save(os.path.join(TEX, "endboard.png"))
    img = Image.new("RGB", (1024, 560), (10, 12, 18))  # the scoreboard's faces: 4.64 m x 2.44 m
    d = ImageDraw.Draw(img)
    d.rectangle([12, 12, 1011, 547], outline=(60, 70, 96), width=6)
    font, w = _fit(d, "CURLING", 900, 200)
    d.text((512, 170), "CURLING", font=font, fill=(245, 245, 250), anchor="mm")
    d.rectangle([60, 290, 964, 296], fill=red)
    for k in range(8):                                 # the end grid (no numbers: the match's score is not shown)
        x = 110 + k * 105
        d.rectangle([x, 330, x + 90, 410], outline=(80, 90, 120), width=4)
        d.rectangle([x, 430, x + 90, 510], outline=(80, 90, 120), width=4)
    d.rectangle([40, 330, 90, 410], fill=(235, 190, 30))
    d.rectangle([40, 430, 90, 510], fill=(200, 25, 30))
    img.save(os.path.join(TEX, "scoreboard.png"))
    img = Image.new("RGB", (2048, 116), (6, 10, 26))   # the ribbon boards: 16 m x 0.9 m, glowing
    d = ImageDraw.Draw(img)
    font, w = _fit(d, "CURLING", 520, 84)
    for k in range(2):
        x0 = 1024 * k
        d.rectangle([x0, 0, x0 + 1023, 5], fill=blue)
        d.rectangle([x0, 110, x0 + 1023, 115], fill=blue)
        d.text((x0 + 512, 60), "CURLING", font=font, fill=white, anchor="mm")
        for c, xc in ((red, x0 + 120), ((235, 190, 30), x0 + 904)):
            d.ellipse([xc - 34, 24, xc + 34, 92], fill=(120, 124, 132))
            d.ellipse([xc - 22, 36, xc + 22, 80], fill=c)
    img.save(os.path.join(TEX, "ribbon.png"))


if __name__ == "__main__":
    write_textures()
