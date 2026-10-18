"""What the venue looks like (visual only: no contacts, no mass, so nothing here changes the physics). A stadium: grass
with mowing stripes, a red 8-lane 400 m track around the infield, LED advertising boards along it, stepped stands with
a seated crowd on three sides (textures.py) and a scoreboard; in the default scene ("arena") inside a hall (higher
stands, walls, a dark roof with trusses and light panels, no sky); in the variant "stadium" (dressing(variant=) or
$RO_THROWS_SCENE) in the open: a roof over the main stand, floodlight towers, a tree line, a city in the haze and
clouds. On the infield the throwing circle (concrete, white rim, the white
lines that mark its halves, on a synthetic apron) with the cage of the discus and the hammer (netting on steel posts,
World Athletics' U shape) or the runway and arc, the sector lines, an arc every tenth of the venue's reach (10 m for
reach_m 100) with its distance painted on the grass and on an upright board beside both sector lines, two windsocks on
poles beside the sector, and a magenta peg at the thrower's last landing. A fill light softens the sun's shadows. Plus
the two cameras of the athlete on turn. Nothing orange or magenta (the windsocks' and the peg's colours). Where the
cameras and the poles stand is a LAYOUT per kind of venue: a circle or a runway with a 100 m landing area, or a short
one (reach_m < 50: the shot put and the hammer of a 1.3 m robot).

dressing(venue) gives the asset XML (textures, materials, the track's meshes), the worldbody XML and the texture
files; world.world_xml puts them in the model. Mocap bodies, in order: the windsocks, then the peg."""
from __future__ import annotations

import math
import os
import random

from kit import wind as windmod
from kit.throwing import textures

WHITE, CONCRETE, TRACK = "0.96 0.96 0.96 1", "0.62 0.62 0.6 1", "0.72 0.33 0.22 1"
POLE_H = 4.0
VIS = 'contype="0" conaffinity="0"'
FILL = ('<light directional="true" pos="0 0 30" dir="-0.4 0.3 -1" diffuse="0.18 0.18 0.18" specular="0 0 0" '
        'castshadow="false"/>')         # a fill light opposite the sun (world.py)
ROWS, TREAD, RISE = 14, 1.0, 0.55     # the stands: rows of seats, each this deep and this much above the one before
CROWD_REPEAT = 6                      # a crowd texture (32 seats) repeats this often along a row (about 0.55 m a seat)
APRON_R = 3.3                         # a caged circle sits on a synthetic apron this wide (inside the cage),
APRON_M = 0.8                         # an open one on an apron this far beyond its rim
CAGE_R, CAGE_MOUTH, NET_M = 3.0, 7.0, 0.25  # the cage: its netting this far behind the circle's centre and to the
                                            # sides, its mouth (6 m wide) this far in front (TR 35.4); its cords
                                            # this far apart

DEPTH = 0.1             # markings on the ground are slabs reaching this far below it (thin ones shadow themselves)
# the stadium (World Athletics' standard 400 m track): the infield's middle, half the straight, the inner radius,
# 8 lanes of 1.22 m; stands beyond a 4 m apron
STADIUM_X, HALF_STRAIGHT, INNER_R, LANES, LANE_W, APRON = 35.0, 42.195, 36.5, 8, 1.22, 4.0
OUTER_R = INNER_R + LANES * LANE_W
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


VARIANTS = ("arena", "stadium")         # the scene: an indoor hall (the default, every task) or the open stadium
VARIANT_ENV = "RO_THROWS_SCENE"         # selects a variant (visual only: robustness tests); unset: the default
ARENA_ROWS, HALL_H = 22, 30.0           # the hall's higher stands; its roof above the ground (m)
SUN = ('<light directional="true" pos="0 0 30" dir="0.35 0.45 -1" diffuse="0.86 0.84 0.78" specular="0.25 0.25 0.25" '
       'castshadow="true"/>')         # the stadium's sun
KEY = ('<light directional="true" pos="0 0 20" dir="0.12 0.16 -1" diffuse="0.8 0.8 0.78" specular="0.2 0.2 0.2" '
       'castshadow="true"/>')         # the hall's key light, nearly from above (the walls cast no long shadows)
INDOOR = ('<light directional="true" pos="0 0 28" dir="0 0 -1" diffuse="0.22 0.22 0.24" specular="0 0 0" '
          'castshadow="false"/>')     # the hall's ceiling lights, evenly from above (no shadows of their own)


def variant_of(variant: str | None = None) -> str:
    v = variant or os.environ.get(VARIANT_ENV) or VARIANTS[0]
    if v not in VARIANTS:
        raise ValueError(f"scene variant {v!r}: one of {VARIANTS}")
    return v


def dressing(venue, variant: str | None = None) -> tuple[str, str, dict]:
    """(asset XML, worldbody XML, texture files) of everything the venue looks like, in the scene `variant`
    (variant_of: an argument, else $RO_THROWS_SCENE, else "arena")."""
    v = variant_of(variant)
    if v == "arena":
        body = [KEY, FILL, INDOOR, _stadium(venue, ARENA_ROWS, outdoor=False), _hall()]
    else:
        body = [SUN, FILL, _stadium(venue, ROWS, outdoor=True), _surroundings()]
    body += [_infield(venue), _cage(venue), _sector(venue), _boards(venue), _windsocks(venue), _peg()]
    return _assets(v), "\n    ".join(b for b in body if b), textures.files()


def _assets(variant: str) -> str:
    """The sky (the hall's dark one indoors), the grass, the crowd (textures.py's files), the other textures and
    materials (builtin) and the track's meshes."""
    sky = ("0.36 0.56 0.86", "0.9 0.94 0.98") if variant == "stadium" else ("0.05 0.055 0.065", "0.09 0.095 0.11")
    out = [f'<texture name="sky" type="skybox" builtin="gradient" rgb1="{sky[0]}" rgb2="{sky[1]}" '
           'width="256" height="256"/>',
           '<texture name="grass" type="2d" file="venue_grass.png"/><material name="grass" texture="grass" '
           'texrepeat="150 150" specular="0"/>',
           '<texture name="venue_stripe" type="2d" file="venue_stripe.png"/><material name="venue_stripe" '
           'texture="venue_stripe" texrepeat="0.25 0.25" texuniform="true" specular="0"/>']
    out += [f'<texture name="venue_crowd{i}" type="2d" file="venue_crowd{i}.png"/>' for i in range(3)]
    out += [f'<material name="venue_crowd_row{k}" texture="venue_crowd{k % 3}" texrepeat="{CROWD_REPEAT} {k + 1}"/>'
            for k in range(ARENA_ROWS)]                             # one riser's height per repeat, row k's box
    out += ['<texture name="venue_tartan" type="2d" file="venue_tartan.png"/><material name="venue_track" '
            'texture="venue_tartan" texrepeat="0.5 0.5" texuniform="true" specular="0.05"/>',
            '<material name="venue_track_mesh" texture="venue_tartan" specular="0.05"/>',   # the meshes' own texcoords
            '<texture name="venue_apron" type="2d" file="venue_apron.png"/><material name="venue_apron" '
            'texture="venue_apron" texrepeat="0.5 0.5" texuniform="true" specular="0.05"/>']
    tex = [("venue_concrete", "0.6 0.6 0.58", "0.66 0.66 0.64", 0.2, 8)]          # (name, colour, speckles, how
                                                                                  # many, repeats)
    out += [f'<texture name="{n}" type="2d" builtin="flat" rgb1="{a}" mark="random" random="{r}" markrgb="{b}" '
            f'width="256" height="256"/><material name="{n}" texture="{n}" texrepeat="{k} {k}" texuniform="true" '
            f'specular="0.1"/>' for n, a, b, r, k in tex]
    out += ['<material name="venue_lamp" rgba="1 0.98 0.9 1" emission="0.8"/>',
            '<material name="venue_led0" rgba="0.15 0.4 0.85 1" emission="0.5"/>',     # LED boards: blue, green,
            '<material name="venue_led1" rgba="0.2 0.62 0.36 1" emission="0.5"/>',     # white
            '<material name="venue_led2" rgba="0.86 0.89 0.93 1" emission="0.4"/>',
            '<material name="venue_lit" rgba="0.82 0.88 1 1" emission="0.7"/>',
            '<material name="venue_steel" rgba="0.3 0.32 0.34 1" specular="0.3"/>',
            '<material name="venue_net" rgba="0.8 0.81 0.83 1"/>',
            '<material name="venue_cloud" rgba="1 1 1 0.92" emission="0.55" specular="0"/>',
            '<material name="venue_tree0" rgba="0.17 0.3 0.16 1" specular="0"/>',
            '<material name="venue_tree1" rgba="0.22 0.36 0.19 1" specular="0"/>',
            '<material name="venue_city" rgba="0.62 0.66 0.72 1" specular="0.05"/>',
            '<material name="venue_hall" rgba="0.16 0.17 0.19 1" specular="0.05"/>',      # the hall: walls,
            '<material name="venue_ceiling" rgba="0.08 0.085 0.1 1" specular="0"/>',      # roof, trusses and
            '<material name="venue_truss" rgba="0.32 0.33 0.36 1" specular="0.2"/>',      # light panels
            '<material name="venue_panel" rgba="0.95 0.96 1 1" emission="0.9"/>']
    out.append(_prism("venue_track", _oval(OUTER_R), _oval(INNER_R), -DEPTH, 0.002))
    out += [_prism(f"venue_lane{k}", _oval(INNER_R + k * LANE_W + 0.025), _oval(INNER_R + k * LANE_W - 0.025),
                   -DEPTH, 0.006) for k in range(LANES + 1)]
    return "".join(out)


def _oval(r, n=48) -> list[tuple[float, float]]:
    """The track's shape at distance r from its kerb line, counter-clockwise: two half circles and the straights."""
    pts = []
    for side, a0 in ((1, -90.0), (-1, 90.0)):
        cx = STADIUM_X + side * HALF_STRAIGHT
        pts += [(cx + r * math.cos(math.radians(a0 + 180.0 * i / n)), r * math.sin(math.radians(a0 + 180.0 * i / n)))
                for i in range(n + 1)]
    return pts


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


def _stadium(venue, rows: int, outdoor: bool) -> str:
    """The track (meshes of _assets) with LED boards along its straights; stepped stands of `rows` rows along both
    straights and behind the far bend (seats with a crowd on them, a white balustrade in front, a wall behind), a
    scoreboard with lit rows of results; outdoors also a roof over the main stand and floodlight towers at the
    corners (indoors the hall's roof and lights, _hall)."""
    out = [f'<geom type="mesh" mesh="venue_track" material="venue_track_mesh" {VIS}/>']
    out += [f'<geom type="mesh" mesh="venue_lane{k}" rgba="{WHITE}" {VIS}/>' for k in range(LANES + 1)]
    for i, x in enumerate(range(-int(HALF_STRAIGHT) + 4, int(HALF_STRAIGHT) - 3, 7)):   # 6 m boards, 1 m apart
        out += [f'<geom type="box" pos="{STADIUM_X + x} {s * (OUTER_R + 1.2)} 0.45" size="3 0.05 0.45" '
                f'material="venue_led{(i + (s > 0)) % 3}" {VIS}/>' for s in (-1, 1)]
    back = OUTER_R + APRON
    for k in range(rows):
        d, z = back + TREAD * (k + 0.5), RISE * (k + 1) / 2                 # a row's middle and half its height
        mat = f"venue_crowd_row{k}"
        for sgn in (-1, 1):
            out.append(f'<geom type="box" pos="{STADIUM_X} {sgn * d} {z}" size="{HALF_STRAIGHT + 10} {TREAD / 2} {z}" '
                       f'material="{mat}" {VIS}/>')
        out.append(f'<geom type="box" pos="{STADIUM_X + HALF_STRAIGHT + d} 0 {z}" size="{TREAD / 2} {back} {z}" '
                   f'material="{mat}" {VIS}/>')
    deep, top = back + rows * TREAD, rows * RISE
    for sgn in (-1, 1):                                                      # the balustrade and the back wall
        out.append(f'<geom type="box" pos="{STADIUM_X} {sgn * (back - 0.1)} 0.55" size="{HALF_STRAIGHT + 10} 0.1 0.55" '
                   f'rgba="{WHITE}" {VIS}/>')
        out.append(f'<geom type="box" pos="{STADIUM_X} {sgn * (deep + 0.2)} {(top + 2) / 2}" '
                   f'size="{HALF_STRAIGHT + 10} 0.2 {(top + 2) / 2}" rgba="0.62 0.64 0.68 1" {VIS}/>')
    out.append(f'<geom type="box" pos="{STADIUM_X + HALF_STRAIGHT + back - 0.1} 0 0.55" size="0.1 {back} 0.55" '
               f'rgba="{WHITE}" {VIS}/>')
    if outdoor:
        roof = back + ROWS * TREAD / 2                                          # a roof over the main stand (+y): its fascia, ribs under it
        half = ROWS * TREAD / 2 + 1
        out.append(f'<geom type="box" pos="{STADIUM_X} {roof} {top + 6}" size="{HALF_STRAIGHT + 10} {half} 0.3" '
                   f'rgba="0.85 0.86 0.88 1" {VIS}/>')
        out.append(f'<geom type="box" pos="{STADIUM_X} {roof - half} {top + 5.9}" size="{HALF_STRAIGHT + 10.2} 0.15 0.6" '
                   f'rgba="0.22 0.24 0.27 1" {VIS}/>')                           # its fascia
        out += [f'<geom type="box" pos="{STADIUM_X + dx} {roof} {top + 5.45}" size="0.18 {half} 0.25" '
                f'rgba="0.5 0.52 0.56 1" {VIS}/>' for dx in range(-int(HALF_STRAIGHT) - 8, int(HALF_STRAIGHT) + 9, 8)]
        out += [f'<geom type="cylinder" fromto="{STADIUM_X + dx} {deep} 0 {STADIUM_X + dx} {deep} {top + 6}" '
                f'size="0.35" rgba="0.75 0.76 0.78 1" {VIS}/>' for dx in (-45, -15, 15, 45)]
        for sx in (-1, 1):                                                      # floodlight towers at the corners
            for sy in (-1, 1):
                x, y = STADIUM_X + sx * (HALF_STRAIGHT + 28.0), sy * (OUTER_R + 22.0)
                yaw = math.atan2(-y, STADIUM_X - x)
                out.append(f'<geom type="cylinder" fromto="{x} {y} 0 {x} {y} 34" size="0.5" rgba="0.6 0.61 0.63 1" '
                           f'{VIS}/>')
                out.append(f'<geom type="box" pos="{x + 0.8 * math.cos(yaw):.2f} {y + 0.8 * math.sin(yaw):.2f} 35" '
                           f'size="0.3 3.5 1.8" euler="0 -0.35 {yaw:.4f}" material="venue_lamp" {VIS}/>')
    x = STADIUM_X + HALF_STRAIGHT + back + 16.0
    out.append(f'<geom type="box" pos="{x} 0 14" size="0.4 9 4" rgba="0.12 0.13 0.15 1" {VIS}/>')
    out.append(f'<geom type="box" pos="{x - 0.45} 0 14" size="0.05 8.2 3.3" rgba="0.2 0.32 0.45 1" {VIS}/>')
    out.append(f'<geom type="box" pos="{x - 0.5} 0 16.6" size="0.03 7.6 0.4" material="venue_led1" {VIS}/>')
    out += [f'<geom type="box" pos="{x - 0.5} {-1.2 if i % 2 else -0.6} {15.4 - 1.0 * i}" '
            f'size="0.03 {6.2 if i % 2 else 6.8} 0.22" material="venue_lit" {VIS}/>' for i in range(5)]
    out.append(f'<geom type="cylinder" fromto="{x} -6 0 {x} -6 10" size="0.3" rgba="0.5 0.5 0.52 1" {VIS}/>')
    out.append(f'<geom type="cylinder" fromto="{x} 6 0 {x} 6 10" size="0.3" rgba="0.5 0.5 0.52 1" {VIS}/>')
    return "\n    ".join(out)


def _hall() -> str:
    """The indoor hall around the stadium: walls beyond the stands and behind the open bend, a dark roof HALL_H up
    with trusses across it and rows of light panels under them."""
    back = OUTER_R + APRON + ARENA_ROWS * TREAD + 3.0
    x0, x1 = STADIUM_X - HALF_STRAIGHT - OUTER_R - 14.0, STADIUM_X + HALF_STRAIGHT + back + 24.0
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


def _surroundings() -> str:
    """Beyond the stands: a tree line around the stadium, a city's towers further out in the haze, and clouds (puffs of
    flattened ellipsoids) above the horizon; placed from a fixed seed."""
    g = random.Random(7)
    r = OUTER_R + APRON + ROWS * TREAD + 18.0
    spots = _oval(r, 40) + [(STADIUM_X + x, s * r) for s in (-1, 1)
                            for x in range(-int(HALF_STRAIGHT) + 4, int(HALF_STRAIGHT), 7)]
    out = []
    for i, (x, y) in enumerate(spots):
        a, c = g.uniform(3.0, 4.5), g.uniform(5.0, 7.0)
        out.append(f'<geom type="ellipsoid" pos="{x + g.uniform(-2, 2):.1f} {y + g.uniform(-2, 2):.1f} {0.9 * c:.1f}" '
                   f'size="{a:.1f} {a:.1f} {c:.1f}" material="venue_tree{i % 2}" {VIS}/>')
    for _ in range(28):                                                   # towers 230-310 m from the infield
        ang, d = g.uniform(0, 2 * math.pi), g.uniform(230, 310)
        w, h = g.uniform(8, 20), g.uniform(12, 40)
        out.append(f'<geom type="box" pos="{STADIUM_X + d * math.cos(ang):.1f} {d * math.sin(ang):.1f} {h / 2:.1f}" '
                   f'size="{w / 2:.1f} {w / 2 * g.uniform(0.6, 1.4):.1f} {h / 2:.1f}" euler="0 0 {ang:.3f}" '
                   f'material="venue_city" {VIS}/>')
    for _ in range(22):                                                   # clouds 220-320 m out, 35-75 m up
        ang, d, z = g.uniform(0, 2 * math.pi), g.uniform(220, 320), g.uniform(35, 75)
        cx, cy = STADIUM_X + d * math.cos(ang), d * math.sin(ang)
        for _ in range(g.randint(3, 5)):
            sx = g.uniform(14, 28)
            out.append(f'<geom type="ellipsoid" pos="{cx + g.uniform(-25, 25):.1f} {cy + g.uniform(-10, 10):.1f} '
                       f'{z + g.uniform(-4, 4):.1f}" size="{sx:.1f} {sx * g.uniform(0.5, 0.9):.1f} '
                       f'{g.uniform(4, 8):.1f}" euler="0 0 {ang:.3f}" material="venue_cloud" {VIS}/>')
    return "\n    ".join(out)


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
    for k in range(1, 10):
        r = venue.radius + k * reach / 10
        out.append(_arc(c, r, -half, half, w if k % 5 else wide, WHITE))
        out += [_label(f"{k * reach / 10:g}", c, r, s * half, s, 0.012 * reach) for s in (-1, 1)]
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
        for sg in DIGITS[ch]:
            su, sv, vertical = SEGMENTS[sg]
            u, v = u0 + su * dw, sv * h / 2
            x, y = px + u * et[0] + v * er[0], py + u * et[1] + v * er[1]
            yaw = math.atan2(er[1], er[0]) if vertical else math.atan2(et[1], et[0])
            half = (h / 2 if vertical else dw) / 2 + t / 2
            out.append(f'<geom type="box" pos="{x:.3f} {y:.3f} {z:.4f}" size="{half:.4f} {t / 2:.4f} {hz:.4f}" '
                       f'euler="0 0 {yaw:.4f}" rgba="{WHITE}" {VIS}/>')
    return "".join(out)


def _boards(venue) -> str:
    """An upright distance board (white, dark digits, on a post) outside both sector lines at every arc, beyond the
    painted distance, facing the circle."""
    c, half, reach = venue.centre, venue.sector_deg / 2, venue.reach_m
    k_ = max(0.35, reach / 100)                                           # the boards' scale
    w, h, top, off = 1.4 * k_, 0.8 * k_, 1.5 * k_, 4.0 * k_                 # size, height of the middle, beyond the line
    out = []
    for k in range(1, 10):
        r = venue.radius + k * reach / 10
        for side in (-1, 1):
            a = math.radians(side * half) + side * math.asin(min(1.0, off / r))
            px, py = c[0] + r * math.cos(a), c[1] + r * math.sin(a)
            yaw = math.atan2(c[1] - py, c[0] - px)                          # the board faces the circle
            out.append(f'<geom type="cylinder" fromto="{px:.3f} {py:.3f} 0 {px:.3f} {py:.3f} {top:.3f}" '
                       f'size="{0.04 * k_:.3f}" material="venue_steel" {VIS}/>')
            out.append(f'<geom type="box" pos="{px:.3f} {py:.3f} {top:.3f}" size="{0.02 * k_:.3f} {w / 2:.3f} '
                       f'{h / 2:.3f}" euler="0 0 {yaw:.4f}" rgba="{WHITE}" {VIS}/>')
            out.append(_board_digits(f"{k * reach / 10:g}", (px, py, top), yaw, 0.6 * h, 0.025 * k_))
    return "\n    ".join(out)


def _board_digits(text, centre, yaw, h, front) -> str:
    """`text` in dark 7-segment digits h high on the face of a board centred at `centre` facing yaw, `front` m in front
    of its middle plane; read left to right by someone it faces."""
    n, t = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))   # the face's normal; to the reader's right
    dw, gap, th = 0.55 * h, 0.3 * h, 0.15 * h
    width = len(text) * dw + (len(text) - 1) * gap
    out = []
    for i, ch in enumerate(text):
        u0 = -width / 2 + dw / 2 + i * (dw + gap)
        for sg in DIGITS[ch]:
            su, sv, vertical = SEGMENTS[sg]
            u = u0 + su * dw
            x, y = centre[0] + front * n[0] + u * t[0], centre[1] + front * n[1] + u * t[1]
            hy, hz = (th / 2, h / 4 + th / 2) if vertical else (dw / 2 + th / 2, th / 2)
            out.append(f'<geom type="box" pos="{x:.3f} {y:.3f} {centre[2] + sv * h / 2:.3f}" '
                       f'size="{front / 2:.4f} {hy:.4f} {hz:.4f}" euler="0 0 {yaw:.4f}" rgba="0.1 0.12 0.15 1" {VIS}/>')
    return "".join(out)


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


def cameras(venue) -> list[dict]:
    """The athlete's two views: from behind the throw down the sector, and from beside the landing area."""
    lay = layout(venue)
    return [{"name": n, "pos": lay[n][0], "lookat": lay[n][1], "fovy_deg": lay[n][2], "width": 640, "height": 360}
            for n in ("behind", "side")]
