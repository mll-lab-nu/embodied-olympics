"""The field (Little League Baseball, Major Division (ages 9-12), 2026, after MLB Official Baseball Rules 2026 rule 2,
scaled to the G1 by time ratios: deviation D1). Pure constants and geometry.

Frame: the origin on the ground at home plate's back point (its apex), +x from home towards second base (centre
field), +y towards third base, z up. The base path is set by the throw: the defence's longest routine throw, the
catcher's to second (1.414 x the base path), stays catchable with one hop under the release-timing scatter (D1, D9);
the pitching distance by Little League's flight time (the same time: the same drop under gravity); the backstop kept
at 5 m; the plate, the batter's box, the bases and the strike zone keep their size (they are about the body, not the
speed). Flat ground (no mound).
"""
from __future__ import annotations

import math

LL_BASE, LL_PITCH = 18.288, 14.021              # m: Little League Majors' base path (60 ft) and pitching distance (46 ft)
BASE = 10.0                                     # m: home to first, first to second, ... (the bases' back corners; set
                                                # by the throw, D1: the catcher's to second, 1.414 x BASE, caught 90 %
                                                # with one hop up to 14.5 m under D9's 1.5 ms timing scatter)
SCALE = BASE / LL_BASE                          # the diamond's scale (0.547)
PITCH = 6.5                                     # m: the pitcher's plate's front edge to the plate's apex (D1: Little
                                                # League's flight time, 14.02 m at about 22 m/s, 0.64 s, at the G1's
                                                # 10 m/s; not the scale: 46 ft x SCALE = 7.7 m)
RUBBER = (0.61, 0.15)                           # m: the pitcher's plate, wide x deep (OBR 2.02: 24 x 6 in), flat ground
PLATE_W = 0.432                                 # m: home plate's front edge (OBR 2.02: 17 in)
PLATE_FRONT = 0.431                             # m: the apex to the front edge (8.5 in + the 12 in sides' run)
BAG = 0.381                                     # m: a base's side (OBR 2.03: 15 in)
FENCE = round(200 * 0.3048 * SCALE, 1)          # m: the outfield fence's radius from the apex, 33.3 (D1: Little
                                                # League's recommended 200 ft for the Major Division and below, x
                                                # SCALE; the platform's swings send a squared-up ball off at a median
                                                # 16.4 m/s, so the fence is the field's, not 25 m)
FENCE_H = 1.0                                   # m: its height
BACKSTOP = -5.0                                 # m: the backstop net's x (Little League about 25 ft; x 0.656, the
                                                # first 12 m diamond's scale, kept: the catcher's room for a loose ball)
BACKSTOP_H = 2.5
NET_HALF = 3.0                                  # m: the net's half width (scene.py; scenery.NET_HALF draws the stands
                                                # beside it)
LINE_W = 0.05                                   # m: the foul lines and the boxes' chalk

# the strike zone as MLB's automated ball-strike system (2026) draws it: from 27 % to 53.5 % of the batter's height
# (the G1's 1.32 m), the plate's width, in the plane through the middle of the plate
HEIGHT = 1.32
ZONE_LO, ZONE_HI = round(0.27 * HEIGHT, 3), round(0.535 * HEIGHT, 3)
ZONE_HALF = PLATE_W / 2                         # m: the zone's half width over the plate
ZONE_X = PLATE_FRONT / 2                        # m: the plane where a pitch is called

# the batter's box (OBR 2.01, 2.02: 4 x 6 ft, 6 in from the plate), the right-handed batter's: on the third-base side
BOX_IN, BOX_OUT = PLATE_W / 2 + 0.152, PLATE_W / 2 + 0.152 + 1.219      # its lines' y
BOX_X = (PLATE_FRONT / 2 - 0.914, PLATE_FRONT / 2 + 0.914)              # its lines' x
BATTER_SPOT = (0.15, 0.47, -math.pi / 2)        # the batter's pelvis (x, y, facing): its swings' contacts over the plate
MOUND = (PITCH + 0.25, 0.0, math.pi)            # the pitcher's pelvis: just behind the rubber, facing home
CATCHER = (-0.55, -0.45, 0.0)                   # the catcher's pelvis: forward of the catcher's box (D11: the box
                                                # moved forward by the pitch's speed ratio; OBR 5.02(a): its feet in
                                                # the box, the pelvis at x <= -0.89) on its first-base side, 0.12 m
                                                # clear of every platform swing (at -0.50: 12 % of the pitches met the
                                                # bat), facing the pitcher (_local/bbfeas/catcher)
CATCHER_BOX = (-PLATE_FRONT / 2 - 2.438, BOX_X[0], 0.546)   # its x from, x to (the batter's box's back line) and half
                                                # width (OBR 2.01: 43 in wide, 8 ft from the plate's middle)

# where a fielder (first, short, centre) may stand at the pitch (D11, after OBR 5.02(c): fair territory; clear of the
# bases and the base paths so that a runner passes without touching it: two G1 half widths and a margin)
MIN_HOME = PITCH                                # m: from the plate's apex (none in front of the pitcher's plate)
BAG_CLEAR = 1.0                                 # m: from every base's centre
PATH_CLEAR = 0.6                                # m: from the base paths (home-first-second-third-home)


def base_xy(b: int) -> tuple[float, float]:
    """Base b's centre (1 = first, 2 = second, 3 = third; 0 or 4 = home: the plate's middle). First and third lie in
    fair territory with their far corner BASE from the apex along the foul line; second is centred on its corner
    (OBR 2.01). The bags' sides run along the foul lines (45 degrees in this frame)."""
    r, k = BASE / math.sqrt(2), BAG / math.sqrt(2)
    return {0: (PLATE_FRONT / 2, 0.0), 1: (r, -r + k), 2: (2 * r, 0.0), 3: (r, r - k), 4: (PLATE_FRONT / 2, 0.0)}[b]


def on_base(b: int, x: float, y: float) -> bool:
    """Is the point (x, y) on base b (its square, axis-aligned with the diamond)?"""
    cx, cy = base_xy(b)
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    u, v = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
    return abs(u) <= BAG / 2 and abs(v) <= BAG / 2


def fair(x: float, y: float) -> bool:
    """Is the ground point (x, y) in fair territory (between the foul lines, the lines fair: OBR Definitions)?"""
    return x >= 0.0 and abs(y) <= x + 1e-9


def beyond_fence(x: float, y: float) -> bool:
    return math.hypot(x, y) >= FENCE


def in_zone(y: float, z: float, r_ball: float) -> bool:
    """Does a ball centred at (y, z) as it crosses the plane x = ZONE_X touch the strike zone?"""
    return abs(y) <= ZONE_HALF + r_ball and ZONE_LO - r_ball <= z <= ZONE_HI + r_ball


def _to_segment(p, a, b) -> float:
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def station_problem(x: float, y: float) -> str | None:
    """Why a fielder may not stand at (x, y) at the pitch (D11), or None."""
    if not fair(x, y):
        return "in fair territory"
    if math.hypot(x, y) < MIN_HOME or math.hypot(x, y) > FENCE - 0.5:
        return f"at least {MIN_HOME:g} m from home and inside the fence"
    if any(math.dist((x, y), base_xy(b)) < BAG_CLEAR for b in (1, 2, 3)):
        return f"at least {BAG_CLEAR:g} m from every base"
    if any(_to_segment((x, y), base_xy(b), base_xy(b + 1)) < PATH_CLEAR for b in range(4)):
        return f"at least {PATH_CLEAR:g} m from the base paths"
    return None


def default_stations() -> list[tuple[float, float]]:
    """The fielders' default stations (first, short, centre): the first baseman beside the first-second base path
    0.15 of the way from first (it covers the bag at once), the shortstop beside the second-third path 0.4 of the way
    from second, the centre fielder deep behind second; each a metre clear of the paths."""
    (x1, y1), (x2, y2), (x3, y3) = base_xy(1), base_xy(2), base_xy(3)
    out = 1.0 / math.sqrt(2)                    # the outward normal of the first-second path: (1, -1) / sqrt 2
    first = (x1 + 0.15 * (x2 - x1) + out, y1 + 0.15 * (y2 - y1) - out)
    short = (x2 + 0.4 * (x3 - x2) + out, y2 + 0.4 * (y3 - y2) + out)
    return [first, short, (x2 + 4.5, 0.0)]


def infield(x: float, y: float, margin: float = 1.0) -> bool:
    """Is the ground point (x, y) in the infield: the diamond (home, first, second, third) and `margin` around it?"""
    c = math.cos(math.pi / 4)
    u, v = (x - y) * c, (x + y) * c             # along the first-base line, along the third-base line
    return -margin <= u <= BASE + margin and -margin <= v <= BASE + margin


def near_home(x: float, y: float) -> bool:
    """The catcher's ground round the plate (inside the backstop): with the infield, where a held ball ends a play."""
    return x >= BACKSTOP and math.hypot(x - PLATE_FRONT / 2, y) <= -BACKSTOP + 0.5


def in_catcher_box(x: float, y: float, margin: float = 0.2) -> bool:
    """Is a catcher's pelvis at (x, y) in the catcher's box (its feet: `margin` round it for a squat's lean)?"""
    x0, x1, hw = CATCHER_BOX
    return x0 - margin <= x <= x1 + margin and abs(y) <= hw + margin


def in_play_area(x: float, y: float) -> bool:
    """Is the ground point (x, y) inside the playing field: before the backstop, inside the fence, and in foul
    territory short of the stands (the line from the net's ends to the foul poles)? A ball leaving it is out of play."""
    if x < BACKSTOP or (fair(x, y) and math.hypot(x, y) >= FENCE):
        return False
    pole = FENCE / math.sqrt(2)
    ax, ay, bx, by = BACKSTOP, NET_HALF, pole, pole
    for s in (1.0, -1.0):                       # the stand line on each side: inside it (the field's side)?
        cross = (bx - ax) * (s * y - ay) - (by - ay) * (x - ax)
        if cross > 0:
            return False
    return True
