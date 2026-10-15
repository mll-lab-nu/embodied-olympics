"""The field (MLB Official Baseball Rules 2026, rule 2, scaled to the G1: deviation D1). Pure constants and geometry.

Frame: the origin on the ground at home plate's back point (its apex), +x from home towards second base (centre
field), +y towards third base, z up. The diamond is the MLB one times SCALE, chosen for the fielders' time to the ball
and to first base; the pitching distance is set by the batter's reaction time (D1); the plate, the batter's box, the
bases and the strike zone keep their size (they are about the body, not the speed).
"""
from __future__ import annotations

import math

SCALE = 0.3646                                  # the diamond's scale: 10.0 m / 27.43 m (OBR 2.01: 90 ft)
BASE = 10.0                                     # m: home to first, first to second, ... (the bases' back corners;
                                                # chosen for the fielders' time to the ball and to first base, D1)
PITCH = 4.0                                     # m: the pitcher's plate's front edge to the plate's apex (D1: set by the
                                                # batter's reaction time, not the scale: OBR 2.01 60.5 ft x SCALE = 5.4)
RUBBER = (0.61, 0.15)                           # m: the pitcher's plate, wide x deep (OBR 2.02: 24 x 6 in), flat ground
PLATE_W = 0.432                                 # m: home plate's front edge (OBR 2.02: 17 in)
PLATE_FRONT = 0.431                             # m: the apex to the front edge (8.5 in + the 12 in sides' run)
BAG = 0.381                                     # m: a base's side (OBR 2.03: 15 in)
FENCE = 20.6                                    # m: the outfield fence's radius from the apex (scaled with the
                                                # bases, D1)
FENCE_H = 1.0                                   # m: its height
BACKSTOP = -1.6                                 # m: the backstop net's x (it stands in for the catcher, D2)
BACKSTOP_H = 2.5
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

# where a fielder may stand at the pitch (D11, after OBR 5.02(c): fair territory; clear of the bases and the base paths
# so that the batter-runner passes without touching it: two G1 half widths and a margin)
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
    """The fielders' default stations (fielder1-3): fielder1 a first baseman, beside the first-second base path 0.15
    of the way from first (it covers the bag at once); fielder3 beside the second-third path a third of the way from
    third; fielder2 behind second base; each a metre clear of the paths."""
    (x1, y1), (x2, y2) = base_xy(1), base_xy(2)
    out = 1.0 / math.sqrt(2)                    # the outward normal of the first-second path: (1, -1) / sqrt 2

    def beside(f):                              # beside the first-second path, f of the way from first
        return x1 + f * (x2 - x1) + out, y1 + f * (y2 - y1) - out
    first, short = beside(0.15), beside(0.35)
    return [first, (x2 + 1.5, 0.0), (short[0], -short[1])]
