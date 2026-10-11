"""The court, the hoop and the ball of basketball3x3: FIBA 3x3 (Official 3x3 Basketball Rules 2024, Art. 2-3; the
court markings of the FIBA Official Basketball Rules 2024, Art. 2) scaled to the Unitree G1, with two factors:

  SCALE = 0.6 (the hoop and the ball) from the G1's reach: the G1 is 1.32 m tall and its standing reach with straight
      arms is about 1.53 m; a 3x3 player of about 1.95 m reaches about 2.55 m under a 3.05 m ring (ratio 0.84). A
      1.83 m ring keeps that ratio (1.53 / 1.83). The ball is FIBA's size 6 (the 3x3 ball: circumference 0.72-0.74 m)
      times 0.6, its weight scaled by 0.6^3 (FIBA 3x3: size-7 weight, 567-650 g), with FIBA's rebound (dropped from
      1.80 m onto the floor it bounces back to 1.20-1.40 m; both heights scaled: 1.08 m -> 0.72-0.84 m).
  COURT_SCALE = 0.375 (every length on the floor: court, arc, lines) from the G1's throw and walk: with the real
      limits (bodies/unitree_g1: the motors' torque-speed curves, the joints' speed limits) its arm releases this
      ball at up to about 7.5 m/s at 45 degrees (an underhand swing, tests/test_basketball3x3.py B9); a shot from the
      arc (2.53 m) needs about 6 m/s from the low release point of that swing. The G1 walks at most 0.8 m/s (its real
      joystick limit): on the smaller court a possession takes about as many seconds as a human one.

World frame: the origin is the floor point under the ring's centre, +x points from the baseline into the court, +y
to the left when facing +x, z up. Both teams attack this one basket, so the frame is the same for both.
"""

from __future__ import annotations

import math


SCALE = 0.6  # the hoop and the ball
COURT_SCALE = 0.375  # the floor

# contact bits of the scene (world.scene_xml gives robot k bit k on its collision geoms)
ROBOT_MASK = 0b111111
BALL_BIT, FLOOR_BIT, HOOP_BIT = 1 << 6, 1 << 7, 1 << 8

# court (FIBA: 15 x 11 m half court, the baseline 1.575 m behind the ring's centre)
HALF_W = 7.5 * COURT_SCALE  # sidelines at |y| = 2.8125
BASE_X = -1.575 * COURT_SCALE  # the baseline: x = -0.591
TOP_X = BASE_X + 11.0 * COURT_SCALE  # the far boundary line: x = 3.534
ARC_R = 6.75 * COURT_SCALE  # the 2-point arc: 2.53 m from the point under the ring's centre
ARC_SIDE_Y = HALF_W - 0.9 * COURT_SCALE  # its straight parts: 0.34 m inside the sidelines, |y| = 2.475
ARC_SIDE_X = math.sqrt(ARC_R**2 - ARC_SIDE_Y**2)  # where they meet the arc: x = 0.531
FT_X = BASE_X + 5.8 * COURT_SCALE  # the free-throw line's far edge: x = 1.584 (4.225 * 0.375 from the ring)
FT_HALF = 1.8 * COURT_SCALE  # the free-throw line is 3.6 m long
LANE_HALF = 2.45 * COURT_SCALE  # the restricted area (paint): 4.9 m wide, from the baseline to the FT line
NOCHARGE_R = 1.25 * COURT_SCALE  # the no-charge semicircle
LINE_W = 0.05 * COURT_SCALE

# hoop (FIBA: ring 3.05 m high, inner diameter 0.45 m; backboard 1.80 x 1.05 m, lower edge 2.90 m; the board's front
# 0.151 m behind the ring's inner edge; the stanchion's padding at least 2 m behind the baseline)
RIM_Z = 3.05 * SCALE  # 1.83
RING_X = 1.25  # the ring's inner diameter: 1.25 x the scaled FIBA one (D1)
RIM_R = 0.225 * SCALE * RING_X  # inner radius 0.135 x RING_X
RIM_TUBE = 0.009  # ring tube radius (FIBA 16-20 mm diameter, x 0.6)
RIM_SEGMENTS = 24
BOARD_X = -(RIM_R + 0.151 * SCALE)  # the board's front face: x = -0.2256
BOARD_HALF = (0.9 * SCALE, 0.525 * SCALE)  # half width (y), half height (z)
BOARD_THICK = 0.03 * SCALE
BOARD_Z0 = 2.90 * SCALE  # its lower edge: 1.74
POLE_X = BASE_X - 2.0 * COURT_SCALE  # the stanchion's front: x = -1.341
# the net (FIBA: 0.40-0.45 m long, x 0.6): a cone under the ring, its bottom 0.6 x the ring's radius. Not simulated
# as cloth: a ball that went down through the ring is slowed until it falls out of the net's bottom
# (world.World._ball_forces), its horizontal velocity with the time constant NET_TAU_H, its vertical one with
# NET_TAU_Z (ESTIMATES: a made basket drops under the ring, as through a real net; without the net it flew on past
# the baseline at about 2.8 m/s)
NET_DEPTH, NET_BOTTOM = 0.27, 0.6
NET_TAU_H, NET_TAU_Z = 0.03, 0.15

# ball (FIBA 3x3 ball, x 0.6: diameter 0.141 m; 0.134 kg)
BALL_R = 0.0705
BALL_KG = 0.134
AIR_RHO, BALL_CD, MAGNUS_K = 1.2, 0.47, 1.0  # quadratic drag; Magnus force = MAGNUS_K * 0.5 rho A r (w x v)
ROLL_DECEL = 0.25  # m/s^2 on the floor (rolling resistance of a ball on a wooden court)
# contact restitution (direct spring-damper solref: -stiffness -damping; measured with a drop test at 2 ms steps)
SOLREF_FLOOR = "-20000 -16"  # floor: coefficient of restitution 0.85 (FIBA's 1.80 m -> 1.30 m)
SOLREF_BOARD = "-20000 -26"  # backboard: 0.75
SOLREF_RIM = "-30000 -45"  # ring: about 0.65

WOOD, PAINT, LINE = "0.78 0.58 0.36 1", "0.62 0.30 0.20 1", "1 1 1 1"
BALL_RGBA = "0.93 0.42 0.08 1"


def is_two_point(x: float, y: float) -> bool:
    """A field goal's value by where the shooter stood (its pelvis) at release: outside the arc = 2 points. The arc
    line belongs to the 1-point area (FIBA 3x3 Art. 6.2: "inside the arc")."""
    if abs(y) >= ARC_SIDE_Y:
        return True
    if x <= ARC_SIDE_X:
        return False
    return math.hypot(x, y) > ARC_R


def in_court(x: float, y: float, margin: float = 0.0) -> bool:
    """Inside the boundary lines (the lines are out of bounds: FIBA Art. 2.4.1)."""
    return BASE_X + margin < x < TOP_X - margin and abs(y) < HALF_W - margin


def _seg(name, x0, y0, x1, y1, w=LINE_W, rgba=LINE, z=0.0006):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = math.hypot(x1 - x0, y1 - y0) / 2
    a = math.atan2(y1 - y0, x1 - x0)
    return (
        f'<geom name="{name}" type="box" size="{half:.5f} {w / 2:.5f} 0.0005" pos="{cx:.5f} {cy:.5f} {z}" '
        f'euler="0 0 {a:.6f}" rgba="{rgba}" contype="0" conaffinity="0" group="1"/>'
    )


def _arc(name, r, a0, a1, n, w=LINE_W, rgba=LINE, cx=0.0, cy=0.0):
    out = []
    for i in range(n):
        t0, t1 = a0 + (a1 - a0) * i / n, a0 + (a1 - a0) * (i + 1) / n
        out.append(
            _seg(
                f"{name}{i}",
                cx + r * math.cos(t0),
                cy + r * math.sin(t0),
                cx + r * math.cos(t1),
                cy + r * math.sin(t1),
                w,
                rgba,
            )
        )
    return "".join(out)


def world_xml() -> str:
    """The court markings (visual), the hoop (ring, board, bracket, stanchion: they touch only the ball) and the
    ball (free body)."""
    h = []
    lx = (TOP_X - BASE_X) / 2
    # the paint and the lines (thin visual boxes on the floor)
    h.append(
        f'<geom name="paint" type="box" size="{(FT_X - BASE_X) / 2:.5f} {LANE_HALF:.5f} 0.0004" '
        f'pos="{(FT_X + BASE_X) / 2:.5f} 0 0.0004" rgba="{PAINT}" contype="0" conaffinity="0" group="1"/>'
    )
    h.append(_seg("baseline", BASE_X, -HALF_W, BASE_X, HALF_W))
    h.append(_seg("topline", TOP_X, -HALF_W, TOP_X, HALF_W))
    h.append(_seg("side_l", BASE_X, HALF_W, TOP_X, HALF_W))
    h.append(_seg("side_r", BASE_X, -HALF_W, TOP_X, -HALF_W))
    h.append(_seg("arc_l", BASE_X, ARC_SIDE_Y, ARC_SIDE_X, ARC_SIDE_Y))
    h.append(_seg("arc_r", BASE_X, -ARC_SIDE_Y, ARC_SIDE_X, -ARC_SIDE_Y))
    a = math.atan2(ARC_SIDE_Y, ARC_SIDE_X)
    h.append(_arc("arc", ARC_R, -a, a, 40))
    h.append(_seg("ft", FT_X, -FT_HALF, FT_X, FT_HALF))
    h.append(_seg("lane_l", BASE_X, LANE_HALF, FT_X, LANE_HALF))
    h.append(_seg("lane_r", BASE_X, -LANE_HALF, FT_X, -LANE_HALF))
    h.append(_arc("ftc", FT_HALF, -math.pi / 2, math.pi / 2, 16, cx=FT_X))
    h.append(_arc("nocharge", NOCHARGE_R, -math.pi / 2, math.pi / 2, 16))
    del lx
    # the ring: RIM_SEGMENTS capsules on a circle of radius RIM_R + RIM_TUBE (the inner edge at RIM_R)
    rc = RIM_R + RIM_TUBE
    hoop = f'contype="{HOOP_BIT}" conaffinity="0" condim="3"'
    for i in range(RIM_SEGMENTS):
        t0, t1 = 2 * math.pi * i / RIM_SEGMENTS, 2 * math.pi * (i + 1) / RIM_SEGMENTS
        h.append(
            f'<geom name="rim{i}" type="capsule" size="{RIM_TUBE}" fromto="{rc * math.cos(t0):.5f} '
            f'{rc * math.sin(t0):.5f} {RIM_Z} {rc * math.cos(t1):.5f} {rc * math.sin(t1):.5f} {RIM_Z}" '
            f'rgba="0.95 0.35 0.05 1" {hoop}/>'
        )
    # the bracket from the board to the ring, the board, the stanchion
    h.append(
        f'<geom name="bracket" type="box" size="{(-BOARD_X - rc) / 2:.5f} 0.02 0.008" '
        f'pos="{(BOARD_X - rc) / 2:.5f} 0 {RIM_Z - 0.01}" rgba="0.95 0.35 0.05 1" {hoop}/>'
    )
    bz = BOARD_Z0 + BOARD_HALF[1]
    h.append(
        f'<geom name="board" type="box" size="{BOARD_THICK / 2:.5f} {BOARD_HALF[0]:.5f} {BOARD_HALF[1]:.5f}" '
        f'pos="{BOARD_X - BOARD_THICK / 2:.5f} 0 {bz:.5f}" rgba="0.92 0.95 1 0.55" {hoop}/>'
    )
    h.append(
        f'<geom name="board_box" type="box" size="0.002 {0.295 * SCALE:.4f} {0.225 * SCALE:.4f}" '
        f'pos="{BOARD_X + 0.001:.5f} 0 {BOARD_Z0 + 0.15 * SCALE + 0.225 * SCALE:.5f}" rgba="1 1 1 1" '
        f'contype="0" conaffinity="0" group="1"/>'
    )
    arm_x0 = BOARD_X - BOARD_THICK
    h.append(
        f'<geom name="pole_arm" type="box" size="{(arm_x0 - POLE_X) / 2:.5f} 0.04 0.04" '
        f'pos="{(arm_x0 + POLE_X) / 2:.5f} 0 {bz:.5f}" rgba="0.15 0.15 0.18 1" {hoop}/>'
    )
    h.append(
        f'<geom name="pole" type="box" size="0.12 0.18 {bz / 2:.5f}" pos="{POLE_X - 0.12:.5f} 0 {bz / 2:.5f}" '
        f'rgba="0.15 0.15 0.18 1" {hoop}/>'
    )
    # the net (drawn as a cone of thin capsules; its effect on the ball: world.World._ball_forces)
    for i in range(12):
        t = 2 * math.pi * i / 12
        h.append(
            f'<geom name="net{i}" type="capsule" size="0.002" fromto="{rc * math.cos(t):.4f} {rc * math.sin(t):.4f} '
            f"{RIM_Z} {NET_BOTTOM * RIM_R * math.cos(t + 0.3):.4f} {NET_BOTTOM * RIM_R * math.sin(t + 0.3):.4f} "
            f'{RIM_Z - NET_DEPTH:.4f}" rgba="1 1 1 0.8" contype="0" conaffinity="0" group="1"/>'
        )
    # the ball: touches the robots through the contact bits, the floor and the hoop through explicit pairs
    I = 2.0 / 3.0 * BALL_KG * BALL_R**2
    h.append(
        f'<body name="ball" pos="2 0 {BALL_R}"><freejoint name="ball"/>'
        f'<inertial pos="0 0 0" mass="{BALL_KG}" diaginertia="{I:.3e} {I:.3e} {I:.3e}"/>'
        f'<geom name="ball" type="sphere" size="{BALL_R}" rgba="{BALL_RGBA}" contype="{BALL_BIT}" '
        f'conaffinity="{ROBOT_MASK}" condim="6" friction="0.8 0.01 0.002" mass="0"/></body>'
    )
    return "".join(h)


def contact_xml() -> str:
    """Explicit ball pairs: floor, ring, bracket, board, stanchion (per-pair restitution)."""
    fr = 'friction="0.7 0.7 0.005 0.0003 0.0003" condim="6"'
    out = [f'<pair geom1="ball" geom2="floor" solref="{SOLREF_FLOOR}" {fr}/>']
    out += [f'<pair geom1="ball" geom2="rim{i}" solref="{SOLREF_RIM}" {fr}/>' for i in range(RIM_SEGMENTS)]
    out += [
        f'<pair geom1="ball" geom2="{g}" solref="{SOLREF_BOARD}" {fr}/>'
        for g in ("bracket", "board", "pole_arm", "pole")
    ]
    return "".join(out)


def equality_xml(robots) -> str:
    """The grip (D18, the Dex3-1 hand): per robot two point constraints (left and right palm to the ball's centre),
    off until the hand closes on the ball, anchored where the ball is."""
    out = []
    for r in robots:
        for side in ("left", "right"):
            out.append(
                f'<connect name="{r}_grip_{side}" body1="{r}_{side}_wrist_yaw_link" body2="ball" '
                f'anchor="0 0 0" active="false" solref="0.01 1"/>'
            )
    return "".join(out)


VISUAL = (
    '<headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>'
    '<quality shadowsize="2048"/><global offwidth="1280" offheight="720"/>'
)
