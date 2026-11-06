"""The court, the hoop and the ball of basketball3x3: the official FIBA 3x3 half court (Official 3x3 Basketball Rules
2024, Art. 2-3; the court markings, the backboard, the ring and the net of the FIBA Official Basketball Rules 2024,
Art. 2 and its Basketball Equipment) at full size, the ring at the official 3.05 m, with two deviations (sport.toml D1;
data: study C of 2026-10-22/23, COURT_STUDY.md sections 4 and 6):

  the ball   FIBA's 3x3 ball (size 6, circumference 0.72-0.74 m, 580-620 g: FIBA 3x3 Equipment appendix, December
             2024, 5.7 Table 1) times BALL_SCALE = 0.6 in size (0.141 m) and 0.6^3 in mass (0.134 kg), with FIBA's
             rebound (the 2024 drop test, SOLREF_FLOOR below): sized by the hand, not by the court. The
             G1's hand is the Dex3-1 (175 x 88 x 77 mm, three fingers; its largest grasped object 0.5 kg, "a 5 cm round
             hard object", unitree.com/Dex3-1): it cannot hold the 0.23 m, 0.6 kg ball in one hand (D18: one hand
             holds the ball).
  the ring   its inner diameter 0.34 m = RING_X (1.25) x the ring proportioned to this ball (FIBA's 0.45 m x 0.6 =
             0.27 m). Study C's feasibility grid (16 spots per court, an upper-bound free-standing whole-body thrower
             with the real limits and the Dex3-1's mass, the world's ball physics, the 2 ms release jitter; a spot
             passes at >= 90 % and the thrower standing 1 s after): ring 3.05 m on this floor passes 15/16 with the
             0.34 m ring (the weakest passing spot 0.96, the arc 0.976) and 8/16 with the 0.27 m one (the arc 0.89,
             the 7.73 m spot 0.55). Re-run on this world (world.FRICTION_CONE elliptic, C's search re-run on it):
             15/16 with the 0.34 m ring, the arc 0.95 (sport.toml D1).

RIM_Z is the ring's height, one named constant: FIBA's official 3.05 m (the owner's default, 2026-10-26); FIBA
mini-basketball's 2.60 m (the youth game, for players of about the G1's height) is the one-line switch RIM_Z = 2.60
(study C: 16/16 spots, the weakest 0.948). The backboard (its lower edge 0.15 m below the ring, its front 0.151 m behind
the ring's inner edge), the bracket and the net follow the ring. Every length on the floor is FIBA's: 15 x 11 m, the
2-point arc 6.75 m, the no-charge semicircle 1.25 m, the lines 0.05 m wide (low-9 and earlier scaled the floor by
0.375 and the hoop by 0.6; the floor's scale rested partly on the walking policy's speed: removed).

World frame: the origin is the floor point under the ring's centre, +x points from the baseline into the court, +y
to the left when facing +x, z up. Both teams attack this one basket, so the frame is the same for both.
"""

from __future__ import annotations

import math

RIM_Z = 3.05  # the ring's height (FIBA: 3.05 m; D1; FIBA mini-basketball 2.60 m: the one-line switch)
BALL_SCALE = 0.6  # the ball (and the ring proportioned to it) against FIBA's 3x3 ball (D1: sized by the Dex3-1 hand)
RING_X = 1.25  # the ring's inner diameter: 1.25 x the ring proportioned to the ball (D1, study C's grid)

# contact bits of the scene (world.scene_xml gives robot k bit k on its collision geoms)
ROBOT_MASK = 0b111111
BALL_BIT, FLOOR_BIT, HOOP_BIT = 1 << 6, 1 << 7, 1 << 8

# court (FIBA 3x3 Art. 2: a 15 x 11 m half court; FIBA OBR Art. 2: the ring's centre 1.575 m from the baseline's inner
# edge, the 2-point arc 6.75 m from the point under it with straight parts 0.90 m from the sidelines, the free-throw
# line's far edge 5.80 m from the baseline, the restricted area 4.90 m wide, the no-charge semicircle 1.25 m, the
# lines 0.05 m wide and part of the area they bound)
HALF_W = 7.5  # sidelines at |y| = 7.5
BASE_X = -1.575  # the baseline
TOP_X = BASE_X + 11.0  # the far boundary line: x = 9.425
ARC_R = 6.75  # the 2-point arc's radius
ARC_SIDE_Y = HALF_W - 0.9  # its straight parts: |y| = 6.6
ARC_SIDE_X = math.sqrt(ARC_R**2 - ARC_SIDE_Y**2)  # where they meet the arc: x = 1.415
FT_X = BASE_X + 5.8  # the free-throw line's far edge: x = 4.225
FT_HALF = 1.8  # the free-throw line is 3.6 m long
LANE_HALF = 2.45  # the restricted area (paint): 4.9 m wide, from the baseline to the FT line
NOCHARGE_R = 1.25  # the no-charge semicircle
LINE_W = 0.05
FLOOR_HALF = 12.0  # the floor plane drawn (its collision is unbounded): the court, the stanchion and the run-off

# hoop (FIBA OBR equipment: ring 3.05 m high, inner diameter 0.45 m, tube 16-20 mm; backboard 1.80 x 1.05 m, at least
# 0.03 m thick, its lower edge 2.90 m (0.15 m below the ring), its front 0.151 m behind the ring's inner edge, the inner
# rectangle 0.59 x 0.45 m with its base line level with the ring; the stanchion's padding at least 2 m behind the
# baseline; the net 0.40-0.45 m long)
RIM_R = 0.225 * BALL_SCALE * RING_X  # the ring's inner radius: 0.16875 m (diameter 0.34 m, D1)
RIM_TUBE = 0.009  # ring tube radius (FIBA: 16-20 mm diameter)
RIM_SEGMENTS = 24
BOARD_X = -(RIM_R + 0.151)  # the board's front face: x = -0.3198
BOARD_HALF = (0.9, 0.525)  # half width (y), half height (z): 1.80 x 1.05 m
BOARD_THICK = 0.03
BOARD_Z0 = RIM_Z - 0.15  # its lower edge: 2.90 m at the official ring
POLE_X = BASE_X - 2.0  # the stanchion's front: x = -3.575
# the net (FIBA: 0.40-0.45 m long): a cone under the ring, its bottom 0.6 x the ring's radius. Not simulated as cloth: a
# ball that went down through the ring is slowed until it falls out of the net's bottom (world.World._ball_forces), its
# horizontal velocity with the time constant NET_TAU_H, its vertical one with NET_TAU_Z (ESTIMATES: a made basket drops
# under the ring, as through a real net; without the net it flew on past the baseline at about 2.8 m/s)
NET_DEPTH, NET_BOTTOM = 0.45, 0.6
NET_TAU_H, NET_TAU_Z = 0.03, 0.15

# ball (FIBA 3x3 ball x BALL_SCALE, D1: diameter 0.141 m; 0.134 kg). The ball's physics is layer C of the realism rules
# (low-11, agent U's audit of 2026-10-28): every number below is tagged MEASURED / SOURCE or ESTIMATE
BALL_R = 0.0705
BALL_KG = 0.134
AIR_RHO = 1.2
BALL_CD = 0.54  # quadratic drag; SOURCE: Okubo and Hubbard 2010 (Procedia Eng. 2(2) 3281, a basketball's Cd identified
# from flight video), as used by Min 2016 (arXiv:1606.08145, p. 4); low-10 had 0.47, the smooth-sphere textbook value
MAGNUS_K = 1.0  # Magnus force = MAGNUS_K * 0.5 rho A r (w x v), i.e. a lift coefficient R w / v (ESTIMATE: the common
# approximation; no basketball measurement found)
ROLL_DECEL = 0.25  # m/s^2 on the floor (ESTIMATE: no measurement of a basketball rolling on hardwood found)
# The ball's contacts (direct spring-damper solref: -stiffness -damping; measured at 1 ms steps, the world's drag on:
# tests C1-C3). All three surfaces share the ball's stiffness (the ball deforms the same whatever it hits): about 13 ms of
# contact and 22 mm at 6 m/s (a real basketball's vertical contact: about 15 ms, Cross 2002, Sec. III)
SOLREF_FLOOR = "-60000 -36"  # floor: e 0.80. SOURCE: FIBA OBR 2024 Basketball Equipment 2.4 and the 3x3 appendix 5.7:
# dropped from 1,800 mm it rebounds to 1,035-1,085 mm, both to the ball's underside (this ball, with its drag: about
# 1.07 m). low-10 had "-20000 -16" (e 0.84, 1.16 m) from FIBA's 2014 rule (1,200-1,400 mm to the ball's top)
SOLREF_BOARD = "-60000 -45"  # backboard: e 0.75-0.76. SOURCE: FIBA OBR 2024 Equipment 1.1.9 and the 3x3 appendix 3.1.8:
# a ball dropped onto the backboard from 1.8 m rebounds at least 50 % of that height (here 54 %)
SOLREF_RIM = "-60000 -66"  # ring: e about 0.65 (ESTIMATE: FIBA rates the ring and its support by a weighted mass dropped
# on the ring, 35-50 % of the impact energy absorbed, OBR 2024 Equipment 1.2.7; no ball-on-ring restitution published)
SOLREF_FRICTION = "0.02 1"  # the friction rows of every ball pair (MuJoCo's pair solreffriction): without it they take
# the direct solref's damping and friction acts as a weak damper (mu 0.04-0.13 in a bounce: a ball came off the floor,
# the board and the ring nearly without spin). With it: sliding mu 0.61; Cross 2002 (Am. J. Phys. 70, 1093, Tables
# II-III), a bounce at 66 deg and 2.4 m/s: e_x 0.69 (real 0.70), R w / v_x 0.63 (real 1.27: a rigid sphere cannot
# spin past rolling, a real ball's tangential compliance can)
PAIR_FRICTION = (0.7, 0.7, 0.005, 0.0003, 0.0003)  # ball x floor / ring / board: sliding (2), torsional, rolling (2)
# (ESTIMATE: Okubo and Hubbard 2010 measured ball-rim and ball-board friction, their values not accessible here)
SOLREF_BALL = "-20000 -28"  # the ball's geom: its contacts with the robots (the hands' boxes, the links): e 0.68 off the
# torso and 0.76 off the hand's box, the robot held rigid (ESTIMATE: no robot data; a ball off a hard shell rebounds
# about as off a hard floor or glass; low-10 had MuJoCo's default, e 0.1: the ball dropped dead off every robot)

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
        f'<geom name="board_box" type="box" size="0.002 0.295 0.225" '
        f'pos="{BOARD_X + 0.001:.5f} 0 {RIM_Z + 0.225:.5f}" rgba="1 1 1 1" '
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
        f'conaffinity="{ROBOT_MASK}" condim="6" friction="0.8 0.01 0.002" solref="{SOLREF_BALL}" mass="0"/>'
        f"</body>"
    )
    return "".join(h)


def contact_xml() -> str:
    """Explicit ball pairs: floor, ring, bracket, board, stanchion (per-pair restitution, SOLREF_FRICTION on the
    friction rows)."""
    fr = f'friction="{" ".join(map(str, PAIR_FRICTION))}" solreffriction="{SOLREF_FRICTION}" condim="6"'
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
