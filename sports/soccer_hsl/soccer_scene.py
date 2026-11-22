"""The robot soccer scene (MuJoCo 3.3.7): a pitch with two goals, a ball and 2 x N full Booster humanoids.

No torch here: the render workers and the (external) broadcast renderer build the same model from this file alone
(and the robot library's bodies/ next to the sport: bodies/vendor_body.py and the body entries).

Team size N (SOCCER_TEAM_SIZE, 2 or 5) picks the pitch (PITCHES):
  N = 2   the compact 10 x 7 m pitch with boards on the touchlines and goal lines (the earlier 2 v 2 tasks);
  N = 5   the RoboCup HSL 2026 M-Field (14 x 9 m, Large Division goals), no boards: a 1.5 m border strip (the
          "carpet") around the lines; the ball leaving the field is restarted by the referee (kick-in, goal kick,
          corner kick) and a robot leaving the carpet is penalized (soccer.py).

World frame (metres): x along the pitch, team A attacks +x (team B's goal at x = +HALF_L), team B attacks -x; y to
team A's left; z up. Each team's own frame is the world frame for A and the world turned 180 degrees about z for B, so
every team attacks +x in its own frame.

Robots (world soccer-rc-9, 2026-10-27 "match real HSL completely"): the FULL official robots of the robot library,
one body for every robot of a match (SOCCER_BODY): bodies/booster_t1_23dof (the Booster T1, 23 DoF: head 2, arms
2 x 4, waist 1, legs 2 x 6; the default) or bodies/booster_t2 (the Booster T2, 31 DoF), each the vendor's official
MJCF with the vendor's joint ranges, armature and torque-speed curves (bodies/vendor_body.py mount(): one torque motor
per joint, the entry's self-collision pairs). 2 N copies with the prefixes A1: ... AN: B1: ... BN:. Contacts: each
robot's collision geoms carry a contact bit of their own (ROBOT_BIT): they collide with the floor, the ball, the
goals, the boards and every other robot, never with their own body except through the entry's explicit
self-collision pairs. Up to soccer-rc-8 the robots were the sai-mujoco Booster T1 lower body (12 leg joints, no arms
or head). Foot-turf contact: the floor's stiff contact mixed with MuJoCo's default on the robot's side, as the skills
were trained (FOOT_SOLREF below). Head camera: the vendor's camera on
the head pitch link (BODY_WORLD cam_pos, cam_pitch_deg; T1: booster_assets' head_realsense_rgb_link, 8 degrees below
the head's axis), 80 degree vertical field of view: it turns and tilts with the head joints. Tactical cameras (one per
team, the same view in each team's frame): high above the middle of that team's touchline (its own right-hand side
when attacking +x), looking at the pitch: the whole field in one image.
"""
from __future__ import annotations

import importlib
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

import mujoco

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # sim/ in a task (bodies/ next to sport/); sports/ in a checkout
_LIB = _ROOT if os.path.isdir(os.path.join(_ROOT, "bodies")) else os.path.dirname(_ROOT)
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)

# The robots (world soccer-rc-9): one full vendor body entry of the robot library for every robot of a match.
BODIES = ("booster_t1_23dof", "booster_t2")
BODY_NAME = os.environ.get("SOCCER_BODY", "booster_t1_23dof")
if BODY_NAME not in BODIES:
    raise ValueError(f"SOCCER_BODY must be one of {list(BODIES)}")
# The world's own numbers per body (the rest comes from the entry, bodies/<name>/body.toml):
#   head_link     the link the head camera sits on (the head pitch link: the camera turns and tilts with the head)
#   cam_pos       the camera's position in that link (T1: booster_assets T1_23dof.xml head_realsense_rgb_link; T2: the
#                 vendor's MJCF has no camera frame, an ESTIMATE in front of the head link's centre)
#   cam_pitch_deg the camera's pitch below the head link's x axis (T1: the same link, 8.0 degrees; T2: as the T1)
#   robot_r       the GameController autoreferee's PlayerPose radius (a robot's approximate radius at ground level
#                 standing upright: the circle round its standing footprint; ESTIMATES from the feet's collision
#                 boxes: T1 feet 0.22 m long, outer edges about 0.31 m apart; T2 0.22 m, 0.27 m)
#   athlete_head  (yaw, pitch) the Athlete track's skill layer holds the head at (rad): the camera 25 degrees below the
#                 horizon (8 + 17), as the head cameras of the earlier worlds; since soccer-rc-11 the hold of `look`
#   skill_head_obs (yaw, pitch) what the learned skills read of the head joints (soccer.HEAD_OBS "hold", speeds 0):
#                 the head angles they were trained with, MEASURED: the skills were trained with the
#                 head target at athlete_head on the platform PD, where the T1's soft head (kp 1.14) sagged to a pitch
#                 of 0.64 (walking, sd 0.05) and the T2's stiffer one to 0.325; read at 0.30 the T1's walking skill
#                 falls within seconds (18 falls in 12 s of ready), read at 0.55-0.72 it walks
BODY_WORLD = {
    "booster_t1_23dof": dict(head_link="aahead_pitch_link", cam_pos=(0.063961, -0.0115, 0.108406), cam_pitch_deg=8.0,
                             robot_r=0.20, athlete_head=(0.0, 0.30), skill_head_obs=(0.0, 0.64)),
    "booster_t2": dict(head_link="head_pitch_link", cam_pos=(0.09, 0.0, 0.07), cam_pitch_deg=8.0,
                       robot_r=0.20, athlete_head=(0.0, 0.30), skill_head_obs=(0.0, 0.325)),
}
BW = BODY_WORLD[BODY_NAME]


def load_body(name: str = BODY_NAME):
    """The robot library's entry (bodies/<name>/body.py load(): a bodies.vendor_body.VendorBody)."""
    return importlib.import_module(f"bodies.{name}.body").load()


BODY = load_body()
TEAM_SIZE = int(os.environ.get("SOCCER_TEAM_SIZE", "3"))
# The pitch (soccer-rc-1, RoboCup HSL Rule Book 2026 v1.1.1; lines are part of the area they bound): the Booster T1
# (1.18 m, about 30 kg) is in the Large division (Law 3.5: Middle <= 25 kg), which plays on the M-Field or the L-Field
# (Law 1.6); every team size uses the M-Field (Law 1.6 table "Exemplary field dimensions": 14 x 9 m, goal area 1 x 4 m,
# penalty area 3 x 6 m, penalty mark 2.0 m, centre circle 3.0 m diameter, corner arcs 0.5 m, border strip >= 1 m) with
# the Large division's goal (Law 1.7: 2.6-3.1 x 1.8-2.0 m, 1.0-2.0 m deep: the smallest). No boards: the ball leaving
# the field is restarted by the referee (kick-in, goal kick, corner kick) and a robot leaving the carpet is penalized.
# Team size: 3 = the Large division's Foundation configuration at full strength (Law 3.2, with a goalkeeper; the
# official soccer-rc formats), 2 = short-handed (legal: Law 3.2 sets a maximum), 5 = Advanced.
_M_FIELD = dict(half_l=7.0, half_w=4.5, goal=(2.6, 1.8, 1.0), center_r=1.5, pen_mark=2.0, pen_area=(3.0, 6.0),
                goal_area=(1.0, 4.0), boards=False, border=1.0, corner_arc=0.5)
PITCHES = {2: _M_FIELD, 3: _M_FIELD, 5: _M_FIELD}
if TEAM_SIZE not in PITCHES:
    raise ValueError(f"SOCCER_TEAM_SIZE must be one of {sorted(PITCHES)}")
PITCH = PITCHES[TEAM_SIZE]
ROBOTS = tuple(f"{t}{i}" for t in "AB" for i in range(1, TEAM_SIZE + 1))
TEAM_OF = {r: r[0] for r in ROBOTS}
HALF_L, HALF_W = PITCH["half_l"], PITCH["half_w"]
LINE_W = 0.05
GOAL_W, GOAL_H, GOAL_D = PITCH["goal"]          # inner width / height of the mouth, depth
POST_R = 0.05                                   # post radius (HSL: posts 7-12 cm wide)
CENTER_R = PITCH["center_r"]                    # centre circle radius (also the free kicks' avoidance radius)
PEN_MARK = PITCH["pen_mark"]                    # penalty mark distance from the goal line
PEN_AREA = PITCH["pen_area"]                    # penalty area length x width
GOAL_AREA = PITCH["goal_area"]                  # goal area length x width
BOARDS = PITCH["boards"]                        # boards on the lines (2 v 2) or an open field with a border strip
BORDER = PITCH["border"]                        # border strip ("carpet" beyond the lines; HSL: at least 1 m)
CORNER_ARC = PITCH["corner_arc"]
BOARD_T, BOARD_H = 0.05, 0.30       # board thickness and height (outside the lines)
# where a robot may stand: on the carpet (the boards' inside for 2 v 2)
PLAY_X, PLAY_Y = HALF_L + BORDER, HALF_W + BORDER
BALL_R, BALL_DENSITY = 0.11, 81.0   # FIFA size 5 (sai-mujoco's ball: 0.452 kg)
# The ball's contacts (soccer-2v2-8; before: MuJoCo's default critically damped contact, a 2 m drop rebounded 0.01 m):
# priority 1, so every contact of the ball (turf, robots, posts, boards) uses its solref. World soccer-rc-9 (the 5 ms
# physics step of the full-body robots): [0.06, 0.17], a 60 ms time constant and a damping ratio of 0.17, i.e. a
# contact stiffness of 1 / (dmax tc dr)^2 -> about 100 rad/s, a contact of about 30 ms (6 physics steps, as soccer-rc-2
# designed it at 2 ms). A 2 m drop on the turf rebounds 0.65-0.82 m (FIFA Quality Programme for Football Turf:
# 0.60-1.00 m); the vertical coefficient of restitution is 0.57-0.71 at every speed 1-20 m/s (0.64 at 0.5 m/s), at most
# 0.77 at shallow angles; a ball arriving at 50 km/h at 15 degrees keeps about 70 % of its horizontal speed (FIFA:
# 45-80 %). [0.03, 0.14] (soccer-rc-2 .. -8, at 2 ms) at the 5 ms step resolved a contact in 2-3 steps: the
# restitution then jumped between 0.54 and 0.97 with the contact's phase in the step (a lob could come off the turf at
# nearly its full speed). Up to soccer-rc-1 [0.01, 0.15] at 2 ms: 0.52-1.20.
# tests/test_soccer_hsl.py test_exploit_ball_bounce_never_gains_energy sweeps it. A size 5 ball is a thin shell:
# moment of inertia 2/3 m R^2 (a solid sphere's 2/5 before), so a ball struck at its centre keeps 3/5 of its speed once
# it rolls (5/7 before).
BALL_SOLREF = (0.06, 0.17)
BALL_SHELL = True
BALL_RGBA = (1.0, 1.0, 1.0, 1.0)    # soccer-rc-1: the classic white ball with 12 black pentagons (the texture; orange
BALL_TEXTURE = "ball_texture.png"   # up to soccer-2v2-11); models/make_ball_texture.py makes the cube texture
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
# The goal nets (soccer-rc-1, NEXTSOC): soft. Up to soccer-2v2-11 a ball hitting the net (rigid boxes) bounced back
# with most of its speed. Now the net boxes have contact priority 2 (over the ball's 1) with a slow, overdamped
# contact (a 50 ms time constant, damping ratio 2, a soft impedance): a ball driven into the net sinks in a few
# centimetres and drops with little rebound (measured: review/screening/soccer_rc_data, net drill), as a real net does
# (the table-tennis net of TTPHYS: about 0.15-0.2 of the speed left). The collision boxes are 8 cm thick, outside the
# goal (no tunnelling at 10 m/s); the drawn net stays 2 cm thick.
NET_SOLREF = (0.05, 2.0)
NET_SOLIMP = (0.3, 0.9, 0.03, 0.5, 2.0)
NET_FRICTION = (0.8, 0.005, 0.0001)
NET_T = 0.04                        # half the collision thickness
# The nets' backstop (soccer-rc-33): a fast ball went straight through the soft boxes (a ball at 12 m/s covers 0.6 m in
# the 50 ms time constant: back net held up to about 6-8 m/s, side nets up to 8, the roof up to 14; the official team
# matches' 11-14 m/s shots left through the back net after the goal had counted). Behind each soft box a stiff,
# overdamped box that only the ball touches (contype 0, conaffinity 1: no robot, the floor or the posts) catches what the
# soft net does not, as a real net's frame and its tied-back mesh do; a ball the soft net holds never reaches it.
# Time constant 30 ms, damping ratio 2: a 6-16 m/s ball stops within 0.26 m of the drawn net and comes back at about
# 1 m/s (at most 2.6; a stiffer 10 ms stop threw some back at 7 m/s, fighting the soft box it overlaps); 30 cm thick.
# The goal is counted at the line, before the net: no score changes.
NET_STOP_SOLREF = (0.03, 2.0)
NET_STOP_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
NET_STOP_T = 0.15                   # half the backstop's thickness
NET_STOP_X = 2 * BALL_R + 0.03      # the side and roof backstops begin this far behind the goal line
IDENTITY_VERSION = "team-colour-number/2"         # /2: big digits front and back only, no vendor marks
TEAM_RGB = {"A": (40, 90, 245), "B": (230, 40, 40)}
ROBOT_NUMBERS = {r: int(r[1:]) for r in ROBOTS}
TEAM_RGBA = {r: tuple(v / 255 for v in TEAM_RGB[TEAM_OF[r]]) + (1.0,) for r in ROBOTS}
CAM_POS_HEAD = tuple(BW["cam_pos"])          # the head camera in the head link (BODY_WORLD)
CAM_PITCH_DEG = float(BW["cam_pitch_deg"])   # below the head link's x axis
CAM_FOVY_DEG = 80.0
TILE = (480, 360)                   # head-camera image size (width, height)
# The tactical camera (a coach's view of the whole pitch from high above its own touchline; one per team, the same
# view in each team's frame): position (team frame), the point it looks at, vertical field of view, image size.
TAC_TILE = (960, 600)
TAC_POS = (0.0, -(HALF_W + BORDER + 4.0), 1.5 * HALF_L)
TAC_LOOK = (0.0, -0.2 * HALF_W, 0.0)
TAC_FOVY_DEG = 45.0
FLOOR_FRICTION = (0.481519156, 0.00245215325, 0.0001)   # sai-mujoco's football scene (seed 0); MuJoCo takes the larger
# of two geoms' friction, so a T1 foot (1.0, sai-mujoco's default) meets the turf with mu = 1.0, inside the 0.8-1.3 of
# studs on artificial turf (Kuhlman 2010); 0.48 never acts on a robot (the ball's own priority-1 contact ignores it).
# Foot-turf contact (soccer-2v2-11, internal design notes, user decision D2 2026-10-16): near-rigid. Up to
# soccer-2v2-10 the floor kept sai-mujoco's soft contact (solref 0.02 = a 20 ms time constant, solimp dmin 0, pyramidal
# cone, impratio 1): a loaded foot sank 2.5-5 mm and crept along the turf with the friction force far below mu N (a
# 31.6 kg block pushed at 40 / 80 % of mu N crept at 0.8 / 4.3 cm/s; rigid Coulomb friction: 0), and 93 % of the
# sliding of the trained gaits was inside the friction cone. Now the floor and the feet: a 4 ms time constant (2 physics
# steps, the smallest MuJoCo keeps stable), impedance 0.95-0.99 over 1 mm, an elliptic friction cone and impratio 10
# (MuJoCo's recommendation for no-slip friction): the block stays put up to mu N and slides by Coulomb's law above it;
# sinking 0.1 mm; the released walking policy of soccer-rc-8 walked as before (slip 0.13 -> 0.04 m per m walked).
FLOOR_SOLREF = (0.010, 1.0)     # soccer-rc-9: the physics step is the body entries' 5 ms (bodies/realism.py rule A + B);
                                # MuJoCo's smallest stable time constant is two physics steps (10 ms; up to soccer-rc-8
                                # 4 ms = two 2 ms steps): still near-rigid (a loaded foot sinks about 0.5 mm)
FLOOR_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
# soccer-rc-9: the robots' feet (the bodies "*ankle_roll_link") keep MuJoCo's default contact parameters, as every other
# robot geom: a foot-turf contact mixes them with the floor's (equal solmix: solref (0.015, 1.0), solimp (0.925, 0.97,
# 0.001, 0.5, 2)), exactly as the skills were trained (its skill_env.py sets only the floor). With the feet at the
# floor's (0.010, 1.0), (0.95, 0.99, ...) (a stiffer contact than training) the frozen walking skill v1 fell after 2-4 s
# standing still and after 7 s walking at 1 m/s; with the training's contact it stood 20 s and walked 20 s without a
# fall (seed sweep, 2026-10-27). Up to soccer-rc-8 the feet had the floor's near-rigid 4 ms contact (D2 above)
FOOT_SOLREF, FOOT_SOLIMP = (0.02, 1.0), (0.9, 0.95, 0.001, 0.5, 2.0)
# The foot-ball contact (soccer-rc-9): its own contact pair with sliding friction 0.50, every other
# parameter the ball's (BALL_SOLREF, BALL_SOLIMP). Source: Tan, Weizman, Alam, Fuss, "The Coefficient of Friction of
# Soccer Balls", Proceedings 49(1):92 (ISEA 2020): nine size-5 match balls sliding on leather (a boot upper's
# material), 0.37-0.63; 0.50 is the middle of that range. Before, the ball's priority-1 friction 1.0 applied to the
# feet too: a foot pushing the ball flat at its centre height (elliptic cone, impratio 10: near no-slip) pressed it into
# the turf, and the turf's friction took most of the push (a free 2 kg foot at 6 m/s: ball 3.3-3.5 m/s; without that
# friction 7.9-8.2 m/s, as restitution 0.62 predicts; internal design notes 4.4). The ball's other
# contacts (turf, posts, nets, the robots' other links) are unchanged.
FOOT_BALL_FRICTION = 0.50
BALL_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2)
CONE = mujoco.mjtCone.mjCONE_ELLIPTIC                    # global options (all contacts; the ball keeps its own solref)
IMPRATIO = 10.0


def cam_quat(pitch_deg: float = CAM_PITCH_DEG) -> np.ndarray:
    """The head camera's orientation in the head link's frame: looking along +x, pitched pitch_deg down (MuJoCo's
    camera frame: it looks along -z, image up = +y)."""
    p = np.deg2rad(pitch_deg)
    f = np.array([np.cos(p), 0.0, -np.sin(p)])
    up = np.array([np.sin(p), 0.0, np.cos(p)])
    z, y = -f, up
    x = np.cross(y, z)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).reshape(-1))
    return q


def cam_to_head() -> list:
    """4x4 transform from the camera frame (x right, y down, z forward: OpenCV) to the head link's frame (x forward, y
    left, z up at zero head angles). cam_to_trunk of the world (soccer.World.cam_to_trunk) adds the head joints."""
    p = np.deg2rad(CAM_PITCH_DEG)
    fwd = np.array([np.cos(p), 0.0, -np.sin(p)])
    down = -np.array([np.sin(p), 0.0, np.cos(p)])
    right = np.cross(down, fwd)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, CAM_POS_HEAD
    return T.round(6).tolist()


def intrinsics(w: int = TILE[0], h: int = TILE[1], fovy_deg: float = CAM_FOVY_DEG) -> list:
    fy = 0.5 * h / np.tan(np.deg2rad(fovy_deg) / 2)
    return [[round(fy, 4), 0.0, w / 2], [0.0, round(fy, 4), h / 2], [0.0, 0.0, 1.0]]


def _look_rot(pos, look):
    """Rotation matrix (columns: camera x right, y up, z backwards; MuJoCo's camera frame) of a camera at `pos`
    looking at `look` with world z up."""
    f = np.asarray(look, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return np.stack([x, y, -f], 1)


def tac_pose(team: str):
    """World position and MuJoCo quaternion of a team's tactical camera (team B's: team A's turned 180 degrees)."""
    s = 1.0 if team == "A" else -1.0
    pos = np.array([s * TAC_POS[0], s * TAC_POS[1], TAC_POS[2]])
    look = np.array([s * TAC_LOOK[0], s * TAC_LOOK[1], TAC_LOOK[2]])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, _look_rot(pos, look).reshape(-1))
    return pos, q


def tac_to_team() -> list:
    """4x4 transform from the tactical camera's frame (OpenCV: x right, y down, z forward) to the team frame; the same
    for both teams."""
    R = _look_rot(TAC_POS, TAC_LOOK)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = R[:, 0], -R[:, 1], -R[:, 2], TAC_POS
    return T.round(6).tolist()


def _box(body, name, pos, size, rgba, collide=True, **kw):
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(size), rgba=list(rgba), **kw)
    if not collide:
        g.contype = 0; g.conaffinity = 0
    return g


def _lines(wb):
    """Field markings: thin boxes just above the floor, no collision."""
    w, z, hz = LINE_W / 2, 0.0006, 0.0005
    white = (0.95, 0.95, 0.95, 1)
    segs = []                                        # (x0, y0, x1, y1)
    L, W = HALF_L - w, HALF_W - w
    segs += [(-L, -W, L, -W), (-L, W, L, W), (-L, -W, -L, W), (L, -W, L, W), (0, -W, 0, W)]
    for s in (-1, 1):
        for (ln, wd) in (PEN_AREA, GOAL_AREA):
            x0, x1 = s * L, s * (HALF_L - ln + w)
            segs += [(x0, -wd / 2 + w, x1, -wd / 2 + w), (x0, wd / 2 - w, x1, wd / 2 - w), (x1, -wd / 2 + w, x1, wd / 2 - w)]
    for i, (x0, y0, x1, y1) in enumerate(segs):
        c = ((x0 + x1) / 2, (y0 + y1) / 2, z)
        size = (abs(x1 - x0) / 2 + w, abs(y1 - y0) / 2 + w, hz)
        _box(wb, f"line_{i}", c, size, white, collide=False)
    n = 48 if CENTER_R <= 1.0 else 72                # centre circle as short boxes
    for i in range(n):
        a = 2 * np.pi * (i + 0.5) / n
        r = CENTER_R - w
        g = wb.add_geom(name=f"circle_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[r * np.cos(a), r * np.sin(a), z],
                        size=[w, np.pi * r / n + 0.004, hz], rgba=list(white))
        g.quat = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        g.contype = 0; g.conaffinity = 0
    for i, x in enumerate((0.0, -(HALF_L - PEN_MARK), HALF_L - PEN_MARK)):
        _box(wb, f"mark_{i}", (x, 0, z), (0.05, 0.05, hz), white, collide=False)
    if CORNER_ARC:                                   # quarter circles at the corners (HSL Law 1)
        j = 0
        for sx in (-1, 1):
            for sy in (-1, 1):
                for i in range(6):
                    a = (i + 0.5) / 6 * np.pi / 2
                    r = CORNER_ARC - w
                    px, py = sx * (HALF_L - r * np.cos(a)), sy * (HALF_W - r * np.sin(a))
                    g = wb.add_geom(name=f"arc_{j}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[px, py, z],
                                    size=[w, np.pi * r / 12 + 0.004, hz], rgba=list(white))
                    ang = np.arctan2(py - sy * HALF_W, px - sx * HALF_L)
                    g.quat = [np.cos(ang / 2), 0, 0, np.sin(ang / 2)]
                    g.contype = 0; g.conaffinity = 0
                    j += 1


def _goal(wb, s, rgba_post=(1, 1, 1, 1)):
    """Goal at x = s * HALF_L (posts on the goal line, the net behind)."""
    tag = "A" if s < 0 else "B"                     # the goal team A defends is at -x
    x = s * (HALF_L + POST_R)
    for side in (-1, 1):
        wb.add_geom(name=f"post_{tag}_{'L' if side * s > 0 else 'R'}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[x, side * (GOAL_W / 2 + POST_R), GOAL_H / 2], size=[POST_R, GOAL_H / 2, 0], rgba=list(rgba_post))
    g = wb.add_geom(name=f"bar_{tag}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, 0, GOAL_H + POST_R],
                    size=[POST_R, GOAL_W / 2 + 2 * POST_R, 0], rgba=list(rgba_post))
    g.quat = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]
    net = (0.85, 0.85, 0.85, 0.35)
    xb = s * (HALF_L + GOAL_D)
    soft = dict(priority=2, solref=list(NET_SOLREF), solimp=list(NET_SOLIMP), friction=list(NET_FRICTION))
    yo = GOAL_W / 2 + 2 * POST_R                    # the side nets' inner face
    # drawn (no collision) and colliding boxes; the colliding ones extend outwards from the drawn net's inner face
    _box(wb, f"net_back_{tag}", (xb + s * 0.01, 0, GOAL_H / 2), (0.01, yo, GOAL_H / 2), net, collide=False)
    _box(wb, f"netc_back_{tag}", (xb + s * NET_T, 0, GOAL_H / 2), (NET_T, yo + 2 * NET_T, GOAL_H / 2 + NET_T),
         (0, 0, 0, 0), group=3, **soft)
    for side in (-1, 1):
        cx = s * (HALF_L + GOAL_D / 2 + POST_R)
        _box(wb, f"net_side_{tag}_{side}", (cx, side * (yo + 0.01), GOAL_H / 2), (GOAL_D / 2, 0.01, GOAL_H / 2), net,
             collide=False)
        _box(wb, f"netc_side_{tag}_{side}", (cx, side * (yo + NET_T), GOAL_H / 2), (GOAL_D / 2, NET_T, GOAL_H / 2),
             (0, 0, 0, 0), group=3, **soft)
    _box(wb, f"net_top_{tag}", (s * (HALF_L + GOAL_D / 2 + POST_R), 0, GOAL_H + 0.01),
         (GOAL_D / 2, yo, 0.01), net, collide=False)
    _box(wb, f"netc_top_{tag}", (s * (HALF_L + GOAL_D / 2 + POST_R), 0, GOAL_H + NET_T),
         (GOAL_D / 2, yo, NET_T), (0, 0, 0, 0), group=3, **soft)
    # the backstops (NET_STOP_*): just outside the soft boxes, the ball only. They begin NET_STOP_X behind the goal
    # line and rise no higher than the roof's box (the roof's backstop lies on it): a ball touching one has its centre
    # beyond the line (in the goal or out of play), so no ball in play ever meets a backstop
    stop = dict(priority=3, solref=list(NET_STOP_SOLREF), solimp=list(NET_STOP_SOLIMP), friction=list(NET_FRICTION),
                contype=0, conaffinity=1)
    t2, b2 = 2 * NET_T, NET_STOP_T
    x0, x1 = HALF_L + NET_STOP_X, HALF_L + GOAL_D + t2          # the side and roof backstops' extent along x
    zt = GOAL_H + t2                                            # the roof box's top
    _box(wb, f"netstop_back_{tag}", (xb + s * (t2 + b2), 0, zt / 2), (b2, yo + t2 + 2 * b2, zt / 2), (0, 0, 0, 0),
         group=3, **stop)
    for side in (-1, 1):
        _box(wb, f"netstop_side_{tag}_{side}", (s * (x0 + x1) / 2, side * (yo + t2 + b2), zt / 2),
             ((x1 - x0) / 2, b2, zt / 2), (0, 0, 0, 0), group=3, **stop)
    _box(wb, f"netstop_top_{tag}", (s * (x0 + x1) / 2, 0, zt + b2), ((x1 - x0) / 2, yo + t2 + 2 * b2, b2),
         (0, 0, 0, 0), group=3, **stop)
    # no goal floor box: the turf (the carpet) runs on under the goal (soccer-rc-1; a light-grey floor up to
    # soccer-2v2-11 looked like the white ball to a camera)


def _boards(wb):
    dark = (0.18, 0.18, 0.2, 1)
    t, h = BOARD_T, BOARD_H
    _box(wb, "board_N", (0, HALF_W + t, h / 2), (HALF_L + 2 * t, t, h / 2), dark)
    _box(wb, "board_S", (0, -HALF_W - t, h / 2), (HALF_L + 2 * t, t, h / 2), dark)
    side = (HALF_W - GOAL_W / 2 - 2 * POST_R) / 2
    for s in (-1, 1):
        for sy in (-1, 1):
            _box(wb, f"board_end_{'W' if s < 0 else 'E'}_{'N' if sy > 0 else 'S'}",
                 (s * (HALF_L + t), sy * (HALF_W - side), h / 2), (t, side, h / 2), dark)


def identity_spec():
    """Public roster, never locations: team colour + unique number within a team."""
    return dict(version=IDENTITY_VERSION, team_colours={"A": "blue", "B": "red"},
                team_rgb=TEAM_RGB, number_colour="white", number_faces=["front", "back"],
                roster={r: dict(team=TEAM_OF[r], number=ROBOT_NUMBERS[r]) for r in ROBOTS},
                recognition="Colour identifies team; read the jersey number or track the player to identify an individual. "
                            "Numbers may be occluded or too small to read; no hidden player detections are provided.")


# The jersey numbers (the vendor's marks off the T1, only the digits, big, on the chest and the
# back, nothing on the neck or shoulders): white strokes alone (no plate), each a thin bar laid on the trunk. For a body
# of NUMBER_FACES they follow the trunk's surface NUMBER_GAP off it (rays along -x / +x onto the trunk's visual mesh,
# trunk_surface), centred at the heights there, and its `logo` geom is left out (robot_root); another body (the T2)
# gets them flat on its collision box's front and back.
NUMBER_FACES = {"booster_t1_23dof": dict(logo="Logo", front=0.1075, back=0.115)}
NUMBER_GAP = 0.003                     # the strokes' inner face this far off the trunk's surface (m)
NUMBER_SIZE = dict(half_h=0.075, half_w=0.045, half_w2=0.030, pitch2=0.072, stroke=0.0115)   # m: a digit's half height,
                                       # half width (one digit; half_w2, pitch2: each of two), the strokes' half width
NUMBER_RGBA = (1.0, 1.0, 1.0, 1.0)
DIGIT_STROKES = {'a': ((-1, 1), (1, 1)), 'b': ((1, 1), (1, 0)), 'c': ((1, 0), (1, -1)), 'd': ((-1, -1), (1, -1)),
                 'e': ((-1, 0), (-1, -1)), 'f': ((-1, 1), (-1, 0)), 'g': ((-1, 0), (1, 0))}
DIGIT_SEGMENTS = ('abcdef', 'bc', 'abged', 'abgcd', 'fgbc', 'afgcd', 'afgecd', 'abc', 'abcdefg', 'abfgcd')


def number_strokes(number: int, zc: float) -> list:
    """The jersey number's strokes ((y0, z0), (y1, z1)) in a face's own frame (y to the reader's right, z up), centred
    at y = 0, z = zc: seven segments, a "1" with a flag and a foot (NUMBER_SIZE)."""
    S = NUMBER_SIZE
    text = str(number)
    hw = S["half_w"] if len(text) == 1 else S["half_w2"]
    out = []
    for i, digit in enumerate(text):
        cy = (i - (len(text) - 1) / 2) * S["pitch2"]
        segs = [DIGIT_STROKES[s] for s in DIGIT_SEGMENTS[int(digit)]]
        if digit == '1':
            segs = [((0, 1), (0, -1)), ((-.55, .65), (0, 1)), ((-.55, -1), (.55, -1))]
        out += [((cy + hw * y0, zc + S["half_h"] * z0), (cy + hw * y1, zc + S["half_h"] * z1)) for (y0, z0), (y1, z1)
                in segs]
    return out


def strokes_mesh(spec, name, strokes, xs, d=0.001, n=6):
    """One mesh of the strokes, each a thin bar laid on the surface x = xs(y, z) (+ NUMBER_GAP; 2 d thick), its ends
    carried on by the half width (square corners); n cells along a stroke so that it follows the surface."""
    w = NUMBER_SIZE["stroke"]
    vs, fs = [], []

    def tri(a, b, c, outward):
        (ya, za), (yb, zb), (yc, zc) = (vs[3 * a + 1], vs[3 * a + 2]), (vs[3 * b + 1], vs[3 * b + 2]), \
            (vs[3 * c + 1], vs[3 * c + 2])
        ccw = (yb - ya) * (zc - za) - (zb - za) * (yc - ya) > 0       # counter-clockwise seen from +x
        fs.extend([a, b, c] if ccw == outward else [a, c, b])
    for (y0, z0), (y1, z1) in strokes:
        L = math.hypot(y1 - y0, z1 - z0)
        uy, uz = (y1 - y0) / L, (z1 - z0) / L
        ny_, nz_ = -uz, uy
        base = len(vs) // 3
        for off in (2 * d, 0.0):                                       # the outer, then the inner face
            for k in range(n + 1):
                t = -w + (L + 2 * w) * k / n
                for s in (-w, w):
                    y, z = y0 + uy * t + ny_ * s, z0 + uz * t + nz_ * s
                    vs.extend([xs(y, z) + NUMBER_GAP + off, y, z])
        o, i_ = base, base + 2 * (n + 1)
        for k in range(n):
            a, b, c, e = 2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2
            tri(o + a, o + b, o + c, True); tri(o + a, o + c, o + e, True)
            tri(i_ + a, i_ + b, i_ + c, False); tri(i_ + a, i_ + c, i_ + e, False)
        ring = [2 * k for k in range(n + 1)] + [2 * k + 1 for k in range(n, -1, -1)]
        for k in range(len(ring)):                                     # the rim: the bar's edges and ends
            p, q = ring[k], ring[(k + 1) % len(ring)]
            fs.extend([o + p, i_ + p, i_ + q, o + p, i_ + q, o + q])
    msh = spec.add_mesh(name=name)
    msh.uservert = vs
    msh.userface = fs
    msh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    return name


def _stl_triangles(path):
    with open(path, "rb") as fh:
        data = fh.read()
    n = struct.unpack_from("<I", data, 80)[0]
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(float)


def trunk_surface(root: ET.Element, prefix: str = "", logo: str | None = None):
    """(y, z, side) -> x of the trunk visual mesh's surface in the trunk link, side +1 the front (the largest x hit by
    a ray along -x), -1 the back (the smallest); the mesh file of the trunk's first visual mesh geom."""
    trunk = next(b for b in root.iter("body") if b.get("name") == prefix + "trunk")
    mesh = next(g.get("mesh") for g in trunk.findall("geom")
                if g.get("mesh") and not (logo and g.get("mesh").endswith(logo)))
    fn = next(m.get("file") for m in root.iter("mesh") if m.get("name") == mesh)
    T = _stl_triangles(fn)
    v0, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]

    def surf(y, z, side):
        o, d = np.array([side * 1.0, y, z]), np.array([-side * 1.0, 0.0, 0.0])
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s_ = o - v0
        u = np.einsum("ij,ij->i", s_, p) * inv
        q = np.cross(s_, e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        if not hit.any():
            raise RuntimeError(f"no trunk surface at y={y} z={z}")
        return side * (1.0 - float(t[hit].min()))
    return surf


def add_jersey_number(spec, body, number, surf=None, box=None, zc=None):
    """The jersey number (1..99) on the chest and the back: white strokes, no plate, no contact or mass; laid on the
    trunk's surface (surf: trunk_surface, zc: {face: centre height}) or flat on the collision box's front and back
    (box: (centre, half sizes) in the trunk frame)."""
    if not isinstance(number, int) or not 1 <= number <= 99:
        raise ValueError("jersey number must be an integer in 1..99")
    if surf is not None:
        faces = (("front", lambda y, z: surf(y, z, 1), zc["front"]), ("back", lambda y, z: -surf(-y, z, -1), zc["back"]))
    else:
        (bx, _by, bz), (hx, _hy, _hz) = box if box is not None else ((0.06, 0.0, 0.12), (0.085, 0.09, 0.145))
        faces = (("front", lambda y, z: bx + hx, bz + 0.03), ("back", lambda y, z: -(bx - hx), bz + 0.03))
    spec.add_material(name="jersey_white", rgba=list(NUMBER_RGBA), emission=0.25, specular=0.3)
    for face, xs, z0 in faces:                       # back: turned 180 deg about z (its frame's y = -y)
        mn = strokes_mesh(spec, f"jersey_{face}_{number}", number_strokes(number, z0), xs)
        body.add_geom(name=f"jersey_{face}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn,
                      quat=[1, 0, 0, 0] if face == "front" else [0, 0, 0, 1], material="jersey_white", contype=0,
                      conaffinity=0, mass=0, group=1)


# ---------------------------------------------------------------------------------------------- the robots
ROBOT_BIT0 = 3                              # robot i's collision geoms: contype 1 << (ROBOT_BIT0 + i)


def robot_bit(i: int) -> int:
    return 1 << (ROBOT_BIT0 + i)


def _parts(body=None):
    """{part: regex} of the entry's self-collision parts (body.toml [self_collision] parts: left_arm, right_arm, body,
    left_leg, right_leg): which links are arms (the arms rule), legs and the trunk (ball holding's hull)."""
    import re
    B = body or BODY
    return {k: re.compile(v) for k, v in B.decl["self_collision"]["parts"].items()}


def link_part(name: str, body=None) -> str | None:
    """The self-collision part of a link (prefix stripped): "left_arm", "body", "right_leg", ... or None."""
    n = name.split(":", 1)[1] if ":" in name else name
    for k, rx in _parts(body).items():
        if rx.fullmatch(n):
            return k
    return None


def _floats(v):
    return [float(x) for x in v.split()]


def _collision_box(body_el):
    """(centre, half sizes) of a link's collision box (the trunk, a foot), from the entry's model."""
    for g in body_el.findall("geom"):
        if g.get("type") == "box" and g.get("contype", "1") != "0":
            return np.array(_floats(g.get("pos", "0 0 0"))), np.array(_floats(g.get("size")))
    raise RuntimeError(f"no collision box on {body_el.get('name')}")


def robot_root(prefix: str = "", team_rgba=None, body=None, bw=None) -> ET.Element:
    """One robot of the entry as an MJCF tree (bodies/vendor_body.py mount(): the vendor's model, armature, one torque
    motor per joint, the self-collision pairs) with what the world adds: the trunk's visual mesh in the team colour,
    the sensors torso_quat / torso_gyro / accelerometer on the entry's imu site, the head camera `egocentric` on the
    head link, the sites left_foot / right_foot at the centre of each sole."""
    B, W = body or BODY, bw or BW
    root = ET.Element("mujoco", model=f"{B.name}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    for sec in ("default", "asset", "worldbody"):
        ET.SubElement(root, sec)
    B.mount(root, prefix)
    links = {b.get("name"): b for b in root.iter("body")}
    trunk = links[prefix + "trunk"]
    if team_rgba is not None:                       # the trunk's (first) visual mesh: the team colour
        vis = next(g for g in trunk.findall("geom") if g.get("mesh") and g.get("contype", "x") == "0"
                   or (g.get("mesh") and g.get("class", "").endswith("visual")))
        vis.set("rgba", " ".join(repr(float(x)) for x in team_rgba))
        logo = (NUMBER_FACES.get(B.name) or {}).get("logo")
        for g in [g for g in trunk.findall("geom") if logo and (g.get("mesh") or "").endswith(logo)]:
            trunk.remove(g)                         # the vendor's marks off the trunk (the numbers only)
    head = links[prefix + W["head_link"]]
    ET.SubElement(head, "camera", name=prefix + "egocentric", pos=" ".join(repr(float(x)) for x in W["cam_pos"]),
                  quat=" ".join(repr(float(x)) for x in cam_quat(W["cam_pitch_deg"])), fovy=repr(CAM_FOVY_DEG))
    for side in ("left", "right"):
        foot = links[prefix + f"{side}_ankle_roll_link"]
        c, h = _collision_box(foot)
        ET.SubElement(foot, "site", name=prefix + f"{side}_foot", pos=f"{float(c[0])!r} {float(c[1])!r} {float(c[2] - h[2])!r}",
                      size="0.01")
    sen = root.find("sensor")
    if sen is None:
        sen = ET.SubElement(root, "sensor")
    imu = prefix + "imu"
    ET.SubElement(sen, "framequat", name=prefix + "torso_quat", objtype="site", objname=imu)
    ET.SubElement(sen, "gyro", name=prefix + "torso_gyro", site=imu)
    ET.SubElement(sen, "accelerometer", name=prefix + "accelerometer", site=imu)
    return root


def set_foot_contact(rs, prefix: str = "") -> int:
    """The foot contact parameters (FOOT_SOLREF, FOOT_SOLIMP: MuJoCo's defaults, the training's) on a robot spec's sole
    collision boxes; returns how many it set (2)."""
    n = 0
    for side in ("left", "right"):
        for g in rs.body(prefix + f"{side}_ankle_roll_link").geoms:
            if g.contype or g.conaffinity:
                g.solref = list(FOOT_SOLREF)
                g.solimp = list(FOOT_SOLIMP)
                n += 1
    if n != 2:
        raise RuntimeError(f"expected 2 foot collision geoms, found {n}")
    return n


def _robot_geoms(rs):
    return [g for b in rs.bodies for g in b.geoms if g.contype or g.conaffinity]


def robot_spec(r: str) -> mujoco.MjSpec:
    """Robot r (A1 ... BN) as its own spec, unprefixed (build_spec attaches it with the prefix "r:"): its contact bit
    (it touches the floor, the ball, the goals and the other robots; itself only through the self-collision pairs),
    the feet's contact (FOOT_SOLREF), the jersey numbers."""
    root = robot_root("", TEAM_RGBA[r])
    trunk_box = _collision_box(next(b for b in root.iter("body") if b.get("name") == "trunk"))
    cfg = NUMBER_FACES.get(BODY_NAME)
    surf = trunk_surface(root, logo=cfg["logo"]) if cfg is not None else None
    rs = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    i = ROBOTS.index(r)
    others = sum(robot_bit(j) for j in range(len(ROBOTS)) if j != i)
    for g in _robot_geoms(rs):
        g.contype, g.conaffinity = robot_bit(i), 1 | others
    set_foot_contact(rs)
    add_jersey_number(rs, rs.body("trunk"), ROBOT_NUMBERS[r], surf=surf, box=trunk_box, zc=cfg)
    return rs


def build_spec():
    spec = mujoco.MjSpec()
    spec.option.timestep = BODY.physics_dt         # 5 ms: the body entries' PD rate (soccer-rc-9; 2 ms before)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = CONE
    spec.option.impratio = IMPRATIO
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.55, 0.7, 0.9], rgb2=[0.2, 0.25, 0.3], width=256, height=256)
    spec.add_texture(name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.16, 0.52, 0.18], rgb2=[0.14, 0.47, 0.16], width=512, height=512)
    spec.add_material(name="grass", textures=["", "grass"], texrepeat=[10, 10])
    spec.texturedir = MODELS_DIR
    spec.add_texture(name="ball", type=mujoco.mjtTexture.mjTEXTURE_CUBE, file=BALL_TEXTURE, gridsize=[3, 4],
                     gridlayout=list(".U..LFRB.D..") + ["\0"])
    spec.add_material(name="ball", textures=["", "ball"])
    wb = spec.worldbody
    wb.add_light(name="sun", pos=[0, 0, 12], dir=[0.15, 0.1, -1], diffuse=[0.6, 0.6, 0.6], castshadow=False,
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    if BOARDS:
        floor = wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[HALF_L + 3, HALF_W + 3, 0.05],
                            material="grass", friction=list(FLOOR_FRICTION), solimp=list(FLOOR_SOLIMP), solref=list(FLOOR_SOLREF))
    else:                                            # the carpet: the field and its border strip; grey floor beyond
        floor = wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[PLAY_X, PLAY_Y, 0.05],
                            material="grass", friction=list(FLOOR_FRICTION), solimp=list(FLOOR_SOLIMP), solref=list(FLOOR_SOLREF))
        g = wb.add_geom(name="hall_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, -0.003],
                        size=[PLAY_X + 6, PLAY_Y + 6, 0.05], rgba=[0.45, 0.45, 0.47, 1])
        g.contype = 0; g.conaffinity = 0
    floor.contype = 1; floor.conaffinity = 2
    _lines(wb)
    _goal(wb, -1)
    _goal(wb, 1)
    if BOARDS:
        _boards(wb)
    for t in "AB":
        pos, q = tac_pose(t)
        wb.add_camera(name=f"tactical_{t}", pos=list(pos), quat=list(q), fovy=TAC_FOVY_DEG)
    ball = wb.add_body(name="ball", pos=[0, 0, BALL_R])
    ball.add_freejoint(name="ball")
    bg = ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], density=BALL_DENSITY,
                       rgba=list(BALL_RGBA), solimp=list(BALL_SOLIMP), material="ball")
    if BALL_SOLREF is not None:
        bg.priority = 1
        bg.solref = list(BALL_SOLREF)
    if BALL_SHELL:
        mass = BALL_DENSITY * 4.0 / 3.0 * np.pi * BALL_R ** 3
        ball.explicitinertial = True
        ball.mass = mass
        ball.ipos = [0.0, 0.0, 0.0]
        ball.inertia = [2.0 / 3.0 * mass * BALL_R ** 2] * 3
    for r in ROBOTS:
        frame = wb.add_frame()
        frame.attach_body(robot_spec(r).body("trunk"), f"{r}:", "")
    for r in ROBOTS:
        add_foot_ball_pairs(spec, f"{r}:")
    return spec


def add_foot_ball_pairs(spec, prefix: str = "", ball_body: str = "ball", ball_geom: str = "ball") -> int:
    """The foot-ball contact (FOOT_BALL_FRICTION): the ball and a robot's two feet (ankle_roll_link) leave the
    automatic collision (an exclude per foot) and meet through explicit pairs, one per sole collision geom, with the
    ball's solref / solimp and the foot-ball sliding friction. Returns the number of pairs (2)."""
    n = 0
    mu = FOOT_BALL_FRICTION
    for side in ("left", "right"):
        fb = spec.body(prefix + f"{side}_ankle_roll_link")
        spec.add_exclude(bodyname1=ball_body, bodyname2=fb.name)
        for k, g in enumerate(fb.geoms):
            if g.contype or g.conaffinity:
                if not g.name:
                    g.name = prefix + f"{side}_sole_{k}"
                spec.add_pair(geomname1=ball_geom, geomname2=g.name, condim=3, friction=[mu, mu, 0.005, 0.0001, 0.0001],
                              solref=list(BALL_SOLREF), solimp=list(BALL_SOLIMP))
                n += 1
    if n != 2:
        raise RuntimeError(f"expected 2 sole collision geoms, found {n}")
    return n


def build_model() -> mujoco.MjModel:
    return build_spec().compile()


def scene_text(spec) -> tuple[str, dict]:
    """(MJCF text, {file name: bytes}) of a spec built here: its mesh files named by their base names and read into the
    assets (the renderer compiles the text with these assets: the same model without the robot library on its disk)."""
    out, dirs = {}, set()
    for msh in spec.meshes:
        if msh.file:
            name = os.path.basename(msh.file)
            dirs.add(os.path.dirname(msh.file))
            if name not in out:
                with open(msh.file, "rb") as fh:
                    out[name] = fh.read()
    xml = spec.to_xml()
    for dname in sorted(dirs, key=len, reverse=True):
        xml = xml.replace(f'file="{dname}/', 'file="')
    return xml, out


# ---------------------------------------------------------------------------------------------- robot only
def _stl(path):
    """vertices, faces of a binary STL file (the entry's collision meshes)."""
    with open(path, "rb") as fh:
        data = fh.read()
    n = struct.unpack_from("<I", data, 80)[0]
    tri = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    v = tri["v"].reshape(-1, 3).astype(np.float64)
    uniq, inv = np.unique(np.round(v, 7), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)


def robot_only_xml(body_name: str = BODY_NAME) -> str:
    """One robot of the match (body_name's entry, as robot_root builds it: every collision geom, mass and inertia, the
    contact parameters, the sensors, the head camera and the foot sites; prefix none) alone on the turf (the scene's
    floor contact), without its visual meshes; its collision meshes (T2: head, waist, wrists) inline as vertex lists:
    one self-contained MJCF file (the Engineer toolkit's robot model; robot_sim.py runs it)."""
    B = BODY if body_name == BODY_NAME else load_body(body_name)
    root = robot_root("", None, body=B, bw=BODY_WORLD[body_name])
    asset = root.find("asset")
    meshes = {m.get("name"): m for m in asset.findall("mesh")}
    dflt = {}
    for d in root.iter("default"):
        g = d.find("geom")
        if g is not None and d.get("class"):
            dflt[d.get("class")] = g
    used = set()
    for b in root.iter("body"):
        for g in list(b.findall("geom")):
            cls = dflt.get(g.get("class", ""))
            ct = g.get("contype", cls.get("contype", "1") if cls is not None else "1")
            ca = g.get("conaffinity", cls.get("conaffinity", "1") if cls is not None else "1")
            if ct == "0" and ca == "0":
                if g.get("mesh") or (cls is not None and cls.get("type") == "mesh"):
                    b.remove(g)                      # a visual mesh
                    continue
            if g.get("mesh"):
                used.add(g.get("mesh"))
    for name, m in meshes.items():
        if name not in used:
            asset.remove(m)
            continue
        v, f = _stl(m.get("file"))
        del m.attrib["file"]
        m.set("vertex", " ".join(f"{x:.7g}" for x in v.reshape(-1)))
        m.set("face", " ".join(str(int(x)) for x in f.reshape(-1)))
    ET.SubElement(root, "option", timestep=repr(B.physics_dt), integrator="implicitfast", cone="elliptic",
                  impratio=repr(IMPRATIO))
    wb = root.find("worldbody")
    fl = ET.Element("geom", name="floor", type="plane", size=f"{PLAY_X!r} {PLAY_Y!r} 0.05", contype="1", conaffinity="2",
                    friction=" ".join(repr(x) for x in FLOOR_FRICTION), solref=" ".join(repr(x) for x in FLOOR_SOLREF),
                    solimp=" ".join(repr(x) for x in FLOOR_SOLIMP))
    wb.insert(0, fl)
    rs = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    for g in _robot_geoms(rs):
        if g.name != "floor":
            g.contype, g.conaffinity = robot_bit(0), 1
    set_foot_contact(rs)
    rs.modelname = f"{body_name}_robot_only"
    rs.compile()
    return rs.to_xml()
