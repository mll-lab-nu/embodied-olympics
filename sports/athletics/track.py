"""The athletics world: a straight 8-lane track, Unitree G1 humanoids (one per seat, one lane each), hurdles, and the
referee of the straight sprints (World Athletics Competition and Technical Rules, TR 16-22; the deviations are listed
in sport.toml).

Everything that changes the world happens in World.advance() (one 10 ms control step = 10 physics steps of 1 ms) and
in World.command() (a lane's new command, applied at a control-step boundary). The referee's decisions (false start,
lane, hurdles, falls, finish times) are deterministic functions of the simulator state, so the logged
(step, seat, command) list replays a meeting bit-exactly in a fresh process.

Robot: the robot library's Unitree G1 (bodies/unitree_g1: MuJoCo Menagerie's G1, 29 joints, its real limits and motor
torque-speed curves) driven through the library's joint-group arbiter (bodies/control/arbiter.py), the one trusted
limit / servo path (docs/ARCHITECTURE.md §6, robot and mode rule 1). Two action levels (sport.toml [modes]):
  low   (Agent as Robotics Engineer) plans of joint targets for the leg / waist / arm groups (the arbiter's `plan`:
        rows of 10 ms, the robot's PD, the joints' ranges and speed limits); no walking policy: standing, the start,
        the stride, steering in the lane and clearing a hurdle are the player's own skill
  high  (Agent as Athlete) the platform's skill `run`: a G1 running policy (run_policy.py: C1801SYQ/g1_running,
        Apache-2.0) stepped every 20 ms from the robot's own sensors, its joint targets sent through the arbiter's
        `plan` like any other plan (the real limits, the motor curves); the player perceives, starts, chooses the speed
        (faster than about 4 m/s the robot falls) and steers (the 110 m hurdles has no high level yet: the running
        policy cannot clear a hurdle, see README)
Before the gun every robot stands still on the stand gains (the arbiter's `hold`).

Frame (metres): x along the track towards the finish, y to the left when facing the finish, z up. The start line's
far edge is x = 0 (TR 18.3: the distance runs from the edge of the start line farther from the finish), the finish
line's near edge x = the race distance. Lane n (1-8) is centred at y = (4.5 - n) * LANE_W.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(HERE)                  # sim/ in a task (bodies/ next to sport/); sports/ in a checkout
sys.path.insert(0, _ROOT if os.path.isdir(os.path.join(_ROOT, "bodies")) else os.path.dirname(_ROOT))
from bodies import load_body  # noqa: E402
from bodies.control.arbiter import Arbiter  # noqa: E402
try:                                  # the native PD step (bodies/control/native_pd.py; opt-in)
    from bodies.control import native_pd  # noqa: F401
except ImportError:
    pass
from bodies.unitree_g1 import body as G1B  # noqa: E402  (the G1's joint names and stand height)

try:
    import run_policy as RP  # noqa: E402
except (ImportError, OSError):   # an Engineer seat's practice sandbox (tools/gen_package.py): the platform's running
    RP = None                    # policy (the high level's run, its code and weights) is withheld; the low level never runs it


class _NoRun:
    """In place of run_policy.RunPolicy where the running policy is withheld: the memory of one that never ran (the
    same state digest as RunPolicy's before its first step), no step (the low level admits no run)."""

    def reset(self):
        pass

    def memory(self):
        return [np.zeros(29), np.zeros(3)]

REVISION = "athletics-7"
BODY = load_body("unitree_g1")


class _StandIn:
    """The library rig's walker where Unitree's walking policy is withheld (an Engineer seat's practice sandbox,
    tools/gen_package.py: no walker's code or parameters, 10-30). This world never walks the G1 (its legs are
    held, planned or run by the running policy), so the rig only reads the walker's default leg angles and gains and
    hashes its memory: the stance and PD of body.toml [legs] (the same numbers as unitree_walk.toml's) and the memory
    of a policy that never stepped (LSTM 64 + 64, last action 12: the same state digest)."""

    def __init__(self, decl):
        self.default = np.array(decl["legs"]["stance"], float)
        self.reset()

    def reset(self):
        self.action = np.zeros(12)
        self.targets = self.default.copy()

    def state(self):
        return np.zeros(64 + 64 + 12)

    def step(self, *a, **k):
        raise RuntimeError("no walking policy in this world")

    def wrist_torque(self, kp):
        return np.zeros(len(kp))


if "kp" not in BODY.decl.get("walk", {}):          # unitree_walk.toml withheld: its module and parameters from [legs]
    import types
    _w = BODY.decl.setdefault("walk", {})
    _w.update(kp=list(BODY.decl["legs"]["kp"]), kd=list(BODY.decl["legs"]["kd"]),
              default_angles=list(BODY.decl["legs"]["stance"]))
    _mod = types.ModuleType("bodies.unitree_g1.unitree_walk")
    _mod.WalkPolicy = _StandIn
    sys.modules.setdefault("bodies.unitree_g1.unitree_walk", _mod)
CONTROL_DT = float(BODY.dt)                    # 10 ms: one control step (one command boundary)
SUB = int(BODY.substeps)                       # 10 physics steps of 1 ms
PHYS_DT = CONTROL_DT / SUB
N_LANES, LANE_W, LINE_W = 8, 1.22, 0.05       # TR 14: lanes 1.22 m +- 0.01 including the line on the right
START_W = 0.05                                # the start line (x in [-0.05, 0])
TOE_GAP = 0.02                                # the robot's toes are placed this far behind the start line

EVENTS = {
    "100m": {"distance": 100.0, "hurdles": [], "limit_s": 120.0, "title": "100 m"},
    "110mh": {"distance": 110.0, "hurdles": [round(13.72 + 9.14 * i, 2) for i in range(10)], "limit_s": 150.0,
              "title": "110 m hurdles"},
}

# The hurdle (TR 22, scaled to the robot: see sport.toml D3). The bar's take-off-side face is at the hurdle's mark;
# the feet point towards the approaching runner; the counterweights set the toppling force at the bar's centre.
HURDLE_H = 0.08                               # top of the bar above the track (official 1.067 m; athletics-7, owner
                                              # 2026-10-15: 0.08 m, was 0.20 m; at 0.05 m a hurdle is mostly run through).
                                              # Re-derived 2026-10-31 from the G1's ability (D3): the official height
                                              # scaled to the G1 is 0.75 m, above its hip; our running gait finishes
                                              # every race at 0.08 m, 23/24 at 0.10 m, 2/24 at 0.12 m: kept
BAR = dict(width=1.18, height=0.04, depth=0.02, mass=0.30)   # the bar's face: half the hurdle's height (at most 0.07 m)
UPRIGHT = dict(half=0.015, mass=0.10)
TOPPLE_N = 17.41                              # the toppling force at the bar's top centre (D3), kept from the 0.20 m
                                              # hurdle (feet 1.00 kg there): the feet's counterweight scales with the height
FOOT = dict(length=0.35, half_w=0.015, half_h=0.01)
FOOT["mass"] = (TOPPLE_N * HURDLE_H / 9.81 - (BAR["mass"] + 2 * UPRIGHT["mass"]) * BAR["depth"] / 2) / FOOT["length"]
HURDLE_DOWN_DEG = 45.0                        # a hurdle tilted more than this is down
BESIDE_M = 0.10                               # TR 22.6.1: a leg geom within this of a hurdle's mark (along x) is passing it
HURDLE_HITS = 4 | 8                           # contact bits the hurdles accept: the robot's collision meshes (4) and its
                                              # feet's strike boxes (8: the foot's sole is only four contact spheres)

# The referee (sport.toml [spec]).
SET_AT_S = 2.0                                # "on your marks" at the race's start, "set" 2 s later
GUN_HOLD_S = (1.2, 2.2)                       # the gun this long after "set" (seeded per race)
REACTION_MIN_S = 0.100                        # TR 16.6: a start movement earlier than 0.100 s after the gun is false
START_MOVE_M = 0.05                           # start movement: the pelvis moved this far from its place at "set"
FALL_Z = 0.40                                 # pelvis below this: the robot is down
DOWN_LIMIT_S = 10.0                           # down this long: did not finish
ARM_LINKS = ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")
LEG_LINKS = ("hip_roll_link", "hip_yaw_link", "knee_link", "ankle_pitch_link", "ankle_roll_link")

LANE_RGBA = {1: (0.95, 0.75, 0.10, 1), 2: (0.20, 0.65, 0.30, 1), 3: (0.85, 0.35, 0.80, 1), 4: (0.15, 0.45, 0.95, 1),
             5: (0.90, 0.20, 0.15, 1), 6: (0.10, 0.75, 0.80, 1), 7: (0.95, 0.55, 0.15, 1), 8: (0.55, 0.55, 0.60, 1)}
TRACK_RGBA = (0.72, 0.25, 0.18, 1)            # the red-brown synthetic surface
HEAD_PITCH_RAD = 0.35                         # the head camera's tilt (a mount parameter of the G1: body.toml [mounts])
HEAD_CAM = dict(name="head_left", width=480, height=270)
LOD = "standard"                              # the simulation's meshes (bodies/unitree_g1 meshes/)
NEAR_M = 0.10                                 # the cameras' near plane (m; MuJoCo's default 0.01 x extent is 1.5-2.8 m here)
FAR_X = 2.0                                   # the far plane, x the model's extent (the renderer widens it when needed)

JOINTS = list(G1B.LEGS) + list(G1B.TORSO) + [f"left_{j}_joint" for j in G1B.ARM] + \
    [f"right_{j}_joint" for j in G1B.ARM]
NJ = len(JOINTS)                               # 29, the Unitree SDK order (the arbiter's)
GROUPS = {"legs": list(range(0, 12)), "waist": list(range(12, 15)), "arms": list(range(15, 29))}


def lane_y(n: int) -> float:
    return (4.5 - n) * LANE_W


def prefix(n: int) -> str:
    return f"L{n}_"


# ------------------------------------------------------------------------------------------------ the scene
def _box(body, name, pos, half, rgba, collide=False, **kw):
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half), rgba=list(rgba), **kw)
    if not collide:
        g.contype = 0
        g.conaffinity = 0
    return g


_SEG = {'a': ((-1, 1), (1, 1)), 'b': ((1, 1), (1, 0)), 'c': ((1, 0), (1, -1)), 'd': ((-1, -1), (1, -1)),
        'e': ((-1, 0), (-1, -1)), 'f': ((-1, 1), (-1, 0)), 'g': ((-1, 0), (1, 0))}
_DIGITS = ('abcdef', 'bc', 'abged', 'abgcd', 'fgbc', 'afgcd', 'afgecd', 'abc', 'abcdefg', 'abfgcd')


def _number(wb, name, text, x, y, z, size, rgba, face_x=-1):
    """Seven-segment digits on a vertical board facing -x (towards the runners) or lying flat (face_x = 0)."""
    w = size * 0.5
    for i, ch in enumerate(text):
        cy = (-(i - (len(text) - 1) / 2) * size * 1.4) * (1 if face_x else 1)
        for j, s in enumerate(_DIGITS[int(ch)]):
            (a0, b0), (a1, b1) = _SEG[s]
            if face_x:
                p0 = [x, y + cy - w * a0 * face_x * -1, z + size * b0]
                p1 = [x, y + cy - w * a1 * face_x * -1, z + size * b1]
            else:                                  # on the ground, readable from the start (digits' up = +x)
                p0 = [x + size * b0, y + cy - w * a0, z]
                p1 = [x + size * b1, y + cy - w * a1, z]
            wb.add_geom(name=f"{name}_{i}_{j}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=p0 + p1,
                        size=[size * 0.12, 0, 0], rgba=list(rgba), contype=0, conaffinity=0)


def _track(wb, distance):
    x0, x1 = -12.0, distance + 25.0
    half_w = N_LANES * LANE_W / 2
    white = (0.96, 0.96, 0.96, 1)
    z, hz = 0.0006, 0.0005
    _box(wb, "track", ((x0 + x1) / 2, 0, z - 0.0004), ((x1 - x0) / 2, half_w + 0.3, hz * 0.5), TRACK_RGBA)
    for i in range(N_LANES + 1):                   # lane lines (the line on the right of a lane belongs to it)
        y = half_w - i * LANE_W
        _box(wb, f"laneline_{i}", ((x0 + x1) / 2, y, z), ((x1 - x0) / 2, LINE_W / 2, hz), white)
    _box(wb, "start_line", (-START_W / 2, 0, z + 0.0001), (START_W / 2, half_w, hz), white)
    _box(wb, "finish_line", (distance + START_W / 2, 0, z + 0.0001), (START_W / 2, half_w, hz), white)
    for n in range(1, N_LANES + 1):                # lane numbers on the track before the start and after the finish
        _number(wb, f"lanenum_s{n}", str(n), -2.0, lane_y(n), z + 0.0002, 0.25, white, face_x=0)
    for k in range(10, int(distance) + 1, 10):     # distance boards every 10 m outside both edges (D6)
        for side, sy in (("L", 1), ("R", -1)):
            y = sy * (half_w + 0.9)
            _box(wb, f"board_{k}_{side}", (k, y, 0.45), (0.02, 0.45, 0.45), (0.12, 0.12, 0.14, 1))
            _number(wb, f"dist_{k}_{side}", str(k), k - 0.03, y, 0.25, 0.22, white)
    _box(wb, "finish_post_L", (distance, half_w + 0.5, 1.0), (0.05, 0.05, 1.0), white)
    _box(wb, "finish_post_R", (distance, -half_w - 0.5, 1.0), (0.05, 0.05, 1.0), white)


def _hurdle(wb, name, x, y, rgba_bar=(0.97, 0.97, 0.97, 1), rgba_stripe=(0.08, 0.08, 0.08, 1)):
    """A hurdle that tips over forwards: a body hinged at the bottom of its uprights (the feet's front ends, where a real
    hurdle pivots when it is knocked), resting on its feet at the hinge's lower limit; the counterweights in the feet
    set the toppling force at the bar's centre. It touches only the robots (HURDLE_HITS), so a standing hurdle costs no
    floor contacts; knocked over it lies flat at the upper limit (90 degrees)."""
    bw, bh, bd = BAR["width"], BAR["height"], BAR["depth"]
    b = wb.add_body(name=name, pos=[x + bd, y, 0.0])
    b.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[0, math.pi / 2],
                damping=0.05, armature=0.001)
    kw = dict(contype=0, conaffinity=HURDLE_HITS, condim=3, friction=[0.6, 0.005, 0.0001])
    b.add_geom(name=f"{name}_bar", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-bd / 2, 0, HURDLE_H - bh / 2],
               size=[bd / 2, bw / 2, bh / 2], mass=BAR["mass"], rgba=list(rgba_bar), **kw)
    for i, yy in enumerate((-0.4, 0.0, 0.4)):      # the stripes (visual only)
        b.add_geom(name=f"{name}_stripe{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-bd - 0.0005, yy, HURDLE_H - bh / 2],
                   size=[0.0005, 0.1, bh / 2 - 0.002], rgba=list(rgba_stripe), contype=0, conaffinity=0, mass=0)
    up_h = (HURDLE_H - bh) / 2
    fy = bw / 2 - UPRIGHT["half"]
    for s in (-1, 1):
        b.add_geom(name=f"{name}_up{'L' if s > 0 else 'R'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[-bd / 2, s * fy, up_h], size=[UPRIGHT["half"], UPRIGHT["half"], up_h], mass=UPRIGHT["mass"],
                   rgba=[0.3, 0.3, 0.32, 1], **kw)
        b.add_geom(name=f"{name}_foot{'L' if s > 0 else 'R'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[-FOOT["length"] / 2, s * fy, FOOT["half_h"]],
                   size=[FOOT["length"] / 2, FOOT["half_w"], FOOT["half_h"]], mass=FOOT["mass"],
                   rgba=[0.3, 0.3, 0.32, 1], **kw)
    return name


def toppling_force() -> float:
    """The horizontal force at the bar's top centre that just tips a hurdle over its hinge (N)."""
    bd = BAR["depth"]
    moment = BAR["mass"] * bd / 2 + 2 * UPRIGHT["mass"] * bd / 2 + 2 * FOOT["mass"] * FOOT["length"] / 2
    return 9.81 * moment / HURDLE_H


def _track_spec(event: str, lanes: tuple[int, ...]) -> mujoco.MjSpec:
    """The track, the hurdles, the light and the floor (no robots)."""
    ev = EVENTS[event]
    spec = mujoco.MjSpec()
    spec.compiler.degree = False                    # radians, as the G1 model
    spec.option.timestep = PHYS_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.6, 0.75, 0.95], rgb2=[0.25, 0.3, 0.35], width=256, height=256)
    spec.add_texture(name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.2, 0.5, 0.2], rgb2=[0.18, 0.46, 0.18], width=512, height=512)
    spec.add_material(name="grass", textures=["", "grass"], texrepeat=[40, 10])
    wb = spec.worldbody
    wb.add_light(name="sun", pos=[ev["distance"] / 2, 0, 30], dir=[0.2, 0.1, -1], diffuse=[0.6, 0.6, 0.6],
                 castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    floor = wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[ev["distance"] + 60, 30, 0.05],
                        pos=[ev["distance"] / 2, 0, 0], material="grass")
    floor.contype, floor.conaffinity = 1, 1 | 4     # the feet's contact spheres (1) and a fallen robot's body (4)
    _track(wb, ev["distance"])
    for n in lanes:
        for i, x in enumerate(ev["hurdles"]):
            _hurdle(wb, f"H{n}_{i}", x, lane_y(n))
    for n in range(1, N_LANES + 1):                 # the other lanes' hurdles: scenery only (no body, no contact)
        if n in lanes:
            continue
        for i, x in enumerate(ev["hurdles"]):
            _box(wb, f"Hs{n}_{i}", (x + BAR["depth"] / 2, lane_y(n), HURDLE_H - BAR["height"] / 2),
                 (BAR["depth"] / 2, BAR["width"] / 2, BAR["height"] / 2), (0.97, 0.97, 0.97, 1))
    return spec


def camera_planes(xml: str) -> str:
    """The scene with its cameras' near plane at NEAR_M and far plane at FAR_X x extent. MuJoCo's planes are fractions
    of the model's extent (vis.map.znear 0.01, zfar 50), which in these worlds of 30-300 m put the near plane 1.5-2.8 m
    in front of the head camera, beyond the ground at the bottom of its picture (1.41 m): a band of the image showed
    no ground, and hurdles, barriers and runners closer than that vanished. The extent is the compiled model's (the
    planes do not change it)."""
    ext = float(mujoco.MjModel.from_xml_string(xml).stat.extent)
    root = ET.fromstring(xml)
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    mp = vis.find("map")
    if mp is None:
        mp = ET.SubElement(vis, "map")
    mp.set("znear", f"{NEAR_M / ext:.8g}")
    mp.set("zfar", f"{FAR_X:g}")
    return ET.tostring(root, encoding="unicode")


@functools.lru_cache(maxsize=16)
def scene_xml(event: str, lanes: tuple[int, ...], lod: str = LOD) -> str:
    """The match scene: the track and one library G1 per lane (bodies/unitree_g1 mount: prefix L<n>_, the lane's
    colour on the torso, the library's self-collision pairs, legs x legs among them), its IMU sensors; the cameras'
    planes (camera_planes)."""
    root = ET.fromstring(_track_spec(event, lanes).to_xml())
    for sec in ("default", "asset", "actuator", "sensor", "contact"):
        if root.find(sec) is None:
            ET.SubElement(root, sec)
    sens = root.find("sensor")
    for n in lanes:
        p = prefix(n)
        BODY.mount(root, p, (0.0, lane_y(n), 0.0), 0.0, hand=None, lod=lod, accent=LANE_RGBA[n],
                   head_pitch=HEAD_PITCH_RAD)
        for where in ("pelvis", "torso"):
            s = f"{p}imu_in_{where}"
            ET.SubElement(sens, "framequat", name=f"{p}orientation_{where}", objtype="site", objname=s)
            ET.SubElement(sens, "gyro", name=f"{p}gyro_{where}", site=s)
            ET.SubElement(sens, "accelerometer", name=f"{p}accelerometer_{where}", site=s)
    return camera_planes(ET.tostring(root, encoding="unicode"))


def build_model(event: str, lanes: tuple[int, ...], lod: str = LOD) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(scene_xml(event, lanes, lod))


def _box_faces(c, R, h):
    """The 24 vertices and 12 triangles of a box (centre c, rotation R, half sizes h); four vertices per face, so each
    face keeps its own normal (flat shading, as MuJoCo draws a box)."""
    verts, faces = [], []
    for ax in range(3):
        for s in (-1.0, 1.0):
            u, v = [a for a in range(3) if a != ax]
            quad = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[ax], p[u], p[v] = s * h[ax], a * h[u], b * h[v]
                quad.append(c + R @ p)
            n0 = len(verts)
            verts += quad
            nrm = R[:, ax] * s                     # outward winding (counter-clockwise seen from outside)
            if np.dot(np.cross(quad[1] - quad[0], quad[2] - quad[0]), nrm) < 0:
                faces += [(n0, n0 + 2, n0 + 1), (n0, n0 + 3, n0 + 2)]
            else:
                faces += [(n0, n0 + 1, n0 + 2), (n0, n0 + 2, n0 + 3)]
    return verts, faces


KEEP_DRAWN = ("track", "start_line", "finish_line")   # drawn as they are (their shading, the lines the players find)
CAMERA_LOD = "25k"                            # the robots in the camera scene: the library's players' level of detail


def _merged(ET_parent, asset, name, rgba, boxes):
    """One mesh geom (contact-free) of `boxes` [(centre, R, half sizes)] in the parent's frame, under ET_parent."""
    verts, faces = [], []
    for c, R, h in boxes:
        v, f = _box_faces(c, R, h)
        faces += [(a + len(verts), b + len(verts), d + len(verts)) for a, b, d in f]
        verts += v
    ET.SubElement(asset, "mesh", name=name, inertia="shell", vertex=" ".join(f"{x:.5f}" for p in verts for x in p),
                  face=" ".join(str(x) for t in faces for x in t))
    ET.SubElement(ET_parent, "geom", name=name, type="mesh", mesh=name, contype="0", conaffinity="0", group="0",
                  rgba=" ".join(f"{x:g}" for x in rgba))


@functools.lru_cache(maxsize=16)
def camera_scene_xml(event: str, lanes: tuple[int, ...], lod: str = CAMERA_LOD) -> str:
    """The players' (and the video's) scene (athletics-10, the x1 camera; the simulation never reads it): scene_xml with
    its geometry merged for drawing. Every world-fixed, contact-free box or capsule (the distance boards and their
    seven-segment digits, the lane numbers, the other lanes' hurdles, the finish posts; not the track's surface and
    lines, KEEP_DRAWN) becomes part of one mesh per colour (a capsule segment as the box around it), each hurdle's
    boxes one mesh per colour on the hurdle's body, and the robots are drawn at the library's players' level of detail
    (CAMERA_LOD), so that a head-camera frame costs ~20 draw calls of scenery instead of ~460 (the release
    card). The same bodies and joints (nq): the renderer draws the match's qpos; the same picture up to the
    digits' rounded ends and the meshes' level of detail."""
    xml = scene_xml(event, lanes, lod)
    m = mujoco.MjModel.from_xml_string(xml)
    box, cap = int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    groups: dict = {}                            # (body name, rgba) -> boxes in the body's frame
    for g in range(m.ngeom):
        typ, name, bid = int(m.geom_type[g]), m.geom(g).name, int(m.geom_bodyid[g])
        bname = m.body(bid).name
        hurdle = bid != 0 and bname.startswith("H") and bname[1:2].isdigit()
        if not name or typ not in (box, cap) or name in KEEP_DRAWN or name.startswith("laneline_"):
            continue
        if not hurdle and (bid != 0 or m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        size = np.array(m.geom_size[g], float)
        h = size if typ == box else np.array([size[0], size[0], size[1] + size[0]])
        key = (bname if bid else "", tuple(round(float(x), 4) for x in m.geom_rgba[g]))
        groups.setdefault(key, []).append((np.array(m.geom_pos[g], float), R.reshape(3, 3), h, name))
    root = ET.fromstring(xml)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    bodies = {"": root.find("worldbody")}
    for el in root.iter("body"):
        bodies[el.get("name")] = el
    drop = {x[3] for v in groups.values() for x in v}
    for parent in bodies.values():
        for el in list(parent):
            if el.tag == "geom" and el.get("name") in drop:
                parent.remove(el)
    for i, ((bname, rgba), boxes) in enumerate(sorted(groups.items())):
        _merged(bodies[bname], asset, f"drawn_{bname or 'world'}_{i}", rgba, [x[:3] for x in boxes])
    return camera_planes(ET.tostring(root, encoding="unicode"))


# ------------------------------------------------------------------------------------------------ the world
class Runner:
    """One lane's robot: the library rig and arbiter, index helpers, the race state."""

    def __init__(self, m, n, side):
        p = prefix(n)
        self.lane, self.side, self.prefix = n, side, p
        self.y0 = lane_y(n)
        self.rig = BODY.rig(m, p, hand=None)
        self.arb = Arbiter(self.rig)
        assert [j[len(p):] for j in [p + x for x in self.arb.JOINTS]] == JOINTS
        self.jq, self.jv = self.arb.qadr, self.arb.vadr
        self.rq, self.rv = self.rig.fqadr, self.rig.fvadr
        sa = lambda n_: int(m.sensor_adr[m.sensor(p + n_).id])  # noqa: E731
        self.s = {k: sa(k) for k in ("orientation_pelvis", "gyro_pelvis", "accelerometer_pelvis",
                                     "orientation_torso", "gyro_torso", "accelerometer_torso")}
        body_of = lambda g: m.body(int(m.geom_bodyid[g])).name  # noqa: E731
        names = {g: m.geom(g).name for g in range(m.ngeom)}
        col = [g for g, nm in names.items() if nm.startswith(p) and ("_sc" in nm or nm.endswith("_foot_strike"))]
        self.geoms = set(col)
        self.hand = {g for g in col if any(body_of(g).endswith(s) for s in ARM_LINKS)}
        self.legs = sorted(g for g in col if any(body_of(g).endswith(s) for s in LEG_LINKS))
        self.toe_geoms = [g for g in col if body_of(g).endswith("ankle_roll_link")
                          and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        tg = next(g for g in col if body_of(g) == p + "torso_link" and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                  and m.geom_dataid[g] >= 0 and m.mesh(int(m.geom_dataid[g])).name.endswith("torso_link"))
        self.torso_geom = tg
        self.torso_pts = _hull_points(m, tg)
        self.cam = m.camera(p + HEAD_CAM["name"]).id
        self.runp = RP.RunPolicy() if RP is not None else _NoRun()   # the high level's run
        self.run_cmd = None
        self.run_rejected = 0
        self.takeover = []                          # high level: the groups the player's own plan drives (run: not)
        self.last_plan = {"run": -10 ** 9, "player": -10 ** 9}   # the arbiter's plan interval, per source

    def target(self):
        return self.arb.target()


def _hull_points(m, g) -> np.ndarray:
    """The vertices of mesh geom g (geom frame) that are extreme along some of 400 fixed directions: the convex hull's
    support points (the torso's leading point is the max over these, every physics step)."""
    mid = int(m.geom_dataid[g])
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(400, 3))
    keep = np.unique(np.argmax(v @ dirs.T, axis=0))
    return v[keep]


class World:
    def __init__(self, event: str, lanes: dict, seed: int, rounds: int, gun_holds: list[float], level: str = "low"):
        """lanes: side -> lane number of the first race; the duel's lanes swap every race (assignments per race in
        self.lane_plan). level: the action level of the task ("low" or "high")."""
        if level not in ("low", "high"):
            raise ValueError(f"unknown action level {level!r}")
        self.event_name, self.ev, self.level = event, EVENTS[event], level
        self.seed, self.rounds = int(seed), int(rounds)
        self.sides = list(lanes)
        self.lane_numbers = tuple(sorted(lanes.values()))
        self.m = build_model(event, self.lane_numbers)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.gun_holds = list(gun_holds)
        self.runners = {n: Runner(m, n, None) for n in self.lane_numbers}
        self.hurdles = {n: [] for n in self.lane_numbers}
        for n in self.lane_numbers:
            for i, x in enumerate(self.ev["hurdles"]):
                j = m.joint(f"H{n}_{i}")
                b = m.body(f"H{n}_{i}")
                self.hurdles[n].append(dict(x=x, q=int(m.jnt_qposadr[j.id]), v=int(m.jnt_dofadr[j.id]), body=b.id,
                                            geoms={g for g in range(m.ngeom) if m.geom_bodyid[g] == b.id}))
        self.hurdle_owner = {g: (n, i) for n in self.lane_numbers for i, h in enumerate(self.hurdles[n])
                             for g in h["geoms"]}
        self.lane_plan = []                         # per race: side -> lane
        self.k = 0
        self.race = 0                               # index of the current race
        self.events: list[dict] = []
        self.results: list[dict] = []               # per race: side -> result
        self.done = False
        self.stopped = None                         # {"race": i} while a finished race awaits its reviews
        self._stand_offset = self._settle()
        self.plan_lanes(lanes)
        self.start_race()

    # ------------------------------------------------------------------ setup
    def plan_lanes(self, lanes):
        """Race r: the sides' lanes (the duel's two lanes swap each race; a single side keeps its lane)."""
        order = list(lanes.items())
        for r in range(self.rounds):
            if len(order) == 2 and r % 2 == 1:
                (a, la), (b, lb) = order
                self.lane_plan.append({a: lb, b: la})
            else:
                self.lane_plan.append(dict(order))

    def _settle(self):
        """The standing pose's toe position relative to the pelvis (the placement puts the toes behind the start
        line)."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        r = next(iter(self.runners.values()))
        self._place(r, 0.0)
        mujoco.mj_kinematics(m, d)
        return self.toes(r) - float(d.qpos[r.rq])

    def _place(self, r, x):
        """The robot standing at pelvis x in its lane, facing the finish: the library's stand (the walking policy's
        default leg angles, the rest arms), the legs held on the stand gains (owner hold)."""
        r.rig.place(self.d, r.rig.rest, pos=(x, r.y0, G1B.STAND_Z), yaw=0.0)
        r.arb.reset(self.d)
        hold_legs(r.arb, self.d)

    def start_race(self):
        """Place the runners for race self.race: robots standing behind the start line in their lanes, hurdles up."""
        m, d = self.m, self.d
        plan = self.lane_plan[self.race]
        for hs in self.hurdles.values():
            for h in hs:
                d.qpos[h["q"]] = 0.0
                d.qvel[h["v"]] = 0.0
        for n, r in self.runners.items():
            r.side = next(s for s, ln in plan.items() if ln == n)
            self._place(r, -START_W - TOE_GAP - self._stand_offset)
            r.runp.reset()
            r.run_cmd = None
            r.run_rejected = 0
            r.takeover = []
            r.last_plan = {"run": -10 ** 9, "player": -10 ** 9}
            r.st = dict(status="marks", time=None, reason=None, down_since=None, set_xy=None, start_move=None,
                        knocked=[], cleared=0, progress=0.0, front=None, finish_k=None)
        d.time = 0.0
        d.act[:] = 0
        d.ctrl[:] = 0
        d.qacc_warmstart[:] = 0
        mujoco.mj_forward(m, d)
        self.race_k0 = self.k
        self.gun_k = self.race_k0 + int(round((SET_AT_S + self.gun_holds[self.race]) / CONTROL_DT))
        self.set_k = self.race_k0 + int(round(SET_AT_S / CONTROL_DT))
        self.event("on_your_marks")
        for r in self.runners.values():
            r.st["front"] = self.torso_front(r)

    # ------------------------------------------------------------------ queries
    def runner(self, side) -> Runner:
        return next(r for r in self.runners.values() if r.side == side)

    def race_t(self) -> float:
        return (self.k - self.race_k0) * CONTROL_DT

    def clock(self) -> float | None:
        """Seconds since the gun (None before)."""
        return None if self.k < self.gun_k else (self.k - self.gun_k) * CONTROL_DT

    def command_phase(self) -> str:
        if self.stopped or self.done:
            return "finished"
        if self.k < self.set_k:
            return "on_your_marks"
        if self.k < self.gun_k:
            return "set"
        return "running"

    def torso_front(self, r) -> float:
        """The torso's leading x (TR 19.1: the torso, not the head, neck, arms, legs, hands or feet): the leading point
        of the torso link's collision mesh."""
        d, g = self.d, r.torso_geom
        R = d.geom_xmat[g].reshape(3, 3)
        return float(d.geom_xpos[g][0] + np.max(r.torso_pts @ R[0]))

    def toes(self, r) -> float:
        d, m = self.d, self.m
        return max(float(d.geom_xpos[g][0] + m.geom_size[g][0]) for g in r.toe_geoms)

    def event(self, ev, **kw):
        self.events.append({"ev": ev, "k": self.k, "race": self.race + 1, "t": round(self.race_t(), 3), **kw})

    # ------------------------------------------------------------------ commands
    def command(self, side, cmd) -> dict:
        """A validated command (plugin) for the side's robot, effective now (control-step boundary). Returns the
        arbiter's answer: {} or {"rejected": reason} (a rejected command changes nothing)."""
        r, d = self.runner(side), self.d
        t = cmd["type"]
        if t == "withdraw":
            return {"withdrawn": self.withdraw(side)}
        if t == "plan":
            args = (cmd["groups"], cmd["q"], cmd.get("qd"), cmd.get("tau"), cmd.get("kp"), cmd.get("kd"))
            if self.level != "high":
                why = r.arb.plan(d, *args)
                return {"rejected": why} if why else {"rows": len(cmd["q"])}
            why = self._plan_as(r, "player", *args)       # high: the player takes these groups from the run
            if why:
                return {"rejected": why}
            r.takeover = [g for g in GROUPS if g in r.takeover or g in cmd["groups"]]
            self.event("takeover", side=side, groups=list(cmd["groups"]), rows=len(cmd["q"]))
            return {"rows": len(cmd["q"]), "player_groups": list(r.takeover)}
        if t == "run":
            r.run_cmd = RP.clip_cmd(cmd["vx"], cmd["vy"], cmd["wz"])
            if r.takeover:                                # a run hands every taken group back to the running policy
                self.event("handback", side=side, groups=list(r.takeover), why="run")
                r.takeover = []
            return {"run": [round(float(v), 4) for v in r.run_cmd]}
        raise ValueError(t)

    def withdraw(self, side) -> bool:
        """The athlete leaves the race (TR 17.6: an athlete who voluntarily leaves the track may not continue): did
        not finish. The robot keeps its last command."""
        r = self.runner(side)
        if r.st["status"] not in ("marks", "running"):
            return False
        r.st.update(status="dnf", reason="withdrew")
        self.event("dnf", side=side, why="withdrew")
        return True

    # ------------------------------------------------------------------ one control step
    def advance(self):
        if self.stopped or self.done:
            raise RuntimeError("the world is stopped")
        m, d = self.m, self.d
        rs = list(self.runners.values())
        t0 = (self.k - self.race_k0) * CONTROL_DT
        if self.k % 2 == 0:
            for r in rs:
                if r.run_cmd is not None:
                    self._run_step(r)
        for r in rs:
            r.arb.begin_step(d)
        for j in range(1, SUB + 1):
            for r in rs:
                r.arb.apply(d, j)
            mujoco.mj_step(m, d)
            self._contacts()
            self._finish_line(t0 + (j - 1) * PHYS_DT)  # mj_step's positions are those before its integration
        self.k += 1
        self._referee()

    def _plan_as(self, r, who, groups, Q, QD=None, TAU=None, kp=None, kd=None):
        """The arbiter's plan for one source at the high level (the running policy or the player): each source keeps
        its own plan interval (the arbiter's min_plan_interval_steps), so the run's plans do not block the player's."""
        a = r.arb
        a.last_plan_step = r.last_plan[who]
        why = a.plan(self.d, groups, Q, QD, TAU, kp, kd)
        r.last_plan[who] = a.last_plan_step
        return why

    def _run_step(self, r):
        """The high level's run: one policy step from the robot's sensors, its targets as a two-row plan for the
        groups the player has not taken (a taken group comes back when the player's plan has run out)."""
        d, a = self.d, r.arb
        back = [g for g in r.takeover if g not in a.plans or a.plans[g]["i"] >= len(a.plans[g]["Q"])]
        if back:
            r.takeover = [g for g in r.takeover if g not in back]
            self.event("handback", side=r.side, groups=back, why="plan done")
        sd = d.sensordata
        quat = sd[r.s["orientation_pelvis"]:r.s["orientation_pelvis"] + 4]
        gyro = sd[r.s["gyro_pelvis"]:r.s["gyro_pelvis"] + 3]
        tgt = r.runp.step(quat, gyro, d.qpos[r.jq], d.qvel[r.jv], r.run_cmd)
        free = [g for g in GROUPS if g not in r.takeover]
        if not free:
            return
        ix = np.concatenate([GROUPS[g] for g in free])
        rows = np.array(RP.plan_rows(tgt, a.target(), a.lo, a.hi, a.speed * CONTROL_DT * 0.999))[:, ix]
        why = self._plan_as(r, "run", free, rows, kp=np.minimum(RP.KP, a.kp_max)[ix],
                            kd=np.minimum(RP.KD, a.kd_max)[ix])
        if why:
            r.run_rejected += 1

    def _contacts(self):
        """Hurdle contacts by an arm (TR 22.6.2: knocking a hurdle down by hand: see D8) or with another lane's
        hurdle (TR 22.6.3)."""
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if a in self.hurdle_owner:
                    n, hi = self.hurdle_owner[a]
                    for r in self.runners.values():
                        if b in r.hand and r.st["status"] == "running":
                            self.disqualify(r, "TR22.6.2", f"hurdle {hi + 1} of lane {n} touched by an arm")
                        elif b in r.geoms and n != r.lane and r.st["status"] == "running":
                            self.disqualify(r, "TR22.6.3", f"a hurdle in lane {n} touched")

    def _finish_line(self, t_state):
        """Each running robot's torso front against the finish line, every physics step; the crossing time is
        interpolated between the two physics steps around it (TR 19.2: the instant the torso reaches the line)."""
        dist = self.ev["distance"]
        for r in self.runners.values():
            if r.st["status"] != "running":
                continue
            f0, f1 = r.st["front"], self.torso_front(r)
            r.st["front"] = f1
            if f0 < dist <= f1:
                frac = (dist - f0) / (f1 - f0) if f1 > f0 else 1.0
                t = t_state - PHYS_DT + frac * PHYS_DT - (self.gun_k - self.race_k0) * CONTROL_DT
                r.st.update(status="finished", time=round(t, 3), finish_k=self.k)
                self.event("finish", side=r.side, time=round(t, 3))

    def disqualify(self, r, rule, why):
        if r.st["status"] in ("dq", "dnf", "finished"):
            return
        r.st.update(status="dq", reason=f"{rule}: {why}")
        self.event("disqualified", side=r.side, rule=rule, why=why)

    def _referee(self):
        d = self.d
        phase = self.command_phase()
        if self.k == self.set_k:
            self.event("set")
        if self.k == self.gun_k:
            self.event("gun")
        for r in self.runners.values():
            st = r.st
            x, y, z = (float(v) for v in d.qpos[r.rq:r.rq + 3])
            if self.k == self.set_k:
                st["set_xy"] = (x, y)
            if st["status"] == "marks" and self.k >= self.gun_k:
                st["status"] = "running"
            # false start (TR 16.6-16.8): the start movement before 0.100 s after the gun disqualifies
            if st["set_xy"] is not None and st["start_move"] is None and st["status"] in ("marks", "running"):
                if math.hypot(x - st["set_xy"][0], y - st["set_xy"][1]) > START_MOVE_M or self._on_start_line(r):
                    st["start_move"] = self.k
                    react = (self.k - self.gun_k) * CONTROL_DT
                    if react < REACTION_MIN_S - 1e-9:
                        self.disqualify(r, "TR16.8", f"false start (start movement {react:+.3f} s from the gun)")
                    else:
                        self.event("reaction", side=r.side, s=round(react, 3))
            if st["status"] != "running":            # before the gun only the start rules apply (TR 16)
                continue
            st["progress"] = max(st["progress"], min(st["front"], self.ev["distance"]))
            # lane (TR 17.3.1: keep within the allocated lane; see D7)
            if abs(y - r.y0) > LANE_W / 2:
                self.disqualify(r, "TR17.3.1", f"left lane {r.lane}")
                continue
            # down (D9)
            if z < FALL_Z:
                if st["down_since"] is None:
                    st["down_since"] = self.k
                    self.event("down", side=r.side)
                elif (self.k - st["down_since"]) * CONTROL_DT >= DOWN_LIMIT_S:
                    st.update(status="dnf", reason=f"down for {DOWN_LIMIT_S:g} s")
                    self.event("dnf", side=r.side, why="down")
                    continue
            elif st["down_since"] is not None:
                st["down_since"] = None
                self.event("up", side=r.side)
            if phase == "running":
                self._hurdles(r)
        for n, hs in self.hurdles.items():
            for i, h in enumerate(hs):
                if d.qpos[h["q"]] > math.radians(HURDLE_DOWN_DEG) and i not in self._knocked(n):
                    r = self.runners[n]
                    r.st["knocked"].append(i)
                    self.event("hurdle_down", side=r.side, hurdle=i + 1)
        clock = self.clock()
        if clock is not None and clock >= self.ev["limit_s"]:
            for r in self.runners.values():
                if r.st["status"] in ("running", "marks"):
                    r.st.update(status="dnf", reason=f"time limit {self.ev['limit_s']:g} s")
                    self.event("dnf", side=r.side, why="time limit")
        if all(r.st["status"] in ("finished", "dq", "dnf") for r in self.runners.values()):
            self._end_race()

    def _knocked(self, n):
        return self.runners[n].st["knocked"]

    def _on_start_line(self, r):
        """A foot on the start line or beyond it (TR 16.5: no part of the body may touch the line before the gun)."""
        return self.toes(r) > -START_W

    def _hurdles(self, r):
        """TR 22.6.1: at the instant of clearance no foot or leg beside the hurdle below the plane of its top; going
        past a standing hurdle beside it is the same offence. A cleared hurdle counts when the pelvis passes it."""
        d, st = self.d, r.st
        x = float(d.qpos[r.rq])
        for i, h in enumerate(self.hurdles[r.lane]):
            hx = h["x"]
            if i < st["cleared"]:
                continue
            for g in r.legs:
                gx, gy, gz = (float(v) for v in d.geom_xpos[g])
                if abs(gx - hx) < BESIDE_M and abs(gy - r.y0) > BAR["width"] / 2 and gz < HURDLE_H:
                    self.disqualify(r, "TR22.6.1", f"leg beside hurdle {i + 1} below its top")
                    return
            if x > hx + BAR["depth"]:
                st["cleared"] = i + 1
                self.event("hurdle_passed", side=r.side, hurdle=i + 1)
            break

    def _end_race(self):
        res = {}
        for r in self.runners.values():
            st = r.st
            res[r.side] = {"lane": r.lane, "status": st["status"], "time": st["time"], "reason": st["reason"],
                           "progress_m": round(float(st["progress"]), 3), "hurdles_down": len(st["knocked"]),
                           "reaction_s": None if st["start_move"] is None else
                           round((st["start_move"] - self.gun_k) * CONTROL_DT, 3)}
        self.results.append(res)
        self.event("race_over", results=res)
        self.stopped = {"race": self.race}
        if len(self.results) >= self.rounds or self.decided():
            self.done = True

    def decided(self) -> bool:
        """The duel is decided when a side has won more than half the races."""
        if len(self.sides) < 2:
            return False
        wins = self.race_wins()
        return max(wins.values()) > self.rounds // 2

    def race_winner(self, res) -> str | None:
        """The better of the race: a finisher by time, else the farther progress, else None (equal)."""
        order = self.race_order(res)
        if len(order) < 2:
            return order[0] if order else None
        a, b = order[0], order[1]
        return None if self._key(res[a]) == self._key(res[b]) else a

    @staticmethod
    def _key(x):
        return (0, x["time"]) if x["status"] == "finished" else (1, -x["progress_m"]) if x["status"] == "dnf" else (2, 0)

    def race_order(self, res):
        return sorted(res, key=lambda s: self._key(res[s]))

    def race_wins(self):
        wins = {s: 0 for s in self.sides}
        for res in self.results:
            w = self.race_winner(res)
            if w is not None:
                wins[w] += 1
        return wins

    def resume(self):
        if self.done:
            return
        self.stopped = None
        self.race += 1
        self.start_race()

    # ------------------------------------------------------------------ observation helpers
    def body_state(self, side) -> dict:
        """The robot's own sensors: joint encoders and motor torques, the two IMUs (orientation, angular velocity,
        acceleration), who controls each joint group; no position or linear velocity (the real robot has no such
        sensor)."""
        d, r = self.d, self.runner(side)
        a = r.arb
        s = lambda k, n: [round(float(v), 5) for v in d.sensordata[r.s[k]:r.s[k] + n]]  # noqa: E731
        out = {"q": [round(float(v), 5) for v in d.qpos[r.jq]], "dq": [round(float(v), 4) for v in d.qvel[r.jv]],
               "tau": [round(float(v), 3) for v in d.ctrl[a.aid]],
               "q_target": [round(float(v), 5) for v in a.target()],
               "imu_pelvis": {"quat_wxyz": s("orientation_pelvis", 4), "gyro": s("gyro_pelvis", 3),
                              "acc": s("accelerometer_pelvis", 3)},
               "imu_torso": {"quat_wxyz": s("orientation_torso", 4), "gyro": s("gyro_torso", 3),
                             "acc": s("accelerometer_torso", 3)},
               "owner": dict(a.owner)}
        plans = {g: {"row": int(P["i"]), "rows": len(P["Q"])} for g, P in a.plans.items()}
        if plans:
            out["plans"] = plans
        if self.level == "high":
            out["run_command"] = None if r.run_cmd is None else [round(float(v), 4) for v in r.runp.cmd]
            out["control"] = {g: "player" if g in r.takeover else "run" if r.run_cmd is not None else "stand"
                              for g in GROUPS}
        return out

    def state_sha(self) -> str:
        d = self.d
        h = hashlib.sha256()
        for a in (d.qpos, d.qvel, d.ctrl):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        mem = []
        for r in self.runners.values():
            a = r.arb
            mem.append([a.q_a, a.q_b, a.kp, a.kd, a.ff, a.cmd, a.cmd_req, r.rig.policy.state(), a.owner, a.step_i,
                        a.k_walk, {g: P["i"] for g, P in a.plans.items()}, a.act.tau, a.settle, a.ho,
                        r.runp.memory(), r.run_cmd, r.run_rejected, r.takeover, r.last_plan])
        h.update(json.dumps([self.k, self.race, self.results, [r.st for r in self.runners.values()],
                             [r.side for r in self.runners.values()], mem], sort_keys=True, default=_jd).encode())
        return h.hexdigest()


def hold_legs(arb, d):
    """The legs to the arbiter's hold (stand gains, gravity support) at their current targets, without a handover:
    how every robot stands before the gun."""
    L = arb.GROUPS["legs"]
    arb.plans.pop("legs", None)
    arb.ho = arb.settle = None
    arb.kicker = None
    arb.cmd_req = np.zeros(3)
    arb.cmd = np.zeros(3)
    arb.q_a[L] = arb.q_b[L] = d.qpos[arb.qadr[L]]
    arb._set_owner("legs", "hold", "stand")


def _jd(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def seat_model_xml() -> str:
    """The robot's own model for the low-level player's container (seat/g1_robot.xml): the library G1 standing on a
    flat floor (the match's mount: no hand, the head camera's tilt, its IMU sensors and the library's self-collision), with the
    match's physics options; its motors take joint torques. Nothing of the track, the hurdles or the referee.
    Regenerate: python3 track.py seat > seat/g1_robot.xml (in the sport's image)."""
    root = ET.fromstring('<mujoco model="g1_athletics_robot_only"><compiler angle="radian" autolimits="true"/>'
                         f'<option timestep="{PHYS_DT!r}" integrator="implicitfast"/><worldbody>'
                         '<geom name="floor" type="plane" size="20 20 0.05" contype="1" conaffinity="5"/>'
                         '</worldbody><sensor/><contact/></mujoco>')
    p = ""
    BODY.mount(root, p, (0.0, 0.0, 0.0), 0.0, hand=None, lod=LOD, head_pitch=HEAD_PITCH_RAD, meshdir=None)
    for m_ in root.find("asset").findall("mesh"):
        m_.set("file", os.path.basename(m_.get("file")))
    root.find("compiler").set("meshdir", "meshes")
    sens = root.find("sensor")
    for where in ("pelvis", "torso"):
        s = f"imu_in_{where}"
        ET.SubElement(sens, "framequat", name=f"orientation_{where}", objtype="site", objname=s)
        ET.SubElement(sens, "gyro", name=f"gyro_{where}", site=s)
        ET.SubElement(sens, "accelerometer", name=f"accelerometer_{where}", site=s)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["seat"]:
        sys.stdout.write(seat_model_xml())
