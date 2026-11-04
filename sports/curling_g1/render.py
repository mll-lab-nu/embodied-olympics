"""Camera renderer for the curling match: a MuJoCo scene used ONLY for drawing (the physics is curling.py and the
delivery's own MuJoCo model, delivery.py).

Stones are mocap bodies placed at the simulated positions; the sheet (its houses and lines) is static geometry on the
rink's ice, in a championship venue (scenery.py: five sheets A-E with dividers and lettered end boards, the rink's
boards, scoreboards over every sheet's ends, broadcast camera positions, the officials' table, stands with spectators,
a lit truss ceiling; the only words are "CURLING").
The robot: the delivery's Unitree G1 (bodies/unitree_g1 via G1Body.mount, the players' level of detail "25k"; a team
top: the torso navy with chest stripes in both teams' colours, titanium shells, graphite joints), drawn only (no
physics here). Between throws it
stands ready in the hack facing down the sheet, as a thrower before a delivery (READY_QPOS), below the hack camera's
field of view and far from the house camera's (tests). The replay videos also draw every delivery (Recorder: the
robot's and the stone's poses from delivery.Delivery.run's frames), the robot in its slide pose with the stone in its
hand.
Two pinhole arena cameras (world poses and intrinsics in CAMERAS):
  house : straight down onto the far house from 20 m, image up = +y (towards the back line), image right = +x; the
          players' (also served by `game spec`).
  hack  : an elevated end camera behind the hack looking down the sheet at the far house; the replay videos' main view
          only (the players' until curling_g1-11).
and the robot's own head camera (head_camera(): head_left as the real G1's, its RealSense D435i colour stream, where
Unitree's g1 URDF mounts it, tilted HEAD_PITCH down; _d435i) where the robot stands ready, its trunk leaned back
(WAIT_WAIST_PITCH) so that the camera faces down the sheet.
Two scenes: the match's (scene_xml(): the players' images and the core's replay video) and this module's replay
videos' (scene_xml(spectators=True), Renderer: the same, the ice reflecting the hall; a CPU renderer draws the scene a
second time for it). These videos add a chase view of the delivery and a travel view of the stone (Renderer.chase,
Renderer.track: free cameras following the robot and the stone). CPU rendering (osmesa)."""
from __future__ import annotations

import functools
import io
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import curling as C  # noqa: E402
import delivery as DV  # noqa: E402  (the robot: the delivery's G1 and its joints)
import scenery as S  # noqa: E402  (the arena round the sheet)
from bodies.unitree_g1.body import STAND_Z  # noqa: E402

NSLOT = 2 * C.N_STONES
YELLOW = "0.96 0.80 0.08 1"
RED = "0.85 0.10 0.10 1"
OFF_SHEET = lambda i: [20.0 + i, -20.0, 0.0]            # noqa: E731  (where an unused stone slot waits)

# the robot between throws (curling_g1-8): standing ready in the hack (its pelvis over the hack point), facing down
# the sheet, as a thrower before a delivery, so its head camera sees what the thrower sees; below the hack camera's
# view (its lowest ray passes 4.4 m above the hack; it sees the ice from y = 22 m on) and far from the house camera's
# (y = 31 .. 41 m). Until curling_g1-7 it waited at the side of the sheet (-2.0, 2.2), outside every view
ROBOT_LOD = "25k"                                       # the players' level of detail (bodies/unitree_g1 body.toml)
READY_XY, READY_YAW = (0.0, 0.0), math.pi / 2
HEAD_PITCH = 0.8308                                     # rad: the head camera's tilt down, the real G1's (Unitree's g1
                                                        # URDF, d435_joint; task 25, the user's decision of 10-29: the
                                                        # head camera as the real robot's). Drawn only: the delivery's
                                                        # model and the low level's toolkit keep the library's mount (the
                                                        # camera has no mass)
WAIT_WAIST_PITCH = -0.52                                # rad: the ready pose's waist pitch, leaning the trunk back to the
                                                        # joint's limit (model.xml waist_pitch_joint -0.52..0.52) so that
                                                        # the trunk-fixed camera faces down the sheet, 17.8 deg down: it
                                                        # sees the ice from about 1.5 m ahead to the far end, the far house
                                                        # near the image's top edge (the user, 11-03: the head camera
                                                        # facing the target; it was 47.6 deg down, the ice within 2.4 m).
                                                        # Drawn only, as READY_QPOS: no physics poses the robot between
                                                        # throws, and every delivery starts from its own settled pose
D435I_POS = (0.0576235, 0.01753, 0.41987)               # m: the D435i in torso_link (the same URDF joint)
D435I_FOVY = 42.5                                       # deg: its colour stream's vertical field of view (69.4 across)
HEAD = {"name": "head", "width": 640, "height": 360}    # the head camera's image (16:9, a D435i colour mode's shape)
READY_Z = STAND_Z - 0.0088                              # m: the pelvis; the feet's contact spheres touch the ice (tests)
READY_JOINTS = {**dict(zip(DV.LEGS, DV.DECL["legs"]["stance"])),                 # the body's stance (the walking
                # policy's default_angles, the same numbers: a seat's practice holds no walker file, v0.1)
                "waist_yaw_joint": DV.DECL["rest"]["waist"][1], "waist_roll_joint": 0.0,
                "waist_pitch_joint": WAIT_WAIST_PITCH,       # the rest's is 0: the camera faced the ice at its feet
                **{f"right_{a}_joint": v for a, v in zip(DV.ARM, DV.DECL["rest"]["arm"])},      # the library's rest arms
                **{f"left_{a}_joint": v for a, v in zip(DV.ARM, DV.DECL["rest"]["other_arm"])}}
READY_QPOS = [READY_XY[0], READY_XY[1], READY_Z, math.cos(READY_YAW / 2), 0.0, 0.0, math.sin(READY_YAW / 2)] + \
    [float(READY_JOINTS[n]) for n in DV.LOG_JOINTS]   # the free joint, then the joints (model order = LOG_JOINTS)
DELIVERY_FRAME_S = 0.1                                  # the replay videos: a delivery frame every 0.1 s (real time at
HOLD_FRAMES = 5                                         # 10 fps), its start held this many frames more (the set-up)


def _look(pos, target):
    d = np.array(target, float) - np.array(pos, float)
    d /= np.linalg.norm(d)
    z = -d
    x = np.cross(d, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return x, y, z


def _cam(name, pos, target, fovy, w, h):
    x, y, z = _look(pos, target) if name != "house" else (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                                                           np.array([0, 0, 1.0]))
    f = (h / 2) / math.tan(math.radians(fovy) / 2)
    return {"name": name, "pos": [float(v) for v in pos], "fovy_deg": fovy, "width_px": w, "height_px": h,
            "focal_px": round(f, 3), "principal_point_px": [w / 2, h / 2],
            "axes_world": {"image_right": [round(float(v), 6) for v in x], "image_up": [round(float(v), 6) for v in y],
                           "optical_axis_forward": [round(float(-v), 6) for v in z]},
            "_xyaxes": " ".join(f"{v:.6f}" for v in list(x) + list(y))}


CAMERAS = [
    _cam("house", (0.0, 36.2, 20.0), None, round(math.degrees(2 * math.atan(0.25)), 4), 600, 1000),
    _cam("hack", (0.0, -3.0, 5.0), (0.0, 37.0, 0.0), 8.0, 1024, 576),
]


def _box(name, x, y, sx, sy, z, rgba):
    return (f'<geom name="{name}" type="box" pos="{x} {y} {z}" size="{sx} {sy} 0.0008" rgba="{rgba}" '
            'contype="0" conaffinity="0"/>')


def _stone(i: int) -> str:
    """Stone slot i (a mocap body): a granite body whose polished top (seen from above a bluish grey ring round the
    coloured top: the camera-only reference finds it so) is lighter than its sides (out of that grey seen from above,
    so a stone's side does not pull its ring's centre), a darker striking band, the dark running band, the team's
    coloured top and handle on a dark stem (inside the top's radius seen from above)."""
    col = YELLOW if i < C.N_STONES else RED
    v = 'contype="0" conaffinity="0"'
    return (f'<body name="stone{i}" mocap="true" pos="{20 + i} -20 0">'
            f'<geom type="cylinder" pos="0 0 0.055" size="{C.R} 0.052" material="granite_side" {v}/>'
            f'<geom type="cylinder" pos="0 0 0.1073" size="{C.R} 0.0005" material="granite" {v}/>'
            f'<geom type="cylinder" pos="0 0 0.05" size="{C.R + 0.0008} 0.011" material="strike" {v}/>'
            f'<geom type="cylinder" pos="0 0 0.0035" size="{C.R - 0.02} 0.0035" material="runner" {v}/>'
            f'<geom type="cylinder" pos="0 0 0.109" size="0.105 0.003" rgba="{col}" material="handle" {v}/>'
            f'<geom type="cylinder" pos="0 0 0.118" size="0.022 0.008" material="bolt" {v}/>'
            f'<geom type="box" pos="0.0125 0 0.13" size="0.0675 0.018 0.016" rgba="{col}" material="handle" {v}/>'
            f'<geom type="cylinder" pos="0.08 0 0.13" size="0.018 0.016" rgba="{col}" material="handle" {v}/>'
            '</body>')


@functools.lru_cache(maxsize=2)
def scene_xml(spectators: bool = False) -> str:
    """The scene's MJCF: the match's sheet (its houses and lines: named geoms) on the rink's ice, the stones (mocap
    bodies), the two players' cameras, the arena round the sheet (scenery.py) and the robot for drawing.
    spectators: this module's replay videos' scene (Renderer): the same, its ice reflecting the hall (a CPU renderer
    draws the scene a second time for it: not in the players' images nor in the core's replay video, which has a
    time limit)."""
    g = []
    for tag, ty in (("far", C.TEE_Y), ("near", S.NEAR_TEE)):
        for i, (r, rgba) in enumerate(((C.HOUSE_R, S.BLUE), (1.219, S.WHITE), (0.610, S.RED), (0.152, S.WHITE))):
            g.append(f'<geom name="{tag}_ring{i}" type="cylinder" pos="0 {ty} {0.0004 + 0.0004 * i}" size="{r} 0.0004" '
                     f'rgba="{rgba}" contype="0" conaffinity="0"/>')
    top, h = 0.0025, S.LINE_W / 2
    for tag, y, w in S.LINES:                                     # the WCF lines (scenery.LINES: R1(b))
        g.append(_box(tag, 0, y, C.HALF_W, w, top, S.RED if "hog" in tag else S.LINE))
    for tag, y in (("near_hack", 0.0), ("far_hack", S.FAR_HACK)):
        g.append(_box(tag, 0, y, 0.229, h, top, S.LINE))
    for i, (y, s) in enumerate((y, s) for y in S.COURTESY_Y for s in (-1, 1)):
        g.append(_box(f"courtesy{i}", s * (C.HALF_W - S.COURTESY_L / 2), y, S.COURTESY_L / 2, h, top, S.LINE))
    g.append(_box("centre", 0, S.FAR_HACK / 2, h, S.FAR_HACK / 2, top, S.LINE))
    cams = "".join(f'<camera name="{c["name"]}" pos="{" ".join(map(str, c["pos"]))}" xyaxes="{c["_xyaxes"]}" '
                   f'fovy="{c["fovy_deg"]}"/>' for c in CAMERAS)
    xml = f"""<mujoco model="curling_sheet">
  <compiler angle="radian" autolimits="true"/>
  <visual><global offwidth="1280" offheight="1280" fovy="40"/><quality shadowsize="0" numslices="96"/>
    <map znear="0.005"/>
    <headlight ambient="0.34 0.34 0.34" diffuse="0.3 0.3 0.3" specular="0.05 0.05 0.05"/></visual>
  <asset>
    {S.assets(spectators)}
    <material name="granite" rgba="0.575 0.575 0.607 1" specular="0.25" shininess="0.5"/>
    <material name="granite_side" rgba="0.42 0.42 0.455 1" specular="0.3" shininess="0.5"/>
    <material name="strike" rgba="0.33 0.33 0.35 1" specular="0.15" shininess="0.3"/>
    <material name="runner" rgba="0.16 0.16 0.17 1" specular="0.1"/>
    <material name="bolt" rgba="0.1 0.1 0.11 1" specular="0.5" shininess="0.6"/>
    <material name="handle" specular="0.35" shininess="0.6"/>
  </asset>
  <worldbody>
    {S.lights()}
    {S.worldbody()}
    {''.join(g)}
    {''.join(_stone(i) for i in range(NSLOT))}
    {cams}
  </worldbody>
</mujoco>"""
    return _robot(xml)


ROBOT_LOOK = {"g1_m_metal": ("0.6 0.615 0.64 1", "0.6", "0.7"),          # satin titanium shells
              "g1_m_black": ("0.085 0.09 0.1 1", "0.4", "0.5")}         # graphite joints
NAVY = "0.045 0.075 0.18 1"
ROBOT_ACCENT = tuple(float(v) for v in NAVY.split())                    # the torso: a navy team top
STRIPES = (("0.93 0.74 0.1 1", 0.262), ("0.8 0.07 0.09 1", 0.244))     # its chest stripes (colour, height on the
                                                                        # torso): both teams' colours, the same robot
                                                                        # throws both teams' stones
GEAR = "0.1 0.1 0.11 1"                                                 # the drawn grip adapter and stabiliser: black
                                                                        # rubber (deviation D15: drawn only)
ADAPTER = ((0.0125, 0.017, -0.0055), (0.05, 0.033, 0.0215))             # the grip adapter: a block in the handle's
                                                                        # frame (centre, half sizes, m) from the grip bar
                                                                        # (the wrist flange is welded to it) down onto the
                                                                        # stone's drawn handle (its top 27 mm lower)
STABILISER = (0.05, 0.09, 0.02)                                         # half sizes (m): a block flat on the ice under
                                                                        # the left palm pad, its long side forward


def _gear(root) -> None:
    """Deviation D15 (drawn only: no mass, no contact; the delivery's physics is the weld and the palm pad): the G1
    has no hand, so its right wrist flange (right_mount, welded to the stone's grip bar) carries a grip adapter
    clamped on the stone's handle (a block placed by the hold's relpose), and its left wrist (left_mount) a
    stabiliser, a block flat on the ice round the delivery's palm pad (placed from the settled pose: the left arm
    holds it through the slide)."""
    S = DV.seat_pose()
    rel = S["settled"]["relpose"]                                 # the handle in right_mount's frame (pos, quat)
    Rr = np.zeros(9)
    mujoco.mju_quat2Mat(Rr, np.array(rel[3:7], float))
    a_pos = np.array(rel[:3], float) + Rr.reshape(3, 3) @ np.array(ADAPTER[0])
    m = mujoco.MjModel.from_xml_string(DV.model_xml(S))           # the left wrist in the settled start
    d = mujoco.MjData(m)
    d.qpos[:] = S["settled"]["start_qpos"]
    mujoco.mj_kinematics(m, d)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_mount")
    Rl = d.xmat[b].reshape(3, 3)
    pad = d.xpos[b] + Rl @ np.array(S["palm_pad"]["pos"], float)
    s_pos = Rl.T @ (np.array([pad[0], pad[1], STABILISER[2]]) - d.xpos[b])
    s_quat = DV.quat_of(Rl.T)                                     # the world's axes in the wrist's frame
    fmt = lambda v: " ".join(f"{float(x):.6f}" for x in v)                                   # noqa: E731
    for bd in root.iter("body"):
        if bd.get("name") == "right_mount":
            ET.SubElement(bd, "geom", name="grip_adapter", type="box", pos=fmt(a_pos), quat=fmt(rel[3:7]),
                          size=fmt(ADAPTER[1]), rgba=GEAR, contype="0", conaffinity="0", group="2", mass="0")
        elif bd.get("name") == "left_mount":
            ET.SubElement(bd, "geom", name="stabiliser", type="box", pos=fmt(s_pos), quat=fmt(s_quat),
                          size=fmt(STABILISER), rgba=GEAR, contype="0", conaffinity="0", group="2", mass="0")


def _d435i(root: ET.Element) -> None:
    """The head camera moved to where the real G1 has its D435i (D435I_POS) with its field of view (the mount's tilt:
    G1Body.mount's head_pitch)."""
    b = next(b for b in root.iter("body") if b.get("name") == "head_cam")
    b.set("pos", " ".join(repr(v) for v in D435I_POS))
    c = next(c for c in b.iter("camera") if c.get("name") == "head_left")
    c.set("pos", "0 0 0")
    c.set("fovy", repr(D435I_FOVY))


def _robot(xml: str) -> str:
    """The robot for drawing: the library's G1 as the delivery mounts it (no hand; G1Body.mount; its head camera on the
    sport's tilt HEAD_PITCH), a team top (the torso
    navy with two thin chest stripes in the teams' colours, the maker's mark covered in navy), the shells satin
    titanium and the joints graphite, the grip adapter and the stabiliser drawn on its wrists (_gear); its pelvis free (render states pose it: READY_QPOS, or a delivery's frame); no
    motors, no self-collision pairs."""
    root = ET.fromstring(xml)
    DV.BODY.mount(root, "", (READY_XY[0], READY_XY[1], 0.0), READY_YAW, hand=None, arm="right", lod=ROBOT_LOD,
                  self_collision=False, accent=ROBOT_ACCENT, head_pitch=HEAD_PITCH)
    _d435i(root)
    root.remove(root.find("actuator"))
    for mt in root.iter("material"):
        if mt.get("name") in ROBOT_LOOK:
            rgba, spec, shine = ROBOT_LOOK[mt.get("name")]
            mt.set("rgba", rgba)
            mt.set("specular", spec)
            mt.set("shininess", shine)
    torso = next(b for b in root.iter("body") if b.get("name") == "torso_link")
    for g in torso.findall("geom"):
        if g.get("mesh") == "g1_logo_link":
            g.set("rgba", NAVY)
    for rgba, z in STRIPES:
        ET.SubElement(torso, "geom", type="box", pos=f"0.083 0 {z}", size="0.014 0.093 0.006", rgba=rgba,
                      contype="0", conaffinity="0", group="2", mass="0")
    _gear(root)
    return ET.tostring(root, encoding="unicode")


def state(stones=(), robot=None, held=None) -> dict:
    """A render state of scene_xml(): the robot's qpos (robot: its free joint and joints, 36 numbers; None: ready,
    READY_QPOS) and every stone slot's mocap pose: stones (id, team, x, y, a) on the ice, the others off the sheet;
    held: (id, stone qpos (7: position, quaternion)) of the stone in the robot's hand during a delivery."""
    pos = [OFF_SHEET(i) for i in range(NSLOT)]
    quat = [[1.0, 0.0, 0.0, 0.0] for _ in range(NSLOT)]
    for sid, _team, x, y, a in stones:
        pos[sid] = [x, y, 0.0]
        quat[sid] = [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]
    if held is not None:
        sid, q = held
        pos[sid], quat[sid] = [float(v) for v in q[:3]], [float(v) for v in q[3:7]]
    return {"qpos": list(READY_QPOS if robot is None else robot), "mocap_pos": pos, "mocap_quat": quat}


@functools.lru_cache(maxsize=1)
def head_camera() -> dict:
    """The robot's head camera where it stands ready (READY_QPOS) as a renderer camera definition: the scene's
    head_left camera (the real G1's D435i: _d435i, HEAD_PITCH) after mj_kinematics, size HEAD. The robot is
    always ready when a player observes, so this pose is the same in every observation."""
    m = mujoco.MjModel.from_xml_string(scene_xml())
    d = mujoco.MjData(m)
    d.qpos[:] = READY_QPOS
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    c = m.camera("head_left").id
    pos, R = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    r6 = lambda v: [round(float(x), 6) for x in v]    # noqa: E731
    return {"name": HEAD["name"], "pos": r6(pos), "lookat": r6(pos - R[:, 2]), "up": r6(R[:, 1]),
            "fovy_deg": float(m.cam_fovy[c]), "width": HEAD["width"], "height": HEAD["height"]}


def delivery_states(before, sid: int, frames, hold: int = HOLD_FRAMES, t_release=None) -> list[dict]:
    """The render states of one delivery: the robot and stone `sid` from delivery.Delivery.run's frames, the other
    stones at rest where they were (before: (id, team, x, y, a)); the first frame `hold` times more. The frames from
    t_release on carry "released": sid (replay_video's top-down view; the renderers read only qpos and mocap)."""
    rest = [s for s in before if s[0] != sid]
    out = []
    for i, f in enumerate(frames):
        st = state(rest, f["robot"], (sid, f["stone"]))
        if t_release is not None and f["t"] >= t_release:
            st["released"] = sid
        out += [st] * (1 + (hold if i == 0 else 0))
    return out


class Recorder:
    """The replay videos' capture (a match never builds one): set on a Match (curling.Match, duel_core.Duel), it wraps
    its deliver (plugin.deliver: the same release dict; the delivery's frames ride beside it, delivery.Delivery.run's
    frames_every) and its frames_cb, and turns every throw into render states: the delivery (every `every` s of
    simulated time: the robot sliding from the hack in its slide pose, the handle turn, the release, the hand lift),
    then the stones' travel (the ice model's frames, every 1 s, from the end of the delivery's frames on) with the
    robot back at its place. take(): what came since the last take, [(kind, state, info)], kind "delivery" (info:
    the throw record), "travel" (the throw record) or "end" (state None, info: the end's result)."""

    def __init__(self, match, deliver, every: float = DELIVERY_FRAME_S, hold: int = HOLD_FRAMES):
        self.m, self.deliver, self.every, self.hold = match, deliver, every, hold
        self.items, self.cur = [], None
        match.deliver, match.frames_cb = self._deliver, self._cb

    def _deliver(self, team, cmd, noise, key=None):
        m = self.m
        before = [(s["id"], s["team"], s["x"], s["y"], s["a"]) for s in m.sheet.stones]
        rel = dict(self.deliver(team, cmd, noise, key, frames_every=self.every))
        self.cur = (before, m.stone_id(team), rel.pop("frames", None) or [])
        return rel

    def _cb(self, frames, rec, m):
        if frames is None:
            self.items.append(("end", None, rec))
            return
        before, sid, dfr = self.cur if self.cur is not None else ([], rec["sid"], [])
        self.cur = None
        t_rel = (rec.get("release") or {}).get("t_release")
        self.items += [("delivery", st, rec) for st in delivery_states(before, sid, dfr, self.hold, t_rel)]
        skip = dfr[-1]["t"] - t_rel - 1e-6 if dfr and t_rel is not None else -1.0   # the travel the delivery showed
        self.items += [("travel", dict(state(st), released=sid), rec) for t, st in frames if t >= skip]

    def take(self) -> list:
        out, self.items = self.items, []
        return out


VIEW = (768, 432)                                       # the replay videos' main view (width, height)
CHASE = {"ahead_m": 0.5, "lookat_z": 0.32, "distance_m": 3.4, "azimuth_deg": 215.0, "elevation_deg": -7.0}
                                                        # the chase view (Renderer.chase): low, in front of the robot
                                                        # and right of it, looking back at it and the stone
TRACK = {"ahead_m": 2.5, "y_range": (14.0, C.TEE_Y), "lookat_z": 0.15, "distance_m": 10.5, "azimuth_deg": 62.0,
         "elevation_deg": -21.0}                        # the travel view (Renderer.track): high behind the stone and
                                                        # left of it, looking down the sheet; it stops at the house


class Renderer:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(scene_xml(spectators=True))
        self.d = mujoco.MjData(self.m)
        self.r = {c["name"]: mujoco.Renderer(self.m, c["height_px"], c["width_px"]) for c in CAMERAS}
        self._free = None

    def set_state(self, st: dict) -> None:
        """A render state (state(): the robot's qpos, the stones' mocap poses)."""
        self.d.qpos[:] = st["qpos"]
        self.d.mocap_pos[:] = st["mocap_pos"]
        self.d.mocap_quat[:] = st["mocap_quat"]
        mujoco.mj_forward(self.m, self.d)

    def set_stones(self, stones) -> None:
        """stones: iterable of (id, team, x, y, angle); the robot ready at its place."""
        self.set_state(state(stones))

    def image(self, cam: str) -> np.ndarray:
        r = self.r[cam]
        r.update_scene(self.d, camera=cam)
        return r.render()

    def free(self, lookat, distance: float, azimuth: float, elevation: float, size=VIEW) -> np.ndarray:
        """A free camera's image (replay videos only): looking at `lookat` from `distance` m, azimuth and elevation
        in degrees (MuJoCo's free camera), size (width, height) at most the scene's off-screen buffer."""
        if self._free is None or self._free[2] != tuple(size):
            if self._free is not None:
                self._free[0].close()
            self._free = (mujoco.Renderer(self.m, size[1], size[0]), mujoco.MjvCamera(), tuple(size))
        r, cam, _ = self._free
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        r.update_scene(self.d, camera=cam)
        return r.render()

    def chase(self) -> np.ndarray:
        """The chase view of a delivery: low, in front of the robot and right of it, following its pelvis (the stone
        in its hand, the handle turn, the release, the hand lift)."""
        c = CHASE
        return self.free([self.d.qpos[0], self.d.qpos[1] + c["ahead_m"], c["lookat_z"]], c["distance_m"],
                         c["azimuth_deg"], c["elevation_deg"])

    def track(self, sid: int) -> np.ndarray:
        """The travel view: high behind stone `sid` and left of it, following it down the sheet until the house (a
        stone off the sheet: the house)."""
        c, (x, y, _z) = TRACK, self.d.mocap_pos[sid]
        lo, hi = c["y_range"]
        ty = hi if y < 0 else min(max(y + c["ahead_m"], lo), hi)
        tx = 0.0 if y < 0 else 0.5 * x
        return self.free([tx, ty, c["lookat_z"]], c["distance_m"], c["azimuth_deg"], c["elevation_deg"])

    def png(self, cam: str) -> bytes:
        b = io.BytesIO()
        Image.fromarray(self.image(cam)).save(b, format="PNG", optimize=True)
        return b.getvalue()

    def video_frame(self, banner: str, chase: bool = False, track: int | None = None) -> np.ndarray:
        """The replay videos' frame: the main view (the hack camera; chase: the chase view of the delivery; track: the
        travel view of that stone) and the house camera."""
        main = Image.fromarray(self.chase() if chase else self.track(track) if track is not None else
                               np.asarray(Image.fromarray(self.image("hack")).resize(VIEW, Image.BILINEAR)))
        house = Image.fromarray(self.image("house")).resize((260, 432), Image.BILINEAR)
        canvas = Image.new("RGB", (1028, 468), (20, 20, 24))
        canvas.paste(main, (0, 36)); canvas.paste(house, (768, 36))
        dr = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except OSError:
            font = ImageFont.load_default()
        dr.text((10, 7), banner, fill=(240, 240, 240), font=font)
        return np.asarray(canvas)

    def close(self) -> None:
        for r in list(self.r.values()) + ([self._free[0]] if self._free else []):
            r.close()


def write_throw(w, rd: Renderer, items, banner, fps: int) -> None:
    """Append one throw's frames (Recorder.take()'s delivery and travel items) to the video writer `w`: the delivery
    in the chase view, the travel in the travel view of the thrown stone, the final position held half a second."""
    last = None
    for kind, st, info in items:
        rd.set_state(st)
        last = {"chase": kind == "delivery", "track": info["sid"] if kind == "travel" else None}
        w.append_data(rd.video_frame(banner, **last))
    if last is not None:
        frame = rd.video_frame(banner, **last)
        for _ in range(fps // 2):
            w.append_data(frame)


def render_match_video(level: int, seed: int, decisions: list[dict], path: str, deliver, kd: float, hammer: int,
                       fps: int = 10) -> None:
    """Replay the match in a fresh Match and write a video: every delivery in the chase view at real time (a frame
    every 1 / fps s of simulated time: the G1 sliding from the hack, the handle turn, the release, the hand lift), then
    the stones' travel in the hack view (every 1 s of simulated time = one frame, 10x speed); the final position of
    every throw and the end's result are held for a moment. curling_g1: as CurlingMatch builds it, with the match's
    delivery (plugin.make_deliver(cfg): the G1; it takes frames_every), noise seed, ice (plugin.ice_kd(cfg)) and
    hammer in end 1 (plugin.match_hammer(cfg)). The video's delivery frames never change the match (Recorder)."""
    import imageio.v2 as imageio
    rd = Renderer()
    w = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=4)
    who = {0: "YOU (yellow)", 1: "OPPONENT (red)"}
    m = C.Match(level, kd)
    m.hammer = hammer
    m.L["seed"] = int(seed)
    rec = Recorder(m, deliver, every=1.0 / fps)
    inner = m.frames_cb

    def cb(frames, info, mm):
        inner(frames, info, mm)
        items = rec.take()
        if frames is None:
            msg = ("blank end" if info["team"] < 0 else f"{who[info['team']]} scores {info['points']}")
            ban = f"End {info['end_over'] + 1} over: {msg}   |   match  you {mm.score[0]} - {mm.score[1]} opponent"
            for _ in range(fps * 2):
                w.append_data(rd.video_frame(ban))
            return
        ban = (f"End {info['end'] + 1}  throw {info['k'] + 1}/{2 * C.N_STONES}  {who[info['team']]}   "
               f"{C.command_text(info)}   |   you {mm.score[0]} - {mm.score[1]} opp")
        write_throw(w, rd, items, ban, fps)

    m.frames_cb = cb
    rd.set_stones([])
    for _ in range(fps):                                     # title card (also: a video even with no throws)
        w.append_data(rd.video_frame(f"Curling match, opponent level {level}: YOU (yellow) vs OPPONENT (red)"))
    try:
        m.replay(decisions)
    finally:
        w.close()
        rd.close()


# ------------------------------------------------------------------ the replay video with the house camera after release
VIDEO_SCALE = 2                                         # replay_video draws at twice the broadcast camera's size
                                                        # (1280 x 720), so the house camera's picture fills its height


def house_camera(height: int) -> dict:
    """The house camera (CAMERAS "house": the player's top-down view of the far house, fixed, straight down from 20 m,
    image up = +y) as a camera definition `height` pixels high in its own shape (600 x 1000): the player's picture
    (our sheet from the far hog line to behind the back line)."""
    c = next(c for c in CAMERAS if c["name"] == "house")
    x, y, z = c["pos"]
    return {"name": "house", "pos": [x, y, z], "lookat": [x, y, 0.0], "up": [0.0, 1.0, 0.0], "fovy_deg": c["fovy_deg"],
            "width": round(height * c["width_px"] / c["height_px"]), "height": height}


def replay_video(plugin: str, data: str, out: str, hold_s: float = 1.0) -> dict:
    """A match's replay video with the house camera after every release: the frames core.spectator.render_video
    draws (the same episode replay, scene, renderer, frame rate, delivery frames and held positions), each with its
    own camera: sport.toml [broadcast] camera up to the release, then house_camera (fixed, centred on a dark frame)
    until the stones rest and while they rest (hold_s on every throw's last frame, also before the scripted team's
    reply in the same action and before an end's sheet is cleared), the broadcast camera again at the next delivery;
    VIDEO_SCALE times
    the broadcast camera's size. core's replay video has one camera, so a
    task's own replay.mp4 keeps the broadcast camera; this draws the video again from the match's
    data/episode.jsonl (python3 render.py PLUGIN DATA_DIR OUT.mp4, with the simulator's root on PYTHONPATH, in the
    sport's image). Spectator output only: the match is never read back or changed."""
    import imageio.v2 as imageio
    from pathlib import Path

    import renderers
    from core import floatmode
    from core import spec as spec_mod
    from core.episode import header_cfg, load_plugin, read_header, read_rows, replay
    from core.spectator import spectator_scene
    from renderers.base import CameraDef
    floatmode.ensure(floatmode.wanted("auto", read_header(Path(data) / "episode.jsonl"), data), "render.replay_video")
    sport, decl = load_plugin(plugin), spec_mod.load(plugin)
    rows = read_rows(Path(data) / "episode.jsonl")
    cfg = header_cfg(next(r for r in rows if r["ev"] == "header"))
    bc = decl.get("broadcast") or {}
    fps, base = int(bc.get("fps", 10)), dict(bc["camera"])
    base["width"], base["height"] = VIDEO_SCALE * int(base["width"]), VIDEO_SCALE * int(base["height"])
    scene, scene_what = spectator_scene(sport, plugin, cfg)
    name = cfg.renderer or (decl.get("observation") or {}).get("renderer") or renderers.DEFAULT
    R = renderers.load(name)(scene)
    repeat = max(1, int(round(fps * hold_s)))
    w = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    n, top, house = 0, False, house_camera(base["height"])
    x0 = (base["width"] - house["width"]) // 2

    def put(st, cam, k=1):
        nonlocal n
        img = R.render(st, [CameraDef.from_dict(cam)])[0]
        if cam is house:
            img = np.pad(img, ((0, 0), (x0, base["width"] - house["width"] - x0), (0, 0)), constant_values=20)
        for _ in range(k):
            w.append_data(img)
        n += k

    def draw(match, *_):
        nonlocal top
        last = None                                     # the last frame drawn: a throw's stones at rest at its end
        for st in match.spectator_frames() or ():
            if last is not None and top and st.get("released") is None:
                put(last, house, repeat)                # another delivery in the same action (the scripted team's
            top = st.get("released") is not None        # reply): the stones at rest held first, as after an action
            put(st, house if top else base)
            last = st
        # the last frame held: an end's last stones at rest, not the state after the action (the sheet already
        # cleared for the next end)
        put(last if last is not None else match.render_state(), house if top else base, repeat)

    try:
        replay(sport, rows, observer=draw)
    finally:
        w.close()
    return {"video": n > 0, "frames": n, "fps": fps, "renderer": name, "scene": scene_what,
            "camera": f"{base.get('name', 'broadcast')} -> house after the release"}


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(replay_video(*sys.argv[1:4])))
