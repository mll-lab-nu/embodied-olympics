"""Camera renderer for the curling match: a MuJoCo scene used ONLY for drawing (the physics is curling.py and the
delivery's own MuJoCo model, delivery.py).

Stones are mocap bodies placed at the simulated positions; the sheet (ice, houses, lines) is static geometry.
The robot: the delivery's Unitree G1 (bodies/unitree_g1 via G1Body.mount, the players' level of detail "25k", its own
materials), drawn only (no physics here). Between throws it stands ready on the ice at the left side of the sheet,
level with the near house (READY_QPOS), outside both cameras' fields of view: the players' images are the same as
without it (tests). The replay videos also draw every delivery (Recorder: the robot's and the stone's poses from
delivery.Delivery.run's frames), the robot in its slide pose with the stone in its hand.
Two pinhole cameras (world poses and intrinsics in CAMERAS, also served by `game spec`):
  house : straight down onto the far house from 20 m, image up = +y (towards the back line), image right = +x.
  hack  : an elevated end camera behind the hack looking down the sheet at the far house.
The replay videos add a chase view of the delivery (Renderer.chase: a free camera following the robot).
CPU rendering (osmesa)."""
from __future__ import annotations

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
from bodies.unitree_g1.body import STAND_Z  # noqa: E402

NSLOT = 2 * C.N_STONES
YELLOW = "0.96 0.80 0.08 1"
RED = "0.85 0.10 0.10 1"
OFF_SHEET = lambda i: [20.0 + i, -20.0, 0.0]            # noqa: E731  (where an unused stone slot waits)

# the robot between throws: standing ready on the ice at the left side of the sheet, beside the near house (2.2 m
# from the hack), facing down the sheet (real curlers wait at the side): 2 m left of the centre line, clear of every delivery
# (|x| < 1 m up to the hog line), below the hack camera's view (it sees the ice from y = 22 m on) and far from the house
# camera's (y = 31 .. 41 m)
ROBOT_LOD = "25k"                                       # the players' level of detail (bodies/unitree_g1 body.toml)
READY_XY, READY_YAW = (-2.0, 2.2), math.pi / 2
READY_Z = STAND_Z - 0.0088                              # m: the pelvis; the feet's contact spheres touch the ice (tests)
READY_JOINTS = {**dict(zip(DV.LEGS, DV.DECL["walk"]["default_angles"])),          # the policy's stance
                "waist_yaw_joint": DV.DECL["rest"]["waist"][1], "waist_roll_joint": 0.0,
                "waist_pitch_joint": DV.DECL["rest"]["waist"][0],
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


def scene_xml(bare: bool = False) -> str:
    """The scene's MJCF. bare: the scene before curling_g1's additions (the robot; the arena's side and end walls,
    which only the replay videos' chase view sees): the players' images are the same with and without (tests)."""
    g = []
    for tag, ty in (("far", C.TEE_Y), ("near", 3.658)):
        for i, (r, rgba) in enumerate(((1.829, "0.15 0.35 0.85 1"), (1.219, "0.97 0.97 0.97 1"),
                                       (0.610, "0.85 0.12 0.12 1"), (0.152, "0.97 0.97 0.97 1"))):
            g.append(f'<geom name="{tag}_ring{i}" type="cylinder" pos="0 {ty} {0.0004 + 0.0004 * i}" size="{r} 0.0004" '
                     f'rgba="{rgba}" contype="0" conaffinity="0"/>')
    top = 0.0025
    for tag, y, w, rgba in (("far_hog", C.HOG_Y, 0.051, "0.8 0.1 0.1 1"), ("near_hog", 10.058, 0.051, "0.8 0.1 0.1 1"),
                            ("far_tee", C.TEE_Y, 0.010, "0.1 0.1 0.1 1"), ("far_back", C.BACK_Y, 0.010, "0.1 0.1 0.1 1"),
                            ("near_tee", 3.658, 0.010, "0.1 0.1 0.1 1"), ("near_back", 1.829, 0.010, "0.1 0.1 0.1 1")):
        g.append(_box(tag, 0, y, C.HALF_W, w, top, rgba))
    g.append(_box("centre", 0, (1.829 + C.BACK_Y + 1.829) / 2, 0.010, (C.BACK_Y + 1.829 - 1.829) / 2, top, "0.1 0.1 0.1 1"))
    for sx in (-1, 1):
        g.append(f'<geom name="board{sx}" type="box" pos="{sx * (C.HALF_W + 0.05)} 20 0.06" size="0.05 24 0.06" '
                 'rgba="0.30 0.22 0.15 1" contype="0" conaffinity="0"/>')
    g.append('<geom name="backboard" type="box" pos="0 44.0 0.06" size="2.475 0.05 0.06" rgba="0.30 0.22 0.15 1" '
             'contype="0" conaffinity="0"/>')
    bodies = []
    for i in range(NSLOT):
        col = YELLOW if i < C.N_STONES else RED
        bodies.append(
            f'<body name="stone{i}" mocap="true" pos="{20 + i} -20 0">'
            f'<geom type="cylinder" pos="0 0 0.055" size="{C.R} 0.052" rgba="0.42 0.42 0.45 1" contype="0" conaffinity="0"/>'
            f'<geom type="cylinder" pos="0 0 0.0035" size="{C.R - 0.02} 0.0035" rgba="0.2 0.2 0.22 1" contype="0" conaffinity="0"/>'
            f'<geom type="cylinder" pos="0 0 0.109" size="0.105 0.003" rgba="{col}" contype="0" conaffinity="0"/>'
            f'<geom type="box" pos="0.02 0 0.13" size="0.075 0.018 0.016" rgba="{col}" contype="0" conaffinity="0"/>'
            '</body>')
    cams = "".join(f'<camera name="{c["name"]}" pos="{" ".join(map(str, c["pos"]))}" xyaxes="{c["_xyaxes"]}" '
                   f'fovy="{c["fovy_deg"]}"/>' for c in CAMERAS)
    xml = f"""<mujoco model="curling_sheet">
  <visual><global offwidth="1280" offheight="1280"/><quality shadowsize="0" numslices="96"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.45 0.45 0.45" specular="0.05 0.05 0.05"/></visual>
  <worldbody>
    <light pos="0 20 30" dir="0 0 -1" directional="true" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 20 -0.02" size="80 120 0.1" rgba="0.18 0.18 0.2 1" contype="0" conaffinity="0"/>
    <geom name="wall" type="box" pos="0 49 4" size="30 0.1 4" rgba="0.24 0.26 0.32 1" contype="0" conaffinity="0"/>
    <geom name="ice" type="box" pos="0 20.5 -0.01" size="{C.HALF_W} 23.5 0.01" rgba="0.90 0.94 0.98 1" contype="0" conaffinity="0"/>
    {''.join(g)}
    {''.join(bodies)}
    {cams}
  </worldbody>
</mujoco>"""
    return xml if bare else _additions(xml)


def _additions(xml: str) -> str:
    """The arena's side walls (8 m from the centre line), end wall (11 m behind the hack) and a dark sky over them,
    outside both cameras' fields of view; the robot for drawing: the library's G1 as the delivery mounts it (no hand;
    G1Body.mount), its pelvis free (render states pose it: READY_QPOS, or a delivery's frame); no motors, no
    self-collision pairs."""
    root = ET.fromstring(xml)
    root.insert(0, ET.Element("compiler", angle="radian", autolimits="true"))   # the template's units
    root.insert(1, ET.Element("default"))
    asset = ET.Element("asset")
    root.insert(2, asset)
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.26 0.28 0.34", rgb2="0.06 0.06 0.08",
                  width="64", height="64")
    wb = root.find("worldbody")
    for name, pos, size in (("wall_left", "-8 19 4", "0.1 30 4"), ("wall_right", "8 19 4", "0.1 30 4"),
                            ("wall_end", "0 -11 4", "8 0.1 4")):
        ET.SubElement(wb, "geom", name=name, type="box", pos=pos, size=size, rgba="0.24 0.26 0.32 1", contype="0",
                      conaffinity="0")
    DV.BODY.mount(root, "", (READY_XY[0], READY_XY[1], 0.0), READY_YAW, hand=None, arm="right", lod=ROBOT_LOD,
                  self_collision=False)
    root.remove(root.find("actuator"))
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


def delivery_states(before, sid: int, frames, hold: int = HOLD_FRAMES) -> list[dict]:
    """The render states of one delivery: the robot and stone `sid` from delivery.Delivery.run's frames, the other
    stones at rest where they were (before: (id, team, x, y, a)); the first frame `hold` times more."""
    rest = [s for s in before if s[0] != sid]
    out = []
    for i, f in enumerate(frames):
        out += [state(rest, f["robot"], (sid, f["stone"]))] * (1 + (hold if i == 0 else 0))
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
        self.items += [("delivery", st, rec) for st in delivery_states(before, sid, dfr, self.hold)]
        t_rel = (rec.get("release") or {}).get("t_release")
        skip = dfr[-1]["t"] - t_rel - 1e-6 if dfr and t_rel is not None else -1.0   # the travel the delivery showed
        self.items += [("travel", state(st), rec) for t, st in frames if t >= skip]

    def take(self) -> list:
        out, self.items = self.items, []
        return out


CHASE = {"width": 768, "height": 432, "ahead_m": 0.2, "lookat_z": 0.3, "distance_m": 2.8, "azimuth_deg": 205.0,
         "elevation_deg": -13.0}                        # the replay videos' chase view (Renderer.chase): in front of
                                                        # the robot, right of it, looking back at it and the stone


class Renderer:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(scene_xml())
        self.d = mujoco.MjData(self.m)
        self.r = {c["name"]: mujoco.Renderer(self.m, c["height_px"], c["width_px"]) for c in CAMERAS}
        self._small = {}
        self._chase = None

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

    def chase(self) -> np.ndarray:
        """The chase view of a delivery (replay videos only): a free camera in front of the robot and right of it,
        following its pelvis (the stone in its hand, the handle turn, the release, the hand lift)."""
        if self._chase is None:
            self._chase = (mujoco.Renderer(self.m, CHASE["height"], CHASE["width"]), mujoco.MjvCamera())
        r, cam = self._chase
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [self.d.qpos[0], self.d.qpos[1] + CHASE["ahead_m"], CHASE["lookat_z"]]
        cam.distance, cam.azimuth, cam.elevation = CHASE["distance_m"], CHASE["azimuth_deg"], CHASE["elevation_deg"]
        r.update_scene(self.d, camera=cam)
        return r.render()

    def png(self, cam: str) -> bytes:
        b = io.BytesIO()
        Image.fromarray(self.image(cam)).save(b, format="PNG", optimize=True)
        return b.getvalue()

    def video_frame(self, banner: str, chase: bool = False) -> np.ndarray:
        """The replay videos' frame: the hack camera (chase: the chase view of the delivery) and the house camera."""
        main = Image.fromarray(self.chase()) if chase else \
            Image.fromarray(self.image("hack")).resize((768, 432), Image.BILINEAR)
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
        for r in list(self.r.values()) + ([self._chase[0]] if self._chase else []):
            r.close()


def write_throw(w, rd: Renderer, items, banner, fps: int) -> None:
    """Append one throw's frames (Recorder.take()'s delivery and travel items) to the video writer `w`: the delivery
    in the chase view, the travel in the hack view, the final position held half a second."""
    last = None
    for kind, st, _info in items:
        rd.set_state(st)
        w.append_data(rd.video_frame(banner, chase=kind == "delivery"))
        last = kind
    if last is not None:
        for _ in range(fps // 2):
            w.append_data(rd.video_frame(banner, chase=last == "delivery"))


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
