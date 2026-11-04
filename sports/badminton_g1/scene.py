"""What the cameras see (drawing only: the physics is world.py's, one model per robot): the hall in robot A's frame
(the court's lines at court.SCALE, the net and its posts), both robots (A's G1 as its own world has it; B's turned
180 degrees about z), the shuttle drawn enlarged (an orange cork, evenly lit, 12 cm, with a thin white skirt behind
it). A seat's images are its robot's two head cameras (the G1's head stereo pair). Spectators: a broadcast camera.

    Eyes(court).frame(snap, side)  ->  ([left image, right image], [(pos, R) of each camera]) of one snapshot
    snap = {k, qpos: [A's qpos, B's qpos (B's own frame)], sh: shuttle position (A's frame), shv, live}
"""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import court as C
import robot as RB

TILE = (480, 360)
CAMS = ("head_left", "head_right")
PRE = ("r0_", "r1_")
LINE = 0.02                                       # m: the lines' width (BWF 40 mm, scaled)
ACCENT = ((0.15, 0.35, 0.8, 1), (0.8, 0.2, 0.15, 1))


def _box(wb, name, pos, size, rgba, **kw):
    ET.SubElement(wb, "geom", name=name, type="box", pos=" ".join(f"{x:.4f}" for x in pos),
                  size=" ".join(f"{x:.4f}" for x in size), rgba=" ".join(str(x) for x in rgba), contype="0",
                  conaffinity="0", **kw)


def scene_xml(court: C.Court = C.COURT, robots: int = 2) -> str:
    root = ET.fromstring("""<mujoco model="badminton_g1_view">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="TIMESTEP"/>
  <visual><global offwidth="1280" offheight="720"/><map znear="0.02" zfar="80"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".32 .33 .36" rgb2=".12 .12 .14" width="10" height="10"/>
    <material name="cork" rgba="1.0 0.45 0.05 1" emission="0.6" specular="0"/>
  </asset>
  <worldbody>
    <light pos="0 -3 6" dir="0 0.3 -1" diffuse="0.6 0.6 0.6" castshadow="false"/>
    <light pos="0 3 6" dir="0 -0.3 -1" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <light pos="-4 0 5" dir="0.6 0 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <geom name="hall_floor" type="plane" size="12 12 0.1" rgba="0.36 0.38 0.42 1" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>""".replace("TIMESTEP", repr(RB.PHYSICS_DT)))   # a view model (never stepped): the robots' step
    wb = root.find("worldbody")
    X, Y, S, P = court.X, court.Y, court.SHORT, court.POST_X
    green, white = (0.13, 0.42, 0.30, 1), (0.95, 0.95, 0.95, 1)
    _box(wb, "court", (0, 0, 0.0005), (P + 0.15, Y + 0.15, 0.0005), green)
    z = 0.0012
    for sx in (-1, 1):
        _box(wb, f"side_{sx}", (sx * X, 0, z), (LINE / 2, Y, 0.0004), white)
        _box(wb, f"dside_{sx}", (sx * P, 0, z), (LINE / 2, Y, 0.0004), white)
        _box(wb, f"base_line_{sx}", (0, sx * Y, z), (P, LINE / 2, 0.0004), white)
        _box(wb, f"short_service_{sx}", (0, sx * S, z), (P, LINE / 2, 0.0004), white)
        _box(wb, f"centre_line_{sx}", (0, sx * (S + Y) / 2, z), (LINE / 2, (Y - S) / 2, 0.0004), white)
        ET.SubElement(wb, "geom", name=f"post_{sx}", type="cylinder", pos=f"{sx * P:.4f} 0 {C.NET_TOP / 2:.4f}",
                      size=f"0.02 {C.NET_TOP / 2:.4f}", rgba="0.2 0.2 0.22 1", contype="0", conaffinity="0")
    _box(wb, "net", (0, 0, C.NET_TOP - 0.38), (P, 0.004, 0.38), (0.05, 0.05, 0.05, 0.35))
    _box(wb, "net_tape", (0, 0, C.NET_TOP - 0.019), (P, 0.006, 0.019), white)
    for i in range(robots):
        RB.B.mount(root, PRE[i], (0.0, 0.0, 0.0), 0.0, hand=RB.HAND, arm="right", accent=ACCENT[i],
                   head_pitch=RB.HEAD_PITCH, lod="25k", self_collision=False)
        racket_adapter(root, PRE[i])
    sh =ET.SubElement(wb, "body", name="shuttle", mocap="true", pos="0 0 -5")
    ET.SubElement(sh, "geom", name="shuttle_cork", type="sphere", size="0.06", material="cork", contype="0",
                  conaffinity="0")
    ET.SubElement(sh, "geom", name="shuttle_skirt", type="ellipsoid", size="0.035 0.035 0.10", pos="0 0 -0.16",
                  rgba="1 1 0.92 1", contype="0", conaffinity="0")
    ET.SubElement(wb, "camera", name="broadcast", pos=f"{-(P + 3.2):.3f} {-0.6:.3f} 2.8", mode="targetbody",
                  target="court_target", fovy="50")
    ET.SubElement(wb, "body", name="court_target", pos="0 0 1.0")
    if RB.CAM_FOVY != 58.0:                            # a diagnostic field of view (robot.CAM_FOVY)
        for cam in root.iter("camera"):
            if cam.get("name", "").endswith(CAMS):
                cam.set("fovy", f"{RB.CAM_FOVY:g}")
    return ET.tostring(root, encoding="unicode")


ADAPTER_RGBA = "0.5 0.52 0.56 1"                   # anodised aluminium, darker than the shell
# the racket adapter at the right wrist, in the right_wrist_yaw_link's frame (x along the forearm; the link's end face
# at x = 0.0415, where the rubber hand is bolted on; the racket's grip axis at y = -0.003, z = 0, its butt at x = 0.06):
# a flange on the end face and a clamp sleeve around the grip's butt. (name, fromto, radius)
ADAPTER = (("flange", (0.0405, -0.003, 0.0, 0.0505, -0.003, 0.0), 0.026),
           ("clamp", (0.0505, -0.003, 0.0, 0.098, -0.003, 0.0), 0.0175))


def racket_adapter(root: ET.Element, pre: str) -> None:
    """The racket hand drawn as a real G1 would carry a racket (G1HAND, Chi 11-04): the right rubber hand taken off
    (the racket's grip ran through it) and the racket held on the wrist by an adapter (a flange on the wrist's end face
    and a clamp around the grip's butt). Drawing only: the rubber hand is a visual mesh (no collision, density 0; its
    mass stays in the wrist_yaw_link's inertial, now the adapter's) and the adapter geoms have no mass and no contacts,
    so the robot's model in world.py, its twin and the play are unchanged."""
    mesh = pre + "g1_right_rubber_hand"
    wrist = next(b for b in root.iter("body") if b.get("name") == pre + "right_wrist_yaw_link")
    for g in [g for g in wrist.findall("geom") if g.get("mesh") == mesh]:
        wrist.remove(g)
    asset = root.find("asset")
    for m in [m for m in asset.findall("mesh") if m.get("name") == mesh]:
        asset.remove(m)
    for name, ft, r in ADAPTER:
        ET.SubElement(wrist, "geom", name=f"{pre}racket_adapter_{name}", type="cylinder",
                      fromto=" ".join(f"{x:g}" for x in ft), size=f"{r:g}", rgba=ADAPTER_RGBA, group="2",
                      contype="0", conaffinity="0", density="0")


def quat_z(a):
    return np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


def turned(qpos):
    """A robot's qpos from its own frame into the other robot's (180 degrees about z): the free joint moved."""
    q = np.array(qpos, float)
    q[0], q[1] = -q[0], -q[1]
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, quat_z(math.pi), q[3:7])
    q[3:7] = out
    return q


def shuttle_quat(v):
    v = np.asarray(v, float)
    if np.linalg.norm(v) < 1e-6:
        v = np.array([0.0, 0.0, -1.0])
    z = v / np.linalg.norm(v)
    a = np.cross([0.0, 0.0, 1.0], z)
    s, c = np.linalg.norm(a), z[2]
    if s < 1e-9:
        return np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0.0, 1, 0, 0])
    ang = math.atan2(s, c)
    return np.r_[math.cos(ang / 2), math.sin(ang / 2) * a / s]


_MODEL = {}


def model(court: C.Court = C.COURT, robots: int = 2, lod: dict | None = None):
    """The view model; lod (sport.toml [observation.camera_lod], the players' cameras only): meshes (a directory of
    this sport's: visual mesh files replacing the scene's meshes of the same file name), plane_grid ({plane geom:
    render grid spacing in m}) and msaa (offscreen multisampling; 0 = off). Drawing only: the kinematics are the same."""
    lod = dict(lod or {})
    key = (court.scale, robots, repr(sorted(lod.items())))
    if key not in _MODEL:
        if not lod:
            _MODEL[key] = mujoco.MjModel.from_xml_string(scene_xml(court, robots=robots))
        else:
            spec = mujoco.MjSpec.from_string(scene_xml(court, robots=robots))
            if lod.get("meshes"):
                d = Path(__file__).resolve().parent / str(lod["meshes"])
                files = {f.name: f for f in d.iterdir() if f.suffix.lower() in (".stl", ".obj")}
                n = 0
                for me in spec.meshes:
                    f = files.get(Path(me.file).name)
                    if f is not None:
                        me.file = str(f)
                        n += 1
                if not n:
                    raise ValueError(f"camera_lod: no file in {d} names a mesh of the view scene")
            for name, spacing in (lod.get("plane_grid") or {}).items():
                g = spec.geom(str(name))
                if g is None or g.type != mujoco.mjtGeom.mjGEOM_PLANE:
                    raise ValueError(f"plane_grid: no plane geom named {name!r} in the view scene")
                g.size = [g.size[0], g.size[1], float(spacing)]
            if lod.get("msaa") is not None:
                spec.visual.quality.offsamples = int(lod["msaa"])
            _MODEL[key] = spec.compile()
    return _MODEL[key]


class Eyes:
    """Draws snapshots: a seat's head cameras, or the broadcast camera."""

    def __init__(self, court: C.Court = C.COURT, size=TILE, robots: int = 2, lod: dict | None = None):
        self.m = model(court, robots, lod)
        self.d = mujoco.MjData(self.m)
        self.size = size
        self.r = mujoco.Renderer(self.m, height=size[1], width=size[0])
        self.cam = [[self.m.camera(f"{p}{c}").id for c in CAMS] for p in PRE[:robots]]
        self.sh = self.m.body_mocapid[self.m.body("shuttle").id]
        n = (self.m.nq) // robots
        self.nq1 = n
        self.robots = robots

    def set(self, snap):
        d = self.d
        qa, qb = snap["qpos"]
        d.qpos[:self.nq1] = qa
        if self.robots == 2:                          # (one robot: the other side's is off the field)
            d.qpos[self.nq1:] = turned(qb)
        live = snap.get("live", True)
        d.mocap_pos[self.sh] = snap["sh"] if live else (0.0, 0.0, -5.0)
        d.mocap_quat[self.sh] = shuttle_quat(snap.get("shv", (0, 0, -1)))
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_camlight(self.m, d)

    def tile(self, snap, side: int, i: int):
        """Head camera i (CAMS order) of SIDE's robot in one snapshot (the image only)."""
        self.set(snap)
        self.r.update_scene(self.d, camera=self.cam[side][i])
        return self.r.render().copy()

    def frame(self, snap, side: int):
        """([left, right] images, [(pos, R)] of the cameras in the SIDE's own frame) of one snapshot."""
        self.set(snap)
        imgs, poses = [], []
        for cid in self.cam[side]:
            self.r.update_scene(self.d, camera=cid)
            imgs.append(self.r.render().copy())
            pos, R = self.d.cam_xpos[cid].copy(), self.d.cam_xmat[cid].reshape(3, 3).copy()
            if side == 1:
                Rz = np.diag([-1.0, -1.0, 1.0])
                pos, R = Rz @ pos, Rz @ R
            poses.append((pos, R))
        return imgs, poses

    def broadcast(self, snap):
        self.set(snap)
        self.r.update_scene(self.d, camera="broadcast")
        return self.r.render().copy()


def camera_poses(qpos_own, court: C.Court = C.COURT):
    """The two head cameras' poses of a robot from its own qpos, in its own frame: [{pos, forward, up}]."""
    if "pose" not in _MODEL:
        m = mujoco.MjModel.from_xml_string(scene_xml(court, robots=1))
        _MODEL["pose"] = (m, mujoco.MjData(m), [m.camera(f"{PRE[0]}{c}").id for c in CAMS])
    m, d, ids = _MODEL["pose"]
    d.qpos[:] = qpos_own
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    out = []
    for c in ids:
        R = d.cam_xmat[c].reshape(3, 3)
        out.append({"pos": [round(float(x), 5) for x in d.cam_xpos[c]],
                    "forward": [round(float(x), 6) for x in -R[:, 2]], "up": [round(float(x), 6) for x in R[:, 1]]})
    return out
