"""The players' camera (billiards_g1-7): the G1's head camera `head_left` as the real G1's (its RealSense D435i colour
stream: 69.4 x 42.5 degrees, fixed in torso_link where Unitree's g1 URDF has it, d435_joint, tilted 47.6 degrees
down; MOUNT), drawn by MuJoCo at SIZE.

The scene is the stroke stage's own world (stage.world_xml: the robot, the cue, the bridge, the balls) dressed as a
light arena: the table of the match drawn as a tournament table (cloth, cushions with their pocket jaws, walnut rails
with sights, pockets, apron, legs), a carpet floor, a light canopy over the table, a dark hall around it (dark walls,
black fog). Colours and materials come from the spectator arena (docs/screening/billiards_g1/presentation/hall.py),
without its stands, people and broadcast gear. Visual only: it is a model of its own, compiled once per bridge; the
stroke stage's model is never touched, so no stroke changes (tests/test_headcam.py checks a stroke bit for bit).

The robot is posed kinematically (pose()): in its carry posture (stage.carry, as the stroke stage settles it) with
its pelvis at (x, y) facing yaw, or with the 29 joint angles q, its feet kept where the carry posture has them (the
pelvis follows: a least-squares fit of both feet). The balls are drawn where they lie, each with a fixed orientation
(its number up, a stripe's band around a horizontal axis).

look(balls, stance, bridge, q) returns the image and its camera as a player gets them (camera(): the camera alone;
HOME: where a robot stands before its first stroke): pinhole, OpenCV axes (x right, y down, z forward),
p_cam = R_world_to_camera @ (p_world - position_world), u = fx x / z + cx, v = fy y / z + cy (u, v in pixels from the
image's top-left corner: pixel (i, j) covers u in [i, i + 1), v in [j, j + 1)); the world frame is the robot's (/spec
robot.frame: the floor at z = 0, the cloth at z = stage.CLOTH_Z, ball centres at z = stage.BALL_Z).
"""
from __future__ import annotations

import functools
import io
import math
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

import stage as ST

SIZE = (1280, 720)                        # the image (width, height): one of the D435i's colour modes
CAMERA = "head_left"
FOVY_DEG = 42.5                           # its vertical field of view (checked; 69.4 degrees across at 16:9)
MOUNT = ((0.0576235, 0.01753, 0.41987), 0.8308)   # its place in torso_link (m) and its tilt down (rad): the real G1's
STAND_OFF = 0.55                          # m: HOME (and the peers' looks) this far out from the cushion noses
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
W, L, Z, TOP, RW = ST.W, ST.L, ST.CLOTH_Z, ST.RAIL_TOP, ST.RAIL_W
VIS = "_vis:"
CLASS = "ro_head"
CUSHION = 0.0508                          # pooltool's cushion: nose line to the rail's wood
CORNER = (-0.029486352775479, 0.062)      # pooltool's default table: corner pocket centre (offset, radius)
SIDE = (-0.0685, 0.0645)                  # side pocket centre (offset, radius)
JAW_CORNER = (0.0910017, 0.0222497)       # the cushion's nose starts this far from the corner; its back this far
JAW_SIDE = (0.0753, 0.0620)               # ... ends this far before the side pocket's centre line; its back this far
BALL_COLOURS = {"1": (250, 196, 18), "2": (22, 52, 168), "3": (212, 28, 28), "4": (88, 32, 134), "5": (246, 112, 22),
                "6": (14, 112, 58), "7": (122, 26, 30), "8": (16, 16, 18)}
IVORY = (246, 242, 230)
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")


def facing_centre(x: float, y: float) -> float:
    """The yaw (degrees, counter-clockwise from +x) from (x, y) towards the table's centre."""
    return math.degrees(math.atan2(L / 2 - y, W / 2 - x)) % 360.0


HOME = (W / 2, -STAND_OFF, 90.0)          # where a robot stands before its first stroke: the middle of the head end


# ------------------------------------------------------------------------------------------------ textures
def _font(size: int):
    from PIL import ImageFont
    for f in FONTS:
        if Path(f).is_file():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size=size)


def _png(a) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, "PNG")
    return b.getvalue()


def _smooth(rng, h, w, cells) -> np.ndarray:
    """Smooth noise in [0, 1] (a random grid of cells x cells resized bicubically)."""
    from PIL import Image
    g = (rng.random((cells, cells)) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(g).resize((w, h), Image.BICUBIC), float) / 255.0


def tex_cloth() -> np.ndarray:
    rng = np.random.default_rng(11)
    n = 512
    i, j = np.mgrid[0:n, 0:n]
    twill = 0.025 * np.sin(2 * math.pi * (i + j) / 4.0)              # the worsted weave's fine diagonal
    val = 1.0 + twill + rng.normal(0.0, 0.035, (n, n)) + 0.05 * (_smooth(rng, n, n, 8) - 0.5)
    return np.array([20, 92, 162], float)[None, None, :] * val[..., None]   # tournament blue


def tex_wood(base=(78, 36, 18), seed=3) -> np.ndarray:
    """Walnut with its grain along the image's width (u)."""
    rng = np.random.default_rng(seed)
    h = w = 512
    v = np.linspace(0.0, 1.0, h)[:, None]
    u = np.linspace(0.0, 1.0, w)[None, :]
    warp = _smooth(rng, h, w, 6) * 2.0 + 0.4 * _smooth(rng, h, w, 24)
    grain = np.sin(2 * math.pi * (v * 14.0 + warp + 0.15 * np.sin(2 * math.pi * u * 1.7)))
    streak = np.repeat(rng.normal(0.0, 1.0, (h, 1)), w, axis=1)
    val = 1.0 + 0.16 * grain ** 3 + 0.05 * streak + 0.08 * (_smooth(rng, h, w, 5) - 0.5)
    return np.asarray(base, float)[None, None, :] * val[..., None]


def tex_carpet() -> np.ndarray:
    rng = np.random.default_rng(13)
    n = 512
    val = 1.0 + rng.normal(0.0, 0.07, (n, n)) + 0.08 * (_smooth(rng, n, n, 10) - 0.5)
    return np.array([30, 36, 52], float)[None, None, :] * val[..., None]


def _cube_dirs(n: int) -> np.ndarray:
    """The unit direction of every texel of a cube map's six faces (MuJoCo: right +x, left -x, up +y, down -y, front
    +z, back -z; OpenGL's face orientation), shape (6, n, n, 3)."""
    t = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    tc, sc = np.meshgrid(t, t, indexing="ij")                             # rows: t, columns: s
    one = np.ones_like(sc)
    faces = [(one, -tc, -sc), (-one, -tc, sc), (sc, one, tc), (sc, -one, -tc), (sc, -tc, one), (-sc, -tc, -one)]
    d = np.stack([np.stack(f, axis=-1) for f in faces])
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


@functools.lru_cache(maxsize=None)
def _digit(text: str, s: int) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.new("L", (s, s), 0)
    size = int(s * (0.66 if len(text) == 1 else 0.54))
    ImageDraw.Draw(im).text((s / 2, s / 2 + s * 0.02), text, font=_font(size), fill=255, anchor="mm")
    return np.asarray(im, float) / 255.0


def tex_ball(b: str, n: int = 128) -> list:
    """The six faces of ball b's cube map: the colour (all of a solid, a band of a stripe around the texture's z axis),
    the number in a white circle on two opposite sides (+-y)."""
    d = _cube_dirs(n)
    px = 2.0 / n
    smooth = lambda x: np.clip(x / px + 0.5, 0.0, 1.0)                    # an antialiased edge
    ivory = np.array(IVORY, float)
    if b == "cue":
        return [np.broadcast_to(ivory, (n, n, 3)).copy() for _ in range(6)]
    k = int(b)
    col = np.array(BALL_COLOURS[str(k if k <= 8 else k - 8)], float)
    if k <= 8:
        img = np.broadcast_to(col, d.shape).copy()
    else:
        band = smooth(0.46 - np.abs(d[..., 2]))[..., None]
        img = band * col + (1.0 - band) * ivory
    ta = math.tan(math.radians(25.0))
    digit = _digit(b, 96)
    for c in (np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])):
        right = np.cross([0.0, 0.0, 1.0], c)
        dc = d @ c
        ok = dc > 0.5
        p = d / np.where(ok, dc, 1.0)[..., None]
        u, v = (p @ right) / ta, p[..., 2] / ta
        r = np.sqrt(u * u + v * v)
        disc = (smooth((1.0 - r) * ta) * ok)[..., None]
        s = digit.shape[0]
        ci = np.clip(((u + 1) / 2 * (s - 1)).round().astype(int), 0, s - 1)
        ri = np.clip(((1 - v) / 2 * (s - 1)).round().astype(int), 0, s - 1)
        ink = (digit[ri, ci] * ok * (r < 1.0))[..., None]
        white = np.where(ink > 0, (1 - ink) * ivory + ink * np.array([20.0, 20.0, 22.0]), ivory)
        img = disc * white + (1.0 - disc) * img
    return [img[f] for f in range(6)]


BALLS = ["cue"] + [str(i) for i in range(1, 16)]
TEXTURES = {"head_cloth": tex_cloth, "head_wood": tex_wood, "head_carpet": tex_carpet}


@functools.lru_cache(maxsize=None)
def textures() -> dict:
    """{asset file: PNG bytes} of every texture of the scene (drawn once per process)."""
    out = {f"{name}.png": _png(f()) for name, f in TEXTURES.items()}
    for b in BALLS:
        for f, a in zip("RLUDFB", tex_ball(b)):
            out[f"head_ball_{b}_{f}.png"] = _png(a)
    return out


def ball_quat(b: str) -> np.ndarray:
    """A ball's fixed orientation: its number (the texture's +y) up, a stripe's band around a horizontal axis (the
    texture's z) turned by 37 degrees per number."""
    yaw = math.radians(37.0 * (0 if b == "cue" else int(b)))
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[-s, 0.0, c], [c, 0.0, s], [0.0, 1.0, 0.0]])           # columns: the texture's x, y, z in the world
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


# ------------------------------------------------------------------------------------------------ the scene
def _f(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.asarray(v, float).reshape(-1))


def _quat_z(yaw: float) -> str:
    return _f((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))


class _Dress:
    """Collects the added assets and visual geoms (geom(): in the world body)."""

    def __init__(self, root: ET.Element):
        self.asset, self.world, self.n = root.find("asset"), root.find("worldbody"), 0

    def material(self, name, **kw):
        ET.SubElement(self.asset, "material", {"name": name, **{k: str(v) for k, v in kw.items()}})

    def mesh(self, name, verts):
        ET.SubElement(self.asset, "mesh", {"name": name, "vertex": _f(verts)})

    def geom(self, part, **kw):
        self.n += 1
        attrs = {"name": f"{VIS}head:{part}:{self.n}", "class": CLASS}
        attrs.update({k: (v if isinstance(v, str) else _f(v)) for k, v in kw.items()})
        ET.SubElement(self.world, "geom", attrs)

    def box(self, part, a, b, material):
        """An axis-aligned box between corners a and b (its long side along local x: the grain of a wood texture)."""
        lo, hi = np.minimum(a, b).astype(float), np.maximum(a, b).astype(float)
        c, h = (lo + hi) / 2, (hi - lo) / 2
        if h[1] > h[0]:
            self.geom(part, type="box", pos=c, size=(h[1], h[0], h[2]), quat=_quat_z(math.pi / 2), material=material)
        else:
            self.geom(part, type="box", pos=c, size=h, material=material)

    def light(self, **kw):
        ET.SubElement(self.world, "light", {k: (v if isinstance(v, str) else _f(v)) for k, v in kw.items()})


def _cushion_verts(nose0, along, out, t0, t1, z):
    """A cushion between two pockets: its cross-section (nose rounded under, flat top) swept from t0 to t1 along the
    rail; each end cut by its pocket's jaw (t0, t1: functions of the distance s from the nose line)."""
    prof = [(0.0, 0.0366), (0.012, 0.0), (CUSHION, 0.0), (CUSHION, 0.0395), (0.016, 0.0395)]
    v = []
    for s, hgt in prof:
        for t in (t0(s), t1(s)):
            v.append(np.asarray(nose0) + t * np.asarray(along) + s * np.asarray(out) + np.array([0.0, 0.0, z + hgt]))
    return np.array(v)


def _table(D: _Dress):
    """The tournament table over the playing surface (hall.py's): the cloth bed, cushions, walnut rails with sights,
    pockets, a black apron and block legs."""
    p = lambda x, y, z=0.0: np.array([x, y, z])
    D.geom("cloth", type="box", pos=p(W / 2, L / 2, Z - 0.02), size=(W / 2 + CUSHION, L / 2 + CUSHION, 0.02),
           material="head_cloth")
    D.box("frame", p(-RW + 0.03, -RW + 0.03, 0.60), p(W + RW - 0.03, L + RW - 0.03, Z - 0.04), "head_lacquer")
    jc0, jc1 = JAW_CORNER
    js0, js1 = JAW_SIDE
    corner = (lambda s: jc0 - (jc0 - jc1) * s / CUSHION)
    for side, (nose0, along, out) in {"l": (p(0, 0), (0, 1, 0), (-1, 0, 0)),
                                      "r": (p(W, 0), (0, 1, 0), (1, 0, 0))}.items():
        segs = ((corner, lambda s: L / 2 - js0 + (js0 - js1) * s / CUSHION),
                (lambda s: L / 2 + js0 - (js0 - js1) * s / CUSHION, lambda s: L - jc0 + (jc0 - jc1) * s / CUSHION))
        for k, (a, b) in enumerate(segs):
            D.mesh(f"head_cush_{side}{k}", _cushion_verts(nose0, along, out, a, b, Z))
            D.geom("cushion", type="mesh", mesh=f"head_cush_{side}{k}", material="head_cushion")
    for side, (nose0, out) in {"b": (p(0, 0), (0, -1, 0)), "t": (p(0, L), (0, 1, 0))}.items():
        D.mesh(f"head_cush_{side}", _cushion_verts(nose0, (1, 0, 0), out, corner,
                                                   lambda s: W - jc0 + (jc0 - jc1) * s / CUSHION, Z))
        D.geom("cushion", type="mesh", mesh=f"head_cush_{side}", material="head_cushion")
    rz0, e = TOP - 0.06, 0.012
    D.box("rail", p(-RW + e, -RW + e, rz0), p(-CUSHION, L + RW - e, TOP), "head_wood")
    D.box("rail", p(W + CUSHION, -RW + e, rz0), p(W + RW - e, L + RW - e, TOP), "head_wood")
    D.box("rail", p(-CUSHION, -RW + e, rz0), p(W + CUSHION, -CUSHION, TOP), "head_wood")
    D.box("rail", p(-CUSHION, L + CUSHION, rz0), p(W + CUSHION, L + RW - e, TOP), "head_wood")
    for a, b in ((p(-RW + e, -RW + e, TOP - e), p(-RW + e, L + RW - e, TOP - e)),
                 (p(W + RW - e, -RW + e, TOP - e), p(W + RW - e, L + RW - e, TOP - e)),
                 (p(-RW + e, -RW + e, TOP - e), p(W + RW - e, -RW + e, TOP - e)),
                 (p(-RW + e, L + RW - e, TOP - e), p(W + RW - e, L + RW - e, TOP - e))):
        D.geom("rail_edge", type="capsule", fromto=np.concatenate([a, b]), size=(e,), material="head_wood")
    mid = (CUSHION + RW) / 2
    for k in (1, 2, 3, 5, 6, 7):
        for x in (-mid, W + mid):
            D.geom("sight", type="mesh", mesh="head_diamond", pos=p(x, k * L / 8, TOP), quat=_quat_z(math.pi / 2),
                   material="head_pearl")
    for k in (1, 2, 3):
        for y in (-mid, L + mid):
            D.geom("sight", type="mesh", mesh="head_diamond", pos=p(k * W / 4, y, TOP), material="head_pearl")
    c, rc = CORNER
    s, rs = SIDE
    for (x, y), r in (((c, c), rc), ((W - c, c), rc), ((c, L - c), rc), ((W - c, L - c), rc),
                      ((s, L / 2), rs), ((W - s, L / 2), rs)):
        D.geom("pocket", type="cylinder", pos=p(x, y, (Z - 0.03 + TOP + 0.0006) / 2),
               size=(r, (TOP + 0.0006 - Z + 0.03) / 2), material="head_pocket")
        D.geom("pocket_rim", type="cylinder", pos=p(x, y, TOP - 0.0003), size=(r + 0.008, 0.0007), material="head_rim")
    az0, az1, inset, th = 0.57, rz0, 0.02, 0.03
    o = RW - inset
    for (a, b) in (((-o, 0.07), (-o + th, L / 2 - 0.09)), ((-o, L / 2 + 0.09), (-o + th, L - 0.07)),
                   ((W + o - th, 0.07), (W + o, L / 2 - 0.09)), ((W + o - th, L / 2 + 0.09), (W + o, L - 0.07)),
                   ((0.07, -o), (W - 0.07, -o + th)), ((0.07, L + o - th), (W - 0.07, L + o))):
        D.box("apron", p(a[0], a[1], az0), p(b[0], b[1], az1), "head_lacquer")
    for x, y in ((-0.045, 0.24), (W + 0.045, 0.24), (-0.045, L - 0.24), (W + 0.045, L - 0.24)):
        D.box("leg", p(x - 0.07, y - 0.07, 0.03), p(x + 0.07, y + 0.07, az1), "head_lacquer")


def _hall(D: _Dress):
    """The light canopy over the table (its frame and eight LED panels) and the dark hall: four dark walls."""
    zb, hx, hy, cx, cy = TOP + 1.0, 0.78, 1.36, W / 2, L / 2
    D.geom("canopy", type="box", pos=(cx, cy, zb + 0.07), size=(hx, hy, 0.07), material="head_dark")
    for i in (-1, 1):
        for j in (-3, -1, 1, 3):
            D.geom("led", type="box", pos=(cx + i * 0.37, cy + j * 0.32, zb - 0.002), size=(0.33, 0.29, 0.004),
                   material="head_led")
    for (x0, y0, x1, y1) in ((cx - 4.2, cy - 4.8, cx + 4.2, cy - 4.7), (cx - 4.2, cy + 4.7, cx + 4.2, cy + 4.8),
                             (cx - 4.3, cy - 4.8, cx - 4.2, cy + 4.8), (cx + 4.2, cy - 4.8, cx + 4.3, cy + 4.8)):
        D.box("wall", (x0, y0, 0.0), (x1, y1, 3.5), "head_dark")


MATERIALS = {   # hall.py's
    "head_cloth": dict(texture="head_cloth", texuniform="true", texrepeat="5 5", specular="0.06", shininess="0.1"),
    "head_cushion": dict(texture="head_cloth", texuniform="true", texrepeat="5 5", rgba="0.9 0.9 0.9 1",
                         specular="0.08", shininess="0.15"),
    "head_wood": dict(texture="head_wood", texuniform="true", texrepeat="1.2 1.2", specular="0.75", shininess="0.92"),
    "head_lacquer": dict(rgba="0.025 0.025 0.03 1", specular="0.9", shininess="0.95"),
    "head_pocket": dict(rgba="0.008 0.008 0.008 1", specular="0", shininess="0"),
    "head_rim": dict(rgba="0.03 0.03 0.032 1", specular="0.3", shininess="0.4"),
    "head_pearl": dict(rgba="0.96 0.94 0.88 1", specular="0.9", shininess="0.95"),
    "head_dark": dict(rgba="0.03 0.03 0.035 1", specular="0.4", shininess="0.6"),
    "head_led": dict(rgba="0.96 0.97 1 1", emission="1"),
}
RESTYLE = {     # the stroke stage's own materials: new appearance (the same names: its geoms keep pointing to them)
    "floor": dict(texture="head_carpet", texuniform="true", texrepeat="3 3", specular="0.02", shininess="0.1"),
}
HIDE = ("table_bed", "rail_l", "rail_r", "rail_b", "rail_t")      # under the dressed table (group 3: not drawn)


def mount_d435i(root: ET.Element) -> None:
    """The head camera moved to MOUNT with the D435i's field of view (its body is massless: nothing else changes)."""
    b = next(b for b in root.iter("body") if b.get("name") == "head_cam")
    (x, y, z), pitch = MOUNT
    b.set("pos", f"{x!r} {y!r} {z!r}")
    b.set("quat", f"{math.cos(pitch / 2)!r} 0 {math.sin(pitch / 2)!r} 0")
    c = next(c for c in b.iter("camera") if c.get("name") == CAMERA)
    c.set("pos", "0 0 0")
    c.set("fovy", repr(FOVY_DEG))


def scene_xml(bridge: str) -> tuple[str, dict]:
    """The head camera's scene for one bridge: (xml, assets) for mujoco.MjModel.from_xml_string. The stroke stage's
    world (stage.world_xml) with appearance only added: the same bodies, joints and cameras (the head camera mounted
    as the real G1's)."""
    root = ET.fromstring(ST.world_xml(bridge))
    mount_d435i(root)
    geoms = {g.get("name"): g for g in root.iter("geom") if g.get("name")}
    for n in HIDE:
        geoms[n].set("group", "3")
    for n, g in geoms.items():
        if n.startswith("ball_"):
            g.attrib.pop("rgba", None)
            g.set("material", f"head_{n}")
    asset = root.find("asset")
    for mat in asset.findall("material"):
        if mat.get("name") in RESTYLE:
            for k in ("rgba", "texture", "texrepeat", "texuniform", "specular", "shininess"):
                mat.attrib.pop(k, None)
            mat.attrib.update(RESTYLE[mat.get("name")])
    for tex in asset.findall("texture"):
        if tex.get("name") == "floor":
            asset.remove(tex)
    default = root.find("default")
    if default is None:
        default = ET.Element("default")
        root.insert(0, default)
    cls = ET.SubElement(default, "default", {"class": CLASS})
    ET.SubElement(cls, "geom", {"contype": "0", "conaffinity": "0", "group": "1", "density": "0", "mass": "0"})
    D = _Dress(root)
    for name in TEXTURES:
        ET.SubElement(asset, "texture", {"name": name, "type": "2d", "file": f"{name}.png"})
    for name, kw in MATERIALS.items():
        D.material(name, **kw)
    for b in BALLS:
        files = {f"file{side}": f"head_ball_{b}_{f}.png"
                 for side, f in zip(("right", "left", "up", "down", "front", "back"), "RLUDFB")}
        ET.SubElement(asset, "texture", {"name": f"head_ball_{b}", "type": "cube", **files})
        D.material(f"head_ball_{b}", texture=f"head_ball_{b}", specular="0.9", shininess="0.97")
    D.mesh("head_diamond", [(x, y, z) for x, y in ((0.011, 0), (-0.011, 0), (0, 0.0055), (0, -0.0055))
                            for z in (-0.0004, 0.0008)])
    for lt in root.find("worldbody").findall("light"):
        root.find("worldbody").remove(lt)
    vis = root.find("visual")
    vis.find("global").attrib.update(offwidth=str(SIZE[0]), offheight=str(SIZE[1]))
    vis.find("headlight").attrib.update(ambient="0.1 0.1 0.1", diffuse="0.18 0.18 0.18", specular="0.03 0.03 0.03")
    vis.find("map").attrib.update(fogstart="3", fogend="8", zfar="60")
    ET.SubElement(vis, "rgba", {"fog": "0.004 0.005 0.01 1", "haze": "0 0 0 1"})
    lz = TOP + 0.97
    for k, dy in enumerate((-0.75, -0.25, 0.25, 0.75)):                    # four spots under the canopy
        D.light(name=f"head_spot{k}", pos=(W / 2, L / 2 + dy, lz), dir=(0, 0, -1), cutoff="62", exponent="3",
                diffuse=(0.5, 0.5, 0.48), specular=(0.3, 0.3, 0.3), ambient=(0.0, 0.0, 0.0), castshadow="false")
    D.light(name="head_fill", directional="true", pos=(0, 0, 6), dir=(0.2, 0.3, -1), diffuse=(0.12, 0.13, 0.16),
            specular=(0, 0, 0), castshadow="false")
    _table(D)
    _hall(D)
    return ET.tostring(root, encoding="unicode"), dict(textures())


# ------------------------------------------------------------------------------------------------ pose and draw
def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rigid motion (R, t) with R @ P_i + t closest to Q_i (least squares)."""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ S @ U.T
    return R, qc - R @ pc


class Head:
    """One bridge's head-camera scene: its compiled model and data, the robot's carry posture as the stroke stage
    settles it, the head camera (head_left) and an off-screen renderer (made on first use)."""

    def __init__(self, bridge: str):
        xml, assets = scene_xml(bridge)
        self.bridge = bridge
        self.m = mujoco.MjModel.from_xml_string(xml, assets)
        self.d = mujoco.MjData(self.m)
        w = ST.world(bridge)                         # the stroke stage's world (only read: its settled carry)
        if self.m.nq != w.m.nq or self.m.nmocap != w.m.nmocap:
            raise RuntimeError("the head camera's scene differs from the stroke stage's kinematics")
        self.ready = w._ready[round(float(ST.GRIP[bridge]), 6)].copy()   # the carry posture, default grip
        self.root, self.qadr = w.root, np.array(w.arb.qadr)
        self.eqs = [self.m.equality(n).id for n in ("cue_grip", "bridge_grip")]
        self.cam = self.m.camera(CAMERA).id
        if abs(float(self.m.cam_fovy[self.cam]) - FOVY_DEG) > 1e-9:
            raise RuntimeError(f"{CAMERA}'s field of view is {self.m.cam_fovy[self.cam]}, not {FOVY_DEG}")
        self.feet = [self.m.body(n).id for n in FEET]
        self.mocap = {b: int(self.m.body_mocapid[self.m.body("ball_" + b).id]) for b in ST.BALLS}
        self.quat = {b: ball_quat(b) for b in ST.BALLS}
        self.renderer = None

    def carry_qpos(self, x: float, y: float, yaw: float) -> np.ndarray:
        """The robot in the carry posture with its floor point at (x, y), facing yaw (rad): stage.World.place's
        transform of the settled carry."""
        q = self.ready.copy()
        r = self.root
        c, s = math.cos(yaw), math.sin(yaw)
        px, py = q[r] - ST.SETTLE_AT[0], q[r + 1] - ST.SETTLE_AT[1]
        q[r:r + 2] = x + c * px - s * py, y + s * px + c * py
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]), q[r + 3:r + 7].copy())
        q[r + 3:r + 7] = out
        return q

    def _feet_points(self, qpos) -> np.ndarray:
        m, d = self.m, self.d
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        pts = []
        for b in self.feet:
            o, R = d.xpos[b], d.xmat[b].reshape(3, 3)
            pts += [o, o + 0.1 * R[:, 0], o + 0.05 * R[:, 1], o + 0.05 * R[:, 2]]
        return np.array(pts)

    def pose(self, x: float, y: float, yaw: float, q=None) -> np.ndarray:
        """The robot's qpos: the carry posture at (x, y) facing yaw (rad); with q (29 joint angles, the arbiter's
        order) the joints at q and the pelvis placed so that both feet stay where the carry posture has them."""
        carry = self.carry_qpos(x, y, yaw)
        if q is None:
            return carry
        target = self._feet_points(carry)
        qp = carry.copy()
        r = self.root
        qp[r:r + 7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        qp[self.qadr] = np.asarray(q, float)
        R, t = _kabsch(self._feet_points(qp), target)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.reshape(-1))
        qp[r:r + 3], qp[r + 3:r + 7] = t, quat
        return qp

    def set(self, qpos, balls: dict) -> None:
        """The scene: the robot at qpos holding its cue and bridge, the balls at {id: (x, y)} (others parked)."""
        m, d = self.m, self.d
        d.qpos[:] = qpos
        for e in self.eqs:
            ST.grip.place(m, d, e)
        for b, i in self.mocap.items():
            xy = balls.get(b)
            d.mocap_pos[i] = ST.PARK if xy is None else (float(xy[0]), float(xy[1]), ST.BALL_Z)
            d.mocap_quat[i] = self.quat[b]
        mujoco.mj_forward(m, d)

    def camera(self) -> dict:
        """The head camera's pose and intrinsics now (OpenCV axes; the robot's frame)."""
        d, (w, h) = self.d, SIZE
        X = d.cam_xmat[self.cam].reshape(3, 3)
        Rwc = np.stack([X[:, 0], -X[:, 1], -X[:, 2]])
        f = 0.5 * h / math.tan(math.radians(FOVY_DEG) / 2)
        return {"name": "head", "position_world": [round(float(v), 6) for v in d.cam_xpos[self.cam]],
                "R_world_to_camera": [[round(float(v), 8) for v in row] for row in Rwc],
                "convention": "pinhole, OpenCV axes: camera x = image right, y = image down, z = viewing direction; "
                              "p_cam = R_world_to_camera @ (p_world - position_world); u = fx*x/z + cx, "
                              "v = fy*y/z + cy (pixels from the image's top-left corner); the robot's frame (/spec "
                              "robot.frame: the floor at z = 0, ball centres at z = table.ball_centre_z)",
                "image_px": [w, h], "fx": round(f, 6), "fy": round(f, 6), "cx": w / 2, "cy": h / 2}

    def draw(self) -> np.ndarray:
        """The head camera's image of the scene now (RGB, SIZE)."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, SIZE[1], SIZE[0])
        self.renderer.update_scene(self.d, camera=self.cam)
        return self.renderer.render().copy()


_HEADS: dict = {}
_LOCK = threading.Lock()


def head(bridge: str) -> Head:
    if bridge not in _HEADS:
        _HEADS[bridge] = Head(bridge)
    return _HEADS[bridge]


def look(balls: dict, stance, bridge: str = "rest", q=None) -> tuple[np.ndarray, dict]:
    """The head camera's image and its camera (pose and intrinsics) with the robot at stance (x, y, yaw in degrees)
    in the carry posture, or posed at the joint angles q (feet kept), holding `bridge`; the balls at {id: (x, y)}."""
    with _LOCK:                                      # one drawing at a time (one GL context per scene)
        H = head(bridge)
        x, y, yaw = (float(v) for v in stance)
        H.set(H.pose(x, y, math.radians(yaw), q), balls)
        return H.draw(), H.camera()


def camera(stance, bridge: str = "rest", q=None) -> dict:
    """The head camera's pose and intrinsics for a look (look() without the drawing)."""
    with _LOCK:
        H = head(bridge)
        x, y, yaw = (float(v) for v in stance)
        H.set(H.pose(x, y, math.radians(yaw), q), {})
        return H.camera()


def png(img: np.ndarray) -> bytes:
    return _png(img)
