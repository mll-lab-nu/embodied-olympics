"""The American football scene (MuJoCo 3.3.7): the NFL field scaled 1/3, one junior-size football and 2 x TEAM_SIZE
(8) full Booster T1 humanoids.

No torch here: the render workers build the same model from this file alone (and the robot library's bodies/ next to
the sport: bodies/vendor_body.py and the body entry).

The field (NFL Rule 1: 100 yd between the goal lines, two 10 yd end zones, 53 1/3 yd wide) at the scale YD = 0.3048 m
per yard (deviation AF-D2): the field of play 30.5 m (|x| <= HALF_L = 15.24, the goal lines at x = +-15.24), the end
zones 3.05 m deep (the end lines at x = +-18.29), 16.3 m wide (|y| <= HALF_W = 8.13), a safety area of BORDER = 1 m of
turf beyond the lines, then the hall floor. A line every 5 yd (1.52 m) across the field, hash marks, the 2-point try
marks at the 2. The end zone team A defends (x < -15.24) is muted blue, team B's muted red.

World frame (metres): x along the field, team A attacks +x (it defends the goal line at x = -15.24), team B attacks -x;
y to team A's left; z up. Each team's own frame is the world frame for A and the world turned 180 degrees about z for
B, so every team attacks +x in its own frame.

Robots: the robot library's full Booster T1 (bodies/booster_t1_23dof: 23 DoF, the vendor's official MJCF, joint ranges,
armature and torque-speed curves; bodies/vendor_body.py mount()), A1-A8 and B1-B8, the same robot entry and contact
set-up as sports/soccer_hsl and flagfootball (each robot's collision geoms carry a contact bit of their own; they
collide with the floor, the ball and the other robots, never with themselves except through the entry's
self-collision pairs; the feet keep MuJoCo's default contact, as the walking skill was trained). No flags. Head camera:
the vendor's camera on the head pitch link, 80 degree vertical field of view, 320 x 240.

The ball (the junior size as flagfootball: 0.265 m long, 0.15 m in diameter, 0.33 kg, brown with two white stripes);
its contacts are those of a rubber ball on turf (BALL_SOLREF). Who it collides with is set by the world (af_world.py):
the floor always and every robot while the ball is in play, its holder and its thrower too; no robot while it is dead.
"""
from __future__ import annotations

import importlib
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

import mujoco

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # sim/ in a task (bodies/ next to sport/); sports/ in a checkout
_LIB = _ROOT if os.path.isdir(os.path.join(_ROOT, "bodies")) else os.path.dirname(_ROOT)
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)

BODY_NAME = "booster_t1_23dof"
# The world's own numbers for the body (as sports/soccer_hsl soccer_scene.BODY_WORLD):
BW = dict(head_link="aahead_pitch_link", cam_pos=(0.063961, -0.0115, 0.108406), cam_pitch_deg=8.0, robot_r=0.20,
          athlete_head=(0.0, 0.30), skill_head_obs=(0.0, 0.64))


def load_body(name: str = BODY_NAME):
    return importlib.import_module(f"bodies.{name}.body").load()


BODY = load_body()
from afconst import TEAM_SIZE  # noqa: E402
ROBOTS = tuple(f"{t}{i}" for t in "AB" for i in range(1, TEAM_SIZE + 1))
TEAM_OF = {r: r[0] for r in ROBOTS}

# ---- the field (1/3 scale of the NFL's: afconst.py) ------------------------------------------------------------------
from afconst import END_D, END_X, HALF_L, HALF_W, HASH_Y, NO_RUN, PEN, RUSH, START, TRY1, TRY2, YD  # noqa: E402,F401
BORDER = 1.0                        # the safety area of turf beyond the lines (1 m)
PLAY_X, PLAY_Y = END_X + BORDER, HALF_W + BORDER
LINE_W = 0.05

# ---- the ball ---------------------------------------------------------------------------------------------------------
BALL_A = 0.075                      # semi-axes (m): 0.15 m in diameter, 0.265 m long (the long axis = the body's z)
BALL_C = 0.1325
BALL_MASS = 0.33
BALL_R = BALL_A                     # the ball lying on its side: its centre BALL_A above the floor
# a rubber football on turf: a 50 ms contact time constant, damping ratio 0.3 (a 2 m drop rebounds about 0.5 m)
BALL_SOLREF = (0.03, 0.3)
BALL_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2)
BALL_FRICTION = (0.7, 0.005, 0.0001)
BALL_RGBA = (0.48, 0.26, 0.12, 1.0)
STRIPE_RGBA = (0.97, 0.97, 0.97, 1.0)

# ---- the robots' look, the flags --------------------------------------------------------------------------------------
IDENTITY_VERSION = "team-colour-number/1"     # /2 (rc-14): big digits on the chest and the back only, no vendor marks
TEAM_RGB = {"A": (40, 90, 245), "B": (230, 40, 40)}
FLAG_RGB = {"A": (250, 220, 30), "B": (40, 220, 90)}     # yellow flags on blue, green flags on red
ENDZONE_RGB = {"A": (70, 90, 140), "B": (150, 80, 80)}   # muted: never the jerseys' saturated colours (a camera that
                                                         # looks for a jersey must not find an end zone)
ROBOT_NUMBERS = {r: int(r[1:]) for r in ROBOTS}
TEAM_RGBA = {r: tuple(v / 255 for v in TEAM_RGB[TEAM_OF[r]]) + (1.0,) for r in ROBOTS}
from afconst import FLAG_Y  # noqa: E402
FLAG_LINK = "waist_yaw_link"        # the flags hang from the pelvis at either hip
FLAG_POS = {"left": (0.0, FLAG_Y, -0.11), "right": (0.0, -FLAG_Y, -0.11)}   # the flag box's centre in the waist link
FLAG_SIZE = (0.025, 0.006, 0.10)    # half sizes: 5 cm wide, 20 cm long, hanging down
HAND_LINK = {"left": "left_elbow_yaw_link", "right": "right_elbow_yaw_link"}
HAND_POS = {"left": (0.0, 0.216, 0.0), "right": (0.0, -0.216, 0.0)}       # the hand sphere's centre in its link
HAND_R = 0.031
FLOOR_FRICTION = (0.481519156, 0.00245215325, 0.0001)
FLOOR_SOLREF = (0.010, 1.0)
FLOOR_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
FOOT_SOLREF, FOOT_SOLIMP = (0.02, 1.0), (0.9, 0.95, 0.001, 0.5, 2.0)
CONE = mujoco.mjtCone.mjCONE_ELLIPTIC
IMPRATIO = 10.0
CAM_POS_HEAD = tuple(BW["cam_pos"])
CAM_PITCH_DEG = float(BW["cam_pitch_deg"])
CAM_FOVY_DEG = 80.0
TILE = (320, 240)                     # the head camera tile (rc-5: 320 x 240 so that ten cameras keep up at x1; 480 x 360 up to rc-4)
MODELS_DIR = os.path.join(_HERE, "models")
ROBOT_BIT0 = 3                      # robot i's collision geoms: contype 1 << (ROBOT_BIT0 + i)


def robot_bit(i: int) -> int:
    return 1 << (ROBOT_BIT0 + i)


ALL_ROBOT_BITS = sum(robot_bit(i) for i in range(len(ROBOTS)))
SHELL_BIT = 1 << (ROBOT_BIT0 + len(ROBOTS))   # rc-13: the robots' visual meshes (their convex hulls) touch the ball only


def cam_quat(pitch_deg: float = CAM_PITCH_DEG) -> np.ndarray:
    p = np.deg2rad(pitch_deg)
    f = np.array([np.cos(p), 0.0, -np.sin(p)])
    up = np.array([np.sin(p), 0.0, np.cos(p)])
    z, y = -f, up
    x = np.cross(y, z)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).reshape(-1))
    return q


def cam_to_head() -> list:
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


def _box(body, name, pos, size, rgba, collide=False, **kw):
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(size), rgba=list(rgba), **kw)
    if not collide:
        g.contype = 0
        g.conaffinity = 0
    return g


def _lines(wb):
    """Field markings: thin boxes just above the floor, no collision (the NFL field, scaled 1/3: AF-D2)."""
    w, z, hz = LINE_W / 2, 0.0006, 0.0005
    white = (0.95, 0.95, 0.95, 1)
    segs = []
    L, W = END_X - w, HALF_W - w
    segs += [(-L, -W, L, -W), (-L, W, L, W), (-L, -W, -L, W), (L, -W, L, W)]       # side and end lines
    for s in (-1, 1):
        segs.append((s * HALF_L, -W, s * HALF_L, W))                               # goal lines
    for i, (x0, y0, x1, y1) in enumerate(segs):
        c = ((x0 + x1) / 2, (y0 + y1) / 2, z)
        size = (abs(x1 - x0) / 2 + w, abs(y1 - y0) / 2 + w, hz)
        _box(wb, f"line_{i}", c, size, white)
    j = 0                                                                           # a line every 5 yd across the field
    for n in range(-9, 10):
        x = n * 5 * YD
        _box(wb, f"yard_{j}", (x, 0.0, z), (w * (0.6 if n % 2 else 1.0), HALF_W - 2 * w, hz), white)
        j += 1
    for n in range(-9, 10):                                                         # hash marks every 5 yd (drawn only)
        for s in (-1, 1):
            _box(wb, f"hash_{j}", (n * 5 * YD, s * HASH_Y, z), (0.12, w * 0.6, hz), white)
            j += 1
    for s in (-1, 1):                                                               # the 2-point try marks (the 2)
        _box(wb, f"try_2_{'W' if s < 0 else 'E'}", (s * (HALF_L - TRY2), 0, z), (w, 0.15, hz), white)
    for s, team in ((-1, "A"), (1, "B")):                                           # end zones in a muted defending colour
        rgb = [v / 255 for v in ENDZONE_RGB[team]] + [1.0]
        _box(wb, f"endzone_{team}", (s * (HALF_L + END_D / 2), 0, 0.0003), (END_D / 2 - w, HALF_W - w, 0.0002), rgb)


def _pylons(wb):
    """Orange pylons at the 8 corners of the end zones (IFAF 1: soft, not part of play): drawn only."""
    k = 0
    for x in (-END_X, -HALF_L, HALF_L, END_X):
        for y in (-HALF_W, HALF_W):
            g = wb.add_geom(name=f"pylon_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, y + np.sign(y) * 0.05, 0.1],
                            size=[0.05, 0.05, 0.1], rgba=[1.0, 0.45, 0.05, 1])
            g.contype = 0
            g.conaffinity = 0
            k += 1


def identity_spec():
    return dict(version=IDENTITY_VERSION, team_colours={"A": "blue", "B": "red"}, team_rgb=TEAM_RGB,
                number_colour="white",
                number_faces=["front", "back"],
                roster={r: dict(team=TEAM_OF[r], number=ROBOT_NUMBERS[r]) for r in ROBOTS},
                recognition="Colour identifies the team (jersey); read the jersey number or "
                            "track the player to identify an individual; no hidden detections are provided.")


# The jersey numbers (rc-14, DECALS 11-04, Chi: the vendor's marks off the body, only the digits, big, on the chest and
# the back, nothing on the neck or shoulders). The T1's trunk shows no logo in this world (its LOGO_MESH geom stays, a
# shell of rc-13 that touches the ball, but is not drawn: robot_spec); each number is its white strokes alone (no plate), each stroke a thin bar laid on the trunk's
# surface NUMBER_GAP off it (rays along -x / +x onto the trunk's visual mesh, trunk_surface), in the trunk link: the
# front number centred on the chest at z NUMBER_ZC["front"], the back one on the flat back at NUMBER_ZC["back"].
LOGO_MESH = "Logo"                     # the vendor's wordmark and marks on the trunk (bodies/booster_t1_23dof)
NUMBER_ZC = {"front": 0.1075, "back": 0.115}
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
    import struct
    with open(path, "rb") as fh:
        data = fh.read()
    n = struct.unpack_from("<I", data, 80)[0]
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(float)


def trunk_surface(root: ET.Element, prefix: str = ""):
    """(y, z, side) -> x of the trunk visual mesh's surface in the trunk link, side +1 the front (the largest x hit by
    a ray along -x), -1 the back (the smallest); the mesh file of the trunk's first visual mesh geom."""
    trunk = next(b for b in root.iter("body") if b.get("name") == prefix + "trunk")
    mesh = next(g.get("mesh") for g in trunk.findall("geom") if g.get("mesh") and not g.get("mesh").endswith(LOGO_MESH))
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


def add_jersey_number(spec, body, number, surf):
    """The jersey number (IFAF 1-5) on the chest and the back: white strokes laid on the trunk's surface (surf:
    trunk_surface), no plate, no contact or mass (rc-5 drew one textured plate per face, rc-14 the digits alone)."""
    spec.add_material(name="jersey_white", rgba=list(NUMBER_RGBA), emission=0.25, specular=0.3)
    for face, xs, quat in (("front", lambda y, z: surf(y, z, 1), [1, 0, 0, 0]),
                           ("back", lambda y, z: -surf(-y, z, -1), [0, 0, 0, 1])):   # back: turned 180 deg about z
        mn = strokes_mesh(spec, f"jersey_{face}_{number}", number_strokes(number, NUMBER_ZC[face]), xs)
        body.add_geom(name=f"jersey_{face}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn, quat=quat,
                      material="jersey_white", contype=0, conaffinity=0, mass=0, group=1)


def _floats(v):
    return [float(x) for x in v.split()]


def _collision_box(body_el):
    for g in body_el.findall("geom"):
        if g.get("type") == "box" and g.get("contype", "1") != "0":
            return np.array(_floats(g.get("pos", "0 0 0"))), np.array(_floats(g.get("size")))
    raise RuntimeError(f"no collision box on {body_el.get('name')}")


def _parts(body=None):
    import re
    B = body or BODY
    return {k: re.compile(v) for k, v in B.decl["self_collision"]["parts"].items()}


def link_part(name: str, body=None) -> str | None:
    n = name.split(":", 1)[1] if ":" in name else name
    for k, rx in _parts(body).items():
        if rx.fullmatch(n):
            return k
    return None


def robot_root(prefix: str = "", team_rgba=None) -> ET.Element:
    """One robot of the entry as an MJCF tree (bodies/vendor_body.py mount()) with what the world adds (as
    sports/soccer_hsl): the trunk in the team colour, the IMU sensors, the head camera `egocentric`, the foot sites."""
    B, W = BODY, BW
    root = ET.Element("mujoco", model=f"{B.name}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    for sec in ("default", "asset", "worldbody"):
        ET.SubElement(root, sec)
    B.mount(root, prefix)
    links = {b.get("name"): b for b in root.iter("body")}
    trunk = links[prefix + "trunk"]
    if team_rgba is not None:
        vis = next(g for g in trunk.findall("geom") if g.get("mesh") and g.get("contype", "x") == "0"
                   or (g.get("mesh") and g.get("class", "").endswith("visual")))
        vis.set("rgba", " ".join(repr(float(x)) for x in team_rgba))
    head = links[prefix + W["head_link"]]
    ET.SubElement(head, "camera", name=prefix + "egocentric", pos=" ".join(repr(float(x)) for x in W["cam_pos"]),
                  quat=" ".join(repr(float(x)) for x in cam_quat(W["cam_pitch_deg"])), fovy=repr(CAM_FOVY_DEG))
    for side in ("left", "right"):
        foot = links[prefix + f"{side}_ankle_roll_link"]
        c, h = _collision_box(foot)
        ET.SubElement(foot, "site", name=prefix + f"{side}_foot", pos=f"{float(c[0])!r} {float(c[1])!r} {float(c[2] - h[2])!r}",
                      size="0.01")
        hand = links[prefix + HAND_LINK[side]]
        ET.SubElement(hand, "site", name=prefix + f"{side}_hand", pos=" ".join(repr(float(x)) for x in HAND_POS[side]),
                      size="0.02")
    sen = root.find("sensor")
    if sen is None:
        sen = ET.SubElement(root, "sensor")
    imu = prefix + "imu"
    ET.SubElement(sen, "framequat", name=prefix + "torso_quat", objtype="site", objname=imu)
    ET.SubElement(sen, "gyro", name=prefix + "torso_gyro", site=imu)
    ET.SubElement(sen, "accelerometer", name=prefix + "accelerometer", site=imu)
    return root


def set_foot_contact(rs, prefix: str = "") -> int:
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
    """Robot r as its own spec, unprefixed: its contact bit, the feet's contact, the jersey numbers, the two flags and
    the hand sites."""
    root = robot_root("", TEAM_RGBA[r])
    surf = trunk_surface(root)
    rs = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    i = ROBOTS.index(r)
    others = sum(robot_bit(j) for j in range(len(ROBOTS)) if j != i)
    for g in _robot_geoms(rs):
        g.contype, g.conaffinity = robot_bit(i), 1 | others
    set_foot_contact(rs)
    for b in rs.bodies:                          # rc-13 (no clipping): the visible shells touch the ball (af_world.py)
        for g in b.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH and not g.contype and not g.conaffinity and g.rgba[3] > 0:
                g.contype = SHELL_BIT
    for g in rs.body("trunk").geoms:             # rc-14: the vendor's marks not drawn (a shell still, as in rc-13)
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname.endswith(LOGO_MESH):
            g.rgba = [float(x) for x in g.rgba[:3]] + [0.0]
    add_jersey_number(rs, rs.body("trunk"), ROBOT_NUMBERS[r], surf)     # drawn only (after the shells: no contact)
    return rs                                    # amfootball: no flags


def build_spec():
    spec = mujoco.MjSpec()
    spec.option.timestep = BODY.physics_dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = CONE
    spec.option.impratio = IMPRATIO
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.add_texture(name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.16, 0.52, 0.18], rgb2=[0.14, 0.47, 0.16], width=512, height=512)
    spec.add_material(name="grass", textures=["", "grass"], texrepeat=[14, 7])
    wb = spec.worldbody
    wb.add_light(name="hall", pos=[0, 0, 12], dir=[0.15, 0.1, -1], diffuse=[0.6, 0.6, 0.6], castshadow=False,
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    floor = wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[PLAY_X, PLAY_Y, 0.05], material="grass",
                        friction=list(FLOOR_FRICTION), solimp=list(FLOOR_SOLIMP), solref=list(FLOOR_SOLREF))
    floor.contype = 1
    floor.conaffinity = 2
    g = wb.add_geom(name="hall_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, -0.003],
                    size=[PLAY_X + 6, PLAY_Y + 6, 0.05], rgba=[0.45, 0.45, 0.47, 1])
    g.contype = 0
    g.conaffinity = 0
    _lines(wb)
    _pylons(wb)
    ball = wb.add_body(name="ball", pos=[0, 0, BALL_R])
    ball.add_freejoint(name="ball")
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.array([0.0, 1.0, 0.0]), np.pi / 2)      # lying on its side, long axis along x
    bg = ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[BALL_A, BALL_A, BALL_C],
                       rgba=list(BALL_RGBA), mass=BALL_MASS, solimp=list(BALL_SOLIMP), friction=list(BALL_FRICTION),
                       quat=list(q))
    bg.priority = 1
    bg.solref = list(BALL_SOLREF)
    bg.contype = 0                               # the world sets conaffinity: the floor (1) and the robots' bits
    bg.conaffinity = 1 | ALL_ROBOT_BITS | SHELL_BIT
    for s in (-1, 1):                            # two white stripes near the ends
        zc = s * 0.085
        rr = BALL_A * float(np.sqrt(max(0.0, 1 - (zc / BALL_C) ** 2))) + 0.001
        sg = ball.add_geom(name=f"ball_stripe_{'a' if s < 0 else 'b'}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                           size=[rr, 0.008, 0], pos=[s * 0.085, 0, 0], rgba=list(STRIPE_RGBA), contype=0, conaffinity=0,
                           mass=0, group=1)
        sg.quat = list(q)
        sg.density = 0
    for r in ROBOTS:
        frame = wb.add_frame()
        frame.attach_body(robot_spec(r).body("trunk"), f"{r}:", "")
    for r in ROBOTS:                             # the holds: one weld per hand (kit.grip), off until a robot holds the ball
        for side in ("left", "right"):
            spec.add_equality(name=f"hold_{r}_{side}", type=mujoco.mjtEq.mjEQ_WELD, name1=f"{r}:{HAND_LINK[side]}",
                              name2="ball", objtype=mujoco.mjtObj.mjOBJ_BODY, active=False,
                              solref=[0.004, 1.0], data=[0.0] * 11)
    return spec


def build_model() -> mujoco.MjModel:
    m = build_spec().compile()
    return m


def scene_text(spec) -> tuple[str, dict]:
    out, dirs = {}, set()
    for tex in spec.textures:                      # the jersey numbers' textures (png files, written at build)
        if tex.file:
            name = os.path.basename(tex.file)
            dirs.add(os.path.dirname(tex.file))
            if name not in out:
                with open(tex.file, "rb") as fh:
                    out[name] = fh.read()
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
