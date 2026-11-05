"""soccer_ssl's spectator scene (Chi 11-05): the match scene plus the robots' numbers, for the replay video and the live
feed only (SSLSport.spectator_scene, SSLMatch.spectator_state; core/spectator.py). The players never see images (they
get SSL-Vision's detections), the world, SSL-Vision, the referee and the twin build their own models from
sim/field.py: nothing here reaches a match, a replay or a grade.

Each robot keeps the standard SSL vision pattern on its top (bodies/ssl_robot) and gets its number twice:
  side numbers   white digits on the dark hull below the team band, on the left, right and back (as teams print them
                 on their robots); legible in close views
  number tag     a team-coloured plate with the number (blue plate, white digits; yellow plate, black digits) floating
                 just above the robot and facing the broadcast camera (sport.toml [broadcast] camera), large enough to
                 read in the 848 x 480 broadcast view; a mocap body per robot (no joint: the scene's qpos is the match
                 scene's, every robot where render_state puts it), placed by tag_positions every drawn frame and
                 hidden under the venue floor while the robot is off the field
Digits: seven segments, a "1" with a flag and a foot (the HSL jersey numbers' strokes, sports/soccer_hsl/
soccer_scene.py number_strokes / strokes_mesh, copied here: a task carries only its own sport's files).
"""
from __future__ import annotations

import math

import numpy as np

# ------------------------------------------------------------------------------------------------ digit strokes
DIGIT_STROKES = {'a': ((-1, 1), (1, 1)), 'b': ((1, 1), (1, 0)), 'c': ((1, 0), (1, -1)), 'd': ((-1, -1), (1, -1)),
                 'e': ((-1, 0), (-1, -1)), 'f': ((-1, 1), (-1, 0)), 'g': ((-1, 0), (1, 0))}
DIGIT_SEGMENTS = ('abcdef', 'bc', 'abged', 'abgcd', 'fgbc', 'afgcd', 'afgecd', 'abc', 'abcdefg', 'abfgcd')

# m: a digit's half height, half width (one digit; half_w2, pitch2: each of two), the strokes' half width
TAG_SIZE = dict(half_h=0.085, half_w=0.050, half_w2=0.040, pitch2=0.100, stroke=0.015)
SIDE_SIZE = dict(half_h=0.026, half_w=0.015, half_w2=0.012, pitch2=0.030, stroke=0.0045)
TAG_PLATE = dict(pad_y=0.025, pad_z=0.025, half_t=0.003)       # the plate's margin round the digits, half thickness
TAG_Z = 0.38                       # the tag's centre above the carpet: its lower edge ~0.25 m, clear of the robot's
                                   # top (0.148 m) and its vision pattern in the broadcast view
TAG_HIDDEN_Z = -5.0                # an off-field robot's tag: under the venue floor
TAG_ALPHA = 0.85
TAG_RGBA = {"blue": (0.0, 0.25, 1.0, TAG_ALPHA), "yellow": (1.0, 0.9, 0.0, TAG_ALPHA)}   # bodies/ssl_robot TEAM_RGBA
TAG_DIGIT_RGBA = {"blue": (1.0, 1.0, 1.0, 1.0), "yellow": (0.05, 0.05, 0.05, 1.0)}
SIDE_DIGIT_RGBA = (1.0, 1.0, 1.0, 1.0)
SIDE_ZC = 0.047                    # the side digits' centre height: below the team band (side_band_z 0.085-0.125 m)
SIDE_FACES = {"left": math.pi / 2, "right": -math.pi / 2, "back": math.pi}   # about z in the robot frame (front = +x)


def number_strokes(number: int, zc: float, size: dict) -> list:
    """The number's strokes ((y0, z0), (y1, z1)) in a face's own frame (y to the reader's right, z up), centred at
    y = 0, z = zc."""
    text = str(int(number))
    hw = size["half_w"] if len(text) == 1 else size["half_w2"]
    out = []
    for i, digit in enumerate(text):
        cy = (i - (len(text) - 1) / 2) * size["pitch2"]
        segs = [DIGIT_STROKES[s] for s in DIGIT_SEGMENTS[int(digit)]]
        if digit == '1':
            segs = [((0, 1), (0, -1)), ((-.55, .65), (0, 1)), ((-.55, -1), (.55, -1))]
        out += [((cy + hw * y0, zc + size["half_h"] * z0), (cy + hw * y1, zc + size["half_h"] * z1))
                for (y0, z0), (y1, z1) in segs]
    return out


def strokes_mesh(spec, name, strokes, xs, w, gap=0.0, d=0.0005, n=6):
    """One mesh of the strokes, each a bar of half width w laid on the surface x = xs(y, z) (+ gap; 2 d thick), its
    ends carried on by the half width; n cells along a stroke so that it follows a curved surface."""
    import mujoco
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
                    vs.extend([xs(y, z) + gap + off, y, z])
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


def _quat_z(a):
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


def facing_quat(camera: dict) -> list:
    """The tag's orientation: its face (local +x) towards the camera (from its lookat), its text upright (local z
    in the vertical plane through the view direction, local y to the viewer's right)."""
    import mujoco
    n = np.asarray(camera.get("pos", (0.0, -7.0, 6.5)), float) - np.asarray(camera.get("lookat", (0, 0, 0)), float)
    n /= np.linalg.norm(n)
    right = np.cross([0.0, 0.0, 1.0], n)
    right /= np.linalg.norm(right)
    up = np.cross(n, right)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([n, right, up]).ravel())
    return [float(x) for x in q]


# ------------------------------------------------------------------------------------------------ the scene
def add_numbers(spec, handles: dict, camera: dict, hull_radius: float) -> list:
    """Add every robot's side numbers (on its body) and number tag (a mocap body) to the match scene's spec
    (sim/field.py build_scene's spec and handles). Visual only: contype / conaffinity 0, no mass, no joint.
    Returns the robots in mocap order [(team, number), ...] (tag_positions's order)."""
    import mujoco
    G = mujoco.mjtGeom
    order = sorted(handles["robots"])
    quat = facing_quat(camera)
    spec.add_material(name="num_side", rgba=list(SIDE_DIGIT_RGBA), emission=0.3, specular=0.0, shininess=0.0)
    for team in sorted({t for t, _ in order}):
        spec.add_material(name=f"num_tag_{team}", rgba=list(TAG_RGBA[team]), emission=0.45, specular=0.0,
                          shininess=0.0)
        spec.add_material(name=f"num_digit_{team}", rgba=list(TAG_DIGIT_RGBA[team]),
                          emission=0.5 if team == "blue" else 0.0, specular=0.0, shininess=0.0)
    R = float(hull_radius)
    for team, number in order:
        h = handles["robots"][(team, number)]
        body = spec.body(h.body if hasattr(h, "body") else f"{team}{number}_robot")
        side = number_strokes(number, SIDE_ZC, SIDE_SIZE)
        for face, a in SIDE_FACES.items():                 # the curved hull: x = sqrt(R^2 - y^2) in the face's frame
            mn = strokes_mesh(spec, f"{team}{number}_num_{face}", side,
                              lambda y, z: math.sqrt(max(R * R - y * y, 0.0)), SIDE_SIZE["stroke"], gap=0.0006,
                              d=0.0003)
            body.add_geom(name=f"{team}{number}_num_{face}", type=G.mjGEOM_MESH, meshname=mn, quat=_quat_z(a),
                          material="num_side", contype=0, conaffinity=0, mass=0, density=0, group=1)
        text = str(int(number))
        hw = TAG_SIZE["half_w"] if len(text) == 1 else (len(text) - 1) / 2 * TAG_SIZE["pitch2"] + TAG_SIZE["half_w2"]
        hy = hw + TAG_SIZE["stroke"] + TAG_PLATE["pad_y"]
        hz = TAG_SIZE["half_h"] + TAG_SIZE["stroke"] + TAG_PLATE["pad_z"]
        x0, y0 = 0.0, 0.0
        tag = spec.worldbody.add_body(name=f"{team}{number}_tag", mocap=True, pos=[x0, y0, TAG_HIDDEN_Z], quat=quat)
        t = TAG_PLATE["half_t"]
        tag.add_geom(name=f"{team}{number}_tag_plate", type=G.mjGEOM_BOX, size=[t, hy, hz],
                     material=f"num_tag_{team}", contype=0, conaffinity=0, mass=0, density=0, group=1)
        mn = strokes_mesh(spec, f"{team}{number}_tag_digits", number_strokes(number, 0.0, TAG_SIZE),
                          lambda y, z: t, TAG_SIZE["stroke"], gap=0.0005, d=0.0005, n=1)
        tag.add_geom(name=f"{team}{number}_tag_digits", type=G.mjGEOM_MESH, meshname=mn,
                     material=f"num_digit_{team}", contype=0, conaffinity=0, mass=0, density=0, group=1)
    return order


def tag_positions(qpos, adr: list, on_field: list) -> list:
    """The tags' mocap positions (flat, mocap order): above each robot (adr: its x and y joints' qpos addresses),
    under the floor while it is off the field."""
    q = np.asarray(qpos, float)
    out = []
    for (ax, ay), on in zip(adr, on_field):
        out += [float(q[ax]), float(q[ay]), TAG_Z] if on else [float(q[ax]), float(q[ay]), TAG_HIDDEN_Z]
    return out
