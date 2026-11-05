"""soccer_ssl's spectator scene (Chi 11-05): the match scene with each robot's number on it, for the replay video and the
live feed only (SSLSport.spectator_scene, SSLMatch.spectator_state; core/spectator.py). The players never see images
(they get SSL-Vision's detections), the world, SSL-Vision, the referee and the twin build their own models from
sim/field.py: nothing here reaches a match, a replay or a grade.

Each robot shows its number twice (Chi 11-05, after the stills: no floating plate, the number on the robot's top):
  top number     the top's SSL-Vision pattern (centre blob, four id dots) is replaced by a team-coloured top cover
                 (blue or yellow, the robot's outline) with a large number on it (white on blue, black on yellow), as
                 large as the top allows (top_size: every stroke within TOP_TEXT_R of the centre). The digits lie flat
                 on the cover and stay upright for the broadcast camera (text up = world +y, the far touchline)
                 whatever the robot's heading: a mocap body per robot (no joint: the scene's qpos is the match scene's),
                 placed on the robot's top by top_positions every drawn frame
  side numbers   white digits on the dark hull below the team band, on the left, right and back (as teams print them
                 on their robots); legible in close views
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
SIDE_SIZE = dict(half_h=0.026, half_w=0.015, half_w2=0.012, pitch2=0.030, stroke=0.0045)
TOP_SHAPE = dict(half_h=1.0, half_w=0.62, half_w2=0.52, pitch2=1.24, stroke=0.23)   # the top digits' proportions;
                                   # top_size scales them to the top
TOP_TEXT_R = 0.078                 # every top stroke within this radius of the robot's centre (m; the top: a 0.089 m
                                   # circle cut by the front chord at 0.0715 m; the digits stay upright as the robot
                                   # turns, so at some headings their corners reach a few mm past the front chord)
TOP_COVER_R = 0.0888               # the cover's radius (inside the hull's 0.089 m; the team band's panels: 0.0897 m)
TOP_COVER_DZ = (0.0002, 0.0010)    # the cover's lower and upper face above the robot's top (m)
TOP_DIGIT_DZ = 0.0012              # the top digits' lower face above the robot's top (m)
TEAM_RGBA = {"blue": (0.0, 0.25, 1.0, 1.0), "yellow": (1.0, 0.9, 0.0, 1.0)}      # bodies/ssl_robot TEAM_RGBA
TOP_DIGIT_RGBA = {"blue": (1.0, 1.0, 1.0, 1.0), "yellow": (0.05, 0.05, 0.05, 1.0)}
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


def _stroke_radius(strokes, w) -> float:
    """The largest distance from (0, 0) of the strokes' bars (half width w, ends carried on by w)."""
    r = 0.0
    for (y0, z0), (y1, z1) in strokes:
        L = math.hypot(y1 - y0, z1 - z0)
        uy, uz = (y1 - y0) / L, (z1 - z0) / L
        for t in (-w, L + w):
            for s_ in (-w, w):
                r = max(r, math.hypot(y0 + uy * t - uz * s_, z0 + uz * t + uy * s_))
    return r


def top_size(number: int, r_max: float = TOP_TEXT_R) -> dict:
    """TOP_SHAPE scaled so that every stroke of the number lies within r_max of the centre (as large as the top
    allows)."""
    k = r_max / _stroke_radius(number_strokes(number, 0.0, TOP_SHAPE), TOP_SHAPE["stroke"])
    return {key: v * k for key, v in TOP_SHAPE.items()}


def flat_quat() -> list:
    """The top digits' orientation: their face (local +x) up, the text's right (local y) along world +x and its top
    (local z) along world +y, so a viewer on the near touchline (the broadcast camera) reads them upright."""
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).ravel())
    return [float(x) for x in q]


def cover_outline(front: float, r: float = TOP_COVER_R, n: int = 48) -> list:
    """The top cover's outline (x, y) in the robot frame: the circle of radius r cut by the front chord at x = front."""
    a0 = math.acos(min(front / r, 1.0))
    return [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(a0, 2 * math.pi - a0, n)]


# ------------------------------------------------------------------------------------------------ the scene
def add_numbers(spec, handles: dict, geometry: dict) -> list:
    """Replace every robot's top pattern by a team-coloured cover with its number, and add its side numbers, in the
    match scene's spec (sim/field.py build_scene's spec and handles; geometry: bodies/ssl_robot body.toml
    [geometry]: radius, height, front). Visual only: contype / conaffinity 0, no mass, no joint. Returns the robots
    in mocap order [(team, number), ...] (top_positions's order)."""
    import mujoco
    G = mujoco.mjtGeom
    order = sorted(handles["robots"])
    R, H, xf = float(geometry["radius"]), float(geometry["height"]), float(geometry["front"])
    quat = flat_quat()
    outline = cover_outline(xf)
    spec.add_material(name="num_side", rgba=list(SIDE_DIGIT_RGBA), emission=0.3, specular=0.0, shininess=0.0)
    for team in sorted({t for t, _ in order}):
        spec.add_material(name=f"num_cover_{team}", rgba=list(TEAM_RGBA[team]), emission=0.15, specular=0.0,
                          shininess=0.0)
        spec.add_material(name=f"num_digit_{team}", rgba=list(TOP_DIGIT_RGBA[team]),
                          emission=0.5 if team == "blue" else 0.0, specular=0.0, shininess=0.0)
    for team, number in order:
        p = f"{team}{number}"
        h = handles["robots"][(team, number)]
        body = spec.body(h.body if hasattr(h, "body") else f"{p}_robot")
        pattern = (h.geoms.get("pattern") if hasattr(h, "geoms") else None) or \
            [f"{p}_pattern_{k}" for k in ("center", "FL", "FR", "BL", "BR")]
        for name in pattern:                               # the vision pattern off the spectators' top
            g = spec.geom(name)
            if g is not None:
                spec.delete(g)
        spec.add_mesh(name=f"{p}_num_cover", uservert=[c for x, y in outline for z in TOP_COVER_DZ
                                                        for c in (x, y, H + z)])
        body.add_geom(name=f"{p}_num_cover", type=G.mjGEOM_MESH, meshname=f"{p}_num_cover",
                      material=f"num_cover_{team}", contype=0, conaffinity=0, mass=0, density=0, group=1)
        side = number_strokes(number, SIDE_ZC, SIDE_SIZE)
        for face, a in SIDE_FACES.items():                 # the curved hull: x = sqrt(R^2 - y^2) in the face's frame
            mn = strokes_mesh(spec, f"{p}_num_{face}", side,
                              lambda y, z: math.sqrt(max(R * R - y * y, 0.0)), SIDE_SIZE["stroke"], gap=0.0006,
                              d=0.0003)
            body.add_geom(name=f"{p}_num_{face}", type=G.mjGEOM_MESH, meshname=mn, quat=_quat_z(a),
                          material="num_side", contype=0, conaffinity=0, mass=0, density=0, group=1)
        size = top_size(number)
        top = spec.worldbody.add_body(name=f"{p}_num_top", mocap=True, pos=[0.0, 0.0, H + TOP_DIGIT_DZ], quat=quat)
        mn = strokes_mesh(spec, f"{p}_num_top", number_strokes(number, 0.0, size), lambda y, z: 0.0, size["stroke"],
                          d=0.0003, n=1)
        top.add_geom(name=f"{p}_num_top", type=G.mjGEOM_MESH, meshname=mn, material=f"num_digit_{team}",
                     contype=0, conaffinity=0, mass=0, density=0, group=1)
    return order


def top_positions(qpos, adr: list, height: float) -> list:
    """The top numbers' mocap positions (flat, mocap order): on each robot's top (adr: its x and y joints' qpos
    addresses; height: the robot's height)."""
    q = np.asarray(qpos, float)
    out = []
    for ax, ay in adr:
        out += [float(q[ax]), float(q[ay]), float(height) + TOP_DIGIT_DZ]
    return out
