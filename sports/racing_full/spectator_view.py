"""racing_full's broadcast view (spectators, and each seat's /app/series/prev/video.mp4 in a persistent series).

One frame, three parts:
  map     the whole circuit from above (x right, y up: the circuit's coordinates in /spec, one scale per circuit), every
          car on the course a disc in its paint colour with its race number and an arrow for its heading, the corners
          named as in /spec (T1 ...), the timing line chequered
  tower   top left: the lap counter (the leader's lap, a chequered flag once it is out) and the cars in race order,
          each with its number in its colour; a chequered mark for a car that finished, OUT for one retired or
          disqualified
  follow  bottom left: a close view (about 115 m across) that follows the leader, moving towards the car behind it as
          that car closes in (the midpoint of the two once they are within 50 m): the cars as their own shapes
Spectator output only: the match, its replay and the grader never read it.

Why (11-07): the former fixed camera over the timing line saw a car in under 10 % of the frames of a six-car race, so
neither viewers nor the next race's seats could follow it. At the video's size a 5 m car is a few pixels from any
camera that holds the whole circuit; the discs make the cars visible, the follow view shows them racing.

How it is drawn (core/spectator.py: Sport.spectator_scene + Match.spectator_state): scene_xml() holds the map, the
tower's fixed text and mocap bodies for everything that moves; state() places them. The camera (sport.toml
[broadcast] camera, CAM_Z) looks straight down on the frame; a body above the ground is pulled towards the frame's
centre by (CAM_Z - z) / CAM_Z so that it is seen exactly over its map point (lift). The follow view is a second,
larger copy of the circuit LOWER metres under the ground, seen through a window in it, and moved (one mocap body)
so that its target is in the window's centre: no second camera. Text is drawn with seven-segment strokes (capsules),
with few facets ([visual] quality: their geometry, not the pixels, is most of a frame's cost). Deterministic: the state
is a function of the match state now (no history).

Nothing here is hidden information: the circuit is in /spec, the cars' places are what any broadcast shows, the order
is the race's classification (laps, then distance; finished cars by time with penalties), the marks are the race
control calls (finished, retired, disqualified).
"""
from __future__ import annotations

import math

import numpy as np

import track as T

# ------------------------------------------------------------------------------------------------ the frame
FRAME_W, FRAME_H = 1600.0, 900.0      # the frame in map units (16:9); the camera sees exactly this at z = 0
CAM_FOVY = 20.0                       # sport.toml [broadcast] camera fovy_deg (a narrow lens: nearly a plan view)
CAM_Z = FRAME_H / 2 / math.tan(math.radians(CAM_FOVY / 2))     # 2552.08: sport.toml [broadcast] camera pos z
MAP = (-262.0, 752.0, -400.0, 400.0)  # the circuit's barriers fit in this box (x0, x1, y0, y1); its names around it
PANEL = (-790.0, -305.0)              # the left column (tower above, follow view below)
TOWER_Y0 = -62.0                      # the tower panel's lower edge
WINDOW = (-780.0, -315.0, -440.0, -78.0)    # the follow view's window in the ground (x0, x1, y0, y1)
LOWER = 600.0                         # the follow view's circuit lies this far under the ground
G = (CAM_Z + LOWER) / CAM_Z           # a size at the follow view's depth looks G times smaller
FOLLOW_K = 4.0                        # the follow view's scale (map units per metre, as seen)
FOLLOW_NEAR, FOLLOW_FAR = 50.0, 110.0 # the car behind the leader within FOLLOW_FAR m pulls the view towards it,
#                                       to the midpoint of the two within FOLLOW_NEAR m
HIDE = (0.0, 0.0, -2.5 * LOWER)       # where an unused body waits: under everything

TAG_R = 24.0                          # a car's disc radius on the map (13 px at 848 x 480)
TAG_Z = 30.0
DIGIT_H = 28.0                        # the tower's text height
HEAD_Y = 392.0                        # the lap counter's middle
ROW_Y0, ROW_DY = 318.0, 64.0          # the tower's first row (middle) and the row spacing
ROW_N = 6                             # racing-full-5.6: up to this many rows at ROW_DY; a larger field (race7's seven)
#                                       fits the same span (row 1 to row ROW_N) with its rows closer (row_dy)


def row_dy(n):
    """The tower's row spacing for a field of n cars: ROW_DY up to ROW_N cars (the six-car race as before), else the
    span of ROW_N rows shared by n (seven cars: 53.3; the chips' 34.7 high capsules keep a gap)."""
    return ROW_DY if n <= ROW_N else ROW_DY * (ROW_N - 1) / (n - 1)
GROUND = '.07 .09 .12 1'
INK = '.95 .95 .95 1'
DARK_INK = '.08 .08 .09 1'
DIM = '.55 .57 .60 1'

# seven segments of a w x h cell (a-g) and a few extra strokes, as (x0, y0, x1, y1) in cell units
_S = dict(a=(0, 1, 1, 1), b=(1, 1, 1, .5), c=(1, .5, 1, 0), d=(0, 0, 1, 0), e=(0, 0, 0, .5), f=(0, .5, 0, 1),
          g=(0, .5, 1, .5), i=(.5, 0, .5, 1), s=(0, 0, 1, 1), p=(.5, .2, .5, .8))
GLYPHS = {'0': 'abcdef', '1': 'bc', '2': 'abged', '3': 'abgcd', '4': 'fgbc', '5': 'afgcd', '6': 'afgedc', '7': 'abc',
          '8': 'abcdefg', '9': 'abcdfg', 'A': 'abcefg', 'P': 'abefg', 'L': 'def', 'O': 'abcdef', 'U': 'bcdef',
          'T': 'ai', 'F': 'aefg', '/': 's', '-': 'g', '+': 'gp', ' ': ''}
CELL_W = 0.55                         # a cell's width over its height
ADVANCE = 0.85                        # the step to the next cell over the height


def strokes(text, x, y, h, align='left'):
    """The strokes [(x0, y0, x1, y1)] of `text`, its cells' bottom at y, starting at x (align 'center': centred on x)."""
    w = CELL_W * h
    width = (len(text) - 1) * ADVANCE * h + w if text else 0.0
    x0 = x - width / 2 if align == 'center' else x
    out = []
    for n, ch in enumerate(text):
        cx = x0 + n * ADVANCE * h
        for seg in GLYPHS[ch]:
            a, b, c, d = _S[seg]
            out.append((cx + a * w, y + b * h, cx + c * w, y + d * h))
    return out


def _geom(body, rgba):
    return f'<geom {body} rgba="{rgba}" contype="0" conaffinity="0"/>'


def _caps(segs, z, rgba, r):
    return ''.join(_geom(f'type="capsule" fromto="{x0:.2f} {y0:.2f} {z:.2f} {x1:.2f} {y1:.2f} {z:.2f}" size="{r:.2f}"',
                         rgba) for x0, y0, x1, y1 in segs)


def _box(x0, x1, y0, y1, z0, z1, rgba):
    return _geom(f'type="box" pos="{(x0 + x1) / 2:.2f} {(y0 + y1) / 2:.2f} {(z0 + z1) / 2:.2f}" '
                 f'size="{(x1 - x0) / 2:.2f} {(y1 - y0) / 2:.2f} {(z1 - z0) / 2:.2f}"', rgba)


def _rgb(rgba):
    return [float(v) for v in rgba.split()[:3]]


def _shade(rgba, f):
    return ' '.join(f'{f * c:.3f}' for c in _rgb(rgba)) + ' 1'


def ink_for(rgba):
    """Dark text on a light paint (yellow, orange), light text otherwise."""
    r, g, b = _rgb(rgba)
    return DARK_INK if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else INK


def lift(p):
    """A point at height z, moved towards the frame's centre so that the camera sees it over its map point."""
    s = (CAM_Z - p[2]) / CAM_Z
    return (p[0] * s, p[1] * s, p[2])


# ------------------------------------------------------------------------------------------------ the fit
class View:
    """A circuit fitted into the map box: to_map(world xy) -> map xy (one scale k, no rotation)."""

    def __init__(self, tr):
        self.tr = tr
        xy = np.r_[tr.edges(T.BARRIER), tr.edges(-T.BARRIER)]
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        x0, x1, y0, y1 = MAP
        self.k = float(min((x1 - x0) / (hi[0] - lo[0]), (y1 - y0) / (hi[1] - lo[1])))
        self.c = (lo + hi) / 2
        self.o = np.array([(x0 + x1) / 2, (y0 + y1) / 2])

    def to_map(self, xy):
        return (np.asarray(xy, float) - self.c) * self.k + self.o


WC = np.array([(WINDOW[0] + WINDOW[1]) / 2, (WINDOW[2] + WINDOW[3]) / 2])   # the follow view's centre (as seen)
FK = FOLLOW_K * G                     # the follow view's circuit: metres -> units at its depth


def follow_target(cars, order):
    """The follow view's centre (world xy): the leader (the first of `order` on the course), moved towards the next
    car on the course by w / 2 of their distance d, w = 1 within FOLLOW_NEAR, 0 beyond FOLLOW_FAR, linear between
    (continuous when the two swap places). None when no car is on the course."""
    on = [s for s in order if s in cars]
    if not on:
        return None
    a = np.array(cars[on[0]][:2])
    if len(on) == 1:
        return a
    b = np.array(cars[on[1]][:2])
    d = float(np.linalg.norm(b - a))
    w = min(1.0, max(0.0, (FOLLOW_FAR - d) / (FOLLOW_FAR - FOLLOW_NEAR)))
    return a + w * (b - a) / 2


# ------------------------------------------------------------------------------------------------ the scene
def _strip(A, B, z):
    """A band between two closed polylines, A on its left (faces up)."""
    n = len(A)
    V = np.zeros((2 * n, 3)); V[0::2, :2] = A; V[1::2, :2] = B; V[:, 2] = z
    i = np.arange(n); a, b, c, d = 2 * i, 2 * i + 1, (2 * i + 2) % (2 * n), (2 * i + 3) % (2 * n)
    return V, np.r_[np.c_[a, b, d], np.c_[a, d, c]]


def _mesh(name, VF, rgba, assets):
    V, F = VF
    assets.append(f'<mesh name="{name}" inertia="shell" vertex="{" ".join(f"{v:.2f}" for v in V.ravel())}" '
                  f'face="{" ".join(str(int(f)) for f in F.ravel())}"/>')
    return _geom(f'type="mesh" mesh="{name}"', rgba)


def _circuit(tr, to, prefix, every, z0, assets, line_w=None):
    """The circuit's bands (run-off, road, barriers; white lines when line_w) through map function `to`."""
    E = lambda off: to(tr.edges(off)[::every])
    g = [_mesh(f'{prefix}runoff', _strip(E(T.BARRIER), E(-T.BARRIER), z0), '.16 .20 .27 1', assets),
         _mesh(f'{prefix}road', _strip(E(T.WIDTH / 2), E(-T.WIDTH / 2), z0 + .2), '.40 .41 .44 1', assets)]
    bw = max(1.0, 2.0 / np.linalg.norm(to(np.array([[1.0, 0.0]])) - to(np.array([[0.0, 0.0]]))))   # >= 2 units
    g.append(_mesh(f'{prefix}barrier_l', _strip(E(T.BARRIER), E(T.BARRIER - bw), z0 + .4), '.30 .45 .80 1', assets))
    g.append(_mesh(f'{prefix}barrier_r', _strip(E(-T.BARRIER + bw), E(-T.BARRIER), z0 + .4), '.30 .45 .80 1', assets))
    if line_w:
        for side in (1, -1):
            o = side * (T.WIDTH / 2 - 0.25)
            g.append(_mesh(f'{prefix}line_{side > 0}', _strip(E(o + line_w / 2), E(o - line_w / 2), z0 + .3),
                           '.85 .85 .85 1', assets))
    p0, n0, t0 = tr.xy[0], tr.normal[0], tr.tangent[0]         # the timing line (s = 0), chequered across the road
    a, b = to(p0 + n0 * T.WIDTH / 2), to(p0 - n0 * T.WIDTH / 2)
    n_sq = 6
    q = float(np.linalg.norm(b - a)) / n_sq
    ang = math.degrees(math.atan2(t0[1], t0[0]))
    for i in range(n_sq):
        for j in range(2):
            c = a + (b - a) * (i + .5) / n_sq + t0 * (j - .5) * q
            g.append(_geom(f'type="box" pos="{c[0]:.2f} {c[1]:.2f} {z0 + .6:.2f}" size="{q / 2:.2f} {q / 2:.2f} .1" '
                           f'euler="0 0 {ang:.3f}"', '.95 .95 .95 1' if (i + j) % 2 == 0 else '.05 .05 .05 1'))
    return g


def bodies(seats):
    """The mocap bodies in their scene order: per seat its map disc, heading arrow, tower row, the two marks (out,
    finished) and its follow-view car and number; then the lap counter's two digit places (ten glyph bodies each),
    the chequered flag and the follow view's circuit."""
    out = []
    for s in seats:
        out += [('tag', s), ('arrow', s), ('row', s), ('out', s), ('fin', s), ('fcar', s), ('ftag', s)]
    out += [('lap', (place, d)) for place in (0, 1) for d in range(10)]
    out += [('cheq', None), ('follow', None)]
    return out


def _chequer(x, y, size, z):
    n, q = 4, size / 4
    return ''.join(_geom(f'type="box" pos="{x + (i + .5) * q:.2f} {y + (j + .5) * q:.2f} {z:.2f}" '
                         f'size="{q / 2:.2f} {q / 2:.2f} .5"', '.95 .95 .95 1' if (i + j) % 2 == 0 else '.08 .08 .08 1')
                   for i in range(n) for j in range(n))


def _disc(rgba, number, r, z_text):
    return (_geom(f'type="sphere" size="{r:.2f}"', rgba)
            + _caps(strokes(number, 0, -0.36 * r, 0.72 * r, align='center'), z_text, ink_for(rgba), 0.075 * r))


def scene_xml(tr, seats, colors, numbers, laps_total, car_size=(5.2, 1.9)):
    """The broadcast scene of circuit tr: the map, the tower's fixed text, the follow view's window and the mocap
    bodies (bodies(seats))."""
    v = View(tr)
    assets, geoms = [], []
    geoms += _circuit(tr, v.to_map, 'map_', 2, 0.2, assets)    # 4 m between the map's points (a pixel is ~1.5 m)
    for name, s0, s1, d, r in tr.corners():                    # the corners' names as in /spec (T1 ...), outside
        i = int(round((s0 + s1) / 2 / tr.ds)) % tr.n
        out = -1.0 if d == 'L' else 1.0                        # the outside of a left turn is to its right
        p = v.to_map(tr.xy[i] + tr.normal[i] * out * T.BARRIER) + tr.normal[i] * out * 22.0
        geoms.append(_caps(strokes(name, p[0], p[1] - 9.0, 18.0, align='center'), 1.0, DIM, 1.6))
    # the ground with the follow view's window, and under it the follow view's floor
    wx0, wx1, wy0, wy1 = WINDOW
    for x0, x1, y0, y1 in ((-3000, wx0, -3000, 3000), (wx1, 3000, -3000, 3000), (wx0, wx1, wy1, 3000),
                           (wx0, wx1, -3000, wy0)):
        geoms.append(_box(x0, x1, y0, y1, -1.0, 0.0, GROUND))
    geoms.append(_box(G * wx0 - 20, G * wx1 + 20, G * wy0 - 20, G * wy1 + 20, -LOWER - 4, -LOWER - 2, GROUND))
    geoms.append(''.join(_caps([seg], 1.0, DIM, 1.5) for seg in
                         ((wx0, wy0, wx1, wy0), (wx1, wy0, wx1, wy1), (wx1, wy1, wx0, wy1), (wx0, wy1, wx0, wy0))))
    # the tower: its panel, LAP and the total, the row numbers
    x0, x1 = PANEL
    h = DIGIT_H
    geoms.append(_box(x0, x1, TOWER_Y0, 440.0, 0.5, 1.0, '.04 .05 .07 1'))
    geoms.append(_caps(strokes('LAP', x0 + 18, HEAD_Y - h / 2, h), 3.0, INK, 0.09 * h))
    geoms.append(_caps(strokes(f'/{laps_total}', x0 + 18 + 5.4 * ADVANCE * h, HEAD_Y - h / 2, h), 3.0, INK, 0.09 * h))
    dy = row_dy(len(seats))
    for n in range(1, len(seats) + 1):
        geoms.append(_caps(strokes(str(n), x0 + 18, ROW_Y0 - (n - 1) * dy - h / 2, h), 3.0, INK, 0.09 * h))
    # the moving bodies
    L, W = car_size
    bod = []
    for kind, key in bodies(seats):
        name = f'{kind}_{key[0]}_{key[1]}' if isinstance(key, tuple) else f'{kind}_{key}'
        s = key
        if kind == 'tag':
            g = _disc(colors[s], numbers[s], TAG_R, TAG_R + 1)
        elif kind == 'arrow':
            g = _geom(f'type="capsule" fromto="0 0 0 {1.75 * TAG_R:.2f} 0 0" size="{0.32 * TAG_R:.2f}"',
                      _shade(colors[s], 0.6))
        elif kind == 'row':                                    # the car's chip in the tower: paint and number
            g = (_geom(f'type="capsule" fromto="0 0 0 70 0 0" size="{0.62 * h:.2f}"', colors[s])
                 + _caps(strokes(numbers[s], 35, -h / 2, h, align='center'), 0.62 * h + 1, ink_for(colors[s]), 0.09 * h))
        elif kind == 'out':
            g = _caps(strokes('OUT', 0, -h / 2, h), 0, DIM, 0.09 * h)
        elif kind in ('fin', 'cheq'):
            g = _chequer(0, -h / 2, h, 0)
        elif kind == 'lap':
            g = _caps(strokes(str(key[1]), 0, -h / 2, h), 0, INK, 0.09 * h)
        elif kind == 'fcar':                                   # the car's own shape in the follow view, nose along x
            hl, hw = FK * L / 2, FK * W / 2
            g = (_geom(f'type="box" size="{hl:.2f} {hw:.2f} 1"', colors[s])
                 + _geom(f'type="box" pos="{0.1 * hl:.2f} 0 1.2" size="{0.22 * hl:.2f} {0.45 * hw:.2f} 1"',
                         _shade(colors[s], 0.35))
                 + _geom(f'type="box" pos="{0.88 * hl:.2f} 0 0.5" size="{0.12 * hl:.2f} {1.15 * hw:.2f} 0.6"',
                         _shade(colors[s], 0.7)))
        elif kind == 'ftag':
            g = _disc(colors[s], numbers[s], 0.55 * TAG_R * G, 0.55 * TAG_R * G + 1)
        else:                                                   # the follow view's circuit, in metres x FK
            g = ''.join(_circuit(tr, lambda xy: np.asarray(xy, float) * FK, 'follow_', 1, 0.0, assets, line_w=0.6))
        bod.append(f'<body name="{name}" mocap="true" pos="{HIDE[0]} {HIDE[1]} {HIDE[2]}">{g}</body>')
    return f"""<mujoco model="racing_full_broadcast">
  <visual><headlight ambient=".55 .55 .55" diffuse=".5 .5 .5" specular="0 0 0"/>
    <map znear="0.05" zfar="8"/><quality shadowsize="0" numslices="16" numstacks="6" numquads="1"/>
    <global offwidth="1920" offheight="1080"/></visual>
  <statistic extent="1000" center="0 0 0"/>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    {''.join(geoms)}
    {''.join(bod)}
  </worldbody>
</mujoco>"""


# ------------------------------------------------------------------------------------------------ the state
def _yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def state(v, seats, cars, rows, lap, laps_total, chequered):
    """The spectator state of View v: mocap_pos / mocap_quat of bodies(seats) (no joints: qpos is empty).
    cars: {seat: (x, y, yaw) in the world} for the cars on the course (others are not drawn); rows: [(seat, mark)]
    in race order, mark None | 'out' | 'fin'; lap: the lap counter (1 ...); chequered: the chequered flag is out."""
    pos, quat = {}, {}
    h = DIGIT_H
    x0 = PANEL[0]
    order = [s for s, _ in rows]
    on = [s for s in order if s in cars] + [s for s in seats if s in cars and s not in order]
    target = follow_target(cars, on)
    for n, s in enumerate(on):                                 # the car ahead in the race is drawn on top
        x, y, yaw = cars[s]
        m = v.to_map((x, y))
        z = TAG_Z + 6.0 * (len(on) - n)
        pos[('tag', s)] = lift((m[0], m[1], z))
        pos[('arrow', s)] = lift((m[0], m[1], z - TAG_R * 0.9))
        quat[('arrow', s)] = _yaw_quat(yaw)
        f = G * WC + FK * (np.array([x, y]) - target)
        zf = -LOWER + 2.0 + 0.5 * (len(on) - n)
        pos[('fcar', s)] = (f[0], f[1], zf)
        quat[('fcar', s)] = _yaw_quat(yaw)
        pos[('ftag', s)] = (f[0], f[1] + 1.25 * TAG_R * G, zf + 30.0 + 4.0 * (len(on) - n))
    if target is not None:
        o = G * WC - FK * np.asarray(target)
        pos[('follow', None)] = (o[0], o[1], -LOWER)
    dy = row_dy(len(seats))
    for n, (s, mark) in enumerate(rows):
        y = ROW_Y0 - n * dy
        pos[('row', s)] = lift((x0 + 18 + 1.6 * h, y, 4.0))
        if mark in ('out', 'fin'):
            pos[(mark, s)] = lift((x0 + 18 + 1.6 * h + 70 + 0.62 * h + 22, y, 4.0))
    lap = max(0, min(99, int(lap)))
    xl = x0 + 18 + 3 * ADVANCE * h + 0.4 * h                   # after "LAP "
    for place, d in ((0, lap // 10), (1, lap % 10)):
        if place == 0 and lap < 10:
            continue
        pos[('lap', (place, d))] = lift((xl + place * ADVANCE * h, HEAD_Y, 4.0))
    if chequered:
        pos[('cheq', None)] = lift((x0 + 18 + (6.6 + len(str(laps_total))) * ADVANCE * h, HEAD_Y, 4.0))
    mp, mq = [], []
    for b in bodies(seats):
        mp.extend(pos.get(b, HIDE))
        mq.extend(quat.get(b, (1.0, 0.0, 0.0, 0.0)))
    return {'qpos': [], 'mocap_pos': [float(x) for x in mp], 'mocap_quat': [float(x) for x in mq]}
