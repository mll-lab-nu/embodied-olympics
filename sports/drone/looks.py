"""Display-only dressing of the drone race scene (the look of an indoor FPV race venue): race.scene_xml(...,
dressed=True). Nothing here moves, collides or weighs anything: every added geom is visual (contype = conaffinity = 0,
mass 0), the race's own geoms keep their geometry (only some colours / materials change), and the physics model
(race.Race, its fingerprint, the golden replays) is built from the undressed XML, so the simulation is bit-identical.

What changes on screen (all original procedural geometry, no third-party asset):
  venue    dark speckled sports floor (no checker board) with white safety-line and start-box markings; netted side
           and end walls behind dark kick boards; a dark ceiling with truss beams and LED light panels
  gates    the orange frame glows (emissive LED strips on both faces, same orange hue band as the frame), a thin black
           rim round the outer edge, weighted feet under the stands; the number plate, the magenta shutters and the
           blue panels are unchanged (the camera reference reads all of them by colour)
  drone    (only in scenes with the drone: showcase / chase views; the players' and the replay's course scene has no
           drone) a 5-inch freestyle quad: carbon X frame with top plate and standoffs, motor bells, translucent prop
           discs (the props spinning), FPV camera in its cage at 30 deg uptilt, a 4S battery with strap, VTX and
           receiver antennas; the race's own drone geoms move to the hidden group 3
"""

from __future__ import annotations

import math

LOOK_VERSION = 1

ASSETS = (
    '<texture name="look_floor" type="2d" builtin="flat" rgb1="0.25 0.255 0.265" mark="random" random="0.15" '
    'markrgb="0.31 0.315 0.325" width="512" height="512"/>'
    '<material name="look_floor" texture="look_floor" texrepeat="0.25 0.25" texuniform="true" reflectance="0" '
    'specular="0.25" shininess="0.4"/>'
    '<texture name="look_net" type="2d" builtin="flat" rgb1="0.24 0.25 0.265" mark="edge" markrgb="0.5 0.52 0.54" '
    'width="32" height="32"/>'
    '<material name="look_net" texture="look_net" texrepeat="3 3" texuniform="true" specular="0.05"/>'
    '<material name="look_ceiling" rgba="0.07 0.075 0.08 1" specular="0.05"/>'
    '<material name="look_light" rgba="0.95 0.96 1.0 1" emission="1"/>'
    '<material name="look_truss" rgba="0.18 0.19 0.2 1" specular="0.3"/>'
    '<material name="look_board" rgba="0.16 0.165 0.175 1" specular="0.15"/>'
    '<material name="look_line" rgba="0.86 0.87 0.88 1" emission="0.15"/>'
    '<material name="look_gate" rgba="0.95 0.16 0.025 1" emission="0.35" specular="0.4"/>'
    '<material name="look_led" rgba="1.0 0.40 0.06 1" emission="1"/>'
    '<material name="look_rim" rgba="0.03 0.03 0.035 1" specular="0.2"/>'
    '<material name="look_foot" rgba="0.16 0.17 0.18 1" specular="0.3"/>'
    '<texture name="look_carbon" type="2d" builtin="checker" rgb1="0.035 0.035 0.04" rgb2="0.085 0.085 0.095" '
    'width="32" height="32"/>'
    '<material name="look_carbon" texture="look_carbon" texrepeat="60 60" texuniform="true" specular="0.6" '
    'shininess="0.8"/>'
)

V = 'contype="0" conaffinity="0" mass="0"'


def _box(pos, size, mat=None, rgba=None, euler=None, name=None):
    a = f'type="box" pos="{" ".join(f"{x:.6g}" for x in pos)}" size="{" ".join(f"{x:.6g}" for x in size)}"'
    if euler is not None:
        a += f' euler="{" ".join(f"{x:.9g}" for x in euler)}"'
    a += f' material="{mat}"' if mat else f' rgba="{rgba}"'
    return f'<geom {f"name={chr(34)}{name}{chr(34)} " if name else ""}{a} {V}/>'


def _cyl(fromto, r, mat=None, rgba=None, kind="cylinder"):
    a = f'type="{kind}" fromto="{" ".join(f"{x:.6g}" for x in fromto)}" size="{r:.6g}"'
    a += f' material="{mat}"' if mat else f' rgba="{rgba}"'
    return f"<geom {a} {V}/>"


def gate_parts(g, border, stand):
    """Visual extras of one gate in its body frame (x = the gate's normal, front = -x)."""
    w, h, b = g.width, g.height, border
    out = []
    o = w / 2 + b                                  # outer half size
    for s in (-1, 1):                              # LED strips on both faces, along the middle of each side
        x = s * (b / 2 + 0.002)
        for y, z, sy, sz in [(-(w / 2 + b / 2), 0, 0.016, h / 2 + b / 2), ((w / 2 + b / 2), 0, 0.016, h / 2 + b / 2),
                             (0, h / 2 + b / 2, w / 2 + b / 2, 0.016), (0, -(h / 2 + b / 2), w / 2 + b / 2, 0.016)]:
            out.append(_box((x, y, z), (0.002, sy, sz), mat="look_led"))
    rim = 0.012                                    # a thin black rim (padding seam) round the outer edge
    for y, z, sy, sz in [(-(o + rim / 2), 0, rim / 2, o + rim), (o + rim / 2, 0, rim / 2, o + rim),
                         (0, o + rim / 2, o, rim / 2), (0, -(o + rim / 2), o, rim / 2)]:
        out.append(_box((0, y, z), (b / 2 + 0.004, sy, sz), mat="look_rim"))
    low = g.center[2] - h / 2 - b
    if low > 0.05:                                 # weighted feet and sandbags under both stands
        zf = -g.center[2]
        for y in (-(w / 2 + b / 2), w / 2 + b / 2):
            out.append(_box((0, y, zf + 0.012), (0.28, 0.07, 0.012), mat="look_foot"))
            for x in (-0.2, 0.2):
                out.append(_box((x, y, zf + 0.04), (0.07, 0.11, 0.028), rgba="0.06 0.06 0.065 1"))
            out.append(_box((0, y, zf + 0.03 + 0.15), (stand + 0.006, stand + 0.006, 0.15), mat="look_foot"))
    return out


def hall_parts(hall, bounds, start, gate1_yaw, lights, cutaway=False):
    """The venue: floor markings, kick boards, ceiling truss and light panels (world frame). cutaway: without the
    ceiling's parts and the near (-y) wall's, for the replay's wide camera outside the hall."""
    (x0, x1), (y0, y1), (_, z1) = hall["x"], hall["y"], hall["z"]
    (bx0, bx1), (by0, by1) = bounds["x"], bounds["y"]
    out = []
    lw, zl = 0.05, 0.0012                          # the safety line (the arena bounds) as a painted white line
    for (a, b_, y) in [(bx0, bx1, by0), (bx0, bx1, by1)]:
        out.append(_box(((a + b_) / 2, y, zl), ((b_ - a) / 2 + lw, lw, 0.001), mat="look_line"))
    for (a, b_, x) in [(by0, by1, bx0), (by0, by1, bx1)]:
        out.append(_box((x, (a + b_) / 2, zl), (lw, (b_ - a) / 2 + lw, 0.001), mat="look_line"))
    for k in range(int((bx1 - bx0) // 2.0)):       # dashed centre line along the hall
        xc = bx0 + 1.0 + 2.0 * k
        out.append(_box((xc, 0.0, zl), (0.5, 0.025, 0.001), rgba="0.5 0.52 0.55 1"))
    sx, sy = float(start[0]), float(start[1])      # the start box: a white square round the start point, a line ahead
    c, s = math.cos(gate1_yaw), math.sin(gate1_yaw)
    for (dx, dy, hx, hy) in [(-0.6, 0, 0.03, 0.63), (0.6, 0, 0.03, 0.63), (0, -0.6, 0.6, 0.03), (0, 0.6, 0.6, 0.03),
                             (1.2, 0, 0.06, 1.2)]:
        out.append(_box((sx + c * dx - s * dy, sy + s * dx + c * dy, zl), (hx, hy, 0.001), mat="look_line",
                        euler=(0, 0, gate1_yaw)))
    kb = 1.1                                       # dark kick boards in front of the netted walls
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    zc = z1 / 2                                    # safety nets: a netted plane just inside each wall
    for n, (pos, size, zaxis) in enumerate([((cx, y1 - 0.045, zc), (hx, zc), (0, -1, 0)),
                                            ((cx, y0 + 0.045, zc), (hx, zc), (0, 1, 0)),
                                            ((x1 - 0.045, cy, zc), (hy, zc), (-1, 0, 0)),
                                            ((x0 + 0.045, cy, zc), (hy, zc), (1, 0, 0))]):
        if cutaway and zaxis == (0, 1, 0):
            continue
        ya = (-zaxis[1], zaxis[0], 0)              # the plane's x along the wall, y up, normal (z) into the hall
        out.append(f'<geom name="net_{n}" type="plane" pos="{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}" size="{size[0]:.6g} '
                   f'{size[1]:.6g} 0.1" xyaxes="{ya[0]} {ya[1]} 0 0 0 1" material="look_net" {V}/>')
    out.append(_box((cx, y1 - 0.02, kb / 2), (hx, 0.02, kb / 2), mat="look_board"))
    if not cutaway:
        out.append(_box((cx, y0 + 0.02, kb / 2), (hx, 0.02, kb / 2), mat="look_board"))
    out.append(_box((x1 - 0.02, cy, kb / 2), (0.02, hy, kb / 2), mat="look_board"))
    out.append(_box((x0 + 0.02, cy, kb / 2), (0.02, hy, kb / 2), mat="look_board"))
    if cutaway:
        return out
    for x in [x0 + 4 + 6 * k for k in range(int((x1 - x0 - 4) // 6) + 1)]:    # ceiling truss across the hall
        if x < x1:
            out.append(_box((x, cy, z1 - 0.25), (0.15, hy, 0.15), mat="look_truss"))
    for (lx, ly) in lights:                        # LED panels at the lights, a row of tubes along the hall
        out.append(_box((lx, ly, z1 - 0.03), (1.2, 0.6, 0.02), mat="look_light"))
    for y in (y0 + 5, cy, y1 - 5):
        for x in [x0 + 7 + 6 * k for k in range(int((x1 - x0 - 7) // 6) + 1)]:
            if x < x1 - 2:
                out.append(_box((x, y, z1 - 0.03), (1.4, 0.06, 0.015), mat="look_light"))
    return out


def drone_parts(motor_xy, prop_radius, cam_pos, uptilt_deg, orange_props=True):
    """A 5-inch freestyle quad in the drone body's frame (x forward, z up; origin at the centre of mass).
    orange_props False (the players' images of the shared formats): no red, orange or amber parts, so that no
    pixel of another drone falls into the gates' hue band (its seat colour comes from seat_leds)."""
    out = []
    for i, (x, y) in enumerate(motor_xy):          # bottom plate: four 5 mm carbon arms and the centre plate
        L = math.hypot(x, y)
        out.append(_box((x / 2, y / 2, -0.004), (L / 2 + 0.01, 0.0105, 0.0025), mat="look_carbon",
                        euler=(0, 0, math.atan2(y, x))))
    out.append(_box((0, 0, -0.004), (0.052, 0.03, 0.0025), mat="look_carbon"))
    out.append(_box((-0.002, 0, 0.026), (0.048, 0.025, 0.0015), mat="look_carbon"))       # top plate
    for x in (-0.038, 0.032):                      # aluminium standoffs
        for y in (-0.02, 0.02):
            out.append(_cyl((x, y, -0.0015, x, y, 0.0245), 0.0028,
                            rgba="0.75 0.12 0.12 1" if orange_props else "0.55 0.56 0.6 1"))
    out.append(_box((-0.004, 0, 0.008), (0.016, 0.016, 0.006), rgba="0.08 0.28 0.14 1"))   # FC / ESC stack
    out.append(_box((-0.004, 0, 0.0145), (0.013, 0.013, 0.0012), rgba="0.12 0.12 0.13 1"))
    for i, (x, y) in enumerate(motor_xy):          # motors: stator base, bell, cap; prop hub and the spinning disc
        out.append(_cyl((x, y, -0.0015, x, y, 0.003), 0.0125, rgba="0.55 0.56 0.58 1"))
        out.append(_cyl((x, y, 0.003, x, y, 0.0175), 0.014, rgba="0.10 0.10 0.11 1"))
        out.append(_cyl((x, y, 0.0175, x, y, 0.0195), 0.0095, rgba="0.70 0.72 0.75 1"))
        out.append(_cyl((x, y, 0.0195, x, y, 0.0255), 0.0042, rgba="0.80 0.80 0.82 1"))
        out.append(_cyl((x, y, 0.0195, x, y, 0.0225), 0.011, rgba="0.12 0.12 0.13 1"))
        tint = "0.95 0.42 0.25 0.20" if x > 0 and orange_props else "0.82 0.86 0.92 0.18"
        out.append(_cyl((x, y, 0.0205, x, y, 0.0215), prop_radius, rgba=tint))
        out.append(_cyl((x, y, 0.0206, x, y, 0.0214), 0.62 * prop_radius, rgba=tint[:-4] + "0.14"))
    cx, cy, cz = cam_pos                           # FPV camera in its cage, tilted up
    t = math.radians(uptilt_deg)
    out.append(_box((cx - 0.01, cy + 0.0145, cz - 0.004), (0.016, 0.0015, 0.013), rgba="0.10 0.10 0.11 1"))
    out.append(_box((cx - 0.01, cy - 0.0145, cz - 0.004), (0.016, 0.0015, 0.013), rgba="0.10 0.10 0.11 1"))
    d = (math.cos(t), 0.0, math.sin(t))              # the lens ends at the camera's position: nothing in its view
    out.append(_box((cx - 0.0125 * d[0], cy, cz - 0.0125 * d[2]), (0.0095, 0.0095, 0.0095), rgba="0.16 0.16 0.17 1",
                    euler=(0, -t, 0)))
    out.append(_cyl((cx - 0.004 * d[0], cy, cz - 0.004 * d[2], cx - 0.0015 * d[0], cy, cz - 0.0015 * d[2]), 0.0068,
                    rgba="0.05 0.05 0.06 1"))
    out.append(_cyl((cx - 0.0015 * d[0], cy, cz - 0.0015 * d[2], cx - 0.0005 * d[0], cy, cz - 0.0005 * d[2]), 0.005,
                    rgba="0.15 0.25 0.45 1"))
    out.append(_box((-0.006, 0, 0.0445), (0.037, 0.0175, 0.0175), rgba="0.07 0.07 0.08 1"))   # 4S 1800 mAh pack
    out.append(_box((-0.006, 0, 0.0445), (0.009, 0.0178, 0.0178),
                    rgba="0.85 0.66 0.12 1" if orange_props else "0.55 0.56 0.6 1"))
    for x in (-0.026, 0.014):                      # battery strap
        out.append(_box((x, 0, 0.0445), (0.005, 0.0182, 0.0182),
                        rgba="0.32 0.05 0.05 1" if orange_props else "0.12 0.12 0.13 1"))
    out.append(_box((-0.05, 0, 0.034), (0.008, 0.007, 0.004),
                    rgba="0.92 0.72 0.10 1" if orange_props else "0.55 0.56 0.6 1"))     # XT60 lead
    out.append(_cyl((-0.048, 0, 0.026, -0.078, 0, 0.072), 0.0028, rgba="0.06 0.06 0.065 1"))  # VTX antenna
    out.append(_cyl((-0.078, 0, 0.072, -0.081, 0, 0.077), 0.009,
                    rgba="0.80 0.10 0.10 1" if orange_props else "0.12 0.12 0.13 1", kind="capsule"))
    for s in (-1, 1):                              # receiver antennas in a V
        out.append(_cyl((-0.045, 0.01 * s, 0.026, -0.07, 0.045 * s, 0.05), 0.0012, rgba="0.9 0.9 0.92 1"))
    return out


def seat_leds(motor_xy, material):
    """LED lighting in a seat's colour (shared formats: how pilots see and tell the drones apart in their FPV
    images): lit arms (as racing drones' LED arm strips), a tail light bar and the top plate's edge."""
    out = []
    for x, y in motor_xy:
        L = math.hypot(x, y)
        out.append(_box((x / 2, y / 2, -0.004), (L / 2 - 0.012, 0.011, 0.006), mat=material,
                        euler=(0, 0, math.atan2(y, x))))
    out.append(_box((-0.062, 0, 0.018), (0.004, 0.055, 0.014), mat=material))
    out.append(_box((-0.002, 0, 0.0285), (0.044, 0.023, 0.001), mat=material))
    return out
