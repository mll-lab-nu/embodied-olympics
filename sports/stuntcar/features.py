"""stuntcar: replica stunt elements (10-18; the reference video's stunts, review-notes handoff/stunt_refvideo_zh.md).

  big vehicle  one semi tractor (cab, no trailer) parked crosswise on flat ground: height 3.5-4.5 m by seed (the video's
               ~4 m tractor; public size class, model not identified), 2.6 m deep along the jump, 7 m long across it;
               0-2 sedans parked against it on the approach side (the video's "fleet" set dressing); a slow run-up
               zone painted on the floor before it
  wave wall    a curling wall (S1/S2): flat floor -> circular arc R1 (~9 m) to vertical -> a short vertical straight to
               ~9.3 m -> arc R2 curling over to `curl_deg` (170 deg in the video: the car hangs nearly inverted) -> a
               short straight hang section. Top ~20 m (video: car CG at ~20.7 m, read off the HUD), width 3.2 m (video
               3-3.5 m, with a white centre line). Built of thin contact slabs (segments of 3 deg). Graded: curl 90 deg
               (a vertical wall) or 170 deg.

Geometry convention: the course's x axis is the stunt direction, y across, z up; the wall's foot (start of arc R1) is at
x = wall["x0"]. Surface points are given with their tangent angle phi (0 = floor, 90 = vertical, 170 = nearly ceiling).
"""
from __future__ import annotations

import math

import numpy as np

import course as C

TRACTOR = dict(h=(3.5, 4.5), depth=2.6, length=7.0)          # m (est., the size class of a US semi tractor)
SEDAN = C.VEHICLES["sedan"]                                    # (1.85 deep, 1.45 tall, 4.7 long)
WALL = dict(R1=9.0, vert=0.3, R2=11.0, curl_deg=170.0, hang=3.0, width=3.2, seg_deg=3.0, th=0.6)


# ------------------------------------------------------------------------------------------------ big vehicle
def big_vehicle(seed, x0=6.0, n_sedans=None):
    """The seeded big-vehicle feature: the tractor's near face at x0 + (sedans in front)."""
    rng = C.rng_for(seed, "replica/bigvehicle")
    h = round(float(rng.uniform(*TRACTOR["h"])), 3)
    ns = int(rng.integers(0, 3)) if n_sedans is None else int(n_sedans)
    obst, x = [], float(x0)
    for i in range(ns):
        w, hh, ln, _ = SEDAN
        obst.append(dict(name=f"sedan_{i + 1}", kind="sedan", x_min=round(x, 3), x_max=round(x + w, 3), height=hh, length_y=ln,
                         y_extent=[-ln / 2, ln / 2], rgba=C.PAINTS[(i * 3 + 1) % len(C.PAINTS)]))
        x += w + 0.25
    # parts across the lane (for the clearance): the cab (full height) over the car's line, the hood, the chassis
    parts = [dict(name="cab", y=[-1.10, 1.40], h=h), dict(name="hood", y=[1.40, 3.00], h=1.90),
             dict(name="chassis", y=[-4.00, -1.10], h=1.24 if h < 4.4 else 1.30)]
    obst.append(dict(name="tractor", kind="tractor", x_min=round(x, 3), x_max=round(x + TRACTOR["depth"], 3), height=h,
                     length_y=TRACTOR["length"], y_extent=[-4.0, 3.0], parts=parts, rgba=(0.70, 0.08, 0.08, 1)))
    return dict(type="bigvehicle", obstacles=obst, runup_zone=[round(float(x0) - 16.0, 3), round(float(x0) - 1.0, 3)])


def _tractor_geoms(v):
    """Crosswise tractor: the cab (full height) straddles the car's line y = 0, the hood towards +y, the chassis with
    the fifth wheel towards -y."""
    from stunt import _box
    x0, x1, h = v["x_min"], v["x_max"], v["height"]
    cx, w = 0.5 * (x0 + x1), x1 - x0
    col, red, dark = 'class="obst"', v["rgba"], (0.12, 0.12, 0.13, 1)
    g = [_box("tractor_cab", (cx, 0.15, 0.5 * (1.0 + h)), (w / 2, 1.25, 0.5 * (h - 1.0)), red, extra=col),
         _box("tractor_glass", (cx, 1.42, 0.62 * h + 0.3), (w / 2 * 0.86, 0.02, 0.12 * h), (0.06, 0.08, 0.12, 1), contact=False),
         _box("tractor_hood", (cx, 2.2, 1.35), (w / 2 * 0.9, 0.8, 0.55), red, extra=col),
         _box("tractor_chassis", (cx, -2.4, 0.95), (w / 2 * 0.75, 1.6, 0.18), dark, extra=col),
         _box("tractor_fifth", (cx, -2.6, 1.18), (0.6, 0.6, 0.06), (0.25, 0.25, 0.27, 1), extra=col),
         _box("tractor_stack", (x0 + 0.15, -1.25, 0.5 * (1.0 + h + 0.4)), (0.08, 0.08, 0.5 * (h + 0.4 - 1.0)), (0.75, 0.75, 0.78, 1),
              extra=col)]
    for i, yy in enumerate((2.3, -2.0, -3.4)):
        for s in (-1, 1):
            g.append(f'<geom name="tractor_w{i}{s}" type="cylinder" pos="{cx + s * (w / 2 - 0.25):.3f} {yy:.3f} 0.52" '
                     f'size="0.52 0.14" zaxis="1 0 0" rgba="0.06 0.06 0.06 1" {col}/>')
    return g


def _sedan_geoms(v):
    from stunt import _vehicle
    return [_vehicle(dict(v, kind="car"))]


# ------------------------------------------------------------------------------------------------ wave wall
def wave_wall(x0=0.0, curl_deg=None, **kw):
    p = dict(WALL, **kw)
    if curl_deg is not None:
        p["curl_deg"] = float(curl_deg)
    return dict(type="wavewall", x0=float(x0), **p)


def wall_profile(w):
    """[(x, z, phi_deg)] along the surface, from the foot to the end of the hang section."""
    x0, R1, R2, vert = w["x0"], w["R1"], w["R2"], w["vert"]
    out = []
    n1 = int(round(90.0 / w["seg_deg"]))
    for k in range(n1 + 1):
        ph = math.radians(90.0 * k / n1)
        out.append((x0 + R1 * math.sin(ph), R1 * (1 - math.cos(ph)), math.degrees(ph)))
    if w["curl_deg"] <= 90.0:
        top = out[-1]
        out.append((top[0], top[1] + vert + 9.0, 90.0))       # a vertical wall: straight up to ~18 m
        return out
    out.append((x0 + R1, R1 + vert, 90.0))
    cx, cz = x0 + R1 - R2, R1 + vert
    n2 = int(round((w["curl_deg"] - 90.0) / w["seg_deg"]))
    for k in range(1, n2 + 1):
        ph = math.radians(90.0 + (w["curl_deg"] - 90.0) * k / n2)
        out.append((cx + R2 * math.sin(ph), cz - R2 * math.cos(ph), math.degrees(ph)))
    ph = math.radians(w["curl_deg"])
    xe, ze = out[-1][0] + w["hang"] * math.cos(ph), out[-1][1] + w["hang"] * math.sin(ph)
    out.append((xe, ze, w["curl_deg"]))
    return out


def wall_top(w):
    pr = wall_profile(w)
    return max(p[1] for p in pr)


def _wall_geoms(w):
    from stunt import _box, _slabs
    pr = wall_profile(w)
    pts = [(x, z) for x, z, _ in pr]
    g = _slabs("wall", pts, w["width"], (0.62, 0.64, 0.68, 1), th=w["th"], trim=False)
    # white centre line and orange edge trims on the riding surface (visual only)
    for i in range(len(pts) - 1):
        (xa, za), (xb, zb) = pts[i], pts[i + 1]
        ang = math.atan2(zb - za, xb - xa)
        nx, nz = -math.sin(ang), math.cos(ang)          # the inward (riding side) normal
        cx, cz = 0.5 * (xa + xb) + 0.004 * nx, 0.5 * (za + zb) + 0.004 * nz
        ln = math.hypot(xb - xa, zb - za) / 2 + 0.01
        g.append(_box(f"wall_line{i}", (cx, 0, cz), (ln, 0.06, 0.004), (0.95, 0.95, 0.95, 1), euler=(0, -ang, 0), contact=False))
        for sd in (-1, 1):
            g.append(_box(f"wall_trim{i}_{sd}", (cx, sd * (w["width"] / 2 + 0.06), cz + 0.0), (ln, 0.06, 0.12), (0.95, 0.55, 0.05, 1),
                          euler=(0, -ang, 0), contact=False))
    # the support structure behind the wall (visual): side frames following the profile 1.2 m outside, columns, beams
    steel = (0.30, 0.31, 0.34, 1)
    for i in range(0, len(pts) - 1, 2):
        (xa, za), (xb, zb) = pts[i], pts[min(i + 2, len(pts) - 1)]
        ang = math.atan2(zb - za, xb - xa)
        nx, nz = math.sin(ang), -math.cos(ang)          # outward
        cx, cz = 0.5 * (xa + xb) + 1.0 * nx, 0.5 * (za + zb) + 1.0 * nz
        ln = math.hypot(xb - xa, zb - za) / 2 + 0.05
        for sd in (-1, 1):
            g.append(_box(f"wall_frame{i}_{sd}", (cx, sd * (w["width"] / 2 + 0.25), cz), (ln, 0.12, 0.12), steel, euler=(0, -ang, 0),
                          contact=False))
    top = wall_top(w)
    xr = w["x0"] + w["R1"] + 1.6
    for sd in (-1, 1):
        g.append(_box(f"wall_col_{sd}", (xr, sd * (w["width"] / 2 + 0.25), (top + 1.5) / 2), (0.25, 0.25, (top + 1.5) / 2), steel,
                      contact=False))
        if w["curl_deg"] > 90:
            xl = min(p[0] for p in pts[-3:]) - 0.5
            g.append(_box(f"wall_beam_{sd}", (0.5 * (xl + xr), sd * (w["width"] / 2 + 0.25), top + 1.4), (0.5 * (xr - xl), 0.22, 0.22),
                          steel, contact=False))
            g.append(_box(f"wall_tie_{sd}", (xl + 0.3, sd * (w["width"] / 2 + 0.25), top + 0.7), (0.15, 0.15, 0.7), steel, contact=False))
    return g


def wall_point(w, s_target):
    """The surface point at arc length s from the foot: (x, z, phi_rad)."""
    pr = wall_profile(w)
    s = 0.0
    for (xa, za, pa), (xb, zb, pb) in zip(pr[:-1], pr[1:]):
        L = math.hypot(xb - xa, zb - za)
        if s + L >= s_target:
            f = (s_target - s) / L
            return xa + f * (xb - xa), za + f * (zb - za), math.atan2(zb - za, xb - xa)
        s += L
    xa, za, _ = pr[-1]
    return xa, za, math.radians(pr[-1][2])


def wall_length(w):
    pr = wall_profile(w)
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pr[:-1], pr[1:]))


# ------------------------------------------------------------------------------------------------ the scene
def geoms(features):
    out = []
    from stunt import _box
    for f in features:
        if f["type"] == "bigvehicle":
            for v in f["obstacles"]:
                out += _tractor_geoms(v) if v["kind"] == "tractor" else _sedan_geoms(v)
            a, b = f["runup_zone"]
            out.append(_box("runup_zone", ((a + b) / 2, 0, 0.0025), ((b - a) / 2, 1.6, 0.0025), (0.30, 0.30, 0.10, 1), contact=False))
            out.append(_box("takeoff_line", (b, 0, 0.004), (0.12, 1.6, 0.004), (0.95, 0.85, 0.10, 1), contact=False))
        elif f["type"] == "wavewall":
            out += _wall_geoms(f)
        elif f["type"] == "zone":
            out.append(_box(f["name"], ((f["x0"] + f["x1"]) / 2, 0, 0.003), ((f["x1"] - f["x0"]) / 2, f["half_w"], 0.003),
                            (0.20, 0.36, 0.30, 1), contact=False))
    return out


def obstacles(features):
    return [v for f in features if f["type"] == "bigvehicle" for v in f["obstacles"]]


def course(features, start_x, x_end, arena_x=(-80.0, 80.0), car_setup=None):
    """A stunt course dict the world builder (stunt.scene_xml) understands: no kicker jumps, the features."""
    return dict(format="replica", level=1, start_x=float(start_x), runup=40.0, jumps=[], pad=None, x_end=float(x_end),
                corridor_half_w=4.0, features=features, car_setup=car_setup,
                arena=dict(x0=float(arena_x[0]), x1=float(arena_x[1]), half_w=45.0, height=38.0))
