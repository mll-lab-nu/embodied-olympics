"""Fielding, pitching and batting decisions from a view of the game (numpy only: the scripted team feeds it the true
state; a camera-only player its own estimates). Its geometry and the ball's flight come in `geo` (from /spec), so
nothing here imports the simulator.

geo: {"base": m, "pitch": m, "zone": [lo, hi], "zone_x": m, "fence": m, "walk": m/s, "pocket_stand": [lo, hi] (the
      glove's pocket in the air standing, m), "reach": m (the pocket from the pelvis), "scoop_reach": [forward, left]
      (crouched, a ball on the ground the glove takes), "scoop_s": s (from standing: the crouch and the glove down),
      "throw_prep_s": s (a throw's command to its release), "release_at": [forward, left, up] (its release point),
      "throw_az": [[m/s, deg], ...] (its heading from the facing by its speed),
      "roll_decel": m/s^2, "grass": 1/s (its drag per m/s), "drag": 1/m (0.5 rho Cd A / mass), "bounce": [e_normal,
      keep_tangential]}
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81
WALK_IN = 1.0                                   # m: a fielder farther from the ball walks in facing the way it goes


def base_xy(geo, b: int):
    """Base b's centre (1-3; 0 or 4: home plate's middle), as field.py."""
    r, k = geo["base"] / math.sqrt(2), geo["bag"] / math.sqrt(2)
    return {0: (geo["plate_mid"], 0.0), 1: (r, -r + k), 2: (2 * r, 0.0), 3: (r, r - k), 4: (geo["plate_mid"], 0.0)}[b]


def path(geo, p, v, t_max: float = 6.0, h: float = 0.01) -> list:
    """The ball's predicted path from p with velocity v: (t, x, y, z, speed) every h s, with drag in the air, bounces
    (geo bounce) and rolling to a stop (geo roll_decel, grass); on the ground it stops at the fence."""
    p, v = np.array(p, float), np.array(v, float)
    out, t, r = [], 0.0, geo["radius"]
    while t < t_max:
        sp = float(np.linalg.norm(v))
        out.append((t, p[0], p[1], p[2], sp))
        if p[2] <= r + 0.02 and math.hypot(p[0], p[1]) >= geo["fence"] - r:
            break                                           # against the fence
        if p[2] <= r + 1e-3 and abs(v[2]) < 0.3:                # rolling
            vh = math.hypot(v[0], v[1])
            if vh < 0.02:
                break
            dv = min(vh, (geo["roll_decel"] + geo["grass"] * vh) * h)
            v[:2] *= (vh - dv) / vh
            v[2], p[2] = 0.0, r
        else:
            v = v + h * (np.array([0.0, 0.0, -G]) - geo["drag"] * sp * v)
            if p[2] + h * v[2] < r and v[2] < 0:                # a bounce
                v[2] = -geo["bounce"][0] * v[2]
                v[:2] *= geo["bounce"][1]
        p = p + h * v
        t += h
    return out


def chase(geo, fielder_xy, track) -> tuple[float, tuple, bool] | None:
    """The fielder's earliest catch on the predicted track: (time, (x, y, z) of the ball there, low: on the ground,
    needing a crouch) for the first point it can walk to in time (plus a crouch's time if low), or None."""
    lo, hi = geo["pocket_stand"]
    for t, x, y, z, _ in track:
        d = math.hypot(x - fielder_xy[0], y - fielder_xy[1])
        if lo <= z <= hi:
            need = max(0.0, d - geo["reach"]) / geo["walk"] + geo["turn_s"]
            if need <= t:
                return t, (x, y, z), False
        elif z <= geo["radius"] + 0.02:                                  # on the ground: scooped
            need = max(0.0, d - math.hypot(*geo["scoop_reach"])) / geo["walk"] + geo["turn_s"] + geo["scoop_s"]
            if need <= t:
                return t, (x, y, z), True
    return None


def assign(geo, fielders: dict, track) -> tuple[str | None, dict]:
    """Who fields the ball (the earliest catch) and every fielder's catch if any: role -> chase(); if none can meet it
    on its way, the first to reach where it stops (its plan: when the ball stops there, that point, low)."""
    plans = {role: chase(geo, xy, track) for role, xy in fielders.items()}
    best = min(((p[0], r) for r, p in plans.items() if p is not None), default=(None, None))
    if best[1] is None and track and fielders:
        t, x, y, z, _ = track[-1]
        role = min(fielders, key=lambda r: math.hypot(x - fielders[r][0], y - fielders[r][1]))
        plans[role] = (t, (x, y, z), True)
        best = (t, role)
    return best[1], plans


COVER_OFF, RUN_OFF, OVERRUN = 0.15, 0.25, 0.35   # m: the coverer's pelvis inside first base's centre, the runner's
                                                 # outside it (a foot on the bag each), the runner past it


COVER_WAIT = 1.3                                 # m: inside first base (towards the mound's side, between the paths to
                                                 # home and to second: 0.9 m from each), the coverer waits there


def first_base_spots(geo) -> tuple[tuple, tuple]:
    """Where the fielder covering first base stands (inside the bag, towards fair territory) and where the
    batter-runner runs to (through the bag's foul side, past it along the line)."""
    bx, by = base_xy(geo, 1)
    u, n = np.array([1.0, -1.0]) / math.sqrt(2), np.array([1.0, 1.0]) / math.sqrt(2)   # along the line; fair side
    cover = (bx + COVER_OFF * n[0], by + COVER_OFF * n[1])
    run = (bx + OVERRUN * u[0] - RUN_OFF * n[0], by + OVERRUN * u[1] - RUN_OFF * n[1])
    return cover, run


def cover_wait(geo) -> tuple:
    """Where the coverer waits off the runners' ways (home to first, first to second) until a teammate has the ball (a
    fielder on the bag or the path without the ball obstructs a runner: D12)."""
    bx, by = base_xy(geo, 1)
    return bx, by + COVER_WAIT                  # the bisector of the inside angle at first: +y (off both base paths)


def spot_for(geo, fielder_xy, ball, low: bool, face: float | None = None) -> tuple[float, float, float]:
    """Where the fielder stands to meet the ball at `ball` (x, y), facing `face` (default: the way it walks there from
    where it is, so that it comes facing it, without a turn on the spot; facing the ball when it is about there): in
    the air, the pocket a reach in front of it; on the ground (low), the ball at the middle of the scoop's reach
    (scoop_reach: forward, left of the pelvis)."""
    dx, dy = ball[0] - fielder_xy[0], ball[1] - fielder_xy[1]
    fwd, left = geo["scoop_reach"] if low else (geo["reach"], 0.0)

    def spot(h):
        return ball[0] - (fwd * math.cos(h) - left * math.sin(h)), ball[1] - (fwd * math.sin(h) + left * math.cos(h))

    if face is None:
        if math.hypot(dx, dy) < 1e-6:
            return fielder_xy[0], fielder_xy[1], 0.0
        face = math.atan2(dy, dx)
        if math.hypot(dx, dy) > WALK_IN:
            for _ in range(5):                  # fixed point: the spot's own way from the fielder
                sx, sy = spot(face)
                face = math.atan2(sy - fielder_xy[1], sx - fielder_xy[0])
    return (*spot(face), face)


def throw_heading(geo, frm, to, speed: float) -> float:
    """The heading a fielder at frm faces to throw the ball to `to` at `speed`: its release point (release_at: forward,
    left of the pelvis) heading there at throw_az (by the speed) from its facing (fixed-point on the facing)."""
    (fx, fy), (v, a) = geo["release_at"][:2], np.asarray(geo["throw_az"], float).T
    az = math.radians(float(np.interp(speed, v, a)))
    h = math.atan2(to[1] - frm[1], to[0] - frm[0]) - az
    for _ in range(5):
        c, s = math.cos(h), math.sin(h)
        h = math.atan2(to[1] - frm[1] - fx * s - fy * c, to[0] - frm[0] - fx * c + fy * s) - az
    return h


_THROWS: dict = {}                               # throw_to's answers by their arguments' exact bits (throw_speed
                                                 # and throw_for ask the same throw)


def throw_to(geo, frm, to_xyz, speed: float) -> tuple[float, float, float]:
    """(speed, elevation deg, azimuth deg) of a throw from `frm` (x, y, release height) to land the ball at `to_xyz`
    (a teammate's glove): the elevation for the distance with drag (bisection on a point flight)."""
    key = np.array([geo["drag"], *frm, *to_xyz, speed], float).tobytes()
    got = _THROWS.get(key)
    if got is None:
        if len(_THROWS) >= 256:
            _THROWS.clear()
        got = _THROWS[key] = _throw_to(geo["drag"], frm, to_xyz, speed)
    return (speed, *got)


def _throw_to(drag: float, frm, to_xyz, speed: float) -> tuple[float, float]:
    """throw_to's elevation and azimuth: the point flight in floats, its speed np.linalg.norm's (u.dot: BLAS's sum)."""
    dx, dy = to_xyz[0] - frm[0], to_xyz[1] - frm[1]
    dist, az = math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))
    lo, hi, u = -15.0, 40.0, np.zeros(3)
    for _ in range(20):
        el = 0.5 * (lo + hi)
        e = math.radians(el)
        vx, vz, px, pz = speed * math.cos(e), speed * math.sin(e), 0.0, float(frm[2])
        while px < dist and pz > 0:
            u[0], u[2] = vx, vz
            k = drag * math.sqrt(u.dot(u))
            vx, vz = vx + 0.005 * (0.0 - k * vx), vz + 0.005 * (-G - k * vz)
            px, pz = px + 0.005 * vx, pz + 0.005 * vz
        z = pz if px >= dist else -1.0
        lo, hi = (el, hi) if z < to_xyz[2] else (lo, el)
    return el, az
