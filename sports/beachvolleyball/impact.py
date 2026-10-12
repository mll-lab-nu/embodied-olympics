"""A ball meeting a surface, as an impulse (the law of Cross 2002/2005 that the tennis simulator uses; a copy of
kit/impact.py).

At the contact point (unit normal n from the surface towards the ball) the ball's relative velocity u = v + w x (-r n)
- v_surface splits into a normal part u_n and a sliding part u_t. The normal impulse reverses u_n with restitution e;
the tangential impulse stops the sliding if friction allows (a ball rolls off), else is limited to mu times the
normal impulse. The ball is a sphere with moment of inertia alpha m r^2 (alpha = 0.4 solid, 2/3 thin shell). MuJoCo
contacts are not used for the ball: an impulse law is exact, the same at every step size and easy to state in the
prompt (players can solve it for the paddle or plate they need).

  bounce(v, w, n, v_surface, e, mu, r, alpha) -> (v', w')
  sphere_box(c, r, box_pos, box_rot, half) -> (depth, n, point) or None      a ball against a plate
  crossing(p0, p1, r, point, n) -> fraction of the step at which the ball first touches a plane, or None
  point_velocity(model, data, g, p) -> the world velocity of point p moving with MuJoCo geom g (v_surface)
"""
from __future__ import annotations

import mujoco
import numpy as np


def bounce(v, w, n, v_surface, e: float, mu: float, r: float, alpha: float):
    v, w, n = np.asarray(v, float), np.asarray(w, float), np.asarray(n, float)
    u = v + np.cross(w, -r * n) - np.asarray(v_surface, float)
    un = float(u @ n)
    if un >= 0.0:                                        # separating: nothing happens
        return v, w
    jn = -(1.0 + e) * un                                 # normal impulse per unit mass
    ut = u - un * n
    st = float(np.linalg.norm(ut))
    if st < 1e-12:
        return v + jn * n, w
    t = ut / st
    jt = min(st * alpha / (1.0 + alpha), mu * jn)        # stop the sliding, or slide with friction
    return v + jn * n - jt * t, w + jt * np.cross(n, t) / (alpha * r)


def sphere_box(c, r: float, box_pos, box_rot, half):
    """A ball (centre c, radius r) against a box (centre, rotation matrix, half sizes): (depth, normal from the box to
    the ball, the box point nearest the ball) if they overlap, else None."""
    local = box_rot.T @ (np.asarray(c, float) - box_pos)
    near = np.clip(local, -np.asarray(half), np.asarray(half))
    d = local - near
    dist = float(np.linalg.norm(d))
    if dist >= r:
        return None
    if dist > 1e-9:
        n_local = d / dist
    else:                                                # the centre inside the box: push out along the thinnest axis
        k = int(np.argmin(np.asarray(half) - np.abs(local)))
        n_local = np.zeros(3)
        n_local[k] = 1.0 if local[k] >= 0 else -1.0
    return r - dist, box_rot @ n_local, box_pos + box_rot @ near


def crossing(p0, p1, r: float, point, n):
    """The fraction s in [0, 1] of a step p0 -> p1 at which a ball of radius r first touches the plane through `point`
    with normal n (from the side n points to), or None: keeps a fast ball from passing through a thin surface."""
    d0 = float((np.asarray(p0, float) - point) @ n) - r
    d1 = float((np.asarray(p1, float) - point) @ n) - r
    if d0 < 0.0 or d1 >= 0.0:
        return None
    return d0 / (d0 - d1)


def point_velocity(model, data, g: int, p) -> np.ndarray:
    """The world velocity of point p (world coordinates) moving with geom g: its linear velocity plus w x r."""
    v = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, g, v, 0)
    return v[3:] + np.cross(v[:3], np.asarray(p, float) - data.geom_xpos[g])
