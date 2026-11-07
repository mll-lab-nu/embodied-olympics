"""A ball meeting a surface, as an impulse. MuJoCo contacts are not used for the ball: an impulse law is exact, the
same at every step size and easy to state in the prompt (players can solve it for the palm they need).

A frictionless impact (no spin) at a contact point with unit normal n from the surface towards the ball: the ball (mass
m, velocity v) and the surface point (velocity v_s, effective mass m_eff along n) approaching, the ball gets the impulse
P = (1 + e) m m_eff / (m + m_eff) ((v_s - v) . n) along n:
    v' = v + (1 + e) m_eff / (m_eff + m) ((v_s - v) . n) n          (m_eff = inf: a fixed surface, the net)
and the surface's body the opposite impulse. A robot's effective mass at a point (its operational-space inertia along
n) is m_eff = 1 / (n^T J M^-1 J^T n): J the point's Jacobian, M the joint-space inertia (MuJoCo's qM: the links and
each joint's armature), the floating base free, a joint on its stop that the impulse pushes further in locked (the stop
carries it, as MuJoCo's limit constraint does at the next step). The servos' PD and the ground act over the contact's
few ms far less than the impulse and are left out. Measured on the G1's palm: 0.34-0.66 kg in strokes (median 0.43),
5.1-11.9 kg with the wrist's yaw on its stop (the palm's heel).

  bounce(v, n, v_surface, e, m, m_eff) -> (v', P)
  effective_mass(model, data, body, point, n, dofs, stops) -> (m_eff, the robot's velocity change per unit impulse)
  sphere_box(c, r, box_pos, box_rot, half) -> (depth, n, point) or None      a ball against a plate
  crossing(p0, p1, r, point, n) -> fraction of the step at which the ball first touches a plane, or None
  point_velocity(model, data, g, p) -> the world velocity of point p moving with MuJoCo geom g (v_surface)
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

STOP_TOL = 0.01                                          # rad: a joint this close to a range limit is on its stop


def bounce(v, n, v_surface, e: float, m: float, m_eff: float = math.inf):
    """(the ball's velocity after, the impulse on it along n in N s); P = 0 when they are separating."""
    v, n = np.asarray(v, float), np.asarray(n, float)
    un = float((v - np.asarray(v_surface, float)) @ n)
    if un >= 0.0:
        return v, 0.0
    P = -(1.0 + e) * m * un * (1.0 if math.isinf(m_eff) else m_eff / (m_eff + m))
    return v + (P / m) * n, P


def effective_mass(model, data, body: int, point, n, dofs, stops):
    """A robot's effective mass (kg) along unit n at `point` (world) on `body`, over its degrees of freedom `dofs`
    (its floating base's and joints'); stops: its limited hinges as (dof, qpos address, lo, hi), each one on its stop
    that the reaction would push further in locked, round by round. (m_eff, the robot's qvel change per unit impulse
    on the ball (nv,): the reaction to an impulse P is -P times it)."""
    jac = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jac, None, np.asarray(point, float), int(body))
    jn = jac.T @ np.asarray(n, float)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, M, data.qM)
    free = list(dofs)
    while True:
        dq = np.linalg.solve(M[np.ix_(free, free)], jn[free])
        react = dict(zip(free, -dq))
        push = {a for a, adr, lo, hi in stops if a in react and (data.qpos[adr] >= hi - STOP_TOL and react[a] > 0
                                                                 or data.qpos[adr] <= lo + STOP_TOL and react[a] < 0)}
        if not push:
            break
        free = [a for a in free if a not in push]
    out = np.zeros(model.nv)
    out[free] = dq
    return 1.0 / float(jn[free] @ dq), out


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
    w0, w1, w2 = v[0], v[1], v[2]
    r0, r1, r2 = np.asarray(p, float) - data.geom_xpos[g]
    return v[3:] + np.array([w1 * r2 - w2 * r1, w2 * r0 - w0 * r2, w0 * r1 - w1 * r0])   # w x r as np.cross takes it
                                                                                       # (its 10 us of overhead: 1 us)
