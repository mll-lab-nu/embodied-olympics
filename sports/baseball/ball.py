"""The ball (OBR 3.01) in flight and off the bat.

Flight: the world applies drag and Magnus lift every physics step (aero), with the spin decaying in the air; the
ground, the fence, the net and the robots meet the ball in MuJoCo. Off the bat: a rigid-body impulse (impact) between
the ball and the bat as two free bodies (in a collision of about a millisecond the hands do not matter: the bat acts as
if free, and its welds pass the reaction to the arms afterwards), with the bat's coefficient of restitution falling off
from the sweet spot along the barrel and Coulomb friction (spin off the bat). The constants of the flight are the
legacy baseball simulator's (drag 0.35, the lift curve, 30 s spin decay).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

MASS, RADIUS = 0.145, 0.0368                     # OBR 3.01: 5-5.25 oz, 9-9.25 in around
RHO, CD, SPIN_TAU = 1.19, 0.35, 30.0             # air density (25 C, sea level), drag coefficient, spin decay (s)
AREA = math.pi * RADIUS ** 2
K_DRAG = 0.5 * RHO * CD * AREA                   # N per (m/s)^2
K_LIFT = 0.5 * RHO * AREA
INERTIA = 0.4 * MASS * RADIUS ** 2               # a solid sphere (the ball's cork and yarn: close to it)
E0, E_K, E_MIN, MU = 0.50, 4.0, 0.10, 0.5        # the bat's COR at the sweet spot, its fall-off (1/m^2), floor; friction
GRASS_K = 2.0                                    # 1/s: the grass's drag on a ball on the ground, per m/s of its speed
                                                 # (a machine ground ball at 112.6 km/h reaches 30.5 m in 1.77-2.08 s on
                                                 # a tall fescue infield, K-State 2017: 0-4 by the unreported launch)


def c_lift(s):
    """The lift coefficient at spin factor s = r w / v (legacy simulator; s a number or an array)."""
    return np.where(s < 0.1, 1.5 * s, 0.09 + 0.6 * s)


def aero(v: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The air's force (N) and torque (N m) on the ball at velocity v and spin w (world frame)."""
    sp, wm = float(np.linalg.norm(v)), float(np.linalg.norm(w))
    f = -K_DRAG * sp * v
    if sp > 1e-9 and wm > 1e-9:
        f = f + K_LIFT * c_lift(RADIUS * wm / sp) * sp / wm * np.cross(w, v)
    return f, -INERTIA / SPIN_TAU * w


def fly_to_x(p, v, w=(0.0, 0.0, 0.0), x_stop: float = 0.0, h: float = 0.001, t_max: float = 3.0):
    """The ball's flight (gravity, drag, lift; the spin decaying) from p with velocity v and spin w until its x falls
    to x_stop: (time, position, velocity) there, linearly interpolated; None if it lands first or takes longer."""
    p, v, w = (np.array(x, float) for x in (p, v, w))
    g = np.array([0.0, 0.0, -9.81])
    t = 0.0
    while t < t_max:
        f, _ = aero(v, w)
        a = g + f / MASS
        p1, v1 = p + h * v + 0.5 * h * h * a, v + h * a
        if p1[0] <= x_stop < p[0]:
            s = (p[0] - x_stop) / (p[0] - p1[0])
            return t + s * h, p + s * (p1 - p), v + s * (v1 - v)
        if p1[2] < RADIUS:
            return None
        p, v, t = p1, v1, t + h
        w = w * math.exp(-h / SPIN_TAU)
    return None


def track(p, v, w=(0.0, 0.0, 0.0), x_end: float = -0.5, h: float = 0.002, t_max: float = 2.0) -> np.ndarray:
    """The ball's predicted flight (gravity, drag, lift) from p with velocity v and spin w until its x is below x_end
    or it lands: rows [tau, x, y, z]."""
    p, v, w = (np.array(x, float) for x in (p, v, w))
    g = np.array([0.0, 0.0, -9.81])
    out, t = [(0.0, *p)], 0.0
    while t < t_max and p[0] > x_end and p[2] > RADIUS:
        f, _ = aero(v, w)
        a = g + f / MASS
        p, v, t = p + h * v + 0.5 * h * h * a, v + h * a, t + h
        out.append((t, *p))
    return np.asarray(out)


def cor(s: float, sweet: float) -> float:
    """The bat's coefficient of restitution at s m from the knob, the sweet spot `sweet` m from it."""
    return max(E_MIN, E0 - E_K * (s - sweet) ** 2)


def _jac(m, d, body: int, point: np.ndarray) -> np.ndarray:
    jp = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jp, None, point, body)
    return jp


def impact(m, d, ball: int, bat: int, point: np.ndarray, n: np.ndarray, e: float, mu: float = MU) -> np.ndarray | None:
    """The impulse (N s, on the ball) of the ball meeting the bat at `point` (world), n the unit normal from the bat
    to the ball; applied to both bodies' velocities (d.qvel), None if they are not approaching. The collision matrix
    from the bodies' Jacobians and the mass matrix (mj_solveM): their translation and rotation, whatever their frames;
    normal restitution e; tangential impulse that stops the sliding if it lies within the friction cone, else sliding
    friction mu along the initial slip."""
    Jb, JB = _jac(m, d, ball, point), _jac(m, d, bat, point)
    u = (Jb - JB) @ d.qvel                         # the ball's point relative to the bat's
    un = float(u @ n)
    if un >= 0.0:
        return None
    J = Jb - JB
    X = np.zeros((3, m.nv))
    mujoco.mj_solveM(m, d, X, J)                   # row i: M^-1 J[i]^T
    K = J @ X.T                                    # 3 x 3: velocity change at the point per unit impulse
    target = -e * un * n                           # sticking: no tangential slip after, the normal reversed
    P = np.linalg.solve(K, target - u)
    pn = float(P @ n)
    pt = P - pn * n
    if np.linalg.norm(pt) > mu * pn:
        ut = u - un * n
        t = ut / max(np.linalg.norm(ut), 1e-12)
        dirn = n - mu * t
        pn = -(1.0 + e) * un / float(n @ K @ dirn)
        P = pn * dirn
    d.qvel[:] += X.T @ P
    return P
