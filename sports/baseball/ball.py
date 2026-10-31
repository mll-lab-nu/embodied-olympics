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
GRASS_K = 0.0                                    # 1/s: the grass's drag on a ball on the ground, per m/s of its speed
                                                 # (none: the turf's rolling friction slows a rolling ball 1.2-1.3
                                                 # m/s^2 at any speed, scene.BOUNCE)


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


def _accel(vx, vy, vz, wx, wy, wz) -> tuple[float, float, float]:
    """The ball's acceleration (gravity and aero's force over MASS) at velocity v and spin w, in floats (the flight
    predictions below: numpy on 3-vectors made them 15 ms each)."""
    sp, wm = math.sqrt(vx * vx + vy * vy + vz * vz), math.sqrt(wx * wx + wy * wy + wz * wz)
    k = -K_DRAG * sp / MASS
    ax, ay, az = k * vx, k * vy, k * vz - 9.81
    if sp > 1e-9 and wm > 1e-9:
        s = RADIUS * wm / sp
        k = K_LIFT * (1.5 * s if s < 0.1 else 0.09 + 0.6 * s) * sp / wm / MASS
        ax, ay, az = ax + k * (wy * vz - wz * vy), ay + k * (wz * vx - wx * vz), az + k * (wx * vy - wy * vx)
    return ax, ay, az


def fly_to_x(p, v, w=(0.0, 0.0, 0.0), x_stop: float = 0.0, h: float = 0.001, t_max: float = 3.0):
    """The ball's flight (gravity, drag, lift; the spin decaying) from p with velocity v and spin w until its x falls
    to x_stop: (time, position, velocity) there, linearly interpolated; None if it lands first or takes longer."""
    (x, y, z), (vx, vy, vz), (wx, wy, wz) = (map(float, u) for u in (p, v, w))
    decay, hh, t = math.exp(-h / SPIN_TAU), 0.5 * h * h, 0.0
    while t < t_max:
        ax, ay, az = _accel(vx, vy, vz, wx, wy, wz)
        x1, y1, z1 = x + h * vx + hh * ax, y + h * vy + hh * ay, z + h * vz + hh * az
        if x1 <= x_stop < x:
            s = (x - x_stop) / (x - x1)
            return (t + s * h, np.array([x + s * (x1 - x), y + s * (y1 - y), z + s * (z1 - z)]),
                    np.array([vx + s * h * ax, vy + s * h * ay, vz + s * h * az]))
        if z1 < RADIUS:
            return None
        x, y, z, vx, vy, vz, t = x1, y1, z1, vx + h * ax, vy + h * ay, vz + h * az, t + h
        wx, wy, wz = wx * decay, wy * decay, wz * decay
    return None


def track(p, v, w=(0.0, 0.0, 0.0), x_end: float = -0.5, h: float = 0.002, t_max: float = 2.0) -> np.ndarray:
    """The ball's predicted flight (gravity, drag, lift) from p with velocity v and spin w until its x is below x_end
    or it lands: rows [tau, x, y, z]."""
    (x, y, z), (vx, vy, vz), (wx, wy, wz) = (map(float, u) for u in (p, v, w))
    out, t, hh = [(0.0, x, y, z)], 0.0, 0.5 * h * h
    while t < t_max and x > x_end and z > RADIUS:
        ax, ay, az = _accel(vx, vy, vz, wx, wy, wz)
        x, y, z = x + h * vx + hh * ax, y + h * vy + hh * ay, z + h * vz + hh * az
        vx, vy, vz, t = vx + h * ax, vy + h * ay, vz + h * az, t + h
        out.append((t, x, y, z))
    return np.asarray(out)


def beyond(p, v, w, centre, dist: float, x_end: float = -0.5, h: float = 0.002, t_max: float = 2.0):
    """track's first point (x, y, z) at least `dist` across from centre (x, y; np.hypot), or None: its steps, stopped
    there (aim_throw's tries flown whole made a fielder's throw 0.3 s of the world's step)."""
    (x, y, z), (vx, vy, vz), (wx, wy, wz) = (map(float, u) for u in (p, v, w))
    cx, cy, t, hh = float(centre[0]), float(centre[1]), 0.0, 0.5 * h * h
    near, far = (dist * (1.0 - 1e-9)) ** 2, (dist * (1.0 + 1e-9)) ** 2   # np.hypot only between (it is within an ulp)
    while True:
        dx, dy = x - cx, y - cy
        d2 = dx * dx + dy * dy
        if d2 >= near and (d2 > far or np.hypot(dx, dy) >= dist):
            return x, y, z
        if not (t < t_max and x > x_end and z > RADIUS):
            return None
        ax, ay, az = _accel(vx, vy, vz, wx, wy, wz)
        x, y, z = x + h * vx + hh * ax, y + h * vy + hh * ay, z + h * vz + hh * az
        vx, vy, vz, t = vx + h * ax, vy + h * ay, vz + h * az, t + h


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
