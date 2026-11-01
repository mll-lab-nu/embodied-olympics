"""stuntcar's low-level toolkit library (seat/toolkit.toml tool `car_model`; in the seat at /opt/ro/lib/stunt_lib.py).

Models and numerics only, built from the public game spec (/spec: car, nozzles, groups, gas, course): what a robotics
engineer would have on the bench. It contains no control law: the landing law, the attitude and roll tracking, the
lateral loop and the wheel control are the skill the player develops (sport.toml [modes.low] develop).

    car = Car(spec)                         # spec: the game spec's stunt part (the low-level seat's /spec)
    car.A, car.yaw_arm                      # corner nozzles -> [Fz, Mx, My] per unit opening; yaw nozzles -> Mz
    car.supply_scale(p_tank_pa)             # the share of the published lift the tank can feed at that pressure
    car.surface(x), car.slope(x)            # the riding surface's height (parked vehicles included) and downhill slope
    car.impact(x, z, vx, vz)                # ballistic touchdown: (t, x, slope, normal speed) or None
    nnls_box(A, b, ub)                      # min ||A u - b|| with 0 <= u <= ub (a small allocator)
    min_jerk(s), quat_mat(q)                # a minimum-jerk profile (value, rate, acceleration) and a rotation matrix
Standard library + numpy; deterministic."""

from __future__ import annotations

import math

import numpy as np

G = 9.81
GAM_FN = math.sqrt(1.4) * (2 / 2.4) ** (2.4 / 0.8)     # the choked-flow function of air (gamma 1.4)
R_AIR = 296.8                # the gas constant of the medium: nitrogen (11-01; was air, 287.05)


def quat_mat(q):
    """The rotation matrix (body -> world) of a unit quaternion [w, x, y, z]."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def min_jerk(s):
    """(value, d/ds, d2/ds2) of the minimum-jerk profile 10 s^3 - 15 s^4 + 6 s^5 on [0, 1] (clamped)."""
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4, 60 * s - 180 * s ** 2 + 120 * s ** 3


def nnls_box(A, b, iters=60, ub=1.0):
    """min ||A u - b||^2 for 0 <= u <= ub by projected coordinate descent (small problems, deterministic)."""
    n = A.shape[1]
    u = np.zeros(n)
    AtA = A.T @ A
    Atb = A.T @ b
    for _ in range(iters):
        for j in range(n):
            if AtA[j, j] <= 0:
                continue
            r = Atb[j] - AtA[j] @ u + AtA[j, j] * u[j]
            u[j] = min(ub, max(0.0, r / AtA[j, j]))
    return u


class Car:
    """The car and its course from the public spec: masses, inertia, nozzle geometry, the tank's supply model."""

    def __init__(self, spec):
        sp = spec.get("stunt") or spec
        self.spec, self.course = sp, sp["course"]
        car = sp["car"]
        self.m_dry = car["m_dry"]
        self.Ix, self.Iy, self.Iz = car["I_dry"]
        self.r = car["r_wheel"]
        self.h_rest = car["h_cg"]
        self.Tw = car["T_wheel_max"]
        self.drv = np.array(car.get("driven", (1, 1, 1, 1)), float) * (4.0 / max(sum(car.get("driven", (1, 1, 1, 1))), 1))   # rear-wheel drive (11-01): the four-wheel torque on the driven wheels
        noz = sp["nozzles"]
        self.F = np.array([n["thrust_100bar_N"] for n in noz])
        pos = np.array([n["pos"] for n in noz])
        dirs = np.array([n["dir"] for n in noz])
        g = sp["groups"]
        self.LIFT, self.YAW, self.MAIN = g["lift"], g["yaw"], g["main"]
        self.VERT = list(self.LIFT)
        # per unit opening at 100 bar: vertical force, roll moment, pitch moment (body axes) of the vertical nozzles
        self.A = np.array([self.F[k] * np.array([dirs[k][2], pos[k][1] * dirs[k][2], -pos[k][0] * dirs[k][2]])
                           for k in self.VERT]).T
        # yaw moment per unit opening of the front yaw nozzles (each also pushes the nose sideways)
        self.yaw_arm = {k: float(self.F[k] * (pos[k][0] * dirs[k][1] - pos[k][1] * dirs[k][0])) for k in self.YAW}
        self.F_lift = float(self.F[self.LIFT].sum())
        self.At = np.array([math.pi * (n["throat_d_m"] / 2) ** 2 for n in noz])
        self.At_lift = float(self.At[self.LIFT].sum())
        gas = sp["gas"]
        self.p_reg, self.supply_area = gas["regulator_bar"] * 1e5, gas["supply_area_m2"]
        self.n = len(noz)

    def supply_scale(self, p_tank):
        """The share of the published lift the tank can feed (the regulator's set point, then the choked supply
        valves at tank pressure), 0 below 3 bar."""
        if p_tank <= 3e5:
            return 0.0
        sc = min(1.0, p_tank / self.p_reg)
        T = 293.0 * 0.85
        supply = p_tank * self.supply_area * GAM_FN / math.sqrt(R_AIR * T)
        demand = self.At_lift * self.p_reg / (math.sqrt(R_AIR * T) / GAM_FN)
        return min(sc, supply / max(demand, 1e-9))

    def ground(self, x):
        """The riding surface's height at x: kickers and landing hills (the floor elsewhere), parked vehicles excluded."""
        for j in self.course["jumps"]:
            kp = j["kicker"]["pts"]
            if kp and kp[0][0] < x < kp[-1][0]:
                return float(np.interp(x, [p[0] for p in kp], [p[1] for p in kp]))
            hp = j["hill"]
            if hp and hp[0][0] <= x <= hp[-1][0]:
                return float(np.interp(x, [p[0] for p in hp], [p[1] for p in hp]))
        return 0.0

    def surface(self, x, margin=2.5):
        """The highest thing under x: the ground, or a parked vehicle within `margin` of it."""
        h = self.ground(x)
        for j in self.course["jumps"]:
            for v in j["row"]:
                if v["x_min"] - margin < x < v["x_max"] + margin:
                    h = max(h, v["height"])
        return h

    def slope(self, x):
        """The landing hill's downhill slope at x (rad, >= 0; 0 off the hills)."""
        for j in self.course["jumps"]:
            hp = j["hill"]
            if hp and hp[0][0] <= x <= hp[-1][0]:
                d = (self.ground(x - 0.05) - self.ground(x + 0.05)) / 0.1
                return math.atan(max(d, 0.0))
        return 0.0

    def impact(self, x, z, vx, vz, dt=0.02, t_max=3.0):
        """Ballistic touchdown of the centre of gravity (the wheels h_rest + 0.15 m below it): (t, x, slope, normal
        speed) or None within t_max."""
        t = 0.0
        while t < t_max:
            t += dt
            xt, zt = x + vx * t, z + vz * t - 0.5 * G * t * t
            if zt - self.h_rest - 0.15 <= self.surface(xt):
                b = self.slope(xt)
                return t, xt, b, vx * math.sin(b) + (vz - G * t) * math.cos(b)
        return None
