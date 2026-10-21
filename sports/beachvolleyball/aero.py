"""The air loads of a flying implement (sports/_kit/aero.py's copy), applied each physics step through MjData.xfrc_applied.

A model maps the implement's velocity relative to the air and its orientation to a force and a torque about its centre
of mass (world frame). The coefficients are data (a sport's sport.toml [spec]); nothing here knows a sport.

  Disc     lift and drag against the angle of attack: lift linear up to the stall angle, a flat plate's normal force
           beyond it (the shape of the wind-tunnel curves of Seo 2026). The force acts at the centre of mass: the spin
           holds the attitude (gyroscopic approximation, no pitching moment).
  Slender  a crossflow normal force at the centre of pressure, a distance behind the centre of mass, plus axial drag
           and pitch damping (the javelin of Best & Bartlett 1987): the nose turns down along the trajectory.
  Ball     quadratic drag on the velocity relative to the air.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RHO = 1.2                                   # air density, kg/m^3
ZERO = (np.zeros(3), np.zeros(3))


@dataclass(frozen=True)
class Disc:
    diameter: float                         # m
    cl_per_rad: float = 1.7                 # attached flow: CL = cl_per_rad * a
    stall_deg: float = 29.0
    cd0: float = 0.06                       # attached flow: CD = cd0 + cd_per_rad2 * a^2
    cd_per_rad2: float = 0.8
    cn_stalled: float = 1.1                 # stalled: normal force CN = cn_stalled * sin a
    normal_axis: int = 2                    # the body axis of the disc's normal

    def coefficients(self, a: float) -> tuple[float, float]:
        """(CL, CD) at the angle of attack a (rad, signed: + = the leading edge up)."""
        b = abs(a)
        if b < math.radians(self.stall_deg):
            return math.copysign(self.cl_per_rad * b, a), self.cd0 + self.cd_per_rad2 * b * b
        cn = self.cn_stalled * math.sin(b)
        return math.copysign(cn * math.cos(b), a), self.cd0 + cn * math.sin(b)

    def load(self, u, rot, omega):
        speed = float(np.linalg.norm(u))
        if speed < 1e-6:
            return ZERO
        uh, n = u / speed, rot[:, self.normal_axis]
        a = math.asin(max(-1.0, min(1.0, -float(uh @ n))))
        cl, cd = self.coefficients(a)
        lift = n - (n @ uh) * uh
        ln = float(np.linalg.norm(lift))
        q = 0.5 * RHO * speed * speed * math.pi * self.diameter ** 2 / 4
        force = q * (-cd * uh + (cl * lift / ln if ln > 1e-9 else 0.0))
        return force, np.zeros(3)


@dataclass(frozen=True)
class Slender:
    length: float                           # m
    diameter: float                         # m (largest)
    cp_behind_cg_m: float                   # centre of pressure behind the centre of mass
    k_lift: float = 0.03                    # crossflow normal force: CN = k_lift sin a cos a + k_cross sin^2 a
    k_cross: float = 0.7
    k_axial: float = 0.35                   # axial drag on an effective area 12 x the frontal area
    k_damp: float = 0.6                     # pitch damping
    axis: int = 0                           # the body axis from tail to tip

    def load(self, u, rot, omega):
        speed = float(np.linalg.norm(u))
        if speed < 1e-6:
            return ZERO
        e = rot[:, self.axis]
        ua = float(u @ e)
        cross = u - ua * e
        s, c = float(np.linalg.norm(cross)) / speed, ua / speed
        q = 0.5 * RHO * speed * speed
        side = self.length * self.diameter
        normal = q * side * (self.k_lift * s * c + self.k_cross * s * s)
        f_n = -normal * cross / (s * speed) if s > 1e-9 else np.zeros(3)
        f_a = -q * 12 * math.pi * self.diameter ** 2 / 4 * self.k_axial * c * abs(c) * e
        w_perp = omega - float(omega @ e) * e
        damp = -q * side * self.k_damp * self.length ** 3 / (8 * max(speed, 1.0)) * w_perp
        return f_n + f_a, np.cross(-self.cp_behind_cg_m * e, f_n) + damp


@dataclass(frozen=True)
class Ball:
    diameter: float                         # m
    cd: float = 0.47

    def load(self, u, rot, omega):
        speed = float(np.linalg.norm(u))
        return -0.5 * RHO * self.cd * math.pi * self.diameter ** 2 / 4 * speed * u, np.zeros(3)


def apply(model, data, body: int, aero, wind) -> None:
    """Set the air load of free body `body` (its frame at its centre of mass) for the next step."""
    dof = model.jnt_dofadr[model.body_jntadr[body]]
    rot = data.xmat[body].reshape(3, 3)
    force, torque = aero.load(data.qvel[dof:dof + 3] - wind, rot, rot @ data.qvel[dof + 3:dof + 6])
    data.xfrc_applied[body, :3] = force
    data.xfrc_applied[body, 3:] = torque
