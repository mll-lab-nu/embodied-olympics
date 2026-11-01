"""stuntcar: the underbody suction fan (10-18, replica stunts; review-notes handoff/stunt_refvideo_zh.md and the internal
page :8042/stuntcar/refvideo/ section 6). Every number is an estimate unless marked "read": the maker published only
"a fan suction system on the bottom of the car that can pull up to 2 G's" and the HUD showed the downforce (kg).

Model (one control step, dt):
  gap      rays from points on the floor pan (body z = -0.26 m: the hull's underside) along the underbody normal (body
           -z) to the nearest world surface (geom group 0: floor, decks, the wave wall). A sliding skirt follows the
           surface down to SKIRT_REACH below the floor pan; where the surface is farther the skirt leaks the extra gap.
           Leak gap per perimeter point = GAP0 + max(0, ray - SKIRT_REACH); the leak area = perimeter x mean gap.
  limit    the fan can hold a pressure difference dp only while its power covers the leak: P*eta = dp * Q,
           Q = Cd * A_leak * sqrt(2 dp / rho)  ->  dp_P = (P eta / (Cd A_leak sqrt(2 / rho)))^(2/3), capped by the fan's
           static pressure DP_MAX. D_max(P, gap) = AREA * min(dp_P, DP_MAX).
  lag      the fan's set point follows the command (kgf) with a first-order lag (TAU_UP rising, TAU_DOWN falling);
           the suction actually on the car is min(lagged set point, D_max(P_MAX, gap)) (a leak collapses it at once:
           this is what makes a release possible)
  force    D along the underbody normal (body -z: towards the surface under the floor pan), at the floor-pan centre
  power    P = dp Q / eta for the downforce held (W); energy integrated (J)

Check (read off the launch HUD, S1): 4,664-4,709 kg held for ~11 s inverted at 170 deg; "2 G" at 2,350 kg; the model's
D_max at the sealed gap is 4,980 kgf (DP_MAX 7.5 kPa x 6.5 m^2) with ~70 kW drawn at 4,700 kgf.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

G = 9.81
RHO = 1.2
FAN = dict(
    P_MAX=80e3,       # W, fan electric power cap (11-01: Tesla, L. Moravy, Hagerty 2026-10-16: "four fans... each maybe
                      # 20 kilowatts"; was 100 kW est. from the leak flow)
    ETA=0.5,          # fan + duct efficiency (est.)
    AREA=6.5,         # m^2 effective suction area (est.: 4.4 x 1.98 m floor x 0.75)
    PERIM=11.6,       # m skirt perimeter (est.: 2 x (4.0 + 1.8))
    CD=0.6,           # leak discharge coefficient (est., sharp-edged slot)
    GAP0=0.006,       # m residual skirt leak gap when sealed (est. 5-10 mm)
    SKIRT_REACH=0.30,  # m the skirt follows the surface this far below the floor pan (est.: ride height 0.22 m + the
                       # 0.1-0.27 m arch of a 4.4 m car on an R 9 m concave wall)
    DP_MAX=7.5e3,     # Pa fan static pressure limit (est.: 46 kN / 6.5 m^2 = 7.1 kPa held in the video)
    TAU_UP=0.40,      # s set point lag, rising (est. 0.3-0.5 s)
    TAU_DOWN=0.30,    # s set point lag, falling (est.)
    RAY_MAX=2.0,      # m a ray longer than this sees no surface
    Z_PAN=-0.26,      # m the floor pan (body frame: the hull box's underside)
)
# perimeter ray points (body x, y) on the floor pan; the centre ray reports the gap under the car's middle
RAY_XY = [(x, y) for x in (-1.9, -0.95, 0.0, 0.95, 1.9) for y in (-0.85, 0.85)] + [(-1.9, 0.0), (1.9, 0.0)]
CENTRE = (0.0, 0.0)


def dp_power(P, leak_area, p=FAN):
    """The pressure difference (Pa) the fan's power P can hold against a leak area (m^2)."""
    if leak_area <= 0:
        return p["DP_MAX"]
    k = p["CD"] * leak_area * math.sqrt(2.0 / RHO)
    return (P * p["ETA"] / k) ** (2.0 / 3.0)


def d_max(P, gap_mean, p=FAN):
    """D_max(P, gap) in N: the most downforce the fan can hold at power P with a mean leak gap (m)."""
    return p["AREA"] * min(p["DP_MAX"], dp_power(P, p["PERIM"] * gap_mean, p))


def power_for(D, gap_mean, p=FAN):
    """Electric power (W) to hold downforce D (N) at a mean leak gap."""
    if D <= 0:
        return 0.0
    dp = D / p["AREA"]
    Q = p["CD"] * p["PERIM"] * gap_mean * math.sqrt(2 * dp / RHO)
    return dp * Q / p["ETA"]


class Fan:
    """The car's suction fan. command(kgf) sets the set point; update(model, data, dt) returns (force_body, point_body)
    for this control step (or None when off and decayed)."""

    def __init__(self, car_body, params=None):
        self.p = dict(FAN if params is None else params)
        self.bid = car_body
        self.cmd_N = 0.0
        self.set_N = 0.0          # the lagged set point
        self.D = 0.0              # the suction on the car now (N)
        self.P = 0.0              # power drawn (W)
        self.E = 0.0              # energy (J)
        self.gap = self.p["RAY_MAX"]
        self.gap_centre = self.p["RAY_MAX"]
        self.dmax = 0.0
        self.normal = np.array([0.0, 0.0, 1.0])
        self._gg = np.array([1, 0, 0, 0, 0, 0], np.uint8)   # world surfaces only (car geoms are groups 1 and 3)
        self._gid = np.array([-1], np.int32)

    def command(self, kgf):
        self.cmd_N = max(0.0, float(kgf)) * G

    def rays(self, m, d):
        """Ray lengths (m) from the floor-pan points along body -z; RAY_MAX where nothing is hit."""
        R = d.xmat[self.bid].reshape(3, 3)
        o = d.xpos[self.bid]
        v = -R[:, 2].copy()
        out = []
        for x, y in RAY_XY + [CENTRE]:
            pnt = o + R @ np.array([x, y, self.p["Z_PAN"]])
            r = mujoco.mj_ray(m, d, pnt, v, self._gg, 1, -1, self._gid)
            out.append(self.p["RAY_MAX"] if r < 0 or r > self.p["RAY_MAX"] else float(r))
        return out

    def update(self, m, d, dt):
        p = self.p
        rs = self.rays(m, d)
        per = rs[:-1]
        self.gap_centre = rs[-1]
        self.gap = float(np.mean([p["GAP0"] + max(0.0, r - p["SKIRT_REACH"]) for r in per]))
        tau = p["TAU_UP"] if self.cmd_N > self.set_N else p["TAU_DOWN"]
        self.set_N += (self.cmd_N - self.set_N) * (1.0 - math.exp(-dt / tau))
        self.dmax = d_max(p["P_MAX"], self.gap, p)
        self.D = min(self.set_N, self.dmax) if self.set_N > 1.0 else 0.0
        self.P = power_for(self.D, self.gap, p)
        self.E += self.P * dt
        R = d.xmat[self.bid].reshape(3, 3)
        self.normal = R[:, 2].copy()
        if self.D <= 0.0:
            return None
        return np.array([0.0, 0.0, -self.D]), np.array([0.0, 0.0, p["Z_PAN"]])

    def obs(self):
        return dict(fan_cmd_kg=round(self.cmd_N / G, 1), fan_set_kg=round(self.set_N / G, 1), downforce_kg=round(self.D / G, 1),
                    fan_power_kW=round(self.P / 1e3, 2), fan_energy_kJ=round(self.E / 1e3, 1), gap_m=round(self.gap, 4),
                    gap_centre_m=round(self.gap_centre, 3), fan_dmax_kg=round(self.dmax / G, 1),
                    underbody_normal=[round(float(v), 4) for v in self.normal])
