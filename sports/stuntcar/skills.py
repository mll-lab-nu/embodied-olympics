"""stuntcar: the platform's skills (the high level, Agent as Athlete). One Platform per seat and run turns the
current skill requests into the low-level command every control step: wheel torques and the ten nozzle throttles.

Skills (the high level's acts; they combine, a new request of a kind replaces the old one of that kind):
  drive     {speed}: wheels: the speed on the ground (traction control, slip <= 2 m/s; speed 0 = brake at ~0.6 g);
            in the air the wheels spin with the car's speed (so that they touch down rolling)
  boost     {duration, throttle}: the lift nozzles at throttle for duration seconds (attitude held by the couples)
  attitude  {roll_deg, pitch_deg}: the attitude held in the air (default level: roll 0, pitch -1 deg)
  roll      {turns, duration}: a roll of `turns` full turns (sign = direction) along a minimum-jerk profile
  land      {sink, decel}: the landing law: from now on, while descending, the lift brakes the fall to reach the surface
            (flat deck or the landing hill, from the course in /spec) at about `sink` m/s, planning the braking at
            `decel` (0.1-1, default 0.4) of the spare lift acceleration (lower = earlier and gentler); off with sink < 0
  line      {y}: in the air the lift is banked (<= 12 deg) towards the lateral line y and the front yaw nozzles hold
            the heading (default 0; off with y = null); its throttle caps the yaw nozzles
  main      {duration, throttle}: the rear main thruster
  cut       {}: every nozzle off, every skill above except drive cancelled
Every nozzle skill (boost, attitude, roll, land, line, main) also takes throttle (0-1, default 1: the most the platform
may open the nozzles for it; the closed loop works within it) and air_kg (default 0 = no budget: the skill stops once it
has used that much air; the platform attributes the air used each step to the skills by their share of the openings).
On the ground with a line set, drive steers the front wheels to the line.
The platform's controllers use only what the seat itself sees (its INS estimate and the public spec).
"""
from __future__ import annotations

import math

import numpy as np

import course as CO
import stunt as S

G = S.G
AIR_SKILLS = ("boost", "attitude", "roll", "land", "line", "main")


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


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4, 60 * s - 180 * s ** 2 + 120 * s ** 3


class Platform:
    WN, ZETA = 5.0, 0.9
    TX_MAX = 22e3
    KP_Y, KD_Y, WN_YAW = 1.2, 2.2, 3.0
    BANK_MAX = math.radians(12.0)    # the line's bank limit
    LEAD = 0.08
    AD_FRAC = 0.4

    def __init__(self, spec):
        self.spec = spec
        self.level = spec["level"]
        self.course = spec["course"]
        car = spec["car"]
        self.m_dry = car["m_dry"]
        self.Ix, self.Iy, self.Iz = car["I_dry"]
        self.r = car["r_wheel"]
        self.h_rest = car["h_cg"]
        self.Tw = car["T_wheel_max"]
        self.drv = np.array(car.get("driven", (1, 1, 1, 1)), float) * (4.0 / max(sum(car.get("driven", (1, 1, 1, 1))), 1))   # rear-wheel drive (11-01): the four-wheel torque on the driven wheels
        noz = spec["nozzles"]
        self.F = np.array([n["thrust_100bar_N"] for n in noz])
        pos = np.array([n["pos"] for n in noz])
        dirs = np.array([n["dir"] for n in noz])
        g = spec["groups"]
        # 10-17 official layout: the four corner nozzles carry lift, roll (left-right) and pitch (front-rear); the two
        # front yaw nozzles turn the car (a side force comes with them); the line is held by banking the lift
        self.LIFT, self.YAW, self.MAIN = g["lift"], g["yaw"], g["main"]
        self.VERT = list(self.LIFT)
        self.A = np.array([self.F[k] * np.array([dirs[k][2], pos[k][1] * dirs[k][2], -pos[k][0] * dirs[k][2]])
                           for k in self.VERT]).T
        self.yaw_arm = {k: float(pos[k][0] * dirs[k][1] - pos[k][1] * dirs[k][0]) for k in self.YAW}   # Mz per N
        self.F_lift = float(self.F[self.LIFT].sum())
        self.At_lift = sum(math.pi * (noz[k]["throat_d_m"] / 2) ** 2 for k in self.LIFT)
        self.At = np.array([math.pi * (n["throat_d_m"] / 2) ** 2 for n in noz])
        gas = spec["gas"]
        self.p_reg, self.supply_area = gas["regulator_bar"] * 1e5, gas["supply_area_m2"]
        self.reset()

    def reset(self):
        self.speed = None
        self.boost = None            # (t_end, throttle)
        self.att = (0.0, math.radians(-1.0))
        self.roll_prof = None        # (t0, duration, angle)
        self.roll_base = 0.0
        self.land_sink = None
        self.ad_frac = self.AD_FRAC
        self.line_y = 0.0
        self.main = None
        self.roll_acc = 0.0
        self.t_prev = None
        # the athlete's authority (10-17): a throttle cap and an optional air budget per nozzle skill
        self.cap = {k: 1.0 for k in AIR_SKILLS}
        self.budget = {k: None for k in AIR_SKILLS}
        self.used = {k: 0.0 for k in AIR_SKILLS}
        self.att_on = True
        self.prev_air = None
        self.prev_share = None

    # ------------------------------------------------------------------ requests
    def request(self, cmd, t):
        k = cmd["type"]
        if k in AIR_SKILLS:
            self.cap[k] = float(cmd.get("throttle", 1.0))
            b = float(cmd.get("air_kg", 0.0) or 0.0)
            self.budget[k] = b if b > 0 else None
            self.used[k] = 0.0
            if k == "attitude":
                self.att_on = True
        if k == "drive":
            self.speed = float(cmd["speed"])
        elif k == "boost":
            self.boost = (t + float(cmd["duration"]), 1.0)
        elif k == "attitude":
            self.att = (math.radians(float(cmd["roll_deg"])), math.radians(float(cmd["pitch_deg"])))
            self.roll_base = self.att[0] + 2 * math.pi * round((self.roll_acc - self.att[0]) / (2 * math.pi))
            self.roll_prof = None
        elif k == "roll":
            self.roll_prof = (t, float(cmd["duration"]), 2 * math.pi * float(cmd["turns"]))
            self.roll_base = 2 * math.pi * round(self.roll_acc / (2 * math.pi))
        elif k == "land":
            s = float(cmd["sink"])
            self.land_sink = None if s < 0 else s
            self.ad_frac = float(cmd.get("decel", self.AD_FRAC))
        elif k == "line":
            self.line_y = None if cmd.get("y") is None else float(cmd["y"])
        elif k == "main":
            self.main = (t + float(cmd["duration"]), 1.0)
        elif k == "cut":
            self.boost = self.main = self.roll_prof = None
            self.land_sink = None

    # ------------------------------------------------------------------ helpers
    def supply_scale(self, p_tank):
        if p_tank <= 3e5:
            return 0.0
        sc = min(1.0, p_tank / self.p_reg)
        T = 293.0 * 0.85
        supply = p_tank * self.supply_area * S.GAM_FN / math.sqrt(S.R_AIR * T)
        demand = self.At_lift * self.p_reg / (math.sqrt(S.R_AIR * T) / S.GAM_FN)
        return min(sc, supply / max(demand, 1e-9))

    def ground(self, x):
        return CO.obstacle_height(self.course, x)

    # ------------------------------------------------------------------ the command
    def command(self, ins, t):
        """ins: the seat's INS estimate (sport observation `ins`); returns (nozzle throttles[10], wheel torques[4],
        front steering angle)."""
        dt = DT if self.t_prev is None else max(t - self.t_prev, 0.0)
        self.t_prev = t
        q = np.array(ins["quat"])
        R = quat_mat(q)
        x, y, z = ins["pos"]
        vx, vy, vz = ins["vel"]
        om = np.array(ins["omega"])
        tyres = ins["tyre_contact"]
        air = not any(tyres)
        m = self.m_dry + ins["air_kg"]
        p = ins["tank_bar"] * 1e5
        self.roll_acc += float(om[0]) * dt
        self._account(ins["air_kg"])
        u = np.zeros(len(self.F))
        # wheels
        w = np.array(ins["wheel_omega"])
        if air:
            wheels = np.clip(60.0 * (vx / self.r - w), -400, 400)
        elif self.speed is None:
            wheels = np.zeros(4)
        elif self.speed <= 0.05:
            Tb = 0.6 * m * G * self.r / 4
            wheels = np.clip(900.0 * (max(vx - 2.0, 0.0) / self.r - w), -Tb, Tb)
        else:
            dv = float(np.clip(self.speed - vx, -1.0, 2.0))
            wheels = np.clip(900.0 * ((vx + dv) / self.r - w), -self.Tw, self.Tw)
        boosting = self.boost is not None and t < self.boost[0]
        if self.main is not None and t < self.main[0]:
            u[self.MAIN] = self.cap["main"]
        steer = 0.0
        if not air and self.line_y is not None and vx > 3.0:
            # on the ground the line is held by steering: aim the heading at the line, damp the yaw rate
            psi_g = math.atan2(R[1, 0], R[0, 0])
            psi_d = float(np.clip(0.08 * (self.line_y - y) - 0.5 * vy / vx, -0.08, 0.08))
            steer = float(np.clip(1.2 * (psi_d - psi_g) - 0.1 * float(om[2]), -0.1, 0.1))
        if not air and not boosting:
            return u, np.clip(wheels * self.drv, -self.Tw, self.Tw), steer
        # attitude
        pitch_up = math.asin(max(-1.0, min(1.0, R[2, 0])))
        bank = 0.0
        if self.line_y is not None and self.roll_prof is None and R[2, 2] > 0.5:
            # the line: bank the lift towards it (a positive roll tilts the lift to -y)
            ay = -self.KP_Y * (y - self.line_y) - self.KD_Y * vy
            bank = -float(np.clip(math.atan2(ay, G), -self.BANK_MAX, self.BANK_MAX))
        roll_ref, rr, ra = self.roll_base + self.att[0] + bank, 0.0, 0.0
        flipping = False
        if self.roll_prof is not None:
            t0, dur, ang = self.roll_prof
            s, ds, dds = min_jerk((t - t0) / dur)
            roll_ref, rr, ra = self.roll_base + ang * s, ang * ds / dur, ang * dds / dur ** 2
            flipping = t <= t0 + dur + 0.05
        wn, ze = self.WN, self.ZETA
        tx = self.Ix * (ra + wn * wn * (roll_ref - self.roll_acc) + 2 * ze * wn * (rr - om[0]))
        tx = float(np.clip(tx, -self.TX_MAX, self.TX_MAX))
        if not self.att_on:
            tx = 0.0
        pitch_ref = self.att[1]
        beta = 0.0
        if any(j["hill"] for j in self.course["jumps"]) and vz < 0:
            imp = self.predict_impact(x, z, vx, vz)
            if imp is not None:
                beta = imp[2]
                if imp[0] < 0.9:
                    pitch_ref = -beta
        ty = self.Iy * (-wn * wn * (pitch_ref - pitch_up) - 2 * ze * wn * om[1]) if self.att_on else 0.0
        fz = 0.0
        if boosting:
            fz = self.boost[1] * self.F_lift
        elif self.land_sink is not None and vz < 0:
            F_av = self.F_lift * self.supply_scale(p)
            a_d = max(self.ad_frac * (F_av / m - G), 0.5)
            tilt = max(R[2, 2], 0.3)
            xa = x + vx * self.LEAD
            b = CO.slope(self.course, xa)
            v_rel = vz + vx * math.tan(b)
            h = z + v_rel * self.LEAD - self.h_rest - 0.15 - (self.ground(xa) if b > 0 else self.ground(x + vx * (0.3 + self.LEAD)))
            v_ref = -(self.land_sink + math.sqrt(2 * a_d * max(h, 0.0)))
            if v_rel < v_ref + 0.2:
                fz = max(m * (G + a_d + 8.0 * (v_ref - v_rel)) / tilt, 0.0)
        pure = flipping and fz == 0.0
        owner = "boost" if boosting else "land" if fz > 0 else "roll" if flipping else "attitude"
        sc = self.supply_scale(p)
        if sc > 0:
            W = np.diag([1 / 2e3 if pure else 1 / 2e4, 1 / 2e3, 1 / 2e3])
            A = self.A * sc
            n = A.shape[1]
            Aw = np.vstack([W @ A, 0.005 * np.eye(n)])
            bw = np.concatenate([W @ np.array([fz, tx, ty]), np.zeros(n)])
            u[self.VERT] = nnls_box(Aw, bw, ub=self.cap[owner])
            # heading (only near upright): the yaw nozzle on the side the nose must turn away from
            if self.line_y is not None and R[2, 2] > 0.5:
                psi = math.atan2(R[1, 0], R[0, 0])
                tz = self.Iz * (-self.WN_YAW ** 2 * psi - 2 * 0.9 * self.WN_YAW * float(om[2]))
                for k in self.YAW:
                    arm = self.yaw_arm[k] * self.F[k] * sc
                    if arm * tz > 0:
                        u[k] = float(np.clip(tz / arm, 0.0, self.cap["line"]))
        self._remember(u, owner)
        return u, np.clip(wheels * self.drv, -self.Tw, self.Tw), steer

    # ------------------------------------------------------------------ air per skill
    def _remember(self, u, owner):
        """The command's flow shares (opening x throat area) by skill, for the next step's air accounting."""
        a = np.asarray(u) * self.At
        tot = float(a.sum())
        if tot <= 0:
            self.prev_share = None
            return
        sh = {owner: float(a[self.VERT].sum()) / tot, "line": float(a[self.YAW].sum()) / tot,
              "main": float(a[self.MAIN].sum()) / tot}
        self.prev_share = sh

    def _account(self, air_kg):
        """Attribute the air used since the last step to the skills that opened the nozzles; a skill that has used its
        budget stops (boost, roll, land, line, main end; attitude stops holding)."""
        if self.prev_air is not None and self.prev_share is not None:
            dm = max(self.prev_air - air_kg, 0.0)
            for k, f in self.prev_share.items():
                if k in self.used:
                    self.used[k] += dm * f
        self.prev_air = air_kg
        for k, b in self.budget.items():
            if b is not None and self.used[k] >= b:
                self.budget[k] = None
                if k == "boost":
                    self.boost = None
                elif k == "roll":
                    self.roll_prof = None
                    self.roll_base = self.roll_acc - self.att[0]
                elif k == "land":
                    self.land_sink = None
                elif k == "line":
                    self.line_y = None
                elif k == "main":
                    self.main = None
                elif k == "attitude":
                    self.att_on = False

    def predict_impact(self, x, z, vx, vz, dt=0.02, t_max=3.0):
        t = 0.0
        while t < t_max:
            t += dt
            xt, zt = x + vx * t, z + vz * t - 0.5 * G * t * t
            if zt - self.h_rest - 0.15 <= self.ground(xt):
                b = CO.slope(self.course, xt)
                return t, xt, b, vx * math.sin(b) + (vz - G * t) * math.cos(b)
        return None


DT = S.DT


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
