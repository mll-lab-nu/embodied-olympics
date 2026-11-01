"""stuntcar: the reference-video stunts replicated in the simulation (10-18; user-approved steps A and B). Physics,
course elements, platform skills, and a scripted reference for each stunt. No rules or scoring yet (paused by the user).
Sources: review-notes handoff/stunt_refvideo_zh.md and the internal page :8042/stuntcar/refvideo/ (the launch-stream
telemetry: masses, g loads, heights, airtimes, the wall's shape, the fan's size).

Stunts (the video's numbering)
  S1  wave wall: drive up the curling wall with the fan on, hang near-inverted at 170 deg, reverse back down (no jets)
  S2  wave wall: drive up fast, release at the top, flip upright, powered descent to a soft landing
  S3  hop over one big vehicle (a semi tractor 3.5-4.5 m tall) from a slow run-up, a full roll, powered soft landing
  S4  standing hop with a full roll, powered soft landing
  S3b (a control, not in the video) the S3 hop flown ballistically: one short burst, a late hard landing burn

Skills (StuntPlatform.request, the high level; every one a dict {"type": ...}):
  drive / climb {speed}        wheel speed along the car's own x axis on any surface (floor or wall), with gravity
                               feed-forward; speed 0 holds the car (brake); negative = reverse
  fan           {downforce_kg} the suction set point (kgf); fan_off {} = 0
  hop           {height, v_up} lift off with the four corner nozzles, climb at up to v_up m/s and coast to the CG
                               `height` above its rest height (the climb is held by sustained thrust: near-hover)
  roll          {side, turns, duration}  a roll lifted by the `side` corners ("right": the right side rises),
                               minimum-jerk profile
  yaw_jets      {left, right, duration}  the two front yaw nozzles' throttles, both may be open together
  land          {sink, v_down, decel, slow, slow_h}  the powered descent: falls at most v_down m/s, brakes at `decel`
                               m/s^2, then a slow phase (slow m/s from slow_h m) down to `sink` m/s at touchdown
  release       {push, push_s} at the top of the wall: fan off, all four corners at `push` for push_s (inverted, they
                               push the car off the wall), then reorient upright
  reorient      {to: "upright", duration}  roll the shortest way to wheels-down, minimum-jerk
  cut           {}             every nozzle off, the air skills cancelled
The low level keeps the raw commands: StuntRun.set_command(u[10], wheels[4], duration, steer, fan_kg).

    python3 replica.py run S1|S2|S3|S3b|S4 [--seed N] [--out DIR]     fly one stunt, print its metrics (JSON)
    python3 replica.py table [--out DIR]                              fly all, write metrics + recordings
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import features as FE   # noqa: E402
import fan as FAN       # noqa: E402
import skills as K      # noqa: E402
import stunt as S       # noqa: E402

G = S.G
DT = S.DT
S.RUN_LIMIT_S.setdefault("replica", 60.0)
FT = 0.3048


# ------------------------------------------------------------------------------------------------ the run
class StuntRun(S.Run):
    """One stunt attempt: the sport's car and gas (stunt.Run) on a replica course, with the suction fan fitted; a log of
    every control step; crash detection (the hull touching anything, a tyre on a parked vehicle)."""

    def __init__(self, course, cond, seed=1, fan=True):
        rng = [np.random.default_rng([int(seed), k]) for k in (1, 2, 3)]
        self._fan_wanted = fan
        super().__init__(course, 1, cond, rng[0], rng[1], rng[2])
        self.fan = FAN.Fan(self.bid) if fan else None
        names = tuple(v["name"] for v in FE.obstacles(course.get("features", [])))
        m = self.m
        self.obst_gid = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and names and m.geom(g).name.startswith(names)}
        self.qpos_log, self.log = [], []
        self._a_sum, self._a_n = np.zeros(3), 0
        self.crash_t = None
        self._log()

    def _measure_sub(self):
        d = self.d
        acc = d.sensordata[self.acc_adr:self.acc_adr + 3]
        R = S.quat_mat(d.qpos[3:7])
        self._a_sum += R @ acc
        self._a_n += 1

    def _referee(self):
        tyre, hit = self.contacts()
        if hit and self.crash is None:
            self.crash = dict(t=self.k * DT, with_=hit)
        self._log(tyre)

    def _log(self, tyre=None):
        d = self.d
        if tyre is None:
            tyre, _ = self.contacts()
        R = S.quat_mat(d.qpos[3:7])
        a = self._a_sum / max(self._a_n, 1) if self._a_n else np.array([0.0, 0.0, G])
        self._a_sum, self._a_n = np.zeros(3), 0
        f = self.fan
        self.qpos_log.append(d.qpos.copy())
        self.log.append(dict(
            t=round(self.k * DT, 3), pos=d.qpos[0:3].copy(), vel=d.qvel[0:3].copy(), quat=d.qpos[3:7].copy(), om=d.qvel[3:6].copy(),
            a=a, tyre=list(tyre), F=self.thr.F.copy(), u=self.thr.u.copy(),
            fan_D=(f.D if f else 0.0), fan_P=(f.P if f else 0.0), fan_gap=(f.gap if f else 9.0),
            air=self.tank.m, air_flight=self.tank.by["flight"].m, air_thrust=self.tank.by["thrust"].m,
            p_flight=self.tank.by["flight"].p, phi=math.degrees(math.atan2(R[2, 0], R[0, 0])),
            pitch=math.degrees(math.asin(max(-1.0, min(1.0, float(R[2, 0]))))),
            roll=math.degrees(math.atan2(R[2, 1], R[2, 2])), up=float(R[2, 2]), crash=self.crash is not None))

    def _ins_sample(self):
        s = super()._ins_sample()
        f = getattr(self, "fan", None)
        if f is not None:
            s.update(f.obs())
        return s


# ------------------------------------------------------------------------------------------------ the platform
class StuntPlatform:
    """The replica skills (module doc) -> the low-level command every control step. Uses only the seat's INS estimate
    and the public spec (stunt.public_spec)."""
    WN, ZETA = 8.0, 0.9       # attitude loop (rad/s): fast enough for the line's bank
    TX_MAX = 26e3
    K_V = 6.0                 # 1/s vertical speed loop
    H_TD = -0.07              # m: the wheels hang ~0.07 m lower in the air (spring sag), so they touch at h ~ +0.07
    KP_Y, KD_Y = 3.0, 3.5     # the line (y = line_y): wanted side acceleration per m and per m/s
    WN_YAW = 3.0              # rad/s heading loop (front yaw nozzles)
    BANK_MAX = math.radians(40.0)  # the line's lift tilt limit
    TILT_H = 1.0              # m: below this the tilt limit falls to 8 deg at touchdown

    def __init__(self, spec):
        car = spec["car"]
        self.m_dry = car["m_dry"]
        self.Ix, self.Iy, self.Iz = car["I_dry"]
        self.r, self.h_rest, self.Tw = car["r_wheel"], car["h_cg"], car["T_wheel_max"]
        self.drv = np.array(car.get("driven", (1, 1, 1, 1)), float) * (4.0 / max(sum(car.get("driven", (1, 1, 1, 1))), 1))   # rear-wheel drive (11-01): the four-wheel torque on the driven wheels
        noz = spec["nozzles"]
        self.F = np.array([n["thrust_100bar_N"] for n in noz])
        pos = np.array([n["pos"] for n in noz])
        dirs = np.array([n["dir"] for n in noz])
        g = spec["groups"]
        self.LIFT, self.YAW, self.MAIN = g["lift"], g["yaw"], g["main"]
        self.A = np.array([self.F[k] * np.array([dirs[k][2], pos[k][1] * dirs[k][2], -pos[k][0] * dirs[k][2]]) for k in self.LIFT]).T
        self.yaw_arm = {k: float(pos[k][0] * dirs[k][1] - pos[k][1] * dirs[k][0]) for k in self.YAW}
        self.yaw_name = {noz[k]["name"]: k for k in self.YAW}
        self.At = np.array([math.pi * (n["throat_d_m"] / 2) ** 2 for n in noz])
        self.At_lift = float(self.At[self.LIFT].sum())
        gas = spec["gas"]
        self.p_reg, self.supply_area = gas["regulator_bar"] * 1e5, gas["supply_area_m2"]
        self.obst = FE.obstacles(spec["course"].get("features", []))
        self.speed = None
        self.fan_kg = 0.0
        self.vert = None            # dict(mode="hop"|"land", ...)
        self.land = None
        self.roll_prof = None       # (t0, duration, angle)
        self.roll_acc = 0.0
        self.roll_base = 0.0
        self.push = None            # (t_end, throttle)
        self.yawj = None            # (t_end, left, right)
        self.reorient_after = None  # (t, duration)
        self.roll_pending = None    # a roll that starts at the top of the climb
        self.roll_drift = None      # its predicted side drift (y(t), v(t))
        self.roll_sy = None
        self.main = None            # the rear bells: (t_end, throttle)
        self.n_free = 0             # control steps without tyre contact
        self.debug = None           # a list to log (t, y_ref, ay, roll error, lift accel) into
        self.t_prev = None
        self.line_y = 0.0           # the lateral line held in the air (None = off)
        self.airborne_once = False
        self.events = []

    # ------------------------------------------------------------------ requests
    def request(self, cmd, t):
        k = cmd["type"]
        self.events.append(dict(t=round(t, 3), **cmd))
        if k in ("drive", "climb"):
            self.speed = None if cmd.get("speed") is None else float(cmd["speed"])     # None: wheels free
        elif k == "fan":
            self.fan_kg = max(0.0, float(cmd["downforce_kg"]))
        elif k == "fan_off":
            self.fan_kg = 0.0
        elif k == "hop":
            self.vert = dict(mode="hop", H=float(cmd["height"]), v_up=float(cmd.get("v_up", 7.3)), t0=t)
        elif k == "land":
            self.land = dict(sink=float(cmd.get("sink", 1.0)), v_down=float(cmd.get("v_down", 6.0)), decel=float(cmd.get("decel", 3.0)),
                             slow=float(cmd.get("slow", 0.0)), slow_h=float(cmd.get("slow_h", 0.0)),
                             brake_x=bool(cmd.get("brake_x", False)))
        elif k == "roll":
            side = cmd.get("side", "right")
            sgn = -1.0 if side == "right" else 1.0          # the right side rises: a negative rotation about body x
            ang = sgn * 2 * math.pi * float(cmd.get("turns", 1.0))
            dur = float(cmd.get("duration", 1.8))
            # the roll's own side push (the corners that turn the car push along the turning body z) moves the car
            # sideways by a predictable amount (~1 m, the same for any duration): aim off by it beforehand and follow
            # the predicted drift during the roll, so that the car ends the roll on its line
            self.roll_drift = self._roll_drift(ang, dur)
            self.roll_sy = None
            if cmd.get("at_vz") is not None:               # start at the top of the climb (vz falls below at_vz)
                self.roll_pending = dict(ang=ang, dur=dur, at_vz=float(cmd["at_vz"]), vz_top=-1e9)
            else:
                self._start_roll(t, ang, dur)
        elif k == "yaw_jets":
            self.yawj = (t + float(cmd.get("duration", 0.3)), float(cmd.get("left", 0.0)), float(cmd.get("right", 0.0)))
        elif k == "release":
            self.fan_kg = 0.0
            self.speed = None
            ps = float(cmd.get("push_s", 0.15))
            self.push = (t + ps, float(cmd.get("push", 0.35)))
            self.reorient_after = (t + float(cmd.get("reorient_at", 0.0)), float(cmd.get("duration", 1.1)))
        elif k == "reorient":
            self.reorient_after = (t, float(cmd.get("duration", 1.1)))
        elif k == "main":
            self.main = (t + float(cmd.get("duration", 1.0)), float(cmd.get("throttle", 1.0)))
        elif k == "cut":
            self.vert = self.land = self.roll_prof = self.push = self.yawj = self.main = None

    # ------------------------------------------------------------------ helpers
    def supply_scale(self, p_tank):
        if p_tank <= 3e5:
            return 0.0
        sc = min(1.0, p_tank / self.p_reg)
        T = 293.0 * 0.85
        supply = p_tank * self.supply_area * S.GAM_FN / math.sqrt(S.R_AIR * T)
        demand = self.At_lift * self.p_reg / (math.sqrt(S.R_AIR * T) / S.GAM_FN)
        return min(sc, supply / max(demand, 1e-9))

    def floor_under(self, x, vx):
        """The height the descent must stay above at x (and a little ahead): a parked vehicle's top + 0.6 m while the
        car's outline (half length 2.2 m + 0.4 m) is over it, the floor (0) elsewhere."""
        h = 0.0
        for xx in (x, x + 0.4 * vx):
            for v in self.obst:
                if v["x_min"] - 2.8 <= xx <= v["x_max"] + 3.0:
                    h = max(h, v["height"] + 0.8)
        return h

    def _vref_down(self, L, hh):
        vs = L["sink"] if L["slow"] <= 0 else L["sink"] + (L["slow"] - L["sink"]) * min(hh / max(L["slow_h"], 1e-3), 1.0)
        hb = max(hh - L["slow_h"], 0.0) if L["slow"] > 0 else hh
        return min(L["v_down"], math.sqrt(vs * vs + 2 * L["decel"] * hb))

    def time_to_go(self, h, vz, dt=0.05):
        """Time to touchdown along the descent law from height h (CG above rest) and vertical speed vz."""
        L = self.land
        if L is None:
            return None
        hh, v, t = max(h + self.H_TD, 0.0), vz, 0.0
        while hh > 0.0 and t < 8.0:
            vr = self._vref_down(L, hh)
            v = max(v - G * dt, -vr) if v > -vr else -vr
            hh += v * dt
            t += dt
        return t

    ROLL_IX_SCALE = 1.15      # the roll inertia with the tanks / the published dry value (est.)
    AIM_OFF = False           # (option, off: tried 10-18 b) aim off by the predicted roll drift and follow it
    ROLL_EXTRA = True         # during a roll, add an even push when the turning lift points the way the line needs
    AY_MAX = 6.0              # m/s^2 side acceleration the line may ask for

    def _roll_drift(self, ang, dur, dt=0.01):
        """Predicted side drift (world y, heading +x) of a pure minimum-jerk roll: one side's corners give the torque,
        their push along body z (tilted by the roll) accelerates the car sideways; -> arrays y(t), v(t)."""
        Ix, m = self.Ix * self.ROLL_IX_SCALE, self.m_dry + 250.0
        n = int(round(dur / dt))
        y = v = 0.0
        ys, vs = [0.0], [0.0]
        for k in range(1, n + 1):
            s, ds, dds = K.min_jerk(k * dt / dur)
            f = abs(Ix * ang * dds / dur ** 2) / 0.70
            v += f * (-math.sin(ang * s)) / m * dt
            y += v * dt
            ys.append(y)
            vs.append(v)
        return np.array(ys), np.array(vs)

    def _start_roll(self, t, ang, dur):
        self.roll_base = self.roll_acc
        self.roll_prof = (t, dur, ang)
        self.roll_pending = None

    def line_ref(self, t, R):
        """The lateral reference (y, vy) now: the line, aimed off before a planned roll, following the roll's drift."""
        if self.line_y is None:
            return None, 0.0
        dr = self.roll_drift
        if dr is None or not self.AIM_OFF:
            return self.line_y, 0.0
        if self.roll_prof is None and self.roll_pending is None:
            self.roll_drift = None
            return self.line_y, 0.0
        if self.roll_sy is None or self.roll_pending is not None:
            self.roll_sy = 1.0 if R[1, 1] >= 0 else -1.0  # the car's y axis vs the world's, taken wheels-down before
        ys, vs = dr[0] * self.roll_sy, dr[1] * self.roll_sy   # the roll (the drift was computed heading +x)
        if self.roll_pending is not None:
            return self.line_y - ys[-1], 0.0
        if self.roll_prof is not None:
            k = int((t - self.roll_prof[0]) / DT)
            if 0 <= k < len(ys):
                return self.line_y - ys[-1] + ys[k], vs[k]
        self.roll_drift = None
        return self.line_y, 0.0

    def _start_reorient(self, R, t, dur):
        phi = math.atan2(R[2, 1], R[2, 2])                 # roll from wheels-down, (-pi, pi]
        self.roll_base = self.roll_acc
        self.roll_prof = (t, dur, -phi)

    # ------------------------------------------------------------------ the command
    def command(self, ins, t):
        """-> (nozzle throttles[10], wheel torques[4], steer, fan set point kgf)."""
        dt = DT if self.t_prev is None else max(t - self.t_prev, 0.0)
        self.t_prev = t
        R = K.quat_mat(np.array(ins["quat"]))
        x, y, z = ins["pos"]
        vel = np.array(ins["vel"])
        vz = float(vel[2])
        om = np.array(ins["omega"])
        tyres = ins["tyre_contact"]
        # airborne: no tyre contact for 3 control steps in a row (a wheel bouncing off a bump is not a flight)
        self.n_free = self.n_free + 1 if not any(tyres) else 0
        air = self.n_free >= 3
        m = self.m_dry + ins["air_kg"]
        self.roll_acc += float(om[0]) * dt
        u = np.zeros(len(self.F))
        if self.main is not None and t < self.main[0]:
            u[self.MAIN] = self.main[1]                      # the rear bells (open loop)
        # ---- wheels: speed along body x, gravity feed-forward (on the wall gravity acts along the car)
        w = np.array(ins["wheel_omega"])
        vbx = float((R.T @ vel)[0])
        if air:
            self.airborne_once = True
            wheels = np.clip(60.0 * (vbx / self.r - w), -400, 400)
        elif self.speed is None:
            wheels = np.zeros(4)
        else:
            T_ff = m * G * R[2, 0] * self.r / 4
            dv = float(np.clip(self.speed - vbx, -1.0, 1.5))
            wheels = np.clip(T_ff + 900.0 * ((vbx + dv) / self.r - w), -self.Tw, self.Tw)
        # ---- steering (any surface): hold the line y = line_y; the car's x axis in the surface stays along it
        steer = 0.0
        if not air and self.line_y is not None and abs(vbx) > 0.5:
            psi = math.asin(max(-1.0, min(1.0, R[1, 0])))   # the heading off the line (body x towards +y)
            vy_ref = float(np.clip(0.4 * (self.line_y - y), -0.6, 0.6))
            psi_d = math.asin(float(np.clip(vy_ref / vbx, -0.15, 0.15)))
            steer = float(np.clip(math.atan(2.75 * 2.5 * (psi_d - psi) / vbx), -0.15, 0.15))
        # ---- reorient / release scheduling
        if self.reorient_after is not None and t >= self.reorient_after[0]:
            self._start_reorient(R, t, self.reorient_after[1])
            self.reorient_after = None
        pushing = self.push is not None and t < self.push[0]
        if self.roll_pending is not None and air:
            rp = self.roll_pending
            rp["vz_top"] = max(rp["vz_top"], vz)
            if rp["vz_top"] > 3.0 and vz <= min(rp["at_vz"], rp["vz_top"] - 0.3):   # past the climb's top speed
                self._start_roll(t, rp["ang"], rp["dur"])
        # ---- vertical
        h = z - self.h_rest                                  # CG above its rest height over the flat floor
        fz = None                                            # world-vertical force wanted (N), None = no vertical law
        v = self.vert
        if v is not None and v["mode"] == "hop":
            H = v["H"]
            vb = math.sqrt(2 * G * max(H - h, 0.0))
            if vb < v["v_up"]:
                vref, aref = vb, -G
            else:
                vref, aref = v["v_up"], 0.0
            fz = max(m * (G + aref + self.K_V * (vref - vz)), 0.0)
            if air and vz <= 0.0:                          # apex: hand over to the descent law
                self.vert = None
                fz = None
        if self.vert is None and self.land is not None and (air or self.airborne_once) and vz < 0.0:
            L = self.land
            fl = self.floor_under(x, float(vel[0]))
            hh = max(h + self.H_TD - fl, 0.0)
            if fl > 0:                                       # over a vehicle: brake to a stop above it (no sink)
                L = dict(L, sink=0.0, slow=0.0)
            vs = L["sink"] if L["slow"] <= 0 else L["sink"] + (L["slow"] - L["sink"]) * min(hh / max(L["slow_h"], 1e-3), 1.0)
            hb = max(hh - L["slow_h"], 0.0) if L["slow"] > 0 else hh
            vmag = math.sqrt(vs * vs + 2 * L["decel"] * hb)
            if vmag >= L["v_down"]:
                vref, aref = -L["v_down"], 0.0
            else:
                vref = -vmag
                if hb > 0:
                    aref = L["decel"] * (-vz) / max(vmag, 0.3)
                else:
                    aref = (L["slow"] - L["sink"]) / max(L["slow_h"], 1e-3) * (-vz) if L["slow"] > 0 else 0.0
            fz = max(m * (G + aref + self.K_V * (vref - vz)), 0.0)
            if not air and self.airborne_once:
                fz = None
        # ---- translation (world frame, 10-18 b): the line y = line_y and the heading are held all the time in the air.
        # The only side force is the lift tilted (the yaw nozzles give a side push with a yaw couple, so they hold the
        # heading): outside a roll the lift is tilted towards the wanted force (bank / pitch); during a roll the corners
        # add an even push whenever the turning lift points the way the line needs (projection of the wanted side force
        # on the body z axis), so the roll's own side push is taken out while it happens.
        rolling = self.roll_prof is not None and t <= self.roll_prof[0] + self.roll_prof[1]
        heading = 1.0 if R[0, 0] >= 0 else -1.0
        sy = 1.0 if R[1, 1] >= 0 else -1.0
        ay = 0.0
        y_ref, vy_ref = self.line_ref(t, R)
        if y_ref is not None and (air or self.vert is not None):
            vy = float(vel[1])
            T = self.time_to_go(h, vz) if (self.vert is None and self.land is not None and vz < 0 and not rolling) else None
            if T is not None and T > 0.35:
                # descending: land on the line with no side speed (zero-effort-miss / zero-effort-velocity guidance)
                ay = 6.0 * (y_ref - y - vy * T) / (T * T) + 2.0 * (vy_ref - vy) / T
            else:
                ay = self.KP_Y * (y_ref - y) + self.KD_Y * (vy_ref - vy)
            ay = float(np.clip(ay, -self.AY_MAX, self.AY_MAX))
        ax = 0.0
        if (self.land is not None and self.land["brake_x"] and self.vert is None and fz is not None and fz > 0
                and self.floor_under(x, float(vel[0])) == 0.0 and h > 2.0):
            ax = float(np.clip(-0.9 * vel[0], -0.17 * G, 0.17 * G))     # the descent also brakes the run along x
        tilt_max = self.BANK_MAX if h > self.TILT_H else math.radians(8.0) + (self.BANK_MAX - math.radians(8.0)) * max(h, 0.0) / self.TILT_H
        Fz = fz                       # no extra lift for the line: it is held while the lift works anyway
        # ---- attitude: roll profile (on the integrated body-x rate), else the tilt the wanted force asks for
        roll_ref, rr, ra = None, 0.0, 0.0
        pitch_ref = math.radians(-1.0)
        if self.roll_prof is not None:
            t0, dur, ang = self.roll_prof
            s, ds, dds = K.min_jerk((t - t0) / dur)
            roll_ref, rr, ra = self.roll_base + ang * s, ang * ds / dur, ang * dds / dur ** 2
            err = roll_ref - self.roll_acc
            if t > t0 + dur and R[2, 2] > 0.7:            # done: back to the absolute attitude (level + the line's bank)
                self.roll_prof = None
        else:
            # the lift the tilt is sized for: in the descent the braking lift (g + decel) even while still coasting, so
            # the car is not over-tilted when the brake comes on; otherwise the lift now (>= 1 g)
            g_brake = G + self.land["decel"] if (self.land is not None and self.vert is None) else G
            gz = max((Fz / m) if Fz else 0.0, g_brake)
            # a positive roll tilts the lift to the car's -y side; nose up tilts it backwards; near the ground <= 8 deg
            bank = -float(np.clip(math.atan2(ay, gz), -tilt_max, tilt_max)) * sy
            if ax != 0.0:
                pitch_ref = -heading * float(np.clip(math.atan2(ax, gz), -tilt_max, tilt_max))
            err = bank - math.atan2(R[2, 1], R[2, 2]) if R[2, 2] > 0.0 else 0.0
        wn, ze = self.WN, self.ZETA
        tx = float(np.clip(self.Ix * (ra + wn * wn * err + 2 * ze * wn * (rr - om[0])), -self.TX_MAX, self.TX_MAX))
        if self.debug is not None:
            self.debug.append((round(t, 2), y_ref, round(ay, 2), round(math.degrees(err), 1), None if Fz is None else round(Fz / m, 1)))
        pitch_up = math.asin(max(-1.0, min(1.0, R[2, 0])))
        if R[2, 2] > 0.5:
            ty = self.Iy * (-wn * wn * (pitch_ref - pitch_up) - 2 * ze * wn * om[1])
        else:
            ty = -self.Iy * 2 * ze * wn * om[1]
        active = air or pushing or (fz is not None and fz > 0) or (self.vert is not None)
        if not active:
            self._yaw(u, R, om, t, air)
            return u, np.clip(wheels * self.drv, -self.Tw, self.Tw), steer, self.fan_kg
        if Fz is not None and not rolling and R[2, 2] > 0.5:
            fzb, wz = Fz / R[2, 2], 1 / 2e4
        elif rolling and self.line_y is not None and self.ROLL_EXTRA:
            zb = R[:, 2]
            extra = float(np.array([m * ax, m * ay, 0.0]) @ zb) if zb[2] > -0.3 else 0.0
            fzb, wz = (extra, 1 / 2e4) if extra > 0 else (0.0, 1 / 1e6)
        else:
            fzb, wz = 0.0, 1 / 1e6                           # "pure" attitude: the torque first, the net lift is free
        sc = self.supply_scale(ins["tank_bar"] * 1e5)
        if sc > 0:
            W = np.diag([wz, 1 / 2e3, 1 / 2e3])
            A = self.A * sc
            n = A.shape[1]
            Aw = np.vstack([W @ A, 0.005 * np.eye(n)])
            bw = np.concatenate([W @ np.array([fzb, tx, ty]), np.zeros(n)])
            u[self.LIFT] = K.nnls_box(Aw, bw)
        if pushing:
            u[self.LIFT] = np.maximum(u[self.LIFT], self.push[1])
        self._yaw(u, R, om, t, air)
        return u, np.clip(wheels * self.drv, -self.Tw, self.Tw), steer, self.fan_kg

    def _yaw(self, u, R, om, t, air):
        """The front yaw nozzles: a requested opening (yaw_jets) or, in the air, the heading held along the track axis
        (the nearer of +x / -x; wheels-down: PD on the heading, otherwise rate damping)."""
        if self.yawj is not None and t < self.yawj[0]:
            u[self.yaw_name["yaw_l"]] = self.yawj[1]
            u[self.yaw_name["yaw_r"]] = self.yawj[2]
            return
        if not air:
            return
        w = self.WN_YAW
        if R[2, 2] > 0.5:
            psi = math.atan2(R[1, 0], R[0, 0])
            psi = psi if abs(psi) <= math.pi / 2 else (psi - math.pi if psi > 0 else psi + math.pi)
            tz = self.Iz * (-w * w * psi - 2 * 0.9 * w * float(om[2]))
        else:
            tz = -self.Iz * 2 * 0.9 * w * float(om[2])
        for k in self.YAW:
            arm = self.yaw_arm[k] * self.F[k]
            if arm * tz > 0:
                u[k] = float(np.clip(tz / arm, 0.0, 1.0))


# ------------------------------------------------------------------------------------------------ the stunts
COND = dict(m_air=None, fill_bar=690.0, T_fill=293.0, wind=(0.0, 0.0), gust=0.3, mu=1.0, y0=0.0, yaw0=0.0)


def course_for(stunt, seed=1):
    if stunt in ("S1", "S2", "S1-90"):
        curl = 90.0 if stunt == "S1-90" else 170.0
        start = -32.0 if stunt == "S2" else -22.0
        feats = [FE.wave_wall(0.0, curl_deg=curl), dict(type="zone", name="drop_zone", x0=-28.0, x1=-6.0, half_w=4.0)]
        return FE.course(feats, start, 40.0, arena_x=(-90.0, 50.0), car_setup="wall")
    if stunt in ("S3", "S3b"):
        bv = FE.big_vehicle(seed, x0=6.0)
        return FE.course([bv, dict(type="zone", name="land_zone", x0=bv["obstacles"][-1]["x_max"] + 2.5, x1=40.0, half_w=4.0)],
                         -18.0, 60.0, arena_x=(-70.0, 70.0))
    if stunt == "S5":
        return FE.course([dict(type="zone", name="launch_box", x0=-3.0, x1=0.0, half_w=2.0),
                          dict(type="zone", name="sixty_line", x0=9.0, x1=13.0, half_w=2.0)], -2.2, 150.0, arena_x=(-60.0, 150.0))
    if stunt == "S6":
        bv = FE.big_vehicle(seed, x0=30.0, n_sedans=2)
        return FE.course([bv, dict(type="zone", name="land_zone", x0=bv["obstacles"][-1]["x_max"] + 3.0, x1=110.0, half_w=4.0)],
                         -15.0, 140.0, arena_x=(-70.0, 150.0))
    if stunt == "S4":
        return FE.course([dict(type="zone", name="land_zone", x0=3.0, x1=25.0, half_w=4.0)], -8.0, 50.0, arena_x=(-70.0, 70.0))
    raise ValueError(stunt)


def fly(stunt, seed=1, t_max=None, fan=True):
    """Fly one stunt with its scripted reference; returns (run, platform, phases)."""
    c = course_for(stunt, seed)
    run = StuntRun(c, dict(COND), seed=seed, fan=fan)
    plat = StuntPlatform(S.public_spec(c))
    st = dict(phase="start")
    script = SCRIPTS[stunt.split("-")[0]]
    t_max = t_max or dict(S1=48.0, S2=26.0, S3=20.0, S3b=20.0, S4=18.0, S5=12.0, S6=20.0)[stunt.split("-")[0]]
    while run.k * DT < t_max and st["phase"] != "done":
        t = run.k * DT
        ins = run.ins()
        script(run, plat, st, t, ins)
        u, wh, steer, fan_kg = plat.command(ins, t)
        run.set_command(u, wh, 0.02, steer, fan_kg=fan_kg)
        run.step()
    return run, plat, st


def _stop_after(st, t, key, hold, plat):
    if st.get(key) is None:
        st[key] = t
    elif t > st[key] + hold:
        st["phase"] = "done"


def fan_schedule(phi_deg, mass_kg, lead_deg=15.0, margin=1.25, floor_kg=600.0, cap_kg=4700.0):
    """The suction set point by the surface angle (like the video's HUD: it rises with the pitch, 4,700 kg cap): enough
    that the tyres neither slip nor lift, with a margin: D >= W (sin phi / mu - cos phi) (mu = 1, est.; the centrifugal
    help ignored), taken `lead_deg` ahead because the fan lags; past ~100 deg the full 4,700 kg."""
    a = phi_deg + lead_deg
    if a > 100.0:                    # curling over: the full hold (the video holds 4,664-4,709 kg from ~130 deg on)
        return cap_kg
    ph = math.radians(max(a, 0.0))
    need = mass_kg * (math.sin(ph) - math.cos(ph))
    return float(np.clip(floor_kg + margin * need, floor_kg, cap_kg))


def script_S1(run, plat, st, t, ins):
    """Wall pass 1 (video S1): 3 m/s up the wall, fan by the surface angle, hang ~10 s near-inverted, reverse down
    (no jets)."""
    ph = st["phase"]
    R = K.quat_mat(np.array(ins["quat"]))
    phi = math.degrees(math.atan2(R[2, 0], R[0, 0]))
    x = ins["pos"][0]
    mass = plat.m_dry + ins["air_kg"]
    if ph == "start":
        plat.request({"type": "fan", "downforce_kg": 300.0}, t)
        plat.request({"type": "climb", "speed": 3.0}, t)
        st["phase"] = "approach"
    elif ph == "approach" and x > -3.0:
        st["phase"] = "climb"
    if st["phase"] in ("climb", "creep", "hang"):
        plat.request({"type": "fan", "downforce_kg": fan_schedule(max(phi, 0.0), mass)}, t)
    if st["phase"] == "climb" and phi >= 160.0:
        plat.request({"type": "climb", "speed": 0.8}, t)
        st["phase"] = "creep"
    elif st["phase"] == "creep" and phi >= 169.0:
        plat.request({"type": "climb", "speed": 0.0}, t)
        st["phase"] = "hang"
        st["t_hang"] = t
    elif st["phase"] == "hang" and t > st["t_hang"] + 10.0:
        plat.request({"type": "climb", "speed": -2.5}, t)
        st["phase"] = "down"
    elif st["phase"] == "down":
        if phi > 2.0:
            plat.request({"type": "fan", "downforce_kg": fan_schedule(phi, mass, lead_deg=-15.0 if phi < 150 else 15.0)}, t)
        if phi < 2.0 and x < 0.5:
            plat.request({"type": "fan_off"}, t)
            plat.request({"type": "climb", "speed": 0.0}, t)
            st["phase"] = "stop"
    elif st["phase"] == "stop":
        _stop_after(st, t, "t_stop", 2.0, plat)


def script_S2(run, plat, st, t, ins):
    """Wall pass 2 (video S2): fast up the wall, release at the top without stopping, flip upright, powered descent."""
    ph = st["phase"]
    R = K.quat_mat(np.array(ins["quat"]))
    phi = math.degrees(math.atan2(R[2, 0], R[0, 0]))
    x = ins["pos"][0]
    if ph == "start":
        plat.request({"type": "fan", "downforce_kg": 300.0}, t)
        plat.request({"type": "climb", "speed": 6.5}, t)
        st["phase"] = "approach"
    elif ph == "approach" and x > -4.0:
        st["phase"] = "climb"
    if st["phase"] == "climb":
        plat.request({"type": "fan", "downforce_kg": fan_schedule(max(phi, 0.0), plat.m_dry + ins["air_kg"], lead_deg=25.0)}, t)
    if st["phase"] == "climb" and phi >= 169.0:
        plat.request({"type": "release", "push": 0.35, "push_s": 0.15, "duration": 1.1}, t)
        plat.request({"type": "land", "sink": 1.0, "v_down": 15.0, "decel": 13.0, "slow": 2.2, "slow_h": 1.5, "brake_x": True}, t)
        st["phase"] = "air"
        st["t_release"] = t
    elif st["phase"] == "air" and plat.airborne_once and any(ins["tyre_contact"]):
        plat.request({"type": "cut"}, t)
        plat.request({"type": "drive", "speed": 0.0}, t)
        st["phase"] = "stop"
    elif st["phase"] == "stop":
        _stop_after(st, t, "t_stop", 2.0, plat)


def _hop_script(run, plat, st, t, ins, v_app, x_to, hop, roll, land):
    ph = st["phase"]
    x = ins["pos"][0]
    if ph == "start":
        plat.request({"type": "drive", "speed": v_app}, t)
        st["phase"] = "approach"
    elif ph == "approach" and x >= x_to:
        plat.request({"type": "hop", **hop}, t)
        plat.request({"type": "land", **land}, t)
        if roll:
            plat.request({"type": "roll", "side": roll["side"], "turns": roll.get("turns", 1.0), "duration": roll["duration"],
                          "at_vz": roll["at_vz"]}, t)
        st["phase"] = "launch"
        st["t_hop"] = t
    elif ph == "launch" and not any(ins["tyre_contact"]):
        st["phase"] = "air"
        st["t_lo"] = t
    if st["phase"] == "air" and any(ins["tyre_contact"]) and t > st["t_lo"] + 0.3:
        plat.request({"type": "cut"}, t)
        plat.request({"type": "drive", "speed": 0.0}, t)
        st["phase"] = "stop"
    elif st["phase"] == "stop":
        _stop_after(st, t, "t_stop", 2.0, plat)


T_AIR_PLAN = 3.8


def _s3_plan(run, t_air=None):
    """Where to lift off and how fast to run up: the car's nose (2.2 m ahead of the CG) reaches each parked vehicle only
    once its underside is 1.0 m above that vehicle's top (a launch of ~0.35 s to ~1.2 m, then the climb at ~7 m/s), and
    the car is past the last vehicle (half length + 0.5 m) by the time the last ~1.3 s of the descent begins."""
    t_air = t_air or T_AIR_PLAN
    obst = FE.obstacles(run.c["features"])
    x1 = obst[-1]["x_max"]
    v = 3.5
    for _ in range(20):
        x_to = min(o["x_min"] - 2.2 - v * (0.35 + max(o["height"] + 1.0 - 1.2, 0.0) / 7.0) for o in obst)
        v = float(np.clip((x1 + 2.7 - x_to) / (t_air - 1.3), 2.5, 6.0))
    return x_to, v


def script_S3(run, plat, st, t, ins):
    """Big-vehicle hop (video S3): slow run-up, near-vertical lift-off, climb held at ~7.3 m/s, coast to ~8 m, a full roll
    lifted by the right corners, powered descent at <= 5.7 m/s braking to 0.9 m/s."""
    x_to, v = st.setdefault("plan", _s3_plan(run))
    _hop_script(run, plat, st, t, ins, v, x_to, dict(height=6.0, v_up=7.3),
                dict(side="right", duration=1.6, at_vz=6.0), dict(sink=0.9, v_down=5.7, decel=4.5))


def script_S3b(run, plat, st, t, ins):
    """The same hop flown ballistically (control): full corners until 12 m/s up, coast, a late hard landing burn."""
    x_to, v = st.setdefault("plan", _s3_plan(run, t_air=2.9))
    _hop_script(run, plat, st, t, ins, v, x_to, dict(height=7.0, v_up=14.0),
                dict(side="right", duration=1.4, at_vz=5.0), dict(sink=0.9, v_down=10.0, decel=8.0))


def script_S4(run, plat, st, t, ins):
    """Standing hop + roll (video S4): creep, hop to ~9 m, a full roll lifted by the left corners, powered descent."""
    _hop_script(run, plat, st, t, ins, 2.0, 0.0, dict(height=7.0, v_up=7.3),
                dict(side="left", duration=1.7, at_vz=6.0), dict(sink=0.9, v_down=6.0, decel=5.5))


V60 = 26.82                  # 60 mph (m/s)


MAIN_CUT_BAR = 45.0           # S5: the bells burn on past 60 mph until the 200 L tank falls to this (est.: below it the
                              # supply valves pass too little for a visible plume / useful thrust)


def script_S5(run, plat, st, t, ins):
    """Rear-thrust launch (video S5: 0-60 mph in 0.81 s on stage): held on the brakes with the fan spun up to 4,700 kg
    (grip), then the four rear bells at full and the wheels at their traction limit; past 60 mph the bells burn on
    until the thrust tank cannot hold them up (MAIN_CUT_BAR), then the fan drops and the car brakes to a stop."""
    ph = st["phase"]
    vx = ins["vel"][0]
    if ph == "start":
        plat.request({"type": "fan", "downforce_kg": 4700.0}, t)
        plat.request({"type": "climb", "speed": 0.0}, t)
        st["phase"] = "spool"
    elif ph == "spool" and t >= 1.5:
        plat.request({"type": "main", "throttle": 1.0, "duration": 6.0}, t)
        plat.request({"type": "drive", "speed": 80.0}, t)
        st["phase"] = "launch"
        st["t_launch"] = t
        st["x_launch"] = ins["pos"][0]
    elif ph == "launch":
        if vx >= V60 and "t60" not in st:
            st["t60"] = t
            st["x60"] = ins["pos"][0]
        if ins["main_tank_bar"] < MAIN_CUT_BAR:
            plat.request({"type": "main", "throttle": 0.0, "duration": 0.0}, t)
            plat.request({"type": "fan", "downforce_kg": 2500.0}, t)
            plat.request({"type": "drive", "speed": 0.0}, t)
            st["phase"] = "brake"
            st["t_main_off"] = t
            st["v_main_off"] = vx
    elif ph == "brake" and abs(vx) < 0.3:
        plat.request({"type": "fan_off"}, t)
        st["phase"] = "stop"
    elif ph == "stop":
        _stop_after(st, t, "t_stop", 1.0, plat)


S6_PLAN = dict(v0=4.0, v_to=15.0, a_burn=8.0, post_throttle=0.2, post_s=1.3, H=6.0, v_up=7.3)


def _s6_plan(run, p=S6_PLAN):
    """Where the bells light and the corners lift: the car creeps at v0 on its wheels, the bells light late and push it
    (closed loop on a constant-acceleration speed profile) to v_to exactly at the lift-off point, burn on through the
    lift-off and post_s s into the climb at post_throttle (so the plume never stops), and the apex sits over the tractor
    (the post-lift-off push included)."""
    obst = FE.obstacles(run.c["features"])
    tr = obst[-1]
    t_apex = 0.35 + max(p["H"] - p["v_up"] ** 2 / (2 * G) - 1.3, 0.0) / p["v_up"] + p["v_up"] / G
    a_post = p["post_throttle"] * 84e3 / 2430.0
    extra = a_post * p["post_s"] * (t_apex - p["post_s"] / 2)
    x_to = 0.5 * (tr["x_min"] + tr["x_max"]) - p["v_to"] * t_apex - extra
    x_ign = x_to - (p["v_to"] ** 2 - p["v0"] ** 2) / (2 * p["a_burn"])
    return x_ign, x_to


def script_S6(run, plat, st, t, ins):
    """Rear-boosted jump over the big vehicle and two sedans (10-18 c: one unbroken burn): creep on the wheels, the rear
    bells light late and push the car to 15 m/s right at the lift-off point, keep burning through the corners' lift-off
    and into the climb, then a powered landing well past the row (no roll); the line and heading held as in S3."""
    p = S6_PLAN
    ph = st["phase"]
    x, vx = ins["pos"][0], ins["vel"][0]
    x_ign, x_to = st.setdefault("plan", _s6_plan(run))
    if ph == "start":
        plat.request({"type": "drive", "speed": p["v0"]}, t)
        st["phase"] = "creep"
    elif ph == "creep" and x >= x_ign:
        plat.request({"type": "drive", "speed": None}, t)              # wheels free: the bells do the work
        st["phase"] = "burn"
        st["t_ign"] = t
    if st["phase"] == "burn":
        v_ref = math.sqrt(p["v0"] ** 2 + 2 * p["a_burn"] * max(x - x_ign, 0.0))
        m = plat.m_dry + ins["air_kg"]
        thr = float(np.clip(m * p["a_burn"] / (0.95 * 84e3) + 0.5 * (v_ref - vx), 0.15, 1.0))
        plat.request({"type": "main", "throttle": thr, "duration": 0.05}, t)
        if x >= x_to:
            plat.request({"type": "main", "throttle": p["post_throttle"], "duration": p["post_s"] + 0.1}, t)
            plat.request({"type": "hop", "height": p["H"], "v_up": p["v_up"]}, t)
            plat.request({"type": "land", "sink": 0.9, "v_down": 5.7, "decel": 4.5}, t)
            st["phase"] = "launch"
            st["t_hop"] = t
    elif st["phase"] == "launch" and not any(ins["tyre_contact"]):
        st["phase"] = "air"
        st["t_lo"] = t
    elif st["phase"] == "air" and any(ins["tyre_contact"]) and t > st["t_lo"] + 0.3:
        plat.request({"type": "cut"}, t)
        plat.request({"type": "drive", "speed": 0.0}, t)
        st["phase"] = "stop"
    elif st["phase"] == "stop" and abs(vx) < 0.3:
        _stop_after(st, t, "t_stop", 1.0, plat)


SCRIPTS = dict(S1=script_S1, S2=script_S2, S3=script_S3, S3b=script_S3b, S4=script_S4, S5=script_S5, S6=script_S6)


# ------------------------------------------------------------------------------------------------ metrics
def _g_series(log, win=17):
    """|specific force| / g, averaged over ~1/6 s (the HUD's read-out rate)."""
    a = np.array([np.linalg.norm(r["a"]) for r in log]) / G
    k = np.ones(win) / win
    return np.convolve(a, k, mode="same")


def metrics(run, plat, st, stunt):
    log = run.log
    t = np.array([r["t"] for r in log])
    z = np.array([r["pos"][2] for r in log])
    vz = np.array([r["vel"][2] for r in log])
    up = np.array([any(r["tyre"]) for r in log])
    Fz = np.array([float((S.quat_mat(r["quat"]) @ (run.thr.dir_true * r["F"][:, None]).sum(0))[2]) for r in log])
    Fsum = np.array([float(r["F"].sum()) for r in log])
    g = _g_series(log)
    m0 = run.m_spr_dry + 4 * S.CAR["m_unsprung"] + run.tank.m0
    z_rest = float(z[0])
    out = dict(stunt=stunt, seed=None, crash=(run.crash or {}).get("with_"), crash_t=(run.crash or {}).get("t"),
               mass_start_kg=round(m0, 1), fill_bar=COND["fill_bar"], air_start_kg=round(run.tank.m0, 1),
               air_used_kg=round(run.air_used, 1), air_by_group_kg={k: round(v, 1) for k, v in run.air_by_group.items()},
               flight_tank_left_kg=round(run.tank.by["flight"].m, 1), flight_tank_bar_end=round(run.tank.by["flight"].p / 1e5, 1),
               impulse_total_kNs=round(Fsum.sum() * DT / 1e3, 1), impulse_vertical_kNs=round(Fz.sum() * DT / 1e3, 1))
    air = ~up
    if air.any():
        # the main flight: the longest airborne stretch
        idx = np.where(air)[0]
        runs, cur = [], [idx[0]]
        for i in idx[1:]:
            if i == cur[-1] + 1:
                cur.append(i)
            else:
                runs.append(cur)
                cur = [i]
        runs.append(cur)
        seg = max(runs, key=len)
        i0, i1 = seg[0], seg[-1] + 1
        T = (i1 - i0) * DT
        Iz_air = Fz[i0:i1].sum() * DT
        mm = float(np.mean([run.m_spr_dry + 4 * S.CAR["m_unsprung"] + log[i]["air"] for i in (i0, min(i1, len(log) - 1))]))
        # momentum: m (vz_td - vz_lo) = Iz_air - m g T (drag aside) -> T = (Iz_air / m + vz_lo - vz_td) / g
        T_pred = (Iz_air / mm + vz[i0] - vz[min(i1, len(log) - 1)]) / G
        i_td = min(i1, len(log) - 1)
        win0 = max(0, i0 - 60)
        out.update(liftoff_t=round(t[i0], 2), max_abs_y_m=round(float(max(abs(r["pos"][1]) for r in log[i0:i1 + 1])), 2), touchdown_t=round(t[i_td], 2), airtime_s=round(T, 2),
                   peak_rise_m=round(float(z[i0:i1].max() - z_rest), 2), peak_cg_m=round(float(z[i0:i1].max()), 2),
                   peak_rise_ft=round(float(z[i0:i1].max() - z_rest) / FT, 1),
                   vz_liftoff=round(float(vz[i0]), 2), vz_max_up=round(float(vz[i0:i1].max()), 2), vz_max_down=round(float(-vz[i0:i1].min()), 2),
                   sink_touchdown=round(float(-vz[i_td]), 2), v_horiz_touchdown=round(float(np.linalg.norm(log[i_td]["vel"][:2])), 2),
                   peak_g_air=round(float(g[i0 + 8:i1 - 8].max()) if i1 - i0 > 20 else 0.0, 2),
                   peak_g_stunt=round(float(g[win0:min(i1 + 30, len(g))].max()), 2),
                   impulse_vertical_air_kNs=round(Iz_air / 1e3, 1), airtime_from_impulse_s=round(T_pred, 2),
                   air_used_air_kg=round(log[win0]["air"] - log[i_td]["air"], 1),
                   x_liftoff=round(float(log[i0]["pos"][0]), 2), x_touchdown=round(float(log[i_td]["pos"][0]), 2),
                   y_touchdown=round(float(log[i_td]["pos"][1]), 3), heading_touchdown_deg=round(_heading_err(log[i_td]["quat"]), 2),
                   y_end=round(float(log[-1]["pos"][1]), 3), heading_end_deg=round(_heading_err(log[-1]["quat"]), 2),
                   x_travel_m=round(float(log[i_td]["pos"][0] - log[i0]["pos"][0]), 2),
                   roll_deg=round(float(np.degrees(np.sum([r["om"][0] for r in log[i0:i1]]) * DT)), 1),
                   attitude_touchdown_deg=round(float(max(abs(log[i_td]["roll"]), abs(log[i_td]["pitch"]))), 1))
        # hover-like share: airborne time with |net vertical accel| < 0.35 g while thrusting
        acc = (Fz[i0:i1] / mm - G)
        out["near_hover_s"] = round(float(((np.abs(acc) < 0.35 * G) & (Fz[i0:i1] > 0.3 * mm * G)).sum() * DT), 2)
        out["ballistic_s"] = round(float((Fz[i0:i1] < 0.1 * mm * G).sum() * DT), 2)
        obst = FE.obstacles(run.c.get("features", []))
        if obst:
            out["vehicle_height_m"] = obst[-1]["height"]
            out["n_sedans"] = len(obst) - 1
            out["min_clearance_m"] = round(_clearance_over(run, obst), 2)
        if "t_release" in st:
            ir = int(round(st["t_release"] / DT))
            out["release_to_touchdown_s"] = round(t[i_td] - st["t_release"], 2)
            out["release_cg_m"] = round(float(z[ir]), 2)
            up_i = next((i for i in range(ir, i_td) if log[i]["up"] > 0.97), None)
            out["flip_s"] = round(t[up_i] - st["t_release"], 2) if up_i else None
    if "t_launch" in st:                                 # the straight-line launch
        il = int(round(st["t_launch"] / DT))
        vxs = np.array([r["vel"][0] for r in log])
        i60 = next((i for i in range(il, len(log)) if vxs[i] >= V60), None)
        ax = np.array([r["a"][0] for r in log]) / G
        axs = np.convolve(ax, np.ones(17) / 17, mode="same")
        F = np.array([r["F"] for r in log])
        out.update(t_0_60_s=(round((i60 - il) * DT, 3) if i60 else None),
                   avg_g_0_60=(round(V60 / ((i60 - il) * DT) / G, 2) if i60 else None),
                   peak_g_launch=round(float(axs[il:(i60 or il) + 5].max()), 2),
                   dist_0_60_m=(round(float(log[i60]["pos"][0] - log[il]["pos"][0]), 2) if i60 else None),
                   main_peak_kN=round(float(F[:, S.GROUPS["main"]].sum(1).max()) / 1e3, 1),
                   main_kN_at_60=(round(float(F[i60, S.GROUPS["main"]].sum()) / 1e3, 1) if i60 else None),
                   thrust_tank_used_kg=round(run.tank.by["thrust"].m0 - run.tank.by["thrust"].m, 1),
                   thrust_tank_bar_end=round(run.tank.by["thrust"].p / 1e5, 1),
                   y_end=round(float(log[-1]["pos"][1]), 3), heading_end_deg=round(_heading_err(log[-1]["quat"]), 2),
                   stop_x=round(float(log[-1]["pos"][0]), 1))
    Fm = np.array([float(r["F"][S.GROUPS["main"]].sum()) for r in log])
    Fl = np.array([float(r["F"][S.GROUPS["lift"]].sum()) for r in log])
    if Fm.max() > 1e3:                                   # the rear bells: one unbroken burn?
        on = np.where(Fm > 1e3)[0]
        i_ign = int(on[0])
        i_end = int(on[-1])
        out.update(main_burn_s=round((i_end - i_ign + 1) * DT, 2), main_ign_t=round(float(t[i_ign]), 2),
                   main_off_t=round(float(t[i_end]), 2), main_used_kg=round(run.tank.by["thrust"].m0 - run.tank.by["thrust"].m, 1))
        i_lo = int(round(st["t_lo"] / DT)) if "t_lo" in st else None
        hi = min(len(log) - 1, (i_lo + 30) if i_lo is not None else i_end)
        quiet, run_q = 0, 0
        for k in range(i_ign, hi + 1):                   # the longest stretch with no plume (< 1 kN of all nozzles)
            run_q = run_q + 1 if Fm[k] + Fl[k] < 1e3 else 0
            quiet = max(quiet, run_q)
        out["plume_gap_s"] = round(quiet * DT, 2)
        if i_lo is not None:
            out["main_kN_at_liftoff"] = round(float(Fm[i_lo]) / 1e3, 1)
            out["main_after_liftoff_s"] = round(max(0, i_end - i_lo) * DT, 2)
        if "v_main_off" in st:
            out["v_main_off"] = round(float(st["v_main_off"]), 2)
            out["v_main_off_mph"] = round(float(st["v_main_off"]) * 2.237, 1)
    D = np.array([r["fan_D"] for r in log]) / G
    on_wall = np.array([any(r["tyre"]) for r in log])
    phi = np.where(on_wall, np.array([r["phi"] for r in log]), -999.0)      # the surface angle: only with tyres on it
    if D.max() > 0:
        out.update(fan_peak_kg=round(float(D.max()), 0), fan_peak_kW=round(float(max(r["fan_P"] for r in log)) / 1e3, 1),
                   fan_energy_kJ=round(run.fan.E / 1e3, 0), max_phi_deg=round(float(phi.max()), 1),
                   max_cg_m=round(float(z.max()), 2))
        i90 = np.where(phi >= 88)[0]
        if len(i90):
            out["fan_at_90_kg"] = round(float(D[i90[0]]), 0)
            out["t_wall_vertical"] = round(float(t[i90[0]]), 2)
        ih = np.where(phi >= 165)[0]
        if len(ih):
            out["hang_s"] = round(len(ih) * DT, 1)
            out["fan_hang_kg"] = round(float(np.median(D[ih])), 0)
        # climb speed on the vertical part (80-100 deg)
        iv = np.where((phi > 80) & (phi < 100))[0]
        if len(iv):
            sp = [np.linalg.norm(log[i]["vel"]) for i in iv]
            out["speed_vertical_m_s"] = round(float(np.median(sp)), 2)
        out["min_gap_m"] = round(float(min(r["fan_gap"] for r in log)), 4)
    return out


def _heading_err(quat):
    """The car's heading off the track axis (deg; the nearer of +x and -x)."""
    R = S.quat_mat(quat)
    psi = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return psi if abs(psi) <= 90 else (psi - 180.0 if psi > 0 else psi + 180.0)


def _clearance_over(run, obst):
    """The car's lowest point (hull box corners, tyre bottoms) above each obstacle it passes over, from the log (m)."""
    hs = S.CAR
    best = 99.0
    half = np.array([hs["L"] / 2 - 0.05, hs["W"] / 2 - 0.04, 0.23])
    corners = [np.array([a, b, c]) * half + np.array([0, 0, -0.03]) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    for r in run.log[::2]:
        R = S.quat_mat(r["quat"])
        pts = [r["pos"] + R @ c for c in corners]
        for v in obst:
            for part in v.get("parts", [dict(y=v["y_extent"], h=v["height"])]):
                for p in pts:
                    if v["x_min"] - 0.3 <= p[0] <= v["x_max"] + 0.3 and part["y"][0] <= p[1] <= part["y"][1]:
                        best = min(best, float(p[2]) - part["h"])
    return best


def save_recording(run, plat, st, out_dir, stunt):
    os.makedirs(out_dir, exist_ok=True)
    L = run.log
    np.savez_compressed(os.path.join(out_dir, f"{stunt}.npz"), t=np.array([r["t"] for r in L]), qpos=np.array(run.qpos_log),
                        F=np.array([r["F"] for r in L]), fan_D=np.array([r["fan_D"] for r in L]),
                        fan_P=np.array([r["fan_P"] for r in L]), g=_g_series(L), air=np.array([r["air"] for r in L]),
                        air_flight=np.array([r["air_flight"] for r in L]), phi=np.array([r["phi"] for r in L]),
                        vel=np.array([r["vel"] for r in L]), tyre=np.array([r["tyre"] for r in L]))
    with open(os.path.join(out_dir, f"{stunt}_course.json"), "w") as f:
        json.dump(dict(course=run.c, events=plat.events, phases={k: v for k, v in st.items() if k != "phase"}), f, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table"])
    ap.add_argument("stunt", nargs="?")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    stunts = [a.stunt] if a.cmd == "run" else ["S1", "S2", "S3", "S3b", "S4", "S5", "S6"]
    res = {}
    for s in stunts:
        run, plat, st = fly(s, a.seed)
        mt = metrics(run, plat, st, s)
        mt["seed"] = a.seed
        res[s] = mt
        print(json.dumps(mt), flush=True)
        if a.out:
            save_recording(run, plat, st, a.out, s)
    if a.out:
        with open(os.path.join(a.out, "metrics.json"), "w") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
