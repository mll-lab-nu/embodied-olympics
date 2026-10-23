"""The SSL robot's kicker (body.toml [limits.kicker], [kicker_model]): a capacitor, a break beam and two solenoid-driven
parts that push the ball through MuJoCo contact.

Real robots (S1 2.2-2.3, 3.2): a charger fills the capacitors (0 -> 250 V in 2 s; after a strong kick 0.5 s); a kick
discharges them through a coil whose plunger hits the ball (flat) or a shovel under it (chip, 45 deg); an infrared
break beam across the dribbler's sides fires an armed kick the moment the ball arrives ("Relying on vision data for
this purpose is not precise enough", S1 2.3).

Here:
  * the capacitor is a stored-energy fraction c in [0, 1] that fills at 1 / charge_full_s per second; the kick speed
    grows with the coil current, i.e. with the voltage (S1 3.2: "The kick strength is directly proportional to the
    current"), so a kick at speed v needs c >= (v / v_max)^2 (the voltage v / v_max of the full one) and uses
    0.25 (v / v_max)^2 of the full energy (a kick at the maximum speed takes recharge_after_max_s = 0.5 s to refill,
    and the next maximum kick waits for it; a 6 m/s kick right after one is possible);
  * the break beam is a ray between two sites on the dribbler's sides (mujoco.mj_ray): anything that crosses it
    blocks it, as on the real robot;
  * a discharge drives a body, never the ball: the flat kick's plunger (a slide joint along the robot's heading,
    its face at the ball's centre height) or the chip shovel (a slide joint at the chip angle under the ball, its face
    square to that direction), body.py mount(). The coil's force acts on the part's joint (a motor actuator, so the
    robot feels the equal and opposite force through the joint): at most soft_start_n while the part is within
    soft_travel_m of its rest (a solenoid pulls weakly while its plunger is outside the coil; the face meets the ball
    gently), then F with a quadratic rise over rise_s until this strong part has delivered the impulse F x pulse_s
    (its last step takes the remainder, so the impulse is continuous in F); a return spring and damped end
    stops (joint limits) bring the part back. The part pushes whatever is in front of it; the ball leaves with the
    momentum the contact gave it (no velocity is ever written). F comes from the calibration table [kicker_model]
    calib_<mode>_v / _f (tools/kick_calib.py: the exit speed of a ball resting at the bar of a stationary robot,
    dribbler off, against F), so that robot gets the commanded speed on average; a moving robot, a spinning or
    rolling ball changes the result through the contacts;
  * the electric and mechanical scatter stays explicit: the coil acts for an effective speed of the commanded one
    times (1 + speed_sigma_rel N(0, 1)) (the 3 % of S6), and the part's line of motion and face yaw by
    play_sigma_deg N(0, 1) about the robot's vertical for that shot (play of the plunger in its guide; the face's
    friction carries the ball along the part's motion), which turns the ball's direction (direction_sigma_deg;
    tools/kick_calib.py --scatter);
  * a discharge with nothing in front of the part still uses the energy and moves the part, as the real plunger does;
    one discharge at a time (a kick commanded meanwhile fires when the part is back);
  * the "kicked" event is emitted when the discharge is over (the coil off, the part on its way back, no ball on its
    face): t is the last physics step of the part's contact with the ball (the fire time if it touched none, then
    touched = False); speed and v_ball are the ball's velocity measured then (world frame); ball is the break beam's
    reading at the discharge (the robot's own sensor), speed_set the scattered speed the coil was set for.
numpy + mujoco.
"""
from __future__ import annotations

import math

import numpy as np

BALL_MAX_KG = 0.1
MODES = ("flat", "chip")


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class Part:
    """One solenoid-driven part in a compiled model (the plunger or the chip shovel): its joint, actuator, face."""

    def __init__(self, model, joint, actuator, geom, stroke):
        import mujoco as mj
        j = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, joint)
        self.aid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, actuator)
        self.geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom)
        if min(j, self.aid, self.geom) < 0:
            raise ValueError(f"kicker part {joint!r} not in the model")
        self.jnt = j
        self.qadr, self.vadr = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
        self.axis0 = model.jnt_axis[j].copy()
        self.quat0 = model.geom_quat[self.geom].copy()
        self.stroke = float(stroke)

    def yaw(self, model, a):
        """this shot's play of the part in its guide: its line of motion and its face yawed by `a` (rad) about the
        robot's vertical (set at the discharge, while the part is at rest; kept until the next one)"""
        c, s = math.cos(a), math.sin(a)
        x, y, z = self.axis0
        model.jnt_axis[self.jnt] = (c * x - s * y, s * x + c * y, z)
        model.geom_quat[self.geom] = _quat_mul([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)], self.quat0)


class Kicker:
    def __init__(self, L: dict, rng: np.random.Generator, K: dict):
        self.L = L
        self.flat_max = float(L["flat_speed_max_m_s"])
        self.chip_max = float(L["chip_speed_max_m_s"])
        self.chip_angle = math.radians(float(L["chip_angle_deg"]))
        self.sigma_rel = float(L["speed_sigma_rel"])
        self.sigma_dir = math.radians(float(L["direction_sigma_deg"]))
        self.rate = 1.0 / float(L["charge_full_s"])
        self.use_max = float(L["recharge_after_max_s"]) * self.rate        # 0.25
        self.rng = rng
        self.charge = 1.0
        self.armed = None            # dict(speed, mode, until) while armed
        self.pending = None          # an immediate kick to fire at the next physics step
        self.active = None           # the discharge in progress
        self.parts = {}              # mode -> Part (set by the rig)
        self.balls = ()              # ((ball geom, ball body), ...) (set by the rig)
        self.K = K                   # body.toml [kicker_model]
        self.sigma_play = math.radians(float(K["play_sigma_deg"]))
        self.soft_f = float(K["soft_start_n"])
        self.soft_q = float(K["soft_travel_m"])
        self.soft_s = float(K["soft_max_s"])
        self.rise = float(K["rise_s"])
        self.pulse = float(K["pulse_s"])
        self.timeout = float(K["measure_timeout_s"])
        self.calib = {m: (np.asarray(K[f"calib_{m}_v"], float), np.asarray(K[f"calib_{m}_f"], float)) for m in MODES}
        self.dt = 0.001              # the physics step (set by the rig)

    def need(self, speed, mode):
        """the stored-energy fraction a kick at this speed needs (the voltage threshold)"""
        vmax = self.flat_max if mode == "flat" else self.chip_max
        return (speed / vmax) ** 2

    def use(self, speed, mode):
        """the stored-energy fraction a kick at this speed uses"""
        return self.use_max * self.need(speed, mode)

    def wait_s(self, need):
        return max(0.0, (need - self.charge) / self.rate)

    def force(self, speed, mode):
        """the coil's force (N) for this exit speed (the calibration table, linear between its points and beyond
        its ends: the pulse's impulse gives the speed)"""
        v, f = self.calib[mode]
        s = float(speed)
        if s <= 0.0:
            return 0.0
        if s < v[0]:
            return float(f[0] * s / v[0])
        if s > v[-1]:
            return float(f[-1] + (s - v[-1]) * (f[-1] - f[-2]) / (v[-1] - v[-2]))
        return float(np.interp(s, v, f))

    def command(self, speed, mode, armed_for, now):
        """the kick skill: 'ok', 'clipped' (speed beyond the machine's maximum: clipped to it), 'kicker_not_ready',
        'disarmed' (speed 0); raises ValueError on a bad mode"""
        if mode not in MODES:
            raise ValueError(f"mode must be 'flat' or 'chip', not {mode!r}")
        speed = float(speed)
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("speed must be a finite number >= 0")
        vmax = self.flat_max if mode == "flat" else self.chip_max
        status = "ok"
        if speed > vmax:
            speed, status = vmax, "clipped"
        if speed == 0.0:
            self.armed, self.pending = None, None
            return "disarmed", dict(speed=0.0)
        need = self.need(speed, mode)
        if self.charge + 1e-12 < need:
            return "kicker_not_ready", dict(wait_s=round(self.wait_s(need), 3), charge=round(self.charge, 4))
        armed_for = float(armed_for or 0.0)
        if armed_for > 0.0:
            self.armed, self.pending = dict(speed=speed, mode=mode, until=now + armed_for), None
        else:
            self.armed, self.pending = None, dict(speed=speed, mode=mode)
        return status, dict(speed=speed)

    def charge_step(self, dt):
        self.charge = min(1.0, self.charge + self.rate * dt)

    def fire(self, model, data, blocker_body, speed, mode, t):
        """discharge: use the energy and start the coil's pulse on the mode's part (the event comes from drive())"""
        self.charge = max(0.0, self.charge - self.use(speed, mode))
        b = int(blocker_body)
        import mujoco as mj
        ball = (b >= 0 and model.body_mass[b] <= BALL_MAX_KG and model.body_jntnum[b] == 1
                and model.jnt_type[model.body_jntadr[b]] == mj.mjtJoint.mjJNT_FREE)
        s = max(0.0, speed * (1.0 + self.sigma_rel * float(self.rng.standard_normal())))
        play = self.sigma_play * float(self.rng.standard_normal())
        self.start(model, mode, self.force(s, mode), play, t,
                   info=dict(mode=mode, speed_cmd=round(speed, 4), ball=bool(ball), speed_set=round(s, 4),
                             dir_err_deg=round(math.degrees(play), 3)))

    def start(self, model, mode, F, play, t, info=None):
        """the coil's pulse at force F (N), the part's line of motion yawed by `play` (rad) for this shot (also the
        calibration's entry: tools/kick_calib.py)"""
        P = self.parts[mode]
        P.yaw(model, play)
        self.active = dict(mode=mode, part=P, F=float(F), t0=float(t), touched=-1, t_last=None, on=True, t_main=None,
                           J=float(F) * self.pulse,
                           info=dict(info or dict(mode=mode, ball=False)))

    def _touching(self, data, geom):
        """the ball body in contact with this geom, or -1 (the contacts of the last physics step)"""
        nc = data.ncon
        if not nc:
            return -1
        g = data.contact.geom[:nc]
        for gb, body in self.balls:
            if (((g[:, 0] == geom) & (g[:, 1] == gb)) | ((g[:, 1] == geom) & (g[:, 0] == gb))).any():
                return body
        return -1

    def drive(self, model, data, t):
        """every physics step while a discharge is active: the coil's force and the contact watch. Returns the
        "kicked" event's fields when the discharge is over, else None."""
        a = self.active
        P = a["part"]
        q = float(data.qpos[P.qadr])
        f = 0.0
        if a["on"]:
            if a["t_main"] is None and (q >= self.soft_q or t - a["t0"] >= self.soft_s):
                a["t_main"] = t                               # the plunger is in the coil's strong range
            if a["t_main"] is None:
                f = min(a["F"], self.soft_f)
            else:
                tau = t - a["t_main"] + 0.5 * self.dt         # the strong part's time at this step's midpoint
                f = a["F"] * min(1.0, tau / self.rise) ** 2 if self.rise > 0.0 else a["F"]
                f = min(f, a["J"] / self.dt)                  # the strong part's impulse F x pulse_s
                a["J"] -= f * self.dt
                if a["J"] <= 1e-12:
                    a["on"] = False                           # the discharge is over
            if q >= P.stroke:
                a["on"], f = False, 0.0                       # the part on its end stop
        data.ctrl[P.aid] = f
        b = self._touching(data, P.geom)
        if b >= 0:
            a["touched"], a["t_last"] = b, t
        elif not a["on"] and data.qvel[P.vadr] <= 0.0:       # coil off, the part on its way back, no ball on it
            return self.finish(model, data)
        if t - a["t0"] > self.timeout:
            return self.finish(model, data)
        return None

    def finish(self, model, data):
        a, self.active = self.active, None
        P = a["part"]
        data.ctrl[P.aid] = 0.0
        out = dict(a["info"])
        out["t"] = round(a["t_last"] if a["t_last"] is not None else a["t0"], 4)
        out["t_fire"] = round(a["t0"], 4)
        out["drive_n"] = round(a["F"], 3)
        b = a["touched"]
        out["touched"] = b >= 0
        if b >= 0:
            dof = int(model.jnt_dofadr[model.body_jntadr[b]])
            v = data.qvel[dof:dof + 3]
            out.update(ball_body=int(b), speed=round(float(np.linalg.norm(v)), 4), v_ball=np.round(v, 4).tolist())
        return out

    def cancel(self, model, data):
        """drop a discharge in progress (a teleport of the robot)"""
        if self.active is not None:
            P = self.active["part"]
            data.ctrl[P.aid] = 0.0
            self.active = None
