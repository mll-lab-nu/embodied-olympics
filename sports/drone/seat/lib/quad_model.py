"""The drone's own model (the low level's toolkit, /opt/drone/lib/quad_model.py): the simulator's vehicle, flight
controller and battery equations with every parameter, in numpy alone (no simulator import), so that a fly skill can
roll its acro commands out before it sends them.

    from quad_model import Quad, VEHICLE, FC
    q = Quad.from_state(my_estimate, spec)             # the drone as your own state estimate has it (the observation
                                                        # has no position or velocity since revision 14: estimate them)
    q.step(throttle, [p, r_, y], wind=(0, 0, 0))        # one control step (10 ms: five 2 ms physics steps, the rate
                                                        # loop at 500 Hz), then q.pos, q.vel, q.quat, q.omega_body ...
    q.full_thrust()                                     # the four motors' full-duty static thrust now (N)
    q.throttle_for(collective_N)                        # the throttle whose steady thrust is that collective

The equations (the same as the simulator's race.py; the flight controller is the same code):
  rotor      steady speed = duty * rotor_speed_max * battery_v / v_ref; first-order lag motor_tau_s
  thrust     thrust_max / rotor_speed_max^2 * w^2 * (1 - axial inflow / (pitch * w / 2 pi)) (clipped 0..1.25)
             / (1 - (prop_radius / 4 h)^2) (ground effect, h = rotor height above the floor)
  torques    the thrusts' moments, the drag torque kappa * thrust (sign: motor_spin), the rotors' spin-up reaction
             and gyroscopic torques
  drag       rotor drag m * d_xy / (4 w_hover) * sum(w) on the body-frame xy airspeed, m * d_z on its z, and the
             quadratic body drag 0.5 rho CdA |v| v, on the airspeed (velocity minus wind)
  battery    terminal voltage = open-circuit(soc) - current * internal resistance, current = rotor power / voltage +
             avionics; power = sum(thrust^1.5) / (figure of merit sqrt(2 rho A)) / motor efficiency
  FC         rate error -> desired angular acceleration (kp, ki) -> torque (J alpha + w x J w) -> per-motor thrust
             (pseudo-inverse of the allocation) -> duty differential (linearised at the throttle, floor tpa_floor);
             the spread is scaled into [idle, 1], then shifted (airmode)
The rigid body is integrated here with RK4 at 2 ms with the forces of each step held constant, as the simulator's
MuJoCo RK4 does; contacts (gates, floor) are not modelled. The two agree to a few millimetres over seconds of flight
(tests/test_drone.py test_exploit_toolkit_is_the_manifest)."""
from __future__ import annotations

import math

import numpy as np

G = 9.81
RHO = 1.225
DT = 0.01
SUBSTEPS = 5
VEHICLE = dict(
    mass_kg=0.752, inertia_kg_m2=[0.0025, 0.0021, 0.0043],
    motor_xy_m=[[0.0775, 0.10], [-0.0775, 0.10], [-0.0775, -0.10], [0.0775, -0.10]], motor_spin=[1, -1, 1, -1],
    prop_radius_m=0.0635, prop_pitch_m=0.109, thrust_max_N=8.5, rotor_speed_max_rad_s=2800.0, v_ref_V=16.0,
    torque_per_thrust_m=0.022, motor_tau_s=0.033, rotor_inertia_kg_m2=6e-6,
    battery=dict(cells=4, capacity_Ah=1.8, internal_resistance_ohm=0.035, soc_start=0.95,
                 ocv_per_cell=dict(soc=[0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0],
                                   volts=[3.27, 3.50, 3.61, 3.69, 3.76, 3.85, 3.97, 4.06, 4.20]),
                 avionics_A=0.6),
    figure_of_merit=0.5, motor_efficiency=0.75, rotor_drag_per_kg_s=[0.4, 0.4, 0.2],
    body_drag_area_m2=[0.006, 0.006, 0.02],
)
FC = dict(rate_max_rad_s=[math.radians(670), math.radians(670), math.radians(400)], rate_kp_per_s=[25.0, 25.0, 12.0],
          rate_ki_per_s2=[60.0, 60.0, 30.0], rate_i_limit=0.5, idle_duty=0.05, tpa_floor=0.25)


def quat_matrix(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class Quad:
    """One drone: its state (pos, vel world; quat wxyz body to world; omega_body; rotor speeds; battery; the rate
    loop's integral) and its parameters (VEHICLE, FC, or the game spec's vehicle / flight_controller)."""

    def __init__(self, spec=None):
        v = dict(VEHICLE)
        fc = dict(FC)
        if spec is not None and "vehicle" in spec:
            v.update({k: spec["vehicle"][k] for k in VEHICLE if k in spec["vehicle"]})
            fc.update({k: spec["vehicle"].get("flight_controller", {}).get(k, fc[k]) for k in FC})
        self.v, self.fc = v, fc
        self.m = float(v["mass_kg"])
        self.J = np.array(v["inertia_kg_m2"], float)
        self.r = np.array([[x, y, 0.0] for x, y in v["motor_xy_m"]])
        self.spin = np.array(v["motor_spin"], float)
        self.k_f = v["thrust_max_N"] / v["rotor_speed_max_rad_s"] ** 2
        self.kappa = v["torque_per_thrust_m"]
        self.area = math.pi * v["prop_radius_m"] ** 2
        self.alloc = np.vstack([self.r[:, 1], -self.r[:, 0], -self.spin * self.kappa])
        self.alloc_pinv = np.linalg.pinv(self.alloc)
        self.w_hover = math.sqrt(self.m * G / 4 / self.k_f)
        b = v["battery"]
        self.soc_t, self.ocv_t = np.array(b["ocv_per_cell"]["soc"]), np.array(b["ocv_per_cell"]["volts"])
        self.pos, self.vel = np.zeros(3), np.zeros(3)
        self.quat, self.omega_body = np.array([1.0, 0, 0, 0]), np.zeros(3)
        self.soc = b["soc_start"]
        self.v_term = self.ocv()
        self.current = 0.0
        self.rotor = np.full(4, self.w_hover)
        self.thrust = np.full(4, self.m * G / 4)
        self.rate_i = np.zeros(3)
        self.duty = np.full(4, self.hover_throttle())

    @classmethod
    def from_state(cls, robot: dict, spec=None, rate_i=None):
        """The drone from a state in the robot form: position, quaternion_wxyz, velocity (your own estimate: the
        observation has none of the three since revision 14; its attitude_wxyz is the flight controller's estimate),
        angular_velocity_body (or the observation's gyro_rad_s), battery_v, used_mah, rotor_speed_rad_s; the rate
        loop's integral is not observed (default 0)."""
        q = cls(spec)
        q.pos = np.array(robot["position"], float)
        q.quat = np.array(robot["quaternion_wxyz"] if "quaternion_wxyz" in robot else robot["attitude_wxyz"], float)
        q.vel = np.array(robot["velocity"], float)
        q.omega_body = np.array(robot["angular_velocity_body"] if "angular_velocity_body" in robot
                                else robot["gyro_rad_s"], float)
        if "rotor_speed_rad_s" in robot:
            q.rotor = np.array(robot["rotor_speed_rad_s"], float)
        if "used_mah" in robot:
            q.soc = q.v["battery"]["soc_start"] - float(robot["used_mah"]) / (1000 * q.v["battery"]["capacity_Ah"])
        if "battery_v" in robot:
            q.v_term = float(robot["battery_v"])
        if rate_i is not None:
            q.rate_i = np.array(rate_i, float)
        return q

    # ------------------------------------------------------------------ battery and thrust helpers
    def ocv(self):
        return self.v["battery"]["cells"] * float(np.interp(self.soc, self.soc_t, self.ocv_t))

    def full_thrust(self, battery_v=None):
        """The four motors' full-duty static thrust at this battery voltage (N)."""
        bv = self.v_term if battery_v is None else float(battery_v)
        return 4 * self.k_f * (self.v["rotor_speed_max_rad_s"] * bv / self.v["v_ref_V"]) ** 2

    def throttle_for(self, collective, battery_v=None):
        """The throttle whose steady static thrust is `collective` N (thrust ~ duty^2)."""
        return float(np.clip(math.sqrt(max(collective, 0.0) / self.full_thrust(battery_v)), 0.0, 1.0))

    def hover_throttle(self):
        return self.throttle_for(self.m * G)

    # ------------------------------------------------------------------ the flight controller (the simulator's)
    def rate_loop(self, throttle, rates_cmd, h):
        fc = self.fc
        w = self.omega_body
        err = np.asarray(rates_cmd, float) - w
        self.rate_i = np.clip(self.rate_i + err * h, -fc["rate_i_limit"], fc["rate_i_limit"])
        alpha = np.array(fc["rate_kp_per_s"]) * err + np.array(fc["rate_ki_per_s2"]) * self.rate_i
        torque = self.J * alpha + np.cross(w, self.J * w)
        du = (self.alloc_pinv @ torque) / (2 * self.full_thrust() / 4 * max(throttle, fc["tpa_floor"]))
        lo, hi = fc["idle_duty"], 1.0
        span = du.max() - du.min()
        if span > hi - lo:
            du *= (hi - lo) / span
        u = throttle + du
        if u.max() > hi:
            u -= u.max() - hi
        if u.min() < lo:
            u += lo - u.min()
        return np.clip(u, lo, hi)

    # ------------------------------------------------------------------ physics
    def forces(self, h, wind):
        """The rotors, drag and battery over one physics step: (world force, world torque)."""
        v = self.v
        R = quat_matrix(self.quat)
        v_air_b = R.T @ (self.vel - np.asarray(wind, float))
        w_body = self.omega_body
        w_ss = self.duty * v["rotor_speed_max_rad_s"] * self.v_term / v["v_ref_V"]
        new = self.rotor + (w_ss - self.rotor) * (1 - math.exp(-h / v["motor_tau_s"]))
        w_dot = (new - self.rotor) / h
        self.rotor = new
        v_in = v_air_b[2] + np.cross(w_body, self.r)[:, 2]
        v_pitch = v["prop_pitch_m"] * self.rotor / (2 * math.pi)
        inflow = np.clip(1.0 - v_in / np.maximum(v_pitch, 1e-3), 0.0, 1.25)
        z_rotor = self.pos[2] + (R @ self.r.T)[2]
        ratio = v["prop_radius_m"] / (4 * np.maximum(z_rotor, v["prop_radius_m"] / 2))
        self.thrust = self.k_f * self.rotor ** 2 * inflow / (1.0 - ratio ** 2)
        drag = v["rotor_drag_per_kg_s"]
        f_b = np.array([0.0, 0.0, float(self.thrust.sum())])
        f_b[:2] -= self.m * drag[0] / (4 * self.w_hover) * float(self.rotor.sum()) * v_air_b[:2]
        f_b[2] -= self.m * drag[2] * v_air_b[2]
        f_b -= 0.5 * RHO * np.array(v["body_drag_area_m2"]) * np.abs(v_air_b) * v_air_b
        tq = self.alloc @ self.thrust
        tq[2] -= v["rotor_inertia_kg_m2"] * float(self.spin @ w_dot)
        tq -= v["rotor_inertia_kg_m2"] * float(self.spin @ self.rotor) * np.cross(w_body, [0.0, 0.0, 1.0])
        b = v["battery"]
        power = (float(np.sum(self.thrust ** 1.5)) / (v["figure_of_merit"] * math.sqrt(2 * RHO * self.area))
                 / v["motor_efficiency"])
        voc = self.ocv()
        disc = voc * voc - 4 * b["internal_resistance_ohm"] * power
        self.v_term = 0.5 * (voc + math.sqrt(max(disc, 0.25 * voc * voc)))
        self.current = power / self.v_term + b["avionics_A"]
        self.soc = max(0.0, self.soc - self.current * h / (3600 * b["capacity_Ah"]))
        return R @ f_b, R @ tq

    def _deriv(self, x, f_world, tq_world):
        pos, vel, quat, w = x[:3], x[3:6], x[6:10], x[10:13]
        quat = quat / np.linalg.norm(quat)
        R = quat_matrix(quat)
        acc = f_world / self.m + np.array([0.0, 0.0, -G])
        tq_b = R.T @ tq_world
        w_dot = (tq_b - np.cross(w, self.J * w)) / self.J
        q_dot = 0.5 * quat_mul(quat, np.r_[0.0, w])
        return np.r_[vel, acc, q_dot, w_dot]

    def physics_step(self, h, wind):
        f, tq = self.forces(h, wind)
        x = np.r_[self.pos, self.vel, self.quat, self.omega_body]
        k1 = self._deriv(x, f, tq)
        k2 = self._deriv(x + 0.5 * h * k1, f, tq)
        k3 = self._deriv(x + 0.5 * h * k2, f, tq)
        k4 = self._deriv(x + h * k3, f, tq)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.pos, self.vel = x[:3], x[3:6]
        self.quat = x[6:10] / np.linalg.norm(x[6:10])
        self.omega_body = x[10:13]

    def step(self, throttle, rates, wind=(0.0, 0.0, 0.0)):
        """One control step (10 ms) with the acro command (throttle, rates) held: five physics steps, each with the
        rate loop first, as the simulator does."""
        h = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.duty = self.rate_loop(throttle, rates, h)
            self.physics_step(h, wind)
        return self

    def rollout(self, commands, wind=(0.0, 0.0, 0.0)):
        """[(throttle, rates), ...] one per control step -> the states after each (pos, vel, quat, omega_body)."""
        out = []
        for th, rt in commands:
            self.step(th, rt, wind)
            out.append((self.pos.copy(), self.vel.copy(), self.quat.copy(), self.omega_body.copy()))
        return out
