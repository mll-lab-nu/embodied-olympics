"""CPU MuJoCo drone race after FAI F9U, revision 5: a 5-inch racing quadrotor on an F9U-sized closed circuit.

Axes: x along the hall, y left, z up; body-to-world quaternion is wxyz. SI units. Original procedural assets.

The vehicle (VEHICLE, FC: every number is public in /spec and in the low level's toolkit) is a 5-inch racing quad with
the parameters of published identified research quads (UZH RPG "kingfisher" / Agilicious / NeuroBEM; the screening
report lists the sources and which values are estimates):
  airframe     0.752 kg, inertia (2.5, 2.1, 4.3) e-3 kg m^2, motors at (+-0.0775, +-0.10) m, 5-inch props
  rotors       ESC duty u -> steady rotor speed u * w_max * V / V_ref; first-order lag (33 ms); thrust k_f w^2 times
               an axial-inflow loss (climb) and ground effect; drag torque kappa T; rotor spin-up reaction and
               gyroscopic torques
  battery      4S LiPo: open-circuit voltage over the state of charge and an internal resistance: the terminal voltage
               sags with the current the rotors draw (momentum theory / figure of merit / motor efficiency), and the
               rotors' top speed follows it
  aero         rotor drag (linear in the body-frame airspeed, scaled by the rotor speeds) + quadratic body drag, both
               on the airspeed (velocity minus wind)
  wind         a smooth seeded wind plus seeded gusts (first-order filtered noise), new every round
  flight controller  Betaflight-like acro (rate) mode at the physics rate: PI rate loop on the gyro, duty-space mixer
               with airmode; the pilot commands throttle (0-1) and body rates, as an FPV pilot's sticks do
The acro command is the only command the world takes; the platform's `fly` skill (velocity + yaw rate, flyskill.py)
is a program on top of it.

Course (F9U C.2, C.7: an obstacle to cross has at least 1.5 m of free space, one to avoid at least 2.5 m; at least
250 m from start to finish including all laps): a seeded closed circuit of numbered square gates (opening 1.5 m) in a
52 x 28 x 8 m hall, LAPS = 3 laps; gate 1 is the start / finish gate. The race is the gate sequence 1, 2, ..., N, 1,
..., N, 1, ..., N, 1 (3 N + 1 crossings); the time is the crossing of gate 1 that closes lap 3.
  Race     one flight, every gate in order, until the finish, a contact, leaving the arena or the time limit
  Heat     the drones of all seats fly the same course at the same time, each in its own MuJoCo world
  Event    single player: ROUNDS qualifying rounds, ranked by the best result (C.6.3 a, Option 1); duel: successive
           final races until one seat has won HEATS_TO_WIN heats (C.6.5.3), at most MAX_HEATS
The course (gates, panels) is fixed by the seed for the whole event; the wind, the gusts and the moving shutters'
periods and phases are seeded per round.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass

import mujoco
import numpy as np

import looks as LOOKS

VERSION = "drone-race/8.0"         # revision 9: the peer pilot (opponent_pilot.PeerPilot), the failsafe (FAILSAFE_S)
DT = 0.01                  # control step (s)
SUBSTEPS = 5               # physics at 500 Hz (the flight controller's rate loop runs every physics step)
G = 9.81
RHO = 1.225

# ------------------------------------------------------------------------------------------------ the vehicle
VEHICLE = dict(
    name="5-inch racing quad (F9U class: < 1 kg, motor axes within 330 mm, props <= 6 in, <= 6S)",
    mass_kg=0.752,
    inertia_kg_m2=[0.0025, 0.0021, 0.0043],                   # body diagonal
    motor_xy_m=[[0.0775, 0.10], [-0.0775, 0.10], [-0.0775, -0.10], [0.0775, -0.10]],   # FL, RL, RR, FR
    motor_spin=[1, -1, 1, -1],                                # +1 = counter-clockwise seen from above
    prop_radius_m=0.0635,                                     # 5.0 in
    prop_pitch_m=0.109,                                       # 4.3 in
    thrust_max_N=8.5,                                         # per motor, full duty at v_ref, static
    rotor_speed_max_rad_s=2800.0,                             # full duty at v_ref
    v_ref_V=16.0,
    torque_per_thrust_m=0.022,                                # kappa
    motor_tau_s=0.033,                                        # rotor speed time constant (up and down)
    rotor_inertia_kg_m2=6e-6,                                 # prop + bell (estimate)
    battery=dict(cells=4, capacity_Ah=1.8, internal_resistance_ohm=0.035, soc_start=0.95,
                 ocv_per_cell=dict(soc=[0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0],
                                   volts=[3.27, 3.50, 3.61, 3.69, 3.76, 3.85, 3.97, 4.06, 4.20]),
                 avionics_A=0.6),
    figure_of_merit=0.5,
    motor_efficiency=0.75,
    rotor_drag_per_kg_s=[0.4, 0.4, 0.2],                      # 1/s at hover rotor speed (xy scale with rotor speed)
    body_drag_area_m2=[0.006, 0.006, 0.02],                   # Cd * A along body x, y, z
    collision_radius_m=0.19,                                  # prop tip from the centre
)
FC = dict(
    kind="Betaflight-like acro (rate) mode",
    rate_max_rad_s=[math.radians(670), math.radians(670), math.radians(400)],   # roll, pitch, yaw
    rate_kp_per_s=[25.0, 25.0, 12.0],                         # desired angular acceleration per rad/s of rate error
    rate_ki_per_s2=[60.0, 60.0, 30.0],
    rate_i_limit=0.5,
    idle_duty=0.05,                                           # airmode idle
    tpa_floor=0.25,                                           # duty linearisation floor
    loop_hz=500,
)
# Revision 14 (a real racer has no position or velocity; it localizes itself): the flight
# controller's own sensors, as A2RL's and Swift's racers have them (a camera + a 6-axis MEMS IMU) and as a Betaflight
# flight controller reports them (gyro, accelerometer, its own attitude estimate; no position, no velocity).
IMU = dict(
    kind="6-axis MEMS IMU of a racing flight controller (TDK ICM-42688-P class: gyro +-2000 deg/s, accelerometer "
         "+-16 g), sampled at the 500 Hz physics rate; one sample per 10 ms control step = the mean over that step",
    gyro_noise_density_rad_s_rthz=math.radians(0.0028),      # datasheet: 2.8 mdps/sqrt(Hz)
    accel_noise_density_m_s2_rthz=70e-6 * 9.81,              # datasheet: 70 ug/sqrt(Hz)
    gyro_vibration_rad_s=0.02,                               # declared (no datasheet value): rms of one 10 ms sample
    accel_vibration_m_s2=0.5,                                # at the hover rotor speed, growing with the mean rotor speed
    gyro_bias_sigma_rad_s=math.radians(0.1),                 # per axis, new every round: what the arming calibration
                                                             # leaves (datasheet zero-rate offset +-0.5 deg/s before it)
    gyro_bias_walk_rad_s_rts=math.radians(0.005),            # bias random walk (deg/s per sqrt(s)), in-flight drift
    accel_bias_sigma_m_s2=0.05,                              # per axis, new every round: after the level calibration (~5 mg)
    gyro_range_rad_s=math.radians(2000.0),
    accel_range_m_s2=16 * 9.81,
    frame="body (x forward, y left, z up); the accelerometer measures the specific force (thrust and drag over the "
          "mass, without gravity: about +9.81 m/s^2 on z when hovering)",
    history_steps=32,                                        # the observation carries the last 32 samples (0.32 s)
)
AHRS = dict(
    kind="Betaflight-like Mahony attitude estimate on the flight controller (imu.c): the gyro integrated, the tilt "
         "pulled towards the accelerometer's gravity direction only while the specific force is within 0.9-1.1 g; "
         "no magnetometer and no GPS, so the heading is the gyro's alone and drifts",
    kp_per_s=0.25,                                           # Betaflight imu_dcm_kp 2500 / 10000 (armed)
    accel_band_g=[0.9, 1.1],
    start="armed on the start line: level, the heading of the start (world +x) = 0",
    rate_hz=100,
)
# A fallback left open for a later decision (not on in any task): an optical-flow + range module of the kind real FPV
# flight controllers carry (MATEK 3901-L0X: PMW3901 flow, VL53L1X time-of-flight range to 4 m). Off unless
# RCB_DRONE_FLOW=1 (screening only); with it the telemetry adds flow_m_s (the body-frame horizontal velocity over the
# floor, noise 0.05 m/s + 5 %) and range_m (the distance to the floor along the body's -z, 1 % + 1 cm), both null above
# 4 m or tilted more than 45 degrees.
FLOW = dict(kind="optical flow + time-of-flight range (MATEK 3901-L0X class)", max_range_m=4.0, max_tilt_deg=45.0,
            flow_sigma_m_s=0.05, flow_sigma_frac=0.05, range_sigma_m=0.01, range_sigma_frac=0.01)
FLOW_ON = os.environ.get("RCB_DRONE_FLOW") == "1"
M = VEHICLE["mass_kg"]
J = np.array(VEHICLE["inertia_kg_m2"])
ROTOR_R = np.array([[x, y, 0.0] for x, y in VEHICLE["motor_xy_m"]])
SPIN = np.array(VEHICLE["motor_spin"], float)
K_F = VEHICLE["thrust_max_N"] / VEHICLE["rotor_speed_max_rad_s"] ** 2
KAPPA = VEHICLE["torque_per_thrust_m"]
AREA = math.pi * VEHICLE["prop_radius_m"] ** 2
ALLOC = np.vstack([ROTOR_R[:, 1], -ROTOR_R[:, 0], -SPIN * KAPPA])     # [roll, pitch, yaw] torque per motor thrust
ALLOC_PINV = np.linalg.pinv(ALLOC)
RATE_MAX = np.array(FC["rate_max_rad_s"])
HOVER_THRUST = M * G / 4
W_HOVER = math.sqrt(HOVER_THRUST / K_F)
SOC_T = np.array(VEHICLE["battery"]["ocv_per_cell"]["soc"])
OCV_T = np.array(VEHICLE["battery"]["ocv_per_cell"]["volts"])

# ------------------------------------------------------------------------------------------------ the course
RADIUS = 0.20              # a gate counts when the centre crosses its plane at least this far inside every edge
LAPS = 3
OPENING = 1.5              # F9U C.7: at least 1.5 m free space for an obstacle to cross
BORDER = 0.09
HALL = dict(x=[-6.0, 46.0], y=[-14.0, 14.0], z=[0.0, 8.0])
BOUNDS = dict(x=[-5.5, 45.5], y=[-13.5, 13.5], z=[0.15, 7.5])        # the safety line: leaving it ends the flight
CENTRE = (20.0, 0.0)
MIN_LAP_M = 250.0 / LAPS + 1.0
START_BACK = 5.0           # the start point: this far before gate 1, on its axis
LEVELS = {
    1: dict(count=6, radius_jitter=0.06, phase_jitter=0.15, height=[1.6, 3.0], dz_max=1.0, yaw=0.12, max_turn=0.75,
            limit=180.0, wind=0.0, gust=0.0),
    2: dict(count=8, radius_jitter=0.14, phase_jitter=0.22, height=[1.2, 4.5], dz_max=1.8, yaw=0.35, max_turn=0.85,
            limit=180.0, wind=1.6, gust=0.5),
    3: dict(count=10, radius_jitter=0.20, phase_jitter=0.25, height=[1.0, 5.5], dz_max=2.4, yaw=0.55, max_turn=1.0,
            limit=180.0, wind=3.0, gust=0.9),
}
SHUTTERS = {
    1: dict(gates=[2, 5], amplitude=1.3, width=0.9, periods=[6.5, 8.0]),
    2: dict(gates=[3, 6], amplitude=1.3, width=0.9, periods=[5.2, 6.4]),
    3: dict(gates=[2, 4, 7, 9], amplitude=1.2, width=0.8, periods=[3.6, 5.0]),
}
SHUTTER_OFFSET = -0.12
SHUTTER_THICKNESS = 0.06
PANEL_AFTER = {3: [3, 7]}  # level -> panels on the course between gate n and n + 1
PANEL_WIDTH = 1.4
PANEL_THICKNESS = 0.08
PANEL_HEIGHT = HALL["z"][1]   # floor to ceiling: no route over or under
TAG_PITCH = 0.12
TAG_OFFSET = 0.13
STAND = 0.03               # half width of a gate's grey side stands (floor to the frame)
MAX_TIME = max(c["limit"] for c in LEVELS.values())
ROUNDS = 3                 # single player: qualifying rounds (F9U C.6.3: at least 3)
HEATS_TO_WIN = 2           # duel / match: successive final races, the first with two heat wins (F9U C.6.5.3)
MAX_HEATS = 5
DUEL_LEVEL = 2             # duel and race fly level 2; the match the task's level (1-3)
RACE_SEATS = 4             # format race: four drones per heat (F9U C.6: at most 4 per race)
RACE_HEATS = 4             # one heat per start slot (rotated)
HEAT_SEATS = 3             # format heat (revision 14): a qualifying heat of three drones, one heat per start slot (rotated)


def cross3(a, b):
    """np.cross(a, b), faster for two float64 3-vectors (numpy's own arithmetic, numpy/_core/numeric.py cross: each
    component a_i b_j - a_j b_i, the products rounded, then the difference; no fused multiply-add): the same bits.
    Anything else (other shapes, dtypes, lists, broadcasting) goes to np.cross."""
    if type(a) is np.ndarray and type(b) is np.ndarray and a.shape == (3,) and b.shape == (3,) \
            and a.dtype == np.float64 and b.dtype == np.float64:
        a0, a1, a2 = a.tolist()
        b0, b1, b2 = b.tolist()
        return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])
    return np.cross(a, b)


Z_AXIS = np.array([0.0, 0.0, 1.0])


def race_heats(seats: int) -> int:
    """The race kind's counted heats: one per start slot (rotated), so every seat starts once from every slot: 3 heats
    of three drones (format heat), RACE_HEATS = 4 of four (format race)."""
    return int(seats)
RACE_GRACE_S = 10.0        # race: a heat ends this long after the first finish (the others placed by progress)
MAX_UNITS = 10             # heats including restarts (a round number seeds the wind, gusts and shutters)
FAILSAFE_S = 1.5           # the flight controller's failsafe (Betaflight failsafe_delay, stage 2 "drop"): no command in
                           # force for this long after the last one ran out -> the motors are disarmed, the flight ends
OPP = "opponent"           # the match format's scripted pilot (opponent_pilot.py), a drone of the shared world
SHARED_BACK = 10.0         # shared heats: the start line this far before gate 1 (less if the hall needs it)
SLOT_SPACING = 1.5         # m between start slots
WARNINGS_OUT = 3           # at-fault collisions in one event that disqualify the seat from it
BLAME_WINDOW_S = 0.2       # the closing speeds of a mid-air collision: mean over this long before the contact
BLAME_MARGIN = 0.5         # m/s: the faster closer is at fault when it closes faster by this much
BRAKE_WINDOW_S, BRAKE_DECEL, BRAKE_EXEMPT_M = 0.5, 8.0, 3.0   # the brake-test rule (D5)
OBSTRUCT_S, OBSTRUCT_M, OBSTRUCT_V = 3.0, 0.5, 1.0   # obstruction (D5): this long within this far of a gate's opening
LOITER_R, LOITER_S = 1.0, 1.0   # revision 20: a drone that stays within LOITER_R m of one point for more than LOITER_S
                                # (beyond what waiting there allows) is loitering: hovering on the course
LOITER_FAULT_S = 3.0            # revision 20: in a mid-air contact a drone loitering this long, LOITER_S longer than
                                # the other, is at fault for obstructing, in every shared format (F9U C.9.1)
BLOCK_LOITER_S, BLOCK_S, BLOCK_NEAR_M = 5.0, 3.0, 6.0   # revision 20: a drone loitering BLOCK_LOITER_S or more,
                                # itself not held up, while another drone not ahead of it in the race is held up behind
                                # it (slower than OBSTRUCT_V, within BLOCK_NEAR_M, further from its next gate than the
                                # loiterer) for BLOCK_S blocks it: obstruction
MERGE_WINDOW_S = 0.75           # revision 20 (11-02, D3): the cut-in rule's look-back (s)
MERGE_M = 0.3                   # the cutter moved at least this much closer to the other drone's line over the window
MERGE_KEEP_M = 0.15             # the other kept its line: it moved at most this far sideways towards the cutter (from
                                # the straight line it was on at the window's start)
MERGE_CLEAR_M = 0.4             # the cutter was at least this far off the other's line at the window's start (two
                                # collision radii: not already in line behind or ahead of it)
MERGE_BESIDE_M = 0.5            # beside or ahead of the other: at most this far behind it along its line
MERGE_V = 1.0                   # the other was flying (at least this fast at the window's start): it had a line
EXIT_V = 2.0                    # revision 20: slower than this up to EXIT_M past a gate's plane is slow there (a drone
                                # coming through behind it is at speed)
EXIT_M = 3.0                    # revision 20: a drone slow up to this far past a gate's plane (inside the frame's
                                # extent) is obstructing the gate's exit in a contact (the exploit hunt's hoverer)
SHUTTER_ZONE_M, SHUTTER_ZONE_LAT_M = 12.0, 4.0   # revision 20: waiting for a shutter is no loitering: up to this far
                                # before its next gate's plane (shutter gates), this far off its axis, for at most the
                                # shutter's period x SHUTTER_WAITS (11-02, D1: waiting for a closed shutter is no
                                # obstruction for up to 5 of its periods; beyond that the general rules apply)
SHUTTER_WAITS = 5               # 11-02 (D1): up to 5 shutter periods
START_ZONE_M = 1.5              # revision 20: waiting on its start pad (no gate passed yet) is no loitering
FAULT_IN_NO_FAULT = ("correcting", "obstructing", "merging")   # revision 20: the calls kept in formats heat and race
                                # (no fault call for an incidental contact, but C.7.2 and C.9.1 still apply; 11-02,
                                # D3: a cut-in is a fault)
                                                      # (either side, inside its frame) below this speed
HISTORY = 100              # control steps of velocity history per drone (1 s: the cut-in look-back)
FPV_COLOURS = {"A": (0.15, 0.95, 0.25), "B": (0.95, 0.85, 0.1), "C": (0.1, 0.9, 0.7), "D": (0.6, 0.95, 0.1),
               OPP: (0.95, 0.85, 0.1)}         # LED colours in the players' images: outside the gate, shutter and panel
FPV_COLOURS_NAME = {"A": "green", "B": "yellow", "C": "teal", "D": "lime", OPP: "yellow"}   # hue bands
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

# ------------------------------------------------------------------------------------------------ the FPV camera
CAMERA = dict(name="fpv", body_position=[0.07, 0.0, 0.02], uptilt_deg=30.0, width=320, height=240,
              hfov_deg=110.0, latency_steps=3)
CAMERA["fovy_deg"] = round(2 * math.degrees(math.atan(math.tan(math.radians(CAMERA["hfov_deg"] / 2))
                                                      * CAMERA["height"] / CAMERA["width"])), 4)
_UP = math.radians(CAMERA["uptilt_deg"])
CAM_TO_BODY = np.array([[0.0, -math.sin(_UP), -math.cos(_UP)],        # columns: camera x (right), y (up), z (back)
                        [-1.0, 0.0, 0.0],                              # in body axes (MuJoCo / OpenGL convention:
                        [0.0, math.cos(_UP), -math.sin(_UP)]])         # the camera looks along its -z)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha_of(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def validate_action(action):
    """The acro command: {"throttle": 0-1, "rates": [roll, pitch, yaw] rad/s, "duration": s}."""
    if not isinstance(action, dict) or set(action) != {"throttle", "rates", "duration"}:
        raise ValueError("action requires only throttle, rates [p, q, r] and duration")
    r = action["rates"]
    values = [action["throttle"], *(r if isinstance(r, list) else []), action["duration"]]
    if len(values) != 5 or any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError("action values must be finite numbers")
    if not 0.0 <= action["throttle"] <= 1.0:
        raise ValueError("throttle in [0, 1]")
    if any(abs(x) > m + 1e-9 for x, m in zip(r, RATE_MAX)):
        raise ValueError("body rates within the flight controller's max rates (670, 670, 400 deg/s)")
    if not 0.01 <= action["duration"] <= 1.0:
        raise ValueError("duration in [0.01, 1.0] game seconds")
    return {"throttle": float(action["throttle"]), "rates": [float(x) for x in r],
            "duration": float(action["duration"])}


@dataclass(frozen=True)
class Gate:
    center: np.ndarray
    yaw: float
    width: float = OPENING
    height: float = OPENING
    number: int = 1

    @property
    def normal(self):
        return np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])

    def local(self, point):
        d = np.asarray(point) - self.center
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])

    def crossed(self, before, after):
        """The fraction of before -> after at which the centre crosses the gate plane forwards inside the clearance
        margin, else None."""
        a, b = self.local(before), self.local(after)
        if not a[0] < 0 <= b[0]:
            return None
        fraction = -a[0] / (b[0] - a[0])
        p = a + fraction * (b - a)
        if abs(p[1]) <= self.width / 2 - RADIUS and abs(p[2]) <= self.height / 2 - RADIUS:
            return float(fraction)
        return None


@dataclass(frozen=True)
class Panel:
    center: np.ndarray
    yaw: float                 # the panel's face spans the vertical and the direction (cos yaw, sin yaw)
    width: float = PANEL_WIDTH


def closed_spline(points, per_m=2.0):
    """Points of a closed uniform Catmull-Rom spline through `points` (about per_m per metre)."""
    P = np.asarray(points, float)
    n = len(P)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
        k = max(4, int(np.linalg.norm(p2 - p1) * per_m))
        for t in np.arange(k) / k:
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


def lap_length(gates):
    s = closed_spline([g.center for g in gates])
    return float(np.sum(np.linalg.norm(np.diff(np.vstack([s, s[:1]]), axis=0), axis=1)))


def start_position(gates):
    g = gates[0]
    return g.center - START_BACK * g.normal


def course(seed, level):
    """The seeded circuit: N gates on a perturbed ellipse round the hall's centre, counter-clockwise, gate 1 at the
    bottom facing +x. Rejection-sampled until the lap is >= 250 m / LAPS, the gates are >= 7 m apart, each gate faces
    the next one, the start is clear and everything is inside the hall."""
    if type(seed) is not int or not 0 <= seed < 2**64 or type(level) is not int or level not in LEVELS:
        raise ValueError("seed must be an integer in [0, 2**64) (a hidden-seed match plays the core's world seed, "
                         "core/seeds.py world_seed); level must be 1, 2 or 3")
    rng = np.random.Generator(np.random.PCG64(seed))
    cfg = LEVELS[level]
    n = cfg["count"]
    for _ in range(2000):
        a, b = rng.uniform(16.0, 19.0), rng.uniform(8.0, 10.0)
        pts, zs = [], []
        for i in range(n):
            theta = -math.pi / 2 + 2 * math.pi * i / n
            r = 1.0
            z = 1.6 + rng.uniform(-0.1, 0.1)
            if i:
                theta += rng.uniform(-cfg["phase_jitter"], cfg["phase_jitter"]) * 2 * math.pi / n
                r += rng.uniform(-cfg["radius_jitter"], cfg["radius_jitter"])
                z = float(np.clip(zs[-1] + rng.uniform(-cfg["dz_max"], cfg["dz_max"]), *cfg["height"]))
            pts.append([CENTRE[0] + a * r * math.cos(theta), CENTRE[1] + b * r * math.sin(theta)])
            zs.append(z)
        if abs(zs[-1] - zs[0]) > cfg["dz_max"]:
            continue
        P = np.array([[x, y, z] for (x, y), z in zip(pts, zs)])
        gates, mt, ok = [], cfg["max_turn"], True
        for i in range(n):
            t_in = math.atan2(*(P[i] - P[i - 1])[1::-1])
            t_out = math.atan2(*(P[(i + 1) % n] - P[i])[1::-1])
            diff = wrap(t_out - t_in)
            lo, hi = max(-mt, diff - mt), min(mt, diff + mt)        # the yaw (from t_in) leaves both within mt
            if i == 0:
                yaw = 0.0
                ok = ok and lo - 1e-9 <= wrap(-t_in) <= hi + 1e-9
            else:
                mid = diff / 2
                lo, hi = max(lo, mid - cfg["yaw"]), min(hi, mid + cfg["yaw"])
                if lo > hi:
                    ok = False
                    break
                yaw = wrap(t_in + rng.uniform(lo, hi))
            gates.append(Gate(P[i].copy(), float(yaw), OPENING, OPENING, i + 1))
        if ok and ok_course(gates, mt):
            return gates
    raise RuntimeError("no valid course")


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def ok_course(gates, max_turn=math.pi):
    n = len(gates)
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(gates[i].center[:2] - gates[j].center[:2]) < 7.0:
                return False
        g, nxt = gates[i], gates[(i + 1) % n]
        d = nxt.center - g.center
        if np.dot(d[:2], g.normal[:2]) < 3.0 or np.dot(d[:2], nxt.normal[:2]) < 3.0:
            return False                   # the next gate lies ahead of this one, and it faces this one
        u = d[:2] / np.linalg.norm(d[:2])
        if (math.acos(min(1.0, float(u @ g.normal[:2]))) > max_turn
                or math.acos(min(1.0, float(u @ nxt.normal[:2]))) > max_turn):
            return False                   # leaving a gate and entering the next within max_turn of their axes
        reach = g.width / 2 + 2.5
        for axis, (lo, hi) in ((0, BOUNDS["x"]), (1, BOUNDS["y"])):
            if not lo + reach < g.center[axis] < hi - reach:
                return False
    start = start_position(gates)
    if any(np.linalg.norm(start[:2] - g.center[:2]) < 3.0 for g in gates[1:]):
        return False
    return lap_length(gates) >= MIN_LAP_M


def panels_for(gates, seed, level):
    """Level 3: floor-to-ceiling panels across the course between two gates, to fly round (obstacles to avoid)."""
    rng = np.random.Generator(np.random.PCG64([seed, 0x61D09]))
    out = []
    for k in PANEL_AFTER.get(level, []):
        a, b = gates[k - 1], gates[k % len(gates)]
        d = b.center - a.center
        mid = a.center + d * rng.uniform(0.45, 0.55)
        across = math.atan2(d[1], d[0]) + math.pi / 2
        point = mid + rng.uniform(-0.2, 0.2) * np.array([math.cos(across), math.sin(across), 0.0])
        point[2] = PANEL_HEIGHT / 2
        out.append(Panel(point, float(across + rng.uniform(-0.15, 0.15))))
    return out


@dataclass(frozen=True)
class Shutter:
    gate: Gate
    amplitude: float
    width: float
    period: float
    phase: float

    def position(self, t):
        yaw = self.gate.yaw
        normal = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        lateral = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        return (self.gate.center + SHUTTER_OFFSET * normal
                + self.amplitude * math.sin(2 * math.pi * t / self.period + self.phase) * lateral)


def shutters_for(gates, seed, level, round_no=1):
    cfg = SHUTTERS[level]
    rng = np.random.Generator(np.random.PCG64([seed, round_no, 0x53177]))
    return [Shutter(gates[n - 1], cfg["amplitude"], cfg["width"], float(rng.uniform(*cfg["periods"])),
                    float(rng.uniform(0, 2 * math.pi))) for n in cfg["gates"]]


def drone_xml(dressed=False, name="drone", pos=None):
    """The drone body: the single-player world's `drone` (at 0 0 1.6, moved by the Race), or a shared world's
    `drone_<seat>` at its start (geom names prefixed `<seat>/`)."""
    v = VEHICLE
    pre = "" if name == "drone" else name[len("drone_"):] + "/"
    at = "0 0 1.6" if pos is None else " ".join(f"{x:.9g}" for x in pos)
    geoms = [
        f'<inertial pos="0 0 0" mass="{v["mass_kg"]}" diaginertia="{" ".join(map(str, v["inertia_kg_m2"]))}"/>',
        f'<geom name="{pre}hull" type="box" size="0.06 0.022 0.012" rgba="0.06 0.06 0.07 1" mass="0"/>',
        '<geom type="box" pos="-0.005 0 0.032" size="0.045 0.018 0.016" rgba="0.95 0.75 0.1 1" mass="0" '
        'contype="0" conaffinity="0"/>',
        '<geom type="box" pos="0.055 0 0.018" size="0.012 0.015 0.012" rgba="0.12 0.12 0.13 1" mass="0" '
        'contype="0" conaffinity="0"/>',
    ]
    for i, (x, y) in enumerate(v["motor_xy_m"]):
        geoms.append(f'<geom name="{pre}arm{i}" type="box" pos="{x / 2} {y / 2} 0" euler="0 0 {math.atan2(y, x)}" '
                     f'size="{math.hypot(x, y) / 2} 0.009 0.003" rgba="0.10 0.10 0.11 1" mass="0"/>')
        geoms.append(f'<geom name="{pre}motor{i}" type="cylinder" pos="{x} {y} 0.01" size="0.014 0.009" '
                     'rgba="0.55 0.57 0.6 1" mass="0"/>')
        color = "0.95 0.25 0.1 0.35" if x > 0 else "0.85 0.88 0.9 0.30"
        geoms.append(f'<geom name="{pre}prop{i}" type="cylinder" pos="{x} {y} 0.022" size="{v["prop_radius_m"]} 0.002" '
                     f'rgba="{color}" mass="0"/>')
    c = CAMERA
    xs, ys = CAM_TO_BODY[:, 0], CAM_TO_BODY[:, 1]
    cam = (f'<camera name="{pre}fpv" pos="{" ".join(map(str, c["body_position"]))}" '
           f'xyaxes="{" ".join(f"{q:.9f}" for q in (*xs, *ys))}" fovy="{c["fovy_deg"]}"/>')
    if dressed:                                   # display only: the race's geoms hidden (group 3), the quad's look
        geoms = [geoms[0]] + [x.replace("<geom ", '<geom group="3" ', 1) for x in geoms[1:]]
        geoms += LOOKS.drone_parts(v["motor_xy_m"], v["prop_radius_m"], c["body_position"], c["uptilt_deg"])
    return f'<body name="{name}" pos="{at}"><freejoint/>{"".join(geoms)}{cam}</body>'


SEAT_COLOURS = {"A": "1.0 0.32 0.2", "B": "0.25 0.62 1.0", "C": "0.2 0.9 0.35", "D": "0.95 0.85 0.15",
                OPP: "0.92 0.92 0.92"}       # the replay video's beacons


def players_scene_xml(gates, panels=(), shutters=(), seats=("A",)):
    """The players' scene of a shared format: the dressed course plus one mocap body per drone (`fpv_drone_<seat>`,
    after the shutters) with the quad's look and LED strips in its seat's colour (FPV_COLOURS: outside the gate,
    shutter and panel hue bands, so the pilots can tell the drones from the course). Nothing collides."""
    v, c = VEHICLE, CAMERA
    bodies, mats = [], []
    for s in seats:
        r, g_, b = FPV_COLOURS[s]
        mats.append(f'<material name="led_{s}" rgba="{r} {g_} {b} 1" emission="0.9"/>')
        parts = LOOKS.drone_parts(v["motor_xy_m"], v["prop_radius_m"], c["body_position"], c["uptilt_deg"],
                                  orange_props=False)    # nothing of another drone in the gates' orange hue band
        parts += LOOKS.seat_leds(v["motor_xy_m"], f"led_{s}")
        bodies.append(f'<body name="fpv_drone_{s}" mocap="true" pos="0 0 -5">{"".join(parts)}</body>')
    xml = scene_xml(gates, panels, shutters, drone=False, dressed=True)
    xml = xml.replace("</asset>", "".join(mats) + "</asset>", 1)
    return xml.replace("</worldbody>", "".join(bodies) + "\n  </worldbody>", 1)


def spectator_scene_xml(gates, panels=(), shutters=(), seats=("A",)):
    """The replay video's scene (spectators only, core 0.2.28): the dressed course scene the pilots' cameras see plus
    one mocap body per seat (`show_drone_<seat>`, after the shutters) with the quad's look and a translucent beacon in
    the seat's colour (the wide broadcast camera sees a 0.25 m quad as a few pixels). Nothing collides."""
    v, c = VEHICLE, CAMERA
    bodies = []
    for s in seats:
        col = SEAT_COLOURS.get(s, "0.9 0.9 0.9")
        parts = LOOKS.drone_parts(v["motor_xy_m"], v["prop_radius_m"], c["body_position"], c["uptilt_deg"])
        parts.append(f'<geom type="sphere" size="0.45" rgba="{col} 0.28" contype="0" conaffinity="0" mass="0"/>')
        parts.append(f'<geom type="box" pos="0 0 -0.009" size="0.06 0.03 0.002" rgba="{col} 1" contype="0" '
                     'conaffinity="0" mass="0"/>')
        bodies.append(f'<body name="show_drone_{s}" mocap="true" pos="0 0 -5">{"".join(parts)}</body>')
    xml = scene_xml(gates, panels, shutters, drone=False, dressed=True, cutaway=True)
    return xml.replace("</worldbody>", "".join(bodies) + "\n  </worldbody>", 1)


# The players' FPV images are drawn every control step on the CPU (revision 12: real time x1,
# camera_model "stream", L = 2): their scene drops what costs most to draw and carries no information the course
# needs: the shadow of the centre light, the offscreen multisampling (MSAA), the fine render grid of the floor and the
# net walls (a plane is drawn as squares of its third size), and MuJoCo's tessellation of the built-in shapes
# (visual/quality: the visual-only cylinders and boxes of looks.py). The geometry, the colours and the materials are
# the same, so gates, number plates, shutters, panels and the other drones' LEDs look the same (review doc dronex1).
# The players' scene only: every camera that serves a pilot (a seat's own, the peer pilot's, core/local's) draws it
# (core/parity.py); the physics model and the spectators' video are unchanged.
CAMERA_LITE = dict(plane_grid_m=2.0, offsamples=0, numslices=8, numstacks=4, numquads=2)   # numquads 2: a box face lit
#                                     at 3 x 3 points (1: the corners only, a large panel close up turned paler)
#                                     (4, MuJoCo's default: a race frame p99 15-16 ms even with more CPUs; review doc dronex1 2b)


def camera_lite(xml: str, lite: dict = CAMERA_LITE) -> str:
    """The players' scene (players_scene_xml / scene_xml(dressed=True)) as the FPV cameras draw it (CAMERA_LITE)."""
    xml = xml.replace('castshadow="true"', 'castshadow="false"')
    q = (f'<quality shadowsize="1024" offsamples="{int(lite["offsamples"])}" numslices="{int(lite["numslices"])}" '
         f'numstacks="{int(lite["numstacks"])}" numquads="{int(lite["numquads"])}"/>')
    xml = xml.replace('<quality shadowsize="1024"/>', q, 1)
    grid = f'{float(lite["plane_grid_m"]):.6g}'
    return re.sub(r'(<geom name="(?:floor|net_\d)" type="plane" pos="[^"]*" size="[^ "]+ [^ "]+ )[^"]+"',
                  lambda m: m.group(1) + grid + '"', xml)


def scene_xml(gates, panels=(), shutters=(), drone=True, dressed=False, cutaway=False):
    """The MJCF scene. dressed: the display look of looks.py (visual-only geoms and materials; the same bodies,
    collision geometry and kinematics) for the players' and spectators' images; the physics model is never dressed.
    cutaway (display only, the replay's camera outside the hall): no ceiling and no near wall."""
    parts = []
    for g in gates:
        # revision 22 (DRONENAMES, 11-05): every collision name carries the gate's own number (1 = the start /
        # finish gate, as gates_passed, next_gate, gate_times and the tag count) and the part, side as seen flying
        # through (the gate's +x): gate_3_right, gate_3_left, gate_3_top, gate_3_bottom, gate_3_stand_right,
        # gate_3_stand_left, gate_3_tag; shutter_3; panel_1. Before: a 0-based index (gate_2_1 = gate 3's left post).
        n = g.number
        geoms = []
        for side, y, z, sy, sz in [
            ("right", -g.width / 2 - BORDER / 2, 0, BORDER / 2, g.height / 2 + BORDER),
            ("left", g.width / 2 + BORDER / 2, 0, BORDER / 2, g.height / 2 + BORDER),
            ("top", 0, g.height / 2 + BORDER / 2, g.width / 2, BORDER / 2),
            ("bottom", 0, -g.height / 2 - BORDER / 2, g.width / 2, BORDER / 2),
        ]:
            look = 'material="look_gate"' if dressed else 'rgba="0.95 0.16 0.025 1"'
            geoms.append(f'<geom name="gate_{n}_{side}" type="box" pos="0 {y} {z}" '
                         f'size="{BORDER / 2} {sy} {sz}" {look}/>')
        low = g.center[2] - g.height / 2 - BORDER          # stands: grey posts from the floor to the frame
        if low > 0.05:
            for side, y in (("right", -g.width / 2 - BORDER / 2), ("left", g.width / 2 + BORDER / 2)):
                geoms.append(f'<geom name="gate_{n}_stand_{side}" type="box" '
                             f'pos="0 {y} {-g.height / 2 - BORDER - low / 2}" '
                             f'size="{STAND} {STAND} {low / 2}" rgba="0.42 0.44 0.46 1"/>')
        tag_z = g.height / 2 + BORDER + TAG_OFFSET
        geoms.append(f'<geom name="gate_{n}_tag" type="box" pos="-0.057 0 {tag_z}" size="0.012 0.52 0.07" '
                     'rgba="0.015 0.015 0.015 1"/>')
        bits = [(g.number >> n) & 1 for n in (3, 2, 1, 0)]
        bits += [1 - b for b in bits]
        for j, bit in enumerate(bits):
            if bit:
                geoms.append(f'<geom type="box" pos="-0.073 {-(j - 3.5) * TAG_PITCH} {tag_z}" '
                             'size="0.006 0.045 0.045" rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>')
        if dressed:
            geoms += LOOKS.gate_parts(g, BORDER, STAND)
        c = " ".join(f"{x:.9g}" for x in g.center)
        parts.append(f'<body pos="{c}" euler="0 0 {g.yaw:.12g}">{"".join(geoms)}</body>')
    for i, p in enumerate(panels, 1):
        c = " ".join(f"{x:.9g}" for x in p.center)
        parts.append(f'<geom name="panel_{i}" type="box" pos="{c}" euler="0 0 {p.yaw - math.pi / 2:.12g}" '
                     f'size="{PANEL_THICKNESS / 2} {p.width / 2} {PANEL_HEIGHT / 2}" rgba="0.025 0.2 0.95 1"/>')
    for s in shutters:
        c = " ".join(f"{x:.9g}" for x in s.position(0.0))
        parts.append(f'<body name="shutter_body_{s.gate.number}" mocap="true" pos="{c}" euler="0 0 {s.gate.yaw:.12g}">'
                     f'<geom name="shutter_{s.gate.number}" type="box" '
                     f'size="{SHUTTER_THICKNESS / 2} {s.width / 2} {s.gate.height / 2 + BORDER}" '
                     'rgba="0.95 0.025 0.75 1"/></body>')
    (x0, x1), (y0, y1), (_, z1) = HALL["x"], HALL["y"], HALL["z"]
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    hall = (f'<geom name="floor" type="plane" pos="{cx} {cy} 0" size="{hx} {hy} 0.1" material="floor_mat"/>'
            f'<geom name="ceiling" type="box" pos="{cx} {cy} {z1 + 0.05}" size="{hx} {hy} 0.05" '
            'rgba="0.30 0.31 0.33 1"/>'
            f'<geom name="left_wall" type="box" pos="{cx} {y1 + 0.05} {z1 / 2}" size="{hx} 0.05 {z1 / 2}" '
            'rgba="0.55 0.62 0.66 1"/>'
            f'<geom name="right_wall" type="box" pos="{cx} {y0 - 0.05} {z1 / 2}" size="{hx} 0.05 {z1 / 2}" '
            'rgba="0.55 0.62 0.66 1"/>'
            f'<geom name="end_wall_far" type="box" pos="{x1 + 0.05} {cy} {z1 / 2}" size="0.05 {hy} {z1 / 2}" '
            'rgba="0.50 0.57 0.61 1"/>'
            f'<geom name="end_wall_near" type="box" pos="{x0 - 0.05} {cy} {z1 / 2}" size="0.05 {hy} {z1 / 2}" '
            'rgba="0.50 0.57 0.61 1"/>')
    light_xy = [(20, 0), (5, -7), (35, -7), (5, 7), (35, 7)]
    if dressed:
        hall = (hall.replace('material="floor_mat"', 'material="look_floor"')
                .replace('rgba="0.30 0.31 0.33 1"', 'material="look_ceiling"')
                .replace('rgba="0.55 0.62 0.66 1"', 'material="look_net"')
                .replace('rgba="0.50 0.57 0.61 1"', 'material="look_net"'))
        hall += "".join(LOOKS.hall_parts(HALL, BOUNDS, start_position(gates), gates[0].yaw, light_xy, cutaway))
    if cutaway:                                   # display only: no ceiling, no near wall (a camera outside the hall)
        hall = re.sub(r'<geom name="(ceiling|right_wall)"[^>]*/>', "", hall)
    dif = "0.42 0.42 0.42" if dressed else "0.32 0.32 0.32"
    lights = "".join(f'<light pos="{x} {y} {z1 - 0.3}" dir="0 0 -1" diffuse="{dif}" '
                     f'specular="0.05 0.05 0.05" castshadow="{"true" if k == 0 else "false"}"/>'
                     for k, (x, y) in enumerate(light_xy))
    return f'''<mujoco model="original_quadrotor_f9u_circuit">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4" solver="Newton" iterations="20" tolerance="1e-10"/>
  <visual><global offwidth="1280" offheight="720"/><map znear="0.01" zfar="120"/><quality shadowsize="1024"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.25 0.25 0.25"/></visual>
  <default><geom friction="0.7 0.01 0.001" solref="0.01 1"/></default>
  <asset><texture name="floor_tex" type="2d" builtin="checker" rgb1="0.20 0.27 0.3" rgb2="0.28 0.35 0.38" width="128" height="128"/>
  <material name="floor_mat" texture="floor_tex" texrepeat="26 14" reflectance="0.05"/>{LOOKS.ASSETS if dressed else ""}</asset>
  <worldbody>{lights}
    {hall}
    {"".join(parts)}
    <camera name="broadcast" pos="20 -32 24" xyaxes="1 0 0 0 0.6 0.8" fovy="58"/>
    {drone_xml(dressed) if drone is True else "".join(drone_xml(dressed, n, p) for n, p in drone) if drone else ""}
  </worldbody>
</mujoco>'''


def ocv(soc):
    return VEHICLE["battery"]["cells"] * float(np.interp(soc, SOC_T, OCV_T))


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def mahony(q, gyro, acc, dt, kp=None):
    """One step of the flight controller's attitude estimate (AHRS: Betaflight imu.c's Mahony filter, no integral
    term): body-to-world quaternion q (w x y z), body rates gyro (rad/s) and specific force acc (m/s^2) over dt."""
    kp = AHRS["kp_per_s"] if kp is None else kp
    w = np.asarray(gyro, float).copy()
    a = np.asarray(acc, float)
    na = float(np.linalg.norm(a))
    lo, hi = AHRS["accel_band_g"]
    if lo * G < na < hi * G:
        qw, qx, qy, qz = q
        up = np.array([2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)])   # R^T e_z
        w += kp * cross3(a / na, up)
    th = float(np.linalg.norm(w)) * dt
    if th > 1e-12:
        ax = w / np.linalg.norm(w)
        dq = np.r_[math.cos(th / 2), math.sin(th / 2) * ax]
    else:
        dq = np.array([1.0, 0.0, 0.0, 0.0])
    out = _qmul(q, dq)
    return out / np.linalg.norm(out)


class Craft:
    """One drone in a Race world: its rotors, battery and flight controller, its acro command and its referee state
    (gates, the end of its flight; in a shared world also its fault in a mid-air collision). A single-player Race has
    one Craft and forwards its attributes to it (revision 6's Race, bit for bit)."""

    def __init__(self, world, seat, body_name, start):
        self.w, self.seat = world, seat
        m = world.model
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        jid = int(m.body_jntadr[self.body])
        self.qa, self.va = int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])
        self.geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == self.body]
        world.data.qpos[self.qa:self.qa + 3] = start
        world.data.qpos[self.qa + 3:self.qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.start = np.asarray(start, float).copy()
        self.soc = VEHICLE["battery"]["soc_start"]
        self.v_term = ocv(self.soc)
        self.current = 0.0
        self.used_mah = 0.0
        self.omega = np.full(4, W_HOVER)
        self.thrust = np.full(4, HOVER_THRUST)
        self.rate_i = np.zeros(3)
        self.duty = np.full(4, math.sqrt(HOVER_THRUST / self.max_thrust_now()))
        self.command = {"throttle": float(self.duty[0]), "rates": [0.0, 0.0, 0.0], "duration": 0.01}
        self.command_until = 0
        self.passed = 0
        self.done = False
        self.reason = "running"
        self.hit = None
        self.gate_times, self.events, self.actions = [], [], []
        self.done_tick = None
        # shared world only (not in a single-player Race's results or hashes)
        self.disqualified = False                    # at fault in a mid-air collision: placed last in this heat
        self.correcting = False                      # crossed its next gate's plane without a valid pass (C.7.2)
        self.parked = None                           # (qpos 7) once its flight is over: on the floor, no contacts
        self.history = []                            # (velocity, speed) at each control step, newest last
        self.loiter = 0                              # control steps in a row slow inside a gate's approach (obstruction)
        self.anchor, self.anchor_tick = self.start.copy(), 0   # revision 20: where it has stayed (LOITER_R) since when
        self.block = 0                               # revision 20: control steps in a row loitering with a drone held up
        self._imu_init()

    # ------------------------------------------------------------------ the flight controller's sensors (revision 14)
    def _imu_init(self):
        """The IMU's seeded noise (its own generator: the physics never sees it), this round's biases, the attitude
        estimate (armed level on the start line, heading 0) and the sample history."""
        w = self.w
        slot = int((getattr(w, "slot_of", None) or {}).get(self.seat, 0))   # by the start slot, not the seat: the
        self.imu_rng = np.random.Generator(np.random.PCG64([int(w.seed), int(w.round_no), 0x1A0, slot]))   # same
                                                     # commands from the same slot give the same telemetry (E7)
        self.gyro_bias = IMU["gyro_bias_sigma_rad_s"] * self.imu_rng.standard_normal(3)
        self.accel_bias = IMU["accel_bias_sigma_m_s2"] * self.imu_rng.standard_normal(3)
        q = self.w.data.qpos[self.qa + 3:self.qa + 7]
        self.ahrs = np.array(q, float) / np.linalg.norm(q)
        self.imu_sum = np.zeros(6)
        self.imu_n = 0
        self.imu_hist = []                           # [step, gyro (3), accel (3), attitude wxyz (4)], newest last
        self.gyro_last = np.zeros(3)
        self.accel_last = np.array([0.0, 0.0, G])

    def _imu_accumulate(self, f_b, w_body):
        """One physics substep's true specific force (body frame, N/kg) and body rates."""
        self.imu_sum[:3] += w_body
        self.imu_sum[3:] += f_b / M
        self.imu_n += 1

    def _imu_sample(self):
        """End of a control step: the step's mean gyro and accelerometer readings with the IMU's noise (white from the
        datasheet densities, vibration growing with the rotor speed, biases), then the flight controller's Mahony
        attitude update from them."""
        if self.imu_n == 0:
            return
        mean = self.imu_sum / self.imu_n
        self.imu_sum[:] = 0.0
        self.imu_n = 0
        rng = self.imu_rng
        vib = float(self.omega.mean()) / W_HOVER
        sw = math.sqrt(IMU["gyro_noise_density_rad_s_rthz"] ** 2 / (2 * DT) + (IMU["gyro_vibration_rad_s"] * vib) ** 2)
        sa = math.sqrt(IMU["accel_noise_density_m_s2_rthz"] ** 2 / (2 * DT) + (IMU["accel_vibration_m_s2"] * vib) ** 2)
        self.gyro_bias = self.gyro_bias + IMU["gyro_bias_walk_rad_s_rts"] * math.sqrt(DT) * rng.standard_normal(3)
        gyro = np.clip(mean[:3] + self.gyro_bias + sw * rng.standard_normal(3), -IMU["gyro_range_rad_s"],
                       IMU["gyro_range_rad_s"])
        acc = np.clip(mean[3:] + self.accel_bias + sa * rng.standard_normal(3), -IMU["accel_range_m_s2"],
                      IMU["accel_range_m_s2"])
        self.ahrs = mahony(self.ahrs, gyro, acc, DT)
        self.gyro_last, self.accel_last = gyro, acc
        if FLOW_ON:
            d = self.w.data
            Rm = d.xmat[self.body].reshape(3, 3)
            vb = Rm.T @ d.qvel[self.va:self.va + 3]
            cos_t = float(Rm[2, 2])
            h = float(d.qpos[self.qa + 2])
            rng_m = h / cos_t if cos_t > 1e-3 else 1e9
            ok = cos_t > math.cos(math.radians(FLOW["max_tilt_deg"])) and rng_m < FLOW["max_range_m"]
            if ok:
                sv = FLOW["flow_sigma_m_s"] + FLOW["flow_sigma_frac"] * float(np.linalg.norm(vb[:2]))
                self.flow_last = (vb[:2] + sv * rng.standard_normal(2)).tolist()
                self.range_last = float(rng_m * (1 + FLOW["range_sigma_frac"] * rng.standard_normal())
                                        + FLOW["range_sigma_m"] * rng.standard_normal())
            else:
                self.flow_last, self.range_last = None, None
        self.imu_hist.append([self.w.tick, gyro.tolist(), acc.tolist(), self.ahrs.tolist(), self.omega.tolist()])
        del self.imu_hist[:-IMU["history_steps"]]

    def reset_ahrs(self):
        """Practice /set only: the flight controller re-armed at the drone's new pose (its estimate = the true attitude
        with the heading kept as the world's), the sample history cleared."""
        q = self.w.data.qpos[self.qa + 3:self.qa + 7]
        self.ahrs = np.array(q, float) / np.linalg.norm(q)
        self.imu_hist, self.imu_sum[:], self.imu_n = [], 0.0, 0

    # ------------------------------------------------------------------ the world's views of this craft
    data = property(lambda self: self.w.data)
    model = property(lambda self: self.w.model)
    gates = property(lambda self: self.w.gates)
    panels = property(lambda self: self.w.panels)
    shutters = property(lambda self: self.w.shutters)
    n = property(lambda self: self.w.n)
    total = property(lambda self: self.w.total)
    cfg = property(lambda self: self.w.cfg)
    seed = property(lambda self: self.w.seed)
    level = property(lambda self: self.w.level)
    round_no = property(lambda self: self.w.round_no)
    wind_phase = property(lambda self: self.w.wind_phase)
    xml = property(lambda self: self.w.xml)
    fingerprint = property(lambda self: self.w.fingerprint)

    @property
    def tick(self):
        return self.w.tick if self.done_tick is None else self.done_tick

    def pos(self):
        return self.w.data.qpos[self.qa:self.qa + 3]

    def vel(self):
        return self.w.data.qvel[self.va:self.va + 3]

    def max_thrust_now(self):
        """Full-duty static thrust of one motor at the present terminal voltage."""
        return K_F * (VEHICLE["rotor_speed_max_rad_s"] * self.v_term / VEHICLE["v_ref_V"]) ** 2

    # ------------------------------------------------------------------ commands
    def act(self, action):
        if self.done:
            raise ValueError("race is over")
        action = validate_action(action)
        self.command = action
        self.command_until = self.w.tick + max(1, math.ceil(action["duration"] / DT - 1e-9))
        self.actions.append({"tick": self.w.tick, "action": action})

    def _rate_loop(self, throttle, rates_cmd, h):
        """Betaflight-like acro: PI rate loop on the gyro, duty-space mixer with airmode."""
        w = self.w.data.qvel[self.va + 3:self.va + 6]  # the free joint's angular velocity is in the body frame
        err = rates_cmd - w
        self.rate_i = np.clip(self.rate_i + err * h, -FC["rate_i_limit"], FC["rate_i_limit"])
        alpha = np.array(FC["rate_kp_per_s"]) * err + np.array(FC["rate_ki_per_s2"]) * self.rate_i
        torque = J * alpha + cross3(w, J * w)
        du = (ALLOC_PINV @ torque) / (2 * self.max_thrust_now() * max(throttle, FC["tpa_floor"]))
        lo, hi = FC["idle_duty"], 1.0
        span = du.max() - du.min()
        if span > hi - lo:
            du *= (hi - lo) / span
        u = throttle + du
        if u.max() > hi:                           # airmode: keep the torque, give up collective
            u -= u.max() - hi
        if u.min() < lo:
            u += lo - u.min()
        return np.clip(u, lo, hi)

    def _forces(self, t, h):
        v, d = VEHICLE, self.w.data
        Rm = d.xmat[self.body].reshape(3, 3)
        v_air_b = Rm.T @ (d.qvel[self.va:self.va + 3] - self.w.wind(t))
        w_body = d.qvel[self.va + 3:self.va + 6]
        w_ss = self.duty * v["rotor_speed_max_rad_s"] * self.v_term / v["v_ref_V"]
        omega_new = self.omega + (w_ss - self.omega) * (1 - math.exp(-h / v["motor_tau_s"]))
        w_dot = (omega_new - self.omega) / h
        self.omega = omega_new
        v_in = v_air_b[2] + (w_body[0] * ROTOR_R[:, 1] - w_body[1] * ROTOR_R[:, 0])   # np.cross(w_body, ROTOR_R)[:, 2]
        v_pitch = v["prop_pitch_m"] * self.omega / (2 * math.pi)
        inflow = np.clip(1.0 - v_in / np.maximum(v_pitch, 1e-3), 0.0, 1.25)
        z_rotor = d.xpos[self.body][2] + (Rm @ ROTOR_R.T)[2]
        ratio = v["prop_radius_m"] / (4 * np.maximum(z_rotor, v["prop_radius_m"] / 2))
        self.thrust = K_F * self.omega ** 2 * inflow / (1.0 - ratio ** 2)
        drag = v["rotor_drag_per_kg_s"]
        f_b = np.array([0.0, 0.0, float(self.thrust.sum())])
        f_b[:2] -= M * drag[0] / (4 * W_HOVER) * float(self.omega.sum()) * v_air_b[:2]
        f_b[2] -= M * drag[2] * v_air_b[2]
        f_b -= 0.5 * RHO * np.array(v["body_drag_area_m2"]) * np.abs(v_air_b) * v_air_b
        tq = ALLOC @ self.thrust
        tq[2] -= v["rotor_inertia_kg_m2"] * float(SPIN @ w_dot)
        tq -= v["rotor_inertia_kg_m2"] * float(SPIN @ self.omega) * cross3(w_body, Z_AXIS)
        self._imu_accumulate(f_b, w_body)
        d.xfrc_applied[self.body, :3] = Rm @ f_b
        d.xfrc_applied[self.body, 3:] = Rm @ tq
        b = v["battery"]
        power = (float(np.sum(self.thrust ** 1.5)) / (v["figure_of_merit"] * math.sqrt(2 * RHO * AREA))
                 / v["motor_efficiency"])
        voc = ocv(self.soc)
        disc = voc * voc - 4 * b["internal_resistance_ohm"] * power
        self.v_term = 0.5 * (voc + math.sqrt(max(disc, 0.25 * voc * voc)))
        self.current = power / self.v_term + b["avionics_A"]
        self.soc = max(0.0, self.soc - self.current * h / (3600 * b["capacity_Ah"]))
        self.used_mah += self.current * h / 3.6

    def _finish(self, reason):
        self.done, self.reason = True, reason
        self.events.append({"event": reason, "time": float(self.w.data.time), "tick": self.w.tick, "hit": self.hit})

    def _judge_path(self, before, t0):
        """The safety line and the next gate (after a physics substep); returns True when the flight ended."""
        pos = self.pos()
        if not all(BOUNDS[a][0] < pos[i] < BOUNDS[a][1] for i, a in enumerate(("x", "y", "z"))):
            self._finish("out_of_bounds")
            return True
        g = self.gates[self.passed % self.n]
        fraction = g.crossed(before, pos)
        if fraction is not None:
            crossing = t0 + fraction * (float(self.w.data.time) - t0)
            self.passed += 1
            self.correcting = False
            self.gate_times.append(crossing)
            self.events.append({"event": "gate", "gate": self.passed, "number": (self.passed - 1) % self.n + 1,
                                "time": crossing, "tick": self.w.tick})
            if self.passed == self.total:
                self._finish("finished")
                return True
        elif self.w.shared and (g.local(before)[0] < 0) != (g.local(pos)[0] < 0):
            self.correcting = True                   # through the gate's plane outside the opening or backwards
        return False

    def next_gate(self):
        """The number (1..N) of the gate to pass next."""
        return self.passed % self.n + 1

    def progress(self):
        """Race progress for the 'behind' rule: crossings, then the closeness to the next gate (larger = further on)."""
        g = self.gates[self.passed % self.n]
        return (self.passed, -float(np.linalg.norm(self.pos() - g.center)))

    def lap(self):
        return 0 if self.passed == 0 else min(LAPS, (self.passed - 1) // self.n + 1)

    def view(self):
        """The view the seat's image shows: latency_steps control steps ago (fewer at the start of a round)."""
        return self.w.view_of(self.seat)

    # ------------------------------------------------------------------ referee
    def state_hash(self):
        w = self.w
        state = np.empty(mujoco.mj_stateSize(w.model, STATE_SPEC))
        mujoco.mj_getState(w.model, w.data, state, STATE_SPEC)
        extra = np.concatenate([self.omega, self.duty, self.rate_i, w.gust,
                                [self.soc, self.v_term, self.current, self.used_mah]])
        judge = dict(tick=self.tick, round=w.round_no, configuration=w.cfg, sim_steps=w.sim_steps,
                     passed=self.passed, done=self.done, reason=self.reason, hit=self.hit, gate_times=self.gate_times,
                     command=self.command, command_until=self.command_until, events=self.events)
        if w.shared:
            judge.update(seat=self.seat, disqualified=self.disqualified, correcting=self.correcting,
                         parked=None if self.parked is None else [round(float(x), 9) for x in self.parked],
                         incidents=w.incidents)
        return hashlib.sha256(state.astype("<f8").tobytes() + extra.astype("<f8").tobytes()
                              + canonical(judge).encode()).hexdigest()

    def result(self):
        """The referee's result of this flight (F9U C.6.1); gates are the sectors of an unfinished flight."""
        finished = self.reason == "finished"
        out = dict(round=self.w.round_no, finished=finished, finish_time_s=self.gate_times[-1] if finished else None,
                   gates_passed=self.passed, gates_total=self.total,
                   laps_completed=max(0, (self.passed - 1) // self.n),
                   last_gate_time_s=self.gate_times[-1] if self.gate_times else None,
                   gate_times=list(self.gate_times), reason=self.reason, hit=self.hit, ticks=self.tick)
        if self.w.shared:
            out.update(disqualified=self.disqualified, start_slot=self.w.slot_of[self.seat])
        return out

    def telemetry(self):
        """The flight controller's telemetry, as a real racer's (revision 14, D10): its IMU (the latest 10 ms sample
        and the last IMU history_steps samples with their control steps), its own attitude estimate (AHRS), the
        battery (voltage, current, used mAh) and the rotor speeds (bidirectional DShot RPM telemetry). No position and
        no velocity: the program localizes itself (camera, IMU)."""
        h = self.imu_hist
        extra = dict(flow_m_s=getattr(self, "flow_last", None), range_m=getattr(self, "range_last", None)) \
            if FLOW_ON else {}
        return dict(**extra, attitude_wxyz=self.ahrs.tolist(), gyro_rad_s=self.gyro_last.tolist(),
                    accel_m_s2=self.accel_last.tolist(),
                    imu=dict(steps=[x[0] for x in h], gyro_rad_s=[x[1] for x in h], accel_m_s2=[x[2] for x in h],
                             attitude_wxyz=[x[3] for x in h], rotor_speed_rad_s=[x[4] for x in h]),
                    battery_v=float(self.v_term), current_a=float(self.current), used_mah=float(self.used_mah),
                    rotor_speed_rad_s=self.omega.tolist())

    def truth(self):
        """The drone's true rigid-body state with the same battery and rotor fields: never in a player's observation
        (the platform's own controllers: the high level's fly, the fly diagnostic; the RL opponent, declared DP2;
        practice /truth)."""
        d = self.w.data
        return dict(position=d.qpos[self.qa:self.qa + 3].tolist(), quaternion_wxyz=d.qpos[self.qa + 3:self.qa + 7].tolist(),
                    velocity=d.qvel[self.va:self.va + 3].tolist(), angular_velocity_body=d.qvel[self.va + 3:self.va + 6].tolist(),
                    battery_v=float(self.v_term), current_a=float(self.current), used_mah=float(self.used_mah),
                    rotor_speed_rad_s=self.omega.tolist())

    def status(self, truth=False):
        """The referee's calls and the telemetry (truth=True: the true state instead, for the platform's own
        controllers only)."""
        return dict(tick=self.tick, time_s=float(self.w.data.time), round=self.w.round_no, gates_passed=self.passed,
                    gates_total=self.total, next_gate=self.next_gate(), lap=self.lap(), laps=LAPS, done=self.done,
                    reason=self.reason, finished=self.reason == "finished", time_limit_s=self.cfg["limit"],
                    gate_times=list(self.gate_times), robot=self.truth() if truth else self.telemetry(),
                    command=dict(self.command), command_until_tick=self.command_until)

    def spec(self):
        return self.w.spec(self.seat)


def start_back(gates, lateral):
    """The shared start line's distance before gate 1: SHARED_BACK, or less (to START_BACK) until every slot is inside
    the safety line with 1.5 m to spare and 3 m from every other gate (the course generator only checked START_BACK on
    gate 1's axis)."""
    g = gates[0]
    side = np.array([-math.sin(g.yaw), math.cos(g.yaw), 0.0])
    back = SHARED_BACK
    while back > START_BACK:
        pts = [g.center - back * g.normal + y * side for y in lateral]
        if all(BOUNDS["x"][0] + 1.5 < p[0] < BOUNDS["x"][1] - 1.5 and BOUNDS["y"][0] + 1.5 < p[1] < BOUNDS["y"][1] - 1.5
               and all(np.linalg.norm(p[:2] - o.center[:2]) >= 3.0 for o in gates[1:]) for p in pts):
            return back
        back -= 0.5
    return START_BACK


def slot_offsets(count):
    """Lateral offsets (m, + = left seen from the start, facing gate 1) of `count` start slots SLOT_SPACING apart."""
    return [(i - (count - 1) / 2) * -SLOT_SPACING for i in range(count)]


class Race:
    """One round or heat in one MuJoCo world. Single player (seats None): one drone, revision 6's Race (a heat of the
    racing format holds one Race per seat). Shared airspace (seats given): one drone per seat (and the scripted
    pilot's, seat OPP) in the same world, side by side on a start line before gate 1 (slots: seat -> slot index, 0 =
    leftmost); they see and can hit each other: a contact between two drones ends both flights and the referee
    names the drone at fault (`blame`)."""

    def __init__(self, seed=101, level=1, round_no=1, seats=None, slots=None):
        if type(round_no) is not int or not 1 <= round_no <= MAX_UNITS:
            raise ValueError("invalid round number")
        self.seed, self.level, self.round_no = seed, level, round_no
        self.gates = course(seed, level)
        self.cfg = LEVELS[level]
        self.n = len(self.gates)
        self.total = LAPS * self.n + 1
        self.panels = panels_for(self.gates, seed, level)
        self.wind_phase = np.random.Generator(np.random.PCG64([seed, round_no, 0xF17E])).uniform(0, 2 * math.pi, 3)
        self.gust_rng = np.random.Generator(np.random.PCG64([seed, round_no, 0x6057]))
        self.gust = np.zeros(3)
        self.shutters = shutters_for(self.gates, seed, level, round_no)
        self.shared = seats is not None
        self.incidents = []
        self.restart = False
        if not self.shared:
            seats, self.slot_of, starts = ("A",), {"A": 0}, {"A": start_position(self.gates)}
            self.xml = scene_xml(self.gates, self.panels, self.shutters)
        else:
            seats = tuple(seats)
            self.slot_of = dict(slots) if slots else {s: i for i, s in enumerate(seats)}
            lateral = slot_offsets(len(seats))
            g = self.gates[0]
            self.back = start_back(self.gates, lateral)
            side = np.array([-math.sin(g.yaw), math.cos(g.yaw), 0.0])
            starts = {s: g.center - self.back * g.normal + lateral[self.slot_of[s]] * side for s in seats}
            self.xml = scene_xml(self.gates, self.panels, self.shutters, drone=[(f"drone_{s}", starts[s]) for s in seats])
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.seats = seats
        self.crafts = {s: Craft(self, s, "drone" if not self.shared else f"drone_{s}", starts[s]) for s in seats}
        self.fingerprint = hashlib.sha256((VERSION + mujoco.__version__ + self.xml + canonical(dict(
            configuration=self.cfg, round=round_no, wind_phase=self.wind_phase.tolist(), bounds=BOUNDS,
            vehicle=VEHICLE, fc=FC, camera=CAMERA,
            shutters=[dict(gate=h.gate.number, amplitude=h.amplitude, width=h.width, period=h.period, phase=h.phase)
                      for h in self.shutters]))).encode()).hexdigest()
        self.tick = self.sim_steps = 0
        self._move_shutters(0.0)
        mujoco.mj_forward(self.model, self.data)
        self.views = [self._view()]

    # a single-player Race is its one Craft (revision 6's interface: race.passed, race.act(...), race.status(), ...)
    def __getattr__(self, name):
        crafts = self.__dict__.get("crafts")
        if crafts is not None and not self.__dict__.get("shared") and name not in ("crafts", "shared"):
            return getattr(crafts["A"], name)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        crafts = self.__dict__.get("crafts")
        if crafts is not None and not self.__dict__.get("shared") and name in crafts["A"].__dict__:
            setattr(crafts["A"], name, value)
        else:
            object.__setattr__(self, name, value)

    def craft(self, seat):
        return self.crafts[seat]

    @property
    def body(self):
        return self.crafts[self.seats[0]].body

    def act(self, action, seat="A"):
        self.crafts[seat].act(action)

    # ---------------------------------------------------------------------------------------------- physics
    def wind(self, t):
        p, w = self.wind_phase, self.cfg["wind"]
        return w * np.array([0.55 * math.sin(0.31 * t + p[0]) + 0.25 * math.cos(0.83 * t + p[1]),
                             0.55 * math.sin(0.43 * t + p[1]) + 0.25 * math.cos(0.91 * t + p[2]),
                             0.10 * math.sin(0.6 * t + p[2])]) + self.gust

    def _update_gust(self):
        if not self.cfg["gust"]:
            return
        a = math.exp(-DT / 1.2)
        sigma = self.cfg["gust"] * np.array([1.0, 1.0, 0.4])
        self.gust = a * self.gust + sigma * math.sqrt(1 - a * a) * self.gust_rng.standard_normal(3)

    def _move_shutters(self, t):
        for i, s in enumerate(self.shutters):
            self.data.mocap_pos[i] = s.position(t)

    def _contacts(self, live):
        """Contacts after a physics substep: a drone touching anything ends its flight; two drones touching is a
        mid-air collision (both end; blame names the one at fault)."""
        owner = {c.body: c for c in self.crafts.values()}
        for con in self.data.contact[: self.data.ncon]:
            b1, b2 = int(self.model.geom_bodyid[con.geom1]), int(self.model.geom_bodyid[con.geom2])
            c1, c2 = owner.get(b1), owner.get(b2)
            if c1 is not None and c2 is not None:
                if c1.done or c2.done:
                    continue
                c1.hit, c2.hit = f"drone_{c2.seat}", f"drone_{c1.seat}"
                self.blame(c1, c2)
                c1._finish("collision")
                c2._finish("collision")
                continue
            for c, other in ((c1, con.geom2), (c2, con.geom1)):
                if c is not None and not c.done and c in live:
                    c.hit = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or f"geom{other}"
                    c._finish("collision")
                    if not self.shared:
                        return

    def blame(self, a, b):
        """F9U has no general rule on who caused a mid-air collision; ours (sport.toml D5, after the RoboRacer crash
        rule): (1) a drone correcting a missed gate is at fault (C.7.2); (2, revision 20) a drone that has loitered
        LOITER_FAULT_S (hovered within LOITER_R of one point outside its start pad and a shutter's approach), LOITER_S
        longer than the other: obstructing (F9U C.9.1); (3, revision 20, 11-02 D3) a cut-in: the drone that moved
        sideways into the path of the other while the other kept its line (_cut_in): merging; (4) a drone slow within
        OBSTRUCT_M of a gate's plane inside its frame (below OBSTRUCT_V; revision 20: or up to EXIT_M past it, below
        EXIT_V), the other not: obstructing; (5, revision 20) both drones between the start line and gate 1: a start
        incident, nobody (the heat restarts once); (6) the drone ahead in the race that braked
        harder than BRAKE_DECEL over BRAKE_WINDOW_S with no gate or shutter within BRAKE_EXEMPT_M ahead (a brake
        test); (7) the drone whose speed towards the other (averaged over BLAME_WINDOW_S) is larger by BLAME_MARGIN;
        (8) the drone behind in the race (fewer crossings, then further from its next gate); (9) else nobody.
        Formats heat and race keep (1) to (4) only (FAULT_IN_NO_FAULT): every other contact is incidental."""
        how, fault = "none", None
        corr = [c for c in (a, b) if c.correcting]
        front, back_ = (a, b) if a.progress() > b.progress() else (b, a)
        slow = [c for c in (a, b) if c.history and (
            (self._in_gate_zone(c) and c.history[-1][1] < OBSTRUCT_V)
            or (self._in_gate_zone(c, EXIT_M) and c.history[-1][1] < EXIT_V))]
        la, lb = self.loitering_s(a), self.loitering_s(b)
        hover = (a if la >= LOITER_FAULT_S and la - lb >= LOITER_S else
                 b if lb >= LOITER_FAULT_S and lb - la >= LOITER_S else None)
        start = self._in_start_zone(a) and self._in_start_zone(b)
        merge = self._merging(a, b)
        if len(corr) == 1:
            fault, how = corr[0], "correcting"
        elif hover is not None:                      # revision 20: hovering on the course, the other flying into it
            fault, how = hover, "obstructing"
        elif merge is not None:                      # revision 20: side by side, one cut across into the other
            fault, how = merge, "merging"
        elif len(slow) == 1:
            fault, how = slow[0], "obstructing"
        elif start:                                  # revision 20: side by side before gate 1 (one gate, the drones
            how = "start"                            # converge): a race incident, nobody at fault; the heat restarts
        elif self._brake_test(front):
            fault, how = front, "brake_test"
        else:
            u = b.pos() - a.pos()
            u = u / max(float(np.linalg.norm(u)), 1e-9)
            ta = self._towards(a, u)
            tb = self._towards(b, -u)
            if ta - tb >= BLAME_MARGIN:
                fault, how = a, "closing"
            elif tb - ta >= BLAME_MARGIN:
                fault, how = b, "closing"
            elif a.progress() != b.progress():
                fault, how = back_, "behind"
        closing = {a.seat: round(self._towards(a, (b.pos() - a.pos()) / max(float(np.linalg.norm(b.pos() - a.pos())), 1e-9)), 3),
                   b.seat: round(self._towards(b, (a.pos() - b.pos()) / max(float(np.linalg.norm(b.pos() - a.pos())), 1e-9)), 3)}
        if getattr(self, "no_fault", False) and fault is not None and how not in FAULT_IN_NO_FAULT:
            how, fault = f"incidental ({how})", None   # formats heat and race (11-01): an incidental contact is
                                                       # not penalised; both drones are down (out of this heat)
        if fault is not None:
            fault.disqualified = True
        before_gate1 = a.passed == 0 and b.passed == 0
        rec = dict(tick=self.tick, time=round(float(self.data.time), 4), drones=sorted([a.seat, b.seat]),
                   at_fault=None if fault is None else fault.seat, rule=how, closing=closing, before_gate_1=before_gate1)
        if how in ("merging", "incidental (merging)"):  # 11-02 (D3): the cut-in's numbers, per drone as the cutter
            rec["cut_in"] = self._merge_nums
        self.incidents.append(rec)
        if before_gate1:
            self.restart = True

    @staticmethod
    def _cut_in(c, v):
        """Revision 20 (11-02, D3): did drone c cut in on drone v? Over the last MERGE_WINDOW_S (positions rolled
        back by each drone's own velocity history): v was flying (at least MERGE_V at the window's start) and kept its
        line (its sideways move from the straight line it was on then, towards c, at most MERGE_KEEP_M); c was beside
        or ahead of v (at most MERGE_BESIDE_M behind it along v's line) and at least MERGE_CLEAR_M off v's line, and
        moved at least MERGE_M closer to that line (into v's path). Returns (yes, numbers)."""
        k = int(round(MERGE_WINDOW_S / DT))
        if len(c.history) < k or len(v.history) < k:
            return False, None
        T = k * DT
        vc = np.array([h[0] for h in c.history[-k:]])
        vv = np.array([h[0] for h in v.history[-k:]])
        pc1, pv1 = c.pos(), v.pos()
        pc0, pv0 = pc1 - vc.sum(axis=0) * DT, pv1 - vv.sum(axis=0) * DT
        v0 = vv[0]
        if float(np.linalg.norm(v0)) < MERGE_V:
            return False, None                       # v was not flying: no line (the hovering rules decide)
        f = v0 / float(np.linalg.norm(v0))           # v's line: through pv0 along f

        def off(p):                                  # sideways offset from v's line
            r = p - pv0
            return r - float(r @ f) * f
        o0 = off(pc0)
        d0 = float(np.linalg.norm(o0))
        along0 = float((pc0 - pv0) @ f)
        u = o0 / max(d0, 1e-9)                       # from v's line towards c (at the window's start)
        keep = float(((pv1 - pv0) - v0 * T) @ u)     # v's own sideways move towards c (off its straight line)
        closer = d0 - float(np.linalg.norm(off(pc1)))
        nums = dict(off_m=round(d0, 3), closer_m=round(closer, 3), other_sideways_m=round(keep, 3),
                    along_m=round(along0, 3))
        yes = (d0 >= MERGE_CLEAR_M and along0 >= -MERGE_BESIDE_M and closer >= MERGE_M and keep <= MERGE_KEEP_M)
        return yes, nums

    def _merging(self, a, b):
        """Revision 20 (11-02, D3): a cut-in: the drone that changed line sideways into the path of a drone that
        kept its own line (beside or behind it) and made contact is at fault (_cut_in, F9U C.9.1). None when neither or
        both did. The numbers of both checks go to the incident (merge)."""
        ya, na = self._cut_in(a, b)
        yb, nb = self._cut_in(b, a)
        self._merge_nums = {a.seat: na, b.seat: nb}
        if ya and not yb:
            return a
        if yb and not ya:
            return b
        return None

    @staticmethod
    def _towards(c, u):
        """The drone's mean velocity along u over the last BLAME_WINDOW_S (its own control-step history)."""
        k = max(1, int(round(BLAME_WINDOW_S / DT)))
        hist = [h[0] for h in c.history[-k:]] or [c.vel().copy()]
        return float(np.mean([v @ u for v in hist]))

    def _brake_test(self, c):
        k = int(round(BRAKE_WINDOW_S / DT))
        if len(c.history) < k + 1:
            return False
        decel = (c.history[-k - 1][1] - c.history[-1][1]) / BRAKE_WINDOW_S
        if decel < BRAKE_DECEL:
            return False
        g = self.gates[c.passed % self.n]
        ahead = g.local(c.pos())[0]
        if -BRAKE_EXEMPT_M <= ahead <= 0.5:
            return False                             # braking for its next gate
        t = float(self.data.time)
        if any(np.linalg.norm(s.position(t) - c.pos()) < BRAKE_EXEMPT_M for s in self.shutters):
            return False                             # waiting for a shutter
        return True

    def _in_gate_zone(self, c, exit_m=0.0):
        """Within OBSTRUCT_M of a gate's plane, inside its frame (where a slow drone blocks the gate); with exit_m
        (revision 20, the fault call of a contact): also up to exit_m past the plane (the gate's exit, where the next
        drone through comes out)."""
        p = c.pos()
        for g in self.gates:
            lp = g.local(p)
            if (-OBSTRUCT_M < lp[0] < max(OBSTRUCT_M, exit_m) and abs(lp[1]) < g.width / 2 + BORDER
                    and abs(lp[2]) < g.height / 2 + BORDER):
                return True
        return False

    def _allow_s(self, c):
        """Revision 20: how long it may hover where it is without loitering: in the approach of its next gate when that
        gate has a shutter (SHUTTER_ZONE_M before its plane, SHUTTER_ZONE_LAT_M off its axis), SHUTTER_WAITS x the
        shutter's period (it waits for the opening, behind up to three drones); elsewhere 0. (Its start pad: the anchor stays with it until it leaves.)"""
        g = self.gates[c.passed % self.n]
        for s in self.shutters:
            if s.gate.number == g.number:
                lp = g.local(c.pos())
                if -0.5 < -lp[0] < SHUTTER_ZONE_M and abs(float(lp[1])) < SHUTTER_ZONE_LAT_M:
                    return SHUTTER_WAITS * float(s.period)
        return 0.0

    def _in_start_zone(self, c):
        """Revision 20: between the start line and gate 1 (from 1.5 m behind the line to 0.5 m past gate 1's plane),
        gate 1 not yet passed: the drones converge from their slots on one opening (F9U Annex C.1 3: the start)."""
        if c.passed != 0 or not self.shared:
            return False
        x = float(self.gates[0].local(c.pos())[0])
        return -(getattr(self, "back", START_BACK) + 1.5) < x < 0.5

    def _track_anchor(self, c):
        """Revision 20: the point it has stayed within LOITER_R of, and since when; on its start pad before gate 1
        (START_ZONE_M: a delayed start) the anchor goes with it."""
        p = c.pos()
        on_pad = c.passed == 0 and float(np.linalg.norm(p[:2] - c.start[:2])) < START_ZONE_M
        if on_pad or float(np.linalg.norm(p - c.anchor)) > LOITER_R:
            c.anchor, c.anchor_tick = p.copy(), self.tick

    def loitering_s(self, c):
        """Revision 20: how long the drone has hovered (stayed within LOITER_R of one point) beyond what waiting
        there allows (_allow_s); 0 when it is moving."""
        if c.done:
            return 0.0
        return max(0.0, (self.tick - c.anchor_tick) * DT - self._allow_s(c))

    def _held_up(self, d, ahead):
        """Revision 20: d is slow (below OBSTRUCT_V) with one of the drones `ahead` stopped (slow, not finished)
        within BLOCK_NEAR_M of it and nearer d's next gate than d is (on its way)."""
        if d.done or not d.history or d.history[-1][1] >= OBSTRUCT_V:
            return False
        gs = [self.gates[d.passed % self.n].center]
        if float(np.linalg.norm(d.pos() - gs[0])) < 3.0:  # just before its next gate: the one after it too
            gs.append(self.gates[(d.passed + 1) % self.n].center)
        for e in ahead:
            if e is d or e.done or not e.history or e.history[-1][1] >= OBSTRUCT_V:
                continue
            if float(np.linalg.norm(e.pos() - d.pos())) < BLOCK_NEAR_M and any(
                    float(np.linalg.norm(e.pos() - g)) < float(np.linalg.norm(d.pos() - g)) for g in gs):
                return True
        return False

    def _obstruction(self, c):
        """A drone that stays slow (below OBSTRUCT_V) within OBSTRUCT_M of a gate's plane inside its frame for
        OBSTRUCT_S blocks the gate (hazardous piloting, C.9.1): its flight ends, it is placed last and warned. The
        start line is further from gate 1 than that. Revision 20: so does a drone that loiters (hovers within
        LOITER_R of one point, outside a start pad or a shutter's approach) BLOCK_LOITER_S or more, not itself held up,
        while another drone not ahead of it in the race is held up behind it (_held_up) for BLOCK_S (blocking on the
        course, F9U C.9.1)."""
        slow = c.history[-1][1] < OBSTRUCT_V
        self._track_anchor(c)
        live = [d for d in self.crafts.values() if d is not c and not d.done]
        held_by = any(self.loitering_s(d) >= LOITER_S and d.passed >= c.passed
                      and float(np.linalg.norm(d.pos() - c.pos())) < BLOCK_NEAR_M for d in live)
        c.loiter = c.loiter + 1 if (slow and self._in_gate_zone(c) and not held_by) else 0   # held up by a drone
        held = self.loitering_s(c) >= BLOCK_LOITER_S and not self._held_up(c, live) and any(
            d.passed <= c.passed and self._held_up(d, [c]) for d in live)
        c.block = c.block + 1 if held else 0
        if c.loiter >= round(OBSTRUCT_S / DT) or c.block >= round(BLOCK_S / DT):
            c.disqualified = True
            c.hit = None
            c._finish("obstruction")
            c.done_tick = self.tick
            self.incidents.append(dict(tick=self.tick, time=round(float(self.data.time), 4), drones=[c.seat],
                                       at_fault=c.seat, rule="obstruction", closing={}, before_gate_1=False))
            self._park(c)

    def _park(self, c):
        """A shared world goes on after a drone's flight ends: the drone lies on the floor where it ended, without
        contacts (crashed or landed, C.7.3)."""
        p = c.pos().copy()
        q = self.data.qpos[c.qa + 3:c.qa + 7].copy()
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        c.parked = np.array([p[0], p[1], 0.03, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        for gid in c.geoms:
            self.model.geom_contype[gid] = 0
            self.model.geom_conaffinity[gid] = 0
        self.data.xfrc_applied[c.body] = 0.0
        self._hold(c)

    def _hold(self, c):
        self.data.qpos[c.qa:c.qa + 7] = c.parked
        self.data.qvel[c.va:c.va + 6] = 0.0

    def step(self):
        live = [c for c in self.crafts.values() if not c.done]
        if not live:
            raise ValueError("race is over")
        self._update_gust()
        ctl = {}
        for c in live:
            active = self.tick < c.command_until
            ctl[c.seat] = (c.command["throttle"], np.array(c.command["rates"]) if active else np.zeros(3))
        h = self.model.opt.timestep
        for _ in range(SUBSTEPS):
            live = [c for c in live if not c.done]
            if not live:
                break
            before = {}
            t0 = float(self.data.time)
            for c in live:
                before[c.seat] = c.pos().copy()
                c.duty = c._rate_loop(*ctl[c.seat], h)
                c._forces(t0, h)
            self._move_shutters(t0)
            mujoco.mj_step(self.model, self.data)
            self._move_shutters(float(self.data.time))
            for c in self.crafts.values():
                if c.parked is not None:
                    self._hold(c)
            mujoco.mj_forward(self.model, self.data)
            self.sim_steps += 1
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("non-finite physics state")
            self._contacts(live)
            if not self.shared and live[0].done:
                break
            for c in live:
                if not c.done:
                    c._judge_path(before[c.seat], t0)
            if not self.shared and live[0].done:
                break
        self.tick += 1
        mujoco.mj_forward(self.model, self.data)
        for c in self.crafts.values():
            if not c.done or c.done_tick is None:
                c._imu_sample()
        for c in self.crafts.values():
            if c.done and c.done_tick is None:
                c.done_tick = self.tick
                if self.shared:
                    self._park(c)
            elif not c.done and self.shared:
                c.history.append((c.vel().copy(), float(np.linalg.norm(c.vel()))))
                del c.history[:-HISTORY]
                self._obstruction(c)
        if self.shared:
            mujoco.mj_forward(self.model, self.data)
        self.views.append(self._view())
        del self.views[:-(CAMERA["latency_steps"] + 1)]
        for c in self.crafts.values():
            if not c.done and self.tick >= c.command_until + round(FAILSAFE_S / DT):
                c._finish("failsafe")             # silent for FAILSAFE_S: disarmed (it falls; the flight is over)
                c.done_tick = self.tick
                if self.shared:
                    self._park(c)
        for c in self.crafts.values():
            if not c.done and self.tick >= round(self.cfg["limit"] / DT):
                c._finish("time_limit")
                c.done_tick = self.tick
                if self.shared:
                    self._park(c)

    @property
    def done(self):
        return all(c.done for c in self.crafts.values())

    def _view(self):
        """Every FPV camera's world pose, every drone's pose and the shutters now (a seat's image shows the oldest
        kept view)."""
        out = dict(tick=self.tick, mocap=np.asarray(self.data.mocap_pos).copy(), cams={}, drones={})
        for s, c in self.crafts.items():
            rot = self.data.xmat[c.body].reshape(3, 3)
            pos = self.data.xpos[c.body] + rot @ np.array(CAMERA["body_position"])
            cam = rot @ CAM_TO_BODY
            out["cams"][s] = (pos.copy(), (-cam[:, 2]).copy(), cam[:, 1].copy())
            out["drones"][s] = (self.data.qpos[c.qa:c.qa + 3].copy(), self.data.qpos[c.qa + 3:c.qa + 7].copy())
        return out

    def view_of(self, seat):
        v = self.views[0]
        pos, fw, up = v["cams"][seat]
        out = dict(tick=v["tick"], pos=pos, forward=fw, up=up, mocap=v["mocap"])
        if self.shared:
            out["drones"] = v["drones"]
        return out

    def snapshot(self) -> dict:
        """Everything that decides this flight from now on (the API test's case start states), as JSON numbers (single
        player only)."""
        if self.shared:
            raise ValueError("snapshots are for single-player races")
        c = self.crafts["A"]
        st = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(self.model, self.data, st, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return dict(seed=self.seed, level=self.level, round=self.round_no, physics=st.tolist(),
                    omega=c.omega.tolist(), duty=c.duty.tolist(), rate_i=c.rate_i.tolist(),
                    gust=self.gust.tolist(), gust_rng=self.gust_rng.bit_generator.state, soc=c.soc,
                    v_term=c.v_term, current=c.current, used_mah=c.used_mah, thrust=c.thrust.tolist(),
                    command=c.command, command_until=c.command_until, tick=self.tick,
                    sim_steps=self.sim_steps, passed=c.passed, gate_times=list(c.gate_times))

    @classmethod
    def restore(cls, snap: dict) -> "Race":
        r = cls(int(snap["seed"]), int(snap["level"]), int(snap["round"]))
        c = r.crafts["A"]
        mujoco.mj_setState(r.model, r.data, np.asarray(snap["physics"], float), mujoco.mjtState.mjSTATE_FULLPHYSICS)
        for k in ("omega", "duty", "rate_i", "thrust"):
            setattr(c, k, np.asarray(snap[k], float))
        r.gust = np.asarray(snap["gust"], float)
        r.gust_rng.bit_generator.state = snap["gust_rng"]
        c.soc, c.v_term, c.current, c.used_mah = snap["soc"], snap["v_term"], snap["current"], snap["used_mah"]
        c.command, c.command_until = dict(snap["command"]), int(snap["command_until"])
        r.tick, r.sim_steps, c.passed = int(snap["tick"]), int(snap["sim_steps"]), int(snap["passed"])
        c.gate_times = list(snap["gate_times"])
        r._move_shutters(float(r.data.time))
        mujoco.mj_forward(r.model, r.data)
        r.views = [r._view()]
        return r

    def state_hash(self):
        if not self.shared:
            return self.crafts["A"].state_hash()
        return sha_of({s: c.state_hash() for s, c in self.crafts.items()})

    def spec(self, seat="A"):
        """Public geometry, vehicle and limits. No seed: the course, wind, gusts and shutter phases follow from it."""
        out = dict(
            protocol="eai-standard-realtime/1.0",
            version=VERSION,
            configuration=dict(level=self.level),
            timing=dict(control_dt_s=DT, physics_dt_s=float(self.model.opt.timestep), max_race_s=self.cfg["limit"]),
            arena_bounds_m=BOUNDS,
            hall_m=HALL,
            wind=dict(mean_amplitude_m_s=self.cfg["wind"], gust_sigma_m_s=self.cfg["gust"],
                      description="a smooth seeded wind (up to about 0.8 x the mean amplitude per horizontal axis) "
                                  "plus seeded gusts (first-order filtered noise, time constant 1.2 s, sigma per "
                                  "horizontal axis), new every round; it acts through the drag on the airspeed"),
            moving_obstacles=dict(
                count=len(self.shutters), gate_numbers=SHUTTERS[self.level]["gates"], color="magenta",
                width_m=SHUTTERS[self.level]["width"], height_m=OPENING + 2 * BORDER, thickness_m=SHUTTER_THICKNESS,
                gate_normal_offset_m=SHUTTER_OFFSET, amplitude_m=SHUTTERS[self.level]["amplitude"],
                period_range_s=SHUTTERS[self.level]["periods"],
                motion="sinusoidal translation along each gate lateral axis; seeded period and phase, new every round",
                observation="infer current position and motion from timestamped RGB; no phase or state API"),
            obstacles=dict(
                count=len(self.panels), color="blue", width_m=PANEL_WIDTH, height_m=PANEL_HEIGHT, bottom_z_m=0.0,
                thickness_m=PANEL_THICKNESS,
                placement="across the course between two consecutive gates, floor to ceiling (an obstacle to avoid, "
                          "F9U: at least 2.5 m of free space past either end); infer the pose from RGB"),
            vehicle=dict(VEHICLE, flight_controller=FC,
                         start=f"{START_BACK} m before gate 1 on its axis, level, hovering at the hover throttle, "
                               "facing gate 1 (+x)",
                         model="per motor: steady rotor speed = duty * rotor_speed_max * battery_v / v_ref; rotor "
                               "speed first-order lag motor_tau; thrust = (thrust_max / rotor_speed_max^2) w^2 (1 - "
                               "axial inflow / (pitch w / 2 pi)) / (1 - (R / 4 z)^2); drag torque kappa thrust; "
                               "battery terminal voltage = open-circuit(soc) - current * internal resistance; the "
                               "toolkit's quad_model.py is the simulator's own vehicle model"),
            camera=dict(name="fpv", width=CAMERA["width"], height=CAMERA["height"], fovy_degrees=CAMERA["fovy_deg"],
                        hfov_degrees=CAMERA["hfov_deg"], uptilt_degrees=CAMERA["uptilt_deg"],
                        body_position=CAMERA["body_position"], camera_to_body_rotation=CAM_TO_BODY.tolist(),
                        latency_s=CAMERA["latency_steps"] * DT,
                        convention="MuJoCo/OpenGL camera: x right, y up, looks along -z; tilted up by uptilt from "
                                   "the body x axis; the image shows the world latency_s before the step the "
                                   "observation was requested at (the platform delivers it game spec "
                                   "sensors.camera_latency_steps later)"),
            gates=dict(
                count=self.n, laps=LAPS, crossings_total=self.total, opening_width_m=OPENING,
                opening_height_m=OPENING, border_m=BORDER, frame_depth_m=BORDER,
                centre_height_range_m=self.cfg["height"], min_spacing_m=7.0,
                stands="grey posts under both sides of the frame, floor to frame",
                sequence="1, 2, ..., N per lap, 3 laps, then gate 1 again: the finish",
                lap_min_m=MIN_LAP_M,
                circuit="counter-clockwise seen from above, on a perturbed loop round the hall's centre (20, 0); "
                        "gate 1 faces +x",
                tag=dict(cell_pitch_m=TAG_PITCH, cell_size_m=0.09, centre_above_outer_frame_m=TAG_OFFSET,
                         front_offset_m=-0.034,
                         encoding="8 cells left-to-right from front: 4-bit gate number MSB first, then complement"),
                crossing=f"in order, front to back, vehicle centre with {RADIUS} m edge clearance"),
            action=dict(type="acro", fields=["throttle", "rates", "duration"], throttle_range=[0.0, 1.0],
                        rates_max_rad_s=FC["rate_max_rad_s"], duration_range=[0.01, 1.0],
                        expiry="after its duration: body rates 0, the throttle stays (sticks centred); with no new command "
                               f"for {FAILSAFE_S:g} s more the flight controller's failsafe disarms the motors and "
                               "the flight ends (reason failsafe)"),
        )
        g = self.gates[0]
        if self.shared:
            side = np.array([-math.sin(g.yaw), math.cos(g.yaw), 0.0])
            offs = [self.back * g.normal - y * side for y in slot_offsets(len(self.seats))]
        else:
            offs = [g.center - self.crafts["A"].start]
        if self.shared:
            starts = [g.center - o for o in offs]
        else:
            starts = [self.crafts["A"].start]
        out["start"] = dict(gate1_offset_m_by_slot=[[round(float(x), 9) for x in o] for o in offs],
                            position_m_by_slot=[[round(float(x), 9) for x in p] for p in starts],
                            text="gate 1's centre relative to your start position (world frame), for each start slot "
                                 "(your slot in a heat: the observation's start_slot; racing: slot 0), and the start "
                                 "positions themselves in the hall's frame (the start pad: the only place you are "
                                 "told; from then on your program localizes itself). Every start is level, hovering, "
                                 "facing gate 1 (+x, heading 0)")
        out["sensors_onboard"] = dict(
            imu=IMU, attitude_estimate=AHRS,
            telemetry="observation robot: attitude_wxyz (the flight controller's estimate, AHRS), gyro_rad_s and "
                      "accel_m_s2 (the latest 10 ms IMU sample, body frame), imu (the last "
                      f"{IMU['history_steps']} samples: steps = the control step each sample ends at, newest last), "
                      "battery_v, current_a, used_mah, rotor_speed_rad_s (bidirectional DShot RPM telemetry); no "
                      "position and no velocity: like a real racer (A2RL, Swift) your program estimates them from its "
                      "camera and its IMU",
            timing_system="during a flight the race's timing system gives the passes of the start / finish gate "
                          "(gate 1): lap and lap_times, and the referee's count of the gates passed in order: "
                          "gates_passed (a gate missed, passed out of order or backwards is not counted, so it stays "
                          "the same until you pass the missed gate) and next_gate (the number of the gate to pass "
                          "next); the times of the other gates (gate_times) are null until the flight is over; no "
                          "position, no gate coordinate")
        if self.shared:
            n = len(self.seats)
            out["vehicle"]["start"] = (f"on a start line {self.back:g} m before gate 1, perpendicular to its axis: {n} "
                                       f"slots {SLOT_SPACING:g} m apart (slot 0 leftmost seen facing gate 1), level, "
                                       "hovering at the hover throttle, facing gate 1 (+x); your slot in a heat: the "
                                       "observation's start_slot")
            out["other_drones"] = dict(
                count=n - 1, colours={s: FPV_COLOURS_NAME[s] for s in self.seats if s != seat},
                your_colour=FPV_COLOURS_NAME[seat],
                visible="the other drones fly in your world and show in your FPV image with an LED colour per seat "
                        "(green A, yellow B, teal C, lime D; the scripted pilot yellow); no position API",
                collision="a contact between two drones ends both flights; the referee names the one at fault "
                          "(sport.toml D5)")
        return out


def placing_key(result):
    """Placing of one flight (F9U C.6.4 / C.6.5): finishers by time; then more gates passed, at equal gates the earlier
    time at the last gate; no gate passed comes last; a drone disqualified in the heat after all of them (C.9.1).
    Lower is better."""
    if result.get("disqualified"):
        return (2, 0, 0.0)
    if result["finished"]:
        return (0, result["finish_time_s"], 0.0)
    g = result["gates_passed"]
    return (1, -g, result["last_gate_time_s"] if g else math.inf)


PROGRESS_TIME_WEIGHT = 0.5     # an unfinished flight's time term: at most half a gate crossing (revision 16)


def course_progress(result, limit):
    """The score of one flight (revision 16, sport.toml [score]): one number in [0, 2) that orders flights as
    placing_key does (F9U C.6.3 a, C.6.5: the finishers first, by time; then the others by their progress, then the
    time of it). A finished flight: 1 + (limit - its time) / limit, in [1, 2). An unfinished one: (g + 0.5 x (limit -
    the time at its last gate) / limit) / (3 N + 1), below 1, where g = its gate crossings in order (the whole part of
    the score x (3 N + 1) is g); no gate: 0. A flight disqualified in a shared heat: 0."""
    if result.get("disqualified"):
        return 0.0
    if result["finished"]:
        return 1.0 + (limit - result["finish_time_s"]) / limit
    g, total = int(result["gates_passed"]), int(result["gates_total"])
    if g <= 0 or total <= 0:
        return 0.0
    t = min(max(float(result["last_gate_time_s"]), 0.0), limit)
    return (g + PROGRESS_TIME_WEIGHT * (limit - t) / limit) / total


def heat_slots(kind, seats, n, seed):
    """Start slots of the n-th counted heat of a shared event (slot 0 = leftmost facing gate 1; a restart keeps the
    slots of the heat it restarts and does not advance n). race: rotated by one slot per heat, so every seat starts
    once from every slot in 4 heats; duel and match: heat 1 in seat order, heat 2 swapped, later heats by a seeded
    lot."""
    if kind == "race":
        return {s: (i + n - 1) % len(seats) for i, s in enumerate(seats)}
    if n == 1:
        flip = False
    elif n == 2:
        flip = True
    else:
        flip = bool(np.random.Generator(np.random.PCG64([seed, n, 0x5107])).integers(2))
    order = seats[::-1] if flip else seats
    return {s: i for i, s in enumerate(order)}


class Heat:
    """One round (racing: one Race per seat, each in its own world, as revision 6) or one heat of a shared format
    (duel, race, match: one Race world with every seat's drone, and the scripted pilot's in the match), stepped on one
    clock. A shared heat ends when every flight is over, when its placing is decided (two drones), RACE_GRACE_S after
    the first finish (race), or at once for a restart (a mid-air collision before gate 1, F9U C.6.2 / C.8.2)."""

    def __init__(self, seed, level, number, seats, kind="solo", restart_of=None, pilot=None, index=None):
        self.number, self.kind, self.seed = number, kind, seed
        self.index = number if index is None else index   # the counted heat this is (a restart: the one it restarts)
        self.seats = tuple(seats)
        self.restart_of = restart_of
        self.pilot = pilot
        if kind == "solo":
            self.world = None
            self.races = {s: Race(seed, level, number) for s in self.seats}
        else:
            everyone = self.seats + ((OPP,) if pilot is not None else ())
            self.slots = heat_slots(kind, everyone, self.index, seed)
            self.world = Race(seed, level, number, seats=everyone, slots=self.slots)
            self.world.no_fault = kind == "race"      # heat / race: no fault call for a mid-air contact (NO_FAULT_TEXT)
            self.races = dict(self.world.crafts)
            if pilot is not None:
                pilot.start(self.world)
        self.k = 0
        self.done = False
        self.end = "running"
        self.first_finish_k = None
        self.checkpoints = {s: {"0": r.state_hash()} for s, r in self.races.items()}

    def act(self, seat, action):
        self.races[seat].act(action)

    def step(self):
        if self.done:
            raise ValueError("heat is over")
        if self.world is None:
            for s in self.seats:
                r = self.races[s]
                if not r.done:
                    r.step()
                    if r.tick % 50 == 0 or r.done:
                        self.checkpoints[s][str(r.tick)] = r.state_hash()
        else:
            if self.pilot is not None and not self.races[OPP].done:
                self.pilot.control(self.world)
            self.world.step()
            if self.world.tick % 50 == 0:
                for s, r in self.races.items():
                    self.checkpoints[s][str(self.world.tick)] = r.state_hash()
        self.k += 1
        if self.world is not None and self.world.restart and self.restart_of is None:
            self._stop("restart")
        elif all(r.done for r in self.races.values()):
            self.done, self.end = True, "all_done"
        elif self.kind == "race":
            if self.first_finish_k is None and any(r.reason == "finished" for r in self.races.values()):
                self.first_finish_k = self.k
            if self.first_finish_k is not None and self.k - self.first_finish_k >= round(RACE_GRACE_S / DT):
                self._stop("finish_grace")
        elif len(self.races) == 2 and self._decided():
            self._stop("decided")

    def _stop(self, end):
        self.done, self.end = True, end
        for r in self.races.values():
            if not r.done:
                r._finish("heat_decided" if end == "decided" else "heat_over" if end == "finish_grace" else "restart")
                r.done_tick = r.w.tick if self.world is not None else r.tick

    def _decided(self):
        """Two drones: the placing cannot change any more (a drone at fault in a collision is placed last)."""
        a, b = list(self.races)
        for x, y in ((a, b), (b, a)):
            rx, ry = self.races[x], self.races[y]
            if not rx.done or ry.done:
                continue
            if getattr(rx, "disqualified", False):
                return True
            if rx.reason == "finished":
                if float(ry.data.time) > rx.gate_times[-1]:
                    return True
            else:
                g = rx.passed
                if ry.passed > g or (g and ry.passed == g and ry.gate_times[g - 1] < rx.gate_times[g - 1]):
                    return True
        return False

    def results(self):
        return {s: r.result() for s, r in self.races.items()}

    def placing(self):
        """The seats (and the scripted pilot) in placing order, ties (e.g. two drones disqualified in the heat) by a
        seeded lot of the heat (not by the seat names)."""
        res = self.results()
        lot = list(np.random.Generator(np.random.PCG64([self.seed, self.number, 0x71E])).permutation(len(res)))
        order = list(res)
        return sorted(res, key=lambda s: (placing_key(res[s]), lot[order.index(s)]))

    def winner(self):
        if len(self.races) != 2:
            return None
        a, b = list(self.races)
        ka, kb = placing_key(self.races[a].result()), placing_key(self.races[b].result())
        return a if ka < kb else b if kb < ka else None

    def incidents(self):
        return list(self.world.incidents) if self.world is not None else []

    def summary(self):
        out = dict(number=self.number, ticks=self.k, end=self.end, winner=self.winner(), results=self.results())
        if self.world is not None:
            out.update(slots=dict(self.slots), incidents=self.incidents(), restart_of=self.restart_of,
                       placing=self.placing())
        return out


class Event:
    """The whole contest. single (racing): ROUNDS qualifying rounds, one world per round. duel (A, B), match (A against
    the scripted pilot) and race (A-D): shared heats. duel and match: heats until HEATS_TO_WIN wins (MAX_HEATS);
    race (three or four drones: formats heat and race): one heat per start slot with the slots rotated, F9U C.6.5.3
    points (1, 2, 3, 4 per place, fewer is better). A heat
    restarted after a mid-air collision before gate 1 does not count (the restart does). Every at-fault collision is a
    warning; the WARNINGS_OUT-th disqualifies the seat from the event (duel, match: it loses; race: retired)."""

    def __init__(self, seed, level, seats=("A",), kind=None, pilot=None, first=None):
        self.seed, self.level, self.seats = seed, level, tuple(seats)
        i = self.seats.index(first) if first in self.seats else 0
        self.order = self.seats[i:] + self.seats[:i]   # start slots of heat 1 from the left: FIRST_PLAYER first
        if kind is None:
            kind = "solo" if len(self.seats) == 1 else "duel"
        if kind not in ("solo", "duel", "race", "match"):
            raise ValueError("unknown event kind")
        if (kind, len(self.seats)) not in (("solo", 1), ("duel", 2), ("race", HEAT_SEATS), ("race", RACE_SEATS),
                                           ("match", 1)):
            raise ValueError("seats do not fit the event kind")
        self.kind = kind
        self.pilot = pilot if kind == "match" else None
        if kind == "match" and pilot is None:
            raise ValueError("a match needs the scripted pilot")
        self.sides = self.seats + ((OPP,) if kind == "match" else ())
        self.warnings = {s: 0 for s in self.sides}
        self.retired = {}                            # race: seat -> (heat number, why)
        self.out = None                              # duel / match: the seat disqualified from the event
        self.heat = self._new_heat(1, index=1)
        first = self.heat.races[self.seats[0]]
        self.fingerprint = hashlib.sha256(canonical(dict(
            version=VERSION, kind=self.kind, rounds=ROUNDS, heats_to_win=HEATS_TO_WIN, max_heats=MAX_HEATS,
            course=(first.fingerprint if self.kind == "solo" else self.heat.world.fingerprint))).encode()).hexdigest()
        self.closed = []
        self.closed_heats = []
        self.over = False

    def _new_heat(self, number, restart_of=None, index=None):
        if self.kind == "solo":
            return Heat(self.seed, self.level, number, self.seats)
        flying = tuple(s for s in self.order if s not in self.retired)
        return Heat(self.seed, self.level, number, flying, self.kind, restart_of, self.pilot, index)

    def counted(self):
        """The closed heats that count (not the ones restarted)."""
        return [h for h in self.closed if h.get("end") != "restart"]

    def close_heat(self):
        if not self.heat.done or self.over:
            raise ValueError("no finished heat to close")
        s = self.heat.summary()
        self.closed.append(s)
        self.closed_heats.append(self.heat)
        for inc in s.get("incidents", []):
            if inc["at_fault"] is not None:
                self.warnings[inc["at_fault"]] += 1
        for side, n in self.warnings.items():
            if n >= WARNINGS_OUT:
                if self.kind == "race" and side not in self.retired:
                    self.retired[side] = (s["number"], "warnings")
                elif self.kind in ("duel", "match") and self.out is None:
                    self.out = side
        n = len(self.counted())
        if self.kind == "solo":
            self.over = len(self.closed) >= ROUNDS
        elif self.kind == "race":
            running = [x for x in self.seats if x not in self.retired]
            self.over = n >= race_heats(len(self.seats)) or len(running) <= 1
        else:
            wins = self.wins()
            self.over = self.out is not None or max(wins.values()) >= HEATS_TO_WIN or n >= MAX_HEATS
        if len(self.closed) >= MAX_UNITS:
            self.over = True
        if not self.over:
            restart = s["number"] if s["end"] == "restart" else None
            index = self.heat.index if restart is not None else n + 1   # slots: by the counted heat, not the number
            self.heat = self._new_heat(len(self.closed) + 1, restart, index)
        return self.closed[-1]

    def retire(self, seat, why):
        """race: a seat leaves the event (no show, a missed review): no more heats, classified after the running
        seats, the later retirement first."""
        if self.kind != "race" or seat in self.retired:
            return False
        self.retired[seat] = (len(self.closed), why)
        if len([x for x in self.seats if x not in self.retired]) <= 1:
            self.over = True
        return True

    def wins(self):
        return {s: sum(h["winner"] == s for h in self.counted()) for s in self.sides}

    def points(self):
        """race: F9U C.6.5.3, 1 / 2 / 3 / 4 points per place in each counted heat (fewer is better)."""
        out = {s: 0 for s in self.seats}
        for h in self.counted():
            for i, s in enumerate(h.get("placing", [])):
                if s in out:
                    out[s] += i + 1
        return out

    def flights(self, seat):
        return [h["results"][seat] for h in self.closed if seat in h["results"]]

    def standing(self, seat):
        flights = [r for h in self.counted() for s, r in h["results"].items() if s == seat] \
            if self.kind != "solo" else self.flights(seat)
        keys = sorted(placing_key(r) for r in flights)
        finished = sorted(r["finish_time_s"] for r in flights if r["finished"])
        best = min(flights, key=placing_key) if flights else None
        out = dict(flights=len(flights), finished=len(finished), times_s=finished,
                   best_time_s=finished[0] if finished else None,
                   second_time_s=finished[1] if len(finished) > 1 else None,
                   third_time_s=finished[2] if len(finished) > 2 else None,
                   best_gates=best["gates_passed"] if best else 0,
                   # revision 22 (11-05): the best flight's course progress (course_progress: the racing score,
                   # Match.continuous_score), shown next to `finished` (a finish scores 1 + (limit - time) / limit)
                   course_progress=round(max((course_progress(r, LEVELS[self.level]["limit"]) for r in flights),
                                             default=0.0), 6),
                   best_key=[[k[0], k[1], k[2] if math.isfinite(k[2]) else None] for k in keys])
        if self.kind != "solo":
            out["warnings"] = self.warnings.get(seat, 0)
        return out

    def duel_winner(self):
        """duel and match: the side disqualified from the event loses; else heat wins; then the C.6.3 a order of the
        heat results; then the last heat's winner; then a seeded lot."""
        if self.kind not in ("duel", "match") or not self.over:
            return None, None
        a, b = self.sides
        if self.out is not None:
            return (b if self.out == a else a), "disqualification"
        w = self.wins()
        if w[a] != w[b]:
            return (a if w[a] > w[b] else b), ("heat_wins" if max(w.values()) >= HEATS_TO_WIN else "most_heat_wins")
        ka = sorted(placing_key(h["results"][a]) for h in self.counted())
        kb = sorted(placing_key(h["results"][b]) for h in self.counted())
        for x, y in zip(ka, kb):
            if x != y:
                return (a if x < y else b), "best_results"
        for h in reversed(self.counted()):
            if h["winner"]:
                return h["winner"], "last_heat_winner"
        lot = int(np.random.Generator(np.random.PCG64([self.seed, 0x107])).integers(2))
        return self.sides[lot], "lot"

    def seeded(self) -> bool:
        """Revision 20: format heat (three drones) is an elimination heat: a tie on points goes to the better seed
        (F9U C.6.4: the qualifying ranking), the seats being given in seeding order (seat A the best time trial; the
        competition runner's heats_final@1 seats each heat so). The final (four) keeps the last heat's placing
        (C.6.5.3)."""
        return self.kind == "race" and len(self.seats) == HEAT_SEATS

    def classification(self):
        """race: the running seats by points (fewer first), then (format heat) the seeding (seat order), then the
        placing in the last counted heat, then a seeded lot; then the retired seats, the later retirement first."""
        pts = self.points()
        last = self.counted()[-1]["placing"] if self.counted() else []
        lot = list(np.random.Generator(np.random.PCG64([self.seed, 0x1A7])).permutation(len(self.seats)))
        running = [s for s in self.seats if s not in self.retired]
        seed_of = (lambda s: self.seats.index(s)) if self.seeded() else (lambda s: 0)
        running.sort(key=lambda s: (pts[s], seed_of(s), last.index(s) if s in last else len(last),
                                    lot[self.seats.index(s)]))
        retired = sorted(self.retired, key=lambda s: (-self.retired[s][0], lot[self.seats.index(s)]))
        return running + retired

    def summary(self):
        out = dict(version=VERSION, kind=self.kind, level=self.level, seats=list(self.seats), over=self.over,
                   heats=list(self.closed), standings={s: self.standing(s) for s in self.seats})
        if self.kind in ("duel", "match"):
            winner, how = self.duel_winner()
            out.update(wins=self.wins(), winner=winner, decided_by=how, warnings=dict(self.warnings))
        elif self.kind == "race":
            out.update(points=self.points(), warnings=dict(self.warnings),
                       retired={s: list(v) for s, v in self.retired.items()},
                       classification=self.classification() if self.over else None)
        return out
