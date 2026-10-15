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
import re
from dataclasses import dataclass

import mujoco
import numpy as np

import looks as LOOKS

VERSION = "drone-race/6.0"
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
HEATS_TO_WIN = 2           # duel: successive final races, the first seat with two heat wins (F9U C.6.5.3)
MAX_HEATS = 5
DUEL_LEVEL = 2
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
    if type(seed) is not int or not 0 <= seed < 2**32 or type(level) is not int or level not in LEVELS:
        raise ValueError("seed must be uint32; level must be 1, 2 or 3")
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


def drone_xml(dressed=False):
    v = VEHICLE
    geoms = [
        f'<inertial pos="0 0 0" mass="{v["mass_kg"]}" diaginertia="{" ".join(map(str, v["inertia_kg_m2"]))}"/>',
        '<geom name="hull" type="box" size="0.06 0.022 0.012" rgba="0.06 0.06 0.07 1" mass="0"/>',
        '<geom type="box" pos="-0.005 0 0.032" size="0.045 0.018 0.016" rgba="0.95 0.75 0.1 1" mass="0" '
        'contype="0" conaffinity="0"/>',
        '<geom type="box" pos="0.055 0 0.018" size="0.012 0.015 0.012" rgba="0.12 0.12 0.13 1" mass="0" '
        'contype="0" conaffinity="0"/>',
    ]
    for i, (x, y) in enumerate(v["motor_xy_m"]):
        geoms.append(f'<geom name="arm{i}" type="box" pos="{x / 2} {y / 2} 0" euler="0 0 {math.atan2(y, x)}" '
                     f'size="{math.hypot(x, y) / 2} 0.009 0.003" rgba="0.10 0.10 0.11 1" mass="0"/>')
        geoms.append(f'<geom name="motor{i}" type="cylinder" pos="{x} {y} 0.01" size="0.014 0.009" '
                     'rgba="0.55 0.57 0.6 1" mass="0"/>')
        color = "0.95 0.25 0.1 0.35" if x > 0 else "0.85 0.88 0.9 0.30"
        geoms.append(f'<geom name="prop{i}" type="cylinder" pos="{x} {y} 0.022" size="{v["prop_radius_m"]} 0.002" '
                     f'rgba="{color}" mass="0"/>')
    c = CAMERA
    xs, ys = CAM_TO_BODY[:, 0], CAM_TO_BODY[:, 1]
    cam = (f'<camera name="fpv" pos="{" ".join(map(str, c["body_position"]))}" '
           f'xyaxes="{" ".join(f"{q:.9f}" for q in (*xs, *ys))}" fovy="{c["fovy_deg"]}"/>')
    if dressed:                                   # display only: the race's geoms hidden (group 3), the quad's look
        geoms = [geoms[0]] + [x.replace("<geom ", '<geom group="3" ', 1) for x in geoms[1:]]
        geoms += LOOKS.drone_parts(v["motor_xy_m"], v["prop_radius_m"], c["body_position"], c["uptilt_deg"])
    return f'<body name="drone" pos="0 0 1.6"><freejoint/>{"".join(geoms)}{cam}</body>'


SEAT_COLOURS = {"A": "1.0 0.32 0.2", "B": "0.25 0.62 1.0"}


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


def scene_xml(gates, panels=(), shutters=(), drone=True, dressed=False, cutaway=False):
    """The MJCF scene. dressed: the display look of looks.py (visual-only geoms and materials; the same bodies,
    collision geometry and kinematics) for the players' and spectators' images; the physics model is never dressed.
    cutaway (display only, the replay's camera outside the hall): no ceiling and no near wall."""
    parts = []
    for i, g in enumerate(gates):
        geoms = []
        for y, z, sy, sz in [
            (-g.width / 2 - BORDER / 2, 0, BORDER / 2, g.height / 2 + BORDER),
            (g.width / 2 + BORDER / 2, 0, BORDER / 2, g.height / 2 + BORDER),
            (0, g.height / 2 + BORDER / 2, g.width / 2, BORDER / 2),
            (0, -g.height / 2 - BORDER / 2, g.width / 2, BORDER / 2),
        ]:
            look = 'material="look_gate"' if dressed else 'rgba="0.95 0.16 0.025 1"'
            geoms.append(f'<geom name="gate_{i}_{len(geoms)}" type="box" pos="0 {y} {z}" '
                         f'size="{BORDER / 2} {sy} {sz}" {look}/>')
        low = g.center[2] - g.height / 2 - BORDER          # stands: grey posts from the floor to the frame
        if low > 0.05:
            for k, y in enumerate((-g.width / 2 - BORDER / 2, g.width / 2 + BORDER / 2)):
                geoms.append(f'<geom name="stand_{i}_{k}" type="box" pos="0 {y} {-g.height / 2 - BORDER - low / 2}" '
                             f'size="{STAND} {STAND} {low / 2}" rgba="0.42 0.44 0.46 1"/>')
        tag_z = g.height / 2 + BORDER + TAG_OFFSET
        geoms.append(f'<geom name="tag_{i}" type="box" pos="-0.057 0 {tag_z}" size="0.012 0.52 0.07" '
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
    for i, p in enumerate(panels):
        c = " ".join(f"{x:.9g}" for x in p.center)
        parts.append(f'<geom name="panel_{i}" type="box" pos="{c}" euler="0 0 {p.yaw - math.pi / 2:.12g}" '
                     f'size="{PANEL_THICKNESS / 2} {p.width / 2} {PANEL_HEIGHT / 2}" rgba="0.025 0.2 0.95 1"/>')
    for i, s in enumerate(shutters):
        c = " ".join(f"{x:.9g}" for x in s.position(0.0))
        parts.append(f'<body name="shutter_body_{i}" mocap="true" pos="{c}" euler="0 0 {s.gate.yaw:.12g}">'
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
    {drone_xml(dressed) if drone else ""}
  </worldbody>
</mujoco>'''


def ocv(soc):
    return VEHICLE["battery"]["cells"] * float(np.interp(soc, SOC_T, OCV_T))


class Race:
    """One drone's flight of one round (a heat holds one Race per seat, each in its own MuJoCo world)."""

    def __init__(self, seed=101, level=1, round_no=1):
        if type(round_no) is not int or not 1 <= round_no <= max(ROUNDS, MAX_HEATS):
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
        self.xml = scene_xml(self.gates, self.panels, self.shutters)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.data.qpos[:3] = start_position(self.gates)
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.fingerprint = hashlib.sha256((VERSION + mujoco.__version__ + self.xml + canonical(dict(
            configuration=self.cfg, round=round_no, wind_phase=self.wind_phase.tolist(), bounds=BOUNDS,
            vehicle=VEHICLE, fc=FC, camera=CAMERA,
            shutters=[dict(gate=h.gate.number, amplitude=h.amplitude, width=h.width, period=h.period, phase=h.phase)
                      for h in self.shutters]))).encode()).hexdigest()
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
        self.tick = self.sim_steps = self.passed = 0
        self.done = False
        self.reason = "running"
        self.hit = None
        self.gate_times, self.events, self.actions = [], [], []
        self._move_shutters(0.0)
        mujoco.mj_forward(self.model, self.data)
        self.views = [self._view()]

    def max_thrust_now(self):
        """Full-duty static thrust of one motor at the present terminal voltage."""
        return K_F * (VEHICLE["rotor_speed_max_rad_s"] * self.v_term / VEHICLE["v_ref_V"]) ** 2

    # ---------------------------------------------------------------------------------------------- commands
    def act(self, action):
        if self.done:
            raise ValueError("race is over")
        action = validate_action(action)
        self.command = action
        self.command_until = self.tick + max(1, math.ceil(action["duration"] / DT - 1e-9))
        self.actions.append({"tick": self.tick, "action": action})

    def _rate_loop(self, throttle, rates_cmd, h):
        """Betaflight-like acro: PI rate loop on the gyro, duty-space mixer with airmode."""
        w = self.data.qvel[3:6]                     # the free joint's angular velocity is in the body frame
        err = rates_cmd - w
        self.rate_i = np.clip(self.rate_i + err * h, -FC["rate_i_limit"], FC["rate_i_limit"])
        alpha = np.array(FC["rate_kp_per_s"]) * err + np.array(FC["rate_ki_per_s2"]) * self.rate_i
        torque = J * alpha + np.cross(w, J * w)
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

    def _forces(self, t, h):
        v = VEHICLE
        Rm = self.data.xmat[self.body].reshape(3, 3)
        v_air_b = Rm.T @ (self.data.qvel[:3] - self.wind(t))
        w_body = self.data.qvel[3:6]
        w_ss = self.duty * v["rotor_speed_max_rad_s"] * self.v_term / v["v_ref_V"]
        omega_new = self.omega + (w_ss - self.omega) * (1 - math.exp(-h / v["motor_tau_s"]))
        w_dot = (omega_new - self.omega) / h
        self.omega = omega_new
        v_in = v_air_b[2] + np.cross(w_body, ROTOR_R)[:, 2]
        v_pitch = v["prop_pitch_m"] * self.omega / (2 * math.pi)
        inflow = np.clip(1.0 - v_in / np.maximum(v_pitch, 1e-3), 0.0, 1.25)
        z_rotor = self.data.xpos[self.body][2] + (Rm @ ROTOR_R.T)[2]
        ratio = v["prop_radius_m"] / (4 * np.maximum(z_rotor, v["prop_radius_m"] / 2))
        self.thrust = K_F * self.omega ** 2 * inflow / (1.0 - ratio ** 2)
        drag = v["rotor_drag_per_kg_s"]
        f_b = np.array([0.0, 0.0, float(self.thrust.sum())])
        f_b[:2] -= M * drag[0] / (4 * W_HOVER) * float(self.omega.sum()) * v_air_b[:2]
        f_b[2] -= M * drag[2] * v_air_b[2]
        f_b -= 0.5 * RHO * np.array(v["body_drag_area_m2"]) * np.abs(v_air_b) * v_air_b
        tq = ALLOC @ self.thrust
        tq[2] -= v["rotor_inertia_kg_m2"] * float(SPIN @ w_dot)
        tq -= v["rotor_inertia_kg_m2"] * float(SPIN @ self.omega) * np.cross(w_body, [0.0, 0.0, 1.0])
        self.data.xfrc_applied[self.body, :3] = Rm @ f_b
        self.data.xfrc_applied[self.body, 3:] = Rm @ tq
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
        self.events.append({"event": reason, "time": float(self.data.time), "tick": self.tick, "hit": self.hit})

    def _move_shutters(self, t):
        for i, s in enumerate(self.shutters):
            self.data.mocap_pos[i] = s.position(t)

    def next_gate(self):
        """The number (1..N) of the gate to pass next."""
        return self.passed % self.n + 1

    def step(self):
        if self.done:
            raise ValueError("race is over")
        self._update_gust()
        active = self.tick < self.command_until
        throttle = self.command["throttle"]
        rates = np.array(self.command["rates"]) if active else np.zeros(3)
        h = self.model.opt.timestep
        for _ in range(SUBSTEPS):
            before = self.data.qpos[:3].copy()
            t0 = float(self.data.time)
            self.duty = self._rate_loop(throttle, rates, h)
            self._forces(t0, h)
            self._move_shutters(t0)
            mujoco.mj_step(self.model, self.data)
            self._move_shutters(float(self.data.time))
            mujoco.mj_forward(self.model, self.data)
            self.sim_steps += 1
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("non-finite physics state")
            for c in self.data.contact[: self.data.ncon]:
                b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
                if self.body in (b1, b2):
                    other = c.geom2 if b1 == self.body else c.geom1
                    self.hit = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or f"geom{other}"
                    self._finish("collision")
                    break
            if self.done:
                break
            pos = self.data.qpos[:3]
            if not all(BOUNDS[a][0] < pos[i] < BOUNDS[a][1] for i, a in enumerate(("x", "y", "z"))):
                self._finish("out_of_bounds")
                break
            fraction = self.gates[self.passed % self.n].crossed(before, pos)
            if fraction is not None:
                crossing = t0 + fraction * (float(self.data.time) - t0)
                self.passed += 1
                self.gate_times.append(crossing)
                self.events.append({"event": "gate", "gate": self.passed, "number": (self.passed - 1) % self.n + 1,
                                    "time": crossing, "tick": self.tick})
                if self.passed == self.total:
                    self._finish("finished")
                    break
        self.tick += 1
        mujoco.mj_forward(self.model, self.data)
        self.views.append(self._view())
        del self.views[:-(CAMERA["latency_steps"] + 1)]
        if not self.done and self.tick >= round(self.cfg["limit"] / DT):
            self._finish("time_limit")

    def _view(self):
        """The FPV camera's world pose and the shutters now (a seat's image shows the oldest kept view)."""
        rot = self.data.xmat[self.body].reshape(3, 3)
        pos = self.data.xpos[self.body] + rot @ np.array(CAMERA["body_position"])
        cam = rot @ CAM_TO_BODY
        return dict(tick=self.tick, pos=pos.copy(), forward=(-cam[:, 2]).copy(), up=cam[:, 1].copy(),
                    mocap=np.asarray(self.data.mocap_pos).copy())

    def view(self):
        """The view the seat's image shows: latency_steps control steps ago (fewer at the start of a round)."""
        return self.views[0]

    def lap(self):
        return 0 if self.passed == 0 else min(LAPS, (self.passed - 1) // self.n + 1)

    def snapshot(self) -> dict:
        """Everything that decides this flight from now on (the API test's case start states), as JSON numbers."""
        st = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(self.model, self.data, st, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return dict(seed=self.seed, level=self.level, round=self.round_no, physics=st.tolist(),
                    omega=self.omega.tolist(), duty=self.duty.tolist(), rate_i=self.rate_i.tolist(),
                    gust=self.gust.tolist(), gust_rng=self.gust_rng.bit_generator.state, soc=self.soc,
                    v_term=self.v_term, current=self.current, used_mah=self.used_mah, thrust=self.thrust.tolist(),
                    command=self.command, command_until=self.command_until, tick=self.tick,
                    sim_steps=self.sim_steps, passed=self.passed, gate_times=list(self.gate_times))

    @classmethod
    def restore(cls, snap: dict) -> "Race":
        r = cls(int(snap["seed"]), int(snap["level"]), int(snap["round"]))
        mujoco.mj_setState(r.model, r.data, np.asarray(snap["physics"], float), mujoco.mjtState.mjSTATE_FULLPHYSICS)
        for k in ("omega", "duty", "rate_i", "gust", "thrust"):
            setattr(r, k, np.asarray(snap[k], float))
        r.gust_rng.bit_generator.state = snap["gust_rng"]
        r.soc, r.v_term, r.current, r.used_mah = snap["soc"], snap["v_term"], snap["current"], snap["used_mah"]
        r.command, r.command_until = dict(snap["command"]), int(snap["command_until"])
        r.tick, r.sim_steps, r.passed = int(snap["tick"]), int(snap["sim_steps"]), int(snap["passed"])
        r.gate_times = list(snap["gate_times"])
        r._move_shutters(float(r.data.time))
        mujoco.mj_forward(r.model, r.data)
        r.views = [r._view()]
        return r

    def state_hash(self):
        state = np.empty(mujoco.mj_stateSize(self.model, STATE_SPEC))
        mujoco.mj_getState(self.model, self.data, state, STATE_SPEC)
        extra = np.concatenate([self.omega, self.duty, self.rate_i, self.gust,
                                [self.soc, self.v_term, self.current, self.used_mah]])
        judge = dict(tick=self.tick, round=self.round_no, configuration=self.cfg, sim_steps=self.sim_steps,
                     passed=self.passed, done=self.done, reason=self.reason, hit=self.hit, gate_times=self.gate_times,
                     command=self.command, command_until=self.command_until, events=self.events)
        return hashlib.sha256(state.astype("<f8").tobytes() + extra.astype("<f8").tobytes()
                              + canonical(judge).encode()).hexdigest()

    def result(self):
        """The referee's result of this flight (F9U C.6.1); gates are the sectors of an unfinished flight."""
        finished = self.reason == "finished"
        return dict(round=self.round_no, finished=finished, finish_time_s=self.gate_times[-1] if finished else None,
                    gates_passed=self.passed, gates_total=self.total,
                    laps_completed=max(0, (self.passed - 1) // self.n),
                    last_gate_time_s=self.gate_times[-1] if self.gate_times else None,
                    gate_times=list(self.gate_times), reason=self.reason, hit=self.hit, ticks=self.tick)

    def telemetry(self):
        """The flight controller's telemetry (position and velocity too: D10)."""
        return dict(position=self.data.qpos[:3].tolist(), quaternion_wxyz=self.data.qpos[3:7].tolist(),
                    velocity=self.data.qvel[:3].tolist(), angular_velocity_body=self.data.qvel[3:6].tolist(),
                    battery_v=float(self.v_term), current_a=float(self.current), used_mah=float(self.used_mah),
                    rotor_speed_rad_s=self.omega.tolist())

    def status(self):
        return dict(tick=self.tick, time_s=float(self.data.time), round=self.round_no, gates_passed=self.passed,
                    gates_total=self.total, next_gate=self.next_gate(), lap=self.lap(), laps=LAPS, done=self.done,
                    reason=self.reason, finished=self.reason == "finished", time_limit_s=self.cfg["limit"],
                    gate_times=list(self.gate_times), robot=self.telemetry(), command=dict(self.command),
                    command_until_tick=self.command_until)

    def spec(self):
        """Public geometry, vehicle and limits. No seed: the course, wind, gusts and shutter phases follow from it."""
        return dict(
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
                                   "the body x axis; the image shows the world latency_s before the observation"),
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
                        expiry="after its duration: body rates 0, the throttle stays (sticks centred)"),
        )


def placing_key(result):
    """Placing of one flight (F9U C.6.4 / C.6.5): finishers by time; then more gates passed, at equal gates the earlier
    time at the last gate; no gate passed comes last. Lower is better."""
    if result["finished"]:
        return (0, result["finish_time_s"], 0.0)
    g = result["gates_passed"]
    return (1, -g, result["last_gate_time_s"] if g else math.inf)


class Heat:
    """One round (single player) or heat (duel): one Race per seat on the same course with the same wind and
    shutters, stepped together on one clock."""

    def __init__(self, seed, level, number, seats):
        self.number = number
        self.seats = tuple(seats)
        self.races = {s: Race(seed, level, number) for s in self.seats}
        self.k = 0
        self.done = False
        self.end = "running"
        self.checkpoints = {s: {"0": r.state_hash()} for s, r in self.races.items()}

    def act(self, seat, action):
        self.races[seat].act(action)

    def step(self):
        if self.done:
            raise ValueError("heat is over")
        for s in self.seats:
            r = self.races[s]
            if not r.done:
                r.step()
                if r.tick % 50 == 0 or r.done:
                    self.checkpoints[s][str(r.tick)] = r.state_hash()
        self.k += 1
        if all(r.done for r in self.races.values()):
            self.done, self.end = True, "all_done"
        elif len(self.seats) == 2 and self._decided():
            self.done, self.end = True, "decided"
            for r in self.races.values():
                if not r.done:
                    r._finish("heat_decided")

    def _decided(self):
        for x, y in (self.seats, self.seats[::-1]):
            rx, ry = self.races[x], self.races[y]
            if not rx.done or ry.done:
                continue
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

    def winner(self):
        if len(self.seats) != 2:
            return None
        a, b = self.seats
        ka, kb = placing_key(self.races[a].result()), placing_key(self.races[b].result())
        return a if ka < kb else b if kb < ka else None

    def summary(self):
        return dict(number=self.number, ticks=self.k, end=self.end, winner=self.winner(), results=self.results())


class Event:
    """The whole contest: single player, ROUNDS qualifying rounds; duel, heats until HEATS_TO_WIN wins (MAX_HEATS)."""

    def __init__(self, seed, level, seats=("A",)):
        self.seed, self.level, self.seats = seed, level, tuple(seats)
        if len(self.seats) not in (1, 2):
            raise ValueError("one or two seats")
        self.kind = "single" if len(self.seats) == 1 else "duel"
        self.heat = Heat(seed, level, 1, self.seats)
        self.fingerprint = hashlib.sha256(canonical(dict(
            version=VERSION, kind=self.kind, rounds=ROUNDS, heats_to_win=HEATS_TO_WIN, max_heats=MAX_HEATS,
            course=self.heat.races[self.seats[0]].fingerprint)).encode()).hexdigest()
        self.closed = []
        self.closed_heats = []
        self.over = False

    def close_heat(self):
        if not self.heat.done or self.over:
            raise ValueError("no finished heat to close")
        self.closed.append(self.heat.summary())
        self.closed_heats.append(self.heat)
        if self.kind == "single":
            self.over = len(self.closed) >= ROUNDS
        else:
            wins = self.wins()
            self.over = max(wins.values()) >= HEATS_TO_WIN or len(self.closed) >= MAX_HEATS
        if not self.over:
            self.heat = Heat(self.seed, self.level, len(self.closed) + 1, self.seats)
        return self.closed[-1]

    def wins(self):
        return {s: sum(h["winner"] == s for h in self.closed) for s in self.seats}

    def flights(self, seat):
        return [h["results"][seat] for h in self.closed]

    def standing(self, seat):
        keys = sorted(placing_key(r) for r in self.flights(seat))
        finished = sorted(r["finish_time_s"] for r in self.flights(seat) if r["finished"])
        best = min(self.flights(seat), key=placing_key) if self.closed else None
        return dict(flights=len(self.closed), finished=len(finished), times_s=finished,
                    best_time_s=finished[0] if finished else None,
                    second_time_s=finished[1] if len(finished) > 1 else None,
                    third_time_s=finished[2] if len(finished) > 2 else None,
                    best_gates=best["gates_passed"] if best else 0,
                    best_key=[[k[0], k[1], k[2] if math.isfinite(k[2]) else None] for k in keys])

    def duel_winner(self):
        if self.kind != "duel" or not self.over:
            return None, None
        a, b = self.seats
        w = self.wins()
        if w[a] != w[b]:
            return (a if w[a] > w[b] else b), ("heat_wins" if max(w.values()) >= HEATS_TO_WIN else "most_heat_wins")
        ka = sorted(placing_key(r) for r in self.flights(a))
        kb = sorted(placing_key(r) for r in self.flights(b))
        for x, y in zip(ka, kb):
            if x != y:
                return (a if x < y else b), "best_results"
        for h in reversed(self.closed):
            if h["winner"]:
                return h["winner"], "last_heat_winner"
        lot = int(np.random.Generator(np.random.PCG64([self.seed, 0x107])).integers(2))
        return self.seats[lot], "lot"

    def summary(self):
        out = dict(version=VERSION, kind=self.kind, level=self.level, seats=list(self.seats), over=self.over,
                   heats=list(self.closed), standings={s: self.standing(s) for s in self.seats})
        if self.kind == "duel":
            winner, how = self.duel_winner()
            out.update(wins=self.wins(), winner=winner, decided_by=how)
        return out
