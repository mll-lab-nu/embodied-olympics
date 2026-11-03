"""Drone racing's practice racer (PPTRAIN 11-02, drone-race-20): a racing policy trained with reinforcement learning on
GPU (PPO on progress toward the next gate, the Swift method) in a vectorised copy of this world's physics
(screen/pp_train/: race.py's rigid body, rotors, battery, rate loop, wind and gusts, moving shutters, panels, the
referee's contacts, gate crossings and fault rules). Since drone-race-21 it is the practice player (sport.toml
[devworld.practice_player], opponent "practice_player"; PPTRAIN's draft had it as the variant "practice_racer"): a program of the platform's in the
practice player's container, never an official opponent. Trained from scratch: none of the official L3's weights or
files (rl_pilot.py, rl/); it imports none of the sport's modules.

Its interface: the low level's acro command (throttle 0-1, body rates within the flight controller's max rates, 0.05 s),
one decision every 3 control steps (sport.toml every = 3), taking effect at once (L = 0, as the practice service
applies it). Declared (sport.toml truth_state and the variant's text): its observation is its own drone's true state
(position, velocity, attitude, body rates, battery) and the referee's crossings, plus `truth_world`: this heat's true
course (gates, panels, each shutter's period and phase) and the other drones' true position and velocity (the policy
takes the nearest flying one; a duel has one). The practising seat never gets any of these.

    Racer(spec, seat, seed=0).act(view) -> an acro body or None    (core/local.py's player interface)

Inference: numpy float64, deterministic (the same view gives the same command), about 0.1 ms per decision.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = "racer_v1.npz"
OBS_DIM = 75
CMD_DURATION = 0.05
RATE_MAX = np.array([math.radians(670), math.radians(670), math.radians(400)])   # race.FC rate_max_rad_s
CENTRE = (20.0, 0.0)                                                             # race.CENTRE (the hall's centre)
HALF = 0.75                                                                      # race.OPENING / 2
CORNERS = np.array([[0, HALF, HALF], [0, -HALF, HALF], [0, -HALF, -HALF], [0, HALF, -HALF]], float)
LAPS = 3


def quat_mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Course:
    """One heat's true course from `truth_world` (gates, panels, shutters by gate index)."""

    def __init__(self, tw):
        self.gates = [(np.asarray(g["center"], float), float(g["yaw"])) for g in tw["gates"]]
        self.panels = [(np.asarray(p["center"], float), float(p["yaw"])) for p in tw["panels"]]
        self.shutters = {int(s["gate"]) - 1: s for s in tw["shutters"]}
        self.n = len(self.gates)
        self.wind = float(tw.get("wind_mean_m_s") or 0.0)


def observe(course, robot, passed, t, pending, other=None):
    """The policy's observation (OBS_DIM,), the training env's (screen/pp_train/rlenv.py Env.observe) for one drone."""
    pos = np.asarray(robot["position"], float)
    vel = np.asarray(robot["velocity"], float)
    Rm = quat_mat(robot["quaternion_wxyz"])
    RT = Rm.T
    w = np.asarray(robot["angular_velocity_body"], float)
    n = course.n
    k0, k1 = passed % n, (passed + 1) % n
    f = [RT @ vel / 10, RT @ np.array([0.0, 0.0, -1.0]), w / 10]
    for k in (k0, k1):
        gc, gy = course.gates[k]
        c, s = math.cos(gy), math.sin(gy)
        cw = np.stack([gc + np.array([c * x - s * y, s * x + c * y, z]) - pos for x, y, z in CORNERS])
        f.append((cw @ RT.T).ravel() / 10)
    for k in (k0, k1):
        sh = course.shutters.get(k)
        if sh is None:
            f.append(np.zeros(5))
        else:
            amp, per, pha = float(sh["amplitude"]), float(sh["period"]), float(sh["phase"])
            arg = 2 * math.pi * t / per + pha
            om = 2 * math.pi / per
            f.append(np.array([1.0, amp * math.sin(arg) / 1.5, amp * om * math.cos(arg) / 3,
                               amp * math.sin(arg + om * 0.5) / 1.5, amp * math.sin(arg + om * 1.0) / 1.5]))
    for i in range(2):
        if i < len(course.panels):
            pc, py = course.panels[i]
            f += [RT @ (pc - pos) / 10, RT @ np.array([math.cos(py), math.sin(py), 0.0]), np.ones(1)]
        else:
            f += [np.zeros(3), np.zeros(3), np.zeros(1)]
    yaw = math.atan2(Rm[1, 0], Rm[0, 0])
    dc = pos - np.array([CENTRE[0], CENTRE[1], 0.0])
    cy, sy = math.cos(yaw), math.sin(yaw)
    f.append(np.array([cy * dc[0] + sy * dc[1], -sy * dc[0] + cy * dc[1], 0.0]) / 20)
    f.append(np.array([pos[2] / 8, float(robot["battery_v"]) / 16]))
    f.append(np.asarray(pending, float))
    if other is None:
        f.append(np.zeros(7))
    else:
        op, ov = np.asarray(other[0], float), np.asarray(other[1], float)
        f += [RT @ (op - pos) / 10, RT @ (ov - vel) / 10, np.ones(1)]
    f.append(np.array([passed / (LAPS * n + 1), course.wind / 3]))
    return np.concatenate(f)


class Policy:
    """The actor (numpy float64): normalised observation -> MLP (ELU) -> mean action, clipped to [-1, 1]."""

    def __init__(self, path):
        z = np.load(path)
        self.mu, self.sd = z["mu"], np.sqrt(z["var"] + 1e-8)
        self.layers = [(z[f"W{i}"], z[f"b{i}"]) for i in range(int(z["n_layers"]))]

    def __call__(self, obs):
        x = np.clip((obs - self.mu) / self.sd, -8, 8)
        for i, (W, b) in enumerate(self.layers):
            x = W @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return np.clip(x, -1.0, 1.0)


def command_of(a):
    """The acro command of an action in [-1, 1]^4."""
    return {"type": "acro", "throttle": round(float((a[0] + 1) / 2), 6),
            "rates": [round(float(x * m), 6) for x, m in zip(a[1:], RATE_MAX * (1 - 1e-7))],
            "duration": CMD_DURATION}


class Racer:
    """The practice racer: one acro decision per call (the practice service calls it every 3 control steps)."""

    def __init__(self, spec, seat, seed=0, weights=None):
        self.seat = seat
        self.policy = Policy(Path(weights) if weights else HERE / WEIGHTS)
        self.heat = self.course = self.pending = None

    def act(self, view):
        st = (view or {}).get("state") or {}
        tw = st.get("truth_world")
        robot = st.get("robot") or {}
        if not tw or not robot or "position" not in robot or st.get("flight_over"):
            return None
        if st.get("heat") != self.heat or self.course is None:
            self.heat = st.get("heat")
            self.course = Course(tw)
            self.pending = None
        if self.pending is None:                      # the hover command in force at the start of a heat
            thr = float((st.get("command") or {}).get("throttle", 0.42))
            self.pending = np.array([2 * thr - 1, 0.0, 0.0, 0.0])
        pos = np.asarray(robot["position"], float)        # the nearest flying drone (one in a duel; heat and race:
        flying = [o for o in tw.get("others") or [] if o.get("flying")]   # up to three, the policy sees one)
        other = min(flying, key=lambda o: float(np.linalg.norm(np.asarray(o["position"], float) - pos)), default=None)
        passed = int(st.get("gates_passed") or 0)
        obs = observe(self.course, robot, passed, float(st.get("time_s") or 0.0), self.pending,
                      None if other is None else (other["position"], other["velocity"]))
        a = self.policy(obs)
        self.pending = a
        return command_of(a)

    def review(self, reply):
        return "practice racer", "same policy"
