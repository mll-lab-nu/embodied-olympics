"""The match's L3 opponent (revision 10): a racing policy trained with reinforcement learning (Swift's method: PPO on progress
toward the next gate, thrust and body-rate actions) in a vectorised copy of this world (race.py's physics, open-loop
equal within 3e-11 m over 60 s in float64; docs/screening/drone.md section 13). Private (sport.toml [package]
private_official): the weights `rl/rl_pilot_v1.npz` are an official opponent resource the task lock commits to.

It flies through the player's interface and timing: the low level's acro command (throttle 0-1, body rates within the
flight controller's max rates, 0.05 s), one decision every 3 control steps (opponent_pilot.PEER_EVERY), taking effect the
player's act lead after its plan is done (core 0.5.0: its own computing time is its program latency; trained with 3
steps between the state and the effect, its actual latency is about 1 step)
(opponent_pilot.PeerPilot: its own process, recorded commands, the replay never runs it). Declared asymmetry
(sport.toml D11): it reads the true state of the world instead of a camera: its own drone's state (the telemetry every
player has), the true course (gates, panels, this heat's shutter periods and phases) and the other drone's true
position and velocity. Inference is numpy float64, deterministic (the same inputs give the same command).

Observation (rl/OBS.md in the training notes; the training env's `observe`, equal to 1e-12 on random states):
  velocity in the body frame / 10, gravity direction in the body frame, body rates / 10,
  the next gate's and the gate after's 4 opening corners relative to the drone (body frame) / 10,
  for both gates: (has a shutter, the shutter's lateral offset / 1.5, its lateral speed / 3, its offset 0.5 s and
  1 s ahead / 1.5),
  the two panels: (centre relative / 10, face direction, present) in the body frame,
  the position relative to the hall centre in the heading frame / 20, height / 8, battery voltage / 16,
  its decision in flight (4), the other drone: (relative position / 10, relative velocity / 10, flying) in the body
  frame, crossings / total, the level's mean wind amplitude / 3.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import race as R

HERE = Path(__file__).resolve().parent
CORNERS = np.array([[0, 0.75, 0.75], [0, -0.75, 0.75], [0, -0.75, -0.75], [0, 0.75, -0.75]], float)
CMD_DURATION = 0.05
OBS_DIM = 75


def quat_mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Course:
    """One heat's true course for the policy: gates, panels, shutters (gate index -> period, phase, amplitude)."""

    def __init__(self, seed, level, heat):
        self.level = int(level)
        self.gates = R.course(int(seed), self.level)
        self.panels = R.panels_for(self.gates, int(seed), self.level)
        self.shutters = {s.gate.number - 1: s for s in R.shutters_for(self.gates, int(seed), self.level, int(heat))}
        self.n = len(self.gates)
        self.wind = R.LEVELS[self.level]["wind"]


def observe(course, robot, passed, t, pending, other=None):
    """The policy's observation (OBS_DIM,) from the drone's telemetry `robot` (position, quaternion_wxyz, velocity,
    angular_velocity_body, battery_v), the crossings passed, the heat time t (s), its decision in flight `pending`
    (4, in [-1, 1]) and the other drone (pos, vel) or None."""
    pos = np.asarray(robot["position"], float)
    vel = np.asarray(robot["velocity"], float)
    Rm = quat_mat(robot["quaternion_wxyz"])
    RT = Rm.T
    w = np.asarray(robot["angular_velocity_body"], float)
    n = course.n
    k0, k1 = passed % n, (passed + 1) % n
    f = [RT @ vel / 10, RT @ np.array([0.0, 0.0, -1.0]), w / 10]
    for k in (k0, k1):
        g = course.gates[k]
        c, s = math.cos(g.yaw), math.sin(g.yaw)
        cw = np.stack([g.center + np.array([c * x - s * y, s * x + c * y, z]) - pos for x, y, z in CORNERS])
        f.append((cw @ RT.T).ravel() / 10)
    for k in (k0, k1):
        sh = course.shutters.get(k)
        if sh is None:
            f.append(np.zeros(5))
        else:
            arg = 2 * math.pi * t / sh.period + sh.phase
            om = 2 * math.pi / sh.period
            f.append(np.array([1.0, sh.amplitude * math.sin(arg) / 1.5, sh.amplitude * om * math.cos(arg) / 3,
                               sh.amplitude * math.sin(arg + om * 0.5) / 1.5,
                               sh.amplitude * math.sin(arg + om * 1.0) / 1.5]))
    for i in range(2):
        if i < len(course.panels):
            p = course.panels[i]
            f += [RT @ (p.center - pos) / 10, RT @ np.array([math.cos(p.yaw), math.sin(p.yaw), 0.0]), np.ones(1)]
        else:
            f += [np.zeros(3), np.zeros(3), np.zeros(1)]
    yaw = math.atan2(Rm[1, 0], Rm[0, 0])
    dc = pos - np.array([R.CENTRE[0], R.CENTRE[1], 0.0])
    cy, sy = math.cos(yaw), math.sin(yaw)
    f.append(np.array([cy * dc[0] + sy * dc[1], -sy * dc[0] + cy * dc[1], 0.0]) / 20)
    f.append(np.array([pos[2] / 8, float(robot["battery_v"]) / 16]))
    f.append(np.asarray(pending, float))
    if other is None:
        f.append(np.zeros(7))
    else:
        op, ov = np.asarray(other[0], float), np.asarray(other[1], float)
        f += [RT @ (op - pos) / 10, RT @ (ov - vel) / 10, np.ones(1)]
    f.append(np.array([passed / (3 * n + 1), course.wind / 3]))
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
            "rates": [round(float(x * m), 6) for x, m in zip(a[1:], R.RATE_MAX * (1 - 1e-7))],
            "duration": CMD_DURATION}


class RLBrain:
    """The RL pilot (L3) where it plans (opponent_pilot.PeerPilot's own process): one decision per job, from the job's state
    (its observation fields, time and crossings) and the privileged world facts the platform adds (`truth`: the other
    drone's true position and velocity)."""

    def __init__(self, init):
        lv = init["peer"]
        self.policy = Policy(HERE / lv["weights"])
        self.seed, self.course_level = int(init["seed"]), int(lv["course_level"])
        self.heat, self.course, self.pending = None, None, None

    def decide(self, job):
        st = job["state"]
        if st.get("heat") != self.heat:
            self.heat = st.get("heat")
            self.course = Course(self.seed, self.course_level, int(self.heat))
            self.pending = None
        robot = st.get("robot") or {}
        if not robot or st.get("flight_over"):
            return None
        if self.pending is None:                      # the hover command in force at the start of a heat
            self.pending = np.array([2 * float((st.get("command") or {}).get("throttle", 0.42)) - 1, 0.0, 0.0, 0.0])
        other = (job.get("truth") or {}).get("other")
        obs = observe(self.course, robot, int(st["gates_passed"]), float(st["time_s"]), self.pending,
                      None if other is None else (other["position"], other["velocity"]))
        a = self.policy(obs)
        self.pending = a
        return command_of(a)
