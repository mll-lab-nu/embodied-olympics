"""The platform's G1 walking policy at the joint layer (G1ENG 10-31): runs the trained policy (rl/g1_walk.npz, trained
on the official GPU twin by diag/train_walk.py) with numpy only, from a joint-layer seat's state. It is the
platform's skill code (sport.toml [package] skill_code): the Engineer reference program and the practice player may
use it; an Engineer seat never holds it (Chi 10-30, "nothing given").

    w = Walker()                                  # rl/g1_walk.npz next to this file (or a path)
    w.reset()                                     # at every placement
    row15 = w.step(state["robot"], cmd=(vx, vy, wz))   # every 2 control steps: the legs + waist targets (15)
    plan = w.plan(row15)                          # {"type": "plan", "groups": ["legs", "waist"], "q": [row15]}

cmd: forward, left (the pelvis's heading frame, m/s) and the yaw rate (rad/s). The gains are the joint layer's
defaults (Unitree's deployment PD on the legs, the body's servo gains on the waist): the plan sends none.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "rl", "g1_walk.npz")
N_J = 29


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


class Policy:
    """The actor (observation normaliser + MLP, ELU) as numpy arrays."""

    def __init__(self, path: str = DEFAULT):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.mean = z["norm_mean"].astype(np.float64)
        self.std = z["norm_std"].astype(np.float64)
        self.eps = float(z["norm_eps"])
        self.layers = []
        i = 0
        while f"W{i}" in z:
            self.layers.append((z[f"W{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)))
            i += 1
        self.n_act = int(self.meta["n_act"])

    def forward(self, obs: np.ndarray) -> np.ndarray:
        x = (np.asarray(obs, np.float64) - self.mean) / (self.std + self.eps)
        for i, (W, b) in enumerate(self.layers):
            x = W @ x + b
            if i + 1 < len(self.layers):
                x = _elu(x)
        return x[:self.n_act]


def quat_inv_rotate(q, v):
    """v (world) in the frame of the rotation q (w, x, y, z)."""
    w, x, y, z = q
    u = np.array([x, y, z])
    t = 2.0 * np.cross(u, v)
    return v - w * t + np.cross(u, t)


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Walker:
    """The policy's loop state: the gait clock, the last action. One step per 2 control steps (20 ms)."""

    def __init__(self, path: str = DEFAULT):
        self.pol = Policy(path)
        m = self.pol.meta
        self.rest = np.asarray(m["rest_q"], float)
        self.scale = float(m["action_scale"])
        self.period = float(m["period_s"])
        self.cmd_scale = np.asarray(m["cmd_scale"], float)
        self.dt = 0.01 * int(m["decimation"])
        self.v2 = m.get("schema") == "g1walk/2"          # the faster walker: speed-dependent clock, torso lean
        self.period_min = float(m.get("period_min_s", self.period))
        self.lean_max = float(m.get("lean_max", 0.0))
        self.reset()

    def reset(self, phase: float = 0.0):
        self.phase = float(phase)
        self.action = np.zeros(self.pol.n_act)
        self.row = self.rest[:self.pol.n_act].copy()

    def period_of(self, cmd) -> float:
        if not self.v2:
            return self.period
        sp = min(1.0, math.hypot(float(cmd[0]), float(cmd[1])) / 2.0)
        return self.period - (self.period - self.period_min) * sp

    def obs(self, robot: dict, cmd, lean: float = 0.0) -> np.ndarray:
        """The policy's observation from a joint-layer seat's state.robot (joints, joint_speeds, vx, vy and
        joint_layer: imu quat / gyro / gravity, targets)."""
        jl = robot.get("joint_layer") or {}
        imu = jl.get("imu") or {}
        q = np.asarray(imu.get("quat") or [1.0, 0.0, 0.0, 0.0], float)
        gyro = np.asarray(imu.get("gyro") or [0.0, 0.0, 0.0], float)
        grav = np.asarray(imu.get("gravity") or quat_inv_rotate(q, np.array([0.0, 0.0, -1.0])), float)
        yaw = yaw_of(q)
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy = float(robot.get("vx", 0.0)), float(robot.get("vy", 0.0))
        v = np.array([c * vx + s * vy, -s * vx + c * vy])
        jp = np.asarray(robot["joints"], float) - self.rest
        jv = np.asarray(robot["joint_speeds"], float)
        tg = np.asarray(jl.get("targets") or robot.get("joints"), float)
        arm_t = tg[15:29] - self.rest[15:29]
        ph = 2 * math.pi * self.phase
        o = [gyro * 0.25, grav, v, np.asarray(cmd, float) * self.cmd_scale, jp, jv * 0.05, arm_t, self.action,
             [math.sin(ph), math.cos(ph)]]
        if self.v2:
            o.append([2.0 * min(max(float(lean), 0.0), self.lean_max)])
        return np.concatenate(o)

    def step(self, robot: dict, cmd=(0.0, 0.0, 0.0), lean: float = 0.0) -> np.ndarray:
        """One policy step: the legs + waist targets (15) to hold for the next 2 control steps. lean: the torso's lean
        back (rad, the faster walker only: its waist pitch to -lean, so the head cameras look up)."""
        o = self.obs(robot, cmd, lean)
        a = np.clip(self.pol.forward(o), -10.0, 10.0)
        self.action = a
        self.phase = (self.phase + self.dt / self.period_of(cmd)) % 1.0
        self.row = self.rest[:self.pol.n_act] + self.scale * a
        return self.row

    @staticmethod
    def plan(row15) -> dict:
        return {"type": "plan", "groups": ["legs", "waist"], "q": [[round(float(x), 5) for x in row15]]}
