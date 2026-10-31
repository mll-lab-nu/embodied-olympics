"""Unitree's walking policy for the G1 (the robot library's default walker, rig(..., walker="unitree")): its observation,
its LSTM memory and its leg targets, from body.toml [walk] and policy/motion.npz. A walker module of its own, as
falcon.py and agile.py: body.py (the body: model, limits, actuation, rig) imports it by name only when a rig walks
with it, so a seat that is given no walking policy holds none of its code (sport.toml [package] skill_code)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class WalkPolicy:
    """Unitree's walking policy (body.toml [walk]) for one robot: the observation, the LSTM memory, the leg targets. The
    network (LSTM 47 -> 64, Linear 64 -> 32, ELU, Linear 32 -> 12) runs in numpy (float64) from policy/motion.npz
    (tools/export_policy.py: the weights of Unitree's motion.pt, unchanged)."""

    def __init__(self, decl):
        W = decl["walk"]
        z = np.load(HERE / W["weights"])
        self.w_ih, self.w_hh = z["w_ih"].astype(float), z["w_hh"].astype(float)
        self.b = z["b_ih"].astype(float) + z["b_hh"].astype(float)
        self.w0, self.b0 = z["w0"].astype(float), z["b0"].astype(float)
        self.w2, self.b2 = z["w2"].astype(float), z["b2"].astype(float)
        self.nh = self.w_hh.shape[1]
        self.default = np.array(W["default_angles"], float)
        self.scale = float(W["action_scale"])
        S = W["obs_scales"]
        self.s_ang, self.s_pos, self.s_vel = S["ang_vel"], S["dof_pos"], S["dof_vel"]
        self.s_cmd = np.array(S["cmd"], float)
        self.period = float(W["gait_period_s"])
        self.reset()

    def reset(self):
        self.h = np.zeros(self.nh)
        self.c = np.zeros(self.nh)
        self.action = np.zeros(12)
        self.targets = self.default.copy()

    def net(self, x):
        g = self.w_ih @ x + self.w_hh @ self.h + self.b
        n = self.nh
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        i, f, gg, o = sig(g[0:n]), sig(g[n:2 * n]), np.tanh(g[2 * n:3 * n]), sig(g[3 * n:4 * n])
        self.c = f * self.c + i * gg
        self.h = o * np.tanh(self.c)
        y = self.w0 @ self.h + self.b0
        y = np.where(y > 0, y, np.expm1(np.minimum(y, 0.0)))          # ELU
        return self.w2 @ y + self.b2

    def step(self, quat, omega, q, qd, cmd, t):
        w, x, y, z = quat
        g = np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])
        ph = (t % self.period) / self.period
        obs = np.concatenate([omega * self.s_ang, g, np.asarray(cmd) * self.s_cmd, (q - self.default) * self.s_pos,
                              qd * self.s_vel, self.action, [math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)]])
        self.action = self.net(obs)
        self.targets = self.action * self.scale + self.default
        return self.targets

    def state(self):
        """The policy's memory (LSTM state, last action): for hashing and copying."""
        return np.concatenate([self.h, self.c, self.action])
