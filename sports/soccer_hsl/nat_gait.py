"""The scripted teams' gait (soccer-rc-9, L3GAIT 10-30, Chi): the walking skill of the official levels L1-L4 and, since
soccer-rc-14 (PRACTICEMAX 11-02), of the strong practice player's team in the practice service's world (the world
imports it only for those teams: soccer.World.use_nat_gait). A platform skill of the practice world (sport.toml
[package] shared_physics, learned, skill_code), never in an Engineer seat's files (weights isolation). The Athlete
track's skill layer (skills.py) is unchanged.
"""
from __future__ import annotations

import math
import os

import numpy as np

from skills import CMD_ACC, CTRL_DT, gravity_body

HERE = os.path.dirname(os.path.abspath(__file__))
# # soccer-rc-9 (L3GAIT 10-30, Chi): the scripted levels L1-L3 walk on a more natural gait than the
# platform's learned loco (v1: short fast steps, 46 mm foot slip per step, 5.3 deg trunk roll; review docs gaitnat,
# l3gait). The gait is the GAITNAT P2M0 controller (rl/scripted/<body>/loco_nat.npz, its "source" field): a velocity
# policy over all 23 joints, trained with PPO in the match's execution chain. Observation (its trainer's): 0.25 w_b,
# g_b, the trunk's linear velocity in the trunk frame, (vx, vy, 0.5 wz), q - rest, 0.05 qd, the last action, the clock
# (sin, cos of a 0.72 s period; zero, the clock held, when |cmd| <= 0.08); target = rest + scale * clip(a, -4, 4) (head
# scale 0). Its command range (trained): vx -0.2..1.0 m/s, vy -0.5..0.5 m/s, wz -1..1 rad/s; the command is rate
# limited like Loco's (CMD_ACC). The ball skills stay on the robot's own Loco (they are residuals over it):
# NatSwitch runs both every control step and hands the joints to Loco for a kick, and for the first seconds after a
# get-up (the nat gait does not take a robot over from the get-up's end pose: 85 of 97 falls of a pilot match).


class NatGait:
    name = "loco"

    def __init__(self, path, joint_names, lo, hi):
        z = np.load(path, allow_pickle=False)
        if [str(j) for j in z["joints"]] != list(joint_names):
            raise ValueError(f"{path}: joint order differs from the body entry")
        self.path = path
        n = sum(1 for k in z.files if k.startswith("w") and k[1:].isdigit())
        self.W = [np.asarray(z[f"w{i}"], np.float64) for i in range(n)]
        self.b = [np.asarray(z[f"b{i}"], np.float64) for i in range(n)]
        self.mu = np.asarray(z["mu"], np.float64)
        self.sd = np.sqrt(np.asarray(z["var"], np.float64)) + 1e-5
        self.scale = np.asarray(z["scale"], np.float64)
        self.default = np.asarray(z["rest"], np.float64)
        self.period = float(z["period"])
        self.cmd_lo, self.cmd_hi = np.asarray(z["cmd_lo"], float), np.asarray(z["cmd_hi"], float)
        self.lo, self.hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        self.n = len(joint_names)
        self.vel = np.zeros(3)                  # the trunk's linear velocity (world frame): set before each step
        self.reset()

    def reset(self):
        self.act = np.zeros(self.n)
        self.phase = 0.0
        self.cmd = np.zeros(3)

    def _net(self, o):
        x = np.clip((o - self.mu) / self.sd, -5, 5)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x

    def action(self, quat, w_b, q, qd, want):
        want = np.clip(np.asarray(want, float), self.cmd_lo, self.cmd_hi)
        st = CMD_ACC * CTRL_DT
        self.cmd = np.minimum(np.maximum(want, self.cmd - st), self.cmd + st)
        w_, x_, y_, z_ = (float(v) for v in quat)
        R = np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)],
                      [2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)],
                      [2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)]])
        mv = 1.0 if np.linalg.norm(self.cmd) > 0.08 else 0.0
        ph = np.array([math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)]) * mv
        o = np.concatenate([0.25 * np.asarray(w_b, float), gravity_body(quat), R.T @ np.asarray(self.vel, float),
                            self.cmd * np.array([1.0, 1.0, 0.5]), np.asarray(q, float) - self.default,
                            0.05 * np.asarray(qd, float), self.act, ph])
        a = np.clip(self._net(o), -4.0, 4.0)
        self.act = a
        if mv:
            self.phase = (self.phase + CTRL_DT / self.period) % 1.0
        return a

    def _targets(self, a):
        return np.clip(self.default + self.scale * a, self.lo, self.hi)

    def step(self, quat, w_b, q, qd, want):
        return self._targets(self.action(quat, w_b, q, qd, want))


class NatSwitch:
    """A scripted robot's walking skill: NatGait walks; the robot's own Loco (v1, which its ball skills were
    trained over) runs every step on the same state (its last action and clock stay warm) and takes the joints while
    .use_v1 (set by the world: a kick, the first NAT_GETUP_V1_S after a get-up)."""
    name = "loco"
    is_nat = True

    def __init__(self, nat, v1, head="own"):
        self.nat, self.v1 = nat, v1
        self.path = v1.path
        self.head = head                        # "own": the nat gait's head (its rest); "camera": the world's hold
        self.use_v1 = False
        self.hold_k = 0                         # control steps left on v1 after a get-up
        self.vel = np.zeros(3)

    @property
    def cmd(self):
        return self.v1.cmd if self.use_v1 else self.nat.cmd

    def reset(self):
        self.nat.reset()
        self.v1.reset()
        self.use_v1 = False
        self.hold_k = 0

    def shadow(self, quat, w_b, q, qd):
        """the nat gait's step while a ball skill drives the joints (through v1): its state stays warm"""
        self.nat.vel = self.vel
        self.nat.action(quat, w_b, q, qd, np.zeros(3))

    def step(self, quat, w_b, q, qd, want):
        self.nat.vel = self.vel
        tn = self.nat._targets(self.nat.action(quat, w_b, q, qd, want))
        tv = self.v1._targets(self.v1.action(quat, w_b, q, qd, want))
        return tv if self.use_v1 else tn


def nat_path(body, variant=None):
    """rl/scripted/<body>/loco_nat.npz, or a practice-world variant loco_nat_<variant>.npz (PPTRAIN-HSL2: a practice
    player's own trained gait; never used by the official levels)"""
    return os.path.join(HERE, "rl", "scripted", body, f"loco_nat_{variant}.npz" if variant else "loco_nat.npz")
