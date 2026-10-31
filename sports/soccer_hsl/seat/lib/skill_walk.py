"""skill_walk: the platform's learned walking skill (the Athlete track's loco skill, skills.py + rl/skills/<body>/
loco.npz) as an optional Engineer tool: your program turns a velocity command into the robot's joint targets with it,
from the robot's own joint-level state (no ball, no field, no opponent). Use it, wrap it, change it or replace it.

    from skill_walk import SkillWalk
    w = SkillWalk("booster_t1_23dof", ranges)      # ranges: game spec robot.joint_level.range_rad
    row = w.step(state, [vx, vy, wz])              # the walk command in [-1, 1] (game spec robot.walk scale)
    w.reset()                                      # after every placement by the referee

Also SkillGetup (rl/skills/<body>/getup.npz, when the platform has one): the learned get-up, row = g.step(state).
Deterministic: float64 NumPy, no randomness, no threads.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.abspath(os.path.join(HERE, "..", ".."))):   # the seat (/opt/robot/lib); the sport's checkout
    if os.path.isfile(os.path.join(_p, "skills.py")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
        break
import skills as SKL  # noqa: E402  (/opt/robot/lib/skills.py: the platform's skill runtime)

HEAD = (0.0, 0.30)                  # the Athlete track holds the head here (the camera 25 degrees below the horizon)


def _w_body(state):
    return np.asarray(state["gyro"], float)          # the imu's gyro = the trunk's angular velocity, trunk frame


def _range(ranges, n):
    r = np.asarray(ranges, float).reshape(n, 2)
    return r[:, 0], r[:, 1]


class SkillWalk:
    def __init__(self, body: str = "booster_t1_23dof", ranges=None, head=HEAD):
        z = np.load(SKL.skill_path(body, "loco"), allow_pickle=False)
        self.joints = [str(j) for j in z["joints"]]
        n = len(self.joints)
        lo, hi = _range(ranges, n) if ranges is not None else (np.full(n, -np.inf), np.full(n, np.inf))
        self.loco = SKL.Loco(SKL.skill_path(body, "loco"), self.joints, lo, hi)
        self.lo_cmd, self.hi_cmd = np.asarray(z["cmd_lo"], float), np.asarray(z["cmd_hi"], float)
        self.head = [i for i, j in enumerate(self.joints) if "head" in j]
        self.head_q = head

    def reset(self):
        self.loco.reset()

    def physical(self, v):
        """the walk command in [-1, 1] -> m/s, m/s, rad/s (the match's scaling, game spec robot.walk)"""
        v = np.clip(np.asarray(v, float), -1.0, 1.0)
        return np.where(v >= 0.0, v * self.hi_cmd, -v * self.lo_cmd)

    def step(self, state, v):
        q = np.asarray(state["joint_pos"], float)
        t = self.loco.step(state["trunk_quat"], _w_body(state), q, np.asarray(state["joint_vel"], float),
                           self.physical(v))
        if self.head and self.head_q is not None:
            t[self.head] = self.head_q[:len(self.head)]
        return [float(x) for x in t]


class SkillGetup:
    def __init__(self, body: str = "booster_t1_23dof", ranges=None):
        z = np.load(SKL.skill_path(body, "getup"), allow_pickle=False)
        self.joints = [str(j) for j in z["joints"]]
        n = len(self.joints)
        lo, hi = _range(ranges, n) if ranges is not None else (np.full(n, -np.inf), np.full(n, np.inf))
        self.getup = SKL.Getup(SKL.skill_path(body, "getup"), self.joints, lo, hi)

    def reset(self):
        self.getup.reset()

    def step(self, state):
        return [float(x) for x in self.getup.step(state["trunk_quat"], _w_body(state),
                                                  np.asarray(state["joint_pos"], float),
                                                  np.asarray(state["joint_vel"], float))]
