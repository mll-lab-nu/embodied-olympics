"""skill_walk: the platform's learned walking skill (the Athlete track's loco skill, skills.py + rl/skills/<body>/
loco.npz) at the joint level: a velocity command turned into the robot's joint targets from the robot's own
joint-level state (no ball, no field, no opponent). The platform's own (sport.toml [package] private_official): the
Engineer oracle (builtin_players.JointReference, [modes.low] oracle_files) and the tests use it; since soccer-rc-9a it
is not an Engineer tool and no seat holds it or its weights (up to soccer-rc-9 it was the toolkit's seat/lib/
skill_walk.py).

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

HERE = os.path.dirname(os.path.abspath(__file__))     # the sport's checkout, or the oracle's solution/: skills.py and
if HERE not in sys.path:                              # rl/skills/<body>/ next to this file
    sys.path.insert(0, HERE)
import skills as SKL  # noqa: E402  (skills.py: the platform's skill runtime)

HEAD = (0.0, 0.30)                  # the Athlete track holds the head here (the camera 25 degrees below the horizon)


def _w_body(state):
    return np.asarray(state["gyro"], float)          # the imu's gyro = the trunk's angular velocity, trunk frame


def _range(ranges, n):
    r = np.asarray(ranges, float).reshape(n, 2)
    return r[:, 0], r[:, 1]


class SkillWalk:
    """obs_head: the head angles the walking policy reads instead of the real ones (soccer-rc-11: the head angles it was
    trained with, (0, 0.64) on the T1, whatever the head does; None: the real angles); step(state, v, head=...) sets
    the head joints' targets (default: HEAD)."""

    def __init__(self, body: str = "booster_t1_23dof", ranges=None, head=HEAD, obs_head=None):
        z = np.load(SKL.skill_path(body, "loco"), allow_pickle=False)
        self.joints = [str(j) for j in z["joints"]]
        n = len(self.joints)
        lo, hi = _range(ranges, n) if ranges is not None else (np.full(n, -np.inf), np.full(n, np.inf))
        self.loco = SKL.Loco(SKL.skill_path(body, "loco"), self.joints, lo, hi)
        self.lo_cmd, self.hi_cmd = np.asarray(z["cmd_lo"], float), np.asarray(z["cmd_hi"], float)
        self.head = [i for i, j in enumerate(self.joints) if "head" in j]
        self.head_q = head
        self.obs_head = obs_head

    def reset(self):
        self.loco.reset()

    def physical(self, v):
        """the walk command in [-1, 1] -> m/s, m/s, rad/s (the match's scaling, game spec robot.walk)"""
        v = np.clip(np.asarray(v, float), -1.0, 1.0)
        return np.where(v >= 0.0, v * self.hi_cmd, -v * self.lo_cmd)

    def step(self, state, v, head=None):
        q = np.asarray(state["joint_pos"], float)
        qd = np.asarray(state["joint_vel"], float)
        if self.obs_head is not None and self.head:
            q, qd = q.copy(), qd.copy()
            q[self.head], qd[self.head] = self.obs_head[:len(self.head)], 0.0
        t = self.loco.step(state["trunk_quat"], _w_body(state), q, qd, self.physical(v))
        hq = head if head is not None else self.head_q
        if self.head and hq is not None:
            t[self.head] = hq[:len(self.head)]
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
