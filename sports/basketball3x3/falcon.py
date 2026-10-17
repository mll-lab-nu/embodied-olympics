"""The low level's walking and balance tool in the simulator: FALCON's released Unitree G1 policy
(seat/lib/falcon_policy.py, the same file the low-level seat has in its toolkit) as the owner "walk" of the legs and
the waist in the library's joint-group arbiter (bodies/control/arbiter.py), on the library's G1 (bodies/unitree_g1).

FalconArbiter changes one thing of the library's Arbiter: what drives the legs (and, while FALCON has it, the waist)
when their owner is "walk": FALCON's lower-body actor every 20 ms at FALCON's PD gains, instead of Unitree's walking
policy. Everything else is the library's: the agent's plans and their checks (joint ranges, speed limits, gain caps,
one plan per 20 ms), holds, the handover to the walking tool (blend to the stance, re-initialise, confirm stable), the
owner log and every motor torque through the library's output stage (bodies/servo.py Actuators: Unitree's motor
torque-speed curves and the URDF effort). FALCON reads only the robot's own body and the agent's commands.

Additions over the library's walking interface: walk(d, cmd, waist=None) takes a waist command (yaw, roll, pitch;
FALCON tracks the yaw while standing); the walking command is clipped to the intersection of the G1's real joystick
range (body.toml [limits.walk]) and FALCON's training range; release(d, "waist") gives the waist back to FALCON;
limp(d) (a fallen robot: every joint at zero stiffness, light damping); hold_arms(d, q) (the arms' hold target, for
the check ball's carry pose).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "seat" / "lib"))
import falcon_policy as FP  # noqa: E402

from bodies.control.arbiter import Arbiter  # noqa: E402

LIMP_KD = 2.0  # a fallen robot's joints: no stiffness, this damping (N m s / rad)
_POLICY: dict = {}


def policy() -> FP.Policy:
    if "p" not in _POLICY:
        _POLICY["p"] = FP.Policy()
    return _POLICY["p"]


class FalconArbiter(Arbiter):
    def __init__(self, rig):
        self.walker = FP.Walker(policy())
        self.waist_cmd = np.zeros(3)
        super().__init__(rig)
        self.walk_kp, self.walk_kd = FP.KP[:12].copy(), FP.KD[:12].copy()
        W = self.GROUPS["waist"]
        self.waist_kp, self.waist_kd = FP.KP[W].copy(), FP.KD[W].copy()

    def reset_state(self):
        super().reset_state()
        self.owner["waist"] = "walk"
        self.walker.reset()
        self.waist_cmd = np.zeros(3)
        self.limp_on = False

    def memory(self) -> np.ndarray:
        """FALCON's memory and the commands in force: for the state hash."""
        return np.concatenate(
            [
                self.walker.memory(),
                self.waist_cmd,
                self.cmd,
                self.cmd_req,
                self.q_b,
                self.kp,
                self.kd,
                self.ff,
                [self.step_i, self.k_walk, float(self.limp_on)],
            ]
        )

    # ------------------------------------------------------------------ requests
    def walk(self, d, cmd, waist=None):
        c = np.asarray(cmd, float).reshape(3)
        if not np.all(np.isfinite(c)):
            return "the walking command must be 3 finite numbers"
        if waist is not None:
            w = np.asarray(waist, float).reshape(3)
            if not np.all(np.isfinite(w)):
                return "the waist command must be 3 finite numbers"
            self.waist_cmd = np.clip(w, -FP.WAIST_MAX, FP.WAIST_MAX)
        self.cmd_req = FP.clip_command(c, self.cmd_max)
        if self.owner["legs"] in ("plan", "hold"):
            self._start_handover(d, "walk requested")
        if self.owner["waist"] in ("hold", "plan"):
            self.plans.pop("waist", None)
            self._set_owner("waist", "walk", "walk requested")
        return None

    def release(self, d, group):
        r = super().release(d, group)
        if r is None and group == "waist":
            self._set_owner("waist", "walk", "released to the walking tool")
        return r

    def limp(self, d):
        """A fallen robot: every group planned at its current position with zero stiffness and light damping."""
        q = d.qpos[self.qadr].copy()
        for g, ix in self.GROUPS.items():
            self.plans[g] = dict(
                Q=q[ix][None, :], QD=None, TAU=None, i=0, kp=np.zeros(len(ix)), kd=np.full(len(ix), LIMP_KD)
            )
            self.q_b[ix] = q[ix]
            self._set_owner(g, "plan", "fallen")
        self.ho = self.settle = self.kicker = None
        self.limp_on = True

    def hold_arms(self, d, q):
        """The arms held (owner hold, the body's servo gains with gravity compensation) at q (14 values)."""
        ix = self.GROUPS["arms"]
        self.plans.pop("arms", None)
        self.q_a[ix] = self.q_b[ix] = np.asarray(q, float)
        self.kp[ix], self.kd[ix] = self.servo_kp[ix], self.servo_kd[ix]
        self.bias_mask[ix] = True
        self.ff[ix] = 0.0
        self._set_owner("arms", "hold", "placed")

    # ------------------------------------------------------------------ FALCON as the walking policy
    def _walk_targets(self, d):
        L, W = self.GROUPS["legs"], self.GROUPS["waist"]
        if self.k_walk == 0:  # a fresh start: reset, or FALCON taking the legs back after a handover
            self.walker.reset()
        if self.settle is not None:
            self._settle_check(d)
        req = np.zeros(3) if self.settle is not None else self.cmd_req
        self.cmd = self.cmd + np.clip(req - self.cmd, -self.cmd_step, self.cmd_step)
        if self.k_walk % 2 == 0:
            rig = self.rig
            v = rig.fvadr
            t = self.walker.step(
                self.cmd,
                self.waist_cmd,
                d.qpos[self.qadr],
                d.qvel[self.vadr],
                d.qvel[v + 3 : v + 6],
                d.xmat[rig.base_body].reshape(3, 3),
                self.q_b[self.GROUPS["arms"]],
            )
            self.q_b[L] = t[:12]
            if self.owner["waist"] == "walk":
                self.q_b[W] = t[12:15]
        self.q_a[L] = self.q_b[L]
        self.qd_des[L] = 0.0
        if self.owner["waist"] == "walk":
            self.q_a[W] = self.q_b[W]
            self.qd_des[W] = 0.0
            self.kp[W], self.kd[W], self.ff[W] = self.waist_kp, self.waist_kd, 0.0
            self.bias_mask[W] = False
        self.k_walk += 1
