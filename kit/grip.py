"""kit.grip: holding an implement in a hand and letting it go.

The hold is a weld equality between the hand and the implement, switched off at the release (MjData.eq_active): the
implement leaves with the velocity the hand gave it. No finger contact is simulated (finger slip at 25-30 m/s is
hard to make accurate in MuJoCo and its randomness has nothing to do with the sport); the spin the fingers give a
discus is set at the release.
"""
from __future__ import annotations

import mujoco
import numpy as np


def weld_xml(name: str, hand: str, implement: str, pos, quat=(1, 0, 0, 0)) -> str:
    """The hold: the implement's frame at `pos`, `quat` in the hand's frame."""
    rel = " ".join(f"{float(x):.6g}" for x in (*pos, *quat))
    return f'<weld name="{name}" body1="{hand}" body2="{implement}" relpose="{rel}" solref="0.002 1"/>'


def place(model, data, eq: int) -> None:
    """Put the implement exactly where the hold says (after the robot's qpos is set): its free joint qpos from the
    hand's pose, zero velocity."""
    mujoco.mj_kinematics(model, data)
    hand, body = model.eq_obj1id[eq], model.eq_obj2id[eq]
    rel = model.eq_data[eq]
    pos, quat = rel[3:6], rel[6:10]
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, data.xquat[hand], quat)
    adr = model.jnt_qposadr[model.body_jntadr[body]]
    data.qpos[adr:adr + 3] = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ pos
    data.qpos[adr + 3:adr + 7] = q
    dof = model.jnt_dofadr[model.body_jntadr[body]]
    data.qvel[dof:dof + 6] = 0.0
    data.eq_active[eq] = 1


def release(model, data, eq: int, spin: float | None = None, spin_axis: int = 2) -> None:
    """Let go: the weld switches off and the implement keeps the hand's velocity. With `spin` (rad/s) it leaves
    spinning about its body axis `spin_axis` only (a discus rolled off the fingers: the spin holds its attitude);
    without, it keeps the hand's angular velocity too (a javelin)."""
    data.eq_active[eq] = 0
    if spin is not None:
        body = model.eq_obj2id[eq]
        dof = model.jnt_dofadr[model.body_jntadr[body]]
        data.qvel[dof + 3:dof + 6] = 0.0
        data.qvel[dof + 3 + spin_axis] = spin                  # a free joint's angular velocity is in the body frame
