"""FALCON's released Unitree G1 (29 DOF) policy in numpy: the low level's walking and balance tool (the same file runs
in the simulator, sports/basketball3x3/falcon.py, and is in the low-level seat's toolkit as
/opt/ro/lib/falcon_policy.py with its weights /opt/ro/lib/falcon_g1_29dof.npz). Standard library + numpy only.

FALCON: Learning Force-Adaptive Humanoid Loco-Manipulation (Zhang et al., arXiv 2505.06776, L4DC 2026); code and
checkpoints github.com/LeCAR-Lab/FALCON (MIT, (c) 2025 Yuanhang Zhang), file sim2real/models/falcon/g1_29dof.onnx at
commit a967a6d, exported unchanged (float32 weights) to falcon_g1_29dof.npz. Not retrained.

Two actors on one shared observation, each an MLP 575 -> 512 -> 256 -> 128 (ELU): the lower-body actor (15 outputs: 12
leg joints, 3 waist joints) tracks a velocity command, a stand / walk flag, a base height and waist angles; the
upper-body actor (14 outputs: both arms) tracks reference arm angles. Trained in IsaacGym with 3D forces on the hands.
Here only the lower-body actor runs (legs and waist): the arms track their own targets (the player's plans, the
holds) with no residual, so the observation's last upper-body action is 0 and ref_upper_dof_pos is the arms' targets.
(Feeding the upper actor's unapplied outputs back instead made the standing robot shuffle away by up to 2.5 m in 5 s
whenever its arms were away from the rest pose; with 0 it stays within 0.07 m.)

One observation frame (115 values; the terms sorted by name, as FALCON's HumanoidVerse sorts them; scales in brackets):
    actions (29: the last raw output of both actors; here the upper 14 are 0), base_ang_vel (3: the pelvis angular velocity in the pelvis
    frame [x0.25]), command_ang_vel (1: wz), command_base_height (1: [x2]), command_lin_vel (2: vx, vy),
    command_stand (1: 0 stand still, 1 walk), command_waist_dofs (3: waist yaw, roll, pitch), dof_pos (29: q -
    DEFAULT), dof_vel (29: [x0.05]), projected_gravity (3: gravity in the pelvis frame), ref_upper_dof_pos (14)
The actor input is the last HISTORY = 5 frames, oldest first (575). Joint order (FALCON's = the library G1's): left
leg (hip pitch, roll, yaw, knee, ankle pitch, roll), right leg, waist (yaw, roll, pitch), left arm (shoulder pitch,
roll, yaw, elbow, wrist roll, pitch, yaw), right arm. Lower-body targets: DEFAULT + 0.25 a, at FALCON's PD gains KP / KD.

Inference is float32 numpy einsum (no BLAS: one thread, bit-exact whatever the thread settings).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "falcon_g1_29dof.npz"

KP = np.array((100, 100, 100, 200, 20, 20) * 2 + (300,) * 3 + (90, 60, 20, 60, 4, 4, 4) * 2, float)
KD = np.array((2.5, 2.5, 2.5, 5, 0.2, 0.1) * 2 + (5,) * 3 + (2, 1, 0.4, 1, 0.2, 0.2, 0.2) * 2, float)
DEFAULT = np.array((-0.1, 0, 0, 0.3, -0.2, 0) * 2 + (0,) * 3 + (0,) * 14, float)
ACTION_SCALE = 0.25
HISTORY = 5
FRAME = 29 + 3 + 1 + 1 + 2 + 1 + 3 + 29 + 29 + 3 + 14  # 115
OBS_DIM = HISTORY * FRAME  # 575
BASE_HEIGHT = 0.75  # FALCON's DESIRED_BASE_HEIGHT
DEADBAND = 0.05  # walk while any command axis is at least this
HEADING_K = 3.0  # heading hold: wz = HEADING_K x heading error (clipped to +-1) while walking straight (0.5, FALCON's
# own training gain, lets the library G1 drift 20 deg in 4 s at 0.5 m/s; 3.0 holds it within 2 deg)
TRAINED = np.array([[-0.8, 1.0], [-0.5, 0.5], [-1.0, 1.0]])  # FALCON's command ranges (vx, vy, wz)
WAIST_MAX = np.array([1.0, 0.0, 0.0])  # waist command (yaw, roll, pitch) while standing: yaw +-1 rad (trained)
LO, UP = np.arange(15), np.arange(15, 29)


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Policy:
    """FALCON's two actors: obs (n, 575) float32 -> raw actions (n, 29) = [lower 15, upper 14]."""

    def __init__(self, path=WEIGHTS):
        z = np.load(path)
        self.W = {t: [z[f"{t}_w{k}"].astype(np.float32) for k in range(4)] for t in ("lo", "up")}
        self.b = {t: [z[f"{t}_b{k}"].astype(np.float32) for k in range(4)] for t in ("lo", "up")}
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def _mlp(self, h, t):
        for k in range(4):
            h = np.einsum("ni,io->no", h, self.W[t][k]) + self.b[t][k]
            if k < 3:
                h = elu(h)
        return h

    def __call__(self, obs):
        obs = np.asarray(obs, np.float32).reshape(-1, OBS_DIM)
        return np.clip(np.concatenate([self._mlp(obs, "lo"), self._mlp(obs, "up")], 1), -100.0, 100.0)

    def lower(self, obs):
        """The lower-body actor alone: obs (n, 575) -> raw actions (n, 15)."""
        return np.clip(self._mlp(np.asarray(obs, np.float32).reshape(-1, OBS_DIM), "lo"), -100.0, 100.0)


class Walker:
    """One robot's FALCON state: the observation history, the last action, the heading hold. step() is called every
    20 ms with the robot's own sensors and commands and returns the 15 lower-body targets (legs, waist)."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.hist = np.zeros((HISTORY, FRAME), np.float32)
        self.last = np.zeros(29, np.float32)
        self.fresh = True  # the history is filled with the first frame (FALCON's script starts from zeros)
        self.heading = 0.0
        self.hold = False
        self.walking = False

    def frame(self, cmd, waist, q, qd, omega, R, arms_ref):
        """One observation frame. cmd: (vx, vy, wz) body frame; waist: (yaw, roll, pitch) command; q, qd: the 29
        joints; omega: the pelvis angular velocity in the pelvis frame; R: the pelvis rotation matrix (world from
        pelvis); arms_ref: the 14 arm targets."""
        c = np.array(cmd, float)
        walk = bool((np.abs(c) >= DEADBAND).any())
        if not walk:
            c[:] = 0.0
        yaw = math.atan2(R[1, 0], R[0, 0])
        turning = abs(c[2]) > 0.0
        if walk and not turning and not (self.hold and self.walking):
            self.heading = yaw
        self.hold = walk and not turning
        wz = min(max(HEADING_K * wrap(self.heading - yaw), -1.0), 1.0) if self.hold else c[2]
        self.walking = walk
        w = np.zeros(3) if walk else np.clip(np.asarray(waist, float), -WAIST_MAX, WAIST_MAX)
        return np.concatenate(
            [
                self.last,  # actions
                np.asarray(omega, float) * 0.25,  # base_ang_vel
                [wz],  # command_ang_vel
                [BASE_HEIGHT * 2.0],  # command_base_height
                c[:2],  # command_lin_vel
                [float(walk)],  # command_stand
                w,  # command_waist_dofs
                np.asarray(q, float) - DEFAULT,  # dof_pos
                np.asarray(qd, float) * 0.05,  # dof_vel
                -np.asarray(R, float)[2, :],  # projected_gravity
                np.asarray(arms_ref, float),  # ref_upper_dof_pos
            ]
        ).astype(np.float32)

    def step(self, cmd, waist, q, qd, omega, R, arms_ref) -> np.ndarray:
        f = self.frame(cmd, waist, q, qd, omega, R, arms_ref)
        if self.fresh:
            self.hist[:] = f
            self.fresh = False
        self.hist[:-1] = self.hist[1:]
        self.hist[-1] = f
        a = self.policy.lower(self.hist)[0]
        self.last = np.concatenate([a, np.zeros(14, np.float32)])  # the arms take no residual: their part is 0
        return DEFAULT[LO] + ACTION_SCALE * a.astype(np.float64)

    def memory(self) -> np.ndarray:
        return np.concatenate(
            [
                self.hist.ravel().astype(float),
                self.last.astype(float),
                [self.heading, float(self.hold), float(self.walking)],
            ]
        )


def clip_command(cmd, cmd_max):
    """A walking command clipped to FALCON's training range and the robot's real joystick range (cmd_max)."""
    c = np.asarray(cmd, float).reshape(3)
    lo = np.maximum(-np.asarray(cmd_max, float), TRAINED[:, 0])
    hi = np.minimum(np.asarray(cmd_max, float), TRAINED[:, 1])
    return np.clip(c, lo, hi)
