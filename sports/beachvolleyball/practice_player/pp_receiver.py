"""Our reference's copy of the beach volleyball receiver (receiver/receiver.py, task 42's network; its own weights
pp_receiver_strong_g1.npz here, task 67's: the BOSS's c5 (receiver/receiver_g1.npz) trained 100 more PPO iterations
on the BOSS's balls in our matches, so no official opponent's or reference skill's file): a 50 Hz policy that
receives a service, pure numpy at run time (trained in mjlab: receiver/train/receiver_task.py). The practice player
receives their service with it on its own side's true ball.

Every 20 ms it reads the robot and the ball and gives the platform's running policy a walking command (vx, vy, wz;
robot frame) and the waist and arms 17 joint targets as two 10 ms rows (inside the joint ranges and speed limits, so a
plan of the match takes them), at the body's servo gains (ub_kp, ub_kd). The legs must be on the runner
(../runner: World.give(i, "runner")); the ball is the receiver's sight of it (the truth, or a level's fitted flight).

    rx = Receiver()
    rx.reset(q_upper_now)                       # when it takes the robot over: the arms' targets in force
    obs = rx.observe(robot, ball, h)            # robot: Receiver.robot_state(...); ball: (p, v) or None
    walk, rows = rx.act(obs)                    # walk (3,), rows (2, 17)
    commands = rx.commands(walk, rows)          # the match's low-level commands: walk, plan (waist + arms)

h: the half the receiver defends (-1: x < 0, +1: x > 0): the policy sees the court turned so its half is x > 0.
The observation (train/receiver_task.py ReceiverAction.actor_now, 104 values): the pelvis gyro x 0.25, gravity in
the pelvis frame, the 29 joints - default, their speeds x 0.05, the last 20 outputs, the walking command / its cap,
the pelvis's x, y / 4, cos and sin of its yaw, its velocity in its heading frame / 3 (x, y), its yaw rate / 3, whether
the ball is seen, the ball relative to the pelvis in the heading frame / 4, its velocity in the heading frame / 10,
its height / 4, its x, y / 4 (zeros while not seen).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "pp_receiver_strong_g1.npz"


def mlp(layers, x):
    for k, (w, b) in enumerate(layers):
        x = w @ x + b
        if k < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    return x


_LOADED: dict = {}


def _weights(path) -> dict:
    """The weights file's arrays, read once per process (the policies are made afresh every rally: task 61)."""
    key = str(path)
    if key not in _LOADED:
        with np.load(path) as z:
            _LOADED[key] = {k: z[k] for k in z.files}
    return _LOADED[key]


class Receiver:
    def __init__(self, weights=WEIGHTS):
        z = _weights(weights)
        n = int(z["n_layers"])
        self.layers = [(z[f"w{k}"].astype(float), z[f"b{k}"].astype(float)) for k in range(n)]
        self.mean, self.std, self.eps = z["obs_mean"].astype(float), z["obs_std"].astype(float), float(z["obs_eps"])
        self.default = z["default_q"].astype(float)
        self.ub_rest = self.default[12:].copy()
        self.ub_scale, self.ub_lo, self.ub_hi = z["ub_scale"], z["ub_lo"], z["ub_hi"]
        self.ub_step = z["ub_speed"] * 0.01 * (1 - 1e-4)
        self.ub_kp, self.ub_kd = z["ub_kp"].astype(float), z["ub_kd"].astype(float)
        f, b, s, t = (float(x) for x in z["cap"])
        self.cmd_lo, self.cmd_hi = np.array([-b, -s, -t]), np.array([f, s, t])
        self.cmd_max = np.array([max(f, b), s, t])
        self.cmd_step = z["accel"] * 0.02
        self.fixture = (z["parity_obs"], z["parity_action"])
        self.reset()

    def reset(self, ub_now=None):
        self.raw = np.zeros(20)
        self.cmd = np.zeros(3)
        self.ub = self.ub_rest.copy() if ub_now is None else np.asarray(ub_now, float).copy()

    @staticmethod
    def robot_state(data, pelvis_body: int, qfree: int, dfree: int, qj, dj) -> dict:
        """A robot's state from MuJoCo: its free joint at qpos[qfree:qfree+7] / qvel[dfree:dfree+6] (linear velocity
        in the world, angular in the pelvis's frame), its 29 joints at qpos[qj] / qvel[dj] (Unitree's order)."""
        q, v = data.qpos, data.qvel
        R = data.xmat[pelvis_body].reshape(3, 3)
        w = v[dfree + 3:dfree + 6]
        return {"pos": q[qfree:qfree + 3].copy(), "R": R.copy(), "gyro": w.copy(), "vel": v[dfree:dfree + 3].copy(),
                "wz": float((R @ w)[2]), "q": q[qj].copy(), "dq": v[dj].copy()}

    def observe(self, st: dict, ball, h: int) -> np.ndarray:
        """The policy's observation (104,) of robot state st (robot_state) and ball (p, v) or None, on half h."""
        flip = np.array([h, h, 1.0])
        pos = st["pos"] * flip
        R = st["R"]
        yaw = np.arctan2(R[1, 0], R[0, 0]) + (0.0 if h > 0 else np.pi)
        c, s = np.cos(yaw), np.sin(yaw)
        to_h = lambda x: np.array([c * x[0] + s * x[1], -s * x[0] + c * x[1], x[2]])
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        vel = to_h(st["vel"] * flip)
        seen = ball is not None
        if seen:
            bp, bv = np.asarray(ball[0], float) * flip, np.asarray(ball[1], float) * flip
            rel, bvh = to_h(bp - pos), to_h(bv)
        else:
            bp, bv, rel, bvh = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
        return np.concatenate([st["gyro"] * 0.25, grav, st["q"] - self.default, st["dq"] * 0.05, self.raw,
                               self.cmd / self.cmd_max, pos[:2] / 4.0, [c, s], vel[:2] / 3.0, [st["wz"] / 3.0],
                               [float(seen)], rel / 4.0, bvh / 10.0, [bp[2] / 4.0], bp[:2] / 4.0])

    def act(self, obs):
        """(the walking command asked (3,), the waist and arms' rows (2, 17))."""
        a = mlp(self.layers, (obs - self.mean) / (self.std + self.eps))
        self.raw = a
        req = np.clip([a[0] * 2.75 + 0.25, a[1], a[2] * 2.5], self.cmd_lo, self.cmd_hi)
        self.cmd = np.clip(self.cmd + np.clip(req - self.cmd, -self.cmd_step, self.cmd_step), -self.cmd_max,
                           self.cmd_max)
        goal = np.clip(self.ub_rest + self.ub_scale * a[3:], self.ub_lo, self.ub_hi)
        mid = self.ub + np.clip(goal - self.ub, -self.ub_step, self.ub_step)
        new = mid + np.clip(goal - mid, -self.ub_step, self.ub_step)
        self.ub = new
        return req, np.stack([mid, new])

    def commands(self, walk, rows) -> list[dict]:
        return [{"type": "walk", "v": [float(x) for x in walk]},
                {"type": "plan", "groups": ["waist", "arms"], "q": rows.tolist(), "kp": self.ub_kp.tolist(),
                 "kd": self.ub_kd.tolist()}]

    def parity(self) -> float:
        obs, ref = self.fixture
        return float(max(np.max(np.abs(mlp(self.layers, (o.astype(float) - self.mean) / (self.std + self.eps)) - r))
                         for o, r in zip(obs, ref)))
