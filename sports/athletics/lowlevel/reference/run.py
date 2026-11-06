"""Our low-level reference solution (robot and mode rule 4): run(vx, vy, wz) from a running policy we trained ourselves
from the toolkit's robot model, every 20 ms: two 10 ms rows of joint targets for all three groups.

The policy (policy.npz, numpy): MuJoCo Playground's G1 joystick task (brax PPO on MJX), no base linear velocity in its
observation, trained over a curriculum toward fast running (development notes, hurdle_train/): forward commands up to
4.25 m/s, the command ramped as here, a gait clock f = 1.6 + 0.15 |vx| Hz, the targets applied after a random 0-20 ms
delay (real-time play), a bonus on the forward speed up to the command; checkpoint run12 @ 127.8 M steps (picked on the
public cases). Its observation: pelvis gyro and gravity, the command, joint positions (from its default pose) and
velocities, its last action, the gait clock, and two constants it was trained with (no bar ahead).

Each plan continues from the last row sent: in real time the observation is a control step old when the plan takes
effect, so its q_target may lag the plan under way (the arbiter's continuity check)."""
import os

import numpy as np

P = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy.npz"))
KP = P["kp"]
KD = np.array([2, 2, 2, 2, 1, 0.2] * 2 + [2] * 7 + [0.2] * 3 + [2] * 4 + [0.2] * 3, float)
DEF = P["default_pose"]
SCALE = float(P["action_scale"])
F0, F1 = 1.6, 0.15
BAR = np.array([3.0, float(os.environ.get("REF_BAR_H", "0.11"))])
M = {"last": np.zeros(29), "phase": np.array([0.0, np.pi]), "cmd": np.zeros(3), "head": None, "k": None, "row": None}
K_HEAD = 0.0                       # heading hold: the commanded turn rate integrated, the IMU heading corrected toward it
RATE = np.array([1.5, 0.5, 1.0])         # per second


def _act(obs):
    x = (obs - P["mean"]) / (P["std"] + 1e-8)
    for i in range(3):
        x = x @ P[f"w{i}"] + P[f"b{i}"]
        x = x / (1 + np.exp(-x))
    return np.tanh((x @ P["w3"] + P["b3"])[:29])


def _gravity(q):
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), -(1 - 2 * (x * x + y * y))])


def run(vx, vy, wz, *, state, spec):
    rob = state["robot"]
    k = state.get("race_t_s")               # the game clock: real-time calls come at uneven intervals
    dt = 0.02 if (k is None or M["k"] is None) else min(max(k - M["k"], 0.0), 0.06)
    M["k"] = k
    w_, x_, y_, z_ = rob["imu_pelvis"]["quat_wxyz"]
    yaw = np.arctan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
    M["head"] = yaw if M["head"] is None else M["head"] + wz * dt
    goal = M["head"]
    err = np.arctan2(np.sin(goal - yaw), np.cos(goal - yaw))
    wz = float(np.clip(wz + K_HEAD * err, -0.5, 0.5))
    M["cmd"] = M["cmd"] + np.clip(np.array([vx, vy, wz], float) - M["cmd"], -RATE * dt, RATE * dt)
    q, dq = np.asarray(rob["q"], float), np.asarray(rob["dq"], float)
    obs = np.concatenate([rob["imu_pelvis"]["gyro"], _gravity(rob["imu_pelvis"]["quat_wxyz"]), M["cmd"], q - DEF, dq,
                          M["last"], np.cos(M["phase"]), np.sin(M["phase"]), BAR])
    a = _act(obs)
    M["last"] = a
    M["phase"] = np.fmod(M["phase"] + 2 * np.pi * dt * (F0 + F1 * abs(M["cmd"][0])) + np.pi, 2 * np.pi) - np.pi
    lo, hi = (np.array(v, float) for v in zip(*spec["robot"]["joint_range_rad"]))
    step = np.array(spec["robot"]["speed_limit_rad_s"], float) * 0.01 * 0.999
    tgt = np.clip(DEF + SCALE * a, lo + 1e-6, hi - 1e-6)
    # the observation is a control step old when the plan takes effect: its q_target may be behind the plan under way,
    # so the rows continue from the last row sent (the arbiter's continuity check)
    prev = np.asarray(rob["q_target"], float) if M["row"] is None else M["row"]
    rows = []
    for _ in range(2):
        prev = prev + np.clip(tgt - prev, -step, step)
        rows.append([round(float(x), 6) for x in prev])
    M["row"] = np.array(rows[-1])
    return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": rows,
            "kp": [float(x) for x in KP], "kd": [float(x) for x in KD]}
