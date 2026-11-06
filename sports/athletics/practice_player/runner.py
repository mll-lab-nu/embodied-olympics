"""athletics' practice player (sport.toml [devworld.practice_player]; core/practice_player.py): the runner in the next
lane of a practice world, our strongest program of each event and level, with its own robot's true place
(robot.practice_truth, declared truth_state) in place of the head camera. It runs in its own container; its files are
never in a seat, a seat image or the practice tree.

  low level, 100 m           the gait our reference skill of the 100 m runs (gaits.npz `sprint/`: the trained policy's
                             layers and constants, the same numbers) at 3.0 m/s, one two-row plan of all 29 joints every
                             20 ms (it observes every control step and plans when its last plan is done), each from the
                             state of its decision step and from the targets in effect; a decision while its last plan
                             still runs (it took effect late in a realtime world) sends nothing, so a plan is never
                             refused for its interval or continuity
  low level, 110 m hurdles   the hurdle gait (gaits.npz `hurdles/`) at 3.0 m/s (the reference runs it at 2.5: 3.0 scores
                             higher over 20 seeds, sport.toml strength), its hurdle input = the true distance from the
                             pelvis to the next standing hurdle of its lane and the hurdles' height
  high level, 100 m          the platform's running policy at 4 m/s (the run command; the fastest that holds)
Lane keeping in every case: the turn rate holds the pelvis heading, is damped by the pelvis gyro and steers toward the
lane's centre 1.5 m ahead from the true lane offset (pure pursuit, an integral term, an offset-rate damping above
3 m/s). It reacts to the gun at its first decision in the running phase and never withdraws.

Class(spec, seat, seed).act(view) -> an act body or None (core/local.py's player interface). numpy only.
"""
from __future__ import annotations

import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VX_HIGH, VX_LOW, VX_HURDLES = 4.0, 3.0, 3.0      # m/s: the forward commands (the fastest that hold: sport.toml strength)
K_YAW, K_STEER, K_GYRO, WZ_MAX = 1.5, 1.0, 0.1, 0.5
K_INT, INT_MAX, K_RATE, RATE_N = 0.15, 0.3, 0.5, 10
LOOKAHEAD = 1.5                                   # m
RAMP = np.array([1.5, 0.5, 1.0])                  # the gait's own command ramp (vx, vy, wz per second)
CLOCK = (1.6, 0.15)                               # the gait clock: f = 1.6 + 0.15 |vx| Hz, two legs half a cycle apart
KD_GAIT = np.array([2, 2, 2, 2, 1, 0.2] * 2 + [2] * 7 + [0.2] * 3 + [2] * 4 + [0.2] * 3, float)
NO_HURDLE_M = 3.0                                 # the hurdle input when none is near (its training range [-1, 3])
SPRINT_BAR = (NO_HURDLE_M, 0.11)                  # the 100 m gait's two constant inputs (as it was trained)
_GAITS = None


def gaits():
    global _GAITS
    if _GAITS is None:
        z = np.load(os.path.join(HERE, "gaits.npz"))
        _GAITS = {}
        for key in z.files:
            tag, name = key.split("/", 1)
            _GAITS.setdefault(tag, {})[name] = z[key]
    return _GAITS


def heading(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Gait:
    """One race of a trained gait: a policy step every call (20 ms of game time apart), two 10 ms rows per plan."""

    def __init__(self, tag, spec, hurdle_h):
        g = gaits()[tag]
        self.g = g
        self.default = g["default_pose"].astype(float)
        self.scale = float(g["action_scale"])
        self.kp = [float(x) for x in g["kp"]]
        self.kd = [float(x) for x in KD_GAIT]
        self.bar = np.array([NO_HURDLE_M, hurdle_h], float)
        lo, hi = (np.array(v, float) for v in zip(*spec["robot"]["joint_range_rad"]))
        self.lo, self.hi = lo + 1e-6, hi - 1e-6
        self.step = np.array(spec["robot"]["speed_limit_rad_s"], float) * 0.01 * 0.999
        self.last = np.zeros(29)
        self.phase = np.array([0.0, math.pi])
        self.cmd = np.zeros(3)
        self.t = None

    def policy(self, obs):
        g = self.g
        h = (obs - g["mean"]) / (g["std"] + 1e-8)
        with np.errstate(over="ignore"):             # exp(-h) of a large negative h is inf: h / inf = -0, as wanted
            for i in range(3):
                h = h @ g[f"w{i}"] + g[f"b{i}"]
                h = h / (1 + np.exp(-h))
        return np.tanh((h @ g["w3"] + g["b3"])[:29])

    def plan(self, cmd, state):
        rob = state["robot"]
        t = state.get("race_t_s")
        dt = 0.02 if (t is None or self.t is None) else min(max(t - self.t, 0.0), 0.06)
        self.t = t
        quat = rob["imu_pelvis"]["quat_wxyz"]
        want = np.array([cmd[0], cmd[1], float(np.clip(cmd[2], -0.5, 0.5))], float)
        self.cmd = self.cmd + np.clip(want - self.cmd, -RAMP * dt, RAMP * dt)
        w, x, y, z = quat
        grav = np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), -(1 - 2 * (x * x + y * y))])
        q, dq = np.asarray(rob["q"], float), np.asarray(rob["dq"], float)
        obs = np.concatenate([rob["imu_pelvis"]["gyro"], grav, self.cmd, q - self.default, dq, self.last,
                              np.cos(self.phase), np.sin(self.phase), self.bar])
        a = self.policy(obs)
        self.last = a
        f = CLOCK[0] + CLOCK[1] * abs(self.cmd[0])
        self.phase = np.fmod(self.phase + 2 * math.pi * dt * f + math.pi, 2 * math.pi) - math.pi
        tgt = np.clip(self.default + self.scale * a, self.lo, self.hi)
        prev = np.asarray(rob["q_target"], float)    # the targets in effect (its plans start when the last one is done)
        rows = []
        for _ in range(2):                           # within the speed limits
            prev = prev + np.clip(tgt - prev, -self.step, self.step)
            rows.append([round(float(v), 6) for v in prev])
        return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": rows, "kp": self.kp, "kd": self.kd}


class Runner:
    def __init__(self, spec, seat, seed=0):
        self.spec = spec
        self.high = spec.get("action_level") == "high"
        self.hurdles = bool(spec.get("hurdles_m"))
        self.hurdle_h = float(spec.get("hurdle_height_m") or 0.0)
        self.vx = VX_HIGH if self.high else (VX_HURDLES if self.hurdles else VX_LOW)
        self.race = None
        self.reset()
        if not self.high:                            # the gaits loaded and one step of each run before the first gun
            for tag in ("sprint", "hurdles"):
                g = Gait(tag, spec, 0.0)
                g.policy(np.zeros(len(g.g["mean"])))

    def reset(self):
        self.gait, self.integ, self.t, self.hist = None, 0.0, None, []

    def steer(self, state):
        """The turn rate toward the lane's centre from the true lane offset, the IMUs' heading and gyro."""
        rob = state.get("robot") or {}
        truth = rob.get("practice_truth") or {}
        imu = rob.get("imu_pelvis") or {}
        yaw = heading(imu.get("quat_wxyz", [1, 0, 0, 0]))
        tq = (rob.get("imu_torso") or {}).get("quat_wxyz")
        head = yaw if tq is None else heading(tq)
        t = float(state.get("race_t_s") or 0.0)
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.2)
        self.t = t
        wz = -K_YAW * yaw - K_GYRO * float(imu.get("gyro", [0, 0, 0])[2])
        off = truth.get("lane_offset_m")
        if off is not None:
            off = float(off)
            self.integ = float(np.clip(self.integ - K_INT * off * dt, -INT_MAX, INT_MAX))
            wz += K_STEER * (math.atan2(-off, LOOKAHEAD) - head) + self.integ
            self.hist = (self.hist + [(t, off)])[-RATE_N:]
            k_rate = K_RATE * min(max(self.vx - 3.0, 0.0), 1.0)
            if k_rate > 0 and len(self.hist) >= 4:
                h = np.array(self.hist)
                ts = h[:, 0] - h[:, 0].mean()
                if (ts * ts).sum() > 1e-9:
                    wz -= k_rate * float((ts * (h[:, 1] - h[:, 1].mean())).sum() / (ts * ts).sum())
        return float(np.clip(wz, -WZ_MAX, WZ_MAX))

    def act(self, view):
        st = view.get("state") or {}
        if st.get("race") != self.race:
            self.race = st.get("race")
            self.reset()
        if st.get("race_phase") != "running" or (st.get("you") or {}).get("status") != "running":
            return None
        if self.high and self.hurdles:
            return None                              # no high level over the hurdles (the format has none)
        wz = self.steer(st)
        if self.high:
            return {"type": "run", "vx": self.vx, "vy": 0.0, "wz": round(wz, 4)}
        plan = ((st.get("robot") or {}).get("plans") or {}).get("legs")
        if plan and plan.get("row", 0) < plan.get("rows", 0):
            return None                              # its last plan still runs (it came late): the next decision
        if self.gait is None:
            self.gait = Gait("hurdles" if self.hurdles else "sprint", self.spec,
                             self.hurdle_h if self.hurdles else SPRINT_BAR[1])
        if self.hurdles:
            nxt = ((st.get("robot") or {}).get("practice_truth") or {}).get("next_hurdle_m")
            self.gait.bar[0] = NO_HURDLE_M if nxt is None else min(max(float(nxt), -1.0), NO_HURDLE_M)
        return self.gait.plan((self.vx, 0.0, wz), st)
