"""The platform's G1 walking policy for badminton_g1's Engineer reference (G1ENG 10-31): PPO (rsl_rl, mjlab's
runner) on the official GPU twin (bodies/gpu/twin.py: the match robot with its racket, driven through the match's
execution chain: seat/g1_badminton_chain.json). Not a seat file: the Engineer seat gets nothing of this (Chi 10-30,
"nothing given"); the trained weights are the platform's (rl/g1_walk.npz, sport.toml [package] learned).

The task (one policy step = 2 control steps = 20 ms, 50 Hz):
  * the policy drives the legs and the waist (15 joints: rows = the rest pose + 0.25 x action, the chain's default
    gains: Unitree's deployment PD on the legs, the body's servo gains on the waist);
  * the arms are not the policy's: they hold the ready pose or play strokes (the joint reference's canned forehand,
    time / amplitude variants, and random reaches of the right arm), as the reference program's swing controller
    will; the policy sees the arm joints and the arm targets in force, so it learns to keep its balance under them;
  * velocity commands (vx forward, vy left in the heading frame, wz; --variant heading: 60 % hold a heading), held
    1-6 s, 20 % standing still; a gait clock
    (0.8 s period) with the contact pattern rewarded while walking and both feet down while standing;
  * the action takes effect 0, 1 or 2 control steps after the state it answers (the seat's HTTP loop: state at step
    k, the plan in force from k + 1, sometimes k + 2), pushes, observation noise.

Rewards: mjlab's velocity-task style (bounded positive terms: tracking, upright, posture with mjlab's G1 stds, alive) plus Unitree rl_gym's G1 shaping (velocity tracking, contact pattern, swing height, hip / orientation / height /
action-rate / limit / torque terms) plus a standing-still pose term and waist / feet-distance terms.

    /opt/train/bin/python diag/train_walk.py --out OUT [--envs 4096] [--iters 1500] [--seed 0] [--resume CKPT]
writes OUT/model_<it>.pt (rsl_rl), OUT/policy_<it>.npz (the numpy export walker_g1.py runs) and OUT/summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parent.parent
for p in (str(REPO), str(SPORT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bodies.gpu import _imports  # noqa: F401,E402  (torch before warp)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from bodies.gpu import rl as RL  # noqa: E402
from bodies.gpu import twin as T  # noqa: E402

MODEL = SPORT / "seat" / "g1_badminton_robot_only.xml"
CHAIN = SPORT / "seat" / "g1_badminton_chain.json"

N_J, N_ACT = 29, 15                     # all joints; the policy's (legs 12 + waist 3)
ARMS = slice(15, 29)
DECIM = 2                               # control steps per policy step
CTRL_DT = 0.01
POLICY_DT = DECIM * CTRL_DT
ACTION_SCALE = 0.25
PERIOD_S, STANCE = 0.8, 0.55            # gait clock (rl_gym G1)
FOOT_Z0, SWING_H = 0.035, 0.08          # the foot site's height standing, the swing apex above it
CONTACT_Z = 0.045
BASE_Z = 0.77
CMD_SCALE = (2.0, 2.0, 0.25)
# the shipped policy (rl/g1_walk.npz) is run f2 (G1ENG 10-31): the defaults below; --variant heading is run f3 (stopped
# at 930 iterations: no better): 60 % of the commands hold a heading, tighter yaw tracking, sideways to 1.0 m/s
VARIANT = {"f2": {"vy": 0.8, "heading_p": 0.0, "ang": (1.5, 0.5)}, "heading": {"vy": 1.0, "heading_p": 0.6, "ang": (2.0, 0.25)},
           # G1ENG round 2 (Chi 10-31 D3, D2-b): up to Unitree's published 2 m/s forward, +-1.0 m/s sideways (the
           # command range of Unitree's own G1 config, rl_gym), a gait clock that quickens with speed, and a torso-lean
           # command (the waist pitch, 0-0.4 rad back, within its +-0.52 rad) so the head cameras can look up
           "fast": {"vy": 1.0, "vx": (-1.2, 2.0), "heading_p": 0.3, "ang": (1.5, 0.5), "lean": 0.4, "period_min": 0.55,
                    "curriculum_it": 800}}
FAST = None                             # the "fast" variant's settings when it runs (schema g1walk/2)
CMD_RANGE = {"vx": (-1.0, 1.2), "vy": (-0.8, 0.8), "wz": (-1.0, 1.0)}
DELAY_P = (0.15, 0.65, 0.20)            # P(action in force after 0 / 1 / 2 control steps)
HEADING_P = 0.0                         # envs whose yaw rate holds a heading (as the reference, facing the net)
TRACK_ANG = (1.5, 0.5)                  # the yaw-rate tracking term: weight, std^2
OBS_DIM = 3 + 3 + 2 + 3 + N_J + N_J + 14 + N_ACT + 2


def rest_q() -> np.ndarray:
    return np.asarray(json.loads(CHAIN.read_text())["rest_q"], float)


def arm_bank(seed: int = 0) -> np.ndarray:
    """(B, T, 14) arm trajectories (left 7 then right 7, one row per control step, padded with their last row):
    0 = the ready pose held; then the canned forehand (builtin_players.CANNED: 137 rows) at time scales x amplitude
    scales about the ready pose; then random reaches of the right arm (minimum-jerk out and back)."""
    import builtin_players as B
    rng = np.random.default_rng(seed)
    q0 = rest_q()[ARMS]
    can = np.asarray(B.CANNED["q"], float)
    extra = []                                   # round 2: the backhand-side strokes (rl/g1_strokes_base.json)
    bp = SPORT / "rl" / "g1_strokes_base.json"
    if FAST and bp.exists():
        extra = [np.asarray(v["q"], float) for v in json.loads(bp.read_text())["strokes"].values()]
    lo = np.asarray(json.loads(CHAIN.read_text())["lo"], float)[ARMS]
    hi = np.asarray(json.loads(CHAIN.read_text())["hi"], float)[ARMS]
    trajs = [q0[None]]
    for base in [can] + extra:
        b0 = base[0]
        for ts in ((0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8) if FAST else (0.8, 0.9, 1.0, 1.1, 1.25)):
            n = int(round(len(base) * ts))
            src = np.linspace(0, len(base) - 1, n)
            rows = np.stack([np.interp(src, np.arange(len(base)), base[:, j]) for j in range(14)], -1)
            if np.abs(b0 - q0).max() > 1e-3:          # a stroke from another start: reach it from the ready pose
                s_ = np.linspace(0, 1, 30)[:, None]
                rows = np.vstack([q0 + (10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5) * (b0 - q0), rows])
            for amp in ((1.0,) if base is not can else (0.8, 1.0, 1.1)):
                trajs.append(np.clip(q0 + amp * (rows - q0), lo, hi))
    for _ in range(24):
        tgt = q0.copy()
        tgt[7:] = q0[7:] + rng.uniform(-1, 1, 7) * np.array([1.5, 0.8, 1.2, 1.0, 1.2, 0.8, 0.8])
        tgt = np.clip(tgt, lo + 0.05, hi - 0.05)
        n_out = int(rng.integers(30, 70))
        s = np.linspace(0, 1, n_out)
        mj = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        out = q0 + mj[:, None] * (tgt - q0)
        hold = np.repeat(tgt[None], int(rng.integers(0, 30)), 0)
        trajs.append(np.vstack([out, hold, out[::-1]]))
    tmax = max(len(t) for t in trajs)
    bank = np.stack([np.vstack([t, np.repeat(t[-1:], tmax - len(t), 0)]) for t in trajs])
    return bank.astype(np.float32)


def heading_frame(qwxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """v (world, N x 3) in the yaw-only frame of the quaternion: (forward, left, up)."""
    w, x, y, z = qwxyz.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)


class G1Walk(RL.TwinEnv):
    episode_s = 20.0
    action_scale = ACTION_SCALE

    def __init__(self, twin: T.GpuTwin, seed: int = 0, swing_rate_s: float = 2.5, push_s=(3.0, 7.0)):
        self.gen = torch.Generator(device=twin.dev)
        self.gen.manual_seed(seed)
        dev = twin.dev
        N = twin.n_envs
        self.N = N
        self.q_rest = torch.as_tensor(rest_q(), dtype=torch.float32, device=dev)
        self.bank = torch.as_tensor(arm_bank(seed), device=dev)
        self.cmd = torch.zeros(N, 3, device=dev)
        self.cmd_t = torch.zeros(N, device=dev)
        self.phase0 = torch.zeros(N, device=dev)
        self.arm_i = torch.zeros(N, dtype=torch.long, device=dev)
        self.arm_k = torch.zeros(N, dtype=torch.long, device=dev)
        self.push_t = torch.zeros(N, device=dev)
        self.prev15 = self.q_rest[:N_ACT].expand(N, -1).clone()
        self.feet_prev = torch.zeros(N, 2, 3, device=dev)
        self.qd_prev = torch.zeros(N, N_J, device=dev)
        self.swing_p = POLICY_DT / swing_rate_s
        self.push_s = push_s
        self.delay = torch.zeros(N, dtype=torch.long, device=dev)
        self.t = torch.zeros(N, device=dev)
        self.fell = torch.zeros(N, dtype=torch.bool, device=dev)
        self.cmd_scale = 1.0
        self.head_mode = torch.zeros(N, dtype=torch.bool, device=dev)
        self.head = torch.zeros(N, device=dev)
        self.lean = torch.zeros(N, device=dev)
        self.phase = torch.zeros(N, device=dev)
        self.n_steps = 0
        std_w = [0.3, 0.15, 0.15, 0.35, 0.25, 0.1] * 2 + [0.2, 0.08, 0.1]      # mjlab G1 std_walking (legs, waist)
        self.pose_std_walk = torch.tensor(std_w, device=dev)
        self.pose_std_stand = torch.full((N_ACT,), 0.05, device=dev)
        # RL.TwinEnv's state, for 15 actions at 50 Hz (its __init__ assumes one action per joint at the chain's rate)
        self.tw, self.num_envs, self.device = twin, N, dev
        self.num_actions = N_ACT
        self.dt = POLICY_DT
        self.max_episode_length = int(round(self.episode_s / POLICY_DT))
        self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=dev)
        self.cfg = {"task": "G1Walk", "chain": twin.c.summary()}
        self.default = twin.rest.clone()
        self.actions = torch.zeros(N, N_ACT, device=dev)
        self.last_actions = torch.zeros_like(self.actions)
        self.ep_return = torch.zeros(N, device=dev)
        self.st = self.tw.reset()
        self.reset_envs(torch.arange(N, device=dev))
        self._obs = self.observations()

    # ------------------------------------------------------------------ helpers
    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.device)

    def _sample_cmd(self, ids):
        k = len(ids)
        if k == 0:
            return
        s = self.cmd_scale
        c = torch.stack([self._u(k, *CMD_RANGE["vx"]), self._u(k, *CMD_RANGE["vy"]), self._u(k, *CMD_RANGE["wz"])],
                        -1) * s
        r = torch.rand(k, generator=self.gen, device=self.device)
        c[r < 0.2] = 0.0                                              # standing still
        lat = (r >= 0.2) & (r < 0.35)
        c[lat, 0] = 0.0                                               # sideways only
        fwd = (r >= 0.35) & (r < 0.5)
        c[fwd, 1] = 0.0                                               # forward / back only
        small_w = torch.rand(k, generator=self.gen, device=self.device) < 0.5
        c[small_w, 2] = c[small_w, 2] * 0.2                           # mostly facing the net: small turns
        c[(c[:, :2].norm(dim=-1) < 0.1) & (c[:, 2].abs() < 0.1)] = 0.0
        if FAST:                                  # a lean now and then, while standing or walking
            ln = self._u(k, 0.1, FAST["lean"]) * (torch.rand(k, generator=self.gen, device=self.device) < 0.4)
            self.lean[ids] = ln
        self.cmd[ids] = c
        self.cmd_t[ids] = self._u(k, 1.0, 6.0)
        # heading hold (the reference faces the net while it walks): wz from the heading error, every step
        hm = torch.rand(k, generator=self.gen, device=self.device) < HEADING_P
        self.head_mode[ids] = hm
        moving = (c[:, :2].norm(dim=-1) > 0).float()
        self.head[ids] = self._yaw()[ids] + self._u(k, -0.6, 0.6) * moving

    def _yaw(self):
        q = self.st["root_quat"]
        w, x, y, z = q.unbind(-1)
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _heading_cmd(self):
        e = torch.remainder(self.head - self._yaw() + math.pi, 2 * math.pi) - math.pi
        wz = torch.clamp(1.5 * e, -1.0, 1.0)
        self.cmd[:, 2] = torch.where(self.head_mode, wz, self.cmd[:, 2])

    def standing(self):
        return (self.cmd[:, :2].norm(dim=-1) < 0.1) & (self.cmd[:, 2].abs() < 0.1)

    def reset_envs(self, ids):
        k = len(ids)
        if k == 0:
            return
        q = self.q_rest.expand(k, -1).clone()
        noise = (torch.rand(k, N_J, generator=self.gen, device=self.device) - 0.5) * 0.1
        noise[:, ARMS] = 0.0
        q = q + noise * (torch.rand(k, 1, generator=self.gen, device=self.device) < 0.7)
        yaw = self._u(k, -math.pi, math.pi)
        self.st = self.tw.reset(env_ids=ids, q=q, yaw=yaw)
        self._sample_cmd(ids)
        self.phase0[ids] = self._u(k, 0.0, 1.0)
        self.phase[ids] = self.phase0[ids]
        self.arm_i[ids] = 0
        self.arm_k[ids] = 0
        self.push_t[ids] = self._u(k, *self.push_s)
        self.prev15[ids] = q[:, :N_ACT]
        self.t[ids] = 0.0
        self.qd_prev[ids] = 0.0
        self.feet_prev[ids] = self._feet()[ids]

    def _feet(self):
        return torch.stack([self.tw.site_pos("left_foot"), self.tw.site_pos("right_foot")], 1).float()

    def _phase(self):
        if FAST:
            return self.phase
        return torch.remainder(self.phase0 + self.t / PERIOD_S, 1.0)

    def _period(self):
        """The gait clock's period: PERIOD_S, falling linearly to FAST period_min at 2 m/s of command (FAST)."""
        sp = torch.clamp(self.cmd[:, :2].norm(dim=-1) / 2.0, 0.0, 1.0)
        return PERIOD_S - (PERIOD_S - FAST["period_min"]) * sp

    def _arm_rows(self):
        T_ = self.bank.shape[1]
        return self.bank[self.arm_i, torch.clamp(self.arm_k, max=T_ - 1)]

    # ------------------------------------------------------------------ observations
    def observations(self):
        st = self.st
        q = st["root_quat"]
        g = RL.quat_rotate_inverse(q, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.N, 3))
        w = st["root_ang_vel"]
        v = heading_frame(q, st["root_lin_vel"])
        ph = 2 * math.pi * self._phase()
        cs = torch.tensor(CMD_SCALE, device=self.device)
        jp = st["joint_pos"] - self.q_rest
        jv = st["joint_vel"]
        arm_t = self.tw.row[:, ARMS] - self.q_rest[ARMS]
        clean = torch.cat([w * 0.25, g, v[:, :2], self.cmd * cs, jp, jv * 0.05, arm_t, self.actions,
                           torch.stack([torch.sin(ph), torch.cos(ph)], -1)], -1)
        n = torch.randn(clean.shape, generator=self.gen, device=self.device)
        sc = torch.cat([torch.full((3,), 0.05), torch.full((3,), 0.03), torch.full((2,), 0.05), torch.zeros(3),
                        torch.full((N_J,), 0.01), torch.full((N_J,), 0.05), torch.zeros(14), torch.zeros(N_ACT),
                        torch.zeros(2)]).to(self.device)
        actor = clean + n * sc
        feet = self._feet()
        crit = torch.cat([clean, st["root_pos"][:, 2:3], v[:, 2:3], feet[:, :, 2], (feet[:, :, 2] < CONTACT_Z).float(),
                          self.delay.float()[:, None], (self.arm_i > 0).float()[:, None]], -1)
        if FAST:                                  # appended last (a warm start pads the f2 networks' inputs)
            actor = torch.cat([actor, 2.0 * self.lean[:, None]], -1)
            crit = torch.cat([crit, 2.0 * self.lean[:, None]], -1)
        return TensorDict({"actor": actor, "critic": crit}, batch_size=[self.N])

    # ------------------------------------------------------------------ the step
    def step(self, actions):
        self.last_actions = self.actions
        self.actions = torch.clamp(actions, -10.0, 10.0)
        new15 = self.q_rest[:N_ACT] + ACTION_SCALE * self.actions
        r = torch.rand(self.N, generator=self.gen, device=self.device)
        self.delay = (r >= DELAY_P[0]).long() + (r >= DELAY_P[0] + DELAY_P[1]).long()
        # arms: start a stroke now and then (never on top of one under way)
        idle = self.arm_k >= self.bank.shape[1] - 1
        start = idle & (torch.rand(self.N, generator=self.gen, device=self.device) < self.swing_p)
        if start.any():
            ns = int(start.sum())
            self.arm_i[start] = torch.randint(1, self.bank.shape[0], (ns,), generator=self.gen, device=self.device)
            self.arm_k[start] = 0
        self.arm_i[idle & ~start] = 0
        feet0 = self._feet()
        qd0 = self.st["joint_vel"].clone()
        for j in range(DECIM):
            row15 = torch.where((j >= self.delay)[:, None], new15, self.prev15)
            rows = torch.cat([row15, self._arm_rows()], -1)
            self.st = self.tw.step(rows)
            self.arm_k += 1
        self.prev15 = new15
        self.t += POLICY_DT
        if FAST:
            self.phase = torch.remainder(self.phase + POLICY_DT / self._period(), 1.0)
            self.n_steps += 1
            self.cmd_scale = min(1.0, 0.5 + 0.5 * self.n_steps / (24.0 * FAST["curriculum_it"]))
        self.episode_length_buf += 1
        # pushes
        self.push_t -= POLICY_DT
        pu = self.push_t <= 0
        if pu.any():
            with self.tw._in():
                k = int(pu.sum())
                dv = (torch.rand(k, 2, generator=self.gen, device=self.device) - 0.5) * 1.0
                ids = pu.nonzero().flatten()
                rv = self.tw.rv6[:2]
                self.tw.qvel[ids[:, None], rv[None, :]] += dv.to(self.tw.qvel.dtype)
            self.tw._out()
            self.push_t[pu] = self._u(int(pu.sum()), *self.push_s)
        # command resampling
        self.cmd_t -= POLICY_DT
        self._sample_cmd((self.cmd_t <= 0).nonzero().flatten())
        self._heading_cmd()
        rew, terms = self.rewards(feet0, qd0)
        term = self.terminated()
        trunc = self.episode_length_buf >= self.max_episode_length
        done = term | trunc
        rew = rew - 5.0 * term.float()
        extras = {"time_outs": trunc, "log": {f"Reward/{k}": v.mean().item() for k, v in terms.items()}}
        ids = done.nonzero(as_tuple=False).flatten()
        if len(ids):
            extras["log"]["Episode/length_s"] = self.episode_length_buf[ids].float().mean().item() * POLICY_DT
            extras["log"]["Episode/fell"] = term[ids].float().mean().item()
            self.reset_envs(ids)
            self.episode_length_buf[ids] = 0
            self.actions[ids] = 0.0
            self.last_actions[ids] = 0.0
            self.st = self.tw.state()
        self._obs = self.observations()
        return self._obs, rew, done.long(), extras

    # ------------------------------------------------------------------ rewards
    def rewards(self, feet0, qd0):
        st = self.st
        q = st["root_quat"]
        g = RL.quat_rotate_inverse(q, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.N, 3))
        v = heading_frame(q, st["root_lin_vel"])
        w = st["root_ang_vel"]
        wz = (RL.quat_rotate_inverse(q, torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.N, 3)) * w).sum(-1)
        jp, jv = st["joint_pos"], st["joint_vel"]
        legs = slice(0, 12)
        feet = self._feet()
        fvel = (feet - feet0) / POLICY_DT
        contact = feet[:, :, 2] < CONTACT_Z
        ph = self._phase()
        leg_ph = torch.stack([ph, torch.remainder(ph + 0.5, 1.0)], -1)
        stand = self.standing()
        want = (leg_ph < STANCE) | stand[:, None]
        lo, hi = self.tw.lo, self.tw.hi
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        over = torch.clamp((jp - mid).abs() - 0.9 * half, min=0.0)[:, :N_ACT].sum(-1)
        feet_rel = heading_frame(q, feet[:, 0] - feet[:, 1])
        dt = POLICY_DT
        jt = (jp - self.q_rest)[:, :N_ACT].clone()
        if FAST:
            jt[:, 14] = jt[:, 14] + self.lean        # the waist pitch's target: -lean (back)
        dq = jt / torch.where(stand[:, None], self.pose_std_stand, self.pose_std_walk)
        terms = {                                # mjlab's velocity task style: bounded positive terms dominate
            "track_lin": 2.0 * torch.exp(-((v[:, :2] - self.cmd[:, :2]) ** 2).sum(-1) / 0.25),
            "track_ang": TRACK_ANG[0] * torch.exp(-(wz - self.cmd[:, 2]) ** 2 / TRACK_ANG[1]),
            "upright": 1.0 * torch.exp(-(g[:, :2] ** 2).sum(-1) / 0.2),
            "pose": 1.0 * torch.exp(-(dq ** 2).mean(-1)),
            "alive": 0.5 * torch.ones(self.N, device=self.device),
            "contact": 0.3 * (contact == want).float().sum(-1),
            "lin_vel_z": -1.0 * v[:, 2] ** 2,
            "ang_vel_xy": -0.02 * (w[:, :2] ** 2).sum(-1),
            "base_height": -5.0 * (st["root_pos"][:, 2] - BASE_Z) ** 2,
            "dof_acc": -1e-7 * (((jv - qd0) / dt)[:, legs] ** 2).sum(-1),
            "dof_vel": -5e-4 * (jv[:, legs] ** 2).sum(-1),
            "action_rate": -0.01 * ((self.actions - self.last_actions) ** 2).sum(-1),
            "dof_pos_limits": -2.0 * over,
            "hip_pos": -0.5 * (jp[:, [1, 2, 7, 8]] ** 2).sum(-1),
            "contact_no_vel": -0.2 * ((fvel ** 2).sum(-1) * contact).sum(-1),
            "swing_height": -10.0 * (((feet[:, :, 2] - FOOT_Z0 - SWING_H) ** 2) * (~contact) * (~stand[:, None])).sum(-1),
            "waist": -0.5 * (jp[:, 12] ** 2 * 0.3 + jp[:, 13] ** 2 + (jp[:, 14] + (self.lean if FAST else 0.0)) ** 2),
            **({"lean": 1.0 * torch.exp(-(jp[:, 14] + self.lean) ** 2 / 0.005) * (self.lean > 0)} if FAST else {}),
            "feet_dist": -2.0 * torch.clamp(0.16 - feet_rel[:, 1], min=0.0),
            "torque": -5e-6 * (st["tau"][:, :N_ACT] ** 2).sum(-1),
        }
        r = sum(terms.values()) * dt
        return r, terms                                         # penalties outweigh "alive" and a fall would pay

    def terminated(self):
        return (self.st["root_pos"][:, 2] < 0.45) | (self.tw.tilt_deg() > 60.0)


def warm_start(run, path):
    """Load an rsl_rl checkpoint's actor and critic into run, padding the inputs that were added since (appended last:
    zero weights, normaliser mean 0 / std 1). The optimiser starts fresh."""
    ck = torch.load(path, map_location=run.device, weights_only=False)
    for name in ("actor", "critic"):
        mod = getattr(run.alg, name)
        src = ck.get(f"{name}_state_dict") or ck.get("model_state_dict", {})
        if not src:
            raise KeyError(f"no {name} weights in {path}: {list(ck)}")
        dst = mod.state_dict()
        for k, v in dst.items():
            if k not in src:
                continue
            w = src[k].to(v.device)
            if w.shape != v.shape and w.dim() == v.dim() and w.shape[:-1] == v.shape[:-1]:
                pad = v.shape[-1] - w.shape[-1]
                fill = torch.ones if k.endswith(("_var", "_std")) else torch.zeros
                w = torch.cat([w, fill(*w.shape[:-1], pad, device=w.device, dtype=w.dtype)], -1)
            if w.shape == v.shape:
                dst[k] = w
        mod.load_state_dict(dst)
    print(json.dumps({"warm_start": str(path)}), flush=True)


def make_runner(env, log_dir, iters, seed=0):
    from dataclasses import asdict

    from mjlab.rl.config import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    from mjlab.rl.runner import MjlabOnPolicyRunner
    cfg = RslRlOnPolicyRunnerCfg(
        seed=seed, num_steps_per_env=24, max_iterations=iters, save_interval=100,
        experiment_name="g1walk", logger="tensorboard", upload_model=False,
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                                       entropy_coef=0.01, num_learning_epochs=5, num_mini_batches=4,
                                       learning_rate=1e-3, schedule="adaptive", gamma=0.99, lam=0.95,
                                       desired_kl=0.01, max_grad_norm=1.0))
    return MjlabOnPolicyRunner(env, asdict(cfg), log_dir, device=str(env.device))


def export(run, path):
    """The actor as numpy arrays for walker_g1.py: the observation normaliser and the MLP's linear layers."""
    actor = run.alg.get_policy() if hasattr(run.alg, "get_policy") else run.alg.actor
    norm = actor.obs_normalizer
    lin = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)]
    out = {"norm_mean": norm._mean.squeeze(0).cpu().numpy(), "norm_std": norm._std.squeeze(0).cpu().numpy(),
           "norm_eps": np.array(float(norm.eps))}
    for i, m in enumerate(lin):
        out[f"W{i}"] = m.weight.detach().cpu().numpy()
        out[f"b{i}"] = m.bias.detach().cpu().numpy()
    meta = {"schema": "g1walk/2" if FAST else "g1walk/1", "obs_dim": OBS_DIM, "n_act": N_ACT, "action_scale": ACTION_SCALE,
            **({"lean_max": FAST["lean"], "period_min_s": FAST["period_min"], "lean_obs": "2 x lean (last)"} if FAST else {}),
            "decimation": DECIM, "period_s": PERIOD_S, "stance": STANCE, "cmd_scale": CMD_SCALE,
            "cmd_range": CMD_RANGE, "rest_q": rest_q().tolist(), "activation": "elu",
            "obs": ["gyro*0.25 (pelvis frame)", "gravity (pelvis frame)", "v_xy heading frame", "cmd*cmd_scale",
                    "q - rest (29)", "qd*0.05 (29)", "arm targets in force - rest (14)", "last action (15)",
                    "sin, cos of the gait phase"],
            "gains": "the chain's defaults (none sent)"}
    out["meta"] = np.array(json.dumps(meta))
    np.savez(path, **out)
    # check: numpy forward == torch forward
    x = torch.randn(64, OBS_DIM, device=next(actor.parameters()).device)
    with torch.no_grad():
        y_t = actor.mlp(norm(x)).cpu().numpy()
    sys.path.insert(0, str(SPORT))
    import walker_g1 as W
    pol = W.Policy(path)
    y_n = np.stack([pol.forward(r) for r in x.cpu().numpy().astype(np.float64)])
    return float(np.abs(y_n - y_t[:, :N_ACT]).max())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--export_every", type=int, default=100)
    ap.add_argument("--variant", default="f2", choices=sorted(VARIANT))
    ap.add_argument("--init", default=None, help="warm start from an rsl_rl checkpoint (inputs padded for new ones)")
    a = ap.parse_args(argv)
    global HEADING_P, TRACK_ANG, FAST, OBS_DIM
    v = VARIANT[a.variant]
    CMD_RANGE["vy"] = (-v["vy"], v["vy"])
    if "vx" in v:
        CMD_RANGE["vx"] = v["vx"]
    HEADING_P, TRACK_ANG = v["heading_p"], v["ang"]
    if a.variant == "fast":
        FAST = v
        OBS_DIM = OBS_DIM + 1
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "12")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    tw = T.GpuTwin(str(MODEL), str(CHAIN), num_envs=a.envs, device=a.device, seed=a.seed)
    env = G1Walk(tw, seed=a.seed)
    run = make_runner(env, str(out), a.iters, a.seed)
    if a.resume:
        run.load(a.resume)
    elif a.init:
        warm_start(run, a.init)
    t0 = time.time()
    log = []
    done = 0
    while done < a.iters:
        n = min(a.export_every, a.iters - done)
        run.learn(n, init_at_random_ep_len=(done == 0 and not a.resume))
        done += n
        err = export(run, out / f"policy_{done:05d}.npz")
        row = {"iter": done, "wall_s": round(time.time() - t0, 1), "export_err": err}
        log.append(row)
        print(json.dumps(row), flush=True)
        (out / "progress.json").write_text(json.dumps(log, indent=1))
    info = {"iters": a.iters, "envs": a.envs, "seconds_training": round(time.time() - t0, 1),
            "seconds_total": round(time.time() - t_start, 1), "env_steps": a.iters * 24 * a.envs,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "twin": tw.info()}
    (out / "summary.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, default=str))


if __name__ == "__main__":
    main()
