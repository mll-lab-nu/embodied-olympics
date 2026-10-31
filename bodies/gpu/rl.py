"""rsl_rl on the official GPU twin (bodies/gpu/twin.py): a vectorized environment (rsl_rl's VecEnv) around a GpuTwin,
and a small velocity-tracking task for legged robots as a worked example (a starting point, not a recipe: change the
observations, rewards and terminations, or write your own task on the twin).

    /opt/train/bin/python -m bodies.gpu.rl --model /opt/robot/booster_t1_23dof_robot_only.xml \
        --chain /opt/robot/booster_t1_23dof_chain.json --envs 4096 --iters 300 --out /app/output/ppo_t1

    from bodies.gpu import rl
    env = rl.WalkTask(twin)                  # a TwinEnv: observations "actor" / "critic", 50 Hz (the chain's rate)
    runner = rl.runner(env, log_dir, iters)  # rsl_rl's OnPolicyRunner with mjlab's PPO defaults
    runner.learn(iters)
    rl.export(runner, env, "policy.npz")     # the actor as numpy weights (runs in your match program without torch)

A TwinEnv subclass defines observations(), rewards(), terminated() and reset_envs(ids); actions are rows: by default
the chain's rest pose plus action_scale x action on the commanded joints (the row limiter applies, as in the match).
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from . import _imports  # noqa: F401  (torch before warp)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.env import VecEnv  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from .twin import GpuTwin  # noqa: E402


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """v (world) in the frame of the rotation q (wxyz)."""
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


class TwinEnv(VecEnv):
    """rsl_rl's VecEnv on a GpuTwin: one env step = one control step of the chain."""

    action_scale = 0.25
    episode_s = 20.0

    def __init__(self, twin: GpuTwin, cfg: dict | None = None):
        self.tw = twin
        self.num_envs = twin.n_envs
        self.device = twin.dev
        self.num_actions = len(twin.agent_idx)
        self.dt = twin.c.control_dt
        self.max_episode_length = int(round(self.episode_s / self.dt))
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.cfg = cfg or {"task": type(self).__name__, "chain": twin.c.summary()}
        self.default = twin.rest.clone()
        self.actions = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.ep_return = torch.zeros(self.num_envs, device=self.device)
        self.st = self.tw.reset()
        self.reset_envs(torch.arange(self.num_envs, device=self.device))
        self._obs = self.observations()

    # ------------------------------------------------------------------ a task fills these in
    def observations(self) -> TensorDict:
        raise NotImplementedError

    def rewards(self) -> tuple[torch.Tensor, dict]:
        raise NotImplementedError

    def terminated(self) -> torch.Tensor:
        raise NotImplementedError

    def reset_envs(self, ids: torch.Tensor):
        self.st = self.tw.reset(env_ids=ids)

    def rows(self, actions: torch.Tensor) -> torch.Tensor:
        r = self.default.expand(self.num_envs, -1).clone()
        r[:, self.tw.agent_idx] = r[:, self.tw.agent_idx] + self.action_scale * actions
        return r

    # ------------------------------------------------------------------ VecEnv
    @property
    def unwrapped(self):                        # mjlab's runner saves unwrapped.common_step_counter
        return self

    @property
    def common_step_counter(self) -> int:
        return int(self.tw.k.max().item())

    def get_observations(self) -> TensorDict:
        return self._obs

    def step(self, actions: torch.Tensor):
        self.last_actions = self.actions
        self.actions = torch.clamp(actions, -10.0, 10.0)
        self.st = self.tw.step(self.rows(self.actions))
        self.episode_length_buf += 1
        rew, terms = self.rewards()
        term = self.terminated()
        trunc = self.episode_length_buf >= self.max_episode_length
        done = term | trunc
        self.ep_return += rew
        extras = {"time_outs": trunc, "log": {f"Reward/{k}": v.mean().item() if torch.is_tensor(v) else v
                                              for k, v in terms.items()}}
        ids = done.nonzero(as_tuple=False).flatten()
        if len(ids):
            extras["log"]["Episode/length_s"] = self.episode_length_buf[ids].float().mean().item() * self.dt
            extras["log"]["Episode/fell"] = term[ids].float().mean().item()
            self.reset_envs(ids)
            self.episode_length_buf[ids] = 0
            self.ep_return[ids] = 0.0
            self.actions[ids] = 0.0
            self.last_actions[ids] = 0.0
            self.st = self.tw.state()
        self._obs = self.observations()
        return self._obs, rew, done.long(), extras


class WalkTask(TwinEnv):
    """Velocity-command tracking for a legged robot with a free root (the example): commands vx in [-0.5, 1.0],
    vy in [-0.3, 0.3] m/s, wz in [-0.8, 0.8] rad/s; falls end the episode (the root below fall_frac x its stand
    height or tilted past fall_tilt_deg)."""

    fall_frac, fall_tilt_deg = 0.59, 60.0
    gait_hz = 1.5

    def __init__(self, twin: GpuTwin, cfg: dict | None = None, seed: int = 0):
        self.gen = torch.Generator(device=twin.dev)
        self.gen.manual_seed(seed)
        self.cmd = torch.zeros(twin.n_envs, 3, device=twin.dev)
        self.base_z = float(twin.base_z or 0.7)
        super().__init__(twin, cfg)

    def _rand(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.device)

    def reset_envs(self, ids):
        k = len(ids)
        q = self.default.expand(k, -1) + 0.05 * (torch.rand(k, self.tw.c.n, generator=self.gen, device=self.device)
                                                 - 0.5)
        yaw = self._rand(k, -math.pi, math.pi)
        self.st = self.tw.reset(env_ids=ids, q=q, yaw=yaw)
        self.cmd[ids, 0] = self._rand(k, -0.5, 1.0)
        self.cmd[ids, 1] = self._rand(k, -0.3, 0.3)
        self.cmd[ids, 2] = self._rand(k, -0.8, 0.8)
        still = torch.rand(k, generator=self.gen, device=self.device) < 0.1
        self.cmd[ids[still]] = 0.0

    def _frame(self):
        st = self.st
        q = st["root_quat"]
        g = quat_rotate_inverse(q, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3))
        v = quat_rotate_inverse(q, st["root_lin_vel"])
        return g, v, st["root_ang_vel"]

    def observations(self):
        st = self.st
        g, v, w = self._frame()
        ph = 2 * math.pi * self.gait_hz * self.episode_length_buf.float() * self.dt
        a = self.tw.agent_idx
        actor = torch.cat([w * 0.25, g, self.cmd, (st["joint_pos"] - self.default)[:, a], st["joint_vel"][:, a] * 0.05,
                           self.actions, torch.stack([torch.sin(ph), torch.cos(ph)], -1)], -1)
        critic = torch.cat([actor, v, st["root_pos"][:, 2:3]], -1)
        return TensorDict({"actor": actor, "critic": critic}, batch_size=[self.num_envs])

    def rewards(self):
        g, v, w = self._frame()
        lin = torch.exp(-((v[:, :2] - self.cmd[:, :2]) ** 2).sum(-1) / 0.25)
        yaw = torch.exp(-(w[:, 2] - self.cmd[:, 2]) ** 2 / 0.25)
        upright = torch.clamp(-g[:, 2], 0.0, 1.0) ** 2
        rate = ((self.actions - self.last_actions) ** 2).sum(-1)
        torque = (self.st["tau"] ** 2).sum(-1)
        fell = self.terminated()
        terms = {"track_lin": 1.0 * lin, "track_yaw": 0.5 * yaw, "upright": 0.5 * upright, "alive": 0.25 * ~fell,
                 "action_rate": -0.01 * rate, "torque": -1e-5 * torque, "fall": -10.0 * fell}
        r = sum(terms.values()) * self.dt
        return r, terms

    def terminated(self):
        return (self.st["root_pos"][:, 2] < self.fall_frac * self.base_z) | (self.tw.tilt_deg() > self.fall_tilt_deg)


def runner(env: TwinEnv, log_dir: str | None, iters: int, seed: int = 0, steps_per_env: int = 24):
    """rsl_rl's OnPolicyRunner (mjlab's subclass, which tidies the config) with mjlab's PPO defaults
    (mjlab.rl.config), tensorboard logging."""
    from dataclasses import asdict

    from mjlab.rl.config import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    from mjlab.rl.runner import MjlabOnPolicyRunner
    cfg = RslRlOnPolicyRunnerCfg(
        seed=seed, num_steps_per_env=steps_per_env, max_iterations=iters, save_interval=max(50, iters),
        experiment_name="twin", logger="tensorboard", upload_model=False,
        actor=RslRlModelCfg(hidden_dims=(256, 128, 128), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(256, 128, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.005, learning_rate=1e-3))
    return MjlabOnPolicyRunner(env, asdict(cfg), log_dir, device=str(env.device))


def export(run, env: TwinEnv, path) -> dict:
    """The actor's MLP as numpy arrays (weights, biases, the observation normaliser), to run it with numpy in your
    match program."""
    actor = run.alg.get_policy() if hasattr(run.alg, "get_policy") else run.alg.actor
    sd = {k: v.detach().cpu().numpy() for k, v in actor.state_dict().items()}
    np.savez(path, **sd)
    return {"path": str(path), "arrays": {k: list(v.shape) for k, v in sd.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="a short PPO run of the WalkTask example on a GPU twin")
    ap.add_argument("--model", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="ppo_twin")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tw = GpuTwin(a.model, a.chain, num_envs=a.envs, device=a.device, seed=a.seed)
    env = WalkTask(tw, seed=a.seed)
    run = runner(env, str(out), a.iters, a.seed)
    t0 = time.time()
    run.learn(a.iters)
    dt = time.time() - t0
    steps = a.iters * 24 * a.envs
    info = {"iters": a.iters, "envs": a.envs, "seconds": round(dt, 1), "env_steps": steps,
            "env_steps_per_s": round(steps / dt), "twin": tw.info()}
    info["export"] = export(run, env, out / "policy.npz")
    (out / "summary.json").write_text(__import__("json").dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
