"""rsl_rl on the official GPU twin (bodies/gpu/twin.py): a vectorized environment (rsl_rl's VecEnv) around a GpuTwin,
rsl_rl's on-policy runner and an export of a trained actor to numpy. The library holds no task: the observations,
rewards, terminations and resets are yours to write.

    from bodies.gpu import rl
    class MyTask(rl.TwinEnv):                # observations() -> TensorDict ("actor" / "critic"), rewards() -> (r, terms),
        ...                                  # terminated() -> bool tensor, reset_envs(ids)
    env = MyTask(twin)                       # one env step = one control step of the chain
    runner = rl.runner(env, log_dir, iters)  # rsl_rl's OnPolicyRunner (mjlab's subclass, mjlab's default PPO config)
    runner.learn(iters)
    rl.export(runner, env, "policy.npz")     # the actor as numpy weights (runs in your match program without torch)

Actions are rows: by default the chain's rest pose plus action_scale x action on the commanded joints (the row
limiter applies, as in the match); override rows() for another mapping.
"""
from __future__ import annotations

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


def runner(env: TwinEnv, log_dir: str | None, iters: int, seed: int = 0, steps_per_env: int = 24):
    """rsl_rl's OnPolicyRunner (mjlab's subclass, which tidies the config) with mjlab's default PPO configuration
    (mjlab.rl.config), tensorboard logging. Build your own runner config for anything else."""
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
