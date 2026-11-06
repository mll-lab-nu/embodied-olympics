"""Observation and action parity between the training env and the numpy runner (../runner.py): roll the trained
policy in the mjlab env (1 env, no noise, no encoder bias, no delay), record the robot's state, the env's actor
observation and the policy's action each step, then rebuild both with runner.py from the recorded states alone.

    python parity.py <model_N.pt> <runner_g1.npz> [--steps 300]        # (training env, GPU)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import runner_task as T  # noqa: E402
from export import torch_actor  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from runner import Runner  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("npz")
    p.add_argument("--steps", type=int, default=300)
    a = p.parse_args()
    cfg = T.runner_env_cfg(play=True)
    cfg.scene.num_envs = 1
    for k in ("encoder_bias", "palm_impulse", "leg_gains", "base_com", "foot_friction"):
        cfg.events.pop(k, None)
    for act in cfg.scene.entities["robot"].articulation.actuators:
        act.delay_max_lag = 0
    cfg.commands["twist"].vx_max, cfg.commands["twist"].vy_max, cfg.commands["twist"].wz_max = 2.5, 0.8, 2.0
    cfg.commands["twist"].vx_min = -1.0
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    sd = {k: v.float() for k, v in (ck.get("actor_state_dict") or ck["model_state_dict"]).items() if torch.is_tensor(v)}
    obs, _ = env.reset()
    robot = env.scene["robot"]
    rec = []
    for _ in range(a.steps):
        o = obs["actor"]
        act = torch_actor(sd, o)
        rec.append(dict(quat=robot.data.root_link_quat_w[0].cpu().numpy().astype(float),
                        gyro=robot.data.root_link_ang_vel_b[0].cpu().numpy().astype(float),
                        q=robot.data.joint_pos[0].cpu().numpy().astype(float),
                        dq=robot.data.joint_vel[0].cpu().numpy().astype(float),
                        cmd=env.command_manager.get_command("twist")[0].cpu().numpy().astype(float),
                        obs=o[0].cpu().numpy().astype(float), act=act[0].detach().cpu().numpy().astype(float)))
        obs, _, term, trunc, _ = env.step(act)
        if bool(term[0]) or bool(trunc[0]):
            break
    pol = Runner(a.npz)
    eo, ea = 0.0, 0.0
    for r in rec:
        x = pol.observation(pol.frame(r["quat"], r["gyro"], r["q"], r["dq"], r["cmd"]))
        pol.action = pol.forward(x)
        eo = max(eo, float(np.max(np.abs(x - r["obs"]))))
        ea = max(ea, float(np.max(np.abs(pol.action - r["act"]))))
    print(f"steps {len(rec)}  max |obs numpy - env| {eo:.2e}  max |action numpy - torch| {ea:.2e}")


if __name__ == "__main__":
    main()
