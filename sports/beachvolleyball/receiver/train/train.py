"""Train the receiver with mjlab (rsl_rl PPO) on one GPU.

    RX_SERVES=<serves.npz> python train.py --num-envs 4096 --iters 3000 --run-name c1 --log-root logs
    (--resume <run dir> --ckpt model_N.pt to go on)

Logs and checkpoints: <log-root>/bv_receiver_g1/<date>_<run-name>/model_<iter>.pt (tensorboard events beside them).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import receiver_task  # noqa: E402  (registers the task)
from mjlab.scripts.train import TrainConfig, launch_training  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--run-name", default="")
    p.add_argument("--log-root", default="logs")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--resume", default=None, help="run directory name under <log-root>/bv_receiver_g1")
    p.add_argument("--ckpt", default="model_.*.pt")
    p.add_argument("--save-interval", type=int, default=100)
    a = p.parse_args()
    cfg = TrainConfig.from_task(receiver_task.TASK_ID)
    cfg.env.scene.num_envs = a.num_envs
    cfg.agent.max_iterations = a.iters
    cfg.agent.run_name = a.run_name
    cfg.agent.seed = a.seed
    cfg.agent.save_interval = a.save_interval
    if a.resume:
        cfg.agent.resume = True
        cfg.agent.load_run = a.resume
        cfg.agent.load_checkpoint = a.ckpt
    launch_training(receiver_task.TASK_ID, dataclasses.replace(cfg, log_root=a.log_root))


if __name__ == "__main__":
    main()
