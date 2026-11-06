"""Train the runner with mjlab (rsl_rl PPO) on one GPU.

    python train.py --phase 1 --num-envs 4096 --iters 6000 --run-name q1 --log-root logs          # from scratch
    python train.py --phase 2 --num-envs 4096 --iters 2500 --run-name q3 --log-root logs \
        --resume <q1 run dir> --ckpt model_3500.pt --final-stage                                   # fine-tuning

Logs and checkpoints: <log-root>/bv_runner_g1/<date>_<run-name>/model_<iter>.pt (tensorboard events beside them).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import runner_task  # noqa: E402  (registers the task)
from mjlab.scripts.train import TrainConfig, launch_training  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--run-name", default="")
    p.add_argument("--log-root", default="logs")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--resume", default=None, help="run directory name under <log-root>/bv_runner_g1")
    p.add_argument("--ckpt", default="model_.*.pt")
    p.add_argument("--final-stage", action="store_true", help="the curricula at their last stage (fine-tuning)")
    p.add_argument("--phase", type=int, default=2, choices=(1, 2, 3, 4, 5, 6),
                   help="1: from scratch; 2: fine-tuning; 3: + the legs' self-collision; 4: + more turning; 5: no range stops; 6: faster backwards (README)")
    p.add_argument("--symmetry", action="store_true", help="left-right mirrored samples in every mini-batch")
    a = p.parse_args()
    task = {1: runner_task.TASK_ID_PHASE1, 2: runner_task.TASK_ID, 3: runner_task.TASK_ID_PHASE3,
            4: runner_task.TASK_ID_PHASE4, 5: runner_task.TASK_ID_PHASE5,
            6: runner_task.TASK_ID_PHASE6}[a.phase]
    cfg = TrainConfig.from_task(task)
    cfg.env.scene.num_envs = a.num_envs
    cfg.agent.max_iterations = a.iters
    cfg.agent.run_name = a.run_name
    cfg.agent.seed = a.seed
    if a.final_stage:
        for name in ("command_vel", "disturbance"):
            st = cfg.env.curriculum[name].params["stages"]
            st[:] = [dict(st[-1], step=0)]
    if a.symmetry:
        cfg.agent.algorithm.symmetry_cfg = {"data_augmentation_func": runner_task.mirror,
                                            "use_data_augmentation": True, "use_mirror_loss": False}
    if a.resume:
        cfg.agent.resume = True
        cfg.agent.load_run = a.resume
        cfg.agent.load_checkpoint = a.ckpt
    launch_training(task, dataclasses.replace(cfg, log_root=a.log_root))


if __name__ == "__main__":
    main()
