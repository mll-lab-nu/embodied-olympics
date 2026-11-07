"""Evaluate a checkpoint in the training world: N episodes (one per environment), the policy's mean action, every
start at fraction F of the way back to the waiting spot (F = 1: the waiting spot, as the bench starts).

    RX_SERVES=<serves.npz> python evaluate.py <model_N.pt> [--envs 1024] [--f 1.0] [--clean]
--clean: no sight noise, no late look, no observation delay (the bench's truth sight is 2 control steps = 1 policy
step old: --delay 1 sets that delay alone).
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receiver_task as T  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402

import export  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--f", type=float, default=1.0)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--delay", type=int, default=-1)
    a = p.parse_args()
    cfg = T.receiver_env_cfg()
    cfg.scene.num_envs = a.envs
    rx = cfg.actions["rx"]
    rx.f_fixed = a.f
    if a.clean:
        rx.bias_p = rx.bias_v = rx.white_p = rx.white_v = 0.0
        rx.seen_after = (0.0, 0.0)
        rx.delay_p = (1.0, 0.0, 0.0)
    if a.delay >= 0:
        rx.delay_p = tuple(1.0 if i == a.delay else 0.0 for i in range(3))
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"))
    ck = torch.load(a.ckpt, map_location="cuda:0", weights_only=False)
    sd = {k: v.float() for k, v in (ck.get("actor_state_dict") or ck["model_state_dict"]).items() if torch.is_tensor(v)}
    term = env.unwrapped.action_manager.get_term("rx")
    obs = env.get_observations()
    seen = torch.zeros(a.envs, dtype=torch.bool, device="cuda:0")
    out = collections.Counter()
    rises = []
    tm = env.unwrapped.termination_manager
    last = ["other"] * a.envs
    with torch.no_grad():
        for _ in range(int(cfg.episode_length_s / T.POLICY_DT) + 5):
            o = obs["actor"] if hasattr(obs, "keys") else obs
            obs, _, dones, _ = env.step(export.torch_actor(sd, o))
            d = dones.bool() & ~seen
            if d.any():
                fell = tm.get_term("fell")
                for i in d.nonzero().squeeze(-1).tolist():  # (the ended episodes were reset: their last flags)
                    out[("fell after good" if last[i] == "good" else "fell") if fell[i] else last[i]] += 1
                seen |= d
            last = ["good" if g else ("judged" if j else ("not reached" if l else "other"))
                    for g, j, l in zip(term.good.tolist(), term.judged.tolist(), term.landed.tolist())]
            if seen.all():
                break
    n = sum(out.values())
    print(f"f={a.f} clean={a.clean} n={n}", {k: f"{v} ({100 * v / max(1, n):.1f}%)" for k, v in out.items()})


if __name__ == "__main__":
    main()
