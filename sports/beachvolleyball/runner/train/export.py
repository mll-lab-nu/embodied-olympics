"""A training checkpoint -> the runner's weights (../runner_g1.npz): the actor MLP, its observation normaliser, the
leg PD gains, the stance and rest pose, the command range, and a parity fixture (observations with the outputs torch
gave for them; runner.py Runner.parity() checks the numpy port against them).

    python export.py <model_N.pt> [--out ../runner_g1.npz]          # (training env: torch, mjlab)
    (--back 2.5 for a phase 6 checkpoint: its training range backwards)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner_task as T  # noqa: E402


def actor_layers(sd: dict):
    """The actor's Linear layers in order and its normaliser (rsl_rl MLPModel state dict)."""
    ws = sorted((k for k in sd if k.endswith(".weight") and k.startswith("mlp.")), key=lambda k: int(k.split(".")[1]))
    layers = [(sd[k].double().numpy(), sd[k[:-len("weight")] + "bias"].double().numpy()) for k in ws]
    mean = sd["obs_normalizer._mean"].double().numpy().reshape(-1)
    std = sd["obs_normalizer._std"].double().numpy().reshape(-1)
    return layers, mean, std


def torch_actor(sd: dict, obs: torch.Tensor) -> torch.Tensor:
    x = (obs - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
    ws = sorted((k for k in sd if k.endswith(".weight") and k.startswith("mlp.")), key=lambda k: int(k.split(".")[1]))
    for i, k in enumerate(ws):
        x = torch.nn.functional.linear(x, sd[k], sd[k[:-len("weight")] + "bias"])
        if i < len(ws) - 1:
            x = torch.nn.functional.elu(x)
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "runner_g1.npz"))
    p.add_argument("--back", type=float, default=1.5, help="the training range backwards, m/s (phase 6: 2.5)")
    a = p.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("actor_state_dict") or ck["model_state_dict"]
    sd = {k: v.float() for k, v in sd.items() if torch.is_tensor(v)}
    layers, mean, std = actor_layers(sd)
    default = np.array([T.STANCE.get(j, 0.0) for j in T.LEG] * 2 + [T.REST[j] for j in T.WAIST + T.ARMS], float)
    rng = np.random.default_rng(0)
    obs = (mean + std * rng.normal(size=(16, mean.size))).astype(np.float32)
    ref = torch_actor(sd, torch.from_numpy(obs)).detach().numpy()
    out = {f"w{k}": w.astype(np.float32) for k, (w, _) in enumerate(layers)}
    out.update({f"b{k}": b.astype(np.float32) for k, (_, b) in enumerate(layers)})
    out.update(n_layers=len(layers), obs_mean=mean.astype(np.float32), obs_std=std.astype(np.float32), obs_eps=1e-2,
               default_q=default, kp=np.array(T.RUNNER_KP[:12]), kd=np.array(T.RUNNER_KD[:12]),
               action_scale=T.ACTION_SCALE, history=5,
               command_min=np.array([-a.back, -1.2, -2.5]), command_max=np.array([3.5, 1.2, 2.5]),
               parity_obs=obs, parity_action=ref, source=str(Path(a.ckpt).resolve()),
               iteration=int(ck.get("iter", -1)))
    np.savez_compressed(a.out, **out)
    # numpy check (float64 on the float32 weights)
    x = (obs[0].astype(float) - mean) / (std + 1e-2)
    for k, (w, b) in enumerate(layers):
        x = w.astype(np.float32).astype(float) @ x + b.astype(np.float32).astype(float)
        if k < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    print(a.out, "layers", [w.shape for w, _ in layers], "obs", mean.size, "iter", out["iteration"],
          "parity", float(np.max(np.abs(x - ref[0]))))


if __name__ == "__main__":
    main()
