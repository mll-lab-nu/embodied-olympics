"""A training checkpoint -> the receiver's weights (../receiver_g1.npz): the actor MLP, its observation normaliser, the
action mapping (the walking command's scale and cap, the 17 joint targets' rest, scale, ranges and speed limits, the
waist's and arms' gains), and a parity fixture (observations with the outputs torch gave for them; receiver.py
Receiver.parity() checks the numpy port against them).

    python export.py <model_N.pt> [--out ../receiver_g1.npz]          # (training env: torch, mjlab)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receiver_task as T  # noqa: E402


def actor_layers(sd: dict):
    ws = sorted((k for k in sd if k.endswith(".weight") and k.startswith("mlp.")), key=lambda k: int(k.split(".")[1]))
    layers = [(sd[k].double().numpy(), sd[k[:-len("weight")] + "bias"].double().numpy()) for k in ws]
    return layers, sd["obs_normalizer._mean"].double().numpy().reshape(-1), \
        sd["obs_normalizer._std"].double().numpy().reshape(-1)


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
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "receiver_g1.npz"))
    a = p.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("actor_state_dict") or ck["model_state_dict"]
    sd = {k: v.float() for k, v in sd.items() if torch.is_tensor(v)}
    layers, mean, std = actor_layers(sd)
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(T.MODEL_XML))
    rng_q = np.array([m.jnt_range[m.joint(j).id] for j in T.UPPER])
    C = T.DECL["controller"]
    rng = np.random.default_rng(0)
    obs = (mean + std * rng.normal(size=(16, mean.size))).astype(np.float32)
    ref = torch_actor(sd, torch.from_numpy(obs)).detach().numpy()
    out = {f"w{k}": w.astype(np.float32) for k, (w, _) in enumerate(layers)}
    out.update({f"b{k}": b.astype(np.float32) for k, (_, b) in enumerate(layers)})
    out.update(n_layers=len(layers), obs_mean=mean.astype(np.float32), obs_std=std.astype(np.float32), obs_eps=1e-2,
               default_q=T.DEFAULT_Q, ub_scale=np.array(T.UB_SCALE), ub_lo=rng_q[:, 0] + 0.01, ub_hi=rng_q[:, 1] - 0.01,
               ub_speed=np.array(T.UB_SPEED, float), cap=np.array(T.CAP), accel=np.array(T.ACCEL),
               ub_kp=np.r_[C["kp"]["waist"], C["kp"]["arm"], C["kp"]["arm"]].astype(float),
               ub_kd=np.r_[C["kd"]["waist"], C["kd"]["arm"], C["kd"]["arm"]].astype(float),
               parity_obs=obs, parity_action=ref, source=str(Path(a.ckpt).resolve()),
               iteration=int(ck.get("iter", -1)))
    np.savez_compressed(a.out, **out)
    x = (obs[0].astype(float) - mean) / (std + 1e-2)
    for k, (w, b) in enumerate(layers):
        x = w.astype(np.float32).astype(float) @ x + b.astype(np.float32).astype(float)
        if k < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    print(a.out, "layers", [w.shape for w, _ in layers], "obs", mean.size, "iter", out["iteration"],
          "parity", float(np.max(np.abs(x - ref[0]))))


if __name__ == "__main__":
    main()
