"""Platform diagnostics (not a seat file): a training example on the GPU twin with the ball, table and net
(seat/lib/table_twin.py TableTwin). The cross-entropy method finds one open-loop forehand swing of the waist and the
right arm that returns a narrow family of the opponent's rally shots (ShotSampler.rally) onto the opponent's half,
judged by the twin's referee (the match's rules: the bounce on your half first, then your blade, then the opponent's
half: TableTwin.landed). It shows the loop, not a method: a player trains what it likes in the twin.

    /opt/train/bin/python diag/twin_swing_cem.py --envs 2048 --iters 25 [--device cpu] [--out DIR]

The shots: a training pool of 2 x num_envs (ShotSampler.rally keeps about 2% of its draws in these narrow ranges, so
the pool is drawn once) and a held-out pool of num_envs for the final swing. Every iteration: num_envs swings drawn
from the current Gaussian over (waist 3, right arm 7: target offsets from the ready pose in rad; start step; duration
in steps), one shot of the training pool per world, 120 control steps; the elite tenth by reward (1 for a return landed
on the opponent's half, 0.3 for a valid hit only, -1 for a fall) sets the next Gaussian.
The legs stand on one stiff row (kp 300, kd 6); the robot stands 0.35 m behind its home (at home in the ready pose its
wrist rests on the table's end).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(os.path.dirname(HERE), "seat", "lib"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import table_twin as TT  # noqa: E402  (torch and the kit first)
import torch  # noqa: E402

WAIST, RARM = slice(12, 15), slice(22, 29)
K = 120                                    # control steps per episode (1.2 s)
SHOTS = dict(hit_y=(1.7, 2.0), hit_z=(0.15, 0.3), land_x=(0.1, 0.35), land_y=(-0.75, -0.55), speed=(5.0, 6.5),
             elevation_deg=(5.0, 15.0), spin=(0.0, 20.0))


def swing_rows(theta: torch.Tensor, rest: torch.Tensor, k: int) -> torch.Tensor:
    """The rows of step k for every world: the ready pose plus theta's offsets, eased in from its start over its
    duration (a cosine ramp) and held."""
    s = ((k - theta[:, 10]) / theta[:, 11].clamp(min=2.0)).clamp(0.0, 1.0)
    w = (0.5 - 0.5 * torch.cos(torch.pi * s))[:, None]
    rows = rest.expand(theta.shape[0], -1).clone()
    rows[:, WAIST] += w * theta[:, 0:3]
    rows[:, RARM] += w * theta[:, 3:10]
    return rows


def episode(tw: TT.TableTwin, theta, shots, rest, kp, kd, home) -> dict:
    n = theta.shape[0]
    tw.reset(pos=home)
    tw.launch(torch.arange(n, device=tw.dev), shots["p"], shots["v"], shots["w"], kind=TT.RALLY)
    hit = torch.zeros(n, dtype=torch.bool, device=tw.dev)
    landed = torch.zeros_like(hit)
    for k in range(K):
        tw.step(swing_rows(theta, rest, k), kp=kp, kd=kd)
        hit |= tw.hit_now
        landed |= tw.landed
    reward = landed.float() + 0.3 * (hit & ~landed).float() - 1.0 * tw.fallen.float()
    return {"reward": reward, "hit": hit, "landed": landed, "fallen": tw.fallen.clone()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--elite", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    dev = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    tw = TT.TableTwin(num_envs=a.envs, device=dev)
    sampler = TT.ShotSampler(device=dev, seed=a.seed, batch=max(256, min(4096, a.envs)))
    rest = torch.as_tensor(TT.READY_Q, dtype=torch.float32, device=tw.dev)
    kp, kd = tw.kp0.clone(), tw.kd0.clone()
    kp[:12], kd[:12] = 300.0, 6.0
    home = torch.tensor([float(TT.HOME[0]), float(TT.HOME[1]) - 0.35, float(tw.base_z)], device=tw.dev)
    mu = torch.tensor([0.0, 0.0, 0.0] + [0.0] * 7 + [25.0, 12.0], device=tw.dev)
    sd = torch.tensor([0.4, 0.1, 0.1] + [0.4] * 7 + [12.0, 6.0], device=tw.dev)
    lo = torch.tensor([-1.0, -0.3, -0.3] + [-1.5] * 7 + [0.0, 3.0], device=tw.dev)
    hi = torch.tensor([1.0, 0.3, 0.3] + [1.5] * 7 + [80.0, 40.0], device=tw.dev)
    t0 = time.time()
    pool = sampler.rally(2 * a.envs, **SHOTS)
    held = sampler.rally(a.envs, **SHOTS)
    t_shots = round(time.time() - t0, 1)
    print(json.dumps({"shots_s": t_shots}), flush=True)
    hist = []
    for it in range(a.iters):
        pick = torch.randperm(2 * a.envs, device=tw.dev)[:a.envs]
        shots = {k: x[pick] for k, x in pool.items()}
        theta = torch.maximum(torch.minimum(mu + sd * torch.randn(a.envs, 12, device=tw.dev), hi), lo)
        r = episode(tw, theta, shots, rest, kp, kd, home)
        ne = max(2, int(a.elite * a.envs))
        el = theta[r["reward"].argsort(descending=True)[:ne]]
        mu, sd = el.mean(0), el.std(0).clamp(min=torch.tensor([0.02] * 10 + [0.5, 0.5], device=tw.dev))
        row = {"iter": it, "hit": float(r["hit"].float().mean()), "landed": float(r["landed"].float().mean()),
               "fallen": float(r["fallen"].float().mean()),
               "elite_reward": float(r["reward"].sort(descending=True)[0][:ne].mean()),
               "s": round(time.time() - t0, 1)}
        hist.append(row)
        print(json.dumps(row), flush=True)
    # the mean swing on the held-out shots
    r = episode(tw, mu.expand(a.envs, -1), held, rest, kp, kd, home)
    final = {"mean_swing": [round(float(x), 4) for x in mu], "hit": float(r["hit"].float().mean()),
             "landed": float(r["landed"].float().mean()), "fallen": float(r["fallen"].float().mean()), "device": dev,
             "envs": a.envs, "iters": a.iters, "shots_s": t_shots, "seconds": round(time.time() - t0, 1)}
    print(json.dumps(final), flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump({"history": hist, "final": final}, open(os.path.join(a.out, "twin_swing_cem.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
