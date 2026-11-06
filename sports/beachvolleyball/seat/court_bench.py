"""Throughput of the court twin (seat/court_gpu.py CourtTwin): four G1s, the net, the sand, the referee, with and
without the ball (ball_gpu.BallPhysics): world control steps (10 ms) per second, after warm-up; rallies from services
(the server holding the ball still on its palm, the other three robots' arms on sines).

    /opt/train/bin/python seat/court_bench.py --envs 1024 2048 4096 --steps 300 --out bench.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for _p in (SPORT, ROOT, HERE, os.path.join(ROOT, "framework")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def bench(n: int, steps: int, ball: bool, device: str = "cuda:0") -> dict:
    import court_gpu as CG
    import torch
    from bodies.gpu.chain import Chain
    c = Chain.from_json(os.path.join(HERE, "g1_chain.json"))
    t0 = time.time()
    tw = CG.CourtTwin(os.path.join(HERE, "g1_court_twin.xml"), c, num_envs=n, device=device, ball=ball)
    tw.reset()
    tw.next_rally()
    build = time.time() - t0
    ph = torch.rand(n, CG.R, 14, device=device) * 2 * math.pi
    base = tw.row.view(n, CG.R, CG.NJ).clone()           # the placement poses (the server's arms holding the ball)
    points = 0

    def rows(k):
        r = base.clone()
        wave = 0.3 * torch.sin(2 * math.pi * 0.8 * k * c.control_dt + ph)
        srv = torch.nn.functional.one_hot(tw.server.long(), CG.R).bool()             # the server holds still
        r[..., CG.ARM] += torch.where(srv[..., None], torch.zeros_like(wave), wave)
        return r

    for k in range(20):                                   # warm-up (the CUDA graph, the kernels)
        tw.step(rows(k))
    torch.cuda.synchronize()
    t1 = time.time()
    for k in range(20, 20 + steps):
        tw.step(rows(k))
        points += int(tw.point_now.sum())
        done = tw.point_now | tw.set_over
        if bool(done.any()):
            ids = done.nonzero().flatten()
            tw.next_rally(ids)
            base[ids] = tw.row.view(n, CG.R, CG.NJ)[ids]
    torch.cuda.synchronize()
    dt = time.time() - t1
    return {"envs": n, "ball": ball, "steps": steps, "seconds": round(dt, 2), "build_s": round(build, 1),
            "world_steps_per_s": round(n * steps / dt), "game_s_per_s": round(n * steps * c.control_dt / dt, 1),
            "points": points, "gpu": torch.cuda.get_device_name(0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--no-ball", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = []
    for n in a.envs:
        for ball in ([False] if a.no_ball else [True, False]):
            r = bench(n, a.steps, ball)
            print(json.dumps(r), flush=True)
            out.append(r)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
