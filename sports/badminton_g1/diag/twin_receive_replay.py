"""G1TWIN (11-03): the serves of an official-world drill (diag/twin_receive_drill.py) replayed in the GPU twin with the
shuttle, the same policy (policy.npz), the same observation and rows (twin_receive_train.obs_actor / rows_of), the
robot placed where it stood at each serve, the shuttle launched from the state the drill's policy first saw: per serve,
does the twin give the same outcome as the official world (hit, good return)?

    /opt/train/bin/python diag/twin_receive_replay.py --policy policy.npz --drill D1.json D2.json ... --out O.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
for p in (HERE, os.path.join(SPORT, "seat"), SPORT, os.path.abspath(os.path.join(SPORT, "..", ".."))):
    if p not in sys.path:
        sys.path.insert(0, p)

import shuttle_gpu as SG  # noqa: E402  (torch first)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import twin_receive_train as RE  # noqa: E402


class TorchActor:
    def __init__(self, path, dev):
        z = np.load(path, allow_pickle=False)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        self.mean, self.std, self.eps = t(z["norm_mean"]), t(z["norm_std"]), float(z["norm_eps"])
        self.W, i = [], 0
        while f"W{i}" in z:
            self.W.append((t(z[f"W{i}"]), t(z[f"b{i}"])))
            i += 1

    def __call__(self, x):
        x = (x - self.mean) / (self.std + self.eps)
        for i, (W, b) in enumerate(self.W):
            x = x @ W.T + b
            if i + 1 < len(self.W):
                x = torch.nn.functional.elu(x)
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--drill", nargs="+", required=True)
    ap.add_argument("--settle", type=int, default=150)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    serves = []
    for f in a.drill:
        d = json.load(open(f))
        serves += [dict(s, src=os.path.basename(f)) for s in d["serves"] if "pelvis" in s]
    n = len(serves)
    tw = SG.ShuttleTwin(os.path.join(SPORT, "seat", "g1_badminton_robot_only.xml"),
                        os.path.join(SPORT, "seat", "g1_badminton_chain.json"), num_envs=n, device=a.device)
    dev = tw.dev
    pel = torch.tensor([s["pelvis"] for s in serves], dtype=torch.float32, device=dev)
    q = torch.tensor([s["quat"] for s in serves], dtype=torch.float32, device=dev)
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    tw.reset(pos=torch.stack([pel[:, 0], pel[:, 1], torch.full_like(pel[:, 0], float(tw.base_z))], -1), yaw=yaw)
    actor = TorchActor(a.policy, dev)
    kp, kd = tw.kp0.clone(), tw.kd0.clone()
    kp[:12], kd[:12] = RE.LEG_KP, RE.LEG_KD
    last = torch.zeros(n, len(RE.ACT_IDX), device=dev)
    rk_prev, _ = tw.racket()
    rk_vel = torch.zeros(n, 3, device=dev)
    through = torch.zeros(n, 3, device=dev)
    t_th = torch.zeros(n, device=dev)
    P = torch.tensor([s["p"] for s in serves], dtype=torch.float32, device=dev)
    V = torch.tensor([s["v"] for s in serves], dtype=torch.float32, device=dev)
    first = torch.zeros(n, dtype=torch.int32, device=dev)
    k_launch = None
    for k in range(a.settle + 300):
        if k == a.settle:
            tw.launch(torch.arange(n, device=dev), P, V)
            f = SG.fly(P, V, z_through=RE.CONTACT_Z)
            through, t_th = f["through"].float(), f["t_through"].float()
            k_launch = k
        st = tw.state()
        el = 0.0 if k_launch is None else (k - k_launch) * 0.01
        sd = {"root_quat": st["root_quat"], "root_ang_vel": st["root_ang_vel"], "root_pos": st["root_pos"],
              "joint_pos": st["joint_pos"], "joint_vel": st["joint_vel"], "rest": tw.rest, "racket_pos": rk_prev,
              "racket_vel": rk_vel, "shuttle_pos": tw.shuttle_pos, "shuttle_vel": tw.shuttle_vel,
              "mine": tw.live & tw.turn, "through": through,
              "t_through": torch.where(t_th > 0, t_th - el, torch.zeros_like(t_th))}
        with torch.no_grad():
            act = torch.clamp(actor(RE.obs_actor(sd, last)), -2.0, 2.0)
        last = act
        tw.step(RE.rows_of(act, tw.rest), kp=kp, kd=kd)
        c, _ = tw.racket()
        rk_vel = (c - rk_prev) / 0.01
        rk_prev = c
        if k_launch is not None:
            new = (first == 0) & (tw.event != SG.NONE)
            first = torch.where(new, tw.event, first)
            if bool((first != 0).all()):
                break
    hit = (first == SG.HIT).cpu().numpy()
    good = (tw.ret["good"] & (first == SG.HIT)).cpu().numpy()
    off = hit_o = np.array([bool(s["hit"]) for s in serves])
    good_o = np.array([bool(s.get("ret", {}).get("good")) for s in serves])
    del off
    out = {"n": n, "twin": {"hit": int(hit.sum()), "good": int(good.sum())},
           "official": {"hit": int(hit_o.sum()), "good": int(good_o.sum())},
           "agree": {"hit": float(np.mean(hit == hit_o)), "good": float(np.mean(good == good_o))},
           "table_hit": {"both": int((hit & hit_o).sum()), "twin_only": int((hit & ~hit_o).sum()),
                         "official_only": int((~hit & hit_o).sum()), "neither": int((~hit & ~hit_o).sum())},
           "table_good": {"both": int((good & good_o).sum()), "twin_only": int((good & ~good_o).sum()),
                          "official_only": int((~good & good_o).sum()), "neither": int((~good & ~good_o).sum())},
           "events_twin": {e: int((first.cpu().numpy() == i).sum()) for i, e in enumerate(SG.EVENTS)},
           "per_serve": [{"src": s["src"], "point": s["point"], "twin_hit": bool(hit[i]), "twin_good": bool(good[i]),
                          "off_hit": bool(hit_o[i]), "off_good": bool(good_o[i]),
                          "twin_event": SG.EVENTS[int(first[i])]} for i, s in enumerate(serves)]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "twin", "official", "agree", "table_hit", "table_good",
                                          "events_twin")}))


if __name__ == "__main__":
    main()
