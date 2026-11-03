"""PPO (Swift: actor-critic, Gaussian policy over [thrust, body rates]) on rlenv.Env, many envs on one GPU.

python ppo.py --bank bank.npz --out DIR [--envs 8192] [--iters 3000] [--init ckpt.pt] [--cfg JSON]
Writes DIR/log.jsonl (one line per iteration), DIR/last.pt, DIR/best.pt (by the evaluation score), DIR/policy_*.npz
(the actor + observation normalisation for numpy inference)."""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

import rlenv

if os.environ.get("PPTRAIN_ROCBLAS"):           # AMD MI210 (gfx90a): hipBLASLt fails there; rocBLAS (torch's "cublas")
    torch.backends.cuda.preferred_blas_library("cublas")


def mlp(i, hs, o, act=nn.ELU):
    layers, d = [], i
    for h in hs:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class AC(nn.Module):
    def __init__(self, od, ad=4, hs=(512, 256, 128)):
        super().__init__()
        self.pi = mlp(od, hs, ad)
        self.v = mlp(od, hs, 1)
        self.log_std = nn.Parameter(torch.full((ad,), -0.7))
        self.register_buffer("mu", torch.zeros(od))
        self.register_buffer("var", torch.ones(od))
        self.register_buffer("count", torch.tensor(1e-4))
        with torch.no_grad():
            self.pi[-1].weight.mul_(0.01)
            self.pi[-1].bias.zero_()

    def norm(self, o):
        return ((o - self.mu) / torch.sqrt(self.var + 1e-8)).clamp(-8, 8)

    def update_norm(self, o):
        b_mu, b_var, b_n = o.mean(0), o.var(0, unbiased=False), o.shape[0]
        d = b_mu - self.mu
        tot = self.count + b_n
        self.mu += d * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + d * d * self.count * b_n / tot) / tot
        self.count = tot

    def dist(self, on):
        return torch.distributions.Normal(self.pi(on), self.log_std.exp().expand(on.shape[0], -1))


def export_np(ac, path):
    sd = {k: v.detach().cpu().double().numpy() for k, v in ac.state_dict().items()}
    out = {"mu": sd["mu"], "var": sd["var"]}
    i = 0
    for k in sorted(k for k in sd if k.startswith("pi.") and k.endswith(".weight")):
        layer = k.split(".")[1]
        out[f"W{i}"], out[f"b{i}"] = sd[f"pi.{layer}.weight"], sd[f"pi.{layer}.bias"]
        i += 1
    out["n_layers"] = np.array(i)
    np.savez(path, **out)


@torch.no_grad()
def evaluate(ac, bank, dev, n=1024, other=0.0, seed=123, max_steps=1500, compile_=False, extra=None):
    """Deterministic (mean) actions, start-line races only, one race per env: finish rate, median time per level.
    extra: training cfg keys the evaluation keeps (PPTRAIN: the effect delay, the other drone's setup)."""
    env = rlenv.Env(bank, n, dev, cfg=dict(p_startline=1.0, p_other=other, max_steps=max_steps,
                                           level_p=(1 / 3, 1 / 3, 1 / 3), compile=compile_, **(extra or {})), seed=seed)
    o = env.observe()
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    res = {"fin": torch.zeros(n, dtype=torch.bool, device=dev), "t": torch.zeros(n, device=dev),
           "lv": env.b_lv[env.bi].clone(), "crash": torch.zeros(n, dtype=torch.bool, device=dev),
           "other_hit": torch.zeros(n, dtype=torch.bool, device=dev), "passed": torch.zeros(n, device=dev)}
    for _ in range(max_steps):
        a = ac.pi(ac.norm(o)).clamp(-1, 1)
        o, r, d, tr, of, info = env.step(a)
        new = d & ~done_once
        res["fin"] |= new & info["finished"]
        res["crash"] |= new & info["crash"]
        res["other_hit"] |= new & info["hit_other"]
        res["t"] = torch.where(new, info["t"].float(), res["t"])
        res["passed"] = torch.where(new, info["passed"].float(), res["passed"])
        done_once |= d
        if _ % 50 == 0 and bool(done_once.all()):
            break
    out = {}
    for L in (1, 2, 3):
        m = res["lv"] == L
        f = res["fin"] & m
        out[f"L{L}_fin"] = round(float(f.sum()) / max(1, int(m.sum())), 3)
        out[f"L{L}_t"] = round(float(res["t"][f].median()), 2) if bool(f.any()) else None
        out[f"L{L}_crash"] = round(float((res["crash"] & m).sum()) / max(1, int(m.sum())), 3)
    out["other_hit"] = round(float(res["other_hit"].float().mean()), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--reset_std", type=float, default=None)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_other", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=100.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--std_max", type=float, default=0.5, help="PPTRAIN: the policy std's upper bound")
    ap.add_argument("--it0", type=int, default=0, help="PPTRAIN: the iteration number of this segment's first iteration "
                    "(a run continued from its last.pt in segments)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    bank = dict(np.load(args.bank))
    env = rlenv.Env(bank, args.envs, dev, cfg=json.loads(args.cfg), seed=args.seed)
    ac = AC(rlenv.OBS_DIM).to(dev)
    if args.init:
        ac.load_state_dict(torch.load(args.init, map_location=dev)["model"])
        if args.reset_std:
            with torch.no_grad():
                ac.log_std.fill_(math.log(args.reset_std))
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    lr = args.lr
    N, T = args.envs, args.T
    o = env.observe()
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    best = -1e9
    if os.path.exists(os.path.join(args.out, "best.pt")):      # a continued run keeps its best so far
        ev0 = torch.load(os.path.join(args.out, "best.pt"), map_location="cpu").get("eval") or {}
        if all(f"L{L}_fin" in ev0 for L in (1, 2, 3)):
            best = sum(ev0[f"L{L}_fin"] for L in (1, 2, 3)) - 0.01 * sum(ev0[f"L{L}_t"] or 180 for L in (1, 2, 3))
    t_start = time.time()
    steps_total = 0
    ep = {"ret": [], "len": [], "fin": [], "crash": [], "sl_t": [], "hit_other": []}
    for it in range(args.it0, args.it0 + args.iters):
        t0 = time.time()
        buf_o = torch.zeros(T, N, rlenv.OBS_DIM, device=dev)
        buf_a = torch.zeros(T, N, 4, device=dev)
        buf_lp = torch.zeros(T, N, device=dev)
        buf_r = torch.zeros(T, N, device=dev)
        buf_d = torch.zeros(T, N, device=dev)
        buf_v = torch.zeros(T + 1, N, device=dev)
        with torch.no_grad():
            for t in range(T):
                ac.update_norm(o) if it < 2000 else None   # PPTRAIN: it counts across segments
                on = ac.norm(o)
                dist = ac.dist(on)
                a = dist.sample()
                buf_o[t], buf_a[t], buf_lp[t] = o, a, dist.log_prob(a).sum(-1)
                buf_v[t] = ac.v(on)[:, 0]
                o, r, d, tr, of, info = env.step(a)
                if of is not None:
                    vb = ac.v(ac.norm(of))[:, 0]
                    r = torch.where(tr, r + args.gamma * vb, r)
                buf_r[t], buf_d[t] = r, d.float()
                if bool(d.any()):
                    ep["ret"] += info["ret"][d].tolist()
                    ep["len"] += info["length"][d].tolist()
                    ep["fin"] += info["finished"][d].float().tolist()
                    ep["crash"] += info["crash"][d].float().tolist()
                    ep["hit_other"] += info["hit_other"][d].float().tolist()
                    m = d & info["finished"] & info["startline"]
                    ep["sl_t"] += info["t"][m].tolist()
            buf_v[T] = ac.v(ac.norm(o))[:, 0]
            t_roll = time.time() - t0
            adv = torch.zeros(T, N, device=dev)
            g = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nd = 1.0 - buf_d[t]
                delta = buf_r[t] + args.gamma * buf_v[t + 1] * nd - buf_v[t]
                g = delta + args.gamma * args.lam * nd * g
                adv[t] = g
            ret = adv + buf_v[:T]
        steps_total += T * N
        bo, ba, blp = buf_o.flatten(0, 1), buf_a.flatten(0, 1), buf_lp.flatten(0, 1)
        badv, bret, bv = adv.flatten(), ret.flatten(), buf_v[:T].flatten()
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        M = bo.shape[0]
        mbs = M // args.mb
        stats = {"kl": 0.0, "pl": 0.0, "vl": 0.0}
        for e in range(args.epochs):
            perm = torch.randperm(M, device=dev)
            for k in range(args.mb):
                idx = perm[k * mbs:(k + 1) * mbs]
                on = ac.norm(bo[idx])
                dist = ac.dist(on)
                lp = dist.log_prob(ba[idx]).sum(-1)
                ratio = (lp - blp[idx]).exp()
                pl = -torch.min(ratio * badv[idx], ratio.clamp(0.8, 1.2) * badv[idx]).mean()
                v = ac.v(on)[:, 0]
                vc = bv[idx] + (v - bv[idx]).clamp(-0.2, 0.2)
                vl = torch.max((v - bret[idx]) ** 2, (vc - bret[idx]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pl + 1.0 * vl - args.ent * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                with torch.no_grad():                    # PPTRAIN: an entropy bonus once drove the throttle std past 1
                    ac.log_std.clamp_(max=math.log(args.std_max))
                with torch.no_grad():
                    kl = (blp[idx] - lp).mean().item()
                    kl = float(((ratio - 1) - (lp - blp[idx])).mean())
                if kl > 2 * args.kl:
                    lr = max(1e-5, lr / 1.5)
                elif kl < args.kl / 2:
                    lr = min(1e-3, lr * 1.5)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                stats["kl"] += kl / (args.epochs * args.mb)
                stats["pl"] += pl.item() / (args.epochs * args.mb)
                stats["vl"] += vl.item() / (args.epochs * args.mb)
        row = dict(it=it, steps=steps_total, sps=round(T * N / (time.time() - t0)), lr=lr, t_roll=round(t_roll, 2),
                   t_it=round(time.time() - t0, 2), wall=round(time.time() - t_start),
                   std=[round(x, 3) for x in ac.log_std.exp().tolist()], **{k: round(v, 5) for k, v in stats.items()})
        if ep["ret"]:
            row.update(ep_ret=round(float(np.mean(ep["ret"])), 2), ep_len=round(float(np.mean(ep["len"])), 1),
                       fin=round(float(np.mean(ep["fin"])), 3), crash=round(float(np.mean(ep["crash"])), 3),
                       hit_other=round(float(np.mean(ep["hit_other"])), 3), n_ep=len(ep["ret"]),
                       sl_t=round(float(np.median(ep["sl_t"])), 2) if ep["sl_t"] else None)
            ep = {k: [] for k in ep}
        if it % args.eval_every == 0 or it == args.it0 + args.iters - 1:
            te = time.time()
            keep = {k: env.cfg[k] for k in ("delay_p", "fault_aware", "other_r", "other_v", "other_ds", "other_stop",
                                            "other_crash") if k in env.cfg}
            ev = evaluate(ac, bank, dev, other=args.eval_other, compile_=env.cfg.get("compile", False), extra=keep)
            row["t_eval"] = round(time.time() - te, 1)
            row["eval"] = ev
            score = sum(ev[f"L{L}_fin"] for L in (1, 2, 3)) - 0.01 * sum(ev[f"L{L}_t"] or 180 for L in (1, 2, 3))
            ck = {"model": ac.state_dict(), "it": it, "eval": ev, "args": vars(args)}
            torch.save(ck, os.path.join(args.out, "last.pt"))
            if score > best:
                best = score
                torch.save(ck, os.path.join(args.out, "best.pt"))
                export_np(ac, os.path.join(args.out, "policy_best.npz"))
            export_np(ac, os.path.join(args.out, f"policy_{it:05d}.npz"))
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 10 == 0:
            print(json.dumps(row), flush=True)
        if time.time() - t_start > args.hours * 3600:
            ck = {"model": ac.state_dict(), "it": it, "eval": row.get("eval"), "args": vars(args)}
            torch.save(ck, os.path.join(args.out, "last.pt"))      # PPTRAIN: the next segment continues from here
            break


if __name__ == "__main__":
    main()
