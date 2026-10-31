"""PPO for the soccer_hsl learned team plan (rl_team.py: skills of the two field robots over the platform's walking
policy and in-walk kick) in the real soccer_hsl World (3 v 3, HSL rules, soccer-rc-7). Adapted from the joint-level
opponent's strategy-layer trainer (the same CPU-world PPO; the L4 candidate's strategy layer is trained with the joint team's skills).

python train_team.py OUT --workers 60 --hours 1 [--init ckpt.pt] [--mix JSON] [--pass_bonus 0.05]
Workers: one soccer.World each (CPU, 1 thread); learner: torch CPU. League: official L1-L3 (camera), the truth
reference (all chase), 2kwf, snapshots of itself. Rewards: goals +-1, the ball's progress 0.3 dx / 7 m in open play,
falls -0.02, removals -0.15, a completed pass +pass_bonus (the receiver is the next robot to touch the ball), an
intercepted pass -pass_bonus / 2.
"""
import argparse, json, os, sys, time, math
import multiprocessing as mp
import numpy as np

SOCCER = os.environ.get("SOCCER_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))), "sports", "soccer_hsl"))
sys.path.insert(0, os.path.dirname(os.path.dirname(SOCCER)))
sys.path.insert(0, SOCCER)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class NPActor:
    def __init__(self, wd):
        self.mu, self.sd = wd["obs_mu"].astype(np.float64), wd["obs_sd"].astype(np.float64)
        n = int(wd["n_layers"])
        self.W = [wd[f"W{i}"].astype(np.float64) for i in range(n)]
        self.b = [wd[f"b{i}"].astype(np.float64) for i in range(n)]

    def logits(self, obs):
        x = np.clip((np.asarray(obs, np.float64) - self.mu) / self.sd, -10, 10)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
        return x


class NPMlp:
    def __init__(self, Ws, bs):
        self.W, self.b = Ws, bs

    def __call__(self, x):
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
        return x


def worker(idx, conn, seed0, T):
    os.environ["OMP_NUM_THREADS"] = "1"
    import soccer as S
    import rl_team as RJ
    K = RJ.K
    rng = np.random.default_rng(seed0 * 1000 + idx)
    actor = critic = None
    mu = sd = None
    pool = []
    state = {}
    ep = None

    def snap_policy(pa, greedy):
        def pol(obs):
            lg = pa.logits(obs).reshape(2, K)
            if greedy:
                return [int(i) for i in np.argmax(lg, 1)]
            p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            return [int(rng.choice(K, p=p[i])) for i in range(2)]
        return pol

    def new_episode():
        nonlocal ep
        mix = state.get("mix", {"3": .25, "2": .1, "1": .05, "reference": .25, "2kwf": .1, "snap": .25})
        if not pool:
            mix = {k: v for k, v in mix.items() if k != "snap"}
        names = list(mix); pr = np.array([mix[k] for k in names]); pr /= pr.sum()
        oname = str(rng.choice(names, p=pr))
        seed = int(rng.integers(1, 10 ** 9)); first = "A" if rng.random() < 0.5 else "B"
        lt = "A" if rng.random() < 0.5 else "B"; ot = S.OTHER[lt]
        olv = "reference" if oname in ("plain", "snap") else (int(oname) if oname.isdigit() else oname)
        w = S.World(scripted={lt: "reference", ot: olv}, seed=seed, first_kickoff=first)
        if oname == "snap":
            j = len(pool) - 1 - min(int(rng.exponential(3.0)), len(pool) - 1)
            oc = RJ.TeamCoach(ot)
            sp = snap_policy(NPActor(pool[j][1]), rng.random() < 0.5)
            oc.policy = lambda obs, mask=None: sp(obs)
            w.coaches[ot] = oc
            oc.reset()
        me = RJ.TeamCoach(lt)
        w.coaches[lt] = me
        me.reset()
        me.skills = list(RJ.DEFAULT_SKILLS)
        ep = dict(w=w, lt=lt, ot=ot, me=me, opp=oname, pend=0.0, npass=0, touches=[], last={r: w.ball_contact[r] for r in S.ROBOTS},
                  pstat=[0, 0, 0, 0])   # passes commanded, struck, completed, intercepted
    new_episode()

    def step_world(w, lt):
        w.advance()
        last, tch = ep["last"], ep["touches"]
        for r in S.ROBOTS:
            if w.ball_contact[r] != last[r]:
                last[r] = w.ball_contact[r]
                if not tch or tch[-1][1] != r:
                    tch.append((w.k, r))
        del tch[:-40]
        # pass outcomes: commanded passes -> the passer's touch (strike) -> the next other robot's touch
        bonus = 0.0
        me_ = ep["me"]
        while ep["npass"] < len(me_.passes):
            ep["pstat"][0] += 1
            k0, r, m, _ = me_.passes[ep["npass"]]
            ep.setdefault("open", []).append(dict(k=k0, r=r, m=m, ks=None))
            ep["npass"] += 1
        keep = []
        for pp in ep.get("open", []):
            if pp["ks"] is None:
                st = next((t for t in tch if t[0] >= pp["k"] and t[1] == pp["r"]), None)
                if st is not None:
                    pp["ks"] = st[0]; ep["pstat"][1] += 1
                    pp["b0"] = S.to_team(lt, w.ball_xy()).copy()
                elif w.k - pp["k"] > 150:
                    continue
            if pp["ks"] is not None:
                nx = next((t for t in tch if t[0] > pp["ks"] and t[1] != pp["r"]), None)
                if nx is None:
                    if w.k - pp["ks"] > 250:
                        continue
                elif nx[1] == pp["m"]:
                    ep["pstat"][2] += 1
                    b1 = S.to_team(lt, w.ball_xy())
                    # the bonus only for a real pass: at least PASS_MIN_M long, not backward by more than 1 m, at most
                    # PASS_CAP bonuses a match (a pass between two robots side by side earns nothing)
                    if float(np.hypot(*(b1 - pp["b0"]))) >= state.get("pass_min_m", 2.5) and b1[0] - pp["b0"][0] > -1.0 \
                            and ep.setdefault("nbonus", 0) < state.get("pass_cap", 6):
                        ep["nbonus"] += 1
                        bonus += state.get("pass_bonus", 0.05)
                    continue
                elif nx[1][0] != lt:
                    ep["pstat"][3] += 1; bonus -= 0.5 * state.get("pass_bonus", 0.05); continue
                else:
                    continue
            keep.append(pp)
        ep["open"] = keep
        return bonus

    def counts(w, team):
        st = w.stats
        return (sum(st[r]["falls"] for r in S.TEAM_ROBOTS[team]), sum(st[r]["penalties"] for r in S.TEAM_ROBOTS[team]))

    while True:
        msg = conn.recv()
        if msg is None:
            return
        if "weights" in msg:
            wd = msg["weights"]
            mu, sd = wd["obs_mu"], wd["obs_sd"]
            actor = NPMlp([wd[f"W{i}"] for i in range(3)], [wd[f"b{i}"] for i in range(3)])
            critic = NPMlp([wd[f"cW{i}"] for i in range(3)], [wd[f"cb{i}"] for i in range(3)])
        if "pool" in msg:
            pool = msg["pool"]
        state.update(msg.get("state", {}))
        O, A, LP, V, R, D, OBSRAW = [], [], [], [], [], [], []
        finished = []
        while len(O) < T:
            w, lt, ot = ep["w"], ep["lt"], ep["ot"]
            if w.done or w.k > 90000:
                if R:
                    R[-1] += ep["pend"]; D[-1] = 1.0
                finished.append(dict(opp=ep["opp"], gf=w.score[lt], ga=w.score[ot], won=int(w.winner == lt),
                                     pso=int(w.pso is not None), steps=w.k, passes=ep["pstat"][0],
                                     struck=ep["pstat"][1], complete=ep["pstat"][2], intercepted=ep["pstat"][3]))
                new_episode()
                continue
            if w.stopped:
                w.resume()
                continue
            me = ep["me"]
            if w.k % RJ.DECIDE_EVERY or not RJ.open_play(w, lt):
                sc0 = (w.score[lt], w.score[ot])
                b_ = step_world(w, lt)
                ep["pend"] += (w.score[lt] - sc0[0]) - (w.score[ot] - sc0[1]) + b_
                continue
            tr = w.truth(lt)
            me._update_order(tr, w.k)
            obs = RJ.plan_obs(w, lt, tr, me.order, me.skills)
            x = np.clip((obs - mu) / sd, -10, 10).astype(np.float32)
            lg = actor(x).reshape(2, K)
            p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            a = [int(rng.choice(K, p=p[i])) for i in range(2)]
            lp = float(sum(math.log(max(p[i, a[i]], 1e-12)) for i in range(2)))
            v = float(critic(x)[0])
            me.skills = a
            sc0 = (w.score[lt], w.score[ot]); f0 = counts(w, lt); ki0 = w.kickoff_index
            bx0 = S.to_team(lt, w.ball_xy())[0]
            bon = 0.0
            for _ in range(RJ.DECIDE_EVERY):
                if w.done or w.stopped:
                    break
                bon += step_world(w, lt)
            r = (w.score[lt] - sc0[0]) - (w.score[ot] - sc0[1]) + ep["pend"] + bon
            ep["pend"] = 0.0
            f1 = counts(w, lt)
            r -= state.get("fall_pen", 0.02) * (f1[0] - f0[0]) + state.get("pen_pen", 0.15) * (f1[1] - f0[1])
            if w.kickoff_index == ki0 and not w.stopped and RJ.open_play(w, lt):
                r += 0.3 * (S.to_team(lt, w.ball_xy())[0] - bx0) / 7.0
            O.append(x); A.append(a); LP.append(lp); V.append(v); R.append(r); D.append(0.0); OBSRAW.append(obs)
        w, lt = ep["w"], ep["lt"]
        if w.done:
            last_v = 0.0
        else:
            me = ep["me"]
            tr_ = w.truth(lt)
            me._update_order(tr_, w.k)
            obs = RJ.plan_obs(w, lt, tr_, me.order, me.skills)
            last_v = float(critic(np.clip((obs - mu) / sd, -10, 10).astype(np.float32))[0])
        conn.send(dict(O=np.array(O), A=np.array(A), LP=np.array(LP), V=np.array(V), R=np.array(R), D=np.array(D),
                       RAW=np.array(OBSRAW), last_v=last_v, finished=finished))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=10 ** 9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--snap_every", type=int, default=25)
    ap.add_argument("--pool_after", type=int, default=50)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--init", default=None)
    ap.add_argument("--pool_files", default="")
    ap.add_argument("--mix", default="")
    ap.add_argument("--init_bias", type=float, default=1.5)
    ap.add_argument("--p_l2", type=float, default=0.25)
    ap.add_argument("--p_pool", type=float, default=0.5)
    ap.add_argument("--fall_pen", type=float, default=0.02)
    ap.add_argument("--pen_pen", type=float, default=0.15)
    ap.add_argument("--pass_bonus", type=float, default=0.05)
    ap.add_argument("--pass_min_m", type=float, default=2.5)
    ap.add_argument("--pass_cap", type=int, default=6)
    a = ap.parse_args()
    import torch
    import torch.nn as nn
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    import rl_team as RO
    D, K, H = RO.OBS_DIM, RO.K, a.hid
    os.makedirs(a.out, exist_ok=True)

    def mlp(o):
        return nn.Sequential(nn.Linear(D, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh(), nn.Linear(H, o))
    actor, critic = mlp(2 * K), mlp(1)
    with torch.no_grad():
        actor[-1].weight.mul_(0.01)
        actor[-1].bias.zero_()
        actor[-1].bias[RO.DEFAULT_SKILLS[0]] = a.init_bias   # start at the tuned plan (lead rush, other mid)
        actor[-1].bias[K + RO.DEFAULT_SKILLS[1]] = a.init_bias
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=a.lr, eps=1e-5)
    mu, var, cnt = np.zeros(D), np.ones(D), 1e-4
    it0 = 0
    pool = []
    if a.init:
        ck = torch.load(a.init, weights_only=False)
        actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"])
        mu, var, cnt = ck["mu"], ck["var"], ck["cnt"]
        pool = ck.get("pool", [])
    for f_ in filter(None, a.pool_files.split(",")):
        z_ = dict(np.load(f_)); pool.insert(0, (-1, {k_: v_ for k_, v_ in z_.items() if k_ != "version"}))
    mu[RO.OBS_DIM - 7:] = mu[RO.OBS_DIM - 7:]

    def weights():
        sd = np.sqrt(var) + 1e-3
        wd = dict(obs_mu=mu.astype(np.float32), obs_sd=sd.astype(np.float32), n_layers=np.array(3))
        for i, j in enumerate((0, 2, 4)):
            wd[f"W{i}"] = actor[j].weight.detach().numpy().T.copy()
            wd[f"b{i}"] = actor[j].bias.detach().numpy().copy()
            wd[f"cW{i}"] = critic[j].weight.detach().numpy().T.copy()
            wd[f"cb{i}"] = critic[j].bias.detach().numpy().copy()
        return wd

    ctx = mp.get_context("fork")
    conns, procs = [], []
    for i in range(a.workers):
        p_, c_ = ctx.Pipe()
        pr = ctx.Process(target=worker, args=(i, c_, a.seed, a.T), daemon=True)
        pr.start(); conns.append(p_); procs.append(pr)
    t_start = time.time()
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    recent = []
    it = it0
    while time.time() - t_start < a.hours * 3600 and it < a.iters:
        t0 = time.time()
        wd = weights()
        st = dict(p_pool=a.p_pool if pool else 0.0, p_l2=a.p_l2, fall_pen=a.fall_pen, pen_pen=a.pen_pen,
                  pass_bonus=a.pass_bonus, pass_min_m=a.pass_min_m, pass_cap=a.pass_cap)
        if a.mix:
            st["mix"] = json.loads(a.mix)
        for c in conns:
            msg = dict(weights=wd, state=st)
            if it % 5 == 0:
                msg["pool"] = pool
            c.send(msg)
        res = [c.recv() for c in conns]
        t1 = time.time()
        # GAE per worker
        O, A, LP, RET, ADV = [], [], [], [], []
        for r in res:
            n = len(r["R"]); adv = np.zeros(n); last = 0.0
            for t in reversed(range(n)):
                nv = r["last_v"] if t == n - 1 else r["V"][t + 1]
                nd = 1.0 - r["D"][t]
                delta = r["R"][t] + a.gamma * nv * nd - r["V"][t]
                last = delta + a.gamma * a.lam * nd * last
                adv[t] = last
            O.append(r["O"]); A.append(r["A"]); LP.append(r["LP"]); ADV.append(adv); RET.append(adv + r["V"])
            for f in r["finished"]:
                f["it"] = it
                recent.append(f)
        raw = np.concatenate([r["RAW"] for r in res])
        bm, bv, bn = raw.mean(0), raw.var(0), len(raw)
        dlt = bm - mu; tot = cnt + bn
        mu = mu + dlt * bn / tot
        var = (var * cnt + bv * bn + dlt ** 2 * cnt * bn / tot) / tot
        cnt = tot
        O = torch.tensor(np.concatenate(O), dtype=torch.float32)
        A = torch.tensor(np.concatenate(A), dtype=torch.long)
        LP = torch.tensor(np.concatenate(LP), dtype=torch.float32)
        ADV = torch.tensor(np.concatenate(ADV), dtype=torch.float32)
        RET = torch.tensor(np.concatenate(RET), dtype=torch.float32)
        ADVn = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        N = len(O); mb = max(512, N // 8)
        stats = []
        for ep_ in range(4):
            perm = torch.randperm(N)
            for s in range(0, N, mb):
                ix = perm[s:s + mb]
                lg = actor(O[ix]).view(-1, 2, K)
                logp = torch.log_softmax(lg, -1)
                lpa = logp.gather(2, A[ix].unsqueeze(-1)).squeeze(-1).sum(1)
                ent = -(logp.exp() * logp).sum(-1).sum(1).mean()
                ratio = torch.exp(lpa - LP[ix])
                s1 = ratio * ADVn[ix]; s2 = torch.clamp(ratio, 0.8, 1.2) * ADVn[ix]
                pl = -torch.min(s1, s2).mean()
                v = critic(O[ix]).squeeze(-1)
                vl = ((v - RET[ix]) ** 2).mean()
                loss = pl + 0.5 * vl - a.ent * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                opt.step()
                stats.append((float(pl), float(vl), float(ent), float(((ratio - 1).abs() > 0.2).float().mean())))
        it += 1
        recent = recent[-600:]
        summ = {}
        for f in recent[-400:]:
            s_ = summ.setdefault(f["opp"][:4] if f["opp"].startswith("snap") else f["opp"], [0, 0, 0, 0, 0, 0, 0])
            s_[0] += 1; s_[1] += f["won"]; s_[2] += f["gf"]; s_[3] += f["ga"]
            s_[4] += f["struck"]; s_[5] += f["complete"]; s_[6] += f["intercepted"]
        summ2 = {}
        for f in recent[-150:]:
            s_ = summ2.setdefault(f["opp"][:4] if f["opp"].startswith("snap") else f["opp"], [0, 0, 0, 0])
            s_[0] += 1; s_[1] += f["won"]; s_[2] += f["gf"]; s_[3] += f["ga"]
        pm = np.mean(np.array(stats), 0)
        rec = dict(it=it, t=round(time.time() - t_start), samples=int(N), roll_s=round(t1 - t0, 1),
                   upd_s=round(time.time() - t1, 1), rew_mean=float(np.mean(np.concatenate([r["R"] for r in res]))),
                   pl=pm[0], vl=pm[1], ent=pm[2], clip=pm[3], episodes=len(recent), pool=len(pool),
                   vs={k: dict(n=v[0], win=round(v[1] / v[0], 3), gf=round(v[2] / v[0], 2), ga=round(v[3] / v[0], 2),
                               pass_struck=round(v[4] / v[0], 1), pass_ok=round(v[5] / v[0], 1),
                               pass_int=round(v[6] / v[0], 1))
                       for k, v in summ.items()},
                   vs150={k: dict(n=v[0], win=round(v[1] / v[0], 3), gd=round((v[2] - v[3]) / v[0], 2))
                          for k, v in summ2.items()},
                   skills=np.bincount(A.numpy().reshape(-1), minlength=K).tolist())
        log.write(json.dumps(rec) + "\n"); log.flush()
        if it % 10 == 0 or it == 1:
            print(json.dumps(rec), flush=True)
            torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), mu=mu, var=var, cnt=cnt, it=it,
                            pool=pool), os.path.join(a.out, "last.pt"))
            np.savez(os.path.join(a.out, f"actor_it{it:05d}.npz"), version=f"{os.path.basename(a.out)}-it{it}",
                     **{k: v for k, v in weights().items() if not k.startswith("c")})
        if it >= a.pool_after and it % a.snap_every == 0:
            pool.append((it, {k: v for k, v in weights().items() if not k.startswith("c")}))
            pool = pool[-12:]
    for c in conns:
        c.send(None)
    torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), mu=mu, var=var, cnt=cnt, it=it, pool=pool),
               os.path.join(a.out, "last.pt"))
    np.savez(os.path.join(a.out, "actor_final.npz"), version=f"{os.path.basename(a.out)}-it{it}",
             **{k: v for k, v in weights().items() if not k.startswith("c")})


if __name__ == "__main__":
    main()
