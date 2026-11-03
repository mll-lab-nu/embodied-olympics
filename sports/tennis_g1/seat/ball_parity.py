"""Parity of the twin's ball, racket, touches and rules (seat/ball_gpu.py) with the match's own code (sim/g1world.py,
sim/ball.py, sim/referee.py on MuJoCo 3.3.7), the same initial conditions, many samples. Four trials:

  flight   incoming balls (BallSampler: services and rally shots, with spin; and balls aimed at the net cord) flown in
           the twin's worlds (the robot far away) and by ball.py's own step (ball_advance): every event (bounce, cord,
           net) and its physics step, and the ball's position;
  contact  the G1 standing at a spot near its baseline (legs on a stiff row), a random swing of the waist and the right
           arm (the same rows on both sides), a ball launched to meet the strings near their centre (aimed on a dry
           run of the twin; offsets out to beyond the rim), with spin: the twin (BallTwin) against the match's world
           (g1world.World with one robot, nothing given, MuJoCo 3.3.7): the first event (hit, frame, body, handle,
           bounce, net touch or none) and its time, at a hit the contact point, the off-centre measure, the effective
           mass, the racket's velocity, the ball's velocity and spin out, its first bounce and whether it is in; the
           recoil (the racket's velocity change from the hit's reaction, against the same swing without a ball);
  touch    balls held at random points around the robot's body: the twin's distance sensors against the match's
           mj_geomDistance on the same posture (the match's MuJoCo 3.3.7);
  rules    random sequences of ball events (services of either side, rallies, cord, net, body, frame, net touches,
           time passing) fed to the twin's Rules and to the match's referee.Game: the first decision (point and its
           loser, fault and its code, let, dropped toss) and the state after each event.
The joint sensors are off on both sides (the strict trial; --sensing keeps the match's joint noise on both, which then
draw different samples).

    /opt/train/bin/python seat/ball_parity.py --n 512 --device cuda --out report.json     (RO_MATCH_PYTHON: the
                                                                                           match's python3, MuJoCo 3.3.7)
The match's side runs in a subprocess with the match's Python (--cpu-side), in parallel processes (--procs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for _p in (os.path.join(SPORT, "sim"), SPORT, ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODEL = os.path.join(HERE, "g1_tennis_robot_only.xml")
CHAIN = os.path.join(HERE, "g1_tennis_chain.json")
K_STEPS = 60                                       # control steps per contact sample (0.6 s)
LEG_KP, LEG_KD = 400.0, 8.0                        # the stiff stand (the sport's GPU kit note)
WAIST, RARM = slice(12, 15), slice(22, 29)
KINDS = ("none", "bounce", "cord", "net", "hit", "frame", "racket_handle", "body", "net_touch")
TOL = {"flight_pos_m": 1e-9, "flight_event_agree": 1.0, "hit_agree": 0.95, "first_event_agree": 0.95,
       "vout_median_ms": 0.05, "vout_p95_ms": 0.5, "good_agree": 0.95, "touch_agree": 0.99, "rules_agree": 1.0}


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


def gains(kp0, kd0):
    kp, kd = np.array(kp0, float), np.array(kd0, float)
    kp[:12], kd[:12] = LEG_KP, LEG_KD
    return kp, kd


# ------------------------------------------------------------------------------------------------ flight
def flight_twin(n: int, seed: int, device: str, steps: int = 300) -> dict:
    import torch
    import ball_gpu as BG
    import court as CO
    sm = BG.BallSampler(device=device, seed=seed)
    s = sm.sample(n - n // 4, serve_share=0.4)
    rng = np.random.default_rng(seed + 1)
    k = n // 4                                       # balls aimed at the net cord
    pc = np.stack([rng.uniform(-3, 3, k), rng.uniform(0.05, 0.5, k), CO.NET_H + rng.uniform(-0.06, 0.08, k)], -1)
    vc = np.stack([rng.uniform(-1, 1, k), -rng.uniform(3, 15, k), rng.uniform(-2, 2, k)], -1)
    wc = rng.uniform(-150, 150, (k, 3))
    dev = torch.device(device)
    P = torch.cat([s["p"], torch.as_tensor(pc, device=dev)])
    V = torch.cat([s["v"], torch.as_tensor(vc, device=dev)])
    W = torch.cat([s["w"], torch.as_tensor(wc, device=dev)])
    tw = BG.BallTwin(MODEL, CHAIN, num_envs=n, device=device, body_touch=False, rules=False)
    tw.reset(pos=torch.tensor([30.0, -30.0, tw.base_z], device=tw.dev), yaw=BG.FACE)    # the robot far away
    tw.launch(torch.arange(n, device=tw.dev), P, V, W)
    ev = [[] for _ in range(n)]
    rows = tw.rest.expand(n, -1)
    for _ in range(steps):                         # the last event of each kind per control step
        tw.step(rows)
        K = tw.events["kind"].cpu().numpy()
        for kind, key in ((1, "bounce"), (2, "cord"), (3, "net")):
            for i in np.flatnonzero(K[:, kind]):
                ev[i].append([kind, int(tw.k[i]) - 1, *tw.events[key][i].double().cpu().numpy().tolist()])
        if not bool((tw.ball_mode == BG.LIVE).any()):
            break
    return {"p": P.double().cpu().numpy(), "v": V.double().cpu().numpy(), "w": W.double().cpu().numpy(), "ev": ev,
            "end_p": tw.ball_p.double().cpu().numpy(), "steps": int(tw.k[0])}


def flight_cpu(F: dict) -> dict:
    import ball as BL
    out = []
    for i in range(len(F["p"])):
        s = (tuple(F["p"][i]), tuple(F["v"][i]), tuple(F["w"][i]))
        ev, dead = [], False
        for k in range(int(F["steps"])):
            for _ in range(10):
                if dead:
                    break
                q, v, w, e = BL.ball_advance(*s)
                s = (q, v, w)
                if e is not None:
                    ev.append([{"bounce": 1, "cord": 2, "net": 3}[e[0]], k, float(e[1]), float(e[2])])
                    dead = e[0] == "net"
        out.append({"ev": ev, "end_p": list(s[0])})
    return {"res": out}


def compare_flight(F: dict, Fc: dict) -> dict:
    n = len(Fc["res"])
    agree, worst, nev = 0, 0.0, 0
    for i in range(n):
        g, c = F["ev"][i], Fc["res"][i]["ev"]
        # the twin reports the last event of each kind per control step; compare those
        def per_step(evs):
            d = {}
            for e in evs:
                d[(e[0], e[1])] = e[2:]
            return d
        gd, cd = per_step(g), per_step(c)
        nev += len(cd)
        if set(gd) == set(cd):
            agree += 1
            for key in cd:
                worst = max(worst, float(np.abs(np.asarray(gd[key]) - np.asarray(cd[key])).max()))
        worst = max(worst, float(np.abs(np.asarray(F["end_p"][i]) - np.asarray(Fc["res"][i]["end_p"])).max()))
    return {"n": n, "events": nev, "event_agree": agree / max(n, 1), "pos_max_m": worst}


# ------------------------------------------------------------------------------------------------ contact
def make_samples(n: int, seed: int = 0, device: str = "cuda:0") -> dict:
    """n contact samples: spot, rows (n, K_STEPS, 29), the launch step and state, aimed on a dry run of the twin."""
    import torch
    import ball_gpu as BG
    import ball as BL
    rng = np.random.default_rng(seed)
    from bodies.gpu.chain import Chain
    ch = Chain.from_json(CHAIN)
    rest = np.asarray(ch.rest_q, float)
    lo, hi = np.asarray(ch.lo, float), np.asarray(ch.hi, float)
    kp, kd = gains(ch.kp, ch.kd)
    xs, ys = rng.uniform(-1.5, 1.5, n), rng.uniform(-6.3, -4.0, n)
    rows = np.repeat(rest[None, None, :], K_STEPS, 1).repeat(n, 0)
    k_s, n_sw = rng.integers(8, 20, n), rng.integers(10, 30, n)
    span = (hi - lo) * 0.5
    for i in range(n):
        tgt = rest.copy()
        tgt[WAIST] = rest[WAIST] + rng.uniform(-1, 1, 3) * np.array([0.8, 0.2, 0.25])
        tgt[RARM] = rest[RARM] + rng.uniform(-0.6, 0.6, 7) * span[RARM]
        tgt = np.clip(tgt, lo, hi)
        for k in range(K_STEPS):
            s = (k - k_s[i]) / n_sw[i]
            w = 0.0 if s <= 0 else (1.0 if s >= 1 else 0.5 - 0.5 * math.cos(math.pi * s))
            rows[i, k] = rest + w * (tgt - rest)
    tw = BG.BallTwin(MODEL, ch, num_envs=n, device=device, body_touch=False, rules=False)
    dev = tw.dev
    tw.reset(pos=torch.as_tensor(np.stack([xs, ys, np.full(n, tw.base_z)], -1), dtype=torch.float32, device=dev),
             yaw=BG.FACE)
    Rr = torch.as_tensor(rows, dtype=torch.float32, device=dev)
    KP, KD = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (kp, kd))
    C_, A_ = [], []
    for k in range(K_STEPS):
        tw.step(Rr[:, k], kp=KP, kd=KD)
        c, R = tw.racket()
        C_.append(c.cpu().numpy())
        A_.append(R.cpu().numpy())
    Cc, Ra = np.stack(C_, 1), np.stack(A_, 1)                     # (n, K, 3), (n, K, 3, 3)
    sp = np.linalg.norm(np.diff(Cc, axis=1), axis=-1) / 0.01
    k_c = np.zeros(n, int)
    for i in range(n):
        cand = [k for k in range(k_s[i] + 2, min(K_STEPS - 6, k_s[i] + n_sw[i] + 3)) if sp[i, k - 1] > 1.0]
        k_c[i] = rng.choice(cand) if cand else int(min(K_STEPS - 6, k_s[i] + n_sw[i] // 2))
    idx = np.arange(n)
    p_c = Cc[idx, k_c].copy()
    Ry = Ra[idx, k_c][:, :, 1]
    Rz = Ra[idx, k_c][:, :, 2]
    rad = 1.25 * np.sqrt(rng.random(n))                            # out to 1.25 x the strung ellipse
    th = rng.uniform(0, 2 * math.pi, n)
    p_c += (rad * np.cos(th) * BL.STRUNG_A)[:, None] * Ry + (rad * np.sin(th) * BL.STRUNG_B)[:, None] * Rz
    dirn = np.stack([rng.uniform(-0.3, 0.3, n), -np.ones(n), rng.uniform(-0.3, 0.1, n)], -1)
    # about half: the ball comes in against a face turned to the net, so its rebound goes back over the net
    nf = Ra[idx, k_c][:, :, 0] * np.sign(Ra[idx, k_c][:, 1:2, 0])
    back = (np.abs(Ra[idx, k_c][:, 1, 0]) > 0.35) & (rng.random(n) < 0.6)
    din = -(nf + np.stack([rng.uniform(-0.2, 0.2, n), np.zeros(n), rng.uniform(0.05, 0.45, n)], -1))
    dirn = np.where(back[:, None], din, dirn)
    dirn /= np.linalg.norm(dirn, axis=1, keepdims=True)
    v_c = dirn * rng.uniform(5.0, 18.0, n)[:, None]
    w_c = rng.uniform(-100.0, 100.0, (n, 3))
    t_c = (k_c + 1) * 0.01
    lead = rng.uniform(0.08, 0.25, n)
    k_l = np.maximum(1, np.round((t_c - lead) / 0.01).astype(int))
    n_back = np.round((t_c - k_l * 0.01) / BL.PHYS_DT).astype(int)
    p0, v0 = p_c.copy(), v_c.copy()
    for i in range(n):                                            # back along the flight (explicit reverse steps)
        p, v, w = p0[i], v0[i], w_c[i]
        for _ in range(n_back[i]):
            p = p - v * BL.PHYS_DT
            v = v - np.asarray(BL._accel(*v, *w)) * BL.PHYS_DT
        p0[i], v0[i] = p, v
    return {"x": xs, "y": ys, "rows": rows.astype(np.float32), "kp": kp, "kd": kd, "k_launch": k_l, "p0": p0,
            "v0": v0, "w0": w_c, "k_aim": k_c, "seed": seed}


def contact_twin(S: dict, sensing: bool = False, device: str = "cuda:0") -> dict:
    """The twin's side: worlds 0..n-1 with the ball, n..2n-1 the same swings without it (the recoil's reference)."""
    import torch
    import ball_gpu as BG
    from bodies.gpu.chain import Chain
    from bodies.gpu.parity import strict_chain
    ch = Chain.from_json(CHAIN)
    if not sensing:
        ch = strict_chain(ch)
    n = len(S["x"])
    tw = BG.BallTwin(MODEL, ch, num_envs=2 * n, device=device, rules=False)
    dev = tw.dev
    xy = np.concatenate([np.stack([S["x"], S["y"]], -1)] * 2)
    tw.reset(pos=torch.as_tensor(np.c_[xy, np.full(2 * n, tw.base_z)], dtype=torch.float32, device=dev), yaw=BG.FACE)
    R = torch.as_tensor(np.concatenate([S["rows"]] * 2), dtype=torch.float32, device=dev)
    KP, KD = (torch.as_tensor(S[x], dtype=torch.float32, device=dev) for x in ("kp", "kd"))
    kl = torch.as_tensor(S["k_launch"], device=dev)
    first = np.zeros(n, int)
    first_t = np.zeros(n)
    hit_k = np.full(n, -1)
    rv = []
    t0 = time.time()
    site_body = int(tw.m.site_bodyid[tw.site_id])
    keep = {key: np.zeros((n, 3) if key in ("pos", "p_out", "v_out", "w_out", "racket_vel") else
                          ((n, 2) if key == "ret_end" else (n,))) for key in
            ("pos", "p_out", "v_out", "w_out", "offcentre", "m_eff", "racket_vel", "ret_kind", "ret_end", "ret_good")}
    for k in range(K_STEPS):
        ids = (kl == k).nonzero().flatten()
        if len(ids):
            tw.launch(ids, torch.as_tensor(S["p0"], device=dev)[ids], torch.as_tensor(S["v0"], device=dev)[ids],
                      torch.as_tensor(S["w0"], device=dev)[ids])
        tw.step(R[:, k], kp=KP, kd=KD)
        f = tw.events["first"][:n].cpu().numpy()
        ft = tw.events["first_time"][:n].cpu().numpy()
        new = (first == 0) & (f != 0)
        first[new], first_t[new] = f[new], ft[new]
        hk = tw.hit_now[:n].cpu().numpy() & (hit_k < 0)
        hit_k[hk] = k
        if hk.any():                                              # the first hit's records (tw.hit holds the last)
            for key in keep:
                src_ = tw.hit[key] if key in tw.hit else tw.ret[key[4:]]
                keep[key][hk] = src_[:n].double().cpu().numpy()[hk]
        rv.append(tw._vel_at(site_body, tw.site_xpos[:, tw.site_id].double()).cpu().numpy())
    rv = np.stack(rv, 1)                                          # (2n, K, 3) the racket's velocity after each step
    out = {"first": first.tolist(), "first_t": first_t.tolist(), "hit_k": hit_k.tolist(), "rv": rv[:n],
           "rv0": rv[n:], "wall_s": round(time.time() - t0, 2)}
    out.update({("off" if key == "offcentre" else key): keep[key].tolist() for key in keep})
    out["ret_kind"] = [int(x) for x in keep["ret_kind"]]
    out["ret_good"] = [bool(x) for x in keep["ret_good"]]
    return out


def _cpu_one(args):
    i, S, sensing = args
    import ball as BL
    import g1world as GW
    out = {}
    for with_ball in (True, False):
        W = GW.World(("A",), sensing_seed=0, modes={"A": "none"})
        r = W.robots["A"]
        if not sensing:
            r.arb.sense = None
        W.place("A", (float(S["x"][i]), float(S["y"][i])))
        W.settle()
        rows = np.asarray(S["rows"][i], float)
        kp, kd = np.asarray(S["kp"], float), np.asarray(S["kd"], float)
        rec = {"first": 0, "first_t": 0.0, "hit_k": -1, "reflex": False}
        cap = {}
        orig = BL.racket_impact

        def patched(*a):
            res = orig(*a)
            cap.update(v_in=list(a[0]), w_in=list(a[1]), n_out=list(a[2]), v_racket=[float(x) for x in a[3]],
                       rho2=float(a[4]), m_eff=float(a[5]), v_out=list(res[0]), w_out=list(res[1]))
            return res
        BL.racket_impact = patched
        k_now = [0]

        def scan(events):
            for e in events:
                kind = KINDS.index(e["kind"])
                if rec["first"] == 0:
                    rec["first"] = kind
                    rec["first_t"] = round(float(W.d.time), 6)
                if e["kind"] == "hit" and rec["hit_k"] < 0:
                    rec["hit_k"] = k_now[0]
                    rec.update(pos=e["pos"], p_out=list(W.b_p), v_out=list(W.b_v), w_out=list(W.b_w),
                               off=math.sqrt(cap["rho2"]), m_eff=cap["m_eff"], racket_vel=cap["v_racket"])
                    land, clear, t = BL.first_landing(W.b_p, W.b_v, W.b_w)
                    rec.update(ret_kind=1 if land is not None else 3, ret_end=list(land) if land else [0.0, 0.0],
                               ret_good=bool(land is not None and BL.in_court(land[0], land[1], 1)))
        rv = []
        try:
            for k in range(K_STEPS):
                k_now[0] = k
                if with_ball and k == int(S["k_launch"][i]):
                    W.ball_set(np.asarray(S["p0"][i], float), np.asarray(S["v0"][i], float),
                               np.asarray(S["w0"][i], float))
                why = r.command(W.d, q=rows[k], kp=kp, kd=kd)
                if why is not None:
                    rec["reflex"] = True
                W.step(scan)
                rv.append(r.state(W.d)["racket_vel"].tolist())
        finally:
            BL.racket_impact = orig
        rec["rv"] = rv
        rec["reflexes"] = int(r.n_reflex)
        out["ball" if with_ball else "free"] = rec
    return out


def contact_cpu(S: dict, sensing: bool = False, procs: int = 4) -> dict:
    n = len(S["x"])
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(_cpu_one, [(i, S, sensing) for i in range(n)], chunksize=4)
    else:
        res = [_cpu_one((i, S, sensing)) for i in range(n)]
    return {"res": res}


def _q(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def compare_contact(G: dict, Cp: dict) -> dict:
    res = [r["ball"] for r in Cp["res"]]
    free = [r["free"] for r in Cp["res"]]
    n = len(res)
    reflex = np.array([r["reflex"] or r["reflexes"] > 0 or f["reflexes"] > 0 for r, f in zip(res, free)])
    ok = ~reflex
    gf, cf = np.asarray(G["first"]), np.array([r["first"] for r in res])
    hit_g, hit_c = gf == 4, cf == 4
    both = hit_g & hit_c & ok
    out = {"n": n, "reflex_excluded": int(reflex.sum()), "first_event_agree": float(np.mean((gf == cf)[ok])),
           "hit_agree": float(np.mean((hit_g == hit_c)[ok])), "hits_twin": int(hit_g[ok].sum()),
           "hits_match": int(hit_c[ok].sum()), "both_hit": int(both.sum()),
           "events_twin": {k: int((gf[ok] == i).sum()) for i, k in enumerate(KINDS)},
           "events_match": {k: int((cf[ok] == i).sum()) for i, k in enumerate(KINDS)}}
    same = ok & (gf == cf) & (gf != 0)
    if same.any():
        dt = np.abs(np.asarray(G["first_t"])[same] - np.array([r["first_t"] for r in res])[same]) * 1000
        out["first_time_ms"] = _q(dt)
    if both.any():
        idx = np.flatnonzero(both)
        nrm = lambda a, b: float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))  # noqa: E731
        out["v_out_ms"] = _q([nrm(G["v_out"][i], res[i]["v_out"]) for i in idx])
        out["w_out_rads"] = _q([nrm(G["w_out"][i], res[i]["w_out"]) for i in idx])
        out["v_out_speed_ms"] = _q([np.linalg.norm(res[i]["v_out"]) for i in idx])
        out["contact_mm"] = _q([1000 * nrm(G["pos"][i], res[i]["pos"]) for i in idx])
        out["offcentre"] = _q([abs(G["off"][i] - res[i]["off"]) for i in idx])
        out["m_eff_rel"] = _q([abs(G["m_eff"][i] - res[i]["m_eff"]) / res[i]["m_eff"] for i in idx])
        out["m_eff_kg"] = _q([res[i]["m_eff"] for i in idx])
        out["racket_vel_ms"] = _q([nrm(G["racket_vel"][i], res[i]["racket_vel"]) for i in idx])
        gg = np.array([bool(G["ret_good"][i]) for i in idx])
        cg = np.array([bool(res[i]["ret_good"]) for i in idx])
        out.update(good_agree=float(np.mean(gg == cg)), good_twin=int(gg.sum()), good_match=int(cg.sum()))
        rl = [i for i in idx if G["ret_kind"][i] == 1 and res[i]["ret_kind"] == 1]
        out["ret_land_mm"] = _q([1000 * nrm(G["ret_end"][i], res[i]["ret_end"]) for i in rl])
        # the recoil: the racket's velocity change 2 control steps after the hit (the reaction's 4 ms are over)
        rec_g, rec_c, rec_d = [], [], []
        for i in idx:
            kh = int(G["hit_k"][i])
            if kh < 0 or kh + 2 >= K_STEPS or int(res[i]["hit_k"]) != kh:
                continue
            dg = np.asarray(G["rv"][i][kh + 2]) - np.asarray(G["rv0"][i][kh + 2])
            dc = np.asarray(res[i]["rv"][kh + 2]) - np.asarray(free[i]["rv"][kh + 2])
            rec_g.append(np.linalg.norm(dg))
            rec_c.append(np.linalg.norm(dc))
            rec_d.append(np.linalg.norm(dg - dc))
        out["recoil_ms"] = _q(rec_c)
        out["recoil_diff_ms"] = _q(rec_d)
    dis = np.flatnonzero(ok & (hit_g != hit_c))
    out["disagree"] = [{"i": int(i), "twin": KINDS[gf[i]], "match": KINDS[cf[i]],
                        "off": round(float(G["off"][i] if hit_g[i] else res[i].get("off", -1)), 3)} for i in dis[:30]]
    return out


# ------------------------------------------------------------------------------------------------ touch
def touch_samples(n: int, seed: int, device: str) -> dict:
    """Postures (a short random swing from the ready pose) and ball points near the robot's geoms."""
    import torch
    import ball_gpu as BG
    from bodies.gpu.chain import Chain
    from bodies.gpu.parity import strict_chain
    rng = np.random.default_rng(seed + 7)
    ch = strict_chain(Chain.from_json(CHAIN))
    tw = BG.BallTwin(MODEL, ch, num_envs=n, device=device, rules=False)
    dev = tw.dev
    tw.reset(pos=torch.tensor([0.0, -5.0, tw.base_z], device=dev), yaw=BG.FACE)
    kp, kd = gains(ch.kp, ch.kd)
    rest = np.asarray(ch.rest_q, float)
    rows = np.repeat(rest[None], n, 0)
    rows[:, RARM] += rng.uniform(-0.5, 0.5, (n, 7))
    rows[:, WAIST] += rng.uniform(-0.3, 0.3, (n, 3))
    for _ in range(15):
        tw.step(torch.as_tensor(rows, dtype=torch.float32, device=dev), kp=torch.as_tensor(kp, dtype=torch.float32,
                device=dev), kd=torch.as_tensor(kd, dtype=torch.float32, device=dev))
    g = tw.touch_geoms.cpu().numpy()
    pick = rng.integers(0, len(g), n)
    gx = tw.geom_xpos[torch.arange(n), torch.as_tensor(g[pick], device=dev)].double().cpu().numpy()
    rb = tw.m.geom_rbound[g[pick]]
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    p = gx + dirs * (rng.uniform(0.0, 1.0, n) * (rb + 0.04))[:, None]
    import mujoco_warp as mjw
    import warp as wp
    tw.mocap_pos[:, tw.ball_mocap] = torch.as_tensor(p, dtype=tw.mocap_pos.dtype, device=dev)
    with wp.ScopedDevice(tw.wp_device):
        mjw.forward(tw.wm, tw.wd)                                 # the sensors of this posture and ball
    q = tw.qpos.double().cpu().numpy()
    dist = tw.sensordata[:, tw.touch_adr].double().cpu().numpy()
    return {"qpos": q, "p": p, "dist": dist, "geoms": [tw.m.geom(int(x)).name for x in g]}


def touch_cpu(T_: dict) -> dict:
    import mujoco
    import g1world as GW
    W = GW.World(("A",), sensing_seed=0, modes={"A": "none"})
    m, d = W.m, W.d
    r = W.robots["A"]
    gb = W.g_ball
    names = [str(x) for x in T_["geoms"]]
    gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "A_" + nm) for nm in names]
    tq = mujoco.MjModel.from_xml_path(MODEL)                     # the twin's joints -> the match's (by name)
    src, dst = [], []
    for j in range(tq.njnt):
        nm = mujoco.mj_id2name(tq, mujoco.mjtObj.mjOBJ_JOINT, j)
        k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "A_" + nm) if nm else -1
        if k < 0:                                                 # the free joint (unnamed in the twin)
            assert tq.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            src += list(range(tq.jnt_qposadr[j], tq.jnt_qposadr[j] + 7))
            dst += list(range(r.root_q, r.root_q + 7))
        else:
            n_ = 7 if tq.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
            src += list(range(tq.jnt_qposadr[j], tq.jnt_qposadr[j] + n_))
            dst += list(range(m.jnt_qposadr[k], m.jnt_qposadr[k] + n_))
    ft = np.zeros(6)
    out = []
    for i in range(len(T_["p"])):
        qt = np.asarray(T_["qpos"][i], float)
        d.qpos[dst] = qt[src]
        mujoco.mj_kinematics(m, d)
        d.geom_xpos[gb] = np.asarray(T_["p"][i], float)
        out.append([mujoco.mj_geomDistance(m, d, g, gb, 0.05, ft) for g in gid])
    return {"dist": out}


def compare_touch(T_: dict, Tc: dict) -> dict:
    g = np.asarray(T_["dist"])
    c = np.asarray(Tc["dist"])
    tg, tc = (g <= 0).any(1), (c <= 0).any(1)
    near = (c >= 0) & (c < 0.0499)                 # outside the geom, inside the sensors' cutoff (5 cm; a penetration
    return {"n": len(g), "touch_twin": int(tg.sum()), "touch_match": int(tc.sum()),     # reads -0.05 at most)
            "touch_agree": float(np.mean(tg == tc)), "pairs_sign_agree": float(np.mean((g <= 0) == (c <= 0))),
            "dist_mm": _q(1000 * np.abs(g - c)[near])}


# ------------------------------------------------------------------------------------------------ rules
def rule_scenarios(n: int, seed: int) -> list:
    """Random event sequences in your frame (ME = the match's robot A): each {start, half, serve_no, lets, events}."""
    import court as CO
    rng = np.random.default_rng(seed + 11)
    out = []
    X, Y, S = CO.COURT_X, CO.COURT_Y, CO.SERVICE_Y
    for i in range(n):
        start = ["serve_me", "serve_other", "rally_me", "rally_other"][i % 4]
        half = int(rng.integers(0, 2))
        ev = []
        if start == "serve_me":
            r = rng.random()
            if r < 0.08:
                ev.append(["hit", "A", [0.2, -Y - 0.5, 0.6]])
            elif r < 0.12:
                ev.append(["body", "A", [0.0, -Y - 0.5, 0.5]])
            else:
                ev.append(["bounce", None, [rng.uniform(-1, 1), -Y + rng.uniform(-1.2, 0.3), 0.0]])
                if rng.random() < 0.1:
                    ev.append(["bounce", None, [rng.uniform(-1, 1), -Y - rng.uniform(0, 1), 0.0]])
                ev.append(["hit", "A", [rng.uniform(-1, 1), -Y - rng.uniform(-0.2, 0.8), rng.uniform(0.3, 1.2)]])
        if start in ("serve_me", "serve_other") and rng.random() < 0.25:      # a service over the cord into the box
            sy = 1.0 if start == "serve_me" else -1.0
            sx = (-1.0 if half == 0 else 1.0) * (1.0 if start == "serve_me" else -1.0)
            ev.append(["cord", None, [rng.uniform(-2, 2), 0.0, CO.NET_H]])
            ev.append(["bounce", None, [sx * rng.uniform(0.0, X), sy * rng.uniform(0.05, S), 0.0]])
        for _ in range(int(rng.integers(1, 7))):
            r = rng.random()
            if r < 0.40:
                ev.append(["bounce", None, [rng.uniform(-X - 0.6, X + 0.6), rng.uniform(-Y - 0.6, Y + 0.6), 0.0]])
            elif r < 0.47:
                ev.append(["bounce", None, [rng.uniform(-X, X), rng.uniform(-S - 0.3, S + 0.3), 0.0]])
            elif r < 0.67:
                side = "A" if rng.random() < 0.6 else "B"
                ev.append(["hit", side, [rng.uniform(-2, 2), rng.uniform(-3, 3), rng.uniform(0.3, 1.5)]])
            elif r < 0.73:
                ev.append(["cord", None, [rng.uniform(-2, 2), 0.0, CO.NET_H]])
            elif r < 0.77:
                ev.append(["net", None, [rng.uniform(-2, 2), 0.0, 0.4]])
            elif r < 0.83:
                ev.append([["body", "frame", "racket_handle"][int(rng.integers(0, 3))],
                           "A" if rng.random() < 0.7 else "B", [0.0, -1.0, 1.0]])
            elif r < 0.88:
                ev.append(["net_touch", "A", None])
            else:
                ev.append(["wait", None, None])
        out.append({"start": start, "half": half, "serve_no": int(rng.integers(1, 3)), "lets": int(rng.integers(0, 3)),
                    "events": ev})
    return out


def rules_cpu(scen: list) -> dict:
    """The match's referee on the scenarios (one referee.Game, its state set per scenario)."""
    import referee as RF
    g = RF.Game(seed=1, modes={"A": "none", "B": "none"})
    W = g.W
    out = []
    for sc in scen:
        srv = "A" if sc["start"] in ("serve_me", "rally_me") else "B"
        g.score = {"A": 0, "B": 0}
        g.points, g.serve_log, g.done, g._pending_point = [], [], False, None
        g.k = 0
        g._start_point(0)
        g.rs["server"], g.rs["receiver"] = srv, "B" if srv == "A" else "A"
        g.rs["half"] = "right" if sc["half"] == 0 else "left"
        g.rs["serve_no"], g.rs["lets"] = sc["serve_no"], sc["lets"]
        g.rs["expect"] = g.rs["receiver"]
        g._apply_reset()
        W.b_mode = "live"
        rs, sv = g.rs, g.rs["sv"]
        if sc["start"] == "serve_me":
            sv["phase"], rs["state"] = "toss", "toss"
            sv["pelvis0"] = g.pelvis_own("A")[:2].tolist()
            g.serve_log.append({"point": rs["point"], "server": "A", "half": rs["half"], "serve_no": rs["serve_no"]})
        elif sc["start"] == "serve_other":
            sv["phase"], rs["state"], sv["drop_bounced"] = "toss", "live", True
            sv["struck"] = {"k": 0, "speed": 10.0, "racket_speed": 5.0, "pos": [0, 6, 1], "offcentre": 0.1}
            rs["last_hitter"] = "B"
            g.serve_log.append({"point": rs["point"], "server": "B", "half": rs["half"], "serve_no": rs["serve_no"]})
        else:
            rs["state"], rs["serve_phase"] = "live", False
            rs["last_hitter"] = "B" if sc["start"] == "rally_me" else "A"
            rs["expect"] = "A" if sc["start"] == "rally_me" else "B"
            rs["bounces"] = {"A": 0, "B": 0}
        res = {"decision": 0, "loser": -1, "code": "", "at": -1}
        for t, (kind, side, pos) in enumerate(sc["events"]):
            nlog = len(g.serve_log)
            last = dict(g.serve_log[-1]) if g.serve_log else None
            if kind == "wait":
                g.k += DEAD_WAIT
                g._referee_time()
            else:
                e = {"kind": kind, "t": 0.0, "k": g.k}
                if side is not None:
                    e["side"] = side
                if kind == "bounce":
                    e.update(x=pos[0], y=pos[1])
                elif kind in ("cord", "net"):
                    e.update(x=pos[0], z=pos[2])
                elif kind != "net_touch":
                    e.update(pos=list(pos), speed=10.0, racket_speed=5.0, offcentre=0.1)
                g._scan([e])
                g.k += 1
            if g._pending_point is not None:
                loser, how = g._pending_point
                res = {"decision": 1 if loser is not None else 3, "loser": -1 if loser is None else
                       (0 if loser == "A" else 1), "code": how, "at": t}
                if how.startswith("double fault"):
                    res["code"] = how.split(":")[2] if how.count(":") >= 2 else how
                break
            now = g.serve_log[-1] if g.serve_log else None
            if now is not None and (len(g.serve_log) != nlog or now != last) and now.get("verdict") in (
                    "fault", "let", "dropped"):
                res = {"decision": {"fault": 2, "let": 3, "dropped": 4}[now["verdict"]], "loser": -1,
                       "code": now.get("code", ""), "at": t}
                break
        out.append(res)
    return {"res": out}


DEAD_WAIT = 401


def rules_twin(scen: list, device: str = "cpu") -> dict:
    import torch
    import ball_gpu as BG
    import court as CO
    n = len(scen)
    dev = torch.device(device)
    rs = BG.Rules(n, dev)
    srv = torch.tensor([BG.ME if s["start"] in ("serve_me", "rally_me") else BG.OTHER for s in scen], device=dev)
    half = torch.tensor([s["half"] for s in scen], device=dev)
    k = torch.zeros(n, dtype=torch.long, device=dev)
    rs.start_point(None, srv, half, k)
    rs.serve_no[:] = torch.tensor([s["serve_no"] for s in scen], device=dev)
    rs.lets[:] = torch.tensor([s["lets"] for s in scen], device=dev)
    pel = torch.zeros(n, 2, dtype=torch.float64, device=dev)
    for i, s in enumerate(scen):
        if s["start"] == "serve_me":
            rs.state[i] = BG.TOSS
            x, back = BG.spot("server", s["half"])
            pel[i] = torch.tensor([x, back], dtype=torch.float64)
        elif s["start"] == "serve_other":
            rs.state[i], rs.struck[i], rs.drop_bounced[i] = BG.INPLAY, True, True
            rs.last_hitter[i] = BG.OTHER
        else:
            rs.state[i], rs.serve_phase[i] = BG.INPLAY, False
            rs.last_hitter[i] = BG.OTHER if s["start"] == "rally_me" else BG.ME
            rs.expect[i] = BG.ME if s["start"] == "rally_me" else BG.OTHER
    rs.pelvis0[:] = pel
    T_ = max(len(s["events"]) for s in scen)
    res = [{"decision": 0, "loser": -1, "code": "", "at": -1} for _ in scen]
    code = {"bounce": BG.BOUNCE, "cord": BG.CORD, "net": BG.NET, "hit": BG.HIT, "frame": BG.FRAME,
            "racket_handle": BG.HANDLE, "body": BG.BODY}
    for t in range(T_):
        kinds = torch.zeros(n, 1, dtype=torch.long, device=dev)
        sides = torch.zeros(n, 1, dtype=torch.long, device=dev)
        xs, ys, py = (torch.zeros(n, 1, dtype=torch.float64, device=dev) for _ in range(3))
        nt = torch.zeros(n, dtype=torch.bool, device=dev)
        wait = torch.zeros(n, dtype=torch.bool, device=dev)
        for i, s in enumerate(scen):
            if t >= len(s["events"]) or res[i]["at"] >= 0:
                continue
            kind, side, pos = s["events"][t]
            if kind == "wait":
                wait[i] = True
            elif kind == "net_touch":
                nt[i] = True
            else:
                kinds[i, 0] = code[kind]
                sides[i, 0] = BG.ME if side in (None, "A") else BG.OTHER
                xs[i, 0], ys[i, 0], py[i, 0] = pos[0], pos[1], pos[1]
        rs.decided_now.zero_()
        rs._clear.zero_()
        rs.physics_step(k, kinds, sides, xs, ys, py, nt, torch.zeros(n, dtype=torch.float64, device=dev),
                        torch.zeros(n, dtype=torch.bool, device=dev), pel)
        k = k + torch.where(wait, DEAD_WAIT, 1)
        # the referee's clock (referee._referee_time) where time passes (a wait); elsewhere no time has passed
        rs.control_end(torch.where(wait, k, rs.last_event_k), torch.ones(n, dtype=torch.bool, device=dev))
        for i in np.flatnonzero(rs.decided_now.cpu().numpy()):
            if res[i]["at"] >= 0:
                continue
            res[i] = {"decision": int(rs.decision[i]), "loser": int(rs.loser[i]), "code": BG.REASONS[int(rs.reason[i])],
                      "at": t}
    return {"res": res}


def compare_rules(Rt: dict, Rc: dict) -> dict:
    g, c = Rt["res"], Rc["res"]
    n = len(g)
    agree, bad = 0, []
    faults = {"foot_fault", "drop_position", "drop_not_bounced", "frame", "touched_server", "missed_toss", "net", "out",
              "repeated_let", "undecided"}
    for i in range(n):
        a, b = g[i], c[i]
        same = a["decision"] == b["decision"] and a["loser"] == b["loser"] and a["at"] == b["at"]
        if same and a["decision"] == 2:
            same = a["code"] == b["code"]
        if same and a["decision"] == 1 and a["code"] in faults:
            same = b["code"] == a["code"]                                   # a double fault: the same fault code
        agree += same
        if not same and len(bad) < 30:
            bad.append({"i": i, "twin": a, "match": b})
    kinds = {}
    for b in c:
        kinds[DECISION_NAMES[b["decision"]]] = kinds.get(DECISION_NAMES[b["decision"]], 0) + 1
    return {"n": n, "agree": agree / max(n, 1), "decisions_match": kinds, "disagree": bad}


DECISION_NAMES = ("none", "point", "fault", "let", "dropped")


# ------------------------------------------------------------------------------------------------ throughput
def throughput(n: int, device: str, seconds: float = 10.0) -> dict:
    """Control steps x worlds per second: the plain twin, BallTwin without and with the touches and rules, the robots
    standing on a stiff row and every world with a rally ball in flight (re-launched when it ends)."""
    import torch
    import ball_gpu as BG
    from bodies.gpu import twin as T
    from bodies.gpu.chain import Chain
    ch = Chain.from_json(CHAIN)
    out = {}
    s = BG.BallSampler(device=device, seed=3).rally(n)
    for name, make in (("twin", lambda: T.GpuTwin(MODEL, ch, num_envs=n, device=device)),
                       ("ball", lambda: BG.BallTwin(MODEL, ch, num_envs=n, device=device, body_touch=False,
                                                    rules=False)),
                       ("ball_touch_rules", lambda: BG.BallTwin(MODEL, ch, num_envs=n, device=device))):
        tw = make()
        kp, kd = gains(ch.kp, ch.kd)
        KP, KD = (torch.as_tensor(x, dtype=torch.float32, device=tw.dev) for x in (kp, kd))
        rows = tw.rest.expand(n, -1)
        ball = isinstance(tw, BG.BallTwin)
        if ball:
            tw.place(None, "receiver", BG.RIGHT)
            tw.launch(None, s["p"], s["v"], s["w"], by=BG.OTHER)
        tw.step(rows, kp=KP, kd=KD)
        sync = (lambda: torch.cuda.synchronize(tw.dev)) if tw.dev.type == "cuda" else (lambda: None)
        sync()
        k, t0 = 0, time.time()
        while time.time() - t0 < seconds:
            tw.step(rows, kp=KP, kd=KD)
            k += 1
            if ball and k % 50 == 0:
                tw.launch(None, s["p"], s["v"], s["w"], by=BG.OTHER)
        sync()
        dt = time.time() - t0
        out[name] = {"num_envs": n, "control_steps_per_s": round(k / dt, 2), "robot_steps_per_s": round(k * n / dt)}
        del tw
    return out


# ------------------------------------------------------------------------------------------------ running
def _cpu_subprocess(kind: str, payload, sensing: bool, procs: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "in.json"), os.path.join(td, "out.json")
        with open(a, "w") as fh:
            json.dump(payload, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.join(SPORT, "sim"), SPORT, ROOT, HERE] + [
            p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])}
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", kind, "--inp", a, "--out", b,
                        "--procs", str(procs)] + (["--sensing"] if sensing else []), check=True, env=env,
                       cwd=os.path.join(SPORT, "sim"))
        with open(b) as fh:
            return json.load(fh)


def check(rep: dict, tol: dict = TOL) -> list[str]:
    bad = []
    f, c, t, r = rep.get("flight"), rep.get("contact"), rep.get("touch"), rep.get("rules")
    if f:
        if f["pos_max_m"] > tol["flight_pos_m"]:
            bad.append(f"flight: position {f['pos_max_m']:.3g} m > {tol['flight_pos_m']}")
        if f["event_agree"] < tol["flight_event_agree"]:
            bad.append(f"flight: event agreement {f['event_agree']:.4f} < {tol['flight_event_agree']}")
    if c:
        if c["hit_agree"] < tol["hit_agree"]:
            bad.append(f"contact: hit agreement {c['hit_agree']:.3f} < {tol['hit_agree']}")
        if c["first_event_agree"] < tol["first_event_agree"]:
            bad.append(f"contact: first event agreement {c['first_event_agree']:.3f} < {tol['first_event_agree']}")
        v = c.get("v_out_ms") or {}
        if v.get("median", 0) > tol["vout_median_ms"]:
            bad.append(f"contact: median |dv_out| {v['median']:.3f} > {tol['vout_median_ms']}")
        if v.get("p95", 0) > tol["vout_p95_ms"]:
            bad.append(f"contact: p95 |dv_out| {v['p95']:.3f} > {tol['vout_p95_ms']}")
        if c.get("good_agree", 1.0) < tol["good_agree"]:
            bad.append(f"contact: in / out agreement {c['good_agree']:.3f} < {tol['good_agree']}")
    if t and t["touch_agree"] < tol["touch_agree"]:
        bad.append(f"touch: agreement {t['touch_agree']:.3f} < {tol['touch_agree']}")
    if r and r["agree"] < tol["rules_agree"]:
        bad.append(f"rules: agreement {r['agree']:.4f} < {tol['rules_agree']}")
    return bad


def _progress(what: str, t0: float):
    print(f"[ball_parity] {what} done at {time.time() - t0:.0f} s", file=sys.stderr, flush=True)


def run(n: int = 512, n_flight: int = 1024, n_touch: int = 1024, n_rules: int = 4000, seed: int = 0,
        sensing: bool = False, device: str = "cuda:0", procs: int = 4, trials=("flight", "contact", "touch", "rules")):
    import torch
    t0 = time.time()
    rep = {"seed": seed, "sensing": sensing, "tolerances": TOL,
           "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu"}
    import mujoco
    import mujoco_warp
    rep["versions"] = {"twin_mujoco": mujoco.__version__, "mujoco_warp": getattr(mujoco_warp, "__version__", "?"),
                       "torch": torch.__version__}
    if "flight" in trials:
        F = flight_twin(n_flight, seed, device)
        Fc = _cpu_subprocess("flight", {k: F[k] for k in ("p", "v", "w", "steps")}, sensing, procs)
        rep["flight"] = compare_flight(F, Fc)
        _progress("flight", t0)
    if "touch" in trials:
        T_ = touch_samples(n_touch, seed, device)
        Tc = _cpu_subprocess("touch", T_, sensing, procs)
        rep["touch"] = compare_touch(T_, Tc)
        _progress("touch", t0)
    if "rules" in trials:
        sc = rule_scenarios(n_rules, seed)
        rep["rules"] = compare_rules(rules_twin(sc, device), _cpu_subprocess("rules", sc, sensing, procs))
        _progress("rules", t0)
    if "throughput" in trials:
        rep["throughput"] = throughput(int(os.environ.get("BALL_THROUGHPUT_N", "4096")), device)
        _progress("throughput", t0)
    if "contact" in trials:
        S = make_samples(n, seed, device)
        G = contact_twin(S, sensing, device)
        Cc = _cpu_subprocess("contact", S, sensing, procs)
        rep["contact"] = compare_contact(G, Cc)
        rep["contact"]["wall_twin_s"] = G["wall_s"]
        _progress("contact", t0)
    rep["wall_s"] = round(time.time() - t0, 1)
    rep["failures"] = check(rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512, help="contact samples")
    ap.add_argument("--n-flight", type=int, default=1024)
    ap.add_argument("--n-touch", type=int, default=1024)
    ap.add_argument("--n-rules", type=int, default=4000)
    ap.add_argument("--trials", default="flight,contact,touch,rules", help="also: throughput (BALL_THROUGHPUT_N "
                    "worlds, default 4096)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sensing", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu-side", default=None)
    ap.add_argument("--inp", default=None)
    a = ap.parse_args(argv)
    if a.cpu_side:
        with open(a.inp) as fh:
            S = json.load(fh)
        if a.cpu_side == "flight":
            r = flight_cpu(S)
        elif a.cpu_side == "contact":
            r = contact_cpu(S, a.sensing, a.procs)
        elif a.cpu_side == "touch":
            r = touch_cpu(S)
        else:
            r = rules_cpu(S)
        with open(a.out, "w") as fh:
            json.dump(r, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        return
    dev = "cuda:0" if a.device == "cuda" else a.device
    rep = run(a.n, a.n_flight, a.n_touch, a.n_rules, a.seed, a.sensing, dev, a.procs, tuple(a.trials.split(",")))
    s = json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(s)
    print(s)


if __name__ == "__main__":
    main()
