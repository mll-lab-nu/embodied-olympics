"""Parity of the twin's shuttle (seat/shuttle_gpu.py) with the match world's (rally.py + world.py), same initial
conditions, many samples. Two trials:

  flight   incoming shots (ShotSampler: serves and rally shots) flown in the twin's worlds (float32, 1 ms steps, the
           robot far away) and by court.py's own flight (float64, rally.Shuttle's floor rule): the landing point and
           the flight time;
  contact  the G1 standing at a stance in its service court (legs on a stiff row), a random swing of the waist and the
           right arm (the same rows on both sides), a shuttle launched to meet the racket face near its centre (aimed on
           a dry run of the twin; offsets up to beyond the head's rim): the twin (ShuttleTwin) against the match's own
           code (world.World in the joint mode + rally.Shuttle + rally.step_all, MuJoCo 3.3.7): hit or not, the contact
           point, the off-centre distance, the effective mass, the shuttle's velocity out, the return's landing and
           whether it is good. Joint sensing off on both sides (the strict trial; `--sensing` keeps the match's joint
           noise on both, which then draw different samples).

    /opt/train/bin/python seat/shuttle_parity.py --n 2048 --out report.json        (RO_MATCH_PYTHON: the match's
                                                                                    python3 with MuJoCo 3.3.7)
The CPU side runs in a subprocess with the match's Python (--cpu-side), in parallel processes (--procs).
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
for _p in (SPORT, ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODEL = os.path.join(HERE, "g1_badminton_robot_only.xml")
CHAIN = os.path.join(HERE, "g1_badminton_chain.json")
K_STEPS = 70                                       # control steps per contact sample (0.7 s)
LEG_KP, LEG_KD = 300.0, 6.0                        # the stiff stand (the sport's GPU kit note)
WAIST, RARM = slice(12, 15), slice(22, 29)
TOL = {"flight_land_mm": 2.0, "flight_time_ms": 1.0, "hit_agree": 0.95, "vout_median_ms": 0.05,
       "vout_p95_ms": 0.5, "good_agree": 0.95, "land_median_mm": 20.0}


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


# ------------------------------------------------------------------------------------------------ samples (twin side)
def gains(n_joints: int, kp0, kd0):
    kp, kd = np.array(kp0, float), np.array(kd0, float)
    kp[:12], kd[:12] = LEG_KP, LEG_KD
    return kp, kd


def make_samples(n: int, seed: int = 0, device: str = "cuda:0") -> dict:
    """n contact samples: stance, rows (n, K_STEPS, 29), the launch step and state, aimed on a dry run of the twin."""
    import torch
    import shuttle_gpu as SG
    import court as C
    rng = np.random.default_rng(seed)
    from bodies.gpu.chain import Chain
    ch = Chain.from_json(CHAIN)
    rest = np.asarray(ch.rest_q, float)
    lo, hi = np.asarray(ch.lo, float), np.asarray(ch.hi, float)
    kp, kd = gains(ch.n, ch.kp, ch.kd)
    right = rng.random(n) < 0.5
    c = C.COURT
    xs = np.where(right, rng.uniform(0.15, c.X - 0.15, n), rng.uniform(-c.X + 0.15, -0.15, n))
    ys = rng.uniform(-c.Y + 0.4, -c.SHORT - 0.3, n)
    rows = np.repeat(rest[None, None, :], K_STEPS, 1).repeat(n, 0)
    k_s = rng.integers(10, 26, n)
    n_sw = rng.integers(12, 36, n)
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
    tw = SG.ShuttleTwin(MODEL, ch, num_envs=n, device=device, body_touch=False)
    dev = tw.dev
    pos = torch.as_tensor(np.stack([xs, ys, np.full(n, tw.base_z)], -1), dtype=torch.float32, device=dev)
    tw.reset(pos=pos, yaw=SG.FACE)
    R = torch.as_tensor(rows, dtype=torch.float32, device=dev)
    KP = torch.as_tensor(kp, dtype=torch.float32, device=dev)
    KD = torch.as_tensor(kd, dtype=torch.float32, device=dev)
    C_, N_ = [], []
    for k in range(K_STEPS):
        tw.step(R[:, k], kp=KP, kd=KD)
        cc, nn = tw.racket()
        C_.append(cc.cpu().numpy())
        N_.append(nn.cpu().numpy())
    Cc, Nn = np.stack(C_, 1), np.stack(N_, 1)                    # (n, K, 3)
    sp = np.linalg.norm(np.diff(Cc, axis=1), axis=-1) / 0.01     # head speed between steps
    k_c = np.zeros(n, int)
    for i in range(n):
        cand = [k for k in range(k_s[i] + 2, min(K_STEPS - 3, k_s[i] + n_sw[i] + 3)) if sp[i, k - 1] > 1.0]
        k_c[i] = rng.choice(cand) if cand else int(k_s[i] + n_sw[i] // 2)
    p_c = Cc[np.arange(n), k_c].copy()
    nrm = Nn[np.arange(n), k_c]
    a = np.cross(nrm, np.array([0.0, 0.0, 1.0]))
    a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-9)
    b = np.cross(nrm, a)
    rad = 0.13 * np.sqrt(rng.random(n))
    th = rng.uniform(0, 2 * math.pi, n)
    p_c += (rad * np.cos(th))[:, None] * a + (rad * np.sin(th))[:, None] * b
    dirn = np.stack([rng.uniform(-0.4, 0.4, n), -np.ones(n), rng.uniform(-0.7, 0.15, n)], -1)
    dirn /= np.linalg.norm(dirn, axis=1, keepdims=True)
    v_c = dirn * rng.uniform(3.0, 8.0, n)[:, None]
    t_c = (k_c + 1) * 0.01
    lead = rng.uniform(0.12, 0.3, n)
    lead = np.minimum(lead, (-p_c[:, 1] - 0.1).clip(0.03) / np.abs(v_c[:, 1]).clip(0.5))   # launched on your half
    k_l = np.maximum(1, np.round((t_c - lead) / 0.01).astype(int))
    n_back = np.round((t_c - k_l * 0.01) / C.SHUTTLE_DT).astype(int)
    p0, v0 = p_c.copy(), v_c.copy()
    for i in range(n):                                            # back along the flight (explicit reverse steps)
        p, v = p0[i], v0[i]
        for _ in range(n_back[i]):
            p = p - v * C.SHUTTLE_DT
            v = v + (C.K_DRAG * np.linalg.norm(v) * v + np.array([0.0, 0.0, C.GRAV])) * C.SHUTTLE_DT
        p0[i], v0[i] = p, v
    return {"x": xs, "y": ys, "rows": rows.astype(np.float32), "kp": kp, "kd": kd, "k_launch": k_l, "p0": p0,
            "v0": v0, "k_aim": k_c, "seed": seed}


# ------------------------------------------------------------------------------------------------ the twin side
def run_gpu(S: dict, sensing: bool = False, device: str = "cuda:0") -> dict:
    import torch
    import shuttle_gpu as SG
    from bodies.gpu.chain import Chain
    from bodies.gpu.parity import strict_chain
    ch = Chain.from_json(CHAIN)
    if not sensing:
        ch = strict_chain(ch)
    n = len(S["x"])
    tw = SG.ShuttleTwin(MODEL, ch, num_envs=n, device=device, body_touch=True)
    dev = tw.dev
    pos = torch.as_tensor(np.stack([S["x"], S["y"], np.full(n, tw.base_z)], -1), dtype=torch.float32, device=dev)
    tw.reset(pos=pos, yaw=SG.FACE)
    R = torch.as_tensor(S["rows"], dtype=torch.float32, device=dev)
    KP = torch.as_tensor(S["kp"], dtype=torch.float32, device=dev)
    KD = torch.as_tensor(S["kd"], dtype=torch.float32, device=dev)
    kl = torch.as_tensor(S["k_launch"], device=dev)
    p0 = torch.as_tensor(S["p0"], dtype=torch.float32, device=dev)
    v0 = torch.as_tensor(S["v0"], dtype=torch.float32, device=dev)
    first = torch.zeros(n, dtype=torch.int32, device=dev)
    t0 = time.time()
    RC, RN, RH = [], [], []
    c0, n0, h0 = tw.racket_face()
    RC.append(c0.cpu().numpy())
    RN.append(n0.cpu().numpy())
    RH.append(h0.cpu().numpy())
    for k in range(K_STEPS):
        ids = (kl == k).nonzero().flatten()
        if len(ids):
            tw.launch(ids, p0[ids], v0[ids])
        tw.step(R[:, k], kp=KP, kd=KD)
        new = (first == 0) & (tw.event != SG.NONE)
        first = torch.where(new, tw.event, first)
        cc, nn, hh = tw.racket_face()
        RC.append(cc.cpu().numpy())
        RN.append(nn.cpu().numpy())
        RH.append(hh.cpu().numpy())
    torch.cuda.synchronize() if dev.type == "cuda" else None
    H, Rt = tw.hit, tw.ret
    hit = (first == SG.HIT).cpu().numpy()
    g = lambda x: x.double().cpu().numpy()  # noqa: E731
    return {"first": first.cpu().numpy().tolist(), "hit": hit.tolist(), "pos": g(H["pos"]).tolist(),
            "v_out": g(H["v_out"]).tolist(), "off": g(H["offcentre"]).tolist(), "rim": g(H["rim"]).tolist(), "m_eff": g(H["m_eff"]).tolist(),
            "head_vel": g(H["head_vel"]).tolist(), "step": H["step"].cpu().numpy().tolist(),
            "ret_kind": Rt["kind"].cpu().numpy().tolist(), "ret_end": g(Rt["end"]).tolist(),
            "ret_good": Rt["good"].cpu().numpy().tolist(), "wall_s": round(time.time() - t0, 2),
            "racket_c": np.stack(RC, 1), "racket_n": np.stack(RN, 1), "racket_h": np.stack(RH, 1),
            "pelvis_z": g(tw.state()["root_pos"][:, 2]).tolist()}


def flight_gpu(n: int, seed: int, device: str) -> dict:
    import torch
    import shuttle_gpu as SG
    sm = SG.ShotSampler(device=device, seed=seed)
    s = sm.sample(n, serve_share=0.5)
    tw = SG.ShuttleTwin(MODEL, CHAIN, num_envs=n, device=device, body_touch=False)
    tw.reset(pos=torch.tensor([40.0, 40.0, tw.base_z], device=tw.dev), yaw=SG.FACE)   # the robot far away
    tw.launch(torch.arange(n, device=tw.dev), s["p"], s["v"], turn=False)
    steps = 0
    while bool(tw.live.any()) and steps < 600:
        tw.step(tw.rest.expand(n, -1))
        steps += 1
    return {"p": s["p"].double().cpu().numpy().tolist(), "v": s["v"].double().cpu().numpy().tolist(),
            "event": tw.event.cpu().numpy().tolist(), "end": tw.end_pos.double().cpu().numpy().tolist(),
            "t": tw.event_time.double().cpu().numpy().tolist()}


# ------------------------------------------------------------------------------------------------ the match side
def _cpu_one(args):
    i, S, sensing = args
    import court as C
    import rally as RL
    import world as W
    w = W.World(None, mode="joint")
    if not sensing:
        w.arb.sense = None
    w.place(0, float(S["x"][i]), float(S["y"][i]), W.FACE)
    sh = RL.Shuttle()
    sh.body_sides = (0,)
    rows = np.asarray(S["rows"][i], float)
    kp, kd = np.asarray(S["kp"], float), np.asarray(S["kd"], float)
    out = {"first": 0}
    for k in range(K_STEPS):
        if k == int(S["k_launch"][i]):
            sh.launch(np.asarray(S["p0"][i], float), np.asarray(S["v0"][i], float), hitter=0)
        why = w.arb.plan(w.data, ["legs", "waist", "arms"], rows[k:k + 1], kp=kp, kd=kd)
        assert why is None, why
        RL.step_all([w], sh)
        ev = sh.events
        if ev and out["first"] == 0:
            e = ev[0]
            out["first"] = {"hit": 1, "net": 2, "land": 3, "body": 4}[e["kind"]]
            if e["kind"] == "hit":
                out.update(pos=e["pos"], v_out=e["v_out"], off=e["offcentre"], rim=e["rim"], m_eff=e["m_eff"],
                           head_vel=e["head_vel"], step=e["k"])
                if sh.live:
                    P, V, how = C.predict(sh.p, sh.v)
                    if how == "floor":
                        a, b = (P[-2] if len(P) > 1 else np.asarray(sh.p)), P[-1]
                        f = a[2] / (a[2] - b[2]) if a[2] != b[2] else 1.0
                        L = a + f * (b - a)
                        out.update(ret_kind=3, ret_end=[float(L[0]), float(L[1]), 0.0],
                                   ret_good=bool(C.COURT.in_court(L[0], L[1], +1)))
                    else:
                        x = C.net_cross(P[-2] if len(P) > 1 else sh.p, P[-1])
                        out.update(ret_kind=2, ret_end=[float(x[0]), 0.0, float(x[1])], ret_good=False)
                else:
                    later = [x for x in ev[1:]]
                    out.update(ret_kind={"net": 2, "land": 3, "body": 4}.get(later[0]["kind"], 0) if later else 0,
                               ret_end=[0.0, 0.0, 0.0], ret_good=False)
                break
            break
    out["pelvis_z"] = float(w.data.xpos[w.pelvis[0]][2])
    return out


def run_cpu(S: dict, sensing: bool = False, procs: int = 8) -> dict:
    n = len(S["x"])
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(_cpu_one, [(i, S, sensing) for i in range(n)], chunksize=4)
    else:
        res = [_cpu_one((i, S, sensing)) for i in range(n)]
    return {"res": res}


def flight_cpu(F: dict) -> dict:
    import court as C
    import rally as RL
    out = []
    for p, v in zip(F["p"], F["v"]):
        sh = RL.Shuttle()
        sh.launch(p, v, hitter=None)
        k = 0
        while sh.live and k < 60000:
            sh.substep([], k)
            k += 1
        e = sh.events[-1] if sh.events else {"kind": "air"}
        out.append({"kind": e["kind"], "end": [e.get("x", 0.0), e.get("y", 0.0)], "t": k * C.SHUTTLE_DT})
    return {"res": out}


def _cpu_subprocess(kind: str, payload: dict, sensing: bool, procs: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "in.npz"), os.path.join(td, "out.json")
        np.savez(a, **{k: np.asarray(v) for k, v in payload.items()})
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([SPORT, ROOT, HERE] + [
            p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])}
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", kind, "--inp", a, "--out", b,
                        "--procs", str(procs)] + (["--sensing"] if sensing else []), check=True, env=env, cwd=SPORT)
        return json.load(open(b))


# ------------------------------------------------------------------------------------------------ the comparison
def compare_flight(F: dict, Cp: dict) -> dict:
    g_end = np.asarray(F["end"])[:, :2]
    g_ev = np.asarray(F["event"])
    c_end = np.array([r["end"] for r in Cp["res"]])
    c_kind = [r["kind"] for r in Cp["res"]]
    land = np.array([(e == 3) and (k == "land") for e, k in zip(g_ev, c_kind)])
    d = np.linalg.norm(g_end[land] - c_end[land], axis=1) * 1000
    tg = np.asarray(F["t"])[land]
    tc = np.array([r["t"] for r in Cp["res"]])[land]
    return {"n": len(g_ev), "both_land": int(land.sum()),
            "kind_agree": float(np.mean([(e == 3) == (k == "land") for e, k in zip(g_ev, c_kind)])),
            "land_mm": {"median": float(np.median(d)), "p95": float(np.percentile(d, 95)), "max": float(d.max())},
            "time_ms": {"max": float(np.abs(tg - tc).max() * 1000)}}


def compare_contact(G: dict, Cp: dict) -> dict:
    res = Cp["res"]
    n = len(res)
    gf = np.asarray(G["first"])
    cf = np.array([r["first"] for r in res])
    hit_g, hit_c = gf == 1, cf == 1
    both = hit_g & hit_c
    out = {"n": n, "first_event_agree": float(np.mean(gf == cf)), "hit_agree": float(np.mean(hit_g == hit_c)),
           "hits_twin": int(hit_g.sum()), "hits_match": int(hit_c.sum()), "both_hit": int(both.sum()),
           "events_twin": {k: int((gf == i).sum()) for i, k in enumerate(("none", "hit", "net", "land", "body"))},
           "events_match": {k: int((cf == i).sum()) for i, k in enumerate(("none", "hit", "net", "land", "body"))}}
    if both.any():
        idx = np.flatnonzero(both)
        dv = np.array([np.linalg.norm(np.asarray(G["v_out"][i]) - np.asarray(res[i]["v_out"])) for i in idx])
        dp = np.array([np.linalg.norm(np.asarray(G["pos"][i]) - np.asarray(res[i]["pos"])) for i in idx]) * 1000
        dm = np.array([abs(G["m_eff"][i] - res[i]["m_eff"]) / max(1e-9, res[i]["m_eff"]) for i in idx])
        do = np.array([abs(G["off"][i] - res[i]["off"]) for i in idx]) * 1000
        dh = np.array([np.linalg.norm(np.asarray(G["head_vel"][i]) - np.asarray(res[i]["head_vel"])) for i in idx])
        sp = np.array([np.linalg.norm(res[i]["v_out"]) for i in idx])
        gg = np.array([bool(G["ret_good"][i]) for i in idx])
        cg = np.array([bool(res[i].get("ret_good", False)) for i in idx])
        rl = [i for i in idx if G["ret_kind"][i] == 3 and res[i].get("ret_kind") == 3]
        dl = np.array([np.linalg.norm(np.asarray(G["ret_end"][i][:2]) - np.asarray(res[i]["ret_end"][:2]))
                       for i in rl]) * 1000
        q = lambda x: {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}  # noqa
        out.update(v_out_ms=q(dv), v_out_speed_ms=q(sp), contact_mm=q(dp), m_eff_rel=q(dm), offcentre_mm=q(do),
                   head_vel_ms=q(dh), good_agree=float(np.mean(gg == cg)), good_twin=int(gg.sum()),
                   good_match=int(cg.sum()), ret_land_mm=q(dl) if len(dl) else None)
    dis = np.flatnonzero(hit_g != hit_c)
    out["disagree_offcentre_mm"] = [round(1000 * float(G["off"][i] if hit_g[i] else res[i].get("off", -1)), 1)
                                    for i in dis[:40]]
    return out


# ------------------------------------------------------------------------------------------------ a coarse contact model
def coarse_contact(S: dict, G: dict, m_nominal: float | None = None) -> dict:
    """The contact as a twin without the match's details would do it (PPTRAIN-G1's diag/train_recv.py, 11-02): the
    racket's head centre and normal at the control steps only (10 ms), interpolated over ten 1 ms parts, the head's
    velocity the centre's finite difference over the control step (no rotation, no J qvel), a nominal effective mass
    (contact.M_NOMINAL), no body; the strings' oval. On the twin's own racket paths (G racket_c / racket_n / racket_h)
    and the same launches."""
    import contact as CT
    import court as C
    m_n = CT.M_NOMINAL if m_nominal is None else m_nominal
    n = len(S["x"])
    out = {"hit": np.zeros(n, bool), "v_out": np.zeros((n, 3)), "good": np.zeros(n, bool)}
    Rc, Rn, Rh = G["racket_c"], G["racket_n"], G["racket_h"]
    for i in range(n):
        p, v = np.asarray(S["p0"][i], float), np.asarray(S["v0"][i], float)
        for k in range(int(S["k_launch"][i]), K_STEPS):
            c0, c1, n0, n1 = Rc[i, k], Rc[i, k + 1], Rn[i, k], Rn[i, k + 1]
            h0, h1 = Rh[i, k], Rh[i, k + 1]
            vh = (c1 - c0) / 0.01
            done = False
            for j in range(1, 11):
                f, fp = j / 10.0, (j - 1) / 10.0
                ci, cp = c0 + f * (c1 - c0), c0 + fp * (c1 - c0)
                ni, npv = n0 + f * (n1 - n0), n0 + fp * (n1 - n0)
                ni, npv = ni / np.linalg.norm(ni), npv / np.linalg.norm(npv)
                p1, v1 = (np.array(x) for x in C.sh_step(p, v))
                s0, s1 = (p - cp) @ npv, (p1 - ci) @ ni
                if s0 * s1 <= 0 and not (s0 == 0 and s1 == 0) and p1[1] < 0:
                    fr = s0 / (s0 - s1) if s0 != s1 else 0.0
                    ps, pc = p + fr * (p1 - p), cp + fr * (ci - cp)
                    nn = npv + fr * (ni - npv)
                    nn /= np.linalg.norm(nn)
                    r = ps - pc
                    rp = r - (r @ nn) * nn
                    off = np.linalg.norm(rp)
                    hh = h0 + (fp + fr * (f - fp)) * (h1 - h0)
                    hh = hh - (hh @ nn) * nn
                    hh /= np.linalg.norm(hh)
                    rho = CT.rim(rp @ np.cross(nn, hh), rp @ hh)
                    if rho <= 1.0:
                        vo, _, info = CT.impact(vh, v1, nn, m_n, m_n, off, rho=rho)
                        if info["approach"] > 0:
                            out["hit"][i] = True
                            out["v_out"][i] = vo
                            P, V, how = C.predict(ps, vo)
                            if how == "floor":
                                a, b = (P[-2] if len(P) > 1 else ps), P[-1]
                                L = a + (a[2] / (a[2] - b[2]) if a[2] != b[2] else 1.0) * (b - a)
                                out["good"][i] = bool(C.COURT.in_court(L[0], L[1], +1))
                            done = True
                            break
                if p1[2] <= 0 or C.net_cross(p, p1) is not None:
                    done = True
                    break
                p, v = p1, v1
            if done:
                break
    return out


def compare_coarse(Co: dict, Cp: dict) -> dict:
    res = Cp["res"]
    hit_c = np.array([r["first"] == 1 for r in res])
    both = Co["hit"] & hit_c
    dv = np.array([np.linalg.norm(Co["v_out"][i] - np.asarray(res[i]["v_out"])) for i in np.flatnonzero(both)])
    cg = np.array([bool(res[i].get("ret_good", False)) for i in np.flatnonzero(both)])
    q = lambda x: {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}  # noqa
    return {"hit_agree": float(np.mean(Co["hit"] == hit_c)), "hits_coarse": int(Co["hit"].sum()),
            "hits_match": int(hit_c.sum()), "both_hit": int(both.sum()), "v_out_ms": q(dv) if len(dv) else None,
            "good_agree": float(np.mean(Co["good"][both] == cg)) if both.any() else None,
            "good_coarse": int(Co["good"][both].sum()), "good_match": int(cg.sum())}


def check(rep: dict, tol: dict = TOL) -> list[str]:
    bad = []
    f, c = rep["flight"], rep["contact"]
    if f["land_mm"]["max"] > tol["flight_land_mm"]:
        bad.append(f"flight: landing {f['land_mm']['max']:.2f} mm > {tol['flight_land_mm']}")
    if c["hit_agree"] < tol["hit_agree"]:
        bad.append(f"contact: hit agreement {c['hit_agree']:.3f} < {tol['hit_agree']}")
    if c.get("v_out_ms", {}).get("median", 0) > tol["vout_median_ms"]:
        bad.append(f"contact: median |dv_out| {c['v_out_ms']['median']:.3f} > {tol['vout_median_ms']}")
    if c.get("v_out_ms", {}).get("p95", 0) > tol["vout_p95_ms"]:
        bad.append(f"contact: p95 |dv_out| {c['v_out_ms']['p95']:.3f} > {tol['vout_p95_ms']}")
    if c.get("good_agree", 1.0) < tol["good_agree"]:
        bad.append(f"contact: return judgement agreement {c['good_agree']:.3f} < {tol['good_agree']}")
    return bad


def run(n: int = 1024, n_flight: int = 2048, seed: int = 0, sensing: bool = False, device: str = "cuda:0",
        procs: int = 8, coarse: bool = False) -> dict:
    t0 = time.time()
    F = flight_gpu(n_flight, seed, device)
    Fc = _cpu_subprocess("flight", {"p": F["p"], "v": F["v"]}, sensing, procs)
    S = make_samples(n, seed, device)
    G = run_gpu(S, sensing, device)
    Cc = _cpu_subprocess("contact", S, sensing, procs)
    import torch
    rep = {"flight": compare_flight(F, Fc), "contact": compare_contact(G, Cc), "sensing": sensing, "seed": seed,
           "coarse_contact": compare_coarse(coarse_contact(S, G), Cc) if coarse else None,
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "wall_s": round(time.time() - t0, 1), "tolerances": TOL}
    rep["failures"] = check(rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--n-flight", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sensing", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--coarse", action="store_true", help="also the coarse contact model (coarse_contact)")
    ap.add_argument("--cpu-side", default=None)
    ap.add_argument("--inp", default=None)
    a = ap.parse_args(argv)
    if a.cpu_side:
        z = np.load(a.inp, allow_pickle=False)
        S = {k: z[k] for k in z.files}
        r = flight_cpu(S) if a.cpu_side == "flight" else run_cpu(S, a.sensing, a.procs)
        json.dump(r, open(a.out, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        return
    rep = run(a.n, a.n_flight, a.seed, a.sensing, a.device, a.procs, a.coarse)
    s = json.dumps(rep, indent=1)
    if a.out:
        open(a.out, "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
