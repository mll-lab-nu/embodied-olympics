"""Parity of the twin's world (seat/lib/table_twin.py TableTwin) with the match's own (sim/g1duel.py Game on
sim/g1world.py World, MuJoCo 3.3.7): the same initial conditions, the same rows, many seeded samples. Joint sensing off
on both sides (each side would draw its own noise). Three trials:

  flight   your robot standing in the ready pose, the opponent's incoming balls (ShotSampler rally shots and services,
           and as many random shots: out, net, long, short). The match world starts the ball at control step 0 with
           the point in play as the referee has it after the opponent's hit; the twin takes the state the match world
           has at a step k_x (1-3; read at the end of step k_x - 1) and launches it with launch(..., at_step=k_x)
           (between_worlds). Compared: the ball every control step, the referee's ball events (kind and step) and the
           point (winner and reason).
  serve    your service with the robot standing: tosses (pos, height) through the match's toss and the twin's serve();
           the toss is not struck (the ServeJudge's verdict on the dropped toss, or on what it touches).
  contact  a random swing of the waist and the right arm (the same rows on both sides) and a ball aimed at the racket
           face near its centre on a dry run of the twin (kind FREE in the twin, the bare World on the CPU: no
           referee): blade contact or not, the ball's velocity and spin at the end of the contact's control step, its
           position 20 control steps later.

    /opt/train/bin/python seat/table_parity.py --n 256 --out report.json      (RO_MATCH_PYTHON: a python3 with the
                                                                              match's MuJoCo 3.3.7)
The match side runs in a subprocess with the match's Python (--cpu-side), in parallel processes (--procs).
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
for _p in (os.path.join(SPORT, "sim"), ROOT, os.path.join(HERE, "lib")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

K_FLIGHT = 160                     # control steps per flight sample (1.6 s)
K_SERVE = 140
K_CONTACT = 60
WAIST, RARM = slice(12, 15), slice(22, 29)
BACK = 0.35                        # contact trial: the robot this far behind home (in the ready pose at home its right
                                   # wrist rests on the table's end: a collision reflex at 0.11 s, on both sides)
# stated tolerances (measured: the report's numbers; see the sport's README and the seat's notes)
P95_MIN_N = 100
TOL = {"flight_mm": 0.05,          # the ball before its first contact, max over every sample (mm)
       "bounce_mm_p95": 0.5,       # the ball through its table bounces, until its first other contact (net, blade,
                                   # robot, floor), the point's end or the events differ: p95 over the samples (mm),
                                   # checked from P95_MIN_N flight samples (in fewer, one sample is the p95)
       "bounce_mm_median": 0.05,   # the same, median (every run)
       "events_agree": 0.95,       # samples whose event sequences (kinds in order) are the same
       "outcome_agree": 0.95,      # samples whose point (winner, reason) is the same
                                   # (reported, no tolerance: the same steps too; after a blade contact the ball
                                   # differs by mm and a decision on its position can fall one step apart)
       "serve_agree": 0.95,        # serve trial: the same verdict, reason and step
       "hit_agree": 0.9,           # contact trial: blade contact in both or in neither
       "vout_median_ms": 0.05,     # contact trial: the ball's velocity after the contact (m/s), median and p95
       "vout_p95_ms": 0.5}


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


def ready_gains():
    """The ready pose's gains with stiff legs (kp 300, kd 6: the robot stands still, clear of the table; with the
    ready gains alone it sinks and leans on the table, a collision reflex on both sides at the same step)."""
    import g1world as GW
    kp, kd = np.asarray(GW.READY_KP, float).copy(), np.asarray(GW.READY_KD, float).copy()
    kp[:12], kd[:12] = 300.0, 6.0
    return kp, kd


class _Ear:
    """The referee's ball events as they happen (g1duel.Game.listeners; Game.events restarts with every point)."""

    def __init__(self):
        self.ev = []

    def heard(self, ev):
        self.ev.append([int(ev["k"]), ev["kind"]])


# ------------------------------------------------------------------------------------------------ the match side
def _cpu_flight(s: dict) -> dict:
    import g1duel as GD
    import serve as SV
    G = GD.Game(seed=1, sides=("A",))
    r = G.W.robots["A"]
    r.arb.sense = None
    kp, kd = ready_gains()
    row = np.asarray(s["row"], float)
    kx = int(s["kx"])
    rs = G.rs
    rs.update(state="live", server="B", receiver="A", expect="A", last_hitter="B", bounces={"A": 0, "B": 0},
              last_event_k=kx, played_k=0)
    rs["serve"]["open_k"] = kx
    if s["kind"] == 1:                                         # the opponent's service, just struck
        j = SV.ServeJudge(0)
        j.projected, j.struck, j.strike = True, True, {"k": kx, "pos": [0.0, 0.0, 0.0]}
        rs["serve"].update(judge=j, phase="struck", toss={"world": [0.0, 0.0, 0.0]})
        rs["serve_phase"] = True
        G.serve_log.append({"point": 0, "server": "B"})
    else:
        rs["serve_phase"] = False
        rs["serve"]["phase"] = "in play"
    G.W.set_ball(np.asarray(s["p"], float), np.asarray(s["v"], float), np.asarray(s["w"], float))
    ear = _Ear()
    G.listeners.append(ear)
    out = {"ball": [], "state_kx": None, "events": [], "point": None, "rfx": []}
    for k in range(K_FLIGHT):
        if k == kx:
            p, v, w = G.W.ball()
            out["state_kx"] = [p.tolist(), v.tolist(), w.tolist()]
        G.install("A", {"type": "joints", "q": row[None], "kp": kp, "kd": kd})
        n0, r0 = len(G.points), r.n_reflex + r.falls
        G.step()
        out["ball"].append(G.d.qpos[0:3].tolist())
        if r.n_reflex + r.falls > r0:
            out["rfx"].append(k)
        if len(G.points) > n0:
            pt = G.points[-1]
            out["point"] = [pt["winner"], pt["how"], G.k]
            break
    out["events"] = ear.ev
    return out


def _cpu_serve(s: dict) -> dict:
    import g1duel as GD
    G = GD.Game(seed=1, sides=("A",))
    G.W.robots["A"].arb.sense = None
    kp, kd = ready_gains()
    row = np.asarray(s["row"], float)
    G.rs["serve"]["open_k"] = 0
    ear = _Ear()
    G.listeners.append(ear)
    res = G.toss("A", list(s["pos"]), float(s["height"]))
    out = {"refused": res.get("rejected"), "events": [], "point": None, "ball": []}
    if out["refused"]:
        return out
    for k in range(K_SERVE):
        G.install("A", {"type": "joints", "q": row[None], "kp": kp, "kd": kd})
        n0 = len(G.points)
        G.step()
        out["ball"].append(G.d.qpos[0:3].tolist())
        if len(G.points) > n0:
            pt = G.points[-1]
            out["point"] = [pt["winner"], pt["how"], G.k]
            break
    out["events"] = ear.ev
    return out


def _cpu_contact(s: dict) -> dict:
    import g1world as GW
    import mujoco
    W = GW.World(("A",), sensing_seed=1)
    r = W.robots["A"]
    r.arb.sense = None
    W.d.qpos[r.root_q + 1] -= BACK
    W.set_ball(np.array([0.0, -9.0, 4.0]), np.zeros(3), np.zeros(3))      # parked as the twin parks it (g1duel.HIDE)
    mujoco.mj_forward(W.m, W.d)
    kp, kd = ready_gains()
    rows = np.asarray(s["rows"], float)
    kl = int(s["k_launch"])
    out = {"ball": [], "contact": None, "after": None, "rfx": []}
    for k in range(K_CONTACT):
        if k == kl:
            W.set_ball(np.asarray(s["p"], float), np.asarray(s["v"], float), np.zeros(3))
        r.command(W.d, q=rows[k][None], kp=kp, kd=kd)
        hit = []
        r0 = r.n_reflex + r.falls
        W.step(scan=lambda c: hit.extend(kind for kind, _ in c))
        if r.n_reflex + r.falls > r0:
            out["rfx"].append(k)
        if k < kl:
            W.set_ball(np.array([0.0, -9.0, 4.0]), np.zeros(3), np.zeros(3))
        out["ball"].append(W.d.qpos[0:3].tolist())
        if out["contact"] is None and "paddle_A" in hit:
            out["contact"] = k
        if out["contact"] is not None and k == out["contact"] + 1 and out["after"] is None:
            p, v, w = W.ball()
            out["after"] = [v.tolist(), w.tolist()]
    return out


def cpu_side(inp: str, outp: str, procs: int):
    S = json.load(open(inp))
    jobs = [("flight", s) for s in S["flight"]] + [("serve", s) for s in S["serve"]] + \
        [("contact", s) for s in S["contact"]]
    fn = {"flight": _cpu_flight, "serve": _cpu_serve, "contact": _cpu_contact}
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.starmap(_run_one, [(t, s) for t, s in jobs])
    else:
        res = [fn[t](s) for t, s in jobs]
    out = {"flight": [], "serve": [], "contact": []}
    for (t, _), r in zip(jobs, res):
        out[t].append(r)
    import mujoco
    out["mujoco"] = mujoco.__version__
    json.dump(out, open(outp, "w"))


def _run_one(t, s):
    return {"flight": _cpu_flight, "serve": _cpu_serve, "contact": _cpu_contact}[t](s)


# ------------------------------------------------------------------------------------------------ the twin side
def make_samples(n_flight: int, n_serve: int, n_contact: int, seed: int, device: str) -> dict:
    import torch
    import table_twin as TT
    rng = np.random.default_rng(seed)
    S = TT.ShotSampler(device=device, seed=seed, batch=max(64, min(512, 2 * n_flight)))
    row = TT.READY_Q.tolist()
    flight = []
    nl = n_flight // 2
    if nl:
        a = S.rally(nl - nl // 3)
        b = S.serves(nl // 3)
        for d_, kind in ((a, 0), (b, 1)):
            for i in range(d_["p"].shape[0]):
                flight.append({"p": d_["p"][i].tolist(), "v": d_["v"][i].tolist(), "w": d_["w"][i].tolist(),
                               "kind": kind})
    while len(flight) < n_flight:                                  # random shots: any outcome
        p = [rng.uniform(-0.9, 0.9), rng.uniform(0.2, 2.2), rng.uniform(-0.2, 0.6)]
        sp, el, az = rng.uniform(2, 14), math.radians(rng.uniform(-25, 45)), math.radians(rng.uniform(-115, -65))
        v = [sp * math.cos(el) * math.cos(az), sp * math.cos(el) * math.sin(az), sp * math.sin(el)]
        a = rng.normal(size=3)
        flight.append({"p": p, "v": v, "w": (a / np.linalg.norm(a) * rng.uniform(0, 150)).tolist(),
                       "kind": int(rng.random() < 0.3)})
    for f in flight:
        f["kx"] = int(rng.integers(1, 4))
        f["row"] = row
    serve = []
    for i in range(n_serve):
        home = TT.HOME
        pos = [home[0] + rng.uniform(-0.6, 0.6), rng.uniform(-2.3, -1.40), rng.uniform(0.02, 0.6)]
        serve.append({"pos": pos, "height": float(np.round(rng.uniform(0.15, 0.8), 2)), "row": row})
    contact = make_contact_samples(n_contact, rng, device) if n_contact else []
    del torch
    return {"flight": flight, "serve": serve, "contact": contact}


def make_contact_samples(n: int, rng, device: str) -> list:
    """n swings with a ball aimed at the racket face (a dry run of the twin gives the racket's path)."""
    import torch
    import table_twin as TT
    from bodies.gpu.chain import Chain
    ch = Chain.from_json(TT.CHAIN)
    ch.sensing = None
    rest = np.asarray(TT.READY_Q, float)
    lo, hi = np.asarray(ch.lo, float), np.asarray(ch.hi, float)
    span = (hi - lo) * 0.5
    rows = np.repeat(rest[None, None, :], K_CONTACT, 1).repeat(n, 0)
    k_s, n_sw = rng.integers(8, 20, n), rng.integers(12, 30, n)
    for i in range(n):
        tgt = rest.copy()
        tgt[WAIST] = rest[WAIST] + rng.uniform(-1, 1, 3) * np.array([0.6, 0.15, 0.2])
        tgt[RARM] = rest[RARM] + rng.uniform(-0.4, 0.4, 7) * span[RARM]
        tgt = np.clip(tgt, lo, hi)
        for k in range(K_CONTACT):
            s = (k - k_s[i]) / n_sw[i]
            w = 0.0 if s <= 0 else (1.0 if s >= 1 else 0.5 - 0.5 * math.cos(math.pi * s))
            rows[i, k] = rest + w * (tgt - rest)
    tw = TT.TableTwin(TT.MODEL, ch, num_envs=n, device=device, graph=False)
    tw.reset(pos=_back(tw))
    kp, kd = (torch.as_tensor(x, dtype=torch.float32, device=tw.dev) for x in ready_gains())
    R = torch.as_tensor(rows, dtype=torch.float32, device=tw.dev)
    Cc, Nn = [], []
    for k in range(K_CONTACT):
        tw.step(R[:, k], kp=kp, kd=kd)
        c, nn = tw.racket()
        Cc.append(c.cpu().numpy())
        Nn.append(nn.cpu().numpy())
    Cc, Nn = np.stack(Cc, 1), np.stack(Nn, 1)
    out = []
    for i in range(n):
        k_c = int(rng.integers(k_s[i] + 2, min(K_CONTACT - 25, k_s[i] + n_sw[i] + 3)))
        p_c, nrm = Cc[i, k_c].copy(), Nn[i, k_c]
        a = np.cross(nrm, [0.0, 0.0, 1.0])
        a /= max(np.linalg.norm(a), 1e-9)
        b = np.cross(nrm, a)
        rad, th = 0.06 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        p_c += rad * math.cos(th) * a + rad * math.sin(th) * b
        side = 1.0 if rng.random() < 0.5 else -1.0
        dirn = -side * nrm + rng.normal(size=3) * 0.2
        dirn /= np.linalg.norm(dirn)
        sp = rng.uniform(2.0, 6.0)
        lead = int(rng.integers(3, 8))
        k_l = k_c - lead
        p0 = p_c - dirn * sp * lead * 0.01 + np.array([0.0, 0.0, 0.5 * 9.81 * (lead * 0.01) ** 2])
        v0 = dirn * sp                                      # (gravity: p0 raised by its drop over the lead time)
        out.append({"rows": rows[i].tolist(), "k_launch": k_l, "p": p0.tolist(), "v": v0.tolist()})
    return out


def _back(tw):
    import torch
    import table_twin as TT
    return torch.tensor([float(TT.HOME[0]), float(TT.HOME[1]) - BACK, float(tw.base_z)], device=tw.dev)


def twin_side(S: dict, device: str) -> dict:
    import torch
    import table_twin as TT
    from bodies.gpu.chain import Chain
    ch = Chain.from_json(TT.CHAIN)
    ch.sensing = None
    kp, kd = ready_gains()
    out = {}
    for trial in ("flight", "serve", "contact"):
        X = S[trial]
        n = len(X)
        if not n:
            out[trial] = []
            continue
        log: list = []
        tw = TT.TableTwin(TT.MODEL, ch, num_envs=n, device=device, graph=False, log=log)
        KP = torch.as_tensor(kp, dtype=torch.float32, device=tw.dev)
        KD = torch.as_tensor(kd, dtype=torch.float32, device=tw.dev)
        res = [{"ball": [], "events": [], "point": None} for _ in range(n)]
        if trial == "flight":
            for kind in (0, 1):
                ids = [i for i, x in enumerate(X) if x["kind"] == kind and x["state_kx"] is not None]
                if ids:
                    ks = torch.as_tensor([X[i]["kx"] for i in ids])
                    st = [X[i]["state_kx"] for i in ids]
                    tw.launch(ids, torch.tensor([s[0] for s in st]), torch.tensor([s[1] for s in st]),
                              torch.tensor([s[2] for s in st]), kind=TT.SERVE if kind else TT.RALLY, at_step=ks)
            rows = torch.as_tensor(np.array([x["row"] for x in X]), dtype=torch.float32, device=tw.dev)
            K = K_FLIGHT
        elif trial == "serve":
            for i, x in enumerate(X):
                bad = tw.serve([i], x["pos"], x["height"])
                res[i]["refused"] = bad[0][1] if bad else None
            rows = torch.as_tensor(np.array([x["row"] for x in X]), dtype=torch.float32, device=tw.dev)
            K = K_SERVE
        else:
            tw.reset(pos=_back(tw))
            R = torch.as_tensor(np.array([x["rows"] for x in X]), dtype=torch.float32, device=tw.dev)
            for i, x in enumerate(X):
                tw.launch([i], x["p"], x["v"], kind=TT.FREE, at_step=x["k_launch"])
            K = K_CONTACT
            after = [None] * n
            contact = [None] * n
        for k in range(K):
            r0 = (tw.reflexes + tw.falls).cpu().numpy()
            tw.step(R[:, k] if trial == "contact" else rows, kp=KP, kd=KD)
            for i in np.nonzero((tw.reflexes + tw.falls).cpu().numpy() > r0)[0]:
                res[i].setdefault("rfx", []).append(k)
            bp = tw.ball_pos.cpu().numpy()
            if trial == "contact":
                hn = tw.hit_now.cpu().numpy()
                for i in range(n):
                    if contact[i] is None and hn[i]:
                        contact[i] = k
                    if contact[i] is not None and k == contact[i] + 1 and after[i] is None:
                        after[i] = [tw.ball_vel[i].tolist(), tw.ball_spin[i].tolist()]
            for i in range(n):
                res[i]["ball"].append(bp[i].tolist())
        for e in log:
            if e[2] == "point":
                if res[e[0]]["point"] is None:
                    res[e[0]]["point"] = [e[3], TT.CODES[e[4]] if isinstance(e[4], int) else e[4], e[1]]
            else:
                res[e[0]]["events"].append([e[1], e[2]])
        if trial == "contact":
            for i in range(n):
                res[i]["contact"], res[i]["after"] = contact[i], after[i]
        for i in range(n):
            res[i].setdefault("rfx", [])
        out[trial] = res
    return out


# ------------------------------------------------------------------------------------------------ comparing
HOW = [("let the ball bounce twice", "double_bounce"), ("expedite", "expedite"), ("hit its own half", "own_half"),
       ("(volley)", "volley"), ("touched the ball twice", "double_touch"), ("went out (it passed", "out_hit_robot"),
       ("hit A's robot (not the blade)", "hit_robot"), ("missed the ball", "missed"), ("shot went out", "out"),
       ("touched the net assembly", "net_touch"), ("was not decided", "time_limit"), ("obstructed", "obstruction"),
       ("repeated_let", "repeated_let"), ("let:", "let")]


def match_code(how: str) -> str:
    if how.startswith("serve_fault:"):
        return how.split(":")[0] + ":" + how.split(":")[1]
    for key, code in HOW:
        if key in how:
            return code
    return "?" + how


def match_point(pt):
    """The match's point as the twin's (winner 0 you / 1 the opponent / -1 let, reason, step)."""
    if pt is None:
        return None
    w, how, k = pt
    return [{"A": 0, "B": 1, None: -1}[w], match_code(how), k]


def compare(S, cpu, tw) -> dict:
    rep = {"tolerances": TOL, "failures": [], "match_mujoco": cpu.get("mujoco")}
    # flight
    F = []
    for s, c, t in zip(S["flight"], cpu["flight"], tw["flight"]):
        kx = s["kx"]
        ce = [e for e in c["events"]]
        te = [e for e in t["events"]]
        first = min([e[0] for e in ce] + [K_FLIGHT])
        n = min(len(c["ball"]) - (c["point"] is not None), len(t["ball"]))   # (the point's step: parked)
        if t["point"] is not None:
            n = min(n, t["point"][2] - 1)
        cb, tb = np.asarray(c["ball"][:n]), np.asarray(t["ball"][:n])
        err = np.abs(cb - tb).max(-1) if n else np.zeros(0)
        same_ev = [e[1] for e in ce] == [e[1] for e in te]
        cp, tp = match_point(c["point"]), t["point"]
        upto = n
        for a, b in zip(ce, te):
            if a != b:
                upto = min(upto, a[0], b[0])
                break
        other = [e[0] for e in ce if e[1] not in ("table_A", "table_B")]
        tab = min([upto] + other)                           # through the table bounces only
        F.append({"kind": s["kind"], "skip": first < kx or c["state_kx"] is None,
                  "flight_mm": _mm(err[kx:first]), "bounce_mm": _mm(err[kx:tab]), "until_mm": _mm(err[kx:upto]),
                  "events_same": same_ev, "steps_same": ce == te and (cp is None) == (tp is None) and
                  (cp is None or cp[2] == tp[2]),
                  "outcome_same": (cp and cp[:2]) == (tp and tp[:2]),
                  "cpu_point": match_point(c["point"]), "twin_point": t["point"],
                  "robot_same": [x for x in c["rfx"] if x < n] == [x for x in t["rfx"] if x < n],
                  "rfx": len([x for x in c["rfx"] if x < n])})
    ok = [f for f in F if not f["skip"]]
    if ok:
        fl = np.array([f["flight_mm"] for f in ok])
        un = np.array([f["until_mm"] for f in ok])
        bo = np.array([f["bounce_mm"] for f in ok])
        rep["flight"] = {"n": len(ok), "skipped": len(F) - len(ok), "flight_mm_max": float(fl.max()),
                         "bounce_mm_median": float(np.median(bo)), "bounce_mm_p95": float(np.percentile(bo, 95)),
                         "bounce_mm_max": float(bo.max()),
                         "until_mm_median": float(np.median(un)), "until_mm_p95": float(np.percentile(un, 95)),
                         "until_mm_max": float(un.max()),
                         "events_agree": float(np.mean([f["events_same"] for f in ok])),
                         "outcome_agree": float(np.mean([f["outcome_same"] for f in ok])),
                         "steps_agree": float(np.mean([f["steps_same"] for f in ok])),
                         "robot_agree": float(np.mean([f["robot_same"] for f in ok])),
                         "reflexes": int(sum(f["rfx"] for f in ok)),
                         "codes": _count([f["cpu_point"][1] if f["cpu_point"] else "open" for f in ok]),
                         "differ": [(i, f["cpu_point"], f["twin_point"]) for i, f in enumerate(F)
                                    if not f["skip"] and not f["outcome_same"]][:10],
                         "worst": [(i, round(F[i]["until_mm"], 3), cpu["flight"][i]["events"], F[i]["cpu_point"])
                                   for i in sorted((i for i, f in enumerate(F) if not f["skip"]),
                                                   key=lambda i: -F[i]["until_mm"])[:6]]}
        r = rep["flight"]
        if r["flight_mm_max"] > TOL["flight_mm"]:
            rep["failures"].append(f"flight: ball before its first contact {r['flight_mm_max']:.4f} mm")
        if r["n"] >= P95_MIN_N and r["bounce_mm_p95"] > TOL["bounce_mm_p95"]:
            rep["failures"].append(f"flight: ball through its bounces p95 {r['bounce_mm_p95']:.3f} mm")
        if r["bounce_mm_median"] > TOL["bounce_mm_median"]:
            rep["failures"].append(f"flight: ball through its bounces median {r['bounce_mm_median']:.4f} mm")
        if r["events_agree"] < TOL["events_agree"]:
            rep["failures"].append(f"flight: events agree {r['events_agree']:.3f}")
        if r["outcome_agree"] < TOL["outcome_agree"]:
            rep["failures"].append(f"flight: outcomes agree {r['outcome_agree']:.3f}")
    # serve
    if S["serve"]:
        same, refused_same, codes, differ = [], [], [], []
        for i, (c, t) in enumerate(zip(cpu["serve"], tw["serve"])):
            refused_same.append(bool(c["refused"]) == bool(t.get("refused")))
            if c["refused"]:
                continue
            same.append(match_point(c["point"]) == t["point"] and c["events"] == t["events"])
            codes.append(match_point(c["point"])[1] if c["point"] else "open")
            if not same[-1]:
                differ.append((i, match_point(c["point"]), t["point"], c["events"], t["events"]))
        rep["serve"] = {"n": len(S["serve"]), "refused_agree": float(np.mean(refused_same)),
                        "served": len(same), "agree": float(np.mean(same)) if same else 1.0, "codes": _count(codes),
                        "differ": differ[:5]}
        if rep["serve"]["agree"] < TOL["serve_agree"] or rep["serve"]["refused_agree"] < 1.0:
            rep["failures"].append(f"serve: agree {rep['serve']['agree']:.3f}, refused {rep['serve']['refused_agree']}")
    # contact
    if S["contact"]:
        hit_same, dv, dw, d20, rfx_same = [], [], [], [], []
        for c, t in zip(cpu["contact"], tw["contact"]):
            hc, ht = c["contact"] is not None, t["contact"] is not None
            hit_same.append(hc == ht)
            rfx_same.append(c.get("rfx", []) == t.get("rfx", []))
            if hc and ht and c["after"] and t["after"] and c["contact"] == t["contact"]:
                dv.append(float(np.abs(np.subtract(c["after"][0], t["after"][0])).max()))
                dw.append(float(np.abs(np.subtract(c["after"][1], t["after"][1])).max()))
                k20 = min(c["contact"] + 20, len(c["ball"]) - 1, len(t["ball"]) - 1)
                d20.append(1e3 * float(np.abs(np.subtract(c["ball"][k20], t["ball"][k20])).max()))
        rep["contact"] = {"n": len(S["contact"]), "hits": int(sum(c["contact"] is not None for c in cpu["contact"])),
                          "hit_agree": float(np.mean(hit_same)), "compared": len(dv),
                          "robot_agree": float(np.mean(rfx_same)),
                          "vout_median_ms": float(np.median(dv)) if dv else None,
                          "vout_p95_ms": float(np.percentile(dv, 95)) if dv else None,
                          "spin_median_rad_s": float(np.median(dw)) if dw else None,
                          "pos20_median_mm": float(np.median(d20)) if d20 else None,
                          "pos20_p95_mm": float(np.percentile(d20, 95)) if d20 else None}
        r = rep["contact"]
        if r["hit_agree"] < TOL["hit_agree"]:
            rep["failures"].append(f"contact: hit agree {r['hit_agree']:.3f}")
        if dv and (r["vout_median_ms"] > TOL["vout_median_ms"] or r["vout_p95_ms"] > TOL["vout_p95_ms"]):
            rep["failures"].append(f"contact: v_out median {r['vout_median_ms']:.4f}, p95 {r['vout_p95_ms']:.4f} m/s")
    return rep


def _mm(e):
    return 1e3 * float(e.max()) if e.size else 0.0


def _count(xs):
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def run(n_flight=48, n_serve=16, n_contact=16, seed=0, device=None, procs=8, dump=None) -> dict:
    """The whole parity: samples and the twin here (the kit's Python), the match side in RO_MATCH_PYTHON."""
    import torch
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    S = make_samples(n_flight, n_serve, n_contact, seed, dev)
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
        json.dump(S, open(a, "w"))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(SPORT, "sim"), ROOT, HERE] +
                                            [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", a, b, "--procs", str(procs)],
                       check=True, env=env)
        cpu = json.load(open(b))
    for s, c in zip(S["flight"], cpu["flight"]):
        s["state_kx"] = c["state_kx"]
    t1 = time.time()
    tw = twin_side(S, dev)
    rep = compare(S, cpu, tw)
    if dump:
        json.dump({"samples": S, "match": cpu, "twin": tw}, open(dump, "w"))
    rep.update(device=str(dev), seconds={"samples_and_match": round(t1 - t0, 1), "twin": round(time.time() - t1, 1)},
               n={"flight": n_flight, "serve": n_serve, "contact": n_contact}, seed=seed)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48, help="flight samples (serve and contact: a third each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None, help="write the samples and both sides' trajectories here (JSON)")
    ap.add_argument("--serve", type=int, default=None, help="serve samples (default --n / 3)")
    ap.add_argument("--contact", type=int, default=None, help="contact samples (default --n / 3)")
    ap.add_argument("--cpu-side", nargs=2, default=None)
    a = ap.parse_args(argv)
    if a.cpu_side:
        return cpu_side(a.cpu_side[0], a.cpu_side[1], a.procs)
    ns = max(1, a.n // 3) if a.serve is None else a.serve
    nc = max(1, a.n // 3) if a.contact is None else a.contact
    rep = run(a.n, ns, nc, a.seed, a.device, a.procs, a.dump)
    js = json.dumps(rep, indent=1)
    print(js)
    if a.out:
        open(a.out, "w").write(js)
    return 1 if rep["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
