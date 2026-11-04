"""G1ENG round 4: optimise a backhand-side swing on CPU (the match world, the G1 standing on the walking policy).

The swing is an existing backhand of rl/g1_strokes_base.json (default bh1) plus an offset of the right arm's 7
joints, piecewise linear over K keyframes spread from the stroke's start to its end; CMA-ES over those 7 * K
numbers. A rollout plays the swing at time scale 1.0 (as diag/strokecal.py measures the table) and reads the racket
at the contact row: the head's offset from the pelvis (robot frame), the face normal and the head velocity. The cost:

- the head at --target (robot frame, from the pelvis), weighted per axis;
- the return it gives two typical incoming shuttles (the toolkit's impact law, engref's flight model): deep and
  central in the far half, at least --net-clear over the net;
- head speed 2.5-4.5 m/s; falls; the offset's size.

    python3 diag/bhopt.py --policy rl/g1_walk.npz --target=-0.5,0.1,1.0 --name bh6 --out /tmp/bh6.json \
        [--base bh1] [--iters 60] [--pop 24] [--procs 16]
Writes {name: {"q", "contact_row", "rel", "normal", "vel", "cost", ...}} for rl/g1_strokes_base.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SPORT, "practice_player"))   # the Engineer reference (G1FIX 11-02)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

RIGHT = list(range(7, 14))
V_INS = (np.array([0.2, -2.0, -3.5]), np.array([0.0, -1.0, -5.0]))   # a serve's and a high shot's descent
_G = {}


def _init(policy, base, K):
    import walker_g1 as WK  # noqa: F401
    import walkcheck as WC  # noqa: F401
    d = json.load(open(os.path.join(SPORT, "rl", "g1_strokes_base.json")))["strokes"][base]
    _G.update(policy=policy, q0=np.asarray(d["q"], float), rc=int(d["contact_row"]), K=K)


def rows_of(x):
    q0, K = _G["q0"], _G["K"]
    n = len(q0)
    knots = np.linspace(0, n - 1, K)
    off = np.stack([np.interp(np.arange(n), knots, x[j * K:(j + 1) * K]) for j in range(7)], -1)
    q = q0.copy()
    q[:, RIGHT] += off
    return q


def rollout(x, lead=60):
    import walker_g1 as WK
    import walkcheck as WC
    rows = rows_of(np.asarray(x, float))
    rc = _G["rc"]
    sim = WC.Sim(_G["policy"], 1, 0)
    sim.place(0.0, -1.6)
    out = None
    for i in range(lead + len(rows) + 10):
        if i % 2 == 0:
            r = sim.robot()
            row15 = sim.wk.step(r, (0.0, 0.0, 0.0))
            body = WK.Walker.plan(row15)
            if i == lead:
                body = {"type": "plan", "groups": ["legs", "waist", "arms"],
                        "q": [[round(float(v), 5) for v in row15] + [round(float(y), 5) for y in a] for a in rows]}
            sim.send(body)
        sim.step()
        if sim.robot()["joint_layer"]["down"]:
            return None
        if sim.k - (lead + 1) == rc:
            c, n, v = sim.w.racket()
            st = sim.w.robot_state(0)
            a = st["yaw"] - math.pi / 2
            ca, sa = math.cos(-a), math.sin(-a)
            rf = lambda u: [ca * u[0] - sa * u[1], sa * u[0] + ca * u[1], u[2]]
            out = {"rel": rf([c[0] - st["x"], c[1] - st["y"], c[2]]), "normal": rf(list(n)), "vel": rf(list(v))}
    return out


def cost(args):
    x, target, w_ax, net_clear = args
    import contact as CT
    import engref as E
    import builtin_players as BP
    m = rollout(x)
    if m is None:
        return 1e3, None
    rel, n, v = np.array(m["rel"]), np.array(m["normal"]), np.array(m["vel"])
    c = BP.Court({})
    J = float(np.sum(w_ax * ((rel - target) / 0.03) ** 2))
    q = np.array([0.0 + rel[0], -1.6 + rel[1], rel[2]])                 # a robot at (0, -1.6) facing the net
    for vin in V_INS:
        vo = CT.impact(v, vin, n / np.linalg.norm(n), CT.M_NOMINAL, r=0.03)[0]
        land, zn = E.fly(q[None], np.asarray(vo)[None])
        lx, ly, z = land[0, 0], land[0, 1], zn[0]
        J += ((ly - 0.6 * c.Y) / 0.4) ** 2 + (lx / 0.4) ** 2
        J += 25.0 * max(0.0, c.NET_TOP + net_clear - z) ** 2 / 0.1 ** 2 if z > 0 else 400.0
    sp = float(np.linalg.norm(v))
    J += (max(0.0, 2.5 - sp) / 0.3) ** 2 + (max(0.0, sp - 4.5) / 0.3) ** 2
    J += 0.5 * float(np.sum(np.asarray(x) ** 2)) / 0.3 ** 2 / len(x)
    return J, m


def cmaes(f, x0, sigma, iters, pop, pool, extra, log):
    """A plain (mu/mu_w, lambda) CMA-ES."""
    n = len(x0)
    mu = pop // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, C, pc, ps = np.asarray(x0, float), np.eye(n), np.zeros(n), np.zeros(n)
    best = (float("inf"), None, None)
    rng = np.random.default_rng(0)
    for it in range(iters):
        Dg, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(Dg, 1e-20))
        Z = rng.standard_normal((pop, n))
        Y = Z * D @ B.T
        X = m + sigma * Y
        res = pool.map(f, [(x, *extra) for x in X])
        F = np.array([r[0] for r in res])
        order = np.argsort(F)
        if F[order[0]] < best[0]:
            best = (float(F[order[0]]), X[order[0]].copy(), res[order[0]][1])
        y_w = w @ Y[order[:mu]]
        m = m + sigma * y_w
        Cinvsqrt = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * Cinvsqrt @ y_w
        hs = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (it + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mueff) * y_w
        C = (1 - c1 - cmu) * C + c1 * np.outer(pc, pc) + cmu * (Y[order[:mu]].T * w) @ Y[order[:mu]]
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        log(it, float(F[order[0]]), float(np.median(F)), sigma, best)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--base", default="bh1")
    ap.add_argument("--target", required=True, help="x,y,z of the head from the pelvis (robot frame)")
    ap.add_argument("--weights", default="1,1,1")
    ap.add_argument("--net-clear", type=float, default=0.6)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    target = np.array([float(v) for v in a.target.split(",")])
    w_ax = np.array([float(v) for v in a.weights.split(",")])
    _init(a.policy, a.base, a.K)
    x0 = np.zeros(7 * a.K)
    with Pool(a.procs, initializer=_init, initargs=(a.policy, a.base, a.K)) as pool:
        j0, m0 = cost((x0, target, w_ax, a.net_clear))
        print("start", round(j0, 2), m0 and np.round(m0["rel"], 3).tolist(), flush=True)

        def log(it, fb, fm, sg, best):
            mb = best[2] or {}
            print(f"it {it} best {fb:.2f} median {fm:.2f} sigma {sg:.3f} overall {best[0]:.2f} rel "
                  f"{np.round(mb.get('rel', []), 3).tolist()} speed {np.linalg.norm(mb.get('vel', [0])):.2f}",
                  flush=True)
        best = cmaes(cost, x0, a.sigma, a.iters, a.pop, pool, (target, w_ax, a.net_clear), log)
    q = rows_of(best[1])
    out = {a.name: {"q": np.round(q, 4).tolist(), "contact_row": _G["rc"], "rel": best[2]["rel"],
                    "normal": best[2]["normal"], "vel": best[2]["vel"], "cost": best[0], "from": a.base,
                    "target": target.tolist(), "x": np.round(best[1], 4).tolist()}}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out[a.name].items() if k not in ("q", "x")}))


if __name__ == "__main__":
    main()
