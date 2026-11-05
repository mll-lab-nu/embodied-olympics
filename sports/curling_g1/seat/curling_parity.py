"""Parity of the curling twin (seat/lib/curling_gpu.py) with the match's own code, the same commands and states, many
samples. Two trials:

  delivery  random deliver commands (push rows 1.6-3.4 m/s, delivery angles +-4 deg, start offsets, release times from
            well before the release line to beyond the near hog line; plan starts k0 0-40), five kinds alike often but
            the fourth: no plan; a handle turn by the turn table that ends before the release; that turn with sines on
            the waist and the left arm; with gains scaled 0.5-2x; and (40 %) a turn of either sense still running at
            the release (0.5-2.5 rad/s: spins) and the hand lifted off the handle after it by the turn table's lift
            (minimum jerk over delivery.LIFT_S); the body's servo gains (as the platform's skill) on 3 in 4 plans, the
            platform's default gains on the rest, gravity feed-forward on 4 in 5: the twin (CurlingTwin,
            MuJoCo Warp, float32) against delivery.Delivery.run (MuJoCo 3.3.7, float64): the fault, the release
            (time, the stone's state, the spin rule), falls and touches, and the robot's and the stone's paths every
            20 ms up to the release;
  sheet     random layouts (LayoutSampler) and throws (release states at 7-9.5 m, 1.8-3.3 m/s, +-3 deg, both spins,
            the five-rock rule on half of them, kd in curling.KD_RANGE): the twin's sheet (Sheet, one Warp thread per
            world, float64) against curling.Sheet.throw_rules: every stone's rest position, the removals and their
            reasons, the collisions, struck, the five-rock rule and the end's score.

Joint sensing off on both sides (the strict trial; --sensing keeps the joint noise on both, which then draw different
samples).

    /opt/train/bin/python seat/curling_parity.py --n 512 --n-sheet 4096 --out report.json    (RO_MATCH_PYTHON: the
                                                                                             match's python3, MuJoCo 3.3.7)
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
for _p in (SPORT, ROOT, os.path.join(HERE, "lib")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FRAME = 20                                         # physics steps between path samples (20 ms, as the match's frames)
FAULT = {None: 0, "fall": 1, "hog": 2, "no_release": 3, "fast": 4, "touch": 5}
TOL = {"fault_agree": 0.95, "release_t_agree": 0.95, "speed_p95_m_s": 0.01, "speed_max_m_s": 0.05,
       "release_xy_p95_mm": 10.0, "omega_p95_rad_s": 0.05, "spin_agree": 0.97, "path_p95_mm": 10.0,
       "sheet_pos_max_m": 1e-6, "sheet_event_agree": 0.999}


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


# ------------------------------------------------------------------------------------------------ CPU side
def _faults(DL) -> dict:
    return {DL.FAULT_FALL: 1, DL.FAULT_HOG: 2, DL.FAULT_NO_RELEASE: 3, DL.FAULT_FAST: 4, DL.FAULT_TOUCH: 5, None: 0}


def make_cases(n: int, seed: int) -> list:
    """n deliver commands with their plans (module docstring), checked by the match's own checks."""
    import delivery as DL
    D = DL.Delivery()
    rng = np.random.default_rng(seed)
    pose = D.pose_row

    def servo(a=1.0, b=1.0):                             # the body's servo gains (the platform skill's), scaled
        return ((a * D.robot.servo_kp[D.robot.up_ix]).round(6).tolist(),
                (b * D.robot.servo_kd[D.robot.up_ix]).round(6).tolist())
    out = []
    while len(out) < n:
        v = float(rng.uniform(1.6, 3.4))
        P = DL.push_rows(v)
        ang = float(rng.uniform(-4.0, 4.0))
        sx = float(rng.uniform(-DL.START_X_MAX, DL.START_X_MAX))
        y_rel = float(rng.uniform(6.0, 10.3))
        t = D.time_to_y(P, ang, y_rel)
        if not math.isfinite(t):
            continue
        rel = round(min(t, DL.T_MAX), 3)
        case = {"accel": P, "angle": ang, "start_x": sx, "release_s": rel, "k0": None, "rows": None, "kp": None,
                "kd": None, "tau": None}
        kind = int(rng.choice(5, p=[0.15, 0.15, 0.15, 0.15, 0.40]))   # 0 no plan, 1 turn, 2 + sines, 3 + gains,
        case["kind"] = kind                                             # 4 a turn through the release, then the lift
        if kind == 4:
            plan = _spin_plan(D, rng, rel)
            if plan is None:
                continue
            k0, rows = plan
            tau = D.gravity_tau(rows) if rng.random() < 0.8 else None
            kp, kd = servo() if rng.random() < 0.75 else (None, None)
            if D.check_plan(rows, k0, kp, kd, tau):
                continue
            case.update(k0=k0, rows=rows, kp=kp, kd=kd, tau=tau)
        elif kind:
            k0 = int(rng.integers(0, 41))
            n_rows = int(min(DL.MAX_ROWS, max(20, round(rel / DL.ROW_DT) - k0 + int(rng.integers(5, 60)))))
            psi_end = math.radians(float(rng.uniform(-110.0, 10.0)))
            k_turn = int(rng.integers(10, max(11, n_rows)))
            i = np.arange(1, n_rows + 1)
            psi = psi_end * np.clip(i / k_turn, 0.0, 1.0)
            Q = np.tile(pose, (n_rows, 1))
            for r in range(n_rows):
                Q[r, DL.RIGHT] = D.arm_at(float(psi[r]))[0]
            if kind >= 2:
                amp = rng.uniform(0.0, 0.12, 10)
                fr = rng.uniform(0.3, 1.5, 10)
                ph = rng.uniform(0, 2 * np.pi, 10)
                tt = i[:, None] * DL.ROW_DT
                Q[:, :10] += amp * (np.sin(2 * np.pi * fr * tt + ph) - np.sin(ph))
            Q = np.clip(Q, D.A.lo, D.A.hi)
            kp, kd = servo() if rng.random() < 0.75 else (None, None)
            if kind == 3:
                kp, kd = servo(float(rng.uniform(0.5, 2.0)), float(rng.uniform(0.5, 2.0)))
            tau = D.gravity_tau(Q) if rng.random() < 0.8 else None
            rows = Q.round(6).tolist()
            if D.check_plan(rows, k0, kp, kd, tau):
                continue
            case.update(k0=k0, rows=rows, kp=kp, kd=kd, tau=tau)
        out.append(case)
    return out


def _spin_plan(D, rng, rel: float):
    """A turn of the handle still running at the release rel (s) and the hand lifted off the handle after it: the
    right arm turned smoothly to psi0 (0.4-0.8 s), then at 0.5-2.5 rad/s (either sense) to the end of the release's
    row, then the turn table's lift nearest to where it stopped, minimum jerk over delivery.LIFT_S. None: no room."""
    import delivery as DL
    sgn = 1 if rng.random() < 0.5 else -1
    lo, hi = math.radians(DL.PSI_DEG[0]), math.radians(DL.PSI_DEG[1])
    rate = float(rng.uniform(0.5, 2.5))
    t_turn = float(rng.uniform(0.3, 0.8))
    span = rate * t_turn
    if span > hi - lo - 0.05:
        t_turn, span = (hi - lo - 0.05) / rate, hi - lo - 0.05
    psi0 = float(rng.uniform(lo, hi - span)) if sgn > 0 else float(rng.uniform(lo + span, hi))
    t_start = rel - t_turn
    t_pre = float(rng.uniform(0.4, 0.8))
    k0 = int((t_start - t_pre - 0.1) / DL.ROW_DT)
    if k0 < 0 or k0 > DL.MAX_K0:
        return None

    def arm(t):
        if t < t_start:
            s = min(max((t - (t_start - t_pre - 0.1)) / t_pre, 0.0), 1.0)
            return D.arm_at(psi0 * (3 * s * s - 2 * s ** 3))[0]
        return D.arm_at(psi0 + sgn * rate * min(t - t_start, t_turn))[0]
    k_stop = math.ceil(round(rel / DL.ROW_DT, 9))
    stop = arm(k_stop * DL.ROW_DT)
    lift = D.lift[int(np.argmin(np.sum((D.turn - stop) ** 2, axis=1)))]
    rows, i = [], 0
    while len(rows) < DL.MAX_ROWS:
        t = (k0 + i + 1) * DL.ROW_DT
        q = D.pose_row.copy()
        u = (k0 + i + 1 - k_stop) * DL.ROW_DT / DL.LIFT_S
        q[DL.RIGHT] = arm(t) if u <= 0.0 else stop + lift * DL.minjerk(min(u, 1.0))
        rows.append([round(float(v), 6) for v in q])
        i += 1
        if u >= 1.0:
            return k0, rows
    return None


def _cpu_delivery(args):
    lo, hi, cases, sensing = args
    import delivery as DL
    D = DL.Delivery()
    if not sensing:
        D.robot.sense = None
        D.robot.sense_from = lambda key: None
    F = _faults(DL)
    res = []
    A = D.A
    band = {g for g in range(D.m.ngeom) if A.is_stone[g] and D.m.geom_contype[g] == 1}
    gran = {g for g in range(D.m.ngeom) if A.is_stone[g]} - band
    seen = {"n": 0}
    orig = D.fric.apply

    def apply(d):                                       # the ice-granite / ice-handle contacts of the match
        g = d.contact.geom[:d.ncon]
        for a, b in g:
            if (a == A.ice and b in gran) or (b == A.ice and a in gran):
                seen["n"] += 1
        orig(d)
    D.fric.apply = apply
    for c in cases[lo:hi]:
        seen["n"] = 0
        r = D.run(c["accel"], c["angle"], rows=c["rows"], k0=c["k0"] or 0, start_x=c["start_x"], kp=c["kp"],
                  kd=c["kd"], tau=c["tau"], release_s=c["release_s"], frames_every=FRAME * DL.DT)
        fr = r["frames"]
        res.append({"released": bool(r["released"]), "t_release": r["t_release"], "x": r["x"], "y": r["y"],
                    "vx": r["vx"], "vy": r["vy"], "omega": r["omega"], "spin": r["spin"], "fault": F[r["fault"]],
                    "fell": bool(r["fell"]), "fell_t": r["fell_t"], "touched": bool(r["touched_stone"]),
                    "touched_t": r["touched_t"], "steps": r["diag"]["steps"], "granite_ice": seen["n"],
                    "t": [f["t"] for f in fr], "pelvis": [f["robot"][:3] for f in fr],
                    "stone": [f["stone"][:3] for f in fr], "joints": [f["robot"][7:] for f in fr]})
    return res


def _cpu_sheet(args):
    lo, hi, S = args
    import curling as C
    res = []
    for i in range(lo, hi):
        sh = C.Sheet(float(S["kd"][i]))
        for j in range(len(S["x"][i])):
            if S["alive"][i][j]:
                sh.stones.append({"id": int(S["sid"][i][j]), "team": int(S["team"][i][j]), "x": float(S["x"][i][j]),
                                  "y": float(S["y"][i][j]), "vx": 0.0, "vy": 0.0, "w": 0.0, "a": 0.0})
        st = {k: float(S[k][i]) for k in ("tx", "ty", "tvx", "tvy", "tw")}
        ev = sh.throw_rules(int(S["new_id"][i]), 0, None, None, None, bool(S["fgz"][i]),
                            state={"x": st["tx"], "y": st["ty"], "vx": st["tvx"], "vy": st["tvy"], "w": st["tw"]})
        team, pts = C.score_end(sh)
        res.append({"stones": {str(s["id"]): [s["team"], s["x"], s["y"]] for s in sh.stones},
                    "removed": {str(a): b for a, b in ev["removed"]}, "collisions": ev["collisions"],
                    "struck": bool(ev.get("struck", False)), "fgz": bool(ev.get("fgz_violation", False)),
                    "t": ev["t"], "score": [team, pts]})
    return res


def _pool(fn, n, payload, procs):
    chunks = [(i * n // procs, (i + 1) * n // procs) for i in range(procs)]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            parts = pool.map(fn, [(a, b, *payload) for a, b in chunks])
    else:
        parts = [fn((0, n, *payload))]
    return [r for p in parts for r in p]


def cpu_side(kind: str, inp: dict, procs: int, sensing: bool) -> dict:
    if kind == "delivery":
        cases = make_cases(int(inp["n"]), int(inp["seed"]))
        return {"cases": cases, "res": _pool(_cpu_delivery, len(cases), (cases, sensing), procs)}
    return {"res": _pool(_cpu_sheet, len(inp["kd"]), (inp,), procs)}


def _cpu_subprocess(kind: str, payload: dict, procs: int, sensing: bool) -> dict:
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "in.json"), os.path.join(td, "out.json")
        json.dump(payload, open(a, "w"))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([SPORT, ROOT] + [
            p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])}
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", kind, "--inp", a, "--out", b,
                        "--procs", str(procs)] + (["--sensing"] if sensing else []), check=True, env=env, cwd=SPORT)
        return json.load(open(b))


# ------------------------------------------------------------------------------------------------ GPU side
def run_delivery_gpu(cases: list, sensing: bool = False, device: str = "cuda:0") -> dict:
    import torch
    import curling_gpu as CG
    n = len(cases)
    tw = CG.CurlingTwin(num_envs=n, device=device, sheet=False)
    if not sensing:
        tw.sense = None
    dev = tw.dev
    R = max(len(c["accel"]) for c in cases)
    A = torch.zeros(n, R, device=dev)
    for i, c in enumerate(cases):
        A[i, :len(c["accel"])] = torch.as_tensor(c["accel"])
    f = lambda k: torch.as_tensor([c[k] for c in cases], dtype=torch.float64, device=dev)  # noqa: E731
    # per world push rows of its own length: reset world by world length groups
    for L in sorted({len(c["accel"]) for c in cases}):
        ids = [i for i, c in enumerate(cases) if len(c["accel"]) == L]
        k0 = torch.as_tensor([CG.NEVER if cases[i]["k0"] is None else cases[i]["k0"] for i in ids], device=dev)
        tw.reset(ids, accel=A[ids, :L], angle=f("angle")[ids], release_s=f("release_s")[ids],
                 start_x=f("start_x")[ids], k0=k0)
    ag = tw.agent_idx
    n_ag = len(ag)
    pose = tw.pose_row[ag]
    maxr = max((len(c["rows"]) for c in cases if c["rows"]), default=1)
    Q = pose.repeat(n, maxr + 1, 1).clone()             # Q[:, 0]: the pose's targets (the row before the first)
    TT = torch.zeros(n, maxr, n_ag, device=dev)
    nr = torch.zeros(n, dtype=torch.long, device=dev)
    k0s = torch.zeros(n, dtype=torch.long, device=dev)
    KP = tw.kp0[ag].repeat(n, 1)
    KD = tw.kd0[ag].repeat(n, 1)
    own = torch.zeros(n, dtype=torch.bool, device=dev)
    for i, c in enumerate(cases):
        if c["rows"]:
            r = torch.as_tensor(c["rows"], dtype=torch.float32, device=dev)
            Q[i, 1:len(r) + 1] = r
            Q[i, len(r) + 1:] = r[-1]
            nr[i] = len(r)
            k0s[i] = c["k0"]
            if c["tau"] is not None:
                t = torch.as_tensor(c["tau"], dtype=torch.float32, device=dev)
                TT[i, :len(t)] = t
                TT[i, len(t):] = t[-1]
            if c["kp"] is not None:
                KP[i], KD[i], own[i] = torch.as_tensor(c["kp"], device=dev), torch.as_tensor(c["kd"], device=dev), True
    frames = {"pelvis": [], "stone": [], "joints": []}
    steps = 0
    max_steps = 2 * (int(max(c["release_s"] for c in cases) / 0.02) + 60)
    ar = torch.arange(n, device=dev)
    while steps < max_steps and not bool(tw.ev["done"].all()):
        if steps % 2 == 0:
            st = tw.state()
            frames["pelvis"].append(st["root_pos"].double().cpu())
            frames["stone"].append(st["stone_pos"].double().cpu())
            frames["joints"].append(st["joint_pos"].double().cpu())
        i = steps // 2 - k0s                               # the plan's row due (delivery._run)
        within = (i >= 0) & (i < nr)
        ii = torch.clamp(i, 0, maxr - 1)
        prev, row = Q[ar, ii], Q[ar, ii + 1]
        last = Q[ar, nr.clamp(max=maxr)]
        (half, full), qd = CG.plan_steps(prev, row)
        tgt = torch.where(within[:, None], half if steps % 2 == 0 else full, last)
        qd = torch.where(within[:, None], qd, 0.0)
        tau = torch.where(within[:, None], TT[ar, ii], TT[ar, (nr - 1).clamp(min=0, max=maxr - 1)])
        tw.step(tgt, qd=qd, tau=tau, kp=torch.where(own[:, None], KP, tw.kp0[ag]),
                kd=torch.where(own[:, None], KD, tw.kd0[ag]))
        steps += 1
    ev = {k: v.detach().double().cpu().numpy() if hasattr(v, "detach") else v for k, v in tw.ev.items()}
    fr = {k: torch.stack(v, 1).numpy() for k, v in frames.items()}
    return {"ev": ev, "frames": fr, "agent": ag.cpu().numpy(), "steps": steps}


def make_sheet_samples(n: int, seed: int, device: str) -> dict:
    import torch
    import curling as C
    import curling_gpu as CG
    S = CG.LayoutSampler(device=device, seed=seed).sample(n, yellow=(0, 4), red=(0, 5), house_share=0.6)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 1)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g, device=device, dtype=torch.float64)  # noqa: E731
    sp, ang = u(1.8, 3.3), torch.deg2rad(u(-3.0, 3.0))
    ty = u(7.0, 9.5)
    tx = ty * torch.tan(ang) + u(-0.05, 0.05)
    w = torch.where(torch.rand(n, generator=g, device=device) < 0.5, C.SPIN_W, -C.SPIN_W).double()
    fgz = torch.rand(n, generator=g, device=device) < 0.5
    sh = CG.Sheet(n, device)
    sh.place(None, S["x"], S["y"], S["team"], S["alive"])
    new_id = sh.free_id(0)
    sid = torch.zeros_like(S["team"])
    for i in range(n):                                  # the ids place() gave, back in the sampler's columns
        k = int(S["alive"][i].sum())
        order = torch.argsort((~S["alive"][i]).to(torch.int8), stable=True)
        sid[i, order[:k]] = sh.sid[i, :k]
    return {"x": S["x"], "y": S["y"], "team": S["team"], "alive": S["alive"], "sid": sid, "kd": S["kd"],
            "tx": tx, "ty": ty, "tvx": sp * torch.sin(ang), "tvy": sp * torch.cos(ang), "tw": w, "fgz": fgz,
            "new_id": new_id}


def run_sheet_gpu(S: dict, device: str) -> dict:
    import curling_gpu as CG
    n = len(S["kd"])
    sh = CG.Sheet(n, device)
    sh.place(None, S["x"], S["y"], S["team"], S["alive"], sid=S["sid"])
    sh.kd.copy_(S["kd"])
    ev = sh.throw(True, 0, S["tx"], S["ty"], S["tvx"], S["tvy"], S["tw"], sid=S["new_id"], fgz=S["fgz"])
    team, pts = sh.score()
    st = sh.stones()
    return {"x": st["x"].cpu().numpy(), "y": st["y"].cpu().numpy(), "team": st["team"].cpu().numpy(),
            "sid": st["sid"].cpu().numpy(), "n": st["n"].cpu().numpy(), "removed": ev["removed"].cpu().numpy(),
            "collisions": ev["collisions"].cpu().numpy(), "struck": ev["struck"].cpu().numpy(),
            "fgz": ev["fgz_violation"].cpu().numpy(), "t": ev["t"].cpu().numpy(), "score_team": team.cpu().numpy(),
            "score_pts": pts.cpu().numpy()}


# ------------------------------------------------------------------------------------------------ the comparison
def _stats(x) -> dict:
    x = np.abs(np.asarray(x, float))
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def compare_delivery(cases, G, Cc) -> dict:
    ev, fr = G["ev"], G["frames"]
    res = Cc["res"]
    n = len(res)
    cf = np.array([r["fault"] for r in res])
    gf = ev["fault"].astype(int)
    crel = np.array([r["released"] for r in res])
    grel = ev["released"].astype(bool)
    both = crel & grel & (cf == 0) & (gf == 0)
    ct = np.array([r["t_release"] if r["t_release"] is not None else -1.0 for r in res])
    d = lambda k: (ev[k] - np.array([r[k] for r in res]))[both]  # noqa: E731
    cspin = np.array([{None: 0, "ccw": 1, "cw": -1}[r["spin"]] for r in res])
    sp_c = np.hypot([r["vx"] for r in res], [r["vy"] for r in res])
    path_p, path_s, path_j = [], [], []
    ag = G["agent"]
    for i, r in enumerate(res):
        t_end = r["t_release"] if r["released"] else r["steps"] * 0.001      # up to the release (or the fault)
        m = min(len(r["t"]), fr["pelvis"].shape[1])
        for j in range(m):
            if r["t"][j] > t_end + 1e-9:
                break
            path_p.append(np.linalg.norm(fr["pelvis"][i, j] - np.asarray(r["pelvis"][j])))
            path_s.append(np.linalg.norm(fr["stone"][i, j] - np.asarray(r["stone"][j])))
            path_j.append(np.abs(fr["joints"][i, j][ag] - np.asarray(r["joints"][j])[ag]).max())
    conf = {}
    for a, b in zip(cf, gf):
        conf[f"{a}->{b}"] = conf.get(f"{a}->{b}", 0) + 1
    return {"n": n, "faults_match": {k: int((cf == v).sum()) for k, v in FAULT.items() if k},
            "fault_agree": float(np.mean(cf == gf)), "fault_pairs (match->twin)": conf,
            "released_both_no_fault": int(both.sum()),
            "release_t_agree": float(np.mean(np.abs(ev["t_release"][both] - ct[both]) < 1e-6)) if both.any() else 1.0,
            "speed_m_s": _stats(np.hypot(ev["vx"], ev["vy"])[both] - sp_c[both]),
            "release_xy_mm": _stats(1000 * np.hypot(d("x"), d("y"))),
            "omega_rad_s": _stats(d("omega")),
            "spin_agree": float(np.mean(ev["spin"][both] == cspin[both])) if both.any() else 1.0,
            "spins_match": int((cspin[both] != 0).sum()),
            "fell_agree": float(np.mean(ev["fell"].astype(bool) == np.array([r["fell"] for r in res]))),
            "match_granite_ice_contacts": {"all": int(sum(r["granite_ice"] for r in res)),
                                           "deliveries": int(sum(r["granite_ice"] > 0 for r in res)),
                                           "deliveries_without_fault": int(sum(r["granite_ice"] > 0 and r["fault"] == 0
                                                                               for r in res))},
            "by_kind": {str(k): {"n": int(sum(c.get("kind") == k for c in cases)),
                                 "released_no_fault": int(sum(both[i] for i, c in enumerate(cases) if c.get("kind") == k)),
                                 "spins": int(sum(both[i] and cspin[i] != 0 for i, c in enumerate(cases)
                                                  if c.get("kind") == k))} for k in range(5)},
            "touch_agree": float(np.mean(ev["touched"].astype(bool) == np.array([r["touched"] for r in res]))),
            "path_to_release_mm": {"pelvis": _stats(1000 * np.array(path_p)), "stone": _stats(1000 * np.array(path_s))},
            "joints_to_release_rad": _stats(path_j)}


def compare_sheet(S, G, Cc) -> dict:
    res = Cc["res"]
    n = len(res)
    pos, same, ev_same = [], 0, 0
    for i, r in enumerate(res):
        k = int(G["n"][i])
        g = {str(int(G["sid"][i, j])): [int(G["team"][i, j]), G["x"][i, j], G["y"][i, j]] for j in range(k)}
        ok = set(g) == set(r["stones"])
        if ok:
            for s, (tm, x, y) in r["stones"].items():
                pos.append(math.hypot(g[s][1] - x, g[s][2] - y))
                ok &= g[s][0] == tm
        rem_g = {str(j): int(G["removed"][i, j]) for j in range(G["removed"].shape[1]) if G["removed"][i, j]}
        rem_c = {}
        for s, why in r["removed"].items():
            rem_c[s] = 1 if why == "side line" else 2 if why == "back line" else 3 if why == "hog line" else 4
        e_ok = ok and rem_g == rem_c and int(G["collisions"][i]) == r["collisions"] and \
            bool(G["struck"][i]) == r["struck"] and bool(G["fgz"][i]) == r["fgz"] and \
            abs(float(G["t"][i]) - r["t"]) < 1.5e-3 and [int(G["score_team"][i]), int(G["score_pts"][i])] == r["score"]
        same += ok
        ev_same += e_ok
    return {"n": n, "same_stones": same / n, "event_agree": ev_same / n, "pos_m": _stats(pos),
            "collisions_total": int(sum(r["collisions"] for r in res)),
            "removed_total": int(sum(len(r["removed"]) for r in res)),
            "fgz_violations": int(sum(r["fgz"] for r in res)),
            "scored_ends": int(sum(r["score"][0] >= 0 for r in res))}


def check(rep: dict, tol: dict = TOL) -> list[str]:
    bad = []
    d, s = rep.get("delivery"), rep.get("sheet")
    if d:
        for k, lim, kind in (("fault_agree", tol["fault_agree"], "min"), ("release_t_agree", tol["release_t_agree"], "min"),
                             ("spin_agree", tol["spin_agree"], "min")):
            if d[k] < lim:
                bad.append(f"delivery: {k} {d[k]:.3f} < {lim}")
        for k, f, lim in (("speed_m_s", "p95", tol["speed_p95_m_s"]), ("speed_m_s", "max", tol["speed_max_m_s"]),
                          ("release_xy_mm", "p95", tol["release_xy_p95_mm"]),
                          ("omega_rad_s", "p95", tol["omega_p95_rad_s"])):
            v = d[k].get(f, 0.0)
            if v > lim:
                bad.append(f"delivery: {k} {f} {v:.4g} > {lim}")
        for part in ("pelvis", "stone"):
            v = d["path_to_release_mm"][part].get("p95", 0.0)
            if v > tol["path_p95_mm"]:
                bad.append(f"delivery: {part} path p95 {v:.3g} mm > {tol['path_p95_mm']}")
    if s:
        if s["pos_m"].get("max", 0.0) > tol["sheet_pos_max_m"]:
            bad.append(f"sheet: rest positions differ by {s['pos_m']['max']:.3g} m > {tol['sheet_pos_max_m']}")
        if s["event_agree"] < tol["sheet_event_agree"]:
            bad.append(f"sheet: event agreement {s['event_agree']:.4f} < {tol['sheet_event_agree']}")
    return bad


def run(n: int = 256, n_sheet: int = 2048, seed: int = 0, sensing: bool = False, device: str = "cuda:0",
        procs: int = 8) -> dict:
    import torch
    t0 = time.time()
    rep = {"seed": seed, "sensing": sensing, "tolerances": TOL}
    if n_sheet:
        S = make_sheet_samples(n_sheet, seed, device)
        G = run_sheet_gpu(S, device)
        Sj = {k: v.tolist() for k, v in S.items()}
        Cc = _cpu_subprocess("sheet", Sj, procs, sensing)
        rep["sheet"] = compare_sheet(S, G, Cc)
    if n:
        Cc = _cpu_subprocess("delivery", {"n": n, "seed": seed}, procs, sensing)
        G = run_delivery_gpu(Cc["cases"], sensing, device)
        rep["delivery"] = compare_delivery(Cc["cases"], G, Cc)
    rep["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    rep["wall_s"] = round(time.time() - t0, 1)
    rep["failures"] = check(rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256, help="deliveries")
    ap.add_argument("--n-sheet", type=int, default=2048, help="sheet throws")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sensing", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu-side", default=None)
    ap.add_argument("--inp", default=None)
    a = ap.parse_args(argv)
    if a.cpu_side:
        r = cpu_side(a.cpu_side, json.load(open(a.inp)), a.procs, a.sensing)
        json.dump(r, open(a.out, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        return
    rep = run(a.n, a.n_sheet, a.seed, a.sensing, a.device, a.procs)
    s = json.dumps(rep, indent=1)
    if a.out:
        open(a.out, "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
