"""Parity of the twin's javelin (seat/throw_gpu.py ThrowTwin) with the match world's (sports/_kit/throwing/world.py
World, sport.py judge), same initial conditions, many samples. Two trials:

  flight   release states drawn widely (where, how fast, which way, the javelin's axis off its flight, its spin) in
           random winds: the twin's flight (float64, Warp) against the match's own flight on MuJoCo 3.3.7 (World: the
           weld off, the javelin free of the robot, kit.aero.apply then mj_step every 1 ms, kit.contact.events with the
           ground): whether and when it lands, where, which part first, and the referee's landing rules (beyond the
           arc, in the sector, the tip first, the mark);
  trial    whole trials of the robot: the event's techniques (techniques.json: stance and one plan of rows, joint
           speeds and a release time) at random tempos, release shifts, stances, winds and gripper timing errors, so
           that many trials foul: the twin (MuJoCo Warp, float32) against World.throw (the match's code: arbiter,
           servo, referee) on MuJoCo 3.3.7: the joints and the pelvis over the trial, the release step and state,
           the rules' facts at the release, the landing, the foul line, the fall, the power and the result.

    /opt/train/bin/python seat/throw_parity.py --n 512 --flights 4096 --out report.json
        (RO_MATCH_PYTHON: the match's python3 with MuJoCo 3.3.7; the CPU side runs in subprocesses, --procs)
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
for _p in (SPORT, ROOT, HERE, os.path.join(ROOT, "framework")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODEL = os.path.join(HERE, "g1_javelin_twin.xml")
CHAIN = os.path.join(HERE, "g1_chain.json")
WORLD = os.path.join(HERE, "javelin_world.json")
TECHS = os.path.join(SPORT, "techniques.json")
TRAJ_EVERY = 5                                     # control steps between recorded trajectory samples
TOL = {"flight": {"landed_agree": 1.0, "time_agree": 1.0, "part_agree": 1.0, "valid_agree": 1.0, "mark_agree": 1.0},
       "flight_max": {"pos_mm_max": 1e-3},
       "trial": {"release_agree": 1.0, "release_step_same": 1.0, "result_agree": 0.85},
       "trial_max": {"joints_rad_before_release_median": 0.02, "pelvis_mm_before_release_median": 2.0,
                     "release_speed_ms_median": 0.05, "release_speed_ms_p95": 0.2, "mark_m_median": 0.1}}


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


# ------------------------------------------------------------------------------------------------ samples
def flight_samples(n: int, seed: int) -> dict:
    """Release states in the match frame: the hand 1.2-2.3 m high near the arc, 4-18 m/s, -15..55 deg up, +-35 deg
    off +x, the javelin's axis up to 35 deg off its velocity, a spin up to 25 rad/s; winds as the match draws them."""
    g = np.random.default_rng(seed)
    p = np.stack([g.uniform(-4.0, -0.3, n), g.uniform(-1.5, 1.5, n), g.uniform(1.2, 2.3, n)], -1)
    sp, el, hd = g.uniform(4, 18, n), np.radians(g.uniform(-15, 55, n)), np.radians(g.uniform(-35, 35, n))
    d = np.stack([np.cos(el) * np.cos(hd), np.cos(el) * np.sin(hd), np.sin(el)], -1)
    v = sp[:, None] * d
    off = np.radians(g.uniform(0, 35, n))
    perp = np.cross(d, g.normal(size=(n, 3)))
    perp /= np.linalg.norm(perp, axis=1, keepdims=True)
    axis = np.cos(off)[:, None] * d + np.sin(off)[:, None] * perp
    roll = g.uniform(-math.pi, math.pi, n)
    quat = np.array([_axis_quat(a, r) for a, r in zip(axis, roll)])
    w = g.normal(0, 8.0, (n, 3)).clip(-25, 25)
    ws, wh = g.uniform(0, 5.0, n), g.uniform(-math.pi, math.pi, n)
    wind = np.stack([ws * np.cos(wh), ws * np.sin(wh), np.zeros(n)], -1)
    return {"p": p.tolist(), "quat": quat.tolist(), "v": v.tolist(), "w": w.tolist(), "wind": wind.tolist()}


def _axis_quat(axis, roll):
    """A quaternion (w x y z) turning body +x onto `axis`, rolled `roll` about it."""
    x = np.array([1.0, 0.0, 0.0])
    c = float(x @ axis)
    ax = np.cross(x, axis)
    s = float(np.linalg.norm(ax))
    q1 = np.array([1.0, 0, 0, 0]) if s < 1e-12 else np.concatenate([[math.cos(math.atan2(s, c) / 2)],
                                                                    math.sin(math.atan2(s, c) / 2) * ax / s])
    q2 = np.array([math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0])
    w1, v1, w2, v2 = q1[0], q1[1:], q2[0], q2[1:]
    return np.concatenate([[w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)])


def trial_samples(n: int, seed: int) -> list:
    """n trials of the event's techniques, a wind and a gripper timing error each as the match draws them: half as the
    technique is (its tempo, release and stance), half changed (a tempo of 0.9-1.3, the release shifted -0.03..+0.03
    s, the stance moved -0.5..+1.2 m along the runway, towards the arc: some step out, -0.3..0.3 m across, its facing
    +-6 deg), so that some trials foul."""
    with open(TECHS) as fh:
        names = sorted(json.load(fh))
    g = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ws, wh = g.uniform(0, 5.0), g.uniform(-math.pi, math.pi)
        ch = i % 2 == 1
        u = lambda lo, hi: float(g.uniform(lo, hi)) if ch else 0.0  # noqa: E731
        out.append({"technique": names[i % len(names)], "tempo": 1.0 + u(-0.1, 0.3), "shift_s": u(-0.03, 0.03),
                    "dx": u(-0.5, 1.2), "dy": u(-0.3, 0.3), "dfacing": u(-6, 6),
                    "wind": [ws * math.cos(wh), ws * math.sin(wh), 0.0],
                    "jitter_s": float(np.clip(g.normal(0, 0.002), -0.006, 0.006))})
    return out


def commands(s: dict, ev) -> dict:
    """The trial's stance and plan (kit.throwing.technique Technique.commands) with its changes."""
    from kit.throwing import technique as TQ
    t = TQ.load(TECHS)[s["technique"]].at_tempo(s["tempo"])
    st, plan = t.commands(ev.robot)
    return {"x": st["x"] + s["dx"], "y": st["y"] + s["dy"], "facing": st["facing"] + s["dfacing"],
            "rows": plan["rows"], "qd": plan["qd"], "release_s": max(0.02, plan["release_s"] + s["shift_s"])}


# ------------------------------------------------------------------------------------------------ the match (CPU)
def cpu_side(kind: str, items: list, out_path: str):
    import mujoco
    import make_twin as MT
    from kit import aero, contact
    from kit.throwing import sport as S, world as W
    ev = MT.event()
    w = W.World(ev)
    m, d = w.model, w.data
    res = []
    if kind == "flight":
        n_max = int(round(W.FLIGHT_CAP_S / W.DT))
        for it in items:
            w.begin((-12.0, 0.0, 0.0), it["wind"])
            d.eq_active[w.eq] = 0                                       # kit.grip.release, World.let_go
            w.let_go(True)
            d.qpos[w.adr:w.adr + 3], d.qpos[w.adr + 3:w.adr + 7] = it["p"], it["quat"]
            d.qvel[w.dof:w.dof + 3], d.qvel[w.dof + 3:w.dof + 6] = it["v"], it["w"]
            mujoco.mj_forward(m, d)
            land, i = None, 0
            while land is None and i < n_max:                         # World.step's flight, control step by step
                w.arb.begin_step(d)
                for j in range(1, W.SUBSTEPS + 1):
                    w.arb.apply(d, j)
                    aero.apply(m, d, w.body, ev.implement.aero, w.wind)
                    mujoco.mj_step(m, d)
                    i += 1
                    if (e := contact.events(m, d, w.mine, w.ground)):
                        land = dict(e[0], t=round(i * W.DT, 4))
                        break
            r = {"landed": land is not None}
            if land:
                r.update(t=land["t"], part=land["geom"], pos=land["pos"])
            res.append(r)
    else:
        for it in items:
            c = commands(it, ev)
            traj = []

            def rec():
                if w.k % (W.SUBSTEPS * TRAJ_EVERY) == 0:
                    traj.append([float(x) for x in d.qpos[w.qadr]] + [float(x) for x in d.qpos[w.root:w.root + 3]])
            w.on_step = rec
            out = w.throw(c["rows"], c["release_s"], (c["x"], c["y"], math.radians(c["facing"])), it["wind"],
                          it["jitter_s"], qd=c["qd"])
            w.on_step = None
            mk, foul = S.judge(ev, out)
            res.append({"release": out["release"], "release_k": w.release_k, "style": out["style"],
                        "landing": out["landing"], "overstep": out["overstep"], "fell": out["fell"],
                        "unstable": out["unstable"], "power": out["power"], "end": out["end"], "steps": w.steps,
                        "mark": mk, "foul": foul, "traj": traj, "refused": [r[1] for r in out["refused"]], "cmd": c})
    with open(out_path, "w") as fh:
        json.dump(res, fh)


def run_cpu(kind: str, items: list, procs: int) -> list:
    """The match's side in `procs` subprocesses of the match's Python."""
    tmp = tempfile.mkdtemp(prefix="throw-parity-")
    chunks = [items[i::procs] for i in range(procs)]
    ps = []
    for i, ch in enumerate(chunks):
        if not ch:
            continue
        src, dst = os.path.join(tmp, f"in{i}.json"), os.path.join(tmp, f"out{i}.json")
        with open(src, "w") as fh:
            json.dump(ch, fh)
        ps.append((i, dst, subprocess.Popen([match_python(), os.path.abspath(__file__), "--cpu-side", kind, src, dst],
                                            env={**os.environ, "MUJOCO_GL": "disable"})))
    parts = {}
    for i, dst, p in ps:
        if p.wait() != 0:
            raise RuntimeError(f"the match's side failed ({kind}, chunk {i})")
        with open(dst) as fh:
            parts[i] = json.load(fh)
    out = [None] * len(items)
    for i, ch in enumerate(chunks):
        for j, r in enumerate(parts.get(i, [])):
            out[i + j * procs] = r
    return out


# ------------------------------------------------------------------------------------------------ the twin (GPU)
def gpu_flight(samples: dict, device: str) -> dict:
    import torch
    import throw_gpu as TG
    F = TG.Flight(MODEL, TG.load_world(WORLD), device=device)
    t0 = time.time()
    f = F(samples["p"], samples["quat"], samples["v"], samples["w"], torch.tensor(samples["wind"], dtype=torch.float64,
                                                                                    device=device))
    torch.cuda.synchronize()
    f["seconds"] = time.time() - t0
    f["parts"] = F.parts
    return f


def gpu_trials(items: list, cs: list, device: str) -> dict:
    """The same trials in the twin, with the commands the match's side built (commands())."""
    import torch
    import throw_gpu as TG
    n = len(items)
    tw = TG.ThrowTwin(MODEL, CHAIN, num_envs=n, device=device, world=WORLD)
    dev = tw.dev
    T_ = torch.tensor
    tw.stance(None, x=T_([c["x"] for c in cs]), y=T_([c["y"] for c in cs]), facing=T_([c["facing"] for c in cs]),
              wind=T_([s["wind"] for s in items], dtype=torch.float64), jitter_s=T_([s["jitter_s"] for s in items],
                                                                                   dtype=torch.float64))
    tw.let_go(None, release_s=T_([c["release_s"] for c in cs], dtype=torch.float64))
    K = max(len(c["rows"]) for c in cs)
    R = np.zeros((K, n, 29), np.float32)
    QD = np.zeros((K, n, 29), np.float32)
    for i, c in enumerate(cs):
        r = np.asarray(c["rows"], np.float32)
        R[:, i] = np.concatenate([r, np.repeat(r[-1:], K - len(r), 0)])
        QD[:len(r), i] = np.asarray(c["qd"], np.float32)
    R, QD = torch.as_tensor(R, device=dev), torch.as_tensor(QD, device=dev)
    traj = [[] for _ in range(n)]
    k = 0
    t0 = time.time()
    while not bool(tw.ended.all()) and k < 9000:
        live = (~tw.ended).cpu().numpy()
        st = tw.step(R[min(k, K - 1)], qd=QD[k] if k < K else torch.zeros_like(QD[0]))
        k += 1
        if k % TRAJ_EVERY == 0:                          # as the match's side: after every TRAJ_EVERY control steps
            snap = torch.cat([st["joint_pos"], st["root_pos"]], -1).cpu().numpy()
            for i in np.flatnonzero(live):
                traj[i].append(snap[i].tolist())
    torch.cuda.synchronize()
    sec = time.time() - t0
    g = lambda x: x.detach().cpu().numpy().tolist()  # noqa: E731
    return {"result": [TG.RESULTS[r] for r in g(tw.result)], "mark": g(tw.mark), "release_k": g(tw.release_k),
            "release": {k_: g(v) for k_, v in tw.release.items()}, "flight": {k_: g(v) for k_, v in tw.flight.items()},
            "overstep": g(tw.overstep), "fall": g(tw.fall), "fall_t": g(tw.fall_t), "power": g(tw.power_kw),
            "unstable": g(tw.unstable), "ctl": g(tw.ctl), "traj": traj, "parts": tw.parts, "seconds": sec,
            "steps": k}


# ------------------------------------------------------------------------------------------------ the comparison
FOUL_OF = [("the simulation blew up", "unstable"), ("the robot touched", "stepped_out"), ("the robot fell", "fell"),
           ("whole-body power", "power"), ("no release", "no_release"), ("was slung", "slung"),
           ("not thrown over the shoulder", "not_over_shoulder"), ("not thrown along its axis", "not_along_axis"),
           ("back was towards", "back_to_arc"),
           ("did not land", "not_landed"), ("before the tip", "not_tip_first"), ("short:", "short"),
           ("outside the sector", "outside_sector")]


def cpu_result(r: dict) -> str:
    if r["foul"] is None:
        return "valid"
    return next(code for txt, code in FOUL_OF if txt in r["foul"])


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def compare_flight(cpu: list, gpu: dict) -> dict:
    import throw_gpu as TG
    world = TG.load_world(WORLD)
    v = world["venue"]
    import torch
    land_c = np.array([r["landed"] for r in cpu])
    land_g = np.array(gpu["landed"].cpu().numpy(), bool)
    both = land_c & land_g
    pc = np.array([r["pos"] if r["landed"] else [0, 0, 0] for r in cpu])
    pg = gpu["pos"].cpu().numpy()
    dpos = np.linalg.norm((pc - pg)[both, :2], axis=1) * 1e3
    tc = np.array([r.get("t", 0) for r in cpu])
    tg = gpu["t"].cpu().numpy()
    part_c = np.array([r.get("part", "") for r in cpu])
    part_g = np.array([gpu["parts"][i] if i >= 0 else "" for i in gpu["part"].cpu().numpy()])
    P = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    mk_c, mk_g = TG.mark(P(pc), v).numpy(), TG.mark(P(pg), v).numpy()
    ok_c = land_c & (part_c == "tip") & TG.beyond(P(pc), v).numpy() & TG.in_sector(P(pc), v).numpy()
    ok_g = land_g & (part_g == "tip") & TG.beyond(P(pg), v).numpy() & TG.in_sector(P(pg), v).numpy()
    return {"n": len(cpu), "landed_agree": float((land_c == land_g).mean()), "landed": int(land_c.sum()),
            "time_agree": float((tc[both] == np.round(tg[both], 4)).mean()), "part_agree": float((part_c == part_g)[both].mean()),
            "pos_mm_median": pct(dpos, 50), "pos_mm_p99": pct(dpos, 99), "pos_mm_max": float(dpos.max()) if len(dpos) else 0,
            "valid_agree": float((ok_c == ok_g).mean()), "valid": int(ok_c.sum()),
            "mark_agree": float((mk_c == mk_g)[ok_c & ok_g].mean()), "gpu_seconds": gpu["seconds"]}


def compare_trials(cpu: list, gpu: dict) -> dict:
    n = len(cpu)
    rc = [cpu_result(r) for r in cpu]
    rg = gpu["result"]
    agree = np.array([a == b for a, b in zip(rc, rg)])
    rel_c = np.array([r["release"] is not None for r in cpu])
    rel_g = np.array([k >= 0 and gpu["release"]["speed"][i] == gpu["release"]["speed"][i] for i, k in
                      enumerate(gpu["release_k"])])
    rows = []
    dq_pre, dpel_pre, dpel_all, dsp, dang, dhd, dmark, dpos = [], [], [], [], [], [], [], []
    for i, r in enumerate(cpu):
        tc, tg = np.asarray(r["traj"]), np.asarray(gpu["traj"][i])
        m = min(len(tc), len(tg))
        rk = r["release_k"] if r["release_k"] is not None else 10 ** 9
        pre = min(m, int(rk // (10 * TRAJ_EVERY)) + 1)
        if pre:
            dq_pre.append(float(np.abs(tc[:pre, :29] - tg[:pre, :29]).max()))
            dpel_pre.append(float(np.linalg.norm(tc[:pre, 29:] - tg[:pre, 29:], axis=1).max()) * 1e3)
        if m:
            dpel_all.append(float(np.linalg.norm(tc[:m, 29:] - tg[:m, 29:], axis=1).max()) * 1e3)
        if r["release"] is not None and rel_g[i]:
            G = gpu["release"]
            dsp.append(abs(r["release"]["speed"] - G["speed"][i]))
            dang.append(abs(r["release"]["angle"] - G["angle"][i]))
            dhd.append(abs(r["release"]["heading"] - G["heading"][i]))
        if r["landing"] is not None and gpu["flight"]["landed"][i]:
            dpos.append(float(np.linalg.norm(np.asarray(r["landing"]["pos"][:2]) - np.asarray(gpu["flight"]["pos"][i][:2]))))
        if rc[i] == "valid" and rg[i] == "valid":
            dmark.append(abs(r["mark"] - gpu["mark"][i]))
        rows.append({"i": i, "cpu": rc[i], "gpu": rg[i], "cpu_mark": r["mark"], "gpu_mark": gpu["mark"][i],
                     "cpu_fell": r["fell"], "gpu_fall": [gpu["fall"][i], gpu["fall_t"][i]],
                     "cpu_steps": r["steps"], "gpu_steps": gpu["ctl"][i], "release_k": r["release_k"],
                     "cpu_style": r["style"], "gpu_style": {k_: gpu["release"][k_][i] for k_ in
                                                            ("above", "arm_deg", "axis_deg", "chest_deg")},
                     "pelvis_z": [[round(x[31], 3) for x in tc[::4]], [round(x[31], 3) for x in tg[::4]]]})
    conf = {}
    for a, b in zip(rc, rg):
        conf[f"{a} / {b}"] = conf.get(f"{a} / {b}", 0) + 1
    same_k = [r["release_k"] == gpu["release_k"][i] for i, r in enumerate(cpu) if r["release"] is not None]
    return {"n": n, "result_agree": float(agree.mean()), "valid_cpu": rc.count("valid"), "valid_gpu": rg.count("valid"),
            "fell_cpu": sum(r["fell"] is not None for r in cpu), "fell_gpu": int(sum(f > 0 for f in gpu["fall"])),
            "release_agree": float((rel_c == rel_g).mean()), "release_step_same": float(np.mean(same_k)) if same_k else 1.0,
            "joints_rad_before_release_median": pct(dq_pre, 50), "joints_rad_before_release_p95": pct(dq_pre, 95),
            "pelvis_mm_before_release_median": pct(dpel_pre, 50), "pelvis_mm_before_release_p95": pct(dpel_pre, 95),
            "pelvis_mm_whole_trial_median": pct(dpel_all, 50), "pelvis_mm_whole_trial_p95": pct(dpel_all, 95),
            "release_speed_ms_median": pct(dsp, 50), "release_speed_ms_p95": pct(dsp, 95),
            "release_angle_deg_p95": pct(dang, 95), "release_heading_deg_p95": pct(dhd, 95),
            "landing_m_median": pct(dpos, 50), "landing_m_p95": pct(dpos, 95),
            "mark_m_median": pct(dmark, 50), "mark_m_p95": pct(dmark, 95), "results": conf,
            "gpu_seconds": gpu["seconds"], "gpu_control_steps": gpu["steps"], "disagree": [x for x in rows if x["cpu"] != x["gpu"]][:40]}


def check(rep: dict) -> list[str]:
    """The tolerances (TOL) the report breaks."""
    out = []
    for part in ("flight", "trial"):
        r = rep.get(part)
        if r is None:
            continue
        out += [f"{part} {k} {r[k]:.4g} < {v}" for k, v in TOL[part].items() if not r[k] >= v]
        out += [f"{part} {k} {r[k]:.4g} > {v}" for k, v in TOL[part + "_max"].items() if not r[k] <= v]
    return out


def run(n: int = 512, flights: int = 4096, seed: int = 0, procs: int = 8, device: str = "cuda:0", only=None) -> dict:
    """Both trials (module docstring) and the tolerances they break (failures)."""
    rep = {}
    if only in (None, "flight") and flights:
        s = flight_samples(flights, seed)
        items = [{k: s[k][i] for k in s} for i in range(flights)]
        t0 = time.time()
        cpu = run_cpu("flight", items, procs)
        tc = time.time() - t0
        rep["flight"] = compare_flight(cpu, gpu_flight(s, device))
        rep["flight"]["cpu_seconds"] = tc
    if only in (None, "trial") and n:
        items = trial_samples(n, seed + 1)
        t0 = time.time()
        cpu = run_cpu("trial", items, procs)
        tc = time.time() - t0
        rep["trial"] = compare_trials(cpu, gpu_trials(items, [r["cmd"] for r in cpu], device))
        rep["trial"]["cpu_seconds"] = tc
    rep["failures"] = check(rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-side", nargs=3, metavar=("KIND", "IN", "OUT"))
    ap.add_argument("--n", type=int, default=512, help="trials")
    ap.add_argument("--flights", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", choices=["flight", "trial"])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cpu_side:
        kind, src, dst = a.cpu_side
        with open(src) as fh:
            cpu_side(kind, json.load(fh), dst)
        return 0
    rep = run(a.n, a.flights, a.seed, a.procs, a.device, a.only)
    print(json.dumps({k: ({x: y for x, y in v.items() if x != "disagree"} if isinstance(v, dict) else v)
                      for k, v in rep.items()}), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rep, fh, indent=1)
    return 1 if rep["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
