"""Parity of the court twin (seat/court_gpu.py CourtTwin: the four robots, the net, the sand, the falls) with the match's
own world (world.World with the four robots under open robot control, walkerless; plugin.Volley.robot_contacts and
falls; MuJoCo 3.3.7), the same joint commands from the same placements. Joint sensing off on both sides (the strict
trial). Scenarios (one world each in the twin):

  stand    the places of a service, every robot holding its placement pose
  wave     the same places, the waist and the arms on random sines (legs held)
  net      two robots of the two sides facing the net from 0.3-0.4 m, raising their arms forward through it: their
           net touches (World.net_touches)
  bump     a robot of each side on one half facing each other, raising their arms into each other: the robots'
           contact on the opponent's side (plugin.Volley.robot_contacts -> referee.opponent_contact's side)
  fall     one robot limp (kp = kd = 0): its fall (World.fallen) and its standing up 3 s later (plugin.Volley.falls)

Compared: each robot's joints and pelvis over time, strictly in a window, and over the whole run (after contacts
single trajectories drift apart), and the events' first steps (net touch per robot, bump and its side, fallen,
stood up). The window ends at the first contact other than the feet on the sand at any physics step (a robot's
self-contact, a part on the sand, the net, another robot) or at the first physics step where the two sides' feet
have different contact points with the sand. MuJoCo Warp is not bit-reproducible (bodies/gpu/parity.py): in resting
contact its steps agree with MuJoCo C to float32 rounding, but when a robot tips over its feet that rounding decides
in which physics step a foot's contact point appears or goes, and the joints jump apart at once (identical copies of
"stand" on one GPU: 1-3 of 32 switch a foot contact point a physics step off at 1.37 s and jump by up to 3.2e-3 rad,
the others stay within 1.6e-6 rad). So the strict comparison stops where the contact points of the two sides part.

    /opt/train/bin/python seat/court_parity.py --out report.json        (RO_MATCH_PYTHON: the match's python3 with
                                                                         MuJoCo 3.3.7)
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

MODEL = os.path.join(HERE, "g1_court_twin.xml")
CHAIN = os.path.join(HERE, "g1_chain.json")
NJ, R = 29, 4
SUB = json.load(open(os.path.join(HERE, "g1_court.json")))["steps"]["physics_per_control"]   # 5 physics steps a control step
WAIST, ARMS = slice(12, 15), slice(15, 29)
L_SH, R_SH = 15, 22                                  # the shoulders' pitch (left, right arm)
TOL = {"joint_rad_to_contact": 1e-4, "pelvis_mm_to_contact": 0.05,   # in the window; measured over 10 runs each
       "event_steps": 1, "fall_steps": 1}                                # (--waves 6): RTX 4090 <= 8.3e-6 rad, 0.0054 mm;
                                                                         # RTX PRO 6000 <= 8.3e-6 rad, 0.0057 mm; events the same step


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


def _facts():
    return json.load(open(os.path.join(HERE, "g1_court.json")))


def _places():
    import court as CO
    f = _facts()
    P = f["placement"]
    srv = (-(CO.HALF_L + P["server_x_beyond_end_line"]), 0.0, 0.0)
    return [srv, (-P["mate"][0], P["mate"][1], 0.0), (P["receivers_x"], P["receivers_y"][0], math.pi),
            (P["receivers_x"], P["receivers_y"][1], math.pi)]


# ------------------------------------------------------------------------------------------------ scenarios
def make_scenarios(n_wave: int = 24, seed: int = 0) -> dict:
    """places (S, 4, 3) x, y, yaw; rows (S, K, 4, 29); kp, kd (S, 4, 29) or nan (the platform's); names; K."""
    from bodies.gpu.chain import Chain
    c = Chain.from_json(CHAIN)
    rest = np.asarray(c.rest_q, float)
    kp0, kd0 = np.asarray(c.kp, float), np.asarray(c.kd, float)
    rng = np.random.default_rng(seed)
    K = 450                                          # 4.5 s
    t = (np.arange(K) + 1) * c.control_dt
    names, places, rows, kps, kds = [], [], [], [], []

    def add(name, pl, rw, kp=None, kd=None):
        names.append(name)
        places.append(np.asarray(pl, float))
        rows.append(rw)
        kps.append(np.tile(kp0, (R, 1)) if kp is None else kp)
        kds.append(np.tile(kd0, (R, 1)) if kd is None else kd)

    base = np.tile(rest, (K, R, 1))
    add("stand", _places(), base.copy())
    for k in range(n_wave):
        rw = base.copy()
        f = rng.uniform(0.3, 1.2, (R, 17))
        ph = rng.uniform(0, 2 * math.pi, (R, 17))
        a = rng.uniform(0.05, 0.35, (R, 17))
        a[:, :3] *= 0.4                              # the waist gently
        rw[:, :, 12:] += a[None] * np.sin(2 * math.pi * f[None] * t[:, None, None] + ph[None])
        add(f"wave{k}", _places(), rw)
    ramp = np.clip(t / 1.0, 0, 1)[:, None]
    for k, d in enumerate((0.30, 0.35, 0.40)):       # two robots facing the net, their arms forward through it
        pl = [(-4.0, 0.0, 0.0), (-d, 0.6, 0.0), (d, -0.6, math.pi), (4.0, 1.0, math.pi)]
        rw = base.copy()
        for i in (1, 2):
            for sh in (L_SH, R_SH):
                rw[:, i, sh] = rest[sh] + ramp[:, 0] * (-1.6 - rest[sh])
        add(f"net{k}", pl, rw)
    for k, gap in enumerate((0.9, 1.0)):              # a robot of each side on the +x half, arms into each other
        pl = [(-4.0, 0.0, 0.0), (1.0, 0.4, 0.0), (1.0 + gap, 0.4, math.pi), (3.6, -1.6, math.pi)]
        rw = base.copy()
        for i in (1, 2):
            for sh in (L_SH, R_SH):
                rw[:, i, sh] = rest[sh] + ramp[:, 0] * (-1.6 - rest[sh])
        add(f"bump{k}", pl, rw)
    for k, who in enumerate((0, 3)):                  # one robot limp: it falls; stood up 3 s later
        kp, kd = np.tile(kp0, (R, 1)), np.tile(kd0, (R, 1))
        kp[who], kd[who] = 0.0, 0.0
        add(f"fall{k}", _places(), base.copy(), kp, kd)
    return {"names": names, "places": np.stack(places), "rows": np.stack(rows).astype(np.float32),
            "kp": np.stack(kps), "kd": np.stack(kds), "K": K}


# ------------------------------------------------------------------------------------------------ the twin
def run_gpu(S: dict, device: str = "cuda:0") -> dict:
    import torch
    import court_gpu as CG
    from bodies.gpu.chain import Chain
    c = Chain.from_json(CHAIN)
    c.sensing = None
    n, K = len(S["names"]), int(S["K"])
    tw = CG.CourtTwin(MODEL, c, num_envs=n, device=device, ball=False)
    pl = torch.as_tensor(S["places"], dtype=torch.float32, device=device)
    tw.reset(pos=pl[..., :2], yaw=pl[..., 2])
    rows = torch.as_tensor(S["rows"], device=device)
    kp = torch.as_tensor(S["kp"], dtype=torch.float32, device=device)
    kd = torch.as_tensor(S["kd"], dtype=torch.float32, device=device)
    q = np.zeros((n, K, R, NJ), np.float32)
    pel = np.zeros((n, K, R, 3), np.float32)
    net = np.zeros((n, K, R), bool)
    bump = np.zeros((n, K), np.int32)
    fallen = np.zeros((n, K, R), bool)
    stood = np.zeros((n, K, R), bool)
    body = np.zeros((n, K, R), bool)
    selfc = np.zeros((n, K, R), bool)
    feet = np.zeros((n, K, CG.SUB, R), np.int16)
    m = tw.m
    root = np.array([int(m.body_rootid[m.geom_bodyid[g]]) for g in range(m.ngeom)])
    rob = torch.as_tensor([tw.pelvis_bodies.index(r) if r in tw.pelvis_bodies else -1 for r in root], device=device)
    foot = torch.as_tensor([is_foot(m, g) for g in range(m.ngeom)], device=device)
    step_feet = []
    contacts = tw._contacts

    def count_feet(s_):                              # after each physics step: each robot's foot-sand contact points
        contacts(s_)
        nc = int(tw.nacon[0])
        g = tw.contact_geom[:nc].long()
        w = tw.contact_world[:nc].long()
        ff = ((g[:, 0] == tw.floor_geom) & foot[g[:, 1]]) | ((g[:, 1] == tw.floor_geom) & foot[g[:, 0]])
        who = torch.where(g[:, 0] == tw.floor_geom, tw.owner[g[:, 1]], tw.owner[g[:, 0]])
        cnt = torch.zeros(n * R, device=device)
        cnt.index_add_(0, (w * R + who.clamp_min(0))[ff], torch.ones(int(ff.sum()), device=device))
        step_feet.append(cnt.view(n, R))

    tw._contacts = count_feet
    t0 = time.time()
    for k in range(K):
        step_feet.clear()
        st = tw.step(rows[:, k], kp=kp, kd=kd)
        feet[:, k] = torch.stack(step_feet, 1).cpu().numpy()
        q[:, k] = st["joint_pos"].cpu().numpy()
        pel[:, k] = st["root_pos"].cpu().numpy()
        net[:, k] = tw.ev.net.any(0).cpu().numpy()
        bump[:, k] = tw._bumps().cpu().numpy()
        fallen[:, k] = tw.fallen.cpu().numpy()
        stood[:, k] = tw.stood_up.cpu().numpy()
        body[:, k] = torch.stack([tw._load[(tw._load_k - 1 - j) % tw._load.shape[0]] > 0          # any physics
                                  for j in range(CG.SUB)]).any(0).cpu().numpy()                    # step of it
        nc = int(tw.nacon[0])
        g = tw.contact_geom[:nc].long()
        a, b = rob[g[:, 0]], rob[g[:, 1]]
        same = (a >= 0) & (a == b)
        sc = torch.zeros(n * R, device=device)
        sc.index_add_(0, (tw.contact_world[:nc].long() * R + a.clamp_min(0))[same], torch.ones(int(same.sum()), device=device))
        selfc[:, k] = (sc.view(n, R) > 0).cpu().numpy()
    return {"q": q, "pelvis": pel, "net": net, "bump": bump, "fallen": fallen, "stood": stood, "body": body,
            "selfc": selfc, "feet": feet, "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------ the match
def _cpu_one(args):
    """One scenario on the match's world (MuJoCo 3.3.7): world.World as a low-level match builds it (open robots,
    walkerless), the joint sensors off; each control step every robot's joints command (all 29 targets, kp, kd)
    through World.command, World.step; plugin.Volley.falls and robot_contacts on a stand-in of the match."""
    import types

    import mujoco
    import plugin as P
    import referee as RF
    import world as W
    places, rows, kp, kd = args
    W.OPEN_ARB = {**W.OPEN_ARB, "sensing": None}
    w = W.World(P.S, np.zeros(3), [], looks=False, n=R, open_robots=range(R), walkerless=range(R))
    for i, (x, y, yaw) in enumerate(places):
        w.place(i, float(x), float(y), float(yaw))
    mujoco.mj_forward(w.model, w.data)
    half = {0: -1, 1: -1, 2: 1, 3: 1}
    M = types.SimpleNamespace(W=w, n=R, _owner=None, fall=RF.Falls(R, P.FALL_UP_S), side_of_robot=lambda i: half[i])
    K = rows.shape[0]
    q = np.zeros((K, R, NJ), np.float32)
    pel = np.zeros((K, R, 3), np.float32)
    net = np.zeros((K, R), bool)
    bump = np.zeros(K, np.int32)
    fallen = np.zeros((K, R), bool)
    stood = np.zeros((K, R), bool)
    body = np.zeros((K, R), bool)
    selfc = np.zeros((K, R), bool)
    feet = np.zeros((K, SUB, R), np.int16)
    root = np.array([int(w.model.body_rootid[w.model.geom_bodyid[g]]) for g in range(w.model.ngeom)])
    rob = np.array([w.pelvis.index(r) if r in w.pelvis else -1 for r in root])
    foot = np.array([is_foot(w.model, g) for g in range(w.model.ngeom)])
    floor = mujoco.mj_name2id(w.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    step_feet = []
    ground_load = w.ground_load

    def count_feet():                                # World.step calls it after each physics step
        ground_load()
        g = w.data.contact.geom[:w.data.ncon]
        ff = ((g[:, 0] == floor) & foot[g[:, 1]]) | ((g[:, 1] == floor) & foot[g[:, 0]])
        who = np.where(g[:, 0] == floor, rob[g[:, 1]], rob[g[:, 0]])[ff]
        step_feet.append(np.bincount(who, minlength=R)[:R])

    w.ground_load = count_feet
    for k in range(K):
        for i in range(R):
            why = w.command(i, {"type": "joints", "q": rows[k, i].tolist(), "kp": kp[i].tolist(),
                                "kd": kd[i].tolist()})
            assert why is None, why
        placed = list(w.placed)
        step_feet.clear()
        evs = w.step()
        feet[k] = np.stack(step_feet)
        for e in evs:
            if e["kind"] == "net":
                net[k, e["robot"]] = True
        for e in P.Volley.robot_contacts(M):
            (si, sj), x = e["sides"], e["point"][0]
            if bump[k] == 0:
                for s in (si, sj):
                    if x * s < 0:
                        bump[k] = s
                        break
        fallen[k] = [w.fallen(i) for i in range(R)]
        P.Volley.falls(M, float(w.data.time))
        stood[k] = [w.placed[i] != placed[i] for i in range(R)]
        body[k] = w.load[:, [(w.load_k - 1 - j) % w.load.shape[1] for j in range(SUB)]].max(1) > 0   # any step
        g = w.data.contact.geom[:w.data.ncon]
        a, b = rob[g[:, 0]], rob[g[:, 1]]
        for i in a[(a >= 0) & (a == b)]:
            selfc[k, i] = True
        for i in range(R):
            q[k, i] = w.data.qpos[w.arbs[i].qadr]
            a = w.rigs[i].fqadr
            pel[k, i] = w.data.qpos[a:a + 3]                # (xpos is the step's start: qpos is after it)
    return {"q": q, "pelvis": pel, "net": net, "bump": bump, "fallen": fallen, "stood": stood, "body": body,
            "selfc": selfc, "feet": feet}


def run_cpu(S: dict, procs: int = 8) -> dict:
    from multiprocessing import Pool
    args = [(S["places"][s], S["rows"][s], S["kp"][s], S["kd"][s]) for s in range(len(S["names"]))]
    with Pool(procs) as pool:
        res = pool.map(_cpu_one, args)
    return {k: np.stack([r[k] for r in res]) for k in res[0]}


def _cpu_subprocess(S: dict, procs: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "in.npz"), os.path.join(tmp, "out.npz")
        np.savez(a, **{k: v for k, v in S.items() if k != "names"}, names=np.array(S["names"]))
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", "--inp", a, "--out", b,
                        "--procs", str(procs)], check=True)
        with np.load(b) as z:
            return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ comparing
def is_foot(m, g: int) -> bool:
    """Whether geom g is a foot's (its body a robot's ankle_roll_link: World.not_feet leaves these out)."""
    return m.body(int(m.geom_bodyid[g])).name.endswith("ankle_roll_link")


def _first(x) -> int:
    """The first step where x is true, -1 if never."""
    i = np.flatnonzero(x)
    return int(i[0]) if len(i) else -1


def compare(S: dict, G: dict, Cp: dict) -> dict:
    out = {}
    for s, name in enumerate(S["names"]):
        contact = np.flatnonzero(Cp["body"][s].any(-1) | G["body"][s].any(-1) | Cp["net"][s].any(-1) |
                                 (Cp["bump"][s] != 0) | Cp["selfc"][s].any(-1) | G["selfc"][s].any(-1))
        split = np.flatnonzero((G["feet"][s] != Cp["feet"][s]).any(axis=(1, 2)))
        kc = int(contact[0]) if len(contact) else int(S["K"])
        kf = int(split[0]) if len(split) else int(S["K"])
        k1 = min(kc, kf)
        dq = np.abs(G["q"][s] - Cp["q"][s]).max(axis=(1, 2))
        dp = np.linalg.norm(G["pelvis"][s] - Cp["pelvis"][s], axis=-1).max(axis=1) * 1000
        big = np.flatnonzero(dq > 1e-3)
        rec = {"first_contact_step": kc, "feet_split_step": kf, "window_steps": k1,
               "joint_1mrad_step": int(big[0]) if len(big) else -1,
               "joint_rad_to_contact": float(dq[:max(k1, 1)].max()),
               "pelvis_mm_to_contact": float(dp[:max(k1, 1)].max()), "joint_rad_all": float(dq.max()),
               "pelvis_mm_all": float(dp.max())}
        for key in ("net", "fallen", "stood"):
            rec[key] = [[_first(G[key][s][:, i]), _first(Cp[key][s][:, i])] for i in range(R)]
        rec["bump"] = [_first(G["bump"][s] != 0), _first(Cp["bump"][s] != 0),
                       int(G["bump"][s][G["bump"][s] != 0][0]) if (G["bump"][s] != 0).any() else 0,
                       int(Cp["bump"][s][Cp["bump"][s] != 0][0]) if (Cp["bump"][s] != 0).any() else 0]
        out[name] = rec
    return out


def check(rep: dict, tol: dict = TOL) -> list[str]:
    bad = []
    for name, r in rep["scenarios"].items():
        if r["joint_rad_to_contact"] > tol["joint_rad_to_contact"]:
            bad.append(f"{name}: joints {r['joint_rad_to_contact']:.4g} rad before the first contact")
        if r["pelvis_mm_to_contact"] > tol["pelvis_mm_to_contact"]:
            bad.append(f"{name}: pelvis {r['pelvis_mm_to_contact']:.4g} mm before the first contact")
        for key, lim in (("net", tol["event_steps"]), ("fallen", tol["fall_steps"]), ("stood", tol["fall_steps"])):
            for i, (g, c) in enumerate(r[key]):
                if (g < 0) != (c < 0) or abs(g - c) > lim:
                    bad.append(f"{name}: {key} robot {i} at step {g} (twin) vs {c} (match)")
        g, c, sg, sc = r["bump"]
        if (g < 0) != (c < 0) or abs(g - c) > tol["event_steps"] or sg != sc:
            bad.append(f"{name}: bump at {g} side {sg} (twin) vs {c} side {sc} (match)")
    return bad


def run(n_wave: int = 24, seed: int = 0, device: str = "cuda:0", procs: int = 8) -> dict:
    S = make_scenarios(n_wave, seed)
    G = run_gpu(S, device)
    Cp = _cpu_subprocess(S, procs)
    rep = {"scenarios": compare(S, G, Cp), "twin_seconds": G["seconds"], "tolerances": TOL}
    rep["failures"] = check(rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-side", action="store_true")
    ap.add_argument("--inp")
    ap.add_argument("--out")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--waves", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cpu_side:
        with np.load(a.inp) as z:
            S = {k: z[k] for k in z.files}
        S["names"] = list(S["names"])
        np.savez(a.out, **run_cpu(S, a.procs))
        return
    rep = run(a.waves, a.seed, procs=a.procs)
    txt = json.dumps(rep, indent=1)
    if a.out:
        open(a.out, "w").write(txt)
    print(json.dumps({"failures": rep["failures"], "twin_seconds": rep["twin_seconds"]}, indent=1))


if __name__ == "__main__":
    main()
