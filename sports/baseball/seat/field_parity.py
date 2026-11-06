"""field_parity: the field twin (field_gpu.FieldTwin, MuJoCo Warp, float32) against the match's own world
(sports/baseball/world.py World, MuJoCo 3.3.7, float64) under the same commands, and the twin's umpire geometry
(umpire_gpu) against referee.py and field.py.

    /opt/train/bin/python field_parity.py [--seconds 2] --out report.json   # the kit's Python; the CPU side runs in
                                                                             # RO_MATCH_PYTHON (the match's MuJoCo)

Trials (each robot compared strictly up to its first impact on the CPU side: a foot set down again after
LANDING_GAP_S without it, a contact of two of its own parts, or a touch of another robot; then over the whole trial):
  open     all nine robots on the field (the batter with the bat, the pitcher, the fielders, the catcher, three runners
           on the bases: World.place, the open-control arbiter on every robot), each robot's rows its placed pose plus
           0.05 rad sines (bodies/gpu/parity.open_rows), the roots free, the joint sensing off on both sides;
  closed   the kit's closed loop (row = q_ref + 0.5 (q_ref - q)) on every robot, the same placing;
  falls    the open loop over the whole trial: which robots fall (World.down / FieldTwin._falls) and when;
  support  one robot put down kneeling, upright, its pelvis well above FALL_Z, its knees just on the ground, every robot
           holding its pose: the support rule (World.down, FieldTwin._falls) calls its fall on both sides within
           SUPPORT_TOL control steps, the pelvis still up;
  geometry the umpire's tests on random points (touching a base, fair, in the zone, in the play area) equal referee.py's
           and field.py's; the tag's distance (umpire_gpu._tagged) against mj_geomDistance (referee._fielders) on
           placed pairs of a fielder and a runner that do not overlap (a holding box deep inside the runner's mesh,
           which the contacts never allow, reads as apart: the points are the mesh's surface).
The match world's state after the placing (qpos, qvel, the equalities) is the twin's start (FieldTwin.put_state).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for _p in (HERE, SPORT, ROOT, os.path.join(ROOT, "framework")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

LANDING_GAP_S = 0.1
TOL = {"joints_rad": 0.05, "root_m": 0.01}           # the kit's open / closed trials (bodies/gpu/parity.TOLERANCES)
DISTMAX = 0.2                                        # referee._fielders' mj_geomDistance distmax
TAG_TOL_M = 0.01                                     # the tag distance from points of the meshes: within 1 cm
GROUPS = ("legs", "waist", "arms")                   # make_twin.GROUPS


RATE_FRAC = 0.95                                     # of the speed limits (rows_of)
PLAN_STEPS = 2                                       # sport.toml [lowlevel] min_plan_interval_steps: one plan per 20 ms
SUPPORT_TOL = 2                                      # control steps: the support trial's falls


def rows_of(trial: str, chain, k: int, q, prev) -> np.ndarray:
    """The PLAN_STEPS rows planned at control step k (both sides): the open loop's sines, or the closed loop's
    q_ref + 0.5 (q_ref - q) with q measured at k; inside the joint ranges and within RATE_FRAC of the speed limits
    from the row before (prev: the last row planned), so the match's arbiter takes the plan as it is (it refuses a
    plan past them; the twin saturates it)."""
    from bodies.gpu import parity as P
    if trial == "support":
        rows = [np.asarray(chain.rest_q)] * PLAN_STEPS
    elif trial in ("open", "falls"):
        rows = [P.open_rows(chain, k + j) for j in range(PLAN_STEPS)]
    else:
        rows = [P.outer(chain, k + j, q) for j in range(PLAN_STEPS)]
    lo, hi = np.asarray(chain.lo), np.asarray(chain.hi)
    st = RATE_FRAC * np.asarray(chain.rate_limit_rad_s) * chain.control_dt
    out = []
    for r in rows:
        r = np.clip(np.clip(r, prev - st, prev + st), lo, hi)
        out.append(r)
        prev = r
    return np.stack(out)


def placing_cpu():
    """(slot, x, y, yaw) of the nine robots: placing() of field_gpu, the three runners on first, second, third
    facing the next base (match.py facing_next)."""
    import field as F
    import robot_model as RM
    out = []
    out.append((RM.BATTER, *F.BATTER_SPOT))
    out.append((RM.PITCHER, *F.MOUND))
    for i, (x, y) in zip(RM.FIELDERS, F.default_stations()):
        out.append((i, x, y, math.atan2(-y, -x)))
    out.append((RM.CATCHER, *F.CATCHER))
    for b, i in zip((1, 2, 3), RM.OFFENCE[1:]):
        (x0, y0), (x1, y1) = F.base_xy(b), F.base_xy(b + 1)
        out.append((i, x0, y0, math.atan2(y1 - y0, x1 - x0)))
    return sorted(out)


def kneel(W, r: int):
    """Robot r of the placed world W down on its knees (legs straight above them, the shins back), upright, its knees
    just on the ground (the highest pelvis at which a part other than its feet and glove touches it)."""
    import mujoco
    m, d = W.model, W.data
    a, fq = W.team.arbs[r], W.team.rigs[r].fqadr
    q = d.qpos[a.qadr].copy()
    q[:12] = 0.0
    q[[3, 9]] = 2.0                                   # the knees (Unitree's order: hip 3, knee, ankle 2; per leg)
    d.qpos[a.qadr] = q
    a.q_a[:] = a.q_b[:] = q                           # its targets (a plan continues from them)
    d.qpos[fq + 3:fq + 7] = (1.0, 0.0, 0.0, 0.0)
    d.qvel[:] = 0.0
    for z in np.arange(0.7, 0.2, -0.002):
        d.qpos[fq + 2] = z
        mujoco.mj_forward(m, d)
        for j in range(d.ncon):
            g = {int(d.contact[j].geom1), int(d.contact[j].geom2)}
            if W.ground in g and W.kind_nf[(g - {W.ground}).pop()] == r and d.contact[j].dist <= 0.0:
                return
    raise ValueError("kneel: no height touches")


# ------------------------------------------------------------------------------------------------ the CPU side
def cpu_side(trial: str, seconds: float) -> dict:
    """The match's World: every robot under open control, placed (placing_cpu), sensing off; the rows of the trial
    each control step (one-row plans); per control step every robot's root and joints, its impacts, the falls."""
    import mujoco
    import world as WD
    import robot_model as RM
    from bodies.gpu import chain as CH
    from bodies.gpu import parity as P
    W = WD.World(looks=False)
    for i in range(RM.N):
        W.set_control(i, True)
    for i, x, y, yaw in placing_cpu():
        W.place(i, x, y, yaw, stand=False, bat=i == RM.BATTER)
    m, d = W.model, W.data
    for a in W.team.arbs:
        a.sense = None
    if trial == "support":
        kneel(W, RM.FIELDERS[0])
    mujoco.mj_forward(m, d)
    chains = [CH.Chain.from_json(os.path.join(HERE, f"g1_{'batter' if RM.role(i) == RM.BATTER else 'fielder'}"
                                              "_chain.json")) for i in range(RM.N)]
    arbs = W.team.arbs
    q0 = [d.qpos[a.qadr].copy() for a in arbs]
    for c, q in zip(chains, q0):
        c.rest_q = q
    start = {"qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "eq_active": d.eq_active.astype(int).tolist()}
    root = [W.team.rigs[i].fqadr for i in range(RM.N)]
    kind = W.geom_kind
    steps = int(round(seconds / WD.DT))
    out = {"root": [], "joints": [], "falls": [], "refused": 0}
    pairs = [[set() for _ in range(RM.N)]]
    first_self = [None] * RM.N

    def probe(n):
        for j in range(d.ncon):
            g1, g2 = int(d.contact[j].geom1), int(d.contact[j].geom2)
            k1, k2 = int(kind[g1]), int(kind[g2])
            for a, b, ga, gb in ((k1, k2, g1, g2), (k2, k1, g2, g1)):
                if 0 <= a < RM.N:
                    if b == WD.GROUND:
                        pairs[-1][a].add((ga, gb))
                    elif (b == a or 0 <= b < RM.N) and first_self[a] is None:
                        first_self[a] = len(pairs) - 1
    prev = [q.copy() for q in q0]
    for k in range(steps):
        if k % PLAN_STEPS == 0:
            for i, a in enumerate(arbs):
                r = rows_of(trial, chains[i], k, d.qpos[a.qadr], prev[i])
                prev[i] = r[-1]
                why = a.plan(d, list(GROUPS), r, None, None, None, None)
                if why is not None:
                    out["refused"] += 1
                    out.setdefault("why", []).append([k, i, str(why)[:120]])
        ev = W.step(probe)
        out["root"].append([d.qpos[r:r + 7].tolist() for r in root])
        out["joints"].append([d.qpos[a.qadr].tolist() for a in arbs])
        out["falls"] += [[k, e["robot"]] for e in ev if e["ev"] == "fall"]
        pairs.append([set() for _ in range(RM.N)])
    gap = int(round(LANDING_GAP_S / WD.DT))
    impact = []
    for i in range(RM.N):
        seq = [p[i] for p in pairs[1:]]
        land = P.landings(seq, gap)
        k_land = next((k for k, x in enumerate(land) if x), steps)
        impact.append(min(k_land, steps if first_self[i] is None else max(first_self[i] - 1, 0)))
    out.update(start=start, impact=impact, steps=steps)
    return out


def geometry_cpu(n: int = 4000, seed: int = 0) -> dict:
    """Random points and the match's answers: referee.touching, field.fair / in_zone / in_play_area; placed pairs of
    a fielder holding with its glove or hand and a runner: mj_geomDistance of the holding geoms to the runner's
    (referee._fielders), with the world's qpos."""
    import mujoco
    import field as F
    import referee as RF
    import robot_model as RM
    import world as WD
    rng = np.random.default_rng(seed)
    xy = np.c_[rng.uniform(F.BACKSTOP - 1.0, F.FENCE + 7.0, n), rng.uniform(-F.FENCE, F.FENCE, n)]   # the field and past it
    near = np.array([F.base_xy(b) for b in (1, 2, 3, 4)])[rng.integers(0, 4, n)] + rng.normal(0, 0.3, (n, 2))
    pts = np.r_[xy, near]
    out = {"pts": pts.tolist(),
           "touch": [[RF.touching(b, x, y) for b in (1, 2, 3, 4)] for x, y in pts],
           "fair": [F.fair(x, y) for x, y in pts], "play": [F.in_play_area(x, y) for x, y in pts]}
    yz = np.c_[rng.uniform(-0.5, 0.5, n), rng.uniform(0.1, 1.0, n)]
    out["yz"], out["zone"] = yz.tolist(), [F.in_zone(y, z, 0.0368) for y, z in yz]
    # the tag: fielder 2 (the first baseman) and runner 6 placed apart at random, the glove's and hand's distance
    W = WD.World(looks=False)
    m, d = W.model, W.data
    for i, x, y, yaw in placing_cpu():                       # every robot apart (qpos0 stacks them)
        W.place(i, x, y, yaw, stand=False, bat=i == RM.BATTER)
    cx, cy = 12.0, -20.0                                     # foul ground clear of the others
    W.place(RM.FIELDERS[0], cx, cy, 0.0, stand=False, bat=False)
    tags = []
    for t in range(200):
        a = rng.uniform(-math.pi, math.pi)
        r = rng.uniform(0.25, 0.9)
        W.place(6, cx + r * math.cos(a), cy + r * math.sin(a), rng.uniform(-math.pi, math.pi), stand=False, bat=False)
        mujoco.mj_forward(m, d)
        if any(mujoco.mj_geomDistance(m, d, h, g, 0.2, None) <= 0.0 for h in W.body_geoms[RM.FIELDERS[0]]
               for g in W.body_geoms[6]):
            continue                                         # placed overlapping: never so under the contacts
        row = {"qpos": d.qpos.tolist()}
        for side, names in (("glove", RM.GLOVE_GEOMS), ("hand", ("hand",))):
            hand = [m.geom(RM.prefix(RM.FIELDERS[0]) + nm).id for nm in names]
            row[side] = min(mujoco.mj_geomDistance(m, d, h, g, 0.2, None) for h in hand for g in W.body_geoms[6])
        tags.append(row)
    out["tags"] = tags
    return out


def _cpu(what: str, seconds: float) -> dict:
    py = os.environ.get("RO_MATCH_PYTHON", "python3")
    r = subprocess.run([py, os.path.abspath(__file__), "--cpu-side", what, "--seconds", str(seconds)],
                       capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": ""})
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------------ the GPU side
def gpu_trial(trial: str, cpu: dict, device: str = "cuda:0") -> dict:
    import torch
    import field_gpu as FG
    tw = FG.FieldTwin(num_envs=1, device=device, sensing=False)
    st = cpu["start"]
    tw.put_state([0], torch.tensor(st["qpos"])[None], torch.tensor(st["qvel"])[None], torch.tensor(st["eq_active"])[None])
    chains = [c for c in tw.role_chains]
    import copy
    chains = [copy.deepcopy(c) for c in chains]
    q0 = tw.state()["joint_pos"][0].cpu().numpy()
    for c, q in zip(chains, q0):
        c.rest_q = q.astype(float)
    root, joints, falls = [], [], []
    prev = [q.astype(float) for q in q0]
    for k in range(cpu["steps"]):
        if k % PLAN_STEPS == 0:
            q = tw.state()["joint_pos"][0].cpu().numpy()
            plan = np.stack([rows_of(trial, c, k, q[i], prev[i]) for i, c in enumerate(chains)], 1)    # (2, 9, 29)
            prev = list(plan[-1])
        s = tw.step(torch.tensor(plan[k % PLAN_STEPS], dtype=torch.float32)[None])
        root.append(torch.cat([s["root_pos"][0], s["root_quat"][0]], -1).cpu().numpy())
        joints.append(s["joint_pos"][0].cpu().numpy())
        ev = tw.ev[0, FG.EV["fall"]].item()
        if ev:
            w = int(tw.ev_who[0, FG.EV["fall"]])
            falls += [[k, i] for i in range(FG.NR) if w >> i & 1]
    return {"root": np.array(root), "joints": np.array(joints), "falls": falls}


def compare(cpu: dict, gpu: dict) -> dict:
    rc, jc = np.array(cpu["root"]), np.array(cpu["joints"])
    rg, jg = gpu["root"], gpu["joints"]
    out = {"robots": []}
    for i in range(rc.shape[1]):
        k = cpu["impact"][i]
        dj = np.abs(jc[:, i] - jg[:, i]).max(-1)
        dr = np.linalg.norm(rc[:, i, :3] - rg[:, i, :3], axis=-1)
        out["robots"].append({"robot": i, "strict_s": round(k * 0.02, 2),
                              "strict_joints_rad": float(dj[:k].max()) if k else 0.0,
                              "strict_root_m": float(dr[:k].max()) if k else 0.0,
                              "whole_joints_rad": float(dj.max()), "whole_root_m": float(dr.max())})
    out["strict_joints_rad"] = max(r["strict_joints_rad"] for r in out["robots"])
    out["strict_root_m"] = max(r["strict_root_m"] for r in out["robots"])
    return out


def geometry_gpu(cpu: dict, device: str = "cuda:0") -> dict:
    import torch
    import field_gpu as FG
    import umpire_gpu as UG
    import robot_model as RM
    t = lambda x: torch.tensor(x, device=device)  # noqa: E731
    pts = t(cpu["pts"]).float()
    out = {"touch_diff": int((UG.touching(pts).cpu().numpy() != np.array(cpu["touch"])).sum()),
           "fair_diff": int((UG.fair(pts[:, 0], pts[:, 1]).cpu().numpy() != np.array(cpu["fair"])).sum()),
           "play_diff": int((UG.in_play_area(pts[:, 0], pts[:, 1]).cpu().numpy() != np.array(cpu["play"])).sum())}
    yz = t(cpu["yz"]).float()
    out["zone_diff"] = int((UG.in_zone(yz[:, 0], yz[:, 1], 0.0368).cpu().numpy() != np.array(cpu["zone"])).sum())

    class Tw(UG.UmpireMixin, FG.FieldTwin):
        pass
    tags = cpu["tags"]
    tw = Tw(num_envs=len(tags), device=device, sensing=False)
    tw.put_state(torch.arange(len(tags)), t([r["qpos"] for r in tags]))
    j = RM.OFFENCE.index(6)
    err, wrong = [], 0
    for side, sd in (("glove", 0), ("hand", 1)):
        tw.hold_side = torch.full((len(tags),), sd, device=device)
        tw.r_live[:] = True
        tw._tagged(torch.full((len(tags),), RM.FIELDERS[0], device=device))
        d = np.minimum(tw.tag_dist[:, j].cpu().numpy(), DISTMAX)   # mj_geomDistance stops at its distmax
        ref = np.array([r[side] for r in tags])
        ok = ref < DISTMAX
        apart = ok & (ref > 0.0)                  # overlapping parts (0 or less): no depth from points, the verdict only
        err += (d[apart] - ref[apart]).tolist()
        wrong += int(((d[ok] <= UG.TAG_M) != (ref[ok] <= UG.TAG_M)).sum())
    err = np.array(err)
    out.update(tag_pairs=len(err), tag_verdicts=int(sum((np.array([r[s_] for r in tags]) < DISTMAX).sum()
                                                         for s_ in ("glove", "hand"))), tag_err_mean_m=float(err.mean()), tag_err_max_m=float(np.abs(err).max()),
               tag_wrong=wrong)
    return out


def support_trial(rep: dict, device: str) -> dict:
    """The support trial (module docstring): the kneeling robot's first fall on each side; failures into rep."""
    import field_gpu as FG
    import robot_model as RM
    cpu = _cpu("support", 0.4)
    gpu = gpu_trial("support", cpu, device)
    r = RM.FIELDERS[0]
    kc = next((k for k, i in cpu["falls"] if i == r), None)
    kg = next((k for k, i in gpu["falls"] if i == r), None)
    out = {"robot": r, "cpu_step": kc, "gpu_step": kg}
    if kc is None or kg is None or abs(kc - kg) > SUPPORT_TOL:
        rep["failures"].append(f"support: robot {r} falls at control step {kc} (CPU), {kg} (GPU)")
    else:
        out["cpu_pelvis_z"] = float(np.array(cpu["root"])[kc, r, 2])
        out["gpu_pelvis_z"] = float(gpu["root"][kg, r, 2])
        if min(out["cpu_pelvis_z"], out["gpu_pelvis_z"]) <= FG.FALL_Z:
            rep["failures"].append(f"support: the pelvis was down already ({out})")
    return out


def run(seconds: float = 2.0, device: str = "cuda:0") -> dict:
    rep = {"trials": {}, "failures": []}
    for trial, s in (("open", seconds), ("closed", min(seconds, 1.0)), ("falls", 2 * seconds)):
        cpu = _cpu(trial, s)
        gpu = gpu_trial(trial, cpu, device)
        c = compare(cpu, gpu)
        c["refused_rows"] = cpu["refused"]
        if trial == "falls":
            c = {"cpu_falls": cpu["falls"], "gpu_falls": gpu["falls"], "refused_rows": cpu["refused"],
                 "whole_root_m": max(r["whole_root_m"] for r in c["robots"])}
        else:
            for key, tol in (("strict_joints_rad", TOL["joints_rad"]), ("strict_root_m", TOL["root_m"])):
                if c[key] > tol:
                    rep["failures"].append(f"{trial}: {key} {c[key]:.3g} > {tol}")
        rep["trials"][trial] = c
    rep["trials"]["support"] = support_trial(rep, device)
    g = geometry_gpu(_cpu("geometry", 0.0), device)
    rep["trials"]["geometry"] = g
    for k in ("touch_diff", "fair_diff", "play_diff", "zone_diff"):
        if g[k]:
            rep["failures"].append(f"geometry: {k} {g[k]}")
    if g["tag_err_max_m"] > TAG_TOL_M or g["tag_wrong"]:
        rep["failures"].append(f"geometry: tag distance off by {g['tag_err_max_m']:.3g} m > {TAG_TOL_M}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-side", default=None)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    if a.cpu_side:
        r = geometry_cpu() if a.cpu_side == "geometry" else cpu_side(a.cpu_side, a.seconds)
        print(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        return
    rep = run(a.seconds, a.device)
    txt = json.dumps(rep, indent=1, default=float)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt)
    print(json.dumps({t: {k: v for k, v in r.items() if k != "robots"} for t, r in rep["trials"].items()}, default=float))
    print("failures:", rep["failures"])
    sys.exit(1 if rep["failures"] else 0)


if __name__ == "__main__":
    main()
