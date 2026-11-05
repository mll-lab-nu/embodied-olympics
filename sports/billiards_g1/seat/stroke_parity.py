"""Parity of the stroke twin (seat/stroke_gpu.py) with the match's stroke stage (stage.run, MuJoCo 3.3.7), and of the
shots that follow (table_batch.py: the match's Game.shoot on each side's stroke). The same stroke commands on both
sides, from the same ready pose (the match side's stage.World.ready, handed to the twin):

  path     every 10 ms control step up to the tip's contact: the robot's joints, its pelvis, the cue's dome centre and
           axis (the twin's worlds against the match's recorded frames);
  contact  how the stroke ended (contact, fall, timeout) and its foul (stroke_gpu.FAULTS: eightball.stroke_fault's
           order), the time of contact and the cue there (V0, phi, theta, a, b), in_groove and the bridge's load;
  table    each side's stroke played by the match's rules from the same game state and execution draw: the first ball
           hit, the balls potted, the foul, who is on turn next, where the cue ball stops.

    /opt/train/bin/python seat/stroke_parity.py --bank strokes.json --replicas 4 --out report.json
    (RO_MATCH_PYTHON: the match's python3 with MuJoCo 3.3.7; RO_TABLE_PYTHON: a Python with pooltool 0.6.0)

A bank is a JSON list of {"id", "pos": {ball: [x, y]} (the cue ball included), "cmd": a low-level stroke command
(stance [x, y, facing_deg], bridge, grip_m, ext_m, rows or rows_z, qd(_z), tau(_z), kp(_z), kd(_z)), "call"}.
tests/test_gpu_kit.py makes one from the public low-level cases with our reference program (--bank-side).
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
COLUMNS = ("rows", "qd", "tau", "kp", "kd")
TOL = {"contact_agree": 1.0, "fault_agree": 0.95, "t_contact_ms_median": 2.0, "t_contact_ms_max": 10.0,
       "V0_rel_median": 0.005, "V0_rel_p95": 0.02, "phi_deg_median": 0.1, "phi_deg_p95": 0.3,
       "theta_deg_median": 0.15, "theta_deg_p95": 0.3, "ab_median": 0.06, "ab_p95": 0.15, "bridge_load_n_p95": 1.0,
       "path_joints_rad_p95": 0.03, "path_root_m_p95": 0.005, "path_cue_m_p95": 0.08, "path_axis_deg_p95": 5.0,
       "table_agree": 0.85}
# measured (an RTX PRO 6000, the kit 0.2.0; 15 public strokes x 8 worlds; the 4090 run: 3 x 2): contact and foul
# agree 1.0, t 0.19 / 2.6 ms (median / max), V0 0.1 % / 0.64 % (median / p95), phi 0.018 / 0.084 deg, theta up to
# 0.087 deg, a, b 0.013 / 0.065, the bridge's load 0.41-0.44 N (p95), the path (p95) joints 0.014 rad, pelvis 1.9 mm,
# dome 3.8 cm and axis 2.4 deg (one hand stroke, s061, before contact), the table's events 0.93; about twice that here


def match_python() -> str:
    return os.environ.get("RO_MATCH_PYTHON", "python3")


def columns(cmd: dict) -> dict:
    """A stroke command's columns as arrays (n, 29), plain or compact (stroke_codec); kp / kd of one row broadcast."""
    if SPORT not in sys.path:
        sys.path.insert(0, SPORT)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import stroke_codec as Z
    out = {}
    for c in COLUMNS:
        if c + "_z" in cmd:
            out[c] = np.asarray(Z.decode(cmd[c + "_z"], Z.SCALES[c]), float)
        elif cmd.get(c) is not None:
            out[c] = np.asarray(cmd[c], float)
        else:
            out[c] = None
    out["rows"] = np.atleast_2d(out["rows"])
    n = len(out["rows"])
    for c in ("qd", "tau", "kp", "kd"):
        if out[c] is not None:
            out[c] = np.array(np.broadcast_to(out[c], (n, out["rows"].shape[1])))
    return out


def stance_rad(cmd: dict) -> list:
    x, y, deg = cmd["stance"]
    return [float(x), float(y), math.radians(float(deg))]


def fault_of(r: dict, bridge_load_min_n: float) -> int:
    """stroke_gpu's fault code of a stage.run result (eightball.stroke_fault's order)."""
    if r.get("touched"):
        return 1
    if not r.get("contact"):
        return 2
    if "in_groove" in r and not r["in_groove"]:
        return 3
    if "bridge_load_n" in r and r["bridge_load_n"] < bridge_load_min_n:
        return 4
    return 0


# ------------------------------------------------------------------------------------------------ the match side
def _cpu_one(e: dict) -> dict:
    import mujoco
    import stage as ST
    cmd = e["cmd"]
    col = columns(cmd)
    bridge, ext, grip = cmd["bridge"], float(cmd.get("ext_m") or 0.0), cmd.get("grip_m")
    out = ST.run({k: tuple(v) for k, v in e["pos"].items()}, bridge, stance_rad(cmd), col["rows"], qd=col["qd"],
                 kp=col["kp"], kd=col["kd"], cap_s=15.0, record=True, tau=col["tau"], grip_m=grip, ext_m=ext)
    W = ST.world(bridge, ext)
    frames = np.asarray(out.pop("frames"))
    out.pop("ball_xyz", None)
    q = frames[:, W.arb.qadr]
    r = W.root
    x = np.zeros((len(frames), 9))
    for i, f in enumerate(frames):
        mujoco.mju_quat2Mat(x[i], f[W.cq + 3:W.cq + 7])
    return {"id": e["id"], "result": out, "ready": W.ready.tolist(), "grip": W.grip,
            "feat": {"joints": q.tolist(), "root": frames[:, r:r + 3].tolist(), "cue": frames[:, W.cq:W.cq + 3].tolist(),
                     "axis": x[:, [0, 3, 6]].tolist()}}


def cpu_side(bank_path: str, out_path: str, procs: int) -> None:
    """The match's stroke stage on every stroke of the bank (the match's Python), in procs processes."""
    for p in (SPORT, os.path.abspath(os.path.join(SPORT, "..", "..")), HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import kit  # noqa: F401
    except ImportError:
        links = tempfile.mkdtemp(prefix="billiards-kit-")
        os.symlink(os.path.abspath(os.path.join(SPORT, "..", "_kit")), os.path.join(links, "kit"))
        sys.path.insert(0, links)
    bank = json.load(open(bank_path))
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(_cpu_one, bank, chunksize=1)
    else:
        res = [_cpu_one(e) for e in bank]
    json.dump(res, open(out_path, "w"))


def run_cpu(bank: list, procs: int) -> list:
    with tempfile.TemporaryDirectory() as d:
        bp, op = os.path.join(d, "bank.json"), os.path.join(d, "cpu.json")
        json.dump(bank, open(bp, "w"))
        subprocess.run([match_python(), os.path.abspath(__file__), "--cpu-side", bp, op, "--procs", str(procs)],
                       check=True)
        return json.load(open(op))


# ------------------------------------------------------------------------------------------------ the twin side
def run_twin(bank: list, cpu: list, replicas: int, device: str = "cuda:0") -> dict:
    """Every stroke of the bank in `replicas` worlds of a StrokeTwin per bridge and extender: their results and their
    paths (per control step: joints, pelvis, dome centre, cue axis)."""
    import torch
    import stroke_gpu as SG
    by_id = {c["id"]: c for c in cpu}
    groups: dict = {}
    for i, e in enumerate(bank):
        groups.setdefault((e["cmd"]["bridge"], float(e["cmd"].get("ext_m") or 0.0)), []).append(i)
    res, feats, info = [None] * len(bank), [None] * len(bank), {}
    for (bridge, ext), idx in groups.items():
        N = len(idx) * replicas
        t0 = time.time()
        tw = SG.StrokeTwin(bridge, ext, num_envs=N, device=device)
        info[f"{bridge}/{ext}"] = {"num_envs": N, "init_s": round(time.time() - t0, 1)}
        cols = [columns(bank[i]["cmd"]) for i in idx]
        T = max(len(c["rows"]) for c in cols) + 5
        nj = cols[0]["rows"].shape[1]

        def pad(c, key, fill):
            a = c[key] if c[key] is not None else np.full_like(c["rows"], fill)
            return np.vstack([a, np.repeat(a[-1:], T - len(a), 0)])
        P = {k: torch.as_tensor(np.repeat(np.stack([pad(c, k, 0.0) for c in cols]), replicas, 0), dtype=torch.float32,
                                device=tw.dev) for k in ("rows", "qd", "tau")}
        for k, g in (("kp", 0), ("kd", 1)):
            import stage as ST
            P[k] = torch.as_tensor(np.repeat(np.stack([pad(c, k, 0.0) if c[k] is not None else
                                                       np.broadcast_to(ST.READY_GAINS[g], (T, nj)) for c in cols]),
                                             replicas, 0), dtype=torch.float32, device=tw.dev)
        grips: dict = {}
        for j, i in enumerate(idx):
            grips.setdefault(by_id[bank[i]["id"]]["grip"], []).append(j)
        for g, js in grips.items():
            ids = [j * replicas + r for j in js for r in range(replicas)]
            st = [stance_rad(bank[idx[j]]["cmd"]) for j in js for _ in range(replicas)]
            pos = [{k: tuple(v) for k, v in bank[idx[j]]["pos"].items()} for j in js for _ in range(replicas)]
            tw.place(ids, st, pos, grip_m=g, ready=by_id[bank[idx[js[0]]]["id"]]["ready"])
        F = {"joints": torch.zeros(N, T, nj, device=tw.dev), "root": torch.zeros(N, T, 3, device=tw.dev),
             "cue": torch.zeros(N, T, 3, device=tw.dev), "axis": torch.zeros(N, T, 3, device=tw.dev)}
        t0 = time.time()
        for _ in range(tw.gap):
            tw.step(P["rows"][:, 0], qd=P["qd"][:, 0], tau=P["tau"][:, 0], kp=P["kp"][:, 0], kd=P["kd"][:, 0])
        k = 0
        while k < T and bool(tw.live.any()):
            st = tw.step(P["rows"][:, k], qd=P["qd"][:, k], tau=P["tau"][:, k], kp=P["kp"][:, k], kd=P["kd"][:, k])
            F["joints"][:, k] = st["joint_pos"]
            F["root"][:, k] = st["root_pos"]
            F["cue"][:, k] = st["cue_pos"]
            F["axis"][:, k] = tw.cue_axis()
            k += 1
        torch.cuda.synchronize(tw.dev) if tw.dev.type == "cuda" else None
        info[f"{bridge}/{ext}"].update(steps=k, wall_s=round(time.time() - t0, 1))
        R = tw.results()
        Fc = {key: v[:, :k].cpu().numpy() for key, v in F.items()}
        for j, i in enumerate(idx):
            res[i] = R[j * replicas:(j + 1) * replicas]
            feats[i] = [{key: Fc[key][j * replicas + r] for key in Fc} for r in range(replicas)]
        del tw
        torch.cuda.empty_cache()
    return {"results": res, "feats": feats, "info": info}


# ------------------------------------------------------------------------------------------------ the comparison
def _ang(a, b):
    c = np.clip((np.asarray(a) * np.asarray(b)).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)),
                -1.0, 1.0)
    return np.degrees(np.arccos(c))


def compare(bank, cpu, tw, table=None) -> dict:
    import stroke_gpu as SG
    lm = SG.BRIDGE_LOAD_MIN_N
    rows = []
    for i, e in enumerate(bank):
        c = cpu[i]
        rc, fc = c["result"], {k: np.asarray(v) for k, v in c["feat"].items()}
        kc = int(rc["t_contact_s"] / 0.01) if rc.get("contact") else len(fc["joints"])
        for r, (rt, ft) in enumerate(zip(tw["results"][i], tw["feats"][i])):
            kt = int(rt["t_contact_s"] / 0.01) if rt.get("contact") else len(ft["joints"])
            w = max(0, min(kc, kt, len(fc["joints"]), len(ft["joints"])))
            row = {"id": e["id"], "replica": r, "bridge": e["cmd"]["bridge"], "window_steps": w,
                   "contact": [bool(rc.get("contact")), bool(rt.get("contact"))],
                   "fault": [fault_of(rc, lm), fault_of(rt, lm)]}
            if w:
                row["path"] = {"joints_rad": float(np.abs(fc["joints"][:w] - ft["joints"][:w]).max()),
                               "root_m": float(np.linalg.norm(fc["root"][:w] - ft["root"][:w], axis=-1).max()),
                               "cue_m": float(np.linalg.norm(fc["cue"][:w] - ft["cue"][:w], axis=-1).max()),
                               "axis_deg": float(_ang(fc["axis"][:w], ft["axis"][:w]).max())}
            if rc.get("contact") and rt.get("contact"):
                row["at_contact"] = {"t_ms": 1e3 * abs(rc["t_contact_s"] - rt["t_contact_s"]),
                                     "V0_rel": abs(rc["V0"] - rt["V0"]) / max(abs(rc["V0"]), 1e-9),
                                     "phi_deg": abs((rc["phi"] - rt["phi"] + 180.0) % 360.0 - 180.0),
                                     "theta_deg": abs(rc["theta"] - rt["theta"]),
                                     "a": abs(rc["a"] - rt["a"]), "b": abs(rc["b"] - rt["b"]),
                                     "bridge_load_n": abs(rc["bridge_load_n"] - rt["bridge_load_n"]),
                                     "in_groove": [rc.get("in_groove"), rt.get("in_groove")]}
            rows.append(row)
    rep = {"rows": rows, "summary": {}, "failures": [], "tolerances": TOL}
    S = rep["summary"]
    S["contact_agree"] = float(np.mean([r["contact"][0] == r["contact"][1] for r in rows]))
    S["fault_agree"] = float(np.mean([r["fault"][0] == r["fault"][1] for r in rows]))
    ac = [r["at_contact"] for r in rows if "at_contact" in r]
    for k in ("t_ms", "V0_rel", "phi_deg", "theta_deg", "a", "b", "bridge_load_n"):
        v = np.array([x[k] for x in ac]) if ac else np.zeros(1)
        S[k] = {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
    pa = [r["path"] for r in rows if "path" in r]
    for k in ("joints_rad", "root_m", "cue_m", "axis_deg"):
        v = np.array([x[k] for x in pa]) if pa else np.zeros(1)
        S["path_" + k] = {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
    if table is not None:
        S["table"] = table["summary"]
        rep["table_rows"] = table["rows"]
    F = rep["failures"]
    chk = [("contact_agree", S["contact_agree"] >= TOL["contact_agree"]),
           ("fault_agree", S["fault_agree"] >= TOL["fault_agree"]),
           ("t_contact_ms_median", S["t_ms"]["median"] <= TOL["t_contact_ms_median"]),
           ("t_contact_ms_max", S["t_ms"]["max"] <= TOL["t_contact_ms_max"]),
           ("V0_rel_median", S["V0_rel"]["median"] <= TOL["V0_rel_median"]),
           ("V0_rel_p95", S["V0_rel"]["p95"] <= TOL["V0_rel_p95"]),
           ("phi_deg_median", S["phi_deg"]["median"] <= TOL["phi_deg_median"]),
           ("phi_deg_p95", S["phi_deg"]["p95"] <= TOL["phi_deg_p95"]),
           ("theta_deg_median", S["theta_deg"]["median"] <= TOL["theta_deg_median"]),
           ("ab_median", max(S["a"]["median"], S["b"]["median"]) <= TOL["ab_median"]),
           ("theta_deg_p95", S["theta_deg"]["p95"] <= TOL["theta_deg_p95"]),
           ("ab_p95", max(S["a"]["p95"], S["b"]["p95"]) <= TOL["ab_p95"]),
           ("bridge_load_n_p95", S["bridge_load_n"]["p95"] <= TOL["bridge_load_n_p95"])]
    chk += [(f"path_{k}_p95", S[f"path_{k}"]["p95"] <= TOL[f"path_{k}_p95"])
            for k in ("joints_rad", "root_m", "cue_m", "axis_deg")]
    if table is not None:
        chk.append(("table_agree", table["summary"]["agree"] >= TOL["table_agree"]))
    F += [name for name, ok in chk if not ok]
    return rep


def table_part(bank, cpu, tw, workers: int, seed: int = 7) -> dict:
    """Each side's stroke as the shot of the same game state (the bank's table, after the break, nobody's group yet,
    the bank's call, the same execution draw): the match's shot records compared."""
    import table_batch as TB
    items, keys = [], []
    for i, e in enumerate(bank):
        game = {"seed": seed + i, "breaker": 0, "pos": e["pos"], "group": [None, None], "turn": 0,
                "ball_in_hand": None, "break_done": True, "k": 3, "n_shots": [2, 1]}
        dec = {"call": e.get("call", "safety")}
        items.append({"game": game, "player": 0, "decision": dec, "stroke": cpu[i]["result"]})
        keys.append((i, -1))
        for r, rt in enumerate(tw["results"][i]):
            items.append({"game": game, "player": 0, "decision": dec, "stroke": rt})
            keys.append((i, r))
    with TB.TableBatch(workers=workers) as tb:
        out = tb.shots(items)
    ref = {k[0]: o for k, o in zip(keys, out) if k[1] < 0}
    rows, agree = [], []
    for k, o in zip(keys, out):
        if k[1] < 0:
            continue
        a, b = ref[k[0]].get("shot", {}), o.get("shot", {})
        same = {f: a.get(f) == b.get(f) for f in ("first_hit", "potted", "foul", "keeps_turn", "cue_ball_pocketed")}
        ca, cb = ref[k[0]].get("game", {}).get("pos", {}).get("cue"), o.get("game", {}).get("pos", {}).get("cue")
        cue_m = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])) if ca and cb else None
        rows.append({"id": bank[k[0]]["id"], "replica": k[1], "same": same, "cue_ball_m": cue_m,
                     "match": {f: a.get(f) for f in ("first_hit", "potted", "foul")},
                     "twin": {f: b.get(f) for f in ("first_hit", "potted", "foul")}})
        agree.append(all(same.values()))
    cm = [r["cue_ball_m"] for r in rows if r["cue_ball_m"] is not None]
    return {"rows": rows, "summary": {"agree": float(np.mean(agree)) if agree else 0.0, "n": len(agree),
                                      "cue_ball_m_median": float(np.median(cm)) if cm else None}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", help="the stroke bank (JSON; module docstring)")
    ap.add_argument("--replicas", type=int, default=4)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--table-workers", type=int, default=8)
    ap.add_argument("--no-table", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out")
    ap.add_argument("--cpu-side", nargs=2)
    a = ap.parse_args(argv)
    if a.cpu_side:
        return cpu_side(a.cpu_side[0], a.cpu_side[1], a.procs)
    if not a.bank:
        ap.error("--bank is required")
    rep = run(json.load(open(a.bank)), a.replicas, a.procs, a.table_workers, not a.no_table, a.device)
    s = json.dumps(rep, indent=1)
    if a.out:
        open(a.out, "w").write(s)
    print(json.dumps({"summary": rep["summary"], "failures": rep["failures"], "info": rep["info"]}, indent=1))
    return 1 if rep["failures"] else 0


def run(bank, replicas=4, procs=8, table_workers=8, table=True, device="cuda:0") -> dict:
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    t0 = time.time()
    cpu = run_cpu(bank, procs)
    t_cpu = time.time() - t0
    tw = run_twin(bank, cpu, replicas, device)
    tb = table_part(bank, cpu, tw, table_workers) if table else None
    rep = compare(bank, cpu, tw, tb)
    rep["info"] = {"cpu_s": round(t_cpu, 1), "twin": tw["info"], "strokes": len(bank), "replicas": replicas}
    return rep


if __name__ == "__main__":
    sys.exit(main() or 0)
