"""G1ENG: an in-process badminton_g1 match (the Engineer track, joint layer) of the x1 Engineer reference (engref.py)
at x1 timing, emulated without a wall clock (BMX1's x1drill.py for the Franka sport, here for the G1):

  * the every-step camera: the frame of step k (both head cameras, one row of 2 tiles, the match's own Views and
    camera_lod) is delivered at k + L (--latency); the reference sees one frame per 2 control steps (its HTTP loop
    observes every 2 steps);
  * perception: a frame's plan is usable from step k + ceil(compute / 10 ms) (compute = its measured perception + fit);
  * a decision is made on the state of its step; its command takes effect at k + 1 + floor(compute / 10 ms).

    python3 diag/engdrill.py --mode machine --preset high --balls 40 --seed 1 --out m.json
    python3 diag/engdrill.py --mode duel --seed 1 --out d.json            (reference vs reference, a game to 11)
Machine drills also classify every feed: lands in, the contact (the flight through 1.10 m on our half), the time
from the launch to the contact, the pelvis move it needs from where the robot stood at the launch, and "returnable"
by the walker's measured capability (--v-side, --v-fwd, --t-start, --t-react): t_contact >= t_react + t_start +
max(|dx| / v_side, |dy| / v_fwd).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SPORT, "practice_player"))   # the Engineer reference (G1FIX 11-02)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

_V = {}


def _init_worker():
    for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("MUJOCO_GL", "egl")


def _render(job):
    import plugin as P
    if "v" not in _V:
        _V["v"] = P.Views(procs=1)
    t0 = time.perf_counter()
    png = _V["v"].draw(job)
    return png, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="machine", choices=["machine", "duel"])
    ap.add_argument("--preset", default="high")
    ap.add_argument("--balls", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--latency", type=int, default=2)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=60000)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--v-side", type=float, default=0.7)        # the walker's measured go-to times (walkcheck,
    ap.add_argument("--v-fwd", type=float, default=0.9)         # f2: 1 m sideways 1.66 s, 1.5 m 2.28 s, 2 m 2.98 s;
    ap.add_argument("--t-start", type=float, default=0.2)       # 1 m forward 1.30 s, back 1.58 s)
    ap.add_argument("--t-react", type=float, default=0.25)
    ap.add_argument("--truth", action="store_true", help="machine: plan from the launch's true flight (diagnostic)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", default=None, help="NPZ of every 2nd step's snapshot (diag/render_g1eng.py)")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    import numpy as np
    from core.episode import load_plugin
    from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused
    sport = load_plugin(os.path.join(SPORT, "plugin.py"))
    import engref as E
    import rally as RL
    if a.mode == "machine":
        cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=a.seed, first="A", slowdown=1,
                          action_level="low", params={"practice": {"opponent": "none"},
                                                      "machine": {"preset": a.preset, "balls": a.balls}})
    else:
        cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=a.seed, first=a.first,
                          slowdown=1, action_level="low")
    m = sport.build(cfg)
    m.camera_model = "stream"
    seats = tuple(m.cfg.seats)
    layer = sport.action_layer("low")
    players = {}
    for s in seats:
        spec = sport.spec(m.cfg, s, m)
        players[s] = E.EngReference(spec, s, a.seed, walker_path=a.policy)
    pool = ProcessPoolExecutor(a.procs, initializer=_init_worker)
    frames = {s: {} for s in seats}             # step -> (future, meta)
    pend_plans = {s: [] for s in seats}         # (usable step, plan)
    pending = []                                # (effect step, seat, body)
    rec = {"refused": {s: 0 for s in seats}, "refused_why": [], "applied": {s: 0 for s in seats},
           "render_s": [], "world_s": [], "late_frames": 0, "robot_at": {s: {} for s in seats}}
    t_wall = time.time()
    while m.k < a.max_steps:
        k = m.k
        ph = m.phase()
        if ph.state == FINISHED:
            break
        if ph.state == UNIT_OVER:
            m.resume()
            frames = {s: {} for s in seats}
            pend_plans = {s: [] for s in seats}
            pending = []
            continue
        for ek, s, body in [x for x in pending if x[0] <= k]:
            try:
                cmd = layer.parse(s, body, m, None)
                res = m.apply(s, cmd)
            except Refused as e:
                res = {"rejected": str(e)}
            if isinstance(res, dict) and "rejected" in res:
                rec["refused"][s] += 1
                rec["refused_why"].append([k, s, body.get("type"), str(res["rejected"])[:160]])
            else:
                rec["applied"][s] += 1
        pending = [x for x in pending if x[0] > k]
        for s in seats:
            st = {**m.observe(s), "step": k, "world": "running"}
            rec["robot_at"][s][k] = (st["robot"]["x"], st["robot"]["y"])
            pl = players[s]
            # frames: drawn at k when the reference will look at them (k + L even), delivered at k + L
            if (k + a.latency) % 2 == 0 and st.get("ball_state") == "coming to you":
                job, meta = m.camera_job(s)
                frames[s][k] = (pool.submit(_render, job), meta)
            kf = k - a.latency
            if k % 2 == 0 and kf in frames[s]:
                fut, meta = frames[s].pop(kf)
                png, rs = fut.result()
                rec["render_s"].append(rs)
                ob = {"image_png_b64": base64.b64encode(png).decode(), "view_steps": [kf],
                      "view_cameras": meta["view_cameras"][-1:]}
                t0 = time.perf_counter()
                sk = pl.shot_key(st)
                plan = None
                if sk is not None and a.truth and m.machine is not None and m.machine.launches:
                    ln = m.machine.launches[-1]
                    if pl.eye.key != sk[0]:
                        pl.eye.key, pl.eye.choice = sk[0], None
                    plan = pl.eye.plan((ln["k"] * 0.01, np.array(RL.to_side(1, ln["p0"]), float),
                                        np.array(RL.to_side(1, ln["v0"]), float), 0.0), k,
                                        (st["robot"]["x"], st["robot"]["y"]), pl.side_fixed)
                elif sk is not None:
                    plan = pl.eye.frame(kf, ob["image_png_b64"], ob["view_cameras"][-1], sk[0], sk[1], k,
                                        (st["robot"]["x"], st["robot"]["y"]), pl.side_fixed)
                dt = time.perf_counter() - t0
                if plan is not None:
                    pend_plans[s].append((k + max(1, math.ceil(dt / 0.01)), plan))
            ready = [p for u, p in pend_plans[s] if u <= k]
            pend_plans[s] = [(u, p) for u, p in pend_plans[s] if u > k]
            for p in ready:
                pl.take_plan(p)
            for old in [x for x in frames[s] if x < kf]:
                frames[s].pop(old)
            if any(x[1] == s for x in pending):
                continue
            t0 = time.perf_counter()
            body = pl.decide(st)
            d = time.perf_counter() - t0
            if body is not None:
                pending.append((k + 1 + int(d // 0.01), s, body))
        for s in seats:                          # diagnostics at the planned contact step of each stroke
            sw = players[s].swing
            if sw and sw.get("k_c") - players[s].shift(sw.get("scale", 1.0)) == k and \
                    not sw.get("_logged"):                                                      # the contact step
                sw["_logged"] = True
                si = m.side_of[s]
                w = m.g.worlds[si]
                c, n, v = w.racket()
                sh = np.asarray(RL.to_side(si, m.g.sh.p), float)
                rs = w.robot_state(0)
                pl = players[s].plan or {}
                rec.setdefault("contacts", []).append({
                    "k": k, "seat": s, "racket": np.round(c, 3).tolist(), "shuttle": np.round(sh, 3).tolist(),
                    "err": np.round(sh - c, 3).tolist(), "pelvis": [round(rs["x"], 3), round(rs["y"], 3)],
                    "target": None if players[s].target is None else np.round(players[s].target, 3).tolist(),
                    "plan_contact": pl.get("contact"), "plan_k_c": pl.get("k_c"), "k_fit": pl.get("k_fit"),
                    "scale": sw.get("scale"), "base": sw.get("base"),
                    "row": sw.get("row"), "plan_rel": pl.get("rel"), "ret_land": pl.get("ret_land"),
                    "head_rel": np.round(c[:2] - np.array([rs["x"], rs["y"]]), 3).tolist() + [round(float(c[2]), 3)],
                    "retimes": players[s].stats["retimes"], "sw_rt": sw.get("n_rt", 0), "sw_k_rt": sw.get("k_rt"),
                    "dev": sw.get("dev"), "reach": sw.get("reach"),
                    "u_now": round(float(sw["idx"][min(max(k - sw["k0"], 0), len(sw["idx"]) - 1)]), 2),
                    "u_c": round(float(E.base_index(sw["scale"], sw["row"], sw.get("base", "fh"))), 2),
                    "pelvis_z": round(float(rs.get("z", 0.0)), 3), "pitch": round(float(rs["pitch"]), 3),
                    "roll": round(float(rs["roll"]), 3), "v_xy": [round(float(rs["vx"]), 3), round(float(rs["vy"]), 3)], "waist": [round(float(x), 3) for x in rs["joints"][12:15]],
                    "yaw": round(float(rs["yaw"]), 3),
                    "rarm": [round(float(x), 3) for x in rs["joints"][22:29]],
                    "rarm_target": [round(float(x), 3) for x in w.joint_view()["targets"][22:29]]})
        n_shots = len(m.g.shots)
        if a.record and k % 2 == 0:
            sv = m.g.snapshot_view()
            R = rec.setdefault("rec", {"k": [], "qpos": [], "sh": [], "point": []})
            R["k"].append(k); R["qpos"].append(np.concatenate(sv["qpos"]).astype(np.float32))
            R["sh"].append(list(sv["sh"]) + [float(sv["live"])]); R["point"].append(int(m.g.leg.get("point", -1)))
        t0 = time.perf_counter()
        m.step()
        rec["world_s"].append(time.perf_counter() - t0)
        for sh in m.g.shots[n_shots:]:                # every shot: its flight as the receiver sees it, where it stood
            rs_ = 1 - sh["side"]
            at = rec["robot_at"].get(m.names[rs_], {}).get(k)
            rec.setdefault("shot_log", []).append({
                "point": sh["point"], "k": int(sh["k"]), "side": sh["side"], "serve": bool(sh.get("serve")),
                "p": np.round(np.asarray(RL.to_side(rs_, m.g.sh.p), float), 4).tolist(),
                "v": np.round(np.asarray(RL.to_side(rs_, m.g.sh.v), float), 4).tolist(),
                "receiver_at": None if at is None else [round(at[0], 3), round(at[1], 3)]})
        for sh in m.g.shots[n_shots:]:                # diagnostics: what the hit did against the plan's model
            s = m.names[sh["side"]]
            if s not in players or sh.get("serve"):
                continue
            w = m.g.worlds[sh["side"]]
            c, n, v = w.racket()
            pl = players[s].plan or {}
            sw = players[s].swing or {}
            opt = next((o for o in players[s].eye.table.options if o["scale"] == sw.get("scale") and o["row"] == sw.get("row")
                        and o.get("base", "fh") == sw.get("base", "fh")), {})
            rec.setdefault("hits", []).append({
                "k": int(m.k), "seat": s, "v_out": np.round(np.asarray(RL.to_side(sh["side"], m.g.sh.v), float), 3).tolist(),
                "racket_n": np.round(n, 3).tolist(), "racket_v": np.round(v, 3).tolist(),
                "plan_n": opt.get("normal"), "plan_v": opt.get("vel"), "plan_ret": sw.get("ret_land"),
                "sw_scale": sw.get("scale"), "sw_row": sw.get("row"), "sw_base": sw.get("base"),
                "k_c": (players[s].swing or {}).get("k_c"), "hit_k": sh.get("k"), "hit_pos": sh.get("pos"),
                "plan_contact": pl.get("contact"), "offcentre": sh.get("offcentre"), "racket_speed": sh.get("racket_speed"), "yaw": round(float(w.robot_state(0)["yaw"]), 3)})
        if m.k % 2000 == 0:
            print(f"k {m.k} scores {m.scores()} wall {time.time() - t_wall:.0f}s", flush=True)
    pool.shutdown(wait=False, cancel_futures=True)
    g = m.g
    pts = g.points
    hows = {}
    for p in pts:
        h = p["how"]
        key = (h.split(":")[0] + ":" + h.split(":")[1]) if h.startswith(("serve_fault", "receive_fault")) else (
            "net" if "net" in h else "out" if "landed out" in h else "own side" if "own side" in h else
            "not returned (landed in court)" if "landed in" in h else "not played in time" if "in time" in h else
            "let" if h.startswith("let") else h[:40])
        hows[key] = hows.get(key, 0) + 1
    shots_by_point = {}
    for sh in g.shots:
        shots_by_point.setdefault(sh["point"], []).append(sh)
    out = {"args": vars(a), "k": m.k, "scores": m.scores(), "done": bool(g.done), "wall_s": round(time.time() - t_wall, 1),
           "points": len(pts), "hits": int(g.hits), "point_endings": hows,
           "rally_hits": {"mean": round(float(np.mean([len(shots_by_point.get(p["point"], [])) for p in pts])), 2)
                          if pts else None,
                          "max": max([len(shots_by_point.get(p["point"], [])) for p in pts] or [0])},
           "falls": {m.names[s]: g.falls[s] for s in (0, 1)}, "getups": list(g.getups),
           "refused": rec["refused"], "refused_why": rec["refused_why"][:30], "applied": rec["applied"],
           "render_s": E._pct(rec["render_s"]), "world_s": E._pct(rec["world_s"]),
           "players": {s: players[s].summary() for s in seats},
           "contacts": rec.get("contacts", []), "hit_diag": rec.get("hits", []), "shot_log": rec.get("shot_log", []),
           "choices": {s: players[s].choices for s in seats},
           "sides": {s: players[s].eye.side_log for s in seats},
           "plan_trace": {s: players[s].plan_trace for s in seats},
           "shots": list(g.shots),
           "points_list": [{k_: p.get(k_) for k_ in ("point", "winner", "server", "how", "step")} for p in pts]}
    if a.mode == "machine":
        feeds = []
        mach = m.machine
        for ln in mach.launches:
            p0 = np.array(RL.to_side(1, ln["p0"]), float)
            v0 = np.array(RL.to_side(1, ln["v0"]), float)
            fl = E.predict(p0, v0, t_max=5.0)
            land = fl[-1][1]
            inside = abs(land[0]) <= m.court.X and -m.court.Y <= land[1] <= 0.0
            con = next(((t, q) for t, q, qv in fl if q[1] < -0.3 and qv[2] < 0 and q[2] <= E.ZC), None)
            at = rec["robot_at"]["A"].get(ln["k"])
            row = {"point": ln["point"], "k": ln["k"], "in": bool(inside), "land": land[:2].round(3).tolist(),
                   "p0": p0.round(4).tolist(), "v0": v0.round(4).tolist()}
            if con is not None and at is not None:
                rels = [E.HIT_REL[:2]] + ([np.array([-0.49, 0.01])] if len(E.BASES) > 1 else [])   # + the backhand
                                                 # (round 4: bh6 / bh7's head beside the pelvis)
                best = None
                for rel in rels:
                    tgt = con[1][:2] - rel
                    dx_, dy_ = float(tgt[0] - at[0]), float(tgt[1] - at[1])
                    nd = a.t_react + a.t_start + max(abs(dx_) / a.v_side, abs(dy_) / a.v_fwd)
                    if best is None or nd < best[0]:
                        best = (nd, dx_, dy_)
                need, dx, dy = best
                row.update(t_contact=round(float(con[0]), 3), move=[round(dx, 3), round(dy, 3)],
                           move_m=round(math.hypot(dx, dy), 3), need_s=round(need, 3),
                           returnable=bool(inside and con[0] >= need))
            else:
                row["returnable"] = False
            pt = next((p for p in pts if p["point"] == ln["point"]), None)
            row["returned"] = bool(pt is not None and pt["winner"] == 0)
            row["hit"] = any(sh["side"] == 0 for sh in shots_by_point.get(ln["point"], []))
            row["how"] = None if pt is None else pt["how"][:120]
            feeds.append(row)
        R = [f for f in feeds if f["returnable"]]
        bins = {}
        for lo, hi in ((0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 9.0)):
            b = [f for f in R if lo <= f.get("move_m", -1) < hi]
            bins[f"{lo}-{hi} m"] = {"returnable": len(b), "returned": sum(f["returned"] for f in b),
                                    "hit": sum(f["hit"] for f in b)}
        out["machine"] = {"preset": a.preset, "feeds": len(feeds), "in": sum(f["in"] for f in feeds),
                          "returnable": len(R), "returned_of_returnable": sum(f["returned"] for f in R),
                          "hit_of_returnable": sum(f["hit"] for f in R),
                          "returned_all": sum(f["returned"] for f in feeds), "by_move": bins}
        out["feeds"] = feeds
    if a.record and rec.get("rec"):
        R = rec["rec"]
        np.savez_compressed(a.record, k=np.array(R["k"]), qpos=np.stack(R["qpos"]), sh=np.array(R["sh"], np.float32),
                            point=np.array(R["point"]))
    json.dump(out, open(a.out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k_: out.get(k_) for k_ in ("scores", "points", "hits", "rally_hits", "point_endings", "falls",
                                                    "refused", "machine")}), flush=True)


if __name__ == "__main__":
    main()
