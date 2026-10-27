"""The feasibility gate of G1 badminton (B9, decided principle: an upper-bound player under the real limits returns at
least 90 % of the legal serves), body and venue as one unit: run per court scale.

  serves  SCALE OUT.json [SHARD N]   the legal-serve set: a G1 server (at its spot in its right service court, the toss
                                     released from rest 0.35 m above a contact at 0.95 m) plays a grid of serves into
                                     the receiver's diagonal service court (5 x 7 targets x launch families), each in
                                     full (plan.swing, the swing previewed; the shuttle meets the racket by contact.py);
                                     recorded: the shuttle's state just after the hit (the RECEIVER's frame), legal or not
  b9      SCALE SERVES.json OUT.jsonl [SHARD N]   the upper-bound receiver (true state at the serve's hit, REACT 0):
                                     candidates (strokes.py) tried in full on copies of its world until one returns the
                                     serve into the server's court clean (no fall, no self-collision warning)
Run from sports/badminton_g1 with the repository and sports/_kit (as `kit`) on PYTHONPATH.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE)]

import court as C  # noqa: E402
import plan as PL  # noqa: E402
import rally as RL  # noqa: E402
import robot as RB  # noqa: E402
import strokes as SK  # noqa: E402
import act as ACT  # noqa: E402
import world as W  # noqa: E402

SETTLE = 100
AFTER = 1.0
MAXTRIES = int(os.environ.get("MAXTRIES", "40"))
REACT = int(os.environ.get("REACT", "0"))               # control steps from the serve's hit to the decision
SCATTER = os.environ.get("SCATTER", "1") == "1"         # the act's execution scatter (as in a match)
FAMILIES = {"low": (25, 30, 35, 20, 40), "mid": (45, 40, 50, 55), "high": (60, 55, 65, 70)}


def grid(court):
    """Targets in the receiver's right service court (receiver's frame), x 5 y 7, per family."""
    xs = np.linspace(0.08, 0.95, 5) * court.X
    ys = -np.linspace(court.SHORT + 0.05 * court.Y, 0.98 * court.Y, 7)
    return [dict(fam=f, x=float(x), y=float(y)) for f in FAMILIES for y in ys for x in xs]


def settled(spec, xy, k=SETTLE):
    w = W.World(spec)
    w.place(0, float(xy[0]), float(xy[1]), W.FACE)
    for _ in range(k):
        w.step()
    return w


RIGHT = os.environ.get("RIGHT", "1") == "1"            # the server's court: right (its score even) or left


def serve_one(court, spec, body, pl):
    """The server's frame: it stands at its spot in its right (left) court; the target mirrored from the receiver's
    frame (the receiver's right (left) court: x >= 0 (x <= 0) there)."""
    w = settled(spec, court.spot(RIGHT))
    base = w.ground_xy()
    target = C.mirror(np.array([pl["x"] if RIGHT else -pl["x"], pl["y"]]))
    rec = dict(plan=pl, legal=False)
    o, _ = w.stance()
    for off, pc, ptoss, t_fall, n, vh, hs, th in SK.serve_options(base, target, FAMILIES[pl["fam"]], court=court):
        T = 0.9
        a = {"t": T, "pos": pc.tolist(), "normal": n.tolist(), "vel": vh.tolist(), "base": base.tolist()}
        got = ACT.lower(w.copy(), body, a, np.random.default_rng([pl["i"], len(rec.get("refused", []))])
                        if SCATTER else None)
        if got["status"] != "ok" or got["info"]["preview_miss"] > 2.0:
            rec.setdefault("refused", []).append(str(got.get("why") or f"miss {got['info']['preview_miss']:.1f}")[:60])
            continue
        info = {"contact_in": int(round(T / W.DT)), "err_pos": got["info"]["pos_err_m"],
                "err_normal_deg": got["info"]["normal_err_deg"], "err_vel": got["info"]["vel_err_mps"]}
        cmds = [{"type": "walk", "v": [0.0, 0.0, 0.0]}] + ACT.stroke_commands(got["stroke"], w.k)
        w2 = w.copy()
        sh = RL.Shuttle(court)
        k_eff = w2.k
        for c in cmds:
            w2.command(0, c)
        k_c = k_eff + info["contact_in"]
        k_toss = k_c - int(round(t_fall / W.DT))
        hit = None
        feet0 = w2.feet()
        moved = 0.0
        while w2.k < k_c + 30:
            if w2.k == k_toss:
                sh.launch(ptoss, (0.0, 0.0, 0.0), hitter=0)
            RL.step_all([w2], sh)
            f = w2.feet()
            moved = max(moved, float(np.max(np.hypot(*(f[:, :2] - feet0[:, :2]).T))))
            hit = next((e for e in sh.events if e["kind"] == "hit"), None)
            if hit:
                break
        if hit is None:
            rec.setdefault("refused", []).append("missed")
            continue
        p_r, v_r = C.mirror(np.array(hit["pos"])), C.mirror(np.array(hit["v_out"]))
        P, V, how = C.predict(hit["pos"], hit["v_out"], court)
        land = C.mirror(P[-1])
        legal = how == "floor" and hit["pos"][2] <= C.SERVE_MAX_Z and hit["v_out"][2] > 0 and \
            court.in_service(land[0], land[1], RIGHT) and moved <= 0.03
        rec.update(p=p_r.tolist(), v=v_r.tolist(), land=[float(land[0]), float(land[1])], how=how, legal=bool(legal),
                   head=round(hs, 2), racket_speed=round(hit["racket_speed"], 2), out_speed=round(hit["speed"], 2),
                   theta=th, off=list(off), m_eff=round(hit["m_eff"], 3), z_hit=round(hit["pos"][2], 3),
                   right=RIGHT, act={"t": T, "pos": [round(float(x - y), 4) for x, y in zip(pc, [*base, 0.0])],
                                     "normal": [round(float(x), 5) for x in n], "vel": [round(float(x), 4) for x in vh],
                                     "toss_rel": [0.0, 0.0, round(float(ptoss[2] - pc[2]), 3)],
                                     "toss_after_s": round(T - t_fall, 3)},
                   feet_moved=round(moved, 4), plan_err=[info.get(k) for k in ("err_pos", "err_normal_deg", "err_vel")],
                   apex=float(P[:, 2].max()), t_flight=len(P) * C.PHYS_DT)
        if legal:
            break
    return rec


def b9_one(court, spec, body, s):
    t0 = time.time()
    rec = {"plan": s["plan"], "legal": s.get("legal")}
    if not s.get("legal"):
        return rec
    w = settled(spec, court.spot(s.get("right", True)))
    sh0 = (np.array(s["p"]), np.array(s["v"]))
    if REACT:                                        # the receiver decides REACT steps after the serve's hit
        P, V = SK.flight(sh0[0], sh0[1], n_max=10 * REACT)
        sh0 = (P[-1], V[-1])
        for _ in range(REACT):
            w.step()
    cands, info = SK.candidates(w, court, body, sh0, maxtries=MAXTRIES)
    rec.update(info)
    tries, ok, clean = [], None, None
    for i, c in enumerate(cands):
        t = trial(w, court, body, c, sh0)
        t["i"] = i
        tries.append(t)
        if t.get("ok") and ok is None:
            ok = t
        if t.get("clean"):
            clean = t
            break
    rec.update(n_tries=len(tries), returned=ok is not None, returned_clean=clean is not None, success=clean or ok)
    if clean is None:
        whys = {}
        for t in tries:
            k = t.get("why", "?").split(":")[0] if not t.get("ok") else ("fell" if t.get("fell") else "selfcol")
            whys[k] = whys.get(k, 0) + 1
        rec.update(fail_whys=whys, tries_sample=tries[:6],
                   cause="walk/reach: no stance and pose in time" if not info["n_pairs"] else "strokes tried, none clean")
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def trial(w0, court, body, cand, sh0):
    j, q, qv, stance, off, err, (hs, aim, th, sp, n, vel) = cand
    rec = {"j": j, "z": round(float(q[2]), 2), "offset": list(off), "walk_err": round(err, 3), "head": round(hs, 2),
           "aim": list(aim), "theta": th, "shot_speed": round(sp, 1)}
    a = {"t": j * W.DT, "pos": q.tolist(), "normal": n.tolist(), "vel": vel.tolist(), "base": stance.tolist()}
    got = ACT.lower(w0.copy(), body, a, np.random.default_rng([int(rec["j"]), len(rec["aim"])]) if SCATTER else None)
    if got["status"] != "ok":
        rec.update(ok=False, clean=False, why="refused: " + str(got["why"]))
        return rec
    rec["preview"] = {k: got["info"][k] for k in ("pos_err_m", "normal_err_deg", "vel_err_mps")}
    w = w0.copy()
    k0 = w.k
    for c in ACT.stroke_commands(got["stroke"], k0):
        w.command(0, c)
    sh = RL.Shuttle(court)
    sh.launch(sh0[0], sh0[1], hitter=0)
    w.rig.selfcol.reset()
    hit = None
    while w.k < k0 + j + 25 and sh.live:
        RL.step_all([w], sh)
        hit = next((e for e in sh.events if e["kind"] == "hit"), None)
        if hit:
            break
    if hit is None:
        rec.update(ok=False, clean=False, why="miss", miss_racket_err=round(float(np.linalg.norm(w.racket()[0] - q)), 3))
    else:
        P, V, how = C.predict(hit["pos"], hit["v_out"], court)
        L = P[-1]
        good = how == "floor" and court.in_court(L[0], L[1], +1)
        rec.update(ok=bool(good), why="in" if good else ("net" if how == "net" else ("own_side" if L[1] < 0 else "out")),
                   out_speed=round(hit["speed"], 2), racket_speed=round(hit["racket_speed"], 2),
                   offcentre=round(hit["offcentre"], 3), m_eff=round(hit["m_eff"], 3),
                   land=[round(float(L[0]), 2), round(float(L[1]), 2)])
    fell = False
    while w.k < k0 + j + int(AFTER / W.DT):
        w.step()
        fell = fell or w.fallen(0)
    sc = w.rig.self_collisions()
    rec.update(fell=fell, sc_warn=sc["warnings"], sc_peak_n=round(sc["peak_force_10ms_n"], 1))
    rec["clean"] = bool(rec["ok"] and not fell and sc["warnings"] == 0)
    return rec


def main():
    mode, scale = sys.argv[1], float(sys.argv[2])
    court = C.Court(scale, float(os.environ["NET"]) if os.environ.get("NET") else None)
    spec = RB.spec()
    body = PL.Body(spec)
    if mode == "serves":
        out = Path(sys.argv[3])
        shard, nsh = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
        with out.open("a") as fh:
            for i, pl in enumerate(grid(court)):
                if i % nsh != shard:
                    continue
                rec = serve_one(court, spec, body, dict(pl, i=i))
                rec["scale"] = scale
                fh.write(json.dumps(rec, default=float) + "\n")
                fh.flush()
        return
    serves = [json.loads(x) for x in Path(sys.argv[3]).read_text().splitlines() if x.strip()]
    out = Path(sys.argv[4])
    shard, nsh = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)
    done = {json.loads(x)["plan"]["i"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    with out.open("a") as fh:
        for k, s in enumerate(sorted(serves, key=lambda r: r["plan"]["i"])):
            if k % nsh != shard or s["plan"]["i"] in done:
                continue
            rec = b9_one(court, spec, body, s)
            rec["scale"] = scale
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
