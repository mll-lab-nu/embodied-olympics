"""Can the head cameras see the shuttle? From recorded in-process matches (screen/qualify.py QUAL_RECORD), for every
incoming shuttle (from the other side's hit to our hit or the landing): the share of 20 ms frames in which the cork is
where the seat's detector finds it in at least one head camera (opponent.visible), where it is when out of view (above
the top edge, below the bottom, to a side, behind the camera), and the flight estimate's error at the first plan (the
camera model's rays up to the plan step minus the camera latency, opponent.fit, against the true shuttle 22 steps
later), split by shot type (serve; clear: apex >= 2.3 m; drop: lands within 0.45 of the half from the net; else
drive) and by in-view share (>= 0.8 or less). The camera's mount comes from robot.py (BMG1_HEAD_PITCH, BMG1_FOVY).

    python diag/eyediag.py MATCH.json [...]          (FRAMES.npz next to each)
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import court as C  # noqa: E402
import opponent as OPP  # noqa: E402
import perceive as PC  # noqa: E402
import robot as RB  # noqa: E402
import scene as SC  # noqa: E402

LAT, LEAD = int(os.environ.get("BMG1_CAM_LAT", OPP.CAMERA_LAT)), OPP.SKILL_L


def where(cam, p):
    pos, fwd, up = (np.asarray(cam[k], float) for k in ("pos", "forward", "up"))
    right = np.cross(fwd, up)
    d = np.asarray(p, float) - pos
    z = float(d @ fwd)
    if z <= 0.05:
        return "behind"
    u = OPP.TILE[0] / 2 + OPP.F_PIX * float(d @ right) / z
    v = OPP.TILE[1] / 2 - OPP.F_PIX * float(d @ up) / z
    if OPP.visible((u, v, z)):
        return "in"
    if v < 0:
        return "above"
    if v > OPP.TILE[1]:
        return "below"
    return "side"


def flights(path):
    r = json.load(open(path))
    fr = np.load(path[:-5] + ".npz")
    ks, qpos, sh = fr["k"], fr["qpos"], fr["sh"]
    nq = qpos.shape[1] // 2
    court = C.Court(r.get("scale", 0.4))
    shots = r["shots"]
    out = []
    for i, s in enumerate(shots):
        d = 1 - s["side"]
        k0 = int(s["k"])
        nxt = shots[i + 1] if i + 1 < len(shots) and shots[i + 1]["point"] == s["point"] else None
        k1 = int(nxt["k"]) if nxt else next((int(p["step"]) for p in r["points"] if p["point"] == s["point"]), k0)
        idx = [j for j in range(len(ks)) if k0 < ks[j] <= k1 and sh[j, 3] > 0.5]
        if len(idx) < 3:
            continue
        cls = collections.Counter()
        obs = []
        eyes = OPP.Eyes(int(k0), d)
        ptrue = {}
        for j in idx:
            own = qpos[j, d * nq:(d + 1) * nq].astype(float)
            cams = SC.camera_poses(own, court)
            p = np.asarray(sh[j, :3], float)
            p_own = p if d == 0 else C.mirror(p)
            ptrue[int(ks[j])] = p_own
            w = [where(c, p_own) for c in cams]
            cls["in" if "in" in w else w[0]] += 1
            for o, dd in eyes.rays({"k": int(ks[j]), "cams": cams, "p": p_own.tolist(), "other": [0, 0]}):
                obs.append((int(ks[j]), o.tolist(), dd.tolist()))
        n = sum(cls.values())
        apex = float(sh[idx, 2].max())
        landing = sh[idx[-1], :2]
        land_own = landing if d == 0 else C.mirror(landing)
        kind = "serve" if s.get("serve") else "clear" if apex >= 2.3 else \
            "drop" if abs(float(land_own[1])) <= 0.45 * court.Y else "drive"
        plans = [x["k"] for x in r["logs"][d] if x["kind"] == "return" and k0 < x["k"] <= k1
                 and (x.get("info") or {}).get("why") != "no fit"]
        err = None
        if plans:
            kd = plans[0]
            use = [o for o in obs if o[0] <= kd - LAT]
            kt = kd + LEAD
            if use and kt in ptrue:
                est = OPP.fit(use, kt)
                err = None if est is None else float(np.linalg.norm(est[0] - ptrue[kt]))
        out.append({"kind": kind, "in_share": cls["in"] / n, **{f"out_{k}": cls[k] / n for k in
                                                                ("above", "below", "side", "behind")},
                    "err_at_plan_m": err})
    return out


def main():
    rows = []
    for f in sys.argv[1:]:
        rows += flights(f)
    res = {"head_pitch_rad": RB.HEAD_PITCH, "fovy_deg": RB.CAM_FOVY, "flights": len(rows)}
    for kind in ("serve", "clear", "drive", "drop", "all"):
        rs = [x for x in rows if kind == "all" or x["kind"] == kind]
        if not rs:
            continue
        errs_in = [x["err_at_plan_m"] for x in rs if x["err_at_plan_m"] is not None and x["in_share"] >= 0.8]
        errs_out = [x["err_at_plan_m"] for x in rs if x["err_at_plan_m"] is not None and x["in_share"] < 0.8]
        res[kind] = {"n": len(rs), "in_view_share_mean": round(float(np.mean([x["in_share"] for x in rs])), 3),
                     **{f"out_{k}_mean": round(float(np.mean([x[f"out_{k}"] for x in rs])), 3)
                        for k in ("above", "below", "side", "behind")},
                     "never_seen": sum(1 for x in rs if x["in_share"] == 0),
                     "err_at_plan_median_m_in_view": round(float(np.median(errs_in)), 3) if errs_in else None,
                     "err_at_plan_median_m_partly_out": round(float(np.median(errs_out)), 3) if errs_out else None,
                     "n_err": [len(errs_in), len(errs_out)]}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
