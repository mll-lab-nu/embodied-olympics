"""The first fit's error by the number of camera frames it waits for: for every incoming shuttle of recorded in-process
matches (screen/qualify.py QUAL_RECORD), the camera model's rays (opponent.Eyes, the seat's cameras) of the first n
frames that saw the cork, the fit (opponent.fit) at the effect step (the n-th frame's step + LAT + LEAD), against the
true shuttle there; and the decision's delay after the hit. n = 2 .. 6. Fits: "base" (perceive.Tracker's own
thresholds), "relax" (the frame count and span thresholds lowered to n frames), "prior W" (relaxed, plus a soft launch
point at the hit's step: the hitter's pelvis xy as the camera model gives it, 1.1 m up, weight W).

    python diag/fiterr.py LAT MATCH.json [...]          (FRAMES.npz next to each)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import court as C  # noqa: E402
import opponent as OPP  # noqa: E402
import scene as SC  # noqa: E402
import world as W  # noqa: E402

LEAD = OPP.SKILL_L
NS = (2, 3, 4, 5, 6)
CONFIGS = [("base", {}), ("relax", {}), ("prior0.05", {"w": 0.05}), ("prior0.1", {"w": 0.1}),
           ("prior0.2", {"w": 0.2}), ("prior0.5", {"w": 0.5})]


def flights(path, lat):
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
        eyes = OPP.Eyes(int(k0), d)
        ptrue, obs = {}, []
        for j in idx:
            own = qpos[j, d * nq:(d + 1) * nq].astype(float)
            cams = SC.camera_poses(own, court)
            p = np.asarray(sh[j, :3], float)
            p_own = p if d == 0 else C.mirror(p)
            ptrue[int(ks[j])] = p_own
            for o, dd in eyes.rays({"k": int(ks[j]), "cams": cams, "p": p_own.tolist(), "other": [0, 0]}):
                obs.append((int(ks[j]), o.tolist(), dd.tolist()))
        frames = sorted({o[0] for o in obs})
        a = 1 - d
        j0 = int(np.searchsorted(ks, k0))
        hit_xy = qpos[min(j0, len(ks) - 1), a * nq:a * nq + 2].astype(float)
        launch = C.mirror(np.r_[hit_xy + np.random.default_rng(k0).normal(0, OPP.EYE_OTHER, 2), 1.1])
        row = {"serve": bool(s.get("serve")), "t_flight": (k1 - k0) * W.DT}
        for n in NS:
            if len(frames) < n:
                row[n] = None
                continue
            kn = frames[n - 1]
            kd = kn + lat                                   # the n-th frame delivered: the decision
            ke = kd + LEAD                                  # its effect step
            use = [o for o in obs if o[0] <= kn]
            truth = ptrue.get(ke) if ke in ptrue else ptrue.get(ke + 1)
            res = {"delay_s": round((kd - k0) * W.DT, 3)}
            for name, kw in CONFIGS:
                kw = dict(kw)
                if name != "base":
                    kw.update(min_frames=min(n, 4), min_span=round(0.02 * (n - 1) - 1e-6, 6))
                if "w" in kw:
                    kw["prior"] = (k0, launch, kw.pop("w"))
                est = OPP.fit(use, ke, **kw)
                res[name] = None if est is None or truth is None else float(np.linalg.norm(est[0] - truth))
            row[n] = res
        out.append(row)
    return out


def main():
    lat = int(sys.argv[1])
    rows = []
    for f in sys.argv[2:]:
        rows += flights(f, lat)
    res = {"lat": lat, "flights": len(rows)}
    for n in NS:
        xs = [r[n] for r in rows if r.get(n)]
        res[n] = {"n": len(xs), "delay_s_p50": round(float(np.median([x["delay_s"] for x in xs])), 3) if xs else None}
        for name, _ in CONFIGS:
            errs = [x[name] for x in xs if x.get(name) is not None]
            res[n][name] = {"fit_ok": round(len(errs) / max(1, len(xs)), 3),
                            "err_p50": round(float(np.median(errs)), 3) if errs else None,
                            "err_p90": round(float(np.percentile(errs, 90)), 3) if errs else None,
                            "ok_and_lt_0p15": round(sum(e < 0.15 for e in errs) / max(1, len(xs)), 3)}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
