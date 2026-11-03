"""act.lower on the gate's receiver candidates, as plantime.py, with a digest of every result (the stroke's commands,
status, why, preview notes) and its CPU time: an optimisation of the stroke planner must leave the digests unchanged
(or say why not).    python diag/lowerhash.py SERVES.jsonl N OUT.json"""
import hashlib
import json
import sys
import time

import numpy as np

sys.path.insert(0, "diag")
import gate, court as C, plan as PL, strokes as SK, act as ACT, match as M  # noqa: E402,E401


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=lambda o: np.asarray(o).tolist()).encode()).hexdigest()[:16]


def main():
    serves = [json.loads(l) for l in open(sys.argv[1]) if json.loads(l).get("legal")][: int(sys.argv[2])]
    import world as W  # noqa: E402
    global _N, _orig
    _N = {"previews": 0, "steps": 0}
    _orig = W.World.preview


    def _counting(self, i, cmd, steps, lead=0, after=0, **kw):
        _N["previews"] += 1
        _N["steps"] += lead + steps + after
        return _orig(self, i, cmd, steps, lead, after, **kw)


    W.World.preview = _counting
    spec = M.robot_spec()
    body = PL.Body(spec)
    import os  # noqa: E402
    if int(os.environ.get("BMG1_PLAN_PROCS", "0")) > 0:
        PL.start_pool(int(os.environ["BMG1_PLAN_PROCS"]))
    rows = []
    for s in serves:
        w = gate.settled(spec, C.COURT.spot(s.get("right", True)))
        cands, info = SK.candidates(w, C.COURT, body, (np.array(s["p"]), np.array(s["v"])), maxtries=4)
        for c in cands[:4]:
            j, q, qv, stance, off, err, (hs, aim, th, sp, n, vel) = c
            a = {"t": j * 0.01, "pos": q.tolist(), "normal": n.tolist(), "vel": vel.tolist(), "base": stance.tolist()}
            if os.environ.get("BMG1_NOBASE") == "1":
                a.pop("base")
            _N["previews"] = _N["steps"] = 0
            for kk in PL.PHASES:
                PL.PHASES[kk] = 0
            _w0 = time.perf_counter()
            t0 = time.process_time()
            got = ACT.lower(w.copy(), body, a, np.random.default_rng(0))
            dt = time.process_time() - t0
            wall = time.perf_counter() - _w0
            inf = got.get("info") or {}
            rows.append({"s": round(dt, 3), "digest": digest(got), "status": got.get("status"), **_N,
                         "wall": round(wall, 3), **{"ph_" + kk: round(v, 3) for kk, v in PL.PHASES.items()},
                         **{k: inf.get(k) for k in ("preview_miss", "pos_err_m", "normal_err_deg", "vel_err_mps")}})
    ts = np.array([r["s"] for r in rows])
    json.dump(rows, open(sys.argv[3], "w"))
    ok = [r for r in rows if r["status"] == "ok" and r.get("preview_miss") is not None]
    print("quality (ok strokes): miss p50/p90 %.3f/%.3f pos_err p50/p90 %.4f/%.4f m" % (
        *np.percentile([r["preview_miss"] for r in ok], [50, 90]), *np.percentile([r["pos_err_m"] for r in ok], [50, 90])))
    wl = np.array([r["wall"] for r in rows])
    print("wall p50 %.2f p90 %.2f p99 %.2f max %.2f" % tuple(np.percentile(wl, [50, 90, 99, 100])))
    print("n", len(ts), "p50 %.2f p90 %.2f p99 %.2f max %.2f" % tuple(np.percentile(ts, [50, 90, 99, 100])),
          "ok", sum(r["status"] == "ok" for r in rows), "previews p50/p90/max",
          np.percentile([r["previews"] for r in rows], [50, 90, 100]).tolist())


if __name__ == "__main__":
    main()
