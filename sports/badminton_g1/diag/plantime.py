"""The skill layer's planning time per act (act.lower), on the gate's receiver candidates: p50 / p90 / p99 / max."""
import json, sys, time
import numpy as np
sys.path.insert(0, "diag")
import gate, court as C, plan as PL, strokes as SK, act as ACT, match as M
serves = [json.loads(l) for l in open(sys.argv[1]) if json.loads(l).get("legal")][: int(sys.argv[2])]
spec = M.robot_spec(); body = PL.Body(spec)
ts = []
for s in serves:
    w = gate.settled(spec, C.COURT.spot(s.get("right", True)))
    cands, info = SK.candidates(w, C.COURT, body, (np.array(s["p"]), np.array(s["v"])), maxtries=4)
    for c in cands[:4]:
        j, q, qv, stance, off, err, (hs, aim, th, sp, n, vel) = c
        a = {"t": j * 0.01, "pos": q.tolist(), "normal": n.tolist(), "vel": vel.tolist(), "base": stance.tolist()}
        t0 = time.process_time()
        ACT.lower(w.copy(), body, a, np.random.default_rng(0))
        ts.append(time.process_time() - t0)
ts = np.array(ts)
print("n", len(ts), "p50 %.2f p90 %.2f p99 %.2f max %.2f" % tuple(np.percentile(ts, [50, 90, 99, 100])))
