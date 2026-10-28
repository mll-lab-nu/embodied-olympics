"""Why defences fail: every lost defence (a serve or a shot that landed in unreturned) of recorded in-process matches
(screen/qualify.py with QUAL_RECORD), split by what the defender's brain and robot did between the attacker's hit and
the landing:

  a1  no estimate: no plan was ever made (the camera saw too little, or every fit failed)
  a2  no stroke: it estimated the flight but found no contact its walk and arm reach in time (it does not move)
  b   too slow: it sent a stroke and walked, but at the landing its pelvis was still out of reach of the shuttle
  c   reached, missed: it sent a stroke and stood within reach at the landing, but the racket did not meet the shuttle

Also the delays from the attacker's hit: to the first plan (the fit), to the first stroke's effect (+ D + L), to the
first step towards it (the pelvis 5 cm closer to the landing point). Reach without a step: 0.75 m right, 0.3 m left,
0.6 m forward, 0.3 m back (the platform's stances), the landing standing for the contact.

    python diag/defence.py LEAD_STEPS MATCH.json [...]
"""
import collections
import json
import re
import sys

import numpy as np

REACH_R, REACH_L, REACH_F, REACH_B = 0.75, 0.3, 0.6, 0.3


def reach_ok(dx, dy):
    ex = max(0.0, dx - REACH_R) if dx >= 0 else max(0.0, -dx - REACH_L)
    ey = max(0.0, -dy - REACH_B) if dy < 0 else max(0.0, dy - REACH_F)
    return ex == 0.0 and ey == 0.0


def analyse(path, lead):
    r = json.load(open(path))
    fr = np.load(path[:-5] + ".npz")
    ks, qpos = fr["k"], fr["qpos"]
    nq = qpos.shape[1] // 2
    out = []
    for p in r["points"]:
        if p.get("kind") not in ("ace", "winner") or p["winner"] is None:
            continue
        d = 1 - p["winner"]
        m = re.search(r"x=(-?[\d.]+), y=(-?[\d.]+) in side (\d)'s frame", p["how"])
        if not m or int(m.group(3)) != d:
            continue
        lx, ly = float(m.group(1)), float(m.group(2))
        shots = [s for s in r["shots"] if s["point"] == p["point"]]
        if not shots:
            continue
        kh, ke = int(shots[-1]["k"]), int(p["step"])
        logs = [x for x in r["logs"][d] if x["kind"] == "return" and kh <= x["k"] <= ke]
        planned = [x for x in logs if (x.get("info") or {}).get("why") != "no fit"]
        oks = [x for x in logs if x["ok"]]
        i0, i1 = int(np.searchsorted(ks, kh)), min(int(np.searchsorted(ks, ke)), len(ks) - 1)
        xy = qpos[i0:i1 + 1, d * nq:d * nq + 2].astype(float)
        dist = np.hypot(xy[:, 0] - lx, xy[:, 1] - ly)
        mov = next((j for j in range(len(dist)) if dist[j] <= dist[0] - 0.05), None)   # 5 cm closer to the landing
        px, py = float(qpos[i1, d * nq]), float(qpos[i1, d * nq + 1])
        row = {"point": p["point"], "flight_s": round((ke - kh) * 0.01, 2),
               "first_plan_s": round((planned[0]["k"] - kh) * 0.01, 2) if planned else None,
               "first_stroke_effect_s": round((oks[0]["k"] + lead - kh) * 0.01, 2) if oks else None,
               "first_step_s": round(mov * 0.02, 2) if mov is not None else None}
        if not planned:
            row["cause"] = "a1"
        elif not oks:
            row["cause"] = "a2"
        elif not reach_ok(lx - px, ly - py):
            row["cause"] = "b"
        else:
            row["cause"] = "c"
        out.append(row)
    return out


def main():
    lead = int(sys.argv[1])
    rows = []
    for f in sys.argv[2:]:
        rows += analyse(f, lead)
    c = collections.Counter(x["cause"] for x in rows)
    med = lambda key: (float(np.median([x[key] for x in rows if x[key] is not None]))
                       if any(x[key] is not None for x in rows) else None)
    print(json.dumps({"lost": len(rows), **{k: c.get(k, 0) for k in ("a1", "a2", "b", "c")},
                      "first_plan_median_s": med("first_plan_s"),
                      "first_stroke_effect_median_s": med("first_stroke_effect_s"),
                      "first_step_median_s": med("first_step_s"),
                      "never_stepped": sum(1 for x in rows if x["first_step_s"] is None),
                      "flight_median_s": med("flight_s")}))


if __name__ == "__main__":
    main()
