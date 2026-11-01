"""Lateral-speed diagnosis of lost defences (a point ended by a serve or a shot that landed in unreturned): for each,
the defender's pelvis at the attacker's hit (recorded frames), the landing point (the referee's call, the defender's
frame), the distance it had to cover beyond its racket's reach without a step (REACH: 0.75 m to its right, 0.3 m to
its left, 0.6 m forward, 0.3 m back), the time from the hit to the landing, and whether a walk at lateral speed V
(forward 0.7 m/s, 0.5 s to start) after the decision delay would have got there:
    time needed = hypot(lateral / V, depth / 0.7) + 0.5   <=   flight time - DELAY
The landing stands for the contact (a shuttle is met 0.5-1.5 m above it, a little before it lands): an approximation.

    python diag/lateral.py DELAY_S MATCH.json [...]     (FRAMES.npz next to each MATCH.json)
"""
import json
import math
import os
import re
import sys

import numpy as np

REACH_R, REACH_L, REACH_F, REACH_B = 0.75, 0.3, 0.6, 0.3
V_FWD, START = 0.7, 0.5
SPEEDS = (0.435, 0.5, 0.75, 1.0)          # m/s lateral: the current walk (measured), the joystick cap, two faster


def need(dx, dy):
    ex = max(0.0, dx - REACH_R) if dx >= 0 else max(0.0, -dx - REACH_L)
    ey = max(0.0, -dy - REACH_B) if dy < 0 else max(0.0, dy - REACH_F)     # dy > 0: towards the net (its +y)
    return ex, ey


def rows(path, delay):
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
        if not m:
            continue
        lx, ly, fside = float(m.group(1)), float(m.group(2)), int(m.group(3))
        if fside != d:
            continue
        shots = [s for s in r["shots"] if s["point"] == p["point"]]
        if not shots:
            continue
        kh = int(shots[-1]["k"])
        i = int(np.searchsorted(ks, kh))
        if i >= len(ks):
            continue
        px, py = float(qpos[i, d * nq]), float(qpos[i, d * nq + 1])
        ex, ey = need(lx - px, ly - py)
        t_fly = (int(p["step"]) - kh) * 0.01
        row = {"match": os.path.basename(path), "point": p["point"], "kind": p["kind"], "lateral_m": round(ex, 3),
               "depth_m": round(ey, 3), "flight_s": round(t_fly, 3), "time_left_s": round(t_fly - delay, 3)}
        for v in SPEEDS:
            t = (math.hypot(ex / v, ey / V_FWD) + START) if (ex or ey) else 0.0
            row[f"reach_{v}"] = bool(t <= t_fly - delay)
        out.append(row)
    return out


def main():
    delay = float(sys.argv[1])
    allr = []
    for f in sys.argv[2:]:
        allr += rows(f, delay)
    n = len(allr)
    print(json.dumps({"lost_defences": n,
                      "already_in_reach": sum(1 for x in allr if x["lateral_m"] == 0 and x["depth_m"] == 0),
                      "lateral_needed_median_m": float(np.median([x["lateral_m"] for x in allr])) if n else None,
                      "lateral_needed_gt0": sum(1 for x in allr if x["lateral_m"] > 0),
                      "time_left_median_s": float(np.median([x["time_left_s"] for x in allr])) if n else None,
                      **{f"reachable_at_{v}": sum(1 for x in allr if x[f"reach_{v}"]) for v in SPEEDS}}))
    if len(sys.argv) > 2 and os.environ.get("ROWS"):
        for x in allr:
            print(json.dumps(x))


if __name__ == "__main__":
    main()
