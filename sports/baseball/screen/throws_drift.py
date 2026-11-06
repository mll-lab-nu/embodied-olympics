"""How far throws.json's releases moved in today's world (calibrate.py throws-check's parts): per mode the cells still
kept, why the rest are not, and for the releases the table sends into the strike zone from the rubber, how far their
crossing of the zone's plane moved (m) and the share still strikes; with the sensing on (a mode of seeds joined by +)
also each release's scatter over the seeds (the largest distance from their mean) and its mean's move (the bias).

    python3 screen/throws_drift.py PART.json ...
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ball as BL               # noqa: E402
import calibrate as C           # noqa: E402
import field as F               # noqa: E402

LIMITS = (("power", lambda r: r["power_w"] and C.power_pen(r["power_w"]) > 0.0),
          ("fell", lambda r: r["zmin"] is not None and r["zmin"] < 0.55),
          ("overspeed", lambda r: r["overspeed"] is not None and r["overspeed"] > 1.0),
          ("collision", lambda r: (r["force_n"] or 0) > 20.0 or (r["depth_m"] or 0) > 0.02))


def strike(y, z) -> bool:
    return F.in_zone(y, z, BL.RADIUS)


def q(a, p) -> float:
    return round(float(np.percentile(a, p)), 3) if len(a) else float("nan")


def summary(res: list) -> dict:
    out = {}
    for m in res[0]["modes"]:
        kept, why, secs, moved, still, bias, scatter = 0, Counter(), [], [], [], [], []
        for c in res:
            runs = c["modes"][m]
            secs += [r["s"] for r in runs]
            kept += all(r["ok"] for r in runs)
            for r in runs:
                if not r["ok"]:
                    why.update([next((k for k, f in LIMITS if f(r)), "no release" if not r["cross"] else "other")])
            old = {int(x[0]): x[1:] for x in c["old"] if strike(*x[1:])}
            by_n: dict = {}
            for r in runs:
                for n, y, z in r["cross"]:
                    if n in old:
                        by_n.setdefault(n, []).append((y, z))
            for n, P in by_n.items():
                P, o = np.asarray(P), np.asarray(old[n])
                d = np.where(P[:, 1:2] < 0, 9.0, np.hypot(*(P - o).T)[:, None])[:, 0]   # landed short: 9 m
                moved += d.tolist()
                still += [strike(y, z) for y, z in P]
                if len(P) > 2:                       # the seeds' (and stances') runs of one release
                    mu = P.mean(axis=0)
                    bias.append(float(np.hypot(*(mu - o))))
                    scatter.append(float(np.hypot(*(P - mu).T).max()))
        out[m] = {"cells": len(res), "kept": kept, "not kept (runs)": dict(why), "s per run": q(secs, 50),
                  "strike releases": len(moved), "moved m (p50, p90, max)": (q(moved, 50), q(moved, 90),
                                                                             round(max(moved), 3) if moved else None),
                  "still strikes": round(float(np.mean(still)), 3) if still else None}
        if scatter:
            out[m].update({"bias m (p50, p90)": (q(bias, 50), q(bias, 90)),
                           "scatter m (p50, p90, max)": (q(scatter, 50), q(scatter, 90), round(max(scatter), 3))})
    return out


if __name__ == "__main__":
    res = [c for p in sys.argv[1:] for c in json.load(open(p))]
    for m, s in summary(res).items():
        print(m, json.dumps(s))
