"""G1ENG: the canned forehand's racket at contact, measured in the CPU match world on a G1 that stands on the
platform's walking policy (walker_g1.py, zero command): for each time scale of the stroke (its rows resampled) and
each row around its contact, the head centre relative to the pelvis (court frame, the robot facing +y), the face
normal and the head velocity, averaged over a few placements. Writes the stroke table engref.py loads
(rl/g1_strokes.json: data, not weights).

    python3 diag/strokecal.py --policy rl/g1_walk.npz --out rl/g1_strokes.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SPORT, "practice_player"))   # the Engineer reference (G1FIX 11-02)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import builtin_players as BP  # noqa: E402
import walker_g1 as WK  # noqa: E402
import walkcheck as WC  # noqa: E402

SCALES = (0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8)


def scaled_rows(scale, base="fh"):
    import engref as E
    can = E.BASES[base][0]
    n = int(round(len(can) * scale))
    src = np.linspace(0, len(can) - 1, n)
    return np.stack([np.interp(src, np.arange(len(can)), can[:, j]) for j in range(14)], -1)


def contact_row(scale, base="fh"):
    import engref as E
    return int(round(E.BASES[base][1] * scale))


def measure(policy, scale, trial, lead=60, stand=False, base="fh", before=6):
    """stand: the serve's stance (builtin_players.stand_plan: legs stiff, no walker), else the walker standing."""
    sim = WC.Sim(policy, 1, trial)
    sim.place(0.0, -1.6)
    rows = scaled_rows(scale, base)
    rc = contact_row(scale, base)
    lo, hi = rc - before, rc + 6
    out = {}
    for i in range(lead + len(rows) + 10):
        if stand:
            if i == 0:
                sim.send(BP.stand_plan(sim.robot()["joints"]))
            elif i == lead:
                sim.send({"type": "plan", "groups": ["arms"], "q": [[round(float(y), 5) for y in a] for a in rows]})
        elif i % 2 == 0:
            r = sim.robot()
            row15 = sim.wk.step(r, (0.0, 0.0, 0.0))
            body = WK.Walker.plan(row15)
            if i == lead:                         # the stroke's row 0 takes effect at step lead + 1 (delay 1)
                body = {"type": "plan", "groups": ["legs", "waist", "arms"],
                        "q": [[round(float(x), 5) for x in row15] + [round(float(y), 5) for y in a] for a in rows]}
            sim.send(body)
        sim.step()
        j = sim.k - (lead + 1)                    # the row in force during the step just taken
        if lo <= j <= hi:
            w = sim.w
            c, n, v = w.racket()
            st = w.robot_state(0)
            out[j] = {"rel": [float(c[0] - st["x"]), float(c[1] - st["y"]), float(c[2])], "normal": n.tolist(),
                      "vel": v.tolist(), "yaw": float(st["yaw"])}
        if sim.robot()["joint_layer"]["down"]:
            return None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=WK.DEFAULT)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(SPORT, "rl", "g1_strokes.json"))
    ap.add_argument("--stand", action="store_true", help="the serve's stiff stance (rl/g1_serves.json)")
    ap.add_argument("--before", type=int, default=30, help="rows before the contact row kept (engref's reach check)")
    ap.add_argument("--scales", default=None, help="G1FIX: only these time scales (comma list), e.g. 0.6,0.7")
    a = ap.parse_args()
    table = {"schema": "g1strokes/1", "policy_sha": None, "scales": {}}
    import hashlib
    table["policy_sha"] = hashlib.sha256(open(a.policy, "rb").read()).hexdigest()[:16]
    import engref as E
    bases = ["fh"] if a.stand else list(E.BASES)
    table["bases"] = {}
    for base in bases:
      table["bases"][base] = {}
      for sc in ([float(x) for x in a.scales.split(",")] if a.scales else SCALES):
        runs = [m for m in (measure(a.policy, sc, t, stand=a.stand, base=base, before=a.before)
                               for t in range(a.trials)) if m]
        if not runs:
            continue
        rows = {}
        for j in sorted(runs[0]):
            R = [r[j] for r in runs if j in r]
            rel = np.mean([x["rel"] for x in R], 0)
            nrm = np.mean([x["normal"] for x in R], 0)
            nrm = nrm / np.linalg.norm(nrm)
            vel = np.mean([x["vel"] for x in R], 0)
            rows[str(j)] = {"rel": np.round(rel, 4).tolist(), "normal": np.round(nrm, 4).tolist(),
                            "vel": np.round(vel, 3).tolist(),
                            "spread_m": round(float(np.max(np.std([x["rel"] for x in R], 0))), 4)}
        entry = {"n_rows": len(scaled_rows(sc, base)), "contact_row": contact_row(sc, base), "rows": rows,
                 "trials": len(runs)}
        table["bases"][base][str(sc)] = entry
        if base == "fh":
            table["scales"][str(sc)] = entry
        print(base, sc, contact_row(sc, base), rows.get(str(contact_row(sc, base))), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(table, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
