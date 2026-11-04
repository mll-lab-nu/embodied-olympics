"""G1ENG: the forehand's racket-head Jacobian at contact, measured in the CPU match world on a G1 standing on the
walking policy (as diag/strokecal.py): for each time scale, each of the right arm's 7 joints gets an offset that
ramps in over RAMP rows from LEAD rows before the contact row and stays; the head's move at the contact row
(robot frame) per radian is that joint's column. engref.py's late reach correction (round 3) uses it to move the
head onto the shuttle when the pelvis or the trunk ends up off. Adds "jac" to each fh scale of the stroke table.

    python3 diag/strokejac.py --policy rl/g1_walk.npz --table rl/g1_strokes.json
"""
from __future__ import annotations

import argparse
import json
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

import walker_g1 as WK  # noqa: E402
import walkcheck as WC  # noqa: E402
import strokecal as SC  # noqa: E402

RIGHT = list(range(7, 14))                       # the right arm in the 14 arm joints
LEAD, RAMP, DELTA = 16, 8, 0.06


def head_at(policy, scale, dq=None, trial=0, lead=60, base="fh"):
    """The head (robot frame: x right, y forward, z up; relative to the pelvis) at the contact row and the rows
    either side, with the arm offset dq (14,) ramped in."""
    sim = WC.Sim(policy, 1, trial)
    sim.place(0.0, -1.6)
    rows = SC.scaled_rows(scale, base).copy()
    rc = SC.contact_row(scale, base)
    if dq is not None:
        w = np.clip((np.arange(len(rows)) - (rc - LEAD)) / RAMP, 0.0, 1.0)
        rows = rows + w[:, None] * np.asarray(dq)[None, :]
    out = {}
    for i in range(lead + rc + 4):
        if i % 2 == 0:
            r = sim.robot()
            row15 = sim.wk.step(r, (0.0, 0.0, 0.0))
            body = WK.Walker.plan(row15)
            if i == lead:
                body = {"type": "plan", "groups": ["legs", "waist", "arms"],
                        "q": [[round(float(x), 5) for x in row15] + [round(float(y), 5) for y in a] for a in rows]}
            sim.send(body)
        sim.step()
        j = sim.k - (lead + 1)
        if j in (rc - 2, rc, rc + 2):
            c, nrm, vel = sim.w.racket()
            st = sim.w.robot_state(0)
            a = st["yaw"] - np.pi / 2
            dx, dy = c[0] - st["x"], c[1] - st["y"]
            ca, sa = np.cos(-a), np.sin(-a)
            rf = lambda u: [ca * u[0] - sa * u[1], sa * u[0] + ca * u[1], u[2]]
            out[j - rc] = np.array(rf([dx, dy, c[2]]) + rf(nrm) + rf(vel))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=WK.DEFAULT)
    ap.add_argument("--table", default=os.path.join(SPORT, "rl", "g1_strokes.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--lead", type=int, default=LEAD)
    ap.add_argument("--ramp", type=int, default=RAMP)
    ap.add_argument("--bases", default="fh", help="comma-separated (the backhands need ENGREF_BACKHAND=1)")
    a = ap.parse_args()
    globals().update(LEAD=a.lead, RAMP=a.ramp)
    t = json.load(open(a.table))
    for bname in a.bases.split(","):
      for sc in SC.SCALES:
        base = head_at(a.policy, sc, base=bname)
        J = np.zeros((9, 7))                   # rows: head (3), face normal (3), head velocity (3)
        for m, j in enumerate(RIGHT):
            cols = []
            for sgn in (1.0, -1.0):
                dq = np.zeros(14)
                dq[j] = sgn * DELTA
                h = head_at(a.policy, sc, dq, base=bname)
                cols.append(sgn * (h[0] - base[0]) / DELTA)
            J[:, m] = np.mean(cols, 0)
        sv = np.linalg.svd(J[:3], compute_uv=False)
        print(bname, sc, "J head rows (x, y, z) per rad:", np.round(J[:3], 3).tolist(), "sv", np.round(sv, 3).tolist(),
              "normal rows", np.round(J[3:6], 3).tolist(), flush=True)
        for key in (("scales",) if bname == "fh" else ()):
            if str(sc) in t.get(key, {}):
                t[key][str(sc)]["jac"] = np.round(J[:3], 4).tolist()
                t[key][str(sc)]["jac_n"] = np.round(J[3:6], 4).tolist()
                t[key][str(sc)]["jac_v"] = np.round(J[6:9], 4).tolist()
        if str(sc) in t.get("bases", {}).get(bname, {}):
            t["bases"][bname][str(sc)]["jac"] = np.round(J[:3], 4).tolist()
            t["bases"][bname][str(sc)]["jac_n"] = np.round(J[3:6], 4).tolist()
            t["bases"][bname][str(sc)]["jac_v"] = np.round(J[6:9], 4).tolist()
    json.dump(t, open(a.out or a.table, "w"), indent=1)


if __name__ == "__main__":
    main()
