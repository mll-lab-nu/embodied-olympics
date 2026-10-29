"""In-process matches between two platform brains (opponent.py), each at a seat's timing and information: its
commands held until decided + D + L (as core/acts.ActionQueue does for a platform side), its eyes the camera model
(or the truth, SENSE=truth, a diagnostic upper bound). The reference opponent's qualification plays it against the
single-tactic styles (opponent.STYLES) and against itself.

    python screen/qualify.py STYLE_A STYLE_B SEED FIRST OUT.json [SCALE] [SENSE_A] [SENSE_B]
FIRST: the side that serves first (0: A). Writes the score, the points (with how each ended) and the shots.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import court as C  # noqa: E402
import match as M  # noqa: E402
import opponent as OPP  # noqa: E402


def classify(p, shots):
    """A point's ending: ace (a serve that lands in unreturned), serve_fault, winner (a rally shot that lands in),
    error (a shot into the net / out / own half, or no touch), let."""
    how = p["how"]
    if p["winner"] is None:
        return "let"
    if how.startswith("serve_fault"):
        return "serve_fault"
    if how.startswith("receive_fault"):
        return "receive_fault"
    if how.startswith("winner: the serve"):
        return "ace"
    if how.startswith("winner"):
        return "winner"
    return "error"


def play(sa, sb, seed, first=0, scale=None, senses=("camera", "camera"), max_steps=80000, record=None):
    """record: a path (.npz) for every 20 ms of the match (both robots' qpos, the shuttle, the point), for renders."""
    frames = {"k": [], "qpos": [], "sh": [], "point": []} if record else None
    court = C.Court(scale) if scale else C.COURT
    g = M.G1Match(first=first, court=court)
    from core import parity
    timing = parity.SeatTiming(react=int(os.environ.get("QUAL_D", "2")), plan=int(os.environ.get("QUAL_L", "20")),
                              camera=int(os.environ.get("QUAL_CAM", "5")), state=0)   # experiments: D, L, camera latency
    brains = [OPP.Opponent(sa, seed, side=0, court=court, sense=senses[0], timing=timing),
              OPP.Opponent(sb, seed + 7919, side=1, court=court, sense=senses[1], timing=timing)]
    held = []                                       # [effect_k, seq, side, cmd]
    seq = 0
    t0 = time.time()
    unit = 0
    while not g.done and g.k < max_steps:
        for s, b in enumerate(brains):
            for c in b.due(g.k, True):
                seq += 1
                held.append([int(c["decided_step"]) + b.lead, seq, s, c])
        held.sort(key=lambda x: (x[0], x[1]))
        while held and held[0][0] <= g.k:
            _e, _q, s, c = held.pop(0)
            OPP.install(g, s, c)
        g.step()
        if frames is not None and g.k % 2 == 0:
            sv = g.snapshot_view()
            frames["k"].append(g.k)
            frames["qpos"].append(np.concatenate(sv["qpos"]))
            frames["sh"].append(list(sv["sh"]) + [float(sv["live"])])
            frames["point"].append(len(g.points))
        for b in brains:
            if not g.done:
                b.tick(g)
        if g.leg.get("state") == "done" and not g.done:
            held = []
            for b in brains:
                b.unit_over()
            g.next_point()
            unit += 1
    if frames is not None:
        np.savez_compressed(record, k=np.array(frames["k"]), qpos=np.array(frames["qpos"], np.float32),
                            sh=np.array(frames["sh"], np.float32), point=np.array(frames["point"]))
    pts = [dict(p, kind=classify(p, g.shots)) for p in g.points]
    by = {}
    for p in pts:
        if p["winner"] is not None:
            by.setdefault(p["kind"], [0, 0])[p["winner"]] += 1
    rally = {}
    for s in g.shots:
        rally[s["point"]] = rally.get(s["point"], 0) + 1
    return {"styles": [sa, sb], "senses": list(senses), "seed": seed, "first": first, "scale": court.scale,
            "lead": brains[0].lead, "spots": court.spots,
            "score": g.score, "winner": g.winner, "hits": g.hits, "steps": g.k, "points": pts, "by_kind": by,
            "hits_per_point": [rally.get(i, 0) for i in range(len(pts))], "shots": g.shots, "falls": g.falls,
            "logs": [b.log for b in brains], "parity": [b.report() for b in brains],
            "wall_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    a = sys.argv
    sa, sb, seed, first, out = a[1], a[2], int(a[3]), int(a[4]), a[5]
    scale = float(a[6]) if len(a) > 6 and a[6] != "-" else None
    senses = (a[7] if len(a) > 7 else "camera", a[8] if len(a) > 8 else "camera")
    r = play(sa, sb, seed, first, scale, senses, record=os.environ.get("QUAL_RECORD") or None)
    open(out, "w").write(json.dumps(r, default=float))
    print(r["score"], "winner", r["winner"], "hits", r["hits"], "by", r["by_kind"], "wall", r["wall_s"])
