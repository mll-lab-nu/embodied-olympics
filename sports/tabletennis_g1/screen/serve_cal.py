"""Serve calibration in the new world: side A serves recipe variants (Opponent's serve logic), B stands; per serve the
verdict and the receiver bounce."""
import sys, json, itertools, time
sys.path.insert(0, 'sim'); sys.path.insert(0, 'lowlevel/reference')
import numpy as np, g1duel as GD, opponent as OP, ttplan as TP
part, nparts, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
base = TP.G1_SERVES
variants = []
for name, r in base.items():
    for depth in (0.6, 0.75, 0.9, 1.05):
        for vpm in (1.2, 1.5, 1.8, 2.2):
            rr = dict(r, b2=(r["b2"][0], depth), vp_max=vpm)
            variants.append((f"{name}_d{depth}_v{vpm}", rr))
variants = variants[part::nparts]
rows = []
for vname, rec in variants:
    for rep in range(3):
        g = GD.Game(seed=100 + rep, first="A")
        A = OP.Opponent(g, "A", 3, 7 + rep, lv={"serves": ("x",), "recipes": {"x": rec}})
        ev = None
        while not g.done and not g.points and g.k < 1500:
            A.control(g.k); g.step()
            if ev is None:
                ev = next((e for e in g.events if e["kind"] == "table_B"), None)
        log = g.serve_log[-1] if g.serve_log else {}
        rows.append(dict(v=vname, rep=rep, verdict=log.get("verdict"), code=log.get("code"), why=log.get("why", "")[:80],
                         b2=None if ev is None else [round(x, 3) for x in ev["pos"][:2]], plan_ok=A.serve and A.serve["plan"] is not None))
        print(rows[-1], flush=True)
    json.dump(rows, open(out, "w"))
