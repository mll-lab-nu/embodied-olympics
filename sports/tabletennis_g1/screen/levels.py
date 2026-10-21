"""Level matrix: side A driven by the platform opponent's logic at level LA (a peer 'reference': the same robot,
interface and planner), side B the platform opponent at LB; seeds x both first servers."""
import sys, json, time, itertools, os
sys.path.insert(0, 'sim')
import numpy as np, g1duel as GD, opponent as OP
part, nparts, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
pairs = [tuple(int(x) for x in p.split("v")) for p in os.environ.get("PAIRS", "3v1,3v2,3v3,1v1,2v2").split(",")]
seeds = range(1, int(os.environ.get("NSEEDS", "8")) + 1)
jobs = [(a, b, s, f) for (a, b) in pairs for s in seeds for f in "AB"][part::nparts]
rows = []
for la, lb, seed, first in jobs:
    t0 = time.time()
    g = GD.Game(seed=seed, first=first, opponent_level=lb)
    A = OP.Opponent(g, "A", la, seed + 1000); g.listeners.append(A)
    orig = g._apply_reset
    def reset(orig=orig, A=A, g=g):
        orig(); A.new_point(g.k)
    g._apply_reset = reset
    while not g.done and g.k < 60000:
        A.control(g.k); g.step()
        if g.review_due: g.review_done()
    rows.append(dict(la=la, lb=lb, seed=seed, first=first, winner=g.winner, score=g.score, steps=g.k,
                     wall=round(time.time() - t0, 1), hows=[(p["winner"], p["how"][:70]) for p in g.points],
                     serves=[(s.get("server"), s.get("verdict"), s.get("code")) for s in g.serve_log],
                     falls={s: g.W.robots[s].falls for s in "AB"}, reflexes={s: g.W.robots[s].n_reflex for s in "AB"},
                     selfcol={s: g.W.robots[s].selfcol_events for s in "AB"}, hits=g.hits,
                     fall_log={s: g.W.robots[s].fall_log for s in "AB"}, shotsA=A.shots, shotsB=g.opp.shots))
    print(rows[-1]["la"], rows[-1]["lb"], seed, first, g.winner, g.score, rows[-1]["wall"], flush=True)
    json.dump(rows, open(out, "w"))
