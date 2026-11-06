"""h2h_inproc.py's lines -> per pair (the lower level vs the higher, both directions pooled): the higher level's decisive
wins, level games, its point share with a 95% bootstrap interval."""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1]) if "error" not in l]
rng = np.random.default_rng(0)
pairs = sorted({tuple(sorted((r["la"], r["lb"]))) for r in rows})
for lo, hi in pairs:
    R = [r for r in rows if {r["la"], r["lb"]} == {lo, hi}]
    hi_pts = np.array([r["scores"][0] if r["la"] == hi else r["scores"][1] for r in R])
    lo_pts = np.array([r["scores"][1] if r["la"] == hi else r["scores"][0] for r in R])
    hi_won = sum((r["a_won"] if r["la"] == hi else (r["winner"] != "A" and not r["level"])) for r in R)
    lo_won = sum((r["a_won"] if r["la"] == lo else (r["winner"] != "A" and not r["level"])) for r in R)
    sh = hi_pts / np.maximum(1, hi_pts + lo_pts)
    bs = [rng.choice(sh, len(sh)).mean() for _ in range(4000)]
    print(f"L{hi} vs L{lo}: L{hi} won {hi_won}, L{lo} won {lo_won}, level {sum(r['level'] for r in R)} of {len(R)}; "
          f"L{hi}'s points {hi_pts.sum():.0f}:{lo_pts.sum():.0f}, share {sh.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
