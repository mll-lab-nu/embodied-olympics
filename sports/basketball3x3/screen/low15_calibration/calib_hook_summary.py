"""calib_hook.py's lines -> per level: won (the sport's rule: a coin-toss game is level), level games, point share with a
95% bootstrap interval, and the paired point-share differences L1-L2 and L2-L3 (same seed)."""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
rng = np.random.default_rng(0)
by = {}
for r in rows:
    by.setdefault(r["level"], []).append(r)
share = {}
for L in sorted(by):
    R = [r for r in by[L] if "error" not in r]
    sh = np.array([r["scores"][0] / max(1.0, r["scores"][0] + r["scores"][1]) for r in R])
    share[L] = {r["seed"]: s for r, s in zip(R, sh)}
    bs = [rng.choice(sh, len(sh)).mean() for _ in range(4000)]
    lvl = sum(1 for r in R if r.get("decided_by") in ("coin_toss", "draw"))
    print(f"L{L}: won {sum(r['won'] for r in R)}/{len(R)} (level games {lvl}, errors {len(by[L]) - len(R)}), "
          f"points {sum(r['scores'][0] for r in R):.0f}:{sum(r['scores'][1] for r in R):.0f}, "
          f"point share {sh.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
for a, b in ((1, 2), (2, 3)):
    if a in share and b in share:
        d = np.array([share[a][s] - share[b][s] for s in share[a] if s in share[b]])
        bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        print(f"paired share L{a}-L{b}: {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n {len(d)})")
