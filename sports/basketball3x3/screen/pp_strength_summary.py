"""pp_strength.py's lines -> per opponent (and mode): games, the practice player's wins / losses / level games (the
sport's rule: a coin-toss game or a draw is level), points, field goals, its point share with a 95 % bootstrap
interval over the games (as screen/low15_calibration/calib_hook_summary.py). usage: pp_strength_summary.py OUT.jsonl"""
import json
import sys

import numpy as np

rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
rng = np.random.default_rng(0)
by = {}
for r in rows:
    by.setdefault((r["opp"], r.get("mode", "truth")), []).append(r)
order = {"L1": 0, "L2": 1, "L3": 2, "truthref": 3, "ref": 4}
for key in sorted(by, key=lambda k: (order.get(k[0], 9), k[1])):
    R = [r for r in by[key] if "error" not in r]
    if not R:
        print(f"{key[0]} ({key[1]}): {len(by[key])} errors")
        continue
    sh = np.array([r["scores"][0] / max(1.0, r["scores"][0] + r["scores"][1]) for r in R])
    bs = [rng.choice(sh, len(sh)).mean() for _ in range(4000)]
    won = sum(1 for r in R if r["pp_won"])
    lvl = sum(1 for r in R if r["level"])
    lost = len(R) - won - lvl
    fga = np.sum([r["fga"] for r in R], axis=0)
    fgm = np.sum([r["fgm"] for r in R], axis=0)
    seeds = sorted(r["seed"] for r in R)
    print(f"{key[0]} ({key[1]}): {len(R)} games (seeds {seeds[0]}-{seeds[-1]}{'' if len(seeds) == seeds[-1] - seeds[0] + 1 else ', ' + str(seeds)}), "
          f"won {won} lost {lost} level {lvl}; points {sum(r['scores'][0] for r in R):.0f}:{sum(r['scores'][1] for r in R):.0f}; "
          f"point share {sh.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]; "
          f"field goals {fgm[0]}/{fga[0]} vs {fgm[1]}/{fga[1]}; wall {np.median([r['wall_s'] for r in R]):.0f} s median"
          + (f"; errors {len(by[key]) - len(R)}" if len(by[key]) > len(R) else ""))
