"""tools/check stage 4 (core.testkit.fairness) for a turn-based sport (curling_g1's, as used there on cluster A), split by seed for cluster A array jobs.

  python3 fair_shard.py play SPORT_DIR LO HI OUT.json     # seeds LO..HI, both first orders, as testkit.fairness
  python3 fair_shard.py sum OUT_DIR                       # all shards -> the stage-4 verdicts (testkit.advantage)

The matches are the ones testkit.fairness plays (the duel, [fairness] policy on both seats, action_levels[0], the same
MatchConfig and core.local.play); only the seed range is split, so the summed counts are the stage's counts.
"""
import json
import os
import sys
from pathlib import Path


def play(plugin, lo, hi, out):
    from core import local, spec as spec_mod
    from core.sport import MatchConfig
    from core.episode import load_plugin
    sport, decl = load_plugin(plugin), spec_mod.load(plugin)
    pol = (decl.get("fairness") or {}).get("policy", "reference")
    level = (decl.get("modes") or {}).get("action_levels", ["high"])[0]
    rows = []
    for fmt, f in decl.get("formats", {}).items():
        seats = f["seats"]
        if len(seats) < 2:
            continue
        for first in f.get("first") or seats:
            for seed in range(lo, hi + 1):
                cfg = MatchConfig(sport=sport.name, format=fmt, seats=tuple(seats), seed=seed, first=first,
                                  action_level=level, sides=f.get("sides"))
                r = local.play(sport, cfg, local.make_players(sport, cfg, {s: pol for s in seats}, plugin=plugin),
                               plugin=plugin)
                rows.append({"format": fmt, "seed": seed, "first": first, "winner": r["winner"],
                             "first_side": cfg.side_of(first), "seat0_side": cfg.side_of(seats[0]),
                             "scores": r.get("scores")})
                Path(out).write_text(json.dumps(rows))
    Path(out).write_text(json.dumps(rows))


def total(out_dir):
    from core.testkit import advantage
    rows = [x for p in sorted(Path(out_dir).glob("*.json")) for x in json.loads(p.read_text())]
    for fmt in sorted({r["format"] for r in rows}):
        rs = [r for r in rows if r["format"] == fmt]
        n = len(rs)
        fw = sum(r["winner"] == r["first_side"] for r in rs)
        sw = sum(r["winner"] == r["seat0_side"] for r in rs)
        seeds = sorted({r["seed"] for r in rs})
        print(f"{fmt}: N = {n} (seeds {seeds[0]}-{seeds[-1]}, {len(seeds)} seeds)")
        for what, w in (("first_side", fw), ("seat_A", sw)):
            v = advantage(w, n, 0.5, 5)
            print(f"  {what}: {w}/{n}, advantage {v['advantage_pp']} pp, ci95 {v['ci95_pp']} pp, "
                  f"{'FAIL' if v['fail'] or v['wide'] else 'pass'}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "play":
        play(os.path.abspath(os.path.join(a[1], "plugin.py")), int(a[2]), int(a[3]), a[4])
    else:
        total(a[1])
