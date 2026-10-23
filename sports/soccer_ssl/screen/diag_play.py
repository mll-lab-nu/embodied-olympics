"""DIAG: one in-process match of a camera-reference row (screen/diag_variants.py) against a scripted level, through the
real plugin and core's in-process loop (core/local.py: the whitelisted observation, the four camera tiles drawn by
core's renderer, the skill layer, the declared reaction delay D = 2), with the frozen official settings (overhead
cameras, frozen levels, full halves unless --half). Writes OUT/episode.jsonl.gz (the episode the diagnostics replay)
and OUT/result.json. Screening only (not imported by the match path).

    MUJOCO_GL=osmesa python3 sports/soccer_ssl/screen/diag_play.py --row a1 --level 3 --seed 101 --out DIR
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT))
for d in (ROOT, SPORT, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)


def play(row, level, seed, out, half=None, every=None, max_steps=None, fmt="match"):
    from core import local
    from core.episode import load_plugin
    from core.sport import MatchConfig

    import diag_variants as DV

    plugin = os.path.join(SPORT, "plugin.py")
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport=sport.name, format=fmt, seats=("A",), seed=int(seed), level=int(level),
                      action_level="high", first="A")
    if half:
        build = sport.build

        def build_short(c):
            m = build(c)
            m.w.referee.half_s = float(half)
            return m

        sport.build = build_short
    spec = local.seat_spec(sport, cfg, "A", plugin=plugin)
    player = DV.make_player(row, spec, "A", seed)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    kw = dict(max_steps=int(max_steps)) if max_steps else {}
    res = local.play(sport, cfg, {"A": player}, data=out, render=True, plugin=plugin, every=int(every or DV.EVERY),
                     **kw)
    ep = os.path.join(out, "episode.jsonl")
    with open(ep, "rb") as f, gzip.open(ep + ".gz", "wb") as g:
        shutil.copyfileobj(f, g)
    os.remove(ep)
    ff = res.get("final_fields") or {}
    sc = ff.get("score") or {}
    out_d = dict(row=row, level=int(level), seed=int(seed), half=half, every=int(every or DV.EVERY),
                 wall_s=round(time.time() - t0, 1), scores=res.get("scores"), winner=res.get("winner"),
                 decided_by=res.get("decided_by"), k=res.get("k"), digest=res.get("digest"),
                 finished=res.get("finished"), rejected=res.get("rejected"),
                 goals_for=sc.get("blue"), goals_against=sc.get("yellow"), final_fields=ff,
                 team_stats=dict(player.team.stats))
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(out_d, f, default=str)
    return out_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True)
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--half", type=float, default=None)
    ap.add_argument("--every", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "result.json")):
        print("done already", a.out)
        return
    r = play(a.row, a.level, a.seed, a.out, a.half, a.every, a.max_steps)
    print(json.dumps({k: r[k] for k in ("row", "level", "seed", "scores", "winner", "k", "wall_s")}))


if __name__ == "__main__":
    main()
