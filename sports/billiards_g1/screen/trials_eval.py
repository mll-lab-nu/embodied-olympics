"""Level 3's trials (eightball_opponent.LEVELS[3]: candidate trials, eightball_opponent.trial_decision) measured
(before billiards_g1-12: screen/boss_eval.py, level 4).

    python3 screen/trials_eval.py cost N OUT.json [0] # in the sport's image: N positions from play (racks broken and
                                                    # played a few shots by the level-2 planner on the cue machine);
                                                    # level 3's decision there with its trials (plugin.py's stroke):
                                                    # seconds per shot, candidates tried, how often a trial changes
                                                    # the planner's pick, the trial values (0: without the
                                                    # rehearsal correction)
    python3 screen/trials_eval.py summary DIR...      # tools/screen/batch.py data dirs: each reference variant's wins
                                                    # against each level (Wilson 95 % CI)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
ROOT = SPORT.parents[1]
for _p in (ROOT / "_site_tools" / "kitlink", ROOT / "framework", ROOT, SPORT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def cost(n: int, out: str, rehearse: bool = True) -> None:
    import numpy as np
    from core.episode import load_plugin
    from core.sport import MatchConfig
    sport = load_plugin(str(SPORT / "plugin.py"))
    import eightball as E8
    import eightball_opponent as EO
    m = sport.build(MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=1, first="A",
                                action_level="low", level=3))
    lv = dict(EO.LEVELS[3], rehearse=rehearse)
    rows, seed = [], 0
    while len(rows) < n:
        seed += 1
        g = E8.Game(seed, seed % 2)                     # the cue machine (execute None) plays the rack forward
        for _ in range(4):
            if g.done:
                break
            g.shoot(g.turn, EO.opponent_decision(g, g.turn, 2, np.random.default_rng([seed, 5, g.k])))
        if g.done or not g.break_done:
            continue
        g.execute = m.execute                           # level 3's turn: its trials with the platform's stroke
        cands = EO.trial_candidates(g, g.turn, lv, np.random.default_rng([seed, 104729, g.k]))[:lv["trials"]]
        t0 = time.perf_counter()
        vals = [EO.trial_value(g, g.turn, d, lv) for d in cands]
        dt = time.perf_counter() - t0
        dec = cands[int(np.argmax(vals))]
        rows.append({"seed": seed, "k": g.k, "in_hand": g.ball_in_hand, "candidates": len(cands), "s": round(dt, 1),
                     "values": [round(v, 3) for v in vals], "pick": int(np.argmax(vals)),
                     "calls": [d.get("call") for d in cands], "chosen_call": dec.get("call")})
        print(json.dumps(rows[-1]), flush=True)
    s = [r["s"] for r in rows]
    summ = {"positions": len(rows), "s_per_shot_mean": round(float(np.mean(s)), 1),
            "s_per_shot_max": round(float(np.max(s)), 1), "candidates_mean": round(float(np.mean([r["candidates"]
                                                                                                for r in rows])), 2),
            "changed_pick": sum(r["pick"] != 0 for r in rows), "rehearse": rehearse,
            "value_first_mean": round(float(np.mean([r["values"][0] for r in rows])), 3),
            "value_best_mean": round(float(np.mean([max(r["values"]) for r in rows])), 3),
            "value_gain_mean": round(float(np.mean([max(r["values"]) - r["values"][0] for r in rows])), 3)}
    Path(out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summ))


def summary(dirs: list) -> dict:
    """{variant: {level: {matches, ref_wins, draws, rate, ci95}}} from batch.py's result.json files."""
    out: dict = {}
    for d in dirs:
        for f in sorted(Path(d).glob("runs/*/L*_s*/result.json")):
            r = json.loads(f.read_text())
            variant, level = f.parts[-3], f.parts[-2].split("_")[0][1:]
            o = out.setdefault(variant, {}).setdefault(level, {"matches": 0, "ref_wins": 0, "draws": 0, "seeds": []})
            o["matches"] += 1
            o["seeds"].append(int(f.parts[-2].split("_s")[1]))
            w = winner(r)
            o["ref_wins"] += w == "ref"
            o["draws"] += w is None
    for v in out.values():
        for o in v.values():
            o["rate"] = round(o["ref_wins"] / o["matches"], 3)
            o["ci95"] = wilson(o["ref_wins"], o["matches"])
            o["seeds"] = [min(o["seeds"]), max(o["seeds"])]
    return out


def winner(r: dict):
    """'ref' when the reference (the player, seat A) won the match, 'opp' when the scripted level did, None a draw."""
    res = r.get("result") or r
    w = res.get("winner", res.get("winners"))
    if isinstance(w, list):
        w = w[0] if len(w) == 1 else None
    if w in ("A", 0, "player"):
        return "ref"
    return None if w in (None, "draw") else "opp"


def main() -> None:
    a = sys.argv[1:]
    if a and a[0] == "cost":
        cost(int(a[1]), a[2], a[3:4] != ["0"])
    elif a and a[0] == "summary":
        print(json.dumps(summary(a[1:]), indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
