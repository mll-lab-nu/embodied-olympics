"""The scripted team's levels against each other (curling_g1-16, the unified level rule of 11-06: L2 beats L1 and L3
beats L2, checked head to head). One match of the match format's world (the G1 delivering every stone through the
platform's skill, the seed's ice kd, each team at its level's execution error from its own stream) in which BOTH
teams are scripted levels: red (team 1) the match's own scripted team at level RED, yellow (team 0, seat A's team) a
second ScriptedTeam at level YELLOW that plans on a colour-swapped copy of the sheet and context, so each level plays
exactly as it plays as the red team, privileges included (level 3: its scatter's draw cancelled, deviation D11; level
1: its scatter at 3x the player's, curling_g1-17). The hammer of end 1 is set by the caller (--hammer yellow|red),
so a batch can balance colour x hammer; a tie after the extra ends (the match format gives it to the scripted team)
is reported as no winner.

    python3 sports/curling_g1/screen/levels_h2h.py --yellow 2 --red 1 --hammer red --seed 9001 [--out rows.jsonl]
    python3 sports/curling_g1/screen/levels_h2h.py summary rows*.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]


def _swap(sheet, n):
    t = sheet.copy()
    for s in t.stones:
        s["team"] = 1 - s["team"]
        s["id"] = (s["id"] + n) % (2 * n)
    return t


def h2h(yellow: int, red: int, seed: int, hammer: str) -> dict:
    from core.sport import MatchConfig
    import curling as C
    import curling_opponent as O
    import plugin as PM
    cfg = MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=seed, first="A", action_level="high",
                      level=red)
    g = C.Match(red, PM.ice_kd(cfg))
    g.deliver = PM.make_deliver(cfg)
    g.L["seed"] = int(seed)
    g.hammer = 0 if hammer == "yellow" else 1
    ycfg = O.LEVELS[yellow]
    yteam = O.ScriptedTeam(yellow)
    red_cmds: list[dict] = []
    noise0 = g._noise
    throw0 = g._throw

    def noise(team):
        z = noise0(team)                            # team 1: Match._noise applies red's own noise_scale
        if team != 0:
            return z
        if ycfg.get("cancels_noise"):
            return (0.0, 0.0)
        f = float(ycfg.get("noise_scale", 1.0))     # curling_g1-17: the yellow level's own execution error
        return (z[0] * f, z[1] * f)

    def throw(team, cmd, meta):
        if team == 1:
            red_cmds.append(cmd)
        return throw0(team, cmd, meta)
    g._noise, g._throw = noise, throw
    spin_cache: list = []

    def red_spins():                               # what a level reading the other team's commands gets (D11)
        for cmd in red_cmds[len(spin_cache):]:
            rel = g.deliver(1, cmd, (0.0, 0.0), None)
            spin_cache.append(False if rel.get("fault") else rel.get("spin"))
        return [s for s in spin_cache if s is not False]

    t0, plans = time.time(), {0: 0.0, 1: 0.0}
    n = C.N_STONES
    while not g.done:
        if g.thrower() == 1:
            t = time.time()
            g.opponent_throw()
            plans[1] += time.time() - t
            continue
        t = time.time()
        ctx = {"d": g.score[0] - g.score[1], "end": g.end, "hammer": int(g.hammer == 0), "k": g.k,
               "left_me": g.stones_left(0), "left_opp": g.stones_left(1)}
        if ycfg.get("reads_commands"):
            ctx["player_spins"] = red_spins()
        is_last = g.stones_left(0) == 1 and g.hammer == 0
        sid = n + (n - g.stones_left(0))           # its stone's id in the swapped frame (team 1's ids)
        plan = yteam.plan(_swap(g.sheet, n), is_last, sid, fgz=g.k < C.FGZ_STONES, ctx=ctx)
        v, ang, spin = plan["throw"] if "throw" in plan else C.plan_to_throw(plan, g.kd)
        plans[0] += time.time() - t
        g.player_throw({"type": "throw", "speed": v, "angle": ang, "spin": spin})
    w = g.winner_team if g.score[0] != g.score[1] else None
    return {"yellow": yellow, "red": red, "seed": seed, "hammer_end_1": hammer, "score": list(g.score),
            "winner_level": None if w is None else (yellow if w == 0 else red), "ends": len(g.ends), "kd": g.kd,
            "plan_s": [round(plans[0], 1), round(plans[1], 1)], "wall_s": round(time.time() - t0, 1)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def summary(paths):
    rows = [json.loads(x) for p in paths for x in Path(p).read_text().splitlines() if x.strip()]
    pairs = sorted({tuple(sorted((r["yellow"], r["red"]))) for r in rows})
    out = []
    for lo, hi in pairs:
        R = [r for r in rows if {r["yellow"], r["red"]} == {lo, hi}]
        wins = sum(r["winner_level"] == hi for r in R)
        ties = sum(r["winner_level"] is None for r in R)
        pts = [sum(r["score"][0] if r["yellow"] == hi else r["score"][1] for r in R),
               sum(r["score"][1] if r["yellow"] == hi else r["score"][0] for r in R)]
        hh = [r for r in R if (r["hammer_end_1"] == "yellow") == (r["yellow"] == hi)]
        row = {"pair": f"L{hi} v L{lo}", "n": len(R), "higher_wins": wins, "ties": ties,
               "win_rate": round(wins / len(R), 3), "wilson95": wilson(wins, len(R)),
               "points_higher_lower": pts, "higher_with_hammer": [sum(r["winner_level"] == hi for r in hh), len(hh)]}
        out.append(row)
        print(json.dumps(row))
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(sys.argv[2:])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--yellow", type=int, required=True)
    ap.add_argument("--red", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--hammer", choices=["yellow", "red"], required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    row = h2h(a.yellow, a.red, a.seed, a.hammer)
    line = json.dumps(row, default=float)
    print(line, flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
