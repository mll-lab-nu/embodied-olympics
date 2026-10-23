"""Ball placement drill (Division A, §5.2): many stoppages in a row in one World, both teams playing (a built-in team
and / or a scripted level, as worldrun.py), each stoppage set up by hand: the ball put somewhere (out over a touch
line in the field margin, out over a goal line beside the goal, or anywhere in the field after a foul) and the
referee stopped with a free kick (the placing team's own: robots keep 0.05 m) or a force start (a team drawn by
chance places, robots keep 0.5 m) at a valid free-kick position. The referee then runs its BALL_PLACEMENT and
judges success (sim/referee.py _placement_step). Reports the success rate, the placement time and the fouls per
placing team.

    python3 sports/soccer_ssl/screen/placement_drill.py --blue reference --yellow L2 --n 60 --seed 1 --out D.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
for p in (SPORT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def scenario(rng, F):
    """(ball x, y, target x, y, kind) in world coordinates."""
    u = rng.random()
    if u < 0.4:  # out over a touch line, resting in the margin (up to the wall)
        x = rng.uniform(-F.HALF_L + 0.3, F.HALF_L - 0.3)
        y = math.copysign(rng.uniform(F.HALF_W + 0.04, F.WALL_Y - 0.03), rng.choice((-1, 1)))
        return x, y, *F.throw_in_pos(x, y), "touch"
    if u < 0.65:  # out over a goal line beside the goal (corner kick / goal kick)
        x = math.copysign(rng.uniform(F.HALF_L + 0.04, F.WALL_X - 0.03), rng.choice((-1, 1)))
        y = math.copysign(rng.uniform(F.GOAL_W / 2 + 0.25, F.HALF_W - 0.05), rng.choice((-1, 1)))
        pos = F.corner_kick_pos(x, y) if rng.random() < 0.5 else F.goal_kick_pos(x, y)
        return x, y, *pos, "goal_line"
    # a foul: the free kick where it happened, the ball rolled away from there (or rests in a defense area)
    x, y = rng.uniform(-F.HALF_L + 0.1, F.HALF_L - 0.1), rng.uniform(-F.HALF_W + 0.1, F.HALF_W - 0.1)
    a, d = rng.uniform(-math.pi, math.pi), rng.uniform(1.0, 4.0)
    tx, ty = F.valid_free_kick_pos(x + d * math.cos(a), y + d * math.sin(a))
    return x, y, tx, ty, "foul"


def run(blue, yellow, seed=1, n=40, division="A", max_s=45.0, verbose=False):
    import mujoco  # noqa: PLC0415

    from worldrun import side, use_division  # noqa: PLC0415

    use_division(division)
    from sim import field as F  # noqa: PLC0415
    from sim.world import World  # noqa: PLC0415

    w = World(seed=seed, half_s=1e6)
    sides = {"blue": side(blue, "blue", seed * 7 + 1), "yellow": side(yellow, "yellow", seed * 7 + 2)}
    rng = random.Random(seed)
    R = w.referee
    out = []
    t0 = time.time()
    for i in range(n):
        bx, by, tx, ty, kind = scenario(rng, F)
        own = rng.random() < 0.7
        team = rng.choice(("blue", "yellow"))
        w.ball.place(bx, by)
        mujoco.mj_forward(w.model, w.data)
        R.stop(("FREE_KICK", team) if own else ("FORCE_START", None), (tx, ty))
        R.ball_left = kind != "foul"
        R.last_touch = None
        e0 = len(R.events)
        res = dict(i=i, kind=kind, next="own_free_kick" if own else "force_start", ball=[round(bx, 2), round(by, 2)],
                   target=[round(tx, 2), round(ty, 2)], dist=round(math.hypot(bx - tx, by - ty), 2))
        k0 = w.k
        end_k = None
        trace = []
        while (w.k - k0) * 0.01 < max_s:
            for s in sides.values():
                s.tick(w)
            w.step()
            if verbose and (w.k - k0) % 25 == 0:
                tm = {t: (sides[t].team if hasattr(sides[t], "team") else sides[t].t.team) for t in sides}
                plc = {t: dict(tm[t].plc) if getattr(tm[t], "plc", None) else None for t in tm}
                trace.append(dict(t=round((w.k - k0) * 0.01, 2), state=R.state, ball=[round(float(c), 3) for c in w.ball.pos[:2]],
                                  plc={t: (p["num"], p["phase"]) for t, p in plc.items() if p}))
            ev = R.events[e0:]
            if end_k is None and any(e["type"] in ("PLACEMENT_SUCCEEDED", "BALL_PLACED_BY_REFEREE",
                                                   "BALL_PLACEMENT_NOT_NEEDED") for e in ev):
                end_k = w.k
            if end_k is not None and (w.k - end_k) * 0.01 > 0.3:
                break
        ev = R.events[e0:]
        types = Counter(e["type"] for e in ev)
        placers = [e.get("team") for e in ev if e["type"] == "BALL_PLACEMENT"]
        ok = [e for e in ev if e["type"] == "PLACEMENT_SUCCEEDED"]
        res.update(placers=placers, success=bool(ok), first_ok=bool(ok) and len(placers) == 1,
                   time_s=ok[0].get("time_s") if ok else None,
                   failed=[e.get("team") for e in ev if e["type"] == "PLACEMENT_FAILED"],
                   by_referee=types.get("BALL_PLACED_BY_REFEREE", 0), not_needed=types.get("BALL_PLACEMENT_NOT_NEEDED", 0),
                   fouls=[(e["type"], e.get("team")) for e in ev if e.get("foul")],
                   foul_detail=[{k: v for k, v in e.items() if k not in ("stage", "half", "play_time")} for e in ev
                                if e.get("foul")] if verbose else None,
                   wall_s=round(time.time() - t0, 1))
        if verbose:
            print(json.dumps(res), flush=True)
            if not res["first_ok"] and res["placers"]:
                print("TRACE", json.dumps(trace), flush=True)
        out.append(res)
        # back to play for a moment (the free kick), then the next stoppage
        R.force("RUNNING")
    return out


def summary(rows, names):
    S = {}
    for team in ("blue", "yellow"):
        mine = [r for r in rows if r["placers"] and r["placers"][0] == team]
        ok = [r for r in mine if r["first_ok"]]
        ts = sorted(r["time_s"] for r in ok)
        S[f"{team}={names[team]}"] = dict(
            placements=len(mine), first_try_ok=len(ok), rate=round(len(ok) / len(mine), 3) if mine else None,
            time_mean_s=round(sum(ts) / len(ts), 2) if ts else None, time_p90_s=ts[int(0.9 * (len(ts) - 1))] if ts else None,
            by_kind={k: f"{sum(1 for r in mine if r['kind'] == k and r['first_ok'])}/{sum(1 for r in mine if r['kind'] == k)}"
                     for k in ("touch", "goal_line", "foul")},
            fouls=dict(Counter(f[0] for r in rows for f in r["fouls"] if f[1] == team)))
    S["referee_placed"] = sum(1 for r in rows if r["by_referee"])
    S["not_needed"] = sum(1 for r in rows if r["not_needed"])
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", default="reference")
    ap.add_argument("--yellow", default="L2")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--division", default="A")
    ap.add_argument("--out", default=None)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    rows = run(a.blue, a.yellow, a.seed, a.n, a.division, verbose=a.v)
    S = summary(rows, {"blue": a.blue, "yellow": a.yellow})
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(summary=S, rows=rows), f)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
