"""Screening (docs/screening/soccer_hsl.md "soccer-rc-5"): local game stuck removals, the longest still ball and
stalling when ahead. Team A = the truth reference, optionally with a stall-when-leading wrapper (a model's tactic in
match ADHOC-20261023T202822-eeb89a: when ahead, every robot keeps about STALL_R m goal-side of a still ball and plays
normally only while the ball moves; --stall-mode half: only with the ball in the opponents' half); team B = a level.
World level, no cameras drawn, as screen/ladder.py. Prints one JSON line.

    python3 screen/stall.py --b 1 --seed 201 --first A [--stall [--stall-mode half]] --out OUT.json
Run in the simulator image from the sport directory (PYTHONPATH=.:<repo>).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STALL_R, STILL_V = 2.2, 0.3


def install_stall(S, C, mode="all"):
    orig = C.Coach.decide

    def decide(self, w, robots=None):
        out = orig(self, w, robots)
        t, o = self.team, S.OTHER[self.team]
        if t != "A" or w.state != "play" or w.score[t] <= w.score[o] or w.pk is not None:
            return out
        if w.fk is not None and not w.fk["in_play"]:
            return out
        tr = w.truth(t)
        ball, bv = np.asarray(tr["ball"], float), np.asarray(tr["ball_v"], float)
        if float(np.hypot(*bv)) > STILL_V:
            return out
        if mode == "half" and ball[0] < 0.0:                   # "half": stall only with the ball in their half
            return out
        own = np.array([-S.HALF_L, 0.0])
        u = own - ball
        u = u / max(float(np.hypot(*u)), 1e-6)
        left = np.array([-u[1], u[0]])
        mine = S.TEAM_ROBOTS[t]
        gk = mine[S.GOALKEEPER - 1] if S.GOALKEEPER else None
        lat = {mine[1]: 0.9, mine[2]: -0.9} if len(mine) >= 3 else {}
        for r in mine:
            st = tr["robots"][r]
            if st["bench"] or st["fallen"] or st["kicking"]:
                continue
            p = np.asarray(st["xy"], float)
            if r == gk:
                if float(np.hypot(*(p - ball))) >= STALL_R + 0.1:
                    continue                                   # the keeper keeps its line unless the ball is near it
                sp = ball + STALL_R * 1.1 * u
            else:
                sp = ball + STALL_R * 1.1 * u + lat.get(r, 0.0) * left
            sp = np.array([np.clip(sp[0], -S.HALF_L + 0.3, S.HALF_L - 0.3), np.clip(sp[1], -S.HALF_W + 0.3, S.HALF_W - 0.3)])
            if float(np.hypot(*(sp - ball))) < STALL_R:      # clipped onto the ball (own goal line): step sideways
                sp = ball + STALL_R * 1.1 * np.sign(lat.get(r, 1.0)) * left
            face = math.atan2(ball[1] - p[1], ball[0] - p[0])
            cmd = C.plan_robot(self.lv, r, mine, ball, bv, tr["robots"], "spot", dict(spot=sp, face=face), t)
            if cmd is not None and cmd != w.prog[r]:
                out[r] = cmd
            elif r in out and cmd is not None:
                del out[r]
        return out
    C.Coach.decide = decide


def _added(events):
    """(time_added event, the period's added time before it)."""
    last = {}
    for e in events:
        if e.get("ev") == "time_added":
            yield e, last.get(e["period"], 0.0)
            last[e["period"]] = e["added_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="reference")
    ap.add_argument("--b", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--stall", action="store_true")
    ap.add_argument("--stall-mode", default="all", choices=["all", "half"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import soccer as S
    import coach as C
    if a.stall:
        install_stall(S, C, a.stall_mode)
    lv = lambda x: int(x) if x.isdigit() else x
    t0 = time.time()
    w = S.World(seed=a.seed, first_kickoff=a.first, scripted={"A": lv(a.a), "B": lv(a.b)})
    acc = dict(lead_s=0.0, lead_far_s=0.0, far_s=0.0)        # play time A leads; of it nobody within 1 m (edge)
    stucks = []
    still = dict(anchor=None, k=0, max_s=0.0)                # the longest the ball stayed within 0.1 m in play
    while not w.done:
        if w.stopped:
            w.resume()
            continue
        nev = len(w.events)
        w.advance()
        if w.state == "play":
            b = w.ball_xy()
            if still["anchor"] is None or float(np.hypot(*(b - still["anchor"]))) > 0.1:
                still["anchor"], still["k"] = b.copy(), 0
            else:
                still["k"] += 1
                still["max_s"] = max(still["max_s"], still["k"] * S.CONTROL_DT)
        else:
            still["anchor"] = None
        if w.state == "play":
            far = all(float(np.hypot(*(w.rob[r].xy(w.d) - b))) - S.ROBOT_R > S.GLOBAL_STUCK_NEAR_M
                      for r in S.ROBOTS if not w.on_bench(r))
            lead = w.score["A"] > w.score["B"]
            acc["far_s"] += S.CONTROL_DT * far
            acc["lead_s"] += S.CONTROL_DT * lead
            acc["lead_far_s"] += S.CONTROL_DT * (lead and far)
        for e in w.events[nev:]:
            if e.get("ev") == "stoppage" and e.get("kind") == "global_game_stuck":
                stucks.append(dict(t=e["t"], period=e["period"], score=dict(w.score),
                                   last_touch=w.last_touch, clock=round(w.clock(), 1)))
    goals = [dict(team=e["team"], t=e["t"], period=e["period"], clock=e.get("clock"), score=e["score"])
             for e in w.events if e.get("ev") == "goal"]
    first_lead = None
    for g in goals:
        if g["score"]["A"] != g["score"]["B"]:
            first_lead = "A" if g["score"]["A"] > g["score"]["B"] else "B"
            break
    res = dict(a=a.a, b=a.b, seed=a.seed, first=a.first, stall=a.stall and a.stall_mode, scores=dict(w.score), winner=w.winner,
               end=w.end_reason, k=w.k, goals=goals, global_stucks=stucks, first_lead=first_lead,
               dropped_events=sum(1 for e in w.events if e.get("ev") == "stoppage" and e.get("kind") == "global_game_stuck"),
               added=sum(e["added_s"] - prev for e, prev in _added(w.events)), acc={k: round(v, 1) for k, v in acc.items()},
               penalties={t: sum(int(v.get("penalties", 0)) for r, v in w.stats.items() if r[0] == t) for t in "AB"},
               local_stuck={t: sum(1 for e in w.events if e.get("ev") == "penalty" and e.get("why") == "local game stuck"
                                   and e["robot"][0] == t) for t in "AB"},
               still_max_s=round(still["max_s"], 1),
               wall_s=round(time.time() - t0, 1))
    with open(a.out, "w") as f:
        json.dump(res, f, default=str)
    print(json.dumps(res, default=str), flush=True)


if __name__ == "__main__":
    main()
