"""World-level matches between scripted teams (no cameras drawn, the true world): the opponent ladder's screening
(L1-L3: the official levels, on the camera observation model coach.CamView since soccer-rc-2; "1t"-"3t" the same
plans on the true state, the retired levels of soccer-rc-1; "reference" the truth reference). Team A plays `--a`, team B `--b`.

    python3 screen/ladder.py --a 1 --b 1t --seed 1 [--first A] [--half-s 600] [--gait-a nat|v1] [--gait-b nat|v1] [--json OUT]
(--gait-*: the team's walking skill; default soccer.SCRIPTED_GAIT for L1-L3, v1 for the others)
Run in the simulator image from the sport directory (PYTHONPATH=.:<repo>). Prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
for p in (SPORT_DIR, os.path.dirname(os.path.dirname(SPORT_DIR))):
    if p not in sys.path:
        sys.path.insert(0, p)


def cam_latency(given=None) -> int:
    """The players' camera latency (sport.toml [observation] latency_steps), or the one given."""
    if given is not None:
        return int(given)
    import tomllib
    with open(os.path.join(SPORT_DIR, "sport.toml"), "rb") as f:
        return int(tomllib.load(f)["observation"]["latency_steps"])


def level(x):
    return int(x) if x.isdigit() else x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--half-s", type=float, default=None)
    ap.add_argument("--gait-a", default=None)
    ap.add_argument("--gait-b", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--latency", type=int, default=None,
                    help="the scripted teams' camera latency in steps (default: the players', sport.toml [observation] "
                         "latency_steps, as core/parity.py gives it in a match; soccer-rc-10: 2)")
    a = ap.parse_args(argv)
    if a.half_s:
        os.environ["SOCCER_HALF_S"] = str(a.half_s)
    import soccer as S
    t0 = time.time()
    lv = {"A": level(a.a), "B": level(a.b)}
    dflt = {t: S.SCRIPTED_GAIT if lv[t] in S.SCRIPTED_LEVELS else "v1" for t in "AB"}
    gait = {"A": a.gait_a or dflt["A"], "B": a.gait_b or dflt["B"]}
    w = S.World(seed=a.seed, first_kickoff=a.first, scripted=lv,
                nat_gait={t: "own" for t, g in gait.items() if g == "nat"})
    lat = cam_latency(a.latency)
    for c in w.coaches.values():                 # the levels see what a player sees, as late (core/parity.py)
        c.cam_latency = lat
    while not w.done:
        if w.stopped:
            w.resume()
            continue
        w.advance()
    st = w.stats
    out = {"a": a.a, "b": a.b, "seed": a.seed, "first": a.first, "scores": dict(w.score), "winner": w.winner,
           "end": w.end_reason, "pso": w.pso_score() if w.pso else None, "k": w.k,
           "falls": {t: sum(int(v.get("falls", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "penalties": {t: sum(int(v.get("penalties", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "touches": {t: sum(int(v.get("touches", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "kicks": {t: sum(int(v.get("kicks", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "kicks_cancelled": {t: sum(int(v.get("kicks_cancelled", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "gait": gait, "latency_steps": lat, "wall_s": round(time.time() - t0, 1)}
    print(json.dumps(out), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f)
    return out


if __name__ == "__main__":
    main()
