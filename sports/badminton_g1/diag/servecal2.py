"""G1FIX D-g1fix-d (Chi 11-02: a real player has many serve types): the Engineer reference's serve repertoire,
widened and measured. In the match world (in process, the duel, joint layer) seat A serves each candidate (a stroke
option of rl/g1_serves.json: time scale x contact row, and the waist turned by `yaw` for the direction) REPS times
from one service court, with the serve's own per-serve scatter (engref SERVE_JITTER: the toss point, the contact
step); seat B stands still. Per candidate: legal share, landings, the shuttle right after each hit.

    python3 diag/servecal2.py --right 1 --cands "1.0,77,0.0;1.1,78,-0.2" --reps 6 --seed 1 --out c.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SPORT, "practice_player"))
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--right", type=int, default=1)
    ap.add_argument("--cands", required=True, help="scale,row,yaw;...")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np
    from core.episode import load_plugin
    from core.sport import MatchConfig, Refused
    sport = load_plugin(os.path.join(SPORT, "plugin.py"))
    import engref as E
    import builtin_players as BP
    tab = E.StrokeTable(os.path.join(SPORT, "practice_player", "rl", "g1_serves.json"))
    out = []
    for c in a.cands.split(";"):
        sc, row, yaw = c.split(",")
        sc, row, yaw = float(sc), int(row), float(yaw)
        o = next((x for x in tab.options if x["scale"] == sc and x["row"] == row), None)
        if o is None:
            continue
        reps = []
        for rep in range(a.reps):
            cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=1, first="A", slowdown=1,
                              action_level="low")
            m = sport.build(cfg)
            if not a.right:
                m.g.score[0] = 1
                m.g.legs.pop()
                m.g._start_point()
            layer = sport.action_layer("low")
            pl = E.EngReference(sport.spec(m.cfg, "A", m), "A", 1000 * a.seed + rep)
            pl.SERVE_AIM = "forced"
            pl.serve_option = lambda me, right, o=o, yaw=yaw: {**o, "land": None, "yaw": yaw}
            pending, hit, n0 = [], None, len(m.g.points)
            while m.k < 1200 and len(m.g.points) == n0:
                k = m.k
                for ek, body in [x for x in pending if x[0] <= k]:
                    try:
                        m.apply("A", layer.parse("A", body, m, None))
                    except Refused:
                        pass
                pending = [x for x in pending if x[0] > k]
                if k == 1:
                    m.apply("B", layer.parse("B", BP.stand_plan(m.observe("B")["robot"]["joints"]), m, None))
                if not pending:
                    body = pl.decide({**m.observe("A"), "step": k, "world": "running"})
                    if body is not None:
                        pending.append((k + 1, body))
                nsh = len(m.g.shots)
                m.step()
                if len(m.g.shots) > nsh and hit is None:
                    hit = {"pos": [round(float(x), 4) for x in m.g.sh.p], "v": [round(float(x), 4) for x in m.g.sh.v]}
            p = m.g.points[-1] if len(m.g.points) > n0 else None
            how = p["how"] if p else "no point"
            mm = re.search(r"x=([-\d.]+), y=([-\d.]+) in side (\d)", how)
            land = None
            if mm and "serve" in how:
                x, y, sd = float(mm.group(1)), float(mm.group(2)), mm.group(3)
                land = [x, y] if sd == "0" else [-x, -y]
            reps.append({"legal": bool(p and not p["how"].startswith(("serve_fault", "let"))),
                         "land": land, "hit": hit, "how": how[:80]})
        out.append({"right": bool(a.right), "scale": sc, "row": row, "yaw": yaw, "reps": reps})
        print(json.dumps({k: out[-1][k] for k in ("right", "scale", "row", "yaw")}),
              sum(r["legal"] for r in reps), len(reps), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
