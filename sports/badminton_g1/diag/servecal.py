"""G1ENG round 2: the serve repertoire, measured. In the match world (in process, the duel, joint layer) seat A serves
every stroke option of rl/g1_serves.json from both service courts (the reference's own serve: the stiff stance, the
toss above the option's head position, the stroke timed to the toss); seat B does nothing. Each serve's landing (or
fault) is recorded; engref.serve_option then picks from measured landings instead of the impact model.

    python3 diag/servecal.py --out rl/g1_serves_measured.json [--rows 2]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SPORT, "practice_player"))   # the Engineer reference (G1FIX 11-02)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=2, help="contact rows within +-rows of each scale's contact row")
    ap.add_argument("--court-scale", type=float, default=None, help="another court size (x the BWF court; 0.4 now)")
    a = ap.parse_args()
    import numpy as np
    from core.episode import load_plugin
    from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused
    sport = load_plugin(os.path.join(SPORT, "plugin.py"))
    if a.court_scale:                                # a rule study: the court (and its spots) at another scale
        import court as CC
        CC.COURT = CC.Court(a.court_scale)
    import engref as E
    import builtin_players as BP
    tab = E.StrokeTable(os.path.join(SPORT, "rl", "g1_serves.json"))
    opts = [o for o in tab.options if abs(o["row"] - o["crow"]) <= a.rows and o["rel"][2] <= 1.10]
    results = []
    opts = [None] + opts                             # None: the joint reference's canned serve
    for court_right in (True, False):
        for o in opts:
            cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=1, first="A", slowdown=1,
                              action_level="low")
            m = sport.build(cfg)
            if not court_right:                      # the left court: the server's score odd
                m.g.score[0] = 1
                m.g.legs.pop()
                m.g._start_point()
            layer = sport.action_layer("low")
            spec = sport.spec(m.cfg, "A", m)
            pl = E.EngReference(spec, "A", 1)
            if o is not None:
                pl.SERVE_AIM = "forced"
                pl.serve_option = lambda me, right, o=o: {**o, "land": None}
            pending = []
            hit = None
            n0 = len(m.g.points)
            while m.k < 1200 and len(m.g.points) == n0:
                k = m.k
                for ek, body in [x for x in pending if x[0] <= k]:
                    try:
                        m.apply("A", layer.parse("A", body, m, None))
                    except Refused:
                        pass
                pending = [x for x in pending if x[0] > k]
                if k == 1:                               # the receiver stands still (stiff), it never plays
                    rb = m.observe("B")["robot"]
                    m.apply("B", layer.parse("B", BP.stand_plan(rb["joints"]), m, None))
                if not pending:
                    st = {**m.observe("A"), "step": k, "world": "running"}
                    body = pl.decide(st)
                    if body is not None:
                        pending.append((k + 1, body))
                nsh = len(m.g.shots)
                m.step()
                if len(m.g.shots) > nsh and hit is None:          # the serve's hit: the shuttle right after it
                    hit = {"pos": [round(float(x), 4) for x in m.g.sh.p], "v": [round(float(x), 4) for x in m.g.sh.v],
                           "k": int(m.k)}
            p = m.g.points[-1] if len(m.g.points) > n0 else None
            how = p["how"] if p else "no point"
            mm = re.search(r"x=([-\d.]+), y=([-\d.]+) in side (\d)", how)
            land = None
            if mm and "serve" in how:
                x, y, sd = float(mm.group(1)), float(mm.group(2)), mm.group(3)
                land = [x, y] if sd == "0" else [-x, -y]          # the server's (A's) frame
            results.append({"right": court_right, "scale": None if o is None else o["scale"],
                            "row": None if o is None else o["row"], "land": land, "hit": hit,
                            "legal": bool(p and not p["how"].startswith("serve_fault")), "how": how[:100]})
            print(json.dumps(results[-1]), flush=True)
    json.dump({"schema": "g1serves-measured/1", "serves": results}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
