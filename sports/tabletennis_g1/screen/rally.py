"""Rally screen (G1 vs G1 in the sport's world): both sides driven by the platform opponent's logic (sim/opponent.py,
a peer: the same robot, joint interface, reaction delay 1, striker at 50 Hz) at levels LA / LB, in the 1 ms CPU world
with the referee of format duel. Per point: the rally length (paddle hits, the service included), how it ended, falls;
per ball: who struck it, a service or a rally ball, its state 30 ms after the strike in the receiver's frame (the B9
"tip": the rally-ball distribution), whether it was good (the next table contact on the receiver's half; a service:
the server's court, then the receiver's) and whether the receiver returned it.

    cd sports/tabletennis_g1; python screen/rally.py PART NPARTS OUT.json
    env: PAIRS (3v3; "LAvLB", comma separated), NSEEDS (8), SEED0 (1), LV_A / LV_B (JSON overrides of the levels,
         e.g. '{"planner": "rule"}'), MAXK (60000 control steps per match)
    python screen/rally.py --summary OUT.json [...]
"""
import json
import os
import sys
import time

sys.path.insert(0, "sim")
import numpy as np  # noqa: E402

import g1duel as GD  # noqa: E402
import g1world as GW  # noqa: E402
import opponent as OP  # noqa: E402

TIP_STEPS = 3                       # the tip: 30 ms after the strike (B9's LEAD)


class Rec:
    """Listens to the referee's contact events; one record per paddle strike."""

    def __init__(self, g):
        self.g = g
        self.balls = []
        self.pending = []
        self.traj = {}
        self.players = {}

    def heard(self, ev):
        kind = ev["kind"]
        g = self.g
        if kind.startswith("paddle_"):
            side = kind[-1]
            prev = self.balls[-1] if self.balls else None
            serve = bool(g.rs["serve_phase"]) and g.rs["server"] == side and (prev is None or prev["point"] != g.rs["point"])
            b = {"point": g.rs["point"], "side": side, "k": int(ev["k"]), "serve": serve, "after": [], "tip": None,
                 "pos": [round(x, 4) for x in ev["pos"]]}
            pl = self.players.get(side)
            sh = pl.shots[-1] if pl is not None and pl.shots else None
            if sh is not None and "ball" in sh and not serve and sh["k_strike"] > int(ev["k"]) - 60:
                own = GW.own(side, np.asarray(ev["pos"], float))
                b["stroke"] = dict(dk=int(ev["k"]) - sh["k_strike"], plan=sh["plan"], est=sh.get("est"),
                                   err=np.round(own - np.asarray(sh["ball"]), 3).tolist(), aim=sh.get("aim"),
                                   vy=sh.get("vy"), post=sh.get("post"))
                st = g.W.robots[side].state(g.d)       # the blade at the contact against the command
                if "v" in sh:
                    b["stroke"].update(v_cmd=sh["v"], n_cmd=sh["n"], p_cmd=sh["p"],
                                       v_act=np.round(st["paddle_vel"], 3).tolist(),
                                       n_act=np.round(st["paddle_normal"], 3).tolist(),
                                       p_act=np.round(st["paddle_pos"], 3).tolist())
            self.balls.append(b)
            self.pending.append(b)
        elif self.balls and self.balls[-1]["point"] == g.rs["point"]:
            last = self.balls[-1]
            last["after"].append(kind)
            if kind.startswith("table_") and not last["serve"] and "land" not in last:
                last["land"] = GW.own(last["side"], np.asarray(ev["pos"], float))[:2].round(3).tolist()

    def tick(self, k):
        if self.g.rs["state"] == "live":
            d = self.g.d
            self.traj[k] = (d.qpos[0:3].copy(), {s: d.site_xpos[r.site].copy() for s, r in self.g.W.robots.items()})
        for b in list(self.pending):
            if k >= b["k"] + TIP_STEPS:
                rcv = GW.OTHER[b["side"]]
                p, v, w = self.g.W.ball()
                b["tip"] = [GW.own(rcv, p).round(4).tolist(), GW.own(rcv, v).round(4).tolist(),
                            GW.own(rcv, w).round(3).tolist()]
                self.pending.remove(b)


def good(b):
    rcv = GW.OTHER[b["side"]]
    tabs = [k for k in b["after"] if k.startswith("table_") or k == "floor" or k.startswith("robot_")
            or k.startswith("paddle_")]
    if b["serve"]:
        return len(tabs) >= 2 and tabs[0] == f"table_{b['side']}" and tabs[1] == f"table_{rcv}"
    return bool(tabs) and tabs[0] == f"table_{rcv}"


def run(la, lb, seed, first, lv_a=None, lv_b=None, maxk=60000, external_b=False):
    """external_b: B is not the game's platform opponent but a second external player driven by this loop (the
    same call order for both sides: a symmetry check of the harness)."""
    g = GD.Game(seed=seed, first=first, opponent_level=None if external_b else lb, opponent_lv=lv_b)
    if external_b:
        swap = os.environ.get("SEED_SWAP") == "1"
        Bx = OP.Opponent(g, "B", lb, seed + 1000 if swap else seed, lv=lv_b)
        g.listeners.append(Bx)
        g.opp_ext = Bx
    A = OP.Opponent(g, "A", la, seed if (external_b and os.environ.get("SEED_SWAP") == "1") else seed + 1000,
                    lv=lv_a)
    g.listeners.append(A)
    R = Rec(g)
    g.listeners.append(R)
    orig = g._apply_reset

    def reset(orig=orig, A=A, g=g):
        orig()
        A.new_point(g.k)
        if external_b:
            g.opp_ext.new_point(g.k)
    g._apply_reset = reset
    opp = g.opp_ext if external_b else g.opp
    R.players = {"A": A, "B": opp}
    t0 = time.time()
    while not g.done and g.k < maxk:
        if external_b:
            opp.control(g.k)
        A.control(g.k)
        g.step()
        R.tick(g.k)
        if g.review_due:
            g.review_done()
    balls = R.balls
    for i, b in enumerate(balls):
        b["good"] = good(b)
        nxt = balls[i + 1] if i + 1 < len(balls) and balls[i + 1]["point"] == b["point"] else None
        b["returned"] = bool(b["good"] and nxt is not None and nxt["side"] != b["side"] and good(nxt))
        b.pop("after")
    shots = []
    for s, o in (("A", A), ("B", opp)):
        for sh in o.shots:
            if "ball" not in sh:
                continue
            tr = R.traj.get(sh["k_strike"])
            row = dict(side=s, k=sh["k"], k_strike=sh["k_strike"], plan=sh["plan"])
            if tr is not None:
                ball, blade = GW.own(s, tr[0]), GW.own(s, tr[1][s])
                row.update(ball_err=round(float(np.linalg.norm(ball - np.array(sh["ball"]))), 4),
                           blade_err=round(float(np.linalg.norm(blade - np.array(sh["p"]))), 4),
                           ball=sh["ball"], ball_true=ball.round(3).tolist())
            shots.append(row)
    pts = [{k: p[k] for k in ("point", "winner", "how", "hits", "server", "let")} for p in g.points]
    return dict(la=la, lb=lb, seed=seed, first=first, winner=g.winner, score=g.score, steps=g.k,
                wall=round(time.time() - t0, 1), points=pts, balls=balls, shots=shots,
                falls={s: g.W.robots[s].falls for s in "AB"}, reflexes={s: g.W.robots[s].n_reflex for s in "AB"},
                selfcol={s: g.W.robots[s].selfcol_events for s in "AB"},
                decide_ms={s: getattr(o, "decide_ms", []) for s, o in (("A", A), ("B", opp))})


def summary(files):
    R = []
    for f in files:
        R += json.load(open(f))
    by = {}
    for r in R:
        by.setdefault((r["la"], r["lb"]), []).append(r)
    for (la, lb), rs in sorted(by.items()):
        pts = [p for r in rs for p in r["points"] if not p["let"]]
        balls = [b for r in rs for b in r["balls"]]
        srv_good = [b for b in balls if b["serve"] and b["good"]]
        ral_good = [b for b in balls if not b["serve"] and b["good"]]
        hits = np.array([p["hits"] for p in pts])
        wins = sum(r["winner"] == "A" for r in rs)
        rally_pts = [p["hits"] for p in pts if p["hits"] >= 1]
        print(f"A L{la} vs B L{lb}: {len(rs)} matches, A wins {wins}; points {len(pts)} "
              f"(A {sum(p['winner'] == 'A' for p in pts)}); mean hits/point {hits.mean():.2f} "
              f"(points with a good service: {np.mean([p['hits'] for p in pts if p['hits'] >= 1]) if rally_pts else 0:.2f}); "
              f"hits >= 3: {np.mean(hits >= 3):.2f}, >= 5: {np.mean(hits >= 5):.2f}, max {hits.max()}")
        for s in "AB":
            sg = [b for b in srv_good if b["side"] != s]
            rg = [b for b in ral_good if b["side"] != s]
            print(f"   {s} returns: services {sum(b['returned'] for b in sg)}/{len(sg)} = "
                  f"{100 * np.mean([b['returned'] for b in sg]) if sg else 0:.1f} %, rally balls "
                  f"{sum(b['returned'] for b in rg)}/{len(rg)} = {100 * np.mean([b['returned'] for b in rg]) if rg else 0:.1f} %"
                  f"; falls {sum(r['falls'][s] for r in rs)}, reflexes {sum(r['reflexes'][s] for r in rs)}")
        for s in "AB":
            st = [b["stroke"] for b in balls if b["side"] == s and "stroke" in b]
            if st:
                e = np.array([x["err"] for x in st])
                dk = np.array([x["dk"] for x in st])
                print(f"   {s} strokes {len(st)}: contact - plan dk median {np.median(dk):.0f} steps (10-90 % "
                      f"{np.percentile(dk, 10):.0f}..{np.percentile(dk, 90):.0f}); ball at contact - predicted: mean "
                      f"{e.mean(0).round(3).tolist()} rms {np.sqrt((e ** 2).mean(0)).round(3).tolist()}")
            pl = [(b["land"], b["stroke"]["aim"]) for b in balls if b["side"] == s and b["good"] and "land" in b
                  and "stroke" in b and b["stroke"].get("aim")]
            if pl:
                d = np.array([np.subtract(a, b) for a, b in pl])
                print(f"   {s} placement of good shots ({len(pl)}): landing - aim mean {d.mean(0).round(3).tolist()}, "
                      f"rms {np.sqrt((d ** 2).mean(0)).round(3).tolist()}")
        hows = {}
        for p in pts:
            h = p["how"].replace("A", "X").replace("B", "X")[:48]
            hows[h] = hows.get(h, 0) + 1
        print("   ends:", sorted(hows.items(), key=lambda x: -x[1])[:8])


def main(argv):
    if argv[0] == "--summary":
        return summary(argv[1:])
    part, nparts, out = int(argv[0]), int(argv[1]), argv[2]
    pairs = [tuple(int(x) for x in p.split("v")) for p in os.environ.get("PAIRS", "3v3").split(",")]
    s0 = int(os.environ.get("SEED0", "1"))
    seeds = range(s0, s0 + int(os.environ.get("NSEEDS", "8")))
    lv_a = json.loads(os.environ["LV_A"]) if os.environ.get("LV_A") else None
    lv_b = json.loads(os.environ["LV_B"]) if os.environ.get("LV_B") else None
    jobs = [(a, b, s, f) for (a, b) in pairs for s in seeds for f in "AB"][part::nparts]
    rows = []
    for la, lb, seed, first in jobs:
        rows.append(run(la, lb, seed, first, lv_a, lv_b, int(os.environ.get("MAXK", "60000")),
                        os.environ.get("EXTERNAL_B") == "1"))
        r = rows[-1]
        print(la, lb, seed, first, r["winner"], r["score"], [p["hits"] for p in r["points"]], r["wall"], flush=True)
        json.dump(rows, open(out, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
