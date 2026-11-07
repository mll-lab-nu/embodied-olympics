"""tennis_g1's level calibration record (screen/levels_record.json) from in-process games (screen/duel.py, a seat's
timing on both robots: decisions every 2 control steps, the camera frames 6 steps old, in effect --latency steps
later: the trained players' own 2 steps since tennis_g1-6 (sim/platform_side.py LEVELS delay_steps; the seat's own
timing is 0), the ball flown on to that effect step (LEVELS ball_lead_steps = 2; at the decision step from the
core 0.5 migration until 2026-11-01); 1 step until tennis_g1-3, 2 (the world's D, the ball flown on 2) in
tennis_g1-4 / 5).

    python3 levels.py record GAME.json ...     compact the games (per point: server, winner, let, hits, the return
                                               of serve, each side's rally continuation) into the record + the table
    python3 levels.py table                    the pairwise table of the record

Per pair: decided points (a D9 let decides nothing) with the Wilson 95 % interval of the first's share, games (won by
each; a game that ended level, 10:10 or a level bound since tennis_g1-6, is counted as level, never as won), the
return of serve (the receiver's first shot lands in, of the good serves) and the rally continuation (of the
opponent's in-shots from hit 2 on, the fraction returned in; a shot whose point ended in a D9 let is censored).
Players (tennis_g1-11, the unified level rule of 2026-11-06): L1 = cam:rally_f1, L2 = cam:rally_f2b:noise=0.02,
L3 = truth:rally_c8:aim=0.1 (level 4 until tennis_g1-10); cam:rally_f3:aim=0.1 is the camera level 3 of tennis_g1-8..10
(dropped), named F3cam here; truth:rally_f3:aim=0.1 level 4 of tennis_g1-8/9 (screen/duel.py specs; up to tennis_g1-7
without noise / aim). Since tennis_g1-10 every player is placed at the service box's centre when it receives, with the
home rule (sim/court.py, trained/g1player.py); all with the S1C2 drop serve (sim/platform_side.py LEVELS)."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE / "levels_record.json"
NAMES = {"cam:rally_f1": "L1", "cam:rally_f2b:noise=0.02": "L2",                               # tennis_g1-8
         "truth:rally_c8:aim=0.1": "L3",                                       # tennis_g1-11 (level 4 in tennis_g1-10)
         "cam:rally_f3:aim=0.1": "F3cam",                         # the camera level 3 of tennis_g1-8..10 (dropped)
         "truth:rally_f3:aim=0.1": "L4 (to tennis_g1-9)",
         "cam:rally_f2b": "L2 (to tennis_g1-7)", "cam:rally_f3": "L3 (to tennis_g1-7)",
         "truth:rally_f3": "L4 (to tennis_g1-7)"}


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 3), round(c + h, 3)]


def outcomes(ev, half_w, half_l):
    out = []
    hits = [i for i, e in enumerate(ev) if e["kind"] == "hit"]
    for n, i in enumerate(hits):
        s = ev[i]["side"]
        res = "none"
        for e in ev[i + 1:]:
            if e["kind"] == "net":
                res = "net"
                break
            if e["kind"] == "bounce":
                y = e["y"] if s == "A" else -e["y"]
                res = "not_over" if y <= 0 else ("in" if abs(e["x"]) <= half_w and y <= half_l else "out")
                break
            if e["kind"] == "hit":
                res = "volleyed"
                break
        out.append((n + 1, s, res))
    return out


def compact(path) -> dict:
    d = json.loads(Path(path).read_text())
    sm = d["summary"]
    W, L = sm["venue"]["court_x"], sm["venue"]["court_y"]
    pts = []
    for p in d["points"]:
        sh = outcomes(p["events"], W, L)
        good = any(x["verdict"] == "good" for x in p["serves"])
        cont = {"A": [0, 0], "B": [0, 0]}
        for i, (n, side, res) in enumerate(sh):
            if n < 2 or res != "in":
                continue
            nxt = sh[i + 1] if i + 1 < len(sh) else None
            if nxt is None and p["let"]:
                continue
            o = "B" if side == "A" else "A"
            cont[o][0] += 1
            cont[o][1] += int(nxt is not None and nxt[2] == "in")
        pts.append({"server": p["server"], "winner": p["winner"], "let": bool(p["let"]), "hits": p["hits"],
                    "serve_good": good, "return_in": (any(x[0] == 2 and x[2] == "in" for x in sh) if good else None),
                    "cont": cont, "falls": p.get("falls") or []})
    return {"file": Path(path).name, "seed": d["args"]["seed"],
            "players": {s: sm["players"][s]["spec"] for s in ("A", "B")},
            "games": sm.get("games", []), "points": pts}


def table(games: list) -> list:
    P = defaultdict(lambda: defaultdict(int))
    for g in games:
        sp = {s: NAMES.get(g["players"][s], g["players"][s]) for s in ("A", "B")}
        if sp["A"] == sp["B"]:
            continue
        a, b = sorted(sp.values())
        X = P[(a, b)]
        for gg in g["games"]:
            if gg.get("winner") in ("A", "B"):
                X["games_" + sp[gg["winner"]]] += 1
            elif gg.get("level"):
                X["games_level"] += 1
        for p in g["points"]:
            X["points"] += 1
            if p["let"]:
                X["lets"] += 1
            elif p["winner"] in ("A", "B"):
                X["won_" + sp[p["winner"]]] += 1
            rcv = "B" if p["server"] == "A" else "A"
            if p["serve_good"]:
                X["retn_" + sp[rcv]] += 1
                X["ret_" + sp[rcv]] += int(bool(p["return_in"]))
            for s in ("A", "B"):
                X["contn_" + sp[s]] += p["cont"][s][0]
                X["cont_" + sp[s]] += p["cont"][s][1]
    out = []
    for (a, b), X in sorted(P.items()):
        dec = X["won_" + a] + X["won_" + b]
        out.append({"pair": [a, b], "points": X["points"], "lets": X["lets"], "decided": dec,
                    "won": {a: X["won_" + a], b: X["won_" + b]},
                    "share_first": round(X["won_" + a] / max(dec, 1), 3), "wilson95_first": wilson(X["won_" + a], dec),
                    "games": {a: X["games_" + a], b: X["games_" + b], "level": X["games_level"]},
                    "return_of_serve": {s: [X["ret_" + s], X["retn_" + s]] for s in (a, b)},
                    "rally_continuation": {s: [X["cont_" + s], X["contn_" + s]] for s in (a, b)}})
    return out


def main(argv):
    if argv[:1] == ["record"]:
        rec = json.loads(RECORD.read_text()) if RECORD.is_file() else {}
        rec["games"] = [compact(f) for f in argv[1:]]
        rec["table"] = table(rec["games"])
        RECORD.write_text(json.dumps(rec, indent=1) + "\n")
        argv = ["table"]
    if argv[:1] == ["table"]:
        for r in json.loads(RECORD.read_text())["table"]:
            a, b = r["pair"]
            print(f"{a} vs {b}: decided {r['decided']} ({r['won'][a]}-{r['won'][b]}, {a} {r['share_first']} "
                  f"{r['wilson95_first']}), lets {r['lets']}, games {r['games'][a]}-{r['games'][b]}, return "
                  f"{a} {r['return_of_serve'][a]} {b} {r['return_of_serve'][b]}, rally {a} {r['rally_continuation'][a]} "
                  f"{b} {r['rally_continuation'][b]}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
