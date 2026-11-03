"""G1PPTWIN: aggregate diag/pptwin_games.py outputs. A shot is a legal return when the point did not end on its own
fault right after it (net, out, own half, body: the referee's `fault` is its side) - every shot but the point's last,
and the last when its side won the point.

    python3 diag/pptwin_agg.py DIR_OR_GLOB... [--pair OTHER_DIR]   -> JSON on stdout

Per practice player (robot B, side 1): receive rate (A's legal serves B returned legally), third-stroke rate (B served,
A returned legally: B's third shot legal), later strokes (B's 5th, 7th ... given the chance), legal returns of B per
point, B's point share, games, falls, the farthest pelvis towards the net. --pair: paired point-share difference
over common seeds (this minus OTHER).
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys


def load(paths):
    out = {}
    for p in paths:
        fs = []
        for q in sorted(glob.glob(p)):
            fs += sorted(glob.glob(os.path.join(q, "*.json"))) if os.path.isdir(q) else [q]
        for f in fs:
            try:
                d = json.load(open(f))
            except Exception:  # noqa: BLE001
                continue
            if "results" in d:
                out[(d["args"]["seed"], os.path.basename(f))] = d
    return out


def legal(pt, i):
    ss = pt["shots"]
    s = ss[i]
    if i < len(ss) - 1:
        return True
    return pt.get("winner") == s["side"] and pt.get("fault") != s["side"]


def stats(runs, side=1):
    o = 1 - side
    c = {"points": 0, "won": 0, "recv_n": 0, "recv_ok": 0, "third_n": 0, "third_ok": 0, "later_n": 0, "later_ok": 0,
         "returns": 0, "games": 0, "games_won": 0, "falls": 0, "max_y": -9.0, "serve_pts": 0, "serve_won": 0,
         "aces_against": 0, "ctl_ms_p99": 0.0}
    for d in runs.values():
        c["games"] += 1
        c["games_won"] += int(d.get("winner") == side)
        c["falls"] += int((d.get("falls") or [0, 0])[side])
        c["max_y"] = max(c["max_y"], float((d.get("max_pelvis_y") or [-9, -9])[side]))
        t = d.get("pp_timing") or {}
        c["ctl_ms_p99"] = max(c["ctl_ms_p99"], float(t.get("ctl_ms_p99") or 0.0))
        for pt in d["results"]:
            if pt.get("let") or pt.get("winner") is None:
                continue
            c["points"] += 1
            c["won"] += int(pt["winner"] == side)
            ss = pt["shots"]
            srv = pt.get("server")
            if srv == side:
                c["serve_pts"] += 1
                c["serve_won"] += int(pt["winner"] == side)
            for i, s in enumerate(ss):
                if s["side"] == side and i > 0:
                    c["returns"] += int(legal(pt, i))
            # receive: the other served legally (its serve not the point's fault)
            if srv == o and ss and ss[0]["side"] == o and (len(ss) > 1 or pt.get("fault") != o):
                c["recv_n"] += 1
                ok = len(ss) > 1 and ss[1]["side"] == side and legal(pt, 1)
                c["recv_ok"] += int(ok)
                c["aces_against"] += int(len(ss) == 1)
            # the third stroke: it served, the other returned legally
            if srv == side and len(ss) >= 2 and ss[0]["side"] == side and legal(pt, 1):
                c["third_n"] += 1
                c["third_ok"] += int(len(ss) > 2 and legal(pt, 2))
            # later (B's 4th shot of the rally on: index >= 3): A's legal shot j, B's chance j + 1
            for j in range(len(ss)):
                if j + 1 >= 3 and ss[j]["side"] == o and legal(pt, j):
                    c["later_n"] += 1
                    c["later_ok"] += int(j + 1 < len(ss) and legal(pt, j + 1))
    f = lambda a, b: round(c[a] / c[b], 4) if c[b] else None  # noqa: E731
    return {**c, "share": f("won", "points"), "recv": f("recv_ok", "recv_n"), "third": f("third_ok", "third_n"),
            "later": f("later_ok", "later_n"), "returns_per_point": f("returns", "points"),
            "recv_ci": wilson(c["recv_ok"], c["recv_n"]), "third_ci": wilson(c["third_ok"], c["third_n"])}


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def per_seed_share(runs, side=1):
    out = {}
    for (seed, _), d in runs.items():
        pts = [p for p in d["results"] if not p.get("let") and p.get("winner") is not None]
        if pts:
            out[seed] = sum(p["winner"] == side for p in pts) / len(pts)
    return out


def paired(a, b, side=1):
    sa, sb = per_seed_share(a, side), per_seed_share(b, side)
    common = sorted(set(sa) & set(sb))
    if not common:
        return None
    d = [sa[s] - sb[s] for s in common]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    return {"n": len(d), "diff": round(m, 4), "se": round(sd / math.sqrt(len(d)), 4)}


if __name__ == "__main__":
    args = sys.argv[1:]
    other = None
    if "--pair" in args:
        i = args.index("--pair")
        other = args[i + 1]
        args = args[:i] + args[i + 2:]
    R = load(args)
    res = {"B": stats(R, 1), "A": stats(R, 0)}
    if other:
        res["paired_B_share"] = paired(R, load([other]), 1)
    print(json.dumps(res, indent=1))
