"""opp_serves.json, the reference opponent's serve repertoire: the legal serves of the gate's serve sets (diag/gate.py
serves, a G1 server at its spot, right and left courts), each the act relative to the pelvis, the toss, its time, the
court's scale and spots it was served on (opponent.plan_serve takes those of the match's court).

    python diag/repertoire.py OUT.json SERVES.jsonl [SERVES.jsonl ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import court as C  # noqa: E402

out = []
for f in sys.argv[2:]:
    for line in open(f):
        r = json.loads(line)
        if not r.get("legal") or "act" not in r:
            continue
        court = C.Court(r.get("scale", C.SCALE))
        land_y = abs(r["land"][1])
        out.append({"i": len(out), "scale": court.scale, "spots": r.get("spots", court.spots),
                    "right": bool(r.get("right", True)), "high": land_y > 0.6 * court.Y,
                    "act": r["act"], "land": [round(x, 3) for x in r["land"]], "head": r.get("head")})
open(sys.argv[1], "w").write(json.dumps(out, indent=0) + "\n")
print(len(out), "serves:", sum(x["right"] for x in out), "right,", sum(x["high"] for x in out), "high")
