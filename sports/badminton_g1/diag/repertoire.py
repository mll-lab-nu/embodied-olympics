"""opp_serves.json, the scripted opponents' serve repertoire: the legal serves of the gate's serve sets (diag/gate.py
serves, a G1 server at its spot, right and left courts), each the act relative to the pelvis, the toss, its time.

    python diag/repertoire.py OUT.json SERVES.jsonl [SERVES.jsonl ...]
"""
import json
import sys

import court as C

out = []
for f in sys.argv[2:]:
    for line in open(f):
        r = json.loads(line)
        if not r.get("legal") or "act" not in r:
            continue
        land_y = abs(r["land"][1])
        out.append({"i": len(out), "right": bool(r.get("right", True)), "high": land_y > 0.6 * C.COURT.Y,
                    "act": r["act"], "land": [round(x, 3) for x in r["land"]], "head": r.get("head")})
open(sys.argv[1], "w").write(json.dumps(out, indent=0) + "\n")
print(len(out), "serves:", sum(x["right"] for x in out), "right,", sum(x["high"] for x in out), "high")
