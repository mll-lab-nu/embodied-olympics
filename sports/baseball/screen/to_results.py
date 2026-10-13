"""screen/run_matches.py's match files (OUT/<player>_L<level>_s<seed>.json) as tools/screen's results
(DIR/runs/<variant>/L<level>_s<seed>/result.json, read by tools/screen/gates.py).    to_results.py DIR OUT [OUT ...]"""
import glob
import json
import os
import sys

out, ins = sys.argv[1], sys.argv[2:]
n = 0
for d in ins:
    for f in sorted(glob.glob(os.path.join(d, "*_L*_s*.json"))):
        r = json.load(open(f))
        a, b = r["scores"]["A"], r["scores"]["opponent"]
        res = {"sport": "baseball", "variant": r["player"], "format": "single", "level": r["level"], "seed": r["seed"],
               "scores": {"A": a, "opponent": b}, "winner": r["winner"], "finished": True,
               "summary": {"won": r["winner"] == "A", "point_share": a / (a + b) if a + b else 0.0,
                           "pitches": r["pitches"]}}
        p = os.path.join(out, "runs", r["player"], f"L{r['level']}_s{r['seed']}")
        os.makedirs(p, exist_ok=True)
        with open(os.path.join(p, "result.json"), "w") as fh:
            json.dump(res, fh)
        n += 1
print(n, "results")
