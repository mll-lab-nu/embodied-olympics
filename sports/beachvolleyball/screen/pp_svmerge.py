"""Task 45: the practice player's serve recipes: the platform's (serves_brace_opt.json) and our own search's
(_out/sv/s*/sv_<case>.json, servefit_brace opt), every recipe of a case under its own key (case, case#2, ...).
    python3 sports/beachvolleyball/screen/pp_svmerge.py OUT.json   (from the checkout root; then servefit_brace.py table JOBS PP --src OUT.json -> practice_player/pp_serves.json)"""
import glob, json, sys
from pathlib import Path
SP = Path("sports/beachvolleyball")
have = json.loads((SP / "serves_brace_opt.json").read_text())
cases = {}
for k, v in have.items():
    cases.setdefault(k.split("#")[0], []).append(v)
for f in sorted(glob.glob("_out/sv/s*/sv_*.json")):
    for k, v in json.loads(Path(f).read_text()).items():
        cases.setdefault(k.split("#")[0], []).append(v)
out = {}
for c, vs in cases.items():
    seen = []
    for v in sorted(vs, key=lambda v: -v["score"]):
        if any(v["x"] == s["x"] for s in seen):
            continue
        seen.append(v)
        out[c if len(seen) == 1 else f"{c}#{len(seen)}"] = v
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print({c: len([k for k in out if k.split("#")[0] == c]) for c in cases})
