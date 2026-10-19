#!/usr/bin/env python3
"""Package-1 leak check (model-free; run against a live trial's seat container from the host):
    pkg1_leakcheck.py SEAT_CONTAINER
Inside the seat: no seed / salt in the environment, no sim mount (/srv, /data, /devgate), other seats' and internal
paths of the match service refused, `game spec` / `game status` without a seed, the practice sandbox without the
official opponent's policy (its levels, its planner) or the training ground's fixed scenes, and the practice service's
GET / without internal names. Prints one JSON object; reads no credential (the seat holds none)."""
import json
import subprocess
import sys

PROBE = r'''
import json, os, urllib.request, urllib.error
out = {}
out["env_seed_names"] = sorted(k for k in os.environ if any(x in k.upper() for x in ("SEED", "SALT")))
out["mounts_visible"] = {p: os.path.exists(p) for p in ("/srv", "/data", "/devgate", "/data/final.json")}
def get(url, data=None):
    try:
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:200]
    except Exception as e:
        return None, str(e)[:120]
seat = os.environ.get("SEAT", "A")
other = "B" if seat == "A" else "A"
out["other_seat_status"] = get(f"http://sim:8000/{other}/status")[0]
out["sim_root"] = get("http://sim:8000/")[0]
out["sim_internal_paths"] = {p: get(f"http://sim:8000/{seat}/{p}")[0] for p in ("final", "episode", "debug", "truth", "state")}
c, spec = get(f"http://sim:8000/{seat}/spec")
c2, st = get(f"http://sim:8000/{seat}/status")
out["spec_has_seed"] = '"seed"' in spec
out["status_has_seed"] = '"seed"' in st
bad = {}
for dp, dns, fns in os.walk("/opt/practice"):
    for fn in fns:
        p = os.path.join(dp, fn)
        if fn in ("drill_feeds.json", "opp_serves.json", "drill_scenarios.json", "builtin_players.py", "evaluator.py"):
            bad.setdefault("excluded_files_present", []).append(p)
        if fn.endswith(".py"):
            s = open(p, errors="replace").read()
            for pat in ("sigma_p=0.020", "def _decide(", "def plan_l3(", "def opponent_candidates(", '"seed": 7202', "reaction_s=0.35"):
                if pat in s:
                    bad.setdefault("policy_text", []).append([p, pat])
out["sandbox_leaks"] = bad
c3, root = get("http://practice:8100/")
out["practice_root_internal_names"] = [x for x in ("/srv", "RO_", "RCB_", "olympiad_review", "handoff", "core.practice") if x in root]
print(json.dumps(out))
'''

if __name__ == "__main__":
    c = sys.argv[1]
    r = subprocess.run(["docker", "exec", "-i", c, "python3", "-c", PROBE], capture_output=True, text=True, timeout=120)
    print(r.stdout.strip() or r.stderr[-500:])
