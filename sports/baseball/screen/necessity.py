"""Skill necessity for a value-type sport (docs/ARCHITECTURE.md §7 step 4, "skill necessity"): each of hooks.py's SKILLS
(the reference without one skill) against the REFERENCE on the same seeds, per level: the mean paired difference of
the point share with its 95 % bootstrap interval (tools/screen/gates.py's load and paired). A level passes when the
interval lies below 0, a skill when every level passes.    necessity.py DIR [--boot N]"""
import argparse
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "screen"))
import gates  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
H = gates.hooks_decl("baseball")
R = gates.load(Path(a.data))
rng = random.Random(0)
levels, ref = H["LEVELS"], H["REFERENCE"]
print("| without | " + " | ".join(f"L{lv}: difference [95 % CI]; wins" for lv in levels) + " | pass |")
print("|---|" + "---|" * (len(levels) + 1))
for v in H["SKILLS"]:
    cells, ok = [], True
    for lv in levels:
        x, r = R.get((v, lv), {}), R.get((ref, lv), {})
        d = gates.paired(r, x, a.boot, rng)
        ok &= d is not None and d["hi"] < 0
        cells.append(f"{gates.fmt_ci(d)}; {sum(w for _, w, _ in x.values())}/{len(x)}")
    print(f"| {v} | " + " | ".join(cells) + f" | {'yes' if ok else 'NO'} |")
