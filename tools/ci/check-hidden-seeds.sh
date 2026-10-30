#!/usr/bin/env bash
# Hidden official seeds (core 0.2.14, core/seeds.py, tools/seeds.py; docs/framework_zh.md §6.4): no private seed set in
# the repository (any JSON file of the private schema fails, wherever it is), and every sport that registers a set
# (sport.toml [official.hidden_seeds]) has public commitments (sports/<sport>/seed_commitments.json) that hash to the
# registered sha256 and count; every calibration set's registration (sports/<sport>/calibration_commitments.json)
# hashes to its sha256 and count. A private set is recognised by its schema family, every version ("ro-hidden-seeds-private/1",
# "/2", later ones): the family comes from core/seeds.py PRIVATE, so a format bump there cannot slip past this check.
#   check-hidden-seeds.sh [DIR]     DIR: the git work tree to scan (default: this repository; tools/ci/test_hidden_seeds.py)
set -uo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
root="${1:-$repo}"
python3 - "$root" "$repo" <<'PY'
import importlib.util, json, subprocess, sys
from pathlib import Path
root, repo = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("ro_core_seeds", repo / "core/seeds.py")   # standard library only
seeds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seeds)
family = seeds.PRIVATE.rsplit("/", 1)[0] + "/"      # "ro-hidden-seeds-private/": any version of the private schema
bad = []
files = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"], capture_output=True,
                       text=True).stdout.split()
for f in files:
    p = root / f
    if p.suffix == ".json" and p.is_file() and p.stat().st_size < 50_000_000:
        try:
            schema = json.loads(p.read_text(errors="replace")).get("schema")
            if isinstance(schema, str) and schema.startswith(family):
                bad.append(f"{f}: a private seed set ({schema}; keep it outside the repository: tools/seeds.py)")
        except (ValueError, AttributeError):
            pass
n = 0
for t in sorted(root.glob("sports/*/sport.toml")):
    if "[official.hidden_seeds]" in t.read_text():
        n += 1
        r = subprocess.run([sys.executable, str(root / "tools/seeds.py"), "show", t.parent.name], capture_output=True,
                           text=True)
        if r.returncode != 0:
            bad.append(f"sports/{t.parent.name}: {r.stderr.strip()[-300:]}")
c = 0
for f in sorted(root.glob("sports/*/calibration_commitments.json")):   # a calibration set's registration (tools/seeds.py)
    c += 1
    r = subprocess.run([sys.executable, str(root / "tools/seeds.py"), "show", f.parent.name, "--pool", "calibration"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        bad.append(f"sports/{f.parent.name}/calibration_commitments.json: {r.stderr.strip()[-300:]}")
for b in bad:
    print(f"FAIL [hidden seeds] {b}")
print(f"hidden seeds: {n} sport(s) with a registered set, {c} with a calibration set, {len(bad)} problem(s)")
sys.exit(1 if bad else 0)
PY
