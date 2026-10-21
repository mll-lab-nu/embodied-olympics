#!/usr/bin/env bash
# Core rule 1 (docs/framework_zh.md §9; fw_pattern_1020.md principle 8): the code that runs in core/ and framework/
# names no sport and no harness (decided 10-20: runtime code only). Sport names: every sports/<sport>/ and
# the names written apart ("table tennis", "air hockey", ...);
# harness names: the `harness` values of players/players.toml and the harness words below.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
python3 - "$root" <<'PY'
import re, sys, tomllib
from pathlib import Path
root = Path(sys.argv[1])
sports = {p.parent.name for p in root.glob("sports/*/sport.toml")}
words = set(sports)
for s in sports:                                       # tabletennis -> "table tennis", "table-tennis", "table_tennis"
    for a, b in (("table", "tennis"), ("air", "hockey"), ("disc", "golf")):
        if s == a + b:
            words |= {f"{a} {b}", f"{a}-{b}", f"{a}_{b}"}
plist = tomllib.loads((root / "players/players.toml").read_text()).get("player", [])
harness = {p["harness"] for p in plist if p.get("harness") not in (None, "builtin")}
words |= harness | {h.replace("-", " ") for h in harness} | {"claude", "codex", "gemini", "opencode", "aider", "cursor"}
pat = re.compile(r"(?<![A-Za-z])(" + "|".join(sorted(map(re.escape, words), key=len, reverse=True)) + r")(?![A-Za-z])", re.I)
bad = []
# Exempt by path: the packages' unit tests (framework/<package>/tests/: a test may exercise the framework on concrete
# tasks of the repository) and the Task package's plugin facts (framework/task/plugin_facts/<sport>.json, per-sport data
# read from the plugins until every sport declares it in its sport.toml; the directory goes away with that migration)
# and framework/skilleval/README.md (documentation whose worked examples are sports; the library's code is checked).
def exempt(p):
    rel = p.relative_to(root).parts
    return (rel[0] == "framework" and len(rel) > 2 and rel[2] == "tests") or rel[:3] == ("framework", "task", "plugin_facts") \
        or rel == ("framework", "skilleval", "README.md")
framework = [p for p in (root / "framework").rglob("*") if not exempt(p)]
for p in sorted([*(root / "core").rglob("*"), *framework]):
    if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".md", ".toml", ".json", ".txt", ""):
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            for m in pat.finditer(line):
                bad.append(f"{p.relative_to(root)}:{i}: {m.group(1)!r}")
for b in bad:
    print(f"FAIL [core purity] {b}")
print(f"core purity: {len(bad)} sport/harness name(s) in core/ and framework/ ({len(words)} names checked)")
sys.exit(1 if bad else 0)
PY
