#!/usr/bin/env bash
# The legacy framework stays out of the new tasks (fw-v1, principle 6): every task under tasks/ (or the task directories given) that is neither listed in tasks/STALE (committed
# tasks not regenerated with the current generator) nor marked legacy = true in task.toml [metadata] (a skill-contract
# low task, tools/legacy/skill_gen.py) has no skill container (a skill / skill_<seat> service, environment/skill/), no
# RCB_SKILL_INLOOP_* in its compose file, no skill_in_loop in task.toml and no on-board controller section in its
# instruction: every action goes through /act. Usage: check-legacy-isolation.sh [tasks/<task-dir> ...]
root="$(cd "$(dirname "$0")/../.." && pwd)"
python3 - "$root" "$@" <<'PY'
import re, sys, pathlib
root = pathlib.Path(sys.argv[1])
tasks = [pathlib.Path(a) for a in sys.argv[2:]] or sorted(p for p in (root / "tasks").iterdir()
                                                          if p.is_dir() and "__" not in p.name
                                                          and not p.name.startswith("."))   # no variant, no dot-dir
stale_file = root / "tasks" / "STALE"
stale = set()
if stale_file.is_file():
    stale = {ln.split("#", 1)[0].strip() for ln in stale_file.read_text().splitlines()} - {""}
ONBOARD = ("on-board controller next to the simulator", "The skill in the loop", "your skill plays the match",
           "Low-level commands that bypass the skill are refused")
rc, n, skipped = 0, 0, {"stale": 0, "legacy": 0}
for t in tasks:
    toml = t / "task.toml"
    if not toml.is_file():
        continue
    if t.name in stale:
        skipped["stale"] += 1
        continue
    text = toml.read_text()
    if re.search(r'^legacy = true\s*$', text, re.M):
        skipped["legacy"] += 1
        continue
    n += 1
    bad = []
    compose = (t / "environment" / "docker-compose.yaml")
    c = compose.read_text() if compose.is_file() else ""
    bad += [f"skill container service {m}" for m in re.findall(r"^  (skill(?:_\w+)?):\s*$", c, re.M)]
    if "RCB_SKILL_INLOOP" in c:
        bad.append("RCB_SKILL_INLOOP_* in the compose file")
    if (t / "environment" / "skill").exists():
        bad.append("environment/skill/ (a skill container's image)")
    if re.search(r"^skill_in_loop = true", text, re.M):
        bad.append("task.toml skill_in_loop = true")
    ins = (t / "instruction.md").read_text() if (t / "instruction.md").is_file() else ""
    bad += [f"instruction: {x!r}" for x in ONBOARD if x in ins]
    for b in bad:
        print(f"FAIL [legacy isolation] {t.name}: {b} (a legacy task says legacy = true; a stale one is in tasks/STALE)")
        rc = 1
print(f"legacy isolation: {n} task(s) checked, {skipped['stale']} stale (tasks/STALE), {skipped['legacy']} legacy = true"
      + ("" if rc else ": no skill container, no on-board controller"))
sys.exit(rc)
PY
