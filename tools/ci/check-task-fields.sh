#!/usr/bin/env bash
# task.toml: name matches folder, required metadata (docs/PROTOCOL.md §2.3, docs/TAXONOMY.md), deliverable dir, agent timeout cap.
t="$1"; python3 - "$t" <<'PY'
import sys, tomllib, pathlib
t = pathlib.Path(sys.argv[1]); d = tomllib.load(open(t / "task.toml", "rb")); rc = 0
def fail(m):
    global rc; print(f"FAIL {t}: {m}"); rc = 1
if d.get("task", {}).get("name") != f"robot-coding-bench/{t.name}": fail("[task].name must be robot-coding-bench/<folder>")
m = d.get("metadata", {})
for k in ["author_name", "task_type", "simulator", "robot", "family", "expert_time_estimate_hours"]:
    if k not in m: fail(f"[metadata].{k} missing")
if m.get("task_type") not in ("trajectory", "policy"): fail("task_type must be trajectory|policy")
# Protocol v1.0 (§2.2, §2.3): the directory ends in -privileged or -standard and `mode` says the same; no `tier`.
suffix = t.name.rsplit("-", 1)[-1]
if suffix not in ("privileged", "standard"): fail("directory name must end in -privileged or -standard")
if m.get("mode") not in ("privileged", "standard"): fail("[metadata].mode must be privileged|standard")
elif m["mode"] != suffix: fail(f"[metadata].mode = {m['mode']!r} but the directory ends in -{suffix}")
if "tier" in m: fail("[metadata].tier was removed in protocol v1.0 (use mode)")
if "/app/output/" not in d.get("artifacts", []): fail('top-level artifacts must include "/app/output/"')
if not d.get("agent", {}).get("timeout_sec"): fail("[agent].timeout_sec required")
else:   # 5 h since 2026-10-19 (soccer_hsl: a full 2 x 10 min match at x10 took 3.9 h of the former 4 h) with the usual
        # 30 min of preparation; a task with a longer one (taskspec.json timing.prepare_s, e.g. soccer_hsl's Engineer
        # standard: 2 h, Chi 10-29 / 10-30) gets the difference on top
    import json
    ts = t / "taskspec.json"
    prep = float(((json.loads(ts.read_text()) if ts.is_file() else {}).get("timing") or {}).get("prepare_s") or 0)
    cap = 18000 + max(0.0, prep - 1800)
    if d["agent"]["timeout_sec"] > cap: fail(f"[agent].timeout_sec > {cap / 3600:g}h cap (5 h + preparation beyond 30 min)")
sys.exit(rc)
PY
