#!/usr/bin/env bash
# task.toml: name matches folder, required metadata (the task protocol v1.0, the task taxonomy), deliverable dir, agent timeout cap.
t="$1"; python3 - "$t" "$(cd "$(dirname "$0")" && pwd)" <<'PY'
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
else:   # the cap: tools/ci/agent_cap.py (5 h + the preparation beyond 30 min; a sport's own cap with its reason in
        # tools/ci/agent_cap_exceptions.toml)
    sys.path.insert(0, sys.argv[2])
    from agent_cap import cap_for
    try:
        cap, reason = cap_for(t)
    except ValueError as e:
        fail(str(e)); cap, reason = None, None
    if cap is not None and d["agent"]["timeout_sec"] > cap:
        fail(f"[agent].timeout_sec > {cap / 3600:g}h cap " + (f"(the sport's exception: {reason})" if reason else
                                                              "(5 h + preparation beyond 30 min)"))
sys.exit(rc)
PY
