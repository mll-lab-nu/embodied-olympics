"""Host admission (fw_pattern_1020.md §3.0 ④ step 1, principle 5): before a Run is provisioned, the host must be quiet
enough that it carries the match's legal load: the 1-minute load average under a ceiling, and no process outside this
Run on the GPUs it will use. An official fixture also runs only on a host of the official roster.

The roster lives outside the repository (no machine names in the code): $EO_OFFICIAL_HOSTS (comma-separated host
names) or the file $EO_HOSTS_FILE (default ~/.config/eo/hosts.toml, `hosts = ["...", ...]`). The ceiling is
$EO_MAX_LOAD (default 40, the machine rule for the shared lab hosts).

The load and GPU checks are about the host that runs the match. A backend whose match runs elsewhere (a batch
scheduler's node, a remote machine; Backend.executes_here() false) is not held back by this machine's load: the
scheduler's allocation and the backend's pre-start check on the node cover the node, and the job controller records
the node's load at the start (status/node.json, load_1m). The record keeps this host's load for reference
(load_checked false).
"""
from __future__ import annotations

import os
import platform
import socket
import subprocess
from pathlib import Path

DEFAULT_MAX_LOAD = 40.0


def max_load() -> float:
    try:
        return float(os.environ.get("EO_MAX_LOAD", DEFAULT_MAX_LOAD))
    except ValueError:
        return DEFAULT_MAX_LOAD


def hostname() -> str:
    return socket.gethostname().split(".", 1)[0]


def official_hosts() -> set[str]:
    env = os.environ.get("EO_OFFICIAL_HOSTS")
    if env is not None:
        return {h.strip().split(".", 1)[0] for h in env.split(",") if h.strip()}
    f = Path(os.environ.get("EO_HOSTS_FILE") or Path.home() / ".config" / "eo" / "hosts.toml")
    if not f.is_file():
        return set()
    try:
        from .tasks import tomllib  # noqa: PLC0415
        return {h.split(".", 1)[0] for h in tomllib.loads(f.read_text()).get("hosts", [])}
    except Exception:  # noqa: BLE001  (an unreadable roster admits no official run)
        return set()


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def gpu_table() -> list[dict]:
    """[{"index", "uuid", "name"}] from nvidia-smi ([] without GPUs or the tool)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = [[x.strip() for x in line.split(",")] for line in out.strip().splitlines() if line.strip()]
    return [{"index": r[0], "uuid": r[1], "name": r[2]} for r in rows if len(r) >= 3]


def mig_table(text: str | None = None) -> list[dict]:
    """[{"gpu": index, "profile", "device", "uuid"}] of the MIG instances (`nvidia-smi -L`; [] without MIG, GPUs or
    the tool). A line "  MIG 2g.48gb+gfx Device  0: (UUID: MIG-...)" belongs to the "GPU i: ..." line above it."""
    import re  # noqa: PLC0415
    if text is None:
        try:
            text = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            return []
    out, gpu = [], None
    for line in (text or "").splitlines():
        g = re.match(r"\s*GPU\s+(\d+):", line)
        if g:
            gpu = g.group(1)
            continue
        m = re.match(r"\s*MIG\s+(\S+)\s+Device\s+(\d+):\s*\(UUID:\s*([^)]+)\)", line)
        if m and gpu is not None:
            out.append({"gpu": gpu, "profile": m.group(1), "device": m.group(2), "uuid": m.group(3).strip()})
    return out


def gpu_processes() -> dict[str, list[int]]:
    """{gpu index: [pid, ...]} of the compute processes on each GPU."""
    table = {g["uuid"]: g["index"] for g in gpu_table()}
    if not table:
        return {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    procs: dict[str, list[int]] = {i: [] for i in table.values()}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0] in table and parts[1].isdigit():
            procs[table[parts[0]]].append(int(parts[1]))
    return procs


def admit(gpus=(), official: bool = False, load: float | None = None, procs: dict | None = None,
          host: str | None = None, roster: set | None = None, executes_here: bool = True) -> dict:
    """The admission record: {"host", "load_1m", "gpu_busy", "decision": admit | defer | refuse, "max_load",
    "gpus", "gpu_processes", "official_host", "executes_here", "load_checked", "reasons"}. defer: try again later
    (load, a busy GPU); refuse: this host may not run it (an official fixture off the roster). executes_here false
    (the match runs on another host): this host's load and GPUs are recorded, not checked."""
    host = host or hostname()
    load = os.getloadavg()[0] if load is None else load
    if not executes_here:
        gpus = ()
    procs = gpu_processes() if procs is None and gpus else (procs or {})
    busy = {g: procs.get(str(g), []) for g in gpus if procs.get(str(g))}
    roster = official_hosts() if roster is None else roster
    reasons = []
    decision = "admit"
    if official and host not in roster:
        decision = "refuse"
        reasons.append(f"{host} is not an official run host ({sorted(roster) or 'no roster'})")
    if decision == "admit" and executes_here and load > max_load():
        decision = "defer"
        reasons.append(f"1-minute load {load:.1f} > {max_load():g}")
    if decision == "admit" and busy:
        decision = "defer"
        reasons.append(f"GPU(s) {sorted(busy)} carry processes outside this run: {busy}")
    return {"host": host, "load_1m": round(load, 2), "gpu_busy": bool(busy), "decision": decision,
            "max_load": max_load(), "gpus": list(gpus), "gpu_processes": {k: v for k, v in busy.items()},
            "official_host": host in roster, "executes_here": bool(executes_here), "load_checked": bool(executes_here),
            "reasons": reasons}


def schema_view(adm: dict) -> dict:
    """The eo-run/1 `admission` object."""
    return {k: adm[k] for k in ("host", "load_1m", "gpu_busy", "decision")}
