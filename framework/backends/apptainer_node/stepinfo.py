#!/usr/bin/env python3
"""What one job step of an apptainer match really got, read from inside the step before its containers start: the
CPUs it may run on (the kernel's affinity list and the cgroup cpuset), its memory limit and its pid limit (the
smallest along its cgroup path: a Slurm step's limit sits on the step, its task in a child group), the node.

    stepinfo.py  ->  one JSON object on stdout

Standard library only, Python >= 3.6 (a cluster node's system Python).
"""
import json
import os
import socket


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, IOError):
        return None


def cgroups():
    """{controller: path} of this process (v1: one line per hierarchy; v2: the unified line under "")."""
    out = {}
    for line in (read("/proc/self/cgroup") or "").splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        for c in (parts[1].split(",") if parts[1] else [""]):
            out[c] = parts[2]
    return out


def walk(base, path, name):
    """The values of `name` from the process's own group up to the root."""
    vals = []
    p = path
    while True:
        v = read(os.path.join(base, p.lstrip("/"), name))
        if v is not None:
            vals.append(v)
        if p in ("/", ""):
            break
        p = os.path.dirname(p)
    return vals


def smallest(vals):
    nums = []
    for v in vals:
        try:
            nums.append(int(v))
        except ValueError:
            pass                             # "max": no limit at that level
    big = 1 << 60
    nums = [n for n in nums if n < big]
    return min(nums) if nums else None


def gpus():
    """The GPUs this step may use: the scheduler's variables and nvidia-smi's view from inside the step (a cgroup
    that allows only the step's devices lists only them); None without nvidia-smi."""
    env = {k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS", "GPU_DEVICE_ORDINAL")
           if os.environ.get(k) is not None}
    try:
        import subprocess
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total",
                            "--format=csv,noheader"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=60)
    except (OSError, ValueError, Exception):  # noqa: BLE001  (no nvidia-smi on a CPU node)
        return {"env": env, "devices": None} if env else None
    devs = []
    for line in p.stdout.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 5:
            devs.append({"index": f[0], "uuid": f[1], "name": f[2], "driver": f[3], "memory": f[4]})
    vis = env.get("CUDA_VISIBLE_DEVICES")
    if vis not in (None, "") and devs and len(devs) > 1:   # without a device cgroup: the visible ones
        want = vis.split(",")
        devs = [d for d in devs if d["index"] in want or d["uuid"] in want] or devs
    return {"env": env, "devices": devs, "rc": p.returncode}


def main():
    status = dict(line.split(":", 1) for line in (read("/proc/self/status") or "").splitlines() if ":" in line)
    cg = cgroups()
    out = {"host": socket.gethostname(), "pid": os.getpid(),
           "cpus_allowed": status.get("Cpus_allowed_list", "").strip(),
           "nproc": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "cgroup": cg, "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_CPUS_ON_NODE",
                                                                   "SLURM_JOB_CPUS_PER_NODE", "SLURMD_NODENAME")
                                   if os.environ.get(k)}}
    if "" in cg and os.path.exists("/sys/fs/cgroup/cgroup.controllers"):          # cgroup v2
        p = cg[""]
        out["cgroup_version"] = 2
        out["cpuset"] = (walk("/sys/fs/cgroup", p, "cpuset.cpus.effective") or [""])[0]
        out["memory_bytes"] = smallest(walk("/sys/fs/cgroup", p, "memory.max"))
        out["pids_max"] = smallest(walk("/sys/fs/cgroup", p, "pids.max"))
    else:                                                                          # cgroup v1
        out["cgroup_version"] = 1
        if "cpuset" in cg:
            out["cpuset"] = (walk("/sys/fs/cgroup/cpuset", cg["cpuset"], "cpuset.cpus") or [""])[0]
        if "memory" in cg:
            out["memory_bytes"] = smallest(walk("/sys/fs/cgroup/memory", cg["memory"], "memory.limit_in_bytes"))
        if "pids" in cg:
            out["pids_max"] = smallest(walk("/sys/fs/cgroup/pids", cg["pids"], "pids.max"))
    out["gpu"] = gpus()
    for line in (read("/proc/meminfo") or "").splitlines():       # the node's memory: what a step without a
        if line.startswith("MemTotal:"):                           # memory limit may use
            out["mem_total_bytes"] = int(line.split()[1]) * 1024
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
