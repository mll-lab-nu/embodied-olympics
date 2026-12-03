#!/usr/bin/env python3
"""Per-trial CPU / GPU allocation for the per-seat resource pools (D4, pilot-1018; tools/generate.py pool / pool_lines).

A task with a [pool] pins every container of a seat (player, practice_<seat>, skill_<seat>) to ONE cpuset
($RCB_POOL_CPUS_<SEAT>) and the simulator to its own ($RCB_SIM_CPUS); the GPU tier gives seat S the GPU
$RCB_POOL_GPU_<SEAT> (player + practice): a GPU's index, or for a GPU in MIG mode one MIG instance's UUID.
The compose defaults are fixed blocks from CPU 0 (fine for ONE trial on a host); with several trials on a
host the runner allocates disjoint sets here before `harbor run` and releases them afterwards:

    eval "$(python3 tools/pool_alloc.py alloc --trial T1 --compose TASK/environment/docker-compose.yaml)"
    harbor run ...
    python3 tools/pool_alloc.py release --trial T1
    python3 tools/pool_alloc.py show

  alloc     prints `export RCB_SIM_CPUS=... RCB_POOL_CPUS_A=... [RCB_POOL_GPU_A=...]` (or --json). Sizes come from the
            compose file's defaults (--compose) or from --seats A,B --cpus 6 --sim-cpus 4 [--gpu-seats A].
            Whole physical cores per group (both hyperthreads of a core go to the same group, so no seat shares a core
            with another seat or the sim); a group stays inside one L3 domain when it fits. CPUs already held by the
            ledger or pinned by any running container (docker inspect CpusetCpus) are never handed out. Exit 3 when the
            host has no room (try another host; --allow-smt-share relaxes the whole-core rule).
            --platform N (core 0.5.13): the platform seat's CPUs instead of the compose's, for a run of a level with a
            size of its own (sport.toml [platform_seat] level_cpus, TaskSpec machine.platform_seat.by_level; e.g. a
            held-out opponent); the world's own CPUs stay the compose's. A compose without a platform seat refuses it.
  release   frees the trial's CPUs / GPUs.   show   prints the ledger.

Ledger: $RCB_POOL_LEDGER (default /tmp/rcb_pool_ledger.json, flock-protected); entries older than --ttl-h (default 12)
are dropped. A reservation the framework's Runner makes records its holder (pid, host, the process's start time): when
that process is gone from this host (a driver killed by SIGKILL or the OOM killer) and no running container pins any of
its CPUs (docker answered: a docker that times out or fails keeps every entry), the next allocation drops it. Never
across hosts, never for a live holder, never for an entry without a holder
(this CLI's: its own process ends at once). A refusal names every holder and the compose projects pinning CPUs, with
the recovery for a killed Run's containers (docker compose -p <project> down -v). Standard library only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LEDGER = Path(os.environ.get("RCB_POOL_LEDGER", "/tmp/rcb_pool_ledger.json"))
SYS = Path("/sys/devices/system/cpu")


def parse_list(s: str) -> list[int]:
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]"""
    out = []
    for part in s.strip().split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def fmt_list(cpus) -> str:
    cpus, out, i = sorted(cpus), [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def topology() -> list[dict]:
    """The usable physical cores: [{"threads": [cpu, ...], "l3": "0-7,16-23"}], in CPU order."""
    usable = set(os.sched_getaffinity(0)) & set(parse_list((SYS / "online").read_text()))
    cores, seen = [], set()
    for c in sorted(usable):
        if c in seen:
            continue
        try:
            sib = parse_list((SYS / f"cpu{c}/topology/thread_siblings_list").read_text())
        except OSError:
            sib = [c]
        sib = [x for x in sib if x in usable]
        try:
            l3 = (SYS / f"cpu{c}/cache/index3/shared_cpu_list").read_text().strip()
        except OSError:
            l3 = "all"
        seen.update(sib)
        cores.append({"threads": sib, "l3": l3})
    return cores


def docker_projects() -> dict:
    """{compose project (or container name): [CPUs]} of running containers that pin CPUs (for the refusal's text)."""
    try:
        ids = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, timeout=30).stdout.split()
        if not ids:
            return {}
        out = subprocess.run(["docker", "inspect", "--format", '{{index .Config.Labels "com.docker.compose.project"}}'
                              ' {{.Name}} {{.HostConfig.CpusetCpus}}', *ids],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    got: dict = {}
    for line in out.splitlines():
        bits = line.split()
        if len(bits) == 3:
            proj, cpus = bits[0], bits[2]
        elif len(bits) == 2 and bits[0].startswith("/"):
            proj, cpus = bits[0].lstrip("/"), bits[1]
        else:
            continue
        if proj in ("<no", "value>"):
            continue
        got.setdefault(proj, set()).update(parse_list(cpus))
    return {k: sorted(v) for k, v in got.items() if v}


def proc_start(pid: int) -> str | None:
    """The start time of process PID on this host (/proc/<pid>/stat field 22, clock ticks since boot), or None."""
    try:
        s = Path(f"/proc/{int(pid)}/stat").read_text()
        return s[s.rfind(")") + 2:].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def holder() -> dict:
    """This process as a reservation's holder: {"pid", "host", "pstart"}."""
    return {"pid": os.getpid(), "host": os.uname().nodename, "pstart": proc_start(os.getpid())}


def holder_gone(v: dict) -> bool:
    """Whether the entry's holder is known to have ended: recorded, on this host, and its pid is not running (or now
    another process, started at another time). Unknown (no holder, another host, no /proc) is never gone."""
    pid, host = v.get("pid"), v.get("host")
    if not pid or host != os.uname().nodename or not Path("/proc/self/stat").is_file():
        return False
    now = proc_start(pid)
    return now is None or (v.get("pstart") is not None and now != v.get("pstart"))


def holders_text(data: dict, projects: dict) -> str:
    """Who holds this host's CPUs: the ledger's entries (with their holder) and the compose projects pinning CPUs."""
    bits = []
    for k, v in sorted(data.items()):
        who = (f"pid {v['pid']} on {v.get('host')}, {'ended' if holder_gone(v) else 'running'}" if v.get("pid")
               else "no holder recorded")
        since = time.strftime("%H:%M", time.localtime(v.get("t", 0)))
        bits.append(f"{k} ({len(v.get('cpus') or [])} CPUs, {who}, since {since})")
    out = "held by " + ("; ".join(bits) if bits else "no reservation")
    if projects:
        out += ("; containers pinning CPUs: " + ", ".join(f"{p} ({len(c)})" for p, c in sorted(projects.items()))
                + " (a Run whose driver was killed leaves its containers up: docker compose -p <project> down -v, "
                  "then start again)")
    return out


class Pinned(set):
    """docker_pinned's answer: the CPUs, and whether docker answered (`known`; False: it timed out or failed, so the
    set says nothing about the containers that run)."""

    def __init__(self, cpus=(), known: bool = True):
        super().__init__(cpus)
        self.known = known


def docker_pinned() -> set[int]:
    """CPUs pinned by running containers (any runner, any trial: a trial started without the allocator included). A
    host without docker has none (known); a docker that times out or fails is unknown (Pinned.known False)."""
    try:
        r = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return Pinned(known=False)
        ids = r.stdout.split()
        if not ids:
            return Pinned()
        r = subprocess.run(["docker", "inspect", "--format", "{{.HostConfig.CpusetCpus}}", *ids],
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0 and not r.stdout.strip():
            return Pinned(known=False)
    except FileNotFoundError:                      # no docker on this host: no container pins anything
        return Pinned()
    except (OSError, subprocess.TimeoutExpired):
        return Pinned(known=False)
    return Pinned({c for line in r.stdout.split() for c in parse_list(line)})


def gpus(listing: str | None = None, table: str | None = None) -> list[dict]:
    """The host's allocatable GPU units: a whole GPU, or for a GPU in MIG mode each of its MIG instances (
    the official seat GPU is one MIG 2g.48gb+gfx instance, half an RTX PRO 6000). Each unit: {"index": the id a seat
    is given (the GPU's index, or the instance's MIG UUID: CUDA_VISIBLE_DEVICES and the compose device_ids take
    both), "gpu": the GPU's index, "name": the GPU's name (+ " MIG <profile>"), "profile": the MIG profile or None,
    "mem", "util": the GPU's (a MIG instance has no reading of its own here)}. `listing` / `table`: nvidia-smi -L and
    the --query-gpu CSV, for tests."""
    if table is None:
        try:
            table = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,name",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                   timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            return []
    rows = [[x.strip() for x in line.split(",", 3)] for line in table.strip().splitlines() if line.strip()]
    whole = [{"index": r[0], "gpu": r[0], "name": r[3] if len(r) > 3 else "", "profile": None,
              "mem": int(r[1]) if r[1].isdigit() else 0, "util": int(r[2]) if r[2].isdigit() else 0}
             for r in rows if len(r) >= 3]
    migs = mig_instances(listing)
    out = []
    for g in whole:
        mine = [m for m in migs if m["gpu"] == g["gpu"]]
        out += [{**g, "index": m["uuid"], "name": f"{g['name']} MIG {m['profile']}", "profile": m["profile"]}
                for m in mine] or [g]
    return out


def mig_instances(text: str | None = None) -> list[dict]:
    """[{"gpu": index, "profile", "device", "uuid"}] of the MIG instances (`nvidia-smi -L`; [] without MIG, GPUs or
    the tool). A line "  MIG 2g.48gb     Device  0: (UUID: MIG-...)" belongs to the "GPU i: ..." line above it (the
    real listing of an RTX PRO 6000 in halves, 10-31)."""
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


def _var_size(text: str, name: str) -> int | None:
    """The size of a compose cpuset variable: its default's CPUs (${NAME:-a-b,c-d}) or the vCPUs its stop names
    (${NAME:?N vCPU: ...}, a task with no default on the official machine); None when absent."""
    m = re.search(re.escape(name) + r":-([0-9,-]+)\}", text)
    if m:
        return len(parse_list(m.group(1)))
    m = re.search(re.escape(name) + r":\?(\d+) vCPU", text)
    return int(m.group(1)) if m else None


def sizes_from_compose(path: Path) -> tuple[dict, int, list[str], int]:
    """({seat: cpus}, sim_cpus (the world's own, without the platform seat's), gpu_seats, platform_cpus) from a
    generated compose file's cpuset variables."""
    text = path.read_text()
    names = sorted(set(re.findall(r"RCB_POOL_CPUS_([A-Z0-9]+):[-?]", text)))
    seats = {s: _var_size(text, f"RCB_POOL_CPUS_{s}") for s in names}
    sim = _var_size(text, "RCB_SIM_CPUS")
    if not seats or sim is None:
        sys.exit(f"{path}: no per-seat pool in this task (no RCB_POOL_CPUS_<SEAT> / RCB_SIM_CPUS)")
    plat = _var_size(text, "RCB_PLATFORM_CPUS") or 0
    return seats, sim - plat, sorted(set(re.findall(r"RCB_POOL_GPU_([A-Z0-9]+):-", text))), plat


class Ledger:
    def __enter__(self):
        self.lock = open(str(LEDGER) + ".lock", "a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            self.data = json.loads(LEDGER.read_text())
        except (OSError, ValueError):
            self.data = {}
        return self

    def save(self):
        tmp = LEDGER.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True))
        os.replace(tmp, LEDGER)

    def __exit__(self, *exc):
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.lock.close()


def take(cores: list[dict], free: set[int], n: int, smt_share: bool) -> list[int] | None:
    """n logical CPUs from whole free physical cores (one L3 domain if possible: the official machine's 16-vCPU seats
    each get a whole domain, the world core 0's); None: no room."""
    whole = [c for c in cores if all(t in free for t in c["threads"])]
    need = n
    by_l3: dict[str, list[dict]] = {}
    for c in whole:
        by_l3.setdefault(c["l3"], []).append(c)
    pick: list[dict] = []
    fits = [v for v in by_l3.values() if sum(len(c["threads"]) for c in v) >= need]
    if fits:                                       # best fit: the fullest L3 domain that still holds the group
        pool = min(fits, key=lambda v: sum(len(c["threads"]) for c in v))
    else:
        pool = whole
    for c in pool:
        if need <= 0:
            break
        pick.append(c)
        need -= len(c["threads"])
    if need > 0:
        if not smt_share:
            return None
        rest = sorted(free - {t for c in pick for t in c["threads"]})
        if len(rest) < need:
            return None
        return sorted([t for c in pick for t in c["threads"]] + rest[:need])
    threads = sorted(t for c in pick for t in c["threads"])
    return threads                                 # an odd n keeps the core's other thread (no sharing)


class NoRoom(RuntimeError):
    """The host has no room for the request (whole free cores or a free GPU)."""


def allocate(trial: str, seats: dict, sim: int, gseats=(), smt_share: bool = False, gpu_share: bool = False,
             ttl_h: float = 12, platform: int = 0, holder: dict | None = None) -> dict:
    """Allocate disjoint whole-core cpusets for the world (`sim` CPUs), each seat ({seat: cpus}) and the platform seat
    (`platform` CPUs, 0: none) and a GPU per gpu seat, record them in the ledger under `trial` and return
    {"RCB_SIM_CPUS": the world's + the platform seat's, "RCB_PLATFORM_CPUS": the platform seat's,
    "RCB_POOL_CPUS_<seat>": ..., "RCB_POOL_GPU_<seat>": ...}. Each group is whole cores of one L3 domain when one
    holds it (take: the world first, so it lands on the first domain, core 0's; then the seats, then the platform
    seat, each a domain of its own on the official machine). Raises NoRoom. (The framework Runner's
    allocator: framework/run/alloc.py.)"""
    cores = topology()
    with Ledger() as L:
        now = time.time()
        L.data = {k: v for k, v in L.data.items() if now - v.get("t", 0) < ttl_h * 3600 and k != trial}
        pinned = docker_pinned()
        if getattr(pinned, "known", True):             # docker answered: a killed holder's entry whose containers are
            L.data = {k: v for k, v in L.data.items()  # gone too is dropped (docker silent: nothing is, TTL only)
                      if not (holder_gone(v) and not set(v.get("cpus") or []) & pinned)}
        held = {c for v in L.data.values() for c in v["cpus"]} | pinned
        free = {t for c in cores for t in c["threads"]} - held
        out, mine = {}, []
        groups = [("RCB_SIM_CPUS", sim)] + [(f"RCB_POOL_CPUS_{s}", n) for s, n in seats.items()] + \
            ([("RCB_PLATFORM_CPUS", int(platform))] if platform else [])
        for name, n in groups:
            got = take(cores, free, n, smt_share)
            if got is None:
                L.save()                           # the dropped entries stay dropped
                raise NoRoom(f"pool_alloc: no room for {name} ({n} CPUs; {len(free)} free logical CPUs, whole-core "
                             f"rule{' off' if smt_share else ' on'}); {holders_text(L.data, docker_projects())}")
            if len(got) > n:                       # an odd size: hand out n, hold the spare sibling
                mine += got
                got = got[:n]
            else:
                mine += got
            free -= set(mine)
            out[name] = fmt_list(got)
        out.update(practice_cpus(cores, out, list(seats)))
        if platform:                               # the world's container holds the platform seat's domain too
            out["RCB_SIM_CPUS"] = fmt_list(sorted(set(parse_list(out["RCB_SIM_CPUS"])) |
                                                  set(parse_list(out["RCB_PLATFORM_CPUS"]))))
        gheld = {g for v in L.data.values() for g in v.get("gpus", [])}
        mine_g = []
        for s in gseats:
            cand = [g for g in gpus() if g["index"] not in gheld and g["index"] not in mine_g]
            if not cand and gpu_share:
                cand = gpus()
            if not cand:
                raise NoRoom(f"pool_alloc: no free GPU for seat {s}")
            g = min(cand, key=lambda g: (g["mem"], g["util"]))["index"]
            mine_g.append(g)
            out[f"RCB_POOL_GPU_{s}"] = g
        L.data[trial] = {"cpus": sorted(set(mine)), "gpus": mine_g, "env": out, "t": now, **(holder or {})}
        L.save()
    return out


def practice_cpus(cores: list[dict], out: dict, seats: list) -> dict:
    """X1RT 11-03 (core/lend.py; sport.toml [devworld] lend_world_cpus): {"RCB_PRACTICE_CPUS_<seat>": the seat's pool
    plus its share of the world's whole cores}: the cpuset of a seat's practice service that holds a share of the
    world's vCPUs in the preparation (given back before the world first runs). The shares are equal (the world's whole
    cores split in CPU order, the rest lent to nobody); the world's (not the platform seat's) only. Never held in the
    ledger: they are the world's."""
    world = set(parse_list(out.get("RCB_SIM_CPUS", "")))
    whole = [c["threads"] for c in cores if c["threads"] and set(c["threads"]) <= world]
    m = len(whole) // len(seats) if seats else 0
    res = {}
    for i, s in enumerate(seats):
        share = {t for th in whole[i * m:(i + 1) * m] for t in th}
        res[f"RCB_PRACTICE_CPUS_{s}"] = fmt_list(sorted(set(parse_list(out[f"RCB_POOL_CPUS_{s}"])) | share))
    return res


def release(trial: str) -> bool:
    """Free a trial's CPUs / GPUs; True when it was in the ledger."""
    with Ledger() as L:
        gone = L.data.pop(trial, None)
        L.save()
    return gone is not None


def cmd_alloc(a) -> int:
    if a.compose:
        seats, sim, gseats, plat = sizes_from_compose(Path(a.compose))
    else:
        seats = {s: a.cpus for s in a.seats.split(",")}
        sim, gseats, plat = a.sim_cpus, [s for s in (a.gpu_seats or "").split(",") if s], 0
    if a.platform is not None:                     # core 0.5.13: the run's level's platform seat (level_cpus)
        if a.platform < 1 or (a.compose and not plat):
            print(f"--platform {a.platform}: a whole number >= 1, for a task with a platform seat (its compose names "
                  "RCB_PLATFORM_CPUS)", file=sys.stderr)
            return 2
        plat = a.platform
    try:
        out = allocate(a.trial, seats, sim, gseats, a.allow_smt_share, a.allow_gpu_share, a.ttl_h, plat)
    except NoRoom as e:
        print(str(e), file=sys.stderr)
        return 3
    print(json.dumps(out) if a.json else "\n".join(f"export {k}={v}" for k, v in out.items()))
    return 0


def cmd_release(a) -> int:
    gone = release(a.trial)
    print(f"released {a.trial}" if gone else f"{a.trial}: not in the ledger", file=sys.stderr)
    return 0


def cmd_show(a) -> int:
    with Ledger() as L:
        print(json.dumps(L.data, indent=1, sort_keys=True))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("alloc")
    p.add_argument("--trial", required=True)
    p.add_argument("--compose")
    p.add_argument("--seats", default="A")
    p.add_argument("--cpus", type=int, default=6)
    p.add_argument("--sim-cpus", type=int, default=4)
    p.add_argument("--gpu-seats", default="")
    p.add_argument("--platform", type=int, default=None)
    p.add_argument("--allow-smt-share", action="store_true")
    p.add_argument("--allow-gpu-share", action="store_true")
    p.add_argument("--ttl-h", type=float, default=12)
    p.add_argument("--json", action="store_true")
    p.set_defaults(f=cmd_alloc)
    p = sub.add_parser("release")
    p.add_argument("--trial", required=True)
    p.set_defaults(f=cmd_release)
    sub.add_parser("show").set_defaults(f=cmd_show)
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
