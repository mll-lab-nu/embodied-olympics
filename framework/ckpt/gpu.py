"""Per-seat GPU usage, measured (framework v1 principles C22 / C24: a seat's growth curve is read against what it
used, so the record says what it was allocated and what it actually used). Standard library only, Python >= 3.6: the
node side of ApptainerBackend runs this file with a cluster node's system Python (it is copied next to the job
controller as ckpt_gpu.py and runs inside ckpt_node.py); the docker backends run it in the runner (framework.ckpt
Watcher). It always runs on the host, outside every seat container and its resource budget, at the lowest CPU
priority it can set.

Every PERIOD_S seconds the Meter takes the processes that hold a context on each GPU this host's driver shows (NVML
through ctypes: libnvidia-ml.so.1; else `nvidia-smi` --query-compute-apps / pmon), attributes each to a seat by the
caller's `owner(pid)` (the docker backends: the container's cgroup; apptainer: the seat container's PID namespace or
process tree), and appends one line per seat to <out>/<seat>/gpu_usage.jsonl:

    {"kind": "start", "t", "seat", "sampler", "period_s", "devices": [{index, uuid, name}], "assigned"}
    {"kind": "sample", "t", "dt", "active", "busy", "mem_mb", "procs": [{pid, dev, mem_mb, sm}],
     "device_util": {dev: %}, "others": {dev: n}, "sm_error"?}
    {"kind": "off", "t", "seat", "why"}            the sampler could not run (no NVML, no GPU, processes not visible)
    {"kind": "end", "t", "samples"}

  dt           seconds since the previous sample (the interval this sample closes; 0 for the first)
  active       at least one of the seat's processes holds a context on a GPU at t
  busy         the seat's SM utilisation over the interval in GPUs (per device: the sum of its processes' SM %, at most
               100, / 100; summed over devices); null when the driver gives no per-process utilisation (e.g. MIG) and
               the seat had a process on the GPU
  mem_mb       the GPU memory the seat's processes held at t (MiB; null when the driver withholds it)
  device_util  each device's total utilisation (%), every user's work: contention context, never the seat's figure
  others       how many processes of anyone else held a context on that device at t (counted, never named)

Only processes the owner function gives to a seat count; other users' processes on a shared card never do.
Sampling failures never reach the match: they are logged as {"kind": "error"} lines and the Meter goes on.
framework/ckpt/resources.py turns the lines into each snapshot's cumulative gpu_active_s / gpu_busy_s /
gpu_mem_peak_mb.

    open_source() -> (source, None) | (None, why)
    Meter(out_dir, seats, owner, source=None, assigned=None, period_s=PERIOD_S).start() ... .stop()
    cgroup_owner({seat: [container id]}) -> owner      the docker backends
    tree_owner({seat: anchor_fn}) -> owner             apptainer: a seat's processes by PID namespace or descendance
"""
import ctypes
import json
import os
import subprocess
import threading
import time

VERSION = 1
FILE = "gpu_usage.jsonl"
PERIOD_S = 5.0
SMI_PERIOD_S = 10.0             # nvidia-smi costs ~0.1-1 s of CPU a call: half the rate

_NOT_SUPPORTED, _NOT_FOUND, _INSUFFICIENT = 3, 6, 7
_NA = 0xFFFFFFFFFFFFFFFF        # NVML_VALUE_NOT_AVAILABLE


class Unavailable(Exception):
    pass


class _ProcV2(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong), ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint)]


class _ProcV1(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong)]


class _ProcUtil(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("timeStamp", ctypes.c_ulonglong), ("smUtil", ctypes.c_uint),
                ("memUtil", ctypes.c_uint), ("encUtil", ctypes.c_uint), ("decUtil", ctypes.c_uint)]


class _Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def _mib(b):
    return None if b is None or b == _NA else round(b / 1048576.0, 1)


class NvmlSource(object):
    """NVML through ctypes (the driver's libnvidia-ml.so.1; no Python package needed)."""

    method = "nvml"

    def __init__(self, lib=None):
        try:
            self.lib = lib or ctypes.CDLL("libnvidia-ml.so.1")
        except OSError as e:
            raise Unavailable("no NVML library (libnvidia-ml.so.1): %s" % e)
        rc = self._call("nvmlInit_v2")
        if rc:
            raise Unavailable("nvmlInit failed: %s" % self.err(rc))
        n = ctypes.c_uint(0)
        rc = self._call("nvmlDeviceGetCount_v2", ctypes.byref(n))
        if rc:
            raise Unavailable("nvmlDeviceGetCount failed: %s" % self.err(rc))
        if not n.value:
            raise Unavailable("no GPU visible to NVML on this host")
        self.devices = []
        for i in range(n.value):
            h = ctypes.c_void_p()
            if self._call("nvmlDeviceGetHandleByIndex_v2", ctypes.c_uint(i), ctypes.byref(h)):
                continue
            uuid, name = ctypes.create_string_buffer(96), ctypes.create_string_buffer(96)
            self._call("nvmlDeviceGetUUID", h, uuid, ctypes.c_uint(96))
            self._call("nvmlDeviceGetName", h, name, ctypes.c_uint(96))
            self.devices.append({"index": str(i), "uuid": uuid.value.decode("utf-8", "replace"),
                                 "name": name.value.decode("utf-8", "replace"), "h": h})
        if not self.devices:
            raise Unavailable("NVML lists %d GPU(s) but none could be opened" % n.value)
        self.last = dict((d["index"], int(time.time() * 1e6)) for d in self.devices)
        self.version = None
        buf = ctypes.create_string_buffer(80)
        if not self._call("nvmlSystemGetDriverVersion", buf, ctypes.c_uint(80)):
            self.version = buf.value.decode("utf-8", "replace")

    def _call(self, name, *args):
        try:
            fn = getattr(self.lib, name)
        except AttributeError:
            return -13                                  # NVML_ERROR_FUNCTION_NOT_FOUND, as the library says it
        return fn(*args)

    def err(self, rc):
        try:
            f = self.lib.nvmlErrorString
            f.restype = ctypes.c_char_p
            return "%s (%d)" % (f(rc).decode("utf-8", "replace"), rc)
        except Exception:  # noqa: BLE001
            return "NVML error %d" % rc

    def _procs(self, h):
        """{pid: bytes or None} of every process with a compute or graphics context on the device."""
        out = {}
        for kind in ("Compute", "Graphics"):
            failed = None
            for suffix, st in (("_v3", _ProcV2), ("_v2", _ProcV2), ("", _ProcV1)):
                name = "nvmlDeviceGet%sRunningProcesses%s" % (kind, suffix)
                if not hasattr(self.lib, name):
                    continue
                fn = getattr(self.lib, name)
                cnt = ctypes.c_uint(0)
                rc = fn(h, ctypes.byref(cnt), None)
                for _ in range(3):
                    if rc != _INSUFFICIENT:
                        break
                    size = cnt.value + 16
                    arr = (st * size)()
                    cnt = ctypes.c_uint(size)
                    rc = fn(h, ctypes.byref(cnt), arr)
                    if rc == 0:
                        for p in arr[:cnt.value]:
                            mem = None if p.usedGpuMemory == _NA else int(p.usedGpuMemory)
                            if p.pid not in out or out[p.pid] is None:
                                out[p.pid] = mem
                if rc == 0:
                    break
                failed = "%s: %s" % (name, self.err(rc))
            else:
                if kind == "Compute" and failed:        # the compute list is the one that must work
                    raise RuntimeError(failed)
        return out

    def _sm(self, d):
        """{pid: mean SM % of its samples since the previous call} (absent: no utilisation in the interval)."""
        fn = getattr(self.lib, "nvmlDeviceGetProcessUtilization")
        last = self.last[d["index"]]
        cnt = ctypes.c_uint(0)
        rc = fn(d["h"], None, ctypes.byref(cnt), ctypes.c_ulonglong(last))
        if rc in (0, _NOT_FOUND):
            return {}
        if rc != _INSUFFICIENT:
            raise RuntimeError("nvmlDeviceGetProcessUtilization: %s" % self.err(rc))
        size = cnt.value + 16
        arr = (_ProcUtil * size)()
        cnt = ctypes.c_uint(size)
        rc = fn(d["h"], arr, ctypes.byref(cnt), ctypes.c_ulonglong(last))
        if rc == _NOT_FOUND:
            return {}
        if rc:
            raise RuntimeError("nvmlDeviceGetProcessUtilization: %s" % self.err(rc))
        acc = {}
        for s in arr[:cnt.value]:
            if s.timeStamp <= last:
                continue
            acc.setdefault(s.pid, []).append(min(100, max(0, int(s.smUtil))))
            self.last[d["index"]] = max(self.last[d["index"]], int(s.timeStamp))
        return dict((p, sum(v) / float(len(v))) for p, v in acc.items())

    def sample(self):
        devs = []
        for d in self.devices:
            row = {"index": d["index"], "uuid": d["uuid"], "procs": self._procs(d["h"]), "util": None, "sm": None}
            u = _Util()
            if not self._call("nvmlDeviceGetUtilizationRates", d["h"], ctypes.byref(u)):
                row["util"] = int(u.gpu)
            try:
                row["sm"] = self._sm(d)
            except Exception as e:  # noqa: BLE001  (MIG, an old driver: no per-process utilisation)
                row["sm_error"] = str(e)[:200]
            devs.append(row)
        return devs

    def describe(self):
        return [{"index": d["index"], "uuid": d["uuid"], "name": d["name"]} for d in self.devices]

    def close(self):
        self._call("nvmlShutdown")


def _run(argv, timeout=30):
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        raise RuntimeError("%s timed out" % argv[0])
    if p.returncode:
        raise RuntimeError("%s exited %d" % (" ".join(argv[:2]), p.returncode))
    return out.decode("utf-8", "replace")


class SmiSource(object):
    """nvidia-smi: --query-gpu (devices, utilisation), --query-compute-apps (processes, memory), pmon (per-process SM
    %, one ~1 s window at sampling time: coarser than NVML's interval mean)."""

    method = "nvidia-smi"

    def __init__(self, run=_run):
        self.run = run
        try:
            self.devices = self._gpus()
        except (OSError, RuntimeError) as e:
            raise Unavailable("no nvidia-smi: %s" % e)
        if not self.devices:
            raise Unavailable("no GPU visible to nvidia-smi on this host")
        self.version = self.devices[0].get("driver")

    def _gpus(self):
        out = []
        for line in self.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,utilization.gpu",
                              "--format=csv,noheader,nounits"]).strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 5:
                out.append({"index": f[0], "uuid": f[1], "name": f[2], "driver": f[3],
                            "util": int(f[4]) if f[4].isdigit() else None})
        return out

    def sample(self):
        gpus = self._gpus()
        by_uuid = dict((g["uuid"], g) for g in gpus)
        procs = dict((g["index"], {}) for g in gpus)
        for line in self.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                              "--format=csv,noheader,nounits"]).strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 3 and f[0] in by_uuid and f[1].isdigit():
                procs[by_uuid[f[0]]["index"]][int(f[1])] = int(f[2]) * 1048576 if f[2].isdigit() else None
        sm, sm_error = dict((g["index"], {}) for g in gpus), None
        try:
            for line in self.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"]).splitlines():
                f = line.split()
                if not f or line.startswith("#") or len(f) < 4 or not f[1].isdigit():
                    continue
                if f[0] in sm and f[3].isdigit():
                    sm[f[0]][int(f[1])] = min(100, int(f[3]))
        except (OSError, RuntimeError) as e:
            sm, sm_error = None, "nvidia-smi pmon: %s" % e
        out = []
        for g in gpus:
            row = {"index": g["index"], "uuid": g["uuid"], "procs": procs[g["index"]], "util": g["util"],
                   "sm": sm[g["index"]] if sm is not None else None}
            if sm is None:
                row["sm_error"] = sm_error
            out.append(row)
        return out

    def describe(self):
        return [{"index": g["index"], "uuid": g["uuid"], "name": g["name"]} for g in self.devices]

    def close(self):
        pass


def open_source():
    """(the first source that works: NVML, then nvidia-smi; None) or (None, why). $EO_GPU_SAMPLER = off | nvml |
    nvidia-smi narrows the choice (tests)."""
    want = os.environ.get("EO_GPU_SAMPLER", "").strip().lower()
    if want in ("off", "0", "no", "false"):
        return None, "the GPU sampler is turned off ($EO_GPU_SAMPLER=off)"
    why = []
    for cls in (NvmlSource, SmiSource):
        if want and want != cls.method:
            continue
        try:
            return cls(), None
        except Unavailable as e:
            why.append(str(e))
        except Exception as e:  # noqa: BLE001
            why.append("%s: %s: %s" % (cls.method, type(e).__name__, e))
    return None, "; ".join(why) or "no GPU sampler"


# ---------------------------------------------------------------------------------------------------- attribution
def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except (OSError, IOError):
        return None


def cgroup_owner(cids):
    """owner(pid) for the docker backends: the seat whose container id (any of its containers) is in the process's
    cgroup path (cgroup v1 /docker/<id>, v2 .../docker-<id>.scope, rootless the same)."""
    ids = [(s, c) for s, cs in cids.items() for c in cs if c and len(c) >= 12]

    def owner(pid):
        cg = _read("/proc/%d/cgroup" % pid)
        if not cg:
            return None
        for s, c in ids:
            if c in cg:
                return s
        return None
    return owner


def container_visible(cid, pid):
    """True when the container's main process (docker inspect .State.Pid) is in this host's /proc with the container's
    id in its cgroup: the sampler sees the same processes the driver lists."""
    cg = _read("/proc/%d/cgroup" % int(pid)) if pid else None
    return bool(cg and cid and cid[:12] in cg)


def _ppid(pid):
    s = _read("/proc/%d/stat" % pid)
    if not s:
        return None
    try:
        return int(s[s.rindex(")") + 2:].split()[1])
    except (ValueError, IndexError):
        return None


def tree_owner(anchors, refind_s=30.0):
    """owner(pid) for apptainer: anchors {seat: [fn() -> the pid of one of the seat's container entries, or None]}
    (the seat container, its sidecars). A process is the seat's when it is in such an entry's PID namespace (one of its
    own: apptainer --containall), else when the entry is among its ancestors."""
    own = None
    try:
        own = os.readlink("/proc/self/ns/pid")
    except OSError:
        pass
    found = {}                                      # (seat, i) -> (entry pid, its own PID namespace or None, when)

    def anchor(key, fn):
        a = found.get(key)
        if a and a[0] is not None and os.path.exists("/proc/%d" % a[0]):
            return a
        if a and a[0] is None and time.time() - a[2] < refind_s:
            return a
        pid = fn()
        ns = None
        if pid is not None:
            try:
                ns = os.readlink("/proc/%d/ns/pid" % pid)
            except OSError:
                ns = None
            if ns == own:
                ns = None
        found[key] = (pid, ns, time.time())
        return found[key]

    def owner(pid):
        try:
            ns = os.readlink("/proc/%d/ns/pid" % pid)
        except OSError:
            ns = None
        chain = None
        for s, fns in anchors.items():
            for i, fn in enumerate(fns):
                a, ans, _ = anchor((s, i), fn)
                if a is None:
                    continue
                if ans is not None:
                    if ns == ans:
                        return s
                    continue
                if chain is None:
                    chain, p = set(), pid
                    while p and p > 1 and p not in chain and len(chain) < 128:
                        chain.add(p)
                        p = _ppid(p)
                if a in chain:
                    return s
        return None
    return owner


# ---------------------------------------------------------------------------------------------------- the meter
class Meter(object):
    """One thread sampling every seat (see the module text). Never raises into its caller."""

    def __init__(self, out_dir, seats, owner, source=None, assigned=None, period_s=None, clock=time.time, log=None,
                 why_off=None):
        self.out = out_dir
        self.seats = list(seats)
        self.owner = owner
        self.assigned = dict(assigned or {})
        self.clock = clock
        self.log = log or (lambda *a: None)
        self.source, why = (source, None) if source is not None or why_off else open_source()
        self.why_off = why_off or why
        self.period = float(period_s or (SMI_PERIOD_S if getattr(self.source, "method", "") == "nvidia-smi"
                                         else PERIOD_S))
        self.stop_ev = threading.Event()
        self.thread = None
        self.prev = None
        self.n = 0
        self.errors = 0
        self.off_seats = {}                         # seat -> why: the sampler cannot see this seat's processes

    def sampler(self):
        if self.source is None:
            return None
        return "%s/%d%s" % (self.source.method, VERSION,
                            " driver %s" % self.source.version if getattr(self.source, "version", None) else "")

    def _write(self, seat, row):
        try:
            d = os.path.join(self.out, seat)
            if not os.path.isdir(d):
                os.makedirs(d)
            with open(os.path.join(d, FILE), "a") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        except (OSError, IOError, TypeError, ValueError) as e:
            self.log("gpu %s: write failed: %r" % (seat, e))

    def begin(self):
        t = round(self.clock(), 3)
        for s in self.seats:
            why = self.why_off if self.source is None else self.off_seats.get(s)
            if why:
                self._write(s, {"kind": "off", "t": t, "seat": s, "why": why})
                continue
            self._write(s, {"kind": "start", "t": t, "seat": s, "sampler": self.sampler(), "period_s": self.period,
                            "devices": self.source.describe(), "assigned": self.assigned.get(s)})

    def tick(self):
        """One sample of every seat (a failure: one error line per seat, the next sample's dt spans it)."""
        if self.source is None:
            return
        live = [s for s in self.seats if s not in self.off_seats]
        try:
            devs = self.source.sample()
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            t = round(self.clock(), 3)
            for s in live:
                self._write(s, {"kind": "error", "t": t, "error": "%s: %s" % (type(e).__name__, str(e)[:200])})
            return
        t = self.clock()
        dt = 0.0 if self.prev is None else max(0.0, t - self.prev)
        self.prev = t
        self.n += 1
        owners = {}
        for d in devs:
            for pid in d["procs"]:
                if pid not in owners:
                    try:
                        owners[pid] = self.owner(pid)
                    except Exception:  # noqa: BLE001
                        owners[pid] = None
        for s in live:
            procs, busy, mem, sm_err = [], 0.0, 0.0, None
            util, others = {}, {}
            wanted = set(str(x) for x in (self.assigned.get(s) or []))
            for d in devs:
                mine = [p for p in d["procs"] if owners.get(p) == s]
                if mine or d["index"] in wanted or d["uuid"] in wanted:
                    util[d["index"]] = d.get("util")
                    others[d["index"]] = sum(1 for p in d["procs"] if owners.get(p) != s)
                if not mine:
                    continue
                dev_sm = 0.0
                for p in mine:
                    m = _mib(d["procs"][p])
                    sm = (d.get("sm") or {}).get(p, 0.0) if d.get("sm") is not None else None
                    procs.append({"pid": p, "dev": d["index"], "mem_mb": m,
                                  "sm": round(sm, 1) if sm is not None else None})
                    mem = None if mem is None or m is None else mem + m
                    dev_sm = None if dev_sm is None or sm is None else dev_sm + sm
                if dev_sm is None:
                    busy, sm_err = None, d.get("sm_error") or "no per-process utilisation"
                elif busy is not None:
                    busy += min(100.0, dev_sm) / 100.0
            row = {"kind": "sample", "t": round(t, 3), "dt": round(dt, 3), "active": bool(procs),
                   "busy": round(busy, 4) if busy is not None else None,
                   "mem_mb": round(mem, 1) if mem is not None else None, "procs": procs,
                   "device_util": util, "others": others}
            if sm_err:
                row["sm_error"] = sm_err
            self._write(s, row)

    def start(self):
        try:
            self.begin()
        except Exception as e:  # noqa: BLE001
            self.log("gpu: begin failed: %r" % e)
        if self.source is None:
            return self
        self.thread = threading.Thread(target=self._loop, name="eo-gpu", daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        try:                                       # the lowest CPU priority for this thread (Linux: per thread)
            tid = threading.get_native_id() if hasattr(threading, "get_native_id") else None
            if tid and hasattr(os, "setpriority"):
                os.setpriority(os.PRIO_PROCESS, tid, 19)
        except (OSError, AttributeError):
            pass
        while not self.stop_ev.is_set():
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001
                self.log("gpu: tick failed: %r" % e)
            self.stop_ev.wait(self.period)

    def stop(self, timeout=30.0):
        """The last sample, the end line, the source closed. Bounded."""
        if self.stop_ev.is_set():
            return
        self.stop_ev.set()
        if self.thread is not None:
            self.thread.join(timeout)
            if not self.thread.is_alive():
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    pass
        if self.source is not None:
            t = round(self.clock(), 3)
            for s in self.seats:
                if s not in self.off_seats:
                    self._write(s, {"kind": "end", "t": t, "samples": self.n, "errors": self.errors})
            try:
                self.source.close()
            except Exception:  # noqa: BLE001
                pass
