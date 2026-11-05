#!/usr/bin/env python3
"""The GPU probe inside a GPU seat of an apptainer match (`--nvccli` or `--nv`; run by the seat's entry) or a compose
match (docker exec, the probe on stdin), before anything of the entrant: what the seat sees of its GPU, whether its
stack can use it, and which devices it can reach (the isolation evidence).

    gpu_probe.py  ->  one JSON line: {"nvidia_smi", "devices", "driver", "cuda_visible_devices", "listed",
                                      "dev_nodes", "usable", "tried", "writable", "torch"}

  nvidia_smi / devices / driver   nvidia-smi inside the container (the host's, bound by --nv / --nvccli): the GPUs
                                  the seat sees and the driver's version
  listed / dev_nodes              what the seat can see of the node's GPUs: `nvidia-smi -L` (GPUs and MIG
                                  instances) and the GPU device nodes in /dev (and /dev/nvidia-caps)
  usable / tried                  the isolation evidence: every device the seat can really compute on. Each GPU and
                                  MIG UUID `nvidia-smi -L` lists, and the default with CUDA_VISIBLE_DEVICES unset,
                                  is tried in a child process with CUDA_VISIBLE_DEVICES set to it (libcuda through
                                  ctypes: init, a context, a 1 MiB allocation); `usable` = the distinct device UUIDs
                                  any of them reached. More than the seat was given = another seat's GPU is in reach
                                  (ApptainerBackend._gpu_check fails the Run)
  writable                        the cache directories a GPU stack writes (WARP_CACHE_PATH, XDG_CACHE_HOME,
                                  $HOME/.cache, /tmp): writable or not
  torch                           every interpreter with PyTorch (python3, /opt/*/bin/python); for each CUDA
                                  build a small CUDA operation on the GPU, its result and time
Standard library only.
"""
import glob
import json
import os
import subprocess
import sys
import time

TORCH = r"""
import json, time
t = time.time()
import torch
out = {"version": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available()}
if out["available"]:
    out["device"] = torch.cuda.get_device_name(0)
    x = torch.arange(1 << 20, device="cuda", dtype=torch.float32)
    out["sum"] = float((x * 2).sum().item())
    out["ok"] = out["sum"] == float((1 << 20) * ((1 << 20) - 1))
out["seconds"] = round(time.time() - t, 2)
print(json.dumps(out))
"""


CUDA = r"""
import ctypes, json, sys
out = {}
try:
    cu = ctypes.CDLL("libcuda.so.1")
    r = cu.cuInit(0)
    if r:
        raise RuntimeError(f"cuInit {r}")
    n = ctypes.c_int(0)
    cu.cuDeviceGetCount(ctypes.byref(n))
    out["count"] = n.value
    out["uuids"] = []
    for i in range(n.value):
        d = ctypes.c_int(0)
        cu.cuDeviceGet(ctypes.byref(d), i)
        u = (ctypes.c_ubyte * 16)()
        get = getattr(cu, "cuDeviceGetUuid_v2", None) or cu.cuDeviceGetUuid     # v2: a MIG instance's own UUID
        get(u, d)
        h = bytes(u).hex()
        uid = f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"
        ctx, ptr = ctypes.c_void_p(), ctypes.c_uint64(0)
        r = cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, d)
        ok = r == 0 and cu.cuMemAlloc_v2(ctypes.byref(ptr), 1 << 20) == 0
        if ok:
            cu.cuMemFree_v2(ptr)
        if r == 0:
            cu.cuCtxDestroy_v2(ctx)
        if ok:
            out["uuids"].append(uid)
        else:
            out.setdefault("errors", []).append(f"device {i}: cuCtxCreate {r}")
except Exception as e:  # noqa: BLE001
    out["error"] = repr(e)[:200]
print(json.dumps(out))
"""


def listed():
    """`nvidia-smi -L` (every GPU and MIG instance the seat can see) and its UUIDs."""
    try:
        p = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=120, check=False)
        lines = p.stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired) as e:
        return [repr(e)[:200]], []
    uuids = []
    for line in lines:
        if "(UUID: " in line:
            uuids.append(line.split("(UUID: ", 1)[1].split(")", 1)[0].strip())
    return lines, uuids


def dev_nodes():
    """The GPU device nodes in the container's /dev (and its MIG capability nodes)."""
    out = sorted(x for x in os.listdir("/dev") if x.startswith("nvidia") and x != "nvidia-caps")
    if os.path.isdir("/dev/nvidia-caps"):
        out += sorted("nvidia-caps/" + x for x in os.listdir("/dev/nvidia-caps"))
    return out


def usable(uuids):
    """Every device the seat can compute on: with CUDA_VISIBLE_DEVICES unset (all whole GPUs, the first MIG
    instance) and set to each listed GPU / MIG UUID, one child each; the distinct device UUIDs reached."""
    tried, got = {}, set()
    py = sys.executable or "python3"
    for cand in [None] + list(uuids):
        env = dict(os.environ)
        if cand is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = cand
        try:
            p = subprocess.run([py, "-c", CUDA], capture_output=True, text=True, timeout=120, env=env, check=False)
            r = json.loads(p.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as e:
            r = {"error": repr(e)[:200]}
        tried[cand or "(unset)"] = r
        got.update(r.get("uuids") or [])
    return sorted(got), tried


def smi():
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "error": repr(e)[:200]}, []
    devs = []
    for line in p.stdout.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 5:
            devs.append({"index": f[0], "uuid": f[1], "name": f[2], "driver": f[3], "memory": f[4]})
    return {"ok": p.returncode == 0 and bool(devs), "rc": p.returncode, "stderr": p.stderr[-300:]}, devs


def writable(path):
    if not path:
        return None
    try:
        os.makedirs(path, exist_ok=True)
        f = os.path.join(path, ".eo_probe")
        with open(f, "w") as fh:
            fh.write("x")
        os.unlink(f)
        return True
    except OSError:
        return False


def torch_probe():
    """Every interpreter with PyTorch (python3, /opt/*/bin/python): its build, and for a CUDA build a small CUDA
    operation. A CPU-only build (no CUDA) is listed and never tried on the GPU."""
    found = []
    for py in ["python3"] + sorted(glob.glob("/opt/*/bin/python")):
        try:
            p = subprocess.run([py, "-c", "import torch, sys; sys.stdout.write(str(torch.version.cuda))"],
                               capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if p.returncode != 0:
            continue
        if p.stdout.strip() in ("", "None"):
            found.append({"python": py, "cuda_build": False})
            continue
        try:
            p = subprocess.run([py, "-c", TORCH], capture_output=True, text=True, timeout=600)
            out = json.loads(p.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as e:
            out = {"error": repr(e)[:200], "stderr": (getattr(p, "stderr", "") or "")[-300:]}
        out.update(python=py, cuda_build=True)
        found.append(out)
    return found


def main():
    t = time.time()
    st, devs = smi()
    home = os.environ.get("HOME") or ""
    lines, uuids = listed()
    use, tried = usable(uuids)
    out = {"nvidia_smi": st, "devices": devs, "driver": devs[0]["driver"] if devs else None,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "listed": lines, "dev_nodes": dev_nodes(), "usable": use, "tried": tried,
           "writable": {k: writable(v) for k, v in (("WARP_CACHE_PATH", os.environ.get("WARP_CACHE_PATH")),
                                                     ("XDG_CACHE_HOME", os.environ.get("XDG_CACHE_HOME")),
                                                     ("HOME/.cache", os.path.join(home, ".cache") if home else None),
                                                     ("/tmp", "/tmp")) if v},
           "torch": torch_probe()}
    out["seconds"] = round(time.time() - t, 1)
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
