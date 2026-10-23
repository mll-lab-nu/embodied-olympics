#!/usr/bin/env python3
"""The GPU probe inside a GPU seat of an apptainer match (`--nv`), run by the seat's entry before anything of the
entrant: what the seat sees of its GPU and whether its stack can use it.

    gpu_probe.py  ->  one JSON line: {"nvidia_smi", "devices", "driver", "cuda_visible_devices", "writable", "torch"}

  nvidia_smi / devices / driver   nvidia-smi inside the container (the host's, bound by --nv): the GPUs the seat
                                  sees and the driver's version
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
    out = {"nvidia_smi": st, "devices": devs, "driver": devs[0]["driver"] if devs else None,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "writable": {k: writable(v) for k, v in (("WARP_CACHE_PATH", os.environ.get("WARP_CACHE_PATH")),
                                                     ("XDG_CACHE_HOME", os.environ.get("XDG_CACHE_HOME")),
                                                     ("HOME/.cache", os.path.join(home, ".cache") if home else None),
                                                     ("/tmp", "/tmp")) if v},
           "torch": torch_probe()}
    out["seconds"] = round(time.time() - t, 1)
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
