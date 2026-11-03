"""The platform test seat's "harness" inside the seat (stub_wake.py): no model. Run as
`eo-stub stub_agent.py --eo-stub-harness MODE STATE [PROMPT_FILE]` (eo-stub: a link to the seat's python3, the seat's
agent shell marker, so its `game ready` counts as the agent's own); MODE:

    start   deploy the reference program (/solution/solve.sh, in a session of its own), wait for the kick-off, exit;
            with STUB_STAY=1 stay in session instead: answer every review window itself until the match is over
    wake    resume "the same session" (STATE: a JSON file of the turns so far), read the wake prompt, answer it: a
            review window -> a short `game ready`; the post-match request -> /app/output/controller.toml; then exit.
            STUB_SLOW_WAKE=N: the N-th wake hangs (the wake's budget must stop it)

STUB_LOAD=1 (the legal full-load test, tools/fullload.py): from the kick-off on, the seat also runs one CPU burner per
CPU it may use (nice 19, so the reference program keeps priority inside the seat), touching STUB_LOAD_MEM_FRACTION of
the container's memory limit in total (default 0.5), and a GPU burner when the seat has a GPU and torch; each
burner reports its CPU time every 20 s under /logs/agent/load/ (the record that the seat really was under load).

Every turn is appended to STATE (`turns`: mode, prompt head, what it did, the world's step and phase), so the record
shows the session carried across wakes. Standard library and the seat's `game` command only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

OUT = os.environ.get("STUB_OUTPUT", "/app/output")          # (overridable for the offline test)
SOL = os.environ.get("STUB_SOLUTION", "/solution")
REF = f"{OUT}/ref"            # the reference program, fielded from the workspace like an agent's own program (the
# post-match restart check restores the workspace, not /solution)
RUN = f"{REF}/run.sh"
PROGRAM = (f"rm -rf {REF} && cp -r {SOL} {REF} && printf '%s\\n' '#!/bin/bash' "
           "'python3 -m ro_client --session > /dev/null 2>&1 || true' 'cd \"$(dirname \"$0\")\" && exec python3 oracle_play.py' "
           f"> {RUN} && chmod +x {RUN} && setsid nohup bash {RUN} > {OUT}/program.log 2>&1 < /dev/null &")


LOAD_DIR = os.environ.get("STUB_LOAD_DIR", "/logs/agent/load")
BURNER = r"""
import json, os, sys, time
i, path, mem_mb = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
buf = bytearray(mem_mb << 20)
for k in range(0, len(buf), 4096):
    buf[k] = 1
t0, last, x = time.time(), 0.0, 1
while True:
    for _ in range(100000):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    now = time.time()
    if now - last >= 20:
        last = now
        c = os.times()
        json.dump({"i": i, "cpu_s": round(c.user + c.system, 2), "wall_s": round(now - t0, 2), "mem_mb": mem_mb},
                  open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
"""
GPU_BURNER = r"""
import json, os, sys, time
path = sys.argv[1]
try:
    import torch
    a = torch.randn(4096, 4096, device="cuda")
    name = torch.cuda.get_device_name(0)
except Exception as e:
    json.dump({"gpu": None, "error": repr(e)[:300]}, open(path, "w"))
    sys.exit(0)
t0, last, n = time.time(), 0.0, 0
while True:
    b = a @ a
    torch.cuda.synchronize()
    n += 1
    now = time.time()
    if now - last >= 20:
        last = now
        json.dump({"gpu": name, "matmuls": n, "wall_s": round(now - t0, 2)}, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
"""


def memory_limit_mb() -> int:
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(f).read().strip()
            if v.isdigit() and int(v) < 1 << 50:
                return int(v) >> 20
        except OSError:
            pass
    return 0


def has_gpu(smi) -> bool:
    """The seat has a GPU: a device named in CUDA_VISIBLE_DEVICES (the apptainer backend's GPU step) or
    NVIDIA_VISIBLE_DEVICES (docker), else `nvidia-smi -L` lists one (the host's, bound into the container)."""
    for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        v = os.environ.get(k)
        if v is not None:
            return bool(smi) and v.strip() not in ("", "void", "none", "-1", "NoDevFiles")
    if not smi:
        return False
    try:
        out = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "GPU " in out or "MIG " in out


def torch_python():
    """An interpreter of the seat that imports torch (the seat image's training environment, e.g. /opt/<env>/bin/python3):
    $STUB_LOAD_GPU_PYTHON, else this one, else the first /opt/*/bin/python3 that does; None without one."""
    import glob  # noqa: PLC0415
    cands = [os.environ.get("STUB_LOAD_GPU_PYTHON"), sys.executable] + sorted(glob.glob("/opt/*/bin/python3"))
    for py in [c for c in cands if c]:
        try:
            if subprocess.run([py, "-c", "import torch"], capture_output=True, timeout=120).returncode == 0:
                return py
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def start_load() -> dict:
    """The full-load burners (STUB_LOAD=1): one per usable CPU, nice 19, and a GPU burner when there is a GPU."""
    import shutil  # noqa: PLC0415
    os.makedirs(LOAD_DIR, exist_ok=True)
    cpus = len(os.sched_getaffinity(0))
    frac = float(os.environ.get("STUB_LOAD_MEM_FRACTION") or 0.5)
    mem = int(memory_limit_mb() * frac)
    src = os.path.join(LOAD_DIR, "burner.py")
    open(src, "w").write(BURNER)
    pids = []
    for i in range(cpus):
        pids.append(subprocess.Popen(["nice", "-n", "19", sys.executable, src, str(i),
                                      os.path.join(LOAD_DIR, f"cpu{i}.json"), str(mem // max(cpus, 1))],
                                     start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL).pid)
    gpu = has_gpu(shutil.which("nvidia-smi"))
    gpu_py = torch_python() if gpu else None
    if gpu:
        g = os.path.join(LOAD_DIR, "gpu_burner.py")
        open(g, "w").write(GPU_BURNER)
        pids.append(subprocess.Popen([gpu_py or sys.executable, g, os.path.join(LOAD_DIR, "gpu.json")],
                                     start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL).pid)
    plan = {"cpus": cpus, "mem_mb": mem, "memory_limit_mb": memory_limit_mb(), "gpu": gpu, "gpu_python": gpu_py,
            "at": round(time.time(), 3),
            "pids": pids}
    json.dump(plan, open(os.path.join(LOAD_DIR, "plan.json"), "w"))
    return plan


def controller() -> str:
    """controller.toml for the reference program this seat fielded: every file under /solution is a dependency."""
    deps = sorted(os.path.join(d, f) for d, _, fs in os.walk(REF) for f in fs
                  if not f.endswith(".pyc") and "__pycache__" not in d)
    return ("# the reference program this test seat fielded (written by the platform test seat)\n"
            f'entry = "bash {RUN}"\ncwd = "{REF}"\n'
            f"deps = {json.dumps(deps)}\n")


def game(*args, timeout=120) -> dict:
    try:
        out = subprocess.run(["game", *args], capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": repr(exc)}
    i = out.find("{")
    try:
        d, _ = json.JSONDecoder().raw_decode(out[i:]) if i >= 0 else ({}, 0)
    except ValueError:
        return {"error": out[-300:]}
    return d if isinstance(d, dict) else {}


def state() -> dict:
    d = game("status")
    return d.get("now", d) if isinstance(d.get("now"), dict) else d


def load(path) -> dict:
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return {"session": f"stub-{int(time.time())}", "turns": []}


def save(path, st) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, path)


def review(n: int, why: str) -> dict:
    return game("ready", f"stub review {n}: {why}", "no change: the reference program keeps playing")


def main(argv) -> int:
    argv = [a for a in argv if a != "--eo-stub-harness"]      # the marker the wake's stop looks for
    mode, path = argv[0], argv[1]
    st = load(path)
    turn = {"mode": mode, "at": round(time.time(), 3)}
    if mode == "start":
        os.makedirs(OUT, exist_ok=True)
        subprocess.run(PROGRAM, shell=True)
        turn["did"] = f"deployed the reference program from {REF}"
        while True:                                   # the kick-off: the reference program starts the match
            n = state()
            if n.get("phase") in ("running", "review", "over") or n.get("done"):
                break
            time.sleep(2)
        turn["phase"], turn["step"] = n.get("phase"), n.get("step")
        if os.environ.get("STUB_LOAD") == "1":        # the legal full-load test: the seat's CPUs (and GPU) busy
            turn["load"] = start_load()
        if os.environ.get("STUB_STAY") == "1":        # stay in session: every review from this session
            k = 0
            while True:
                n = state()
                if n.get("done") or n.get("phase") in ("over", "finished"):
                    break
                ready = n.get("ready") if isinstance(n.get("ready"), dict) else {}
                if n.get("phase") == "review" and any(v is False for v in ready.values()):
                    k += 1
                    r = review(k, f"in session at step {n.get('step')}")
                    st.setdefault("in_session_reviews", []).append({"step": n.get("step"), "reply": str(r)[:200]})
                time.sleep(1)
            if (n.get("post_match") or {}).get("text"):
                open(f"{OUT}/controller.toml", "w").write(controller())
                turn["post_match"] = "controller.toml written in session"
            turn["did"] = f"stayed in session, {k} reviews"
    else:
        prompt = open(argv[2]).read() if len(argv) > 2 else ""
        st["wakes"] = int(st.get("wakes") or 0) + 1
        turn.update(n=st["wakes"], prompt=prompt[:300], prompt_chars=len(prompt))
        if str(st["wakes"]) == os.environ.get("STUB_SLOW_WAKE", ""):
            turn["did"] = "hang (the budget test)"
            st["turns"].append(turn)
            save(path, st)
            time.sleep(3600)
        n = state()
        if "controller.toml" in prompt or n.get("phase") in ("over", "finished"):
            open(f"{OUT}/controller.toml", "w").write(controller())
            turn["did"] = "post-match: controller.toml written"
        else:
            r = review(st["wakes"], f"woken at step {n.get('step')}, {len(st['turns'])} earlier turns in this session")
            turn["did"] = "review sent"
            turn["reply"] = str(r)[:200]
        turn["phase"], turn["step"] = n.get("phase"), n.get("step")
    st["turns"].append(turn)
    save(path, st)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
