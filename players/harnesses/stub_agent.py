"""The platform test seat's "harness" inside the seat (stub_wake.py): no model. Run as
`eo-stub stub_agent.py --eo-stub-harness MODE STATE [PROMPT_FILE]` (eo-stub: a link to the seat's python3, the seat's
agent shell marker, so its `game ready` counts as the agent's own); MODE:

    start   deploy the reference program (/solution/solve.sh, in a session of its own), wait for the kick-off, exit;
            with STUB_STAY=1 stay in session instead: answer every review window itself until the match is over
    wake    resume "the same session" (STATE: a JSON file of the turns so far), read the wake prompt, answer it: a
            review window -> a short `game ready`; the post-match request -> /app/output/controller.toml; then exit.
            STUB_SLOW_WAKE=N: the N-th wake hangs (the wake's budget must stop it)

STUB_PREP_END=crash|blocked|idle (the preparation wake): the first `start` ends before it deploys, while the match is
in its preparation: crash = exit code 3; blocked = exit code 0 after an Antigravity-form `result` event holding Gemini's
block notice in STUB_STREAM (the exit-0 end only the stream tells, session_end.py); idle = a normal end (exit code 0, no
`game start` sent). A `wake` in the preparation then does what `start` does (deploy, wait for the kick-off, exit).

STUB_LOAD=1 (the legal full-load test, tools/fullload.py): from the kick-off on, the seat also runs one CPU burner per
CPU it may use (nice 19, so the reference program keeps priority inside the seat), holding STUB_LOAD_MEM_FRACTION of
the seat's memory budget resident in total (default 0.5; re-touched every 20 s), and a GPU burner when the seat has a GPU
and torch; each burner reports its CPU time and resident memory every 20 s under /logs/agent/load/ (the record that the
seat really was under load), burner 0 also the seat cgroup's memory (current, peak, swap, OOM kills) when it can read it.
The budget (memory_budget): the smaller of STUB_LOAD_MEMORY_MB (the seat's declared memory, TaskSpec seat_resources.memory,
which the backend passes in: stub_wake.py seat_memory_mb) and the tightest memory limit on the seat's own cgroup path
(/proc/self/cgroup under /sys/fs/cgroup: apptainer has no cgroup namespace, so the cgroup root shows no limit); with
neither, the load plan records `mem_error` and tools/fullload.py fails the row (no silent 0 MB).

STUB_PRACTICE=OPPONENT (e.g. the sport's champion practice player): from the start of the seat's session (the
preparation) on, a practice process of its own opens one practice world against that opponent (`game practice new`)
and plays it with no acts of its own (`game practice step ID [] STUB_PRACTICE_N`, default 50 control steps a call)
for STUB_PRACTICE_S wall seconds (default 600; 0: until the match is over), opening a new world when one ends; it
reports every call under /logs/agent/practice/ (practice.json: the opponent, the worlds, the calls, their wall and
game time, the practice player's reply, the errors: a refused /new is an HTTP 409 with its reason), so the platform
test shows that the practice opponent begins and plays, and with STUB_LOAD=1 what it costs the seat's slot.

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


STREAM = os.environ.get("STUB_STREAM", "/logs/agent/stub_stream.jsonl")
BLOCKED = {"event": "result", "result": {"status": "SUCCESS", "response": "This request was blocked by Gemini's "
                                         "filters. (stub seat: the preparation-wake test)", "num_turns": 1}}

LOAD_DIR = os.environ.get("STUB_LOAD_DIR", "/logs/agent/load")
BURNER = r"""
import json, os, sys, time
i, path, mem_mb = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
cg = sys.argv[4] if len(sys.argv) > 4 else ""      # burner 0: the seat cgroup's directory, sampled with each report
buf = bytearray(mem_mb << 20)


def touch():
    for k in range(0, len(buf), 4096):
        buf[k] = (buf[k] + 1) & 0xFF


def rss_mb():
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def cgroup():
    out = {}
    for k in ("memory.current", "memory.peak", "memory.swap.current", "memory.max"):
        try:
            v = open(os.path.join(cg, k)).read().strip()
            out[k] = round(int(v) / 1048576, 1) if v.isdigit() else v
        except (OSError, ValueError):
            pass
    try:
        out["memory.events"] = {a: int(b) for a, b in (ln.split() for ln in open(os.path.join(cg, "memory.events")))}
    except (OSError, ValueError):
        pass
    return out


touch()
t0, last, x, peak = time.time(), 0.0, 1, 0.0
while True:
    for _ in range(100000):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    now = time.time()
    if now - last >= 20:
        last = now
        touch()
        c = os.times()
        r = rss_mb()
        peak = max(peak, r or 0.0)
        rep = {"i": i, "cpu_s": round(c.user + c.system, 2), "wall_s": round(now - t0, 2), "mem_mb": mem_mb,
               "rss_mb": r, "rss_peak_mb": peak}
        if cg:
            rep["cgroup"] = cgroup()
        json.dump(rep, open(path + ".tmp", "w"))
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


def own_cgroup_dirs(proc: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> list[str]:
    """The directories of this process's cgroup and its ancestors, leaf first: cgroup v2 (`0::PATH`) under ROOT, v1 the
    memory controller's path under ROOT/memory. Apptainer has no cgroup namespace: the seat's limit sits on its own
    path (a systemd scope or a Slurm step), not on ROOT, which is the host's root and has no memory.max."""
    out = []
    try:
        lines = open(proc).read().splitlines()
    except OSError:
        return out
    for ln in lines:
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        hid, ctrls, path = parts
        if hid == "0" and ctrls == "":
            base = root
        elif "memory" in ctrls.split(","):
            base = os.path.join(root, "memory")
        else:
            continue
        rel = path.strip("/")
        while True:
            d = os.path.join(base, rel) if rel else base
            if d not in out:
                out.append(d)
            if not rel:
                break
            rel = os.path.dirname(rel)
    return out


def cgroup_memory_limit(dirs=None) -> tuple[int, str]:
    """(MB, the cgroup directory) of the tightest memory limit on this process's cgroup path; (0, "") with none."""
    best = (0, "")
    for d in own_cgroup_dirs() if dirs is None else dirs:
        for f in ("memory.max", "memory.limit_in_bytes"):
            try:
                v = open(os.path.join(d, f)).read().strip()
            except OSError:
                continue
            if v.isdigit() and int(v) < 1 << 50:
                mb = int(v) >> 20
                if mb > 0 and (best[0] == 0 or mb < best[0]):
                    best = (mb, d)
    return best


def memory_limit_mb() -> int:
    """The seat's memory limit as the cgroup shows it (0: none visible)."""
    return cgroup_memory_limit()[0]


def memory_budget() -> dict:
    """The seat's memory budget for the burners: the smaller of the declared one (STUB_LOAD_MEMORY_MB, the TaskSpec's
    seat_resources.memory from the backend) and the cgroup limit on the seat's own path; `mb` 0 with `error` when
    neither is known (the full-load row then fails: tools/fullload.py)."""
    try:
        declared = int(float(os.environ.get("STUB_LOAD_MEMORY_MB") or 0))
    except ValueError:
        declared = 0
    cg_mb, cg_dir = cgroup_memory_limit()
    known = [v for v in (declared, cg_mb) if v > 0]
    out = {"mb": min(known) if known else 0, "declared_mb": declared, "cgroup_mb": cg_mb, "cgroup_dir": cg_dir,
           "source": ("declared+cgroup" if len(known) == 2 else "declared" if declared else "cgroup" if cg_mb else None)}
    if not known:
        out["error"] = ("no memory budget: STUB_LOAD_MEMORY_MB unset and no memory limit on the seat's cgroup path "
                        f"({own_cgroup_dirs()[:1] or 'no /proc/self/cgroup'})")
    return out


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
    f = os.environ.get("STUB_LOAD_MEM_FRACTION")
    frac = float(f) if f not in (None, "") else 0.5
    budget = memory_budget()
    mem = int(budget["mb"] * frac)
    if frac > 0 and not budget["mb"]:               # loud: the plan records it, fullload.py fails the row
        print(f"STUB_LOAD: {budget['error']}", file=sys.stderr, flush=True)
    src = os.path.join(LOAD_DIR, "burner.py")
    open(src, "w").write(BURNER)
    pids = []
    for i in range(cpus):
        pids.append(subprocess.Popen(["nice", "-n", "19", sys.executable, src, str(i),
                                      os.path.join(LOAD_DIR, f"cpu{i}.json"), str(mem // max(cpus, 1)),
                                      *([budget["cgroup_dir"]] if i == 0 and budget["cgroup_dir"] else [])],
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
    plan = {"cpus": cpus, "mem_mb": mem, "mem_fraction": frac, "memory_limit_mb": budget["mb"], "memory": budget,
            "gpu": gpu, "gpu_python": gpu_py, "at": round(time.time(), 3), "pids": pids}
    if frac > 0 and not budget["mb"]:
        plan["mem_error"] = budget["error"]
    json.dump(plan, open(os.path.join(LOAD_DIR, "plan.json"), "w"))
    return plan


PRACTICE_DIR = os.environ.get("STUB_PRACTICE_DIR", "/logs/agent/practice")


def practice_loop(opponent: str, seconds: float, n: int, out_dir: str = PRACTICE_DIR, call=None) -> dict:
    """Play practice worlds against `opponent` with no acts of the seat's own (STUB_PRACTICE); record every call in
    out_dir/practice.json. call(*args, timeout): the `game` command (tests pass their own)."""
    call = call or game
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "practice.json")
    rec = {"opponent": opponent, "n": n, "seconds": seconds, "at": round(time.time(), 3), "worlds": [],
           "errors": [], "steps": 0, "wall_s": 0.0, "game_s": 0.0}
    t_end = time.time() + seconds if seconds > 0 else None

    def dump():
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, path)

    def match_over() -> bool:
        st = state()
        return bool(st.get("done")) or st.get("phase") in ("over", "finished")

    while (t_end is None or time.time() < t_end) and not (t_end is None and match_over()):
        t0 = time.time()
        r = call("practice", "new", json.dumps({"seed": 1 + len(rec["worlds"]), "opponent": opponent}), timeout=600)
        w = {"id": r.get("id"), "new_s": round(time.time() - t0, 2), "steps": 0, "wall_s": 0.0, "game_s": 0.0,
             "first_t": None, "last_t": None, "practice_player": None, "score": None}
        if not r.get("id"):
            w["error"] = {k: r.get(k) for k in ("error", "http_status") if k in r} or {"reply": str(r)[:300]}
            rec["worlds"].append(w)
            rec["errors"].append(w["error"])
            dump()
            if len(rec["errors"]) >= 5:
                break
            time.sleep(10)
            continue
        rec["worlds"].append(w)
        s = {}
        while t_end is None or time.time() < t_end:
            if t_end is None and w["steps"] % 30 == 29 and match_over():
                break
            t1 = time.time()
            s = call("practice", "step", str(w["id"]), "[]", str(n), timeout=600)
            dt = time.time() - t1
            now = s.get("now") if isinstance(s.get("now"), dict) else {}
            if s.get("error") or not now:
                w["error"] = {k: s.get(k) for k in ("error", "http_status") if k in s} or {"reply": str(s)[:300]}
                rec["errors"].append(w["error"])
                break
            t = now.get("t_sim", now.get("t"))       # the realtime status's match time (core/realtime.py)
            if isinstance(t, (int, float)):
                if w["first_t"] is None:
                    w["first_t"] = t
                if w["last_t"] is not None:
                    w["game_s"] = round(w["game_s"] + t - w["last_t"], 3)
                    rec["game_s"] = round(rec["game_s"] + t - w["last_t"], 3)
                w["last_t"] = t
            w["steps"] += 1
            w["wall_s"] = round(w["wall_s"] + dt, 3)
            rec["steps"] += 1
            rec["wall_s"] = round(rec["wall_s"] + dt, 3)
            w["practice_player"] = s.get("practice_player")
            ref = now.get("ref") if isinstance(now.get("ref"), dict) else {}
            w["score"] = ref.get("score", now.get("score"))
            if w["steps"] % 10 == 0:
                dump()
            if s.get("done"):
                w["result"] = s.get("result")
                break
        call("practice", "close", str(w["id"]), timeout=120)
        if not s.get("done"):
            break
    rec["ended"] = round(time.time(), 3)
    dump()
    return rec


def start_practice() -> int:
    """STUB_PRACTICE: the practice loop in a process of its own (the seat's session goes on)."""
    opp = os.environ.get("STUB_PRACTICE", "")
    secs = float(os.environ.get("STUB_PRACTICE_S") or 600)
    n = int(os.environ.get("STUB_PRACTICE_N") or 50)
    code = (f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); import stub_agent as a; "
            f"a.practice_loop({opp!r}, {secs!r}, {n!r})")
    os.makedirs(PRACTICE_DIR, exist_ok=True)
    return subprocess.Popen([sys.executable, "-c", code], start_new_session=True, stdin=subprocess.DEVNULL,
                            stdout=open(os.path.join(PRACTICE_DIR, "practice.log"), "a"),
                            stderr=subprocess.STDOUT).pid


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
    """The match's moment: `game status` now (real time), its state with the phase (the turn protocol, core/turn.py;
    a post-match request at the top level kept, core/game.py post_match_of), else the reply itself."""
    d = game("status")
    if isinstance(d.get("now"), dict):
        return d["now"]
    if isinstance(d.get("state"), dict) and "phase" in d["state"]:
        return {**d["state"], **({"post_match": d["post_match"]} if "post_match" in d else {})}
    return d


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


def kick_off() -> dict:
    """Deploy the reference program and wait for the kick-off (it starts the match); the world's moment then."""
    os.makedirs(OUT, exist_ok=True)
    subprocess.run(PROGRAM, shell=True)
    while True:
        n = state()
        if n.get("phase") in ("running", "play", "review", "over") or n.get("done"):   # play: core/turn.py
            return n
        time.sleep(2)


def main(argv) -> int:
    argv = [a for a in argv if a != "--eo-stub-harness"]      # the marker the wake's stop looks for
    mode, path = argv[0], argv[1]
    st = load(path)
    turn = {"mode": mode, "at": round(time.time(), 3)}
    end = os.environ.get("STUB_PREP_END", "")
    if (mode == "start" and end in ("crash", "blocked", "idle") and not st["turns"]
            and state().get("phase") == "prepare"):
        turn["did"] = (f"ended normally in the preparation before its start ({end})" if end == "idle" else
                       f"ended abnormally in the preparation ({end})")
        st["turns"].append(turn)
        save(path, st)
        if end == "blocked":
            with open(STREAM, "a") as f:
                f.write(json.dumps(BLOCKED) + "\n")
            return 0
        return 0 if end == "idle" else 3
    if mode == "wake" and state().get("phase") == "prepare":   # the preparation wake: go on preparing
        prompt = open(argv[2]).read() if len(argv) > 2 else ""
        st["wakes"] = int(st.get("wakes") or 0) + 1
        turn.update(n=st["wakes"], prompt=prompt[:300], prompt_chars=len(prompt))
        n = kick_off()
        turn.update(did=f"prep wake: deployed the reference program from {REF}", phase=n.get("phase"),
                    step=n.get("step"))
        st["turns"].append(turn)
        save(path, st)
        return 0
    if mode == "start":
        if os.environ.get("STUB_PRACTICE"):           # practice against an opponent from the preparation on
            turn["practice_pid"] = start_practice()
        os.makedirs(OUT, exist_ok=True)
        subprocess.run(PROGRAM, shell=True)
        turn["did"] = f"deployed the reference program from {REF}"
        while True:                                   # the kick-off: the reference program starts the match
            n = state()
            if n.get("phase") in ("running", "play", "review", "over") or n.get("done"):   # play: the turn protocol (core/turn.py)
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
