#!/usr/bin/env python3
"""The job controller of one apptainer match (ApptainerBackend, framework/backends/apptainer.py): runs on the node
that holds the match (inside the Slurm job's batch step, or a detached process on this machine for the local
scheduler), outside every container.

    jobctl.py RUN_DIR

RUN_DIR (shared between the submit side and the node) holds job.json (the plan ApptainerBackend wrote: steps, their
resources, the egress allowlists; no credential, no seed), steps/*.sh (each step's script: its containers), ctl/
(these files), and, for the time it takes to start the world, world.env (0600: the world's environment with the
seed; moved to the node-local directory and deleted from RUN_DIR before anything else starts).

What it does:
  1. node-local directory NT=<node_tmp>/eo-<slug>: the socket directories that link the containers (one per pair
     of services that may talk, mounted read-only into the caller), each container's scratch, the world's env file
  2. the egress proxies (one unix socket per model seat, an allow-listed CONNECT proxy each: relay.py), the only
     processes of the match with a route out; only the world mounts their directory
  3. the steps, in order, each in its own resource container: Slurm `srun --exact` job steps (their own cgroup:
     cpus, memory) or, locally, a systemd user scope (memory, pids) pinned with taskset to its reserved cpuset; a step
     waits for the sockets the steps before it offer
  4. the loop: status/summary.json every 2 s (each step alive / its exit, the world's final.json, the harness exits,
     the seats' readiness, the Host's heartbeat judged here on the node's clock: Beat), status/events.jsonl as
     things happen, the platform's commands from RUN_DIR/ctlq/
     (kill_world, stall_world:<s>, reclaim, stop), the end of the job's time
  5. the end: every step stopped (seats first, then the world), with whatever it started in the background
     (Step.reap: its scope or process group SIGTERM, then SIGKILL), status/done

Standard library only, Python >= 3.6 (a cluster node's system Python).
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

R = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
sys.path.insert(0, os.path.join(R, "ctl"))
import relay  # noqa: E402

PLAN = json.load(open(os.path.join(R, "job.json")))
STATUS = os.path.join(R, "status")
CTLQ = os.path.join(R, "ctlq")
JOB = os.environ.get("SLURM_JOB_ID") or ""
LOCK = threading.Lock()


def now():
    return round(time.time(), 3)


def event(ev, **kw):
    kw.update(t=now(), ev=ev)
    with LOCK:
        with open(os.path.join(STATUS, "events.jsonl"), "a") as f:
            f.write(json.dumps(kw, sort_keys=True) + "\n")


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, sort_keys=True)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, IOError, ValueError):
        return None


def sh(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                           timeout=timeout)
        return p.returncode, p.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, str(e)


NT = os.path.join(os.path.expandvars(PLAN.get("node_tmp") or "/tmp"), "eo-" + PLAN["slug"])


class Step(object):
    def __init__(self, spec):
        self.spec = spec
        self.name = spec["name"]
        self.proc = None
        self.started = None
        self.ended = None
        self.code = None
        self.step_id = None
        self.oom = False
        self.residual = None                      # after stop(): the step's processes still alive (None: not stopped)
        self.log = os.path.join(R, "status", "step_%s.log" % self.name)

    def argv(self):
        script = os.path.join(R, self.spec["script"])
        sched = PLAN["scheduler"]
        if sched == "slurm":
            a = ["srun", "--exact", "-N1", "-n1", "-c", str(self.spec["cpus"]), "-J", "eo-" + self.name,
                 "--kill-on-bad-exit=0"]
            if PLAN.get("srun_mem", True):
                a.append("--mem=%dM" % self.spec["mem_mb"])
            if PLAN.get("cpu_bind"):
                a.append("--cpu-bind=" + PLAN["cpu_bind"])
            if self.spec.get("gres"):
                a.append("--gres=" + self.spec["gres"])
            elif PLAN.get("job_gpus"):
                a.append("--gres=none")           # a step without GPUs sees none of the job's
            return a + list(PLAN.get("srun_extra") or []) + ["bash", script]
        a = []
        if PLAN.get("local_limits") == "systemd":
            a = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit", self.unit(),
                 "-p", "MemoryMax=%dM" % self.spec["mem_mb"], "-p", "MemorySwapMax=0"]
            if self.spec.get("pids"):
                a += ["-p", "TasksMax=%d" % self.spec["pids"]]
            a.append("--")
        if self.spec.get("cpuset"):
            a += ["taskset", "-c", self.spec["cpuset"]]
        return a + ["bash", script]

    def unit(self):
        return "eo-%s-%s" % (PLAN["slug"][:40], self.name)

    def start(self):
        env = dict(os.environ, EO_R=R, EO_NT=NT, EO_STEP=self.name)
        if PLAN["scheduler"] != "slurm":         # locally: the GPU the pool ledger reserved for the step, none for a
            if not self.spec.get("gpus"):         # step without GPUs (no reservation: the machine's GPUs as they are)
                env["CUDA_VISIBLE_DEVICES"] = ""
            elif self.spec.get("gpu_devices"):
                env["CUDA_VISIBLE_DEVICES"] = self.spec["gpu_devices"]
        out = open(self.log, "ab")
        self.proc = subprocess.Popen(self.argv(), stdout=out, stderr=subprocess.STDOUT, env=env, cwd=R,
                                     start_new_session=True)
        self.started = now()
        event("step_start", step=self.name, kind=self.spec.get("kind"), seat=self.spec.get("seat"),
              pid=self.proc.pid)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def poll(self):
        if self.proc is None or self.ended is not None:
            return
        rc = self.proc.poll()
        if rc is None:
            return
        self.code, self.ended = rc, now()
        try:
            with open(self.log, "rb") as f:
                f.seek(max(0, os.path.getsize(self.log) - 20000))
                tail = f.read().decode("utf-8", "replace").lower()
            self.oom = "oom" in tail and ("kill" in tail or "out of memory" in tail or "out_of_memory" in tail)
        except (OSError, IOError):
            pass
        event("step_exit", step=self.name, kind=self.spec.get("kind"), seat=self.spec.get("seat"), code=rc,
              oom=self.oom, by=("backend" if STOPPING.is_set() or self.name in RECLAIMED else None))

    def find_step_id(self):
        if PLAN["scheduler"] != "slurm" or self.step_id or not JOB:
            return self.step_id
        rc, out = sh(["squeue", "-s", "-h", "-j", JOB, "-o", "%i %j"], timeout=30)
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == "eo-" + self.name:
                self.step_id = parts[0]
        return self.step_id

    def lingering(self):
        """Locally: whether any process of the step is still alive (its systemd scope still active, or a member of its
        process group left), whether or not the step's own process ended. A step's script starts members in the
        background (a seat's practice service before the seat's own container, apptainer_plan._script); when
        the step's process ends first, they live on in the scope or the group (MIGLOAD 11-05: a seat's practice
        container, an "Apptainer runtime parent" and its container, outlived every stopped seat step). Slurm: the
        step's cgroup ends with the step (proctrack), nothing to look at here."""
        if self.proc is None or PLAN["scheduler"] == "slurm":
            return False
        if PLAN.get("local_limits") == "systemd":
            rc, out = sh(["systemctl", "--user", "is-active", self.unit() + ".scope"], timeout=30)
            if out.strip() in ("active", "activating", "deactivating", "reloading"):
                return True
        try:
            os.killpg(self.proc.pid, 0)               # the group's id is the step's pid (start_new_session): it
            return True                               # stays taken while any member lives
        except OSError:
            return False

    def _signal_rest(self, sig):
        """A signal to every process of the step that is left (its scope, else its process group)."""
        if PLAN.get("local_limits") == "systemd":
            rc, _ = sh(["systemctl", "--user", "kill", "--signal=" + sig, self.unit() + ".scope"], timeout=60)
        try:
            os.killpg(self.proc.pid, getattr(signal, "SIG" + sig))
        except OSError:
            pass

    def reap(self, wait_s=10.0):
        """After the step's process ended: whatever of the step is left gets SIGTERM, then SIGKILL; the scope is
        stopped. Returns whether anything is still alive."""
        if not self.lingering():
            return False
        event("step_lingering", step=self.name, kind=self.spec.get("kind"), seat=self.spec.get("seat"))
        for sig, wait in (("TERM", wait_s), ("KILL", 30.0)):
            self._signal_rest(sig)
            t = time.time()
            while self.lingering() and time.time() - t < wait:
                time.sleep(0.5)
            if not self.lingering():
                break
        if PLAN.get("local_limits") == "systemd":
            sh(["systemctl", "--user", "stop", self.unit() + ".scope"], timeout=120)
            sh(["systemctl", "--user", "reset-failed", self.unit() + ".scope"], timeout=30)
        left = self.lingering()
        event("step_reaped", step=self.name, left=left)
        return left

    def signal(self, sig):
        """Deliver a signal to every process of the step (Slurm: the step's cgroup; local: its scope or group)."""
        if not self.alive():
            return False
        if PLAN["scheduler"] == "slurm":
            sid = self.find_step_id()
            if sid:
                rc, _ = sh(["scancel", "--signal=" + sig, sid], timeout=60)
                return rc == 0
        elif PLAN.get("local_limits") == "systemd":
            rc, _ = sh(["systemctl", "--user", "kill", "--signal=" + sig, self.unit() + ".scope"], timeout=60)
            if rc == 0:
                return True
        try:
            os.killpg(self.proc.pid, getattr(signal, "SIG" + sig))
            return True
        except OSError:
            return False

    def stop(self, wait_s=20.0):
        if self.proc is None:
            return
        if not self.alive():
            self.poll()
            self.residual = self.reap(wait_s=wait_s)
            return
        self.signal("TERM")
        t = time.time()
        while self.alive() and time.time() - t < wait_s:
            time.sleep(0.5)
        if self.alive():
            self.signal("KILL")
            if PLAN["scheduler"] == "slurm" and self.find_step_id():
                sh(["scancel", self.find_step_id()], timeout=60)
        t = time.time()
        while self.alive() and time.time() - t < 30:
            time.sleep(0.5)
        if self.alive():
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass
        self.poll()
        self.residual = self.reap(wait_s=5.0)         # the step's own process is gone; its background members too
                                                      # (they had the step's SIGTERM already: a short grace)

    def view(self):
        return {"alive": self.alive(), "code": self.code, "started": self.started, "ended": self.ended,
                "oom": self.oom, "step_id": self.step_id, "lingering": bool(self.residual)}


STOPPING = threading.Event()
RECLAIMED = set()
STEPS = []
CKPT = []                                         # the controller-snapshot process (ckpt_node.py), when the plan asks


def ckpt_start():
    """The seats' controller snapshots (ckpt_node.py): outside every container, at the lowest CPU and I/O priority."""
    if not PLAN.get("ckpt") or CKPT:
        return
    argv = ["nice", "-n", "19"]
    rc, _ = sh(["sh", "-c", "command -v ionice"], timeout=10)
    if rc == 0:
        argv += ["ionice", "-c3"]
    argv += [sys.executable, os.path.join(R, "ctl", "ckpt_node.py"), R]
    out = open(os.path.join(STATUS, "ckpt.log"), "ab")
    try:
        p = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, EO_NT=NT), cwd=R,
                             start_new_session=True)
    except OSError as e:
        event("ckpt_failed", error=repr(e)[:200])
        return
    CKPT.append(p)
    event("ckpt_start", pid=p.pid)


def ckpt_stop(wait_s=None):
    """Before the seats stop: each seat's last snapshot (SIGTERM), then the process ends (bounded)."""
    if not CKPT or CKPT[0].poll() is not None:
        return
    p = CKPT[0]
    wait_s = float(wait_s if wait_s is not None else (PLAN.get("ckpt") or {}).get("stop_wait_s") or 180)
    try:
        p.send_signal(signal.SIGTERM)
    except OSError:
        return
    t = time.time()
    while p.poll() is None and time.time() - t < wait_s:
        time.sleep(0.5)
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
    event("ckpt_stop", code=p.poll(), waited_s=round(time.time() - t, 1))


CARRIED = []                                      # the carry-out packed (persistent)


def _carry_seats():
    import carry_node                              # noqa: E402  (ctl/carry_node.py)
    expand = lambda p: p.replace("$R", R).replace("$NT", NT)  # noqa: E731
    return carry_node, dict((s, carry_node.Seat(c, expand)) for s, c in sorted((PLAN.get("carry") or {}).items()))


def carry_in():
    """Persistent: each seat's carry-in snapshot unpacked into its roots before any step starts (carry_node.load),
    the loaded state's digest to status/carry_in.json. A failure is the job's (ApptainerBackend compares digests)."""
    if not any(c.get("in_tar") for c in (PLAN.get("carry") or {}).values()):
        return True
    cn, seats = _carry_seats()
    out = {}
    for s, seat in seats.items():
        tar = (PLAN["carry"][s] or {}).get("in_tar")
        if not tar:
            continue
        try:
            got = cn.load(seat, os.path.join(R, tar))
            ents = cn.entries(seat, got["roots"])
            out[s] = {"digest": cn.digest(ents), "roots": got["roots"], "unmapped": got["unmapped"],
                      "entries": len(ents)}
            event("carry_in", seat=s, digest=out[s]["digest"], roots=got["roots"])
        except Exception as e:  # noqa: BLE001
            out[s] = {"error": repr(e)[:400]}
            event("carry_in_failed", seat=s, error=repr(e)[:400])
    write_json(os.path.join(STATUS, "carry_in.json"), out)
    return all("digest" in v for v in out.values())


def carry_out():
    """Persistent: once the seats are stopped, each seat's declared roots packed for the submit side (once)."""
    if CARRIED or not PLAN.get("carry_out"):
        return
    CARRIED.append(True)
    cn, seats = _carry_seats()
    for s, seat in seats.items():
        try:
            done = cn.pack(seat, os.path.join(R, "carry_out", s))
            event("carry_out_packed", seat=s, roots=[d[0] for d in done])
        except Exception as e:  # noqa: BLE001
            event("carry_out_failed", seat=s, error=repr(e)[:400])


SAVED = []                                        # the fullsave step started (once)


def _fullsave_work(spec):
    """11-05 "save everything" (framework/run/fullsave.py): each seat's filesystem capture (fscapture.py, from
    its bind directories on this node: /tmp in the node's scratch, which the job removes at its end) into
    RUN_DIR/fullsave/fs/<seat>/, each seat's practice journal (its practice service's /tmp) into
    RUN_DIR/fullsave/practice/practice_<seat>.jsonl; status/fullsave.json when done."""
    import fscapture                               # noqa: E402  (ctl/fscapture.py)
    expand = lambda p: p.replace("$R", R).replace("$NT", NT)  # noqa: E731
    out = {}
    for s, row in sorted((spec.get("seats") or {}).items()):
        r = {}
        jp = row.get("practice")
        if jp and os.path.isfile(expand(jp)):
            d = os.path.join(R, "fullsave", "practice")
            try:
                if not os.path.isdir(d):
                    os.makedirs(d)
                shutil.copyfile(expand(jp), os.path.join(d, "practice_%s.jsonl" % s))
                r["practice"] = os.path.getsize(os.path.join(d, "practice_%s.jsonl" % s))
            except (OSError, IOError) as e:
                r["practice_error"] = repr(e)[:200]
        if row.get("spec"):
            try:
                man = fscapture.capture([(root, "dir", expand(host)) for root, host in row.get("roots") or []],
                                        os.path.join(R, "fullsave", "fs", s), row["spec"], seat=s)
                r["fs_capture"] = dict((k, man.get(k)) for k in ("tarball", "bytes", "files", "over_cap", "truncated"))
                event("fs_capture", seat=s, **r["fs_capture"])
            except Exception as e:  # noqa: BLE001
                r["fs_capture_error"] = repr(e)[:300]
                event("fs_capture_failed", seat=s, error=repr(e)[:300])
        out[s] = r
    write_json(os.path.join(STATUS, "fullsave.json"), {"t": now(), "seats": out})


def fullsave(wait=False):
    """Once the seats are stopped (reclaim, or the job's end): the fullsave step in a thread (the controller loop goes
    on); finish() waits for it before it removes the node's scratch."""
    spec = PLAN.get("fullsave") or {}
    if not spec.get("seats"):
        return
    if not SAVED:
        def work():
            try:
                _fullsave_work(spec)
            except Exception as e:  # noqa: BLE001  (the submit side waits for status/fullsave.json)
                event("fullsave_failed", error=repr(e)[:400])
                write_json(os.path.join(STATUS, "fullsave.json"), {"t": now(), "error": repr(e)[:400]})
        t = threading.Thread(target=work)
        t.daemon = True
        SAVED.append(t)
        t.start()
    if wait:
        SAVED[0].join(float(spec.get("wait_s") or 3600))


class Beat(object):
    """The Host's heartbeat judged next to the world, on this node's clock (the submit side may lose its link to the
    node for minutes while the world runs on): the Host rewrites final.json every second (elapsed_s grows) and,
    while the match runs, its step count grows. host_s / world_s: for how long the Host has not beaten / the
    running world not stepped (a review freeze or the preparation do not step by rule); worst_s: the longest such
    stall so far, so a stall the submit side could not see while it was cut off still shows once it reads again."""

    def __init__(self):
        self.beat = self.steps = None            # (value, time it last changed)
        self.phase = None
        self.worst = (0.0, None, None)           # (seconds, "host" | "world", when it began)

    def see(self, fin, t):
        if isinstance(fin, dict) and fin:
            if self.beat is None or fin.get("elapsed_s") != self.beat[0]:
                self.beat = (fin.get("elapsed_s"), t)
            if self.steps is None or fin.get("steps") != self.steps[0] or fin.get("phase") != self.phase:
                self.steps = (fin.get("steps"), t)
            self.phase = fin.get("phase")
        if self.beat is None:                    # no Host yet
            return None
        host = t - self.beat[1]
        world = t - self.steps[1] if self.phase == "running" else 0.0
        if self.phase != "over" and max(host, world) > self.worst[0]:
            kind = "host" if host >= world else "world"
            self.worst = (max(host, world), kind, self.beat[1] if kind == "host" else self.steps[1])
        return {"host_s": round(host, 1), "world_s": round(world, 1), "phase": self.phase,
                "worst_s": round(self.worst[0], 1), "worst_kind": self.worst[1], "worst_from": self.worst[2]}


BEAT = Beat()


def node_record():
    rc, ver = sh([PLAN.get("apptainer") or "apptainer", "--version"], timeout=60)
    topo = {}
    base = "/sys/devices/system/cpu"
    try:
        for d in os.listdir(base):
            if d.startswith("cpu") and d[3:].isdigit():
                sib = relay_read(os.path.join(base, d, "topology", "thread_siblings_list"))
                if sib:
                    topo[d[3:]] = sib
    except OSError:
        pass
    rcm, model = 0, ""
    for line in (relay_read("/proc/cpuinfo") or "").splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    try:
        load = round(os.getloadavg()[0], 2)        # the node's 1-minute load at the start (the Run's admission)
    except OSError:
        load = None
    return {"host": os.uname()[1], "job": JOB or None, "scheduler": PLAN["scheduler"], "node_tmp": NT, "load_1m": load,
            "apptainer": ver.strip() if rc == 0 else None, "cpu_model": model, "thread_siblings": topo,
            "python": sys.version.split()[0], "started": now()}


def relay_read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, IOError):
        return None


def harness_exits():
    out = {}
    for seat, h in (PLAN.get("harness") or {}).items():
        p = os.path.join(R, h["exit_file"])
        if not os.path.exists(p):
            out[seat] = None
            continue
        if h.get("kind") == "adapter":
            d = read_json(p) or {}
            out[seat] = {"code": 0 if d.get("ok") else (1 if d.get("ran", True) else 3), "at": d.get("finished_t"),
                         "exception": (d.get("exception") or {}).get("type")}
        else:
            txt = relay_read(p) or ""
            if txt.lstrip("-").isdigit():
                out[seat] = {"code": int(txt), "at": os.path.getmtime(p)}
            else:
                out[seat] = None
    return out


def summary():
    fin = read_json(os.path.join(R, PLAN["world_final"]))
    ready = {s: os.path.exists(os.path.join(R, p)) for s, p in (PLAN.get("seat_ready") or {}).items()}
    t = now()
    write_json(os.path.join(STATUS, "summary.json"),
               {"t": t, "job": JOB or None, "steps": {s.name: s.view() for s in STEPS}, "final": fin,
                "heartbeat": BEAT.see(fin, t),
                "harness": harness_exits(), "seats_ready": ready, "stopping": STOPPING.is_set(),
                "reclaimed": sorted(RECLAIMED)})


def step_by(name):
    for s in STEPS:
        if s.name == name:
            return s
    return None


def handle(cmd):
    """One platform command from ctlq/: kill_world, stall_world:<seconds>, reclaim, stop."""
    event("command", cmd=cmd)
    world = step_by(PLAN.get("world_step") or "world")
    if cmd == "kill_world" and world is not None:
        world.signal("KILL")
        event("world_killed", step=world.name)
    elif cmd.startswith("stall_world") and world is not None:
        secs = float(cmd.partition(":")[2] or 5)
        world.signal("STOP")
        event("world_stalled", step=world.name, seconds=secs)
        t_end = time.time() + secs
        while time.time() < t_end:                # the summary goes on (the beat it reports shows the stall)
            time.sleep(max(0.0, min(1.0, t_end - time.time())))
            summary()
        world.signal("CONT")
        event("world_resumed", step=world.name)
    elif cmd == "reclaim":
        ckpt_stop()
        for s in STEPS:
            if s.spec.get("kind") in ("seat", "sidecar", "driver"):
                RECLAIMED.add(s.name)
        for s in reversed(STEPS):
            if s.name in RECLAIMED:
                s.stop(wait_s=10)
        for seat in sorted({s.spec.get("seat") for s in STEPS if s.spec.get("seat")}):
            event("seat_reclaimed", seat=seat)
        carry_out()
        fullsave()
    elif cmd == "stop":
        STOPPING.set()


def take_commands():
    try:
        names = sorted(os.listdir(CTLQ))
    except OSError:
        return
    for n in names:
        if n.endswith(".tmp"):
            continue
        p = os.path.join(CTLQ, n)
        cmd = (relay_read(p) or "").strip()
        try:
            os.unlink(p)
        except OSError:
            continue
        if cmd:
            handle(cmd)


def wait_files(paths, timeout_s, why):
    t = time.time()
    while time.time() - t < timeout_s:
        if all(os.path.exists(os.path.join(NT, p)) for p in paths):
            return True
        for s in STEPS:
            s.poll()
            if s.ended is not None:
                event("wait_aborted", why=why, step_ended=s.name)
                return False
        take_commands()
        if STOPPING.is_set():
            return False
        time.sleep(0.5)
    event("wait_timeout", why=why, missing=[p for p in paths if not os.path.exists(os.path.join(NT, p))])
    return False


def node_credentials():
    """The model seats' credentials kept in files on the site (`remote:PATH`), read here on the node: each declared
    variable sourced from its file and appended to the world's node-local env file as RO_SEAT_ENV_<VAR>_<seat> (that
    seat's metering proxy alone gets it). credentials.json holds names and paths only; values are never logged."""
    rows = read_json(os.path.join(R, "credentials.json")) or []
    if not rows:
        return
    with open(os.path.join(NT, "world.env"), "a") as out:
        for c in rows:
            path = os.path.expanduser(c["file"])
            try:                         # never read a secret others can read (framework/run/credperm.py's rule)
                mode = os.stat(path).st_mode & 0o777
            except OSError as e:         # a mode that cannot be read is no proof of a private file: never read it
                event("credential", seat=c.get("seat"), var=c.get("var"), file=c["file"], found=False,
                      refused="its mode could not be read (%s)" % (e.strerror or type(e).__name__))
                continue
            if mode & 0o077 and os.environ.get("EO_ALLOW_OPEN_SECRETS") != "1":
                event("credential", seat=c.get("seat"), var=c.get("var"), file=c["file"], found=False,
                      refused="mode %03o: readable by its group or other users (chmod 600 it)" % mode)
                continue
            p = subprocess.run(["bash", "-c", 'set -a; . "$1" >/dev/null 2>&1 </dev/null; printenv -- "$2"', "x",
                                path, c["from"]], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               universal_newlines=True)
            val = p.stdout.rstrip("\n")
            if val and "'" not in val and "\n" not in val:
                out.write("%s='%s'\n" % (c["to"], val))
            event("credential", seat=c.get("seat"), var=c.get("var"), file=c["file"], found=bool(val))
            del val


def job_end_epoch():
    if PLAN["scheduler"] != "slurm" or not JOB:
        return None
    rc, out = sh(["squeue", "-h", "-j", JOB, "-o", "%e"], timeout=30)
    try:
        return time.mktime(time.strptime(out.strip(), "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def main():
    signal.signal(signal.SIGTERM, lambda *a: STOPPING.set())      # scancel / the job's end: stop cleanly
    for d in (STATUS, CTLQ):
        if not os.path.isdir(d):
            os.makedirs(d)
    os.umask(0o077)
    for d in PLAN.get("nt_dirs") or []:
        p = os.path.join(NT, d)
        if not os.path.isdir(p):
            os.makedirs(p)
    node = node_record()
    write_json(os.path.join(STATUS, "node.json"), node)
    event("job_start", host=node["host"], job=JOB or None, node_tmp=NT)
    secret = os.path.join(R, "world.env")              # the world's environment (the seed): node-local from now on
    if os.path.exists(secret):
        with open(secret) as f:
            text = f.read()
        fd = os.open(os.path.join(NT, "world.env"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.unlink(secret)
        del text
    if PLAN.get("sif_verify"):                         # [site] verify = job: every SIF against its provenance
        import sif_check                               # noqa: E402  (ctl/, next to this file)
        res = sif_check.check(PLAN["sif_verify"])
        write_json(os.path.join(R, "status", "sif_verify.json"), res)
        event("sif_verify", ok=res["ok"], n=len(res["sifs"]), seconds=res["seconds"],
              bad=[r["sif"] for r in res["sifs"] if not r["ok"]])
        if not res["ok"]:
            event("job_failed", why="sif_verify")
            finish()
            return 6
    node_credentials()
    for e in PLAN.get("egress") or []:                 # the gateway's only ways out: one allow-listed proxy a seat
        t = threading.Thread(target=relay.connect_proxy,
                             args=(os.path.join(NT, e["sock"]), set(e["allow"]), e.get("upstream") or None))
        t.daemon = True
        t.start()
        event("egress_proxy", seat=e.get("seat"), allow=sorted(e["allow"]), upstream=bool(e.get("upstream")))
    env = dict(os.environ, EO_R=R, EO_NT=NT)
    for cmd in PLAN.get("prepare") or []:              # e.g. each seat's writable home from its image
        p = subprocess.run(["bash", "-c", cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        event("prepare", cmd=cmd[:160], code=p.returncode, out=p.stdout[-400:] if p.returncode else "")
        if p.returncode != 0:
            event("job_failed", why="prepare")
            finish()
            return 3
    if not carry_in():
        event("job_failed", why="carry_in")
        finish()
        return 5
    end_at = job_end_epoch()
    margin = float(PLAN.get("job_end_margin_s") or 600)
    for spec in PLAN["steps"]:
        if not wait_files(spec.get("needs") or [], float(PLAN.get("ready_timeout_s") or 600), spec["name"]):
            event("job_failed", why="sockets of %s never appeared" % spec["name"])
            finish()
            return 4
        st = Step(spec)
        STEPS.append(st)
        st.start()
        summary()
    ckpt_start()
    ready_at = None
    last = 0.0
    while True:
        for s in STEPS:
            s.poll()
        take_commands()
        if ready_at is None and all(os.path.exists(os.path.join(R, p)) for p in (PLAN.get("seat_ready") or {}).values()):
            ready_at = now()
            event("ready")
        if time.time() - last >= 2:
            summary()
            last = time.time()
        if STOPPING.is_set():
            break
        if end_at and time.time() > end_at - margin:
            event("job_time_limit", end_at=end_at)
            write_json(os.path.join(R, "mgmt", "cmd-9999-timelimit.json"),
                       {"op": "abort", "reason": "job_time_limit", "where": "backend"})
            time.sleep(min(240, max(0.0, end_at - time.time() - 60)))
            break
        world = step_by(PLAN.get("world_step") or "world")
        if world is not None and not world.alive() and world.ended and time.time() - world.ended > \
                float(PLAN.get("orphan_s") or 3600):
            event("orphaned", why="the world ended and nobody stopped the job")
            break
        time.sleep(0.5)
    finish()
    return 0


def finish():
    STOPPING.set()
    ckpt_stop()
    for s in reversed(STEPS):
        if s.spec.get("kind") != "world":
            s.stop(wait_s=10)
    for s in STEPS:
        s.stop(wait_s=20)
    carry_out()
    fullsave(wait=True)
    summary()
    event("job_end")
    if not PLAN.get("keep_node_tmp"):
        subprocess.run(["rm", "-rf", NT])
    write_json(os.path.join(STATUS, "done.json"), {"t": now()})


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        event("controller_error", error=repr(e)[:400])
        finish()
        raise
