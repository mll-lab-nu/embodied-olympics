#!/usr/bin/env python3
"""After a local apptainer match's job controller (jobctl.py) is gone: whatever its steps left on this machine ends.

    reap.py RUN_DIR

The submit side (ApptainerBackend.release) runs it on the node once the job is DONE, on the local scheduler only
(Slurm ends a job's steps with the job). jobctl.py stops every step and what the step started in the background
(Step.reap); this is the backstop for a controller that never got to its end (SIGKILL after Scheduler.cancel's 60 s,
a crash of the machine's Python): each step's systemd scope (eo-<slug>-<step>.scope, the name is the run's own) and
each step's process group (its id is the pid status/events.jsonl recorded at step_start) get SIGTERM, then SIGKILL.
A process group is signalled only while one of its members still carries this run's directory in its environment
(EO_R, set on every step's process): a pid the system gave to someone else since is never touched.

Prints one JSON object: {"reaped": [step, ...], "left": [step, ...]}. Standard library only, Python >= 3.6.
"""
import json
import os
import signal
import subprocess
import sys
import time


def sh(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                           timeout=timeout)
        return p.returncode, p.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, str(e)


def unit(plan, name):
    return "eo-%s-%s.scope" % (plan["slug"][:40], name)


def scope_active(plan, name):
    if plan.get("local_limits") != "systemd":
        return False
    rc, out = sh(["systemctl", "--user", "is-active", unit(plan, name)], timeout=30)
    return out.strip() in ("active", "activating", "deactivating", "reloading")


def group_members(pgid):
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % d) as f:
                st = f.read()
            if int(st[st.rindex(")") + 2:].split()[2]) == pgid:
                out.append(int(d))
        except (OSError, IOError, ValueError, IndexError):
            continue
    return out


def ours(pid, rdir):
    try:
        with open("/proc/%d/environ" % pid, "rb") as f:
            env = f.read().split(b"\0")
    except (OSError, IOError):
        return False
    return ("EO_R=" + rdir).encode() in env


def group_ours(pgid, rdir):
    return any(ours(p, rdir) for p in group_members(pgid))


def step_pids(rdir):
    pids = {}
    try:
        with open(os.path.join(rdir, "status", "events.jsonl")) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("ev") == "step_start" and e.get("pid"):
                    pids[e["step"]] = int(e["pid"])
    except (OSError, IOError):
        pass
    return pids


def lingering(plan, rdir, name, pgid):
    return scope_active(plan, name) or bool(pgid and group_ours(pgid, rdir))


def reap(rdir, term_wait_s=10.0, kill_wait_s=20.0):
    rdir = os.path.abspath(rdir)
    with open(os.path.join(rdir, "job.json")) as f:
        plan = json.load(f)
    pids = step_pids(rdir)
    names = [s["name"] for s in plan.get("steps") or []]
    found = [n for n in names if lingering(plan, rdir, n, pids.get(n))]
    for sig, wait in (("TERM", term_wait_s), ("KILL", kill_wait_s)):
        for n in found:
            if plan.get("local_limits") == "systemd":
                sh(["systemctl", "--user", "kill", "--signal=" + sig, unit(plan, n)], timeout=60)
            pg = pids.get(n)
            if pg and group_ours(pg, rdir):
                try:
                    os.killpg(pg, getattr(signal, "SIG" + sig))
                except OSError:
                    pass
        t = time.time()
        while time.time() - t < wait and any(lingering(plan, rdir, n, pids.get(n)) for n in found):
            time.sleep(0.5)
    for n in found:
        if plan.get("local_limits") == "systemd":
            sh(["systemctl", "--user", "stop", unit(plan, n)], timeout=120)
            sh(["systemctl", "--user", "reset-failed", unit(plan, n)], timeout=30)
    left = [n for n in found if lingering(plan, rdir, n, pids.get(n))]
    return {"reaped": [n for n in found if n not in left], "left": left}


if __name__ == "__main__":
    print(json.dumps(reap(sys.argv[1]), sort_keys=True))
