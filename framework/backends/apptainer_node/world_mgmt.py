#!/usr/bin/env python3
"""The Host's management channel inside the world container of an apptainer match (the docker backends use `docker
exec` into the world; here the platform drops command files into /eo/mgmt, a directory only the world mounts).

    world_mgmt.py MGMT_DIR

cmd-<n>.json, oldest first:
  {"op": "abort", "reason", "where", ...}   the request written to RO_ABORT_FILE (/data/abort.json), then SIGUSR2 to
                                            the Host (core 0.4.0: the platform ends the match, a platform fault)
  {"op": "session_event", "line": {...}}    one line appended to /data/session_events.jsonl, then SIGUSR1 (core
                                            0.4.0's session channel: a seat's harness exited; the match goes on)
  {"op": "signal", "sig": "USR1"}           a bare signal to the Host
  {"op": "exec", "cmd": "...", "id": "x"}   a shell command in the world (the fingerprint's numeric probe); its exit
                                            code and output in out-<id>.json
Every command's outcome is appended to done.jsonl. Standard library only.
"""
import json
import os
import signal
import subprocess
import sys
import time

D = sys.argv[1] if len(sys.argv) > 1 else "/eo/mgmt"
DATA = os.environ.get("RCB_DATA") or "/data"
ABORT = os.environ.get("RO_ABORT_FILE") or os.path.join(DATA, "abort.json")
EVENTS = os.environ.get("RO_SESSION_EVENTS") or os.path.join(DATA, "session_events.jsonl")


def host_pid():
    for _ in range(60):
        try:
            with open(os.path.join(DATA, "server.pid")) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            time.sleep(1)
    return None


def kill(sig):
    pid = host_pid()
    if pid is None:
        return "no server.pid"
    os.kill(pid, sig)
    return "ok"


def run(cmd):
    op = cmd.get("op")
    if op == "abort":
        with open(ABORT, "w") as f:
            json.dump({k: v for k, v in cmd.items() if k != "op"}, f)
        return kill(signal.SIGUSR2)
    if op == "session_event":
        with open(EVENTS, "a") as f:
            f.write(json.dumps(cmd.get("line") or {}) + "\n")
        return kill(signal.SIGUSR1)
    if op == "signal":
        return kill(getattr(signal, "SIG" + str(cmd.get("sig") or "USR1")))
    if op == "exec":
        p = subprocess.run(["bash", "-c", cmd.get("cmd") or "true"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True, timeout=float(cmd.get("timeout") or 120))
        out = {"code": p.returncode, "stdout": p.stdout[-200000:], "stderr": p.stderr[-4000:]}
        tmp = os.path.join(D, f"out-{cmd.get('id')}.json.tmp")
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, os.path.join(D, f"out-{cmd.get('id')}.json"))
        return f"exit {p.returncode}"
    return f"unknown op {op!r}"


def main():
    while True:
        try:
            names = sorted(n for n in os.listdir(D) if n.startswith("cmd-") and n.endswith(".json"))
        except OSError:
            names = []
        for n in names:
            p = os.path.join(D, n)
            try:
                with open(p) as f:
                    cmd = json.load(f)
                os.unlink(p)
            except (OSError, ValueError):
                continue
            try:
                res = run(cmd)
            except Exception as e:  # noqa: BLE001
                res = f"error {e!r}"[:300]
            with open(os.path.join(D, "done.jsonl"), "a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "cmd": n, "op": cmd.get("op"), "result": res}) + "\n")
        time.sleep(0.5)


if __name__ == "__main__":
    main()
