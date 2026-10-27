#!/usr/bin/env python3
"""A stand-in harness that ends the way Codex 0.158 with unified exec ends (harness_exit_1022: seen in a match and
reproduced with the real binary against a scripted model): every tool command runs as `bash -c` in a process group
of its own, a command still running after its yield window is kept running, and when the harness exits it SIGKILLs
every process group it started, the command finished or not. A program the agent started in a session of its own
(framework/task/instruction.py DETACH) is out of its reach; anything else it started ends with it.

    tool_killing_harness.py [--yield-s S] COMMAND...
Standard library only (it runs inside a seat container in the tests).
"""
import os
import signal
import subprocess
import sys
import time


def main(argv):
    yield_s = 1.0
    if argv[:1] == ["--yield-s"]:
        yield_s, argv = float(argv[1]), argv[2:]
    groups = []
    for cmd in argv:
        p = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        groups.append(p.pid)
        try:
            p.wait(timeout=yield_s)
        except subprocess.TimeoutExpired:
            pass                                   # a running command stays the harness's (a background terminal)
    for g in groups:                               # the harness ends: every group it started, SIGKILL
        try:
            os.killpg(g, signal.SIGKILL)
        except OSError:
            pass
    time.sleep(0.2)
    print("harness exited; killed process groups", groups, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
