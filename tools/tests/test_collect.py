"""The verifier's collect hook (tools/generate.py verifier_collect: [[verifier.collect]] of every generated task.toml)
run for real against a stand-in Host in a scratch directory (no docker):

  * the match ends on its own while the hook waits: the hook returns once final.json is graded (no fixed ~10 min
    wait, no abort), after telling the Host that the sessions ended (SIGUSR1: an event, the match goes on);
  * the match does not end by t0 + the wall cap + the margin (the bound shortened here): the hook ends it through the
    management channel (/data/abort.json + SIGUSR2: a platform fault) and returns once that is graded.

    python3 tools/tests/test_collect.py
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import generate  # noqa: E402
import sportlib  # noqa: E402

HOST = textwrap.dedent("""
    import json, os, signal, sys, time
    data, end_after = sys.argv[1], float(sys.argv[2])
    seen = []
    def put(name, obj):                  # tmp + rename, as the real Host writes final.json (core/service.py): a
        tmp = data + "/" + name + ".tmp"  # reader (the hook's grep, the test) never sees a truncated file
        with open(tmp, "w") as f:
            f.write(json.dumps(obj))
        os.replace(tmp, data + "/" + name)
    def final(**kw):
        d = {"phase": "running", "graded_ready": False, "t0": {"epoch": T0, "source": "barrier"}}
        d.update(kw)
        put("final.json", d)
    T0 = int(time.time())
    final()
    def usr1(*a):
        seen.append("USR1")
    def usr2(*a):
        seen.append("USR2")
        why = json.load(open(data + "/abort.json"))
        final(phase="over", graded_ready=True, reason="aborted", abort=why)
    signal.signal(signal.SIGUSR1, usr1)
    signal.signal(signal.SIGUSR2, usr2)
    open(data + "/server.pid", "w").write(str(os.getpid()))
    t = time.time()
    while time.time() - t < 60:
        if end_after >= 0 and time.time() - t > end_after and "USR2" not in seen:
            final(phase="over", graded_ready=True, reason="match_over")
            end_after = -1
        put("signals.json", seen)
        time.sleep(0.1)
""")


def hook(bound_s: int | None = None) -> str:
    """The hook of the first generated task, its /data made a parameter and (optionally) its bound shortened."""
    sport = next(s for s in generate.generated_sports([]) if generate.tasks_of(s))
    tid, t = generate.tasks_of(sport)[0]
    command, timeout = generate.verifier_collect(sportlib.decl(sport), t)
    command = tomllib.loads(f'c = "{command}"')["c"]          # as Harbor reads it from task.toml
    assert timeout > generate.agent_timeout(t), (timeout, generate.agent_timeout(t))   # the verifier may wait it out
    if bound_s is not None:
        command, n = re.subn(r"\+ [0-9]+ \)\)", f"+ {bound_s} ))", command)
        assert n == 1, command
    return command


def run(command: str, end_after: float) -> tuple[float, dict, list, Path]:
    d = Path(tempfile.mkdtemp(prefix="eo-collect-"))
    host = subprocess.Popen([sys.executable, "-c", HOST, str(d), str(end_after)])
    try:
        for _ in range(50):
            if (d / "server.pid").is_file():
                break
            time.sleep(0.1)
        t = time.time()
        r = subprocess.run(["bash", "-c", command.replace("/data/", f"{d}/")], capture_output=True, text=True,
                           timeout=120, env={**os.environ, "RCB_RENDER_VIDEO": "0"})
        took = time.time() - t
        time.sleep(0.3)
        final = json.loads((d / "final.json").read_text())
        signals = json.loads((d / "signals.json").read_text())
        assert r.returncode == 0, r.stderr
        return took, final, signals, d
    finally:
        host.send_signal(signal.SIGTERM)
        host.wait(timeout=10)


def test_the_hook_waits_for_the_match_to_end():
    took, final, signals, d = run(hook(), end_after=3.0)
    assert 2.5 < took < 10, took                       # until the match ended (not a fixed wait, not at once)
    assert final["reason"] == "match_over" and final["graded_ready"], final
    assert signals == ["USR1"], signals                # the sessions ended; never an abort
    assert not (d / "abort.json").exists()


def test_past_the_bound_the_platform_ends_the_match():
    took, final, signals, d = run(hook(bound_s=3), end_after=-1)
    assert 1.0 < took < 15, took                       # t0 + the (shortened) bound: t0 is the Host's, a bit earlier
    assert signals == ["USR1", "USR2"], signals        # the management channel, not the session event
    assert json.loads((d / "abort.json").read_text()) == {"reason": "wall_cap_exceeded", "where": "verifier"}
    assert final["reason"] == "aborted" and final["graded_ready"], final


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok  ", name)
    print(f"{n}/{n} passed")
