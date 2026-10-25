"""Tests of `game program` (core 0.4.8): start a program detached, replace it, stop it, never the caller's shell.

The case that went wrong by hand (10-23, three matches): `pkill -f runner.py` matched the agent's own shell, whose
command line held the pattern, and killed the session. Here the caller (this test process) and its shell must survive
every stop, the replaced program's whole process group must be gone, and every start must be a launch row that the
program's acts carry into the deploy record. Run in the sim image (core/tests, no network):
    docker run --rm --network none --memory 2g --pids-limit 256 -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \
        python3 core/tests/test_program_cmd.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import client, deploys  # noqa: E402

# A program with a child of its own (both must go with the group); it writes its pid and the child's pid.
PROG = """import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
open(sys.argv[1], "w").write(f"{os.getpid()} {child.pid} {os.environ.get('RO_PROGRAM_LAUNCH')}")
time.sleep(120)
"""


def alive(pid):
    return client._alive(pid)


def until(pred, timeout=10.0):
    t = time.time()
    while not pred():
        if time.time() - t > timeout:
            raise AssertionError("timed out")
        time.sleep(0.02)


class Seat:
    """A temporary program directory as the seat's RO_PROGRAM_DIR."""

    def __enter__(self):
        self.d = Path(tempfile.mkdtemp(prefix="ro_prog_"))
        self.old = os.environ.get("RO_PROGRAM_DIR")
        os.environ["RO_PROGRAM_DIR"] = str(self.d)
        (self.d / "prog.py").write_text(PROG)
        return self.d

    def __exit__(self, *a):
        for f in (self.d / ".ro_program").glob("*.json"):
            try:
                client.program_stop(f.stem, grace_s=1)
            except Exception:  # noqa: BLE001
                pass
        if self.old is None:
            os.environ.pop("RO_PROGRAM_DIR", None)
        else:
            os.environ["RO_PROGRAM_DIR"] = self.old


def pids_of(path: Path):
    until(lambda: path.exists() and len(path.read_text().split()) == 3)
    a, b, n = path.read_text().split()
    return int(a), int(b), n


def test_start_restart_stop():
    with Seat() as d:
        out1, out2 = d / "p1.txt", d / "p2.txt"
        r1 = client.program_start(f"{sys.executable} prog.py {out1}", cwd=str(d))
        assert "exited" not in r1, r1
        p1, c1, n1 = pids_of(out1)
        assert n1 == "1" and r1["n"] == 1 and r1["pgid"] == r1["pid"], r1     # a process group (session) of its own
        assert client._stat(p1)[3] != client._stat(os.getpid())[3]           # not in the caller's session
        try:
            client.program_start(f"{sys.executable} prog.py {out2}", cwd=str(d))
            raise AssertionError("a second start under the same name must be refused")
        except RuntimeError:
            pass
        r2 = client.program_restart(f"{sys.executable} prog.py {out2}", cwd=str(d), grace_s=2)
        p2, c2, n2 = pids_of(out2)
        assert not alive(p1) and not alive(c1), "the replaced program's group must be gone"
        assert alive(p2) and alive(c2) and alive(os.getpid())
        assert r2["n"] == 2 and n2 == "2" and r2["replaced"][0]["how"] == "process_group", r2
        assert r2["replaced"][0]["processes"] >= 2 and r2["replaced"][0]["signal"] == "TERM", r2
        st = client.program_status()
        assert st["running"] and st["pid"] == r2["pid"], st
        rows = [json.loads(x) for x in (d / ".ro_program" / "launches.jsonl").read_text().splitlines()]
        assert [r["n"] for r in rows] == [1, 2] and rows[1]["replaced"] and rows[0]["program_sha"], rows
        assert "launch 2" in (d / "program.log").read_text()
        s = client.program_stop(grace_s=2)
        assert s["stopped"] and not alive(p2) and not alive(c2), s
        assert client.program_status()["running"] is False


def test_term_ignored_then_kill():
    with Seat() as d:
        (d / "stubborn.py").write_text("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                                       "time.sleep(120)\n")
        r = client.program_start([sys.executable, "stubborn.py"], name="stub", cwd=str(d), check_s=0.3)
        assert "exited" not in r, r
        s = client.program_stop("stub", grace_s=0.5)
        assert s["stopped"] and s["signal"] == "KILL" and not alive(r["pid"]), s


def test_never_the_callers_shell():
    with Seat() as d:
        # this process and its parents are refused outright
        s = client.program_stop(pid=os.getpid(), grace_s=0.5)
        assert s["stopped"] is False and "refused" in s["error"] and alive(os.getpid()), s
        # a program started by hand without a session of its own shares the caller's process group: only it and its
        # descendants are stopped, never the group (which holds the caller)
        out = d / "hand.txt"
        hand = subprocess.Popen([sys.executable, str(d / "prog.py"), str(out)])
        p, c, _ = pids_of(out)
        assert client._stat(p)[2] == os.getpgrp()
        r = client.program_restart(f"{sys.executable} prog.py {d / 'new.txt'}", cwd=str(d), pid=p, grace_s=2)
        hand.wait(timeout=5)
        assert not alive(c) and alive(os.getpid()), r
        assert r["replaced"][0]["how"] == "process_tree", r
        pids_of(d / "new.txt")


def test_early_exit_reported():
    with Seat() as d:
        r = client.program_start(f"{sys.executable} -c 'import nosuchmodule'", name="bad", cwd=str(d))
        assert r.get("exited") not in (None, 0) and "nosuchmodule" in r.get("log_tail", ""), r


def test_launch_in_deploy_record():
    """The program's acts carry its launch: X-RO-Proc {"program", "launch"} -> the deploy row's proc."""
    with Seat() as d:
        out = d / "hdr.txt"
        code = ("import json, sys; sys.path.insert(0, %r); from core import client; "
                "open(%r, 'w').write(json.dumps(client.Ident('client').headers()))" % (str(ROOT), str(out)))
        client.program_start([sys.executable, "-c", code], name="probe", cwd=str(d), check_s=0)
        until(lambda: out.exists() and out.read_text())
        h = json.loads(out.read_text())
        proc = json.loads(h["X-RO-Proc"])
        assert proc["program"] == "probe" and proc["launch"] == 1, proc
        ident = deploys.from_headers(h)
        assert ident["proc"]["program"] == "probe" and ident["proc"]["launch"] == 1, ident
        row = deploys.Deploys().client("A", ident, 5)
        assert row["proc"]["launch"] == 1 and row["actor"] == "program", row
    # the agent's own shell carries none
    assert "launch" not in json.loads(client.Ident("client").headers()["X-RO-Proc"])


def test_game_command():
    """`game program ...` from a shell: JSON out, exit status, the help names it."""
    with Seat() as d:
        src = (ROOT / "core" / "game.py").read_text().replace("@@COMMANDS@@", "{}").replace("@@SHORTCUTS@@", "")
        (d / "game").write_text(src)           # as tools/generate.py fills it in for the seat
        game = [sys.executable, str(d / "game")]
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        o = subprocess.run(game + ["program", "start", "--name", "g", "--", sys.executable, "prog.py",
                                   str(d / "g.txt")], cwd=d, env=env, capture_output=True, text=True, timeout=30)
        assert o.returncode == 0, o.stderr
        assert json.loads(o.stdout)["name"] == "g"
        pids_of(d / "g.txt")
        o = subprocess.run(game + ["program", "status"], cwd=d, env=env, capture_output=True, text=True, timeout=30)
        assert [p["name"] for p in json.loads(o.stdout)["programs"]] == ["g"], o.stdout
        o = subprocess.run(game + ["program", "stop", "--name", "g", "--grace", "2"], cwd=d, env=env,
                           capture_output=True, text=True, timeout=30)
        assert o.returncode == 0 and json.loads(o.stdout)["stopped"], o.stdout
    assert "game program restart" in (ROOT / "core" / "game.py").read_text()


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for name, f in tests:
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)")
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
