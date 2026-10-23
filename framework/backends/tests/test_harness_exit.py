#!/usr/bin/env python3
"""A program outlives the agent's session (decided rule 3; harness_exit_1022): the harness exits, the program the
agent started the way the instruction says (framework/task/instruction.py DETACH: a session of its own) keeps acting
until the match ends, and it ends with the seat when the seat is reclaimed at match end + grace.

The harness is a stand-in that ends the way Codex 0.158 with unified exec ends (tool_killing_harness.py: it SIGKILLs
every process group it started); it runs through the real seat driver (a child process, model_seats.spawn) and the
real seat environments. Two controls show the stand-in is that harsh: a command still running in the foreground and a
program put in the background with `&` alone both end with the harness.

  ExecChannelSeat   the seat environment of ApptainerBackend (exec_agent.py on a unix socket, here on this host)
  DockerSeat        the seat environment of ComposeBackend (docker exec into a seat-like container: no network,
                    a non-root user, --pids-limit / --memory), then the reclaim's own steps (the driver stopped, the
                    seat container stopped): nothing of the program is left. Needs docker and an image with bash and
                    python3 already present ($EO_TEST_SEAT_IMAGE, default python:3.12-slim; never pulled)

    python3 framework/backends/tests/test_harness_exit.py
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import model_seats as ms  # noqa: E402
from framework.task.instruction import DETACH  # noqa: E402

NODE = REPO / "framework" / "backends" / "apptainer_node"
IMAGE = os.environ.get("EO_TEST_SEAT_IMAGE", "python:3.12-slim")


def program(work: str, tag: str) -> str:
    """A stand-in for the agent's controller: it records its pid, then acts every 0.2 s (one line per act)."""
    loop = f"echo $$ > {work}/pid_{tag}; while :; do echo act >> {work}/acts_{tag}; sleep 0.2; done"
    return "sh -c " + shlex.quote(loop)


def tools(work: str) -> list[str]:
    """The agent's three ways of starting its program, as the harness's tool commands."""
    return [DETACH.format(command=program(work, "detached"), log=f"{work}/detached.log"),
            program(work, "background") + " &",
            program(work, "foreground")]


class SeatCase:
    """The scenario on one seat environment; a subclass gives the container, a reader and the reclaim."""
    container: str = ""
    user = None
    work: str = ""

    def read(self, name: str) -> str:
        raise NotImplementedError

    def alive(self, pid: int) -> bool:
        raise NotImplementedError

    def acts(self, tag: str) -> int:
        return len(self.read(f"acts_{tag}").splitlines())

    def pid(self, tag: str) -> int:
        return int(self.read(f"pid_{tag}").strip() or 0)

    def spec(self, d: Path) -> dict:
        (d / "instr.md").write_text("play well")
        return {"seat": "A", "container": self.container, "service": "seat_a", "user": self.user,
                "import_path": "framework.backends.tests.standin_adapter:ToolKillingStandIn", "model_name": "m/x",
                "kwargs": {"work": self.work, "tools": json.dumps(tools(self.work))},
                "instruction_file": str(d / "instr.md"), "logs_dir": str(d / "host"), "status_dir": str(d / "st"),
                "setup_timeout_s": 30, "session_id": "p__seat_A"}

    def harness_exits(self, d: Path):
        """The seat driver runs the harness to its exit (an event: exit.json), as the backend drives it."""
        spec = self.spec(d)
        drv = ms.spawn(sys.executable, spec, Path(spec["status_dir"]))
        ms.await_setup({"A": drv}, 60, poll_s=0.1)
        ms.tell_run(drv)
        self.assertEqual(drv.proc.wait(120), 0, ms.tail(drv.dir / "driver.log", 2000))
        ex = ms.exit_record(drv)
        self.assertTrue(ex["ran"] and ex["ok"], ex)
        self.assertIn("harness exited", (d / "host" / "harness.txt").read_text())
        return drv

    def check_after_exit(self) -> dict:
        pids = {t: self.pid(t) for t in ("detached", "background", "foreground")}
        self.assertTrue(all(pids.values()), pids)
        time.sleep(0.5)
        # the controls: the harness took the foreground command and the `&` program with it
        self.assertFalse(self.alive(pids["foreground"]), "the foreground command outlived the harness")
        self.assertFalse(self.alive(pids["background"]), "the `&` program outlived the harness")
        stopped = {t: self.acts(t) for t in ("background", "foreground")}
        # the detached program plays on: alive, and still acting, several times over
        before = self.acts("detached")
        for _ in range(3):
            time.sleep(1.0)
            self.assertTrue(self.alive(pids["detached"]), "the detached program ended with the harness")
            now = self.acts("detached")
            self.assertGreater(now, before, "the detached program stopped acting after the harness exit")
            before = now
        self.assertEqual(stopped, {t: self.acts(t) for t in ("background", "foreground")})
        return pids


class ExecChannelSeat(SeatCase, unittest.TestCase):
    def setUp(self):
        if not shutil.which("setsid"):
            self.skipTest("no setsid on this host")
        self.tmp = tempfile.TemporaryDirectory(prefix="eo-hx-")
        self.sock = os.path.join(self.tmp.name, "exec.sock")
        self.agent = subprocess.Popen([sys.executable, str(NODE / "exec_agent.py"), self.sock],
                                      stderr=subprocess.DEVNULL, start_new_session=True)
        t = time.time()
        while not os.path.exists(self.sock) and time.time() - t < 10:
            time.sleep(0.05)
        self.container = "unix:" + self.sock
        self.work = os.path.join(self.tmp.name, "seat")
        self.pids = {}

    def tearDown(self):
        for tag in ("detached", "background", "foreground"):       # this test's own programs, by pid
            try:
                pid = self.pid(tag)
            except (OSError, ValueError):
                continue
            if pid and self.alive(pid):
                os.kill(pid, 9)
        self.agent.kill()
        self.agent.wait()
        self.tmp.cleanup()

    def read(self, name: str) -> str:
        try:
            return Path(self.work, name).read_text()
        except OSError:
            return ""

    def alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        try:                                       # a zombie (exited, its parent not reaped yet) is not alive
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    def test_the_detached_program_outlives_the_harness(self):
        with tempfile.TemporaryDirectory() as d:
            drv = self.harness_exits(Path(d))
            self.check_after_exit()
            ms.stop(drv)                           # the reclaim stops the driver: the program is not its child
            time.sleep(0.5)
            self.assertTrue(self.alive(self.pid("detached")))


def _image_present(image: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0


@unittest.skipUnless(shutil.which("docker"), "no docker")
class DockerSeat(SeatCase, unittest.TestCase):
    user = "1000"

    def setUp(self):
        if not _image_present(IMAGE):
            self.skipTest(f"{IMAGE} is not present (set EO_TEST_SEAT_IMAGE to an image with bash and python3)")
        self.name = f"eo-hx-test-{uuid.uuid4().hex[:10]}"
        r = subprocess.run(["docker", "run", "-d", "--name", self.name, "--network", "none", "--pids-limit", "64",
                            "--memory", "256m", "--cpus", "1", "--user", self.user, IMAGE, "sh", "-c",
                            "sleep infinity"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.container = r.stdout.strip()
        self.work = "/tmp/eo_hx"

    def tearDown(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)      # this test's own container

    def sh(self, cmd: str, user: str = "root") -> subprocess.CompletedProcess:
        return subprocess.run(["docker", "exec", "-u", user, self.container, "sh", "-c", cmd], capture_output=True,
                              text=True, timeout=60)

    def read(self, name: str) -> str:
        return self.sh(f"cat {self.work}/{name} 2>/dev/null").stdout

    def alive(self, pid: int) -> bool:
        st = self.sh(f"cat /proc/{pid}/stat 2>/dev/null").stdout
        return bool(st) and st.rsplit(")", 1)[1].split()[0] != "Z"

    def running(self) -> bool:
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self.container], capture_output=True,
                           text=True)
        return r.stdout.strip() == "true"

    def test_the_detached_program_outlives_the_harness_and_ends_with_the_seat(self):
        with tempfile.TemporaryDirectory() as d:
            drv = self.harness_exits(Path(d))
            self.check_after_exit()
            # match end + grace: ComposeBackend._reclaim stops the drivers, then every seat container (`stop -t 10`)
            ms.stop(drv)
            time.sleep(0.5)
            self.assertTrue(self.alive(self.pid("detached")), "stopping the driver must not stop the program")
            r = subprocess.run(["docker", "stop", "-t", "10", self.container], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(self.running(), "the seat container still runs after the reclaim")
            top = subprocess.run(["docker", "top", self.container], capture_output=True, text=True)
            self.assertNotEqual(top.returncode, 0, top.stdout)         # no process left in the seat


if __name__ == "__main__":
    unittest.main()
