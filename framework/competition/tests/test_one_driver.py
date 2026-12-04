#!/usr/bin/env python3
"""One `eo comp run` per competition (robustness finding B1, 12-03): two drivers started on one competition played a
fixture twice and wrote two valid verdicts. Now the first driver holds STATE/.lock; the second is refused in one
sentence naming the holder, before anything is played; `eo comp status` says whether a driver runs. The ledger's
refusal of a run reported after the fixture's result is one sentence too. The matches run on the fake backend (the
test harness of the finding: a match takes FAKE_S seconds), the example time trial's competition definition.

    python3 framework/competition/tests/test_one_driver.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.competition import cli, driver as drv  # noqa: E402
from framework.competition.ledger import Ledger, LedgerError  # noqa: E402

CHILD = """
import os, sys, time
sys.path.insert(0, sys.argv.pop(1))
os.environ.setdefault("EO_MAX_LOAD", "1000000"); os.environ["EO_OFFICIAL_HOSTS"] = ""
from unittest import mock
import framework.backends as B
from framework.backends.fake import FakeBackend
from framework.run import judging
from framework.run.tests.test_run import legacy_from_final
mock.patch.object(judging.LegacyJudge, "run_grader", lambda self_, d, t: legacy_from_final(d, t)).start()
_wait = FakeBackend.wait
def slow_wait(self, h, deadline):
    time.sleep(float(os.environ.get("FAKE_S", "6"))); return _wait(self, h, deadline)
FakeBackend.wait = slow_wait
B.make = lambda kind, **o: FakeBackend()
import framework.competition.runner_port as rp      # the fake Runs record the compose backend: no containers of theirs
rp.FrameworkRunner._containers = staticmethod(lambda project: [])
from framework import cli
sys.exit(cli.main(sys.argv[1:]))
"""


def eo(*argv) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, out.getvalue() + err.getvalue()


class OneDriver(unittest.TestCase):
    def setUp(self, max_runs=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.state, self.runs = self.d / "state", self.d / "runs"
        definition = REPO / "competitions" / "example-time-trial.yaml"
        if max_runs is not None:                               # the example with another rerun budget
            rec = json.loads(definition.read_text())
            rec["rerun"]["max_runs"] = max_runs
            definition = self.d / "tt.json"
            definition.write_text(json.dumps(rec))
        rc, out = eo("plan", str(definition), "--state", str(self.state))
        self.assertEqual(rc, 0, out)
        self.env = {**os.environ, "RCB_POOL_LEDGER": str(self.d / "pool.json"),
                    "EO_RUNS_DIR": str(self.runs), "FAKE_S": "6"}

    def tearDown(self):
        self.tmp.cleanup()

    def child(self) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-c", CHILD, str(REPO), "comp", "run", str(self.state),
                                 "--runs", str(self.runs), "--max", "1"], env=self.env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def test_a_second_driver_is_refused_and_one_verdict_is_written(self):
        first = self.child()
        try:
            t0 = time.time()
            while drv.driver_alive(self.state) is None:
                self.assertIsNone(first.poll(), first.communicate()[1][-2000:] if first.poll() is not None else "")
                self.assertLess(time.time() - t0, 120, "the first driver never took the lock")
                time.sleep(0.2)
            rc, out = eo("status", str(self.state))
            self.assertIn(f"driver: running (pid {first.pid} on ", out)
            second = self.child()
            _, err2 = second.communicate(timeout=120)
            self.assertEqual(second.returncode, 2, err2)
            self.assertIn("another `eo comp run` holds this competition", err2)
            self.assertIn(f"pid {first.pid} on ", err2)
            self.assertNotIn("Traceback", err2)
            _, err1 = first.communicate(timeout=300)
            self.assertEqual(first.returncode, 0, err1[-3000:])
        finally:
            if first.poll() is None:
                first.kill()
        verdicts = [json.loads(p.read_text()) for p in self.runs.glob("*/run-*/verdict.json")]
        self.assertEqual([v.get("valid") for v in verdicts], [True])                  # exactly one valid verdict
        runs = [e for e in Ledger(self.state).events() if e["type"] == "run"]
        self.assertEqual(len(runs), 1)
        self.assertIsNone(drv.driver_alive(self.state))
        rc, out = eo("status", str(self.state))
        self.assertNotIn("driver:", out)                       # nothing running, nothing left running

    def test_a_driver_killed_mid_fixture_then_restarted(self):
        """SIGKILL during the match: the restarted driver takes over, closes the Run the dead one left under way
        (in-process: nothing of it still plays; recorded as abandoned, no try), plays the fixture again and records
        its result: exactly one valid verdict, the fixture resolved in the ledger, exit 0 (max_runs 2)."""
        self.kill_and_restart()

    def test_with_no_rerun_the_killed_fixture_is_still_played(self):
        """max_runs 1 (`eo comp define --reruns 0`): the abandoned Run used no try, so the fixture is played and
        resolved, never `no_result` because of the driver's crash."""
        self.tearDown()
        self.setUp(max_runs=1)
        self.kill_and_restart()

    def kill_and_restart(self):
        import signal  # noqa: PLC0415
        first = self.child()
        t0 = time.time()
        rec = lambda: json.loads(p.read_text()) if (p := next(iter(self.runs.glob("*/run-1/run.json")), None)) else {}  # noqa: E731
        while (rec() or {}).get("state") != "running":
            self.assertIsNone(first.poll(), "the first driver ended before its match ran")
            self.assertLess(time.time() - t0, 120)
            time.sleep(0.2)
        os.kill(first.pid, signal.SIGKILL)                     # our own child
        first.communicate(timeout=60)
        second = self.child()
        _, err = second.communicate(timeout=300)
        self.assertEqual(second.returncode, 0, err[-3000:])
        self.assertIn("did not end cleanly; this one takes over", err)
        verdicts = [json.loads(p.read_text()) for p in self.runs.glob("*/run-*/verdict.json")]
        self.assertEqual([v.get("valid") for v in verdicts], [True])
        fid = next(self.runs.glob("*/run-1")).parent.name
        self.assertTrue((self.runs / fid / "run-1" / "platform" / "abandoned.json").is_file())
        rows = {r.fixture_id: r for r in Ledger(self.state).state.ordered_rows()}
        self.assertEqual(rows[fid].status, "resolved")
        self.assertEqual(rows[fid].final_run, f"{fid}/run-2")
        rc, out = eo("status", str(self.state))
        self.assertIn(f"{fid}/run-1:abandoned {fid}/run-2:valid", out)
        rec2 = json.loads((self.runs / fid / "run-2" / "run.json").read_text())
        self.assertIsNone(rec2.get("rerun_of"))                # run-2 is the fixture's first try, its reruns intact

    def test_a_driver_that_ended_leaves_no_lock(self):
        """The lock is the open file's: a driver that died (however) left only its text; the next one takes over."""
        lk = drv.lock_state(self.state)
        self.assertIsNotNone(drv.driver_alive(self.state))
        lk.close()                                             # the process ending does the same
        self.assertIsNone(drv.driver_alive(self.state))
        again = drv.lock_state(self.state)
        self.assertEqual(again.taken_over, drv.driver_text(drv.this_driver()))
        drv.release_state(again)                               # a clean end clears the holder's text
        self.assertEqual((self.state / drv.LOCK_FILE).read_text(), "")

    def test_status_says_no_driver_runs_a_running_fixture(self):
        led = Ledger(self.state)
        fid = next(r.fixture_id for r in led.state.ordered_rows() if r.status == "ready")
        led.append("start", fixture_id=fid)
        rc, out = eo("status", str(self.state))
        self.assertIn("driver: none running; a fixture shown running was left by a driver that stopped", out)

    def test_a_run_reported_after_the_result_is_one_sentence(self):
        led = Ledger(self.state)
        fid = next(r.fixture_id for r in led.state.ordered_rows() if r.status == "ready")
        led.append("start", fixture_id=fid)
        led.append("no_result", fixture_id=fid, summary="-", reason="test")
        with self.assertRaises(LedgerError) as e:
            led.append("run", fixture_id=fid, run_id=f"{fid}/run-2", state="judged", valid=True, executed=True)
        self.assertIn("another driver played it too", str(e.exception))


class LockAcrossHosts(unittest.TestCase):
    """The lock text names its driver's host: a driver that did not end cleanly on another host is taken over only
    with --takeover; a file system without locks is said as such (not "another driver holds it")."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_another_hosts_driver_needs_takeover(self):
        (self.state / drv.LOCK_FILE).write_text("pid 4242 on login-other (start 77)\n")
        with self.assertRaises(drv.model.CompetitionError) as e:
            drv.lock_state(self.state)
        self.assertIn("check on login-other that no `eo comp run` of it runs there", str(e.exception))
        self.assertIn("--takeover", str(e.exception))
        lk = drv.lock_state(self.state, takeover=True)
        self.assertEqual(lk.taken_over, "pid 4242 on login-other (start 77)")
        drv.release_state(lk)

    def test_a_file_system_without_locks(self):
        import errno  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415

        def nolock(f, how):
            raise OSError(errno.ENOSYS, "Function not implemented")
        with mock.patch.object(drv.fcntl, "flock", nolock):
            with self.assertRaises(drv.model.CompetitionError) as e:
                drv.lock_state(self.state)
        self.assertIn("refuses file locks (Function not implemented)", str(e.exception))
        self.assertNotIn("another `eo comp run` holds", str(e.exception))


class LeftRuns(unittest.TestCase):
    """FrameworkRunner's guards that do not rest on the lock: a fixture claimed by another driver that may run is
    refused; a Run an ended driver left under way is closed (a void attempt) only once nothing of it can play."""

    def setUp(self):
        from framework.competition import runner_port as rp  # noqa: PLC0415
        self.rp = rp
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name)
        self.fr = rp.FrameworkRunner("apptainer", runs_dir=self.runs)
        self.fr.driver = drv.this_driver()

    def tearDown(self):
        self.tmp.cleanup()

    def left_run(self, kind, job=None, n=1):
        d = self.runs / "FX-F0001" / f"run-{n}"
        (d / "platform").mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_id": f"FX-F0001/run-{n}", "attempt": n, "state": "running",
                                                "backend": {"kind": kind}}))
        if job:
            (d / "platform" / "events.jsonl").write_text(json.dumps({"ev": "job_submitted", "job": job,
                                                                      "scheduler": "slurm"}) + "\n")
        return d

    def test_claims(self):
        fdir = self.runs / "FX-F0001"
        fdir.mkdir()
        me = drv.this_driver()
        (fdir / self.rp.CLAIM).write_text(json.dumps({"pid": me["pid"] + 999999, "host": me["host"]}))   # ended
        self.fr.claim("FX-F0001")                                                    # taken over
        (fdir / self.rp.CLAIM).write_text(json.dumps({"pid": os.getppid(), "host": me["host"],
                                                      "start": drv.proc_start(os.getppid())}))
        with self.assertRaises(self.rp.Refused) as e:                                # a live driver of this host
            self.fr.claim("FX-F0001")
        self.assertIn("it still runs", str(e.exception))
        (fdir / self.rp.CLAIM).write_text(json.dumps({"pid": 5, "host": "login-other", "start": "9"}))
        with self.assertRaises(self.rp.Refused) as e:                                # another host's
            self.fr.claim("FX-F0001")
        self.assertIn("check on login-other", str(e.exception))
        self.fr.takeover = True
        from unittest import mock  # noqa: PLC0415
        real = os.replace

        def raced(src, dst):                                                         # another driver's takeover
            real(src, dst)                                                           # lands right after this one
            Path(dst).write_text(json.dumps({"pid": 6, "host": "login-third", "start": "1"}))
        with mock.patch.object(self.rp.os, "replace", raced):
            with self.assertRaises(self.rp.Refused) as e:
                self.fr.claim("FX-F0001")
        self.assertIn("took this fixture over at the same moment", str(e.exception))
        self.fr.claim("FX-F0001")
        self.assertEqual(json.loads((fdir / self.rp.CLAIM).read_text())["pid"], os.getpid())
        self.fr.release_claims()
        self.assertFalse((fdir / self.rp.CLAIM).exists())

    def test_a_left_job_needs_abandon_running_and_the_job_gone(self):
        d = self.left_run("apptainer", job="4711")
        with self.assertRaises(self.rp.Refused) as e:
            self.fr.close_abandoned("FX-F0001")
        self.assertIn("scancel 4711", str(e.exception))
        self.fr.abandon_running = True
        for state, ok in (("RUNNING", False), ("UNKNOWN", False), ("DONE", True)):
            with self.subTest(state=state):
                self.fr._job_state = lambda jid, s, st=state: st
                if ok:
                    self.assertEqual(self.fr.close_abandoned("FX-F0001"), ["FX-F0001/run-1"])
                else:
                    with self.assertRaises(self.rp.Refused):
                        self.fr.close_abandoned("FX-F0001")
        self.assertTrue((d / self.rp.ABANDONED).is_file())
        rep = self.rp.report_from_dir(self.runs, "FX-F0001")
        self.assertEqual([(a.state, a.valid, a.executed) for a in rep.attempts], [("abandoned", None, False)])

    def test_left_compose_containers(self):
        self.left_run("compose")
        import subprocess  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415

        def absent(*a, **k):
            raise FileNotFoundError(2, "No such file or directory", "docker")
        with mock.patch.object(subprocess, "run", absent):
            self.assertIsNone(self.fr._containers("eo-fx-f0001-r1"))           # no docker on PATH: unknown
        for left, unverified, ok in ((["c1"], True, False), (None, False, False), (None, True, True),
                                     ([], False, True)):
            with self.subTest(left=left, unverified=unverified):
                self.fr._containers = lambda project, x=left: x
                self.fr.abandon_unverified = unverified
                if ok:
                    self.assertEqual(self.fr.close_abandoned("FX-F0001"), ["FX-F0001/run-1"])
                    (self.runs / "FX-F0001" / "run-1" / self.rp.ABANDONED).unlink()
                else:
                    with self.assertRaises(self.rp.Refused) as e:
                        self.fr.close_abandoned("FX-F0001")
                    self.assertIn("docker compose -p" if left else "docker does not answer", str(e.exception))


class MalformedDefinition(unittest.TestCase):
    def test_comp_check_on_malformed_yaml(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.yaml"
            p.write_text("schema: eo-competition/1\nid: [unclosed\n  - : :\n")
            rc, out = eo("check", str(p))
        self.assertEqual(rc, 2, out)
        self.assertIn("not valid YAML at line 3", out)
        self.assertNotIn("Traceback", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
