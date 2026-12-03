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
sys.path.insert(0, os.environ["EO_REPO"])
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
from framework import cli
sys.exit(cli.main(sys.argv[1:]))
"""


def eo(*argv) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, out.getvalue() + err.getvalue()


class OneDriver(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.state, self.runs = self.d / "state", self.d / "runs"
        rc, out = eo("plan", str(REPO / "competitions" / "example-time-trial.yaml"), "--state", str(self.state))
        self.assertEqual(rc, 0, out)
        self.env = {**os.environ, "EO_REPO": str(REPO), "RCB_POOL_LEDGER": str(self.d / "pool.json"),
                    "EO_RUNS_DIR": str(self.runs), "FAKE_S": "6"}

    def tearDown(self):
        self.tmp.cleanup()

    def child(self) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-c", CHILD, "comp", "run", str(self.state), "--runs", str(self.runs),
                                 "--max", "1"], env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True)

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

    def test_a_driver_that_ended_leaves_no_lock(self):
        """The lock is the open file's: a driver that died (however) left only its text; the next one takes over."""
        lk = drv.lock_state(self.state)
        self.assertIsNotNone(drv.driver_alive(self.state))
        lk.close()                                             # the process ending does the same
        self.assertIsNone(drv.driver_alive(self.state))
        again = drv.lock_state(self.state)
        self.assertEqual(again.taken_over, f"pid {os.getpid()} on {os.uname().nodename}")
        again.close()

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
