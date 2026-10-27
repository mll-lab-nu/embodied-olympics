#!/usr/bin/env python3
"""The operator's stop for Runners in worker threads (framework/run/stop.py; `eo comp run`, FWINT2 10-20): a signal sets
STOP, a Runner blocked in its backend's wait leaves through its own operator-stop path (the backend collects and
releases: the stack down, the pool booking freed; the Run sealed and judged void), and the competition hands out no
new fixture. No docker, no model.

    python3 framework/run/tests/test_stop.py
"""
from __future__ import annotations

import importlib.util
import os
import signal
import sys
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import canon, runner, stop  # noqa: E402

_spec = importlib.util.spec_from_file_location("eo_test_run", Path(__file__).with_name("test_run.py"))
test_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(test_run)


class BlockingBackend(FakeBackend):
    """A fake backend whose match never ends by itself: wait() polls the operator's stop like the real backends."""

    def wait(self, h, deadline):
        self.calls.append(("wait", h.plan.run_id))
        while True:
            stop.check()
            time.sleep(0.02)


class WorkerThreadStop(test_run.Base):
    def tearDown(self):
        stop.STOP.clear()
        super().tearDown()

    def test_a_runner_in_a_worker_thread_cleans_up_on_stop(self):
        tv, f = self.fixture()
        be = BlockingBackend()
        r = runner.Runner(be, runs_dir=self.tmp / "runs", refused_wait_s=0, log=lambda *a: None)
        out = {}

        def work():
            try:
                out["runs"] = r.run(f)
            except KeyboardInterrupt as e:
                out["stopped"] = str(e)

        t = threading.Thread(target=work, daemon=True)
        t.start()
        for _ in range(500):                      # until the Run is in its match
            if ("wait", f"{f['fixture_id']}/run-1") in be.calls:
                break
            time.sleep(0.01)
        stop.STOP.set()                            # what the cooperative signal handler does
        t.join(timeout=30)
        self.assertFalse(t.is_alive())
        self.assertIn("stopped by the operator", out.get("stopped", ""))
        names = [c[0] for c in be.calls]
        self.assertIn("collect", names)            # the Run's evidence is collected ...
        self.assertIn("release", names)            # ... and its containers and reservation released
        d = self.tmp / "runs" / f["fixture_id"] / "run-1"
        self.assertEqual(canon.read_json(d / "platform" / "abort.json")["reason"], "operator_interrupt")
        v = canon.read_json(d / "verdict.json")
        self.assertFalse(v["valid"])
        self.assertFalse((self.tmp / "runs" / f["fixture_id"] / "run-2").exists())   # no rerun after a stop

    def test_the_cooperative_handler_only_sets_stop(self):
        old = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
        try:
            runner.stop_on_signals(cooperative=True)
            os.kill(os.getpid(), signal.SIGTERM)    # no KeyboardInterrupt in this (main) thread
            for _ in range(100):
                if stop.requested():
                    break
                time.sleep(0.01)
            self.assertTrue(stop.requested())
            with self.assertRaises(KeyboardInterrupt):
                stop.pause(5)                        # returns at once, as an interrupt
        finally:
            signal.signal(signal.SIGTERM, old[0])
            signal.signal(signal.SIGINT, old[1])


class CompetitionStop(unittest.TestCase):
    def tearDown(self):
        stop.STOP.clear()

    def test_no_new_fixture_after_a_stop(self):
        sys.path.insert(0, str(REPO / "framework" / "competition" / "tests"))
        from framework.competition.tests import helpers as H  # noqa: PLC0415
        tasks, entries, cat, comps = H.demo()
        comp = H.comp(comps["demo-duel-rr"])
        started = []

        class Blocking:                              # a Runner port whose matches never end by themselves
            def run(self, fixture):
                started.append(fixture["fixture_id"])
                while True:
                    stop.check()
                    time.sleep(0.01)

            def collect(self, fixture_id):
                return None

        import tempfile  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, comp, cat)
            d.plan()
            threading.Timer(0.3, stop.STOP.set).start()
            out = d.run(Blocking())
        self.assertEqual(len(started), comp.concurrency)          # what was in flight, nothing after the stop
        self.assertEqual(out["ran"], [])
        self.assertEqual(sorted(out["failed"]), sorted(started))
        self.assertTrue(all("stopped by the operator" in v for v in out["failed"].values()))


if __name__ == "__main__":
    unittest.main()
