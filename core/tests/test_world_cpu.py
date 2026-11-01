"""core 0.5.5 (BMX1 10-30): the world thread on its own CPU (RO_WORLD_CPU) and the workers leaving it free."""
import os
import threading
import unittest
from unittest import mock

from core import workers


@unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux affinity")
class WorldCpu(unittest.TestCase):
    def setUp(self):
        self.aff = set(os.sched_getaffinity(0))

    def tearDown(self):
        os.sched_setaffinity(0, self.aff)

    def test_unset_pins_nothing(self):
        with mock.patch.dict(os.environ, {"RO_WORLD_CPU": ""}):
            self.assertIsNone(workers.world_cpu())
            self.assertIsNone(workers.pin_world_thread())

    def test_first_is_the_lowest_cpu(self):
        if len(self.aff) < 2:
            self.skipTest("one CPU")
        with mock.patch.dict(os.environ, {"RO_WORLD_CPU": "first"}):
            self.assertEqual(workers.world_cpu(), min(self.aff))

    def test_thread_pinned_and_workers_leave_it_free(self):
        if len(self.aff) < 2:
            self.skipTest("one CPU")
        out = {}

        def world():
            out["cpu"] = workers.pin_world_thread()
            out["aff"] = os.sched_getaffinity(threading.get_native_id())

        with mock.patch.dict(os.environ, {"RO_WORLD_CPU": "first"}):
            th = threading.Thread(target=world)
            th.start()
            th.join()
            self.assertEqual(out["aff"], {min(self.aff)})
            self.assertEqual(os.sched_getaffinity(0), self.aff)          # the process's other threads keep all
            workers.affinity("RO_CAMERA_A_CPUS")                          # a worker without its own CPUs
            self.assertEqual(os.sched_getaffinity(0), self.aff - {min(self.aff)})

    def test_own_cpus_win(self):
        c = min(self.aff)
        with mock.patch.dict(os.environ, {"RO_WORLD_CPU": "first", "RO_PLAN_A_CPUS": str(c)}):
            workers.affinity("RO_PLAN_A_CPUS")
            self.assertEqual(os.sched_getaffinity(0), {c})

    def test_not_in_affinity_is_ignored(self):
        with mock.patch.dict(os.environ, {"RO_WORLD_CPU": "100000"}):
            self.assertIsNone(workers.world_cpu())


if __name__ == "__main__":
    unittest.main()
