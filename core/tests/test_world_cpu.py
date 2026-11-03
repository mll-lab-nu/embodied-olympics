"""core 0.5.5 (BMX1 10-30): the world thread on its own CPU (RO_WORLD_CPU) and the workers leaving it free."""
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository (python3 core/tests/test_world_cpu.py)
from core import workers  # noqa: E402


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
            self.assertEqual(os.sched_getaffinity(0), self.aff)          # the process's other threads keep theirs
            h = workers.host_cpus()                                       # (core 0.5.6: the host threads' CPUs too)
            wc = workers.world_core()                                     # (X1RT: the world's whole core)
            self.assertIn(min(self.aff), wc)
            workers.affinity("RO_CAMERA_A_CPUS")                          # a worker without its own CPUs
            self.assertEqual(os.sched_getaffinity(0), self.aff - wc - h)

    def test_world_core_takes_the_smt_siblings_and_host_threads_whole_cores(self):
        """X1RT 11-02: no drawing process on the world's physical core (RO_WORLD_CORE = 1, the default; 0: its CPU only):
        the host threads take the world's SMT siblings first, then whole cores next to it."""
        sib = lambda c: {c % 6, c % 6 + 6}                         # noqa: E731  (6 cores: pairs c, c + 6)
        env = {"RO_WORLD_CPU": "first", "RO_CPUS_ALL": "0-11", "RO_HOST_CPUS": "1", "RO_PLATFORM_CPUS": "",
               "RO_PLAN_CPUS": "", "RO_WORLD_CORE": ""}
        with mock.patch.dict(os.environ, env), mock.patch.object(workers, "smt_siblings", sib):
            self.assertEqual(workers.world_cpu(), 0)
            self.assertEqual(workers.world_core(), {0, 6})
            self.assertEqual(workers.host_cpus(), {6})
            with mock.patch.dict(os.environ, {"RO_HOST_CPUS": "2"}):
                self.assertEqual(workers.host_cpus(), {6, 1, 7})
            with mock.patch.dict(os.environ, {"RO_WORLD_CORE": "0"}):
                self.assertEqual(workers.world_core(), {0})
                self.assertEqual(workers.host_cpus(), {1, 7})
        with mock.patch.dict(os.environ, {**env, "RO_CPUS_ALL": "0-3"}), \
                mock.patch.object(workers, "smt_siblings", lambda c: {c % 2, c % 2 + 2}):
            self.assertEqual(workers.world_core(), {0})               # too few CPUs left: the world's CPU only
            self.assertEqual(workers.host_cpus(), set())

    def test_own_cpus_win(self):
        c = min(self.aff)
        with mock.patch.dict(os.environ, {"RO_WORLD_CPU": "first", "RO_PLAN_A_CPUS": str(c)}):
            workers.affinity("RO_PLAN_A_CPUS")
            self.assertEqual(os.sched_getaffinity(0), {c})

    def test_not_in_affinity_is_ignored(self):
        with mock.patch.dict(os.environ, {"RO_WORLD_CPU": "100000"}):
            self.assertIsNone(workers.world_cpu())


class WorldGil(unittest.TestCase):
    def test_held_gil_physics_is_the_same_bits_and_keeps_the_gil(self):
        """X1RT 11-02: RO_WORLD_GIL = hold: mujoco.mj_step keeps the GIL (a busy thread no longer runs during it) and
        gives the binding's bits; release keeps the binding's own."""
        try:
            import mujoco
            import numpy as np
        except ImportError:
            self.skipTest("no mujoco")
        xml = ("<mujoco><worldbody><geom type='plane' size='5 5 .1'/>" + "".join(
            f"<body pos='{i * 0.15} 0 {0.2 + 0.1 * i}'><freejoint/><geom type='box' size='.1 .1 .1'/></body>"
            for i in range(6)) + "</worldbody></mujoco>")
        m = mujoco.MjModel.from_xml_string(xml)
        bound = mujoco.mj_step
        try:
            with mock.patch.dict(os.environ, {"RO_WORLD_GIL": "release"}):
                self.assertEqual(workers.hold_gil_in_physics(), "release")
                self.assertIs(mujoco.mj_step, bound)
            with mock.patch.dict(os.environ, {"RO_WORLD_GIL": ""}):
                self.assertEqual(workers.hold_gil_in_physics(), "hold")
            held = mujoco.mj_step
            self.assertIsNot(held, bound)
            out = []
            for step in (bound, held):
                d = mujoco.MjData(m)
                for k in range(300):
                    d.qfrc_applied[:] = np.sin(0.01 * k + np.arange(m.nv))
                    step(m, d)
                step(m, d, nstep=3)
                out.append((d.qpos.copy(), d.qvel.copy()))
            self.assertTrue(np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1]))
        finally:
            mujoco.mj_step = bound



class WorldGc(unittest.TestCase):
    def test_young_mode_starts_no_full_collection_and_times_every_one(self):
        """X1RT 11-03: RO_WORLD_GC = young (default): gen 2's threshold out of reach while the match runs, every
        collection timed by generation; close gives Python's back. auto: as is."""
        import gc
        before = gc.get_threshold()
        with mock.patch.dict(os.environ, {"RO_WORLD_GC": "auto"}):
            w = workers.world_gc()
        self.assertEqual(gc.get_threshold(), before)
        w.close()
        with mock.patch.dict(os.environ, {"RO_WORLD_GC": ""}):
            w = workers.world_gc()
        try:
            self.assertEqual(gc.get_threshold()[2], workers.FULL_GC_NEVER)
            self.assertEqual(gc.get_threshold()[:2], before[:2])
            gc.collect(0)
            gc.collect()
            r = w.report()
            self.assertEqual(r["mode"], "young")
            self.assertGreaterEqual(r["collections"][0], 1)
            self.assertEqual(r["collections"][2], 1)
            self.assertGreater(r["max_s"][2], 0.0)
        finally:
            w.close()
        self.assertNotIn(w, gc.callbacks)
        self.assertEqual(gc.get_threshold()[:2], before[:2])
        self.assertEqual(gc.get_threshold()[2], 10)

if __name__ == "__main__":
    unittest.main()
