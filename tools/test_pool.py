#!/usr/bin/env python3
"""Unit tests of the per-seat resource pool (D4): tools/generate.py pool / pool_lines and scripts/pool_alloc.py (no
docker). python3.11+ tools/test_pool.py"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent / "scripts"))
import generate as g  # noqa: E402
import pool_alloc  # noqa: E402
import sportlib  # noqa: E402

TID = "tabletennis-duel-wallclock-program-lowlevel-standard"


def tt(pool=None, practice=False):
    """The low duel with the sport's own [pool] replaced by `pool` (None: no pool), as a skill-contract task (a legacy
    one, tools/legacy/skill_gen.py: under open control there is no skill container, fw-v1), so that the pool has all
    three roles."""
    d = sportlib.decl("tabletennis")
    d["modes"]["low"]["official"] = "skill"
    d.pop("pool", None)
    if pool is not None:
        d["pool"] = pool
    t = dict(g.tasks_of("tabletennis"))[TID]
    return d, t, practice


class Pool(unittest.TestCase):
    def setUp(self):
        self._dw = g.devworld

    def tearDown(self):
        g.devworld = self._dw

    def run_with(self, pool, practice, fn):
        d, t, _ = tt(pool)
        g.devworld = (lambda d, t: {}) if practice else (lambda d, t: None)   # with / without a practice service
        return fn(d, t)

    def test_absent_pool_keeps_old_lines(self):
        """No [pool]: the old per-container limits, plus the same cpuset variables as a pool (FWINT2 10-20: every
        backend pins each seat's containers to its reserved CPUs, HarborBackend included)."""
        old = ["    cpus: 2", "    mem_limit: 4g", "    pids_limit: 128"]
        self.assertIsNone(self.run_with(None, True, g.pool))
        a = self.run_with(None, True, lambda d, t: g.pool_lines(d, t, "player", "A", old))
        self.assertEqual(a[:3], old)
        sc = self.run_with(None, True, lambda d, t: g.sim_cpus(d))
        self.assertEqual(a[3:], [f'    cpuset: "${{RCB_POOL_CPUS_A:-{sc}-{sc + 1}}}"'])
        b = self.run_with(None, True, lambda d, t: g.pool_lines(d, t, "practice", "B", old))
        self.assertEqual(b[3:], [f'    cpuset: "${{RCB_POOL_CPUS_B:-{sc + 2}-{sc + 3}}}"'])
        sim = self.run_with(None, True, lambda d, t: g.pool_lines(d, t, "sim", "", old))
        self.assertEqual(sim, old + [f'    cpuset: "${{RCB_SIM_CPUS:-0-{sc - 1}}}"'])

    def test_split_sums_to_pool(self):
        p = self.run_with({}, True, g.pool)
        self.assertEqual(p["memory_mib"], {"player": 10240, "practice": 4096, "skill": 2048})
        p = self.run_with({}, False, g.pool)               # no practice service: its share goes to the player
        self.assertEqual(p["memory_mib"], {"player": 14336, "skill": 2048})
        with self.assertRaises(ValueError):
            self.run_with({"split": {"player": "12g"}}, True, g.pool)
        with self.assertRaises(ValueError):
            self.run_with({"cores": 6}, True, g.pool)

    def test_one_cpuset_per_seat(self):
        f = lambda d, t: {(r, s): g.pool_lines(d, t, r, s, []) for r in ("player", "practice", "skill") for s in "AB"}
        lines = self.run_with({}, True, f)
        cs = {k: [x for x in v if "cpuset" in x][0] for k, v in lines.items()}
        self.assertEqual(len({cs[(r, "A")] for r in ("player", "practice", "skill")}), 1)
        self.assertIn("RCB_POOL_CPUS_A:-6-11", cs[("player", "A")])
        self.assertIn("RCB_POOL_CPUS_B:-12-17", cs[("skill", "B")])
        sim = self.run_with({}, True, lambda d, t: g.pool_lines(d, t, "sim", "", ["    cpus: 6"]))
        self.assertEqual(sim, ["    cpus: 6", '    cpuset: "${RCB_SIM_CPUS:-0-5}"'])
        for v in lines.values():
            self.assertTrue(any(x.startswith("    memswap_limit:") for x in v))
            self.assertTrue(any(x.startswith("    pids_limit:") for x in v))

    def test_gpu_tier_same_device(self):
        f = lambda d, t: [g.pool_lines(d, t, r, "A", []) for r in ("player", "practice", "skill")]
        player, practice, skill = self.run_with({"gpus": 1}, True, f)
        dev = '              device_ids: ["${RCB_POOL_GPU_A:-0}"]'
        self.assertIn(dev, player)
        self.assertIn(dev, practice)
        self.assertFalse(any("device_ids" in x for x in skill))

    def test_alloc_whole_cores(self):
        cores = [{"threads": [i, i + 8], "l3": "a" if i < 4 else "b"} for i in range(8)]
        free = set(range(16))
        got = pool_alloc.take(cores, free, 6, False)
        self.assertEqual(len(got), 6)
        self.assertTrue(all((c + 8 in got) for c in got if c < 8))      # both threads of each core
        self.assertEqual(pool_alloc.take(cores, set(range(3)), 2, False), None)
        self.assertEqual(pool_alloc.fmt_list(pool_alloc.parse_list("0-2,8,9-10")), "0-2,8-10")


if __name__ == "__main__":
    unittest.main()
