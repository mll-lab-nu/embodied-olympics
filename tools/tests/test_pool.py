#!/usr/bin/env python3
"""Unit tests of the per-seat resource pool (D4): tools/generate.py pool / pool_lines and tools/pool_alloc.py (no
docker). python3.11+ tools/tests/test_pool.py"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent))
import generate as g  # noqa: E402
import pool_alloc  # noqa: E402
import sportlib  # noqa: E402

BED = "badminton_g1"                     # the test bed: a realtime duel + match, both tracks
TID = "badminton_g1-duel-engineer-standard"
ATHLETE_TID = "badminton_g1-duel-athlete-standard"


def bed(pool=None, practice=False, tid=TID):
    """The low duel with the sport's own [pool] replaced by `pool` (None: no pool), as a skill-contract task with a
    skill in the loop (a legacy one, tools/legacy/skill_gen.py: under open control there is no skill container, fw-v1;
    the test bed declares none, so a 1-CPU 2g [modes.low.inloop] stands in), so that the pool has all three roles."""
    d = sportlib.decl(BED)
    d["modes"]["low"]["official"] = "skill"
    d["modes"]["low"]["inloop"] = {"cpus": 1, "memory": "2g"}
    d.pop("pool", None)
    if pool is not None:
        d["pool"] = pool
    t = dict(g.tasks_of(BED))[tid]
    return d, t, practice


class Pool(unittest.TestCase):
    def setUp(self):
        self._dw = g.devworld

    def tearDown(self):
        g.devworld = self._dw

    def run_with(self, pool, practice, fn, tid=TID):
        d, t, _ = bed(pool, tid=tid)
        g.devworld = (lambda d, t: {}) if practice else (lambda d, t: None)   # with / without a practice service
        return fn(d, t)

    def test_absent_pool_keeps_old_lines(self):
        """No [pool] (an Athlete task: an Engineer seat always has one): the old per-container limits, plus the same
        cpuset variables as a pool (every backend pins each seat's containers to its reserved CPUs,
        HarborBackend included)."""
        old = ["    cpus: 2", "    mem_limit: 4g", "    pids_limit: 128"]
        ath = ATHLETE_TID
        self.assertIsNone(self.run_with(None, True, g.pool, ath))
        self.assertEqual(self.run_with(None, True, g.resource, ath)["memory"], "4g")
        a = self.run_with(None, True, lambda d, t: g.pool_lines(d, t, "player", "A", old), ath)
        self.assertEqual(a[:3], old)
        self.assertEqual(a[3:], ['    cpuset: "${RCB_POOL_CPUS_A:-8-15,32-39}"'])     # the official layout's
        b = self.run_with(None, True, lambda d, t: g.pool_lines(d, t, "practice", "B", old), ath)
        self.assertEqual(b[3:], ['    cpuset: "${RCB_POOL_CPUS_B:-16-23,40-47}"'])    # L3 domains 1 and 2
        sim = self.run_with(None, True, lambda d, t: g.pool_lines(d, t, "sim", "", old), ath)
        self.assertEqual(sim, old + ['    cpuset: "${RCB_SIM_CPUS:-1-6,25-30}"'])      # core 0's domain

    def test_engineer_seat_is_the_framework_size(self):
        """SEATRES: every Engineer seat has a pool of 32 GiB with a player pids limit of 8192, with or
        without a sport [pool] (framework/task/defaults.toml [seat.memory] / [seat.pids]); a [pool] may raise them,
        never lower them; the Athlete track keeps its sport's (the pool default 16g / 512)."""
        for pool in (None, {}, {"gpus": 1}):
            p = self.run_with(pool, False, g.pool)
            self.assertEqual((sum(p["memory_mib"].values()), p["pids"]["player"]), (32768, 8192), pool)
            self.assertEqual(self.run_with(pool, False, g.resource)["memory"], "32g", pool)
        p = self.run_with({"memory": "48g", "pids": {"player": 16384}}, False, g.pool)   # raising is allowed
        self.assertEqual((sum(p["memory_mib"].values()), p["pids"]["player"]), (49152, 16384))
        for low in ({"memory": "16g"}, {"pids": {"player": 4096}}):
            with self.assertRaises(ValueError):
                self.run_with(low, False, g.pool)
        with self.assertRaises(ValueError):
            self.run_with({"memory": "16g"}, False, g.resource)
        p = self.run_with({}, False, g.pool, ATHLETE_TID)
        self.assertEqual((sum(p["memory_mib"].values()), p["pids"]["player"]), (16384, 512))
        self.assertEqual(self.run_with({"memory": "8g", "pids": {"player": 1024}}, False, g.pool,
                                       ATHLETE_TID)["pids"]["player"], 1024)
        import json
        import tomllib

        def declared(sport, tid):
            """(the memory a task's own [[tasks]] pool, else its sport's [pool], declares in GiB or None; the seat
            vCPUs its format's [machine.format_size] declares or None)."""
            d = tomllib.loads((TOOLS.parent / "sports" / sport / "sport.toml").read_text())
            from framework.task import spec
            row = next((t for t in d.get("tasks") or []
                        if spec.task_dir(sport, t.get("format"), t.get("track"), t.get("continuity") or "fresh") == tid),
                       {})
            mem = (row.get("pool") or {}).get("memory") or (d.get("pool") or {}).get("memory")
            fs = ((d.get("machine") or {}).get("format_size") or {}).get(row.get("format")) or {}
            sm = fs.get("seat_memory")                  # a multi-seat format's own seat memory (racing_full 28g)
            return ((int(str(mem).lower().rstrip("gib")) if mem else None), fs.get("seat_vcpu"),
                    int(str(sm).lower().rstrip("gib")) if sm else 32)
        for f in sorted((TOOLS.parent / "tasks").glob("*/taskspec.json")):      # every written Engineer task
            ts = json.loads(f.read_text())
            if ts.get("track") == "engineer":
                r = ts["seat_resources"]
                # the framework's 32 GiB (or the format's own seat_memory, 11-05), or more where the task's
                # [pool] raises it (e.g. 36g, #644); the track's 16 vCPUs unless the format declares its own size
                # (tools/generate.py format_size, 11-05)
                gib, vcpu, floor = declared(ts["sport"], f.parent.name)
                want = (f"{max(floor, gib or 0)}GiB", 8192, vcpu or 16)
                self.assertEqual((r["memory"], r["pids"], r["cpus"]), want, f.parent.name)

    def test_split_sums_to_pool(self):
        p = self.run_with({}, True, g.pool)                # an Engineer seat: 32g
        self.assertEqual(p["memory_mib"], {"player": 26624, "practice": 4096, "skill": 2048})
        p = self.run_with({}, False, g.pool)               # no practice service: its share goes to the player
        self.assertEqual(p["memory_mib"], {"player": 30720, "skill": 2048})
        with self.assertRaises(ValueError):
            self.run_with({"split": {"player": "28g"}}, True, g.pool)
        with self.assertRaises(ValueError):
            self.run_with({"cores": 6}, True, g.pool)

    def test_seat_cpus_are_the_track_budget(self):
        """a seat's vCPUs are its track's budget (16 for both: one L3 domain), with or without a pool; a [pool]
        that declares cpus is refused."""
        self.assertEqual(self.run_with({}, True, g.pool)["cpus"], 16)              # an Engineer task
        self.assertEqual(self.run_with(None, True, g.resource)["cpus"], 16)
        with self.assertRaises(ValueError):
            self.run_with({"cpus": 6}, True, g.pool)
        d = sportlib.decl(BED)
        for tid, t in g.tasks_of(BED):
            self.assertEqual(g.resource(d, t)["cpus"], {"athlete": 16, "engineer": 16}[g.track(d, t)], tid)

    def test_machine_parts(self):
        """one world cap for every sport (core/machine.py), the machine's parts declared on their own and
        adding up; the sim container holds the world and the platform seat; the declared minimum world is
        informational and checked."""
        from core import machine as cm
        d = sportlib.decl(BED)
        for tid, t in g.tasks_of(BED):
            m = g.machine(d, t)
            n = m["seats"]["count"]
            self.assertEqual(m["world"]["vcpu"], cm.WORLD_VCPU, tid)
            self.assertEqual(m["world"]["physics_referee"] + m["world"]["render"] + m["world"]["plan"], cm.WORLD_VCPU)
            self.assertEqual(m["total_vcpu"], n * m["seats"]["vcpu_each"] + m["world"]["vcpu"] +
                             m["platform_seat"]["vcpu"] + m["system"]["vcpu"] +
                             m["practice_players"]["count"] * m["practice_players"]["vcpu_each"], tid)
            self.assertEqual(g.sim_cpus(d, t), cm.WORLD_VCPU + m["platform_seat"]["vcpu"], tid)
        t = dict(g.tasks_of(BED))[TID]
        self.assertEqual(g.min_world(d, t), {"vcpu": 10, "render": {"workers": 3, "procs": 2, "threads": 1},
                                             "status": "measured"})          # the sport's VCPUMIN row (duel.engineer)
        self.assertEqual(g.min_world(d, dict(g.tasks_of(BED))[ATHLETE_TID])["status"], "not_measured")
        with self.assertRaises(ValueError):                                # a sport sizes no world of its own
            g.sim_cpus({**d, "observation": {**d["observation"], "sim_cpus": 6}}, t)
        d5 = {**d, "machine": {"min_world_vcpu": {f"{t['format']}.{g.track(d, t)}": 3, t["format"]: 7,
                                                  "default": "VCPUMIN"},
                               "min_render": {t["format"]: {"workers": 2, "procs": 3, "threads": 1}}}}
        self.assertEqual(g.min_world(d5, t), {"vcpu": 3, "render": {"workers": 2, "procs": 3, "threads": 1},
                                              "status": "measured"})
        same_fmt = [x for _, x in g.tasks_of(BED) if x["format"] == t["format"] and g.track(d, x) != g.track(d, t)]
        for x in same_fmt:
            self.assertEqual(g.min_world(d5, x)["vcpu"], 7)
        with self.assertRaises(ValueError):                                # above the official cap
            g.min_world({**d, "machine": {"min_world_vcpu": cm.WORLD_VCPU + 1}}, t)
        with self.assertRaises(ValueError):
            g.min_world({**d, "machine": {}}, t)                           # every sport declares it
        self.assertEqual(cm.world_split(0), {"physics_referee": 2, "render": 10, "plan": 0, "plan_per_seat": 0})
        self.assertEqual(cm.world_split(2), {"physics_referee": 2, "render": 8, "plan": 2, "plan_per_seat": 1})
        with self.assertRaises(ValueError):
            cm.world_split(3)
        self.assertTrue(cm.fits([16, 16]))                                 # 16 + 16 + 12 + 2 = 46
        self.assertTrue(cm.fits([16], 16))                                 # a seat against a platform seat
        self.assertFalse(cm.fits([16, 16, 16]))
        for tid, t in g.tasks_of("drone"):                                # more than 2 player seats -> 96
            m = g.machine(g.sportlib.decl("drone"), t)
            n = m["seats"]["count"]
            self.assertEqual(m["machine_vcpu"], 96 if n > 2 else 48, tid)
            self.assertEqual(m.get("machine_class"), "c4d-highcpu-96" if n > 2 else None, tid)
            self.assertTrue(m["fits"] or n <= 2, tid)
        for tid, t in g.tasks_of(BED):                          # the declared minimum seat
            self.assertEqual(g.min_seat(d, t), {"vcpu": {"athlete": 4, "engineer": 8}[g.track(d, t)],
                                                "source": "platform"}, tid)

    def test_format_size(self):
        """a format of more than 2 player seats may declare its own seat and world size
        ([machine.format_size.<format>]): the seats, the world container, its split, the sim cpuset and the 96-vCPU
        machine follow it; every other format is unchanged; a size outside the floors, of a duel, or without who decided
        it is refused (a duel's own size: test_format_size_duel)."""
        from core import machine as cm
        d = sportlib.decl("drone")
        multi = [(tid, t) for tid, t in g.tasks_of("drone") if len(d["formats"][t["format"]]["seats"]) > 2]
        duel = [(tid, t) for tid, t in g.tasks_of("drone") if len(d["formats"][t["format"]]["seats"]) <= 2]
        self.assertTrue(multi)
        tid, t = multi[0]
        before = g.machine(d, t)
        size = {"seat_vcpu": 8, "world_vcpu": 16, "decided": "11-05 (test)"}
        d8 = {**d, "machine": {**(d.get("machine") or {}), "format_size": {t["format"]: size}}}
        m, n = g.machine(d8, t), len(d["formats"][t["format"]]["seats"])
        self.assertEqual((m["seats"]["vcpu_each"], m["seats"]["l3_domain"], m["world"]["vcpu"]), (8, False, 16))
        self.assertEqual(m["world"]["physics_referee"] + m["world"]["render"] + m["world"]["plan"], 16)
        self.assertEqual(m["format_size"], size)
        self.assertEqual(m["total_vcpu"], before["total_vcpu"] - n * 8 + 4)
        self.assertEqual((m["machine_vcpu"], m["fits"]), (96, m["total_vcpu"] <= 96))
        self.assertEqual((g.seat_cpus(d8, t), g.resource(d8, t)["cpus"], g.sim_cpus(d8, t)),
                         (8, 8, 16 + m["platform_seat"]["vcpu"]))
        self.assertIsNone(g.cpu_layout(d8, t))                             # no default cpusets: the allocator places
        for xid, x in g.tasks_of("drone"):                                  # the other formats: unchanged
            if x["format"] != t["format"]:
                self.assertEqual(g.machine(d8, x), g.machine(d, x), xid)
        self.assertEqual(g.world_vcpu(d8), cm.WORLD_VCPU)
        lo = int(g.task_defaults.get(f"seat.min_cpus.{g.track(d, t)}"))    # the track's minimum stable seat
        bad = [{**size, "seat_vcpu": lo - 2}, {**size, "seat_vcpu": 7}, {**size, "seat_vcpu": 18},
               {**size, "world_vcpu": 10}, {**size, "world_vcpu": 18},
               {k: v for k, v in size.items() if k != "decided"}, {**size, "decided": " "}, {**size, "cpus": 4}]
        for b in bad:
            with self.assertRaises(ValueError, msg=b):
                g.machine({**d, "machine": {**(d.get("machine") or {}), "format_size": {t["format"]: b}}}, t)
        # seat_memory (11-05: racing_full's six seats in 28 GiB each, 6 x 28 + 8 = 176 GiB of the 180 GiB
        # machine): the format's seat pool memory replaces the track's 32g for its tasks only; whole GiB from 16 up to
        # the track's seat
        rf = sportlib.decl("racing_full")
        race = [(tid, t) for tid, t in g.tasks_of("racing_full") if t["format"] == "race"]
        self.assertTrue(race)
        fs = {k: v for k, v in rf["machine"]["format_size"]["race"].items() if k != "seat_memory"}

        def with_size(size):
            return {**rf, "machine": {**rf["machine"], "format_size": {"race": size}}}
        no, m28 = with_size(fs), with_size({**fs, "seat_memory": "28g"})
        for tid, t in race:
            self.assertEqual(g.track_seat(no, t)["memory"], "32g", tid)
            self.assertEqual(g.seat_floor(no, t), g.track_seat(no, t), tid)              # not declared: the track's
            self.assertEqual(g.format_size(m28, t)["seat_memory"], "28g", tid)
            self.assertEqual(g.seat_floor(m28, t), {**g.track_seat(no, t), "memory": "28g"}, tid)
            self.assertEqual(g.resource(m28, t)["memory"], "28g", tid)
        for tid, t in g.tasks_of("racing_full"):                                       # the duel formats: unchanged
            if t["format"] != "race":
                self.assertEqual(g.seat_floor(m28, t), g.track_seat(no, t), tid)
        tid, t = race[0]
        for b in ("8g", "40g", "28.5g", 28, "28", "lots"):
            with self.assertRaises(ValueError, msg=b):
                g.format_size(with_size({**fs, "seat_memory": b}), t)

    def test_format_size_solo_half(self):
        """SOLOCARD 11-06: a single-seat GPU format may run its world below the cap, down to its measured
        minimum stable world, so that seat + world + system fit one MIG half's slot (generate.half_slot_vcpu,
        two solos per card); below that minimum, or a duel below the cap, is refused."""
        from core import machine as cm
        d0 = sportlib.decl("javelin")
        tid, t = next((tid, t) for tid, t in g.tasks_of("javelin") if t["format"] == "solo")
        size = {"seat_vcpu": 16, "world_vcpu": 6, "decided": "11-06 (test)"}
        pp = d0["devworld"]["practice_player"]
        d = {**d0, "machine": {**d0["machine"], "min_world_vcpu": 6, "format_size": {"solo": size}},
             "devworld": {**d0["devworld"], "practice_player": {**pp, "resources": {**pp.get("resources", {}),
                                                                                       "cpuset": "seat"}}}}
        m = g.machine(d, t)
        self.assertEqual((m["seats"]["vcpu_each"], m["world"]["vcpu"], m["practice_players"]["vcpu_each"]), (16, 6, 0))
        self.assertEqual((m["total_vcpu"], m["mig_half_slot"]["vcpu"], m["mig_half_slot"]["fits"]), (24, 24, True))
        self.assertEqual(2 * g.half_slot_vcpu(), cm.MACHINE_VCPU)            # two halves = one card's machine
        for w in (4, 2):                                                       # below the measured minimum (6)
            with self.assertRaises(ValueError, msg=w):
                g.machine({**d, "machine": {**d["machine"], "format_size": {"solo": {**size, "world_vcpu": w}}}}, t)
        bed = sportlib.decl("badminton_g1")                                   # a duel keeps the cap as its floor
        _, dt = next((x, y) for x, y in g.tasks_of("badminton_g1") if y["format"] == "duel")
        with self.assertRaises(ValueError):
            g.machine({**bed, "machine": {**bed["machine"], "format_size": {"duel": {
                "seat_vcpu": 16, "world_vcpu": 10, "decided": "test"}}}}, dt)

    def test_format_size_duel(self):
        """X1 11-05 (amfootball): a duel may declare its own size on the 48-vCPU machine: 12-vCPU seats and a 20-vCPU
        world fit (12 + 12 + 20 + 2 system + the practice players); a world beyond the machine does not fit; a world
        above the machine less the system's vCPUs, below WORLD_VCPU or odd is refused; on the 48-vCPU machine's three
        domains the allocator places the 20-vCPU world and both 12-vCPU seats on whole cores."""
        from core import machine as cm
        d = sportlib.decl("soccer_hsl")
        tid, t = next((tid, t) for tid, t in g.tasks_of("soccer_hsl") if t["format"] == "duel")
        size = {"seat_vcpu": 12, "world_vcpu": 20, "decided": "X1 11-05 (test)"}
        dd = {**d, "machine": {**(d.get("machine") or {}), "format_size": {"duel": size}}}
        m = g.machine(dd, t)
        pp = m["practice_players"]["count"] * m["practice_players"]["vcpu_each"]
        self.assertEqual((m["seats"]["vcpu_each"], m["world"]["vcpu"], m["machine_vcpu"]), (12, 20, cm.MACHINE_VCPU))
        self.assertEqual(m["world"]["physics_referee"] + m["world"]["render"] + m["world"]["plan"], 20)
        self.assertEqual((m["total_vcpu"], m["fits"]), (12 + 12 + 20 + cm.SYSTEM_VCPU + pp, True))
        self.assertEqual((g.seat_cpus(dd, t), g.sim_cpus(dd, t)), (12, 20 + m["platform_seat"]["vcpu"]))
        self.assertIsNone(g.cpu_layout(dd, t))
        big = {**size, "seat_vcpu": 16, "world_vcpu": 24}                 # 16 + 16 + 24 + 2 > 48
        self.assertFalse(g.machine({**d, "machine": {**(d.get("machine") or {}), "format_size": {"duel": big}}}, t)["fits"])
        for b in ({**size, "world_vcpu": cm.MACHINE_VCPU}, {**size, "world_vcpu": 10}, {**size, "world_vcpu": 21}):
            with self.assertRaises(ValueError, msg=b):
                g.machine({**d, "machine": {**(d.get("machine") or {}), "format_size": {"duel": b}}}, t)
        for xid, x in g.tasks_of("soccer_hsl"):                          # a format without a size: unchanged
            if x["format"] != "duel":
                self.assertEqual(g.machine(dd, x), g.machine(d, x), xid)
        cores = [{"threads": [c, c + 24], "l3": f"{8 * (c // 8)}-{8 * (c // 8) + 7},{8 * (c // 8) + 24}-"
                  f"{8 * (c // 8) + 31}"} for c in range(24)]
        free = {x for c in cores for x in c["threads"]} - {0, 24}          # the system's core
        got = []
        for n in (20, 12, 12):                                              # the world first, then the seats
            x = pool_alloc.take(cores, free, n, False)
            self.assertIsNotNone(x, n)
            self.assertEqual(len(x), n)
            self.assertEqual(sorted(c for c in x if c < 24), sorted(c - 24 for c in x if c >= 24))   # whole cores
            free -= set(x)
            got.append(x)
        self.assertEqual(len(free), 48 - 2 - 44)

    def test_eight_vcpu_seats_on_the_96_machine(self):
        """on the c4d-highcpu-96 (6 L3 domains of 8 cores, threads c and c + 48) the allocator gives a
        16-vCPU world one whole domain and packs six 8-vCPU seats two to a domain, each seat inside one domain and on
        whole cores (tools/pool_alloc.py take, the order of allocate: the world first, then the seats)."""
        cores = [{"threads": [c, c + 48], "l3": f"{8 * (c // 8)}-{8 * (c // 8) + 7},{8 * (c // 8) + 48}-"
                  f"{8 * (c // 8) + 55}"} for c in range(48)]
        dom = {t: c["l3"] for c in cores for t in c["threads"]}
        free = {t for c in cores for t in c["threads"]}
        world = pool_alloc.take(cores, free, 16, False)
        free -= set(world)
        self.assertEqual(len({dom[x] for x in world}), 1)
        seats = []
        for _ in range(6):
            got = pool_alloc.take(cores, free, 8, False)
            free -= set(got)
            seats.append(got)
            self.assertEqual(len(got), 8)
            self.assertEqual(len({dom[x] for x in got}), 1)                  # one L3 domain
            self.assertEqual(sorted(x for x in got if x < 48), sorted(x - 48 for x in got if x >= 48))   # whole cores
        used = [dom[s[0]] for s in seats]
        self.assertTrue(all(used.count(u) == 2 for u in used))             # two seats a domain
        self.assertNotIn(dom[world[0]], used)                              # the world's domain is its own
        self.assertEqual(len(free), 96 - 16 - 48)

    def test_pinned_practice_player_adds_no_vcpu(self):
        """A practice player pinned inside its seat (resources cpuset = "seat", SSL's Sumatra) adds no
        vCPU to the machine (its cpus is a cap within the seat's 16); an unpinned one still adds its cpus."""
        d = sportlib.decl("soccer_ssl")
        duel = next(t for _, t in g.tasks_of("soccer_ssl") if t["format"] == "duel")
        self.assertEqual(g.practice_player_resources(d).get("cpuset"), "seat")
        m = g.machine(d, duel)
        self.assertEqual((m["practice_players"]["count"], m["practice_players"]["vcpu_each"]), (2, 0))
        self.assertEqual((m["total_vcpu"], m["fits"]), (46, True))
        self.assertIn("practice players 2 (inside their seats)", g.machine_line(m))
        pp = d["devworld"]["practice_player"]
        pp["resources"] = {k: v for k, v in pp["resources"].items() if k != "cpuset"}   # unpinned: counted
        m = g.machine(d, duel)
        self.assertEqual((m["practice_players"]["vcpu_each"], m["total_vcpu"], m["fits"]), (8, 62, False))

    def test_one_cpuset_per_seat(self):
        f = lambda d, t: {(r, s): g.pool_lines(d, t, r, s, []) for r in ("player", "practice", "skill") for s in "AB"}
        lines = self.run_with({}, True, f)
        cs = {k: [x for x in v if "cpuset" in x][0] for k, v in lines.items()}
        self.assertEqual(len({cs[(r, "A")] for r in ("player", "practice", "skill")}), 1)
        self.assertIn("RCB_POOL_CPUS_A:-8-15,32-39", cs[("player", "A")])     # one whole L3 domain per seat
        self.assertIn("RCB_POOL_CPUS_B:-16-23,40-47", cs[("skill", "B")])
        sim = self.run_with({}, True, lambda d, t: g.pool_lines(d, t, "sim", "", ["    cpus: 12"]))
        self.assertEqual(sim, ["    cpus: 12", '    cpuset: "${RCB_SIM_CPUS:-1-6,25-30}"'])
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
        sim = self.run_with({"gpus": 1}, True, lambda d, t: g.pool_lines(d, t, "sim", "", ["    cpus: 12"]))
        self.assertFalse(any("device_ids" in x or "nvidia" in x for x in sim))   # the world never takes a GPU slice

    def test_mig_instances_are_allocated_one_per_seat(self):
        """each GPU seat gets its own MIG instance (by MIG UUID) of a GPU in MIG mode."""
        import tempfile
        from unittest import mock
        listing = ("GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-a)\n"
                   "  MIG 2g.48gb     Device  0: (UUID: MIG-0)\n  MIG 2g.48gb     Device  1: (UUID: MIG-1)\n")
        units = pool_alloc.gpus(listing, "0, 10, 0, NVIDIA RTX PRO 6000 Blackwell Server Edition\n")
        cores = [{"threads": [i, i + 32], "l3": "a"} for i in range(32)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pool_alloc, "LEDGER", Path(tmp) / "ledger.json"), \
                mock.patch.object(pool_alloc, "gpus", lambda *a: units), \
                mock.patch.object(pool_alloc, "topology", lambda: cores), \
                mock.patch.object(pool_alloc, "docker_pinned", lambda: set()):
            out = pool_alloc.allocate("t1", {"A": 8, "B": 8}, 12, ["A", "B"])
            self.assertEqual(sorted([out["RCB_POOL_GPU_A"], out["RCB_POOL_GPU_B"]]), ["MIG-0", "MIG-1"])
            with self.assertRaises(pool_alloc.NoRoom):                   # both halves held by t1
                pool_alloc.allocate("t2", {"A": 8}, 12, ["A"])

    def test_seats_get_one_l3_domain_each(self):
        """On the official machine (g4-standard-48: 3 L3 domains of 8 cores, CPU c and c + 24
        the two threads of a core) a duel's world (12) lands in core 0's domain and each 16-vCPU seat gets one whole
        domain of its own (sysfs cache/index3/shared_cpu_list, tools/pool_alloc.py topology / take)."""
        import tempfile
        from unittest import mock
        dom = {0: "0-7,24-31", 1: "8-15,32-39", 2: "16-23,40-47"}
        cores = [{"threads": [c, c + 24], "l3": dom[c // 8]} for c in range(24)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pool_alloc, "LEDGER", Path(tmp) / "ledger.json"), \
                mock.patch.object(pool_alloc, "topology", lambda: cores), \
                mock.patch.object(pool_alloc, "docker_pinned", lambda: set()):
            out = pool_alloc.allocate("duel", {"A": 16, "B": 16}, 12)
        in_dom = lambda cpus, d: set(pool_alloc.parse_list(cpus)) <= set(pool_alloc.parse_list(dom[d]))  # noqa: E731
        self.assertTrue(in_dom(out["RCB_SIM_CPUS"], 0), out)
        self.assertEqual({out["RCB_POOL_CPUS_A"], out["RCB_POOL_CPUS_B"]}, {dom[1], dom[2]})

    def test_platform_seat_gets_its_own_domain(self):
        """a match against a platform seat (scripted opponent): domain 0 = world 12 + system 2, domain 1 =
        seat A, domain 2 = the platform seat, in the compose defaults (RO_PLATFORM_CPUS names the domain, the world's
        container holds it) and from the allocator; a task needing more domains has no default (compose stops)."""
        import tempfile
        from unittest import mock
        d = sportlib.decl(BED)
        d["platform_seat"] = {"formats": ["match"]}
        t = next(x for _, x in g.tasks_of(BED) if x["format"] == "match")
        self.assertEqual(g.cpu_layout(d, t), {"world": "1-6,25-30", "platform": "16-23,40-47",
                                              "seats": {"A": "8-15,32-39"}})
        self.assertEqual(g.sim_cpuset(d, t), "${RCB_SIM_CPUS:-1-6,25-30,16-23,40-47}")
        self.assertEqual(g.sim_env(d, t)["RO_PLATFORM_CPUS"], "${RCB_PLATFORM_CPUS:-16-23,40-47}")
        self.assertEqual(g.sim_cpus(d, t), 28)
        d3 = sportlib.decl("drone")                                       # four seats: no default fits
        race = next(x for _, x in g.tasks_of("drone") if x["format"] == "race")
        self.assertIsNone(g.cpu_layout(d3, race))
        self.assertTrue(g.sim_cpuset(d3, race).startswith("${RCB_SIM_CPUS:?12 vCPU:"))
        cs = [x for x in g.pool_lines(d3, race, "player", "D", []) if "cpuset" in x]
        self.assertTrue(cs[0].startswith('    cpuset: "${RCB_POOL_CPUS_D:?16 vCPU'), cs)
        dom = {0: "0-7,24-31", 1: "8-15,32-39", 2: "16-23,40-47"}
        cores = [{"threads": [c, c + 24], "l3": dom[c // 8]} for c in range(24)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pool_alloc, "LEDGER", Path(tmp) / "ledger.json"), \
                mock.patch.object(pool_alloc, "topology", lambda: cores), \
                mock.patch.object(pool_alloc, "docker_pinned", lambda: set()):
            out = pool_alloc.allocate("m", {"A": 16}, 12, platform=16)
        world = set(pool_alloc.parse_list(out["RCB_SIM_CPUS"])) - set(pool_alloc.parse_list(out["RCB_PLATFORM_CPUS"]))
        self.assertTrue(world <= set(pool_alloc.parse_list(dom[0])) and len(world) == 12, out)
        self.assertEqual((out["RCB_POOL_CPUS_A"], out["RCB_PLATFORM_CPUS"]), (dom[1], dom[2]))
        with tempfile.TemporaryDirectory() as tmp:                        # the sizes, read back from a compose file
            f = Path(tmp) / "docker-compose.yaml"
            f.write_text('cpuset: "${RCB_SIM_CPUS:-1-6,25-30,16-23,40-47}"\ncpuset: "${RCB_POOL_CPUS_A:-8-15,32-39}"\n'
                         'RO_PLATFORM_CPUS: "${RCB_PLATFORM_CPUS:-16-23,40-47}"\n'
                         'cpuset: "${RCB_POOL_CPUS_B:?16 vCPU: no default}"\n')
            self.assertEqual(pool_alloc.sizes_from_compose(f), ({"A": 16, "B": 16}, 12, [], 16))

    def test_platform_seat_measured_size(self):
        """a sport declares its platform seat's size from a measurement ([platform_seat] cpus + measured,
        1 up to a player seat's size); undeclared, the track's seat size. The compose default gives a smaller seat the
        first whole cores of its own domain; the allocator places it by best fit (whole cores)."""
        import tempfile
        from unittest import mock
        d = sportlib.decl(BED)
        t = next(x for _, x in g.tasks_of(BED) if x["format"] == "match")
        d["platform_seat"] = {"formats": ["match"]}
        self.assertEqual(g.machine(d, t)["platform_seat"],
                         {"vcpu": 16, "basis": f"the {g.track(d, t)} track's seat size (not measured)"})
        d["platform_seat"] = {"formats": ["match"], "cpus": 4, "measured": "a handoff, 0.24 ms per step"}
        self.assertEqual(g.platform_seat_cpus(d, t), 4)
        self.assertEqual(g.cpu_layout(d, t)["platform"], "16-17,40-41")
        self.assertEqual(g.sim_cpuset(d, t), "${RCB_SIM_CPUS:-1-6,25-30,16-17,40-41}")
        self.assertEqual(g.sim_env(d, t)["RO_PLATFORM_CPUS"], "${RCB_PLATFORM_CPUS:-16-17,40-41}")
        self.assertEqual(g.sim_cpus(d, t), 16)
        m = g.machine(d, t)
        self.assertEqual(m["platform_seat"], {"vcpu": 4, "basis": "measured: a handoff, 0.24 ms per step"})
        self.assertEqual(m["total_vcpu"], 16 + 12 + 4 + 2 + m["practice_players"]["count"] *
                         m["practice_players"]["vcpu_each"])
        from framework.task import spec as task_spec
        ts = {"machine": m, "seat_resources": {"cpus": 16, "gpus": 0},
              "slots": {"sides": [{"kind": "entrant", "seats": ["A"]}, {"kind": "platform", "seats": []}]}}
        self.assertEqual(task_spec.machine_problems(ts), [])
        self.assertTrue(any("at most a player seat" in x for x in task_spec.machine_problems(
            {**ts, "machine": {**m, "platform_seat": {"vcpu": 17, "basis": "x"}}})))
        self.assertTrue(any("basis" in x for x in task_spec.machine_problems(
            {**ts, "machine": {**m, "platform_seat": {"vcpu": 4}}})))
        for bad in ({"cpus": 4}, {"cpus": 4, "measured": " "}, {"cpus": 0, "measured": "x"},
                    {"cpus": 17, "measured": "x"}, {"cpus": True, "measured": "x"}, {"cpus": 2.5, "measured": "x"}):
            with self.assertRaises(ValueError, msg=bad):
                g.platform_seat_cpus({**d, "platform_seat": {"formats": ["match"], **bad}}, t)
        self.assertEqual(g.domain_head("16-23,40-47", 16), "16-23,40-47")
        self.assertEqual(g.domain_head("16-23,40-47", 3), "16-17,40")
        dom = {0: "0-7,24-31", 1: "8-15,32-39", 2: "16-23,40-47"}
        cores = [{"threads": [c, c + 24], "l3": dom[c // 8]} for c in range(24)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pool_alloc, "LEDGER", Path(tmp) / "ledger.json"), \
                mock.patch.object(pool_alloc, "topology", lambda: cores), \
                mock.patch.object(pool_alloc, "docker_pinned", lambda: set()):
            out = pool_alloc.allocate("m4", {"A": 16}, 12, platform=4)
        plat = pool_alloc.parse_list(out["RCB_PLATFORM_CPUS"])
        self.assertEqual(len(plat), 4)
        self.assertTrue(all(c + 24 in plat for c in plat if c < 24))          # whole cores
        self.assertFalse(set(plat) & set(pool_alloc.parse_list(out["RCB_POOL_CPUS_A"])))
        self.assertTrue(set(plat) <= set(pool_alloc.parse_list(out["RCB_SIM_CPUS"])))

    def test_platform_seat_level_cpus(self):
        """core 0.5.13 (PLATCPU): soccer_ssl's level 4 (a held-out opponent, not a task level) has a size of
        its own ([platform_seat] level_cpus = {"4" = 8}): the match task stays sized for L1-L3 (2) and records
        by_level; a Run of level 4 reserves 8 (framework backends: platform_vcpu; legacy runners: pool_alloc alloc
        --platform 8, the world's own CPUs unchanged); level_cpus is validated like cpus."""
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from unittest import mock
        from framework.backends.base import platform_vcpu
        from framework.run.runner import Runner
        d = sportlib.decl("soccer_ssl")
        t = next(x for _, x in g.tasks_of("soccer_ssl") if x["format"] == "match")
        self.assertEqual(d["platform_seat"]["level_cpus"], {"4": 8})
        self.assertEqual(g.platform_seat_cpus(d, t), 2)
        m = g.machine(d, t)
        self.assertEqual((m["platform_seat"]["vcpu"], m["platform_seat"]["by_level"]), (2, {"4": 8}))
        from framework.task import spec as task_spec
        ts = {"machine": m, "seat_resources": {"cpus": m["seats"]["vcpu_each"], "gpus": 0},
              "slots": {"sides": [{"kind": "entrant", "seats": ["A"]}, {"kind": "platform", "seats": []}]}}
        self.assertEqual(task_spec.machine_problems(ts), [])
        bad = {**m, "platform_seat": {**m["platform_seat"], "by_level": {"4": 99}}}
        self.assertTrue(any("by_level" in x for x in task_spec.machine_problems({**ts, "machine": bad})))
        self.assertEqual(platform_vcpu({"machine": m}), 2)
        self.assertEqual(platform_vcpu({"machine": m}, "4"), 8)
        self.assertEqual(platform_vcpu({"machine": m}, 2), 2)
        self.assertEqual(platform_vcpu({"machine": {"platform_seat": {"vcpu": 0}}}, "4"), 0)
        self.assertEqual(Runner._level({"overrides": {"RCB_LEVEL": "4"}, "seed": {"kind": "dev"}}), "4")
        self.assertEqual(Runner._level({"seed": {"kind": "hidden", "ref": "hidden-pool/match/l4/3"}}), "4")
        self.assertIsNone(Runner._level({"seed": {"kind": "dev", "value": 1}}))
        for bad_ps in ({"level_cpus": {"4": 0}}, {"level_cpus": {"4": 17}}, {"level_cpus": {"x": 8}},
                       {"level_cpus": {"4": 2.5}}, {"level_cpus": {"4": 8}, "measured": ""}):
            with self.assertRaises(ValueError, msg=bad_ps):
                g.platform_seat_cpus({**d, "platform_seat": {**d["platform_seat"], **bad_ps}}, t)
        compose = ('services:\n  sim:\n    cpuset: "${RCB_SIM_CPUS:-1-6,25-30,16,40}"\n'
                   '    environment:\n      RO_PLATFORM_CPUS: "${RCB_PLATFORM_CPUS:-16,40}"\n'
                   '  player:\n    cpuset: "${RCB_POOL_CPUS_A:-8-15,32-39}"\n')
        dom = {0: "0-7,24-31", 1: "8-15,32-39", 2: "16-23,40-47"}
        cores = [{"threads": [c, c + 24], "l3": dom[c // 8]} for c in range(24)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pool_alloc, "LEDGER", Path(tmp) / "ledger.json"), \
                mock.patch.object(pool_alloc, "topology", lambda: cores), \
                mock.patch.object(pool_alloc, "docker_pinned", lambda: set()):
            f = Path(tmp) / "docker-compose.yaml"
            f.write_text(compose)
            self.assertEqual(pool_alloc.sizes_from_compose(f)[3], 2)
            out = io.StringIO()
            with redirect_stdout(out):
                rc = pool_alloc.main(["alloc", "--trial", "l4", "--compose", str(f), "--platform", "8", "--json"])
            self.assertEqual(rc, 0)
            env = json.loads(out.getvalue())
            plat = pool_alloc.parse_list(env["RCB_PLATFORM_CPUS"])
            self.assertEqual(len(plat), 8)
            self.assertEqual(len(pool_alloc.parse_list(env["RCB_SIM_CPUS"])), 12 + 8)    # the world's 12 + 8
            self.assertTrue(set(plat) <= set(pool_alloc.parse_list(env["RCB_SIM_CPUS"])))
            nop = Path(tmp) / "noplat.yaml"
            nop.write_text(compose.replace('    environment:\n      RO_PLATFORM_CPUS: "${RCB_PLATFORM_CPUS:-16,40}"\n', "")
                           .replace("1-6,25-30,16,40", "1-6,25-30"))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(pool_alloc.main(["alloc", "--trial", "np", "--compose", str(nop), "--platform", "8"]),
                                 2)

    def test_practice_holds_a_share_of_the_world_in_the_preparation(self):
        """X1RT 11-03 (core/lend.py; [devworld] lend_world_cpus): each seat's practice service holds its pool plus an
        equal share of the world's whole cores (compose default and allocator); its seat's own vCPUs as
        PRACTICE_OWN_CPUS; the world gets the URLs to ask back; the seat's own container never holds a world vCPU."""
        import tempfile
        from unittest import mock
        d = sportlib.decl("beachvolleyball")
        t = dict(g.tasks_of("beachvolleyball"))["beachvolleyball-duel-engineer-standard"]
        self.assertEqual(g.lend_share(d, t), 0)
        d["devworld"]["lend_world_cpus"] = True
        self.assertEqual(g.lend_share(d, t), 6)                           # world 12, two seats: 3 whole cores each
        svc, out = None, {}
        for line in g.compose(d, t).splitlines():
            if line.startswith("  ") and not line.startswith("   ") and line.rstrip().endswith(":"):
                svc = line.strip()[:-1]
            for k in ("cpus", "cpuset", "PRACTICE_OWN_CPUS", "RO_LEND_PRACTICE"):
                if line.strip().startswith(k + ":"):
                    out[(svc, k)] = line.split(":", 1)[1].strip().strip('"')
        self.assertEqual(out[("practice_a", "cpus")], "22")
        self.assertEqual(out[("practice_a", "cpuset")], "${RCB_PRACTICE_CPUS_A:-1-3,8-15,25-27,32-39}")
        self.assertEqual(out[("practice_b", "cpuset")], "${RCB_PRACTICE_CPUS_B:-4-6,16-23,28-30,40-47}")
        self.assertEqual(out[("practice_a", "PRACTICE_OWN_CPUS")], "${RCB_POOL_CPUS_A:-8-15,32-39}")
        self.assertEqual(out[("seat_a", "cpuset")], "${RCB_POOL_CPUS_A:-8-15,32-39}")
        self.assertEqual(out[("sim", "RO_LEND_PRACTICE")], "A=http://practice_a:8100,B=http://practice_b:8100")
        dom = {0: "0-7,24-31", 1: "8-15,32-39", 2: "16-23,40-47"}
        cores = [{"threads": [c, c + 24], "l3": dom[c // 8]} for c in range(24)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pool_alloc, "LEDGER", Path(tmp) / "ledger.json"), \
                mock.patch.object(pool_alloc, "topology", lambda: cores), \
                mock.patch.object(pool_alloc, "docker_pinned", lambda: set()):
            a = pool_alloc.allocate("duel", {"A": 16, "B": 16}, 12)
        P = pool_alloc.parse_list  # noqa: N806
        world, pa, pb = set(P(a["RCB_SIM_CPUS"])), set(P(a["RCB_PRACTICE_CPUS_A"])), set(P(a["RCB_PRACTICE_CPUS_B"]))
        sa, sb = set(P(a["RCB_POOL_CPUS_A"])), set(P(a["RCB_POOL_CPUS_B"]))
        self.assertTrue(sa < pa and sb < pb and len(pa - sa) == len(pb - sb) == 6, a)
        self.assertTrue((pa - sa) | (pb - sb) <= world and not (pa - sa) & (pb - sb), a)
        self.assertTrue(all((c + 24 in pa) == (c in pa) for c in range(24)), a)    # whole cores

    def test_alloc_whole_cores(self):
        cores = [{"threads": [i, i + 8], "l3": "a" if i < 4 else "b"} for i in range(8)]
        free = set(range(16))
        got = pool_alloc.take(cores, free, 6, False)
        self.assertEqual(len(got), 6)
        self.assertTrue(all((c + 8 in got) for c in got if c < 8))      # both threads of each core
        self.assertEqual(pool_alloc.take(cores, set(range(3)), 2, False), None)
        self.assertEqual(pool_alloc.fmt_list(pool_alloc.parse_list("0-2,8,9-10")), "0-2,8-10")


class DeadHolders(unittest.TestCase):
    """A reservation the Runner made records its holder (pid, host, start time). A holder that ended on this host
    (a driver killed by SIGKILL / the OOM killer) frees its cores at the next allocation once no container pins them;
    a live holder, another host's, an entry without a holder, or one whose containers still run are kept, and the
    refusal names every holder and the compose projects pinning CPUs, with the recovery."""

    def setUp(self):
        import tempfile  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415
        self.tmp = tempfile.TemporaryDirectory()
        self.cores = [{"threads": [i, i + 4], "l3": "a"} for i in range(4)]       # 8 logical CPUs
        self.pinned, self.projects = set(), {}
        self.patches = [mock.patch.object(pool_alloc, "LEDGER", Path(self.tmp.name) / "ledger.json"),
                        mock.patch.object(pool_alloc, "topology", lambda: self.cores),
                        mock.patch.object(pool_alloc, "docker_pinned", lambda: set(self.pinned)),
                        mock.patch.object(pool_alloc, "docker_projects", lambda: dict(self.projects))]
        for x in self.patches:
            x.start()

    def tearDown(self):
        for x in self.patches:
            x.stop()
        self.tmp.cleanup()

    @staticmethod
    def dead_pid() -> int:
        import subprocess  # noqa: PLC0415
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        return p.pid

    def hold(self, **holder):
        pool_alloc.allocate("old-run", {"A": 4}, 4, holder=holder or None)      # the whole host

    def take(self):
        return pool_alloc.allocate("new-run", {"A": 4}, 4, holder=pool_alloc.holder())

    def test_a_dead_holders_cores_are_freed(self):
        self.hold(pid=self.dead_pid(), host=os.uname().nodename, pstart="1")
        self.assertIn("RCB_POOL_CPUS_A", self.take())
        import json  # noqa: PLC0415
        data = json.loads(pool_alloc.LEDGER.read_text())
        self.assertEqual(sorted(data), ["new-run"])
        self.assertEqual(data["new-run"]["pid"], os.getpid())

    def test_kept_when_alive_elsewhere_unknown_or_its_containers_run(self):
        me = pool_alloc.holder()
        dead = self.dead_pid()
        for case, holder, pinned in (("live", me, set()),
                                     ("another host", dict(pid=dead, host="other-host", pstart="1"), set()),
                                     ("no holder", {}, set()),
                                     ("containers still up", dict(pid=dead, host=os.uname().nodename, pstart="1"),
                                      {0, 4})):
            with self.subTest(case=case):
                pool_alloc.LEDGER.unlink(missing_ok=True)
                self.pinned = set()
                self.hold(**holder)
                self.pinned, self.projects = pinned, ({"eo-fx-1-r1": sorted(pinned)} if pinned else {})
                with self.assertRaises(pool_alloc.NoRoom) as e:
                    self.take()
                why = str(e.exception)
                self.assertIn("held by old-run (", why)
                if holder.get("pid"):
                    self.assertIn(f"pid {holder['pid']} on {holder['host']}", why)
                if pinned:
                    self.assertIn("ended", why)
                    self.assertIn("containers pinning CPUs: eo-fx-1-r1 (2)", why)
                    self.assertIn("docker compose -p <project> down -v", why)

    def test_a_silent_docker_keeps_a_dead_holders_entry(self):
        """docker times out, fails or is not on PATH: its empty answer says nothing about the killed Run's
        containers, so the entry stays (until its TTL, as before); only a docker that answers frees it."""
        import subprocess  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415
        real_pinned = self.patches[2]
        real_pinned.stop()                                  # the real docker_pinned, its docker call faked
        try:
            def timeout(*a, **k):
                raise subprocess.TimeoutExpired(a[0], 30)

            def failing(*a, **k):
                return subprocess.CompletedProcess(a[0], 1, "", "Cannot connect to the Docker daemon")

            def absent(*a, **k):
                raise FileNotFoundError(2, "No such file or directory", "docker")
            def answers(*a, **k):
                return subprocess.CompletedProcess(a[0], 0, "", "")
            for case, run, kept in (("timeout", timeout, True), ("error", failing, True), ("no docker", absent, True),
                                    ("answers: none", answers, False)):
                with self.subTest(case=case):
                    pool_alloc.LEDGER.unlink(missing_ok=True)
                    with mock.patch.object(pool_alloc.subprocess, "run", run):
                        self.assertEqual(getattr(pool_alloc.docker_pinned(), "known", True), not kept)
                        self.hold(pid=self.dead_pid(), host=os.uname().nodename, pstart="1")
                        if kept:
                            with self.assertRaises(pool_alloc.NoRoom):
                                self.take()
                        else:
                            self.assertIn("RCB_POOL_CPUS_A", self.take())
        finally:
            real_pinned.start()

    def test_holder_gone(self):
        host = os.uname().nodename
        self.assertFalse(pool_alloc.holder_gone(pool_alloc.holder()))
        self.assertTrue(pool_alloc.holder_gone({"pid": self.dead_pid(), "host": host}))
        self.assertTrue(pool_alloc.holder_gone({"pid": os.getpid(), "host": host, "pstart": "0"}))   # pid reused
        self.assertFalse(pool_alloc.holder_gone({"pid": self.dead_pid(), "host": "elsewhere"}))
        self.assertFalse(pool_alloc.holder_gone({}))


if __name__ == "__main__":
    unittest.main()
