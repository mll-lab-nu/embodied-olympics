#!/usr/bin/env python3
"""Unit tests of the backends' pure parts (no docker): names derived from our Run IDs, the seat groups of a task, the
delivered-resource reading of `docker inspect`, the pre-start check's modes and waivers, the isolation probe's verdict.

    python3 framework/backends/tests/test_units.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import base, compose, harbor  # noqa: E402
from framework.run import entries, tasks  # noqa: E402

from framework.run.tests import shapes  # noqa: E402

TT = shapes.duel()          # a two-seat duel of this tree with a practice sidecar per seat (no sport is named)


def tt_view():
    """The duel's view; a gen-2 checkout keeps only the Task's own files in git, so its package is written first
    (`generate.py ensure`, as the Runner does before a match)."""
    d = tasks.locate(TT)
    if (d / "manifest.lock.json").is_file() and not (d / "task.toml").is_file():
        tasks.ensure_package(d)
    return tasks.view(TT)


class Names(unittest.TestCase):
    def test_ours_not_harbors(self):
        rid = "ADHOC-20261020T182517-e1575f/run-2"
        self.assertEqual(compose.project_name(rid), "eo-adhoc-20261020t182517-e1575f-r2")
        self.assertEqual(harbor.job_name(rid), "ADHOC-20261020T182517-e1575f_run-2")
        self.assertEqual(harbor.compose_project("sportname-duel-wallclock-progr__tp99qku"),
                         "sportname-duel-wallclock-progr__tp99qku__env")


class Delivered(unittest.TestCase):
    def test_a_gpu_seat_reports_its_device(self):
        c = {"HostConfig": {"CpusetCpus": "2-3,18-19", "Memory": 1 << 30,
                            "DeviceRequests": [{"Driver": "nvidia", "DeviceIDs": ["1"], "Capabilities": [["gpu"]]}]},
             "Config": {"Env": []}, "State": {"OOMKilled": False}, "Image": "sha256:x"}
        r = compose._container_resources(c)
        self.assertEqual((r["gpu"], r["cpuset"], r["memory"]), ("1", "2-3,18-19", "1GiB"))
        c["HostConfig"]["DeviceRequests"] = []
        self.assertIsNone(compose._container_resources(c)["gpu"])


class Events(unittest.TestCase):
    def test_container_events_after_the_match_are_no_fault(self):
        with tempfile.TemporaryDirectory() as d:
            log = base.EventLog(Path(d) / "events.jsonl")
            a = log.add("container_exit", service="sim", code=137)             # during the match: a fault
            log.add("match_end", reason="match_over")
            b = log.add("container_exit", service="seat_a", code=0)            # after it: the seats' own end
            log.tearing_down()
            c = log.add("container_kill", service="sim", signal="15")          # the teardown: the backend's
            self.assertTrue(a["during_match"])
            self.assertFalse(b["during_match"])
            self.assertNotIn("by", b)
            self.assertEqual((c["during_match"], c["by"]), (False, "backend"))


class CpuUnits(unittest.TestCase):
    def test_whole_cores_are_reserved_as_both_threads(self):
        from framework.run import alloc  # noqa: PLC0415
        tpc = alloc.threads_per_core()
        self.assertGreaterEqual(tpc, 1)
        self.assertEqual(alloc.logical(3, "core"), 3 * tpc)     # eo-taskspec seat_resources.cpus: physical cores
        self.assertEqual(alloc.logical(3, "thread"), 3)         # gen-1 compose cpus: logical CPUs


class HostCapacity(unittest.TestCase):
    """A Task that cannot fit this host at all is refused once, with the cores it needs and the host has, never
    retried (framework/run/runner.py REFUSED_FOR_GOOD)."""

    def test_too_small_host_one_sentence(self):
        why = base.host_capacity_problem(2, 16, 12, 0, 2, 16)      # a duel: 2 x 16 + 12 = 44 vCPUs, 22 cores
        self.assertIn("needs 22 whole cores (44 vCPUs", why)
        self.assertIn("this host has 16 (32 vCPUs)", why)
        self.assertNotIn("\n", why)
        self.assertIsNone(base.host_capacity_problem(2, 16, 12, 0, 2, 24))
        self.assertIn("platform seat 8", base.host_capacity_problem(1, 16, 12, 8, 2, 16))

    def test_never_retried_never_waived(self):
        from framework.run import runner  # noqa: PLC0415
        self.assertTrue("host_capacity".startswith(runner.REFUSED_FOR_GOOD))
        self.assertEqual(base.category_of("host_capacity"), "topology")
        with tempfile.TemporaryDirectory() as d:
            import json  # noqa: PLC0415
            (Path(d) / "preflight.json").write_text(json.dumps({"checks": [{"name": "host_capacity", "ok": False}]}))
            self.assertTrue(runner.Runner._refused_for_good(Path(d)))
        self.assertFalse(base.waivable({"name": "host_capacity", "ok": False, "category": "topology"}, "dev"))


class NetworkPool(unittest.TestCase):
    def test_pool_size_from_the_daemon_config(self):
        import json  # noqa: PLC0415
        from framework.backends import docker as dk  # noqa: PLC0415
        os.environ.pop("EO_DOCKER_NETWORK_POOL", None)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "daemon.json"
            self.assertEqual(dk.network_pool_size(f), 31)                     # no file: docker's built-in pools
            f.write_text(json.dumps({"data-root": "/data/docker"}))
            self.assertEqual(dk.network_pool_size(f), 31)                     # no default-address-pools
            f.write_text(json.dumps({"default-address-pools": [{"base": "172.16.0.0/12", "size": 24},
                                                               {"base": "192.168.0.0/16", "size": 24}]}))
            self.assertEqual(dk.network_pool_size(f), 4096 + 256)             # /24 pools
            with mock.patch.dict(os.environ, {"EO_DOCKER_NETWORK_POOL": "40"}):
                self.assertEqual(dk.network_pool_size(f), 40)


class SeatGroups(unittest.TestCase):
    def test_practice_sidecar_joins_its_seat(self):
        tv = tt_view()
        svc = tasks.load_yaml_compose(tv.path / "environment" / "docker-compose.yaml").get("services") or {}
        for s in ("a", "b"):          # all its practice services (sidecar, NPC, player) join it; no network does
            want = [f"seat_{s}"] + [n for n in svc if n.startswith("practice") and n.endswith(f"_{s}")]
            self.assertIn(f"practice_{s}", want)
            self.assertEqual(compose._seat_group(tv, s.upper()), want)

    def test_inspect_reading(self):
        c = {"HostConfig": {"CpusetCpus": "3-5,19-21", "NanoCpus": 6_000_000_000, "Memory": 12 << 30,
                            "PidsLimit": 512}, "Config": {"Env": ["A=1"]}, "State": {"OOMKilled": False},
             "Image": "sha256:abc"}
        r = compose._container_resources(c)
        self.assertEqual((r["cpuset"], r["memory"], r["pids"], r["gpu"]), ("3-5,19-21", "12GiB", 512, None))


def guarantees_file(tv, d: str) -> str:
    """A host registry declaring a passing full-load test for the task's sport, slowdown and seats (the service
    guarantee is never waived, so a host without one runs no match)."""
    f = Path(d) / "service_guarantees.json"
    f.write_text(json.dumps([{"backend": "*", "sport": tv.sport, "slowdown": tv.slowdown, "seats": len(tv.seats),
                              "result": "pass", "report": "test"}]))
    return str(f)


class PreStartCheck(unittest.TestCase):
    def setUp(self):
        shapes.images_on_host(self)          # a CI host without the sport images (GitHub-hosted)
        os.environ["EO_POOL"] = "off"
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["EO_SERVICE_GUARANTEES"] = guarantees_file(tt_view(), self.tmp.name)

    def tearDown(self):
        os.environ.pop("EO_POOL", None)
        os.environ.pop("EO_SERVICE_GUARANTEES", None)
        self.tmp.cleanup()

    def be(self):
        b = compose.ComposeBackend(log=lambda *a: None)
        b.free_networks = lambda: 100
        return b

    def test_official_refuses_dev_waives(self):
        tv = tt_view()
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        off = self.be().check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="official")
        self.assertEqual(off["result"], "refuse")
        self.assertIn("backend_certified", [c["name"] for c in off["checks"] if not c["ok"]])
        dev = self.be().check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="dev")
        self.assertEqual(dev["result"], "accept")
        self.assertTrue(all(c.get("waived") for c in dev["checks"] if not c["ok"]))
        self.assertEqual(dev["mode"], "dev")

    def test_too_few_networks_refuse_in_dev_mode_too(self):
        tv = tt_view()
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        b = self.be()
        b.free_networks = lambda: 0
        dev = b.check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="dev")
        self.assertEqual(dev["result"], "refuse")
        net = [c for c in dev["checks"] if c["name"] == "networks"][0]
        self.assertEqual((net["ok"], net.get("waived")), (False, None))

    def test_built_in_entries_need_only_the_lean_networks(self):
        """ComposeBackend plays built-in entries on the network-lean stack (one network per seat: no install egress,
        no `default`), so its check asks for those; one fewer refuses, in dev mode too (#272 with #273)."""
        tv = tt_view()
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        b = self.be()
        need = b.networks_needed(tv.requirements(), ents, task=tv)
        nets = tasks.load_yaml_compose(tv.path / "environment" / "docker-compose.yaml").get("networks") or {}
        lean = [n for n in nets if n != "default" and not n.startswith("egress")]   # a seat's, a practice NPC's
        self.assertEqual(need, len(lean))
        self.assertGreaterEqual(need, len(tv.seats))
        self.assertLess(need, tv.requirements()["networks"])
        b.free_networks = lambda: need
        self.assertEqual(b.check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="dev",
                                 reserve=False)["result"], "accept")
        b.free_networks = lambda: need - 1
        dev = b.check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="dev", reserve=False)
        self.assertEqual(dev["result"], "refuse")
        net = [c for c in dev["checks"] if c["name"] == "networks"][0]
        self.assertEqual((net["need"], net["ok"], net.get("waived")), (need, False, None))

    def test_model_entry_on_compose_needs_its_credentials(self):
        """ComposeBackend launches a model entry through its seat adapter (model_seats.py); without a credentials
        file for the seat the pre-start check refuses it, in dev mode too (test_compose_model.py has the rest)."""
        tv = tt_view()
        ents = {"A": entries.resolve("opus"), "B": entries.resolve("oracle")}
        pre = self.be().check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="dev")
        self.assertEqual(pre["result"], "refuse")
        bad = [c["name"] for c in pre["checks"] if not c["ok"]]
        self.assertNotIn("launch.A", bad)
        self.assertIn("credentials.A", bad)

    def test_persistent_needs_carry_capable_adapters(self):
        tv = tt_view()
        hb = harbor.HarborBackend(log=lambda *a: None)
        # the carry rows only: the "networks" row must not depend on the host daemon's free docker networks (a CI runner
        # with docker's 31 default pools and other users' networks failed on it)
        hb.free_networks = lambda: 1000
        ents = {s: entries.resolve("nop") for s in tv.seats}             # Harbor's own nop agent loads nothing
        with mock.patch.object(harbor, "guard", lambda h=None: (True, "")):
            pre = hb.check("ADHOC-x/run-1", tv.requirements(persistent=True), ents, task=tv, mode="dev")
        self.assertEqual(pre["result"], "refuse")
        self.assertEqual(sorted(c["name"] for c in pre["checks"] if not c["ok"] and not c.get("waived")),
                         ["carry.A", "carry.B"])
        ents = {s: entries.resolve("oracle") for s in tv.seats}          # the reference player runs as OracleSeat
        with mock.patch.object(harbor, "guard", lambda h=None: (True, "")):
            pre = hb.check("ADHOC-x/run-1", tv.requirements(persistent=True), ents, task=tv, mode="dev")
        self.assertFalse([c for c in pre["checks"] if c["name"].startswith("carry.") and not c["ok"]], pre["checks"])
        rec = dict(entries.resolve("oracle").record)
        rec.pop("entry_digest")
        rec["harness"] = dict(rec["harness"], adapter={"ref": harbor.ORACLE_SEAT, "digest": "sha256:" + "0" * 64})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.json"
            p.write_text(__import__("json").dumps(rec))
            seat = entries.resolve(str(p))
        with mock.patch.object(harbor, "guard", lambda h=None: (True, "")):
            pre = hb.check("ADHOC-x/run-1", tv.requirements(persistent=True), {s: seat for s in tv.seats}, task=tv,
                           mode="dev")
        self.assertEqual(pre["result"], "accept", [c for c in pre["checks"] if not c["ok"]])


class DevWaivers(unittest.TestCase):
    """Decided 10-21 (fwspec decision 7): dev mode may waive the resource shape, the backend's certification and the
    GPU model; never isolation, no internet, the observation whitelist, evidence sealing or network capacity; the
    categories the decision does not list (topology, harness, snapshot, timing) are not waived either. The service
    guarantee is part of the backend's certification: dev waives it, official requires it. Every
    pre-start row carries its category (fwspec preflight.schema.yaml)."""

    SCHEMA_CATEGORIES = {"resource_shape", "certification", "gpu_model", "isolation", "no_internet",
                         "observation_whitelist", "evidence_sealing", "network_capacity", "topology", "harness",
                         "snapshot", "timing"}

    def setUp(self):
        shapes.images_on_host(self)          # a CI host without the sport images (GitHub-hosted)
        os.environ["EO_POOL"] = "off"
        self.tmp = tempfile.TemporaryDirectory()
        self.tv = tt_view()
        os.environ["EO_SERVICE_GUARANTEES"] = guarantees_file(self.tv, self.tmp.name)
        self.ents = {s: entries.resolve("oracle") for s in self.tv.seats}

    def tearDown(self):
        os.environ.pop("EO_POOL", None)
        os.environ.pop("EO_SERVICE_GUARANTEES", None)
        self.tmp.cleanup()

    def be(self, **caps):
        b = compose.ComposeBackend(log=lambda *a: None)
        b.free_networks = lambda: 100
        real = b.capabilities

        def patched():
            out = real()
            out["capabilities"].update(caps)
            return out
        b.capabilities = patched
        return b

    def check(self, b, mode, **kw):
        return b.check("ADHOC-x/run-1", self.tv.requirements(), self.ents, task=self.tv, mode=mode, **kw)

    def test_the_lists_are_the_decided_ones(self):
        self.assertEqual(set(base.WAIVABLE_CATEGORIES), {"resource_shape", "certification", "gpu_model"})
        self.assertEqual(set(base.NEVER_WAIVED), {"isolation", "no_internet", "observation_whitelist",
                                                  "evidence_sealing", "network_capacity"})
        self.assertEqual(set(base.NEVER_WAIVED_UNLISTED), {"topology", "harness", "snapshot", "timing"})
        self.assertEqual(set(base.CATEGORIES), self.SCHEMA_CATEGORIES)
        self.assertFalse(set(base.WAIVABLE_CATEGORIES) & (set(base.NEVER_WAIVED) | set(base.NEVER_WAIVED_UNLISTED)))
        with self.assertRaises(KeyError):            # a backend cannot add an uncategorised row
            base.category_of("something_new")

    def test_every_row_has_a_category(self):
        for mode in ("official", "dev"):
            pre = self.check(self.be(), mode)
            self.assertTrue(pre["checks"])
            for r in pre["checks"]:
                self.assertIn(r.get("category"), self.SCHEMA_CATEGORIES, r)
                if r.get("waived"):
                    self.assertEqual(mode, "dev")
                    self.assertIn(r["category"], base.WAIVABLE_CATEGORIES, r)
        names = {r["name"] for r in self.check(self.be(), "dev")["checks"]}
        self.assertTrue({"isolation", "no_internet", "observation_whitelist", "collect", "networks"} <= names, names)

    def test_dev_waives_shape_certification_gpu_model_only(self):
        dev = self.check(self.be(), "dev")                       # this host: no certification
        self.assertEqual(dev["result"], "accept", [r for r in dev["checks"] if not r["ok"]])
        cert = [r for r in dev["checks"] if r["name"] == "backend_certified"][0]
        self.assertEqual((cert["category"], cert["ok"], cert.get("waived")), ("certification", False, True))
        self.assertEqual(self.check(self.be(), "official")["result"], "refuse")
        with mock.patch.object(base, "_mem_available", lambda: 1):              # the resource shape: memory
            dev = self.check(self.be(), "dev")
        mem = [r for r in dev["checks"] if r["name"] == "memory"][0]
        self.assertEqual((dev["result"], mem["category"], mem.get("waived")), ("accept", "resource_shape", True))
        rows = [{"name": "gpu_model", "need": "rtx4090", "offer": "NVIDIA A40", "ok": False}]   # the GPU model
        self.assertEqual(base.verdict_of(rows, "dev"), "accept")
        self.assertEqual((rows[0]["category"], rows[0].get("waived")), ("gpu_model", True))
        self.assertEqual(base.verdict_of(rows, "official"), "refuse")
        self.assertIsNone(rows[0].get("waived"))
        self.assertTrue(base.gpu_class_matches("rtx4090", "NVIDIA GeForce RTX 4090"))
        self.assertFalse(base.gpu_class_matches("rtx4090", "NVIDIA A40"))
        # the official class is one MIG 2g.48gb+gfx instance of an RTX PRO 6000; a whole card or another
        # slice is not of it. nvidia-smi -L names the instance by its base profile ("MIG 2g.48gb", the test VM 10-31)
        half = "rtxpro6000/mig-2g.48gb+gfx"
        card = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        for ok in (f"{card} MIG 2g.48gb+gfx", f"{card} MIG 2g.48gb"):
            self.assertTrue(base.gpu_class_matches(half, ok), ok)
        for other in (card, f"{card} MIG 4g.96gb", f"{card} MIG 1g.24gb+gfx", f"{card} MIG 2g.48gb+me",
                      "NVIDIA GeForce RTX 4090"):
            self.assertFalse(base.gpu_class_matches(half, other), other)

    def test_compose_stop_variable(self):
        """${VAR:?message} (a cpuset with no default on the official machine): the plan stops as compose does."""
        from framework.backends import apptainer_plan as ap
        self.assertEqual(ap.subst("${RCB_POOL_CPUS_C:?16 vCPU: run the allocator}", {"RCB_POOL_CPUS_C": "4-7"}), "4-7")
        with self.assertRaises(ap.PlanError):
            ap.subst("${RCB_POOL_CPUS_C:?16 vCPU: run the allocator}", {})
        self.assertEqual(ap.subst("${RCB_SIM_CPUS:-1-6,25-30}", {}), "1-6,25-30")

    def test_mig_instances_are_the_gpu_units(self):
        """A GPU in MIG mode: each instance is an allocatable unit, given to a seat by its MIG UUID, and a device name
        "<GPU name> MIG <profile>". The listing is the real `nvidia-smi -L` of the RTX PRO 6000 test VM
        in halves (10-31)."""
        from framework.run import admission, alloc
        listing = ("GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-343b8ac5-5d89-37da-5e34-42273a4e758f)\n"
                   "  MIG 2g.48gb     Device  0: (UUID: MIG-d795bb51-3bf9-5875-8588-ee21c247d292)\n"
                   "  MIG 2g.48gb     Device  1: (UUID: MIG-3bb4d2a1-9ce3-5bb8-b242-54f424e1996f)\n")
        table = "0, 1200, 3, NVIDIA RTX PRO 6000 Blackwell Server Edition\n1, 0, 0, NVIDIA GeForce RTX 4090\n"
        self.assertEqual([(m["gpu"], m["profile"], m["uuid"]) for m in admission.mig_table(listing)],
                         [("0", "2g.48gb", "MIG-d795bb51-3bf9-5875-8588-ee21c247d292"),
                          ("0", "2g.48gb", "MIG-3bb4d2a1-9ce3-5bb8-b242-54f424e1996f")])
        units = alloc.PA.gpus(listing, table)
        self.assertEqual([u["index"] for u in units], ["MIG-d795bb51-3bf9-5875-8588-ee21c247d292",
                                                       "MIG-3bb4d2a1-9ce3-5bb8-b242-54f424e1996f", "1"])
        self.assertEqual(units[0]["name"], "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb")
        with mock.patch.object(alloc.PA, "gpus", lambda: units):
            names = base.Backend.gpu_models(self.be())
        self.assertEqual([base.gpu_class_matches("rtxpro6000/mig-2g.48gb+gfx", n) for n in names], [True, True, False])

    def test_never_waived_in_dev(self):
        iso_ok = {"seat_network": "isolated", "cross_seat": "deny", "egress_after_install": "cut"}
        cases = {"isolation": {"isolation": dict(iso_ok, seat_network="shared")},
                 "no_internet": {"isolation": dict(iso_ok, egress_after_install="open")},
                 "observation_whitelist": {"seat_auth": None},
                 "collect": {"collect": False},
                 "long_running_harness": {"long_running_harness": False},
                 "seats": {"max_seats": 1}}
        for name, caps in cases.items():
            with self.subTest(name):
                dev = self.check(self.be(**caps), "dev")
                bad = [r for r in dev["checks"] if r["name"] == name][0]
                self.assertEqual((dev["result"], bad["ok"], bad.get("waived")), ("refuse", False, None), bad)
                self.assertNotIn(bad["category"], base.WAIVABLE_CATEGORIES)
        b = self.be()
        b.free_networks = lambda: 0                               # network capacity
        net = [r for r in self.check(b, "dev")["checks"] if r["name"] == "networks"][0]
        self.assertEqual((net["category"], net.get("waived")), ("network_capacity", None))

    def test_service_guarantee_is_certification(self):
        """The service guarantee counts as part of the backend's certification: a dev Run on a host with no
        full-load result goes ahead with the row waived (unofficial); an official Run is refused on it."""
        os.environ["EO_SERVICE_GUARANTEES"] = str(Path(self.tmp.name) / "none.json")   # no full-load result
        dev = self.check(self.be(), "dev")
        sg = [r for r in dev["checks"] if r["name"] == "service_guarantee"][0]
        self.assertEqual((dev["result"], sg["category"], sg["ok"], sg.get("waived")),
                         ("accept", "certification", False, True))
        self.assertIn("an official Run requires it", sg["offer"])
        off = self.check(self.be(), "official")
        sg = [r for r in off["checks"] if r["name"] == "service_guarantee"][0]
        self.assertEqual((off["result"], sg["category"], sg["ok"], sg.get("waived")),
                         ("refuse", "certification", False, None))
        rows = [{"name": "service_guarantee", "need": "badminton_g1 x1, 2 seats", "offer": "none", "ok": False}]
        self.assertEqual(base.verdict_of(rows, "official"), "refuse")     # the service guarantee alone
        self.assertIsNone(rows[0].get("waived"))
        self.assertEqual(base.verdict_of(rows, "dev"), "accept")
        self.assertTrue(rows[0].get("waived"))

    def test_declared_certification(self):
        """The backend's certification id comes from the operator's file outside the repository ($EO_BACKEND_
        CERTIFICATIONS): rows match by kind (or "*") and, when given, by backend id; without a row the backend is
        uncertified (backend_certified unmet: refused officially, waived in dev mode); an explicit id wins."""
        f = Path(self.tmp.name) / "certifications.json"
        os.environ["EO_BACKEND_CERTIFICATIONS"] = str(f)
        try:
            f.write_text(json.dumps([{"backend": "harbor", "id": "cert-h", "report": "r0"},
                                     {"backend": "compose", "backend_id": "compose-elsewhere", "id": "cert-x",
                                      "report": "r1"},
                                     {"backend": "compose", "id": "cert-c", "report": "r2"},
                                     {"backend": "*", "id": "no-report"}]))
            self.assertEqual(base.declared_certification("compose", "compose-here"), "cert-c")
            self.assertEqual(base.declared_certification("compose", "compose-elsewhere"), "cert-x")
            self.assertIsNone(base.declared_certification("apptainer", "apptainer-x-local"))   # no row, no report
            b = self.be()
            self.assertEqual(b.certification, "cert-c")
            row = [r for r in self.check(b, "official")["checks"] if r["name"] == "backend_certified"][0]
            self.assertTrue(row["ok"])
            self.assertEqual(compose.ComposeBackend(log=lambda *a: None, certification="given").certification,
                             "given")
            f.write_text("[]")
            row = [r for r in self.check(self.be(), "official")["checks"] if r["name"] == "backend_certified"][0]
            self.assertFalse(row["ok"])
        finally:
            os.environ.pop("EO_BACKEND_CERTIFICATIONS", None)

    def test_termination_bounds_is_timing_never_waived(self):
        """#280 (spec1021/deadline) adds the row termination_bounds: category timing, never waived. An official Run
        without the Task's worst-case bound is refused; a dev Run only warns (#280 writes the row ok with a warning
        in its offer), so no waiver is ever needed."""
        self.assertEqual(base.category_of("termination_bounds"), "timing")
        self.assertNotIn(base.category_of("termination_bounds"), base.WAIVABLE_CATEGORIES)
        for mode in ("official", "dev"):
            rows = [{"name": "termination_bounds", "need": "finite", "offer": "no wall_bound_s", "ok": False}]
            self.assertEqual(base.verdict_of(rows, mode), "refuse")
            self.assertIsNone(rows[0].get("waived"))
            self.assertEqual(rows[0]["category"], "timing")
        rows = [{"name": "termination_bounds", "need": "finite", "offer": "warning (dev): no wall_bound_s", "ok": True}]
        self.assertEqual(base.verdict_of(rows, "dev"), "accept")      # the dev warning
        self.assertIsNone(rows[0].get("waived"))

    def test_a_backend_cannot_waive_more(self):
        rows = [{"name": "isolation", "need": "x", "offer": "y", "ok": False, "waived": True},
                {"name": "seat_cpuset", "need": "x", "offer": "y", "ok": False}]
        self.assertEqual(base.verdict_of(rows, "dev"), "refuse")
        self.assertIsNone(rows[0].get("waived"))
        self.assertTrue(rows[1].get("waived"))                    # the resource shape (Harbor's CPU quota only)
        rows = [{"name": "whole_cores", "need": 4, "offer": "no room", "ok": False}]   # live capacity: never waived
        self.assertEqual(base.verdict_of(rows, "dev"), "refuse")


class HarborSeats(unittest.TestCase):
    def test_the_reference_player_runs_as_our_seat_adapter(self):
        """Rule 3 on Harbor: the built-in reference player runs through OracleSeat (run_seat), so its exit is an
        event and its seat lives until match end + grace; test modes reach the adapter as seat kwargs."""
        tv = tt_view()
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        with tempfile.TemporaryDirectory() as d:
            plan = base.Plan(run_id="ADHOC-x/run-1", run_dir=Path(d), task=tv, fixture={}, entries=ents,
                             options={"seat_kwargs": {tv.seats[0]: {"detach": "1"}}})
            h = harbor.HarborBackend(log=lambda *a: None).provision(plan)
        argv = " ".join(h.cmd) + " "
        for s in tv.seats:
            self.assertIn(f"--seat {s}={harbor.ORACLE_SEAT} ", argv)
            self.assertIn(f"--seat-kwarg {s}:solution_dir=", argv)
            self.assertNotIn(f"--seat {s}=oracle ", argv)
        self.assertIn(f"--seat-kwarg {tv.seats[0]}:detach=1 ", argv)


class LockCheck(unittest.TestCase):
    """At the start the images must be the locked ones (a stub lock checks nothing)."""

    def handle(self, lock, images):
        import types  # noqa: PLC0415
        tv = tt_view()
        tv.lock = lock
        plan = types.SimpleNamespace(task=tv)
        return types.SimpleNamespace(plan=plan, images=images)

    def test_locked_digests(self):
        be = compose.ComposeBackend(log=lambda *a: None)
        lock = {"artifacts": {"official_runtime": {"ref": "x", "digest": "sha256:" + "a" * 64},
                              "seat_runtime": {"ref": "y", "digest": "sha256:" + "b" * 64}}}
        good = {"sim": {"id": "sha256:" + "1" * 64, "repo_digests": ["x@sha256:" + "a" * 64]},
                "seat_a": {"id": "sha256:" + "b" * 64}, "seat_b": {"id": "sha256:" + "b" * 64}}
        be._check_lock(self.handle(lock, good).plan, self.handle(lock, good))
        bad = dict(good, seat_b={"id": "sha256:" + "c" * 64})
        with self.assertRaises(base.BackendError):
            be._check_lock(self.handle(lock, bad).plan, self.handle(lock, bad))
        stub = {"stub": True, "artifacts": lock["artifacts"]}
        be._check_lock(self.handle(stub, bad).plan, self.handle(stub, bad))          # nothing to check


class Probe(unittest.TestCase):
    def test_verdict(self):
        good = '{"resolve_others": {"seat_b": false}, "world": true, "internet": false}'
        bad = '{"resolve_others": {"seat_b": true}, "world": true, "internet": false}'
        r = base.isolation_probe(lambda seat, argv: good if seat == "A" else bad, {"A": "seat_a", "B": "seat_b"},
                                 ["sim", "seat_a", "seat_b"])
        self.assertTrue(r["A"]["ok"])
        self.assertFalse(r["B"]["ok"])


class LiveMetrics(unittest.TestCase):
    def test_integrity_block(self):
        """live_metrics() reads the Host's integrity block of final.json (core 0.4.0), numbers only."""
        final = {"integrity": {"world_lag_max_s": 0.7, "late_step_p99_s": 0.01, "render_miss_fraction": 0.02,
                               "plan_miss_fraction": None, "costs": {"step": 1}}}
        self.assertEqual(base.integrity_of(final), {"world_lag_max_s": 0.7, "late_step_p99_s": 0.01,
                                                    "render_miss_fraction": 0.02})
        self.assertEqual(base.integrity_of({"phase": "play"}), {})
        self.assertEqual(base.integrity_of(None), {})


class GatewayTailRead(unittest.TestCase):
    def test_live_model_access_from_the_growing_gateway_log(self):
        """The integrity monitor's model access reading: the seat's live gateway log read a chunk at a time (whole
        lines only), its lost time by the Judge's own arithmetic."""
        def call(seq, t0, ok=True, status=200):
            return json.dumps({"model_call": True, "seq": seq, "t0": t0, "t1": t0 + 2, "status": status,
                               "completed": ok, **({} if ok else {"stream_error": True})}) + "\n"
        log = {"A": call(1, 0.0)}
        tail = base.GatewayTail(["A"], lambda s, off: log[s].encode()[off:].decode())
        self.assertEqual(tail.access()["A"]["lost_s"], 0.0)
        log["A"] += "".join(call(2 + i, 10.0 + 10 * i, ok=False) for i in range(20)) + call(30, 210.0)[:-9]
        self.assertEqual(tail.access()["A"]["provider_s"], 192.0)       # the torn last line waits for its end
        log["A"] = log["A"][:-len(call(30, 210.0)[:-9])] + call(30, 210.0)
        acc = tail.access()["A"]
        self.assertEqual((acc["lost_s"], acc["provider_s"], acc["gateway_s"]), (200.0, 200.0, 0.0))
        self.assertEqual(len(tail.records["A"]), 22)


class NopSeat(unittest.TestCase):
    def test_the_built_in_nop_opens_its_session_and_never_plays(self):
        """ComposeBackend: the built-in nop opens its seat's session (it is at the start barrier, so being absent at
        the preparation deadline is its own no-show) and deploys nothing; before, it never opened one and every Run
        with it was void (platform/no_session)."""
        from types import SimpleNamespace  # noqa: PLC0415
        tv = tt_view()
        calls, events = [], []
        h = SimpleNamespace(plan=SimpleNamespace(task=tv, entries={s: entries.resolve("nop") for s in tv.seats}),
                            seat_svc=dict(tv.services), drivers={}, harness_done={}, owners={},
                            p=SimpleNamespace(exec=lambda svc, cmd, **kw: calls.append((svc, cmd, kw)),
                                              cp_in=lambda *a, **kw: calls.append(("cp_in",) + a)),
                            events=SimpleNamespace(add=lambda ev, **kw: events.append((ev, kw))))
        compose.ComposeBackend().start(h)
        for s in tv.seats:
            mine = [c for c in calls if c[0] == tv.services[s]]
            sess = [c for c in mine if "ro_client --session" in c[1]]
            self.assertEqual(len(sess), 1, mine)
            self.assertTrue(sess[0][2].get("detach"))            # it waits for t0 in the background
            self.assertNotIn("user", sess[0][2])                 # as the seat's own user
            self.assertFalse([c for c in mine if "solve.sh" in c[1]])
            self.assertTrue(h.harness_done[s])
        self.assertFalse([c for c in calls if c[0] == "cp_in"])  # no solution is deployed
        self.assertEqual(sorted(kw["seat"] for ev, kw in events if ev == "harness_start"), sorted(tv.seats))


class SessionChannel(unittest.TestCase):
    def test_harness_exit_reaches_a_040_host_only(self):
        """ComposeBackend tells a core >= 0.4.0 Host about a harness exit (session_events.jsonl + SIGUSR1); an older
        Host, which ends the match on SIGUSR1, is told nothing."""
        from types import SimpleNamespace  # noqa: PLC0415
        from framework.backends import compose  # noqa: PLC0415
        for core, want in (("0.4.0", 1), ("0.3.0", 0)):
            with tempfile.TemporaryDirectory() as d:
                sim = Path(d) / "environment" / "sim"
                sim.mkdir(parents=True)
                (sim / "taskspec.json").write_text(json.dumps({"core": core}))
                calls = []
                h = SimpleNamespace(plan=SimpleNamespace(task=SimpleNamespace(path=Path(d))),
                                    p=SimpleNamespace(exec=lambda svc, cmd, **kw: calls.append((svc, cmd))))
                compose.ComposeBackend._session_event(h, "A", 3)
                self.assertEqual(len(calls), want, core)
                if want:
                    self.assertIn('"seat": "A"', calls[0][1])
                    self.assertIn("/data/session_events.jsonl", calls[0][1])
                    self.assertIn("kill -USR1", calls[0][1])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        os.environ.setdefault("RCB_POOL_LEDGER", str(Path(d) / "ledger.json"))
        unittest.main(verbosity=1)
