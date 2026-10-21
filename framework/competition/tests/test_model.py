#!/usr/bin/env python3
"""The definition and its catalogs: Task releases from records and from a repository tree (the release registry
first, then the candidate record next to the Task, refusing a Task directory that moved on), Entries, the derived
fixture-id code, policies (defaults, overrides, unknown names and values), loading a definition file.

    python3 framework/competition/tests/test_model.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import canon, model, policies  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402


class Catalogs(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()

    def test_record_catalog(self):
        ts, lock, rel = self.tasks["field-demo-engineer"]
        t = self.cat.task({"key": "field-demo-engineer", "release": rel["release"]})
        self.assertEqual(t.status, "frozen")
        self.assertEqual(t.seats, list("ABCDEF"))
        self.assertEqual([s.id for s in t.platform_sides], ["S1", "S2"])
        self.assertEqual(t.platform_sides[1].level, "L2")
        self.assertEqual(t.pool_size, 20)
        self.assertEqual(t.equivalence_class, "field-demo-engineer/eq1")
        self.assertIsNone(self.cat.task({"key": "field-demo-engineer", "release": "sha256:" + "0" * 64}))
        with self.assertRaises(model.CatalogError):
            self.cat.task({"key": "duel-demo-engineer", "release": rel["release"]})
        e = self.cat.entry({"entry": "alpha@v1"})
        self.assertEqual((e.entrant, e.kind, e.digest), ("alpha", "agent", self.entries["alpha"]["entry_digest"]))

    def test_repo_catalog_registry_then_candidate(self):
        ts, lock, rel = self.tasks["duel-demo-engineer"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "tasks" / "duel-demo-engineer"
            d.mkdir(parents=True)
            (d / "taskspec.json").write_text(json.dumps(ts))
            (d / "manifest.lock.json").write_text(json.dumps(lock))
            cand = dict(rel, status="candidate", frozen_at=None)
            (d / "release.json").write_text(json.dumps(cand))
            cat = model.RepoCatalog(root)
            t = cat.task({"key": "duel-demo-engineer", "release": rel["release"]})
            self.assertEqual(t.status, "candidate")                     # only the generator's candidate record
            reg = root / "releases" / "duel-demo-engineer"
            reg.mkdir(parents=True)
            (reg / (rel["release"].split(":")[1] + ".json")).write_text(json.dumps(rel))
            t = cat.task({"key": "duel-demo-engineer", "release": rel["release"]})
            self.assertEqual(t.status, "frozen")                        # the registry's frozen record wins
            self.assertEqual(t.pool_size, 20)
            moved = dict(ts, title="changed since the freeze")
            (d / "taskspec.json").write_text(json.dumps(moved))
            self.assertIsNone(cat.task({"key": "duel-demo-engineer", "release": rel["release"]}))
            self.assertIsNone(cat.task({"key": "no-such-task", "release": rel["release"]}))

    def test_chain(self):
        empty = model.RecordCatalog(H.records.RecordSet([]))
        chain = model.ChainCatalog(empty, self.cat)
        self.assertIsNotNone(chain.entry({"entry": "beta@v1"}))
        self.assertIsNone(empty.entry({"entry": "beta@v1"}))


class Definition(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()

    def test_derived_code_and_properties(self):
        self.assertEqual(model.derived_code("tt-duel-eng-rr-s1"), "TDERS")
        self.assertEqual(model.derived_code("x"), "XX")
        c = H.comp(self.comps["demo-duel-rr"], code=None)
        self.assertEqual(c.code, "DDR")
        p = H.comp(self.comps["demo-duel-rrp"], schedule__concurrency=4)
        self.assertEqual(p.concurrency, 4)
        p = H.comp(p.rec, schedule__params__policy={"persistent_concurrency": "one"})
        self.assertEqual(p.concurrency, 1)
        self.assertEqual(p.persistent["disk"]["cap"], "20GiB")
        self.assertEqual(c.digest, canon.digest(c.rec))

    def test_policies(self):
        pol, probs = policies.resolve(self.comps["demo-duel-rr"])
        self.assertEqual(pol, policies.DEFAULTS)
        self.assertEqual(probs, [])
        rec = H.comp(self.comps["demo-solo-open"], admission__new_version="replace").rec
        self.assertEqual(policies.resolve(rec)[0].open_board_new_version, "replace")
        rec = H.comp(self.comps["demo-duel-rr"], schedule__params__policy={"made_up": 1,
                                                                         "persistent_of": "sideways"}).rec
        pol, probs = policies.resolve(rec)
        self.assertEqual(len(probs), 2)
        self.assertEqual(pol.persistent_of, "shrink")                     # a bad value falls back to the default
        p = policies.DEFAULTS                    # decided 10-21 (fwspec decision 13): one Entry may fill one side,
        self.assertEqual(p.same_entry_multi_seat, "one_side")
        self.assertIsNone(p.seat_sharing_problem(True, "x", ["A"]))
        self.assertIsNone(p.seat_sharing_problem(True, "x", ["A", "A"]))     # every seat of side A: one entrant
        self.assertIsNotNone(p.seat_sharing_problem(True, "x", ["A", "B"]))  # never both sides of an official one
        self.assertIsNotNone(p.seat_sharing_problem(False, "x", ["A", "B"]))
        self.assertIsNotNone(p.mixed_side_problem(True, "A", ["x", "y"]))   # a side never mixes Entries
        self.assertIsNone(p.mixed_side_problem(True, "A", ["x", "x"]))
        allow = policies.Policies(same_entry_multi_seat="allow")            # self-play, mixed: unofficial only
        self.assertIsNone(allow.seat_sharing_problem(False, "x", ["A", "B"]))
        self.assertIsNone(allow.mixed_side_problem(False, "A", ["x", "y"]))
        self.assertIsNotNone(allow.seat_sharing_problem(True, "x", ["A", "B"]))
        self.assertIsNotNone(allow.mixed_side_problem(True, "A", ["x", "y"]))
        for old in ("forbid_official", "forbid", "allow_within_side"):     # the undecided options are gone
            rec = H.comp(self.comps["demo-duel-rr"], schedule__params__policy={"same_entry_multi_seat": old}).rec
            self.assertTrue(any("decided 10-21" in x for x in policies.resolve(rec)[1]), old)
        rec = H.comp(self.comps["demo-duel-rr"], official=True,
                     schedule__params__policy={"same_entry_multi_seat": "allow"}).rec
        self.assertTrue(any("unofficial competitions only" in x for x in policies.resolve(rec)[1]))

    def test_budget_cap(self):
        from framework.competition import validate  # noqa: PLC0415
        c = H.comp(self.comps["demo-duel-rr"], entry_policy={"budget_cap_usd": 60})
        tasks = {r["key"]: self.cat.task(r) for r in c.task_refs}
        ents = {e["entrant"]: self.cat.entry(e["entry"]) for e in c.entrants}
        rep = validate.check(c, tasks, ents, schema=False)
        self.assertTrue(any("budget" in e for e in rep.errors), rep.errors)   # stand-ins declare no cap
        for info in ents.values():
            info.record = dict(info.record, budget={"enforcement": "record_only", "max_usd": 60,
                                                    "max_output_tokens": None})
        self.assertTrue(validate.check(c, tasks, ents, schema=False).ok)

    def test_disk_soft_cap(self):
        """Decided 10-21: the persistent disk rule `disk` (replaces snapshot_quota / over_quota) is a soft cap the same
        for every entrant, {cap, mode soft, warn_at, over_cap not_carried, usage_in_status}; the cap is the Task's
        (seat_resources.disk, the Runner applies it): another cap is warned; the old keys and other values are errors."""
        from framework.competition import validate  # noqa: PLC0415
        name = next(k for k, c in self.comps.items() if (c.get("continuity") or {}).get("mode") == "persistent")
        c = H.comp(self.comps[name])
        tasks = {r["key"]: self.cat.task(r) for r in c.task_refs}
        ents = {e["entrant"]: self.cat.entry(e["entry"]) for e in c.entrants}
        disks = {(info.taskspec or {}).get("seat_resources", {}).get("disk") for info in tasks.values()}
        self.assertEqual(disks, {c.persistent["disk"]["cap"]})
        rep = validate.check(c, tasks, ents, schema=False)
        self.assertFalse([m for m in rep.errors + rep.warnings if "disk" in m], rep.errors + rep.warnings)
        disk = dict(c.persistent["disk"])
        other = H.comp(self.comps[name], continuity__persistent__disk={**disk, "cap": "30GiB"})
        self.assertTrue([w for w in validate.check(other, tasks, ents, schema=False).warnings if "disk.cap" in w])
        for k, bad in (("mode", "hard"), ("over_cap", "truncate"), ("usage_in_status", False), ("warn_at", 1.5)):
            x = H.comp(self.comps[name], continuity__persistent__disk={**disk, k: bad})
            self.assertTrue([e for e in validate.check(x, tasks, ents, schema=False).errors if f"disk.{k}" in e], k)
        old = H.comp(self.comps[name], continuity__persistent__snapshot_quota="20GiB")
        self.assertTrue([e for e in validate.check(old, tasks, ents, schema=False).errors
                         if "snapshot_quota is replaced" in e])

    def test_one_seat_per_side(self):
        """Decided 10-21: the persistent rule is one_seat_per_side (renamed from one_seat_per_line)."""
        from framework.competition import validate  # noqa: PLC0415
        name = next(k for k, c in self.comps.items() if (c.get("continuity") or {}).get("mode") == "persistent")
        c = H.comp(self.comps[name])
        tasks = {r["key"]: self.cat.task(r) for r in c.task_refs}
        ents = {e["entrant"]: self.cat.entry(e["entry"]) for e in c.entrants}
        self.assertIs(c.persistent["one_seat_per_side"], True)
        self.assertFalse([e for e in validate.check(c, tasks, ents, schema=False).errors if "one_seat_per" in e])
        rec = json.loads(json.dumps(self.comps[name]))
        p = rec["continuity"]["persistent"]
        p["one_seat_per_line"] = p.pop("one_seat_per_side")
        errs = validate.check(H.comp(rec), tasks, ents, schema=False).errors
        self.assertTrue([e for e in errs if "renamed one_seat_per_side" in e], errs)
        self.assertTrue([e for e in errs if "one_seat_per_side must be True" in e], errs)

    def test_load_competition(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "c.json"
            f.write_text(json.dumps([self.comps["demo-duel-rr"], self.entries["alpha"]]))
            comp, extra = model.load_competition(f)
            self.assertEqual(comp.id, "demo-duel-rr")
            self.assertEqual(extra[0]["entry_id"], "alpha@v1")
            f.write_text(json.dumps([self.comps["demo-duel-rr"], self.comps["demo-field-gp"]]))
            with self.assertRaises(model.CompetitionError):
                model.load_competition(f)
            with self.assertRaises(model.CompetitionError):
                model.Competition({"schema": "eo-season/1"})


if __name__ == "__main__":
    unittest.main(verbosity=1)
