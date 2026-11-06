#!/usr/bin/env python3
"""The spec draft's own examples (fwspec/examples) as known answers:
  - the four example competitions validate;
  - round_robin@1 regenerates the 18 fixtures of config B byte for byte (all but the labels, which the example
    abbreviates; with its labels the canonical digests agree), grand_prix@1 the 3 races of config C and
    open_board@1 config A's fixture of a late entrant, digests included;
  - config C's own Verdicts (a void run, its rerun, a resignation) give config C's points table;
  - config B's round robin outcomes give its matrix and Bradley-Terry ratings;
  - replaying config B persistent's outcomes (a void run and its rerun) gives its fixtures' carry-in chain, its
    ledger lines commit for commit, and its standings.

    python3 framework/competition/tests/test_spec_examples.py      (needs PyYAML to read the examples)
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import canon, model, records, validate  # noqa: E402
from framework.competition.driver import Driver  # noqa: E402
from framework.competition.runner_port import Attempt, FixtureReport  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402

try:
    import yaml  # noqa: F401
    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def same_but(mine: dict, theirs: dict, *skip) -> tuple[dict, dict]:
    return canon.without(mine, "fixture_digest", *skip), canon.without(theirs, "fixture_digest", *skip)


def digest_with(mine: dict, theirs: dict, *fields) -> str:
    """My fixture's digest with some fields taken from theirs (to compare canonical bytes)."""
    m = dict(mine)
    for f in fields:
        m[f] = theirs[f]
    return canon.digest(canon.without(m, "fixture_digest"))


@unittest.skipUnless(HAVE_YAML, "reading the spec's YAML examples needs PyYAML")
class SpecExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rs = records.RecordSet.from_paths([H.SPEC_EXAMPLES])
        cls.cat = model.RecordCatalog(cls.rs)
        cls.fixtures = {f["fixture_id"]: f for f in cls.rs.by_schema["eo-fixture/1"]}
        cls.ledgers = {lg["competition_id"]: lg for lg in cls.rs.by_schema["eo-competition-ledger/1"]}
        cls.verdicts = {v["run_id"]: v for v in cls.rs.by_schema["eo-verdict/1"]}
        cls.runs = {r["run_id"]: r for r in cls.rs.by_schema["eo-run/1"]}

    def comp(self, cid, **changes):
        return H.comp(self.rs.competitions[cid], **changes)

    def cid(self, strategy: str) -> str:
        """The example competition that uses a strategy (ids are read from the examples, not written here)."""
        return next(c for c, r in self.rs.competitions.items() if r["schedule"]["strategy"] == strategy)

    def persistent_comp(self):
        cid = self.cid("round_robin_serial@1")
        lg = self.ledgers[cid]
        refs = ["hidden-pool/" + r["labels"]["seed"] for r in lg["fixtures"]]
        return self.comp(cid, schedule__params__seeds={"pool": "hidden", "cell": "duel", "refs": refs})

    def codes(self, cid):
        return {a["entrant"]: a["code"] for a in self.ledgers[cid]["aliases"]}

    def driver(self, tmp, comp, now):
        return Driver.create(comp, Path(tmp) / comp.id, self.cat, clock=Clock(now))

    def test_examples_validate(self):
        for cid in self.rs.competitions:
            comp = self.persistent_comp() if cid == self.cid("round_robin_serial@1") else self.comp(cid)
            tasks = {r["key"]: self.cat.task(r) for r in comp.task_refs}
            ents = {e["entrant"]: self.cat.entry(e["entry"]) for e in comp.entrants}
            rep = validate.check(comp, tasks, ents)
            self.assertTrue(rep.ok, f"{cid}: {rep.errors}")
        # the persistent example names a commit-reveal draw without its outcome: the plan needs the drawn seeds
        comp = self.comp(self.cid("round_robin_serial@1"))
        tasks = {r["key"]: self.cat.task(r) for r in comp.task_refs}
        rep = validate.check(comp, tasks, {e["entrant"]: self.cat.entry(e["entry"]) for e in comp.entrants})
        self.assertTrue(any("draw" in e for e in rep.errors))

    def test_round_robin_fixtures_are_the_examples(self):
        cid = self.cid("round_robin@1")
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.comp(cid), "2026-10-27T08:00:00Z")
            out = d.plan(codes=self.codes(cid))
            self.assertEqual(len(out["made"]), 18)
            for fid in out["made"]:
                mine, theirs = d.fixture(fid), self.fixtures[fid]
                a, b = same_but(mine, theirs, "labels")
                self.assertEqual(a, b, fid)
                self.assertTrue(digest_with(mine, theirs, "labels").startswith(theirs["fixture_digest"]), fid)

    def test_grand_prix_fixtures_are_the_examples(self):
        cid = self.cid("grand_prix@1")
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.comp(cid), "2026-10-27T08:00:00Z")
            out = d.plan(codes=self.codes(cid))
            self.assertEqual(out["made"], [f"{d.comp.code}-F0{i}" for i in (1, 2, 3)])
            for fid in out["made"]:
                mine, theirs = d.fixture(fid), self.fixtures[fid]
                self.assertEqual(mine, dict(theirs, fixture_digest=mine["fixture_digest"]), fid)
                self.assertTrue(mine["fixture_digest"].startswith(theirs["fixture_digest"]), fid)

    def test_open_board_late_entrant_fixture_is_the_example(self):
        cid = self.cid("open_board@1")
        codes = self.codes(cid)
        late = self.ledgers[cid]["entrants"][0]                     # the entrant who joined after the start
        name, ref = late["entrant"], late["entry"]
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock("2026-10-27T00:00:00Z")
            d = Driver.create(self.comp(cid), Path(tmp) / cid, self.cat, clock=clock)
            d.plan(codes=codes)
            self.assertEqual(sorted(d.state.rows)[:2], ["BGL1-F0001", "BGL1-F0002"])
            clock.now = "2026-11-02T00:00:05Z"
            d.ledger.append("alias", entrant=name, code=codes[name])   # the example's draw
            out = d.admit(name, ref, at=late["joined"])
            self.assertEqual(out["made"], [f"BGL1-F010{i}" for i in range(1, 6)])
            mine, theirs = d.fixture("BGL1-F0103"), self.fixtures["BGL1-F0103"]
            self.assertEqual(mine, dict(theirs, fixture_digest=mine["fixture_digest"]))
            self.assertTrue(mine["fixture_digest"].startswith(theirs["fixture_digest"]))
            # a second version of an entrant on the same seed set is refused (decision 12)
            with self.assertRaises(model.CompetitionError):
                d.admit(name, {"entry": f"{name}@v2", "entry_digest": "sha256:" + "0" * 64})

    def test_grand_prix_points_from_the_examples_verdicts(self):
        cid = self.cid("grand_prix@1")
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.comp(cid), "2026-10-27T08:00:00Z")
            d.plan(codes=self.codes(cid))
            gp = [f"{d.comp.code}-F0{i}" for i in (1, 2, 3)]
            for fid in gp:
                atts = []
                for rid in sorted(r for r in self.runs if r.startswith(fid + "/")):
                    run, v = self.runs[rid], self.verdicts[rid]
                    atts.append(Attempt(rid, run["attempt"], run["state"], v["valid"], run["outcome"]["rerun"],
                                        run["outcome"].get("next_run"), v, run["carry"]))
                d.record(FixtureReport(fid, atts))
            self.assertEqual(d.state.rows[gp[1]].run_ids, [f"{gp[1]}/run-1", f"{gp[1]}/run-2"])
            st = d.aggregate(write=False)["standings"]
            want = [(r["entrant"], r["rank"], r["played"], r["won"], r["points"])
                    for r in self.ledgers[cid]["standings"]["rows"]]
            got = [(r["entrant"], r["rank"], r["played"], r["won"], r["points"]) for r in st["rows"]]
            self.assertEqual(got, want)
            rec = d.ledger_record()
            self.assertEqual(records.validator().errors(rec) if records.validator().available else [], [])

    def test_round_robin_matrix_and_ratings_from_the_examples_outcomes(self):
        cid = self.cid("round_robin@1")
        lg = self.ledgers[cid]
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.comp(cid), "2026-10-27T08:00:00Z")
            d.plan(codes=self.codes(cid))
            task = d.tasks[d.comp.task_refs[0]["key"]]
            for row in lg["fixtures"]:
                fx = d.fixture(row["fixture_id"])
                m = re.match(r"^([AB]) (\d+):(\d+)", row["summary"].split(";")[0])
                atts = []
                for n, rid in enumerate(row["runs"], 1):
                    if rid in self.verdicts:
                        v = self.verdicts[rid]
                        atts.append(Attempt(rid, n, "judged", v["valid"], self.runs[rid]["outcome"]["rerun"],
                                            None, v, self.runs[rid]["carry"]))
                    else:
                        atts.append(H.attempt(fx, task, n, winner=m.group(1)))
                d.record(FixtureReport(row["fixture_id"], atts))
            st = d.aggregate(write=False)["standings"]
            self.assertEqual(st["matrix"], lg["standings"]["matrix"])
            self.assertEqual([(r["entrant"], r["rank"], r["played"], r["won"], r["rating"]) for r in st["rows"]],
                             [(r["entrant"], r["rank"], r["played"], r["won"], r["rating"])
                              for r in lg["standings"]["rows"]])
            f11 = f"{d.comp.code}-F11"                                   # the example's void run and its rerun
            self.assertEqual(d.state.rows[f11].run_ids, [f"{f11}/run-1", f"{f11}/run-2"])

    def test_persistent_replay_gives_the_examples_lines(self):
        cid = self.cid("round_robin_serial@1")
        lg = self.ledgers[cid]
        commits = {(c["run_id"], ln["entrant"]): c for ln in lg["lines"] for c in ln["commits"]}
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.persistent_comp(), "2026-10-28T07:55:00Z")
            d.plan(codes=self.codes(cid))
            task = d.tasks[d.comp.task_refs[0]["key"]]
            for row in lg["fixtures"]:
                fid = row["fixture_id"]
                fx = d.fixture(fid)
                self.assertIsNotNone(fx, f"{fid} was not made")
                spec = self.fixtures.get(fid)
                if spec is not None:            # F01, F02, F05 are written out in the example
                    a, b = same_but(fx, spec, "created")
                    self.assertEqual(a, b, fid)
                    self.assertEqual(fx["created"]["by"], spec["created"]["by"])
                    self.assertTrue(digest_with(fx, spec, "created").startswith(spec["fixture_digest"]), fid)
                winner = re.match(r"^([AB]) ", row["summary"]).group(1)
                atts = []
                for n, rid in enumerate(row["runs"], 1):
                    out = {seat: commits[(rid, ref["entry"].split("@")[0])]["carry_out"]
                           for seat, ref in fx["seats"].items()}
                    valid = all(commits[(rid, ref["entry"].split("@")[0])]["committed"]
                                for ref in fx["seats"].values())
                    atts.append(H.attempt(fx, task, n, valid=valid, winner=winner, out=out,
                                          rerun="none" if valid else "scheduled"))
                d.record(FixtureReport(fid, atts))
                d.advance()
            mine = {ln["line"]: ln for ln in d.state.to_record()["lines"]}
            self.assertEqual(mine, {ln["line"]: ln for ln in lg["lines"]})
            st = d.aggregate(write=False)["standings"]
            self.assertEqual(st["matrix"], lg["standings"]["matrix"])
            self.assertEqual([(r["entrant"], r["rank"], r["played"], r["won"], r["rating"]) for r in st["rows"]],
                             [(r["entrant"], r["rank"], r["played"], r["won"], r["rating"])
                              for r in lg["standings"]["rows"]])


if __name__ == "__main__":
    unittest.main(verbosity=1)
