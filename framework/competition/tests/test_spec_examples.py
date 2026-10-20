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

    def persistent_comp(self):
        lg = self.ledgers["tt-duel-eng-rr-s1-persistent"]
        refs = ["hidden-pool/" + r["labels"]["seed"] for r in lg["fixtures"]]
        return self.comp("tt-duel-eng-rr-s1-persistent",
                         schedule__params__seeds={"pool": "hidden", "cell": "duel", "refs": refs})

    def codes(self, cid):
        return {a["entrant"]: a["code"] for a in self.ledgers[cid]["aliases"]}

    def driver(self, tmp, comp, now):
        return Driver.create(comp, Path(tmp) / comp.id, self.cat, clock=Clock(now))

    def test_examples_validate(self):
        for cid in self.rs.competitions:
            comp = self.persistent_comp() if cid.endswith("persistent") else self.comp(cid)
            tasks = {r["key"]: self.cat.task(r) for r in comp.task_refs}
            ents = {e["entrant"]: self.cat.entry(e["entry"]) for e in comp.entrants}
            rep = validate.check(comp, tasks, ents)
            self.assertTrue(rep.ok, f"{cid}: {rep.errors}")
        # the persistent example names a commit-reveal draw without its outcome: the plan needs the drawn seeds
        comp = self.comp("tt-duel-eng-rr-s1-persistent")
        tasks = {r["key"]: self.cat.task(r) for r in comp.task_refs}
        rep = validate.check(comp, tasks, {e["entrant"]: self.cat.entry(e["entry"]) for e in comp.entrants})
        self.assertTrue(any("draw" in e for e in rep.errors))

    def test_round_robin_fixtures_are_the_examples(self):
        cid = "tt-duel-eng-rr-s1"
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
        cid = "racing-gp6-s1"
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.comp(cid), "2026-10-27T08:00:00Z")
            out = d.plan(codes=self.codes(cid))
            self.assertEqual(out["made"], ["GP6-F01", "GP6-F02", "GP6-F03"])
            for fid in out["made"]:
                mine, theirs = d.fixture(fid), self.fixtures[fid]
                self.assertEqual(mine, dict(theirs, fixture_digest=mine["fixture_digest"]), fid)
                self.assertTrue(mine["fixture_digest"].startswith(theirs["fixture_digest"]), fid)

    def test_open_board_late_entrant_fixture_is_the_example(self):
        cid = "tt-fixed-l1-open"
        codes = self.codes(cid)
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock("2026-10-27T00:00:00Z")
            d = Driver.create(self.comp(cid), Path(tmp) / cid, self.cat, clock=clock)
            d.plan(codes=codes)
            self.assertEqual(sorted(d.state.rows)[:2], ["TTL1-F0001", "TTL1-F0002"])
            clock.now = "2026-11-02T00:00:05Z"
            ref = {"entry": "luna-minish@v1", "entry_digest": self.rs.entries["luna-minish@v1"]["entry_digest"]}
            d.ledger.append("alias", entrant="luna-minish", code=codes["luna-minish"])   # the example's draw
            out = d.admit("luna-minish", ref, at="2026-11-02T00:00:00Z")
            self.assertEqual(out["made"], [f"TTL1-F010{i}" for i in range(1, 6)])
            mine, theirs = d.fixture("TTL1-F0103"), self.fixtures["TTL1-F0103"]
            self.assertEqual(mine, dict(theirs, fixture_digest=mine["fixture_digest"]))
            self.assertTrue(mine["fixture_digest"].startswith(theirs["fixture_digest"]))
            # a second version of an entrant on the same seed set is refused (decision 12)
            with self.assertRaises(model.CompetitionError):
                d.admit("luna-minish", {"entry": "luna-minish@v2", "entry_digest": "sha256:" + "0" * 64})

    def test_grand_prix_points_from_the_examples_verdicts(self):
        cid = "racing-gp6-s1"
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.comp(cid), "2026-10-27T08:00:00Z")
            d.plan(codes=self.codes(cid))
            for fid in ("GP6-F01", "GP6-F02", "GP6-F03"):
                atts = []
                for rid in sorted(r for r in self.runs if r.startswith(fid + "/")):
                    run, v = self.runs[rid], self.verdicts[rid]
                    atts.append(Attempt(rid, run["attempt"], run["state"], v["valid"], run["outcome"]["rerun"],
                                        run["outcome"].get("next_run"), v, run["carry"]))
                d.record(FixtureReport(fid, atts))
            self.assertEqual(d.state.rows["GP6-F02"].run_ids, ["GP6-F02/run-1", "GP6-F02/run-2"])
            st = d.aggregate(write=False)["standings"]
            want = [(r["entrant"], r["rank"], r["played"], r["won"], r["points"])
                    for r in self.ledgers[cid]["standings"]["rows"]]
            got = [(r["entrant"], r["rank"], r["played"], r["won"], r["points"]) for r in st["rows"]]
            self.assertEqual(got, want)
            rec = d.ledger_record()
            self.assertEqual(records.validator().errors(rec) if records.validator().available else [], [])

    def test_round_robin_matrix_and_ratings_from_the_examples_outcomes(self):
        cid = "tt-duel-eng-rr-s1"
        lg = self.ledgers[cid]
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.comp(cid), "2026-10-27T08:00:00Z")
            d.plan(codes=self.codes(cid))
            task = d.tasks["tabletennis-duel-engineer-cpu"]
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
            self.assertEqual(d.state.rows["TTRR-F11"].run_ids, ["TTRR-F11/run-1", "TTRR-F11/run-2"])

    def test_persistent_replay_gives_the_examples_lines(self):
        cid = "tt-duel-eng-rr-s1-persistent"
        lg = self.ledgers[cid]
        commits = {(c["run_id"], ln["entrant"]): c for ln in lg["lines"] for c in ln["commits"]}
        with tempfile.TemporaryDirectory() as tmp:
            d = self.driver(tmp, self.persistent_comp(), "2026-10-28T07:55:00Z")
            d.plan(codes=self.codes(cid))
            task = d.tasks["tabletennis-duel-engineer-cpu-series"]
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
