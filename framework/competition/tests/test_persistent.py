#!/usr/bin/env python3
"""Persistent lines: a fixture is made only after the previous fixture of each of its lines has its result; its
carry_in is the line's last committed snapshot; a void Run's candidate is recorded uncommitted and the rerun starts
from the same carry-in; a no_result fixture takes no position and retires its seed; no line is ever in flight twice;
seeds never repeat in a line; the Runner refuses a snapshot no valid Run made advanceable; the persistent Task
release rule; controls (cumulative preparation) and their checks.

    python3 framework/competition/tests/test_persistent.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import dryrun, model, persistent, validate  # noqa: E402
from framework.competition.persistent import CarryError  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402

S = "sha256:"


class Advance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tasks, self.entries, self.cat, self.comps = H.demo()
        self.d = H.driver(self.tmp.name, H.comp(self.comps["demo-duel-rrp"]), self.cat)
        self.d.plan()
        self.task = self.d.tasks["duel-demo-engineer-persistent"]

    def tearDown(self):
        self.tmp.cleanup()

    def made(self):
        return [r.fixture_id for r in self.d.state.ordered_rows() if r.status != "planned"]

    def test_only_fixtures_with_known_carry_in_are_made(self):
        self.assertEqual(self.made(), ["DRRP-F01"])                 # three entrants: every pair shares a line
        f1 = self.d.fixture("DRRP-F01")
        for seat, c in f1["carry_in"].items():
            self.assertEqual((c["position"], c["of"], c["snapshot"], c["from_run"]), (1, 8, "empty", None))
        a, b = f1["seats"]["A"]["entry"].split("@")[0], f1["seats"]["B"]["entry"].split("@")[0]
        self.assertEqual(f1["carry_in"]["A"]["line"], f"L-{a}")
        out = {"A": S + "a1" * 32, "B": S + "b1" * 32}
        self.d.record(H.report("DRRP-F01", H.attempt(f1, self.task, 1, winner="A", out=out)))
        self.d.advance()
        f2 = self.d.fixture("DRRP-F02")
        self.assertIsNotNone(f2)
        self.assertEqual(f2["depends_on"], ["DRRP-F01"])
        for seat, c in f2["carry_in"].items():
            e = f2["seats"][seat]["entry"].split("@")[0]
            if e == a:
                self.assertEqual((c["position"], c["snapshot"], c["from_run"]), (2, out["A"], "DRRP-F01/run-1"))
            elif e == b:
                self.assertEqual((c["position"], c["snapshot"], c["from_run"]), (2, out["B"], "DRRP-F01/run-1"))
            else:
                self.assertEqual((c["position"], c["snapshot"]), (1, "empty"))
        self.assertEqual(f2["created"]["by"], "round_robin_serial@1 (advance)")
        self.assertEqual(f1["created"]["by"], "round_robin_serial@1 (plan)")

    def test_void_run_does_not_advance_and_rerun_starts_from_the_same_carry_in(self):
        f1 = self.d.fixture("DRRP-F01")
        bad, good = {"A": S + "0d" * 32, "B": S + "0e" * 32}, {"A": S + "1a" * 32, "B": S + "1b" * 32}
        self.d.record(H.report("DRRP-F01", H.attempt(f1, self.task, 1, valid=False, rerun="scheduled", out=bad)))
        self.assertEqual(self.made(), ["DRRP-F01"])                 # nothing new while the rerun is pending
        self.assertEqual(self.d.state.rows["DRRP-F01"].status, "running")
        self.d.record(H.report("DRRP-F01", H.attempt(f1, self.task, 1, valid=False, rerun="scheduled", out=bad),
                               H.attempt(f1, self.task, 2, winner="B", out=good)))
        for ln in self.d.state.lines.values():
            self.assertEqual([(c.position, c.committed, c.carry_in) for c in ln.commits],
                             [(1, False, "empty"), (1, True, "empty")])
            self.assertIn(ln.snapshot, good.values())
            self.assertNotIn(ln.snapshot, bad.values())
        self.d.advance()
        f2 = self.d.fixture("DRRP-F02")
        snaps = {c["snapshot"] for c in f2["carry_in"].values()}
        self.assertTrue(snaps & set(good.values()))
        self.assertFalse(snaps & set(bad.values()))

    def test_over_the_soft_cap_is_taken_not_carried(self):
        """Decided 10-21: a valid Run's snapshot over the persistent disk's cap is taken (out_candidate, carried
        false) but not carried: that line continues from its last commit, the other line advances."""
        f1 = self.d.fixture("DRRP-F01")
        out = {"A": S + "a2" * 32, "B": S + "b2" * 32}
        att = H.attempt(f1, self.task, 1, winner="A", out=out)
        att.carry["A"].update(carried=False, disk_bytes=(20 << 30) + 1)
        att.carry["B"].update(carried=True, disk_bytes=3 << 20)
        line_of = {s: c["line"] for s, c in f1["carry_in"].items()}
        evs = persistent.commits_for(self.d.comp, self.d.state, self.d.state.rows["DRRP-F01"], f1, att)
        a = next(e for e in evs if e["line"] == line_of["A"])
        self.assertEqual((a["committed"], a["carry_out"]), (True, "empty"))
        self.assertIn("over the persistent disk's cap", a.get("note", ""))
        self.d.record(H.report("DRRP-F01", att))
        self.assertEqual(self.d.state.lines[line_of["A"]].snapshot, "empty")   # its last commit
        self.assertEqual(self.d.state.lines[line_of["B"]].snapshot, out["B"])

    def test_a_carry_out_not_collected_holds_the_line(self):
        """A valid Run whose carry-out of a seat was not collected (carry.<seat>.out_failed; the backend kept the
        remote run directory): nothing of it is recorded, the line's next fixture is not made (never from an older
        state or empty); advance() reports it blocked; once `eo collect` filled the carry-out in, it is recorded and
        the line goes on from that snapshot."""
        f1 = self.d.fixture("DRRP-F01")
        out = {"A": S + "a3" * 32, "B": S + "b3" * 32}
        att = H.attempt(f1, self.task, 1, winner="A", out=out)
        att.carry["A"].update(out_candidate=None, out_failed="SiteError: rsync: connection unexpectedly closed")
        with self.assertRaises(persistent.CarryIncomplete) as cm:
            self.d.record(H.report("DRRP-F01", att))
        self.assertIn("eo collect DRRP-F01/run-1", str(cm.exception))
        self.assertEqual(self.d.state.rows["DRRP-F01"].run_ids, [])          # nothing recorded
        self.assertEqual(self.d.state.lines, {})
        with self.assertRaises(persistent.CarryIncomplete):                  # never "continue from the last commit"
            persistent.commits_for(self.d.comp, self.d.state, self.d.state.rows["DRRP-F01"], f1, att)

        class Runner:
            def __init__(self, rep):
                self.rep = rep

            def collect(self, fid):
                return self.rep if fid == "DRRP-F01" else None
        got = self.d.advance(Runner(H.report("DRRP-F01", att)))
        self.assertIn("DRRP-F01", got["blocked"])
        self.assertEqual(self.made(), ["DRRP-F01"])                          # the next match waits
        att.carry["A"].pop("out_failed")                                     # eo collect took it
        att.carry["A"]["out_candidate"] = out["A"]
        got = self.d.advance(Runner(H.report("DRRP-F01", att)))
        self.assertNotIn("blocked", got)
        line_of = {s: c["line"] for s, c in f1["carry_in"].items()}
        self.assertEqual(self.d.state.lines[line_of["A"]].snapshot, out["A"])
        f2 = self.d.fixture("DRRP-F02")
        self.assertIsNotNone(f2)
        for c in f2["carry_in"].values():
            if c["line"] in line_of.values():
                self.assertEqual(c["snapshot"], out["A"] if c["line"] == line_of["A"] else out["B"])

    def test_carry_in_mismatch_is_refused(self):
        f1 = self.d.fixture("DRRP-F01")
        att = H.attempt(f1, self.task, 1, winner="A")
        att.carry["A"]["in"] = S + "77" * 32                        # the Run loaded something else
        with self.assertRaises(CarryError):
            self.d.record(H.report("DRRP-F01", att))

    def test_whole_competition_serial_lines_unique_seeds_and_no_result(self):
        runner = dryrun.SimulatedRunner(Path(self.tmp.name) / "runs", self.d.catalog,
                                        faults={"DRRP-F05": {1: ("undetermined", "x")}}, void_all={"DRRP-F09"})
        in_flight_per_line_ok = []
        orig = runner.run

        def watch(fx):
            busy = [r for r in self.d.state.rows.values() if r.status == "running"]
            lines = [ln for r in busy for ln in r.lines.values()]
            in_flight_per_line_ok.append(len(lines) == len(set(lines)))
            return orig(fx)
        runner.run = watch
        out = self.d.run(runner)
        self.assertEqual(out["failed"], {})
        self.assertTrue(all(in_flight_per_line_ok))
        st = self.d.state
        self.assertEqual(st.counts()["resolved"], 11)
        self.assertEqual(st.counts()["no_result"], 1)
        self.assertEqual(st.rows["DRRP-F09"].run_ids, ["DRRP-F09/run-1", "DRRP-F09/run-2", "DRRP-F09/run-3"])
        for ln in st.lines.values():
            seeds = [c.seed_ref for c in ln.commits if c.committed]
            self.assertEqual(len(seeds), len(set(seeds)), ln.line)
            pos = 0
            for c in ln.commits:                                    # position = 1 + committed rows before it
                self.assertEqual(c.position, pos + 1)
                pos += c.committed
        f9 = st.rows["DRRP-F09"]
        lines9 = sorted(f9.lines.values())
        self.assertEqual(sorted(st.retired), lines9)                 # the seed is spent for both lines
        for ln in lines9:                                            # later fixtures of those lines: of shrinks
            later = [r for r in st.ordered_rows() if ln in r.lines.values() and r.order > f9.order]
            fx = self.d.fixture(later[-1].fixture_id)
            seat = next(s for s, x in later[-1].lines.items() if x == ln)
            self.assertEqual(fx["carry_in"][seat]["of"], 7)
            self.assertEqual(fx["carry_in"][seat]["position"], 7)
        # the Runner checks the snapshots the Competition hands it
        self.assertEqual(len(runner.calls), 12)

    def test_runner_refuses_a_snapshot_no_valid_run_advanced(self):
        runner = dryrun.SimulatedRunner(Path(self.tmp.name) / "runs", self.d.catalog)
        f1 = self.d.fixture("DRRP-F01")
        forged = dict(f1, carry_in={s: dict(c, position=2, snapshot=S + "ab" * 32, from_run="DRRP-F00/run-1")
                                    for s, c in f1["carry_in"].items()})
        with self.assertRaises(RuntimeError):
            runner.run(forged)

    def test_no_admission_in_persistent(self):
        with self.assertRaises(model.CompetitionError):
            self.d.admit("delta", {"entry": self.entries["delta"]["entry_id"],
                                   "entry_digest": self.entries["delta"]["entry_digest"]})


class SoloSeries(unittest.TestCase):
    """PERSIST4 (Chi 11-03): the persistent solo series (open_board_serial@1): one line per entrant, one seat, no
    opponent; each run waits for its line's previous result and carries its snapshot; lines run side by side."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tasks, self.entries, self.cat, self.comps = H.demo()
        self.d = H.driver(self.tmp.name, H.comp(self.comps["demo-trial-series"]), self.cat)
        self.d.plan()
        self.task = self.d.tasks["trial-demo-engineer-persistent"]

    def tearDown(self):
        self.tmp.cleanup()

    def made(self):
        return sorted(r.fixture_id for r in self.d.state.ordered_rows() if r.status != "planned")

    def test_each_line_waits_for_its_previous_run(self):
        self.assertEqual(self.made(), ["DTS-F0001", "DTS-F0051", "DTS-F0101"])   # every line's first run
        f1 = self.d.fixture("DTS-F0001")
        self.assertEqual(list(f1["seats"]), ["A"])
        c = f1["carry_in"]["A"]
        self.assertEqual((c["position"], c["of"], c["snapshot"], c["from_run"]), (1, 3, "empty", None))
        out = {"A": S + "c1" * 32}
        self.d.record(H.report("DTS-F0001", H.attempt(f1, self.task, 1, winner="A", out=out)))
        self.d.advance()
        self.assertEqual(self.made(), ["DTS-F0001", "DTS-F0002", "DTS-F0051", "DTS-F0101"])
        f2 = self.d.fixture("DTS-F0002")
        self.assertEqual(f2["depends_on"], ["DTS-F0001"])
        c2 = f2["carry_in"]["A"]
        self.assertEqual((c2["line"], c2["position"], c2["snapshot"], c2["from_run"]),
                         (c["line"], 2, out["A"], "DTS-F0001/run-1"))
        self.assertNotEqual(f2["seed"], f1["seed"])
        self.assertEqual(f2["created"]["by"], "open_board_serial@1 (advance)")

    def test_whole_series(self):
        runner = dryrun.SimulatedRunner(Path(self.tmp.name) / "runs", self.d.catalog,
                                        faults={"DTS-F0052": {1: ("undetermined", "x")}})
        out = self.d.run(runner)
        self.assertEqual(out["failed"], {})
        st = self.d.state
        self.assertEqual(st.counts()["resolved"], 9)
        self.assertEqual(len(st.lines), 3)
        seeds_of = {}
        for ln in st.lines.values():
            committed = [c for c in ln.commits if c.committed]
            self.assertEqual([c.position for c in committed], [1, 2, 3])
            seeds = [c.seed_ref for c in committed]
            self.assertEqual(len(seeds), len(set(seeds)))
            seeds_of[ln.line] = seeds
        self.assertEqual(len({tuple(v) for v in seeds_of.values()}), 1)     # the same seeds, in the same order

    def test_open_board_is_not_a_persistent_format(self):
        rec = dict(self.comps["demo-trial-series"])
        rec["schedule"] = dict(rec["schedule"], strategy="open_board@1")
        rep = validate.check(H.comp(rec), {k: self.d.tasks[k] for k in self.d.tasks},
                             {e: self.cat.entry({"entry": self.entries[e]["entry_id"]}) for e in ("alpha",)})
        self.assertTrue(any("open_board_serial@1" in e for e in rep.errors), rep.errors)


class Rules(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()

    def check(self, comp):
        tasks = {r["key"]: self.cat.task(r) for r in comp.task_refs}
        ents = {e["entrant"]: self.cat.entry(e["entry"]) for e in comp.entrants}
        return validate.check(comp, tasks, ents, schema=False)

    def test_persistent_needs_a_persistent_release(self):
        c = H.comp(self.comps["demo-duel-rrp"], tasks=[H.dryrun._tref(self.tasks, "duel-demo-engineer")])
        rep = self.check(c)
        self.assertTrue(any("decision 6" in e for e in rep.errors), rep.errors)
        c2 = H.comp(c.rec, schedule__params__policy={"persistent_release": "any"})
        self.assertTrue(self.check(c2).ok, self.check(c2).errors)
        # and a fresh competition does not play the persistent release
        c3 = H.comp(self.comps["demo-duel-rr"], tasks=[H.dryrun._tref(self.tasks, "duel-demo-engineer-persistent")])
        self.assertTrue(any("decision 6" in e for e in self.check(c3).errors))

    def test_persistent_invariants_are_constants(self):
        c = H.comp(self.comps["demo-duel-rrp"], continuity__persistent__advance_on="any_verdict")
        self.assertTrue(any("advance_on" in e for e in self.check(c).errors))
        c = H.comp(self.comps["demo-duel-rrp"], continuity__persistent__seeds_unique_per_line=False)
        self.assertTrue(any("seeds_unique_per_line" in e for e in self.check(c).errors))

    def test_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, H.comp(self.comps["demo-duel-rrp"]), self.cat)
            d.plan()
            task = d.tasks["duel-demo-engineer-persistent"]
            req = persistent.control_requirements(d.comp, d.state, task)
            self.assertEqual(req["cumulative_prep"]["prepare_s"], 8 * 1800.0)   # 8 fixtures per line, planned
            self.assertEqual(req["same_prep"]["prepare_s"], 1800.0)
            ctl = {}
            for cid in ("demo-duel-rr", "demo-duel-rr-cumprep"):
                c = H.comp(self.comps[cid])
                ctl[cid] = (c, self.cat.task(c.task_refs[0]))
            self.assertEqual(persistent.check_controls(d.comp, d.state, task, ctl), [])
            wrong = dict(ctl)
            wrong["demo-duel-rr-cumprep"] = (ctl["demo-duel-rr-cumprep"][0], ctl["demo-duel-rr"][1])
            bad = persistent.check_controls(d.comp, d.state, task, wrong)
            self.assertTrue(any("prepare_s 1800" in b for b in bad), bad)
            ref = H.dryrun._ref(self.tasks, "duel-demo-engineer-prep14400")
            rec = persistent.control_definition(d.comp, d.state, task, role="cumulative_prep",
                                                competition_id="demo-duel-rr-cp2", task_ref=ref,
                                                control_task=self.cat.task(ref))
            c = model.Competition(rec)
            rep = self.check(c)
            self.assertTrue(rep.ok, rep.errors)
            self.assertEqual(c.mode, "fresh")
            self.assertEqual(len(c.params["seeds"]), 3)
            art = persistent.control_definition(d.comp, d.state, task, role="artifact_only",
                                                competition_id="demo-duel-rrp-work",
                                                task_ref=H.dryrun._ref(self.tasks, "duel-demo-engineer-persistent"),
                                                control_task=task)
            self.assertEqual(art["continuity"]["persistent"]["carry"], ["workspace"])
            self.assertTrue(self.check(model.Competition(art)).ok)


if __name__ == "__main__":
    unittest.main(verbosity=1)
