#!/usr/bin/env python3
"""End to end, no model and no simulator: the dry run plays six demo competitions (fresh round robin with a void run
and its rerun, its long-preparation control, a persistent round robin with a void run and a no_result fixture, a
grand prix of six with two scripted cars the Task declares, an open board with a late entrant and a no_result
fixture, a climbing ladder) with stand-in reference players and a simulated Runner, then the spec's own checker reads
every record they produced (450 records, full 64-hex digests). Also the command line (plan, run, status, advance,
aggregate, admit, close, export, check) and reading the Runner's run directories.

    python3 framework/competition/tests/test_e2e.py      (the checker part needs PyYAML and jsonschema)
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import canon, cli, dryrun  # noqa: E402
from framework.competition.runner_port import DirRunner, report_from_dir  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402


def eo(*argv) -> tuple[int, str]:
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, buf.getvalue() + err.getvalue()


class DryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.res = dryrun.scenario(cls.tmp.name, check=H.have_schema_tools(), log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts(self):
        s = self.res["summary"]
        self.assertEqual(s["demo-duel-rr"]["counts"]["resolved"], 18)        # 3 x 3 x 2 fixtures
        self.assertEqual(s["demo-duel-rr"]["runs"], 19)                      # one void run, rerun once
        self.assertEqual(s["demo-duel-rrp"]["counts"], {"planned": 0, "ready": 0, "running": 0, "resolved": 11,
                                                         "no_result": 1})
        self.assertEqual(s["demo-duel-rrp"]["runs"], 15)                     # 10 + (void + rerun) + 3 void
        self.assertEqual(s["demo-field-gp"]["runs"], 4)
        self.assertEqual(s["demo-solo-open"]["counts"]["resolved"] + s["demo-solo-open"]["counts"]["no_result"], 12)
        self.assertGreater(s["demo-solo-ladder"]["counts"]["resolved"], 12)  # somebody climbed to L2

    @unittest.skipUnless(H.have_schema_tools(), "the spec checker needs PyYAML and jsonschema")
    def test_spec_checker_accepts_every_record(self):
        chk = self.res["check"]
        self.assertEqual(chk["errors"], [], "\n".join(chk["errors"][:20]))
        self.assertEqual(chk["warnings"], [])
        head = chk["output"].splitlines()[0]
        self.assertIn("eo-competition-ledger/1 6", head)
        self.assertIn("eo-fixture/1 81", head)          # the demo draws depend on its TaskSpec's digest (core 0.5.0:
        self.assertIn("eo-verdict/1 88", head)          # no action.reaction_delay_steps)

    def test_state_is_replayable_and_standings_written(self):
        st = Path(self.tmp.name) / "state" / "demo-duel-rr"
        led = canon.read_json(st / "ledger.json")
        self.assertEqual(led["schema"], "eo-competition-ledger/1")
        self.assertEqual(len(led["fixtures"]), 18)
        self.assertEqual(len(canon.read_json(st / "standings.json")["tables"]), 1)
        rc, out = eo("status", str(st), "--no-repo", "--json")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["counts"]["resolved"], 18)
        rc, out = eo("status", str(st), "--no-repo", "--public", "--json")
        self.assertTrue(all(e["code"] for e in json.loads(out)["entrants"]))   # closed + after_competition: revealed


class CommandLine(unittest.TestCase):
    def test_plan_run_admit_aggregate(self):
        tasks, entries, cat, comps = H.demo()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recs = [r for t in tasks.values() for r in t] + list(entries.values())
            (tmp / "records.json").write_text(json.dumps(recs))
            (tmp / "open.json").write_text(json.dumps(comps["demo-solo-open"]))
            rc, out = eo("check", str(tmp / "open.json"), "--records", str(tmp / "records.json"), "--no-repo")
            self.assertEqual(rc, 0, out)
            state = tmp / "state"
            rc, out = eo("plan", str(tmp / "open.json"), "--state", str(state), "--records",
                         str(tmp / "records.json"), "--no-repo", "--json")
            self.assertEqual(rc, 0, out)
            self.assertEqual(len(json.loads(out)["made"]), 8)
            rc, out = eo("run", str(state), "--runner", "dryrun", "--no-repo", "--fault", "DSO-F0002@1=platform:x")
            self.assertEqual(rc, 0, out)
            (tmp / "delta.json").write_text(json.dumps(entries["delta"]))
            rc, out = eo("admit", str(state), "--entry", str(tmp / "delta.json"), "--no-repo")
            self.assertEqual(rc, 0, out)
            self.assertIn("planned 4, made 4", out)
            rc, out = eo("run", str(state), "--runner", "dryrun", "--no-repo")
            self.assertEqual(rc, 0, out)
            rc, out = eo("aggregate", str(state), "--no-repo")
            self.assertEqual(rc, 0, out)
            self.assertIn("win_rate@1", out)
            rc, out = eo("status", str(state), "--no-repo")
            self.assertIn("DSO-F0002/run-1:void DSO-F0002/run-2:valid", out)
            rc, out = eo("close", str(state), "--no-repo")
            self.assertEqual(rc, 0, out)
            ex = tmp / "export"
            args = ["export", str(state), "--out", str(ex), "--runs", str(state / "runs-dryrun"), "--no-repo"]
            if H.have_schema_tools():
                args.append("--check")
            rc, out = eo(*args)
            self.assertEqual(rc, 0, out)
            # a definition that breaks a rule is refused before anything is written
            bad = dict(comps["demo-solo-open"], continuity={"mode": "persistent"})
            (tmp / "bad.json").write_text(json.dumps(bad))
            rc, out = eo("plan", str(tmp / "bad.json"), "--state", str(tmp / "bad"), "--records",
                         str(tmp / "records.json"), "--no-repo")
            self.assertEqual(rc, 2)
            self.assertFalse((tmp / "bad").exists())
            # a definition that was saved but never planned may still be replaced; a planned one may not
            from framework.competition import model as m  # noqa: PLC0415
            from framework.competition.driver import Driver  # noqa: PLC0415
            Driver.create(m.Competition(comps["demo-solo-open"]), tmp / "draft", cat)
            Driver.create(m.Competition(dict(comps["demo-solo-open"], title="renamed")), tmp / "draft", cat)
            with self.assertRaises(m.CompetitionError):
                Driver.create(m.Competition(dict(comps["demo-solo-open"], title="again")), state, cat)

    def test_control_and_persistent_run(self):
        tasks, entries, cat, comps = H.demo()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recs = [r for t in tasks.values() for r in t] + list(entries.values())
            (tmp / "records.json").write_text(json.dumps(recs))
            (tmp / "p.json").write_text(json.dumps(comps["demo-duel-rrp"]))
            rc, out = eo("plan", str(tmp / "p.json"), "--state", str(tmp / "p"), "--records",
                         str(tmp / "records.json"), "--no-repo")
            self.assertEqual(rc, 0, out)
            rel = tasks["duel-demo-engineer-prep14400"][2]["release"]
            rc, out = eo("control", str(tmp / "p"), "--role", "cumulative_prep", "--id", "demo-ctl",
                         "--task", f"duel-demo-engineer-prep14400@{rel}", "--records", str(tmp / "records.json"),
                         "--no-repo", "--json")
            self.assertEqual(rc, 0, out)
            res = json.loads(out)
            self.assertEqual(res["requirements"]["cumulative_prep"]["prepare_s"], 14400.0)
            self.assertEqual(res["definition"]["tasks"][0]["equivalence_class"], "duel-demo-engineer-prep14400/eq1")
            rc, out = eo("run", str(tmp / "p"), "--runner", "dryrun", "--no-repo", "--max", "3",
                         "--void-all", "DRRP-F02")
            self.assertEqual(rc, 0, out)
            rc, out = eo("status", str(tmp / "p"), "--no-repo", "--json")
            s = json.loads(out)
            self.assertEqual(s["counts"]["resolved"] + s["counts"]["no_result"], 3)
            self.assertEqual({ln["line"] for ln in s["lines"]}, {"L-alpha", "L-beta", "L-gamma"})


class Rolling(unittest.TestCase):
    def test_a_slow_fixture_does_not_hold_the_other_slots(self):
        import threading  # noqa: PLC0415
        tasks, entries, cat, comps = H.demo()
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, H.comp(comps["demo-duel-rr"], schedule__concurrency=2), cat)
            d.plan()
            sim = dryrun.SimulatedRunner(Path(tmp) / "runs", d.catalog)
            gate, order = threading.Event(), []

            class Slow:
                def run(self, fx):
                    if fx["fixture_id"] == "DRR-F01":
                        gate.wait(20)
                    elif len(order) >= 4:
                        gate.set()
                    order.append(fx["fixture_id"])
                    return sim.run(fx)

                def collect(self, fid):
                    return sim.collect(fid)
            out = d.run(Slow())
            self.assertTrue(gate.is_set())                  # the other slot kept going while F01 was in flight
            self.assertGreaterEqual(order.index("DRR-F01"), 4)
            self.assertEqual(out["counts"]["resolved"], 18)


class RunDirectories(unittest.TestCase):
    """The Runner's layout <runs>/<fixture>/run-<n>/{run,verdict}.json read back as a report (advance --runs)."""

    def test_report_from_dir(self):
        tasks, entries, cat, comps = H.demo()
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, H.comp(comps["demo-duel-rr"]), cat)
            d.plan()
            fx = d.fixture("DRR-F01")
            task = d.tasks["duel-demo-engineer"]
            runs = Path(tmp) / "runs"
            canon.write_json(runs / "DRR-F01" / "run-1" / "run.json",           # refused: executed nothing
                             {"run_id": "DRR-F01/run-1", "attempt": 1, "state": "refused", "carry": {},
                              "outcome": {"valid": False, "rerun": "none"}})
            for n, valid in ((2, False), (3, True)):
                v = H.verdict(fx, task, n, winner="B", valid=valid)
                run = {"run_id": f"DRR-F01/run-{n}", "attempt": n, "state": "judged",
                       "carry": {"A": {"in": "none", "out_candidate": None}, "B": {"in": "none", "out_candidate": None}},
                       "outcome": {"valid": valid, "rerun": "none" if valid else "scheduled",
                                   "next_run": None if valid else "DRR-F01/run-3"}}
                canon.write_json(runs / "DRR-F01" / f"run-{n}" / "run.json", run)
                canon.write_json(runs / "DRR-F01" / f"run-{n}" / "verdict.json", v)
            rep = report_from_dir(runs, "DRR-F01")
            self.assertEqual([a.run_id for a in rep.attempts], ["DRR-F01/run-1", "DRR-F01/run-2", "DRR-F01/run-3"])
            self.assertEqual([a.executed for a in rep.attempts], [False, True, True])
            self.assertEqual(rep.status, "resolved")
            out = d.advance(DirRunner(runs))
            self.assertEqual(out["recorded"][0]["status"], "resolved")
            self.assertEqual(d.state.rows["DRR-F01"].final_run, "DRR-F01/run-3")
            self.assertEqual(d.state.rows["DRR-F01"].run_ids, ["DRR-F01/run-1", "DRR-F01/run-2", "DRR-F01/run-3"])
            self.assertEqual(d.advance(DirRunner(runs))["recorded"], [])     # idempotent: nothing new to record
            self.assertEqual(d.state.rows["DRR-F01"].result["winner"], "beta")


    def test_a_run_under_way_is_not_recorded_yet(self):
        """`eo comp advance --runs DIR` while another process still plays the fixture: the unfinished attempt (and any
        later one) waits; once finished it is recorded with its verdict (EVALPREP 11-03: recorded half-way, it was
        skipped for good)."""
        tasks, entries, cat, comps = H.demo()
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, H.comp(comps["demo-duel-rr"]), cat)
            d.plan()
            fx = d.fixture("DRR-F01")
            task = d.tasks["duel-demo-engineer"]
            runs = Path(tmp) / "runs"
            run = {"run_id": "DRR-F01/run-1", "attempt": 1, "state": "provisioning",
                   "carry": {"A": {"in": "none", "out_candidate": None}, "B": {"in": "none", "out_candidate": None}},
                   "outcome": {"valid": None, "rerun": "none"}}
            canon.write_json(runs / "DRR-F01" / "run-1" / "run.json", run)
            self.assertIsNone(report_from_dir(runs, "DRR-F01"))
            self.assertEqual(d.advance(DirRunner(runs))["recorded"], [])
            self.assertEqual(d.state.rows["DRR-F01"].run_ids, [])
            canon.write_json(runs / "DRR-F01" / "run-1" / "run.json",
                             {**run, "state": "judged", "outcome": {"valid": True, "rerun": "none"}})
            canon.write_json(runs / "DRR-F01" / "run-1" / "verdict.json", H.verdict(fx, task, 1, winner="A", valid=True))
            out = d.advance(DirRunner(runs))
            self.assertEqual(out["recorded"][0]["status"], "resolved")
            self.assertEqual(d.state.rows["DRR-F01"].final_run, "DRR-F01/run-1")
            # a fixture whose record the ledger refuses is reported as blocked; the other fixtures are still recorded
            fx2, bad = d.fixture("DRR-F02"), {**run, "run_id": "DRR-F02/run-1", "state": "judged",
                                               "outcome": {"valid": True, "rerun": "none"}}
            canon.write_json(runs / "DRR-F02" / "run-1" / "run.json", bad)
            canon.write_json(runs / "DRR-F02" / "run-1" / "verdict.json", {**H.verdict(fx2, task, 1, winner="A",
                                                                                        valid=True),
                                                                             "fixture_id": "DRR-F99"})
            canon.write_json(runs / "DRR-F03" / "run-1" / "run.json", {**bad, "run_id": "DRR-F03/run-1"})
            canon.write_json(runs / "DRR-F03" / "run-1" / "verdict.json",
                             H.verdict(d.fixture("DRR-F03"), task, 1, winner="B", valid=True))
            out = d.advance(DirRunner(runs))
            self.assertIn("DRR-F02", out["blocked"])
            self.assertEqual(d.state.rows["DRR-F03"].status, "resolved")

if __name__ == "__main__":
    unittest.main(verbosity=1)
