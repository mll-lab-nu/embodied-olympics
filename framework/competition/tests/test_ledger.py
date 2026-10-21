#!/usr/bin/env python3
"""The ledger: append and replay, every row transition (planned -> ready -> running -> resolved | no_result) and the
refused ones, persistent commits (position, carry-in, a void run and its rerun sharing a position, no seed twice in a
line), codes drawn without replacement, concurrent appends, a tampered log, the eo-competition-ledger/1 record.

    python3 framework/competition/tests/test_ledger.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from framework.competition import records  # noqa: E402
from framework.competition.ledger import Ledger, LedgerError  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402

PLAN = {"task": "t", "seats": {"A": "alpha", "B": "beta"}, "seed": {"kind": "hidden", "ref": "hidden-pool/c/1"},
        "first": "A", "labels": {"pair": "alpha vs beta"}}


def opened(tmp) -> Ledger:
    lg = Ledger(tmp, clock=lambda: "2026-10-27T08:00:00Z")
    lg.append("open", competition_id="demo-x", competition_digest="sha256:" + "0" * 64, strategy="round_robin@1",
              mode="fresh", official=True, policies={})
    return lg


def run_ev(fid, n, valid, rerun="none"):
    return dict(fixture_id=fid, run_id=f"{fid}/run-{n}", attempt=n, state="judged", valid=valid, rerun=rerun,
                next_run=f"{fid}/run-{n + 1}" if rerun == "scheduled" else None, verdict_digest=None,
                termination="completed" if valid else "platform_fault", faults=[], carry={})


class Transitions(unittest.TestCase):
    def test_happy_path_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = opened(tmp)
            lg.append("alias", entrant="alpha", code="Opponent-7")
            lg.append("plan", fixture_id="X-F01", **PLAN)
            self.assertEqual(lg.state.rows["X-F01"].status, "planned")
            lg.append("fixture", fixture_id="X-F01", fixture_digest="sha256:" + "1" * 64)
            self.assertEqual(lg.state.rows["X-F01"].status, "ready")
            lg.append("start", fixture_id="X-F01")
            self.assertEqual(lg.state.rows["X-F01"].status, "running")
            lg.append("run", **run_ev("X-F01", 1, False, "scheduled"))
            lg.append("run", **run_ev("X-F01", 2, True))
            lg.append("resolve", fixture_id="X-F01", final_run="X-F01/run-2", result={"ranking": ["alpha"]},
                      summary="A 5:3 (alpha)")
            st = Ledger(tmp).state                                    # replay from the file
            r = st.rows["X-F01"]
            self.assertEqual((r.status, r.final_run, r.run_ids), ("resolved", "X-F01/run-2",
                                                                  ["X-F01/run-1", "X-F01/run-2"]))
            self.assertEqual(st.seq, 8)
            rec = st.to_record({"rule": "r@1", "as_of": "2026-10-27T08:00:00Z", "rows": []})
            self.assertEqual(rec["fixtures"][0]["runs"], ["X-F01/run-1", "X-F01/run-2"])
            self.assertEqual(rec["aliases"], [{"entrant": "alpha", "code": "Opponent-7",
                                               "assigned_at": "2026-10-27T08:00:00Z"}])

    def test_refused_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = opened(tmp)
            with self.assertRaises(LedgerError):
                lg.append("fixture", fixture_id="X-F01", fixture_digest="sha256:" + "1" * 64)   # not planned
            lg.append("plan", fixture_id="X-F01", **PLAN)
            with self.assertRaises(LedgerError):
                lg.append("plan", fixture_id="X-F01", **PLAN)                                  # twice
            with self.assertRaises(LedgerError):
                lg.append("start", fixture_id="X-F01")                                         # not made yet
            lg.append("plan", fixture_id="X-F02", depends_on=["X-F01"], **PLAN)
            with self.assertRaises(LedgerError):                                               # predecessor pending
                lg.append("fixture", fixture_id="X-F02", fixture_digest="sha256:" + "2" * 64)
            lg.append("fixture", fixture_id="X-F01", fixture_digest="sha256:" + "1" * 64)
            lg.append("run", **run_ev("X-F01", 1, False, "scheduled"))
            with self.assertRaises(LedgerError):                                               # last run is void
                lg.append("resolve", fixture_id="X-F01", final_run="X-F01/run-1", result=None, summary="")
            with self.assertRaises(LedgerError):                                               # a rerun is scheduled
                lg.append("no_result", fixture_id="X-F01", summary="", reason="")
            lg.append("run", **run_ev("X-F01", 2, True))
            with self.assertRaises(LedgerError):                                               # after a valid run
                lg.append("run", **run_ev("X-F01", 3, True))
            with self.assertRaises(LedgerError):                                               # not the last run
                lg.append("resolve", fixture_id="X-F01", final_run="X-F01/run-1", result=None, summary="")
            lg.append("resolve", fixture_id="X-F01", final_run="X-F01/run-2", result=None, summary="")
            with self.assertRaises(LedgerError):
                lg.append("no_result", fixture_id="X-F01", summary="", reason="")
            with self.assertRaises(LedgerError):
                lg.append("run", fixture_id="X-F01", run_id="Y-F01/run-1", attempt=1, state="judged", valid=True,
                          rerun="none")
            self.assertEqual(Ledger(tmp).state.seq, lg.state.seq)    # refused events left nothing behind

    def test_no_result_after_exhausted_reruns(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = opened(tmp)
            lg.append("plan", fixture_id="X-F01", **PLAN)
            lg.append("fixture", fixture_id="X-F01", fixture_digest="sha256:" + "1" * 64)
            lg.append("run", **run_ev("X-F01", 1, False, "scheduled"))
            lg.append("run", **run_ev("X-F01", 2, False, "exhausted"))
            lg.append("no_result", fixture_id="X-F01", summary="no result", reason="reruns used up")
            self.assertEqual(lg.state.rows["X-F01"].status, "no_result")
            self.assertIsNone(lg.state.rows["X-F01"].final_run)

    def test_codes_are_drawn_without_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = opened(tmp)
            lg.append("alias", entrant="alpha", code="Opponent-7")
            with self.assertRaises(LedgerError):
                lg.append("alias", entrant="beta", code="Opponent-7")
            with self.assertRaises(LedgerError):
                lg.append("alias", entrant="alpha", code="Opponent-8")

    def test_log_must_open_first_and_tampering_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = Ledger(tmp)
            with self.assertRaises(LedgerError):
                lg.append("plan", fixture_id="X-F01", **PLAN)
            lg = opened(tmp)
            lg.append("plan", fixture_id="X-F01", **PLAN)
            lines = lg.path.read_text().splitlines()
            ev = json.loads(lines[1])
            ev["seq"] = 5
            lg.path.write_text("\n".join([lines[0], json.dumps(ev)]) + "\n")
            with self.assertRaises(LedgerError):
                Ledger(tmp)

    def test_concurrent_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = opened(tmp)
            errs = []

            def work(i):
                try:
                    lg.append("plan", fixture_id=f"X-F{i:02d}", **PLAN)
                except Exception as e:  # noqa: BLE001
                    errs.append(e)
            ts = [threading.Thread(target=work, args=(i,)) for i in range(1, 41)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(errs, [])
            st = Ledger(tmp).state
            self.assertEqual(len(st.rows), 40)
            self.assertEqual(st.seq, 41)


class Commits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lg = opened(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def commit(self, **kw):
        base = {"line": "L-alpha", "entrant": "alpha", "position": 1, "fixture_id": "X-F01", "run_id": "X-F01/run-1",
                "carry_in": "empty", "carry_out": "sha256:" + "a" * 64, "committed": True,
                "seed_ref": "hidden-pool/c/1"}
        base.update(kw)
        return self.lg.append("commit", **base)

    def test_positions_and_carry_chain(self):
        a1, a2 = "sha256:" + "a" * 64, "sha256:" + "b" * 64
        self.commit(committed=False, carry_out="sha256:" + "f" * 64)        # a void run: candidate dropped
        self.commit(run_id="X-F01/run-2", carry_out=a1)                      # its rerun: same position, same carry-in
        ln = self.lg.state.lines["L-alpha"]
        self.assertEqual((ln.position, ln.snapshot, ln.from_run), (2, a1, "X-F01/run-2"))
        with self.assertRaises(LedgerError):
            self.commit(position=3, fixture_id="X-F02", run_id="X-F02/run-1", carry_in=a1, carry_out=a2,
                        seed_ref="hidden-pool/c/2")                          # skips position 2
        with self.assertRaises(LedgerError):
            self.commit(position=2, fixture_id="X-F02", run_id="X-F02/run-1", carry_in="empty", carry_out=a2,
                        seed_ref="hidden-pool/c/2")                          # not the last committed snapshot
        with self.assertRaises(LedgerError):
            self.commit(position=2, fixture_id="X-F02", run_id="X-F02/run-1", carry_in=a1, carry_out=a2)  # seed again
        with self.assertRaises(LedgerError):
            self.commit(position=2, fixture_id="X-F02", run_id="X-F02/run-1", carry_in=a1, carry_out=None,
                        seed_ref="hidden-pool/c/2")                          # committed without a snapshot
        with self.assertRaises(LedgerError):
            self.commit(entrant="beta", position=2, carry_in=a1)              # another entrant's line
        self.commit(position=2, fixture_id="X-F02", run_id="X-F02/run-1", carry_in=a1, carry_out=a2,
                    seed_ref="hidden-pool/c/2")
        rec = self.lg.state.to_record()
        self.assertEqual([c["position"] for c in rec["lines"][0]["commits"]], [1, 1, 2])
        self.assertEqual([c["committed"] for c in rec["lines"][0]["commits"]], [False, True, True])

    @unittest.skipUnless(H.have_schema_tools(), "needs PyYAML and jsonschema")
    def test_record_is_schema_valid(self):
        self.lg.append("alias", entrant="alpha", code="Opponent-7")
        self.lg.append("admit", entrant="delta", entry={"entry": "delta@v1", "entry_digest": "sha256:" + "d" * 64},
                       joined="2026-10-28T00:00:00Z", index=1, initial=False)
        self.lg.append("plan", fixture_id="X-F01", **PLAN)
        self.commit()
        rec = self.lg.state.to_record({"rule": "r@1", "as_of": "2026-10-27T08:00:00Z",
                                       "rows": [{"entrant": "alpha", "rank": 1}]})
        self.assertEqual(rec["fixtures"][0]["planned"], {"seats": PLAN["seats"], "seed_ref": "hidden-pool/c/1"})
        self.assertEqual(records.validator().errors(rec), [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
