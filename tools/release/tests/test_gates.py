#!/usr/bin/env python3
"""The release gates (tools/release/identity_gate.py, entry_gate.py) on made-up digests: identical, a changed release
refused without a certified successor and accepted with one, a wrong certificate, a dropped and a new Task, a
release.json that does not match its files; Entry rows identical, changed, new and dropped; and this tree against the
committed as-run table.

    python3 tools/release/tests/test_gates.py        (standard library only)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "release"))

import entry_gate as E  # noqa: E402
import identity_gate as G  # noqa: E402

A, B, C = ("sha256:" + c * 64 for c in "abc")
PRE = {"taskspec": A, "instruction": A, "lock": A}


def rel(r, recorded=None, pre=PRE):
    return {"task_key": "k", "release": r, "preimage": dict(pre), "recorded": recorded or r}


class Identity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def cert(self, old, new, verdict="equivalent"):
        p = self.root / "releases" / "cert.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"old": old, "new": new, "verdict": verdict}))
        return [{"task": "t1", "from": old, "to": new, "certificate": "releases/cert.json"}]

    def test_identical_dropped_new(self):
        r = G.compare({"t1": rel(A), "t2": rel(B)}, {"t1": rel(A), "t3": rel(C)}, [], self.root)
        self.assertEqual(r["identical"], ["t1"])
        self.assertEqual(r["dropped"], ["t2"])
        self.assertEqual([t for t, _ in r["unexplained"]], ["t3"])

    def test_a_changed_release_needs_a_certified_successor(self):
        r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, [], self.root)
        self.assertIn("no declared successor", r["unexplained"][0][1])
        r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, self.cert(A, B), self.root)
        self.assertEqual((r["successors"], r["unexplained"]), (["t1"], []))
        r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, self.cert(A, C), self.root)            # another pair
        self.assertTrue(r["unexplained"])
        succ = self.cert(A, B, verdict="different")
        self.assertIn("not an equivalence", G.compare({"t1": rel(A)}, {"t1": rel(B)}, succ, self.root)["unexplained"][0][1])
        succ[0]["certificate"] = "releases/missing.json"
        self.assertIn("missing", G.compare({"t1": rel(A)}, {"t1": rel(B)}, succ, self.root)["unexplained"][0][1])

    def test_preimage_change_is_a_change(self):
        r = G.compare({"t1": rel(A)}, {"t1": rel(A, pre={**PRE, "lock": B})}, [], self.root)
        self.assertTrue(r["unexplained"])

    def test_release_json_must_match_its_files(self):
        r = G.compare({"t1": rel(A)}, {"t1": rel(A, recorded=B)}, [], self.root)
        self.assertIn("release.json says", r["unexplained"][0][1])

    def test_this_tree_against_the_committed_table(self):
        self.assertEqual(G.main([]), 0)
        tab = json.loads(G.TABLE.read_text())
        self.assertEqual(tab["schema"], G.TABLE_SCHEMA)
        self.assertTrue(tab["as_run_commit"].startswith("8ee246ec"))
        self.assertEqual(G.load_successors(), json.loads(G.SUCCESSORS.read_text())["successors"])


class Entries(unittest.TestCase):
    def test_compare(self):
        r = E.compare({"x": A, "y": B, "z": C}, {"x": A, "y": C, "n": A, "bad": "ERROR KeyError"})
        self.assertEqual(r["identical"], ["x"])
        self.assertEqual(r["new"], ["bad", "n"])
        self.assertEqual(r["dropped"], ["z"])
        self.assertEqual([d[0] for d in r["differ"]], ["y", "bad"])

    def test_this_tree_against_the_committed_table(self):
        self.assertEqual(E.main([]), 0)


if __name__ == "__main__":
    unittest.main()
