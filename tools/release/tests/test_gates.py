#!/usr/bin/env python3
"""The release gates (tools/release/identity_gate.py, entry_gate.py) on made-up digests: identical, a changed release
refused without a certified successor and accepted with one, a wrong certificate, an undeclared drop and a declared
retirement, a new Task, a release.json that does not match its files; Entry rows identical, changed, new, retired and
gone without a retirement; and this tree against the committed as-run table.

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


class Variants(unittest.TestCase):
    def test_a_gitignored_variant_is_no_task(self):
        """tasks/<id>__<variant>/ (gitignored, e.g. the champion Task champion_task.py writes) is not read: a tree
        with one is the same tree for the gate, whichever order the checks run in."""
        with tempfile.TemporaryDirectory() as d:
            v = Path(d) / "tasks" / "soccer_ssl-match-engineer-persistent-standard__opponent-sumatra"
            v.mkdir(parents=True)
            for f in ("taskspec.json", "instruction.md", "manifest.lock.json", "release.json"):
                (v / f).write_text("not a Task the gate reads")
            self.assertEqual(G.tree_releases(Path(d)), {})


class Identity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def cert(self, old, new, verdict="equivalent", conformance="pass", golden=(4, 4)):
        p = self.root / "releases" / "cert.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"old": old, "new": new, "verdict": verdict,
                                 "conformance": {"result": conformance, "suite": "tools/conformance.py"},
                                 "golden": {"cases": golden[0], "identical": golden[1]}}))
        return [{"task": "t1", "from": old, "to": new, "certificate": "releases/cert.json"}]

    def test_identical_new_and_a_drop_needs_a_retirement(self):
        r = G.compare({"t1": rel(A), "t2": rel(B)}, {"t1": rel(A), "t3": rel(C)}, [], self.root)
        self.assertEqual(r["identical"], ["t1"])
        self.assertEqual(sorted(t for t, _ in r["unexplained"]), ["t2", "t3"])      # an undeclared drop fails
        r = G.compare({"t1": rel(A), "t2": rel(B)}, {"t1": rel(A)}, [], self.root, {"t2": B})
        self.assertEqual((r["retired"], r["unexplained"]), (["t2"], []))
        r = G.compare({"t1": rel(A), "t2": rel(B)}, {"t1": rel(A)}, [], self.root, {"t2": C})   # wrong digest
        self.assertIn("as-run release", r["unexplained"][0][1])

    def test_retired_file_format(self):
        p = self.root / "retired.json"
        p.write_text(json.dumps({"schema": G.RETIRED_SCHEMA, "tasks": [{"task": "t2", "release": B, "why": "x"}],
                                 "entries": [{"entry": "e", "digest": A, "why": "y"}]}))
        self.assertEqual(G.load_retired(p), {"tasks": {"t2": B}, "entries": {"e": A}})
        p.write_text(json.dumps({"schema": G.RETIRED_SCHEMA, "tasks": [{"task": "t2", "release": B}]}))
        with self.assertRaises(SystemExit):                                       # a retirement needs its reason
            G.load_retired(p)
        committed, table = G.load_retired(), json.loads(G.TABLE.read_text())   # the repository's own list: as-run
        for t, r in committed["tasks"].items():                                  # digests only (the gate's rule)
            self.assertEqual(r, table["tasks"][t]["release"], t)
        for e, d in committed["entries"].items():
            self.assertEqual(d, table["entries"][e], e)

    def test_a_changed_release_needs_a_certified_successor(self):
        r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, [], self.root)
        self.assertIn("no declared successor", r["unexplained"][0][1])
        r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, self.cert(A, B), self.root)
        self.assertEqual((r["successors"], r["unexplained"]), ([("t1", "equivalent")], []))
        r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, self.cert(A, C), self.root)            # another pair
        self.assertTrue(r["unexplained"])
        succ = self.cert(A, B, verdict="different")
        self.assertIn("not an equivalence", G.compare({"t1": rel(A)}, {"t1": rel(B)}, succ, self.root)["unexplained"][0][1])
        succ[0]["certificate"] = "releases/missing.json"
        self.assertIn("missing", G.compare({"t1": rel(A)}, {"t1": rel(B)}, succ, self.root)["unexplained"][0][1])

    def test_an_equivalent_certificate_needs_conformance_pass_and_identical_goldens(self):
        for kw, word in (({"conformance": "fail"}, "conformance result 'fail'"),
                         ({"conformance": None}, "conformance result None"),
                         ({"golden": (4, 3)}, "golden cases"),
                         ({"golden": (0, 0)}, "golden cases")):
            r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, self.cert(A, B, **kw), self.root)
            self.assertEqual(r["successors"], [], kw)
            self.assertIn(word, r["unexplained"][0][1], kw)
        (self.root / "releases" / "cert.json").write_text("{not json")
        succ = [{"task": "t1", "from": A, "to": B, "certificate": "releases/cert.json"}]
        self.assertIn("not JSON", G.compare({"t1": rel(A)}, {"t1": rel(B)}, succ, self.root)["unexplained"][0][1])

    def test_a_missing_release_json_fails(self):
        c = rel(A)
        c["recorded"] = None
        r = G.compare({"t1": rel(A)}, {"t1": c}, [], self.root)
        self.assertIn("release.json missing", r["unexplained"][0][1])

    def test_golden_equivalent_level(self):
        g = {"task": "t1", "from": A, "to": B, "verdict": "golden-equivalent", "golden": {"episodes": 6, "bit_exact": 6},
             "conformance": "not run", "why": "comment-only edit; conformance needs a 48-thread host"}
        r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, [g], self.root)
        self.assertEqual((r["successors"], r["unexplained"]), ([("t1", "golden-equivalent")], []))
        ran = {**g, "conformance": "run on both releases: the same two checks fail on both"}   # recorded as it is
        self.assertEqual(G.compare({"t1": rel(A)}, {"t1": rel(B)}, [ran], self.root)["unexplained"], [])
        for bad, word in (({"golden": {"episodes": 6, "bit_exact": 5}}, "bit-exact"),
                          ({"golden": {"episodes": 0, "bit_exact": 0}}, "bit-exact"),
                          ({"golden": None}, "bit-exact"),
                          ({"conformance": None}, "recorded"),
                          ({"conformance": " "}, "recorded"),
                          ({"why": " "}, "reason"),
                          ({"verdict": "close-enough"}, "unknown verdict")):
            r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, [{**g, **bad}], self.root)
            self.assertIn(word, r["unexplained"][0][1], bad)

    def test_the_gate_prints_both_levels(self):
        import contextlib, io  # noqa: E401, PLC0415
        succ = self.root / "succ.json"           # this tree's declared successors (a copy, read through --successors)
        declared = json.loads(G.SUCCESSORS.read_text())["successors"]
        succ.write_text(json.dumps({"schema": G.SUCC_SCHEMA, "successors": declared}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(G.main(["--successors", str(succ)]), 0)
        n = {lv: sum(1 for s in declared if s.get("verdict") == lv) for lv in G.LEVELS}
        self.assertIn(f"(equivalent {n['equivalent']}, golden-equivalent {n['golden-equivalent']})", out.getvalue())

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
        self.assertEqual(sorted(d[0] for d in r["differ"]), ["bad", "y", "z"])          # z gone without a retirement
        r = E.compare({"x": A, "z": C}, {"x": A}, {"z": C})
        self.assertEqual((r["retired"], r["differ"]), (["z"], []))
        self.assertTrue(E.compare({"x": A, "z": C}, {"x": A}, {"z": A})["differ"])   # not its as-run digest

    def test_a_tree_against_itself_still_validates_each_row(self):
        same = {"x": A, "bad": "ERROR ValueError"}
        r = E.compare(same, dict(same))                                          # `entry_gate.py . .`
        self.assertEqual((r["identical"], [d[0] for d in r["differ"]]), (["x"], ["bad"]))
        self.assertTrue(E.compare({"x": ""}, {"x": ""})["differ"])

    def test_this_tree_against_the_committed_table(self):
        self.assertEqual(E.main([]), 0)


if __name__ == "__main__":
    unittest.main()
