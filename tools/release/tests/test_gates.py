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

    def record(self, old, new, verdict="equivalent", conformance="pass", golden=(4, 4), n=4):
        gd = self.root / "sports" / "s1" / "golden"                 # the sport's golden cases in the tree: c0..c<n-1>
        if gd.is_dir():
            import shutil  # noqa: PLC0415
            shutil.rmtree(gd)
        for i in range(n):
            (gd / f"c{i}").mkdir(parents=True)
            (gd / f"c{i}" / "expected.json").write_text("{}")
        return {"schema": G.CERT_SCHEMA, "task_key": "t1", "sport": "s1", "old": old, "new": new, "verdict": verdict,
                "images": {"old": "sha256:" + "d" * 64, "new": "sha256:" + "d" * 64},
                "cases": [{"case": f"c{i}", "identical": True, "diff": {}, "state_sha": f"{i + 1:016x}"}
                          for i in range(n)],
                "conformance": {"result": conformance, "suite": "tools/conformance.py"} if conformance else None,
                "golden": {"cases": golden[0], "identical": golden[1]}}

    def write(self, rec, name="cert.json"):
        p = self.root / "releases" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec))
        return f"releases/{name}"

    def cert(self, old, new, **kw):
        return [{"task": "t1", "from": old, "to": new, "certificate": self.write(self.record(old, new, **kw))}]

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
        ev = self.write(self.record(A, B, verdict="incomplete", conformance=None, golden=(6, 6), n=6), "ev.json")
        g = {"task": "t1", "from": A, "to": B, "verdict": "golden-equivalent", "golden": {"episodes": 6, "bit_exact": 6},
             "conformance": "not run", "why": "comment-only edit; conformance needs a 48-thread host", "evidence": ev}
        r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, [g], self.root)
        self.assertEqual((r["successors"], r["unexplained"]), ([("t1", "golden-equivalent")], []))
        ev_ran = self.write(self.record(A, B, verdict="incomplete", conformance="fail", golden=(6, 6), n=6), "evr.json")
        ran = {**g, "evidence": ev_ran, "conformance": "fail on both releases: the same two checks"}   # as it is
        self.assertEqual(G.compare({"t1": rel(A)}, {"t1": rel(B)}, [ran], self.root)["unexplained"], [])
        for said, ev_ in (("pass", ev), ("pass", ev_ran), ("not run", ev_ran)):    # the evidence decides
            r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, [{**g, "evidence": ev_, "conformance": said}], self.root)
            self.assertIn("conformance", r["unexplained"][0][1], (said, ev_))
        for bad, word in (({"golden": {"episodes": 6, "bit_exact": 5}}, "bit-exact"),
                          ({"golden": {"episodes": 0, "bit_exact": 0}}, "bit-exact"),
                          ({"golden": None}, "bit-exact"),
                          ({"conformance": None}, "recorded"),
                          ({"conformance": " "}, "recorded"),
                          ({"why": " "}, "reason"),
                          ({"evidence": None}, "golden replay record"),
                          ({"evidence": "releases/missing.json"}, "golden replay record"),
                          ({"golden": {"episodes": 5, "bit_exact": 5}}, "not the evidence's 6 cases"),
                          ({"golden": {"episodes": 6, "bit_exact": True}}, "bit-exact"),
                          ({"verdict": "close-enough"}, "unknown verdict")):
            r = G.compare({"t1": rel(A)}, {"t1": rel(B)}, [{**g, **bad}], self.root)
            self.assertIn(word, r["unexplained"][0][1], bad)

    def test_every_field_of_a_record_is_checked(self):
        """Table-driven: each field an equivalence record's verdict relies on, broken one at a time, refuses the
        successor at both levels (a new hole of this class fails here)."""
        def drop(k):
            return lambda r: r.pop(k)

        def case(k, v):
            def f(r):
                r["cases"][1][k] = v
            return f

        def setk(k, v):
            def f(r):
                r[k] = v
            return f
        broken = {
            "schema missing": drop("schema"), "schema wrong": setk("schema", "eo-task-equivalence/0"),
            "old wrong": setk("old", C), "new wrong": setk("new", C), "old missing": drop("old"),
            "task_key missing": drop("task_key"), "task_key other": setk("task_key", "t2"),
            "verdict missing": drop("verdict"), "verdict different": setk("verdict", "different"),
            "cases missing": drop("cases"), "cases empty": setk("cases", []), "cases not a list": setk("cases", {}),
            "a case not an object": lambda r: r["cases"].__setitem__(0, "c0"),
            "a case identical false": case("identical", False), "a case identical missing": lambda r: r["cases"][1].pop("identical"),
            "a case identical 1": case("identical", 1), "a case identical 'true'": case("identical", "true"),
            "a case with a diff": case("diff", {"ball": [0, 1e-9]}), "a case diff missing": lambda r: r["cases"][1].pop("diff"),
            "a case without a name": case("case", ""), "a case without a state hash": case("state_sha", None),
            "a case twice": lambda r: r["cases"].__setitem__(1, dict(r["cases"][0])),
            "golden missing": drop("golden"), "golden fewer identical": setk("golden", {"cases": 4, "identical": 3}),
            "golden count not the cases": setk("golden", {"cases": 3, "identical": 3}),
            "golden zero": setk("golden", {"cases": 0, "identical": 0}),
            "golden bool": setk("golden", {"cases": True, "identical": True}),
            "a zeroed state hash": case("state_sha", "0" * 16), "a short state hash": case("state_sha", "abc"),
            "a state hash not hex": case("state_sha", "z" * 16),
            "a case left out (summary adjusted)": lambda r: (r["cases"].pop(), r.update(golden={"cases": 3,
                                                                                                "identical": 3})),
            "a case not the sport's": case("case", "c9"),
            "images missing": drop("images"), "an image digest zeroed": setk("images", {"old": "sha256:" + "0" * 64,
                                                                                       "new": "sha256:" + "d" * 64}),
            "sport missing": drop("sport"),
            "not an object": None,
        }
        conformance = {"conformance fail": setk("conformance", {"result": "fail"}),
                       "conformance missing": drop("conformance"), "conformance a string": setk("conformance", "pass")}
        for level in G.LEVELS:
            good = self.record(A, B, verdict="equivalent")
            self.assertIsNone(G.proof_problem("t1", A, B, good, level, self.root))
            for name, edit in {**broken, **(conformance if level == "equivalent" else {})}.items():
                with self.subTest(level=level, field=name):
                    r = json.loads(json.dumps(good))
                    if edit is None:
                        r = [r]
                    else:
                        edit(r)
                    self.assertIsNotNone(G.proof_problem("t1", A, B, r, level, self.root), name)
                    path = self.write(r)
                    row = ({"task": "t1", "from": A, "to": B, "certificate": path} if level == "equivalent" else
                           {"task": "t1", "from": A, "to": B, "verdict": level, "evidence": path, "conformance": "not run",
                            "why": "x", "golden": {"episodes": 4, "bit_exact": 4}})
                    res = G.compare({"t1": rel(A)}, {"t1": rel(B)}, [row], self.root)
                    self.assertEqual(res["successors"], [], name)
        ok = self.record(A, B, verdict="incomplete", conformance=None)   # a golden-equivalent's own record
        self.assertIsNone(G.proof_problem("t1", A, B, ok, "golden-equivalent"))
        self.assertIsNotNone(G.proof_problem("t1", A, B, ok, "equivalent"))
        self.assertIsNone(G.proof_problem("billiards_g1-x-standard", A, B, {**ok, "task_key": "billiards-g1-x"},
                                          "golden-equivalent"))

    def test_successor_and_retired_rows_are_validated_on_their_own(self):
        p = self.root / "s.json"
        for rows in ([{"task": "t1", "from": A}], [{"task": "t1", "from": A, "to": B}, {"task": "t1", "from": A, "to": C}],
                     ["t1"]):
            p.write_text(json.dumps({"schema": G.SUCC_SCHEMA, "successors": rows}))
            with self.assertRaises(SystemExit):
                G.load_successors(p)
        p.write_text(json.dumps({"schema": G.RETIRED_SCHEMA, "tasks": [{"task": "t2", "release": B, "why": "x"}] * 2}))
        with self.assertRaises(SystemExit):
            G.load_retired(p)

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

    def test_rows_are_validated_and_unique_whatever_the_comparison(self):
        """`opus` twice (or a row without an id) fails even when a tree is compared with itself."""
        for rows in ([["opus", A], ["opus", A]], [["opus", A], ["opus", B]], [["opus", A], [None, B]], [["opus", A], [" ", B]]):
            with self.subTest(rows=rows):
                t = E.rows_table(rows)
                r = E.compare(t, dict(t))
                self.assertTrue(r["differ"], t)
                self.assertEqual(r["identical"], [] if rows[1][0] == "opus" else ["opus"])
        self.assertEqual(E.compare(E.rows_table([["a", A], ["b", B]]), E.rows_table([["a", A], ["b", B]]))["differ"], [])

    def test_this_tree_against_the_committed_table(self):
        self.assertEqual(E.main([]), 0)


if __name__ == "__main__":
    unittest.main()
