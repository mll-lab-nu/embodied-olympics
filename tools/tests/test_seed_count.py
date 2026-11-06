#!/usr/bin/env python3
"""A conclusion on fewer than 6 seeds warns and does not block: tools/screen/gates.py (capability sensitivity),
tools/offline_eval.py (the pooled result) and framework/ckpt/replay.py (eo replay-controller; its own test in
framework/ckpt/tests/test_replay.py). No docker, no simulator:
    python3.11+ tools/tests/test_seed_count.py"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "screen"), str(HERE.parent)]
import gates  # noqa: E402
import offline_eval  # noqa: E402
from framework.ckpt import replay  # noqa: E402

HOOKS = {"LEVELS": [1], "REFERENCE": "ref", "SENSITIVITY": {"aim": ["weak", "strong"]}}


def batch(root: Path, n_seeds: int) -> Path:
    """tools/screen/batch.py's layout: runs/<variant>/L1_s<seed>/result.json; the strong impairment loses points."""
    for variant, share in (("ref", 0.7), ("weak", 0.68), ("strong", 0.3)):
        for s in range(1, n_seeds + 1):
            d = root / "runs" / variant / f"L1_s{s}"
            d.mkdir(parents=True)
            (d / "result.json").write_text(json.dumps({"variant": variant, "level": 1, "seed": s,
                                                       "summary": {"point_share": share + 0.01 * (s % 3),
                                                                   "won": share > 0.5}}))
    return root


class Gates(unittest.TestCase):
    def run_gates(self, n_seeds):
        with tempfile.TemporaryDirectory() as t:
            data = batch(Path(t) / "data", n_seeds)
            out = Path(t) / "gates.json"
            err, text = io.StringIO(), io.StringIO()
            with mock.patch.object(gates, "hooks_decl", return_value=HOOKS), contextlib.redirect_stderr(err), \
                    contextlib.redirect_stdout(text):
                gates.main(["x", "--data", str(data), "--json", str(out), "--boot", "200"])
            return json.loads(out.read_text()), err.getvalue(), text.getvalue()

    def test_few_seeds_warn(self):
        j, err, text = self.run_gates(3)
        self.assertIn("WARNING [gates] sensitivity aim", err)
        self.assertEqual(j["sensitivity"]["aim"]["few_seeds"], {"weak@L1": 3, "strong@L1": 3})
        self.assertEqual(len(j["seed_warnings"]), 1)
        self.assertIn("fewer than 6 seeds", text)
        self.assertTrue(j["sensitivity"]["aim"]["kept"])           # a warning only: the verdict stands

    def test_six_seeds_do_not_warn(self):
        j, err, _ = self.run_gates(6)
        self.assertNotIn("WARNING", err)
        self.assertNotIn("seed_warnings", j)
        self.assertNotIn("few_seeds", j["sensitivity"]["aim"])

    def test_duel_keys_count_seeds_not_first_movers(self):
        import random  # noqa: PLC0415
        a = {(s, f): (0.5, True, {}) for s in range(1, 4) for f in "AB"}
        p = gates.paired(a, a, 50, random.Random(0))
        self.assertEqual((p["n"], p["seeds"]), (6, 3))
        self.assertTrue(gates.few_seeds(p))

    def test_one_threshold(self):
        self.assertEqual(gates.MIN_CONCLUSION_SEEDS, offline_eval.MIN_CONCLUSION_SEEDS)
        self.assertEqual(gates.MIN_CONCLUSION_SEEDS, replay.MIN_CONCLUSION_SEEDS)
        self.assertEqual(gates.MIN_CONCLUSION_SEEDS, 6)


class OfflineEval(unittest.TestCase):
    def run_eval(self, seeds: str, repeat: int = 1):
        d = {"formats": {"match": {"seats": ["A"]}}}
        with tempfile.TemporaryDirectory() as t:
            snap = Path(t) / "snap"
            snap.mkdir()
            out = Path(t) / "out"
            err = io.StringIO()
            with mock.patch.object(offline_eval, "task_info", return_value=("x", d, {"format": "match"})), \
                    mock.patch.object(offline_eval, "player_image", return_value="img"), \
                    mock.patch.object(offline_eval, "snapshot_files", return_value={"tar": None, "procs": None}), \
                    mock.patch.object(offline_eval, "run_match"), \
                    mock.patch.object(offline_eval, "sim_image", return_value="sim"), \
                    mock.patch.object(offline_eval, "match_metrics",
                                      return_value={"valid": True, "won": True, "share": 0.6}), \
                    contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = offline_eval.main(["--task", t, "--snapshot", str(snap), "--cmd", "python3 play.py",
                                        "--seeds", seeds, "--repeat", str(repeat), "--out", str(out)])
            self.assertEqual(rc, 0)
            return json.loads((out / "metrics.json").read_text()), err.getvalue()

    def test_few_seeds_warn_and_run(self):
        m, err = self.run_eval("121,131,141", repeat=3)              # 9 matches, still 3 seeds
        self.assertIn("WARNING [offline_eval]", err)
        self.assertIn("3 distinct seed(s) < 6", m["seed_warning"])
        self.assertEqual(m["pooled"]["matches"], 9)

    def test_six_seeds_do_not_warn(self):
        m, err = self.run_eval("121,131,141,151,161,171")
        self.assertNotIn("WARNING", err)
        self.assertNotIn("seed_warning", m)


if __name__ == "__main__":
    unittest.main()
