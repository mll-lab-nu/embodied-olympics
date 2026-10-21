#!/usr/bin/env python3
"""The Runner's float mode (a run setting, default portable; FWINT2 10-20, rlopp_l5check_1020.md D4): the world
environment it adds, how the fingerprint reads it back, the Runner option and $EO_FLOAT_MODE, and the generated
compose that passes it through to the world and the practice services. No docker, no model.

    python3 framework/run/tests/test_floatmode.py
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import fingerprint, runner  # noqa: E402


class FloatEnv(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(set(fingerprint.float_env("portable")),
                         {"NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE", "MKL_CBWR"})
        self.assertEqual(fingerprint.float_env("portable")["MKL_CBWR"], "COMPATIBLE")
        self.assertEqual(fingerprint.float_env("portable")["OPENBLAS_CORETYPE"], "Haswell")
        self.assertEqual(fingerprint.float_env("native"), {})
        with self.assertRaises(ValueError):
            fingerprint.float_env("fast")

    def test_read_back(self):
        self.assertEqual(fingerprint.float_mode(fingerprint.float_env("portable")), "portable")
        self.assertEqual(fingerprint.float_mode({}), "native")
        two = {k: v for k, v in fingerprint.PORTABLE_ENV.items() if k != "MKL_CBWR"}
        self.assertEqual(fingerprint.float_mode(two), "native")        # MKL still differs AMD vs Intel
        n = fingerprint.numeric(dict(fingerprint.float_env("portable"), OMP_NUM_THREADS="1"))
        self.assertEqual(n["float_mode"], "portable")
        self.assertEqual(n["env"]["MKL_CBWR"], "COMPATIBLE")


class RunnerSetting(unittest.TestCase):
    def test_default_and_overrides(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EO_FLOAT_MODE", None)
            self.assertEqual(runner.Runner(FakeBackend()).float_mode, "portable")
            os.environ["EO_FLOAT_MODE"] = "native"
            self.assertEqual(runner.Runner(FakeBackend()).float_mode, "native")
            self.assertEqual(runner.Runner(FakeBackend(), options={"float_mode": "portable"}).float_mode, "portable")
            with self.assertRaises(ValueError):
                runner.Runner(FakeBackend(), options={"float_mode": "x"})


class GeneratedCompose(unittest.TestCase):
    def test_pass_through(self):
        sys.path.insert(0, str(REPO / "tools"))
        try:
            import generate as g  # noqa: PLC0415
        except ImportError as e:                                  # python < 3.11: no tomllib
            self.skipTest(f"tools/generate.py needs python >= 3.11 ({e})")
        self.assertEqual(g.FLOAT_ENV, tuple(fingerprint.PORTABLE_ENV))
        found = 0
        for name in g.generated_sports([]):                       # a two-seat task with a practice service per seat
            d = g.sportlib.decl(name)
            for tid, t in g.tasks_of(name):
                if len(d["formats"][t["format"]]["seats"]) != 2 or not g.has_sidecar(d, t):
                    continue
                text = g.compose(d, t)
                for k in g.FLOAT_ENV:                             # the world and both practice services
                    self.assertEqual(text.count(f"      {k}: null"), 3, (tid, k))
                self.assertIn('RO_SEAT_CODES: "${RO_SEAT_CODES:-}"', text)
                found += 1
                break
            if found:
                break
        self.assertEqual(found, 1)


if __name__ == "__main__":
    unittest.main()
