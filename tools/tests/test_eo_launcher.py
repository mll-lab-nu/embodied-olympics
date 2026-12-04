#!/usr/bin/env python3
"""The `eo` launcher's interpreter: $EO_PYTHON, else `python3` first (inside an active venv that is the venv's own, with
its packages) when it is 3.11 or newer (or has tomli), else python3.12, python3.11. Fake interpreters on PATH only.

    python3 tools/tests/test_eo_launcher.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

FAKE = """#!/bin/sh
# a fake interpreter: answers the launcher's version check with $OK, and prints its own name when it runs eo
if [ "$1" = "-c" ]; then exit {ok}; fi
echo "{name}"
"""


class Launcher(unittest.TestCase):
    def run_eo(self, fakes: dict, env_extra=None) -> str:
        with tempfile.TemporaryDirectory() as d:
            for name, ok in fakes.items():
                p = Path(d) / name
                p.write_text(FAKE.format(ok=0 if ok else 1, name=name))
                p.chmod(0o755)
            os.symlink(shutil.which("dirname"), Path(d) / "dirname")   # PATH holds the fakes only: no host python
            env = {k: v for k, v in os.environ.items() if k != "EO_PYTHON"}
            env["PATH"] = d
            env.update(env_extra or {})
            r = subprocess.run([shutil.which("bash"), str(REPO / "eo"), "--help"], capture_output=True, text=True,
                               env=env, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout.strip()

    def test_python3_first(self):
        """A venv's python3 (any minor version >= 3.11) wins over a system python3.12 / python3.11."""
        self.assertEqual(self.run_eo({"python3": True, "python3.12": True, "python3.11": True}), "python3")

    def test_an_old_python3_falls_back(self):
        self.assertEqual(self.run_eo({"python3": False, "python3.12": True, "python3.11": True}), "python3.12")
        self.assertEqual(self.run_eo({"python3": False, "python3.11": True}), "python3.11")

    def test_eo_python_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mypy"
            p.write_text(FAKE.format(ok=0, name="mypy"))
            p.chmod(0o755)
            self.assertEqual(self.run_eo({"python3": True}, {"EO_PYTHON": str(p)}), "mypy")


if __name__ == "__main__":
    unittest.main(verbosity=1)
