#!/usr/bin/env python3
"""Unit tests of tools/docker_limits.py (no docker): every container our tools start carries --pids-limit and
--memory. python3.11+ tools/test_docker_limits.py"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import docker_limits  # noqa: E402

# every file of ours that starts containers on a host (not the Harbor task compose files, not the sim's renderers)
LAUNCHERS = ["tools/golden.py", "tools/check.py", "tools/live.py", "tools/arm_limits.py", "tools/offline_eval.py",
             "tools/skill_eval.py", "tools/screen/batch.py", "tools/olympiad/broadcast.py",
             "tools/olympiad/program_harness.py", "tools/olympiad/showcase/rerender.py"]


def flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def clean_env():
    return mock.patch.dict(os.environ, {k: v for k, v in os.environ.items()
                                        if k not in (docker_limits.ENV_PIDS, docker_limits.ENV_MEMORY)}, clear=True)


class Args(unittest.TestCase):
    def test_defaults(self):
        with clean_env():
            a = docker_limits.args()
        self.assertEqual(flag(a, "--pids-limit"), str(docker_limits.DEFAULT_PIDS_LIMIT))
        self.assertEqual(flag(a, "--memory"), docker_limits.DEFAULT_MEMORY)
        self.assertLessEqual(docker_limits.DEFAULT_PIDS_LIMIT, 1024)

    def test_caller_sport_env_precedence(self):
        with tempfile.TemporaryDirectory() as tmp, clean_env():
            (Path(tmp) / "heavy").mkdir()
            (Path(tmp) / "heavy" / "sport.toml").write_text('[check]\npids_limit = 2048\nmemory = "48g"\n')
            with mock.patch.object(docker_limits, "SPORTS", Path(tmp)):
                self.assertEqual(docker_limits.args(pids=64, memory="1g"), ["--pids-limit", "64", "--memory", "1g"])
                self.assertEqual(docker_limits.args("heavy", pids=64), ["--pids-limit", "2048", "--memory", "48g"])
                self.assertEqual(docker_limits.args("no_such_sport"), docker_limits.args())
                with mock.patch.dict(os.environ, {docker_limits.ENV_PIDS: "512", docker_limits.ENV_MEMORY: "8g"}):
                    self.assertEqual(docker_limits.args("heavy"), ["--pids-limit", "512", "--memory", "8g"])
        with mock.patch.dict(os.environ, {docker_limits.ENV_PIDS: "0"}):
            self.assertRaises(ValueError, docker_limits.args)


class Argv(unittest.TestCase):
    """The argv the tools actually build (subprocess.run intercepted)."""

    def run_captured(self, fn):
        seen = []

        def fake(cmd, *a, **kw):
            seen.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        class FakePopen:                       # tools/golden.py docker(): Popen + communicate(timeout) (a case timeout)
            returncode = 0

            def __init__(self, cmd, *a, **kw):
                seen.append(list(cmd))

            def communicate(self, *a, **kw):
                return "", ""

            def kill(self):
                pass
        with mock.patch("subprocess.run", side_effect=fake), mock.patch("subprocess.Popen", FakePopen):
            fn()
        runs = [c for c in seen if c[:2] == ["docker", "run"]]
        self.assertTrue(runs, "no docker run")
        for c in runs:
            self.assertIn("--pids-limit", c, c)
            self.assertIn("--memory", c, c)
        return runs

    def test_golden_replay(self):
        import golden
        with clean_env():
            runs = self.run_captured(lambda: golden.docker("hello", Path("/nonexistent/sim"), Path("/nonexistent/ep"),
                                                          "true", "t"))
        self.assertEqual(flag(runs[0], "--pids-limit"), str(docker_limits.DEFAULT_PIDS_LIMIT))

    def test_check_in_image(self):
        import check
        with mock.patch.object(check.sportlib, "assemble_sim", side_effect=lambda s, d, **kw: Path(d)):
            self.run_captured(lambda: check.in_image("hello", ["--x"]))


class EveryLauncher(unittest.TestCase):
    """Static: every ["docker", "run", ...] list in our launchers has both flags, literally or *docker_limits.args()."""

    def test_every_docker_run_is_limited(self):
        found = 0
        for rel in LAUNCHERS:
            tree = ast.parse((REPO / rel).read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.List) or len(node.elts) < 2:
                    continue
                head = [e.value for e in node.elts[:2] if isinstance(e, ast.Constant)]
                if head != ["docker", "run"]:
                    continue
                found += 1
                lits = {e.value for e in node.elts if isinstance(e, ast.Constant)}
                helper = any(isinstance(e, ast.Starred) and "docker_limits.args" in ast.unparse(e.value)
                             for e in node.elts)
                with self.subTest(file=rel, line=node.lineno):
                    self.assertTrue(helper or {"--pids-limit", "--memory"} <= lits,
                                    f"{rel}:{node.lineno}: docker run without --pids-limit / --memory")
        self.assertGreaterEqual(found, 12)


if __name__ == "__main__":
    unittest.main(verbosity=1)
