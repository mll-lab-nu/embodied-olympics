#!/usr/bin/env python3
"""The CI's own plumbing (no runner, no GitHub): fw-ci's triggers cover the release and integration branches; the
`required` summary (tools/ci/required.py) fails a pull request for which nothing ran; tools/ci/runner/setup.sh starts
in a boot context without USER and says so when the runner dies at once; tools/ci/runner/check_online.sh exits
non-zero when no runner with a required label is online (a fake `gh`).

    python3 tools/ci/test_ci_runners.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import required  # noqa: E402

RUNNER = REPO / "tools" / "ci" / "runner"


class Triggers(unittest.TestCase):
    def test_fw_ci_runs_for_release_and_integration_branches(self):
        import yaml  # noqa: PLC0415
        d = yaml.safe_load((REPO / ".github" / "workflows" / "fw-ci.yml").read_text())
        on = d.get("on", d.get(True))                      # YAML 1.1 reads the key `on` as True
        self.assertIn("release/**", on["pull_request"]["branches"])
        self.assertTrue({"release/**", "integ/**"} <= set(on["push"]["branches"]))
        self.assertTrue({"main", "fw-v2", "dev/**"} <= set(on["pull_request"]["branches"]))


class Required(unittest.TestCase):
    OK = {"EVENT": "pull_request", "DRAFT": "false", "FORK": "false", "SCOPE": "success", "ANY": "false",
          "UNIT_TESTS": "success", "STATIC": "success", "CORE": "skipped", "SPORTS": "skipped"}

    def test_cases(self):
        nothing = dict(self.OK, UNIT_TESTS="skipped", STATIC="skipped")
        for env, rc, word in ((self.OK, 0, "required: passed"),
                              (dict(self.OK, CORE="failure"), 1, "did not run"),
                              (dict(self.OK, SCOPE="failure"), 1, "the scope job did not succeed"),
                              (dict(self.OK, ANY="true", SPORTS="skipped"), 1, "required:"),
                              (dict(self.OK, FORK="true"), 1, "from a fork"),
                              (nothing, 1, "no job ran for this pull request"),
                              (dict(nothing, DRAFT="true"), 0, "::warning::no job ran for this draft"),
                              (dict(nothing, EVENT="push"), 0, "required: passed")):
            with self.subTest(env={k: v for k, v in env.items() if self.OK.get(k) != v}):
                got, lines = required.decide(env)
                self.assertEqual(got, rc, lines)
                self.assertIn(word, "\n".join(lines))


class SetupStart(unittest.TestCase):
    """setup.sh start in a boot context (env -i: no USER, no LOGNAME): it starts; a runner that dies at once is
    reported with its log and a non-zero exit, never "runner started"."""

    def start(self, run_sh: str) -> tuple[subprocess.CompletedProcess, Path]:
        d = Path(self.tmp.name)
        (d / "run.sh").write_text(run_sh)
        (d / "run.sh").chmod(0o755)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(d), "EO_RUNNER_REPO": "owner/repo", "EO_RUNNER_NAME": "t",
               "EO_RUNNER_DIR": str(d), "EO_RUNNER_START_WAIT_S": "2"}
        r = subprocess.run(["bash", str(RUNNER / "setup.sh"), "start"], env=env, capture_output=True, text=True,
                           timeout=60)
        return r, d

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        d = Path(self.tmp.name)
        if (d / "runner.pid").is_file():                  # our own runner stand-in, by its pid (setup.sh stop)
            subprocess.run(["bash", str(RUNNER / "setup.sh"), "stop"], capture_output=True, timeout=60,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(d), "EO_RUNNER_REPO": "owner/repo",
                                "EO_RUNNER_NAME": "t", "EO_RUNNER_DIR": str(d)})
        self.tmp.cleanup()

    def test_a_runner_that_dies_at_once(self):
        r, d = self.start("#!/bin/bash\necho 'listener: cannot connect (test)'\nexit 3\n")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("did not stay up", r.stderr)
        self.assertIn("listener: cannot connect (test)", r.stderr)
        self.assertNotIn("runner started", r.stdout)
        self.assertNotIn("unbound variable", r.stderr)
        self.assertFalse((d / "runner.pid").exists())

    def test_a_runner_that_stays_up_without_user(self):
        r, d = self.start("#!/bin/bash\necho \"user=$USER\"\nexec sleep 60\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("runner started", r.stdout)
        self.assertNotIn("unbound variable", r.stderr)
        import getpass  # noqa: PLC0415
        self.assertIn(f"user={getpass.getuser()}", (d / "runner.log").read_text())


class CheckOnline(unittest.TestCase):
    """check_online.sh against a fake `gh`: each required label needs an online runner."""

    def run_check(self, runners, gh_rc=0, labels=()):
        with tempfile.TemporaryDirectory() as d:
            gh = Path(d) / "gh"
            rows = "\n".join(f"{n}\t{s}\tbusy=false\t{','.join(ls)}" for n, s, ls in runners)
            gh.write_text(f"#!/bin/bash\n[ {gh_rc} = 0 ] || exit {gh_rc}\ncat <<'X'\n{rows}\nX\n")
            gh.chmod(0o755)
            env = {"PATH": f"{d}:/usr/bin:/bin", "HOME": d, "EO_RUNNER_REPO": "owner/repo"}
            return subprocess.run(["bash", str(RUNNER / "check_online.sh"), *labels], env=env, capture_output=True,
                                  text=True, timeout=60)

    def test_cases(self):
        heavy, light = ["self-hosted", "eo-ci", "h1"], ["self-hosted", "eo-ci-light", "h1"]
        r = self.run_check([("h1", "online", heavy), ("h1-light", "online", light)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("label eo-ci: 1 runner(s) online", r.stdout)
        r = self.run_check([("h1", "offline", heavy), ("h1-light", "online", light)])
        self.assertEqual(r.returncode, 1)
        self.assertIn("no runner with label eo-ci is online", r.stderr)
        r = self.run_check([("h1", "offline", heavy)], labels=("eo-ci-light",))
        self.assertEqual(r.returncode, 1)
        r = self.run_check([], gh_rc=4)
        self.assertEqual(r.returncode, 2)
        self.assertIn("gh could not list", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
