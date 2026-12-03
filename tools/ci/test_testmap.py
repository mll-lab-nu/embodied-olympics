#!/usr/bin/env python3
"""Unit tests of tools/ci/testmap.py (which unit / core tests a change selects) and of scope.py's static scope and
tools/ci/already_tested.py: python3.11+ tools/ci/test_testmap.py"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import already_tested  # noqa: E402
import scope  # noqa: E402
import testmap  # noqa: E402

PP = testmap.PER_TASK


def sel(kind, *paths):
    return testmap.select(kind, [(p, *scope.classify(p)[::2]) for p in paths])[0]


def task_of(sport):
    return next(t for t in testmap.unit_tests() if t.startswith(f"{PP} tasks/{sport}-"))


class Lists(unittest.TestCase):
    def test_unit_list(self):
        ts = testmap.unit_tests()
        self.assertEqual(len(ts), len(set(ts)))
        self.assertFalse([t for t in ts if "test_contract" in t])          # real backends: never in CI
        for t in ("framework/task/tests/test_task.py", "tools/olympiad/test_model_lock.py",
                  "tools/ci/test_testmap.py", "tools/ci/test_scope.py", PP):
            self.assertIn(t, ts)
        tasks = sorted(p.name for p in (testmap.ROOT / "tasks").iterdir()
                       if p.is_dir() and "__" not in p.name and not p.name.startswith("."))
        self.assertEqual([t for t in ts if t.startswith(PP + " ")], [f"{PP} tasks/{n}/" for n in tasks])
        for t in ts:                                                         # every listed file exists
            self.assertTrue((testmap.ROOT / t.split()[0]).is_file(), t)

    def test_public_static_checks_covered(self):
        """every test the public repo's GitHub-hosted static-checks.yml runs is in fw-ci's unit list too (a test only
        that workflow ran went stale here and failed only on the public repo: test_chain.py, v1.0.0-rc2/rc3)"""
        import re
        wf = (testmap.ROOT / ".github/workflows/static-checks.yml").read_text()
        ts = {t.split()[0] for t in testmap.unit_tests()}
        self.assertEqual([p for p in re.findall(r"python3 (\S+/test_\w+\.py)", wf) if p not in ts], [])

    def test_core_list(self):
        self.assertEqual(testmap.core_tests(),
                         sorted(p.relative_to(testmap.ROOT).as_posix()
                                for p in (testmap.ROOT / "core" / "tests").glob("test_*.py")))

    def test_a_missing_or_unknown_selection_fails(self):
        """`--select` with a missing or unreadable file, something other than "all" / a list of ids, or an id no
        unit test has exits 1 (it used to print nothing and exit 0: unit.sh then ran no test and passed); an empty
        list is the scope's "no unit test" and stays a pass. unit.sh itself fails on a missing selection file."""
        tm = [sys.executable, str(testmap.ROOT / "tools/ci/testmap.py"), "list", "unit", "--select"]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s.json"
            for text in ('["tools/no/such_test.py"]', '{"a": 1}', "{broken", '[1]', ""):   # "" is no selection
                f.write_text(text)
                r = subprocess.run(tm + [str(f)], capture_output=True, text=True)
                self.assertEqual((r.returncode, r.stdout), (1, ""), text)
            self.assertEqual(subprocess.run(tm + [str(Path(d) / "missing.json")], capture_output=True).returncode, 1)
            f.write_text("[]")
            self.assertEqual(subprocess.run(tm + [str(f)], capture_output=True, text=True).stdout.strip(), "")
            for script in ("unit.sh", "core_tests.sh"):
                r = subprocess.run(["bash", str(testmap.ROOT / "tools/ci/runner" / script), "--select",
                                    str(Path(d) / "missing.json")], capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 1, script)
                self.assertIn("no selection file", r.stdout + r.stderr, script)
            core = [sys.executable, str(testmap.ROOT / "tools/ci/testmap.py"), "list", "core", "--select"]
            f.write_text('["core/tests/test_absent.py"]')
            self.assertEqual(subprocess.run(core + [str(f)], capture_output=True).returncode, 1)
            sh = (testmap.ROOT / "tools/ci/runner/core_tests.sh").read_text()   # its exit status is testmap's own
            self.assertNotIn("mapfile -t tests < <(", sh)

    def test_a_dot_directory_under_tasks_is_no_task(self):
        """A writer's leftover (tasks/.staging-*/) never enters the unit map."""
        with tempfile.TemporaryDirectory() as d:
            for n in ("a-duel-engineer-standard", ".staging-x1", ".staging-x1/a-duel-engineer-standard"):
                (Path(d) / "tasks" / n).mkdir(parents=True)
            self.assertEqual([t for t in testmap.unit_tests(Path(d)) if t.startswith(PP + " ")],
                             [f"{PP} tasks/a-duel-engineer-standard/"])

    def test_the_sport_test_runner_runs_testcases_and_fails_on_zero_tests(self):
        """tools/ci/sport_test_runner.py runs a file's unittest.TestCase tests besides its module-level functions,
        fails on a failing one, and fails a file that collects no test (two baseball files ran 0 tests in CI)."""
        runner = str(testmap.ROOT / "tools/ci/sport_test_runner.py")
        cases = {
            "empty": ("import os\n", 1, "no test collected"),
            "funcs": ("def test_a():\n    pass\n", 0, "1 run"),
            "classes": ("import unittest\nclass K(unittest.TestCase):\n    def test_a(self):\n        pass\n"
                        "    def test_b(self):\n        self.skipTest('n/a')\n", 0, "2 run"),
            "failing": ("import unittest\nclass K(unittest.TestCase):\n    def test_a(self):\n        self.fail('x')\n",
                        1, "1 failed"),
            "failing_module_setup": ("def setUpModule():\n    raise RuntimeError('no sim')\n"
                                     "def test_a():\n    pass\n", 1, "setUpModule failed"),
            "failing_module_setup_cases": ("import unittest\ndef setUpModule():\n    raise RuntimeError('no sim')\n"
                                           "class K(unittest.TestCase):\n    def test_a(self):\n        pass\n",
                                           1, "setUpModule failed"),
            "module_fixture_runs": ("import os\nSEEN = []\ndef setUpModule():\n    SEEN.append(1)\n"
                                    "def test_a():\n    assert SEEN == [1]\n", 0, "1 run"),
            "erroring_setup": ("import unittest\nclass K(unittest.TestCase):\n    @classmethod\n"
                               "    def setUpClass(cls):\n        raise RuntimeError('no sim')\n"
                               "    def test_a(self):\n        pass\n", 1, "1 failed"),
        }
        with tempfile.TemporaryDirectory() as d:
            for name, (src, rc, word) in cases.items():
                f = Path(d) / f"test_{name}.py"
                f.write_text(src)
                r = subprocess.run([sys.executable, runner, str(f)], capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, rc, (name, r.stdout, r.stderr))
                self.assertIn(word, r.stdout, name)
            f = Path(d) / "test_classes.py"
            r = subprocess.run([sys.executable, runner, str(f), "--skip", "K.test_b"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout)
            self.assertIn("skip K.test_b", r.stdout)

    def test_list_select_keeps_order(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s.json"
            want = ["tools/tests/test_golden.py", "framework/task/tests/test_task.py"]
            f.write_text(json.dumps(want))
            out = subprocess.run([sys.executable, str(testmap.ROOT / "tools/ci/testmap.py"), "list", "unit",
                                  "--select", str(f)], capture_output=True, text=True, check=True).stdout.splitlines()
            self.assertEqual(out, ["framework/task/tests/test_task.py", "tools/tests/test_golden.py"])
            f.write_text('"all"')
            out = subprocess.run([sys.executable, str(testmap.ROOT / "tools/ci/testmap.py"), "list", "unit",
                                  "--select", str(f)], capture_output=True, text=True, check=True).stdout.splitlines()
            self.assertEqual(out, testmap.unit_tests())


class Complete(unittest.TestCase):
    def test_every_test_file_is_run_or_excluded_with_a_reason(self):
        """Every tracked test_*.py is in the unit list, the core tests, the sports' CI list or tools/ci/
        tests_not_in_ci.txt with its why; a listed file that is gone or mapped is stale."""
        r = testmap.unmapped()
        self.assertEqual(r, {"unmapped": [], "stale": [], "unreasoned": []}, r)

    def test_a_variant_task_is_no_per_task_test(self):
        """A variant Task (tasks/<id>__<v>/, gitignored, e.g. the champion Task) is never listed."""
        import tempfile  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("x-duel-engineer-standard", "x-duel-engineer-persistent-standard__opponent-y"):
                (root / "tasks" / name).mkdir(parents=True)
            ids = [t for t in testmap.unit_tests(root) if t.startswith(testmap.PER_TASK + " ")]
            self.assertEqual(ids, [f"{testmap.PER_TASK} tasks/x-duel-engineer-standard/"])


class SelectUnit(unittest.TestCase):
    def test_shared_runs_everything(self):
        for p in ("framework/run/run.py", "framework/task/spec.py", "core/game.py", "bodies/unitree_g1/body.toml",
                  "renderers/x.py", "tools/generate.py", "tools/gen_package.py", "tools/sportlib.py",
                  "sports/_kit/aero.py", "tools/ci/runner/unit.sh", "tools/ci/testmap.py", "tools/golden.py",
                  "weird/new/thing.py", "requirements.txt"):
            with self.subTest(p):
                self.assertEqual(sel("unit", p), "all")

    def test_prose_runs_nothing(self):
        self.assertEqual(sel("unit", "docs/x.md", "sports/drone/README.md", "players/README.md"), [])

    def test_a_sport_runs_its_tasks_and_what_reads_sports(self):
        got = sel("unit", "sports/drone/plugin.py")
        self.assertIn(task_of("drone"), got)
        self.assertNotIn(task_of("badminton_g1"), got)
        self.assertNotIn(task_of("soccer_ssl"), got)
        self.assertIn("framework/task/tests/test_task.py", got)        # it reads every sport (sportlib)
        self.assertIn("tools/tests/test_generate.py", got)
        # soccer_hsl and soccer_ssl are different sports: tasks/soccer_hsl-* only for soccer_hsl
        got = sel("unit", "sports/soccer_hsl/plugin.py")
        self.assertIn(task_of("soccer_hsl"), got)
        self.assertNotIn(task_of("soccer_ssl"), got)

    def test_a_generated_task_runs_its_check(self):
        tid = task_of("drone").split()[1]
        self.assertIn(task_of("drone"), sel("unit", tid + "taskspec.json"))
        got = sel("unit", "framework/task/plugin_facts/drone.json")       # generated: not framework/ (shared)
        self.assertNotEqual(got, "all")
        self.assertIn("framework/task/tests/test_task.py", got)

    def test_a_tool_runs_its_tests_only(self):
        got = sel("unit", "players/harnesses/seat_session.py")
        self.assertIn("players/harnesses/test_seat_session.py", got)
        self.assertNotIn("framework/task/tests/test_task.py", got)
        self.assertFalse([t for t in got if t.startswith(PP + " ")])
        got = sel("unit", "tools/olympiad/run_duel.sh")                 # named in test_model_lock.py's RUNNERS
        self.assertIn("tools/olympiad/test_model_lock.py", got)
        self.assertNotIn("framework/task/tests/test_task.py", got)
        self.assertIn("tools/tests/test_check.py", sel("unit", "tools/check.py"))

    def test_a_test_runs_itself(self):
        self.assertIn("tools/tests/test_golden.py", sel("unit", "tools/tests/test_golden.py"))


class SelectCore(unittest.TestCase):
    def test_core_triggers(self):
        for p in ("core/game.py", "bodies/servo.py", "renderers/x.py",
                  "tools/images/olympiad/Dockerfile", "sports/badminton_g1/Dockerfile", "uv.lock", "requirements.txt",
                  "tools/ci/runner/core_tests.sh", "tools/ci/run_test_funcs.py", "tools/ci/runner/test_seconds.toml",
                  "weird/new/thing.py", "sports/foo.py"):
            with self.subTest(p):
                self.assertEqual(sel("core", p), "all")

    def test_core_tests_and_the_ci_itself(self):
        """a change of core/tests/ runs the core tests that read it; the CI's other files only the core job's canary"""
        got = sel("core", "core/tests/test_core.py")
        self.assertIn("core/tests/test_core.py", got)
        self.assertIn("core/tests/test_draws.py", got)                  # imports test_core
        self.assertNotIn("core/tests/test_world_cpu.py", got)
        for p in (".github/workflows/fw-ci.yml", ".github/workflows/fw-ci-jobs.yml", "tools/ci/scope.py",
                  "tools/ci/testmap.py", "tools/ci/runner/unit.sh"):
            with self.subTest(p):
                self.assertEqual(sel("core", p), list(testmap.CORE_CANARY))

    def test_other_changes_run_the_core_tests_that_name_them(self):
        self.assertEqual(sel("core", "sports/drone/plugin.py"), ["core/tests/test_package.py"])   # every sport
        self.assertIn("core/tests/test_pkg1.py", sel("core", "players/adapters.toml"))
        self.assertEqual(sel("core", "tools/olympiad/run_round.py"), [])
        self.assertEqual(sel("core", "players/harnesses/zcode_think.py"), [])
        self.assertEqual(sel("core", "docs/a.md"), [])
        self.assertNotEqual(sel("core", "framework/run/run.py"), "all")  # framework: the unit tests, not the image


class Analysis(unittest.TestCase):
    """file_facts / test_deps on a throwaway repository."""

    FILES = {
        "tools/sportlib.py": 'from pathlib import Path\nREPO = Path(__file__).parents[1]\nSPORTS = REPO / "sports"\n',
        "tools/olympiad/helper.py": "import sportlib\n",
        "tools/olympiad/run_x.sh": "echo\n",
        "tools/olympiad/other.py": "X = 1\n",
        "tools/olympiad/test_a.py": (
            'import sys\nfrom pathlib import Path\nROOT = Path(__file__).parents[2]\n'
            'sys.path.insert(0, str(ROOT / "tools"))\nimport helper\n'
            'P = ROOT / "players" / "players.toml"\nfor f in ("run_x.sh",):\n    pass\n'),
        "tools/olympiad/test_b.py": (
            'from pathlib import Path\nROOT = Path(__file__).parents[2]\n'
            'def f(n):\n    return ROOT / "tools" / "olympiad" / n\n'),
        "tools/test_c.py": 'from pathlib import Path\nD = Path("x") / "players"\nfor p in D.glob("*.toml"):\n    pass\n',
        "tools/test_d.py": 'import plugin\nPath = None\nx = Path("sports")\n',
        "players/players.toml": "",
        "players/adapters.toml": "",
        "players/x.py": "",
        "sports/a/plugin.py": "",
        "sports/a/sim/ball.py": "",
        "sports/b/plugin.py": "import ball\n",
        "sports/b/ball.py": "",
    }

    @classmethod
    def setUpClass(cls):
        cls.d = Path(tempfile.mkdtemp())
        for p, t in cls.FILES.items():
            (cls.d / p).parent.mkdir(parents=True, exist_ok=True)
            (cls.d / p).write_text(t)
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}
        for a in (["init", "-q"], ["add", "-A"]):
            subprocess.run(["git", "-C", str(cls.d), *a], check=True, capture_output=True, env=env)
        cls.old = testmap.ROOT
        testmap.ROOT = cls.d
        cls.clear()

    @classmethod
    def tearDownClass(cls):
        testmap.ROOT = cls.old
        cls.clear()
        __import__("shutil").rmtree(cls.d, ignore_errors=True)

    @staticmethod
    def clear():
        for f in (testmap.repo_files, testmap.module_index, testmap.file_facts, testmap.file_deps,
                  testmap.core_deps):
            f.cache_clear()

    def test_imports_paths_and_names(self):
        deps = testmap.file_deps("tools/olympiad/test_a.py")
        self.assertIn("tools/olympiad/helper.py", deps)        # import helper: found from the file's directory
        self.assertIn("tools/sportlib.py", deps)               # import sportlib (sys.path ROOT / "tools"): a parent
        self.assertIn("sports/", deps)                         # sportlib's SPORTS = REPO / "sports": every sport
        self.assertIn("players/players.toml", deps)            # ROOT / "players" / "players.toml"
        self.assertIn("tools/olympiad/run_x.sh", deps)         # the file name "run_x.sh"
        self.assertNotIn("tools/", deps)                       # ROOT / "tools" on sys.path: not all of tools/
        self.assertNotIn("players/", deps)
        self.assertNotIn("tools/olympiad/other.py", deps)

    def test_a_variable_below_a_directory_names_all_of_it(self):
        self.assertIn("tools/olympiad/", testmap.file_deps("tools/olympiad/test_b.py"))

    def test_a_listed_directory_counts_whole(self):
        _, refs = testmap.file_facts("tools/test_c.py")
        self.assertIn("players/", refs)

    def test_names_of_sport_modules(self):
        deps = testmap.file_deps("tools/test_d.py")
        self.assertNotIn("sports/a/plugin.py", deps)          # `import plugin` outside a sport: not every sport's
        self.assertIn("sports/", deps)                         # ... but Path("sports") is every sport
        self.assertIn("sports/b/ball.py", testmap.file_deps("sports/b/plugin.py"))     # its own sport's module
        self.assertNotIn("sports/a/sim/ball.py", testmap.file_deps("sports/b/plugin.py"))

    def test_hit(self):
        deps = frozenset({"sports/", "tools/x.py"})
        self.assertTrue(testmap._hit(deps, "sports/a/plugin.py"))
        self.assertTrue(testmap._hit(deps, "tasks/a-duel-standard/taskspec.json"))
        self.assertFalse(testmap._hit(deps, "tools/y.py"))
        deps = frozenset({"tasks/a-duel-standard/", "sports/a/"})
        self.assertTrue(testmap._hit(deps, "sports/a/sim/ball.py"))
        self.assertFalse(testmap._hit(deps, "sports/ab/plugin.py"))
        self.assertFalse(testmap._hit(frozenset({"tasks/a-duel-standard/"}), "sports/ab/plugin.py"))
        self.assertTrue(testmap._hit(frozenset({"tasks/a-duel-standard/"}), "sports/a/plugin.py"))


class StaticScope(unittest.TestCase):
    def st(self, *paths):
        return scope.scope([(p, None, None) for p in paths], tests=False)["static"]

    def test_sports_only(self):
        self.assertEqual(self.st("sports/drone/plugin.py", "sports/soccer_ssl/sim/ball.py"), ["drone", "soccer_ssl"])
        self.assertEqual(self.st("sports/drone/README.md", "tasks/drone-race-standard/instruction.md"), ["drone"])
        self.assertEqual(self.st("framework/task/plugin_facts/drone.json"), ["drone"])
        self.assertEqual(self.st("sports/drone/sport.toml", "tasks/dataset.toml"), ["drone"])    # a new task listed

    def test_repository_prose_only(self):
        self.assertEqual(self.st("docs/a.md", "README.md", "LICENSE"), [])

    def test_everything_else_is_all(self):
        for p in ("core/README.md", "tools/check.py", "players/x.py", "tasks/STALE", "sports/_kit/aero.py",
                  "framework/task/spec.py", ".github/workflows/fw-nightly.yml", "tools/ci/check-task-fields.sh"):
            with self.subTest(p):
                self.assertEqual(self.st("sports/drone/plugin.py", p), "all")


class AlreadyTested(unittest.TestCase):
    """already_tested.py on a throwaway repository: main, a PR branch, merges."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}
        self.g = lambda *a: subprocess.run(["git", "-C", str(self.d), *a], check=True, capture_output=True, text=True,
                                           env=env).stdout.strip()
        self.g("init", "-q", "-b", "main")
        self.write("a", "1")
        self.main0 = self.commit("m0")
        self.g("checkout", "-q", "-b", "pr")
        self.write("b", "2")
        self.head = self.commit("pr1")
        self.g("checkout", "-q", "main")
        self.old = already_tested.ROOT
        already_tested.ROOT = self.d
        self.addCleanup(lambda: setattr(already_tested, "ROOT", self.old))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.d, ignore_errors=True))

    def write(self, f, t):
        (self.d / f).write_text(t)

    def commit(self, m):
        self.g("add", "-A")
        self.g("commit", "-qm", m)
        return self.g("rev-parse", "HEAD")

    def merge(self):
        self.g("merge", "-q", "--no-ff", "-m", "merge", "pr")
        return self.g("rev-parse", "HEAD")

    @staticmethod
    def fake(conclusions, run_head=None, jobs=None):
        def get(path, token):
            if "/jobs" in path:
                return {"jobs": [{"name": n, "conclusion": c} for n, c in (jobs or {"ci / required": "success"}).items()]}
            return {"workflow_runs": [{"id": 7 + i, "head_sha": run_head, "event": "pull_request", "conclusion": c}
                                      for i, c in enumerate(conclusions)]}
        return get

    def test_merge_of_an_up_to_date_head_with_a_passed_run(self):
        m = self.merge()
        r = already_tested.check(self.main0, m, "o/r", "tok", self.fake(["success"], self.head))
        self.assertTrue(r["tested"], r)
        self.assertEqual((r["pr_head"], r["run"]), (self.head, 7))

    def test_no_passed_run(self):
        m = self.merge()
        for conc, jobs in ((["failure"], None), ([], None),
                           (["success"], {"ci / required": "failure"}),
                           (["success"], {"ci / static": "success"})):
            with self.subTest(conc=conc, jobs=jobs):
                r = already_tested.check(self.main0, m, "o/r", "tok", self.fake(conc, self.head, jobs))
                self.assertFalse(r["tested"], r)
        r = already_tested.check(self.main0, m, "o/r", "tok", self.fake(["success"], "f" * 40))   # another head
        self.assertFalse(r["tested"])
        r = already_tested.check(self.main0, m, "", "", self.fake(["success"], self.head))       # no token
        self.assertFalse(r["tested"])

    def test_head_behind_main_is_not_tested(self):
        self.write("c", "3")                       # main moved on after the PR branched: the merge tree is new
        self.commit("m1")
        before = self.g("rev-parse", "HEAD")
        m = self.merge()
        r = already_tested.check(before, m, "o/r", "tok", self.fake(["success"], self.head))
        self.assertFalse(r["tested"])
        self.assertIn("did not contain main", r["why"])

    def test_not_a_merge_or_another_before(self):
        self.write("c", "3")
        c = self.commit("direct push")
        self.assertFalse(already_tested.check(self.main0, c, "o/r", "tok", self.fake(["success"], self.head))["tested"])
        self.g("reset", "-q", "--hard", self.main0)
        m = self.merge()
        for before in ("0" * 40, "", self.head):
            with self.subTest(before=before):
                r = already_tested.check(before, m, "o/r", "tok", self.fake(["success"], self.head))
                self.assertFalse(r["tested"], r)

    def test_merge_with_another_tree(self):
        self.g("merge", "-q", "--no-ff", "--no-commit", "pr")
        self.write("evil", "x")                  # an amended merge: its tree is not the head's
        m = self.commit("merge + extra")
        r = already_tested.check(self.main0, m, "o/r", "tok", self.fake(["success"], self.head))
        self.assertFalse(r["tested"])
        self.assertIn("differs", r["why"])


if __name__ == "__main__":
    unittest.main()
