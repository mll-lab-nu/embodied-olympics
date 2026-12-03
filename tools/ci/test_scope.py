#!/usr/bin/env python3
"""Unit tests of tools/ci/scope.py (the CI scope classifier): python3.11+ tools/ci/test_scope.py"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scope  # noqa: E402

TOML = '''[sport]
title = "Beach volleyball"            # a comment
summary = "two robots a side"
image = "eai-olympiad:0.1.0"

[[deviations]]
rule = "6.3"
text = "one set to 15"

[spec]
net_height_m = 1.60

[golden]
case_timeout_s = 900
'''


def run(changes):
    return scope.scope([(p, o, n) for p, o, n in changes])


class Classify(unittest.TestCase):
    def cls(self, path, old=None, new=None):
        return scope.classify(path, old, new)[:2]

    def test_shared_paths_are_all(self):
        for p in ("core/game.py", "bodies/unitree_g1/body.toml", "sports/_kit/aero.py", "renderers/mujoco/r.py",
                  "tools/golden.py", "tools/sportlib.py", "tools/docker_limits.py", "tools/ci/runner/golden.sh",
                  "tools/ci/runner/requirements.txt", "tools/images/digests.json",
                  "tools/images/olympiad/Dockerfile", "framework/skilleval/inloop.py",
                  "players/metering/think_proxy.py", "tools/olympiad/broadcast/broadcast_log.py",
                  ".github/workflows/fw-ci.yml", "tools/ci/scope.py", "uv.lock", "pyproject.toml",
                  "tools/pilots/x/requirements.txt", "sports/foo.py", "weird/new/thing.py", "Makefile"):
            with self.subTest(p):
                self.assertEqual(self.cls(p)[0], "all")

    def test_sport_code(self):
        for p in ("sports/badminton_g1/plugin.py", "sports/soccer_hsl/sim/ball.py",
                  "sports/badminton_g1/golden/c1/expected.json", "sports/badminton_g1/presentation/scene.glb",
                  "sports/badminton_g1/tests/test_x.py"):
            with self.subTest(p):
                self.assertEqual(self.cls(p), ("sport", p.split("/")[1]))

    def test_code_without_golden(self):
        for p in ("players/harnesses/zcode_think.py", "framework/backends/harbor.py",
                  "tools/ci/check-pr-scope.sh", "competitions/x.py", "eo", ".github/workflows/fw-nightly.yml",
                  ".gitignore"):
            with self.subTest(p):
                self.assertEqual(self.cls(p)[0], "code")

    def test_generator(self):
        for p in ("framework/task/instruction.py", "framework/task/spec.py", "tools/generate.py",
                  "tools/gen_package.py"):
            with self.subTest(p):
                self.assertEqual(self.cls(p)[0], "generator")

    def test_text(self):
        for p in ("README.md", "docs/ARCHITECTURE.md", "docs/img/a.png", "LICENSE", "core/README.md",
                  "sports/badminton_g1/README.md", "sports/badminton_g1/RULES.md", "players/README.md"):
            with self.subTest(p):
                self.assertEqual(self.cls(p)[0], "text")

    def test_helper_dirs_under_sports_are_no_sport(self):
        # sports/_kit_offline/, sports/_retest_templates/ (any sports/_*/): no sport.toml, so never a sport (a sport
        # here made static run `tools/generate.py check _retest_templates`, which crashed: integration run 42193287913)
        for p in ("sports/_retest_templates/baseball_g1.toml", "sports/_kit_offline/throwing/boss.py",
                  "sports/_new_helper/x.py"):
            with self.subTest(p):
                self.assertEqual(self.cls(p), ("all", None))
        self.assertEqual(self.cls("sports/_kit_offline/README.md"), ("text", None))
        r = run([("sports/_retest_templates/baseball_g1.toml", "a = 1\n", "a = 2\n"),
                 ("sports/_kit_offline/README.md", None, None)])
        self.assertEqual((r["golden"], r["static"]), ("all", "all"))
        self.assertEqual(scope.static_scope([("sports/_kit_offline/README.md", "text", None, "prose")]), "all")

    def test_generated(self):
        self.assertEqual(self.cls("tasks/soccer_hsl-match-standard/instruction.md"), ("generated", "soccer_hsl"))
        self.assertEqual(self.cls("tasks/dataset.toml"), ("generated", None))
        self.assertEqual(self.cls("framework/task/plugin_facts/racing_full.json"), ("generated", "racing_full"))
        self.assertEqual(scope.generated_sport("tasks/drone-duel-x/taskspec.json"), "drone")
        self.assertIsNone(scope.generated_sport("framework/task/instruction.py"))


class Toml(unittest.TestCase):
    P = "sports/beachvolleyball/sport.toml"

    def test_prose_and_comment_changes_are_text(self):
        for new in (TOML.replace("one set to 15", "one set to 15 points"),
                    TOML.replace("two robots a side", "two G1s a side"),
                    TOML.replace("# a comment", "# another comment"),
                    TOML.replace('rule = "6.3"', 'rule = "6.3"\nnote = "new note"')):
            with self.subTest(new=new[:60]):
                self.assertEqual(scope.classify(self.P, TOML, new)[:2], ("text", "beachvolleyball"))

    def test_non_prose_changes_are_sport_code(self):
        for new in (TOML.replace("1.60", "1.62"), TOML.replace("900", "1200"),
                    TOML.replace('rule = "6.3"', 'rule = "6.4"'),                 # not a prose key
                    TOML.replace("eai-olympiad:0.1.0", "eai-olympiad:0.1.1"),
                    TOML + "\n[extra]\nx = 1\n"):
            with self.subTest(new=new[-60:]):
                self.assertEqual(scope.classify(self.P, TOML, new)[:2], ("sport", "beachvolleyball"))

    def test_added_deleted_unparsable(self):
        self.assertEqual(scope.classify(self.P, None, TOML)[0], "sport")
        self.assertEqual(scope.classify(self.P, TOML, None)[0], "sport")
        self.assertEqual(scope.classify(self.P, TOML, TOML + "[[[")[0], "sport")

    def test_prose_key_holding_a_table_is_compared(self):
        old, new = "[notes]\nx = 1\n", "[notes]\nx = 2\n"
        self.assertEqual(scope.classify(self.P, old, new)[0], "sport")

    def test_seat_toolkit_toml(self):
        p = "sports/badminton_g1/seat/toolkit.toml"
        self.assertEqual(scope.classify(p, 'a = 1\ndescription = "x"\n', 'a = 1\ndescription = "y"\n')[0], "text")
        self.assertEqual(scope.classify(p, "a = 1\n", "a = 2\n")[0], "sport")


class Scope(unittest.TestCase):
    def test_combinations(self):
        r = run([("docs/a.md", None, None), ("README.md", None, None)])
        self.assertEqual((r["text_only"], r["golden"]), (True, []))
        r = run([("docs/a.md", None, None), ("tasks/badminton_g1-x/instruction.md", None, None)])
        self.assertEqual((r["text_only"], r["golden"]), (True, []))
        r = run([("framework/task/instruction.py", None, None), ("tasks/badminton_g1-x/instruction.md", None, None)])
        self.assertEqual((r["text_only"], r["golden"], r["smoke"]), (False, [], "all"))
        r = run([("players/harnesses/zcode_think.py", None, None)])
        self.assertEqual((r["text_only"], r["golden"], r["smoke"]), (False, [], []))
        r = run([("sports/badminton_g1/plugin.py", None, None), ("sports/javelin/sim.py", None, None),
                 ("framework/x.py", None, None)])
        self.assertEqual((r["text_only"], r["golden"], r["smoke"]),
                         (False, ["badminton_g1", "javelin"], ["badminton_g1", "javelin"]))
        r = run([("sports/badminton_g1/plugin.py", None, None), ("core/game.py", None, None)])
        self.assertEqual((r["text_only"], r["golden"], r["smoke"]), (False, "all", "all"))
        r = run([("sports/soccer_hsl/plugin.py", None, None)])
        self.assertEqual((r["golden"], r["smoke"]), (["soccer_hsl"], ["soccer_hsl"]))
        r = run([])
        self.assertEqual((r["text_only"], r["golden"]), (True, []))
        self.assertEqual(len(r["reasons"]), 0)

    def test_tiers(self):
        """docs: static only; code: no world; sport: the sport's own tests and goldens (long cases deferred); shared:
        the representative golden subset, no sport tests (the full run has them)"""
        def t(*paths):
            r = run([(p, None, None) for p in paths])
            return r["tier"], r["golden_mode"], r["sport_tests"]
        self.assertEqual(t("docs/a.md", "README.md"), ("docs", "pr", []))
        self.assertEqual(t("mkdocs.yml", ".github/ISSUE_TEMPLATE/bug.yml"), ("docs", "pr", []))
        self.assertEqual(t("players/harnesses/zcode_think.py"), ("code", "pr", []))
        self.assertEqual(t("tools/generate.py"), ("code", "pr", []))
        self.assertEqual(t("sports/javelin/plugin.py", "docs/a.md"), ("sport", "pr", ["javelin"]))
        self.assertEqual(t("sports/javelin/plugin.py", "core/game.py"), ("shared", "rep", []))
        self.assertEqual(t(".github/workflows/fw-full.yml"), ("shared", "rep", []))
        self.assertEqual(t("tools/ci/runner/tiers.py"), ("shared", "rep", []))


class SeatSmokePlan(unittest.TestCase):
    """tools/ci/world_smoke.py seat_smoke_plan: the seat section of a generated player Dockerfile."""

    def test_plan(self):
        import world_smoke
        df = """FROM python:3.12
COPY game /usr/local/bin/game
# sport.toml [seat] / [seat.low]: the player image's extras for this task
COPY seat_files/opt/robot/lib/t1_sim.py /opt/robot/lib/t1_sim.py
COPY seat_files/opt/robot/toolkit.toml /opt/robot/toolkit.toml
RUN pip install --no-cache-dir mujoco==3.3.7 && pip check
RUN python -c "import t1_sim; t1_sim.T1Sim().step([0] * 12, 1)"
# package 1 (fully open practice)
RUN python -c "import ro_practice"
"""
        copies, runs = world_smoke.seat_smoke_plan(df)
        self.assertEqual(copies, ["/opt/robot/lib/t1_sim.py", "/opt/robot/toolkit.toml"])
        self.assertEqual(runs, ['python -c "import t1_sim; t1_sim.T1Sim().step([0] * 12, 1)"'])
        self.assertEqual(world_smoke.seat_smoke_plan("FROM x\nRUN python -c 1\n"), ([], []))


class Git(unittest.TestCase):
    """main() on a throwaway repository: base..head, a missing base, --github-output."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}
        self.g = lambda *a: subprocess.run(["git", "-C", str(self.d), *a], check=True, capture_output=True, text=True,
                                           env=env).stdout.strip()
        self.g("init", "-q")
        (self.d / "sports" / "badminton_g1").mkdir(parents=True)
        (self.d / "sports" / "badminton_g1" / "sport.toml").write_text(TOML)
        self.g("add", "-A")
        self.g("commit", "-qm", "a")
        self.base = self.g("rev-parse", "HEAD")
        self.old_root = scope.ROOT
        scope.ROOT = self.d
        self.addCleanup(lambda: setattr(scope, "ROOT", self.old_root))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.d, ignore_errors=True))

    def commit(self, text):
        (self.d / "sports" / "badminton_g1" / "sport.toml").write_text(text)
        self.g("commit", "-qam", "b")
        return self.g("rev-parse", "HEAD")

    def test_prose_then_code(self):
        head = self.commit(TOML.replace("one set to 15", "one set to fifteen"))
        r = scope.scope(scope.git_changes(self.base, head))
        self.assertEqual((r["text_only"], r["golden"]), (True, []))
        head2 = self.commit(TOML.replace("1.60", "1.7"))
        r = scope.scope(scope.git_changes(self.base, head2))
        self.assertEqual((r["text_only"], r["golden"]), (False, ["badminton_g1"]))
        out = self.d / "gh_out"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            scope.main([self.base, head2, "--github-output", str(out)])
        lines = out.read_text().splitlines()
        self.assertEqual(lines[:6], ["text_only=false", "golden=badminton_g1", "golden_any=true",
                                     "smoke=badminton_g1", "smoke_any=true", "static=badminton_g1"])
        got = dict(x.split("=", 1) for x in lines)
        unit = json.loads(got["unit_tests"])                 # tools/ci/testmap.py: badminton_g1's tasks only
        self.assertIn("tools/olympiad/test_program_play.py tasks/badminton_g1-duel-engineer-standard/", unit)
        self.assertFalse([t for t in unit if " tasks/" in t and " tasks/badminton_g1-" not in t])
        self.assertEqual((got["unit_any"], got["core_tests"], got["core_any"], got["tested"]),
                         ("true", '["core/tests/test_package.py"]', "true", "false"))

    def test_missing_or_zero_base_is_all(self):
        out = self.d / "gh_out"
        for base in ("0" * 40, "", "1234567890abcdef1234567890abcdef12345678"):
            with self.subTest(base=base):
                out.unlink(missing_ok=True)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    scope.main([base, "HEAD", "--github-output", str(out)])
                self.assertEqual(out.read_text(), "text_only=false\ngolden=all\ngolden_any=true\nsmoke=all\n"
                                              "smoke_any=true\nstatic=all\nunit_tests=\"all\"\nunit_any=true\n"
                                              "core_tests=\"all\"\ncore_any=true\ntested=false\n"
                                              "tier=full\ngolden_mode=full\nsport_tests=all\nsport_tests_any=true\n")

    def test_already_tested_runs_nothing(self):
        out = self.d / "gh_out"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            scope.main([self.base, "HEAD", "--tested", "tree of PR head x, fw-ci run 1", "--github-output", str(out)])
        self.assertEqual(out.read_text(), "text_only=false\ngolden=\ngolden_any=false\nsmoke=\nsmoke_any=false\n"
                                          "static=none\nunit_tests=[]\nunit_any=false\ncore_tests=[]\ncore_any=false\n"
                                          "tested=true\ntier=none\ngolden_mode=pr\nsport_tests=\n"
                                          "sport_tests_any=false\n")

    def test_full_label_runs_everything(self):
        out = self.d / "gh_out"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            scope.main([self.base, "HEAD", "--full", "label full-ci", "--github-output", str(out)])
        got = dict(x.split("=", 1) for x in out.read_text().splitlines())
        self.assertEqual((got["tier"], got["golden"], got["golden_mode"], got["sport_tests"], got["static"]),
                         ("full", "all", "full", "all", "all"))


if __name__ == "__main__":
    unittest.main()
