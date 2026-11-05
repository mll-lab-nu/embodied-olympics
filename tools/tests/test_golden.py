#!/usr/bin/env python3
"""Unit tests of tools/golden.py record (no docker, no simulator: the two in-image stages are faked):
python3.11+ tools/tests/test_golden.py"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import golden  # noqa: E402
import sportlib  # noqa: E402

DECL = {
    "sport": {"image": "fixture:latest"},
    "formats": {
        "match": {"seats": ["A"], "opponent": True, "levels": [1, 2, 3]},     # L3 a warm-up level (not official)
        "scripted": {"seats": ["A"], "opponent": True},                     # no own levels: the plugin decides
        "duel": {"seats": ["A", "B"], "first": ["A", "B"]},
        "solo": {"seats": ["A"], "success": {"score_at_least": 1}},
        "batting": {"seats": ["A"], "levels": [2, 1]},                        # graded, no scripted opponent
    },
    "official": {"levels": [1, 2]},
}
LIVE = {"scores": {"A": 3, "opponent": 1}, "winner": "A", "k": 20, "digest": "ab" * 32}


class FakeDocker:
    """The two in-image stages of record(): the recording (writes episode.jsonl, prints the live result; keeps the
    MatchConfig it was given) and the fresh-process replay (writes replay_check.json)."""

    def __init__(self, replay_ok=True, replay_sha=None, plugin_levels=(1, 2, 3)):
        self.cfg, self.replay_ok, self.replay_sha, self.plugin_levels = None, replay_ok, replay_sha, plugin_levels

    def __call__(self, sport, sim, case, cmd, name):
        case = Path(case)
        if cmd == "python3 /ep/record.py":
            src = (case / "record.py").read_text()
            compile(src, "record.py", "exec")         # the script the image runs is valid python
            line = next(x for x in src.splitlines() if x.startswith("cfg = MatchConfig.from_json("))
            self.cfg = ast.literal_eval(line[len("cfg = MatchConfig.from_json("):-1])
            if self.cfg.get("level") is not None and self.cfg["level"] not in self.plugin_levels:   # the plugin
                return subprocess.CompletedProcess(cmd, 1, "", "ValueError: opponent level must be one of [1, 2, 3]")
            (case / "episode.jsonl").write_text(json.dumps({"header": {"config": self.cfg}}) + "\n")
            return subprocess.CompletedProcess(cmd, 0, json.dumps(LIVE) + "\n", "")
        if not self.replay_ok:
            return subprocess.CompletedProcess(cmd, 1, "", "Traceback: boom")
        got = {"state_sha": self.replay_sha or LIVE["digest"], "scores": LIVE["scores"], "winner": LIVE["winner"],
               "k": LIVE["k"]}
        (case / "replay_check.json").write_text(json.dumps(got))
        return subprocess.CompletedProcess(cmd, 0, "", "")


class Record(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        sports = Path(self.tmp.name) / "sports"
        for p in (mock.patch.object(sportlib, "SPORTS", sports),
                  mock.patch.object(sportlib, "decl", lambda sport: DECL),
                  mock.patch.object(sportlib, "assemble_sim", lambda sport, dst: Path(dst))):
            p.start()
            self.addCleanup(p.stop)
        self.sports = sports

    def run_record(self, *args, fake=None, **kw):
        fake = fake or FakeDocker()
        with mock.patch.object(golden, "docker", fake):
            return golden.record("fixture", *args, **kw), fake

    def test_opponent_level_in_config_and_expected(self):
        exp, fake = self.run_record("match-L3-s7", "match", 7, "A", "low", "", opponent_level=3)
        self.assertEqual(fake.cfg["level"], 3)                 # MatchConfig.level = the scripted opponent's level
        self.assertEqual(fake.cfg["action_level"], "low")
        case = self.sports / "fixture" / "golden" / "match-L3-s7"
        on_disk = json.loads((case / "expected.json").read_text())
        self.assertEqual(on_disk, exp)
        self.assertEqual(set(on_disk["expect"]), set(golden.KEYS))   # the format replay_case reads
        self.assertEqual(on_disk["expect"]["state_sha"], LIVE["digest"])
        self.assertIn("'level': 3", on_disk["source"])
        header = json.loads((case / "episode.jsonl").read_text().splitlines()[0])
        self.assertEqual(header["header"]["config"]["level"], 3)    # the replay reads the level from the episode

    def test_without_opponent_level_unchanged(self):
        """No --opponent-level: the configuration has no level (the sport's default opponent), as before."""
        exp, fake = self.run_record("duel-s1-A", "duel", 1, "A", "high", "")
        self.assertNotIn("level", fake.cfg)
        self.assertEqual(fake.cfg["seats"], ["A", "B"])
        self.assertNotIn("'level'", exp["source"])

    def test_levels_accepted(self):
        self.assertEqual(golden.opponent_levels(DECL, "match"), [1, 2, 3])     # warm-up L3 included
        self.assertIsNone(golden.opponent_levels(DECL, "scripted"))         # every level the plugin plays
        self.assertEqual(golden.opponent_levels(DECL, "batting"), [1, 2])     # a graded format's own levels
        self.assertEqual(golden.opponent_levels(DECL, "duel"), [])
        self.assertEqual(golden.opponent_levels(DECL, "solo"), [])

    def test_undeclared_level_refused(self):
        for fmt, lv in (("match", 4), ("duel", 1), ("solo", 1)):
            with self.subTest(fmt=fmt, level=lv), self.assertRaises(SystemExit):
                self.run_record("x", fmt, 1, "A", "high", "", opponent_level=lv)
        self.assertFalse((self.sports / "fixture" / "golden" / "x").exists())   # refused before anything is written

    def test_warmup_level_without_format_levels(self):
        """curling-4: [formats.match] has no own levels, [official] levels = [2, 3], level 1 a playable warm-up
        level: --opponent-level 1 records (a note on stderr); a level the plugin does not play fails in the image
        and leaves no case behind."""
        decl = {**DECL, "official": {"levels": [2, 3]}}
        with mock.patch.object(sportlib, "decl", lambda sport: decl), mock.patch("sys.stderr") as err:
            exp, fake = self.run_record("match-L1-s7101", "scripted", 7101, "A", "low", "", opponent_level=1)
            self.assertEqual(fake.cfg["level"], 1)
            self.assertIn("'level': 1", exp["source"])
            self.assertIn("warm-up", "".join(str(c) for c in err.write.call_args_list))
            exp, fake = self.run_record("match-L3-s7303", "scripted", 7303, "A", "low", "", opponent_level=3)
            self.assertEqual(fake.cfg["level"], 3)                            # an official level
            with self.assertRaises(SystemExit) as e:
                self.run_record("match-L9", "scripted", 1, "A", "low", "", opponent_level=9)
            self.assertIn("opponent level must be one of", str(e.exception))
        self.assertTrue((self.sports / "fixture" / "golden" / "match-L1-s7101" / "expected.json").exists())
        self.assertFalse((self.sports / "fixture" / "golden" / "match-L9").exists())

    def test_level_below_one_refused(self):
        for lv in (0, -1):
            with self.subTest(level=lv), self.assertRaises(SystemExit):
                self.run_record("x", "scripted", 1, "A", "low", "", opponent_level=lv)

    def test_replay_failure_and_disagreement(self):
        with self.assertRaises(SystemExit) as e:
            self.run_record("c1", "match", 1, "A", "low", "", opponent_level=1, fake=FakeDocker(replay_ok=False))
        self.assertIn("replay failed", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            self.run_record("c2", "match", 1, "A", "low", "", opponent_level=1, fake=FakeDocker(replay_sha="cd" * 32))
        self.assertIn("disagrees", str(e.exception))
        self.assertFalse((self.sports / "fixture" / "golden" / "c2" / "expected.json").exists())

    def test_cli(self):
        seen = {}

        def fake_record(*a):
            seen["args"] = a
            return {}
        with mock.patch.object(golden, "record", fake_record), mock.patch("builtins.print"):
            golden.main(["record", "fixture", "c", "--format", "match", "--seed", "7", "--level", "low",
                         "--opponent-level", "2"])
            self.assertEqual(seen["args"], ("fixture", "c", "match", 7, "A", "low", "", 2, None))
            golden.main(["record", "fixture", "c", "--action-level", "low"])
            self.assertEqual(seen["args"], ("fixture", "c", "duel", 1, "A", "low", "", None, None))
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                golden.main(["record", "fixture", "c", "--level", "3"])          # old habit: refused by argparse


class HangingPopen:
    """A docker client whose container never finishes (communicate times out until the container is gone)."""
    instances = []

    def __init__(self, argv, **kw):
        self.argv, self.killed, self.returncode = argv, False, None
        HangingPopen.instances.append(self)

    def communicate(self, timeout=None):
        if self.killed:
            return "", ""
        raise subprocess.TimeoutExpired(self.argv, timeout)

    def kill(self):
        self.killed, self.returncode = True, -9


class CaseTimeout(unittest.TestCase):
    """replay_case: a replay past the case timeout stops and removes its own container by name, reports
    {"ok": false, "error": "timeout"}; replay goes on with the next case."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        for c in ("a", "b"):
            d = self.tmp / "golden" / c
            d.mkdir(parents=True)
            (d / "episode.jsonl").write_text("{}\n")
            (d / "expected.json").write_text(json.dumps({"expect": {"state_sha": "x", "scores": {}, "winner": None,
                                                                    "k": 1}}))
        HangingPopen.instances = []
        self.calls = []
        for p in (mock.patch.object(sportlib, "decl", lambda sport: {"golden": {"case_timeout_s": 0.01}}),
                  mock.patch.object(sportlib, "image", lambda sport: "fixture:latest"),
                  mock.patch.object(golden.subprocess, "Popen", HangingPopen),
                  mock.patch.object(golden.subprocess, "run",
                                    lambda argv, **kw: self.calls.append(argv) or subprocess.CompletedProcess(argv, 0)),
                  mock.patch.dict(golden.os.environ, {"RO_CI_TAG": "ci42-1"})):
            p.start()
            self.addCleanup(p.stop)
        golden.os.environ.pop("RO_GOLDEN_CASE_TIMEOUT_S", None)

    def test_timeout_removes_the_container(self):
        res = [golden.replay_case("fixture", self.tmp, self.tmp / "golden" / c, self.tmp / "work") for c in "ab"]
        self.assertEqual([(r["case"], r["ok"], r["error"]) for r in res], [("a", False, "timeout"),
                                                                           ("b", False, "timeout")])
        names = [p.argv[p.argv.index("--name") + 1] for p in HangingPopen.instances]
        self.assertEqual(len(names), 2)
        self.assertTrue(all(n.startswith("golden-ci42-1-fixture-") for n in names), names)
        self.assertTrue(all(p.killed for p in HangingPopen.instances))         # the client too
        for n in names:                                                          # by exact name, stop then rm -f
            self.assertIn(["docker", "stop", "-t", "5", n], self.calls)
            self.assertIn(["docker", "rm", "-f", n], self.calls)
        self.assertFalse(any("ps" in c or "prune" in c for c in self.calls))   # never anyone else's containers

    def test_timeout_setting(self):
        self.assertEqual(golden.case_timeout("fixture"), 0.01)
        with mock.patch.object(sportlib, "decl", lambda sport: {}):
            self.assertEqual(golden.case_timeout("fixture"), 900)
            with mock.patch.dict(golden.os.environ, {"RO_GOLDEN_CASE_TIMEOUT_S": "5"}):
                self.assertEqual(golden.case_timeout("fixture"), 5)

    def test_interrupt_removes_the_container(self):
        class Interrupted(HangingPopen):
            def communicate(self, timeout=None):
                if self.killed:
                    return "", ""
                raise KeyboardInterrupt
        with mock.patch.object(golden.subprocess, "Popen", Interrupted), self.assertRaises(KeyboardInterrupt):
            golden.docker("fixture", self.tmp, self.tmp, "true", "golden-ci42-1-x-1", timeout=5)
        self.assertIn(["docker", "rm", "-f", "golden-ci42-1-x-1"], self.calls)


if __name__ == "__main__":
    unittest.main()
