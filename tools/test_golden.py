#!/usr/bin/env python3
"""Unit tests of tools/golden.py record (no docker, no simulator: the two in-image stages are faked):
python3.11+ tools/test_golden.py"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden  # noqa: E402
import sportlib  # noqa: E402

DECL = {
    "sport": {"image": "fixture:latest"},
    "formats": {
        "match": {"seats": ["A"], "opponent": True, "levels": [1, 2, 3]},     # L3 a warm-up level (not official)
        "single": {"seats": ["A"], "opponent": True},                         # [official] levels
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

    def __init__(self, replay_ok=True, replay_sha=None):
        self.cfg, self.replay_ok, self.replay_sha = None, replay_ok, replay_sha

    def __call__(self, sport, sim, case, cmd, name):
        case = Path(case)
        if cmd == "python3 /ep/record.py":
            src = (case / "record.py").read_text()
            compile(src, "record.py", "exec")         # the script the image runs is valid python
            line = next(x for x in src.splitlines() if x.startswith("cfg = MatchConfig.from_json("))
            self.cfg = ast.literal_eval(line[len("cfg = MatchConfig.from_json("):-1])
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
        self.assertEqual(golden.opponent_levels(DECL, "single"), [1, 2])      # [official] levels
        self.assertEqual(golden.opponent_levels(DECL, "batting"), [1, 2])     # a graded format's own levels
        self.assertEqual(golden.opponent_levels(DECL, "duel"), [])
        self.assertEqual(golden.opponent_levels(DECL, "solo"), [])

    def test_undeclared_level_refused(self):
        for fmt, lv in (("match", 4), ("single", 3), ("duel", 1), ("solo", 1)):
            with self.subTest(fmt=fmt, level=lv), self.assertRaises(SystemExit):
                self.run_record("x", fmt, 1, "A", "high", "", opponent_level=lv)
        self.assertFalse((self.sports / "fixture" / "golden" / "x").exists())   # refused before anything is written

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
            self.assertEqual(seen["args"], ("fixture", "c", "match", 7, "A", "low", "", 2))
            golden.main(["record", "fixture", "c", "--action-level", "low"])
            self.assertEqual(seen["args"], ("fixture", "c", "duel", 1, "A", "low", "", None))


if __name__ == "__main__":
    unittest.main()
