#!/usr/bin/env python3
"""Unit tests of ci_checks/check-robot-limits.py's S2 exemption for a replayed preview sport (stdlib only):
python3.11+ ci_checks/test_robot_limits.py"""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_robot_limits", Path(__file__).resolve().parent / "check-robot-limits.py")
RL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RL)


def decl(**over):
    d = {"body": {"name": "unitree_g1", "hand": "epee", "controllers": []},
         "formats": {"bout": {"seats": ["A"], "preview": True}, "duel": {"seats": ["A", "B"], "preview": True}}}
    d.update(over)
    return d


class ReplayPreview(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="ro-rl-"))
        (self.dir / "README.md").write_text("The phrases were measured once each in MuJoCo; the sport replays them.\n")

    def test_replayed_preview_warns(self):
        self.assertIsNotNone(RL.replay_preview(decl(), self.dir))

    def test_one_official_format_fails(self):
        d = decl()
        d["formats"]["duel"].pop("preview")
        self.assertIsNone(RL.replay_preview(d, self.dir))

    def test_controllers_declared_or_missing_fails(self):
        self.assertIsNone(RL.replay_preview(decl(body={"name": "unitree_g1", "controllers": ["wholebody"]}), self.dir))
        self.assertIsNone(RL.replay_preview(decl(body={"name": "unitree_g1"}), self.dir))

    def test_arm_or_legs_fails(self):
        self.assertIsNone(RL.replay_preview(decl(arm={"body": "franka_panda"}), self.dir))
        self.assertIsNone(RL.replay_preview(decl(legs={"body": "unitree_g1"}), self.dir))

    def test_no_formats_fails(self):
        self.assertIsNone(RL.replay_preview(decl(formats={}), self.dir))

    def test_readme_must_name_the_replay(self):
        (self.dir / "README.md").write_text("A sport.\n")
        with self.assertRaises(ValueError):
            RL.replay_preview(decl(), self.dir)
        (self.dir / "README.md").unlink()
        with self.assertRaises(ValueError):
            RL.replay_preview(decl(), self.dir)


if __name__ == "__main__":
    unittest.main()
