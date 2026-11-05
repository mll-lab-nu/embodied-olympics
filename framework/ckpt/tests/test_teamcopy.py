#!/usr/bin/env python3
"""The team workspace copy kept next to the controller snapshots (framework/ckpt/snap.py team_copy, Chi 11-05): a
seat's own copy of its side's team workspace as of the match end, every file stored, the workspace's status folder and
temporary files left out, symlinks kept as links, over the cap recorded unstored; the backends' helpers (team_path:
the TaskSpec side's path, team_volume: the seat container's named volume there); a replay restores the copy at its
path (framework/ckpt/replay.py with_team_copy / team_copy_of).

    python3 framework/ckpt/tests/test_teamcopy.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.ckpt import replay, snap, team_path, team_volume  # noqa: E402


def _copy(root: Path) -> None:
    (root / "lib").mkdir(parents=True)
    (root / "lib" / "policy.py").write_text("W = 1\n")
    (root / "walk.npz").write_bytes(b"\x00" * 3000)
    (root / "notes.json").write_text('{"roles": ["keeper"]}')
    (root / ".teamspace").mkdir()
    (root / ".teamspace" / "status.json").write_text("{}")
    (root / ".ts-tmp-123").write_text("half")
    os.symlink("lib/policy.py", root / "current.py")
    for p in (root / "lib" / "policy.py", root / "notes.json"):
        os.chmod(p, 0o444)


class TeamCopy(unittest.TestCase):
    def test_copy_is_kept_whole_and_stored(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            vol = td / "vol" / "team_a1"
            _copy(vol)
            store = snap.Store(str(td / "store"))
            rec = snap.team_copy("A1", snap.LocalReader([("/team", str(vol))], snap.Rules(["/team"])), store,
                                 str(td / "out"), "/team")
            self.assertEqual(sorted(rec["files"]), ["/team/lib/policy.py", "/team/notes.json", "/team/walk.npz"])
            self.assertEqual(rec["links"], {"/team/current.py": "lib/policy.py"})
            self.assertEqual(rec["files"]["/team/walk.npz"][3], "weights")
            self.assertEqual(rec["files"]["/team/notes.json"][2], 0o444)
            for p, (sha, size, _m, cls) in rec["files"].items():
                with store.open(cls, sha) as f:
                    self.assertEqual(len(f.read()), size, p)
            saved = json.loads((td / "out" / "A1" / snap.TEAM_COPY).read_text())
            self.assertEqual((saved["schema"], saved["path"], saved["digest"]),
                             (snap.TEAM_COPY_SCHEMA, "/team", rec["digest"]))
            # over the cap: recorded, never dropped silently
            small = snap.team_copy("A1", snap.LocalReader([("/team", str(vol))], snap.Rules(["/team"])), store,
                                   str(td / "out2"), "/team", cap=100)
            self.assertIn("/team/walk.npz", small["unstored"])
            self.assertEqual(small["unstored"]["/team/walk.npz"]["why"], "team_copy_cap")

    def test_replay_manifest_gets_the_copy(self):
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "FX" / "run-1"
            (rd / "controllers" / "A1").mkdir(parents=True)
            self.assertIsNone(replay.team_copy_of(rd, "A1"))
            tc = {"schema": snap.TEAM_COPY_SCHEMA, "path": "/team", "files": {"/team/x.py": ["ab", 3, 0o444, "file"]},
                  "links": {"/team/y": "x.py"}, "unstored": {"/team/big.npz": {"size": 9, "why": "team_copy_cap"}}}
            (rd / "controllers" / "A1" / snap.TEAM_COPY).write_text(json.dumps(tc))
            self.assertEqual(replay.team_copy_of(rd, "A1")["path"], "/team")
            man = replay.with_team_copy({"files": {"/app/output/p.py": ["cd", 1, 0o644, "file"]}, "links": {},
                                         "unstored": {}}, tc)
            self.assertEqual(sorted(man["files"]), ["/app/output/p.py", "/team/x.py"])
            self.assertEqual(man["links"], {"/team/y": "x.py"})
            self.assertIn("/team/big.npz", man["unstored"])

    def test_backend_helpers(self):
        ts = {"slots": {"sides": [{"id": "A", "seats": [{"id": "A1"}, {"id": "A2"}],
                                   "team_space": {"path": "/team/"}},
                                  {"id": "B", "seats": [{"id": "B1"}]}]}}
        task = SimpleNamespace(taskspec=ts)
        self.assertEqual(team_path(task, "A2"), "/team")
        self.assertIsNone(team_path(task, "B1"))
        self.assertIsNone(team_path(SimpleNamespace(taskspec=None), "A1"))
        vols = [("volume", "agent_output", "/app/output", False), ("bind", "./x", "/team", True),
                ("volume", "team_a2", "/team", False)]
        self.assertEqual(team_volume(vols, "/team"), "team_a2")
        self.assertIsNone(team_volume(vols, None))
        self.assertIsNone(team_volume(vols[:2], "/team"))


if __name__ == "__main__":
    unittest.main()
