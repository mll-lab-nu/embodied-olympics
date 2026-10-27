#!/usr/bin/env python3
"""The node side of persistent carry on ApptainerBackend (framework/backends/apptainer_node/carry_node.py) against the
mechanism itself (framework/run/carry.py): packing a seat's roots gives the streams carry.build expects; unpacking a
snapshot into a seat whose home the image already filled leaves exactly the snapshot (its digest, by carry.py's rule
computed on the node) plus the reinstallables. No container.

    python3 framework/backends/tests/test_apptainer_carry.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "framework" / "backends" / "apptainer_node"))

import carry_node  # noqa: E402
from framework.run import carry  # noqa: E402

HOME = "/home/player"


def seat_spec(root: Path) -> dict:
    return {"include": ["/app/output", HOME, "/tmp/codex-home/sessions"],
            "exclude": [HOME + "/.claude/.credentials.json"], "skip": [HOME + "/.local/share/claude"],
            "mounts": [["/app", str(root / "fs" / "app")], [HOME, str(root / "home")],
                       ["/tmp", str(root / "tmp")]]}


def fill(root: Path, v: str) -> None:
    (root / "fs" / "app" / "output" / "sub").mkdir(parents=True, exist_ok=True)
    (root / "fs" / "app" / "output" / "play.py").write_text(f"print({v!r})\n")
    (root / "fs" / "app" / "output" / "sub" / "w.npz").write_bytes(os.urandom(5000))
    os.chmod(root / "fs" / "app" / "output" / "play.py", 0o755)
    (root / "home" / ".claude").mkdir(parents=True, exist_ok=True)
    (root / "home" / ".claude" / "memory.md").write_text("notes " + v)
    (root / "home" / ".claude" / ".credentials.json").write_text("secret")
    (root / "home" / ".local" / "share" / "claude").mkdir(parents=True, exist_ok=True)
    (root / "home" / ".local" / "share" / "claude" / "cli.js").write_text("harness")
    (root / "tmp" / "codex-home" / "sessions").mkdir(parents=True, exist_ok=True)
    (root / "tmp" / "codex-home" / "sessions" / "r.jsonl").write_text("{}\n")
    os.symlink("play.py", root / "fs" / "app" / "output" / "link.py")


class CarryNode(unittest.TestCase):
    def test_pack_then_load(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "b"
            fill(a, "one")
            spec = seat_spec(a)
            sa = carry_node.Seat(spec, lambda p: p)
            done = carry_node.pack(sa, str(Path(td) / "out"))
            self.assertEqual([r for r, _ in done], spec["include"])
            streams = [(r, open(Path(td) / "out" / n, "rb")) for r, n in done]
            man = carry.build(streams, spec["exclude"], Path(td) / "snap.tar", skip=spec["skip"])
            for _, f in streams:
                f.close()
            self.assertIn(HOME + "/.claude/.credentials.json", man["excluded"])
            self.assertEqual(man["reinstallable"]["files"], 1)
            # the node's digest of the same state = the snapshot's digest
            self.assertEqual(carry_node.digest(carry_node.entries(sa, spec["include"])), man["digest"])
            # a new seat: the image's home (the harness, a stale file), an old workspace file
            (b / "home" / ".local" / "share" / "claude").mkdir(parents=True)
            (b / "home" / ".local" / "share" / "claude" / "cli.js").write_text("harness v2")
            (b / "home" / "stale.txt").write_text("from the image")
            (b / "fs" / "app" / "output").mkdir(parents=True)
            (b / "fs" / "app" / "output" / "old.py").write_text("old")
            sb = carry_node.Seat(seat_spec(b), lambda p: p)
            got = carry_node.load(sb, str(Path(td) / "snap.tar"))
            self.assertEqual(got["roots"], spec["include"])
            self.assertEqual(carry_node.digest(carry_node.entries(sb, got["roots"])), man["digest"])
            self.assertFalse((b / "home" / "stale.txt").exists())
            self.assertFalse((b / "fs" / "app" / "output" / "old.py").exists())
            self.assertEqual((b / "home" / ".local" / "share" / "claude" / "cli.js").read_text(), "harness v2")
            self.assertFalse((b / "home" / ".claude" / ".credentials.json").exists())
            self.assertTrue(os.path.islink(b / "fs" / "app" / "output" / "link.py"))


if __name__ == "__main__":
    unittest.main()
