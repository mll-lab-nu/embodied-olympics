#!/usr/bin/env python3
"""Unit tests of the controller replay's playable check (framework/ckpt/replay.py): the verdict and the early end.
An act-only program (one that takes its state from its act replies and never calls observe, as stunt-car programs
do) is playable: observations are recorded, never required.

    python3 framework/ckpt/tests/test_replay.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.ckpt import replay  # noqa: E402

# An act-only program: it acts in a loop and reads its state from each reply; it never observes.
ACT_ONLY = textwrap.dedent('''
    import json, subprocess
    state = None
    for i in range(30):
        r = subprocess.run(["game", "act", json.dumps({"thrust": 0.5})], capture_output=True, text=True)
        state = json.loads(r.stdout).get("state")
''')

# A stand-in `game` CLI: counts what it is asked (acts applied, observes) in a file, replies with a state.
FAKE_GAME = textwrap.dedent('''
    #!/usr/bin/env python3
    import json, os, sys
    p = os.environ["FAKE_GAME_STATS"]
    st = json.load(open(p)) if os.path.exists(p) else {"applied": 0, "observations": 0}
    cmd = sys.argv[1]
    if cmd == "act":
        st["applied"] += 1
    elif cmd == "observe":
        st["observations"] += 1
    json.dump(st, open(p, "w"))
    print(json.dumps({"ok": True, "state": {"k": st["applied"]}}))
''').lstrip()


class Verdict(unittest.TestCase):
    def test_act_only_program_is_playable(self):
        m = {"joined": True, "observations": 0, "applied": 1387, "refused": 0, "refused_invalid": 0, "exits": 0}
        self.assertEqual(replay.playable_verdict(m, "processes"), (True, "ok", None))

    def test_observing_program_is_playable(self):
        m = {"joined": True, "observations": 28, "applied": 27, "refused": 0, "exits": 0}
        self.assertEqual(replay.playable_verdict(m, "processes")[:2], (True, "ok"))

    def test_reasons(self):
        V = replay.playable_verdict
        self.assertEqual(V({}, "none")[1], "no_process")
        self.assertEqual(V({"error": "BackendError: x"}, "processes")[1], "error")
        self.assertEqual(V({"joined": True, "applied": 3, "exits": 2}, "processes")[1], "crashed")
        self.assertEqual(V({"joined": True, "applied": 2, "refused_invalid": 40}, "processes")[1], "illegal_acts")
        self.assertEqual(V({"joined": True, "applied": 5, "refused": 1}, "processes")[1], "no_acts")
        self.assertEqual(V({"joined": False, "applied": 0}, "processes")[1], "no_acts")
        self.assertEqual(V({"joined": True, "applied": 0, "observations": 50}, "processes")[1], "no_acts")
        ok, reason, _ = V({"joined": True, "applied": 19}, "processes", acts=20)
        self.assertEqual((ok, reason), (False, "no_acts"))

    def test_early_end_needs_no_observation(self):
        self.assertTrue(replay.stop_reached({"applied": 20, "observations": 0}, {"acts": 20}))
        self.assertFalse(replay.stop_reached({"applied": 19, "observations": 99}, {"acts": 20}))

    def test_exits_from_the_launch_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "launch.jsonl"
            p.write_text('{"ev": "spawn"}\n{"ev": "exited", "code": 1}\nnot json\n{"ev": "exited", "code": 1}\n')
            self.assertEqual(replay._exits(p), 2)
            self.assertEqual(replay._exits(Path(tmp) / "none.jsonl"), 0)


class ActOnlyProgram(unittest.TestCase):
    """The act-only program really run against a stand-in `game`: its counts give the playable verdict."""

    def test_act_only_program_run(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "bin").mkdir()
            (tmp / "bin" / "game").write_text(FAKE_GAME.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
            os.chmod(tmp / "bin" / "game", 0o755)
            (tmp / "bot.py").write_text(ACT_ONLY)
            stats = tmp / "stats.json"
            env = dict(os.environ, PATH=f"{tmp / 'bin'}:{os.environ.get('PATH', '')}", FAKE_GAME_STATS=str(stats))
            subprocess.run([sys.executable, str(tmp / "bot.py")], env=env, check=True, timeout=120)
            st = json.loads(stats.read_text())
            self.assertEqual(st["observations"], 0)
            self.assertTrue(replay.stop_reached(st, {"acts": replay.PLAYABLE_ACTS}))
            m = {"joined": True, "exits": 0, **st}
            self.assertEqual(replay.playable_verdict(m, "processes")[:2], (True, "ok"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_playable_row_records_the_reason(self):
        """playable() writes the reason and the match's observations (0) into controllers/playable.json."""
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "run-1"
            (rd / "controllers").mkdir(parents=True)
            ev = mock.Mock()
            ev.record = {"harness": {"args": {"controller": {"snapshot": 3, "digest": "sha256:x",
                                                             "launch": "processes"}}}}
            tv = mock.Mock(dev_seeds=[1])
            m = {"joined": True, "observations": 0, "applied": 1387, "refused": 0, "exits": 0}
            with mock.patch.object(replay, "controller_entry", return_value=ev), \
                    mock.patch.object(replay, "_task_of", return_value=(tv, False)), \
                    mock.patch.object(replay, "one_match", return_value=m) as om:
                row = replay.playable(rd, "A")
            self.assertEqual(om.call_args.kwargs["stop"]["acts"], replay.PLAYABLE_ACTS)
            self.assertEqual((row["playable"], row["reason"], row["why_not"]), ("yes", "ok", None))
            saved = json.loads((rd / "controllers" / "playable.json").read_text())["checks"][-1]
            self.assertEqual((saved["reason"], saved["match"]["observations"]), ("ok", 0))


if __name__ == "__main__":
    unittest.main()
