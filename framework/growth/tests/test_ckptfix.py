#!/usr/bin/env python3
"""Unit tests of the Checkpoint Evaluation runner's opt-in repairs (framework/growth/runjob.py, job key `ckptfix`), as
the evaluation ran them: start_retry turns the frozen launcher's one `start` into a retry loop that still compiles and
stops when the match is over; add_files puts a left-out file back into the replay's files.tar only when its sha256 and
size match, and records it in launch.json; a job without ckptfix leaves the launcher text as it is. Each case runs in
its own process (adapt() adapts the tree's modules in place).

    python3 framework/growth/tests/test_ckptfix.py        (standard library only)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

PRE = r'''
import hashlib, io, json, sys, tarfile, types
from pathlib import Path
sys.path.insert(0, %(repo)r)
from framework.growth import runjob
from framework.ckpt import replay
class Args(types.SimpleNamespace):          # runjob's parsed options; an option not named here is unset
    def __getattr__(self, k):
        return None
a = Args(entries_dir=%(tmp)r, seat_gpus=0, scheduler="local", seat_cpus=8, seat_mem_gb=10)
before = replay.LAUNCH_PY
'''


def run(body: str, tmp: str) -> dict:
    code = PRE % {"repo": str(REPO), "tmp": tmp} + body
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise AssertionError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


class CkptFix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ckptfix-test-")

    def test_start_retry_launcher_compiles(self):
        out = run(r'''
rec = {}
runjob.adapt(a, rec, {"kind": "team", "ckptfix": {"start_retry": True, "start_tries": 5, "start_gap_s": 0.5}})
lp = replay.LAUNCH_PY
compile(lp, "launch.py", "exec")
print(json.dumps({"changed": lp != before, "loop": "while _why is not None and _tries < 5:" in lp, "gap": "time.sleep(0.5)" in lp,
                  "over": "start_retry_stop" in lp, "tag": rec["ckptfix"]["tag"], "tagged": lp.rstrip().endswith(rec["ckptfix"]["tag"])}))
''', self.tmp)
        self.assertTrue(out["changed"] and out["loop"] and out["gap"] and out["over"] and out["tagged"])
        self.assertEqual(len(out["tag"]), 12)

    def test_no_ckptfix_leaves_the_launcher(self):
        out = run(r'''
runjob.adapt(a, {}, {"kind": "team"})
print(json.dumps({"same": replay.LAUNCH_PY == before}))
''', self.tmp)
        self.assertTrue(out["same"])

    def test_add_files_sha_checked(self):
        import hashlib  # noqa: PLC0415
        d = Path(self.tmp)
        data = b"\x89PNG image bytes"
        sha = hashlib.sha256(data).hexdigest()
        for sub in ("g", "w"):
            (d / sub).mkdir()
            (d / sub / "practice_initial.png").write_bytes(data)
        body = r'''
sol = Path(%(tmp)r) / "sol"
sol.mkdir()
with tarfile.open(sol / "files.tar", "w") as tf:
    ti = tarfile.TarInfo("app/output/play.py"); data = b"print(1)"; ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
(sol / "launch.json").write_text("{}")
replay.solution_dir = lambda entry, task: sol
src = str(Path(%(tmp)r) / "practice_initial.png")
files = json.loads(%(files)r)
for f in files:
    f["src"] = src
bad = None
try:
    runjob.adapt(a, {}, {"kind": "team", "ckptfix": {"add_files": files}})
    replay.solution_dir(types.SimpleNamespace(record={}), None)
except RuntimeError as e:
    bad = str(e)
with tarfile.open(sol / "files.tar") as tf:
    names = sorted(m.name for m in tf.getmembers())
added = (json.loads((sol / "launch.json").read_text()) or {}).get("ckptfix_added")
print(json.dumps({"names": names, "added": added, "bad": bad}))
'''
        good = [{"path": "/app/output/practice_initial.png", "sha256": sha, "size": 16},
                {"path": "/app/output/play.py", "sha256": "0" * 64}]
        out = run(body % {"tmp": str(d / "g"), "files": json.dumps(good)}, str(d / "g"))
        self.assertEqual(out["names"], ["app/output/play.py", "app/output/practice_initial.png"])
        self.assertEqual(out["added"][0], {"path": "/app/output/practice_initial.png", "sha256": sha, "size": 16})
        self.assertEqual(out["added"][1], {"path": "/app/output/play.py", "skipped": "in snapshot"})
        self.assertIsNone(out["bad"])
        wrong = [{"path": "/app/output/other.png", "sha256": "1" * 64}]
        out = run(body % {"tmp": str(d / "w"), "files": json.dumps(wrong)}, str(d / "w"))
        self.assertIn("ckptfix add_files /app/output/other.png", out["bad"] or "")
        self.assertEqual(out["names"], ["app/output/play.py"])


if __name__ == "__main__":
    unittest.main()
