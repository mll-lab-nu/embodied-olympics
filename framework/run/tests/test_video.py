#!/usr/bin/env python3
"""A Run's video record (framework/run/video.py, platform/video.json): a fresh match says "video: none (fresh)" with
the exact render job (inputs with digests, image by digest, command); acceptance is "video or render job" per match.
Rehearsal 11-05: the fresh HSL Team and badminton matches had only the StateLog, and nothing said so.

    python3 framework/run/tests/test_video.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import canon, entries, fixture as fx, runner, video  # noqa: E402
from framework.run.tests.test_run import TT, Base  # noqa: E402

DIGEST = "sha256:" + "b" * 64
IMAGE_ID = "sha256:" + "8" * 64


def sealed_run(root: Path, *, states: bool = True, mp4: bool = False, persistent: bool = False) -> Path:
    d = root / "FX-1" / "run-1"
    (d / "world").mkdir(parents=True)
    (d / "task").mkdir()
    (d / "platform").mkdir()
    (d / "world" / "episode.jsonl").write_text('{"ev": "header"}\n{"ev": "end", "k": 100}\n')
    (d / "world" / "final.json").write_text(json.dumps({"sport": "soccer_hsl", "steps": 100,
                                                        "source_sha": "abc", "revision": "r1"}))
    if states:
        (d / "world" / video.STATES.split("/", 1)[1]).write_bytes(b"statelog" * 100)
    if mp4:
        (d / "world" / "replay.mp4").write_bytes(b"mp4")
        (d / "world" / "video.json").write_text(json.dumps({"video": True, "complete": True, "frames": 50,
                                                            "fps": 25.0, "sha256": "sha256:" + "1" * 64}))
    (d / "task" / "manifest.lock.json").write_text(json.dumps({
        "artifacts": {"official_runtime": {"ref": "ghcr.io/example/sport", "digest": IMAGE_ID}},
        "provenance": {"images": {"official_runtime": {"repo_digests": [f"ghcr.io/example/sport@{DIGEST}"],
                                                       "tag": "ghcr.io/example/sport:0.1.0"}}}}))
    (d / "run.json").write_text(json.dumps({"run_id": "FX-1/run-1",
                                            "execution_fingerprint": {"images": {"official_runtime": IMAGE_ID}}}))
    (d / "fixture.json").write_text(json.dumps({"fixture_id": "FX-1", "continuity": "persistent" if persistent
                                                else "fresh", "task": {"key": "soccer-hsl-team-engineer",
                                                                       "release": "sha256:" + "f" * 64}}))
    return d


class Record(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-video-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_a_fresh_match_has_no_video_and_a_render_job(self):
        d = sealed_run(self.tmp)
        task_dir = self.tmp / "tasks" / "soccer_hsl-team-engineer-standard"
        v = video.record(d, persistent=False, series_video=False, statelog=True, task_dir=task_dir)
        self.assertEqual((v["video"], v["reason"]), ("none", "fresh"))
        self.assertIn("by design", v["why"])
        job = v["render_job"]
        self.assertEqual([i["path"] for i in job["inputs"]], list(video.INPUTS))
        self.assertTrue(all(i["sha256"].startswith("sha256:") and i["bytes"] for i in job["inputs"]))
        self.assertEqual(job["image"]["ref"], f"ghcr.io/example/sport@{DIGEST}")
        self.assertEqual(job["image"]["id"], IMAGE_ID)
        self.assertEqual(job["task"]["sim"]["in_release_tree"],
                         "tasks/soccer_hsl-team-engineer-standard/environment/sim")
        self.assertEqual(job["argv"], ["python3", "-m", "core.spectator", "/srv/sport/plugin.py", "/data"])
        self.assertEqual(job["env"]["RO_VIDEO_COMPLETE"], "1")         # the whole match or no file, no budget
        self.assertEqual(canon.read_json(d / video.FILE)["render_job"]["inputs"], job["inputs"])
        self.assertEqual(video.acceptance(d), {"ok": True, "has": "render_job", "why": None})

    def test_the_command_copies_checks_and_draws_by_digest(self):
        d = sealed_run(self.tmp)
        v = video.record(d, persistent=False, series_video=False, statelog=True, task_dir=self.tmp / "t" / "x")
        out = self.tmp / "out"
        lines = video.commands(v["render_job"], d, out, "docker", cpus=8)
        self.assertTrue(lines[1].startswith("cp ") and lines[1].endswith(f"{out}/"))
        self.assertIn("sha256sum -c -", lines[4])
        self.assertIn(v["render_job"]["inputs"][2]["sha256"].split(":", 1)[1] + "  spectator_states.pkl", lines[4])
        run = lines[5]
        for part in ("docker run --rm --network none --pids-limit", "--memory 16g", "--cpus 8",
                     "-e RO_VIDEO_PROCS=8", f":/srv:ro -v {out}:/data", f"ghcr.io/example/sport@{DIGEST}",
                     "python3 -m core.spectator /srv/sport/plugin.py /data"):
            self.assertIn(part, run)
        ap = video.commands(v["render_job"], d, out, "apptainer", sif="/images/sport.sif")[5]
        self.assertTrue(ap.startswith("apptainer exec --containall"))
        self.assertIn("/images/sport.sif python3 -m core.spectator", ap)
        with self.assertRaises(ValueError):
            video.commands(v["render_job"], d, out, "apptainer")              # no SIF named
        job = dict(v["render_job"], task={"sim": None})
        with self.assertRaises(ValueError):
            video.commands(job, d, out, "docker")                              # no simulator directory known

    def test_acceptance_fails_when_an_input_changed_or_nothing_is_there(self):
        d = sealed_run(self.tmp)
        video.record(d, persistent=False, series_video=False, statelog=True)
        (d / video.STATES).write_bytes(b"x")
        acc = video.acceptance(d)
        self.assertFalse(acc["ok"])
        self.assertIn("spectator_states.pkl size", acc["why"])
        d2 = sealed_run(self.tmp / "b", states=False)
        v = video.record(d2, persistent=False, series_video=False, statelog=True)
        self.assertEqual((v["video"], v["render_job"]), ("none", None))
        self.assertIn("no StateLog", v["why"])
        self.assertEqual(video.acceptance(d2)["has"], None)
        self.assertFalse(video.acceptance(self.tmp / "nowhere")["ok"])

    def test_a_series_match_with_its_video(self):
        d = sealed_run(self.tmp, states=False, mp4=True, persistent=True)
        v = video.record(d, persistent=True, series_video=True, statelog=False)
        self.assertEqual((v["video"], v["complete"], v["render_job"]), ("recorded", True, None))
        self.assertEqual(video.acceptance(d), {"ok": True, "has": "video", "why": None})

    def test_the_cli_derives_a_record_without_writing_into_the_run(self):
        import contextlib  # noqa: PLC0415
        import io  # noqa: PLC0415
        d = sealed_run(self.tmp)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(video.main([str(d), "--task-dir", str(self.tmp / "tasks" / "x")]), 0)
        rec = json.loads(buf.getvalue())
        self.assertEqual((rec["video"], rec["reason"]), ("none", "fresh"))
        self.assertIn("derived", rec)
        self.assertFalse((d / video.FILE).exists())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(video.main([str(d), "--task-dir", str(self.tmp / "tasks" / "x"), "--command", "docker",
                                         "--out", str(self.tmp / "o")]), 0)
        self.assertIn("core.spectator", buf.getvalue())


class RunnerRecord(Base):
    def test_every_run_is_sealed_with_its_video_record(self):
        """A fresh match through the Runner: platform/video.json says none (fresh) with the render job, sealed as
        evidence item backend:video.json."""
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        logs = []
        r = runner.Runner(FakeBackend(), runs_dir=self.tmp / "runs", log=logs.append,
                          refused_wait_s=0).run(fx.make(tv, ents))[-1]
        self.assertTrue(r["outcome"]["valid"])
        rdir = self.tmp / "runs" / r["run_id"]
        rec = canon.read_json(rdir / video.FILE)
        self.assertEqual((rec["video"], rec["reason"]), ("none", "fresh"))
        self.assertEqual(rec["render_job"]["inputs"][2]["path"], video.STATES)
        items = {i["name"] for i in canon.read_json(rdir / "evidence.json")["items"]}
        self.assertIn("backend:video.json", items)
        self.assertTrue(any("render job available" in str(x) for x in logs), logs)
        self.assertTrue(video.acceptance(rdir)["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
