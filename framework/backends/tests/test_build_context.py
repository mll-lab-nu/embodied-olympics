#!/usr/bin/env python3
"""A Task's build context under a restrictive umask, and image builds that fail: the pre-start check refuses a
context with files other users cannot read (one line with the remedy; the Runner does not retry it), a failed
docker build raises ImageBuildError with the build's last lines, and the Runner does not rerun a match for it.

    python3 framework/backends/tests/test_build_context.py        (standard library only)
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import base, docker as dk  # noqa: E402
from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import canon, entries, fixture as fx, runner  # noqa: E402
from framework.run.tests.test_run import TT, Base  # noqa: E402


class Context(unittest.TestCase):
    def test_unreadable_files_and_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "seat" / "lib").mkdir(parents=True)
            (root / "seat" / "Dockerfile").write_text("FROM x\n")
            (root / "seat" / "lib" / "ro_practice.py").write_text("x = 1\n")
            os.chmod(root / "seat" / "Dockerfile", 0o644)
            os.chmod(root / "seat" / "lib" / "ro_practice.py", 0o644)
            for x in (root, root / "seat", root / "seat" / "lib"):   # whatever the host's umask (077: 0700 dirs)
                os.chmod(x, 0o755)
            self.assertEqual(base.unreadable_build_files(root), [])
            os.chmod(root / "seat" / "lib" / "ro_practice.py", 0o640)          # umask 027
            os.chmod(root / "seat" / "lib", 0o750)
            bad = base.unreadable_build_files(root)
            self.assertIn("seat/lib/", bad)
            self.assertIn("seat/lib/ro_practice.py", bad)
            msg = base.build_context_remedy(bad, root)
            self.assertIn(f"chmod -R a+rX {root}", msg)                 # the build context only, never `.`
            self.assertNotIn("a+rX .", msg)
            self.assertNotIn("\n", msg)
            base.make_build_context_readable(root)                             # the backend fixes its own context
            self.assertEqual(base.unreadable_build_files(root), [])
            self.assertEqual(os.stat(root / "seat" / "lib" / "ro_practice.py").st_mode & 0o777, 0o644)
            self.assertEqual(base.category_of("build_context.readable"), "topology")   # never waived

    def test_umask_077_context_needs_no_chmod_of_the_clone(self):
        with tempfile.TemporaryDirectory() as d:
            outside = Path(d) / "secret.env"
            outside.write_text("x\n")
            os.chmod(outside, 0o600)
            root = Path(d) / "task" / "environment"
            old = os.umask(0o077)
            try:
                (root / "seat").mkdir(parents=True)
                (root / "seat" / "run.sh").write_text("#!/bin/sh\n")
                os.chmod(root / "seat" / "run.sh", 0o700)
                (root / "seat" / "a.py").write_text("x = 1\n")
            finally:
                os.umask(old)
            self.assertTrue(base.unreadable_build_files(root))
            base.make_build_context_readable(root)
            self.assertEqual(base.unreadable_build_files(root), [])
            self.assertEqual(os.stat(root / "seat" / "run.sh").st_mode & 0o777, 0o755)
            self.assertEqual(os.stat(outside).st_mode & 0o777, 0o600)              # nothing outside the context
            self.assertTrue("build_context.readable".startswith(runner.REFUSED_FOR_GOOD))


class DriverCopy(unittest.TestCase):
    def test_copied_packages_become_readable(self):
        from framework.backends import apptainer_harness as ah  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "site-packages" / "harbor" / "agents"
            root.mkdir(parents=True)
            (root / "__init__.py").write_text("")
            os.chmod(root / "__init__.py", 0o640)                 # a venv under other::--- (umask 027 or an ACL)
            os.chmod(root, 0o750)
            ah.normalize_modes(Path(d) / "site-packages")
            self.assertEqual(os.stat(root / "__init__.py").st_mode & 0o004, 0o004)
            self.assertEqual(os.stat(root).st_mode & 0o005, 0o005)
            self.assertEqual(base.unreadable_build_files(Path(d)), [])


class SeatUpload(unittest.TestCase):
    def test_uploads_are_readable_by_the_seat_user_under_umask_077(self):
        """framework/backends/seat_env.py: a file or directory uploaded into a seat is owned by root and readable
        by everyone in it, executable where its owner may execute it, whatever the clone's umask."""
        import io  # noqa: PLC0415
        import tarfile  # noqa: PLC0415
        from framework.backends import seat_env  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            old = os.umask(0o077)
            try:
                src = Path(d) / "src"
                (src / "sub").mkdir(parents=True)
                (src / "sub" / "a.py").write_text("x = 1\n")
                (src / "run.sh").write_text("#!/bin/sh\n")
                os.chmod(src / "run.sh", 0o700)
            finally:
                os.umask(old)
            modes = {m.name: m.mode & 0o777 for m in tarfile.open(fileobj=io.BytesIO(seat_env.tar_dir_contents(src)))}
            self.assertEqual(modes, {"run.sh": 0o755, "sub": 0o755, "sub/a.py": 0o644})
            m = tarfile.open(fileobj=io.BytesIO(seat_env.tar_file(src / "sub" / "a.py", "a.py"))).getmembers()[0]
            self.assertEqual((m.mode & 0o777, m.uid), (0o644, 0))


class Build(unittest.TestCase):
    def test_failed_build_shows_its_last_lines(self):
        err = "\n".join(f"line {i}" for i in range(40)) + "\nPermissionError: [Errno 13] /opt/practice/ro_practice.py"
        with mock.patch.object(dk, "image_present", lambda tag: False), \
                mock.patch.object(dk, "sh", lambda *a, **k: mock.Mock(returncode=1, stderr=err, stdout="")):
            with self.assertRaises(dk.ImageBuildError) as e:
                dk.build_image(Path("/ctx"), "eo-seat/x:1", log=lambda *a: None)
        text = str(e.exception)
        self.assertIn("image build failed", text)
        self.assertIn("PermissionError", text)
        self.assertNotIn("line 19\n", text)                     # the last 20 lines only
        self.assertEqual(runner._abort_code(e.exception), "image_build")


class NoRerun(Base):
    def test_a_build_failure_is_not_rerun(self):
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        f = fx.make(tv, ents, rerun={"max_runs": 3, "on_faults": ["plugin", "platform", "external", "undetermined"]})

        class Broken(FakeBackend):
            def provision(self, plan):
                raise dk.ImageBuildError("image build failed: eo-seat/x:1 (rc 1); the build's last lines:\nboom")
        recs = runner.Runner(Broken(), runs_dir=self.tmp / "runs", log=lambda *a: None, refused_wait_s=0).run(f)
        self.assertEqual(len(recs), 1)
        ab = canon.read_json(self.tmp / "runs" / f["fixture_id"] / "run-1" / "platform" / "abort.json")
        self.assertEqual(ab["reason"], "image_build")
        self.assertIn("boom", ab["detail"])


if __name__ == "__main__":
    unittest.main()
