#!/usr/bin/env python3
"""Core dumps are left out of a Run's collected files and recorded (framework/backends/crash_files.py): what counts
(name and ELF core header), the submit-side listing (find + od) and the rsync copy without them (the apptainer
backend's _get_clean on this machine), the copytree ignore (Harbor), the local prune (docker cp), the record
(platform/crash_artifacts.json + events) and the analysis that shows it. No docker, no ssh.

    python3 framework/backends/tests/test_crash_files.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import crash_files as cf  # noqa: E402
from framework.backends.apptainer import ApptainerBackend  # noqa: E402
from framework.backends.apptainer_site import Site, Transport  # noqa: E402
from framework.backends.base import EventLog  # noqa: E402


def elf(e_type: int, big: bool = False, size: int = 4096) -> bytes:
    order = "big" if big else "little"
    ident = b"\x7fELF" + bytes([2, 2 if big else 1, 1]) + bytes(9)
    return (ident + e_type.to_bytes(2, order) + bytes(size))[:size]


def seat_tree(root: Path) -> None:
    """A seat's /app/output: programs, a package named core/, a core.py, an executable named core_tool (ELF, not
    a dump), and three dumps (kernel default names, valgrind's) plus a CUDA GPU dump."""
    (root / "gait").mkdir(parents=True)
    (root / "core").mkdir()
    (root / "player.py").write_text("print('hi')\n")
    (root / "core" / "__init__.py").write_text("")
    (root / "core.py").write_text("x = 1\n")
    (root / "core_tool").write_bytes(elf(2))                                   # ET_EXEC: kept
    (root / "gait" / "core.python.1792799818.75237.33732.node7").write_bytes(elf(4, size=200_000))
    (root / "core").joinpath("core").write_bytes(elf(4, big=True))            # core/core, big-endian
    (root / "vgcore.4242").write_bytes(elf(4))
    (root / "core_1792_node7_99.nvcudmp").write_bytes(b"NVCUDMP" + bytes(100))


DUMPS = {"gait/core.python.1792799818.75237.33732.node7", "core/core", "vgcore.4242", "core_1792_node7_99.nvcudmp"}
KEPT = {"player.py", "core/__init__.py", "core.py", "core_tool"}


def files(root: Path) -> set:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


class CrashFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-crash-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_what_counts(self):
        self.assertEqual(cf.kind_of("core", elf(4)), "core_dump")
        self.assertEqual(cf.kind_of("core.123", elf(4, big=True)), "core_dump")
        self.assertEqual(cf.kind_of("prog.core", elf(4)), "core_dump")
        self.assertIsNone(cf.kind_of("core", elf(2)))                  # an executable named core
        self.assertIsNone(cf.kind_of("core.py", b"import os\n" * 4))   # a program
        self.assertIsNone(cf.kind_of("dump.bin", elf(4)))              # not a core-dump name: never opened
        self.assertEqual(cf.kind_of("x.nvcudmp", b""), "gpu_core_dump")

    def test_scan_local_and_the_remote_listing_agree(self):
        root = self.tmp / "out"
        seat_tree(root)
        local = cf.scan_local(root)
        self.assertEqual({r["rel"] for r in local}, DUMPS)
        r = subprocess.run(["bash", "-c", cf.scan_cmd(str(root))], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(cf.parse_scan(r.stdout, str(root)), local)
        big = next(x for x in local if x["rel"].startswith("gait/"))
        self.assertEqual(big["bytes"], 200_000)
        r = subprocess.run(["bash", "-c", cf.scan_cmd(str(self.tmp / "absent"))], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_apptainer_copy_leaves_dumps_behind_and_records_them(self):
        if not shutil.which("rsync"):
            self.skipTest("rsync not installed")
        remote, run_dir = self.tmp / "submit" / "seats" / "A" / "fs" / "app" / "output", self.tmp / "run"
        seat_tree(remote)
        (remote / "odd [x]").mkdir()                                           # rsync wildcard characters
        (remote / "odd [x]" / "core.7").write_bytes(elf(4))
        events = EventLog(run_dir / "platform" / "events.jsonl")
        led = cf.Ledger(run_dir, events)
        be = SimpleNamespace(tr=Transport(Site()))                             # this machine: bash + rsync
        with mock.patch.object(cf, "prune", lambda root: []):                 # rsync alone left them out
            ApptainerBackend._get_clean(be, str(remote), run_dir / "seats" / "A" / "output", led, seat="A")
        self.assertEqual(files(run_dir / "seats" / "A" / "output"), KEPT)
        rows = led.write()
        self.assertEqual({r["path"] for r in rows}, {f"seats/A/output/{d}" for d in DUMPS | {"odd [x]/core.7"}})
        self.assertTrue(all(r["seat"] == "A" for r in rows))
        rec = json.loads((run_dir / "platform" / cf.FILE).read_text())
        self.assertEqual(rec["bytes"], sum(r["bytes"] for r in rows))
        evs = [json.loads(x) for x in (run_dir / "platform" / "events.jsonl").read_text().splitlines()]
        self.assertEqual(sum(e["ev"] == "crash_artifact_excluded" for e in evs), len(rows))
        self.assertTrue(all(p.exists() for p in [remote / d for d in DUMPS]))  # never deleted at the source

    def test_a_dump_the_listing_missed_is_pruned_after_the_copy(self):
        remote, run_dir = self.tmp / "submit" / "logs", self.tmp / "run"
        seat_tree(remote)
        be = SimpleNamespace(tr=SimpleNamespace(
            run=lambda cmd, timeout=0: SimpleNamespace(returncode=1, stdout=b""),    # the listing failed
            get=lambda src, dst, extra=(): shutil.copytree(src, dst, dirs_exist_ok=True)))
        led = cf.Ledger(run_dir)
        ApptainerBackend._get_clean(be, str(remote), run_dir / "platform" / "apptainer" / "logs", led)
        self.assertEqual(files(run_dir / "platform" / "apptainer" / "logs"), KEPT)
        self.assertEqual(len(led.write()), len(DUMPS))

    def test_copytree_ignore_and_no_record_without_dumps(self):
        src, run_dir = self.tmp / "trial" / "output", self.tmp / "run"
        seat_tree(src)
        rows = []
        shutil.copytree(src, run_dir / "seats" / "B" / "output", ignore=cf.copytree_ignore(src, rows))
        self.assertEqual(files(run_dir / "seats" / "B" / "output"), KEPT)
        self.assertEqual({r["rel"] for r in rows}, DUMPS)
        clean = cf.Ledger(self.tmp / "run2")
        clean.note(self.tmp / "run2" / "seats" / "A" / "output", cf.prune(self.tmp / "run2"), "A")
        self.assertEqual(clean.write(), [])
        self.assertFalse((self.tmp / "run2" / "platform" / cf.FILE).exists())


if __name__ == "__main__":
    unittest.main()
