"""The seats' measured GPU use (framework/ckpt/gpu.py) and its cumulative fields in each snapshot's resources row
(resources.py): a fake NVML source, no GPU needed.

    python3 framework/ckpt/tests/test_gpu.py
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.ckpt import gpu, link, resources  # noqa: E402

MiB = 1048576


class FakeSource:
    """A scripted NVML: each sample() returns the next frame [{index, uuid, procs {pid: bytes}, util, sm {pid: %}}]."""

    method = "fake"
    version = "0.0"

    def __init__(self, frames):
        self.frames = list(frames)
        self.closed = False

    def sample(self):
        f = self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]
        if isinstance(f, Exception):
            raise f
        return f

    def describe(self):
        return [{"index": "0", "uuid": "GPU-0", "name": "fake"}, {"index": "1", "uuid": "GPU-1", "name": "fake"}]

    def close(self):
        self.closed = True


def dev(index, procs, sm=None, util=50, sm_error=None):
    row = {"index": str(index), "uuid": f"GPU-{index}", "procs": procs, "util": util, "sm": sm}
    if sm_error:
        row["sm_error"] = sm_error
    return row


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def lines(out: Path, seat: str) -> list:
    return [json.loads(x) for x in (out / seat / gpu.FILE).read_text().splitlines()]


OWNERS = {100: "A", 101: "A", 200: "B"}                 # 900, 901: another user's processes on the same cards


class Attribution(unittest.TestCase):
    def test_only_the_seats_processes_count(self):
        frames = [[dev(0, {100: 2000 * MiB, 101: 500 * MiB, 900: 8000 * MiB}, sm={100: 40.0, 101: 30.0, 900: 95.0},
                       util=99),
                   dev(1, {200: 1000 * MiB, 901: 100 * MiB}, sm={901: 80.0}, util=80)]]
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            m = gpu.Meter(tmp, ["A", "B", "C"], OWNERS.get, source=FakeSource(frames), clock=clock,
                          assigned={"A": ["0"], "C": ["1"]})
            m.begin()
            m.tick()
            clock.t += 5.0
            m.tick()
            a, b, c = (lines(Path(tmp), s) for s in "ABC")
        self.assertEqual(a[0]["kind"], "start")
        self.assertEqual(a[0]["sampler"], "fake/1 driver 0.0")
        s = a[2]
        self.assertEqual((s["dt"], s["active"]), (5.0, True))
        self.assertEqual(s["busy"], 0.7)                          # 40 % + 30 %: never the other user's 95 %
        self.assertEqual(s["mem_mb"], 2500.0)                     # never the other user's 8000 MiB
        self.assertEqual(sorted(p["pid"] for p in s["procs"]), [100, 101])
        self.assertEqual(s["device_util"], {"0": 99})             # the card's total: context only
        self.assertEqual(s["others"], {"0": 1})
        self.assertEqual((b[2]["busy"], b[2]["mem_mb"], b[2]["active"]), (0.0, 1000.0, True))   # a context, no SM work
        self.assertEqual((c[2]["active"], c[2]["busy"], c[2]["mem_mb"]), (False, 0.0, 0.0))
        self.assertEqual(c[2]["device_util"], {"1": 80})          # its assigned card, someone else busy on it

    def test_device_sum_capped_and_multi_gpu(self):
        frames = [[dev(0, {100: MiB, 101: MiB}, sm={100: 70.0, 101: 60.0}), dev(1, {200: MiB}, sm={200: 50.0})]]
        owners = {100: "A", 101: "A", 200: "A"}
        with tempfile.TemporaryDirectory() as tmp:
            m = gpu.Meter(tmp, ["A"], owners.get, source=FakeSource(frames), clock=Clock())
            m.begin()
            m.tick()
            s = lines(Path(tmp), "A")[1]
        self.assertEqual(s["busy"], 1.5)                          # 100 % of card 0 (capped) + 50 % of card 1

    def test_no_per_process_utilisation(self):
        frames = [[dev(0, {100: MiB}, sm=None, sm_error="nvmlDeviceGetProcessUtilization: Not Supported (3)")]]
        with tempfile.TemporaryDirectory() as tmp:
            m = gpu.Meter(tmp, ["A", "B"], OWNERS.get, source=FakeSource(frames), clock=Clock())
            m.begin()
            m.tick()
            a, b = lines(Path(tmp), "A")[1], lines(Path(tmp), "B")[1]
        self.assertIsNone(a["busy"])
        self.assertIn("Not Supported", a["sm_error"])
        self.assertEqual(b["busy"], 0.0)                          # no process on the GPU: no work, known

    def test_sampling_errors_never_raise(self):
        frames = [RuntimeError("driver went away"), [dev(0, {100: MiB}, sm={100: 10.0})]]
        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock()
            m = gpu.Meter(tmp, ["A"], OWNERS.get, source=FakeSource(frames), clock=clock)
            m.begin()
            m.tick()
            clock.t += 5
            m.tick()
            m.stop()
            ls = lines(Path(tmp), "A")
        self.assertEqual([x["kind"] for x in ls], ["start", "error", "sample", "end"])
        self.assertEqual(ls[-1]["errors"], 1)

    def test_thread_runs_and_stops(self):
        frames = [[dev(0, {100: MiB}, sm={100: 10.0})]]
        with tempfile.TemporaryDirectory() as tmp:
            src = FakeSource(frames)
            m = gpu.Meter(tmp, ["A"], OWNERS.get, source=src, period_s=0.05).start()
            time.sleep(0.3)
            m.stop()
            ls = lines(Path(tmp), "A")
        self.assertGreaterEqual(sum(1 for x in ls if x["kind"] == "sample"), 3)
        self.assertEqual(ls[-1]["kind"], "end")
        self.assertTrue(src.closed)

    def test_no_nvml_writes_off_with_the_reason(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(gpu.NvmlSource, "__init__", side_effect=gpu.Unavailable("no NVML library")), \
                mock.patch.object(gpu.SmiSource, "__init__", side_effect=gpu.Unavailable("no nvidia-smi")), \
                mock.patch.dict(os.environ, {"EO_GPU_SAMPLER": ""}):
            m = gpu.Meter(tmp, ["A"], OWNERS.get).start()
            m.stop()
            ls = lines(Path(tmp), "A")
        self.assertEqual([x["kind"] for x in ls], ["off"])
        self.assertIn("no NVML library", ls[0]["why"])
        self.assertIn("no nvidia-smi", ls[0]["why"])

    def test_cgroup_owner(self):
        cg = {7: "0::/system.slice/docker-" + "a" * 64 + ".scope\n", 8: "12:pids:/docker/" + "b" * 64 + "\n",
              9: "0::/user.slice/user-1000.slice/session-3.scope\n"}
        owner = gpu.cgroup_owner({"A": ["a" * 64], "B": ["c" * 64, "b" * 64]})
        with mock.patch.object(gpu, "_read", side_effect=lambda p: cg.get(int(p.split("/")[2]))):
            self.assertEqual([owner(p) for p in (7, 8, 9, 10)], ["A", "B", None, None])

    def test_tree_owner_by_descent(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            owner = gpu.tree_owner({"A": [lambda: None, lambda: os.getpid()], "B": [lambda: None]})
            self.assertEqual(owner(child.pid), "A")               # the entry (here: this process) is its ancestor
            self.assertIsNone(owner(1))
        finally:
            child.kill()
            child.wait()

    def test_smi_parsing(self):
        out = {"--query-gpu=index,uuid,name,driver_version,utilization.gpu":
               "0, GPU-a, RTX, 580.1, 91\n1, GPU-b, RTX, 580.1, 0\n",
               "--query-compute-apps=gpu_uuid,pid,used_memory": "GPU-a, 100, 2000\nGPU-a, 900, 8000\nGPU-b, 200, 10\n",
               "pmon": "# gpu         pid   type     sm    mem    enc    dec\n# Idx           #    C/G      %      %"
                       "      %      %\n    0        100     C     35      5      -      -\n    0        900     C"
                       "     60     20      -      -\n    1        200     C      -      -      -      -\n"}
        src = gpu.SmiSource(run=lambda argv, timeout=30: out[argv[1]])
        d0, d1 = src.sample()
        self.assertEqual(d0["procs"], {100: 2000 * MiB, 900: 8000 * MiB})
        self.assertEqual((d0["sm"], d0["util"]), ({100: 35, 900: 60}, 91))
        self.assertEqual(d1["sm"], {})                            # "-": no utilisation in the window
        self.assertEqual(src.version, "580.1")

    def test_nvml_struct_layouts(self):
        self.assertEqual(ctypes.sizeof(gpu._ProcV2), 24)          # nvmlProcessInfo_v2_t / _v3 functions
        self.assertEqual(ctypes.sizeof(gpu._ProcV1), 16)
        self.assertEqual(ctypes.sizeof(gpu._ProcUtil), 32)        # nvmlProcessUtilizationSample_t


class Cumulative(unittest.TestCase):
    """resources.py: each snapshot row's gpu_active_s / gpu_busy_s / gpu_mem_peak_mb / gpu_samples from the lines."""

    def run_dir(self, tmp, snaps=(1000.0, 1012.0, 1030.0)):
        rd = Path(tmp)
        (rd / "controllers" / "A").mkdir(parents=True)
        (rd / "controllers" / "A" / "index.jsonl").write_text(
            "".join(json.dumps({"n": i + 1, "t": t, "digest": f"d{i}", "why": ["files"]}) + "\n"
                    for i, t in enumerate(snaps)))
        (rd / "task").mkdir()
        (rd / "task" / "taskspec.json").write_text(json.dumps({"seat_resources": {"gpus": 1}}))
        return rd

    def meter(self, rd, frames, times):
        clock = Clock(times[0])
        m = gpu.Meter(str(rd / "controllers"), ["A"], OWNERS.get, source=FakeSource(frames), clock=clock)
        m.begin()
        for t in times:
            clock.t = t
            m.tick()
        m.stop()

    def test_rows_across_snapshots(self):
        busy = [dev(0, {100: 3000 * MiB, 900: 9000 * MiB}, sm={100: 50.0, 900: 100.0})]
        idle = [dev(0, {900: 9000 * MiB}, sm={900: 100.0})]
        with tempfile.TemporaryDirectory() as tmp:
            rd = self.run_dir(tmp)
            # samples at 1000 (dt 0), 1005, 1010 busy; 1015, 1020, 1025 idle (the program exited); 1030 busy again
            self.meter(rd, [busy, busy, busy, idle, idle, idle, busy], [1000, 1005, 1010, 1015, 1020, 1025, 1030])
            rec = resources.for_seat(rd, "A")
            (rd / "world").mkdir()
            (rd / "world" / "final.json").write_text("{}")
            summ = link.finalize(rd, Path(tmp) / "store")["seats"]["A"]["resources"]
        rows = rec["snapshots"]
        self.assertEqual([r["gpu_s"] for r in rows], [0.0, 12.0, 30.0])                 # allocated
        self.assertEqual([r["gpu_active_s"] for r in rows], [0.0, 10.0, 15.0])         # used: 1005, 1010; + 1030
        self.assertEqual([r["gpu_busy_s"] for r in rows], [0.0, 5.0, 7.5])              # x 50 %, never the 100 %
        self.assertEqual([r["gpu_mem_peak_mb"] for r in rows], [3000.0, 3000.0, 3000.0])
        self.assertEqual([r["gpu_samples"] for r in rows], [1, 3, 7])
        self.assertEqual(rows[-1]["gpu_sampler"], "fake/1 driver 0.0")
        self.assertFalse([k for k in rec["unknown"] if k.startswith("gpu")])
        self.assertEqual(summ["last"]["gpu_busy_s"], 7.5)
        self.assertEqual(summ["last"]["gpu_active_s"], 15.0)

    def test_no_record_or_sampler_off_is_null_with_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = self.run_dir(tmp)
            rec = resources.for_seat(rd, "A")
            m = gpu.Meter(str(rd / "controllers"), ["A"], OWNERS.get, why_off="no NVML library (libnvidia-ml.so.1)")
            m.start()
            rec_off = resources.for_seat(rd, "A")
        for r, why in ((rec, "no GPU usage record"), (rec_off, "no NVML library")):
            last = r["snapshots"][-1]
            self.assertEqual(last["gpu_s"], 30.0)                                       # the allocation is known
            for k in resources.GPU_FIELDS:
                self.assertIsNone(last[k], k)
                self.assertIn(why, r["unknown"][k])

    def test_busy_unknown_where_the_driver_gives_no_utilisation(self):
        ok = [dev(0, {100: MiB}, sm={100: 20.0})]
        mig = [dev(0, {100: MiB}, sm=None, sm_error="Not Supported")]
        with tempfile.TemporaryDirectory() as tmp:
            rd = self.run_dir(tmp)
            self.meter(rd, [ok, ok, mig], [1000, 1010, 1020])
            rows = resources.for_seat(rd, "A")["snapshots"]
            rec = resources.for_seat(rd, "A")
        self.assertEqual(rows[1]["gpu_busy_s"], 2.0)
        self.assertIsNone(rows[2]["gpu_busy_s"])
        self.assertEqual(rows[2]["gpu_active_s"], 20.0)
        self.assertIn("Not Supported", rec["unknown"]["gpu_busy_s"])


if __name__ == "__main__":
    unittest.main()
