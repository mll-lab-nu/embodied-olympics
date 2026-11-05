#!/usr/bin/env python3
"""tools/fullload.py on synthetic Run directories (no container): pass, a failed integrity check, an idle seat, the
record and the host rows. python3 tools/test_fullload.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fullload  # noqa: E402


def run_dir(root: Path, integrity="pass", busy=8.0, cpus=8, valid=True, gpus=0, gpu_ok=True, mem_mb=1600, held=1.0,
            mem_error=None, oom=0, protocol="realtime") -> Path:
    d = root / "R" / "run-1"
    (d / "world").mkdir(parents=True)
    (d / "task").mkdir()
    (d / "run.json").write_text(json.dumps({"run_id": "R/run-1", "backend": {"id": "apptainer-x-local"}}))
    (d / "verdict.json").write_text(json.dumps({"valid": valid, "termination": "completed", "faults": [],
                                                "checks": {"integrity": integrity}}))
    (d / "world" / "final.json").write_text(json.dumps({"sport": "soccer_ssl", "integrity": {
        "world_lag_p99_s": 0.02, "world_lag_max_s": 0.05, "late_step_p99_s": 0.02}}))
    tol = {"world_lag_p99_s": 0.5} if protocol == "realtime" else {"world_lag_p99_s": "n/a"}
    (d / "task" / "taskspec.json").write_text(json.dumps({"task_key": "t-duel", "sport": "soccer_ssl",
                                                          "protocol": protocol,
                                                          "timing": {"slowdown": 1}, "seat_resources": {"gpus": gpus},
                                                          "integrity": {"tolerance": tol}}))
    (d / "fixture.json").write_text(json.dumps({"seats": {"A": {}, "B": {}}, "task": {"key": "t-duel",
                                                                                       "release": "sha256:ab"}}))
    for s in ("A", "B"):
        ld = d / "seats" / s / "agent" / "load"
        ld.mkdir(parents=True)
        plan = {"cpus": cpus, "gpu": bool(gpus), "mem_mb": mem_mb, "mem_fraction": 0.5,
                "memory": {"mb": 2 * mem_mb, "source": "declared"}}
        if mem_error:
            plan["mem_error"] = mem_error
        (ld / "plan.json").write_text(json.dumps(plan))
        for i in range(cpus):
            per = mem_mb / cpus * held
            rep = {"i": i, "cpu_s": 100.0 * busy / cpus, "wall_s": 100.0, "rss_mb": per, "rss_peak_mb": per}
            if i == 0:
                rep["cgroup"] = {"memory.current": 2.0 * mem_mb, "memory.events": {"oom": oom, "oom_kill": oom}}
            (ld / f"cpu{i}.json").write_text(json.dumps(rep))
        if gpus:
            (ld / "gpu.json").write_text(json.dumps({"gpu": "G", "matmuls": 50} if gpu_ok else {"gpu": None,
                                                                                                "error": "no torch"}))
    return d


class FullLoad(unittest.TestCase):
    def test_pass_fail_record_host_rows(self):
        with tempfile.TemporaryDirectory() as t:
            r = fullload.judge(run_dir(Path(t)), "c4d-96/48vcpu")
            self.assertEqual(r["result"], "pass", r["why"])
            self.assertEqual((r["seats"], r["load"]["A"]["busy_cores"]), (2, 8.0))
            self.assertEqual(r["load"]["A"]["mem_rss_peak_mb"], 1600.0)
            repo = Path(t) / "repo"
            (repo / "sports" / "soccer_ssl").mkdir(parents=True)
            p = fullload.record("soccer_ssl", [r], repo)
            rec = json.loads(p.read_text())
            self.assertEqual((rec["schema"], [x["task_key"] for x in rec["rows"]]), ("eo-fullload/1", ["t-duel"]))
            self.assertEqual(fullload.host_rows([r])[0], {"backend": "apptainer", "sport": "soccer_ssl", "slowdown": 1,
                                                          "seats": 2, "result": "pass", "report": r["report"],
                                                          "task": "t-duel"})
        for kw, word in ((dict(integrity="fail"), "integrity"), (dict(busy=4.0), "busy cores"),
                         (dict(valid=False), "not valid"), (dict(gpus=1, gpu_ok=False), "GPU burner"),
                         (dict(mem_mb=0, mem_error="no memory budget: x"), "no memory load"),
                         (dict(mem_mb=0), "no memory budget"), (dict(held=0.5), "MB of the"),
                         (dict(oom=1), "OOM kill")):
            with tempfile.TemporaryDirectory() as t:
                r = fullload.judge(run_dir(Path(t), **kw), "m")
                self.assertEqual(r["result"], "fail")
                self.assertTrue(any(word in w for w in r["why"]), r["why"])

    def test_turn_based_integrity_na(self):
        """Chi 11-05: a turn-based Task's timing tolerances are n/a, so its integrity check n/a is no failure (the
        load criteria still are); a realtime Task's integrity check n/a still fails the row."""
        with tempfile.TemporaryDirectory() as t:
            r = fullload.judge(run_dir(Path(t), integrity="n/a", protocol="turn"), "m")
            self.assertEqual(r["result"], "pass", r["why"])
        with tempfile.TemporaryDirectory() as t:
            r = fullload.judge(run_dir(Path(t), integrity="n/a", protocol="turn", busy=4.0), "m")
            self.assertEqual(r["result"], "fail")
            self.assertFalse(any("integrity" in w for w in r["why"]), r["why"])
        with tempfile.TemporaryDirectory() as t:
            r = fullload.judge(run_dir(Path(t), integrity="n/a"), "m")
            self.assertIn("integrity check n/a", r["why"])


if __name__ == "__main__":
    unittest.main()
