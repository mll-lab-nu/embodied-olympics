#!/usr/bin/env python3
"""Unit tests of tools/conformance.py (fw-v1) without docker: the case table, the seat helper's code, and the verdicts
of the barrier, rate and idempotency checks on recorded numbers.

    python3.11+ tools/tests/test_conformance.py
"""
from __future__ import annotations

import ast
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import conformance as C  # noqa: E402
import generate  # noqa: E402


def fake_run(tmp: Path, seats=("A", "B"), **a):
    task = types.SimpleNamespace(path=tmp / "task", env_dir=tmp / "task" / "environment", seats=[(s, s) for s in seats],
                                 turn=False)
    (task.env_dir / "sim").mkdir(parents=True)
    (task.env_dir / "sim" / "taskspec.json").write_text(json.dumps({"timing": {"prepare_s": 1800}}))
    args = types.SimpleNamespace(checks=[], barrier_gap=20.0, env_over={}, case_conf={}, **a)
    run = C.Run(args, task, tmp / "out")
    (run.out / "data").mkdir(parents=True)
    return run


class Cases(unittest.TestCase):
    def test_table(self):
        cases = C.cases()
        self.assertEqual(sorted(cases), ["P0", "P1", "P3", "P4", "P5"])
        for name, c in cases.items():
            self.assertTrue(set(c["checks"]) <= set(C.ALL_CHECKS), name)
            if "/" not in c["task"]:                 # a generated task of the sport
                self.assertIn(c["task"], dict(generate.tasks_of(c["sport"])), name)
        rated = [c for c in cases.values() if "rate" in c["checks"]]
        self.assertTrue(rated and all("act" in c["rate"] for c in rated))
        self.assertIn("barrier", cases["P1"]["checks"])
        self.assertIn("idempotency", cases["P4"]["checks"])
        self.assertTrue(all("manifest" in c["checks"] for c in cases.values()))

    def test_seat_helper_parses(self):
        tree = ast.parse(C.SEAT_PY)
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({"cmd_session", "cmd_rate", "cmd_idem", "cmd_idle", "cmd_status"} <= names)


class Capacity(unittest.TestCase):
    def test_too_small_host_is_skipped(self):
        """A task sized for the 48-vCPU machine on a 32-thread host: NoCapacity at once (no wait, no pool_alloc call)."""
        with tempfile.TemporaryDirectory() as tmp:
            compose = Path(tmp) / "docker-compose.yaml"
            compose.write_text("x: ${RCB_SIM_CPUS:-1-6,25-30}\na: ${RCB_POOL_CPUS_A:-8-15,32-39}\n"
                               "b: ${RCB_POOL_CPUS_B:-16-23,40-47}\n")
            orig = C.task_cpus
            C.task_cpus = lambda c: (44, 32)
            try:
                with self.assertRaises(C.NoCapacity) as e:
                    C.alloc_pool("t", compose, wait_s=0)
            finally:
                C.task_cpus = orig
            self.assertIn("needs 44 logical CPUs", str(e.exception))
            need, have = C.task_cpus(compose)
            self.assertEqual(need, 44)

    def test_skip_row_and_exit_code(self):
        rows = [C.row("stack", None, {"stack": "programs", "skipped": "no capacity"}, "skipped: no capacity (x)"),
                C.row("golden", True, {"cases": 2})]
        md = C.markdown({"case": "P1", "task": "t", "started": "", "host": "h", "checks": ["ready"]}, rows)
        self.assertIn("| stack | SKIP |", md)
        self.assertEqual(C.SKIPPED_NO_CAPACITY, 3)


class Verdicts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_barrier(self):
        run = fake_run(self.root)
        t0 = 1000.0
        run.barrier_data = {"t_session": {"A": 980.0, "B": 999.8}, "early_start": {"http": 409},
                            "sessions": {"A": {"t0": t0, "t_reply": 1000.3, "deadlines": {"prepare_left_s": 1799.7}},
                                         "B": {"t0": t0, "t_reply": 1000.2, "deadlines": {"prepare_left_s": 1799.8}}},
                            "status": {"A": {"t": 1010.0, "deadlines": {"prepare_left_s": 1790.2}},
                                       "B": {"t": 1011.0, "deadlines": {"prepare_left_s": 1789.0}}}}
        run.final = {"t0": {"epoch": t0, "source": "barrier", "arrivals": {"A": 980.1, "B": 999.9}}}
        (run.out / "data" / "episode.jsonl").write_text(json.dumps({"ev": "t0", "epoch": t0, "source": "barrier"}) + "\n")
        self.assertTrue(run.barrier_check()["pass"])
        run.barrier_data["early_start"] = {"http": 200}           # a start before the last session must be refused
        self.assertFalse(run.barrier_check()["pass"])
        run.barrier_data["early_start"] = {"http": 409}
        run.final["t0"]["source"] = "barrier_timeout"
        self.assertFalse(run.barrier_check()["pass"])

    def test_wait_new_act(self):
        """deploy: after the swap the run waits for the new process's first act (badminton (G1) at skill level acts
        once per shot, 11-06 P0: no act within the fixed 30 s)."""
        run = fake_run(self.root, seats=("A",), after_swap=0.0, after_swap_max=12.0)
        run.svc, run.new_pid = {"A": "player"}, 482
        reads = iter(["", json.dumps({"ep": "act", "pid": 58, "t0": 2e9}) + "\n",
                      json.dumps({"ep": "act", "pid": 482, "t0": 2e9}) + "\n"])
        run.stack = types.SimpleNamespace(read=lambda svc, path: next(reads, ""))
        slept = []
        orig = C.time.sleep
        C.time.sleep = lambda s: slept.append(s)
        try:
            run.wait_new_act(1e9)                # t_swap long ago: end = t_swap + 12 s is past -> no wait at all
            self.assertEqual(slept, [])
            run.wait_new_act(C.time.time())
        finally:
            C.time.sleep = orig
        self.assertEqual(len(slept), 2)          # two reads without the new pid's act, the third has it

    def test_rate(self):
        run = fake_run(self.root, seats=("A",))
        mode = {"acts": 3000, "requests_per_s": 50.0, "n429": 0, "measured": 3000, "within_share": 0.995}
        run.rate_data = {"modes": {"separate": dict(mode), "batch": dict(mode)}, "limits": {"rate_per_s": 135}}
        self.assertTrue(run.rate_check()["pass"])
        run.rate_data["modes"]["batch"]["n429"] = 1
        self.assertFalse(run.rate_check()["pass"])
        run.rate_data["modes"]["batch"].update(n429=0, within_share=0.98)
        self.assertFalse(run.rate_check()["pass"])

    def test_rate_lag_without_a_declared_delay(self):
        """With D = 0 the core's act reply has no seen_step; the seat helper measures the lag from the
        reply's wall_s_after_request in control periods (before: nothing measured, within None, the check failed)."""
        ns = {}
        exec(compile(C.SEAT_PY.split("\ndef main", 1)[0], "seat", "exec"), ns)
        rows = ns["act_row"](200, {"took_effect": {"step": 41, "wall_s_after_request": 0.18}}, 0.0, 0.2, 1)
        self.assertEqual((rows[0]["seen"], rows[0]["w"]), (None, 0.18))
        self.assertIn("math.ceil(r[\"w\"] / period", C.SEAT_PY)
        self.assertRegex(C.SEAT_PY, r"\nimport [^\n]*\bmath\b")

    def test_idempotency(self):
        run = fake_run(self.root, seats=("A",))
        rep = {"http": 200, "duplicate": None, "took_effect": 40}
        run.idem_data = {"seq": {"id": "s", "first": dict(rep), "second": dict(rep, duplicate=True)},
                         "par": {"id": "p", "replies": [dict(rep, took_effect=50), dict(rep, took_effect=50,
                                                                                         duplicate=True)]}}
        rows = [{"ev": "act_received", "request_id": "s"}, {"ev": "act_duplicate", "request_id": "s"},
                {"ev": "act_received", "request_id": "p"}, {"ev": "act_duplicate", "request_id": "p"}]
        (run.out / "data" / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertTrue(run.idempotency_check()["pass"])
        rows.append({"ev": "act_received", "request_id": "s"})       # applied twice
        (run.out / "data" / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertFalse(run.idempotency_check()["pass"])

    def test_idempotency_runs_before_rate(self):
        """fw-nightly P4 (10-29 .. 11-06): after the rate program's minute the drone's flight was over and every
        idempotency act got 409; the synthetic stack sends the idempotency acts first."""
        run = fake_run(self.root, seats=("A",))
        run.checks, run.case, run.svc = ["rate", "idempotency"], {"rate": {"act": {"type": "noop"}, "seconds": 1}}, \
            {"A": "player"}
        order = []
        run.stack = types.SimpleNamespace(prepare=lambda: None, limits_row=lambda: {}, up=lambda: None,
                                          cp_in=lambda *a: None, exec=lambda *a, **k: None)
        run.seat_py = lambda seat, cmd, timeout=0: order.append(cmd.split()[0]) or {"ok": True}
        run.end_match = lambda: None
        run.run_synth()
        self.assertEqual(order, ["spec", "idem", "rate"])


if __name__ == "__main__":
    unittest.main()
