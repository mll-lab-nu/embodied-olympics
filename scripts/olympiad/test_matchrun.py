#!/usr/bin/env python3
"""Unit tests of the MatchRun record (scripts/olympiad/matchrun.py) and run_round.py's rerun rule (fw-v1): synthetic
Harbor job directories, no docker, no model.

    python3 scripts/olympiad/test_matchrun.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matchrun  # noqa: E402

FIELDS = ("schema", "id", "taskspec", "agents", "sides", "first", "seed", "host", "pool", "harbor", "t0", "rerun_of",
          "rerun_reason", "result", "failure", "files")


def task_dir(root: Path) -> Path:
    t = root / "tasks" / "x-duel-program-standard"
    (t / "environment" / "sim").mkdir(parents=True)
    spec = {"schema": "ro-taskspec/1", "id": t.name, "variant_of": None, "options": {"timing.t0": "barrier"},
            "format": "duel", "sides": None}
    (t / "environment" / "sim" / "taskspec.json").write_text(json.dumps(spec))
    (t / "task.toml").write_text('[metadata]\nfamily = "x_duel"\n')
    return t


def trial(job: Path, name="x-duel__abc", *, final=None, reward=None, verdict=None, result=None) -> Path:
    tr = job / name
    (tr / "verifier").mkdir(parents=True)
    (tr / "trial.log").write_text("")
    for f, v in (("final.json", final), ("reward.json", reward), ("verdict.json", verdict)):
        if v is not None:
            (tr / "verifier" / f).write_text(json.dumps(v))
    if result is not None:
        (tr / "result.json").write_text(json.dumps(result))
    return tr


def run(job: Path, task: Path, *extra) -> list[dict]:
    p = subprocess.run([sys.executable, str(HERE / "matchrun.py"), "--job-dir", str(job), "--task", str(task),
                        "--seat", "A=opus", "--seat", "B=oracle", "--harbor-pin", "pin", *extra],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return [json.loads(f.read_text()) for f in sorted(job.glob("**/matchrun.json"))]


OK_RESULT = {"exception_info": None, "seats": {"A": {"exception_info": None, "agent_setup": {"finished_at": "t"}}}}


class MatchRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.task = task_dir(self.root)
        self.job = self.root / "jobs" / "r1-x-duel-s5-opusA-oracleB-20261019T000000Z"
        self.job.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_decided(self):
        trial(self.job, final={"reason": "match_over", "winner": "A", "seed": 5, "first": "B", "level": None,
                               "t0": {"epoch": 1.0, "source": "barrier", "arrivals": {"A": 0.5, "B": 1.0}},
                               "taskspec": {"overrides": {"options.timing.slowdown": 5.0}}},
              reward={"valid_trial": 1, "technical_failure": 0},
              verdict={"status": "decided", "valid_trial": True,
                       "failure": {"class": "none", "reason": None, "evidence": []}},
              result=OK_RESULT)
        (self.job.parent / (self.job.name + ".pool")).write_text("RCB_SIM_CPUS=0-3\nRCB_POOL_CPUS_A=4-9\n"
                                                                 "RCB_POOL_CPUS_B=10-15\nRCB_POOL_GPU_B=1\n")
        mr, = run(self.job, self.task, "--seed-tag", "5")
        for k in FIELDS:
            self.assertIn(k, mr)
        self.assertRegex(mr["id"], r"^mr-[0-9a-f]{12}$")
        sha = hashlib.sha256((self.task / "environment" / "sim" / "taskspec.json").read_bytes()).hexdigest()
        self.assertEqual(mr["taskspec"]["sha256"], sha)
        self.assertEqual(mr["taskspec"]["overrides"], {"options.timing.slowdown": 5.0})
        self.assertEqual(mr["result"], {"status": "decided", "reason": "match_over", "winner": "A", "valid_trial": True,
                                        "sides": {}})
        self.assertEqual(mr["failure"]["class"], "none")
        self.assertEqual(mr["seed"], {"kind": "plain", "value": 5, "cell": "duel"})
        self.assertEqual(mr["first"], "B")
        self.assertEqual(mr["pool"], {"sim": {"cpus": "0-3"}, "A": {"gpu": None, "cpus": "4-9"},
                                      "B": {"gpu": "1", "cpus": "10-15"}})
        self.assertEqual(mr["agents"]["A"]["harness"], "claude-code")
        self.assertEqual(len(mr["agents"]["A"]["entry_sha256"]), 64)
        self.assertEqual(mr["t0"]["source"], "barrier")
        self.assertEqual(mr["harbor"]["trial"], "x-duel__abc")
        self.assertEqual(mr["seats"]["A"], {"side": "A", "status": None, "harbor_exception": None,
                                            "session_ended_before_match_end_s": None})
        again, = run(self.job, self.task, "--seed-tag", "5")
        self.assertEqual(again["id"], mr["id"])               # the same match, the same id

    def test_seat_status_and_side_outcome_void_when_void(self):
        """FWTEAM 10-20: each seat's status and Harbor exception, each side's result; a void match (here a no_session
        no_show whose final.json predates the FWTEAM fix and still names a forfeit) has every side void."""
        ss = {"A": {"state": "finished", "why": "no_show", "k": 0}, "B": {"state": "timed_out", "why": "no_show", "k": 0}}
        trial(self.job, final={"reason": "no_show", "seed": 5, "seat_status": ss, "winner": "A",
                               "side_outcome": {"A": {"result": "won", "place": 1, "why": "forfeit:no_show"},
                                                "B": {"result": "forfeit", "place": 2, "why": "no_show"}}},
              reward={"valid_trial": 0, "technical_failure": 1},
              verdict={"status": "void", "valid_trial": False,
                       "failure": {"class": "infrastructure", "reason": "no_session", "evidence": []}},
              result={"exception_info": None, "seats": {
                  "A": {"exception_info": None, "agent_setup": {"finished_at": "t"}},
                  "B": {"exception_info": {"exception_type": "NonZeroAgentExitCodeError"},
                        "agent_setup": {"finished_at": "t"}}}})
        mr, = run(self.job, self.task)
        self.assertEqual(mr["seats"]["B"], {"side": "B", "status": ss["B"], "harbor_exception": "NonZeroAgentExitCodeError",
                                            "session_ended_before_match_end_s": None})
        self.assertEqual({v["result"] for v in mr["result"]["sides"].values()}, {"void"})   # the one per-side record
        self.assertNotIn("side_outcome", mr)
        self.assertIsNone(mr["result"]["winner"])
        self.assertEqual(mr["failure"]["class"], "infrastructure")

    def test_session_ended_early_is_recorded(self):
        """FWTEAM 10-20: a seat whose Harbor execution ended 840 s before the episode's end row (a seat container
        stopped in play) is recorded; one that ended with the match is not; the result stands."""
        tr = trial(self.job, final={"reason": "match_over", "winner": "B", "seed": 5},
                   reward={"valid_trial": 1}, verdict={"status": "decided", "valid_trial": True,
                                                       "failure": {"class": "none", "reason": None, "evidence": []}},
                   result={"exception_info": None, "seats": {
                       "A": {"exception_info": None, "agent_setup": {"finished_at": "t"},
                             "agent_execution": {"finished_at": "2026-10-20T06:52:04.397974Z"}},
                       "B": {"exception_info": None, "agent_setup": {"finished_at": "t"},
                             "agent_execution": {"finished_at": "2026-10-20T07:06:01Z"}}}})
        from datetime import datetime, timezone
        end = datetime(2026, 10, 20, 7, 6, 4, 397974, tzinfo=timezone.utc).timestamp()
        (tr / "verifier" / "episode.jsonl").write_text(json.dumps({"ev": "end", "ts": end, "reason": "match_over"}) + "\n")
        mr, = run(self.job, self.task)
        self.assertEqual(mr["seats"]["A"]["session_ended_before_match_end_s"], 840.0)
        self.assertIsNone(mr["seats"]["B"]["session_ended_before_match_end_s"])
        self.assertEqual(mr["result"]["status"], "decided")

    def test_hidden_seed_never_its_value(self):
        trial(self.job, final={"reason": "match_over", "seed": -1, "seed_proof": {"commitment": "c" * 64, "index": 7}},
              reward={"valid_trial": 1}, result=OK_RESULT)
        mr, = run(self.job, self.task, "--seed-tag", "h7")
        self.assertEqual(mr["seed"], {"kind": "hidden", "index": 7, "commitment": "c" * 64, "cell": "duel"})
        self.assertNotIn("value", mr["seed"])

    def test_harbor_environment_failure(self):
        trial(self.job, result={"exception_info": {"exception_type": "EnvironmentStartTimeoutError",
                                                   "exception_message": "compose up"}, "seats": {}})
        mr, = run(self.job, self.task)
        self.assertEqual((mr["result"]["status"], mr["failure"]["class"]), ("void", "infrastructure"))
        self.assertIn("EnvironmentStartTimeoutError", mr["failure"]["reason"])

    def test_agent_timeout_is_not_infrastructure(self):
        trial(self.job, final={"reason": "abandoned"}, reward={"valid_trial": 1, "abandoned": 1},
              verdict={"status": "decided", "valid_trial": True,
                       "failure": {"class": "agent", "reason": "abandoned", "evidence": []}},
              result={"exception_info": None, "seats": {"A": {"exception_info": {
                  "exception_type": "AgentTimeoutError", "exception_message": "t"}, "agent_setup": {"finished_at": "t"}}}})
        mr, = run(self.job, self.task)
        self.assertEqual((mr["result"]["status"], mr["failure"]["class"]), ("decided", "agent"))

    def test_stale_task_reward_flags(self):
        (self.task / "environment" / "sim" / "taskspec.json").unlink()
        trial(self.job, final={"reason": "collected"}, reward={"valid_trial": 0, "proxy_error": 1}, result=OK_RESULT)
        mr, = run(self.job, self.task)
        self.assertIsNone(mr["taskspec"])
        self.assertEqual((mr["result"]["status"], mr["failure"]["class"]), ("void", "external_provider"))

    def test_no_trial(self):
        mr, = run(self.job, self.task)
        self.assertEqual(mr["failure"]["class"], "infrastructure")
        self.assertTrue((self.job / "matchrun.json").is_file())

    def test_no_harbor(self):
        trial(self.job, final={"reason": "match_over"}, reward={"valid_trial": 1},
              verdict={"status": "decided", "valid_trial": True, "failure": {"class": "none", "reason": None,
                                                                             "evidence": []}})
        mr, = run(self.job, self.task, "--no-harbor")
        self.assertEqual((mr["result"]["status"], mr["harbor"]), ("decided", None))

    def test_rerun_rule(self):
        sys.path.insert(0, str(HERE.parents[1] / "players"))
        import run_round
        self.assertEqual(run_round.rerun_wanted({"valid_trial": 1}, None)[0], False)
        self.assertEqual(run_round.rerun_wanted(None, None)[0], True)          # no MatchRun: infrastructure
        for cls, want in (("infrastructure", True), ("external_provider", True), ("agent", False), ("none", False)):
            mr = {"failure": {"class": cls, "reason": "r"}}
            self.assertEqual(run_round.rerun_wanted({"valid_trial": 0}, mr)[0], want, cls)


if __name__ == "__main__":
    unittest.main()
