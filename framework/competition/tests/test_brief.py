#!/usr/bin/env python3
"""The competition's brief and Part B (framework/competition/brief.py; the unified instruction of 10-30) and how the
backends hand them to a seat (framework/backends/model_seats.py instruction / seat_rules).

    python3.11+ framework/competition/tests/test_brief.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from framework.backends import model_seats as ms  # noqa: E402
from framework.competition import brief  # noqa: E402
from framework.task import instruction, rules as task_rules, season  # noqa: E402

LEAGUE = {"competition_id": "c-league", "title": "the Championship", "official": True,
          "continuity": {"mode": "persistent", "persistent": {"carry": ["workspace", "home"],
                                                              "disk": {"cap": "20GiB", "mode": "soft", "warn_at": 0.8}}},
          "schedule": {"strategy": "round_robin_serial@1"}, "aggregate": {"rule": "league_table@1"}}
ARENA = {"competition_id": "c-arena", "title": "the Open Arena", "official": True, "continuity": {"mode": "fresh"},
         "schedule": {"strategy": "round_robin@1"}, "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}


def task(key: str) -> tuple[dict, str, str]:
    d = REPO / "tasks" / key
    return json.loads((d / "taskspec.json").read_text()), (d / "instruction.md").read_text(), key


class Brief(unittest.TestCase):
    def test_league_engineer_legged_names_the_gait_score(self):
        ts, text, key = task("soccer_hsl-duel-wallclock-program-lowlevel-standard")
        self.assertTrue(season.gait_tiebreak(ts))
        b = brief.brief(LEAGUE, ts)
        rules = " ".join(b["rules"])
        self.assertIn("a win scores 3 points in the standings, a draw 1, a loss 0", rules)
        self.assertIn("then a gait score measured on your robots' walking (defined in `game rules`; it never changes "
                      "the result of any match), then lots.", rules)
        self.assertIn("keep improving", " ".join(b["setup"]))
        out = instruction.compose(text, b)
        self.assertNotIn(instruction.ADHOC_RULES, out)
        self.assertIn("the Championship", out)
        pb = brief.part_b(LEAGUE, ts)
        self.assertTrue(pb.startswith(task_rules.PART_B))
        self.assertIn("6. the gait score", pb)
        self.assertIn("fouls: every penalty the referee calls", pb)
        self.assertIn("Persistent:", pb)

    def test_athlete_and_arena_have_no_gait(self):
        ts, text, _ = task("soccer_hsl-duel-wallclock-program-standard")
        self.assertNotIn("gait", " ".join(brief.brief(LEAGUE, ts)["rules"]))
        b = brief.brief(ARENA, ts)
        self.assertIn("Bradley-Terry", " ".join(b["rules"]))
        self.assertIn("start each match fresh", " ".join(b["setup"]))
        self.assertNotIn("gait", brief.part_b(ARENA, ts))
        self.assertIn("Fresh:", brief.part_b(ARENA, ts))

    def test_wheeled_league_has_cards_not_gait(self):
        ts, _, _ = task("soccer_ssl-duel-wallclock-program-lowlevel-standard")
        r = " ".join(brief.brief(LEAGUE, ts)["rules"])
        self.assertIn("fewest card points", r)
        self.assertNotIn("gait", r)

    def test_backends_hand_it_to_the_seat(self):
        ts, text, _ = task("tabletennis-duel-wallclock-program-lowlevel-standard")
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "environment" / "seat").mkdir(parents=True)
            (t / "environment" / "sim").mkdir(parents=True)          # the core's options record: not the TaskSpec
            (t / "environment" / "sim" / "taskspec.json").write_text(json.dumps({"schema": "ro-taskspec/1"}))
            (t / "taskspec.json").write_text(json.dumps(ts))
            (t / "instruction.md").write_text(text)
            (t / "environment" / "seat" / "RULES.md").write_text(task_rules.PART_A + "\n\nrules\n")
            self.assertEqual(ms.instruction(t, {}), text)                   # ad hoc: the frozen file
            self.assertIsNone(ms.seat_rules(t, None))
            seat = ms.instruction(t, {}, ARENA)
            self.assertIn("the Open Arena", seat)
            self.assertNotIn(instruction.ADHOC_SETUP, seat)
            r = ms.seat_rules(t, ARENA)
            self.assertLess(r.index(task_rules.PART_A), r.index(task_rules.PART_B))


if __name__ == "__main__":
    unittest.main()
