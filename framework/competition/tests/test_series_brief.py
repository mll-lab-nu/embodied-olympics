#!/usr/bin/env python3
"""Persistent v1 (PERSISTIMPL 11-02, Chi): mechanism A, the tournament objective in a persistent competition's brief:
the series' length, every match of it counting, a won match not ending the work, the opponents being agents that
carry their state and improve too. Goals and tools only, never technique.

    python3.11+ framework/competition/tests/test_series_brief.py
"""
from __future__ import annotations

import copy
import json
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.competition import brief  # noqa: E402

PERSISTENT = {"mode": "persistent", "persistent": {"carry": ["workspace", "home"],
                                                   "disk": {"cap": "20GiB", "mode": "soft", "warn_at": 0.8}}}
SERIAL = {"competition_id": "c-serial", "title": "the Persistent duel", "official": True,
          "entrants": [{"entrant": "a"}, {"entrant": "b"}, {"entrant": "c"}], "continuity": PERSISTENT,
          "schedule": {"strategy": "round_robin_serial@1", "params": {"cycles": 2}},
          "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}
# tonight's pilot shape: two entrants, three matches (seat orders A-B, B-A, A-B)
PILOT = {"competition_id": "c-pilot", "title": "the Persistent pilot", "official": False,
         "entrants": [{"entrant": "opus"}, {"entrant": "astra"}], "continuity": PERSISTENT,
         "schedule": {"strategy": "round_robin_serial@1",
                      "params": {"cycle_order": [["opus", "astra"], ["astra", "opus"], ["opus", "astra"]]}},
         "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}
FRESH = {"competition_id": "c-arena", "title": "the Open Arena", "official": True, "continuity": {"mode": "fresh"},
         "schedule": {"strategy": "round_robin@1"}, "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}


def taskspec(key: str) -> dict:
    return json.loads((REPO / "tasks" / key / "taskspec.json").read_text())


class Objective(unittest.TestCase):
    def test_series_length_and_improving_agent_opponents(self):
        ts = taskspec("soccer_hsl-duel-wallclock-program-lowlevel-persistent-standard")
        self.assertEqual(brief.series_length(SERIAL), 8)                          # 2 x (3 - 1) x 2 cycles
        self.assertEqual(brief.series_length(PILOT), 3)
        setup = " ".join(brief.brief(PILOT, ts)["setup"])
        self.assertIn("The series has 3 official matches for you; `game spec` says which one this is.", setup)
        self.assertIn("every match as much as the others", setup)
        self.assertIn("a match you have won does not finish your work: the next one still counts", setup)
        self.assertIn("Your opponents are agents like you: they carry their state over between their matches and keep "
                      "improving from match to match.", setup)
        pb = brief.part_b(PILOT, ts)
        self.assertIn("- The series: 3 official matches for each entrant; the ranking counts every one of them the "
                      "same.", pb)

    def test_lines_of_different_lengths(self):
        ts = taskspec("soccer_hsl-duel-wallclock-program-lowlevel-persistent-standard")
        odd = copy.deepcopy(SERIAL)
        odd["schedule"]["params"]["cycle_order"] = [["a", "b"], ["b", "a"], ["a", "c"]]
        self.assertIsNone(brief.series_length(odd))
        self.assertIn("The series has several official matches for you", " ".join(brief.brief(odd, ts)["setup"]))

    def test_fresh_brief_has_no_series_objective(self):
        ts = taskspec("soccer_hsl-duel-wallclock-program-lowlevel-standard")
        b = brief.brief(FRESH, ts)
        self.assertNotIn("series", " ".join(b["setup"]))
        self.assertIsNone(brief.series_length(FRESH))
        self.assertNotIn("The series:", brief.part_b(FRESH, ts))

    def test_no_technique_in_the_objective(self):
        ts = taskspec("soccer_hsl-duel-wallclock-program-lowlevel-persistent-standard")
        text = " ".join(brief.brief(PILOT, ts)["setup"]).lower()
        for word in ("train", "reinforcement", "ppo", "should", "tune", "imitat"):
            self.assertIsNone(re.search(r"\b" + word, text), word)


if __name__ == "__main__":
    unittest.main()
