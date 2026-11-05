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


class SoloSeries(unittest.TestCase):
    """PERSIST4 (Chi 11-03): a persistent solo series (open_board_serial@1; a time trial, a trick show): the series'
    length is the seed list's, nothing is said of opponents, and the objective names no win."""
    SOLO = {"competition_id": "c-solo", "title": "the Persistent time trial", "official": True,
            "entrants": [{"entrant": "a"}, {"entrant": "b"}], "continuity": PERSISTENT,
            "schedule": {"strategy": "open_board_serial@1",
                         "params": {"seeds_per_entrant": 3,
                                    "seeds": ["hidden-pool/trial/1", "hidden-pool/trial/4", "hidden-pool/trial/7"]}},
            "aggregate": {"rule": "mean_score@1"}}

    def test_solo_series_brief(self):
        from framework.competition import dryrun  # noqa: PLC0415
        ts = dryrun.demo_tasks()["trial-demo-engineer-persistent"][0]
        self.assertEqual(brief.series_length(self.SOLO), 3)
        b = brief.brief(self.SOLO, ts)
        setup = " ".join(b["setup"])
        self.assertIn("The series has 3 official matches for you", setup)
        self.assertIn("a good result in one match does not finish your work: the next one still counts", setup)
        self.assertNotIn("opponent", setup.lower())
        self.assertNotIn("won", setup)
        self.assertIn("every entrant plays the same seeds in the same order", " ".join(b["rules"]))
        pb = brief.part_b(self.SOLO, ts)
        self.assertIn("- The series: 3 official matches for each entrant", pb)
        self.assertNotIn("Your opponents carry", pb)


class RuleAwareObjective(unittest.TestCase):
    """The series sentence follows the aggregation rule (EVALOPS 11-03): each rule's brief and Part B, rendered for a
    persistent board, never say a ranking rule the board does not use."""
    EQUAL = ("every match as much as the others", "counts every one of them the same")
    LAST = ("result in the last match of the series", "the result in the last of them",
            "your result in the last of them")

    def boards(self):
        from framework.competition import dryrun  # noqa: PLC0415
        duel = dryrun.demo_taskspec("duel-demo-engineer-persistent", sides=[dryrun._side("A", "r1"),
                                    dryrun._side("B", "r2")], first=["A", "B"], cell="duel-demo",
                                    continuity="persistent")
        solo = dryrun.demo_taskspec("trial-demo-engineer-persistent", fmt="trial", result="score",
                                    sides=[dryrun._side("A", "r1")], first=["A"], cell="trial-demo",
                                    continuity="persistent")
        six = [{"entrant": n} for n in "abcdef"]
        solo_board = {"competition_id": "c-solo", "title": "the solo series", "official": True, "entrants": six,
                      "continuity": PERSISTENT,
                      "schedule": {"strategy": "open_board_serial@1",
                                   "params": {"seeds": [f"hidden-pool/t/{i}" for i in (1, 2, 3)]}}}
        return {
            "last_round@1": (dict(solo_board, aggregate={"rule": "last_round@1"}), solo),
            "best_round@1": (dict(solo_board, aggregate={"rule": "best_round@1"}), solo),
            "mean_round@1": (dict(solo_board, aggregate={"rule": "mean_round@1"}), solo),
            "mean_score@1": (dict(solo_board, aggregate={"rule": "mean_score@1"}), solo),
            "points_table@1 (knockout)": ({"competition_id": "c-ko", "title": "the duel board", "official": True,
                                           "entrants": six, "continuity": PERSISTENT,
                                           "schedule": {"strategy": "round_robin_knockout_serial@1", "params": {}},
                                           "aggregate": {"rule": "points_table@1"}}, duel),
            "heats_final@1": ({"competition_id": "c-hf", "title": "the race board", "official": True,
                               "entrants": six, "continuity": PERSISTENT,
                               "schedule": {"strategy": "heats_final@1",
                                            "params": {"advance": 2, "trial": {"seeds": ["hidden-pool/t/1"]}}},
                               "aggregate": {"rule": "heats_final@1"}}, duel),
            "pairwise_matrix+bradley_terry@1": (SERIAL, duel),
        }

    def text(self, comp, ts) -> str:
        b = brief.brief(comp, ts)
        return " ".join(b["rules"] + b["setup"]) + "\n" + brief.part_b(comp, ts)

    def test_no_contradiction(self):
        for name, (comp, ts) in self.boards().items():
            with self.subTest(rule=name):
                t = self.text(comp, ts)
                if name == "last_round@1":
                    self.assertIn("ranked by their result in the last match of the series", t)
                    self.assertIn("Your final ranking is your result in the last match of the series, and your best "
                                  "match of the series breaks a tie there", t)
                    self.assertIn("the ranking is your result in the last of them, your best one breaking a tie", t)
                    for x in self.EQUAL + ("mean score",):
                        self.assertNotIn(x, t)
                elif name == "best_round@1":           # Chi 11-04 (the stunt car's series)
                    self.assertIn("ranked by their best match of the series", t)
                    self.assertIn("Your final ranking is your best match of the series, and your second-best match "
                                  "breaks a tie there", t)
                    self.assertIn("the ranking is your best result among them, your second best breaking a tie", t)
                    for x in self.EQUAL + self.LAST + ("mean score",):
                        self.assertNotIn(x, t)
                elif name == "mean_round@1":           # Chi 11-04 PM (every solo sport of the release)
                    self.assertIn("ranked by the mean of their results over all the matches of the series, a match "
                                  "without a valid result counting 0", t)
                    self.assertIn("Your final ranking is the mean of your results over all the matches of the series, "
                                  "a match without a valid result counting 0, and your best match breaks a tie there",
                                  t)
                    self.assertIn("the ranking is the mean of your results over all of them (a match without a valid "
                                  "result counts 0), your best one breaking a tie there", t)
                    for x in self.EQUAL + self.LAST + ("second-best", "second best"):
                        self.assertNotIn(x, t)
                elif name in ("mean_score@1", "pairwise_matrix+bradley_terry@1"):
                    self.assertIn("every match as much as the others", t)
                    for x in self.LAST:
                        self.assertNotIn(x, t)
                else:                                  # knockout and heats: stage-wise, never "all matches the same"
                    for x in self.EQUAL + self.LAST:
                        self.assertNotIn(x, t)
                    if "knockout" in name:
                        self.assertIn("counts the same for your round-robin place", t)
                        self.assertIn("the knockout decides the medals", t)
                    else:
                        self.assertIn("the final decides the places", t)


if __name__ == "__main__":
    unittest.main()
