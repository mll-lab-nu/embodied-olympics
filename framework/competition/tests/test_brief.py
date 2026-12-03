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
          "schedule": {"strategy": "round_robin_serial@1", "params": {"draws": "allowed"}},
          "aggregate": {"rule": "league_table@1"}}
ARENA = {"competition_id": "c-arena", "title": "the Open Arena", "official": True, "continuity": {"mode": "fresh"},
         "schedule": {"strategy": "round_robin@1"}, "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}


def task(key: str) -> tuple[dict, str, str]:
    """A Task's TaskSpec and instruction by directory id: a committed Engineer Task from tasks/, an Athlete Task
    (not committed: unranked) written on demand into build/tasks/ (tools/generate.py ensure)."""
    from framework.run import tasks as run_tasks  # noqa: PLC0415
    d = run_tasks.locate(key)
    return json.loads((d / "taskspec.json").read_text()), (d / "instruction.md").read_text(), key


class Brief(unittest.TestCase):
    def test_league_engineer_legged_names_the_gait_score(self):
        ts, text, key = task("soccer_hsl-duel-engineer-standard")
        self.assertTrue(season.gait_tiebreak(ts))
        b = brief.brief(LEAGUE, ts)
        rules = " ".join(b["rules"])
        self.assertIn("a win scores 3 points in the standings, a draw 1, a loss 0", rules)
        self.assertIn("then a gait score that measures how natural (human-like) your robots' walking is (defined in "
                      "`game rules`; it never changes the result of any match, but it can decide your league ranking "
                      "when the earlier criteria are level), then lots.", rules)
        self.assertIn("keep improving", " ".join(b["setup"]))
        out = instruction.compose(text, b)
        self.assertNotIn(instruction.ADHOC_RULES, out)
        self.assertIn("the Championship", out)
        pb = brief.part_b(LEAGUE, ts)
        self.assertTrue(pb.startswith(task_rules.PART_B))
        self.assertIn("6. the gait score", pb)
        self.assertIn("fouls: every penalty the referee calls", pb)
        self.assertIn("Persistent:", pb)

    def test_draws_and_review_windows_by_reason(self):
        """core 0.5.2 (#448/#449): a Task with a draw point ends a level round-robin match as a draw (no shoot-out),
        and a review window by reason (half time) appears in chapter 3."""
        import copy
        ts, text, _ = task("soccer_hsl-duel-engineer-standard")
        ts = copy.deepcopy(ts)
        ts["scoring"]["draws"] = {"after": "full_time", "allowed_by": "fixture"}
        b = brief.brief(LEAGUE, ts)
        self.assertNotIn("shoot-out", " ".join(b["rules"]))            # the winner line states the draw (10-30)
        self.assertIn("ends there as a draw: no shoot-out", brief.part_b(LEAGUE, ts))
        self.assertIn("level at full time (end of regular time) ends there as a draw", brief.part_b(LEAGUE, ts))
        self.assertEqual(season.draw_point_text("goals"), "at full time (end of regular time)")
        self.assertEqual(season.draw_point_text("extra_time"), "after extra time")
        old, new = b["win"]
        self.assertIn("ends as a draw", new)
        self.assertNotRegex(new, r"shoot-?out|penalt|sudden|coin toss|no draws")
        self.assertNotIn("win", brief.brief(ARENA, ts))                # an Arena match is decided: the frozen line
        self.assertIn("shoot-out", instruction.win_line(ts, False, False))
        from framework.task import prompt_lint  # noqa: F401  (the lint's expectation follows the same field)
        ts["review"]["windows_s"] = {"half_time": 600.0}
        sys.path.insert(0, str(REPO / "tools"))
        import generate as g, sportlib  # noqa: E401
        d = sportlib.decl("soccer_hsl")
        t = dict(g.tasks_of("soccer_hsl"))["soccer_hsl-duel-engineer-standard"]
        ctx = g.task_context(d, t, "soccer_hsl-duel-engineer-standard")
        out = instruction.render(ts, d, t, ctx)
        self.assertIn("; at half time, up to 600 s.", out)
        self.assertEqual(prompt_lint.lint(out, ts, d, t, ctx), [])
        league = dict(LEAGUE, continuity={"mode": "fresh"})            # (this Task's release is the fresh one)
        seat = instruction.compose(out, brief.brief(league, ts))       # the round robin: the draw, no shoot-out
        self.assertIn(new, seat)
        self.assertNotIn(old, seat)
        self.assertEqual(prompt_lint.lint(seat, ts, d, t, ctx, competition=league), [])
        arena = instruction.compose(out, brief.brief(ARENA, ts))       # the Arena: the tiebreaks
        self.assertIn(old, arena)
        self.assertEqual(prompt_lint.lint(arena, ts, d, t, ctx, competition=ARENA), [])
        bad = seat.replace(new, old)                                    # the lint catches a decided line in a draw
        self.assertTrue(prompt_lint.lint(bad, ts, d, t, ctx, competition=league))

    def test_winner_text_of_a_sport_with_the_fixture_clause(self):
        """The sports' winner text with the fixture clause (#451-#453): the decided fixture keeps the
        tiebreaks, the round robin that allows draws states the draw and no tiebreak."""
        ts = {"scoring": {"draws": {"after": "goals", "allowed_by": "fixture"}}, "termination": {"rule": {"text": (
            "The winner: more goals after two halves wins (or a 10-goal lead at any time, the mercy rule); if level, "
            "in a fixture that allows a draw (a round-robin match: /spec result.draws) the match is a draw, otherwise "
            "a penalty shoot-out of 3 kicks each; then (last resort) a coin toss drawn from the seed; a match ends as "
            "a draw only in a fixture that allows one (game spec result.draws); every other match is decided.")}}}
        dec, dr = instruction.win_sentence(ts, False), instruction.win_sentence(ts, True)
        self.assertEqual(dec, "The winner: more goals after two halves wins (or a 10-goal lead at any time, the mercy "
                              "rule); if level, a penalty shoot-out of 3 kicks each; then (last resort) a coin toss "
                              "drawn from the seed; there are no draws.")
        self.assertTrue(dr.startswith("The winner: more goals after two halves wins (or a 10-goal lead at any time, "
                                      "the mercy rule); if level, the match ends as a draw"), dr)
        self.assertNotRegex(dr, r"shoot-?out|penalt|coin toss|no draws")
        sim = dict(ts, termination={"rule": {"text": ts["termination"]["rule"]["text"].replace(
            "the match is a draw, otherwise", "the match is a draw (the rule book's round-robin ranking), otherwise")}})
        self.assertEqual(instruction.win_sentence(sim, False), dec)

    def test_athlete_and_arena_have_no_gait(self):
        ts, text, _ = task("soccer_hsl-duel-athlete-standard")
        self.assertNotIn("gait", " ".join(brief.brief(LEAGUE, ts)["rules"]))
        b = brief.brief(ARENA, ts)
        self.assertIn("Bradley-Terry", " ".join(b["rules"]))
        self.assertIn("start each match fresh", " ".join(b["setup"]))
        self.assertNotIn("gait", brief.part_b(ARENA, ts))
        self.assertIn("Fresh:", brief.part_b(ARENA, ts))

    def test_wheeled_league_has_cards_not_gait(self):
        ts, _, _ = task("soccer_ssl-duel-engineer-standard")
        r = " ".join(brief.brief(LEAGUE, ts)["rules"])
        self.assertIn("fewest card points", r)
        self.assertNotIn("gait", r)

    def test_backends_hand_it_to_the_seat(self):
        ts, text, _ = task("badminton_g1-duel-engineer-standard")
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
