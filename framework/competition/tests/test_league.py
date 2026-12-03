#!/usr/bin/env python3
"""league_table@1 (framework/competition/league.py): points from regular-time goals (a shoot-out never gives standings
points), then goal difference, goals scored, head-to-head, fewest fouls, fewest card points, the gait score (only
when the Task takes it) and lots; the league-stats file from the match records; the aggregation and the driver with
the rule; which Tasks take the gait tiebreak (framework/task/season.py).

    python3 framework/competition/tests/test_league.py      (python >= 3.10; standard library only)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.competition import aggregate as agg, league  # noqa: E402
from framework.competition.model import TaskInfo  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402
from framework.run import tasks as run_tasks  # noqa: E402
from framework.task import season  # noqa: E402

RUN = iter(range(1, 10 ** 6))


def match(a, b, ga, gb, *, shootout_winner=None, status=None):
    """A minimal result of a two-entrant football match (ranks from goals, else the shoot-out's winner)."""
    if ga != gb:
        win = a if ga > gb else b
    else:
        win = shootout_winner or a
    return {"sides": {"A": a, "B": b}, "valid": {a: True, b: True}, "ranks": {a: 1 if win == a else 2,
            b: 1 if win == b else 2}, "scores": {a: float(ga), b: float(gb)}, "platform": {}, "metrics": {},
            "status": status or {a: "finished", b: "finished"}, "run_id": f"F{next(RUN):03d}/run-1"}


def stats_for(results, fouls=None, gait=None, cards=None):
    """league stats keyed by run_id: fouls[name], cards[name] = (yellow, red), gait[name] = count (per match)."""
    out = {}
    for res in results:
        sides = {}
        for side, n in res["sides"].items():
            s = {"fouls": (fouls or {}).get(n, 0)}
            y, r = (cards or {}).get(n, (0, 0))
            s["cards"] = {"yellow": y, "red": r}
            if gait is not None and n in gait:
                g = gait[n]
                s["gait"] = {"count": g(res) if callable(g) else g, "measured": True}
            sides[side] = s
        out[res["run_id"]] = {"sides": sides}
    return out


def order(t):
    return [r["entrant"] for r in t["rows"]]


def by(t):
    return {r["entrant"]: r for r in t["rows"]}


class Points(unittest.TestCase):
    def test_draw_after_regular_time_is_a_draw_even_with_a_shootout(self):
        res = [match("alpha", "beta", 1, 1, shootout_winner="beta")]
        t = league.table(["alpha", "beta"], res)
        rows = by(t)
        self.assertEqual((rows["alpha"]["points"], rows["beta"]["points"]), (1, 1))
        self.assertEqual((rows["alpha"]["drawn"], rows["beta"]["drawn"]), (1, 1))
        self.assertTrue(any("went to a shoot-out" in n for n in t["notes"]), t["notes"])

    def test_a_draw_ranks_both_first(self):
        """core 0.5.2: the round-robin fixture allows the draw, the world ends at full time, the Verdict ranks both
        sides first; no shoot-out note."""
        res = match("alpha", "beta", 2, 2)
        res["ranks"] = {"alpha": 1, "beta": 1}
        t = league.table(["alpha", "beta"], [res])
        self.assertEqual([r["points"] for r in t["rows"]], [1, 1])
        self.assertFalse(any("shoot-out" in n for n in t["notes"]))

    def test_win_three_loss_zero_and_unfinished_side_loses(self):
        res = [match("alpha", "beta", 2, 0),
               match("beta", "gamma", 1, 1, status={"beta": "finished", "gamma": "resigned"})]
        rows = by(league.table(["alpha", "beta", "gamma"], res))
        self.assertEqual(rows["alpha"]["points"], 3)
        self.assertEqual(rows["beta"]["points"], 3)            # gamma resigned: beta wins whatever the goals
        self.assertEqual(rows["gamma"]["points"], 0)

    def test_platform_results_do_not_count(self):
        r = match("alpha", "beta", 1, 0)
        r["platform"] = {"opponent": {"rank": 3}}
        self.assertEqual(league.table(["alpha", "beta"], [r])["rows"], [])


class Order(unittest.TestCase):
    """Three or four teams level on points, separated by one criterion each time."""

    def test_goal_difference_then_goals_scored(self):
        res = [match("a", "b", 3, 0), match("b", "c", 2, 0), match("c", "a", 1, 0)]   # 3 points each
        t = league.table(["c", "b", "a"], res)
        self.assertEqual(order(t), ["a", "b", "c"])
        rows = by(t)
        self.assertEqual([rows[x]["goal_difference"] for x in "abc"], [2, -1, -1])   # a first on goal difference
        self.assertEqual([rows[x]["goals_for"] for x in "bc"], [2, 1])               # b before c on goals scored
        self.assertNotIn("decided_by", rows["b"])                                    # no tiebreak beyond those

    def _level_pair(self):
        """alpha and beta: same points, GD, goals and head-to-head (a 1:1 between them)."""
        return [match("alpha", "beta", 1, 1), match("alpha", "gamma", 2, 0), match("beta", "gamma", 2, 0)]

    def test_head_to_head_decides(self):
        res = [match("alpha", "beta", 2, 1), match("beta", "gamma", 2, 0), match("gamma", "alpha", 1, 0)]
        t = league.table(["alpha", "beta", "gamma"], res)
        r = by(t)
        self.assertEqual({r[x]["points"] for x in r}, {3})
        # GD: alpha 0, beta +1, gamma -1 -> beta first; alpha, gamma differ on GD too: no head-to-head needed
        self.assertEqual(order(t), ["beta", "alpha", "gamma"])
        res = [match("alpha", "beta", 1, 0), match("beta", "gamma", 1, 0), match("gamma", "alpha", 1, 0),
               match("alpha", "delta", 3, 3), match("beta", "delta", 3, 3)]
        t = league.table(["alpha", "beta", "gamma", "delta"], res)
        r = by(t)
        # alpha, beta: 4 points, GD 0, goals 4 each; alpha beat beta
        self.assertEqual((r["alpha"]["points"], r["beta"]["points"]), (4, 4))
        self.assertEqual((r["alpha"]["goals_for"], r["beta"]["goals_for"]), (4, 4))
        self.assertLess(r["alpha"]["rank"], r["beta"]["rank"])
        self.assertEqual(r["alpha"]["decided_by"], "head-to-head points")

    def test_fewest_fouls_then_cards(self):
        res = self._level_pair()
        t = league.table(["alpha", "beta", "gamma"], res, stats=stats_for(res, fouls={"alpha": 5, "beta": 2}))
        self.assertEqual(order(t)[:2], ["beta", "alpha"])
        self.assertEqual(by(t)["beta"]["decided_by"], "fewest fouls")
        t = league.table(["alpha", "beta", "gamma"], res,
                         stats=stats_for(res, fouls={"alpha": 2, "beta": 2}, cards={"alpha": (0, 1), "beta": (2, 0)}))
        self.assertEqual(order(t)[:2], ["beta", "alpha"])      # red 3 > two yellows 2
        self.assertEqual(by(t)["beta"]["decided_by"], "fewest card points")

    def test_gait_score_decides_before_lots(self):
        res = self._level_pair()
        # everything level up to cards; gait counts per match: alpha 5 and 6 (5.5), beta 6 and 6 (6.0)
        gait = {"alpha": lambda r: 5 if "beta" in r["sides"].values() else 6, "beta": 6, "gamma": 0}
        st = stats_for(res, fouls={"alpha": 1, "beta": 1}, gait=gait)
        t = league.table(["alpha", "beta", "gamma"], res, stats=st, gait=True, salt="X")
        r = by(t)
        self.assertEqual((r["alpha"]["gait_score"], r["beta"]["gait_score"]), (5.5, 6.0))
        self.assertEqual(order(t)[:2], ["beta", "alpha"])
        self.assertEqual(r["beta"]["decided_by"], "gait score")
        self.assertIn("gait score", t["notes"][-1])
        # the same table without the gait tiebreak goes to lots: whatever lots say, not the gait
        t2 = league.table(["alpha", "beta", "gamma"], res, stats=st, gait=False, salt="X")
        self.assertEqual(by(t2)["alpha"]["decided_by"], "lots")
        self.assertNotIn("gait_score", by(t2)["alpha"])

    def test_lots_decide_last_and_are_fixed_by_the_salt(self):
        res = self._level_pair()
        st = stats_for(res, gait={"alpha": 4, "beta": 4, "gamma": 0})
        seen = set()
        for salt in ("comp-1|eq|g", "comp-2|eq|g", "comp-3|eq|g", "comp-4|eq|g", "comp-5|eq|g"):
            t = league.table(["alpha", "beta", "gamma"], res, stats=st, gait=True, salt=salt)
            first = order(t)[0]
            self.assertEqual(by(t)[first]["decided_by"], "lots")
            self.assertEqual(order(league.table(["beta", "alpha", "gamma"], list(reversed(res)), stats=st,
                                                gait=True, salt=salt)), order(t))   # input order never matters
            want = sorted(["alpha", "beta"], key=lambda n: league._lots(salt, n))[0]
            self.assertEqual(first, want)
            seen.add(first)
        self.assertEqual(len({r["rank"] for r in t["rows"]}), 3)   # ranks always distinct

    def test_missing_gait_records_count_zero(self):
        res = self._level_pair()
        st = stats_for(res, gait={"alpha": 3})                 # beta has no gait record: 0 in each match
        t = league.table(["alpha", "beta", "gamma"], res, stats=st, gait=True, salt="X")
        self.assertEqual(order(t)[:2], ["alpha", "beta"])
        self.assertEqual(by(t)["beta"]["gait_score"], 0.0)
        self.assertTrue(any("gait record missing for 4" in n for n in t["notes"]))   # beta x2, gamma x2

    def test_unmeasured_match_counts_zero(self):
        res = self._level_pair()
        st = stats_for(res, gait={"alpha": 6, "beta": 4, "gamma": 0})
        for rec in st.values():
            for s in rec["sides"].values():
                if s["gait"]["count"] == 6:
                    s["gait"]["measured"] = False
        t = league.table(["alpha", "beta", "gamma"], res, stats=st, gait=True, salt="X")
        self.assertEqual(by(t)["alpha"]["gait_score"], 0.0)
        self.assertEqual(order(t)[:2], ["beta", "alpha"])


HSL_FINAL = {"sport": "soccer_hsl", "cfg": {"seats": ["A", "B"], "sides": None},
             "sport_fields": {"summary": {"stats": {
                 "A1": {"penalties": 2, "offenses": ["pushing (B1 fell)", "ball holding"]},
                 "A2": {"penalties": 1, "offenses": ["motion in set"]}, "A3": {"penalties": 0, "offenses": []},
                 "B1": {"penalties": 1, "offenses": ["leaving the field"]}, "B2": {"penalties": 0, "offenses": []},
                 "B3": {"penalties": 0, "offenses": []}}}}}
SSL_FINAL = {"sport": "soccer_ssl", "cfg": {"seats": ["A", "B"]}, "sport_fields": {"fouls": {"blue": 4, "yellow": 1},
                                                    "cards": {"blue": {"yellow": 1, "red": 0},
                                                              "yellow": {"yellow": 0, "red": 1}}}}


class Records(unittest.TestCase):
    def test_fouls_of_hsl_and_ssl(self):
        self.assertEqual(league.fouls_of(HSL_FINAL), {"A": {"fouls": 3, "cards": {"yellow": 0, "red": 0}},
                                                      "B": {"fouls": 1, "cards": {"yellow": 0, "red": 0}}})
        team = dict(HSL_FINAL, cfg={"seats": ["A1", "A2", "A3", "B1", "B2", "B3"],
                                    "sides": {"A1": "A", "A2": "A", "A3": "A", "B1": "B", "B2": "B", "B3": "B"}})
        self.assertEqual(sorted(league.fouls_of(team)), ["A", "B"])
        self.assertEqual(league.fouls_of(SSL_FINAL), {})        # no per-robot statistics and no scoring hook
        hook = REPO / "sports" / "soccer_ssl" / "grade.py"      # the sport's scoring hook (a Run's task/sport_grade.py)
        self.assertEqual(league.fouls_of(SSL_FINAL, hook)["A"], {"fouls": 4, "cards": {"yellow": 1, "red": 0}})
        self.assertEqual(league.fouls_of(SSL_FINAL, hook)["B"]["cards"]["red"], 1)
        self.assertEqual(league.fouls_of({"sport": "badminton_g1"}), {})      # a final with neither: {}


class DriverAndTasks(unittest.TestCase):
    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()
        self.duel = self.cat.task(H.dryrun._ref(self.tasks, "duel-demo-engineer"))

    def test_driver_reads_the_league_stats_file(self):
        comp = H.comp(self.comps["demo-duel-rr"], aggregate__rule=league.RULE, aggregate__secondary=None,
                      schedule__params__draws="allowed")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agg, "gait_tiebreak", return_value=True), \
                mock.patch.object(season, "league_task", return_value=True), \
                mock.patch.object(league, "task_draws", return_value="goals"), \
                mock.patch.object(TaskInfo, "draw_after", new_callable=mock.PropertyMock, return_value="goals"):
            # the demo duel stands in for HSL (a draw point: league.task_draws and the fixtures' TaskInfo.draw_after)
            d = H.driver(tmp, comp, self.cat)
            d.plan()
            done = []
            for fid in ("DRR-F01", "DRR-F02", "DRR-F03"):
                fx = d.fixture(fid)
                if fx is None:
                    continue
                ids = self.duel.side_ids
                d.record(H.report(fid, H.attempt(fx, self.duel, 1, scores={s: 1.0 for s in ids})))
                done.append(fid)
            self.assertTrue(done)
            rep = d.aggregate(write=False)
            t = rep["tables"][0]
            self.assertEqual(t["rule"], league.RULE)
            self.assertTrue(t["gait_tiebreak"])
            self.assertTrue(all(r["drawn"] == r["played"] for r in t["rows"]))     # 1:1 everywhere: draws
            self.assertTrue(any("gait record missing" in n for n in t["notes"]))
            # a gait record for one side of every match moves that entrant up
            stats = {}
            for fid in done:
                row = d.state.rows[fid]
                res = row.result
                best = sorted(res["sides"].items())[0]
                stats[row.final_run] = {"sides": {best[0]: {"fouls": 0, "gait": {"count": 12, "measured": True}}}}
            (d.dir / league.LEAGUE_STATS_FILE).write_text(json.dumps(stats))
            rep = d.aggregate(write=False)
            top = rep["tables"][0]["rows"][0]
            self.assertGreater(top["gait_score"], 0)
            self.assertEqual(rep["standings"]["rule"], league.RULE)

    def test_the_rule_is_for_football_tasks_only(self):
        from framework.competition.model import CompetitionError
        comp = H.comp(self.comps["demo-duel-rr"], aggregate__rule=league.RULE, aggregate__secondary=None)
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, comp, self.cat)
            with self.assertRaisesRegex(CompetitionError, "not a two-side football Task"):
                d.plan()

    def test_the_round_robin_must_allow_draws(self):
        """A level round-robin match ends as a draw, so league_table@1 needs fixtures that allow
        one (schedule.params.draws = allowed) and Tasks that can end in one (TaskSpec scoring.draws)."""
        from framework.competition.model import CompetitionError
        for draws, point, want in ((None, "goals", "must allow a draw"), ("allowed", None, "cannot end in a draw")):
            comp = H.comp(self.comps["demo-duel-rr"], aggregate__rule=league.RULE, aggregate__secondary=None,
                          schedule__params__draws=draws)
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(season, "league_task", return_value=True), \
                    mock.patch.object(league, "task_draws", return_value=point):
                d = H.driver(tmp, comp, self.cat)
                with self.assertRaisesRegex(CompetitionError, want):
                    d.plan()
        self.assertEqual(league.task_draws({"scoring": {"draws": {"after": "goals", "allowed_by": "fixture"}}}),
                         "goals")
        self.assertIsNone(league.task_draws({"scoring": {"result": "winner"}}))

    def test_collect_reads_final_and_gait(self):
        class Row:
            fixture_id, status, final_run = "X-F01", "resolved", "X-F01/run-2"

        class State:
            def ordered_rows(self):
                return [Row()]
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "X-F01" / "run-2" / "world"
            w.mkdir(parents=True)
            (w / "final.json").write_text(json.dumps(HSL_FINAL))
            (w / "gait.json").write_text(json.dumps({"measure": "gaitnat12-match@1", "replay_exact": True, "sides": {
                "A": {"count": 7, "measured": True, "walking_s": 120.0},
                "B": {"count": 0, "measured": False, "walking_s": 1.0}}}))
            st = league.collect(State(), Path(tmp))
        sides = st["X-F01/run-2"]["sides"]
        self.assertEqual(sides["A"]["fouls"], 3)
        self.assertEqual(sides["A"]["gait"]["count"], 7)
        self.assertFalse(sides["B"]["gait"]["measured"])

    def test_which_tasks_take_the_gait_tiebreak(self):
        def ts(key):          # tasks/ (Engineer) or, written on demand, build/tasks/ (Athlete: not committed)
            return json.loads((run_tasks.locate(key) / "taskspec.json").read_text())
        eng = ts("soccer_hsl-duel-engineer-standard")
        ath = ts("soccer_hsl-duel-athlete-standard")
        ssl = ts("soccer_ssl-duel-engineer-standard")
        fixed = ts("soccer_hsl-match-engineer-standard")
        self.assertTrue(season.gait_tiebreak(eng))
        self.assertFalse(season.gait_tiebreak(ath))            # Athlete: the vendor's walking interface
        self.assertFalse(season.gait_tiebreak(ssl))            # wheeled robots: no gait
        self.assertFalse(season.league_task(fixed))            # one entrant against the platform: no standings
        self.assertTrue(season.league_task(ath) and season.league_task(ssl))
        self.assertEqual(season.order(eng)[-2:], ["gait score", "lots"])
        self.assertEqual(season.order(ath)[-2:], ["fewest card points", "lots"])
        self.assertTrue(agg.gait_tiebreak(TaskInfo(key="k", release="r", taskspec=eng)))
        self.assertFalse(agg.gait_tiebreak(TaskInfo(key="k", release="r", taskspec=ath)))

    def test_prompt_and_rules_text(self):
        """The Task's frozen files name no gait or naturalness (the unified instruction of 10-30); the gait score
        appears only in the brief and Part B of a league competition whose Task takes it."""
        from framework.competition import brief
        comp = {"competition_id": "c", "title": "the Championship", "continuity": {"mode": "fresh"},
                "schedule": {"strategy": "round_robin@1"}, "aggregate": {"rule": "league_table@1"}}
        dirs = [p for p in (REPO / "tasks").iterdir() if (p / "instruction.md").is_file()]
        dirs += [p for p in (REPO / "build" / "tasks").glob("*-athlete-*") if (p / "instruction.md").is_file()]
        for d in sorted(dirs, key=lambda p: p.name):  # the committed Tasks and the Athlete ones written on demand
            key = d.name
            text = (d / "instruction.md").read_text()
            self.assertNotRegex(text.lower(), r"\bgait\b|natural|human-like|look like a human", key)
            self.assertNotIn(season.POINTER, text, key)
            tsx = json.loads((d / "taskspec.json").read_text())
            if season.league_task(tsx):
                b = " ".join(brief.brief(comp, tsx)["rules"])
                self.assertEqual("gait score" in b, season.gait_tiebreak(tsx), key)
                self.assertIn("it never changes the result of any match" in b, (season.gait_tiebreak(tsx),), key)
        eng = json.loads((REPO / "tasks" / "soccer_hsl-duel-engineer-standard" / "taskspec.json")
                         .read_text())
        lines = brief.part_b(comp, eng)
        self.assertIn("6. the gait score", lines)
        self.assertIn("7. lots", lines)
        self.assertIn("fouls: every penalty the referee calls", lines)
        lines = brief.part_b(comp, json.loads(
            (run_tasks.locate("soccer_hsl-duel-athlete-standard") / "taskspec.json").read_text()))
        self.assertNotIn("gait", lines)
        self.assertIn("6. lots", lines)


if __name__ == "__main__":
    unittest.main(verbosity=1)
