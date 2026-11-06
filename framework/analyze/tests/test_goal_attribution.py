#!/usr/bin/env python3
"""Goal attribution by the ball's path (framework/analyze/goal_attribution.py, OWNGOAL 11-03): synthetic goal traces
and Runs. No docker, no world.

    python3 framework/analyze/tests/test_goal_attribution.py
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from framework.analyze import goal_attribution as G, load, render, single  # noqa: E402
from framework.run import series_feed  # noqa: E402
from test_analyze import Run  # noqa: E402

# the worlds' ball constants as tools/goal_trace.py records them (sports/soccer_ssl/sim/ball.py + field.py, Division A;
# sports/soccer_hsl/soccer_scene.py + soccer.py)
PHYS = {
    "soccer_ssl": dict(g=9.81, r=0.0215, k=0.4, mu_slide=0.35, roll_decel=0.00138 * 9.81 / (1.4 * 0.0215),
                       restitution=0.54, air_eps=0.003, line_x=6.0 + 0.005 + 0.0215, half_w=0.9, h=0.16,
                       touch_y=4.5 + 0.005 + 0.0215),
    "soccer_hsl": dict(g=9.81, r=0.11, k=2.0 / 3.0, mu_slide=1.0, roll_decel=0.30, restitution=0.64, air_eps=0.02,
                       line_x=7.0 + 0.11, half_w=1.3, h=1.8, touch_y=4.5 + 0.11),
}
SSL, HSL = PHYS["soccer_ssl"], PHYS["soccer_hsl"]
R_SSL, R_HSL = SSL["r"], HSL["r"]


def rolling(x, y, vx, vy, r):
    """a ball rolling without slip at (x, y) with velocity (vx, vy)"""
    return {"p": [x, y, r], "v": [vx, vy, 0.0], "w": [-vy / r, vx / r, 0.0]}


def at_rest(x, y, r):
    return {"p": [x, y, r], "v": [0.0, 0.0, 0.0], "w": [0.0, 0.0, 0.0]}


def ssl_goal(touches, team="blue", robot=None, sign=1, t=50.0):
    return {"t": t, "team": team, "robot": robot or touches[-1]["robot"], "sign": sign, "touches": touches}


class Predict(unittest.TestCase):
    def test_rolling_reach_matches_the_constant_deceleration(self):
        # SSL rolling deceleration 0.45 m/s^2: from 2.0 m before the line a ball needs v > sqrt(2 a d) = 1.34 m/s
        d = 2.0
        x0 = SSL["line_x"] - d
        self.assertFalse(G.predict(rolling(x0, 0.0, 1.30, 0.0, R_SSL), SSL, 1)["on_target"])
        p = G.predict(rolling(x0, 0.0, 1.40, 0.0, R_SSL), SSL, 1)
        self.assertTrue(p["on_target"], p)
        self.assertEqual(p["why"], "between the posts and under the bar")

    def test_wide_post_tolerance_and_bar(self):
        x0 = SSL["line_x"] - 1.0
        hw = SSL["half_w"]
        inside_tol = G.predict(rolling(x0, hw + 0.5 * R_SSL, 3.0, 0.0, R_SSL), SSL, 1)
        self.assertTrue(inside_tol["on_target"])          # would strike the post's inner half: on target
        self.assertTrue(inside_tol["borderline"])
        wide = G.predict(rolling(x0, hw + 2 * R_SSL, 3.0, 0.0, R_SSL), SSL, 1)
        self.assertFalse(wide["on_target"])
        self.assertEqual(wide["why"], "wide of the post")
        over = G.predict({"p": [HSL["line_x"] - 3.0, 0.0, 3.0], "v": [8.0, 0.0, 0.0]}, HSL, 1)
        self.assertFalse(over["on_target"])
        self.assertEqual(over["why"], "over the bar")

    def test_a_skidding_kick_slows_to_its_rolling_speed(self):
        # a solid ball kicked without spin rolls on at 5/7 of its speed: 3 m/s -> 2.14 m/s, which then rolls
        # 2.14^2 / (2 * 0.45) = 5.1 m (plus the skid's 0.07 m); 6 m away it stops short, 4.5 m away it reaches
        kick = {"p": [SSL["line_x"] - 6.0, 0.0, R_SSL], "v": [3.0, 0.0, 0.0], "w": [0.0, 0.0, 0.0]}
        self.assertFalse(G.predict(kick, SSL, 1)["on_target"])
        kick["p"][0] = SSL["line_x"] - 4.5
        self.assertTrue(G.predict(kick, SSL, 1)["on_target"])

    def test_away_from_the_goal_and_at_rest(self):
        self.assertEqual(G.predict(rolling(3.0, 0.0, -2.0, 0.0, R_HSL), HSL, 1)["why"], "moving away from the goal")
        self.assertEqual(G.predict(at_rest(6.9, 0.0, R_HSL), HSL, 1)["why"], "the ball was at rest")
        # the other goal (sign -1)
        self.assertTrue(G.predict(rolling(-5.0, 0.3, -3.0, 0.0, R_HSL), HSL, -1)["on_target"])


class Attribute(unittest.TestCase):
    def test_on_target_shot_touched_by_the_keeper_is_the_shooters_goal(self):
        g = ssl_goal([{"robot": "blue5", "k0": 100, "k1": 102, "pre": at_rest(3.0, 0.2, R_SSL)},
                      {"robot": "yellow0", "k0": 150, "k1": 151, "pre": rolling(5.6, 0.25, 4.0, 0.05, R_SSL)}])
        a = G.attribute(g, SSL)
        self.assertEqual((a["kind"], a["by"], a["own_goal"], a["deflected_by"]),
                         ("deflected", "blue5", False, ["yellow0"]))
        self.assertEqual(a["last_touch"], "yellow0")
        self.assertTrue(a["checks"][0]["on_target"])
        self.assertEqual(G.label(a, "GOAL"), "GOAL (blue5, deflected in by yellow0)")

    def test_an_off_target_ball_deflected_in_is_an_own_goal(self):
        g = ssl_goal([{"robot": "blue5", "k0": 100, "k1": 102, "pre": at_rest(3.0, 2.0, R_SSL)},
                      {"robot": "yellow0", "k0": 150, "k1": 151, "pre": rolling(5.6, 1.6, 4.0, 0.3, R_SSL)}])
        a = G.attribute(g, SSL)
        self.assertEqual((a["kind"], a["by"], a["own_goal"]), ("own_goal", "yellow0", True))
        self.assertEqual(a["checks"][0]["why"], "wide of the post")
        self.assertEqual(G.label(a), "own goal (yellow0)")

    def test_a_keeper_walking_the_ball_over_its_own_line_is_an_own_goal(self):
        # HSL: B1 stops the ball (at rest), then carries it (a second spell, the ball now rolling in): the walk back
        # passes the on-target second spell and stops at the first, whose ball was at rest
        g = {"t": 945.0, "team": "A", "robot": "B1", "sign": 1, "touches": [
            {"robot": "A2", "k0": 100, "k1": 107, "pre": at_rest(-0.7, 0.1, R_HSL)},
            {"robot": "B1", "k0": 500, "k1": 501, "pre": at_rest(6.86, -0.94, R_HSL)},
            {"robot": "B1", "k0": 523, "k1": 524, "pre": rolling(7.02, -0.93, 0.25, 0.03, R_HSL)}]}
        a = G.attribute(g, HSL)
        self.assertEqual((a["kind"], a["by"], a["own_goal"]), ("own_goal", "B1", True))
        self.assertEqual([c["on_target"] for c in a["checks"]], [False, True])

    def test_the_last_defender_only_followed_a_teammates_own_goal(self):
        # B2's touch turned a dead ball toward the goal, B1 then touched it on its way in: B2's own goal
        g = {"t": 1.0, "team": "A", "robot": "B1", "sign": 1, "touches": [
            {"robot": "A2", "k0": 10, "k1": 11, "pre": rolling(5.0, 0.0, 0.3, 0.0, R_HSL)},
            {"robot": "B2", "k0": 20, "k1": 21, "pre": rolling(6.2, -0.4, 0.05, -0.8, R_HSL)},
            {"robot": "B1", "k0": 40, "k1": 42, "pre": rolling(6.4, -0.3, 0.8, 0.4, R_HSL)}]}
        a = G.attribute(g, HSL)
        self.assertEqual((a["kind"], a["by"]), ("own_goal", "B2"))

    def test_an_ordinary_goal_and_an_awarded_one_stay(self):
        a = G.attribute(ssl_goal([{"robot": "blue5", "k0": 1, "k1": 2, "pre": at_rest(5.0, 0.0, R_SSL)}]), SSL)
        self.assertEqual((a["kind"], a["by"], a["own_goal"]), ("goal", "blue5", False))
        a = G.attribute({"team": "A", "robot": None, "sign": 1, "touches": []}, HSL)
        self.assertEqual((a["kind"], a["by"], a["own_goal"]), ("awarded", None, False))

    def test_an_awarded_goal_takes_no_robot_from_the_touches_before(self):
        # HSL Law 14.1: the keeper left its line before the penalty kick, the referee awards the goal (no scorer);
        # the chain still holds earlier touches (a defender's, an on-target shot's): nobody is credited
        g = {"t": 80.0, "team": "A", "robot": None, "sign": 1, "awarded": "the goalkeeper left its line",
             "touches": [{"robot": "A2", "k0": 10, "k1": 11, "pre": at_rest(5.0, 0.0, R_HSL)},
                         {"robot": "B1", "k0": 20, "k1": 21, "pre": rolling(6.4, 0.1, 2.0, 0.0, R_HSL)}]}
        a = G.attribute(g, HSL)
        self.assertEqual((a["kind"], a["by"], a["own_goal"], a["deflected_by"]), ("awarded", None, False, []))
        self.assertIn("left its line", a["why"])
        self.assertEqual(G.label(a), "goal (awarded)")

    def test_a_defending_touch_straight_from_a_restart_is_an_own_goal(self):
        a = G.attribute(ssl_goal([{"robot": "yellow3", "k0": 1, "k1": 2, "pre": None}]), SSL)
        self.assertEqual((a["kind"], a["by"]), ("own_goal", "yellow3"))


def write_trace(run_dir: Path, sport, goals):
    (run_dir / G.FILE).write_text(json.dumps({"schema": G.SCHEMA, "sport": sport, "phys": PHYS[sport],
                                              "replay": {"state_sha_match": True}, "goals": goals}))


class Integration(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-goalattr-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _ssl_run(self, goals):
        r = Run(self.tmp, name="SSL-G", seats=("A",))
        r.start()
        r.deploy("v1")
        sc = {"blue": 0, "yellow": 0}
        for i, (team, robot) in enumerate(goals, 1):
            sc[team] += 1
            r.unit += 1
            r.row("event", 10.0, events=[{"t": i * 10.0, "type": "GOAL", "team": team, "robot": robot,
                                          "kicked_by": robot, "score": dict(sc)}])
            r.row("unit_over", 0.0, unit=r.unit, reason="goal")
            r.row("resume", 0.5)
            r.row("run", 0.0)
        d = r.finish({"A": sc["blue"], "OPPONENT": sc["yellow"]})
        (d / "world" / "final.json").write_text(json.dumps({"scores": {"A": sc["blue"], "opponent": sc["yellow"]},
                                                            "sport_fields": {"score": dict(sc),
                                                                             "first_kickoff": "blue"}}))
        return d

    def test_the_analysis_credits_the_shooter_and_keeps_true_own_goals(self):
        d = self._ssl_run([("blue", "yellow0"), ("blue", "yellow0"), ("blue", "blue5")])
        before = single.analyze(load.load(d))["seats"]["A"]
        self.assertEqual([u["how"] for u in before["score"]["units"]],
                         ["own_goal (yellow0)", "own_goal (yellow0)", "GOAL (blue5)"])
        self.assertIsNone(single.analyze(load.load(d))["goal_attribution"])
        write_trace(d, "soccer_ssl", [
            ssl_goal([{"robot": "blue5", "k0": 1, "k1": 2, "pre": at_rest(3.0, 0.2, R_SSL)},
                      {"robot": "yellow0", "k0": 9, "k1": 9, "pre": rolling(5.6, 0.25, 4.0, 0.05, R_SSL)}], t=10.0),
            ssl_goal([{"robot": "blue5", "k0": 1, "k1": 2, "pre": at_rest(3.0, 2.0, R_SSL)},
                      {"robot": "yellow0", "k0": 9, "k1": 9, "pre": rolling(5.6, 1.6, 4.0, 0.3, R_SSL)}], t=20.0),
            ssl_goal([{"robot": "blue5", "k0": 1, "k1": 2, "pre": at_rest(5.0, 0.0, R_SSL)}], t=30.0)])
        a = single.analyze(load.load(d))
        x = a["seats"]["A"]
        u = x["score"]["units"]
        self.assertEqual([v["how"] for v in u], ["GOAL deflected in (blue5, off yellow0)", "own_goal (yellow0)",
                                                 "GOAL (blue5)"])
        self.assertEqual([v["own_goal"] for v in u], [False, True, False])
        self.assertEqual([v["by"] for v in u], ["blue5", "yellow0", "blue5"])
        self.assertEqual(u[0]["goal"]["last_touch"], "yellow0")
        self.assertEqual(x["losses"]["scorers"]["self"], {"blue5": 2, "yellow0 (own goal)": 1})
        self.assertEqual((a["goal_attribution"]["goals"], a["goal_attribution"]["matched"]), (3, 3))
        md = render.markdown(a)
        self.assertIn("Goal attribution (by the ball's path)", md)
        self.assertIn("credited to blue5's shot, deflected in by yellow0", md)
        # the series feed's timeline reads the analysis
        units = series_feed._analysis_units(d, "A")
        self.assertEqual([(v["by"], v["own_goal"]) for v in units],
                         [("blue5", False), ("yellow0", True), ("blue5", False)])

    def test_an_awarded_goal_in_the_analysis_has_no_scorer(self):
        d = self._ssl_run([("blue", None)])
        write_trace(d, "soccer_ssl", [{"t": 10.0, "team": "blue", "robot": None, "sign": 1, "awarded": "penalty",
                                       "touches": [{"robot": "yellow0", "k0": 9, "k1": 9,
                                                    "pre": rolling(5.6, 0.25, 4.0, 0.05, R_SSL)}]}])
        u = single.analyze(load.load(d))["seats"]["A"]["score"]["units"][0]
        self.assertEqual((u["by"], u["own_goal"], u["how"], u["goal"]["kind"]), (None, False, "GOAL (awarded)",
                                                                                   "awarded"))

    def test_a_trace_whose_replay_missed_the_match_is_rejected(self):
        """tools/goal_trace.py writes its trace even when the replay's state_sha differs (and exits 1): the loader
        ignores it, the analysis keeps the referee's label and says why, the feed gets no attribution"""
        d = self._ssl_run([("blue", "yellow0")])
        goals = [ssl_goal([{"robot": "blue5", "k0": 1, "k1": 2, "pre": at_rest(3.0, 0.2, R_SSL)},
                           {"robot": "yellow0", "k0": 9, "k1": 9, "pre": rolling(5.6, 0.25, 4.0, 0.05, R_SSL)}],
                          t=10.0)]
        (d / G.FILE).write_text(json.dumps({"schema": G.SCHEMA, "sport": "soccer_ssl", "phys": SSL, "goals": goals,
                                            "replay": {"state_sha_match": False}}))
        tr = G.load(d)
        self.assertEqual(tr["goals"], [])
        self.assertIn("state_sha", tr["rejected"])
        a = single.analyze(load.load(d))
        self.assertEqual(a["seats"]["A"]["score"]["units"][0]["how"], "own_goal (yellow0)")
        self.assertIn("rejected", a["goal_attribution"])
        self.assertIn("not used", render.markdown(a))
        self.assertIsNone(series_feed.goal_attribution(d))
        # the same trace with a matching replay is used
        (d / G.FILE).write_text(json.dumps({"schema": G.SCHEMA, "sport": "soccer_ssl", "phys": SSL, "goals": goals,
                                            "replay": {"state_sha_match": True}}))
        self.assertEqual(single.analyze(load.load(d))["seats"]["A"]["score"]["units"][0]["how"],
                         "GOAL deflected in (blue5, off yellow0)")
        self.assertEqual(series_feed.goal_attribution(d)[0]["kind"], "deflected")

    def test_the_worlds_own_chains_come_first(self):
        """a world that records the goal chains (final.json sport_fields goal_chains) needs no replay; a replayed
        trace of the same Run is only the fallback"""
        d = self._ssl_run([("blue", "yellow0")])
        on_target = [ssl_goal([{"robot": "blue5", "k0": 1, "k1": 2, "pre": at_rest(3.0, 0.2, R_SSL)},
                               {"robot": "yellow0", "k0": 9, "k1": 9,
                                "pre": rolling(5.6, 0.25, 4.0, 0.05, R_SSL)}], t=10.0)]
        wide = [ssl_goal([{"robot": "blue5", "k0": 1, "k1": 2, "pre": at_rest(3.0, 2.0, R_SSL)},
                          {"robot": "yellow0", "k0": 9, "k1": 9, "pre": rolling(5.6, 1.6, 4.0, 0.3, R_SSL)}], t=10.0)]
        write_trace(d, "soccer_ssl", wide)
        self.assertEqual(single.analyze(load.load(d))["seats"]["A"]["score"]["units"][0]["how"], "own_goal (yellow0)")
        fin = json.loads((d / "world" / "final.json").read_text())
        fin["sport_fields"]["goal_chains"] = {"schema": G.SCHEMA, "source": "world", "phys": SSL, "goals": on_target}
        (d / "world" / "final.json").write_text(json.dumps(fin))
        a = single.analyze(load.load(d))
        self.assertEqual(a["seats"]["A"]["score"]["units"][0]["how"], "GOAL deflected in (blue5, off yellow0)")
        self.assertEqual(a["goal_attribution"]["source"], "world/final.json goal_chains")

    def test_the_sports_chain_recorders_build_the_same_spells(self):
        """sports/<sport>/goal_chain.py (the world's recorder) keeps the spells the attribution reads"""
        for f in ("soccer_ssl/sim/goal_chain.py", "soccer_hsl/goal_chain.py"):
            spec = importlib.util.spec_from_file_location("gc_" + f.split("/")[0], REPO / "sports" / f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            gc = mod.GoalChains(SSL)
            b = [rolling(3.0 + 0.04 * i, 0.2, 4.0, 0.0, R_SSL) for i in range(40)]
            for k in range(1, 30):
                touched = ["blue5"] if k in (2, 3) else ["yellow0"] if k == 28 else []
                gc.step(k, b[k], touched, restarted=(k == 1), new_goals=[])
            gc.step(30, b[30], [], restarted=False, new_goals=[{"t": 0.3, "team": "blue", "robot": "yellow0",
                                                                  "sign": 1}])
            g = gc.export()["goals"][0]
            self.assertEqual([(s["robot"], s["k0"], s["k1"]) for s in g["touches"]],
                             [("blue5", 2, 3), ("yellow0", 28, 28)], f)
            self.assertEqual(g["touches"][1]["pre"], b[27])
            self.assertEqual(G.attribute(g, SSL)["kind"], "deflected")
            q = mod.quat_rot((0.7071068, 0.0, 0.0, 0.7071068), (1.0, 0.0, 0.0))     # 90 deg about z
            self.assertAlmostEqual(q[1], 1.0, places=5)

    def test_hsl_series_stats_count_goals_by_the_balls_path(self):
        f = REPO / "sports" / "soccer_hsl" / "series_stats.py"
        spec = importlib.util.spec_from_file_location("hsl_series_stats", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        events = [{"ev": "goal", "k": 100, "team": "A", "robot": "B1", "own_goal": True},
                  {"ev": "goal", "k": 200, "team": "A", "robot": "B1", "own_goal": True},
                  {"ev": "goal", "k": 300, "team": "A", "robot": "A2", "own_goal": False}]
        stats = {"A2": {"goals": 1, "own_goals": 0}, "B1": {"goals": 0, "own_goals": 2}}
        ctx = {"events": events, "sides": {"A": "A", "B": "B"}, "you": "B", "you_side": "B",
               "final": {"sport_fields": {"summary": {"stats": stats}}}}
        old = mod.series_stats(dict(ctx, goal_attribution=None))
        self.assertEqual(old["goals_by_robot"], {"opponent": {"B1 (own goal)": 2, "A2": 1}})
        ga = [{"k": 100, "team": "A", "by": "A2", "own_goal": False, "kind": "deflected", "deflected_by": ["B1"]},
              {"k": 200, "team": "A", "by": "B1", "own_goal": True, "kind": "own_goal", "deflected_by": []},
              {"k": 300, "team": "A", "by": "A2", "own_goal": False, "kind": "goal", "deflected_by": []}]
        new = mod.series_stats(dict(ctx, goal_attribution=ga))
        self.assertEqual(new["goals_by_robot"], {"opponent": {"A2 (deflected in)": 1, "B1 (own goal)": 1, "A2": 1}})
        self.assertEqual(new["per_robot"]["opponent"]["A2"]["goals"], 2)
        self.assertEqual(new["per_robot"]["you"]["B1"]["own_goals"], 1)
        self.assertEqual(new["per_robot"]["you"]["B1"]["deflected_in"], 1)
        self.assertIn("goal_credit", new)


if __name__ == "__main__":
    unittest.main(verbosity=1)
