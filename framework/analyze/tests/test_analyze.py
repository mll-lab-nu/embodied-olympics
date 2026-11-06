#!/usr/bin/env python3
"""eo analyze (framework/analyze): the post-match analysis of synthetic sealed Runs. No docker, no model.

    python3 framework/analyze/tests/test_analyze.py
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.analyze import compare, findings, load, render, single  # noqa: E402
from framework.analyze.cli import run_one  # noqa: E402

T0 = 1_800_000_000.0


class Run:
    """A synthetic Run directory: one entrant seat A against a non-entrant opponent unless told otherwise."""

    def __init__(self, root: Path, name="FX-1", seats=("A",), protocol="realtime"):
        self.dir = root / name / "run-1"
        (self.dir / "world").mkdir(parents=True)
        (self.dir / "task").mkdir()
        self.seats = list(seats)
        self.protocol = protocol
        self.rows = [{"ev": "header", "ts": T0 - 60, "wall": 0, "sport": "demo", "protocol": protocol,
                      "cfg": {"seats": self.seats, "track": "athlete"}, "taskspec": {"id": "demo-match"}},
                     {"ev": "t0", "ts": T0, "wall": 60}]
        self.t = T0
        self.calls = {s: [] for s in seats}
        self.unit = 0
        self.fixture = {"fixture_id": name, "task": {"key": "demo-match"}, "seed": {"kind": "dev", "value": 1},
                        "continuity": "fresh", "seats": {s: {"entry": f"model{s}@v1"} for s in seats}}
        self.verdict = {"valid": True, "termination": "completed", "faults": [], "winner": None,
                        "diagnostics": {"integrity": {"world_lag_max_s": 0.2}, "model_api": {}}}
        self.taskspec = {"timing": {"prepare_s": 1800.0}, "integrity": {"tolerance": {"world_lag_max_s": 2.0}},
                         "review": {"submitter": "agent"}}

    def at(self, dt):
        self.t += dt
        return self.t

    def row(self, ev, dt=0.0, **kw):
        self.rows.append({"ev": ev, "ts": self.at(dt), "wall": self.t - T0 + 60, **kw})

    def start(self, prep_s=100.0):
        self.row("ready", prep_s, seat="A", unit=0, why="", plan="", source="agent")
        self.row("match_start", 0.1, k=0)
        self.row("run", 0.0, k=0)

    def deploy(self, sha, dt=1.0, seat="A"):
        n = 1 + sum(1 for r in self.rows if r["ev"] == "deploy" and r.get("seat") == seat)
        self.row("deploy", dt, seat=seat, n=n, program_sha=sha, actor="program", source="client", first_k=None)

    def point(self, winner, how, score, dt=10.0, review=None, source="agent", **extra):
        self.unit += 1
        self.row("event", dt, k=self.unit * 100, events=[{"kind": "point", "winner": winner, "how": how,
                                                          "score": score, **extra}])
        self.row("unit_over", 0.0, k=self.unit * 100, unit=self.unit, reason=how)
        if review is not None:
            self.row("ready", 1.0, seat="A", unit=self.unit, why=review[0], plan=review[1], source=source)
        self.row("resume", 0.5, k=self.unit * 100)
        self.row("run", 0.0, k=self.unit * 100)

    def call(self, seat="A", dt=0.5, tool=None, out=10, rid=None):
        self.calls[seat].append({"t0": self.t + dt, "t1": self.t + dt + 0.2, "model_call": True, "status": 200,
                                 "output_tokens": out, "response_id": rid,
                                 "tool_calls": [tool] if tool else []})

    def finish(self, scores, winner=None):
        while self.rows[-1]["ev"] in ("run", "resume", "ready"):   # the last unit ended the match: no review
            self.rows.pop()
        self.row("end", 0.0, k=self.unit * 100, reason="match_over")
        self.verdict["winner"] = winner
        self.verdict["diagnostics"]["world_end"] = {"scores": scores}
        self.write()
        return self.dir

    def write(self):
        (self.dir / "world" / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        for s, cs in self.calls.items():
            (self.dir / "world" / f"think_calls_{s}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cs))
            (self.dir / "world" / f"think_usage_{s}.json").write_text(json.dumps(
                {"model_calls_completed": len(cs), "input_tokens": 1000 * len(cs), "output_tokens": 10 * len(cs)}))
        (self.dir / "run.json").write_text(json.dumps({"run_id": f"{self.fixture['fixture_id']}/run-1",
                                                       "state": "judged", "timeline": {}, "sessions": {}}))
        (self.dir / "fixture.json").write_text(json.dumps(self.fixture))
        (self.dir / "verdict.json").write_text(json.dumps(self.verdict))
        (self.dir / "task" / "taskspec.json").write_text(json.dumps(self.taskspec))


def comeback_run(root, name="FX-1", serve_faults=0):
    """0:2 down, the agent switches programs while trailing and wins 5:2; reviews by the agent, one plan acted on."""
    r = Run(root, name)
    r.start(prep_s=600)
    r.deploy("v1")
    r.point("opponent", "missed: no paddle contact", [0, 1], review=("missed it", "move the base forward"))
    r.call(tool={"name": "Edit", "input": {"file_path": "/app/output/player.py"}})
    r.deploy("v2", dt=2.0)
    r.point("opponent", "serve_fault:out: the service went long", [0, 2], server="you",
            review=("serve long", "lower the serve speed"))
    r.deploy("v3", dt=2.0)
    for i in range(5):
        r.point("you", "the opponent missed the ball", [i + 1, 2], review=("good", "no changes"))
    return r.finish({"A": 5, "OPPONENT": 2}, winner="A")


class Analyze(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-analyze-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_comeback_versions_reviews_losses(self):
        a = single.analyze(load.load(comeback_run(self.tmp)))
        x = a["seats"]["A"]
        sc = x["score"]
        self.assertEqual((sc["for"], sc["against"]), (5, 2))
        self.assertEqual((sc["max_deficit"], sc["deficit_at"]), (2, [0, 2]))
        self.assertEqual(sc["longest_run"]["self"], 5)
        self.assertEqual(x["result"], "won")
        p = x["programs"]
        self.assertEqual((p["count"], p["versions"], p["switches_in_match"], p["switches_while_trailing"]),
                         (3, 3, 2, 2))
        self.assertEqual([d["phase"] for d in p["deploys"]], ["match", "match", "match"])
        self.assertEqual(p["deploys"][0]["lost_while_live"], 1)
        self.assertEqual(x["prep"]["prep_s"], 600.1)   # the match starts 0.1 s after the ready
        rv = x["reviews"]
        self.assertEqual((rv["due"], rv["submitted"], rv["missing"]), (6, 6, 0))
        self.assertEqual(rv["sources"], {"agent": 6})
        self.assertEqual(rv["items"][0]["follow"], "changed_program")
        self.assertEqual(rv["items"][2]["follow"], "kept_as_planned")
        cls = {c["class"]: c["n"] for c in x["losses"]["by_class"]}
        self.assertEqual(cls, {"no_contact": 1, "own_serve_fault": 1})
        texts = [f["text"] for f in a["findings"]]
        self.assertTrue(texts[0].startswith("came back from 0:2 down to win 5:2"), texts)
        self.assertIn("2 of them while trailing", texts[0])
        md = render.markdown(a)
        for h in ("## Findings", "## 1. Score course", "## 2. Program version timeline",
                  "## 3. How the preparation was used", "## 4. Reviews", "## 5. Where the lost units went",
                  "## 6. Platform and integrity"):
            self.assertIn(h, md)

    def test_reviews_in_session_woken_missed_and_the_exit_against_the_worlds_end(self):
        """The re-wake (players/harnesses/wake.py): a review sent inside a wake counts as woken, one sent before as
        in session, a missing one as missed; tokens per wake from the wake's usage line; the harness exit is
        measured against the world's own end row (the backend's timeline.match_end comes minutes later)."""
        r = Run(self.tmp, "FX-W")
        r.start()
        r.point("you", "goal", [1, 0], review=("in session", "keep"))
        exit_at = r.at(5.0)
        r.point("you", "goal", [2, 0], dt=20.0, review=("woken", "keep"))
        woken_ts = r.rows[-3]["ts"]
        r.point("opponent", "goal", [2, 1], dt=20.0)
        r.rows.insert(len(r.rows) - 2, {"ev": "review_missing", "ts": r.rows[-2]["ts"] - 0.1, "seat": "A",
                                        "after_unit": 3, "k": 300})   # the window ran out (the world's own row)
        r.point("you", "pso_kick", [3, 1], dt=20.0)                     # no review between kicks: resumed at once
        r.point("you", "goal", [4, 1], dt=20.0)
        d = r.finish({"A": 4, "OPPONENT": 1}, winner="A")
        end = r.rows[-1]["ts"]
        ag = d / "seats" / "A" / "agent"
        ag.mkdir(parents=True)
        (ag / "harness_exits.jsonl").write_text(json.dumps({"at": exit_at, "status": "ok"}) + "\n")
        (ag / "harness_wakes.jsonl").write_text(json.dumps(
            {"n": 1, "why": "review", "start": woken_ts - 0.5, "end": woken_ts + 3.0, "calls": 3, "stopped": None,
             "review_sent": True, "usage": {"input_tokens": 400000, "cached_input_tokens": 390000,
                                            "output_tokens": 900}}) + "\n")
        run = json.loads((d / "run.json").read_text())
        run["timeline"] = {"match_end": "2027-01-15T08:30:00Z"}
        run["sessions"] = {"A": {"harness_exits": [{"at": "2027-01-15T08:00:00Z", "code": 0}]}}
        (d / "run.json").write_text(json.dumps(run))
        a = single.analyze(load.load(d))
        rv = a["seats"]["A"]["reviews"]
        self.assertEqual(rv["by_how"], {"in_session": 1, "woken": 1, "missed": 1})
        self.assertEqual(rv["due"], 3)                               # the shoot-out kick held no review
        self.assertEqual([it["how"] for it in rv["items"]], ["in_session", "woken"])
        self.assertEqual(rv["wakes"]["count"], 1)
        self.assertEqual(rv["wakes"]["per_wake"][0]["tokens"]["in"], 400000)
        self.assertAlmostEqual(a["platform"]["harness_exits"]["A"]["vs_match_end_s"], exit_at - end, places=0)
        self.assertIn("after a wake 1", render.markdown(a))

    def test_session_ends_in_the_preparation_and_provider_blocks(self):
        """The adapter's exit notes (players/harnesses/seat_session.py): session ends in the preparation, before the
        seat's start, the ones that woke it, and the provider's block notices with their time since t0."""
        r = Run(self.tmp, "FX-B")
        r.start(prep_s=1800)
        r.point("you", "goal", [1, 0])
        d = r.finish({"A": 1, "OPPONENT": 0}, winner="A")
        ag = d / "seats" / "A" / "agent"
        ag.mkdir(parents=True)
        exits = [{"at": T0 + 1680, "status": "ok", "end": "abnormal", "reason": "antigravity provider block: ...",
                  "woken": "prepare", "phase": "prepare", "started": False,
                  "provider_blocks": [{"step": 169, "at": T0 + 1464.0}, {"step": 171, "at": T0 + 1650.0}]},
                 {"at": T0 + 1790, "status": "ok", "end": "normal", "reason": None, "phase": "prepare",
                  "started": True}]
        (ag / "harness_exits.jsonl").write_text("".join(json.dumps(e) + "\n" for e in exits))
        (ag / "harness_wakes.jsonl").write_text(json.dumps(
            {"n": 1, "why": "prepare", "start": T0 + 1681, "end": T0 + 1790, "calls": 9, "stopped": None,
             "reason": "antigravity provider block: ...", "review_sent": None}) + "\n")
        a = single.analyze(load.load(d))
        ses = a["platform"]["sessions"]["A"]
        self.assertEqual({k: ses[k] for k in ("ended", "abnormal", "in_prepare", "before_start", "woken",
                                              "provider_blocks")},
                         {"ended": 2, "abnormal": 1, "in_prepare": 2, "before_start": 1, "woken": 1,
                          "provider_blocks": 2})
        self.assertEqual(ses["block_t_s"], [1464.0, 1650.0])
        self.assertEqual(a["seats"]["A"]["reviews"]["wakes"]["prepare"], 1)
        md = render.markdown(a)
        self.assertIn("the provider blocked 2 model replies (content / safety filter, at 24.4 min, 27.5 min after t0)",
                      md)
        self.assertIn("Wakes 1 (review 0, full time 0, in the preparation 1)", md)
        self.assertTrue(any(f["kind"] == "provider_block" and "minute 24, 28 after t0" in f["text"]
                            for f in a["findings"]), a["findings"])

    def test_program_reviews_short_prep_own_faults(self):
        r = Run(self.tmp)
        r.fixture["continuity"] = "persistent"
        r.fixture["carry_in"] = {"A": {"position": 3, "of": 3, "from_run": "FX-0/run-1", "snapshot": "sha256:x"}}
        r.start(prep_s=15)
        r.deploy("v1")
        plan = "keep tracking with both cameras"
        seq = [("opponent", "serve_fault:out: long"), ("opponent", "serve_fault:out: long"),
               ("you", "the opponent's return went out"), ("opponent", "missed: no paddle contact"),
               ("opponent", "serve_fault:out: long"), ("opponent", "missed: no paddle contact")]
        f = a = 0
        for w, how in seq:
            f, a = (f + 1, a) if w == "you" else (f, a + 1)
            r.point(w, how, [f, a], review=(how, plan), source="program")
        a_ = single.analyze(load.load(r.finish({"A": 1, "OPPONENT": 5}, winner="OPPONENT")))
        texts = [x["text"] for x in a_["findings"]]
        self.assertIn("3 of 5 lost units were own serve fault (serve_fault:out ×3)", texts)
        self.assertTrue(any(t.startswith("reviews 5/5 submitted by the program") and "only 1 distinct PLAN text(s)" in t
                            for t in texts), texts)
        self.assertTrue(any(t.startswith("prepared for only 15 s (limit 1800 s)")
                            and "started with the previous match's snapshot" in t
                            and "no program switch in the match" in t for t in texts), texts)
        self.assertEqual(a_["seats"]["A"]["reviews"]["template"], 3)    # 5 submissions, 3 share the same text

    def test_teams_and_entities(self):
        """Dict scores with side labels, entities named after their side (A1, B2): falls are counted per side."""
        r = Run(self.tmp)
        r.start()
        r.deploy("v1")
        r.row("event", 5.0, events=[{"ev": "fall", "k": 10, "t": 0.2, "robot": "A1"},
                                    {"ev": "fall", "k": 11, "t": 0.22, "robot": "A2"},
                                    {"ev": "fall", "k": 12, "t": 0.24, "robot": "A1"},
                                    {"ev": "fall", "k": 13, "t": 0.26, "robot": "B1"}])
        r.unit += 1
        r.row("event", 5.0, events=[{"ev": "goal", "k": 50, "t": 1.0, "team": "B", "robot": "B1",
                                     "score": {"A": 0, "B": 1}},
                                    {"ev": "stoppage", "kind": "goal", "k": 50, "t": 1.0, "score": {"A": 0, "B": 1}}])
        r.row("unit_over", 0, unit=1, reason="goal")
        a = single.analyze(load.load(r.finish({"A": 0, "OPPONENT": 1}, winner="OPPONENT")))
        x = a["seats"]["A"]
        self.assertEqual(len(x["score"]["units"]), 1)               # the stoppage repeats the score: one unit
        self.assertEqual(x["losses"]["by_family"][0]["family"], "goal")
        falls = next(i for i in x["incidents"] if i["ev"] == "fall")
        self.assertEqual((falls["self"], falls["other"]), (3, 1))
        self.assertAlmostEqual(a["sim_dt_s"], 0.02)
        self.assertTrue(any("own falls 3, opponent's 1" in f["text"] for f in a["findings"]))

    def test_turn_based_scores_from_final(self):
        r = Run(self.tmp, protocol="turn")
        r.start()
        r.deploy("v1")
        r.row("cmd", 1.0, seat="A", k=1)
        r.row("review", 1.0, seat="A", after_action=1, why="drew", plan="same", source="program")
        r.row("cmd", 1.0, seat="A", k=2)
        d = r.finish({"A": 3, "opponent": 1}, winner="A")
        final = {"ends": [{"end": 0, "score": [2, 0]}, {"end": 1, "score": [2, 1]}, {"end": 2, "score": [3, 1]}]}
        (d / "world" / "final.json").write_text(json.dumps(final))
        a = single.analyze(load.load(d))
        sc = a["seats"]["A"]["score"]
        self.assertEqual(a["score_source"], "final.json:ends")
        self.assertEqual([(u["for"], u["against"]) for u in sc["units"]], [(2, 0), (2, 1), (3, 1)])
        self.assertEqual(a["seats"]["A"]["reviews"]["due"], 1)       # the last command ended the match

    def test_the_drone_time_trial_score_is_named(self):
        """A time trial's score is shown under the sport's name for it ("course progress") with the finished flights
        beside it (the sport's series_stats.score_label); a sport without the hook keeps "score"."""
        r = Run(self.tmp)
        r.rows[0]["sport"] = "drone"
        r.start()
        d = r.finish({"A": 1.335}, winner=None)
        (d / "world" / "final.json").write_text(json.dumps({"sport_fields": {"event": {
            "kind": "solo", "standings": {"A": {"flights": 3, "finished": 2, "course_progress": 1.335}}}}}))
        a = single.analyze(load.load(d))
        self.assertEqual(a["score_name"], {"label": "course progress", "beside": {"A": "finished flights 2 of 3"}})
        self.assertIn(" · course progress A 1.335 (finished flights 2 of 3) · ", render.markdown(a))
        r2 = Run(self.tmp, name="FX-2")
        r2.start()
        a2 = single.analyze(load.load(r2.finish({"A": 3, "opponent": 1}, winner="A")))
        self.assertIsNone(a2["score_name"])
        self.assertIn(" · score A 3 : opponent 1 · ", render.markdown(a2))

    def test_credential_files_are_never_read(self):
        d = comeback_run(self.tmp)
        agent = d / "seats" / "A" / "agent"
        agent.mkdir(parents=True)
        line = json.dumps({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 7,
                                                                                   "output_tokens": 1}}}) + "\n"
        for name in (".env", "auth.txt", "credentials.jsonl", "token.log", "agent.txt"):
            (agent / name).write_text(line.replace("m1", name))
        h = load.load(d).harness["A"]
        self.assertEqual(sorted(h["responses"]), ["agent.txt"])
        self.assertEqual(h["files"], ["agent.txt"])

    def test_list_orientation_from_the_named_winner(self):
        r = Run(self.tmp)
        r.start()
        r.point("you", "the opponent missed the ball", [0, 1])      # the World lists (opponent, you) here
        r.point("opponent", "missed: no paddle contact", [1, 1])
        a = single.analyze(load.load(r.finish({"A": 1, "OPPONENT": 1})))
        u = a["seats"]["A"]["score"]["units"]
        self.assertEqual([(x["for"], x["against"], x["won"]) for x in u], [(1, 0, True), (1, 1, False)])

    def _goal(self, r, score, team, robot, typ="GOAL"):
        r.unit += 1
        r.row("event", 10.0, events=[{"t": r.unit * 10.0, "type": typ, "team": team, "robot": robot,
                                      "kicked_by": robot, "score": score}])
        r.row("unit_over", 0.0, unit=r.unit, reason="goal")
        r.row("resume", 0.5)
        r.row("run", 0.0)

    def _colour_run(self, goals, final_scores, final_extra, seats=("A",), name="SSL-1"):
        r = Run(self.tmp, name=name, seats=seats)
        r.start()
        r.deploy("v1")
        sc = {"blue": 0, "yellow": 0}
        for team, robot in goals:
            sc[team] += 1
            self._goal(r, dict(sc), team, robot)
        r.row("event", 1.0, events=[{"type": "MATCH_END", "score": dict(sc)}])     # repeats the score: no unit
        d = r.finish({k.upper() if k == "opponent" else k: v for k, v in final_scores.items()})
        (d / "world" / "final.json").write_text(json.dumps({"scores": final_scores, "score": dict(sc), "first": "A",
                                                            "sport_fields": {"score": dict(sc), **final_extra}}))
        return single.analyze(load.load(d))

    def test_colour_labels_single_seat_with_an_own_goal(self):
        """An SSL-like one-seat match scored by team colour: blue (the seat) and yellow (the platform team) must not
        both fold into the opponent; an own goal by a yellow robot is a blue goal (the 1:5 that read 0:6)."""
        a = self._colour_run([("blue", "yellow1"), ("yellow", "yellow7"), ("yellow", "yellow4")],
                             {"A": 1, "opponent": 2}, {"first_kickoff": "blue"})
        self.assertEqual(a["score_labels"], {"map": {"blue": "A", "yellow": "opponent"}, "source": "final score"})
        x = a["seats"]["A"]
        u = x["score"]["units"]
        self.assertEqual([(v["for"], v["against"], v["won"]) for v in u], [(1, 0, True), (1, 1, False), (1, 2, False)])
        self.assertTrue(u[0]["own_goal"])
        self.assertEqual(u[0]["how"], "own_goal (yellow1)")
        self.assertEqual(u[1]["how"], "GOAL (yellow7)")
        self.assertEqual(x["losses"]["scorers"], {"self": {"yellow1 (own goal)": 1}, "other": {"yellow7": 1,
                                                                                               "yellow4": 1}})
        self.assertEqual(x["programs"]["deploys"][0]["won_while_live"], 1)
        self.assertEqual(x["programs"]["deploys"][0]["lost_while_live"], 2)
        self.assertIn("1:0 1:1 1:2", render.markdown(a))

    def test_colour_labels_on_a_draw_use_the_first_kickoff(self):
        """A 1:1 draw cannot pair colours with seats by the score; final.json's first_kickoff (the first seat's
        colour) does, here with the seat playing yellow."""
        a = self._colour_run([("blue", "blue3"), ("yellow", "yellow2")], {"A": 1, "opponent": 1},
                             {"first_kickoff": "yellow"}, name="SSL-2")
        self.assertEqual(a["score_labels"]["map"], {"blue": "opponent", "yellow": "A"})
        self.assertEqual(a["score_labels"]["source"], "final score + first_kickoff")
        u = a["seats"]["A"]["score"]["units"]
        self.assertEqual([(v["for"], v["against"], v["won"]) for v in u], [(0, 1, False), (1, 1, True)])

    def test_colour_labels_two_seats(self):
        a = self._colour_run([("yellow", "yellow1"), ("blue", "blue2"), ("yellow", "yellow1")],
                             {"A": 1, "B": 2}, {}, seats=("A", "B"), name="SSL-3")
        self.assertEqual(a["score_labels"]["map"], {"yellow": "B", "blue": "A"})
        self.assertEqual(a["seats"]["B"]["score"]["for"], 2)
        self.assertEqual(a["seats"]["A"]["score"]["against"], 2)

    def test_colour_labels_without_a_final_score_follow_side_order(self):
        r = Run(self.tmp, name="SSL-4")
        r.start()
        self._goal(r, {"blue": 0, "yellow": 1}, "yellow", "yellow1")
        d = r.finish(None)
        a = single.analyze(load.load(d))
        self.assertEqual(a["score_labels"], {"map": {"blue": "A", "yellow": "opponent"},
                                             "source": "side order (unverified)"})
        self.assertEqual(a["seats"]["A"]["score"]["against"], 1)

    def test_sim3d_like_list_scores(self):
        """sim3d: list scores [left, right] with the scoring side as an index and no named winner; the seat plays
        left. Oriented by the verdict's final scores (a loss), and a draw keeps the seat first."""
        for name, goals, final in (("S3-1", [1, 0, 1], {"A": 1, "OPPONENT": 2}), ("S3-2", [1, 0], {"A": 1, "OPPONENT": 1})):
            r = Run(self.tmp, name=name)
            r.start()
            sc = [0, 0]
            for i, side in enumerate(goals):
                sc[side] += 1
                r.unit += 1
                r.row("event", 10.0, events=[{"kind": "goal", "side": side, "k": 500 * (i + 1), "play_time": 10.0 * i,
                                              "score": list(sc)}])
            a = single.analyze(load.load(r.finish(final)))
            u = a["seats"]["A"]["score"]["units"]
            want = [(sum(1 for g in goals[:i + 1] if g == 0), sum(1 for g in goals[:i + 1] if g == 1))
                    for i in range(len(goals))]
            self.assertEqual([(v["for"], v["against"]) for v in u], want, name)
            self.assertIsNone(a["score_labels"])

    def test_void_run_and_series(self):
        dirs = []
        for i, faults in enumerate((4, 1, 0)):
            r = Run(self.tmp, name=f"FX-{i}")
            r.start(prep_s=[1400, 360, 11][i])
            r.deploy("v1")
            f = a = 0
            for j in range(5):
                a += 1
                r.point("opponent", "serve_fault:out: long" if j < faults else "missed: no paddle contact", [f, a],
                        review=("x", f"plan {j}"))
            dirs.append(r.finish({"A": 0, "OPPONENT": 5}, winner="OPPONENT"))
        v = json.loads((dirs[1] / "verdict.json").read_text())
        v["valid"] = False
        v["faults"] = [{"class": "platform", "code": "integrity"}]
        (dirs[1] / "verdict.json").write_text(json.dumps(v))
        outs = [single.analyze(load.load(d)) for d in dirs]
        self.assertEqual(outs[1]["findings"][0]["text"], "this Run is void (platform:integrity); the World's score does not count")
        c = compare.compare(outs)
        texts = [f["text"] for f in c["findings"]]
        self.assertIn("0 won of 2 valid Runs, points 0:10; 1 more void", texts)
        self.assertIn("lost units by own serve fault 4→0 (per Run)", texts)
        self.assertIn("preparation time 1400→11 s", texts)
        self.assertEqual(c["trends"]["loss_classes"]["own_serve_fault"], [4, 1, 0])
        self.assertIn("| 3 |", compare.markdown(c))

    def test_cli_writes_next_to_the_run_and_into_out(self):
        d = comeback_run(self.tmp)
        run_one(d)
        self.assertTrue((d / "analysis.json").is_file() and (d / "analysis.md").is_file())
        self.assertEqual(json.loads((d / "analysis.json").read_text())["schema"], "eo-analysis/1")
        from framework import cli  # noqa: PLC0415
        out = self.tmp / "out"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(cli.main(["analyze", str(d.parent), "--out", str(out), "--json"]), 0)
            self.assertTrue((out / "analysis.md").is_file())
            self.assertEqual(cli.main(["analyze", "--compare", str(d), str(d), "--out", str(out)]), 0)
        self.assertIn("Series analysis", buf.getvalue())
        self.assertTrue((out / "compare.md").is_file())

    def test_a_run_that_never_started(self):
        d = self.tmp / "FX-9" / "run-1"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_id": "FX-9/run-1", "state": "judged"}))
        (d / "fixture.json").write_text(json.dumps({"seats": {"A": {"entry": "m@v1"}}}))
        (d / "verdict.json").write_text(json.dumps({"valid": False, "faults": [{"class": "platform",
                                                                                "code": "world_exit"}]}))
        a = single.analyze(load.load(d))
        self.assertEqual(a["findings"][0]["kind"], "void")
        self.assertIn("## 6. Platform and integrity", render.markdown(a))

    def test_core_dumps_left_out_of_the_collect_are_shown(self):
        r = Run(self.tmp, "FX-C")
        r.start()
        r.deploy("v1")
        r.point("you", "the opponent missed the ball", [1, 0])
        d = r.finish({"A": 1, "OPPONENT": 0}, winner="A")
        (d / "platform").mkdir()
        (d / "platform" / "crash_artifacts.json").write_text(json.dumps({"excluded": [
            {"seat": "A", "path": "seats/A/output/gait/core.python.1.2.3", "bytes": 1_600_000_000, "kind": "core_dump"},
            {"seat": "A", "path": "seats/A/output/core.9", "bytes": 1_600_000_000, "kind": "core_dump"}]}))
        a = single.analyze(load.load(d))
        self.assertEqual(len(a["platform"]["crash_artifacts"]), 2)
        f = next(x for x in a["findings"] if x["kind"] == "core_dump")
        self.assertEqual(f["seat"], "A")
        self.assertIn("2 core dump(s) (3.2 GB in all", f["text"])
        self.assertIn("seats/A/output/core.9", render.markdown(a))
        clean = single.analyze(load.load(comeback_run(self.tmp, "FX-D")))
        self.assertEqual(clean["platform"]["crash_artifacts"], [])

    def test_a_deploy_in_a_review_window(self):
        r = Run(self.tmp)
        r.start()
        r.deploy("v1")
        r.unit = 1
        r.row("event", 5.0, k=100, events=[{"kind": "point", "winner": "opponent", "how": "missed", "score": [0, 1]}])
        r.row("unit_over", 0.0, k=100, unit=1, reason="missed")
        r.deploy("v2", dt=1.0)
        r.row("ready", 1.0, seat="A", unit=1, why="missed", plan="move", source="agent")
        r.row("resume", 0.5, k=100)
        r.row("run", 0.0, k=100)
        r.point("you", "the opponent missed the ball", [1, 1])
        a = single.analyze(load.load(r.finish({"A": 1, "OPPONENT": 1})))
        self.assertEqual([d["phase"] for d in a["seats"]["A"]["programs"]["deploys"]], ["match", "review"])

    def test_delay_faults_are_serve_faults_with_a_sub_count(self):
        """Serve faults = technique faults + delay faults; both are reported."""
        dirs = []
        for i, hows in enumerate((["serve_fault:out: long", "serve_fault:undue_delay: you did not toss within 5 s",
                                   "serve_fault:dropped: the toss fell", "missed: no paddle contact"],
                                  ["serve_fault:undue_delay: you did not toss within 5 s", "missed: no contact"])):
            r = Run(self.tmp, name=f"FD-{i}")
            r.start()
            for j, how in enumerate(hows):
                r.point("opponent", how, [0, j + 1])
            dirs.append(r.finish({"A": 0, "OPPONENT": len(hows)}, winner="OPPONENT"))
        outs = [single.analyze(load.load(d)) for d in dirs]
        top = outs[0]["seats"]["A"]["losses"]["by_class"][0]
        self.assertEqual((top["class"], top["n"], top["technique"], top["delay"]), ("own_serve_fault", 3, 2, 1))
        self.assertTrue(outs[0]["findings"][0]["text"].startswith("3 of 4 lost units were own serve fault (technique 2, delay 1; "))
        self.assertIn("3 (technique 2 + delay 1)", render.markdown(outs[0]))
        c = compare.compare(outs)
        self.assertEqual(c["trends"]["serve_delay"], [1, 1])
        self.assertIn("lost units by own serve fault 3→1 (per Run), of them delay 1→1, technique 2→0",
                      [f["text"] for f in c["findings"]])
        self.assertIn("(technique 2→0, delay 1→1)", compare.markdown(c))

    def test_a_team_seat_reads_its_sides_score(self):
        """A team match (rehearsal 11-05, HSL Team): seats A1..B3, the World scores sides A / B. Every seat reads its
        side's score: A won 7:0 (before, all six seats read 0:7 lost and the ranking said 'A (?)')."""
        seats = ("A1", "A2", "A3", "B1", "B2", "B3")
        r = Run(self.tmp, "FX-T", seats=seats)
        r.rows[0]["cfg"]["sides"] = {s: s[0] for s in seats}
        r.fixture["seats"] = {s: {"entry": "astra@v5" if s[0] == "A" else "glm@v1"} for s in seats}
        r.start()
        for i in range(7):
            r.unit += 1
            r.row("event", 10.0, events=[{"ev": "goal", "k": 100 * r.unit, "t": 2.0 * r.unit, "team": "A",
                                          "robot": f"A{1 + i % 3}", "score": {"A": i + 1, "B": 0}}])
            r.row("unit_over", 0, unit=r.unit, reason="goal")
        r.verdict["sides"] = {"A": {"entries": {s: "astra@v5" for s in seats[:3]}, "rank": 1, "score": 7},
                              "B": {"entries": {s: "glm@v1" for s in seats[3:]}, "rank": 2, "score": 0}}
        r.verdict["ranking"] = ["A", "B"]
        a = single.analyze(load.load(r.finish({"A": 7, "B": 0}, winner="A")))
        for s in seats:
            x = a["seats"][s]
            want = (7, 0, "won") if s[0] == "A" else (0, 7, "lost")
            self.assertEqual((x["score"]["for"], x["score"]["against"], x["result"]), want, s)
            self.assertEqual(x["side"], s[0])
        self.assertEqual(a["sides"]["A"]["seats"], ["A1", "A2", "A3"])
        rk = next(f["text"] for f in a["findings"] if f["kind"] == "ranking")
        self.assertEqual(rk, "ranking: A (astra@v5 ×3), B (glm@v1 ×3)")
        md = render.markdown(a)
        self.assertIn("### Seat A1 (astra@v5), side A", md)
        self.assertIn("Final **7:0** (won), 7 scoring units, counted for side A.", md)
        self.assertNotIn("0:7** (won)", md)

    def test_a_no_show_is_a_forfeit_and_its_calls_are_preparation(self):
        """A no-show (rehearsal 11-05, HSL duel): B never sent start, the World ended the match at the deadline with
        0 steps. The result is 'no-show, A wins by forfeit' (never a 0:0), every model call before the end counts as
        preparation (before: 300 of Opus's calls were 'in the match'), and an early exit is no 'the program played
        on'."""
        r = Run(self.tmp, "FX-N", seats=("A", "B"))
        r.fixture["seats"] = {"A": {"entry": "opus@v5"}, "B": {"entry": "gemini@v2"}}
        for i in range(30):
            r.call("A", dt=10.0)
            r.at(10.0)
        r.row("ready", 1.0, seat="A", unit=0, why="", plan="", source="agent")
        exit_at = r.at(30.0)
        for i in range(5):
            r.call("A", dt=10.0)
            r.at(10.0)
        r.row("prepare_expired", 600.0, seat="B", given_s=0.0)
        r.row("start_timeout", 0.0, started={"A": True, "B": False}, absent=["B"])
        r.row("forfeit", 0.0, k=0, seat="B", why="no_show")
        r.row("end", 0.0, k=0, reason="no_show")
        r.call("A", dt=5.0)                                         # after the end
        r.verdict.update(termination="no_show", winner="A", ranking=["A", "B"],
                         faults=[{"class": "agent", "code": "no_show", "side": "B", "seat": "B"}],
                         sides={"A": {"entries": {"A": "opus@v5"}, "rank": 1, "score": 0, "exit": None},
                                "B": {"entries": {"B": "gemini@v2"}, "rank": 2, "score": 0, "exit": "no_show",
                                      "status": "retired"}})
        r.verdict["diagnostics"]["world_end"] = {"scores": {"A": 0, "B": 0}}
        r.write()
        (r.dir / "world" / "final.json").write_text(json.dumps({"reason": "no_show", "forfeiting": "B", "steps": 0,
                                                                "decided_by": "forfeit:no_show",
                                                                "scores": {"A": 0, "B": 0}, "match_winner": "A"}))
        run = json.loads((r.dir / "run.json").read_text())
        run["sessions"] = {"B": {"harness_exits": [{"at": "2027-01-15T08:00:00Z", "code": 0}]}}
        (r.dir / "run.json").write_text(json.dumps(run))
        ag = r.dir / "seats" / "B" / "agent"
        ag.mkdir(parents=True)
        (ag / "harness_exits.jsonl").write_text(json.dumps({"at": exit_at}) + "\n")
        a = single.analyze(load.load(r.dir))
        self.assertIs(a["outcome"]["kicked_off"], False)
        self.assertEqual(a["outcome_text"], "no-show: B (gemini@v2) did not send start by the preparation deadline; "
                         "A (opus@v5) wins by forfeit; the match never kicked off (0 steps)")
        self.assertEqual(a["findings"][0]["kind"], "forfeit")
        cp = a["seats"]["A"]["prep"]["calls_by_phase"]
        self.assertEqual((cp.get("prep"), cp.get("match", 0), cp.get("post")), (35, 0, 1))
        self.assertAlmostEqual(a["seats"]["A"]["prep"]["prep_s"], 301.0, places=0)   # its own ready, not the end
        self.assertEqual((a["seats"]["A"]["result"], a["seats"]["A"]["forfeit"]), ("won", "won"))
        self.assertEqual(a["seats"]["B"]["forfeit"], "forfeited")
        ex = next(f["text"] for f in a["findings"] if f["kind"] == "early_exit")
        self.assertIn("exited in the preparation", ex)
        self.assertNotIn("played on", ex)
        md = render.markdown(a)
        self.assertIn("no score (the match never kicked off)", md)
        self.assertIn("**Result: no-show: B (gemini@v2)", md)
        self.assertIn("Result: won by forfeit", md)
        self.assertNotIn("score A 0 : B 0", md)

    def test_the_video_record_is_shown(self):
        r = Run(self.tmp, "FX-V")
        r.start()
        r.point("you", "goal", [1, 0])
        d = r.finish({"A": 1, "OPPONENT": 0}, winner="A")
        (d / "platform").mkdir()
        (d / "platform" / "video.json").write_text(json.dumps({"schema": "eo-video/1", "video": "none",
                                                               "reason": "fresh", "render_job": {"inputs": []}}))
        md = render.markdown(single.analyze(load.load(d)))
        self.assertIn("- Video: none (fresh), render job available (platform/video.json).", md)

    def test_loss_classes(self):
        for how, want in (("serve_fault:dropped: the toss fell", "own_serve_fault"),
                          ("A let the ball bounce twice", "no_contact"), ("fall (A1)", "fall"),
                          ("fault: after your hit the ball hit your own half", "own_fault"),
                          ("goal (B2)", "opponent_scored"), ("own_goal (A1)", "own_goal"), ("mercy", "other")):
            self.assertEqual(single.loss_class(how)[0], want, how)
        self.assertEqual(findings.MAX_FINDINGS, 5)


if __name__ == "__main__":
    unittest.main(verbosity=1)
