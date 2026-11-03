#!/usr/bin/env python3
"""Unit tests of the previous-match feed of a persistent series (framework/run/series_feed.py, PERSISTFEED 11-02): the
statistics builder on a synthetic Run (result, score timeline, per-robot public events, removals and their durations,
this seat's programs / reviews / invalid acts / usage, nothing of the opponent's seat), the replay file (only the
replayed rows, the world seed instead of a hidden seed, the seat it played), which previous match each seat of a
fixture gets (a seat that changed sides), the sport hook, and the Runner on the fake backend: match 2 of a line gets
match 1's feed at /app/series/prev, the feed is sealed with the Run and never carried.

    python3 framework/run/tests/test_series_feed.py        (standard library only)
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import canon, carry, entries, fixture as fx, series_feed as sf  # noqa: E402
from framework.run.tests.test_run import TT, Base  # noqa: E402


def synthetic_run(root: Path, hidden: bool = False) -> Path:
    """A finished duel A v B (B won 2:1) with the rows a real core writes."""
    rd = root / "FX-1" / "run-1"
    (rd / "world").mkdir(parents=True)
    head = {"ev": "header", "ts": 1.0, "cfg": {"sport": "toy", "format": "duel", "seats": ["A", "B"], "seed": 7,
                                               "sides": None, "track": "engineer"}, "sport": "toy", "protocol": "realtime"}
    if hidden:
        head["cfg"]["seed"] = -1
        head["seed_hidden"] = {"commitment": "c" * 64, "world": sf.WORLD_SEED_SCHEME}
    ev = lambda k, *xs: {"ev": "event", "ts": 100.0 + k / 50, "k": k, "events": list(xs)}  # noqa: E731
    rows = [head, {"ev": "match_start", "ts": 100.0, "k": 0},
            {"ev": "deploy", "ts": 100.1, "seat": "A", "n": 1, "program_sha": "aaa1", "first_k": 1,
             "proc": {"program": "main", "launch": 1, "argv": ["python3", "a.py"]}},
            {"ev": "deploy", "ts": 100.1, "seat": "B", "n": 1, "program_sha": "bbb1", "first_k": 1,
             "proc": {"program": "main", "launch": 1, "argv": ["python3", "SECRET_B.py"]}},
            {"ev": "cmd", "ts": 100.2, "wall": 1, "src": "core", "trust": "observed", "k": 1, "seat": "A",
             "cmd": {"q": [0.1]}, "seen": 1},
            {"ev": "act_received", "ts": 100.2, "k": 1, "seat": "A"},
            {"ev": "cmd", "ts": 100.2, "k": 1, "seat": "B", "cmd": {"q": [0.2]}},
            ev(50, {"ev": "released", "k": 50, "t": 1.0, "robot": "A1"}),
            ev(100, {"ev": "fall", "k": 100, "t": 2.0, "robot": "A1"}),
            ev(150, {"ev": "get_up_attempt", "k": 150, "t": 3.0, "robot": "A1", "n": 1}),
            ev(200, {"ev": "get_up", "k": 200, "t": 4.0, "robot": "A1"}),
            ev(250, {"ev": "penalty", "k": 250, "t": 5.0, "robot": "B2", "why": "pushing", "seconds": 30.0}),
            ev(300, {"ev": "goal", "k": 300, "t": 6.0, "team": "A", "robot": "A1", "own_goal": False,
                     "score": {"A": 1, "B": 0}}),
            {"ev": "unit_over", "ts": 107.0, "k": 300, "unit": 1},
            {"ev": "ready", "ts": 108.0, "seat": "A", "unit": 1, "why": "A why", "plan": "A plan", "source": "agent"},
            {"ev": "ready", "ts": 108.0, "seat": "B", "unit": 1, "why": "B SECRET why", "plan": "B SECRET plan",
             "source": "agent"},
            {"ev": "resume", "ts": 109.0, "k": 300},
            ev(1750, {"ev": "penalty_over", "k": 1750, "t": 35.0, "robot": "B2"}),
            {"ev": "refused_invalid", "ts": 110.0, "seat": "A", "k": 400, "error": "q[3] must be in [-3.3, 3.3]"},
            {"ev": "refused_invalid", "ts": 110.0, "seat": "A", "k": 450, "error": "q[7] must be in [-3.3, 3.3]"},
            {"ev": "refused_invalid", "ts": 110.0, "seat": "A", "k": 500, "error": "robot 2 is penalized (pushing)"},
            {"ev": "refused_invalid", "ts": 110.0, "seat": "B", "k": 400, "error": "B SECRET error"},
            ev(2000, {"ev": "goal", "k": 2000, "t": 40.0, "team": "B", "robot": "B1", "score": {"A": 1, "B": 1}}),
            ev(2500, {"ev": "goal", "k": 2500, "t": 50.0, "team": "A", "robot": "A2", "own_goal": True,
                      "score": {"A": 1, "B": 2}}),
            ev(2500, {"ev": "end", "k": 2500, "t": 50.0, "winner": "B", "how": "time", "score": {"A": 1, "B": 2}}),
            {"ev": "end", "ts": 150.0, "k": 2500, "reason": "time"}]
    (rd / "world" / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    canon.write_json(rd / "world" / "final.json", {"scores": {"A": 1, "B": 2}, "winner": "B",
                                                   "seats": {"A": {"attempts": 9, "applied": 9, "refused": 3,
                                                                   "refused_invalid": 3, "dropped": 0},
                                                             "B": {"attempts": 999, "refused": 1}},
                                                   "sport_fields": {"summary": {"goals": 3}},
                                                   "reviews": [{"seat": "B", "why": "B SECRET final"}]})
    canon.write_json(rd / "verdict.json", {"valid": True, "winner": "B", "sides": {"A": {"score": 1},
                                                                                  "B": {"score": 2}}})
    canon.write_json(rd / "fixture.json", {"seed": {"kind": "dev", "value": 7}, "codes": {"A": "c-a", "B": "c-b"}})
    canon.write_json(rd / "world" / "think_usage_A.json", {"input_tokens": 10, "output_tokens": 2})
    canon.write_json(rd / "world" / "think_usage_B.json", {"input_tokens": 999, "output_tokens": 999})
    (rd / "seats" / "A" / "output" / ".ro_program").mkdir(parents=True)
    (rd / "seats" / "A" / "output" / ".ro_program" / "launches.jsonl").write_text(
        json.dumps({"n": 1, "name": "main", "t": 99.0, "cmd": "python3 a.py"}) + "\n"
        + json.dumps({"n": 2, "name": "train", "t": 50.0, "cmd": "train"}) + "\n"
        + json.dumps({"n": 3, "name": "main", "t": 120.0, "cmd": "python3 a.py"}) + "\n")
    return rd


class Stats(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-feed-test-"))

    def test_stats_of_each_seat_and_no_opponent_internals(self):
        rd = synthetic_run(self.tmp)
        p = sf._Pass(rd, self.tmp / "out")
        info = sf.write_feed(p, "A", self.tmp / "out" / "A", position=1, run_id="FX-1/run-1")
        self.assertTrue(info["replay"])
        st = canon.read_json(self.tmp / "out" / "A" / "stats.json")
        self.assertEqual(st["schema"], sf.SCHEMA)
        self.assertEqual(st["result"]["you"], "lost")
        self.assertEqual(st["result"]["score_you_opp"], [1, 2])
        tl = st["score_timeline"]
        self.assertEqual([u["scored_by"] for u in tl], ["you", "opponent", "opponent"])
        self.assertEqual([u["score_you_opp"] for u in tl], [[1, 0], [1, 1], [1, 2]])
        self.assertTrue(tl[2].get("own_goal") or "own goal" in str(tl[2].get("how")))
        ev = st["events"]
        self.assertEqual(ev["per_robot"]["you"]["A1"], {"fall": 1, "get_up": 1, "get_up_attempt": 1})
        self.assertEqual(ev["get_up"]["you"], {"falls": 1, "get_up_attempts": 1, "get_ups": 1, "get_up_failed": 0})
        self.assertEqual(ev["removals"], [{"robot": "B2", "side": "opponent", "t": 5.0, "why": "pushing",
                                           "seconds": 30.0, "out_s": 30.0}])
        ys = st["your_seat"]
        self.assertEqual(ys["program_versions"], ["aaa1"])
        self.assertEqual([r["why"] for r in ys["reviews"]], ["A why"])
        ia = ys["invalid_acts"]
        self.assertEqual(ia["count"], 3)
        self.assertEqual(ia["by_class"], {"value out of range": 2, "robot unavailable (penalized, removed or fallen)": 1})
        self.assertEqual([(x["reason"], x["count"]) for x in ia["by_reason"]],
                         [("q[i] must be in [-3.3, 3.3]", 2), ("robot N is penalized (pushing)", 1)])
        self.assertEqual(ia["by_reason"][0]["exact"], {"q[3] must be in [-3.3, 3.3]": 1, "q[7] must be in [-3.3, 3.3]": 1})
        self.assertEqual((ia["by_reason"][0]["t_first"], ia["by_reason"][0]["t_last"]), (8.0, 9.0))
        self.assertEqual(ys["acts"], {"attempts": 9, "applied": 9, "refused": 3, "refused_invalid": 3, "dropped": 0})
        md = (self.tmp / "out" / "A" / "stats.md").read_text()
        self.assertIn("## Your refused acts by reason", md)
        self.assertIn("2 × `q[i] must be in [-3.3, 3.3]` (value out of range, t = 8 to 9 s)", md)
        self.assertEqual(ys["model_usage"], {"input_tokens": 10, "output_tokens": 2})
        self.assertEqual([x["n"] for x in ys["launches"]], [1, 3])
        self.assertEqual(ys["launches_in_match"], 1)
        self.assertEqual(ys["other_programs_launched"], {"train": 1})
        self.assertEqual(st["sport_fields"], {"summary": {"goals": 3}})
        self.assertEqual(st["opponent"], {"B": "c-b"})
        text = (self.tmp / "out" / "A" / "stats.json").read_text() + (self.tmp / "out" / "A" / "stats.md").read_text()
        for secret in ("SECRET", "bbb1", "999"):                 # nothing of the opponent's seat
            self.assertNotIn(secret, text)
        sf.write_feed(p, "B", self.tmp / "out" / "B", position=1)
        stb = canon.read_json(self.tmp / "out" / "B" / "stats.json")
        self.assertEqual(stb["result"]["you"], "won")
        self.assertEqual(stb["your_seat"]["program_versions"], ["bbb1"])
        self.assertNotIn("A why", (self.tmp / "out" / "B" / "stats.json").read_text())

    def test_replay_file(self):
        rd = synthetic_run(self.tmp, hidden=True)
        p = sf._Pass(rd, self.tmp / "out")
        sf.write_feed(p, "B", self.tmp / "out" / "B", position=2, world_seed_value=sf.world_seed("toy", 123, "ab" * 16))
        with gzip.open(self.tmp / "out" / "B" / "replay.jsonl.gz", "rt") as f:
            rows = [json.loads(x) for x in f]
        head = rows[0]
        self.assertEqual(head["ev"], "header")
        self.assertNotIn("seed_hidden", head)
        self.assertEqual(head["cfg"]["seed"], sf.world_seed("toy", 123, "ab" * 16))
        self.assertGreater(head["cfg"]["seed"], 1 << 62)
        self.assertEqual(head["series"], {"format": sf.REPLAY_FORMAT, "you": "B", "match": 2})
        self.assertEqual({r["ev"] for r in rows[1:]}, {"cmd", "resume", "end"})
        self.assertEqual(rows[1], {"ev": "cmd", "k": 1, "seat": "A", "cmd": {"q": [0.1]}})
        self.assertTrue(all("ts" not in r for r in rows))
        # without the world seed (a hidden seed this host cannot resolve): statistics only, no recording
        sf.write_feed(p, "A", self.tmp / "out" / "A2", position=2, world_seed_value=None)
        self.assertFalse((self.tmp / "out" / "A2" / "replay.jsonl.gz").exists())
        self.assertIsNone(canon.read_json(self.tmp / "out" / "A2" / "stats.json")["replay"]["file"])

    def test_world_seed_is_the_cores(self):
        sys.path.insert(0, str(REPO))
        from core import seeds  # noqa: PLC0415
        self.assertEqual(sf.WORLD_SEED_SCHEME, seeds.WORLD)
        for args in (("soccer_hsl", 123456, "0f" * 16), ("x", 7, ""), ("y", 999999, "a" * 32)):
            self.assertEqual(sf.world_seed(*args), seeds.world_seed(*args))

    def test_refusal_classes(self):
        for text, cls in (("q[7] must be in [-3.3, 3.3]", "value out of range"),
                          ("robot 3 is penalized (leaving the field)", "robot unavailable (penalized, removed or fallen)"),
                          ("robot 1 has fallen; it is stood up 3 s after the fall",
                           "robot unavailable (penalized, removed or fallen)"),
                          ("invalid action: the action layer could not read it (see /spec for the command schema)",
                           "malformed"),
                          ("v must be a finite number", "malformed"), ("something new", "other")):
            self.assertEqual(sf.refusal_class(text), cls, text)
        self.assertEqual(sf.refusal_reason("robot 3 is penalized (B2 pushed back)"), "robot N is penalized (B2 pushed back)")
        many = [{"k": i, "error": f"field_{i} must be in [0, 1]"} for i in range(sf.REASONS_MAX + 3)]
        out = sf.refusal_reasons(many, lambda k: k)
        self.assertEqual(len(out["by_reason"]), sf.REASONS_MAX)
        self.assertEqual(out["other_reasons"], {"reasons": 3, "count": 3})

    def test_md_block(self):
        md = "\n".join(sf.md_block({"time_added_s": 12.5, "per_robot": {"you": {"A1": {"touches": 3, "walked_m": 1.25}},
                                                                     "opponent": {"B1": {"touches": 1}}},
                                    "shootout": {"kicks": [{"n": 1, "result": "goal"}, {"n": 2, "result": "saved"}]}}))
        self.assertIn("- time added s: 12.5", md)
        self.assertIn("| A1 | 3 | 1.25 |", md)
        self.assertIn("| 2 | 2 | saved |", md)
        self.assertNotIn("\n\n\n", md)
        self.assertIn("more in stats.json", "\n".join(sf.md_block({"x": "y" * 50}, budget=20)))

    def test_solo_result_line(self):
        """PERSIST4 (11-03): a one-side event (a time trial, a trick show) has no opponent: the result line gives the
        seat's score alone."""
        st = {"match": 1, "result": {"you": "finished", "score_you_opp": [1.674282, None], "how": "match_over",
                                     "end_t": 77.77, "solo": True},
              "you": {"seat": "A", "side": "A", "side_index": 0}, "events": {}, "your_seat": {}}
        md = sf.stats_md(st)
        self.assertIn("- Result: your score 1.67 (no opponent in this event), ended by match_over at t = 77.77 s.", md)
        self.assertNotIn("you : opponent", md)
        self.assertNotIn("## Events per side", md)          # no events recorded: no empty heading
        st["events"] = {"per_side": {"you": {}}}
        self.assertNotIn("## Events per side", sf.stats_md(st))
        st["events"] = {"per_side": {"you": {"gate": 19}}}
        self.assertIn("## Events per side\n\n- you: gate 19", sf.stats_md(st))

    def test_sport_hook(self):
        rd = synthetic_run(self.tmp)
        p = sf._Pass(rd, self.tmp / "out")
        hook = self.tmp / "hook.py"
        hook.write_text("def series_stats(ctx):\n    return {'n_events': len(ctx['events']), 'you': ctx['you_side']}\n")
        with mock.patch.object(sf, "REPO", self.tmp / "repo"):
            (self.tmp / "repo" / "sports" / "toy").mkdir(parents=True)
            (self.tmp / "repo" / "sports" / "toy" / "series_stats.py").write_text(hook.read_text())
            st = sf.build_stats(p, "A")
            self.assertEqual(st["sport_stats"], {"n_events": 10, "you": "A"})
            (self.tmp / "repo" / "sports" / "toy" / "series_stats.py").write_text("def series_stats(ctx):\n  1/0\n")
            self.assertIn("ZeroDivisionError", sf.build_stats(p, "A")["sport_stats"]["error"])


class Previous(unittest.TestCase):
    def test_previous_match_per_seat(self):
        tmp = Path(tempfile.mkdtemp(prefix="eo-feed-prev-"))
        rd = synthetic_run(tmp)
        store = carry.SnapshotStore(tmp / "_snapshots")
        tar = tmp / "x.tar"
        tar.write_bytes(b"")
        d = store.put(tar, {"digest": "sha256:" + "1" * 64, "entries": []}, "FX-1/run-1", "B")   # played B then
        fixture = {"continuity": "persistent", "carry_in": {
            "A": {"line": "L1", "position": 2, "of": 3, "snapshot": d, "from_run": "FX-1/run-1"},
            "B": {"line": "L2", "position": 1, "of": 3, "snapshot": "empty", "from_run": None}}}
        prev = sf.previous(fixture, store, tmp)
        self.assertEqual(set(prev), {"A"})
        self.assertEqual((prev["A"]["seat"], prev["A"]["position"], prev["A"]["run_dir"]), ("B", 1, rd))
        # the line decides when the previous fixture names it (two seats with identical states share one snapshot)
        store.put(tar, {"digest": "sha256:" + "1" * 64, "entries": []}, "FX-1/run-1", "A")
        canon.write_json(rd / "fixture.json", {"carry_in": {"A": {"line": "L2"}, "B": {"line": "L1"}}})
        self.assertEqual(sf.previous(fixture, store, tmp)["A"]["seat"], "B")
        canon.write_json(rd / "fixture.json", {"carry_in": {"A": {"line": "L1"}, "B": {"line": "L2"}}})
        self.assertEqual(sf.previous(fixture, store, tmp)["A"]["seat"], "A")
        canon.write_json(rd / "fixture.json", {})                  # no lines there: A is among the producers
        self.assertEqual(sf.previous(fixture, store, tmp)["A"]["seat"], "A")
        self.assertEqual(sf.previous({"continuity": "fresh", "carry_in": {"A": "none"}}, store, tmp), {})


class RunnerFeed(Base):
    def runner(self, be):
        from framework.run import runner  # noqa: PLC0415
        return runner.Runner(be, runs_dir=self.tmp / "runs", log=lambda *a: None, refused_wait_s=0)

    def test_match_two_gets_match_one(self):
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        first = fx.make(tv, ents, continuity="persistent",
                        carry_in={s: {"line": f"L-{s}", "position": 1, "of": 2, "snapshot": "empty", "from_run": None}
                                  for s in tv.seats})
        be1 = FakeBackend(seat_files={"A": {"app/output/HANDOFF.md": "a"}})
        r1 = self.runner(be1).run(first)[-1]
        self.assertTrue(r1["outcome"]["valid"])
        self.assertFalse((self.tmp / "runs" / first["fixture_id"] / "run-1" / "series").exists())   # match 1: none
        second = fx.make(tv, ents, continuity="persistent",
                         carry_in={s: {"line": f"L-{s}", "position": 2, "of": 2,
                                       "snapshot": r1["carry"][s]["out_candidate"], "from_run": r1["run_id"]}
                                   for s in tv.seats})
        be2 = FakeBackend()
        seen = {}

        def look(backend, h):                   # while match 2 runs: what each seat has at /app/series/prev
            for s in tv.seats:
                d = h.root / s / "app" / "series" / "prev"
                seen[s] = sorted(x.name for x in d.iterdir()) if d.is_dir() else []
                seen[s + "_stats"] = canon.read_json(d / "stats.json") if d.is_dir() else None
        r2 = self.runner(be2).run(second, hooks={"running": look})[-1]
        self.assertTrue(r2["outcome"]["valid"])
        for s in tv.seats:
            self.assertEqual(seen[s], ["replay.jsonl.gz", "stats.json", "stats.md"])
            self.assertEqual(seen[s + "_stats"]["you"]["seat"], s)
            self.assertEqual(seen[s + "_stats"]["run"], r1["run_id"])
            self.assertEqual(seen[s + "_stats"]["match"], 1)
        self.assertEqual(seen["A_stats"]["result"]["you"], "won")       # the fake world: A wins 5:2
        self.assertEqual(seen["B_stats"]["result"]["score_you_opp"], [2, 5])
        rdir = self.tmp / "runs" / second["fixture_id"] / "run-1"
        feed = canon.read_json(rdir / "series" / "feed.json")
        self.assertEqual(set(feed["seats"]), set(tv.seats))
        ev = canon.read_json(rdir / "evidence.json")
        sealed = {i["path"]: i for i in ev["items"]}
        for f in ("series/feed.json", "series/A/stats.json", "series/B/replay.jsonl.gz"):
            self.assertIn(f, sealed)                                    # sealed with the Run's evidence
        self.assertEqual(sealed["series/A/stats.json"]["name"], "series:A/stats.json")
        self.assertEqual(r2["carry"]["A"]["out_candidate"], r1["carry"]["A"]["out_candidate"])   # never carried
        events = [json.loads(x) for x in (rdir / "platform" / "events.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(e["seat"] for e in events if e.get("ev") == "series_feed"), sorted(tv.seats))
        r = self.runner(FakeBackend()).run(fx.make(tv, ents))[-1]          # fresh: no feed
        self.assertFalse((self.tmp / "runs" / r["run_id"].split("/")[0] / "run-1" / "series").exists())


if __name__ == "__main__":
    unittest.main(verbosity=1)
