#!/usr/bin/env python3
"""Unit tests of the Continual Learning series driver (tools/continual/series.py) on the fake backend: the series
file check (never a hidden seed value), the seats alternating match by match, each entrant's workspace carried by
entrant whichever seat it played, position k of K from match 1, a line keeping its opponent code, a void match played
again from the same carry-in on the same seed, the stop file, the series-feed switch, and a resumed series that
replays nothing.

    python3 tools/continual/tests/test_series.py        (standard library only)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "continual"))

from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import canon  # noqa: E402
from framework.run.tests.test_run import TT, Base  # noqa: E402

import series as S  # noqa: E402


def series_file(task_key: str, **kw) -> dict:
    s = {"schema": S.SCHEMA, "id": "T1", "task": task_key, "matches": 3,
         "entrants": [{"name": "x", "entry": "oracle"}, {"name": "y", "entry": "nop"}],
         "seeds": {"dev": [1, 2, 3]}, "max_runs": 1}
    s.update(kw)
    return s


class Check(unittest.TestCase):
    def test_a_good_file(self):
        self.assertEqual(S.check(series_file("k")), [])

    def test_never_a_hidden_seed_value(self):
        self.assertTrue(any("public dev seeds" in p for p in S.check(series_file("k", seeds={"dev": [1, 2, 123456]}))))
        bad = S.check(series_file("k", seeds={"hidden": ["hidden-pool/duel/1", "hidden-pool/duel/2",
                                                         "hidden-pool/duel/3"]}))
        self.assertTrue(any("competition" in p for p in bad))
        ok = series_file("k", seeds={"hidden": ["hidden-pool/duel/1", "hidden-pool/duel/2", "hidden-pool/duel/3"],
                                     "competition": "c"})
        self.assertEqual(S.check(ok), [])
        self.assertTrue(S.check(series_file("k", seeds={"hidden": [654321, 2, 3], "competition": "c"})))

    def test_too_few_seeds_unknown_keys_feed(self):
        self.assertTrue(S.check(series_file("k", matches=7)))
        self.assertTrue(S.check(series_file("k", seed_value=3)))
        self.assertTrue(S.check(series_file("k", series_feed="maybe")))

    def test_seats_alternate(self):
        s = series_file("k", matches=4)
        self.assertEqual([S.seats_of(s, k, ["A", "B"]) for k in (1, 2, 3, 4)],
                         [{"A": "x", "B": "y"}, {"A": "y", "B": "x"}, {"A": "x", "B": "y"}, {"A": "y", "B": "x"}])
        self.assertEqual(S.seats_of(dict(s, seats="fixed"), 2, ["A", "B"]), {"A": "x", "B": "y"})
        one = dict(s, entrants=[{"name": "x", "entry": "oracle"}])
        self.assertEqual(S.seats_of(one, 2, ["A"]), {"A": "x"})
        self.assertIn("hidden reference", S.plan(dict(s, seeds={"hidden": ["hidden-pool/duel/7"] * 4,
                                                                "competition": "c"}), ["A", "B"])[0]["seed"])


class Drive(Base):
    def drive(self, s, scripts=None, state="st", feed_seen=None):
        scripts = list(scripts or [])

        def factory(rows):
            return FakeBackend(script=scripts.pop(0)) if scripts else FakeBackend()
        return S.Series(s, self.tmp / state, self.tmp / "runs", factory,
                        runner_kw={"log": lambda *a: None, "refused_wait_s": 0})

    def fixture(self, st_dir, k, t):
        return json.loads((st_dir / "fixtures" / f"T1-m{k}-t{t}.json").read_text())

    def test_three_matches_carried_by_entrant(self):
        tv = self.view(TT)
        s = series_file(tv.key)
        d = self.drive(s)
        self.assertEqual(d.run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual(st["status"], "done")
        self.assertEqual([st["matches"][k]["status"] for k in "123"], ["valid"] * 3)
        f1, f2, f3 = (self.fixture(self.tmp / "st", k, 1) for k in (1, 2, 3))
        self.assertEqual({x: r["entry"] for x, r in f1["seats"].items()}["A"].split("@")[0], "oracle")
        self.assertEqual({x: r["entry"] for x, r in f2["seats"].items()}["A"].split("@")[0], "nop")   # alternated
        for f, k in ((f1, 1), (f2, 2), (f3, 3)):
            self.assertEqual(f["continuity"], "persistent")
            self.assertEqual({c["position"] for c in f["carry_in"].values()}, {k})
            self.assertEqual({c["of"] for c in f["carry_in"].values()}, {3})     # told "of 3" from match 1
            self.assertEqual(f["seed"], {"kind": "dev", "value": k})
            self.assertEqual(f["kind"], "adhoc")
        self.assertEqual({c["snapshot"] for c in f1["carry_in"].values()}, {"empty"})
        r1 = canon.read_json(Path(st["matches"]["1"]["run_dir"]) / "run.json")
        # x played seat A in match 1 and seat B in match 2: its line and snapshot follow it
        self.assertEqual(f2["carry_in"]["B"]["line"], "L-x")
        self.assertEqual(f2["carry_in"]["B"]["snapshot"], r1["carry"]["A"]["out_candidate"])
        self.assertEqual(f2["carry_in"]["A"]["snapshot"], r1["carry"]["B"]["out_candidate"])
        self.assertEqual(f2["carry_in"]["B"]["from_run"], r1["run_id"])
        self.assertEqual(f2["codes"]["B"], f1["codes"]["A"])                     # a line keeps its code
        self.assertEqual(f3["carry_in"]["A"]["line"], "L-x")
        for k in "123":
            self.assertTrue((self.tmp / "st" / "manifests" / f"m{k}.sha256").is_file())
        # a resumed series replays nothing
        self.assertEqual(self.drive(s).run(), 0)
        self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())

    def test_void_match_replayed_from_the_same_carry_in(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=2)
        d = self.drive(s, scripts=[{}, {1: "platform_fault"}, {}])     # match 1 valid; match 2 try 1 void, try 2 valid
        self.assertEqual(d.run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual(st["matches"]["2"]["tries"], 2)
        t1, t2 = self.fixture(self.tmp / "st", 2, 1), self.fixture(self.tmp / "st", 2, 2)
        self.assertEqual(t1["seed"], t2["seed"])
        self.assertEqual(t1["carry_in"], t2["carry_in"])
        self.assertNotEqual(t1["fixture_id"], t2["fixture_id"])

    def test_no_result_skipped_as_the_protocol_says(self):
        """Two void Fixtures of match 2: no_result, skipped; match 3 carries the lines' last valid match (match 1)."""
        tv = self.view(TT)
        s = series_file(tv.key)
        d = self.drive(s, scripts=[{}, {1: "platform_fault"}, {1: "platform_fault"}, {}])
        self.assertEqual(d.run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual([st["matches"][k]["status"] for k in "123"], ["valid", "no_result", "valid"])
        self.assertEqual((st["status"], st["valid_matches"]), ("done", 2))              # K - 1 = 2 valid: it counts
        r1 = canon.read_json(Path(st["matches"]["1"]["run_dir"]) / "run.json")
        f3 = self.fixture(self.tmp / "st", 3, 1)
        self.assertEqual({c["from_run"] for c in f3["carry_in"].values()}, {r1["run_id"]})
        self.assertEqual({c["position"] for c in f3["carry_in"].values()}, {2})       # a no_result takes no position
        self.assertEqual(f3["seed"], {"kind": "dev", "value": 3})                     # match 3's own seed
        self.assertEqual(f3["carry_in"]["A"]["line"], "L-x")                          # seats by match number

    def test_too_few_valid_matches_void_the_series(self):
        tv = self.view(TT)
        s = series_file(tv.key)
        d = self.drive(s, scripts=[{1: "platform_fault"}] * 4 + [{}])
        self.assertEqual(d.run(), 4)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["status"], st["valid_matches"]), ("void", 1))

    def test_no_result_stop(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=2, no_result="stop")
        d = self.drive(s, scripts=[{1: "platform_fault"}, {1: "platform_fault"}])
        self.assertEqual(d.run(), 3)
        self.assertEqual(json.loads((self.tmp / "st" / "state.json").read_text())["status"], "stopped")

    def test_interrupted_driver_resumes(self):
        """A driver killed during match 2 (the Runner raises): the next start counts that try and plays match 2 again
        from the same carry-in."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=2)
        from framework.run import runner  # noqa: PLC0415
        real = runner.Runner.run
        calls = []

        def run_once_then_die(self_, fixture, *a, **k):
            calls.append(fixture["labels"]["match"])
            if len(calls) == 2:
                raise runner.RunnerInterrupted("stopped by the operator")
            return real(self_, fixture, *a, **k)
        with mock.patch.object(runner.Runner, "run", run_once_then_die):
            self.assertEqual(self.drive(s).run(), 130)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["status"], st["matches"]["2"]["status"]), ("interrupted", "void"))
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["2"]["status"], st["matches"]["2"]["tries"]), ("valid", 2))
        t1, t2 = self.fixture(self.tmp / "st", 2, 1), self.fixture(self.tmp / "st", 2, 2)
        self.assertEqual(t1["carry_in"], t2["carry_in"])

    def test_stop_file(self):
        tv = self.view(TT)
        (self.tmp / "st").mkdir()
        (self.tmp / "st" / "STOP").write_text("")
        self.assertEqual(self.drive(series_file(tv.key)).run(), 0)
        self.assertEqual(json.loads((self.tmp / "st" / "state.json").read_text())["status"], "stopped_by_operator")

    def test_series_feed_switch(self):
        tv = self.view(TT)
        for feed, want in (("on", True), ("off", False)):
            s = series_file(tv.key, matches=2, series_feed=feed)
            self.assertEqual(self.drive(s, state=f"st-{feed}").run(), 0)
            st = json.loads((self.tmp / f"st-{feed}" / "state.json").read_text())
            self.assertEqual((Path(st["matches"]["2"]["run_dir"]) / "series").is_dir(), want, feed)
            self.assertFalse((Path(st["matches"]["1"]["run_dir"]) / "series").is_dir())


class Examples(unittest.TestCase):
    """The shipped example series on this tree's real Tasks and Entries: match 1's Fixture validates."""

    def first_fixture(self, name):
        from framework.run import entries, fixture as fx, tasks  # noqa: PLC0415
        s = S.load(REPO / "tools" / "continual" / "examples" / name)
        try:
            task = tasks.resolve(s["task"])
        except (FileNotFoundError, ValueError) as e:
            self.skipTest(f"{s['task']}: {e} (the champion Task: python3 tools/continual/champion_task.py)")
        ents = {e["name"]: entries.resolve(e["entry"]) for e in s["entrants"]}
        f = S.make_fixture(s, 1, task, ents, S.seats_of(s, 1, list(task.seats)), None)
        self.assertEqual(fx.validate(f, task), [])
        comp = S.competition_for(s, task, ents)
        self.assertEqual(comp["tasks"][0]["ref"], {"key": task.key, "release": task.release})
        self.assertEqual(len(comp["entrants"]), len(ents))
        return s, f

    def test_duel(self):
        s, f = self.first_fixture("duel_series.json")
        self.assertEqual(set(f["seats"]), {"A", "B"})
        self.assertEqual({c["of"] for c in f["carry_in"].values()}, {7})
        self.assertNotIn("draws", f)

    def test_champion(self):
        s, f = self.first_fixture("champion_series.json")
        self.assertEqual(f["overrides"], {"RCB_LEVEL": "4", "RCB_PLATFORM_CPUS": "last:8", "RO_PLATFORM_UNDERSIZE": "allow"})
        self.assertTrue(f["draws"])
        self.assertEqual(f["carry_in"]["A"]["line"], "L-astra62")


if __name__ == "__main__":
    unittest.main()
