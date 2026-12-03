#!/usr/bin/env python3
"""Unit tests of the Continual Learning series driver (tools/continual/series.py) on the fake backend: the series
file check (never a hidden seed value), the seats alternating match by match, each entrant's workspace carried by
entrant whichever seat it played, position k of K from match 1, a line keeping its opponent code, a void match played
again from the same carry-in on the same seed, the stop file, the series-feed switch, and a resumed series that
replays nothing; strict checks of the series file, a resume with other inputs refused, one driver per state
directory, a valid Run never played twice after a crash, an operator's interrupt and errors that are no match result
(RunnerError, a backend that cannot be made) not counted as a try, `retry`, `check` resolving the Task and entries,
the exit codes and one-line errors of the CLI, and the champion Task maker's hooks and as-run verdict.

    python3 tools/continual/tests/test_series.py        (standard library only; numpy for the champion maker tests)

The framework's test tasks (framework/run/tests/shapes.py) and the example Tasks write their Harbor packages under
tasks/ (about 0.8 GB); the packages this run wrote are removed at the end (those present before are kept).
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "continual"))

TASK_FILES = ("taskspec.json", "instruction.md", "manifest.json", "manifest.lock.json", "release.json")  # = generate.py
PACKAGED_BEFORE = {d.name for d in (REPO / "tasks").iterdir() if (d / "task.toml").is_file()} \
    if (REPO / "tasks").is_dir() else set()


def tearDownModule():
    """Remove the Harbor packages this run wrote under tasks/ (build products; the Task's own files stay)."""
    for d in sorted((REPO / "tasks").iterdir()) if (REPO / "tasks").is_dir() else []:
        if d.name in PACKAGED_BEFORE or "__" in d.name or not (d / "task.toml").is_file() \
                or not (d / "manifest.lock.json").is_file():
            continue
        for x in d.iterdir():
            if x.name not in TASK_FILES:
                shutil.rmtree(x) if x.is_dir() else x.unlink()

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

    def test_strict_types(self):
        """Strings for booleans, a boolean for a number, a top-level array: refused with one line each."""
        self.assertTrue(any("draws: true or false" in p for p in S.check(series_file("k", draws="false"))))
        self.assertTrue(any("save_everything" in p for p in S.check(series_file("k", save_everything="false"))))
        self.assertTrue(S.check(series_file("k", matches=True)))
        self.assertTrue(S.check(series_file("k", max_tries=True)))
        self.assertTrue(S.check(series_file("k", seeds={"dev": [True, 2, 3]})))
        self.assertTrue(S.check(series_file("k", entrants=["oracle", "nop"])))
        self.assertTrue(S.check(series_file("k", id=7)))
        self.assertEqual(S.check([1, 2]), ["the series file must be a JSON object (an eo-series/1 record), not a list"])
        self.assertEqual(S.check(series_file("k", draws=False, save_everything=True)), [])

    def test_equivalent_hidden_references_are_one_seed(self):
        """The Runner resolves Task + integer index (+ level): duel/1, duel/01 and other/1 are one seed; a five-digit
        index is no reference; a level cell (match/l4/1) is one."""
        same = series_file("k", seeds={"hidden": ["hidden-pool/duel/1", "hidden-pool/duel/01", "hidden-pool/other/1"],
                                       "competition": "c"})
        self.assertTrue(any("resolve to the same seed" in p for p in S.check(same)), S.check(same))
        five = series_file("k", seeds={"hidden": ["hidden-pool/duel/1", "hidden-pool/duel/2", "hidden-pool/duel/12345"],
                                       "competition": "c"})
        self.assertTrue(any("not a hidden seed reference" in p for p in S.check(five)))
        lvl = series_file("k", seeds={"hidden": ["hidden-pool/match/l4/1", "hidden-pool/match/l4/2",
                                                 "hidden-pool/match/l4/3"], "competition": "c"})
        self.assertEqual(S.check(lvl), [])

    def test_every_committed_tasks_own_reference_forms_are_accepted(self):
        """For every committed Task: each reference form its declared hidden cell allows (a fixed-level cell such as
        drone racing's racing/L2: hidden-pool/racing/l2/<i>; a format with registered levels: every level; else the
        bare format) is accepted and resolves to a registered cell; a Task whose format the sport's seed registration
        lacks is refused early with one sentence: it runs on public dev seeds only."""
        from framework.run import tasks  # noqa: PLC0415
        n, dev_only = 0, []
        for d in sorted((REPO / "tasks").iterdir()):
            if "__" in d.name or not (d / "taskspec.json").is_file():
                continue
            tv = tasks.view(d)
            for decl in tv.hidden_cells or ([tv.seed_cell] if tv.seed_cell else []):
                fmt, fixed = tasks._fmt_level(decl)
                cells = [c for c in tasks.registered_cells(tv.sport) or [] if tasks._fmt_level(c)[0] == fmt]
                if not cells:
                    why = tasks.hidden_ref_problem(f"hidden-pool/{fmt}/1", tv)
                    self.assertIn("runs on public dev seeds only", why or "", d.name)
                    self.assertEqual(why.count(". "), 0, why)                               # one sentence
                    dev_only.append(d.name)
                    continue
                forms = ([f"{fmt}/l{fixed}"] if fixed is not None else
                         [f"{f}/l{lv}" for f, lv in (tasks._fmt_level(c) for c in cells) if lv is not None]
                         + ([fmt] if fmt in cells else []))
                self.assertTrue(forms, (d.name, decl))
                for f in forms:
                    key, why = tasks.resolve_hidden_cell(f"hidden-pool/{f}/1", tv)
                    self.assertIsNone(why, (d.name, f))
                    self.assertIn(key[0], cells, (d.name, f))
                    n += 1
        self.assertGreater(n, 60)
        self.assertEqual(sorted(dev_only), ["athletics-100m-duel-engineer-standard", "athletics-110mh-duel-engineer-standard",
                                            "soccer_hsl-match_b-engineer-standard", "soccer_hsl-team_match-engineer-standard",
                                            "soccer_hsl-team_match_b-engineer-standard"])

    def test_a_dev_seed_only_task_is_refused_by_series_check_and_run_validation(self):
        """`./eo series check` (exit 2, one line) and a fixture's validation (`./eo run`) refuse a hidden reference on
        a Task whose format has no registered hidden seeds, before anything runs; no seed value is read."""
        import contextlib, io  # noqa: E401, PLC0415
        from framework.run import fixture as fx, tasks  # noqa: PLC0415
        tv = tasks.view(REPO / "tasks" / "soccer_hsl-team_match-engineer-standard")
        why = tasks.hidden_ref_problem("hidden-pool/team_match/1", tv)
        self.assertIn("runs on public dev seeds only", why)
        bad = fx.validate({"seed": {"kind": "hidden", "ref": "hidden-pool/team_match/1"}}, tv)
        self.assertTrue(any("public dev seeds only" in b for b in bad), bad)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s.json"
            f.write_text(json.dumps(series_file(tv.key, seeds={"hidden": ["hidden-pool/team_match/1",
                                                                          "hidden-pool/team_match/2",
                                                                          "hidden-pool/team_match/3"],
                                                               "competition": "c"})))
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = S.main(["check", str(f)])
            self.assertEqual(rc, 2)
            self.assertIn("runs on public dev seeds only", err.getvalue())

    def test_drone_racing_and_level_variants(self):
        """Drone racing's own racing/l2 references pass, another level does not; on a duel without levels duel/1,
        duel/l1/1 and duel/l2/1 are one seed; on a match task match/l1/1 and match/l2/1 are two."""
        from framework.run import tasks  # noqa: PLC0415
        dr = tasks.view(REPO / "tasks" / "drone-racing-engineer-persistent-standard")
        self.assertIsNone(tasks.hidden_ref_problem("hidden-pool/racing/l2/1", dr))
        self.assertIn("plays its hidden cell", tasks.hidden_ref_problem("hidden-pool/racing/l1/1", dr))
        ex = S.load(REPO / "tools" / "continual" / "examples" / "duel_series.json")
        s = dict(ex, seeds={"hidden": ["hidden-pool/duel/1", "hidden-pool/duel/l1/1", "hidden-pool/duel/l2/1"],
                            "competition": "c"})
        self.assertTrue(any("resolve to the same seed" in p for p in S.check_resolved(s)), S.check_resolved(s))
        mt = tasks.view(REPO / "tasks" / "soccer_ssl-match-engineer-persistent-standard")
        keys = {tasks.resolve_hidden_cell(f"hidden-pool/match/l{lv}/1", mt)[0] for lv in (1, 2)}
        self.assertEqual(len(keys), 2)
        self.assertIn("no registered hidden seeds", tasks.hidden_ref_problem("hidden-pool/match/1", mt))

    def test_the_series_level_must_be_the_seeds_level(self):
        """Drone racing plays racing/L2: a series with level 1 and racing/l2 seeds is refused (the fixture would draw
        a level-2 seed while the run plays level 1); level 2 passes; a soccer match series at level 2 with a
        match/l1 seed is refused."""
        from framework.run import tasks  # noqa: PLC0415
        dr = tasks.view(REPO / "tasks" / "drone-racing-engineer-persistent-standard")
        refs = ["hidden-pool/racing/l2/1", "hidden-pool/racing/l2/2"]
        bad = S.hidden_problems({"matches": 2, "level": 1, "seeds": {"hidden": refs}}, dr)
        self.assertTrue(any("level" in b for b in bad), bad)
        self.assertEqual(S.hidden_problems({"matches": 2, "level": 2, "seeds": {"hidden": refs}}, dr), [])
        self.assertEqual(S.hidden_problems({"matches": 2, "seeds": {"hidden": refs}}, dr), [])
        mt = tasks.view(REPO / "tasks" / "soccer_ssl-match-engineer-persistent-standard")
        bad = S.hidden_problems({"matches": 2, "level": 2, "seeds": {"hidden": ["hidden-pool/match/l2/1",
                                                                                "hidden-pool/match/l1/2"]}}, mt)
        self.assertEqual(len(bad), 1, bad)
        self.assertIn("level-1 seed", bad[0])

    def test_hidden_reference_of_another_pool_refused_on_the_task(self):
        ex = S.load(REPO / "tools" / "continual" / "examples" / "duel_series.json")
        s = dict(ex, seeds={"hidden": ["hidden-pool/duel/1", "hidden-pool/match/2", "hidden-pool/duel/3"],
                            "competition": "c"})
        self.assertTrue(any("is not the Task's hidden cell" in p for p in S.check_resolved(s)), S.check_resolved(s))
        s["seeds"]["hidden"][1] = "hidden-pool/duel/2"
        self.assertEqual(S.check_resolved(s), [])

    def test_hidden_references_never_repeat(self):
        rep = series_file("k", seeds={"hidden": ["hidden-pool/duel/1"] * 3, "competition": "c"})
        self.assertTrue(any("repeated" in p for p in S.check(rep)))
        self.assertTrue(S.check(series_file("k", seeds={"dev": [1, 2, 3], "competition": "c"})))
        # repeated dev seeds: valid (practice), with a note
        dup = series_file("k", seeds={"dev": [1, 2, 1]})
        self.assertEqual(S.check(dup), [])
        self.assertTrue(S.warnings(dup))
        self.assertEqual(S.warnings(series_file("k")), [])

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

    def test_an_official_fixture_names_its_tasks_pool(self):
        """framework/run/fixture.validate: an official Fixture's hidden reference must be resolvable and of the
        Task's own cell (one place, the one the Runner reads)."""
        from framework.run import entries, fixture as fx  # noqa: PLC0415
        tv = self.view(TT)
        seats = dict(zip(tv.seats, (entries.resolve("oracle"), entries.resolve("nop"))))
        cell = (tv.hidden_cells or [tv.seed_cell])[0]
        ok = fx.make(tv, seats, kind="official", seed={"kind": "hidden", "ref": f"hidden-pool/{cell}/1"},
                     competition="c")
        self.assertEqual([p for p in fx.validate(ok, tv) if "hidden" in p], [])
        with self.assertRaisesRegex(fx.FixtureError, "is not the Task's hidden cell"):
            fx.make(tv, seats, kind="official", seed={"kind": "hidden", "ref": "hidden-pool/zzz/1"}, competition="c")
        ok["seed"] = {"kind": "hidden", "ref": "hidden-pool/zzz/1"}
        self.assertTrue(any("is not the Task's hidden cell" in p for p in fx.validate(ok, tv)))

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
        """An operator stops the driver during match 2 (the Runner raises RunnerInterrupted): exit 130, the try does not
        count, and the next start plays match 2 again from the same carry-in."""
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
        self.assertEqual((st["matches"]["2"]["status"], st["matches"]["2"]["tries"]), ("valid", 1))
        t1, t2 = self.fixture(self.tmp / "st", 2, 1), self.fixture(self.tmp / "st", 2, 2)
        self.assertEqual(t1["carry_in"], t2["carry_in"])

    def test_two_interrupts_never_use_up_the_tries(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=2)
        from framework.run import runner  # noqa: PLC0415

        def die(self_, fixture, *a, **k):
            raise runner.RunnerInterrupted("stopped by the operator")
        with mock.patch.object(runner.Runner, "run", die):
            self.assertEqual(self.drive(s).run(), 130)
            self.assertEqual(self.drive(s).run(), 130)
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))

    def test_crash_after_a_valid_run_never_plays_it_again(self):
        """The driver dies after the Runner sealed a valid Run of match 1 but before the state recorded it: the next
        start adopts that Run (no second Fixture, one try)."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=2)
        from framework.run import runner  # noqa: PLC0415
        real = runner.Runner.run

        def run_then_die(self_, fixture, *a, **k):
            real(self_, fixture, *a, **k)
            raise SystemExit("the driver host went down")
        with mock.patch.object(runner.Runner, "run", run_then_die):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertTrue(st["matches"]["1"].get("pending"))
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))
        self.assertTrue(st["matches"]["1"]["history"][-1]["recovered"])
        self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())
        self.assertTrue((self.tmp / "st" / "manifests" / "m1.sha256").is_file())

    def _die_after(self, edit):
        """Runner.run plays the Fixture, then `edit(run_dir)` rewrites what was on disk when the driver died, and
        the driver dies (SystemExit) before the state records anything."""
        from framework.run import runner  # noqa: PLC0415
        real = runner.Runner.run

        def run_then_die(self_, fixture, *a, **k):
            runs = real(self_, fixture, *a, **k)
            edit(Path(self_.runs_dir) / fixture["fixture_id"] / f"run-{runs[-1]['attempt']}")
            raise SystemExit("the driver host went down")
        return mock.patch.object(runner.Runner, "run", run_then_die)

    def test_a_run_record_without_a_verdict_is_no_result(self):
        """The driver died right after the Run record was created (outcome.valid false, state created): that is no
        verdict, the try does not count, and the match is played (max_tries 1 would otherwise make it no_result)."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)

        def unjudged(rd):
            r = json.loads((rd / "run.json").read_text())
            r.update(state="created", outcome={"valid": False, "rerun": "none", "next_run": None})
            (rd / "run.json").write_text(json.dumps(r))
        with self._die_after(unjudged):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))

    def test_a_judged_valid_run_whose_snapshots_were_not_promoted_is_adopted_and_promoted(self):
        """The driver died after the verdict but before the Runner made the carry-out advanceable: the next start
        adopts the Run and promotes its snapshots, so match 2 carries them in (it stopped with exit 6 before)."""
        from framework.run import carry  # noqa: PLC0415
        tv = self.view(TT)
        s = series_file(tv.key, matches=2)

        def unpromoted(rd):
            r = json.loads((rd / "run.json").read_text())
            store = carry.SnapshotStore(self.tmp / "runs" / "_snapshots")
            for c in r["carry"].values():
                meta = store.meta(c["out_candidate"])
                meta["advanceable_from"] = [x for x in meta["advanceable_from"] if x != r["run_id"]]
                canon.write_json(store.meta_path(c["out_candidate"]), meta)
        with self._die_after(unpromoted):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual([st["matches"][k]["status"] for k in "12"], ["valid", "valid"])

    def _valid_verdicts(self):
        return [v for v in (canon.read_json(x) for x in sorted((self.tmp / "runs").glob("*/run-*/verdict.json")))
                if v and v.get("valid")]

    def test_crash_between_the_verdict_and_the_judged_state_adopts_the_verdict(self):
        """The driver dies after the Judge wrote a valid verdict.json but before the Run record said judged (state
        sealed, outcome.valid still false): the next start adopts that verdict, completes the record, and never plays
        the match again: one valid verdict for the match (max_tries 1 makes a replay visible as a second Fixture)."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=2, max_tries=1)

        def sealed_with_verdict(rd):
            r = json.loads((rd / "run.json").read_text())
            r.update(state="sealed", verdict=None, outcome={"valid": False, "rerun": "none", "next_run": None})
            r["timeline"].pop("judged", None)
            (rd / "run.json").write_text(json.dumps(r))
            self.assertTrue(json.loads((rd / "verdict.json").read_text())["valid"])
        with self._die_after(sealed_with_verdict):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual([(st["matches"][k]["status"], st["matches"][k]["tries"]) for k in "12"],
                         [("valid", 1), ("valid", 1)])
        self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())
        self.assertEqual(len(self._valid_verdicts()), 2)
        r1 = json.loads((Path(st["matches"]["1"]["run_dir"]) / "run.json").read_text())
        self.assertEqual((r1["state"], r1["outcome"]["valid"]), ("judged", True))

    def test_the_runner_never_rules_twice_on_a_sealed_run_with_a_verdict(self):
        """Runner.run on a Fixture whose Run has a valid verdict.json but a record left sealed: no second Run."""
        from framework.run import runner  # noqa: PLC0415
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)

        def sealed_with_verdict(rd):
            r = json.loads((rd / "run.json").read_text())
            r.update(state="sealed", verdict=None, outcome={"valid": False, "rerun": "none", "next_run": None})
            (rd / "run.json").write_text(json.dumps(r))
        with self._die_after(sealed_with_verdict):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        fixture = self.fixture(self.tmp / "st", 1, 1)
        runs = runner.Runner(FakeBackend(), runs_dir=self.tmp / "runs", log=lambda *a: None).run(fixture)
        self.assertEqual([(r["state"], r["outcome"]["valid"]) for r in runs], [("judged", True)])
        self.assertFalse((self.tmp / "runs" / fixture["fixture_id"] / "run-2").exists())

    def test_an_unreadable_record_or_verdict_stops_the_series_never_replays(self):
        """The driver died between the verdict and the judged state, and on resume the verdict (or the record) cannot
        be read: a truncated file, a read error, or another Run's verdict. The series stops with one clear line and
        plays nothing (a replay would give the match a second valid verdict); once the file is restored the valid
        Run is adopted."""
        import os  # noqa: PLC0415
        tv = self.view(TT)
        for breakage in ("truncated verdict", "unreadable verdict", "truncated record", "another run's verdict"):
            with self.subTest(breakage=breakage):
                self.tmp = Path(tempfile.mkdtemp(prefix="eo-series-unread-"))
                self.addCleanup(shutil.rmtree, self.tmp, True)
                s = series_file(tv.key, matches=1, max_tries=2)
                saved = {}

                def sealed_with_verdict(rd):
                    r = json.loads((rd / "run.json").read_text())
                    r.update(state="sealed", verdict=None, outcome={"valid": False, "rerun": "none", "next_run": None})
                    (rd / "run.json").write_text(json.dumps(r))
                    saved.update(rd=rd, verdict=(rd / "verdict.json").read_text(), run=(rd / "run.json").read_text())
                with self._die_after(sealed_with_verdict):
                    with self.assertRaises(SystemExit):
                        self.drive(s).run()
                rd = saved["rd"]
                if breakage == "truncated verdict":
                    (rd / "verdict.json").write_text(saved["verdict"][:40])
                elif breakage == "unreadable verdict":
                    os.chmod(rd / "verdict.json", 0)
                elif breakage == "truncated record":
                    (rd / "run.json").write_text(saved["run"][:40])
                else:
                    v = json.loads(saved["verdict"])
                    v["run_id"] = v["run_id"] + "-other"
                    (rd / "verdict.json").write_text(json.dumps(v))
                if breakage == "unreadable verdict" and os.access(rd / "verdict.json", os.R_OK):
                    os.chmod(rd / "verdict.json", 0o600)
                    continue                                   # running as root: no read error to make
                with self.assertRaises(S.SeriesError) as e:
                    self.drive(s).run()
                self.assertIn("nothing is", str(e.exception))
                self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())
                self.assertEqual(len(list((self.tmp / "runs").glob("*/run-*/verdict.json"))), 1)   # no replay
                os.chmod(rd / "verdict.json", 0o600)
                (rd / "verdict.json").write_text(saved["verdict"])
                (rd / "run.json").write_text(saved["run"])
                self.assertEqual(self.drive(s).run(), 0)
                st = json.loads((self.tmp / "st" / "state.json").read_text())
                self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))
                self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())

    def test_an_infrastructure_outage_counts_no_try_and_stops(self):
        """The review's S1: matches 1-2 valid, then the backend fails every Run before its match starts
        (provision_error: judged void on a platform fault, no match_start). The series stops with exit 6 and one line;
        no try counts and no match becomes no_result; once the backend works the same command finishes the series.
        A Run whose match did start and then failed on the platform still counts as a try (unchanged)."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=4, max_tries=1, seeds={"dev": [1, 2, 3, 1]})
        lines = []
        drv = self.drive(s, scripts=[{1: "valid"}, {1: "valid"}, {1: "provision_error"}, {1: "provision_error"}])
        drv._log = lines.append
        self.assertEqual(drv.run(), S.EXIT_ERROR)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual([st["matches"][k].get("status") for k in "12"], ["valid", "valid"])
        self.assertEqual((st["matches"]["3"]["tries"], st["matches"]["3"].get("status"), st["status"]),
                         (0, None, "error"))
        self.assertNotIn("4", st["matches"])
        self.assertTrue(any("ended before its match started" in x and "does not count" in x for x in lines), lines)
        self.assertEqual(self.drive(s).run(), 0)                      # the backend works again: the series goes on
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual([(st["matches"][k]["status"], st["matches"][k]["tries"]) for k in "1234"],
                         [("valid", 1)] * 4)
        self.tmp2 = self.tmp / "b"
        s2 = series_file(tv.key, matches=1, max_tries=1)
        d2 = S.Series(s2, self.tmp2 / "st", self.tmp2 / "runs", lambda rows: FakeBackend(script={1: "platform_fault"}),
                      runner_kw={"log": lambda *a: None, "refused_wait_s": 0})
        self.assertEqual(d2.run(), S.EXIT_VOID)                       # started, then failed: a try, as before
        st = json.loads((self.tmp2 / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("no_result", 1))

    def test_a_seat_that_never_opens_its_session_still_costs_a_try(self):
        """The PR review's F2: only faults of the platform scoped to the whole match make a not-started Run a stop
        without a try. platform:no_session (a seat whose harness or login never comes up) and a no-show are the
        entrant's and count, as before."""
        drv = self.drive(series_file(self.view(TT).key, matches=1))
        rd = self.tmp / "runs" / "F" / "run-1"
        rd.mkdir(parents=True)
        run = {"fixture": {"id": "F"}, "attempt": 1, "outcome": {"valid": False}, "timeline": {"created": "x"}}

        def verdict(*faults):
            (rd / "verdict.json").write_text(json.dumps({"valid": False, "faults": list(faults)}))
        for faults, want in (
                ([{"class": "platform", "code": "aborted_environment_start", "scope": "match"}], True),
                ([{"class": "platform", "code": "aborted_backend"}], True),
                ([{"class": "platform", "code": "no_session", "scope": "seat", "seat": "A"}], False),
                ([{"class": "platform", "code": "aborted_environment_start", "scope": "match"},
                  {"class": "platform", "code": "no_session", "scope": "seat", "seat": "B"}], False),
                ([{"class": "agent", "code": "no_show", "scope": "side", "seat": "A"}], False),
                ([], False)):
            verdict(*faults)
            self.assertEqual(drv.never_started(run), want, faults)
        verdict({"class": "platform", "code": "aborted_backend", "scope": "match"})
        self.assertFalse(drv.never_started(dict(run, timeline={"match_start": "x"})))

    def test_repeated_stops_before_the_start_say_the_outage_goes_on(self):
        """Every stop before the start is its own exit 6 (never a silent loop); from the third in a row for one match
        the line says the infrastructure is still failing; a counted try resets the count."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)
        lines = []
        for i in range(1, 4):
            d = self.drive(s, scripts=[{1: "provision_error"}])
            d._log = lines.append
            self.assertEqual(d.run(), S.EXIT_ERROR)
            st = json.loads((self.tmp / "st" / "state.json").read_text())
            self.assertEqual((st["matches"]["1"]["tries"], st["matches"]["1"]["not_started_stops"]), (0, i))
        self.assertFalse(any("still failing" in x for x in lines[:-2]), lines)
        self.assertIn("stopped 3 times in a row before its start", lines[-2] + lines[-1])
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertNotIn("not_started_stops", st["matches"]["1"])

    def test_retry_clears_k_and_the_later_matches_when_none_is_valid(self):
        """The review's S1 recovery: matches 3-5 used their tries (no_result); `retry --match 3` clears 3, 4 and 5
        together and the series is played on from match 3; with a valid match 4 the same retry is refused."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=5, max_tries=1, seeds={"dev": [1, 2, 3, 1, 2]})
        bad = {1: "platform_fault"}
        self.assertEqual(self.drive(s, scripts=[{1: "valid"}, {1: "valid"}, bad, bad, bad]).run(), S.EXIT_VOID)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual([st["matches"][k]["status"] for k in "12345"],
                         ["valid", "valid", "no_result", "no_result", "no_result"])
        sp = self.tmp / "st" / "state.json"                           # a stop counter left on a match: cleared too
        st["matches"]["4"]["not_started_stops"] = 2
        sp.write_text(json.dumps(st))
        line = S.retry(self.tmp / "st", 3, "the cluster's image store was down")
        self.assertNotIn("not_started_stops", json.loads(sp.read_text())["matches"]["4"])
        self.assertIn("later matches ['4', '5'] cleared with it", line)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual([(st["matches"][k].get("status"), st["matches"][k]["tries"]) for k in "345"], [(None, 0)] * 3)
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual([st["matches"][k]["status"] for k in "12345"], ["valid"] * 5)
        with self.assertRaisesRegex(S.SeriesError, "never played again"):
            S.retry(self.tmp / "st", 3)
        sp = self.tmp / "st" / "state.json"                           # 3 no_result under a valid 4: refused
        st["matches"]["3"].update(status="no_result")
        sp.write_text(json.dumps(st))
        with self.assertRaisesRegex(S.SeriesError, r"later matches \['4', '5'\] hold a valid verdict"):
            S.retry(self.tmp / "st", 3)

    def test_a_run_left_running_as_a_job_is_never_played_beside(self):
        """The review's S2: the driver died (SIGHUP, OOM, reboot) while its Run was running as Slurm job 4242. The same
        command refuses with one line naming the job and what to do; with --abandon-running (after scancel) the match
        is played again, that Run counting as no result."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)

        def left_running(rd):
            r = json.loads((rd / "run.json").read_text())
            r.update(state="running", verdict=None, outcome={"valid": False, "rerun": "none", "next_run": None})
            (rd / "run.json").write_text(json.dumps(r))
            (rd / "verdict.json").unlink()
            with open(rd / "platform" / "events.jsonl", "a") as f:
                f.write(json.dumps({"ev": "job_submitted", "job": "4242", "scheduler": "slurm"}) + "\n")
        with self._die_after(left_running):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        with self.assertRaises(S.SeriesError) as e:
            self.drive(s).run()
        self.assertIn("job 4242", str(e.exception))
        self.assertIn("scancel 4242", str(e.exception))
        self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())
        def driver(state, **kw):
            return S.Series(s, self.tmp / "st", self.tmp / "runs", lambda rows: FakeBackend(),
                            runner_kw={"log": lambda *a: None, "refused_wait_s": 0}, abandon_running=True,
                            job_state=(lambda jid, sched: state) if state else None, **kw)
        for state, word in (("RUNNING", "still RUNNING"), ("PENDING", "still PENDING"),
                            ("UNKNOWN", "cannot tell"), (None, "cannot tell")):      # (the review's F3)
            with self.assertRaises(S.SeriesError) as e:
                driver(state).run()
            self.assertIn(word, str(e.exception))
            self.assertIn("the job must be gone", str(e.exception))
        self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())
        boom = S.Series(s, self.tmp / "st", self.tmp / "runs", lambda rows: FakeBackend(), abandon_running=True,
                        runner_kw={"log": lambda *a: None}, job_state=lambda jid, sched: 1 / 0)
        with self.assertRaisesRegex(S.SeriesError, "cannot tell"):                    # an unreachable side
            boom.run()
        self.assertEqual(driver("UNKNOWN", abandon_unverified=True).run(), 0)           # the operator checked it
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))

    def test_abandon_running_plays_on_once_the_scheduler_says_the_job_is_gone(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)

        def left_running(rd):
            r = json.loads((rd / "run.json").read_text())
            r.update(state="running", verdict=None, outcome={"valid": False, "rerun": "none", "next_run": None})
            (rd / "run.json").write_text(json.dumps(r))
            (rd / "verdict.json").unlink()
            with open(rd / "platform" / "events.jsonl", "a") as f:
                f.write(json.dumps({"ev": "job_submitted", "job": "77", "scheduler": "slurm"}) + "\n")
        with self._die_after(left_running):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        asked = []
        d = S.Series(s, self.tmp / "st", self.tmp / "runs", lambda rows: FakeBackend(), abandon_running=True,
                     runner_kw={"log": lambda *a: None, "refused_wait_s": 0},
                     job_state=lambda jid, sched: asked.append((jid, sched)) or "DONE")
        self.assertEqual(d.run(), 0)
        self.assertEqual(asked, [("77", "slurm")])
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            S.main(["run", "--help"])
        self.assertIn("--abandon-running", out.getvalue())

    def test_sighup_stops_the_runner_like_sigterm(self):
        """A dropped ssh session (SIGHUP) stops the runner through the same clean path as SIGTERM (the job is
        cancelled and the Run sealed), instead of killing the driver and leaving the job running."""
        import signal  # noqa: PLC0415
        from framework.run import runner, stop  # noqa: PLC0415
        old = {sg: signal.getsignal(sg) for sg in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
        try:
            runner.stop_on_signals()
            self.assertIs(signal.getsignal(signal.SIGHUP), signal.getsignal(signal.SIGTERM))
            with mock.patch.object(runner, "detach_terminal") as detach:   # (this test process keeps its terminal)
                with self.assertRaises(KeyboardInterrupt):
                    signal.raise_signal(signal.SIGHUP)
            detach.assert_called_once()
            self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)   # one stop: further hang-ups ignored
        finally:
            for sg, h in old.items():
                signal.signal(sg, h)
            stop.STOP.clear()

    def test_a_real_hangup_seals_the_run_and_exits_130(self):
        """The PR review's F1: the driver runs on a terminal (a pty, as an ssh session gives it) that goes away while
        match 1 is being played. SIGHUP stops it through the clean path although every later write to the terminal
        fails (EIO): the Run is sealed and judged void, the backend released, the state says interrupted with the
        try not counted, and the driver exits 130."""
        import fcntl  # noqa: PLC0415
        import os  # noqa: PLC0415
        import pty  # noqa: PLC0415
        import subprocess  # noqa: PLC0415
        import termios  # noqa: PLC0415
        from framework.run import tasks  # noqa: PLC0415
        tv = tasks.view(TT.replace("-engineer-standard", "-engineer-persistent-standard")
                        if isinstance(TT, str) else TT)      # a real persistent Task: the driver is its own process
        s = series_file(tv.key, matches=1, max_tries=1)
        script = self._driver_script()
        master, slave = pty.openpty()

        def controlling_tty():
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)
        p = subprocess.Popen([sys.executable, str(script), json.dumps(s), str(self.tmp / "st"), str(self.tmp / "runs")],
                             stdin=slave, stdout=slave, stderr=slave, preexec_fn=controlling_tty, close_fds=True)
        self._hangup_body(p, master, slave)

    def _driver_script(self):
        script = self.tmp / "driver.py"
        script.write_text(f"""import json, sys
from pathlib import Path
sys.path[:0] = [{str(REPO)!r}, {str(REPO / 'tools' / 'continual')!r}]
from framework.run import runner
from framework.backends.fake import FakeBackend
import series as S
runner.stop_on_signals()
s = json.loads(sys.argv[1])
rc = S.Series(s, Path(sys.argv[2]), Path(sys.argv[3]), lambda rows: FakeBackend(live={{1: [{{}}] * 100000}}),
              log=lambda line: print(line, flush=True), runner_kw={{"refused_wait_s": 0}}).run()
print(f"exit {{rc}}", flush=True)
sys.exit(rc)
""")
        return script

    def _wait_running(self, p, out):
        import time  # noqa: PLC0415
        t0 = time.time()
        while time.time() - t0 < 120:
            if any((json.loads(x.read_text() or "{}").get("state") == "running")
                   for x in (self.tmp / "runs").glob("*/run-*/run.json") if x.stat().st_size):
                return
            time.sleep(0.1)
        p.kill()
        self.fail("the match never started: " + out()[-800:])

    def test_under_nohup_a_hangup_changes_nothing(self):
        """The second review's N1: under nohup (SIGHUP inherited as ignored, output to a file) a hang-up mid-match
        changes nothing: the driver plays the match to its end, its output still in its file, exit 0."""
        import os  # noqa: PLC0415
        import signal  # noqa: PLC0415
        import subprocess  # noqa: PLC0415
        from framework.run import tasks  # noqa: PLC0415
        tv = tasks.view(TT.replace("-engineer-standard", "-engineer-persistent-standard"))
        s = series_file(tv.key, matches=1, max_tries=1)
        log = self.tmp / "nohup.out"
        with open(log, "w") as f:
            p = subprocess.Popen([sys.executable, str(self._driver_script()), json.dumps(s), str(self.tmp / "st"),
                                  str(self.tmp / "runs")], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                 preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
        self._wait_running(p, lambda: log.read_text())
        os.kill(p.pid, signal.SIGHUP)                        # the ssh session drops; nohup made it ignored
        rc = p.wait(timeout=120)
        self.assertEqual(rc, 0, log.read_text()[-800:])
        self.assertIn("exit 0", log.read_text())
        run = json.loads(next((self.tmp / "runs").glob("*/run-*/run.json")).read_text())
        self.assertEqual((run["state"], run["outcome"]["valid"]), ("judged", True))
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual(st["matches"]["1"]["status"], "valid")

    def _hangup_body(self, p, master, slave):
        import os  # noqa: PLC0415
        import threading  # noqa: PLC0415
        os.close(slave)
        out, quit_ = [], threading.Event()

        def drain():                      # never blocked in read(): a read in flight keeps the master open (no hang-up)
            import select  # noqa: PLC0415
            while not quit_.is_set():
                if select.select([master], [], [], 0.05)[0]:
                    try:
                        b = os.read(master, 4096)
                    except OSError:
                        return
                    if not b:
                        return
                    out.append(b)
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        self._wait_running(p, lambda: b"".join(out).decode(errors="replace"))
        quit_.set()
        reader.join()
        os.close(master)                                     # the ssh session drops: SIGHUP, the terminal gone
        rc = p.wait(timeout=120)
        self.assertEqual(rc, 130, b"".join(out).decode(errors="replace")[-800:])
        run = json.loads(next((self.tmp / "runs").glob("*/run-*/run.json")).read_text())
        self.assertEqual((run["state"], run["outcome"]["valid"]), ("judged", False))
        self.assertIn("released", run["timeline"])
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["status"], st["matches"]["1"]["tries"]), ("interrupted", 0))

    def test_a_lost_state_json_never_replays_the_series(self):
        """The robustness tester's R2 (cr/lost): a finished 2-match series loses its state.json. The same command is
        refused (exit 2, one sentence) instead of playing every match again into the same runs directory; with the
        records gone too (a fresh state directory on the same runs directory), the driver still refuses to play
        match 1 beside its valid Run. Nothing is played: two valid verdicts in all."""
        import contextlib  # noqa: PLC0415
        tv = self.view(TT)
        s = series_file(tv.key, matches=2)
        self.assertEqual(self.drive(s).run(), 0)
        (self.tmp / "st" / "state.json").unlink()
        with self.assertRaises(S.SeriesError) as e:
            self.drive(s).run()
        self.assertIn("state.json is missing, but this directory holds a series' records", str(e.exception))
        self.assertIn("use a new --state directory", str(e.exception))
        with self.assertRaises(S.SeriesError) as e:                    # second guard: a new state, the same Runs
            self.drive(s, state="st2").run()
        self.assertIn("already holds a valid Run of match 1", str(e.exception))
        self.assertEqual(len(self._valid_verdicts()), 2)
        self.assertEqual(self.drive(s, state="st3").runs_dir, self.tmp / "runs")
        d = S.Series(s, self.tmp / "st4", self.tmp / "runs-new", lambda rows: FakeBackend(),
                     runner_kw={"log": lambda *a: None, "refused_wait_s": 0})
        self.assertEqual(d.run(), 0)                                   # a new runs directory: a replayed series
        f = self.tmp / "s.json"
        f.write_text(json.dumps(s))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = S.main(["run", str(f), "--state", str(self.tmp / "st"), "--runs-dir", str(self.tmp / "runs")])
        self.assertEqual(rc, 2)
        self.assertEqual(len(err.getvalue().strip().splitlines()), 1)

    def test_an_older_restored_state_never_replays_a_valid_match(self):
        """The PR review's F1: state.json is restored from a copy taken after match 1's void first try, but a later try
        of match 1 was valid. The driver refuses before any new Fixture of match 1 (the guard runs before every new
        Fixture, not only a match's first): still exactly one valid verdict for match 1. An unreadable fixture.json
        in the runs directory is counted in the line."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=2, max_tries=2)
        sp = self.tmp / "st" / "state.json"
        copies = []
        real_save = S.Series.save

        def save_and_copy(self_, st):
            real_save(self_, st)
            m1 = (st.get("matches") or {}).get("1") or {}
            if m1.get("status") == "void" and not copies:          # the copy an operator kept: after the void try
                copies.append(sp.read_text())
        with mock.patch.object(S.Series, "save", save_and_copy):
            self.assertEqual(self.drive(s, scripts=[{1: "platform_fault"}, {1: "valid"}, {1: "valid"}]).run(), 0)
        self.assertTrue(copies)
        fixtures_before = sorted((self.tmp / "st" / "fixtures").iterdir())
        sp.write_text(copies[0])                                    # the older state.json restored
        (self.tmp / "runs" / "BROKEN").mkdir()
        (self.tmp / "runs" / "BROKEN" / "fixture.json").write_text("{trunc")
        with self.assertRaises(S.SeriesError) as e:
            self.drive(s).run()
        self.assertIn("already holds a valid Run of match 1", str(e.exception))
        self.assertIn("1 fixture.json file(s) there could not be read", str(e.exception))
        self.assertEqual(sorted((self.tmp / "st" / "fixtures").iterdir()), fixtures_before)   # no new Fixture
        self.assertEqual(len(self._valid_verdicts()), 2)            # match 1 once, match 2 once

    def test_a_state_json_of_the_wrong_shape_or_an_unwritable_state_is_one_sentence(self):
        """MINOR 4: status, retry and run refuse a state.json that is valid JSON of the wrong shape with one sentence
        and exit 2 (no traceback); so does run on a state directory it cannot write."""
        import contextlib  # noqa: PLC0415
        import os  # noqa: PLC0415
        tv = self.view(TT)
        s = series_file(tv.key, matches=1)
        f = self.tmp / "s.json"
        f.write_text(json.dumps(s))
        st = self.tmp / "st"
        st.mkdir()
        for body in ("[]", '{"series": "T1", "matches": []}', '{"series": "T1", "matches": {"1": 3}}',
                     '{"series": "T1", "matches": {"1": {"tries": "two"}}}'):
            (st / "state.json").write_text(body)
            for argv in (["status", "--state", str(st)], ["retry", "--state", str(st), "--match", "1"],
                         ["run", str(f), "--state", str(st), "--runs-dir", str(self.tmp / "runs")]):
                with self.subTest(body=body, cmd=argv[0]):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                        rc = S.main(argv)
                    self.assertEqual(rc, 2, err.getvalue())
                    self.assertIn("state.json:", err.getvalue())
                    self.assertEqual(len(err.getvalue().strip().splitlines()), 1, err.getvalue())
        ro = self.tmp / "ro"
        ro.mkdir()
        os.chmod(ro, 0o555)
        self.addCleanup(os.chmod, ro, 0o755)
        if os.access(ro, os.W_OK):
            self.skipTest("running as root: no read-only directory to make")
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = S.main(["run", str(f), "--state", str(ro / "st"), "--runs-dir", str(self.tmp / "runs")])
        self.assertEqual(rc, 2, err.getvalue())
        self.assertIn("cannot be written", err.getvalue())

    def test_a_started_state_without_its_runs_directory_is_refused(self):
        """A state written without "runs_dir" (an earlier layout) that has started is never resumed against whatever
        directory this start names: refused with one line; a fresh state records its directory."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=2)
        self.assertEqual(self.drive(s, scripts=[{1: "platform_fault"}, {1: "platform_fault"}]).run(), 0)
        sp = self.tmp / "st" / "state.json"
        st = json.loads(sp.read_text())
        self.assertEqual(st["runs_dir"], str((self.tmp / "runs").resolve()))
        st.pop("runs_dir")
        sp.write_text(json.dumps(st))
        other = S.Series(s, self.tmp / "st", self.tmp / "other-runs", lambda rows: FakeBackend(),
                         runner_kw={"log": lambda *a: None, "refused_wait_s": 0})
        with self.assertRaisesRegex(S.SeriesError, "does not record its Runs directory"):
            other.run()
        self.assertFalse((self.tmp / "other-runs").exists() and any((self.tmp / "other-runs").glob("*/run-*")))

    def test_an_interrupt_right_after_a_valid_verdict_never_replays(self):
        """SIGINT lands after the Run was judged valid (the post-match step, or a pause after it): exit 130, and the
        valid Run is the match's result; the next start does not play it again."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)
        from framework.run import runner  # noqa: PLC0415
        real = runner.Runner.run

        def judged_then_stopped(self_, fixture, *a, **k):
            real(self_, fixture, *a, **k)
            raise KeyboardInterrupt("operator stop")
        with mock.patch.object(runner.Runner, "run", judged_then_stopped):
            self.assertEqual(self.drive(s).run(), S.EXIT_INTERRUPTED)
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))
        self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())
        self.assertEqual(len(self._valid_verdicts()), 1)

    def test_refused_then_interrupted_then_resumed_is_played(self):
        """The Fable review's M1: the Runner refuses the Run (host load) and waits to try again; the operator presses
        Ctrl-C during that wait (a plain KeyboardInterrupt from the pause); the same command is started again. The
        never-played Fixture is no try, the state said "interrupted", and the match is played (max_tries 1)."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)
        from framework.run import runner  # noqa: PLC0415

        def refuse_then_stop(self_, fixture, *a, **k):
            rd = Path(self_.runs_dir) / fixture["fixture_id"] / "run-1"
            rd.mkdir(parents=True)
            (rd / "run.json").write_text(json.dumps({"run_id": fixture["fixture_id"] + "/run-1", "state": "refused",
                                                     "outcome": {"valid": False, "rerun": "none", "next_run": None}}))
            raise KeyboardInterrupt("operator stop")                  # stop.pause during refused_wait_s
        with mock.patch.object(runner.Runner, "run", refuse_then_stop):
            self.assertEqual(self.drive(s).run(), S.EXIT_INTERRUPTED)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["status"], st["matches"]["1"]["tries"]), ("interrupted", 0))
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))

    def test_status_says_when_no_driver_holds_a_running_state(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1)
        from framework.run import runner  # noqa: PLC0415

        def die(self_, fixture, *a, **k):
            raise SystemExit("killed")
        with mock.patch.object(runner.Runner, "run", die):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        import contextlib, io  # noqa: E401, PLC0415
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(S.main(["status", "--state", str(self.tmp / "st")]), 0)
        self.assertIn("no driver holds the state directory", out.getvalue())
        d = self.drive(s)
        d.lock()
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                S.main(["status", "--state", str(self.tmp / "st")])
            self.assertIn(": running", out.getvalue())
        finally:
            d.unlock()

    def test_a_refused_run_is_no_try(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)
        from framework.run import runner  # noqa: PLC0415
        with mock.patch.object(runner.Runner, "run", lambda self_, fx, *a, **k: [{"state": "refused", "run_id": "r",
                                                                                  "outcome": {"valid": False}}]):
            self.assertEqual(self.drive(s).run(), S.EXIT_ERROR)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["status"], st["matches"]["1"]["tries"]), ("error", 0))
        self.assertEqual(self.drive(s).run(), 0)

    def test_resume_checks_the_competition_records_content_and_the_runs_directory(self):
        tv = self.view(TT)
        rec = self.tmp / "comp.json"
        rec.write_text(json.dumps({"schema": "eo-competition/1", "official": False, "competition_id": "c",
                                   "title": "one"}))
        s = dict(series_file(tv.key, matches=1, competition_record=str(rec)), _dir=str(self.tmp))
        self.assertEqual(self.drive(s).run(), 0)
        rec.write_text(json.dumps({"schema": "eo-competition/1", "official": False, "competition_id": "c",
                                   "title": "another brief"}))
        with self.assertRaisesRegex(S.SeriesError, "competition record's content"):
            self.drive(s).run()
        rec.write_text(json.dumps({"schema": "eo-competition/1", "official": False, "competition_id": "c",
                                   "title": "one"}))
        other = S.Series(s, self.tmp / "st", self.tmp / "runs2", lambda rows: FakeBackend(),
                         runner_kw={"log": lambda *a: None, "refused_wait_s": 0})
        with self.assertRaisesRegex(S.SeriesError, "--runs-dir"):
            other.run()

    def test_a_populated_state_without_inputs_is_refused(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1)
        (self.tmp / "st").mkdir()
        (self.tmp / "st" / "state.json").write_text(json.dumps({"schema": "eo-series-state/1", "series": "T1",
                                                                "matches": {"1": {"tries": 1, "status": "void"}}}))
        with self.assertRaisesRegex(S.SeriesError, "no recorded inputs"):
            self.drive(s).run()

    def test_retry_refuses_a_pending_fixture(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1)
        with self._die_after(lambda rd: None):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        with self.assertRaisesRegex(S.SeriesError, "not recorded yet"):
            S.retry(self.tmp / "st", 1)

    def test_crash_while_hashing_keeps_the_valid_result(self):
        """The manifest fails after a valid Run: the state already says valid; the next start writes the manifest and
        plays nothing again."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=1)
        with mock.patch.object(S, "manifest", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.drive(s).run()
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual(st["matches"]["1"]["status"], "valid")
        self.assertEqual(self.drive(s).run(), 0)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual(st["matches"]["1"]["tries"], 1)
        self.assertTrue(st["matches"]["1"]["manifest_files"] > 0)
        self.assertFalse((self.tmp / "st" / "fixtures" / "T1-m1-t2.json").exists())

    def test_a_started_try_without_a_sealed_run_does_not_count(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)
        from framework.run import runner  # noqa: PLC0415

        def die(self_, fixture, *a, **k):
            raise SystemExit("killed before the Run started")
        with mock.patch.object(runner.Runner, "run", die):
            with self.assertRaises(SystemExit):
                self.drive(s).run()
        self.assertEqual(self.drive(s).run(), 0)          # max_tries 1, yet the match is played
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("valid", 1))
        self.assertTrue(st["matches"]["1"]["history"][0]["unfinished"])

    def test_errors_that_are_no_match_result_never_count(self):
        """A RunnerError (a missing image), a backend that cannot be made (a wrong site file) and any other exception
        (docker missing) stop the driver with exit 6 and a one-line cause; no try counts, and the same command goes
        on once the cause is fixed."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=1, max_tries=1)
        from framework.run import runner  # noqa: PLC0415

        def runner_error(self_, fixture, *a, **k):
            raise runner.RunnerError("image missing: pull it first")

        def no_docker(self_, fixture, *a, **k):
            raise OSError("docker: command not found")
        for patch in (runner_error, no_docker):
            with mock.patch.object(runner.Runner, "run", patch):
                self.assertEqual(self.drive(s).run(), S.EXIT_ERROR)
        bad = S.Series(s, self.tmp / "st", self.tmp / "runs", lambda rows: (_ for _ in ()).throw(ValueError("no site")),
                       runner_kw={"log": lambda *a: None, "refused_wait_s": 0})
        self.assertEqual(bad.run(), S.EXIT_ERROR)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["status"], st["matches"]["1"]["tries"]), ("error", 0))
        self.assertIn("no site", st["error"])
        self.assertEqual(self.drive(s).run(), 0)                      # max_tries 1, yet the match is played
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["status"], st["matches"]["1"]["status"], st["matches"]["1"]["tries"]), ("done", "valid", 1))
        self.assertNotIn("error", st)

    def test_retry_clears_a_match(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1)
        self.assertEqual(self.drive(s, scripts=[{1: "platform_fault"}, {1: "platform_fault"}]).run(), 4)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual(st["matches"]["1"]["status"], "no_result")
        line = S.retry(self.tmp / "st", 1, "the site's image store was broken")
        self.assertIn("cleared", line)
        st = json.loads((self.tmp / "st" / "state.json").read_text())
        self.assertEqual((st["status"], st["matches"]["1"]["tries"]), ("reset", 0))
        self.assertEqual(st["matches"]["1"]["history"][-1]["was"], {"status": "no_result", "tries": 2})
        self.assertEqual(self.drive(s).run(), 0)
        with self.assertRaisesRegex(S.SeriesError, "never played again"):
            S.retry(self.tmp / "st", 1)
        with self.assertRaisesRegex(S.SeriesError, "not started"):
            S.retry(self.tmp / "st", 5)

    def test_retry_refuses_a_match_whose_successors_ran(self):
        """Match 1 ended no_result, match 2 was then played on the lines without it: clearing match 1 would replay it
        under a successor that already carried the old line. Refused, nothing changed; the last match may be retried."""
        tv = self.view(TT)
        s = series_file(tv.key, matches=2)
        self.assertEqual(self.drive(s, scripts=[{1: "platform_fault"}, {1: "platform_fault"}]).run(), 0)
        before = (self.tmp / "st" / "state.json").read_text()
        st = json.loads(before)
        self.assertEqual([st["matches"][k]["status"] for k in "12"], ["no_result", "valid"])
        with self.assertRaisesRegex(S.SeriesError, r"later matches \['2'\] hold a valid verdict"):
            S.retry(self.tmp / "st", 1)
        self.assertEqual((self.tmp / "st" / "state.json").read_text(), before)

    def test_resume_with_other_inputs_refused(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1)
        self.assertEqual(self.drive(s).run(), 0)
        with self.assertRaisesRegex(S.SeriesError, "the series file"):
            self.drive(dict(s, draws=True)).run()
        with self.assertRaisesRegex(S.SeriesError, "the entries"):
            self.drive(dict(s, entrants=[{"name": "x", "entry": "nop"}, {"name": "y", "entry": "nop"}])).run()
        with self.assertRaisesRegex(S.SeriesError, "belongs to series"):
            self.drive(dict(s, id="T2")).run()
        self.assertEqual(self.drive(dict(s, title="renamed", notes="free text")).run(), 0)   # free text only
        sp = self.tmp / "st" / "state.json"
        st = json.loads(sp.read_text())
        st["inputs"]["task"]["release"] = "sha256:" + "0" * 64
        sp.write_text(json.dumps(st))
        with self.assertRaisesRegex(S.SeriesError, "the Task release"):
            self.drive(s).run()

    def test_one_driver_per_state_directory(self):
        tv = self.view(TT)
        s = series_file(tv.key, matches=1)
        first = self.drive(s)
        first.lock()
        try:
            with self.assertRaisesRegex(S.SeriesError, "another driver"):
                self.drive(s).run()
        finally:
            first.unlock()
        self.assertEqual(self.drive(s).run(), 0)

    def test_stop_file(self):
        tv = self.view(TT)
        (self.tmp / "st").mkdir()
        (self.tmp / "st" / "STOP").write_text("")
        lines = []
        d = S.Series(series_file(tv.key), self.tmp / "st", self.tmp / "runs", lambda rows: FakeBackend(),
                     log=lines.append, runner_kw={"log": lambda *a: None, "refused_wait_s": 0})
        self.assertEqual(d.run(), S.EXIT_STOP_FILE)
        self.assertEqual(json.loads((self.tmp / "st" / "state.json").read_text())["status"], "stopped_by_operator")
        self.assertTrue(any("rm " in x and "STOP" in x for x in lines))
        (self.tmp / "st" / "STOP").unlink()
        self.assertEqual(self.drive(series_file(tv.key)).run(), 0)

    def test_dev_seed_series_is_never_official(self):
        tv = self.view(TT)
        from framework.run import entries  # noqa: PLC0415
        ents = {"x": entries.resolve("oracle"), "y": entries.resolve("nop")}
        rec = self.tmp / "rec.json"
        rec.write_text(json.dumps({"schema": "eo-competition/1", "official": True, "competition_id": "c"}))
        s = dict(series_file(tv.key, competition_record=str(rec)), _dir=str(self.tmp))
        self.assertIs(S.competition_for(s, tv, ents)["official"], False)
        s["seeds"] = {"hidden": ["hidden-pool/duel/1", "hidden-pool/duel/2", "hidden-pool/duel/3"], "competition": "c"}
        self.assertIs(S.competition_for(s, tv, ents)["official"], True)

    def test_series_feed_switch(self):
        tv = self.view(TT)
        for feed, want in (("on", True), ("off", False)):
            s = series_file(tv.key, matches=2, series_feed=feed, id=f"T1-{feed}")   # two series: two ids
            self.assertEqual(self.drive(s, state=f"st-{feed}").run(), 0)
            st = json.loads((self.tmp / f"st-{feed}" / "state.json").read_text())
            self.assertEqual((Path(st["matches"]["2"]["run_dir"]) / "series").is_dir(), want, feed)
            self.assertFalse((Path(st["matches"]["1"]["run_dir"]) / "series").is_dir())


class Cli(unittest.TestCase):
    def call(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = S.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_status_without_a_state(self):
        import tempfile  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            code, _, err = self.call("status", "--state", d)
        self.assertEqual(code, 2)
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertIn("no series state", err)
        self.assertIn("eo series run", err)

    def test_check_errors_are_one_line(self):
        import tempfile  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s.json"
            f.write_text("[1, 2]")
            code, _, err = self.call("check", str(f))
            self.assertEqual((code, len(err.strip().splitlines())), (2, 1))
            f.write_text(json.dumps(series_file("k", draws="false")))
            code, _, err = self.call("check", str(f))
            self.assertEqual(code, 2)
            self.assertIn("draws", err)

    def test_a_copied_series_file_names_where_its_record_was_looked_for(self):
        """R4: an example series copied elsewhere without its competition record: `check` says in one sentence where
        it looked (exit 2); `run` gives the same sentence (exit 2), no traceback."""
        import shutil  # noqa: PLC0415
        tmp = Path(tempfile.mkdtemp(prefix="eo-series-copy-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        f = tmp / "trial_series.json"
        shutil.copy(REPO / "tools" / "continual" / "examples" / "trial_series.json", f)
        outs = []
        for argv in (["check", str(f)], ["run", str(f), "--state", str(tmp / "st"), "--runs-dir", str(tmp / "runs")]):
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                self.assertEqual(S.main(argv), 2, argv)
            self.assertIn(f"no file at {(tmp / 'practice_competition_duel.json').resolve()}", err.getvalue())
            self.assertIn("relative to the series file's directory", err.getvalue())
            self.assertEqual(len(err.getvalue().strip().splitlines()), 1)
            outs.append(err.getvalue())
        self.assertFalse((tmp / "runs").exists() and any((tmp / "runs").glob("*/run-*")))
        shutil.copy(REPO / "tools" / "continual" / "examples" / "practice_competition_duel.json", tmp)
        self.assertIsNone(S.competition_problem(S.load(f)))       # copied together: found

    def test_check_resolves_the_task_and_entries(self):
        ex = REPO / "tools" / "continual" / "examples" / "duel_series.json"
        self.assertEqual(S.check_resolved(S.load(ex)), [])
        s = S.load(ex)
        self.assertTrue(any("not found" in p for p in S.check_resolved(dict(s, task="no-such-task-xyz"))))
        self.assertTrue(any("not a persistent Task" in p
                            for p in S.check_resolved(dict(s, task="soccer_ssl-duel-engineer-standard"))))
        self.assertTrue(any("seat(s)" in p for p in S.check_resolved(dict(s, entrants=s["entrants"][:1]))))
        self.assertTrue(any("entry 'no-such-entry'" in p for p in S.check_resolved(
            dict(s, entrants=[{"name": "a", "entry": "no-such-entry"}, s["entrants"][1]]))))
        self.assertTrue(any("public dev seeds" in p for p in S.check_resolved(dict(s, seeds={"dev": [1, 2, 99]}))))

    def test_retry_cli_one_line(self):
        import tempfile  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            code, _, err = self.call("retry", "--state", d, "--match", "1")
        self.assertEqual((code, len(err.strip().splitlines())), (2, 1))

    def test_plan_before_the_champion_task_exists(self):
        s = S.load(REPO / "tools" / "continual" / "examples" / "champion_series.json")
        from framework.run import tasks  # noqa: PLC0415
        with mock.patch.object(tasks, "resolve", side_effect=FileNotFoundError("no task")):
            code, _, err = self.call("plan", str(REPO / "tools" / "continual" / "examples" / "champion_series.json"))
        self.assertEqual(code, 2)
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertIn("champion_task.py", err)
        self.assertTrue(s["task"].endswith("__opponent-sumatra"))


class ChampionMaker(unittest.TestCase):
    """tools/continual/champion_task.py: its hooks are undone after writing, never stacked, and a release other than
    the as-run one is an error unless asked for."""

    @classmethod
    def setUpClass(cls):
        try:
            import champion_task  # noqa: PLC0415
        except ImportError as e:                 # numpy (as tools/generate.py)
            raise unittest.SkipTest(f"champion_task: {e}")
        cls.C = champion_task

    def test_hooks_restored(self):
        G = self.C.G
        before = (G.task_images.resolve, G.task_v1, G.task_instruction.render, G.task_rules.rules_md,
                  G.practice_readme, G.sportlib.assemble_sim)
        with self.C.hooked():
            self.assertIsNot(G.task_v1, before[1])
            with self.assertRaises(RuntimeError):
                with self.C.hooked():
                    pass
        self.assertEqual((G.task_images.resolve, G.task_v1, G.task_instruction.render, G.task_rules.rules_md,
                          G.practice_readme, G.sportlib.assemble_sim), before)

    def test_as_run_verdict(self):
        self.assertEqual(self.C.verdict(self.C.AS_RUN_RELEASE, allow_other=False), 0)
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.C.verdict("sha256:" + "0" * 64, allow_other=False), 1)
            self.assertEqual(self.C.verdict("sha256:" + "0" * 64, allow_other=True), 0)
        self.assertIn("--allow-other-release", err.getvalue())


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
        self.assertEqual({c["of"] for c in f["carry_in"].values()}, {s["matches"]})
        self.assertNotIn("draws", f)

    def test_examples_are_honest_practice(self):
        """The runnable examples are unofficial practice: unique dev seeds, records with official false and the right
        Task; the as-run records are kept apart."""
        ex = REPO / "tools" / "continual" / "examples"
        for name in ("duel_series.json", "champion_series.json", "trial_series.json"):
            s = S.load(ex / name)
            self.assertEqual(S.warnings(s), [], name)
            rec = json.loads((ex / s["competition_record"]).read_text())
            self.assertIs(rec["official"], False, name)
            ref = rec["tasks"][0]["ref"]
            if (REPO / "tasks" / s["task"] / "release.json").is_file():          # a committed Task: its own key
                self.assertEqual(ref, {"key": json.loads((REPO / "tasks" / s["task"] / "taskspec.json").read_text())
                                       ["task_key"], "release": json.loads((REPO / "tasks" / s["task"] / "release.json")
                                                                           .read_text())["release"]}, name)
            else:                                                                 # the champion Task (a variant)
                self.assertEqual(ref["release"], "sha256:3d4e7aac87a15b39484b6d795a49872453df4f5d723c6c5ce3ab68c462791a1d")
        for name in ("competition_continual_v1.0.1.json", "competition_champion_v1.0.1.json"):
            self.assertTrue((REPO / "tools" / "continual" / "as_run" / name).is_file())

    def test_trial(self):
        s, f = self.first_fixture("trial_series.json")
        self.assertEqual({r["entry"].split("@")[0] for r in f["seats"].values()}, {"oracle"})

    def test_champion(self):
        s, f = self.first_fixture("champion_series.json")
        self.assertEqual(f["overrides"], {"RCB_LEVEL": "4", "RCB_PLATFORM_CPUS": "last:8", "RO_PLATFORM_UNDERSIZE": "allow"})
        self.assertTrue(f["draws"])
        self.assertEqual(f["carry_in"]["A"]["line"], "L-astra62")


if __name__ == "__main__":
    unittest.main()
