#!/usr/bin/env python3
"""The layered competition taxonomy (framework/competition/taxonomy.py): context, continuity, format,
structure, ranking over the versioned ids.

Every competition definition of the repository (the spec's examples, the dry run's demo competitions, the
heats_final demo) and of the release tooling (tests/data/evalops_defs.json: the t1104 rehearsal and R1
definitions) is read twice: as written (old-style ids) and rewritten new-style (taxonomy.new_style: a
taxonomy block in place of schedule.strategy, aggregate.rule and continuity.mode). Both must give the same check
report, and, where the Tasks are in the catalog, plan and seal byte-identical fixtures, write the same ledger events
and rank bit-identically when the same simulated results come in (one fixture voided to no result each time).
python3 framework/competition/tests/test_taxonomy.py"""
from __future__ import annotations

import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.competition import (brief, canon, define, dryrun, model, records, taxonomy,  # noqa: E402
                                   validate)
from framework.competition.driver import Driver  # noqa: E402
from framework.competition.tests import helpers as H  # noqa: E402
from framework.competition.tests import test_heats_final  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "evalops_defs.json"


def repo_cases() -> list:
    """(name, definition, catalog) of every definition in the repository."""
    out = []
    rs = records.RecordSet.from_paths([H.SPEC_EXAMPLES])
    cat = model.RecordCatalog(rs, source="examples")
    for f in sorted(H.SPEC_EXAMPLES.glob("*.yaml")):
        for r in records.load_file(f):
            if r.get("schema") == "eo-competition/1":
                out.append((f"examples/{f.name}", r, cat))
    _tasks, _entries, demo_cat, comps = H.demo()
    out += [(f"dryrun/{cid}", rec, demo_cat) for cid, rec in comps.items()]
    _t, hf_cat, hf = test_heats_final._setup()
    out.append(("tests/heats_final", hf.rec, hf_cat))
    return out


def evalops_cases() -> list:
    """(name, definition, catalog) of the release tooling's definitions. The rehearsal's frozen definitions name each
    Task by its key as the equivalence class while the release registry's records carry key/hex; the catalog copy
    states the definition's class so the definitions check as they were planned (a catalog fix). One definition
    change: the football round robins left schedule.params.draws out, which is now refused for Tasks with a draw
    point; they planned decided fixtures, so the copy writes draws: decided down (a decided fixture carries no draws
    key: the plan, the fixtures and the ledger events are the same)."""
    data = json.loads(DATA.read_text())
    out = []
    for cid, rec in sorted(data["definitions"].items()):
        rec = copy.deepcopy(rec)
        params = (rec.get("schedule") or {}).get("params")
        if isinstance(params, dict) and rec["schedule"].get("strategy", "").startswith("round_robin"):
            params.setdefault("draws", "decided")
        recs = copy.deepcopy(data["records"])
        cls = {t["ref"]["release"]: t.get("equivalence_class") for t in rec["tasks"]}
        for r in recs:
            if r.get("schema") == "eo-task-release/1" and r.get("release") in cls:
                r.setdefault("equivalence", {})["class"] = cls[r["release"]]
        out.append((f"evalops/{cid}", rec, model.RecordCatalog(records.RecordSet(recs), source="evalops")))
    return out


def play(rec: dict, cat, tmp: Path) -> dict:
    """Check, plan and play one definition with the simulated Runner, one fixture at a time in fixture order (so the
    clock and every record are deterministic); the first fixture is void on every attempt (no result)."""
    comp = model.Competition(copy.deepcopy(rec), source="test")
    tasks = {r["key"]: cat.task(r) for r in comp.task_refs}
    entries = {e["entrant"]: cat.entry(e["entry"]) for e in comp.entrants}
    rep = validate.check(comp, tasks, entries)
    out = {"comp": comp, "check": rep.as_dict(), "taxonomy": comp.taxonomy(tasks)}
    if not rep.ok:
        return out
    d = Driver.create(comp, tmp / comp.id, cat, clock=dryrun.Clock("2026-11-04T08:00:00Z", 60),
                      alias_rng=random.Random(f"taxonomy|{comp.id}"))
    planned = d.plan()
    first = sorted(d.state.rows)[0]
    runner = dryrun.SimulatedRunner(tmp / "runs", d.catalog, void_all={first},
                                    clock=dryrun.Clock("2026-11-04T09:00:00Z", 30))
    for _ in range(500):
        ready = sorted(fid for fid, row in d.state.rows.items() if row.status == "ready")
        if not ready:
            break
        for fid in ready:
            runner.run(d.fixture(fid))
        d.advance(runner)
    d.close()
    report = d.aggregate(write=False)
    events = []
    for line in (d.dir / "ledger.events.jsonl").read_text().splitlines():
        ev = json.loads(line)
        ev.pop("competition_digest", None)          # the definition's digest: the two writings differ by design
        events.append(ev)
    out.update(planned=[p for p in planned["planned"]], counts=d.state.counts(), events=events,
               fixtures={p.name: p.read_bytes() for p in sorted((d.dir / "fixtures").glob("*.json"))},
               report=report, status=d.status())
    return out


def strip_taxonomy(x: dict) -> dict:
    return {k: v for k, v in x.items() if k != "taxonomy"}


def layers(tx: dict) -> dict:
    return {k: v for k, v in tx.items() if k != "declared"}


class Equivalence(unittest.TestCase):
    """Old ids and the taxonomy block: one competition."""

    def compare(self, name, rec, cat):
        raw = canon.digest(rec)
        old_comp = model.Competition(copy.deepcopy(rec))
        self.assertEqual(old_comp.digest, raw, f"{name}: an old-style definition is read as it is")
        tasks = {r["key"]: cat.task(r) for r in old_comp.task_refs}
        new = taxonomy.new_style(rec, tasks)
        self.assertIn("taxonomy", new)
        if old_comp.strategy in taxonomy.STRUCTURE_OF:
            self.assertNotIn("strategy", new["schedule"], name)
        if old_comp.aggregate.get("rule") in taxonomy.RANKING_OF:
            self.assertNotIn("rule", new["aggregate"], name)
        self.assertNotIn("mode", new["continuity"], name)
        new_comp = model.Competition(copy.deepcopy(new))
        self.assertEqual(new_comp.taxonomy_problems, [], name)
        for attr in ("strategy", "mode", "concurrency", "rerun", "params", "code"):
            self.assertEqual(getattr(new_comp, attr), getattr(old_comp, attr), f"{name}: {attr}")
        self.assertEqual(new_comp.aggregate, old_comp.aggregate, name)
        self.assertEqual(new_comp.policies, old_comp.policies, name)
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            a, b = play(rec, cat, Path(t1)), play(new, cat, Path(t2))
        self.assertEqual(a["check"], b["check"], name)
        self.assertEqual(layers(a["taxonomy"]), layers(b["taxonomy"]), name)
        self.assertEqual(a["taxonomy"]["declared"], [])
        self.assertTrue(b["taxonomy"]["declared"])
        if "fixtures" not in a:
            return False
        self.assertTrue(a["fixtures"], name)
        self.assertEqual(a["planned"], b["planned"], name)
        self.assertEqual(a["fixtures"], b["fixtures"], f"{name}: sealed fixtures byte for byte")
        self.assertEqual(a["events"], b["events"], f"{name}: ledger events")
        self.assertEqual(a["counts"], b["counts"], name)
        self.assertGreaterEqual(a["counts"]["no_result"], 1, name)
        self.assertEqual(json.dumps(strip_taxonomy(a["report"]), sort_keys=True),
                         json.dumps(strip_taxonomy(b["report"]), sort_keys=True),
                         f"{name}: standings")
        self.assertEqual(layers(a["report"]["taxonomy"]), layers(b["report"]["taxonomy"]), name)
        self.assertEqual(strip_taxonomy(a["status"]), strip_taxonomy(b["status"]), name)
        return True

    def test_repository_definitions(self):
        played = []
        for name, rec, cat in repo_cases():
            with self.subTest(name):
                if self.compare(name, rec, cat):
                    played.append(name)
        # every strategy the repository's definitions use was played both ways (B_persistent does not check: it
        # binds an unrevealed draw; compared at the check level)
        self.assertGreaterEqual(len(played), 10, played)

    def test_release_tooling_definitions(self):
        if not DATA.is_file():
            self.skipTest("no tests/data/evalops_defs.json")
        played = []
        for name, rec, cat in evalops_cases():
            with self.subTest(name):
                if self.compare(name, rec, cat):
                    played.append(name)
        self.assertEqual(sum(n.startswith("evalops/t1104-") for n in played), 10, played)


class Derived(unittest.TestCase):
    """What the old ids mean in the taxonomy ."""

    def test_mapping_of_the_release_definitions(self):
        want = {
            "t1104-hsl-arena": ("open_arena", "fresh", "team_duel", "coach", "round_robin", "pairwise_bradley_terry"),
            "t1104-g1-arena": ("open_arena", "fresh", "duel", None, "round_robin", "pairwise_bradley_terry"),
            "t1104-ssl-champ": ("olympics_championship", "persistent", "team_duel", "coach", "round_robin",
                                "pairwise_bradley_terry"),
            "t1104-stunt-arena": ("open_arena", "persistent", "solo", None, "repeated_attempts", "best_round"),
            "t1104-drone-arena": ("open_arena", "persistent", "solo", None, "repeated_attempts", "mean_score"),
            "r1-ssl-p": ("olympics_championship", "persistent", "team_duel", "coach", "round_robin+knockout",
                         "points_table"),
            "r1-drone-p": ("olympics_championship", "persistent", "race", None, "time_trial+heats_final",
                           "classification"),
        }
        got = {}
        for name, rec, cat in evalops_cases():
            cid = name.split("/", 1)[1]
            comp = model.Competition(rec)
            tx = comp.taxonomy({r["key"]: cat.task(r) for r in comp.task_refs})
            got[cid] = tuple(tx[k] for k in ("context", "continuity", "format", "control", "structure", "ranking"))
            if cid == "t1104-stunt-arena":
                self.assertEqual(tx["attempts"], {"n": 3, "no_result": "excluded"})
            if cid == "r1-drone-p":
                self.assertEqual(tx["attempts"], {"n": 3, "no_result": "counts_zero", "stage": "time_trial"})
        for cid, w in want.items():
            self.assertEqual(got[cid], w, cid)

    def test_every_strategy_and_rule_has_a_layer(self):
        from framework.competition import aggregate, schedule  # noqa: PLC0415
        self.assertEqual(set(schedule.STRATEGIES), set(taxonomy.STRUCTURE_OF))
        self.assertEqual(set(aggregate.RULES), set(taxonomy.RANKING_OF))
        for (cont, structure), sid in taxonomy.STRATEGY.items():
            st, c = taxonomy.STRUCTURE_OF[sid]
            self.assertEqual(st, structure)
            self.assertIn(cont, (c,) if c else taxonomy.CONTINUITIES)


class Declared(unittest.TestCase):
    """A declared taxonomy: aliases, and every disagreement with what the definition does is an error."""

    def setUp(self):
        self.tasks, self.entries, self.cat, self.comps = H.demo()

    def report(self, rec):
        comp = model.Competition(rec)
        tasks = {r["key"]: self.cat.task(r) for r in comp.task_refs}
        ents = {e["entrant"]: self.cat.entry(e["entry"]) for e in comp.entrants}
        return comp, validate.check(comp, tasks, ents)

    def new(self, cid, **tx):
        rec = taxonomy.new_style(self.comps[cid])
        rec["taxonomy"].update(tx)
        return rec

    def test_old_board_names_are_aliases(self):
        for alias in ("persistent", "championship", "persistent_championship"):
            comp, rep = self.report(self.new("demo-duel-rrko", context=alias))
            self.assertTrue(rep.ok, rep.errors)
            self.assertEqual(comp.rec["taxonomy"]["context"], "olympics_championship")
        comp, rep = self.report(self.new("demo-duel-rr", context="arena"))
        self.assertTrue(rep.ok, rep.errors)
        self.assertEqual(comp.taxonomy()["context"], "open_arena")

    def test_structure_and_ranking_aliases(self):
        comp, rep = self.report(self.new("demo-duel-rrko", structure="round_robin_knockout", ranking="points_table@1"))
        self.assertTrue(rep.ok, rep.errors)
        self.assertEqual((comp.strategy, comp.aggregate["rule"]), ("round_robin_knockout_serial@1", "points_table@1"))

    def test_ids_and_taxonomy_together_must_agree(self):
        rec = copy.deepcopy(self.comps["demo-duel-rr"])
        rec["taxonomy"] = {"context": "open_arena", "structure": "round_robin", "ranking": "pairwise_bradley_terry"}
        comp, rep = self.report(rec)
        self.assertTrue(rep.ok, rep.errors)
        rec["taxonomy"]["structure"] = "repeated_attempts"
        self.assertTrue(any("taxonomy.structure" in e for e in self.report(rec)[1].errors))
        rec["taxonomy"]["structure"] = "round_robin"
        rec["taxonomy"]["ranking"] = "points_table"
        self.assertTrue(any("taxonomy.ranking" in e for e in self.report(rec)[1].errors))
        rec["taxonomy"]["ranking"] = "pairwise_bradley_terry"
        rec["taxonomy"]["continuity"] = "persistent"
        self.assertTrue(any("taxonomy.continuity" in e for e in self.report(rec)[1].errors))

    def test_bad_values_and_wrong_declarations(self):
        for tx, word in (({"context": "world_cup"}, "taxonomy.context"),
                         ({"structure": "swiss"}, "taxonomy.structure"),
                         ({"format": "solo"}, "taxonomy.format"),              # the demo duel Task is a duel
                         ({"format": "team_duel", "control": "coach"}, "taxonomy.format"),
                         ({"colour": "red"}, "taxonomy.colour")):
            rep = self.report(self.new("demo-duel-rr", **tx))[1]
            self.assertTrue(any(word in e for e in rep.errors), (tx, rep.errors))
        rep = self.report(self.new("demo-trial-series", attempts={"n": 3, "no_result": "counts_zero"}))[1]
        self.assertTrue(any("taxonomy.attempts.no_result" in e for e in rep.errors), rep.errors)
        rep = self.report(self.new("demo-trial-series", attempts={"n": 4, "no_result": "excluded"}))[1]
        self.assertTrue(any("taxonomy.attempts.n" in e for e in rep.errors), rep.errors)
        rep = self.report(self.new("demo-duel-rr", attempts={"n": 2}))[1]
        self.assertTrue(any("taxonomy.attempts" in e for e in rep.errors), rep.errors)

    def test_no_strategy_for_the_pair(self):
        rec = self.new("demo-duel-rr", structure="round_robin+knockout")   # fresh: no knockout strategy
        comp, rep = self.report(rec)
        self.assertFalse(rep.ok)
        self.assertTrue(any("has no fresh schedule strategy" in e for e in rep.errors), rep.errors)

    def test_schema_takes_both_writings(self):
        if not H.have_schema_tools():
            self.skipTest("jsonschema / PyYAML not installed")
        v = records.validator()
        new = taxonomy.new_style(self.comps["demo-duel-rrko"])
        self.assertEqual(v.errors(new), [])                         # the raw new-style file
        self.assertEqual(v.errors(self.comps["demo-duel-rrko"]), [])
        bare = copy.deepcopy(self.comps["demo-duel-rrko"])
        del bare["schedule"]["strategy"]
        self.assertTrue(v.errors(bare))                             # old style without its strategy

    def test_brief_reads_a_new_style_definition(self):
        ts = self.tasks["duel-demo-engineer-persistent"][0]
        old = self.comps["demo-duel-rrko"]
        new = taxonomy.new_style(old)
        self.assertEqual(brief.brief(old, ts), brief.brief(new, ts))
        self.assertEqual(brief.part_b(old, ts), brief.part_b(new, ts))


class Outputs(unittest.TestCase):
    def test_status_and_standings_carry_the_taxonomy(self):
        tasks, entries, cat, comps = H.demo()
        with tempfile.TemporaryDirectory() as tmp:
            d = H.driver(tmp, H.comp(comps["demo-trial-series"]), cat)
            d.plan()
            st = d.status()
            self.assertEqual({k: st["taxonomy"][k] for k in ("context", "continuity", "format", "structure",
                                                             "ranking")},
                             {"context": "open_arena", "continuity": "persistent", "format": "solo",
                              "structure": "repeated_attempts", "ranking": "mean_score"})
            rep = d.aggregate()
            self.assertEqual(rep["taxonomy"]["ids"], {"strategy": "open_board_serial@1", "rule": "mean_score@1",
                                                      "mode": "persistent"})
            self.assertNotIn("taxonomy", rep["standings"])          # the ledger's standings keep their schema


class DefineBoards(unittest.TestCase):
    def test_board_aliases_and_title(self):
        cat = model.RecordCatalog(records.RecordSet([r for t in dryrun.demo_tasks().values() for r in t]
                                                    + list(dryrun.demo_entries().values())))
        rel = dryrun.demo_tasks()["duel-demo-engineer-persistent"][2]["release"]
        task = cat.task({"key": "duel-demo-engineer-persistent", "release": rel})
        ents = [cat.entry({"entry": e["entry_id"]}) for e in dryrun.demo_entries().values()][:4]
        recs = [define.define(board=b, task=task, entrants=ents, comp_id="x-champ", fmt="rr+ko",
                              seeds="indices:" + ",".join(str(i) for i in range(10)))
                for b in ("persistent", "olympics_championship", "championship")]
        self.assertEqual(recs[0], recs[1])
        self.assertEqual(recs[0], recs[2])
        self.assertTrue(recs[0]["title"].endswith("Olympics Championship"))
        self.assertNotIn("taxonomy", recs[0])                       # define writes the ids, as before


if __name__ == "__main__":
    unittest.main()
